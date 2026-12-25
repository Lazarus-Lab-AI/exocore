#!/usr/bin/env python3
"""Wave 21E Tool #69: Deterministic Hardware RTL Formal Verification,
Static Timing Analysis (STA), FSM Model Checking, CDC/MTBF & Pipeline Oracle.

100% deterministic, zero-fabrication digital hardware formal verification and
microarchitecture analysis engine built purely on Python stdlib + NumPy
(ZERO SciPy, ZERO SymPy, ZERO eval/exec/compile/__import__, ZERO subprocess/
shell=True, ZERO network, strict resource/iteration caps, guaranteed strict
finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Actions:
  1. `combinational_equiv_miter`:
     Exact Tseitin CNF miter equivalence checking (`out_A != out_B`) for two
     combinational gate netlists supporting `AND, OR, NOT, NAND, NOR, XOR, XNOR,
     MUX, BUF` (plus constant literals `0`/`1`/`CONST0`/`CONST1`) over named
     inputs/outputs. Solved with an embedded iterative 2-watched-literal CDCL
     (DPLL + unit propagation + 1-UIP conflict-clause learning + non-chronological
     backjumping + VSIDS) SAT solver. Returns provable `EQUIVALENT` (UNSAT miter)
     or `NON_EQUIVALENT` with an exact executable counterexample input vector
     independently verified by simulating both netlists and checking every CNF
     clause.

  2. `static_timing_analysis`:
     Exact topological Static Timing Analysis (STA) on synchronous gate/cell
     timing DAGs (register split `FF__Q`/`FF__D` breaking sequential loops while
     rejecting combinational cycles fail-closed). Computes forward longest-path
     arrival times (`t_pd`), earliest-path arrival times (`t_cd`), backward
     required times (setup & hold), per-node and per-endpoint setup & hold
     slacks, WNS (Worst Negative Slack), TNS (Total Negative Slack), exact
     critical path & shortest hold path, and minimum achievable clock period
     `T_min` / maximum clock frequency `F_max`.

  3. `fsm_reachability_and_deadlock`:
     Exact BFS state-space exploration and iterative Tarjan Strongly Connected
     Components (SCC) analysis for finite-state machines with input predicates
     (including optional Boolean guard satisfiability over `input_vars`) and
     safety-violating bad states. Identifies all reachable states, unreachable
     dead states, strict deadlock/sink states, terminal trap SCCs, shortest
     counterexample trace to any reachable bad state (independently replayed
     and verified), and resetability/liveness properties.

  4. `cdc_hazard_and_mtbf_audit`:
     Multi-clock-domain netlist Clock-Domain Crossing (CDC) structural hazard
     and metastability reliability analyzer. Detects unsynchronized CDC
     crossings, insufficient synchronizer stages, combinational glitch logic
     before sync FF1, multi-bit binary bus coherency hazards (contrasted with
     Gray-code buses), structural reconvergence hazards in destination clock
     domains, and computes exact metastability MTBF via
       MTBF = exp(t_res / tau) / (T_0 * f_clk * f_data)
     with overflow-safe log-space computation and system-aggregate MTBF.

  5. `boolean_minimization_quine_mccluskey`:
     Exact Quine-McCluskey prime implicant generation + row/column dominance
     reduction + Petrick / branch-and-bound minimum-cover solver (up to 10
     variables) over minterms + don't-cares or full truth tables, producing a
     provably minimal Sum-of-Products (SOP) expression verified 100% bit-for-bit
     against all 2^n rows of the input truth table.

  6. `pipeline_hazard_and_forwarding_audit`:
     Exact in-order classic 5-stage RISC pipeline (`IF -> ID -> EX -> MEM -> WB`)
     hazard detector and cycle-by-cycle simulator for `ADD, SUB, LOAD, STORE,
     MUL, BEQ` with configurable stage latencies and branch resolution stage.
     Detects all RAW/WAR/WAW and control hazards, computes exact stall cycles
     WITH vs WITHOUT bypass forwarding (`EX/MEM` and `MEM/WB` paths), forwarding
     events, cycle-by-cycle pipeline schedules, CPI, IPC, and forwarding speedup.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
import re
import sys
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"
TOOL_NAME = "hardware_rtl_and_timing_oracle"

VALID_ACTIONS: tuple[str, ...] = (
    "combinational_equiv_miter",
    "static_timing_analysis",
    "fsm_reachability_and_deadlock",
    "cdc_hazard_and_mtbf_audit",
    "boolean_minimization_quine_mccluskey",
    "pipeline_hazard_and_forwarding_audit",
)

SUPPORTED_GATES: frozenset[str] = frozenset(
    {"AND", "OR", "NOT", "NAND", "NOR", "XOR", "XNOR", "MUX", "BUF", "CONST0", "CONST1"}
)
SUPPORTED_OPCODES: frozenset[str] = frozenset({"ADD", "SUB", "LOAD", "STORE", "MUL", "BEQ"})
OPCODE_ALIASES: dict[str, str] = {
    "LW": "LOAD",
    "LD": "LOAD",
    "SW": "STORE",
    "SD": "STORE",
}

SECONDS_PER_YEAR = 365.25 * 86400.0  # 31,557,600.0 s

# Strict resource caps enforced BEFORE allocation / loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 256
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 32_768

MAX_NETLIST_GATES = 512
MAX_NETLIST_INPUTS = 64
MAX_NETLIST_OUTPUTS = 64
MAX_GATE_FANIN = 32
MAX_SAT_VARS = 4096
MAX_SAT_CLAUSES = 32_768
MAX_SAT_DECISIONS = 200_000
MAX_SAT_CONFLICTS = 100_000

MAX_STA_NODES = 1024
MAX_STA_EDGES = 4096

MAX_FSM_STATES = 512
MAX_FSM_TRANSITIONS = 4096
MAX_FSM_BAD_STATES = 256
MAX_GUARD_VARS = 10

MAX_CDC_CLOCKS = 32
MAX_CDC_NODES = 512
MAX_CDC_EDGES = 4096
MAX_CDC_BUSES = 64

MAX_QM_VARS = 10
MAX_QM_MINTERMS = 1 << MAX_QM_VARS
MAX_QM_BRANCH_NODES = 200_000

MAX_PIPELINE_INSNS = 256
MAX_PIPELINE_LATENCY = 32
MAX_PIPELINE_CYCLES = 4096

_TIME_UNIT_TO_SEC: dict[str, float] = {
    "ps": 1e-12,
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
}

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\[\]:-]*$")


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_HARDWARE_RTL_AND_TIMING_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "hardware_rtl_and_timing_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 21E Tool #69: Hardware RTL "
            "Formal Equivalence Checking, Static Timing Analysis (STA), FSM Reachability "
            "& Deadlock Model Checking, Clock-Domain Crossing (CDC) & Metastability MTBF "
            "Audit, Exact Quine-McCluskey Boolean Minimization, and In-Order RISC Pipeline "
            "Hazard & Forwarding Analysis Oracle (pure Python stdlib + NumPy; zero "
            "SciPy/SymPy/eval/exec/shell=True; strict finite JSON on every return path). "
            "Actions: "
            "`combinational_equiv_miter` (Tseitin CNF miter `(out_A != out_B)` over "
            "AND/OR/NOT/NAND/NOR/XOR/XNOR/MUX/BUF netlists solved via embedded 2WL CDCL "
            "DPLL+unit-propagation SAT solver returning EQUIVALENT or NON_EQUIVALENT with "
            "simulation-verified counterexample); "
            "`static_timing_analysis` (topological longest/shortest paths, backward "
            "required times, per-node & per-endpoint setup/hold slacks, WNS, TNS, exact "
            "critical path, T_min & F_max); "
            "`fsm_reachability_and_deadlock` (exact BFS reachable/unreachable/deadlock "
            "states, shortest verified counterexample trace to bad states, iterative "
            "Tarjan SCCs for liveness/resetability); "
            "`cdc_hazard_and_mtbf_audit` (multi-clock-domain unsynchronized crossing, "
            "comb-before-FF1 glitch, binary vs Gray-code multi-bit bus reconvergence "
            "detection, and exact metastability MTBF `exp(t_res/tau)/(T_0*f_clk*f_data)`); "
            "`boolean_minimization_quine_mccluskey` (up to 10 variables exact prime "
            "implicant + dominance + Petrick/branch-and-bound minimal SOP verified 100% "
            "bit-for-bit against truth table); "
            "`pipeline_hazard_and_forwarding_audit` (ADD/SUB/LOAD/STORE/MUL/BEQ RAW/WAR/WAW "
            "& control hazards, exact stall cycles WITH vs WITHOUT bypass forwarding, "
            "cycle-by-cycle schedule & IPC)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Hardware RTL / STA / FSM / CDC / Boolean / Pipeline oracle action to run.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object (parameters may also be supplied flat "
                        "alongside `action`): "
                        "`combinational_equiv_miter` -> {netlist_a, netlist_b, inputs?, outputs?, output_map?, max_decisions?, check_per_output?}; "
                        "`static_timing_analysis` -> {nodes, edges?, clock_period|T_clk, t_clk_q?, t_clk_q_cd?, t_setup?, t_hold?, t_skew?, clock_uncertainty?, time_unit?}; "
                        "`fsm_reachability_and_deadlock` -> {states, initial_state, transitions, bad_states?, accepting_states?, input_vars?, evaluate_boolean_guards?, input_alphabet?}; "
                        "`cdc_hazard_and_mtbf_audit` -> {clocks, flip_flops, comb_nodes?, edges, buses?, mtbf_params?}; "
                        "`boolean_minimization_quine_mccluskey` -> {num_vars?, variables?, minterms?, dont_cares?, truth_table?}; "
                        "`pipeline_hazard_and_forwarding_audit` -> {instructions, stage_latencies?, mul_latency?, mem_latency?, branch_resolve_stage?, regfile_wb_id_bypass?, mem_to_mem_forwarding?, hardwired_zero_regs?, pipelined_ex?}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

TOOL_SCHEMA = OPENAI_HARDWARE_RTL_AND_TIMING_ORACLE_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_HARDWARE_RTL_AND_TIMING_ORACLE_TOOL_SCHEMA
HARDWARE_RTL_AND_TIMING_ORACLE_TOOL_SCHEMA = OPENAI_HARDWARE_RTL_AND_TIMING_ORACLE_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema for Tool #69."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Validators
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


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
    allow_empty: bool = False,
) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip()
    if len(s) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    if not allow_empty and not s:
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    return s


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
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_list(val: Any, name: str, *, default: list[Any] | None = None, max_len: int | None = None) -> list[Any]:
    if val is None:
        if default is not None:
            return list(default)
        raise ValueError(f"Missing required list parameter '{name}'")
    if not isinstance(val, list):
        raise ValueError(f"Parameter '{name}' must be a list, got {type(val).__name__}")
    if max_len is not None and len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length {max_len} (got {len(val)})")
    return val


# ===========================================================================
# ACTION 1: combinational_equiv_miter (Tseitin CNF + 2WL CDCL SAT Solver)
# ===========================================================================
class _CDCLSatSolver:
    """Iterative 2-watched-literal CDCL (DPLL + unit propagation + 1-UIP learning) SAT solver."""

    def __init__(
        self,
        num_vars: int,
        clauses: list[list[int]],
        *,
        max_decisions: int = MAX_SAT_DECISIONS,
        max_conflicts: int = MAX_SAT_CONFLICTS,
    ) -> None:
        if num_vars < 1 or num_vars > MAX_SAT_VARS:
            raise ValueError(f"SAT variable count {num_vars} out of bounds [1, {MAX_SAT_VARS}]")
        if len(clauses) > MAX_SAT_CLAUSES:
            raise ValueError(f"SAT clause count {len(clauses)} exceeds cap {MAX_SAT_CLAUSES}")

        self.num_vars = num_vars
        self.max_decisions = max_decisions
        self.max_conflicts = max_conflicts

        # 0 = unassigned, +1 = True, -1 = False
        self.assign: list[int] = [0] * (num_vars + 1)
        self.level: list[int] = [0] * (num_vars + 1)
        self.reason: list[int | None] = [None] * (num_vars + 1)
        self.phase: list[int] = [-1] * (num_vars + 1)
        self.activity: list[float] = [0.0] * (num_vars + 1)
        self.var_inc: float = 1.0
        self.var_decay: float = 0.95

        self.trail: list[int] = []
        self.trail_lim: list[int] = []
        self.qhead: int = 0
        self.decision_level: int = 0

        self.clauses: list[list[int]] = []
        self.watches: dict[int, list[int]] = {}
        for v in range(1, num_vars + 1):
            self.watches[v] = []
            self.watches[-v] = []

        self.decisions: int = 0
        self.propagations: int = 0
        self.conflicts: int = 0
        self.learned_clauses: int = 0
        self.unsat_at_init: bool = False

        # Ingest & normalize clauses
        for raw_c in clauses:
            seen_lits: set[int] = set()
            tautology = False
            norm: list[int] = []
            for lit in raw_c:
                if not isinstance(lit, int) or lit == 0 or abs(lit) > num_vars:
                    raise ValueError(f"Invalid SAT literal {lit!r}")
                if -lit in seen_lits:
                    tautology = True
                    break
                if lit not in seen_lits:
                    seen_lits.add(lit)
                    norm.append(lit)
            if tautology:
                continue
            if len(norm) == 0:
                self.unsat_at_init = True
                return
            if len(norm) == 1:
                if not self._enqueue(norm[0], None):
                    self.unsat_at_init = True
                    return
                continue
            cid = len(self.clauses)
            self.clauses.append(norm)
            self.watches[norm[0]].append(cid)
            self.watches[norm[1]].append(cid)
            for lit in norm:
                self.activity[abs(lit)] += 1.0

    def _lit_value(self, lit: int) -> int:
        v = abs(lit)
        av = self.assign[v]
        if av == 0:
            return 0
        return av if lit > 0 else -av

    def _enqueue(self, lit: int, reason_cid: int | None) -> bool:
        val = self._lit_value(lit)
        if val == 1:
            return True
        if val == -1:
            return False
        v = abs(lit)
        self.assign[v] = 1 if lit > 0 else -1
        self.level[v] = self.decision_level
        self.reason[v] = reason_cid
        self.trail.append(lit)
        return True

    def _propagate(self) -> int | None:
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            self.propagations += 1
            false_lit = -p
            ws = self.watches[false_lit]
            i = 0
            j = 0
            n = len(ws)
            confl: int | None = None
            while i < n:
                cid = ws[i]
                i += 1
                c = self.clauses[cid]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                first_val = self._lit_value(first)
                if first_val == 1:
                    ws[j] = cid
                    j += 1
                    continue
                found_replacement = False
                for k in range(2, len(c)):
                    if self._lit_value(c[k]) != -1:
                        c[1], c[k] = c[k], c[1]
                        self.watches[c[1]].append(cid)
                        found_replacement = True
                        break
                if found_replacement:
                    continue
                # No replacement literal found: keep watch on false_lit
                ws[j] = cid
                j += 1
                if first_val == -1:
                    confl = cid
                    # Preserve remaining unprocessed watches cleanly
                    while i < n:
                        ws[j] = ws[i]
                        j += 1
                        i += 1
                    break
                # Unit clause!
                self._enqueue(first, cid)
            del ws[j:]
            if confl is not None:
                return confl
        return None

    def _bump_var(self, v: int) -> None:
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            scale = 1e-100
            for idx in range(1, self.num_vars + 1):
                self.activity[idx] *= scale
            self.var_inc *= scale

    def _analyze_conflict(self, confl_cid: int) -> tuple[list[int], int]:
        learned: list[int] = [0]
        seen: set[int] = set()
        path_c = 0
        p: int | None = None
        trail_idx = len(self.trail) - 1
        cur_cid: int | None = confl_cid

        while True:
            if cur_cid is None:
                raise RuntimeError("CDCL conflict analysis reached null reason clause")
            clause = self.clauses[cur_cid]
            for q in clause:
                qv = abs(q)
                if p is not None and qv == abs(p):
                    continue
                if qv not in seen and self.level[qv] > 0:
                    seen.add(qv)
                    self._bump_var(qv)
                    if self.level[qv] == self.decision_level:
                        path_c += 1
                    else:
                        learned.append(q)
            # Select next literal on trail belonging to seen
            while trail_idx >= 0 and abs(self.trail[trail_idx]) not in seen:
                trail_idx -= 1
            p = self.trail[trail_idx]
            trail_idx -= 1
            pv = abs(p)
            seen.remove(pv)
            path_c -= 1
            if path_c <= 0:
                break
            cur_cid = self.reason[pv]

        learned[0] = -p
        if len(learned) == 1:
            bt_level = 0
        else:
            max_i = 1
            max_lvl = self.level[abs(learned[1])]
            for idx in range(2, len(learned)):
                lvl = self.level[abs(learned[idx])]
                if lvl > max_lvl:
                    max_lvl = lvl
                    max_i = idx
            learned[1], learned[max_i] = learned[max_i], learned[1]
            bt_level = max_lvl

        self.var_inc /= self.var_decay
        return learned, bt_level

    def _backtrack(self, target_level: int) -> None:
        if self.decision_level <= target_level:
            return
        limit = self.trail_lim[target_level]
        while len(self.trail) > limit:
            lit = self.trail.pop()
            v = abs(lit)
            self.phase[v] = 1 if lit > 0 else -1
            self.assign[v] = 0
            self.level[v] = 0
            self.reason[v] = None
        del self.trail_lim[target_level:]
        self.decision_level = target_level
        self.qhead = len(self.trail)

    def _pick_branch_var(self) -> int | None:
        best_v: int | None = None
        best_act = -1.0
        for v in range(1, self.num_vars + 1):
            if self.assign[v] == 0:
                act = self.activity[v]
                if act > best_act:
                    best_act = act
                    best_v = v
        return best_v

    def solve(self) -> tuple[str, dict[int, int] | None]:
        if self.unsat_at_init:
            return "UNSAT", None

        while True:
            confl = self._propagate()
            if confl is not None:
                self.conflicts += 1
                if self.decision_level == 0:
                    return "UNSAT", None
                if self.conflicts > self.max_conflicts:
                    return "BUDGET_EXCEEDED", None
                learned, bt_level = self._analyze_conflict(confl)
                self._backtrack(bt_level)
                self.learned_clauses += 1
                if len(learned) == 1:
                    if not self._enqueue(learned[0], None):
                        return "UNSAT", None
                else:
                    if len(self.clauses) >= MAX_SAT_CLAUSES * 4:
                        return "BUDGET_EXCEEDED", None
                    cid = len(self.clauses)
                    self.clauses.append(learned)
                    self.watches[learned[0]].append(cid)
                    self.watches[learned[1]].append(cid)
                    self._enqueue(learned[0], cid)
            else:
                v = self._pick_branch_var()
                if v is None:
                    model = {idx: (1 if self.assign[idx] > 0 else 0) for idx in range(1, self.num_vars + 1)}
                    return "SAT", model
                self.decisions += 1
                if self.decisions > self.max_decisions:
                    return "BUDGET_EXCEEDED", None
                self.trail_lim.append(len(self.trail))
                self.decision_level += 1
                lit = v if self.phase[v] > 0 else -v
                self._enqueue(lit, None)


def _normalize_const_signal(sig: str) -> int | None:
    u = sig.upper()
    if u in ("0", "CONST0", "FALSE", "LOW", "1'B0"):
        return 0
    if u in ("1", "CONST1", "TRUE", "HIGH", "1'B1"):
        return 1
    return None


def _parse_and_validate_netlist(
    raw: Any,
    label: str,
    shared_inputs: list[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"'{label}' must be a JSON object describing a combinational netlist")

    raw_inputs = raw.get("inputs", shared_inputs)
    inputs_list = _as_list(raw_inputs, f"{label}.inputs", max_len=MAX_NETLIST_INPUTS)
    inputs: list[str] = []
    seen_inputs: set[str] = set()
    for idx, inp in enumerate(inputs_list):
        name = _as_str(inp, f"{label}.inputs[{idx}]")
        if _normalize_const_signal(name) is not None:
            raise ValueError(f"{label}.inputs[{idx}] cannot use reserved constant name '{name}'")
        if name in seen_inputs:
            raise ValueError(f"Duplicate primary input '{name}' in {label}")
        seen_inputs.add(name)
        inputs.append(name)

    raw_gates = _as_list(raw.get("gates", []), f"{label}.gates", max_len=MAX_NETLIST_GATES)
    gates_by_name: dict[str, dict[str, Any]] = {}
    gate_order_raw: list[str] = []

    for idx, g in enumerate(raw_gates):
        if not isinstance(g, dict):
            raise ValueError(f"{label}.gates[{idx}] must be an object")
        gname = _as_str(g.get("name", g.get("out", g.get("id"))), f"{label}.gates[{idx}].name")
        if _normalize_const_signal(gname) is not None:
            raise ValueError(f"{label}.gates[{idx}] cannot use reserved constant name '{gname}'")
        if gname in seen_inputs:
            raise ValueError(f"{label}: gate output '{gname}' collides with primary input")
        if gname in gates_by_name:
            raise ValueError(f"{label}: duplicate gate output name '{gname}'")

        op_raw = _as_str(g.get("op", g.get("type")), f"{label}.gates[{idx}].op").upper()
        if op_raw not in SUPPORTED_GATES:
            raise ValueError(
                f"{label}.gates[{idx}] ('{gname}'): unsupported gate op '{op_raw}'; "
                f"supported: {sorted(SUPPORTED_GATES)}"
            )

        if op_raw in ("CONST0", "CONST1"):
            g_in_raw = g.get("inputs", g.get("in", []))
            if g_in_raw is None:
                g_in_raw = []
            g_in_list = _as_list(g_in_raw, f"{label}.gates[{idx}].inputs", max_len=0)
            g_inputs: list[str] = []
        elif op_raw == "MUX" and "inputs" not in g and "in" not in g and all(k in g for k in ("sel", "d0", "d1")):
            g_inputs = [
                _as_str(g["sel"], f"{label}.gates[{idx}].sel"),
                _as_str(g["d0"], f"{label}.gates[{idx}].d0"),
                _as_str(g["d1"], f"{label}.gates[{idx}].d1"),
            ]
        else:
            g_in_list = _as_list(g.get("inputs", g.get("in")), f"{label}.gates[{idx}].inputs", max_len=MAX_GATE_FANIN)
            g_inputs = [_as_str(x, f"{label}.gates[{idx}].inputs[{j}]") for j, x in enumerate(g_in_list)]

        # Strict gate arity validation
        if op_raw in ("NOT", "BUF"):
            if len(g_inputs) != 1:
                raise ValueError(f"{label}.gates['{gname}']: {op_raw} requires exactly 1 input, got {len(g_inputs)}")
        elif op_raw == "MUX":
            if len(g_inputs) != 3:
                raise ValueError(
                    f"{label}.gates['{gname}']: MUX requires exactly 3 inputs [sel, d0, d1], got {len(g_inputs)}"
                )
        elif op_raw in ("AND", "OR", "NAND", "NOR", "XOR", "XNOR"):
            if len(g_inputs) < 2:
                raise ValueError(f"{label}.gates['{gname}']: {op_raw} requires at least 2 inputs, got {len(g_inputs)}")

        gates_by_name[gname] = {"name": gname, "op": op_raw, "inputs": g_inputs}
        gate_order_raw.append(gname)

    # Validate every gate input signal is defined (primary input, gate output, or constant)
    defined_signals = seen_inputs | set(gates_by_name.keys())
    for gname in gate_order_raw:
        for sig in gates_by_name[gname]["inputs"]:
            if _normalize_const_signal(sig) is None and sig not in defined_signals:
                raise ValueError(f"{label}: gate '{gname}' references undefined signal '{sig}'")

    # Parse outputs (list of signal names OR dict[port_name -> wire_name])
    raw_outputs = raw.get("outputs")
    if raw_outputs is None:
        raise ValueError(f"Missing required '{label}.outputs'")
    output_map: dict[str, str] = {}
    if isinstance(raw_outputs, list):
        if len(raw_outputs) == 0 or len(raw_outputs) > MAX_NETLIST_OUTPUTS:
            raise ValueError(f"{label}.outputs must contain between 1 and {MAX_NETLIST_OUTPUTS} outputs")
        for idx, o in enumerate(raw_outputs):
            oname = _as_str(o, f"{label}.outputs[{idx}]")
            if oname in output_map:
                raise ValueError(f"{label}: duplicate output '{oname}'")
            if _normalize_const_signal(oname) is None and oname not in defined_signals:
                raise ValueError(f"{label}: output '{oname}' is not a defined primary input or gate wire")
            output_map[oname] = oname
    elif isinstance(raw_outputs, dict):
        if len(raw_outputs) == 0 or len(raw_outputs) > MAX_NETLIST_OUTPUTS:
            raise ValueError(f"{label}.outputs must contain between 1 and {MAX_NETLIST_OUTPUTS} outputs")
        for k, v in raw_outputs.items():
            port = _as_str(k, f"{label}.outputs key")
            wire = _as_str(v, f"{label}.outputs['{port}']")
            if _normalize_const_signal(wire) is None and wire not in defined_signals:
                raise ValueError(f"{label}: output '{port}' maps to undefined wire '{wire}'")
            output_map[port] = wire
    else:
        raise ValueError(f"{label}.outputs must be a list or dict, got {type(raw_outputs).__name__}")

    # Strict topological sort (Kahn's algorithm) to detect combinational cycles fail-closed
    in_deg: dict[str, int] = {g: 0 for g in gate_order_raw}
    adj: dict[str, list[str]] = {g: [] for g in gate_order_raw}
    for gname in gate_order_raw:
        for sig in gates_by_name[gname]["inputs"]:
            if sig in gates_by_name:
                adj[sig].append(gname)
                in_deg[gname] += 1

    queue: deque[str] = deque(g for g in gate_order_raw if in_deg[g] == 0)
    topo_order: list[str] = []
    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    if len(topo_order) != len(gate_order_raw):
        cycle_nodes = sorted(g for g, d in in_deg.items() if d > 0)
        raise ValueError(
            f"Combinational cycle detected in {label} involving gates: {cycle_nodes[:12]}"
        )

    return {
        "inputs": inputs,
        "outputs": output_map,
        "gates": gates_by_name,
        "topo_order": topo_order,
    }


def _simulate_netlist(netlist: dict[str, Any], input_vec: dict[str, int]) -> dict[str, int]:
    """Deterministic bit-level simulation of a validated topological combinational netlist."""
    vals: dict[str, int] = {}
    for inp in netlist["inputs"]:
        vals[inp] = 1 if input_vec[inp] else 0

    def _get(sig: str) -> int:
        c = _normalize_const_signal(sig)
        if c is not None:
            return c
        return vals[sig]

    for gname in netlist["topo_order"]:
        gate = netlist["gates"][gname]
        op = gate["op"]
        ins = [_get(s) for s in gate["inputs"]]
        if op == "CONST0":
            out = 0
        elif op == "CONST1":
            out = 1
        elif op == "BUF":
            out = ins[0]
        elif op == "NOT":
            out = 1 - ins[0]
        elif op == "AND":
            out = 1 if all(ins) else 0
        elif op == "NAND":
            out = 0 if all(ins) else 1
        elif op == "OR":
            out = 1 if any(ins) else 0
        elif op == "NOR":
            out = 0 if any(ins) else 1
        elif op == "XOR":
            acc = 0
            for b in ins:
                acc ^= b
            out = acc
        elif op == "XNOR":
            acc = 0
            for b in ins:
                acc ^= b
            out = 1 - acc
        elif op == "MUX":
            sel, d0, d1 = ins[0], ins[1], ins[2]
            out = d1 if sel else d0
        else:
            raise ValueError(f"Unsupported gate op '{op}' during simulation")
        vals[gname] = out

    return {port: _get(wire) for port, wire in netlist["outputs"].items()}


class _TseitinBuilder:
    """Exact Tseitin CNF encoder for combinational gate netlists and miter circuits."""

    def __init__(self) -> None:
        self.next_var: int = 1
        self.clauses: list[list[int]] = []
        self.const0_var: int | None = None
        self.const1_var: int | None = None

    def new_var(self) -> int:
        v = self.next_var
        if v > MAX_SAT_VARS:
            raise ValueError(f"Tseitin CNF exceeded variable cap ({MAX_SAT_VARS})")
        self.next_var += 1
        return v

    def get_const(self, val: int) -> int:
        if val == 0:
            if self.const0_var is None:
                self.const0_var = self.new_var()
                self.clauses.append([-self.const0_var])
            return self.const0_var
        if self.const1_var is None:
            self.const1_var = self.new_var()
            self.clauses.append([self.const1_var])
        return self.const1_var

    def add_clause(self, lits: list[int]) -> None:
        if len(self.clauses) >= MAX_SAT_CLAUSES:
            raise ValueError(f"Tseitin CNF exceeded clause cap ({MAX_SAT_CLAUSES})")
        self.clauses.append(lits)

    def encode_xor2(self, y: int, a: int, b: int) -> None:
        self.add_clause([-y, a, b])
        self.add_clause([-y, -a, -b])
        self.add_clause([y, -a, b])
        self.add_clause([y, a, -b])

    def encode_xnor2(self, y: int, a: int, b: int) -> None:
        self.add_clause([y, a, b])
        self.add_clause([y, -a, -b])
        self.add_clause([-y, -a, b])
        self.add_clause([-y, a, -b])

    def encode_gate(self, op: str, y: int, ins: list[int]) -> None:
        if op == "CONST0":
            self.add_clause([-y])
        elif op == "CONST1":
            self.add_clause([y])
        elif op == "BUF":
            x = ins[0]
            self.add_clause([-y, x])
            self.add_clause([y, -x])
        elif op == "NOT":
            x = ins[0]
            self.add_clause([-y, -x])
            self.add_clause([y, x])
        elif op == "AND":
            for x in ins:
                self.add_clause([-y, x])
            self.add_clause([y] + [-x for x in ins])
        elif op == "NAND":
            for x in ins:
                self.add_clause([y, x])
            self.add_clause([-y] + [-x for x in ins])
        elif op == "OR":
            for x in ins:
                self.add_clause([y, -x])
            self.add_clause([-y] + list(ins))
        elif op == "NOR":
            for x in ins:
                self.add_clause([-y, -x])
            self.add_clause([y] + list(ins))
        elif op == "XOR":
            if len(ins) == 2:
                self.encode_xor2(y, ins[0], ins[1])
            else:
                cur = ins[0]
                for x in ins[1:-1]:
                    tmp = self.new_var()
                    self.encode_xor2(tmp, cur, x)
                    cur = tmp
                self.encode_xor2(y, cur, ins[-1])
        elif op == "XNOR":
            if len(ins) == 2:
                self.encode_xnor2(y, ins[0], ins[1])
            else:
                cur = ins[0]
                for x in ins[1:-1]:
                    tmp = self.new_var()
                    self.encode_xor2(tmp, cur, x)
                    cur = tmp
                self.encode_xnor2(y, cur, ins[-1])
        elif op == "MUX":
            sel, d0, d1 = ins[0], ins[1], ins[2]
            # y <-> ((~sel & d0) | (sel & d1)) + consensus clauses for stronger propagation
            self.add_clause([sel, -d0, y])
            self.add_clause([sel, d0, -y])
            self.add_clause([-sel, -d1, y])
            self.add_clause([-sel, d1, -y])
            self.add_clause([-d0, -d1, y])
            self.add_clause([d0, d1, -y])
        else:
            raise ValueError(f"Unsupported gate op '{op}' in Tseitin encoder")

    def encode_netlist(
        self,
        netlist: dict[str, Any],
        input_vars: dict[str, int],
    ) -> dict[str, int]:
        wire_vars: dict[str, int] = dict(input_vars)

        def _var_of(sig: str) -> int:
            c = _normalize_const_signal(sig)
            if c is not None:
                return self.get_const(c)
            return wire_vars[sig]

        for gname in netlist["topo_order"]:
            gate = netlist["gates"][gname]
            y = self.new_var()
            wire_vars[gname] = y
            in_vars = [_var_of(s) for s in gate["inputs"]]
            self.encode_gate(gate["op"], y, in_vars)

        return {port: _var_of(wire) for port, wire in netlist["outputs"].items()}


def _verify_cnf_model(clauses: list[list[int]], model: dict[int, int]) -> bool:
    for c in clauses:
        sat = False
        for lit in c:
            val = model[abs(lit)]
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                sat = True
                break
        if not sat:
            return False
    return True


def solve_combinational_equiv_miter(params: dict[str, Any]) -> dict[str, Any]:
    shared_inputs_raw = params.get("inputs")
    shared_inputs: list[str] | None = None
    if shared_inputs_raw is not None:
        raw_l = _as_list(shared_inputs_raw, "inputs", max_len=MAX_NETLIST_INPUTS)
        shared_inputs = [_as_str(x, f"inputs[{i}]") for i, x in enumerate(raw_l)]

    net_a = _parse_and_validate_netlist(params.get("netlist_a"), "netlist_a", shared_inputs)
    net_b = _parse_and_validate_netlist(params.get("netlist_b"), "netlist_b", shared_inputs)

    # Primary inputs must match as sets (deterministic sorted order or net_a order)
    if set(net_a["inputs"]) != set(net_b["inputs"]):
        only_a = sorted(set(net_a["inputs"]) - set(net_b["inputs"]))
        only_b = sorted(set(net_b["inputs"]) - set(net_a["inputs"]))
        raise ValueError(
            f"Primary input mismatch between netlist_a and netlist_b (only_a={only_a}, only_b={only_b})"
        )
    primary_inputs = list(net_a["inputs"])

    # Determine output pairs to compare
    raw_output_map = params.get("output_map")
    raw_checked_outputs = params.get("outputs")
    output_pairs: list[tuple[str, str, str]] = []  # (label, port_a, port_b)
    if raw_output_map is not None:
        if not isinstance(raw_output_map, dict) or len(raw_output_map) == 0:
            raise ValueError("Parameter 'output_map' must be a non-empty dict mapping netlist_a outputs to netlist_b outputs")
        for pa_raw, pb_raw in raw_output_map.items():
            pa = _as_str(pa_raw, "output_map key")
            pb = _as_str(pb_raw, f"output_map['{pa}']")
            if pa not in net_a["outputs"]:
                raise ValueError(f"output_map references missing netlist_a output '{pa}'")
            if pb not in net_b["outputs"]:
                raise ValueError(f"output_map references missing netlist_b output '{pb}'")
            label = pa if pa == pb else f"{pa}<->{pb}"
            output_pairs.append((label, pa, pb))
    elif raw_checked_outputs is not None:
        out_list = _as_list(raw_checked_outputs, "outputs", max_len=MAX_NETLIST_OUTPUTS)
        if not out_list:
            raise ValueError("Parameter 'outputs' cannot be empty")
        for i, o in enumerate(out_list):
            oname = _as_str(o, f"outputs[{i}]")
            if oname not in net_a["outputs"] or oname not in net_b["outputs"]:
                raise ValueError(f"Requested output '{oname}' must exist in both netlist_a and netlist_b")
            output_pairs.append((oname, oname, oname))
    else:
        if set(net_a["outputs"].keys()) != set(net_b["outputs"].keys()):
            only_a = sorted(set(net_a["outputs"].keys()) - set(net_b["outputs"].keys()))
            only_b = sorted(set(net_b["outputs"].keys()) - set(net_a["outputs"].keys()))
            raise ValueError(
                f"Output port mismatch between netlist_a and netlist_b (only_a={only_a}, only_b={only_b}); "
                "provide matching output names or explicit 'output_map'"
            )
        for port in net_a["outputs"].keys():
            output_pairs.append((port, port, port))

    max_decisions = _as_int(params.get("max_decisions"), "max_decisions", default=MAX_SAT_DECISIONS, min_val=1, max_val=MAX_SAT_DECISIONS)
    check_per_output = _as_bool(params.get("check_per_output"), "check_per_output", default=False)

    # Build exact Tseitin miter CNF
    builder = _TseitinBuilder()
    input_vars: dict[str, int] = {inp: builder.new_var() for inp in primary_inputs}
    out_vars_a = builder.encode_netlist(net_a, input_vars)
    out_vars_b = builder.encode_netlist(net_b, input_vars)

    diff_vars: list[int] = []
    for _, pa, pb in output_pairs:
        dvar = builder.new_var()
        builder.encode_xor2(dvar, out_vars_a[pa], out_vars_b[pb])
        diff_vars.append(dvar)
    # Miter assertion: at least one output pair differs
    builder.add_clause(diff_vars)

    num_cnf_vars = builder.next_var - 1
    original_clauses = [list(c) for c in builder.clauses]

    solver = _CDCLSatSolver(num_cnf_vars, original_clauses, max_decisions=max_decisions)
    sat_status, model = solver.solve()
    if sat_status == "BUDGET_EXCEEDED":
        return _fail(
            f"SAT miter solver hit resource cap (decisions={solver.decisions}, conflicts={solver.conflicts})",
            action="combinational_equiv_miter",
            status="BUDGET_EXCEEDED",
        )

    per_output_results: dict[str, Any] = {}
    if check_per_output:
        for label, pa, pb in output_pairs:
            sub_b = _TseitinBuilder()
            sub_in = {inp: sub_b.new_var() for inp in primary_inputs}
            sub_oa = sub_b.encode_netlist(net_a, sub_in)
            sub_ob = sub_b.encode_netlist(net_b, sub_in)
            sub_diff = sub_b.new_var()
            sub_b.encode_xor2(sub_diff, sub_oa[pa], sub_ob[pb])
            sub_b.add_clause([sub_diff])
            sub_solver = _CDCLSatSolver(sub_b.next_var - 1, [list(c) for c in sub_b.clauses], max_decisions=max_decisions)
            sub_st, sub_mod = sub_solver.solve()
            if sub_st == "UNSAT":
                per_output_results[label] = {"status": "EQUIVALENT", "equivalent": True}
            elif sub_st == "SAT" and sub_mod is not None:
                cex_sub = {inp: int(sub_mod[sub_in[inp]]) for inp in primary_inputs}
                sim_a = _simulate_netlist(net_a, cex_sub)
                sim_b = _simulate_netlist(net_b, cex_sub)
                per_output_results[label] = {
                    "status": "NON_EQUIVALENT",
                    "equivalent": False,
                    "counterexample": cex_sub,
                    "val_a": sim_a[pa],
                    "val_b": sim_b[pb],
                }
            else:
                per_output_results[label] = {"status": "BUDGET_EXCEEDED", "equivalent": None}

    solver_stats = {
        "cnf_variables": num_cnf_vars,
        "cnf_clauses": len(original_clauses),
        "decisions": solver.decisions,
        "unit_propagations": solver.propagations,
        "conflicts": solver.conflicts,
        "learned_clauses": solver.learned_clauses,
        "gates_a": len(net_a["gates"]),
        "gates_b": len(net_b["gates"]),
        "primary_inputs_count": len(primary_inputs),
        "checked_outputs_count": len(output_pairs),
    }

    if sat_status == "UNSAT":
        # Optional sanity check on all-zero vector to confirm simulation parity
        zero_vec = {inp: 0 for inp in primary_inputs}
        sim_a0 = _simulate_netlist(net_a, zero_vec)
        sim_b0 = _simulate_netlist(net_b, zero_vec)
        zero_parity_ok = all(sim_a0[pa] == sim_b0[pb] for _, pa, pb in output_pairs)
        out: dict[str, Any] = {
            "ok": True,
            "action": "combinational_equiv_miter",
            "status": "EQUIVALENT",
            "equivalent": True,
            "miter_sat": False,
            "counterexample": None,
            "differing_outputs": [],
            "primary_inputs": primary_inputs,
            "checked_outputs": [lbl for lbl, _, _ in output_pairs],
            "solver_stats": solver_stats,
            "zero_vector_parity_checked": zero_parity_ok,
            "verified": bool(zero_parity_ok),
        }
        if check_per_output:
            out["per_output"] = per_output_results
        return out

    # SAT: extract exact primary-input counterexample and verify independently
    assert model is not None
    cnf_ok = _verify_cnf_model(original_clauses, model)
    cex = {inp: int(model[input_vars[inp]]) for inp in primary_inputs}
    sim_a = _simulate_netlist(net_a, cex)
    sim_b = _simulate_netlist(net_b, cex)
    differing: list[dict[str, Any]] = []
    for label, pa, pb in output_pairs:
        if sim_a[pa] != sim_b[pb]:
            differing.append({"output": label, "port_a": pa, "port_b": pb, "val_a": sim_a[pa], "val_b": sim_b[pb]})
    sim_ok = len(differing) > 0

    out = {
        "ok": True,
        "action": "combinational_equiv_miter",
        "status": "NON_EQUIVALENT",
        "equivalent": False,
        "miter_sat": True,
        "counterexample": cex,
        "outputs_a": sim_a,
        "outputs_b": sim_b,
        "differing_outputs": differing,
        "primary_inputs": primary_inputs,
        "checked_outputs": [lbl for lbl, _, _ in output_pairs],
        "cnf_model_verified": cnf_ok,
        "simulation_verified": sim_ok,
        "solver_stats": solver_stats,
        "verified": bool(cnf_ok and sim_ok),
    }
    if check_per_output:
        out["per_output"] = per_output_results
    return out


# ===========================================================================
# ACTION 2: static_timing_analysis (Exact Topological STA)
# ===========================================================================
def solve_static_timing_analysis(params: dict[str, Any]) -> dict[str, Any]:
    raw_t_clk = params.get("clock_period", params.get("T_clk"))
    clock_period = _as_float(raw_t_clk, "clock_period", strict_min=True, min_val=0.0, max_val=1e9)
    time_unit = _as_str(params.get("time_unit"), "time_unit", default="ns").lower()
    if time_unit not in _TIME_UNIT_TO_SEC:
        raise ValueError(f"Unsupported time_unit '{time_unit}'; expected one of {sorted(_TIME_UNIT_TO_SEC)}")

    g_t_clk_q = _as_float(params.get("t_clk_q"), "t_clk_q", default=0.0, min_val=0.0, max_val=1e9)
    g_t_clk_q_cd = _as_float(
        params.get("t_clk_q_cd", params.get("t_clk_q_min")),
        "t_clk_q_cd",
        default=g_t_clk_q,
        min_val=0.0,
        max_val=1e9,
    )
    if g_t_clk_q_cd > g_t_clk_q + 1e-15:
        raise ValueError(f"Global t_clk_q_cd ({g_t_clk_q_cd}) cannot exceed t_clk_q ({g_t_clk_q})")

    g_t_setup = _as_float(params.get("t_setup"), "t_setup", default=0.0, min_val=0.0, max_val=1e9)
    g_t_hold = _as_float(params.get("t_hold"), "t_hold", default=0.0, min_val=0.0, max_val=1e9)
    g_t_skew = _as_float(
        params.get("t_skew", params.get("clock_skew")),
        "t_skew",
        default=0.0,
        min_val=-1e9,
        max_val=1e9,
    )
    g_uncertainty = _as_float(params.get("clock_uncertainty"), "clock_uncertainty", default=0.0, min_val=0.0, max_val=1e9)

    raw_nodes = _as_list(params.get("nodes", params.get("cells")), "nodes", max_len=MAX_STA_NODES)
    if len(raw_nodes) == 0:
        raise ValueError("Parameter 'nodes' must contain at least 1 timing node")

    node_specs: dict[str, dict[str, Any]] = {}
    node_order: list[str] = []
    implicit_edges: list[dict[str, Any]] = []

    for idx, n in enumerate(raw_nodes):
        if not isinstance(n, dict):
            raise ValueError(f"nodes[{idx}] must be an object")
        nid = _as_str(n.get("id", n.get("name")), f"nodes[{idx}].id")
        if nid in node_specs:
            raise ValueError(f"Duplicate timing node id '{nid}'")
        ntype_raw = _as_str(n.get("type"), f"nodes[{idx}].type", default="comb").lower()
        ntype_map = {
            "comb": "comb",
            "gate": "comb",
            "cell": "comb",
            "combinational": "comb",
            "register": "register",
            "reg": "register",
            "ff": "register",
            "flip_flop": "register",
            "input": "primary_input",
            "primary_input": "primary_input",
            "pi": "primary_input",
            "output": "primary_output",
            "primary_output": "primary_output",
            "po": "primary_output",
        }
        if ntype_raw not in ntype_map:
            raise ValueError(f"nodes['{nid}']: unsupported node type '{ntype_raw}'")
        ntype = ntype_map[ntype_raw]

        t_pd = _as_float(n.get("t_pd", n.get("delay")), f"nodes['{nid}'].t_pd", default=0.0, min_val=0.0, max_val=1e9)
        t_cd = _as_float(
            n.get("t_cd", n.get("delay_min")),
            f"nodes['{nid}'].t_cd",
            default=t_pd,
            min_val=0.0,
            max_val=1e9,
        )
        if t_cd > t_pd + 1e-15:
            raise ValueError(f"nodes['{nid}']: contamination delay t_cd ({t_cd}) cannot exceed t_pd ({t_pd})")

        clk_lat = _as_float(n.get("clock_latency"), f"nodes['{nid}'].clock_latency", default=0.0, min_val=-1e9, max_val=1e9)
        reg_clk_q = _as_float(n.get("t_clk_q"), f"nodes['{nid}'].t_clk_q", default=g_t_clk_q, min_val=0.0, max_val=1e9)
        reg_clk_q_cd = _as_float(
            n.get("t_clk_q_cd", n.get("t_clk_q_min")),
            f"nodes['{nid}'].t_clk_q_cd",
            default=min(g_t_clk_q_cd, reg_clk_q) if n.get("t_clk_q") is not None else g_t_clk_q_cd,
            min_val=0.0,
            max_val=1e9,
        )
        if reg_clk_q_cd > reg_clk_q + 1e-15:
            raise ValueError(f"nodes['{nid}']: t_clk_q_cd ({reg_clk_q_cd}) cannot exceed t_clk_q ({reg_clk_q})")

        reg_setup = _as_float(n.get("t_setup"), f"nodes['{nid}'].t_setup", default=g_t_setup, min_val=0.0, max_val=1e9)
        reg_hold = _as_float(n.get("t_hold"), f"nodes['{nid}'].t_hold", default=g_t_hold, min_val=0.0, max_val=1e9)

        has_in_delay = n.get("input_delay") is not None
        in_delay = _as_float(n.get("input_delay"), f"nodes['{nid}'].input_delay", default=g_t_clk_q, min_val=0.0, max_val=1e9)
        in_delay_min = _as_float(
            n.get("input_delay_min"),
            f"nodes['{nid}'].input_delay_min",
            default=in_delay if has_in_delay else g_t_clk_q_cd,
            min_val=0.0,
            max_val=1e9,
        )
        if in_delay_min > in_delay + 1e-15:
            raise ValueError(f"nodes['{nid}']: input_delay_min ({in_delay_min}) cannot exceed input_delay ({in_delay})")

        out_delay = _as_float(n.get("output_delay"), f"nodes['{nid}'].output_delay", default=g_t_setup, min_val=0.0, max_val=1e9)
        out_delay_min = _as_float(
            n.get("output_delay_min"),
            f"nodes['{nid}'].output_delay_min",
            default=g_t_hold,
            min_val=0.0,
            max_val=1e9,
        )

        node_specs[nid] = {
            "id": nid,
            "type": ntype,
            "t_pd": t_pd,
            "t_cd": t_cd,
            "clock_latency": clk_lat,
            "t_clk_q": reg_clk_q,
            "t_clk_q_cd": reg_clk_q_cd,
            "t_setup": reg_setup,
            "t_hold": reg_hold,
            "input_delay": in_delay,
            "input_delay_min": in_delay_min,
            "output_delay": out_delay,
            "output_delay_min": out_delay_min,
        }
        node_order.append(nid)

        if "inputs" in n and n["inputs"] is not None:
            src_list = _as_list(n["inputs"], f"nodes['{nid}'].inputs", max_len=MAX_STA_NODES)
            for s_idx, src_id in enumerate(src_list):
                implicit_edges.append(
                    {"from": _as_str(src_id, f"nodes['{nid}'].inputs[{s_idx}]"), "to": nid, "delay": 0.0, "delay_min": 0.0}
                )

    raw_edges = params.get("edges", params.get("nets"))
    parsed_edges: list[dict[str, Any]] = []
    if raw_edges is not None:
        edge_list = _as_list(raw_edges, "edges", max_len=MAX_STA_EDGES)
        for idx, e in enumerate(edge_list):
            if isinstance(e, list) and len(e) in (2, 3, 4):
                u = _as_str(e[0], f"edges[{idx}][0]")
                v = _as_str(e[1], f"edges[{idx}][1]")
                w_pd = _as_float(e[2], f"edges[{idx}][2]", default=0.0, min_val=0.0, max_val=1e9) if len(e) >= 3 else 0.0
                w_cd = _as_float(e[3], f"edges[{idx}][3]", default=w_pd, min_val=0.0, max_val=1e9) if len(e) == 4 else w_pd
            elif isinstance(e, dict):
                u = _as_str(e.get("from", e.get("src", e.get("u"))), f"edges[{idx}].from")
                v = _as_str(e.get("to", e.get("dst", e.get("v"))), f"edges[{idx}].to")
                w_pd = _as_float(e.get("delay", e.get("t_pd", e.get("wire_delay"))), f"edges[{idx}].delay", default=0.0, min_val=0.0, max_val=1e9)
                w_cd = _as_float(e.get("delay_min", e.get("t_cd", e.get("wire_delay_min"))), f"edges[{idx}].delay_min", default=w_pd, min_val=0.0, max_val=1e9)
            else:
                raise ValueError(f"edges[{idx}] must be [u, v] or object {{from, to, delay?}}")
            if w_cd > w_pd + 1e-15:
                raise ValueError(f"edges[{idx}] ({u}->{v}): delay_min ({w_cd}) cannot exceed delay ({w_pd})")
            parsed_edges.append({"from": u, "to": v, "delay": w_pd, "delay_min": w_cd})
    parsed_edges.extend(implicit_edges)

    if len(parsed_edges) > MAX_STA_EDGES:
        raise ValueError(f"Total timing edges ({len(parsed_edges)}) exceed cap {MAX_STA_EDGES}")

    for e in parsed_edges:
        if e["from"] not in node_specs:
            raise ValueError(f"Edge references unknown source node '{e['from']}'")
        if e["to"] not in node_specs:
            raise ValueError(f"Edge references unknown destination node '{e['to']}'")
        if node_specs[e["to"]]["type"] == "primary_input":
            raise ValueError(f"Edge {e['from']} -> {e['to']} cannot drive primary_input node '{e['to']}'")
        if node_specs[e["from"]]["type"] == "primary_output":
            raise ValueError(f"primary_output node '{e['from']}' cannot drive downstream node '{e['to']}'")

    # Split register nodes R into R__Q (launch startpoint) and R__D (capture endpoint)
    # so synchronous FF-to-FF feedback paths are valid DAG paths while true comb cycles fail closed!
    raw_has_out: set[str] = {e["from"] for e in parsed_edges}
    raw_has_in: set[str] = {e["to"] for e in parsed_edges}

    dag_nodes: dict[str, dict[str, Any]] = {}
    dag_node_order: list[str] = []

    def _add_dag_node(key: str, spec: dict[str, Any]) -> None:
        dag_nodes[key] = spec
        dag_node_order.append(key)

    for nid in node_order:
        ns = node_specs[nid]
        if ns["type"] == "register":
            # Create launch pin if it drives anything (or is an isolated register)
            if nid in raw_has_out or nid not in raw_has_in:
                _add_dag_node(
                    f"{nid}__Q",
                    {
                        "dag_id": f"{nid}__Q",
                        "orig_id": nid,
                        "role": "reg_launch",
                        "t_pd": 0.0,
                        "t_cd": 0.0,
                        "launch_at_max": ns["clock_latency"] + ns["t_clk_q"],
                        "launch_at_min": ns["clock_latency"] + ns["t_clk_q_cd"],
                    },
                )
            if nid in raw_has_in:
                _add_dag_node(
                    f"{nid}__D",
                    {
                        "dag_id": f"{nid}__D",
                        "orig_id": nid,
                        "role": "reg_capture",
                        "t_pd": 0.0,
                        "t_cd": 0.0,
                        "capture_clk": ns["clock_latency"] + g_t_skew,
                        "t_setup": ns["t_setup"],
                        "t_hold": ns["t_hold"],
                    },
                )
        elif ns["type"] == "primary_input":
            _add_dag_node(
                nid,
                {
                    "dag_id": nid,
                    "orig_id": nid,
                    "role": "primary_input",
                    "t_pd": ns["t_pd"],
                    "t_cd": ns["t_cd"],
                    "launch_at_max": ns["input_delay"] + ns["t_pd"],
                    "launch_at_min": ns["input_delay_min"] + ns["t_cd"],
                },
            )
        elif ns["type"] == "primary_output":
            _add_dag_node(
                nid,
                {
                    "dag_id": nid,
                    "orig_id": nid,
                    "role": "primary_output",
                    "t_pd": ns["t_pd"],
                    "t_cd": ns["t_cd"],
                    "capture_clk": ns["clock_latency"] + g_t_skew,
                    "t_setup": ns["output_delay"],
                    "t_hold": ns["output_delay_min"],
                },
            )
        else:
            _add_dag_node(
                nid,
                {
                    "dag_id": nid,
                    "orig_id": nid,
                    "role": "comb",
                    "t_pd": ns["t_pd"],
                    "t_cd": ns["t_cd"],
                    "capture_clk": ns["clock_latency"] + g_t_skew,
                    "t_setup": ns["t_setup"],
                    "t_hold": ns["t_hold"],
                    "t_clk_q": ns["t_clk_q"],
                    "t_clk_q_cd": ns["t_clk_q_cd"],
                },
            )

    adj: dict[str, list[tuple[str, float, float]]] = {k: [] for k in dag_node_order}
    rev_adj: dict[str, list[tuple[str, float, float]]] = {k: [] for k in dag_node_order}
    in_deg: dict[str, int] = {k: 0 for k in dag_node_order}

    for e in parsed_edges:
        u_raw, v_raw = e["from"], e["to"]
        u = f"{u_raw}__Q" if node_specs[u_raw]["type"] == "register" else u_raw
        v = f"{v_raw}__D" if node_specs[v_raw]["type"] == "register" else v_raw
        if u not in dag_nodes or v not in dag_nodes:
            raise ValueError(f"Internal timing graph mapping error for edge {u_raw} -> {v_raw}")
        adj[u].append((v, e["delay"], e["delay_min"]))
        rev_adj[v].append((u, e["delay"], e["delay_min"]))
        in_deg[v] += 1

    # Topological sort (Kahn) — strict combinational cycle rejection
    q: deque[str] = deque(k for k in dag_node_order if in_deg[k] == 0)
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v, _, _ in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(topo) != len(dag_node_order):
        cycle_nodes = sorted({dag_nodes[k]["orig_id"] for k, d in in_deg.items() if d > 0})
        raise ValueError(f"Combinational timing loop (cycle) detected involving nodes: {cycle_nodes[:16]}")

    # Identify startpoints and endpoints in the split timing DAG
    startpoints = [k for k in topo if len(rev_adj[k]) == 0]
    endpoints = [k for k in topo if len(adj[k]) == 0]
    if not startpoints or not endpoints:
        raise ValueError("Timing graph must have at least one startpoint and one endpoint")

    # Forward pass: AT_max (late / setup) and AT_min (early / hold)
    at_max: dict[str, float] = {}
    at_min: dict[str, float] = {}
    pred_max: dict[str, tuple[str, float] | None] = {}
    pred_min: dict[str, tuple[str, float] | None] = {}

    for u in topo:
        dn = dag_nodes[u]
        if len(rev_adj[u]) == 0:
            if dn["role"] in ("reg_launch", "primary_input"):
                at_max[u] = dn["launch_at_max"]
                at_min[u] = dn["launch_at_min"]
            else:
                # Implicit launch register driving a comb startpoint
                at_max[u] = dn.get("t_clk_q", g_t_clk_q) + dn["t_pd"]
                at_min[u] = dn.get("t_clk_q_cd", g_t_clk_q_cd) + dn["t_cd"]
            pred_max[u] = None
            pred_min[u] = None
        else:
            best_max = -math.inf
            best_max_p: tuple[str, float] | None = None
            best_min = math.inf
            best_min_p: tuple[str, float] | None = None
            for p_node, w_pd, w_cd in rev_adj[u]:
                cand_max = at_max[p_node] + w_pd + dn["t_pd"]
                if cand_max > best_max:
                    best_max = cand_max
                    best_max_p = (p_node, w_pd)
                cand_min = at_min[p_node] + w_cd + dn["t_cd"]
                if cand_min < best_min:
                    best_min = cand_min
                    best_min_p = (p_node, w_cd)
            at_max[u] = best_max
            at_min[u] = best_min
            pred_max[u] = best_max_p
            pred_min[u] = best_min_p

    # Backward pass: RT_max (setup required time) and RT_min (hold required time)
    rt_max: dict[str, float] = {}
    rt_min: dict[str, float] = {}

    for u in reversed(topo):
        dn = dag_nodes[u]
        if len(adj[u]) == 0:
            if dn["role"] == "reg_launch":
                # Isolated register launch with no fanout -> default full clock period
                rt_max[u] = clock_period + g_t_skew - g_t_setup - g_uncertainty
                rt_min[u] = g_t_skew + g_t_hold + g_uncertainty
            else:
                cap_clk = dn["capture_clk"]
                rt_max[u] = clock_period + cap_clk - dn["t_setup"] - g_uncertainty
                rt_min[u] = cap_clk + dn["t_hold"] + g_uncertainty
        else:
            req_max = math.inf
            req_min = -math.inf
            for v, w_pd, w_cd in adj[u]:
                vn = dag_nodes[v]
                c_max = rt_max[v] - vn["t_pd"] - w_pd
                if c_max < req_max:
                    req_max = c_max
                c_min = rt_min[v] - vn["t_cd"] - w_cd
                if c_min > req_min:
                    req_min = c_min
            rt_max[u] = req_max
            rt_min[u] = req_min

    # Per-node slacks
    setup_slack: dict[str, float] = {u: rt_max[u] - at_max[u] for u in topo}
    hold_slack: dict[str, float] = {u: at_min[u] - rt_min[u] for u in topo}

    # Filter meaningful endpoints (exclude isolated launch-only reg if real endpoints exist)
    active_endpoints = [e for e in endpoints if dag_nodes[e]["role"] != "reg_launch"]
    if not active_endpoints:
        active_endpoints = list(endpoints)

    endpoint_reports: dict[str, dict[str, Any]] = {}
    ep_setup_slacks: list[float] = []
    ep_hold_slacks: list[float] = []
    failing_setup_eps: list[str] = []
    failing_hold_eps: list[str] = []

    worst_setup_ep = active_endpoints[0]
    worst_hold_ep = active_endpoints[0]

    for ep in active_endpoints:
        s_slk = setup_slack[ep]
        h_slk = hold_slack[ep]
        ep_setup_slacks.append(s_slk)
        ep_hold_slacks.append(h_slk)
        ep_label = dag_nodes[ep]["orig_id"]
        if s_slk < setup_slack[worst_setup_ep]:
            worst_setup_ep = ep
        if h_slk < hold_slack[worst_hold_ep]:
            worst_hold_ep = ep
        if s_slk < -1e-12:
            failing_setup_eps.append(ep_label)
        if h_slk < -1e-12:
            failing_hold_eps.append(ep_label)

        endpoint_reports[ep_label] = {
            "dag_node": ep,
            "role": dag_nodes[ep]["role"],
            "arrival_max": at_max[ep],
            "required_max": rt_max[ep],
            "setup_slack": s_slk,
            "setup_met": bool(s_slk >= -1e-12),
            "arrival_min": at_min[ep],
            "required_min": rt_min[ep],
            "hold_slack": h_slk,
            "hold_met": bool(h_slk >= -1e-12),
            "t_min_for_endpoint": clock_period - s_slk,
        }

    worst_setup_slack = min(ep_setup_slacks)
    wns = min(0.0, worst_setup_slack)
    tns = sum(min(0.0, s) for s in ep_setup_slacks)

    worst_hold_slack = min(ep_hold_slacks)
    hold_wns = min(0.0, worst_hold_slack)
    hold_tns = sum(min(0.0, s) for s in ep_hold_slacks)

    def _reconstruct_path(ep_key: str, pred_map: dict[str, tuple[str, float] | None], use_max: bool) -> tuple[list[str], list[str], float]:
        dag_path: list[str] = []
        orig_path: list[str] = []
        cur: str | None = ep_key
        edge_sum = 0.0
        while cur is not None:
            dag_path.append(cur)
            orig_path.append(dag_nodes[cur]["orig_id"])
            p_info = pred_map[cur]
            if p_info is not None:
                p_node, w = p_info
                edge_sum += w + (dag_nodes[cur]["t_pd"] if use_max else dag_nodes[cur]["t_cd"])
                cur = p_node
            else:
                # Startpoint contribution
                edge_sum += at_max[cur] if use_max else at_min[cur]
                cur = None
        dag_path.reverse()
        orig_path.reverse()
        return dag_path, orig_path, edge_sum

    crit_dag_path, crit_orig_path, crit_path_sum = _reconstruct_path(worst_setup_ep, pred_max, use_max=True)
    short_dag_path, short_orig_path, short_path_sum = _reconstruct_path(worst_hold_ep, pred_min, use_max=False)

    # Exact minimum achievable clock period T_min = T_clk - worst_setup_slack
    t_min_raw = clock_period - worst_setup_slack
    unit_sec = _TIME_UNIT_TO_SEC[time_unit]
    if t_min_raw > 1e-15:
        f_max_hz = 1.0 / (t_min_raw * unit_sec)
        f_max_mhz = f_max_hz / 1e6
        f_max_ghz = f_max_hz / 1e9
        t_min_positive = True
    else:
        f_max_hz = None
        f_max_mhz = None
        f_max_ghz = None
        t_min_positive = False

    # Independent verification of STA invariants
    crit_sum_ok = abs(crit_path_sum - at_max[worst_setup_ep]) < 1e-9
    short_sum_ok = abs(short_path_sum - at_min[worst_hold_ep]) < 1e-9
    crit_slack_invariant_ok = all(abs(setup_slack[u] - worst_setup_slack) < 1e-9 for u in crit_dag_path)
    hold_slack_invariant_ok = all(abs(hold_slack[u] - worst_hold_slack) < 1e-9 for u in short_dag_path)
    tmin_ok = abs((clock_period - t_min_raw) - worst_setup_slack) < 1e-9

    node_timing: dict[str, dict[str, Any]] = {}
    for u in topo:
        node_timing[u] = {
            "orig_id": dag_nodes[u]["orig_id"],
            "role": dag_nodes[u]["role"],
            "t_pd": dag_nodes[u]["t_pd"],
            "t_cd": dag_nodes[u]["t_cd"],
            "arrival_max": at_max[u],
            "required_max": rt_max[u],
            "setup_slack": setup_slack[u],
            "arrival_min": at_min[u],
            "required_min": rt_min[u],
            "hold_slack": hold_slack[u],
        }

    return {
        "ok": True,
        "action": "static_timing_analysis",
        "time_unit": time_unit,
        "clock_period": clock_period,
        "t_clk_q": g_t_clk_q,
        "t_clk_q_cd": g_t_clk_q_cd,
        "t_setup": g_t_setup,
        "t_hold": g_t_hold,
        "t_skew": g_t_skew,
        "clock_uncertainty": g_uncertainty,
        "topological_order": topo,
        "node_timing": node_timing,
        "endpoints": endpoint_reports,
        "worst_setup_slack": worst_setup_slack,
        "wns": wns,
        "tns": tns,
        "setup_met": bool(worst_setup_slack >= -1e-12),
        "failing_setup_endpoints": failing_setup_eps,
        "worst_hold_slack": worst_hold_slack,
        "hold_wns": hold_wns,
        "hold_tns": hold_tns,
        "hold_met": bool(worst_hold_slack >= -1e-12),
        "failing_hold_endpoints": failing_hold_eps,
        "timing_met": bool(worst_setup_slack >= -1e-12 and worst_hold_slack >= -1e-12),
        "critical_path": crit_orig_path,
        "critical_path_dag_nodes": crit_dag_path,
        "critical_path_arrival": at_max[worst_setup_ep],
        "shortest_path": short_orig_path,
        "shortest_path_dag_nodes": short_dag_path,
        "shortest_path_arrival": at_min[worst_hold_ep],
        "t_min": t_min_raw,
        "t_min_positive": t_min_positive,
        "f_max_hz": f_max_hz,
        "f_max_mhz": f_max_mhz,
        "f_max_ghz": f_max_ghz,
        "invariant_checks": {
            "critical_path_sum_matches_arrival": crit_sum_ok,
            "shortest_path_sum_matches_arrival": short_sum_ok,
            "critical_path_uniform_setup_slack": crit_slack_invariant_ok,
            "shortest_path_uniform_hold_slack": hold_slack_invariant_ok,
            "t_min_identity_exact": tmin_ok,
        },
        "verified": bool(crit_sum_ok and short_sum_ok and crit_slack_invariant_ok and hold_slack_invariant_ok and tmin_ok),
    }


# ===========================================================================
# ACTION 3: fsm_reachability_and_deadlock (Exact BFS + Iterative Tarjan SCC)
# ===========================================================================
def _lex_bool_guard(expr: str) -> list[tuple[str, str]]:
    """Safe deterministic tokenizer for Boolean guard predicates (!, ~, &, &&, |, ||, ^, (, ), idents, 0/1)."""
    items: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            items.append(("LPAREN", "("))
            i += 1
        elif ch == ")":
            items.append(("RPAREN", ")"))
            i += 1
        elif ch in ("!", "~"):
            items.append(("NOT", ch))
            i += 1
        elif ch == "&":
            if i + 1 < n and expr[i + 1] == "&":
                i += 2
            else:
                i += 1
            items.append(("AND", "&"))
        elif ch == "|":
            if i + 1 < n and expr[i + 1] == "|":
                i += 2
            else:
                i += 1
            items.append(("OR", "|"))
        elif ch == "^":
            items.append(("XOR", "^"))
            i += 1
        elif ch == "*":
            items.append(("CONST", "1"))
            i += 1
        elif ch.isalnum() or ch == "_":
            j = i + 1
            while j < n and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            word = expr[i:j]
            low = word.lower()
            if low in ("1", "true"):
                items.append(("CONST", "1"))
            elif low in ("0", "false"):
                items.append(("CONST", "0"))
            elif low == "not":
                items.append(("NOT", "not"))
            elif low == "and":
                items.append(("AND", "and"))
            elif low == "or":
                items.append(("OR", "or"))
            elif low == "xor":
                items.append(("XOR", "xor"))
            else:
                items.append(("VAR", word))
            i = j
        else:
            raise ValueError(f"Unsupported character {ch!r} in Boolean guard '{expr}'")
    return items


def _eval_bool_guard_satisfiability(guard_expr: str, input_vars: list[str]) -> tuple[bool, dict[str, int] | None]:
    """Safe recursive-descent Boolean guard evaluator over <= 10 input variables (ZERO eval/exec)."""
    lexemes = _lex_bool_guard(guard_expr)
    if not lexemes:
        return True, {v: 0 for v in input_vars}

    var_set = set(input_vars)
    for kind, val in lexemes:
        if kind == "VAR" and val not in var_set:
            raise ValueError(f"Boolean guard '{guard_expr}' references undeclared input variable '{val}'")

    # Parse into safe tuple AST once: ("CONST", 0/1), ("VAR", name), ("NOT", a), ("AND"|"OR"|"XOR", a, b)
    pos = 0

    def _parse_or() -> tuple[Any, ...]:
        nonlocal pos
        node = _parse_xor()
        while pos < len(lexemes) and lexemes[pos][0] == "OR":
            pos += 1
            node = ("OR", node, _parse_xor())
        return node

    def _parse_xor() -> tuple[Any, ...]:
        nonlocal pos
        node = _parse_and()
        while pos < len(lexemes) and lexemes[pos][0] == "XOR":
            pos += 1
            node = ("XOR", node, _parse_and())
        return node

    def _parse_and() -> tuple[Any, ...]:
        nonlocal pos
        node = _parse_not()
        while pos < len(lexemes) and lexemes[pos][0] == "AND":
            pos += 1
            node = ("AND", node, _parse_not())
        return node

    def _parse_not() -> tuple[Any, ...]:
        nonlocal pos
        if pos < len(lexemes) and lexemes[pos][0] == "NOT":
            pos += 1
            return ("NOT", _parse_not())
        return _parse_atom()

    def _parse_atom() -> tuple[Any, ...]:
        nonlocal pos
        if pos >= len(lexemes):
            raise ValueError(f"Unexpected end of Boolean guard '{guard_expr}'")
        kind, val = lexemes[pos]
        if kind == "LPAREN":
            pos += 1
            inner = _parse_or()
            if pos >= len(lexemes) or lexemes[pos][0] != "RPAREN":
                raise ValueError(f"Unmatched '(' in Boolean guard '{guard_expr}'")
            pos += 1
            return inner
        if kind == "CONST":
            pos += 1
            return ("CONST", 1 if val == "1" else 0)
        if kind == "VAR":
            pos += 1
            return ("VAR", val)
        raise ValueError(f"Unexpected syntax element '{val}' in Boolean guard '{guard_expr}'")

    ast_root = _parse_or()
    if pos != len(lexemes):
        raise ValueError(f"Trailing syntax element '{lexemes[pos][1]}' in Boolean guard '{guard_expr}'")

    def _eval_ast(node: tuple[Any, ...], env: dict[str, int]) -> int:
        op = node[0]
        if op == "CONST":
            return int(node[1])
        if op == "VAR":
            return env[node[1]]
        if op == "NOT":
            return 1 - _eval_ast(node[1], env)
        if op == "AND":
            return 1 if (_eval_ast(node[1], env) and _eval_ast(node[2], env)) else 0
        if op == "OR":
            return 1 if (_eval_ast(node[1], env) or _eval_ast(node[2], env)) else 0
        if op == "XOR":
            return _eval_ast(node[1], env) ^ _eval_ast(node[2], env)
        raise ValueError(f"Unknown guard AST op '{op}'")

    nv = len(input_vars)
    for mask in range(1 << nv):
        env = {input_vars[b]: ((mask >> (nv - 1 - b)) & 1) for b in range(nv)}
        if _eval_ast(ast_root, env) == 1:
            return True, env
    return False, None


def _tarjan_scc_iterative(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan's Strongly Connected Components algorithm (zero recursion overflow)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in nodes:
        if start in indices:
            continue
        # Call stack entries: (node, neighbor_iterator_index)
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj[v]
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def solve_fsm_reachability_and_deadlock(params: dict[str, Any]) -> dict[str, Any]:
    raw_states = _as_list(params.get("states"), "states", max_len=MAX_FSM_STATES)
    if len(raw_states) == 0:
        raise ValueError("Parameter 'states' must contain at least 1 state")
    states: list[str] = []
    state_set: set[str] = set()
    for i, st in enumerate(raw_states):
        sname = _as_str(st, f"states[{i}]")
        if sname in state_set:
            raise ValueError(f"Duplicate state name '{sname}'")
        state_set.add(sname)
        states.append(sname)

    initial_state = _as_str(params.get("initial_state", params.get("init")), "initial_state")
    if initial_state not in state_set:
        raise ValueError(f"initial_state '{initial_state}' is not in declared states")

    raw_bad = _as_list(
        params.get("bad_states", params.get("unsafe_states", params.get("error_states", []))),
        "bad_states",
        default=[],
        max_len=MAX_FSM_BAD_STATES,
    )
    bad_states: list[str] = []
    bad_set: set[str] = set()
    for i, b in enumerate(raw_bad):
        bname = _as_str(b, f"bad_states[{i}]")
        if bname not in state_set:
            raise ValueError(f"bad_states[{i}] ('{bname}') is not in declared states")
        if bname not in bad_set:
            bad_set.add(bname)
            bad_states.append(bname)

    raw_acc = _as_list(
        params.get("accepting_states", params.get("good_states", [])),
        "accepting_states",
        default=[],
        max_len=MAX_FSM_STATES,
    )
    accepting_set: set[str] = set()
    for i, a in enumerate(raw_acc):
        aname = _as_str(a, f"accepting_states[{i}]")
        if aname not in state_set:
            raise ValueError(f"accepting_states[{i}] ('{aname}') is not in declared states")
        accepting_set.add(aname)

    input_vars_raw = params.get("input_vars", params.get("guard_vars"))
    input_vars: list[str] = []
    if input_vars_raw is not None:
        iv_list = _as_list(input_vars_raw, "input_vars", max_len=MAX_GUARD_VARS)
        input_vars = [_as_str(v, f"input_vars[{i}]") for i, v in enumerate(iv_list)]
    eval_bool_guards = _as_bool(
        params.get("evaluate_boolean_guards"),
        "evaluate_boolean_guards",
        default=bool(input_vars),
    )

    raw_transitions = _as_list(params.get("transitions", []), "transitions", max_len=MAX_FSM_TRANSITIONS)
    active_transitions: list[dict[str, Any]] = []
    disabled_transitions: list[dict[str, Any]] = []
    adj_edges: dict[str, list[dict[str, Any]]] = {s: [] for s in states}
    adj_nodes: dict[str, list[str]] = {s: [] for s in states}

    for idx, t in enumerate(raw_transitions):
        if not isinstance(t, dict):
            raise ValueError(f"transitions[{idx}] must be an object")
        src = _as_str(t.get("src", t.get("from", t.get("source", t.get("state")))), f"transitions[{idx}].src")
        dst = _as_str(t.get("dst", t.get("to", t.get("target", t.get("next_state")))), f"transitions[{idx}].dst")
        if src not in state_set:
            raise ValueError(f"transitions[{idx}]: unknown source state '{src}'")
        if dst not in state_set:
            raise ValueError(f"transitions[{idx}]: unknown destination state '{dst}'")
        guard = _as_str(
            t.get("guard", t.get("input", t.get("predicate", t.get("condition", t.get("event", "*"))))),
            f"transitions[{idx}].guard",
            default="*",
        )
        enabled = _as_bool(t.get("enabled"), f"transitions[{idx}].enabled", default=True)
        witness: dict[str, int] | None = None

        if not enabled or guard.lower() in ("false", "contradiction"):
            enabled = False
        elif eval_bool_guards:
            sat, witness = _eval_bool_guard_satisfiability(guard, input_vars)
            enabled = sat

        rec = {
            "index": idx,
            "src": src,
            "dst": dst,
            "guard": guard,
            "enabled": enabled,
            "guard_witness": witness,
        }
        if "output" in t and t["output"] is not None:
            rec["output"] = _as_str(t["output"], f"transitions[{idx}].output", allow_empty=True)

        if enabled:
            active_transitions.append(rec)
            adj_edges[src].append(rec)
            adj_nodes[src].append(dst)
        else:
            disabled_transitions.append(rec)

    # Exact BFS from initial_state
    dist: dict[str, int] = {initial_state: 0}
    parent_edge: dict[str, dict[str, Any] | None] = {initial_state: None}
    bfs_order: list[str] = []
    q: deque[str] = deque([initial_state])

    while q:
        u = q.popleft()
        bfs_order.append(u)
        for edge in adj_edges[u]:
            v = edge["dst"]
            if v not in dist:
                dist[v] = dist[u] + 1
                parent_edge[v] = edge
                q.append(v)

    reachable_set = set(bfs_order)
    unreachable_states = [s for s in states if s not in reachable_set]

    # Deadlock / sink states (zero active outgoing transitions)
    all_deadlock_states = [s for s in states if len(adj_edges[s]) == 0]
    reachable_deadlock_states = [s for s in bfs_order if len(adj_edges[s]) == 0]

    # Safety check & shortest counterexample traces to all reachable bad states
    reachable_bad_states = [s for s in bfs_order if s in bad_set]
    safety_holds = len(reachable_bad_states) == 0

    def _reconstruct_trace(target: str) -> dict[str, Any]:
        edges_rev: list[dict[str, Any]] = []
        states_rev: list[str] = [target]
        cur = target
        while parent_edge[cur] is not None:
            e = parent_edge[cur]
            assert e is not None
            edges_rev.append(e)
            cur = e["src"]
            states_rev.append(cur)
        edges_rev.reverse()
        states_rev.reverse()
        steps = [
            {
                "step": i,
                "src": e["src"],
                "guard": e["guard"],
                "dst": e["dst"],
                "guard_witness": e["guard_witness"],
            }
            for i, e in enumerate(edges_rev)
        ]
        return {
            "target_bad_state": target,
            "length": len(steps),
            "states": states_rev,
            "transitions": steps,
        }

    bad_state_traces: dict[str, dict[str, Any]] = {bs: _reconstruct_trace(bs) for bs in reachable_bad_states}
    shortest_counterexample = bad_state_traces[reachable_bad_states[0]] if reachable_bad_states else None

    # Independently replay/verify counterexample trace against active transition table
    active_edge_keys = {(e["src"], e["guard"], e["dst"]) for e in active_transitions}
    trace_verified = True
    if shortest_counterexample is not None:
        st_seq = shortest_counterexample["states"]
        tr_seq = shortest_counterexample["transitions"]
        if not st_seq or st_seq[0] != initial_state or st_seq[-1] not in bad_set or len(st_seq) != len(tr_seq) + 1:
            trace_verified = False
        else:
            for i, step in enumerate(tr_seq):
                if step["src"] != st_seq[i] or step["dst"] != st_seq[i + 1]:
                    trace_verified = False
                    break
                if (step["src"], step["guard"], step["dst"]) not in active_edge_keys:
                    trace_verified = False
                    break

    # Iterative Tarjan SCC on reachable subgraph
    reach_adj: dict[str, list[str]] = {
        u: [e["dst"] for e in adj_edges[u] if e["dst"] in reachable_set] for u in bfs_order
    }
    raw_sccs = _tarjan_scc_iterative(bfs_order, reach_adj)
    # Deterministic ordering of SCCs
    sorted_sccs = [sorted(comp) for comp in raw_sccs]
    sorted_sccs.sort(key=lambda c: (dist[c[0]], c[0]))

    state_to_scc: dict[str, int] = {}
    for scc_id, comp in enumerate(sorted_sccs):
        for s in comp:
            state_to_scc[s] = scc_id

    # Reverse BFS on reachable subgraph from initial_state for exact resetability
    rev_reach_adj: dict[str, list[str]] = {u: [] for u in bfs_order}
    for u in bfs_order:
        for v in reach_adj[u]:
            rev_reach_adj[v].append(u)
    can_return: set[str] = {initial_state}
    rq: deque[str] = deque([initial_state])
    while rq:
        u = rq.popleft()
        for prev in rev_reach_adj[u]:
            if prev not in can_return:
                can_return.add(prev)
                rq.append(prev)
    states_unable_to_reset = [s for s in bfs_order if s not in can_return]

    scc_reports: list[dict[str, Any]] = []
    terminal_sink_sccs: list[dict[str, Any]] = []
    terminal_trap_sccs: list[dict[str, Any]] = []

    for scc_id, comp in enumerate(sorted_sccs):
        comp_set = set(comp)
        has_outgoing_external = any(
            v not in comp_set for u in comp for v in reach_adj[u]
        )
        has_self_loop = any(u in reach_adj[u] for u in comp)
        has_cycle = (len(comp) > 1) or has_self_loop
        is_terminal = not has_outgoing_external
        contains_initial = initial_state in comp_set
        can_reach_init = any(u in can_return for u in comp)
        contains_accepting = bool(accepting_set and any(u in accepting_set for u in comp))
        info = {
            "id": scc_id,
            "states": comp,
            "size": len(comp),
            "has_cycle": has_cycle,
            "is_terminal_sink_scc": is_terminal,
            "contains_initial": contains_initial,
            "can_reach_initial": can_reach_init,
            "contains_accepting": contains_accepting,
        }
        scc_reports.append(info)
        if is_terminal:
            terminal_sink_sccs.append(info)
            if not contains_initial:
                terminal_trap_sccs.append(info)

    is_strongly_connected = len(sorted_sccs) == 1
    is_resettable_to_initial = len(states_unable_to_reset) == 0
    # Liveness: no reachable deadlocks AND (if accepting_states provided, every terminal sink SCC contains an accepting state)
    liveness_accepting_ok = True
    if accepting_set:
        liveness_accepting_ok = all(s["contains_accepting"] for s in terminal_sink_sccs)
    is_live = (len(reachable_deadlock_states) == 0) and liveness_accepting_ok

    # Optional input alphabet completeness / determinism audit
    alphabet_audit: dict[str, Any] | None = None
    if params.get("input_alphabet") is not None:
        alpha_raw = _as_list(params.get("input_alphabet"), "input_alphabet", max_len=128)
        alpha = [_as_str(a, f"input_alphabet[{i}]") for i, a in enumerate(alpha_raw)]
        missing_pairs: list[dict[str, str]] = []
        nondet_pairs: list[dict[str, Any]] = []
        for s in bfs_order:
            for sym in alpha:
                matching = [e["dst"] for e in adj_edges[s] if e["guard"] in (sym, "*")]
                if len(matching) == 0:
                    missing_pairs.append({"state": s, "input": sym})
                elif len(set(matching)) > 1:
                    nondet_pairs.append({"state": s, "input": sym, "destinations": sorted(set(matching))})
        alphabet_audit = {
            "alphabet": alpha,
            "is_complete_on_reachable": len(missing_pairs) == 0,
            "is_deterministic_on_reachable": len(nondet_pairs) == 0,
            "missing_transitions": missing_pairs,
            "nondeterministic_transitions": nondet_pairs,
        }

    # Invariant checks: SCC partition covers reachable_set disjointly; BFS distance triangle inequality
    scc_union = [s for comp in sorted_sccs for s in comp]
    scc_partition_ok = (len(scc_union) == len(bfs_order)) and (set(scc_union) == reachable_set)
    bfs_dist_ok = all(dist[v] <= dist[u] + 1 for u in bfs_order for v in reach_adj[u])
    reset_scc_equiv_ok = (is_strongly_connected == is_resettable_to_initial)

    out: dict[str, Any] = {
        "ok": True,
        "action": "fsm_reachability_and_deadlock",
        "initial_state": initial_state,
        "total_states": len(states),
        "active_transitions_count": len(active_transitions),
        "disabled_transitions_count": len(disabled_transitions),
        "reachable_states": bfs_order,
        "reachable_count": len(bfs_order),
        "unreachable_states": unreachable_states,
        "unreachable_count": len(unreachable_states),
        "distances_from_initial": dist,
        "max_bfs_depth": max(dist.values()) if dist else 0,
        "deadlock_states": reachable_deadlock_states,
        "all_deadlock_states": all_deadlock_states,
        "has_reachable_deadlock": len(reachable_deadlock_states) > 0,
        "bad_states": bad_states,
        "reachable_bad_states": reachable_bad_states,
        "safety_holds": safety_holds,
        "shortest_counterexample": shortest_counterexample,
        "bad_state_traces": bad_state_traces,
        "sccs": scc_reports,
        "scc_count": len(scc_reports),
        "terminal_sink_sccs": terminal_sink_sccs,
        "terminal_trap_sccs": terminal_trap_sccs,
        "is_strongly_connected": is_strongly_connected,
        "is_resettable_to_initial": is_resettable_to_initial,
        "states_unable_to_reset": states_unable_to_reset,
        "is_live": is_live,
        "invariant_checks": {
            "scc_partition_exact": scc_partition_ok,
            "bfs_shortest_path_triangle_inequality": bfs_dist_ok,
            "counterexample_replay_verified": trace_verified,
            "strongly_connected_iff_resettable": reset_scc_equiv_ok,
        },
        "verified": bool(scc_partition_ok and bfs_dist_ok and trace_verified and reset_scc_equiv_ok),
    }
    if alphabet_audit is not None:
        out["alphabet_audit"] = alphabet_audit
    return out


# ===========================================================================
# ACTION 4: cdc_hazard_and_mtbf_audit (Multi-Clock CDC & Metastability MTBF)
# ===========================================================================
def _parse_time_seconds(
    obj: dict[str, Any],
    base_name: str,
    *,
    default_s: float | None = None,
    strict_pos: bool = False,
) -> float | None:
    """Parse time value given in seconds (`_s`), nanoseconds (`_ns`), or picoseconds (`_ps`)."""
    candidates = [
        (f"{base_name}_s", 1.0),
        (f"{base_name}_ms", 1e-3),
        (f"{base_name}_us", 1e-6),
        (f"{base_name}_ns", 1e-9),
        (f"{base_name}_ps", 1e-12),
        (base_name, 1.0),
    ]
    for key, scale in candidates:
        if key in obj and obj[key] is not None:
            val = _as_float(obj[key], key, min_val=0.0, strict_min=strict_pos, max_val=1e18)
            return val * scale
    return default_s


def _compute_mtbf_exact(
    t_res_s: float,
    tau_s: float,
    t0_s: float,
    f_clk_hz: float,
    f_data_hz: float,
) -> dict[str, Any]:
    """Exact overflow-safe metastability MTBF = exp(t_res / tau) / (T_0 * f_clk * f_data)."""
    if tau_s <= 0.0:
        raise ValueError("Metastability time constant tau must be > 0")
    if t0_s <= 0.0:
        raise ValueError("Metastability aperture window T_0 must be > 0")
    if f_clk_hz <= 0.0:
        raise ValueError("Destination clock frequency f_clk must be > 0")
    if f_data_hz <= 0.0:
        raise ValueError("Data toggle rate f_data must be > 0")
    if t_res_s < 0.0:
        raise ValueError("Resolution time t_res must be >= 0")

    exponent = t_res_s / tau_s
    denom = t0_s * f_clk_hz * f_data_hz
    ln_mtbf_s = exponent - math.log(denom)
    log10_mtbf_s = ln_mtbf_s / math.log(10.0)
    log10_mtbf_yr = log10_mtbf_s - math.log10(SECONDS_PER_YEAR)

    overflow_clamped = ln_mtbf_s > 690.0
    if overflow_clamped:
        mtbf_s = math.exp(690.0)
        mtbf_yr = mtbf_s / SECONDS_PER_YEAR
    else:
        mtbf_s = math.exp(ln_mtbf_s)
        mtbf_yr = mtbf_s / SECONDS_PER_YEAR

    return {
        "t_res_s": t_res_s,
        "t_res_ps": t_res_s * 1e12,
        "tau_s": tau_s,
        "tau_ps": tau_s * 1e12,
        "T_0_s": t0_s,
        "T_0_ps": t0_s * 1e12,
        "f_clk_hz": f_clk_hz,
        "f_data_hz": f_data_hz,
        "exponent_t_res_over_tau": exponent,
        "ln_mtbf_seconds": ln_mtbf_s,
        "log10_mtbf_seconds": log10_mtbf_s,
        "log10_mtbf_years": log10_mtbf_yr,
        "mtbf_seconds": mtbf_s,
        "mtbf_years": mtbf_yr,
        "mtbf_overflow_clamped": overflow_clamped,
    }


def solve_cdc_hazard_and_mtbf_audit(params: dict[str, Any]) -> dict[str, Any]:
    # 1. Parse clock domains
    raw_clocks = params.get("clocks")
    if raw_clocks is None:
        raise ValueError("Missing required parameter 'clocks'")
    clocks: dict[str, dict[str, Any]] = {}
    if isinstance(raw_clocks, dict):
        if len(raw_clocks) == 0 or len(raw_clocks) > MAX_CDC_CLOCKS:
            raise ValueError(f"'clocks' must contain between 1 and {MAX_CDC_CLOCKS} domains")
        clock_items = list(raw_clocks.items())
    elif isinstance(raw_clocks, list):
        if len(raw_clocks) == 0 or len(raw_clocks) > MAX_CDC_CLOCKS:
            raise ValueError(f"'clocks' must contain between 1 and {MAX_CDC_CLOCKS} domains")
        clock_items = []
        for i, c in enumerate(raw_clocks):
            if not isinstance(c, dict):
                raise ValueError(f"clocks[{i}] must be an object")
            cname = _as_str(c.get("name", c.get("id")), f"clocks[{i}].name")
            clock_items.append((cname, c))
    else:
        raise ValueError("'clocks' must be a dict or list of clock objects")

    for cname_raw, cspec in clock_items:
        cname = _as_str(cname_raw, "clock name")
        if isinstance(cspec, (int, float)) and not isinstance(cspec, bool):
            freq_hz = _as_float(cspec, f"clocks['{cname}']", strict_min=True, min_val=0.0, max_val=1e15)
            sync_group = cname
        elif isinstance(cspec, dict):
            if cspec.get("freq_hz") is not None:
                freq_hz = _as_float(cspec["freq_hz"], f"clocks['{cname}'].freq_hz", strict_min=True, min_val=0.0, max_val=1e15)
            elif cspec.get("freq_mhz") is not None:
                freq_hz = _as_float(cspec["freq_mhz"], f"clocks['{cname}'].freq_mhz", strict_min=True, min_val=0.0, max_val=1e9) * 1e6
            elif cspec.get("freq_ghz") is not None:
                freq_hz = _as_float(cspec["freq_ghz"], f"clocks['{cname}'].freq_ghz", strict_min=True, min_val=0.0, max_val=1e6) * 1e9
            elif cspec.get("period_ns") is not None:
                p_ns = _as_float(cspec["period_ns"], f"clocks['{cname}'].period_ns", strict_min=True, min_val=0.0, max_val=1e12)
                freq_hz = 1e9 / p_ns
            elif cspec.get("period_ps") is not None:
                p_ps = _as_float(cspec["period_ps"], f"clocks['{cname}'].period_ps", strict_min=True, min_val=0.0, max_val=1e15)
                freq_hz = 1e12 / p_ps
            elif cspec.get("period_s") is not None:
                p_s = _as_float(cspec["period_s"], f"clocks['{cname}'].period_s", strict_min=True, min_val=0.0, max_val=1e6)
                freq_hz = 1.0 / p_s
            else:
                raise ValueError(f"clocks['{cname}'] must specify freq_hz, freq_mhz, freq_ghz, period_ns, period_ps, or period_s")
            sync_group = _as_str(cspec.get("sync_group"), f"clocks['{cname}'].sync_group", default=cname)
        else:
            raise ValueError(f"clocks['{cname}'] must be a dict or numeric frequency in Hz")

        clocks[cname] = {
            "name": cname,
            "freq_hz": freq_hz,
            "period_s": 1.0 / freq_hz,
            "sync_group": sync_group,
        }

    # 2. Parse MTBF technology parameters
    mtbf_cfg = params.get("mtbf_params", {})
    if mtbf_cfg is None:
        mtbf_cfg = {}
    if not isinstance(mtbf_cfg, dict):
        raise ValueError("'mtbf_params' must be an object")
    # Allow top-level overrides as well
    merged_mtbf = {**mtbf_cfg}
    for k in ("tau_s", "tau_ps", "tau_ns", "tau", "T_0_s", "T_0_ps", "T_0_ns", "T_0", "t0_s", "t0_ps", "t0", "t_res_s", "t_res_ps", "t_res_ns", "t_res", "t_setup_sync_s", "t_setup_sync_ps", "t_setup_sync_ns", "t_clk_q_sync_s", "t_clk_q_sync_ps", "t_clk_q_sync_ns", "min_sync_stages", "mtbf_target_years"):
        if k in params and params[k] is not None and k not in merged_mtbf:
            merged_mtbf[k] = params[k]

    tau_s = _parse_time_seconds(merged_mtbf, "tau", default_s=25e-12, strict_pos=True)
    assert tau_s is not None
    t0_s = _parse_time_seconds(merged_mtbf, "T_0", default_s=None, strict_pos=True)
    if t0_s is None:
        t0_s = _parse_time_seconds(merged_mtbf, "t0", default_s=100e-12, strict_pos=True)
    assert t0_s is not None
    default_t_res_s = _parse_time_seconds(merged_mtbf, "t_res", default_s=None, strict_pos=False)
    t_setup_sync_s = _parse_time_seconds(merged_mtbf, "t_setup_sync", default_s=50e-12, strict_pos=False)
    assert t_setup_sync_s is not None
    t_clk_q_sync_s = _parse_time_seconds(merged_mtbf, "t_clk_q_sync", default_s=50e-12, strict_pos=False)
    assert t_clk_q_sync_s is not None
    min_sync_stages = _as_int(merged_mtbf.get("min_sync_stages"), "min_sync_stages", default=2, min_val=2, max_val=8)
    mtbf_target_years = _as_float(
        merged_mtbf.get("mtbf_target_years"), "mtbf_target_years", default=100.0, strict_min=True, min_val=0.0, max_val=1e30
    )

    # 3. Parse flip-flops and combinational nodes
    raw_ffs = _as_list(params.get("flip_flops", params.get("registers", params.get("ffs"))), "flip_flops", max_len=MAX_CDC_NODES)
    if len(raw_ffs) == 0:
        raise ValueError("Parameter 'flip_flops' must contain at least 1 flip-flop")

    ffs: dict[str, dict[str, Any]] = {}
    ff_order: list[str] = []
    for i, ff in enumerate(raw_ffs):
        if not isinstance(ff, dict):
            raise ValueError(f"flip_flops[{i}] must be an object")
        fid = _as_str(ff.get("id", ff.get("name")), f"flip_flops[{i}].id")
        if fid in ffs:
            raise ValueError(f"Duplicate flip-flop id '{fid}'")
        clk = _as_str(ff.get("clock", ff.get("domain", ff.get("clock_domain"))), f"flip_flops['{fid}'].clock")
        if clk not in clocks:
            raise ValueError(f"flip_flops['{fid}'] references undeclared clock domain '{clk}'")
        role = _as_str(ff.get("role"), f"flip_flops['{fid}'].role", default="data").lower()
        is_sync_flag = _as_bool(
            ff.get("is_synchronizer"),
            f"flip_flops['{fid}'].is_synchronizer",
            default=(role.startswith("sync") or ff.get("sync_stage") is not None),
        )
        sync_stage = None
        if ff.get("sync_stage") is not None:
            sync_stage = _as_int(ff["sync_stage"], f"flip_flops['{fid}'].sync_stage", min_val=1, max_val=8)
        elif role == "sync_ff1":
            sync_stage = 1
        elif role == "sync_ff2":
            sync_stage = 2
        elif role == "sync_ff3":
            sync_stage = 3

        f_data_hz: float | None = None
        if ff.get("f_data_hz") is not None or ff.get("data_toggle_hz") is not None:
            f_data_hz = _as_float(
                ff.get("f_data_hz", ff.get("data_toggle_hz")),
                f"flip_flops['{fid}'].f_data_hz",
                strict_min=True,
                min_val=0.0,
                max_val=1e15,
            )
        elif ff.get("f_data_mhz") is not None:
            f_data_hz = _as_float(ff["f_data_mhz"], f"flip_flops['{fid}'].f_data_mhz", strict_min=True, min_val=0.0, max_val=1e9) * 1e6

        ff_t_res_s = _parse_time_seconds(ff, "t_res", default_s=None, strict_pos=False)

        ffs[fid] = {
            "id": fid,
            "clock": clk,
            "sync_group": clocks[clk]["sync_group"],
            "role": role,
            "is_synchronizer": is_sync_flag,
            "sync_stage": sync_stage,
            "f_data_hz": f_data_hz,
            "t_res_s": ff_t_res_s,
        }
        ff_order.append(fid)

    raw_combs = _as_list(params.get("comb_nodes", params.get("combinational_nodes", [])), "comb_nodes", default=[], max_len=MAX_CDC_NODES)
    combs: dict[str, dict[str, Any]] = {}
    for i, c in enumerate(raw_combs):
        if isinstance(c, str):
            cid = _as_str(c, f"comb_nodes[{i}]")
            op = "COMB"
            delay_s = 0.0
        elif isinstance(c, dict):
            cid = _as_str(c.get("id", c.get("name")), f"comb_nodes[{i}].id")
            op = _as_str(c.get("op", c.get("gate", "COMB")), f"comb_nodes['{cid}'].op", default="COMB").upper()
            delay_s = _parse_time_seconds(c, "delay", default_s=0.0, strict_pos=False) or 0.0
        else:
            raise ValueError(f"comb_nodes[{i}] must be a string or object")
        if cid in ffs or cid in combs:
            raise ValueError(f"Duplicate node id '{cid}' across flip_flops and comb_nodes")
        combs[cid] = {"id": cid, "op": op, "delay_s": delay_s}

    if len(ffs) + len(combs) > MAX_CDC_NODES:
        raise ValueError(f"Total CDC netlist nodes exceed cap {MAX_CDC_NODES}")

    all_nodes = set(ffs.keys()) | set(combs.keys())
    raw_edges = _as_list(params.get("edges", params.get("connections", [])), "edges", max_len=MAX_CDC_EDGES)
    adj: dict[str, list[str]] = {n: [] for n in all_nodes}
    rev_adj: dict[str, list[str]] = {n: [] for n in all_nodes}

    for i, e in enumerate(raw_edges):
        if isinstance(e, list) and len(e) == 2:
            u = _as_str(e[0], f"edges[{i}][0]")
            v = _as_str(e[1], f"edges[{i}][1]")
        elif isinstance(e, dict):
            u = _as_str(e.get("from", e.get("src", e.get("u"))), f"edges[{i}].from")
            v = _as_str(e.get("to", e.get("dst", e.get("v"))), f"edges[{i}].to")
        else:
            raise ValueError(f"edges[{i}] must be [src, dst] or {{from, to}}")
        if u not in all_nodes:
            raise ValueError(f"edges[{i}]: unknown source node '{u}'")
        if v not in all_nodes:
            raise ValueError(f"edges[{i}]: unknown destination node '{v}'")
        adj[u].append(v)
        rev_adj[v].append(u)

    # Check combinational subgraph for cycles fail-closed
    comb_in_deg = {c: 0 for c in combs}
    for c in combs:
        for nxt in adj[c]:
            if nxt in combs:
                comb_in_deg[nxt] += 1
    cq: deque[str] = deque(c for c, d in comb_in_deg.items() if d == 0)
    visited_c = 0
    while cq:
        u = cq.popleft()
        visited_c += 1
        for nxt in adj[u]:
            if nxt in combs:
                comb_in_deg[nxt] -= 1
                if comb_in_deg[nxt] == 0:
                    cq.append(nxt)
    if visited_c != len(combs):
        cyc = sorted(c for c, d in comb_in_deg.items() if d > 0)
        raise ValueError(f"Combinational cycle detected in CDC netlist involving: {cyc[:12]}")

    # 4. Enumerate all FF -> [comb_path] -> FF paths
    # For each source FF, BFS/DFS through comb_nodes (DAG) to every directly reachable destination FF
    ff_paths: list[dict[str, Any]] = []
    for src_ff in ff_order:
        # Track shortest/distinct comb paths up to destination FFs
        stack: list[tuple[str, list[str]]] = [(nxt, []) for nxt in adj[src_ff]]
        seen_dest_with_comb: set[tuple[str, tuple[str, ...]]] = set()
        while stack:
            node, cpath = stack.pop()
            if node in ffs:
                key = (node, tuple(cpath))
                if key not in seen_dest_with_comb:
                    seen_dest_with_comb.add(key)
                    ff_paths.append({"src_ff": src_ff, "dst_ff": node, "comb_path": list(cpath)})
            else:
                new_cpath = cpath + [node]
                for nxt in adj[node]:
                    stack.append((nxt, new_cpath))

    # 5. Identify async CDC crossings & trace synchronizer chains
    def _trace_sync_chain(start_ff: str) -> tuple[list[str], float]:
        """Trace pure same-domain FF->FF synchronizer chain starting at start_ff."""
        dom = ffs[start_ff]["clock"]
        explicit_sync_mode = bool(ffs[start_ff]["is_synchronizer"])
        chain = [start_ff]
        cur = start_ff
        visited_chain = {start_ff}
        while len(chain) < 12:
            # Find pure same-domain direct FF successors with single fanin from cur (no comb logic!)
            pure_next = [
                nxt
                for nxt in adj[cur]
                if nxt in ffs
                and ffs[nxt]["clock"] == dom
                and nxt not in visited_chain
                and len(rev_adj[nxt]) == 1
                and rev_adj[nxt][0] == cur
                and (not explicit_sync_mode or ffs[nxt]["is_synchronizer"])
            ]
            non_sync_fanout = [nxt for nxt in adj[cur] if nxt not in pure_next]
            if len(pure_next) == 1 and (len(non_sync_fanout) == 0 or (explicit_sync_mode and ffs[pure_next[0]]["is_synchronizer"])):
                nxt_ff = pure_next[0]
                chain.append(nxt_ff)
                visited_chain.add(nxt_ff)
                cur = nxt_ff
            else:
                break
        # Compute inter-stage resolution time
        stage_t_res_s = ffs[start_ff]["t_res_s"]
        if stage_t_res_s is None:
            if default_t_res_s is not None:
                stage_t_res_s = default_t_res_s
            else:
                t_clk_dest = clocks[dom]["period_s"]
                stage_t_res_s = max(0.0, t_clk_dest - t_setup_sync_s - t_clk_q_sync_s)
        return chain, stage_t_res_s

    crossings: list[dict[str, Any]] = []
    hazards: list[dict[str, Any]] = []
    sync_outputs_by_crossing: list[tuple[int, str, str, str]] = []  # (cross_idx, src_ff, dst_domain, sync_exit_ff)

    # Deduplicate same (src_ff, dst_ff) merging comb paths if multiple comb paths exist
    grouped_cross: dict[tuple[str, str], list[list[str]]] = {}
    for p in ff_paths:
        sf, df = p["src_ff"], p["dst_ff"]
        if ffs[sf]["sync_group"] != ffs[df]["sync_group"]:
            grouped_cross.setdefault((sf, df), []).append(p["comb_path"])

    for c_idx, ((sf, df), cpaths) in enumerate(sorted(grouped_cross.items())):
        src_clk = ffs[sf]["clock"]
        dst_clk = ffs[df]["clock"]
        has_comb_before_ff1 = any(len(cp) > 0 for cp in cpaths)
        comb_nodes_before = sorted({n for cp in cpaths for n in cp})

        sync_chain, stage_t_res_s = _trace_sync_chain(df)
        sync_stages = len(sync_chain)
        is_synchronized = sync_stages >= min_sync_stages

        f_clk_dest = clocks[dst_clk]["freq_hz"]
        f_data = ffs[sf]["f_data_hz"]
        if f_data is None:
            f_data = clocks[src_clk]["freq_hz"] / 2.0  # Worst-case Nyquist toggle rate

        # Total resolution time across (sync_stages - 1) inter-FF metastability windows
        if sync_stages >= 2:
            total_t_res_s = (sync_stages - 1) * stage_t_res_s
        else:
            total_t_res_s = 0.0

        mtbf_info = _compute_mtbf_exact(total_t_res_s, tau_s, t0_s, f_clk_dest, f_data)
        mtbf_met = bool(mtbf_info["log10_mtbf_years"] >= math.log10(mtbf_target_years))

        crossing_hazards: list[str] = []
        if has_comb_before_ff1:
            crossing_hazards.append("COMB_LOGIC_BEFORE_SYNC_FF1")
            hazards.append(
                {
                    "type": "COMB_LOGIC_BEFORE_SYNC_FF1",
                    "severity": "CRITICAL",
                    "src_ff": sf,
                    "src_clock": src_clk,
                    "dst_ff": df,
                    "dst_clock": dst_clk,
                    "comb_nodes": comb_nodes_before,
                    "detail": (
                        f"Combinational logic {comb_nodes_before} drives CDC capture flip-flop '{df}' "
                        f"from '{sf}' ({src_clk} -> {dst_clk}), creating glitch-induced metastability hazard."
                    ),
                }
            )
        if not is_synchronized:
            htype = "UNSYNCHRONIZED_CDC_CROSSING" if sync_stages <= 1 else "INSUFFICIENT_SYNC_STAGES"
            crossing_hazards.append(htype)
            hazards.append(
                {
                    "type": htype,
                    "severity": "CRITICAL",
                    "src_ff": sf,
                    "src_clock": src_clk,
                    "dst_ff": df,
                    "dst_clock": dst_clk,
                    "sync_stages_found": sync_stages,
                    "min_sync_stages_required": min_sync_stages,
                    "detail": (
                        f"Crossing '{sf}' ({src_clk}) -> '{df}' ({dst_clk}) has only {sync_stages} "
                        f"pure synchronizer stage(s); minimum required is {min_sync_stages}."
                    ),
                }
            )
        elif not mtbf_met:
            crossing_hazards.append("INSUFFICIENT_MTBF")
            hazards.append(
                {
                    "type": "INSUFFICIENT_MTBF",
                    "severity": "HIGH",
                    "src_ff": sf,
                    "src_clock": src_clk,
                    "dst_ff": df,
                    "dst_clock": dst_clk,
                    "log10_mtbf_years": mtbf_info["log10_mtbf_years"],
                    "mtbf_target_years": mtbf_target_years,
                    "detail": (
                        f"Synchronized crossing '{sf}' -> '{df}' MTBF (10^{mtbf_info['log10_mtbf_years']:.2f} yr) "
                        f"is below target {mtbf_target_years} yr."
                    ),
                }
            )

        sync_exit_ff = sync_chain[-1]
        sync_outputs_by_crossing.append((c_idx, sf, dst_clk, sync_exit_ff))
        crossings.append(
            {
                "id": c_idx,
                "src_ff": sf,
                "src_clock": src_clk,
                "dst_ff": df,
                "dst_clock": dst_clk,
                "has_comb_before_ff1": has_comb_before_ff1,
                "comb_nodes_before_ff1": comb_nodes_before,
                "sync_chain": sync_chain,
                "sync_stages": sync_stages,
                "is_synchronized": is_synchronized,
                "mtbf": mtbf_info,
                "mtbf_met": mtbf_met,
                "hazards": crossing_hazards,
            }
        )

    # 6. Multi-bit bus CDC coherency audit (Gray-code vs Binary vs Handshake/FIFO)
    raw_buses = _as_list(params.get("buses", []), "buses", default=[], max_len=MAX_CDC_BUSES)
    bus_audits: list[dict[str, Any]] = []
    gray_valid_exit_ffs: set[tuple[str, str]] = set()  # pairs of exit FFs belonging to a valid Gray bus

    crossings_by_src: dict[str, list[dict[str, Any]]] = {}
    for cr in crossings:
        crossings_by_src.setdefault(cr["src_ff"], []).append(cr)

    for b_idx, b in enumerate(raw_buses):
        if not isinstance(b, dict):
            raise ValueError(f"buses[{b_idx}] must be an object")
        bname = _as_str(b.get("name", b.get("id", f"bus_{b_idx}")), f"buses[{b_idx}].name")
        raw_bits = _as_list(b.get("bits", b.get("source_ffs", b.get("signals"))), f"buses['{bname}'].bits", max_len=MAX_CDC_NODES)
        if len(raw_bits) < 2:
            raise ValueError(f"buses['{bname}'] must contain at least 2 bit flip-flops")
        bit_ffs = [_as_str(x, f"buses['{bname}'].bits[{j}]") for j, x in enumerate(raw_bits)]
        for bf in bit_ffs:
            if bf not in ffs:
                raise ValueError(f"buses['{bname}'] references unknown flip-flop '{bf}'")
        encoding = _as_str(b.get("encoding"), f"buses['{bname}'].encoding", default="binary").lower()
        if encoding not in ("binary", "gray", "one_hot", "handshake_mux", "async_fifo"):
            raise ValueError(
                f"buses['{bname}']: unsupported encoding '{encoding}'; "
                "expected binary, gray, one_hot, handshake_mux, or async_fifo"
            )

        bus_crossings = [cr for bf in bit_ffs for cr in crossings_by_src.get(bf, [])]
        crosses_async = len(bus_crossings) > 0
        all_bits_synced = crosses_async and all(cr["is_synchronized"] and not cr["has_comb_before_ff1"] for cr in bus_crossings)

        bus_hazard_types: list[str] = []
        if crosses_async:
            if encoding == "binary":
                bus_hazard_types.append("MULTIBIT_BINARY_BUS_CDC_HAZARD")
                hazards.append(
                    {
                        "type": "MULTIBIT_BINARY_BUS_CDC_HAZARD",
                        "severity": "CRITICAL",
                        "bus": bname,
                        "encoding": encoding,
                        "width": len(bit_ffs),
                        "source_ffs": bit_ffs,
                        "detail": (
                            f"Multi-bit binary bus '{bname}' (width={len(bit_ffs)}) crosses asynchronous "
                            "clock domains; independent bit skew can sample incoherent intermediate states "
                            "(use Gray-code for counters, or handshake/MUX/async-FIFO for arbitrary data)."
                        ),
                    }
                )
            elif encoding == "gray":
                if not all_bits_synced:
                    bus_hazard_types.append("GRAY_BUS_SYNC_VIOLATION")
                    hazards.append(
                        {
                            "type": "GRAY_BUS_SYNC_VIOLATION",
                            "severity": "CRITICAL",
                            "bus": bname,
                            "encoding": encoding,
                            "width": len(bit_ffs),
                            "source_ffs": bit_ffs,
                            "detail": (
                                f"Gray-code bus '{bname}' crosses domains without clean {min_sync_stages}-stage "
                                "glitch-free synchronizers on every bit."
                            ),
                        }
                    )
                else:
                    exits = [cr["sync_chain"][-1] for cr in bus_crossings]
                    for x in exits:
                        for y in exits:
                            if x != y:
                                gray_valid_exit_ffs.add((x, y))

        bus_audits.append(
            {
                "name": bname,
                "encoding": encoding,
                "width": len(bit_ffs),
                "source_ffs": bit_ffs,
                "crosses_async_domain": crosses_async,
                "crossing_count": len(bus_crossings),
                "all_bits_cleanly_synchronized": all_bits_synced,
                "safe_cdc_bus": bool((not crosses_async) or (len(bus_hazard_types) == 0 and all_bits_synced)),
                "hazards": bus_hazard_types,
            }
        )

    # 7. Structural Reconvergence Detection in destination domains
    # Trace forward from each crossing's sync_exit_ff (through comb_nodes into downstream comb or dest FFs)
    node_reached_by_crossings: dict[str, set[tuple[int, str, str]]] = {}
    for c_idx, sf, dst_clk, exit_ff in sync_outputs_by_crossing:
        visited: set[str] = set()
        q_rec: deque[str] = deque(adj[exit_ff])
        while q_rec:
            u = q_rec.popleft()
            if u in visited:
                continue
            visited.add(u)
            if u in ffs and ffs[u]["clock"] != dst_clk:
                continue
            node_reached_by_crossings.setdefault(u, set()).add((c_idx, sf, exit_ff))
            if u in combs:
                for nxt in adj[u]:
                    if nxt not in visited:
                        q_rec.append(nxt)

    reconvergences: list[dict[str, Any]] = []
    for node_id in sorted(node_reached_by_crossings.keys()):
        sources = sorted(node_reached_by_crossings[node_id])
        if len(sources) < 2:
            continue
        exit_ffs = sorted({s[2] for s in sources})
        if len(exit_ffs) < 2:
            continue
        # Check if ALL reconverging pairs belong to a single validated Gray-code bus
        all_valid_gray = all(
            (e1, e2) in gray_valid_exit_ffs for i, e1 in enumerate(exit_ffs) for e2 in exit_ffs[i + 1 :]
        )
        rec_entry = {
            "convergence_node": node_id,
            "node_kind": "comb" if node_id in combs else "flip_flop",
            "reconverging_src_ffs": sorted({s[1] for s in sources}),
            "reconverging_sync_outputs": exit_ffs,
            "exempt_validated_gray_bus": all_valid_gray,
        }
        reconvergences.append(rec_entry)
        if not all_valid_gray:
            hazards.append(
                {
                    "type": "CDC_RECONVERGENCE_HAZARD",
                    "severity": "HIGH",
                    "convergence_node": node_id,
                    "reconverging_src_ffs": rec_entry["reconverging_src_ffs"],
                    "reconverging_sync_outputs": exit_ffs,
                    "detail": (
                        f"Independent CDC signals {rec_entry['reconverging_src_ffs']} (via {exit_ffs}) "
                        f"reconverge at '{node_id}'; variable +/-1 cycle synchronizer latency causes coherency skew."
                    ),
                }
            )

    # 8. Aggregate System MTBF across all CDC crossings via stable log-sum-exp of failure rates (1/MTBF_i)
    if crossings:
        # ln(lambda_i) = -ln_mtbf_s_i
        ln_lambdas = [-cr["mtbf"]["ln_mtbf_seconds"] for cr in crossings]
        max_ln_l = max(ln_lambdas)
        ln_lambda_sys = max_ln_l + math.log(sum(math.exp(x - max_ln_l) for x in ln_lambdas))
        ln_mtbf_sys_s = -ln_lambda_sys
        log10_mtbf_sys_s = ln_mtbf_sys_s / math.log(10.0)
        log10_mtbf_sys_yr = log10_mtbf_sys_s - math.log10(SECONDS_PER_YEAR)
        sys_clamped = ln_mtbf_sys_s > 690.0
        mtbf_sys_s = math.exp(690.0) if sys_clamped else math.exp(ln_mtbf_sys_s)
        mtbf_sys_yr = mtbf_sys_s / SECONDS_PER_YEAR
        min_cross_log10_yr = min(cr["mtbf"]["log10_mtbf_years"] for cr in crossings)
        sys_mtbf_met = bool(log10_mtbf_sys_yr >= math.log10(mtbf_target_years))
    else:
        ln_mtbf_sys_s = None
        log10_mtbf_sys_s = None
        log10_mtbf_sys_yr = None
        sys_clamped = False
        mtbf_sys_s = None
        mtbf_sys_yr = None
        min_cross_log10_yr = None
        sys_mtbf_met = True

    hazard_counts: dict[str, int] = {}
    for h in hazards:
        ht = h["type"]
        hazard_counts[ht] = hazard_counts.get(ht, 0) + 1

    # Self-verify MTBF formula on every non-clamped crossing
    mtbf_formula_ok = True
    for cr in crossings:
        m = cr["mtbf"]
        if not m["mtbf_overflow_clamped"]:
            expected_ln = (m["t_res_s"] / m["tau_s"]) - math.log(m["T_0_s"] * m["f_clk_hz"] * m["f_data_hz"])
            if abs(expected_ln - m["ln_mtbf_seconds"]) > 1e-11:
                mtbf_formula_ok = False
                break

    return {
        "ok": True,
        "action": "cdc_hazard_and_mtbf_audit",
        "clocks": clocks,
        "mtbf_tech_params": {
            "tau_s": tau_s,
            "tau_ps": tau_s * 1e12,
            "T_0_s": t0_s,
            "T_0_ps": t0_s * 1e12,
            "min_sync_stages": min_sync_stages,
            "mtbf_target_years": mtbf_target_years,
        },
        "total_flip_flops": len(ffs),
        "total_comb_nodes": len(combs),
        "crossing_count": len(crossings),
        "crossings": crossings,
        "bus_audits": bus_audits,
        "reconvergences": reconvergences,
        "hazards": hazards,
        "hazard_count": len(hazards),
        "hazard_counts_by_type": hazard_counts,
        "cdc_clean": bool(len(hazards) == 0 and sys_mtbf_met),
        "system_mtbf": {
            "ln_mtbf_seconds": ln_mtbf_sys_s,
            "log10_mtbf_seconds": log10_mtbf_sys_s,
            "log10_mtbf_years": log10_mtbf_sys_yr,
            "mtbf_seconds": mtbf_sys_s,
            "mtbf_years": mtbf_sys_yr,
            "mtbf_overflow_clamped": sys_clamped,
            "min_crossing_log10_years": min_cross_log10_yr,
            "meets_target_years": sys_mtbf_met,
        },
        "verified": bool(mtbf_formula_ok),
    }


# ===========================================================================
# ACTION 5: boolean_minimization_quine_mccluskey (Exact QM + Min Cover)
# ===========================================================================
def _implicant_to_pattern(val: int, mask: int, n_vars: int) -> str:
    chars: list[str] = []
    for b in range(n_vars - 1, -1, -1):
        bit = 1 << b
        if mask & bit:
            chars.append("-")
        elif val & bit:
            chars.append("1")
        else:
            chars.append("0")
    return "".join(chars)


def _implicant_literals(mask: int, n_vars: int) -> int:
    return n_vars - mask.bit_count()


def _implicant_to_expr(val: int, mask: int, var_names: list[str], *, explicit: bool = False) -> str:
    n_vars = len(var_names)
    parts: list[str] = []
    for i, vname in enumerate(var_names):
        bit = 1 << (n_vars - 1 - i)
        if mask & bit:
            continue
        if val & bit:
            parts.append(vname)
        else:
            parts.append(f"~{vname}" if explicit else f"{vname}'")
    if not parts:
        return "1"
    if explicit:
        return "(" + " & ".join(parts) + ")" if len(parts) > 1 else parts[0]
    # Use space separator only if multi-char variable names could collide
    needs_sep = any(len(v) > 1 for v in var_names)
    return (" * ".join(parts)) if needs_sep else "".join(parts)


def _implicant_covers_int(val: int, mask: int, m: int) -> bool:
    return (m & ~mask) == val


def _qm_generate_prime_implicants(all_terms: list[int], n_vars: int) -> list[tuple[int, int]]:
    """Exact Quine-McCluskey iterative prime implicant generator."""
    # Each implicant is (val, mask) with (val & mask) == 0
    current: set[tuple[int, int]] = {(m, 0) for m in all_terms}
    primes: set[tuple[int, int]] = set()

    while current:
        # Group by (mask, popcount(val)) for fast adjacent combination
        by_mask_pop: dict[tuple[int, int], list[int]] = {}
        for val, mask in current:
            by_mask_pop.setdefault((mask, val.bit_count()), []).append(val)

        combined: set[tuple[int, int]] = set()
        next_level: set[tuple[int, int]] = set()

        masks_present = {mask for _, mask in current}
        for mask in masks_present:
            for pop in range(n_vars):
                g1 = by_mask_pop.get((mask, pop))
                g2 = by_mask_pop.get((mask, pop + 1))
                if not g1 or not g2:
                    continue
                for v1 in g1:
                    for v2 in g2:
                        diff = v1 ^ v2
                        if diff != 0 and (diff & (diff - 1)) == 0:
                            combined.add((v1, mask))
                            combined.add((v2, mask))
                            next_level.add((v1 & ~diff, mask | diff))

        for imp in current:
            if imp not in combined:
                primes.add(imp)
        current = next_level

    # Canonical deterministic ordering
    return sorted(primes, key=lambda im: (_implicant_literals(im[1], n_vars), im[1], im[0]))


def _exact_min_cover(
    pi_masks: list[int],
    pi_lits: list[int],
    full_uncovered: int,
) -> tuple[list[int], list[int], str]:
    """Exact minimum set cover minimizing (term_count, literal_count).

    Uses:
      1. Iterative Essential Prime Implicant + Column Dominance + Cost-Aware Row Dominance reduction
      2. Petrick's Method (for small cyclic cores) or exact Branch-and-Bound with
         independent-set lower bound (for larger cyclic cores).

    Returns `(selected_pi_indices, essential_pi_indices, solver_method)`.
    """
    n_pis = len(pi_masks)
    uncovered = full_uncovered
    active_pis: list[int] = [i for i in range(n_pis) if (pi_masks[i] & uncovered) != 0]

    # Identify true initial Essential Prime Implicants (before dominance reductions)
    initial_epis: list[int] = []
    tmp_u = uncovered
    while tmp_u:
        lsb = tmp_u & -tmp_u
        tmp_u ^= lsb
        coverers = [i for i in active_pis if (pi_masks[i] & lsb) != 0]
        if len(coverers) == 1 and coverers[0] not in initial_epis:
            initial_epis.append(coverers[0])
    initial_epis.sort()

    selected: list[int] = []

    def _reduce(rem_u: int, rem_pis: list[int]) -> tuple[int, list[int], list[int]]:
        picked: list[int] = []
        pis = [i for i in rem_pis if (pi_masks[i] & rem_u) != 0]
        changed = True
        while changed and rem_u != 0:
            changed = False
            # 1. Essential columns
            ess_set: set[int] = set()
            u_scan = rem_u
            while u_scan:
                lsb = u_scan & -u_scan
                u_scan ^= lsb
                cov = [i for i in pis if (pi_masks[i] & lsb) != 0]
                if len(cov) == 1:
                    ess_set.add(cov[0])
            if ess_set:
                for p in sorted(ess_set):
                    picked.append(p)
                    rem_u &= ~pi_masks[p]
                pis = [i for i in pis if i not in ess_set and (pi_masks[i] & rem_u) != 0]
                changed = True
                continue

            # 2. Cost-aware Row Dominance: drop p1 if cov(p1) <= cov(p2) and lits(p2) <= lits(p1)
            dropped_rows: set[int] = set()
            cov_map = {i: (pi_masks[i] & rem_u) for i in pis}
            for idx_a, p1 in enumerate(pis):
                if p1 in dropped_rows:
                    continue
                c1 = cov_map[p1]
                l1 = pi_lits[p1]
                for idx_b, p2 in enumerate(pis):
                    if p1 == p2 or p2 in dropped_rows:
                        continue
                    c2 = cov_map[p2]
                    if (c1 & c2) == c1:
                        l2 = pi_lits[p2]
                        if l2 < l1 or (l2 == l1 and (c2 != c1 or p2 < p1)):
                            dropped_rows.add(p1)
                            break
            if dropped_rows:
                pis = [i for i in pis if i not in dropped_rows]
                changed = True
                continue

            # 3. Column Dominance: drop col m2 if coverers(m1) <= coverers(m2)
            cols: list[tuple[int, int]] = []
            u_scan = rem_u
            while u_scan:
                lsb = u_scan & -u_scan
                u_scan ^= lsb
                cmask = 0
                for bit_pos, p in enumerate(pis):
                    if pi_masks[p] & lsb:
                        cmask |= (1 << bit_pos)
                cols.append((lsb, cmask))
            drop_cols_mask = 0
            for a_i in range(len(cols)):
                lsb1, cm1 = cols[a_i]
                if drop_cols_mask & lsb1:
                    continue
                for b_i in range(len(cols)):
                    if a_i == b_i:
                        continue
                    lsb2, cm2 = cols[b_i]
                    if drop_cols_mask & lsb2:
                        continue
                    if (cm1 & cm2) == cm1:
                        if cm1 != cm2 or lsb1 < lsb2:
                            drop_cols_mask |= lsb2
            if drop_cols_mask:
                rem_u &= ~drop_cols_mask
                pis = [i for i in pis if (pi_masks[i] & rem_u) != 0]
                changed = True

        return rem_u, pis, picked

    uncovered, active_pis, pre_picked = _reduce(uncovered, active_pis)
    selected.extend(pre_picked)
    if uncovered == 0:
        selected.sort()
        return selected, initial_epis, "essential_and_dominance_exact"

    # Try exact Petrick's Method on small cyclic cores (<= 10 remaining minterms & <= 18 PIs)
    rem_minterm_count = uncovered.bit_count()
    if rem_minterm_count <= 10 and len(active_pis) <= 18:
        # Each product term represented as bitmask over local indices 0..len(active_pis)-1
        products: list[int] = [0]
        petrick_ok = True
        u_scan = uncovered
        while u_scan:
            lsb = u_scan & -u_scan
            u_scan ^= lsb
            col_choices = [1 << loc for loc, p in enumerate(active_pis) if (pi_masks[p] & lsb) != 0]
            new_set: set[int] = set()
            for prod in products:
                for ch in col_choices:
                    new_set.add(prod | ch)
            # Absorption pruning: remove any product that is a strict superset of another
            sorted_prods = sorted(new_set, key=lambda x: (x.bit_count(), x))
            kept: list[int] = []
            for cand in sorted_prods:
                if not any((cand & k) == k for k in kept):
                    kept.append(cand)
            products = kept
            if len(products) > 4096:
                petrick_ok = False
                break

        if petrick_ok and products:
            def _prod_key(pmask: int) -> tuple[int, int, tuple[int, ...]]:
                idxs = tuple(active_pis[loc] for loc in range(len(active_pis)) if (pmask >> loc) & 1)
                return (len(idxs), sum(pi_lits[i] for i in idxs), idxs)

            best_prod = min(products, key=_prod_key)
            for loc in range(len(active_pis)):
                if (best_prod >> loc) & 1:
                    selected.append(active_pis[loc])
            selected.sort()
            return selected, initial_epis, "petrick_exact"

    # Exact Branch-and-Bound with greedy disjoint-minterm independent-set lower bound
    # First obtain a tight initial upper bound via greedy cover
    greedy_sel: list[int] = []
    g_u = uncovered
    g_pis = list(active_pis)
    while g_u:
        best_p = max(g_pis, key=lambda p: ((pi_masks[p] & g_u).bit_count(), -pi_lits[p], -p))
        greedy_sel.append(best_p)
        g_u &= ~pi_masks[best_p]
        g_pis = [p for p in g_pis if (pi_masks[p] & g_u) != 0]

    best_extra: list[int] = list(greedy_sel)
    best_terms = len(best_extra)
    best_lits = sum(pi_lits[p] for p in best_extra)
    branch_nodes = 0
    budget_hit = False

    def _lower_bound(rem_u: int, rem_pis: list[int]) -> int:
        # Admissible independent-set lower bound + max-coverage ceiling bound
        if rem_u == 0:
            return 0
        max_cov = max((pi_masks[p] & rem_u).bit_count() for p in rem_pis)
        lb_cov = (rem_u.bit_count() + max_cov - 1) // max_cov
        # Disjoint minterms greedy independent set
        avail = rem_u
        lb_mis = 0
        while avail:
            # Pick bit in avail covered by fewest PIs
            best_lsb = 0
            best_deg = 10**9
            scan = avail
            while scan:
                lsb = scan & -scan
                scan ^= lsb
                deg = sum(1 for p in rem_pis if pi_masks[p] & lsb)
                if deg < best_deg:
                    best_deg = deg
                    best_lsb = lsb
                    if deg <= 2:
                        break
            lb_mis += 1
            # Remove all minterms sharing any PI with best_lsb
            blocked = best_lsb
            for p in rem_pis:
                if pi_masks[p] & best_lsb:
                    blocked |= pi_masks[p]
            avail &= ~blocked
        return max(lb_cov, lb_mis)

    def _bnb(rem_u: int, rem_pis: list[int], cur_sel: list[int], cur_lits: int) -> None:
        nonlocal best_extra, best_terms, best_lits, branch_nodes, budget_hit
        branch_nodes += 1
        if branch_nodes > MAX_QM_BRANCH_NODES:
            budget_hit = True
            return

        r_u, r_pis, r_pick = _reduce(rem_u, rem_pis)
        new_sel = cur_sel + r_pick
        new_terms = len(new_sel)
        new_lits = cur_lits + sum(pi_lits[p] for p in r_pick)

        if new_terms > best_terms or (new_terms == best_terms and new_lits >= best_lits):
            return

        if r_u == 0:
            best_extra = list(new_sel)
            best_terms = new_terms
            best_lits = new_lits
            return

        if not r_pis:
            return

        lb = _lower_bound(r_u, r_pis)
        if new_terms + lb > best_terms:
            return
        if new_terms + lb == best_terms:
            min_pi_lit = min(pi_lits[p] for p in r_pis)
            if new_lits + lb * min_pi_lit >= best_lits:
                return

        # Choose most-constrained uncovered minterm
        best_lsb = 0
        best_covs: list[int] = []
        best_deg = 10**9
        scan = r_u
        while scan:
            lsb = scan & -scan
            scan ^= lsb
            covs = [p for p in r_pis if pi_masks[p] & lsb]
            if len(covs) < best_deg:
                best_deg = len(covs)
                best_lsb = lsb
                best_covs = covs
                if best_deg <= 2:
                    break

        # Order branch choices by coverage desc, literals asc
        best_covs.sort(key=lambda p: (-(pi_masks[p] & r_u).bit_count(), pi_lits[p], p))
        rem_pool = list(r_pis)
        for chosen in best_covs:
            _bnb(
                r_u & ~pi_masks[chosen],
                [p for p in rem_pool if p != chosen and (pi_masks[p] & (r_u & ~pi_masks[chosen])) != 0],
                new_sel + [chosen],
                new_lits + pi_lits[chosen],
            )
            if budget_hit:
                return
            # In remaining branches, 'chosen' is excluded to prevent duplicate search states
            rem_pool = [p for p in rem_pool if p != chosen]
            if not any((pi_masks[p] & best_lsb) != 0 for p in rem_pool):
                break

    _bnb(uncovered, active_pis, [], 0)
    if budget_hit:
        raise ValueError(f"Quine-McCluskey exact cover exceeded branch-and-bound budget ({MAX_QM_BRANCH_NODES})")

    selected.extend(best_extra)
    selected.sort()
    return selected, initial_epis, "branch_and_bound_exact"


def solve_boolean_minimization_quine_mccluskey(params: dict[str, Any]) -> dict[str, Any]:
    raw_tt = params.get("truth_table")
    raw_vars = params.get("variables")
    raw_n = params.get("num_vars")

    var_names: list[str]
    minterms_set: set[int] = set()
    dc_set: set[int] = set()

    if raw_tt is not None:
        if isinstance(raw_tt, list):
            tt_len = len(raw_tt)
            if tt_len < 2 or (tt_len & (tt_len - 1)) != 0:
                raise ValueError(f"truth_table list length must be a power of 2 >= 2, got {tt_len}")
            n_vars = tt_len.bit_length() - 1
            if n_vars > MAX_QM_VARS:
                raise ValueError(f"truth_table implies {n_vars} variables, exceeding cap {MAX_QM_VARS}")
            if raw_n is not None:
                n_check = _as_int(raw_n, "num_vars", min_val=1, max_val=MAX_QM_VARS)
                if n_check != n_vars:
                    raise ValueError(f"num_vars ({n_check}) disagrees with truth_table length ({tt_len})")
            for idx, entry in enumerate(raw_tt):
                if entry in (1, True, "1"):
                    minterms_set.add(idx)
                elif entry in (0, False, "0"):
                    pass
                elif entry in ("X", "x", "-", None):
                    dc_set.add(idx)
                else:
                    raise ValueError(f"truth_table[{idx}] must be 0, 1, or 'X'/'-'; got {entry!r}")
        elif isinstance(raw_tt, dict):
            if len(raw_tt) == 0 or len(raw_tt) > MAX_QM_MINTERMS:
                raise ValueError(f"truth_table dict must contain 1..{MAX_QM_MINTERMS} entries")
            key_lens = {len(str(k).strip()) for k in raw_tt.keys()}
            if len(key_lens) != 1:
                raise ValueError("All bitstring keys in truth_table dict must have identical length")
            n_vars = next(iter(key_lens))
            if n_vars < 1 or n_vars > MAX_QM_VARS:
                raise ValueError(f"Bitstring key length {n_vars} out of bounds [1, {MAX_QM_VARS}]")
            for k, entry in raw_tt.items():
                ks = _as_str(k, "truth_table key")
                if any(ch not in ("0", "1") for ch in ks):
                    raise ValueError(f"truth_table dict key '{ks}' must contain only '0' and '1'")
                idx = int(ks, 2)
                if entry in (1, True, "1"):
                    minterms_set.add(idx)
                elif entry in (0, False, "0"):
                    pass
                elif entry in ("X", "x", "-", None):
                    dc_set.add(idx)
                else:
                    raise ValueError(f"truth_table['{ks}'] must be 0, 1, or 'X'/'-'; got {entry!r}")
        else:
            raise ValueError("'truth_table' must be a list of length 2^n or a bitstring dict")
    else:
        if raw_vars is not None:
            v_list = _as_list(raw_vars, "variables", max_len=MAX_QM_VARS)
            n_vars = len(v_list)
            if n_vars < 1:
                raise ValueError("Parameter 'variables' must contain at least 1 variable")
            if raw_n is not None:
                n_check = _as_int(raw_n, "num_vars", min_val=1, max_val=MAX_QM_VARS)
                if n_check != n_vars:
                    raise ValueError(f"num_vars ({n_check}) disagrees with len(variables) ({n_vars})")
        else:
            n_vars = _as_int(raw_n, "num_vars", min_val=1, max_val=MAX_QM_VARS)

        max_idx = (1 << n_vars) - 1
        raw_m = _as_list(params.get("minterms", []), "minterms", max_len=MAX_QM_MINTERMS)
        raw_dc = _as_list(params.get("dont_cares", []), "dont_cares", default=[], max_len=MAX_QM_MINTERMS)
        for i, m in enumerate(raw_m):
            mi = _as_int(m, f"minterms[{i}]", min_val=0, max_val=max_idx)
            minterms_set.add(mi)
        for i, d in enumerate(raw_dc):
            di = _as_int(d, f"dont_cares[{i}]", min_val=0, max_val=max_idx)
            dc_set.add(di)
        overlap = sorted(minterms_set & dc_set)
        if overlap:
            raise ValueError(f"minterms and dont_cares must be disjoint; overlap at: {overlap[:12]}")

    if raw_vars is not None:
        v_list = _as_list(raw_vars, "variables", max_len=MAX_QM_VARS)
        if len(v_list) != n_vars:
            raise ValueError(f"len(variables) ({len(v_list)}) must equal num_vars ({n_vars})")
        var_names = [_as_str(v, f"variables[{i}]") for i, v in enumerate(v_list)]
        if len(set(var_names)) != len(var_names):
            raise ValueError("Duplicate variable name in 'variables'")
    else:
        default_alpha = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
        var_names = default_alpha[:n_vars]

    n_rows = 1 << n_vars
    minterms_sorted = sorted(minterms_set)
    dc_sorted = sorted(dc_set)
    canonical_sop_literals = len(minterms_sorted) * n_vars

    # Handle constant-0 and tautology (constant-1) cleanly
    if len(minterms_sorted) == 0:
        selected_imps: list[tuple[int, int]] = []
        all_pis: list[tuple[int, int]] = []
        epi_imps: list[tuple[int, int]] = []
        solver_method = "constant_zero_exact"
        sop_expr = "0"
        sop_explicit = "0"
    elif len(minterms_set) + len(dc_set) == n_rows:
        taut_imp = (0, (1 << n_vars) - 1)
        selected_imps = [taut_imp]
        all_pis = [taut_imp]
        epi_imps = [taut_imp]
        solver_method = "constant_one_tautology_exact"
        sop_expr = "1"
        sop_explicit = "1"
    else:
        all_terms = sorted(minterms_set | dc_set)
        raw_pis = _qm_generate_prime_implicants(all_terms, n_vars)
        # Map each ON-set minterm to bit position 0..len(minterms_sorted)-1
        on_idx_map = {m: idx for idx, m in enumerate(minterms_sorted)}
        # Keep only PIs that cover at least one ON-set minterm
        all_pis = []
        pi_masks: list[int] = []
        pi_lits: list[int] = []
        for val, mask in raw_pis:
            cmask = 0
            for m, bit_i in on_idx_map.items():
                if _implicant_covers_int(val, mask, m):
                    cmask |= (1 << bit_i)
            if cmask != 0:
                all_pis.append((val, mask))
                pi_masks.append(cmask)
                pi_lits.append(_implicant_literals(mask, n_vars))

        full_uncovered = (1 << len(minterms_sorted)) - 1
        sel_idxs, epi_idxs, solver_method = _exact_min_cover(pi_masks, pi_lits, full_uncovered)
        selected_imps = [all_pis[i] for i in sel_idxs]
        epi_imps = [all_pis[i] for i in epi_idxs]
        sop_expr = " + ".join(_implicant_to_expr(v, m, var_names, explicit=False) for v, m in selected_imps)
        sop_explicit = " | ".join(_implicant_to_expr(v, m, var_names, explicit=True) for v, m in selected_imps)

    # 100% Bit-for-Bit Exhaustive Truth-Table Verification over all 2^n rows
    mismatches = 0
    dc_assignments: dict[str, int] = {}
    for row in range(n_rows):
        eval_val = 1 if any(_implicant_covers_int(v, m, row) for v, m in selected_imps) else 0
        if row in minterms_set:
            if eval_val != 1:
                mismatches += 1
        elif row in dc_set:
            dc_assignments[str(row)] = eval_val
        else:
            if eval_val != 0:
                mismatches += 1

    truth_table_verified = mismatches == 0
    total_literals = sum(_implicant_literals(m, n_vars) for _, m in selected_imps)

    def _fmt_pi(im: tuple[int, int]) -> dict[str, Any]:
        val, mask = im
        covered_on = [m for m in minterms_sorted if _implicant_covers_int(val, mask, m)]
        return {
            "pattern": _implicant_to_pattern(val, mask, n_vars),
            "term": _implicant_to_expr(val, mask, var_names, explicit=False),
            "explicit_term": _implicant_to_expr(val, mask, var_names, explicit=True),
            "literal_count": _implicant_literals(mask, n_vars),
            "covered_minterms": covered_on,
        }

    return {
        "ok": True,
        "action": "boolean_minimization_quine_mccluskey",
        "num_vars": n_vars,
        "variables": var_names,
        "minterms": minterms_sorted,
        "dont_cares": dc_sorted,
        "solver_method": solver_method,
        "minimal_sop": sop_expr,
        "minimal_sop_explicit": sop_explicit,
        "selected_implicants": [_fmt_pi(im) for im in selected_imps],
        "prime_implicants": [_fmt_pi(im) for im in all_pis],
        "essential_prime_implicants": [_fmt_pi(im) for im in epi_imps],
        "prime_implicant_count": len(all_pis),
        "essential_prime_implicant_count": len(epi_imps),
        "term_count": len(selected_imps),
        "literal_count": total_literals,
        "canonical_sop_term_count": len(minterms_sorted),
        "canonical_sop_literal_count": canonical_sop_literals,
        "literal_savings": max(0, canonical_sop_literals - total_literals),
        "truth_table_rows_checked": n_rows,
        "truth_table_mismatches": mismatches,
        "dont_care_assignments": dc_assignments,
        "truth_table_verified": truth_table_verified,
        "verified": bool(truth_table_verified),
    }


# ===========================================================================
# ACTION 6: pipeline_hazard_and_forwarding_audit (Classic 5-Stage RISC)
# ===========================================================================
def _parse_pipeline_instruction(raw: Any, idx: int, default_mul_lat: int, default_ex_lat: int, default_mem_lat: int) -> dict[str, Any]:
    if isinstance(raw, str):
        # Support clean assembly syntax e.g. "ADD R1, R2, R3", "LOAD R1, 0(R2)", "STORE R3, 4(R2)", "BEQ R1, R2"
        txt = raw.strip()
        if not txt or len(txt) > MAX_STRING_LEN:
            raise ValueError(f"instructions[{idx}] string is empty or exceeds max length")
        parts = re.split(r"[\s,]+", txt)
        parts = [p for p in parts if p]
        op = parts[0].upper()
        op = OPCODE_ALIASES.get(op, op)
        if op not in SUPPORTED_OPCODES:
            raise ValueError(f"instructions[{idx}]: unsupported opcode '{parts[0]}'")
        args = parts[1:]
        rd: str | None = None
        rs1: str | None = None
        rs2: str | None = None
        taken = False
        if op in ("ADD", "SUB", "MUL"):
            if len(args) != 3:
                raise ValueError(f"instructions[{idx}] ({op}): expected 3 operands rd, rs1, rs2")
            rd, rs1, rs2 = args[0], args[1], args[2]
        elif op == "LOAD":
            if len(args) != 2:
                raise ValueError(f"instructions[{idx}] (LOAD): expected 2 operands rd, offset(rs1)")
            rd = args[0]
            m_addr = re.match(r"^-?\d*\(([A-Za-z0-9_]+)\)$", args[1])
            rs1 = m_addr.group(1) if m_addr else args[1]
        elif op == "STORE":
            if len(args) != 2:
                raise ValueError(f"instructions[{idx}] (STORE): expected 2 operands rs_val, offset(rs_base)")
            # Standard RISC assembly: SW rs2, offset(rs1) -> rs2 is store value, rs1 is base
            rs2 = args[0]
            m_addr = re.match(r"^-?\d*\(([A-Za-z0-9_]+)\)$", args[1])
            rs1 = m_addr.group(1) if m_addr else args[1]
        elif op == "BEQ":
            if len(args) < 2:
                raise ValueError(f"instructions[{idx}] (BEQ): expected at least rs1, rs2")
            rs1, rs2 = args[0], args[1]
            if len(args) >= 3 and args[2].lower() in ("taken", "true", "1"):
                taken = True
        ex_lat = default_mul_lat if op == "MUL" else default_ex_lat
        mem_lat = default_mem_lat
        label = txt
    elif isinstance(raw, dict):
        op_raw = _as_str(raw.get("op", raw.get("opcode")), f"instructions[{idx}].op").upper()
        op = OPCODE_ALIASES.get(op_raw, op_raw)
        if op not in SUPPORTED_OPCODES:
            raise ValueError(
                f"instructions[{idx}]: unsupported opcode '{op_raw}'; supported: {sorted(SUPPORTED_OPCODES)}"
            )
        rd_raw = raw.get("rd", raw.get("dst"))
        rs1_raw = raw.get("rs1", raw.get("src1", raw.get("base", raw.get("rs"))))
        rs2_raw = raw.get("rs2", raw.get("src2", raw.get("val", raw.get("rt"))))
        if raw.get("srcs") is not None:
            srcs_l = _as_list(raw["srcs"], f"instructions[{idx}].srcs", max_len=2)
            if len(srcs_l) >= 1 and rs1_raw is None:
                rs1_raw = srcs_l[0]
            if len(srcs_l) >= 2 and rs2_raw is None:
                rs2_raw = srcs_l[1]

        rd = _as_str(rd_raw, f"instructions[{idx}].rd") if rd_raw is not None else None
        rs1 = _as_str(rs1_raw, f"instructions[{idx}].rs1") if rs1_raw is not None else None
        rs2 = _as_str(rs2_raw, f"instructions[{idx}].rs2") if rs2_raw is not None else None

        if op in ("ADD", "SUB", "MUL"):
            if rd is None or rs1 is None or rs2 is None:
                raise ValueError(f"instructions[{idx}] ({op}) requires rd, rs1, rs2")
        elif op == "LOAD":
            if rd is None or rs1 is None:
                raise ValueError(f"instructions[{idx}] (LOAD) requires rd and base register rs1")
            rs2 = None
        elif op == "STORE":
            if rs1 is None or rs2 is None:
                raise ValueError(f"instructions[{idx}] (STORE) requires base rs1 and value rs2")
            rd = None
        elif op == "BEQ":
            if rs1 is None or rs2 is None:
                raise ValueError(f"instructions[{idx}] (BEQ) requires rs1 and rs2")
            rd = None

        ex_default = default_mul_lat if op == "MUL" else default_ex_lat
        ex_lat = _as_int(raw.get("ex_latency", raw.get("latency")), f"instructions[{idx}].ex_latency", default=ex_default, min_val=1, max_val=MAX_PIPELINE_LATENCY)
        mem_lat = _as_int(raw.get("mem_latency"), f"instructions[{idx}].mem_latency", default=default_mem_lat, min_val=1, max_val=MAX_PIPELINE_LATENCY)
        taken = _as_bool(raw.get("taken"), f"instructions[{idx}].taken", default=False)
        if op == "LOAD":
            label = f"LOAD {rd}, ({rs1})"
        elif op == "STORE":
            label = f"STORE {rs2}, ({rs1})"
        elif op == "BEQ":
            label = f"BEQ {rs1}, {rs2}" + (" [TAKEN]" if taken else " [NOT_TAKEN]")
        else:
            label = f"{op} {rd}, {rs1}, {rs2}"
    else:
        raise ValueError(f"instructions[{idx}] must be an object or assembly string")

    reads: list[str] = []
    if rs1 is not None:
        reads.append(rs1)
    if rs2 is not None and rs2 not in reads:
        reads.append(rs2)
    return {
        "pc": idx,
        "op": op,
        "rd": rd,
        "rs1": rs1,
        "rs2": rs2,
        "reads": reads,
        "ex_latency": ex_lat,
        "mem_latency": mem_lat,
        "taken": taken,
        "label": label,
    }


def _simulate_pipeline(
    insns: list[dict[str, Any]],
    *,
    forwarding: bool,
    branch_resolve_stage: str,
    regfile_wb_id_bypass: bool,
    mem_to_mem_forwarding: bool,
    pipelined_ex: bool,
    zero_regs: set[str],
) -> dict[str, Any]:
    n = len(insns)
    records: list[dict[str, Any]] = []
    forwarding_events: list[dict[str, Any]] = []

    # Track latest writer and all in-flight writers per architectural register
    last_writer: dict[str, int] = {}
    prev_if = 0
    prev_id_start = 0
    prev_id_end = 0
    prev_ex_start = 0
    prev_ex_end = 0
    prev_wb = 0

    total_data_stalls = 0
    total_control_stalls = 0
    total_waw_stalls = 0
    total_structural_stalls = 0

    for i, inst in enumerate(insns):
        op = inst["op"]
        # 1. IF cycle: in-order fetch + control stall if previous instruction was a taken branch
        if i == 0:
            c_if = 1
            ctrl_stall = 0
        else:
            base_if = prev_if + 1
            # Fetch cannot overtake previous instruction's ID entry (single-entry IF/ID pipeline latch)
            c_if = max(base_if, prev_id_start)
            # If prev instruction stalled in ID, IF stalls too when IF/ID is full; specifically
            # IF completes when ID is free on next cycle, i.e. IF finishes at max(base_if, prev_id_end)
            c_if = max(base_if, prev_id_end)
            ctrl_stall = 0
            prev_inst = insns[i - 1]
            if prev_inst["op"] == "BEQ" and prev_inst["taken"]:
                prev_rec = records[i - 1]
                resolve_cyc = prev_rec["id_end"] if branch_resolve_stage == "ID" else prev_rec["ex_end"]
                branch_target_if = resolve_cyc + 1
                if branch_target_if > c_if:
                    ctrl_stall = branch_target_if - c_if
                    c_if = branch_target_if

        # 2. ID entry cycle
        c_id_start = max(c_if + 1, prev_id_end + 1)

        # 3. Determine earliest cycle operands are ready (RAW) and WAW commit ordering
        earliest_ex_for_raw = c_id_start + 1
        earliest_id_done_for_branch = c_id_start
        fwd_for_inst: list[dict[str, Any]] = []

        # Collect distinct (reg, consumer_stage) pairs
        operand_uses: list[tuple[str, str]] = []
        if op == "BEQ":
            stage_need = branch_resolve_stage
            for r in inst["reads"]:
                if r not in zero_regs:
                    operand_uses.append((r, stage_need))
        elif op == "STORE":
            if inst["rs1"] is not None and inst["rs1"] not in zero_regs:
                operand_uses.append((inst["rs1"], "EX"))
            if inst["rs2"] is not None and inst["rs2"] not in zero_regs:
                operand_uses.append((inst["rs2"], "MEM" if (forwarding and mem_to_mem_forwarding) else "EX"))
        else:
            for r in inst["reads"]:
                if r not in zero_regs:
                    operand_uses.append((r, "EX"))

        for reg, need_stage in operand_uses:
            if reg not in last_writer:
                continue
            prod_i = last_writer[reg]
            prod_rec = records[prod_i]
            prod_op = insns[prod_i]["op"]

            if forwarding:
                # Result produced at end of MEM for LOAD, end of EX for ALU/MUL
                if prod_op == "LOAD":
                    prod_ready = prod_rec["mem_end"]
                    src_latch = "MEM/WB"
                else:
                    prod_ready = prod_rec["ex_end"]
                    src_latch = "EX/MEM"

                if need_stage == "ID":
                    # Branch resolved in ID needs operand at start of ID resolution cycle -> prod_ready + 1
                    req_id_done = prod_ready + 1
                    if req_id_done > earliest_id_done_for_branch:
                        earliest_id_done_for_branch = req_id_done
                    # Forwarding used if producer hasn't yet finished WB before consumer's ID
                    if prod_rec["wb"] > req_id_done or (prod_rec["wb"] == req_id_done and not regfile_wb_id_bypass):
                        fwd_for_inst.append(
                            {
                                "from_inst": prod_i,
                                "to_inst": i,
                                "reg": reg,
                                "from_latch": src_latch,
                                "to_stage": "ID",
                                "ready_cycle": prod_ready,
                            }
                        )
                elif need_stage == "MEM":
                    # STORE data needed at start of MEM -> EX_start + ex_lat >= prod_ready + 1
                    req_ex = max(c_id_start + 1, (prod_ready + 1) - inst["ex_latency"])
                    if req_ex > earliest_ex_for_raw:
                        earliest_ex_for_raw = req_ex
                    if prod_rec["wb"] >= req_ex:
                        fwd_for_inst.append(
                            {
                                "from_inst": prod_i,
                                "to_inst": i,
                                "reg": reg,
                                "from_latch": src_latch,
                                "to_stage": "MEM",
                                "ready_cycle": prod_ready,
                            }
                        )
                else:
                    # Standard EX consumer needs operand at start of EX -> EX_start >= prod_ready + 1
                    req_ex = prod_ready + 1
                    if req_ex > earliest_ex_for_raw:
                        earliest_ex_for_raw = req_ex
                    # Forwarding occurs if value is not yet written to regfile by ID cycle (ex_start - 1)
                    # i.e. producer WB >= consumer EX_start (or > ID_end if split-cycle regfile)
                    id_read_cycle = max(c_id_start, req_ex - 1)
                    need_fwd = (prod_rec["wb"] > id_read_cycle) if regfile_wb_id_bypass else (prod_rec["wb"] >= id_read_cycle)
                    if need_fwd:
                        fwd_for_inst.append(
                            {
                                "from_inst": prod_i,
                                "to_inst": i,
                                "reg": reg,
                                "from_latch": src_latch,
                                "to_stage": "EX",
                                "ready_cycle": prod_ready,
                            }
                        )
            else:
                # Without forwarding: consumer must read register file in ID after producer WB
                if regfile_wb_id_bypass:
                    # Split-cycle regfile: WB writes 1st half, ID reads 2nd half of same cycle
                    req_id_done = prod_rec["wb"]
                else:
                    req_id_done = prod_rec["wb"] + 1
                if need_stage == "ID":
                    if req_id_done > earliest_id_done_for_branch:
                        earliest_id_done_for_branch = req_id_done
                else:
                    req_ex = req_id_done + 1
                    if req_ex > earliest_ex_for_raw:
                        earliest_ex_for_raw = req_ex

        # Combine ID/EX timing with in-order EX issue & structural constraints
        base_ex_in_order = (prev_ex_start + 1) if pipelined_ex else (prev_ex_end + 1)
        if i == 0:
            base_ex_in_order = 3

        c_ex_start_no_waw = max(c_id_start + 1, earliest_id_done_for_branch + 1, earliest_ex_for_raw, base_ex_in_order)

        # WAW hazard enforcement (prevent faster subsequent instruction from writing same rd before slower MUL writes it)
        waw_stall = 0
        rd = inst["rd"]
        if rd is not None and rd not in zero_regs and rd in last_writer:
            prev_w_rec = records[last_writer[rd]]
            # Our WB cycle = c_ex_start + ex_lat + mem_lat
            projected_wb = c_ex_start_no_waw + inst["ex_latency"] + inst["mem_latency"]
            if projected_wb <= prev_w_rec["wb"]:
                waw_stall = (prev_w_rec["wb"] + 1) - projected_wb

        c_ex_start = c_ex_start_no_waw + waw_stall
        c_id_end = c_ex_start - 1
        c_ex_end = c_ex_start + inst["ex_latency"] - 1
        c_mem_start = c_ex_end + 1
        c_mem_end = c_mem_start + inst["mem_latency"] - 1
        c_wb = c_mem_end + 1

        if c_wb > MAX_PIPELINE_CYCLES:
            raise ValueError(f"Pipeline simulation exceeded cycle cap ({MAX_PIPELINE_CYCLES})")

        # Classify stall cycles accurately
        id_stall_total = c_id_end - c_id_start
        # Breakdown between data stall, structural stall, and WAW stall
        ex_without_data = max(c_id_start + 1, base_ex_in_order)
        data_stall = max(0, max(earliest_id_done_for_branch + 1, earliest_ex_for_raw) - ex_without_data)
        struct_stall = max(0, base_ex_in_order - (c_id_start + 1))

        total_data_stalls += data_stall
        total_control_stalls += ctrl_stall
        total_waw_stalls += waw_stall
        total_structural_stalls += struct_stall

        # Finalize actual forwarding cycle (at exact consumer EX_start or ID_end)
        for fe in fwd_for_inst:
            use_cyc = c_id_end if fe["to_stage"] == "ID" else (c_mem_start if fe["to_stage"] == "MEM" else c_ex_start)
            prod_wb = records[fe["from_inst"]]["wb"]
            # Re-check whether forwarding is still needed after any other stalls
            still_needed = (prod_wb > c_id_end) if regfile_wb_id_bypass else (prod_wb >= c_id_end)
            if still_needed:
                fe_out = dict(fe)
                fe_out["forward_cycle"] = use_cyc
                forwarding_events.append(fe_out)

        # Build per-cycle stage map for this instruction
        stages_map: dict[str, str] = {str(c_if): "IF"}
        stages_map[str(c_id_start)] = "ID"
        for sc in range(c_id_start + 1, c_id_end + 1):
            stages_map[str(sc)] = "STALL(ID)"
        if inst["ex_latency"] == 1:
            stages_map[str(c_ex_start)] = "EX"
        else:
            for k in range(inst["ex_latency"]):
                stages_map[str(c_ex_start + k)] = f"EX{k + 1}"
        if inst["mem_latency"] == 1:
            stages_map[str(c_mem_start)] = "MEM"
        else:
            for k in range(inst["mem_latency"]):
                stages_map[str(c_mem_start + k)] = f"MEM{k + 1}"
        stages_map[str(c_wb)] = "WB"

        rec = {
            "pc": i,
            "op": op,
            "label": inst["label"],
            "if": c_if,
            "id_start": c_id_start,
            "id_end": c_id_end,
            "ex_start": c_ex_start,
            "ex_end": c_ex_end,
            "mem_start": c_mem_start,
            "mem_end": c_mem_end,
            "wb": c_wb,
            "id_stall_cycles": id_stall_total,
            "data_stall_cycles": data_stall,
            "control_stall_cycles": ctrl_stall,
            "waw_stall_cycles": waw_stall,
            "structural_stall_cycles": struct_stall,
            "stages": stages_map,
        }
        records.append(rec)

        if rd is not None and rd not in zero_regs:
            last_writer[rd] = i
        prev_if = c_if
        prev_id_start = c_id_start
        prev_id_end = c_id_end
        prev_ex_start = c_ex_start
        prev_ex_end = c_ex_end
        prev_wb = c_wb

    total_cycles = max(r["wb"] for r in records)
    total_stall_cycles = total_data_stalls + total_control_stalls + total_waw_stalls + total_structural_stalls
    cpi = float(total_cycles) / float(n)
    ipc = float(n) / float(total_cycles)

    # Build cycle-by-cycle occupancy table
    cycle_table: list[dict[str, Any]] = []
    for cyc in range(1, total_cycles + 1):
        c_key = str(cyc)
        active: list[dict[str, Any]] = []
        for r in records:
            st = r["stages"].get(c_key)
            if st is not None:
                active.append({"pc": r["pc"], "op": r["op"], "stage": st})
        cycle_table.append({"cycle": cyc, "active": active})

    # Verify ordering invariants
    invariants_ok = True
    for r in records:
        if not (r["if"] < r["id_start"] <= r["id_end"] < r["ex_start"] <= r["ex_end"] < r["mem_start"] <= r["mem_end"] < r["wb"]):
            invariants_ok = False
            break
    if abs(ipc * total_cycles - float(n)) > 1e-11:
        invariants_ok = False

    return {
        "forwarding_enabled": forwarding,
        "total_cycles": total_cycles,
        "instruction_count": n,
        "total_stall_cycles": total_stall_cycles,
        "data_stall_cycles": total_data_stalls,
        "control_stall_cycles": total_control_stalls,
        "waw_stall_cycles": total_waw_stalls,
        "structural_stall_cycles": total_structural_stalls,
        "cpi": cpi,
        "ipc": ipc,
        "forwarding_events": forwarding_events,
        "forwarding_event_count": len(forwarding_events),
        "instruction_schedule": records,
        "cycle_by_cycle_schedule": cycle_table,
        "schedule_invariants_verified": invariants_ok,
    }


def solve_pipeline_hazard_and_forwarding_audit(params: dict[str, Any]) -> dict[str, Any]:
    raw_insns = _as_list(params.get("instructions"), "instructions", max_len=MAX_PIPELINE_INSNS)
    if len(raw_insns) == 0:
        raise ValueError("Parameter 'instructions' must contain at least 1 instruction")

    stage_lats = params.get("stage_latencies", {})
    if stage_lats is None:
        stage_lats = {}
    if not isinstance(stage_lats, dict):
        raise ValueError("'stage_latencies' must be an object")

    default_ex_lat = _as_int(
        params.get("ex_latency", stage_lats.get("EX", stage_lats.get("ex"))),
        "ex_latency",
        default=1,
        min_val=1,
        max_val=MAX_PIPELINE_LATENCY,
    )
    default_mul_lat = _as_int(
        params.get("mul_latency", stage_lats.get("MUL", stage_lats.get("mul"))),
        "mul_latency",
        default=3,
        min_val=1,
        max_val=MAX_PIPELINE_LATENCY,
    )
    default_mem_lat = _as_int(
        params.get("mem_latency", stage_lats.get("MEM", stage_lats.get("mem"))),
        "mem_latency",
        default=1,
        min_val=1,
        max_val=MAX_PIPELINE_LATENCY,
    )

    branch_resolve_stage = _as_str(params.get("branch_resolve_stage"), "branch_resolve_stage", default="EX").upper()
    if branch_resolve_stage not in ("ID", "EX"):
        raise ValueError("branch_resolve_stage must be 'ID' or 'EX'")

    regfile_wb_id_bypass = _as_bool(params.get("regfile_wb_id_bypass"), "regfile_wb_id_bypass", default=True)
    mem_to_mem_forwarding = _as_bool(params.get("mem_to_mem_forwarding"), "mem_to_mem_forwarding", default=False)
    pipelined_ex = _as_bool(params.get("pipelined_ex"), "pipelined_ex", default=True)

    raw_zero_regs = _as_list(params.get("hardwired_zero_regs", ["x0", "zero"]), "hardwired_zero_regs", default=["x0", "zero"], max_len=16)
    zero_regs = {_as_str(z, f"hardwired_zero_regs[{i}]") for i, z in enumerate(raw_zero_regs)}

    insns = [
        _parse_pipeline_instruction(raw, idx, default_mul_lat, default_ex_lat, default_mem_lat)
        for idx, raw in enumerate(raw_insns)
    ]

    # Exact static RAW / WAR / WAW + Control hazard detection
    raw_hazards: list[dict[str, Any]] = []
    war_hazards: list[dict[str, Any]] = []
    waw_hazards: list[dict[str, Any]] = []
    control_hazards: list[dict[str, Any]] = []

    latest_write: dict[str, int] = {}
    reads_since_write: dict[str, list[int]] = {}

    for i, inst in enumerate(insns):
        # RAW: consumer reads reg whose most recent writer is prod_i
        for r in inst["reads"]:
            if r in zero_regs:
                continue
            if r in latest_write:
                prod_i = latest_write[r]
                raw_hazards.append(
                    {
                        "type": "RAW",
                        "producer_pc": prod_i,
                        "producer_op": insns[prod_i]["op"],
                        "consumer_pc": i,
                        "consumer_op": inst["op"],
                        "register": r,
                        "distance": i - prod_i,
                        "is_load_use": bool(insns[prod_i]["op"] == "LOAD" and (i - prod_i) == 1),
                    }
                )
            reads_since_write.setdefault(r, []).append(i)

        # WAR & WAW for destination register rd
        rd = inst["rd"]
        if rd is not None and rd not in zero_regs:
            for reader_i in reads_since_write.get(rd, []):
                if reader_i < i:
                    war_hazards.append(
                        {
                            "type": "WAR",
                            "reader_pc": reader_i,
                            "reader_op": insns[reader_i]["op"],
                            "writer_pc": i,
                            "writer_op": inst["op"],
                            "register": rd,
                            "distance": i - reader_i,
                        }
                    )
            if rd in latest_write:
                prev_w = latest_write[rd]
                waw_hazards.append(
                    {
                        "type": "WAW",
                        "first_writer_pc": prev_w,
                        "first_writer_op": insns[prev_w]["op"],
                        "second_writer_pc": i,
                        "second_writer_op": inst["op"],
                        "register": rd,
                        "distance": i - prev_w,
                    }
                )
            latest_write[rd] = i
            reads_since_write[rd] = []

        if inst["op"] == "BEQ" and inst["taken"] and i + 1 < len(insns):
            control_hazards.append(
                {
                    "type": "CONTROL",
                    "branch_pc": i,
                    "affected_next_pc": i + 1,
                    "resolve_stage": branch_resolve_stage,
                }
            )

    sim_with_fwd = _simulate_pipeline(
        insns,
        forwarding=True,
        branch_resolve_stage=branch_resolve_stage,
        regfile_wb_id_bypass=regfile_wb_id_bypass,
        mem_to_mem_forwarding=mem_to_mem_forwarding,
        pipelined_ex=pipelined_ex,
        zero_regs=zero_regs,
    )
    sim_no_fwd = _simulate_pipeline(
        insns,
        forwarding=False,
        branch_resolve_stage=branch_resolve_stage,
        regfile_wb_id_bypass=regfile_wb_id_bypass,
        mem_to_mem_forwarding=mem_to_mem_forwarding,
        pipelined_ex=pipelined_ex,
        zero_regs=zero_regs,
    )

    fwd_dominates = sim_with_fwd["total_cycles"] <= sim_no_fwd["total_cycles"]
    speedup = float(sim_no_fwd["total_cycles"]) / float(sim_with_fwd["total_cycles"])
    stalls_saved = sim_no_fwd["total_stall_cycles"] - sim_with_fwd["total_stall_cycles"]
    cycles_saved = sim_no_fwd["total_cycles"] - sim_with_fwd["total_cycles"]

    verified = bool(
        sim_with_fwd["schedule_invariants_verified"]
        and sim_no_fwd["schedule_invariants_verified"]
        and fwd_dominates
    )

    return {
        "ok": True,
        "action": "pipeline_hazard_and_forwarding_audit",
        "config": {
            "ex_latency": default_ex_lat,
            "mul_latency": default_mul_lat,
            "mem_latency": default_mem_lat,
            "branch_resolve_stage": branch_resolve_stage,
            "regfile_wb_id_bypass": regfile_wb_id_bypass,
            "mem_to_mem_forwarding": mem_to_mem_forwarding,
            "pipelined_ex": pipelined_ex,
            "hardwired_zero_regs": sorted(zero_regs),
        },
        "instruction_count": len(insns),
        "hazards": {
            "RAW": raw_hazards,
            "WAR": war_hazards,
            "WAW": waw_hazards,
            "CONTROL": control_hazards,
        },
        "hazard_counts": {
            "RAW": len(raw_hazards),
            "WAR": len(war_hazards),
            "WAW": len(waw_hazards),
            "CONTROL": len(control_hazards),
            "total": len(raw_hazards) + len(war_hazards) + len(waw_hazards) + len(control_hazards),
        },
        "with_forwarding": sim_with_fwd,
        "without_forwarding": sim_no_fwd,
        "comparison": {
            "cycles_with_forwarding": sim_with_fwd["total_cycles"],
            "cycles_without_forwarding": sim_no_fwd["total_cycles"],
            "cycles_saved": cycles_saved,
            "stalls_with_forwarding": sim_with_fwd["total_stall_cycles"],
            "stalls_without_forwarding": sim_no_fwd["total_stall_cycles"],
            "stalls_eliminated_by_forwarding": stalls_saved,
            "ipc_with_forwarding": sim_with_fwd["ipc"],
            "ipc_without_forwarding": sim_no_fwd["ipc"],
            "speedup_from_forwarding": speedup,
            "forwarding_non_degrading": fwd_dominates,
        },
        "verified": verified,
    }


# ===========================================================================
# Unified Tool Dispatchers
# ===========================================================================
_ACTION_HANDLERS = {
    "combinational_equiv_miter": solve_combinational_equiv_miter,
    "static_timing_analysis": solve_static_timing_analysis,
    "fsm_reachability_and_deadlock": solve_fsm_reachability_and_deadlock,
    "cdc_hazard_and_mtbf_audit": solve_cdc_hazard_and_mtbf_audit,
    "boolean_minimization_quine_mccluskey": solve_boolean_minimization_quine_mccluskey,
    "pipeline_hazard_and_forwarding_audit": solve_pipeline_hazard_and_forwarding_audit,
}


def tool_hardware_rtl_and_timing_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle dispatcher `(action, params)`."""
    try:
        act = _as_str(action, "action")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict or None, got {type(params).__name__}")

        handler = _ACTION_HANDLERS.get(act)
        if handler is None:
            return _fail(
                f"Unknown hardware_rtl_and_timing_oracle action '{act}'; expected one of: {', '.join(VALID_ACTIONS)}"
            )
        return _finalize_result(handler(p))
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_hardware_rtl_and_timing_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'action', 'params'}`, `{'mode', 'params'}`, flat dict, or JSON string."""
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

        raw_action = payload.get("action", payload.get("mode"))
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        if len(raw_action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        action = raw_action.strip()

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
            params = {k: v for k, v in payload.items() if k not in ("action", "mode")}

        return tool_hardware_rtl_and_timing_oracle(action, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def execute_tool(
    arguments: dict[str, Any] | str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Universal execution entrypoint supporting both `(arguments_dict_or_json)` and `(action, params)`."""
    if params is not None and isinstance(arguments, str):
        return tool_hardware_rtl_and_timing_oracle(arguments, params)
    return dispatch_hardware_rtl_and_timing_oracle(arguments)


# Broad lab catalog & unifier compatibility aliases
run_hardware_rtl_and_timing_oracle = dispatch_hardware_rtl_and_timing_oracle
run_tool = dispatch_hardware_rtl_and_timing_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def _build_4bit_rca_and_cla_netlists(*, inject_cla_bug: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact 4-bit Ripple-Carry Adder and 4-bit Carry-Lookahead Adder netlists."""
    inputs = ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3", "cin"]
    outputs = ["s0", "s1", "s2", "s3", "cout"]

    # Ripple-Carry Adder
    rca_gates: list[dict[str, Any]] = []
    c_prev = "cin"
    for i in range(4):
        rca_gates.append({"name": f"p{i}", "op": "XOR", "inputs": [f"a{i}", f"b{i}"]})
        rca_gates.append({"name": f"g{i}", "op": "AND", "inputs": [f"a{i}", f"b{i}"]})
        rca_gates.append({"name": f"s{i}", "op": "XOR", "inputs": [f"p{i}", c_prev]})
        rca_gates.append({"name": f"pc{i}", "op": "AND", "inputs": [f"p{i}", c_prev]})
        c_out = "cout" if i == 3 else f"c{i + 1}"
        rca_gates.append({"name": c_out, "op": "OR", "inputs": [f"g{i}", f"pc{i}"]})
        c_prev = c_out

    # Carry-Lookahead Adder (direct expanded carry equations)
    cla_gates: list[dict[str, Any]] = []
    for i in range(4):
        cla_gates.append({"name": f"p{i}", "op": "XOR", "inputs": [f"a{i}", f"b{i}"]})
        cla_gates.append({"name": f"g{i}", "op": "AND", "inputs": [f"a{i}", f"b{i}"]})
    # c1 = g0 | (p0 & cin)
    cla_gates.append({"name": "t1_0", "op": "AND", "inputs": ["p0", "cin"]})
    cla_gates.append({"name": "c1", "op": "OR", "inputs": ["g0", "t1_0"]})
    # c2 = g1 | (p1 & g0) | (p1 & p0 & cin)
    cla_gates.append({"name": "t2_0", "op": "AND", "inputs": ["p1", "g0"]})
    cla_gates.append({"name": "t2_1", "op": "AND", "inputs": ["p1", "p0", "cin"]})
    cla_gates.append({"name": "c2", "op": "OR", "inputs": ["g1", "t2_0", "t2_1"]})
    # c3 = g2 | (p2 & g1) | (p2 & p1 & g0) | (p2 & p1 & p0 & cin)
    cla_gates.append({"name": "t3_0", "op": "AND", "inputs": ["p2", "g1"]})
    cla_gates.append({"name": "t3_1", "op": "AND", "inputs": ["p2", "p1", "g0"]})
    cla_gates.append({"name": "t3_2", "op": "AND", "inputs": ["p2", "p1", "p0", "cin"]})
    cla_gates.append({"name": "c3", "op": "OR", "inputs": ["g2", "t3_0", "t3_1", "t3_2"]})
    # cout = g3 | (p3 & g2) | (p3 & p2 & g1) | (p3 & p2 & p1 & g0) | (p3 & p2 & p1 & p0 & cin)
    cla_gates.append({"name": "t4_0", "op": "AND", "inputs": ["p3", "g2"]})
    cla_gates.append({"name": "t4_1", "op": "AND", "inputs": ["p3", "p2", "g1"]})
    cla_gates.append({"name": "t4_2", "op": "AND", "inputs": ["p3", "p2", "p1", "g0"]})
    cla_gates.append({"name": "t4_3", "op": "AND", "inputs": ["p3", "p2", "p1", "p0", "cin"]})
    if inject_cla_bug:
        # Subtle carry bug: drop t4_3 term (only triggers when a+b+cin generates full 4-bit propagate chain!)
        cla_gates.append({"name": "cout", "op": "OR", "inputs": ["g3", "t4_0", "t4_1", "t4_2"]})
    else:
        cla_gates.append({"name": "cout", "op": "OR", "inputs": ["g3", "t4_0", "t4_1", "t4_2", "t4_3"]})

    cla_gates.append({"name": "s0", "op": "XOR", "inputs": ["p0", "cin"]})
    cla_gates.append({"name": "s1", "op": "XOR", "inputs": ["p1", "c1"]})
    cla_gates.append({"name": "s2", "op": "XOR", "inputs": ["p2", "c2"]})
    cla_gates.append({"name": "s3", "op": "XOR", "inputs": ["p3", "c3"]})

    return (
        {"inputs": inputs, "outputs": outputs, "gates": rca_gates},
        {"inputs": inputs, "outputs": outputs, "gates": cla_gates},
    )


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 6 hardware RTL/STA/CDC domains."""
    rca, cla = _build_4bit_rca_and_cla_netlists(inject_cla_bug=False)
    _, cla_bug = _build_4bit_rca_and_cla_netlists(inject_cla_bug=True)

    eq_pass = tool_hardware_rtl_and_timing_oracle("combinational_equiv_miter", {"netlist_a": rca, "netlist_b": cla})
    eq_bug = tool_hardware_rtl_and_timing_oracle("combinational_equiv_miter", {"netlist_a": rca, "netlist_b": cla_bug})

    sta_res = tool_hardware_rtl_and_timing_oracle(
        "static_timing_analysis",
        {
            "clock_period": 2.0,
            "time_unit": "ns",
            "t_clk_q": 0.25,
            "t_clk_q_cd": 0.15,
            "t_setup": 0.15,
            "t_hold": 0.10,
            "t_skew": 0.05,
            "nodes": [
                {"id": "FF_A", "type": "register"},
                {"id": "U1", "type": "comb", "t_pd": 0.60, "t_cd": 0.30},
                {"id": "U2", "type": "comb", "t_pd": 0.70, "t_cd": 0.35},
                {"id": "U3", "type": "comb", "t_pd": 0.55, "t_cd": 0.25},
                {"id": "FF_B", "type": "register"},
            ],
            "edges": [
                ["FF_A", "U1"],
                ["U1", "U2"],
                ["U2", "U3"],
                ["U3", "FF_B"],
                ["FF_A", "U3"],
            ],
        },
    )

    fsm_res = tool_hardware_rtl_and_timing_oracle(
        "fsm_reachability_and_deadlock",
        {
            "states": ["IDLE", "REQ", "GRANT", "ERR", "ORPHAN"],
            "initial_state": "IDLE",
            "bad_states": ["ERR"],
            "transitions": [
                {"src": "IDLE", "dst": "REQ", "guard": "req"},
                {"src": "REQ", "dst": "GRANT", "guard": "ack"},
                {"src": "GRANT", "dst": "IDLE", "guard": "done"},
                {"src": "REQ", "dst": "ERR", "guard": "timeout"},
                {"src": "ORPHAN", "dst": "IDLE", "guard": "rst"},
            ],
        },
    )

    cdc_res = tool_hardware_rtl_and_timing_oracle(
        "cdc_hazard_and_mtbf_audit",
        {
            "clocks": {
                "clk_fast": {"freq_mhz": 200.0},
                "clk_slow": {"freq_mhz": 100.0},
            },
            "mtbf_params": {"tau_ps": 25.0, "T_0_ps": 100.0, "t_res_ps": 2000.0, "min_sync_stages": 2},
            "flip_flops": [
                {"id": "g0_src", "clock": "clk_fast", "f_data_mhz": 50.0},
                {"id": "g0_s1", "clock": "clk_slow", "role": "sync_ff1"},
                {"id": "g0_s2", "clock": "clk_slow", "role": "sync_ff2"},
                {"id": "g1_src", "clock": "clk_fast", "f_data_mhz": 50.0},
                {"id": "g1_s1", "clock": "clk_slow", "role": "sync_ff1"},
                {"id": "g1_s2", "clock": "clk_slow", "role": "sync_ff2"},
                {"id": "bad_src", "clock": "clk_fast"},
                {"id": "bad_dst", "clock": "clk_slow"},
            ],
            "comb_nodes": [{"id": "g_comb", "op": "XOR"}, {"id": "glitch_and", "op": "AND"}],
            "edges": [
                ["g0_src", "g0_s1"],
                ["g0_s1", "g0_s2"],
                ["g1_src", "g1_s1"],
                ["g1_s1", "g1_s2"],
                ["g0_s2", "g_comb"],
                ["g1_s2", "g_comb"],
                ["bad_src", "glitch_and"],
                ["glitch_and", "bad_dst"],
            ],
            "buses": [{"name": "gray_ptr", "bits": ["g0_src", "g1_src"], "encoding": "gray"}],
        },
    )

    qm_res = tool_hardware_rtl_and_timing_oracle(
        "boolean_minimization_quine_mccluskey",
        {
            "variables": ["A", "B", "C", "D"],
            "minterms": [0, 1, 2, 5, 6, 7, 8, 9, 10, 14],
            "dont_cares": [4, 12],
        },
    )

    pipe_res = tool_hardware_rtl_and_timing_oracle(
        "pipeline_hazard_and_forwarding_audit",
        {
            "instructions": [
                {"op": "LOAD", "rd": "R1", "rs1": "R10"},
                {"op": "ADD", "rd": "R2", "rs1": "R1", "rs2": "R3"},
                {"op": "SUB", "rd": "R4", "rs1": "R2", "rs2": "R5"},
                {"op": "MUL", "rd": "R6", "rs1": "R4", "rs2": "R7"},
                {"op": "STORE", "rs1": "R10", "rs2": "R6"},
            ],
            "mul_latency": 3,
        },
    )

    checks = {
        "adder_4bit_rca_vs_cla_equivalent": bool(eq_pass.get("ok") and eq_pass.get("status") == "EQUIVALENT" and eq_pass.get("verified")),
        "adder_4bit_bug_counterexample_verified": bool(
            eq_bug.get("ok") and eq_bug.get("status") == "NON_EQUIVALENT" and eq_bug.get("simulation_verified")
        ),
        "sta_wns_tns_and_tmin_exact": bool(
            sta_res.get("ok")
            and sta_res.get("verified")
            and abs(sta_res.get("t_min", 0.0) - 2.2) < 1e-12
            and abs(sta_res.get("wns", 0.0) - (-0.2)) < 1e-12
        ),
        "fsm_deadlock_unreachable_and_cex_verified": bool(
            fsm_res.get("ok")
            and fsm_res.get("verified")
            and fsm_res.get("safety_holds") is False
            and fsm_res.get("unreachable_states") == ["ORPHAN"]
            and fsm_res.get("deadlock_states") == ["ERR"]
            and fsm_res.get("shortest_counterexample", {}).get("length") == 2
        ),
        "cdc_hazards_and_mtbf_verified": bool(
            cdc_res.get("ok")
            and cdc_res.get("verified")
            and cdc_res.get("cdc_clean") is False
            and cdc_res.get("hazard_counts_by_type", {}).get("COMB_LOGIC_BEFORE_SYNC_FF1") == 1
            and cdc_res.get("hazard_counts_by_type", {}).get("UNSYNCHRONIZED_CDC_CROSSING") == 1
        ),
        "quine_mccluskey_minimal_sop_verified": bool(
            qm_res.get("ok") and qm_res.get("verified") and qm_res.get("truth_table_mismatches") == 0
        ),
        "pipeline_forwarding_speedup_verified": bool(
            pipe_res.get("ok")
            and pipe_res.get("verified")
            and pipe_res.get("comparison", {}).get("cycles_saved", 0) > 0
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": TOOL_NAME,
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "rca_vs_cla_status": eq_pass.get("status"),
                "rca_vs_cla_cnf_clauses": eq_pass.get("solver_stats", {}).get("cnf_clauses"),
                "buggy_cla_status": eq_bug.get("status"),
                "sta_wns_ns": sta_res.get("wns"),
                "sta_t_min_ns": sta_res.get("t_min"),
                "sta_f_max_mhz": sta_res.get("f_max_mhz"),
                "fsm_cex_length": fsm_res.get("shortest_counterexample", {}).get("length"),
                "cdc_hazard_count": cdc_res.get("hazard_count"),
                "qm_minimal_sop": qm_res.get("minimal_sop"),
                "pipeline_cycles_fwd": pipe_res.get("comparison", {}).get("cycles_with_forwarding"),
                "pipeline_cycles_nofwd": pipe_res.get("comparison", {}).get("cycles_without_forwarding"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave 21E Tool #69: Deterministic Hardware RTL Formal Equivalence, "
            "STA, FSM Model Checking, CDC/MTBF, Quine-McCluskey & Pipeline Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 domains.")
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
                f"[Wave 21E Tool #69 Hardware RTL & Timing Oracle DEMO] "
                f"4b_RCA==CLA:{s['rca_vs_cla_status']} ({s['rca_vs_cla_cnf_clauses']} clauses) | "
                f"BuggyCLA:{s['buggy_cla_status']} | "
                f"STA_Tmin={s['sta_t_min_ns']:.3f}ns (Fmax={s['sta_f_max_mhz']:.1f}MHz) | "
                f"FSM_CEX={s['fsm_cex_length']} | "
                f"CDC_Hazards={s['cdc_hazard_count']} | "
                f"QM={s['qm_minimal_sop']} | "
                f"Pipe={s['pipeline_cycles_fwd']}/{s['pipeline_cycles_nofwd']}cyc | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_hardware_rtl_and_timing_oracle({"action": args.action, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
