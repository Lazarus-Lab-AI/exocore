#!/usr/bin/env python3
"""Wave 13 Tool #42: Deterministic Compiler IR, SSA Optimization, Register Allocation & Polyhedral Loop Verifier.

100% pure Python stdlib ONLY, deterministic, zero-fabrication compiler verification oracle:
  - ZERO third-party dependencies (pure Python stdlib only)
  - ZERO `eval` / `exec` / `compile` / `__import__` / `subprocess` / `shell=True` / network calls
  - Strict fail-closed adversarial resilience (`json.dumps(..., allow_nan=False)`,
    strict finite bounds, recursion/size caps, < 100 ms latency guarantee)

5 Deep Mathematically Exact Modes:
  1. `ssa_cfg_dominance`:
     - Exact Cooper-Harvey-Kennedy (2001) iterative immediate dominators (`idom`), dominator
       tree, full dominator sets, and natural loop / backedge detection (works on arbitrary
       reducible and irreducible CFGs).
     - Exact Cytron et al. (1991) dominance frontiers (`DF`, including entry-backedge edge case)
       and iterated dominance frontier (`DF+`) minimal SSA & pruned SSA phi-node insertion,
       plus complete stack-based SSA variable renaming.
     - Exact backward live-in / live-out dataflow fixed-point equations and forward must/may
       definite-initialization dataflow to detect unreachable blocks and definite / maybe
       use-before-def bugs.
  2. `ir_optimize_and_verify`:
     - Real SSA / three-address IR optimization passes run to fixed point:
         (a) Sparse Conditional Constant Propagation (SCCP, Wegman-Zadeck 3-level lattice),
         (b) Sound Algebraic Simplification (identity, absorbing, reassociation, bitwise, cmp),
         (c) Transitive Copy Propagation,
         (d) Global Value Numbering / Common Subexpression Elimination (GVN/CSE with
             commutativity canonicalization),
         (e) Dead Code Elimination (DCE backward mark-and-sweep from live roots).
     - Exact semantic equivalence verifier combining exact multivariate rational (`Fraction`)
       symbolic polynomial equivalence proving AND deterministic edge-case + seeded vector
       execution — catches unsound/buggy candidate transformations with concrete counterexamples!
  3. `polyhedral_loop_dependence`:
     - Exact GCD test + direction-constrained Banerjee bounds test + exact coupled integer
       distance/direction vector solver (exact `Fraction` RREF + Fourier-Motzkin elimination
       + verified concrete integer witness `(I*, J*)`) for nested affine loops `A[a*i + b*j + c]`.
     - Exact legality checks for loop interchange (adjacent & non-adjacent), unimodular loop
       skewing (with minimum legal skew factor `f_min` unlocking skewed interchange/tiling),
       rectangular loop tiling (with exact halo-aware tile working-set footprint & L1/L2 cache
       fit), and DOALL parallelism / SIMD vectorization width legality & stride analysis.
  4. `register_alloc_graph_color`:
     - Exact interference graph construction from live intervals (half-open or closed), CFG /
       basic-block liveness, or explicit interference/move edges.
     - Chaitin-Briggs simplify / conservative Briggs-George coalesce / optimistic potential-spill
       (`spill_cost / degree`) / select `k`-coloring solver with certified maximum-clique
       chromatic lower bound (`Bron-Kerbosch` with pivoting) and zero-trust coloring verification.
  5. `instruction_schedule_dag`:
     - Exact RAW / WAR / WAW register + memory-region dependence DAG construction with
       per-instruction latencies and issue-width / functional-unit resource constraints.
     - Exact critical-path lower bound (`ASAP`, `ALAP`, `slack`, critical-path witness),
       resource-constrained list scheduling with zero-trust schedule verification, and exact
       software-pipelining Minimum Initiation Interval (`ResMII`, `RecMII` via exact Lawler /
       Bellman-Ford negative-cycle binary search with critical recurrence cycle witness,
       `MII = max(RecMII, ResMII)`) plus modulo reservation schedule check.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from fractions import Fraction
import hashlib
import json
import math
import random
import re
import sys
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Metadata & Strict Safety / Resource Caps (< 100 ms guarantee)
# ---------------------------------------------------------------------------
MODULE_NAME = "compiler_ir_and_polyhedral_oracle"
MODULE_VERSION = "1.0.0"
TOOL_NUMBER = 42
SCHEMA_VERSION = "exocore.compiler_ir_and_polyhedral_oracle.v1"

MAX_INPUT_NESTING_DEPTH = 32
MAX_INPUT_NODES = 12_000
MAX_STRING_BYTES = 131_072
MAX_JSON_PAYLOAD_BYTES = 262_144

# Per-mode hard bounds
MAX_CFG_BLOCKS = 256
MAX_CFG_INSTRS_TOTAL = 4_096
MAX_CFG_VARS = 512

MAX_IR_INSTRS = 512
MAX_IR_OPT_ITERS = 16
MAX_SYM_DEGREE = 12
MAX_SYM_TERMS = 256
MAX_INT_BIT_LENGTH = 256
MAX_VECTOR_TESTS = 128

MAX_POLY_LOOPS = 6
MAX_POLY_ACCESSES = 32
MAX_POLY_SUBSCRIPT_DIMS = 6
MAX_POLY_BOUND_ABS = 1_000_000
MAX_POLY_FM_INEQS = 256
MAX_POLY_DIR_VECTORS = 256

MAX_REG_VARS = 256
MAX_REG_EDGES = 8_192
MAX_REG_K = 256
MAX_CLIQUE_STEPS = 20_000

MAX_SCHED_INSTRS = 256
MAX_SCHED_ISSUE_WIDTH = 32
MAX_SCHED_LATENCY = 256
MAX_SCHED_LOOPS_EDGES = 1_024

SUPPORTED_MODES: tuple[str, ...] = (
    "ssa_cfg_dominance",
    "ir_optimize_and_verify",
    "polyhedral_loop_dependence",
    "register_alloc_graph_color",
    "instruction_schedule_dag",
)

_IDENT_RE = re.compile(r"^[A-Za-z_%$][A-Za-z0-9_.$]*$")
_INT_LIT_RE = re.compile(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$")


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "compiler_ir_and_polyhedral_oracle",
        "description": (
            "Wave 13 Tool #42: Pure-stdlib Deterministic Compiler IR, SSA Optimization, "
            "Register Allocation & Polyhedral Loop Verifier (zero eval/exec/subprocess, "
            "fail-closed finite JSON, < 100 ms). Modes: "
            "`ssa_cfg_dominance` (Cooper-Harvey-Kennedy immediate dominators, dominance frontiers, "
            "minimal & pruned SSA phi-node insertion, SSA renaming, live-in/live-out fixed-point "
            "dataflow, natural loops, unreachable block & use-before-def detection), "
            "`ir_optimize_and_verify` (SCCP, algebraic simplification, copy propagation, GVN/CSE, "
            "DCE passes + exact multivariate rational symbolic & deterministic vector semantic "
            "equivalence prover catching buggy transformations), "
            "`polyhedral_loop_dependence` (exact GCD test, direction-constrained Banerjee bounds "
            "test, coupled integer distance/direction vectors, loop interchange, unimodular skewing, "
            "tiling legality & L1/L2 cache working-set footprint, DOALL parallel & SIMD vectorization), "
            "`register_alloc_graph_color` (exact liveness-interval/CFG interference graph, "
            "Chaitin-Briggs simplify/coalesce/select k-coloring with spill_cost/degree selection, "
            "certified max-clique chromatic lower bound, verified register map & spill list), "
            "`instruction_schedule_dag` (exact RAW/WAR/WAW dependence DAG, ASAP/ALAP slack critical "
            "path lower bound, resource-constrained list scheduling, and exact software-pipelining "
            "RecMII/ResMII/MII calculation)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_MODES),
                    "description": "Compiler analysis / verification mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "For `ssa_cfg_dominance`: {blocks, entry?, function_params?, ssa_variables?}. "
                        "For `ir_optimize_and_verify`: {instructions (or ir), candidate_ir?, inputs?, outputs?, passes?, num_vectors?, seed?}. "
                        "For `polyhedral_loop_dependence`: {loops, accesses (or writes/reads/statement), interchange_levels?, skew?, tile_sizes?, element_bytes?, l1_cache_bytes?, l2_cache_bytes?, vector_width?}. "
                        "For `register_alloc_graph_color`: {k (or num_registers), intervals? | blocks? | instructions? | interference_edges?, variables?, move_edges?, spill_costs?, precolored?, interval_mode?, enable_coalescing?, register_names?}. "
                        "For `instruction_schedule_dag`: {instructions, issue_width?, resource_units?, op_latencies?, war_latency?, waw_latency?, loop_carried_dependences?, explicit_edges?, priority_heuristic?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Canonical schema aliases for automatic discovery across lab scanners
COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA = OPENAI_COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA
COMPILER_IR_POLYHEDRAL_TOOL_SCHEMA = OPENAI_COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation, JSON Safety & Hashing Helpers
# ---------------------------------------------------------------------------
def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_NESTING_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iteratively validate nesting depth, node count, finite floats, and string bounds."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeds maximum allowed ({max_depth})")
        if nodes > max_nodes:
            raise ValueError(f"Input structure exceeds maximum node count ({max_nodes})")
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite floating-point value ({cur!r}) is not allowed")
        elif isinstance(cur, str):
            if len(cur.encode("utf-8", errors="replace")) > MAX_STRING_BYTES:
                raise ValueError(f"String input exceeds maximum allowed size ({MAX_STRING_BYTES} bytes)")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Dictionary keys must be strings, got {type(k).__name__}")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _as_strict_int(
    value: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer (bool not allowed), got {type(value).__name__}")
    if min_val is not None and value < min_val:
        raise ValueError(f"'{name}' ({value}) must be >= {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"'{name}' ({value}) must be <= {max_val}")
    return int(value)


def _as_strict_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a finite number (bool not allowed), got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"'{name}' must be finite, got {value!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"'{name}' ({fv}) must be >= {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"'{name}' ({fv}) must be <= {max_val}")
    return fv


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a boolean, got {type(value).__name__}")
    return value


def _as_strict_str(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
    max_len: int = MAX_STRING_BYTES,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    if len(value.encode("utf-8", errors="replace")) > max_len:
        raise ValueError(f"'{name}' exceeds maximum allowed size of {max_len} bytes")
    return value


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert structures to strictly finite JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Refusing to emit non-finite float: {obj!r}")
        return float(obj)
    if isinstance(obj, Fraction):
        return str(obj.numerator) if obj.denominator == 1 else f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_json_safe(v) for v in sorted(obj, key=lambda x: str(x))]
    raise TypeError(f"Unsupported non-JSON type in output: {type(obj).__name__}")


def _attach_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    safe = _to_json_safe(payload)
    canonical = json.dumps(safe, sort_keys=True, separators=(",", ":"), allow_nan=False)
    safe["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return safe


def _is_int_literal(tok: str) -> bool:
    return bool(_INT_LIT_RE.match(tok.strip()))


def _parse_int_literal(tok: str) -> int:
    s = tok.strip()
    val = int(s, 0)
    if val.bit_length() > MAX_INT_BIT_LENGTH:
        raise ValueError(f"Integer literal bit length exceeds cap ({MAX_INT_BIT_LENGTH})")
    return val


def _is_var_name(tok: str) -> bool:
    s = tok.strip()
    return bool(_IDENT_RE.match(s)) and not _is_int_literal(s)


# ===========================================================================
# Shared IR Instruction Parser (Zero eval/exec/compile)
# ===========================================================================
_BIN_OP_SYMBOLS: dict[str, str] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "//": "div",
    "%": "mod",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shl",
    ">>": "shr",
    "==": "eq",
    "!=": "ne",
    "<=": "le",
    ">=": "ge",
    "<": "lt",
    ">": "gt",
}

_SUPPORTED_IR_OPS: frozenset[str] = frozenset({
    "const", "copy", "mov", "assign",
    "add", "sub", "mul", "div", "sdiv", "mod", "srem",
    "neg", "not", "bitnot",
    "and", "or", "xor", "shl", "shr",
    "eq", "ne", "lt", "le", "gt", "ge",
    "select", "phi",
    "load", "store", "call",
    "br", "cond_br", "jmp", "goto", "ret", "return", "nop",
})

_OP_ALIASES: dict[str, str] = {
    "mov": "copy",
    "assign": "copy",
    "sdiv": "div",
    "srem": "mod",
    "bitnot": "not",
    "cond_br": "br",
    "goto": "jmp",
    "return": "ret",
}

_BIN_EXPR_RE = re.compile(
    r"^\s*([A-Za-z0-9_.$%+-]+)\s*(<<|>>|==|!=|<=|>=|//|[+\-*/%&|^<>])\s*([A-Za-z0-9_.$%+-]+)\s*$"
)
_CALL_EXPR_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$")
_BR_TERNARY_RE = re.compile(
    r"^\s*(?:br|if)\s+([A-Za-z0-9_.$%+-]+)\s*(?:\?|,)\s*([A-Za-z0-9_.$%]+)\s*(?::|,)\s*([A-Za-z0-9_.$%]+)\s*$"
)


def _parse_operand_atom(val: Any) -> int | str:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BIT_LENGTH:
            raise ValueError(f"Integer operand bit length exceeds cap ({MAX_INT_BIT_LENGTH})")
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("Empty instruction operand")
        if _is_int_literal(s):
            return _parse_int_literal(s)
        if not _is_var_name(s):
            raise ValueError(f"Invalid variable identifier '{s}'")
        return s
    raise ValueError(f"Unsupported operand type: {type(val).__name__}")


def _parse_instruction(raw: Any, idx: int) -> dict[str, Any]:
    """Normalize a dict or 3AC string instruction into a canonical IR dict."""
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() == "nop":
            return {"op": "nop", "dst": None, "args": [], "raw": s}

        if s.lower().startswith(("ret ", "return ")) or s.lower() in ("ret", "return"):
            parts = s.split(None, 1)
            if len(parts) == 1:
                return {"op": "ret", "dst": None, "args": [], "raw": s}
            arg_tokens = [a.strip() for a in parts[1].split(",") if a.strip()]
            return {"op": "ret", "dst": None, "args": [_parse_operand_atom(a) for a in arg_tokens], "raw": s}

        if s.lower().startswith(("jmp ", "goto ")):
            target = s.split(None, 1)[1].strip()
            if not _is_var_name(target):
                raise ValueError(f"Instruction {idx}: invalid jump target '{target}'")
            return {"op": "jmp", "dst": None, "args": [], "targets": [target], "raw": s}

        m_br = _BR_TERNARY_RE.match(s)
        if m_br:
            cond = _parse_operand_atom(m_br.group(1))
            t_lbl = m_br.group(2).strip()
            f_lbl = m_br.group(3).strip()
            return {"op": "br", "dst": None, "args": [cond], "targets": [t_lbl, f_lbl], "raw": s}

        if "=" not in s:
            raise ValueError(f"Instruction {idx}: cannot parse '{s}'")
        lhs_raw, rhs_raw = s.split("=", 1)
        dst = lhs_raw.strip()
        if not _is_var_name(dst):
            raise ValueError(f"Instruction {idx}: invalid destination variable '{dst}'")
        rhs = rhs_raw.strip()

        # Call-style expression: select(c, a, b), phi(B1: x1, B2: x2), add(a, b)
        m_call = _CALL_EXPR_RE.match(rhs)
        if m_call:
            cname = m_call.group(1).lower()
            inner = m_call.group(2).strip()
            if cname == "phi":
                sources: dict[str, int | str] = {}
                for part in inner.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    if ":" not in part:
                        raise ValueError(f"Instruction {idx}: phi entry must be 'Block: var', got '{part}'")
                    blk, val_s = part.split(":", 1)
                    sources[blk.strip()] = _parse_operand_atom(val_s.strip())
                return {
                    "op": "phi",
                    "dst": dst,
                    "args": list(sources.values()),
                    "sources": sources,
                    "raw": s,
                }
            arg_list = [_parse_operand_atom(a.strip()) for a in inner.split(",") if a.strip()]
            op_norm = _OP_ALIASES.get(cname, cname)
            if op_norm not in _SUPPORTED_IR_OPS:
                raise ValueError(f"Instruction {idx}: unsupported operation '{cname}'")
            return {"op": op_norm, "dst": dst, "args": arg_list, "raw": s}

        # Unary negation / bitwise not (check before binary so `-x` isn't split)
        if rhs.startswith("-") and not _is_int_literal(rhs):
            inner_atom = rhs[1:].strip()
            if _is_var_name(inner_atom):
                return {"op": "neg", "dst": dst, "args": [_parse_operand_atom(inner_atom)], "raw": s}
        if rhs.startswith("~"):
            inner_atom = rhs[1:].strip()
            return {"op": "not", "dst": dst, "args": [_parse_operand_atom(inner_atom)], "raw": s}

        # Constant or simple copy
        if _is_int_literal(rhs):
            return {"op": "const", "dst": dst, "args": [_parse_int_literal(rhs)], "raw": s}
        if _is_var_name(rhs):
            return {"op": "copy", "dst": dst, "args": [rhs], "raw": s}

        # Binary expression
        m_bin = _BIN_EXPR_RE.match(rhs)
        if m_bin:
            a1 = _parse_operand_atom(m_bin.group(1))
            sym = m_bin.group(2)
            a2 = _parse_operand_atom(m_bin.group(3))
            return {"op": _BIN_OP_SYMBOLS[sym], "dst": dst, "args": [a1, a2], "raw": s}

        raise ValueError(f"Instruction {idx}: unsupported expression '{rhs}'")

    if isinstance(raw, dict):
        # Support CFG-style {"def": "x", "uses": ["a", "b"]} shorthand too
        if "op" not in raw and ("def" in raw or "defs" in raw or "uses" in raw):
            dst_val = raw.get("def", raw.get("dst"))
            defs_list: list[str] = []
            if dst_val is not None:
                d_str = _as_strict_str(dst_val, f"instr[{idx}].def", max_len=128).strip()
                if not _is_var_name(d_str):
                    raise ValueError(f"Instruction {idx}: invalid def variable '{d_str}'")
                defs_list.append(d_str)
            if "defs" in raw and raw["defs"] is not None:
                if not isinstance(raw["defs"], list):
                    raise ValueError(f"Instruction {idx}: 'defs' must be a list")
                for d in raw["defs"]:
                    d_str = _as_strict_str(d, f"instr[{idx}].defs", max_len=128).strip()
                    if not _is_var_name(d_str):
                        raise ValueError(f"Instruction {idx}: invalid def variable '{d_str}'")
                    if d_str not in defs_list:
                        defs_list.append(d_str)
            uses_raw = raw.get("uses", raw.get("args", []))
            if not isinstance(uses_raw, list):
                raise ValueError(f"Instruction {idx}: 'uses' must be a list")
            uses_parsed = [_parse_operand_atom(u) for u in uses_raw]
            return {
                "op": "generic",
                "dst": defs_list[0] if defs_list else None,
                "defs": defs_list,
                "args": uses_parsed,
                "raw": raw,
            }

        op_raw = _as_strict_str(raw.get("op", ""), f"instr[{idx}].op", max_len=64).strip().lower()
        op = _OP_ALIASES.get(op_raw, op_raw)
        if op not in _SUPPORTED_IR_OPS:
            raise ValueError(f"Instruction {idx}: unsupported op '{op_raw}'")

        dst: str | None = None
        if raw.get("dst") is not None or raw.get("def") is not None:
            d_raw = raw.get("dst", raw.get("def"))
            dst = _as_strict_str(d_raw, f"instr[{idx}].dst", max_len=128).strip()
            if not _is_var_name(dst):
                raise ValueError(f"Instruction {idx}: invalid dst '{dst}'")

        args: list[int | str] = []
        if op == "const":
            if "value" in raw:
                args = [_parse_operand_atom(raw["value"])]
            elif "args" in raw and isinstance(raw["args"], list) and len(raw["args"]) == 1:
                args = [_parse_operand_atom(raw["args"][0])]
            else:
                raise ValueError(f"Instruction {idx}: 'const' requires 'value' or 1-element 'args'")
            if not isinstance(args[0], int):
                raise ValueError(f"Instruction {idx}: 'const' value must be an integer")
        elif op == "copy":
            if "src" in raw:
                args = [_parse_operand_atom(raw["src"])]
            elif "value" in raw:
                args = [_parse_operand_atom(raw["value"])]
            elif "args" in raw and isinstance(raw["args"], list) and len(raw["args"]) == 1:
                args = [_parse_operand_atom(raw["args"][0])]
            else:
                raise ValueError(f"Instruction {idx}: 'copy' requires 'src' or 1-element 'args'")
        elif op == "phi":
            sources_raw = raw.get("sources")
            if not isinstance(sources_raw, dict) or not sources_raw:
                raise ValueError(f"Instruction {idx}: 'phi' requires non-empty dict 'sources'")
            sources_clean: dict[str, int | str] = {}
            for blk, aval in sources_raw.items():
                sources_clean[_as_strict_str(blk, f"instr[{idx}].phi_block", max_len=128).strip()] = _parse_operand_atom(aval)
            return {
                "op": "phi",
                "dst": dst,
                "args": list(sources_clean.values()),
                "sources": sources_clean,
                "raw": raw,
            }
        elif op == "br":
            cond_raw = raw.get("cond", raw["args"][0] if isinstance(raw.get("args"), list) and raw["args"] else None)
            if cond_raw is None:
                raise ValueError(f"Instruction {idx}: 'br' requires 'cond'")
            args = [_parse_operand_atom(cond_raw)]
            targets: list[str] = []
            if "targets" in raw and isinstance(raw["targets"], list):
                targets = [_as_strict_str(t, f"instr[{idx}].targets", max_len=128).strip() for t in raw["targets"]]
            else:
                t_true = raw.get("true", raw.get("then"))
                t_false = raw.get("false", raw.get("else"))
                if t_true is not None:
                    targets.append(_as_strict_str(t_true, f"instr[{idx}].true", max_len=128).strip())
                if t_false is not None:
                    targets.append(_as_strict_str(t_false, f"instr[{idx}].false", max_len=128).strip())
            return {"op": "br", "dst": None, "args": args, "targets": targets, "raw": raw}
        elif op == "jmp":
            targets = []
            if "target" in raw and raw["target"] is not None:
                targets = [_as_strict_str(raw["target"], f"instr[{idx}].target", max_len=128).strip()]
            elif "targets" in raw and isinstance(raw["targets"], list):
                targets = [_as_strict_str(t, f"instr[{idx}].targets", max_len=128).strip() for t in raw["targets"]]
            return {"op": "jmp", "dst": None, "args": [], "targets": targets, "raw": raw}
        elif op == "ret":
            if "args" in raw and isinstance(raw["args"], list):
                args = [_parse_operand_atom(a) for a in raw["args"]]
            elif "value" in raw and raw["value"] is not None:
                args = [_parse_operand_atom(raw["value"])]
            elif "uses" in raw and isinstance(raw["uses"], list):
                args = [_parse_operand_atom(a) for a in raw["uses"]]
            else:
                args = []
        elif op == "nop":
            args = []
        else:
            raw_args = raw.get("args", raw.get("uses", []))
            if not isinstance(raw_args, list):
                raise ValueError(f"Instruction {idx}: 'args' must be a list")
            args = [_parse_operand_atom(a) for a in raw_args]

        # Validate arity for pure arithmetic/logic ops
        if op in ("add", "sub", "mul", "div", "mod", "and", "or", "xor", "shl", "shr", "eq", "ne", "lt", "le", "gt", "ge"):
            if len(args) != 2:
                raise ValueError(f"Instruction {idx}: binary op '{op}' requires exactly 2 args, got {len(args)}")
            if dst is None:
                raise ValueError(f"Instruction {idx}: op '{op}' requires 'dst'")
        elif op in ("neg", "not"):
            if len(args) != 1:
                raise ValueError(f"Instruction {idx}: unary op '{op}' requires exactly 1 arg, got {len(args)}")
            if dst is None:
                raise ValueError(f"Instruction {idx}: op '{op}' requires 'dst'")
        elif op == "select":
            if len(args) != 3:
                raise ValueError(f"Instruction {idx}: 'select' requires 3 args [cond, true_val, false_val]")
            if dst is None:
                raise ValueError(f"Instruction {idx}: 'select' requires 'dst'")
        elif op in ("const", "copy"):
            if dst is None:
                raise ValueError(f"Instruction {idx}: op '{op}' requires 'dst'")

        return {"op": op, "dst": dst, "args": args, "raw": raw}

    raise ValueError(f"Instruction {idx} must be a dict or string, got {type(raw).__name__}")


def _instr_defs(ins: Mapping[str, Any]) -> list[str]:
    if "defs" in ins and isinstance(ins["defs"], list):
        return [str(d) for d in ins["defs"] if isinstance(d, str)]
    dst = ins.get("dst")
    return [dst] if isinstance(dst, str) else []


def _instr_uses(ins: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    if ins.get("op") == "phi" and isinstance(ins.get("sources"), dict):
        for v in ins["sources"].values():
            if isinstance(v, str) and v not in out:
                out.append(v)
        return out
    for a in ins.get("args", []):
        if isinstance(a, str) and a not in out:
            out.append(a)
    return out


def _format_ir_instr(ins: Mapping[str, Any]) -> str:
    op = ins["op"]
    dst = ins.get("dst")
    args = ins.get("args", [])
    if op == "nop":
        return "nop"
    if op == "ret":
        return f"ret {', '.join(str(a) for a in args)}" if args else "ret"
    if op == "jmp":
        targets = ins.get("targets", [])
        return f"jmp {targets[0]}" if targets else "jmp"
    if op == "br":
        targets = ins.get("targets", [])
        if len(targets) == 2:
            return f"br {args[0]} ? {targets[0]} : {targets[1]}"
        return f"br {args[0]}"
    if op == "const":
        return f"{dst} = {args[0]}"
    if op == "copy":
        return f"{dst} = {args[0]}"
    if op == "neg":
        return f"{dst} = -{args[0]}"
    if op == "not":
        return f"{dst} = ~{args[0]}"
    if op == "phi":
        sources = ins.get("sources", {})
        body = ", ".join(f"{b}: {v}" for b, v in sorted(sources.items()))
        return f"{dst} = phi({body})"
    rev_sym = {
        "add": "+", "sub": "-", "mul": "*", "div": "/", "mod": "%",
        "and": "&", "or": "|", "xor": "^", "shl": "<<", "shr": ">>",
        "eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
    }
    if op in rev_sym and len(args) == 2:
        return f"{dst} = {args[0]} {rev_sym[op]} {args[1]}"
    return f"{dst} = {op}({', '.join(str(a) for a in args)})"


# ===========================================================================
# MODE 1: `ssa_cfg_dominance`
# ===========================================================================
def _parse_cfg_blocks(params: Mapping[str, Any]) -> tuple[list[str], str, dict[str, list[str]], dict[str, list[dict[str, Any]]]]:
    """Parse CFG blocks from dict or list representation with strict validation."""
    raw_blocks = params.get("blocks")
    if raw_blocks is None:
        raise ValueError("Missing required parameter 'blocks'")

    block_order: list[str] = []
    succs: dict[str, list[str]] = {}
    instrs: dict[str, list[dict[str, Any]]] = {}
    total_instrs = 0

    if isinstance(raw_blocks, dict):
        if not raw_blocks:
            raise ValueError("'blocks' cannot be empty")
        if len(raw_blocks) > MAX_CFG_BLOCKS:
            raise ValueError(f"Block count {len(raw_blocks)} exceeds cap ({MAX_CFG_BLOCKS})")
        items = list(raw_blocks.items())
    elif isinstance(raw_blocks, list):
        if not raw_blocks:
            raise ValueError("'blocks' cannot be empty")
        if len(raw_blocks) > MAX_CFG_BLOCKS:
            raise ValueError(f"Block count {len(raw_blocks)} exceeds cap ({MAX_CFG_BLOCKS})")
        items = []
        seen_ids: set[str] = set()
        for idx, b_obj in enumerate(raw_blocks):
            if not isinstance(b_obj, dict):
                raise ValueError(f"blocks[{idx}] must be a dict")
            bid = _as_strict_str(b_obj.get("id", b_obj.get("name", "")), f"blocks[{idx}].id", max_len=128).strip()
            if bid in seen_ids:
                raise ValueError(f"Duplicate block id '{bid}'")
            seen_ids.add(bid)
            items.append((bid, b_obj))
    else:
        raise ValueError("'blocks' must be a dict or list of block dicts")

    for bid_raw, b_spec in items:
        bid = _as_strict_str(bid_raw, "block_id", max_len=128).strip()
        if not isinstance(b_spec, dict):
            raise ValueError(f"Block '{bid}' specification must be a dict")
        block_order.append(bid)

        raw_ins_list = b_spec.get("instructions", b_spec.get("instrs", []))
        if not isinstance(raw_ins_list, list):
            raise ValueError(f"Block '{bid}' instructions must be a list")
        parsed_ins: list[dict[str, Any]] = []
        for ii, r_ins in enumerate(raw_ins_list):
            total_instrs += 1
            if total_instrs > MAX_CFG_INSTRS_TOTAL:
                raise ValueError(f"Total CFG instruction count exceeds cap ({MAX_CFG_INSTRS_TOTAL})")
            parsed_ins.append(_parse_instruction(r_ins, ii))
        instrs[bid] = parsed_ins

        raw_succs = b_spec.get("succs", b_spec.get("successors"))
        if raw_succs is not None:
            if not isinstance(raw_succs, list):
                raise ValueError(f"Block '{bid}' succs must be a list of block ids")
            s_list: list[str] = []
            for s_id in raw_succs:
                sid = _as_strict_str(s_id, f"blocks[{bid}].succs", max_len=128).strip()
                if sid not in s_list:
                    s_list.append(sid)
            succs[bid] = s_list
        else:
            # Infer successors from terminating br/jmp instructions if present
            inferred: list[str] = []
            for ins in parsed_ins:
                for t in ins.get("targets", []):
                    if t not in inferred:
                        inferred.append(t)
            succs[bid] = inferred

    block_set = set(block_order)
    for bid, s_list in succs.items():
        for sid in s_list:
            if sid not in block_set:
                raise ValueError(f"Block '{bid}' references unknown successor block '{sid}'")

    entry_raw = params.get("entry")
    if entry_raw is not None:
        entry = _as_strict_str(entry_raw, "entry", max_len=128).strip()
        if entry not in block_set:
            raise ValueError(f"Entry block '{entry}' not found in 'blocks'")
    else:
        if "entry" in block_set:
            entry = "entry"
        elif "B0" in block_set:
            entry = "B0"
        else:
            entry = block_order[0]

    return block_order, entry, succs, instrs


def _compute_rpo(entry: str, succs: Mapping[str, list[str]]) -> list[str]:
    """Iterative DFS producing exact Reverse Postorder (RPO) from entry."""
    visited: set[str] = {entry}
    postorder: list[str] = []
    # Explicit stack of (node, iterator_index)
    stack: list[tuple[str, int]] = [(entry, 0)]
    while stack:
        node, child_i = stack[-1]
        children = succs[node]
        if child_i < len(children):
            stack[-1] = (node, child_i + 1)
            nxt = children[child_i]
            if nxt not in visited:
                visited.add(nxt)
                stack.append((nxt, 0))
        else:
            stack.pop()
            postorder.append(node)
    postorder.reverse()
    return postorder


def _compute_chk_dominators(
    entry: str,
    rpo: list[str],
    reach_preds: Mapping[str, list[str]],
) -> dict[str, str | None]:
    """Exact Cooper-Harvey-Kennedy (2001) iterative immediate dominators."""
    rpo_idx = {b: i for i, b in enumerate(rpo)}
    idom_internal: dict[str, str] = {entry: entry}

    def intersect(b1: str, b2: str) -> str:
        f1, f2 = b1, b2
        while f1 != f2:
            while rpo_idx[f1] > rpo_idx[f2]:
                f1 = idom_internal[f1]
            while rpo_idx[f2] > rpo_idx[f1]:
                f2 = idom_internal[f2]
        return f1

    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            processed = [p for p in reach_preds[b] if p in idom_internal]
            if not processed:
                continue
            new_idom = processed[0]
            for p in processed[1:]:
                new_idom = intersect(p, new_idom)
            if idom_internal.get(b) != new_idom:
                idom_internal[b] = new_idom
                changed = True

    out: dict[str, str | None] = {}
    for b in rpo:
        out[b] = None if b == entry else idom_internal[b]
    return out


def _compute_dominance_frontiers(
    entry: str,
    rpo: list[str],
    reach_preds: Mapping[str, list[str]],
    idom: Mapping[str, str | None],
) -> dict[str, list[str]]:
    """Exact Cytron/CHK dominance frontiers, including entry-node backedge handling."""
    df_sets: dict[str, set[str]] = {b: set() for b in rpo}
    for b in rpo:
        preds_b = reach_preds[b]
        if b == entry:
            # No node strictly dominates entry; any dominator of any reachable pred of entry has entry in DF
            for p in preds_b:
                runner: str | None = p
                while runner is not None:
                    df_sets[runner].add(b)
                    runner = idom[runner]
        elif len(preds_b) >= 2:
            stop = idom[b]
            for p in preds_b:
                runner = p
                while runner is not None and runner != stop:
                    df_sets[runner].add(b)
                    runner = idom[runner]
    return {b: sorted(df_sets[b]) for b in rpo}


def _compute_block_liveness(
    block_order: list[str],
    succs: Mapping[str, list[str]],
    instrs: Mapping[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], int]:
    """Exact backward fixed-point liveness equations over CFG basic blocks."""
    use_sets: dict[str, set[str]] = {}
    def_sets: dict[str, set[str]] = {}
    phi_edge_uses: dict[tuple[str, str], set[str]] = defaultdict(set)

    for b in block_order:
        u_set: set[str] = set()
        d_set: set[str] = set()
        for ins in instrs[b]:
            if ins["op"] == "phi" and isinstance(ins.get("sources"), dict):
                for pred_blk, aval in ins["sources"].items():
                    if isinstance(aval, str):
                        phi_edge_uses[(pred_blk, b)].add(aval)
                for d in _instr_defs(ins):
                    d_set.add(d)
            else:
                for u in _instr_uses(ins):
                    if u not in d_set:
                        u_set.add(u)
                for d in _instr_defs(ins):
                    d_set.add(d)
        use_sets[b] = u_set
        def_sets[b] = d_set

    live_in: dict[str, set[str]] = {b: set() for b in block_order}
    live_out: dict[str, set[str]] = {b: set() for b in block_order}
    iterations = 0
    changed = True
    while changed:
        changed = False
        iterations += 1
        for b in reversed(block_order):
            new_out: set[str] = set()
            for s in succs[b]:
                new_out |= live_in[s]
                if (b, s) in phi_edge_uses:
                    new_out |= phi_edge_uses[(b, s)]
            new_in = use_sets[b] | (new_out - def_sets[b])
            if new_out != live_out[b] or new_in != live_in[b]:
                live_out[b] = new_out
                live_in[b] = new_in
                changed = True
        if iterations > len(block_order) * 64 + 16:
            break

    return (
        {b: sorted(use_sets[b]) for b in block_order},
        {b: sorted(def_sets[b]) for b in block_order},
        {b: sorted(live_in[b]) for b in block_order},
        {b: sorted(live_out[b]) for b in block_order},
        iterations,
    )


def _ssa_rename(
    entry: str,
    rpo: list[str],
    succs: Mapping[str, list[str]],
    dom_tree: Mapping[str, list[str]],
    instrs: Mapping[str, list[dict[str, Any]]],
    phi_blocks_by_var: Mapping[str, set[str]],
    function_params: list[str],
) -> dict[str, list[str]]:
    """Exact Cytron et al. stack-based dominator-tree SSA renaming (iterative DFS)."""
    counters: dict[str, int] = defaultdict(int)
    stacks: dict[str, list[str]] = defaultdict(list)

    for p in function_params:
        counters[p] += 1
        stacks[p].append(f"{p}_0")

    def new_name(v: str) -> str:
        counters[v] += 1
        name = f"{v}_{counters[v]}"
        stacks[v].append(name)
        return name

    def current_name(v: str) -> str:
        return stacks[v][-1] if stacks[v] else f"{v}_undef"

    # Allocate phi nodes per block: phi_map[block][orig_var] = {"dst": ..., "sources": {}}
    phi_nodes: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in rpo}
    for v, blks in phi_blocks_by_var.items():
        for b in blks:
            phi_nodes[b][v] = {"dst": v, "sources": {}}

    renamed_instrs: dict[str, list[dict[str, Any]]] = {b: [] for b in rpo}

    # Iterative dominator-tree DFS: push ("enter", b) / ("exit", b, pushed_vars)
    work: list[tuple[str, str, list[str]]] = [("enter", entry, [])]
    while work:
        phase, b, pushed = work.pop()
        if phase == "exit":
            for v in reversed(pushed):
                stacks[v].pop()
            continue

        local_pushed: list[str] = []
        # 1. Assign fresh SSA names to inserted phi destinations
        for v in sorted(phi_nodes[b].keys()):
            phi_nodes[b][v]["dst"] = new_name(v)
            local_pushed.append(v)

        # 2. Rename instructions in block b
        out_list: list[dict[str, Any]] = []
        for ins in instrs[b]:
            if ins["op"] == "phi":
                continue
            new_args = [current_name(a) if isinstance(a, str) else a for a in ins.get("args", [])]
            new_dst = ins.get("dst")
            if isinstance(new_dst, str):
                orig_d = new_dst
                new_dst = new_name(orig_d)
                local_pushed.append(orig_d)
            ins_copy = dict(ins)
            ins_copy["args"] = new_args
            ins_copy["dst"] = new_dst
            if "defs" in ins_copy:
                ins_copy["defs"] = [new_dst] if new_dst is not None else []
            out_list.append(ins_copy)
        renamed_instrs[b] = out_list

        # 3. Populate phi operand entries in CFG successors
        for s in succs[b]:
            if s in phi_nodes:
                for v in sorted(phi_nodes[s].keys()):
                    phi_nodes[s][v]["sources"][b] = current_name(v)

        # 4. Schedule exit cleanup and children (reverse order so sorted first child runs first)
        work.append(("exit", b, local_pushed))
        for child in reversed(dom_tree.get(b, [])):
            work.append(("enter", child, []))

    formatted: dict[str, list[str]] = {}
    for b in rpo:
        lines: list[str] = []
        for v in sorted(phi_nodes[b].keys()):
            pn = phi_nodes[b][v]
            lines.append(_format_ir_instr({"op": "phi", "dst": pn["dst"], "sources": pn["sources"]}))
        for ins in renamed_instrs[b]:
            lines.append(_format_ir_instr(ins))
        formatted[b] = lines
    return formatted


def solve_ssa_cfg_dominance(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 1: Exact Cooper-Harvey-Kennedy dominators, DF, minimal SSA phis, liveness & bug detection."""
    block_order, entry, succs, instrs = _parse_cfg_blocks(params)

    fn_params_raw = params.get("function_params", params.get("inputs", []))
    if not isinstance(fn_params_raw, list):
        raise ValueError("'function_params' must be a list of variable names")
    function_params: list[str] = []
    for p in fn_params_raw:
        ps = _as_strict_str(p, "function_params[]", max_len=128).strip()
        if not _is_var_name(ps):
            raise ValueError(f"Invalid function parameter name '{ps}'")
        if ps not in function_params:
            function_params.append(ps)

    rpo = _compute_rpo(entry, succs)
    reach_set = set(rpo)
    unreachable_blocks = [b for b in block_order if b not in reach_set]

    all_preds: dict[str, list[str]] = {b: [] for b in block_order}
    reach_preds: dict[str, list[str]] = {b: [] for b in rpo}
    for u in block_order:
        for v in succs[u]:
            if u not in all_preds[v]:
                all_preds[v].append(u)
            if u in reach_set and v in reach_set and u not in reach_preds[v]:
                reach_preds[v].append(u)

    # 1. Exact CHK immediate dominators & dominator tree
    idom = _compute_chk_dominators(entry, rpo, reach_preds)
    dom_tree: dict[str, list[str]] = {b: [] for b in rpo}
    for b in rpo:
        parent = idom[b]
        if parent is not None:
            dom_tree[parent].append(b)
    for b in rpo:
        dom_tree[b].sort()

    # Full dominator sets (walking idom chain up to entry)
    dominators: dict[str, list[str]] = {}
    dom_sets: dict[str, set[str]] = {}
    for b in rpo:
        chain: list[str] = []
        cur: str | None = b
        while cur is not None:
            chain.append(cur)
            cur = idom[cur]
        dom_sets[b] = set(chain)
        dominators[b] = list(reversed(chain))

    # Natural loop / backedge detection (u -> h where h dominates u)
    natural_loops: list[dict[str, Any]] = []
    for u in rpo:
        for h in succs[u]:
            if h in dom_sets[u]:
                # Compute natural loop body via reverse BFS from u stopping at h
                body: set[str] = {h, u}
                if u != h:
                    q: deque[str] = deque([u])
                    while q:
                        curr = q.popleft()
                        for pred in reach_preds[curr]:
                            if pred not in body:
                                body.add(pred)
                                q.append(pred)
                natural_loops.append({
                    "header": h,
                    "latch": u,
                    "backedge": [u, h],
                    "body_blocks": sorted(body),
                })

    # 2. Exact Dominance Frontiers
    df = _compute_dominance_frontiers(entry, rpo, reach_preds, idom)

    # 3. Exact Liveness fixed point over all blocks
    block_uses, block_defs, live_in, live_out, liveness_iters = _compute_block_liveness(block_order, succs, instrs)

    # Collect variables defined across reachable blocks
    def_sites: dict[str, set[str]] = defaultdict(set)
    all_vars: set[str] = set(function_params)
    for p in function_params:
        def_sites[p].add(entry)
    for b in rpo:
        for d in block_defs[b]:
            def_sites[d].add(b)
            all_vars.add(d)
        for u in block_uses[b]:
            all_vars.add(u)
    if len(all_vars) > MAX_CFG_VARS:
        raise ValueError(f"Variable count {len(all_vars)} exceeds cap ({MAX_CFG_VARS})")

    ssa_vars_filter = params.get("ssa_variables")
    if ssa_vars_filter is not None:
        if not isinstance(ssa_vars_filter, list):
            raise ValueError("'ssa_variables' must be a list of strings")
        target_vars = [_as_strict_str(v, "ssa_variables[]", max_len=128).strip() for v in ssa_vars_filter]
    else:
        target_vars = sorted(def_sites.keys())

    # 4. Exact Minimal SSA Phi-Node Insertion (Iterated Dominance Frontier DF+)
    phi_by_var: dict[str, list[str]] = {}
    pruned_phi_by_var: dict[str, list[str]] = {}
    phi_by_block: dict[str, list[str]] = {b: [] for b in rpo}
    phi_sets_for_rename: dict[str, set[str]] = {}

    for v in target_vars:
        defs_v = def_sites.get(v, set())
        has_phi: set[str] = set()
        ever_queued: set[str] = set(defs_v)
        worklist: list[str] = sorted(defs_v)
        while worklist:
            x = worklist.pop()
            for y in df.get(x, []):
                if y not in has_phi:
                    has_phi.add(y)
                    if y not in ever_queued:
                        ever_queued.add(y)
                        worklist.append(y)
        phi_by_var[v] = sorted(has_phi)
        pruned = sorted(b for b in has_phi if v in live_in[b])
        pruned_phi_by_var[v] = pruned
        phi_sets_for_rename[v] = has_phi
        for b in has_phi:
            phi_by_block[b].append(v)

    for b in rpo:
        phi_by_block[b].sort()

    ssa_renamed = _ssa_rename(entry, rpo, succs, dom_tree, instrs, phi_sets_for_rename, function_params)

    # 5. Forward Must-Defined & May-Defined Dataflow -> Exact Use-Before-Def Detection
    must_in: dict[str, set[str]] = {b: set(all_vars) for b in rpo}
    must_out: dict[str, set[str]] = {b: set(all_vars) for b in rpo}
    must_in[entry] = set(function_params)
    must_out[entry] = must_in[entry] | set(block_defs[entry])

    changed = True
    while changed:
        changed = False
        for b in rpo:
            if b == entry:
                new_in = set(function_params)
            else:
                preds_b = reach_preds[b]
                if preds_b:
                    new_in = set.intersection(*(must_out[p] for p in preds_b))
                else:
                    new_in = set()
            new_out = new_in | set(block_defs[b])
            if new_in != must_in[b] or new_out != must_out[b]:
                must_in[b] = new_in
                must_out[b] = new_out
                changed = True

    may_in: dict[str, set[str]] = {b: set() for b in rpo}
    may_out: dict[str, set[str]] = {b: set() for b in rpo}
    may_in[entry] = set(function_params)
    may_out[entry] = may_in[entry] | set(block_defs[entry])
    changed = True
    while changed:
        changed = False
        for b in rpo:
            if b == entry:
                new_in = set(function_params)
                for p in reach_preds[b]:
                    new_in |= may_out[p]
            else:
                new_in = set()
                for p in reach_preds[b]:
                    new_in |= may_out[p]
            new_out = new_in | set(block_defs[b])
            if new_in != may_in[b] or new_out != may_out[b]:
                may_in[b] = new_in
                may_out[b] = new_out
                changed = True

    use_before_def_bugs: list[dict[str, Any]] = []
    for b in rpo:
        cur_must = set(must_in[b])
        cur_may = set(may_in[b])
        for ii, ins in enumerate(instrs[b]):
            if ins["op"] == "phi" and isinstance(ins.get("sources"), dict):
                for pred_blk, aval in ins["sources"].items():
                    if isinstance(aval, str) and pred_blk in reach_set:
                        if aval not in may_out[pred_blk]:
                            use_before_def_bugs.append({
                                "block": b,
                                "instr_index": ii,
                                "variable": aval,
                                "severity": "definite",
                                "via_predecessor": pred_blk,
                                "instruction": _format_ir_instr(ins),
                            })
                        elif aval not in must_out[pred_blk]:
                            use_before_def_bugs.append({
                                "block": b,
                                "instr_index": ii,
                                "variable": aval,
                                "severity": "may_uninitialized",
                                "via_predecessor": pred_blk,
                                "instruction": _format_ir_instr(ins),
                            })
            else:
                for u in _instr_uses(ins):
                    if u not in cur_may:
                        use_before_def_bugs.append({
                            "block": b,
                            "instr_index": ii,
                            "variable": u,
                            "severity": "definite",
                            "instruction": _format_ir_instr(ins),
                        })
                    elif u not in cur_must:
                        use_before_def_bugs.append({
                            "block": b,
                            "instr_index": ii,
                            "variable": u,
                            "severity": "may_uninitialized",
                            "instruction": _format_ir_instr(ins),
                        })
            for d in _instr_defs(ins):
                cur_must.add(d)
                cur_may.add(d)

    return _attach_receipt({
        "ok": True,
        "mode": "ssa_cfg_dominance",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "entry": entry,
        "rpo_order": rpo,
        "reachable_blocks": rpo,
        "unreachable_blocks": unreachable_blocks,
        "has_unreachable_blocks": len(unreachable_blocks) > 0,
        "predecessors": all_preds,
        "idom": idom,
        "dom_tree": dom_tree,
        "dominators": dominators,
        "dominance_frontiers": df,
        "natural_loops": natural_loops,
        "phi_insertion_points": phi_by_var,
        "pruned_phi_insertion_points": pruned_phi_by_var,
        "phi_nodes_by_block": phi_by_block,
        "ssa_renamed_blocks": ssa_renamed,
        "block_uses": block_uses,
        "block_defs": block_defs,
        "live_in": live_in,
        "live_out": live_out,
        "liveness_iterations": liveness_iters,
        "use_before_def_bugs": use_before_def_bugs,
        "has_use_before_def": len(use_before_def_bugs) > 0,
    })


# ===========================================================================
# MODE 2: `ir_optimize_and_verify`
# ===========================================================================
_COMMUTATIVE_OPS: frozenset[str] = frozenset({"add", "mul", "and", "or", "xor", "eq", "ne"})


def _eval_int_op(op: str, vals: list[int]) -> tuple[bool, int | None, str | None]:
    """Pure deterministic integer semantics matching LLVM sdiv/srem with strict overflow guards."""
    for v in vals:
        if v.bit_length() > MAX_INT_BIT_LENGTH:
            return False, None, "integer_overflow"
    if op == "const" or op == "copy":
        return True, vals[0], None
    if op == "neg":
        res = -vals[0]
    elif op == "not":
        res = ~vals[0]
    elif op == "add":
        res = vals[0] + vals[1]
    elif op == "sub":
        res = vals[0] - vals[1]
    elif op == "mul":
        res = vals[0] * vals[1]
    elif op == "div":
        if vals[1] == 0:
            return False, None, "division_by_zero"
        a, b = vals[0], vals[1]
        q = abs(a) // abs(b)
        res = -q if (a < 0) ^ (b < 0) else q
    elif op == "mod":
        if vals[1] == 0:
            return False, None, "division_by_zero"
        a, b = vals[0], vals[1]
        q = abs(a) // abs(b)
        q_signed = -q if (a < 0) ^ (b < 0) else q
        res = a - q_signed * b
    elif op == "and":
        res = vals[0] & vals[1]
    elif op == "or":
        res = vals[0] | vals[1]
    elif op == "xor":
        res = vals[0] ^ vals[1]
    elif op == "shl":
        if vals[1] < 0 or vals[1] >= 64:
            return False, None, "invalid_shift_amount"
        res = vals[0] << vals[1]
    elif op == "shr":
        if vals[1] < 0 or vals[1] >= 64:
            return False, None, "invalid_shift_amount"
        res = vals[0] >> vals[1]
    elif op == "eq":
        res = 1 if vals[0] == vals[1] else 0
    elif op == "ne":
        res = 1 if vals[0] != vals[1] else 0
    elif op == "lt":
        res = 1 if vals[0] < vals[1] else 0
    elif op == "le":
        res = 1 if vals[0] <= vals[1] else 0
    elif op == "gt":
        res = 1 if vals[0] > vals[1] else 0
    elif op == "ge":
        res = 1 if vals[0] >= vals[1] else 0
    elif op == "select":
        res = vals[1] if vals[0] != 0 else vals[2]
    else:
        return False, None, f"unsupported_op_{op}"

    if res.bit_length() > MAX_INT_BIT_LENGTH:
        return False, None, "integer_overflow"
    return True, res, None


def _to_ssa_linear(instrs: list[dict[str, Any]], inputs: list[str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Convert linear 3AC to SSA cleanly, preserving original names when already single-assignment."""
    def_counts: dict[str, int] = defaultdict(int)
    for ins in instrs:
        d = ins.get("dst")
        if isinstance(d, str):
            def_counts[d] += 1
    already_ssa = all(c <= 1 for c in def_counts.values()) and not any(d in inputs for d in def_counts)
    if already_ssa:
        final_map = {d: d for d in def_counts}
        for inp in inputs:
            final_map.setdefault(inp, inp)
        return [dict(ins, args=list(ins.get("args", []))) for ins in instrs], final_map

    version: dict[str, int] = defaultdict(int)
    cur_name: dict[str, str] = {inp: inp for inp in inputs}
    out: list[dict[str, Any]] = []
    for ins in instrs:
        new_args = [cur_name.get(a, a) if isinstance(a, str) else a for a in ins.get("args", [])]
        d = ins.get("dst")
        new_dst = None
        if isinstance(d, str):
            version[d] += 1
            new_dst = d if (def_counts[d] == 1 and d not in inputs) else f"{d}__ssa{version[d]}"
            cur_name[d] = new_dst
        out.append({"op": ins["op"], "dst": new_dst, "args": new_args})
    return out, cur_name


def _infer_ir_inputs_outputs(
    instrs: list[dict[str, Any]],
    explicit_inputs: list[str] | None,
    explicit_outputs: list[str] | None,
) -> tuple[list[str], list[str]]:
    defined: set[str] = set()
    inferred_inputs: list[str] = []
    ret_vars: list[str] = []
    last_dst: str | None = None

    for ins in instrs:
        if ins["op"] == "ret":
            for a in ins.get("args", []):
                if isinstance(a, str):
                    if a not in defined and a not in inferred_inputs:
                        inferred_inputs.append(a)
                    if a not in ret_vars:
                        ret_vars.append(a)
            continue
        for a in ins.get("args", []):
            if isinstance(a, str) and a not in defined and a not in inferred_inputs:
                inferred_inputs.append(a)
        d = ins.get("dst")
        if isinstance(d, str):
            defined.add(d)
            last_dst = d

    inputs = explicit_inputs if explicit_inputs is not None else inferred_inputs
    if explicit_outputs is not None:
        outputs = explicit_outputs
    elif ret_vars:
        outputs = ret_vars
    elif last_dst is not None:
        outputs = [last_dst]
    else:
        outputs = []
    return inputs, outputs


def _pass_sccp(instrs: list[dict[str, Any]], inputs: list[str]) -> tuple[list[dict[str, Any]], int]:
    """Sparse Constant Propagation using Wegman-Zadeck 3-level lattice (TOP / CONST / BOTTOM)."""
    # Lattice: None = TOP, ("CONST", int), ("BOTTOM", None)
    lattice: dict[str, tuple[str, int | None]] = {inp: ("BOTTOM", None) for inp in inputs}
    changes = 0
    out: list[dict[str, Any]] = []

    def resolve(atom: int | str) -> tuple[str, int | None]:
        if isinstance(atom, int):
            return ("CONST", atom)
        return lattice.get(atom, ("BOTTOM", None))

    for ins in instrs:
        op = ins["op"]
        dst = ins.get("dst")
        args = list(ins.get("args", []))
        if op in ("nop", "ret"):
            new_args = [
                resolve(a)[1] if (isinstance(a, str) and resolve(a)[0] == "CONST") else a
                for a in args
            ]
            if new_args != args:
                changes += 1
            out.append({"op": op, "dst": dst, "args": new_args})
            continue
        if op == "const":
            cval = int(args[0])
            if isinstance(dst, str):
                lattice[dst] = ("CONST", cval)
            out.append({"op": "const", "dst": dst, "args": [cval]})
            continue

        resolved = [resolve(a) for a in args]
        if all(st == "CONST" for st, _ in resolved):
            ok, val, _err = _eval_int_op(op, [int(v) for _, v in resolved])
            if ok and val is not None:
                if isinstance(dst, str):
                    lattice[dst] = ("CONST", val)
                if op != "const":
                    changes += 1
                out.append({"op": "const", "dst": dst, "args": [val]})
                continue

        # Partial constant substitution into operands
        new_args = [
            resolved[i][1] if (isinstance(args[i], str) and resolved[i][0] == "CONST") else args[i]
            for i in range(len(args))
        ]
        if new_args != args:
            changes += 1
        if isinstance(dst, str):
            lattice[dst] = ("BOTTOM", None)
        out.append({"op": op, "dst": dst, "args": new_args})
    return out, changes


def _pass_algebraic_simplify(instrs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Sound algebraic simplification + associative constant reassociation."""
    def_map: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    changes = 0

    for ins in instrs:
        op = ins["op"]
        dst = ins.get("dst")
        args = list(ins.get("args", []))
        new_ins = {"op": op, "dst": dst, "args": args}

        if op in _COMMUTATIVE_OPS and len(args) == 2 and isinstance(args[0], int) and isinstance(args[1], str):
            args = [args[1], args[0]]
            new_ins = {"op": op, "dst": dst, "args": args}

        if op == "add" and len(args) == 2:
            a, b = args
            if b == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
            elif a == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [b]}
            # Reassociation: (x + c1) + c2 -> x + (c1 + c2)
            elif isinstance(a, str) and isinstance(b, int) and a in def_map:
                d_a = def_map[a]
                if d_a["op"] == "add" and isinstance(d_a["args"][1], int):
                    comb = d_a["args"][1] + b
                    if comb == 0:
                        new_ins = {"op": "copy", "dst": dst, "args": [d_a["args"][0]]}
                    elif comb.bit_length() <= MAX_INT_BIT_LENGTH:
                        new_ins = {"op": "add", "dst": dst, "args": [d_a["args"][0], comb]}
                elif d_a["op"] == "sub" and isinstance(d_a["args"][1], int):
                    comb = b - d_a["args"][1]
                    if comb == 0:
                        new_ins = {"op": "copy", "dst": dst, "args": [d_a["args"][0]]}
                    elif comb.bit_length() <= MAX_INT_BIT_LENGTH:
                        new_ins = {"op": "add", "dst": dst, "args": [d_a["args"][0], comb]}
        elif op == "sub" and len(args) == 2:
            a, b = args
            if b == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
            elif a == 0:
                new_ins = {"op": "neg", "dst": dst, "args": [b]}
            elif a == b:
                new_ins = {"op": "const", "dst": dst, "args": [0]}
        elif op == "mul" and len(args) == 2:
            a, b = args
            if a == 0 or b == 0:
                new_ins = {"op": "const", "dst": dst, "args": [0]}
            elif b == 1:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
            elif a == 1:
                new_ins = {"op": "copy", "dst": dst, "args": [b]}
            elif b == -1:
                new_ins = {"op": "neg", "dst": dst, "args": [a]}
            elif a == -1:
                new_ins = {"op": "neg", "dst": dst, "args": [b]}
            elif isinstance(a, str) and isinstance(b, int) and a in def_map:
                d_a = def_map[a]
                if d_a["op"] == "mul" and isinstance(d_a["args"][1], int):
                    comb = d_a["args"][1] * b
                    if comb.bit_length() <= MAX_INT_BIT_LENGTH:
                        new_ins = {"op": "mul", "dst": dst, "args": [d_a["args"][0], comb]}
        elif op == "div" and len(args) == 2:
            a, b = args
            if b == 1:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
            elif b == -1:
                new_ins = {"op": "neg", "dst": dst, "args": [a]}
        elif op == "mod" and len(args) == 2:
            a, b = args
            if b == 1 or b == -1:
                new_ins = {"op": "const", "dst": dst, "args": [0]}
        elif op == "and" and len(args) == 2:
            a, b = args
            if a == 0 or b == 0:
                new_ins = {"op": "const", "dst": dst, "args": [0]}
            elif a == -1:
                new_ins = {"op": "copy", "dst": dst, "args": [b]}
            elif b == -1 or a == b:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
        elif op == "or" and len(args) == 2:
            a, b = args
            if a == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [b]}
            elif b == 0 or a == b:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
            elif a == -1 or b == -1:
                new_ins = {"op": "const", "dst": dst, "args": [-1]}
        elif op == "xor" and len(args) == 2:
            a, b = args
            if a == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [b]}
            elif b == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
            elif a == b:
                new_ins = {"op": "const", "dst": dst, "args": [0]}
        elif op in ("shl", "shr") and len(args) == 2:
            a, b = args
            if b == 0:
                new_ins = {"op": "copy", "dst": dst, "args": [a]}
        elif op == "neg" and len(args) == 1:
            a = args[0]
            if isinstance(a, str) and a in def_map and def_map[a]["op"] == "neg":
                new_ins = {"op": "copy", "dst": dst, "args": [def_map[a]["args"][0]]}
        elif op == "not" and len(args) == 1:
            a = args[0]
            if isinstance(a, str) and a in def_map and def_map[a]["op"] == "not":
                new_ins = {"op": "copy", "dst": dst, "args": [def_map[a]["args"][0]]}
        elif op in ("eq", "le", "ge") and len(args) == 2 and args[0] == args[1]:
            new_ins = {"op": "const", "dst": dst, "args": [1]}
        elif op in ("ne", "lt", "gt") and len(args) == 2 and args[0] == args[1]:
            new_ins = {"op": "const", "dst": dst, "args": [0]}
        elif op == "select" and len(args) == 3:
            c, t_val, f_val = args
            if isinstance(c, int):
                new_ins = {"op": "copy", "dst": dst, "args": [t_val if c != 0 else f_val]}
            elif t_val == f_val:
                new_ins = {"op": "copy", "dst": dst, "args": [t_val]}

        # Normalize copy of int literal -> const
        if new_ins["op"] == "copy" and len(new_ins["args"]) == 1 and isinstance(new_ins["args"][0], int):
            new_ins = {"op": "const", "dst": dst, "args": [new_ins["args"][0]]}

        if new_ins != ins:
            changes += 1
        if isinstance(dst, str):
            def_map[dst] = new_ins
        out.append(new_ins)

    return out, changes


def _pass_copy_prop(instrs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Transitive copy propagation (SSA safe)."""
    repl: dict[str, int | str] = {}
    out: list[dict[str, Any]] = []
    changes = 0

    def chase(a: int | str) -> int | str:
        seen: set[str] = set()
        cur: int | str = a
        while isinstance(cur, str) and cur in repl and cur not in seen:
            seen.add(cur)
            cur = repl[cur]
        return cur

    for ins in instrs:
        op = ins["op"]
        dst = ins.get("dst")
        args = list(ins.get("args", []))
        new_args = [chase(a) for a in args]
        if new_args != args:
            changes += 1
        if op == "copy" and isinstance(dst, str) and len(new_args) == 1:
            repl[dst] = new_args[0]
        elif op == "const" and isinstance(dst, str) and len(new_args) == 1:
            repl[dst] = new_args[0]
        out.append({"op": op, "dst": dst, "args": new_args})

    return out, changes


def _pass_gvn_cse(instrs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Global Value Numbering / Common Subexpression Elimination with commutativity."""
    vn: dict[int | str, int] = {}
    expr_to_vn: dict[tuple[Any, ...], tuple[int, str]] = {}
    next_vn = 1
    changes = 0
    out: list[dict[str, Any]] = []

    def get_vn(atom: int | str) -> int:
        nonlocal next_vn
        if atom not in vn:
            vn[atom] = next_vn
            next_vn += 1
        return vn[atom]

    for ins in instrs:
        op = ins["op"]
        dst = ins.get("dst")
        args = list(ins.get("args", []))
        if op in ("nop", "ret"):
            out.append({"op": op, "dst": dst, "args": args})
            continue
        if op == "const" and isinstance(dst, str):
            vn[dst] = get_vn(args[0])
            out.append({"op": op, "dst": dst, "args": args})
            continue
        if op == "copy" and isinstance(dst, str):
            vn[dst] = get_vn(args[0])
            out.append({"op": op, "dst": dst, "args": args})
            continue
        # Only CSE pure deterministic expressions (not div/mod if we want trap safety? Actually
        # if earlier identical div/mod already executed unconditionally in same straight-line block,
        # reusing its result is 100% trap-preserving!)
        arg_vns = [get_vn(a) for a in args]
        if op in _COMMUTATIVE_OPS and len(arg_vns) == 2:
            key: tuple[Any, ...] = (op, min(arg_vns[0], arg_vns[1]), max(arg_vns[0], arg_vns[1]))
        else:
            key = (op, *arg_vns)

        if key in expr_to_vn and isinstance(dst, str):
            existing_vn, leader_var = expr_to_vn[key]
            vn[dst] = existing_vn
            changes += 1
            out.append({"op": "copy", "dst": dst, "args": [leader_var]})
        else:
            if isinstance(dst, str):
                my_vn = next_vn
                next_vn += 1
                vn[dst] = my_vn
                expr_to_vn[key] = (my_vn, dst)
            out.append({"op": op, "dst": dst, "args": args})

    return out, changes


def _pass_dce(
    instrs: list[dict[str, Any]],
    live_outputs: list[str],
    *,
    has_explicit_outputs: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Dead Code Elimination (backward mark-and-sweep from return/output roots)."""
    def_idx: dict[str, int] = {}
    has_ret = False
    for idx, ins in enumerate(instrs):
        d = ins.get("dst")
        if isinstance(d, str):
            def_idx[d] = idx
        if ins["op"] == "ret":
            has_ret = True

    marked: set[int] = set()
    work: deque[int] = deque()

    # Roots: ret instructions + potentially trapping div/mod + live_outputs (when no ret or explicit)
    for idx, ins in enumerate(instrs):
        if ins["op"] == "ret":
            marked.add(idx)
            work.append(idx)
        elif ins["op"] in ("div", "mod") and not (isinstance(ins["args"][1], int) and ins["args"][1] != 0):
            # Preserve trapping side effects when divisor is not provably nonzero!
            marked.add(idx)
            work.append(idx)
    if not has_ret or has_explicit_outputs:
        for ov in live_outputs:
            if ov in def_idx and def_idx[ov] not in marked:
                marked.add(def_idx[ov])
                work.append(def_idx[ov])

    while work:
        ci = work.popleft()
        for a in instrs[ci].get("args", []):
            if isinstance(a, str) and a in def_idx:
                di = def_idx[a]
                if di not in marked:
                    marked.add(di)
                    work.append(di)

    out = [ins for idx, ins in enumerate(instrs) if idx in marked and ins["op"] != "nop"]
    removed = len(instrs) - len(out)
    return out, removed


# --- Exact Multivariate Rational Polynomial Engine for Symbolic Equivalence ---
Monomial = tuple[tuple[str, int], ...]
Poly = dict[Monomial, Fraction]


def _poly_clean(p: Poly) -> Poly:
    res = {m: c for m, c in p.items() if c != 0}
    if len(res) > MAX_SYM_TERMS:
        raise OverflowError("Polynomial term cap exceeded")
    for m in res:
        if sum(e for _, e in m) > MAX_SYM_DEGREE:
            raise OverflowError("Polynomial degree cap exceeded")
    return res


def _poly_const(c: int | Fraction) -> Poly:
    fc = Fraction(c)
    return {(): fc} if fc != 0 else {}


def _poly_var(name: str) -> Poly:
    return {((name, 1),): Fraction(1)}


def _poly_add(a: Poly, b: Poly) -> Poly:
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, Fraction(0)) + c
    return _poly_clean(out)


def _poly_neg(a: Poly) -> Poly:
    return {m: -c for m, c in a.items()}


def _poly_sub(a: Poly, b: Poly) -> Poly:
    return _poly_add(a, _poly_neg(b))


def _mul_monomials(m1: Monomial, m2: Monomial) -> Monomial:
    acc: dict[str, int] = dict(m1)
    for v, e in m2:
        acc[v] = acc.get(v, 0) + e
    return tuple(sorted((v, e) for v, e in acc.items() if e != 0))


def _poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return {}
    out: Poly = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = _mul_monomials(m1, m2)
            out[m] = out.get(m, Fraction(0)) + c1 * c2
            if len(out) > MAX_SYM_TERMS * 2:
                raise OverflowError("Polynomial term cap exceeded")
    return _poly_clean(out)


def _poly_to_str(p: Poly) -> str:
    if not p:
        return "0"
    parts: list[str] = []
    for m in sorted(p.keys(), key=lambda mon: (-sum(e for _, e in mon), mon)):
        c = p[m]
        sign = "-" if c < 0 else "+"
        ac = abs(c)
        c_str = str(ac.numerator) if ac.denominator == 1 else f"({ac.numerator}/{ac.denominator})"
        if not m:
            term = c_str
        else:
            var_part = "*".join(v if e == 1 else f"{v}^{e}" for v, e in m)
            term = var_part if ac == 1 else f"{c_str}*{var_part}"
        if not parts:
            parts.append(f"-{term}" if sign == "-" else term)
        else:
            parts.append(f" {sign} {term}")
    return "".join(parts)


def _symbolic_eval_ir(
    instrs: list[dict[str, Any]],
    inputs: list[str],
    outputs: list[str],
) -> tuple[bool, dict[str, Poly]]:
    """Symbolically execute IR into exact multivariate Polynomials over Q when polynomial-pure."""
    env: dict[str, Poly] = {v: _poly_var(v) for v in inputs}
    ret_polys: list[Poly] = []

    def get_p(atom: int | str) -> Poly:
        if isinstance(atom, int):
            return _poly_const(atom)
        if atom not in env:
            env[atom] = _poly_var(atom)
        return env[atom]

    try:
        for ins in instrs:
            op = ins["op"]
            dst = ins.get("dst")
            args = ins.get("args", [])
            if op == "nop":
                continue
            if op == "ret":
                ret_polys = [get_p(a) for a in args]
                continue
            if op == "const" and isinstance(dst, str):
                env[dst] = _poly_const(int(args[0]))
            elif op == "copy" and isinstance(dst, str):
                env[dst] = get_p(args[0])
            elif op == "neg" and isinstance(dst, str):
                env[dst] = _poly_neg(get_p(args[0]))
            elif op == "add" and isinstance(dst, str):
                env[dst] = _poly_add(get_p(args[0]), get_p(args[1]))
            elif op == "sub" and isinstance(dst, str):
                env[dst] = _poly_sub(get_p(args[0]), get_p(args[1]))
            elif op == "mul" and isinstance(dst, str):
                env[dst] = _poly_mul(get_p(args[0]), get_p(args[1]))
            else:
                return False, {}
    except OverflowError:
        return False, {}

    out_map: dict[str, Poly] = {}
    if ret_polys:
        for i, p in enumerate(ret_polys):
            out_map[f"ret_{i}"] = p
    else:
        for ov in outputs:
            out_map[ov] = get_p(ov)
    return True, out_map


def _execute_ir_concrete(
    instrs: list[dict[str, Any]],
    input_env: Mapping[str, int],
    outputs: list[str],
) -> tuple[bool, dict[str, int], str | None]:
    """Deterministic concrete interpreter for straight-line IR."""
    env: dict[str, int] = dict(input_env)
    ret_vals: list[int] | None = None

    def get_v(atom: int | str) -> int:
        if isinstance(atom, int):
            return atom
        if atom not in env:
            raise KeyError(f"Undefined variable '{atom}'")
        return env[atom]

    for ins in instrs:
        op = ins["op"]
        dst = ins.get("dst")
        args = ins.get("args", [])
        if op == "nop":
            continue
        if op == "ret":
            ret_vals = [get_v(a) for a in args]
            break
        vals = [get_v(a) for a in args]
        ok, res, err = _eval_int_op(op, vals)
        if not ok or res is None:
            return False, {}, err
        if isinstance(dst, str):
            env[dst] = res

    if ret_vals is not None:
        return True, {f"ret_{i}": v for i, v in enumerate(ret_vals)}, None
    out_vals = {ov: get_v(ov) for ov in outputs}
    return True, out_vals, None


def _build_deterministic_test_vectors(inputs: list[str], num_vectors: int, seed: int) -> list[dict[str, int]]:
    if not inputs:
        return [{}]
    edge_scalars = [0, 1, -1, 2, -2, 3, 7, -8, 16, 100, -100]
    vectors: list[dict[str, int]] = []
    # Uniform edge vectors (all zeros, all ones, all -1, etc.)
    for s in edge_scalars[: min(len(edge_scalars), num_vectors)]:
        vectors.append({v: s for v in inputs})
    # Axis-isolated edge cases (single variable 0 while others non-zero, catches div-by-zero!)
    for idx, v in enumerate(inputs):
        if len(vectors) >= num_vectors:
            break
        vec = {u: (0 if u == v else (idx + 2)) for u in inputs}
        vectors.append(vec)
        if len(vectors) < num_vectors:
            vec2 = {u: (1 if u == v else -3) for u in inputs}
            vectors.append(vec2)
    # Distinct small primes/integers
    if len(vectors) < num_vectors:
        vectors.append({v: (i + 2) for i, v in enumerate(inputs)})
    if len(vectors) < num_vectors:
        vectors.append({v: -(i + 2) for i, v in enumerate(inputs)})
    # Seeded deterministic PRNG vectors
    rng = random.Random(seed)
    while len(vectors) < num_vectors:
        vectors.append({v: rng.randint(-64, 64) for v in inputs})
    return vectors[:num_vectors]


def solve_ir_optimize_and_verify(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 2: Multi-pass SSA/3AC optimizer + exact symbolic & vector semantic equivalence prover."""
    raw_ir = params.get("instructions", params.get("ir", params.get("original_ir")))
    if not isinstance(raw_ir, list) or not raw_ir:
        raise ValueError("Missing or empty required list 'instructions' (or 'ir')")
    if len(raw_ir) > MAX_IR_INSTRS:
        raise ValueError(f"Instruction count {len(raw_ir)} exceeds cap ({MAX_IR_INSTRS})")
    orig_parsed = [_parse_instruction(r, i) for i, r in enumerate(raw_ir)]

    explicit_inputs: list[str] | None = None
    if "inputs" in params and params["inputs"] is not None:
        if not isinstance(params["inputs"], list):
            raise ValueError("'inputs' must be a list of variable names")
        explicit_inputs = [_as_strict_str(v, "inputs[]", max_len=128).strip() for v in params["inputs"]]

    explicit_outputs: list[str] | None = None
    if "outputs" in params and params["outputs"] is not None:
        if not isinstance(params["outputs"], list):
            raise ValueError("'outputs' must be a list of variable names")
        explicit_outputs = [_as_strict_str(v, "outputs[]", max_len=128).strip() for v in params["outputs"]]

    inputs, outputs = _infer_ir_inputs_outputs(orig_parsed, explicit_inputs, explicit_outputs)

    # Convert original to SSA for sound optimization
    ssa_orig, orig_final_map = _to_ssa_linear(orig_parsed, inputs)
    ssa_outputs = [orig_final_map.get(o, o) for o in outputs]

    # Select passes
    default_passes = ["sccp", "algebraic_simplify", "copy_prop", "gvn_cse", "dce"]
    raw_passes = params.get("passes", default_passes)
    if not isinstance(raw_passes, list):
        raise ValueError("'passes' must be a list of pass names")
    pass_aliases = {
        "sccp": "sccp",
        "constant_propagation": "sccp",
        "const_prop": "sccp",
        "algebraic_simplify": "algebraic_simplify",
        "algebraic": "algebraic_simplify",
        "copy_prop": "copy_prop",
        "copy_propagation": "copy_prop",
        "gvn_cse": "gvn_cse",
        "gvn": "gvn_cse",
        "cse": "gvn_cse",
        "dce": "dce",
        "dead_code_elimination": "dce",
    }
    passes: list[str] = []
    for p in raw_passes:
        pn = pass_aliases.get(_as_strict_str(p, "passes[]", max_len=64).strip().lower())
        if pn is None:
            raise ValueError(f"Unknown optimization pass '{p}'; expected subset of {default_passes}")
        passes.append(pn)

    # Run optimization passes to fixed point
    cur_ir = [dict(ins, args=list(ins.get("args", []))) for ins in ssa_orig]
    pass_log: list[dict[str, Any]] = []
    iterations = 0
    for it in range(1, MAX_IR_OPT_ITERS + 1):
        iterations = it
        iter_changes = 0
        for p in passes:
            before_n = len(cur_ir)
            if p == "sccp":
                cur_ir, ch = _pass_sccp(cur_ir, inputs)
            elif p == "algebraic_simplify":
                cur_ir, ch = _pass_algebraic_simplify(cur_ir)
            elif p == "copy_prop":
                cur_ir, ch = _pass_copy_prop(cur_ir)
            elif p == "gvn_cse":
                cur_ir, ch = _pass_gvn_cse(cur_ir)
            else:
                cur_ir, ch = _pass_dce(cur_ir, ssa_outputs, has_explicit_outputs=(explicit_outputs is not None))
            iter_changes += ch
            if ch > 0:
                pass_log.append({
                    "iteration": it,
                    "pass": p,
                    "changes": ch,
                    "instrs_before": before_n,
                    "instrs_after": len(cur_ir),
                })
        if iter_changes == 0:
            break

    # Determine verification target: user-supplied `candidate_ir` OR our own `cur_ir`
    candidate_supplied = params.get("candidate_ir") is not None
    if candidate_supplied:
        raw_cand = params["candidate_ir"]
        if not isinstance(raw_cand, list) or not raw_cand:
            raise ValueError("'candidate_ir' must be a non-empty list of instructions")
        if len(raw_cand) > MAX_IR_INSTRS:
            raise ValueError(f"candidate_ir length {len(raw_cand)} exceeds cap ({MAX_IR_INSTRS})")
        target_ir = [_parse_instruction(r, i) for i, r in enumerate(raw_cand)]
        _, target_outputs = _infer_ir_inputs_outputs(target_ir, inputs, explicit_outputs)
        target_outputs_for_exec = outputs if explicit_outputs is not None else target_outputs
    else:
        target_ir = cur_ir
        target_outputs_for_exec = ssa_outputs

    # Step A: Exact Algebraic Symbolic Equivalence Check
    sym_orig_ok, sym_orig = _symbolic_eval_ir(orig_parsed, inputs, outputs)
    sym_targ_ok, sym_targ = _symbolic_eval_ir(target_ir, inputs, target_outputs_for_exec)
    symbolic_applicable = sym_orig_ok and sym_targ_ok and (list(sym_orig.keys()) == list(sym_targ.keys()) or len(sym_orig) == len(sym_targ))
    symbolic_proven: bool | None = None
    symbolic_diff: dict[str, str] = {}

    if symbolic_applicable:
        orig_keys = list(sym_orig.keys())
        targ_keys = list(sym_targ.keys())
        all_zero = True
        for ok_k, tk_k in zip(orig_keys, targ_keys):
            diff_p = _poly_sub(sym_orig[ok_k], sym_targ[tk_k])
            if diff_p:
                all_zero = False
                symbolic_diff[ok_k] = _poly_to_str(diff_p)
        symbolic_proven = all_zero

    # Step B: Deterministic Input-Vector Execution Check
    num_vectors = _as_strict_int(params.get("num_vectors", 48), "num_vectors", min_val=1, max_val=MAX_VECTOR_TESTS)
    seed = _as_strict_int(params.get("seed", 42), "seed", min_val=0, max_val=2**31 - 1)
    vectors = _build_deterministic_test_vectors(inputs, num_vectors, seed)

    vectors_matched = 0
    counterexample: dict[str, Any] | None = None
    for vec in vectors:
        ok1, out1, err1 = _execute_ir_concrete(orig_parsed, vec, outputs)
        ok2, out2, err2 = _execute_ir_concrete(target_ir, vec, target_outputs_for_exec)
        vals1 = list(out1.values())
        vals2 = list(out2.values())
        if ok1 != ok2 or err1 != err2 or vals1 != vals2:
            counterexample = {
                "inputs": vec,
                "original_ok": ok1,
                "original_error": err1,
                "original_output": out1,
                "target_ok": ok2,
                "target_error": err2,
                "target_output": out2,
            }
            break
        vectors_matched += 1

    # Combine Symbolic + Concrete Verdicts (fail-closed if EITHER disagrees!)
    if counterexample is not None:
        equivalent = False
        proof_status = "COUNTEREXAMPLE_FOUND"
    elif symbolic_proven is False:
        equivalent = False
        proof_status = "SYMBOLIC_MISMATCH"
    elif symbolic_proven is True:
        equivalent = True
        proof_status = "SYMBOLIC_PROVEN_EQUIVALENT"
    else:
        equivalent = True
        proof_status = "VECTOR_VERIFIED_EQUIVALENT"

    return _attach_receipt({
        "ok": True,
        "mode": "ir_optimize_and_verify",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "inputs": inputs,
        "outputs": outputs,
        "passes_run": passes,
        "fixpoint_iterations": iterations,
        "pass_log": pass_log,
        "original_instruction_count": len(orig_parsed),
        "optimized_instruction_count": len(cur_ir),
        "instructions_eliminated": len(orig_parsed) - len(cur_ir),
        "optimized_ir": [_format_ir_instr(ins) for ins in cur_ir],
        "optimized_ir_structured": cur_ir,
        "verification_target": "candidate_ir" if candidate_supplied else "optimized_ir",
        "equivalent": equivalent,
        "proof_status": proof_status,
        "symbolic_applicable": symbolic_applicable,
        "symbolic_proven_equivalent": symbolic_proven,
        "symbolic_expressions_original": {k: _poly_to_str(v) for k, v in sym_orig.items()} if sym_orig_ok else None,
        "symbolic_expressions_target": {k: _poly_to_str(v) for k, v in sym_targ.items()} if sym_targ_ok else None,
        "symbolic_difference": symbolic_diff if symbolic_diff else None,
        "vectors_tested": len(vectors) if counterexample is None else vectors_matched + 1,
        "vectors_matched": vectors_matched,
        "counterexample": counterexample,
    })


# ===========================================================================
# MODE 3: `polyhedral_loop_dependence`
# ===========================================================================
_AFFINE_TERM_RE = re.compile(
    r"([+-]?)\s*(?:(\d+)\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)|([A-Za-z_][A-Za-z0-9_]*)\s*\*\s*(\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\d+))"
)
_ARRAY_REF_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[[^\]]+\])+)\s*$")


def _parse_affine_expr(expr: str, loop_vars: list[str]) -> tuple[list[int], int]:
    """Parse an affine subscript expression like '2*i - j + 3' into (coeffs, const)."""
    s = expr.strip()
    if not s:
        raise ValueError("Empty affine subscript expression")
    # Reject obvious nonlinear or unsafe characters early
    for ch in s:
        if not (ch.isalnum() or ch in " +-*_"):
            raise ValueError(f"Non-affine or unsupported character '{ch}' in subscript '{expr}'")
    if "**" in s or "/*" in s:
        raise ValueError(f"Non-affine operator in subscript '{expr}'")

    var_idx = {v: i for i, v in enumerate(loop_vars)}
    coeffs = [0] * len(loop_vars)
    const = 0

    pos = 0
    n = len(s)
    expect_sign = False
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _AFFINE_TERM_RE.match(s, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"Cannot parse affine subscript '{expr}' near '{s[pos:]}'")
        sign_str = m.group(1)
        if expect_sign and not sign_str:
            raise ValueError(f"Non-affine multiplication or missing operator in '{expr}' near '{s[pos:]}'")
        sign = -1 if sign_str == "-" else 1
        if m.group(2) is not None and m.group(3) is not None:
            c_val = int(m.group(2)) * sign
            vname = m.group(3)
            if vname not in var_idx:
                raise ValueError(f"Unknown loop variable '{vname}' in subscript '{expr}'")
            coeffs[var_idx[vname]] += c_val
        elif m.group(4) is not None and m.group(5) is not None:
            vname = m.group(4)
            c_val = int(m.group(5)) * sign
            if vname not in var_idx:
                raise ValueError(f"Unknown loop variable '{vname}' in subscript '{expr}'")
            coeffs[var_idx[vname]] += c_val
        elif m.group(6) is not None:
            vname = m.group(6)
            if vname not in var_idx:
                raise ValueError(f"Unknown loop variable '{vname}' in subscript '{expr}'")
            coeffs[var_idx[vname]] += sign
        elif m.group(7) is not None:
            const += int(m.group(7)) * sign
        pos = m.end()
        # Reject trailing `* var` (like `i * j`)!
        rest = s[pos:].lstrip()
        if rest.startswith("*"):
            raise ValueError(f"Non-affine product in subscript '{expr}'")
        expect_sign = True

    return coeffs, const


def _parse_array_ref_string(ref_str: str, loop_vars: list[str], kind: str, stmt_order: int) -> dict[str, Any]:
    m = _ARRAY_REF_RE.match(ref_str.strip())
    if not m:
        raise ValueError(f"Invalid affine array reference '{ref_str}'; expected format like 'A[i][j-1]' or 'A[i, j]'")
    arr_name = m.group(1)
    brackets_str = m.group(2)
    raw_dims = re.findall(r"\[([^\]]+)\]", brackets_str)
    subscripts: list[tuple[list[int], int]] = []
    for dim_chunk in raw_dims:
        for sub_piece in dim_chunk.split(","):
            subscripts.append(_parse_affine_expr(sub_piece, loop_vars))
    if len(subscripts) > MAX_POLY_SUBSCRIPT_DIMS:
        raise ValueError(f"Subscript dimension count {len(subscripts)} exceeds cap ({MAX_POLY_SUBSCRIPT_DIMS})")
    return {
        "array": arr_name,
        "kind": kind,
        "subscripts": subscripts,
        "stmt_order": stmt_order,
        "expr": ref_str.strip(),
    }


def _parse_polyhedral_inputs(params: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_loops = params.get("loops")
    if not isinstance(raw_loops, list) or not raw_loops:
        raise ValueError("Missing or empty required list 'loops'")
    if len(raw_loops) > MAX_POLY_LOOPS:
        raise ValueError(f"Loop nest depth {len(raw_loops)} exceeds cap ({MAX_POLY_LOOPS})")

    loops: list[dict[str, Any]] = []
    loop_vars: list[str] = []
    bound_mode = _as_strict_str(params.get("bound_mode", "inclusive"), "bound_mode", max_len=32).strip().lower()
    if bound_mode not in ("inclusive", "exclusive"):
        raise ValueError("'bound_mode' must be 'inclusive' or 'exclusive'")

    for idx, lp in enumerate(raw_loops):
        if not isinstance(lp, dict):
            raise ValueError(f"loops[{idx}] must be a dict")
        vname = _as_strict_str(lp.get("var", lp.get("name", "")), f"loops[{idx}].var", max_len=64).strip()
        if not _is_var_name(vname) or vname in loop_vars:
            raise ValueError(f"Invalid or duplicate loop variable '{vname}'")
        lb = _as_strict_int(lp.get("lower", lp.get("lb", 0)), f"loops[{idx}].lower", min_val=-MAX_POLY_BOUND_ABS, max_val=MAX_POLY_BOUND_ABS)
        if "upper_exclusive" in lp:
            ub = _as_strict_int(lp["upper_exclusive"], f"loops[{idx}].upper_exclusive", min_val=-MAX_POLY_BOUND_ABS, max_val=MAX_POLY_BOUND_ABS) - 1
        else:
            ub_raw = _as_strict_int(lp.get("upper", lp.get("ub")), f"loops[{idx}].upper", min_val=-MAX_POLY_BOUND_ABS, max_val=MAX_POLY_BOUND_ABS)
            ub = ub_raw - 1 if bound_mode == "exclusive" else ub_raw
        step = _as_strict_int(lp.get("step", 1), f"loops[{idx}].step", min_val=1, max_val=1024)
        if ub < lb:
            raise ValueError(f"Loop '{vname}' has empty iteration space (lower={lb} > upper={ub})")
        trip_count = (ub - lb) // step + 1
        loops.append({
            "level": idx,
            "var": vname,
            "lower": lb,
            "upper": ub,
            "step": step,
            "trip_count": trip_count,
            "norm_upper": trip_count - 1,
        })
        loop_vars.append(vname)

    accesses: list[dict[str, Any]] = []
    if "accesses" in params or "references" in params:
        raw_acc = params.get("accesses", params.get("references"))
        if not isinstance(raw_acc, list) or not raw_acc:
            raise ValueError("'accesses' must be a non-empty list")
        if len(raw_acc) > MAX_POLY_ACCESSES:
            raise ValueError(f"Access count {len(raw_acc)} exceeds cap ({MAX_POLY_ACCESSES})")
        for idx, acc in enumerate(raw_acc):
            if not isinstance(acc, dict):
                raise ValueError(f"accesses[{idx}] must be a dict")
            kind = _as_strict_str(acc.get("kind", acc.get("type", "")), f"accesses[{idx}].kind", max_len=32).strip().lower()
            if kind not in ("read", "write"):
                raise ValueError(f"accesses[{idx}].kind must be 'read' or 'write', got '{kind}'")
            # Default order: reads (0) before writes (1) in same statement unless explicit stmt_order given
            default_ord = 0 if kind == "read" else 1
            stmt_ord = _as_strict_int(acc.get("stmt_order", default_ord), f"accesses[{idx}].stmt_order", min_val=0, max_val=1000)
            if "expr" in acc and isinstance(acc["expr"], str):
                parsed = _parse_array_ref_string(acc["expr"], loop_vars, kind, stmt_ord)
                if "array" in acc:
                    parsed["array"] = _as_strict_str(acc["array"], f"accesses[{idx}].array", max_len=64).strip()
                accesses.append(parsed)
            else:
                arr_name = _as_strict_str(acc.get("array", "A"), f"accesses[{idx}].array", max_len=64).strip()
                raw_subs = acc.get("subscripts")
                if not isinstance(raw_subs, list) or not raw_subs:
                    raise ValueError(f"accesses[{idx}] requires 'expr' or non-empty 'subscripts'")
                if len(raw_subs) > MAX_POLY_SUBSCRIPT_DIMS:
                    raise ValueError(f"accesses[{idx}] subscript dims exceed cap ({MAX_POLY_SUBSCRIPT_DIMS})")
                subs: list[tuple[list[int], int]] = []
                for s_idx, sub in enumerate(raw_subs):
                    if isinstance(sub, str):
                        subs.append(_parse_affine_expr(sub, loop_vars))
                    elif isinstance(sub, dict):
                        c_const = _as_strict_int(sub.get("const", sub.get("offset", 0)), f"sub[{s_idx}].const", min_val=-MAX_POLY_BOUND_ABS, max_val=MAX_POLY_BOUND_ABS)
                        raw_c = sub.get("coeffs", {})
                        coeffs = [0] * len(loop_vars)
                        if isinstance(raw_c, dict):
                            for k_v, c_v in raw_c.items():
                                if k_v not in loop_vars:
                                    raise ValueError(f"Unknown loop var '{k_v}' in subscript coeffs")
                                coeffs[loop_vars.index(k_v)] = _as_strict_int(c_v, f"coeffs[{k_v}]", min_val=-1024, max_val=1024)
                        elif isinstance(raw_c, list):
                            if len(raw_c) != len(loop_vars):
                                raise ValueError(f"coeffs list length {len(raw_c)} != loop depth {len(loop_vars)}")
                            coeffs = [_as_strict_int(c_v, f"coeffs[{j}]", min_val=-1024, max_val=1024) for j, c_v in enumerate(raw_c)]
                        else:
                            raise ValueError("subscript 'coeffs' must be a dict or list")
                        subs.append((coeffs, c_const))
                    else:
                        raise ValueError(f"Unsupported subscript entry at {s_idx}")
                expr_fmt = arr_name + "".join(
                    "[" + " + ".join(
                        ([f"{c}*{loop_vars[j]}" for j, c in enumerate(sc) if c != 0] + ([str(co)] if co != 0 else [])) or ["0"]
                    ) + "]"
                    for sc, co in subs
                )
                accesses.append({
                    "array": arr_name,
                    "kind": kind,
                    "subscripts": subs,
                    "stmt_order": stmt_ord,
                    "expr": expr_fmt,
                })
    elif "statement" in params:
        stmt = _as_strict_str(params["statement"], "statement", max_len=2048)
        if "=" not in stmt:
            raise ValueError("'statement' must be an assignment like 'A[i][j] = A[i-1][j+1] + A[i][j-1]'")
        lhs, rhs = stmt.split("=", 1)
        rhs_refs = re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])+", rhs)
        for r_str in rhs_refs:
            accesses.append(_parse_array_ref_string(r_str, loop_vars, "read", 0))
        lhs_refs = re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])+", lhs)
        if len(lhs_refs) != 1:
            raise ValueError("LHS of 'statement' must contain exactly one array write reference")
        accesses.append(_parse_array_ref_string(lhs_refs[0], loop_vars, "write", 1))
    elif "writes" in params or "reads" in params:
        raw_reads = params.get("reads", [])
        raw_writes = params.get("writes", [])
        if not isinstance(raw_reads, list) or not isinstance(raw_writes, list):
            raise ValueError("'reads' and 'writes' must be lists of array access strings")
        for r_str in raw_reads:
            accesses.append(_parse_array_ref_string(_as_strict_str(r_str, "reads[]", max_len=256), loop_vars, "read", 0))
        for w_str in raw_writes:
            accesses.append(_parse_array_ref_string(_as_strict_str(w_str, "writes[]", max_len=256), loop_vars, "write", 1))
    else:
        raise ValueError("Provide 'accesses', 'statement', or 'writes'/'reads'")

    if not accesses:
        raise ValueError("At least one array access is required")
    if len(accesses) > MAX_POLY_ACCESSES:
        raise ValueError(f"Access count {len(accesses)} exceeds cap ({MAX_POLY_ACCESSES})")

    # Normalize each subscript to unit-stride loop coordinates i_m = lb_m + step_m * i'_m (0 <= i'_m <= N_m - 1)
    for acc in accesses:
        norm_subs: list[tuple[list[int], int]] = []
        for coeffs, const in acc["subscripts"]:
            nc = [coeffs[m] * loops[m]["step"] for m in range(len(loops))]
            nconst = const + sum(coeffs[m] * loops[m]["lower"] for m in range(len(loops)))
            norm_subs.append((nc, nconst))
        acc["norm_subscripts"] = norm_subs

    return loops, accesses


def _gcd_test_subscript(a: list[int], b: list[int], delta_c: int) -> tuple[bool, int]:
    """Exact GCD test for sum(a_m * I_m) - sum(b_m * J_m) == delta_c. Returns (possible, g)."""
    g = 0
    for c in a:
        g = math.gcd(g, abs(c))
    for c in b:
        g = math.gcd(g, abs(c))
    if g == 0:
        return (delta_c == 0), 0
    return (delta_c % g == 0), g


def _banerjee_bounds_subscript(
    a: list[int],
    b: list[int],
    upper_bounds: list[int],
    direction: Sequence[str],
) -> tuple[bool, int, int]:
    """Exact Banerjee bounds [LB, UB] for sum(a_m * I_m - b_m * J_m) on 0 <= I_m, J_m <= U_m."""
    total_lb = 0
    total_ub = 0
    for m, d_sym in enumerate(direction):
        am = a[m]
        bm = b[m]
        um = upper_bounds[m]
        if d_sym == "=":
            # I_m = J_m in [0, um] -> (am - bm) * I_m
            diff = am - bm
            vals = (0, diff * um)
            total_lb += min(vals)
            total_ub += max(vals)
        elif d_sym == "<":
            # 0 <= I_m < J_m <= um (triangle vertices: (0, 1), (0, um), (um - 1, um))
            if um < 1:
                return False, 1, -1
            vals = (
                -bm,
                -bm * um,
                am * (um - 1) - bm * um,
            )
            total_lb += min(vals)
            total_ub += max(vals)
        elif d_sym == ">":
            # 0 <= J_m < I_m <= um (triangle vertices: (1, 0), (um, 0), (um, um - 1))
            if um < 1:
                return False, 1, -1
            vals = (
                am,
                am * um,
                am * um - bm * (um - 1),
            )
            total_lb += min(vals)
            total_ub += max(vals)
        else:
            # '*' unconstrained: 0 <= I_m, J_m <= um (rectangle corners)
            vals = (0, am * um, -bm * um, (am - bm) * um)
            total_lb += min(vals)
            total_ub += max(vals)
    return True, total_lb, total_ub


def _rref_fraction(matrix: list[list[Fraction]], rhs: list[Fraction]) -> tuple[list[list[Fraction]], list[Fraction], list[int], bool]:
    """Exact Gauss-Jordan RREF over Q. Returns (R, r_rhs, pivot_cols, consistent)."""
    m = len(matrix)
    n = len(matrix[0]) if m > 0 else 0
    aug = [list(matrix[i]) + [rhs[i]] for i in range(m)]
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = None
        for r in range(row, m):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        aug[row], aug[piv] = aug[piv], aug[row]
        pv = aug[row][col]
        aug[row] = [x / pv for x in aug[row]]
        for r in range(m):
            if r != row and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[row][c] for c in range(n + 1)]
        pivots.append(col)
        row += 1

    consistent = True
    for r in range(row, m):
        if aug[r][n] != 0:
            consistent = False
            break
    r_mat = [aug[r][:n] for r in range(row)]
    r_rhs = [aug[r][n] for r in range(row)]
    return r_mat, r_rhs, pivots, consistent


def _fourier_motzkin_integer_witness(
    ineqs: list[tuple[list[Fraction], Fraction]],
    num_vars: int,
) -> tuple[str, list[int] | None]:
    """Exact Fourier-Motzkin projection for a*x <= b, returning ('INFEASIBLE'|'WITNESS'|'RATIONAL_ONLY', x_int).

    Every returned witness is strictly integer and verified against ALL input inequalities.
    """
    # Check 0-variable system immediately
    if num_vars == 0:
        for _a, b in ineqs:
            if b < 0:
                return "INFEASIBLE", None
        return "WITNESS", []

    # Eliminate variables num_vars-1 down to 0, storing each level's inequalities
    levels: list[list[tuple[list[Fraction], Fraction]]] = [ineqs]
    cur = ineqs
    for var_k in range(num_vars - 1, -1, -1):
        pos_list: list[tuple[list[Fraction], Fraction]] = []
        neg_list: list[tuple[list[Fraction], Fraction]] = []
        zero_list: list[tuple[list[Fraction], Fraction]] = []
        for a, b in cur:
            ck = a[var_k]
            if ck > 0:
                pos_list.append(([x / ck for x in a[:var_k]], b / ck))
            elif ck < 0:
                neg_list.append(([x / (-ck) for x in a[:var_k]], b / (-ck)))
            else:
                zero_list.append((a[:var_k], b))
        nxt = list(zero_list)
        for a_p, b_p in pos_list:
            for a_n, b_n in neg_list:
                # x_k <= b_p - a_p*x_prev AND -x_k <= b_n - a_n*x_prev => (a_p + a_n)*x_prev <= b_p + b_n
                comb_a = [a_p[j] + a_n[j] for j in range(var_k)]
                comb_b = b_p + b_n
                if var_k == 0 and comb_b < 0:
                    return "INFEASIBLE", None
                nxt.append((comb_a, comb_b))
                if len(nxt) > MAX_POLY_FM_INEQS:
                    return "RATIONAL_ONLY", None
        # Also check 0-var contradictions in zero_list
        if var_k == 0:
            for _a0, b0 in zero_list:
                if b0 < 0:
                    return "INFEASIBLE", None
        # Deduplicate identical inequalities cleanly
        dedup: dict[tuple[Fraction, ...], Fraction] = {}
        for a_vec, b_val in nxt:
            key = tuple(a_vec)
            if key not in dedup or b_val < dedup[key]:
                dedup[key] = b_val
        cur = [(list(k), v) for k, v in dedup.items()]
        levels.append(cur)

    # Back-substitute integer values with bounded backtracking!
    steps = [0]
    MAX_BT_STEPS = 4_000

    def backtrack(k: int, prefix: list[int]) -> list[int] | None:
        steps[0] += 1
        if steps[0] > MAX_BT_STEPS:
            return None
        if k == num_vars:
            return list(prefix)
        # Level corresponding to variables 0..k is levels[num_vars - 1 - k]
        lvl_ineqs = levels[num_vars - 1 - k]
        lo: Fraction | None = None
        hi: Fraction | None = None
        for a, b in lvl_ineqs:
            ck = a[k]
            rhs_rem = b - sum(a[j] * prefix[j] for j in range(k))
            if ck == 0:
                if rhs_rem < 0:
                    return None
            elif ck > 0:
                cand_hi = rhs_rem / ck
                hi = cand_hi if hi is None else min(hi, cand_hi)
            else:
                cand_lo = rhs_rem / ck  # dividing by negative reverses <= to >=
                lo = cand_lo if lo is None else max(lo, cand_lo)
        if lo is not None and hi is not None and lo > hi:
            return None
        int_lo = math.ceil(lo) if lo is not None else -10
        int_hi = math.floor(hi) if hi is not None else 10
        if int_lo > int_hi:
            return None
        # Sample up to 32 values around boundaries & middle
        if int_hi - int_lo <= 32:
            cands = list(range(int_lo, int_hi + 1))
        else:
            mid = (int_lo + int_hi) // 2
            cands = sorted(set(
                list(range(int_lo, int_lo + 8))
                + list(range(mid - 4, mid + 5))
                + list(range(int_hi - 7, int_hi + 1))
            ))
        for val in cands:
            res = backtrack(k + 1, prefix + [val])
            if res is not None:
                return res
        return None

    sol = backtrack(0, [])
    if sol is not None:
        # Zero-trust verify integer solution against every original inequality
        if all(sum(a[j] * sol[j] for j in range(num_vars)) <= b for a, b in ineqs):
            return "WITNESS", sol
    return "RATIONAL_ONLY", None


def _solve_exact_coupled_direction(
    ref1: Mapping[str, Any],
    ref2: Mapping[str, Any],
    loops: list[dict[str, Any]],
    direction: tuple[str, ...],
) -> tuple[str, list[int] | None, list[int] | None, list[int] | None, bool]:
    """Exact coupled solver for ref1(I) == ref2(J) under direction vector.

    Returns (status, I_witness, J_witness, dist_vector, is_constant_distance).
    status in {'INDEPENDENT', 'EXACT_DEPENDENCE', 'CONSERVATIVE_POSSIBLE'}.
    """
    d = len(loops)
    subs1 = ref1["norm_subscripts"]
    subs2 = ref2["norm_subscripts"]
    m = len(subs1)
    upper_bounds = [lp["norm_upper"] for lp in loops]

    # Check if uniformly generated (a_{k,m} == b_{k,m} for all k, m)
    uniform = all(subs1[k][0] == subs2[k][0] for k in range(m))

    if uniform:
        # System in D = J - I: A * D = c1 - c2
        mat: list[list[Fraction]] = [[Fraction(subs1[k][0][j]) for j in range(d)] for k in range(m)]
        rhs: list[Fraction] = [Fraction(subs1[k][1] - subs2[k][1]) for k in range(m)]
        # Add D_j = 0 for '=' directions
        for j, sym in enumerate(direction):
            if sym == "=":
                row = [Fraction(1 if c == j else 0) for c in range(d)]
                mat.append(row)
                rhs.append(Fraction(0))

        r_mat, r_rhs, pivots, consistent = _rref_fraction(mat, rhs)
        if not consistent:
            return "INDEPENDENT", None, None, None, False

        free_cols = [j for j in range(d) if j not in pivots]
        # Bounds on D_j from direction vector & loop bounds
        d_lo = [0] * d
        d_hi = [0] * d
        for j, sym in enumerate(direction):
            u = upper_bounds[j]
            if sym == "=":
                d_lo[j], d_hi[j] = 0, 0
            elif sym == "<":
                if u < 1:
                    return "INDEPENDENT", None, None, None, False
                d_lo[j], d_hi[j] = 1, u
            else:
                if u < 1:
                    return "INDEPENDENT", None, None, None, False
                d_lo[j], d_hi[j] = -u, -1

        if not free_cols:
            # Unique rational solution D!
            d_frac = [Fraction(0)] * d
            for r_i, p_col in enumerate(pivots):
                d_frac[p_col] = r_rhs[r_i]
            if not all(x.denominator == 1 for x in d_frac):
                return "INDEPENDENT", None, None, None, False
            d_int = [int(x.numerator) for x in d_frac]
            if not all(d_lo[j] <= d_int[j] <= d_hi[j] for j in range(d)):
                return "INDEPENDENT", None, None, None, False
            # Construct concrete verified (I, J) witness in original loop coordinates
            i_norm = [0 if d_int[j] >= 0 else upper_bounds[j] for j in range(d)]
            j_norm = [i_norm[j] + d_int[j] for j in range(d)]
            i_orig = [loops[j]["lower"] + loops[j]["step"] * i_norm[j] for j in range(d)]
            j_orig = [loops[j]["lower"] + loops[j]["step"] * j_norm[j] for j in range(d)]
            return "EXACT_DEPENDENCE", i_orig, j_orig, d_int, True

        # Parametric D(t) = const_part + sum_f coeff * t_f
        # Express each D_j in terms of free variables t_0..t_{nf-1}
        nf = len(free_cols)
        free_pos = {c: idx for idx, c in enumerate(free_cols)}
        piv_row = {p_col: r_i for r_i, p_col in enumerate(pivots)}

        # D_j = base[j] + sum_f coef[j][f] * t_f
        base = [Fraction(0)] * d
        coef = [[Fraction(0)] * nf for _ in range(d)]
        for j in range(d):
            if j in free_pos:
                coef[j][free_pos[j]] = Fraction(1)
            elif j in piv_row:
                ri = piv_row[j]
                base[j] = r_rhs[ri]
                for fc, fi in free_pos.items():
                    coef[j][fi] = -r_mat[ri][fc]

        # Build FM inequalities for d_lo[j] <= D_j(t) <= d_hi[j]
        ineqs: list[tuple[list[Fraction], Fraction]] = []
        for j in range(d):
            # coef[j]*t <= d_hi[j] - base[j]
            ineqs.append((list(coef[j]), Fraction(d_hi[j]) - base[j]))
            # -coef[j]*t <= base[j] - d_lo[j]
            ineqs.append(([-c for c in coef[j]], base[j] - Fraction(d_lo[j])))

        fm_status, t_sol = _fourier_motzkin_integer_witness(ineqs, nf)
        if fm_status == "INFEASIBLE":
            return "INDEPENDENT", None, None, None, False
        if fm_status == "WITNESS" and t_sol is not None:
            d_frac = [base[j] + sum(coef[j][fi] * t_sol[fi] for fi in range(nf)) for j in range(d)]
            if all(x.denominator == 1 for x in d_frac):
                d_int = [int(x.numerator) for x in d_frac]
                if all(d_lo[j] <= d_int[j] <= d_hi[j] for j in range(d)):
                    i_norm = [0 if d_int[j] >= 0 else upper_bounds[j] for j in range(d)]
                    j_norm = [i_norm[j] + d_int[j] for j in range(d)]
                    i_orig = [loops[j]["lower"] + loops[j]["step"] * i_norm[j] for j in range(d)]
                    j_orig = [loops[j]["lower"] + loops[j]["step"] * j_norm[j] for j in range(d)]
                    return "EXACT_DEPENDENCE", i_orig, j_orig, d_int, False
        return "CONSERVATIVE_POSSIBLE", None, None, None, False

    # General non-uniform affine references: solve in 2d variables x = [I_0..I_{d-1}, J_0..J_{d-1}]
    n2 = 2 * d
    mat2: list[list[Fraction]] = []
    rhs2: list[Fraction] = []
    for k in range(m):
        a_k, c1_k = subs1[k]
        b_k, c2_k = subs2[k]
        mat2.append([Fraction(a_k[j]) for j in range(d)] + [Fraction(-b_k[j]) for j in range(d)])
        rhs2.append(Fraction(c2_k - c1_k))
    for j, sym in enumerate(direction):
        if sym == "=":
            row = [Fraction(0)] * n2
            row[j] = Fraction(1)
            row[d + j] = Fraction(-1)
            mat2.append(row)
            rhs2.append(Fraction(0))

    r_mat, r_rhs, pivots, consistent = _rref_fraction(mat2, rhs2)
    if not consistent:
        return "INDEPENDENT", None, None, None, False

    free_cols = [c for c in range(n2) if c not in pivots]
    nf = len(free_cols)
    free_pos = {c: idx for idx, c in enumerate(free_cols)}
    piv_row = {p_col: r_i for r_i, p_col in enumerate(pivots)}

    base = [Fraction(0)] * n2
    coef = [[Fraction(0)] * nf for _ in range(n2)]
    for c in range(n2):
        if c in free_pos:
            coef[c][free_pos[c]] = Fraction(1)
        elif c in piv_row:
            ri = piv_row[c]
            base[c] = r_rhs[ri]
            for fc, fi in free_pos.items():
                coef[c][fi] = -r_mat[ri][fc]

    ineqs2: list[tuple[list[Fraction], Fraction]] = []
    for j in range(d):
        u = Fraction(upper_bounds[j])
        # 0 <= I_j <= u and 0 <= J_j <= u
        for idx_v in (j, d + j):
            ineqs2.append((list(coef[idx_v]), u - base[idx_v]))
            ineqs2.append(([-v for v in coef[idx_v]], base[idx_v]))
        if direction[j] == "<":
            # I_j - J_j <= -1
            diff_c = [coef[j][fi] - coef[d + j][fi] for fi in range(nf)]
            diff_b = Fraction(-1) - (base[j] - base[d + j])
            ineqs2.append((diff_c, diff_b))
        elif direction[j] == ">":
            # J_j - I_j <= -1
            diff_c = [coef[d + j][fi] - coef[j][fi] for fi in range(nf)]
            diff_b = Fraction(-1) - (base[d + j] - base[j])
            ineqs2.append((diff_c, diff_b))

    fm_status, t_sol = _fourier_motzkin_integer_witness(ineqs2, nf)
    if fm_status == "INFEASIBLE":
        return "INDEPENDENT", None, None, None, False
    if fm_status == "WITNESS" and t_sol is not None:
        x_frac = [base[c] + sum(coef[c][fi] * t_sol[fi] for fi in range(nf)) for c in range(n2)]
        if all(v.denominator == 1 for v in x_frac):
            i_norm = [int(x_frac[j].numerator) for j in range(d)]
            j_norm = [int(x_frac[d + j].numerator) for j in range(d)]
            # Verify exact aliasing directly!
            aliases = all(
                sum(subs1[k][0][j] * i_norm[j] for j in range(d)) + subs1[k][1]
                == sum(subs2[k][0][j] * j_norm[j] for j in range(d)) + subs2[k][1]
                for k in range(m)
            )
            if aliases:
                d_int = [j_norm[j] - i_norm[j] for j in range(d)]
                i_orig = [loops[j]["lower"] + loops[j]["step"] * i_norm[j] for j in range(d)]
                j_orig = [loops[j]["lower"] + loops[j]["step"] * j_norm[j] for j in range(d)]
                return "EXACT_DEPENDENCE", i_orig, j_orig, d_int, (nf == 0)
    return "CONSERVATIVE_POSSIBLE", None, None, None, False


def _dir_is_lex_negative(direction: Sequence[str]) -> bool:
    for s in direction:
        if s == "<":
            return False
        if s == ">":
            return True
    return False


def _carried_level(direction: Sequence[str]) -> int | None:
    for i, s in enumerate(direction):
        if s != "=":
            return i
    return None


def solve_polyhedral_loop_dependence(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 3: Exact GCD + Banerjee + Coupled Distance/Direction + Interchange/Skew/Tile/SIMD."""
    loops, accesses = _parse_polyhedral_inputs(params)
    d = len(loops)
    upper_bounds = [lp["norm_upper"] for lp in loops]

    element_bytes = _as_strict_int(params.get("element_bytes", 8), "element_bytes", min_val=1, max_val=64)
    l1_cache_bytes = _as_strict_int(params.get("l1_cache_bytes", 32_768), "l1_cache_bytes", min_val=1024, max_val=16_777_216)
    l2_cache_bytes = _as_strict_int(params.get("l2_cache_bytes", 262_144), "l2_cache_bytes", min_val=1024, max_val=268_435_456)
    vector_width = _as_strict_int(params.get("vector_width", 8), "vector_width", min_val=2, max_val=64)

    # Enumerate all ordered pairs (ref1, ref2) on same array with same dims where at least one is write
    pair_reports: list[dict[str, Any]] = []
    all_dependences: list[dict[str, Any]] = []

    for i1, r1 in enumerate(accesses):
        for i2, r2 in enumerate(accesses):
            if r1["array"] != r2["array"]:
                continue
            if r1["kind"] == "read" and r2["kind"] == "read":
                continue
            if len(r1["norm_subscripts"]) != len(r2["norm_subscripts"]):
                raise ValueError(
                    f"Array '{r1['array']}' accessed with mismatched dimensions "
                    f"({len(r1['norm_subscripts'])} vs {len(r2['norm_subscripts'])})"
                )

            dep_kind = (
                "RAW" if (r1["kind"] == "write" and r2["kind"] == "read")
                else "WAR" if (r1["kind"] == "read" and r2["kind"] == "write")
                else "WAW"
            )
            subs1 = r1["norm_subscripts"]
            subs2 = r2["norm_subscripts"]
            m = len(subs1)

            # 1. Exact GCD test per subscript
            gcd_details: list[dict[str, Any]] = []
            gcd_rules_out = False
            for k in range(m):
                a_k, c1_k = subs1[k]
                b_k, c2_k = subs2[k]
                delta_c = c2_k - c1_k
                possible, g = _gcd_test_subscript(a_k, b_k, delta_c)
                gcd_details.append({"dim": k, "gcd": g, "delta_c": delta_c, "possible": possible})
                if not possible:
                    gcd_rules_out = True

            # 2. Unconstrained Banerjee bounds test per subscript
            banerjee_details: list[dict[str, Any]] = []
            banerjee_rules_out = False
            wild = ("*",) * d
            for k in range(m):
                a_k, c1_k = subs1[k]
                b_k, c2_k = subs2[k]
                delta_c = c2_k - c1_k
                feas, lb_b, ub_b = _banerjee_bounds_subscript(a_k, b_k, upper_bounds, wild)
                in_range = feas and (lb_b <= delta_c <= ub_b)
                banerjee_details.append({"dim": k, "delta_c": delta_c, "lower_bound": lb_b, "upper_bound": ub_b, "possible": in_range})
                if not in_range:
                    banerjee_rules_out = True

            found_pair_deps: list[dict[str, Any]] = []
            if not gcd_rules_out and not banerjee_rules_out:
                # 3. Direction-Vector Hierarchy Refinement (Kennedy & Allen Ch. 3.4)
                # Explore only lex-non-negative complete direction vectors, pruned by Banerjee at each prefix!
                dir_queue: deque[tuple[tuple[str, ...], bool]] = deque([((), False)])  # (prefix, already_lt)
                checked_dirs = 0
                while dir_queue and checked_dirs < MAX_POLY_DIR_VECTORS:
                    prefix, has_lt = dir_queue.popleft()
                    lvl = len(prefix)
                    if lvl == d:
                        checked_dirs += 1
                        # Loop-independent ('=', ..., '=') exists only if r1 executes strictly before r2
                        if not has_lt and r1["stmt_order"] >= r2["stmt_order"]:
                            continue
                        status, i_wit, j_wit, d_vec, is_const = _solve_exact_coupled_direction(r1, r2, loops, prefix)
                        if status != "INDEPENDENT":
                            dep_entry = {
                                "array": r1["array"],
                                "kind": dep_kind,
                                "src_access": r1["expr"],
                                "dst_access": r2["expr"],
                                "direction": list(prefix),
                                "distance": d_vec,
                                "is_constant_distance": is_const,
                                "carried_level": _carried_level(prefix),
                                "loop_independent": not has_lt,
                                "exact_status": status,
                                "witness_src_iter": i_wit,
                                "witness_dst_iter": j_wit,
                            }
                            found_pair_deps.append(dep_entry)
                            all_dependences.append(dep_entry)
                        continue

                    # Branching choices preserving lexicographic non-negativity
                    choices = ("<", "=", ">") if has_lt else ("<", "=")
                    for sym in choices:
                        cand_prefix = prefix + (sym,)
                        cand_full = cand_prefix + ("*",) * (d - lvl - 1)
                        # Direction-constrained Banerjee pruning across all subscripts
                        ok_ban = True
                        for k in range(m):
                            a_k, c1_k = subs1[k]
                            b_k, c2_k = subs2[k]
                            delta_c = c2_k - c1_k
                            feas, lb_b, ub_b = _banerjee_bounds_subscript(a_k, b_k, upper_bounds, cand_full)
                            if not feas or not (lb_b <= delta_c <= ub_b):
                                ok_ban = False
                                break
                        if ok_ban:
                            dir_queue.append((cand_prefix, has_lt or (sym == "<")))

            pair_reports.append({
                "array": r1["array"],
                "kind": dep_kind,
                "src_access": r1["expr"],
                "dst_access": r2["expr"],
                "gcd_test_independent": gcd_rules_out,
                "gcd_details": gcd_details,
                "banerjee_test_independent": banerjee_rules_out,
                "banerjee_details": banerjee_details,
                "has_dependence": len(found_pair_deps) > 0,
                "dependences_found": len(found_pair_deps),
            })

    # --- Transformation Legality 1: Loop Interchange ---
    interchange_report: dict[str, Any]
    if d < 2:
        interchange_report = {"applicable": False, "legal": True, "reason": "Loop nest depth < 2"}
    else:
        raw_ic = params.get("interchange_levels", [0, 1])
        if not isinstance(raw_ic, list) or len(raw_ic) != 2:
            raise ValueError("'interchange_levels' must be a 2-element list [level1, level2]")
        l1 = _as_strict_int(raw_ic[0], "interchange_levels[0]", min_val=0, max_val=d - 1)
        l2 = _as_strict_int(raw_ic[1], "interchange_levels[1]", min_val=0, max_val=d - 1)
        if l1 == l2:
            raise ValueError("'interchange_levels' must specify two distinct loop levels")
        if l1 > l2:
            l1, l2 = l2, l1
        blocking_ic: list[dict[str, Any]] = []
        for dep in all_dependences:
            swapped = list(dep["direction"])
            swapped[l1], swapped[l2] = swapped[l2], swapped[l1]
            if _dir_is_lex_negative(swapped):
                blocking_ic.append({
                    "kind": dep["kind"],
                    "direction": dep["direction"],
                    "distance": dep["distance"],
                    "swapped_direction": swapped,
                })
        interchange_report = {
            "applicable": True,
            "levels": [l1, l2],
            "loop_vars": [loops[l1]["var"], loops[l2]["var"]],
            "legal": len(blocking_ic) == 0,
            "blocking_dependences": blocking_ic,
        }

    # --- Transformation Legality 2: Unimodular Loop Skewing ---
    skew_report: dict[str, Any]
    if d < 2:
        skew_report = {"applicable": False, "legal": True, "reason": "Loop nest depth < 2"}
    else:
        raw_skew = params.get("skew", {})
        if not isinstance(raw_skew, dict):
            raise ValueError("'skew' must be a dict")
        src_lvl = _as_strict_int(raw_skew.get("source_level", 0), "skew.source_level", min_val=0, max_val=d - 2)
        tgt_lvl = _as_strict_int(raw_skew.get("target_level", src_lvl + 1), "skew.target_level", min_val=src_lvl + 1, max_val=d - 1)

        # Compute exact minimum skew factor f_min so D'_tgt = D_tgt + f * D_src >= 0 whenever D_src > 0
        min_skew_factor = 0
        skew_resolvable = True
        for dep in all_dependences:
            # Only dependences with zeros before src_lvl and '<' at src_lvl and '>' at tgt_lvl block interchange/tiling
            if all(dep["direction"][k] == "=" for k in range(src_lvl)) and dep["direction"][src_lvl] == "<" and dep["direction"][tgt_lvl] == ">":
                dist = dep["distance"]
                if dist is not None and dep["is_constant_distance"] and dist[src_lvl] > 0:
                    need = math.ceil((-dist[tgt_lvl]) / dist[src_lvl])
                    min_skew_factor = max(min_skew_factor, need)
                else:
                    # Parametric / unknown negative distance: bounded by loop span
                    min_skew_factor = max(min_skew_factor, upper_bounds[tgt_lvl])
                    skew_resolvable = False

        applied_factor = _as_strict_int(
            raw_skew.get("factor", max(1, min_skew_factor) if min_skew_factor > 0 else 1),
            "skew.factor",
            min_val=-1024,
            max_val=1024,
        )

        # Build unimodular matrix U (det = 1): tgt' = tgt + factor * src
        u_mat = [[1 if r == c else 0 for c in range(d)] for r in range(d)]
        u_mat[tgt_lvl][src_lvl] = applied_factor

        # Compute transformed distance/direction vectors under U
        skewed_dirs: list[list[str]] = []
        skewed_blocks_interchange = False
        skewed_blocks_tiling = False
        for dep in all_dependences:
            dist = dep["distance"]
            if dist is not None and dep["is_constant_distance"]:
                nd = list(dist)
                nd[tgt_lvl] = dist[tgt_lvl] + applied_factor * dist[src_lvl]
                ndir = ["<" if x > 0 else (">" if x < 0 else "=") for x in nd]
            else:
                ndir = list(dep["direction"])
                if ndir[src_lvl] == "<" and ndir[tgt_lvl] == ">" and applied_factor >= min_skew_factor and skew_resolvable:
                    ndir[tgt_lvl] = "="
            skewed_dirs.append(ndir)
            swapped = list(ndir)
            swapped[src_lvl], swapped[tgt_lvl] = swapped[tgt_lvl], swapped[src_lvl]
            if _dir_is_lex_negative(swapped):
                skewed_blocks_interchange = True
            if all(ndir[k] == "=" for k in range(src_lvl)) and any(ndir[k] == ">" for k in range(src_lvl, tgt_lvl + 1)):
                skewed_blocks_tiling = True

        skew_report = {
            "applicable": True,
            "source_level": src_lvl,
            "target_level": tgt_lvl,
            "source_var": loops[src_lvl]["var"],
            "target_var": loops[tgt_lvl]["var"],
            "skewing_itself_legal": True,
            "unimodular_matrix": u_mat,
            "determinant": 1,
            "min_legal_skew_factor_for_tiling": min_skew_factor,
            "applied_factor": applied_factor,
            "skewed_directions": skewed_dirs,
            "enables_interchange": not skewed_blocks_interchange,
            "enables_tiling": not skewed_blocks_tiling,
        }

    # --- Transformation Legality 3: Loop Tiling & Cache Working-Set Footprint ---
    # Rectangular tiling over all loops 0..d-1 is legal iff all dependence directions have NO '>' (fully permutable)
    blocking_tiling = [
        {"kind": dep["kind"], "direction": dep["direction"], "distance": dep["distance"]}
        for dep in all_dependences
        if any(s == ">" for s in dep["direction"])
    ]
    direct_tiling_legal = len(blocking_tiling) == 0

    raw_tiles = params.get("tile_sizes")
    if raw_tiles is None:
        # Auto-pick sensible power-of-two tiles bounded by trip count
        default_t = max(4, min(32, int((l1_cache_bytes / (2 * element_bytes)) ** (1.0 / max(1, d)))))
        tile_sizes = [min(lp["trip_count"], default_t) for lp in loops]
    elif isinstance(raw_tiles, list):
        if len(raw_tiles) != d:
            raise ValueError(f"'tile_sizes' length ({len(raw_tiles)}) must match loop depth ({d})")
        tile_sizes = [_as_strict_int(t, f"tile_sizes[{i}]", min_val=1, max_val=MAX_POLY_BOUND_ABS) for i, t in enumerate(raw_tiles)]
    elif isinstance(raw_tiles, dict):
        tile_sizes = [
            _as_strict_int(raw_tiles.get(lp["var"], min(lp["trip_count"], 16)), f"tile_sizes[{lp['var']}]", min_val=1, max_val=MAX_POLY_BOUND_ABS)
            for lp in loops
        ]
    else:
        raise ValueError("'tile_sizes' must be a list of ints or dict {loop_var: int}")

    eff_tiles = [min(tile_sizes[m], loops[m]["trip_count"]) for m in range(d)]

    # Compute exact halo-aware per-array tile working-set footprint
    by_array: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for acc in accesses:
        by_array[acc["array"]].append(acc)

    per_array_footprint: dict[str, dict[str, Any]] = {}
    total_tile_bytes = 0
    for arr_name, arr_accs in sorted(by_array.items()):
        ndims = len(arr_accs[0]["norm_subscripts"])
        dim_spans: list[int] = []
        for k in range(ndims):
            lo_k: int | None = None
            hi_k: int | None = None
            for acc in arr_accs:
                coeffs, const = acc["norm_subscripts"][k]
                # Tile offset delta_m in [0, eff_tiles[m] - 1]
                cur_lo = const + sum(min(0, coeffs[m] * (eff_tiles[m] - 1)) for m in range(d))
                cur_hi = const + sum(max(0, coeffs[m] * (eff_tiles[m] - 1)) for m in range(d))
                lo_k = cur_lo if lo_k is None else min(lo_k, cur_lo)
                hi_k = cur_hi if hi_k is None else max(hi_k, cur_hi)
            span = (hi_k - lo_k + 1) if (lo_k is not None and hi_k is not None) else 1
            dim_spans.append(max(1, span))
        elems = 1
        for sp in dim_spans:
            elems *= sp
        nbytes = elems * element_bytes
        total_tile_bytes += nbytes
        per_array_footprint[arr_name] = {
            "dim_spans": dim_spans,
            "elements": elems,
            "bytes": nbytes,
        }

    tiling_report = {
        "direct_tiling_legal": direct_tiling_legal,
        "legal_after_skewing": direct_tiling_legal or (d >= 2 and bool(skew_report.get("enables_tiling"))),
        "blocking_dependences": blocking_tiling,
        "tile_sizes": tile_sizes,
        "effective_tile_sizes": eff_tiles,
        "element_bytes": element_bytes,
        "per_array_footprint": per_array_footprint,
        "total_working_set_bytes": total_tile_bytes,
        "l1_cache_bytes": l1_cache_bytes,
        "l2_cache_bytes": l2_cache_bytes,
        "fits_l1_cache": total_tile_bytes <= l1_cache_bytes,
        "fits_l2_cache": total_tile_bytes <= l2_cache_bytes,
        "l1_utilization_pct": round(100.0 * total_tile_bytes / l1_cache_bytes, 4),
        "l2_utilization_pct": round(100.0 * total_tile_bytes / l2_cache_bytes, 4),
    }

    # --- Transformation Legality 4: Per-Level Parallelism & SIMD Vectorization ---
    level_parallelism: list[dict[str, Any]] = []
    for lvl in range(d):
        carried_here = [dep for dep in all_dependences if dep["carried_level"] == lvl]
        parallel_legal = len(carried_here) == 0

        # SIMD vectorization at width W: legal iff no carried dep at lvl OR every carried dep has distance >= W
        min_carried_dist: int | None = None
        unknown_dist = False
        for dep in carried_here:
            dist = dep["distance"]
            if dist is not None and dep["is_constant_distance"] and dist[lvl] > 0:
                min_carried_dist = dist[lvl] if min_carried_dist is None else min(min_carried_dist, dist[lvl])
            else:
                unknown_dist = True

        if parallel_legal:
            simd_legal = True
            max_legal_vec_width: int | None = None  # unbounded
        elif not unknown_dist and min_carried_dist is not None:
            simd_legal = min_carried_dist >= vector_width
            max_legal_vec_width = min_carried_dist
        else:
            simd_legal = False
            max_legal_vec_width = 1

        # Stride analysis along innermost subscript for this loop level
        strides: list[dict[str, Any]] = []
        for acc in accesses:
            inner_coeff = acc["norm_subscripts"][-1][0][lvl]
            outer_nonzero = any(acc["norm_subscripts"][k][0][lvl] != 0 for k in range(len(acc["norm_subscripts"]) - 1))
            if not outer_nonzero and abs(inner_coeff) == 1:
                pattern = "unit_stride_contiguous"
            elif not outer_nonzero and inner_coeff == 0:
                pattern = "loop_invariant_broadcast"
            else:
                pattern = "strided_gather_scatter"
            strides.append({
                "access": acc["expr"],
                "kind": acc["kind"],
                "innermost_stride": inner_coeff,
                "access_pattern": pattern,
            })

        level_parallelism.append({
            "level": lvl,
            "var": loops[lvl]["var"],
            "parallel_doall_legal": parallel_legal,
            "simd_vectorize_legal": simd_legal,
            "requested_vector_width": vector_width,
            "max_legal_vector_width": max_legal_vec_width,
            "carried_dependence_count": len(carried_here),
            "access_strides": strides,
        })

    return _attach_receipt({
        "ok": True,
        "mode": "polyhedral_loop_dependence",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "loops": loops,
        "access_count": len(accesses),
        "pair_tests": pair_reports,
        "dependences": all_dependences,
        "dependence_count": len(all_dependences),
        "is_fully_independent": len(all_dependences) == 0,
        "direction_vectors": sorted({tuple(dep["direction"]) for dep in all_dependences}),
        "distance_vectors": [dep["distance"] for dep in all_dependences if dep["distance"] is not None],
        "interchange": interchange_report,
        "skewing": skew_report,
        "tiling": tiling_report,
        "parallelism_and_simd": level_parallelism,
    })


# ===========================================================================
# MODE 4: `register_alloc_graph_color`
# ===========================================================================
def _find_max_clique(adj: Mapping[str, set[str]]) -> tuple[list[str], bool]:
    """Tomita-Bron-Kerbosch with pivoting & pruning for certified chromatic lower bound."""
    nodes = sorted(adj.keys(), key=lambda v: (-len(adj[v]), v))
    best: list[str] = []
    steps = [0]
    exact = [True]

    def bk(r: list[str], p: list[str], x: list[str]) -> None:
        steps[0] += 1
        if steps[0] > MAX_CLIQUE_STEPS:
            exact[0] = False
            return
        if not p and not x:
            if len(r) > len(best):
                best[:] = r
            return
        if len(r) + len(p) <= len(best):
            return
        # Pivot u in P U X maximizing |P & N(u)|
        p_set = set(p)
        pivot = max(p + x, key=lambda u: len(p_set & adj[u]))
        candidates = [v for v in p if v not in adj[pivot]]
        p_cur = list(p)
        x_cur = list(x)
        for v in candidates:
            nv = adj[v]
            bk(r + [v], [u for u in p_cur if u in nv], [u for u in x_cur if u in nv])
            p_cur.remove(v)
            x_cur.append(v)
            if steps[0] > MAX_CLIQUE_STEPS:
                exact[0] = False
                return

    if nodes:
        bk([], nodes, [])
    return sorted(best), exact[0]


def _build_interference_from_ir(
    block_order: list[str],
    succs: Mapping[str, list[str]],
    instrs: Mapping[str, list[dict[str, Any]]],
) -> tuple[set[str], set[tuple[str, str]], list[tuple[str, str]], dict[str, float]]:
    """Build exact instruction-level interference graph, move edges & spill costs from CFG."""
    _, _, _, block_live_out, _ = _compute_block_liveness(block_order, succs, instrs)
    variables: set[str] = set()
    edges: set[tuple[str, str]] = set()
    moves: list[tuple[str, str]] = []
    use_def_counts: dict[str, float] = defaultdict(float)

    for b in block_order:
        live_now: set[str] = set(block_live_out[b])
        variables |= live_now
        for ins in reversed(instrs[b]):
            defs = _instr_defs(ins)
            uses = _instr_uses(ins)
            for v in defs + uses:
                variables.add(v)
                use_def_counts[v] += 1.0
            is_move = ins["op"] == "copy" and len(defs) == 1 and len(uses) == 1 and defs[0] != uses[0]
            if is_move:
                moves.append((defs[0], uses[0]))
            for d in defs:
                for lv in live_now:
                    if lv == d:
                        continue
                    if is_move and lv == uses[0]:
                        continue
                    u, v = (d, lv) if d < lv else (lv, d)
                    edges.add((u, v))
            # Update live_now backward across instruction
            for d in defs:
                live_now.discard(d)
            for u in uses:
                live_now.add(u)

    spill_costs = {v: max(1.0, use_def_counts.get(v, 1.0)) for v in variables}
    return variables, edges, moves, spill_costs


def solve_register_alloc_graph_color(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 4: Exact interference graph + Chaitin-Briggs simplify/coalesce/select k-coloring."""
    k_raw = params.get("k", params.get("num_registers"))
    if k_raw is None:
        raise ValueError("Missing required parameter 'k' (or 'num_registers')")
    k = _as_strict_int(k_raw, "k", min_val=1, max_val=MAX_REG_K)

    raw_reg_names = params.get("register_names")
    if raw_reg_names is not None:
        if not isinstance(raw_reg_names, list) or len(raw_reg_names) != k:
            raise ValueError(f"'register_names' must be a list of length k={k}")
        reg_names = [_as_strict_str(r, f"register_names[{i}]", max_len=32).strip() for i, r in enumerate(raw_reg_names)]
        if len(set(reg_names)) != k:
            raise ValueError("'register_names' must contain unique register names")
    else:
        reg_names = [f"R{i}" for i in range(k)]

    enable_coalescing = _as_strict_bool(params.get("enable_coalescing", True), "enable_coalescing")

    variables: set[str] = set()
    edge_set: set[tuple[str, str]] = set()
    move_list: list[tuple[str, str]] = []
    auto_spill_costs: dict[str, float] = {}
    graph_source = ""

    # Source A: Live intervals
    if "intervals" in params and params["intervals"] is not None:
        graph_source = "live_intervals"
        interval_mode = _as_strict_str(params.get("interval_mode", "half_open"), "interval_mode", max_len=32).strip().lower()
        if interval_mode not in ("half_open", "closed"):
            raise ValueError("'interval_mode' must be 'half_open' or 'closed'")
        raw_intervals = params["intervals"]
        parsed_iv: list[tuple[str, float, float]] = []
        if isinstance(raw_intervals, dict):
            for vname, span in raw_intervals.items():
                vs = _as_strict_str(vname, "intervals.key", max_len=128).strip()
                if isinstance(span, (list, tuple)) and len(span) == 2:
                    st = _as_strict_float(span[0], f"intervals[{vs}][0]")
                    en = _as_strict_float(span[1], f"intervals[{vs}][1]")
                elif isinstance(span, dict):
                    st = _as_strict_float(span.get("start"), f"intervals[{vs}].start")
                    en = _as_strict_float(span.get("end"), f"intervals[{vs}].end")
                    if "spill_cost" in span:
                        auto_spill_costs[vs] = _as_strict_float(span["spill_cost"], f"intervals[{vs}].spill_cost", min_val=0.0)
                else:
                    raise ValueError(f"intervals[{vs}] must be [start, end] or {{start, end}}")
                if en < st:
                    raise ValueError(f"Interval for '{vs}' has end ({en}) < start ({st})")
                variables.add(vs)
                parsed_iv.append((vs, st, en))
        elif isinstance(raw_intervals, list):
            seen_v: set[str] = set()
            for idx, item in enumerate(raw_intervals):
                if not isinstance(item, dict):
                    raise ValueError(f"intervals[{idx}] must be a dict")
                vs = _as_strict_str(item.get("var", item.get("name", "")), f"intervals[{idx}].var", max_len=128).strip()
                if vs in seen_v:
                    raise ValueError(f"Duplicate interval variable '{vs}'")
                seen_v.add(vs)
                st = _as_strict_float(item.get("start"), f"intervals[{idx}].start")
                en = _as_strict_float(item.get("end"), f"intervals[{idx}].end")
                if en < st:
                    raise ValueError(f"Interval for '{vs}' has end ({en}) < start ({st})")
                if "spill_cost" in item:
                    auto_spill_costs[vs] = _as_strict_float(item["spill_cost"], f"intervals[{idx}].spill_cost", min_val=0.0)
                variables.add(vs)
                parsed_iv.append((vs, st, en))
        else:
            raise ValueError("'intervals' must be a dict or list of interval dicts")

        if len(parsed_iv) > MAX_REG_VARS:
            raise ValueError(f"Variable count {len(parsed_iv)} exceeds cap ({MAX_REG_VARS})")
        for i in range(len(parsed_iv)):
            u, s1, e1 = parsed_iv[i]
            for j in range(i + 1, len(parsed_iv)):
                v, s2, e2 = parsed_iv[j]
                if interval_mode == "half_open":
                    overlaps = (s1 < e2 and s2 < e1) or (s1 == e1 and s2 <= s1 < e2) or (s2 == e2 and s1 <= s2 < e1)
                else:
                    overlaps = s1 <= e2 and s2 <= e1
                if overlaps:
                    a, b = (u, v) if u < v else (v, u)
                    edge_set.add((a, b))

    # Source B: CFG blocks or flat instructions
    elif "blocks" in params and params["blocks"] is not None:
        graph_source = "cfg_liveness"
        block_order, _entry, succs, instrs = _parse_cfg_blocks(params)
        variables, edge_set, move_list, auto_spill_costs = _build_interference_from_ir(block_order, succs, instrs)
    elif "instructions" in params and params["instructions"] is not None:
        graph_source = "linear_ir_liveness"
        raw_ins = params["instructions"]
        if not isinstance(raw_ins, list) or not raw_ins:
            raise ValueError("'instructions' must be a non-empty list")
        if len(raw_ins) > MAX_CFG_INSTRS_TOTAL:
            raise ValueError(f"Instruction count exceeds cap ({MAX_CFG_INSTRS_TOTAL})")
        parsed = [_parse_instruction(r, i) for i, r in enumerate(raw_ins)]
        variables, edge_set, move_list, auto_spill_costs = _build_interference_from_ir(["B0"], {"B0": []}, {"B0": parsed})

    # Source C: Explicit interference graph
    elif "interference_edges" in params or "edges" in params or "variables" in params:
        graph_source = "explicit_graph"
        raw_vars = params.get("variables", [])
        if not isinstance(raw_vars, list):
            raise ValueError("'variables' must be a list")
        for v in raw_vars:
            variables.add(_as_strict_str(v, "variables[]", max_len=128).strip())
        raw_edges = params.get("interference_edges", params.get("edges", []))
        if not isinstance(raw_edges, list):
            raise ValueError("'interference_edges' must be a list of [u, v] pairs")
        if len(raw_edges) > MAX_REG_EDGES:
            raise ValueError(f"Edge count {len(raw_edges)} exceeds cap ({MAX_REG_EDGES})")
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                raise ValueError(f"interference_edges[{idx}] must be a 2-element pair [u, v]")
            u = _as_strict_str(e[0], f"edge[{idx}][0]", max_len=128).strip()
            v = _as_strict_str(e[1], f"edge[{idx}][1]", max_len=128).strip()
            if u == v:
                raise ValueError(f"Self-loop interference edge ({u}, {u}) is invalid")
            variables.add(u)
            variables.add(v)
            a, b = (u, v) if u < v else (v, u)
            edge_set.add((a, b))
    else:
        raise ValueError("Provide one of 'intervals', 'blocks', 'instructions', or 'interference_edges'")

    if not variables:
        raise ValueError("No variables present in register allocation problem")
    if len(variables) > MAX_REG_VARS:
        raise ValueError(f"Variable count {len(variables)} exceeds cap ({MAX_REG_VARS})")
    if len(edge_set) > MAX_REG_EDGES:
        raise ValueError(f"Interference edge count {len(edge_set)} exceeds cap ({MAX_REG_EDGES})")

    # Optional explicit move edges
    raw_moves = params.get("move_edges", [])
    if not isinstance(raw_moves, list):
        raise ValueError("'move_edges' must be a list of [u, v] pairs")
    for idx, mv in enumerate(raw_moves):
        if not isinstance(mv, (list, tuple)) or len(mv) != 2:
            raise ValueError(f"move_edges[{idx}] must be a 2-element pair [u, v]")
        u = _as_strict_str(mv[0], f"move_edges[{idx}][0]", max_len=128).strip()
        v = _as_strict_str(mv[1], f"move_edges[{idx}][1]", max_len=128).strip()
        variables.add(u)
        variables.add(v)
        if u != v:
            move_list.append((u, v))

    # Optional spill costs
    spill_costs: dict[str, float] = {v: auto_spill_costs.get(v, 1.0) for v in variables}
    raw_costs = params.get("spill_costs", {})
    if not isinstance(raw_costs, dict):
        raise ValueError("'spill_costs' must be a dict {var: non-negative number}")
    for v_k, c_v in raw_costs.items():
        vs = _as_strict_str(v_k, "spill_costs.key", max_len=128).strip()
        if vs in variables:
            spill_costs[vs] = _as_strict_float(c_v, f"spill_costs[{vs}]", min_val=0.0, max_val=1e12)

    # Optional precolored registers
    precolored: dict[str, int] = {}
    raw_pre = params.get("precolored", {})
    if not isinstance(raw_pre, dict):
        raise ValueError("'precolored' must be a dict {var: reg_index_or_name}")
    for v_k, r_val in raw_pre.items():
        vs = _as_strict_str(v_k, "precolored.key", max_len=128).strip()
        if vs not in variables:
            variables.add(vs)
            spill_costs.setdefault(vs, 1e9)
        if isinstance(r_val, str) and r_val in reg_names:
            precolored[vs] = reg_names.index(r_val)
        else:
            precolored[vs] = _as_strict_int(r_val, f"precolored[{vs}]", min_val=0, max_val=k - 1)

    # Build immutable original adjacency graph
    orig_adj: dict[str, set[str]] = {v: set() for v in variables}
    for u, v in edge_set:
        orig_adj[u].add(v)
        orig_adj[v].add(u)

    # Check precolored conflicts fail-closed
    for u, v in edge_set:
        if u in precolored and v in precolored and precolored[u] == precolored[v]:
            raise ValueError(
                f"Precolored conflict: interfering variables '{u}' and '{v}' "
                f"are both assigned register {reg_names[precolored[u]]}"
            )

    # Compute certified max-clique chromatic lower bound on original interference graph
    max_clique, clique_exact = _find_max_clique(orig_adj)
    chromatic_lower_bound = len(max_clique)

    # --- Chaitin-Briggs Simplify / Coalesce / Potential-Spill / Select ---
    active_nodes: set[str] = set(variables)
    adj: dict[str, set[str]] = {v: set(orig_adj[v]) for v in variables}
    node_cost: dict[str, float] = dict(spill_costs)
    node_precolor: dict[str, int] = dict(precolored)
    members: dict[str, list[str]] = {v: [v] for v in variables}
    alias: dict[str, str] = {}

    def find_rep(x: str) -> str:
        while x in alias:
            x = alias[x]
        return x

    # Deduplicate non-interfering moves
    active_moves: list[tuple[str, str]] = []
    seen_mv: set[tuple[str, str]] = set()
    for u, v in move_list:
        a, b = (u, v) if u < v else (v, u)
        if a != b and (a, b) not in edge_set and (a, b) not in seen_mv:
            seen_mv.add((a, b))
            active_moves.append((a, b))

    def move_related_nodes() -> set[str]:
        mr: set[str] = set()
        for u, v in active_moves:
            ru, rv = find_rep(u), find_rep(v)
            if ru != rv and ru in active_nodes and rv in active_nodes and rv not in adj[ru]:
                mr.add(ru)
                mr.add(rv)
        return mr

    def can_coalesce_briggs_george(u: str, v: str) -> bool:
        # Never coalesce two precolored nodes or interfering nodes
        if u == v or v in adj[u]:
            return False
        if u in node_precolor and v in node_precolor:
            return False
        # If one is precolored, apply George criterion (u = precolored, v = non-precolored)
        if u in node_precolor or v in node_precolor:
            pre_n, var_n = (u, v) if u in node_precolor else (v, u)
            for t in adj[var_n]:
                if t in active_nodes and t not in adj[pre_n] and len(adj[t] & active_nodes) >= k:
                    return False
            return True
        # Briggs conservative criterion: combined node has < k neighbors of significant degree (>= k)
        combined_nbrs = (adj[u] | adj[v]) & active_nodes
        combined_nbrs.discard(u)
        combined_nbrs.discard(v)
        sig_count = 0
        for t in combined_nbrs:
            # Degree of t after merging u and v: if t was adjacent to BOTH u and v, degree drops by 1!
            deg_after = len(adj[t] & active_nodes) - (1 if (u in adj[t] and v in adj[t]) else 0)
            if deg_after >= k:
                sig_count += 1
        return sig_count < k

    select_stack: list[tuple[str, str]] = []  # (node, reason: 'simplify' | 'potential_spill')
    coalesced_pairs: list[dict[str, str]] = []
    potential_spill_decisions: list[dict[str, Any]] = []

    while True:
        non_pre = [v for v in active_nodes if v not in node_precolor]
        if not non_pre:
            break

        # 1. Simplify non-move-related low-degree (< k) nodes first
        mr_set = move_related_nodes() if enable_coalescing else set()
        low_non_move = sorted(v for v in non_pre if v not in mr_set and len(adj[v] & active_nodes) < k)
        if low_non_move:
            v = low_non_move[0]
            active_nodes.remove(v)
            select_stack.append((v, "simplify"))
            continue

        # 2. Conservative Briggs/George Coalesce pass
        coalesced_one = False
        if enable_coalescing and active_moves:
            new_moves: list[tuple[str, str]] = []
            for u_raw, v_raw in active_moves:
                ru, rv = find_rep(u_raw), find_rep(v_raw)
                if ru == rv or ru not in active_nodes or rv not in active_nodes or rv in adj[ru]:
                    continue
                if not coalesced_one and can_coalesce_briggs_george(ru, rv):
                    # Keep precolored node (or lexicographically smaller) as representative
                    if rv in node_precolor or (ru not in node_precolor and rv < ru):
                        keep, drop = rv, ru
                    else:
                        keep, drop = ru, rv
                    # Merge drop into keep
                    for nbr in list(adj[drop]):
                        adj[nbr].discard(drop)
                        if nbr != keep:
                            adj[nbr].add(keep)
                            adj[keep].add(nbr)
                    adj[keep].discard(keep)
                    active_nodes.discard(drop)
                    alias[drop] = keep
                    members[keep].extend(members[drop])
                    node_cost[keep] = node_cost[keep] + node_cost[drop]
                    coalesced_pairs.append({"kept": keep, "merged": drop, "orig_move": f"{u_raw}<->{v_raw}"})
                    coalesced_one = True
                else:
                    new_moves.append((ru, rv))
            active_moves = new_moves
            if coalesced_one:
                continue

        # 3. Freeze: simplify any remaining low-degree (< k) move-related node
        low_any = sorted(v for v in non_pre if len(adj[v] & active_nodes) < k)
        if low_any:
            v = low_any[0]
            active_nodes.remove(v)
            select_stack.append((v, "simplify"))
            continue

        # 4. Potential Spill: choose node minimizing exact spill_cost / degree
        best_v = min(
            non_pre,
            key=lambda v: (node_cost[v] / max(1, len(adj[v] & active_nodes)), v),
        )
        deg_v = len(adj[best_v] & active_nodes)
        potential_spill_decisions.append({
            "node": best_v,
            "members": sorted(members[best_v]),
            "spill_cost": round(node_cost[best_v], 6),
            "degree": deg_v,
            "cost_per_degree": round(node_cost[best_v] / max(1, deg_v), 6),
        })
        active_nodes.remove(best_v)
        select_stack.append((best_v, "potential_spill"))

    # --- Select Phase (LIFO optimistic coloring) ---
    rep_color: dict[str, int] = dict(node_precolor)
    spilled_reps: list[str] = []
    optimistic_saves: list[str] = []

    while select_stack:
        v, reason = select_stack.pop()
        used_colors = {rep_color[nbr] for nbr in adj[v] if nbr in rep_color}
        chosen: int | None = None
        for c in range(k):
            if c not in used_colors:
                chosen = c
                break
        if chosen is not None:
            rep_color[v] = chosen
            if reason == "potential_spill":
                optimistic_saves.extend(sorted(members[v]))
        else:
            spilled_reps.append(v)

    # Expand coalesced representatives back to all original variables
    register_assignments: dict[str, int] = {}
    register_names_map: dict[str, str] = {}
    spilled_variables: list[str] = []

    for rep, c_idx in rep_color.items():
        for orig_v in members[rep]:
            register_assignments[orig_v] = c_idx
            register_names_map[orig_v] = reg_names[c_idx]
    for rep in spilled_reps:
        for orig_v in members[rep]:
            spilled_variables.append(orig_v)
    spilled_variables.sort()

    # Zero-trust independent verification of coloring & coalescing
    coloring_verified = True
    for u, v in edge_set:
        if u in register_assignments and v in register_assignments:
            if register_assignments[u] == register_assignments[v]:
                coloring_verified = False
                break
    for v, c_idx in register_assignments.items():
        if not (0 <= c_idx < k):
            coloring_verified = False
            break
    if set(register_assignments.keys()) | set(spilled_variables) != variables:
        coloring_verified = False
    if set(register_assignments.keys()) & set(spilled_variables):
        coloring_verified = False

    total_spill_cost = round(sum(spill_costs[v] for v in spilled_variables), 6)
    regs_used = len(set(register_assignments.values()))

    return _attach_receipt({
        "ok": True,
        "mode": "register_alloc_graph_color",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "k": k,
        "register_names": reg_names,
        "graph_source": graph_source,
        "num_variables": len(variables),
        "num_interference_edges": len(edge_set),
        "chromatic_lower_bound": chromatic_lower_bound,
        "max_clique_witness": max_clique,
        "max_clique_exact": clique_exact,
        "spilling_mathematically_unavoidable": k < chromatic_lower_bound,
        "register_assignments": {v: register_assignments[v] for v in sorted(register_assignments)},
        "register_names_map": {v: register_names_map[v] for v in sorted(register_names_map)},
        "registers_used": regs_used,
        "spilled_variables": spilled_variables,
        "num_spills": len(spilled_variables),
        "total_spill_cost": total_spill_cost,
        "coalesced_pairs": coalesced_pairs,
        "potential_spill_decisions": potential_spill_decisions,
        "optimistic_saves": sorted(optimistic_saves),
        "interference_degrees": {v: len(orig_adj[v]) for v in sorted(variables)},
        "coloring_verified": coloring_verified,
    })


# ===========================================================================
# MODE 5: `instruction_schedule_dag`
# ===========================================================================
_DEFAULT_OP_LATENCIES: dict[str, int] = {
    "nop": 1,
    "mov": 1,
    "copy": 1,
    "const": 1,
    "add": 1,
    "sub": 1,
    "and": 1,
    "or": 1,
    "xor": 1,
    "shl": 1,
    "shr": 1,
    "cmp": 1,
    "eq": 1,
    "ne": 1,
    "lt": 1,
    "le": 1,
    "gt": 1,
    "ge": 1,
    "neg": 1,
    "not": 1,
    "select": 1,
    "br": 1,
    "jmp": 1,
    "ret": 1,
    "store": 1,
    "st": 1,
    "mul": 3,
    "imul": 3,
    "fadd": 3,
    "fsub": 3,
    "fmul": 4,
    "fma": 4,
    "load": 4,
    "ld": 4,
    "div": 12,
    "fdiv": 12,
    "sqrt": 14,
}

_DEFAULT_OP_UNITS: dict[str, str] = {
    "load": "MEM",
    "ld": "MEM",
    "store": "MEM",
    "st": "MEM",
    "mul": "MUL",
    "imul": "MUL",
    "div": "MUL",
    "fadd": "FP",
    "fsub": "FP",
    "fmul": "FP",
    "fma": "FP",
    "fdiv": "FP",
    "sqrt": "FP",
}


def _bellman_ford_negative_cycle(
    n: int,
    edges: list[tuple[int, int, int, int]],
    ii_cand: int,
) -> tuple[bool, list[tuple[int, int, int, int]] | None]:
    """Check if loop graph has a negative cycle under w(e) = ii_cand * dist(e) - lat(e).

    Returns (has_neg_cycle, cycle_edges_witness).
    """
    dist = [0] * n
    pred_node = [-1] * n
    pred_edge: list[tuple[int, int, int, int] | None] = [None] * n

    last_relaxed = -1
    for it in range(n):
        last_relaxed = -1
        for e in edges:
            u, v, lat, dep_d = e
            w = ii_cand * dep_d - lat
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                pred_node[v] = u
                pred_edge[v] = e
                last_relaxed = v
        if last_relaxed == -1:
            return False, None

    if last_relaxed == -1:
        return False, None

    # Walk back n steps to guarantee landing on the negative cycle
    cur = last_relaxed
    for _ in range(n):
        cur = pred_node[cur]
        if cur == -1:
            return True, None

    # Extract exact simple cycle edges
    cycle_edges: list[tuple[int, int, int, int]] = []
    start = cur
    visited_guard = 0
    while visited_guard <= n:
        visited_guard += 1
        pe = pred_edge[cur]
        if pe is None:
            break
        cycle_edges.append(pe)
        cur = pe[0]
        if cur == start:
            break
    cycle_edges.reverse()
    return True, cycle_edges


def solve_instruction_schedule_dag(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 5: Exact RAW/WAR/WAW DAG, ASAP/ALAP slack, list scheduling & software-pipelining MII."""
    raw_instrs = params.get("instructions")
    if not isinstance(raw_instrs, list) or not raw_instrs:
        raise ValueError("Missing or empty required list 'instructions'")
    if len(raw_instrs) > MAX_SCHED_INSTRS:
        raise ValueError(f"Instruction count {len(raw_instrs)} exceeds cap ({MAX_SCHED_INSTRS})")

    issue_width = _as_strict_int(params.get("issue_width", 2), "issue_width", min_val=1, max_val=MAX_SCHED_ISSUE_WIDTH)
    war_latency = _as_strict_int(params.get("war_latency", 0), "war_latency", min_val=0, max_val=MAX_SCHED_LATENCY)
    waw_latency = _as_strict_int(params.get("waw_latency", 1), "waw_latency", min_val=0, max_val=MAX_SCHED_LATENCY)

    priority_heuristic = _as_strict_str(
        params.get("priority_heuristic", "critical_path"),
        "priority_heuristic",
        max_len=32,
    ).strip().lower()
    if priority_heuristic not in ("critical_path", "slack", "asap"):
        raise ValueError("'priority_heuristic' must be 'critical_path', 'slack', or 'asap'")

    # Optional custom opcode latencies
    op_latencies = dict(_DEFAULT_OP_LATENCIES)
    raw_lat_map = params.get("op_latencies", {})
    if not isinstance(raw_lat_map, dict):
        raise ValueError("'op_latencies' must be a dict {op: int_latency}")
    for k_op, l_v in raw_lat_map.items():
        op_latencies[_as_strict_str(k_op, "op_latencies.key", max_len=64).strip().lower()] = _as_strict_int(
            l_v, f"op_latencies[{k_op}]", min_val=1, max_val=MAX_SCHED_LATENCY
        )

    # Optional per-unit resource capacities
    resource_units: dict[str, int] = {}
    raw_units = params.get("resource_units", {})
    if not isinstance(raw_units, dict):
        raise ValueError("'resource_units' must be a dict {unit_name: capacity}")
    for u_name, cap in raw_units.items():
        resource_units[_as_strict_str(u_name, "resource_units.key", max_len=64).strip()] = _as_strict_int(
            cap, f"resource_units[{u_name}]", min_val=1, max_val=MAX_SCHED_ISSUE_WIDTH
        )

    # Parse instructions
    nodes: list[dict[str, Any]] = []
    id_to_idx: dict[str, int] = {}
    for idx, raw_i in enumerate(raw_instrs):
        if isinstance(raw_i, str):
            p = _parse_instruction(raw_i, idx)
            iid = f"I{idx}"
            op = p["op"]
            defs = _instr_defs(p)
            uses = _instr_uses(p)
            lat = op_latencies.get(op, 1)
            unit = _DEFAULT_OP_UNITS.get(op, "ALU")
            mem_region: str | None = "__mem__" if op in ("load", "ld", "store", "st") else None
        elif isinstance(raw_i, dict):
            iid = _as_strict_str(raw_i.get("id", f"I{idx}"), f"instructions[{idx}].id", max_len=64).strip()
            op = _as_strict_str(raw_i.get("op", "add"), f"instructions[{idx}].op", max_len=64).strip().lower()
            defs = []
            if raw_i.get("dst") is not None:
                defs.append(_as_strict_str(raw_i["dst"], f"instructions[{idx}].dst", max_len=128).strip())
            if raw_i.get("def") is not None:
                d2 = _as_strict_str(raw_i["def"], f"instructions[{idx}].def", max_len=128).strip()
                if d2 not in defs:
                    defs.append(d2)
            if raw_i.get("defs") is not None:
                if not isinstance(raw_i["defs"], list):
                    raise ValueError(f"instructions[{idx}].defs must be a list")
                for d_item in raw_i["defs"]:
                    ds = _as_strict_str(d_item, f"instructions[{idx}].defs[]", max_len=128).strip()
                    if ds not in defs:
                        defs.append(ds)
            uses = []
            raw_u = raw_i.get("uses", raw_i.get("args", []))
            if not isinstance(raw_u, list):
                raise ValueError(f"instructions[{idx}].args/uses must be a list")
            for u_item in raw_u:
                if isinstance(u_item, str) and _is_var_name(u_item.strip()):
                    us = u_item.strip()
                    if us not in uses:
                        uses.append(us)
                elif not isinstance(u_item, (int, str)) or isinstance(u_item, bool):
                    raise ValueError(f"instructions[{idx}] invalid operand {u_item!r}")
            lat = _as_strict_int(
                raw_i.get("latency", op_latencies.get(op, 1)),
                f"instructions[{idx}].latency",
                min_val=1,
                max_val=MAX_SCHED_LATENCY,
            )
            unit = _as_strict_str(
                raw_i.get("unit", raw_i.get("resource", _DEFAULT_OP_UNITS.get(op, "ALU"))),
                f"instructions[{idx}].unit",
                max_len=64,
            ).strip()
            if "mem_region" in raw_i and raw_i["mem_region"] is not None:
                mem_region = _as_strict_str(raw_i["mem_region"], f"instructions[{idx}].mem_region", max_len=64).strip()
            elif op in ("load", "ld", "store", "st"):
                mem_region = "__mem__"
            else:
                mem_region = None
        else:
            raise ValueError(f"instructions[{idx}] must be a dict or string")

        if iid in id_to_idx:
            raise ValueError(f"Duplicate instruction id '{iid}'")
        id_to_idx[iid] = idx
        nodes.append({
            "index": idx,
            "id": iid,
            "op": op,
            "defs": defs,
            "uses": uses,
            "latency": lat,
            "unit": unit,
            "mem_region": mem_region,
        })

    n = len(nodes)
    # Check that every instruction's unit exists if resource_units specified (or default unconstrained if unit not in map)
    for nd in nodes:
        if resource_units and nd["unit"] in resource_units and resource_units[nd["unit"]] <= 0:
            raise ValueError(f"Resource unit '{nd['unit']}' has zero capacity")

    # 1. Exact RAW / WAR / WAW Dependence DAG Construction (register + memory region)
    # Map (u, v) -> {"latency": max_lat, "kinds": set()}
    dag_edge_map: dict[tuple[int, int], dict[str, Any]] = {}

    def add_dag_edge(u: int, v: int, lat: int, kind: str, var: str) -> None:
        if u == v:
            return
        rec = dag_edge_map.get((u, v))
        if rec is None:
            dag_edge_map[(u, v)] = {"latency": lat, "kinds": {kind}, "vars": {var}}
        else:
            rec["latency"] = max(rec["latency"], lat)
            rec["kinds"].add(kind)
            rec["vars"].add(var)

    last_def: dict[str, int] = {}
    reads_since_def: dict[str, list[int]] = defaultdict(list)

    for i, nd in enumerate(nodes):
        eff_uses = list(nd["uses"])
        eff_defs = list(nd["defs"])
        if nd["mem_region"] is not None:
            mkey = f"@mem:{nd['mem_region']}"
            if nd["op"] in ("load", "ld"):
                eff_uses.append(mkey)
            elif nd["op"] in ("store", "st"):
                eff_defs.append(mkey)

        # Process reads first (RAW)
        for u_var in eff_uses:
            if u_var in last_def:
                prod = last_def[u_var]
                add_dag_edge(prod, i, nodes[prod]["latency"], "RAW", u_var)
            reads_since_def[u_var].append(i)

        # Process writes (WAR, WAW)
        for d_var in eff_defs:
            for r_idx in reads_since_def.get(d_var, []):
                if r_idx != i:
                    add_dag_edge(r_idx, i, war_latency, "WAR", d_var)
            if d_var in last_def and last_def[d_var] != i:
                add_dag_edge(last_def[d_var], i, waw_latency, "WAW", d_var)
            last_def[d_var] = i
            reads_since_def[d_var] = []

    # Merge any user-supplied explicit intra-iteration DAG edges
    raw_explicit = params.get("explicit_edges", [])
    if not isinstance(raw_explicit, list):
        raise ValueError("'explicit_edges' must be a list of edge dicts")
    if len(raw_explicit) > MAX_SCHED_LOOPS_EDGES:
        raise ValueError(f"explicit_edges length exceeds cap ({MAX_SCHED_LOOPS_EDGES})")
    for idx, e_obj in enumerate(raw_explicit):
        if not isinstance(e_obj, dict):
            raise ValueError(f"explicit_edges[{idx}] must be a dict")
        src_id = _as_strict_str(e_obj.get("src", ""), f"explicit_edges[{idx}].src", max_len=64).strip()
        dst_id = _as_strict_str(e_obj.get("dst", ""), f"explicit_edges[{idx}].dst", max_len=64).strip()
        if src_id not in id_to_idx or dst_id not in id_to_idx:
            raise ValueError(f"explicit_edges[{idx}] references unknown instruction id '{src_id}' or '{dst_id}'")
        u = id_to_idx[src_id]
        v = id_to_idx[dst_id]
        if u == v:
            raise ValueError(f"Intra-iteration explicit edge cannot be a self-loop on '{src_id}'")
        lat = _as_strict_int(e_obj.get("latency", nodes[u]["latency"]), f"explicit_edges[{idx}].latency", min_val=0, max_val=MAX_SCHED_LATENCY)
        kind = _as_strict_str(e_obj.get("kind", "RAW"), f"explicit_edges[{idx}].kind", max_len=16).strip().upper()
        add_dag_edge(u, v, lat, kind, "explicit")

    # Build adjacency + Kahn's topological sort (fail closed on intra-iteration cycle!)
    out_edges: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    in_edges: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    indeg = [0] * n
    dag_edges_list: list[dict[str, Any]] = []
    dep_kind_counts: dict[str, int] = {"RAW": 0, "WAR": 0, "WAW": 0}

    for (u, v), rec in sorted(dag_edge_map.items()):
        lat = rec["latency"]
        out_edges[u].append((v, lat))
        in_edges[v].append((u, lat))
        indeg[v] += 1
        kinds_sorted = sorted(rec["kinds"])
        for k_s in kinds_sorted:
            if k_s in dep_kind_counts:
                dep_kind_counts[k_s] += 1
        dag_edges_list.append({
            "src": nodes[u]["id"],
            "dst": nodes[v]["id"],
            "latency": lat,
            "kinds": kinds_sorted,
            "vars": sorted(rec["vars"]),
        })

    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    indeg_tmp = list(indeg)
    while q:
        u = q.popleft()
        topo.append(u)
        for v, _lat in out_edges[u]:
            indeg_tmp[v] -= 1
            if indeg_tmp[v] == 0:
                q.append(v)
    if len(topo) != n:
        raise ValueError("Intra-iteration dependence graph contains a cycle (not a valid DAG); use 'loop_carried_dependences' for distance >= 1 recurrences")

    # 2. Exact ASAP / ALAP / Slack & Critical Path Lower Bound
    asap = [0] * n
    for v in topo:
        if in_edges[v]:
            asap[v] = max(asap[u] + lat for u, lat in in_edges[v])

    cp_makespan = max(asap[v] + nodes[v]["latency"] for v in range(n))
    alap = [cp_makespan - nodes[v]["latency"] for v in range(n)]
    for u in reversed(topo):
        if out_edges[u]:
            alap[u] = min(alap[u], min(alap[v] - lat for v, lat in out_edges[u]))

    slack = [alap[v] - asap[v] for v in range(n)]
    critical_indices = [v for v in topo if slack[v] == 0]

    # Reconstruct one exact critical path chain from a slack=0 root to a slack=0 finish sink
    crit_path_ids: list[str] = []
    if critical_indices:
        # Find starting critical node with asap == 0 that can reach a finish sink asap[s]+lat[s] == cp_makespan
        can_reach_sink = [False] * n
        next_crit: list[int | None] = [None] * n
        for u in reversed(topo):
            if slack[u] != 0:
                continue
            if asap[u] + nodes[u]["latency"] == cp_makespan:
                can_reach_sink[u] = True
            for v, lat in out_edges[u]:
                if slack[v] == 0 and can_reach_sink[v] and asap[u] + lat == asap[v]:
                    can_reach_sink[u] = True
                    next_crit[u] = v
                    break
        start_cands = [u for u in critical_indices if asap[u] == 0 and can_reach_sink[u]]
        cur_c: int | None = start_cands[0] if start_cands else critical_indices[0]
        while cur_c is not None:
            crit_path_ids.append(nodes[cur_c]["id"])
            cur_c = next_crit[cur_c]

    # 3. Resource-Constrained List Scheduling (handles latency-0 WAR edges cleanly!)
    issued_at: dict[int, int] = {}
    remaining = set(range(n))
    schedule_by_cycle: dict[int, list[str]] = {}
    cycle = 0
    max_cycle_cap = n * (MAX_SCHED_LATENCY + 1) + 64

    def sched_priority(v: int) -> tuple[Any, ...]:
        if priority_heuristic == "slack":
            return (slack[v], alap[v], asap[v], v)
        if priority_heuristic == "asap":
            return (asap[v], slack[v], v)
        # Default 'critical_path': earliest ALAP (= largest critical-path height) first!
        return (alap[v], slack[v], -nodes[v]["latency"], v)

    while remaining and cycle <= max_cycle_cap:
        issued_this_cycle: list[int] = []
        unit_used: dict[str, int] = defaultdict(int)
        # Loop within cycle to pick up newly ready latency-0 successors while issue slots remain
        while len(issued_this_cycle) < issue_width:
            ready = [
                v for v in remaining
                if all(u in issued_at and issued_at[u] + lat <= cycle for u, lat in in_edges[v])
                and (
                    nodes[v]["unit"] not in resource_units
                    or unit_used[nodes[v]["unit"]] < resource_units[nodes[v]["unit"]]
                )
            ]
            if not ready:
                break
            ready.sort(key=sched_priority)
            pick = ready[0]
            issued_at[pick] = cycle
            remaining.remove(pick)
            issued_this_cycle.append(pick)
            unit_used[nodes[pick]["unit"]] += 1

        if issued_this_cycle:
            schedule_by_cycle[cycle] = [nodes[i]["id"] for i in issued_this_cycle]
        cycle += 1

    if remaining:
        raise ValueError("List scheduler exceeded maximum cycle cap")

    scheduled_makespan = max(issued_at[i] + nodes[i]["latency"] for i in range(n))
    last_issue_cycle = max(issued_at.values())

    # Zero-trust schedule verification
    schedule_verified = len(issued_at) == n
    if schedule_verified:
        for (u, v), rec in dag_edge_map.items():
            if issued_at[v] < issued_at[u] + rec["latency"]:
                schedule_verified = False
                break
    if schedule_verified:
        for cyc, ids_at_c in schedule_by_cycle.items():
            if len(ids_at_c) > issue_width:
                schedule_verified = False
                break
            u_cnt: dict[str, int] = defaultdict(int)
            for iid in ids_at_c:
                u_name = nodes[id_to_idx[iid]]["unit"]
                u_cnt[u_name] += 1
                if u_name in resource_units and u_cnt[u_name] > resource_units[u_name]:
                    schedule_verified = False
                    break

    # 4. Exact Software-Pipelining Minimum Initiation Interval (ResMII, RecMII, MII)
    res_breakdown: dict[str, dict[str, Any]] = {
        "issue_width": {
            "ops": n,
            "capacity": issue_width,
            "res_mii": math.ceil(n / issue_width),
        }
    }
    res_mii = math.ceil(n / issue_width)
    unit_op_counts: dict[str, int] = defaultdict(int)
    for nd in nodes:
        unit_op_counts[nd["unit"]] += 1
    for u_name, cap in sorted(resource_units.items()):
        cnt = unit_op_counts.get(u_name, 0)
        u_mii = math.ceil(cnt / cap) if cnt > 0 else 0
        res_breakdown[u_name] = {"ops": cnt, "capacity": cap, "res_mii": u_mii}
        res_mii = max(res_mii, u_mii)

    # Build full loop dependence graph (intra-iteration distance=0 + loop-carried distance>=1)
    loop_edges: list[tuple[int, int, int, int]] = []  # (u, v, latency, distance)
    for (u, v), rec in dag_edge_map.items():
        loop_edges.append((u, v, rec["latency"], 0))

    raw_lc = params.get("loop_carried_dependences", [])
    if not isinstance(raw_lc, list):
        raise ValueError("'loop_carried_dependences' must be a list of recurrence dicts")
    if len(raw_lc) > MAX_SCHED_LOOPS_EDGES:
        raise ValueError(f"loop_carried_dependences count exceeds cap ({MAX_SCHED_LOOPS_EDGES})")

    lc_parsed: list[dict[str, Any]] = []
    for idx, lc in enumerate(raw_lc):
        if not isinstance(lc, dict):
            raise ValueError(f"loop_carried_dependences[{idx}] must be a dict")
        src_id = _as_strict_str(lc.get("src", ""), f"loop_carried[{idx}].src", max_len=64).strip()
        dst_id = _as_strict_str(lc.get("dst", ""), f"loop_carried[{idx}].dst", max_len=64).strip()
        if src_id not in id_to_idx or dst_id not in id_to_idx:
            raise ValueError(f"loop_carried[{idx}] references unknown instruction '{src_id}' or '{dst_id}'")
        u = id_to_idx[src_id]
        v = id_to_idx[dst_id]
        lat = _as_strict_int(lc.get("latency", nodes[u]["latency"]), f"loop_carried[{idx}].latency", min_val=0, max_val=MAX_SCHED_LATENCY)
        dep_d = _as_strict_int(lc.get("distance", 1), f"loop_carried[{idx}].distance", min_val=1, max_val=1024)
        kind = _as_strict_str(lc.get("kind", "RAW"), f"loop_carried[{idx}].kind", max_len=16).strip().upper()
        loop_edges.append((u, v, lat, dep_d))
        lc_parsed.append({"src": src_id, "dst": dst_id, "latency": lat, "distance": dep_d, "kind": kind})

    # Exact Lawler / Bellman-Ford Binary Search for RecMII
    rec_mii = 0
    critical_recurrence_cycle: list[dict[str, Any]] | None = None
    has_pos_cycle, zero_witness = _bellman_ford_negative_cycle(n, loop_edges, 0)
    if has_pos_cycle:
        lo = 1
        hi = max(1, sum(e[2] for e in loop_edges))
        while lo < hi:
            mid = (lo + hi) // 2
            neg, _ = _bellman_ford_negative_cycle(n, loop_edges, mid)
            if neg:
                lo = mid + 1
            else:
                hi = mid
        rec_mii = lo
        # Extract exact witness cycle at II = rec_mii - 1
        _, wit_edges = _bellman_ford_negative_cycle(n, loop_edges, rec_mii - 1)
        if wit_edges:
            critical_recurrence_cycle = [
                {
                    "src": nodes[u]["id"],
                    "dst": nodes[v]["id"],
                    "latency": lat,
                    "distance": dep_d,
                }
                for (u, v, lat, dep_d) in wit_edges
            ]

    mii = max(res_mii, rec_mii)
    if rec_mii > res_mii:
        swp_bottleneck = "recurrence_bound"
    elif res_mii > rec_mii:
        swp_bottleneck = "resource_bound"
    else:
        swp_bottleneck = "balanced"

    # Attempt greedy modulo reservation schedule check starting at II = MII (up to MII + 4)
    modulo_ii_achieved: int | None = None
    modulo_stages: int | None = None
    for cand_ii in range(mii, mii + 5):
        # Simple priority-ordered modulo placement respecting loop_edges (via ASAP-like offsets) & MRT
        mrt_total = [0] * cand_ii
        mrt_unit: dict[str, list[int]] = {u_name: [0] * cand_ii for u_name in resource_units}
        mod_time: dict[int, int] = {}
        ok_mod = True
        for v in topo:
            min_t = 0
            for u, lat in in_edges[v]:
                min_t = max(min_t, mod_time[u] + lat)
            placed = False
            for t in range(min_t, min_t + cand_ii):
                slot = t % cand_ii
                u_name = nodes[v]["unit"]
                if mrt_total[slot] >= issue_width:
                    continue
                if u_name in mrt_unit and mrt_unit[u_name][slot] >= resource_units[u_name]:
                    continue
                # Check already-placed recurrence constraints
                rec_ok = True
                for eu, ev, elat, edist in loop_edges:
                    if edist == 0:
                        continue
                    if ev == v and eu in mod_time and t < mod_time[eu] + elat - cand_ii * edist:
                        rec_ok = False
                        break
                    if eu == v and ev in mod_time and mod_time[ev] < t + elat - cand_ii * edist:
                        rec_ok = False
                        break
                if not rec_ok:
                    continue
                mod_time[v] = t
                mrt_total[slot] += 1
                if u_name in mrt_unit:
                    mrt_unit[u_name][slot] += 1
                placed = True
                break
            if not placed:
                ok_mod = False
                break
        if ok_mod:
            # Verify ALL loop-carried edges
            if all(mod_time[ev] + cand_ii * edist >= mod_time[eu] + elat for eu, ev, elat, edist in loop_edges):
                modulo_ii_achieved = cand_ii
                mod_span = max(mod_time[i] + nodes[i]["latency"] for i in range(n))
                modulo_stages = math.ceil(mod_span / cand_ii)
                break

    per_instruction_report = [
        {
            "id": nodes[i]["id"],
            "op": nodes[i]["op"],
            "latency": nodes[i]["latency"],
            "unit": nodes[i]["unit"],
            "asap": asap[i],
            "alap": alap[i],
            "slack": slack[i],
            "is_critical": slack[i] == 0,
            "scheduled_cycle": issued_at[i],
            "completion_cycle": issued_at[i] + nodes[i]["latency"],
        }
        for i in range(n)
    ]

    return _attach_receipt({
        "ok": True,
        "mode": "instruction_schedule_dag",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "instruction_count": n,
        "issue_width": issue_width,
        "resource_units": resource_units,
        "dag_edges": dag_edges_list,
        "dag_edge_count": len(dag_edges_list),
        "dependence_counts": dep_kind_counts,
        "critical_path_lower_bound": cp_makespan,
        "critical_nodes": [nodes[i]["id"] for i in critical_indices],
        "critical_path": crit_path_ids,
        "asap": {nodes[i]["id"]: asap[i] for i in range(n)},
        "alap": {nodes[i]["id"]: alap[i] for i in range(n)},
        "slack": {nodes[i]["id"]: slack[i] for i in range(n)},
        "list_schedule": {
            "priority_heuristic": priority_heuristic,
            "scheduled_makespan": scheduled_makespan,
            "last_issue_cycle": last_issue_cycle,
            "overhead_over_critical_path": scheduled_makespan - cp_makespan,
            "ipc": round(n / scheduled_makespan, 6),
            "issue_cycle_by_id": {nodes[i]["id"]: issued_at[i] for i in range(n)},
            "schedule_by_cycle": {str(c): ids for c, ids in sorted(schedule_by_cycle.items())},
            "schedule_verified": schedule_verified,
        },
        "software_pipelining": {
            "res_mii": res_mii,
            "rec_mii": rec_mii,
            "mii": mii,
            "bottleneck": swp_bottleneck,
            "resource_mii_breakdown": res_breakdown,
            "loop_carried_dependences": lc_parsed,
            "critical_recurrence_cycle": critical_recurrence_cycle,
            "modulo_ii_achieved": modulo_ii_achieved,
            "modulo_pipeline_stages": modulo_stages,
        },
        "instructions": per_instruction_report,
    })


# ===========================================================================
# Unified Fail-Closed Dispatchers & CLI
# ===========================================================================
_MODE_ALIASES: dict[str, str] = {
    "ssa_cfg_dominance": "ssa_cfg_dominance",
    "ssa": "ssa_cfg_dominance",
    "cfg_dominance": "ssa_cfg_dominance",
    "ir_optimize_and_verify": "ir_optimize_and_verify",
    "ir_opt": "ir_optimize_and_verify",
    "optimize_ir": "ir_optimize_and_verify",
    "polyhedral_loop_dependence": "polyhedral_loop_dependence",
    "polyhedral": "polyhedral_loop_dependence",
    "loop_dependence": "polyhedral_loop_dependence",
    "register_alloc_graph_color": "register_alloc_graph_color",
    "regalloc": "register_alloc_graph_color",
    "graph_color": "register_alloc_graph_color",
    "instruction_schedule_dag": "instruction_schedule_dag",
    "schedule": "instruction_schedule_dag",
    "dag_schedule": "instruction_schedule_dag",
}


def tool_compiler_ir_and_polyhedral_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed (mode, params) dispatcher returning guaranteed finite JSON-safe results."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "mode must be a non-empty string"}
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}

        _validate_input_tree(params)

        canonical_mode = _MODE_ALIASES.get(mode.strip().lower())
        if canonical_mode is None:
            return {
                "ok": False,
                "error": (
                    f"Unknown compiler_ir_and_polyhedral_oracle mode '{mode}'; expected one of: "
                    + ", ".join(SUPPORTED_MODES)
                ),
            }

        if canonical_mode == "ssa_cfg_dominance":
            res = solve_ssa_cfg_dominance(params)
        elif canonical_mode == "ir_optimize_and_verify":
            res = solve_ir_optimize_and_verify(params)
        elif canonical_mode == "polyhedral_loop_dependence":
            res = solve_polyhedral_loop_dependence(params)
        elif canonical_mode == "register_alloc_graph_color":
            res = solve_register_alloc_graph_color(params)
        else:
            res = solve_instruction_schedule_dag(params)

        safe = _to_json_safe(res)
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_compiler_ir_and_polyhedral_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="replace")) > MAX_JSON_PAYLOAD_BYTES:
                return {"ok": False, "error": "JSON arguments payload exceeds maximum allowed size"}
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        _validate_input_tree(payload)

        mode = payload.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "Missing or invalid required argument 'mode' (must be non-empty string)"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="replace")) > MAX_JSON_PAYLOAD_BYTES:
                    return {"ok": False, "error": "'params' JSON string exceeds maximum allowed size"}
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        result = tool_compiler_ir_and_polyhedral_oracle(mode, params)
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


run_tool = run_compiler_ir_and_polyhedral_oracle


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compiler_ir_and_polyhedral_oracle",
        description="Wave 13 Tool #42: Deterministic Compiler IR, SSA, RegAlloc & Polyhedral Loop Verifier",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print OpenAI function-calling tool schema as JSON")
    p_run = sub.add_parser("run", help="Run a mode with JSON params")
    p_run.add_argument("--mode", required=True, choices=list(SUPPORTED_MODES))
    p_run.add_argument("--params-json", required=True, help="JSON object of mode parameters")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.command == "schema":
        print(json.dumps(OPENAI_COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0
    if ns.command == "run":
        res = run_compiler_ir_and_polyhedral_oracle({"mode": ns.mode, "params": ns.params_json})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1
    return 2


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "SUPPORTED_MODES",
    "OPENAI_COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA",
    "COMPILER_IR_AND_POLYHEDRAL_ORACLE_TOOL_SCHEMA",
    "COMPILER_IR_POLYHEDRAL_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "solve_ssa_cfg_dominance",
    "solve_ir_optimize_and_verify",
    "solve_polyhedral_loop_dependence",
    "solve_register_alloc_graph_color",
    "solve_instruction_schedule_dag",
    "tool_compiler_ir_and_polyhedral_oracle",
    "run_compiler_ir_and_polyhedral_oracle",
    "run_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
