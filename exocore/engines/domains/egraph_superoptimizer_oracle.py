#!/usr/bin/env python3
"""Tool #49: Deterministic E-Graph Equality Saturation & Compiler/Algebraic Superoptimizer Oracle.

100% deterministic, zero-fabrication `egg`-style E-Graph Equality Saturation engine built
strictly on the Python standard library (ZERO third-party dependencies, ZERO eval/exec/compile/
__import__, ZERO subprocess/shell=True, strict node/e-class/iteration/match caps so saturation
always terminates fast even under associative-commutative blowup, guaranteed strict-finite JSON
via `json.dumps(..., allow_nan=False)` on EVERY return path).

Core Engine (authentic `egg` POPL 2021 architecture):
  - Iterative path-compressing Union-Find (`UnionFind`)
  - Canonical hashconsed E-Nodes & E-Classes (`ENode`, `EClass`, `EGraph`)
  - Deferred congruence-closure `rebuild()` loop with invariant verification
  - Constant-folding E-Class Analysis (`EClassData`)
  - Non-linear E-Matching (`ematch`) + guarded & dynamic-applier rewrite rules
  - `BackoffScheduler` preventing associative-commutative (AC) rules from starving the node budget
  - Monotone bottom-up fixed-point cost/depth Extractor (provably cycle-free)
  - Proof-producing congruence closure (`ProofTracker`) extracting verified step-by-step
    equational proof traces from input expression to optimized/target expression

Modes:
  1. `optimize_arithmetic_ir`:
     Equality saturation over exact integer compiler IR arithmetic, division/reassociation
     cancellation (including the classic `egg` benchmark `(a * 2) / 2 => a`), factoring,
     power-of-two strength reduction (`x * 2 <-> x << 1`, `x / 2 -> x >> 1`, `x % 4 -> x & 3`),
     bitwise identities, and constant folding — extracting the provably minimum-cost AST under
     configurable op costs (default `mul=4, div=12, shift=1, add=1`) with proof-trace witness
     and seeded randomized evaluation cross-check.
  2. `optimize_boolean_circuit`:
     Equality saturation over Boolean algebra (De Morgan, absorption, idempotence, consensus,
     distributivity/factoring, XOR cancellation & synthesis, double negation, constant folding)
     minimizing gate count (tree & DAG) and circuit depth, with proof-trace witness and
     exhaustive truth-table verification (for <= 8 variables).
  3. `prove_equivalence`:
     Inserts `lhs` and `rhs` into the same E-Graph, runs bounded equality saturation under
     built-in (`arithmetic`, `boolean`, `bitvector`) or user-supplied rules with early-exit
     upon `find(lhs) == find(rhs)`, emitting proof-trace witness + e-class stats + independent
     semantic cross-check with concrete counterexample disproof when non-equivalent.
  4. `custom_rewrite_saturate`:
     Programmable `egg`-style equality saturation accepting user-defined S-expression or infix
     rewrite rules (`pattern -> replacement` / `pattern <-> replacement` / dict specs), custom
     op cost tables, optional constant folding, and strict node/e-class/iteration/match caps.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import math
import random
import re
import sys
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Strict Safety & Resource Caps (Enforced Before Allocation / Looping)
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_EXPR_CHARS = 4096
MAX_AST_DEPTH = 64
MAX_AST_NODES = 1024
MAX_INT_ABS = 10**18
MAX_SHIFT_BITS = 62
MAX_RULES = 128

DEFAULT_MAX_ITERS = 30
HARD_MAX_ITERS = 100
DEFAULT_MAX_NODES = 2000
HARD_MAX_NODES = 10_000
DEFAULT_MAX_ECLASSES = 1000
HARD_MAX_ECLASSES = 5000
DEFAULT_MAX_MATCHES_PER_ITER = 5000
HARD_MAX_MATCHES_PER_ITER = 20_000

MAX_PROOF_STEPS = 128
MAX_PROOF_DEPTH = 32
MAX_PROOF_TERMS = 40_000

DEFAULT_EVAL_TRIALS = 64
MAX_EVAL_TRIALS = 512
MAX_EXHAUSTIVE_BOOL_VARS = 8

MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PATVAR_RE = re.compile(r"^\?[A-Za-z_][A-Za-z0-9_]*$")


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_EGRAPH_SUPEROPTIMIZER_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "egraph_superoptimizer_oracle",
        "description": (
            "100% deterministic, pure-stdlib `egg`-style E-Graph Equality Saturation & "
            "Compiler/Algebraic Superoptimizer Oracle (Union-Find, canonical hashcons, "
            "congruence-closure rebuild, e-matching, backoff scheduler, bottom-up fixed-point "
            "cost/depth extractor, and equational proof-trace witness extraction; strict node, "
            "e-class, iteration, and match caps guarantee fast termination even under AC blowup). "
            "Modes: "
            "`optimize_arithmetic_ir` (compiler integer IR & shift/strength-reduction "
            "superoptimization such as `(a * 2) / 2 => a`, `x * 2 => x << 1`, factoring "
            "`(a * b) + (a * c) => a * (b + c)`, constant folding under configurable op costs), "
            "`optimize_boolean_circuit` (Boolean algebra saturation via De Morgan, absorption, "
            "idempotence, distributivity, XOR cancellation, double negation minimizing gate count "
            "& depth with exhaustive truth-table verification), "
            "`prove_equivalence` (adds `lhs` and `rhs` to one E-Graph to prove `find(lhs)==find(rhs)` "
            "with equational proof trace, e-class stats, and counterexample-producing eval cross-check), "
            "`custom_rewrite_saturate` (custom S-expression or infix rewrite rules `pat -> rep` / "
            "`pat <-> rep` + custom op cost table + strict budgets)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "optimize_arithmetic_ir",
                        "optimize_boolean_circuit",
                        "prove_equivalence",
                        "custom_rewrite_saturate",
                    ],
                    "description": "E-Graph superoptimizer oracle operating mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "`optimize_arithmetic_ir` -> {expr, op_costs?, max_iters?, max_nodes?, "
                        "max_eclasses?, enable_strength_reduction?, enable_factoring?, "
                        "assume_nonzero_divisors?, verify_random_eval?, seed?}; "
                        "`optimize_boolean_circuit` -> {expr, op_costs?, depth_weight?, max_iters?, "
                        "max_nodes?, max_eclasses?, verify_truth_table?, seed?}; "
                        "`prove_equivalence` -> {lhs, rhs, theory?, rules?, include_builtin_rules?, "
                        "max_iters?, max_nodes?, max_eclasses?, eval_trials?, seed?}; "
                        "`custom_rewrite_saturate` -> {expr, rules, op_costs?, depth_weight?, "
                        "max_iters?, max_nodes?, max_eclasses?, max_matches_per_iter?, "
                        "enable_constant_folding?, strict_question_vars?, constants?, target_expr?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

EGRAPH_SUPEROPTIMIZER_ORACLE_TOOL_SCHEMA = OPENAI_EGRAPH_SUPEROPTIMIZER_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 28:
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
        return float(obj)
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
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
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
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
    s = val.strip()
    if not s:
        raise ValueError(f"Parameter '{name}' must be non-empty")
    return s


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _as_int(val: Any, name: str, *, default: int, lo: int, hi: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < lo or val > hi:
        raise ValueError(f"Parameter '{name}'={val} out of allowed bounds [{lo}, {hi}]")
    return val


def _as_nonneg_float(val: Any, name: str, *, default: float, hi: float = 1e9) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if f < 0.0 or f > hi:
        raise ValueError(f"Parameter '{name}'={f} out of allowed bounds [0.0, {hi}]")
    return f


# ---------------------------------------------------------------------------
# Immutable Expression & Pattern AST
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Expr:
    """Immutable expression AST node.

    Leaf encodings use disjoint `op` tags so Python `True == 1` can NEVER collide:
      - Integer constant: Expr(op="#int", children=(), literal=int_val)
      - Boolean constant: Expr(op="#bool", children=(), literal=bool_val)
      - Symbol/variable:  Expr(op="#sym", children=(), literal=name_str)
      - Compound op:      Expr(op=op_name, children=(...), literal=None)
    """
    op: str
    children: tuple[Expr, ...] = ()
    literal: int | bool | str | None = None


def expr_int(val: int) -> Expr:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected integer literal, got {type(val).__name__}")
    if abs(val) > MAX_INT_ABS:
        raise ValueError(f"Integer literal magnitude exceeds safety cap ({MAX_INT_ABS})")
    return Expr(op="#int", children=(), literal=int(val))


def expr_bool(val: bool) -> Expr:
    return Expr(op="#bool", children=(), literal=bool(val))


def expr_sym(name: str) -> Expr:
    return Expr(op="#sym", children=(), literal=name)


def expr_op(op: str, *children: Expr) -> Expr:
    return Expr(op=op, children=tuple(children), literal=None)


@dataclass(frozen=True, slots=True)
class Pattern:
    """E-matching pattern AST node (`kind == 'var'` or `kind == 'node'`)."""
    kind: str  # "var" | "node"
    op: str = ""
    children: tuple[Pattern, ...] = ()
    literal: int | bool | str | None = None


def pat_var(name: str) -> Pattern:
    return Pattern(kind="var", op=name, children=(), literal=None)


def pat_int(val: int) -> Pattern:
    return Pattern(kind="node", op="#int", children=(), literal=int(val))


def pat_bool(val: bool) -> Pattern:
    return Pattern(kind="node", op="#bool", children=(), literal=bool(val))


def pat_sym(name: str) -> Pattern:
    return Pattern(kind="node", op="#sym", children=(), literal=name)


def pat_op(op: str, *children: Pattern) -> Pattern:
    return Pattern(kind="node", op=op, children=tuple(children), literal=None)


def ast_size(expr: Expr) -> int:
    stack = [expr]
    count = 0
    while stack:
        cur = stack.pop()
        count += 1
        stack.extend(cur.children)
    return count


def ast_depth(expr: Expr) -> int:
    if not expr.children:
        return 0
    return 1 + max(ast_depth(c) for c in expr.children)


def collect_symbols(expr: Expr) -> list[str]:
    seen: set[str] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op == "#sym" and isinstance(cur.literal, str):
            seen.add(cur.literal)
        else:
            stack.extend(cur.children)
    return sorted(seen)


def collect_ops(expr: Expr) -> set[str]:
    ops: set[str] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op not in ("#int", "#bool", "#sym"):
            ops.add(cur.op)
        stack.extend(cur.children)
    return ops


def tree_gate_count(expr: Expr) -> int:
    stack = [expr]
    gates = 0
    while stack:
        cur = stack.pop()
        if cur.op not in ("#int", "#bool", "#sym"):
            gates += 1
            stack.extend(cur.children)
    return gates


def dag_gate_count(expr: Expr) -> int:
    unique_gates: set[Expr] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op not in ("#int", "#bool", "#sym"):
            if cur not in unique_gates:
                unique_gates.add(cur)
                stack.extend(cur.children)
    return len(unique_gates)


def pattern_vars(pat: Pattern) -> set[str]:
    out: set[str] = set()
    stack = [pat]
    while stack:
        cur = stack.pop()
        if cur.kind == "var":
            out.add(cur.op)
        else:
            stack.extend(cur.children)
    return out


# ---------------------------------------------------------------------------
# Canonical Formatters (S-Expression & Infix with Exact Precedence)
# ---------------------------------------------------------------------------
def format_sexpr(expr: Expr) -> str:
    if expr.op == "#int":
        return str(expr.literal)
    if expr.op == "#bool":
        return "true" if expr.literal else "false"
    if expr.op == "#sym":
        return str(expr.literal)
    if not expr.children:
        return f"({expr.op})"
    inner = " ".join(format_sexpr(c) for c in expr.children)
    return f"({expr.op} {inner})"


_ARITH_BIN_PREC: dict[str, int] = {
    "|": 1,
    "^": 2,
    "&": 3,
    "<<": 4,
    ">>": 4,
    "+": 5,
    "-": 5,
    "*": 6,
    "/": 6,
    "%": 6,
}

_BOOL_BIN_SYMBOL: dict[str, tuple[str, int]] = {
    "iff": ("<->", 1),
    "implies": ("->", 2),
    "or": ("|", 3),
    "xor": ("^", 4),
    "and": ("&", 5),
}


def format_infix(expr: Expr, domain: str = "arithmetic") -> str:
    """Format `Expr` into unambiguous canonical infix notation."""
    def _rec(node: Expr, parent_prec: int, is_right: bool, parent_op: str) -> str:
        if node.op == "#int":
            val = int(node.literal)  # type: ignore[arg-type]
            if val < 0 and parent_prec > 0:
                return f"({val})"
            return str(val)
        if node.op == "#bool":
            return "true" if node.literal else "false"
        if node.op == "#sym":
            return str(node.literal)

        if domain == "boolean":
            if node.op == "not" and len(node.children) == 1:
                child = node.children[0]
                if child.op in ("#sym", "#bool", "not"):
                    return f"~{_rec(child, 6, False, 'not')}"
                return f"~({_rec(child, 0, False, 'not')})"
            if node.op in _BOOL_BIN_SYMBOL and len(node.children) == 2:
                sym, prec = _BOOL_BIN_SYMBOL[node.op]
                l_str = _rec(node.children[0], prec, False, node.op)
                r_str = _rec(node.children[1], prec, True, node.op)
                text = f"{l_str} {sym} {r_str}"
                right_assoc = node.op == "implies"
                same_prec_paren = (
                    parent_op != node.op
                    or (is_right and not right_assoc)
                    or (not is_right and right_assoc)
                )
                need_paren = prec < parent_prec or (prec == parent_prec and same_prec_paren)
                return f"({text})" if need_paren else text
            args = ", ".join(_rec(c, 0, False, node.op) for c in node.children)
            return f"{node.op}({args})"

        # Arithmetic / custom infix
        if node.op == "neg" and len(node.children) == 1:
            child = node.children[0]
            if child.op in ("#sym", "#int"):
                text = f"-{_rec(child, 7, False, 'neg')}"
            else:
                text = f"-({_rec(child, 0, False, 'neg')})"
            return f"({text})" if parent_prec >= 7 else text

        if node.op in ("~", "not") and len(node.children) == 1:
            child = node.children[0]
            if child.op in ("#sym", "#int", "#bool", "~", "not"):
                return f"~{_rec(child, 7, False, node.op)}"
            return f"~({_rec(child, 0, False, node.op)})"

        if node.op in _ARITH_BIN_PREC and len(node.children) == 2:
            prec = _ARITH_BIN_PREC[node.op]
            l_str = _rec(node.children[0], prec, False, node.op)
            r_str = _rec(node.children[1], prec, True, node.op)
            text = f"{l_str} {node.op} {r_str}"
            need_paren = (
                prec < parent_prec
                or (prec == parent_prec and (parent_op != node.op or is_right))
            )
            return f"({text})" if need_paren else text

        if domain == "custom" and node.op in _BOOL_BIN_SYMBOL and len(node.children) == 2:
            sym, prec = _BOOL_BIN_SYMBOL[node.op]
            l_str = _rec(node.children[0], prec, False, node.op)
            r_str = _rec(node.children[1], prec, True, node.op)
            text = f"{l_str} {sym} {r_str}"
            right_assoc = node.op == "implies"
            same_prec_paren = (
                parent_op != node.op
                or (is_right and not right_assoc)
                or (not is_right and right_assoc)
            )
            need_paren = prec < parent_prec or (prec == parent_prec and same_prec_paren)
            return f"({text})" if need_paren else text

        args = ", ".join(_rec(c, 0, False, node.op) for c in node.children)
        return f"{node.op}({args})"

    return _rec(expr, 0, False, "")


# ---------------------------------------------------------------------------
# Zero-Eval Lexer & Recursive-Descent Parser (Both S-Expression & Infix)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _LexItem:
    kind: str  # "LPAREN" | "RPAREN" | "COMMA" | "INT" | "PATVAR" | "IDENT" | "OP"
    text: str
    pos: int


_TWO_CHAR_OPS = {"<<", ">>", "//", "&&", "||", "->", "=>"}
_THREE_CHAR_OPS = {"<->", "<=>"}
_ONE_CHAR_OPS = set("+-*/%&|^~!")


def _lex(source: str) -> list[_LexItem]:
    if not isinstance(source, str):
        raise ValueError(f"Expression must be a string, got {type(source).__name__}")
    if len(source) > MAX_EXPR_CHARS:
        raise ValueError(f"Expression exceeds maximum length ({MAX_EXPR_CHARS} chars)")
    items: list[_LexItem] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            items.append(_LexItem("LPAREN", "(", i))
            i += 1
            continue
        if ch == ")":
            items.append(_LexItem("RPAREN", ")", i))
            i += 1
            continue
        if ch == ",":
            items.append(_LexItem("COMMA", ",", i))
            i += 1
            continue
        if i + 3 <= n and source[i : i + 3] in _THREE_CHAR_OPS:
            items.append(_LexItem("OP", source[i : i + 3], i))
            i += 3
            continue
        if i + 2 <= n and source[i : i + 2] in _TWO_CHAR_OPS:
            items.append(_LexItem("OP", source[i : i + 2], i))
            i += 2
            continue
        if ch in _ONE_CHAR_OPS:
            items.append(_LexItem("OP", ch, i))
            i += 1
            continue
        if ch.isdigit():
            start = i
            while i < n and source[i].isdigit():
                i += 1
            if i < n and (source[i].isalpha() or source[i] == "_"):
                raise ValueError(f"Malformed numeric literal at position {start}")
            num_str = source[start:i]
            if len(num_str) > 19 or int(num_str) > MAX_INT_ABS:
                raise ValueError(f"Integer literal at position {start} exceeds safety cap ({MAX_INT_ABS})")
            items.append(_LexItem("INT", num_str, start))
            continue
        if ch == "?":
            start = i
            i += 1
            if i >= n or not (source[i].isalpha() or source[i] == "_"):
                raise ValueError(f"Malformed pattern variable '?' at position {start}")
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            items.append(_LexItem("PATVAR", source[start:i], start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            items.append(_LexItem("IDENT", source[start:i], start))
            continue
        raise ValueError(f"Unexpected character {ch!r} at position {i}")
    if not items:
        raise ValueError("Expression cannot be empty")
    return items


_ARITH_OP_ALIASES: dict[str, str] = {
    "+": "+", "add": "+",
    "-": "-", "sub": "-",
    "neg": "neg",
    "*": "*", "mul": "*",
    "/": "/", "//": "/", "div": "/",
    "%": "%", "mod": "%",
    "<<": "<<", "shl": "<<",
    ">>": ">>", "shr": ">>",
    "&": "&", "band": "&",
    "|": "|", "bor": "|",
    "^": "^", "bxor": "^",
    "~": "~", "bnot": "~",
}

_BOOL_OP_ALIASES: dict[str, str] = {
    "&": "and", "&&": "and", "and": "and",
    "|": "or", "||": "or", "or": "or",
    "^": "xor", "xor": "xor",
    "~": "not", "!": "not", "not": "not",
    "->": "implies", "implies": "implies",
    "<->": "iff", "iff": "iff",
    "nand": "nand",
    "nor": "nor",
    "xnor": "xnor",
}

_INFIX_BOOL_KW = {"and", "or", "xor", "implies", "iff"}
_PURE_BINARY_OPS = {"+", "*", "/", "//", "%", "<<", ">>", "&", "&&", "|", "||", "^", "->", "<->"}


def _normalize_op(raw_op: str, arity: int, domain: str) -> str:
    low = raw_op.lower()
    if domain == "arithmetic":
        if low in ("-", "neg") and arity == 1:
            return "neg"
        if low in ("-", "sub") and arity == 2:
            return "-"
        if low in _ARITH_OP_ALIASES:
            canon = _ARITH_OP_ALIASES[low]
            if canon in ("neg", "~") and arity != 1:
                raise ValueError(f"Arithmetic unary operator '{raw_op}' requires 1 argument, got {arity}")
            if canon not in ("neg", "~") and arity != 2:
                raise ValueError(f"Arithmetic binary operator '{raw_op}' requires 2 arguments, got {arity}")
            return canon
        raise ValueError(f"Unsupported operator '{raw_op}' in arithmetic IR domain")

    if domain == "boolean":
        if low in _BOOL_OP_ALIASES:
            canon = _BOOL_OP_ALIASES[low]
            if canon == "not" and arity != 1:
                raise ValueError(f"Boolean operator '{raw_op}' requires 1 argument, got {arity}")
            if canon != "not" and arity != 2:
                raise ValueError(f"Boolean operator '{raw_op}' requires 2 arguments, got {arity}")
            return canon
        raise ValueError(f"Unsupported operator '{raw_op}' in boolean circuit domain")

    # Custom domain: normalize standard shorthand symbols cleanly, keep arbitrary op names
    if raw_op == "//" and arity == 2:
        return "/"
    if raw_op == "-" and arity == 1:
        return "neg"
    if raw_op == "&&" and arity == 2:
        return "and"
    if raw_op == "||" and arity == 2:
        return "or"
    if raw_op == "!" and arity == 1:
        return "not"
    if raw_op == "->" and arity == 2:
        return "implies"
    if raw_op == "<->" and arity == 2:
        return "iff"
    return raw_op


def _looks_like_sexpr(items: list[_LexItem], domain: str) -> bool:
    """Deterministically distinguish S-expression `(op a b)` from infix `(a * b)`."""
    if len(items) < 4 or items[0].kind != "LPAREN" or items[-1].kind != "RPAREN":
        return False
    # Check outer parens span the ENTIRE expression
    depth = 0
    for idx, it in enumerate(items):
        if it.kind == "LPAREN":
            depth += 1
        elif it.kind == "RPAREN":
            depth -= 1
            if depth == 0 and idx != len(items) - 1:
                return False
            if depth < 0:
                return False
    if depth != 0:
        return False
    # No commas in S-expressions
    if any(it.kind == "COMMA" for it in items):
        return False

    head = items[1]
    nxt = items[2]
    if head.kind == "LPAREN":
        return False
    if head.kind == "OP":
        if head.text in _PURE_BINARY_OPS:
            return True
        if head.text in ("-", "~", "!"):
            # Distinguish `(- a b)` / `(- a)` from `(-a + b)` / `(~a & b)`
            # Scan top-level items inside outer parens: if any bare binary op appears after first operand -> infix!
            d = 0
            for j in range(2, len(items) - 1):
                if items[j].kind == "LPAREN":
                    d += 1
                elif items[j].kind == "RPAREN":
                    d -= 1
                elif d == 0:
                    if items[j].kind == "OP" and items[j].text in (_PURE_BINARY_OPS | {"-"}):
                        # Wait: `(- a -1)` has `-` right before `1` (adjacent without space)
                        if items[j].text == "-" and j + 1 < len(items) - 1 and items[j + 1].kind == "INT":
                            if items[j].pos + 1 == items[j + 1].pos:
                                continue
                        return False
                    if items[j].kind == "IDENT" and items[j].text.lower() in _INFIX_BOOL_KW:
                        return False
            return True
        return False

    if head.kind == "IDENT":
        # If second item is an infix binary operator -> infix like `(a * 2)` or `(a and b)`!
        if nxt.kind == "OP" and nxt.text in (_PURE_BINARY_OPS | {"-"}):
            return False
        if nxt.kind == "IDENT" and nxt.text.lower() in _INFIX_BOOL_KW:
            return False
        # Check for `(f(a) + b)` style infix wrapped in parens
        d = 0
        for j in range(2, len(items) - 1):
            if items[j].kind == "LPAREN":
                d += 1
            elif items[j].kind == "RPAREN":
                d -= 1
            elif d == 0:
                if items[j].kind == "OP":
                    if items[j].text == "-" and j + 1 < len(items) - 1 and items[j + 1].kind == "INT":
                        if items[j].pos + 1 == items[j + 1].pos:
                            continue
                    return False
                if items[j].kind == "IDENT" and items[j].text.lower() in _INFIX_BOOL_KW and domain == "boolean":
                    return False
        return True

    return False


class _SExprParser:
    def __init__(self, items: list[_LexItem], domain: str, allow_patvars: bool) -> None:
        self.items = items
        self.domain = domain
        self.allow_patvars = allow_patvars
        self.pos = 0
        self.node_count = 0

    def _bump_nodes(self) -> None:
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            raise ValueError(f"Expression exceeds maximum AST node limit ({MAX_AST_NODES})")

    def parse(self) -> Expr:
        res = self._parse_expr(0)
        if self.pos != len(self.items):
            raise ValueError(f"Unexpected trailing token {self.items[self.pos].text!r}")
        return res

    def _parse_expr(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        if self.pos >= len(self.items):
            raise ValueError("Unexpected end of S-expression")
        it = self.items[self.pos]

        if it.kind == "LPAREN":
            self.pos += 1
            if self.pos >= len(self.items):
                raise ValueError("Unclosed '(' in S-expression")
            head = self.items[self.pos]
            if head.kind not in ("OP", "IDENT"):
                raise ValueError(f"Invalid S-expression head {head.text!r} at position {head.pos}")
            self.pos += 1
            children: list[Expr] = []
            while self.pos < len(self.items) and self.items[self.pos].kind != "RPAREN":
                children.append(self._parse_expr(depth + 1))
            if self.pos >= len(self.items) or self.items[self.pos].kind != "RPAREN":
                raise ValueError("Missing closing ')' in S-expression")
            self.pos += 1
            if not children and self.domain != "custom":
                raise ValueError(f"Operator '{head.text}' requires at least one argument")
            op = _normalize_op(head.text, len(children), self.domain)
            self._bump_nodes()
            return expr_op(op, *children)

        if it.kind == "OP" and it.text == "-":
            # Negative integer literal in argument position: e.g. `(* ?x -1)`
            if self.pos + 1 < len(self.items) and self.items[self.pos + 1].kind == "INT":
                num_tok = self.items[self.pos + 1]
                self.pos += 2
                if self.domain == "boolean":
                    raise ValueError("Negative integer literal invalid in boolean domain")
                self._bump_nodes()
                return expr_int(-int(num_tok.text))
            raise ValueError(f"Unexpected bare operator '-' at position {it.pos}")

        if it.kind == "INT":
            self.pos += 1
            val = int(it.text)
            self._bump_nodes()
            if self.domain == "boolean":
                if val == 0:
                    return expr_bool(False)
                if val == 1:
                    return expr_bool(True)
                raise ValueError(f"Non-boolean integer literal {val} invalid in boolean domain")
            return expr_int(val)

        if it.kind == "PATVAR":
            if not self.allow_patvars:
                raise ValueError(f"Pattern variable '{it.text}' is only allowed inside rewrite rules")
            self.pos += 1
            self._bump_nodes()
            return expr_sym(it.text)

        if it.kind == "IDENT":
            self.pos += 1
            low = it.text.lower()
            self._bump_nodes()
            if low in ("true", "false"):
                if self.domain == "arithmetic":
                    raise ValueError(f"Boolean literal '{it.text}' invalid in arithmetic domain")
                return expr_bool(low == "true")
            return expr_sym(it.text)

        raise ValueError(f"Unexpected token {it.text!r} at position {it.pos}")


class _InfixParser:
    def __init__(self, items: list[_LexItem], domain: str, allow_patvars: bool) -> None:
        self.items = items
        self.domain = domain
        self.allow_patvars = allow_patvars
        self.pos = 0
        self.node_count = 0

    def _bump_nodes(self) -> None:
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            raise ValueError(f"Expression exceeds maximum AST node limit ({MAX_AST_NODES})")

    def _peek(self) -> _LexItem | None:
        return self.items[self.pos] if self.pos < len(self.items) else None

    def parse(self) -> Expr:
        res = self._parse_iff(0) if self.domain in ("boolean", "custom") else self._parse_bitor(0)
        if self.pos != len(self.items):
            raise ValueError(f"Unexpected trailing token {self.items[self.pos].text!r} at pos {self.items[self.pos].pos}")
        return res

    # Boolean / Custom outer precedence: iff (<->) < implies (->) < or (|, ||, or) < xor (^, xor) < and (&, &&, and)
    def _parse_iff(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        left = self._parse_implies(depth)
        while True:
            tok = self._peek()
            if tok and ((tok.kind == "OP" and tok.text == "<->") or (tok.kind == "IDENT" and tok.text.lower() == "iff")):
                self.pos += 1
                right = self._parse_implies(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op("iff", 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_implies(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        left = self._parse_bitor(depth)
        tok = self._peek()
        if tok and ((tok.kind == "OP" and tok.text == "->") or (tok.kind == "IDENT" and tok.text.lower() == "implies")):
            self.pos += 1
            right = self._parse_implies(depth + 1)
            self._bump_nodes()
            return expr_op(_normalize_op("implies", 2, self.domain), left, right)
        return left

    def _parse_bitor(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        left = self._parse_bitxor(depth)
        while True:
            tok = self._peek()
            if tok and (
                (tok.kind == "OP" and tok.text in ("|", "||"))
                or (self.domain in ("boolean", "custom") and tok.kind == "IDENT" and tok.text.lower() == "or")
            ):
                if self.domain == "arithmetic" and tok.text == "||":
                    raise ValueError("Operator '||' is invalid in arithmetic IR domain")
                self.pos += 1
                right = self._parse_bitxor(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op(tok.text, 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_bitxor(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        left = self._parse_bitand(depth)
        while True:
            tok = self._peek()
            if tok and (
                (tok.kind == "OP" and tok.text == "^")
                or (self.domain in ("boolean", "custom") and tok.kind == "IDENT" and tok.text.lower() == "xor")
            ):
                self.pos += 1
                right = self._parse_bitand(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op(tok.text, 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_bitand(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        left = self._parse_shift(depth)
        while True:
            tok = self._peek()
            if tok and (
                (tok.kind == "OP" and tok.text in ("&", "&&"))
                or (self.domain in ("boolean", "custom") and tok.kind == "IDENT" and tok.text.lower() == "and")
            ):
                if self.domain == "arithmetic" and tok.text == "&&":
                    raise ValueError("Operator '&&' is invalid in arithmetic IR domain")
                self.pos += 1
                right = self._parse_shift(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op(tok.text, 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_shift(self, depth: int) -> Expr:
        left = self._parse_add(depth)
        while True:
            tok = self._peek()
            if tok and tok.kind == "OP" and tok.text in ("<<", ">>"):
                self.pos += 1
                right = self._parse_add(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op(tok.text, 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_add(self, depth: int) -> Expr:
        left = self._parse_mul(depth)
        while True:
            tok = self._peek()
            if tok and tok.kind == "OP" and tok.text in ("+", "-"):
                self.pos += 1
                right = self._parse_mul(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op(tok.text, 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_mul(self, depth: int) -> Expr:
        left = self._parse_unary(depth)
        while True:
            tok = self._peek()
            if tok and tok.kind == "OP" and tok.text in ("*", "/", "//", "%"):
                self.pos += 1
                right = self._parse_unary(depth + 1)
                self._bump_nodes()
                left = expr_op(_normalize_op(tok.text, 2, self.domain), left, right)
            else:
                break
        return left

    def _parse_unary(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression while expecting operand")
        if tok.kind == "OP" and tok.text == "-":
            if self.domain == "boolean":
                raise ValueError("Unary '-' is invalid in boolean domain; use '~' or '!' or 'not'")
            self.pos += 1
            operand = self._parse_unary(depth + 1)
            if operand.op == "#int" and isinstance(operand.literal, int):
                return expr_int(-operand.literal)
            self._bump_nodes()
            return expr_op("neg", operand)
        if tok.kind == "OP" and tok.text == "+":
            if self.domain == "boolean":
                raise ValueError("Unary '+' is invalid in boolean domain")
            self.pos += 1
            return self._parse_unary(depth + 1)
        if tok.kind == "OP" and tok.text in ("~", "!"):
            if tok.text == "!" and self.domain == "arithmetic":
                raise ValueError("Operator '!' is invalid in arithmetic IR domain; use '~'")
            self.pos += 1
            operand = self._parse_unary(depth + 1)
            self._bump_nodes()
            return expr_op(_normalize_op(tok.text, 1, self.domain), operand)
        if tok.kind == "IDENT" and tok.text.lower() == "not" and self.domain in ("boolean", "custom"):
            self.pos += 1
            operand = self._parse_unary(depth + 1)
            self._bump_nodes()
            return expr_op(_normalize_op("not", 1, self.domain), operand)
        return self._parse_primary(depth)

    def _parse_primary(self, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting depth exceeds limit ({MAX_AST_DEPTH})")
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")

        if tok.kind == "LPAREN":
            self.pos += 1
            if self._peek() and self._peek().kind == "RPAREN":  # type: ignore[union-attr]
                raise ValueError("Empty parentheses '()' are not a valid expression")
            inner = self._parse_iff(depth + 1) if self.domain in ("boolean", "custom") else self._parse_bitor(depth + 1)
            nxt = self._peek()
            if nxt is None or nxt.kind != "RPAREN":
                raise ValueError(f"Missing closing ')' for '(' at position {tok.pos}")
            self.pos += 1
            return inner

        if tok.kind == "INT":
            self.pos += 1
            val = int(tok.text)
            self._bump_nodes()
            if self.domain == "boolean":
                if val == 0:
                    return expr_bool(False)
                if val == 1:
                    return expr_bool(True)
                raise ValueError(f"Integer literal {val} is invalid in boolean circuit domain (only 0/1/true/false)")
            return expr_int(val)

        if tok.kind == "PATVAR":
            if not self.allow_patvars:
                raise ValueError(f"Pattern variable '{tok.text}' is only allowed inside rewrite rules")
            self.pos += 1
            self._bump_nodes()
            return expr_sym(tok.text)

        if tok.kind == "IDENT":
            self.pos += 1
            # Function call syntax `f(a, b)`
            if self._peek() and self._peek().kind == "LPAREN":  # type: ignore[union-attr]
                self.pos += 1  # consume '('
                args: list[Expr] = []
                if self._peek() and self._peek().kind != "RPAREN":  # type: ignore[union-attr]
                    while True:
                        arg = (
                            self._parse_iff(depth + 1)
                            if self.domain in ("boolean", "custom")
                            else self._parse_bitor(depth + 1)
                        )
                        args.append(arg)
                        if self._peek() and self._peek().kind == "COMMA":  # type: ignore[union-attr]
                            self.pos += 1
                            continue
                        break
                nxt = self._peek()
                if nxt is None or nxt.kind != "RPAREN":
                    raise ValueError(f"Missing closing ')' in call '{tok.text}(...)'")
                self.pos += 1
                op = _normalize_op(tok.text, len(args), self.domain)
                self._bump_nodes()
                return expr_op(op, *args)

            low = tok.text.lower()
            self._bump_nodes()
            if low in ("true", "false"):
                if self.domain == "arithmetic":
                    raise ValueError(f"Boolean literal '{tok.text}' is invalid in arithmetic IR domain")
                return expr_bool(low == "true")
            return expr_sym(tok.text)

        raise ValueError(f"Unexpected token {tok.text!r} at position {tok.pos}")


def parse_expr(
    source: str,
    *,
    domain: str = "arithmetic",
    syntax: str = "auto",
    allow_patvars: bool = False,
) -> Expr:
    """Parse an infix or S-expression string into a validated immutable `Expr`."""
    items = _lex(source)
    if syntax == "sexpr":
        expr = _SExprParser(items, domain, allow_patvars).parse()
    elif syntax == "infix":
        expr = _InfixParser(items, domain, allow_patvars).parse()
    elif syntax == "auto":
        if _looks_like_sexpr(items, domain):
            expr = _SExprParser(items, domain, allow_patvars).parse()
        else:
            expr = _InfixParser(items, domain, allow_patvars).parse()
    else:
        raise ValueError(f"Unknown syntax mode '{syntax}'; expected 'auto', 'infix', or 'sexpr'")

    if ast_depth(expr) > MAX_AST_DEPTH:
        raise ValueError(f"Parsed AST depth exceeds cap ({MAX_AST_DEPTH})")
    if ast_size(expr) > MAX_AST_NODES:
        raise ValueError(f"Parsed AST node count exceeds cap ({MAX_AST_NODES})")
    return expr


def _expr_to_pattern(
    expr: Expr,
    var_names: set[str],
    *,
    explicit_qvars: bool,
) -> Pattern:
    if expr.op == "#int":
        return pat_int(int(expr.literal))  # type: ignore[arg-type]
    if expr.op == "#bool":
        return pat_bool(bool(expr.literal))
    if expr.op == "#sym":
        sym = str(expr.literal)
        if sym.startswith("?"):
            return pat_var(sym[1:])
        if not explicit_qvars and sym in var_names:
            return pat_var(sym)
        return pat_sym(sym)
    return pat_op(expr.op, *(_expr_to_pattern(c, var_names, explicit_qvars=explicit_qvars) for c in expr.children))


def _split_rule_string(rule_str: str) -> tuple[str, str, bool]:
    """Split `lhs -> rhs`, `lhs => rhs`, `lhs <-> rhs`, `lhs <=> rhs` at paren depth 0."""
    s = rule_str.strip()
    if not s:
        raise ValueError("Rewrite rule string cannot be empty")
    if len(s) > MAX_EXPR_CHARS * 2:
        raise ValueError("Rewrite rule string exceeds maximum length")

    # Prioritize unambiguous separators `<=>`, `=>` first, then `<->`, `->`
    for sep, bidir in (("<=>", True), ("=>", False), ("<->", True), ("->", False)):
        depth = 0
        positions: list[int] = []
        i = 0
        n = len(s)
        slen = len(sep)
        while i < n:
            ch = s[i]
            if ch == "(":
                depth += 1
                i += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Unbalanced ')' in rewrite rule: {rule_str!r}")
                i += 1
            elif depth == 0 and s[i : i + slen] == sep:
                # Avoid matching `->` inside `<->`
                if sep == "->" and i > 0 and s[i - 1] == "<":
                    i += 1
                    continue
                positions.append(i)
                i += slen
            else:
                i += 1
        if positions:
            if len(positions) > 1 and sep in ("<=>", "=>"):
                raise ValueError(f"Multiple '{sep}' separators in rewrite rule: {rule_str!r}")
            split_idx = positions[0]
            lhs_s = s[:split_idx].strip()
            rhs_s = s[split_idx + slen :].strip()
            if not lhs_s or not rhs_s:
                raise ValueError(f"Empty LHS or RHS in rewrite rule: {rule_str!r}")
            return lhs_s, rhs_s, bidir

    raise ValueError(f"Rewrite rule must contain '->', '=>', '<->', or '<=>': {rule_str!r}")


# ---------------------------------------------------------------------------
# E-Graph Core Data Structures (Union-Find, ENode, EClass, ProofTracker, EGraph)
# ---------------------------------------------------------------------------
class UnionFind:
    """Iterative path-compressing Union-Find with deterministic smaller-root merge."""

    __slots__ = ("parents",)

    def __init__(self) -> None:
        self.parents: list[int] = []

    def make_set(self) -> int:
        eid = len(self.parents)
        self.parents.append(eid)
        return eid

    def find(self, x: int) -> int:
        parents = self.parents
        root = x
        while parents[root] != root:
            root = parents[root]
        cur = x
        while parents[cur] != root:
            nxt = parents[cur]
            parents[cur] = root
            cur = nxt
        return root

    def union(self, a: int, b: int) -> tuple[int, int, bool]:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra, rb, False
        if ra < rb:
            self.parents[rb] = ra
            return ra, rb, True
        self.parents[ra] = rb
        return rb, ra, True


@dataclass(frozen=True, slots=True)
class ENode:
    """Hashconsed canonical e-node referencing canonical e-class IDs."""
    op: str
    children: tuple[int, ...] = ()
    literal: int | bool | str | None = None

    def sort_key(self) -> tuple[str, str, tuple[int, ...]]:
        lit_tag = "" if self.literal is None else f"{type(self.literal).__name__}:{self.literal}"
        return (self.op, lit_tag, self.children)


@dataclass(slots=True)
class EClassData:
    """E-Class Analysis payload supporting exact constant folding."""
    const_int: int | None = None
    const_bool: bool | None = None


@dataclass(slots=True)
class EClass:
    id: int
    # Canonical ENode -> origin concrete term_id in ProofTracker
    nodes: dict[ENode, int] = field(default_factory=dict)
    # Indexed canonical nodes by (op, arity) for O(1) operator lookup in e-matching
    nodes_by_op: dict[tuple[str, int], list[ENode]] = field(default_factory=dict)
    # Parent references: list of (parent_enode, parent_eclass_id, parent_term_id)
    parents: list[tuple[ENode, int, int]] = field(default_factory=list)
    rep_term: int = -1
    data: EClassData = field(default_factory=EClassData)


@dataclass(frozen=True, slots=True)
class _ProofEdge:
    dst: int
    rule: str
    is_congruence: bool
    forward: bool


class ProofTracker:
    """Proof-producing congruence-closure forest (Nieuwenhuis-Oliveras / `egg` explanation).

    Maintains a cycle-free spanning forest over concrete `Expr` term IDs so that any two
    terms in the same e-class have a unique tree path of elementary rewrite & congruence
    edges, expandable into a concrete step-by-step equational proof trace.
    """

    def __init__(self) -> None:
        self.terms: list[Expr] = []
        self.term_sizes: list[int] = []
        self.expr_to_tid: dict[Expr, int] = {}
        self.uf = UnionFind()
        self.adj: list[list[_ProofEdge]] = []

    def intern(self, expr: Expr) -> int:
        existing = self.expr_to_tid.get(expr)
        if existing is not None:
            return existing
        if len(self.terms) >= MAX_PROOF_TERMS:
            # Reuse sentinel -1 if extreme term budget exceeded; proof degrades honestly
            return -1
        tid = len(self.terms)
        self.terms.append(expr)
        self.term_sizes.append(ast_size(expr))
        self.expr_to_tid[expr] = tid
        self.uf.make_set()
        self.adj.append([])
        return tid

    def add_edge(self, u: int, v: int, rule: str, *, is_congruence: bool = False) -> bool:
        if u < 0 or v < 0 or u == v:
            return False
        _, _, merged = self.uf.union(u, v)
        if not merged:
            return False
        self.adj[u].append(_ProofEdge(dst=v, rule=rule, is_congruence=is_congruence, forward=True))
        self.adj[v].append(_ProofEdge(dst=u, rule=rule, is_congruence=is_congruence, forward=False))
        return True

    def _find_tree_path(self, src: int, dst: int) -> list[tuple[int, _ProofEdge]] | None:
        if src < 0 or dst < 0:
            return None
        if src == dst:
            return []
        if self.uf.find(src) != self.uf.find(dst):
            return None
        q: deque[int] = deque([src])
        parent: dict[int, tuple[int, _ProofEdge] | None] = {src: None}
        while q:
            cur = q.popleft()
            if cur == dst:
                break
            for edge in self.adj[cur]:
                if edge.dst not in parent:
                    parent[edge.dst] = (cur, edge)
                    if edge.dst == dst:
                        q.clear()
                        break
                    q.append(edge.dst)
        if dst not in parent:
            return None
        path: list[tuple[int, _ProofEdge]] = []
        cur = dst
        while cur != src:
            info = parent[cur]
            if info is None:
                return None
            prev, edge = info
            path.append((prev, edge))
            cur = prev
        path.reverse()
        return path

    def _expand_steps(
        self,
        src: int,
        dst: int,
        steps_out: list[tuple[Expr, Expr, str, str]],
        depth: int,
        truncated_flag: list[bool],
    ) -> bool:
        if src == dst:
            return True
        if depth > MAX_PROOF_DEPTH or len(steps_out) >= MAX_PROOF_STEPS:
            truncated_flag[0] = True
            return False
        path = self._find_tree_path(src, dst)
        if path is None:
            return False
        for u, edge in path:
            if len(steps_out) >= MAX_PROOF_STEPS:
                truncated_flag[0] = True
                return False
            v = edge.dst
            eu = self.terms[u]
            ev = self.terms[v]
            if eu == ev:
                continue
            if edge.is_congruence:
                if eu.op != ev.op or len(eu.children) != len(ev.children):
                    steps_out.append((eu, ev, edge.rule, "forward" if edge.forward else "backward"))
                    continue
                cur_children = list(eu.children)
                for idx, (cu, cv) in enumerate(zip(eu.children, ev.children)):
                    if cu == cv:
                        continue
                    cu_tid = self.expr_to_tid.get(cu, -1)
                    cv_tid = self.expr_to_tid.get(cv, -1)
                    sub_steps: list[tuple[Expr, Expr, str, str]] = []
                    ok = self._expand_steps(cu_tid, cv_tid, sub_steps, depth + 1, truncated_flag)
                    if not ok:
                        return False
                    for sb, sa, srule, sdir in sub_steps:
                        if len(steps_out) >= MAX_PROOF_STEPS:
                            truncated_flag[0] = True
                            return False
                        before_parent = Expr(eu.op, tuple(cur_children), eu.literal)
                        cur_children[idx] = sa
                        after_parent = Expr(eu.op, tuple(cur_children), eu.literal)
                        steps_out.append((before_parent, after_parent, srule, sdir))
            else:
                direction = "forward" if edge.forward else "backward"
                steps_out.append((eu, ev, edge.rule, direction))
        return True

    def explain(
        self,
        src_tid: int,
        dst_tid: int,
        domain: str,
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        """Extract a flat, chain-verified equational proof trace from `src_tid` to `dst_tid`.

        Returns `(trace_dicts, proof_verified, proof_truncated)`.
        """
        if src_tid < 0 or dst_tid < 0:
            return [], False, False
        src_expr = self.terms[src_tid]
        dst_expr = self.terms[dst_tid]
        if src_expr == dst_expr:
            return [], True, False

        raw_steps: list[tuple[Expr, Expr, str, str]] = []
        truncated = [False]
        ok = self._expand_steps(src_tid, dst_tid, raw_steps, 0, truncated)
        if not ok or truncated[0]:
            formatted = [
                {
                    "step": i + 1,
                    "rule": r,
                    "direction": d,
                    "before": format_infix(b, domain),
                    "after": format_infix(a, domain),
                    "before_sexpr": format_sexpr(b),
                    "after_sexpr": format_sexpr(a),
                }
                for i, (b, a, r, d) in enumerate(raw_steps[:MAX_PROOF_STEPS])
            ]
            return formatted, False, True

        # Verify exact AST-level chain continuity
        chain_ok = bool(raw_steps) and raw_steps[0][0] == src_expr and raw_steps[-1][1] == dst_expr
        if chain_ok:
            for i in range(len(raw_steps) - 1):
                if raw_steps[i][1] != raw_steps[i + 1][0]:
                    chain_ok = False
                    break

        formatted = [
            {
                "step": i + 1,
                "rule": r,
                "direction": d,
                "before": format_infix(b, domain),
                "after": format_infix(a, domain),
                "before_sexpr": format_sexpr(b),
                "after_sexpr": format_sexpr(a),
            }
            for i, (b, a, r, d) in enumerate(raw_steps)
        ]
        return formatted, chain_ok, False


# ---------------------------------------------------------------------------
# Rewrite Rule Representation & Guarded/Dynamic Appliers
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class RewriteRule:
    name: str
    lhs: Pattern
    rhs: Pattern | None = None
    # Optional guard `(egraph, subst) -> bool`
    guard: Callable[[EGraph, dict[str, int]], bool] | None = None
    # Optional dynamic applier `(egraph, subst, subst_terms) -> Expr | None`
    dynamic_rhs: Callable[[EGraph, dict[str, int], dict[str, Expr]], Expr | None] | None = None
    # Priority tier: lower runs earlier in each iteration (0 = simplify/shrink, 1 = normal, 2 = AC/expand)
    priority: int = 1
    is_expanding: bool = False


class _BudgetExceeded(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class SaturationStats:
    iterations: int
    saturated: bool
    stop_reason: str
    eclasses: int
    enodes: int
    total_rewrites_applied: int
    unions: int
    rules_fired: dict[str, int]
    backoff_bans: int


# ---------------------------------------------------------------------------
# Constant Folding Evaluation Helper for E-Class Analysis
# ---------------------------------------------------------------------------
def _const_fold_arith(op: str, child_vals: tuple[int, ...]) -> int | None:
    try:
        if op == "neg" and len(child_vals) == 1:
            res = -child_vals[0]
        elif op == "~" and len(child_vals) == 1:
            res = ~child_vals[0]
        elif op == "+" and len(child_vals) == 2:
            res = child_vals[0] + child_vals[1]
        elif op == "-" and len(child_vals) == 2:
            res = child_vals[0] - child_vals[1]
        elif op == "*" and len(child_vals) == 2:
            res = child_vals[0] * child_vals[1]
        elif op == "/" and len(child_vals) == 2:
            if child_vals[1] == 0:
                return None
            res = child_vals[0] // child_vals[1]
        elif op == "%" and len(child_vals) == 2:
            if child_vals[1] == 0:
                return None
            res = child_vals[0] % child_vals[1]
        elif op == "<<" and len(child_vals) == 2:
            a, b = child_vals
            if b < 0 or b > MAX_SHIFT_BITS:
                return None
            res = a << b
        elif op == ">>" and len(child_vals) == 2:
            a, b = child_vals
            if b < 0 or b > MAX_SHIFT_BITS:
                return None
            res = a >> b
        elif op == "&" and len(child_vals) == 2:
            res = child_vals[0] & child_vals[1]
        elif op == "|" and len(child_vals) == 2:
            res = child_vals[0] | child_vals[1]
        elif op == "^" and len(child_vals) == 2:
            res = child_vals[0] ^ child_vals[1]
        else:
            return None
        if abs(res) > MAX_INT_ABS:
            return None
        return int(res)
    except Exception:
        return None


def _const_fold_bool(op: str, child_vals: tuple[bool, ...]) -> bool | None:
    if op == "not" and len(child_vals) == 1:
        return not child_vals[0]
    if len(child_vals) != 2:
        return None
    a, b = child_vals
    if op == "and":
        return a and b
    if op == "or":
        return a or b
    if op == "xor":
        return a != b
    if op == "nand":
        return not (a and b)
    if op == "nor":
        return not (a or b)
    if op == "xnor":
        return a == b
    if op == "implies":
        return (not a) or b
    if op == "iff":
        return a == b
    return None


# ---------------------------------------------------------------------------
# Authentic `egg`-Style E-Graph Implementation
# ---------------------------------------------------------------------------
class EGraph:
    """Equality Graph with hashconsing, deferred congruence-closure rebuild,
    constant-folding analysis, e-matching, backoff scheduling, and proof tracking.
    """

    def __init__(
        self,
        *,
        domain: str = "arithmetic",
        enable_constant_folding: bool = True,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_eclasses: int = DEFAULT_MAX_ECLASSES,
    ) -> None:
        self.domain = domain
        self.enable_constant_folding = enable_constant_folding
        self.max_nodes = max_nodes
        self.max_eclasses = max_eclasses

        self.uf = UnionFind()
        self.classes: dict[int, EClass] = {}
        self.hashcons: dict[ENode, int] = {}
        self.op_index: dict[tuple[str, int], list[int]] = {}
        self.pending: list[int] = []
        self.clean: bool = True
        self.proof = ProofTracker()
        self.union_count: int = 0

    def find(self, eid: int) -> int:
        return self.uf.find(eid)

    def eclass_count(self) -> int:
        return len(self.classes)

    def node_count(self) -> int:
        return len(self.hashcons)

    def canonicalize(self, node: ENode) -> ENode:
        if not node.children:
            return node
        return ENode(node.op, tuple(self.uf.find(c) for c in node.children), node.literal)

    def _compute_analysis(self, canon: ENode) -> EClassData:
        if canon.op == "#int" and isinstance(canon.literal, int):
            return EClassData(const_int=canon.literal)
        if canon.op == "#bool" and isinstance(canon.literal, bool):
            return EClassData(const_bool=canon.literal)
        if not self.enable_constant_folding or not canon.children:
            return EClassData()

        if self.domain in ("arithmetic", "custom"):
            ints: list[int] = []
            all_int = True
            for cid in canon.children:
                ec = self.classes.get(self.uf.find(cid))
                if ec is None or ec.data.const_int is None:
                    all_int = False
                    break
                ints.append(ec.data.const_int)
            if all_int:
                folded = _const_fold_arith(canon.op, tuple(ints))
                if folded is not None:
                    return EClassData(const_int=folded)

        if self.domain in ("boolean", "custom"):
            bools: list[bool] = []
            all_bool = True
            for cid in canon.children:
                ec = self.classes.get(self.uf.find(cid))
                if ec is None or ec.data.const_bool is None:
                    all_bool = False
                    break
                bools.append(ec.data.const_bool)
            if all_bool:
                folded_b = _const_fold_bool(canon.op, tuple(bools))
                if folded_b is not None:
                    return EClassData(const_bool=folded_b)

        return EClassData()

    def _add_enode(self, node: ENode, term_id: int, *, enforce_budget: bool) -> int:
        canon = self.canonicalize(node)
        existing = self.hashcons.get(canon)
        if existing is not None:
            eid = self.uf.find(existing)
            ec = self.classes[eid]
            orig_tid = ec.nodes.get(canon)
            if orig_tid is not None and orig_tid != term_id:
                self.proof.add_edge(term_id, orig_tid, "congruence", is_congruence=True)
            elif orig_tid is None:
                ec.nodes[canon] = term_id
                if ec.rep_term >= 0 and ec.rep_term != term_id:
                    self.proof.add_edge(term_id, ec.rep_term, "congruence", is_congruence=True)
            return eid

        if enforce_budget:
            if len(self.hashcons) >= self.max_nodes:
                raise _BudgetExceeded("node_limit")
            if len(self.classes) >= self.max_eclasses:
                raise _BudgetExceeded("eclass_limit")

        eid = self.uf.make_set()
        data = self._compute_analysis(canon)
        ec = EClass(id=eid, nodes={canon: term_id}, parents=[], rep_term=term_id, data=data)
        self.classes[eid] = ec
        self.hashcons[canon] = eid
        for c in set(canon.children):
            self.classes[c].parents.append((canon, eid, term_id))

        # E-Class analysis `modify`: materialize constant-folded literal node in same e-class (respecting budget)
        if self.enable_constant_folding:
            if data.const_int is not None and canon.op != "#int":
                const_node = ENode("#int", (), data.const_int)
                if const_node in self.hashcons or (
                    len(self.hashcons) < self.max_nodes and len(self.classes) < self.max_eclasses
                ):
                    const_e = expr_int(data.const_int)
                    c_tid = self.proof.intern(const_e)
                    c_eid = self._add_enode(const_node, c_tid, enforce_budget=False)
                    self.union(eid, c_eid, rule="const_fold", lhs_tid=term_id, rhs_tid=c_tid)
                    eid = self.uf.find(eid)
            elif data.const_bool is not None and canon.op != "#bool":
                const_node = ENode("#bool", (), data.const_bool)
                if const_node in self.hashcons or (
                    len(self.hashcons) < self.max_nodes and len(self.classes) < self.max_eclasses
                ):
                    const_e = expr_bool(data.const_bool)
                    c_tid = self.proof.intern(const_e)
                    c_eid = self._add_enode(const_node, c_tid, enforce_budget=False)
                    self.union(eid, c_eid, rule="const_fold", lhs_tid=term_id, rhs_tid=c_tid)
                    eid = self.uf.find(eid)
        return self.uf.find(eid)

    def add_expr(self, expr: Expr, *, enforce_budget: bool = True) -> tuple[int, int]:
        """Insert a concrete `Expr` bottom-up, returning `(eclass_id, term_id)`."""
        child_eids: list[int] = []
        for child in expr.children:
            ceid, _ = self.add_expr(child, enforce_budget=enforce_budget)
            child_eids.append(self.uf.find(ceid))
        tid = self.proof.intern(expr)
        enode = ENode(expr.op, tuple(child_eids), expr.literal)
        eid = self._add_enode(enode, tid, enforce_budget=enforce_budget)
        return eid, tid

    def union(
        self,
        id1: int,
        id2: int,
        *,
        rule: str,
        lhs_tid: int,
        rhs_tid: int,
        is_congruence: bool = False,
    ) -> tuple[int, bool]:
        r1 = self.uf.find(id1)
        r2 = self.uf.find(id2)
        if r1 == r2:
            return r1, False

        self.proof.add_edge(lhs_tid, rhs_tid, rule, is_congruence=is_congruence)
        root, other, _ = self.uf.union(r1, r2)
        self.union_count += 1

        c_root = self.classes[root]
        c_other = self.classes.pop(other)

        for n, tid in c_other.nodes.items():
            if n in c_root.nodes:
                self.proof.add_edge(tid, c_root.nodes[n], "congruence", is_congruence=True)
            else:
                c_root.nodes[n] = tid
        c_root.parents.extend(c_other.parents)

        # Merge e-class analysis data
        data_changed = False
        if c_root.data.const_int is None and c_other.data.const_int is not None:
            c_root.data.const_int = c_other.data.const_int
            data_changed = True
        if c_root.data.const_bool is None and c_other.data.const_bool is not None:
            c_root.data.const_bool = c_other.data.const_bool
            data_changed = True

        # Keep simpler representative term (smaller AST size -> cleaner proofs)
        if c_other.rep_term >= 0 and (
            c_root.rep_term < 0
            or self.proof.term_sizes[c_other.rep_term] < self.proof.term_sizes[c_root.rep_term]
        ):
            c_root.rep_term = c_other.rep_term

        self.pending.append(root)
        if data_changed:
            # Re-check parents for newly enabled constant folding
            for _, p_cls, _ in c_root.parents:
                self.pending.append(self.uf.find(p_cls))
        self.clean = False
        return root, True

    def rebuild(self) -> int:
        """Deferred congruence-closure rebuild maintaining exact hashcons & canonical invariants."""
        rebuilds = 0
        while True:
            while self.pending:
                todo = sorted({self.uf.find(eid) for eid in self.pending})
                self.pending.clear()
                for eid in todo:
                    rebuilds += 1
                    self._repair(self.uf.find(eid))

            # Final canonicalization & hashcons synchronization sweep across active classes
            extra_unions = self._canonicalize_all_classes()
            if not extra_unions and not self.pending:
                break

        self.clean = True
        return rebuilds

    def _repair(self, eid: int) -> None:
        ec = self.classes.get(eid)
        if ec is None:
            return
        old_parents = ec.parents
        ec.parents = []

        # Step 1: remove stale parent nodes from hashcons
        for p_node, _, _ in old_parents:
            self.hashcons.pop(p_node, None)

        # Step 2: canonicalize parents & detect congruences
        new_parents: dict[ENode, tuple[int, int]] = {}
        for p_node, p_class, p_tid in old_parents:
            canon_p = self.canonicalize(p_node)
            p_root = self.uf.find(p_class)

            # Check analysis constant folding on repaired parent node (strictly respecting budget)
            if self.enable_constant_folding and canon_p.op not in ("#int", "#bool", "#sym"):
                p_ec = self.classes.get(p_root)
                if p_ec is not None:
                    folded = self._compute_analysis(canon_p)
                    if folded.const_int is not None and p_ec.data.const_int is None:
                        p_ec.data.const_int = folded.const_int
                        const_node = ENode("#int", (), folded.const_int)
                        if const_node in self.hashcons or (
                            len(self.hashcons) < self.max_nodes and len(self.classes) < self.max_eclasses
                        ):
                            const_e = expr_int(folded.const_int)
                            c_tid = self.proof.intern(const_e)
                            c_eid = self._add_enode(const_node, c_tid, enforce_budget=False)
                            self.union(p_root, c_eid, rule="const_fold", lhs_tid=p_tid, rhs_tid=c_tid)
                            p_root = self.uf.find(p_root)
                    elif folded.const_bool is not None and p_ec.data.const_bool is None:
                        p_ec.data.const_bool = folded.const_bool
                        const_node = ENode("#bool", (), folded.const_bool)
                        if const_node in self.hashcons or (
                            len(self.hashcons) < self.max_nodes and len(self.classes) < self.max_eclasses
                        ):
                            const_e = expr_bool(folded.const_bool)
                            c_tid = self.proof.intern(const_e)
                            c_eid = self._add_enode(const_node, c_tid, enforce_budget=False)
                            self.union(p_root, c_eid, rule="const_fold", lhs_tid=p_tid, rhs_tid=c_tid)
                            p_root = self.uf.find(p_root)

            if canon_p in new_parents:
                prev_cls, prev_tid = new_parents[canon_p]
                prev_root = self.uf.find(prev_cls)
                if prev_root != p_root:
                    self.union(
                        p_root,
                        prev_root,
                        rule="congruence",
                        lhs_tid=p_tid,
                        rhs_tid=prev_tid,
                        is_congruence=True,
                    )
                else:
                    self.proof.add_edge(p_tid, prev_tid, "congruence", is_congruence=True)
                merged_root = self.uf.find(p_root)
                new_parents[canon_p] = (merged_root, prev_tid)
            else:
                new_parents[canon_p] = (p_root, p_tid)

        cur_root = self.uf.find(eid)
        cur_ec = self.classes[cur_root]
        for canon_p, (p_cls, p_tid) in new_parents.items():
            cur_ec.parents.append((canon_p, self.uf.find(p_cls), p_tid))

    def _canonicalize_all_classes(self) -> bool:
        """Rebuild canonical node sets and exact hashcons table, catching any transitive congruence."""
        new_hashcons: dict[ENode, int] = {}
        new_hashcons_tid: dict[ENode, int] = {}
        unions_triggered = False

        for cid in sorted(list(self.classes.keys())):
            if cid not in self.classes:
                continue
            root = self.uf.find(cid)
            ec = self.classes[root]
            canon_nodes: dict[ENode, int] = {}
            for node, tid in list(ec.nodes.items()):
                cn = self.canonicalize(node)
                if cn in canon_nodes:
                    self.proof.add_edge(tid, canon_nodes[cn], "congruence", is_congruence=True)
                else:
                    canon_nodes[cn] = tid
            ec.nodes = canon_nodes

        # Rebuild hashcons and parent lists cleanly from canonical nodes
        for cid in list(self.classes.keys()):
            self.classes[cid].parents = []

        for cid in sorted(list(self.classes.keys())):
            if cid not in self.classes:
                continue
            root = self.uf.find(cid)
            ec = self.classes[root]
            for cn, tid in list(ec.nodes.items()):
                if cn in new_hashcons:
                    other_root = self.uf.find(new_hashcons[cn])
                    cur_root = self.uf.find(root)
                    if other_root != cur_root:
                        self.union(
                            cur_root,
                            other_root,
                            rule="congruence",
                            lhs_tid=tid,
                            rhs_tid=new_hashcons_tid[cn],
                            is_congruence=True,
                        )
                        unions_triggered = True
                    else:
                        self.proof.add_edge(tid, new_hashcons_tid[cn], "congruence", is_congruence=True)
                else:
                    new_hashcons[cn] = root
                    new_hashcons_tid[cn] = tid

        if unions_triggered:
            self.hashcons = new_hashcons
            return True

        # Populate canonical parent references and (op, arity) e-matching index
        op_sets: dict[tuple[str, int], set[int]] = {}
        for cid in list(self.classes.keys()):
            self.classes[cid].nodes_by_op = {}

        for cn, owner_cid in new_hashcons.items():
            owner = self.uf.find(owner_cid)
            ec = self.classes[owner]
            tid = ec.nodes[cn]
            op_key = (cn.op, len(cn.children))
            bucket = ec.nodes_by_op.get(op_key)
            if bucket is None:
                ec.nodes_by_op[op_key] = [cn]
            else:
                bucket.append(cn)
            op_cids = op_sets.get(op_key)
            if op_cids is None:
                op_sets[op_key] = {owner}
            else:
                op_cids.add(owner)
            for child_cid in set(cn.children):
                self.classes[self.uf.find(child_cid)].parents.append((cn, owner, tid))

        for ec in self.classes.values():
            for bucket in ec.nodes_by_op.values():
                if len(bucket) > 1:
                    bucket.sort(key=lambda n: n.sort_key())

        self.op_index = {k: sorted(v) for k, v in op_sets.items()}
        self.hashcons = new_hashcons
        return False

    def verify_invariants(self) -> tuple[bool, str]:
        """Check exact E-Graph canonicalization & hashcons congruence invariants."""
        if not self.clean:
            return False, "E-Graph is not clean (rebuild pending)"
        seen_nodes: dict[ENode, int] = {}
        for cid, ec in self.classes.items():
            if self.uf.find(cid) != cid:
                return False, f"Non-canonical e-class key {cid}"
            for node in ec.nodes:
                if any(self.uf.find(c) != c for c in node.children):
                    return False, f"Non-canonical child in e-node {node} inside e-class {cid}"
                if node in seen_nodes:
                    return False, f"Duplicate canonical e-node {node} across e-classes {seen_nodes[node]} and {cid}"
                seen_nodes[node] = cid
                if self.hashcons.get(node) != cid:
                    return False, f"Hashcons mismatch for {node}: got {self.hashcons.get(node)}, expected {cid}"
        if len(seen_nodes) != len(self.hashcons):
            return False, f"Hashcons size {len(self.hashcons)} != total class nodes {len(seen_nodes)}"
        return True, "ok"

    # -----------------------------------------------------------------------
    # E-Matching (Op-Indexed, Non-Linear Patterns & Strict Work/Match Caps)
    # -----------------------------------------------------------------------
    def _ematch_in_class(
        self,
        pat: Pattern,
        eid: int,
        subst: dict[str, int],
        out: list[dict[str, int]],
        limit: int,
        work_budget: list[int],
    ) -> None:
        if len(out) >= limit or work_budget[0] <= 0:
            return
        work_budget[0] -= 1
        cid = self.uf.find(eid)
        if pat.kind == "var":
            bound = subst.get(pat.op)
            if bound is None:
                nxt = dict(subst)
                nxt[pat.op] = cid
                out.append(nxt)
            elif self.uf.find(bound) == cid:
                out.append(subst)
            return

        ec = self.classes.get(cid)
        if ec is None:
            return
        p_arity = len(pat.children)
        candidates = ec.nodes_by_op.get((pat.op, p_arity))
        if not candidates:
            return

        for node in candidates:
            if len(out) >= limit or work_budget[0] <= 0:
                return
            work_budget[0] -= 1
            if node.literal != pat.literal:
                continue
            if p_arity == 0:
                out.append(subst)
                continue
            # Match children sequentially threading substitutions
            cur_substs: list[dict[str, int]] = [subst]
            for c_pat, c_eid in zip(pat.children, node.children):
                if work_budget[0] <= 0:
                    return
                next_substs: list[dict[str, int]] = []
                rem = limit - len(out)
                if rem <= 0:
                    return
                for s in cur_substs:
                    if len(next_substs) >= rem or work_budget[0] <= 0:
                        break
                    self._ematch_in_class(c_pat, c_eid, s, next_substs, rem, work_budget)
                cur_substs = next_substs
                if not cur_substs:
                    break
            for s in cur_substs:
                out.append(s)
                if len(out) >= limit:
                    return

    def ematch(self, pat: Pattern, max_matches: int) -> tuple[list[tuple[int, dict[str, int]]], bool]:
        """Match `pat` across indexed e-classes. Returns `(matches, work_exhausted)`."""
        results: list[tuple[int, dict[str, int]]] = []
        work_budget = [min(max(max_matches * 6, 512), 16_000)]
        if pat.kind == "var":
            target_cids = sorted(self.classes.keys())
        else:
            target_cids = self.op_index.get((pat.op, len(pat.children)), [])

        for cid in target_cids:
            if len(results) >= max_matches or work_budget[0] <= 0:
                break
            rem = max_matches - len(results)
            substs: list[dict[str, int]] = []
            self._ematch_in_class(pat, cid, {}, substs, rem, work_budget)
            for s in substs:
                results.append((cid, s))
                if len(results) >= max_matches:
                    break
        return results, (work_budget[0] <= 0)

    def _lookup_pattern_eclass(self, pat: Pattern, subst: dict[str, int]) -> int | None:
        """Zero-allocation check: return canonical e-class ID if `pat[subst]` is already in hashcons."""
        if pat.kind == "var":
            eid = subst.get(pat.op)
            return self.uf.find(eid) if eid is not None else None
        child_ids: list[int] = []
        for c in pat.children:
            ceid = self._lookup_pattern_eclass(c, subst)
            if ceid is None:
                return None
            child_ids.append(ceid)
        node = ENode(pat.op, tuple(child_ids), pat.literal)
        existing = self.hashcons.get(node)
        return self.uf.find(existing) if existing is not None else None

    def _instantiate_pattern_expr(self, pat: Pattern, subst_exprs: dict[str, Expr]) -> Expr:
        if pat.kind == "var":
            return subst_exprs[pat.op]
        if pat.op == "#int":
            return expr_int(int(pat.literal))  # type: ignore[arg-type]
        if pat.op == "#bool":
            return expr_bool(bool(pat.literal))
        if pat.op == "#sym":
            return expr_sym(str(pat.literal))
        return Expr(
            pat.op,
            tuple(self._instantiate_pattern_expr(c, subst_exprs) for c in pat.children),
            pat.literal,
        )

    # -----------------------------------------------------------------------
    # Equality Saturation Loop with `egg`-Style Backoff Scheduler
    # -----------------------------------------------------------------------
    def saturate(
        self,
        rules: Sequence[RewriteRule],
        *,
        max_iters: int = DEFAULT_MAX_ITERS,
        max_nodes: int | None = None,
        max_eclasses: int | None = None,
        max_matches_per_iter: int = DEFAULT_MAX_MATCHES_PER_ITER,
        stop_when_equiv: tuple[int, int] | None = None,
        use_backoff: bool = True,
    ) -> SaturationStats:
        if max_nodes is not None:
            self.max_nodes = max_nodes
        if max_eclasses is not None:
            self.max_eclasses = max_eclasses

        if not self.clean:
            self.rebuild()

        if stop_when_equiv is not None:
            a, b = stop_when_equiv
            if self.uf.find(a) == self.uf.find(b):
                return SaturationStats(
                    iterations=0,
                    saturated=False,
                    stop_reason="proved",
                    eclasses=self.eclass_count(),
                    enodes=self.node_count(),
                    total_rewrites_applied=0,
                    unions=self.union_count,
                    rules_fired={},
                    backoff_bans=0,
                )

        ordered_rules = sorted(rules, key=lambda r: (r.priority, r.name))
        # Backoff scheduler state per rule (authentic `egg` BackoffScheduler)
        rule_match_limit: dict[str, int] = {r.name: 64 if r.is_expanding else 512 for r in ordered_rules}
        rule_ban_len: dict[str, int] = {r.name: 2 for r in ordered_rules}
        rule_banned_until: dict[str, int] = {r.name: 0 for r in ordered_rules}
        rules_fired: dict[str, int] = {}
        total_applied = 0
        backoff_bans = 0
        stop_reason = "iteration_limit"
        saturated = False
        iters_done = 0

        for iteration in range(1, max_iters + 1):
            iters_done = iteration

            # Phase 1: READ-ONLY E-Matching across all unbanned rules
            all_matches: list[tuple[RewriteRule, int, dict[str, int]]] = []
            iter_match_budget = max_matches_per_iter
            any_banned = False

            for rule in ordered_rules:
                if use_backoff and iteration < rule_banned_until[rule.name]:
                    any_banned = True
                    continue
                per_rule_cap = min(iter_match_budget, rule_match_limit[rule.name] + 1)
                if per_rule_cap <= 0:
                    break
                matches, work_exhausted = self.ematch(rule.lhs, per_rule_cap)
                if use_backoff and (len(matches) > rule_match_limit[rule.name] or work_exhausted):
                    # Ban exploding rule for ban_len iterations & double its threshold (egg BackoffScheduler)
                    rule_banned_until[rule.name] = iteration + rule_ban_len[rule.name]
                    rule_match_limit[rule.name] = min(rule_match_limit[rule.name] * 2, max_matches_per_iter)
                    rule_ban_len[rule.name] = min(rule_ban_len[rule.name] * 2, 16)
                    backoff_bans += 1
                    any_banned = True
                    continue
                for cid, subst in matches:
                    if rule.guard is not None and not rule.guard(self, subst):
                        continue
                    all_matches.append((rule, cid, subst))
                iter_match_budget -= len(matches)

            # Phase 2: WRITE — Apply matched rewrites with strict node/eclass caps
            unions_before = self.union_count
            nodes_before = self.node_count()
            classes_before = self.eclass_count()
            budget_hit: str | None = None

            try:
                for rule, cid, subst in all_matches:
                    target_root = self.uf.find(cid)
                    # Zero-allocation fast-skip when static RHS is already in the same e-class!
                    if rule.dynamic_rhs is None and rule.rhs is not None:
                        existing_rhs = self._lookup_pattern_eclass(rule.rhs, subst)
                        if existing_rhs is not None and existing_rhs == target_root:
                            continue

                    subst_exprs: dict[str, Expr] = {}
                    valid_subst = True
                    for vname, veid in subst.items():
                        vroot = self.uf.find(veid)
                        vec = self.classes.get(vroot)
                        if vec is None or vec.rep_term < 0:
                            valid_subst = False
                            break
                        subst_exprs[vname] = self.proof.terms[vec.rep_term]
                    if not valid_subst:
                        continue

                    if rule.dynamic_rhs is not None:
                        rhs_expr = rule.dynamic_rhs(self, subst, subst_exprs)
                        if rhs_expr is None:
                            continue
                    elif rule.rhs is not None:
                        rhs_expr = self._instantiate_pattern_expr(rule.rhs, subst_exprs)
                    else:
                        continue

                    if ast_depth(rhs_expr) > MAX_AST_DEPTH or ast_size(rhs_expr) > MAX_AST_NODES:
                        continue

                    lhs_expr = self._instantiate_pattern_expr(rule.lhs, subst_exprs)
                    lhs_eid, lhs_tid = self.add_expr(lhs_expr, enforce_budget=True)
                    # Ensure lhs_tid is tied to cid if needed
                    if self.uf.find(lhs_eid) != self.uf.find(cid):
                        continue
                    rhs_eid, rhs_tid = self.add_expr(rhs_expr, enforce_budget=True)
                    _, merged = self.union(cid, rhs_eid, rule=rule.name, lhs_tid=lhs_tid, rhs_tid=rhs_tid)
                    if merged:
                        total_applied += 1
                        rules_fired[rule.name] = rules_fired.get(rule.name, 0) + 1
            except _BudgetExceeded as b_exc:
                budget_hit = b_exc.reason

            # Phase 3: REBUILD — Restore congruence closure invariant
            self.rebuild()

            if stop_when_equiv is not None:
                a, b = stop_when_equiv
                if self.uf.find(a) == self.uf.find(b):
                    stop_reason = "proved"
                    break

            if budget_hit is not None:
                stop_reason = budget_hit
                break

            changed = (
                self.union_count != unions_before
                or self.node_count() != nodes_before
                or self.eclass_count() != classes_before
            )
            if not changed:
                if any_banned:
                    # Fast-forward ban timers so we never falsely claim saturation while rules are banned
                    min_ban = min(
                        (t for t in rule_banned_until.values() if t > iteration),
                        default=iteration,
                    )
                    shift = max(0, min_ban - iteration)
                    for rname in rule_banned_until:
                        if rule_banned_until[rname] > iteration:
                            rule_banned_until[rname] = max(iteration + 1, rule_banned_until[rname] - shift)
                    continue
                saturated = True
                stop_reason = "saturated"
                break

        return SaturationStats(
            iterations=iters_done,
            saturated=saturated,
            stop_reason=stop_reason,
            eclasses=self.eclass_count(),
            enodes=self.node_count(),
            total_rewrites_applied=total_applied,
            unions=self.union_count,
            rules_fired=dict(sorted(rules_fired.items())),
            backoff_bans=backoff_bans,
        )


# ---------------------------------------------------------------------------
# Bottom-Up Fixed-Point Cost & Depth Extractor (Provably Cycle-Free)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _ExtractEntry:
    score: float
    op_cost: float
    depth: int
    size: int
    tie_key: tuple[str, str, tuple[int, ...]]
    node: ENode

    def rank_tuple(self) -> tuple[float, int, int, tuple[str, str, tuple[int, ...]]]:
        return (round(self.score, 12), self.depth, self.size, self.tie_key)


class Extractor:
    """Monotone bottom-up Bellman-Ford fixed-point AST extractor over an E-Graph."""

    def __init__(
        self,
        egraph: EGraph,
        op_costs: dict[str, float],
        *,
        default_op_cost: float = 1.0,
        depth_weight: float = 0.0,
    ) -> None:
        self.egraph = egraph
        self.op_costs = op_costs
        self.default_op_cost = default_op_cost
        self.depth_weight = depth_weight
        self.best: dict[int, _ExtractEntry] = {}
        self._compute_fixed_point()

    def _node_op_cost(self, node: ENode) -> float:
        if node.op in self.op_costs:
            return self.op_costs[node.op]
        return self.default_op_cost

    def _compute_fixed_point(self) -> None:
        eg = self.egraph
        cids = sorted(eg.classes.keys())
        sorted_nodes: dict[int, list[ENode]] = {
            cid: sorted(eg.classes[cid].nodes.keys(), key=lambda n: n.sort_key()) for cid in cids
        }
        max_passes = len(cids) + 4
        for _ in range(max_passes):
            changed = False
            for cid in cids:
                for node in sorted_nodes[cid]:
                    if not all(c in self.best for c in node.children):
                        continue
                    child_entries = [self.best[c] for c in node.children]
                    op_cost = self._node_op_cost(node) + sum(ce.op_cost for ce in child_entries)
                    depth = 0 if not child_entries else 1 + max(ce.depth for ce in child_entries)
                    size = 1 + sum(ce.size for ce in child_entries)
                    score = op_cost + self.depth_weight * depth
                    cand = _ExtractEntry(
                        score=score,
                        op_cost=op_cost,
                        depth=depth,
                        size=size,
                        tie_key=node.sort_key(),
                        node=node,
                    )
                    prev = self.best.get(cid)
                    if prev is None or cand.rank_tuple() < prev.rank_tuple():
                        self.best[cid] = cand
                        changed = True
            if not changed:
                break

    def extract(self, eid: int) -> tuple[Expr, float, int, int, int]:
        """Extract minimum-cost acyclic `Expr` for e-class `eid` and register it in `ProofTracker`.

        Returns `(expr, total_op_cost, depth, size, term_id)`.
        """
        root = self.egraph.find(eid)
        if root not in self.best:
            raise ValueError(f"Unable to extract acyclic expression for e-class {root}")

        def _build(cid: int, active: set[int]) -> tuple[Expr, int]:
            rcid = self.egraph.find(cid)
            if rcid in active:
                raise ValueError(f"Cycle encountered during extraction at e-class {rcid}")
            active.add(rcid)
            try:
                entry = self.best[rcid]
                node = entry.node
                child_exprs: list[Expr] = []
                for c in node.children:
                    ce, _ = _build(c, active)
                    child_exprs.append(ce)
                expr = Expr(node.op, tuple(child_exprs), node.literal)
                tid = self.egraph.proof.intern(expr)
                orig_tid = self.egraph.classes[rcid].nodes.get(node, -1)
                if tid >= 0 and orig_tid >= 0 and tid != orig_tid:
                    self.egraph.proof.add_edge(tid, orig_tid, "congruence", is_congruence=True)
                return expr, tid
            finally:
                active.remove(rcid)

        expr, tid = _build(root, set())
        entry = self.best[root]
        return expr, entry.op_cost, entry.depth, entry.size, tid


def expr_cost(expr: Expr, op_costs: dict[str, float], default_op_cost: float = 1.0) -> float:
    total = op_costs.get(expr.op, default_op_cost)
    for c in expr.children:
        total += expr_cost(c, op_costs, default_op_cost)
    return total


# ---------------------------------------------------------------------------
# Built-In Domain Cost Tables & Rewrite Rule Libraries
# ---------------------------------------------------------------------------
DEFAULT_ARITH_OP_COSTS: dict[str, float] = {
    "+": 1.0,
    "-": 1.0,
    "neg": 1.0,
    "*": 4.0,
    "/": 12.0,
    "%": 12.0,
    "<<": 1.0,
    ">>": 1.0,
    "&": 1.0,
    "|": 1.0,
    "^": 1.0,
    "~": 1.0,
    "#sym": 1.0,
    "#int": 1.0,
}

_ARITH_COST_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "add": ("+",),
    "sub": ("-",),
    "neg": ("neg",),
    "mul": ("*",),
    "div": ("/",),
    "mod": ("%",),
    "shift": ("<<", ">>"),
    "shl": ("<<",),
    "shr": (">>",),
    "band": ("&",),
    "bor": ("|",),
    "bxor": ("^",),
    "bnot": ("~",),
    "var": ("#sym",),
    "sym": ("#sym",),
    "const": ("#int",),
    "int": ("#int",),
}

DEFAULT_BOOL_OP_COSTS: dict[str, float] = {
    "and": 1.0,
    "or": 1.0,
    "xor": 1.0,
    "not": 1.0,
    "nand": 1.0,
    "nor": 1.0,
    "xnor": 1.0,
    "implies": 2.0,
    "iff": 2.0,
    "#sym": 0.0,
    "#bool": 0.0,
}

_BOOL_COST_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "&": ("and",),
    "&&": ("and",),
    "|": ("or",),
    "||": ("or",),
    "^": ("xor",),
    "~": ("not",),
    "!": ("not",),
    "->": ("implies",),
    "<->": ("iff",),
    "var": ("#sym",),
    "sym": ("#sym",),
    "const": ("#bool",),
    "bool": ("#bool",),
}


def _build_op_costs(
    raw_costs: Any,
    defaults: dict[str, float],
    aliases: dict[str, tuple[str, ...]],
) -> tuple[dict[str, float], float]:
    costs = dict(defaults)
    default_op_cost = 1.0
    if raw_costs is None:
        return costs, default_op_cost
    if not isinstance(raw_costs, dict):
        raise ValueError(f"Parameter 'op_costs' must be a dict, got {type(raw_costs).__name__}")
    if len(raw_costs) > 128:
        raise ValueError("Parameter 'op_costs' exceeds maximum 128 entries")
    for k, v in raw_costs.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("Keys in 'op_costs' must be non-empty strings")
        val = _as_nonneg_float(v, f"op_costs[{k!r}]", default=1.0, hi=1e6)
        ks = k.strip()
        kl = ks.lower()
        if kl == "default_op_cost":
            default_op_cost = val
        elif kl == "var_cost":
            costs["#sym"] = val
        elif kl == "const_cost":
            costs["#int"] = val
            costs["#bool"] = val
        elif kl in aliases:
            for target in aliases[kl]:
                costs[target] = val
        else:
            costs[ks] = val
    return costs, default_op_cost


def _is_power_of_two(n: int) -> int | None:
    if n <= 0 or (n & (n - 1)) != 0:
        return None
    k = n.bit_length() - 1
    if 1 <= k <= 30:
        return k
    return None


def _build_arithmetic_rules(
    *,
    enable_strength_reduction: bool = True,
    enable_factoring: bool = True,
    enable_commutativity_assoc: bool = True,
    assume_nonzero_divisors: bool = True,
) -> list[RewriteRule]:
    def _r(name: str, lhs_s: str, rhs_s: str, *, priority: int = 1, expanding: bool = False, guard: Any = None) -> RewriteRule:
        lhs_e = parse_expr(lhs_s, domain="arithmetic", syntax="sexpr", allow_patvars=True)
        rhs_e = parse_expr(rhs_s, domain="arithmetic", syntax="sexpr", allow_patvars=True)
        return RewriteRule(
            name=name,
            lhs=_expr_to_pattern(lhs_e, set(), explicit_qvars=True),
            rhs=_expr_to_pattern(rhs_e, set(), explicit_qvars=True),
            guard=guard,
            priority=priority,
            is_expanding=expanding,
        )

    def _is_nonzero(eg: EGraph, eid: int) -> bool:
        ec = eg.classes.get(eg.find(eid))
        if ec is None:
            return False
        if ec.data.const_int is not None:
            return ec.data.const_int != 0
        return assume_nonzero_divisors

    def _guard_nonzero(var: str) -> Callable[[EGraph, dict[str, int]], bool]:
        def _g(eg: EGraph, subst: dict[str, int]) -> bool:
            return _is_nonzero(eg, subst[var])
        return _g

    def _guard_exact_mul_div(eg: EGraph, subst: dict[str, int]) -> bool:
        eb = eg.find(subst["b"])
        ec_id = eg.find(subst["c"])
        ec_c = eg.classes.get(ec_id)
        if ec_c is None:
            return False
        if ec_c.data.const_int == 0:
            return False
        # Case 1: exact same divisor e-class `(a * b) / b` (with b nonzero)
        if eb == ec_id:
            return _is_nonzero(eg, ec_id)
        # Case 2: exact constant divisibility `const(b) % const(c) == 0`
        ec_b = eg.classes.get(eb)
        if ec_b is not None and ec_b.data.const_int is not None and ec_c.data.const_int is not None:
            return ec_c.data.const_int != 0 and (ec_b.data.const_int % ec_c.data.const_int == 0)
        return False

    def _guard_pos_consts(*var_names: str) -> Callable[[EGraph, dict[str, int]], bool]:
        def _g(eg: EGraph, subst: dict[str, int]) -> bool:
            for vn in var_names:
                ec = eg.classes.get(eg.find(subst[vn]))
                if ec is None or ec.data.const_int is None or ec.data.const_int <= 0:
                    return False
            return True
        return _g

    def _guard_nonneg_consts(*var_names: str) -> Callable[[EGraph, dict[str, int]], bool]:
        def _g(eg: EGraph, subst: dict[str, int]) -> bool:
            for vn in var_names:
                ec = eg.classes.get(eg.find(subst[vn]))
                if ec is None or ec.data.const_int is None or ec.data.const_int < 0 or ec.data.const_int > 30:
                    return False
            return True
        return _g

    rules: list[RewriteRule] = [
        # Priority 0: Shrinking & Cancellation Identities
        _r("add_zero_right", "(+ ?x 0)", "?x", priority=0),
        _r("add_zero_left", "(+ 0 ?x)", "?x", priority=0),
        _r("sub_zero", "(- ?x 0)", "?x", priority=0),
        _r("sub_self", "(- ?x ?x)", "0", priority=0),
        _r("zero_sub", "(- 0 ?x)", "(neg ?x)", priority=0),
        _r("neg_neg", "(neg (neg ?x))", "?x", priority=0),
        _r("add_neg_self", "(+ ?x (neg ?x))", "0", priority=0),
        _r("add_neg_self_l", "(+ (neg ?x) ?x)", "0", priority=0),
        _r("sub_add_cancel_r", "(- (+ ?x ?y) ?y)", "?x", priority=0),
        _r("sub_add_cancel_l", "(- (+ ?y ?x) ?y)", "?x", priority=0),
        _r("add_sub_cancel_r", "(+ (- ?x ?y) ?y)", "?x", priority=0),
        _r("add_sub_cancel_l", "(+ ?y (- ?x ?y))", "?x", priority=0),
        _r("mul_zero_right", "(* ?x 0)", "0", priority=0),
        _r("mul_zero_left", "(* 0 ?x)", "0", priority=0),
        _r("mul_one_right", "(* ?x 1)", "?x", priority=0),
        _r("mul_one_left", "(* 1 ?x)", "?x", priority=0),
        _r("mul_neg_one_right", "(* ?x -1)", "(neg ?x)", priority=0),
        _r("mul_neg_one_left", "(* -1 ?x)", "(neg ?x)", priority=0),
        _r("div_one", "(/ ?x 1)", "?x", priority=0),
        _r("zero_div", "(/ 0 ?x)", "0", priority=0, guard=_guard_nonzero("x")),
        _r("div_self", "(/ ?x ?x)", "1", priority=0, guard=_guard_nonzero("x")),
        _r("mod_one", "(% ?x 1)", "0", priority=0),
        _r("mod_self", "(% ?x ?x)", "0", priority=0, guard=_guard_nonzero("x")),
        _r("shl_zero", "(<< ?x 0)", "?x", priority=0),
        _r("shr_zero", "(>> ?x 0)", "?x", priority=0),
        _r("zero_shl", "(<< 0 ?k)", "0", priority=0, guard=_guard_nonneg_consts("k")),
        _r("zero_shr", "(>> 0 ?k)", "0", priority=0, guard=_guard_nonneg_consts("k")),
        _r("shl_shr_cancel", "(>> (<< ?x ?k) ?k)", "?x", priority=0, guard=_guard_nonneg_consts("k")),
        _r("band_zero_r", "(& ?x 0)", "0", priority=0),
        _r("band_zero_l", "(& 0 ?x)", "0", priority=0),
        _r("band_self", "(& ?x ?x)", "?x", priority=0),
        _r("band_neg_one_r", "(& ?x -1)", "?x", priority=0),
        _r("bor_zero_r", "(| ?x 0)", "?x", priority=0),
        _r("bor_self", "(| ?x ?x)", "?x", priority=0),
        _r("bor_neg_one_r", "(| ?x -1)", "-1", priority=0),
        _r("bxor_zero_r", "(^ ?x 0)", "?x", priority=0),
        _r("bxor_self", "(^ ?x ?x)", "0", priority=0),
        _r("bnot_bnot", "(~ (~ ?x))", "?x", priority=0),

        # Priority 1: Classic `egg` Division Reassociation & Shift/Div Combination
        _r("mul_div_reassoc", "(/ (* ?a ?b) ?c)", "(* ?a (/ ?b ?c))", priority=0, guard=_guard_exact_mul_div),
        _r("div_div_combine", "(/ (/ ?a ?b) ?c)", "(/ ?a (* ?b ?c))", priority=1, guard=_guard_pos_consts("b", "c")),
        _r("shl_shl_combine", "(<< (<< ?x ?a) ?b)", "(<< ?x (+ ?a ?b))", priority=1, guard=_guard_nonneg_consts("a", "b")),
        _r("shr_shr_combine", "(>> (>> ?x ?a) ?b)", "(>> ?x (+ ?a ?b))", priority=1, guard=_guard_nonneg_consts("a", "b")),
        _r("add_neg_to_sub", "(+ ?x (neg ?y))", "(- ?x ?y)", priority=1),
        _r("mul_neg_right", "(* ?x (neg ?y))", "(neg (* ?x ?y))", priority=1),
        _r("double_add_to_mul2", "(+ ?x ?x)", "(* ?x 2)", priority=1),
    ]

    if enable_factoring:
        rules.extend([
            _r("factor_left", "(+ (* ?a ?b) (* ?a ?c))", "(* ?a (+ ?b ?c))", priority=0),
            _r("factor_right", "(+ (* ?a ?c) (* ?b ?c))", "(* (+ ?a ?b) ?c)", priority=0),
            _r("factor_sub_left", "(- (* ?a ?b) (* ?a ?c))", "(* ?a (- ?b ?c))", priority=0),
            _r("factor_sub_right", "(- (* ?a ?c) (* ?b ?c))", "(* (- ?a ?b) ?c)", priority=0),
            _r("add_mul_one_r", "(+ (* ?a ?b) ?a)", "(* ?a (+ ?b 1))", priority=1),
            _r("sub_mul_one_r", "(- (* ?a ?b) ?a)", "(* ?a (- ?b 1))", priority=1),
            _r("distribute_left", "(* ?a (+ ?b ?c))", "(+ (* ?a ?b) (* ?a ?c))", priority=2, expanding=True),
            _r("distribute_right", "(* (+ ?a ?b) ?c)", "(+ (* ?a ?c) (* ?b ?c))", priority=2, expanding=True),
            _r("distribute_sub_left", "(* ?a (- ?b ?c))", "(- (* ?a ?b) (* ?a ?c))", priority=2, expanding=True),
        ])

    if enable_strength_reduction:
        # Dynamic power-of-two strength-reduction rules (bidirectional for `mul <-> shl`!)
        def _mul_pow2_applier(eg: EGraph, subst: dict[str, int], subst_exprs: dict[str, Expr]) -> Expr | None:
            ec = eg.classes.get(eg.find(subst["c"]))
            if ec is None or ec.data.const_int is None:
                return None
            k = _is_power_of_two(ec.data.const_int)
            if k is None:
                return None
            return expr_op("<<", subst_exprs["x"], expr_int(k))

        def _shl_to_mul_applier(eg: EGraph, subst: dict[str, int], subst_exprs: dict[str, Expr]) -> Expr | None:
            ec = eg.classes.get(eg.find(subst["k"]))
            if ec is None or ec.data.const_int is None:
                return None
            k = ec.data.const_int
            if not (1 <= k <= 20):
                return None
            return expr_op("*", subst_exprs["x"], expr_int(1 << k))

        def _div_pow2_applier(eg: EGraph, subst: dict[str, int], subst_exprs: dict[str, Expr]) -> Expr | None:
            ec = eg.classes.get(eg.find(subst["c"]))
            if ec is None or ec.data.const_int is None:
                return None
            k = _is_power_of_two(ec.data.const_int)
            if k is None:
                return None
            return expr_op(">>", subst_exprs["x"], expr_int(k))

        def _mod_pow2_applier(eg: EGraph, subst: dict[str, int], subst_exprs: dict[str, Expr]) -> Expr | None:
            ec = eg.classes.get(eg.find(subst["c"]))
            if ec is None or ec.data.const_int is None:
                return None
            k = _is_power_of_two(ec.data.const_int)
            if k is None:
                return None
            return expr_op("&", subst_exprs["x"], expr_int((1 << k) - 1))

        rules.extend([
            RewriteRule(
                name="mul_pow2_to_shl",
                lhs=pat_op("*", pat_var("x"), pat_var("c")),
                dynamic_rhs=_mul_pow2_applier,
                priority=1,
            ),
            RewriteRule(
                name="shl_to_mul_pow2",
                lhs=pat_op("<<", pat_var("x"), pat_var("k")),
                dynamic_rhs=_shl_to_mul_applier,
                priority=1,
            ),
            RewriteRule(
                name="div_pow2_to_shr",
                lhs=pat_op("/", pat_var("x"), pat_var("c")),
                dynamic_rhs=_div_pow2_applier,
                priority=1,
            ),
            RewriteRule(
                name="mod_pow2_to_and",
                lhs=pat_op("%", pat_var("x"), pat_var("c")),
                dynamic_rhs=_mod_pow2_applier,
                priority=1,
            ),
        ])

    if enable_commutativity_assoc:
        rules.extend([
            _r("add_comm", "(+ ?a ?b)", "(+ ?b ?a)", priority=2, expanding=True),
            _r("mul_comm", "(* ?a ?b)", "(* ?b ?a)", priority=2, expanding=True),
            _r("band_comm", "(& ?a ?b)", "(& ?b ?a)", priority=2, expanding=True),
            _r("bor_comm", "(| ?a ?b)", "(| ?b ?a)", priority=2, expanding=True),
            _r("bxor_comm", "(^ ?a ?b)", "(^ ?b ?a)", priority=2, expanding=True),
            _r("add_assoc_r", "(+ (+ ?a ?b) ?c)", "(+ ?a (+ ?b ?c))", priority=2, expanding=True),
            _r("add_assoc_l", "(+ ?a (+ ?b ?c))", "(+ (+ ?a ?b) ?c)", priority=2, expanding=True),
            _r("mul_assoc_r", "(* (* ?a ?b) ?c)", "(* ?a (* ?b ?c))", priority=2, expanding=True),
            _r("mul_assoc_l", "(* ?a (* ?b ?c))", "(* (* ?a ?b) ?c)", priority=2, expanding=True),
            _r("bxor_assoc_r", "(^ (^ ?a ?b) ?c)", "(^ ?a (^ ?b ?c))", priority=2, expanding=True),
            _r("bxor_assoc_l", "(^ ?a (^ ?b ?c))", "(^ (^ ?a ?b) ?c)", priority=2, expanding=True),
        ])

    return rules


def _build_boolean_rules() -> list[RewriteRule]:
    def _r(name: str, lhs_s: str, rhs_s: str, *, priority: int = 1, expanding: bool = False) -> RewriteRule:
        lhs_e = parse_expr(lhs_s, domain="boolean", syntax="sexpr", allow_patvars=True)
        rhs_e = parse_expr(rhs_s, domain="boolean", syntax="sexpr", allow_patvars=True)
        return RewriteRule(
            name=name,
            lhs=_expr_to_pattern(lhs_e, set(), explicit_qvars=True),
            rhs=_expr_to_pattern(rhs_e, set(), explicit_qvars=True),
            priority=priority,
            is_expanding=expanding,
        )

    return [
        # Priority 0: Shrinking Identities, Complements, Idempotence, Absorption, Double Negation, XOR Cancellation
        _r("double_neg", "(not (not ?a))", "?a", priority=0),
        _r("and_true_r", "(and ?a true)", "?a", priority=0),
        _r("and_true_l", "(and true ?a)", "?a", priority=0),
        _r("and_false_r", "(and ?a false)", "false", priority=0),
        _r("and_false_l", "(and false ?a)", "false", priority=0),
        _r("or_false_r", "(or ?a false)", "?a", priority=0),
        _r("or_false_l", "(or false ?a)", "?a", priority=0),
        _r("or_true_r", "(or ?a true)", "true", priority=0),
        _r("or_true_l", "(or true ?a)", "true", priority=0),
        _r("xor_false_r", "(xor ?a false)", "?a", priority=0),
        _r("xor_false_l", "(xor false ?a)", "?a", priority=0),
        _r("xor_true_r", "(xor ?a true)", "(not ?a)", priority=0),
        _r("xor_true_l", "(xor true ?a)", "(not ?a)", priority=0),
        _r("and_idem", "(and ?a ?a)", "?a", priority=0),
        _r("or_idem", "(or ?a ?a)", "?a", priority=0),
        _r("and_comp", "(and ?a (not ?a))", "false", priority=0),
        _r("or_comp", "(or ?a (not ?a))", "true", priority=0),
        _r("xor_self", "(xor ?a ?a)", "false", priority=0),
        _r("xor_comp", "(xor ?a (not ?a))", "true", priority=0),
        _r("xor_cancel_r", "(xor (xor ?a ?b) ?b)", "?a", priority=0),
        _r("absorb_or_and", "(or ?a (and ?a ?b))", "?a", priority=0),
        _r("absorb_and_or", "(and ?a (or ?a ?b))", "?a", priority=0),
        _r("absorb_or_not_and", "(or ?a (and (not ?a) ?b))", "(or ?a ?b)", priority=0),
        _r("absorb_and_not_or", "(and ?a (or (not ?a) ?b))", "(and ?a ?b)", priority=0),
        _r("absorb_not_or_and", "(or (not ?a) (and ?a ?b))", "(or (not ?a) ?b)", priority=0),
        _r("absorb_not_and_or", "(and (not ?a) (or ?a ?b))", "(and (not ?a) ?b)", priority=0),
        _r("consensus_or", "(or (or (and ?a ?b) (and (not ?a) ?c)) (and ?b ?c))", "(or (and ?a ?b) (and (not ?a) ?c))", priority=0),
        _r("factor_and_or", "(or (and ?a ?b) (and ?a ?c))", "(and ?a (or ?b ?c))", priority=0),
        _r("factor_or_and", "(and (or ?a ?b) (or ?a ?c))", "(or ?a (and ?b ?c))", priority=0),
        _r("factor_and_xor", "(xor (and ?a ?b) (and ?a ?c))", "(and ?a (xor ?b ?c))", priority=0),
        _r("xor_synth", "(or (and ?a (not ?b)) (and (not ?a) ?b))", "(xor ?a ?b)", priority=0),

        # Priority 1: De Morgan's Laws & Derived Gate Normalization
        _r("demorgan_and_push", "(not (and ?a ?b))", "(or (not ?a) (not ?b))", priority=1),
        _r("demorgan_or_push", "(not (or ?a ?b))", "(and (not ?a) (not ?b))", priority=1),
        _r("demorgan_and_pull", "(or (not ?a) (not ?b))", "(not (and ?a ?b))", priority=1),
        _r("demorgan_or_pull", "(and (not ?a) (not ?b))", "(not (or ?a ?b))", priority=1),
        _r("xor_not_push", "(xor (not ?a) ?b)", "(not (xor ?a ?b))", priority=1),
        _r("not_xor_pull", "(not (xor ?a ?b))", "(xor (not ?a) ?b)", priority=1),
        _r("implies_elim", "(implies ?a ?b)", "(or (not ?a) ?b)", priority=1),
        _r("iff_elim", "(iff ?a ?b)", "(not (xor ?a ?b))", priority=1),
        _r("nand_elim", "(nand ?a ?b)", "(not (and ?a ?b))", priority=1),
        _r("nor_elim", "(nor ?a ?b)", "(not (or ?a ?b))", priority=1),
        _r("xnor_elim", "(xnor ?a ?b)", "(not (xor ?a ?b))", priority=1),

        # Priority 2: Commutativity, Associativity & Distributivity (Backoff-protected)
        _r("and_comm", "(and ?a ?b)", "(and ?b ?a)", priority=2, expanding=True),
        _r("or_comm", "(or ?a ?b)", "(or ?b ?a)", priority=2, expanding=True),
        _r("xor_comm", "(xor ?a ?b)", "(xor ?b ?a)", priority=2, expanding=True),
        _r("and_assoc_r", "(and (and ?a ?b) ?c)", "(and ?a (and ?b ?c))", priority=2, expanding=True),
        _r("and_assoc_l", "(and ?a (and ?b ?c))", "(and (and ?a ?b) ?c)", priority=2, expanding=True),
        _r("or_assoc_r", "(or (or ?a ?b) ?c)", "(or ?a (or ?b ?c))", priority=2, expanding=True),
        _r("or_assoc_l", "(or ?a (or ?b ?c))", "(or (or ?a ?b) ?c)", priority=2, expanding=True),
        _r("xor_assoc_r", "(xor (xor ?a ?b) ?c)", "(xor ?a (xor ?b ?c))", priority=2, expanding=True),
        _r("xor_assoc_l", "(xor ?a (xor ?b ?c))", "(xor (xor ?a ?b) ?c)", priority=2, expanding=True),
        _r("dist_and_or", "(and ?a (or ?b ?c))", "(or (and ?a ?b) (and ?a ?c))", priority=2, expanding=True),
        _r("dist_or_and", "(or ?a (and ?b ?c))", "(and (or ?a ?b) (or ?a ?c))", priority=2, expanding=True),
        _r("dist_and_xor", "(and ?a (xor ?b ?c))", "(xor (and ?a ?b) (and ?a ?c))", priority=2, expanding=True),
        _r("xor_expand", "(xor ?a ?b)", "(or (and ?a (not ?b)) (and (not ?a) ?b))", priority=2, expanding=True),
    ]


def _parse_user_rules(
    raw_rules: Any,
    *,
    domain: str,
    syntax: str = "auto",
    strict_question_vars: bool = False,
    constants: set[str] | None = None,
) -> tuple[list[RewriteRule], list[dict[str, Any]]]:
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("Parameter 'rules' must be a non-empty list of rewrite rules")
    if len(raw_rules) > MAX_RULES:
        raise ValueError(f"Parameter 'rules' exceeds maximum rule limit ({MAX_RULES})")

    const_set = set(constants or ())
    compiled: list[RewriteRule] = []
    summaries: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_rules):
        explicit_vars: set[str] = set()
        if isinstance(item, str):
            name = f"rule_{idx + 1}"
            lhs_s, rhs_s, bidir = _split_rule_string(item)
        elif isinstance(item, dict):
            raw_name = item.get("name")
            name = _as_str(raw_name, f"rules[{idx}].name", default=f"rule_{idx + 1}", max_len=64)
            if "rule" in item and isinstance(item["rule"], str):
                lhs_s, rhs_s, bidir_str = _split_rule_string(item["rule"])
                bidir = _as_bool(item.get("bidirectional"), f"rules[{idx}].bidirectional", default=bidir_str)
            else:
                lhs_s = _as_str(item.get("lhs"), f"rules[{idx}].lhs", max_len=MAX_EXPR_CHARS)
                rhs_s = _as_str(item.get("rhs"), f"rules[{idx}].rhs", max_len=MAX_EXPR_CHARS)
                bidir = _as_bool(item.get("bidirectional"), f"rules[{idx}].bidirectional", default=False)
            if "vars" in item and item["vars"] is not None:
                if not isinstance(item["vars"], list) or not all(isinstance(v, str) and v.strip() for v in item["vars"]):
                    raise ValueError(f"rules[{idx}].vars must be a list of non-empty strings")
                explicit_vars = {v.strip().lstrip("?") for v in item["vars"]}
        else:
            raise ValueError(f"rules[{idx}] must be a string or dict, got {type(item).__name__}")

        lhs_expr = parse_expr(lhs_s, domain=domain, syntax=syntax, allow_patvars=True)
        rhs_expr = parse_expr(rhs_s, domain=domain, syntax=syntax, allow_patvars=True)

        lhs_syms = set(collect_symbols(lhs_expr))
        rhs_syms = set(collect_symbols(rhs_expr))
        has_qvars = any(s.startswith("?") for s in (lhs_syms | rhs_syms))

        def _make_pair(a_expr: Expr, b_expr: Expr, rname: str) -> RewriteRule:
            a_syms = set(collect_symbols(a_expr))
            b_syms = set(collect_symbols(b_expr))
            if has_qvars or strict_question_vars:
                a_pat = _expr_to_pattern(a_expr, explicit_vars, explicit_qvars=True)
                b_pat = _expr_to_pattern(b_expr, explicit_vars, explicit_qvars=True)
            elif explicit_vars:
                a_pat = _expr_to_pattern(a_expr, explicit_vars, explicit_qvars=False)
                b_pat = _expr_to_pattern(b_expr, explicit_vars, explicit_qvars=False)
            else:
                # Implicit pattern variables when LHS is compound; bare atom LHS stays literal symbol
                if a_expr.op in ("#sym", "#int", "#bool"):
                    inferred_vars: set[str] = set()
                else:
                    inferred_vars = {s for s in a_syms if s not in const_set}
                a_pat = _expr_to_pattern(a_expr, inferred_vars, explicit_qvars=False)
                b_pat = _expr_to_pattern(b_expr, inferred_vars, explicit_qvars=False)

            lhs_pvars = pattern_vars(a_pat)
            rhs_pvars = pattern_vars(b_pat)
            unbound = sorted(rhs_pvars - lhs_pvars)
            if unbound:
                raise ValueError(
                    f"Unbound pattern variable(s) {unbound} on RHS of rule '{rname}' "
                    f"(every RHS pattern variable must appear in LHS)"
                )
            expanding = ast_size(b_expr) >= ast_size(a_expr)
            prio = 2 if expanding else 0
            return RewriteRule(name=rname, lhs=a_pat, rhs=b_pat, priority=prio, is_expanding=expanding)

        fwd_rule = _make_pair(lhs_expr, rhs_expr, f"{name}_fwd" if bidir else name)
        compiled.append(fwd_rule)
        summaries.append({
            "name": fwd_rule.name,
            "lhs": format_sexpr(lhs_expr),
            "rhs": format_sexpr(rhs_expr),
            "pattern_vars": sorted(pattern_vars(fwd_rule.lhs)),
            "expanding": fwd_rule.is_expanding,
        })
        if bidir:
            rev_rule = _make_pair(rhs_expr, lhs_expr, f"{name}_rev")
            compiled.append(rev_rule)
            summaries.append({
                "name": rev_rule.name,
                "lhs": format_sexpr(rhs_expr),
                "rhs": format_sexpr(lhs_expr),
                "pattern_vars": sorted(pattern_vars(rev_rule.lhs)),
                "expanding": rev_rule.is_expanding,
            })

    return compiled, summaries


# ---------------------------------------------------------------------------
# Independent Semantic Evaluators & Counterexample Cross-Checkers
# ---------------------------------------------------------------------------
def _eval_arithmetic_expr(expr: Expr, env: dict[str, int]) -> int | None:
    if expr.op == "#int":
        return int(expr.literal)  # type: ignore[arg-type]
    if expr.op == "#sym":
        return env.get(str(expr.literal))
    vals: list[int] = []
    for c in expr.children:
        cv = _eval_arithmetic_expr(c, env)
        if cv is None:
            return None
        vals.append(cv)
    return _const_fold_arith(expr.op, tuple(vals))


def _eval_boolean_expr(expr: Expr, env: dict[str, bool]) -> bool | None:
    if expr.op == "#bool":
        return bool(expr.literal)
    if expr.op == "#sym":
        return env.get(str(expr.literal))
    vals: list[bool] = []
    for c in expr.children:
        cv = _eval_boolean_expr(c, env)
        if cv is None:
            return None
        vals.append(cv)
    return _const_fold_bool(expr.op, tuple(vals))


def _crosscheck_arithmetic(
    lhs: Expr,
    rhs: Expr,
    *,
    seed: int = 42,
    trials: int = DEFAULT_EVAL_TRIALS,
) -> dict[str, Any]:
    vars_list = sorted(set(collect_symbols(lhs)) | set(collect_symbols(rhs)))
    rng = random.Random(seed)
    corner_pool = [-7, -4, -3, -2, -1, 0, 1, 2, 3, 4, 7]

    assignments: list[dict[str, int]] = []
    if not vars_list:
        assignments.append({})
    else:
        # Uniform corner points
        for cval in corner_pool:
            assignments.append({v: cval for v in vars_list})
        # Distinct corner assignments
        for idx in range(min(12, trials)):
            assignments.append({v: corner_pool[(idx + j * 3) % len(corner_pool)] for j, v in enumerate(vars_list)})
        # Seeded random assignments
        while len(assignments) < trials:
            assignments.append({v: rng.randint(-50, 50) for v in vars_list})
        assignments = assignments[:trials]

    evaluated = 0
    skipped_undef = 0
    mismatches = 0
    counterexample: dict[str, Any] | None = None

    for env in assignments:
        vl = _eval_arithmetic_expr(lhs, env)
        vr = _eval_arithmetic_expr(rhs, env)
        if vl is None or vr is None:
            skipped_undef += 1
            continue
        evaluated += 1
        if vl != vr:
            mismatches += 1
            if counterexample is None:
                counterexample = {
                    "assignment": env,
                    "lhs_value": vl,
                    "rhs_value": vr,
                }

    return {
        "checked": True,
        "method": "seeded_randomized_and_corner_int_eval",
        "variables": vars_list,
        "trials_attempted": len(assignments),
        "trials_evaluated": evaluated,
        "skipped_undefined": skipped_undef,
        "mismatches": mismatches,
        "passed": evaluated > 0 and mismatches == 0,
        "counterexample": counterexample,
    }


def _crosscheck_boolean(
    lhs: Expr,
    rhs: Expr,
    *,
    seed: int = 42,
    trials: int = DEFAULT_EVAL_TRIALS,
) -> dict[str, Any]:
    vars_list = sorted(set(collect_symbols(lhs)) | set(collect_symbols(rhs)))
    n_vars = len(vars_list)
    mismatches = 0
    counterexample: dict[str, Any] | None = None

    if n_vars <= MAX_EXHAUSTIVE_BOOL_VARS:
        total = 1 << n_vars
        method = "exhaustive_truth_table"
        for mask in range(total):
            env = {v: bool((mask >> i) & 1) for i, v in enumerate(vars_list)}
            vl = _eval_boolean_expr(lhs, env)
            vr = _eval_boolean_expr(rhs, env)
            if vl is None or vr is None:
                return {
                    "checked": False,
                    "method": "unavailable_uninterpreted_ops",
                    "variables": vars_list,
                    "total_assignments": 0,
                    "mismatches": 0,
                    "passed": False,
                    "counterexample": None,
                }
            if vl != vr:
                mismatches += 1
                if counterexample is None:
                    counterexample = {"assignment": env, "lhs_value": vl, "rhs_value": vr}
        return {
            "checked": True,
            "method": method,
            "variables": vars_list,
            "total_assignments": total,
            "mismatches": mismatches,
            "passed": mismatches == 0,
            "counterexample": counterexample,
        }

    # Randomized check for > 8 boolean variables
    rng = random.Random(seed)
    n_trials = max(trials, 256)
    method = "seeded_randomized_boolean_eval"
    for _ in range(n_trials):
        env = {v: bool(rng.getrandbits(1)) for v in vars_list}
        vl = _eval_boolean_expr(lhs, env)
        vr = _eval_boolean_expr(rhs, env)
        if vl is None or vr is None:
            return {
                "checked": False,
                "method": "unavailable_uninterpreted_ops",
                "variables": vars_list,
                "total_assignments": 0,
                "mismatches": 0,
                "passed": False,
                "counterexample": None,
            }
        if vl != vr:
            mismatches += 1
            if counterexample is None:
                counterexample = {"assignment": env, "lhs_value": vl, "rhs_value": vr}
    return {
        "checked": True,
        "method": method,
        "variables": vars_list,
        "total_assignments": n_trials,
        "mismatches": mismatches,
        "passed": mismatches == 0,
        "counterexample": counterexample,
    }


def _detect_theory(lhs_str: str, rhs_str: str) -> str:
    combined = f" {lhs_str} {rhs_str} "
    low = combined.lower()
    has_arith_ops = any(tok in low for tok in ("+", "*", "/", "%", "<<", ">>"))
    # Bare `-` that is not part of `->` or `<->` indicates arithmetic subtraction/negation
    cleaned_arrows = low.replace("<->", " ").replace("->", " ")
    if "-" in cleaned_arrows:
        has_arith_ops = True
    has_non_bool_digits = any(ch in low for ch in "23456789")
    if has_arith_ops or has_non_bool_digits:
        return "arithmetic"
    has_bool_markers = any(
        tok in low
        for tok in (
            "&&", "||", "!", "<->", "->", "&", "|", "~", "^",
            " true ", " false ", "(true", "(false", "true)", "false)",
            "(and ", "(or ", "(not ", "(xor ",
            " and ", " or ", " not ", " xor ",
            "implies", "nand", "nor", "xnor", "iff",
        )
    )
    if has_bool_markers:
        return "boolean"
    return "arithmetic"


# ---------------------------------------------------------------------------
# Mode 1: `optimize_arithmetic_ir`
# ---------------------------------------------------------------------------
def solve_optimize_arithmetic_ir(params: dict[str, Any]) -> dict[str, Any]:
    expr_str = _as_str(params.get("expr"), "expr", max_len=MAX_EXPR_CHARS)
    syntax = _as_str(params.get("syntax"), "syntax", default="auto").lower()
    max_iters = _as_int(params.get("max_iters"), "max_iters", default=DEFAULT_MAX_ITERS, lo=1, hi=HARD_MAX_ITERS)
    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=DEFAULT_MAX_NODES, lo=8, hi=HARD_MAX_NODES)
    max_eclasses = _as_int(params.get("max_eclasses"), "max_eclasses", default=DEFAULT_MAX_ECLASSES, lo=4, hi=HARD_MAX_ECLASSES)
    max_matches = _as_int(
        params.get("max_matches_per_iter"),
        "max_matches_per_iter",
        default=DEFAULT_MAX_MATCHES_PER_ITER,
        lo=16,
        hi=HARD_MAX_MATCHES_PER_ITER,
    )
    enable_sr = _as_bool(params.get("enable_strength_reduction"), "enable_strength_reduction", default=True)
    enable_factor = _as_bool(params.get("enable_factoring"), "enable_factoring", default=True)
    enable_ac = _as_bool(params.get("enable_commutativity_assoc"), "enable_commutativity_assoc", default=True)
    assume_nz = _as_bool(params.get("assume_nonzero_divisors"), "assume_nonzero_divisors", default=True)
    verify_eval = _as_bool(params.get("verify_random_eval"), "verify_random_eval", default=True)
    seed = _as_int(params.get("seed"), "seed", default=42, lo=0, hi=2**31 - 1)
    depth_weight = _as_nonneg_float(params.get("depth_weight"), "depth_weight", default=0.0, hi=1e4)

    op_costs, default_op_cost = _build_op_costs(params.get("op_costs"), DEFAULT_ARITH_OP_COSTS, _ARITH_COST_KEY_ALIASES)
    input_ast = parse_expr(expr_str, domain="arithmetic", syntax=syntax)

    if ast_size(input_ast) > max_nodes:
        return _fail(f"Input expression size ({ast_size(input_ast)}) exceeds max_nodes ({max_nodes})")

    eg = EGraph(
        domain="arithmetic",
        enable_constant_folding=True,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
    )
    try:
        root_eid, orig_tid = eg.add_expr(input_ast, enforce_budget=True)
    except _BudgetExceeded as exc:
        return _fail(f"Input expression exceeded E-Graph budget ({exc.reason})")
    eg.rebuild()

    rules = _build_arithmetic_rules(
        enable_strength_reduction=enable_sr,
        enable_factoring=enable_factor,
        enable_commutativity_assoc=enable_ac,
        assume_nonzero_divisors=assume_nz,
    )
    stats = eg.saturate(
        rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
        max_matches_per_iter=max_matches,
    )

    extractor = Extractor(eg, op_costs, default_op_cost=default_op_cost, depth_weight=depth_weight)
    opt_ast, opt_cost, opt_depth, opt_size, opt_tid = extractor.extract(root_eid)

    orig_cost = expr_cost(input_ast, op_costs, default_op_cost)
    orig_size = ast_size(input_ast)
    orig_depth = ast_depth(input_ast)
    cost_red = orig_cost - opt_cost
    cost_red_pct = (100.0 * cost_red / orig_cost) if orig_cost > 0.0 else 0.0

    proof_trace, proof_verified, proof_truncated = eg.proof.explain(orig_tid, opt_tid, "arithmetic")
    eval_check = (
        _crosscheck_arithmetic(input_ast, opt_ast, seed=seed, trials=DEFAULT_EVAL_TRIALS)
        if verify_eval
        else {"checked": False, "passed": True, "mismatches": 0, "counterexample": None}
    )
    inv_ok, inv_msg = eg.verify_invariants()

    return {
        "ok": True,
        "mode": "optimize_arithmetic_ir",
        "input_expr": format_infix(input_ast, "arithmetic"),
        "input_sexpr": format_sexpr(input_ast),
        "optimized_expr": format_infix(opt_ast, "arithmetic"),
        "optimized_sexpr": format_sexpr(opt_ast),
        "original_cost": orig_cost,
        "optimized_cost": opt_cost,
        "cost_reduction": cost_red,
        "cost_reduction_pct": round(cost_red_pct, 4),
        "original_ast_size": orig_size,
        "optimized_ast_size": opt_size,
        "original_depth": orig_depth,
        "optimized_depth": opt_depth,
        "saturated": stats.saturated,
        "stop_reason": stats.stop_reason,
        "budget_respected": (
            stats.enodes <= max_nodes
            and stats.eclasses <= max_eclasses
            and stats.iterations <= max_iters
        ),
        "invariants_verified": inv_ok,
        "invariants_detail": inv_msg,
        "egraph_stats": {
            "iterations": stats.iterations,
            "eclasses": stats.eclasses,
            "enodes": stats.enodes,
            "total_rewrites_applied": stats.total_rewrites_applied,
            "unions": stats.unions,
            "backoff_bans": stats.backoff_bans,
            "rules_fired": stats.rules_fired,
        },
        "proof_steps": len(proof_trace),
        "proof_verified": proof_verified,
        "proof_truncated": proof_truncated,
        "proof_trace": proof_trace,
        "eval_crosscheck": eval_check,
        "op_costs": op_costs,
    }


# ---------------------------------------------------------------------------
# Mode 2: `optimize_boolean_circuit`
# ---------------------------------------------------------------------------
def solve_optimize_boolean_circuit(params: dict[str, Any]) -> dict[str, Any]:
    expr_str = _as_str(params.get("expr"), "expr", max_len=MAX_EXPR_CHARS)
    syntax = _as_str(params.get("syntax"), "syntax", default="auto").lower()
    max_iters = _as_int(params.get("max_iters"), "max_iters", default=DEFAULT_MAX_ITERS, lo=1, hi=HARD_MAX_ITERS)
    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=2500, lo=8, hi=HARD_MAX_NODES)
    max_eclasses = _as_int(params.get("max_eclasses"), "max_eclasses", default=1200, lo=4, hi=HARD_MAX_ECLASSES)
    max_matches = _as_int(
        params.get("max_matches_per_iter"),
        "max_matches_per_iter",
        default=DEFAULT_MAX_MATCHES_PER_ITER,
        lo=16,
        hi=HARD_MAX_MATCHES_PER_ITER,
    )
    depth_weight = _as_nonneg_float(params.get("depth_weight"), "depth_weight", default=0.0, hi=1e4)
    verify_tt = _as_bool(params.get("verify_truth_table"), "verify_truth_table", default=True)
    seed = _as_int(params.get("seed"), "seed", default=42, lo=0, hi=2**31 - 1)

    op_costs, default_op_cost = _build_op_costs(params.get("op_costs"), DEFAULT_BOOL_OP_COSTS, _BOOL_COST_KEY_ALIASES)
    input_ast = parse_expr(expr_str, domain="boolean", syntax=syntax)

    if ast_size(input_ast) > max_nodes:
        return _fail(f"Input boolean circuit size ({ast_size(input_ast)}) exceeds max_nodes ({max_nodes})")

    eg = EGraph(
        domain="boolean",
        enable_constant_folding=True,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
    )
    try:
        root_eid, orig_tid = eg.add_expr(input_ast, enforce_budget=True)
    except _BudgetExceeded as exc:
        return _fail(f"Input boolean circuit exceeded E-Graph budget ({exc.reason})")
    eg.rebuild()

    rules = _build_boolean_rules()
    stats = eg.saturate(
        rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
        max_matches_per_iter=max_matches,
    )

    extractor = Extractor(eg, op_costs, default_op_cost=default_op_cost, depth_weight=depth_weight)
    opt_ast, opt_cost, opt_depth, opt_size, opt_tid = extractor.extract(root_eid)

    orig_cost = expr_cost(input_ast, op_costs, default_op_cost)
    orig_gates = tree_gate_count(input_ast)
    opt_gates = tree_gate_count(opt_ast)
    orig_dag_gates = dag_gate_count(input_ast)
    opt_dag_gates = dag_gate_count(opt_ast)
    orig_depth = ast_depth(input_ast)
    cost_red = orig_cost - opt_cost
    cost_red_pct = (100.0 * cost_red / orig_cost) if orig_cost > 0.0 else 0.0

    proof_trace, proof_verified, proof_truncated = eg.proof.explain(orig_tid, opt_tid, "boolean")
    tt_check = (
        _crosscheck_boolean(input_ast, opt_ast, seed=seed, trials=DEFAULT_EVAL_TRIALS)
        if verify_tt
        else {"checked": False, "passed": True, "mismatches": 0, "counterexample": None}
    )
    inv_ok, inv_msg = eg.verify_invariants()

    return {
        "ok": True,
        "mode": "optimize_boolean_circuit",
        "input_expr": format_infix(input_ast, "boolean"),
        "input_sexpr": format_sexpr(input_ast),
        "optimized_expr": format_infix(opt_ast, "boolean"),
        "optimized_sexpr": format_sexpr(opt_ast),
        "original_gate_count": orig_gates,
        "optimized_gate_count": opt_gates,
        "gate_reduction": orig_gates - opt_gates,
        "original_dag_gate_count": orig_dag_gates,
        "optimized_dag_gate_count": opt_dag_gates,
        "original_depth": orig_depth,
        "optimized_depth": opt_depth,
        "depth_reduction": orig_depth - opt_depth,
        "original_cost": orig_cost,
        "optimized_cost": opt_cost,
        "cost_reduction": cost_red,
        "cost_reduction_pct": round(cost_red_pct, 4),
        "optimized_ast_size": opt_size,
        "saturated": stats.saturated,
        "stop_reason": stats.stop_reason,
        "budget_respected": (
            stats.enodes <= max_nodes
            and stats.eclasses <= max_eclasses
            and stats.iterations <= max_iters
        ),
        "invariants_verified": inv_ok,
        "invariants_detail": inv_msg,
        "egraph_stats": {
            "iterations": stats.iterations,
            "eclasses": stats.eclasses,
            "enodes": stats.enodes,
            "total_rewrites_applied": stats.total_rewrites_applied,
            "unions": stats.unions,
            "backoff_bans": stats.backoff_bans,
            "rules_fired": stats.rules_fired,
        },
        "proof_steps": len(proof_trace),
        "proof_verified": proof_verified,
        "proof_truncated": proof_truncated,
        "proof_trace": proof_trace,
        "truth_table_verification": tt_check,
        "op_costs": op_costs,
    }


# ---------------------------------------------------------------------------
# Mode 3: `prove_equivalence`
# ---------------------------------------------------------------------------
def solve_prove_equivalence(params: dict[str, Any]) -> dict[str, Any]:
    lhs_str = _as_str(params.get("lhs"), "lhs", max_len=MAX_EXPR_CHARS)
    rhs_str = _as_str(params.get("rhs"), "rhs", max_len=MAX_EXPR_CHARS)
    syntax = _as_str(params.get("syntax"), "syntax", default="auto").lower()
    raw_theory = _as_str(params.get("theory"), "theory", default="auto").lower()
    raw_rules = params.get("rules")
    max_iters = _as_int(params.get("max_iters"), "max_iters", default=DEFAULT_MAX_ITERS, lo=1, hi=HARD_MAX_ITERS)
    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=3000, lo=8, hi=HARD_MAX_NODES)
    max_eclasses = _as_int(params.get("max_eclasses"), "max_eclasses", default=1500, lo=4, hi=HARD_MAX_ECLASSES)
    max_matches = _as_int(
        params.get("max_matches_per_iter"),
        "max_matches_per_iter",
        default=DEFAULT_MAX_MATCHES_PER_ITER,
        lo=16,
        hi=HARD_MAX_MATCHES_PER_ITER,
    )
    eval_trials = _as_int(params.get("eval_trials"), "eval_trials", default=DEFAULT_EVAL_TRIALS, lo=1, hi=MAX_EVAL_TRIALS)
    seed = _as_int(params.get("seed"), "seed", default=42, lo=0, hi=2**31 - 1)
    assume_nz = _as_bool(params.get("assume_nonzero_divisors"), "assume_nonzero_divisors", default=True)
    strict_qvars = _as_bool(params.get("strict_question_vars"), "strict_question_vars", default=False)

    if raw_theory == "auto":
        if raw_rules is not None and params.get("include_builtin_rules") is False:
            theory = "custom"
        else:
            theory = _detect_theory(lhs_str, rhs_str)
    elif raw_theory in ("arithmetic", "bitvector", "boolean", "custom"):
        theory = raw_theory
    else:
        return _fail(
            f"Unknown theory '{raw_theory}'; expected one of: auto, arithmetic, bitvector, boolean, custom"
        )

    parse_domain = "boolean" if theory == "boolean" else ("custom" if theory == "custom" else "arithmetic")
    include_builtin = _as_bool(
        params.get("include_builtin_rules"),
        "include_builtin_rules",
        default=(theory != "custom"),
    )

    lhs_ast = parse_expr(lhs_str, domain=parse_domain, syntax=syntax)
    rhs_ast = parse_expr(rhs_str, domain=parse_domain, syntax=syntax)

    if ast_size(lhs_ast) + ast_size(rhs_ast) > max_nodes:
        return _fail("Combined LHS + RHS AST size exceeds max_nodes budget")

    rules: list[RewriteRule] = []
    if include_builtin:
        if theory == "boolean":
            rules.extend(_build_boolean_rules())
        elif theory in ("arithmetic", "bitvector"):
            rules.extend(
                _build_arithmetic_rules(
                    enable_strength_reduction=True,
                    enable_factoring=True,
                    enable_commutativity_assoc=True,
                    assume_nonzero_divisors=assume_nz,
                )
            )
    if raw_rules is not None:
        raw_consts = params.get("constants")
        const_set: set[str] = set()
        if raw_consts is not None:
            if not isinstance(raw_consts, list) or not all(isinstance(c, str) for c in raw_consts):
                return _fail("Parameter 'constants' must be a list of strings")
            const_set = {c.strip() for c in raw_consts if c.strip()}
        user_rules, _ = _parse_user_rules(
            raw_rules,
            domain=parse_domain,
            syntax=syntax,
            strict_question_vars=strict_qvars,
            constants=const_set,
        )
        rules.extend(user_rules)

    if not rules:
        return _fail("No rewrite rules available for prove_equivalence (specify built-in theory or 'rules')")

    enable_cf = _as_bool(
        params.get("enable_constant_folding"),
        "enable_constant_folding",
        default=(theory != "custom"),
    )
    eg = EGraph(
        domain=parse_domain,
        enable_constant_folding=enable_cf,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
    )
    try:
        lhs_eid, lhs_tid = eg.add_expr(lhs_ast, enforce_budget=True)
        rhs_eid, rhs_tid = eg.add_expr(rhs_ast, enforce_budget=True)
    except _BudgetExceeded as exc:
        return _fail(f"Input expressions exceeded E-Graph budget ({exc.reason})")
    eg.rebuild()

    stats = eg.saturate(
        rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
        max_matches_per_iter=max_matches,
        stop_when_equiv=(lhs_eid, rhs_eid),
    )

    lhs_root = eg.find(lhs_eid)
    rhs_root = eg.find(rhs_eid)
    equivalent = lhs_root == rhs_root

    proof_trace: list[dict[str, Any]] = []
    proof_verified = False
    proof_truncated = False
    if equivalent:
        proof_trace, proof_verified, proof_truncated = eg.proof.explain(lhs_tid, rhs_tid, parse_domain)

    # Independent semantic evaluation sanity cross-check
    if theory == "boolean":
        eval_check = _crosscheck_boolean(lhs_ast, rhs_ast, seed=seed, trials=eval_trials)
    elif theory in ("arithmetic", "bitvector"):
        eval_check = _crosscheck_arithmetic(lhs_ast, rhs_ast, seed=seed, trials=eval_trials)
    else:
        eval_check = {
            "checked": False,
            "method": "skipped_custom_uninterpreted_theory",
            "variables": sorted(set(collect_symbols(lhs_ast)) | set(collect_symbols(rhs_ast))),
            "mismatches": 0,
            "passed": None,
            "counterexample": None,
        }

    counterexample = eval_check.get("counterexample")
    if equivalent:
        if eval_check.get("checked") and eval_check.get("mismatches", 0) > 0:
            verdict = "PROVED_UNDER_CUSTOM_RULES_WITH_SEMANTIC_CONFLICT"
        else:
            verdict = "PROVED_EQUIVALENT"
    elif counterexample is not None:
        verdict = "DISPROVED_COUNTEREXAMPLE"
    else:
        verdict = "INCONCLUSIVE"

    inv_ok, inv_msg = eg.verify_invariants()
    shared_nodes = len(eg.classes[lhs_root].nodes) if equivalent and lhs_root in eg.classes else 0

    return {
        "ok": True,
        "mode": "prove_equivalence",
        "theory": theory,
        "lhs_expr": format_infix(lhs_ast, parse_domain),
        "rhs_expr": format_infix(rhs_ast, parse_domain),
        "lhs_sexpr": format_sexpr(lhs_ast),
        "rhs_sexpr": format_sexpr(rhs_ast),
        "equivalent": equivalent,
        "verdict": verdict,
        "lhs_eclass_id": lhs_root,
        "rhs_eclass_id": rhs_root,
        "shared_eclass_nodes": shared_nodes,
        "saturated": stats.saturated,
        "stop_reason": stats.stop_reason,
        "budget_respected": (
            stats.enodes <= max_nodes
            and stats.eclasses <= max_eclasses
            and stats.iterations <= max_iters
        ),
        "invariants_verified": inv_ok,
        "invariants_detail": inv_msg,
        "egraph_stats": {
            "iterations": stats.iterations,
            "eclasses": stats.eclasses,
            "enodes": stats.enodes,
            "total_rewrites_applied": stats.total_rewrites_applied,
            "unions": stats.unions,
            "backoff_bans": stats.backoff_bans,
            "rules_fired": stats.rules_fired,
        },
        "proof_steps": len(proof_trace),
        "proof_verified": proof_verified,
        "proof_truncated": proof_truncated,
        "proof_trace": proof_trace,
        "eval_crosscheck": eval_check,
        "counterexample": counterexample,
    }


# ---------------------------------------------------------------------------
# Mode 4: `custom_rewrite_saturate`
# ---------------------------------------------------------------------------
def solve_custom_rewrite_saturate(params: dict[str, Any]) -> dict[str, Any]:
    expr_str = _as_str(params.get("expr"), "expr", max_len=MAX_EXPR_CHARS)
    syntax = _as_str(params.get("syntax"), "syntax", default="auto").lower()
    max_iters = _as_int(params.get("max_iters"), "max_iters", default=DEFAULT_MAX_ITERS, lo=1, hi=HARD_MAX_ITERS)
    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=DEFAULT_MAX_NODES, lo=8, hi=HARD_MAX_NODES)
    max_eclasses = _as_int(params.get("max_eclasses"), "max_eclasses", default=DEFAULT_MAX_ECLASSES, lo=4, hi=HARD_MAX_ECLASSES)
    max_matches = _as_int(
        params.get("max_matches_per_iter"),
        "max_matches_per_iter",
        default=DEFAULT_MAX_MATCHES_PER_ITER,
        lo=16,
        hi=HARD_MAX_MATCHES_PER_ITER,
    )
    depth_weight = _as_nonneg_float(params.get("depth_weight"), "depth_weight", default=0.0, hi=1e4)
    enable_cf = _as_bool(params.get("enable_constant_folding"), "enable_constant_folding", default=False)
    strict_qvars = _as_bool(params.get("strict_question_vars"), "strict_question_vars", default=False)
    use_backoff = _as_bool(params.get("use_backoff"), "use_backoff", default=True)

    raw_consts = params.get("constants")
    const_set: set[str] = set()
    if raw_consts is not None:
        if not isinstance(raw_consts, list) or not all(isinstance(c, str) for c in raw_consts):
            return _fail("Parameter 'constants' must be a list of strings")
        const_set = {c.strip() for c in raw_consts if c.strip()}

    rules, rules_summary = _parse_user_rules(
        params.get("rules"),
        domain="custom",
        syntax=syntax,
        strict_question_vars=strict_qvars,
        constants=const_set,
    )

    custom_defaults = {"#sym": 1.0, "#int": 1.0, "#bool": 1.0}
    custom_aliases = {"var": ("#sym",), "sym": ("#sym",), "const": ("#int", "#bool")}
    op_costs, default_op_cost = _build_op_costs(params.get("op_costs"), custom_defaults, custom_aliases)

    input_ast = parse_expr(expr_str, domain="custom", syntax=syntax)
    if ast_size(input_ast) > max_nodes:
        return _fail(f"Input expression size ({ast_size(input_ast)}) exceeds max_nodes ({max_nodes})")

    target_ast: Expr | None = None
    if params.get("target_expr") is not None:
        target_str = _as_str(params.get("target_expr"), "target_expr", max_len=MAX_EXPR_CHARS)
        target_ast = parse_expr(target_str, domain="custom", syntax=syntax)

    eg = EGraph(
        domain="custom",
        enable_constant_folding=enable_cf,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
    )
    try:
        root_eid, orig_tid = eg.add_expr(input_ast, enforce_budget=True)
        target_eid: int | None = None
        target_tid: int = -1
        if target_ast is not None:
            target_eid, target_tid = eg.add_expr(target_ast, enforce_budget=True)
    except _BudgetExceeded as exc:
        return _fail(f"Input expression exceeded E-Graph budget ({exc.reason})")
    eg.rebuild()

    stats = eg.saturate(
        rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
        max_eclasses=max_eclasses,
        max_matches_per_iter=max_matches,
        use_backoff=use_backoff,
    )

    extractor = Extractor(eg, op_costs, default_op_cost=default_op_cost, depth_weight=depth_weight)
    opt_ast, opt_cost, opt_depth, opt_size, opt_tid = extractor.extract(root_eid)

    orig_cost = expr_cost(input_ast, op_costs, default_op_cost)
    orig_size = ast_size(input_ast)
    orig_depth = ast_depth(input_ast)
    cost_red = orig_cost - opt_cost
    cost_red_pct = (100.0 * cost_red / orig_cost) if orig_cost > 0.0 else 0.0

    proof_trace, proof_verified, proof_truncated = eg.proof.explain(orig_tid, opt_tid, "custom")
    inv_ok, inv_msg = eg.verify_invariants()

    target_equiv: bool | None = None
    target_proof: list[dict[str, Any]] | None = None
    if target_eid is not None:
        target_equiv = eg.find(root_eid) == eg.find(target_eid)
        if target_equiv:
            target_proof, _, _ = eg.proof.explain(orig_tid, target_tid, "custom")

    return {
        "ok": True,
        "mode": "custom_rewrite_saturate",
        "input_expr": format_infix(input_ast, "custom"),
        "input_sexpr": format_sexpr(input_ast),
        "optimized_expr": format_infix(opt_ast, "custom"),
        "optimized_sexpr": format_sexpr(opt_ast),
        "original_cost": orig_cost,
        "optimized_cost": opt_cost,
        "cost_reduction": cost_red,
        "cost_reduction_pct": round(cost_red_pct, 4),
        "original_ast_size": orig_size,
        "optimized_ast_size": opt_size,
        "original_depth": orig_depth,
        "optimized_depth": opt_depth,
        "rules_parsed": len(rules),
        "rules_summary": rules_summary,
        "saturated": stats.saturated,
        "stop_reason": stats.stop_reason,
        "budget_respected": (
            stats.enodes <= max_nodes
            and stats.eclasses <= max_eclasses
            and stats.iterations <= max_iters
        ),
        "invariants_verified": inv_ok,
        "invariants_detail": inv_msg,
        "egraph_stats": {
            "iterations": stats.iterations,
            "eclasses": stats.eclasses,
            "enodes": stats.enodes,
            "total_rewrites_applied": stats.total_rewrites_applied,
            "unions": stats.unions,
            "backoff_bans": stats.backoff_bans,
            "rules_fired": stats.rules_fired,
        },
        "proof_steps": len(proof_trace),
        "proof_verified": proof_verified,
        "proof_truncated": proof_truncated,
        "proof_trace": proof_trace,
        "target_equivalent": target_equiv,
        "target_proof_trace": target_proof,
        "op_costs": op_costs,
    }


# ---------------------------------------------------------------------------
# Unified Fail-Closed Dispatchers & Aliases
# ---------------------------------------------------------------------------
def tool_egraph_superoptimizer_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "optimize_arithmetic_ir":
            return _finalize_result(solve_optimize_arithmetic_ir(params))
        if m == "optimize_boolean_circuit":
            return _finalize_result(solve_optimize_boolean_circuit(params))
        if m == "prove_equivalence":
            return _finalize_result(solve_prove_equivalence(params))
        if m == "custom_rewrite_saturate":
            return _finalize_result(solve_custom_rewrite_saturate(params))
        return _fail(
            f"Unknown egraph_superoptimizer_oracle mode '{m}'; expected one of: "
            "optimize_arithmetic_ir, optimize_boolean_circuit, prove_equivalence, custom_rewrite_saturate"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_egraph_superoptimizer_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_egraph_superoptimizer_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_egraph_superoptimizer_oracle


# ---------------------------------------------------------------------------
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 E-Graph modes."""
    egg_bench = tool_egraph_superoptimizer_oracle(
        "optimize_arithmetic_ir",
        {"expr": "(a * 2) / 2", "op_costs": {"mul": 4, "div": 12, "shift": 1, "add": 1}},
    )
    strength_red = tool_egraph_superoptimizer_oracle(
        "optimize_arithmetic_ir",
        {"expr": "x * 8", "op_costs": {"mul": 4, "shift": 1}},
    )
    factoring = tool_egraph_superoptimizer_oracle(
        "optimize_arithmetic_ir",
        {"expr": "(a * b) + (a * c)", "op_costs": {"mul": 4, "add": 1}},
    )
    bool_min = tool_egraph_superoptimizer_oracle(
        "optimize_boolean_circuit",
        {"expr": "(a & b) | (a & ~b)"},
    )
    bool_xor = tool_egraph_superoptimizer_oracle(
        "optimize_boolean_circuit",
        {"expr": "(a & ~b) | (~a & b)"},
    )
    equiv_yes = tool_egraph_superoptimizer_oracle(
        "prove_equivalence",
        {"lhs": "(2 * a) / 2", "rhs": "a", "theory": "arithmetic"},
    )
    equiv_no = tool_egraph_superoptimizer_oracle(
        "prove_equivalence",
        {"lhs": "(a * 3) / 2", "rhs": "a", "theory": "arithmetic"},
    )
    custom_sat = tool_egraph_superoptimizer_oracle(
        "custom_rewrite_saturate",
        {
            "expr": "(f (g (h x)))",
            "rules": [
                "(f (g ?a)) -> (k ?a)",
                "(k (h ?a)) -> ?a",
            ],
            "op_costs": {"f": 5, "g": 5, "h": 5, "k": 3},
        },
    )

    checks = {
        "egg_benchmark_a_mul_2_div_2": bool(
            egg_bench.get("ok")
            and egg_bench.get("optimized_expr") == "a"
            and egg_bench.get("proof_verified")
            and egg_bench.get("eval_crosscheck", {}).get("passed")
        ),
        "strength_reduction_x_mul_8": bool(
            strength_red.get("ok")
            and strength_red.get("optimized_expr") == "x << 3"
            and strength_red.get("optimized_cost", 99) < strength_red.get("original_cost", 0)
        ),
        "factoring_ab_plus_ac": bool(
            factoring.get("ok")
            and factoring.get("optimized_cost", 99) < factoring.get("original_cost", 0)
            and factoring.get("eval_crosscheck", {}).get("passed")
        ),
        "boolean_absorption_to_a": bool(
            bool_min.get("ok")
            and bool_min.get("optimized_expr") == "a"
            and bool_min.get("optimized_gate_count") == 0
            and bool_min.get("truth_table_verification", {}).get("passed")
        ),
        "boolean_xor_synthesis": bool(
            bool_xor.get("ok")
            and bool_xor.get("optimized_gate_count") == 1
            and bool_xor.get("truth_table_verification", {}).get("passed")
        ),
        "prove_equiv_2a_div_2": bool(
            equiv_yes.get("ok")
            and equiv_yes.get("equivalent") is True
            and equiv_yes.get("verdict") == "PROVED_EQUIVALENT"
            and equiv_yes.get("proof_verified")
        ),
        "disprove_non_equiv_3a_div_2": bool(
            equiv_no.get("ok")
            and equiv_no.get("equivalent") is False
            and equiv_no.get("verdict") == "DISPROVED_COUNTEREXAMPLE"
            and equiv_no.get("counterexample") is not None
        ),
        "custom_rewrite_saturate": bool(
            custom_sat.get("ok")
            and custom_sat.get("optimized_expr") == "x"
            and custom_sat.get("proof_verified")
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "egraph_superoptimizer_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "egg_benchmark": {
                    "input": egg_bench.get("input_expr"),
                    "optimized": egg_bench.get("optimized_expr"),
                    "cost": f"{egg_bench.get('original_cost')} -> {egg_bench.get('optimized_cost')}",
                    "proof_steps": egg_bench.get("proof_steps"),
                    "proof_verified": egg_bench.get("proof_verified"),
                },
                "strength_reduction": f"{strength_red.get('input_expr')} => {strength_red.get('optimized_expr')}",
                "factoring": f"{factoring.get('input_expr')} => {factoring.get('optimized_expr')}",
                "boolean_min": f"{bool_min.get('input_expr')} => {bool_min.get('optimized_expr')} ({bool_min.get('original_gate_count')}->{bool_min.get('optimized_gate_count')} gates)",
                "boolean_xor": f"{bool_xor.get('input_expr')} => {bool_xor.get('optimized_expr')} ({bool_xor.get('original_gate_count')}->{bool_xor.get('optimized_gate_count')} gates)",
                "equiv_yes": equiv_yes.get("verdict"),
                "equiv_no": equiv_no.get("verdict"),
                "custom": f"{custom_sat.get('input_sexpr')} => {custom_sat.get('optimized_expr')}",
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="egraph_superoptimizer_oracle",
        description="Tool #49: Deterministic E-Graph Equality Saturation & Compiler/Algebraic Superoptimizer Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 E-Graph modes.")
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
        print(json.dumps(OPENAI_EGRAPH_SUPEROPTIMIZER_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            eb = s["egg_benchmark"]
            print(
                f"[Tool #49 E-Graph Superoptimizer Oracle DEMO] "
                f"EGG: {eb['input']} => {eb['optimized']} (cost {eb['cost']}, {eb['proof_steps']} steps) | "
                f"SR: {s['strength_reduction']} | "
                f"FACT: {s['factoring']} | "
                f"BOOL: {s['boolean_min']} | "
                f"XOR: {s['boolean_xor']} | "
                f"EQUIV: {s['equiv_yes']} / {s['equiv_no']} | "
                f"CUSTOM: {s['custom']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_egraph_superoptimizer_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
