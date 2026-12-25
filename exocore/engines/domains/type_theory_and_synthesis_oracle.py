#!/usr/bin/env python3
"""Tool #54: Deterministic Hindley-Milner Type Inference, Lambda Calculus, CFG Parser Analyzer & CEGIS Synthesis Oracle.

100% deterministic, zero-fabrication Programming Language Theory & Program Synthesis
verification engine built strictly on the Python standard library (ZERO third-party
dependencies, ZERO eval/exec/compile/__import__, ZERO shell=True, strict step/recursion/
node/state caps, guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on
EVERY return path).

Modes:
  1. `hindley_milner_infer`:
     - Complete Hindley-Milner Algorithm W polymorphic type inference engine with
       recursive-descent ML expression parser (`let [rec] x = e1 in e2`, `fun x ... -> e`,
       `if c then t else f`, function application, tuples, lists, `int`/`bool`/`unit`
       literals, `::`, arithmetic/logical/comparison operators, and standard polymorphic
       prelude).
     - Exact Robinson unification with strict occurs-check (catching self-application
       `fun x -> x x` infinite types cleanly), environment-aware generalization,
       instantiation, principal type scheme canonicalization, and optional exact
       alpha-equivalence check against an `expected_type`.

  2. `lambda_calculus_reduce`:
     - Exact untyped lambda calculus parser (`\\x. e`, `λx. e`, `fun x -> e`, `let x = e1 in e2`,
       Church numeral literals, optional named definitions & standard combinators),
       Barendregt capture-avoiding substitution with tracked alpha-conversions, exact
       de Bruijn alpha-equivalence, and beta-reduction normalizer supporting
       `normal_order` (leftmost-outermost), `call_by_value`, and `applicative_order`.
     - Strict step & term-size budgets plus exact de Bruijn cycle detection catching
       non-terminating terms like `Omega = (\\x. x x)(\\x. x x)` cleanly, alongside
       automatic Church numeral & Church boolean decoding on reduced normal forms.

  3. `cfg_ll1_slr_analyzer`:
     - Exact Context-Free Grammar analyzer computing `NULLABLE`, `FIRST`, and `FOLLOW`
       fixed-point sets, reachability/productivity diagnostics, direct & indirect
       left-recursion cycle detection via Tarjan SCC on the nullable-aware left-corner
       graph, LL(1) parsing table with exact `FIRST/FIRST`, `FIRST/FOLLOW`, and
       `FOLLOW/FOLLOW` conflict diagnostics, canonical LR(0) automaton & SLR(1)
       ACTION/GOTO table with `shift/reduce` and `reduce/reduce` conflict diagnostics,
       and Lange-Leiss polynomial CNF conversion + exact O(n^3) CYK membership testing
       (cross-checked against deterministic LL(1) predictive parsing when LL(1)).

  4. `cegis_bitvec_synthesizer`:
     - Real Counterexample-Guided Inductive Synthesis (CEGIS) engine combining Bottom-Up
       Observational Equivalence (OE) enumerative search + invertible meet-in-the-middle
       & symbolic constant inference with an exhaustive small-domain equivalence verifier.
     - Synthesizes minimal exact bitvector/arithmetic programs (`add, sub, mul, and, or,
       xor, shl, shr, ashr, lshr, neg, not, const` plus optional comparison ops) matching
       I/O examples, built-in targets (`abs`, `min`, `max`, `is_power_of_two`,
       `clear_lowest_set_bit`, `isolate_lowest_set_bit`, `average_floor`, `swap`, `affine`),
       or arbitrary safe-parsed `reference_expr` specifications, emitting a tamper-evident
       SHA-256 exhaustive verification certificate and counterexample trace.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Safety / Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_JSON_ARG_BYTES = 131_072
MAX_STRING_LEN = 4096
MAX_EXPR_LEN = 4096
MAX_PARSE_DEPTH = 64
MAX_AST_NODES = 1024
MAX_ERROR_CHARS = 512

# Mode 1: Hindley-Milner caps
MAX_HM_UNIFY_STEPS = 4096
MAX_HM_TYPE_DEPTH = 64
MAX_HM_ENV_ENTRIES = 128

# Mode 2: Lambda Calculus caps
DEFAULT_LC_STEPS = 500
MAX_LC_STEPS = 5000
DEFAULT_LC_TERM_NODES = 4096
MAX_LC_TERM_NODES = 8192
MAX_LC_CHURCH_LITERAL = 30
MAX_LC_DEFINITIONS = 64
DEFAULT_LC_TRACE = 20
MAX_LC_TRACE = 100

# Mode 3: CFG Analyzer caps
MAX_CFG_NONTERMINALS = 128
MAX_CFG_PRODUCTIONS = 512
MAX_CFG_RHS_LEN = 32
MAX_CFG_LR0_STATES = 512
MAX_CFG_CNF_RULES = 4096
MAX_CFG_CYK_TOKENS = 128
MAX_CFG_TEST_INPUTS = 64
_EPSILON_ALIASES = frozenset({"", "ε", "eps", "epsilon", "EPS", "EPSILON", "lambda", "λ"})
_EPSILON_SYM = "ε"
_EOF_SYM = "$"

# Mode 4: CEGIS Synthesizer caps
MIN_CEGIS_BITWIDTH = 2
MAX_CEGIS_BITWIDTH = 16
DEFAULT_CEGIS_DEPTH = 4
MAX_CEGIS_DEPTH = 5
DEFAULT_CEGIS_ROUNDS = 16
MAX_CEGIS_ROUNDS = 24
DEFAULT_CEGIS_CANDIDATES = 40_000
MAX_CEGIS_CANDIDATES = 60_000
MAX_CEGIS_DOMAIN_POINTS = 65_536
MAX_CEGIS_IO_EXAMPLES = 256
MAX_CEGIS_CONSTANTS = 16
MAX_CEGIS_SWAP_STEPS = 6
MAX_REF_EXPR_LEN = 512
MAX_REF_EXPR_DEPTH = 32
MAX_REF_EXPR_NODES = 256


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_TYPE_THEORY_AND_SYNTHESIS_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "type_theory_and_synthesis_oracle",
        "description": (
            "100% deterministic, pure-stdlib Programming Language Theory & Program Synthesis "
            "Oracle (zero third-party deps, zero eval/exec, strict step/recursion/state caps, "
            "guaranteed strict-finite JSON on every return path). Modes: "
            "`hindley_milner_infer` (complete Hindley-Milner Algorithm W polymorphic type "
            "inference with ML parser for let/let-rec/fun/if/tuples/lists/operators, Robinson "
            "unification with occurs-check rejecting infinite types like `fun x -> x x`, "
            "generalization/instantiation, and principal type scheme output), "
            "`lambda_calculus_reduce` (exact capture-avoiding substitution, de Bruijn "
            "alpha-equivalence, Normal-Order / Call-By-Value / Applicative-Order beta-reduction "
            "with strict step & term-size caps, cycle detection catching Omega divergence, and "
            "Church numeral/boolean arithmetic verification), "
            "`cfg_ll1_slr_analyzer` (exact CFG NULLABLE, FIRST, and FOLLOW sets, direct and "
            "indirect left-recursion cycle detection via Tarjan SCC, LL(1) table with exact "
            "FIRST/FIRST & FIRST/FOLLOW conflict diagnostics, canonical LR(0)/SLR(1) table with "
            "shift/reduce & reduce/reduce diagnostics, and Lange-Leiss CNF + CYK membership test), "
            "`cegis_bitvec_synthesizer` (Counterexample-Guided Inductive Synthesis engine using "
            "observational-equivalence search + meet-in-the-middle constant inference and "
            "exhaustive small-domain verification to synthesize minimal branchless bitvector "
            "and arithmetic programs such as abs, min, max, is_power_of_two, swap, affine "
            "expressions, I/O specs, and safe-parsed reference expressions)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "hindley_milner_infer",
                        "lambda_calculus_reduce",
                        "cfg_ll1_slr_analyzer",
                        "cegis_bitvec_synthesizer",
                    ],
                    "description": "PL-theory or program synthesis oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "`hindley_milner_infer`: `{expr, env?, include_prelude?, expected_type?}`. "
                        "`lambda_calculus_reduce`: `{expr, strategy?, max_steps?, max_term_nodes?, "
                        "detect_cycles?, parse_church_numerals?, include_standard_combinators?, "
                        "definitions?, compare_expr?, trace_limit?}`. "
                        "`cfg_ll1_slr_analyzer`: `{productions, start_symbol?, tokens?, "
                        "test_inputs?, include_slr1?, include_tables?}`. "
                        "`cegis_bitvec_synthesizer`: `{target?|reference_expr?|examples?, "
                        "variables?, ops?, constants?, bitwidth?, signed?, domain_min?, "
                        "domain_max?, max_depth?, max_rounds?, max_candidates?, a?, b?, c?}`."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Alias for auto-discovery catalogs
OPENAI_TOOL_SCHEMA = OPENAI_TYPE_THEORY_AND_SYNTHESIS_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed JSON Sanitization & Validation Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[: MAX_ERROR_CHARS - 3] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value detected: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard: {type(exc).__name__}: {exc}"),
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
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    return val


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
    elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
        iv = int(val)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


# ===========================================================================
# MODE 1: HINDLEY-MILNER ALGORITHM W POLYMORPHIC TYPE INFERENCE ENGINE
# ===========================================================================
class _HMParseError(ValueError):
    """Syntax or resource-bound error while parsing an HM expression or type."""


class _HMTypeError(Exception):
    """Structured Hindley-Milner static type error."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        left_type: str | None = None,
        right_type: str | None = None,
        variable: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.left_type = left_type
        self.right_type = right_type
        self.variable = variable


# --- HM Expression AST ---
class _HMExpr:
    pass


@dataclass(frozen=True)
class _HMInt(_HMExpr):
    value: int


@dataclass(frozen=True)
class _HMBool(_HMExpr):
    value: bool


@dataclass(frozen=True)
class _HMUnit(_HMExpr):
    pass


@dataclass(frozen=True)
class _HMVar(_HMExpr):
    name: str


@dataclass(frozen=True)
class _HMLam(_HMExpr):
    param: str
    body: _HMExpr


@dataclass(frozen=True)
class _HMApp(_HMExpr):
    fn: _HMExpr
    arg: _HMExpr


@dataclass(frozen=True)
class _HMLet(_HMExpr):
    name: str
    val: _HMExpr
    body: _HMExpr
    is_rec: bool = False


@dataclass(frozen=True)
class _HMIf(_HMExpr):
    cond: _HMExpr
    then_branch: _HMExpr
    else_branch: _HMExpr


@dataclass(frozen=True)
class _HMTuple(_HMExpr):
    elements: tuple[_HMExpr, ...]


@dataclass(frozen=True)
class _HMList(_HMExpr):
    elements: tuple[_HMExpr, ...]


# --- HM Type AST ---
class _HMType:
    pass


@dataclass(frozen=True)
class _TVar(_HMType):
    name: str


@dataclass(frozen=True)
class _TCon(_HMType):
    name: str


@dataclass(frozen=True)
class _TFun(_HMType):
    arg: _HMType
    ret: _HMType


@dataclass(frozen=True)
class _TTuple(_HMType):
    elements: tuple[_HMType, ...]


@dataclass(frozen=True)
class _TList(_HMType):
    elem: _HMType


@dataclass(frozen=True)
class _Scheme:
    quantified: frozenset[str]
    body: _HMType


_T_INT = _TCon("Int")
_T_BOOL = _TCon("Bool")
_T_UNIT = _TCon("Unit")


_HM_KEYWORDS = frozenset({"let", "rec", "in", "fun", "if", "then", "else", "true", "false"})
_HM_TWO_CHAR_OPS = ("->", "=>", "::", "==", "!=", "<=", ">=", "&&", "||")
_HM_SINGLE_CHARS = frozenset("()[],+-*/%<>=\\.λ")


def _hm_tokenize(src: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if i + 1 < n and src[i : i + 2] in _HM_TWO_CHAR_OPS:
            op = src[i : i + 2]
            out.append((op, op))
            i += 2
            continue
        if ch in _HM_SINGLE_CHARS:
            kind = "\\" if ch == "λ" else ch
            out.append((kind, ch))
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            lit = src[i:j]
            if len(lit) > 20:
                raise _HMParseError(f"Integer literal too large at offset {i}")
            out.append(("INT", lit))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] in ("_", "'")):
                j += 1
            word = src[i:j]
            if word in _HM_KEYWORDS:
                out.append((word, word))
            else:
                out.append(("IDENT", word))
            i = j
            continue
        raise _HMParseError(f"Unexpected character {ch!r} at offset {i}")
    out.append(("EOF", ""))
    return out


class _HMParser:
    def __init__(self, lexemes: list[tuple[str, str]]) -> None:
        self._lex = lexemes
        self._pos = 0
        self._nodes = 0

    @property
    def node_count(self) -> int:
        return self._nodes

    def _bump(self, count: int = 1) -> None:
        self._nodes += count
        if self._nodes > MAX_AST_NODES:
            raise _HMParseError(f"Expression exceeds maximum AST node cap ({MAX_AST_NODES})")

    def _peek(self) -> tuple[str, str]:
        return self._lex[self._pos]

    def _next(self) -> tuple[str, str]:
        item = self._lex[self._pos]
        if item[0] != "EOF":
            self._pos += 1
        return item

    def _expect(self, kind: str) -> str:
        k, v = self._peek()
        if k != kind:
            raise _HMParseError(f"Expected {kind!r}, got {v or k!r}")
        self._pos += 1
        return v

    def parse(self) -> _HMExpr:
        expr = self._parse_expr(0)
        if self._peek()[0] != "EOF":
            k, v = self._peek()
            raise _HMParseError(f"Unexpected trailing symbol {v or k!r}")
        return expr

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_PARSE_DEPTH:
            raise _HMParseError(f"Expression exceeds maximum nesting depth ({MAX_PARSE_DEPTH})")

    def _parse_expr(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        k = self._peek()[0]
        if k == "let":
            return self._parse_let(depth + 1)
        if k in ("fun", "\\"):
            return self._parse_fun(depth + 1)
        if k == "if":
            return self._parse_if(depth + 1)
        return self._parse_or(depth + 1)

    def _parse_let(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        self._expect("let")
        is_rec = False
        if self._peek()[0] == "rec":
            self._next()
            is_rec = True
        name = self._expect("IDENT")
        params: list[str] = []
        while self._peek()[0] == "IDENT":
            params.append(self._next()[1])
            if len(params) > 32:
                raise _HMParseError("Too many parameters in let-function definition (>32)")
        self._expect("=")
        val = self._parse_expr(depth + 1)
        for p in reversed(params):
            self._bump()
            val = _HMLam(p, val)
        self._expect("in")
        body = self._parse_expr(depth + 1)
        self._bump()
        return _HMLet(name=name, val=val, body=body, is_rec=is_rec)

    def _parse_fun(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        self._next()  # 'fun' or '\'
        params: list[str] = [self._expect("IDENT")]
        while self._peek()[0] == "IDENT":
            params.append(self._next()[1])
            if len(params) > 32:
                raise _HMParseError("Too many parameters in lambda abstraction (>32)")
        if self._peek()[0] in ("->", "=>", "."):
            self._next()
        else:
            raise _HMParseError(f"Expected '->' after lambda parameter, got {self._peek()[1] or self._peek()[0]!r}")
        body = self._parse_expr(depth + 1)
        for p in reversed(params):
            self._bump()
            body = _HMLam(p, body)
        return body

    def _parse_if(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        self._expect("if")
        cond = self._parse_expr(depth + 1)
        self._expect("then")
        t_br = self._parse_expr(depth + 1)
        self._expect("else")
        f_br = self._parse_expr(depth + 1)
        self._bump()
        return _HMIf(cond=cond, then_branch=t_br, else_branch=f_br)

    def _make_binop(self, op_sym: str, left: _HMExpr, right: _HMExpr) -> _HMExpr:
        self._bump(3)
        return _HMApp(_HMApp(_HMVar(op_sym), left), right)

    def _parse_or(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_and(depth + 1)
        while self._peek()[0] == "||":
            self._next()
            rhs = self._parse_and(depth + 1)
            node = self._make_binop("__op_or__", node, rhs)
        return node

    def _parse_and(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_cmp(depth + 1)
        while self._peek()[0] == "&&":
            self._next()
            rhs = self._parse_cmp(depth + 1)
            node = self._make_binop("__op_and__", node, rhs)
        return node

    def _parse_cmp(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_cons(depth + 1)
        cmp_map = {
            "==": "__op_eq__",
            "!=": "__op_neq__",
            "<": "__op_lt__",
            "<=": "__op_le__",
            ">": "__op_gt__",
            ">=": "__op_ge__",
        }
        while self._peek()[0] in cmp_map:
            op = self._next()[0]
            rhs = self._parse_cons(depth + 1)
            node = self._make_binop(cmp_map[op], node, rhs)
        return node

    def _parse_cons(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_add(depth + 1)
        if self._peek()[0] == "::":
            self._next()
            rhs = self._parse_cons(depth + 1)
            return self._make_binop("__op_cons__", node, rhs)
        return node

    def _parse_add(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_mul(depth + 1)
        while self._peek()[0] in ("+", "-"):
            op = self._next()[0]
            rhs = self._parse_mul(depth + 1)
            sym = "__op_add__" if op == "+" else "__op_sub__"
            node = self._make_binop(sym, node, rhs)
        return node

    def _parse_mul(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_unary(depth + 1)
        mul_map = {"*": "__op_mul__", "/": "__op_div__", "%": "__op_mod__"}
        while self._peek()[0] in mul_map:
            op = self._next()[0]
            rhs = self._parse_unary(depth + 1)
            node = self._make_binop(mul_map[op], node, rhs)
        return node

    def _parse_unary(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        if self._peek()[0] == "-":
            self._next()
            operand = self._parse_unary(depth + 1)
            self._bump(2)
            return _HMApp(_HMVar("__op_neg__"), operand)
        return self._parse_app(depth + 1)

    def _can_start_atom(self) -> bool:
        return self._peek()[0] in ("INT", "true", "false", "IDENT", "(", "[")

    def _parse_app(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        node = self._parse_atom(depth + 1)
        while self._can_start_atom():
            arg = self._parse_atom(depth + 1)
            self._bump()
            node = _HMApp(node, arg)
        return node

    def _parse_atom(self, depth: int) -> _HMExpr:
        self._check_depth(depth)
        k, v = self._peek()
        if k == "INT":
            self._next()
            self._bump()
            return _HMInt(int(v))
        if k == "true":
            self._next()
            self._bump()
            return _HMBool(True)
        if k == "false":
            self._next()
            self._bump()
            return _HMBool(False)
        if k == "IDENT":
            self._next()
            self._bump()
            return _HMVar(v)
        if k == "(":
            self._next()
            if self._peek()[0] == ")":
                self._next()
                self._bump()
                return _HMUnit()
            first = self._parse_expr(depth + 1)
            if self._peek()[0] == ",":
                elems: list[_HMExpr] = [first]
                while self._peek()[0] == ",":
                    self._next()
                    elems.append(self._parse_expr(depth + 1))
                    if len(elems) > 32:
                        raise _HMParseError("Tuple arity exceeds cap (32)")
                self._expect(")")
                self._bump()
                return _HMTuple(tuple(elems))
            self._expect(")")
            return first
        if k == "[":
            self._next()
            if self._peek()[0] == "]":
                self._next()
                self._bump()
                return _HMList(())
            elems = [self._parse_expr(depth + 1)]
            while self._peek()[0] == ",":
                self._next()
                elems.append(self._parse_expr(depth + 1))
                if len(elems) > 128:
                    raise _HMParseError("List literal exceeds element cap (128)")
            self._expect("]")
            self._bump()
            return _HMList(tuple(elems))
        raise _HMParseError(f"Expected expression atom, got {v or k!r}")


# --- HM Type Annotation Parser (for `env` and `expected_type`) ---
def _hm_tokenize_type(src: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] == "->":
            out.append(("->", "->"))
            i += 2
            continue
        if ch in "()[],.*∀":
            out.append((ch, ch))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] in ("_", "'")):
                j += 1
            word = src[i:j]
            if word == "forall":
                out.append(("forall", word))
            else:
                out.append(("IDENT", word))
            i = j
            continue
        raise _HMParseError(f"Unexpected character {ch!r} in type annotation at offset {i}")
    out.append(("EOF", ""))
    return out


class _HMTypeParser:
    def __init__(self, lexemes: list[tuple[str, str]]) -> None:
        self._lex = lexemes
        self._pos = 0

    def _peek(self) -> tuple[str, str]:
        return self._lex[self._pos]

    def _next(self) -> tuple[str, str]:
        item = self._lex[self._pos]
        if item[0] != "EOF":
            self._pos += 1
        return item

    def _expect(self, kind: str) -> str:
        k, v = self._peek()
        if k != kind:
            raise _HMParseError(f"Expected {kind!r} in type annotation, got {v or k!r}")
        self._pos += 1
        return v

    def parse_scheme(self, *, auto_quantify: bool = True) -> _Scheme:
        qvars: list[str] = []
        explicit_forall = False
        if self._peek()[0] in ("forall", "∀"):
            explicit_forall = True
            self._next()
            while self._peek()[0] == "IDENT":
                qvars.append(self._next()[1])
            self._expect(".")
        body = self._parse_fun(0)
        if self._peek()[0] != "EOF":
            k, v = self._peek()
            raise _HMParseError(f"Unexpected trailing symbol {v or k!r} in type annotation")
        if explicit_forall:
            return _Scheme(frozenset(qvars), body)
        if auto_quantify:
            return _Scheme(_ftv_type(body), body)
        return _Scheme(frozenset(), body)

    def _parse_fun(self, depth: int) -> _HMType:
        if depth > MAX_HM_TYPE_DEPTH:
            raise _HMParseError(f"Type annotation exceeds max depth ({MAX_HM_TYPE_DEPTH})")
        lhs = self._parse_atom(depth + 1)
        if self._peek()[0] == "->":
            self._next()
            rhs = self._parse_fun(depth + 1)
            return _TFun(lhs, rhs)
        return lhs

    def _parse_atom(self, depth: int) -> _HMType:
        if depth > MAX_HM_TYPE_DEPTH:
            raise _HMParseError(f"Type annotation exceeds max depth ({MAX_HM_TYPE_DEPTH})")
        k, v = self._peek()
        if k == "(":
            self._next()
            if self._peek()[0] == ")":
                self._next()
                return _T_UNIT
            first = self._parse_fun(depth + 1)
            if self._peek()[0] == ",":
                elems = [first]
                while self._peek()[0] == ",":
                    self._next()
                    elems.append(self._parse_fun(depth + 1))
                self._expect(")")
                return _TTuple(tuple(elems))
            self._expect(")")
            return first
        if k == "[":
            self._next()
            elem = self._parse_fun(depth + 1)
            self._expect("]")
            return _TList(elem)
        if k == "IDENT":
            self._next()
            if v == "List":
                if self._peek()[0] == "[":
                    self._next()
                    elem = self._parse_fun(depth + 1)
                    self._expect("]")
                    return _TList(elem)
                elem = self._parse_atom(depth + 1)
                return _TList(elem)
            if v[0].isupper():
                return _TCon(v)
            return _TVar(v)
        raise _HMParseError(f"Expected type atom, got {v or k!r}")


# --- HM Substitution, Unification, Generalization & Algorithm W ---
def _ftv_type(t: _HMType, depth: int = 0) -> frozenset[str]:
    if depth > MAX_HM_TYPE_DEPTH:
        raise _HMTypeError("type_depth_exceeded", f"Type depth exceeded cap ({MAX_HM_TYPE_DEPTH})")
    if isinstance(t, _TVar):
        return frozenset({t.name})
    if isinstance(t, _TCon):
        return frozenset()
    if isinstance(t, _TFun):
        return _ftv_type(t.arg, depth + 1) | _ftv_type(t.ret, depth + 1)
    if isinstance(t, _TList):
        return _ftv_type(t.elem, depth + 1)
    if isinstance(t, _TTuple):
        acc: set[str] = set()
        for el in t.elements:
            acc.update(_ftv_type(el, depth + 1))
        return frozenset(acc)
    raise TypeError(f"Unknown HM type: {type(t).__name__}")


def _ftv_scheme(s: _Scheme) -> frozenset[str]:
    return _ftv_type(s.body) - s.quantified


def _ftv_env(env: dict[str, _Scheme]) -> frozenset[str]:
    acc: set[str] = set()
    for sc in env.values():
        acc.update(_ftv_scheme(sc))
    return frozenset(acc)


def _apply_subst(subst: dict[str, _HMType], t: _HMType, depth: int = 0) -> _HMType:
    if depth > MAX_HM_TYPE_DEPTH:
        raise _HMTypeError("type_depth_exceeded", f"Type substitution depth exceeded cap ({MAX_HM_TYPE_DEPTH})")
    if not subst:
        return t
    if isinstance(t, _TVar):
        return subst.get(t.name, t)
    if isinstance(t, _TCon):
        return t
    if isinstance(t, _TFun):
        return _TFun(_apply_subst(subst, t.arg, depth + 1), _apply_subst(subst, t.ret, depth + 1))
    if isinstance(t, _TList):
        return _TList(_apply_subst(subst, t.elem, depth + 1))
    if isinstance(t, _TTuple):
        return _TTuple(tuple(_apply_subst(subst, el, depth + 1) for el in t.elements))
    raise TypeError(f"Unknown HM type: {type(t).__name__}")


def _apply_subst_scheme(subst: dict[str, _HMType], s: _Scheme) -> _Scheme:
    if not subst:
        return s
    filtered = {k: v for k, v in subst.items() if k not in s.quantified}
    if not filtered:
        return s
    return _Scheme(s.quantified, _apply_subst(filtered, s.body))


def _apply_subst_env(subst: dict[str, _HMType], env: dict[str, _Scheme]) -> dict[str, _Scheme]:
    if not subst:
        return env
    return {k: _apply_subst_scheme(subst, sc) for k, sc in env.items()}


def _compose_subst(s2: dict[str, _HMType], s1: dict[str, _HMType]) -> dict[str, _HMType]:
    if not s1:
        return dict(s2)
    if not s2:
        return dict(s1)
    out = {k: _apply_subst(s2, v) for k, v in s1.items()}
    out.update(s2)
    return out


def _pretty_type(t: _HMType, depth: int = 0) -> str:
    if depth > MAX_HM_TYPE_DEPTH:
        return "<...>"
    if isinstance(t, _TVar):
        return t.name
    if isinstance(t, _TCon):
        return t.name
    if isinstance(t, _TList):
        return f"List[{_pretty_type(t.elem, depth + 1)}]"
    if isinstance(t, _TTuple):
        inner = ", ".join(_pretty_type(el, depth + 1) for el in t.elements)
        return f"({inner})"
    if isinstance(t, _TFun):
        lhs = _pretty_type(t.arg, depth + 1)
        if isinstance(t.arg, _TFun):
            lhs = f"({lhs})"
        rhs = _pretty_type(t.ret, depth + 1)
        return f"{lhs} -> {rhs}"
    return str(t)


def _type_to_ast_dict(t: _HMType, depth: int = 0) -> dict[str, Any]:
    if depth > MAX_HM_TYPE_DEPTH:
        return {"kind": "truncated"}
    if isinstance(t, _TVar):
        return {"kind": "var", "name": t.name}
    if isinstance(t, _TCon):
        return {"kind": "con", "name": t.name}
    if isinstance(t, _TList):
        return {"kind": "list", "elem": _type_to_ast_dict(t.elem, depth + 1)}
    if isinstance(t, _TTuple):
        return {"kind": "tuple", "elements": [_type_to_ast_dict(el, depth + 1) for el in t.elements]}
    if isinstance(t, _TFun):
        return {
            "kind": "fun",
            "arg": _type_to_ast_dict(t.arg, depth + 1),
            "ret": _type_to_ast_dict(t.ret, depth + 1),
        }
    return {"kind": "unknown"}


def _canonical_var_name(idx: int) -> str:
    letter = chr(ord("a") + (idx % 26))
    suffix = idx // 26
    return letter if suffix == 0 else f"{letter}{suffix}"


def _canonicalize_scheme(scheme: _Scheme) -> tuple[_Scheme, list[str]]:
    order: list[str] = []
    seen: set[str] = set()

    def _visit(t: _HMType, depth: int = 0) -> None:
        if depth > MAX_HM_TYPE_DEPTH:
            return
        if isinstance(t, _TVar):
            if t.name not in seen:
                seen.add(t.name)
                order.append(t.name)
        elif isinstance(t, _TFun):
            _visit(t.arg, depth + 1)
            _visit(t.ret, depth + 1)
        elif isinstance(t, _TList):
            _visit(t.elem, depth + 1)
        elif isinstance(t, _TTuple):
            for el in t.elements:
                _visit(el, depth + 1)

    _visit(scheme.body)
    rename_map: dict[str, _HMType] = {}
    q_ordered: list[str] = []
    idx = 0
    for v in order:
        if v in scheme.quantified:
            new_name = _canonical_var_name(idx)
            idx += 1
            rename_map[v] = _TVar(new_name)
            q_ordered.append(new_name)
    new_body = _apply_subst(rename_map, scheme.body)
    return _Scheme(frozenset(q_ordered), new_body), q_ordered


def _format_scheme(scheme: _Scheme) -> tuple[str, str, list[str], _HMType]:
    canon, q_ordered = _canonicalize_scheme(scheme)
    mono_str = _pretty_type(canon.body)
    if q_ordered:
        scheme_str = f"forall {' '.join(q_ordered)}. {mono_str}"
    else:
        scheme_str = mono_str
    return mono_str, scheme_str, q_ordered, canon.body


def _hm_schemes_alpha_equiv(s1: _Scheme, s2: _Scheme) -> bool:
    c1, q1 = _canonicalize_scheme(s1)
    c2, q2 = _canonicalize_scheme(s2)
    return q1 == q2 and c1.body == c2.body


def _build_hm_initial_env(include_prelude: bool) -> dict[str, _Scheme]:
    a = _TVar("a")
    b = _TVar("b")
    int_bin = _Scheme(frozenset(), _TFun(_T_INT, _TFun(_T_INT, _T_INT)))
    int_cmp = _Scheme(frozenset(), _TFun(_T_INT, _TFun(_T_INT, _T_BOOL)))
    bool_bin = _Scheme(frozenset(), _TFun(_T_BOOL, _TFun(_T_BOOL, _T_BOOL)))
    poly_eq = _Scheme(frozenset({"a"}), _TFun(a, _TFun(a, _T_BOOL)))
    cons_sc = _Scheme(frozenset({"a"}), _TFun(a, _TFun(_TList(a), _TList(a))))

    # Core built-in operators (always present for expression syntax)
    env: dict[str, _Scheme] = {
        "__op_add__": int_bin,
        "__op_sub__": int_bin,
        "__op_mul__": int_bin,
        "__op_div__": int_bin,
        "__op_mod__": int_bin,
        "__op_neg__": _Scheme(frozenset(), _TFun(_T_INT, _T_INT)),
        "__op_and__": bool_bin,
        "__op_or__": bool_bin,
        "__op_lt__": int_cmp,
        "__op_le__": int_cmp,
        "__op_gt__": int_cmp,
        "__op_ge__": int_cmp,
        "__op_eq__": poly_eq,
        "__op_neq__": poly_eq,
        "__op_cons__": cons_sc,
    }
    if include_prelude:
        env.update(
            {
                "not": _Scheme(frozenset(), _TFun(_T_BOOL, _T_BOOL)),
                "neg": _Scheme(frozenset(), _TFun(_T_INT, _T_INT)),
                "succ": _Scheme(frozenset(), _TFun(_T_INT, _T_INT)),
                "pred": _Scheme(frozenset(), _TFun(_T_INT, _T_INT)),
                "is_zero": _Scheme(frozenset(), _TFun(_T_INT, _T_BOOL)),
                "pair": _Scheme(frozenset({"a", "b"}), _TFun(a, _TFun(b, _TTuple((a, b))))),
                "fst": _Scheme(frozenset({"a", "b"}), _TFun(_TTuple((a, b)), a)),
                "snd": _Scheme(frozenset({"a", "b"}), _TFun(_TTuple((a, b)), b)),
                "cons": cons_sc,
                "head": _Scheme(frozenset({"a"}), _TFun(_TList(a), a)),
                "tail": _Scheme(frozenset({"a"}), _TFun(_TList(a), _TList(a))),
                "is_empty": _Scheme(frozenset({"a"}), _TFun(_TList(a), _T_BOOL)),
                "length": _Scheme(frozenset({"a"}), _TFun(_TList(a), _T_INT)),
                "append": _Scheme(frozenset({"a"}), _TFun(_TList(a), _TFun(_TList(a), _TList(a)))),
                "map": _Scheme(
                    frozenset({"a", "b"}),
                    _TFun(_TFun(a, b), _TFun(_TList(a), _TList(b))),
                ),
                "filter": _Scheme(
                    frozenset({"a"}),
                    _TFun(_TFun(a, _T_BOOL), _TFun(_TList(a), _TList(a))),
                ),
                "foldl": _Scheme(
                    frozenset({"a", "b"}),
                    _TFun(_TFun(b, _TFun(a, b)), _TFun(b, _TFun(_TList(a), b))),
                ),
                "fix": _Scheme(frozenset({"a"}), _TFun(_TFun(a, a), a)),
            }
        )
    return env


class _AlgorithmW:
    def __init__(self) -> None:
        self._counter = 0
        self.unify_steps = 0
        self.let_bindings: list[dict[str, Any]] = []

    def fresh(self) -> _TVar:
        self._counter += 1
        return _TVar(f"t{self._counter}")

    def instantiate(self, scheme: _Scheme) -> _HMType:
        if not scheme.quantified:
            return scheme.body
        subst = {q: self.fresh() for q in sorted(scheme.quantified)}
        return _apply_subst(subst, scheme.body)

    def generalize(self, env: dict[str, _Scheme], t: _HMType) -> _Scheme:
        qvars = _ftv_type(t) - _ftv_env(env)
        return _Scheme(qvars, t)

    def bind_var(self, var_name: str, t: _HMType) -> dict[str, _HMType]:
        if isinstance(t, _TVar) and t.name == var_name:
            return {}
        if var_name in _ftv_type(t):
            raise _HMTypeError(
                "occurs_check",
                f"Occurs-check failed (infinite type): {var_name} occurs in {_pretty_type(t)}",
                left_type=var_name,
                right_type=_pretty_type(t),
                variable=var_name,
            )
        return {var_name: t}

    def unify(self, t1: _HMType, t2: _HMType, depth: int = 0) -> dict[str, _HMType]:
        self.unify_steps += 1
        if self.unify_steps > MAX_HM_UNIFY_STEPS:
            raise _HMTypeError(
                "unification_budget_exceeded",
                f"Unification exceeded step cap ({MAX_HM_UNIFY_STEPS})",
            )
        if depth > MAX_HM_TYPE_DEPTH:
            raise _HMTypeError(
                "type_depth_exceeded",
                f"Unification depth exceeded cap ({MAX_HM_TYPE_DEPTH})",
            )
        if isinstance(t1, _TVar):
            return self.bind_var(t1.name, t2)
        if isinstance(t2, _TVar):
            return self.bind_var(t2.name, t1)
        if isinstance(t1, _TCon) and isinstance(t2, _TCon):
            if t1.name == t2.name:
                return {}
            raise _HMTypeError(
                "type_mismatch",
                f"Cannot unify type {t1.name} with {t2.name}",
                left_type=_pretty_type(t1),
                right_type=_pretty_type(t2),
            )
        if isinstance(t1, _TFun) and isinstance(t2, _TFun):
            s1 = self.unify(t1.arg, t2.arg, depth + 1)
            s2 = self.unify(_apply_subst(s1, t1.ret), _apply_subst(s1, t2.ret), depth + 1)
            return _compose_subst(s2, s1)
        if isinstance(t1, _TList) and isinstance(t2, _TList):
            return self.unify(t1.elem, t2.elem, depth + 1)
        if isinstance(t1, _TTuple) and isinstance(t2, _TTuple):
            if len(t1.elements) != len(t2.elements):
                raise _HMTypeError(
                    "type_mismatch",
                    f"Tuple arity mismatch: {len(t1.elements)} vs {len(t2.elements)}",
                    left_type=_pretty_type(t1),
                    right_type=_pretty_type(t2),
                )
            acc: dict[str, _HMType] = {}
            for e1, e2 in zip(t1.elements, t2.elements):
                si = self.unify(_apply_subst(acc, e1), _apply_subst(acc, e2), depth + 1)
                acc = _compose_subst(si, acc)
            return acc
        raise _HMTypeError(
            "type_mismatch",
            f"Cannot unify {_pretty_type(t1)} with {_pretty_type(t2)}",
            left_type=_pretty_type(t1),
            right_type=_pretty_type(t2),
        )

    def infer(self, env: dict[str, _Scheme], expr: _HMExpr, depth: int = 0) -> tuple[dict[str, _HMType], _HMType]:
        if depth > MAX_PARSE_DEPTH + 16:
            raise _HMTypeError("inference_depth_exceeded", "Inference depth exceeded cap")
        if isinstance(expr, _HMInt):
            return {}, _T_INT
        if isinstance(expr, _HMBool):
            return {}, _T_BOOL
        if isinstance(expr, _HMUnit):
            return {}, _T_UNIT
        if isinstance(expr, _HMVar):
            if expr.name not in env:
                raise _HMTypeError(
                    "unbound_variable",
                    f"Unbound variable '{expr.name}'",
                    variable=expr.name,
                )
            return {}, self.instantiate(env[expr.name])
        if isinstance(expr, _HMLam):
            tv = self.fresh()
            env2 = dict(env)
            env2[expr.param] = _Scheme(frozenset(), tv)
            s1, t_body = self.infer(env2, expr.body, depth + 1)
            return s1, _TFun(_apply_subst(s1, tv), t_body)
        if isinstance(expr, _HMApp):
            s1, t_fn = self.infer(env, expr.fn, depth + 1)
            s2, t_arg = self.infer(_apply_subst_env(s1, env), expr.arg, depth + 1)
            tv_ret = self.fresh()
            s3 = self.unify(_apply_subst(s2, t_fn), _TFun(t_arg, tv_ret))
            s_all = _compose_subst(s3, _compose_subst(s2, s1))
            return s_all, _apply_subst(s3, tv_ret)
        if isinstance(expr, _HMLet):
            if expr.is_rec:
                tv_rec = self.fresh()
                env_rec = dict(env)
                env_rec[expr.name] = _Scheme(frozenset(), tv_rec)
                s1, t_val = self.infer(env_rec, expr.val, depth + 1)
                s_rec = self.unify(_apply_subst(s1, tv_rec), t_val)
                s_val = _compose_subst(s_rec, s1)
                t_val_final = _apply_subst(s_val, t_val)
                env1 = _apply_subst_env(s_val, env)
                scheme = self.generalize(env1, t_val_final)
            else:
                s_val, t_val_final = self.infer(env, expr.val, depth + 1)
                env1 = _apply_subst_env(s_val, env)
                scheme = self.generalize(env1, t_val_final)
            _, scheme_str, _, _ = _format_scheme(scheme)
            self.let_bindings.append({"name": expr.name, "scheme": scheme_str, "is_rec": expr.is_rec})
            env2 = dict(env1)
            env2[expr.name] = scheme
            s2, t_body = self.infer(env2, expr.body, depth + 1)
            return _compose_subst(s2, s_val), t_body
        if isinstance(expr, _HMIf):
            s1, t_cond = self.infer(env, expr.cond, depth + 1)
            s_cond = self.unify(t_cond, _T_BOOL)
            s1c = _compose_subst(s_cond, s1)
            env1 = _apply_subst_env(s1c, env)
            s2, t_then = self.infer(env1, expr.then_branch, depth + 1)
            s12 = _compose_subst(s2, s1c)
            env2 = _apply_subst_env(s12, env)
            s3, t_else = self.infer(env2, expr.else_branch, depth + 1)
            s4 = self.unify(_apply_subst(s3, t_then), t_else)
            s_all = _compose_subst(s4, _compose_subst(s3, s12))
            return s_all, _apply_subst(s4, t_else)
        if isinstance(expr, _HMTuple):
            acc_s: dict[str, _HMType] = {}
            elem_types: list[_HMType] = []
            for el in expr.elements:
                si, ti = self.infer(_apply_subst_env(acc_s, env), el, depth + 1)
                acc_s = _compose_subst(si, acc_s)
                elem_types = [_apply_subst(si, prev) for prev in elem_types]
                elem_types.append(ti)
            return acc_s, _TTuple(tuple(elem_types))
        if isinstance(expr, _HMList):
            tv_el = self.fresh()
            acc_s = {}
            cur_el: _HMType = tv_el
            for el in expr.elements:
                si, ti = self.infer(_apply_subst_env(acc_s, env), el, depth + 1)
                acc_s = _compose_subst(si, acc_s)
                cur_el = _apply_subst(si, cur_el)
                su = self.unify(cur_el, ti)
                acc_s = _compose_subst(su, acc_s)
                cur_el = _apply_subst(su, cur_el)
            return acc_s, _TList(cur_el)
        raise TypeError(f"Unknown HM expr node: {type(expr).__name__}")


def solve_hindley_milner_infer(params: dict[str, Any]) -> dict[str, Any]:
    expr_str = _as_str(params.get("expr"), "expr", max_len=MAX_EXPR_LEN).strip()
    if not expr_str:
        return _fail("Parameter 'expr' must be a non-empty ML expression")
    include_prelude = _as_bool(params.get("include_prelude"), "include_prelude", default=True)
    user_env_raw = params.get("env")
    expected_type_raw = params.get("expected_type")

    env = _build_hm_initial_env(include_prelude=include_prelude)
    if user_env_raw is not None:
        if not isinstance(user_env_raw, dict):
            return _fail("Parameter 'env' must be a dict mapping variable names to type strings")
        if len(user_env_raw) > MAX_HM_ENV_ENTRIES:
            return _fail(f"Parameter 'env' exceeds maximum entries ({MAX_HM_ENV_ENTRIES})")
        for k, v in user_env_raw.items():
            if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", k):
                return _fail(f"Invalid identifier {k!r} in 'env'")
            type_str = _as_str(v, f"env[{k}]", max_len=512).strip()
            try:
                sc = _HMTypeParser(_hm_tokenize_type(type_str)).parse_scheme(auto_quantify=True)
            except _HMParseError as exc:
                return _fail(f"Invalid type annotation for env[{k!r}]: {exc}")
            env[k] = sc

    expected_scheme: _Scheme | None = None
    if expected_type_raw is not None:
        exp_str = _as_str(expected_type_raw, "expected_type", max_len=512).strip()
        try:
            expected_scheme = _HMTypeParser(_hm_tokenize_type(exp_str)).parse_scheme(auto_quantify=True)
        except _HMParseError as exc:
            return _fail(f"Invalid 'expected_type' annotation: {exc}")

    try:
        lexemes = _hm_tokenize(expr_str)
        parser = _HMParser(lexemes)
        ast_expr = parser.parse()
    except _HMParseError as exc:
        return _fail(f"HMParseError: {exc}")

    engine = _AlgorithmW()
    try:
        final_subst, raw_type = engine.infer(env, ast_expr)
        final_type = _apply_subst(final_subst, raw_type)
        env_after = _apply_subst_env(final_subst, env)
        principal = engine.generalize(env_after, final_type)
        mono_str, scheme_str, q_vars, canon_body = _format_scheme(principal)
    except _HMTypeError as terr:
        res_err: dict[str, Any] = {
            "ok": True,
            "mode": "hindley_milner_infer",
            "expr": expr_str,
            "well_typed": False,
            "principal_type": None,
            "principal_scheme": None,
            "quantified_vars": [],
            "is_polymorphic": False,
            "occurs_check_triggered": terr.kind == "occurs_check",
            "type_error": {
                "kind": terr.kind,
                "message": terr.message,
                "left_type": terr.left_type,
                "right_type": terr.right_type,
                "variable": terr.variable,
            },
            "let_bindings": engine.let_bindings,
            "unification_steps": engine.unify_steps,
            "ast_nodes": parser.node_count,
        }
        if expected_scheme is not None:
            res_err["matches_expected"] = False
        return res_err

    res: dict[str, Any] = {
        "ok": True,
        "mode": "hindley_milner_infer",
        "expr": expr_str,
        "well_typed": True,
        "principal_type": mono_str,
        "principal_scheme": scheme_str,
        "quantified_vars": q_vars,
        "is_polymorphic": len(q_vars) > 0,
        "occurs_check_triggered": False,
        "type_error": None,
        "type_ast": _type_to_ast_dict(canon_body),
        "let_bindings": engine.let_bindings,
        "unification_steps": engine.unify_steps,
        "ast_nodes": parser.node_count,
        "verified": True,
    }
    if expected_scheme is not None:
        res["matches_expected"] = _hm_schemes_alpha_equiv(principal, expected_scheme)
    return res


# ===========================================================================
# MODE 2: UNTYPED LAMBDA CALCULUS REDUCTION & CHURCH ARITHMETIC ENGINE
# ===========================================================================
class _LCParseError(ValueError):
    """Syntax or resource cap error in lambda calculus parsing."""


class _LCSizeCapError(Exception):
    """Term size exceeded strict safety cap during beta-reduction."""


class _LCTerm:
    pass


@dataclass(frozen=True)
class _LCVar(_LCTerm):
    name: str


@dataclass(frozen=True)
class _LCLam(_LCTerm):
    param: str
    body: _LCTerm


@dataclass(frozen=True)
class _LCApp(_LCTerm):
    fn: _LCTerm
    arg: _LCTerm


_LC_STANDARD_COMBINATORS: dict[str, str] = {
    "I": r"\x. x",
    "K": r"\x.\y. x",
    "S": r"\x.\y.\z. x z (y z)",
    "B": r"\f.\g.\x. f (g x)",
    "C": r"\f.\x.\y. f y x",
    "W": r"\f.\x. f x x",
    "TRUE": r"\t.\f. t",
    "FALSE": r"\t.\f. f",
    "AND": r"\p.\q. p q p",
    "OR": r"\p.\q. p p q",
    "NOT": r"\p.\a.\b. p b a",
    "IF": r"\p.\a.\b. p a b",
    "PAIR": r"\x.\y.\f. f x y",
    "FST": r"\p. p (\x.\y. x)",
    "SND": r"\p. p (\x.\y. y)",
    "SUCC": r"\n.\f.\x. f (n f x)",
    "PLUS": r"\m.\n.\f.\x. m f (n f x)",
    "MULT": r"\m.\n.\f. m (n f)",
    "POW": r"\b.\e. e b",
    "ISZERO": r"\n. n (\x.\t.\f. f) (\t.\f. t)",
    "PRED": r"\n.\f.\x. n (\g.\h. h (g f)) (\u. x) (\u. u)",
    "SUB": r"\m.\n. n (\k.\f.\x. k (\g.\h. h (g f)) (\u. x) (\u. u)) m",
    "OMEGA": r"(\x. x x) (\x. x x)",
    "Y": r"\f. (\x. f (x x)) (\x. f (x x))",
}


def _lc_church_numeral_term(n: int) -> _LCTerm:
    body: _LCTerm = _LCVar("x")
    for _ in range(n):
        body = _LCApp(_LCVar("f"), body)
    return _LCLam("f", _LCLam("x", body))


def _lc_tokenize(src: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] in ("->", "=>"):
            out.append(("->", src[i : i + 2]))
            i += 2
            continue
        if ch in ("\\", "λ"):
            out.append(("LAM", ch))
            i += 1
            continue
        if ch in "().=":
            out.append((ch, ch))
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            out.append(("INT", src[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] in ("_", "'")):
                j += 1
            word = src[i:j]
            if word in ("fun", "let", "in"):
                out.append((word, word))
            else:
                out.append(("IDENT", word))
            i = j
            continue
        raise _LCParseError(f"Unexpected character {ch!r} at offset {i}")
    out.append(("EOF", ""))
    return out


class _LCParser:
    def __init__(self, lexemes: list[tuple[str, str]], *, parse_church_numerals: bool) -> None:
        self._lex = lexemes
        self._pos = 0
        self._nodes = 0
        self._parse_church = parse_church_numerals

    def _bump(self, count: int = 1) -> None:
        self._nodes += count
        if self._nodes > MAX_AST_NODES:
            raise _LCParseError(f"Lambda term exceeds maximum AST node cap ({MAX_AST_NODES})")

    def _peek(self) -> tuple[str, str]:
        return self._lex[self._pos]

    def _next(self) -> tuple[str, str]:
        item = self._lex[self._pos]
        if item[0] != "EOF":
            self._pos += 1
        return item

    def _expect(self, kind: str) -> str:
        k, v = self._peek()
        if k != kind:
            raise _LCParseError(f"Expected {kind!r}, got {v or k!r}")
        self._pos += 1
        return v

    def parse(self) -> _LCTerm:
        term = self._parse_term(0)
        if self._peek()[0] != "EOF":
            k, v = self._peek()
            raise _LCParseError(f"Unexpected trailing symbol {v or k!r}")
        return term

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_PARSE_DEPTH:
            raise _LCParseError(f"Lambda term exceeds maximum nesting depth ({MAX_PARSE_DEPTH})")

    def _parse_term(self, depth: int) -> _LCTerm:
        self._check_depth(depth)
        k = self._peek()[0]
        if k in ("LAM", "fun"):
            return self._parse_lam(depth + 1)
        if k == "let":
            return self._parse_let(depth + 1)
        return self._parse_app(depth + 1)

    def _parse_lam(self, depth: int) -> _LCTerm:
        self._check_depth(depth)
        self._next()
        params: list[str] = [self._expect("IDENT")]
        while self._peek()[0] == "IDENT":
            params.append(self._next()[1])
            if len(params) > 32:
                raise _LCParseError("Too many parameters in lambda abstraction (>32)")
        if self._peek()[0] in (".", "->"):
            self._next()
        else:
            raise _LCParseError(f"Expected '.' or '->' after lambda params, got {self._peek()[1] or self._peek()[0]!r}")
        body = self._parse_term(depth + 1)
        for p in reversed(params):
            self._bump()
            body = _LCLam(p, body)
        return body

    def _parse_let(self, depth: int) -> _LCTerm:
        self._check_depth(depth)
        self._expect("let")
        name = self._expect("IDENT")
        self._expect("=")
        val = self._parse_term(depth + 1)
        self._expect("in")
        body = self._parse_term(depth + 1)
        self._bump(2)
        return _LCApp(_LCLam(name, body), val)

    def _parse_app(self, depth: int) -> _LCTerm:
        self._check_depth(depth)
        node = self._parse_atom(depth + 1)
        while self._peek()[0] in ("IDENT", "INT", "(", "LAM", "fun"):
            if self._peek()[0] in ("LAM", "fun"):
                arg = self._parse_lam(depth + 1)
            else:
                arg = self._parse_atom(depth + 1)
            self._bump()
            node = _LCApp(node, arg)
        return node

    def _parse_atom(self, depth: int) -> _LCTerm:
        self._check_depth(depth)
        k, v = self._peek()
        if k == "IDENT":
            self._next()
            self._bump()
            return _LCVar(v)
        if k == "INT":
            if not self._parse_church:
                raise _LCParseError(f"Integer literal {v!r} not allowed when parse_church_numerals=False")
            self._next()
            iv = int(v)
            if iv > MAX_LC_CHURCH_LITERAL:
                raise _LCParseError(f"Church numeral literal {iv} exceeds cap ({MAX_LC_CHURCH_LITERAL})")
            self._bump(2 + 2 * iv)
            return _lc_church_numeral_term(iv)
        if k == "(":
            self._next()
            inner = self._parse_term(depth + 1)
            self._expect(")")
            return inner
        raise _LCParseError(f"Expected lambda term atom, got {v or k!r}")


def _lc_node_count(term: _LCTerm) -> int:
    stack: list[_LCTerm] = [term]
    count = 0
    while stack:
        cur = stack.pop()
        count += 1
        if isinstance(cur, _LCLam):
            stack.append(cur.body)
        elif isinstance(cur, _LCApp):
            stack.append(cur.fn)
            stack.append(cur.arg)
    return count


def _lc_free_vars(term: _LCTerm) -> frozenset[str]:
    stack: list[tuple[_LCTerm, frozenset[str]]] = [(term, frozenset())]
    fvs: set[str] = set()
    while stack:
        cur, bound = stack.pop()
        if isinstance(cur, _LCVar):
            if cur.name not in bound:
                fvs.add(cur.name)
        elif isinstance(cur, _LCLam):
            stack.append((cur.body, bound | {cur.param}))
        elif isinstance(cur, _LCApp):
            stack.append((cur.fn, bound))
            stack.append((cur.arg, bound))
    return frozenset(fvs)


def _lc_fresh_var(base_name: str, avoid: frozenset[str]) -> str:
    stem = re.sub(r"[0-9]+$", "", base_name) or "v"
    idx = 1
    while True:
        cand = f"{stem}{idx}"
        if cand not in avoid:
            return cand
        idx += 1


def _lc_substitute(
    term: _LCTerm,
    var: str,
    repl: _LCTerm,
    *,
    repl_fvs: frozenset[str] | None = None,
    budget: list[int],
    depth: int = 0,
) -> tuple[_LCTerm, int]:
    if depth > 256:
        raise _LCSizeCapError("Substitution recursion depth cap exceeded")
    if budget[0] <= 0:
        raise _LCSizeCapError("Term size cap exceeded during substitution")
    if repl_fvs is None:
        repl_fvs = _lc_free_vars(repl)

    if isinstance(term, _LCVar):
        if term.name == var:
            sz = _lc_node_count(repl)
            budget[0] -= sz
            if budget[0] < 0:
                raise _LCSizeCapError("Term size cap exceeded during substitution")
            return repl, 0
        budget[0] -= 1
        return term, 0

    if isinstance(term, _LCApp):
        budget[0] -= 1
        new_fn, a1 = _lc_substitute(term.fn, var, repl, repl_fvs=repl_fvs, budget=budget, depth=depth + 1)
        new_arg, a2 = _lc_substitute(term.arg, var, repl, repl_fvs=repl_fvs, budget=budget, depth=depth + 1)
        return _LCApp(new_fn, new_arg), a1 + a2

    if isinstance(term, _LCLam):
        if term.param == var:
            sz = _lc_node_count(term)
            budget[0] -= sz
            if budget[0] < 0:
                raise _LCSizeCapError("Term size cap exceeded during substitution")
            return term, 0
        body_fvs = _lc_free_vars(term.body)
        if var not in body_fvs:
            sz = _lc_node_count(term)
            budget[0] -= sz
            if budget[0] < 0:
                raise _LCSizeCapError("Term size cap exceeded during substitution")
            return term, 0
        if term.param in repl_fvs:
            avoid = body_fvs | repl_fvs | {var, term.param}
            fresh = _lc_fresh_var(term.param, avoid)
            rename_budget = [budget[0] + _lc_node_count(term.body) + 16]
            renamed_body, _ = _lc_substitute(
                term.body,
                term.param,
                _LCVar(fresh),
                repl_fvs=frozenset({fresh}),
                budget=rename_budget,
                depth=depth + 1,
            )
            budget[0] -= 1
            new_body, sub_alphas = _lc_substitute(
                renamed_body, var, repl, repl_fvs=repl_fvs, budget=budget, depth=depth + 1
            )
            return _LCLam(fresh, new_body), 1 + sub_alphas
        budget[0] -= 1
        new_body, sub_alphas = _lc_substitute(
            term.body, var, repl, repl_fvs=repl_fvs, budget=budget, depth=depth + 1
        )
        return _LCLam(term.param, new_body), sub_alphas

    raise TypeError(f"Unknown lambda term node: {type(term).__name__}")


def _lc_to_debruijn(term: _LCTerm, env: tuple[str, ...] = (), depth: int = 0) -> Any:
    if depth > 256:
        raise _LCSizeCapError("De Bruijn conversion depth cap exceeded")
    if isinstance(term, _LCVar):
        try:
            idx = env.index(term.name)
            return ("B", idx)
        except ValueError:
            return ("F", term.name)
    if isinstance(term, _LCLam):
        return ("L", _lc_to_debruijn(term.body, (term.param,) + env, depth + 1))
    if isinstance(term, _LCApp):
        return (
            "A",
            _lc_to_debruijn(term.fn, env, depth + 1),
            _lc_to_debruijn(term.arg, env, depth + 1),
        )
    raise TypeError(f"Unknown lambda term node: {type(term).__name__}")


def _lc_debruijn_str(db: Any) -> str:
    tag = db[0]
    if tag == "B":
        return str(db[1])
    if tag == "F":
        return str(db[1])
    if tag == "L":
        return f"(\\. {_lc_debruijn_str(db[1])})"
    if tag == "A":
        return f"({_lc_debruijn_str(db[1])} {_lc_debruijn_str(db[2])})"
    return "?"


def _lc_alpha_equiv(t1: _LCTerm, t2: _LCTerm) -> bool:
    return _lc_to_debruijn(t1) == _lc_to_debruijn(t2)


def _lc_decode_church_numeral(db: Any) -> int | None:
    if not (isinstance(db, tuple) and db[0] == "L"):
        return None
    inner1 = db[1]
    if not (isinstance(inner1, tuple) and inner1[0] == "L"):
        return None
    cur = inner1[1]
    count = 0
    while isinstance(cur, tuple) and cur[0] == "A":
        fn, arg = cur[1], cur[2]
        if fn != ("B", 1):
            return None
        count += 1
        cur = arg
        if count > 10_000:
            return None
    if cur == ("B", 0):
        return count
    return None


def _lc_decode_church_bool(db: Any) -> bool | None:
    if db == ("L", ("L", ("B", 1))):
        return True
    if db == ("L", ("L", ("B", 0))):
        return False
    return None


def _lc_pretty(term: _LCTerm, *, parent_ctx: str = "top", depth: int = 0) -> str:
    if depth > 128:
        return "<...>"
    if isinstance(term, _LCVar):
        return term.name
    if isinstance(term, _LCLam):
        s = f"\\{term.param}. {_lc_pretty(term.body, parent_ctx='lam', depth=depth + 1)}"
        if parent_ctx in ("app_fn", "app_arg"):
            return f"({s})"
        return s
    if isinstance(term, _LCApp):
        fn_s = _lc_pretty(term.fn, parent_ctx="app_fn", depth=depth + 1)
        arg_s = _lc_pretty(term.arg, parent_ctx="app_arg", depth=depth + 1)
        s = f"{fn_s} {arg_s}"
        if parent_ctx == "app_arg":
            return f"({s})"
        return s
    return str(term)


def _lc_step_normal_order(term: _LCTerm, max_nodes: int, depth: int = 0) -> tuple[_LCTerm | None, int]:
    if depth > 256:
        raise _LCSizeCapError("Reduction depth cap exceeded")
    if isinstance(term, _LCApp):
        if isinstance(term.fn, _LCLam):
            budget = [max_nodes]
            res, alphas = _lc_substitute(term.fn.body, term.fn.param, term.arg, budget=budget)
            return res, alphas
        new_fn, alphas = _lc_step_normal_order(term.fn, max_nodes, depth + 1)
        if new_fn is not None:
            return _LCApp(new_fn, term.arg), alphas
        new_arg, alphas = _lc_step_normal_order(term.arg, max_nodes, depth + 1)
        if new_arg is not None:
            return _LCApp(term.fn, new_arg), alphas
        return None, 0
    if isinstance(term, _LCLam):
        new_body, alphas = _lc_step_normal_order(term.body, max_nodes, depth + 1)
        if new_body is not None:
            return _LCLam(term.param, new_body), alphas
        return None, 0
    return None, 0


def _lc_step_call_by_value(term: _LCTerm, max_nodes: int, depth: int = 0) -> tuple[_LCTerm | None, int]:
    if depth > 256:
        raise _LCSizeCapError("Reduction depth cap exceeded")
    if isinstance(term, _LCApp):
        new_fn, alphas = _lc_step_call_by_value(term.fn, max_nodes, depth + 1)
        if new_fn is not None:
            return _LCApp(new_fn, term.arg), alphas
        new_arg, alphas = _lc_step_call_by_value(term.arg, max_nodes, depth + 1)
        if new_arg is not None:
            return _LCApp(term.fn, new_arg), alphas
        if isinstance(term.fn, _LCLam):
            budget = [max_nodes]
            res, alphas = _lc_substitute(term.fn.body, term.fn.param, term.arg, budget=budget)
            return res, alphas
        return None, 0
    return None, 0


def _lc_step_applicative_order(term: _LCTerm, max_nodes: int, depth: int = 0) -> tuple[_LCTerm | None, int]:
    if depth > 256:
        raise _LCSizeCapError("Reduction depth cap exceeded")
    if isinstance(term, _LCApp):
        new_fn, alphas = _lc_step_applicative_order(term.fn, max_nodes, depth + 1)
        if new_fn is not None:
            return _LCApp(new_fn, term.arg), alphas
        new_arg, alphas = _lc_step_applicative_order(term.arg, max_nodes, depth + 1)
        if new_arg is not None:
            return _LCApp(term.fn, new_arg), alphas
        if isinstance(term.fn, _LCLam):
            budget = [max_nodes]
            res, alphas = _lc_substitute(term.fn.body, term.fn.param, term.arg, budget=budget)
            return res, alphas
        return None, 0
    if isinstance(term, _LCLam):
        new_body, alphas = _lc_step_applicative_order(term.body, max_nodes, depth + 1)
        if new_body is not None:
            return _LCLam(term.param, new_body), alphas
        return None, 0
    return None, 0


def _lc_expand_definitions(
    term: _LCTerm,
    defs: dict[str, _LCTerm],
    max_nodes: int,
) -> _LCTerm:
    """Safely expand free macro names with cycle detection and node cap."""
    cur = term
    for _ in range(len(defs) + 2):
        fvs = _lc_free_vars(cur)
        expandable = [name for name in sorted(fvs) if name in defs]
        if not expandable:
            return cur
        changed = False
        for name in expandable:
            if name in _lc_free_vars(defs[name]):
                raise _LCParseError(f"Cyclic macro definition for '{name}' is not allowed")
            budget = [max_nodes]
            try:
                cur, _ = _lc_substitute(cur, name, defs[name], budget=budget)
            except _LCSizeCapError as exc:
                raise _LCParseError(f"Macro expansion exceeded term size cap: {exc}") from exc
            changed = True
        if not changed:
            break
    if any(name in defs for name in _lc_free_vars(cur)):
        raise _LCParseError("Cyclic macro definitions detected during expansion")
    return cur


def _lc_reduce_term(
    term: _LCTerm,
    *,
    strategy: str,
    max_steps: int,
    max_nodes: int,
    detect_cycles: bool,
    trace_limit: int,
) -> dict[str, Any]:
    step_fn_map: dict[str, Callable[[_LCTerm, int], tuple[_LCTerm | None, int]]] = {
        "normal_order": _lc_step_normal_order,
        "call_by_value": _lc_step_call_by_value,
        "applicative_order": _lc_step_applicative_order,
    }
    step_fn = step_fn_map[strategy]

    cur = term
    trace: list[str] = [_lc_pretty(cur)] if trace_limit > 0 else []
    seen_hashes: dict[str, int] = {}
    if detect_cycles:
        db0 = _lc_debruijn_str(_lc_to_debruijn(cur))
        h0 = hashlib.sha256(db0.encode("utf-8")).hexdigest()
        seen_hashes[h0] = 0

    steps = 0
    total_alphas = 0
    termination_status = "normal_form"
    cycle_detected = False
    cycle_period: int | None = None
    step_budget_exceeded = False
    term_size_cap_exceeded = False

    while True:
        try:
            nxt, alphas = step_fn(cur, max_nodes)
        except _LCSizeCapError:
            termination_status = "term_size_cap_exceeded"
            term_size_cap_exceeded = True
            break

        if nxt is None:
            termination_status = "normal_form"
            break

        if steps >= max_steps:
            termination_status = "step_budget_exceeded"
            step_budget_exceeded = True
            break

        if _lc_node_count(nxt) > max_nodes:
            termination_status = "term_size_cap_exceeded"
            term_size_cap_exceeded = True
            break

        steps += 1
        total_alphas += alphas
        cur = nxt
        if len(trace) < trace_limit:
            trace.append(_lc_pretty(cur))

        if detect_cycles:
            try:
                db_str = _lc_debruijn_str(_lc_to_debruijn(cur))
            except _LCSizeCapError:
                termination_status = "term_size_cap_exceeded"
                term_size_cap_exceeded = True
                break
            h = hashlib.sha256(db_str.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                termination_status = "cycle_detected"
                cycle_detected = True
                cycle_period = steps - seen_hashes[h]
                break
            seen_hashes[h] = steps

    final_db = _lc_to_debruijn(cur)
    final_db_str = _lc_debruijn_str(final_db)
    fvs = sorted(_lc_free_vars(cur))
    terminated = termination_status == "normal_form"

    return {
        "final_term": cur,
        "final_db": final_db,
        "normal_form": _lc_pretty(cur),
        "terminated": terminated,
        "normal_form_reached": terminated,
        "termination_status": termination_status,
        "cycle_detected": cycle_detected,
        "cycle_period": cycle_period,
        "step_budget_exceeded": step_budget_exceeded,
        "term_size_cap_exceeded": term_size_cap_exceeded,
        "steps_taken": steps,
        "alpha_conversions": total_alphas,
        "final_node_count": _lc_node_count(cur),
        "free_vars": fvs,
        "is_closed": len(fvs) == 0,
        "de_bruijn": final_db_str,
        "church_numeral": _lc_decode_church_numeral(final_db),
        "church_bool": _lc_decode_church_bool(final_db),
        "trace": trace,
    }


def solve_lambda_calculus_reduce(params: dict[str, Any]) -> dict[str, Any]:
    expr_str = _as_str(params.get("expr"), "expr", max_len=MAX_EXPR_LEN).strip()
    if not expr_str:
        return _fail("Parameter 'expr' must be a non-empty lambda calculus term")

    strategy = _as_str(params.get("strategy"), "strategy", default="normal_order", max_len=64).strip().lower()
    if strategy not in ("normal_order", "call_by_value", "applicative_order"):
        return _fail(
            f"Unknown strategy '{strategy}'; expected one of: normal_order, call_by_value, applicative_order"
        )

    max_steps = _as_int(params.get("max_steps"), "max_steps", default=DEFAULT_LC_STEPS, min_val=0, max_val=MAX_LC_STEPS)
    max_nodes = _as_int(
        params.get("max_term_nodes"),
        "max_term_nodes",
        default=DEFAULT_LC_TERM_NODES,
        min_val=16,
        max_val=MAX_LC_TERM_NODES,
    )
    detect_cycles = _as_bool(params.get("detect_cycles"), "detect_cycles", default=True)
    parse_church = _as_bool(params.get("parse_church_numerals"), "parse_church_numerals", default=True)
    include_std = _as_bool(params.get("include_standard_combinators"), "include_standard_combinators", default=False)
    trace_limit = _as_int(params.get("trace_limit"), "trace_limit", default=DEFAULT_LC_TRACE, min_val=0, max_val=MAX_LC_TRACE)

    raw_defs: dict[str, str] = {}
    if include_std:
        raw_defs.update(_LC_STANDARD_COMBINATORS)
    user_defs = params.get("definitions")
    if user_defs is not None:
        if not isinstance(user_defs, dict):
            return _fail("Parameter 'definitions' must be a dictionary mapping names to lambda terms")
        if len(user_defs) > MAX_LC_DEFINITIONS:
            return _fail(f"Parameter 'definitions' exceeds cap ({MAX_LC_DEFINITIONS})")
        for k, v in user_defs.items():
            if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", k):
                return _fail(f"Invalid definition name {k!r}")
            raw_defs[k] = _as_str(v, f"definitions[{k}]", max_len=1024).strip()

    parsed_defs: dict[str, _LCTerm] = {}
    for k, v in raw_defs.items():
        try:
            parsed_defs[k] = _LCParser(_lc_tokenize(v), parse_church_numerals=parse_church).parse()
        except _LCParseError as exc:
            return _fail(f"Invalid lambda definition '{k}': {exc}")

    try:
        term = _LCParser(_lc_tokenize(expr_str), parse_church_numerals=parse_church).parse()
        if parsed_defs:
            term = _lc_expand_definitions(term, parsed_defs, max_nodes)
    except _LCParseError as exc:
        return _fail(f"LambdaParseError: {exc}")

    red = _lc_reduce_term(
        term,
        strategy=strategy,
        max_steps=max_steps,
        max_nodes=max_nodes,
        detect_cycles=detect_cycles,
        trace_limit=trace_limit,
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "lambda_calculus_reduce",
        "strategy": strategy,
        "initial_expr": _lc_pretty(term),
        "normal_form": red["normal_form"],
        "terminated": red["terminated"],
        "normal_form_reached": red["normal_form_reached"],
        "termination_status": red["termination_status"],
        "cycle_detected": red["cycle_detected"],
        "cycle_period": red["cycle_period"],
        "step_budget_exceeded": red["step_budget_exceeded"],
        "term_size_cap_exceeded": red["term_size_cap_exceeded"],
        "steps_taken": red["steps_taken"],
        "alpha_conversions": red["alpha_conversions"],
        "final_node_count": red["final_node_count"],
        "free_vars": red["free_vars"],
        "is_closed": red["is_closed"],
        "de_bruijn": red["de_bruijn"],
        "church_numeral": red["church_numeral"],
        "church_bool": red["church_bool"],
        "trace": red["trace"],
    }

    compare_raw = params.get("compare_expr")
    if compare_raw is not None:
        cmp_str = _as_str(compare_raw, "compare_expr", max_len=MAX_EXPR_LEN).strip()
        try:
            cmp_term = _LCParser(_lc_tokenize(cmp_str), parse_church_numerals=parse_church).parse()
            if parsed_defs:
                cmp_term = _lc_expand_definitions(cmp_term, parsed_defs, max_nodes)
        except _LCParseError as exc:
            return _fail(f"LambdaParseError in compare_expr: {exc}")
        out["alpha_equivalent_initial"] = _lc_alpha_equiv(term, cmp_term)
        red_cmp = _lc_reduce_term(
            cmp_term,
            strategy=strategy,
            max_steps=max_steps,
            max_nodes=max_nodes,
            detect_cycles=detect_cycles,
            trace_limit=0,
        )
        out["compare_normal_form"] = red_cmp["normal_form"]
        out["compare_terminated"] = red_cmp["terminated"]
        if red["terminated"] and red_cmp["terminated"]:
            out["beta_equivalent"] = red["final_db"] == red_cmp["final_db"]
        else:
            out["beta_equivalent"] = None

    return out


# ===========================================================================
# MODE 3: CONTEXT-FREE GRAMMAR LL(1), LEFT-RECURSION, SLR(1) & CYK ANALYZER
# ===========================================================================
class _CFGError(ValueError):
    """Invalid CFG input or cap violation."""


def _cfg_normalize_rhs(raw_rhs: Any) -> tuple[str, ...]:
    if isinstance(raw_rhs, str):
        stripped = raw_rhs.strip()
        if stripped in _EPSILON_ALIASES:
            return ()
        parts = stripped.split()
    elif isinstance(raw_rhs, list):
        parts = []
        for item in raw_rhs:
            if not isinstance(item, str):
                raise _CFGError(f"Grammar symbol must be a string, got {type(item).__name__}")
            s = item.strip()
            if s in _EPSILON_ALIASES:
                continue
            parts.append(s)
    else:
        raise _CFGError(f"Production RHS must be a list of strings or a string, got {type(raw_rhs).__name__}")

    if len(parts) > MAX_CFG_RHS_LEN:
        raise _CFGError(f"Production RHS length {len(parts)} exceeds cap ({MAX_CFG_RHS_LEN})")
    for sym in parts:
        if sym == _EOF_SYM:
            raise _CFGError(f"Reserved EOF symbol {_EOF_SYM!r} cannot appear in production RHS")
        if len(sym) > 64:
            raise _CFGError(f"Grammar symbol {sym[:24]!r}... exceeds max length (64)")
    return tuple(parts)


def _cfg_parse_grammar(
    raw_prods: Any, start_symbol_raw: Any
) -> tuple[str, list[str], list[str], dict[str, list[tuple[str, ...]]], list[tuple[str, tuple[str, ...]]]]:
    prods_by_nt: dict[str, list[tuple[str, ...]]] = {}
    nt_order: list[str] = []

    if isinstance(raw_prods, dict):
        if not raw_prods:
            raise _CFGError("Grammar 'productions' dictionary cannot be empty")
        for lhs_raw, rhs_list in raw_prods.items():
            if not isinstance(lhs_raw, str) or not lhs_raw.strip():
                raise _CFGError(f"Nonterminal LHS must be a non-empty string, got {lhs_raw!r}")
            lhs = lhs_raw.strip()
            if lhs == _EOF_SYM or lhs in _EPSILON_ALIASES:
                raise _CFGError(f"Invalid nonterminal name {lhs!r}")
            if not isinstance(rhs_list, list) or not rhs_list:
                raise _CFGError(f"Productions for nonterminal {lhs!r} must be a non-empty list")
            if lhs not in prods_by_nt:
                prods_by_nt[lhs] = []
                nt_order.append(lhs)
            for alt in rhs_list:
                prods_by_nt[lhs].append(_cfg_normalize_rhs(alt))
    elif isinstance(raw_prods, list):
        if not raw_prods:
            raise _CFGError("Grammar 'productions' list cannot be empty")
        for idx, line in enumerate(raw_prods):
            if not isinstance(line, str):
                raise _CFGError(f"Production rule #{idx} must be a string")
            if "->" not in line:
                raise _CFGError(f"Production rule #{idx} missing '->': {line!r}")
            lhs_s, rhs_s = line.split("->", 1)
            lhs = lhs_s.strip()
            if not lhs or lhs == _EOF_SYM or lhs in _EPSILON_ALIASES:
                raise _CFGError(f"Invalid nonterminal LHS {lhs!r} in rule #{idx}")
            if lhs not in prods_by_nt:
                prods_by_nt[lhs] = []
                nt_order.append(lhs)
            for alt_str in rhs_s.split("|"):
                prods_by_nt[lhs].append(_cfg_normalize_rhs(alt_str))
    else:
        raise _CFGError("Parameter 'productions' must be a dict or list of BNF rule strings")

    if len(nt_order) > MAX_CFG_NONTERMINALS:
        raise _CFGError(f"Nonterminal count {len(nt_order)} exceeds cap ({MAX_CFG_NONTERMINALS})")

    # Deduplicate identical alternatives while preserving order
    flat_prods: list[tuple[str, tuple[str, ...]]] = []
    for lhs in nt_order:
        seen_rhs: set[tuple[str, ...]] = set()
        deduped: list[tuple[str, ...]] = []
        for rhs in prods_by_nt[lhs]:
            if rhs not in seen_rhs:
                seen_rhs.add(rhs)
                deduped.append(rhs)
                flat_prods.append((lhs, rhs))
        prods_by_nt[lhs] = deduped

    if len(flat_prods) > MAX_CFG_PRODUCTIONS:
        raise _CFGError(f"Production count {len(flat_prods)} exceeds cap ({MAX_CFG_PRODUCTIONS})")

    start = nt_order[0] if start_symbol_raw is None else _as_str(start_symbol_raw, "start_symbol", max_len=64).strip()
    if start not in prods_by_nt:
        raise _CFGError(f"Start symbol {start!r} is not a defined nonterminal in productions")

    nt_set = set(nt_order)
    terminals_set: set[str] = set()
    for _, rhs in flat_prods:
        for sym in rhs:
            if sym not in nt_set:
                terminals_set.add(sym)

    return start, nt_order, sorted(terminals_set), prods_by_nt, flat_prods


def _cfg_format_prod(lhs: str, rhs: tuple[str, ...]) -> str:
    rhs_str = " ".join(rhs) if rhs else _EPSILON_SYM
    return f"{lhs} -> {rhs_str}"


def _cfg_compute_nullable(
    nonterminals: list[str], flat_prods: list[tuple[str, tuple[str, ...]]]
) -> set[str]:
    nullable: set[str] = set()
    changed = True
    while changed:
        changed = False
        for lhs, rhs in flat_prods:
            if lhs not in nullable and all(sym in nullable for sym in rhs):
                nullable.add(lhs)
                changed = True
    return nullable


def _cfg_first_of_seq(
    seq: Sequence[str],
    first_map: dict[str, set[str]],
    nullable: set[str],
    nt_set: set[str],
) -> tuple[set[str], bool]:
    out: set[str] = set()
    all_null = True
    for sym in seq:
        if sym in nt_set:
            out.update(first_map[sym])
            if sym not in nullable:
                all_null = False
                break
        else:
            out.add(sym)
            all_null = False
            break
    return out, all_null


def _cfg_compute_first_follow(
    start: str,
    nonterminals: list[str],
    flat_prods: list[tuple[str, tuple[str, ...]]],
    nullable: set[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    nt_set = set(nonterminals)
    # FIRST without epsilon (epsilon membership tracked exactly via `nullable`)
    first_map: dict[str, set[str]] = {nt: set() for nt in nonterminals}
    changed = True
    while changed:
        changed = False
        for lhs, rhs in flat_prods:
            seq_first, _ = _cfg_first_of_seq(rhs, first_map, nullable, nt_set)
            before = len(first_map[lhs])
            first_map[lhs].update(seq_first)
            if len(first_map[lhs]) > before:
                changed = True

    follow_map: dict[str, set[str]] = {nt: set() for nt in nonterminals}
    follow_map[start].add(_EOF_SYM)
    changed = True
    while changed:
        changed = False
        for lhs, rhs in flat_prods:
            for idx, sym in enumerate(rhs):
                if sym not in nt_set:
                    continue
                beta_first, beta_null = _cfg_first_of_seq(rhs[idx + 1 :], first_map, nullable, nt_set)
                before = len(follow_map[sym])
                follow_map[sym].update(beta_first)
                if beta_null:
                    follow_map[sym].update(follow_map[lhs])
                if len(follow_map[sym]) > before:
                    changed = True

    return first_map, follow_map


def _cfg_detect_left_recursion(
    nonterminals: list[str],
    flat_prods: list[tuple[str, tuple[str, ...]]],
    nullable: set[str],
) -> dict[str, Any]:
    nt_set = set(nonterminals)
    adj: dict[str, list[str]] = {nt: [] for nt in nonterminals}
    adj_sets: dict[str, set[str]] = {nt: set() for nt in nonterminals}
    for lhs, rhs in flat_prods:
        for sym in rhs:
            if sym in nt_set:
                if sym not in adj_sets[lhs]:
                    adj_sets[lhs].add(sym)
                    adj[lhs].append(sym)
                if sym not in nullable:
                    break
            else:
                break

    direct = sorted(nt for nt in nonterminals if nt in adj_sets[nt])

    # Iterative Tarjan SCC on left-corner dependency graph
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for root in nonterminals:
        if root in indices:
            continue
        call_stack: list[tuple[str, int]] = [(root, 0)]
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj[v]
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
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
                    sccs.append(sorted(comp))

    indirect_set: set[str] = set()
    cycles: list[list[str]] = [[nt, nt] for nt in direct]
    for comp in sccs:
        if len(comp) >= 2:
            indirect_set.update(comp)
            comp_set = set(comp)
            # Extract a concrete shortest cycle starting from comp[0] inside this SCC
            start_v = comp[0]
            q: deque[tuple[str, list[str]]] = deque()
            for nbr in adj[start_v]:
                if nbr in comp_set:
                    q.append((nbr, [start_v, nbr]))
            visited_c: set[str] = set()
            while q:
                cur, path = q.popleft()
                if cur == start_v:
                    cycles.append(path)
                    break
                if cur in visited_c:
                    continue
                visited_c.add(cur)
                for nbr in adj[cur]:
                    if nbr in comp_set:
                        q.append((nbr, path + [nbr]))

    indirect = sorted(indirect_set)
    return {
        "has_left_recursion": bool(direct or indirect),
        "direct_left_recursive": direct,
        "indirect_left_recursive": indirect,
        "left_recursion_cycles": cycles,
    }


def _cfg_reachability_and_productivity(
    start: str,
    nonterminals: list[str],
    flat_prods: list[tuple[str, tuple[str, ...]]],
) -> tuple[list[str], list[str]]:
    nt_set = set(nonterminals)
    # Reachable from start
    reachable: set[str] = {start}
    q: deque[str] = deque([start])
    while q:
        cur = q.popleft()
        for lhs, rhs in flat_prods:
            if lhs != cur:
                continue
            for sym in rhs:
                if sym in nt_set and sym not in reachable:
                    reachable.add(sym)
                    q.append(sym)
    unreachable = sorted(nt for nt in nonterminals if nt not in reachable)

    # Productive (generating a terminal string)
    productive: set[str] = set()
    changed = True
    while changed:
        changed = False
        for lhs, rhs in flat_prods:
            if lhs not in productive and all((sym not in nt_set) or (sym in productive) for sym in rhs):
                productive.add(lhs)
                changed = True
    unproductive = sorted(nt for nt in nonterminals if nt not in productive)
    return unreachable, unproductive


def _cfg_build_ll1_table(
    nonterminals: list[str],
    flat_prods: list[tuple[str, tuple[str, ...]]],
    first_map: dict[str, set[str]],
    follow_map: dict[str, set[str]],
    nullable: set[str],
) -> tuple[dict[str, dict[str, list[str]]], list[dict[str, Any]], dict[str, list[str]]]:
    nt_set = set(nonterminals)
    # cell[(nt, lookahead)] -> list of (prod_str, origin_set)
    cell_origins: dict[tuple[str, str], list[tuple[str, set[str]]]] = {}
    predict_sets: dict[str, list[str]] = {}

    for lhs, rhs in flat_prods:
        p_str = _cfg_format_prod(lhs, rhs)
        f_rhs, is_null = _cfg_first_of_seq(rhs, first_map, nullable, nt_set)
        pred_syms: set[str] = set(f_rhs)
        if is_null:
            pred_syms.update(follow_map[lhs])
        predict_sets[p_str] = sorted(pred_syms)

        for tok in sorted(pred_syms):
            origins: set[str] = set()
            if tok in f_rhs:
                origins.add("FIRST")
            if is_null and tok in follow_map[lhs]:
                origins.add("FOLLOW")
            cell_origins.setdefault((lhs, tok), []).append((p_str, origins))

    ll1_table: dict[str, dict[str, list[str]]] = {nt: {} for nt in nonterminals}
    conflicts: list[dict[str, Any]] = []

    for (nt, tok), entries in sorted(cell_origins.items()):
        prods = [p for p, _ in entries]
        ll1_table[nt][tok] = prods
        if len(entries) > 1:
            has_first_count = sum(1 for _, orig in entries if "FIRST" in orig)
            has_follow_count = sum(1 for _, orig in entries if "FOLLOW" in orig)
            if has_first_count >= 2 and has_follow_count == 0:
                ctype = "FIRST/FIRST"
            elif has_first_count >= 1 and has_follow_count >= 1:
                ctype = "FIRST/FOLLOW"
            else:
                ctype = "FOLLOW/FOLLOW"
            conflicts.append(
                {
                    "nonterminal": nt,
                    "lookahead": tok,
                    "conflict_type": ctype,
                    "productions": prods,
                }
            )

    return ll1_table, conflicts, predict_sets


def _cfg_ll1_predictive_parse(
    tokens: list[str],
    start: str,
    nonterminals: set[str],
    ll1_table: dict[str, dict[str, list[str]]],
    prods_by_str: dict[str, tuple[str, tuple[str, ...]]],
) -> bool:
    stack: list[str] = [_EOF_SYM, start]
    inp = list(tokens) + [_EOF_SYM]
    pos = 0
    steps = 0
    max_steps = max(256, 32 * (len(tokens) + 1))
    while stack:
        steps += 1
        if steps > max_steps:
            return False
        top = stack.pop()
        cur = inp[pos]
        if top == _EOF_SYM:
            return cur == _EOF_SYM
        if top not in nonterminals:
            if top == cur:
                pos += 1
                continue
            return False
        entries = ll1_table.get(top, {}).get(cur)
        if not entries or len(entries) != 1:
            return False
        _, rhs = prods_by_str[entries[0]]
        for sym in reversed(rhs):
            stack.append(sym)
    return pos == len(inp)


def _cfg_build_slr1(
    start: str,
    nonterminals: list[str],
    terminals: list[str],
    flat_prods: list[tuple[str, tuple[str, ...]]],
    follow_map: dict[str, set[str]],
) -> dict[str, Any]:
    nt_set = set(nonterminals)
    all_syms = set(nonterminals) | set(terminals) | {_EOF_SYM}
    aug_start = f"{start}'"
    while aug_start in all_syms:
        aug_start += "'"

    prods: list[tuple[str, tuple[str, ...]]] = [(aug_start, (start,))] + list(flat_prods)
    prods_by_lhs: dict[str, list[int]] = {}
    for idx, (lhs, _) in enumerate(prods):
        prods_by_lhs.setdefault(lhs, []).append(idx)

    def closure(items: frozenset[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        res = set(items)
        work = deque(items)
        while work:
            p_idx, dot = work.popleft()
            _, rhs = prods[p_idx]
            if dot < len(rhs):
                sym = rhs[dot]
                if sym in nt_set:
                    for nxt_idx in prods_by_lhs.get(sym, ()):
                        it = (nxt_idx, 0)
                        if it not in res:
                            res.add(it)
                            work.append(it)
        return frozenset(res)

    def goto(state_items: frozenset[tuple[int, int]], sym: str) -> frozenset[tuple[int, int]]:
        moved = {
            (p_idx, dot + 1)
            for p_idx, dot in state_items
            if dot < len(prods[p_idx][1]) and prods[p_idx][1][dot] == sym
        }
        return closure(frozenset(moved)) if moved else frozenset()

    init_state = closure(frozenset({(0, 0)}))
    states: list[frozenset[tuple[int, int]]] = [init_state]
    state_ids: dict[frozenset[tuple[int, int]], int] = {init_state: 0}
    transitions: dict[tuple[int, str], int] = {}
    q: deque[int] = deque([0])
    state_cap_exceeded = False

    while q:
        sid = q.popleft()
        items = states[sid]
        next_syms = sorted({prods[p_idx][1][dot] for p_idx, dot in items if dot < len(prods[p_idx][1])})
        for sym in next_syms:
            nxt = goto(items, sym)
            if not nxt:
                continue
            if nxt not in state_ids:
                if len(states) >= MAX_CFG_LR0_STATES:
                    state_cap_exceeded = True
                    break
                nid = len(states)
                state_ids[nxt] = nid
                states.append(nxt)
                q.append(nid)
            transitions[(sid, sym)] = state_ids[nxt]
        if state_cap_exceeded:
            break

    if state_cap_exceeded:
        return {
            "is_slr1": None,
            "slr1_state_cap_exceeded": True,
            "lr0_state_count": len(states),
            "slr1_conflicts": [],
            "slr1_conflict_summary": {"shift_reduce": 0, "reduce_reduce": 0},
        }

    action_table: dict[str, dict[str, list[str]]] = {}
    goto_table: dict[str, dict[str, int]] = {}
    conflicts: list[dict[str, Any]] = []
    sr_count = 0
    rr_count = 0

    for sid, items in enumerate(states):
        act_cells: dict[str, list[str]] = {}
        seen_act: dict[str, set[str]] = {}
        goto_cells: dict[str, int] = {}

        def _add_act(term: str, label: str) -> None:
            s = seen_act.setdefault(term, set())
            if label not in s:
                s.add(label)
                act_cells.setdefault(term, []).append(label)

        for p_idx, dot in sorted(items):
            lhs, rhs = prods[p_idx]
            if dot < len(rhs):
                sym = rhs[dot]
                target = transitions.get((sid, sym))
                if target is not None:
                    if sym in nt_set:
                        goto_cells[sym] = target
                    else:
                        _add_act(sym, f"shift {target}")
            else:
                if p_idx == 0:
                    _add_act(_EOF_SYM, "accept")
                else:
                    r_label = f"reduce ({_cfg_format_prod(lhs, rhs)})"
                    for la in sorted(follow_map[lhs]):
                        _add_act(la, r_label)

        for term, acts in sorted(act_cells.items()):
            if len(acts) > 1:
                has_shift = any(a.startswith("shift ") for a in acts)
                red_cnt = sum(1 for a in acts if a.startswith("reduce "))
                if has_shift and red_cnt >= 1:
                    ctype = "shift/reduce"
                    sr_count += 1
                else:
                    ctype = "reduce/reduce"
                    rr_count += 1
                conflicts.append(
                    {
                        "state": sid,
                        "lookahead": term,
                        "conflict_type": ctype,
                        "actions": acts,
                    }
                )
        action_table[str(sid)] = act_cells
        if goto_cells:
            goto_table[str(sid)] = goto_cells

    return {
        "is_slr1": len(conflicts) == 0,
        "slr1_state_cap_exceeded": False,
        "lr0_state_count": len(states),
        "slr1_conflicts": conflicts,
        "slr1_conflict_summary": {"shift_reduce": sr_count, "reduce_reduce": rr_count},
        "slr1_action_table": action_table,
        "slr1_goto_table": goto_table,
    }


def _cfg_to_cnf_lange_leiss(
    nonterminals: list[str],
    terminals: list[str],
    flat_prods: list[tuple[str, tuple[str, ...]]],
) -> tuple[dict[str, set[str]], dict[tuple[str, str], set[str]], int]:
    """Polynomial-size Lange-Leiss CNF conversion preserving L(G) \\ {epsilon}."""
    all_used = set(nonterminals) | set(terminals)
    nt_set = set(nonterminals)
    fresh_idx = 0

    def fresh_nt(prefix: str) -> str:
        nonlocal fresh_idx
        while True:
            fresh_idx += 1
            cand = f"__{prefix}_{fresh_idx}__"
            if cand not in all_used:
                all_used.add(cand)
                nt_set.add(cand)
                return cand

    # 1. TERM: replace terminals in rules of length >= 2 with fresh terminal nonterminals
    term_nt: dict[str, str] = {}
    step1: list[tuple[str, tuple[str, ...]]] = []
    for lhs, rhs in flat_prods:
        if len(rhs) >= 2:
            new_rhs: list[str] = []
            for sym in rhs:
                if sym not in nt_set:
                    if sym not in term_nt:
                        tnt = fresh_nt("T")
                        term_nt[sym] = tnt
                    new_rhs.append(term_nt[sym])
                else:
                    new_rhs.append(sym)
            step1.append((lhs, tuple(new_rhs)))
        else:
            step1.append((lhs, rhs))
    for sym, tnt in term_nt.items():
        step1.append((tnt, (sym,)))

    # 2. BIN: binarize rules of length >= 3 right-to-left
    step2: list[tuple[str, tuple[str, ...]]] = []
    for lhs, rhs in step1:
        if len(rhs) <= 2:
            step2.append((lhs, rhs))
        else:
            cur_lhs = lhs
            for i in range(len(rhs) - 2):
                nxt_nt = fresh_nt("B")
                step2.append((cur_lhs, (rhs[i], nxt_nt)))
                cur_lhs = nxt_nt
            step2.append((cur_lhs, (rhs[-2], rhs[-1])))

    # 3. DEL: eliminate epsilon rules on binarized grammar (at most 3x growth!)
    null_cnf = _cfg_compute_nullable(list(nt_set), step2)
    step3_set: set[tuple[str, tuple[str, ...]]] = set()
    for lhs, rhs in step2:
        if len(rhs) == 0:
            continue
        step3_set.add((lhs, rhs))
        if len(rhs) == 2:
            b, c = rhs
            if b in null_cnf:
                step3_set.add((lhs, (c,)))
            if c in null_cnf:
                step3_set.add((lhs, (b,)))

    # 4. UNIT: eliminate unit rules A -> B via transitive closure
    unit_edges: dict[str, set[str]] = {nt: set() for nt in nt_set}
    non_unit_rules: dict[str, list[tuple[str, ...]]] = {nt: [] for nt in nt_set}
    for lhs, rhs in step3_set:
        if len(rhs) == 1 and rhs[0] in nt_set:
            if rhs[0] != lhs:
                unit_edges[lhs].add(rhs[0])
        else:
            non_unit_rules[lhs].append(rhs)

    term_to_lhs: dict[str, set[str]] = {}
    pair_to_lhs: dict[tuple[str, str], set[str]] = {}
    total_rules = 0

    for a in sorted(nt_set):
        reach: set[str] = {a}
        q: deque[str] = deque([a])
        while q:
            u = q.popleft()
            for v in unit_edges.get(u, ()):
                if v not in reach:
                    reach.add(v)
                    q.append(v)
        seen_for_a: set[tuple[str, ...]] = set()
        for b in reach:
            for rhs in non_unit_rules.get(b, ()):
                if rhs in seen_for_a:
                    continue
                seen_for_a.add(rhs)
                total_rules += 1
                if total_rules > MAX_CFG_CNF_RULES:
                    raise _CFGError(f"CNF grammar exceeded rule cap ({MAX_CFG_CNF_RULES})")
                if len(rhs) == 1:
                    term_to_lhs.setdefault(rhs[0], set()).add(a)
                elif len(rhs) == 2:
                    pair_to_lhs.setdefault((rhs[0], rhs[1]), set()).add(a)

    return term_to_lhs, pair_to_lhs, total_rules


def _cfg_cyk_membership(
    tokens: list[str],
    start: str,
    nullable_orig: set[str],
    terminals: set[str],
    term_to_lhs: dict[str, set[str]],
    pair_to_lhs: dict[tuple[str, str], set[str]],
) -> dict[str, Any]:
    if len(tokens) > MAX_CFG_CYK_TOKENS:
        raise _CFGError(f"CYK input length {len(tokens)} exceeds cap ({MAX_CFG_CYK_TOKENS})")
    n = len(tokens)
    if n == 0:
        acc = start in nullable_orig
        return {
            "tokens": [],
            "accepted": acc,
            "empty_input": True,
            "unknown_tokens": [],
            "cyk_populated_cells": 0,
            "witness_tree": [start, _EPSILON_SYM] if acc else None,
        }

    unknown = sorted({tok for tok in tokens if tok not in terminals})
    if unknown:
        return {
            "tokens": tokens,
            "accepted": False,
            "empty_input": False,
            "unknown_tokens": unknown,
            "cyk_populated_cells": 0,
            "witness_tree": None,
        }

    # table[length][i] -> dict[nt, backpointer]
    table: list[list[dict[str, Any]]] = [[{} for _ in range(n)] for _ in range(n + 1)]
    populated = 0
    for i, tok in enumerate(tokens):
        lhs_set = term_to_lhs.get(tok)
        if lhs_set:
            cell = table[1][i]
            for a in sorted(lhs_set):
                cell[a] = ("TERM", tok)
            populated += 1

    for length in range(2, n + 1):
        row = table[length]
        for i in range(0, n - length + 1):
            cell = row[i]
            for split in range(1, length):
                left_cell = table[split][i]
                if not left_cell:
                    continue
                right_cell = table[length - split][i + split]
                if not right_cell:
                    continue
                for b in left_cell:
                    for c in right_cell:
                        parents = pair_to_lhs.get((b, c))
                        if parents:
                            for a in parents:
                                if a not in cell:
                                    cell[a] = ("BIN", split, b, c)
            if cell:
                populated += 1

    accepted = start in table[n][0]

    def _reconstruct(length: int, i: int, sym: str, depth: int = 0) -> Any:
        if depth > 24:
            return [sym, "..."]
        bp = table[length][i][sym]
        if bp[0] == "TERM":
            return [sym, bp[1]]
        _, split, b, c = bp
        return [sym, _reconstruct(split, i, b, depth + 1), _reconstruct(length - split, i + split, c, depth + 1)]

    witness = _reconstruct(n, 0, start) if accepted else None
    return {
        "tokens": tokens,
        "accepted": accepted,
        "empty_input": False,
        "unknown_tokens": [],
        "cyk_populated_cells": populated,
        "witness_tree": witness,
    }


def _cfg_parse_input_tokens(raw: Any, name: str) -> list[str]:
    if isinstance(raw, str):
        s = raw.strip()
        if s in _EPSILON_ALIASES:
            return []
        return s.split()
    if isinstance(raw, list):
        out: list[str] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, str):
                raise _CFGError(f"{name}[{idx}] must be a string")
            st = item.strip()
            if st in _EPSILON_ALIASES:
                continue
            out.append(st)
        return out
    raise _CFGError(f"Parameter '{name}' must be a list of token strings or a space-separated string")


def solve_cfg_ll1_slr_analyzer(params: dict[str, Any]) -> dict[str, Any]:
    raw_prods = params.get("productions")
    if raw_prods is None:
        return _fail("Missing required parameter 'productions'")
    include_slr1 = _as_bool(params.get("include_slr1"), "include_slr1", default=True)
    include_tables = _as_bool(params.get("include_tables"), "include_tables", default=True)

    try:
        start, nonterminals, terminals, _, flat_prods = _cfg_parse_grammar(raw_prods, params.get("start_symbol"))
    except _CFGError as exc:
        return _fail(f"CFGError: {exc}")

    nullable = _cfg_compute_nullable(nonterminals, flat_prods)
    first_map, follow_map = _cfg_compute_first_follow(start, nonterminals, flat_prods, nullable)
    lr_info = _cfg_detect_left_recursion(nonterminals, flat_prods, nullable)
    unreachable, unproductive = _cfg_reachability_and_productivity(start, nonterminals, flat_prods)
    ll1_table, ll1_conflicts, predict_sets = _cfg_build_ll1_table(
        nonterminals, flat_prods, first_map, follow_map, nullable
    )
    is_ll1 = (len(ll1_conflicts) == 0) and (not lr_info["has_left_recursion"])

    first_display: dict[str, list[str]] = {}
    for nt in nonterminals:
        syms = sorted(first_map[nt])
        if nt in nullable:
            syms.append(_EPSILON_SYM)
        first_display[nt] = syms

    follow_display = {nt: sorted(follow_map[nt]) for nt in nonterminals}

    res: dict[str, Any] = {
        "ok": True,
        "mode": "cfg_ll1_slr_analyzer",
        "start_symbol": start,
        "nonterminals": nonterminals,
        "terminals": terminals,
        "production_count": len(flat_prods),
        "nullable": sorted(nullable),
        "first": first_display,
        "follow": follow_display,
        "predict_sets": predict_sets,
        "unreachable_nonterminals": unreachable,
        "unproductive_nonterminals": unproductive,
        "has_left_recursion": lr_info["has_left_recursion"],
        "direct_left_recursive": lr_info["direct_left_recursive"],
        "indirect_left_recursive": lr_info["indirect_left_recursive"],
        "left_recursion_cycles": lr_info["left_recursion_cycles"],
        "is_ll1": is_ll1,
        "ll1_conflicts": ll1_conflicts,
        "ll1_conflict_count": len(ll1_conflicts),
    }
    if include_tables:
        res["ll1_table"] = ll1_table

    if include_slr1:
        slr = _cfg_build_slr1(start, nonterminals, terminals, flat_prods, follow_map)
        res["is_slr1"] = slr["is_slr1"]
        res["slr1_state_cap_exceeded"] = slr["slr1_state_cap_exceeded"]
        res["lr0_state_count"] = slr["lr0_state_count"]
        res["slr1_conflicts"] = slr["slr1_conflicts"]
        res["slr1_conflict_summary"] = slr["slr1_conflict_summary"]
        if include_tables and not slr["slr1_state_cap_exceeded"]:
            res["slr1_action_table"] = slr["slr1_action_table"]
            res["slr1_goto_table"] = slr["slr1_goto_table"]

    # CYK membership testing if `tokens` or `test_inputs` supplied
    has_single = "tokens" in params and params["tokens"] is not None
    has_batch = "test_inputs" in params and params["test_inputs"] is not None
    if has_single or has_batch:
        try:
            term_to_lhs, pair_to_lhs, cnf_rule_count = _cfg_to_cnf_lange_leiss(nonterminals, terminals, flat_prods)
        except _CFGError as exc:
            return _fail(f"CNFConversionError: {exc}")

        nt_set = set(nonterminals)
        term_set = set(terminals)
        prods_by_str = {_cfg_format_prod(lhs, rhs): (lhs, rhs) for lhs, rhs in flat_prods}
        res["cnf_rule_count"] = cnf_rule_count

        if has_single:
            try:
                toks = _cfg_parse_input_tokens(params["tokens"], "tokens")
                cyk_one = _cfg_cyk_membership(toks, start, nullable, term_set, term_to_lhs, pair_to_lhs)
            except _CFGError as exc:
                return _fail(f"CYKError: {exc}")
            if is_ll1:
                ll1_acc = _cfg_ll1_predictive_parse(toks, start, nt_set, ll1_table, prods_by_str)
                cyk_one["ll1_parser_accepted"] = ll1_acc
                cyk_one["ll1_cyk_agreement"] = ll1_acc == cyk_one["accepted"]
            res["cyk_result"] = cyk_one
            res["accepted"] = cyk_one["accepted"]

        if has_batch:
            raw_batch = params["test_inputs"]
            if not isinstance(raw_batch, list) or len(raw_batch) > MAX_CFG_TEST_INPUTS:
                return _fail(f"Parameter 'test_inputs' must be a list of at most {MAX_CFG_TEST_INPUTS} items")
            batch_results: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_batch):
                try:
                    toks = _cfg_parse_input_tokens(item, f"test_inputs[{idx}]")
                    cyk_i = _cfg_cyk_membership(toks, start, nullable, term_set, term_to_lhs, pair_to_lhs)
                except _CFGError as exc:
                    return _fail(f"CYKError: {exc}")
                if is_ll1:
                    ll1_acc = _cfg_ll1_predictive_parse(toks, start, nt_set, ll1_table, prods_by_str)
                    cyk_i["ll1_parser_accepted"] = ll1_acc
                    cyk_i["ll1_cyk_agreement"] = ll1_acc == cyk_i["accepted"]
                batch_results.append(cyk_i)
            res["cyk_batch_results"] = batch_results

    return res


# ===========================================================================
# MODE 4: CEGIS BITVECTOR & ARITHMETIC PROGRAM SYNTHESIZER
# ===========================================================================
class _BVError(ValueError):
    """Bitvector specification or resource cap error."""


_BV_CORE_BINARY_OPS = frozenset({"add", "sub", "mul", "and", "or", "xor", "shl", "shr", "ashr", "lshr"})
_BV_CMP_BINARY_OPS = frozenset({"eq", "lt", "le", "gt", "ge"})
_BV_ALL_BINARY_OPS = _BV_CORE_BINARY_OPS | _BV_CMP_BINARY_OPS
_BV_COMMUTATIVE_OPS = frozenset({"add", "mul", "and", "or", "xor", "eq"})
_BV_SHIFT_OPS = frozenset({"shl", "shr", "ashr", "lshr"})
_BV_UNARY_OPS = frozenset({"neg", "not", "is_zero"})
_BV_VALID_OPS = _BV_ALL_BINARY_OPS | _BV_UNARY_OPS | frozenset({"const"})
_BV_DEFAULT_OPS = ("add", "sub", "mul", "and", "or", "xor", "shl", "shr", "neg", "const")


class _BVNorm:
    """Exact W-bit modular two's-complement / unsigned arithmetic context."""

    def __init__(self, bitwidth: int, signed: bool) -> None:
        self.w = bitwidth
        self.signed = signed
        self.mask = (1 << bitwidth) - 1
        self.sign_bit = 1 << (bitwidth - 1)
        self.mod = 1 << bitwidth
        self.min_val = -self.sign_bit if signed else 0
        self.max_val = (self.sign_bit - 1) if signed else self.mask

    def norm(self, v: int) -> int:
        u = v & self.mask
        if self.signed and (u & self.sign_bit):
            return u - self.mod
        return u

    def apply_unary(self, op: str, vec: tuple[int, ...]) -> tuple[int, ...]:
        m = self.mask
        sb = self.sign_bit
        mod = self.mod
        if op == "neg":
            if self.signed:
                return tuple(((((-x) & m) - mod) if (((-x) & m) & sb) else ((-x) & m)) for x in vec)
            return tuple((-x) & m for x in vec)
        if op == "not":
            if self.signed:
                return tuple((((~x & m) - mod) if ((~x & m) & sb) else (~x & m)) for x in vec)
            return tuple((~x) & m for x in vec)
        if op == "is_zero":
            return tuple(1 if x == 0 else 0 for x in vec)
        raise _BVError(f"Unknown unary op '{op}'")

    def apply_binary(self, op: str, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        m = self.mask
        sb = self.sign_bit
        mod = self.mod
        w = self.w
        signed = self.signed

        def _fin(u: int) -> int:
            u &= m
            return (u - mod) if (signed and (u & sb)) else u

        if op == "add":
            return tuple(_fin(x + y) for x, y in zip(a, b))
        if op == "sub":
            return tuple(_fin(x - y) for x, y in zip(a, b))
        if op == "mul":
            return tuple(_fin(x * y) for x, y in zip(a, b))
        if op == "and":
            return tuple(_fin((x & m) & (y & m)) for x, y in zip(a, b))
        if op == "or":
            return tuple(_fin((x & m) | (y & m)) for x, y in zip(a, b))
        if op == "xor":
            return tuple(_fin((x & m) ^ (y & m)) for x, y in zip(a, b))
        if op == "shl":
            return tuple(0 if (y & m) >= w else _fin((x & m) << (y & m)) for x, y in zip(a, b))
        if op == "ashr" or (op == "shr" and signed):
            out: list[int] = []
            for x, y in zip(a, b):
                s = y & m
                if s >= w:
                    out.append(-1 if x < 0 else 0)
                else:
                    # Signed value x arithmetic shift right by s
                    sx = x if signed else ((x - mod) if (x & sb) else x)
                    out.append(_fin(sx >> s))
            return tuple(out)
        if op == "lshr" or (op == "shr" and not signed):
            return tuple(0 if (y & m) >= w else _fin((x & m) >> (y & m)) for x, y in zip(a, b))
        if op == "eq":
            return tuple(1 if x == y else 0 for x, y in zip(a, b))
        if op == "lt":
            return tuple(1 if x < y else 0 for x, y in zip(a, b))
        if op == "le":
            return tuple(1 if x <= y else 0 for x, y in zip(a, b))
        if op == "gt":
            return tuple(1 if x > y else 0 for x, y in zip(a, b))
        if op == "ge":
            return tuple(1 if x >= y else 0 for x, y in zip(a, b))
        raise _BVError(f"Unknown binary op '{op}'")


# --- Synthesized Program AST ---
@dataclass(frozen=True)
class _BVExpr:
    op: str  # "var", "const", or op name
    val: Any = None  # var name or int const
    left: _BVExpr | None = None
    right: _BVExpr | None = None
    size: int = 1
    depth: int = 0


_BV_INFIX_SYMBOLS: dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "and": "&",
    "or": "|",
    "xor": "^",
    "shl": "<<",
    "shr": ">>",
    "ashr": ">>",
    "lshr": ">>>",
    "eq": "==",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}


def _bv_expr_prefix(e: _BVExpr) -> str:
    if e.op == "var":
        return str(e.val)
    if e.op == "const":
        return str(e.val)
    if e.right is None:
        assert e.left is not None
        return f"{e.op}({_bv_expr_prefix(e.left)})"
    assert e.left is not None and e.right is not None
    return f"{e.op}({_bv_expr_prefix(e.left)}, {_bv_expr_prefix(e.right)})"


def _bv_expr_infix(e: _BVExpr) -> str:
    if e.op == "var":
        return str(e.val)
    if e.op == "const":
        return str(e.val)
    if e.right is None:
        assert e.left is not None
        if e.op == "neg":
            return f"(-{_bv_expr_infix(e.left)})"
        if e.op == "not":
            return f"(~{_bv_expr_infix(e.left)})"
        return f"{e.op}({_bv_expr_infix(e.left)})"
    assert e.left is not None and e.right is not None
    sym = _BV_INFIX_SYMBOLS.get(e.op, e.op)
    return f"({_bv_expr_infix(e.left)} {sym} {_bv_expr_infix(e.right)})"


def _bv_expr_ast_dict(e: _BVExpr) -> dict[str, Any]:
    if e.op == "var":
        return {"op": "var", "name": e.val}
    if e.op == "const":
        return {"op": "const", "value": e.val}
    if e.right is None:
        assert e.left is not None
        return {"op": e.op, "arg": _bv_expr_ast_dict(e.left)}
    assert e.left is not None and e.right is not None
    return {"op": e.op, "left": _bv_expr_ast_dict(e.left), "right": _bv_expr_ast_dict(e.right)}


def _bv_eval_vectorized(e: _BVExpr, cols: dict[str, tuple[int, ...]], n: int, ctx: _BVNorm) -> tuple[int, ...]:
    if e.op == "var":
        return cols[str(e.val)]
    if e.op == "const":
        cv = ctx.norm(int(e.val))
        return (cv,) * n
    if e.right is None:
        assert e.left is not None
        lv = _bv_eval_vectorized(e.left, cols, n, ctx)
        return ctx.apply_unary(e.op, lv)
    assert e.left is not None and e.right is not None
    lv = _bv_eval_vectorized(e.left, cols, n, ctx)
    rv = _bv_eval_vectorized(e.right, cols, n, ctx)
    return ctx.apply_binary(e.op, lv, rv)


# --- Safe Reference Specification Expression Parser (ZERO eval/exec) ---
_REF_TWO_CHAR = ("==", "!=", "<=", ">=", "<<", ">>", "&&", "||")
_REF_ONE_CHAR = frozenset("(),+-*&|^~<>")


def _ref_tokenize(src: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] in _REF_TWO_CHAR:
            op = src[i : i + 2]
            out.append((op, op))
            i += 2
            continue
        if ch in _REF_ONE_CHAR:
            out.append((ch, ch))
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            out.append(("INT", src[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word in ("if", "then", "else", "and", "or", "not"):
                out.append((word, word))
            else:
                out.append(("IDENT", word))
            i = j
            continue
        raise _BVError(f"Unexpected character {ch!r} in reference_expr at offset {i}")
    out.append(("EOF", ""))
    return out


class _RefParser:
    def __init__(self, lexemes: list[tuple[str, str]], allowed_vars: set[str]) -> None:
        self._lex = lexemes
        self._pos = 0
        self._nodes = 0
        self._vars = allowed_vars

    def _bump(self) -> None:
        self._nodes += 1
        if self._nodes > MAX_REF_EXPR_NODES:
            raise _BVError(f"reference_expr exceeds max AST nodes ({MAX_REF_EXPR_NODES})")

    def _peek(self) -> tuple[str, str]:
        return self._lex[self._pos]

    def _next(self) -> tuple[str, str]:
        item = self._lex[self._pos]
        if item[0] != "EOF":
            self._pos += 1
        return item

    def _expect(self, kind: str) -> str:
        k, v = self._peek()
        if k != kind:
            raise _BVError(f"Expected {kind!r} in reference_expr, got {v or k!r}")
        self._pos += 1
        return v

    def parse(self) -> tuple[Any, ...]:
        node = self._parse_expr(0)
        if self._peek()[0] != "EOF":
            k, v = self._peek()
            raise _BVError(f"Unexpected trailing symbol {v or k!r} in reference_expr")
        return node

    def _check_depth(self, d: int) -> None:
        if d > MAX_REF_EXPR_DEPTH:
            raise _BVError(f"reference_expr exceeds max nesting depth ({MAX_REF_EXPR_DEPTH})")

    def _parse_expr(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        if self._peek()[0] == "if":
            self._next()
            c = self._parse_expr(d + 1)
            self._expect("then")
            t = self._parse_expr(d + 1)
            self._expect("else")
            f = self._parse_expr(d + 1)
            self._bump()
            return ("IF", c, t, f)
        return self._parse_lor(d + 1)

    def _parse_lor(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_land(d + 1)
        while self._peek()[0] in ("||", "or"):
            self._next()
            rhs = self._parse_land(d + 1)
            self._bump()
            node = ("LOR", node, rhs)
        return node

    def _parse_land(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_cmp(d + 1)
        while self._peek()[0] in ("&&", "and"):
            self._next()
            rhs = self._parse_cmp(d + 1)
            self._bump()
            node = ("LAND", node, rhs)
        return node

    def _parse_cmp(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_bitor(d + 1)
        while self._peek()[0] in ("==", "!=", "<", "<=", ">", ">="):
            op = self._next()[0]
            rhs = self._parse_bitor(d + 1)
            self._bump()
            node = ("CMP", op, node, rhs)
        return node

    def _parse_bitor(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_bitxor(d + 1)
        while self._peek()[0] == "|":
            self._next()
            rhs = self._parse_bitxor(d + 1)
            self._bump()
            node = ("BIN", "or", node, rhs)
        return node

    def _parse_bitxor(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_bitand(d + 1)
        while self._peek()[0] == "^":
            self._next()
            rhs = self._parse_bitand(d + 1)
            self._bump()
            node = ("BIN", "xor", node, rhs)
        return node

    def _parse_bitand(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_shift(d + 1)
        while self._peek()[0] == "&":
            self._next()
            rhs = self._parse_shift(d + 1)
            self._bump()
            node = ("BIN", "and", node, rhs)
        return node

    def _parse_shift(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_add(d + 1)
        while self._peek()[0] in ("<<", ">>"):
            op = self._next()[0]
            rhs = self._parse_add(d + 1)
            self._bump()
            node = ("BIN", "shl" if op == "<<" else "shr", node, rhs)
        return node

    def _parse_add(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_mul(d + 1)
        while self._peek()[0] in ("+", "-"):
            op = self._next()[0]
            rhs = self._parse_mul(d + 1)
            self._bump()
            node = ("BIN", "add" if op == "+" else "sub", node, rhs)
        return node

    def _parse_mul(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        node = self._parse_unary(d + 1)
        while self._peek()[0] == "*":
            self._next()
            rhs = self._parse_unary(d + 1)
            self._bump()
            node = ("BIN", "mul", node, rhs)
        return node

    def _parse_unary(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        k = self._peek()[0]
        if k == "-":
            self._next()
            self._bump()
            return ("UN", "neg", self._parse_unary(d + 1))
        if k == "~":
            self._next()
            self._bump()
            return ("UN", "not", self._parse_unary(d + 1))
        if k == "not":
            self._next()
            self._bump()
            return ("LNOT", self._parse_unary(d + 1))
        return self._parse_atom(d + 1)

    def _parse_atom(self, d: int) -> tuple[Any, ...]:
        self._check_depth(d)
        k, v = self._peek()
        if k == "INT":
            self._next()
            self._bump()
            return ("CONST", int(v))
        if k == "(":
            self._next()
            inner = self._parse_expr(d + 1)
            self._expect(")")
            return inner
        if k == "IDENT":
            self._next()
            if self._peek()[0] == "(":
                self._next()
                args: list[tuple[Any, ...]] = []
                if self._peek()[0] != ")":
                    args.append(self._parse_expr(d + 1))
                    while self._peek()[0] == ",":
                        self._next()
                        args.append(self._parse_expr(d + 1))
                self._expect(")")
                if v not in ("abs", "min", "max"):
                    raise _BVError(f"Unknown helper function '{v}' in reference_expr")
                self._bump()
                return ("CALL", v, tuple(args))
            if v not in self._vars:
                raise _BVError(f"Unknown variable '{v}' in reference_expr (allowed: {sorted(self._vars)})")
            self._bump()
            return ("VAR", v)
        raise _BVError(f"Expected atom in reference_expr, got {v or k!r}")


def _ref_eval(node: tuple[Any, ...], env: dict[str, int], ctx: _BVNorm) -> int:
    tag = node[0]
    if tag == "CONST":
        return ctx.norm(node[1])
    if tag == "VAR":
        return env[node[1]]
    if tag == "UN":
        val = _ref_eval(node[2], env, ctx)
        return ctx.apply_unary(node[1], (val,))[0]
    if tag == "LNOT":
        return 1 if _ref_eval(node[1], env, ctx) == 0 else 0
    if tag == "BIN":
        lv = _ref_eval(node[2], env, ctx)
        rv = _ref_eval(node[3], env, ctx)
        return ctx.apply_binary(node[1], (lv,), (rv,))[0]
    if tag == "CMP":
        op = node[1]
        lv = _ref_eval(node[2], env, ctx)
        rv = _ref_eval(node[3], env, ctx)
        if op == "==":
            return 1 if lv == rv else 0
        if op == "!=":
            return 1 if lv != rv else 0
        if op == "<":
            return 1 if lv < rv else 0
        if op == "<=":
            return 1 if lv <= rv else 0
        if op == ">":
            return 1 if lv > rv else 0
        if op == ">=":
            return 1 if lv >= rv else 0
    if tag == "LAND":
        return 1 if (_ref_eval(node[1], env, ctx) != 0 and _ref_eval(node[2], env, ctx) != 0) else 0
    if tag == "LOR":
        return 1 if (_ref_eval(node[1], env, ctx) != 0 or _ref_eval(node[2], env, ctx) != 0) else 0
    if tag == "IF":
        cond = _ref_eval(node[1], env, ctx)
        return _ref_eval(node[2], env, ctx) if cond != 0 else _ref_eval(node[3], env, ctx)
    if tag == "CALL":
        fn_name = node[1]
        args = [_ref_eval(a, env, ctx) for a in node[2]]
        if fn_name == "abs" and len(args) == 1:
            return ctx.norm(abs(args[0]))
        if fn_name == "min" and len(args) == 2:
            return args[0] if args[0] < args[1] else args[1]
        if fn_name == "max" and len(args) == 2:
            return args[0] if args[0] > args[1] else args[1]
        raise _BVError(f"Invalid call arity for '{fn_name}'")
    raise _BVError(f"Invalid reference AST node: {tag!r}")


# --- Observational Equivalence Size-Ordered Bottom-Up + Exact Preimage MITM ---
def _bv_build_residual_targets(
    target: tuple[int, ...],
    base_items: list[tuple[tuple[int, ...], _BVExpr]],
    ops_set: set[str],
    ctx: _BVNorm,
) -> dict[tuple[int, ...], list[tuple[str, _BVExpr | None]]]:
    """Build exact 1-step invertible residual targets from base expressions (size <= 2)."""
    res: dict[tuple[int, ...], list[tuple[str, _BVExpr | None]]] = {target: [("direct", None)]}
    norm = ctx.norm
    m = ctx.mask

    def _add(sig: tuple[int, ...], tag: str, base_e: _BVExpr | None) -> None:
        lst = res.setdefault(sig, [])
        if len(lst) < 2:
            lst.append((tag, base_e))

    if "neg" in ops_set:
        _add(ctx.apply_unary("neg", target), "neg", None)
    if "not" in ops_set:
        _add(ctx.apply_unary("not", target), "not", None)

    for b_sig, b_expr in base_items:
        if "add" in ops_set:
            _add(tuple(norm(t - s) for t, s in zip(target, b_sig)), "add", b_expr)
        if "sub" in ops_set:
            _add(tuple(norm(s - t) for t, s in zip(target, b_sig)), "sub_r", b_expr)
            _add(tuple(norm(t + s) for t, s in zip(target, b_sig)), "sub_l", b_expr)
        if "xor" in ops_set:
            _add(tuple(norm((t & m) ^ (s & m)) for t, s in zip(target, b_sig)), "xor", b_expr)
    return res


def _bv_wrap_residual(tag: str, base_e: _BVExpr | None, e: _BVExpr) -> _BVExpr:
    if tag == "direct":
        return e
    if tag == "neg":
        return _BVExpr("neg", left=e, size=e.size + 1, depth=e.depth + 1)
    if tag == "not":
        return _BVExpr("not", left=e, size=e.size + 1, depth=e.depth + 1)
    assert base_e is not None
    if tag == "add":
        return _BVExpr("add", left=base_e, right=e, size=base_e.size + e.size + 1, depth=max(base_e.depth, e.depth) + 1)
    if tag == "sub_r":
        return _BVExpr("sub", left=base_e, right=e, size=base_e.size + e.size + 1, depth=max(base_e.depth, e.depth) + 1)
    if tag == "sub_l":
        return _BVExpr("sub", left=e, right=base_e, size=e.size + base_e.size + 1, depth=max(e.depth, base_e.depth) + 1)
    if tag == "xor":
        return _BVExpr("xor", left=base_e, right=e, size=base_e.size + e.size + 1, depth=max(base_e.depth, e.depth) + 1)
    raise _BVError(f"Unknown residual tag '{tag}'")


def _bv_try_mitm(
    sig: tuple[int, ...],
    expr: _BVExpr,
    target: tuple[int, ...],
    bank: dict[tuple[int, ...], _BVExpr],
    small_bank_items: list[tuple[tuple[int, ...], _BVExpr]],
    residual_targets: dict[tuple[int, ...], list[tuple[str, _BVExpr | None]]],
    ops_set: set[str],
    ctx: _BVNorm,
    target_is_bool: bool,
) -> _BVExpr | None:
    """Exact invertible meet-in-the-middle, bitwise AND/OR preimage matching & constant inference."""
    best: _BVExpr | None = None

    def _consider(cand: _BVExpr) -> None:
        nonlocal best
        if best is None or (cand.size, cand.depth) < (best.size, best.depth):
            best = cand

    norm = ctx.norm
    m = ctx.mask
    k = len(target)

    # 0. Direct hit on any precomputed residual target
    direct_res = residual_targets.get(sig)
    if direct_res:
        for tag, base_e in direct_res:
            _consider(_bv_wrap_residual(tag, base_e, expr))

    # 1. Unary ops directly to target
    if "neg" in ops_set and ctx.apply_unary("neg", sig) == target:
        _consider(_BVExpr("neg", left=expr, size=expr.size + 1, depth=expr.depth + 1))
    if "not" in ops_set and ctx.apply_unary("not", sig) == target:
        _consider(_BVExpr("not", left=expr, size=expr.size + 1, depth=expr.depth + 1))
    if "is_zero" in ops_set and ctx.apply_unary("is_zero", sig) == target:
        _consider(_BVExpr("is_zero", left=expr, size=expr.size + 1, depth=expr.depth + 1))

    # 2. Symbolic constant inference: add(expr, c), sub(c, expr), xor(expr, c), mul(c, expr)
    if "const" in ops_set and k > 0:
        if "add" in ops_set:
            c0 = norm(target[0] - sig[0])
            if all(norm(sig[i] + c0) == target[i] for i in range(1, k)):
                c_node = _BVExpr("const", val=c0, size=1, depth=0)
                _consider(_BVExpr("add", left=expr, right=c_node, size=expr.size + 2, depth=expr.depth + 1))
        if "xor" in ops_set:
            c0 = norm((target[0] & m) ^ (sig[0] & m))
            if all(norm((sig[i] & m) ^ (c0 & m)) == target[i] for i in range(1, k)):
                c_node = _BVExpr("const", val=c0, size=1, depth=0)
                _consider(_BVExpr("xor", left=expr, right=c_node, size=expr.size + 2, depth=expr.depth + 1))
        if "sub" in ops_set:
            c0 = norm(target[0] + sig[0])
            if all(norm(c0 - sig[i]) == target[i] for i in range(1, k)):
                c_node = _BVExpr("const", val=c0, size=1, depth=0)
                _consider(_BVExpr("sub", left=c_node, right=expr, size=expr.size + 2, depth=expr.depth + 1))
        if "mul" in ops_set:
            odd_idx = next((i for i in range(k) if (sig[i] & 1) == 1), -1)
            if odd_idx >= 0:
                inv = pow(sig[odd_idx] & m, -1, ctx.mod)
                c0 = norm((target[odd_idx] & m) * inv)
                if all(norm(c0 * sig[i]) == target[i] for i in range(k)):
                    c_node = _BVExpr("const", val=c0, size=1, depth=0)
                    _consider(_BVExpr("mul", left=c_node, right=expr, size=expr.size + 2, depth=expr.depth + 1))

    # 3. Invertible binary ops against full OE bank: add, sub, xor
    if "add" in ops_set:
        need = tuple(norm(t - s) for t, s in zip(target, sig))
        partner = bank.get(need)
        if partner is not None:
            _consider(
                _BVExpr(
                    "add",
                    left=partner,
                    right=expr,
                    size=partner.size + expr.size + 1,
                    depth=max(partner.depth, expr.depth) + 1,
                )
            )
    if "sub" in ops_set:
        need_r = tuple(norm(s - t) for t, s in zip(target, sig))
        partner_r = bank.get(need_r)
        if partner_r is not None:
            _consider(
                _BVExpr(
                    "sub",
                    left=expr,
                    right=partner_r,
                    size=expr.size + partner_r.size + 1,
                    depth=max(expr.depth, partner_r.depth) + 1,
                )
            )
        need_l = tuple(norm(t + s) for t, s in zip(target, sig))
        partner_l = bank.get(need_l)
        if partner_l is not None:
            _consider(
                _BVExpr(
                    "sub",
                    left=partner_l,
                    right=expr,
                    size=partner_l.size + expr.size + 1,
                    depth=max(partner_l.depth, expr.depth) + 1,
                )
            )
    if "xor" in ops_set:
        need_x = tuple(norm((t & m) ^ (s & m)) for t, s in zip(target, sig))
        partner_x = bank.get(need_x)
        if partner_x is not None:
            _consider(
                _BVExpr(
                    "xor",
                    left=partner_x,
                    right=expr,
                    size=partner_x.size + expr.size + 1,
                    depth=max(partner_x.depth, expr.depth) + 1,
                )
            )

    # 4. Exact Bitwise Preimage Filter for AND / OR hitting residual targets:
    #    exists d: (d & sig) == r  ==>  (r & ~sig) == 0
    #    exists d: (d | sig) == r  ==>  (sig & ~r) == 0
    if ("and" in ops_set or "or" in ops_set) and small_bank_items:
        sig_u = tuple(s & m for s in sig)
        for r_sig, r_wrappers in residual_targets.items():
            r_u = tuple(r & m for r in r_sig)
            if "and" in ops_set and all((ru & (~su)) & m == 0 for ru, su in zip(r_u, sig_u)):
                for d_sig, d_expr in small_bank_items:
                    if all(((d_sig[i] & m) & sig_u[i]) == r_u[i] for i in range(k)):
                        and_e = _BVExpr(
                            "and",
                            left=d_expr,
                            right=expr,
                            size=d_expr.size + expr.size + 1,
                            depth=max(d_expr.depth, expr.depth) + 1,
                        )
                        for tag, base_e in r_wrappers:
                            _consider(_bv_wrap_residual(tag, base_e, and_e))
                        break
            if "or" in ops_set and all((su & (~ru)) & m == 0 for ru, su in zip(r_u, sig_u)):
                for d_sig, d_expr in small_bank_items:
                    if all(((d_sig[i] & m) | sig_u[i]) == r_u[i] for i in range(k)):
                        or_e = _BVExpr(
                            "or",
                            left=d_expr,
                            right=expr,
                            size=d_expr.size + expr.size + 1,
                            depth=max(d_expr.depth, expr.depth) + 1,
                        )
                        for tag, base_e in r_wrappers:
                            _consider(_bv_wrap_residual(tag, base_e, or_e))
                        break

    # 5. General sign-bit boolean extraction MITM for {0, 1} predicates
    if target_is_bool and ctx.signed and ("shr" in ops_set or "ashr" in ops_set) and "const" in ops_set:
        shift_op = "shr" if "shr" in ops_set else "ashr"
        w_minus_1 = ctx.w - 1
        sv = tuple(-1 if s < 0 else 0 for s in sig)
        if "neg" in ops_set and all((-x) == t for x, t in zip(sv, target)):
            c_sh = _BVExpr("const", val=w_minus_1, size=1, depth=0)
            sh_e = _BVExpr(shift_op, left=expr, right=c_sh, size=expr.size + 2, depth=expr.depth + 1)
            _consider(_BVExpr("neg", left=sh_e, size=sh_e.size + 1, depth=sh_e.depth + 1))
        if "add" in ops_set and all((x + 1) == t for x, t in zip(sv, target)):
            c_sh = _BVExpr("const", val=w_minus_1, size=1, depth=0)
            c_one = _BVExpr("const", val=1, size=1, depth=0)
            sh_e = _BVExpr(shift_op, left=expr, right=c_sh, size=expr.size + 2, depth=expr.depth + 1)
            _consider(_BVExpr("add", left=sh_e, right=c_one, size=sh_e.size + 2, depth=sh_e.depth + 1))
        # Sign-bit conjunction preimage: sign(d & expr) == target  ==>  (target == 1 => sv == -1)
        if "and" in ops_set and "neg" in ops_set and all(sv[i] == -1 for i in range(k) if target[i] == 1):
            for d_sig, d_expr in small_bank_items:
                if d_expr.size > 3:
                    continue
                if all((1 if (d_sig[i] < 0 and sig[i] < 0) else 0) == target[i] for i in range(k)):
                    comb = _BVExpr(
                        "and",
                        left=d_expr,
                        right=expr,
                        size=d_expr.size + expr.size + 1,
                        depth=max(d_expr.depth, expr.depth) + 1,
                    )
                    c_sh = _BVExpr("const", val=w_minus_1, size=1, depth=0)
                    sh_e = _BVExpr(shift_op, left=comb, right=c_sh, size=comb.size + 2, depth=comb.depth + 1)
                    _consider(_BVExpr("neg", left=sh_e, size=sh_e.size + 1, depth=sh_e.depth + 1))
                    break
        # Sign-bit disjunction preimage: sign(d | expr) == target  ==>  (target == 0 => sv == 0)
        if "or" in ops_set and "neg" in ops_set and all(sv[i] == 0 for i in range(k) if target[i] == 0):
            for d_sig, d_expr in small_bank_items:
                if d_expr.size > 3:
                    continue
                if all((1 if (d_sig[i] < 0 or sig[i] < 0) else 0) == target[i] for i in range(k)):
                    comb = _BVExpr(
                        "or",
                        left=d_expr,
                        right=expr,
                        size=d_expr.size + expr.size + 1,
                        depth=max(d_expr.depth, expr.depth) + 1,
                    )
                    c_sh = _BVExpr("const", val=w_minus_1, size=1, depth=0)
                    sh_e = _BVExpr(shift_op, left=comb, right=c_sh, size=comb.size + 2, depth=comb.depth + 1)
                    _consider(_BVExpr("neg", left=sh_e, size=sh_e.size + 1, depth=sh_e.depth + 1))
                    break

    return best


def _oe_synthesize_on_examples(
    active_cols: dict[str, tuple[int, ...]],
    target_sig: tuple[int, ...],
    variables: list[str],
    ops: list[str],
    constants: list[int],
    max_depth: int,
    max_candidates: int,
    ctx: _BVNorm,
) -> tuple[_BVExpr | None, int]:
    """AST-size-ordered bottom-up Observational Equivalence synthesis + exact preimage MITM."""
    ops_set = set(ops)
    unary_ops = [op for op in ops if op in _BV_UNARY_OPS]
    binary_ops = [op for op in ops if op in _BV_ALL_BINARY_OPS]
    k = len(target_sig)
    target_is_bool = all(t in (0, 1) for t in target_sig)

    # Maximum AST node budget proportional to max_depth (size = 2*max_depth + 1 handles deep chains cleanly)
    max_ast_size = max(1, 2 * max_depth + 1)
    by_size: dict[int, list[tuple[tuple[int, ...], _BVExpr]]] = {sz: [] for sz in range(1, max_ast_size + 1)}
    shift_rhs_by_size: dict[int, list[tuple[tuple[int, ...], _BVExpr]]] = {sz: [] for sz in range(1, max_ast_size + 1)}
    bank: dict[tuple[int, ...], _BVExpr] = {}
    small_bank_items: list[tuple[tuple[int, ...], _BVExpr]] = []
    explored = 0

    # Size 1: variables and constants
    for v in variables:
        sig = active_cols[v]
        expr = _BVExpr("var", val=v, size=1, depth=0)
        explored += 1
        if sig == target_sig:
            return expr, explored
        if sig not in bank:
            bank[sig] = expr
            by_size[1].append((sig, expr))
            small_bank_items.append((sig, expr))
            if all(0 <= x < ctx.w for x in sig):
                shift_rhs_by_size[1].append((sig, expr))

    if "const" in ops_set:
        for c in constants:
            cn = ctx.norm(c)
            sig = (cn,) * k
            expr = _BVExpr("const", val=cn, size=1, depth=0)
            explored += 1
            if sig == target_sig:
                return expr, explored
            if sig not in bank:
                bank[sig] = expr
                by_size[1].append((sig, expr))
                small_bank_items.append((sig, expr))
                if 0 <= cn < ctx.w:
                    shift_rhs_by_size[1].append((sig, expr))

    residual_targets = _bv_build_residual_targets(target_sig, by_size[1], ops_set, ctx)

    # Check MITM from Size 1
    best_mitm: _BVExpr | None = None
    for sig, expr in by_size[1]:
        hit = _bv_try_mitm(sig, expr, target_sig, bank, small_bank_items, residual_targets, ops_set, ctx, target_is_bool)
        if hit is not None and (best_mitm is None or (hit.size, hit.depth) < (best_mitm.size, best_mitm.depth)):
            best_mitm = hit
    if best_mitm is not None and best_mitm.size <= 3:
        return best_mitm, explored

    # Bottom-up enumeration strictly ordered by AST node count `sz = 2 .. max_ast_size`
    for sz in range(2, max_ast_size + 1):
        size_best_mitm: _BVExpr | None = None

        def _register(sig: tuple[int, ...], expr: _BVExpr) -> _BVExpr | None:
            nonlocal explored, size_best_mitm
            explored += 1
            if sig == target_sig:
                return expr
            if sig not in bank:
                bank[sig] = expr
                by_size[sz].append((sig, expr))
                if sz <= 4:
                    small_bank_items.append((sig, expr))
                if all(0 <= x < ctx.w for x in sig):
                    shift_rhs_by_size[sz].append((sig, expr))
                hit = _bv_try_mitm(
                    sig, expr, target_sig, bank, small_bank_items, residual_targets, ops_set, ctx, target_is_bool
                )
                if hit is not None:
                    if size_best_mitm is None or (hit.size, hit.depth) < (size_best_mitm.size, size_best_mitm.depth):
                        size_best_mitm = hit
            return None

        # 1. Unary ops on size (sz - 1)
        prev_u = by_size[sz - 1]
        for op in unary_ops:
            for sig_a, expr_a in prev_u:
                if explored >= max_candidates:
                    break
                if expr_a.depth + 1 > max_depth:
                    continue
                sig_out = ctx.apply_unary(op, sig_a)
                cand = _BVExpr(op, left=expr_a, size=sz, depth=expr_a.depth + 1)
                found = _register(sig_out, cand)
                if found is not None:
                    return found, explored

        # 2. Binary ops with left_sz + right_sz == sz - 1
        rem = sz - 1
        for op in binary_ops:
            if explored >= max_candidates:
                break
            is_comm = op in _BV_COMMUTATIVE_OPS
            is_shift = op in _BV_SHIFT_OPS
            max_left = rem // 2 if is_comm else rem - 1
            for l_sz in range(1, max_left + 1):
                r_sz = rem - l_sz
                l_items = by_size[l_sz]
                r_items = shift_rhs_by_size[r_sz] if is_shift else by_size[r_sz]
                if not l_items or not r_items:
                    continue
                if is_comm and l_sz == r_sz:
                    n_l = len(l_items)
                    for i in range(n_l):
                        if explored >= max_candidates:
                            break
                        sig_a, expr_a = l_items[i]
                        if expr_a.depth + 1 > max_depth:
                            continue
                        for j in range(i, n_l):
                            if explored >= max_candidates:
                                break
                            sig_b, expr_b = l_items[j]
                            d_new = max(expr_a.depth, expr_b.depth) + 1
                            if d_new > max_depth:
                                continue
                            sig_out = ctx.apply_binary(op, sig_a, sig_b)
                            cand = _BVExpr(op, left=expr_a, right=expr_b, size=sz, depth=d_new)
                            found = _register(sig_out, cand)
                            if found is not None:
                                return found, explored
                else:
                    for sig_a, expr_a in l_items:
                        if explored >= max_candidates:
                            break
                        if expr_a.depth + 1 > max_depth:
                            continue
                        for sig_b, expr_b in r_items:
                            if explored >= max_candidates:
                                break
                            d_new = max(expr_a.depth, expr_b.depth) + 1
                            if d_new > max_depth:
                                continue
                            sig_out = ctx.apply_binary(op, sig_a, sig_b)
                            cand = _BVExpr(op, left=expr_a, right=expr_b, size=sz, depth=d_new)
                            found = _register(sig_out, cand)
                            if found is not None:
                                return found, explored

        if size_best_mitm is not None:
            if best_mitm is None or (size_best_mitm.size, size_best_mitm.depth) < (best_mitm.size, best_mitm.depth):
                best_mitm = size_best_mitm
        # Return best MITM hit as soon as we've finished enumerating smaller/equal sizes
        if best_mitm is not None and sz >= 3:
            return best_mitm, explored
        if explored >= max_candidates:
            break

    return best_mitm, explored


def _cegis_synthesize_inplace_swap(
    ops: list[str],
    bitwidth: int,
    signed: bool,
    max_steps: int,
    max_rounds: int,
    domain_min: int | None,
    domain_max: int | None,
) -> dict[str, Any]:
    """Real CEGIS synthesizer for zero-temp in-place 2-register swap `(x, y) -> (y, x)`."""
    ctx = _BVNorm(bitwidth, signed)
    lo = ctx.min_val if domain_min is None else max(ctx.min_val, domain_min)
    hi = ctx.max_val if domain_max is None else min(ctx.max_val, domain_max)
    if lo > hi:
        return _fail("domain_min cannot exceed domain_max")

    span = hi - lo + 1
    if span * span > MAX_CEGIS_DOMAIN_POINTS:
        return _fail(
            f"2-variable swap domain size {span * span} exceeds exhaustive cap ({MAX_CEGIS_DOMAIN_POINTS}); "
            f"use bitwidth<=8 or smaller domain_min/domain_max"
        )

    swap_ops = [op for op in ops if op in ("xor", "add", "sub")]
    if not swap_ops:
        return _fail("In-place swap synthesis requires at least one of: xor, add, sub")

    # Build exhaustive domain columns
    xs_all: list[int] = []
    ys_all: list[int] = []
    for xv in range(lo, hi + 1):
        for yv in range(lo, hi + 1):
            xs_all.append(xv)
            ys_all.append(yv)
    xs_dom = tuple(xs_all)
    ys_dom = tuple(ys_all)
    n_dom = len(xs_dom)

    # Candidate atomic register instructions: (dst_idx, op, src1_idx, src2_idx)
    instrs: list[tuple[int, str, int, int]] = []
    for op in swap_ops:
        is_comm = op in ("xor", "add")
        for dst in (0, 1):
            for s1, s2 in ((0, 1), (1, 0)):
                if is_comm and s1 > s2:
                    continue
                instrs.append((dst, op, s1, s2))

    reg_names = ("x", "y")

    def _fmt_instr(ins: tuple[int, str, int, int]) -> str:
        dst, op, s1, s2 = ins
        return f"{reg_names[dst]} = {op}({reg_names[s1]}, {reg_names[s2]})"

    def _exec_seq(
        seq: tuple[tuple[int, str, int, int], ...], rx: tuple[int, ...], ry: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        regs = [rx, ry]
        for dst, op, s1, s2 in seq:
            regs[dst] = ctx.apply_binary(op, regs[s1], regs[s2])
        return regs[0], regs[1]

    # Seed counterexample: deliberately minimal 1 point so CEGIS genuinely discovers more if needed
    seed_x = ctx.norm(1) if lo <= 1 <= hi else lo
    seed_y = ctx.norm(2) if lo <= 2 <= hi else hi
    active_pairs: list[tuple[int, int]] = [(seed_x, seed_y)]
    cex_history: list[dict[str, Any]] = []
    total_explored = 0

    for rnd in range(1, max_rounds + 1):
        ax = tuple(p[0] for p in active_pairs)
        ay = tuple(p[1] for p in active_pairs)
        target_state = (ay, ax)

        # BFS with Observational Equivalence on (rx_vec, ry_vec)
        q: deque[tuple[tuple[tuple[int, str, int, int], ...], tuple[int, ...], tuple[int, ...]]] = deque()
        q.append(((), ax, ay))
        visited: set[tuple[tuple[int, ...], tuple[int, ...]]] = {(ax, ay)}
        found_seq: tuple[tuple[int, str, int, int], ...] | None = None

        while q:
            seq, rx, ry = q.popleft()
            if (rx, ry) == target_state:
                found_seq = seq
                break
            if len(seq) >= max_steps:
                continue
            for ins in instrs:
                total_explored += 1
                dst, op, s1, s2 = ins
                regs = [rx, ry]
                regs[dst] = ctx.apply_binary(op, regs[s1], regs[s2])
                nxt_state = (regs[0], regs[1])
                if nxt_state == target_state:
                    found_seq = seq + (ins,)
                    q.clear()
                    break
                if nxt_state not in visited:
                    visited.add(nxt_state)
                    q.append((seq + (ins,), regs[0], regs[1]))

        if found_seq is None:
            return {
                "ok": True,
                "mode": "cegis_bitvec_synthesizer",
                "target": "swap",
                "program_kind": "inplace_register_sequence",
                "synthesized": False,
                "verified_exhaustive": False,
                "reason": "no_program_within_bounds",
                "bitwidth": bitwidth,
                "signed": signed,
                "cegis_rounds": rnd,
                "candidates_explored": total_explored,
                "counterexample_history": cex_history,
            }

        # Exhaustive domain verifier
        out_x, out_y = _exec_seq(found_seq, xs_dom, ys_dom)
        cex_idx = -1
        for i in range(n_dom):
            if out_x[i] != ys_dom[i] or out_y[i] != xs_dom[i]:
                cex_idx = i
                break

        if cex_idx < 0:
            prog_lines = [_fmt_instr(ins) for ins in found_seq]
            prog_str = "; ".join(prog_lines)
            cert_payload = json.dumps(
                {
                    "target": "swap",
                    "bitwidth": bitwidth,
                    "signed": signed,
                    "domain_points_checked": n_dom,
                    "program": prog_lines,
                },
                sort_keys=True,
                allow_nan=False,
            )
            cert_hash = hashlib.sha256(cert_payload.encode("utf-8")).hexdigest()
            return {
                "ok": True,
                "mode": "cegis_bitvec_synthesizer",
                "target": "swap",
                "program_kind": "inplace_register_sequence",
                "synthesized": True,
                "verified_exhaustive": True,
                "bitwidth": bitwidth,
                "signed": signed,
                "domain_min": lo,
                "domain_max": hi,
                "domain_points_checked": n_dom,
                "program_instructions": prog_lines,
                "program_expr": prog_str,
                "program_ops_count": len(prog_lines),
                "cegis_rounds": rnd,
                "active_examples_final": len(active_pairs),
                "candidates_explored": total_explored,
                "counterexample_history": cex_history,
                "certificate_sha256": cert_hash,
            }

        cx, cy = xs_dom[cex_idx], ys_dom[cex_idx]
        cex_history.append(
            {
                "round": rnd,
                "candidate_expr": "; ".join(_fmt_instr(ins) for ins in found_seq),
                "counterexample": {"x": cx, "y": cy},
                "candidate_output": [out_x[cex_idx], out_y[cex_idx]],
                "spec_output": [cy, cx],
            }
        )
        active_pairs.append((cx, cy))

    return {
        "ok": True,
        "mode": "cegis_bitvec_synthesizer",
        "target": "swap",
        "program_kind": "inplace_register_sequence",
        "synthesized": False,
        "verified_exhaustive": False,
        "reason": "max_cegis_rounds_exceeded",
        "bitwidth": bitwidth,
        "signed": signed,
        "cegis_rounds": max_rounds,
        "candidates_explored": total_explored,
        "counterexample_history": cex_history,
    }


def solve_cegis_bitvec_synthesizer(params: dict[str, Any]) -> dict[str, Any]:
    target_raw = params.get("target")
    ref_expr_raw = params.get("reference_expr")
    examples_raw = params.get("examples")

    spec_count = sum(1 for x in (target_raw, ref_expr_raw, examples_raw) if x is not None)
    if spec_count == 0:
        return _fail("Specify one of: 'target', 'reference_expr', or 'examples'")
    if spec_count > 1:
        return _fail("Specify exactly one of: 'target', 'reference_expr', or 'examples'")

    # Parse ops
    raw_ops = params.get("ops")
    if raw_ops is None:
        ops = list(_BV_DEFAULT_OPS)
    else:
        if not isinstance(raw_ops, list) or not raw_ops:
            return _fail("Parameter 'ops' must be a non-empty list of operation names")
        ops = []
        for item in raw_ops:
            op_s = _as_str(item, "ops[]", max_len=32).strip().lower()
            if op_s not in _BV_VALID_OPS:
                return _fail(f"Unknown bitvector op '{op_s}'; valid ops: {sorted(_BV_VALID_OPS)}")
            if op_s not in ops:
                ops.append(op_s)

    max_depth = _as_int(params.get("max_depth"), "max_depth", default=DEFAULT_CEGIS_DEPTH, min_val=0, max_val=MAX_CEGIS_DEPTH)
    max_rounds = _as_int(
        params.get("max_rounds"), "max_rounds", default=DEFAULT_CEGIS_ROUNDS, min_val=1, max_val=MAX_CEGIS_ROUNDS
    )
    max_candidates = _as_int(
        params.get("max_candidates"),
        "max_candidates",
        default=DEFAULT_CEGIS_CANDIDATES,
        min_val=64,
        max_val=MAX_CEGIS_CANDIDATES,
    )

    domain_min_raw = params.get("domain_min")
    domain_max_raw = params.get("domain_max")
    domain_min = None if domain_min_raw is None else _as_int(domain_min_raw, "domain_min", min_val=-65536, max_val=65536)
    domain_max = None if domain_max_raw is None else _as_int(domain_max_raw, "domain_max", min_val=-65536, max_val=65536)

    # Handle built-in `swap` specially (in-place 2-register sequence CEGIS)
    if target_raw is not None:
        target_name = _as_str(target_raw, "target", max_len=64).strip().lower()
        if target_name == "swap":
            bw = _as_int(params.get("bitwidth"), "bitwidth", default=6, min_val=MIN_CEGIS_BITWIDTH, max_val=MAX_CEGIS_BITWIDTH)
            signed = _as_bool(params.get("signed"), "signed", default=True)
            swap_steps = _as_int(params.get("max_swap_steps"), "max_swap_steps", default=4, min_val=1, max_val=MAX_CEGIS_SWAP_STEPS)
            return _cegis_synthesize_inplace_swap(ops, bw, signed, swap_steps, max_rounds, domain_min, domain_max)
    else:
        target_name = ""

    # Determine variables, bitwidth, signedness, domain, and specification function
    raw_vars = params.get("variables")
    variables: list[str]
    spec_label: str

    if target_raw is not None:
        two_var_targets = {"min", "max", "average_floor"}
        if target_name == "affine":
            has_b_var = "c" in params or "b_y" in params or (isinstance(raw_vars, list) and len(raw_vars) == 2)
            default_vars = ["x", "y"] if has_b_var else ["x"]
        elif target_name in two_var_targets:
            default_vars = ["x", "y"]
        elif target_name in ("abs", "is_power_of_two", "clear_lowest_set_bit", "isolate_lowest_set_bit", "sign"):
            default_vars = ["x"]
        else:
            return _fail(
                f"Unknown built-in target '{target_name}'; expected one of: "
                "abs, min, max, is_power_of_two, clear_lowest_set_bit, isolate_lowest_set_bit, "
                "average_floor, sign, swap, affine"
            )
        variables = default_vars if raw_vars is None else [
            _as_str(v, "variables[]", max_len=32).strip() for v in raw_vars
        ]
        default_bw = 6 if len(variables) == 2 else 8
        default_signed = False if target_name in ("average_floor", "clear_lowest_set_bit") else True
        bw = _as_int(params.get("bitwidth"), "bitwidth", default=default_bw, min_val=MIN_CEGIS_BITWIDTH, max_val=MAX_CEGIS_BITWIDTH)
        signed = _as_bool(params.get("signed"), "signed", default=default_signed)
        ctx = _BVNorm(bw, signed)
        spec_label = f"target:{target_name}"

        # Safe default domain for targets whose branchless formulas avoid INT_MIN / sub overflow
        if domain_min is None and domain_max is None:
            if target_name in ("min", "max") and signed and ("lt" not in ops and "gt" not in ops):
                half = 1 << (bw - 2)
                lo, hi = -half, half - 1
            elif target_name in ("abs", "is_power_of_two") and signed:
                lo, hi = ctx.min_val + 1, ctx.max_val
            else:
                lo, hi = ctx.min_val, ctx.max_val
        else:
            lo = ctx.min_val if domain_min is None else max(ctx.min_val, domain_min)
            hi = ctx.max_val if domain_max is None else min(ctx.max_val, domain_max)

        a_coeff = _as_int(params.get("a"), "a", default=3, min_val=-65536, max_val=65536) if target_name == "affine" else 0
        b_coeff = _as_int(params.get("b"), "b", default=5, min_val=-65536, max_val=65536) if target_name == "affine" else 0
        c_coeff = _as_int(params.get("c"), "c", default=1, min_val=-65536, max_val=65536) if target_name == "affine" else 0

        def _builtin_spec(pt: tuple[int, ...]) -> int:
            if target_name == "abs":
                return ctx.norm(abs(pt[0]))
            if target_name == "min":
                return pt[0] if pt[0] < pt[1] else pt[1]
            if target_name == "max":
                return pt[0] if pt[0] > pt[1] else pt[1]
            if target_name == "is_power_of_two":
                x = pt[0]
                return 1 if (x > 0 and (x & (x - 1)) == 0) else 0
            if target_name == "clear_lowest_set_bit":
                return ctx.norm((pt[0] & ctx.mask) & ((pt[0] - 1) & ctx.mask))
            if target_name == "isolate_lowest_set_bit":
                return ctx.norm((pt[0] & ctx.mask) & ((-pt[0]) & ctx.mask))
            if target_name == "average_floor":
                return ctx.norm((pt[0] + pt[1]) // 2)
            if target_name == "sign":
                return -1 if pt[0] < 0 else 0
            if target_name == "affine":
                if len(pt) == 1:
                    return ctx.norm(a_coeff * pt[0] + b_coeff)
                return ctx.norm(a_coeff * pt[0] + b_coeff * pt[1] + c_coeff)
            raise _BVError(f"Unhandled target '{target_name}'")

        spec_fn: Callable[[tuple[int, ...]], int] | None = _builtin_spec
        io_points: list[tuple[int, ...]] | None = None
        io_outputs: list[int] | None = None

    elif ref_expr_raw is not None:
        ref_str = _as_str(ref_expr_raw, "reference_expr", max_len=MAX_REF_EXPR_LEN).strip()
        if not ref_str:
            return _fail("Parameter 'reference_expr' cannot be empty")
        if raw_vars is None:
            # Infer variables from identifiers (excluding abs/min/max/keywords)
            lex = _ref_tokenize(ref_str)
            found_vars: list[str] = []
            for idx_tok, (tk, tv) in enumerate(lex):
                if tk == "IDENT" and tv not in ("abs", "min", "max"):
                    if idx_tok + 1 < len(lex) and lex[idx_tok + 1][0] == "(":
                        continue
                    if tv not in found_vars:
                        found_vars.append(tv)
            variables = found_vars or ["x"]
        else:
            if not isinstance(raw_vars, list) or not (1 <= len(raw_vars) <= 2):
                return _fail("Parameter 'variables' must be a list of 1 or 2 variable names")
            variables = [_as_str(v, "variables[]", max_len=32).strip() for v in raw_vars]

        if not (1 <= len(variables) <= 2):
            return _fail(f"CEGIS supports 1 or 2 variables, got {len(variables)}")
        default_bw = 6 if len(variables) == 2 else 8
        bw = _as_int(params.get("bitwidth"), "bitwidth", default=default_bw, min_val=MIN_CEGIS_BITWIDTH, max_val=MAX_CEGIS_BITWIDTH)
        signed = _as_bool(params.get("signed"), "signed", default=True)
        ctx = _BVNorm(bw, signed)
        lo = ctx.min_val if domain_min is None else max(ctx.min_val, domain_min)
        hi = ctx.max_val if domain_max is None else min(ctx.max_val, domain_max)

        try:
            ref_ast = _RefParser(_ref_tokenize(ref_str), set(variables)).parse()
        except _BVError as exc:
            return _fail(f"ReferenceExprError: {exc}")
        spec_label = f"reference_expr:{ref_str}"

        def _ref_spec(pt: tuple[int, ...]) -> int:
            env_pt = {v: pt[i] for i, v in enumerate(variables)}
            return _ref_eval(ref_ast, env_pt, ctx)

        spec_fn = _ref_spec
        io_points = None
        io_outputs = None

    else:
        # Explicit I/O examples mode
        if not isinstance(examples_raw, list) or not examples_raw:
            return _fail("Parameter 'examples' must be a non-empty list of {'inputs': {...}, 'output': int}")
        if len(examples_raw) > MAX_CEGIS_IO_EXAMPLES:
            return _fail(f"Parameter 'examples' exceeds cap ({MAX_CEGIS_IO_EXAMPLES})")
        bw = _as_int(params.get("bitwidth"), "bitwidth", default=8, min_val=MIN_CEGIS_BITWIDTH, max_val=MAX_CEGIS_BITWIDTH)
        signed = _as_bool(params.get("signed"), "signed", default=True)
        ctx = _BVNorm(bw, signed)
        lo, hi = ctx.min_val, ctx.max_val

        first_in = examples_raw[0].get("inputs") if isinstance(examples_raw[0], dict) else None
        if not isinstance(first_in, dict) or not (1 <= len(first_in) <= 2):
            return _fail("Each example must be a dict with 'inputs' (1 or 2 vars) and integer 'output'")
        variables = sorted(first_in.keys()) if raw_vars is None else [
            _as_str(v, "variables[]", max_len=32).strip() for v in raw_vars
        ]
        io_points = []
        io_outputs = []
        seen_pts: dict[tuple[int, ...], int] = {}
        for idx_ex, ex in enumerate(examples_raw):
            if not isinstance(ex, dict) or not isinstance(ex.get("inputs"), dict):
                return _fail(f"examples[{idx_ex}] must have dict 'inputs' and integer 'output'")
            inp_map = ex["inputs"]
            pt_vals: list[int] = []
            for v in variables:
                if v not in inp_map:
                    return _fail(f"examples[{idx_ex}].inputs missing variable '{v}'")
                pt_vals.append(ctx.norm(_as_int(inp_map[v], f"examples[{idx_ex}].inputs.{v}")))
            out_v = ctx.norm(_as_int(ex.get("output"), f"examples[{idx_ex}].output"))
            pt_t = tuple(pt_vals)
            if pt_t in seen_pts and seen_pts[pt_t] != out_v:
                return _fail(f"Contradictory I/O examples for input {dict(zip(variables, pt_t))}")
            if pt_t not in seen_pts:
                seen_pts[pt_t] = out_v
                io_points.append(pt_t)
                io_outputs.append(out_v)
        spec_fn = None
        spec_label = f"io_examples:{len(io_points)}"

    if not (1 <= len(variables) <= 2):
        return _fail(f"CEGIS supports 1 or 2 variables, got {len(variables)}")
    for v in variables:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
            return _fail(f"Invalid variable name {v!r}")

    # Parse constants pool
    raw_consts = params.get("constants")
    if raw_consts is None:
        base_consts = [0, 1, -1 if signed else ctx.mask, ctx.w - 1]
        constants: list[int] = []
        for c in base_consts:
            cn = ctx.norm(c)
            if cn not in constants:
                constants.append(cn)
    else:
        if not isinstance(raw_consts, list) or len(raw_consts) > MAX_CEGIS_CONSTANTS:
            return _fail(f"Parameter 'constants' must be a list of at most {MAX_CEGIS_CONSTANTS} integers")
        constants = []
        for c in raw_consts:
            cn = ctx.norm(_as_int(c, "constants[]", min_val=-65536, max_val=65536))
            if cn not in constants:
                constants.append(cn)

    # Build verification domain
    if spec_fn is not None:
        if lo > hi:
            return _fail("domain_min cannot exceed domain_max")
        span = hi - lo + 1
        dom_size = span if len(variables) == 1 else span * span
        if dom_size > MAX_CEGIS_DOMAIN_POINTS:
            return _fail(
                f"Exhaustive verification domain size {dom_size} exceeds cap ({MAX_CEGIS_DOMAIN_POINTS}); "
                f"reduce bitwidth or narrow domain_min/domain_max"
            )
        if len(variables) == 1:
            domain_pts: list[tuple[int, ...]] = [(x,) for x in range(lo, hi + 1)]
        else:
            domain_pts = [(x, y) for x in range(lo, hi + 1) for y in range(lo, hi + 1)]
        domain_targets = tuple(spec_fn(pt) for pt in domain_pts)
        is_exhaustive_domain = True
    else:
        assert io_points is not None and io_outputs is not None
        domain_pts = io_points
        domain_targets = tuple(io_outputs)
        is_exhaustive_domain = False

    n_dom = len(domain_pts)
    dom_cols: dict[str, tuple[int, ...]] = {
        v: tuple(pt[i] for pt in domain_pts) for i, v in enumerate(variables)
    }

    # Initial active seed examples (small subset so CEGIS counterexample loop genuinely drives refinement)
    active_indices: list[int] = []
    if is_exhaustive_domain:
        # Pick up to 3 informative seed points from domain
        cand_seeds: list[tuple[int, ...]] = []
        if len(variables) == 1:
            for sv in (0, 1, -1, 2, lo, hi):
                if lo <= sv <= hi:
                    cand_seeds.append((sv,))
        else:
            for sv in ((0, 0), (1, 2), (2, 1), (-1, 1), (lo, hi), (hi, lo)):
                if lo <= sv[0] <= hi and lo <= sv[1] <= hi:
                    cand_seeds.append(sv)
        pt_to_idx = {pt: i for i, pt in enumerate(domain_pts)}
        for pt in cand_seeds:
            idx = pt_to_idx.get(pt)
            if idx is not None and idx not in active_indices:
                active_indices.append(idx)
            if len(active_indices) >= 3:
                break
        if not active_indices:
            active_indices.append(0)
    else:
        active_indices = list(range(n_dom))

    cex_history: list[dict[str, Any]] = []
    total_explored = 0

    for rnd in range(1, max_rounds + 1):
        active_cols = {
            v: tuple(domain_pts[idx][i] for idx in active_indices) for i, v in enumerate(variables)
        }
        active_targets = tuple(domain_targets[idx] for idx in active_indices)

        cand, explored = _oe_synthesize_on_examples(
            active_cols=active_cols,
            target_sig=active_targets,
            variables=variables,
            ops=ops,
            constants=constants,
            max_depth=max_depth,
            max_candidates=max_candidates,
            ctx=ctx,
        )
        total_explored += explored

        if cand is None:
            return {
                "ok": True,
                "mode": "cegis_bitvec_synthesizer",
                "spec": spec_label,
                "variables": variables,
                "bitwidth": bw,
                "signed": signed,
                "synthesized": False,
                "verified_exhaustive": False,
                "reason": "no_program_within_bounds",
                "cegis_rounds": rnd,
                "active_examples_final": len(active_indices),
                "candidates_explored": total_explored,
                "counterexample_history": cex_history,
            }

        # Verify candidate over the entire domain (or all I/O examples)
        cand_outputs = _bv_eval_vectorized(cand, dom_cols, n_dom, ctx)
        cex_idx = -1
        for i in range(n_dom):
            if cand_outputs[i] != domain_targets[i]:
                cex_idx = i
                break

        if cex_idx < 0:
            prog_prefix = _bv_expr_prefix(cand)
            prog_infix = _bv_expr_infix(cand)
            cert_payload = json.dumps(
                {
                    "spec": spec_label,
                    "variables": variables,
                    "bitwidth": bw,
                    "signed": signed,
                    "domain_points_checked": n_dom,
                    "verified_exhaustive": is_exhaustive_domain,
                    "program_expr": prog_prefix,
                },
                sort_keys=True,
                allow_nan=False,
            )
            cert_hash = hashlib.sha256(cert_payload.encode("utf-8")).hexdigest()
            sample_io = [
                {
                    "inputs": dict(zip(variables, domain_pts[i])),
                    "output": cand_outputs[i],
                }
                for i in active_indices[:8]
            ]
            return {
                "ok": True,
                "mode": "cegis_bitvec_synthesizer",
                "spec": spec_label,
                "variables": variables,
                "bitwidth": bw,
                "signed": signed,
                "domain_min": lo if is_exhaustive_domain else None,
                "domain_max": hi if is_exhaustive_domain else None,
                "synthesized": True,
                "verified_exhaustive": is_exhaustive_domain,
                "domain_points_checked": n_dom,
                "program_expr": prog_prefix,
                "program_infix": prog_infix,
                "program_ast": _bv_expr_ast_dict(cand),
                "program_size": cand.size,
                "program_depth": cand.depth,
                "cegis_rounds": rnd,
                "active_examples_final": len(active_indices),
                "candidates_explored": total_explored,
                "counterexample_history": cex_history,
                "sample_verified_io": sample_io,
                "certificate_sha256": cert_hash,
            }

        cex_pt = dict(zip(variables, domain_pts[cex_idx]))
        cex_history.append(
            {
                "round": rnd,
                "candidate_expr": _bv_expr_prefix(cand),
                "counterexample": cex_pt,
                "candidate_output": cand_outputs[cex_idx],
                "spec_output": domain_targets[cex_idx],
            }
        )
        if cex_idx not in active_indices:
            active_indices.append(cex_idx)

    return {
        "ok": True,
        "mode": "cegis_bitvec_synthesizer",
        "spec": spec_label,
        "variables": variables,
        "bitwidth": bw,
        "signed": signed,
        "synthesized": False,
        "verified_exhaustive": False,
        "reason": "max_cegis_rounds_exceeded",
        "cegis_rounds": max_rounds,
        "active_examples_final": len(active_indices),
        "candidates_explored": total_explored,
        "counterexample_history": cex_history,
    }


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_type_theory_and_synthesis_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > 128:
            return _fail("Parameter 'mode' exceeds maximum length (128)")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "hindley_milner_infer":
            return _finalize_result(solve_hindley_milner_infer(params))
        if m == "lambda_calculus_reduce":
            return _finalize_result(solve_lambda_calculus_reduce(params))
        if m == "cfg_ll1_slr_analyzer":
            return _finalize_result(solve_cfg_ll1_slr_analyzer(params))
        if m == "cegis_bitvec_synthesizer":
            return _finalize_result(solve_cegis_bitvec_synthesizer(params))
        return _fail(
            f"Unknown type_theory_and_synthesis_oracle mode '{m}'; expected one of: "
            "hindley_milner_infer, lambda_calculus_reduce, cfg_ll1_slr_analyzer, cegis_bitvec_synthesizer"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_type_theory_and_synthesis_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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
        if len(raw_mode) > 128:
            return _fail("Argument 'mode' exceeds maximum length (128)")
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

        return tool_type_theory_and_synthesis_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_type_theory_and_synthesis_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 PL/synthesis modes."""
    hm_poly = tool_type_theory_and_synthesis_oracle(
        "hindley_milner_infer",
        {"expr": "let id = fun x -> x in (id 1, id true)", "expected_type": "(Int, Bool)"},
    )
    hm_occurs = tool_type_theory_and_synthesis_oracle(
        "hindley_milner_infer",
        {"expr": "fun x -> x x"},
    )
    lc_church = tool_type_theory_and_synthesis_oracle(
        "lambda_calculus_reduce",
        {"expr": "PLUS 2 3", "include_standard_combinators": True, "strategy": "normal_order"},
    )
    lc_normal_vs_omega = tool_type_theory_and_synthesis_oracle(
        "lambda_calculus_reduce",
        {"expr": r"(\x.\y. x) a ((\z. z z) (\z. z z))", "strategy": "normal_order"},
    )
    lc_omega = tool_type_theory_and_synthesis_oracle(
        "lambda_calculus_reduce",
        {"expr": r"(\x. x x) (\x. x x)", "strategy": "normal_order", "max_steps": 25},
    )
    cfg_expr = tool_type_theory_and_synthesis_oracle(
        "cfg_ll1_slr_analyzer",
        {
            "productions": {
                "E": [["T", "E'"]],
                "E'": [["+", "T", "E'"], []],
                "T": [["F", "T'"]],
                "T'": [["*", "F", "T'"], []],
                "F": [["(", "E", ")"], ["id"]],
            },
            "start_symbol": "E",
            "tokens": ["id", "+", "id", "*", "id"],
        },
    )
    cfg_lr = tool_type_theory_and_synthesis_oracle(
        "cfg_ll1_slr_analyzer",
        {
            "productions": ["E -> E + T | T", "T -> T * F | F", "F -> ( E ) | id"],
            "start_symbol": "E",
        },
    )
    cegis_abs = tool_type_theory_and_synthesis_oracle(
        "cegis_bitvec_synthesizer",
        {"target": "abs", "bitwidth": 8},
    )
    cegis_min = tool_type_theory_and_synthesis_oracle(
        "cegis_bitvec_synthesizer",
        {"target": "min", "bitwidth": 6},
    )
    cegis_swap = tool_type_theory_and_synthesis_oracle(
        "cegis_bitvec_synthesizer",
        {"target": "swap", "bitwidth": 5, "ops": ["xor"]},
    )

    checks = {
        "hm_let_polymorphism": bool(
            hm_poly.get("ok") and hm_poly.get("well_typed") and hm_poly.get("principal_type") == "(Int, Bool)"
            and hm_poly.get("matches_expected") is True
        ),
        "hm_occurs_check": bool(
            hm_occurs.get("ok") and hm_occurs.get("well_typed") is False
            and hm_occurs.get("occurs_check_triggered") is True
        ),
        "lc_church_add_2_3_eq_5": bool(
            lc_church.get("ok") and lc_church.get("terminated") and lc_church.get("church_numeral") == 5
        ),
        "lc_normal_order_ignores_omega": bool(
            lc_normal_vs_omega.get("ok") and lc_normal_vs_omega.get("terminated")
            and lc_normal_vs_omega.get("normal_form") == "a"
        ),
        "lc_omega_caught": bool(lc_omega.get("ok") and lc_omega.get("terminated") is False),
        "cfg_ll1_and_cyk_verified": bool(
            cfg_expr.get("ok") and cfg_expr.get("is_ll1") is True and cfg_expr.get("accepted") is True
        ),
        "cfg_left_recursion_not_ll1_but_slr1": bool(
            cfg_lr.get("ok") and cfg_lr.get("has_left_recursion") is True
            and cfg_lr.get("is_ll1") is False and cfg_lr.get("is_slr1") is True
        ),
        "cegis_branchless_abs_verified": bool(
            cegis_abs.get("ok") and cegis_abs.get("synthesized") and cegis_abs.get("verified_exhaustive")
        ),
        "cegis_branchless_min_verified": bool(
            cegis_min.get("ok") and cegis_min.get("synthesized") and cegis_min.get("verified_exhaustive")
        ),
        "cegis_inplace_swap_verified": bool(
            cegis_swap.get("ok") and cegis_swap.get("synthesized") and cegis_swap.get("verified_exhaustive")
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "type_theory_and_synthesis_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "hm_poly_type": hm_poly.get("principal_type"),
                "hm_occurs_kind": (hm_occurs.get("type_error") or {}).get("kind"),
                "lc_church_2_plus_3": lc_church.get("church_numeral"),
                "lc_normal_order_result": lc_normal_vs_omega.get("normal_form"),
                "lc_omega_status": lc_omega.get("termination_status"),
                "cfg_expr_is_ll1": cfg_expr.get("is_ll1"),
                "cfg_lr_is_slr1": cfg_lr.get("is_slr1"),
                "cegis_abs_expr": cegis_abs.get("program_expr"),
                "cegis_min_expr": cegis_min.get("program_expr"),
                "cegis_swap_expr": cegis_swap.get("program_expr"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="type_theory_and_synthesis_oracle",
        description="Tool #54: Hindley-Milner Type Inference, Lambda Calculus, CFG LL(1)/SLR(1)/CYK & CEGIS Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 modes.")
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
        print(json.dumps(OPENAI_TYPE_THEORY_AND_SYNTHESIS_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #54 Type Theory & Synthesis Oracle DEMO] "
                f"HM_poly={s['hm_poly_type']} | HM_occurs={s['hm_occurs_kind']} | "
                f"LC_2+3={s['lc_church_2_plus_3']} | LC_norm={s['lc_normal_order_result']} | "
                f"LC_omega={s['lc_omega_status']} | CFG_LL1={s['cfg_expr_is_ll1']} | "
                f"CFG_LR_SLR1={s['cfg_lr_is_slr1']} | "
                f"CEGIS_abs={s['cegis_abs_expr']} | CEGIS_min={s['cegis_min_expr']} | "
                f"CEGIS_swap={s['cegis_swap_expr']} | ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_type_theory_and_synthesis_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
