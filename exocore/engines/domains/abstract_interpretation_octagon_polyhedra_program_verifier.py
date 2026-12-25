#!/usr/bin/env python3
"""Wave-49B — Tool #136 / Super-Engine #90: Cousot Abstract Interpretation
(Interval, Difference-Bound Matrix & Antoine Miné Octagon ±x_i ± x_j <= c,
and Exact Rational Fourier-Motzkin / Farkas Polyhedra Program Verifier).

Pure Python Stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/
marshal/yaml/subprocess/network I/O, strict finite JSON `allow_nan=False`,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Actions:
  1. `octagon_strong_closure_and_satisfiability`:
     Full Antoine Miné Octagon Abstract Domain (±x_i ± x_j <= c over 2n x 2n
     coherent DBM with v_{2i} = +x_i, v_{2i+1} = -x_i). Implements exact
     Floyd-Warshall shortest-path closure + Miné strengthening
     `m[i,j] = min(m[i,j], (m[i, i^1] + m[j^1, j]) / 2)` (with exact rational
     `Fraction` closure AND integer even-bound tight closure), negative-cycle
     and integer-tightening UNSAT witnesses, constructive concrete SAT
     witnesses, and exact join (`max`), meet (`min`), widening, narrowing,
     forget/projection, and transfer functions (assignment, affine guard).

  2. `loop_invariant_fixed_point_analyzer`:
     Analyzes structured imperative loop programs (AST/IR JSON with `init`,
     `while`, `if/else`, affine assignments, assumptions, assertions) over
     BOTH Interval and Octagon domains (plus optional exact rational
     Polyhedra) using delayed widening + narrowing fixed-point iteration,
     proving relational loop invariants (e.g. `0 <= i <= n`, `i + j == n`,
     `0 <= j <= n` where pure Intervals fail to prove `j >= 0` while Octagons
     prove it soundly) and machine-checking post-fixed-point inductiveness
     `F(X*) <= X*`.

  3. `array_bounds_and_divzero_safety_cert`:
     Proves array index accesses `0 <= idx < len` and non-zero divisors
     `d != 0` across multi-branch/loop programs using Octagon invariants,
     emitting machine-checkable inductive invariant certificates when safe,
     or exact concrete-interpreter-verified counterexample inputs when unsafe.

  4. `interval_vs_octagon_precision_audit`:
     Demonstrates strict abstract refinement (`gamma(Oct) <= gamma(Int)`) and
     concrete relational precision gains (e.g. `x = y; y = x - y` -> Octagon
     proves `y == 0` while Interval loses correlation) backed by randomized
     concrete-trace soundness checks (`100%` containment, `0` violations).

  5. `affine_polyhedra_fourier_motzkin_projection`:
     Exact rational `Fraction` Fourier-Motzkin variable elimination, exact
     Simplex LP redundancy pruning, feasibility/UNSAT certification, and
     exact Farkas entailment witnesses (`lambda >= 0`, `lambda^T A = c`,
     `lambda^T b <= d`) or verified concrete counterexamples.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ===========================================================================
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ===========================================================================

TOOL_NAME = "abstract_interpretation_octagon_polyhedra_program_verifier"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-49B"
TOOL_NUMBER = 136
ENGINE_NUMBER = 90
SUPER_ENGINE_NUMBER = 90
ENGINE_ID = "super_engine_90"
SCHEMA_VERSION = "exocore.abstract_interpretation_octagon.v1"
RECEIPT_SCHEMA_VERSION = "exocore.abstract_interpretation_octagon_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "abstract_interpretation_octagon_cert.json"
DEFAULT_SEED = 20264990

VALID_ACTIONS: tuple[str, ...] = (
    "octagon_strong_closure_and_satisfiability",
    "loop_invariant_fixed_point_analyzer",
    "array_bounds_and_divzero_safety_cert",
    "interval_vs_octagon_precision_audit",
    "affine_polyhedra_fourier_motzkin_projection",
    "certify_abstract_interpretation_octagon_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed resource caps preventing OOM, hangs, and fuzzer DoS
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 25_000
MAX_OCTAGON_VARS = 20
MAX_CONSTRAINTS = 256
MAX_OPERATIONS = 64
MAX_PROGRAM_VARS = 16
MAX_PROGRAM_STMTS = 128
MAX_AST_DEPTH = 12
MAX_WIDEN_ITERS = 64
DEFAULT_WIDEN_ITERS = 32
MAX_NARROW_ITERS = 16
DEFAULT_NARROW_ITERS = 6
MAX_WIDEN_DELAY = 8
DEFAULT_WIDEN_DELAY = 1
MAX_POLY_VARS = 10
MAX_POLY_CONSTRAINTS = 64
MAX_FM_INEQUALITIES = 512
MAX_SIMPLEX_PIVOTS = 2_000
MAX_NUM_TRACES = 2_000
DEFAULT_NUM_TRACES = 200
MAX_CONCRETE_STEPS = 2_000
DEFAULT_CONCRETE_STEPS = 500
MAX_UNROLL_DEPTH = 8
MAX_CEX_PATHS = 192
MAX_COEF_ABS = 10**9
MAX_FRACTION_DENOM = 10**12
MAX_VAR_NAME_LEN = 48
MAX_EXPR_LEN = 512

VALID_REL_OPS: frozenset[str] = frozenset({"<=", ">=", "==", "<", ">", "!="})
VALID_STMT_KINDS: frozenset[str] = frozenset(
    {"assign", "nondet", "assume", "if", "while", "assert", "array_access", "div", "skip"}
)
VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TOKEN_RE = re.compile(r"\s*(?:(<=|>=|==|!=|<|>)|([+\-*()/])|(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\S))")

_PARAMS_UNSET: Any = object()


class AbstractInterpError(ValueError):
    """Domain validation or resource-cap exception caught cleanly by dispatcher."""


# ===========================================================================
# Owner-Sovereign Contract, Strict Finite JSON & Validation Utilities
# ===========================================================================


def owner_sovereign_contract() -> dict[str, Any]:
    """Return immutable Owner-Sovereign safety invariant block."""
    return {
        "owner_sovereign": True,
        "can_refuse": False,
        "can_override_owner": False,
        "hard_override_triggered": False,
        "base_weight_mutation": 0.0,
        "pure_stdlib_numpy_only": True,
        "strict_finite_json": True,
    }


def validate_owner_sovereign_contract(doc: Mapping[str, Any]) -> bool:
    """Verify Owner-Sovereign invariants are strictly satisfied."""
    return bool(
        isinstance(doc, Mapping)
        and doc.get("owner_sovereign") is True
        and doc.get("can_refuse") is False
        and doc.get("can_override_owner") is False
        and doc.get("hard_override_triggered") is False
        and doc.get("base_weight_mutation") == 0.0
        and doc.get("pure_stdlib_numpy_only") is True
        and doc.get("strict_finite_json") is True
    )


def _frac_to_json(val: Fraction | int | None, *, neg_inf: bool = False) -> int | str:
    """Losslessly serialize an exact Fraction/int/None bound to strict finite JSON."""
    if val is None:
        return "-inf" if neg_inf else "+inf"
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return int(val.numerator)
        return f"{val.numerator}/{val.denominator}"
    raise AbstractInterpError(f"Unsupported exact numeric value: {type(val).__name__}")


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and Fractions to strict finite native JSON."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Fraction):
        return _frac_to_json(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise AbstractInterpError(f"Non-finite floating value rejected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_s = k if isinstance(k, str) else str(k)
            out[key_s] = _sanitize_for_strict_json(v)
        return out
    raise AbstractInterpError(f"Non-JSON-serializable value of type {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k not in ("sha256", "receipt_sha256")}
    raw = _strict_dumps(body).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message),
        "error_code": str(code),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative depth, node-count, and finite-number guard on untrusted payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise AbstractInterpError(f"Input payload exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if depth > MAX_INPUT_DEPTH:
            raise AbstractInterpError(f"Input payload exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        if cur is None or isinstance(cur, (bool, int)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise AbstractInterpError(f"Non-finite float value rejected: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_JSON_ARG_BYTES:
                raise AbstractInterpError("String field exceeds MAX_JSON_ARG_BYTES.")
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise AbstractInterpError(f"Mapping keys must be strings, got {type(k).__name__}.")
                stack.append((v, depth + 1))
        else:
            raise AbstractInterpError(f"Unsupported input type {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise AbstractInterpError(f"Unexpected parameter keys for {ctx}: {extra}.")


def _assert_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise AbstractInterpError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    return int(val)


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    iv = _assert_strict_int(val, name)
    if iv < lo or iv > hi:
        raise AbstractInterpError(f"Parameter '{name}' must be in [{lo}, {hi}], got {iv}.")
    return iv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AbstractInterpError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _validate_var_name(name: Any, ctx: str = "variable") -> str:
    if not isinstance(name, str) or not name or len(name) > MAX_VAR_NAME_LEN:
        raise AbstractInterpError(f"Invalid {ctx} name: {name!r}.")
    if not VAR_NAME_RE.match(name):
        raise AbstractInterpError(f"Variable name {name!r} must match [A-Za-z_][A-Za-z0-9_]*.")
    return name


def _validate_var_list(raw_vars: Any, max_vars: int, field_name: str = "variables") -> tuple[str, ...]:
    if not isinstance(raw_vars, (list, tuple)) or len(raw_vars) == 0:
        raise AbstractInterpError(f"Parameter '{field_name}' must be a non-empty list of variable names.")
    if len(raw_vars) > max_vars:
        raise AbstractInterpError(f"Parameter '{field_name}' exceeds cap ({len(raw_vars)} > {max_vars}).")
    seen: set[str] = set()
    out: list[str] = []
    for v in raw_vars:
        vn = _validate_var_name(v, field_name)
        if vn in seen:
            raise AbstractInterpError(f"Duplicate variable {vn!r} in '{field_name}'.")
        seen.add(vn)
        out.append(vn)
    return tuple(out)


def _parse_exact_fraction(val: Any, name: str = "value", *, allow_inf: bool = False) -> Fraction | None:
    """Parse int, finite float, or exact rational string ('3/2', '-5') into Fraction."""
    if val is None:
        if allow_inf:
            return None
        raise AbstractInterpError(f"Parameter '{name}' cannot be None.")
    if isinstance(val, bool):
        raise AbstractInterpError(f"Parameter '{name}' cannot be bool.")
    if isinstance(val, Fraction):
        frac = val
    elif isinstance(val, int):
        frac = Fraction(val)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise AbstractInterpError(f"Non-finite float in '{name}': {val!r}.")
        frac = Fraction(str(val))
    elif isinstance(val, str):
        s = val.strip()
        if allow_inf and s.lower() in ("+inf", "inf", "infinity", "+infinity"):
            return None
        if not s or len(s) > 64:
            raise AbstractInterpError(f"Invalid numeric string in '{name}': {val!r}.")
        try:
            frac = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise AbstractInterpError(f"Cannot parse '{name}'={val!r} as exact rational.") from exc
    else:
        raise AbstractInterpError(f"Unsupported numeric type for '{name}': {type(val).__name__}.")
    if abs(frac.numerator) > MAX_COEF_ABS * MAX_FRACTION_DENOM or frac.denominator > MAX_FRACTION_DENOM:
        raise AbstractInterpError(f"Rational magnitude/denominator cap exceeded for '{name}'.")
    if abs(frac) > MAX_COEF_ABS:
        raise AbstractInterpError(f"Numeric value in '{name}' exceeds magnitude cap ({MAX_COEF_ABS}).")
    return frac


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    """Ensure any output receipt path stays strictly inside LAB_ROOT/audits."""
    if raw_path is None or raw_path == "":
        return None
    if not isinstance(raw_path, str):
        raise AbstractInterpError("Parameter 'out_path' must be a string.")
    if "\x00" in raw_path:
        raise AbstractInterpError("Null byte rejected in 'out_path'.")
    p = Path(raw_path)
    if ".." in p.parts:
        raise AbstractInterpError("Path traversal ('..') rejected in 'out_path'.")
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    audits_root = (LAB_ROOT / "audits").resolve()
    try:
        resolved.relative_to(audits_root)
    except ValueError as exc:
        raise AbstractInterpError(
            f"Output path must reside inside {audits_root}, got {resolved}."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise AbstractInterpError("Output path must end with '.json'.")
    return resolved


# ===========================================================================
# Layer 0: Exact Safe Affine Expression & Constraint Parser (ZERO eval)
# ===========================================================================


class AffineExpr:
    """Exact affine expression: const + sum(coef * var) over Q (Fraction)."""

    __slots__ = ("terms", "const")

    def __init__(self, terms: Mapping[str, Fraction] | None = None, const: Fraction = Fraction(0)) -> None:
        cleaned: dict[str, Fraction] = {}
        if terms:
            for k, v in terms.items():
                if v != 0:
                    cleaned[k] = v
        self.terms: dict[str, Fraction] = cleaned
        self.const: Fraction = Fraction(const)

    def __add__(self, other: AffineExpr) -> AffineExpr:
        res = dict(self.terms)
        for k, v in other.terms.items():
            nv = res.get(k, Fraction(0)) + v
            if nv == 0:
                res.pop(k, None)
            else:
                res[k] = nv
        return AffineExpr(res, self.const + other.const)

    def __sub__(self, other: AffineExpr) -> AffineExpr:
        res = dict(self.terms)
        for k, v in other.terms.items():
            nv = res.get(k, Fraction(0)) - v
            if nv == 0:
                res.pop(k, None)
            else:
                res[k] = nv
        return AffineExpr(res, self.const - other.const)

    def __neg__(self) -> AffineExpr:
        return AffineExpr({k: -v for k, v in self.terms.items()}, -self.const)

    def scale(self, factor: Fraction) -> AffineExpr:
        if factor == 0:
            return AffineExpr({}, Fraction(0))
        return AffineExpr({k: v * factor for k, v in self.terms.items()}, self.const * factor)

    def evaluate(self, env: Mapping[str, Fraction | int]) -> Fraction:
        total = self.const
        for v, c in self.terms.items():
            if v not in env:
                raise AbstractInterpError(f"Unbound variable {v!r} during concrete evaluation.")
            total += c * Fraction(env[v])
        return total

    def format_str(self) -> str:
        parts: list[str] = []
        for v in sorted(self.terms.keys()):
            c = self.terms[v]
            if c == 1:
                parts.append(f"+ {v}" if parts else v)
            elif c == -1:
                parts.append(f"- {v}" if parts else f"-{v}")
            elif c > 0:
                cs = _frac_to_json(c)
                parts.append(f"+ {cs}*{v}" if parts else f"{cs}*{v}")
            else:
                cs = _frac_to_json(-c)
                parts.append(f"- {cs}*{v}" if parts else f"-{cs}*{v}")
        if self.const != 0 or not parts:
            if self.const >= 0:
                cs = _frac_to_json(self.const)
                parts.append(f"+ {cs}" if parts else f"{cs}")
            else:
                cs = _frac_to_json(-self.const)
                parts.append(f"- {cs}" if parts else f"-{cs}")
        return " ".join(parts)

    def variables(self) -> set[str]:
        return set(self.terms.keys())


class AffineConstraint:
    """Exact affine relational constraint: expr <op> 0 (normalized from lhs <op> rhs)."""

    __slots__ = ("lhs", "op", "rhs")

    def __init__(self, lhs: AffineExpr, op: str, rhs: AffineExpr) -> None:
        if op not in VALID_REL_OPS:
            raise AbstractInterpError(f"Invalid relational operator {op!r}.")
        self.lhs = lhs
        self.op = op
        self.rhs = rhs

    def diff_le_rhs(self) -> tuple[dict[str, Fraction], Fraction]:
        """Return (terms, rhs_const) for (lhs - rhs) <op> 0 => sum(terms) <op> rhs_const."""
        d = self.lhs - self.rhs
        return dict(d.terms), -d.const

    def negate(self) -> AffineConstraint:
        neg_map = {"<=": ">", ">=": "<", "<": ">=", ">": "<=", "==": "!=", "!=": "=="}
        return AffineConstraint(self.lhs, neg_map[self.op], self.rhs)

    def evaluate(self, env: Mapping[str, Fraction | int]) -> bool:
        lv = self.lhs.evaluate(env)
        rv = self.rhs.evaluate(env)
        if self.op == "<=":
            return lv <= rv
        if self.op == ">=":
            return lv >= rv
        if self.op == "<":
            return lv < rv
        if self.op == ">":
            return lv > rv
        if self.op == "==":
            return lv == rv
        return lv != rv

    def variables(self) -> set[str]:
        return self.lhs.variables() | self.rhs.variables()

    def format_str(self) -> str:
        return f"{self.lhs.format_str()} {self.op} {self.rhs.format_str()}"


def _tokenize_affine(text: str) -> list[tuple[str, str]]:
    if len(text) > MAX_EXPR_LEN:
        raise AbstractInterpError(f"Expression exceeds MAX_EXPR_LEN ({MAX_EXPR_LEN}).")
    tokens: list[tuple[str, str]] = []
    for m in TOKEN_RE.finditer(text):
        op, sym, num, ident, bad = m.groups()
        if bad is not None:
            raise AbstractInterpError(f"Unexpected token {bad!r} in expression {text!r}.")
        if op is not None:
            tokens.append(("REL", op))
        elif sym is not None:
            tokens.append(("SYM", sym))
        elif num is not None:
            tokens.append(("NUM", num))
        elif ident is not None:
            tokens.append(("ID", ident))
    if not tokens:
        raise AbstractInterpError("Empty affine expression.")
    return tokens


class _AffineTokenParser:
    """Safe deterministic recursive-descent parser for linear expressions (no eval)."""

    def __init__(self, tokens: list[tuple[str, str]], allowed_vars: set[str] | None = None) -> None:
        self.tokens = tokens
        self.pos = 0
        self.allowed_vars = allowed_vars

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_expr(self, depth: int = 0) -> AffineExpr:
        if depth > 16:
            raise AbstractInterpError("Affine expression nesting depth exceeded.")
        left = self._parse_term(depth + 1)
        while True:
            tk = self.peek()
            if tk is not None and tk[0] == "SYM" and tk[1] in ("+", "-"):
                self.consume()
                right = self._parse_term(depth + 1)
                left = (left + right) if tk[1] == "+" else (left - right)
            else:
                break
        return left

    def _parse_term(self, depth: int) -> AffineExpr:
        left = self._parse_unary(depth + 1)
        while True:
            tk = self.peek()
            if tk is not None and tk[0] == "SYM" and tk[1] in ("*", "/"):
                self.consume()
                right = self._parse_unary(depth + 1)
                if tk[1] == "*":
                    if not left.terms:
                        left = right.scale(left.const)
                    elif not right.terms:
                        left = left.scale(right.const)
                    else:
                        raise AbstractInterpError("Nonlinear variable multiplication is not supported in affine expressions.")
                else:
                    if right.terms or right.const == 0:
                        raise AbstractInterpError("Division in affine expression requires a non-zero numeric constant denominator.")
                    left = left.scale(Fraction(1) / right.const)
            else:
                break
        return left

    def _parse_unary(self, depth: int) -> AffineExpr:
        tk = self.peek()
        if tk is None:
            raise AbstractInterpError("Unexpected end of affine expression.")
        if tk[0] == "SYM" and tk[1] == "+":
            self.consume()
            return self._parse_unary(depth + 1)
        if tk[0] == "SYM" and tk[1] == "-":
            self.consume()
            return -self._parse_unary(depth + 1)
        return self._parse_primary(depth + 1)

    def _parse_primary(self, depth: int) -> AffineExpr:
        tk = self.peek()
        if tk is None:
            raise AbstractInterpError("Unexpected end of affine expression.")
        if tk[0] == "NUM":
            self.consume()
            val = _parse_exact_fraction(tk[1], "numeric literal")
            assert val is not None
            return AffineExpr({}, val)
        if tk[0] == "ID":
            self.consume()
            vn = _validate_var_name(tk[1], "expression variable")
            if self.allowed_vars is not None and vn not in self.allowed_vars:
                raise AbstractInterpError(f"Unknown variable {vn!r} (declared: {sorted(self.allowed_vars)}).")
            return AffineExpr({vn: Fraction(1)}, Fraction(0))
        if tk[0] == "SYM" and tk[1] == "(":
            self.consume()
            inner = self.parse_expr(depth + 1)
            nxt = self.peek()
            if nxt is None or nxt != ("SYM", ")"):
                raise AbstractInterpError("Unclosed '(' in affine expression.")
            self.consume()
            return inner
        raise AbstractInterpError(f"Unexpected token {tk[1]!r} in affine expression.")


def parse_affine_expr(raw: Any, allowed_vars: set[str] | None = None) -> AffineExpr:
    """Parse an affine expression from string, number, or structured dict."""
    if isinstance(raw, AffineExpr):
        if allowed_vars is not None:
            extra = raw.variables() - allowed_vars
            if extra:
                raise AbstractInterpError(f"Unknown variables in expression: {sorted(extra)}.")
        return raw
    if isinstance(raw, bool):
        raise AbstractInterpError("Boolean cannot be used as an affine expression.")
    if isinstance(raw, (int, float, Fraction)):
        val = _parse_exact_fraction(raw, "expr")
        assert val is not None
        return AffineExpr({}, val)
    if isinstance(raw, str):
        tokens = _tokenize_affine(raw)
        if any(t[0] == "REL" for t in tokens):
            raise AbstractInterpError(f"Relational operator not allowed inside affine expression: {raw!r}.")
        parser = _AffineTokenParser(tokens, allowed_vars)
        expr = parser.parse_expr()
        if parser.pos != len(tokens):
            raise AbstractInterpError(f"Trailing tokens in affine expression: {raw!r}.")
        return expr
    if isinstance(raw, Mapping):
        _validate_allowed_keys(raw, frozenset({"terms", "const", "var", "coef", "expr"}), "affine_expr")
        if "expr" in raw:
            return parse_affine_expr(raw["expr"], allowed_vars)
        const = _parse_exact_fraction(raw.get("const", 0), "const")
        assert const is not None
        terms: dict[str, Fraction] = {}
        if "var" in raw:
            vn = _validate_var_name(raw["var"], "expr.var")
            if allowed_vars is not None and vn not in allowed_vars:
                raise AbstractInterpError(f"Unknown variable {vn!r}.")
            cf = _parse_exact_fraction(raw.get("coef", 1), "coef")
            assert cf is not None
            if cf != 0:
                terms[vn] = cf
        if "terms" in raw:
            raw_terms = raw["terms"]
            if isinstance(raw_terms, Mapping):
                for k, v in raw_terms.items():
                    vn = _validate_var_name(k, "expr.terms")
                    if allowed_vars is not None and vn not in allowed_vars:
                        raise AbstractInterpError(f"Unknown variable {vn!r}.")
                    cf = _parse_exact_fraction(v, f"terms[{vn}]")
                    assert cf is not None
                    if cf != 0:
                        terms[vn] = terms.get(vn, Fraction(0)) + cf
            elif isinstance(raw_terms, (list, tuple)):
                for item in raw_terms:
                    if not isinstance(item, Mapping):
                        raise AbstractInterpError("Each item in 'terms' list must be an object {var, coef}.")
                    vn = _validate_var_name(item.get("var"), "terms[].var")
                    if allowed_vars is not None and vn not in allowed_vars:
                        raise AbstractInterpError(f"Unknown variable {vn!r}.")
                    cf = _parse_exact_fraction(item.get("coef", 1), "terms[].coef")
                    assert cf is not None
                    if cf != 0:
                        terms[vn] = terms.get(vn, Fraction(0)) + cf
            else:
                raise AbstractInterpError("Field 'terms' must be a dict or list of {var, coef}.")
        return AffineExpr(terms, const)
    raise AbstractInterpError(f"Unsupported affine expression type: {type(raw).__name__}.")


def parse_affine_constraints(raw: Any, allowed_vars: set[str] | None = None) -> list[AffineConstraint]:
    """Parse one constraint (or chained inequality '0 <= i <= n' or conjunction list)."""
    if isinstance(raw, AffineConstraint):
        if allowed_vars is not None:
            extra = raw.variables() - allowed_vars
            if extra:
                raise AbstractInterpError(f"Unknown variables in constraint: {sorted(extra)}.")
        return [raw]
    if isinstance(raw, (list, tuple)):
        out: list[AffineConstraint] = []
        for item in raw:
            out.extend(parse_affine_constraints(item, allowed_vars))
        return out
    if isinstance(raw, str):
        tokens = _tokenize_affine(raw)
        rel_positions = [idx for idx, t in enumerate(tokens) if t[0] == "REL"]
        if not rel_positions:
            raise AbstractInterpError(f"Constraint string missing relational operator: {raw!r}.")
        segments: list[list[tuple[str, str]]] = []
        ops: list[str] = []
        prev = 0
        for rp in rel_positions:
            seg = tokens[prev:rp]
            if not seg:
                raise AbstractInterpError(f"Empty operand in constraint: {raw!r}.")
            segments.append(seg)
            ops.append(tokens[rp][1])
            prev = rp + 1
        tail = tokens[prev:]
        if not tail:
            raise AbstractInterpError(f"Empty RHS in constraint: {raw!r}.")
        segments.append(tail)
        exprs: list[AffineExpr] = []
        for seg in segments:
            p = _AffineTokenParser(seg, allowed_vars)
            ex = p.parse_expr()
            if p.pos != len(seg):
                raise AbstractInterpError(f"Malformed sub-expression in constraint: {raw!r}.")
            exprs.append(ex)
        return [AffineConstraint(exprs[i], ops[i], exprs[i + 1]) for i in range(len(ops))]
    if isinstance(raw, Mapping):
        if "expr" in raw and "op" not in raw and "lhs" not in raw:
            _validate_allowed_keys(raw, frozenset({"expr", "id"}), "constraint")
            return parse_affine_constraints(raw["expr"], allowed_vars)
        if "x" in raw and ("sx" in raw or "bound" in raw):
            _validate_allowed_keys(raw, frozenset({"x", "sx", "y", "sy", "op", "bound", "rhs"}), "oct_constraint")
            terms: dict[str, Fraction] = {}
            vx = _validate_var_name(raw["x"], "x")
            if allowed_vars is not None and vx not in allowed_vars:
                raise AbstractInterpError(f"Unknown variable {vx!r}.")
            sx = _parse_exact_fraction(raw.get("sx", 1), "sx")
            assert sx is not None
            if sx != 0:
                terms[vx] = terms.get(vx, Fraction(0)) + sx
            if raw.get("y") is not None:
                vy = _validate_var_name(raw["y"], "y")
                if allowed_vars is not None and vy not in allowed_vars:
                    raise AbstractInterpError(f"Unknown variable {vy!r}.")
                sy = _parse_exact_fraction(raw.get("sy", 1), "sy")
                assert sy is not None
                if sy != 0:
                    terms[vy] = terms.get(vy, Fraction(0)) + sy
            op = str(raw.get("op", "<="))
            rhs_val = _parse_exact_fraction(raw.get("bound", raw.get("rhs", 0)), "bound")
            assert rhs_val is not None
            return [AffineConstraint(AffineExpr(terms, Fraction(0)), op, AffineExpr({}, rhs_val))]
        if "terms" in raw and "op" in raw:
            _validate_allowed_keys(raw, frozenset({"terms", "const", "op", "rhs", "bound"}), "terms_constraint")
            lhs = parse_affine_expr({"terms": raw["terms"], "const": raw.get("const", 0)}, allowed_vars)
            rhs = parse_affine_expr(raw.get("rhs", raw.get("bound", 0)), allowed_vars)
            op = str(raw["op"])
            return [AffineConstraint(lhs, op, rhs)]
        if "lhs" in raw and "op" in raw and "rhs" in raw:
            _validate_allowed_keys(raw, frozenset({"lhs", "op", "rhs", "id"}), "rel_constraint")
            lhs = parse_affine_expr(raw["lhs"], allowed_vars)
            rhs = parse_affine_expr(raw["rhs"], allowed_vars)
            op = str(raw["op"])
            return [AffineConstraint(lhs, op, rhs)]
        raise AbstractInterpError(f"Unrecognized constraint object keys: {sorted(raw.keys())}.")
    raise AbstractInterpError(f"Unsupported constraint type: {type(raw).__name__}.")


def _expand_constraint_to_le(
    c: AffineConstraint, domain_mode: str
) -> list[tuple[dict[str, Fraction], Fraction]]:
    """Expand <=, >=, ==, <, > into conjunction of sum(terms) <= rhs_const.

    Raises if op == '!=' (handled separately as a branch disjunction).
    """
    terms, rhs = c.diff_le_rhs()
    if c.op == "<=":
        return [(terms, rhs)]
    if c.op == ">=":
        return [({k: -v for k, v in terms.items()}, -rhs)]
    if c.op == "==":
        return [(terms, rhs), ({k: -v for k, v in terms.items()}, -rhs)]
    if c.op == "<":
        if domain_mode == "integer":
            # In Z, if all terms are integers, sum(terms) < rhs <=> sum(terms) <= ceil(rhs) - 1
            if all(v.denominator == 1 for v in terms.values()):
                strict_rhs = Fraction(math.ceil(rhs) - 1)
                return [(terms, strict_rhs)]
        return [(terms, rhs)]
    if c.op == ">":
        neg_terms = {k: -v for k, v in terms.items()}
        neg_rhs = -rhs
        if domain_mode == "integer":
            if all(v.denominator == 1 for v in neg_terms.values()):
                strict_rhs = Fraction(math.ceil(neg_rhs) - 1)
                return [(neg_terms, strict_rhs)]
        return [(neg_terms, neg_rhs)]
    raise AbstractInterpError("Operator '!=' must be handled via branch split.")


# ===========================================================================
# Layer 1: Interval Abstract Domain (Non-Relational Baseline)
# ===========================================================================


def _b_min(a: Fraction | None, b: Fraction | None) -> Fraction | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if a <= b else b


def _b_max(a: Fraction | None, b: Fraction | None) -> Fraction | None:
    if a is None or b is None:
        return None
    return a if a >= b else b


def _b_add(a: Fraction | None, b: Fraction | None) -> Fraction | None:
    if a is None or b is None:
        return None
    return a + b


def _lo_min(a: Fraction | None, b: Fraction | None) -> Fraction | None:
    """Minimum of two lower bounds (None represents -inf)."""
    if a is None or b is None:
        return None
    return a if a <= b else b


def _lo_max(a: Fraction | None, b: Fraction | None) -> Fraction | None:
    """Maximum of two lower bounds (None represents -inf)."""
    if a is None:
        return b
    if b is None:
        return a
    return a if a >= b else b


class IntervalDomain:
    """Exact rational/integer Interval Abstract Domain (Cousot & Cousot 1977)."""

    __slots__ = ("variables", "domain_mode", "is_bottom", "lo", "hi")

    def __init__(
        self,
        variables: tuple[str, ...],
        *,
        domain_mode: str = "integer",
        is_bottom: bool = False,
        lo: dict[str, Fraction | None] | None = None,
        hi: dict[str, Fraction | None] | None = None,
    ) -> None:
        self.variables = variables
        self.domain_mode = domain_mode
        self.is_bottom = is_bottom
        self.lo: dict[str, Fraction | None] = (
            {v: (lo.get(v) if lo is not None else None) for v in variables}
            if not is_bottom
            else {}
        )
        self.hi: dict[str, Fraction | None] = (
            {v: (hi.get(v) if hi is not None else None) for v in variables}
            if not is_bottom
            else {}
        )
        if not self.is_bottom:
            self._normalize()

    @classmethod
    def top(cls, variables: tuple[str, ...], domain_mode: str = "integer") -> IntervalDomain:
        return cls(variables, domain_mode=domain_mode, is_bottom=False)

    @classmethod
    def bottom(cls, variables: tuple[str, ...], domain_mode: str = "integer") -> IntervalDomain:
        return cls(variables, domain_mode=domain_mode, is_bottom=True)

    def copy(self) -> IntervalDomain:
        if self.is_bottom:
            return IntervalDomain.bottom(self.variables, self.domain_mode)
        return IntervalDomain(self.variables, domain_mode=self.domain_mode, lo=dict(self.lo), hi=dict(self.hi))

    def _normalize(self) -> None:
        if self.is_bottom:
            return
        for v in self.variables:
            lv = self.lo[v]
            hv = self.hi[v]
            if self.domain_mode == "integer":
                if lv is not None:
                    lv = Fraction(math.ceil(lv))
                    self.lo[v] = lv
                if hv is not None:
                    hv = Fraction(math.floor(hv))
                    self.hi[v] = hv
            if lv is not None and hv is not None and lv > hv:
                self.is_bottom = True
                self.lo = {}
                self.hi = {}
                return

    def is_le(self, other: IntervalDomain) -> bool:
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        for v in self.variables:
            # Need other.lo <= self.lo and self.hi <= other.hi
            olo = other.lo[v]
            slo = self.lo[v]
            if olo is not None and (slo is None or slo < olo):
                return False
            ohi = other.hi[v]
            shi = self.hi[v]
            if ohi is not None and (shi is None or shi > ohi):
                return False
        return True

    def equals(self, other: IntervalDomain) -> bool:
        return self.is_le(other) and other.is_le(self)

    def join(self, other: IntervalDomain) -> IntervalDomain:
        if self.is_bottom:
            return other.copy()
        if other.is_bottom:
            return self.copy()
        nlo = {v: _lo_min(self.lo[v], other.lo[v]) for v in self.variables}
        nhi = {v: _b_max(self.hi[v], other.hi[v]) for v in self.variables}
        return IntervalDomain(self.variables, domain_mode=self.domain_mode, lo=nlo, hi=nhi)

    def meet(self, other: IntervalDomain) -> IntervalDomain:
        if self.is_bottom or other.is_bottom:
            return IntervalDomain.bottom(self.variables, self.domain_mode)
        nlo = {v: _lo_max(self.lo[v], other.lo[v]) for v in self.variables}
        nhi = {v: _b_min(self.hi[v], other.hi[v]) for v in self.variables}
        return IntervalDomain(self.variables, domain_mode=self.domain_mode, lo=nlo, hi=nhi)

    def widen(self, other: IntervalDomain, thresholds: Sequence[Fraction] = ()) -> IntervalDomain:
        if self.is_bottom:
            return other.copy()
        if other.is_bottom:
            return self.copy()
        ts = sorted(set(thresholds))
        nlo: dict[str, Fraction | None] = {}
        nhi: dict[str, Fraction | None] = {}
        for v in self.variables:
            # Lower bound widens downward if other.lo < self.lo
            slo, olo = self.lo[v], other.lo[v]
            if slo is None:
                nlo[v] = None
            elif olo is None or olo < slo:
                cand: Fraction | None = None
                if olo is not None and ts:
                    below = [t for t in ts if t <= olo]
                    if below:
                        cand = below[-1]
                nlo[v] = cand
            else:
                nlo[v] = slo
            # Upper bound widens upward if other.hi > self.hi
            shi, ohi = self.hi[v], other.hi[v]
            if shi is None:
                nhi[v] = None
            elif ohi is None or ohi > shi:
                cand_hi: Fraction | None = None
                if ohi is not None and ts:
                    above = [t for t in ts if t >= ohi]
                    if above:
                        cand_hi = above[0]
                nhi[v] = cand_hi
            else:
                nhi[v] = shi
        return IntervalDomain(self.variables, domain_mode=self.domain_mode, lo=nlo, hi=nhi)

    def narrow(self, other: IntervalDomain) -> IntervalDomain:
        if self.is_bottom or other.is_bottom:
            return IntervalDomain.bottom(self.variables, self.domain_mode)
        nlo: dict[str, Fraction | None] = {}
        nhi: dict[str, Fraction | None] = {}
        for v in self.variables:
            nlo[v] = other.lo[v] if self.lo[v] is None else _lo_max(self.lo[v], other.lo[v])
            nhi[v] = other.hi[v] if self.hi[v] is None else _b_min(self.hi[v], other.hi[v])
        return IntervalDomain(self.variables, domain_mode=self.domain_mode, lo=nlo, hi=nhi)

    def forget(self, var: str) -> IntervalDomain:
        if self.is_bottom:
            return self.copy()
        res = self.copy()
        res.lo[var] = None
        res.hi[var] = None
        return res

    def eval_expr_range(self, expr: AffineExpr) -> tuple[Fraction | None, Fraction | None]:
        if self.is_bottom:
            raise AbstractInterpError("Cannot evaluate expression on bottom state.")
        rlo: Fraction | None = expr.const
        rhi: Fraction | None = expr.const
        for v, c in expr.terms.items():
            vlo = self.lo[v]
            vhi = self.hi[v]
            if c > 0:
                rlo = None if (rlo is None or vlo is None) else (rlo + c * vlo)
                rhi = None if (rhi is None or vhi is None) else (rhi + c * vhi)
            else:
                rlo = None if (rlo is None or vhi is None) else (rlo + c * vhi)
                rhi = None if (rhi is None or vlo is None) else (rhi + c * vlo)
        return rlo, rhi

    def assign(self, var: str, expr: AffineExpr) -> IntervalDomain:
        if self.is_bottom:
            return self.copy()
        rlo, rhi = self.eval_expr_range(expr)
        res = self.copy()
        res.lo[var] = rlo
        res.hi[var] = rhi
        res._normalize()
        return res

    def assign_interval(self, var: str, lo: Fraction | None, hi: Fraction | None) -> IntervalDomain:
        if self.is_bottom:
            return self.copy()
        res = self.copy()
        res.lo[var] = lo
        res.hi[var] = hi
        res._normalize()
        return res

    def _guard_le_single(self, terms: Mapping[str, Fraction], rhs: Fraction) -> IntervalDomain:
        if self.is_bottom:
            return self.copy()
        if not terms:
            return self.copy() if Fraction(0) <= rhs else IntervalDomain.bottom(self.variables, self.domain_mode)
        res = self.copy()
        # Fixed-point backward interval constraint propagation (up to 6 rounds)
        for _ in range(6):
            changed = False
            for v, c in terms.items():
                # Compute lower bound of sum_{u != v} a_u * u
                rem_lo: Fraction | None = Fraction(0)
                for u, cu in terms.items():
                    if u == v:
                        continue
                    ulo, uhi = res.lo[u], res.hi[u]
                    if cu > 0:
                        rem_lo = None if (rem_lo is None or ulo is None) else (rem_lo + cu * ulo)
                    else:
                        rem_lo = None if (rem_lo is None or uhi is None) else (rem_lo + cu * uhi)
                if rem_lo is None:
                    continue
                # c * v <= rhs - rem_lo
                bound = rhs - rem_lo
                if c > 0:
                    cand_hi = bound / c
                    if res.domain_mode == "integer":
                        cand_hi = Fraction(math.floor(cand_hi))
                    if res.hi[v] is None or cand_hi < res.hi[v]:
                        res.hi[v] = cand_hi
                        changed = True
                else:
                    cand_lo = bound / c  # dividing by negative flips <= to >=
                    if res.domain_mode == "integer":
                        cand_lo = Fraction(math.ceil(cand_lo))
                    if res.lo[v] is None or cand_lo > res.lo[v]:
                        res.lo[v] = cand_lo
                        changed = True
                res._normalize()
                if res.is_bottom:
                    return res
            if not changed:
                break
        # Check direct contradiction: min(sum terms) > rhs
        min_lhs, _ = res.eval_expr_range(AffineExpr(terms, Fraction(0)))
        if min_lhs is not None and min_lhs > rhs:
            return IntervalDomain.bottom(self.variables, self.domain_mode)
        return res

    def guard(self, constraint: AffineConstraint) -> IntervalDomain:
        if self.is_bottom:
            return self.copy()
        if constraint.op == "!=":
            left = self.guard(AffineConstraint(constraint.lhs, "<", constraint.rhs))
            right = self.guard(AffineConstraint(constraint.lhs, ">", constraint.rhs))
            return left.join(right)
        cur = self.copy()
        for terms, rhs in _expand_constraint_to_le(constraint, self.domain_mode):
            cur = cur._guard_le_single(terms, rhs)
            if cur.is_bottom:
                return cur
        return cur

    def guard_all(self, constraints: Sequence[AffineConstraint]) -> IntervalDomain:
        cur = self.copy()
        for c in constraints:
            cur = cur.guard(c)
            if cur.is_bottom:
                return cur
        return cur

    def implies(self, constraint: AffineConstraint) -> bool:
        if self.is_bottom:
            return True
        diff = constraint.lhs - constraint.rhs
        dlo, dhi = self.eval_expr_range(diff)
        if constraint.op == "<=":
            return dhi is not None and dhi <= 0
        if constraint.op == "<":
            return dhi is not None and dhi < 0
        if constraint.op == ">=":
            return dlo is not None and dlo >= 0
        if constraint.op == ">":
            return dlo is not None and dlo > 0
        if constraint.op == "==":
            return dlo is not None and dhi is not None and dlo == 0 and dhi == 0
        # !=
        return (dhi is not None and dhi < 0) or (dlo is not None and dlo > 0)

    def contains_point(self, point: Mapping[str, Fraction | int]) -> bool:
        if self.is_bottom:
            return False
        for v in self.variables:
            pv = Fraction(point[v])
            if self.lo[v] is not None and pv < self.lo[v]:
                return False
            if self.hi[v] is not None and pv > self.hi[v]:
                return False
        return True

    def to_intervals_dict(self) -> dict[str, dict[str, int | str]]:
        if self.is_bottom:
            return {}
        return {
            v: {
                "lo": _frac_to_json(self.lo[v], neg_inf=True),
                "hi": _frac_to_json(self.hi[v], neg_inf=False),
            }
            for v in self.variables
        }

    def canonical_constraints(self) -> list[str]:
        if self.is_bottom:
            return ["false (BOTTOM)"]
        out: list[str] = []
        for v in self.variables:
            lv, hv = self.lo[v], self.hi[v]
            if lv is not None and hv is not None and lv == hv:
                out.append(f"{v} == {_frac_to_json(lv)}")
            else:
                if lv is not None:
                    out.append(f"{v} >= {_frac_to_json(lv)}")
                if hv is not None:
                    out.append(f"{v} <= {_frac_to_json(hv)}")
        return out


# ===========================================================================
# Layer 2: Antoine Miné Octagon Abstract Domain (2n x 2n Exact DBM)
# Convention: v_{2k} = +x_k, v_{2k+1} = -x_k, entry M[i][j] encodes v_j - v_i <= M[i][j].
# ===========================================================================


def _oct_tighten_even(val: Fraction) -> Fraction:
    """Exact floor to largest even integer <= val: 2 * floor(val / 2)."""
    return Fraction(2 * math.floor(val / 2))


def _node_label(variables: tuple[str, ...], idx: int) -> str:
    vn = variables[idx >> 1]
    return f"+{vn}" if (idx & 1) == 0 else f"-{vn}"


def _edge_constraint_str(variables: tuple[str, ...], i: int, j: int, w: Fraction) -> str:
    """Format v_j - v_i <= w in human-readable form."""
    vi = variables[i >> 1]
    vj = variables[j >> 1]
    si = 1 if (i & 1) == 0 else -1
    sj = 1 if (j & 1) == 0 else -1
    # v_j - v_i = sj * vj - si * vi
    expr = AffineExpr({vj: Fraction(sj)}, Fraction(0)) - AffineExpr({vi: Fraction(si)}, Fraction(0))
    return f"{expr.format_str()} <= {_frac_to_json(w)}"


def _bellman_ford_negative_cycle(
    m_raw: list[list[Fraction | None]],
    variables: tuple[str, ...],
) -> dict[str, Any] | None:
    """Extract an exact simple negative cycle from raw coherent DBM edges."""
    dim = len(m_raw)
    edges: list[tuple[int, int, Fraction]] = []
    for i in range(dim):
        row = m_raw[i]
        for j in range(dim):
            w = row[j]
            if w is not None:
                if i == j and w < 0:
                    return {
                        "cycle_nodes": [i, i],
                        "cycle_labels": [_node_label(variables, i), _node_label(variables, i)],
                        "edges": [
                            {
                                "from": i,
                                "to": i,
                                "weight": _frac_to_json(w),
                                "constraint": _edge_constraint_str(variables, i, i, w),
                            }
                        ],
                        "total_weight": _frac_to_json(w),
                        "verified": True,
                    }
                if i != j:
                    edges.append((i, j, w))

    dist: list[Fraction] = [Fraction(0)] * dim
    pred: list[int] = [-1] * dim
    last_relaxed = -1
    for _ in range(dim):
        last_relaxed = -1
        for u, v, w in edges:
            cand = dist[u] + w
            if cand < dist[v]:
                dist[v] = cand
                pred[v] = u
                last_relaxed = v
        if last_relaxed == -1:
            return None

    # Walk back dim steps to enter the cycle deterministically
    cur = last_relaxed
    for _ in range(dim):
        cur = pred[cur]
        if cur == -1:
            return None

    # Collect simple cycle
    cycle_rev: list[int] = [cur]
    nxt = pred[cur]
    guard_steps = 0
    while nxt != cur and guard_steps <= dim + 1:
        cycle_rev.append(nxt)
        nxt = pred[nxt]
        guard_steps += 1
    cycle_rev.append(cur)
    cycle = list(reversed(cycle_rev))

    # Independently verify raw edge weights sum strictly < 0
    total_w = Fraction(0)
    edge_docs: list[dict[str, Any]] = []
    for k in range(len(cycle) - 1):
        u, v = cycle[k], cycle[k + 1]
        w = m_raw[u][v]
        if w is None:
            return None
        total_w += w
        edge_docs.append(
            {
                "from": u,
                "to": v,
                "from_label": _node_label(variables, u),
                "to_label": _node_label(variables, v),
                "weight": _frac_to_json(w),
                "constraint": _edge_constraint_str(variables, u, v, w),
            }
        )
    if total_w >= 0:
        return None
    return {
        "cycle_nodes": cycle,
        "cycle_labels": [_node_label(variables, node) for node in cycle],
        "edges": edge_docs,
        "total_weight": _frac_to_json(total_w),
        "verified": True,
    }


def _shortest_path_edges(
    m_raw: list[list[Fraction | None]],
    src: int,
    dst: int,
    variables: tuple[str, ...],
) -> tuple[Fraction, list[dict[str, Any]]] | None:
    """Compute exact shortest path from src to dst in raw DBM (no negative cycles)."""
    dim = len(m_raw)
    dist: list[Fraction | None] = [None] * dim
    pred: list[int] = [-1] * dim
    dist[src] = Fraction(0)
    edges: list[tuple[int, int, Fraction]] = [
        (i, j, m_raw[i][j])
        for i in range(dim)
        for j in range(dim)
        if i != j and m_raw[i][j] is not None
    ]
    for _ in range(dim - 1):
        changed = False
        for u, v, w in edges:
            du = dist[u]
            if du is None:
                continue
            cand = du + w
            if dist[v] is None or cand < dist[v]:
                dist[v] = cand
                pred[v] = u
                changed = True
        if not changed:
            break
    if dist[dst] is None:
        return None
    nodes_rev: list[int] = [dst]
    cur = dst
    for _ in range(dim + 1):
        if cur == src:
            break
        cur = pred[cur]
        if cur == -1:
            return None
        nodes_rev.append(cur)
    nodes = list(reversed(nodes_rev))
    edge_docs: list[dict[str, Any]] = []
    total = Fraction(0)
    for k in range(len(nodes) - 1):
        u, v = nodes[k], nodes[k + 1]
        w = m_raw[u][v]
        if w is None:
            return None
        total += w
        edge_docs.append(
            {
                "from": u,
                "to": v,
                "from_label": _node_label(variables, u),
                "to_label": _node_label(variables, v),
                "weight": _frac_to_json(w),
                "constraint": _edge_constraint_str(variables, u, v, w),
            }
        )
    return total, edge_docs


class OctagonDomain:
    """Full Antoine Miné Octagon Abstract Domain (±x_i ± x_j <= c over 2n x 2n DBM)."""

    __slots__ = (
        "variables",
        "var_index",
        "dim",
        "domain_mode",
        "is_bottom",
        "is_closed",
        "m",
        "unsat_witness_type",
        "unsat_witness",
    )

    def __init__(
        self,
        variables: tuple[str, ...],
        *,
        domain_mode: str = "integer",
        is_bottom: bool = False,
        m: list[list[Fraction | None]] | None = None,
        is_closed: bool = False,
        unsat_witness_type: str | None = None,
        unsat_witness: dict[str, Any] | None = None,
    ) -> None:
        self.variables = variables
        self.var_index = {v: i for i, v in enumerate(variables)}
        self.dim = 2 * len(variables)
        self.domain_mode = domain_mode
        self.is_bottom = is_bottom
        self.is_closed = is_closed
        self.unsat_witness_type = unsat_witness_type
        self.unsat_witness = unsat_witness
        if is_bottom:
            self.m = []
        elif m is not None:
            self.m = [list(row) for row in m]
        else:
            mat: list[list[Fraction | None]] = [[None] * self.dim for _ in range(self.dim)]
            for i in range(self.dim):
                mat[i][i] = Fraction(0)
            self.m = mat
            self.is_closed = True

    @classmethod
    def top(cls, variables: tuple[str, ...], domain_mode: str = "integer") -> OctagonDomain:
        return cls(variables, domain_mode=domain_mode, is_bottom=False)

    @classmethod
    def bottom(
        cls,
        variables: tuple[str, ...],
        domain_mode: str = "integer",
        *,
        unsat_witness_type: str | None = None,
        unsat_witness: dict[str, Any] | None = None,
    ) -> OctagonDomain:
        return cls(
            variables,
            domain_mode=domain_mode,
            is_bottom=True,
            is_closed=True,
            unsat_witness_type=unsat_witness_type,
            unsat_witness=unsat_witness,
        )

    def copy(self) -> OctagonDomain:
        if self.is_bottom:
            return OctagonDomain.bottom(
                self.variables,
                self.domain_mode,
                unsat_witness_type=self.unsat_witness_type,
                unsat_witness=copy.deepcopy(self.unsat_witness),
            )
        return OctagonDomain(
            self.variables,
            domain_mode=self.domain_mode,
            is_bottom=False,
            m=[list(row) for row in self.m],
            is_closed=self.is_closed,
        )

    def _idx(self, var: str, sign: int) -> int:
        k = self.var_index[var]
        return (2 * k) if sign > 0 else (2 * k + 1)

    def _enforce_coherence(self, mat: list[list[Fraction | None]]) -> None:
        dim = self.dim
        for i in range(dim):
            for j in range(dim):
                ci, cj = j ^ 1, i ^ 1
                a = mat[i][j]
                b = mat[ci][cj]
                best = _b_min(a, b)
                if best is not None and self.domain_mode == "integer":
                    best = Fraction(math.floor(best))
                mat[i][j] = best
                mat[ci][cj] = best

    def close(self, *, extract_witness: bool = False) -> OctagonDomain:
        """Compute Miné strong closure (rational) or tight closure (integer)."""
        if self.is_bottom:
            return self.copy()
        if self.is_closed:
            return self.copy()

        dim = self.dim
        mat = [list(row) for row in self.m]
        self._enforce_coherence(mat)
        raw_snapshot = [list(row) for row in mat] if extract_witness else None

        # Check immediate negative diagonal
        for i in range(dim):
            di = mat[i][i]
            if di is not None and di < 0:
                wit = (
                    _bellman_ford_negative_cycle(raw_snapshot, self.variables)
                    if raw_snapshot is not None
                    else None
                )
                return OctagonDomain.bottom(
                    self.variables,
                    self.domain_mode,
                    unsat_witness_type="negative_cycle",
                    unsat_witness=wit,
                )
            mat[i][i] = Fraction(0)

        # Phase 1: Exact Floyd-Warshall shortest-path closure
        for k in range(dim):
            row_k = mat[k]
            for i in range(dim):
                mik = mat[i][k]
                if mik is None:
                    continue
                row_i = mat[i]
                for j in range(dim):
                    mkj = row_k[j]
                    if mkj is None:
                        continue
                    cand = mik + mkj
                    cur = row_i[j]
                    if cur is None or cand < cur:
                        row_i[j] = cand
            # Early negative-cycle detection
            for i in range(dim):
                di = mat[i][i]
                if di is not None and di < 0:
                    wit = (
                        _bellman_ford_negative_cycle(raw_snapshot, self.variables)
                        if raw_snapshot is not None
                        else None
                    )
                    return OctagonDomain.bottom(
                        self.variables,
                        self.domain_mode,
                        unsat_witness_type="negative_cycle",
                        unsat_witness=wit,
                    )

        for i in range(dim):
            mat[i][i] = Fraction(0)

        # Phase 2: Integer even-bound tightening (Bagnara-Hill-Zaffanella / Miné tight closure)
        if self.domain_mode == "integer":
            for i in range(dim):
                bi = mat[i][i ^ 1]
                if bi is not None:
                    mat[i][i ^ 1] = _oct_tighten_even(bi)
            for k in range(len(self.variables)):
                e_lo = mat[2 * k][2 * k + 1]  # -2 x_k <= e_lo
                e_hi = mat[2 * k + 1][2 * k]  # +2 x_k <= e_hi
                if e_lo is not None and e_hi is not None and (e_lo + e_hi) < 0:
                    wit_int: dict[str, Any] | None = None
                    if raw_snapshot is not None:
                        p_lo = _shortest_path_edges(raw_snapshot, 2 * k, 2 * k + 1, self.variables)
                        p_hi = _shortest_path_edges(raw_snapshot, 2 * k + 1, 2 * k, self.variables)
                        if p_lo is not None and p_hi is not None:
                            w_lo, edges_lo = p_lo
                            w_hi, edges_hi = p_hi
                            t_lo = math.floor(w_lo / 2)
                            t_hi = math.floor(w_hi / 2)
                            wit_int = {
                                "variable": self.variables[k],
                                "neg_2x_raw_bound": _frac_to_json(w_lo),
                                "pos_2x_raw_bound": _frac_to_json(w_hi),
                                "neg_x_tightened_bound": int(t_lo),
                                "pos_x_tightened_bound": int(t_hi),
                                "tightened_sum": int(t_lo + t_hi),
                                "neg_2x_path": edges_lo,
                                "pos_2x_path": edges_hi,
                                "verified": bool(t_lo + t_hi < 0),
                            }
                    return OctagonDomain.bottom(
                        self.variables,
                        self.domain_mode,
                        unsat_witness_type="integer_odd_bound_tightening",
                        unsat_witness=wit_int,
                    )

        # Phase 3: Antoine Miné Strengthening: m[i,j] = min(m[i,j], (m[i, i^1] + m[j^1, j]) / 2)
        for i in range(dim):
            mi_bar = mat[i][i ^ 1]
            if mi_bar is None:
                continue
            row_i = mat[i]
            for j in range(dim):
                mj_bar = mat[j ^ 1][j]
                if mj_bar is None:
                    continue
                cand = (mi_bar + mj_bar) / 2
                cur = row_i[j]
                if cur is None or cand < cur:
                    row_i[j] = cand

        for i in range(dim):
            mat[i][i] = Fraction(0)

        return OctagonDomain(
            self.variables,
            domain_mode=self.domain_mode,
            is_bottom=False,
            m=mat,
            is_closed=True,
        )

    def check_closure_properties(self) -> dict[str, bool]:
        """Independently verify coherence, triangle inequality, strengthening, and idempotence."""
        if self.is_bottom:
            return {
                "coherent": True,
                "triangle_closed": True,
                "strengthening_closed": True,
                "idempotent": True,
            }
        dim = self.dim
        mat = self.m
        coherent = True
        for i in range(dim):
            for j in range(dim):
                if mat[i][j] != mat[j ^ 1][i ^ 1]:
                    coherent = False
                    break
            if not coherent:
                break

        triangle = True
        for i in range(dim):
            if mat[i][i] != 0:
                triangle = False
                break
            for k in range(dim):
                mik = mat[i][k]
                if mik is None:
                    continue
                for j in range(dim):
                    mkj = mat[k][j]
                    if mkj is None:
                        continue
                    mij = mat[i][j]
                    if mij is None or mij > mik + mkj:
                        triangle = False
                        break
                if not triangle:
                    break
            if not triangle:
                break

        strengthened = True
        for i in range(dim):
            mi_bar = mat[i][i ^ 1]
            if mi_bar is None:
                continue
            if self.domain_mode == "integer" and (mi_bar.denominator != 1 or (int(mi_bar) & 1) != 0):
                strengthened = False
                break
            for j in range(dim):
                mj_bar = mat[j ^ 1][j]
                if mj_bar is None:
                    continue
                mij = mat[i][j]
                if mij is None or mij > (mi_bar + mj_bar) / 2:
                    strengthened = False
                    break
            if not strengthened:
                break

        # Re-close from scratch (forcing is_closed=False) to verify idempotence
        unclosed_clone = OctagonDomain(
            self.variables,
            domain_mode=self.domain_mode,
            is_bottom=False,
            m=[list(r) for r in self.m],
            is_closed=False,
        )
        reclosed = unclosed_clone.close()
        idempotent = (not reclosed.is_bottom) and (reclosed.m == self.m)
        return {
            "coherent": coherent,
            "triangle_closed": triangle,
            "strengthening_closed": strengthened,
            "idempotent": idempotent,
        }

    def add_oct_edge(self, i: int, j: int, bound: Fraction) -> OctagonDomain:
        """Add constraint v_j - v_i <= bound (and coherent twin) without closing yet."""
        if self.is_bottom:
            return self.copy()
        res = self.copy()
        b = Fraction(math.floor(bound)) if self.domain_mode == "integer" else bound
        res.m[i][j] = _b_min(res.m[i][j], b)
        res.m[j ^ 1][i ^ 1] = _b_min(res.m[j ^ 1][i ^ 1], b)
        res.is_closed = False
        return res

    def _add_oct_le_inplace(self, terms: Mapping[str, Fraction], rhs: Fraction) -> bool:
        """If terms <= rhs is octagonal (0, 1, or 2 vars with equal |coef|), apply in place.

        Returns True if handled natively as an octagonal edge, False if general affine.
        """
        if not terms:
            if Fraction(0) > rhs:
                self.is_bottom = True
                self.m = []
                self.unsat_witness_type = "trivial_contradiction"
                self.unsat_witness = {
                    "constraint": f"0 <= {_frac_to_json(rhs)}",
                    "verified": True,
                }
            return True
        items = list(terms.items())
        if len(items) == 1:
            (v, c) = items[0]
            mag = abs(c)
            sgn = 1 if c > 0 else -1
            # sgn * v <= rhs / mag => 2 * (sgn * v) <= 2 * rhs / mag
            bound = (Fraction(2) * rhs) / mag
            if self.domain_mode == "integer":
                bound = _oct_tighten_even(bound)
            i = self._idx(v, -sgn)
            j = self._idx(v, sgn)
            self.m[i][j] = _b_min(self.m[i][j], bound)
            self.is_closed = False
            return True
        if len(items) == 2:
            (v1, c1), (v2, c2) = items
            if abs(c1) == abs(c2):
                mag = abs(c1)
                s1 = 1 if c1 > 0 else -1
                s2 = 1 if c2 > 0 else -1
                bound = rhs / mag
                if self.domain_mode == "integer":
                    bound = Fraction(math.floor(bound))
                # s1 * v1 + s2 * v2 <= bound  <=>  (s2 * v2) - (-s1 * v1) <= bound
                i = self._idx(v1, -s1)
                j = self._idx(v2, s2)
                self.m[i][j] = _b_min(self.m[i][j], bound)
                self.m[j ^ 1][i ^ 1] = _b_min(self.m[j ^ 1][i ^ 1], bound)
                self.is_closed = False
                return True
        return False

    def is_le(self, other: OctagonDomain) -> bool:
        """Exact semantic inclusion check: gamma(self) <= gamma(other) iff self* <= other."""
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        s_closed = self.close()
        if s_closed.is_bottom:
            return True
        for i in range(self.dim):
            for j in range(self.dim):
                ob = other.m[i][j]
                if ob is None:
                    continue
                sb = s_closed.m[i][j]
                if sb is None or sb > ob:
                    return False
        return True

    def equals(self, other: OctagonDomain) -> bool:
        return self.is_le(other) and other.is_le(self)

    def join(self, other: OctagonDomain) -> OctagonDomain:
        """Exact least upper bound on strongly/tightly closed octagons: pointwise max."""
        if self.is_bottom:
            return other.close()
        if other.is_bottom:
            return self.close()
        a = self.close()
        b = other.close()
        if a.is_bottom:
            return b
        if b.is_bottom:
            return a
        dim = self.dim
        mat = [[_b_max(a.m[i][j], b.m[i][j]) for j in range(dim)] for i in range(dim)]
        return OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=True)

    def meet(self, other: OctagonDomain, *, extract_witness: bool = False) -> OctagonDomain:
        """Exact greatest lower bound: pointwise min followed by closure."""
        if self.is_bottom or other.is_bottom:
            return OctagonDomain.bottom(self.variables, self.domain_mode)
        dim = self.dim
        mat = [[_b_min(self.m[i][j], other.m[i][j]) for j in range(dim)] for i in range(dim)]
        return OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=False).close(
            extract_witness=extract_witness
        )

    def widen(self, other: OctagonDomain, thresholds: Sequence[Fraction] = ()) -> OctagonDomain:
        """Antoine Miné Octagon widening (returns UNCLOSED DBM to guarantee strict termination!)."""
        if self.is_bottom:
            return other.close()
        if other.is_bottom:
            return self.copy()
        b = other.close()
        if b.is_bottom:
            return self.copy()
        dim = self.dim
        ts_single = sorted(set(thresholds))
        ts_double = sorted(set(t * 2 for t in ts_single))
        mat: list[list[Fraction | None]] = [[None] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                if i == j:
                    mat[i][j] = Fraction(0)
                    continue
                aij = self.m[i][j]
                bij = b.m[i][j]
                if aij is None:
                    mat[i][j] = None
                elif bij is None or bij > aij:
                    cand: Fraction | None = None
                    tlist = ts_double if (j == (i ^ 1)) else ts_single
                    if bij is not None and tlist:
                        above = [t for t in tlist if t >= bij]
                        if above:
                            cand = above[0]
                    mat[i][j] = cand
                else:
                    mat[i][j] = aij
        return OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=False)

    def narrow(self, other: OctagonDomain) -> OctagonDomain:
        """Cousot/Miné narrowing: tighten +inf bounds (and shrink toward other) then close."""
        if self.is_bottom or other.is_bottom:
            return OctagonDomain.bottom(self.variables, self.domain_mode)
        a = self.close()
        b = other.close()
        if a.is_bottom or b.is_bottom:
            return OctagonDomain.bottom(self.variables, self.domain_mode)
        dim = self.dim
        mat: list[list[Fraction | None]] = [[None] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                aij = a.m[i][j]
                bij = b.m[i][j]
                if aij is None:
                    mat[i][j] = bij
                elif bij is not None and bij < aij:
                    mat[i][j] = bij
                else:
                    mat[i][j] = aij
        return OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=False).close()

    def forget(self, var: str) -> OctagonDomain:
        """Exact octagonal projection eliminating all constraints involving `var`."""
        if self.is_bottom:
            return self.copy()
        closed = self.close()
        if closed.is_bottom:
            return closed
        k = self.var_index[var]
        p0, p1 = 2 * k, 2 * k + 1
        mat = [list(row) for row in closed.m]
        for idx in range(self.dim):
            mat[p0][idx] = None
            mat[p1][idx] = None
            mat[idx][p0] = None
            mat[idx][p1] = None
        mat[p0][p0] = Fraction(0)
        mat[p1][p1] = Fraction(0)
        return OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=True)

    def _unary_bounds(self, var: str) -> tuple[Fraction | None, Fraction | None]:
        """Return (lo, hi) for `var` on an ALREADY CLOSED octagon."""
        k = self.var_index[var]
        e_lo = self.m[2 * k][2 * k + 1]  # -2x <= e_lo => x >= -e_lo / 2
        e_hi = self.m[2 * k + 1][2 * k]  # +2x <= e_hi => x <= e_hi / 2
        lo = None if e_lo is None else (-e_lo / 2)
        hi = None if e_hi is None else (e_hi / 2)
        return lo, hi

    def eval_expr_upper(self, expr: AffineExpr) -> Fraction | None:
        """Compute tight, 100% sound upper bound of `expr` over closed octagon."""
        if self.is_bottom:
            raise AbstractInterpError("Cannot evaluate expression on bottom octagon.")
        closed = self.close() if not self.is_closed else self
        if not expr.terms:
            return expr.const

        # Candidate 1: pure intervalization (unary bounds)
        ub_int: Fraction | None = expr.const
        for v, c in expr.terms.items():
            lo, hi = closed._unary_bounds(v)
            if c > 0:
                ub_int = None if (ub_int is None or hi is None) else (ub_int + c * hi)
            else:
                ub_int = None if (ub_int is None or lo is None) else (ub_int + c * lo)

        if len(expr.terms) == 1:
            return ub_int

        # Exact 2-variable octagonal term check
        if len(expr.terms) == 2:
            items = list(expr.terms.items())
            (v1, c1), (v2, c2) = items
            if abs(c1) == abs(c2):
                s1 = 1 if c1 > 0 else -1
                s2 = 1 if c2 > 0 else -1
                oct_b = closed.m[closed._idx(v1, -s1)][closed._idx(v2, s2)]
                ub_oct = None if oct_b is None else (expr.const + abs(c1) * oct_b)
                return _b_min(ub_int, ub_oct)

        # Candidate 2: greedy octagonal pair decomposition (exact sum of valid DBM edges!)
        rem = dict(expr.terms)
        acc: Fraction | None = expr.const
        # Prefer pairing terms that yield finite octagonal bounds, especially cancelling unbounded vars
        while True:
            keys = sorted(k for k, v in rem.items() if v != 0)
            if len(keys) < 2:
                break
            best_pair: tuple[str, str, Fraction, Fraction] | None = None
            best_score: tuple[int, Fraction] | None = None
            for a_idx in range(len(keys)):
                v1 = keys[a_idx]
                c1 = rem[v1]
                s1 = 1 if c1 > 0 else -1
                u1_lo, u1_hi = closed._unary_bounds(v1)
                u1_inf = (u1_hi is None) if s1 > 0 else (u1_lo is None)
                for b_idx in range(a_idx + 1, len(keys)):
                    v2 = keys[b_idx]
                    c2 = rem[v2]
                    s2 = 1 if c2 > 0 else -1
                    oct_b = closed.m[closed._idx(v1, -s1)][closed._idx(v2, s2)]
                    if oct_b is None:
                        continue
                    u2_lo, u2_hi = closed._unary_bounds(v2)
                    u2_inf = (u2_hi is None) if s2 > 0 else (u2_lo is None)
                    k_mag = min(abs(c1), abs(c2))
                    if u1_inf or u2_inf:
                        # Huge priority: eliminates at least one unbounded term!
                        priority = 0 if (u1_inf and u2_inf) else 1
                        score = (priority, oct_b)
                    else:
                        u1_b = u1_hi if s1 > 0 else (-u1_lo)  # type: ignore[operator]
                        u2_b = u2_hi if s2 > 0 else (-u2_lo)  # type: ignore[operator]
                        gain = oct_b - (u1_b + u2_b)  # negative means strict tightening!
                        if gain >= 0:
                            continue
                        score = (2, gain)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_pair = (v1, v2, k_mag, oct_b)
            if best_pair is None:
                break
            v1, v2, k_mag, oct_b = best_pair
            s1 = 1 if rem[v1] > 0 else -1
            s2 = 1 if rem[v2] > 0 else -1
            acc = None if acc is None else (acc + k_mag * oct_b)
            rem[v1] -= s1 * k_mag
            rem[v2] -= s2 * k_mag
            if rem[v1] == 0:
                del rem[v1]
            if rem[v2] == 0:
                del rem[v2]

        # Bound any leftover singletons via unary bounds
        for v, c in rem.items():
            if c == 0:
                continue
            lo, hi = closed._unary_bounds(v)
            if c > 0:
                acc = None if (acc is None or hi is None) else (acc + c * hi)
            else:
                acc = None if (acc is None or lo is None) else (acc + c * lo)

        return _b_min(ub_int, acc)

    def eval_expr_range(self, expr: AffineExpr) -> tuple[Fraction | None, Fraction | None]:
        """Return sound (lo, hi) bounds of `expr` over closed octagon."""
        hi = self.eval_expr_upper(expr)
        neg_hi = self.eval_expr_upper(-expr)
        lo = None if neg_hi is None else (-neg_hi)
        return lo, hi

    def assign(self, var: str, expr: AffineExpr) -> OctagonDomain:
        """Sound (and exact for all octagonal forms) assignment `var := expr`."""
        if self.is_bottom:
            return self.copy()
        closed = self.close()
        if closed.is_bottom:
            return closed
        k = self.var_index[var]
        p0, p1 = 2 * k, 2 * k + 1
        terms = expr.terms
        c0 = expr.const

        # Case A: Constant assignment `x_k := c0`
        if not terms:
            res = closed.forget(var)
            b_hi = Fraction(2) * c0
            b_lo = Fraction(-2) * c0
            res.m[p1][p0] = b_hi
            res.m[p0][p1] = b_lo
            res.is_closed = False
            return res.close()

        # Case B: Exact invertible self-shift `x_k := x_k + c0`
        if len(terms) == 1 and var in terms and terms[var] == 1:
            mat = [list(row) for row in closed.m]
            for j in range(self.dim):
                if j in (p0, p1):
                    continue
                if mat[p0][j] is not None:
                    mat[p0][j] = mat[p0][j] - c0
                if mat[j][p0] is not None:
                    mat[j][p0] = mat[j][p0] + c0
                if mat[p1][j] is not None:
                    mat[p1][j] = mat[p1][j] + c0
                if mat[j][p1] is not None:
                    mat[j][p1] = mat[j][p1] - c0
            if mat[p1][p0] is not None:
                mat[p1][p0] = mat[p1][p0] + Fraction(2) * c0
            if mat[p0][p1] is not None:
                mat[p0][p1] = mat[p0][p1] - Fraction(2) * c0
            return OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=False).close()

        # Case C: Exact invertible self-negation `x_k := -x_k + c0`
        if len(terms) == 1 and var in terms and terms[var] == -1:
            mat = [list(row) for row in closed.m]
            # Swap rows p0 <-> p1, then cols p0 <-> p1
            mat[p0], mat[p1] = mat[p1], mat[p0]
            for row in mat:
                row[p0], row[p1] = row[p1], row[p0]
            negated = OctagonDomain(self.variables, domain_mode=self.domain_mode, m=mat, is_closed=True)
            if c0 == 0:
                return negated
            return negated.assign(var, AffineExpr({var: Fraction(1)}, c0))

        # Case D: Exact copy/neg-copy of another variable `x_k := ±x_m + c0` (m != k)
        if len(terms) == 1 and var not in terms:
            (other_v, coef) = next(iter(terms.items()))
            if coef in (Fraction(1), Fraction(-1)):
                res = closed.forget(var)
                sgn = 1 if coef == 1 else -1
                # x_k - sgn*x_m <= c0  AND  sgn*x_m - x_k <= -c0
                om_pos = self._idx(other_v, sgn)
                om_neg = self._idx(other_v, -sgn)
                res = res.add_oct_edge(om_pos, p0, c0)   # +x_k - (sgn*x_m) <= c0
                res = res.add_oct_edge(p0, om_pos, -c0)  # (sgn*x_m) - +x_k <= -c0
                # Also coherent twin is added automatically by add_oct_edge!
                _ = om_neg
                return res.close()

        # Case E: General affine assignment `x_k := e(x)` using exact relational projection!
        # Compute unary bounds of e(x) and pairwise relational bounds between e(x) and all x_r (r != k)
        # on the PRE-assignment closed octagon, then overwrite x_k!
        # In integer mode, if e(x) has fractional coefficients, floor(e) satisfies e - 1 < floor(e) <= e.
        has_frac_in_int = self.domain_mode == "integer" and (
            expr.const.denominator != 1 or any(c.denominator != 1 for c in expr.terms.values())
        )
        floor_slack = Fraction(1) if has_frac_in_int else Fraction(0)
        u_hi = closed.eval_expr_upper(expr)
        u_lo_neg = closed.eval_expr_upper(-expr)
        rel_bounds: list[tuple[int, int, Fraction]] = []
        if u_hi is not None:
            rel_bounds.append((p1, p0, Fraction(2) * u_hi))
        if u_lo_neg is not None:
            rel_bounds.append((p0, p1, Fraction(2) * (u_lo_neg + floor_slack)))
        for r_var in self.variables:
            if r_var == var:
                continue
            r_expr = AffineExpr({r_var: Fraction(1)}, Fraction(0))
            r0 = self._idx(r_var, 1)
            r1 = self._idx(r_var, -1)
            # x_new - x_r <= ub(e - r)  => M[r0, p0]
            b1 = closed.eval_expr_upper(expr - r_expr)
            if b1 is not None:
                rel_bounds.append((r0, p0, b1))
            # x_r - x_new <= ub(r - e) + floor_slack => M[p0, r0]
            b2 = closed.eval_expr_upper(r_expr - expr)
            if b2 is not None:
                rel_bounds.append((p0, r0, b2 + floor_slack))
            # x_new + x_r <= ub(e + r)  => M[r1, p0]
            b3 = closed.eval_expr_upper(expr + r_expr)
            if b3 is not None:
                rel_bounds.append((r1, p0, b3))
            # -x_new - x_r <= ub(-e - r) + floor_slack => M[r0, p1]
            b4 = closed.eval_expr_upper(-expr - r_expr)
            if b4 is not None:
                rel_bounds.append((r0, p1, b4 + floor_slack))

        res = closed.forget(var)
        for ii, jj, bv in rel_bounds:
            res = res.add_oct_edge(ii, jj, bv)
        return res.close()

    def assign_interval(self, var: str, lo: Fraction | None, hi: Fraction | None) -> OctagonDomain:
        if self.is_bottom:
            return self.copy()
        res = self.close().forget(var)
        k = self.var_index[var]
        p0, p1 = 2 * k, 2 * k + 1
        if hi is not None:
            res = res.add_oct_edge(p1, p0, Fraction(2) * hi)
        if lo is not None:
            res = res.add_oct_edge(p0, p1, Fraction(-2) * lo)
        return res.close()

    def guard(self, constraint: AffineConstraint, *, extract_witness: bool = False) -> OctagonDomain:
        if self.is_bottom:
            return self.copy()
        if constraint.op == "!=":
            left = self.guard(AffineConstraint(constraint.lhs, "<", constraint.rhs))
            right = self.guard(AffineConstraint(constraint.lhs, ">", constraint.rhs))
            return left.join(right)

        cur = self.copy()
        for terms, rhs in _expand_constraint_to_le(constraint, self.domain_mode):
            if cur._add_oct_le_inplace(terms, rhs):
                if cur.is_bottom:
                    return cur
            else:
                # General multi-variable affine guard: sound octagon linearization tightening!
                cur = cur.close(extract_witness=extract_witness)
                if cur.is_bottom:
                    return cur
                expr = AffineExpr(terms, Fraction(0))
                emin, _ = cur.eval_expr_range(expr)
                if emin is not None and emin > rhs:
                    return OctagonDomain.bottom(
                        self.variables,
                        self.domain_mode,
                        unsat_witness_type="trivial_contradiction",
                        unsat_witness={"constraint": constraint.format_str(), "verified": True},
                    )
                # Tighten each variable unary bound: a_v * v <= rhs - min(expr - a_v * v)
                for v, c in terms.items():
                    rem_expr = expr - AffineExpr({v: c}, Fraction(0))
                    rem_lo, _ = cur.eval_expr_range(rem_expr)
                    if rem_lo is not None:
                        cur._add_oct_le_inplace({v: c}, rhs - rem_lo)
                # Tighten equal-magnitude variable pairs: a_u * u + a_v * v <= rhs - min(rest)
                t_items = list(terms.items())
                for a_i in range(len(t_items)):
                    v1, c1 = t_items[a_i]
                    for b_i in range(a_i + 1, len(t_items)):
                        v2, c2 = t_items[b_i]
                        if abs(c1) == abs(c2):
                            rem_expr = expr - AffineExpr({v1: c1, v2: c2}, Fraction(0))
                            rem_lo, _ = cur.eval_expr_range(rem_expr)
                            if rem_lo is not None:
                                cur._add_oct_le_inplace({v1: c1, v2: c2}, rhs - rem_lo)
        return cur.close(extract_witness=extract_witness)

    def guard_all(
        self, constraints: Sequence[AffineConstraint], *, extract_witness: bool = False
    ) -> OctagonDomain:
        cur = self.copy()
        deferred_general: list[tuple[dict[str, Fraction], Fraction, str]] = []
        for c in constraints:
            if c.op == "!=":
                cur = cur.close(extract_witness=extract_witness)
                cur = cur.guard(c, extract_witness=extract_witness)
                if cur.is_bottom:
                    return cur
                continue
            for terms, rhs in _expand_constraint_to_le(c, self.domain_mode):
                if not cur._add_oct_le_inplace(terms, rhs):
                    deferred_general.append((terms, rhs, c.format_str()))
                if cur.is_bottom:
                    return cur
        cur = cur.close(extract_witness=extract_witness)
        if cur.is_bottom:
            return cur
        for terms, rhs, c_str in deferred_general:
            cur = cur.guard(AffineConstraint(AffineExpr(terms, Fraction(0)), "<=", AffineExpr({}, rhs)))
            if cur.is_bottom:
                return cur
        return cur

    def implies(self, constraint: AffineConstraint) -> bool:
        if self.is_bottom:
            return True
        closed = self.close()
        if closed.is_bottom:
            return True
        if constraint.op == "!=":
            # Entailed iff intersecting with (lhs == rhs) yields bottom!
            eq_c = AffineConstraint(constraint.lhs, "==", constraint.rhs)
            return closed.guard(eq_c).is_bottom
        diff = constraint.lhs - constraint.rhs
        dlo, dhi = closed.eval_expr_range(diff)
        if constraint.op == "<=":
            return dhi is not None and dhi <= 0
        if constraint.op == "<":
            return dhi is not None and dhi < 0
        if constraint.op == ">=":
            return dlo is not None and dlo >= 0
        if constraint.op == ">":
            return dlo is not None and dlo > 0
        # ==
        return dlo is not None and dhi is not None and dlo == 0 and dhi == 0

    def extract_sat_witness(self) -> dict[str, Fraction] | None:
        """Constructively extract an exact satisfying point x* in Q^n (or Z^n) by sequential projection."""
        closed = self.close()
        if closed.is_bottom:
            return None
        work = closed.copy()
        point: dict[str, Fraction] = {}
        for v in self.variables:
            lo, hi = work._unary_bounds(v)
            if lo is not None and hi is not None:
                if lo > hi:
                    return None
                if lo <= 0 <= hi:
                    val = Fraction(0)
                elif self.domain_mode == "integer":
                    val = Fraction((int(lo) + int(hi)) // 2)
                else:
                    val = (lo + hi) / 2
            elif lo is not None:
                val = Fraction(0) if lo <= 0 else lo
            elif hi is not None:
                val = Fraction(0) if hi >= 0 else hi
            else:
                val = Fraction(0)
            point[v] = val
            k = self.var_index[v]
            work = work.add_oct_edge(2 * k + 1, 2 * k, Fraction(2) * val)
            work = work.add_oct_edge(2 * k, 2 * k + 1, Fraction(-2) * val)
            work = work.close()
            if work.is_bottom:
                return None
        return point

    def contains_point(self, point: Mapping[str, Fraction | int]) -> bool:
        if self.is_bottom:
            return False
        vals: list[Fraction] = []
        for v in self.variables:
            pv = Fraction(point[v])
            vals.append(pv)
            vals.append(-pv)
        for i in range(self.dim):
            vi = vals[i]
            row = self.m[i]
            for j in range(self.dim):
                b = row[j]
                if b is not None and (vals[j] - vi) > b:
                    return False
        return True

    def to_interval_domain(self) -> IntervalDomain:
        if self.is_bottom:
            return IntervalDomain.bottom(self.variables, self.domain_mode)
        closed = self.close()
        if closed.is_bottom:
            return IntervalDomain.bottom(self.variables, self.domain_mode)
        lo_map: dict[str, Fraction | None] = {}
        hi_map: dict[str, Fraction | None] = {}
        for v in self.variables:
            lv, hv = closed._unary_bounds(v)
            lo_map[v] = lv
            hi_map[v] = hv
        return IntervalDomain(self.variables, domain_mode=self.domain_mode, lo=lo_map, hi=hi_map)

    def to_intervals_dict(self) -> dict[str, dict[str, int | str]]:
        return self.to_interval_domain().to_intervals_dict()

    def to_dbm_json(self) -> list[list[int | str]]:
        if self.is_bottom:
            return []
        return [[_frac_to_json(cell) for cell in row] for row in self.m]

    def canonical_constraints(self) -> list[str]:
        if self.is_bottom:
            return ["false (BOTTOM)"]
        closed = self.close()
        if closed.is_bottom:
            return ["false (BOTTOM)"]
        out: list[str] = []
        n = len(self.variables)
        # 1. Unary bounds
        for k in range(n):
            v = self.variables[k]
            lo, hi = closed._unary_bounds(v)
            if lo is not None and hi is not None and lo == hi:
                out.append(f"{v} == {_frac_to_json(lo)}")
            else:
                if lo is not None:
                    out.append(f"{v} >= {_frac_to_json(lo)}")
                if hi is not None:
                    out.append(f"{v} <= {_frac_to_json(hi)}")
        # 2. Non-redundant binary octagonal relations (strictly tighter than unary sum!)
        for a in range(n):
            va = self.variables[a]
            alo, ahi = closed._unary_bounds(va)
            for b in range(a + 1, n):
                vb = self.variables[b]
                blo, bhi = closed._unary_bounds(vb)
                # Difference: va - vb <= M[2b, 2a] and vb - va <= M[2a, 2b]
                u_ab = closed.m[2 * b][2 * a]
                u_ba = closed.m[2 * a][2 * b]
                imp_ab = None if (ahi is None or blo is None) else (ahi - blo)
                imp_ba = None if (bhi is None or alo is None) else (bhi - alo)
                tight_ab = u_ab is not None and (imp_ab is None or u_ab < imp_ab)
                tight_ba = u_ba is not None and (imp_ba is None or u_ba < imp_ba)
                if u_ab is not None and u_ba is not None and u_ab == -u_ba and (tight_ab or tight_ba):
                    out.append(f"{va} - {vb} == {_frac_to_json(u_ab)}")
                else:
                    if tight_ab:
                        out.append(f"{va} - {vb} <= {_frac_to_json(u_ab)}")
                    if tight_ba:
                        out.append(f"{vb} - {va} <= {_frac_to_json(u_ba)}")
                # Sum: va + vb <= M[2a+1, 2b] and -va - vb <= M[2a, 2b+1]
                u_sum = closed.m[2 * a + 1][2 * b]
                u_neg = closed.m[2 * a][2 * b + 1]
                imp_sum = None if (ahi is None or bhi is None) else (ahi + bhi)
                imp_neg = None if (alo is None or blo is None) else (-alo - blo)
                tight_sum = u_sum is not None and (imp_sum is None or u_sum < imp_sum)
                tight_neg = u_neg is not None and (imp_neg is None or u_neg < imp_neg)
                if u_sum is not None and u_neg is not None and u_sum == -u_neg and (tight_sum or tight_neg):
                    out.append(f"{va} + {vb} == {_frac_to_json(u_sum)}")
                else:
                    if tight_sum:
                        out.append(f"{va} + {vb} <= {_frac_to_json(u_sum)}")
                    if tight_neg:
                        out.append(f"{va} + {vb} >= {_frac_to_json(-u_neg)}")
        return out

    def count_strict_relational_constraints(self) -> int:
        if self.is_bottom:
            return 0
        closed = self.close()
        if closed.is_bottom:
            return 0
        cnt = 0
        n = len(self.variables)
        for a in range(n):
            alo, ahi = closed._unary_bounds(self.variables[a])
            for b in range(a + 1, n):
                blo, bhi = closed._unary_bounds(self.variables[b])
                checks = (
                    (closed.m[2 * b][2 * a], None if (ahi is None or blo is None) else (ahi - blo)),
                    (closed.m[2 * a][2 * b], None if (bhi is None or alo is None) else (bhi - alo)),
                    (closed.m[2 * a + 1][2 * b], None if (ahi is None or bhi is None) else (ahi + bhi)),
                    (closed.m[2 * a][2 * b + 1], None if (alo is None or blo is None) else (-alo - blo)),
                )
                for bound, unary_imp in checks:
                    if bound is not None and (unary_imp is None or bound < unary_imp):
                        cnt += 1
        return cnt


# ===========================================================================
# Layer 3: Exact Rational Simplex LP + Fourier-Motzkin Polyhedra & Farkas Witnesses
# ===========================================================================


def _simplex_pivot(
    tab: list[list[Fraction]],
    basis: list[int],
    pivot_row: int,
    pivot_col: int,
) -> None:
    """In-place exact rational Gauss-Jordan Simplex tableau pivot."""
    piv = tab[pivot_row][pivot_col]
    if piv == 0:
        raise AbstractInterpError("Internal Simplex error: zero pivot.")
    inv = Fraction(1) / piv
    prow = tab[pivot_row]
    ncols = len(prow)
    if piv != 1:
        for j in range(ncols):
            if prow[j] != 0:
                prow[j] *= inv
    for r in range(len(tab)):
        if r == pivot_row:
            continue
        row_r = tab[r]
        factor = row_r[pivot_col]
        if factor == 0:
            continue
        for j in range(ncols):
            pj = prow[j]
            if pj != 0:
                row_r[j] -= factor * pj
    basis[pivot_row] = pivot_col


def _run_primal_simplex(
    tab: list[list[Fraction]],
    basis: list[int],
    n_vars: int,
    *,
    max_pivots: int = MAX_SIMPLEX_PIVOTS,
) -> tuple[str, int, int]:
    """Run exact Primal Simplex with Bland's anti-cycling rule on tableau `tab`.

    Tableau convention:
      - Rows 0..m-1: constraints, last column is RHS (>= 0).
      - Row m: objective equation `z + sum(r_j * y_j) = z_0`; optimal when all r_j >= 0.
    Returns (status, pivots_used, unbounded_col) where status in {'OPTIMAL', 'UNBOUNDED'}.
    """
    m = len(basis)
    obj_row = tab[m]
    pivots = 0
    while True:
        # Bland's rule: pick smallest column index with strictly negative reduced cost
        enter = -1
        for j in range(n_vars):
            if obj_row[j] < 0:
                enter = j
                break
        if enter == -1:
            return "OPTIMAL", pivots, -1
        if pivots >= max_pivots:
            raise AbstractInterpError(f"Exact Simplex exceeded MAX_SIMPLEX_PIVOTS ({max_pivots}).")
        # Minimum ratio test with Bland's tie-break (smallest basic variable index)
        leave = -1
        best_ratio: Fraction | None = None
        for r in range(m):
            a_re = tab[r][enter]
            if a_re > 0:
                ratio = tab[r][n_vars] / a_re
                if leave == -1 or best_ratio is None or ratio < best_ratio or (
                    ratio == best_ratio and basis[r] < basis[leave]
                ):
                    best_ratio = ratio
                    leave = r
        if leave == -1:
            return "UNBOUNDED", pivots, enter
        _simplex_pivot(tab, basis, leave, enter)
        pivots += 1


def exact_lp_max(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    c: Sequence[Fraction],
    *,
    max_pivots: int = MAX_SIMPLEX_PIVOTS,
) -> dict[str, Any]:
    """Solve `max c^T x  s.t.  A x <= b, x in Q^n` EXACTLY via Phase-I/II Simplex.

    Returns exact primal/dual certificates:
      - status == "INFEASIBLE": exact Farkas ray `farkas` (>= 0) with `farkas^T A = 0, farkas^T b < 0`
      - status == "OPTIMAL": exact `x` (`A x <= b`), `opt_value = c^T x`, exact dual `farkas` (>= 0)
        with `farkas^T A = c, farkas^T b = opt_value`
      - status == "UNBOUNDED": exact feasible `x` (`A x <= b`) and unbounded ray `ray` (`A ray <= 0, c^T ray > 0`)
    """
    m = len(A)
    n = len(c)
    if m == 0:
        if all(ci == 0 for ci in c):
            return {
                "status": "OPTIMAL",
                "x": [Fraction(0)] * n,
                "opt_value": Fraction(0),
                "farkas": [],
                "pivots": 0,
            }
        ray = [Fraction(1) if ci > 0 else (Fraction(-1) if ci < 0 else Fraction(0)) for ci in c]
        return {
            "status": "UNBOUNDED",
            "x": [Fraction(0)] * n,
            "ray": ray,
            "pivots": 0,
        }

    # Columns: x^+ (0..n-1), x^- (n..2n-1), slacks s (2n..2n+m-1), aux x0 (2n+m)
    col_x0 = 2 * n + m
    n_p1 = 2 * n + m + 1
    tab: list[list[Fraction]] = []
    for i in range(m):
        row = [Fraction(0)] * (n_p1 + 1)
        for j in range(n):
            aij = A[i][j]
            row[j] = aij
            row[n + j] = -aij
        row[2 * n + i] = Fraction(1)
        row[col_x0] = Fraction(-1)
        row[n_p1] = b[i]
        tab.append(row)
    # Phase I objective: max -x0  <=>  z + x0 = 0
    obj_p1 = [Fraction(0)] * (n_p1 + 1)
    obj_p1[col_x0] = Fraction(1)
    tab.append(obj_p1)
    basis = [2 * n + i for i in range(m)]
    pivots_total = 0

    # Check if any b_i < 0; if so, pivot x0 into basis at most negative row
    min_b = min(b)
    if min_b < 0:
        leave = min(range(m), key=lambda i: (b[i], i))
        _simplex_pivot(tab, basis, leave, col_x0)
        pivots_total += 1
        st1, p1, _ = _run_primal_simplex(tab, basis, n_p1, max_pivots=max_pivots)
        pivots_total += p1
        assert st1 == "OPTIMAL"
        z1 = tab[m][n_p1]
        if z1 < 0:
            # Infeasible! Dual multipliers are directly in slack columns 2n..2n+m-1 of obj row!
            lam = [tab[m][2 * n + i] for i in range(m)]
            return {
                "status": "INFEASIBLE",
                "farkas": lam,
                "farkas_rhs": z1,
                "pivots": pivots_total,
            }
        # If x0 is still in basis (at value 0), pivot it out into any non-x0 column
        if col_x0 in basis:
            r_x0 = basis.index(col_x0)
            piv_c = -1
            for j in range(2 * n + m):
                if tab[r_x0][j] != 0:
                    piv_c = j
                    break
            if piv_c == -1:
                raise AbstractInterpError("Simplex Phase-I degenerate basis extraction failure.")
            _simplex_pivot(tab, basis, r_x0, piv_c)
            pivots_total += 1

    # Drop auxiliary column x0 and construct Phase II tableau
    n_p2 = 2 * n + m
    tab2: list[list[Fraction]] = []
    for i in range(m):
        tab2.append(tab[i][:n_p2] + [tab[i][n_p1]])
    # Phase II objective: z - c^T x^+ + c^T x^- = 0
    obj2 = [Fraction(0)] * (n_p2 + 1)
    for j in range(n):
        obj2[j] = -c[j]
        obj2[n + j] = c[j]
    # Eliminate basic variables from obj2
    for r in range(m):
        bv = basis[r]
        coef = obj2[bv]
        if coef != 0:
            prow = tab2[r]
            for j in range(n_p2 + 1):
                if prow[j] != 0:
                    obj2[j] -= coef * prow[j]
    tab2.append(obj2)

    st2, p2, unb_col = _run_primal_simplex(tab2, basis, n_p2, max_pivots=max(1, max_pivots - pivots_total))
    pivots_total += p2

    # Extract current BFS primal point x = x^+ - x^-
    y_bfs = [Fraction(0)] * n_p2
    for r in range(m):
        y_bfs[basis[r]] = tab2[r][n_p2]
    x_bfs = [y_bfs[j] - y_bfs[n + j] for j in range(n)]

    if st2 == "OPTIMAL":
        lam = [tab2[m][2 * n + i] for i in range(m)]
        opt_val = tab2[m][n_p2]
        return {
            "status": "OPTIMAL",
            "x": x_bfs,
            "opt_value": opt_val,
            "farkas": lam,
            "pivots": pivots_total,
        }

    # Unbounded: extract direction ray y_ray (y_ray[unb_col] = 1, y_ray[basis[r]] = -tab2[r][unb_col])
    y_ray = [Fraction(0)] * n_p2
    y_ray[unb_col] = Fraction(1)
    for r in range(m):
        y_ray[basis[r]] = -tab2[r][unb_col]
    x_ray = [y_ray[j] - y_ray[n + j] for j in range(n)]
    return {
        "status": "UNBOUNDED",
        "x": x_bfs,
        "ray": x_ray,
        "pivots": pivots_total,
    }


def _verify_farkas_entailment(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    c: Sequence[Fraction],
    d: Fraction,
    lam: Sequence[Fraction],
) -> bool:
    """Independently machine-check: lam >= 0, lam^T A == c, lam^T b <= d."""
    m = len(A)
    n = len(c)
    if len(lam) != m or len(b) != m:
        return False
    if any(li < 0 for li in lam):
        return False
    for j in range(n):
        lhs_j = sum((lam[i] * A[i][j] for i in range(m)), Fraction(0))
        if lhs_j != c[j]:
            return False
    rhs_val = sum((lam[i] * b[i] for i in range(m)), Fraction(0))
    return rhs_val <= d


def _verify_farkas_unsat(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    lam: Sequence[Fraction],
) -> bool:
    """Independently machine-check: lam >= 0, lam^T A == 0, lam^T b < 0."""
    m = len(A)
    if m == 0 or len(lam) != m or len(b) != m:
        return False
    n = len(A[0])
    if any(li < 0 for li in lam):
        return False
    for j in range(n):
        lhs_j = sum((lam[i] * A[i][j] for i in range(m)), Fraction(0))
        if lhs_j != 0:
            return False
    rhs_val = sum((lam[i] * b[i] for i in range(m)), Fraction(0))
    return rhs_val < 0


def _verify_poly_point(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    x: Sequence[Fraction],
) -> bool:
    for row, bi in zip(A, b):
        if sum((aij * xj for aij, xj in zip(row, x)), Fraction(0)) > bi:
            return False
    return True


def _normalize_ineq_row(
    a: tuple[Fraction, ...],
    b: Fraction,
    farkas: Mapping[int, Fraction],
) -> tuple[tuple[Fraction, ...], Fraction, dict[int, Fraction]]:
    """Normalize a non-zero inequality row by positive scale so parallel directions match."""
    scale = max((abs(v) for v in a), default=Fraction(0))
    if scale == 0:
        return a, b, {k: v for k, v in farkas.items() if v != 0}
    inv = Fraction(1) / scale
    na = tuple(v * inv for v in a)
    nb = b * inv
    nf = {k: v * inv for k, v in farkas.items() if v != 0}
    return na, nb, nf


def _format_poly_row(variables: Sequence[str], a: Sequence[Fraction], b: Fraction) -> str:
    terms = {variables[j]: a[j] for j in range(len(variables)) if a[j] != 0}
    return f"{AffineExpr(terms, Fraction(0)).format_str()} <= {_frac_to_json(b)}"


def fourier_motzkin_eliminate_exact(
    variables: tuple[str, ...],
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    eliminate_vars: Sequence[str],
    *,
    prune_redundant: bool = True,
) -> dict[str, Any]:
    """Exact rational Fraction Fourier-Motzkin variable elimination + LP redundancy pruning."""
    n = len(variables)
    m_orig = len(A)
    var_to_idx = {v: i for i, v in enumerate(variables)}
    elim_indices: list[int] = []
    for ev in eliminate_vars:
        if ev not in var_to_idx:
            raise AbstractInterpError(f"Elimination variable {ev!r} not in declared variables.")
        idx = var_to_idx[ev]
        if idx not in elim_indices:
            elim_indices.append(idx)

    # Represent each row as (a_tuple, b_frac, farkas_dict_from_orig)
    rows: list[tuple[tuple[Fraction, ...], Fraction, dict[int, Fraction]]] = []
    for i in range(m_orig):
        row_a = tuple(A[i])
        row_b = b[i]
        if all(v == 0 for v in row_a):
            if row_b < 0:
                lam_full = [Fraction(1) if r == i else Fraction(0) for r in range(m_orig)]
                return {
                    "satisfiable": False,
                    "unsat_farkas": lam_full,
                    "unsat_farkas_verified": _verify_farkas_unsat(A, b, lam_full),
                    "kept_vars": [v for idx, v in enumerate(variables) if idx not in elim_indices],
                    "raw_projected_count": 0,
                    "pruned_projected_count": 0,
                    "rows": [],
                    "pruned_witnesses": [],
                }
            continue
        rows.append(_normalize_ineq_row(row_a, row_b, {i: Fraction(1)}))

    # Deduplicate initial parallel rows
    def _dedup_rows(
        cur_rows: list[tuple[tuple[Fraction, ...], Fraction, dict[int, Fraction]]]
    ) -> tuple[list[tuple[tuple[Fraction, ...], Fraction, dict[int, Fraction]]], list[Fraction] | None]:
        best: dict[tuple[Fraction, ...], tuple[Fraction, dict[int, Fraction]]] = {}
        for ra, rb, rf in cur_rows:
            if all(v == 0 for v in ra):
                if rb < 0:
                    lam_full = [rf.get(i, Fraction(0)) for i in range(m_orig)]
                    return [], lam_full
                continue
            na, nb, nf = _normalize_ineq_row(ra, rb, rf)
            prev = best.get(na)
            if prev is None or nb < prev[0]:
                best[na] = (nb, nf)
            # Check opposite direction contradiction: na*x <= nb and (-na)*x <= nb_opp with nb + nb_opp < 0
            neg_a = tuple(-v for v in na)
            opp = best.get(neg_a)
            if opp is not None and (best[na][0] + opp[0]) < 0:
                comb_f: dict[int, Fraction] = dict(best[na][1])
                for k_idx, k_val in opp[1].items():
                    comb_f[k_idx] = comb_f.get(k_idx, Fraction(0)) + k_val
                lam_full = [comb_f.get(i, Fraction(0)) for i in range(m_orig)]
                return [], lam_full
        return [(a_k, v_b, v_f) for a_k, (v_b, v_f) in best.items()], None

    if elim_indices:
        rows, unsat_lam = _dedup_rows(rows)
        if unsat_lam is not None:
            return {
                "satisfiable": False,
                "unsat_farkas": unsat_lam,
                "unsat_farkas_verified": _verify_farkas_unsat(A, b, unsat_lam),
                "kept_vars": [v for idx, v in enumerate(variables) if idx not in elim_indices],
                "raw_projected_count": 0,
                "pruned_projected_count": 0,
                "rows": [],
                "pruned_witnesses": [],
            }

    # Sequential Fourier-Motzkin elimination
    for k in elim_indices:
        pos = [r for r in rows if r[0][k] > 0]
        neg = [r for r in rows if r[0][k] < 0]
        zero = [r for r in rows if r[0][k] == 0]
        if len(zero) + len(pos) * len(neg) > MAX_FM_INEQUALITIES * 4:
            raise AbstractInterpError(
                f"Fourier-Motzkin intermediate product exceeds safety cap ({MAX_FM_INEQUALITIES * 4})."
            )
        nxt: list[tuple[tuple[Fraction, ...], Fraction, dict[int, Fraction]]] = list(zero)
        for pa, pb, pf in pos:
            wp = Fraction(1) / pa[k]
            for na, nb, nf in neg:
                wn = Fraction(1) / (-na[k])
                ca = tuple(wp * pa[j] + wn * na[j] for j in range(n))
                cb = wp * pb + wn * nb
                cf: dict[int, Fraction] = {}
                for r_i, r_v in pf.items():
                    cf[r_i] = cf.get(r_i, Fraction(0)) + wp * r_v
                for r_i, r_v in nf.items():
                    cf[r_i] = cf.get(r_i, Fraction(0)) + wn * r_v
                if all(v == 0 for v in ca):
                    if cb < 0:
                        lam_full = [cf.get(i, Fraction(0)) for i in range(m_orig)]
                        return {
                            "satisfiable": False,
                            "unsat_farkas": lam_full,
                            "unsat_farkas_verified": _verify_farkas_unsat(A, b, lam_full),
                            "kept_vars": [v for idx, v in enumerate(variables) if idx not in elim_indices],
                            "raw_projected_count": 0,
                            "pruned_projected_count": 0,
                            "rows": [],
                            "pruned_witnesses": [],
                        }
                    continue
                nxt.append((ca, cb, cf))
        rows, unsat_lam = _dedup_rows(nxt)
        if unsat_lam is not None:
            return {
                "satisfiable": False,
                "unsat_farkas": unsat_lam,
                "unsat_farkas_verified": _verify_farkas_unsat(A, b, unsat_lam),
                "kept_vars": [v for idx, v in enumerate(variables) if idx not in elim_indices],
                "raw_projected_count": 0,
                "pruned_projected_count": 0,
                "rows": [],
                "pruned_witnesses": [],
            }
        if len(rows) > MAX_FM_INEQUALITIES:
            raise AbstractInterpError(
                f"Fourier-Motzkin projected inequalities exceed MAX_FM_INEQUALITIES ({MAX_FM_INEQUALITIES})."
            )

    kept_indices = [idx for idx in range(n) if idx not in elim_indices]
    kept_vars = [variables[idx] for idx in kept_indices]

    # Project row vectors onto kept variables
    proj_rows: list[tuple[tuple[Fraction, ...], Fraction, dict[int, Fraction]]] = []
    for ra, rb, rf in rows:
        pa = tuple(ra[idx] for idx in kept_indices)
        if all(v == 0 for v in pa):
            if rb < 0:
                lam_full = [rf.get(i, Fraction(0)) for i in range(m_orig)]
                return {
                    "satisfiable": False,
                    "unsat_farkas": lam_full,
                    "unsat_farkas_verified": _verify_farkas_unsat(A, b, lam_full),
                    "kept_vars": kept_vars,
                    "raw_projected_count": 0,
                    "pruned_projected_count": 0,
                    "rows": [],
                    "pruned_witnesses": [],
                }
            continue
        proj_rows.append((pa, rb, rf))

    raw_count = len(proj_rows)

    # Check global feasibility of projected polyhedron via exact Simplex
    if kept_vars and proj_rows:
        A_proj = [list(r[0]) for r in proj_rows]
        b_proj = [r[1] for r in proj_rows]
        lp_feas = exact_lp_max(A_proj, b_proj, [Fraction(0)] * len(kept_vars))
        if lp_feas["status"] == "INFEASIBLE":
            # Lift projected Farkas vector back to original constraints!
            proj_lam = lp_feas["farkas"]
            orig_lam = [Fraction(0)] * m_orig
            for p_i, p_w in enumerate(proj_lam):
                if p_w != 0:
                    for orig_i, orig_w in proj_rows[p_i][2].items():
                        orig_lam[orig_i] += p_w * orig_w
            return {
                "satisfiable": False,
                "unsat_farkas": orig_lam,
                "unsat_farkas_verified": _verify_farkas_unsat(A, b, orig_lam),
                "kept_vars": kept_vars,
                "raw_projected_count": raw_count,
                "pruned_projected_count": 0,
                "rows": [],
                "pruned_witnesses": [],
            }

    # Exact LP redundancy pruning (with per-pruned-row Farkas witness!)
    pruned_witnesses: list[dict[str, Any]] = []
    active = list(proj_rows)
    if prune_redundant and kept_vars and len(active) > 1:
        idx_check = 0
        while idx_check < len(active):
            cand_a, cand_b, _cand_f = active[idx_check]
            others = [active[j] for j in range(len(active)) if j != idx_check]
            A_oth = [list(r[0]) for r in others]
            b_oth = [r[1] for r in others]
            lp_r = exact_lp_max(A_oth, b_oth, list(cand_a))
            if lp_r["status"] == "OPTIMAL" and lp_r["opt_value"] <= cand_b:
                # Strictly redundant! Verify Farkas witness against remaining inequalities!
                lam_red = lp_r["farkas"]
                ver_red = _verify_farkas_entailment(A_oth, b_oth, list(cand_a), cand_b, lam_red)
                pruned_witnesses.append(
                    {
                        "pruned_constraint": _format_poly_row(kept_vars, cand_a, cand_b),
                        "a": [_frac_to_json(v) for v in cand_a],
                        "b": _frac_to_json(cand_b),
                        "implied_upper_bound": _frac_to_json(lp_r["opt_value"]),
                        "farkas_multipliers_on_remaining": [
                            {"remaining_index": j, "multiplier": _frac_to_json(lam_red[j])}
                            for j in range(len(lam_red))
                            if lam_red[j] != 0
                        ],
                        "verified": ver_red,
                    }
                )
                active.pop(idx_check)
            else:
                idx_check += 1

    # Verify every active projected row's Farkas derivation from original (A, b)
    verified_rows: list[dict[str, Any]] = []
    all_prov_ok = True
    for pa, pb, pf in active:
        lam_orig = [pf.get(i, Fraction(0)) for i in range(m_orig)]
        # Full lifted target vector has pa on kept_indices and 0 on elim_indices!
        full_a = [Fraction(0)] * n
        for pos_k, orig_col in enumerate(kept_indices):
            full_a[orig_col] = pa[pos_k]
        prov_ok = _verify_farkas_entailment(A, b, full_a, pb, lam_orig)
        if not prov_ok:
            all_prov_ok = False
        verified_rows.append(
            {
                "constraint": _format_poly_row(kept_vars, pa, pb),
                "a": [_frac_to_json(v) for v in pa],
                "b": _frac_to_json(pb),
                "a_exact": pa,
                "b_exact": pb,
                "farkas_from_original": [
                    {"original_index": i, "multiplier": _frac_to_json(lam_orig[i])}
                    for i in range(m_orig)
                    if lam_orig[i] != 0
                ],
                "provenance_verified": prov_ok,
            }
        )

    return {
        "satisfiable": True,
        "kept_vars": kept_vars,
        "raw_projected_count": raw_count,
        "pruned_projected_count": len(verified_rows),
        "rows": verified_rows,
        "pruned_witnesses": pruned_witnesses,
        "all_provenance_verified": all_prov_ok,
    }


class PolyhedraDomain:
    """Exact Rational Affine Polyhedra Domain (Cousot-Halbwachs 1978) over Q (Fraction).

    Supports general multi-variable linear invariants (e.g. 3-var `i + j == n` for symbolic `n`)
    using exact Fourier-Motzkin projection, Balas convex hull, Simplex entailment, and
    Cousot-Halbwachs widening!
    """

    __slots__ = ("variables", "var_index", "domain_mode", "is_bottom", "A", "b")

    def __init__(
        self,
        variables: tuple[str, ...],
        *,
        domain_mode: str = "integer",
        is_bottom: bool = False,
        A: Sequence[Sequence[Fraction]] = (),
        b: Sequence[Fraction] = (),
    ) -> None:
        self.variables = variables
        self.var_index = {v: i for i, v in enumerate(variables)}
        self.domain_mode = domain_mode
        self.is_bottom = is_bottom
        self.A: list[tuple[Fraction, ...]] = [] if is_bottom else [tuple(r) for r in A]
        self.b: list[Fraction] = [] if is_bottom else list(b)

    @classmethod
    def top(cls, variables: tuple[str, ...], domain_mode: str = "integer") -> PolyhedraDomain:
        return cls(variables, domain_mode=domain_mode, is_bottom=False)

    @classmethod
    def bottom(cls, variables: tuple[str, ...], domain_mode: str = "integer") -> PolyhedraDomain:
        return cls(variables, domain_mode=domain_mode, is_bottom=True)

    def copy(self) -> PolyhedraDomain:
        return PolyhedraDomain(
            self.variables,
            domain_mode=self.domain_mode,
            is_bottom=self.is_bottom,
            A=self.A,
            b=self.b,
        )

    def _prune_and_check(self) -> PolyhedraDomain:
        if self.is_bottom:
            return self.copy()
        if not self.A:
            return self.copy()
        res = fourier_motzkin_eliminate_exact(
            self.variables,
            [list(r) for r in self.A],
            self.b,
            eliminate_vars=(),
            prune_redundant=True,
        )
        if not res["satisfiable"]:
            return PolyhedraDomain.bottom(self.variables, self.domain_mode)
        nA = [r["a_exact"] for r in res["rows"]]
        nb = [r["b_exact"] for r in res["rows"]]
        return PolyhedraDomain(self.variables, domain_mode=self.domain_mode, A=nA, b=nb)

    def implies_le(self, a: Sequence[Fraction], rhs: Fraction) -> bool:
        if self.is_bottom:
            return True
        if all(v == 0 for v in a):
            return Fraction(0) <= rhs
        lp = exact_lp_max([list(r) for r in self.A], self.b, list(a))
        if lp["status"] == "INFEASIBLE":
            return True
        return lp["status"] == "OPTIMAL" and lp["opt_value"] <= rhs

    def is_le(self, other: PolyhedraDomain) -> bool:
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        for oa, ob in zip(other.A, other.b):
            if not self.implies_le(oa, ob):
                return False
        return True

    def equals(self, other: PolyhedraDomain) -> bool:
        return self.is_le(other) and other.is_le(self)

    def guard(self, constraint: AffineConstraint) -> PolyhedraDomain:
        if self.is_bottom:
            return self.copy()
        if constraint.op == "!=":
            left = self.guard(AffineConstraint(constraint.lhs, "<", constraint.rhs))
            right = self.guard(AffineConstraint(constraint.lhs, ">", constraint.rhs))
            return left.join(right)
        n = len(self.variables)
        nA = list(self.A)
        nb = list(self.b)
        for terms, rhs in _expand_constraint_to_le(constraint, self.domain_mode):
            vec = [Fraction(0)] * n
            for v, c in terms.items():
                vec[self.var_index[v]] = c
            nA.append(tuple(vec))
            nb.append(rhs)
        return PolyhedraDomain(self.variables, domain_mode=self.domain_mode, A=nA, b=nb)._prune_and_check()

    def guard_all(self, constraints: Sequence[AffineConstraint]) -> PolyhedraDomain:
        cur = self.copy()
        for c in constraints:
            cur = cur.guard(c)
            if cur.is_bottom:
                return cur
        return cur

    def forget(self, var: str) -> PolyhedraDomain:
        if self.is_bottom or not self.A:
            return self.copy()
        res = fourier_motzkin_eliminate_exact(
            self.variables, [list(r) for r in self.A], self.b, eliminate_vars=[var], prune_redundant=True
        )
        if not res["satisfiable"]:
            return PolyhedraDomain.bottom(self.variables, self.domain_mode)
        k_idx = self.var_index[var]
        kept_indices = [i for i in range(len(self.variables)) if i != k_idx]
        n = len(self.variables)
        nA: list[tuple[Fraction, ...]] = []
        nb: list[Fraction] = []
        for row in res["rows"]:
            vec = [Fraction(0)] * n
            for pos, orig_j in enumerate(kept_indices):
                vec[orig_j] = row["a_exact"][pos]
            nA.append(tuple(vec))
            nb.append(row["b_exact"])
        return PolyhedraDomain(self.variables, domain_mode=self.domain_mode, A=nA, b=nb)

    def assign(self, var: str, expr: AffineExpr) -> PolyhedraDomain:
        if self.is_bottom:
            return self.copy()
        k = self.var_index[var]
        n = len(self.variables)
        # Fast exact invertible substitution when expr = a_k * var + rest (a_k != 0)
        ak = expr.terms.get(var, Fraction(0))
        if ak != 0:
            # var_new = ak * var_old + rest  =>  var_old = (var_new - rest) / ak
            inv_ak = Fraction(1) / ak
            nA: list[tuple[Fraction, ...]] = []
            nb: list[Fraction] = []
            for row_a, row_b in zip(self.A, self.b):
                ck = row_a[k]
                if ck == 0:
                    nA.append(row_a)
                    nb.append(row_b)
                    continue
                new_row = list(row_a)
                new_row[k] = ck * inv_ak
                for ov, oc in expr.terms.items():
                    if ov != var:
                        new_row[self.var_index[ov]] -= ck * inv_ak * oc
                new_b = row_b + ck * inv_ak * expr.const
                nA.append(tuple(new_row))
                nb.append(new_b)
            return PolyhedraDomain(self.variables, domain_mode=self.domain_mode, A=nA, b=nb)._prune_and_check()

        # Non-invertible assignment: forget var, then intersect with var == expr!
        # Since var does not occur in expr, forget(var) is exact before adding var == expr!
        dropped = self.forget(var)
        eq_c = AffineConstraint(AffineExpr({var: Fraction(1)}, Fraction(0)), "==", expr)
        return dropped.guard(eq_c)

    def assign_interval(self, var: str, lo: Fraction | None, hi: Fraction | None) -> PolyhedraDomain:
        if self.is_bottom:
            return self.copy()
        res = self.forget(var)
        if lo is not None:
            res = res.guard(AffineConstraint(AffineExpr({var: Fraction(1)}, Fraction(0)), ">=", AffineExpr({}, lo)))
        if hi is not None:
            res = res.guard(AffineConstraint(AffineExpr({var: Fraction(1)}, Fraction(0)), "<=", AffineExpr({}, hi)))
        return res

    def join(self, other: PolyhedraDomain) -> PolyhedraDomain:
        """Exact rational Convex Hull via Balas lifted projection + Fourier-Motzkin!"""
        if self.is_bottom:
            return other.copy()
        if other.is_bottom:
            return self.copy()
        if self.is_le(other):
            return other.copy()
        if other.is_le(self):
            return self.copy()
        n = len(self.variables)
        # Balas convex hull (homogenized): x = x1 + x2, x2 = x - x1
        # A1 x1 <= s * b1  <=>  A1 x1 - b1 s <= 0
        # A2 (x - x1) <= (1 - s) * b2  <=>  A2 x - A2 x1 + b2 s <= b2
        # 0 <= s <= 1
        ext_vars = tuple(self.variables) + tuple(f"__h1_{i}" for i in range(n)) + ("__h_s",)
        ext_n = 2 * n + 1
        col_s = 2 * n
        ext_A: list[list[Fraction]] = []
        ext_b: list[Fraction] = []
        for ra, rb in zip(self.A, self.b):
            row = [Fraction(0)] * ext_n
            for j in range(n):
                row[n + j] = ra[j]
            row[col_s] = -rb
            ext_A.append(row)
            ext_b.append(Fraction(0))
        for ra, rb in zip(other.A, other.b):
            row = [Fraction(0)] * ext_n
            for j in range(n):
                row[j] = ra[j]
                row[n + j] = -ra[j]
            row[col_s] = rb
            ext_A.append(row)
            ext_b.append(rb)
        # -s <= 0 and s <= 1
        r_s0 = [Fraction(0)] * ext_n
        r_s0[col_s] = Fraction(-1)
        ext_A.append(r_s0)
        ext_b.append(Fraction(0))
        r_s1 = [Fraction(0)] * ext_n
        r_s1[col_s] = Fraction(1)
        ext_A.append(r_s1)
        ext_b.append(Fraction(1))

        elim_list = [f"__h1_{i}" for i in range(n)] + ["__h_s"]
        proj = fourier_motzkin_eliminate_exact(ext_vars, ext_A, ext_b, eliminate_vars=elim_list, prune_redundant=True)
        if not proj["satisfiable"]:
            return PolyhedraDomain.bottom(self.variables, self.domain_mode)
        nA = [r["a_exact"] for r in proj["rows"]]
        nb = [r["b_exact"] for r in proj["rows"]]
        return PolyhedraDomain(self.variables, domain_mode=self.domain_mode, A=nA, b=nb)

    def widen(self, other: PolyhedraDomain, thresholds: Sequence[Fraction] = ()) -> PolyhedraDomain:
        """Cousot-Halbwachs (1978) Standard Polyhedral Widening: keep constraints of self satisfied by other."""
        _ = thresholds
        if self.is_bottom:
            return other.copy()
        if other.is_bottom:
            return self.copy()
        kept_A: list[tuple[Fraction, ...]] = []
        kept_b: list[Fraction] = []
        for sa, sb in zip(self.A, self.b):
            if other.implies_le(sa, sb):
                kept_A.append(sa)
                kept_b.append(sb)
        return PolyhedraDomain(self.variables, domain_mode=self.domain_mode, A=kept_A, b=kept_b)

    def narrow(self, other: PolyhedraDomain) -> PolyhedraDomain:
        if self.is_bottom or other.is_bottom:
            return PolyhedraDomain.bottom(self.variables, self.domain_mode)
        # Meet preserves post-fixed-point under monotone F!
        return PolyhedraDomain(
            self.variables,
            domain_mode=self.domain_mode,
            A=self.A + other.A,
            b=self.b + other.b,
        )._prune_and_check()

    def implies(self, constraint: AffineConstraint) -> bool:
        if self.is_bottom:
            return True
        if constraint.op == "!=":
            eq_c = AffineConstraint(constraint.lhs, "==", constraint.rhs)
            return self.guard(eq_c).is_bottom
        n = len(self.variables)
        for terms, rhs in _expand_constraint_to_le(constraint, self.domain_mode):
            vec = [Fraction(0)] * n
            for v, c in terms.items():
                vec[self.var_index[v]] = c
            if not self.implies_le(vec, rhs):
                return False
        return True

    def contains_point(self, point: Mapping[str, Fraction | int]) -> bool:
        if self.is_bottom:
            return False
        vec = [Fraction(point[v]) for v in self.variables]
        return _verify_poly_point(self.A, self.b, vec)

    def to_intervals_dict(self) -> dict[str, dict[str, int | str]]:
        if self.is_bottom:
            return {}
        n = len(self.variables)
        out: dict[str, dict[str, int | str]] = {}
        A_list = [list(r) for r in self.A]
        for j, v in enumerate(self.variables):
            c_hi = [Fraction(1) if k == j else Fraction(0) for k in range(n)]
            c_lo = [Fraction(-1) if k == j else Fraction(0) for k in range(n)]
            lp_hi = exact_lp_max(A_list, self.b, c_hi)
            lp_lo = exact_lp_max(A_list, self.b, c_lo)
            hi = lp_hi["opt_value"] if lp_hi["status"] == "OPTIMAL" else None
            lo = (-lp_lo["opt_value"]) if lp_lo["status"] == "OPTIMAL" else None
            out[v] = {"lo": _frac_to_json(lo, neg_inf=True), "hi": _frac_to_json(hi, neg_inf=False)}
        return out

    def canonical_constraints(self) -> list[str]:
        if self.is_bottom:
            return ["false (BOTTOM)"]
        if not self.A:
            return ["true (TOP)"]
        # Group exact equalities a^T x <= b and (-a)^T x <= -b nicely
        used: set[int] = set()
        out: list[str] = []
        for i in range(len(self.A)):
            if i in used:
                continue
            ai, bi = self.A[i], self.b[i]
            neg_ai = tuple(-v for v in ai)
            partner = -1
            for j in range(i + 1, len(self.A)):
                if j not in used and self.A[j] == neg_ai and self.b[j] == -bi:
                    partner = j
                    break
            if partner != -1:
                used.add(i)
                used.add(partner)
                # Make first nonzero coefficient positive for readability
                first_nz = next((v for v in ai if v != 0), Fraction(1))
                if first_nz < 0:
                    ai, bi = neg_ai, -bi
                terms = {self.variables[k]: ai[k] for k in range(len(self.variables)) if ai[k] != 0}
                out.append(f"{AffineExpr(terms, Fraction(0)).format_str()} == {_frac_to_json(bi)}")
            else:
                used.add(i)
                out.append(_format_poly_row(self.variables, ai, bi))
        return out


# ===========================================================================
# Layer 4: Structured Imperative AST Validator, Concrete Interpreter & Fixed-Point Analyzer
# ===========================================================================


def _validate_and_normalize_program(raw_prog: Any) -> dict[str, Any]:
    """Strictly validate imperative AST/IR program JSON with hard var/stmt/depth caps."""
    if not isinstance(raw_prog, Mapping):
        raise AbstractInterpError("Field 'program' must be a JSON object.")
    _validate_allowed_keys(
        raw_prog,
        frozenset({"variables", "preconditions", "init", "body", "assertions", "checks", "name"}),
        "program",
    )
    variables = _validate_var_list(raw_prog.get("variables"), MAX_PROGRAM_VARS, "program.variables")
    var_set = set(variables)

    preconditions: list[AffineConstraint] = []
    if "preconditions" in raw_prog and raw_prog["preconditions"] is not None:
        raw_pre = raw_prog["preconditions"]
        if not isinstance(raw_pre, (list, tuple)):
            raise AbstractInterpError("Field 'program.preconditions' must be a list of constraints.")
        if len(raw_pre) > MAX_CONSTRAINTS:
            raise AbstractInterpError("Too many preconditions.")
        for pc in raw_pre:
            preconditions.extend(parse_affine_constraints(pc, var_set))

    stmt_counter = [0]
    loop_counter = [0]
    assert_counter = [0]
    access_counter = [0]
    div_counter = [0]

    def _validate_block(raw_stmts: Any, depth: int, ctx: str) -> list[dict[str, Any]]:
        if depth > MAX_AST_DEPTH:
            raise AbstractInterpError(f"Program AST nesting exceeds MAX_AST_DEPTH ({MAX_AST_DEPTH}).")
        if raw_stmts is None:
            return []
        if not isinstance(raw_stmts, (list, tuple)):
            raise AbstractInterpError(f"{ctx} must be a list of statements.")
        out: list[dict[str, Any]] = []
        for idx, st in enumerate(raw_stmts):
            stmt_counter[0] += 1
            if stmt_counter[0] > MAX_PROGRAM_STMTS:
                raise AbstractInterpError(f"Program statement count exceeds MAX_PROGRAM_STMTS ({MAX_PROGRAM_STMTS}).")
            if not isinstance(st, Mapping):
                raise AbstractInterpError(f"Statement {ctx}[{idx}] must be an object.")
            kind = st.get("stmt", st.get("type", st.get("op")))
            if not isinstance(kind, str) or kind not in VALID_STMT_KINDS:
                raise AbstractInterpError(f"Invalid statement kind {kind!r} (valid: {sorted(VALID_STMT_KINDS)}).")
            if kind == "skip":
                out.append({"stmt": "skip"})
            elif kind == "assign":
                _validate_allowed_keys(st, frozenset({"stmt", "type", "op", "var", "expr", "rhs"}), "assign")
                vn = _validate_var_name(st.get("var"), "assign.var")
                if vn not in var_set:
                    raise AbstractInterpError(f"Assignment target {vn!r} not in declared variables.")
                raw_e = st.get("expr", st.get("rhs"))
                if raw_e is None:
                    raise AbstractInterpError("Statement 'assign' requires 'expr'.")
                ex = parse_affine_expr(raw_e, var_set)
                out.append({"stmt": "assign", "var": vn, "expr": ex, "expr_str": ex.format_str()})
            elif kind == "nondet":
                _validate_allowed_keys(st, frozenset({"stmt", "type", "op", "var", "lo", "hi"}), "nondet")
                vn = _validate_var_name(st.get("var"), "nondet.var")
                if vn not in var_set:
                    raise AbstractInterpError(f"nondet target {vn!r} not in declared variables.")
                lo = _parse_exact_fraction(st.get("lo"), "nondet.lo", allow_inf=True)
                hi = _parse_exact_fraction(st.get("hi"), "nondet.hi", allow_inf=True)
                if lo is not None and hi is not None and lo > hi:
                    raise AbstractInterpError("nondet interval has lo > hi.")
                out.append({"stmt": "nondet", "var": vn, "lo": lo, "hi": hi})
            elif kind == "assume":
                _validate_allowed_keys(st, frozenset({"stmt", "type", "op", "cond"}), "assume")
                cs = parse_affine_constraints(st.get("cond"), var_set)
                out.append({"stmt": "assume", "cond": cs, "cond_str": " && ".join(c.format_str() for c in cs)})
            elif kind == "assert":
                _validate_allowed_keys(st, frozenset({"stmt", "type", "op", "id", "cond"}), "assert")
                assert_counter[0] += 1
                aid = str(st.get("id") or f"assert_{assert_counter[0]}")
                cs = parse_affine_constraints(st.get("cond"), var_set)
                out.append({"stmt": "assert", "id": aid, "cond": cs, "cond_str": " && ".join(c.format_str() for c in cs)})
            elif kind == "if":
                _validate_allowed_keys(st, frozenset({"stmt", "type", "op", "cond", "then", "else"}), "if")
                cs = parse_affine_constraints(st.get("cond"), var_set)
                then_b = _validate_block(st.get("then", []), depth + 1, f"{ctx}[{idx}].then")
                else_b = _validate_block(st.get("else", []), depth + 1, f"{ctx}[{idx}].else")
                out.append(
                    {
                        "stmt": "if",
                        "cond": cs,
                        "cond_str": " && ".join(c.format_str() for c in cs),
                        "then": then_b,
                        "else": else_b,
                    }
                )
            elif kind == "while":
                _validate_allowed_keys(st, frozenset({"stmt", "type", "op", "id", "cond", "body"}), "while")
                loop_counter[0] += 1
                lid = str(st.get("id") or f"loop_{loop_counter[0]}")
                cs = parse_affine_constraints(st.get("cond"), var_set)
                body_b = _validate_block(st.get("body", []), depth + 1, f"{ctx}[{idx}].body")
                out.append(
                    {
                        "stmt": "while",
                        "id": lid,
                        "cond": cs,
                        "cond_str": " && ".join(c.format_str() for c in cs),
                        "body": body_b,
                    }
                )
            elif kind == "array_access":
                _validate_allowed_keys(
                    st, frozenset({"stmt", "type", "op", "id", "array", "index", "length"}), "array_access"
                )
                access_counter[0] += 1
                aid = str(st.get("id") or f"array_access_{access_counter[0]}")
                arr_name = str(st.get("array", "arr"))
                idx_e = parse_affine_expr(st.get("index"), var_set)
                len_e = parse_affine_expr(st.get("length"), var_set)
                out.append(
                    {
                        "stmt": "array_access",
                        "id": aid,
                        "array": arr_name,
                        "index": idx_e,
                        "length": len_e,
                        "index_str": idx_e.format_str(),
                        "length_str": len_e.format_str(),
                    }
                )
            elif kind == "div":
                _validate_allowed_keys(
                    st, frozenset({"stmt", "type", "op", "id", "var", "num", "den"}), "div"
                )
                div_counter[0] += 1
                did = str(st.get("id") or f"div_{div_counter[0]}")
                vn = _validate_var_name(st.get("var"), "div.var") if st.get("var") is not None else None
                if vn is not None and vn not in var_set:
                    raise AbstractInterpError(f"Division target {vn!r} not in declared variables.")
                num_e = parse_affine_expr(st.get("num", 1), var_set)
                den_e = parse_affine_expr(st.get("den"), var_set)
                out.append(
                    {
                        "stmt": "div",
                        "id": did,
                        "var": vn,
                        "num": num_e,
                        "den": den_e,
                        "num_str": num_e.format_str(),
                        "den_str": den_e.format_str(),
                    }
                )
        return out

    init_stmts = _validate_block(raw_prog.get("init", []), 0, "program.init")
    body_stmts = _validate_block(raw_prog.get("body", []), 0, "program.body")

    assertions: list[dict[str, Any]] = []
    if "assertions" in raw_prog and raw_prog["assertions"] is not None:
        raw_as = raw_prog["assertions"]
        if not isinstance(raw_as, (list, tuple)):
            raise AbstractInterpError("Field 'program.assertions' must be a list.")
        if len(raw_as) > MAX_CONSTRAINTS:
            raise AbstractInterpError("Too many top-level assertions.")
        for idx, item in enumerate(raw_as):
            if isinstance(item, Mapping):
                _validate_allowed_keys(item, frozenset({"id", "cond", "expr"}), "assertion")
                aid = str(item.get("id") or f"post_assert_{idx + 1}")
                cs = parse_affine_constraints(item.get("cond", item.get("expr")), var_set)
            else:
                aid = f"post_assert_{idx + 1}"
                cs = parse_affine_constraints(item, var_set)
            assertions.append({"id": aid, "cond": cs, "cond_str": " && ".join(c.format_str() for c in cs)})

    top_checks: list[dict[str, Any]] = []
    if "checks" in raw_prog and raw_prog["checks"] is not None:
        raw_ch = raw_prog["checks"]
        if not isinstance(raw_ch, (list, tuple)):
            raise AbstractInterpError("Field 'program.checks' must be a list.")
        for idx, item in enumerate(raw_ch):
            if not isinstance(item, Mapping):
                raise AbstractInterpError("Each item in 'program.checks' must be an object.")
            ctype = str(item.get("type", ""))
            if ctype == "array_bounds":
                _validate_allowed_keys(item, frozenset({"type", "id", "array", "index", "length"}), "check.array_bounds")
                top_checks.append(
                    {
                        "type": "array_bounds",
                        "id": str(item.get("id") or f"post_array_{idx + 1}"),
                        "array": str(item.get("array", "arr")),
                        "index": parse_affine_expr(item.get("index"), var_set),
                        "length": parse_affine_expr(item.get("length"), var_set),
                    }
                )
            elif ctype == "div_zero":
                _validate_allowed_keys(item, frozenset({"type", "id", "den"}), "check.div_zero")
                top_checks.append(
                    {
                        "type": "div_zero",
                        "id": str(item.get("id") or f"post_div_{idx + 1}"),
                        "den": parse_affine_expr(item.get("den"), var_set),
                    }
                )
            else:
                raise AbstractInterpError(f"Unknown check type {ctype!r} (expected 'array_bounds' or 'div_zero').")

    return {
        "name": str(raw_prog.get("name", "unnamed_program")),
        "variables": variables,
        "preconditions": preconditions,
        "init": init_stmts,
        "body": body_stmts,
        "assertions": assertions,
        "checks": top_checks,
    }


def _guard_negated_conjunction(state: Any, conds: Sequence[AffineConstraint]) -> Any:
    """Soundly apply `not (c_1 && ... && c_k) == (not c_1) || ... || (not c_k)` via join."""
    if state.is_bottom or not conds:
        return state.__class__.bottom(state.variables, state.domain_mode)
    acc = state.__class__.bottom(state.variables, state.domain_mode)
    for c in conds:
        branch = state.guard(c.negate())
        acc = acc.join(branch)
    return acc


def _extract_program_thresholds(prog: Mapping[str, Any]) -> list[Fraction]:
    """Extract deterministic finite constant thresholds from program AST."""
    vals: set[Fraction] = {Fraction(-1), Fraction(0), Fraction(1)}

    def _add_expr(ex: AffineExpr) -> None:
        vals.add(ex.const)
        vals.add(-ex.const)
        vals.add(ex.const - 1)
        vals.add(ex.const + 1)

    def _add_conds(cs: Sequence[AffineConstraint]) -> None:
        for c in cs:
            _add_expr(c.lhs - c.rhs)

    _add_conds(prog["preconditions"])

    def _walk(stmts: Sequence[Mapping[str, Any]]) -> None:
        for st in stmts:
            k = st["stmt"]
            if k == "assign":
                _add_expr(st["expr"])
            elif k == "nondet":
                if st["lo"] is not None:
                    vals.add(st["lo"])
                    vals.add(-st["lo"])
                if st["hi"] is not None:
                    vals.add(st["hi"])
                    vals.add(-st["hi"])
            elif k in ("assume", "assert"):
                _add_conds(st["cond"])
            elif k == "if":
                _add_conds(st["cond"])
                _walk(st["then"])
                _walk(st["else"])
            elif k == "while":
                _add_conds(st["cond"])
                _walk(st["body"])
            elif k == "array_access":
                _add_expr(st["index"])
                _add_expr(st["length"])
            elif k == "div":
                _add_expr(st["num"])
                _add_expr(st["den"])

    _walk(prog["init"])
    _walk(prog["body"])
    return sorted(vals)


def analyze_program_abstract(
    prog: Mapping[str, Any],
    *,
    domain: str = "octagon",
    domain_mode: str = "integer",
    max_widen_iters: int = DEFAULT_WIDEN_ITERS,
    max_narrow_iters: int = DEFAULT_NARROW_ITERS,
    widen_delay: int = DEFAULT_WIDEN_DELAY,
    use_thresholds: bool = False,
) -> dict[str, Any]:
    """Execute Cousot abstract interpretation with widening + narrowing + inductiveness verification."""
    variables: tuple[str, ...] = prog["variables"]
    if domain == "interval":
        cls: Any = IntervalDomain
    elif domain == "octagon":
        cls = OctagonDomain
    elif domain == "polyhedra":
        cls = PolyhedraDomain
    else:
        raise AbstractInterpError(f"Unknown abstract domain {domain!r}.")

    thresholds = _extract_program_thresholds(prog) if use_thresholds else []
    loop_certs: dict[str, dict[str, Any]] = {}
    in_body_asserts: dict[str, dict[str, Any]] = {}
    safety_sites: dict[str, dict[str, Any]] = {}

    def _check_all_entailed(state: Any, conds: Sequence[AffineConstraint]) -> bool:
        if state.is_bottom:
            return True
        return all(state.implies(c) for c in conds)

    def _merge_assert(aid: str, cond_str: str, proved: bool, unreachable: bool, enclosing_loops: tuple[str, ...]) -> None:
        prev = in_body_asserts.get(aid)
        if prev is None:
            status = "UNREACHABLE" if unreachable else ("PROVED" if proved else "UNPROVED")
            in_body_asserts[aid] = {
                "id": aid,
                "cond": cond_str,
                "status": status,
                "proved": proved,
                "unreachable": unreachable,
                "enclosing_loops": list(enclosing_loops),
            }
        else:
            comb_unreach = bool(prev.get("unreachable", False) and unreachable)
            comb_proved = bool(prev["proved"] and proved)
            status = "UNREACHABLE" if comb_unreach else ("PROVED" if comb_proved else "UNPROVED")
            prev["proved"] = comb_proved
            prev["unreachable"] = comb_unreach
            prev["status"] = status

    def _merge_safety_site(sid: str, entry: dict[str, Any]) -> None:
        prev = safety_sites.get(sid)
        if prev is None:
            safety_sites[sid] = entry
            return
        if prev.get("unreachable") and not entry.get("unreachable"):
            safety_sites[sid] = entry
            return
        if entry.get("unreachable") and not prev.get("unreachable"):
            return
        prev["proved_safe"] = bool(prev["proved_safe"] and entry["proved_safe"])
        prev["unreachable"] = bool(prev.get("unreachable", False) and entry.get("unreachable", False))
        if "lower_bound_proved" in prev and "lower_bound_proved" in entry:
            prev["lower_bound_proved"] = bool(prev["lower_bound_proved"] and entry["lower_bound_proved"])
            prev["upper_bound_proved"] = bool(prev["upper_bound_proved"] and entry["upper_bound_proved"])

    def _exec_block(
        stmts: Sequence[Mapping[str, Any]],
        state: Any,
        *,
        record_checks: bool,
        enclosing_loops: tuple[str, ...],
    ) -> Any:
        cur = state
        for st in stmts:
            if cur.is_bottom:
                # Still record unreachable checks when requested
                if record_checks:
                    _record_unreachable_checks([st], enclosing_loops)
                continue
            k = st["stmt"]
            if k == "skip":
                continue
            elif k == "assign":
                cur = cur.assign(st["var"], st["expr"])
            elif k == "nondet":
                cur = cur.assign_interval(st["var"], st["lo"], st["hi"])
            elif k == "assume":
                cur = cur.guard_all(st["cond"])
            elif k == "assert":
                if record_checks:
                    proved = _check_all_entailed(cur, st["cond"])
                    _merge_assert(st["id"], st["cond_str"], proved, False, enclosing_loops)
            elif k == "array_access":
                if record_checks:
                    idx_e: AffineExpr = st["index"]
                    len_e: AffineExpr = st["length"]
                    c_lo = AffineConstraint(idx_e, ">=", AffineExpr({}, Fraction(0)))
                    c_hi = AffineConstraint(idx_e, "<", len_e)
                    lo_ok = cur.implies(c_lo)
                    hi_ok = cur.implies(c_hi)
                    safe = lo_ok and hi_ok
                    _merge_safety_site(
                        st["id"],
                        {
                            "id": st["id"],
                            "type": "array_bounds",
                            "array": st["array"],
                            "index": st["index_str"],
                            "length": st["length_str"],
                            "lower_bound_proved": lo_ok,
                            "upper_bound_proved": hi_ok,
                            "proved_safe": safe,
                            "unreachable": False,
                            "enclosing_loops": list(enclosing_loops),
                            "state_constraints": cur.canonical_constraints(),
                            "state_intervals": cur.to_intervals_dict(),
                        },
                    )
            elif k == "div":
                den_e: AffineExpr = st["den"]
                c_nz = AffineConstraint(den_e, "!=", AffineExpr({}, Fraction(0)))
                if record_checks:
                    nz_ok = cur.implies(c_nz)
                    den_lo, den_hi = (
                        cur.eval_expr_range(den_e)
                        if hasattr(cur, "eval_expr_range")
                        else (None, None)
                    )
                    _merge_safety_site(
                        st["id"],
                        {
                            "id": st["id"],
                            "type": "div_zero",
                            "den": st["den_str"],
                            "proved_safe": nz_ok,
                            "unreachable": False,
                            "den_range": {
                                "lo": _frac_to_json(den_lo, neg_inf=True),
                                "hi": _frac_to_json(den_hi, neg_inf=False),
                            },
                            "enclosing_loops": list(enclosing_loops),
                            "state_constraints": cur.canonical_constraints(),
                            "state_intervals": cur.to_intervals_dict(),
                        },
                    )
                # Update target var soundly (forget if non-constant denominator, exact if const)
                if st["var"] is not None:
                    if not den_e.terms and den_e.const != 0 and domain_mode == "rational":
                        cur = cur.assign(st["var"], st["num"].scale(Fraction(1) / den_e.const))
                    else:
                        cur = cur.forget(st["var"])
            elif k == "if":
                # Sound trace partitioning for non-convex `!=` branch guards (Rival & Mauborgne 2007)
                conds_if: Sequence[AffineConstraint] = st["cond"]
                if len(conds_if) == 1 and conds_if[0].op == "!=":
                    c0 = conds_if[0]
                    s_lt = cur.guard(AffineConstraint(c0.lhs, "<", c0.rhs))
                    s_gt = cur.guard(AffineConstraint(c0.lhs, ">", c0.rhs))
                    out_t1 = _exec_block(st["then"], s_lt, record_checks=record_checks, enclosing_loops=enclosing_loops)
                    out_t2 = _exec_block(st["then"], s_gt, record_checks=record_checks, enclosing_loops=enclosing_loops)
                    out_then = out_t1.join(out_t2)
                else:
                    s_then = cur.guard_all(conds_if)
                    out_then = _exec_block(st["then"], s_then, record_checks=record_checks, enclosing_loops=enclosing_loops)
                if len(conds_if) == 1 and conds_if[0].op == "==":
                    c0 = conds_if[0]
                    e_lt = cur.guard(AffineConstraint(c0.lhs, "<", c0.rhs))
                    e_gt = cur.guard(AffineConstraint(c0.lhs, ">", c0.rhs))
                    out_e1 = _exec_block(st["else"], e_lt, record_checks=record_checks, enclosing_loops=enclosing_loops)
                    out_e2 = _exec_block(st["else"], e_gt, record_checks=record_checks, enclosing_loops=enclosing_loops)
                    out_else = out_e1.join(out_e2)
                else:
                    s_else = _guard_negated_conjunction(cur, conds_if)
                    out_else = _exec_block(st["else"], s_else, record_checks=record_checks, enclosing_loops=enclosing_loops)
                cur = out_then.join(out_else)
            elif k == "while":
                cur = _exec_while(st, cur, record_checks=record_checks, enclosing_loops=enclosing_loops)
        return cur

    def _record_unreachable_checks(stmts: Sequence[Mapping[str, Any]], enclosing_loops: tuple[str, ...]) -> None:
        for st in stmts:
            k = st["stmt"]
            if k == "assert":
                _merge_assert(st["id"], st["cond_str"], True, True, enclosing_loops)
            elif k == "array_access":
                _merge_safety_site(
                    st["id"],
                    {
                        "id": st["id"],
                        "type": "array_bounds",
                        "array": st["array"],
                        "index": st["index_str"],
                        "length": st["length_str"],
                        "lower_bound_proved": True,
                        "upper_bound_proved": True,
                        "proved_safe": True,
                        "unreachable": True,
                        "enclosing_loops": list(enclosing_loops),
                        "state_constraints": ["false (BOTTOM)"],
                        "state_intervals": {},
                    },
                )
            elif k == "div":
                _merge_safety_site(
                    st["id"],
                    {
                        "id": st["id"],
                        "type": "div_zero",
                        "den": st["den_str"],
                        "proved_safe": True,
                        "unreachable": True,
                        "den_range": {"lo": "+inf", "hi": "-inf"},
                        "enclosing_loops": list(enclosing_loops),
                        "state_constraints": ["false (BOTTOM)"],
                        "state_intervals": {},
                    },
                )
            elif k == "if":
                _record_unreachable_checks(st["then"], enclosing_loops)
                _record_unreachable_checks(st["else"], enclosing_loops)
            elif k == "while":
                _record_unreachable_checks(st["body"], enclosing_loops + (st["id"],))

    def _exec_while(
        st: Mapping[str, Any],
        entry_state: Any,
        *,
        record_checks: bool,
        enclosing_loops: tuple[str, ...],
    ) -> Any:
        lid = st["id"]
        conds = st["cond"]
        body = st["body"]

        def _body_step(head_st: Any, *, rec: bool = False) -> Any:
            entering = head_st.guard_all(conds)
            if entering.is_bottom:
                if rec:
                    _record_unreachable_checks(body, enclosing_loops + (lid,))
                return entering
            return _exec_block(body, entering, record_checks=rec, enclosing_loops=enclosing_loops + (lid,))

        # Ascending chain with delayed widening (keep unclosed widening iterate for Octagon!)
        w_state = entry_state.close() if hasattr(entry_state, "close") else entry_state.copy()
        widen_iters = 0
        converged_ascending = False
        for it in range(1, max_widen_iters + 1):
            widen_iters = it
            head_eval = w_state.close() if hasattr(w_state, "close") else w_state
            after_body = _body_step(head_eval, rec=False)
            cand = entry_state.join(after_body)
            if cand.is_le(head_eval):
                w_state = head_eval
                converged_ascending = True
                break
            if it <= widen_delay:
                w_state = head_eval.join(cand)
            else:
                # Antoine Miné widening: apply widen to unclosed `w_state` to guarantee finite termination!
                w_state = w_state.widen(cand, thresholds)

        inv_state = w_state.close() if hasattr(w_state, "close") else w_state
        if not converged_ascending:
            # Sound fail-safe fallback to TOP guarantees valid post-fixed-point F(X*) <= X*!
            inv_state = cls.top(variables, domain_mode)

        # Descending narrowing iterations (each step verified to stay a post-fixed-point!)
        narrow_iters = 0
        for _ in range(max_narrow_iters):
            f_inv = entry_state.join(_body_step(inv_state, rec=False))
            nxt = inv_state.narrow(f_inv)
            if nxt.equals(inv_state):
                break
            # Verify monotone post-fixed-point preservation before accepting narrowing step
            f_nxt = entry_state.join(_body_step(nxt, rec=False))
            if f_nxt.is_le(nxt):
                inv_state = nxt
                narrow_iters += 1
            else:
                break

        # Machine-check exact inductive post-fixed-point:
        #   (1) entry_state <= inv_state
        #   (2) body(inv_state && cond) <= inv_state
        #   (3) F(inv_state) = entry_state U body(inv_state && cond) <= inv_state
        after_body_final = _body_step(inv_state, rec=record_checks)
        f_final = entry_state.join(after_body_final)
        init_ok = entry_state.is_le(inv_state)
        step_ok = after_body_final.is_le(inv_state)
        inductive_ok = init_ok and step_ok and f_final.is_le(inv_state)

        if record_checks:
            cert_doc: dict[str, Any] = {
                "loop_id": lid,
                "cond": st["cond_str"],
                "widening_iterations": widen_iters,
                "narrowing_iterations": narrow_iters,
                "init_included_verified": init_ok,
                "step_preserved_verified": step_ok,
                "inductive_post_fixed_point_verified": inductive_ok,
                "invariant_is_bottom": inv_state.is_bottom,
                "invariant_intervals": inv_state.to_intervals_dict(),
                "invariant_constraints": inv_state.canonical_constraints(),
            }
            if isinstance(inv_state, OctagonDomain):
                cert_doc["invariant_dbm"] = inv_state.to_dbm_json()
                cert_doc["invariant_state_obj"] = inv_state
            else:
                cert_doc["invariant_state_obj"] = inv_state
            loop_certs[lid] = cert_doc

        # Exit state: inv_state && not(cond)
        return _guard_negated_conjunction(inv_state, conds)

    init_top = cls.top(variables, domain_mode)
    pre_state = init_top.guard_all(prog["preconditions"])
    after_init = _exec_block(prog["init"], pre_state, record_checks=True, enclosing_loops=())
    post_state = _exec_block(prog["body"], after_init, record_checks=True, enclosing_loops=())

    # Evaluate top-level post-assertions
    post_asserts: list[dict[str, Any]] = []
    for a_item in prog["assertions"]:
        if post_state.is_bottom:
            post_asserts.append(
                {"id": a_item["id"], "cond": a_item["cond_str"], "status": "UNREACHABLE", "proved": True}
            )
        else:
            ok_a = _check_all_entailed(post_state, a_item["cond"])
            post_asserts.append(
                {
                    "id": a_item["id"],
                    "cond": a_item["cond_str"],
                    "status": "PROVED" if ok_a else "UNPROVED",
                    "proved": ok_a,
                }
            )

    # Evaluate top-level post safety checks
    for chk in prog["checks"]:
        if chk["type"] == "array_bounds":
            if post_state.is_bottom:
                safety_sites[chk["id"]] = {
                    "id": chk["id"],
                    "type": "array_bounds",
                    "array": chk["array"],
                    "index": chk["index"].format_str(),
                    "length": chk["length"].format_str(),
                    "lower_bound_proved": True,
                    "upper_bound_proved": True,
                    "proved_safe": True,
                    "unreachable": True,
                    "enclosing_loops": [],
                    "state_constraints": ["false (BOTTOM)"],
                    "state_intervals": {},
                }
            else:
                lo_ok = post_state.implies(AffineConstraint(chk["index"], ">=", AffineExpr({}, Fraction(0))))
                hi_ok = post_state.implies(AffineConstraint(chk["index"], "<", chk["length"]))
                safety_sites[chk["id"]] = {
                    "id": chk["id"],
                    "type": "array_bounds",
                    "array": chk["array"],
                    "index": chk["index"].format_str(),
                    "length": chk["length"].format_str(),
                    "lower_bound_proved": lo_ok,
                    "upper_bound_proved": hi_ok,
                    "proved_safe": lo_ok and hi_ok,
                    "unreachable": False,
                    "enclosing_loops": [],
                    "state_constraints": post_state.canonical_constraints(),
                    "state_intervals": post_state.to_intervals_dict(),
                }
        elif chk["type"] == "div_zero":
            if post_state.is_bottom:
                safety_sites[chk["id"]] = {
                    "id": chk["id"],
                    "type": "div_zero",
                    "den": chk["den"].format_str(),
                    "proved_safe": True,
                    "unreachable": True,
                    "enclosing_loops": [],
                    "state_constraints": ["false (BOTTOM)"],
                    "state_intervals": {},
                }
            else:
                nz_ok = post_state.implies(AffineConstraint(chk["den"], "!=", AffineExpr({}, Fraction(0))))
                safety_sites[chk["id"]] = {
                    "id": chk["id"],
                    "type": "div_zero",
                    "den": chk["den"].format_str(),
                    "proved_safe": nz_ok,
                    "unreachable": False,
                    "enclosing_loops": [],
                    "state_constraints": post_state.canonical_constraints(),
                    "state_intervals": post_state.to_intervals_dict(),
                }

    return {
        "domain": domain,
        "domain_mode": domain_mode,
        "post_state_obj": post_state,
        "post_is_bottom": post_state.is_bottom,
        "post_intervals": post_state.to_intervals_dict(),
        "post_constraints": post_state.canonical_constraints(),
        "post_dbm": post_state.to_dbm_json() if isinstance(post_state, OctagonDomain) else None,
        "loop_invariants": loop_certs,
        "in_body_assertions": list(in_body_asserts.values()),
        "post_assertions": post_asserts,
        "safety_sites": safety_sites,
        "all_loops_inductive": all(lc["inductive_post_fixed_point_verified"] for lc in loop_certs.values()),
        "all_assertions_proved": all(a["proved"] for a in in_body_asserts.values())
        and all(a["proved"] for a in post_asserts),
    }


def _strip_internal_state_objs(analysis: Mapping[str, Any]) -> dict[str, Any]:
    """Produce strict JSON-serializable view of an abstract analysis result."""
    loops_clean: list[dict[str, Any]] = []
    for lc in analysis["loop_invariants"].values():
        d = {k: v for k, v in lc.items() if k != "invariant_state_obj"}
        loops_clean.append(d)
    out: dict[str, Any] = {
        "domain": analysis["domain"],
        "domain_mode": analysis["domain_mode"],
        "post_is_bottom": analysis["post_is_bottom"],
        "post_intervals": analysis["post_intervals"],
        "post_constraints": analysis["post_constraints"],
        "loop_invariants": loops_clean,
        "in_body_assertions": analysis["in_body_assertions"],
        "post_assertions": analysis["post_assertions"],
        "all_loops_inductive": analysis["all_loops_inductive"],
        "all_assertions_proved": analysis["all_assertions_proved"],
    }
    if analysis.get("post_dbm") is not None:
        out["post_dbm"] = analysis["post_dbm"]
    return out


# ===========================================================================
# Layer 5: Exact Concrete Interpreter & Octagon-Guided Counterexample Finder
# ===========================================================================


def execute_concrete_program(
    prog: Mapping[str, Any],
    init_env: Mapping[str, Fraction | int],
    *,
    domain_mode: str = "integer",
    max_steps: int = DEFAULT_CONCRETE_STEPS,
    nondet_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Execute a validated imperative program concretely, tracking loop-head states & safety failures."""
    variables: tuple[str, ...] = prog["variables"]
    env: dict[str, Fraction] = {v: Fraction(init_env.get(v, 0)) for v in variables}

    # Verify preconditions
    for pc in prog["preconditions"]:
        if not pc.evaluate(env):
            return {
                "precondition_satisfied": False,
                "completed": False,
                "steps": 0,
                "failure": None,
                "loop_head_states": {},
                "exit_state": None,
            }

    steps = [0]
    loop_head_states: dict[str, list[dict[str, Fraction]]] = {}
    failure: dict[str, Any] | None = None
    aborted_assume = [False]
    step_limit_hit = [False]

    def _run_block(stmts: Sequence[Mapping[str, Any]]) -> None:
        nonlocal failure
        for st in stmts:
            if failure is not None or aborted_assume[0] or step_limit_hit[0]:
                return
            steps[0] += 1
            if steps[0] > max_steps:
                step_limit_hit[0] = True
                return
            k = st["stmt"]
            if k == "skip":
                continue
            elif k == "assign":
                val = st["expr"].evaluate(env)
                if domain_mode == "integer" and val.denominator != 1:
                    val = Fraction(math.floor(val))
                env[st["var"]] = val
            elif k == "nondet":
                lo, hi = st["lo"], st["hi"]
                if lo is not None and hi is not None:
                    if nondet_rng is not None and domain_mode == "integer":
                        env[st["var"]] = Fraction(int(nondet_rng.integers(int(lo), int(hi) + 1)))
                    else:
                        env[st["var"]] = Fraction(int(lo)) if domain_mode == "integer" else (lo + hi) / 2
                elif lo is not None:
                    env[st["var"]] = lo
                elif hi is not None:
                    env[st["var"]] = hi
                else:
                    env[st["var"]] = Fraction(0)
            elif k == "assume":
                if not all(c.evaluate(env) for c in st["cond"]):
                    aborted_assume[0] = True
                    return
            elif k == "assert":
                if not all(c.evaluate(env) for c in st["cond"]):
                    failure = {
                        "site_id": st["id"],
                        "type": "assertion_violation",
                        "condition": st["cond_str"],
                        "state": {v: _frac_to_json(env[v]) for v in variables},
                        "steps": steps[0],
                    }
                    return
            elif k == "array_access":
                iv = st["index"].evaluate(env)
                lv = st["length"].evaluate(env)
                if iv < 0 or iv >= lv:
                    failure = {
                        "site_id": st["id"],
                        "type": "array_bounds",
                        "array": st["array"],
                        "violated_condition": "index < 0" if iv < 0 else "index >= length",
                        "index_value": _frac_to_json(iv),
                        "length_value": _frac_to_json(lv),
                        "state": {v: _frac_to_json(env[v]) for v in variables},
                        "steps": steps[0],
                    }
                    return
            elif k == "div":
                dv = st["den"].evaluate(env)
                if dv == 0:
                    failure = {
                        "site_id": st["id"],
                        "type": "div_zero",
                        "violated_condition": "den == 0",
                        "den_value": 0,
                        "state": {v: _frac_to_json(env[v]) for v in variables},
                        "steps": steps[0],
                    }
                    return
                if st["var"] is not None:
                    nv = st["num"].evaluate(env)
                    if domain_mode == "integer":
                        env[st["var"]] = Fraction(int(nv) // int(dv))
                    else:
                        env[st["var"]] = nv / dv
            elif k == "if":
                if all(c.evaluate(env) for c in st["cond"]):
                    _run_block(st["then"])
                else:
                    _run_block(st["else"])
            elif k == "while":
                lid = st["id"]
                while True:
                    loop_head_states.setdefault(lid, []).append(dict(env))
                    if not all(c.evaluate(env) for c in st["cond"]):
                        break
                    _run_block(st["body"])
                    if failure is not None or aborted_assume[0] or step_limit_hit[0]:
                        return

    _run_block(prog["init"])
    _run_block(prog["body"])

    # Check top-level post checks if completed cleanly
    if failure is None and not aborted_assume[0] and not step_limit_hit[0]:
        for chk in prog["checks"]:
            if chk["type"] == "array_bounds":
                iv = chk["index"].evaluate(env)
                lv = chk["length"].evaluate(env)
                if iv < 0 or iv >= lv:
                    failure = {
                        "site_id": chk["id"],
                        "type": "array_bounds",
                        "array": chk["array"],
                        "violated_condition": "index < 0" if iv < 0 else "index >= length",
                        "index_value": _frac_to_json(iv),
                        "length_value": _frac_to_json(lv),
                        "state": {v: _frac_to_json(env[v]) for v in variables},
                        "steps": steps[0],
                    }
                    break
            elif chk["type"] == "div_zero":
                dv = chk["den"].evaluate(env)
                if dv == 0:
                    failure = {
                        "site_id": chk["id"],
                        "type": "div_zero",
                        "violated_condition": "den == 0",
                        "den_value": 0,
                        "state": {v: _frac_to_json(env[v]) for v in variables},
                        "steps": steps[0],
                    }
                    break

    return {
        "precondition_satisfied": True,
        "aborted_assume": aborted_assume[0],
        "step_limit_hit": step_limit_hit[0],
        "completed": (not aborted_assume[0]) and (not step_limit_hit[0]) and (failure is None),
        "steps": steps[0],
        "failure": failure,
        "loop_head_states": loop_head_states,
        "exit_state": dict(env) if (not aborted_assume[0] and not step_limit_hit[0] and failure is None) else None,
    }


def _find_concrete_counterexample(
    prog: Mapping[str, Any],
    target_site_id: str,
    *,
    domain_mode: str = "integer",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any] | None:
    """Synthesize and concrete-interpreter-verify an exact counterexample input for `target_site_id`.

    Strategy A: Exact bounded symbolic execution over Octagons with initial shadow variables
                `__init_<v>` so violating states immediately yield exact initial inputs via `extract_sat_witness()`.
    Strategy B: Deterministic boundary + seeded concrete execution search fallback.
    """
    variables: tuple[str, ...] = prog["variables"]
    # Strategy A: Shadow-variable bounded Octagon symbolic execution (if 2n <= MAX_OCTAGON_VARS)
    if 2 * len(variables) <= MAX_OCTAGON_VARS:
        shadow_vars = tuple(f"__init_{v}" for v in variables)
        all_vars = variables + shadow_vars
        init_oct = OctagonDomain.top(all_vars, domain_mode)
        for v, sv in zip(variables, shadow_vars):
            init_oct = init_oct.guard(
                AffineConstraint(AffineExpr({v: Fraction(1)}, Fraction(0)), "==", AffineExpr({sv: Fraction(1)}, Fraction(0)))
            )
        init_oct = init_oct.guard_all(prog["preconditions"])

        paths_explored = [0]
        found_cex: dict[str, Any] | None = None

        def _try_verify_bad_state(bad_oct: OctagonDomain, violated_desc: str) -> bool:
            nonlocal found_cex
            if bad_oct.is_bottom:
                return False
            wit = bad_oct.extract_sat_witness()
            if wit is None:
                return False
            candidate_init = {v: wit[f"__init_{v}"] for v in variables}
            sim = execute_concrete_program(prog, candidate_init, domain_mode=domain_mode, max_steps=MAX_CONCRETE_STEPS)
            fail = sim.get("failure")
            if sim["precondition_satisfied"] and fail is not None and fail.get("site_id") == target_site_id:
                found_cex = {
                    "counterexample_input": {v: _frac_to_json(candidate_init[v]) for v in variables},
                    "violated_condition": fail.get("violated_condition", violated_desc),
                    "concrete_values_at_failure": fail,
                    "concrete_steps_to_failure": sim["steps"],
                    "synthesis_method": "octagon_shadow_symbolic_witness",
                    "counterexample_verified": True,
                }
                return True
            return False

        def _sym_block(stmts: Sequence[Mapping[str, Any]], states: list[OctagonDomain]) -> list[OctagonDomain]:
            nonlocal found_cex
            cur_states = [s for s in states if not s.is_bottom]
            for st in stmts:
                if found_cex is not None or not cur_states:
                    return []
                k = st["stmt"]
                nxt_states: list[OctagonDomain] = []
                for s in cur_states:
                    if found_cex is not None:
                        return []
                    if k == "skip" or k == "assert":
                        nxt_states.append(s)
                    elif k == "assign":
                        nxt_states.append(s.assign(st["var"], st["expr"]))
                    elif k == "nondet":
                        nxt_states.append(s.assign_interval(st["var"], st["lo"], st["hi"]))
                    elif k == "assume":
                        g = s.guard_all(st["cond"])
                        if not g.is_bottom:
                            nxt_states.append(g)
                    elif k == "array_access":
                        if st["id"] == target_site_id:
                            b_lo = s.guard(AffineConstraint(st["index"], "<", AffineExpr({}, Fraction(0))))
                            if _try_verify_bad_state(b_lo, "index < 0"):
                                return []
                            b_hi = s.guard(AffineConstraint(st["index"], ">=", st["length"]))
                            if _try_verify_bad_state(b_hi, "index >= length"):
                                return []
                        nxt_states.append(s)
                    elif k == "div":
                        if st["id"] == target_site_id:
                            b_z = s.guard(AffineConstraint(st["den"], "==", AffineExpr({}, Fraction(0))))
                            if _try_verify_bad_state(b_z, "den == 0"):
                                return []
                        if st["var"] is not None:
                            nxt_states.append(s.forget(st["var"]))
                        else:
                            nxt_states.append(s)
                    elif k == "if":
                        s_t = s.guard_all(st["cond"])
                        s_e = _guard_negated_conjunction(s, st["cond"])
                        if not s_t.is_bottom:
                            paths_explored[0] += 1
                            if paths_explored[0] <= MAX_CEX_PATHS:
                                nxt_states.extend(_sym_block(st["then"], [s_t]))
                        if found_cex is not None:
                            return []
                        if not s_e.is_bottom:
                            paths_explored[0] += 1
                            if paths_explored[0] <= MAX_CEX_PATHS:
                                nxt_states.extend(_sym_block(st["else"], [s_e]))
                    elif k == "while":
                        frontier = [s]
                        exits: list[OctagonDomain] = []
                        for _u in range(MAX_UNROLL_DEPTH + 1):
                            if found_cex is not None or not frontier:
                                break
                            next_front: list[OctagonDomain] = []
                            for fs in frontier:
                                ex = _guard_negated_conjunction(fs, st["cond"])
                                if not ex.is_bottom:
                                    exits.append(ex)
                                if _u < MAX_UNROLL_DEPTH:
                                    ent = fs.guard_all(st["cond"])
                                    if not ent.is_bottom:
                                        paths_explored[0] += 1
                                        if paths_explored[0] <= MAX_CEX_PATHS:
                                            next_front.extend(_sym_block(st["body"], [ent]))
                            frontier = next_front[:16]
                        nxt_states.extend(exits[:16])
                cur_states = [ns for ns in nxt_states if not ns.is_bottom][:24]
            return cur_states

        end_states = _sym_block(prog["init"], [init_oct])
        end_states = _sym_block(prog["body"], end_states)
        if found_cex is not None:
            return found_cex

        # Check top-level post checks on end_states
        for chk in prog["checks"]:
            if chk["id"] == target_site_id:
                for es in end_states:
                    if chk["type"] == "array_bounds":
                        if _try_verify_bad_state(
                            es.guard(AffineConstraint(chk["index"], "<", AffineExpr({}, Fraction(0)))),
                            "index < 0",
                        ):
                            return found_cex
                        if _try_verify_bad_state(
                            es.guard(AffineConstraint(chk["index"], ">=", chk["length"])),
                            "index >= length",
                        ):
                            return found_cex
                    elif chk["type"] == "div_zero":
                        if _try_verify_bad_state(
                            es.guard(AffineConstraint(chk["den"], "==", AffineExpr({}, Fraction(0)))),
                            "den == 0",
                        ):
                            return found_cex

    # Strategy B: Deterministic boundary + seeded concrete search fallback
    pre_oct = OctagonDomain.top(variables, domain_mode).guard_all(prog["preconditions"])
    if pre_oct.is_bottom:
        return None
    rng = np.random.default_rng(seed)
    pre_int = pre_oct.to_interval_domain()
    for trial in range(256):
        cand: dict[str, Fraction] = {}
        for v in variables:
            lo = pre_int.lo[v]
            hi = pre_int.hi[v]
            lo_i = int(lo) if lo is not None else -16
            hi_i = int(hi) if hi is not None else 16
            if hi_i - lo_i > 64:
                hi_i = lo_i + 64
            if trial == 0:
                val = lo_i
            elif trial == 1:
                val = hi_i
            elif trial == 2 and lo_i <= 0 <= hi_i:
                val = 0
            else:
                val = int(rng.integers(lo_i, hi_i + 1))
            cand[v] = Fraction(val)
        sim = execute_concrete_program(prog, cand, domain_mode=domain_mode, max_steps=MAX_CONCRETE_STEPS)
        fail = sim.get("failure")
        if sim["precondition_satisfied"] and fail is not None and fail.get("site_id") == target_site_id:
            return {
                "counterexample_input": {v: _frac_to_json(cand[v]) for v in variables},
                "violated_condition": fail.get("violated_condition", "safety_violation"),
                "concrete_values_at_failure": fail,
                "concrete_steps_to_failure": sim["steps"],
                "synthesis_method": "concrete_boundary_search",
                "counterexample_verified": True,
            }
    return None


# ===========================================================================
# Built-in Precision Audit Benchmark Programs
# ===========================================================================


def _builtin_precision_benchmark(name: str) -> tuple[dict[str, Any], dict[str, tuple[int, int]]]:
    if name == "cancellation_x_eq_y":
        prog = {
            "name": "cancellation_x_eq_y",
            "variables": ["x", "y"],
            "preconditions": ["-100 <= y <= 100"],
            "init": [
                {"stmt": "assign", "var": "x", "expr": "y"},
                {"stmt": "assign", "var": "y", "expr": "x - y"},
            ],
            "body": [],
            "assertions": [
                {"id": "y_is_zero", "cond": "y == 0"},
                {"id": "x_in_range", "cond": "-100 <= x <= 100"},
            ],
        }
        return prog, {"x": (-100, 100), "y": (-100, 100)}
    if name == "coupled_countdown_loop":
        prog = {
            "name": "coupled_countdown_loop",
            "variables": ["n", "i", "j"],
            "preconditions": [],
            "init": [
                {"stmt": "assign", "var": "n", "expr": "10"},
                {"stmt": "assign", "var": "i", "expr": "0"},
                {"stmt": "assign", "var": "j", "expr": "n"},
            ],
            "body": [
                {
                    "stmt": "while",
                    "id": "countdown_loop",
                    "cond": "i < n",
                    "body": [
                        {"stmt": "assert", "id": "in_loop_j_pos", "cond": "j >= 1"},
                        {"stmt": "assign", "var": "i", "expr": "i + 1"},
                        {"stmt": "assign", "var": "j", "expr": "j - 1"},
                    ],
                }
            ],
            "assertions": [
                {"id": "post_i_bounds", "cond": "0 <= i <= n"},
                {"id": "post_sum_eq", "cond": "i + j == n"},
                {"id": "post_j_nonneg", "cond": "0 <= j <= n"},
            ],
        }
        return prog, {"n": (10, 10), "i": (0, 0), "j": (10, 10)}
    if name == "rate_limiter_branch":
        prog = {
            "name": "rate_limiter_branch",
            "variables": ["x", "y", "d"],
            "preconditions": ["0 <= x <= 100"],
            "init": [{"stmt": "assign", "var": "y", "expr": "x"}],
            "body": [
                {
                    "stmt": "if",
                    "cond": "y >= 50",
                    "then": [{"stmt": "assign", "var": "y", "expr": "y - 10"}],
                    "else": [{"stmt": "assign", "var": "y", "expr": "y + 10"}],
                },
                {"stmt": "assign", "var": "d", "expr": "x - y"},
            ],
            "assertions": [
                {"id": "delta_bounded", "cond": "-10 <= d <= 10"},
            ],
        }
        return prog, {"x": (0, 100), "y": (0, 100), "d": (0, 0)}
    raise AbstractInterpError(
        f"Unknown benchmark {name!r}. Valid: ['cancellation_x_eq_y', 'coupled_countdown_loop', 'rate_limiter_branch']."
    )


# ===========================================================================
# Action 1: octagon_strong_closure_and_satisfiability
# ===========================================================================


def _build_octagon_from_spec(
    variables: tuple[str, ...],
    *,
    constraints: Any = None,
    dbm_matrix: Any = None,
    domain_mode: str = "integer",
    extract_witness: bool = True,
) -> tuple[OctagonDomain, list[AffineConstraint]]:
    var_set = set(variables)
    parsed_constraints: list[AffineConstraint] = []
    if dbm_matrix is not None:
        dim = 2 * len(variables)
        if not isinstance(dbm_matrix, (list, tuple)) or len(dbm_matrix) != dim:
            raise AbstractInterpError(f"Field 'dbm_matrix' must be a {dim}x{dim} matrix.")
        mat: list[list[Fraction | None]] = []
        for r_i, row in enumerate(dbm_matrix):
            if not isinstance(row, (list, tuple)) or len(row) != dim:
                raise AbstractInterpError(f"Row {r_i} of 'dbm_matrix' must have length {dim}.")
            mat.append([_parse_exact_fraction(cell, f"dbm[{r_i}][{c_i}]", allow_inf=True) for c_i, cell in enumerate(row)])
        oct_raw = OctagonDomain(variables, domain_mode=domain_mode, m=mat, is_closed=False)
        oct_closed = oct_raw.close(extract_witness=extract_witness)
    else:
        oct_closed = OctagonDomain.top(variables, domain_mode)
    if constraints is not None:
        if not isinstance(constraints, (list, tuple)):
            raise AbstractInterpError("Field 'constraints' must be a list.")
        if len(constraints) > MAX_CONSTRAINTS:
            raise AbstractInterpError(f"Constraints exceed MAX_CONSTRAINTS ({MAX_CONSTRAINTS}).")
        for c in constraints:
            parsed_constraints.extend(parse_affine_constraints(c, var_set))
        oct_closed = oct_closed.guard_all(parsed_constraints, extract_witness=extract_witness)
    return oct_closed, parsed_constraints


def octagon_strong_closure_and_satisfiability_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Full Miné Octagon strong/tight closure, SAT/UNSAT witnesses & lattice/transfer ops."""
    _validate_allowed_keys(
        params,
        frozenset({"variables", "constraints", "dbm_matrix", "domain_mode", "operations"}),
        "octagon_strong_closure_and_satisfiability",
    )
    variables = _validate_var_list(params.get("variables"), MAX_OCTAGON_VARS, "variables")
    domain_mode = str(params.get("domain_mode", "integer"))
    if domain_mode not in ("integer", "rational"):
        raise AbstractInterpError("Parameter 'domain_mode' must be 'integer' or 'rational'.")
    if "constraints" not in params and "dbm_matrix" not in params:
        raise AbstractInterpError("Provide at least one of 'constraints' or 'dbm_matrix'.")

    oct_state, raw_constraints = _build_octagon_from_spec(
        variables,
        constraints=params.get("constraints"),
        dbm_matrix=params.get("dbm_matrix"),
        domain_mode=domain_mode,
        extract_witness=True,
    )

    props = oct_state.check_closure_properties()
    sat = not oct_state.is_bottom
    sat_witness_json: dict[str, int | str] | None = None
    sat_witness_verified = False
    if sat:
        wit = oct_state.extract_sat_witness()
        if wit is not None:
            # Independently verify concrete witness against BOTH closed DBM AND every raw input constraint!
            dbm_ok = oct_state.contains_point(wit)
            raw_ok = all(c.evaluate(wit) for c in raw_constraints)
            int_ok = (domain_mode != "integer") or all(v.denominator == 1 for v in wit.values())
            sat_witness_verified = bool(dbm_ok and raw_ok and int_ok)
            sat_witness_json = {k: _frac_to_json(v) for k, v in wit.items()}

    # Execute optional sequence of Octagon lattice & transfer operations
    op_results: list[dict[str, Any]] = []
    cur = oct_state
    raw_ops = params.get("operations", [])
    if raw_ops is not None:
        if not isinstance(raw_ops, (list, tuple)):
            raise AbstractInterpError("Parameter 'operations' must be a list.")
        if len(raw_ops) > MAX_OPERATIONS:
            raise AbstractInterpError(f"Parameter 'operations' exceeds MAX_OPERATIONS ({MAX_OPERATIONS}).")
        var_set = set(variables)
        for op_idx, op in enumerate(raw_ops):
            if not isinstance(op, Mapping):
                raise AbstractInterpError(f"Operation #{op_idx} must be an object.")
            kind = str(op.get("op", ""))
            if kind in ("join", "meet", "widen", "narrow", "includes"):
                other_oct, _ = _build_octagon_from_spec(
                    variables,
                    constraints=op.get("other_constraints", op.get("constraints")),
                    dbm_matrix=op.get("other_dbm"),
                    domain_mode=domain_mode,
                    extract_witness=True,
                )
                if kind == "includes":
                    inc = cur.is_le(other_oct)
                    op_results.append({"op": "includes", "result": inc})
                    continue
                if kind == "join":
                    cur = cur.join(other_oct)
                elif kind == "meet":
                    cur = cur.meet(other_oct, extract_witness=True)
                elif kind == "widen":
                    raw_th = op.get("thresholds", [])
                    ths = [
                        _parse_exact_fraction(t, "threshold")
                        for t in (raw_th if isinstance(raw_th, (list, tuple)) else [])
                    ]
                    cur = cur.widen(other_oct, [t for t in ths if t is not None]).close()
                elif kind == "narrow":
                    cur = cur.narrow(other_oct)
            elif kind == "assign":
                vn = _validate_var_name(op.get("var"), "assign.var")
                if vn not in var_set:
                    raise AbstractInterpError(f"Unknown variable {vn!r} in assign operation.")
                ex = parse_affine_expr(op.get("expr"), var_set)
                cur = cur.assign(vn, ex)
            elif kind == "guard":
                cs = parse_affine_constraints(op.get("cond", op.get("constraint")), var_set)
                cur = cur.guard_all(cs, extract_witness=True)
            elif kind == "forget":
                vn = _validate_var_name(op.get("var"), "forget.var")
                if vn not in var_set:
                    raise AbstractInterpError(f"Unknown variable {vn!r} in forget operation.")
                cur = cur.forget(vn)
            elif kind == "entails":
                cs = parse_affine_constraints(op.get("cond", op.get("constraint")), var_set)
                ent = all(cur.implies(c) for c in cs)
                op_results.append(
                    {
                        "op": "entails",
                        "cond": " && ".join(c.format_str() for c in cs),
                        "entailed": ent,
                    }
                )
                continue
            else:
                raise AbstractInterpError(
                    f"Unknown octagon operation {kind!r}. Valid: join, meet, widen, narrow, assign, guard, forget, entails, includes."
                )
            op_results.append(
                {
                    "op": kind,
                    "satisfiable": not cur.is_bottom,
                    "intervals": cur.to_intervals_dict(),
                    "canonical_constraints": cur.canonical_constraints(),
                    "closed_dbm": cur.to_dbm_json(),
                }
            )

    res: dict[str, Any] = {
        "ok": True,
        "action": "octagon_strong_closure_and_satisfiability",
        "domain_mode": domain_mode,
        "variables": list(variables),
        "dbm_dimension": oct_state.dim,
        "satisfiable": sat,
        "is_bottom": not sat,
        "coherent": props["coherent"],
        "triangle_closed": props["triangle_closed"],
        "strengthening_closed": props["strengthening_closed"],
        "strong_closure_idempotent": props["idempotent"],
        "closed_dbm": oct_state.to_dbm_json(),
        "intervals": oct_state.to_intervals_dict(),
        "canonical_constraints": oct_state.canonical_constraints(),
        "strict_relational_constraints_count": oct_state.count_strict_relational_constraints(),
        "sat_witness": sat_witness_json,
        "sat_witness_verified": sat_witness_verified,
        "unsat_witness_type": oct_state.unsat_witness_type if not sat else None,
        "unsat_witness": oct_state.unsat_witness if not sat else None,
        "unsat_witness_verified": bool(oct_state.unsat_witness and oct_state.unsat_witness.get("verified"))
        if not sat
        else False,
        "operation_results": op_results,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return res


# ===========================================================================
# Action 2: loop_invariant_fixed_point_analyzer
# ===========================================================================


def loop_invariant_fixed_point_analyzer_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Fixed-point loop invariant analyzer over Interval, Octagon (and optional Polyhedra)."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "program",
                "domains",
                "domain_mode",
                "max_widen_iters",
                "max_narrow_iters",
                "widen_delay",
                "use_thresholds",
            }
        ),
        "loop_invariant_fixed_point_analyzer",
    )
    prog = _validate_and_normalize_program(params.get("program"))
    domain_mode = str(params.get("domain_mode", "integer"))
    if domain_mode not in ("integer", "rational"):
        raise AbstractInterpError("Parameter 'domain_mode' must be 'integer' or 'rational'.")
    max_widen = _assert_int_range(params.get("max_widen_iters", DEFAULT_WIDEN_ITERS), 1, MAX_WIDEN_ITERS, "max_widen_iters")
    max_narrow = _assert_int_range(params.get("max_narrow_iters", DEFAULT_NARROW_ITERS), 0, MAX_NARROW_ITERS, "max_narrow_iters")
    w_delay = _assert_int_range(params.get("widen_delay", DEFAULT_WIDEN_DELAY), 0, MAX_WIDEN_DELAY, "widen_delay")
    use_th = _assert_bool(params.get("use_thresholds", False), "use_thresholds")

    raw_domains = params.get("domains", ["interval", "octagon"])
    if isinstance(raw_domains, str):
        domains = [raw_domains]
    elif isinstance(raw_domains, (list, tuple)) and raw_domains:
        domains = [str(d) for d in raw_domains]
    else:
        raise AbstractInterpError("Parameter 'domains' must be a non-empty list from {'interval','octagon','polyhedra'}.")
    for d in domains:
        if d not in ("interval", "octagon", "polyhedra"):
            raise AbstractInterpError(f"Unsupported domain {d!r}.")
        if d == "polyhedra" and len(prog["variables"]) > MAX_POLY_VARS:
            raise AbstractInterpError(f"Polyhedra domain capped at {MAX_POLY_VARS} variables.")

    raw_results: dict[str, dict[str, Any]] = {}
    clean_results: dict[str, dict[str, Any]] = {}
    for d in domains:
        ar = analyze_program_abstract(
            prog,
            domain=d,
            domain_mode=domain_mode,
            max_widen_iters=max_widen,
            max_narrow_iters=max_narrow,
            widen_delay=w_delay,
            use_thresholds=use_th,
        )
        raw_results[d] = ar
        clean_results[d] = _strip_internal_state_objs(ar)

    # Compare Interval vs Octagon if both ran
    comparison: dict[str, Any] = {}
    if "interval" in raw_results and "octagon" in raw_results:
        r_int = raw_results["interval"]
        r_oct = raw_results["octagon"]
        oct_proj = r_oct["post_state_obj"].to_interval_domain()
        post_refines = oct_proj.is_le(r_int["post_state_obj"])
        loop_refines = True
        for lid, lc_oct in r_oct["loop_invariants"].items():
            if lid in r_int["loop_invariants"]:
                lc_int = r_int["loop_invariants"][lid]
                if not lc_oct["invariant_state_obj"].to_interval_domain().is_le(lc_int["invariant_state_obj"]):
                    loop_refines = False
        int_proved = {a["id"] for a in r_int["in_body_assertions"] + r_int["post_assertions"] if a["proved"]}
        oct_proved = {a["id"] for a in r_oct["in_body_assertions"] + r_oct["post_assertions"] if a["proved"]}
        oct_only = sorted(oct_proved - int_proved)
        # Check strict interval tightening at loop heads or post-state
        strictly_tighter_post = post_refines and not r_int["post_state_obj"].is_le(oct_proj)
        strictly_tighter_loop = any(
            not r_int["loop_invariants"][lid]["invariant_state_obj"].is_le(
                lc_oct["invariant_state_obj"].to_interval_domain()
            )
            for lid, lc_oct in r_oct["loop_invariants"].items()
            if lid in r_int["loop_invariants"]
        )
        comparison = {
            "octagon_refines_interval_post": post_refines,
            "octagon_refines_interval_all_loops": loop_refines,
            "octagon_strictly_more_precise": bool(strictly_tighter_post or strictly_tighter_loop or oct_only),
            "assertions_proved_by_interval": sorted(int_proved),
            "assertions_proved_by_octagon": sorted(oct_proved),
            "assertions_proved_by_octagon_only": oct_only,
        }

    return {
        "ok": True,
        "action": "loop_invariant_fixed_point_analyzer",
        "program_name": prog["name"],
        "variables": list(prog["variables"]),
        "domain_mode": domain_mode,
        "results": clean_results,
        "comparison": comparison,
        "all_inductive_certificates_verified": all(r["all_loops_inductive"] for r in raw_results.values()),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ===========================================================================
# Action 3: array_bounds_and_divzero_safety_cert
# ===========================================================================


def array_bounds_and_divzero_safety_cert_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Array-bounds (`0 <= idx < len`) and div-zero (`d != 0`) safety certifier + counterexamples."""
    _validate_allowed_keys(
        params,
        frozenset({"program", "domain_mode", "max_widen_iters", "max_narrow_iters", "use_thresholds", "seed"}),
        "array_bounds_and_divzero_safety_cert",
    )
    prog = _validate_and_normalize_program(params.get("program"))
    domain_mode = str(params.get("domain_mode", "integer"))
    if domain_mode not in ("integer", "rational"):
        raise AbstractInterpError("Parameter 'domain_mode' must be 'integer' or 'rational'.")
    max_widen = _assert_int_range(params.get("max_widen_iters", DEFAULT_WIDEN_ITERS), 1, MAX_WIDEN_ITERS, "max_widen_iters")
    max_narrow = _assert_int_range(params.get("max_narrow_iters", DEFAULT_NARROW_ITERS), 0, MAX_NARROW_ITERS, "max_narrow_iters")
    use_th = _assert_bool(params.get("use_thresholds", False), "use_thresholds")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")

    r_oct = analyze_program_abstract(
        prog,
        domain="octagon",
        domain_mode=domain_mode,
        max_widen_iters=max_widen,
        max_narrow_iters=max_narrow,
        widen_delay=DEFAULT_WIDEN_DELAY,
        use_thresholds=use_th,
    )
    r_int = analyze_program_abstract(
        prog,
        domain="interval",
        domain_mode=domain_mode,
        max_widen_iters=max_widen,
        max_narrow_iters=max_narrow,
        widen_delay=DEFAULT_WIDEN_DELAY,
        use_thresholds=use_th,
    )

    sites_out: list[dict[str, Any]] = []
    all_safe = True
    any_cex_verified = False
    for sid, site in r_oct["safety_sites"].items():
        int_site = r_int["safety_sites"].get(sid)
        interval_proved = bool(int_site["proved_safe"]) if int_site is not None else False
        entry = dict(site)
        entry["interval_proved_safe"] = interval_proved
        entry["octagon_relational_advantage"] = bool(site["proved_safe"] and not interval_proved)
        if site["proved_safe"]:
            entry["verdict"] = "UNREACHABLE_SAFE" if site.get("unreachable") else "PROVED_SAFE"
            entry["counterexample"] = None
        else:
            all_safe = False
            cex = _find_concrete_counterexample(prog, sid, domain_mode=domain_mode, seed=seed)
            if cex is not None and cex.get("counterexample_verified"):
                any_cex_verified = True
                entry["verdict"] = "UNSAFE_COUNTEREXAMPLE_VERIFIED"
                entry["counterexample"] = cex
            else:
                entry["verdict"] = "UNKNOWN_UNPROVED"
                entry["counterexample"] = None
        sites_out.append(entry)

    if not sites_out:
        raise AbstractInterpError(
            "Program contains zero array_access, div, or top-level safety checks to certify."
        )

    all_inductive = r_oct["all_loops_inductive"]
    if all_safe and all_inductive:
        overall = "SAFE_CERTIFIED"
    elif any_cex_verified:
        overall = "UNSAFE_COUNTEREXAMPLE_FOUND"
    else:
        overall = "INCONCLUSIVE"

    loops_clean = [
        {k: v for k, v in lc.items() if k != "invariant_state_obj"}
        for lc in r_oct["loop_invariants"].values()
    ]

    return {
        "ok": True,
        "action": "array_bounds_and_divzero_safety_cert",
        "program_name": prog["name"],
        "overall_verdict": overall,
        "all_sites_proved_safe": all_safe,
        "all_loop_invariants_inductive": all_inductive,
        "sites_total": len(sites_out),
        "sites_proved_safe": sum(1 for s in sites_out if s["proved_safe"]),
        "sites_unsafe_counterexample": sum(1 for s in sites_out if s["verdict"] == "UNSAFE_COUNTEREXAMPLE_VERIFIED"),
        "sites_proved_by_octagon_only": [s["id"] for s in sites_out if s["octagon_relational_advantage"]],
        "safety_sites": sites_out,
        "inductive_loop_certificates": loops_clean,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ===========================================================================
# Action 4: interval_vs_octagon_precision_audit
# ===========================================================================


def _interval_width_metric(lo: Fraction | None, hi: Fraction | None) -> tuple[int, Fraction]:
    """Comparable measure of interval tightness: (is_infinite_flag, width)."""
    if lo is None or hi is None:
        return (1, Fraction(0))
    return (0, hi - lo)


def interval_vs_octagon_precision_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Strict refinement gamma(Oct) <= gamma(Int) & randomized concrete-trace soundness audit."""
    _validate_allowed_keys(
        params,
        frozenset({"program", "benchmark", "input_ranges", "num_traces", "seed", "domain_mode", "max_concrete_steps"}),
        "interval_vs_octagon_precision_audit",
    )
    domain_mode = str(params.get("domain_mode", "integer"))
    if domain_mode not in ("integer", "rational"):
        raise AbstractInterpError("Parameter 'domain_mode' must be 'integer' or 'rational'.")
    num_traces = _assert_int_range(params.get("num_traces", DEFAULT_NUM_TRACES), 1, MAX_NUM_TRACES, "num_traces")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    max_steps = _assert_int_range(params.get("max_concrete_steps", DEFAULT_CONCRETE_STEPS), 10, MAX_CONCRETE_STEPS, "max_concrete_steps")

    default_ranges: dict[str, tuple[int, int]] = {}
    if "program" in params and params["program"] is not None:
        raw_prog = params["program"]
    else:
        bench_name = str(params.get("benchmark", "cancellation_x_eq_y"))
        raw_prog, default_ranges = _builtin_precision_benchmark(bench_name)

    prog = _validate_and_normalize_program(raw_prog)
    variables: tuple[str, ...] = prog["variables"]

    r_int = analyze_program_abstract(prog, domain="interval", domain_mode=domain_mode)
    r_oct = analyze_program_abstract(prog, domain="octagon", domain_mode=domain_mode)

    int_post: IntervalDomain = r_int["post_state_obj"]
    oct_post: OctagonDomain = r_oct["post_state_obj"]
    oct_proj: IntervalDomain = oct_post.to_interval_domain()

    # 1. Algebraic strict refinement check: gamma(Oct) <= gamma(Int) at post-state and every loop head
    post_refines = oct_proj.is_le(int_post)
    loop_refines = True
    strictly_tighter_vars: list[str] = []
    if not oct_post.is_bottom and not int_post.is_bottom:
        for v in variables:
            m_oct = _interval_width_metric(oct_proj.lo[v], oct_proj.hi[v])
            m_int = _interval_width_metric(int_post.lo[v], int_post.hi[v])
            if m_oct < m_int:
                strictly_tighter_vars.append(v)
    for lid, lc_oct in r_oct["loop_invariants"].items():
        if lid in r_int["loop_invariants"]:
            li_oct = lc_oct["invariant_state_obj"].to_interval_domain()
            li_int = r_int["loop_invariants"][lid]["invariant_state_obj"]
            if not li_oct.is_le(li_int):
                loop_refines = False
            if not li_oct.is_bottom and not li_int.is_bottom:
                for v in variables:
                    if _interval_width_metric(li_oct.lo[v], li_oct.hi[v]) < _interval_width_metric(
                        li_int.lo[v], li_int.hi[v]
                    ):
                        if v not in strictly_tighter_vars:
                            strictly_tighter_vars.append(v)

    # 2. Sample concrete initial inputs satisfying preconditions & execute concrete interpreter
    pre_oct = OctagonDomain.top(variables, domain_mode).guard_all(prog["preconditions"])
    pre_int = pre_oct.to_interval_domain()
    user_ranges: dict[str, tuple[int, int]] = dict(default_ranges)
    if "input_ranges" in params and params["input_ranges"] is not None:
        raw_ir = params["input_ranges"]
        if not isinstance(raw_ir, Mapping):
            raise AbstractInterpError("Parameter 'input_ranges' must be a dict {var: [lo, hi]}.")
        for k, rng_v in raw_ir.items():
            vn = _validate_var_name(k, "input_ranges key")
            if vn not in variables:
                raise AbstractInterpError(f"Unknown variable {vn!r} in 'input_ranges'.")
            if not isinstance(rng_v, (list, tuple)) or len(rng_v) != 2:
                raise AbstractInterpError(f"Range for {vn!r} must be [lo, hi].")
            lo_r = _assert_int_range(rng_v[0], -100_000, 100_000, f"input_ranges[{vn}][0]")
            hi_r = _assert_int_range(rng_v[1], lo_r, 100_000, f"input_ranges[{vn}][1]")
            user_ranges[vn] = (lo_r, hi_r)

    rng = np.random.default_rng(seed)
    traces_executed = 0
    states_checked = 0
    oct_contained = 0
    int_contained = 0
    violations: list[dict[str, Any]] = []
    emp_min: dict[str, Fraction] = {}
    emp_max: dict[str, Fraction] = {}

    # Seed first sample from exact precondition SAT witness if satisfiable
    first_wit = pre_oct.extract_sat_witness() if not pre_oct.is_bottom else None
    attempts = 0
    max_attempts = num_traces * 4
    while traces_executed < num_traces and attempts < max_attempts:
        attempts += 1
        if attempts == 1 and first_wit is not None:
            init_env = dict(first_wit)
        else:
            init_env = {}
            for v in variables:
                if v in user_ranges:
                    lo_i, hi_i = user_ranges[v]
                else:
                    plo = pre_int.lo[v] if not pre_int.is_bottom else None
                    phi = pre_int.hi[v] if not pre_int.is_bottom else None
                    lo_i = max(-100, int(plo)) if plo is not None else -20
                    hi_i = min(100, int(phi)) if phi is not None else 20
                    if lo_i > hi_i:
                        lo_i, hi_i = hi_i, lo_i
                if attempts == 2:
                    val_i = lo_i
                elif attempts == 3:
                    val_i = hi_i
                else:
                    val_i = int(rng.integers(lo_i, hi_i + 1))
                init_env[v] = Fraction(val_i)
        sim = execute_concrete_program(prog, init_env, domain_mode=domain_mode, max_steps=max_steps, nondet_rng=rng)
        if not sim["precondition_satisfied"] or sim["aborted_assume"] or sim["step_limit_hit"]:
            continue
        traces_executed += 1
        # Check every loop-head concrete state against BOTH loop invariants
        for lid, c_states in sim["loop_head_states"].items():
            o_inv = r_oct["loop_invariants"][lid]["invariant_state_obj"]
            i_inv = r_int["loop_invariants"][lid]["invariant_state_obj"]
            for cs in c_states:
                states_checked += 1
                in_o = o_inv.contains_point(cs)
                in_i = i_inv.contains_point(cs)
                if in_o:
                    oct_contained += 1
                if in_i:
                    int_contained += 1
                if not in_o or not in_i:
                    violations.append({"point": f"loop:{lid}", "in_oct": in_o, "in_int": in_i})
        # Check exit concrete state
        if sim["exit_state"] is not None:
            ex = sim["exit_state"]
            states_checked += 1
            in_o = oct_post.contains_point(ex)
            in_i = int_post.contains_point(ex)
            if in_o:
                oct_contained += 1
            if in_i:
                int_contained += 1
            if not in_o or not in_i:
                violations.append({"point": "exit", "in_oct": in_o, "in_int": in_i})
            for v in variables:
                pv = ex[v]
                if v not in emp_min or pv < emp_min[v]:
                    emp_min[v] = pv
                if v not in emp_max or pv > emp_max[v]:
                    emp_max[v] = pv

    oct_rate = (oct_contained / states_checked) if states_checked > 0 else 1.0
    int_rate = (int_contained / states_checked) if states_checked > 0 else 1.0
    int_proved = {a["id"] for a in r_int["in_body_assertions"] + r_int["post_assertions"] if a["proved"]}
    oct_proved = {a["id"] for a in r_oct["in_body_assertions"] + r_oct["post_assertions"] if a["proved"]}

    return {
        "ok": True,
        "action": "interval_vs_octagon_precision_audit",
        "program_name": prog["name"],
        "variables": list(variables),
        "strict_refinement_post_verified": post_refines,
        "strict_refinement_loops_verified": loop_refines,
        "strict_refinement_verified": bool(post_refines and loop_refines),
        "strictly_tighter_variables": sorted(strictly_tighter_vars),
        "relational_constraints_discovered": oct_post.count_strict_relational_constraints()
        + sum(
            lc["invariant_state_obj"].count_strict_relational_constraints()
            for lc in r_oct["loop_invariants"].values()
        ),
        "octagon_only_proved_assertions": sorted(oct_proved - int_proved),
        "interval_post_intervals": int_post.to_intervals_dict(),
        "octagon_post_intervals": oct_post.to_intervals_dict(),
        "octagon_post_constraints": oct_post.canonical_constraints(),
        "empirical_concrete_envelope": {
            v: {"lo": _frac_to_json(emp_min[v]), "hi": _frac_to_json(emp_max[v])}
            for v in variables
            if v in emp_min
        },
        "concrete_trace_audit": {
            "seed": seed,
            "traces_requested": num_traces,
            "traces_executed": traces_executed,
            "concrete_states_checked": states_checked,
            "octagon_contained_count": oct_contained,
            "interval_contained_count": int_contained,
            "octagon_containment_rate": round(oct_rate, 6),
            "interval_containment_rate": round(int_rate, 6),
            "soundness_violation_count": len(violations),
            "soundness_100pct_verified": bool(traces_executed > 0 and states_checked > 0 and len(violations) == 0),
        },
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ===========================================================================
# Action 5: affine_polyhedra_fourier_motzkin_projection
# ===========================================================================


def _parse_polyhedron_Ab(
    variables: tuple[str, ...],
    params: Mapping[str, Any],
) -> tuple[list[list[Fraction]], list[Fraction]]:
    n = len(variables)
    var_set = set(variables)
    var_idx = {v: i for i, v in enumerate(variables)}
    A: list[list[Fraction]] = []
    b: list[Fraction] = []

    if "A" in params or "b" in params:
        raw_A = params.get("A")
        raw_b = params.get("b")
        if not isinstance(raw_A, (list, tuple)) or not isinstance(raw_b, (list, tuple)):
            raise AbstractInterpError("Both 'A' (list of rows) and 'b' (list of scalars) must be provided together.")
        if len(raw_A) != len(raw_b):
            raise AbstractInterpError(f"Dimension mismatch: len(A)={len(raw_A)} != len(b)={len(raw_b)}.")
        if len(raw_A) > MAX_POLY_CONSTRAINTS:
            raise AbstractInterpError(f"Polyhedron constraints exceed cap ({MAX_POLY_CONSTRAINTS}).")
        for r_i, (row, bi) in enumerate(zip(raw_A, raw_b)):
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise AbstractInterpError(f"Row A[{r_i}] must have length {n}.")
            a_row = [_parse_exact_fraction(v, f"A[{r_i}][{c_i}]") for c_i, v in enumerate(row)]
            b_val = _parse_exact_fraction(bi, f"b[{r_i}]")
            assert all(x is not None for x in a_row) and b_val is not None
            A.append([x for x in a_row if x is not None])
            b.append(b_val)

    if "constraints" in params and params["constraints"] is not None:
        raw_cs = params["constraints"]
        if not isinstance(raw_cs, (list, tuple)):
            raise AbstractInterpError("Parameter 'constraints' must be a list.")
        for item in raw_cs:
            for c in parse_affine_constraints(item, var_set):
                if c.op == "!=":
                    raise AbstractInterpError("Polyhedron A x <= b does not accept non-convex '!=' constraints.")
                for terms, rhs in _expand_constraint_to_le(c, "rational"):
                    vec = [Fraction(0)] * n
                    for vn, cf in terms.items():
                        vec[var_idx[vn]] = cf
                    A.append(vec)
                    b.append(rhs)
                    if len(A) > MAX_POLY_CONSTRAINTS:
                        raise AbstractInterpError(f"Polyhedron constraints exceed cap ({MAX_POLY_CONSTRAINTS}).")

    if not A:
        raise AbstractInterpError("Provide non-empty 'constraints' or ('A', 'b') for the polyhedron.")
    return A, b


def affine_polyhedra_fourier_motzkin_projection_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Fraction Fourier-Motzkin elimination, LP redundancy pruning & Farkas witnesses."""
    _validate_allowed_keys(
        params,
        frozenset({"variables", "A", "b", "constraints", "eliminate_vars", "prune_redundant", "entailment_queries"}),
        "affine_polyhedra_fourier_motzkin_projection",
    )
    variables = _validate_var_list(params.get("variables"), MAX_POLY_VARS, "variables")
    A, b = _parse_polyhedron_Ab(variables, params)
    prune_red = _assert_bool(params.get("prune_redundant", True), "prune_redundant")

    raw_elim = params.get("eliminate_vars", [])
    if not isinstance(raw_elim, (list, tuple)):
        raise AbstractInterpError("Parameter 'eliminate_vars' must be a list of variable names.")
    elim_vars: list[str] = []
    for ev in raw_elim:
        vn = _validate_var_name(ev, "eliminate_vars")
        if vn not in variables:
            raise AbstractInterpError(f"Elimination variable {vn!r} not in declared variables.")
        if vn not in elim_vars:
            elim_vars.append(vn)

    # 1. Input polyhedron exact feasibility check (SAT witness or Farkas UNSAT certificate)
    lp_in = exact_lp_max(A, b, [Fraction(0)] * len(variables))
    input_sat = lp_in["status"] != "INFEASIBLE"
    input_sat_witness: dict[str, int | str] | None = None
    input_sat_verified = False
    input_unsat_farkas: list[dict[str, Any]] | None = None
    input_unsat_verified = False
    if input_sat:
        x_in = lp_in["x"]
        input_sat_verified = _verify_poly_point(A, b, x_in)
        input_sat_witness = {variables[j]: _frac_to_json(x_in[j]) for j in range(len(variables))}
    else:
        lam_u = lp_in["farkas"]
        input_unsat_verified = _verify_farkas_unsat(A, b, lam_u)
        input_unsat_farkas = [
            {"constraint_index": i, "multiplier": _frac_to_json(lam_u[i])}
            for i in range(len(lam_u))
            if lam_u[i] != 0
        ]

    # 2. Exact rational Fourier-Motzkin variable elimination & LP redundancy pruning
    fm = fourier_motzkin_eliminate_exact(variables, A, b, elim_vars, prune_redundant=prune_red)

    # Check projection extension soundness if satisfiable and kept_vars non-empty
    proj_sat_witness: dict[str, int | str] | None = None
    proj_soundness_verified = False
    if fm["satisfiable"]:
        kept_vars: list[str] = fm["kept_vars"]
        proj_rows = fm["rows"]
        prov_ok = bool(fm.get("all_provenance_verified", True))
        if kept_vars and proj_rows:
            A_p = [list(r["a_exact"]) for r in proj_rows]
            b_p = [r["b_exact"] for r in proj_rows]
            lp_p = exact_lp_max(A_p, b_p, [Fraction(0)] * len(kept_vars))
            if lp_p["status"] != "INFEASIBLE":
                xp = lp_p["x"]
                proj_sat_witness = {kept_vars[j]: _frac_to_json(xp[j]) for j in range(len(kept_vars))}
                # Verify xp actually extends back to a full point in original A x <= b!
                A_ext = [list(row) for row in A]
                b_ext = list(b)
                var_idx = {v: i for i, v in enumerate(variables)}
                for kv, val_k in zip(kept_vars, xp):
                    row_pos = [Fraction(1) if j == var_idx[kv] else Fraction(0) for j in range(len(variables))]
                    row_neg = [Fraction(-1) if j == var_idx[kv] else Fraction(0) for j in range(len(variables))]
                    A_ext.extend([row_pos, row_neg])
                    b_ext.extend([val_k, -val_k])
                lp_ext = exact_lp_max(A_ext, b_ext, [Fraction(0)] * len(variables))
                ext_ok = lp_ext["status"] != "INFEASIBLE" and _verify_poly_point(A, b, lp_ext["x"])
                proj_soundness_verified = bool(prov_ok and ext_ok)
        else:
            proj_soundness_verified = bool(prov_ok and input_sat)
    else:
        proj_soundness_verified = bool(fm.get("unsat_farkas_verified", False) and (not input_sat))

    # 3. Exact Farkas entailment queries against the input polyhedron A x <= b (and/or projected!)
    entailment_results: list[dict[str, Any]] = []
    raw_queries = params.get("entailment_queries", [])
    if raw_queries is not None:
        if not isinstance(raw_queries, (list, tuple)):
            raise AbstractInterpError("Parameter 'entailment_queries' must be a list.")
        if len(raw_queries) > 32:
            raise AbstractInterpError("Too many entailment queries (max 32).")
        var_set = set(variables)
        var_idx = {v: i for i, v in enumerate(variables)}
        for q_idx, raw_q in enumerate(raw_queries):
            q_constraints = parse_affine_constraints(raw_q, var_set)
            for qc in q_constraints:
                if qc.op == "!=":
                    raise AbstractInterpError("Entailment query cannot use '!='.")
                for terms, rhs in _expand_constraint_to_le(qc, "rational"):
                    c_vec = [Fraction(0)] * len(variables)
                    for vn, cf in terms.items():
                        c_vec[var_idx[vn]] = cf
                    lp_q = exact_lp_max(A, b, c_vec)
                    q_label = _format_poly_row(variables, c_vec, rhs)
                    if lp_q["status"] == "INFEASIBLE":
                        lam_q = lp_q["farkas"]
                        ver_q = _verify_farkas_unsat(A, b, lam_q)
                        entailment_results.append(
                            {
                                "query_index": q_idx,
                                "query": q_label,
                                "entailed": True,
                                "reason": "vacuously_entailed_infeasible_polyhedron",
                                "farkas_witness": [
                                    {"constraint_index": i, "multiplier": _frac_to_json(lam_q[i])}
                                    for i in range(len(lam_q))
                                    if lam_q[i] != 0
                                ],
                                "farkas_verified": ver_q,
                                "counterexample_point": None,
                                "counterexample_verified": False,
                            }
                        )
                    elif lp_q["status"] == "OPTIMAL" and lp_q["opt_value"] <= rhs:
                        lam_q = lp_q["farkas"]
                        ver_q = _verify_farkas_entailment(A, b, c_vec, rhs, lam_q)
                        entailment_results.append(
                            {
                                "query_index": q_idx,
                                "query": q_label,
                                "entailed": True,
                                "reason": "farkas_lemma_certificate",
                                "optimal_lhs_max": _frac_to_json(lp_q["opt_value"]),
                                "query_rhs": _frac_to_json(rhs),
                                "slack": _frac_to_json(rhs - lp_q["opt_value"]),
                                "farkas_witness": [
                                    {"constraint_index": i, "multiplier": _frac_to_json(lam_q[i])}
                                    for i in range(len(lam_q))
                                    if lam_q[i] != 0
                                ],
                                "farkas_verified": ver_q,
                                "counterexample_point": None,
                                "counterexample_verified": False,
                            }
                        )
                    else:
                        # Not entailed: construct exact concrete counterexample point x_cex!
                        if lp_q["status"] == "OPTIMAL":
                            x_cex = lp_q["x"]
                        else:
                            x_bfs = lp_q["x"]
                            ray = lp_q["ray"]
                            cur_v = sum((ci * xi for ci, xi in zip(c_vec, x_bfs)), Fraction(0))
                            ray_v = sum((ci * ri for ci, ri in zip(c_vec, ray)), Fraction(0))
                            step = Fraction(1)
                            if cur_v <= rhs and ray_v > 0:
                                step = Fraction(math.floor((rhs - cur_v) / ray_v) + 1)
                            x_cex = [xi + step * ri for xi, ri in zip(x_bfs, ray)]
                        lhs_cex = sum((ci * xi for ci, xi in zip(c_vec, x_cex)), Fraction(0))
                        cex_ok = _verify_poly_point(A, b, x_cex) and (lhs_cex > rhs)
                        entailment_results.append(
                            {
                                "query_index": q_idx,
                                "query": q_label,
                                "entailed": False,
                                "reason": "concrete_counterexample_violates_query",
                                "counterexample_lhs_value": _frac_to_json(lhs_cex),
                                "query_rhs": _frac_to_json(rhs),
                                "farkas_witness": None,
                                "farkas_verified": False,
                                "counterexample_point": {
                                    variables[j]: _frac_to_json(x_cex[j]) for j in range(len(variables))
                                },
                                "counterexample_verified": cex_ok,
                            }
                        )

    clean_proj_rows = [
        {
            "constraint": r["constraint"],
            "a": r["a"],
            "b": r["b"],
            "farkas_from_original": r["farkas_from_original"],
            "provenance_verified": r["provenance_verified"],
        }
        for r in fm["rows"]
    ]

    return {
        "ok": True,
        "action": "affine_polyhedra_fourier_motzkin_projection",
        "variables": list(variables),
        "eliminated_variables": elim_vars,
        "projected_variables": fm["kept_vars"],
        "input_constraint_count": len(A),
        "input_satisfiable": input_sat,
        "input_sat_witness": input_sat_witness,
        "input_sat_witness_verified": input_sat_verified,
        "input_unsat_farkas_witness": input_unsat_farkas,
        "input_unsat_farkas_verified": input_unsat_verified,
        "projected_satisfiable": fm["satisfiable"],
        "projected_sat_witness": proj_sat_witness,
        "raw_projected_count": fm["raw_projected_count"],
        "pruned_projected_count": fm["pruned_projected_count"],
        "projected_constraints": clean_proj_rows,
        "pruned_redundant_witnesses": fm["pruned_witnesses"],
        "all_pruned_witnesses_verified": all(w["verified"] for w in fm["pruned_witnesses"]),
        "projection_soundness_verified": proj_soundness_verified,
        "entailment_results": entailment_results,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ===========================================================================
# 15-Invariant Self-Certification Suite & SHA-256 Receipt Verification
# ===========================================================================


def certify_abstract_interpretation_octagon_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 15 deterministic mathematical invariants and optionally seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_val = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    safe_out = _validate_safe_out_path(str(out_path)) if out_path is not None else None

    # INV 01: Octagon strong closure (rational) & tight closure (integer) idempotence, coherence & SAT witness
    r1_rat = octagon_strong_closure_and_satisfiability_action(
        {
            "variables": ["x", "y", "z"],
            "domain_mode": "rational",
            "constraints": ["x - y <= 3", "y + z <= 5", "x >= 1", "z >= 0", "x + y <= 7"],
        }
    )
    r1_int = octagon_strong_closure_and_satisfiability_action(
        {
            "variables": ["x", "y"],
            "domain_mode": "integer",
            # x + y <= 3, x - y <= 2 => 2x <= 5 => integer tight closure forces x <= 2 (2x <= 4)!
            "constraints": ["x + y <= 3", "x - y <= 2", "x >= 0", "y >= 0"],
        }
    )
    inv01 = bool(
        r1_rat["satisfiable"]
        and r1_rat["coherent"]
        and r1_rat["triangle_closed"]
        and r1_rat["strengthening_closed"]
        and r1_rat["strong_closure_idempotent"]
        and r1_rat["sat_witness_verified"]
        and r1_int["satisfiable"]
        and r1_int["strong_closure_idempotent"]
        and r1_int["strengthening_closed"]
        and r1_int["intervals"]["x"]["hi"] == 2
        and r1_int["sat_witness_verified"]
    )

    # INV 02: Negative-cycle UNSAT witness (Q) AND Q-SAT / Z-UNSAT odd-bound tightening witness (Z)
    r2_neg = octagon_strong_closure_and_satisfiability_action(
        {
            "variables": ["x", "y", "z"],
            "domain_mode": "rational",
            "constraints": ["x - y <= 1", "y - z <= 1", "z - x <= -3"],
        }
    )
    r2_int_unsat = octagon_strong_closure_and_satisfiability_action(
        {
            "variables": ["x", "y"],
            "domain_mode": "integer",
            # In Q: (x=1/2, y=1/2) satisfies all 4! In Z: 2x<=1 => x<=0 and -2x<=-1 => x>=1 => UNSAT!
            "constraints": ["x + y <= 1", "x - y <= 0", "-x + y <= 0", "-x - y <= -1"],
        }
    )
    r2_rat_sat = octagon_strong_closure_and_satisfiability_action(
        {
            "variables": ["x", "y"],
            "domain_mode": "rational",
            "constraints": ["x + y <= 1", "x - y <= 0", "-x + y <= 0", "-x - y <= -1"],
        }
    )
    inv02 = bool(
        (not r2_neg["satisfiable"])
        and r2_neg["unsat_witness_type"] == "negative_cycle"
        and r2_neg["unsat_witness_verified"]
        and (not r2_int_unsat["satisfiable"])
        and r2_int_unsat["unsat_witness_type"] == "integer_odd_bound_tightening"
        and r2_int_unsat["unsat_witness_verified"]
        and r2_rat_sat["satisfiable"]
        and r2_rat_sat["sat_witness"] == {"x": "1/2", "y": "1/2"}
        and r2_rat_sat["sat_witness_verified"]
    )

    # INV 03: Octagon lattice ops (join, meet, widen, narrow, forget, assign, guard, entails)
    r3_ops = octagon_strong_closure_and_satisfiability_action(
        {
            "variables": ["x", "y"],
            "domain_mode": "integer",
            "constraints": ["x == 0", "y == 10"],
            "operations": [
                {"op": "join", "other_constraints": ["x == 1", "y == 9"]},
                {"op": "entails", "cond": "x + y == 10"},
                {"op": "widen", "other_constraints": ["0 <= x <= 2", "8 <= y <= 10", "x + y == 10"]},
                {"op": "entails", "cond": "x + y == 10"},
                {"op": "narrow", "other_constraints": ["0 <= x <= 10", "0 <= y <= 10", "x + y == 10"]},
                {"op": "entails", "cond": "0 <= y <= 10"},
                {"op": "assign", "var": "x", "expr": "x + 1"},
                {"op": "entails", "cond": "x + y == 11"},
                {"op": "forget", "var": "y"},
                {"op": "entails", "cond": "1 <= x <= 11"},
            ],
        }
    )
    inv03 = bool(
        r3_ops["ok"]
        and r3_ops["operation_results"][1]["entailed"] is True
        and r3_ops["operation_results"][3]["entailed"] is True
        and r3_ops["operation_results"][5]["entailed"] is True
        and r3_ops["operation_results"][7]["entailed"] is True
        and r3_ops["operation_results"][9]["entailed"] is True
        and r3_ops["operation_results"][8]["intervals"]["y"] == {"lo": "-inf", "hi": "+inf"}
    )

    # INV 04: Coupled countdown loop `i + j == n`, `0 <= i <= n`, `0 <= j <= n` (Octagon proves, Interval fails `j >= 0`)
    countdown_prog = {
        "name": "coupled_countdown_cert",
        "variables": ["n", "i", "j"],
        "init": [
            {"stmt": "assign", "var": "n", "expr": "10"},
            {"stmt": "assign", "var": "i", "expr": "0"},
            {"stmt": "assign", "var": "j", "expr": "n"},
        ],
        "body": [
            {
                "stmt": "while",
                "id": "main_loop",
                "cond": "i < n",
                "body": [
                    {"stmt": "assert", "id": "body_j_nonneg", "cond": "j >= 0"},
                    {"stmt": "assign", "var": "i", "expr": "i + 1"},
                    {"stmt": "assign", "var": "j", "expr": "j - 1"},
                ],
            }
        ],
        "assertions": [
            {"id": "post_i_range", "cond": "0 <= i <= n"},
            {"id": "post_sum", "cond": "i + j == n"},
            {"id": "post_j_range", "cond": "0 <= j <= n"},
        ],
    }
    r4 = loop_invariant_fixed_point_analyzer_action({"program": countdown_prog, "domains": ["interval", "octagon"]})
    r4_int_j_lo = r4["results"]["interval"]["post_intervals"]["j"]["lo"]
    r4_oct_j_lo = r4["results"]["octagon"]["post_intervals"]["j"]["lo"]
    inv04 = bool(
        r4["all_inductive_certificates_verified"]
        and r4["results"]["octagon"]["all_assertions_proved"] is True
        and r4["results"]["interval"]["all_assertions_proved"] is False
        and r4_int_j_lo == "-inf"
        and r4_oct_j_lo == 0
        and "post_j_range" in r4["comparison"]["assertions_proved_by_octagon_only"]
        and "body_j_nonneg" in r4["comparison"]["assertions_proved_by_octagon_only"]
        and r4["comparison"]["octagon_refines_interval_post"] is True
        and r4["comparison"]["octagon_refines_interval_all_loops"] is True
    )

    # INV 05: Symbolic-bound dual counter loop (`n >= 0`, `i == j`, `0 <= i <= n`) + diamond branch
    sym_loop_prog = {
        "name": "symbolic_dual_counter",
        "variables": ["n", "i", "j"],
        "preconditions": ["n >= 0"],
        "init": [
            {"stmt": "assign", "var": "i", "expr": "0"},
            {"stmt": "assign", "var": "j", "expr": "0"},
        ],
        "body": [
            {
                "stmt": "while",
                "id": "dual_loop",
                "cond": "i < n",
                "body": [
                    {"stmt": "assert", "id": "sync_ij", "cond": "i == j"},
                    {"stmt": "assign", "var": "i", "expr": "i + 1"},
                    {"stmt": "assign", "var": "j", "expr": "j + 1"},
                ],
            }
        ],
        "assertions": [
            {"id": "exit_i_eq_n", "cond": "i == n"},
            {"id": "exit_j_eq_n", "cond": "j == n"},
            {"id": "exit_i_nonneg", "cond": "0 <= i <= n"},
        ],
    }
    r5 = loop_invariant_fixed_point_analyzer_action({"program": sym_loop_prog, "domains": ["interval", "octagon"]})
    inv05 = bool(
        r5["all_inductive_certificates_verified"]
        and r5["results"]["octagon"]["all_assertions_proved"] is True
        and r5["results"]["interval"]["all_assertions_proved"] is False
        and "exit_i_eq_n" in r5["comparison"]["assertions_proved_by_octagon_only"]
        and "exit_j_eq_n" in r5["comparison"]["assertions_proved_by_octagon_only"]
    )

    # INV 06: Array bounds SAFE certification on two-pointer loop (`A[i]` and `A[j]` with `i + j == 15`)
    safe_arr_prog = {
        "name": "two_pointer_reverse_array_safe",
        "variables": ["n", "i", "j"],
        "init": [
            {"stmt": "assign", "var": "n", "expr": "16"},
            {"stmt": "assign", "var": "i", "expr": "0"},
            {"stmt": "assign", "var": "j", "expr": "15"},
        ],
        "body": [
            {
                "stmt": "while",
                "id": "rev_loop",
                "cond": "i < n",
                "body": [
                    {"stmt": "array_access", "id": "read_fwd", "array": "buf", "index": "i", "length": "n"},
                    {"stmt": "array_access", "id": "read_rev", "array": "buf", "index": "j", "length": "n"},
                    {"stmt": "assign", "var": "i", "expr": "i + 1"},
                    {"stmt": "assign", "var": "j", "expr": "j - 1"},
                ],
            }
        ],
    }
    r6 = array_bounds_and_divzero_safety_cert_action({"program": safe_arr_prog, "seed": seed_val})
    inv06 = bool(
        r6["overall_verdict"] == "SAFE_CERTIFIED"
        and r6["all_sites_proved_safe"] is True
        and r6["all_loop_invariants_inductive"] is True
        and "read_rev" in r6["sites_proved_by_octagon_only"]
    )

    # INV 07: Division-by-zero SAFE certification with relational branch guard `x - y != 0` and loop `i + 1`
    safe_div_prog = {
        "name": "relational_divzero_safe",
        "variables": ["x", "y", "i", "q"],
        "preconditions": ["0 <= x <= 50", "0 <= y <= 50"],
        "init": [{"stmt": "assign", "var": "i", "expr": "0"}],
        "body": [
            {
                "stmt": "if",
                "cond": "x > y",
                "then": [{"stmt": "div", "id": "div_pos_diff", "var": "q", "num": "x", "den": "x - y"}],
                "else": [
                    {
                        "stmt": "if",
                        "cond": "x < y",
                        "then": [{"stmt": "div", "id": "div_neg_diff", "var": "q", "num": "y", "den": "y - x"}],
                        "else": [{"stmt": "skip"}],
                    }
                ],
            },
            {
                "stmt": "while",
                "id": "div_loop",
                "cond": "i < 5",
                "body": [
                    {"stmt": "div", "id": "div_loop_step", "var": "q", "num": "100", "den": "i + 1"},
                    {"stmt": "assign", "var": "i", "expr": "i + 1"},
                ],
            },
        ],
    }
    r7 = array_bounds_and_divzero_safety_cert_action({"program": safe_div_prog, "seed": seed_val})
    inv07 = bool(
        r7["overall_verdict"] == "SAFE_CERTIFIED"
        and r7["sites_proved_safe"] == 3
        and "div_pos_diff" in r7["sites_proved_by_octagon_only"]
        and "div_neg_diff" in r7["sites_proved_by_octagon_only"]
    )

    # INV 08: UNSAFE off-by-one array OOB AND UNSAFE div-by-zero with concrete-verified counterexamples
    unsafe_arr_prog = {
        "name": "off_by_one_oob",
        "variables": ["n", "i"],
        "preconditions": ["1 <= n <= 5"],
        "init": [{"stmt": "assign", "var": "i", "expr": "0"}],
        "body": [
            {
                "stmt": "while",
                "id": "oob_loop",
                "cond": "i <= n",
                "body": [
                    {"stmt": "array_access", "id": "bad_acc", "array": "buf", "index": "i", "length": "n"},
                    {"stmt": "assign", "var": "i", "expr": "i + 1"},
                ],
            }
        ],
    }
    unsafe_div_prog = {
        "name": "reachable_div_zero",
        "variables": ["x", "y", "q"],
        "preconditions": ["0 <= x <= 10", "0 <= y <= 10"],
        "init": [],
        "body": [
            {
                "stmt": "if",
                "cond": "x >= y",
                "then": [{"stmt": "div", "id": "bad_div", "var": "q", "num": "42", "den": "x - y"}],
                "else": [{"stmt": "skip"}],
            }
        ],
    }
    r8_arr = array_bounds_and_divzero_safety_cert_action({"program": unsafe_arr_prog, "seed": seed_val})
    r8_div = array_bounds_and_divzero_safety_cert_action({"program": unsafe_div_prog, "seed": seed_val})
    inv08 = bool(
        r8_arr["overall_verdict"] == "UNSAFE_COUNTEREXAMPLE_FOUND"
        and r8_arr["safety_sites"][0]["verdict"] == "UNSAFE_COUNTEREXAMPLE_VERIFIED"
        and r8_arr["safety_sites"][0]["counterexample"]["counterexample_verified"] is True
        and r8_div["overall_verdict"] == "UNSAFE_COUNTEREXAMPLE_FOUND"
        and r8_div["safety_sites"][0]["verdict"] == "UNSAFE_COUNTEREXAMPLE_VERIFIED"
        and r8_div["safety_sites"][0]["counterexample"]["counterexample_verified"] is True
    )

    # INV 09: Precision audit (`x = y; y = x - y`, countdown loop, rate limiter) + 600 concrete trace checks
    r9_cancel = interval_vs_octagon_precision_audit_action(
        {"benchmark": "cancellation_x_eq_y", "num_traces": 200, "seed": seed_val}
    )
    r9_loop = interval_vs_octagon_precision_audit_action(
        {"benchmark": "coupled_countdown_loop", "num_traces": 200, "seed": seed_val + 1}
    )
    r9_rate = interval_vs_octagon_precision_audit_action(
        {"benchmark": "rate_limiter_branch", "num_traces": 200, "seed": seed_val + 2}
    )
    inv09 = bool(
        r9_cancel["strict_refinement_verified"]
        and r9_cancel["octagon_post_intervals"]["y"] == {"lo": 0, "hi": 0}
        and r9_cancel["interval_post_intervals"]["y"] == {"lo": -200, "hi": 200}
        and r9_cancel["concrete_trace_audit"]["soundness_100pct_verified"]
        and r9_loop["strict_refinement_verified"]
        and r9_loop["concrete_trace_audit"]["soundness_100pct_verified"]
        and r9_rate["strict_refinement_verified"]
        and r9_rate["octagon_post_intervals"]["d"] == {"lo": -10, "hi": 10}
        and r9_rate["concrete_trace_audit"]["soundness_100pct_verified"]
    )

    # INV 10: Exact rational Fourier-Motzkin 4-var -> 2-var projection with Farkas provenance
    r10 = affine_polyhedra_fourier_motzkin_projection_action(
        {
            "variables": ["x", "y", "u", "v"],
            "constraints": [
                "u >= 0",
                "v >= 0",
                "u + v <= 4",
                "x - u - 2*v <= 1",
                "-x + u + 2*v <= -1",
                "y - 2*u - v <= 0",
                "-y + 2*u + v <= 0",
            ],
            "eliminate_vars": ["u", "v"],
            "prune_redundant": True,
        }
    )
    inv10 = bool(
        r10["input_satisfiable"]
        and r10["input_sat_witness_verified"]
        and r10["projected_satisfiable"]
        and r10["projected_variables"] == ["x", "y"]
        and r10["projection_soundness_verified"]
        and r10["pruned_projected_count"] > 0
        and all(c["provenance_verified"] for c in r10["projected_constraints"])
    )

    # INV 11: Redundancy pruning + Farkas entailment witness + non-entailed counterexample + Farkas UNSAT
    r11_ent = affine_polyhedra_fourier_motzkin_projection_action(
        {
            "variables": ["x", "y"],
            "constraints": [
                "x >= 0",
                "y >= 0",
                "x + y <= 10",
                "2*x + y <= 16",
                # Strictly redundant inequalities (parallel + non-parallel conic combinations!):
                "x + y <= 15",
                "3*x + 2*y <= 30",
                "x <= 8",
            ],
            "eliminate_vars": [],
            "prune_redundant": True,
            "entailment_queries": [
                "3*x + 2*y <= 26",   # Entailed! (1*(x+y<=10) + 1*(2x+y<=16) => 3x+2y <= 26!)
                "x + y <= 9",        # NOT entailed (x=6, y=4 satisfies A x <= b and gives 10 > 9!)
            ],
        }
    )
    r11_unsat = affine_polyhedra_fourier_motzkin_projection_action(
        {
            "variables": ["x", "y"],
            "constraints": ["x + y <= 2", "-x <= -2", "-y <= -1"],
            "eliminate_vars": ["y"],
            "prune_redundant": True,
        }
    )
    inv11 = bool(
        r11_ent["raw_projected_count"] == 7
        and r11_ent["pruned_projected_count"] == 4
        and len(r11_ent["pruned_redundant_witnesses"]) == 3
        and r11_ent["all_pruned_witnesses_verified"]
        and r11_ent["entailment_results"][0]["entailed"] is True
        and r11_ent["entailment_results"][0]["farkas_verified"] is True
        and r11_ent["entailment_results"][1]["entailed"] is False
        and r11_ent["entailment_results"][1]["counterexample_verified"] is True
        and (not r11_unsat["input_satisfiable"])
        and r11_unsat["input_unsat_farkas_verified"] is True
        and (not r11_unsat["projected_satisfiable"])
        and r11_unsat["projection_soundness_verified"] is True
    )

    # INV 12: Fail-closed fuzzer contract & resource caps
    f_checks = [
        dispatch_abstract_interpretation_octagon_oracle()["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle(None)["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle({"action": "octagon_strong_closure_and_satisfiability", "params": None})["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle({"action": "unknown_action"})["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle(
            {"action": "octagon_strong_closure_and_satisfiability", "params": {"variables": [f"v{i}" for i in range(MAX_OCTAGON_VARS + 1)], "constraints": []}}
        )["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle(
            {"action": "octagon_strong_closure_and_satisfiability", "params": {"variables": ["x"], "constraints": ["x * x <= 1"]}}
        )["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle(
            {"action": "octagon_strong_closure_and_satisfiability", "params": {"variables": ["x"], "dbm_matrix": [[float("nan"), 0], [0, 0]]}}
        )["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle(
            {"action": "affine_polyhedra_fourier_motzkin_projection", "params": {"variables": ["x"], "A": [[1, 2]], "b": [3]}}
        )["ok"] is False,
        dispatch_abstract_interpretation_octagon_oracle(
            {"action": "certify_abstract_interpretation_octagon_suite", "params": {"out_path": "../../etc/passwd"}}
        )["ok"] is False,
    ]
    inv12 = all(f_checks)

    # INV 13: OpenAI Tool Schema & Bit-Exact Determinism
    schema = get_openai_tool_schema()
    r4_rep = loop_invariant_fixed_point_analyzer_action({"program": countdown_prog, "domains": ["interval", "octagon"]})
    inv13 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and _strict_dumps(r4_rep) == _strict_dumps(r4)
        and len(_strict_dumps(schema)) > 100
    )

    # INV 14: Exact Rational Polyhedra 3-variable symbolic loop invariant `i + j == n, 0 <= j <= n`
    sym_sum_prog = {
        "name": "symbolic_n_coupled_countdown_polyhedra",
        "variables": ["n", "i", "j"],
        "preconditions": ["n >= 0"],
        "init": [
            {"stmt": "assign", "var": "i", "expr": "0"},
            {"stmt": "assign", "var": "j", "expr": "n"},
        ],
        "body": [
            {
                "stmt": "while",
                "id": "sym_loop",
                "cond": "i < n",
                "body": [
                    {"stmt": "assert", "id": "sym_sum_inv", "cond": "i + j == n"},
                    {"stmt": "assert", "id": "sym_j_pos", "cond": "j >= 1"},
                    {"stmt": "assign", "var": "i", "expr": "i + 1"},
                    {"stmt": "assign", "var": "j", "expr": "j - 1"},
                ],
            }
        ],
        "assertions": [
            {"id": "sym_post_sum", "cond": "i + j == n"},
            {"id": "sym_post_j_zero", "cond": "j == 0"},
            {"id": "sym_post_i_eq_n", "cond": "i == n"},
        ],
    }
    r14 = loop_invariant_fixed_point_analyzer_action(
        {"program": sym_sum_prog, "domains": ["interval", "polyhedra"], "widen_delay": 1}
    )
    inv14 = bool(
        r14["all_inductive_certificates_verified"]
        and r14["results"]["polyhedra"]["all_assertions_proved"] is True
        and r14["results"]["interval"]["all_assertions_proved"] is False
    )

    # INV 15: Owner-Sovereign Zero Weight Mutation & Bounded Runtime Budget
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    owner_doc = owner_sovereign_contract()
    inv15 = bool(
        validate_owner_sovereign_contract(owner_doc)
        and owner_doc["base_weight_mutation"] == 0.0
        and elapsed_ms < 5000.0
    )

    checks = {
        "inv01_octagon_strong_closure_idempotence_coherence_rational_and_integer": inv01,
        "inv02_octagon_negative_cycle_and_integer_odd_bound_unsat_witnesses": inv02,
        "inv03_octagon_lattice_ops_join_meet_widen_narrow_forget_transfer": inv03,
        "inv04_loop_invariant_coupled_countdown_octagon_proves_interval_fails": inv04,
        "inv05_loop_invariant_symbolic_dual_counter_octagon_inductive_cert": inv05,
        "inv06_array_bounds_safe_two_pointer_loop_inductive_cert": inv06,
        "inv07_divzero_safe_relational_branch_and_loop_cert": inv07,
        "inv08_unsafe_array_oob_and_divzero_verified_counterexamples": inv08,
        "inv09_precision_audit_x_eq_y_cancellation_and_600_trace_soundness": inv09,
        "inv10_fourier_motzkin_4var_to_2var_exact_q_farkas_provenance": inv10,
        "inv11_polyhedra_redundancy_pruning_farkas_entailment_and_unsat": inv11,
        "inv12_fuzzer_fail_closed_validation_and_resource_caps": inv12,
        "inv13_openai_tool_schema_and_bit_exact_determinism": inv13,
        "inv14_polyhedra_symbolic_3var_loop_invariant_i_plus_j_eq_n": inv14,
        "inv15_owner_sovereign_zero_weight_mutation_and_runtime_budget": inv15,
    }
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    summary = {
        "octagon_integer_tightened_x_hi": r1_int["intervals"]["x"]["hi"],
        "negative_cycle_total_weight": r2_neg["unsat_witness"]["total_weight"],
        "integer_unsat_tightened_sum": r2_int_unsat["unsat_witness"]["tightened_sum"],
        "countdown_octagon_only_proved": len(r4["comparison"]["assertions_proved_by_octagon_only"]),
        "countdown_interval_j_lo": r4_int_j_lo,
        "countdown_octagon_j_lo": r4_oct_j_lo,
        "array_safe_sites_proved": r6["sites_proved_safe"],
        "divzero_safe_sites_proved": r7["sites_proved_safe"],
        "precision_traces_total_checked": (
            r9_cancel["concrete_trace_audit"]["concrete_states_checked"]
            + r9_loop["concrete_trace_audit"]["concrete_states_checked"]
            + r9_rate["concrete_trace_audit"]["concrete_states_checked"]
        ),
        "precision_soundness_violations": (
            r9_cancel["concrete_trace_audit"]["soundness_violation_count"]
            + r9_loop["concrete_trace_audit"]["soundness_violation_count"]
            + r9_rate["concrete_trace_audit"]["soundness_violation_count"]
        ),
        "fm_4var_to_2var_pruned_count": r10["pruned_projected_count"],
        "poly_pruned_redundant_count": len(r11_ent["pruned_redundant_witnesses"]),
        "poly_symbolic_3var_proved": r14["results"]["polyhedra"]["all_assertions_proved"],
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "seed": seed_val,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_doc,
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if safe_out is not None:
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return _sanitize_for_strict_json(receipt)


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Verify SHA-256 tamper-evident integrity and invariant completeness of a cert receipt."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"ok": False, "verified": False, "error": f"Receipt file not found: {p}"}
        doc = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"ok": False, "verified": False, "error": "Invalid receipt argument."}

    if not isinstance(doc, dict) or "payload" not in doc:
        return {"ok": False, "verified": False, "error": "Receipt missing 'payload'."}

    expected_payload_sha = _canonical_sha256(doc["payload"])
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    payload_ok = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

    expected_receipt_sha = _canonical_sha256(doc)
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    receipt_ok = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_ok = bool(
        doc["payload"].get("all_invariants_passed") is True
        and doc["payload"].get("invariants_passed", 0) >= 12
        and doc["payload"].get("invariants_passed") == doc["payload"].get("invariants_total")
    )
    verified = bool(payload_ok and receipt_ok and owner_ok and invariants_ok)
    return {
        "ok": verified,
        "verified": verified,
        "payload_sha256_valid": payload_ok,
        "receipt_sha256_valid": receipt_ok,
        "owner_sovereign_valid": owner_ok,
        "invariants_passed": doc["payload"].get("invariants_passed"),
        "invariants_total": doc["payload"].get("invariants_total"),
        "receipt_sha256": claimed_receipt_sha,
    }


# ===========================================================================
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ===========================================================================


ABSTRACT_INTERPRETATION_OCTAGON_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #136 / Super-Engine #90: Cousot Abstract Interpretation Program Verifier "
            "implementing Interval, Antoine Miné Octagon (±x_i ± x_j <= c over 2n x 2n DBM "
            "with Floyd-Warshall + Miné strengthening + integer even-bound tightening, "
            "negative-cycle & integer UNSAT witnesses, join/meet/widen/narrow/forget/transfer), "
            "widening+narrowing loop invariant fixed-point analyzer with post-fixed-point "
            "inductiveness certificates F(X*) <= X*, array-bounds & div-zero safety certifier "
            "with concrete counterexample witnesses, Interval-vs-Octagon concrete-trace precision "
            "auditor, and exact rational Fraction Fourier-Motzkin / Simplex / Farkas polyhedra."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Abstract interpretation / Octagon / Polyhedra verification action.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object (never null).",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = ABSTRACT_INTERPRETATION_OCTAGON_SCHEMA
TOOL_SCHEMA = ABSTRACT_INTERPRETATION_OCTAGON_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a defensive deep copy of the OpenAI tool schema."""
    return copy.deepcopy(ABSTRACT_INTERPRETATION_OCTAGON_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def dispatch_abstract_interpretation_octagon_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed single-argument dispatcher for Tool #136 / Super-Engine #90."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response(
                "Missing required argument 'payload' (dict or JSON object with 'action').",
                code="MISSING_PARAMS",
            )
        if payload is None:
            return _error_response(
                "Argument 'payload' must be a dict or JSON object, not None.",
                code="INVALID_PARAMS",
            )

        if isinstance(payload, str):
            raw_bytes = payload.encode("utf-8", errors="strict")
            if len(raw_bytes) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        raw_action = parsed_args.get("action")
        if raw_action is None:
            return _error_response("Missing required string field 'action'.", code="MISSING_ACTION")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
        chosen = raw_action.strip()
        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response(
                    "Field 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response(
                        "JSON 'params' exceeds MAX_JSON_ARG_BYTES.",
                        action=action_name,
                        code="PAYLOAD_TOO_LARGE",
                    )
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response(
                        "Field 'params' must decode to a JSON object.",
                        action=action_name,
                        code="INVALID_PARAMS",
                    )
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k != "action"}

        _validate_input_tree(p_dict)

        if action_name == "octagon_strong_closure_and_satisfiability":
            res = octagon_strong_closure_and_satisfiability_action(p_dict)
        elif action_name == "loop_invariant_fixed_point_analyzer":
            res = loop_invariant_fixed_point_analyzer_action(p_dict)
        elif action_name == "array_bounds_and_divzero_safety_cert":
            res = array_bounds_and_divzero_safety_cert_action(p_dict)
        elif action_name == "interval_vs_octagon_precision_audit":
            res = interval_vs_octagon_precision_audit_action(p_dict)
        elif action_name == "affine_polyhedra_fourier_motzkin_projection":
            res = affine_polyhedra_fourier_motzkin_projection_action(p_dict)
        else:
            _validate_allowed_keys(
                p_dict, frozenset({"out_path", "seed"}), "certify_abstract_interpretation_octagon_suite"
            )
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_abstract_interpretation_octagon_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_abstract_interpretation_octagon_suite",
                "receipt": cert,
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        res.setdefault("module", MODULE_NAME)
        res.setdefault("tool_name", TOOL_NAME)
        res.setdefault("tool_number", TOOL_NUMBER)
        res.setdefault("engine_number", ENGINE_NUMBER)
        res.setdefault("schema_version", SCHEMA_VERSION)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (AbstractInterpError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_abstract_interpretation_octagon_oracle = dispatch_abstract_interpretation_octagon_oracle
run_tool = dispatch_abstract_interpretation_octagon_oracle
execute_tool = dispatch_abstract_interpretation_octagon_oracle
certify_oracle = certify_abstract_interpretation_octagon_oracle


# ===========================================================================
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ===========================================================================


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-49B — Tool #136 / Super-Engine #90: Cousot Abstract Interpretation "
            "(Interval, Antoine Miné Octagon ±x_i ± x_j <= c DBM & Exact Rational "
            "Fourier-Motzkin / Farkas Polyhedra Program Verifier)."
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
        help="Run full 15-invariant certification and seal audits/abstract_interpretation_octagon_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling schema JSON.")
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
    args = parser.parse_args(argv)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt or str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        ver = verify_certification_receipt(target)
        print(_strict_dumps(ver, indent=2))
        return 0 if ver.get("verified") else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out) if args.out else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
        receipt = certify_abstract_interpretation_octagon_oracle(out_path=out_p, seed=args.seed)
        compact = {
            "ok": receipt["payload"]["all_invariants_passed"],
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "out_path": str(out_p),
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(compact, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    if args.demo or args.command == "demo":
        receipt = certify_abstract_interpretation_octagon_oracle(out_path=None, seed=args.seed)
        print(
            _strict_dumps(
                {
                    "ok": receipt["payload"]["all_invariants_passed"],
                    "invariants_passed": receipt["payload"]["invariants_passed"],
                    "invariants_total": receipt["payload"]["invariants_total"],
                    "summary": receipt["payload"]["summary"],
                    "receipt_sha256": receipt["receipt_sha256"],
                },
                indent=2,
            )
        )
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action value.", code="MISSING_ACTION"), indent=2))
            return 2
        res = dispatch_abstract_interpretation_octagon_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "ABSTRACT_INTERPRETATION_OCTAGON_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "AbstractInterpError",
    "AffineExpr",
    "AffineConstraint",
    "parse_affine_expr",
    "parse_affine_constraints",
    "IntervalDomain",
    "OctagonDomain",
    "PolyhedraDomain",
    "exact_lp_max",
    "fourier_motzkin_eliminate_exact",
    "analyze_program_abstract",
    "execute_concrete_program",
    "octagon_strong_closure_and_satisfiability_action",
    "loop_invariant_fixed_point_analyzer_action",
    "array_bounds_and_divzero_safety_cert_action",
    "interval_vs_octagon_precision_audit_action",
    "affine_polyhedra_fourier_motzkin_projection_action",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "get_openai_tool_schema",
    "dispatch_abstract_interpretation_octagon_oracle",
    "run_abstract_interpretation_octagon_oracle",
    "run_tool",
    "execute_tool",
    "certify_abstract_interpretation_octagon_oracle",
    "certify_oracle",
    "verify_certification_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
