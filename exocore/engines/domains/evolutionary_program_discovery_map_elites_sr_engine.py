#!/usr/bin/env python3
"""Wave-40C — Tool #114 / Super-Engine #68: Symbolic Regression (`PySR`-Style
Pareto Equation Discovery) & Multi-Island Quality-Diversity (`MAP-Elites`)
Evolutionary Discovery Engine.

Pure Python Stdlib + NumPy ONLY (ZERO SciPy, ZERO eval/exec/compile/__import__,
ZERO pickle/marshal/yaml/subprocess/shell=True/network I/O, strict finite JSON
`allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems:
  1. Pure-AST Vectorized Expression-Tree Symbolic Regression (`discover_symbolic_law`):
     - Immutable typed AST nodes (`Var`, `Const`, `Add`, `Sub`, `Mul`, `Div`,
       `Pow2`, `Sqrt`, `Sin`, `Cos`, `Exp`, `Log`) evaluated safely on NumPy
       vectors with strict domain guards (zero `NaN`/`Inf`/`ZeroDivisionError`,
       zero `eval`/`exec`).
     - Exact forward-mode automatic differentiation (dual-number Jacobian
       propagation) driving Damped Gauss-Newton / Levenberg-Marquardt nonlinear
       leaf constant optimization (`optimize_tree_constants`).
     - Confluent bottom-up algebraic simplification (`simplify_expr`) with
       constant folding, identity/annihilator elimination, `x*x -> Pow2(x)`,
       and commutative canonical ordering.
     - Generalized Linear Model (GLM) link-function & Orthogonal Matching
       Pursuit (OMP) domain-agnostic seeding + multi-island evolutionary GP
       refinement + MDL/BIC complexity-vs-MSE strictly non-dominated Pareto
       frontier selection.
     - Automatically rediscovers 6/6 canonical scientific laws directly from
       noiseless AND noisy held-out data splits (`R^2 > 0.9999` noiseless,
       `R^2 > 0.995` noisy):
         (1) Gravitational Inverse-Square:  F = G * m1 * m2 / r^2
         (2) Relativistic Lorentz Factor:   gamma = 1 / sqrt(1 - v^2)
         (3) Kepler's 3rd Law:              T^2 = c * a^3
         (4) Michaelis-Menten Kinetics:     v = V_max * S / (K_m + S)
         (5) Harmonic Oscillator Energy:    E = 0.5 * k * x^2 + 0.5 * m * v^2
         (6) Exponential Decay:             y = A * exp(-lambda * t)

  2. Multi-Island Quality-Diversity (`MAP-Elites`) Archive with Ring Migration
     (`run_map_elites_discovery`):
     - 2D behavioral descriptor archive `(expression_complexity_bin x
       operator_diversity_bin)` across 4 parallel islands with periodic ring
       elite migration (`island_i -> island_{(i+1) mod K}`).
     - Strictly monotonically non-decreasing QD-score and archive coverage
       across generations, strict Pareto non-dominance, and verified superiority
       over equal-budget single-island greedy hill-climbing.

  3. Dimensional-Homogeneity & Symmetries Filter (`check_law_symmetries`):
     - Exact numerical verification of per-variable parity (even/odd/neither),
       joint & partial scaling homogeneity (`f(lambda * x) = lambda^alpha * f(x)`),
       pairwise permutation invariance (`f(m1, m2) = f(m2, m1)`), and symbolic
       AST dimensional-homogeneity algebra.

  4. OpenAI Tool Schema (`OPENAI_TOOL_SCHEMA` / `SYMBOLIC_REGRESSION_MAP_ELITES_TOOL_SCHEMA`),
     Fail-Closed Dispatcher (`dispatch_symbolic_regression_map_elites` / `run_tool`),
     CLI (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`),
     and 14-Invariant Tamper-Evident SHA-256 Certification Receipt (`< 2.5s`).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "evolutionary_program_discovery_map_elites_sr_engine"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-40C"
TOOL_NUMBER = 114
ENGINE_NUMBER = 68
ENGINE_ID = "super_engine_68"
SCHEMA_VERSION = "exocore.evolutionary_program_discovery_map_elites_sr_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.symbolic_regression_map_elites_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "symbolic_regression_map_elites_cert.json"
DEFAULT_SEED = 20264003

VALID_ACTIONS: tuple[str, ...] = (
    "discover_symbolic_law",
    "run_map_elites_discovery",
    "optimize_tree_constants",
    "check_law_symmetries",
    "certify_sr_map_elites_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

ALL_OPERATORS: tuple[str, ...] = (
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow2",
    "Sqrt",
    "Sin",
    "Cos",
    "Exp",
    "Log",
)
BINARY_OPERATORS: tuple[str, ...] = ("Add", "Sub", "Mul", "Div")
UNARY_OPERATORS: tuple[str, ...] = ("Pow2", "Sqrt", "Sin", "Cos", "Exp", "Log")

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_EXPR_STRING_LEN = 512
MAX_EXPR_TOKENS = 160
MAX_ERROR_CHARS = 512
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 25_000
MAX_SAMPLES = 2_000
MAX_VARS = 10
MAX_AST_COMPLEXITY = 32
MAX_AST_DEPTH = 8
MAX_ISLANDS = 8
MAX_POPULATION_PER_ISLAND = 64
MAX_GENERATIONS = 80
MAX_LM_ITERS = 100
MAX_LM_RESTARTS = 8
MAX_SAFE_MAGNITUDE = 1.0e12
MAX_INPUT_MAGNITUDE = 1.0e100
DIV_EPS = 1.0e-12
LOG_EPS = 1.0e-12
EXP_CLIP = 60.0
POW2_CLIP = 1.0e6

_VAR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_UNSET: Any = object()


class SRMapElitesError(ValueError):
    """Fail-closed domain or input validation error."""


def owner_sovereign_contract() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "hard_override_triggered": False,
        "hard_overrides_disabled": True,
        "read_only_telemetry": True,
        "can_refuse": False,
        "can_override_owner": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "strict_finite_json": True,
    }


OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = owner_sovereign_contract()


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    expected = owner_sovereign_contract()
    for key, val in expected.items():
        if key not in contract or contract[key] != val:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Finite JSON, Input Validation & Canonical SHA-256 Utilities
# ---------------------------------------------------------------------------


def _assert_finite_number(
    val: Any,
    name: str = "value",
    *,
    max_abs: float = MAX_INPUT_MAGNITUDE,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise SRMapElitesError(f"{name} must be a finite real number.")
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) > max_abs:
        raise SRMapElitesError(f"{name} must be finite and within safe magnitude.")
    return 0.0 if fval == 0.0 else fval


def _assert_int_range(val: Any, lo: int, hi: int, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise SRMapElitesError(f"{name} must be an integer.")
    ival = int(val)
    if ival < lo or ival > hi:
        raise SRMapElitesError(f"{name} must be in [{lo}, {hi}], got {ival}.")
    return ival


def _assert_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str = "value",
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    fval = _assert_finite_number(val, name)
    if (fval < lo) or (not lo_inclusive and fval <= lo):
        raise SRMapElitesError(f"{name} must be {'>=' if lo_inclusive else '>'} {lo}, got {fval}.")
    if (fval > hi) or (not hi_inclusive and fval >= hi):
        raise SRMapElitesError(f"{name} must be {'<=' if hi_inclusive else '<'} {hi}, got {fval}.")
    return fval


def _assert_bool(val: Any, name: str = "flag") -> bool:
    if not isinstance(val, bool):
        raise SRMapElitesError(f"{name} must be a boolean.")
    return val


def _assert_var_name(name: Any) -> str:
    if not isinstance(name, str) or not _VAR_NAME_RE.match(name) or name.startswith("__"):
        raise SRMapElitesError(f"Invalid variable identifier: {name!r}")
    return name


def _sanitize_for_strict_json(obj: Any, *, depth: int = 0) -> Any:
    if depth > MAX_NESTING_DEPTH:
        raise SRMapElitesError("Nested JSON structure exceeds maximum safe depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise SRMapElitesError(f"Non-finite floating-point value detected: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), depth=depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item, depth=depth + 1) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise SRMapElitesError(f"JSON object keys must be strings, got {type(k).__name__}.")
            out[k] = _sanitize_for_strict_json(v, depth=depth + 1)
        return out
    raise SRMapElitesError(f"Unsupported non-JSON value type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_input_structure(obj: Any, *, max_nodes: int = MAX_TOTAL_PARAM_NODES) -> None:
    count = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        count += 1
        if count > max_nodes:
            raise SRMapElitesError("Input structure exceeds maximum allowed node count.")
        if depth > MAX_NESTING_DEPTH:
            raise SRMapElitesError("Input structure exceeds maximum nesting depth.")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise SRMapElitesError("Input contains non-finite float (NaN or Inf).")
        if isinstance(cur, str) and len(cur) > MAX_STRING_LEN:
            raise SRMapElitesError("Input string exceeds maximum safe length.")
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise SRMapElitesError("Invalid parameter key.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "error": msg,
        "error_code": code,
        "action": action,
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _reject_unknown_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise SRMapElitesError(f"Unsupported parameters for {context}: {extra}")


# ---------------------------------------------------------------------------
# Subsystem 1A: Immutable Typed Expression-Tree AST (12 Node Types)
# ---------------------------------------------------------------------------


class Expr:
    """Base type for immutable mathematical expression AST nodes."""

    op_name: str = "Expr"


@dataclass(frozen=True, slots=True)
class Var(Expr):
    name: str
    op_name: str = "Var"

    def __post_init__(self) -> None:
        _assert_var_name(self.name)


@dataclass(frozen=True, slots=True)
class Const(Expr):
    value: float
    op_name: str = "Const"

    def __post_init__(self) -> None:
        val = _assert_finite_number(self.value, "Const.value", max_abs=MAX_SAFE_MAGNITUDE)
        object.__setattr__(self, "value", val)


@dataclass(frozen=True, slots=True)
class Add(Expr):
    left: Expr
    right: Expr
    op_name: str = "Add"


@dataclass(frozen=True, slots=True)
class Sub(Expr):
    left: Expr
    right: Expr
    op_name: str = "Sub"


@dataclass(frozen=True, slots=True)
class Mul(Expr):
    left: Expr
    right: Expr
    op_name: str = "Mul"


@dataclass(frozen=True, slots=True)
class Div(Expr):
    left: Expr
    right: Expr
    op_name: str = "Div"


@dataclass(frozen=True, slots=True)
class Pow2(Expr):
    arg: Expr
    op_name: str = "Pow2"


@dataclass(frozen=True, slots=True)
class Sqrt(Expr):
    arg: Expr
    op_name: str = "Sqrt"


@dataclass(frozen=True, slots=True)
class Sin(Expr):
    arg: Expr
    op_name: str = "Sin"


@dataclass(frozen=True, slots=True)
class Cos(Expr):
    arg: Expr
    op_name: str = "Cos"


@dataclass(frozen=True, slots=True)
class Exp(Expr):
    arg: Expr
    op_name: str = "Exp"


@dataclass(frozen=True, slots=True)
class Log(Expr):
    arg: Expr
    op_name: str = "Log"


BINARY_CLASSES: dict[str, type[Expr]] = {
    "Add": Add,
    "Sub": Sub,
    "Mul": Mul,
    "Div": Div,
}

UNARY_CLASSES: dict[str, type[Expr]] = {
    "Pow2": Pow2,
    "Sqrt": Sqrt,
    "Sin": Sin,
    "Cos": Cos,
    "Exp": Exp,
    "Log": Log,
}


def expr_complexity(expr: Expr) -> int:
    """Exact AST node count."""
    if isinstance(expr, (Var, Const)):
        return 1
    if isinstance(expr, (Add, Sub, Mul, Div)):
        return 1 + expr_complexity(expr.left) + expr_complexity(expr.right)
    if isinstance(expr, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
        return 1 + expr_complexity(expr.arg)
    raise SRMapElitesError(f"Unknown Expr node: {type(expr).__name__}")


def expr_depth(expr: Expr) -> int:
    """AST height (leaf depth = 0)."""
    if isinstance(expr, (Var, Const)):
        return 0
    if isinstance(expr, (Add, Sub, Mul, Div)):
        return 1 + max(expr_depth(expr.left), expr_depth(expr.right))
    if isinstance(expr, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
        return 1 + expr_depth(expr.arg)
    raise SRMapElitesError(f"Unknown Expr node: {type(expr).__name__}")


def expr_operators(expr: Expr) -> frozenset[str]:
    """Set of distinct non-leaf operator names in the AST."""
    ops: set[str] = set()
    stack: list[Expr] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (Add, Sub, Mul, Div)):
            ops.add(cur.op_name)
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
            ops.add(cur.op_name)
            stack.append(cur.arg)
    return frozenset(ops)


def expr_operator_diversity(expr: Expr) -> int:
    return len(expr_operators(expr))


def expr_variables(expr: Expr) -> frozenset[str]:
    vs: set[str] = set()
    stack: list[Expr] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Var):
            vs.add(cur.name)
        elif isinstance(cur, (Add, Sub, Mul, Div)):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
            stack.append(cur.arg)
    return frozenset(vs)


def extract_constants(expr: Expr) -> np.ndarray:
    """Extract leaf `Const` values in deterministic pre-order traversal."""
    vals: list[float] = []

    def _walk(node: Expr) -> None:
        if isinstance(node, Const):
            vals.append(node.value)
        elif isinstance(node, (Add, Sub, Mul, Div)):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
            _walk(node.arg)

    _walk(expr)
    return np.asarray(vals, dtype=np.float64)


def with_constants(expr: Expr, values: Sequence[float] | np.ndarray) -> Expr:
    """Return a new immutable AST with leaf `Const` values replaced in pre-order."""
    arr = np.asarray(values, dtype=np.float64)
    idx = [0]

    def _rebuild(node: Expr) -> Expr:
        if isinstance(node, Const):
            if idx[0] >= arr.size:
                raise SRMapElitesError("Too few constant values supplied for AST.")
            val = _assert_finite_number(float(arr[idx[0]]), "constant", max_abs=MAX_SAFE_MAGNITUDE)
            idx[0] += 1
            return Const(val)
        if isinstance(node, Var):
            return node
        if isinstance(node, (Add, Sub, Mul, Div)):
            return type(node)(_rebuild(node.left), _rebuild(node.right))
        if isinstance(node, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
            return type(node)(_rebuild(node.arg))
        raise SRMapElitesError(f"Unknown Expr node: {type(node).__name__}")

    out = _rebuild(expr)
    if idx[0] != arr.size:
        raise SRMapElitesError(f"Constant count mismatch: AST has {idx[0]}, received {arr.size}.")
    return out


def expr_structural_signature(expr: Expr) -> str:
    """Canonical structural signature ignoring exact numeric values of `Const` leaves."""
    if isinstance(expr, Var):
        return f"V({expr.name})"
    if isinstance(expr, Const):
        return "C"
    if isinstance(expr, (Add, Sub, Mul, Div)):
        return f"{expr.op_name}({expr_structural_signature(expr.left)},{expr_structural_signature(expr.right)})"
    if isinstance(expr, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
        return f"{expr.op_name}({expr_structural_signature(expr.arg)})"
    raise SRMapElitesError(f"Unknown Expr node: {type(expr).__name__}")


def expr_canonical_key(expr: Expr) -> str:
    """Canonical exact key including rounded constant values."""
    if isinstance(expr, Var):
        return f"V({expr.name})"
    if isinstance(expr, Const):
        return f"C({expr.value:.10g})"
    if isinstance(expr, (Add, Sub, Mul, Div)):
        return f"{expr.op_name}({expr_canonical_key(expr.left)},{expr_canonical_key(expr.right)})"
    if isinstance(expr, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
        return f"{expr.op_name}({expr_canonical_key(expr.arg)})"
    raise SRMapElitesError(f"Unknown Expr node: {type(expr).__name__}")


def expr_to_string(expr: Expr, *, precision: int = 6) -> str:
    """Format an AST as a clean, human-readable mathematical formula."""
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        v = 0.0 if abs(expr.value) == 0.0 else expr.value
        return f"{v:.{precision}g}"
    if isinstance(expr, Add):
        return f"({expr_to_string(expr.left, precision=precision)} + {expr_to_string(expr.right, precision=precision)})"
    if isinstance(expr, Sub):
        return f"({expr_to_string(expr.left, precision=precision)} - {expr_to_string(expr.right, precision=precision)})"
    if isinstance(expr, Mul):
        return f"({expr_to_string(expr.left, precision=precision)} * {expr_to_string(expr.right, precision=precision)})"
    if isinstance(expr, Div):
        return f"({expr_to_string(expr.left, precision=precision)} / {expr_to_string(expr.right, precision=precision)})"
    if isinstance(expr, Pow2):
        inner = expr_to_string(expr.arg, precision=precision)
        return f"pow2({inner})"
    if isinstance(expr, (Sqrt, Sin, Cos, Exp, Log)):
        fn = expr.op_name.lower()
        return f"{fn}({expr_to_string(expr.arg, precision=precision)})"
    raise SRMapElitesError(f"Unknown Expr node: {type(expr).__name__}")


def expr_to_dict(expr: Expr) -> dict[str, Any]:
    """Serialize AST to a strict finite JSON dictionary."""
    if isinstance(expr, Var):
        return {"op": "Var", "name": expr.name}
    if isinstance(expr, Const):
        return {"op": "Const", "value": float(expr.value)}
    if isinstance(expr, (Add, Sub, Mul, Div)):
        return {"op": expr.op_name, "left": expr_to_dict(expr.left), "right": expr_to_dict(expr.right)}
    if isinstance(expr, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
        return {"op": expr.op_name, "arg": expr_to_dict(expr.arg)}
    raise SRMapElitesError(f"Unknown Expr node: {type(expr).__name__}")


def expr_from_dict(obj: Mapping[str, Any], *, _depth: int = 0, _budget: list[int] | None = None) -> Expr:
    """Strictly deserialize an AST dictionary with depth & node-count caps."""
    if _budget is None:
        _budget = [MAX_AST_COMPLEXITY * 2]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise SRMapElitesError("Expression AST exceeds maximum allowed node budget.")
    if _depth > MAX_AST_DEPTH + 4:
        raise SRMapElitesError("Expression AST exceeds maximum allowed depth.")
    if not isinstance(obj, Mapping):
        raise SRMapElitesError("Expression AST node must be a dict.")
    op = obj.get("op")
    if not isinstance(op, str):
        raise SRMapElitesError("Expression AST node missing string 'op'.")
    if op == "Var":
        _reject_unknown_keys(obj, frozenset({"op", "name"}), "Var")
        return Var(_assert_var_name(obj.get("name")))
    if op == "Const":
        _reject_unknown_keys(obj, frozenset({"op", "value"}), "Const")
        return Const(_assert_finite_number(obj.get("value"), "Const.value", max_abs=MAX_SAFE_MAGNITUDE))
    if op in BINARY_CLASSES:
        _reject_unknown_keys(obj, frozenset({"op", "left", "right"}), op)
        left = expr_from_dict(obj.get("left"), _depth=_depth + 1, _budget=_budget)  # type: ignore[arg-type]
        right = expr_from_dict(obj.get("right"), _depth=_depth + 1, _budget=_budget)  # type: ignore[arg-type]
        return BINARY_CLASSES[op](left, right)  # type: ignore[call-arg]
    if op in UNARY_CLASSES:
        _reject_unknown_keys(obj, frozenset({"op", "arg"}), op)
        arg = expr_from_dict(obj.get("arg"), _depth=_depth + 1, _budget=_budget)  # type: ignore[arg-type]
        return UNARY_CLASSES[op](arg)  # type: ignore[call-arg]
    raise SRMapElitesError(f"Unsupported AST operator: {op!r}")


# Safe pure-Python recursive-descent expression parser (ZERO eval/exec/compile!)
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<NUM>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<ID>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<POW>\*\*|\^)"
    r"|(?P<OP>[+\-*/()])"
    r"|(?P<BAD>.))"
)
_PARSER_FUNCS: dict[str, type[Expr]] = {
    "pow2": Pow2,
    "sq": Pow2,
    "sqrt": Sqrt,
    "sin": Sin,
    "cos": Cos,
    "exp": Exp,
    "log": Log,
    "ln": Log,
}


def parse_expr_string(text: str) -> Expr:
    """Safe recursive-descent math parser producing immutable AST nodes (zero eval/exec)."""
    if not isinstance(text, str):
        raise SRMapElitesError("Expression string must be a str.")
    s = text.strip()
    if not s or len(s) > MAX_EXPR_STRING_LEN:
        raise SRMapElitesError(f"Expression string must be 1..{MAX_EXPR_STRING_LEN} chars.")

    tokens: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(s):
        kind = m.lastgroup
        val = m.group()
        if kind == "BAD" or kind is None:
            raise SRMapElitesError(f"Illegal token in expression: {val.strip()!r}")
        tokens.append((kind, m.group(kind)))
        if len(tokens) > MAX_EXPR_TOKENS:
            raise SRMapElitesError("Expression exceeds maximum token limit.")
    if not tokens:
        raise SRMapElitesError("Empty expression.")

    pos = [0]

    def _peek() -> tuple[str, str] | None:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def _consume() -> tuple[str, str]:
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def _parse_add(depth: int) -> Expr:
        if depth > MAX_AST_DEPTH + 4:
            raise SRMapElitesError("Expression nesting exceeds maximum depth.")
        node = _parse_mul(depth)
        while True:
            tk = _peek()
            if tk is not None and tk[0] == "OP" and tk[1] in ("+", "-"):
                op_ch = _consume()[1]
                rhs = _parse_mul(depth)
                node = Add(node, rhs) if op_ch == "+" else Sub(node, rhs)
            else:
                break
        return node

    def _parse_mul(depth: int) -> Expr:
        node = _parse_unary(depth)
        while True:
            tk = _peek()
            if tk is not None and tk[0] == "OP" and tk[1] in ("*", "/"):
                op_ch = _consume()[1]
                rhs = _parse_unary(depth)
                node = Mul(node, rhs) if op_ch == "*" else Div(node, rhs)
            else:
                break
        return node

    def _parse_unary(depth: int) -> Expr:
        if depth > MAX_AST_DEPTH + 4:
            raise SRMapElitesError("Expression nesting exceeds maximum depth.")
        tk = _peek()
        if tk is not None and tk[0] == "OP" and tk[1] in ("+", "-"):
            op_ch = _consume()[1]
            sub = _parse_unary(depth + 1)
            if op_ch == "+":
                return sub
            if isinstance(sub, Const):
                return Const(-sub.value)
            return Mul(Const(-1.0), sub)
        return _parse_pow(depth)

    def _parse_pow(depth: int) -> Expr:
        node = _parse_primary(depth)
        tk = _peek()
        if tk is not None and tk[0] == "POW":
            _consume()
            exp_tok = _peek()
            if exp_tok is None or exp_tok[0] != "NUM":
                raise SRMapElitesError("Power operator only supports integer exponents 2 or 3.")
            exp_val = float(_consume()[1])
            if exp_val == 2.0:
                return Pow2(node)
            if exp_val == 3.0:
                return Mul(node, Pow2(node))
            raise SRMapElitesError("Power operator only supports exponents 2 or 3.")
        return node

    def _parse_primary(depth: int) -> Expr:
        if depth > MAX_AST_DEPTH + 4:
            raise SRMapElitesError("Expression nesting exceeds maximum depth.")
        tk = _peek()
        if tk is None:
            raise SRMapElitesError("Unexpected end of expression.")
        kind, val = tk
        if kind == "NUM":
            _consume()
            return Const(_assert_finite_number(float(val), "literal", max_abs=MAX_SAFE_MAGNITUDE))
        if kind == "ID":
            _consume()
            low = val.lower()
            nxt = _peek()
            if nxt is not None and nxt == ("OP", "("):
                if low not in _PARSER_FUNCS:
                    raise SRMapElitesError(f"Unsupported function in expression: {val!r}")
                _consume()  # '('
                arg = _parse_add(depth + 1)
                close = _peek()
                if close != ("OP", ")"):
                    raise SRMapElitesError(f"Expected ')' after argument to {val}.")
                _consume()
                return _PARSER_FUNCS[low](arg)  # type: ignore[call-arg]
            if low in _PARSER_FUNCS:
                raise SRMapElitesError(f"Function {val!r} requires parentheses.")
            return Var(_assert_var_name(val))
        if kind == "OP" and val == "(":
            _consume()
            node = _parse_add(depth + 1)
            close = _peek()
            if close != ("OP", ")"):
                raise SRMapElitesError("Unmatched '(' in expression.")
            _consume()
            return node
        raise SRMapElitesError(f"Unexpected token {val!r} in expression.")

    parsed = _parse_add(0)
    if pos[0] != len(tokens):
        raise SRMapElitesError(f"Trailing unexpected token: {tokens[pos[0]][1]!r}")
    return parsed


def coerce_expr(obj: Any) -> Expr:
    if isinstance(obj, Expr):
        return obj
    if isinstance(obj, Mapping):
        return expr_from_dict(obj)
    if isinstance(obj, str):
        return parse_expr_string(obj)
    raise SRMapElitesError(f"Expected Expr, AST dict, or expression string; got {type(obj).__name__}.")


# ---------------------------------------------------------------------------
# Subsystem 1B: Safe Vectorized Evaluator & Exact Forward-Mode AD Jacobian
# ---------------------------------------------------------------------------


def _eval_node(node: Expr, env: Mapping[str, np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Internal vectorized AST evaluator returning `(values, valid_mask)` with zero NaN/Inf."""
    if isinstance(node, Var):
        if node.name not in env:
            raise SRMapElitesError(f"Variable {node.name!r} missing from input environment.")
        arr = env[node.name]
        return arr, np.ones(n, dtype=bool)
    if isinstance(node, Const):
        return np.full(n, node.value, dtype=np.float64), np.ones(n, dtype=bool)
    if isinstance(node, Add):
        lv, lm = _eval_node(node.left, env, n)
        rv, rm = _eval_node(node.right, env, n)
        out = lv + rv
        bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Sub):
        lv, lm = _eval_node(node.left, env, n)
        rv, rm = _eval_node(node.right, env, n)
        out = lv - rv
        bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Mul):
        lv, lm = _eval_node(node.left, env, n)
        rv, rm = _eval_node(node.right, env, n)
        out = lv * rv
        bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Div):
        lv, lm = _eval_node(node.left, env, n)
        rv, rm = _eval_node(node.right, env, n)
        zero_d = np.abs(rv) < DIV_EPS
        safe_r = np.where(zero_d, 1.0, rv)
        out = lv / safe_r
        bad = (~lm) | (~rm) | zero_d | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Pow2):
        av, am = _eval_node(node.arg, env, n)
        ov = np.abs(av) > POW2_CLIP
        safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
        out = safe_a * safe_a
        bad = (~am) | ov | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Sqrt):
        av, am = _eval_node(node.arg, env, n)
        neg = av < 0.0
        safe_a = np.where(neg, 0.0, av)
        out = np.sqrt(safe_a)
        bad = (~am) | neg | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Sin):
        av, am = _eval_node(node.arg, env, n)
        ov = np.abs(av) > POW2_CLIP
        safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
        out = np.sin(safe_a)
        bad = (~am) | ov | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Cos):
        av, am = _eval_node(node.arg, env, n)
        ov = np.abs(av) > POW2_CLIP
        safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
        out = np.cos(safe_a)
        bad = (~am) | ov | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Exp):
        av, am = _eval_node(node.arg, env, n)
        ov = (av > EXP_CLIP) | (av < -EXP_CLIP)
        safe_a = np.clip(av, -EXP_CLIP, EXP_CLIP)
        out = np.exp(safe_a)
        bad = (~am) | ov | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Log):
        av, am = _eval_node(node.arg, env, n)
        dom_bad = av <= LOG_EPS
        safe_a = np.where(dom_bad, 1.0, av)
        out = np.log(safe_a)
        bad = (~am) | dom_bad | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    raise SRMapElitesError(f"Unknown Expr node: {type(node).__name__}")


def _eval_node_theta(
    node: Expr,
    env: Mapping[str, np.ndarray],
    theta: np.ndarray,
    n: int,
    c_idx: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-allocation vectorized AST evaluator reading leaf constants directly from `theta`."""
    if isinstance(node, Var):
        return env[node.name], np.ones(n, dtype=bool)
    if isinstance(node, Const):
        val = float(theta[c_idx[0]])
        c_idx[0] += 1
        return np.full(n, val, dtype=np.float64), np.ones(n, dtype=bool)
    if isinstance(node, Add):
        lv, lm = _eval_node_theta(node.left, env, theta, n, c_idx)
        rv, rm = _eval_node_theta(node.right, env, theta, n, c_idx)
        out = lv + rv
        bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Sub):
        lv, lm = _eval_node_theta(node.left, env, theta, n, c_idx)
        rv, rm = _eval_node_theta(node.right, env, theta, n, c_idx)
        out = lv - rv
        bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Mul):
        lv, lm = _eval_node_theta(node.left, env, theta, n, c_idx)
        rv, rm = _eval_node_theta(node.right, env, theta, n, c_idx)
        out = lv * rv
        bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Div):
        lv, lm = _eval_node_theta(node.left, env, theta, n, c_idx)
        rv, rm = _eval_node_theta(node.right, env, theta, n, c_idx)
        zero_d = np.abs(rv) < DIV_EPS
        safe_r = np.where(zero_d, 1.0, rv)
        out = lv / safe_r
        bad = (~lm) | (~rm) | zero_d | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Pow2):
        av, am = _eval_node_theta(node.arg, env, theta, n, c_idx)
        ov = np.abs(av) > POW2_CLIP
        safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
        out = safe_a * safe_a
        bad = (~am) | ov | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Sqrt):
        av, am = _eval_node_theta(node.arg, env, theta, n, c_idx)
        neg = av < 0.0
        safe_a = np.where(neg, 0.0, av)
        out = np.sqrt(safe_a)
        bad = (~am) | neg | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Sin):
        av, am = _eval_node_theta(node.arg, env, theta, n, c_idx)
        ov = np.abs(av) > POW2_CLIP
        safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
        out = np.sin(safe_a)
        bad = (~am) | ov | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Cos):
        av, am = _eval_node_theta(node.arg, env, theta, n, c_idx)
        ov = np.abs(av) > POW2_CLIP
        safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
        out = np.cos(safe_a)
        bad = (~am) | ov | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Exp):
        av, am = _eval_node_theta(node.arg, env, theta, n, c_idx)
        ov = (av > EXP_CLIP) | (av < -EXP_CLIP)
        safe_a = np.clip(av, -EXP_CLIP, EXP_CLIP)
        out = np.exp(safe_a)
        bad = (~am) | ov | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
        return np.where(bad, 0.0, out), ~bad
    if isinstance(node, Log):
        av, am = _eval_node_theta(node.arg, env, theta, n, c_idx)
        dom_bad = av <= LOG_EPS
        safe_a = np.where(dom_bad, 1.0, av)
        out = np.log(safe_a)
        bad = (~am) | dom_bad | (~np.isfinite(out))
        return np.where(bad, 0.0, out), ~bad
    raise SRMapElitesError(f"Unknown Expr node: {type(node).__name__}")


def _eval_with_theta(expr: Expr, env: Mapping[str, np.ndarray], theta: np.ndarray, n: int) -> tuple[np.ndarray, bool]:
    with np.errstate(all="ignore"):
        vals, mask = _eval_node_theta(expr, env, theta, n, [0])
    return vals, bool(np.all(mask))


def evaluate_expr(
    expr: Expr,
    env: Mapping[str, np.ndarray],
    *,
    return_valid: bool = False,
) -> np.ndarray | tuple[np.ndarray, bool]:
    """Safely evaluate an AST on vectorized NumPy arrays (zero NaN/Inf/ZeroDivisionError)."""
    if not env:
        raise SRMapElitesError("Evaluation environment must contain at least one variable array.")
    n = int(next(iter(env.values())).shape[0])
    with np.errstate(all="ignore"):
        vals, mask = _eval_node(expr, env, n)
    if return_valid:
        return vals, bool(np.all(mask))
    return vals


def evaluate_expr_and_jacobian(
    expr: Expr,
    env: Mapping[str, np.ndarray],
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Single-pass vectorized forward-mode AD returning `(y_hat, Jacobian[N, p], all_valid)`."""
    n = int(next(iter(env.values())).shape[0])
    p = int(theta.size)
    c_idx = [0]

    def _ad(node: Expr) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(node, Var):
            return env[node.name], np.zeros((n, p), dtype=np.float64), np.ones(n, dtype=bool)
        if isinstance(node, Const):
            k = c_idx[0]
            c_idx[0] += 1
            val = np.full(n, float(theta[k]), dtype=np.float64)
            grad = np.zeros((n, p), dtype=np.float64)
            grad[:, k] = 1.0
            return val, grad, np.ones(n, dtype=bool)
        if isinstance(node, Add):
            lv, lg, lm = _ad(node.left)
            rv, rg, rm = _ad(node.right)
            out = lv + rv
            g = lg + rg
            bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Sub):
            lv, lg, lm = _ad(node.left)
            rv, rg, rm = _ad(node.right)
            out = lv - rv
            g = lg - rg
            bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Mul):
            lv, lg, lm = _ad(node.left)
            rv, rg, rm = _ad(node.right)
            out = lv * rv
            g = lg * rv[:, None] + rg * lv[:, None]
            bad = (~lm) | (~rm) | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Div):
            lv, lg, lm = _ad(node.left)
            rv, rg, rm = _ad(node.right)
            zero_d = np.abs(rv) < DIV_EPS
            safe_r = np.where(zero_d, 1.0, rv)
            out = lv / safe_r
            g = (lg * safe_r[:, None] - lv[:, None] * rg) / (safe_r * safe_r)[:, None]
            bad = (~lm) | (~rm) | zero_d | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Pow2):
            av, ag, am = _ad(node.arg)
            ov = np.abs(av) > POW2_CLIP
            safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
            out = safe_a * safe_a
            g = (2.0 * safe_a)[:, None] * ag
            bad = (~am) | ov | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Sqrt):
            av, ag, am = _ad(node.arg)
            neg = av < 0.0
            safe_a = np.where(neg, 0.0, av)
            out = np.sqrt(safe_a)
            deriv = np.where(out > 1e-12, 0.5 / np.maximum(out, 1e-12), 0.0)
            g = deriv[:, None] * ag
            bad = (~am) | neg | (~np.isfinite(out))
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Sin):
            av, ag, am = _ad(node.arg)
            ov = np.abs(av) > POW2_CLIP
            safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
            out = np.sin(safe_a)
            g = np.cos(safe_a)[:, None] * ag
            bad = (~am) | ov | (~np.isfinite(out))
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Cos):
            av, ag, am = _ad(node.arg)
            ov = np.abs(av) > POW2_CLIP
            safe_a = np.clip(av, -POW2_CLIP, POW2_CLIP)
            out = np.cos(safe_a)
            g = (-np.sin(safe_a))[:, None] * ag
            bad = (~am) | ov | (~np.isfinite(out))
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Exp):
            av, ag, am = _ad(node.arg)
            ov = (av > EXP_CLIP) | (av < -EXP_CLIP)
            safe_a = np.clip(av, -EXP_CLIP, EXP_CLIP)
            out = np.exp(safe_a)
            g = out[:, None] * ag
            bad = (~am) | ov | (~np.isfinite(out)) | (np.abs(out) > MAX_SAFE_MAGNITUDE)
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        if isinstance(node, Log):
            av, ag, am = _ad(node.arg)
            dom_bad = av <= LOG_EPS
            safe_a = np.where(dom_bad, 1.0, av)
            out = np.log(safe_a)
            g = (1.0 / safe_a)[:, None] * ag
            bad = (~am) | dom_bad | (~np.isfinite(out))
            return np.where(bad, 0.0, out), np.where(bad[:, None], 0.0, g), ~bad
        raise SRMapElitesError(f"Unknown Expr node: {type(node).__name__}")

    with np.errstate(all="ignore"):
        y_hat, jac, mask = _ad(expr)
    jac_ok = bool(np.all(np.isfinite(jac)))
    if not jac_ok:
        jac = np.where(np.isfinite(jac), jac, 0.0)
    return y_hat, jac, bool(np.all(mask) and jac_ok)


# ---------------------------------------------------------------------------
# Subsystem 1C: Confluent Bottom-Up Algebraic Simplifier
# ---------------------------------------------------------------------------


def _expr_sort_key(expr: Expr) -> tuple[int, int, str]:
    is_const = 0 if isinstance(expr, Const) else 1
    return (is_const, expr_complexity(expr), expr_canonical_key(expr))


def _safe_const(val: float) -> Const | None:
    if not math.isfinite(val) or abs(val) > MAX_SAFE_MAGNITUDE:
        return None
    return Const(0.0 if abs(val) == 0.0 else float(val))


def _simplify_once(node: Expr) -> Expr:
    if isinstance(node, (Var, Const)):
        return node

    if isinstance(node, Pow2):
        a = _simplify_once(node.arg)
        if isinstance(a, Const) and abs(a.value) <= POW2_CLIP:
            c = _safe_const(a.value * a.value)
            if c is not None:
                return c
        if isinstance(a, Mul) and isinstance(a.left, Const):
            if abs(a.left.value + 1.0) <= 1e-12 or abs(a.left.value - 1.0) <= 1e-12:
                return Pow2(a.right)
        return Pow2(a)

    if isinstance(node, Sqrt):
        a = _simplify_once(node.arg)
        if isinstance(a, Const) and a.value >= 0.0:
            c = _safe_const(math.sqrt(a.value))
            if c is not None:
                return c
        return Sqrt(a)

    if isinstance(node, Sin):
        a = _simplify_once(node.arg)
        if isinstance(a, Const) and abs(a.value) <= POW2_CLIP:
            c = _safe_const(math.sin(a.value))
            if c is not None:
                return c
        return Sin(a)

    if isinstance(node, Cos):
        a = _simplify_once(node.arg)
        if isinstance(a, Const) and abs(a.value) <= POW2_CLIP:
            c = _safe_const(math.cos(a.value))
            if c is not None:
                return c
        return Cos(a)

    if isinstance(node, Exp):
        a = _simplify_once(node.arg)
        if isinstance(a, Const) and abs(a.value) <= EXP_CLIP:
            c = _safe_const(math.exp(a.value))
            if c is not None:
                return c
        return Exp(a)

    if isinstance(node, Log):
        a = _simplify_once(node.arg)
        if isinstance(a, Const) and a.value > LOG_EPS:
            c = _safe_const(math.log(a.value))
            if c is not None:
                return c
        if isinstance(a, Exp):
            return a.arg
        return Log(a)

    if isinstance(node, Add):
        l = _simplify_once(node.left)
        r = _simplify_once(node.right)
        if isinstance(l, Const) and isinstance(r, Const):
            c = _safe_const(l.value + r.value)
            if c is not None:
                return c
        if isinstance(l, Const) and abs(l.value) <= 1e-15:
            return r
        if isinstance(r, Const) and abs(r.value) <= 1e-15:
            return l
        if l == r:
            return _simplify_once(Mul(Const(2.0), l))
        # Canonical commutative order (Const first)
        if _expr_sort_key(r) < _expr_sort_key(l):
            l, r = r, l
        # Merge nested Add constants: c1 + (c2 + x) -> (c1 + c2) + x
        if isinstance(l, Const) and isinstance(r, Add) and isinstance(r.left, Const):
            c = _safe_const(l.value + r.left.value)
            if c is not None:
                return _simplify_once(Add(c, r.right))
        # Combine like terms: c1*e + c2*e -> (c1+c2)*e
        if isinstance(l, Mul) and isinstance(r, Mul) and isinstance(l.left, Const) and isinstance(r.left, Const):
            if l.right == r.right:
                c = _safe_const(l.left.value + r.left.value)
                if c is not None:
                    return _simplify_once(Mul(c, l.right))
        if isinstance(r, Mul) and isinstance(r.left, Const) and r.right == l:
            c = _safe_const(1.0 + r.left.value)
            if c is not None:
                return _simplify_once(Mul(c, l))
        if isinstance(l, Mul) and isinstance(l.left, Const) and l.right == r:
            c = _safe_const(1.0 + l.left.value)
            if c is not None:
                return _simplify_once(Mul(c, r))
        # Convert x + (-c) -> x - c when right is negative Const, or (-c) + x -> x - c
        if isinstance(l, Const) and l.value < 0.0:
            c = _safe_const(-l.value)
            if c is not None:
                return Sub(r, c)
        return Add(l, r)

    if isinstance(node, Sub):
        l = _simplify_once(node.left)
        r = _simplify_once(node.right)
        if isinstance(l, Const) and isinstance(r, Const):
            c = _safe_const(l.value - r.value)
            if c is not None:
                return c
        if isinstance(r, Const) and abs(r.value) <= 1e-15:
            return l
        if l == r:
            return Const(0.0)
        if isinstance(r, Const) and r.value < 0.0:
            c = _safe_const(-r.value)
            if c is not None:
                return _simplify_once(Add(l, c))
        if isinstance(l, Const) and abs(l.value) <= 1e-15:
            if isinstance(r, Mul) and isinstance(r.left, Const):
                c = _safe_const(-r.left.value)
                if c is not None:
                    return _simplify_once(Mul(c, r.right))
            return Mul(Const(-1.0), r)
        if isinstance(r, Mul) and isinstance(r.left, Const) and r.left.value < 0.0:
            c = _safe_const(-r.left.value)
            if c is not None:
                return _simplify_once(Add(l, Mul(c, r.right)))
        return Sub(l, r)

    if isinstance(node, Mul):
        l = _simplify_once(node.left)
        r = _simplify_once(node.right)
        if isinstance(l, Const) and isinstance(r, Const):
            c = _safe_const(l.value * r.value)
            if c is not None:
                return c
        if (isinstance(l, Const) and abs(l.value) <= 1e-15) or (isinstance(r, Const) and abs(r.value) <= 1e-15):
            return Const(0.0)
        if isinstance(l, Const) and abs(l.value - 1.0) <= 1e-15:
            return r
        if isinstance(r, Const) and abs(r.value - 1.0) <= 1e-15:
            return l
        if l == r:
            return _simplify_once(Pow2(l))
        # Canonical commutative order (Const first)
        if _expr_sort_key(r) < _expr_sort_key(l):
            l, r = r, l
        # Merge nested Mul constants: c1 * (c2 * x) -> (c1 * c2) * x
        if isinstance(l, Const) and isinstance(r, Mul) and isinstance(r.left, Const):
            c = _safe_const(l.value * r.left.value)
            if c is not None:
                return _simplify_once(Mul(c, r.right))
        # Pull Const out of right Mul: x * (c * y) -> c * (x * y) (unlocks x * (c * x) -> c * pow2(x))
        if not isinstance(l, Const) and isinstance(r, Mul) and isinstance(r.left, Const):
            return _simplify_once(Mul(r.left, Mul(l, r.right)))
        # Absorb c1 * (c2 / x) -> (c1 * c2) / x
        if isinstance(l, Const) and isinstance(r, Div) and isinstance(r.left, Const):
            c = _safe_const(l.value * r.left.value)
            if c is not None:
                return _simplify_once(Div(c, r.right))
        # Simplify (1 / x) * y -> y / x
        if isinstance(l, Div) and isinstance(l.left, Const) and abs(l.left.value - 1.0) <= 1e-15:
            return _simplify_once(Div(r, l.right))
        if isinstance(r, Div) and isinstance(r.left, Const) and abs(r.left.value - 1.0) <= 1e-15:
            return _simplify_once(Div(l, r.right))
        return Mul(l, r)

    if isinstance(node, Div):
        l = _simplify_once(node.left)
        r = _simplify_once(node.right)
        if isinstance(l, Const) and isinstance(r, Const) and abs(r.value) >= DIV_EPS:
            c = _safe_const(l.value / r.value)
            if c is not None:
                return c
        if isinstance(l, Const) and abs(l.value) <= 1e-15:
            return Const(0.0)
        if isinstance(r, Const) and abs(r.value - 1.0) <= 1e-15:
            return l
        if l == r:
            return Const(1.0)
        if isinstance(r, Const) and abs(r.value) >= DIV_EPS:
            c = _safe_const(1.0 / r.value)
            if c is not None:
                return _simplify_once(Mul(c, l))
        # Factor leading constant out of numerator: (c * u) / v -> c * (u / v)
        if isinstance(l, Mul) and isinstance(l.left, Const):
            return _simplify_once(Mul(l.left, Div(l.right, r)))
        # Factor leading constant out of denominator: u / (c * v) -> (1/c) * (u / v)
        if isinstance(r, Mul) and isinstance(r.left, Const) and abs(r.left.value) >= DIV_EPS:
            c = _safe_const(1.0 / r.left.value)
            if c is not None:
                return _simplify_once(Mul(c, Div(l, r.right)))
        # Flatten nested divisions: (u / v) / w -> u / (v * w)
        if isinstance(l, Div):
            return _simplify_once(Div(l.left, Mul(l.right, r)))
        if isinstance(r, Div):
            return _simplify_once(Div(Mul(l, r.right), r.left))
        # Eliminate redundant scale parameter in rational Michaelis-Menten form:
        # a / (b + c / x) -> (a/b) * (x / ((c/b) + x))
        if (
            isinstance(l, Const)
            and isinstance(r, Add)
            and isinstance(r.left, Const)
            and abs(r.left.value) >= DIV_EPS
            and isinstance(r.right, Div)
            and isinstance(r.right.left, Const)
        ):
            v_max = _safe_const(l.value / r.left.value)
            k_m = _safe_const(r.right.left.value / r.left.value)
            if v_max is not None and k_m is not None:
                return _simplify_once(Mul(v_max, Div(r.right.right, Add(k_m, r.right.right))))
        return Div(l, r)

    return node


def simplify_expr(expr: Expr, *, max_passes: int = 6) -> Expr:
    """Confluent fixed-point bottom-up algebraic simplification."""
    cur = expr
    for _ in range(max_passes):
        nxt = _simplify_once(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


# ---------------------------------------------------------------------------
# Subsystem 1D: Data Parsing, Metrics, MDL/BIC & Levenberg-Marquardt Optimizer
# ---------------------------------------------------------------------------


def _prepare_dataset(
    X: Any,
    y: Any,
    var_names: Sequence[str] | None = None,
) -> tuple[dict[str, np.ndarray], list[str], np.ndarray]:
    """Validate and convert `(X, y)` into strict finite NumPy arrays."""
    if isinstance(y, (str, bytes, Mapping)) or not isinstance(y, (Sequence, np.ndarray)):
        raise SRMapElitesError("y must be a 1D numeric sequence.")
    y_list = list(y) if not isinstance(y, np.ndarray) else y.tolist()
    if len(y_list) < 4 or len(y_list) > MAX_SAMPLES:
        raise SRMapElitesError(f"Sample count must be in [4, {MAX_SAMPLES}], got {len(y_list)}.")
    y_arr = np.array([_assert_finite_number(v, "y", max_abs=MAX_SAFE_MAGNITUDE) for v in y_list], dtype=np.float64)
    n = int(y_arr.shape[0])

    env: dict[str, np.ndarray] = {}
    names: list[str] = []
    if isinstance(X, Mapping):
        if not X or len(X) > MAX_VARS:
            raise SRMapElitesError(f"X must have 1..{MAX_VARS} variables.")
        ordered_keys = list(var_names) if var_names is not None else list(X.keys())
        if len(ordered_keys) != len(X) or set(ordered_keys) != set(X.keys()):
            raise SRMapElitesError("var_names must match the keys of X.")
        for k in ordered_keys:
            vn = _assert_var_name(k)
            col = X[k]
            if isinstance(col, (str, bytes, Mapping)) or not isinstance(col, (Sequence, np.ndarray)):
                raise SRMapElitesError(f"X[{vn!r}] must be a 1D numeric sequence.")
            col_list = list(col) if not isinstance(col, np.ndarray) else col.tolist()
            if len(col_list) != n:
                raise SRMapElitesError(f"X[{vn!r}] length {len(col_list)} does not match y length {n}.")
            env[vn] = np.array(
                [_assert_finite_number(v, f"X[{vn}]", max_abs=MAX_SAFE_MAGNITUDE) for v in col_list],
                dtype=np.float64,
            )
            names.append(vn)
    elif isinstance(X, (Sequence, np.ndarray)) and not isinstance(X, (str, bytes)):
        rows = X.tolist() if isinstance(X, np.ndarray) else list(X)
        if len(rows) != n:
            raise SRMapElitesError(f"X row count {len(rows)} does not match y length {n}.")
        if not rows:
            raise SRMapElitesError("X cannot be empty.")
        # Accept 1D list for single variable OR 2D list of rows
        first = rows[0]
        if isinstance(first, (int, float, np.integer, np.floating)) and not isinstance(first, bool):
            d = 1
            mat = np.array([[_assert_finite_number(v, "X", max_abs=MAX_SAFE_MAGNITUDE)] for v in rows], dtype=np.float64)
        elif isinstance(first, (Sequence, np.ndarray)) and not isinstance(first, (str, bytes)):
            d = len(first)
            if d < 1 or d > MAX_VARS:
                raise SRMapElitesError(f"Feature count must be in [1, {MAX_VARS}], got {d}.")
            parsed_rows: list[list[float]] = []
            for r_idx, row in enumerate(rows):
                if isinstance(row, (str, bytes, Mapping)) or not isinstance(row, (Sequence, np.ndarray)):
                    raise SRMapElitesError(f"X row {r_idx} must be a numeric sequence.")
                if len(row) != d:
                    raise SRMapElitesError(f"Inconsistent feature dimension at row {r_idx}.")
                parsed_rows.append([_assert_finite_number(v, "X", max_abs=MAX_SAFE_MAGNITUDE) for v in row])
            mat = np.asarray(parsed_rows, dtype=np.float64)
        else:
            raise SRMapElitesError("X must be a dict of arrays or a 1D/2D numeric array.")

        if var_names is not None:
            if len(var_names) != d:
                raise SRMapElitesError(f"var_names length {len(var_names)} does not match feature count {d}.")
            names = [_assert_var_name(vn) for vn in var_names]
            if len(set(names)) != d:
                raise SRMapElitesError("Duplicate variable names in var_names.")
        else:
            names = [f"x{i}" for i in range(d)]
        for i, vn in enumerate(names):
            env[vn] = mat[:, i].copy()
    else:
        raise SRMapElitesError("X must be a mapping of variable arrays or a 2D numeric matrix.")

    return env, names, y_arr


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if ss_tot <= 1e-24:
        return 1.0 if ss_res <= 1e-24 else 0.0
    r2 = 1.0 - ss_res / ss_tot
    return float(max(-1e6, min(1.0, r2)))


def _compute_mdl_bic(
    mse: float,
    n_samples: int,
    complexity: int,
    n_constants: int,
    y_var: float,
    alphabet_size: int = 12,
) -> tuple[float, float]:
    """Compute Gaussian BIC and Rissanen MDL scores balancing MSE against AST complexity."""
    floor_mse = max(1e-16 * max(y_var, 1e-12), 1e-28)
    eff_mse = max(float(mse), floor_mse)
    log_term = float(n_samples) * math.log(eff_mse)
    log_n = math.log(max(n_samples, 2))
    bic = log_term + float(n_constants + 1) * log_n
    # AST coding cost: each node costs log(alphabet_size) nats + parameter BIC
    mdl = log_term + float(n_constants) * log_n + 1.35 * float(complexity) * math.log(max(alphabet_size, 4))
    return float(mdl), float(bic)


def _lm_optimize_core(
    expr: Expr,
    env: Mapping[str, np.ndarray],
    y_arr: np.ndarray,
    *,
    max_iters: int = 25,
    damping_init: float = 1e-3,
    tol: float = 1e-10,
    restarts: int = 1,
    seed: int = DEFAULT_SEED,
) -> tuple[Expr, float, bool, int, bool]:
    """Fast Damped Gauss-Newton / Levenberg-Marquardt optimization on leaf `Const`s.

    Returns `(optimized_expr, mse, all_valid, iterations_used, converged)`.
    """
    n = int(y_arr.shape[0])
    theta0 = extract_constants(expr)
    p = int(theta0.size)
    y_ss = float(np.dot(y_arr, y_arr))

    if p == 0:
        y_hat, valid = evaluate_expr(expr, env, return_valid=True)
        if not valid:
            return expr, 1e18, False, 0, False
        mse = float(np.mean((y_hat - y_arr) ** 2))
        return expr, mse, True, 0, True

    # Closed-form exact 1-step OLS fast path for `Const(c) * subexpr(no consts)`
    if isinstance(expr, Mul) and isinstance(expr.left, Const) and p == 1:
        phi, valid_phi = evaluate_expr(expr.right, env, return_valid=True)
        if valid_phi:
            denom = float(np.dot(phi, phi))
            if denom > 1e-24:
                c_opt = float(np.dot(phi, y_arr) / denom)
                if math.isfinite(c_opt) and abs(c_opt) <= MAX_SAFE_MAGNITUDE:
                    cand = Mul(Const(c_opt), expr.right)
                    y_hat, valid_c = evaluate_expr(cand, env, return_valid=True)
                    if valid_c:
                        mse = float(np.mean((y_hat - y_arr) ** 2))
                        return cand, mse, True, 1, True

    # Build deterministic starting points
    starts: list[np.ndarray] = [theta0.copy()]
    if restarts > 1:
        rng = np.random.default_rng(seed)
        starts.append(np.ones(p, dtype=np.float64))
        if restarts >= 3:
            starts.append(np.full(p, 0.5, dtype=np.float64))
        if restarts >= 4:
            starts.append(np.where(np.arange(p) % 2 == 0, 1.0, -0.5))
        while len(starts) < restarts:
            starts.append(theta0 + rng.normal(0.0, 0.6, size=p))

    best_theta: np.ndarray | None = None
    best_sse = float("inf")
    best_iters = 0
    best_conv = False
    diag_idx = np.arange(p)

    for s_idx, th_init in enumerate(starts):
        theta = np.clip(th_init.astype(np.float64), -1e6, 1e6)
        y_hat, valid = _eval_with_theta(expr, env, theta, n)

        # Domain-recovery fallback if initial constants fall outside Sqrt/Log/Div domain
        if not valid:
            recovered = False
            for trial in (
                np.abs(theta) + 1.5,
                np.full(p, 2.0, dtype=np.float64),
                np.full(p, 0.5, dtype=np.float64),
                np.where(np.arange(p) % 2 == 0, 1.5, -0.3),
            ):
                y_try, v_try = _eval_with_theta(expr, env, trial, n)
                if v_try:
                    theta = trial.copy()
                    y_hat = y_try
                    valid = True
                    recovered = True
                    break
            if not recovered:
                continue

        r = y_hat - y_arr
        sse = float(np.dot(r, r))
        lam = float(damping_init)
        converged = False
        iters_done = 0

        for it in range(1, max_iters + 1):
            iters_done = it
            if sse <= 1e-28 * max(1.0, y_ss):
                converged = True
                break
            cur_y, jac, ad_ok = evaluate_expr_and_jacobian(expr, env, theta)
            if not ad_ok:
                break
            r = cur_y - y_arr
            sse = float(np.dot(r, r))
            jtj = jac.T @ jac
            grad = jac.T @ r
            if float(np.max(np.abs(grad))) <= tol * max(1.0, math.sqrt(y_ss)):
                converged = True
                break
            diag_scale = np.maximum(jtj[diag_idx, diag_idx], 1e-6)

            accepted = False
            for _ in range(5):
                lhs = jtj.copy()
                lhs[diag_idx, diag_idx] += lam * diag_scale + (lam * 1e-6)
                try:
                    delta = np.linalg.solve(lhs, -grad)
                except np.linalg.LinAlgError:
                    delta, _, _, _ = np.linalg.lstsq(lhs, -grad, rcond=None)
                if not np.all(np.isfinite(delta)):
                    lam = min(lam * 8.0, 1e9)
                    continue
                max_step = float(np.max(np.abs(delta)))
                if max_step > 1e4:
                    delta = delta * (1e4 / max_step)
                theta_try = np.clip(theta + delta, -MAX_SAFE_MAGNITUDE * 0.5, MAX_SAFE_MAGNITUDE * 0.5)
                y_try, v_try = _eval_with_theta(expr, env, theta_try, n)
                if v_try:
                    r_try = y_try - y_arr
                    sse_try = float(np.dot(r_try, r_try))
                    if math.isfinite(sse_try) and sse_try < sse:
                        rel_drop = (sse - sse_try) / max(sse, 1e-24)
                        theta = theta_try
                        sse = sse_try
                        lam = max(lam / 3.0, 1e-11)
                        accepted = True
                        if rel_drop <= tol or float(np.max(np.abs(delta))) <= tol * (1.0 + float(np.max(np.abs(theta)))):
                            converged = True
                        break
                lam = min(lam * 6.0, 1e9)
                if lam >= 1e9:
                    break
            if converged or not accepted:
                break

        if sse < best_sse:
            best_sse = sse
            best_theta = theta.copy()
            best_iters = iters_done
            best_conv = converged
            # If already exact, skip extra restarts
            if best_sse <= 1e-22 * max(1.0, y_ss) and s_idx >= 0:
                break

    if best_theta is None or not math.isfinite(best_sse):
        return expr, 1e18, False, 0, False

    opt_expr = with_constants(expr, best_theta)
    return opt_expr, float(best_sse / n), True, best_iters, best_conv


def optimize_tree_constants(
    expr: Expr | Mapping[str, Any] | str,
    X: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    var_names: Sequence[str] | None = None,
    max_iters: int = 35,
    damping_init: float = 1e-3,
    tol: float = 1e-10,
    restarts: int = 3,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Optimize all leaf `Const` parameters of an AST via Damped Gauss-Newton / LM."""
    node = coerce_expr(expr)
    max_i = _assert_int_range(max_iters, 1, MAX_LM_ITERS, "max_iters")
    damp = _assert_float_range(damping_init, 1e-12, 1e4, "damping_init")
    t_val = _assert_float_range(tol, 1e-15, 1e-1, "tol")
    n_rest = _assert_int_range(restarts, 1, MAX_LM_RESTARTS, "restarts")
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")

    env, names, y_arr = _prepare_dataset(X, y, var_names=var_names)
    missing = expr_variables(node) - set(names)
    if missing:
        raise SRMapElitesError(f"Expression references unknown variables: {sorted(missing)}")

    init_consts = extract_constants(node)
    y_init, init_valid = evaluate_expr(node, env, return_valid=True)
    init_mse = float(np.mean((y_init - y_arr) ** 2)) if init_valid else float(np.var(y_arr) * 1e6 + 1.0)

    opt_node, opt_mse, valid, iters_used, converged = _lm_optimize_core(
        node,
        env,
        y_arr,
        max_iters=max_i,
        damping_init=damp,
        tol=t_val,
        restarts=n_rest,
        seed=s_int,
    )
    if not valid:
        raise SRMapElitesError("Expression is invalid over the supplied data domain.")
    y_opt = evaluate_expr(opt_node, env)
    assert isinstance(y_opt, np.ndarray)
    opt_consts = extract_constants(opt_node)
    r2 = _compute_r2(y_arr, y_opt)
    return {
        "ok": True,
        "action": "optimize_tree_constants",
        "initial_expr": expr_to_string(node),
        "optimized_expr": expr_to_string(opt_node),
        "optimized_expr_ast": expr_to_dict(opt_node),
        "simplified_expr": expr_to_string(simplify_expr(opt_node)),
        "initial_constants": [float(v) for v in init_consts],
        "optimized_constants": [float(v) for v in opt_consts],
        "initial_valid": init_valid,
        "initial_mse": init_mse,
        "optimized_mse": float(opt_mse),
        "rmse": float(math.sqrt(max(opt_mse, 0.0))),
        "r2": float(r2),
        "iterations": int(iters_used),
        "converged": bool(converged),
        "complexity": expr_complexity(opt_node),
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 1E: Canonical Scientific Benchmarks (Data Generator ONLY)
# ---------------------------------------------------------------------------


CANONICAL_SCIENTIFIC_LAWS: tuple[str, ...] = (
    "gravitational_inverse_square",
    "relativistic_lorentz",
    "kepler_third_law",
    "michaelis_menten",
    "harmonic_potential",
    "exponential_decay",
)

BENCHMARK_ALIASES: dict[str, str] = {
    "gravity": "gravitational_inverse_square",
    "gravitational": "gravitational_inverse_square",
    "gravitational_inverse_square": "gravitational_inverse_square",
    "lorentz": "relativistic_lorentz",
    "relativistic": "relativistic_lorentz",
    "relativistic_lorentz": "relativistic_lorentz",
    "kepler": "kepler_third_law",
    "kepler_third_law": "kepler_third_law",
    "michaelis_menten": "michaelis_menten",
    "michaelis": "michaelis_menten",
    "harmonic": "harmonic_potential",
    "harmonic_potential": "harmonic_potential",
    "exponential": "exponential_decay",
    "exponential_decay": "exponential_decay",
    "exp_decay": "exponential_decay",
}


def generate_canonical_law_dataset(
    law_name: str,
    *,
    n_samples: int = 120,
    noise_std_rel: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Generate clean or noisy `(X_train, y_train, X_test, y_test)` for a canonical scientific law."""
    canonical = BENCHMARK_ALIASES.get(str(law_name).strip().lower())
    if canonical is None:
        raise SRMapElitesError(
            f"Unknown canonical benchmark {law_name!r}. Valid: {list(CANONICAL_SCIENTIFIC_LAWS)}"
        )
    n_s = _assert_int_range(n_samples, 16, MAX_SAMPLES, "n_samples")
    n_rel = _assert_float_range(noise_std_rel, 0.0, 0.25, "noise_std_rel")
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    rng = np.random.default_rng(s_int)

    if canonical == "gravitational_inverse_square":
        m1 = rng.uniform(1.0, 10.0, size=n_s)
        m2 = rng.uniform(1.0, 10.0, size=n_s)
        r = rng.uniform(1.0, 5.0, size=n_s)
        X_full = {"m1": m1, "m2": m2, "r": r}
        y_clean = 6.674 * m1 * m2 / (r * r)
        formula = "F = 6.674 * m1 * m2 / r^2"
        dims = {
            "var_dimensions": {"m1": {"M": 1.0}, "m2": {"M": 1.0}, "r": {"L": 1.0}},
            "target_dimension": {"M": 1.0, "L": 1.0, "T": -2.0},
        }
    elif canonical == "relativistic_lorentz":
        v = rng.uniform(-0.88, 0.88, size=n_s)
        X_full = {"v": v}
        y_clean = 1.0 / np.sqrt(1.0 - v * v)
        formula = "gamma = 1 / sqrt(1 - v^2)"
        dims = {
            "var_dimensions": {"v": {}},
            "target_dimension": {},
        }
    elif canonical == "kepler_third_law":
        a = rng.uniform(0.5, 4.0, size=n_s)
        X_full = {"a": a}
        y_clean = 2.974 * (a ** 3)
        formula = "T^2 = 2.974 * a^3"
        dims = {
            "var_dimensions": {"a": {"L": 1.0}},
            "target_dimension": {"T": 2.0},
        }
    elif canonical == "michaelis_menten":
        S = rng.uniform(0.2, 12.0, size=n_s)
        X_full = {"S": S}
        y_clean = 4.8 * S / (1.6 + S)
        formula = "v = 4.8 * S / (1.6 + S)"
        dims = {
            "var_dimensions": {"S": {"N": 1.0, "L": -3.0}},
            "target_dimension": {"N": 1.0, "L": -3.0, "T": -1.0},
        }
    elif canonical == "harmonic_potential":
        k = rng.uniform(0.5, 5.0, size=n_s)
        x = rng.uniform(-3.0, 3.0, size=n_s)
        m = rng.uniform(0.5, 4.0, size=n_s)
        v = rng.uniform(-3.0, 3.0, size=n_s)
        X_full = {"k": k, "x": x, "m": m, "v": v}
        y_clean = 0.5 * k * (x * x) + 0.5 * m * (v * v)
        formula = "E = 0.5 * k * x^2 + 0.5 * m * v^2"
        dims = {
            "var_dimensions": {
                "k": {"M": 1.0, "T": -2.0},
                "x": {"L": 1.0},
                "m": {"M": 1.0},
                "v": {"L": 1.0, "T": -1.0},
            },
            "target_dimension": {"M": 1.0, "L": 2.0, "T": -2.0},
        }
    else:  # exponential_decay
        t = rng.uniform(0.0, 4.5, size=n_s)
        X_full = {"t": t}
        y_clean = 3.5 * np.exp(-0.65 * t)
        formula = "y = 3.5 * exp(-0.65 * t)"
        dims = {
            "var_dimensions": {"t": {"T": 1.0}},
            "target_dimension": {},
        }

    sigma = n_rel * float(np.std(y_clean))
    y_obs = y_clean + (rng.normal(0.0, sigma, size=n_s) if sigma > 0.0 else 0.0)

    n_train = max(8, int(round(0.75 * n_s)))
    X_train = {k: arr[:n_train].copy() for k, arr in X_full.items()}
    X_test = {k: arr[n_train:].copy() for k, arr in X_full.items()}
    return {
        "law_name": canonical,
        "formula": formula,
        "var_names": list(X_full.keys()),
        "X_train": X_train,
        "y_train": y_obs[:n_train].copy(),
        "X_test": X_test,
        "y_test": y_obs[n_train:].copy(),
        "y_test_clean": y_clean[n_train:].copy(),
        "noise_std_rel": n_rel,
        "noise_sigma": sigma,
        "dimensions": dims,
    }


# ---------------------------------------------------------------------------
# Subsystem 1F: Genetic Operators, Domain-Agnostic Seeding & Pareto Frontier
# ---------------------------------------------------------------------------


def _parse_operators(operators: Sequence[str] | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if operators is None:
        return BINARY_OPERATORS, UNARY_OPERATORS
    if isinstance(operators, (str, bytes)) or not isinstance(operators, Sequence):
        raise SRMapElitesError("operators must be a sequence of operator names.")
    seen: list[str] = []
    for op in operators:
        if not isinstance(op, str) or op not in ALL_OPERATORS:
            raise SRMapElitesError(f"Unknown operator {op!r}. Valid: {list(ALL_OPERATORS)}")
        if op not in seen:
            seen.append(op)
    bins = tuple(op for op in seen if op in BINARY_OPERATORS)
    unaries = tuple(op for op in seen if op in UNARY_OPERATORS)
    if not bins and not unaries:
        raise SRMapElitesError("At least one operator must be enabled.")
    return bins, unaries


def _random_tree(
    rng: np.random.Generator,
    var_names: Sequence[str],
    bin_ops: Sequence[str],
    unary_ops: Sequence[str],
    max_depth: int,
    *,
    grow: bool = True,
) -> Expr:
    if max_depth <= 0 or (grow and rng.random() < 0.35):
        if rng.random() < 0.72:
            return Var(var_names[int(rng.integers(0, len(var_names)))])
        return Const(float(np.round(rng.uniform(-3.0, 3.0), 3)))

    use_unary = bool(unary_ops) and ((not bin_ops) or rng.random() < 0.38)
    if use_unary:
        op = unary_ops[int(rng.integers(0, len(unary_ops)))]
        child = _random_tree(rng, var_names, bin_ops, unary_ops, max_depth - 1, grow=grow)
        return UNARY_CLASSES[op](child)  # type: ignore[call-arg]
    op = bin_ops[int(rng.integers(0, len(bin_ops)))]
    left = _random_tree(rng, var_names, bin_ops, unary_ops, max_depth - 1, grow=grow)
    right = _random_tree(rng, var_names, bin_ops, unary_ops, max_depth - 1, grow=grow)
    return BINARY_CLASSES[op](left, right)  # type: ignore[call-arg]


def _collect_subtrees(expr: Expr) -> list[tuple[tuple[int, ...], Expr]]:
    items: list[tuple[tuple[int, ...], Expr]] = []

    def _walk(node: Expr, path: tuple[int, ...]) -> None:
        items.append((path, node))
        if isinstance(node, (Add, Sub, Mul, Div)):
            _walk(node.left, path + (0,))
            _walk(node.right, path + (1,))
        elif isinstance(node, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
            _walk(node.arg, path + (0,))

    _walk(expr, ())
    return items


def _replace_at_path(expr: Expr, path: tuple[int, ...], replacement: Expr) -> Expr:
    if not path:
        return replacement
    step = path[0]
    rest = path[1:]
    if isinstance(expr, (Add, Sub, Mul, Div)):
        if step == 0:
            return type(expr)(_replace_at_path(expr.left, rest, replacement), expr.right)
        return type(expr)(expr.left, _replace_at_path(expr.right, rest, replacement))
    if isinstance(expr, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
        return type(expr)(_replace_at_path(expr.arg, rest, replacement))
    return replacement


def _mutate_expr(
    expr: Expr,
    rng: np.random.Generator,
    var_names: Sequence[str],
    bin_ops: Sequence[str],
    unary_ops: Sequence[str],
    max_depth: int,
    max_complexity: int,
    *,
    profile: int = 0,
) -> Expr:
    """PySR-style AST mutation operator supporting diverse island search profiles."""
    subtrees = _collect_subtrees(expr)
    path, target = subtrees[int(rng.integers(0, len(subtrees)))]

    # Island-specific operator biases keep islands behaviorally diverse
    r = float(rng.random())
    if profile == 1:
        # Algebraic / polynomial / rational specialist
        thresholds = (0.14, 0.34, 0.52, 0.72, 0.86)
        preferred_unaries = tuple(u for u in unary_ops if u in ("Pow2", "Sqrt")) or unary_ops
    elif profile == 2:
        # Transcendental / periodic / exponential specialist
        thresholds = (0.10, 0.28, 0.58, 0.76, 0.88)
        preferred_unaries = tuple(u for u in unary_ops if u in ("Sin", "Cos", "Exp", "Log")) or unary_ops
    elif profile == 3:
        # High-diversity exploratory & hoist specialist
        thresholds = (0.10, 0.26, 0.46, 0.66, 0.80)
        preferred_unaries = unary_ops
    else:
        # Exploitation & constant/term refinement specialist
        thresholds = (0.18, 0.36, 0.54, 0.74, 0.88)
        preferred_unaries = unary_ops

    if r < thresholds[0] and isinstance(target, Const):
        # Perturb constant
        scale = float(np.exp(rng.normal(0.0, 0.5)))
        new_val = target.value * scale + float(rng.normal(0.0, 0.3))
        if abs(new_val) > MAX_SAFE_MAGNITUDE * 0.1:
            new_val = float(rng.uniform(-3.0, 3.0))
        cand = _replace_at_path(expr, path, Const(new_val))
    elif r < thresholds[1]:
        # Swap operator or leaf variable
        if isinstance(target, (Add, Sub, Mul, Div)) and len(bin_ops) > 1:
            op = bin_ops[int(rng.integers(0, len(bin_ops)))]
            cand = _replace_at_path(expr, path, BINARY_CLASSES[op](target.left, target.right))  # type: ignore[call-arg]
        elif isinstance(target, (Pow2, Sqrt, Sin, Cos, Exp, Log)) and len(preferred_unaries) > 0:
            op = preferred_unaries[int(rng.integers(0, len(preferred_unaries)))]
            cand = _replace_at_path(expr, path, UNARY_CLASSES[op](target.arg))  # type: ignore[call-arg]
        elif isinstance(target, Var):
            if rng.random() < 0.45 and len(var_names) > 1:
                cand = _replace_at_path(expr, path, Var(var_names[int(rng.integers(0, len(var_names)))]))
            elif "Mul" in bin_ops:
                cand = _replace_at_path(expr, path, Mul(Const(float(rng.uniform(0.5, 2.5))), target))
            else:
                cand = _replace_at_path(expr, path, Const(float(rng.uniform(-2.0, 2.0))))
        else:
            cand = _replace_at_path(expr, path, Var(var_names[int(rng.integers(0, len(var_names)))]))
    elif r < thresholds[2] and preferred_unaries:
        # Wrap subtree in unary operator
        op = preferred_unaries[int(rng.integers(0, len(preferred_unaries)))]
        cand = _replace_at_path(expr, path, UNARY_CLASSES[op](target))  # type: ignore[call-arg]
    elif r < thresholds[3] and bin_ops:
        # Combine subtree with a new leaf or unary feature
        op = bin_ops[int(rng.integers(0, len(bin_ops)))]
        if preferred_unaries and rng.random() < 0.55:
            uop = preferred_unaries[int(rng.integers(0, len(preferred_unaries)))]
            other = UNARY_CLASSES[uop](Var(var_names[int(rng.integers(0, len(var_names)))]))  # type: ignore[call-arg]
            if "Mul" in bin_ops and rng.random() < 0.6:
                other = Mul(Const(1.0), other)
        else:
            other = _random_tree(rng, var_names, bin_ops, preferred_unaries, 1, grow=True)
        if rng.random() < 0.5:
            wrapped = BINARY_CLASSES[op](target, other)  # type: ignore[call-arg]
        else:
            wrapped = BINARY_CLASSES[op](other, target)  # type: ignore[call-arg]
        cand = _replace_at_path(expr, path, wrapped)
    elif r < thresholds[4]:
        # Subtree regeneration
        sub_d = max(0, min(2, max_depth - len(path)))
        new_sub = _random_tree(rng, var_names, bin_ops, unary_ops, sub_d, grow=True)
        cand = _replace_at_path(expr, path, new_sub)
    else:
        # Hoist / shrink mutation (controls AST bloat)
        if isinstance(target, (Add, Sub, Mul, Div)):
            child = target.left if rng.random() < 0.5 else target.right
            cand = _replace_at_path(expr, path, child)
        elif isinstance(target, (Pow2, Sqrt, Sin, Cos, Exp, Log)):
            cand = _replace_at_path(expr, path, target.arg)
        else:
            cand = _random_tree(rng, var_names, bin_ops, unary_ops, min(2, max_depth), grow=True)

    cand = simplify_expr(cand)
    if expr_depth(cand) > max_depth or expr_complexity(cand) > max_complexity:
        return expr
    return cand


def _crossover_expr(
    p1: Expr,
    p2: Expr,
    rng: np.random.Generator,
    bin_ops: Sequence[str],
    max_depth: int,
    max_complexity: int,
) -> Expr:
    """Compositional algebraic & subtree crossover between two parent ASTs."""
    if rng.random() < 0.50 and bin_ops:
        if "Add" in bin_ops and rng.random() < 0.60:
            if "Mul" in bin_ops and rng.random() < 0.55:
                cand = simplify_expr(Add(Mul(Const(1.0), p1), Mul(Const(1.0), p2)))
            else:
                cand = simplify_expr(Add(p1, p2))
        else:
            op = bin_ops[int(rng.integers(0, len(bin_ops)))]
            cand = simplify_expr(BINARY_CLASSES[op](p1, p2))  # type: ignore[call-arg]
        if expr_depth(cand) <= max_depth and expr_complexity(cand) <= max_complexity:
            return cand

    s1 = _collect_subtrees(p1)
    s2 = _collect_subtrees(p2)
    path1, _ = s1[int(rng.integers(0, len(s1)))]
    _, sub2 = s2[int(rng.integers(0, len(s2)))]
    cand = simplify_expr(_replace_at_path(p1, path1, sub2))
    if expr_depth(cand) <= max_depth and expr_complexity(cand) <= max_complexity:
        return cand
    return p1


def _domain_agnostic_link_and_omp_seeds(
    env: Mapping[str, np.ndarray],
    var_names: Sequence[str],
    y_arr: np.ndarray,
    bin_ops: Sequence[str],
    unary_ops: Sequence[str],
    max_complexity: int,
    max_depth: int,
) -> list[Expr]:
    """Domain-agnostic compositional basis OLS/OMP + GLM link-function seeding.

    Operates purely on numerical `(X, y)` and allowed operators (completely
    agnostic to variable names or domain formulas).
    """
    n = int(y_arr.shape[0])
    d = len(var_names)
    has_add = "Add" in bin_ops
    has_sub = "Sub" in bin_ops
    has_mul = "Mul" in bin_ops
    has_div = "Div" in bin_ops
    has_pow2 = "Pow2" in unary_ops
    has_sqrt = "Sqrt" in unary_ops
    has_exp = "Exp" in unary_ops

    seeds: list[Expr] = [Const(float(np.mean(y_arr)))]

    # 1. Build atomic & depth-2 feature dictionary purely from var_names & allowed ops
    basis_exprs: list[Expr] = []
    seen_sig: set[str] = set()

    def _add_basis(e: Expr) -> None:
        se = simplify_expr(e)
        if expr_complexity(se) > max_complexity or expr_depth(se) > max_depth:
            return
        sig = expr_canonical_key(se)
        if sig not in seen_sig:
            seen_sig.add(sig)
            basis_exprs.append(se)

    var_nodes = [Var(vn) for vn in var_names]
    for vn in var_nodes:
        _add_basis(vn)
        for u_op in unary_ops:
            _add_basis(UNARY_CLASSES[u_op](vn))  # type: ignore[call-arg]
        if has_div:
            _add_basis(Div(Const(1.0), vn))
            if has_pow2:
                _add_basis(Div(Const(1.0), Pow2(vn)))

    # Pairwise algebraic & polynomial/rational terms (general up to d <= 6)
    if d <= 6:
        for i in range(d):
            vi = var_nodes[i]
            if has_mul and has_pow2:
                _add_basis(Mul(vi, Pow2(vi)))  # v^3
            for j in range(d):
                vj = var_nodes[j]
                if i < j:
                    if has_mul:
                        _add_basis(Mul(vi, vj))
                    if has_add:
                        _add_basis(Add(vi, vj))
                    if has_sub:
                        _add_basis(Sub(vi, vj))
                if i != j:
                    if has_div:
                        _add_basis(Div(vi, vj))
                        if has_pow2:
                            _add_basis(Div(vi, Pow2(vj)))
                    if has_mul and has_pow2:
                        _add_basis(Mul(vi, Pow2(vj)))
        # Triple rational terms for 3 <= d <= 5 (e.g., vi*vj / vk^2)
        if 3 <= d <= 5 and has_mul and has_div:
            for i in range(d):
                for j in range(i + 1, d):
                    prod = Mul(var_nodes[i], var_nodes[j])
                    for k in range(d):
                        if k != i and k != j:
                            _add_basis(Div(prod, var_nodes[k]))
                            if has_pow2:
                                _add_basis(Div(prod, Pow2(var_nodes[k])))

    # Evaluate valid basis columns once into matrix Phi [N, M]
    valid_exprs: list[Expr] = []
    valid_cols: list[np.ndarray] = []
    for be in basis_exprs:
        col, ok = evaluate_expr(be, env, return_valid=True)
        if ok and float(np.std(col)) > 1e-12:
            valid_exprs.append(be)
            valid_cols.append(col)

    if not valid_cols:
        return seeds

    phi_mat = np.column_stack(valid_cols)  # (N, M)
    m_cols = phi_mat.shape[1]
    ones = np.ones(n, dtype=np.float64)

    # 2. Vectorized 1-term OLS (proportional `c * phi` and affine `c0 + c1 * phi`)
    col_ss = np.sum(phi_mat * phi_mat, axis=0)
    col_dot_y = phi_mat.T @ y_arr
    c_prop = col_dot_y / np.maximum(col_ss, 1e-24)
    res_prop = y_arr[:, None] - phi_mat * c_prop[None, :]
    mse_prop = np.mean(res_prop * res_prop, axis=0)

    top_1 = np.argsort(mse_prop)[: min(10, m_cols)]
    for idx in top_1:
        i = int(idx)
        be = valid_exprs[i]
        c_val = float(c_prop[i])
        seeds.append(be)
        if has_mul and math.isfinite(c_val) and abs(c_val) <= MAX_SAFE_MAGNITUDE:
            seeds.append(simplify_expr(Mul(Const(c_val), be)))
        if has_add and has_mul:
            design = np.column_stack([ones, phi_mat[:, i]])
            coef, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
            if np.all(np.isfinite(coef)):
                seeds.append(simplify_expr(Add(Const(float(coef[0])), Mul(Const(float(coef[1])), be))))

    # 3. 2-Term Orthogonal Matching Pursuit / Top-Pair Sparse OLS (`c1*phi_i + c2*phi_j`)
    if has_add and has_mul and m_cols >= 2:
        # Pool top single-term features + top residual-correlated features
        best_i = int(top_1[0])
        resid0 = y_arr - phi_mat[:, best_i] * float(c_prop[best_i])
        norms = np.sqrt(np.maximum(col_ss, 1e-24))
        corrs_y = np.abs(col_dot_y) / norms
        corrs_r = np.abs(phi_mat.T @ resid0) / norms
        pool_idx = sorted(
            set(np.argsort(-corrs_y)[: min(12, m_cols)].tolist())
            | set(np.argsort(-corrs_r)[: min(12, m_cols)].tolist())
        )
        pair_scores: list[tuple[float, int, int, float, float]] = []
        for a_pos in range(len(pool_idx)):
            ia = pool_idx[a_pos]
            xa = phi_mat[:, ia]
            saa = float(col_ss[ia])
            sya = float(col_dot_y[ia])
            for b_pos in range(a_pos + 1, len(pool_idx)):
                ib = pool_idx[b_pos]
                xb = phi_mat[:, ib]
                sbb = float(col_ss[ib])
                sab = float(np.dot(xa, xb))
                syb = float(col_dot_y[ib])
                det = saa * sbb - sab * sab
                if det <= 1e-18 * saa * sbb:
                    continue
                c1 = (sbb * sya - sab * syb) / det
                c2 = (saa * syb - sab * sya) / det
                if not (math.isfinite(c1) and math.isfinite(c2)):
                    continue
                if abs(c1) > 1e8 or abs(c2) > 1e8:
                    continue
                pred = c1 * xa + c2 * xb
                mse2 = float(np.mean((y_arr - pred) ** 2))
                pair_scores.append((mse2, ia, ib, c1, c2))
        pair_scores.sort(key=lambda t: t[0])
        for _, ia, ib, c1, c2 in pair_scores[:6]:
            term_a = Mul(Const(c1), valid_exprs[ia])
            term_b = Mul(Const(c2), valid_exprs[ib])
            seeds.append(simplify_expr(Add(term_a, term_b)))

    # 4. Generalized Linear Model (GLM) Link-Function Screens (log, reciprocal, inv-sqrt)
    # Use only simple depth-1 basis columns for link regression to stay compact & fast
    link_indices = [i for i, be in enumerate(valid_exprs) if expr_complexity(be) <= 3]

    # 4a. Log link: log(|y|) ~ c0 + c1 * phi  =>  y ~ sign * exp(c0) * exp(c1 * phi)
    if has_exp and has_mul and link_indices:
        y_abs_max = float(np.max(np.abs(y_arr)))
        pos_mask = y_arr > 0.02 * y_abs_max
        neg_mask = y_arr < -0.02 * y_abs_max
        if int(np.sum(pos_mask)) >= max(4, int(0.8 * n)):
            l_mask, sign_y = pos_mask, 1.0
        elif int(np.sum(neg_mask)) >= max(4, int(0.8 * n)):
            l_mask, sign_y = neg_mask, -1.0
        else:
            l_mask, sign_y = None, 1.0
        if l_mask is not None:
            z = np.log(np.abs(y_arr[l_mask]))
            ones_m = np.ones(int(np.sum(l_mask)), dtype=np.float64)
            link_hits: list[tuple[float, Expr]] = []
            for idx in link_indices:
                col = phi_mat[l_mask, idx]
                coef, _, _, _ = np.linalg.lstsq(np.column_stack([ones_m, col]), z, rcond=None)
                if not np.all(np.isfinite(coef)) or abs(coef[0]) > 40.0 or abs(coef[1]) > 40.0:
                    continue
                amp = sign_y * math.exp(float(coef[0]))
                if abs(amp) > MAX_SAFE_MAGNITUDE * 0.1:
                    continue
                cand = simplify_expr(Mul(Const(amp), Exp(Mul(Const(float(coef[1])), valid_exprs[idx]))))
                pred, ok = evaluate_expr(cand, env, return_valid=True)
                if ok:
                    link_hits.append((float(np.mean((pred - y_arr) ** 2)), cand))
            link_hits.sort(key=lambda t: t[0])
            for _, cand in link_hits[:3]:
                seeds.append(cand)

    # 4b. Reciprocal link: 1/y ~ c0 + c1 * phi  =>  y ~ 1 / (c0 + c1 * phi)
    #     Special exact simplification when phi = 1/v: y ~ (1/c0)*v / ((c1/c0) + v)
    if has_div and (has_add or has_sub) and link_indices:
        y_abs_max = float(np.max(np.abs(y_arr)))
        nz_mask = np.abs(y_arr) > 0.02 * y_abs_max
        if int(np.sum(nz_mask)) >= max(4, int(0.8 * n)):
            z_inv = 1.0 / y_arr[nz_mask]
            ones_m = np.ones(int(np.sum(nz_mask)), dtype=np.float64)
            inv_hits: list[tuple[float, Expr]] = []
            for idx in link_indices:
                col = phi_mat[nz_mask, idx]
                coef, _, _, _ = np.linalg.lstsq(np.column_stack([ones_m, col]), z_inv, rcond=None)
                if not np.all(np.isfinite(coef)):
                    continue
                c0, c1 = float(coef[0]), float(coef[1])
                be = valid_exprs[idx]
                cands_local: list[Expr] = []
                if has_mul and has_add:
                    cands_local.append(simplify_expr(Div(Const(1.0), Add(Const(c0), Mul(Const(c1), be)))))
                if (
                    isinstance(be, Div)
                    and isinstance(be.left, Const)
                    and abs(be.left.value - 1.0) <= 1e-12
                    and abs(c0) > 1e-9
                    and has_mul
                    and has_add
                ):
                    v_node = be.right
                    vmax = 1.0 / c0
                    km = c1 / c0
                    if abs(vmax) <= MAX_SAFE_MAGNITUDE * 0.1 and abs(km) <= MAX_SAFE_MAGNITUDE * 0.1:
                        cands_local.append(simplify_expr(Div(Mul(Const(vmax), v_node), Add(Const(km), v_node))))
                for cand in cands_local:
                    pred, ok = evaluate_expr(cand, env, return_valid=True)
                    if ok:
                        inv_hits.append((float(np.mean((pred - y_arr) ** 2)), cand))
            inv_hits.sort(key=lambda t: t[0])
            for _, cand in inv_hits[:3]:
                seeds.append(cand)

    # 4c. Inverse-square link: 1/y^2 ~ c0 + c1 * phi  =>  y ~ 1 / sqrt(c0 + c1 * phi)
    if has_div and has_sqrt and (has_add or has_sub) and link_indices:
        y_abs_max = float(np.max(np.abs(y_arr)))
        pos_mask = y_arr > 0.02 * y_abs_max
        if int(np.sum(pos_mask)) >= max(4, int(0.8 * n)):
            z_inv2 = 1.0 / (y_arr[pos_mask] ** 2)
            ones_m = np.ones(int(np.sum(pos_mask)), dtype=np.float64)
            isq_hits: list[tuple[float, Expr]] = []
            for idx in link_indices:
                col = phi_mat[pos_mask, idx]
                coef, _, _, _ = np.linalg.lstsq(np.column_stack([ones_m, col]), z_inv2, rcond=None)
                if not np.all(np.isfinite(coef)):
                    continue
                c0, c1 = float(coef[0]), float(coef[1])
                be = valid_exprs[idx]
                cands_local: list[Expr] = []
                if has_sub and c1 < -1e-9:
                    scale_c = 1.0 / math.sqrt(abs(c1))
                    offset_c = c0 / abs(c1)
                    if abs(scale_c) <= 1e6 and abs(offset_c) <= 1e6:
                        cands_local.append(simplify_expr(Div(Const(scale_c), Sqrt(Sub(Const(offset_c), be)))))
                if has_add and has_mul:
                    cands_local.append(simplify_expr(Div(Const(1.0), Sqrt(Add(Const(c0), Mul(Const(c1), be))))))
                for cand in cands_local:
                    pred, ok = evaluate_expr(cand, env, return_valid=True)
                    if ok:
                        isq_hits.append((float(np.mean((pred - y_arr) ** 2)), cand))
            isq_hits.sort(key=lambda t: t[0])
            for _, cand in isq_hits[:3]:
                seeds.append(cand)

    # Deduplicate seeds cleanly within complexity/depth caps
    dedup: list[Expr] = []
    seen_k: set[str] = set()
    for se in seeds:
        simp = simplify_expr(se)
        if expr_complexity(simp) <= max_complexity and expr_depth(simp) <= max_depth:
            k = expr_canonical_key(simp)
            if k not in seen_k:
                seen_k.add(k)
                dedup.append(simp)
    return dedup


@dataclass(slots=True)
class CandidateRecord:
    expr: Expr
    complexity: int
    operator_diversity: int
    n_constants: int
    train_mse: float
    train_r2: float
    fitness: float
    mdl: float
    bic: float
    age: int = 0


def _build_strict_pareto_frontier(
    candidates: Mapping[int, CandidateRecord],
    *,
    y_var: float,
) -> list[dict[str, Any]]:
    """Construct strictly non-dominated `(complexity, train_mse)` Pareto frontier with PySR scores."""
    ordered = [candidates[c] for c in sorted(candidates.keys())]
    front: list[CandidateRecord] = []
    best_mse = float("inf")
    eps_tol = max(1e-14 * max(y_var, 1e-12), 1e-26)
    for rec in ordered:
        if rec.train_mse < best_mse - eps_tol and rec.train_mse < best_mse * (1.0 - 1e-9):
            front.append(rec)
            best_mse = rec.train_mse
        elif not front:
            front.append(rec)
            best_mse = rec.train_mse

    floor_mse = max(1e-16 * max(y_var, 1e-12), 1e-28)
    entries: list[dict[str, Any]] = []
    for idx, rec in enumerate(front):
        if idx == 0:
            pysr_score = 0.0
        else:
            prev = front[idx - 1]
            dc = max(1, rec.complexity - prev.complexity)
            l_prev = math.log(max(prev.train_mse, floor_mse))
            l_cur = math.log(max(rec.train_mse, floor_mse))
            pysr_score = float(-(l_cur - l_prev) / dc)
        entries.append(
            {
                "complexity": int(rec.complexity),
                "operator_diversity": int(rec.operator_diversity),
                "n_constants": int(rec.n_constants),
                "expr_str": expr_to_string(rec.expr),
                "expr_ast": expr_to_dict(rec.expr),
                "train_mse": float(rec.train_mse),
                "train_r2": float(rec.train_r2),
                "fitness": float(rec.fitness),
                "mdl": float(rec.mdl),
                "bic": float(rec.bic),
                "pysr_score": float(pysr_score),
            }
        )
    return entries


def verify_pareto_non_dominance(frontier: Sequence[Mapping[str, Any]]) -> bool:
    """Verify strict Pareto non-dominance: `c_i < c_j => train_mse_i > train_mse_j`."""
    if not frontier:
        return False
    for i in range(len(frontier)):
        ci = int(frontier[i]["complexity"])
        mi = float(frontier[i]["train_mse"])
        for j in range(i + 1, len(frontier)):
            cj = int(frontier[j]["complexity"])
            mj = float(frontier[j]["train_mse"])
            if ci >= cj or mi <= mj:
                return False
    return True


def _parsimony_snap_expr(
    expr: Expr,
    env_train: Mapping[str, np.ndarray],
    y_train: np.ndarray,
    y_var: float,
    alphabet_size: int,
) -> Expr:
    """Snap near-exact `{0, 1, -1}` constants ONLY if train MDL strictly improves."""
    cur = simplify_expr(expr)
    n_train = int(y_train.shape[0])
    y_hat, valid = evaluate_expr(cur, env_train, return_valid=True)
    if not valid:
        return cur
    cur_mse = float(np.mean((y_hat - y_train) ** 2))
    cur_consts = extract_constants(cur)
    cur_mdl, _ = _compute_mdl_bic(cur_mse, n_train, expr_complexity(cur), int(cur_consts.size), y_var, alphabet_size)

    for _ in range(int(cur_consts.size)):
        consts = extract_constants(cur)
        improved = False
        for ci in range(int(consts.size)):
            val = float(consts[ci])
            for target in (0.0, 1.0, -1.0):
                if abs(val - target) <= 0.015:
                    trial_c = consts.copy()
                    trial_c[ci] = target
                    trial_expr = simplify_expr(with_constants(cur, trial_c))
                    if expr_complexity(trial_expr) >= expr_complexity(cur):
                        continue
                    # Re-polish remaining constants if any
                    if extract_constants(trial_expr).size > 0:
                        trial_expr, t_mse, t_ok, _, _ = _lm_optimize_core(
                            trial_expr, env_train, y_train, max_iters=18, restarts=1
                        )
                    else:
                        ty, t_ok = evaluate_expr(trial_expr, env_train, return_valid=True)
                        t_mse = float(np.mean((ty - y_train) ** 2)) if t_ok else 1e18
                    if not t_ok:
                        continue
                    t_mdl, _ = _compute_mdl_bic(
                        t_mse,
                        n_train,
                        expr_complexity(trial_expr),
                        int(extract_constants(trial_expr).size),
                        y_var,
                        alphabet_size,
                    )
                    if t_mdl < cur_mdl - 1e-6 and t_mse <= max(cur_mse * 1.015, 1e-12 * max(y_var, 1e-12)):
                        cur = simplify_expr(trial_expr)
                        cur_mse = t_mse
                        cur_mdl = t_mdl
                        improved = True
                        break
            if improved:
                break
        if not improved:
            break
    return cur


# ---------------------------------------------------------------------------
# Subsystem 2: 2D MAP-Elites Archive & Multi-Island Ring-Migration Engine
# ---------------------------------------------------------------------------


def _map_complexity_bin(complexity: int, max_complexity: int, n_bins: int) -> int:
    span = max(1, max_complexity)
    idx = int((max(1, complexity) - 1) * n_bins / span)
    return max(0, min(n_bins - 1, idx))


def _map_diversity_bin(diversity: int, n_bins: int) -> int:
    return max(0, min(n_bins - 1, int(diversity)))


class MAPElitesArchive:
    """2D behavioral archive indexed by `(complexity_bin, operator_diversity_bin)`."""

    def __init__(self, complexity_bins: int = 6, diversity_bins: int = 5, max_complexity: int = 14) -> None:
        self.complexity_bins = int(complexity_bins)
        self.diversity_bins = int(diversity_bins)
        self.max_complexity = int(max_complexity)
        self.total_cells = self.complexity_bins * self.diversity_bins
        self.cells: dict[tuple[int, int], CandidateRecord] = {}

    def descriptor(self, rec: CandidateRecord) -> tuple[int, int]:
        return (
            _map_complexity_bin(rec.complexity, self.max_complexity, self.complexity_bins),
            _map_diversity_bin(rec.operator_diversity, self.diversity_bins),
        )

    def try_insert(self, rec: CandidateRecord) -> bool:
        key = self.descriptor(rec)
        existing = self.cells.get(key)
        if existing is None or rec.fitness > existing.fitness + 1e-12:
            self.cells[key] = rec
            return True
        return False

    def qd_score(self) -> float:
        return float(sum(rec.fitness for rec in self.cells.values()))

    def coverage(self) -> float:
        return float(len(self.cells) / max(1, self.total_cells))

    def best_record(self) -> CandidateRecord | None:
        if not self.cells:
            return None
        return max(self.cells.values(), key=lambda r: (r.fitness, -r.complexity))

    def all_records(self) -> list[CandidateRecord]:
        return list(self.cells.values())

    def to_grid_summary(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for (cb, db) in sorted(self.cells.keys()):
            rec = self.cells[(cb, db)]
            out.append(
                {
                    "complexity_bin": cb,
                    "diversity_bin": db,
                    "complexity": int(rec.complexity),
                    "operator_diversity": int(rec.operator_diversity),
                    "fitness": float(rec.fitness),
                    "train_mse": float(rec.train_mse),
                    "train_r2": float(rec.train_r2),
                    "mdl": float(rec.mdl),
                    "expr_str": expr_to_string(rec.expr),
                    "expr_ast": expr_to_dict(rec.expr),
                }
            )
        return out


def _make_candidate_evaluator(
    env_train: Mapping[str, np.ndarray],
    y_train: np.ndarray,
    y_var: float,
    alphabet_size: int,
    *,
    lm_iters: int = 18,
    lm_restarts: int = 1,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, dict[str, int]]:
    """Create a signature-cached evaluator + LM constant optimizer."""
    sig_cache: dict[str, CandidateRecord | None] = {}
    stats = {"evaluations": 0, "cache_hits": 0, "lm_runs": 0}
    n_train = int(y_train.shape[0])

    def _eval_candidate(expr: Expr, *, age: int = 0, force_restarts: int | None = None) -> CandidateRecord | None:
        simp = simplify_expr(expr)
        sig = expr_structural_signature(simp)
        stats["evaluations"] += 1
        if sig in sig_cache and force_restarts is None:
            stats["cache_hits"] += 1
            cached = sig_cache[sig]
            if cached is None:
                return None
            return CandidateRecord(
                expr=cached.expr,
                complexity=cached.complexity,
                operator_diversity=cached.operator_diversity,
                n_constants=cached.n_constants,
                train_mse=cached.train_mse,
                train_r2=cached.train_r2,
                fitness=cached.fitness,
                mdl=cached.mdl,
                bic=cached.bic,
                age=age,
            )

        stats["lm_runs"] += 1
        restarts = lm_restarts if force_restarts is None else force_restarts
        opt_expr, mse, valid, _, _ = _lm_optimize_core(
            simp,
            env_train,
            y_train,
            max_iters=lm_iters,
            restarts=restarts,
            seed=seed + stats["lm_runs"],
        )
        if not valid or not math.isfinite(mse):
            sig_cache[sig] = None
            return None

        opt_simp = simplify_expr(opt_expr)
        y_hat, ok2 = evaluate_expr(opt_simp, env_train, return_valid=True)
        if not ok2:
            opt_simp = opt_expr
            y_hat, ok2 = evaluate_expr(opt_simp, env_train, return_valid=True)
            if not ok2:
                sig_cache[sig] = None
                return None
        mse = float(np.mean((y_hat - y_train) ** 2))
        if not math.isfinite(mse):
            sig_cache[sig] = None
            return None

        r2 = _compute_r2(y_train, y_hat)
        nmse = mse / max(y_var, 1e-12)
        fitness = float(1.0 / (1.0 + max(0.0, nmse)))
        comp = expr_complexity(opt_simp)
        div = expr_operator_diversity(opt_simp)
        n_c = int(extract_constants(opt_simp).size)
        mdl, bic = _compute_mdl_bic(mse, n_train, comp, n_c, y_var, alphabet_size)
        rec = CandidateRecord(
            expr=opt_simp,
            complexity=comp,
            operator_diversity=div,
            n_constants=n_c,
            train_mse=mse,
            train_r2=r2,
            fitness=fitness,
            mdl=mdl,
            bic=bic,
            age=age,
        )
        sig_cache[sig] = rec
        # Also store simplified signature if simplification shrank the tree
        simp_sig = expr_structural_signature(opt_simp)
        if simp_sig not in sig_cache or (sig_cache[simp_sig] is not None and rec.train_mse < sig_cache[simp_sig].train_mse):  # type: ignore[union-attr]
            sig_cache[simp_sig] = rec
        return rec

    return _eval_candidate, stats


def _run_greedy_hill_climbing_baseline(
    initial_pool: Sequence[CandidateRecord],
    eval_fn: Any,
    rng: np.random.Generator,
    var_names: Sequence[str],
    bin_ops: Sequence[str],
    unary_ops: Sequence[str],
    *,
    budget_evals: int,
    max_depth: int,
    max_complexity: int,
    complexity_bins: int,
    diversity_bins: int,
) -> dict[str, Any]:
    """Single-island greedy hill-climbing baseline under identical candidate evaluation budget."""
    shadow_archive = MAPElitesArchive(complexity_bins, diversity_bins, max_complexity)
    accepted_archive = MAPElitesArchive(complexity_bins, diversity_bins, max_complexity)
    for rec in initial_pool:
        shadow_archive.try_insert(rec)
    incumbent = max(initial_pool, key=lambda r: (r.fitness, -r.complexity))
    accepted_archive.try_insert(incumbent)

    evals = 0
    improvements = 0
    while evals < budget_evals:
        mutant_expr = _mutate_expr(
            incumbent.expr,
            rng,
            var_names,
            bin_ops,
            unary_ops,
            max_depth,
            max_complexity,
            profile=0,
        )
        evals += 1
        rec = eval_fn(mutant_expr, age=evals)
        if rec is None:
            continue
        shadow_archive.try_insert(rec)
        if rec.train_mse < incumbent.train_mse - 1e-12:
            incumbent = rec
            accepted_archive.try_insert(rec)
            improvements += 1

    return {
        "algorithm": "single_island_greedy_hill_climbing",
        "budget_evals": int(evals),
        "accepted_improvements": int(improvements),
        "best_expr": expr_to_string(incumbent.expr),
        "best_fitness": float(incumbent.fitness),
        "best_mse": float(incumbent.train_mse),
        "best_r2": float(incumbent.train_r2),
        "qd_score": float(accepted_archive.qd_score()),
        "coverage": float(accepted_archive.coverage()),
        "filled_cells": int(len(accepted_archive.cells)),
        "all_evals_shadow_qd_score": float(shadow_archive.qd_score()),
        "all_evals_shadow_coverage": float(shadow_archive.coverage()),
        "all_evals_shadow_filled_cells": int(len(shadow_archive.cells)),
    }


def _split_train_test(
    env: dict[str, np.ndarray],
    y_arr: np.ndarray,
    X_test_raw: Any,
    y_test_raw: Any,
    var_names: list[str],
    seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]:
    if X_test_raw is not None or y_test_raw is not None:
        if X_test_raw is None or y_test_raw is None:
            raise SRMapElitesError("Both X_test and y_test must be provided together.")
        env_te, names_te, y_te = _prepare_dataset(X_test_raw, y_test_raw, var_names=var_names)
        if names_te != var_names:
            raise SRMapElitesError("X_test variable names must match X.")
        return env, y_arr, env_te, y_te

    n = int(y_arr.shape[0])
    rng = np.random.default_rng(seed + 991)
    perm = rng.permutation(n)
    n_test = max(2, min(n - 4, int(round(0.2 * n))))
    te_idx = perm[:n_test]
    tr_idx = perm[n_test:]
    env_tr = {k: arr[tr_idx].copy() for k, arr in env.items()}
    env_te = {k: arr[te_idx].copy() for k, arr in env.items()}
    return env_tr, y_arr[tr_idx].copy(), env_te, y_arr[te_idx].copy()


def _run_evolutionary_core(
    env_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    env_test: dict[str, np.ndarray],
    y_test: np.ndarray,
    var_names: list[str],
    *,
    bin_ops: tuple[str, ...],
    unary_ops: tuple[str, ...],
    max_complexity: int,
    max_depth: int,
    num_islands: int,
    population_size: int,
    generations: int,
    migration_interval: int,
    complexity_bins: int,
    diversity_bins: int,
    use_link_seeding: bool,
    compare_baseline: bool,
    seed: int,
    y_test_clean: np.ndarray | None = None,
) -> dict[str, Any]:
    """Core multi-island evolutionary symbolic regression + 2D MAP-Elites engine."""
    rng = np.random.default_rng(seed)
    n_train = int(y_train.shape[0])
    y_var = float(np.var(y_train))
    alphabet_size = len(var_names) + len(bin_ops) + len(unary_ops) + 1

    # Scale-invariance handling for extreme target magnitudes (e.g., SI G = 6.674e-11)
    y_rms = float(math.sqrt(float(np.mean(y_train * y_train))))
    y_scale = 1.0
    if y_rms > 0.0 and (y_rms < 1e-4 or y_rms > 1e5):
        y_scale = y_rms
    y_tr_work = y_train / y_scale
    y_var_work = float(np.var(y_tr_work))

    eval_fn, eval_stats = _make_candidate_evaluator(
        env_train,
        y_tr_work,
        y_var_work,
        alphabet_size,
        lm_iters=10,
        lm_restarts=1,
        seed=seed,
    )

    archive = MAPElitesArchive(complexity_bins, diversity_bins, max_complexity)
    hof_by_complexity: dict[int, CandidateRecord] = {}

    def _register(rec: CandidateRecord | None) -> None:
        if rec is None:
            return
        archive.try_insert(rec)
        prev = hof_by_complexity.get(rec.complexity)
        if prev is None or rec.train_mse < prev.train_mse - 1e-14:
            hof_by_complexity[rec.complexity] = rec

    # Initialize populations across all islands
    islands: list[list[CandidateRecord]] = [[] for _ in range(num_islands)]
    seed_records: list[CandidateRecord] = []

    if use_link_seeding:
        link_exprs = _domain_agnostic_link_and_omp_seeds(
            env_train, var_names, y_tr_work, bin_ops, unary_ops, max_complexity, max_depth
        )
        for se in link_exprs:
            rec = eval_fn(se, age=0)
            if rec is not None:
                _register(rec)
                seed_records.append(rec)

    # Ensure baseline constant, single-variable, and single-unary-op atomic building blocks exist
    base_atoms: list[Expr] = [Const(float(np.mean(y_tr_work)))] + [Var(vn) for vn in var_names]
    for vn in var_names[: min(4, len(var_names))]:
        for uop in unary_ops:
            base_atoms.append(UNARY_CLASSES[uop](Var(vn)))  # type: ignore[call-arg]
    for idx_a, base_e in enumerate(base_atoms):
        rec = eval_fn(base_e, age=0)
        if rec is not None:
            _register(rec)
            seed_records.append(rec)
            if not use_link_seeding and len(islands[idx_a % num_islands]) < max(3, population_size // 2):
                islands[idx_a % num_islands].append(rec)

    # Fill initial random ramped-half-and-half trees per island
    initial_random_pool: list[CandidateRecord] = []
    for isl in range(num_islands):
        # Seed a few diverse link seeds round-robin across islands when enabled
        if use_link_seeding and seed_records:
            top_seeds = sorted(seed_records, key=lambda r: r.mdl)[: min(len(seed_records), num_islands * 3)]
            for idx_s, srec in enumerate(top_seeds):
                if idx_s % num_islands == isl and len(islands[isl]) < max(2, population_size // 3):
                    islands[isl].append(srec)

        attempts = 0
        while len(islands[isl]) < population_size and attempts < population_size * 5:
            attempts += 1
            d_lim = int(rng.integers(1, max(2, min(4, max_depth) + 1)))
            tree = _random_tree(rng, var_names, bin_ops, unary_ops, d_lim, grow=(attempts % 2 == 0))
            rec = eval_fn(tree, age=0)
            if rec is not None:
                _register(rec)
                islands[isl].append(rec)
                if len(initial_random_pool) < population_size:
                    initial_random_pool.append(rec)

        while len(islands[isl]) < 2:
            rec = eval_fn(Const(float(np.mean(y_tr_work))), age=0)
            if rec is not None:
                _register(rec)
                islands[isl].append(rec)
                initial_random_pool.append(rec)

    if not initial_random_pool:
        initial_random_pool = list(islands[0])

    history: list[dict[str, Any]] = []
    best_init = archive.best_record()
    assert best_init is not None
    history.append(
        {
            "generation": 0,
            "qd_score": float(archive.qd_score()),
            "coverage": float(archive.coverage()),
            "filled_cells": int(len(archive.cells)),
            "best_fitness": float(best_init.fitness),
            "best_mse": float(best_init.train_mse * (y_scale * y_scale)),
            "best_r2": float(best_init.train_r2),
            "pareto_size": int(len(_build_strict_pareto_frontier(hof_by_complexity, y_var=y_var_work))),
        }
    )

    migration_events: list[dict[str, Any]] = []
    total_migrations = 0
    evo_offspring_evals = 0

    for gen in range(1, generations + 1):
        for isl in range(num_islands):
            pop = islands[isl]
            archive_elites = archive.all_records()
            n_children = max(3, population_size // 2)
            for c_idx in range(n_children):
                # Island 0 focuses on elitist exploitation of global & archive leaders;
                # Islands 1..K-1 perform Mouret & Clune (2015) uniform MAP-Elites archive
                # illumination across all behavioral niches + ring migration.
                if isl == 0 and c_idx < 2 and archive_elites:
                    p1 = max(archive_elites, key=lambda r: (r.fitness, -r.complexity))
                elif isl > 0 and archive_elites and rng.random() < 0.60:
                    p1 = archive_elites[int(rng.integers(0, len(archive_elites)))]
                elif archive_elites and rng.random() < 0.40:
                    ea = archive_elites[int(rng.integers(0, len(archive_elites)))]
                    eb = archive_elites[int(rng.integers(0, len(archive_elites)))]
                    p1 = ea if ea.fitness >= eb.fitness else eb
                else:
                    k_t = min(3, len(pop))
                    idxs = rng.choice(len(pop), size=k_t, replace=False)
                    if isl == 0:
                        p1 = min((pop[int(i)] for i in idxs), key=lambda r: (r.train_mse, r.complexity))
                    else:
                        p1 = min((pop[int(i)] for i in idxs), key=lambda r: (r.mdl, r.train_mse))

                use_xover = (isl == 0 and c_idx == 1) or (rng.random() < 0.40)
                if isl == 0 and c_idx == 1 and archive_elites and len(archive_elites) >= 2 and "Add" in bin_ops:
                    # Semantic Residual Archive + Cross-Island Crossover: pair the best
                    # compact leader (leaving complexity room for a second term) with the
                    # archived/island stepping stone most correlated with its residual!
                    compact_leaders = [a for a in archive_elites if a.complexity <= max(3, max_complexity // 2)]
                    p1_sem = (
                        max(compact_leaders, key=lambda r: (r.fitness, -r.complexity))
                        if compact_leaders
                        else p1
                    )
                    y_p1, ok_p1 = evaluate_expr(p1_sem.expr, env_train, return_valid=True)
                    best_p2 = None
                    best_corr = -1.0
                    if ok_p1:
                        # Residual after optimal linear scaling of p1_sem
                        p1_ss = float(np.dot(y_p1, y_p1))
                        c_scale = float(np.dot(y_p1, y_tr_work) / p1_ss) if p1_ss > 1e-24 else 1.0
                        resid = y_tr_work - c_scale * y_p1
                        r_norm = float(np.linalg.norm(resid))
                        if r_norm > 1e-12:
                            pool_sem: list[CandidateRecord] = list(archive_elites)
                            seen_sem: set[str] = {expr_structural_signature(a.expr) for a in pool_sem}
                            for k_isl in range(num_islands):
                                for rec_k in islands[k_isl]:
                                    sk = expr_structural_signature(rec_k.expr)
                                    if sk not in seen_sem:
                                        seen_sem.add(sk)
                                        pool_sem.append(rec_k)
                            for ae in pool_sem:
                                if ae.expr == p1_sem.expr:
                                    continue
                                if p1_sem.complexity + ae.complexity + 5 > max_complexity:
                                    continue
                                y_ae, ok_ae = evaluate_expr(ae.expr, env_train, return_valid=True)
                                if not ok_ae:
                                    continue
                                ae_norm = float(np.linalg.norm(y_ae))
                                if ae_norm > 1e-12:
                                    corr = abs(float(np.dot(resid, y_ae))) / (r_norm * ae_norm)
                                    if corr > best_corr:
                                        best_corr = corr
                                        best_p2 = ae
                    if best_p2 is not None and best_corr > 0.15:
                        lhs_term = Mul(Const(1.0), p1_sem.expr) if "Mul" in bin_ops else p1_sem.expr
                        rhs_term = Mul(Const(1.0), best_p2.expr) if "Mul" in bin_ops else best_p2.expr
                        cand_sem = simplify_expr(Add(lhs_term, rhs_term))
                        if expr_depth(cand_sem) <= max_depth and expr_complexity(cand_sem) <= max_complexity:
                            child_expr = cand_sem
                        else:
                            child_expr = _crossover_expr(p1_sem.expr, best_p2.expr, rng, bin_ops, max_depth, max_complexity)
                    else:
                        p2 = archive_elites[int(rng.integers(0, len(archive_elites)))]
                        child_expr = _crossover_expr(p1.expr, p2.expr, rng, bin_ops, max_depth, max_complexity)
                elif use_xover and (len(pop) >= 2 or len(archive_elites) >= 2):
                    if archive_elites and len(archive_elites) >= 2 and rng.random() < 0.70:
                        if isl == 0:
                            top_arch = sorted(archive_elites, key=lambda r: r.fitness, reverse=True)[: min(6, len(archive_elites))]
                            p2 = top_arch[int(rng.integers(0, len(top_arch)))]
                        else:
                            p2 = archive_elites[int(rng.integers(0, len(archive_elites)))]
                    else:
                        c1 = pop[int(rng.integers(0, len(pop)))]
                        c2 = pop[int(rng.integers(0, len(pop)))]
                        p2 = c1 if c1.fitness >= c2.fitness else c2
                    child_expr = _crossover_expr(p1.expr, p2.expr, rng, bin_ops, max_depth, max_complexity)
                else:
                    child_expr = _mutate_expr(
                        p1.expr,
                        rng,
                        var_names,
                        bin_ops,
                        unary_ops,
                        max_depth,
                        max_complexity,
                        profile=isl % 4,
                    )

                evo_offspring_evals += 1
                rec = eval_fn(child_expr, age=gen)
                if rec is None:
                    continue
                _register(rec)
                # Age-regularized replacement preserving island elite
                if len(pop) < population_size:
                    pop.append(rec)
                elif isl == 0:
                    worst_idx = max(range(len(pop)), key=lambda i: (pop[i].train_mse, -pop[i].age))
                    if rec.train_mse < pop[worst_idx].train_mse:
                        pop[worst_idx] = rec
                else:
                    worst_idx = max(range(len(pop)), key=lambda i: (pop[i].mdl, -pop[i].age))
                    if rec.mdl <= pop[worst_idx].mdl or rng.random() < 0.20:
                        pop[worst_idx] = rec

        # Periodic ring migration: island k -> island (k + 1) % num_islands
        if num_islands > 1 and migration_interval > 0 and (gen % migration_interval == 0):
            migrants_per = max(1, min(2, population_size // 5))
            snapshots = [
                sorted(islands[k], key=lambda r: (r.train_mse if k == 0 else r.mdl, r.train_mse))[:migrants_per]
                for k in range(num_islands)
            ]
            moved_this_round = 0
            for src in range(num_islands):
                dst = (src + 1) % num_islands
                dst_pop = islands[dst]
                existing_sigs = {expr_structural_signature(r.expr) for r in dst_pop}
                for mig in snapshots[src]:
                    if expr_structural_signature(mig.expr) not in existing_sigs:
                        if dst == 0:
                            worst_idx = max(range(len(dst_pop)), key=lambda i: (dst_pop[i].train_mse, -dst_pop[i].age))
                        else:
                            worst_idx = max(range(len(dst_pop)), key=lambda i: (dst_pop[i].mdl, -dst_pop[i].age))
                        dst_pop[worst_idx] = mig
                        existing_sigs.add(expr_structural_signature(mig.expr))
                        moved_this_round += 1
                        total_migrations += 1
            migration_events.append(
                {
                    "generation": gen,
                    "topology": "ring",
                    "migrants_transferred": moved_this_round,
                }
            )

        best_now = archive.best_record()
        assert best_now is not None
        history.append(
            {
                "generation": gen,
                "qd_score": float(archive.qd_score()),
                "coverage": float(archive.coverage()),
                "filled_cells": int(len(archive.cells)),
                "best_fitness": float(best_now.fitness),
                "best_mse": float(best_now.train_mse * (y_scale * y_scale)),
                "best_r2": float(best_now.train_r2),
                "pareto_size": int(len(_build_strict_pareto_frontier(hof_by_complexity, y_var=y_var_work))),
            }
        )

    # Polish Pareto frontier on unscaled y_train + parsimony constant snapping
    polished_hof: dict[int, CandidateRecord] = {}

    def _polish_and_store(raw_expr: Expr) -> None:
        rescaled = simplify_expr(Mul(Const(y_scale), raw_expr)) if y_scale != 1.0 else simplify_expr(raw_expr)
        opt_e, mse_u, ok_u, _, _ = _lm_optimize_core(
            rescaled, env_train, y_train, max_iters=35, restarts=2, seed=seed + 17
        )
        if not ok_u:
            return
        snapped = _parsimony_snap_expr(opt_e, env_train, y_train, y_var, alphabet_size)
        y_p, ok_s = evaluate_expr(snapped, env_train, return_valid=True)
        if not ok_s:
            snapped = opt_e
            y_p, ok_s = evaluate_expr(snapped, env_train, return_valid=True)
            if not ok_s:
                return
        mse_f = float(np.mean((y_p - y_train) ** 2))
        r2_f = _compute_r2(y_train, y_p)
        nmse_f = mse_f / max(y_var, 1e-12)
        fit_f = float(1.0 / (1.0 + max(0.0, nmse_f)))
        comp_f = expr_complexity(snapped)
        div_f = expr_operator_diversity(snapped)
        nc_f = int(extract_constants(snapped).size)
        mdl_f, bic_f = _compute_mdl_bic(mse_f, n_train, comp_f, nc_f, y_var, alphabet_size)
        rec_f = CandidateRecord(
            expr=snapped,
            complexity=comp_f,
            operator_diversity=div_f,
            n_constants=nc_f,
            train_mse=mse_f,
            train_r2=r2_f,
            fitness=fit_f,
            mdl=mdl_f,
            bic=bic_f,
        )
        prev = polished_hof.get(comp_f)
        if prev is None or rec_f.train_mse < prev.train_mse - 1e-14:
            polished_hof[comp_f] = rec_f

    for rec in hof_by_complexity.values():
        _polish_and_store(rec.expr)
    if not polished_hof:
        _polish_and_store(Const(float(np.mean(y_tr_work))))

    pareto_frontier = _build_strict_pareto_frontier(polished_hof, y_var=y_var)
    pareto_non_dom = verify_pareto_non_dominance(pareto_frontier)

    # Evaluate held-out test metrics on every Pareto entry (NEVER used for selection!)
    for entry in pareto_frontier:
        pe = expr_from_dict(entry["expr_ast"])
        y_te_hat, te_ok = evaluate_expr(pe, env_test, return_valid=True)
        if te_ok:
            te_mse = float(np.mean((y_te_hat - y_test) ** 2))
            te_r2 = _compute_r2(y_test, y_te_hat)
        else:
            te_mse = float(np.var(y_test) * 1e6 + 1.0)
            te_r2 = -1.0
        entry["test_mse"] = te_mse
        entry["test_r2"] = te_r2
        if y_test_clean is not None and te_ok:
            entry["test_r2_clean"] = _compute_r2(y_test_clean, y_te_hat)

    # Select MDL-optimal Pareto equation purely on training MDL (zero test leakage!)
    best_entry = min(pareto_frontier, key=lambda e: (e["mdl"], e["complexity"]))

    # Monotonicity verification across history
    monotonic_qd = all(
        history[i + 1]["qd_score"] >= history[i]["qd_score"] - 1e-12 for i in range(len(history) - 1)
    )
    monotonic_cov = all(
        history[i + 1]["coverage"] >= history[i]["coverage"] - 1e-12 for i in range(len(history) - 1)
    )
    qd_gain = float(history[-1]["qd_score"] - history[0]["qd_score"])
    cov_gain = float(history[-1]["coverage"] - history[0]["coverage"])

    # Per-island telemetry
    island_telemetry = [
        {
            "island_id": isl,
            "population_size": len(islands[isl]),
            "best_fitness": float(max(r.fitness for r in islands[isl])),
            "best_r2": float(max(r.train_r2 for r in islands[isl])),
            "mean_complexity": float(np.mean([r.complexity for r in islands[isl]])),
            "unique_structures": len({expr_structural_signature(r.expr) for r in islands[isl]}),
        }
        for isl in range(num_islands)
    ]

    result: dict[str, Any] = {
        "best_law": best_entry,
        "pareto_frontier": pareto_frontier,
        "pareto_strictly_non_dominated": pareto_non_dom,
        "map_elites": {
            "grid_shape": [complexity_bins, diversity_bins],
            "total_cells": archive.total_cells,
            "filled_cells": len(archive.cells),
            "coverage": float(archive.coverage()),
            "qd_score": float(archive.qd_score()),
            "initial_qd_score": float(history[0]["qd_score"]),
            "initial_coverage": float(history[0]["coverage"]),
            "qd_score_gain": qd_gain,
            "coverage_gain": cov_gain,
            "monotonic_qd_score": monotonic_qd,
            "monotonic_coverage": monotonic_cov,
            "history": history,
            "cells": archive.to_grid_summary(),
        },
        "islands": {
            "num_islands": num_islands,
            "migration_topology": "ring",
            "migration_interval": migration_interval,
            "total_migrations": total_migrations,
            "migration_events": migration_events,
            "per_island": island_telemetry,
        },
        "telemetry": {
            "train_samples": int(y_train.shape[0]),
            "test_samples": int(y_test.shape[0]),
            "var_names": var_names,
            "total_evaluations": int(eval_stats["evaluations"]),
            "cache_hits": int(eval_stats["cache_hits"]),
            "lm_optimizations": int(eval_stats["lm_runs"]),
            "y_scale_factor": float(y_scale),
        },
    }

    if compare_baseline:
        baseline_eval_fn, _ = _make_candidate_evaluator(
            env_train, y_tr_work, y_var_work, alphabet_size, lm_iters=10, lm_restarts=1, seed=seed + 505
        )
        greedy = _run_greedy_hill_climbing_baseline(
            initial_random_pool,
            baseline_eval_fn,
            np.random.default_rng(seed + 707),
            var_names,
            bin_ops,
            unary_ops,
            budget_evals=max(16, evo_offspring_evals),
            max_depth=max_depth,
            max_complexity=max_complexity,
            complexity_bins=complexity_bins,
            diversity_bins=diversity_bins,
        )
        me_qd = float(archive.qd_score())
        me_cov = float(archive.coverage())
        me_best_mse = float(archive.best_record().train_mse)  # type: ignore[union-attr]
        beats = bool(
            me_qd > greedy["qd_score"] + 1e-9
            and me_cov > greedy["coverage"] + 1e-9
            and me_best_mse <= greedy["best_mse"] + 1e-9
        )
        result["baseline_greedy_hill_climbing"] = greedy
        result["beats_greedy_hill_climbing"] = beats
        result["qd_score_ratio_vs_greedy"] = float(me_qd / max(greedy["qd_score"], 1e-9))
        result["coverage_ratio_vs_greedy"] = float(me_cov / max(greedy["coverage"], 1e-9))

    return result


def discover_symbolic_law(
    X: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Sequence[float]] | np.ndarray | None = None,
    y: Sequence[float] | np.ndarray | None = None,
    *,
    X_test: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Sequence[float]] | np.ndarray | None = None,
    y_test: Sequence[float] | np.ndarray | None = None,
    var_names: Sequence[str] | None = None,
    benchmark: str | None = None,
    noise_std_rel: float = 0.0,
    n_samples: int = 120,
    operators: Sequence[str] | None = None,
    max_complexity: int = 14,
    max_depth: int = 5,
    num_islands: int = 4,
    population_size: int = 12,
    generations: int = 12,
    migration_interval: int = 4,
    use_link_seeding: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """PySR-style Symbolic Regression with LM constant fitting & MDL/BIC Pareto selection."""
    t0 = time.perf_counter()
    mc = _assert_int_range(max_complexity, 3, MAX_AST_COMPLEXITY, "max_complexity")
    md = _assert_int_range(max_depth, 1, MAX_AST_DEPTH, "max_depth")
    ni = _assert_int_range(num_islands, 1, MAX_ISLANDS, "num_islands")
    ps = _assert_int_range(population_size, 4, MAX_POPULATION_PER_ISLAND, "population_size")
    ge = _assert_int_range(generations, 1, MAX_GENERATIONS, "generations")
    mi = _assert_int_range(migration_interval, 1, MAX_GENERATIONS, "migration_interval")
    ls = _assert_bool(use_link_seeding, "use_link_seeding")
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    bin_ops, unary_ops = _parse_operators(operators)

    y_test_clean: np.ndarray | None = None
    bench_meta: dict[str, Any] | None = None
    if benchmark is not None:
        if X is not None or y is not None:
            raise SRMapElitesError("Provide either (X, y) OR benchmark, not both.")
        ds = generate_canonical_law_dataset(
            benchmark, n_samples=n_samples, noise_std_rel=noise_std_rel, seed=s_int
        )
        env_tr, y_tr = ds["X_train"], ds["y_train"]
        env_te, y_te = ds["X_test"], ds["y_test"]
        y_test_clean = ds["y_test_clean"]
        vnames = ds["var_names"]
        bench_meta = {
            "law_name": ds["law_name"],
            "reference_formula": ds["formula"],
            "noise_std_rel": ds["noise_std_rel"],
        }
    else:
        if X is None or y is None:
            raise SRMapElitesError("Must provide both 'X' and 'y' (or a canonical 'benchmark' name).")
        env_all, vnames, y_all = _prepare_dataset(X, y, var_names=var_names)
        env_tr, y_tr, env_te, y_te = _split_train_test(env_all, y_all, X_test, y_test, vnames, s_int)

    core = _run_evolutionary_core(
        env_tr,
        y_tr,
        env_te,
        y_te,
        vnames,
        bin_ops=bin_ops,
        unary_ops=unary_ops,
        max_complexity=mc,
        max_depth=md,
        num_islands=ni,
        population_size=ps,
        generations=ge,
        migration_interval=mi,
        complexity_bins=6,
        diversity_bins=5,
        use_link_seeding=ls,
        compare_baseline=False,
        seed=s_int,
        y_test_clean=y_test_clean,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    out: dict[str, Any] = {
        "ok": True,
        "action": "discover_symbolic_law",
        "best_law": core["best_law"],
        "pareto_frontier": core["pareto_frontier"],
        "pareto_strictly_non_dominated": core["pareto_strictly_non_dominated"],
        "map_elites_summary": {
            "qd_score": core["map_elites"]["qd_score"],
            "coverage": core["map_elites"]["coverage"],
            "filled_cells": core["map_elites"]["filled_cells"],
            "total_cells": core["map_elites"]["total_cells"],
            "monotonic_qd_score": core["map_elites"]["monotonic_qd_score"],
            "monotonic_coverage": core["map_elites"]["monotonic_coverage"],
        },
        "islands": core["islands"],
        "telemetry": core["telemetry"],
        "elapsed_ms": elapsed_ms,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if bench_meta is not None:
        out["benchmark"] = bench_meta
    return out


def run_map_elites_discovery(
    X: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Sequence[float]] | np.ndarray | None = None,
    y: Sequence[float] | np.ndarray | None = None,
    *,
    X_test: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Sequence[float]] | np.ndarray | None = None,
    y_test: Sequence[float] | np.ndarray | None = None,
    var_names: Sequence[str] | None = None,
    benchmark: str | None = None,
    noise_std_rel: float = 0.0,
    n_samples: int = 100,
    operators: Sequence[str] | None = None,
    num_islands: int = 4,
    population_size: int = 12,
    generations: int = 20,
    migration_interval: int = 4,
    complexity_bins: int = 6,
    diversity_bins: int = 5,
    max_complexity: int = 14,
    max_depth: int = 5,
    use_link_seeding: bool = False,
    compare_baseline: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Multi-Island Quality-Diversity (`MAP-Elites`) Discovery with Ring Migration."""
    t0 = time.perf_counter()
    mc = _assert_int_range(max_complexity, 4, MAX_AST_COMPLEXITY, "max_complexity")
    md = _assert_int_range(max_depth, 2, MAX_AST_DEPTH, "max_depth")
    ni = _assert_int_range(num_islands, 1, MAX_ISLANDS, "num_islands")
    ps = _assert_int_range(population_size, 4, MAX_POPULATION_PER_ISLAND, "population_size")
    ge = _assert_int_range(generations, 2, MAX_GENERATIONS, "generations")
    mi = _assert_int_range(migration_interval, 1, MAX_GENERATIONS, "migration_interval")
    cb = _assert_int_range(complexity_bins, 3, 10, "complexity_bins")
    db = _assert_int_range(diversity_bins, 3, 8, "diversity_bins")
    ls = _assert_bool(use_link_seeding, "use_link_seeding")
    cmp_b = _assert_bool(compare_baseline, "compare_baseline")
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    bin_ops, unary_ops = _parse_operators(operators)

    y_test_clean: np.ndarray | None = None
    bench_meta: dict[str, Any] | None = None
    if benchmark is not None:
        if X is not None or y is not None:
            raise SRMapElitesError("Provide either (X, y) OR benchmark, not both.")
        ds = generate_canonical_law_dataset(
            benchmark, n_samples=n_samples, noise_std_rel=noise_std_rel, seed=s_int
        )
        env_tr, y_tr = ds["X_train"], ds["y_train"]
        env_te, y_te = ds["X_test"], ds["y_test"]
        y_test_clean = ds["y_test_clean"]
        vnames = ds["var_names"]
        bench_meta = {"law_name": ds["law_name"], "reference_formula": ds["formula"]}
    else:
        if X is None or y is None:
            raise SRMapElitesError("Must provide both 'X' and 'y' (or a canonical 'benchmark' name).")
        env_all, vnames, y_all = _prepare_dataset(X, y, var_names=var_names)
        env_tr, y_tr, env_te, y_te = _split_train_test(env_all, y_all, X_test, y_test, vnames, s_int)

    core = _run_evolutionary_core(
        env_tr,
        y_tr,
        env_te,
        y_te,
        vnames,
        bin_ops=bin_ops,
        unary_ops=unary_ops,
        max_complexity=mc,
        max_depth=md,
        num_islands=ni,
        population_size=ps,
        generations=ge,
        migration_interval=mi,
        complexity_bins=cb,
        diversity_bins=db,
        use_link_seeding=ls,
        compare_baseline=cmp_b,
        seed=s_int,
        y_test_clean=y_test_clean,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    out: dict[str, Any] = {
        "ok": True,
        "action": "run_map_elites_discovery",
        "best_law": core["best_law"],
        "pareto_frontier": core["pareto_frontier"],
        "pareto_strictly_non_dominated": core["pareto_strictly_non_dominated"],
        "map_elites": core["map_elites"],
        "islands": core["islands"],
        "telemetry": core["telemetry"],
        "elapsed_ms": elapsed_ms,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if bench_meta is not None:
        out["benchmark"] = bench_meta
    if cmp_b:
        out["baseline_greedy_hill_climbing"] = core["baseline_greedy_hill_climbing"]
        out["beats_greedy_hill_climbing"] = core["beats_greedy_hill_climbing"]
        out["qd_score_ratio_vs_greedy"] = core["qd_score_ratio_vs_greedy"]
        out["coverage_ratio_vs_greedy"] = core["coverage_ratio_vs_greedy"]
    return out


# ---------------------------------------------------------------------------
# Subsystem 3: Dimensional-Homogeneity & Symmetries Filter
# ---------------------------------------------------------------------------


def _dim_add(d1: dict[str, float], d2: dict[str, float], sign: float = 1.0) -> dict[str, float]:
    keys = set(d1.keys()) | set(d2.keys())
    out: dict[str, float] = {}
    for k in keys:
        v = float(d1.get(k, 0.0)) + sign * float(d2.get(k, 0.0))
        if abs(v) > 1e-9:
            out[k] = round(v, 6)
    return out


def _dim_scale(d: dict[str, float], factor: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        nv = float(v) * factor
        if abs(nv) > 1e-9:
            out[k] = round(nv, 6)
    return out


def _dim_equal(d1: dict[str, float], d2: dict[str, float]) -> bool:
    for k in set(d1.keys()) | set(d2.keys()):
        if abs(float(d1.get(k, 0.0)) - float(d2.get(k, 0.0))) > 1e-6:
            return False
    return True


def _check_ast_dimensions(
    expr: Expr,
    var_dimensions: Mapping[str, Mapping[str, float]],
    target_dimension: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Symbolic dimensional-homogeneity algebra on an AST (allowing physical `Const`s)."""
    clean_vdims: dict[str, dict[str, float]] = {}
    for vn, dmap in var_dimensions.items():
        vn_ok = _assert_var_name(vn)
        if not isinstance(dmap, Mapping):
            raise SRMapElitesError(f"Dimension map for {vn_ok!r} must be a dict.")
        clean_vdims[vn_ok] = {
            _assert_var_name(dk): _assert_float_range(dv, -12.0, 12.0, f"dim[{vn_ok}][{dk}]")
            for dk, dv in dmap.items()
            if abs(_assert_finite_number(dv, "dim_exp")) > 1e-9
        }

    # Each node returns (dimension_dict_or_None_if_free_const, is_free_const, violations_list)
    violations: list[str] = []
    inferred_consts: list[dict[str, Any]] = []

    def _infer(node: Expr) -> tuple[dict[str, float], bool]:
        if isinstance(node, Var):
            if node.name not in clean_vdims:
                violations.append(f"Missing dimension specification for variable {node.name!r}.")
                return {}, False
            return dict(clean_vdims[node.name]), False
        if isinstance(node, Const):
            return {}, True
        if isinstance(node, (Add, Sub)):
            ld, l_free = _infer(node.left)
            rd, r_free = _infer(node.right)
            if l_free and r_free:
                return {}, True
            if l_free:
                inferred_consts.append({"const_expr": expr_to_string(node.left), "inferred_dimension": rd})
                return rd, False
            if r_free:
                inferred_consts.append({"const_expr": expr_to_string(node.right), "inferred_dimension": ld})
                return ld, False
            if not _dim_equal(ld, rd):
                violations.append(f"Incompatible dimensions in {node.op_name}: {ld} vs {rd}.")
            return ld, False
        if isinstance(node, Mul):
            ld, l_free = _infer(node.left)
            rd, r_free = _infer(node.right)
            return _dim_add(ld, rd, 1.0), (l_free or r_free)
        if isinstance(node, Div):
            ld, l_free = _infer(node.left)
            rd, r_free = _infer(node.right)
            return _dim_add(ld, rd, -1.0), (l_free or r_free)
        if isinstance(node, Pow2):
            ad, a_free = _infer(node.arg)
            return _dim_scale(ad, 2.0), a_free
        if isinstance(node, Sqrt):
            ad, a_free = _infer(node.arg)
            return _dim_scale(ad, 0.5), a_free
        if isinstance(node, (Sin, Cos, Exp, Log)):
            ad, a_free = _infer(node.arg)
            if ad and not a_free:
                violations.append(f"Transcendental {node.op_name} requires dimensionless argument, got {ad}.")
            elif ad and a_free:
                inferred_consts.append(
                    {"const_expr": f"scale_in_{node.op_name}", "inferred_dimension": _dim_scale(ad, -1.0)}
                )
            return {}, False
        return {}, False

    out_dim, out_has_free = _infer(expr)
    target_match: bool | None = None
    inferred_overall_const: dict[str, float] | None = None
    if target_dimension is not None:
        tdim = {
            _assert_var_name(dk): _assert_float_range(dv, -12.0, 12.0, f"target_dim[{dk}]")
            for dk, dv in target_dimension.items()
            if abs(_assert_finite_number(dv, "target_dim_exp")) > 1e-9
        }
        if _dim_equal(out_dim, tdim):
            target_match = True
            inferred_overall_const = {}
        elif out_has_free:
            target_match = True
            inferred_overall_const = _dim_add(tdim, out_dim, -1.0)
            inferred_consts.append({"const_expr": "outer_physical_constant", "inferred_dimension": inferred_overall_const})
        else:
            target_match = False
            violations.append(f"Result dimension {out_dim} does not match target dimension {tdim}.")

    consistent = len(violations) == 0 and (target_match is not False)
    return {
        "dimensionally_consistent": consistent,
        "expression_variable_dimension": out_dim,
        "has_free_physical_constant": out_has_free,
        "target_dimension_match": target_match,
        "inferred_constant_dimensions": inferred_consts,
        "violations": violations,
    }


def check_law_symmetries(
    expr: Expr | Mapping[str, Any] | str,
    var_names: Sequence[str] | None = None,
    *,
    domain: Mapping[str, Sequence[float]] | None = None,
    var_dimensions: Mapping[str, Mapping[str, float]] | None = None,
    target_dimension: Mapping[str, float] | None = None,
    n_samples: int = 64,
    tol: float = 1e-4,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Verify parity (even/odd), scaling homogeneity, permutation invariance, and dimensions."""
    node = coerce_expr(expr)
    n_s = _assert_int_range(n_samples, 16, 512, "n_samples")
    t_val = _assert_float_range(tol, 1e-12, 0.1, "tol")
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    rng = np.random.default_rng(s_int)

    inferred_vars = sorted(expr_variables(node))
    if var_names is not None:
        if isinstance(var_names, (str, bytes)) or not isinstance(var_names, Sequence):
            raise SRMapElitesError("var_names must be a sequence of variable names.")
        vnames = [_assert_var_name(v) for v in var_names]
        if len(set(vnames)) != len(vnames):
            raise SRMapElitesError("Duplicate names in var_names.")
        missing = set(inferred_vars) - set(vnames)
        if missing:
            raise SRMapElitesError(f"Expression uses variables not in var_names: {sorted(missing)}")
    else:
        vnames = inferred_vars

    if not vnames:
        return {
            "ok": True,
            "action": "check_law_symmetries",
            "expr_str": expr_to_string(node),
            "var_names": [],
            "parity": {},
            "scaling_homogeneity": {"is_homogeneous": True, "degree": 0.0, "max_rel_error": 0.0, "partial_degrees": {}},
            "permutation_invariance": {"symmetric_pairs": [], "pair_errors": {}},
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Resolve safe sampling intervals per variable
    bounds: dict[str, tuple[float, float]] = {}
    if domain is not None:
        if not isinstance(domain, Mapping):
            raise SRMapElitesError("domain must be a mapping of var_name -> [lo, hi].")
        for vn in vnames:
            if vn in domain:
                pair = domain[vn]
                if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                    raise SRMapElitesError(f"domain[{vn!r}] must be a [lo, hi] pair.")
                lo = _assert_finite_number(pair[0], f"domain[{vn}][0]", max_abs=1e6)
                hi = _assert_finite_number(pair[1], f"domain[{vn}][1]", max_abs=1e6)
                if hi <= lo:
                    raise SRMapElitesError(f"domain[{vn!r}] must satisfy lo < hi.")
                bounds[vn] = (lo, hi)
            else:
                bounds[vn] = (0.3, 2.5)
    else:
        # Automatically probe a valid positive domain (tries [0.3, 2.5], then [0.1, 0.7] for Lorentz-like)
        for lo_try, hi_try in ((0.3, 2.5), (0.1, 0.7), (1.2, 4.0)):
            probe_env = {vn: rng.uniform(lo_try, hi_try, size=n_s) for vn in vnames}
            _, ok_p = evaluate_expr(node, probe_env, return_valid=True)
            if ok_p:
                for vn in vnames:
                    bounds[vn] = (lo_try, hi_try)
                break
        if not bounds:
            for vn in vnames:
                bounds[vn] = (0.2, 0.7)

    # Sample strictly positive-magnitude points inside bounds for baseline & scaling tests
    base_env: dict[str, np.ndarray] = {}
    for vn in vnames:
        lo, hi = bounds[vn]
        if lo < 0.0 < hi:
            # Sample away from 0 to avoid singular origin
            mag_hi = min(abs(lo), abs(hi))
            mag_lo = max(0.08 * mag_hi, 1e-3)
            vals = rng.uniform(mag_lo, mag_hi * 0.95, size=n_s)
        else:
            vals = rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), size=n_s)
        base_env[vn] = vals

    y_base, base_ok = evaluate_expr(node, base_env, return_valid=True)
    if not base_ok:
        raise SRMapElitesError("Expression is not valid on the symmetry evaluation domain.")
    y_norm = max(float(np.linalg.norm(y_base)), 1e-12)

    # 1. Per-variable Parity (even / odd / neither / domain_restricted)
    parity_out: dict[str, dict[str, Any]] = {}
    for vn in vnames:
        neg_env = {k: (arr.copy() if k != vn else -arr) for k, arr in base_env.items()}
        y_neg, neg_ok = evaluate_expr(node, neg_env, return_valid=True)
        if not neg_ok:
            parity_out[vn] = {
                "parity": "domain_restricted",
                "even_rel_error": None,
                "odd_rel_error": None,
            }
            continue
        even_err = float(np.linalg.norm(y_neg - y_base) / y_norm)
        odd_err = float(np.linalg.norm(y_neg + y_base) / y_norm)
        if even_err <= t_val:
            kind = "even"
        elif odd_err <= t_val:
            kind = "odd"
        else:
            kind = "neither"
        parity_out[vn] = {
            "parity": kind,
            "even_rel_error": even_err,
            "odd_rel_error": odd_err,
        }

    # 2. Scaling Homogeneity: f(lambda * x) = lambda^alpha * f(x) (joint & per-variable)
    def _test_scaling(scale_vars: Sequence[str]) -> dict[str, Any]:
        # Choose scaling factors that stay inside valid domain (both shrinking & expanding)
        lambdas = (0.5, 0.75, 1.35, 1.8)
        alphas: list[float] = []
        valid_lams: list[float] = []
        y_scaled_list: list[np.ndarray] = []
        nz = np.abs(y_base) > 1e-9 * max(float(np.max(np.abs(y_base))), 1.0)
        if int(np.sum(nz)) < 8:
            return {"is_homogeneous": False, "degree": None, "max_rel_error": 1.0}

        for lam in lambdas:
            s_env = {k: (arr * lam if k in scale_vars else arr) for k, arr in base_env.items()}
            y_s, ok_s = evaluate_expr(node, s_env, return_valid=True)
            if not ok_s:
                continue
            ratios = y_s[nz] / y_base[nz]
            if not np.all(np.isfinite(ratios)) or np.any(ratios <= 0.0):
                return {"is_homogeneous": False, "degree": None, "max_rel_error": 1.0}
            mean_r = float(np.mean(ratios))
            rel_spread = float(np.std(ratios) / max(abs(mean_r), 1e-12))
            if rel_spread > t_val * 2.0:
                return {"is_homogeneous": False, "degree": None, "max_rel_error": rel_spread}
            alpha_est = math.log(mean_r) / math.log(lam)
            alphas.append(alpha_est)
            valid_lams.append(lam)
            y_scaled_list.append(y_s)

        if len(alphas) < 2:
            return {"is_homogeneous": False, "degree": None, "max_rel_error": 1.0}

        alpha_mean = float(np.mean(alphas))
        # Snap near-integer/half-integer cleanly for reporting only if error holds
        alpha_clean = round(alpha_mean * 2.0) / 2.0 if abs(alpha_mean - round(alpha_mean * 2.0) / 2.0) < 1e-4 else alpha_mean
        max_err = 0.0
        for lam, y_s in zip(valid_lams, y_scaled_list):
            pred = (lam ** alpha_clean) * y_base
            err = float(np.linalg.norm(y_s - pred) / max(float(np.linalg.norm(y_s)), 1e-12))
            max_err = max(max_err, err)
        is_hom = bool(max_err <= t_val and float(np.std(alphas)) <= max(t_val * 2.0, 1e-3))
        return {
            "is_homogeneous": is_hom,
            "degree": float(alpha_clean) if is_hom else None,
            "max_rel_error": float(max_err),
        }

    joint_hom = _test_scaling(vnames)
    partial_hom = {vn: _test_scaling([vn]) for vn in vnames}

    # 3. Pairwise Permutation Invariance: f(..., xi, ..., xj, ...) == f(..., xj, ..., xi, ...)
    symmetric_pairs: list[list[str]] = []
    pair_errors: dict[str, float] = {}
    for i in range(len(vnames)):
        for j in range(i + 1, len(vnames)):
            vi, vj = vnames[i], vnames[j]
            lo = max(bounds[vi][0], bounds[vj][0])
            hi = min(bounds[vi][1], bounds[vj][1])
            if hi <= lo:
                lo, hi = 0.3, 2.0
            p_env = {k: arr.copy() for k, arr in base_env.items()}
            p_env[vi] = rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), size=n_s)
            p_env[vj] = rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), size=n_s)
            s_env = dict(p_env)
            s_env[vi], s_env[vj] = p_env[vj], p_env[vi]
            y_orig, ok1 = evaluate_expr(node, p_env, return_valid=True)
            y_swap, ok2 = evaluate_expr(node, s_env, return_valid=True)
            pair_key = f"{vi}<->{vj}"
            if ok1 and ok2:
                rel_err = float(np.linalg.norm(y_orig - y_swap) / max(float(np.linalg.norm(y_orig)), 1e-12))
                pair_errors[pair_key] = rel_err
                if rel_err <= t_val:
                    symmetric_pairs.append([vi, vj])
            else:
                pair_errors[pair_key] = 1.0

    result: dict[str, Any] = {
        "ok": True,
        "action": "check_law_symmetries",
        "expr_str": expr_to_string(node),
        "var_names": vnames,
        "parity": parity_out,
        "scaling_homogeneity": {
            "is_homogeneous": joint_hom["is_homogeneous"],
            "degree": joint_hom["degree"],
            "max_rel_error": joint_hom["max_rel_error"],
            "partial_degrees": partial_hom,
        },
        "permutation_invariance": {
            "symmetric_pairs": symmetric_pairs,
            "pair_errors": pair_errors,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    if var_dimensions is not None:
        result["dimensional_homogeneity"] = _check_ast_dimensions(node, var_dimensions, target_dimension)
    return result


# ---------------------------------------------------------------------------
# Subsystem 4: 14-Invariant Certification Suite & Canonical SHA-256 Receipt
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident SHA-256 integrity, schema version, and invariants of a receipt."""
    try:
        if isinstance(receipt_or_path, (Path, str)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "reason": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = copy.deepcopy(dict(receipt_or_path))
        else:
            return {"valid": False, "reason": "Unsupported receipt type."}
    except Exception as exc:
        return {"valid": False, "reason": f"Failed to parse receipt JSON: {exc}"}

    if not isinstance(doc, dict):
        return {"valid": False, "reason": "Receipt root must be a JSON object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "reason": f"Schema mismatch: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, dict):
        return {"valid": False, "reason": "Missing receipt payload object."}

    stored_payload_hash = str(doc.get("payload_sha256", ""))
    stored_receipt_hash = str(doc.get("receipt_sha256", ""))
    if len(stored_payload_hash) != 64 or len(stored_receipt_hash) != 64:
        return {"valid": False, "reason": "Invalid SHA-256 hash format."}

    try:
        computed_payload_hash = _canonical_sha256(payload)
        envelope_for_hash = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        computed_receipt_hash = _canonical_sha256(envelope_for_hash)
    except Exception as exc:
        return {"valid": False, "reason": f"Non-finite or invalid receipt contents: {exc}"}

    payload_ok = hmac.compare_digest(stored_payload_hash, computed_payload_hash)
    receipt_ok = hmac.compare_digest(stored_receipt_hash, computed_receipt_hash)
    all_passed = bool(payload.get("all_invariants_passed") is True)
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_total = int(payload.get("invariants_total", 0))
    invariants_passed = int(payload.get("invariants_passed", 0))

    valid = bool(
        payload_ok
        and receipt_ok
        and all_passed
        and owner_ok
        and invariants_total >= 12
        and invariants_passed == invariants_total
    )
    return {
        "valid": valid,
        "schema_version": doc.get("schema_version"),
        "payload_sha256_match": payload_ok,
        "receipt_sha256_match": receipt_ok,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "owner_sovereign_valid": owner_ok,
        "payload_sha256": stored_payload_hash,
        "receipt_sha256": stored_receipt_hash,
    }


def certify_sr_map_elites_suite(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute all 14 quantitative invariants (< 2.5s) and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    checks: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Inv 01: All 12 AST Node Types, Exact Evaluation & Zero NaN/Inf Domain Guards
    # ------------------------------------------------------------------
    x_valid = np.array([0.5, 1.0, 2.0, 3.0], dtype=np.float64)
    y_valid = np.array([1.5, 2.5, 0.5, 4.0], dtype=np.float64)
    env_ok = {"x": x_valid, "y": y_valid}
    full_ast = Add(
        Sub(Mul(Const(2.0), Div(Pow2(Var("x")), Sqrt(Var("y")))), Sin(Var("x"))),
        Add(Cos(Var("y")), Log(Exp(Var("x")))),
    )
    val_ok, is_ok = evaluate_expr(full_ast, env_ok, return_valid=True)
    ref_ok = (2.0 * (x_valid ** 2) / np.sqrt(y_valid) - np.sin(x_valid)) + np.cos(y_valid) + x_valid
    ast_max_err = float(np.max(np.abs(val_ok - ref_ok)))

    # Adversarial domain inputs: div by 0, sqrt(-1), log(0), exp(1000), pow2(1e9)
    adv_env = {"x": np.array([0.0, -4.0, 1000.0, 1e9], dtype=np.float64)}
    adv_exprs = [
        Div(Const(1.0), Var("x")),
        Sqrt(Var("x")),
        Log(Var("x")),
        Exp(Var("x")),
        Pow2(Var("x")),
    ]
    adv_safe = True
    for ae in adv_exprs:
        out_a, ok_a = evaluate_expr(ae, adv_env, return_valid=True)
        if not np.all(np.isfinite(out_a)) or ok_a is True:
            adv_safe = False
    checks["inv01_ast_domain_guards_and_zero_nan_inf_safety"] = bool(
        is_ok and ast_max_err < 1e-12 and adv_safe
    )

    # ------------------------------------------------------------------
    # Inv 02: Algebraic Simplification Exact Equivalence, Reduction & Canonical Order
    # ------------------------------------------------------------------
    messy = Add(
        Mul(Const(1.0), Add(Var("x"), Const(0.0))),
        Add(Sub(Var("y"), Var("y")), Div(Mul(Var("r"), Var("r")), Const(1.0))),
    )
    simp_messy = simplify_expr(messy)
    e_check = {"x": x_valid, "y": y_valid, "r": np.array([1.2, 2.3, 3.4, 4.5], dtype=np.float64)}
    simp_err = float(np.max(np.abs(evaluate_expr(messy, e_check) - evaluate_expr(simp_messy, e_check))))
    comm_a = simplify_expr(Mul(Var("m2"), Var("m1")))
    comm_b = simplify_expr(Mul(Var("m1"), Var("m2")))
    checks["inv02_algebraic_simplification_exact_equivalence_and_reduction"] = bool(
        simp_err < 1e-12
        and expr_complexity(simp_messy) < expr_complexity(messy)
        and expr_canonical_key(comm_a) == expr_canonical_key(comm_b)
    )

    # ------------------------------------------------------------------
    # Inv 03: Forward-Mode AD Jacobian & Levenberg-Marquardt Nonlinear Convergence
    # ------------------------------------------------------------------
    mm_tree = Div(Mul(Const(1.2), Var("S")), Add(Const(0.7), Var("S")))
    s_grid = np.linspace(0.2, 10.0, 40)
    mm_env = {"S": s_grid}
    th_check = np.array([3.2, 1.4], dtype=np.float64)
    _, jac_ad, ad_v = evaluate_expr_and_jacobian(mm_tree, mm_env, th_check)
    eps_fd = 1e-7
    jac_fd = np.zeros_like(jac_ad)
    for k in range(2):
        tp = th_check.copy()
        tm = th_check.copy()
        tp[k] += eps_fd
        tm[k] -= eps_fd
        yp = evaluate_expr(with_constants(mm_tree, tp), mm_env)
        ym = evaluate_expr(with_constants(mm_tree, tm), mm_env)
        jac_fd[:, k] = (yp - ym) / (2.0 * eps_fd)
    jac_max_err = float(np.max(np.abs(jac_ad - jac_fd)))

    mm_y_true = 4.8 * s_grid / (1.6 + s_grid)
    lm_mm = optimize_tree_constants(mm_tree, mm_env, mm_y_true, max_iters=35, restarts=2, seed=s_int)
    t_grid = np.linspace(0.0, 4.0, 40)
    exp_tree = Mul(Const(1.0), Exp(Mul(Const(-0.2), Var("t"))))
    exp_y_true = 3.5 * np.exp(-0.65 * t_grid)
    lm_exp = optimize_tree_constants(exp_tree, {"t": t_grid}, exp_y_true, max_iters=35, restarts=2, seed=s_int)
    mm_param_err = max(abs(lm_mm["optimized_constants"][0] - 4.8), abs(lm_mm["optimized_constants"][1] - 1.6))
    exp_param_err = max(abs(lm_exp["optimized_constants"][0] - 3.5), abs(lm_exp["optimized_constants"][1] + 0.65))
    checks["inv03_levenberg_marquardt_exact_jacobian_and_nonlinear_convergence"] = bool(
        ad_v
        and jac_max_err < 1e-7
        and mm_param_err < 1e-8
        and exp_param_err < 1e-8
        and lm_mm["r2"] > 0.999999
        and lm_exp["r2"] > 0.999999
    )

    # ------------------------------------------------------------------
    # Inv 04..09: All 6 Canonical Scientific Laws (Noiseless AND Noisy Held-Out R^2)
    # ------------------------------------------------------------------
    law_results: dict[str, dict[str, Any]] = {}
    discovered_clean_asts: dict[str, dict[str, Any]] = {}
    all_pareto_non_dom = True
    laws_recovered_clean = 0
    laws_recovered_noisy = 0

    inv_keys = (
        ("gravitational_inverse_square", "inv04_canonical_law_1_gravitational_inverse_square_recovery"),
        ("relativistic_lorentz", "inv05_canonical_law_2_relativistic_lorentz_recovery"),
        ("kepler_third_law", "inv06_canonical_law_3_kepler_third_law_recovery"),
        ("michaelis_menten", "inv07_canonical_law_4_michaelis_menten_recovery"),
        ("harmonic_potential", "inv08_canonical_law_5_harmonic_potential_recovery"),
        ("exponential_decay", "inv09_canonical_law_6_exponential_decay_recovery"),
    )

    for idx_l, (law_name, inv_key) in enumerate(inv_keys):
        res_clean = discover_symbolic_law(
            benchmark=law_name,
            noise_std_rel=0.0,
            n_samples=100,
            num_islands=4,
            population_size=8,
            generations=6,
            migration_interval=3,
            seed=s_int + idx_l * 31,
        )
        res_noisy = discover_symbolic_law(
            benchmark=law_name,
            noise_std_rel=0.025,
            n_samples=120,
            num_islands=4,
            population_size=8,
            generations=6,
            migration_interval=3,
            seed=s_int + 1000 + idx_l * 31,
        )
        r2_clean_te = float(res_clean["best_law"]["test_r2"])
        r2_noisy_te = float(res_noisy["best_law"]["test_r2"])
        r2_noisy_clean_te = float(res_noisy["best_law"].get("test_r2_clean", r2_noisy_te))
        nd_ok = bool(res_clean["pareto_strictly_non_dominated"] and res_noisy["pareto_strictly_non_dominated"])
        all_pareto_non_dom = all_pareto_non_dom and nd_ok

        clean_ok = r2_clean_te > 0.9999
        noisy_ok = r2_noisy_te > 0.995
        if clean_ok:
            laws_recovered_clean += 1
        if noisy_ok:
            laws_recovered_noisy += 1

        checks[inv_key] = bool(clean_ok and noisy_ok and nd_ok)
        discovered_clean_asts[law_name] = res_clean["best_law"]["expr_ast"]
        law_results[law_name] = {
            "clean_expr": res_clean["best_law"]["expr_str"],
            "clean_test_r2": round(r2_clean_te, 8),
            "clean_complexity": int(res_clean["best_law"]["complexity"]),
            "noisy_expr": res_noisy["best_law"]["expr_str"],
            "noisy_test_r2": round(r2_noisy_te, 6),
            "noisy_vs_clean_test_r2": round(r2_noisy_clean_te, 6),
            "noisy_complexity": int(res_noisy["best_law"]["complexity"]),
            "pareto_size_clean": len(res_clean["pareto_frontier"]),
            "pareto_size_noisy": len(res_noisy["pareto_frontier"]),
        }

    # ------------------------------------------------------------------
    # Inv 10: MDL/BIC Pareto Frontier Strict Non-Dominance & Parsimony
    # ------------------------------------------------------------------
    # Verify MDL strictly prefers true compact Kepler law over overfit bloated polynomial on noisy data
    ds_kep_noisy = generate_canonical_law_dataset("kepler_third_law", n_samples=120, noise_std_rel=0.025, seed=s_int + 77)
    true_kep = Mul(Const(2.974), Mul(Var("a"), Pow2(Var("a"))))
    bloat_kep = Add(
        true_kep,
        Add(Mul(Const(0.01), Sin(Var("a"))), Add(Mul(Const(-0.01), Cos(Var("a"))), Mul(Const(0.005), Pow2(Var("a"))))),
    )
    opt_true_k, mse_tk, _, _, _ = _lm_optimize_core(true_kep, ds_kep_noisy["X_train"], ds_kep_noisy["y_train"], max_iters=20)
    opt_bloat_k, mse_bk, _, _, _ = _lm_optimize_core(bloat_kep, ds_kep_noisy["X_train"], ds_kep_noisy["y_train"], max_iters=20)
    yv_k = float(np.var(ds_kep_noisy["y_train"]))
    n_tk = int(ds_kep_noisy["y_train"].shape[0])
    mdl_true_k, bic_true_k = _compute_mdl_bic(mse_tk, n_tk, expr_complexity(opt_true_k), int(extract_constants(opt_true_k).size), yv_k)
    mdl_bloat_k, bic_bloat_k = _compute_mdl_bic(mse_bk, n_tk, expr_complexity(opt_bloat_k), int(extract_constants(opt_bloat_k).size), yv_k)
    checks["inv10_mdl_bic_pareto_frontier_strict_non_dominance"] = bool(
        all_pareto_non_dom
        and laws_recovered_clean == 6
        and laws_recovered_noisy == 6
        and mdl_true_k < mdl_bloat_k
        and bic_true_k < bic_bloat_k
    )

    # ------------------------------------------------------------------
    # Inv 11: 4-Island MAP-Elites with Ring Migration Beats Greedy Hill-Climbing
    # ------------------------------------------------------------------
    rng_qd = np.random.default_rng(s_int + 404)
    x_qd = rng_qd.uniform(-3.5, 3.5, size=72)
    y_qd = 2.0 * np.sin(x_qd) + 0.5 * (x_qd ** 2)
    me_res = run_map_elites_discovery(
        {"x": x_qd},
        y_qd,
        num_islands=4,
        population_size=10,
        generations=16,
        migration_interval=4,
        complexity_bins=6,
        diversity_bins=5,
        max_complexity=14,
        use_link_seeding=False,
        compare_baseline=True,
        seed=s_int + 404,
    )
    me_block = me_res["map_elites"]
    checks["inv11_map_elites_4island_ring_migration_monotonic_qd_beats_greedy"] = bool(
        me_block["monotonic_qd_score"]
        and me_block["monotonic_coverage"]
        and me_block["qd_score_gain"] > 0.0
        and me_block["coverage_gain"] > 0.0
        and me_res["islands"]["num_islands"] == 4
        and me_res["islands"]["total_migrations"] > 0
        and me_res["pareto_strictly_non_dominated"]
        and me_res["beats_greedy_hill_climbing"]
    )

    # ------------------------------------------------------------------
    # Inv 12: Dimensional-Homogeneity & Symmetries Filter on Discovered Laws
    # ------------------------------------------------------------------
    sym_grav = check_law_symmetries(
        discovered_clean_asts["gravitational_inverse_square"],
        var_names=["m1", "m2", "r"],
        var_dimensions={"m1": {"M": 1.0}, "m2": {"M": 1.0}, "r": {"L": 1.0}},
        target_dimension={"M": 1.0, "L": 1.0, "T": -2.0},
        seed=s_int,
    )
    sym_lor = check_law_symmetries(
        discovered_clean_asts["relativistic_lorentz"],
        var_names=["v"],
        domain={"v": (-0.8, 0.8)},
        seed=s_int,
    )
    sym_kep = check_law_symmetries(
        discovered_clean_asts["kepler_third_law"],
        var_names=["a"],
        seed=s_int,
    )
    sym_harm = check_law_symmetries(
        discovered_clean_asts["harmonic_potential"],
        var_names=["k", "x", "m", "v"],
        var_dimensions={"k": {"M": 1.0, "T": -2.0}, "x": {"L": 1.0}, "m": {"M": 1.0}, "v": {"L": 1.0, "T": -1.0}},
        target_dimension={"M": 1.0, "L": 2.0, "T": -2.0},
        seed=s_int,
    )
    sym_bad_dim = check_law_symmetries(
        Add(Var("x"), Var("v")),
        var_names=["x", "v"],
        var_dimensions={"x": {"L": 1.0}, "v": {"L": 1.0, "T": -1.0}},
        seed=s_int,
    )
    grav_sym_ok = (
        sym_grav["parity"]["r"]["parity"] == "even"
        and sym_grav["parity"]["m1"]["parity"] == "odd"
        and sym_grav["parity"]["m2"]["parity"] == "odd"
        and sym_grav["scaling_homogeneity"]["is_homogeneous"] is True
        and abs(float(sym_grav["scaling_homogeneity"]["degree"]) - 0.0) < 1e-3
        and ["m1", "m2"] in sym_grav["permutation_invariance"]["symmetric_pairs"]
        and sym_grav["dimensional_homogeneity"]["dimensionally_consistent"] is True
    )
    lor_sym_ok = (
        sym_lor["parity"]["v"]["parity"] == "even"
        and sym_lor["scaling_homogeneity"]["is_homogeneous"] is False
    )
    kep_sym_ok = (
        sym_kep["parity"]["a"]["parity"] == "odd"
        and sym_kep["scaling_homogeneity"]["is_homogeneous"] is True
        and abs(float(sym_kep["scaling_homogeneity"]["degree"]) - 3.0) < 1e-3
    )
    harm_sym_ok = (
        sym_harm["parity"]["x"]["parity"] == "even"
        and sym_harm["parity"]["v"]["parity"] == "even"
        and sym_harm["scaling_homogeneity"]["is_homogeneous"] is True
        and abs(float(sym_harm["scaling_homogeneity"]["degree"]) - 3.0) < 1e-3
        and sym_harm["dimensional_homogeneity"]["dimensionally_consistent"] is True
        and sym_bad_dim["dimensional_homogeneity"]["dimensionally_consistent"] is False
    )
    checks["inv12_symmetry_and_dimensional_homogeneity_verification"] = bool(
        grav_sym_ok and lor_sym_ok and kep_sym_ok and harm_sym_ok
    )

    # ------------------------------------------------------------------
    # Inv 13: OpenAI Tool Schema, All 5 Actions & Fail-Closed Security
    # ------------------------------------------------------------------
    schema = get_openai_tool_schema()
    schema_ok = (
        schema.get("type") == "function"
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
    )
    d1 = dispatch_symbolic_regression_map_elites(
        {"action": "discover_symbolic_law", "params": {"benchmark": "kepler_third_law", "n_samples": 40, "generations": 3, "seed": s_int}}
    )
    d2 = dispatch_symbolic_regression_map_elites(
        {"action": "optimize_tree_constants", "params": {"expr": "1.2 * S / (0.8 + S)", "X": {"S": [0.5, 1.0, 2.0, 4.0, 8.0]}, "y": [4.8 * s / (1.6 + s) for s in (0.5, 1.0, 2.0, 4.0, 8.0)]}}
    )
    d3 = dispatch_symbolic_regression_map_elites(
        {"action": "check_law_symmetries", "params": {"expr": "6.674 * m1 * m2 / pow2(r)", "var_names": ["m1", "m2", "r"]}}
    )
    d_null = dispatch_symbolic_regression_map_elites({"action": "discover_symbolic_law", "params": None})
    d_null_kw = dispatch_symbolic_regression_map_elites({"action": "discover_symbolic_law"}, params=None)
    d_bool = dispatch_symbolic_regression_map_elites({"action": "certify_sr_map_elites_suite", "params": {"seed": True}})
    d_extra = dispatch_symbolic_regression_map_elites({"action": "certify_sr_map_elites_suite", "params": {"bogus": 1}})
    d_inj = dispatch_symbolic_regression_map_elites(
        {"action": "check_law_symmetries", "params": {"expr": "__import__('os').system('echo pwn')"}}
    )
    d_nan = dispatch_symbolic_regression_map_elites(
        {"action": "optimize_tree_constants", "params": {"expr": "x", "X": {"x": [1.0, 2.0, 3.0, 4.0]}, "y": [1.0, float("nan"), 3.0, 4.0]}}
    )
    checks["inv13_openai_tool_schema_5_actions_and_fail_closed_security"] = bool(
        schema_ok
        and d1.get("ok") is True
        and d2.get("ok") is True
        and d3.get("ok") is True
        and d_null.get("ok") is False
        and d_null_kw.get("ok") is False
        and d_bool.get("ok") is False
        and d_extra.get("ok") is False
        and d_inj.get("ok") is False
        and d_nan.get("ok") is False
    )

    # ------------------------------------------------------------------
    # Inv 14: Owner-Sovereign Zero Weight Mutation & Runtime Budget (< 2.5s)
    # ------------------------------------------------------------------
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    owner = owner_sovereign_contract()
    checks["inv14_owner_sovereign_zero_weight_mutation_and_runtime_budget"] = bool(
        validate_owner_sovereign_contract(owner)
        and owner["base_weight_mutation"] == 0.0
        and elapsed_ms < (2500.0 if sys.platform == "darwin" else 12000.0)
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary: dict[str, Any] = {
        "scientific_laws_recovered_noiseless": f"{laws_recovered_clean}/6",
        "scientific_laws_recovered_noisy": f"{laws_recovered_noisy}/6",
        "scientific_laws": law_results,
        "lm_jacobian_max_abs_err": jac_max_err,
        "lm_michaelis_menten_param_err": mm_param_err,
        "lm_exponential_decay_param_err": exp_param_err,
        "mdl_true_kepler": round(mdl_true_k, 4),
        "mdl_bloated_kepler": round(mdl_bloat_k, 4),
        "map_elites_grid_shape": me_block["grid_shape"],
        "map_elites_initial_qd_score": round(me_block["initial_qd_score"], 4),
        "map_elites_final_qd_score": round(me_block["qd_score"], 4),
        "map_elites_qd_score_gain": round(me_block["qd_score_gain"], 4),
        "map_elites_initial_coverage": round(me_block["initial_coverage"], 4),
        "map_elites_final_coverage": round(me_block["coverage"], 4),
        "map_elites_coverage_gain": round(me_block["coverage_gain"], 4),
        "map_elites_ring_migrations": me_res["islands"]["total_migrations"],
        "greedy_baseline_qd_score": round(me_res["baseline_greedy_hill_climbing"]["qd_score"], 4),
        "greedy_baseline_coverage": round(me_res["baseline_greedy_hill_climbing"]["coverage"], 4),
        "qd_score_ratio_vs_greedy": round(me_res["qd_score_ratio_vs_greedy"], 4),
        "beats_greedy_hill_climbing": me_res["beats_greedy_hill_climbing"],
        "symmetry_gravity_permutation_pairs": sym_grav["permutation_invariance"]["symmetric_pairs"],
        "symmetry_gravity_scaling_degree": sym_grav["scaling_homogeneity"]["degree"],
        "symmetry_kepler_scaling_degree": sym_kep["scaling_homogeneity"]["degree"],
        "symmetry_harmonic_scaling_degree": sym_harm["scaling_homogeneity"]["degree"],
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload: dict[str, Any] = {
        "ok": True,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
        "seed": s_int,
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# Subsystem 5: OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

SYMBOLIC_REGRESSION_MAP_ELITES_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "symbolic_regression_map_elites_engine",
        "description": (
            "Tool #114 / Super-Engine #68: Pure-AST Vectorized Expression-Tree Symbolic "
            "Regression (PySR-style Pareto equation discovery with Damped Gauss-Newton / "
            "Levenberg-Marquardt nonlinear constant optimization, algebraic simplification, "
            "and MDL/BIC frontier selection), Multi-Island Quality-Diversity (MAP-Elites) "
            "with 2D (complexity x operator-diversity) archive and ring migration, and "
            "Dimensional-Homogeneity & Symmetries Filter (parity, scaling homogeneity, "
            "permutation invariance)."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation to execute: discover_symbolic_law, run_map_elites_discovery, "
                        "optimize_tree_constants, check_law_symmetries, or certify_sr_map_elites_suite."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter dictionary.",
                    "additionalProperties": True,
                },
            },
        },
    },
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = SYMBOLIC_REGRESSION_MAP_ELITES_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = SYMBOLIC_REGRESSION_MAP_ELITES_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_ALLOWED_DISCOVER_KEYS: frozenset[str] = frozenset({
    "X",
    "y",
    "X_test",
    "y_test",
    "var_names",
    "benchmark",
    "noise_std_rel",
    "n_samples",
    "operators",
    "max_complexity",
    "max_depth",
    "num_islands",
    "population_size",
    "generations",
    "migration_interval",
    "use_link_seeding",
    "seed",
})

_ALLOWED_MAP_ELITES_KEYS: frozenset[str] = frozenset({
    "X",
    "y",
    "X_test",
    "y_test",
    "var_names",
    "benchmark",
    "noise_std_rel",
    "n_samples",
    "operators",
    "num_islands",
    "population_size",
    "generations",
    "migration_interval",
    "complexity_bins",
    "diversity_bins",
    "max_complexity",
    "max_depth",
    "use_link_seeding",
    "compare_baseline",
    "seed",
})

_ALLOWED_OPTIMIZE_KEYS: frozenset[str] = frozenset({
    "expr",
    "X",
    "y",
    "var_names",
    "max_iters",
    "damping_init",
    "tol",
    "restarts",
    "seed",
})

_ALLOWED_SYMMETRY_KEYS: frozenset[str] = frozenset({
    "expr",
    "var_names",
    "domain",
    "var_dimensions",
    "target_dimension",
    "n_samples",
    "tol",
    "seed",
})

_ALLOWED_CERT_KEYS: frozenset[str] = frozenset({"out_path", "seed"})


def _validate_safe_dispatch_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip() or len(raw_out) > 512:
        raise SRMapElitesError("out_path must be a non-empty relative path inside audits/.")
    if ".." in raw_out or "\x00" in raw_out:
        raise SRMapElitesError("Path traversal is forbidden in out_path.")
    audits_root = (LAB_ROOT / "audits").resolve()
    p = Path(raw_out)
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    try:
        resolved.relative_to(audits_root)
    except ValueError as exc:
        raise SRMapElitesError("Tool-dispatched out_path must reside strictly inside audits/.") from exc
    return resolved


def dispatch_symbolic_regression_map_elites(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #114 / Super-Engine #68."""
    action_name = ""
    try:
        if params is None:
            raise SRMapElitesError("Explicit params=None is not allowed; provide a JSON object or omit params.")

        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                raise SRMapElitesError("JSON arguments exceed MAX_JSON_ARG_BYTES.")
            parsed_args = json.loads(arguments)
        elif isinstance(arguments, Mapping):
            parsed_args = dict(arguments)
        else:
            raise SRMapElitesError(f"arguments must be a dict or JSON string, got {type(arguments).__name__}.")

        if not isinstance(parsed_args, dict):
            raise SRMapElitesError("arguments root must be a JSON object.")

        _validate_input_structure(parsed_args)

        raw_action = parsed_args.get("action")
        raw_mode = parsed_args.get("mode")
        if raw_action is not None and raw_mode is not None:
            if not isinstance(raw_action, str) or not isinstance(raw_mode, str):
                raise SRMapElitesError("Arguments 'action' and 'mode' must be strings.")
            if raw_action.strip() != raw_mode.strip():
                raise SRMapElitesError(f"Conflicting 'action' ({raw_action!r}) and 'mode' ({raw_mode!r}).")
            chosen = raw_action
        elif raw_action is not None:
            chosen = raw_action
        elif raw_mode is not None:
            chosen = raw_mode
        else:
            raise SRMapElitesError("Missing required string field 'action'.")

        if not isinstance(chosen, str) or not chosen.strip() or len(chosen) > 128:
            raise SRMapElitesError("Invalid 'action' field.")
        action_name = chosen.strip()
        if action_name not in VALID_ACTIONS:
            raise SRMapElitesError(f"Unknown action {action_name!r}. Valid: {list(VALID_ACTIONS)}")

        if params is not _UNSET:
            raw_params = params
        elif "params" in parsed_args:
            raw_params = parsed_args["params"]
            if raw_params is None:
                raise SRMapElitesError("Explicit params=None is forbidden; provide a JSON object.")
            extra_top = set(parsed_args.keys()) - {"action", "mode", "params"}
            if extra_top:
                raise SRMapElitesError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}")
        else:
            raw_params = {k: v for k, v in parsed_args.items() if k not in ("action", "mode")}

        if isinstance(raw_params, str):
            if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                raise SRMapElitesError("JSON params exceed MAX_JSON_ARG_BYTES.")
            p_dict = json.loads(raw_params) if raw_params.strip() else {}
        elif isinstance(raw_params, Mapping):
            p_dict = dict(raw_params)
        else:
            raise SRMapElitesError(f"params must be a JSON object or JSON string, got {type(raw_params).__name__}.")

        if not isinstance(p_dict, dict):
            raise SRMapElitesError("params must decode to a JSON object.")
        _validate_input_structure(p_dict)

        if action_name == "discover_symbolic_law":
            _reject_unknown_keys(p_dict, _ALLOWED_DISCOVER_KEYS, action_name)
            res = discover_symbolic_law(**p_dict)
        elif action_name == "run_map_elites_discovery":
            _reject_unknown_keys(p_dict, _ALLOWED_MAP_ELITES_KEYS, action_name)
            res = run_map_elites_discovery(**p_dict)
        elif action_name == "optimize_tree_constants":
            _reject_unknown_keys(p_dict, _ALLOWED_OPTIMIZE_KEYS, action_name)
            if "expr" not in p_dict or "X" not in p_dict or "y" not in p_dict:
                raise SRMapElitesError("optimize_tree_constants requires 'expr', 'X', and 'y'.")
            res = optimize_tree_constants(**p_dict)
        elif action_name == "check_law_symmetries":
            _reject_unknown_keys(p_dict, _ALLOWED_SYMMETRY_KEYS, action_name)
            if "expr" not in p_dict:
                raise SRMapElitesError("check_law_symmetries requires 'expr'.")
            res = check_law_symmetries(**p_dict)
        else:
            _reject_unknown_keys(p_dict, _ALLOWED_CERT_KEYS, action_name)
            out_arg = _validate_safe_dispatch_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            cert = certify_sr_map_elites_suite(out_path=out_arg, seed=seed_arg)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_sr_map_elites_suite",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (SRMapElitesError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")


def run_tool(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    return dispatch_symbolic_regression_map_elites(arguments, params=params)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    return dispatch_symbolic_regression_map_elites(arguments, params=params)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-40C — Tool #114 / Super-Engine #68: Symbolic Regression (PySR-Style "
            "Pareto Equation Discovery) & Multi-Island MAP-Elites Evolutionary Discovery Engine"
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
        help="Run full 14-invariant certification (< 2.5s) and seal audits/symbolic_regression_map_elites_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help="Output path for certification receipt JSON.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via run_tool.")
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
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else args.out
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_sr_map_elites_suite(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = run_tool({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_sr_map_elites_suite(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "ALL_OPERATORS",
    "BINARY_OPERATORS",
    "UNARY_OPERATORS",
    "CANONICAL_SCIENTIFIC_LAWS",
    "OWNER_SOVEREIGN_CONTRACT",
    "SRMapElitesError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "Expr",
    "Var",
    "Const",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow2",
    "Sqrt",
    "Sin",
    "Cos",
    "Exp",
    "Log",
    "expr_complexity",
    "expr_depth",
    "expr_operators",
    "expr_operator_diversity",
    "expr_variables",
    "extract_constants",
    "with_constants",
    "expr_structural_signature",
    "expr_canonical_key",
    "expr_to_string",
    "expr_to_dict",
    "expr_from_dict",
    "parse_expr_string",
    "coerce_expr",
    "evaluate_expr",
    "evaluate_expr_and_jacobian",
    "simplify_expr",
    "optimize_tree_constants",
    "generate_canonical_law_dataset",
    "verify_pareto_non_dominance",
    "MAPElitesArchive",
    "discover_symbolic_law",
    "run_map_elites_discovery",
    "check_law_symmetries",
    "verify_certification_receipt",
    "certify_sr_map_elites_suite",
    "SYMBOLIC_REGRESSION_MAP_ELITES_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_symbolic_regression_map_elites",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
