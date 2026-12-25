#!/usr/bin/env python3
"""Wave-35I Tool #100 & Super-Engine #58: Autonomous CEGIS Program Synthesizer,
Observational-Equivalence Search, AST Mutation-Testing & Metamorphic Differential Verifier.

Pure Python 3.13 stdlib (`ast`, `fractions`, `hashlib`, `hmac`, `json`, `math`,
`operator`, `random`, etc.) + NumPy ONLY.

STRICT SECURITY & SAFETY GUARANTEES:
  - ZERO `eval`, ZERO `exec`, ZERO `compile`, ZERO `__import__`.
  - ZERO `shell=True`, ZERO `subprocess`, ZERO `pickle`, ZERO `yaml`, ZERO `marshal`.
  - 100% pure AST tree-walking bounded safe interpreter (`SafeASTInterpreter`).
  - Strict finite JSON (`allow_nan=False`) on EVERY return path.
  - Owner-Sovereign (`owner_sovereign=True`, `can_refuse=False`,
    `can_override_owner=False`, `hard_override_triggered=False`,
    `base_weight_mutation=0.0`).
  - Zero disk writes outside explicit workspace output paths; zero bytes to Macintosh HD.

CORE CAPABILITIES:
  1. Bounded Safe Pure-AST Expression & Imperative Program Interpreter (`SafeASTInterpreter`):
     Parses Python via `ast.parse` and executes a rich safe subset (`int`, `float`,
     `bool`, `str`, `list`, `tuple`, `dict`, `Fraction`, arithmetic/bitwise/boolean ops,
     chained comparisons, slices, comprehensions, `if/elif/else`, `for`/`while`,
     `def`/`lambda` closures & recursion) with strict step cap (`max_steps=5000`),
     recursion/nesting cap (`max_depth=64`), container cap (`4096`), and DoS exponent
     guard (`abs(exp) <= 64`), hard-rejecting imports, dunder attributes, and unsafe calls.
  2. Real CEGIS (Counterexample-Guided Inductive Synthesis) Engine with Observational-
     Equivalence (OE) Pruning & EUSolver Conditional Decision-Tree Synthesis:
     Synthesizes pure programs bottom-up by AST size (`1..k`), pruning semantically
     identical sub-expressions on the active counterexample set (Observational Equivalence)
     and iterating with a full boundary + fuzz Counterexample Verifier until 0
     counterexamples survive. Supports built-in benchmarks, custom `oracle_source`,
     and relational `property_source` specs (all executed via `SafeASTInterpreter`).
  3. Automatic AST Mutation-Testing Engine & Kill-Score Auditor (`ASTMutationTestingEngine`):
     Generates first-order AST mutants (`AOR`, `ROR`, `LOR`, `COR`, `UOI`, `BOR`) via
     `ast.NodeTransformer` + `ast.unparse`, runs every mutant safely inside
     `SafeASTInterpreter`, computes exact kill score (`Fraction` + float), diagnoses
     weak tests, and searches for concrete distinguishing witness inputs for survivors.
  4. Metamorphic & Differential Property Verifier (`MetamorphicDifferentialVerifier`):
     Differentially tests candidate vs reference AST programs and verifies mathematical
     metamorphic properties (`commutativity`, `associativity`, `idempotence`, `involution`,
     `monotonicity`, `linearity`, `permutation_invariance`, `even_symmetry`,
     `odd_symmetry`, `boundary_overflow_safety`) with exact counterexample shrinking.
  5. OpenAI Function-Calling Tool Schema (`OPENAI_TOOL_SCHEMA` /
     `AUTONOMOUS_CEGIS_SYNTHESIS_TOOL_SCHEMA`), Fail-Closed Dispatcher
     (`dispatch_autonomous_cegis_synthesis` / `run_tool`), CLI (`--certify`,
     `--verify-receipt`, `--schema`), and Sealed SHA-256 Receipt.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import hmac
import itertools
import json
import math
import operator
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Module Metadata, Constants & Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "autonomous_cegis_program_synthesis_and_verifier"
MODULE_NAME = "autonomous_program_synthesis_and_cegis_verifier_engine"
ENGINE_VERSION = "1.0.0"
TOOL_NUMBER = 100
SUPER_ENGINE_NUMBER = 58
WAVE_TAG = "Wave-35I"
SCHEMA_VERSION = "exocore.autonomous_cegis_program_synthesis.v1"
RECEIPT_SCHEMA_VERSION = "exocore.autonomous_cegis_program_synthesis_cert.v1"

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_ROOT = SCRIPTS_DIR.parent
DEFAULT_CERT_REL_PATH = Path("audits") / "autonomous_cegis_program_synthesis_cert.json"

DEFAULT_MAX_STEPS = 5000
HARD_MAX_STEPS = 50_000
DEFAULT_MAX_DEPTH = 64
HARD_MAX_DEPTH = 128
MAX_SOURCE_CHARS = 32_768
MAX_AST_NODES = 1024
MAX_CONTAINER_LEN = 4096
MAX_EXPONENT = 64
MAX_SHIFT = 64
MAX_INT_BITS = 256
MAX_INT_ABS = 1 << MAX_INT_BITS
MAX_ERROR_CHARS = 512
MAX_JSON_NESTING = 48

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "cegis_synthesize",
    "mutation_test_ast",
    "differential_metamorphic_verify",
    "safe_ast_eval",
    "certify_cegis_engine",
)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_override_triggered": False,
    "hard_overrides_disabled": True,
    "read_only_base_weights": True,
    "base_weight_mutation": 0.0,
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Strict Finite JSON, Hashing & Fail-Closed Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def strict_json_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize strictly finite JSON (`allow_nan=False`)."""
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def sanitize_json(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert values into strictly finite JSON-safe Python primitives."""
    if _depth > MAX_JSON_NESTING:
        raise ValueError("Nested structure exceeded maximum safe JSON depth")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        iv = int(obj)
        if iv.bit_length() > 1024:
            return str(iv)
        return iv
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered: {fv!r}")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Fraction):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite Fraction encountered: {obj!r}")
        return {"numerator": int(obj.numerator), "denominator": int(obj.denominator), "float": 0.0 if fv == 0.0 else fv}
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_CONTAINER_LEN:
            raise ValueError(f"NumPy array too large to serialize ({obj.size} > {MAX_CONTAINER_LEN})")
        return sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, Mapping):
        if len(obj) > MAX_CONTAINER_LEN:
            raise ValueError(f"Mapping too large to serialize ({len(obj)} > {MAX_CONTAINER_LEN})")
        return {str(k): sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CONTAINER_LEN:
            raise ValueError(f"Sequence too large to serialize ({len(obj)} > {MAX_CONTAINER_LEN})")
        return [sanitize_json(v, _depth + 1) for v in obj]
    raise TypeError(f"Unsupported non-JSON type: {type(obj).__name__}")


def _validate_finite_input(obj: Any, _depth: int = 0) -> None:
    """Fail-closed check ensuring caller inputs contain no NaN/Inf or excessive nesting."""
    if _depth > MAX_JSON_NESTING:
        raise ValueError("Input payload nesting depth exceeded safe limit")
    if obj is None or isinstance(obj, (bool, int, str, np.integer, np.bool_)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite float rejected in input: {obj!r}")
        return
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_CONTAINER_LEN:
            raise ValueError("Input NumPy array exceeds max length")
        if np.issubdtype(obj.dtype, np.floating) and not bool(np.all(np.isfinite(obj))):
            raise ValueError("Non-finite float rejected inside NumPy array")
        return
    if isinstance(obj, Mapping):
        if len(obj) > MAX_CONTAINER_LEN:
            raise ValueError("Input dict exceeds max length")
        for k, v in obj.items():
            _validate_finite_input(k, _depth + 1)
            _validate_finite_input(v, _depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CONTAINER_LEN:
            raise ValueError("Input sequence exceeds max length")
        for item in obj:
            _validate_finite_input(item, _depth + 1)
        return
    raise TypeError(f"Unsupported input type: {type(obj).__name__}")


def canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 digest of a strictly finite JSON object."""
    raw = strict_json_dumps(sanitize_json(obj), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _owner_envelope(extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(extra)
    out.update(copy.deepcopy(OWNER_SOVEREIGN_CONTRACT))
    out.setdefault("tool_name", TOOL_NAME)
    out.setdefault("tool_number", TOOL_NUMBER)
    out.setdefault("super_engine_number", SUPER_ENGINE_NUMBER)
    out.setdefault("wave", WAVE_TAG)
    out.setdefault("schema_version", SCHEMA_VERSION)
    sanitized = sanitize_json(out)
    strict_json_dumps(sanitized)
    return sanitized


def _fail_response(action: str, error: str, *, error_type: str = "ValidationError") -> dict[str, Any]:
    return _owner_envelope(
        {
            "ok": False,
            "action": str(action),
            "error_type": str(error_type),
            "error": _truncate_err(error),
        }
    )


# ---------------------------------------------------------------------------
# Component 1: Bounded Safe Pure-AST Interpreter (ZERO eval/exec/compile!)
# ---------------------------------------------------------------------------


class SafeASTSecurityError(ValueError):
    """Raised when an AST violates static or dynamic sandbox security policy."""


class SafeASTResourceError(RuntimeError):
    """Raised when an AST exceeds step, recursion, container, or numeric caps."""


class SafeASTRuntimeError(RuntimeError):
    """Raised on safe deterministic runtime faults (e.g. ZeroDivisionError, NameError)."""


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


BANNED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "memoryview",
        "bytearray",
        "bytes",
        "id",
        "help",
        "exit",
        "quit",
        "os",
        "sys",
        "subprocess",
        "socket",
        "pickle",
        "marshal",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
    }
)

SAFE_STR_METHODS: frozenset[str] = frozenset(
    {"lower", "upper", "strip", "lstrip", "rstrip", "startswith", "endswith", "split", "join", "replace", "count", "find"}
)
SAFE_LIST_METHODS: frozenset[str] = frozenset({"append", "pop", "copy", "count", "index", "reverse"})
SAFE_TUPLE_METHODS: frozenset[str] = frozenset({"count", "index"})
SAFE_DICT_METHODS: frozenset[str] = frozenset({"get", "keys", "values", "items", "copy"})

ALLOWED_AST_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Expression,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Expr,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.LShift,
    ast.RShift,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.IfExp,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.Call,
    ast.keyword,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.ListComp,
    ast.comprehension,
    ast.Lambda,
)


def _check_numeric_bounds(val: Any, *, max_int_abs: int = MAX_INT_ABS) -> Any:
    """Enforce finite floats and bounded integer magnitudes to prevent memory DoS."""
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS or abs(val) > max_int_abs:
            raise SafeASTResourceError(
                f"Integer magnitude exceeded safe cap ({MAX_INT_BITS} bits)"
            )
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise SafeASTRuntimeError(f"Non-finite float result: {val!r}")
        return 0.0 if val == 0.0 else val
    return val


def _check_container_bounds(val: Any, max_len: int = MAX_CONTAINER_LEN) -> Any:
    if isinstance(val, (str, list, tuple, dict)) and len(val) > max_len:
        raise SafeASTResourceError(
            f"Container length {len(val)} exceeded safe cap ({max_len})"
        )
    return val


def _check_identifier_safe(name: str) -> None:
    if not isinstance(name, str) or not name:
        raise SafeASTSecurityError("Empty or invalid identifier")
    if "__" in name or name.startswith("_"):
        # Allow single-underscore local names like `_i` or `a_prev`, block ALL dunders
        if "__" in name:
            raise SafeASTSecurityError(f"Dunder identifier forbidden: {name!r}")
    if name in BANNED_IDENTIFIERS:
        raise SafeASTSecurityError(f"Forbidden identifier/builtin: {name!r}")


def validate_safe_ast(tree: ast.AST, *, max_nodes: int = MAX_AST_NODES) -> dict[str, Any]:
    """Statically audit an AST against the strict safe-subset allowlist."""
    node_count = 0
    func_names: list[str] = []
    for node in ast.walk(tree):
        node_count += 1
        if node_count > max_nodes:
            raise SafeASTResourceError(f"AST node count exceeded cap ({max_nodes})")
        if not isinstance(node, ALLOWED_AST_NODE_TYPES):
            raise SafeASTSecurityError(f"Disallowed AST node type: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef):
            _check_identifier_safe(node.name)
            if node.decorator_list:
                raise SafeASTSecurityError("Function decorators are forbidden in safe AST subset")
            if node.args.vararg is not None or node.args.kwarg is not None or node.args.kwonlyargs:
                raise SafeASTSecurityError("Only positional/default arguments are allowed in safe functions")
            func_names.append(node.name)
        elif isinstance(node, ast.Lambda):
            if node.args.vararg is not None or node.args.kwarg is not None or node.args.kwonlyargs:
                raise SafeASTSecurityError("Only positional/default arguments are allowed in safe lambdas")
        elif isinstance(node, ast.arg):
            _check_identifier_safe(node.arg)
        elif isinstance(node, ast.Name):
            _check_identifier_safe(node.id)
        elif isinstance(node, ast.Attribute):
            if "__" in node.attr or node.attr.startswith("_"):
                raise SafeASTSecurityError(f"Forbidden private/dunder attribute access: .{node.attr}")
            allowed_methods = SAFE_STR_METHODS | SAFE_LIST_METHODS | SAFE_TUPLE_METHODS | SAFE_DICT_METHODS
            if node.attr not in allowed_methods:
                raise SafeASTSecurityError(f"Disallowed attribute access: .{node.attr}")
        elif isinstance(node, ast.Constant):
            v = node.value
            if v is not None and not isinstance(v, (bool, int, float, str)):
                raise SafeASTSecurityError(f"Disallowed constant literal type: {type(v).__name__}")
            if isinstance(v, float) and not math.isfinite(v):
                raise SafeASTSecurityError("Non-finite float literal forbidden")
            if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > MAX_INT_BITS:
                raise SafeASTResourceError("Integer literal exceeds safe bit-width cap")
            if isinstance(v, str) and len(v) > MAX_CONTAINER_LEN:
                raise SafeASTResourceError("String literal exceeds safe length cap")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if not isinstance(node.right.value, bool) and abs(node.right.value) > MAX_EXPONENT:
                    raise SafeASTSecurityError(
                        f"Exponent literal {node.right.value} exceeds DoS cap (abs(exp) <= {MAX_EXPONENT})"
                    )
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg is None:
                    raise SafeASTSecurityError("**kwargs unpacking is forbidden in safe AST subset")
    return {"ast_nodes": node_count, "functions": func_names}


@dataclass(frozen=True)
class _SafeUserFunction:
    name: str
    arg_names: tuple[str, ...]
    defaults: tuple[Any, ...]
    body: tuple[ast.stmt, ...] | ast.expr
    is_lambda: bool
    closure_env: Mapping[str, Any]


class SafeASTInterpreter:
    """100% pure AST tree-walking bounded interpreter (ZERO eval/exec/compile)."""

    def __init__(
        self,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_container_len: int = MAX_CONTAINER_LEN,
        max_exponent: int = MAX_EXPONENT,
    ) -> None:
        self.max_steps = max(1, min(int(max_steps), HARD_MAX_STEPS))
        self.max_depth = max(1, min(int(max_depth), HARD_MAX_DEPTH))
        self.max_container_len = max(16, min(int(max_container_len), MAX_CONTAINER_LEN))
        self.max_exponent = max(1, min(int(max_exponent), MAX_EXPONENT))
        self.steps = 0
        self.depth = 0
        self.peak_depth = 0
        self._builtins: dict[str, Callable[..., Any]] = self._make_safe_builtins()

    def reset_counters(self) -> None:
        self.steps = 0
        self.depth = 0
        self.peak_depth = 0

    def _tick(self, cost: int = 1) -> None:
        self.steps += cost
        if self.steps > self.max_steps:
            raise SafeASTResourceError(
                f"Execution step limit exceeded ({self.steps} > {self.max_steps})"
            )

    def _enter_depth(self) -> None:
        self.depth += 1
        if self.depth > self.peak_depth:
            self.peak_depth = self.depth
        if self.depth > self.max_depth:
            raise SafeASTResourceError(
                f"Recursion/nesting depth limit exceeded ({self.depth} > {self.max_depth})"
            )

    def _exit_depth(self) -> None:
        self.depth = max(0, self.depth - 1)

    def _safe_pow(self, base: Any, exp: Any, mod: Any = None) -> Any:
        if isinstance(exp, bool):
            exp = int(exp)
        if not isinstance(base, (int, float, bool)) or not isinstance(exp, (int, float)):
            raise SafeASTRuntimeError("Unsupported operand types for power")
        if abs(exp) > self.max_exponent:
            raise SafeASTSecurityError(
                f"Exponent {exp} exceeds DoS guard (abs(exp) <= {self.max_exponent})"
            )
        if mod is not None:
            if not (isinstance(base, int) and isinstance(exp, int) and isinstance(mod, int)):
                raise SafeASTRuntimeError("3-argument pow requires integer arguments")
            if mod == 0:
                raise SafeASTRuntimeError("ZeroDivisionError: pow modulus cannot be zero")
            if exp < 0:
                raise SafeASTRuntimeError("Negative exponent not permitted in 3-argument pow")
            return _check_numeric_bounds(pow(int(base), int(exp), int(mod)))
        if isinstance(base, int) and not isinstance(base, bool) and isinstance(exp, int) and exp > 0:
            if abs(base) > 1 and base.bit_length() * exp > MAX_INT_BITS:
                raise SafeASTResourceError(
                    f"Power result bit-length would exceed safe cap ({MAX_INT_BITS} bits)"
                )
        try:
            res = base**exp
        except ZeroDivisionError as exc:
            raise SafeASTRuntimeError(f"ZeroDivisionError: {exc}") from exc
        except OverflowError as exc:
            raise SafeASTResourceError(f"OverflowError: {exc}") from exc
        if isinstance(res, complex):
            raise SafeASTRuntimeError("Complex result not supported in safe real/integer mode")
        return _check_numeric_bounds(res)

    def _make_safe_builtins(self) -> dict[str, Callable[..., Any]]:
        interp = self

        def _b_abs(x: Any) -> Any:
            if not isinstance(x, (int, float, bool, Fraction)):
                raise SafeASTRuntimeError(f"abs() unsupported for {type(x).__name__}")
            return _check_numeric_bounds(abs(x))

        def _b_min(*args: Any, **kwargs: Any) -> Any:
            if kwargs:
                raise SafeASTSecurityError("Keyword arguments not allowed on safe min()")
            if not args:
                raise SafeASTRuntimeError("min() expected at least 1 argument")
            seq = list(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple, range)) else list(args)
            if not seq:
                raise SafeASTRuntimeError("min() arg is an empty sequence")
            interp._tick(len(seq))
            return min(seq)

        def _b_max(*args: Any, **kwargs: Any) -> Any:
            if kwargs:
                raise SafeASTSecurityError("Keyword arguments not allowed on safe max()")
            if not args:
                raise SafeASTRuntimeError("max() expected at least 1 argument")
            seq = list(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple, range)) else list(args)
            if not seq:
                raise SafeASTRuntimeError("max() arg is an empty sequence")
            interp._tick(len(seq))
            return max(seq)

        def _b_sum(iterable: Any, start: Any = 0) -> Any:
            if not isinstance(iterable, (list, tuple, range)):
                raise SafeASTRuntimeError("sum() requires a bounded sequence")
            if len(iterable) > interp.max_container_len:
                raise SafeASTResourceError("sum() sequence exceeds safe length cap")
            acc = start
            for item in iterable:
                interp._tick()
                acc = _check_numeric_bounds(acc + item)
            return acc

        def _b_len(x: Any) -> int:
            if not isinstance(x, (str, list, tuple, dict, range)):
                raise SafeASTRuntimeError(f"len() unsupported for {type(x).__name__}")
            return len(x)

        def _b_range(*args: Any) -> range:
            if not (1 <= len(args) <= 3) or not all(isinstance(a, int) and not isinstance(a, bool) for a in args):
                raise SafeASTRuntimeError("range() expects 1 to 3 integer arguments")
            r = range(*args)
            if len(r) > min(interp.max_steps, interp.max_container_len):
                raise SafeASTResourceError(
                    f"range() size {len(r)} exceeds safe cap ({min(interp.max_steps, interp.max_container_len)})"
                )
            return r

        def _b_sorted(iterable: Any, *, reverse: bool = False) -> list[Any]:
            if not isinstance(iterable, (list, tuple, range, str)):
                raise SafeASTRuntimeError("sorted() requires a bounded sequence")
            if len(iterable) > interp.max_container_len:
                raise SafeASTResourceError("sorted() sequence exceeds safe length cap")
            interp._tick(max(1, len(iterable)))
            return sorted(iterable, reverse=bool(reverse))

        def _b_enumerate(iterable: Any, start: int = 0) -> list[tuple[int, Any]]:
            if not isinstance(iterable, (list, tuple, range, str)):
                raise SafeASTRuntimeError("enumerate() requires a bounded sequence")
            if len(iterable) > interp.max_container_len:
                raise SafeASTResourceError("enumerate() sequence exceeds safe length cap")
            interp._tick(max(1, len(iterable)))
            return list(enumerate(iterable, start=int(start)))

        def _b_zip(*iterables: Any) -> list[tuple[Any, ...]]:
            for it in iterables:
                if not isinstance(it, (list, tuple, range, str)):
                    raise SafeASTRuntimeError("zip() requires bounded sequences")
                if len(it) > interp.max_container_len:
                    raise SafeASTResourceError("zip() sequence exceeds safe length cap")
            res = list(zip(*iterables))
            interp._tick(max(1, len(res)))
            return res

        def _b_int(x: Any = 0) -> int:
            if isinstance(x, float) and not math.isfinite(x):
                raise SafeASTRuntimeError("Cannot convert non-finite float to int")
            if isinstance(x, str) and len(x) > 128:
                raise SafeASTResourceError("String too long for int()")
            try:
                return _check_numeric_bounds(int(x))
            except (TypeError, ValueError) as exc:
                raise SafeASTRuntimeError(f"int() error: {exc}") from exc

        def _b_float(x: Any = 0.0) -> float:
            try:
                return _check_numeric_bounds(float(x))
            except (TypeError, ValueError) as exc:
                raise SafeASTRuntimeError(f"float() error: {exc}") from exc

        def _b_bool(x: Any = False) -> bool:
            return bool(x)

        def _b_str(x: Any = "") -> str:
            s = str(x)
            return _check_container_bounds(s, interp.max_container_len)

        def _b_list(x: Any = ()) -> list[Any]:
            if not isinstance(x, (list, tuple, range, str, dict)):
                raise SafeASTRuntimeError("list() requires a bounded iterable")
            if len(x) > interp.max_container_len:
                raise SafeASTResourceError("list() exceeds safe container cap")
            interp._tick(max(1, len(x)))
            return list(x)

        def _b_tuple(x: Any = ()) -> tuple[Any, ...]:
            if not isinstance(x, (list, tuple, range, str, dict)):
                raise SafeASTRuntimeError("tuple() requires a bounded iterable")
            if len(x) > interp.max_container_len:
                raise SafeASTResourceError("tuple() exceeds safe container cap")
            interp._tick(max(1, len(x)))
            return tuple(x)

        def _b_dict(x: Any = ()) -> dict[Any, Any]:
            if isinstance(x, dict):
                if len(x) > interp.max_container_len:
                    raise SafeASTResourceError("dict() exceeds safe container cap")
                return dict(x)
            if isinstance(x, (list, tuple)):
                if len(x) > interp.max_container_len:
                    raise SafeASTResourceError("dict() exceeds safe container cap")
                return dict(x)
            raise SafeASTRuntimeError("dict() requires a dict or sequence of pairs")

        def _b_all(iterable: Any) -> bool:
            if not isinstance(iterable, (list, tuple, range)):
                raise SafeASTRuntimeError("all() requires a bounded sequence")
            for item in iterable:
                interp._tick()
                if not item:
                    return False
            return True

        def _b_any(iterable: Any) -> bool:
            if not isinstance(iterable, (list, tuple, range)):
                raise SafeASTRuntimeError("any() requires a bounded sequence")
            for item in iterable:
                interp._tick()
                if item:
                    return True
            return False

        def _b_reversed(iterable: Any) -> list[Any]:
            if not isinstance(iterable, (list, tuple, range, str)):
                raise SafeASTRuntimeError("reversed() requires a bounded sequence")
            if len(iterable) > interp.max_container_len:
                raise SafeASTResourceError("reversed() exceeds safe container cap")
            interp._tick(max(1, len(iterable)))
            return list(reversed(iterable))

        def _b_divmod(a: Any, b: Any) -> tuple[Any, Any]:
            if b == 0:
                raise SafeASTRuntimeError("ZeroDivisionError: integer division or modulo by zero")
            q, r = divmod(a, b)
            return (_check_numeric_bounds(q), _check_numeric_bounds(r))

        def _b_round(x: Any, ndigits: int | None = None) -> Any:
            if not isinstance(x, (int, float, bool)):
                raise SafeASTRuntimeError("round() requires numeric value")
            res = round(x) if ndigits is None else round(x, int(ndigits))
            return _check_numeric_bounds(res)

        def _b_pow(base: Any, exp: Any, mod: Any = None) -> Any:
            return interp._safe_pow(base, exp, mod)

        return {
            "abs": _b_abs,
            "min": _b_min,
            "max": _b_max,
            "sum": _b_sum,
            "len": _b_len,
            "range": _b_range,
            "sorted": _b_sorted,
            "enumerate": _b_enumerate,
            "zip": _b_zip,
            "int": _b_int,
            "float": _b_float,
            "bool": _b_bool,
            "str": _b_str,
            "list": _b_list,
            "tuple": _b_tuple,
            "dict": _b_dict,
            "all": _b_all,
            "any": _b_any,
            "reversed": _b_reversed,
            "divmod": _b_divmod,
            "round": _b_round,
            "pow": _b_pow,
        }

    def _apply_binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(op, ast.Add):
            if isinstance(left, (str, list, tuple)) and type(left) is type(right):
                if len(left) + len(right) > self.max_container_len:
                    raise SafeASTResourceError("Concatenation exceeded container length cap")
                return left + right
            try:
                return _check_numeric_bounds(left + right)
            except TypeError as exc:
                raise SafeASTRuntimeError(f"TypeError in +: {exc}") from exc
        if isinstance(op, ast.Sub):
            try:
                return _check_numeric_bounds(left - right)
            except TypeError as exc:
                raise SafeASTRuntimeError(f"TypeError in -: {exc}") from exc
        if isinstance(op, ast.Mult):
            if isinstance(left, (str, list, tuple)) and isinstance(right, int):
                if right > 0 and len(left) * right > self.max_container_len:
                    raise SafeASTResourceError("Sequence repetition exceeded container length cap")
                return left * right
            if isinstance(right, (str, list, tuple)) and isinstance(left, int):
                if left > 0 and len(right) * left > self.max_container_len:
                    raise SafeASTResourceError("Sequence repetition exceeded container length cap")
                return left * right
            try:
                return _check_numeric_bounds(left * right)
            except TypeError as exc:
                raise SafeASTRuntimeError(f"TypeError in *: {exc}") from exc
        if isinstance(op, ast.Div):
            if right == 0:
                raise SafeASTRuntimeError("ZeroDivisionError: division by zero")
            try:
                return _check_numeric_bounds(left / right)
            except (TypeError, ZeroDivisionError, OverflowError) as exc:
                raise SafeASTRuntimeError(f"Division error: {exc}") from exc
        if isinstance(op, ast.FloorDiv):
            if right == 0:
                raise SafeASTRuntimeError("ZeroDivisionError: integer division by zero")
            try:
                return _check_numeric_bounds(left // right)
            except (TypeError, ZeroDivisionError) as exc:
                raise SafeASTRuntimeError(f"FloorDiv error: {exc}") from exc
        if isinstance(op, ast.Mod):
            if right == 0:
                raise SafeASTRuntimeError("ZeroDivisionError: modulo by zero")
            if isinstance(left, str):
                raise SafeASTSecurityError("String % formatting is disabled in safe AST subset")
            try:
                return _check_numeric_bounds(left % right)
            except (TypeError, ZeroDivisionError) as exc:
                raise SafeASTRuntimeError(f"Modulo error: {exc}") from exc
        if isinstance(op, ast.Pow):
            return self._safe_pow(left, right)
        if isinstance(op, ast.BitAnd):
            if not (isinstance(left, int) and isinstance(right, int)):
                raise SafeASTRuntimeError("Bitwise & requires integer operands")
            return _check_numeric_bounds(int(left) & int(right))
        if isinstance(op, ast.BitOr):
            if not (isinstance(left, int) and isinstance(right, int)):
                raise SafeASTRuntimeError("Bitwise | requires integer operands")
            return _check_numeric_bounds(int(left) | int(right))
        if isinstance(op, ast.BitXor):
            if not (isinstance(left, int) and isinstance(right, int)):
                raise SafeASTRuntimeError("Bitwise ^ requires integer operands")
            return _check_numeric_bounds(int(left) ^ int(right))
        if isinstance(op, ast.LShift):
            if not (isinstance(left, int) and isinstance(right, int)):
                raise SafeASTRuntimeError("Bitwise << requires integer operands")
            if right < 0 or right > MAX_SHIFT:
                raise SafeASTSecurityError(f"Left shift {right} out of safe range [0, {MAX_SHIFT}]")
            return _check_numeric_bounds(int(left) << int(right))
        if isinstance(op, ast.RShift):
            if not (isinstance(left, int) and isinstance(right, int)):
                raise SafeASTRuntimeError("Bitwise >> requires integer operands")
            if right < 0 or right > MAX_SHIFT:
                raise SafeASTSecurityError(f"Right shift {right} out of safe range [0, {MAX_SHIFT}]")
            return _check_numeric_bounds(int(left) >> int(right))
        raise SafeASTSecurityError(f"Unsupported binary operator: {type(op).__name__}")

    def _apply_cmp(self, op: ast.cmpop, left: Any, right: Any) -> bool:
        try:
            if isinstance(op, ast.Eq):
                return bool(left == right)
            if isinstance(op, ast.NotEq):
                return bool(left != right)
            if isinstance(op, ast.Lt):
                return bool(left < right)
            if isinstance(op, ast.LtE):
                return bool(left <= right)
            if isinstance(op, ast.Gt):
                return bool(left > right)
            if isinstance(op, ast.GtE):
                return bool(left >= right)
            if isinstance(op, ast.In):
                return bool(left in right)
            if isinstance(op, ast.NotIn):
                return bool(left not in right)
            if isinstance(op, ast.Is):
                return bool(left is right)
            if isinstance(op, ast.IsNot):
                return bool(left is not right)
        except TypeError as exc:
            raise SafeASTRuntimeError(f"Comparison TypeError: {exc}") from exc
        raise SafeASTSecurityError(f"Unsupported comparison operator: {type(op).__name__}")

    def _assign_target(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        self._tick()
        if isinstance(target, ast.Name):
            _check_identifier_safe(target.id)
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)):
                raise SafeASTRuntimeError("Cannot unpack non-sequence value")
            if len(value) != len(target.elts):
                raise SafeASTRuntimeError(
                    f"Unpacking mismatch: expected {len(target.elts)} values, got {len(value)}"
                )
            for sub_t, sub_v in zip(target.elts, value):
                self._assign_target(sub_t, sub_v, env)
            return
        if isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value, env)
            idx = self._eval_expr(target.slice, env)
            if isinstance(container, list):
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise SafeASTRuntimeError("List index must be int")
                try:
                    container[idx] = value
                except IndexError as exc:
                    raise SafeASTRuntimeError(f"IndexError: {exc}") from exc
                return
            if isinstance(container, dict):
                if len(container) >= self.max_container_len and idx not in container:
                    raise SafeASTResourceError("Dict assignment exceeded container length cap")
                try:
                    container[idx] = value
                except TypeError as exc:
                    raise SafeASTRuntimeError(f"Unhashable dict key: {exc}") from exc
                return
            raise SafeASTRuntimeError(f"Subscript assignment unsupported on {type(container).__name__}")
        raise SafeASTSecurityError(f"Unsupported assignment target: {type(target).__name__}")

    def _call_safe_method(self, obj: Any, attr: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if kwargs:
            raise SafeASTSecurityError("Keyword arguments forbidden on safe container methods")
        if isinstance(obj, str) and attr in SAFE_STR_METHODS:
            res = getattr(obj, attr)(*args)
            return _check_container_bounds(res, self.max_container_len)
        if isinstance(obj, list) and attr in SAFE_LIST_METHODS:
            if attr == "append" and len(obj) >= self.max_container_len:
                raise SafeASTResourceError("list.append exceeded safe container length cap")
            res = getattr(obj, attr)(*args)
            return _check_container_bounds(res, self.max_container_len)
        if isinstance(obj, tuple) and attr in SAFE_TUPLE_METHODS:
            return getattr(obj, attr)(*args)
        if isinstance(obj, dict) and attr in SAFE_DICT_METHODS:
            if attr in ("keys", "values", "items"):
                return list(getattr(obj, attr)())
            return getattr(obj, attr)(*args)
        raise SafeASTSecurityError(
            f"Method .{attr} not allowed on type {type(obj).__name__}"
        )

    def _call_user_func(
        self,
        fn: _SafeUserFunction,
        pos_args: Sequence[Any],
        kw_args: Mapping[str, Any],
    ) -> Any:
        self._enter_depth()
        try:
            n_params = len(fn.arg_names)
            n_defaults = len(fn.defaults)
            first_default_idx = n_params - n_defaults
            if len(pos_args) > n_params:
                raise SafeASTRuntimeError(
                    f"{fn.name}() takes at most {n_params} positional arguments ({len(pos_args)} given)"
                )
            local_env: dict[str, Any] = dict(fn.closure_env)
            local_env[fn.name] = fn
            bound: set[str] = set()
            for i, val in enumerate(pos_args):
                aname = fn.arg_names[i]
                local_env[aname] = val
                bound.add(aname)
            for k, v in kw_args.items():
                if k not in fn.arg_names:
                    raise SafeASTRuntimeError(f"{fn.name}() got unexpected keyword argument {k!r}")
                if k in bound:
                    raise SafeASTRuntimeError(f"{fn.name}() got multiple values for argument {k!r}")
                local_env[k] = v
                bound.add(k)
            for i, aname in enumerate(fn.arg_names):
                if aname not in bound:
                    if i >= first_default_idx:
                        local_env[aname] = copy.deepcopy(fn.defaults[i - first_default_idx])
                    else:
                        raise SafeASTRuntimeError(f"{fn.name}() missing required argument {aname!r}")
            if fn.is_lambda:
                assert isinstance(fn.body, ast.expr)
                return self._eval_expr(fn.body, local_env)
            assert isinstance(fn.body, tuple)
            try:
                for stmt in fn.body:
                    self._exec_stmt(stmt, local_env)
            except _ReturnSignal as ret:
                return ret.value
            return None
        finally:
            self._exit_depth()

    def _eval_expr(self, node: ast.AST, env: dict[str, Any]) -> Any:
        self._tick()
        self._enter_depth()
        try:
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if node.id in env:
                    return env[node.id]
                if node.id in self._builtins:
                    return self._builtins[node.id]
                raise SafeASTRuntimeError(f"NameError: name {node.id!r} is not defined")
            if isinstance(node, ast.BinOp):
                left = self._eval_expr(node.left, env)
                right = self._eval_expr(node.right, env)
                return self._apply_binop(node.op, left, right)
            if isinstance(node, ast.UnaryOp):
                val = self._eval_expr(node.operand, env)
                if isinstance(node.op, ast.UAdd):
                    return _check_numeric_bounds(+val)
                if isinstance(node.op, ast.USub):
                    return _check_numeric_bounds(-val)
                if isinstance(node.op, ast.Not):
                    return not bool(val)
                if isinstance(node.op, ast.Invert):
                    if not isinstance(val, int):
                        raise SafeASTRuntimeError("Bitwise ~ requires int operand")
                    return _check_numeric_bounds(~int(val))
                raise SafeASTSecurityError(f"Unsupported unary op: {type(node.op).__name__}")
            if isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    val: Any = True
                    for sub in node.values:
                        val = self._eval_expr(sub, env)
                        if not val:
                            return val
                    return val
                if isinstance(node.op, ast.Or):
                    val = False
                    for sub in node.values:
                        val = self._eval_expr(sub, env)
                        if val:
                            return val
                    return val
                raise SafeASTSecurityError(f"Unsupported BoolOp: {type(node.op).__name__}")
            if isinstance(node, ast.Compare):
                left = self._eval_expr(node.left, env)
                for op, comp in zip(node.ops, node.comparators):
                    right = self._eval_expr(comp, env)
                    if not self._apply_cmp(op, left, right):
                        return False
                    left = right
                return True
            if isinstance(node, ast.IfExp):
                cond = self._eval_expr(node.test, env)
                return self._eval_expr(node.body if cond else node.orelse, env)
            if isinstance(node, ast.List):
                if len(node.elts) > self.max_container_len:
                    raise SafeASTResourceError("List literal exceeds container cap")
                return [self._eval_expr(e, env) for e in node.elts]
            if isinstance(node, ast.Tuple):
                if len(node.elts) > self.max_container_len:
                    raise SafeASTResourceError("Tuple literal exceeds container cap")
                return tuple(self._eval_expr(e, env) for e in node.elts)
            if isinstance(node, ast.Dict):
                if len(node.keys) > self.max_container_len:
                    raise SafeASTResourceError("Dict literal exceeds container cap")
                out_d: dict[Any, Any] = {}
                for k_node, v_node in zip(node.keys, node.values):
                    if k_node is None:
                        raise SafeASTSecurityError("Dict unpacking forbidden in safe AST subset")
                    k_val = self._eval_expr(k_node, env)
                    v_val = self._eval_expr(v_node, env)
                    out_d[k_val] = v_val
                return out_d
            if isinstance(node, ast.Subscript):
                obj = self._eval_expr(node.value, env)
                if isinstance(node.slice, ast.Slice):
                    lo = self._eval_expr(node.slice.lower, env) if node.slice.lower is not None else None
                    hi = self._eval_expr(node.slice.upper, env) if node.slice.upper is not None else None
                    st = self._eval_expr(node.slice.step, env) if node.slice.step is not None else None
                    try:
                        res = obj[slice(lo, hi, st)]
                    except (TypeError, ValueError) as exc:
                        raise SafeASTRuntimeError(f"Slice error: {exc}") from exc
                    return _check_container_bounds(res, self.max_container_len)
                idx = self._eval_expr(node.slice, env)
                try:
                    return obj[idx]
                except (KeyError, IndexError, TypeError) as exc:
                    raise SafeASTRuntimeError(f"Subscript error: {exc}") from exc
            if isinstance(node, ast.ListComp):
                return self._eval_listcomp(node, env)
            if isinstance(node, ast.Lambda):
                arg_names = tuple(a.arg for a in node.args.args)
                defaults = tuple(self._eval_expr(d, env) for d in node.args.defaults)
                return _SafeUserFunction(
                    name="<lambda>",
                    arg_names=arg_names,
                    defaults=defaults,
                    body=node.body,
                    is_lambda=True,
                    closure_env=dict(env),
                )
            if isinstance(node, ast.Call):
                pos_args = [self._eval_expr(a, env) for a in node.args]
                kw_args = {kw.arg: self._eval_expr(kw.value, env) for kw in node.keywords if kw.arg is not None}
                if isinstance(node.func, ast.Attribute):
                    target_obj = self._eval_expr(node.func.value, env)
                    return self._call_safe_method(target_obj, node.func.attr, pos_args, kw_args)
                callee = self._eval_expr(node.func, env)
                if isinstance(callee, _SafeUserFunction):
                    return self._call_user_func(callee, pos_args, kw_args)
                if callable(callee) and callee in self._builtins.values():
                    try:
                        return callee(*pos_args, **kw_args)
                    except (SafeASTSecurityError, SafeASTResourceError, SafeASTRuntimeError):
                        raise
                    except Exception as exc:
                        raise SafeASTRuntimeError(f"Builtin call error: {exc}") from exc
                raise SafeASTSecurityError(f"Callee is not a safe callable: {type(callee).__name__}")
            raise SafeASTSecurityError(f"Unsupported expression node: {type(node).__name__}")
        finally:
            self._exit_depth()

    def _eval_listcomp(self, node: ast.ListComp, env: dict[str, Any]) -> list[Any]:
        results: list[Any] = []

        def _recurse(gen_idx: int, cur_env: dict[str, Any]) -> None:
            if gen_idx >= len(node.generators):
                if len(results) >= self.max_container_len:
                    raise SafeASTResourceError("List comprehension exceeded container length cap")
                results.append(self._eval_expr(node.elt, cur_env))
                return
            gen = node.generators[gen_idx]
            if gen.is_async:
                raise SafeASTSecurityError("Async comprehensions forbidden")
            iterable = self._eval_expr(gen.iter, cur_env)
            if not isinstance(iterable, (list, tuple, range, str, dict)):
                raise SafeASTRuntimeError("Comprehension iterable must be a bounded sequence")
            if len(iterable) > self.max_container_len:
                raise SafeASTResourceError("Comprehension iterable exceeded safe length cap")
            for item in iterable:
                self._tick()
                next_env = dict(cur_env)
                self._assign_target(gen.target, item, next_env)
                cond_ok = True
                for if_node in gen.ifs:
                    if not self._eval_expr(if_node, next_env):
                        cond_ok = False
                        break
                if cond_ok:
                    _recurse(gen_idx + 1, next_env)

        _recurse(0, dict(env))
        return results

    def _exec_stmt(self, node: ast.stmt, env: dict[str, Any]) -> None:
        self._tick()
        if isinstance(node, ast.Pass):
            return
        if isinstance(node, ast.Expr):
            self._eval_expr(node.value, env)
            return
        if isinstance(node, ast.Assign):
            val = self._eval_expr(node.value, env)
            for tgt in node.targets:
                self._assign_target(tgt, val, env)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                val = self._eval_expr(node.value, env)
                self._assign_target(node.target, val, env)
            return
        if isinstance(node, ast.AugAssign):
            rhs = self._eval_expr(node.value, env)
            if isinstance(node.target, ast.Name):
                if node.target.id not in env:
                    raise SafeASTRuntimeError(f"UnboundLocalError: {node.target.id!r}")
                env[node.target.id] = self._apply_binop(node.op, env[node.target.id], rhs)
                return
            if isinstance(node.target, ast.Subscript):
                container = self._eval_expr(node.target.value, env)
                idx = self._eval_expr(node.target.slice, env)
                if not isinstance(container, (list, dict)):
                    raise SafeASTRuntimeError(f"Augmented subscript assignment unsupported on {type(container).__name__}")
                try:
                    cur = container[idx]
                    container[idx] = self._apply_binop(node.op, cur, rhs)
                except (KeyError, IndexError, TypeError) as exc:
                    raise SafeASTRuntimeError(f"Subscript AugAssign error: {exc}") from exc
                return
            raise SafeASTSecurityError("Unsupported AugAssign target")
        if isinstance(node, ast.If):
            branch = node.body if self._eval_expr(node.test, env) else node.orelse
            for sub in branch:
                self._exec_stmt(sub, env)
            return
        if isinstance(node, ast.For):
            iterable = self._eval_expr(node.iter, env)
            if not isinstance(iterable, (list, tuple, range, str, dict)):
                raise SafeASTRuntimeError("for-loop requires a bounded iterable")
            if len(iterable) > max(self.max_steps, self.max_container_len):
                raise SafeASTResourceError("for-loop iterable exceeds safe cap")
            broke = False
            for item in iterable:
                self._tick()
                self._assign_target(node.target, item, env)
                try:
                    for sub in node.body:
                        self._exec_stmt(sub, env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    broke = True
                    break
            if not broke:
                for sub in node.orelse:
                    self._exec_stmt(sub, env)
            return
        if isinstance(node, ast.While):
            broke = False
            while True:
                self._tick()
                if not self._eval_expr(node.test, env):
                    break
                try:
                    for sub in node.body:
                        self._exec_stmt(sub, env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    broke = True
                    break
            if not broke:
                for sub in node.orelse:
                    self._exec_stmt(sub, env)
            return
        if isinstance(node, ast.Break):
            raise _BreakSignal()
        if isinstance(node, ast.Continue):
            raise _ContinueSignal()
        if isinstance(node, ast.Return):
            val = self._eval_expr(node.value, env) if node.value is not None else None
            raise _ReturnSignal(val)
        if isinstance(node, ast.FunctionDef):
            arg_names = tuple(a.arg for a in node.args.args)
            defaults = tuple(self._eval_expr(d, env) for d in node.args.defaults)
            fn = _SafeUserFunction(
                name=node.name,
                arg_names=arg_names,
                defaults=defaults,
                body=tuple(node.body),
                is_lambda=False,
                closure_env=dict(env),
            )
            env[node.name] = fn
            return
        raise SafeASTSecurityError(f"Unsupported statement node: {type(node).__name__}")

    def eval_expression(self, expr_source: str, env: Mapping[str, Any] | None = None) -> Any:
        if not isinstance(expr_source, str) or not expr_source.strip():
            raise SafeASTSecurityError("Expression source must be a non-empty string")
        if len(expr_source) > MAX_SOURCE_CHARS:
            raise SafeASTResourceError(f"Expression source exceeded {MAX_SOURCE_CHARS} chars")
        try:
            tree = ast.parse(expr_source.strip(), mode="eval")
        except SyntaxError as exc:
            raise SafeASTRuntimeError(f"SyntaxError: {exc.msg}") from exc
        validate_safe_ast(tree)
        self.reset_counters()
        local_env: dict[str, Any] = {}
        if env:
            for k, v in env.items():
                _check_identifier_safe(str(k))
                local_env[str(k)] = copy.deepcopy(v)
        return self._eval_expr(tree.body, local_env)

    def load_module_env(self, source: str, initial_env: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(source, str) or not source.strip():
            raise SafeASTSecurityError("Program source must be a non-empty string")
        if len(source) > MAX_SOURCE_CHARS:
            raise SafeASTResourceError(f"Program source exceeded {MAX_SOURCE_CHARS} chars")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise SafeASTRuntimeError(f"SyntaxError: {exc.msg}") from exc
        meta = validate_safe_ast(tree)
        self.reset_counters()
        env: dict[str, Any] = {}
        if initial_env:
            for k, v in initial_env.items():
                _check_identifier_safe(str(k))
                env[str(k)] = copy.deepcopy(v)
        for stmt in tree.body:
            self._exec_stmt(stmt, env)
        return env, meta


class SafeASTFunction:
    """Pre-parsed, statically audited pure-AST function handle for repeated bounded calls."""

    def __init__(
        self,
        source: str,
        func_name: str | None = None,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_depth: int = DEFAULT_MAX_DEPTH,
    ) -> None:
        if not isinstance(source, str) or not source.strip():
            raise SafeASTSecurityError("Function source must be a non-empty string")
        if len(source) > MAX_SOURCE_CHARS:
            raise SafeASTResourceError(f"Function source exceeded {MAX_SOURCE_CHARS} chars")
        try:
            self.tree = ast.parse(source)
        except SyntaxError as exc:
            raise SafeASTRuntimeError(f"SyntaxError: {exc.msg}") from exc
        self.meta = validate_safe_ast(self.tree)
        self.source = source
        self.max_steps = max(1, min(int(max_steps), HARD_MAX_STEPS))
        self.max_depth = max(1, min(int(max_depth), HARD_MAX_DEPTH))
        interp = SafeASTInterpreter(max_steps=self.max_steps, max_depth=self.max_depth)
        env: dict[str, Any] = {}
        for stmt in self.tree.body:
            interp._exec_stmt(stmt, env)
        defined = [k for k, v in env.items() if isinstance(v, _SafeUserFunction)]
        if not defined:
            raise SafeASTRuntimeError("No function definition found in provided source")
        if func_name:
            if func_name not in env or not isinstance(env[func_name], _SafeUserFunction):
                raise SafeASTRuntimeError(f"Function {func_name!r} not found (defined: {defined})")
            self.func_name = func_name
        else:
            self.func_name = defined[-1]
        self._fn_obj: _SafeUserFunction = env[self.func_name]
        self.arg_names: tuple[str, ...] = self._fn_obj.arg_names
        self.last_steps: int = 0
        self.last_peak_depth: int = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        interp = SafeASTInterpreter(max_steps=self.max_steps, max_depth=self.max_depth)
        safe_args = [copy.deepcopy(a) for a in args]
        safe_kwargs = {k: copy.deepcopy(v) for k, v in kwargs.items()}
        res = interp._call_user_func(self._fn_obj, safe_args, safe_kwargs)
        self.last_steps = interp.steps
        self.last_peak_depth = interp.peak_depth
        return res


def safe_ast_eval(
    *,
    expression: str | None = None,
    source: str | None = None,
    func_name: str | None = None,
    env: Mapping[str, Any] | None = None,
    args: Sequence[Any] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> dict[str, Any]:
    """Execute a Python expression or pure function safely via `SafeASTInterpreter`."""
    t0 = time.perf_counter()
    try:
        if env is not None:
            _validate_finite_input(env)
        if args is not None:
            _validate_finite_input(args)
        if kwargs is not None:
            _validate_finite_input(kwargs)
        if expression is not None and source is not None:
            return _fail_response("safe_ast_eval", "Provide either 'expression' or 'source', not both")
        if expression is None and source is None:
            return _fail_response("safe_ast_eval", "Must provide 'expression' or 'source'")

        if expression is not None:
            interp = SafeASTInterpreter(max_steps=max_steps, max_depth=max_depth)
            val = interp.eval_expression(expression, env=env)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return _owner_envelope(
                {
                    "ok": True,
                    "action": "safe_ast_eval",
                    "mode": "expression",
                    "value": val,
                    "steps_used": interp.steps,
                    "peak_depth": interp.peak_depth,
                    "max_steps": interp.max_steps,
                    "max_depth": interp.max_depth,
                    "elapsed_ms": round(dt_ms, 4),
                    "zero_eval_exec_compile": True,
                }
            )

        assert source is not None
        fn = SafeASTFunction(source, func_name=func_name, max_steps=max_steps, max_depth=max_depth)
        val = fn(*(args or ()), **(kwargs or {}))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return _owner_envelope(
            {
                "ok": True,
                "action": "safe_ast_eval",
                "mode": "function",
                "func_name": fn.func_name,
                "arg_names": list(fn.arg_names),
                "ast_nodes": fn.meta["ast_nodes"],
                "value": val,
                "steps_used": fn.last_steps,
                "peak_depth": fn.last_peak_depth,
                "max_steps": fn.max_steps,
                "max_depth": fn.max_depth,
                "elapsed_ms": round(dt_ms, 4),
                "zero_eval_exec_compile": True,
            }
        )
    except (SafeASTSecurityError, SafeASTResourceError, SafeASTRuntimeError, ValueError, TypeError) as exc:
        return _fail_response("safe_ast_eval", str(exc), error_type=type(exc).__name__)


# ---------------------------------------------------------------------------
# Component 2: Real CEGIS Program Synthesizer with Observational-Equivalence Pruning
# ---------------------------------------------------------------------------

_UNDEF = object()


@dataclass(frozen=True)
class _SynthExpr:
    code: str
    size: int
    kind: str  # "int" or "bool"
    op: str
    children: tuple["_SynthExpr", ...]
    signature: tuple[Any, ...]


def _eval_synth_expr_single(expr: _SynthExpr, env_map: Mapping[str, int]) -> Any:
    """Pure tree-walk evaluation of a synthesized AST expression on one integer tuple."""
    op = expr.op
    if op == "var":
        return env_map[expr.code]
    if op == "const":
        return int(expr.code)
    if op == "neg":
        v = _eval_synth_expr_single(expr.children[0], env_map)
        return _UNDEF if v is _UNDEF else -v
    if op == "bitnot":
        v = _eval_synth_expr_single(expr.children[0], env_map)
        return _UNDEF if v is _UNDEF else ~v
    if op == "abs":
        v = _eval_synth_expr_single(expr.children[0], env_map)
        return _UNDEF if v is _UNDEF else abs(v)
    if op == "ite":
        c = _eval_synth_expr_single(expr.children[0], env_map)
        if c is _UNDEF:
            return _UNDEF
        return _eval_synth_expr_single(expr.children[1] if c else expr.children[2], env_map)

    a = _eval_synth_expr_single(expr.children[0], env_map)
    if a is _UNDEF:
        return _UNDEF
    b = _eval_synth_expr_single(expr.children[1], env_map)
    if b is _UNDEF:
        return _UNDEF

    if op == "+":
        res = a + b
    elif op == "-":
        res = a - b
    elif op == "*":
        res = a * b
    elif op == "//":
        if b == 0:
            return _UNDEF
        res = a // b
    elif op == "%":
        if b == 0:
            return _UNDEF
        res = a % b
    elif op == "&":
        res = a & b
    elif op == "|":
        res = a | b
    elif op == "^":
        res = a ^ b
    elif op == "<<":
        if b < 0 or b > 31:
            return _UNDEF
        res = a << b
    elif op == ">>":
        if b < 0 or b > 31:
            return _UNDEF
        res = a >> b
    elif op == "min":
        res = a if a <= b else b
    elif op == "max":
        res = a if a >= b else b
    elif op == "<":
        return bool(a < b)
    elif op == "<=":
        return bool(a <= b)
    elif op == "==":
        return bool(a == b)
    elif op == "!=":
        return bool(a != b)
    else:
        return _UNDEF

    if isinstance(res, int) and not isinstance(res, bool) and res.bit_length() > MAX_INT_BITS:
        return _UNDEF
    return res


def _apply_vec_unary(op: str, sig: tuple[Any, ...]) -> tuple[Any, ...]:
    out: list[Any] = []
    for v in sig:
        if v is _UNDEF:
            out.append(_UNDEF)
        elif op == "neg":
            out.append(-v)
        elif op == "bitnot":
            out.append(~v)
        elif op == "abs":
            out.append(abs(v))
        else:
            out.append(_UNDEF)
    return tuple(out)


def _apply_vec_binop(op: str, s1: tuple[Any, ...], s2: tuple[Any, ...]) -> tuple[Any, ...]:
    out: list[Any] = []
    for a, b in zip(s1, s2):
        if a is _UNDEF or b is _UNDEF:
            out.append(_UNDEF)
            continue
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        elif op == "*":
            r = a * b
        elif op == "//":
            if b == 0:
                out.append(_UNDEF)
                continue
            r = a // b
        elif op == "%":
            if b == 0:
                out.append(_UNDEF)
                continue
            r = a % b
        elif op == "&":
            r = a & b
        elif op == "|":
            r = a | b
        elif op == "^":
            r = a ^ b
        elif op == "<<":
            if b < 0 or b > 31:
                out.append(_UNDEF)
                continue
            r = a << b
        elif op == ">>":
            if b < 0 or b > 31:
                out.append(_UNDEF)
                continue
            r = a >> b
        elif op == "min":
            r = a if a <= b else b
        elif op == "max":
            r = a if a >= b else b
        else:
            out.append(_UNDEF)
            continue
        if isinstance(r, int) and r.bit_length() > MAX_INT_BITS:
            out.append(_UNDEF)
        else:
            out.append(r)
    return tuple(out)


def _apply_vec_cmp(op: str, s1: tuple[Any, ...], s2: tuple[Any, ...]) -> tuple[Any, ...]:
    out: list[Any] = []
    for a, b in zip(s1, s2):
        if a is _UNDEF or b is _UNDEF:
            out.append(_UNDEF)
        elif op == "<":
            out.append(a < b)
        elif op == "<=":
            out.append(a <= b)
        elif op == "==":
            out.append(a == b)
        elif op == "!=":
            out.append(a != b)
        else:
            out.append(_UNDEF)
    return tuple(out)


def _format_binop_code(op: str, c1: _SynthExpr, c2: _SynthExpr) -> str:
    if op in ("min", "max"):
        return f"{op}({c1.code}, {c2.code})"
    s1 = c1.code if c1.size == 1 else f"({c1.code})"
    s2 = c2.code if c2.size == 1 else f"({c2.code})"
    return f"{s1} {op} {s2}"


def _format_unary_code(op: str, c: _SynthExpr) -> str:
    if op == "abs":
        return f"abs({c.code})"
    sym = "-" if op == "neg" else "~"
    inner = c.code if c.size == 1 else f"({c.code})"
    return f"{sym}{inner}"


def _compute_unpruned_ast_count(
    n_leaves: int,
    n_unary: int,
    n_binary: int,
    max_size: int,
) -> int:
    """Exact combinatorial recurrence for unpruned AST trees of size 1..max_size."""
    counts: dict[int, int] = {1: max(1, n_leaves)}
    for s in range(2, max_size + 1):
        c_s = n_unary * counts.get(s - 1, 0)
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            if s2 >= 1:
                c_s += n_binary * counts.get(s1, 0) * counts.get(s2, 0)
        counts[s] = c_s
    return sum(counts.values())


COMMUTATIVE_SYNTH_OPS: frozenset[str] = frozenset({"+", "*", "&", "|", "^", "min", "max"})
ALL_ALLOWED_SYNTH_BINOPS: frozenset[str] = frozenset(
    {"+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>", "min", "max"}
)
ALL_ALLOWED_SYNTH_UNOPS: frozenset[str] = frozenset({"neg", "bitnot", "abs"})
ALL_ALLOWED_SYNTH_CMPS: frozenset[str] = frozenset({"<", "<=", "==", "!="})


CEGIS_BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "abs_cond": {
        "description": "Branchless/conditional absolute value without abs() builtin",
        "category": "conditional",
        "params": ["x"],
        "oracle_source": "def target(x):\n    return -x if x < 0 else x\n",
        "seed_examples": [[5]],
        "constants": [0],
        "binary_ops": ["+", "-"],
        "unary_ops": ["neg"],
        "cmp_ops": ["<", "<=", "=="],
        "allow_conditionals": True,
        "max_term_size": 3,
        "max_pred_term_size": 2,
        "max_ite_depth": 2,
        "domain_min": -120,
        "domain_max": 120,
    },
    "clamp3": {
        "description": "3-argument clamp(x, lo, hi) without min/max builtins",
        "category": "conditional",
        "params": ["x", "lo", "hi"],
        "oracle_source": (
            "def target(x, lo, hi):\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    if x > hi:\n"
            "        return hi\n"
            "    return x\n"
        ),
        "seed_examples": [[5, 0, 10]],
        "constants": [0],
        "binary_ops": ["+", "-"],
        "unary_ops": [],
        "cmp_ops": ["<", "<="],
        "allow_conditionals": True,
        "max_term_size": 2,
        "max_pred_term_size": 1,
        "max_ite_depth": 2,
        "domain_min": -60,
        "domain_max": 60,
    },
    "max3": {
        "description": "3-argument max3(x, y, z) without max builtin",
        "category": "conditional",
        "params": ["x", "y", "z"],
        "oracle_source": (
            "def target(x, y, z):\n"
            "    m = x\n"
            "    if y > m:\n"
            "        m = y\n"
            "    if z > m:\n"
            "        m = z\n"
            "    return m\n"
        ),
        "seed_examples": [[3, 1, 2]],
        "constants": [],
        "binary_ops": [],
        "unary_ops": [],
        "cmp_ops": ["<", "<="],
        "allow_conditionals": True,
        "max_term_size": 1,
        "max_pred_term_size": 1,
        "max_ite_depth": 2,
        "domain_min": -60,
        "domain_max": 60,
    },
    "median3": {
        "description": "Exact 3-argument median3(x, y, z) without min/max/sorted builtins",
        "category": "conditional",
        "params": ["x", "y", "z"],
        "oracle_source": (
            "def target(x, y, z):\n"
            "    return sorted([x, y, z])[1]\n"
        ),
        "seed_examples": [[1, 2, 3]],
        "constants": [],
        "binary_ops": [],
        "unary_ops": [],
        "cmp_ops": ["<", "<="],
        "allow_conditionals": True,
        "max_term_size": 1,
        "max_pred_term_size": 1,
        "max_ite_depth": 3,
        "domain_min": -50,
        "domain_max": 50,
    },
    "abs_diff": {
        "description": "Absolute difference |x - y| without abs/min/max builtins",
        "category": "conditional",
        "params": ["x", "y"],
        "oracle_source": "def target(x, y):\n    return x - y if x >= y else y - x\n",
        "seed_examples": [[5, 2]],
        "constants": [0],
        "binary_ops": ["+", "-"],
        "unary_ops": ["neg"],
        "cmp_ops": ["<", "<="],
        "allow_conditionals": True,
        "max_term_size": 3,
        "max_pred_term_size": 1,
        "max_ite_depth": 1,
        "domain_min": -80,
        "domain_max": 80,
    },
    "poly_square_plus_2x_plus_1": {
        "description": "Quadratic polynomial x^2 + 2x + 1 = (x + 1)^2 via OE arithmetic search",
        "category": "polynomial",
        "params": ["x"],
        "oracle_source": "def target(x):\n    return x * x + 2 * x + 1\n",
        "seed_examples": [[0], [-1]],
        "constants": [0, 1, 2],
        "binary_ops": ["+", "-", "*"],
        "unary_ops": ["neg"],
        "cmp_ops": [],
        "allow_conditionals": False,
        "max_term_size": 7,
        "max_pred_term_size": 1,
        "max_ite_depth": 0,
        "domain_min": -50,
        "domain_max": 50,
    },
    "triangular_closed_form": {
        "description": "Triangular number recurrence T(n)=T(n-1)+n closed form n*(n+1)//2",
        "category": "recurrence",
        "params": ["n"],
        "oracle_source": (
            "def target(n):\n"
            "    s = 0\n"
            "    for k in range(1, n + 1):\n"
            "        s += k\n"
            "    return s\n"
        ),
        "seed_examples": [[0], [1]],
        "constants": [0, 1, 2],
        "binary_ops": ["+", "-", "*", "//"],
        "unary_ops": [],
        "cmp_ops": [],
        "allow_conditionals": False,
        "max_term_size": 7,
        "max_pred_term_size": 1,
        "max_ite_depth": 0,
        "domain_min": 0,
        "domain_max": 80,
    },
    "pell_recurrence_step": {
        "description": "Pell number recurrence step P_n = 2*P_{n-1} + P_{n-2}",
        "category": "recurrence",
        "params": ["a_prev", "a_curr"],
        "oracle_source": "def target(a_prev, a_curr):\n    return 2 * a_curr + a_prev\n",
        "seed_examples": [[0, 1]],
        "constants": [0, 1, 2],
        "binary_ops": ["+", "-", "*"],
        "unary_ops": [],
        "cmp_ops": [],
        "allow_conditionals": False,
        "max_term_size": 5,
        "max_pred_term_size": 1,
        "max_ite_depth": 0,
        "domain_min": -40,
        "domain_max": 40,
    },
    "collatz_step": {
        "description": "Collatz recurrence step: n//2 if n%2==0 else 3*n+1",
        "category": "recurrence",
        "params": ["n"],
        "oracle_source": "def target(n):\n    return n // 2 if n % 2 == 0 else 3 * n + 1\n",
        "seed_examples": [[2], [3]],
        "constants": [0, 1, 2, 3],
        "binary_ops": ["+", "-", "*", "//", "%"],
        "unary_ops": [],
        "cmp_ops": ["==", "<"],
        "allow_conditionals": True,
        "max_term_size": 5,
        "max_pred_term_size": 3,
        "max_ite_depth": 1,
        "domain_min": 1,
        "domain_max": 120,
    },
    "clear_lowest_set_bit": {
        "description": "Brian Kernighan bit trick: clear lowest set bit x & (x - 1)",
        "category": "bitwise",
        "params": ["x"],
        "oracle_source": (
            "def target(x):\n"
            "    if x == 0:\n"
            "        return 0\n"
            "    bit = 1\n"
            "    while (x & bit) == 0:\n"
            "        bit = bit << 1\n"
            "    return x ^ bit\n"
        ),
        "seed_examples": [[0], [6]],
        "constants": [0, 1],
        "binary_ops": ["+", "-", "&", "|", "^"],
        "unary_ops": ["neg", "bitnot"],
        "cmp_ops": [],
        "allow_conditionals": False,
        "max_term_size": 5,
        "max_pred_term_size": 1,
        "max_ite_depth": 0,
        "domain_min": 0,
        "domain_max": 255,
    },
    "isolate_lowest_set_bit": {
        "description": "Two's-complement bit trick: isolate lowest set bit x & (-x)",
        "category": "bitwise",
        "params": ["x"],
        "oracle_source": (
            "def target(x):\n"
            "    if x == 0:\n"
            "        return 0\n"
            "    bit = 1\n"
            "    while (x & bit) == 0:\n"
            "        bit = bit << 1\n"
            "    return bit\n"
        ),
        "seed_examples": [[0], [12]],
        "constants": [0, 1],
        "binary_ops": ["+", "-", "&", "|", "^"],
        "unary_ops": ["neg", "bitnot"],
        "cmp_ops": [],
        "allow_conditionals": False,
        "max_term_size": 5,
        "max_pred_term_size": 1,
        "max_ite_depth": 0,
        "domain_min": 0,
        "domain_max": 255,
    },
    "max2_relational": {
        "description": "2-argument max synthesized purely from relational property spec (no functional oracle)",
        "category": "relational",
        "params": ["x", "y"],
        "property_source": (
            "def prop(x, y, out):\n"
            "    return out >= x and out >= y and (out == x or out == y)\n"
        ),
        "seed_examples": [[4, 1]],
        "constants": [],
        "binary_ops": [],
        "unary_ops": [],
        "cmp_ops": ["<", "<="],
        "allow_conditionals": True,
        "max_term_size": 1,
        "max_pred_term_size": 1,
        "max_ite_depth": 1,
        "domain_min": -80,
        "domain_max": 80,
    },
}


class CEGISProgramSynthesizer:
    """Bottom-up Observational-Equivalence CEGIS Synthesizer + EUSolver Decision-Tree Search."""

    def __init__(self, *, seed: int = 20263509) -> None:
        self.seed = int(seed)

    def _build_verification_domain(
        self,
        arity: int,
        domain_min: int,
        domain_max: int,
        n_random: int,
        round_idx: int,
    ) -> list[tuple[int, ...]]:
        """Deterministic boundary grid + seeded fuzz domain for counterexample search."""
        lo, hi = int(domain_min), int(domain_max)
        if lo > hi:
            lo, hi = hi, lo
        base_pts = [lo, hi, lo + 1, hi - 1, 0, 1, -1, 2, -2, 3, -3, 4, 7, 8, 15, 16, 31, 32, -7, -16, (lo + hi) // 2]
        boundary_vals: list[int] = []
        seen_v: set[int] = set()
        for v in base_pts:
            if lo <= v <= hi and v not in seen_v:
                seen_v.add(v)
                boundary_vals.append(v)
        if not boundary_vals:
            boundary_vals = [lo]

        inputs: list[tuple[int, ...]] = []
        seen_tuples: set[tuple[int, ...]] = set()

        def _add(t: tuple[int, ...]) -> None:
            if t not in seen_tuples:
                seen_tuples.add(t)
                inputs.append(t)

        if arity == 1:
            for v in boundary_vals:
                _add((v,))
            # Include small dense integer band around 0 and lo
            for v in range(max(lo, -16), min(hi, 32) + 1):
                _add((v,))
        elif arity == 2:
            compact = boundary_vals[:10]
            for a in compact:
                for b in compact:
                    _add((a, b))
            # Diagonal and adjacent pairs
            for v in boundary_vals:
                _add((v, v))
                if v + 1 <= hi:
                    _add((v, v + 1))
                    _add((v + 1, v))
        elif arity == 3:
            compact = boundary_vals[:6]
            for a in compact:
                for b in compact:
                    for c in compact:
                        _add((a, b, c))
            # All 6 permutations of distinct triple + all tie patterns
            if len(boundary_vals) >= 3:
                a, b, c = boundary_vals[0], boundary_vals[len(boundary_vals) // 2], boundary_vals[-1]
                for p in itertools.permutations((a, b, c)):
                    _add(p)
                for a2 in compact[:4]:
                    for b2 in compact[:4]:
                        _add((a2, a2, b2))
                        _add((a2, b2, a2))
                        _add((b2, a2, a2))
                        _add((a2, a2, a2))
        else:
            compact = boundary_vals[:4]
            for tup in itertools.product(compact, repeat=arity):
                _add(tup)
                if len(inputs) >= 256:
                    break

        rng = random.Random(self.seed + round_idx * 7919 + arity * 131)
        for _ in range(max(32, int(n_random))):
            tup = tuple(rng.randint(lo, hi) for _ in range(arity))
            _add(tup)
        return inputs

    def _enumerate_terms_with_oe(
        self,
        params: Sequence[str],
        examples: Sequence[tuple[int, ...]],
        constants: Sequence[int],
        binary_ops: Sequence[str],
        unary_ops: Sequence[str],
        max_size: int,
        check_match: Callable[[_SynthExpr], bool],
    ) -> tuple[_SynthExpr | None, dict[int, list[_SynthExpr]], dict[str, Any]]:
        """Bottom-up AST term enumeration with strict Observational-Equivalence pruning."""
        n_ex = len(examples)
        by_size: dict[int, list[_SynthExpr]] = {s: [] for s in range(1, max_size + 1)}
        seen_sigs: set[tuple[Any, ...]] = set()
        raw_generated = 0
        oe_pruned = 0

        def _try_register(expr: _SynthExpr) -> _SynthExpr | None:
            nonlocal raw_generated, oe_pruned
            raw_generated += 1
            if all(v is _UNDEF for v in expr.signature):
                oe_pruned += 1
                return None
            if expr.signature in seen_sigs:
                oe_pruned += 1
                return None
            seen_sigs.add(expr.signature)
            by_size[expr.size].append(expr)
            if check_match(expr):
                return expr
            return None

        # Size 1: variables + constants
        for idx, pname in enumerate(params):
            sig = tuple(ex[idx] for ex in examples)
            hit = _try_register(_SynthExpr(pname, 1, "int", "var", (), sig))
            if hit is not None:
                return hit, by_size, self._oe_stats(raw_generated, oe_pruned, len(seen_sigs), len(params) + len(constants), len(unary_ops), len(binary_ops), 1)
        for c in constants:
            cv = int(c)
            sig = (cv,) * n_ex
            hit = _try_register(_SynthExpr(str(cv), 1, "int", "const", (), sig))
            if hit is not None:
                return hit, by_size, self._oe_stats(raw_generated, oe_pruned, len(seen_sigs), len(params) + len(constants), len(unary_ops), len(binary_ops), 1)

        # Sizes 2 .. max_size
        for s in range(2, max_size + 1):
            # Unary operations on size s - 1
            for uop in unary_ops:
                for child in by_size[s - 1]:
                    sig = _apply_vec_unary(uop, child.signature)
                    code = _format_unary_code(uop, child)
                    hit = _try_register(_SynthExpr(code, s, "int", uop, (child,), sig))
                    if hit is not None:
                        return hit, by_size, self._oe_stats(raw_generated, oe_pruned, len(seen_sigs), len(params) + len(constants), len(unary_ops), len(binary_ops), s)

            # Binary operations combining s1 + s2 + 1 == s
            for s1 in range(1, s - 1):
                s2 = s - 1 - s1
                if s2 < 1:
                    continue
                pool1 = by_size[s1]
                pool2 = by_size[s2]
                if not pool1 or not pool2:
                    continue
                for bop in binary_ops:
                    is_comm = bop in COMMUTATIVE_SYNTH_OPS
                    if is_comm and s1 > s2:
                        continue
                    for i, c1 in enumerate(pool1):
                        j_start = i if (is_comm and s1 == s2) else 0
                        for j in range(j_start, len(pool2)):
                            c2 = pool2[j]
                            sig = _apply_vec_binop(bop, c1.signature, c2.signature)
                            code = _format_binop_code(bop, c1, c2)
                            hit = _try_register(_SynthExpr(code, s, "int", bop, (c1, c2), sig))
                            if hit is not None:
                                return hit, by_size, self._oe_stats(raw_generated, oe_pruned, len(seen_sigs), len(params) + len(constants), len(unary_ops), len(binary_ops), s)

        return None, by_size, self._oe_stats(raw_generated, oe_pruned, len(seen_sigs), len(params) + len(constants), len(unary_ops), len(binary_ops), max_size)

    @staticmethod
    def _oe_stats(
        raw_generated: int,
        oe_pruned: int,
        unique_classes: int,
        n_leaves: int,
        n_unary: int,
        n_binary: int,
        reached_size: int,
    ) -> dict[str, Any]:
        unpruned = _compute_unpruned_ast_count(n_leaves, n_unary, n_binary, reached_size)
        pool_factor = float(raw_generated) / float(max(1, unique_classes))
        eff_reduction = float(unpruned) / float(max(1, raw_generated))
        return {
            "reached_size": reached_size,
            "raw_generated_from_oe_pool": raw_generated,
            "oe_pruned_count": oe_pruned,
            "unique_oe_classes": unique_classes,
            "pool_oe_pruning_factor": round(pool_factor, 4),
            "combinatorial_unpruned_ast_count": unpruned,
            "effective_search_space_reduction": round(eff_reduction, 4),
        }

    def _synthesize_decision_tree(
        self,
        terms: Sequence[_SynthExpr],
        pred_terms: Sequence[_SynthExpr],
        cmp_ops: Sequence[str],
        n_examples: int,
        term_covers: dict[int, frozenset[int]],
        max_ite_depth: int,
    ) -> tuple[_SynthExpr | None, dict[str, Any]]:
        """Exact EUSolver-style decision-tree synthesis over OE-pruned terms and predicates."""
        all_indices = frozenset(range(n_examples))
        # Fast check: single term covers all
        for t_idx, cov in term_covers.items():
            if cov == all_indices:
                return terms[t_idx], {"predicates_generated": 0, "predicates_unique": 0}

        if max_ite_depth <= 0 or not cmp_ops:
            return None, {"predicates_generated": 0, "predicates_unique": 0}

        # Enumerate OE-pruned Boolean predicates
        preds: list[_SynthExpr] = []
        seen_pred_sigs: set[tuple[Any, ...]] = set()
        preds_generated = 0
        for cmp_op in cmp_ops:
            is_sym = cmp_op in ("==", "!=")
            for i, t1 in enumerate(pred_terms):
                j_start = i + 1 if is_sym else 0
                for j in range(j_start, len(pred_terms)):
                    if i == j:
                        continue
                    t2 = pred_terms[j]
                    preds_generated += 1
                    sig = _apply_vec_cmp(cmp_op, t1.signature, t2.signature)
                    if any(v is _UNDEF for v in sig):
                        continue
                    # Skip constant predicates (all True or all False)
                    if all(sig) or not any(sig):
                        continue
                    # Also skip complement duplicates? No, keep both or canonicalize via if/else swap:
                    if sig in seen_pred_sigs:
                        continue
                    seen_pred_sigs.add(sig)
                    code = _format_binop_code(cmp_op, t1, t2)
                    preds.append(_SynthExpr(code, t1.size + t2.size + 1, "bool", cmp_op, (t1, t2), sig))

        preds.sort(key=lambda p: (p.size, p.code))
        pred_true_sets: list[frozenset[int]] = [
            frozenset(idx for idx, b in enumerate(p.signature) if b) for p in preds
        ]

        # Pre-filter useful terms that cover at least one example
        useful_terms = sorted(
            [(t_idx, cov) for t_idx, cov in term_covers.items() if cov],
            key=lambda kv: (terms[kv[0]].size, -len(kv[1])),
        )
        if not useful_terms:
            return None, {"predicates_generated": preds_generated, "predicates_unique": len(preds)}

        memo: dict[tuple[frozenset[int], int], _SynthExpr | None] = {}

        def _solve(subset: frozenset[int], depth_left: int) -> _SynthExpr | None:
            key = (subset, depth_left)
            if key in memo:
                return memo[key]
            # Check single-term cover (smallest term first)
            for t_idx, cov in useful_terms:
                if subset.issubset(cov):
                    memo[key] = terms[t_idx]
                    return terms[t_idx]
            if depth_left <= 0:
                memo[key] = None
                return None

            # Rank splitting predicates by maximum coverable progress on both sides
            scored: list[tuple[int, int, int, int, frozenset[int], frozenset[int]]] = []
            seen_splits: set[tuple[frozenset[int], frozenset[int]]] = set()
            for p_idx, p_true in enumerate(pred_true_sets):
                s_t = subset & p_true
                s_f = subset - p_true
                if not s_t or not s_f:
                    continue
                if (s_t, s_f) in seen_splits:
                    continue
                seen_splits.add((s_t, s_f))
                best_t = max((len(s_t & cov) for _, cov in useful_terms), default=0)
                best_f = max((len(s_f & cov) for _, cov in useful_terms), default=0)
                exact_sides = int(best_t == len(s_t)) + int(best_f == len(s_f))
                scored.append((-exact_sides, -(best_t + best_f), preds[p_idx].size, p_idx, s_t, s_f))

            scored.sort()
            best_tree: _SynthExpr | None = None
            max_branch_try = len(scored) if len(scored) <= 32 else 20
            for _, _, _, p_idx, s_t, s_f in scored[:max_branch_try]:
                left_tree = _solve(s_t, depth_left - 1)
                if left_tree is None:
                    continue
                right_tree = _solve(s_f, depth_left - 1)
                if right_tree is None:
                    continue
                p_expr = preds[p_idx]
                t_code = left_tree.code if left_tree.op != "ite" else f"({left_tree.code})"
                f_code = right_tree.code if right_tree.op != "ite" else f"({right_tree.code})"
                code = f"{t_code} if {p_expr.code} else {f_code}"
                sig = tuple(
                    left_tree.signature[i] if p_expr.signature[i] else right_tree.signature[i]
                    for i in range(n_examples)
                )
                cand = _SynthExpr(
                    code=code,
                    size=p_expr.size + left_tree.size + right_tree.size + 1,
                    kind="int",
                    op="ite",
                    children=(p_expr, left_tree, right_tree),
                    signature=sig,
                )
                if best_tree is None or cand.size < best_tree.size:
                    best_tree = cand
                    # Early exit if both children are leaf terms
                    if left_tree.op != "ite" and right_tree.op != "ite":
                        break
            memo[key] = best_tree
            return best_tree

        # Iterative deepening on decision-tree depth for minimal conditional depth
        for d in range(1, max_ite_depth + 1):
            memo.clear()
            tree = _solve(all_indices, d)
            if tree is not None:
                return tree, {"predicates_generated": preds_generated, "predicates_unique": len(preds), "ite_depth_used": d}
        return None, {"predicates_generated": preds_generated, "predicates_unique": len(preds), "ite_depth_used": max_ite_depth}

    def synthesize(
        self,
        *,
        benchmark: str | None = None,
        params: Sequence[str] | None = None,
        oracle_source: str | None = None,
        property_source: str | None = None,
        seed_examples: Sequence[Sequence[int]] | None = None,
        constants: Sequence[int] | None = None,
        binary_ops: Sequence[str] | None = None,
        unary_ops: Sequence[str] | None = None,
        cmp_ops: Sequence[str] | None = None,
        allow_conditionals: bool | None = None,
        max_term_size: int | None = None,
        max_pred_term_size: int | None = None,
        max_ite_depth: int | None = None,
        domain_min: int | None = None,
        domain_max: int | None = None,
        n_random_verify: int = 256,
        max_cegis_rounds: int = 16,
    ) -> dict[str, Any]:
        """Run complete Counterexample-Guided Inductive Synthesis with OE pruning."""
        t0 = time.perf_counter()
        spec: dict[str, Any] = {}
        if benchmark is not None:
            if benchmark not in CEGIS_BENCHMARK_SPECS:
                return _fail_response(
                    "cegis_synthesize",
                    f"Unknown benchmark {benchmark!r}. Valid: {sorted(CEGIS_BENCHMARK_SPECS)}",
                )
            spec = copy.deepcopy(CEGIS_BENCHMARK_SPECS[benchmark])

        eff_params = list(params if params is not None else spec.get("params", ["x"]))
        eff_oracle_src = oracle_source if oracle_source is not None else spec.get("oracle_source")
        eff_prop_src = property_source if property_source is not None else spec.get("property_source")
        if not eff_oracle_src and not eff_prop_src:
            return _fail_response("cegis_synthesize", "Provide 'benchmark', 'oracle_source', or 'property_source'")
        if not eff_params or len(eff_params) > 4:
            return _fail_response("cegis_synthesize", "Parameter count must be between 1 and 4")
        for p in eff_params:
            _check_identifier_safe(str(p))

        eff_constants = [int(c) for c in (constants if constants is not None else spec.get("constants", [0, 1, 2]))]
        eff_binops = [str(o) for o in (binary_ops if binary_ops is not None else spec.get("binary_ops", ["+", "-", "*"]))]
        eff_unops = [str(o) for o in (unary_ops if unary_ops is not None else spec.get("unary_ops", ["neg"]))]
        eff_cmpops = [str(o) for o in (cmp_ops if cmp_ops is not None else spec.get("cmp_ops", ["<", "<=", "=="]))]
        for o in eff_binops:
            if o not in ALL_ALLOWED_SYNTH_BINOPS:
                return _fail_response("cegis_synthesize", f"Unsupported binary_op {o!r}")
        for o in eff_unops:
            if o not in ALL_ALLOWED_SYNTH_UNOPS:
                return _fail_response("cegis_synthesize", f"Unsupported unary_op {o!r}")
        for o in eff_cmpops:
            if o not in ALL_ALLOWED_SYNTH_CMPS:
                return _fail_response("cegis_synthesize", f"Unsupported cmp_op {o!r}")

        eff_cond = bool(allow_conditionals if allow_conditionals is not None else spec.get("allow_conditionals", True))
        eff_max_term = max(1, min(int(max_term_size if max_term_size is not None else spec.get("max_term_size", 5)), 7))
        eff_max_pred_term = max(1, min(int(max_pred_term_size if max_pred_term_size is not None else spec.get("max_pred_term_size", 2)), 4))
        eff_max_ite = max(0, min(int(max_ite_depth if max_ite_depth is not None else spec.get("max_ite_depth", 2)), 3))
        eff_dmin = int(domain_min if domain_min is not None else spec.get("domain_min", -60))
        eff_dmax = int(domain_max if domain_max is not None else spec.get("domain_max", 60))
        eff_rounds = max(1, min(int(max_cegis_rounds), 32))
        eff_nrand = max(32, min(int(n_random_verify), 1024))

        # Parse oracle or relational property strictly inside SafeASTFunction (ZERO eval/exec!)
        oracle_fn: SafeASTFunction | None = None
        prop_fn: SafeASTFunction | None = None
        try:
            if eff_oracle_src:
                oracle_fn = SafeASTFunction(eff_oracle_src)
                if len(oracle_fn.arg_names) != len(eff_params):
                    return _fail_response(
                        "cegis_synthesize",
                        f"Oracle arity {len(oracle_fn.arg_names)} != params length {len(eff_params)}",
                    )
            if eff_prop_src:
                prop_fn = SafeASTFunction(eff_prop_src)
                if len(prop_fn.arg_names) != len(eff_params) + 1:
                    return _fail_response(
                        "cegis_synthesize",
                        f"Property arity {len(prop_fn.arg_names)} != params length + 1 ({len(eff_params) + 1})",
                    )
        except (SafeASTSecurityError, SafeASTResourceError, SafeASTRuntimeError) as exc:
            return _fail_response("cegis_synthesize", str(exc), error_type=type(exc).__name__)

        # Seed examples
        raw_seeds = seed_examples if seed_examples is not None else spec.get("seed_examples")
        examples: list[tuple[int, ...]] = []
        if raw_seeds:
            for s_ex in raw_seeds:
                tup = tuple(int(v) for v in s_ex)
                if len(tup) != len(eff_params):
                    return _fail_response("cegis_synthesize", f"Seed example {tup} arity mismatch")
                if tup not in examples:
                    examples.append(tup)
        else:
            examples.append(tuple(max(eff_dmin, min(eff_dmax, i + 1)) for i in range(len(eff_params))))

        oracle_cache: dict[tuple[int, ...], Any] = {}
        prop_cache: dict[tuple[tuple[int, ...], Any], bool] = {}

        def _get_expected(inp: tuple[int, ...]) -> Any:
            assert oracle_fn is not None
            if inp not in oracle_cache:
                oracle_cache[inp] = oracle_fn(*inp)
            return oracle_cache[inp]

        def _check_spec_point(inp: tuple[int, ...], out_val: Any) -> bool:
            if out_val is _UNDEF:
                return False
            if oracle_fn is not None:
                exp = _get_expected(inp)
                if out_val != exp:
                    return False
            if prop_fn is not None:
                pk = (inp, out_val)
                if pk not in prop_cache:
                    prop_cache[pk] = bool(prop_fn(*inp, out_val))
                if not prop_cache[pk]:
                    return False
            return True

        round_traces: list[dict[str, Any]] = []
        total_raw_generated = 0
        total_oe_pruned = 0
        total_unique_oe = 0
        max_pool_pruning_factor = 1.0
        max_combinatorial_reduction = 1.0
        final_expr: _SynthExpr | None = None
        verified_domain_size = 0

        for r_idx in range(1, eff_rounds + 1):
            expected_vec: tuple[Any, ...] | None = None
            if oracle_fn is not None:
                expected_vec = tuple(_get_expected(ex) for ex in examples)

            def _matches_all(expr: _SynthExpr) -> bool:
                if expected_vec is not None and prop_fn is None:
                    return expr.signature == expected_vec
                for ex, out_v in zip(examples, expr.signature):
                    if not _check_spec_point(ex, out_v):
                        return False
                return True

            cand, by_size, oe_stats = self._enumerate_terms_with_oe(
                params=eff_params,
                examples=examples,
                constants=eff_constants,
                binary_ops=eff_binops,
                unary_ops=eff_unops,
                max_size=eff_max_term,
                check_match=_matches_all,
            )
            dt_stats: dict[str, Any] = {"predicates_generated": 0, "predicates_unique": 0}

            if cand is None and eff_cond and eff_max_ite > 0:
                all_terms: list[_SynthExpr] = []
                for s_k in range(1, eff_max_term + 1):
                    all_terms.extend(by_size[s_k])
                pred_terms: list[_SynthExpr] = []
                for s_k in range(1, min(eff_max_pred_term, eff_max_term) + 1):
                    pred_terms.extend(by_size[s_k])
                term_covers: dict[int, frozenset[int]] = {}
                for t_idx, term in enumerate(all_terms):
                    if expected_vec is not None and prop_fn is None:
                        cov = frozenset(i for i, v in enumerate(term.signature) if v == expected_vec[i])
                    else:
                        cov = frozenset(
                            i for i, (ex, v) in enumerate(zip(examples, term.signature)) if _check_spec_point(ex, v)
                        )
                    if cov:
                        term_covers[t_idx] = cov
                cand, dt_stats = self._synthesize_decision_tree(
                    terms=all_terms,
                    pred_terms=pred_terms,
                    cmp_ops=eff_cmpops,
                    n_examples=len(examples),
                    term_covers=term_covers,
                    max_ite_depth=eff_max_ite,
                )

            total_raw_generated += int(oe_stats["raw_generated_from_oe_pool"])
            total_oe_pruned += int(oe_stats["oe_pruned_count"])
            total_unique_oe += int(oe_stats["unique_oe_classes"])
            max_pool_pruning_factor = max(max_pool_pruning_factor, float(oe_stats["pool_oe_pruning_factor"]))
            max_combinatorial_reduction = max(
                max_combinatorial_reduction, float(oe_stats["effective_search_space_reduction"])
            )

            if cand is None:
                round_traces.append(
                    {
                        "round": r_idx,
                        "examples_count": len(examples),
                        "candidate": None,
                        "counterexample": None,
                        "oe_stats": oe_stats,
                        "decision_tree_stats": dt_stats,
                    }
                )
                break

            # Counterexample Verifier across full boundary + seeded fuzz domain
            ver_domain = self._build_verification_domain(
                arity=len(eff_params),
                domain_min=eff_dmin,
                domain_max=eff_dmax,
                n_random=eff_nrand,
                round_idx=r_idx,
            )
            verified_domain_size = len(ver_domain)
            counterexamples: list[tuple[int, tuple[int, ...], Any, Any]] = []
            for inp in ver_domain:
                env_map = dict(zip(eff_params, inp))
                got = _eval_synth_expr_single(cand, env_map)
                if not _check_spec_point(inp, got):
                    exp_v = _get_expected(inp) if oracle_fn is not None else "property_satisfied"
                    norm = sum(abs(v) for v in inp)
                    counterexamples.append((norm, inp, exp_v, None if got is _UNDEF else got))

            if not counterexamples:
                round_traces.append(
                    {
                        "round": r_idx,
                        "examples_count": len(examples),
                        "candidate": cand.code,
                        "candidate_ast_size": cand.size,
                        "counterexamples_found": 0,
                        "counterexample_added": None,
                        "oe_stats": oe_stats,
                        "decision_tree_stats": dt_stats,
                    }
                )
                final_expr = cand
                break

            # Pick simplest counterexample (smallest L1 norm) not already in examples
            counterexamples.sort(key=lambda item: (item[0], item[1]))
            chosen = next((c for c in counterexamples if c[1] not in examples), counterexamples[0])
            _, cex_in, cex_exp, cex_got = chosen
            round_traces.append(
                {
                    "round": r_idx,
                    "examples_count": len(examples),
                    "candidate": cand.code,
                    "candidate_ast_size": cand.size,
                    "counterexamples_found": len(counterexamples),
                    "counterexample_added": {
                        "input": list(cex_in),
                        "expected": cex_exp,
                        "candidate_output": cex_got,
                    },
                    "oe_stats": oe_stats,
                    "decision_tree_stats": dt_stats,
                }
            )
            if cex_in in examples:
                break
            examples.append(cex_in)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if final_expr is None:
            return _owner_envelope(
                {
                    "ok": False,
                    "action": "cegis_synthesize",
                    "status": "UNSYNTHESIZED_IN_BUDGET",
                    "benchmark": benchmark,
                    "params": eff_params,
                    "cegis_rounds": len(round_traces),
                    "final_examples_count": len(examples),
                    "round_traces": round_traces,
                    "elapsed_ms": round(dt_ms, 4),
                    "error": "No valid program found within AST size and CEGIS round budget",
                }
            )

        # Build canonical Python function source & verify 100% parity via SafeASTInterpreter!
        synth_source = f"def synthesized({', '.join(eff_params)}):\n    return {final_expr.code}\n"
        safe_synth_fn = SafeASTFunction(synth_source)
        final_domain = self._build_verification_domain(
            arity=len(eff_params),
            domain_min=eff_dmin,
            domain_max=eff_dmax,
            n_random=eff_nrand,
            round_idx=999,
        )
        safe_ast_mismatches = 0
        for inp in final_domain:
            out_safe = safe_synth_fn(*inp)
            if not _check_spec_point(inp, out_safe):
                safe_ast_mismatches += 1
                break

        agg_pool_factor = float(total_raw_generated) / float(max(1, total_unique_oe))
        return _owner_envelope(
            {
                "ok": safe_ast_mismatches == 0,
                "action": "cegis_synthesize",
                "status": "SYNTHESIZED_VERIFIED" if safe_ast_mismatches == 0 else "SAFE_AST_PARITY_FAILED",
                "benchmark": benchmark,
                "category": spec.get("category", "custom"),
                "params": eff_params,
                "synthesized_expression": final_expr.code,
                "synthesized_source": synth_source,
                "ast_size": final_expr.size,
                "cegis_rounds": len(round_traces),
                "seed_examples_count": len(raw_seeds) if raw_seeds else 1,
                "final_examples_count": len(examples),
                "final_cegis_examples": [list(ex) for ex in examples],
                "verified_domain_size": max(verified_domain_size, len(final_domain)),
                "counterexamples_remaining": safe_ast_mismatches,
                "safe_ast_interpreter_verified": safe_ast_mismatches == 0,
                "observational_equivalence_metrics": {
                    "total_raw_generated_from_oe_pool": total_raw_generated,
                    "total_oe_pruned": total_oe_pruned,
                    "total_unique_oe_classes": total_unique_oe,
                    "aggregate_pool_oe_pruning_factor": round(agg_pool_factor, 4),
                    "peak_pool_oe_pruning_factor": round(max_pool_pruning_factor, 4),
                    "peak_combinatorial_search_reduction": round(max_combinatorial_reduction, 4),
                },
                "round_traces": round_traces,
                "elapsed_ms": round(dt_ms, 4),
                "zero_eval_exec_compile": True,
            }
        )


# ---------------------------------------------------------------------------
# Component 3: Automatic AST Mutation-Testing Engine & Kill-Score Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MutationSite:
    site_index: int
    category: str  # AOR, ROR, LOR, COR, UOI, BOR
    lineno: int
    col_offset: int
    original_desc: str
    mutated_desc: str
    kind: str  # binop, cmpop, boolop, const_int, const_bool, unary_drop, return_neg
    target_node_pos: int
    replacement: Any


class _SingleSiteMutator(ast.NodeTransformer):
    """Deterministic single-site first-order AST mutant transformer."""

    def __init__(self, target_pos: int, kind: str, replacement: Any) -> None:
        self.target_pos = target_pos
        self.kind = kind
        self.replacement = replacement
        self._pos = -1
        self.applied = False

    def visit(self, node: ast.AST) -> Any:
        self._pos += 1
        cur_pos = self._pos
        if cur_pos == self.target_pos:
            self.applied = True
            if self.kind == "binop" and isinstance(node, ast.BinOp):
                node = copy.copy(node)
                node.op = self.replacement()
                return node
            if self.kind == "augassign" and isinstance(node, ast.AugAssign):
                node = copy.copy(node)
                node.op = self.replacement()
                return node
            if self.kind == "cmpop" and isinstance(node, ast.Compare):
                cmp_idx, op_cls = self.replacement
                node = copy.copy(node)
                ops = list(node.ops)
                ops[cmp_idx] = op_cls()
                node.ops = ops
                return node
            if self.kind == "boolop" and isinstance(node, ast.BoolOp):
                node = copy.copy(node)
                node.op = self.replacement()
                return node
            if self.kind == "const_int" and isinstance(node, ast.Constant):
                return ast.copy_location(ast.Constant(value=int(self.replacement)), node)
            if self.kind == "const_bool" and isinstance(node, ast.Constant):
                return ast.copy_location(ast.Constant(value=bool(self.replacement)), node)
            if self.kind == "unary_drop" and isinstance(node, ast.UnaryOp):
                return self.visit(node.operand)
            if self.kind == "unary_swap" and isinstance(node, ast.UnaryOp):
                node = copy.copy(node)
                node.op = self.replacement()
                return node
            if self.kind == "return_neg" and isinstance(node, ast.Return) and node.value is not None:
                node = copy.copy(node)
                node.value = ast.UnaryOp(op=ast.USub(), operand=node.value)
                return node
        return self.generic_visit(node)


class ASTMutationTestingEngine:
    """Pure-AST first-order mutation tester running all mutants inside SafeASTInterpreter."""

    _BINOP_SWAPS: dict[type[ast.operator], list[tuple[str, type[ast.operator], str, str]]] = {
        ast.Add: [("AOR", ast.Sub, "+", "-")],
        ast.Sub: [("AOR", ast.Add, "-", "+")],
        ast.Mult: [("AOR", ast.FloorDiv, "*", "//")],
        ast.FloorDiv: [("AOR", ast.Mult, "//", "*"), ("AOR", ast.Mod, "//", "%")],
        ast.Div: [("AOR", ast.Mult, "/", "*")],
        ast.Mod: [("AOR", ast.FloorDiv, "%", "//")],
        ast.BitAnd: [("BOR", ast.BitOr, "&", "|")],
        ast.BitOr: [("BOR", ast.BitAnd, "|", "&")],
        ast.BitXor: [("BOR", ast.BitAnd, "^", "&")],
        ast.LShift: [("BOR", ast.RShift, "<<", ">>")],
        ast.RShift: [("BOR", ast.LShift, ">>", "<<")],
    }

    _CMPOP_SWAPS: dict[type[ast.cmpop], list[tuple[type[ast.cmpop], str, str]]] = {
        ast.Lt: [(ast.LtE, "<", "<=")],
        ast.LtE: [(ast.Lt, "<=", "<")],
        ast.Gt: [(ast.GtE, ">", ">=")],
        ast.GtE: [(ast.Gt, ">=", ">")],
        ast.Eq: [(ast.NotEq, "==", "!=")],
        ast.NotEq: [(ast.Eq, "!=", "==")],
    }

    def _collect_sites(self, tree: ast.AST, max_mutants: int) -> list[_MutationSite]:
        sites: list[_MutationSite] = []
        pos = -1

        def _walk_preorder(node: ast.AST) -> None:
            nonlocal pos
            pos += 1
            cur_pos = pos
            lineno = int(getattr(node, "lineno", 1))
            col = int(getattr(node, "col_offset", 0))

            if isinstance(node, ast.BinOp):
                for cat, rep_cls, orig_s, mut_s in self._BINOP_SWAPS.get(type(node.op), ()):
                    sites.append(_MutationSite(len(sites), cat, lineno, col, orig_s, mut_s, "binop", cur_pos, rep_cls))
            elif isinstance(node, ast.AugAssign):
                for cat, rep_cls, orig_s, mut_s in self._BINOP_SWAPS.get(type(node.op), ()):
                    sites.append(_MutationSite(len(sites), cat, lineno, col, f"{orig_s}=", f"{mut_s}=", "augassign", cur_pos, rep_cls))
            elif isinstance(node, ast.Compare):
                for cmp_i, op in enumerate(node.ops):
                    for rep_cls, orig_s, mut_s in self._CMPOP_SWAPS.get(type(op), ()):
                        sites.append(_MutationSite(len(sites), "ROR", lineno, col, orig_s, mut_s, "cmpop", cur_pos, (cmp_i, rep_cls)))
            elif isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    sites.append(_MutationSite(len(sites), "LOR", lineno, col, "and", "or", "boolop", cur_pos, ast.Or))
                elif isinstance(node.op, ast.Or):
                    sites.append(_MutationSite(len(sites), "LOR", lineno, col, "or", "and", "boolop", cur_pos, ast.And))
            elif isinstance(node, ast.Constant):
                v = node.value
                if isinstance(v, bool):
                    sites.append(_MutationSite(len(sites), "COR", lineno, col, str(v), str(not v), "const_bool", cur_pos, not v))
                elif isinstance(v, int):
                    sites.append(_MutationSite(len(sites), "COR", lineno, col, str(v), str(v + 1), "const_int", cur_pos, v + 1))
                    sites.append(_MutationSite(len(sites), "COR", lineno, col, str(v), str(v - 1), "const_int", cur_pos, v - 1))
            elif isinstance(node, ast.UnaryOp):
                if isinstance(node.op, ast.USub):
                    sites.append(_MutationSite(len(sites), "UOI", lineno, col, "-x", "+x", "unary_swap", cur_pos, ast.UAdd))
                elif isinstance(node.op, ast.Not):
                    sites.append(_MutationSite(len(sites), "UOI", lineno, col, "not x", "x", "unary_drop", cur_pos, None))
                elif isinstance(node.op, ast.Invert):
                    sites.append(_MutationSite(len(sites), "UOI", lineno, col, "~x", "x", "unary_drop", cur_pos, None))
            elif isinstance(node, ast.Return) and node.value is not None:
                if isinstance(node.value, ast.Name):
                    sites.append(_MutationSite(len(sites), "UOI", lineno, col, f"return {node.value.id}", f"return -{node.value.id}", "return_neg", cur_pos, None))

            for child in ast.iter_child_nodes(node):
                _walk_preorder(child)

        _walk_preorder(tree)
        return sites[:max_mutants]

    @staticmethod
    def _normalize_test_cases(test_cases: Sequence[Any]) -> list[dict[str, Any]]:
        norm: list[dict[str, Any]] = []
        for idx, tc in enumerate(test_cases):
            if isinstance(tc, Mapping):
                args = list(tc.get("args", []))
                kwargs = dict(tc.get("kwargs", {}))
                if "expected" not in tc:
                    raise ValueError(f"Test case #{idx} missing 'expected' field")
                norm.append({"args": args, "kwargs": kwargs, "expected": tc["expected"]})
            elif isinstance(tc, (list, tuple)) and len(tc) == 2:
                raw_args, exp = tc
                args = list(raw_args) if isinstance(raw_args, (list, tuple)) else [raw_args]
                norm.append({"args": args, "kwargs": {}, "expected": exp})
            else:
                raise ValueError(f"Test case #{idx} must be a dict {{args, expected}} or [args, expected] pair")
        return norm

    @staticmethod
    def _find_distinguishing_witness(
        orig_fn: SafeASTFunction,
        mut_fn: SafeASTFunction,
        sample_cases: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        """Probe small integer grid around observed test arguments to find a witness killing a surviving mutant."""
        arity = len(orig_fn.arg_names)
        if arity == 0 or arity > 3:
            return None
        # Only attempt automatic integer witness search when existing args are numeric
        all_int_args = all(
            len(tc["args"]) == arity and not tc["kwargs"] and all(isinstance(a, int) and not isinstance(a, bool) for a in tc["args"])
            for tc in sample_cases
        )
        if not all_int_args:
            return None
        coords: set[int] = {-10, -5, -2, -1, 0, 1, 2, 3, 5, 10}
        for tc in sample_cases:
            for a in tc["args"]:
                coords.update({a - 1, a, a + 1, -a})
        grid = sorted(coords)[:10]
        checked = 0
        for tup in itertools.product(grid, repeat=arity):
            checked += 1
            if checked > 180:
                break
            try:
                v_orig = orig_fn(*tup)
            except Exception:
                continue
            try:
                v_mut = mut_fn(*tup)
                diff = v_orig != v_mut or (type(v_orig) is bool) != (type(v_mut) is bool)
            except Exception as exc:
                return {"args": list(tup), "original_output": v_orig, "mutant_outcome": f"error:{type(exc).__name__}"}
            if diff:
                return {"args": list(tup), "original_output": v_orig, "mutant_output": v_mut}
        return None

    def run_mutation_audit(
        self,
        *,
        source: str,
        test_cases: Sequence[Any],
        func_name: str | None = None,
        max_mutants: int = 128,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> dict[str, Any]:
        """Generate AST mutants, execute safely via SafeASTInterpreter, and audit kill score."""
        t0 = time.perf_counter()
        try:
            _validate_finite_input(test_cases)
            norm_cases = self._normalize_test_cases(test_cases)
            if not norm_cases:
                return _fail_response("mutation_test_ast", "At least one test case is required")
            eff_max_mut = max(1, min(int(max_mutants), 512))
            orig_fn = SafeASTFunction(source, func_name=func_name, max_steps=max_steps)
        except (SafeASTSecurityError, SafeASTResourceError, SafeASTRuntimeError, ValueError, TypeError) as exc:
            return _fail_response("mutation_test_ast", str(exc), error_type=type(exc).__name__)

        # Baseline verification
        baseline_passed = 0
        baseline_failures: list[dict[str, Any]] = []
        for idx, tc in enumerate(norm_cases):
            try:
                got = orig_fn(*tc["args"], **tc["kwargs"])
                if got == tc["expected"] and (type(got) is bool) == (type(tc["expected"]) is bool):
                    baseline_passed += 1
                else:
                    baseline_failures.append({"test_index": idx, "expected": tc["expected"], "got": got})
            except Exception as exc:
                baseline_failures.append({"test_index": idx, "expected": tc["expected"], "error": str(exc)})

        sites = self._collect_sites(orig_fn.tree, eff_max_mut)
        killed = 0
        survived = 0
        kill_breakdown = {"output_mismatch": 0, "runtime_error": 0, "step_limit": 0}
        by_category: dict[str, dict[str, int]] = {}
        surviving_mutants: list[dict[str, Any]] = []
        killed_mutants_sample: list[dict[str, Any]] = []
        weak_test_diagnoses: list[dict[str, Any]] = []
        orig_lines = source.splitlines()

        for site in sites:
            mut_tree = copy.deepcopy(orig_fn.tree)
            transformer = _SingleSiteMutator(site.target_node_pos, site.kind, site.replacement)
            mut_tree = transformer.visit(mut_tree)
            if not transformer.applied:
                continue
            ast.fix_missing_locations(mut_tree)
            mut_source = ast.unparse(mut_tree)
            cat_stats = by_category.setdefault(site.category, {"total": 0, "killed": 0, "survived": 0})
            cat_stats["total"] += 1

            try:
                mut_fn = SafeASTFunction(mut_source, func_name=orig_fn.func_name, max_steps=max_steps)
            except (SafeASTSecurityError, SafeASTResourceError, SafeASTRuntimeError) as exc:
                killed += 1
                cat_stats["killed"] += 1
                kill_breakdown["runtime_error"] += 1
                if len(killed_mutants_sample) < 16:
                    killed_mutants_sample.append(
                        {
                            "mutant_id": f"M{site.site_index:03d}",
                            "category": site.category,
                            "lineno": site.lineno,
                            "mutation": f"{site.original_desc} -> {site.mutated_desc}",
                            "status": "KILLED_RUNTIME_ERROR",
                            "detail": _truncate_err(str(exc)),
                        }
                    )
                continue

            status = "SURVIVED"
            kill_detail: dict[str, Any] = {}
            for tc_idx, tc in enumerate(norm_cases):
                try:
                    m_out = mut_fn(*tc["args"], **tc["kwargs"])
                    if m_out != tc["expected"] or (type(m_out) is bool) != (type(tc["expected"]) is bool):
                        status = "KILLED_OUTPUT_MISMATCH"
                        kill_detail = {"killing_test_index": tc_idx, "expected": tc["expected"], "mutant_output": m_out}
                        break
                except SafeASTResourceError as exc:
                    status = "KILLED_STEP_LIMIT"
                    kill_detail = {"killing_test_index": tc_idx, "error": _truncate_err(str(exc))}
                    break
                except (SafeASTRuntimeError, SafeASTSecurityError) as exc:
                    status = "KILLED_RUNTIME_ERROR"
                    kill_detail = {"killing_test_index": tc_idx, "error": _truncate_err(str(exc))}
                    break

            if status == "SURVIVED":
                survived += 1
                cat_stats["survived"] += 1
                orig_line = orig_lines[site.lineno - 1].strip() if 1 <= site.lineno <= len(orig_lines) else ""
                witness = self._find_distinguishing_witness(orig_fn, mut_fn, norm_cases)
                surv_rec = {
                    "mutant_id": f"M{site.site_index:03d}",
                    "category": site.category,
                    "lineno": site.lineno,
                    "col_offset": site.col_offset,
                    "mutation": f"{site.original_desc} -> {site.mutated_desc}",
                    "original_line": orig_line,
                    "mutated_source": mut_source,
                    "distinguishing_witness": witness,
                    "likely_equivalent_on_probe": witness is None,
                }
                surviving_mutants.append(surv_rec)
                if witness is not None:
                    reason_map = {
                        "ROR": f"Missing boundary/equality test at line {site.lineno} ({site.original_desc} vs {site.mutated_desc})",
                        "COR": f"Constant sensitivity gap at line {site.lineno} ({site.original_desc} -> {site.mutated_desc})",
                        "AOR": f"Arithmetic operator gap at line {site.lineno} ({site.original_desc} -> {site.mutated_desc})",
                        "LOR": f"Boolean condition branch gap at line {site.lineno} ({site.original_desc} -> {site.mutated_desc})",
                        "UOI": f"Sign/negation coverage gap at line {site.lineno} ({site.original_desc} -> {site.mutated_desc})",
                        "BOR": f"Bitwise operator gap at line {site.lineno} ({site.original_desc} -> {site.mutated_desc})",
                    }
                    weak_test_diagnoses.append(
                        {
                            "mutant_id": surv_rec["mutant_id"],
                            "lineno": site.lineno,
                            "category": site.category,
                            "diagnosis": reason_map.get(site.category, f"Uncovered mutation at line {site.lineno}"),
                            "suggested_test_case": {
                                "args": witness["args"],
                                "expected": witness["original_output"],
                            },
                        }
                    )
            else:
                killed += 1
                cat_stats["killed"] += 1
                if status == "KILLED_OUTPUT_MISMATCH":
                    kill_breakdown["output_mismatch"] += 1
                elif status == "KILLED_STEP_LIMIT":
                    kill_breakdown["step_limit"] += 1
                else:
                    kill_breakdown["runtime_error"] += 1
                if len(killed_mutants_sample) < 16:
                    killed_mutants_sample.append(
                        {
                            "mutant_id": f"M{site.site_index:03d}",
                            "category": site.category,
                            "lineno": site.lineno,
                            "mutation": f"{site.original_desc} -> {site.mutated_desc}",
                            "status": status,
                            **kill_detail,
                        }
                    )

        total_mutants = killed + survived
        kill_frac = Fraction(killed, total_mutants) if total_mutants > 0 else Fraction(1, 1)
        likely_eq_count = sum(1 for s in surviving_mutants if s.get("likely_equivalent_on_probe"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return _owner_envelope(
            {
                "ok": True,
                "action": "mutation_test_ast",
                "func_name": orig_fn.func_name,
                "baseline_tests_total": len(norm_cases),
                "baseline_tests_passed": baseline_passed,
                "baseline_all_pass": baseline_passed == len(norm_cases),
                "baseline_failures": baseline_failures,
                "total_mutants": total_mutants,
                "killed_mutants": killed,
                "survived_mutants": survived,
                "likely_equivalent_mutants": likely_eq_count,
                "mutation_kill_score": round(float(kill_frac), 6),
                "mutation_kill_score_exact": f"{kill_frac.numerator}/{kill_frac.denominator}",
                "kill_breakdown": kill_breakdown,
                "by_category": by_category,
                "surviving_mutants": surviving_mutants,
                "killed_mutants_sample": killed_mutants_sample,
                "weak_test_diagnoses": weak_test_diagnoses,
                "elapsed_ms": round(dt_ms, 4),
                "zero_eval_exec_compile": True,
            }
        )


# ---------------------------------------------------------------------------
# Component 4: Metamorphic & Differential Property Verifier + Shrinker
# ---------------------------------------------------------------------------

SUPPORTED_METAMORPHIC_PROPERTIES: tuple[str, ...] = (
    "commutativity",
    "associativity",
    "idempotence",
    "involution",
    "monotonicity",
    "linearity",
    "permutation_invariance",
    "even_symmetry",
    "odd_symmetry",
    "boundary_overflow_safety",
)


class MetamorphicDifferentialVerifier:
    """Differential + mathematical metamorphic verifier with exact counterexample shrinking."""

    def __init__(self, *, seed: int = 20263509) -> None:
        self.seed = int(seed)

    @staticmethod
    def _input_norm(val: Any) -> int:
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, int):
            return abs(val)
        if isinstance(val, float):
            return int(abs(val) * 1000)
        if isinstance(val, (list, tuple)):
            return len(val) * 10 + sum(MetamorphicDifferentialVerifier._input_norm(x) for x in val)
        if isinstance(val, str):
            return len(val)
        return 1

    @classmethod
    def _shrink_int_candidates(cls, v: int) -> list[int]:
        if v == 0:
            return []
        cands: list[int] = [0]
        if v < 0:
            cands.append(-v)
        if abs(v) > 1:
            cands.append(1 if v > 0 else -1)
            half = int(v / 2)
            if half != v and half not in cands:
                cands.append(half)
            step = v - (1 if v > 0 else -1)
            if step != v and step not in cands:
                cands.append(step)
        return cands

    @classmethod
    def shrink_counterexample(
        cls,
        raw_input: tuple[Any, ...],
        fails_predicate: Callable[[tuple[Any, ...]], bool],
        *,
        max_shrink_steps: int = 256,
    ) -> dict[str, Any]:
        """Delta-debugging + binary-search counterexample shrinker preserving exact failure."""
        cur = tuple(copy.deepcopy(raw_input))
        raw_norm = cls._input_norm(cur)
        if not fails_predicate(cur):
            return {
                "raw_counterexample": list(raw_input),
                "shrunk_counterexample": list(cur),
                "raw_norm": raw_norm,
                "shrunk_norm": raw_norm,
                "shrink_steps": 0,
                "shrunk_reverified": False,
            }

        steps = 0
        improved = True
        while improved and steps < max_shrink_steps:
            improved = False
            # 1. Shrink individual positions
            for idx in range(len(cur)):
                elem = cur[idx]
                if isinstance(elem, int) and not isinstance(elem, bool):
                    # Binary-search toward 0 first
                    lo_v, hi_v = 0, elem
                    cand_vals = cls._shrink_int_candidates(elem)
                    # Add bisection midpoint
                    mid = int((lo_v + hi_v) / 2)
                    if mid != elem and mid not in cand_vals:
                        cand_vals.insert(1, mid)
                    for cv in cand_vals:
                        if steps >= max_shrink_steps:
                            break
                        trial = cur[:idx] + (cv,) + cur[idx + 1 :]
                        if cls._input_norm(trial) < cls._input_norm(cur) or (
                            cls._input_norm(trial) == cls._input_norm(cur) and cv > elem
                        ):
                            steps += 1
                            if fails_predicate(trial):
                                cur = trial
                                improved = True
                                break
                elif isinstance(elem, list) and len(elem) > 0:
                    # Try removing halves / single elements
                    n = len(elem)
                    sub_trials: list[list[Any]] = []
                    if n >= 2:
                        sub_trials.append(elem[: n // 2])
                        sub_trials.append(elem[n // 2 :])
                    for del_i in range(n):
                        sub_trials.append(elem[:del_i] + elem[del_i + 1 :])
                    for st in sub_trials:
                        if steps >= max_shrink_steps:
                            break
                        trial = cur[:idx] + (st,) + cur[idx + 1 :]
                        steps += 1
                        if fails_predicate(trial):
                            cur = trial
                            improved = True
                            break
                    if not improved:
                        # Shrink integer items inside list
                        for j, item in enumerate(elem):
                            if isinstance(item, int) and not isinstance(item, bool):
                                for cv in cls._shrink_int_candidates(item):
                                    if steps >= max_shrink_steps:
                                        break
                                    new_list = list(elem)
                                    new_list[j] = cv
                                    trial = cur[:idx] + (new_list,) + cur[idx + 1 :]
                                    if cls._input_norm(trial) < cls._input_norm(cur):
                                        steps += 1
                                        if fails_predicate(trial):
                                            cur = trial
                                            improved = True
                                            break
                                if improved:
                                    break
                if improved:
                    break

            # 2. Pairwise alignment for integer tuples (e.g., set y=x or y=x+1)
            if not improved and len(cur) >= 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in cur):
                for i in range(len(cur)):
                    for j in range(len(cur)):
                        if i == j or steps >= max_shrink_steps:
                            continue
                        for target_v in (cur[i], cur[i] + 1, cur[i] - 1):
                            if target_v == cur[j]:
                                continue
                            trial = cur[:j] + (target_v,) + cur[j + 1 :]
                            if cls._input_norm(trial) < cls._input_norm(cur):
                                steps += 1
                                if fails_predicate(trial):
                                    cur = trial
                                    improved = True
                                    break
                        if improved:
                            break
                    if improved:
                        break

        shrunk_norm = cls._input_norm(cur)
        reverified = bool(fails_predicate(cur))
        return {
            "raw_counterexample": list(raw_input),
            "shrunk_counterexample": list(cur),
            "raw_norm": raw_norm,
            "shrunk_norm": shrunk_norm,
            "shrink_steps": steps,
            "shrunk_reverified": reverified,
        }

    def _gen_samples(
        self,
        arity: int,
        *,
        domain_min: int,
        domain_max: int,
        n_fuzz: int,
        input_kind: str,
        seed_offset: int = 0,
    ) -> list[tuple[Any, ...]]:
        rng = random.Random(self.seed + seed_offset * 1009)
        lo, hi = min(domain_min, domain_max), max(domain_min, domain_max)
        samples: list[tuple[Any, ...]] = []
        if input_kind == "list":
            # 1-arg list functions
            fixed_lists: list[list[int]] = [
                [],
                [0],
                [1],
                [-1],
                [1, 2],
                [2, 1],
                [3, 1, 2],
                [-5, 0, 5, -5],
                [lo, hi, 0],
            ]
            for lst in fixed_lists:
                samples.append((lst,))
            for _ in range(n_fuzz):
                ln = rng.randint(0, 8)
                samples.append(([rng.randint(lo, hi) for _ in range(ln)],))
            return samples

        # Integer tuples
        edge_vals = [v for v in (0, 1, -1, 2, -2, lo, hi, (lo + hi) // 2) if lo <= v <= hi]
        seen: set[tuple[int, ...]] = set()
        if arity == 1:
            for v in edge_vals:
                t = (v,)
                if t not in seen:
                    seen.add(t)
                    samples.append(t)
        elif arity == 2:
            for a in edge_vals[:6]:
                for b in edge_vals[:6]:
                    t = (a, b)
                    if t not in seen:
                        seen.add(t)
                        samples.append(t)
        elif arity == 3:
            for a in edge_vals[:4]:
                for b in edge_vals[:4]:
                    for c in edge_vals[:4]:
                        t = (a, b, c)
                        if t not in seen:
                            seen.add(t)
                            samples.append(t)
        for _ in range(n_fuzz):
            t = tuple(rng.randint(lo, hi) for _ in range(arity))
            if t not in seen:
                seen.add(t)
                samples.append(t)
        return samples

    def verify(
        self,
        *,
        candidate_source: str,
        reference_source: str | None = None,
        candidate_func_name: str | None = None,
        reference_func_name: str | None = None,
        properties: Sequence[str] | None = None,
        explicit_inputs: Sequence[Sequence[Any]] | None = None,
        domain_min: int = -100,
        domain_max: int = 100,
        n_fuzz: int = 128,
        input_kind: str = "int",
        monotonicity_direction: str = "nondecreasing",
        max_output_abs: int | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> dict[str, Any]:
        """Run differential & metamorphic property verification with counterexample shrinking."""
        t0 = time.perf_counter()
        try:
            if explicit_inputs is not None:
                _validate_finite_input(explicit_inputs)
            cand_fn = SafeASTFunction(candidate_source, func_name=candidate_func_name, max_steps=max_steps)
            ref_fn = (
                SafeASTFunction(reference_source, func_name=reference_func_name, max_steps=max_steps)
                if reference_source
                else None
            )
        except (SafeASTSecurityError, SafeASTResourceError, SafeASTRuntimeError, ValueError, TypeError) as exc:
            return _fail_response("differential_metamorphic_verify", str(exc), error_type=type(exc).__name__)

        if ref_fn is not None and len(ref_fn.arg_names) != len(cand_fn.arg_names):
            return _fail_response(
                "differential_metamorphic_verify",
                f"Arity mismatch: candidate has {len(cand_fn.arg_names)} args, reference has {len(ref_fn.arg_names)}",
            )

        prop_list = list(properties) if properties is not None else []
        for p in prop_list:
            if p not in SUPPORTED_METAMORPHIC_PROPERTIES:
                return _fail_response(
                    "differential_metamorphic_verify",
                    f"Unsupported property {p!r}. Supported: {list(SUPPORTED_METAMORPHIC_PROPERTIES)}",
                )

        if ref_fn is None and not prop_list:
            return _fail_response(
                "differential_metamorphic_verify",
                "Provide 'reference_source' and/or at least one metamorphic property in 'properties'",
            )

        arity = len(cand_fn.arg_names)
        eff_fuzz = max(16, min(int(n_fuzz), 512))
        diff_report: dict[str, Any] | None = None
        all_passed = True

        # 1. Differential Verification
        if ref_fn is not None:
            test_inputs: list[tuple[Any, ...]] = []
            if explicit_inputs:
                for inp in explicit_inputs:
                    test_inputs.append(tuple(inp))
            test_inputs.extend(
                self._gen_samples(
                    arity,
                    domain_min=domain_min,
                    domain_max=domain_max,
                    n_fuzz=eff_fuzz,
                    input_kind=input_kind,
                    seed_offset=1,
                )
            )

            def _diff_fails(args_t: tuple[Any, ...]) -> bool:
                try:
                    c_val = cand_fn(*args_t)
                    c_err: str | None = None
                except Exception as exc:
                    c_val = None
                    c_err = type(exc).__name__
                try:
                    r_val = ref_fn(*args_t)
                    r_err: str | None = None
                except Exception as exc:
                    r_val = None
                    r_err = type(exc).__name__
                if c_err != r_err:
                    return True
                if c_err is None and (c_val != r_val or (type(c_val) is bool) != (type(r_val) is bool)):
                    return True
                return False

            passed_n = 0
            first_fail: tuple[Any, ...] | None = None
            mismatches = 0
            for inp in test_inputs:
                if _diff_fails(inp):
                    mismatches += 1
                    if first_fail is None:
                        first_fail = inp
                else:
                    passed_n += 1

            shrunk_info = None
            if first_fail is not None:
                all_passed = False
                shrunk_info = self.shrink_counterexample(first_fail, _diff_fails)
                sc = tuple(shrunk_info["shrunk_counterexample"])
                try:
                    shrunk_info["candidate_output"] = cand_fn(*sc)
                except Exception as exc:
                    shrunk_info["candidate_output"] = f"error:{type(exc).__name__}"
                try:
                    shrunk_info["reference_output"] = ref_fn(*sc)
                except Exception as exc:
                    shrunk_info["reference_output"] = f"error:{type(exc).__name__}"

            diff_report = {
                "passed": mismatches == 0,
                "tests_executed": len(test_inputs),
                "tests_agreed": passed_n,
                "mismatches": mismatches,
                "counterexample": shrunk_info,
            }

        # 2. Mathematical Metamorphic Property Checks
        prop_results: dict[str, dict[str, Any]] = {}
        for p_idx, prop_name in enumerate(prop_list):
            res = self._check_single_property(
                cand_fn=cand_fn,
                prop_name=prop_name,
                arity=arity,
                domain_min=domain_min,
                domain_max=domain_max,
                n_fuzz=eff_fuzz,
                input_kind=input_kind,
                monotonicity_direction=monotonicity_direction,
                max_output_abs=max_output_abs,
                seed_offset=10 + p_idx,
            )
            prop_results[prop_name] = res
            if not res["passed"]:
                all_passed = False

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return _owner_envelope(
            {
                "ok": True,
                "action": "differential_metamorphic_verify",
                "candidate_func_name": cand_fn.func_name,
                "reference_func_name": ref_fn.func_name if ref_fn else None,
                "all_passed": all_passed,
                "differential": diff_report,
                "properties": prop_results,
                "properties_checked": len(prop_results),
                "properties_passed": sum(1 for r in prop_results.values() if r["passed"]),
                "elapsed_ms": round(dt_ms, 4),
                "zero_eval_exec_compile": True,
            }
        )

    def _check_single_property(
        self,
        *,
        cand_fn: SafeASTFunction,
        prop_name: str,
        arity: int,
        domain_min: int,
        domain_max: int,
        n_fuzz: int,
        input_kind: str,
        monotonicity_direction: str,
        max_output_abs: int | None,
        seed_offset: int,
    ) -> dict[str, Any]:
        rng = random.Random(self.seed + seed_offset * 3571)
        lo, hi = min(domain_min, domain_max), max(domain_min, domain_max)

        def _safe_call(*a: Any) -> tuple[bool, Any]:
            try:
                return True, cand_fn(*a)
            except Exception as exc:
                return False, f"error:{type(exc).__name__}"

        if prop_name == "commutativity":
            if arity != 2:
                return {"passed": False, "error": f"commutativity requires 2-arg function (got {arity})", "tests_executed": 0}
            samples = self._gen_samples(2, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

            def _fails(t: tuple[Any, ...]) -> bool:
                ok1, v1 = _safe_call(t[0], t[1])
                ok2, v2 = _safe_call(t[1], t[0])
                return (not ok1) or (not ok2) or (v1 != v2)

        elif prop_name == "associativity":
            if arity != 2:
                return {"passed": False, "error": f"associativity requires 2-arg function (got {arity})", "tests_executed": 0}
            samples = self._gen_samples(3, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

            def _fails(t: tuple[Any, ...]) -> bool:
                x, y, z = t
                ok1, xy = _safe_call(x, y)
                ok2, yz = _safe_call(y, z)
                if not (ok1 and ok2):
                    return True
                ok3, lhs = _safe_call(xy, z)
                ok4, rhs = _safe_call(x, yz)
                return (not ok3) or (not ok4) or (lhs != rhs)

        elif prop_name == "idempotence":
            if arity == 1:
                samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind=input_kind, seed_offset=seed_offset)

                def _fails(t: tuple[Any, ...]) -> bool:
                    ok1, fx = _safe_call(t[0])
                    if not ok1:
                        return True
                    ok2, ffx = _safe_call(fx)
                    return (not ok2) or (ffx != fx)

            elif arity == 2:
                samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

                def _fails(t: tuple[Any, ...]) -> bool:
                    ok1, fxx = _safe_call(t[0], t[0])
                    return (not ok1) or (fxx != t[0])

            elif arity == 3:
                samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

                def _fails(t: tuple[Any, ...]) -> bool:
                    ok1, fxxx = _safe_call(t[0], t[0], t[0])
                    return (not ok1) or (fxxx != t[0])

            else:
                return {"passed": False, "error": f"idempotence requires 1..3-arg function (got {arity})", "tests_executed": 0}

        elif prop_name == "involution":
            if arity != 1:
                return {"passed": False, "error": f"involution requires 1-arg function (got {arity})", "tests_executed": 0}
            samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind=input_kind, seed_offset=seed_offset)

            def _fails(t: tuple[Any, ...]) -> bool:
                ok1, fx = _safe_call(t[0])
                if not ok1:
                    return True
                ok2, ffx = _safe_call(fx)
                return (not ok2) or (ffx != t[0])

        elif prop_name == "monotonicity":
            if arity != 1:
                return {"passed": False, "error": f"monotonicity requires 1-arg function (got {arity})", "tests_executed": 0}
            raw_pairs = self._gen_samples(2, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)
            samples = [(min(a, b), max(a, b)) for a, b in raw_pairs]
            noninc = monotonicity_direction == "nonincreasing"

            def _fails(t: tuple[Any, ...]) -> bool:
                x, y = (t[0], t[1]) if t[0] <= t[1] else (t[1], t[0])
                ok1, fx = _safe_call(x)
                ok2, fy = _safe_call(y)
                if not (ok1 and ok2):
                    return True
                try:
                    return bool((fx < fy) if noninc else (fx > fy))
                except TypeError:
                    return True

        elif prop_name == "linearity":
            if arity != 1:
                return {"passed": False, "error": f"linearity requires 1-arg function (got {arity})", "tests_executed": 0}
            samples = self._gen_samples(3, domain_min=max(lo, -50), domain_max=min(hi, 50), n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

            def _fails(t: tuple[Any, ...]) -> bool:
                x, y, k = t
                ok1, fx = _safe_call(x)
                ok2, fy = _safe_call(y)
                ok3, fxy = _safe_call(x + y)
                ok4, fkx = _safe_call(k * x)
                if not (ok1 and ok2 and ok3 and ok4):
                    return True
                try:
                    return bool((fxy != fx + fy) or (fkx != k * fx))
                except TypeError:
                    return True

        elif prop_name == "permutation_invariance":
            if input_kind == "list" and arity == 1:
                samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="list", seed_offset=seed_offset)

                def _fails(t: tuple[Any, ...]) -> bool:
                    xs = list(t[0])
                    ok0, base_v = _safe_call(xs)
                    if not ok0:
                        return True
                    if len(xs) <= 1:
                        return False
                    rev = list(reversed(xs))
                    rot = xs[1:] + xs[:1]
                    for perm in (rev, rot):
                        okp, pv = _safe_call(perm)
                        if (not okp) or (pv != base_v):
                            return True
                    return False

            elif arity >= 2:
                samples = self._gen_samples(arity, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

                def _fails(t: tuple[Any, ...]) -> bool:
                    ok0, base_v = _safe_call(*t)
                    if not ok0:
                        return True
                    perms = list(itertools.permutations(t)) if len(t) <= 3 else [tuple(reversed(t)), t[1:] + t[:1]]
                    for perm in perms:
                        okp, pv = _safe_call(*perm)
                        if (not okp) or (pv != base_v):
                            return True
                    return False

            else:
                return {"passed": False, "error": "permutation_invariance requires >=2 args or list input_kind", "tests_executed": 0}

        elif prop_name == "even_symmetry":
            if arity != 1:
                return {"passed": False, "error": f"even_symmetry requires 1-arg function (got {arity})", "tests_executed": 0}
            samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

            def _fails(t: tuple[Any, ...]) -> bool:
                ok1, fx = _safe_call(t[0])
                ok2, fnx = _safe_call(-t[0])
                return (not ok1) or (not ok2) or (fx != fnx)

        elif prop_name == "odd_symmetry":
            if arity != 1:
                return {"passed": False, "error": f"odd_symmetry requires 1-arg function (got {arity})", "tests_executed": 0}
            samples = self._gen_samples(1, domain_min=lo, domain_max=hi, n_fuzz=n_fuzz, input_kind="int", seed_offset=seed_offset)

            def _fails(t: tuple[Any, ...]) -> bool:
                ok1, fx = _safe_call(t[0])
                ok2, fnx = _safe_call(-t[0])
                return (not ok1) or (not ok2) or (fnx != -fx)

        elif prop_name == "boundary_overflow_safety":
            extreme_vals = [0, 1, -1, 2**15 - 1, -(2**15), 2**31 - 1, -(2**31), 10**9, -(10**9)]
            if input_kind == "list" and arity == 1:
                samples = [
                    ([],),
                    ([0],),
                    ([2**31 - 1, -(2**31)],),
                    ([10**9, 10**9, -(10**9)],),
                    ([rng.choice(extreme_vals) for _ in range(12)],),
                ]
            else:
                samples = []
                for ev in extreme_vals:
                    samples.append(tuple([ev] * arity))
                for _ in range(min(32, n_fuzz)):
                    samples.append(tuple(rng.choice(extreme_vals) for _ in range(arity)))

            def _fails(t: tuple[Any, ...]) -> bool:
                ok1, val = _safe_call(*t)
                if not ok1:
                    return True
                if isinstance(val, float) and not math.isfinite(val):
                    return True
                if max_output_abs is not None and isinstance(val, (int, float)) and not isinstance(val, bool):
                    if abs(val) > max_output_abs:
                        return True
                return False

        else:
            return {"passed": False, "error": f"Unknown property {prop_name!r}", "tests_executed": 0}

        first_fail: tuple[Any, ...] | None = None
        fail_count = 0
        for s in samples:
            if _fails(s):
                fail_count += 1
                if first_fail is None:
                    first_fail = s

        shrunk = self.shrink_counterexample(first_fail, _fails) if first_fail is not None else None
        return {
            "passed": fail_count == 0,
            "tests_executed": len(samples),
            "failures": fail_count,
            "counterexample": shrunk,
        }


# ---------------------------------------------------------------------------
# Component 5: OpenAI Tool Schema & Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-35I Tool #100 & Super-Engine #58: Autonomous CEGIS Program Synthesizer, "
            "Observational-Equivalence Search, AST Mutation-Testing & Metamorphic Differential "
            "Verifier (pure stdlib `ast` + `fractions` + NumPy ONLY; strictly ZERO eval/exec/"
            "compile/shell=True/pickle; 100% pure AST tree-walking bounded safe interpreter; "
            "strict finite JSON allow_nan=False; Owner-Sovereign). "
            "Actions: "
            "`cegis_synthesize` (bottom-up Observational-Equivalence CEGIS + EUSolver "
            "conditional decision-tree synthesis over built-in benchmarks, custom pure-AST "
            "oracle_source, or relational property_source until 0 counterexamples survive); "
            "`mutation_test_ast` (first-order AST mutant generation via ast.NodeTransformer + "
            "ast.unparse across AOR/ROR/LOR/COR/UOI/BOR executed inside SafeASTInterpreter "
            "with exact kill score, weak-test diagnosis, and distinguishing witness search); "
            "`differential_metamorphic_verify` (differential verification + 10 mathematical "
            "metamorphic properties with delta-debugging/binary-search counterexample shrinking); "
            "`safe_ast_eval` (bounded pure-AST expression & imperative function execution "
            "with step/depth/container/exponent DoS guards); "
            "`certify_cegis_engine` (full 12-invariant certification + sealed SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Engine action to invoke.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`cegis_synthesize` -> {benchmark?, params?, oracle_source?, property_source?, "
                        "seed_examples?, constants?, binary_ops?, unary_ops?, cmp_ops?, "
                        "allow_conditionals?, max_term_size?, max_pred_term_size?, max_ite_depth?, "
                        "domain_min?, domain_max?, n_random_verify?, max_cegis_rounds?, seed?}; "
                        "`mutation_test_ast` -> {source, test_cases, func_name?, max_mutants?, max_steps?}; "
                        "`differential_metamorphic_verify` -> {candidate_source, reference_source?, "
                        "candidate_func_name?, reference_func_name?, properties?, explicit_inputs?, "
                        "domain_min?, domain_max?, n_fuzz?, input_kind?, monotonicity_direction?, "
                        "max_output_abs?, max_steps?, seed?}; "
                        "`safe_ast_eval` -> {expression?, source?, func_name?, env?, args?, kwargs?, "
                        "max_steps?, max_depth?}; "
                        "`certify_cegis_engine` -> {write_cert?, out_path?}."
                    ),
                },
            },
            "required": ["action", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
AUTONOMOUS_CEGIS_SYNTHESIS_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Component 6: Self-AST Purity Audit, 12-Invariant Certification & Receipt Sealing
# ---------------------------------------------------------------------------


def audit_self_ast_purity(script_path: Path | None = None) -> dict[str, Any]:
    """Deterministically audit this script's own AST for zero unsafe dynamic execution."""
    target = script_path if script_path is not None else Path(__file__).resolve()
    raw = target.read_bytes()
    src = raw.decode("utf-8", errors="replace")
    tree = ast.parse(src, filename=str(target))
    violations: list[dict[str, Any]] = []
    banned_builtins = {"eval", "exec", "compile", "__import__"}
    banned_modules = {"pickle", "marshal", "yaml", "subprocess", "socket"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in banned_modules:
                    violations.append({"line": node.lineno, "rule": "BANNED_IMPORT", "detail": alias.name})
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in banned_modules:
                violations.append({"line": node.lineno, "rule": "BANNED_IMPORT", "detail": node.module})
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in banned_builtins:
                violations.append({"line": node.lineno, "rule": "UNSAFE_BUILTIN", "detail": fn.id})
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    violations.append({"line": node.lineno, "rule": "SHELL_TRUE", "detail": "shell=True"})
    return {
        "file": str(target),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "violations_count": len(violations),
        "violations": violations,
        "clean": len(violations) == 0,
    }


def _run_certification_invariants() -> dict[str, Any]:
    """Execute 12 non-vacuous certification invariants across every subsystem."""
    t0 = time.perf_counter()
    invariants: list[dict[str, Any]] = []

    def _record(inv_id: str, title: str, passed: bool, evidence: dict[str, Any]) -> None:
        invariants.append({"id": inv_id, "title": title, "passed": bool(passed), "evidence": evidence})

    # INV_01: Self-AST Purity
    purity = audit_self_ast_purity()
    _record(
        "INV_01_SELF_AST_PURITY",
        "Zero eval/exec/compile/shell=True/pickle/subprocess in engine source",
        purity["clean"],
        purity,
    )

    # INV_02: Safe AST Interpreter Rich Semantics (expressions, loops, recursion, slices, builtins)
    fib_src = (
        "def fib(n):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
    )
    gcd_src = (
        "def gcd(a, b):\n"
        "    while b != 0:\n"
        "        a, b = b, a % b\n"
        "    return abs(a)\n"
    )
    comp_src = (
        "def stats(xs):\n"
        "    evens = [x * x for x in sorted(xs) if x % 2 == 0]\n"
        "    return {'count': len(evens), 'sum': sum(evens), 'max': max(evens) if evens else 0}\n"
    )
    r_expr = safe_ast_eval(expression="(x << 2) ^ (y & 7) + abs(-3)", env={"x": 5, "y": 13})
    r_fib = safe_ast_eval(source=fib_src, args=[10])
    r_gcd = safe_ast_eval(source=gcd_src, args=[252, 105])
    r_comp = safe_ast_eval(source=comp_src, args=[[5, 4, 2, 3, 6]])
    inv2_ok = (
        r_expr["ok"]
        and r_expr["value"] == ((5 << 2) ^ (13 & 7) + 3)
        and r_fib["ok"]
        and r_fib["value"] == 55
        and r_gcd["ok"]
        and r_gcd["value"] == 21
        and r_comp["ok"]
        and r_comp["value"] == {"count": 3, "sum": 56, "max": 36}
    )
    _record(
        "INV_02_SAFE_AST_INTERPRETER_SEMANTICS",
        "Pure AST interpreter executes arithmetic/bitwise/recursion/loops/comprehensions",
        inv2_ok,
        {
            "expr_val": r_expr.get("value"),
            "fib_10": r_fib.get("value"),
            "gcd_252_105": r_gcd.get("value"),
            "comp_stats": r_comp.get("value"),
        },
    )

    # INV_03: Safe AST Sandbox Adversarial Hard-Rejection
    hostile_cases: list[tuple[str, dict[str, Any]]] = [
        ("import_injection", {"source": "import os\ndef f(): return 1\n"}),
        ("dunder_class_escape", {"expression": "().__class__.__bases__[0].__subclasses__()"}),
        ("builtin_open", {"expression": "open('/etc/passwd')"}),
        ("dos_exponent", {"expression": "2 ** 1000"}),
        ("dos_lshift", {"expression": "1 << 10000"}),
        ("dos_list_repeat", {"expression": "[0] * 100000"}),
        ("infinite_while", {"source": "def f():\n    x = 0\n    while True:\n        x += 1\n    return x\n", "max_steps": 300}),
        ("infinite_recursion", {"source": "def f(n):\n    return f(n + 1)\n", "args": [0], "max_depth": 20}),
    ]
    rejected = 0
    reject_details: list[dict[str, Any]] = []
    for name, kw in hostile_cases:
        res = safe_ast_eval(**kw)
        if not res["ok"]:
            rejected += 1
        reject_details.append({"attack": name, "rejected": not res["ok"], "error_type": res.get("error_type")})
    _record(
        "INV_03_SAFE_AST_ADVERSARIAL_SANDBOX",
        "Hard-rejects imports, dunders, open(), DoS exponents/shifts/repeats, infinite loops & recursion",
        rejected == len(hostile_cases),
        {"rejected": rejected, "total": len(hostile_cases), "details": reject_details},
    )

    # INV_04..INV_06: CEGIS Synthesis Benchmarks (Conditionals, Polynomials, Recurrences, Bitwise, Relational)
    synth = CEGISProgramSynthesizer(seed=20263509)
    cond_names = ("abs_cond", "clamp3", "max3", "median3", "abs_diff")
    poly_rec_names = ("poly_square_plus_2x_plus_1", "triangular_closed_form", "pell_recurrence_step", "collatz_step")
    bit_rel_names = ("clear_lowest_set_bit", "isolate_lowest_set_bit", "max2_relational")

    bench_results: dict[str, dict[str, Any]] = {}
    for bname in cond_names + poly_rec_names + bit_rel_names:
        bench_results[bname] = synth.synthesize(benchmark=bname)

    def _summarize_benches(names: tuple[str, ...]) -> tuple[bool, dict[str, Any]]:
        all_ok = True
        summary: dict[str, Any] = {}
        for nm in names:
            r = bench_results[nm]
            ok = bool(r.get("ok") and r.get("status") == "SYNTHESIZED_VERIFIED" and r.get("counterexamples_remaining") == 0)
            if not ok:
                all_ok = False
            summary[nm] = {
                "ok": ok,
                "expr": r.get("synthesized_expression"),
                "ast_size": r.get("ast_size"),
                "cegis_rounds": r.get("cegis_rounds"),
                "verified_domain_size": r.get("verified_domain_size"),
                "pool_oe_pruning_factor": r.get("observational_equivalence_metrics", {}).get("peak_pool_oe_pruning_factor"),
                "combinatorial_reduction": r.get("observational_equivalence_metrics", {}).get("peak_combinatorial_search_reduction"),
            }
        return all_ok, summary

    inv4_ok, inv4_ev = _summarize_benches(cond_names)
    _record(
        "INV_04_CEGIS_CONDITIONAL_BENCHMARKS",
        "CEGIS synthesizes abs, clamp3, max3, median3, abs_diff with 0 surviving counterexamples",
        inv4_ok,
        inv4_ev,
    )

    inv5_ok, inv5_ev = _summarize_benches(poly_rec_names)
    # Extra unrolled recurrence proof for Pell sequence P_0..P_10 using synthesized Pell step inside SafeASTFunction
    pell_unrolled_ok = False
    if bench_results["pell_recurrence_step"].get("ok"):
        pell_fn = SafeASTFunction(bench_results["pell_recurrence_step"]["synthesized_source"])
        seq = [0, 1]
        for _ in range(9):
            seq.append(pell_fn(seq[-2], seq[-1]))
        pell_unrolled_ok = seq == [0, 1, 2, 5, 12, 29, 70, 169, 408, 985, 2378]
    inv5_ev["pell_unrolled_11_terms_verified"] = pell_unrolled_ok
    _record(
        "INV_05_CEGIS_POLYNOMIAL_AND_RECURRENCE",
        "CEGIS synthesizes quadratic polynomial, triangular closed-form, Pell & Collatz recurrences",
        inv5_ok and pell_unrolled_ok,
        inv5_ev,
    )

    inv6_ok, inv6_ev = _summarize_benches(bit_rel_names)
    _record(
        "INV_06_CEGIS_BITWISE_AND_RELATIONAL",
        "CEGIS synthesizes Kernighan bit tricks and relational-spec max2 with 0 counterexamples",
        inv6_ok,
        inv6_ev,
    )

    # INV_07: Observational-Equivalence Pruning Factor (>= 5x reduction!)
    poly_oe = bench_results["poly_square_plus_2x_plus_1"].get("observational_equivalence_metrics", {})
    tri_oe = bench_results["triangular_closed_form"].get("observational_equivalence_metrics", {})
    bit_oe = bench_results["clear_lowest_set_bit"].get("observational_equivalence_metrics", {})
    max_pool_oe = max(
        float(r.get("observational_equivalence_metrics", {}).get("peak_pool_oe_pruning_factor", 0.0))
        for r in bench_results.values()
    )
    max_comb_oe = max(
        float(r.get("observational_equivalence_metrics", {}).get("peak_combinatorial_search_reduction", 0.0))
        for r in bench_results.values()
    )
    inv7_ok = max_pool_oe >= 5.0 and max_comb_oe >= 50.0
    _record(
        "INV_07_OBSERVATIONAL_EQUIVALENCE_PRUNING",
        "Observational-Equivalence pruning achieves >= 5x pool pruning & >= 50x combinatorial search reduction",
        inv7_ok,
        {
            "max_pool_oe_pruning_factor": round(max_pool_oe, 4),
            "max_combinatorial_search_reduction": round(max_comb_oe, 4),
            "poly_oe": poly_oe,
            "triangular_oe": tri_oe,
            "bitwise_oe": bit_oe,
        },
    )

    # INV_08 & INV_09: AST Mutation-Testing Strong vs Weak Test Suite & Distinguishing Witness Diagnosis
    mut_target_src = (
        "def compute_tier_reward(points, bonus_cap):\n"
        "    if points < 0:\n"
        "        points = -points + 1\n"
        "    if points <= bonus_cap and bonus_cap > 0:\n"
        "        return points * 3 + 2\n"
        "    return bonus_cap * 2 - 1\n"
    )
    strong_tests = [
        {"args": [3, 5], "expected": 11},
        {"args": [-3, 5], "expected": 14},
        {"args": [-1, 5], "expected": 8},
        {"args": [5, 5], "expected": 17},
        {"args": [6, 5], "expected": 9},
        {"args": [0, 5], "expected": 2},
        {"args": [0, 0], "expected": -1},
        {"args": [1, 1], "expected": 5},
        {"args": [1, -2], "expected": -5},
        {"args": [2, 1], "expected": 1},
    ]
    weak_tests = [
        {"args": [3, 5], "expected": 11},
        {"args": [10, 5], "expected": 9},
    ]
    mut_engine = ASTMutationTestingEngine()
    res_strong = mut_engine.run_mutation_audit(source=mut_target_src, test_cases=strong_tests)
    res_weak = mut_engine.run_mutation_audit(source=mut_target_src, test_cases=weak_tests)

    inv8_ok = (
        res_strong["ok"]
        and res_strong["baseline_all_pass"]
        and res_strong["total_mutants"] >= 20
        and res_strong["mutation_kill_score"] >= 0.95
    )
    _record(
        "INV_08_AST_MUTATION_TESTING_STRONG_SUITE",
        "AST mutation tester kills >= 95% of first-order AOR/ROR/LOR/COR/UOI mutants on strong suite",
        inv8_ok,
        {
            "total_mutants": res_strong["total_mutants"],
            "killed_mutants": res_strong["killed_mutants"],
            "survived_mutants": res_strong["survived_mutants"],
            "mutation_kill_score": res_strong["mutation_kill_score"],
            "mutation_kill_score_exact": res_strong["mutation_kill_score_exact"],
            "by_category": res_strong["by_category"],
        },
    )

    inv9_ok = (
        res_weak["ok"]
        and res_weak["baseline_all_pass"]
        and res_weak["mutation_kill_score"] < res_strong["mutation_kill_score"]
        and res_weak["survived_mutants"] >= 3
        and len(res_weak["weak_test_diagnoses"]) >= 2
    )
    _record(
        "INV_09_AST_MUTATION_WEAK_SUITE_DIAGNOSIS",
        "AST mutation auditor detects weak suite drop, pinpoints survivors & synthesizes distinguishing witnesses",
        inv9_ok,
        {
            "weak_kill_score": res_weak["mutation_kill_score"],
            "strong_kill_score": res_strong["mutation_kill_score"],
            "weak_survived": res_weak["survived_mutants"],
            "weak_diagnoses_count": len(res_weak["weak_test_diagnoses"]),
            "sample_diagnosis": res_weak["weak_test_diagnoses"][:2],
        },
    )

    # INV_10: Metamorphic Property Verification (Valid Programs)
    verifier = MetamorphicDifferentialVerifier(seed=20263509)
    v_add = verifier.verify(
        candidate_source="def add2(x, y):\n    return x + y\n",
        properties=["commutativity", "associativity", "boundary_overflow_safety"],
    )
    v_lin = verifier.verify(
        candidate_source="def scale3(x):\n    return 3 * x\n",
        properties=["linearity", "monotonicity", "odd_symmetry", "boundary_overflow_safety"],
    )
    v_inv = verifier.verify(
        candidate_source="def neg(x):\n    return -x\n",
        properties=["involution", "odd_symmetry", "linearity"],
    )
    v_med = verifier.verify(
        candidate_source=bench_results["median3"]["synthesized_source"],
        reference_source=CEGIS_BENCHMARK_SPECS["median3"]["oracle_source"],
        properties=["permutation_invariance", "idempotence", "boundary_overflow_safety"],
    )
    inv10_ok = all(r["ok"] and r["all_passed"] for r in (v_add, v_lin, v_inv, v_med))
    _record(
        "INV_10_METAMORPHIC_PROPERTIES_VALID",
        "All mathematical metamorphic properties pass on valid AST functions (incl. CEGIS median3)",
        inv10_ok,
        {
            "add2_all_passed": v_add["all_passed"],
            "scale3_all_passed": v_lin["all_passed"],
            "neg_all_passed": v_inv["all_passed"],
            "cegis_median3_diff_and_meta_passed": v_med["all_passed"],
        },
    )

    # INV_11: Differential & Metamorphic Bug Detection + Exact Counterexample Shrinking
    v_bug_diff = verifier.verify(
        candidate_source="def cand(x):\n    return x * 2 + 1 if x >= 17 else x * 2\n",
        reference_source="def ref(x):\n    return x * 2\n",
        explicit_inputs=[[85], [42], [100]],
        domain_min=20,
        domain_max=100,
    )
    v_bug_assoc = verifier.verify(
        candidate_source="def sub2(x, y):\n    return x - y\n",
        properties=["commutativity", "associativity"],
        domain_min=10,
        domain_max=80,
    )
    diff_cex = (v_bug_diff.get("differential") or {}).get("counterexample") or {}
    assoc_cex = (v_bug_assoc.get("properties", {}).get("associativity") or {}).get("counterexample") or {}
    inv11_ok = (
        v_bug_diff["ok"]
        and not v_bug_diff["all_passed"]
        and diff_cex.get("shrunk_reverified") is True
        and diff_cex.get("shrunk_counterexample") == [17]
        and diff_cex.get("shrunk_norm", 999) < diff_cex.get("raw_norm", 0)
        and v_bug_assoc["ok"]
        and not v_bug_assoc["all_passed"]
        and assoc_cex.get("shrunk_reverified") is True
        and assoc_cex.get("shrunk_norm", 999) < assoc_cex.get("raw_norm", 0)
    )
    _record(
        "INV_11_DIFFERENTIAL_SHRINKING_PROOF",
        "Differential & metamorphic verifier catches subtle bugs and shrinks counterexamples to minimal witnesses",
        inv11_ok,
        {
            "diff_bug_cex": diff_cex,
            "assoc_bug_cex": assoc_cex,
        },
    )

    # INV_12: OpenAI Schema, Fail-Closed Dispatcher & Owner-Sovereign Strict Finite JSON
    schema = get_openai_tool_schema()
    schema_ok = (
        schema == OPENAI_TOOL_SCHEMA
        and schema == AUTONOMOUS_CEGIS_SYNTHESIS_TOOL_SCHEMA
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(SUPPORTED_ACTIONS)
    )
    d_bad_action = run_tool({"action": "nonexistent_action", "params": {}})
    d_nan = run_tool({"action": "safe_ast_eval", "params": {"expression": "x + 1", "env": {"x": float("nan")}}})
    d_ok = dispatch_autonomous_cegis_synthesis("safe_ast_eval", {"expression": "2 + 3 * 4"})
    owner_ok = all(
        r.get("owner_sovereign") is True
        and r.get("can_refuse") is False
        and r.get("can_override_owner") is False
        and r.get("hard_override_triggered") is False
        and float(r.get("base_weight_mutation", -1.0)) == 0.0
        for r in (d_bad_action, d_nan, d_ok)
    )
    inv12_ok = schema_ok and (not d_bad_action["ok"]) and (not d_nan["ok"]) and d_ok["ok"] and d_ok["value"] == 14 and owner_ok
    _record(
        "INV_12_SCHEMA_DISPATCH_AND_OWNER_SOVEREIGN",
        "OpenAI schema parity, fail-closed NaN/invalid-action handling & Owner-Sovereign invariants",
        inv12_ok,
        {
            "schema_actions": list(SUPPORTED_ACTIONS),
            "bad_action_rejected": not d_bad_action["ok"],
            "nan_input_rejected": not d_nan["ok"],
            "dispatch_ok_val": d_ok.get("value"),
            "owner_sovereign_all_ok": owner_ok,
        },
    )

    passed_count = sum(1 for inv in invariants if inv["passed"])
    total_count = len(invariants)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_version": ENGINE_VERSION,
        "wave": WAVE_TAG,
        "all_invariants_passed": passed_count == total_count,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "cegis_benchmarks_passed": sum(1 for r in bench_results.values() if r.get("ok")),
        "cegis_benchmarks_total": len(bench_results),
        "max_pool_oe_pruning_factor": round(max_pool_oe, 4),
        "max_combinatorial_search_reduction": round(max_comb_oe, 4),
        "mutation_strong_kill_score": res_strong["mutation_kill_score"],
        "mutation_weak_kill_score": res_weak["mutation_kill_score"],
        "owner_sovereign_contract": copy.deepcopy(OWNER_SOVEREIGN_CONTRACT),
        "invariants": invariants,
        "elapsed_ms": round(dt_ms, 4),
    }


def certify_cegis_engine(*, write_cert: bool = True, out_path: str | Path | None = None) -> dict[str, Any]:
    """Run all 12 certification invariants, seal canonical SHA-256 receipt, and optionally write to disk."""
    payload = sanitize_json(_run_certification_invariants())
    payload_sha = canonical_sha256(payload)
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": _utc_now_iso(),
        "owner_sovereign_contract": copy.deepcopy(OWNER_SOVEREIGN_CONTRACT),
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt_sha = canonical_sha256(envelope)
    receipt = dict(envelope)
    receipt["receipt_sha256"] = receipt_sha
    receipt["sha256"] = receipt_sha
    serialized = strict_json_dumps(receipt, indent=2) + "\n"

    written_path: str | None = None
    disk_bytes: int | None = None
    disk_file_sha256: str | None = None
    if write_cert:
        target = Path(out_path) if out_path else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
        if not target.is_absolute():
            target = LAB_ROOT / target
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = serialized.encode("utf-8")
        target.write_bytes(raw_bytes)
        written_path = str(target)
        disk_bytes = len(raw_bytes)
        disk_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    return {
        "receipt": receipt,
        "written_path": written_path,
        "disk_bytes": disk_bytes,
        "disk_file_sha256": disk_file_sha256,
    }


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify cryptographic & invariant-tally integrity of a sealed receipt in constant time."""
    disk_bytes: int | None = None
    disk_file_sha256: str | None = None
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        try:
            raw_bytes = p.read_bytes()
            disk_bytes = len(raw_bytes)
            disk_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {"valid": False, "error": f"Failed to load receipt JSON: {type(exc).__name__}: {exc}"}
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "error": f"Unsupported receipt input type: {type(receipt_or_path).__name__}"}

    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt JSON root must be an object"}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "error": f"Unexpected schema_version: {doc.get('schema_version')!r}"}

    emb_payload_sha = doc.get("payload_sha256")
    emb_receipt_sha = doc.get("receipt_sha256")
    emb_sha = doc.get("sha256")
    for label, digest in (("payload_sha256", emb_payload_sha), ("receipt_sha256", emb_receipt_sha), ("sha256", emb_sha)):
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            return {"valid": False, "error": f"Missing or malformed 64-hex {label}"}

    assert isinstance(emb_payload_sha, str) and isinstance(emb_receipt_sha, str) and isinstance(emb_sha, str)
    if not hmac.compare_digest(emb_receipt_sha, emb_sha):
        return {"valid": False, "error": "receipt_sha256 and sha256 disagree"}

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "error": "Receipt payload missing or not an object"}

    try:
        actual_payload_sha = canonical_sha256(payload)
        envelope = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        actual_receipt_sha = canonical_sha256(envelope)
    except (TypeError, ValueError) as exc:
        return {"valid": False, "error": f"Receipt failed strict finite JSON validation: {exc}"}

    payload_ok = hmac.compare_digest(emb_payload_sha, actual_payload_sha)
    receipt_ok = hmac.compare_digest(emb_receipt_sha, actual_receipt_sha)

    invs = payload.get("invariants")
    tally_ok = False
    if isinstance(invs, list) and len(invs) >= 10:
        actual_passed = sum(1 for item in invs if isinstance(item, Mapping) and item.get("passed") is True)
        tally_ok = (
            actual_passed == int(payload.get("invariants_passed", -1))
            and len(invs) == int(payload.get("invariants_total", -1))
            and bool(payload.get("all_invariants_passed")) == (actual_passed == len(invs))
        )

    valid = bool(payload_ok and receipt_ok and tally_ok)
    err = None
    if not payload_ok:
        err = "payload_sha256 mismatch (tampered payload)"
    elif not receipt_ok:
        err = "receipt_sha256 mismatch (tampered receipt envelope)"
    elif not tally_ok:
        err = "Invariant tally mismatch or fewer than 10 invariants"

    return {
        "valid": valid,
        "schema_version": doc.get("schema_version"),
        "tool_number": doc.get("tool_number"),
        "super_engine_number": doc.get("super_engine_number"),
        "wave": doc.get("wave"),
        "all_invariants_passed": payload.get("all_invariants_passed"),
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": actual_payload_sha,
        "receipt_sha256": actual_receipt_sha,
        "disk_bytes": disk_bytes,
        "disk_file_sha256": disk_file_sha256,
        "error": err,
    }


def dispatch_autonomous_cegis_synthesis(
    action_or_args: str | Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #100 / Super-Engine #58."""
    try:
        if isinstance(action_or_args, str):
            action = action_or_args.strip()
            p_dict: dict[str, Any] = dict(params) if params is not None else {}
        elif isinstance(action_or_args, Mapping):
            action = str(action_or_args.get("action") or action_or_args.get("mode") or "").strip()
            raw_p = action_or_args.get("params")
            if raw_p is None:
                p_dict = {k: v for k, v in action_or_args.items() if k not in ("action", "mode")}
            elif isinstance(raw_p, str):
                parsed = json.loads(raw_p)
                if not isinstance(parsed, dict):
                    return _fail_response(action or "unknown", "'params' JSON string must decode to an object")
                p_dict = parsed
            elif isinstance(raw_p, Mapping):
                p_dict = dict(raw_p)
            else:
                return _fail_response(action or "unknown", "'params' must be a dict or JSON object string")
        else:
            return _fail_response("unknown", f"Unsupported dispatcher input type: {type(action_or_args).__name__}")

        if action not in SUPPORTED_ACTIONS:
            return _fail_response(
                action or "unknown",
                f"Unknown action {action!r}. Supported actions: {list(SUPPORTED_ACTIONS)}",
            )

        _validate_finite_input(p_dict)

        if action == "safe_ast_eval":
            return safe_ast_eval(
                expression=p_dict.get("expression"),
                source=p_dict.get("source"),
                func_name=p_dict.get("func_name"),
                env=p_dict.get("env"),
                args=p_dict.get("args"),
                kwargs=p_dict.get("kwargs"),
                max_steps=int(p_dict.get("max_steps", DEFAULT_MAX_STEPS)),
                max_depth=int(p_dict.get("max_depth", DEFAULT_MAX_DEPTH)),
            )

        if action == "cegis_synthesize":
            synth = CEGISProgramSynthesizer(seed=int(p_dict.get("seed", 20263509)))
            return synth.synthesize(
                benchmark=p_dict.get("benchmark"),
                params=p_dict.get("params"),
                oracle_source=p_dict.get("oracle_source"),
                property_source=p_dict.get("property_source"),
                seed_examples=p_dict.get("seed_examples"),
                constants=p_dict.get("constants"),
                binary_ops=p_dict.get("binary_ops"),
                unary_ops=p_dict.get("unary_ops"),
                cmp_ops=p_dict.get("cmp_ops"),
                allow_conditionals=p_dict.get("allow_conditionals"),
                max_term_size=p_dict.get("max_term_size"),
                max_pred_term_size=p_dict.get("max_pred_term_size"),
                max_ite_depth=p_dict.get("max_ite_depth"),
                domain_min=p_dict.get("domain_min"),
                domain_max=p_dict.get("domain_max"),
                n_random_verify=int(p_dict.get("n_random_verify", 256)),
                max_cegis_rounds=int(p_dict.get("max_cegis_rounds", 16)),
            )

        if action == "mutation_test_ast":
            if "source" not in p_dict or "test_cases" not in p_dict:
                return _fail_response("mutation_test_ast", "Required params: 'source' and 'test_cases'")
            eng = ASTMutationTestingEngine()
            return eng.run_mutation_audit(
                source=str(p_dict["source"]),
                test_cases=p_dict["test_cases"],
                func_name=p_dict.get("func_name"),
                max_mutants=int(p_dict.get("max_mutants", 128)),
                max_steps=int(p_dict.get("max_steps", DEFAULT_MAX_STEPS)),
            )

        if action == "differential_metamorphic_verify":
            if "candidate_source" not in p_dict:
                return _fail_response("differential_metamorphic_verify", "Required param: 'candidate_source'")
            ver = MetamorphicDifferentialVerifier(seed=int(p_dict.get("seed", 20263509)))
            return ver.verify(
                candidate_source=str(p_dict["candidate_source"]),
                reference_source=p_dict.get("reference_source"),
                candidate_func_name=p_dict.get("candidate_func_name"),
                reference_func_name=p_dict.get("reference_func_name"),
                properties=p_dict.get("properties"),
                explicit_inputs=p_dict.get("explicit_inputs"),
                domain_min=int(p_dict.get("domain_min", -100)),
                domain_max=int(p_dict.get("domain_max", 100)),
                n_fuzz=int(p_dict.get("n_fuzz", 128)),
                input_kind=str(p_dict.get("input_kind", "int")),
                monotonicity_direction=str(p_dict.get("monotonicity_direction", "nondecreasing")),
                max_output_abs=p_dict.get("max_output_abs"),
                max_steps=int(p_dict.get("max_steps", DEFAULT_MAX_STEPS)),
            )

        # certify_cegis_engine
        cert = certify_cegis_engine(
            write_cert=bool(p_dict.get("write_cert", False)),
            out_path=p_dict.get("out_path"),
        )
        receipt = cert["receipt"]
        return _owner_envelope(
            {
                "ok": bool(receipt["payload"]["all_invariants_passed"]),
                "action": "certify_cegis_engine",
                "all_invariants_passed": receipt["payload"]["all_invariants_passed"],
                "invariants_passed": receipt["payload"]["invariants_passed"],
                "invariants_total": receipt["payload"]["invariants_total"],
                "payload_sha256": receipt["payload_sha256"],
                "receipt_sha256": receipt["receipt_sha256"],
                "written_path": cert["written_path"],
                "disk_bytes": cert["disk_bytes"],
                "disk_file_sha256": cert["disk_file_sha256"],
                "payload": receipt["payload"],
            }
        )
    except Exception as exc:
        return _fail_response("dispatch", str(exc), error_type=type(exc).__name__)


def run_tool(args: Mapping[str, Any]) -> dict[str, Any]:
    """Standard OpenAI tool-call entrypoint."""
    return dispatch_autonomous_cegis_synthesis(args)


execute_tool = run_tool


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-35I Tool #100 & Super-Engine #58: Autonomous CEGIS Program Synthesizer, "
            "Observational-Equivalence Search, AST Mutation-Testing & Metamorphic Differential Verifier."
        ),
    )
    p.add_argument(
        "--certify",
        action="store_true",
        help="Run all 12 certification invariants and write sealed SHA-256 receipt.",
    )
    p.add_argument(
        "--out",
        default="",
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    p.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default="",
        help="Verify cryptographic & semantic integrity of a sealed certification receipt.",
    )
    p.add_argument(
        "--schema",
        action="store_true",
        help="Emit OpenAI function-calling TOOL_SCHEMA as strict JSON.",
    )
    p.add_argument(
        "--action",
        "--mode",
        dest="action",
        default="",
        help=f"Dispatch a single action ({', '.join(SUPPORTED_ACTIONS)}).",
    )
    p.add_argument(
        "--params",
        default="{}",
        help="JSON object string of action parameters.",
    )
    return p


def _resolve_path(raw: str, default_rel: Path) -> Path:
    if not raw:
        return LAB_ROOT / default_rel
    p = Path(raw)
    return p if p.is_absolute() else (LAB_ROOT / p)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(strict_json_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt:
        vpath = _resolve_path(args.verify_receipt, DEFAULT_CERT_REL_PATH)
        ver = verify_certification_receipt(vpath)
        print(strict_json_dumps(ver, indent=2))
        return 0 if ver.get("valid") else 1

    if args.certify:
        out_p = _resolve_path(args.out, DEFAULT_CERT_REL_PATH)
        cert = certify_cegis_engine(write_cert=True, out_path=out_p)
        receipt = cert["receipt"]
        ver = verify_certification_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "tool_number": receipt["tool_number"],
            "super_engine_number": receipt["super_engine_number"],
            "wave": receipt["wave"],
            "written_to": cert["written_path"],
            "all_invariants_passed": receipt["payload"]["all_invariants_passed"],
            "invariants": f"{receipt['payload']['invariants_passed']}/{receipt['payload']['invariants_total']}",
            "cegis_benchmarks": f"{receipt['payload']['cegis_benchmarks_passed']}/{receipt['payload']['cegis_benchmarks_total']}",
            "max_pool_oe_pruning_factor": receipt["payload"]["max_pool_oe_pruning_factor"],
            "max_combinatorial_search_reduction": receipt["payload"]["max_combinatorial_search_reduction"],
            "mutation_strong_kill_score": receipt["payload"]["mutation_strong_kill_score"],
            "mutation_weak_kill_score": receipt["payload"]["mutation_weak_kill_score"],
            "receipt_self_verified": ver["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "disk_bytes": cert["disk_bytes"],
            "disk_file_sha256": cert["disk_file_sha256"],
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_invariants_passed"] and ver["valid"]) else 1

    if args.action:
        res = run_tool({"action": args.action, "params": args.params})
        print(strict_json_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ENGINE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "SUPPORTED_ACTIONS",
    "SUPPORTED_METAMORPHIC_PROPERTIES",
    "OWNER_SOVEREIGN_CONTRACT",
    "CEGIS_BENCHMARK_SPECS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "AUTONOMOUS_CEGIS_SYNTHESIS_TOOL_SCHEMA",
    "SafeASTSecurityError",
    "SafeASTResourceError",
    "SafeASTRuntimeError",
    "SafeASTInterpreter",
    "SafeASTFunction",
    "validate_safe_ast",
    "safe_ast_eval",
    "CEGISProgramSynthesizer",
    "ASTMutationTestingEngine",
    "MetamorphicDifferentialVerifier",
    "audit_self_ast_purity",
    "certify_cegis_engine",
    "verify_certification_receipt",
    "get_openai_tool_schema",
    "dispatch_autonomous_cegis_synthesis",
    "run_tool",
    "execute_tool",
    "strict_json_dumps",
    "sanitize_json",
    "canonical_sha256",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
