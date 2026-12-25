#!/usr/bin/env python3
"""Tool #57: Deterministic Static Taint Analysis, Interval Abstract Interpretation & Bounded Symbolic Execution Verifier.

100% deterministic, zero-fabrication defensive code auditing & formal program-analysis
engine built purely on the Python standard library (`ast`, `fractions`, `json`, `math`,
`re`, `dataclasses`, `argparse`, `hashlib` — ZERO third-party dependencies, ZERO
`eval`/`exec`/`compile`/`__import__`/`subprocess`/`shell=True`, strict size/depth/step
caps, guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY path).

Modes:
  1. `python_ast_taint_audit`:
     Intraprocedural & interprocedural call-graph AST dataflow taint engine tracking
     user-controlled sources (`request.*`, `input()`, `sys.argv`, `os.environ`, entry-point
     function parameters) through assignments, f-strings, `.format()`, `%`, `+`, field-
     sensitive container mutations (lists/dicts/attributes/unpacking), loops, and control
     flow into dangerous sinks (SQL `execute`, `subprocess(..., shell=True)`, `os.system`,
     `open()`/Path I/O, `urllib`/`requests` SSRF, `pickle.loads`, `yaml.load`, XSS), while
     verifying and suppressing sink-appropriate sanitizers (`shlex.quote`, `html.escape`,
     parameterized SQL, `Path.resolve()` + prefix/containment guards, `yaml.safe_load`,
     `int()`/`float()`/`uuid.UUID()`, allowlist checks) and emitting exact source->flow->sink
     line traces.

  2. `interval_abstract_interp`:
     Sound Cousot-Cousot Interval Abstract Interpretation engine augmented with a
     Difference-Bound Matrix (Zone/DBM) and exact rational SSA Affine Envelopes over
     integer arithmetic programs (`+`, `-`, `*`, `//`, `%`, `&`, `|`, `<<`, `>>`, `abs`,
     `min`, `max`, `if` branch refinement, `nonzero` refinement, threshold widening, and
     narrowing on loops). Computes sound `[lo, hi]` value intervals at every program point
     to PROVE absence of division-by-zero, signed/unsigned integer overflow (`i8`/`u8`/
     `i16`/`u16`/`i32`/`u32`/`i64`/`u64`), and array index out-of-bounds — or emits exact
     failing lines, observed vs allowed intervals, and counterexample hints.

  3. `constant_time_crypto_audit`:
     Static secret-taint & control-flow side-channel analyzer for both Python and C-like
     pseudocode detecting secret-dependent branches (`if secret_bit:`, ternary, short-
     circuit, secret loop bounds), secret-indexed lookup tables (`sbox[secret_byte]`),
     early-return / variable-time secret comparisons (`==`/`!=`/`memcmp`/`strcmp` instead
     of `hmac.compare_digest`/`CRYPTO_memcmp`/constant-time XOR accumulator), and variable-
     time hardware division/modulo/exponentiation on secrets.

  4. `bounded_symbolic_paths`:
     Pure-stdlib bounded symbolic path-explorer over straight-line, branched, and loop-
     unrolled Python functions. Extracts exact linear integer branch path conditions
     (including exact LIA encodings for `// k` and `% k`), prunes infeasible UNSAT branches,
     solves exact integer witnesses via Gaussian equality elimination + constraint
     propagation + Fourier-Motzkin / exact-Fraction Simplex Branch-and-Bound, and
     independently verifies EVERY concrete witness via a safe pure-AST concrete interpreter
     to reach target lines or trigger `AssertionError` / `ZeroDivisionError` / explicit raises.
"""
from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
from fractions import Fraction
import hashlib
import json
import math
import re
import sys
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Strict Safety & Resource Caps (Fail-Closed)
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_SOURCE_CHARS = 32_768
MAX_LINES = 1_500
MAX_AST_NODES = 8_000
MAX_AST_DEPTH = 64
MAX_BRACKET_DEPTH = 64
MAX_INPUT_NESTING = 32
MAX_JSON_ARG_BYTES = 65_536
MAX_STRING_LEN = 256
MAX_ERROR_CHARS = 480
MAX_LIST_PARAM = 256
MAX_INT_BOUND = 1 << 65
MAX_WIDEN_FINITE = 10**25

# Per-mode analysis caps
MAX_TAINT_LABELS_PER_VAR = 24
MAX_TAINT_TRACE_STEPS = 40
MAX_CALL_DEPTH = 8
MAX_TAINT_LOOP_ITERS = 4
MAX_LOOP_WIDEN_ITERS = 32
MAX_DBM_VARS = 48
MAX_C_TOKENS = 12_000
MAX_C_PARSE_DEPTH = 48
MAX_SYMBOLIC_PATHS = 256
MAX_SYMBOLIC_DEPTH = 32
MAX_LOOP_UNROLL = 24
MAX_SOLVER_VARS = 16
MAX_SOLVER_STEPS = 12_000
MAX_FM_CONSTRAINTS = 240
MAX_CONCRETE_STEPS = 10_000

# Integer width ranges
INT_WIDTH_RANGES: dict[str, tuple[int | None, int | None]] = {
    "unbounded": (None, None),
    "python": (None, None),
    "i8": (-128, 127),
    "u8": (0, 255),
    "i16": (-32_768, 32_767),
    "u16": (0, 65_535),
    "i32": (-2_147_483_648, 2_147_483_647),
    "u32": (0, 4_294_967_295),
    "i64": (-(1 << 63), (1 << 63) - 1),
    "u64": (0, (1 << 64) - 1),
}

DECLARED_MODES: tuple[str, ...] = (
    "python_ast_taint_audit",
    "interval_abstract_interp",
    "constant_time_crypto_audit",
    "bounded_symbolic_paths",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_SYMBOLIC_EXEC_TAINT_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "symbolic_exec_taint_oracle",
        "description": (
            "100% deterministic, zero-fabrication defensive program-analysis & formal code "
            "auditing engine (pure Python stdlib using `ast`; zero third-party deps, zero "
            "`eval`/`exec`/`compile`/`shell=True`, strict source/AST/path caps, guaranteed "
            "strict-finite JSON on every return path). Modes: "
            "`python_ast_taint_audit` (intraprocedural & call-graph AST dataflow taint "
            "analysis from user-controlled sources `request.*`/`input()`/`sys.argv`/"
            "`os.environ`/params through expressions, f-strings, containers & sanitizers "
            "`shlex.quote`/`html.escape`/parameterized SQL/`Path.resolve()` prefix guards "
            "into SQL/subprocess/file/SSRF/pickle/yaml sinks with exact source->flow->sink "
            "line traces); "
            "`interval_abstract_interp` (sound Cousot-Cousot Interval Abstract Interpretation "
            "with Zone/DBM relational constraints, SSA affine envelopes, branch refinement, "
            "and threshold widening proving absence of division-by-zero, i8/u8/i16/u16/i32/"
            "u32/i64/u64 overflow/underflow, and array index out-of-bounds); "
            "`constant_time_crypto_audit` (static secret-taint & control-flow side-channel "
            "analyzer for Python and C-like pseudocode flagging secret-dependent branches, "
            "secret-indexed lookup tables, early-return comparisons vs `hmac.compare_digest`, "
            "and variable-time div/mod); "
            "`bounded_symbolic_paths` (bounded symbolic path-explorer extracting exact linear "
            "integer path conditions, pruning UNSAT branches, solving concrete input witnesses "
            "reaching target lines or triggering AssertionError/ZeroDivisionError, and "
            "independently verifying every witness via safe AST execution)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(DECLARED_MODES),
                    "description": "Defensive program-analysis mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters. Common required field: `source` (Python or "
                        "C-like source code string, <= 32768 chars). Optional fields: "
                        "`function_name`, `taint_params`, `extra_sources`, `extra_sinks`, "
                        "`extra_sanitizers` (for taint audit); `int_width` (`i8`/`u8`/`i16`/"
                        "`u16`/`i32`/`u32`/`i64`/`u64`/`unbounded`), `initial_intervals`, "
                        "`array_bounds`, `preconditions`, `max_widen_iters` (for interval "
                        "abstract interpretation); `language` (`auto`/`python`/`c`), "
                        "`secret_vars`, `public_vars`, `auto_detect_secrets` (for constant-time "
                        "crypto audit); `input_bounds`, `target_line`, `target_lines`, "
                        "`max_paths`, `max_depth`, `max_loop_unroll` (for bounded symbolic "
                        "path exploration)."
                    ),
                },
            },
            "required": ["mode", "params"],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------------------------
# Fail-Closed JSON & Input Validation Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    text = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(text) > MAX_ERROR_CHARS:
        return text[: MAX_ERROR_CHARS - 3] + "..."
    return text


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively validate/convert Python values into strictly finite JSON primitives."""
    if _depth > 24:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        if abs(obj) > 10**30:
            return str(obj)
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value detected: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Fraction):
        if obj.denominator == 1:
            return _to_json_safe(obj.numerator, _depth + 1)
        val = float(obj)
        if not math.isfinite(val):
            return f"{obj.numerator}/{obj.denominator}"
        return val
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON serializability (`allow_nan=False`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict oracle result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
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


def _check_input_tree(obj: Any) -> None:
    """Iteratively reject deeply nested, cyclic, NaN/Inf, or oversized input payloads."""
    stack: list[tuple[bool, int, Any, int]] = [(False, 0, obj, 0)]
    active_ids: set[int] = set()
    visited_nodes = 0
    while stack:
        is_exit, oid, cur, depth = stack.pop()
        if is_exit:
            active_ids.discard(oid)
            continue
        visited_nodes += 1
        if visited_nodes > 4_096:
            raise ValueError("Input parameter structure exceeds maximum node count (4096)")
        if depth > MAX_INPUT_NESTING:
            raise ValueError(f"Input parameter nesting depth exceeds limit ({MAX_INPUT_NESTING})")
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite float input rejected: {cur!r}")
        elif isinstance(cur, str):
            if len(cur) > MAX_SOURCE_CHARS:
                raise ValueError(
                    f"String input length ({len(cur)}) exceeds safety cap ({MAX_SOURCE_CHARS})"
                )
        elif isinstance(cur, dict):
            cid = id(cur)
            if cid in active_ids:
                raise ValueError("Circular reference in input dict")
            if len(cur) > 512:
                raise ValueError(f"Input dict exceeds key cap (512), got {len(cur)}")
            active_ids.add(cid)
            stack.append((True, cid, None, depth))
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Input dict keys must be strings, got {type(k).__name__}")
                if len(k) > MAX_STRING_LEN:
                    raise ValueError(f"Input dict key exceeds max length ({MAX_STRING_LEN})")
                stack.append((False, 0, v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            cid = id(cur)
            if cid in active_ids:
                raise ValueError("Circular reference in input sequence")
            if len(cur) > 512:
                raise ValueError(f"Input sequence exceeds length cap (512), got {len(cur)}")
            active_ids.add(cid)
            stack.append((True, cid, None, depth))
            for item in cur:
                stack.append((False, 0, item, depth + 1))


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
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
    if not allow_empty and not val.strip():
        raise ValueError(f"Parameter '{name}' must not be empty")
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
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        iv = int(val)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds safety cap <= {max_val}, got {iv}")
    return iv


def _as_str_list(
    val: Any,
    name: str,
    *,
    max_items: int = MAX_LIST_PARAM,
    max_item_len: int = MAX_STRING_LEN,
) -> list[str]:
    if val is None:
        return []
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of strings")
    if len(val) > max_items:
        raise ValueError(f"Parameter '{name}' exceeds max item count ({max_items})")
    out: list[str] = []
    for i, item in enumerate(val):
        s = _as_str(item, f"{name}[{i}]", max_len=max_item_len)
        out.append(s.strip())
    return out


def _validate_common_hazard_keys(params: dict[str, Any]) -> None:
    """Reject type confusion, bool-as-int, and resource exhaustion keys early."""
    _check_input_tree(params)
    for k, cap in (
        ("max_paths", MAX_SYMBOLIC_PATHS),
        ("max_depth", MAX_SYMBOLIC_DEPTH),
        ("max_loop_unroll", MAX_LOOP_UNROLL),
        ("max_widen_iters", MAX_LOOP_WIDEN_ITERS),
        ("max_iters", 1_000),
        ("steps", 10_000),
        ("n", 10_000),
        ("dim", 1_000),
        ("top_k", 1_000),
        ("max_hops", 100),
        ("max_chars", MAX_SOURCE_CHARS),
    ):
        if k in params and params[k] is not None:
            _as_int(params[k], k, min_val=1, max_val=cap)
    for fk in ("timeout", "timeout_sec", "tolerance", "threshold"):
        if fk in params and params[fk] is not None:
            v = params[fk]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"Parameter '{fk}' must be a finite number")
            if float(v) <= 0.0:
                raise ValueError(f"Parameter '{fk}' must be > 0")


# ---------------------------------------------------------------------------
# Safe Python Source & Iterative AST Parser (Zero Recursion Bomb)
# ---------------------------------------------------------------------------
def _scan_bracket_depth(source: str, max_depth: int = MAX_BRACKET_DEPTH) -> int:
    """Linear-time string/comment-aware bracket nesting depth scanner."""
    depth = 0
    peak = 0
    i = 0
    n = len(source)
    in_str: str | None = None
    while i < n:
        ch = source[i]
        if in_str is not None:
            if ch == "\\" and len(in_str) == 1:
                i += 2
                continue
            if ch == "\\":
                i += 2
                continue
            if source.startswith(in_str, i):
                i += len(in_str)
                in_str = None
                continue
            i += 1
            continue
        if ch == "#":
            nl = source.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            continue
        if ch in ("'", '"'):
            if source[i : i + 3] == ch * 3:
                in_str = ch * 3
                i += 3
            else:
                in_str = ch
                i += 1
            continue
        if ch in "([{":
            depth += 1
            if depth > peak:
                peak = depth
                if peak > max_depth:
                    raise ValueError(
                        f"Source bracket/parenthesis nesting exceeds safety cap ({max_depth})"
                    )
        elif ch in ")]}":
            depth = max(0, depth - 1)
        i += 1
    return peak


def _check_ast_limits(tree: ast.AST) -> tuple[int, int]:
    """Iteratively verify AST node count and tree depth stay within strict caps."""
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    node_count = 0
    max_depth = 0
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise ValueError(f"AST node count exceeds safety cap ({MAX_AST_NODES})")
        if depth > max_depth:
            max_depth = depth
            if max_depth > MAX_AST_DEPTH:
                raise ValueError(f"AST depth exceeds safety cap ({MAX_AST_DEPTH})")
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return node_count, max_depth


def _safe_parse_python(source: str) -> tuple[ast.Module, dict[str, int]]:
    """Parse Python source safely with pre-parse size/bracket caps & post-parse AST caps."""
    if not isinstance(source, str):
        raise ValueError(f"Parameter 'source' must be a string, got {type(source).__name__}")
    if not source.strip():
        raise ValueError("Parameter 'source' must not be empty")
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError(
            f"Source length ({len(source)} chars) exceeds cap ({MAX_SOURCE_CHARS} chars)"
        )
    line_count = source.count("\n") + 1
    if line_count > MAX_LINES:
        raise ValueError(f"Source line count ({line_count}) exceeds cap ({MAX_LINES})")
    bracket_depth = _scan_bracket_depth(source, MAX_BRACKET_DEPTH)
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
        raise ValueError(f"Failed to parse Python AST: {type(exc).__name__}: {exc}") from exc
    ast_nodes, ast_depth = _check_ast_limits(tree)
    return tree, {
        "source_chars": len(source),
        "line_count": line_count,
        "bracket_depth": bracket_depth,
        "ast_nodes": ast_nodes,
        "ast_depth": ast_depth,
    }


def _safe_parse_expr(expr_text: str) -> ast.expr:
    """Parse a single Python expression safely with strict size and depth caps."""
    text = _as_str(expr_text, "expression", max_len=512).strip()
    _scan_bracket_depth(text, max_depth=32)
    try:
        mod = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
        raise ValueError(f"Invalid expression '{text}': {exc}") from exc
    _check_ast_limits(mod)
    return mod.body


def _dotted_name(node: ast.AST) -> str:
    """Extract dotted attribute chain (`a.b.c`) iteratively from Name/Attribute/Call/Subscript."""
    parts: list[str] = []
    cur: ast.AST | None = node
    steps = 0
    while cur is not None and steps < 24:
        steps += 1
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            break
        if isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Call):
            cur = cur.func
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            break
    return ".".join(reversed(parts))


def _unparse_short(node: ast.AST, max_len: int = 120) -> str:
    try:
        s = ast.unparse(node)
    except Exception:
        s = type(node).__name__
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


# ===========================================================================
# MODE 1: `python_ast_taint_audit`
# Real Intraprocedural & Interprocedural Call-Graph AST Dataflow Taint Engine
# ===========================================================================
_NON_USER_PARAM_NAMES: frozenset[str] = frozenset({
    "self",
    "cls",
    "conn",
    "connection",
    "cursor",
    "cur",
    "db",
    "database",
    "session",
    "engine",
    "app",
    "client",
    "logger",
    "log",
    "config",
    "cfg",
    "settings",
    "base_dir",
    "root_dir",
    "upload_dir",
    "safe_dir",
    "allowed",
    "allowlist",
})

_REQUEST_ROOTS: frozenset[str] = frozenset({
    "request",
    "req",
    "flask.request",
    "cherrypy.request",
    "bottle.request",
})

_REQUEST_TAINT_ATTRS: frozenset[str] = frozenset({
    "args",
    "form",
    "json",
    "data",
    "values",
    "headers",
    "cookies",
    "files",
    "query_params",
    "path_params",
    "body",
    "GET",
    "POST",
    "COOKIES",
    "META",
    "FILES",
    "path",
    "full_path",
    "url",
    "query_string",
    "get_json",
    "get_data",
    "form_data",
})

_SQL_EXEC_METHODS: frozenset[str] = frozenset({
    "execute",
    "executemany",
    "executescript",
})

_SUBPROCESS_FUNCS: frozenset[str] = frozenset({
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "subprocess.check_call",
    "Popen",
})

_ALWAYS_SHELL_FUNCS: frozenset[str] = frozenset({
    "os.system",
    "os.popen",
    "asyncio.create_subprocess_shell",
    "create_subprocess_shell",
    "commands.getoutput",
    "commands.getstatusoutput",
})

_PATH_FUNCS: frozenset[str] = frozenset({
    "open",
    "io.open",
    "codecs.open",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "shutil.copy",
    "shutil.copyfile",
    "shutil.rmtree",
    "flask.send_file",
    "send_file",
})

_PATH_METHODS: frozenset[str] = frozenset({
    "open",
    "read_text",
    "read_bytes",
    "write_text",
    "write_bytes",
    "unlink",
})

_SSRF_FUNCS: frozenset[str] = frozenset({
    "urllib.request.urlopen",
    "urllib.urlopen",
    "urlopen",
    "requests.get",
    "requests.post",
    "requests.put",
    "requests.delete",
    "requests.patch",
    "requests.head",
    "requests.options",
    "requests.request",
    "httpx.get",
    "httpx.post",
    "httpx.put",
    "httpx.delete",
    "httpx.patch",
    "httpx.head",
    "httpx.request",
    "http.client.HTTPConnection",
    "http.client.HTTPSConnection",
})

_DESER_FUNCS: frozenset[str] = frozenset({
    "pickle.loads",
    "pickle.load",
    "_pickle.loads",
    "_pickle.load",
    "marshal.loads",
    "dill.loads",
    "shelve.open",
})

_XSS_FUNCS: frozenset[str] = frozenset({
    "flask.render_template_string",
    "render_template_string",
    "markupsafe.Markup",
    "Markup",
    "django.utils.safestring.mark_safe",
    "mark_safe",
    "HTMLResponse",
})

_CODE_EXEC_FUNCS: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
})

_ALL_INJECTION_CATS: frozenset[str] = frozenset({
    "SQL_INJECTION",
    "COMMAND_INJECTION",
    "PATH_TRAVERSAL",
    "XSS",
    "SSRF",
    "CODE_INJECTION",
})

_SANITIZER_MAP: dict[str, frozenset[str]] = {
    "shlex.quote": frozenset({"COMMAND_INJECTION"}),
    "pipes.quote": frozenset({"COMMAND_INJECTION"}),
    "quote": frozenset({"COMMAND_INJECTION"}),
    "html.escape": frozenset({"XSS"}),
    "cgi.escape": frozenset({"XSS"}),
    "markupsafe.escape": frozenset({"XSS"}),
    "escape": frozenset({"XSS"}),
    "bleach.clean": frozenset({"XSS"}),
    "int": _ALL_INJECTION_CATS,
    "float": _ALL_INJECTION_CATS,
    "bool": _ALL_INJECTION_CATS,
    "uuid.UUID": _ALL_INJECTION_CATS,
    "UUID": _ALL_INJECTION_CATS,
    "os.path.basename": frozenset({"PATH_TRAVERSAL"}),
    "basename": frozenset({"PATH_TRAVERSAL"}),
}

_SINK_SEVERITY: dict[str, str] = {
    "SQL_INJECTION": "CRITICAL",
    "COMMAND_INJECTION": "CRITICAL",
    "CODE_INJECTION": "CRITICAL",
    "UNSAFE_DESERIALIZATION": "CRITICAL",
    "UNSAFE_YAML_LOAD": "CRITICAL",
    "PATH_TRAVERSAL": "HIGH",
    "SSRF": "HIGH",
    "XSS": "HIGH",
}


@dataclasses.dataclass(frozen=True)
class TaintStep:
    line: int
    col: int
    kind: str
    symbol: str
    detail: str
    function: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line,
            "col": self.col,
            "kind": self.kind,
            "symbol": self.symbol,
            "detail": self.detail,
            "function": self.function,
        }


@dataclasses.dataclass(frozen=True)
class TaintLabel:
    source_kind: str
    source_symbol: str
    source_line: int
    sanitized_for: frozenset[str]
    steps: tuple[TaintStep, ...]

    def with_step(self, step: TaintStep) -> "TaintLabel":
        if len(self.steps) >= MAX_TAINT_TRACE_STEPS:
            return self
        if self.steps and self.steps[-1] == step:
            return self
        return TaintLabel(
            source_kind=self.source_kind,
            source_symbol=self.source_symbol,
            source_line=self.source_line,
            sanitized_for=self.sanitized_for,
            steps=self.steps + (step,),
        )

    def with_sanitizer(self, cats: frozenset[str], step: TaintStep) -> "TaintLabel":
        return TaintLabel(
            source_kind=self.source_kind,
            source_symbol=self.source_symbol,
            source_line=self.source_line,
            sanitized_for=self.sanitized_for | cats,
            steps=(self.steps + (step,)) if len(self.steps) < MAX_TAINT_TRACE_STEPS else self.steps,
        )


@dataclasses.dataclass
class TaintVal:
    labels: frozenset[TaintLabel] = frozenset()
    resolved_path: bool = False
    tuple_elems: tuple["TaintVal", ...] | None = None
    dict_fields: dict[str, "TaintVal"] | None = None

    def is_tainted(self) -> bool:
        return bool(self.labels)

    def unsanitized_for(self, category: str) -> list[TaintLabel]:
        return [lb for lb in self.labels if category not in lb.sanitized_for]

    def sanitized_only_for(self, category: str) -> list[TaintLabel]:
        return [lb for lb in self.labels if category in lb.sanitized_for]


def _merge_taint_vals(vals: Sequence[TaintVal], *, resolved_path: bool = False) -> TaintVal:
    merged: list[TaintLabel] = []
    seen_keys: set[tuple[str, str, int, frozenset[str]]] = set()
    for v in vals:
        for lb in v.labels:
            key = (lb.source_kind, lb.source_symbol, lb.source_line, lb.sanitized_for)
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(lb)
                if len(merged) >= MAX_TAINT_LABELS_PER_VAR:
                    break
        if len(merged) >= MAX_TAINT_LABELS_PER_VAR:
            break
    return TaintVal(labels=frozenset(merged), resolved_path=resolved_path)


def _step_taint_val(val: TaintVal, step: TaintStep, *, resolved_path: bool | None = None) -> TaintVal:
    if not val.labels:
        return TaintVal(
            labels=frozenset(),
            resolved_path=val.resolved_path if resolved_path is None else resolved_path,
            tuple_elems=val.tuple_elems,
            dict_fields=val.dict_fields,
        )
    return TaintVal(
        labels=frozenset(lb.with_step(step) for lb in val.labels),
        resolved_path=val.resolved_path if resolved_path is None else resolved_path,
        tuple_elems=val.tuple_elems,
        dict_fields=val.dict_fields,
    )


def _sanitize_taint_val(val: TaintVal, cats: frozenset[str], step: TaintStep) -> TaintVal:
    if not val.labels:
        return val
    return TaintVal(
        labels=frozenset(lb.with_sanitizer(cats, step) for lb in val.labels),
        resolved_path=val.resolved_path,
    )


class _TaintEnv:
    """Field-sensitive taint environment mapping var names, var[key], and var.attr."""

    def __init__(self) -> None:
        self.vars: dict[str, TaintVal] = {}
        self.fields: dict[tuple[str, str], TaintVal] = {}
        self.clean_collections: set[str] = set()

    def clone(self) -> "_TaintEnv":
        env = _TaintEnv()
        env.vars = dict(self.vars)
        env.fields = dict(self.fields)
        env.clean_collections = set(self.clean_collections)
        return env

    def join_with(self, other: "_TaintEnv") -> "_TaintEnv":
        out = _TaintEnv()
        for k in set(self.vars) | set(other.vars):
            v1 = self.vars.get(k, TaintVal())
            v2 = other.vars.get(k, TaintVal())
            out.vars[k] = _merge_taint_vals(
                (v1, v2),
                resolved_path=(v1.resolved_path and v2.resolved_path),
            )
        for fk in set(self.fields) | set(other.fields):
            v1 = self.fields.get(fk, TaintVal())
            v2 = other.fields.get(fk, TaintVal())
            out.fields[fk] = _merge_taint_vals(
                (v1, v2),
                resolved_path=(v1.resolved_path and v2.resolved_path),
            )
        out.clean_collections = self.clean_collections & other.clean_collections
        return out

    def signature(self) -> tuple[Any, ...]:
        v_sig = tuple(
            sorted(
                (
                    k,
                    v.resolved_path,
                    tuple(sorted((lb.source_kind, lb.source_symbol, lb.source_line, tuple(sorted(lb.sanitized_for))) for lb in v.labels)),
                )
                for k, v in self.vars.items()
                if v.labels or v.resolved_path
            )
        )
        f_sig = tuple(
            sorted(
                (
                    fk,
                    tuple(sorted((lb.source_kind, lb.source_symbol, lb.source_line, tuple(sorted(lb.sanitized_for))) for lb in v.labels)),
                )
                for fk, v in self.fields.items()
                if v.labels
            )
        )
        return (v_sig, f_sig)


def _block_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if isinstance(st, ast.If) and st.orelse:
            if _block_always_exits(st.body) and _block_always_exits(st.orelse):
                return True
    return False


class _PythonAstTaintAnalyzer:
    """Intraprocedural & interprocedural call-graph AST taint engine."""

    def __init__(
        self,
        tree: ast.Module,
        *,
        taint_params: bool = True,
        extra_sources: Sequence[str] = (),
        extra_sinks: Sequence[str] = (),
        extra_sanitizers: Sequence[str] = (),
        untainted_params: Sequence[str] = (),
    ) -> None:
        self.tree = tree
        self.taint_params = taint_params
        self.extra_sources = frozenset(extra_sources)
        self.extra_sinks = frozenset(extra_sinks)
        self.extra_sanitizers = frozenset(extra_sanitizers)
        self.untainted_params = _NON_USER_PARAM_NAMES | frozenset(untainted_params)

        self.import_aliases: dict[str, str] = {}
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self.call_graph: dict[str, set[str]] = {}
        self.called_functions: set[str] = set()
        self.functions_analyzed: set[str] = set()
        self.findings: list[dict[str, Any]] = []
        self.suppressed_flows: list[dict[str, Any]] = []
        self._finding_keys: set[tuple[str, int, str, int, str]] = set()
        self._suppressed_keys: set[tuple[str, int, str, str]] = set()
        self._summary_cache: dict[tuple[str, tuple[Any, ...]], TaintVal] = {}

        self._index_module()

    def _index_module(self) -> None:
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name
                    self.import_aliases[local] = alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    self.import_aliases[local] = f"{mod}.{alias.name}" if mod else alias.name
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[node.name] = node
                self.call_graph.setdefault(node.name, set())
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qname = f"{node.name}.{item.name}"
                        self.functions[qname] = item
                        self.call_graph.setdefault(qname, set())
                        if item.name not in self.functions:
                            self.functions[item.name] = item
                            self.call_graph.setdefault(item.name, set())

        # Build call graph
        for fn_name, fn_node in list(self.functions.items()):
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call):
                    callee = self._resolve_callee_name(sub.func, fn_name)
                    if callee and callee in self.functions:
                        self.call_graph.setdefault(fn_name, set()).add(callee)
                        self.called_functions.add(callee)

        # Top-level calls also mark callees
        self.call_graph.setdefault("<module>", set())
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    callee = self._resolve_callee_name(sub.func, "<module>")
                    if callee and callee in self.functions:
                        self.call_graph["<module>"].add(callee)
                        self.called_functions.add(callee)

    def _resolve_dotted(self, raw: str) -> str:
        if not raw:
            return ""
        parts = raw.split(".")
        head = parts[0]
        if head in self.import_aliases:
            resolved_head = self.import_aliases[head]
            if len(parts) == 1:
                return resolved_head
            return resolved_head + "." + ".".join(parts[1:])
        return raw

    def _resolve_callee_name(self, func_node: ast.AST, current_fn: str) -> str | None:
        if isinstance(func_node, ast.Name) and func_node.id in self.functions:
            return func_node.id
        if isinstance(func_node, ast.Attribute) and isinstance(func_node.value, ast.Name):
            if func_node.value.id in ("self", "cls") and "." in current_fn:
                cls_name = current_fn.split(".", 1)[0]
                cand = f"{cls_name}.{func_node.attr}"
                if cand in self.functions:
                    return cand
            cand2 = f"{func_node.value.id}.{func_node.attr}"
            if cand2 in self.functions:
                return cand2
        return None

    def run(self) -> dict[str, Any]:
        # 1. Analyze module top-level statements
        mod_env = _TaintEnv()
        top_stmts = [
            st
            for st in self.tree.body
            if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
        ]
        if top_stmts:
            self.functions_analyzed.add("<module>")
            self._exec_block(top_stmts, mod_env, "<module>", call_stack=("<module>",))

        # 2. Identify entry-point functions (no internal callers, or decorated, or all if isolated)
        seen_fn_ids: set[int] = set()
        for fn_name, fn_node in self.functions.items():
            if id(fn_node) in seen_fn_ids:
                continue
            seen_fn_ids.add(id(fn_node))
            is_decorated = bool(fn_node.decorator_list)
            is_entry = is_decorated or (fn_name not in self.called_functions)
            if not is_entry:
                continue
            env = mod_env.clone()
            if self.taint_params:
                for arg in fn_node.args.args + fn_node.args.posonlyargs + fn_node.args.kwonlyargs:
                    if arg.arg in self.untainted_params:
                        continue
                    step = TaintStep(
                        line=arg.lineno,
                        col=arg.col_offset,
                        kind="source",
                        symbol=arg.arg,
                        detail=f"Entry-point parameter '{arg.arg}' of '{fn_name}'",
                        function=fn_name,
                    )
                    lbl = TaintLabel(
                        source_kind="param",
                        source_symbol=arg.arg,
                        source_line=arg.lineno,
                        sanitized_for=frozenset(),
                        steps=(step,),
                    )
                    env.vars[arg.arg] = TaintVal(labels=frozenset({lbl}))
                if fn_node.args.vararg and fn_node.args.vararg.arg not in self.untainted_params:
                    va = fn_node.args.vararg
                    step = TaintStep(
                        line=va.lineno, col=va.col_offset, kind="source",
                        symbol=va.arg, detail=f"Vararg parameter '*{va.arg}' of '{fn_name}'", function=fn_name,
                    )
                    env.vars[va.arg] = TaintVal(labels=frozenset({TaintLabel("param", va.arg, va.lineno, frozenset(), (step,))}))
                if fn_node.args.kwarg and fn_node.args.kwarg.arg not in self.untainted_params:
                    ka = fn_node.args.kwarg
                    step = TaintStep(
                        line=ka.lineno, col=ka.col_offset, kind="source",
                        symbol=ka.arg, detail=f"Kwarg parameter '**{ka.arg}' of '{fn_name}'", function=fn_name,
                    )
                    env.vars[ka.arg] = TaintVal(labels=frozenset({TaintLabel("param", ka.arg, ka.lineno, frozenset(), (step,))}))

            self.functions_analyzed.add(fn_name)
            self._exec_block(fn_node.body, env, fn_name, call_stack=(fn_name,))

        # 3. Also analyze any unvisited internal functions (e.g. mutual recursion cycle) with empty param taint
        for fn_name, fn_node in self.functions.items():
            if fn_name not in self.functions_analyzed and not any(
                self.functions[a] is fn_node for a in self.functions_analyzed if a in self.functions
            ):
                self.functions_analyzed.add(fn_name)
                self._exec_block(fn_node.body, mod_env.clone(), fn_name, call_stack=(fn_name,))

        by_cat: dict[str, int] = {}
        for f in self.findings:
            c = f["sink_category"]
            by_cat[c] = by_cat.get(c, 0) + 1

        cg_clean = {k: sorted(v) for k, v in sorted(self.call_graph.items()) if v}
        return {
            "ok": True,
            "mode": "python_ast_taint_audit",
            "safe": len(self.findings) == 0,
            "findings_count": len(self.findings),
            "suppressed_sanitized_count": len(self.suppressed_flows),
            "findings": self.findings,
            "suppressed_flows": self.suppressed_flows,
            "call_graph": cg_clean,
            "functions_analyzed": sorted(self.functions_analyzed),
            "summary_by_category": by_cat,
        }

    def _record_finding(
        self,
        *,
        category: str,
        sink_call: str,
        sink_line: int,
        sink_col: int,
        function: str,
        label: TaintLabel,
        detail: str,
    ) -> None:
        key = (category, sink_line, label.source_symbol, label.source_line, function)
        if key in self._finding_keys:
            return
        self._finding_keys.add(key)
        sink_step = TaintStep(
            line=sink_line,
            col=sink_col,
            kind="sink",
            symbol=sink_call,
            detail=detail,
            function=function,
        )
        full_trace = [s.to_dict() for s in label.steps] + [sink_step.to_dict()]
        self.findings.append({
            "sink_category": category,
            "severity": _SINK_SEVERITY.get(category, "HIGH"),
            "sink_call": sink_call,
            "sink_line": sink_line,
            "function": function,
            "source_kind": label.source_kind,
            "source_symbol": label.source_symbol,
            "source_line": label.source_line,
            "trace": full_trace,
            "detail": detail,
        })

    def _record_suppressed(
        self,
        *,
        category: str,
        sink_call: str,
        sink_line: int,
        function: str,
        sanitizer: str,
        source_symbol: str,
        detail: str,
    ) -> None:
        key = (category, sink_line, sanitizer, source_symbol)
        if key in self._suppressed_keys:
            return
        self._suppressed_keys.add(key)
        self.suppressed_flows.append({
            "sink_category": category,
            "sink_call": sink_call,
            "sink_line": sink_line,
            "function": function,
            "sanitizer": sanitizer,
            "source_symbol": source_symbol,
            "detail": detail,
        })

    def _make_source(
        self, kind: str, symbol: str, node: ast.AST, fn: str, detail: str
    ) -> TaintVal:
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        step = TaintStep(line=line, col=col, kind="source", symbol=symbol, detail=detail, function=fn)
        return TaintVal(labels=frozenset({TaintLabel(kind, symbol, line, frozenset(), (step,))}))

    def _expr_has_taint_readonly(self, node: ast.AST, env: _TaintEnv) -> bool:
        """Pure side-effect-free taint check for guard arguments (no sink/call side effects)."""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if env.vars.get(sub.id, TaintVal()).is_tainted():
                    return True
                if any(fv.is_tainted() for (b, _), fv in env.fields.items() if b == sub.id):
                    return True
            elif isinstance(sub, ast.Attribute):
                dotted = self._resolve_dotted(_dotted_name(sub))
                parts = dotted.split(".")
                if parts and (parts[0] in _REQUEST_ROOTS or dotted in ("sys.argv", "os.environ")):
                    return True
        return False

    def _extract_guard_sanitizations(
        self, test: ast.expr, env: _TaintEnv, *, positive: bool
    ) -> list[tuple[str, frozenset[str], str]]:
        """Detect path-resolve prefix guards and clean allowlist membership checks."""
        # Handle `not X`
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._extract_guard_sanitizations(test.operand, env, positive=not positive)

        # Handle `A and B` when positive, `A or B` when negative
        if isinstance(test, ast.BoolOp):
            if isinstance(test.op, ast.And) and positive:
                out: list[tuple[str, frozenset[str], str]] = []
                for val in test.values:
                    out.extend(self._extract_guard_sanitizations(val, env, positive=True))
                return out
            if isinstance(test.op, ast.Or) and not positive:
                out = []
                for val in test.values:
                    out.extend(self._extract_guard_sanitizations(val, env, positive=False))
                return out
            return []

        if not positive:
            # Check negated comparisons directly: `x not in ALLOWED`, `commonpath(...) != base`
            if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
                op = test.ops[0]
                left, right = test.left, test.comparators[0]
                if isinstance(op, ast.NotIn):
                    return self._check_allowlist_guard(left, right, env)
                if isinstance(op, ast.NotEq):
                    return self._check_commonpath_guard(left, right, env)
            return []

        # Positive guards:
        # 1. `target.is_relative_to(base)` (ensure base argument is untainted!)
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute):
            attr = test.func.attr
            recv = test.func.value
            if attr == "is_relative_to" and test.args:
                vname = self._extract_path_var(recv)
                if vname and not self._expr_has_taint_readonly(test.args[0], env) and env.vars.get(vname, TaintVal()).resolved_path:
                    return [(vname, frozenset({"PATH_TRAVERSAL"}), "path_resolve_is_relative_to")]
            # 2. `str(target).startswith(str(base))` or `target.startswith(base)` (ensure prefix is untainted!)
            if attr == "startswith" and test.args:
                vname = self._extract_path_var(recv)
                if vname and not self._expr_has_taint_readonly(test.args[0], env) and env.vars.get(vname, TaintVal()).resolved_path:
                    return [(vname, frozenset({"PATH_TRAVERSAL"}), "path_resolve_startswith_guard")]

        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op = test.ops[0]
            left, right = test.left, test.comparators[0]
            # 3. `base in target.parents`
            if isinstance(op, ast.In):
                if isinstance(right, ast.Attribute) and right.attr == "parents":
                    vname = self._extract_path_var(right.value)
                    if vname and env.vars.get(vname, TaintVal()).resolved_path:
                        return [(vname, frozenset({"PATH_TRAVERSAL"}), "path_resolve_parents_guard")]
                # 4. `user_val in ALLOWED_SET`
                return self._check_allowlist_guard(left, right, env)
            # 5. `os.path.commonpath([base, target]) == base`
            if isinstance(op, ast.Eq):
                return self._check_commonpath_guard(left, right, env)

        return []

    def _extract_path_var(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str" and node.args:
            if isinstance(node.args[0], ast.Name):
                return node.args[0].id
        return None

    def _check_allowlist_guard(
        self, left: ast.expr, right: ast.expr, env: _TaintEnv
    ) -> list[tuple[str, frozenset[str], str]]:
        # Only sanitize if RHS is a clean constant collection or known untainted variable
        is_clean_rhs = isinstance(right, (ast.Set, ast.List, ast.Tuple, ast.Dict, ast.Constant))
        if isinstance(right, ast.Name):
            rv = env.vars.get(right.id, TaintVal())
            if not rv.is_tainted():
                is_clean_rhs = True
        if not is_clean_rhs:
            return []
        if isinstance(left, ast.Name) and env.vars.get(left.id, TaintVal()).is_tainted():
            return [(left.id, _ALL_INJECTION_CATS, "allowlist_membership_guard")]
        if isinstance(left, ast.Attribute) and isinstance(left.value, ast.Name):
            # e.g. `parsed.hostname in ALLOWED_HOSTS` -> sanitize `parsed` and its URL source var
            if env.vars.get(left.value.id, TaintVal()).is_tainted():
                return [(left.value.id, frozenset({"SSRF"}), "hostname_allowlist_guard")]
        return []

    def _check_commonpath_guard(
        self, left: ast.expr, right: ast.expr, env: _TaintEnv
    ) -> list[tuple[str, frozenset[str], str]]:
        for call_side in (left, right):
            if isinstance(call_side, ast.Call):
                d = self._resolve_dotted(_dotted_name(call_side.func))
                if d.endswith("commonpath") or d.endswith("commonprefix"):
                    if call_side.args and isinstance(call_side.args[0], (ast.List, ast.Tuple)):
                        out: list[tuple[str, frozenset[str], str]] = []
                        for elt in call_side.args[0].elts:
                            vn = self._extract_path_var(elt)
                            if vn and env.vars.get(vn, TaintVal()).resolved_path:
                                out.append((vn, frozenset({"PATH_TRAVERSAL"}), "path_commonpath_guard"))
                        return out
        return []

    def _apply_guards(
        self,
        env: _TaintEnv,
        guards: list[tuple[str, frozenset[str], str]],
        line: int,
        col: int,
        fn: str,
    ) -> None:
        for var_name, cats, guard_name in guards:
            cur = env.vars.get(var_name)
            if cur and cur.is_tainted():
                step = TaintStep(
                    line=line,
                    col=col,
                    kind="path_guard" if "path" in guard_name else "sanitizer",
                    symbol=var_name,
                    detail=f"Sanitized by {guard_name}",
                    function=fn,
                )
                env.vars[var_name] = _sanitize_taint_val(cur, cats, step)

    def _exec_block(
        self,
        stmts: Sequence[ast.stmt],
        env: _TaintEnv,
        fn: str,
        *,
        call_stack: tuple[str, ...],
    ) -> TaintVal:
        returns: list[TaintVal] = []
        for stmt in stmts:
            ret = self._exec_stmt(stmt, env, fn, call_stack=call_stack)
            if ret is not None:
                returns.append(ret)
        if not returns:
            return TaintVal()
        all_resolved = all(r.resolved_path for r in returns)
        return _merge_taint_vals(returns, resolved_path=all_resolved)

    def _assign_target(
        self,
        target: ast.AST,
        val: TaintVal,
        env: _TaintEnv,
        line: int,
        col: int,
        fn: str,
    ) -> None:
        if isinstance(target, ast.Name):
            step = TaintStep(line=line, col=col, kind="assign", symbol=target.id, detail=f"Assigned to '{target.id}'", function=fn)
            # Clear stale sub-fields on full reassignment
            for fk in [k for k in env.fields if k[0] == target.id]:
                del env.fields[fk]
            if val.dict_fields is not None:
                # Field-sensitive dict literal assignment: keep clean keys clean and tainted keys tainted!
                env.vars[target.id] = TaintVal(resolved_path=val.resolved_path)
                for dk, dv in val.dict_fields.items():
                    if dv.is_tainted() or dv.resolved_path:
                        env.fields[(target.id, dk)] = _step_taint_val(dv, step)
            else:
                env.vars[target.id] = _step_taint_val(val, step)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if val.tuple_elems is not None and len(val.tuple_elems) == len(target.elts):
                for elt, elem_val in zip(target.elts, val.tuple_elems):
                    self._assign_target(elt, elem_val, env, line, col, fn)
            else:
                for elt in target.elts:
                    self._assign_target(elt, val, env, line, col, fn)
        elif isinstance(target, ast.Subscript):
            # Field-sensitive container mutation: d["k"] = val
            if isinstance(target.value, ast.Name):
                base = target.value.id
                step = TaintStep(
                    line=line, col=col, kind="container_write",
                    symbol=_unparse_short(target), detail=f"Stored into container '{base}'", function=fn,
                )
                stepped = _step_taint_val(val, step)
                if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, (str, int)):
                    env.fields[(base, f"k:{target.slice.value!r}")] = stepped
                else:
                    # Unknown key -> taint whole container
                    prev = env.vars.get(base, TaintVal())
                    env.vars[base] = _merge_taint_vals((prev, stepped))
        elif isinstance(target, ast.Attribute):
            if isinstance(target.value, ast.Name):
                base = target.value.id
                step = TaintStep(
                    line=line, col=col, kind="container_write",
                    symbol=f"{base}.{target.attr}", detail=f"Assigned attribute '{base}.{target.attr}'", function=fn,
                )
                env.fields[(base, f"a:{target.attr}")] = _step_taint_val(val, step)

    def _exec_stmt(
        self,
        stmt: ast.stmt,
        env: _TaintEnv,
        fn: str,
        *,
        call_stack: tuple[str, ...],
    ) -> TaintVal | None:
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, env, fn, call_stack=call_stack)
            for tgt in stmt.targets:
                self._assign_target(tgt, val, env, stmt.lineno, stmt.col_offset, fn)
            return None

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, env, fn, call_stack=call_stack)
                self._assign_target(stmt.target, val, env, stmt.lineno, stmt.col_offset, fn)
            return None

        if isinstance(stmt, ast.AugAssign):
            rhs = self._eval_expr(stmt.value, env, fn, call_stack=call_stack)
            lhs = self._eval_expr(stmt.target, env, fn, call_stack=call_stack)
            merged = _merge_taint_vals((lhs, rhs))
            self._assign_target(stmt.target, merged, env, stmt.lineno, stmt.col_offset, fn)
            return None

        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, env, fn, call_stack=call_stack)
            return None

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return TaintVal()
            val = self._eval_expr(stmt.value, env, fn, call_stack=call_stack)
            step = TaintStep(
                line=stmt.lineno, col=stmt.col_offset, kind="return",
                symbol=fn, detail=f"Returned from '{fn}'", function=fn,
            )
            return _step_taint_val(val, step)

        if isinstance(stmt, ast.Assert):
            self._eval_expr(stmt.test, env, fn, call_stack=call_stack)
            pos_guards = self._extract_guard_sanitizations(stmt.test, env, positive=True)
            self._apply_guards(env, pos_guards, stmt.lineno, stmt.col_offset, fn)
            return None

        if isinstance(stmt, ast.If):
            self._eval_expr(stmt.test, env, fn, call_stack=call_stack)
            pos_guards = self._extract_guard_sanitizations(stmt.test, env, positive=True)
            neg_guards = self._extract_guard_sanitizations(stmt.test, env, positive=False)

            then_env = env.clone()
            self._apply_guards(then_env, pos_guards, stmt.lineno, stmt.col_offset, fn)
            ret_then = self._exec_block(stmt.body, then_env, fn, call_stack=call_stack)

            else_env = env.clone()
            self._apply_guards(else_env, neg_guards, stmt.lineno, stmt.col_offset, fn)
            ret_else = self._exec_block(stmt.orelse, else_env, fn, call_stack=call_stack) if stmt.orelse else TaintVal()

            then_exits = _block_always_exits(stmt.body)
            else_exits = bool(stmt.orelse) and _block_always_exits(stmt.orelse)

            if then_exits and not else_exits:
                # Only else/fallthrough continues after the `if`!
                env.vars, env.fields, env.clean_collections = (
                    else_env.vars, else_env.fields, else_env.clean_collections,
                )
            elif else_exits and not then_exits:
                env.vars, env.fields, env.clean_collections = (
                    then_env.vars, then_env.fields, then_env.clean_collections,
                )
            else:
                joined = then_env.join_with(else_env)
                env.vars, env.fields, env.clean_collections = (
                    joined.vars, joined.fields, joined.clean_collections,
                )
            merged_ret = _merge_taint_vals((ret_then, ret_else), resolved_path=(ret_then.resolved_path and ret_else.resolved_path))
            return merged_ret if merged_ret.labels or merged_ret.resolved_path else None

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            iter_val = self._eval_expr(stmt.iter, env, fn, call_stack=call_stack)
            rets: list[TaintVal] = []
            for _ in range(MAX_TAINT_LOOP_ITERS):
                before = env.signature()
                iter_env = env.clone()
                self._assign_target(stmt.target, iter_val, iter_env, stmt.lineno, stmt.col_offset, fn)
                r = self._exec_block(stmt.body, iter_env, fn, call_stack=call_stack)
                if r.is_tainted() or r.resolved_path:
                    rets.append(r)
                joined = env.join_with(iter_env)
                env.vars, env.fields, env.clean_collections = (
                    joined.vars, joined.fields, joined.clean_collections,
                )
                if env.signature() == before:
                    break
            if stmt.orelse:
                r2 = self._exec_block(stmt.orelse, env, fn, call_stack=call_stack)
                if r2.is_tainted():
                    rets.append(r2)
            return _merge_taint_vals(rets) if rets else None

        if isinstance(stmt, ast.While):
            rets = []
            for _ in range(MAX_TAINT_LOOP_ITERS):
                before = env.signature()
                self._eval_expr(stmt.test, env, fn, call_stack=call_stack)
                body_env = env.clone()
                r = self._exec_block(stmt.body, body_env, fn, call_stack=call_stack)
                if r.is_tainted() or r.resolved_path:
                    rets.append(r)
                joined = env.join_with(body_env)
                env.vars, env.fields, env.clean_collections = (
                    joined.vars, joined.fields, joined.clean_collections,
                )
                if env.signature() == before:
                    break
            return _merge_taint_vals(rets) if rets else None

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                ctx_val = self._eval_expr(item.context_expr, env, fn, call_stack=call_stack)
                if item.optional_vars is not None:
                    self._assign_target(item.optional_vars, ctx_val, env, stmt.lineno, stmt.col_offset, fn)
            return self._exec_block(stmt.body, env, fn, call_stack=call_stack)

        if isinstance(stmt, ast.Try):
            body_env = env.clone()
            r1 = self._exec_block(stmt.body, body_env, fn, call_stack=call_stack)
            merged_env = body_env.clone()
            rets = [r1]
            for h in stmt.handlers:
                h_env = merged_env.clone()
                rh = self._exec_block(h.body, h_env, fn, call_stack=call_stack)
                rets.append(rh)
                merged_env = merged_env.join_with(h_env)
            if stmt.orelse:
                rets.append(self._exec_block(stmt.orelse, merged_env, fn, call_stack=call_stack))
            if stmt.finalbody:
                rets.append(self._exec_block(stmt.finalbody, merged_env, fn, call_stack=call_stack))
            env.vars, env.fields, env.clean_collections = (
                merged_env.vars, merged_env.fields, merged_env.clean_collections,
            )
            return _merge_taint_vals(rets)

        return None

    def _eval_expr(
        self,
        node: ast.expr,
        env: _TaintEnv,
        fn: str,
        *,
        call_stack: tuple[str, ...],
    ) -> TaintVal:
        if isinstance(node, ast.Constant):
            return TaintVal()

        if isinstance(node, ast.Name):
            raw = self._resolve_dotted(node.id)
            if raw in self.extra_sources or node.id in self.extra_sources:
                return self._make_source("custom_source", node.id, node, fn, f"Custom source '{node.id}'")
            if node.id in env.vars:
                v = env.vars[node.id]
                # Also aggregate field taint if whole container is passed/read
                field_vals = [fv for (b, _), fv in env.fields.items() if b == node.id and fv.is_tainted()]
                if field_vals:
                    return _merge_taint_vals([v] + field_vals, resolved_path=v.resolved_path)
                return v
            # Check if only field taint exists on container
            field_vals = [fv for (b, _), fv in env.fields.items() if b == node.id and fv.is_tainted()]
            if field_vals:
                return _merge_taint_vals(field_vals)
            return TaintVal()

        if isinstance(node, ast.Attribute):
            dotted = self._resolve_dotted(_dotted_name(node))
            if dotted in self.extra_sources:
                return self._make_source("custom_source", dotted, node, fn, f"Custom source '{dotted}'")
            # Explicit built-in sources
            if dotted in ("sys.argv", "os.environ"):
                return self._make_source(dotted, dotted, node, fn, f"User/environment source '{dotted}'")
            parts = dotted.split(".")
            if parts and parts[0] in _REQUEST_ROOTS and (len(parts) == 1 or parts[1] in _REQUEST_TAINT_ATTRS):
                return self._make_source("request", dotted, node, fn, f"HTTP request input '{dotted}'")
            if len(parts) >= 2 and ".".join(parts[:2]) in _REQUEST_ROOTS:
                return self._make_source("request", dotted, node, fn, f"HTTP request input '{dotted}'")
            # Path(u).name sanitizes PATH_TRAVERSAL
            if node.attr == "name":
                base_val = self._eval_expr(node.value, env, fn, call_stack=call_stack)
                if base_val.is_tainted():
                    step = TaintStep(
                        line=node.lineno, col=node.col_offset, kind="sanitizer",
                        symbol=_unparse_short(node), detail="Path.name strips directory traversal components", function=fn,
                    )
                    return _sanitize_taint_val(base_val, frozenset({"PATH_TRAVERSAL"}), step)
            # Field-sensitive attribute lookup
            if isinstance(node.value, ast.Name):
                fk = (node.value.id, f"a:{node.attr}")
                if fk in env.fields:
                    return env.fields[fk]
            return self._eval_expr(node.value, env, fn, call_stack=call_stack)

        if isinstance(node, ast.Subscript):
            # Check source roots like request.args["q"], sys.argv[1], os.environ["X"]
            dotted = self._resolve_dotted(_dotted_name(node.value))
            if dotted in ("sys.argv", "os.environ") or dotted in self.extra_sources:
                return self._make_source(dotted, _unparse_short(node), node, fn, f"External source '{_unparse_short(node)}'")
            parts = dotted.split(".")
            if parts and (parts[0] in _REQUEST_ROOTS or ".".join(parts[:2]) in _REQUEST_ROOTS):
                return self._make_source("request", _unparse_short(node), node, fn, f"HTTP request input '{_unparse_short(node)}'")

            # Field-sensitive constant key lookup
            if isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, (str, int)):
                base = node.value.id
                fk = (base, f"k:{node.slice.value!r}")
                if fk in env.fields:
                    step = TaintStep(
                        line=node.lineno, col=node.col_offset, kind="container_read",
                        symbol=_unparse_short(node), detail=f"Read tainted key from '{base}'", function=fn,
                    )
                    return _step_taint_val(env.fields[fk], step)
                # If container has ONLY specific tainted keys (and base var itself isn't tainted), a different clean key is clean!
                base_val = env.vars.get(base, TaintVal())
                if not base_val.is_tainted():
                    return TaintVal()
                return base_val

            val_v = self._eval_expr(node.value, env, fn, call_stack=call_stack)
            _ = self._eval_expr(node.slice, env, fn, call_stack=call_stack)
            return val_v

        if isinstance(node, ast.JoinedStr):
            parts_v = [self._eval_expr(v, env, fn, call_stack=call_stack) for v in node.values]
            merged = _merge_taint_vals(parts_v)
            if merged.is_tainted():
                step = TaintStep(
                    line=node.lineno, col=node.col_offset, kind="expr",
                    symbol=_unparse_short(node), detail="Interpolated into f-string", function=fn,
                )
                return _step_taint_val(merged, step)
            return TaintVal()

        if isinstance(node, ast.FormattedValue):
            return self._eval_expr(node.value, env, fn, call_stack=call_stack)

        if isinstance(node, ast.BinOp):
            lv = self._eval_expr(node.left, env, fn, call_stack=call_stack)
            rv = self._eval_expr(node.right, env, fn, call_stack=call_stack)
            merged = _merge_taint_vals((lv, rv))
            if merged.is_tainted():
                op_name = type(node.op).__name__
                step = TaintStep(
                    line=node.lineno, col=node.col_offset, kind="expr",
                    symbol=_unparse_short(node), detail=f"Combined via {op_name}", function=fn,
                )
                return _step_taint_val(merged, step)
            return TaintVal()

        if isinstance(node, ast.UnaryOp):
            return self._eval_expr(node.operand, env, fn, call_stack=call_stack)

        if isinstance(node, ast.BoolOp):
            return _merge_taint_vals([self._eval_expr(v, env, fn, call_stack=call_stack) for v in node.values])

        if isinstance(node, ast.Compare):
            vals = [self._eval_expr(node.left, env, fn, call_stack=call_stack)]
            vals.extend(self._eval_expr(c, env, fn, call_stack=call_stack) for c in node.comparators)
            return _merge_taint_vals(vals)

        if isinstance(node, ast.IfExp):
            self._eval_expr(node.test, env, fn, call_stack=call_stack)
            tv = self._eval_expr(node.body, env, fn, call_stack=call_stack)
            fv = self._eval_expr(node.orelse, env, fn, call_stack=call_stack)
            return _merge_taint_vals((tv, fv), resolved_path=(tv.resolved_path and fv.resolved_path))

        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            elems = tuple(self._eval_expr(e, env, fn, call_stack=call_stack) for e in node.elts)
            merged = _merge_taint_vals(elems)
            return TaintVal(labels=merged.labels, tuple_elems=elems if isinstance(node, (ast.Tuple, ast.List)) else None)

        if isinstance(node, ast.Dict):
            vals: list[TaintVal] = []
            dfields: dict[str, TaintVal] = {}
            all_const_keys = True
            for k, v in zip(node.keys, node.values):
                vv = self._eval_expr(v, env, fn, call_stack=call_stack)
                vals.append(vv)
                if k is not None:
                    kv = self._eval_expr(k, env, fn, call_stack=call_stack)
                    vals.append(kv)
                    if isinstance(k, ast.Constant) and isinstance(k.value, (str, int)):
                        dfields[f"k:{k.value!r}"] = vv
                    else:
                        all_const_keys = False
                else:
                    all_const_keys = False
            merged = _merge_taint_vals(vals)
            return TaintVal(labels=merged.labels, dict_fields=(dfields if all_const_keys and dfields else None))

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            comp_env = env.clone()
            for gen in node.generators:
                iv = self._eval_expr(gen.iter, comp_env, fn, call_stack=call_stack)
                self._assign_target(gen.target, iv, comp_env, node.lineno, node.col_offset, fn)
                for ifc in gen.ifs:
                    self._eval_expr(ifc, comp_env, fn, call_stack=call_stack)
            return self._eval_expr(node.elt, comp_env, fn, call_stack=call_stack)

        if isinstance(node, ast.DictComp):
            comp_env = env.clone()
            for gen in node.generators:
                iv = self._eval_expr(gen.iter, comp_env, fn, call_stack=call_stack)
                self._assign_target(gen.target, iv, comp_env, node.lineno, node.col_offset, fn)
            kv = self._eval_expr(node.key, comp_env, fn, call_stack=call_stack)
            vv = self._eval_expr(node.value, comp_env, fn, call_stack=call_stack)
            return _merge_taint_vals((kv, vv))

        if isinstance(node, ast.Await):
            return self._eval_expr(node.value, env, fn, call_stack=call_stack)

        if isinstance(node, ast.Call):
            return self._eval_call(node, env, fn, call_stack=call_stack)

        return TaintVal()

    def _eval_call(
        self,
        node: ast.Call,
        env: _TaintEnv,
        fn: str,
        *,
        call_stack: tuple[str, ...],
    ) -> TaintVal:
        raw_dotted = _dotted_name(node.func)
        dotted = self._resolve_dotted(raw_dotted)
        attr_name = node.func.attr if isinstance(node.func, ast.Attribute) else (
            node.func.id if isinstance(node.func, ast.Name) else ""
        )

        # Evaluate arguments and keywords first
        arg_vals = [self._eval_expr(a, env, fn, call_stack=call_stack) for a in node.args]
        kw_vals = {
            (kw.arg or "**"): self._eval_expr(kw.value, env, fn, call_stack=call_stack)
            for kw in node.keywords
        }
        recv_val = (
            self._eval_expr(node.func.value, env, fn, call_stack=call_stack)
            if isinstance(node.func, ast.Attribute)
            else TaintVal()
        )

        # --- 1. Check Explicit Sources ---
        if dotted in ("input", "builtins.input", "raw_input"):
            return self._make_source("input", _unparse_short(node), node, fn, "Interactive stdin input()")
        if dotted in ("os.getenv", "os.environ.get", "sys.stdin.read", "sys.stdin.readline", "sys.stdin.readlines"):
            return self._make_source(dotted, _unparse_short(node), node, fn, f"External source '{dotted}'")
        if dotted in self.extra_sources or raw_dotted in self.extra_sources:
            return self._make_source("custom_source", _unparse_short(node), node, fn, f"Custom source '{dotted}'")
        parts = dotted.split(".")
        if parts and (parts[0] in _REQUEST_ROOTS or ".".join(parts[:2]) in _REQUEST_ROOTS):
            return self._make_source("request", _unparse_short(node), node, fn, f"HTTP request input '{_unparse_short(node)}'")

        # --- 2. Container Mutation Methods (list.append/extend, dict.update, set.add) ---
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            base = node.func.value.id
            if attr_name in ("append", "extend", "insert", "add", "update"):
                added = _merge_taint_vals(arg_vals + list(kw_vals.values()))
                if added.is_tainted():
                    step = TaintStep(
                        line=node.lineno, col=node.col_offset, kind="container_write",
                        symbol=f"{base}.{attr_name}(...)", detail=f"Mutated container '{base}' with tainted value", function=fn,
                    )
                    prev = env.vars.get(base, TaintVal())
                    env.vars[base] = _merge_taint_vals((prev, _step_taint_val(added, step)))
                return TaintVal()

        # --- 3. Path Normalization / Resolution (`Path.resolve()`, `os.path.realpath`, `os.path.abspath`) ---
        if attr_name == "resolve" and isinstance(node.func, ast.Attribute):
            step = TaintStep(
                line=node.lineno, col=node.col_offset, kind="expr",
                symbol=_unparse_short(node), detail="Canonicalized path via .resolve()", function=fn,
            )
            return _step_taint_val(recv_val, step, resolved_path=True)
        if dotted in ("os.path.realpath", "os.path.abspath", "realpath", "abspath") and arg_vals:
            step = TaintStep(
                line=node.lineno, col=node.col_offset, kind="expr",
                symbol=_unparse_short(node), detail=f"Canonicalized path via {dotted}", function=fn,
            )
            return _step_taint_val(arg_vals[0], step, resolved_path=True)

        # --- 4. Sanitizers ---
        if dotted in _SANITIZER_MAP or raw_dotted in _SANITIZER_MAP or dotted in self.extra_sanitizers or raw_dotted in self.extra_sanitizers:
            cats = _SANITIZER_MAP.get(dotted) or _SANITIZER_MAP.get(raw_dotted) or (_ALL_INJECTION_CATS | frozenset({"CUSTOM_SINK"}))
            merged_args = _merge_taint_vals(arg_vals + list(kw_vals.values()))
            if merged_args.is_tainted():
                step = TaintStep(
                    line=node.lineno, col=node.col_offset, kind="sanitizer",
                    symbol=dotted or raw_dotted, detail=f"Sanitized for {sorted(cats)} via '{dotted or raw_dotted}'", function=fn,
                )
                return _sanitize_taint_val(merged_args, cats, step)
            return TaintVal()

        # --- 5. Dangerous Sinks ---
        self._check_sinks(node, dotted, raw_dotted, attr_name, recv_val, arg_vals, kw_vals, fn)

        # --- 6. Interprocedural Call-Graph Dispatch (Same-Module User Function) ---
        callee = self._resolve_callee_name(node.func, fn)
        if callee and callee in self.functions and callee not in call_stack and len(call_stack) < MAX_CALL_DEPTH:
            return self._call_user_function(callee, node, arg_vals, kw_vals, fn, call_stack)

        # --- 7. String / Path / Collection Transform Propagation ---
        # `.format(...)`, `sep.join(...)`, `os.path.join(...)`, `Path(...)`, `str(...)`, `urllib.parse.urlparse(...)`
        all_inputs = [recv_val] + arg_vals + list(kw_vals.values())
        merged = _merge_taint_vals(all_inputs, resolved_path=False)
        if merged.is_tainted():
            if attr_name in ("format", "join", "replace", "strip", "lstrip", "rstrip", "lower", "upper", "encode", "decode", "split", "splitlines"):
                step = TaintStep(
                    line=node.lineno, col=node.col_offset, kind="expr",
                    symbol=_unparse_short(node), detail=f"Propagated through '.{attr_name}()'", function=fn,
                )
                return _step_taint_val(merged, step)
            if dotted in ("Path", "pathlib.Path", "os.path.join", "str", "bytes", "urllib.parse.urlparse", "urlparse", "json.dumps"):
                step = TaintStep(
                    line=node.lineno, col=node.col_offset, kind="expr",
                    symbol=_unparse_short(node), detail=f"Propagated through '{dotted}()'", function=fn,
                )
                return _step_taint_val(merged, step)
            return merged
        return TaintVal()

    def _call_user_function(
        self,
        callee: str,
        call_node: ast.Call,
        arg_vals: list[TaintVal],
        kw_vals: dict[str, TaintVal],
        caller_fn: str,
        call_stack: tuple[str, ...],
    ) -> TaintVal:
        fn_node = self.functions[callee]
        callee_env = _TaintEnv()

        params = fn_node.args.posonlyargs + fn_node.args.args
        # Skip `self`/`cls` if bound method call
        param_offset = 0
        if params and params[0].arg in ("self", "cls") and isinstance(call_node.func, ast.Attribute):
            param_offset = 1
        effective_params = params[param_offset:]

        for idx, p in enumerate(effective_params):
            val = TaintVal()
            if idx < len(arg_vals):
                val = arg_vals[idx]
            elif p.arg in kw_vals:
                val = kw_vals[p.arg]
            if val.is_tainted() or val.resolved_path:
                c_step = TaintStep(
                    line=call_node.lineno, col=call_node.col_offset, kind="call_arg",
                    symbol=f"{callee}(...)", detail=f"Passed as argument '{p.arg}' to '{callee}'", function=caller_fn,
                )
                p_step = TaintStep(
                    line=p.lineno, col=p.col_offset, kind="param",
                    symbol=p.arg, detail=f"Received in parameter '{p.arg}' of '{callee}'", function=callee,
                )
                callee_env.vars[p.arg] = _step_taint_val(_step_taint_val(val, c_step), p_step)

        for p in fn_node.args.kwonlyargs:
            if p.arg in kw_vals:
                val = kw_vals[p.arg]
                if val.is_tainted() or val.resolved_path:
                    c_step = TaintStep(
                        line=call_node.lineno, col=call_node.col_offset, kind="call_arg",
                        symbol=f"{callee}({p.arg}=...)", detail=f"Passed keyword '{p.arg}' to '{callee}'", function=caller_fn,
                    )
                    callee_env.vars[p.arg] = _step_taint_val(val, c_step)

        sig_key = (callee, callee_env.signature())
        if sig_key in self._summary_cache:
            return self._summary_cache[sig_key]

        self.functions_analyzed.add(callee)
        ret = self._exec_block(fn_node.body, callee_env, callee, call_stack=call_stack + (callee,))
        self._summary_cache[sig_key] = ret
        return ret

    def _emit_or_suppress(
        self,
        category: str,
        sink_call: str,
        node: ast.Call,
        val: TaintVal,
        fn: str,
        detail: str,
    ) -> None:
        if not val.is_tainted():
            return
        bad = val.unsanitized_for(category)
        if bad:
            for lb in bad:
                self._record_finding(
                    category=category,
                    sink_call=sink_call,
                    sink_line=node.lineno,
                    sink_col=node.col_offset,
                    function=fn,
                    label=lb,
                    detail=detail,
                )
        else:
            for lb in val.sanitized_only_for(category):
                san_steps = [s.detail for s in lb.steps if s.kind in ("sanitizer", "path_guard")]
                san_desc = san_steps[-1] if san_steps else f"sanitized_for_{category}"
                self._record_suppressed(
                    category=category,
                    sink_call=sink_call,
                    sink_line=node.lineno,
                    function=fn,
                    sanitizer=san_desc,
                    source_symbol=lb.source_symbol,
                    detail=f"Sanitized flow into {sink_call} suppressed ({san_desc})",
                )

    def _check_sinks(
        self,
        node: ast.Call,
        dotted: str,
        raw_dotted: str,
        attr_name: str,
        recv_val: TaintVal,
        arg_vals: list[TaintVal],
        kw_vals: dict[str, TaintVal],
        fn: str,
    ) -> None:
        # 1. SQL Injection
        if attr_name in _SQL_EXEC_METHODS or dotted in ("sqlalchemy.text", "text"):
            sql_arg = arg_vals[0] if arg_vals else kw_vals.get("sql", kw_vals.get("statement", TaintVal()))
            if sql_arg.is_tainted():
                self._emit_or_suppress(
                    "SQL_INJECTION", raw_dotted or attr_name, node, sql_arg, fn,
                    f"Tainted SQL string passed to '{raw_dotted or attr_name}()'",
                )
            elif len(arg_vals) >= 2 and arg_vals[1].is_tainted():
                # Safe parameterized SQL!
                for lb in arg_vals[1].labels:
                    self._record_suppressed(
                        category="SQL_INJECTION",
                        sink_call=raw_dotted or attr_name,
                        sink_line=node.lineno,
                        function=fn,
                        sanitizer="parameterized_sql",
                        source_symbol=lb.source_symbol,
                        detail="Tainted value safely bound as parameterized SQL query argument",
                    )
            return

        # 2. Command Injection
        if dotted in _ALWAYS_SHELL_FUNCS or raw_dotted in _ALWAYS_SHELL_FUNCS:
            cmd_val = arg_vals[0] if arg_vals else kw_vals.get("cmd", TaintVal())
            self._emit_or_suppress(
                "COMMAND_INJECTION", dotted or raw_dotted, node, cmd_val, fn,
                f"Tainted shell command passed to '{dotted or raw_dotted}()'",
            )
            return

        if dotted in _SUBPROCESS_FUNCS or raw_dotted in _SUBPROCESS_FUNCS:
            shell_kw = next((kw.value for kw in node.keywords if kw.arg == "shell"), None)
            shell_true = isinstance(shell_kw, ast.Constant) and bool(shell_kw.value) is True
            cmd_node = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "args"), None)
            cmd_val = arg_vals[0] if arg_vals else kw_vals.get("args", TaintVal())
            if shell_true:
                self._emit_or_suppress(
                    "COMMAND_INJECTION", dotted or raw_dotted, node, cmd_val, fn,
                    f"Tainted command passed to '{dotted or raw_dotted}(..., shell=True)'",
                )
            elif cmd_val.is_tainted():
                # Check if safe argv list with constant executable `["cmd", tainted]` (inline OR via variable)
                is_safe_argv_list = (
                    (
                        isinstance(cmd_node, (ast.List, ast.Tuple))
                        and len(cmd_node.elts) >= 1
                        and isinstance(cmd_node.elts[0], ast.Constant)
                        and isinstance(cmd_node.elts[0].value, str)
                    )
                    or (
                        cmd_val.tuple_elems is not None
                        and len(cmd_val.tuple_elems) >= 1
                        and not cmd_val.tuple_elems[0].is_tainted()
                    )
                )
                if is_safe_argv_list:
                    for lb in cmd_val.labels:
                        self._record_suppressed(
                            category="COMMAND_INJECTION",
                            sink_call=dotted or raw_dotted,
                            sink_line=node.lineno,
                            function=fn,
                            sanitizer="subprocess_argv_list_no_shell",
                            source_symbol=lb.source_symbol,
                            detail="Subprocess invoked with fixed argv[0] list and shell=False",
                        )
                else:
                    self._emit_or_suppress(
                        "COMMAND_INJECTION", dotted or raw_dotted, node, cmd_val, fn,
                        f"Tainted executable/command passed directly to '{dotted or raw_dotted}()'",
                    )
            return

        # 3. Path Traversal
        if dotted in _PATH_FUNCS or raw_dotted in _PATH_FUNCS:
            path_val = arg_vals[0] if arg_vals else kw_vals.get("file", kw_vals.get("path", TaintVal()))
            self._emit_or_suppress(
                "PATH_TRAVERSAL", dotted or raw_dotted, node, path_val, fn,
                f"Tainted filesystem path passed to '{dotted or raw_dotted}()' without resolve+prefix guard",
            )
            return
        if isinstance(node.func, ast.Attribute) and attr_name in _PATH_METHODS and recv_val.is_tainted():
            self._emit_or_suppress(
                "PATH_TRAVERSAL", f"{_unparse_short(node.func.value)}.{attr_name}", node, recv_val, fn,
                f"Tainted Path object used in '.{attr_name}()' without resolve+prefix guard",
            )
            return

        # 4. SSRF
        if dotted in _SSRF_FUNCS or raw_dotted in _SSRF_FUNCS:
            if dotted.endswith(".request") and len(arg_vals) >= 2:
                url_val = arg_vals[1]
            else:
                url_val = arg_vals[0] if arg_vals else kw_vals.get("url", TaintVal())
            self._emit_or_suppress(
                "SSRF", dotted or raw_dotted, node, url_val, fn,
                f"Tainted URL/host passed to outbound network request '{dotted or raw_dotted}()'",
            )
            return

        # 5. Unsafe Deserialization
        if dotted in _DESER_FUNCS or raw_dotted in _DESER_FUNCS:
            data_val = arg_vals[0] if arg_vals else TaintVal()
            self._emit_or_suppress(
                "UNSAFE_DESERIALIZATION", dotted or raw_dotted, node, data_val, fn,
                f"Tainted payload passed to unsafe deserializer '{dotted or raw_dotted}()'",
            )
            return

        # 6. Unsafe YAML load
        if dotted in ("yaml.load", "yaml.unsafe_load", "yaml.full_load"):
            data_val = arg_vals[0] if arg_vals else kw_vals.get("stream", TaintVal())
            loader_kw = next((kw.value for kw in node.keywords if kw.arg == "Loader"), None)
            has_safe_loader = (
                dotted == "yaml.load"
                and loader_kw is not None
                and any(tok in _dotted_name(loader_kw) for tok in ("SafeLoader", "CSafeLoader", "BaseLoader"))
            )
            if has_safe_loader and data_val.is_tainted():
                for lb in data_val.labels:
                    self._record_suppressed(
                        category="UNSAFE_YAML_LOAD",
                        sink_call=dotted,
                        sink_line=node.lineno,
                        function=fn,
                        sanitizer="yaml_safe_loader",
                        source_symbol=lb.source_symbol,
                        detail="yaml.load invoked with SafeLoader",
                    )
            else:
                self._emit_or_suppress(
                    "UNSAFE_YAML_LOAD", dotted, node, data_val, fn,
                    f"Tainted YAML passed to '{dotted}()' without SafeLoader",
                )
            return
        if dotted == "yaml.safe_load" and arg_vals and arg_vals[0].is_tainted():
            for lb in arg_vals[0].labels:
                self._record_suppressed(
                    category="UNSAFE_YAML_LOAD",
                    sink_call=dotted,
                    sink_line=node.lineno,
                    function=fn,
                    sanitizer="yaml_safe_load",
                    source_symbol=lb.source_symbol,
                    detail="Safe yaml.safe_load() used for untrusted YAML input",
                )
            return

        # 7. Code Injection
        if dotted in _CODE_EXEC_FUNCS or raw_dotted in _CODE_EXEC_FUNCS:
            code_val = arg_vals[0] if arg_vals else TaintVal()
            self._emit_or_suppress(
                "CODE_INJECTION", dotted or raw_dotted, node, code_val, fn,
                f"Tainted expression passed to dynamic execution sink '{dotted or raw_dotted}()'",
            )
            return

        # 8. XSS
        if dotted in _XSS_FUNCS or raw_dotted in _XSS_FUNCS:
            html_val = arg_vals[0] if arg_vals else TaintVal()
            self._emit_or_suppress(
                "XSS", dotted or raw_dotted, node, html_val, fn,
                f"Unescaped tainted HTML/template string passed to '{dotted or raw_dotted}()'",
            )
            return

        # 9. Custom user-supplied sinks
        if dotted in self.extra_sinks or raw_dotted in self.extra_sinks:
            merged = _merge_taint_vals(arg_vals + list(kw_vals.values()))
            self._emit_or_suppress(
                "CUSTOM_SINK", dotted or raw_dotted, node, merged, fn,
                f"Tainted argument reached custom sink '{dotted or raw_dotted}()'",
            )


def solve_python_ast_taint_audit(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    source = _as_str(params.get("source") if "source" in params else params.get("code"), "source", max_len=MAX_SOURCE_CHARS)
    taint_params = _as_bool(params.get("taint_params"), "taint_params", default=True)
    extra_sources = _as_str_list(params.get("extra_sources"), "extra_sources")
    extra_sinks = _as_str_list(params.get("extra_sinks"), "extra_sinks")
    extra_sanitizers = _as_str_list(params.get("extra_sanitizers"), "extra_sanitizers")
    untainted_params = _as_str_list(params.get("untainted_params"), "untainted_params")

    tree, stats = _safe_parse_python(source)
    analyzer = _PythonAstTaintAnalyzer(
        tree,
        taint_params=taint_params,
        extra_sources=extra_sources,
        extra_sinks=extra_sinks,
        extra_sanitizers=extra_sanitizers,
        untainted_params=untainted_params,
    )
    res = analyzer.run()
    res["ast_stats"] = stats
    return res


# ===========================================================================
# MODE 2: `interval_abstract_interp`
# Sound Cousot-Cousot Interval + Zone/DBM + Exact Rational SSA Affine Domain
# ===========================================================================
@dataclasses.dataclass(frozen=True)
class Interval:
    """Exact integer interval [lo, hi] where lo=None means -inf, hi=None means +inf."""

    lo: int | None
    hi: int | None
    is_bottom: bool = False

    @staticmethod
    def bottom() -> "Interval":
        return _IV_BOTTOM

    @staticmethod
    def top() -> "Interval":
        return _IV_TOP

    @staticmethod
    def const(c: int) -> "Interval":
        return Interval(c, c)

    @staticmethod
    def make(lo: int | None, hi: int | None) -> "Interval":
        if lo is not None and hi is not None and lo > hi:
            return _IV_BOTTOM
        if lo is not None and lo < -MAX_WIDEN_FINITE:
            lo = None
        if hi is not None and hi > MAX_WIDEN_FINITE:
            hi = None
        return Interval(lo, hi)

    def contains(self, x: int) -> bool:
        if self.is_bottom:
            return False
        if self.lo is not None and x < self.lo:
            return False
        if self.hi is not None and x > self.hi:
            return False
        return True

    def is_subset_of(self, other: "Interval") -> bool:
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        lo_ok = (other.lo is None) or (self.lo is not None and self.lo >= other.lo)
        hi_ok = (other.hi is None) or (self.hi is not None and self.hi <= other.hi)
        return lo_ok and hi_ok

    def join(self, other: "Interval") -> "Interval":
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        lo = None if (self.lo is None or other.lo is None) else min(self.lo, other.lo)
        hi = None if (self.hi is None or other.hi is None) else max(self.hi, other.hi)
        return Interval.make(lo, hi)

    def meet(self, other: "Interval") -> "Interval":
        if self.is_bottom or other.is_bottom:
            return _IV_BOTTOM
        lo = other.lo if self.lo is None else (self.lo if other.lo is None else max(self.lo, other.lo))
        hi = other.hi if self.hi is None else (self.hi if other.hi is None else min(self.hi, other.hi))
        return Interval.make(lo, hi)

    def widen(self, other: "Interval", thresholds: Sequence[int] = ()) -> "Interval":
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        # Lower bound
        if self.lo is None or other.lo is None:
            new_lo: int | None = None
        elif other.lo < self.lo:
            cands = [t for t in thresholds if t <= other.lo]
            new_lo = max(cands) if cands else None
        else:
            new_lo = self.lo
        # Upper bound
        if self.hi is None or other.hi is None:
            new_hi: int | None = None
        elif other.hi > self.hi:
            cands = [t for t in thresholds if t >= other.hi]
            new_hi = min(cands) if cands else None
        else:
            new_hi = self.hi
        return Interval.make(new_lo, new_hi)

    def narrow(self, other: "Interval") -> "Interval":
        if self.is_bottom or other.is_bottom:
            return _IV_BOTTOM
        new_lo = other.lo if self.lo is None else self.lo
        new_hi = other.hi if self.hi is None else self.hi
        return Interval.make(new_lo, new_hi)

    def to_dict(self) -> dict[str, Any]:
        if self.is_bottom:
            return {"lo": None, "hi": None, "empty": True, "repr": "EMPTY"}
        lo_s = "-inf" if self.lo is None else str(self.lo)
        hi_s = "+inf" if self.hi is None else str(self.hi)
        return {
            "lo": self.lo,
            "hi": self.hi,
            "unbounded_lo": self.lo is None,
            "unbounded_hi": self.hi is None,
            "repr": f"[{lo_s}, {hi_s}]",
        }


_IV_BOTTOM = Interval(None, None, is_bottom=True)
_IV_TOP = Interval(None, None, is_bottom=False)


def _iv_add(a: Interval, b: Interval) -> Interval:
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM
    lo = None if (a.lo is None or b.lo is None) else a.lo + b.lo
    hi = None if (a.hi is None or b.hi is None) else a.hi + b.hi
    return Interval.make(lo, hi)


def _iv_neg(a: Interval) -> Interval:
    if a.is_bottom:
        return _IV_BOTTOM
    lo = None if a.hi is None else -a.hi
    hi = None if a.lo is None else -a.lo
    return Interval.make(lo, hi)


def _iv_sub(a: Interval, b: Interval) -> Interval:
    return _iv_add(a, _iv_neg(b))


def _mul_end(x: int | None, y: int | None, x_sign: int, y_sign: int) -> int | None:
    if x == 0 or y == 0:
        return 0
    if x is not None and y is not None:
        return x * y
    sx = (1 if x > 0 else -1) if x is not None else x_sign
    sy = (1 if y > 0 else -1) if y is not None else y_sign
    return None if (sx * sy == 0) else (MAX_WIDEN_FINITE + 1 if sx * sy > 0 else -(MAX_WIDEN_FINITE + 1))


def _iv_mul(a: Interval, b: Interval) -> Interval:
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM
    if (a.lo == 0 and a.hi == 0) or (b.lo == 0 and b.hi == 0):
        return Interval.const(0)
    vals: list[int | None] = []
    for xv, xs in ((a.lo, -1), (a.hi, 1)):
        for yv, ys in ((b.lo, -1), (b.hi, 1)):
            vals.append(_mul_end(xv, yv, xs, ys))
    lo = min(v for v in vals if v is not None) if all(v is not None for v in vals) else None
    hi = max(v for v in vals if v is not None) if all(v is not None for v in vals) else None
    # Preserve exact boundedness if any endpoint is +/-inf sentinel
    has_neg_inf = any(v is not None and v < -MAX_WIDEN_FINITE for v in vals)
    has_pos_inf = any(v is not None and v > MAX_WIDEN_FINITE for v in vals)
    finite_vals = [v for v in vals if v is not None and abs(v) <= MAX_WIDEN_FINITE]
    lo = None if has_neg_inf else (min(finite_vals) if finite_vals else None)
    hi = None if has_pos_inf else (max(finite_vals) if finite_vals else None)
    return Interval.make(lo, hi)


def _iv_floordiv_nonzero(a: Interval, b: Interval) -> Interval:
    """Sound Python floor division `a // b` assuming 0 is NOT in b (either b.lo >= 1 or b.hi <= -1)."""
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM
    if b.lo is not None and b.lo >= 1:
        # Positive divisor: 1 <= c <= y <= d
        c, d = b.lo, b.hi
        lo_cands: list[int | None] = []
        hi_cands: list[int | None] = []
        # Min over x, y
        if a.lo is None:
            lo_cands.append(None)
        else:
            lo_cands.append(a.lo // c)
            if d is not None:
                lo_cands.append(a.lo // d)
            else:
                lo_cands.append(0 if a.lo >= 0 else -1)
        # Max over x, y
        if a.hi is None:
            hi_cands.append(None)
        else:
            hi_cands.append(a.hi // c)
            if d is not None:
                hi_cands.append(a.hi // d)
            else:
                hi_cands.append(0 if a.hi >= 0 else -1)
        new_lo = None if any(v is None for v in lo_cands) else min(v for v in lo_cands if v is not None)
        new_hi = None if any(v is None for v in hi_cands) else max(v for v in hi_cands if v is not None)
        return Interval.make(new_lo, new_hi)

    if b.hi is not None and b.hi <= -1:
        # Negative divisor: c <= y <= d <= -1
        c, d = b.lo, b.hi
        lo_cands = []
        hi_cands = []
        if a.hi is None:
            lo_cands.append(None)
        else:
            lo_cands.append(a.hi // d)
            if c is not None:
                lo_cands.append(a.hi // c)
            else:
                lo_cands.append(-1 if a.hi > 0 else 0)
        if a.lo is None:
            hi_cands.append(None)
        else:
            hi_cands.append(a.lo // d)
            if c is not None:
                hi_cands.append(a.lo // c)
            else:
                hi_cands.append(-1 if a.lo > 0 else 0)
        new_lo = None if any(v is None for v in lo_cands) else min(v for v in lo_cands if v is not None)
        new_hi = None if any(v is None for v in hi_cands) else max(v for v in hi_cands if v is not None)
        return Interval.make(new_lo, new_hi)

    return _IV_TOP


def _iv_floordiv(a: Interval, b: Interval, *, b_nonzero: bool = False) -> tuple[Interval, bool]:
    """Return (result_interval, may_div_by_zero)."""
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM, False
    may_zero = b.contains(0) and not b_nonzero
    if b.lo == 0 and b.hi == 0:
        return _IV_BOTTOM, True
    parts: list[Interval] = []
    neg_b = b.meet(Interval(None, -1))
    pos_b = b.meet(Interval(1, None))
    if not neg_b.is_bottom:
        parts.append(_iv_floordiv_nonzero(a, neg_b))
    if not pos_b.is_bottom:
        parts.append(_iv_floordiv_nonzero(a, pos_b))
    res = _IV_BOTTOM
    for p in parts:
        res = res.join(p)
    return res, may_zero


def _iv_mod(a: Interval, b: Interval, *, b_nonzero: bool = False) -> tuple[Interval, bool]:
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM, False
    may_zero = b.contains(0) and not b_nonzero
    if b.lo == 0 and b.hi == 0:
        return _IV_BOTTOM, True
    if a.lo is not None and a.hi is not None and a.lo == a.hi and b.lo is not None and b.hi is not None and b.lo == b.hi:
        return Interval.const(a.lo % b.lo), False
    parts: list[Interval] = []
    pos_b = b.meet(Interval(1, None))
    if not pos_b.is_bottom:
        if a.lo is not None and a.hi is not None and a.lo >= 0 and pos_b.lo is not None and a.hi < pos_b.lo:
            parts.append(a)
        else:
            parts.append(Interval.make(0, None if pos_b.hi is None else pos_b.hi - 1))
    neg_b = b.meet(Interval(None, -1))
    if not neg_b.is_bottom:
        parts.append(Interval.make(None if neg_b.lo is None else neg_b.lo + 1, 0))
    res = _IV_BOTTOM
    for p in parts:
        res = res.join(p)
    return res, may_zero


def _iv_abs(a: Interval) -> Interval:
    if a.is_bottom:
        return _IV_BOTTOM
    if a.lo is not None and a.lo >= 0:
        return a
    if a.hi is not None and a.hi <= 0:
        return _iv_neg(a)
    hi = None if (a.lo is None or a.hi is None) else max(abs(a.lo), abs(a.hi))
    return Interval.make(0, hi)


def _iv_bitand(a: Interval, b: Interval) -> Interval:
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM
    if a.lo == a.hi and a.lo is not None and b.lo == b.hi and b.lo is not None:
        return Interval.const(a.lo & b.lo)
    if a.lo is not None and a.lo >= 0 and b.lo is not None and b.lo >= 0:
        hi = a.hi if b.hi is None else (b.hi if a.hi is None else min(a.hi, b.hi))
        return Interval.make(0, hi)
    if b.lo is not None and b.lo >= 0 and b.hi is not None:
        return Interval.make(0, b.hi)
    if a.lo is not None and a.lo >= 0 and a.hi is not None:
        return Interval.make(0, a.hi)
    return _IV_TOP


def _iv_rshift(a: Interval, b: Interval) -> Interval:
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM
    if b.lo is None or b.lo < 0:
        return _IV_TOP
    if b.hi is not None and b.hi <= 64 and b.lo == b.hi:
        return _iv_floordiv_nonzero(a, Interval.const(1 << b.lo))
    c1 = _iv_floordiv_nonzero(a, Interval.const(1 << min(b.lo, 62)))
    if b.hi is not None:
        c2 = _iv_floordiv_nonzero(a, Interval.const(1 << min(b.hi, 62)))
        return c1.join(c2)
    return c1.join(Interval.make(-1 if (a.lo is None or a.lo < 0) else 0, 0))


def _iv_lshift(a: Interval, b: Interval) -> Interval:
    if a.is_bottom or b.is_bottom:
        return _IV_BOTTOM
    if b.lo is None or b.lo < 0:
        return _IV_TOP
    if b.hi is None or b.hi > 60:
        return _IV_TOP
    return _iv_mul(a, Interval.make(1 << b.lo, 1 << b.hi))


# --- Exact Rational Affine Form for Sound Symbolic Bounds ---
@dataclasses.dataclass(frozen=True)
class AffineForm:
    """Exact rational affine expression: const + sum(coeff * ssa_var)."""

    terms: tuple[tuple[str, Fraction], ...]
    const: Fraction

    @staticmethod
    def from_const(c: int | Fraction) -> "AffineForm":
        return AffineForm((), Fraction(c))

    @staticmethod
    def from_var(sym: str) -> "AffineForm":
        return AffineForm(((sym, Fraction(1)),), Fraction(0))

    def as_dict(self) -> dict[str, Fraction]:
        return dict(self.terms)

    def add(self, other: "AffineForm") -> "AffineForm":
        d = self.as_dict()
        for k, v in other.terms:
            nv = d.get(k, Fraction(0)) + v
            if nv == 0:
                d.pop(k, None)
            else:
                d[k] = nv
        return AffineForm(tuple(sorted(d.items())), self.const + other.const)

    def scale(self, factor: Fraction) -> "AffineForm":
        if factor == 0:
            return AffineForm.from_const(0)
        return AffineForm(
            tuple((k, v * factor) for k, v in self.terms),
            self.const * factor,
        )

    def sub(self, other: "AffineForm") -> "AffineForm":
        return self.add(other.scale(Fraction(-1)))


def _ceil_frac(f: Fraction) -> int:
    return -((-f.numerator) // f.denominator)


def _floor_frac(f: Fraction) -> int:
    return f.numerator // f.denominator


def _eval_affine_bounds(
    lo_form: AffineForm,
    hi_form: AffineForm,
    ssa_intervals: Mapping[str, Interval],
    ssa_dbm: Mapping[tuple[str, str], int],
) -> Interval:
    """Soundly bound integer value satisfying `lo_form <= val <= hi_form` using box + DBM."""
    def _min_form(form: AffineForm) -> int | None:
        # Check exact 2-var difference `a * (x - y) + c` against DBM first
        if len(form.terms) == 2:
            (v1, c1), (v2, c2) = form.terms
            if c1 == -c2:
                # c1 > 0: c1*(v1 - v2) + const >= c1*(-DBM[v2, v1]) + const
                if c1 > 0 and (v2, v1) in ssa_dbm:
                    val = c1 * Fraction(-ssa_dbm[(v2, v1)]) + form.const
                    box = _min_box(form)
                    cand = _ceil_frac(val)
                    return cand if box is None else max(box, cand)
                if c2 > 0 and (v1, v2) in ssa_dbm:
                    val = c2 * Fraction(-ssa_dbm[(v1, v2)]) + form.const
                    box = _min_box(form)
                    cand = _ceil_frac(val)
                    return cand if box is None else max(box, cand)
        return _min_box(form)

    def _max_form(form: AffineForm) -> int | None:
        if len(form.terms) == 2:
            (v1, c1), (v2, c2) = form.terms
            if c1 == -c2:
                if c1 > 0 and (v1, v2) in ssa_dbm:
                    val = c1 * Fraction(ssa_dbm[(v1, v2)]) + form.const
                    box = _max_box(form)
                    cand = _floor_frac(val)
                    return cand if box is None else min(box, cand)
                if c2 > 0 and (v2, v1) in ssa_dbm:
                    val = c2 * Fraction(ssa_dbm[(v2, v1)]) + form.const
                    box = _max_box(form)
                    cand = _floor_frac(val)
                    return cand if box is None else min(box, cand)
        return _max_box(form)

    def _min_box(form: AffineForm) -> int | None:
        total = form.const
        for sym, coeff in form.terms:
            iv = ssa_intervals.get(sym, _IV_TOP)
            if iv.is_bottom:
                return None
            if coeff > 0:
                if iv.lo is None:
                    return None
                total += coeff * iv.lo
            else:
                if iv.hi is None:
                    return None
                total += coeff * iv.hi
        return _ceil_frac(total)

    def _max_box(form: AffineForm) -> int | None:
        total = form.const
        for sym, coeff in form.terms:
            iv = ssa_intervals.get(sym, _IV_TOP)
            if iv.is_bottom:
                return None
            if coeff > 0:
                if iv.hi is None:
                    return None
                total += coeff * iv.hi
            else:
                if iv.lo is None:
                    return None
                total += coeff * iv.lo
        return _floor_frac(total)

    return Interval.make(_min_form(lo_form), _max_form(hi_form))


class _AbsState:
    """Abstract state combining Intervals, Zone/DBM, Nonzero set, and SSA Affine Envelopes."""

    def __init__(self, *, reachable: bool = True) -> None:
        self.reachable = reachable
        self.intervals: dict[str, Interval] = {}
        self.arrays: dict[str, int] = {}
        self.nonzero: set[str] = set()
        self.dbm: dict[tuple[str, str], int] = {}
        self.ssa_ver: dict[str, int] = {}
        self.ssa_intervals: dict[str, Interval] = {}
        self.ssa_dbm: dict[tuple[str, str], int] = {}
        self.affine: dict[str, tuple[AffineForm, AffineForm]] = {}

    def clone(self) -> "_AbsState":
        st = _AbsState(reachable=self.reachable)
        st.intervals = dict(self.intervals)
        st.arrays = dict(self.arrays)
        st.nonzero = set(self.nonzero)
        st.dbm = dict(self.dbm)
        st.ssa_ver = dict(self.ssa_ver)
        st.ssa_intervals = dict(self.ssa_intervals)
        st.ssa_dbm = dict(self.ssa_dbm)
        st.affine = dict(self.affine)
        return st

    def _ssa_name(self, var: str) -> str:
        return f"{var}@{self.ssa_ver.get(var, 0)}"

    def assign(
        self,
        var: str,
        iv: Interval,
        *,
        aff: tuple[AffineForm, AffineForm] | None = None,
        is_nonzero: bool = False,
    ) -> None:
        if iv.is_bottom:
            self.reachable = False
            return
        self.intervals[var] = iv
        if is_nonzero or not iv.contains(0):
            self.nonzero.add(var)
        else:
            self.nonzero.discard(var)
        # Drop old DBM edges involving `var`
        for k in [edge for edge in self.dbm if edge[0] == var or edge[1] == var]:
            del self.dbm[k]
        # Allocate fresh SSA version so existing affine formulas referencing old `var@k` stay sound!
        nv = self.ssa_ver.get(var, 0) + 1
        self.ssa_ver[var] = nv
        sname = f"{var}@{nv}"
        self.ssa_intervals[sname] = iv
        if aff is not None:
            self.affine[var] = aff
        else:
            self.affine[var] = (AffineForm.from_var(sname), AffineForm.from_var(sname))

    def set_initial(self, var: str, iv: Interval) -> None:
        self.intervals[var] = iv
        if not iv.contains(0):
            self.nonzero.add(var)
        self.ssa_ver[var] = 0
        sname = f"{var}@0"
        self.ssa_intervals[sname] = iv
        self.affine[var] = (AffineForm.from_var(sname), AffineForm.from_var(sname))

    def add_dbm_constraint(self, u: str, v: str, bound: int) -> None:
        """Record `u - v <= bound`, tighten intervals, and close transitivity."""
        if not self.reachable:
            return
        if u == v:
            if bound < 0:
                self.reachable = False
            return
        prev = self.dbm.get((u, v))
        if prev is not None and prev <= bound:
            return
        if len({x for pair in self.dbm for x in pair} | {u, v}) <= MAX_DBM_VARS:
            self.dbm[(u, v)] = bound
            # Also record on current SSA symbols
            su, sv = self._ssa_name(u), self._ssa_name(v)
            prev_s = self.ssa_dbm.get((su, sv))
            if prev_s is None or bound < prev_s:
                self.ssa_dbm[(su, sv)] = bound
            # Check contradiction u - v <= b1 and v - u <= b2 => 0 <= b1 + b2
            rev = self.dbm.get((v, u))
            if rev is not None and bound + rev < 0:
                self.reachable = False
                return
            # 1-hop transitive closure
            new_edges: list[tuple[str, str, int]] = []
            for (a, b), c in list(self.dbm.items()):
                if b == u and a != v:
                    new_edges.append((a, v, c + bound))
                if a == v and b != u:
                    new_edges.append((u, b, bound + c))
            for a, b, c in new_edges:
                if abs(c) <= MAX_WIDEN_FINITE:
                    p2 = self.dbm.get((a, b))
                    if p2 is None or c < p2:
                        self.dbm[(a, b)] = c
                        sa, sb = self._ssa_name(a), self._ssa_name(b)
                        ps2 = self.ssa_dbm.get((sa, sb))
                        if ps2 is None or c < ps2:
                            self.ssa_dbm[(sa, sb)] = c
                        rev2 = self.dbm.get((b, a))
                        if rev2 is not None and c + rev2 < 0:
                            self.reachable = False
                            return

        # Propagate `u - v <= bound` into intervals: u <= v + bound, v >= u - bound
        iv_u = self.intervals.get(u, _IV_TOP)
        iv_v = self.intervals.get(v, _IV_TOP)
        if iv_v.hi is not None:
            iv_u = iv_u.meet(Interval.make(None, iv_v.hi + bound))
        if iv_u.lo is not None:
            iv_v = iv_v.meet(Interval.make(iv_u.lo - bound, None))
        if iv_u.is_bottom or iv_v.is_bottom:
            self.reachable = False
            return
        self.intervals[u] = iv_u
        self.intervals[v] = iv_v
        self.ssa_intervals[self._ssa_name(u)] = iv_u
        self.ssa_intervals[self._ssa_name(v)] = iv_v

    def refine_var(self, var: str, iv: Interval) -> None:
        if not self.reachable:
            return
        cur = self.intervals.get(var, _IV_TOP)
        new_iv = cur.meet(iv)
        if new_iv.is_bottom:
            self.reachable = False
            return
        self.intervals[var] = new_iv
        self.ssa_intervals[self._ssa_name(var)] = new_iv
        if not new_iv.contains(0):
            self.nonzero.add(var)

    def is_leq(self, other: "_AbsState") -> bool:
        if not self.reachable:
            return True
        if not other.reachable:
            return False
        for v, iv in self.intervals.items():
            if not iv.is_subset_of(other.intervals.get(v, _IV_BOTTOM)):
                return False
        return True

    def join(self, other: "_AbsState") -> "_AbsState":
        if not self.reachable:
            return other.clone()
        if not other.reachable:
            return self.clone()
        out = _AbsState(reachable=True)
        for v in set(self.intervals) | set(other.intervals):
            iv1 = self.intervals.get(v, _IV_TOP)
            iv2 = other.intervals.get(v, _IV_TOP)
            out.intervals[v] = iv1.join(iv2)
            out.ssa_ver[v] = max(self.ssa_ver.get(v, 0), other.ssa_ver.get(v, 0)) + 1
            sname = f"{v}@{out.ssa_ver[v]}"
            out.ssa_intervals[sname] = out.intervals[v]
            # Keep affine envelope only if identical on both branches
            if v in self.affine and v in other.affine and self.affine[v] == other.affine[v]:
                out.affine[v] = self.affine[v]
                # Preserve referenced ssa intervals via join
                for form in out.affine[v]:
                    for sym, _ in form.terms:
                        s1 = self.ssa_intervals.get(sym, _IV_TOP)
                        s2 = other.ssa_intervals.get(sym, _IV_TOP)
                        out.ssa_intervals[sym] = s1.join(s2)
            else:
                out.affine[v] = (AffineForm.from_var(sname), AffineForm.from_var(sname))
        # Join DBM (intersection of constraint keys, max of upper bounds)
        for edge in set(self.dbm) & set(other.dbm):
            out.dbm[edge] = max(self.dbm[edge], other.dbm[edge])
            su, sv = out._ssa_name(edge[0]), out._ssa_name(edge[1])
            out.ssa_dbm[(su, sv)] = out.dbm[edge]
        for k in set(self.arrays) & set(other.arrays):
            if self.arrays[k] == other.arrays[k]:
                out.arrays[k] = self.arrays[k]
        out.nonzero = self.nonzero & other.nonzero
        return out

    def widen(self, other: "_AbsState", thresholds: Sequence[int]) -> "_AbsState":
        if not self.reachable:
            return other.clone()
        if not other.reachable:
            return self.clone()
        out = _AbsState(reachable=True)
        for v in set(self.intervals) | set(other.intervals):
            iv1 = self.intervals.get(v, _IV_BOTTOM)
            iv2 = other.intervals.get(v, _IV_BOTTOM)
            w = iv1.widen(iv2, thresholds)
            out.intervals[v] = w
            out.ssa_ver[v] = max(self.ssa_ver.get(v, 0), other.ssa_ver.get(v, 0)) + 1
            sname = f"{v}@{out.ssa_ver[v]}"
            out.ssa_intervals[sname] = w
            out.affine[v] = (AffineForm.from_var(sname), AffineForm.from_var(sname))
        for edge in set(self.dbm) & set(other.dbm):
            if other.dbm[edge] <= self.dbm[edge]:
                out.dbm[edge] = self.dbm[edge]
                out.ssa_dbm[(out._ssa_name(edge[0]), out._ssa_name(edge[1]))] = self.dbm[edge]
        for k in set(self.arrays) & set(other.arrays):
            if self.arrays[k] == other.arrays[k]:
                out.arrays[k] = self.arrays[k]
        out.nonzero = self.nonzero & other.nonzero
        return out

    def narrow(self, other: "_AbsState") -> "_AbsState":
        if not self.reachable or not other.reachable:
            return _AbsState(reachable=False)
        out = self.clone()
        for v in set(self.intervals) & set(other.intervals):
            n_iv = self.intervals[v].narrow(other.intervals[v])
            out.intervals[v] = n_iv
            out.ssa_intervals[out._ssa_name(v)] = n_iv
        return out


class _IntervalAbstractInterpreter:
    """Cousot-Cousot Interval + Zone/DBM + Affine Abstract Interpreter."""

    def __init__(
        self,
        tree: ast.Module,
        *,
        function_name: str | None = None,
        int_width: str = "unbounded",
        initial_intervals: Mapping[str, Interval] | None = None,
        array_bounds: Mapping[str, int] | None = None,
        preconditions: Sequence[str] = (),
        allow_negative_index: bool = False,
        max_widen_iters: int = 16,
        check_intermediate_overflow: bool = True,
    ) -> None:
        self.tree = tree
        self.function_name = function_name
        self.int_width = int_width
        lo_w, hi_w = INT_WIDTH_RANGES[int_width]
        self.width_interval = Interval.make(lo_w, hi_w) if (lo_w is not None or hi_w is not None) else None
        self.initial_intervals = dict(initial_intervals or {})
        self.array_bounds = dict(array_bounds or {})
        self.preconditions = list(preconditions)
        self.allow_negative_index = allow_negative_index
        self.max_widen_iters = max_widen_iters
        self.check_intermediate_overflow = check_intermediate_overflow

        self.violations: list[dict[str, Any]] = []
        self._violation_keys: set[tuple[str, int, str]] = set()
        self.program_points: list[dict[str, Any]] = []
        self.widening_applied = False
        self.loop_iterations = 0
        self.thresholds: list[int] = self._extract_thresholds()

    def _extract_thresholds(self) -> list[int]:
        pts: set[int] = {0, 1, -1}
        if self.width_interval is not None:
            if self.width_interval.lo is not None:
                pts.update({self.width_interval.lo, self.width_interval.lo + 1})
            if self.width_interval.hi is not None:
                pts.update({self.width_interval.hi - 1, self.width_interval.hi})
        for n in self.array_bounds.values():
            pts.update({0, n - 1, n})
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
                if abs(node.value) <= MAX_WIDEN_FINITE:
                    pts.update({node.value - 1, node.value, node.value + 1})
        return sorted(pts)

    def _select_target(self) -> tuple[str, list[str], list[ast.stmt]]:
        funcs = [n for n in self.tree.body if isinstance(n, ast.FunctionDef)]
        if self.function_name:
            for f in funcs:
                if f.name == self.function_name:
                    params = [a.arg for a in f.args.args if a.arg not in ("self", "cls")]
                    return f.name, params, f.body
            raise ValueError(f"Function '{self.function_name}' not found in source")
        if funcs:
            f = funcs[0]
            params = [a.arg for a in f.args.args if a.arg not in ("self", "cls")]
            return f.name, params, f.body
        return "<module>", [], list(self.tree.body)

    def run(self) -> dict[str, Any]:
        fn_name, params, body = self._select_target()
        state = _AbsState(reachable=True)
        for arr_name, arr_len in self.array_bounds.items():
            state.arrays[arr_name] = arr_len

        default_iv = self.width_interval if self.width_interval is not None else _IV_TOP
        for p in params:
            if p in self.array_bounds:
                continue
            iv = self.initial_intervals.get(p, default_iv)
            state.set_initial(p, iv)
        for k, iv in self.initial_intervals.items():
            if k not in state.intervals and k not in self.array_bounds:
                state.set_initial(k, iv)

        # Apply preconditions as initial refinements
        for pre in self.preconditions:
            pre_ast = _safe_parse_expr(pre)
            state = self._refine_cond(state, pre_ast, truth=True)

        if not state.reachable:
            raise ValueError("Preconditions and initial_intervals are mutually contradictory (empty domain)")

        end_state, ret_iv = self._exec_block(body, state, fn_name, record=True)

        no_div0 = not any(v["kind"] == "DIVISION_BY_ZERO" for v in self.violations)
        no_ovf = not any(v["kind"] in ("INTEGER_OVERFLOW", "INTEGER_UNDERFLOW") for v in self.violations)
        no_oob = not any(v["kind"] == "ARRAY_OUT_OF_BOUNDS" for v in self.violations)

        final_ivs = {k: iv.to_dict() for k, iv in sorted(end_state.intervals.items())}
        if ret_iv is not None and not ret_iv.is_bottom:
            final_ivs["__return__"] = ret_iv.to_dict()

        return {
            "ok": True,
            "mode": "interval_abstract_interp",
            "function": fn_name,
            "int_width": self.int_width,
            "allowed_int_range": self.width_interval.to_dict() if self.width_interval else None,
            "proven_safe": len(self.violations) == 0,
            "violations_count": len(self.violations),
            "violations": self.violations,
            "properties_proved": {
                "no_division_by_zero": no_div0,
                "no_integer_overflow": no_ovf,
                "no_array_oob": no_oob,
            },
            "final_intervals": final_ivs,
            "program_points": self.program_points,
            "widening_applied": self.widening_applied,
            "loop_iterations": self.loop_iterations,
        }

    def _record_violation(
        self,
        *,
        kind: str,
        node: ast.AST,
        observed: Interval,
        allowed: Interval | None,
        state: _AbsState,
        detail: str,
    ) -> None:
        expr_s = _unparse_short(node)
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        key = (kind, line, expr_s)
        if key in self._violation_keys:
            return
        self._violation_keys.add(key)

        hint: dict[str, Any] = {}
        for v, iv in sorted(state.intervals.items()):
            if iv.lo is not None or iv.hi is not None:
                hint[v] = iv.to_dict()["repr"]
        if kind == "INTEGER_OVERFLOW" and observed.hi is not None:
            hint["max_observed_value"] = observed.hi
        elif kind == "INTEGER_UNDERFLOW" and observed.lo is not None:
            hint["min_observed_value"] = observed.lo
        elif kind == "DIVISION_BY_ZERO":
            hint["zero_divisor_reachable"] = True
        elif kind == "ARRAY_OUT_OF_BOUNDS":
            hint["observed_index_range"] = observed.to_dict()["repr"]

        self.violations.append({
            "kind": kind,
            "line": line,
            "col": col,
            "expression": expr_s,
            "observed_interval": observed.to_dict(),
            "allowed_interval": allowed.to_dict() if allowed else None,
            "counterexample_hint": hint,
            "detail": detail,
        })

    def _check_width(self, iv: Interval, node: ast.AST, state: _AbsState, *, record: bool) -> None:
        if not record or self.width_interval is None or iv.is_bottom:
            return
        w = self.width_interval
        if w.hi is not None and (iv.hi is None or iv.hi > w.hi):
            self._record_violation(
                kind="INTEGER_OVERFLOW",
                node=node,
                observed=iv,
                allowed=w,
                state=state,
                detail=(
                    f"Expression '{_unparse_short(node)}' can reach {iv.to_dict()['repr']}, "
                    f"exceeding {self.int_width} maximum {w.hi}"
                ),
            )
        if w.lo is not None and (iv.lo is None or iv.lo < w.lo):
            self._record_violation(
                kind="INTEGER_UNDERFLOW",
                node=node,
                observed=iv,
                allowed=w,
                state=state,
                detail=(
                    f"Expression '{_unparse_short(node)}' can reach {iv.to_dict()['repr']}, "
                    f"below {self.int_width} minimum {w.lo}"
                ),
            )

    def _eval_expr(
        self, node: ast.expr, state: _AbsState, *, record: bool
    ) -> tuple[Interval, tuple[AffineForm, AffineForm] | None]:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                c = int(node.value)
                return Interval.const(c), (AffineForm.from_const(c), AffineForm.from_const(c))
            if isinstance(node.value, int):
                c = node.value
                return Interval.const(c), (AffineForm.from_const(c), AffineForm.from_const(c))
            return _IV_TOP, None

        if isinstance(node, ast.Name):
            iv = state.intervals.get(node.id, _IV_TOP)
            aff = state.affine.get(node.id)
            return iv, aff

        if isinstance(node, ast.UnaryOp):
            iv, aff = self._eval_expr(node.operand, state, record=record)
            if isinstance(node.op, ast.UAdd):
                return iv, aff
            if isinstance(node.op, ast.USub):
                res = _iv_neg(iv)
                new_aff = None
                if aff is not None:
                    new_aff = (aff[1].scale(Fraction(-1)), aff[0].scale(Fraction(-1)))
                    res = res.meet(_eval_affine_bounds(new_aff[0], new_aff[1], state.ssa_intervals, state.ssa_dbm))
                if self.check_intermediate_overflow:
                    self._check_width(res, node, state, record=record)
                return res, new_aff
            return _IV_TOP, None

        if isinstance(node, ast.BinOp):
            lv, laff = self._eval_expr(node.left, state, record=record)
            rv, raff = self._eval_expr(node.right, state, record=record)
            new_aff: tuple[AffineForm, AffineForm] | None = None

            if isinstance(node.op, ast.Add):
                res = _iv_add(lv, rv)
                if laff is not None and raff is not None:
                    new_aff = (laff[0].add(raff[0]), laff[1].add(raff[1]))
                    res = res.meet(_eval_affine_bounds(new_aff[0], new_aff[1], state.ssa_intervals, state.ssa_dbm))
            elif isinstance(node.op, ast.Sub):
                res = _iv_sub(lv, rv)
                if laff is not None and raff is not None:
                    new_aff = (laff[0].sub(raff[1]), laff[1].sub(raff[0]))
                    res = res.meet(_eval_affine_bounds(new_aff[0], new_aff[1], state.ssa_intervals, state.ssa_dbm))
                # Also refine direct `x - y` using DBM
                if isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name):
                    u, v = node.left.id, node.right.id
                    lo_d = -state.dbm[(v, u)] if (v, u) in state.dbm else None
                    hi_d = state.dbm[(u, v)] if (u, v) in state.dbm else None
                    res = res.meet(Interval.make(lo_d, hi_d))
            elif isinstance(node.op, ast.Mult):
                res = _iv_mul(lv, rv)
                if laff is not None and rv.lo is not None and rv.lo == rv.hi:
                    c = Fraction(rv.lo)
                    new_aff = (laff[0].scale(c), laff[1].scale(c)) if c >= 0 else (laff[1].scale(c), laff[0].scale(c))
                    res = res.meet(_eval_affine_bounds(new_aff[0], new_aff[1], state.ssa_intervals, state.ssa_dbm))
                elif raff is not None and lv.lo is not None and lv.lo == lv.hi:
                    c = Fraction(lv.lo)
                    new_aff = (raff[0].scale(c), raff[1].scale(c)) if c >= 0 else (raff[1].scale(c), raff[0].scale(c))
                    res = res.meet(_eval_affine_bounds(new_aff[0], new_aff[1], state.ssa_intervals, state.ssa_dbm))
            elif isinstance(node.op, (ast.FloorDiv, ast.Div)):
                r_nz = isinstance(node.right, ast.Name) and node.right.id in state.nonzero
                res, may_zero = _iv_floordiv(lv, rv, b_nonzero=r_nz)
                if may_zero and record:
                    self._record_violation(
                        kind="DIVISION_BY_ZERO",
                        node=node,
                        observed=rv,
                        allowed=None,
                        state=state,
                        detail=f"Divisor '{_unparse_short(node.right)}' has interval {rv.to_dict()['repr']} containing 0",
                    )
                if isinstance(node.op, ast.FloorDiv) and laff is not None and rv.lo is not None and rv.lo == rv.hi and rv.lo > 0:
                    k = rv.lo
                    inv_k = Fraction(1, k)
                    # Exact integer floor division affine envelope: (L - (k - 1))/k <= e // k <= U/k
                    lo_f = laff[0].add(AffineForm.from_const(-(k - 1))).scale(inv_k)
                    hi_f = laff[1].scale(inv_k)
                    new_aff = (lo_f, hi_f)
                    res = res.meet(_eval_affine_bounds(lo_f, hi_f, state.ssa_intervals, state.ssa_dbm))
            elif isinstance(node.op, ast.Mod):
                r_nz = isinstance(node.right, ast.Name) and node.right.id in state.nonzero
                res, may_zero = _iv_mod(lv, rv, b_nonzero=r_nz)
                if may_zero and record:
                    self._record_violation(
                        kind="DIVISION_BY_ZERO",
                        node=node,
                        observed=rv,
                        allowed=None,
                        state=state,
                        detail=f"Modulo divisor '{_unparse_short(node.right)}' has interval {rv.to_dict()['repr']} containing 0",
                    )
            elif isinstance(node.op, ast.BitAnd):
                res = _iv_bitand(lv, rv)
            elif isinstance(node.op, ast.RShift):
                res = _iv_rshift(lv, rv)
            elif isinstance(node.op, ast.LShift):
                res = _iv_lshift(lv, rv)
            else:
                res = _IV_TOP

            if self.check_intermediate_overflow and not isinstance(node.op, ast.BitAnd):
                self._check_width(res, node, state, record=record)
            return res, new_aff

        if isinstance(node, ast.Subscript):
            idx_iv, _ = self._eval_expr(node.slice, state, record=record)
            if isinstance(node.value, ast.Name) and node.value.id in state.arrays:
                arr_len = state.arrays[node.value.id]
                allowed = Interval.make(-arr_len if self.allow_negative_index else 0, arr_len - 1)
                if record and not idx_iv.is_subset_of(allowed):
                    self._record_violation(
                        kind="ARRAY_OUT_OF_BOUNDS",
                        node=node,
                        observed=idx_iv,
                        allowed=allowed,
                        state=state,
                        detail=(
                            f"Array '{node.value.id}' (length {arr_len}) indexed with "
                            f"interval {idx_iv.to_dict()['repr']} outside {allowed.to_dict()['repr']}"
                        ),
                    )
            return (self.width_interval if self.width_interval is not None else _IV_TOP), None

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                arr_len = state.arrays.get(node.args[0].id)
                if arr_len is not None:
                    return Interval.const(arr_len), (AffineForm.from_const(arr_len), AffineForm.from_const(arr_len))
            if fname == "abs" and len(node.args) == 1:
                av, _ = self._eval_expr(node.args[0], state, record=record)
                res = _iv_abs(av)
                if self.check_intermediate_overflow:
                    self._check_width(res, node, state, record=record)
                return res, None
            if fname == "min" and len(node.args) >= 2:
                ivs = [self._eval_expr(a, state, record=record)[0] for a in node.args]
                lo = None if any(i.lo is None for i in ivs) else min(i.lo for i in ivs if i.lo is not None)
                hi_vals = [i.hi for i in ivs if i.hi is not None]
                hi = min(hi_vals) if hi_vals else None
                return Interval.make(lo, hi), None
            if fname == "max" and len(node.args) >= 2:
                ivs = [self._eval_expr(a, state, record=record)[0] for a in node.args]
                lo_vals = [i.lo for i in ivs if i.lo is not None]
                lo = max(lo_vals) if lo_vals else None
                hi = None if any(i.hi is None for i in ivs) else max(i.hi for i in ivs if i.hi is not None)
                return Interval.make(lo, hi), None

        if isinstance(node, ast.IfExp):
            st_t = self._refine_cond(state, node.test, truth=True)
            st_f = self._refine_cond(state, node.test, truth=False)
            res = _IV_BOTTOM
            if st_t.reachable:
                tv, _ = self._eval_expr(node.body, st_t, record=record)
                res = res.join(tv)
            if st_f.reachable:
                fv, _ = self._eval_expr(node.orelse, st_f, record=record)
                res = res.join(fv)
            return res, None

        return _IV_TOP, None

    def _refine_cond(self, state: _AbsState, test: ast.expr, *, truth: bool) -> _AbsState:
        if not state.reachable:
            return state.clone()
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._refine_cond(state, test.operand, truth=not truth)
        if isinstance(test, ast.BoolOp):
            if (isinstance(test.op, ast.And) and truth) or (isinstance(test.op, ast.Or) and not truth):
                cur = state.clone()
                for val in test.values:
                    cur = self._refine_cond(cur, val, truth=truth)
                return cur
            # Disjunction: join branch refinements
            acc = _AbsState(reachable=False)
            for val in test.values:
                branch = self._refine_cond(state, val, truth=truth)
                acc = acc.join(branch)
            return acc
        if isinstance(test, ast.Compare):
            # Desugar chained comparisons `a op1 b op2 c` as `(a op1 b) and (b op2 c)`
            pairs = list(zip([test.left] + list(test.comparators[:-1]), test.ops, test.comparators))
            if truth:
                cur = state.clone()
                for lhs, op, rhs in pairs:
                    cur = self._refine_atomic_cmp(cur, lhs, op, rhs, truth=True)
                return cur
            acc = _AbsState(reachable=False)
            for lhs, op, rhs in pairs:
                acc = acc.join(self._refine_atomic_cmp(state, lhs, op, rhs, truth=False))
            return acc
        if isinstance(test, ast.Name):
            # Truthiness check `if x:` -> `x != 0`, `else` -> `x == 0`
            return self._refine_atomic_cmp(state, test, ast.NotEq(), ast.Constant(0), truth=truth)
        return state.clone()

    def _negate_cmpop(self, op: ast.cmpop) -> ast.cmpop | None:
        if isinstance(op, ast.Lt):
            return ast.GtE()
        if isinstance(op, ast.LtE):
            return ast.Gt()
        if isinstance(op, ast.Gt):
            return ast.LtE()
        if isinstance(op, ast.GtE):
            return ast.Lt()
        if isinstance(op, ast.Eq):
            return ast.NotEq()
        if isinstance(op, ast.NotEq):
            return ast.Eq()
        return None

    def _extract_var_plus_const(self, node: ast.expr, state: _AbsState) -> tuple[str | None, int | None]:
        """Match `x`, `x + c`, `x - c`, or pure constant `c`."""
        if isinstance(node, ast.Name):
            return node.id, 0
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return None, node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            if isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
                return None, -node.operand.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
            if len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id in state.arrays:
                return None, state.arrays[node.args[0].id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            if isinstance(node.left, ast.Name) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                return node.left.id, (node.right.value if isinstance(node.op, ast.Add) else -node.right.value)
        return None, None

    def _refine_atomic_cmp(
        self, state: _AbsState, lhs: ast.expr, op: ast.cmpop, rhs: ast.expr, *, truth: bool
    ) -> _AbsState:
        st = state.clone()
        eff_op = op if truth else self._negate_cmpop(op)
        if eff_op is None:
            return st
        lv, _ = self._eval_expr(lhs, st, record=False)
        rv, _ = self._eval_expr(rhs, st, record=False)

        # Normalize to interval refinement + DBM refinement
        lvar, lc = self._extract_var_plus_const(lhs, st)
        rvar, rc = self._extract_var_plus_const(rhs, st)

        if isinstance(eff_op, ast.Lt):
            # lhs <= rhs - 1
            if lvar is not None and lc is not None and rv.hi is not None:
                st.refine_var(lvar, Interval.make(None, rv.hi - 1 - lc))
            if rvar is not None and rc is not None and lv.lo is not None:
                st.refine_var(rvar, Interval.make(lv.lo + 1 - rc, None))
            if lvar is not None and rvar is not None and lc is not None and rc is not None:
                st.add_dbm_constraint(lvar, rvar, rc - lc - 1)
            elif lvar is None and rvar is None and lv.lo is not None and rv.hi is not None and lv.lo >= rv.hi:
                st.reachable = False
        elif isinstance(eff_op, ast.LtE):
            if lvar is not None and lc is not None and rv.hi is not None:
                st.refine_var(lvar, Interval.make(None, rv.hi - lc))
            if rvar is not None and rc is not None and lv.lo is not None:
                st.refine_var(rvar, Interval.make(lv.lo - rc, None))
            if lvar is not None and rvar is not None and lc is not None and rc is not None:
                st.add_dbm_constraint(lvar, rvar, rc - lc)
            elif lvar is None and rvar is None and lv.lo is not None and rv.hi is not None and lv.lo > rv.hi:
                st.reachable = False
        elif isinstance(eff_op, ast.Gt):
            return self._refine_atomic_cmp(st, rhs, ast.Lt(), lhs, truth=True)
        elif isinstance(eff_op, ast.GtE):
            return self._refine_atomic_cmp(st, rhs, ast.LtE(), lhs, truth=True)
        elif isinstance(eff_op, ast.Eq):
            meet_iv = lv.meet(rv)
            if meet_iv.is_bottom:
                st.reachable = False
                return st
            if lvar is not None and lc is not None:
                st.refine_var(lvar, _iv_sub(meet_iv, Interval.const(lc)))
            if rvar is not None and rc is not None:
                st.refine_var(rvar, _iv_sub(meet_iv, Interval.const(rc)))
            if lvar is not None and rvar is not None and lc is not None and rc is not None:
                st.add_dbm_constraint(lvar, rvar, rc - lc)
                st.add_dbm_constraint(rvar, lvar, lc - rc)
        elif isinstance(eff_op, ast.NotEq):
            # Singleton contradiction check
            if lv.lo is not None and lv.lo == lv.hi and rv.lo is not None and rv.lo == rv.hi and lv.lo == rv.lo:
                st.reachable = False
                return st
            # Specialize `x != c`: prune boundary and record nonzero if c == 0!
            if lvar is not None and lc == 0 and rv.lo is not None and rv.lo == rv.hi:
                c = rv.lo
                cur = st.intervals.get(lvar, _IV_TOP)
                if c == 0:
                    st.nonzero.add(lvar)
                if cur.lo == c and cur.hi == c:
                    st.reachable = False
                elif cur.lo == c:
                    st.refine_var(lvar, Interval.make(c + 1, cur.hi))
                elif cur.hi == c:
                    st.refine_var(lvar, Interval.make(cur.lo, c - 1))
            elif rvar is not None and rc == 0 and lv.lo is not None and lv.lo == lv.hi:
                return self._refine_atomic_cmp(st, rhs, ast.NotEq(), lhs, truth=True)
        return st

    def _detect_array_literal(self, node: ast.expr, state: _AbsState) -> int | None:
        if isinstance(node, (ast.List, ast.Tuple)):
            return len(node.elts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if isinstance(node.left, (ast.List, ast.Tuple)) and len(node.left.elts) >= 1:
                iv, _ = self._eval_expr(node.right, state, record=False)
                if iv.lo is not None and iv.lo == iv.hi and iv.lo >= 0:
                    return len(node.left.elts) * iv.lo
            if isinstance(node.right, (ast.List, ast.Tuple)) and len(node.right.elts) >= 1:
                iv, _ = self._eval_expr(node.left, state, record=False)
                if iv.lo is not None and iv.lo == iv.hi and iv.lo >= 0:
                    return len(node.right.elts) * iv.lo
        return None

    def _record_point(self, line: int, fn: str, state: _AbsState) -> None:
        if len(self.program_points) >= 200:
            return
        self.program_points.append({
            "line": line,
            "function": fn,
            "reachable": state.reachable,
            "intervals": {k: iv.to_dict() for k, iv in sorted(state.intervals.items())},
        })

    def _exec_block(
        self, stmts: Sequence[ast.stmt], state: _AbsState, fn: str, *, record: bool
    ) -> tuple[_AbsState, Interval | None]:
        cur = state.clone()
        ret_acc = _IV_BOTTOM
        has_ret = False
        for stmt in stmts:
            if not cur.reachable:
                break
            cur, ret_iv = self._exec_stmt(stmt, cur, fn, record=record)
            if ret_iv is not None:
                ret_acc = ret_acc.join(ret_iv)
                has_ret = True
            if record:
                self._record_point(stmt.lineno, fn, cur)
        return cur, (ret_acc if has_ret else None)

    def _exec_stmt(
        self, stmt: ast.stmt, state: _AbsState, fn: str, *, record: bool
    ) -> tuple[_AbsState, Interval | None]:
        if isinstance(stmt, ast.Assign):
            arr_len = self._detect_array_literal(stmt.value, state)
            if arr_len is not None and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                state.arrays[stmt.targets[0].id] = arr_len
                self.thresholds = sorted(set(self.thresholds) | {0, arr_len - 1, arr_len})
                return state, None
            iv, aff = self._eval_expr(stmt.value, state, record=record)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    self._check_width(iv, stmt, state, record=record)
                    state.assign(tgt.id, iv, aff=aff)
                elif isinstance(tgt, ast.Subscript):
                    self._eval_expr(tgt, state, record=record)
            return state, None

        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            iv, aff = self._eval_expr(stmt.value, state, record=record)
            if isinstance(stmt.target, ast.Name):
                self._check_width(iv, stmt, state, record=record)
                state.assign(stmt.target.id, iv, aff=aff)
            return state, None

        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            syn_bin = ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value)
            ast.copy_location(syn_bin, stmt)
            iv, aff = self._eval_expr(syn_bin, state, record=record)
            self._check_width(iv, stmt, state, record=record)
            state.assign(stmt.target.id, iv, aff=aff)
            return state, None

        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, state, record=record)
            return state, None

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return _AbsState(reachable=False), None
            iv, _ = self._eval_expr(stmt.value, state, record=record)
            self._check_width(iv, stmt, state, record=record)
            return _AbsState(reachable=False), iv

        if isinstance(stmt, ast.Assert):
            state = self._refine_cond(state, stmt.test, truth=True)
            return state, None

        if isinstance(stmt, ast.Raise):
            return _AbsState(reachable=False), None

        if isinstance(stmt, ast.If):
            t_in = self._refine_cond(state, stmt.test, truth=True)
            f_in = self._refine_cond(state, stmt.test, truth=False)
            t_out, t_ret = (self._exec_block(stmt.body, t_in, fn, record=record) if t_in.reachable else (_AbsState(reachable=False), None))
            f_out, f_ret = (
                self._exec_block(stmt.orelse, f_in, fn, record=record)
                if (stmt.orelse and f_in.reachable)
                else (f_in, None)
            )
            ret = _IV_BOTTOM
            has_ret = False
            if t_ret is not None:
                ret = ret.join(t_ret)
                has_ret = True
            if f_ret is not None:
                ret = ret.join(f_ret)
                has_ret = True
            return t_out.join(f_out), (ret if has_ret else None)

        if isinstance(stmt, ast.While):
            head = state.clone()
            for it in range(1, self.max_widen_iters + 1):
                self.loop_iterations += 1
                body_in = self._refine_cond(head, stmt.test, truth=True)
                if not body_in.reachable:
                    break
                body_out, _ = self._exec_block(stmt.body, body_in, fn, record=False)
                next_head = state.join(body_out)
                if next_head.is_leq(head):
                    break
                if it >= 2:
                    self.widening_applied = True
                    head = head.widen(next_head, self.thresholds)
                else:
                    head = head.join(next_head)
            # Narrowing (2 passes)
            for _ in range(2):
                body_in = self._refine_cond(head, stmt.test, truth=True)
                if not body_in.reachable:
                    break
                body_out, _ = self._exec_block(stmt.body, body_in, fn, record=False)
                narrowed = head.narrow(state.join(body_out))
                if narrowed.is_leq(head) and head.is_leq(narrowed):
                    break
                head = narrowed
            # Final violation-checking pass on converged loop invariant
            body_in = self._refine_cond(head, stmt.test, truth=True)
            ret_iv = None
            if body_in.reachable:
                _, ret_iv = self._exec_block(stmt.body, body_in, fn, record=record)
            post = self._refine_cond(head, stmt.test, truth=False)
            return post, ret_iv

        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
            rng_iv = self._eval_range_call(stmt.iter, state)
            if rng_iv is None or rng_iv.is_bottom:
                return state, None
            var = stmt.target.id
            head = state.clone()
            for it in range(1, self.max_widen_iters + 1):
                self.loop_iterations += 1
                body_in = head.clone()
                body_in.assign(var, rng_iv)
                body_out, _ = self._exec_block(stmt.body, body_in, fn, record=False)
                next_head = state.join(body_out)
                if next_head.is_leq(head):
                    break
                if it >= 2:
                    self.widening_applied = True
                    head = head.widen(next_head, self.thresholds)
                else:
                    head = head.join(next_head)
            body_in = head.clone()
            body_in.assign(var, rng_iv)
            _, ret_iv = self._exec_block(stmt.body, body_in, fn, record=record)
            return head, ret_iv

        return state, None

    def _eval_range_call(self, iter_node: ast.expr, state: _AbsState) -> Interval | None:
        if not (isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Name) and iter_node.func.id == "range"):
            return None
        args = iter_node.args
        if len(args) == 1:
            start_iv = Interval.const(0)
            stop_iv, _ = self._eval_expr(args[0], state, record=False)
            step_iv = Interval.const(1)
        elif len(args) == 2:
            start_iv, _ = self._eval_expr(args[0], state, record=False)
            stop_iv, _ = self._eval_expr(args[1], state, record=False)
            step_iv = Interval.const(1)
        elif len(args) == 3:
            start_iv, _ = self._eval_expr(args[0], state, record=False)
            stop_iv, _ = self._eval_expr(args[1], state, record=False)
            step_iv, _ = self._eval_expr(args[2], state, record=False)
        else:
            return None
        if step_iv.lo is not None and step_iv.lo > 0:
            hi = None if stop_iv.hi is None else stop_iv.hi - 1
            return Interval.make(start_iv.lo, hi)
        if step_iv.hi is not None and step_iv.hi < 0:
            lo = None if stop_iv.lo is None else stop_iv.lo + 1
            return Interval.make(lo, start_iv.hi)
        return _IV_TOP


def _parse_interval_spec(raw: Any, name: str) -> Interval:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"Interval '{name}' must be a 2-element list [lo, hi]")

    def _end(v: Any, side: str) -> int | None:
        if v is None:
            return None
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("-inf", "-oo") and side == "lo":
                return None
            if s in ("+inf", "inf", "+oo", "oo") and side == "hi":
                return None
            raise ValueError(f"Invalid interval endpoint '{v}' for '{name}.{side}'")
        return _as_int(v, f"{name}.{side}", min_val=-MAX_INT_BOUND, max_val=MAX_INT_BOUND)

    lo = _end(raw[0], "lo")
    hi = _end(raw[1], "hi")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"Interval '{name}' has lo ({lo}) > hi ({hi})")
    return Interval.make(lo, hi)


def solve_interval_abstract_interp(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    source = _as_str(params.get("source") if "source" in params else params.get("code"), "source", max_len=MAX_SOURCE_CHARS)
    fn_name = _as_str(params.get("function_name"), "function_name", default="", allow_empty=True).strip() or None
    int_width = _as_str(
        params.get("int_width") if "int_width" in params else params.get("bit_width"),
        "int_width",
        default="unbounded",
    ).strip().lower()
    if int_width not in INT_WIDTH_RANGES:
        raise ValueError(f"Unsupported int_width '{int_width}'; expected one of: {', '.join(sorted(INT_WIDTH_RANGES))}")

    raw_init = params.get("initial_intervals") if "initial_intervals" in params else params.get("inputs")
    initial_intervals: dict[str, Interval] = {}
    if raw_init is not None:
        if not isinstance(raw_init, dict):
            raise ValueError("Parameter 'initial_intervals' must be a dict mapping var -> [lo, hi]")
        for k, v in raw_init.items():
            initial_intervals[_as_str(k, "var")] = _parse_interval_spec(v, f"initial_intervals.{k}")

    raw_arr = params.get("array_bounds") if "array_bounds" in params else params.get("arrays")
    array_bounds: dict[str, int] = {}
    if raw_arr is not None:
        if not isinstance(raw_arr, dict):
            raise ValueError("Parameter 'array_bounds' must be a dict mapping array_name -> length")
        for k, v in raw_arr.items():
            array_bounds[_as_str(k, "array")] = _as_int(v, f"array_bounds.{k}", min_val=0, max_val=1_000_000_000)

    preconditions = _as_str_list(params.get("preconditions"), "preconditions", max_items=64)
    allow_negative_index = _as_bool(params.get("allow_negative_index"), "allow_negative_index", default=False)
    max_widen_iters = _as_int(params.get("max_widen_iters"), "max_widen_iters", default=16, min_val=1, max_val=MAX_LOOP_WIDEN_ITERS)
    check_inter = _as_bool(params.get("check_intermediate_overflow"), "check_intermediate_overflow", default=True)

    tree, stats = _safe_parse_python(source)
    interp = _IntervalAbstractInterpreter(
        tree,
        function_name=fn_name,
        int_width=int_width,
        initial_intervals=initial_intervals,
        array_bounds=array_bounds,
        preconditions=preconditions,
        allow_negative_index=allow_negative_index,
        max_widen_iters=max_widen_iters,
        check_intermediate_overflow=check_inter,
    )
    res = interp.run()
    res["ast_stats"] = stats
    return res


# ===========================================================================
# MODE 3: `constant_time_crypto_audit`
# Static Secret-Taint & Side-Channel Analyzer for Python & C-like Pseudocode
# ===========================================================================
_SECRET_TOKENS: frozenset[str] = frozenset({
    "secret",
    "priv",
    "private",
    "sk",
    "skey",
    "privkey",
    "key",
    "nonce",
    "scalar",
    "exponent",
    "seed",
    "mac",
    "hmac",
    "tag",
    "digest",
    "token",
    "password",
    "passwd",
    "pin",
    "plaintext",
    "roundkey",
    "rk",
    "subkey",
    "master",
    "premaster",
    "entropy",
    "keystream",
    "otp",
    "dkey",
})

_PUBLIC_EXCLUDE_TOKENS: frozenset[str] = frozenset({
    "public",
    "pubkey",
    "pk",
    "verifying",
    "sbox",
    "table",
    "lut",
    "modulus",
    "mod",
    "len",
    "length",
    "size",
    "idx",
    "index",
    "counter",
    "count",
})

_SAFE_CT_CMP_FUNCS: frozenset[str] = frozenset({
    "hmac.compare_digest",
    "secrets.compare_digest",
    "compare_digest",
    "CRYPTO_memcmp",
    "sodium_memcmp",
    "timingsafe_bcmp",
    "timingsafe_memcmp",
    "ConstantTimeCompare",
    "subtle.ConstantTimeCompare",
    "constant_time_compare",
    "ct_eq",
    "ct_memcmp",
})

_UNSAFE_C_CMP_FUNCS: frozenset[str] = frozenset({
    "memcmp",
    "strcmp",
    "strncmp",
    "bcmp",
    "strcasecmp",
})

_TOKEN_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+")


def _ident_is_secret(name: str, explicit_secrets: frozenset[str], explicit_publics: frozenset[str], auto: bool) -> bool:
    if name in explicit_secrets:
        return True
    if name in explicit_publics:
        return False
    if not auto:
        return False
    low = name.lower()
    parts = [p.lower() for seg in name.split("_") for p in _TOKEN_SPLIT_RE.findall(seg) if p]
    if any(p in _PUBLIC_EXCLUDE_TOKENS for p in parts) or low in _PUBLIC_EXCLUDE_TOKENS:
        return False
    return any(p in _SECRET_TOKENS for p in parts)


class _PythonConstantTimeAuditor:
    """AST-based constant-time side-channel auditor for Python cryptographic routines."""

    def __init__(
        self,
        tree: ast.Module,
        *,
        secret_vars: Sequence[str] = (),
        public_vars: Sequence[str] = (),
        auto_detect_secrets: bool = True,
    ) -> None:
        self.tree = tree
        self.explicit_secrets = frozenset(secret_vars)
        self.explicit_publics = frozenset(public_vars)
        self.auto_detect = auto_detect_secrets

        self.secret_tainted: set[str] = set(secret_vars)
        self.xor_accum_vars: set[str] = set()
        self.violations: list[dict[str, Any]] = []
        self._vkeys: set[tuple[str, int, str]] = set()
        self.safe_primitives: list[dict[str, Any]] = []
        self.import_aliases: dict[str, str] = {}

    def _resolve(self, dotted: str) -> str:
        parts = dotted.split(".")
        if parts and parts[0] in self.import_aliases:
            head = self.import_aliases[parts[0]]
            return head if len(parts) == 1 else head + "." + ".".join(parts[1:])
        return dotted

    def _add_violation(self, kind: str, severity: str, node: ast.AST, tainted: set[str], detail: str, remediation: str) -> None:
        expr_s = _unparse_short(node)
        line = getattr(node, "lineno", 1)
        key = (kind, line, expr_s)
        if key in self._vkeys:
            return
        self._vkeys.add(key)
        self.violations.append({
            "kind": kind,
            "severity": severity,
            "line": line,
            "expression": expr_s,
            "tainted_symbols": sorted(tainted),
            "detail": detail,
            "remediation": remediation,
        })

    def _record_safe(self, kind: str, line: int, expr: str, detail: str) -> None:
        entry = {"kind": kind, "line": line, "expression": expr, "detail": detail}
        if entry not in self.safe_primitives:
            self.safe_primitives.append(entry)

    def run(self) -> dict[str, Any]:
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.import_aliases[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for a in node.names:
                    self.import_aliases[a.asname or a.name] = f"{mod}.{a.name}" if mod else a.name

        # Seed auto-detected secret names (parameters & referenced identifiers)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.arg):
                if _ident_is_secret(node.arg, self.explicit_secrets, self.explicit_publics, self.auto_detect):
                    self.secret_tainted.add(node.arg)
            elif isinstance(node, ast.Name):
                if _ident_is_secret(node.id, self.explicit_secrets, self.explicit_publics, self.auto_detect):
                    self.secret_tainted.add(node.id)

        # Two passes so loop-carried secret propagation stabilizes
        self._walk_stmts(self.tree.body, in_loop=False)
        self._walk_stmts(self.tree.body, in_loop=False)

        by_kind: dict[str, int] = {}
        for v in self.violations:
            by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1

        return {
            "ok": True,
            "mode": "constant_time_crypto_audit",
            "language_detected": "python",
            "constant_time_safe": len(self.violations) == 0,
            "secret_variables": sorted(self.secret_tainted),
            "violations_count": len(self.violations),
            "violations": self.violations,
            "verified_safe_primitives": self.safe_primitives,
            "summary_by_kind": by_kind,
        }

    def _walk_stmts(self, stmts: Sequence[ast.stmt], *, in_loop: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._walk_stmts(stmt.body, in_loop=False)
            elif isinstance(stmt, ast.ClassDef):
                self._walk_stmts(stmt.body, in_loop=False)
            elif isinstance(stmt, ast.Assign):
                # Detect `diff = 0` initialization for constant-time XOR accumulator
                if (
                    len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value == 0
                ):
                    self.xor_accum_vars.add(stmt.targets[0].id)
                t = self._expr_taint(stmt.value, in_return=False)
                for tgt in stmt.targets:
                    self._check_target_subscript(tgt)
                    if isinstance(tgt, ast.Name):
                        if t:
                            self.secret_tainted.add(tgt.id)
                            if tgt.id in self.xor_accum_vars and not (
                                isinstance(stmt.value, ast.Constant) and stmt.value.value == 0
                            ):
                                # Check if `diff = diff | (a[i] ^ b[i])`
                                if not self._is_ct_accum_rhs(stmt.value, tgt.id):
                                    self.xor_accum_vars.discard(tgt.id)
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name) and t:
                                self.secret_tainted.add(elt.id)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                t = self._expr_taint(stmt.value, in_return=False)
                if isinstance(stmt.target, ast.Name) and t:
                    self.secret_tainted.add(stmt.target.id)
            elif isinstance(stmt, ast.AugAssign):
                t = self._expr_taint(stmt.value, in_return=False)
                if isinstance(stmt.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    lhs_t = self._expr_taint(stmt.target, in_return=False)
                    both = lhs_t | t
                    if both:
                        self._add_violation(
                            "VARIABLE_TIME_DIV_MOD",
                            "HIGH",
                            stmt,
                            both,
                            f"Augmented division/modulo '{_unparse_short(stmt)}' operates on secret-tainted data",
                            "Replace variable-time division/modulo with Barrett/Montgomery reduction or bit-shifts for powers of 2.",
                        )
                if isinstance(stmt.target, ast.Name):
                    if t:
                        self.secret_tainted.add(stmt.target.id)
                    if stmt.target.id in self.xor_accum_vars:
                        if isinstance(stmt.op, (ast.BitOr, ast.BitXor)) and in_loop:
                            self._record_safe(
                                "ct_xor_accumulator",
                                stmt.lineno,
                                _unparse_short(stmt),
                                "Constant-time bitwise XOR/OR accumulator update without early return",
                            )
                        else:
                            self.xor_accum_vars.discard(stmt.target.id)
                self._check_target_subscript(stmt.target)
            elif isinstance(stmt, ast.If):
                cond_t = self._expr_taint(stmt.test, in_return=False)
                if cond_t:
                    self._add_violation(
                        "SECRET_DEPENDENT_BRANCH",
                        "CRITICAL",
                        stmt.test,
                        cond_t,
                        f"Branch condition '{_unparse_short(stmt.test)}' depends on secret-tainted data ({sorted(cond_t)})",
                        "Replace secret-dependent branch with constant-time bitwise mask selection: `out = b ^ ((a ^ b) & -bit)` or `hmac.compare_digest`.",
                    )
                self._walk_stmts(stmt.body, in_loop=in_loop)
                self._walk_stmts(stmt.orelse, in_loop=in_loop)
            elif isinstance(stmt, ast.While):
                cond_t = self._expr_taint(stmt.test, in_return=False)
                if cond_t:
                    self._add_violation(
                        "SECRET_DEPENDENT_BRANCH",
                        "CRITICAL",
                        stmt.test,
                        cond_t,
                        f"Loop condition '{_unparse_short(stmt.test)}' depends on secret-tainted data (variable iteration count)",
                        "Use a fixed public upper bound for loop iterations and mask inactive iterations.",
                    )
                self._walk_stmts(stmt.body, in_loop=True)
                self._walk_stmts(stmt.orelse, in_loop=in_loop)
            elif isinstance(stmt, ast.For):
                # Check if `range(secret)` has secret loop bound!
                if isinstance(stmt.iter, ast.Call) and isinstance(stmt.iter.func, ast.Name) and stmt.iter.func.id == "range":
                    for a in stmt.iter.args:
                        at = self._expr_taint(a, in_return=False)
                        if at:
                            self._add_violation(
                                "SECRET_DEPENDENT_BRANCH",
                                "CRITICAL",
                                stmt.iter,
                                at,
                                f"Loop iteration count '{_unparse_short(stmt.iter)}' depends on secret data",
                                "Bound loop iterations by a public constant length.",
                            )
                else:
                    it_t = self._expr_taint(stmt.iter, in_return=False)
                    if it_t:
                        for nm in ast.walk(stmt.target):
                            if isinstance(nm, ast.Name):
                                self.secret_tainted.add(nm.id)
                self._walk_stmts(stmt.body, in_loop=True)
                self._walk_stmts(stmt.orelse, in_loop=in_loop)
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    self._expr_taint(stmt.value, in_return=True)
            elif isinstance(stmt, ast.Expr):
                self._expr_taint(stmt.value, in_return=False)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    self._expr_taint(item.context_expr, in_return=False)
                self._walk_stmts(stmt.body, in_loop=in_loop)
            elif isinstance(stmt, ast.Try):
                self._walk_stmts(stmt.body, in_loop=in_loop)
                for h in stmt.handlers:
                    self._walk_stmts(h.body, in_loop=in_loop)
                self._walk_stmts(stmt.orelse, in_loop=in_loop)
                self._walk_stmts(stmt.finalbody, in_loop=in_loop)

    def _is_ct_accum_rhs(self, val: ast.expr, var_name: str) -> bool:
        return (
            isinstance(val, ast.BinOp)
            and isinstance(val.op, (ast.BitOr, ast.BitXor))
            and (
                (isinstance(val.left, ast.Name) and val.left.id == var_name)
                or (isinstance(val.right, ast.Name) and val.right.id == var_name)
            )
        )

    def _check_target_subscript(self, tgt: ast.AST) -> None:
        if isinstance(tgt, ast.Subscript):
            idx_t = self._expr_taint(tgt.slice, in_return=False)
            if idx_t:
                self._add_violation(
                    "SECRET_INDEXED_LOOKUP",
                    "CRITICAL",
                    tgt,
                    idx_t,
                    f"Secret-dependent array/table write index '{_unparse_short(tgt)}' leaks cache-line timing",
                    "Avoid secret-indexed memory writes; scan all entries with constant-time bitwise masks.",
                )

    def _expr_taint(self, node: ast.expr, *, in_return: bool) -> set[str]:
        if isinstance(node, ast.Constant):
            return set()
        if isinstance(node, ast.Name):
            if node.id in self.secret_tainted:
                return {node.id}
            return set()
        if isinstance(node, ast.Attribute):
            return self._expr_taint(node.value, in_return=False)
        if isinstance(node, ast.Subscript):
            idx_t = self._expr_taint(node.slice, in_return=False)
            val_t = self._expr_taint(node.value, in_return=False)
            if idx_t:
                self._add_violation(
                    "SECRET_INDEXED_LOOKUP",
                    "CRITICAL",
                    node,
                    idx_t,
                    f"Secret-indexed table/array lookup '{_unparse_short(node)}' leaks cache timing side channel",
                    "Replace S-box/table lookup with bitsliced arithmetic or full-table constant-time linear scan.",
                )
            return val_t | idx_t
        if isinstance(node, ast.BinOp):
            lt = self._expr_taint(node.left, in_return=False)
            rt = self._expr_taint(node.right, in_return=False)
            both = lt | rt
            if both and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                self._add_violation(
                    "VARIABLE_TIME_DIV_MOD",
                    "HIGH",
                    node,
                    both,
                    f"Variable-time division/modulo '{_unparse_short(node)}' on secret operand(s) ({sorted(both)})",
                    "Replace variable-time division/modulo with Barrett/Montgomery reduction or constant-time bit shifts.",
                )
            return both
        if isinstance(node, ast.UnaryOp):
            return self._expr_taint(node.operand, in_return=False)
        if isinstance(node, ast.BoolOp):
            acc: set[str] = set()
            for idx, v in enumerate(node.values):
                vt = self._expr_taint(v, in_return=False)
                if vt and idx < len(node.values) - 1:
                    self._add_violation(
                        "SECRET_DEPENDENT_BRANCH",
                        "HIGH",
                        node,
                        vt,
                        f"Short-circuit boolean expression '{_unparse_short(node)}' branches on secret data",
                        "Use non-short-circuiting bitwise '&' / '|' on 0/1 integer flags.",
                    )
                acc |= vt
            return acc
        if isinstance(node, ast.IfExp):
            ct = self._expr_taint(node.test, in_return=False)
            if ct:
                self._add_violation(
                    "SECRET_DEPENDENT_BRANCH",
                    "CRITICAL",
                    node,
                    ct,
                    f"Ternary conditional '{_unparse_short(node)}' branches on secret condition",
                    "Use bitwise constant-time select: `b ^ ((a ^ b) & -bit)`.",
                )
            return ct | self._expr_taint(node.body, in_return=False) | self._expr_taint(node.orelse, in_return=False)
        if isinstance(node, ast.Compare):
            # Allow final constant-time XOR accumulator check `return diff == 0`
            if (
                in_return
                and len(node.ops) == 1
                and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
                and isinstance(node.left, ast.Name)
                and node.left.id in self.xor_accum_vars
                and isinstance(node.comparators[0], ast.Constant)
                and node.comparators[0].value == 0
            ):
                self._record_safe(
                    "ct_xor_accumulator_check",
                    node.lineno,
                    _unparse_short(node),
                    "Constant-time equality via completed bitwise XOR/OR accumulator == 0",
                )
                return set()
            lt = self._expr_taint(node.left, in_return=False)
            rt = set()
            for c in node.comparators:
                rt |= self._expr_taint(c, in_return=False)
            both = lt | rt
            if both:
                self._add_violation(
                    "EARLY_RETURN_COMPARISON",
                    "CRITICAL",
                    node,
                    both,
                    f"Variable-time/early-return comparison '{_unparse_short(node)}' on secret data ({sorted(both)})",
                    "Use `hmac.compare_digest(a, b)` (or `secrets.compare_digest`) instead of `==`/`!=`.",
                )
            return both
        if isinstance(node, ast.Call):
            dotted = self._resolve(_dotted_name(node.func))
            fname = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )
            # `len(secret)` returns public length (not secret byte contents)
            if fname == "len":
                return set()
            # Safe constant-time comparison primitives declassify their 1-bit result!
            if dotted in _SAFE_CT_CMP_FUNCS or fname in _SAFE_CT_CMP_FUNCS:
                self._record_safe(
                    "compare_digest",
                    node.lineno,
                    _unparse_short(node),
                    f"Verified constant-time comparison primitive '{dotted or fname}'",
                )
                return set()
            # `divmod` on secrets
            if fname == "divmod":
                arg_t = set()
                for a in node.args:
                    arg_t |= self._expr_taint(a, in_return=False)
                if arg_t:
                    self._add_violation(
                        "VARIABLE_TIME_DIV_MOD",
                        "HIGH",
                        node,
                        arg_t,
                        f"Variable-time `divmod()` on secret operand(s) ({sorted(arg_t)})",
                        "Avoid `divmod()` on secret integers.",
                    )
                return arg_t
            # 3-arg `pow(base, secret_exp, mod)`
            if fname == "pow" and len(node.args) >= 2:
                exp_t = self._expr_taint(node.args[1], in_return=False)
                if exp_t:
                    self._add_violation(
                        "VARIABLE_TIME_DIV_MOD",
                        "HIGH",
                        node,
                        exp_t,
                        f"Built-in `pow()` with secret exponent ({sorted(exp_t)}) uses variable-time exponentiation",
                        "Use a constant-time Montgomery ladder or fixed-window masked exponentiation.",
                    )
                all_t = set()
                for a in node.args:
                    all_t |= self._expr_taint(a, in_return=False)
                return all_t
            # `dict.get(secret_key)` -> secret-indexed lookup!
            if isinstance(node.func, ast.Attribute) and fname == "get" and node.args:
                kt = self._expr_taint(node.args[0], in_return=False)
                if kt:
                    self._add_violation(
                        "SECRET_INDEXED_LOOKUP",
                        "CRITICAL",
                        node,
                        kt,
                        f"Secret-indexed dictionary lookup '{_unparse_short(node)}' leaks hash/cache timing",
                        "Avoid hash-table lookups keyed by secret values.",
                    )
                return kt | self._expr_taint(node.func.value, in_return=False)

            all_t = self._expr_taint(node.func.value, in_return=False) if isinstance(node.func, ast.Attribute) else set()
            for a in node.args:
                all_t |= self._expr_taint(a, in_return=False)
            for kw in node.keywords:
                all_t |= self._expr_taint(kw.value, in_return=False)
            return all_t
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            acc = set()
            for e in node.elts:
                acc |= self._expr_taint(e, in_return=False)
            return acc
        return set()


# --- Lightweight Deterministic C-like Lexer & Constant-Time Auditor ---
_C_TOKEN_RE = re.compile(
    r"""
    (?P<MLCOMMENT>/\*[\s\S]*?\*/) |
    (?P<SLCOMMENT>//[^\n]*) |
    (?P<STR>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*') |
    (?P<OP><<=|>>=|==|!=|<=|>=|&&|\|\||<<|>>|\+=|-=|\*=|/=|%=|\|=|&=|\^=|->|\+\+|--|[+\-*/%&|^~!<>=?:;,()\[\]{}.]) |
    (?P<NUM>0[xX][0-9a-fA-F]+|\d+) |
    (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*) |
    (?P<NL>\n) |
    (?P<WS>[ \t\r]+)
    """,
    re.VERBOSE,
)

_C_KEYWORDS: frozenset[str] = frozenset({
    "if", "else", "while", "for", "switch", "case", "return", "break", "continue",
    "const", "static", "inline", "unsigned", "signed", "void", "int", "long", "short",
    "char", "size_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "bool", "true", "false", "sizeof",
})


def _tokenize_c(source: str) -> list[tuple[str, str, int]]:
    tokens: list[tuple[str, str, int]] = []
    line = 1
    for m in _C_TOKEN_RE.finditer(source):
        kind = m.lastgroup or ""
        val = m.group()
        if kind == "NL":
            line += 1
            continue
        if kind in ("WS", "SLCOMMENT"):
            continue
        if kind == "MLCOMMENT":
            line += val.count("\n")
            continue
        tokens.append((kind, val, line))
        if len(tokens) > MAX_C_TOKENS:
            raise ValueError(f"C-like source exceeds maximum token cap ({MAX_C_TOKENS})")
    return tokens


def _audit_c_like_constant_time(
    source: str,
    *,
    secret_vars: Sequence[str] = (),
    public_vars: Sequence[str] = (),
    auto_detect_secrets: bool = True,
) -> dict[str, Any]:
    """Deterministic token/structure constant-time side-channel auditor for C-like code."""
    _scan_bracket_depth(source, MAX_BRACKET_DEPTH)
    tokens = _tokenize_c(source)
    explicit_secrets = frozenset(secret_vars)
    explicit_publics = frozenset(public_vars)

    secret_tainted: set[str] = set(secret_vars)
    xor_accum: set[str] = set()
    for kind, val, _ln in tokens:
        if kind == "IDENT" and val not in _C_KEYWORDS:
            if _ident_is_secret(val, explicit_secrets, explicit_publics, auto_detect_secrets):
                secret_tainted.add(val)

    n = len(tokens)

    def _find_matching(start: int, open_ch: str, close_ch: str) -> int:
        depth = 0
        for idx in range(start, n):
            if tokens[idx][1] == open_ch:
                depth += 1
            elif tokens[idx][1] == close_ch:
                depth -= 1
                if depth == 0:
                    return idx
        return n - 1

    def _slice_str(lo: int, hi: int) -> str:
        s = " ".join(tokens[k][1] for k in range(lo, min(hi, n)))
        return s[:117] + "..." if len(s) > 120 else s

    def _slice_taint(lo: int, hi: int) -> set[str]:
        out: set[str] = set()
        i = lo
        while i < hi:
            kind, val, _ = tokens[i]
            if kind == "IDENT" and val in _SAFE_CT_CMP_FUNCS and i + 1 < hi and tokens[i + 1][1] == "(":
                i = _find_matching(i + 1, "(", ")") + 1
                continue
            if kind == "IDENT" and val in ("sizeof", "strlen"):
                if i + 1 < hi and tokens[i + 1][1] == "(":
                    i = _find_matching(i + 1, "(", ")") + 1
                    continue
            if kind == "IDENT" and val in secret_tainted:
                out.add(val)
            i += 1
        return out

    # Pass 1: propagate taint across assignments (`lhs = rhs;` / `lhs |= rhs;`)
    for _pass in range(2):
        i = 0
        while i < n:
            kind, val, _ln = tokens[i]
            if kind == "IDENT" and val not in _C_KEYWORDS and i + 1 < n:
                nxt = tokens[i + 1][1]
                if nxt in ("=", "|=", "^=", "&=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>="):
                    end = i + 2
                    while end < n and tokens[end][1] not in (";", ")"):
                        end += 1
                    if nxt == "=" and end == i + 3 and tokens[i + 2][1] == "0":
                        xor_accum.add(val)
                    rhs_t = _slice_taint(i + 2, end)
                    if rhs_t:
                        secret_tainted.add(val)
                    if nxt not in ("|=", "^=") and not (nxt == "=" and end == i + 3 and tokens[i + 2][1] == "0"):
                        xor_accum.discard(val)
            i += 1

    violations: list[dict[str, Any]] = []
    vkeys: set[tuple[str, int, str]] = set()
    safe_primitives: list[dict[str, Any]] = []

    def _add_v(kind: str, sev: str, ln: int, expr: str, tainted: set[str], detail: str, rem: str) -> None:
        key = (kind, ln, expr)
        if key in vkeys:
            return
        vkeys.add(key)
        violations.append({
            "kind": kind,
            "severity": sev,
            "line": ln,
            "expression": expr,
            "tainted_symbols": sorted(tainted),
            "detail": detail,
            "remediation": rem,
        })

    i = 0
    while i < n:
        kind, val, ln = tokens[i]

        # 1. Safe constant-time calls (`CRYPTO_memcmp`, `sodium_memcmp`, etc.)
        if kind == "IDENT" and val in _SAFE_CT_CMP_FUNCS and i + 1 < n and tokens[i + 1][1] == "(":
            close = _find_matching(i + 1, "(", ")")
            entry = {
                "kind": "compare_digest",
                "line": ln,
                "expression": _slice_str(i, close + 1),
                "detail": f"Verified constant-time C comparison primitive '{val}'",
            }
            if entry not in safe_primitives:
                safe_primitives.append(entry)
            i = close + 1
            continue

        # 2. Unsafe C comparisons (`memcmp`, `strcmp`, `strncmp`)
        if kind == "IDENT" and val in _UNSAFE_C_CMP_FUNCS and i + 1 < n and tokens[i + 1][1] == "(":
            close = _find_matching(i + 1, "(", ")")
            t = _slice_taint(i + 2, close)
            if t:
                _add_v(
                    "EARLY_RETURN_COMPARISON", "CRITICAL", ln, _slice_str(i, close + 1), t,
                    f"Non-constant-time '{val}()' called on secret data ({sorted(t)})",
                    "Replace `memcmp`/`strcmp` with `CRYPTO_memcmp` or `timingsafe_bcmp`.",
                )
            i = close + 1
            continue

        # 3. Secret-dependent branches (`if (...)`, `while (...)`, `switch (...)`)
        if kind == "IDENT" and val in ("if", "while", "switch") and i + 1 < n and tokens[i + 1][1] == "(":
            close = _find_matching(i + 1, "(", ")")
            # Record any safe CT comparison primitives invoked inside the condition
            for j in range(i + 2, close):
                if tokens[j][0] == "IDENT" and tokens[j][1] in _SAFE_CT_CMP_FUNCS and j + 1 < close and tokens[j + 1][1] == "(":
                    c_end = _find_matching(j + 1, "(", ")")
                    entry = {
                        "kind": "compare_digest",
                        "line": tokens[j][2],
                        "expression": _slice_str(j, c_end + 1),
                        "detail": f"Verified constant-time C comparison primitive '{tokens[j][1]}'",
                    }
                    if entry not in safe_primitives:
                        safe_primitives.append(entry)
            t = _slice_taint(i + 2, close)
            if t:
                _add_v(
                    "SECRET_DEPENDENT_BRANCH", "CRITICAL", ln, _slice_str(i, close + 1), t,
                    f"C `{val}` condition depends on secret-tainted data ({sorted(t)})",
                    "Eliminate secret-dependent branches using constant-time bitwise mask select.",
                )
            # Also check for `==` / `!=` inside condition
            for j in range(i + 2, close):
                if tokens[j][1] in ("==", "!=", "<", "<=", ">", ">=") and t:
                    _add_v(
                        "EARLY_RETURN_COMPARISON", "HIGH", tokens[j][2], _slice_str(i + 2, close), t,
                        f"Secret comparison '{_slice_str(i + 2, close)}' inside `{val}` condition",
                        "Use constant-time XOR accumulation or `CRYPTO_memcmp`.",
                    )
                    break
            i = close + 1
            continue

        # 4. Ternary `cond ? a : b`
        if kind == "OP" and val == "?":
            start = max(0, i - 1)
            while start > 0 and tokens[start][1] not in (";", "{", "}", "=", "(", ","):
                start -= 1
            t = _slice_taint(start, i)
            if t:
                _add_v(
                    "SECRET_DEPENDENT_BRANCH", "CRITICAL", ln, _slice_str(start, min(n, i + 4)), t,
                    f"Ternary operator `? :` conditioned on secret data ({sorted(t)})",
                    "Replace ternary conditional with bitwise mask select: `b ^ ((a ^ b) & -bit)`.",
                )

        # 5. Secret-indexed lookup `arr[secret_idx]`
        if kind == "OP" and val == "[":
            close = _find_matching(i, "[", "]")
            idx_t = _slice_taint(i + 1, close)
            if idx_t:
                base_i = max(0, i - 1)
                _add_v(
                    "SECRET_INDEXED_LOOKUP", "CRITICAL", ln, _slice_str(base_i, close + 1), idx_t,
                    f"Secret-indexed table lookup '{_slice_str(base_i, close + 1)}' leaks cache timing",
                    "Replace secret-indexed table access with bitslicing or full-table masked scan.",
                )

        # 6. Variable-time `/` and `%` on secrets
        if kind == "OP" and val in ("/", "%", "/=", "%="):
            l_start = max(0, i - 1)
            while l_start > 0 and tokens[l_start][1] not in (";", "{", "}", "=", "(", ",", "?"):
                l_start -= 1
            r_end = min(n, i + 2)
            while r_end < n and tokens[r_end][1] not in (";", ")", ",", "}", "?"):
                r_end += 1
            t = _slice_taint(l_start, r_end)
            if t:
                _add_v(
                    "VARIABLE_TIME_DIV_MOD", "HIGH", ln, _slice_str(l_start, r_end), t,
                    f"Variable-time `{val}` operation on secret data ({sorted(t)})",
                    "Use Barrett/Montgomery reduction or bit shifts for power-of-2 divisors.",
                )

        # 7. Return comparison `return diff == 0;` vs `return a == b;`
        if kind == "IDENT" and val == "return":
            end = i + 1
            while end < n and tokens[end][1] != ";":
                end += 1
            # Check if `return xor_accum == 0;`
            is_ct_accum = (
                end - i == 4
                and tokens[i + 1][1] in xor_accum
                and tokens[i + 2][1] in ("==", "!=")
                and tokens[i + 3][1] == "0"
            )
            if is_ct_accum:
                safe_primitives.append({
                    "kind": "ct_xor_accumulator_check",
                    "line": ln,
                    "expression": _slice_str(i + 1, end),
                    "detail": "Constant-time bitwise XOR/OR accumulator == 0 check",
                })
            else:
                has_cmp = any(tokens[j][1] in ("==", "!=", "<", "<=", ">", ">=") for j in range(i + 1, end))
                t = _slice_taint(i + 1, end)
                if has_cmp and t:
                    _add_v(
                        "EARLY_RETURN_COMPARISON", "CRITICAL", ln, _slice_str(i + 1, end), t,
                        f"Direct secret comparison '{_slice_str(i + 1, end)}' in return statement",
                        "Use `CRYPTO_memcmp` or constant-time XOR accumulation.",
                    )
            i = end + 1
            continue

        i += 1

    by_kind: dict[str, int] = {}
    for v in violations:
        by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1

    return {
        "ok": True,
        "mode": "constant_time_crypto_audit",
        "language_detected": "c_like",
        "constant_time_safe": len(violations) == 0,
        "secret_variables": sorted(secret_tainted),
        "violations_count": len(violations),
        "violations": violations,
        "verified_safe_primitives": safe_primitives,
        "summary_by_kind": by_kind,
    }


def solve_constant_time_crypto_audit(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    source = _as_str(params.get("source") if "source" in params else params.get("code"), "source", max_len=MAX_SOURCE_CHARS)
    language = _as_str(params.get("language"), "language", default="auto").strip().lower()
    if language not in ("auto", "python", "c", "c_like"):
        raise ValueError(f"Unsupported language '{language}'; expected one of: auto, python, c")
    secret_vars = _as_str_list(params.get("secret_vars"), "secret_vars")
    public_vars = _as_str_list(params.get("public_vars"), "public_vars")
    auto_detect = _as_bool(params.get("auto_detect_secrets"), "auto_detect_secrets", default=True)

    if language in ("c", "c_like"):
        return _audit_c_like_constant_time(
            source,
            secret_vars=secret_vars,
            public_vars=public_vars,
            auto_detect_secrets=auto_detect,
        )

    if language == "python":
        tree, stats = _safe_parse_python(source)
        auditor = _PythonConstantTimeAuditor(
            tree,
            secret_vars=secret_vars,
            public_vars=public_vars,
            auto_detect_secrets=auto_detect,
        )
        res = auditor.run()
        res["ast_stats"] = stats
        return res

    # Auto-detect: try Python first, fall back to C-like parser on SyntaxError (unless AST/size limit error!)
    if len(source) > MAX_SOURCE_CHARS or source.count("\n") + 1 > MAX_LINES:
        raise ValueError("Source exceeds size or line cap")
    _scan_bracket_depth(source, MAX_BRACKET_DEPTH)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _audit_c_like_constant_time(
            source,
            secret_vars=secret_vars,
            public_vars=public_vars,
            auto_detect_secrets=auto_detect,
        )
    except (RecursionError, MemoryError, ValueError) as exc:
        raise ValueError(f"Failed to parse source: {exc}") from exc

    ast_nodes, ast_depth = _check_ast_limits(tree)
    auditor = _PythonConstantTimeAuditor(
        tree,
        secret_vars=secret_vars,
        public_vars=public_vars,
        auto_detect_secrets=auto_detect,
    )
    res = auditor.run()
    res["ast_stats"] = {
        "source_chars": len(source),
        "line_count": source.count("\n") + 1,
        "ast_nodes": ast_nodes,
        "ast_depth": ast_depth,
    }
    return res


# ===========================================================================
# MODE 4: `bounded_symbolic_paths`
# Pure-Stdlib Symbolic Executor, Exact LIA Constraint Solver & AST Replay Verifier
# ===========================================================================
@dataclasses.dataclass(frozen=True)
class SymLinear:
    """Exact linear expression over symbolic integer variables: const + sum(coeff * var)."""

    terms: tuple[tuple[str, Fraction], ...]
    const: Fraction

    @staticmethod
    def zero() -> "SymLinear":
        return SymLinear((), Fraction(0))

    @staticmethod
    def from_int(c: int) -> "SymLinear":
        return SymLinear((), Fraction(c))

    @staticmethod
    def from_var(v: str) -> "SymLinear":
        return SymLinear(((v, Fraction(1)),), Fraction(0))

    def as_dict(self) -> dict[str, Fraction]:
        return dict(self.terms)

    def is_const(self) -> bool:
        return len(self.terms) == 0

    def add(self, other: "SymLinear") -> "SymLinear":
        d = self.as_dict()
        for k, v in other.terms:
            nv = d.get(k, Fraction(0)) + v
            if nv == 0:
                d.pop(k, None)
            else:
                d[k] = nv
        return SymLinear(tuple(sorted(d.items())), self.const + other.const)

    def scale(self, c: Fraction) -> "SymLinear":
        if c == 0:
            return SymLinear.zero()
        return SymLinear(tuple((k, v * c) for k, v in self.terms), self.const * c)

    def sub(self, other: "SymLinear") -> "SymLinear":
        return self.add(other.scale(Fraction(-1)))

    def substitute(self, var: str, repl: "SymLinear") -> "SymLinear":
        d = self.as_dict()
        coeff = d.pop(var, None)
        if coeff is None:
            return self
        base = SymLinear(tuple(sorted(d.items())), self.const)
        return base.add(repl.scale(coeff))

    def eval_at(self, assign: Mapping[str, int]) -> Fraction:
        total = self.const
        for k, c in self.terms:
            total += c * assign[k]
        return total

    def format_str(self) -> str:
        if not self.terms:
            return str(self.const)
        parts: list[str] = []
        for idx, (var, c) in enumerate(self.terms):
            sign = ""
            if idx == 0:
                if c < 0:
                    sign = "-"
            else:
                sign = " - " if c < 0 else " + "
            ac = abs(c)
            if ac == 1:
                parts.append(f"{sign}{var}")
            else:
                parts.append(f"{sign}{ac}*{var}")
        if self.const != 0:
            if self.const > 0:
                parts.append(f" + {self.const}")
            else:
                parts.append(f" - {abs(self.const)}")
        return "".join(parts)


@dataclasses.dataclass(frozen=True)
class LinConstraint:
    """Linear constraint `expr op 0` where op in {'<=', '==', '!='}."""

    expr: SymLinear
    op: str  # "<=", "==", "!="

    def format_str(self) -> str:
        # Format cleanly as `lhs op rhs` where constant moves to RHS
        lhs = SymLinear(self.expr.terms, Fraction(0))
        rhs = -self.expr.const
        if not lhs.terms:
            return f"0 {self.op} {rhs}"
        # If single term with negative coeff, flip for readability
        if len(lhs.terms) == 1 and lhs.terms[0][1] < 0:
            v, c = lhs.terms[0]
            flipped = SymLinear(((v, -c),), Fraction(0))
            flip_op = {">=": "<=", "<=": ">=", "==": "==", "!=": "!="}.get(self.op, self.op)
            return f"{flipped.format_str()} {flip_op} {-rhs}"
        return f"{lhs.format_str()} {self.op} {rhs}"


def _scale_to_int_coeffs(expr: SymLinear) -> tuple[dict[str, int], int]:
    """Multiply by positive LCM of denominators so all coefficients & constant are exact ints."""
    lcm = expr.const.denominator
    for _, c in expr.terms:
        lcm = math.lcm(lcm, c.denominator)
    terms_i = {k: int((c * lcm).numerator) for k, c in expr.terms}
    const_i = int((expr.const * lcm).numerator)
    return terms_i, const_i


def _normalize_le_int(expr: SymLinear) -> SymLinear:
    """Normalize `expr <= 0` over integers via GCD division & ceiling tightening."""
    if not expr.terms:
        return expr
    ti, ci = _scale_to_int_coeffs(expr)
    g = 0
    for v in ti.values():
        g = math.gcd(g, abs(v))
    if g > 1:
        # sum(a_i x_i) <= -ci  =>  sum((a_i/g) x_i) <= floor(-ci / g)  =>  sum + (-floor(-ci/g)) <= 0
        rhs = (-ci) // g
        return SymLinear(tuple(sorted((k, Fraction(v // g)) for k, v in ti.items())), Fraction(-rhs))
    return SymLinear(tuple(sorted((k, Fraction(v)) for k, v in ti.items())), Fraction(ci))


def _solve_le_and_eq_lia(
    le_list: list[SymLinear],
    eq_list: list[SymLinear],
    var_bounds: dict[str, tuple[int, int]],
    neq_list: list[SymLinear],
    budget: list[int],
) -> dict[str, int] | None:
    """Exact pure-stdlib Linear Integer Arithmetic solver (Gaussian + CP + Fourier-Motzkin / B&B)."""
    if budget[0] <= 0:
        return None
    budget[0] -= 1

    # 1. Exact Gaussian elimination for unit-pivot equalities + GCD feasibility check
    subst: list[tuple[str, SymLinear]] = []
    rem_eqs = list(eq_list)
    cur_les = list(le_list)
    cur_neqs = list(neq_list)

    changed = True
    while changed:
        changed = False
        next_eqs: list[SymLinear] = []
        for eq in rem_eqs:
            if eq.is_const():
                if eq.const != 0:
                    return None
                continue
            ti, ci = _scale_to_int_coeffs(eq)
            g = 0
            for v in ti.values():
                g = math.gcd(g, abs(v))
            if g > 0 and (ci % g != 0):
                # Integer Diophantine infeasibility (e.g. 2x == 3)!
                return None
            # Find a unit pivot (±1) if available
            pivot_var: str | None = None
            pivot_c = 0
            for k, v in ti.items():
                if abs(v // g) == 1:
                    pivot_var = k
                    pivot_c = v // g
                    break
            if pivot_var is not None and not changed:
                # pivot_c * pivot_var + rest = 0 => pivot_var = -rest / pivot_c
                rest_terms = tuple(
                    sorted((k, Fraction(-(v // g) * pivot_c)) for k, v in ti.items() if k != pivot_var)
                )
                repl = SymLinear(rest_terms, Fraction(-(ci // g) * pivot_c))
                subst.append((pivot_var, repl))
                # Preserve pivot_var's own domain bounds as inequalities!
                if pivot_var in var_bounds:
                    lo_b, hi_b = var_bounds[pivot_var]
                    cur_les.append(repl.sub(SymLinear.from_int(hi_b)))  # repl <= hi_b
                    cur_les.append(SymLinear.from_int(lo_b).sub(repl))  # lo_b <= repl
                cur_les = [e.substitute(pivot_var, repl) for e in cur_les]
                cur_neqs = [e.substitute(pivot_var, repl) for e in cur_neqs]
                next_eqs = [e.substitute(pivot_var, repl) for e in next_eqs]
                rem_eqs = [e.substitute(pivot_var, repl) for e in rem_eqs[rem_eqs.index(eq) + 1 :]]
                next_eqs.extend(rem_eqs)
                changed = True
                break
            next_eqs.append(SymLinear(tuple(sorted((k, Fraction(v // g)) for k, v in ti.items())), Fraction(ci // g)))
        rem_eqs = next_eqs

    # Convert remaining non-unit equalities into pairs of inequalities (keeping them in eq checks too)
    for eq in rem_eqs:
        cur_les.append(eq)
        cur_les.append(eq.scale(Fraction(-1)))

    # Normalize & check constant contradictions
    norm_les: list[SymLinear] = []
    seen_le: set[SymLinear] = set()
    for e in cur_les:
        ne = _normalize_le_int(e)
        if ne.is_const():
            if ne.const > 0:
                return None
            continue
        if ne not in seen_le:
            seen_le.add(ne)
            norm_les.append(ne)

    for neq in cur_neqs:
        if neq.is_const() and neq.const == 0:
            return None

    # Collect active variables
    active_vars_set: set[str] = set()
    for e in norm_les + cur_neqs:
        for k, _ in e.terms:
            active_vars_set.add(k)
    for v in var_bounds:
        if all(sv != v for sv, _ in subst):
            active_vars_set.add(v)
    active_vars = sorted(active_vars_set)

    if len(active_vars) > MAX_SOLVER_VARS:
        return None

    # 2. Iterative Constraint-Propagation Bound Tightening
    box: dict[str, list[int]] = {}
    for v in active_vars:
        lo_b, hi_b = var_bounds.get(v, (-10_000, 10_000))
        box[v] = [lo_b, hi_b]

    for _ in range(16):
        tightened = False
        for e in norm_les:
            for idx, (v, c) in enumerate(e.terms):
                # min of other terms
                min_other = e.const
                for j, (ov, oc) in enumerate(e.terms):
                    if j == idx:
                        continue
                    min_other += oc * (box[ov][0] if oc > 0 else box[ov][1])
                # c * v <= -min_other
                if c > 0:
                    ub = _floor_frac(-min_other / c)
                    if ub < box[v][1]:
                        box[v][1] = ub
                        tightened = True
                else:
                    lb = _ceil_frac(-min_other / c)
                    if lb > box[v][0]:
                        box[v][0] = lb
                        tightened = True
                if box[v][0] > box[v][1]:
                    return None
        if not tightened:
            break

    def _reconstruct(assign: dict[str, int]) -> dict[str, int] | None:
        full = dict(assign)
        for v, repl in reversed(subst):
            val = repl.eval_at(full)
            if val.denominator != 1:
                return None
            iv = int(val.numerator)
            if v in var_bounds:
                lo_b, hi_b = var_bounds[v]
                if iv < lo_b or iv > hi_b:
                    return None
            full[v] = iv
        # Verify ALL original inequalities, equalities, and disequalities
        for e in le_list:
            if e.eval_at(full) > 0:
                return None
        for eq in eq_list:
            if eq.eval_at(full) != 0:
                return None
        for neq in neq_list:
            if neq.eval_at(full) == 0:
                return None
        return full

    if not active_vars:
        return _reconstruct({})

    # 3. Exact Fourier-Motzkin Projection Tower (elimination order: widest/fewest first)
    elim_order = sorted(
        active_vars,
        key=lambda v: (
            sum(1 for e in norm_les if any(k == v for k, _ in e.terms)),
            box[v][1] - box[v][0],
        ),
        reverse=True,
    )
    # Append explicit box bounds so projection is completely self-contained
    tower_constraints: list[list[SymLinear]] = []
    cur_set = list(norm_les)
    for v in active_vars:
        cur_set.append(SymLinear(((v, Fraction(1)),), Fraction(-box[v][1])))
        cur_set.append(SymLinear(((v, Fraction(-1)),), Fraction(box[v][0])))

    fm_ok = True
    ordered_vars = list(elim_order)
    # Tower levels: level 0 eliminates ordered_vars[0], ..., level m-1 has only ordered_vars[m-1]
    for v in ordered_vars:
        tower_constraints.append(cur_set)
        pos: list[tuple[Fraction, SymLinear]] = []
        neg: list[tuple[Fraction, SymLinear]] = []
        zero: list[SymLinear] = []
        for e in cur_set:
            d = e.as_dict()
            c = d.pop(v, None)
            if c is None:
                zero.append(e)
            elif c > 0:
                # c*v + rest <= 0  =>  v <= -rest / c
                pos.append((c, SymLinear(tuple(sorted(d.items())), e.const)))
            else:
                # c*v + rest <= 0 (c<0) =>  (-c)*v >= rest  =>  v >= rest / (-c)
                neg.append((-c, SymLinear(tuple(sorted(d.items())), e.const)))

        if len(pos) * len(neg) + len(zero) > MAX_FM_CONSTRAINTS:
            fm_ok = False
            break

        next_set: list[SymLinear] = list(zero)
        seen_n: set[SymLinear] = set(zero)
        for cp, rp in pos:
            for cn, rn in neg:
                # rn / cn <= v <= -rp / cp  =>  cp * rn + cn * rp <= 0
                comb = _normalize_le_int(rn.scale(cp).add(rp.scale(cn)))
                if comb.is_const():
                    if comb.const > 0:
                        return None
                    continue
                if comb not in seen_n:
                    seen_n.add(comb)
                    next_set.append(comb)
        cur_set = next_set

    # 4. Back-substitute with exact integer intervals from deepest level up!
    back_vars = list(reversed(ordered_vars))
    back_levels = list(reversed(tower_constraints))

    def _candidate_ints(lo: int, hi: int, limit: int = 64) -> list[int]:
        if lo > hi:
            return []
        cands: list[int] = []
        seen: set[int] = set()
        seeds = [0, lo, hi, (lo + hi) // 2, 1, -1, lo + 1, hi - 1]
        for s in seeds:
            if lo <= s <= hi and s not in seen:
                seen.add(s)
                cands.append(s)
        # Expand around midpoint & lo
        mid = (lo + hi) // 2
        for delta in range(1, min(limit, hi - lo + 1)):
            for s in (mid + delta, mid - delta, lo + delta, hi - delta):
                if lo <= s <= hi and s not in seen:
                    seen.add(s)
                    cands.append(s)
                    if len(cands) >= limit:
                        return cands
        return cands

    if fm_ok:
        def _dfs_fm(idx: int, partial: dict[str, int]) -> dict[str, int] | None:
            if budget[0] <= 0:
                return None
            if idx == len(back_vars):
                return _reconstruct(partial)
            v = back_vars[idx]
            lo_v, hi_v = box[v][0], box[v][1]
            for e in back_levels[idx]:
                d = e.as_dict()
                c = d.pop(v, None)
                if c is None:
                    continue
                # Check if all other vars in d are already assigned
                if not all(k in partial for k in d):
                    continue
                rem_val = e.const + sum(oc * partial[ok] for ok, oc in d.items())
                # c * v + rem_val <= 0
                if c > 0:
                    hi_v = min(hi_v, _floor_frac(-rem_val / c))
                else:
                    lo_v = max(lo_v, _ceil_frac(-rem_val / c))
                if lo_v > hi_v:
                    return None
            # Quick check any fully-bound neq constraints on v
            forbidden: set[int] = set()
            for neq in cur_neqs:
                d = neq.as_dict()
                c = d.pop(v, None)
                if c is not None and all(k in partial for k in d):
                    rem_val = neq.const + sum(oc * partial[ok] for ok, oc in d.items())
                    root = -rem_val / c
                    if root.denominator == 1:
                        forbidden.add(int(root.numerator))
            for cand in _candidate_ints(lo_v, hi_v, limit=128):
                if cand in forbidden:
                    continue
                budget[0] -= 1
                if budget[0] <= 0:
                    return None
                partial[v] = cand
                res = _dfs_fm(idx + 1, partial)
                if res is not None:
                    return res
                del partial[v]
            return None

        return _dfs_fm(0, {})

    # Fallback: CP-guided Branch-and-Bound directly on norm_les when FM exceeds cap
    def _dfs_cp(cur_box: dict[str, tuple[int, int]], depth: int) -> dict[str, int] | None:
        if budget[0] <= 0 or depth > 64:
            return None
        budget[0] -= 1
        # Tighten cur_box via CP
        b = {k: [lo, hi] for k, (lo, hi) in cur_box.items()}
        for _ in range(8):
            chg = False
            for e in norm_les:
                for idx, (v, c) in enumerate(e.terms):
                    min_o = e.const + sum(
                        oc * (b[ov][0] if oc > 0 else b[ov][1])
                        for j, (ov, oc) in enumerate(e.terms)
                        if j != idx
                    )
                    if c > 0:
                        ub = _floor_frac(-min_o / c)
                        if ub < b[v][1]:
                            b[v][1] = ub
                            chg = True
                    else:
                        lb = _ceil_frac(-min_o / c)
                        if lb > b[v][0]:
                            b[v][0] = lb
                            chg = True
                    if b[v][0] > b[v][1]:
                        return None
            if not chg:
                break
        # Check if midpoint satisfies everything
        mid_pt = {k: (lo + hi) // 2 for k, (lo, hi) in b.items()}
        rec = _reconstruct(mid_pt)
        if rec is not None:
            return rec
        # Branch on narrowest non-singleton variable
        non_fixed = [k for k, (lo, hi) in b.items() if lo < hi]
        if not non_fixed:
            return _reconstruct({k: lo for k, (lo, _hi) in b.items()})
        var = min(non_fixed, key=lambda k: b[k][1] - b[k][0])
        lo, hi = b[var]
        mid = (lo + hi) // 2
        b1 = {k: (v[0], v[1]) for k, v in b.items()}
        b1[var] = (lo, mid)
        r1 = _dfs_cp(b1, depth + 1)
        if r1 is not None:
            return r1
        b2 = {k: (v[0], v[1]) for k, v in b.items()}
        b2[var] = (mid + 1, hi)
        return _dfs_cp(b2, depth + 1)

    return _dfs_cp({k: (v[0], v[1]) for k, v in box.items()}, 0)


def _solve_constraints(
    constraints: Sequence[LinConstraint],
    var_bounds: dict[str, tuple[int, int]],
) -> dict[str, int] | None:
    """Solve a conjunction of `<=`, `==`, `!=` linear integer constraints."""
    le_base: list[SymLinear] = []
    eq_base: list[SymLinear] = []
    neq_base: list[SymLinear] = []
    for c in constraints:
        if c.op == "<=":
            le_base.append(c.expr)
        elif c.op == "==":
            eq_base.append(c.expr)
        elif c.op == "!=":
            neq_base.append(c.expr)

    budget = [MAX_SOLVER_STEPS]
    # Fast direct try keeping `!=` as exclusion filter
    sol = _solve_le_and_eq_lia(le_base, eq_base, var_bounds, neq_base, budget)
    if sol is not None:
        return sol

    # If `!=` blocked the direct witness, split up to 4 `!=` constraints explicitly
    if neq_base and len(neq_base) <= 4 and budget[0] > 0:
        def _split_neq(idx: int, extra_le: list[SymLinear]) -> dict[str, int] | None:
            if idx == len(neq_base):
                return _solve_le_and_eq_lia(le_base + extra_le, eq_base, var_bounds, neq_base, budget)
            e = neq_base[idx]
            # Branch 1: e <= -1 (i.e. e + 1 <= 0)
            r1 = _split_neq(idx + 1, extra_le + [e.add(SymLinear.from_int(1))])
            if r1 is not None:
                return r1
            # Branch 2: e >= 1 (i.e. -e + 1 <= 0)
            return _split_neq(idx + 1, extra_le + [e.scale(Fraction(-1)).add(SymLinear.from_int(1))])

        return _split_neq(0, [])
    return None


# --- Safe Pure-AST Concrete Interpreter for Independent Witness Verification ---
class _ConcreteReturn(Exception):
    def __init__(self, value: Any, line: int) -> None:
        self.value = value
        self.line = line


class _ConcreteBreak(Exception):
    pass


class _ConcreteContinue(Exception):
    pass


class _ConcreteRuntimeError(Exception):
    def __init__(self, exc_type: str, line: int, detail: str) -> None:
        self.exc_type = exc_type
        self.line = line
        self.detail = detail


def _concrete_replay_function(
    body: Sequence[ast.stmt],
    params: Sequence[str],
    witness: Mapping[str, int],
) -> dict[str, Any]:
    """Safely execute a Python function AST on concrete integer inputs (ZERO eval/exec)."""
    env: dict[str, Any] = {p: int(witness[p]) for p in params if p in witness}
    visited: list[int] = []
    steps = [0]

    def _tick(line: int) -> None:
        steps[0] += 1
        if steps[0] > MAX_CONCRETE_STEPS:
            raise _ConcreteRuntimeError("StepLimitExceeded", line, "Concrete replay exceeded step cap")
        if not visited or visited[-1] != line:
            visited.append(line)

    def _eval(node: ast.expr) -> Any:
        ln = getattr(node, "lineno", 1)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise _ConcreteRuntimeError("NameError", ln, f"Undefined variable '{node.id}'")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Not):
                return not v
            if isinstance(node.op, ast.Invert):
                return ~int(v)
        if isinstance(node, ast.BinOp):
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.FloorDiv):
                if rv == 0:
                    raise _ConcreteRuntimeError("ZeroDivisionError", ln, "integer division or modulo by zero")
                return lv // rv
            if isinstance(node.op, ast.Div):
                if rv == 0:
                    raise _ConcreteRuntimeError("ZeroDivisionError", ln, "division by zero")
                return lv / rv
            if isinstance(node.op, ast.Mod):
                if rv == 0:
                    raise _ConcreteRuntimeError("ZeroDivisionError", ln, "integer modulo by zero")
                return lv % rv
            if isinstance(node.op, ast.BitAnd):
                return int(lv) & int(rv)
            if isinstance(node.op, ast.BitOr):
                return int(lv) | int(rv)
            if isinstance(node.op, ast.BitXor):
                return int(lv) ^ int(rv)
            if isinstance(node.op, ast.LShift):
                if int(rv) < 0 or int(rv) > 64:
                    raise _ConcreteRuntimeError("ValueError", ln, "shift out of safe range")
                return int(lv) << int(rv)
            if isinstance(node.op, ast.RShift):
                if int(rv) < 0:
                    raise _ConcreteRuntimeError("ValueError", ln, "negative shift")
                return int(lv) >> int(rv)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for v in node.values:
                    res = _eval(v)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in node.values:
                    res = _eval(v)
                    if res:
                        return res
                return res
        if isinstance(node, ast.Compare):
            lhs = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                rhs = _eval(comp)
                ok = False
                if isinstance(op, ast.Lt):
                    ok = lhs < rhs
                elif isinstance(op, ast.LtE):
                    ok = lhs <= rhs
                elif isinstance(op, ast.Gt):
                    ok = lhs > rhs
                elif isinstance(op, ast.GtE):
                    ok = lhs >= rhs
                elif isinstance(op, ast.Eq):
                    ok = lhs == rhs
                elif isinstance(op, ast.NotEq):
                    ok = lhs != rhs
                if not ok:
                    return False
                lhs = rhs
            return True
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(e) for e in node.elts]
        if isinstance(node, ast.Subscript):
            arr = _eval(node.value)
            idx = int(_eval(node.slice))
            try:
                return arr[idx]
            except IndexError as exc:
                raise _ConcreteRuntimeError("IndexError", ln, str(exc)) from exc
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [_eval(a) for a in node.args]
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            if fn == "min" and args:
                return min(args)
            if fn == "max" and args:
                return max(args)
            if fn == "len" and len(args) == 1:
                return len(args[0])
            if fn == "int" and len(args) == 1:
                return int(args[0])
            if fn == "bool" and len(args) == 1:
                return bool(args[0])
            if fn == "range":
                r = range(*(int(a) for a in args))
                if len(r) > MAX_CONCRETE_STEPS:
                    raise _ConcreteRuntimeError("ValueError", ln, "range exceeds replay cap")
                return list(r)
        raise _ConcreteRuntimeError("UnsupportedExpr", ln, f"Unsupported expression {type(node).__name__}")

    def _exec(stmts: Sequence[ast.stmt]) -> None:
        for st in stmts:
            _tick(st.lineno)
            if isinstance(st, ast.Assign):
                val = _eval(st.value)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = val
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        for e, v in zip(tgt.elts, val):
                            if isinstance(e, ast.Name):
                                env[e.id] = v
            elif isinstance(st, ast.AnnAssign) and st.value is not None and isinstance(st.target, ast.Name):
                env[st.target.id] = _eval(st.value)
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                syn = ast.BinOp(left=ast.Name(id=st.target.id, ctx=ast.Load()), op=st.op, right=st.value)
                ast.copy_location(syn, st)
                env[st.target.id] = _eval(syn)
            elif isinstance(st, ast.Expr):
                _eval(st.value)
            elif isinstance(st, ast.Return):
                val = _eval(st.value) if st.value is not None else None
                raise _ConcreteReturn(val, st.lineno)
            elif isinstance(st, ast.Assert):
                if not _eval(st.test):
                    raise _ConcreteRuntimeError("AssertionError", st.lineno, f"Assertion failed: {_unparse_short(st.test)}")
            elif isinstance(st, ast.Raise):
                exc_name = "Exception"
                if isinstance(st.exc, ast.Call) and isinstance(st.exc.func, ast.Name):
                    exc_name = st.exc.func.id
                elif isinstance(st.exc, ast.Name):
                    exc_name = st.exc.id
                raise _ConcreteRuntimeError(exc_name, st.lineno, f"Explicit raise {exc_name}")
            elif isinstance(st, ast.If):
                if _eval(st.test):
                    _exec(st.body)
                elif st.orelse:
                    _exec(st.orelse)
            elif isinstance(st, ast.While):
                while _eval(st.test):
                    _tick(st.lineno)
                    try:
                        _exec(st.body)
                    except _ConcreteBreak:
                        break
                    except _ConcreteContinue:
                        continue
            elif isinstance(st, ast.For) and isinstance(st.target, ast.Name):
                seq = _eval(st.iter)
                for item in seq:
                    _tick(st.lineno)
                    env[st.target.id] = item
                    try:
                        _exec(st.body)
                    except _ConcreteBreak:
                        break
                    except _ConcreteContinue:
                        continue
            elif isinstance(st, ast.Break):
                raise _ConcreteBreak()
            elif isinstance(st, ast.Continue):
                raise _ConcreteContinue()
            elif isinstance(st, ast.Pass):
                continue

    try:
        _exec(body)
        return {"status": "RETURN", "return_value": None, "visited_lines": visited}
    except _ConcreteReturn as ret:
        rv = ret.value
        if isinstance(rv, float) and not math.isfinite(rv):
            rv = str(rv)
        return {"status": "RETURN", "return_value": rv, "line": ret.line, "visited_lines": visited}
    except _ConcreteRuntimeError as err:
        return {
            "status": err.exc_type,
            "line": err.line,
            "detail": err.detail,
            "visited_lines": visited,
        }


@dataclasses.dataclass
class _WhileResume:
    loop_stmt: ast.While
    unroll_k: int


@dataclasses.dataclass
class _ForResume:
    var: str
    next_val: SymLinear
    stop_val: SymLinear
    step_c: int
    body: list[ast.stmt]
    unroll_k: int


class _BoundedSymbolicExplorer:
    """Bounded Symbolic Path Explorer with Exact LIA Path Conditions & Concrete Replay."""

    def __init__(
        self,
        tree: ast.Module,
        *,
        function_name: str | None = None,
        input_bounds: Mapping[str, tuple[int, int]] | None = None,
        target_lines: Sequence[int] = (),
        preconditions: Sequence[str] = (),
        max_paths: int = 64,
        max_depth: int = 24,
        max_loop_unroll: int = 8,
    ) -> None:
        self.tree = tree
        self.function_name = function_name
        self.input_bounds = dict(input_bounds or {})
        self.target_lines = sorted(set(target_lines))
        self.preconditions = list(preconditions)
        self.max_paths = max_paths
        self.max_depth = max_depth
        self.max_loop_unroll = max_loop_unroll

        self.aux_counter = 0
        self.feasible_paths: list[dict[str, Any]] = []
        self.infeasible_branches: list[dict[str, Any]] = []
        self.bugs_found: list[dict[str, Any]] = []
        self.target_witnesses: dict[int, dict[str, Any]] = {}
        self.truncated = False
        self.params: list[str] = []
        self.fn_name = "<module>"
        self.body: list[ast.stmt] = []

    def _select_target(self) -> tuple[str, list[str], list[ast.stmt]]:
        funcs = [n for n in self.tree.body if isinstance(n, ast.FunctionDef)]
        if self.function_name:
            for f in funcs:
                if f.name == self.function_name:
                    params = [a.arg for a in f.args.args if a.arg not in ("self", "cls")]
                    return f.name, params, f.body
            raise ValueError(f"Function '{self.function_name}' not found in source")
        if funcs:
            f = funcs[0]
            params = [a.arg for a in f.args.args if a.arg not in ("self", "cls")]
            return f.name, params, f.body
        return "<module>", [], list(self.tree.body)

    def _fresh_aux(self, prefix: str, bounds: dict[str, tuple[int, int]], lo: int, hi: int) -> str:
        self.aux_counter += 1
        name = f"__aux_{prefix}_{self.aux_counter}"
        bounds[name] = (lo, hi)
        return name

    def _extract_witness(self, sol: dict[str, int]) -> dict[str, int]:
        return {p: int(sol.get(p, 0)) for p in self.params}

    def run(self) -> dict[str, Any]:
        self.fn_name, self.params, self.body = self._select_target()
        base_bounds: dict[str, tuple[int, int]] = {}
        for p in self.params:
            base_bounds[p] = self.input_bounds.get(p, (-1000, 1000))
        for k, b in self.input_bounds.items():
            if k not in base_bounds:
                base_bounds[k] = b

        init_env: dict[str, SymLinear] = {p: SymLinear.from_var(p) for p in self.params}
        init_conds: list[LinConstraint] = []
        for pre in self.preconditions:
            pre_ast = _safe_parse_expr(pre)
            branches = self._eval_cond_dnf(pre_ast, init_env, init_conds, base_bounds, truth=True)
            if not branches:
                raise ValueError(f"Unsatisfiable or unsupported precondition '{pre}'")
            init_conds = branches[0]

        self._explore(
            list(self.body),
            init_env,
            init_conds,
            dict(base_bounds),
            [],
            depth=0,
        )

        # Build target_witnesses summary
        target_summary: dict[str, Any] = {}
        for tl in self.target_lines:
            if tl in self.target_witnesses:
                target_summary[str(tl)] = self.target_witnesses[tl]
            else:
                target_summary[str(tl)] = {
                    "reachable": False,
                    "witness": None,
                    "witness_verified": False,
                    "path_conditions": [],
                }

        return {
            "ok": True,
            "mode": "bounded_symbolic_paths",
            "function": self.fn_name,
            "parameters": self.params,
            "paths_explored": len(self.feasible_paths),
            "feasible_paths": self.feasible_paths,
            "infeasible_branches": self.infeasible_branches,
            "bugs_found": self.bugs_found,
            "bugs_count": len(self.bugs_found),
            "bug_free_within_bound": len(self.bugs_found) == 0,
            "target_witnesses": target_summary,
            "truncated": self.truncated,
        }

    def _record_target_if_hit(
        self,
        line: int,
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
    ) -> None:
        if line not in self.target_lines or line in self.target_witnesses:
            return
        sol = _solve_constraints(conds, bounds)
        if sol is None:
            return
        wit = self._extract_witness(sol)
        replay = _concrete_replay_function(self.body, self.params, wit)
        verified = line in replay.get("visited_lines", [])
        self.target_witnesses[line] = {
            "reachable": True,
            "target_line": line,
            "witness": wit,
            "witness_verified": verified,
            "path_conditions": [c.format_str() for c in conds],
            "concrete_outcome": replay,
        }

    def _record_terminal(
        self,
        *,
        outcome: str,
        line: int,
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
        visited: list[int],
        sym_ret: SymLinear | None = None,
        detail: str = "",
    ) -> None:
        sol = _solve_constraints(conds, bounds)
        if sol is None:
            return
        wit = self._extract_witness(sol)
        replay = _concrete_replay_function(self.body, self.params, wit)

        verified = False
        if outcome == "RETURN":
            verified = replay.get("status") == "RETURN"
            if verified and sym_ret is not None:
                expected = sym_ret.eval_at(sol)
                if expected.denominator == 1 and replay.get("return_value") == int(expected.numerator):
                    verified = True
                elif replay.get("return_value") != (int(expected.numerator) if expected.denominator == 1 else float(expected)):
                    verified = False
        elif outcome == "ASSERTION_ERROR":
            verified = replay.get("status") == "AssertionError" and replay.get("line") == line
        elif outcome == "ZERO_DIVISION_ERROR":
            verified = replay.get("status") == "ZeroDivisionError" and replay.get("line") == line
        elif outcome == "EXPLICIT_RAISE":
            verified = replay.get("status") not in ("RETURN", "StepLimitExceeded", "UnsupportedExpr") and replay.get("line") == line
        elif outcome == "TRUNCATED":
            verified = True

        # Also check if any target_line was visited on this feasible path
        for tl in self.target_lines:
            if tl not in self.target_witnesses and tl in replay.get("visited_lines", []):
                self.target_witnesses[tl] = {
                    "reachable": True,
                    "target_line": tl,
                    "witness": wit,
                    "witness_verified": True,
                    "path_conditions": [c.format_str() for c in conds],
                    "concrete_outcome": replay,
                }

        entry = {
            "path_id": len(self.feasible_paths) + 1,
            "outcome": outcome,
            "line": line,
            "path_conditions": [c.format_str() for c in conds],
            "symbolic_return": sym_ret.format_str() if sym_ret is not None else None,
            "witness": wit,
            "witness_verified": verified,
            "concrete_outcome": replay,
            "visited_lines": list(visited),
            "detail": detail,
        }
        self.feasible_paths.append(entry)
        if outcome in ("ASSERTION_ERROR", "ZERO_DIVISION_ERROR", "EXPLICIT_RAISE"):
            self.bugs_found.append(entry)

    def _eval_sym_expr(
        self,
        node: ast.expr,
        env: dict[str, SymLinear],
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
        visited: list[int],
    ) -> list[tuple[SymLinear, list[LinConstraint], dict[str, tuple[int, int]]]]:
        """Symbolically evaluate an integer expression, potentially splitting for abs/min/max/IfExp."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return [(SymLinear.from_int(int(node.value)), conds, bounds)]
            if isinstance(node.value, int):
                return [(SymLinear.from_int(node.value), conds, bounds)]
            raise ValueError(f"Unsupported non-integer constant {node.value!r} in symbolic execution")

        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Unbound symbolic variable '{node.id}' at line {node.lineno}")
            return [(env[node.id], conds, bounds)]

        if isinstance(node, ast.UnaryOp):
            branches = self._eval_sym_expr(node.operand, env, conds, bounds, visited)
            if isinstance(node.op, ast.UAdd):
                return branches
            if isinstance(node.op, ast.USub):
                return [(e.scale(Fraction(-1)), c, b) for e, c, b in branches]
            raise ValueError(f"Unsupported unary op {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            l_branches = self._eval_sym_expr(node.left, env, conds, bounds, visited)
            out: list[tuple[SymLinear, list[LinConstraint], dict[str, tuple[int, int]]]] = []
            for le, lc, lb in l_branches:
                r_branches = self._eval_sym_expr(node.right, env, lc, lb, visited)
                for re_expr, rc, rb in r_branches:
                    if isinstance(node.op, ast.Add):
                        out.append((le.add(re_expr), rc, rb))
                    elif isinstance(node.op, ast.Sub):
                        out.append((le.sub(re_expr), rc, rb))
                    elif isinstance(node.op, ast.Mult):
                        if re_expr.is_const():
                            out.append((le.scale(re_expr.const), rc, rb))
                        elif le.is_const():
                            out.append((re_expr.scale(le.const), rc, rb))
                        else:
                            raise ValueError(
                                f"Nonlinear multiplication '{_unparse_short(node)}' requires at least one constant factor"
                            )
                    elif isinstance(node.op, (ast.FloorDiv, ast.Div, ast.Mod)):
                        # First fork ZERO_DIVISION_ERROR path: `re_expr == 0`
                        z_conds = rc + [LinConstraint(re_expr, "==")]
                        if len(self.feasible_paths) < self.max_paths:
                            self._record_terminal(
                                outcome="ZERO_DIVISION_ERROR",
                                line=node.lineno,
                                conds=z_conds,
                                bounds=rb,
                                visited=visited,
                                detail=f"Divisor '{_unparse_short(node.right)}' == 0 reaches division/modulo",
                            )
                        # Continue on non-zero divisor path
                        nz_conds = rc + ([LinConstraint(re_expr, "!=")] if not re_expr.is_const() else [])
                        if re_expr.is_const():
                            if re_expr.const == 0:
                                continue
                            if re_expr.const.denominator != 1:
                                raise ValueError("Divisor constant must be integer")
                            k = int(re_expr.const.numerator)
                            if k > 0 and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                                # Exact LIA encoding: e = k*q + r, 0 <= r <= k - 1
                                nb = dict(rb)
                                q_name = self._fresh_aux("q", nb, -10**7, 10**7)
                                q_sym = SymLinear.from_var(q_name)
                                # k*q - le <= 0  and  le - k*q - (k-1) <= 0
                                c1 = LinConstraint(q_sym.scale(Fraction(k)).sub(le), "<=")
                                c2 = LinConstraint(le.sub(q_sym.scale(Fraction(k))).sub(SymLinear.from_int(k - 1)), "<=")
                                if isinstance(node.op, ast.FloorDiv):
                                    out.append((q_sym, nz_conds + [c1, c2], nb))
                                else:
                                    r_sym = le.sub(q_sym.scale(Fraction(k)))
                                    out.append((r_sym, nz_conds + [c1, c2], nb))
                            elif le.is_const():
                                li = int(le.const.numerator)
                                val = (li // k) if isinstance(node.op, ast.FloorDiv) else (li % k)
                                out.append((SymLinear.from_int(val), nz_conds, rb))
                            else:
                                # Approximate continuation after zero check for negative/true div
                                nb = dict(rb)
                                q_name = self._fresh_aux("div", nb, -10**7, 10**7)
                                out.append((SymLinear.from_var(q_name), nz_conds, nb))
                        else:
                            # Symbolic non-constant divisor: zero-div already checked above!
                            nb = dict(rb)
                            q_name = self._fresh_aux("div", nb, -10**7, 10**7)
                            out.append((SymLinear.from_var(q_name), nz_conds, nb))
                    else:
                        raise ValueError(f"Unsupported symbolic binary op {type(node.op).__name__}")
            return out

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn == "abs" and len(node.args) == 1:
                out = []
                for e, c, b in self._eval_sym_expr(node.args[0], env, conds, bounds, visited):
                    # Branch 1: e >= 0  (-e <= 0)
                    out.append((e, c + [LinConstraint(e.scale(Fraction(-1)), "<=")], dict(b)))
                    # Branch 2: e <= -1 (e + 1 <= 0)
                    out.append((e.scale(Fraction(-1)), c + [LinConstraint(e.add(SymLinear.from_int(1)), "<=")], dict(b)))
                return out
            if fn in ("min", "max") and len(node.args) == 2:
                out = []
                for ae, ac, ab in self._eval_sym_expr(node.args[0], env, conds, bounds, visited):
                    for be, bc, bb in self._eval_sym_expr(node.args[1], env, ac, ab, visited):
                        if fn == "min":
                            out.append((ae, bc + [LinConstraint(ae.sub(be), "<=")], dict(bb)))
                            out.append((be, bc + [LinConstraint(be.sub(ae).add(SymLinear.from_int(1)), "<=")], dict(bb)))
                        else:
                            out.append((be, bc + [LinConstraint(ae.sub(be), "<=")], dict(bb)))
                            out.append((ae, bc + [LinConstraint(be.sub(ae).add(SymLinear.from_int(1)), "<=")], dict(bb)))
                return out
            raise ValueError(f"Unsupported symbolic call '{fn}()'")

        if isinstance(node, ast.IfExp):
            out = []
            for tc in self._eval_cond_dnf(node.test, env, conds, bounds, truth=True):
                out.extend(self._eval_sym_expr(node.body, env, tc, dict(bounds), visited))
            for fc in self._eval_cond_dnf(node.test, env, conds, bounds, truth=False):
                out.extend(self._eval_sym_expr(node.orelse, env, fc, dict(bounds), visited))
            return out

        raise ValueError(f"Unsupported symbolic expression {type(node).__name__} at line {getattr(node, 'lineno', 1)}")

    def _cmp_to_constraints(
        self, lhs: SymLinear, op: ast.cmpop, rhs: SymLinear, *, truth: bool
    ) -> LinConstraint:
        # Convert `lhs op rhs` (or negated) into `expr op_norm 0` over integers
        diff = lhs.sub(rhs)
        if not truth:
            if isinstance(op, ast.Lt):
                op = ast.GtE()
            elif isinstance(op, ast.LtE):
                op = ast.Gt()
            elif isinstance(op, ast.Gt):
                op = ast.LtE()
            elif isinstance(op, ast.GtE):
                op = ast.Lt()
            elif isinstance(op, ast.Eq):
                op = ast.NotEq()
            elif isinstance(op, ast.NotEq):
                op = ast.Eq()
        if isinstance(op, ast.Lt):
            # lhs <= rhs - 1  =>  lhs - rhs + 1 <= 0
            return LinConstraint(diff.add(SymLinear.from_int(1)), "<=")
        if isinstance(op, ast.LtE):
            return LinConstraint(diff, "<=")
        if isinstance(op, ast.Gt):
            # rhs - lhs + 1 <= 0
            return LinConstraint(diff.scale(Fraction(-1)).add(SymLinear.from_int(1)), "<=")
        if isinstance(op, ast.GtE):
            # rhs - lhs <= 0
            return LinConstraint(diff.scale(Fraction(-1)), "<=")
        if isinstance(op, ast.Eq):
            return LinConstraint(diff, "==")
        if isinstance(op, ast.NotEq):
            return LinConstraint(diff, "!=")
        raise ValueError(f"Unsupported comparison operator {type(op).__name__}")

    def _eval_cond_dnf(
        self,
        test: ast.expr,
        env: dict[str, SymLinear],
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
        *,
        truth: bool,
    ) -> list[list[LinConstraint]]:
        """Evaluate a boolean test into a DNF list of conjunctions (each a list of LinConstraint)."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._eval_cond_dnf(test.operand, env, conds, bounds, truth=not truth)

        if isinstance(test, ast.Constant) and isinstance(test.value, bool):
            return [conds] if (test.value == truth) else []

        if isinstance(test, ast.BoolOp):
            is_conj = (isinstance(test.op, ast.And) and truth) or (isinstance(test.op, ast.Or) and not truth)
            if is_conj:
                cur_branches = [conds]
                for val in test.values:
                    nxt: list[list[LinConstraint]] = []
                    for br in cur_branches:
                        nxt.extend(self._eval_cond_dnf(val, env, br, bounds, truth=truth))
                    cur_branches = nxt
                return cur_branches
            # Disjoint Python short-circuit disjunction:
            #   (A or B) == A  OR  (not A and B)
            #   not (A and B) == (not A)  OR  (A and not B)
            out: list[list[LinConstraint]] = []
            prefix_branches = [conds]
            for val in test.values:
                for pbr in prefix_branches:
                    out.extend(self._eval_cond_dnf(val, env, pbr, bounds, truth=truth))
                # Next disjunct requires current operand to have taken the opposite truth value
                nxt_prefix: list[list[LinConstraint]] = []
                for pbr in prefix_branches:
                    for cbr in self._eval_cond_dnf(val, env, pbr, bounds, truth=not truth):
                        if _solve_constraints(cbr, bounds) is not None:
                            nxt_prefix.append(cbr)
                prefix_branches = nxt_prefix
                if not prefix_branches:
                    break
            return out

        if isinstance(test, ast.Compare):
            pairs = list(zip([test.left] + list(test.comparators[:-1]), test.ops, test.comparators))
            if truth:
                cur_branches = [conds]
                for lhs_n, op, rhs_n in pairs:
                    nxt = []
                    for br in cur_branches:
                        for le, lc, lb in self._eval_sym_expr(lhs_n, env, br, bounds, []):
                            for re_e, rc, _rb in self._eval_sym_expr(rhs_n, env, lc, lb, []):
                                bounds.update(_rb)
                                nxt.append(rc + [self._cmp_to_constraints(le, op, re_e, truth=True)])
                    cur_branches = nxt
                return cur_branches
            # Disjoint negation of chained compare: (not p0) OR (p0 and not p1) OR ...
            out = []
            prefix_branches = [conds]
            for lhs_n, op, rhs_n in pairs:
                nxt_prefix = []
                for pbr in prefix_branches:
                    for le, lc, lb in self._eval_sym_expr(lhs_n, env, pbr, bounds, []):
                        for re_e, rc, _rb in self._eval_sym_expr(rhs_n, env, lc, lb, []):
                            bounds.update(_rb)
                            out.append(rc + [self._cmp_to_constraints(le, op, re_e, truth=False)])
                            pos_c = rc + [self._cmp_to_constraints(le, op, re_e, truth=True)]
                            if _solve_constraints(pos_c, bounds) is not None:
                                nxt_prefix.append(pos_c)
                prefix_branches = nxt_prefix
                if not prefix_branches:
                    break
            return out

        # Truthiness of integer expression `if x:` -> `x != 0`
        out = []
        for e, c, b in self._eval_sym_expr(test, env, conds, bounds, []):
            bounds.update(b)
            out.append(c + [LinConstraint(e, "!=" if truth else "==")])
        return out

    def _explore(
        self,
        remaining: list[Any],
        env: dict[str, SymLinear],
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
        visited: list[int],
        *,
        depth: int,
    ) -> None:
        if len(self.feasible_paths) >= self.max_paths:
            self.truncated = True
            return
        if depth > self.max_depth:
            self.truncated = True
            first_ln = getattr(remaining[0], "lineno", None) if remaining else None
            self._record_terminal(
                outcome="TRUNCATED",
                line=first_ln if first_ln is not None else (visited[-1] if visited else 1),
                conds=conds,
                bounds=bounds,
                visited=visited,
                detail="Symbolic execution depth bound reached",
            )
            return

        if not remaining:
            self._record_terminal(
                outcome="RETURN",
                line=visited[-1] if visited else 1,
                conds=conds,
                bounds=bounds,
                visited=visited,
                sym_ret=None,
                detail="Implicit None return at end of function",
            )
            return

        stmt = remaining[0]
        rest = remaining[1:]

        if isinstance(stmt, _WhileResume):
            self._explore_while(stmt.loop_stmt, rest, env, conds, bounds, visited, depth=depth, unroll_k=stmt.unroll_k)
            return

        if isinstance(stmt, _ForResume):
            self._explore_for_range(
                stmt.var, stmt.next_val, stmt.stop_val, stmt.step_c, stmt.body, rest,
                env, conds, bounds, visited, depth=depth, unroll_k=stmt.unroll_k,
            )
            return

        new_visited = visited + ([stmt.lineno] if (not visited or visited[-1] != stmt.lineno) else [])
        self._record_target_if_hit(stmt.lineno, conds, bounds)

        if isinstance(stmt, ast.Pass):
            self._explore(rest, env, conds, bounds, new_visited, depth=depth)
            return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                tname = stmt.targets[0].id
                for val_e, vc, vb in self._eval_sym_expr(stmt.value, env, conds, bounds, new_visited):
                    ne = dict(env)
                    ne[tname] = val_e
                    self._explore(rest, ne, vc, vb, new_visited, depth=depth)
                return
            raise ValueError(f"Unsupported assignment target at line {stmt.lineno}")

        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
            tname = stmt.target.id
            for val_e, vc, vb in self._eval_sym_expr(stmt.value, env, conds, bounds, new_visited):
                ne = dict(env)
                ne[tname] = val_e
                self._explore(rest, ne, vc, vb, new_visited, depth=depth)
            return

        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            syn = ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value)
            ast.copy_location(syn, stmt)
            tname = stmt.target.id
            for val_e, vc, vb in self._eval_sym_expr(syn, env, conds, bounds, new_visited):
                ne = dict(env)
                ne[tname] = val_e
                self._explore(rest, ne, vc, vb, new_visited, depth=depth)
            return

        if isinstance(stmt, ast.Expr):
            for _ve, vc, vb in self._eval_sym_expr(stmt.value, env, conds, bounds, new_visited):
                self._explore(rest, env, vc, vb, new_visited, depth=depth)
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                self._record_terminal(
                    outcome="RETURN", line=stmt.lineno, conds=conds, bounds=bounds,
                    visited=new_visited, sym_ret=None, detail="Explicit return None",
                )
                return
            for val_e, vc, vb in self._eval_sym_expr(stmt.value, env, conds, bounds, new_visited):
                self._record_terminal(
                    outcome="RETURN", line=stmt.lineno, conds=vc, bounds=vb,
                    visited=new_visited, sym_ret=val_e, detail=f"Returns {val_e.format_str()}",
                )
            return

        if isinstance(stmt, ast.Assert):
            # 1. Check failing assertion path (`not test`)
            fail_branches = self._eval_cond_dnf(stmt.test, env, conds, dict(bounds), truth=False)
            for fc in fail_branches:
                if _solve_constraints(fc, bounds) is not None:
                    self._record_terminal(
                        outcome="ASSERTION_ERROR",
                        line=stmt.lineno,
                        conds=fc,
                        bounds=bounds,
                        visited=new_visited,
                        detail=f"Assertion `{_unparse_short(stmt.test)}` violated",
                    )
            # 2. Continue along passing assertion path (`test`)
            pass_branches = self._eval_cond_dnf(stmt.test, env, conds, dict(bounds), truth=True)
            for pc in pass_branches:
                if _solve_constraints(pc, bounds) is not None:
                    self._explore(rest, env, pc, dict(bounds), new_visited, depth=depth + 1)
            return

        if isinstance(stmt, ast.Raise):
            self._record_terminal(
                outcome="EXPLICIT_RAISE",
                line=stmt.lineno,
                conds=conds,
                bounds=bounds,
                visited=new_visited,
                detail=f"Reached `{_unparse_short(stmt)}`",
            )
            return

        if isinstance(stmt, ast.If):
            # True branch
            t_bounds = dict(bounds)
            t_branches = self._eval_cond_dnf(stmt.test, env, conds, t_bounds, truth=True)
            t_sat = False
            for tc in t_branches:
                if _solve_constraints(tc, t_bounds) is not None:
                    t_sat = True
                    self._explore(list(stmt.body) + rest, dict(env), tc, dict(t_bounds), new_visited, depth=depth + 1)
            if not t_sat:
                self.infeasible_branches.append({
                    "line": stmt.lineno,
                    "branch": "then",
                    "condition": _unparse_short(stmt.test),
                })

            # False branch
            f_bounds = dict(bounds)
            f_branches = self._eval_cond_dnf(stmt.test, env, conds, f_bounds, truth=False)
            f_sat = False
            for fc in f_branches:
                if _solve_constraints(fc, f_bounds) is not None:
                    f_sat = True
                    self._explore(list(stmt.orelse) + rest, dict(env), fc, dict(f_bounds), new_visited, depth=depth + 1)
            if not f_sat:
                self.infeasible_branches.append({
                    "line": stmt.lineno,
                    "branch": "else",
                    "condition": f"not ({_unparse_short(stmt.test)})",
                })
            return

        if isinstance(stmt, ast.While):
            self._explore_while(stmt, rest, env, conds, bounds, new_visited, depth=depth, unroll_k=0)
            return

        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
            if isinstance(stmt.iter, ast.Call) and isinstance(stmt.iter.func, ast.Name) and stmt.iter.func.id == "range":
                args = stmt.iter.args
                if len(args) == 1:
                    start_e, stop_n, step_c = SymLinear.from_int(0), args[0], 1
                elif len(args) == 2:
                    s_br = self._eval_sym_expr(args[0], env, conds, bounds, new_visited)
                    start_e = s_br[0][0]
                    stop_n, step_c = args[1], 1
                else:
                    raise ValueError(f"Unsupported range() arity at line {stmt.lineno}")
                stop_br = self._eval_sym_expr(stop_n, env, conds, bounds, new_visited)
                stop_e = stop_br[0][0]
                self._explore_for_range(
                    stmt.target.id, start_e, stop_e, step_c, list(stmt.body), rest,
                    env, conds, bounds, new_visited, depth=depth, unroll_k=0,
                )
                return

        raise ValueError(f"Unsupported statement {type(stmt).__name__} at line {stmt.lineno} in symbolic explorer")

    def _explore_while(
        self,
        stmt: ast.While,
        rest: list[ast.stmt],
        env: dict[str, SymLinear],
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
        visited: list[int],
        *,
        depth: int,
        unroll_k: int,
    ) -> None:
        # Exit branch (`not test`)
        f_bounds = dict(bounds)
        for fc in self._eval_cond_dnf(stmt.test, env, conds, f_bounds, truth=False):
            if _solve_constraints(fc, f_bounds) is not None:
                self._explore(rest, dict(env), fc, dict(f_bounds), visited, depth=depth + 1)

        if unroll_k >= self.max_loop_unroll:
            t_bounds = dict(bounds)
            for tc in self._eval_cond_dnf(stmt.test, env, conds, t_bounds, truth=True):
                if _solve_constraints(tc, t_bounds) is not None:
                    self.truncated = True
                    self._record_terminal(
                        outcome="TRUNCATED", line=stmt.lineno, conds=tc, bounds=t_bounds,
                        visited=visited, detail=f"While-loop unroll cap ({self.max_loop_unroll}) reached",
                    )
            return

        # Continue branch (`test`) -> execute body then loop back via composable continuation
        t_bounds = dict(bounds)
        for tc in self._eval_cond_dnf(stmt.test, env, conds, t_bounds, truth=True):
            if _solve_constraints(tc, t_bounds) is not None:
                resume = _WhileResume(stmt, unroll_k + 1)
                self._explore(list(stmt.body) + [resume] + rest, dict(env), tc, dict(t_bounds), visited, depth=depth + 1)

    def _explore_for_range(
        self,
        var: str,
        cur_val: SymLinear,
        stop_val: SymLinear,
        step_c: int,
        body: list[ast.stmt],
        rest: list[ast.stmt],
        env: dict[str, SymLinear],
        conds: list[LinConstraint],
        bounds: dict[str, tuple[int, int]],
        visited: list[int],
        *,
        depth: int,
        unroll_k: int,
    ) -> None:
        # Exit branch: cur_val >= stop_val (stop_val - cur_val <= 0)
        exit_c = conds + [LinConstraint(stop_val.sub(cur_val), "<=")]
        if _solve_constraints(exit_c, bounds) is not None:
            self._explore(rest, dict(env), exit_c, dict(bounds), visited, depth=depth + 1)

        if unroll_k >= self.max_loop_unroll:
            cont_c = conds + [LinConstraint(cur_val.sub(stop_val).add(SymLinear.from_int(1)), "<=")]
            if _solve_constraints(cont_c, bounds) is not None:
                self.truncated = True
                self._record_terminal(
                    outcome="TRUNCATED", line=body[0].lineno if body else 1,
                    conds=cont_c, bounds=bounds, visited=visited,
                    detail=f"For-loop unroll cap ({self.max_loop_unroll}) reached",
                )
            return

        # Enter branch: cur_val < stop_val (cur_val - stop_val + 1 <= 0)
        enter_c = conds + [LinConstraint(cur_val.sub(stop_val).add(SymLinear.from_int(1)), "<=")]
        if _solve_constraints(enter_c, bounds) is None:
            return
        ne = dict(env)
        ne[var] = cur_val
        resume = _ForResume(var, cur_val.add(SymLinear.from_int(step_c)), stop_val, step_c, body, unroll_k + 1)
        self._explore(list(body) + [resume] + rest, ne, enter_c, dict(bounds), visited, depth=depth + 1)


def solve_bounded_symbolic_paths(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    source = _as_str(params.get("source") if "source" in params else params.get("code"), "source", max_len=MAX_SOURCE_CHARS)
    fn_name = _as_str(params.get("function_name"), "function_name", default="", allow_empty=True).strip() or None
    max_paths = _as_int(params.get("max_paths"), "max_paths", default=64, min_val=1, max_val=MAX_SYMBOLIC_PATHS)
    max_depth = _as_int(params.get("max_depth"), "max_depth", default=24, min_val=1, max_val=MAX_SYMBOLIC_DEPTH)
    max_loop_unroll = _as_int(params.get("max_loop_unroll"), "max_loop_unroll", default=8, min_val=1, max_val=MAX_LOOP_UNROLL)
    preconditions = _as_str_list(params.get("preconditions"), "preconditions", max_items=64)

    input_bounds: dict[str, tuple[int, int]] = {}
    raw_bounds = params.get("input_bounds")
    if raw_bounds is not None:
        if not isinstance(raw_bounds, dict):
            raise ValueError("Parameter 'input_bounds' must be a dict mapping param -> [lo, hi]")
        for k, v in raw_bounds.items():
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                raise ValueError(f"input_bounds.{k} must be a 2-element list [lo, hi]")
            lo = _as_int(v[0], f"input_bounds.{k}[0]", min_val=-10**9, max_val=10**9)
            hi = _as_int(v[1], f"input_bounds.{k}[1]", min_val=-10**9, max_val=10**9)
            if lo > hi:
                raise ValueError(f"input_bounds.{k} has lo ({lo}) > hi ({hi})")
            input_bounds[_as_str(k, "param")] = (lo, hi)

    target_lines: list[int] = []
    if params.get("target_line") is not None:
        target_lines.append(_as_int(params["target_line"], "target_line", min_val=1, max_val=MAX_LINES))
    if params.get("target_lines") is not None:
        raw_tl = params["target_lines"]
        if not isinstance(raw_tl, (list, tuple)):
            raise ValueError("Parameter 'target_lines' must be a list of positive line integers")
        if len(raw_tl) > 64:
            raise ValueError("Parameter 'target_lines' exceeds cap (64)")
        for i, item in enumerate(raw_tl):
            target_lines.append(_as_int(item, f"target_lines[{i}]", min_val=1, max_val=MAX_LINES))

    tree, stats = _safe_parse_python(source)
    explorer = _BoundedSymbolicExplorer(
        tree,
        function_name=fn_name,
        input_bounds=input_bounds,
        target_lines=target_lines,
        preconditions=preconditions,
        max_paths=max_paths,
        max_depth=max_depth,
        max_loop_unroll=max_loop_unroll,
    )
    res = explorer.run()
    res["ast_stats"] = stats
    return res


# ===========================================================================
# Unified Fail-Closed Dispatchers & Auto-Discovery Aliases
# ===========================================================================
def tool_symbolic_exec_taint_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "python_ast_taint_audit":
            return _finalize_result(solve_python_ast_taint_audit(params))
        if m == "interval_abstract_interp":
            return _finalize_result(solve_interval_abstract_interp(params))
        if m == "constant_time_crypto_audit":
            return _finalize_result(solve_constant_time_crypto_audit(params))
        if m == "bounded_symbolic_paths":
            return _finalize_result(solve_bounded_symbolic_paths(params))
        return _fail(
            f"Unknown symbolic_exec_taint_oracle mode '{m}'; expected one of: {', '.join(DECLARED_MODES)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_symbolic_exec_taint_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_symbolic_exec_taint_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_symbolic_exec_taint_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 4 defensive analysis modes."""
    taint_vuln = tool_symbolic_exec_taint_oracle(
        "python_ast_taint_audit",
        {
            "source": (
                "def get_user(cursor):\n"
                "    uid = request.args.get('id')\n"
                "    q = f'SELECT * FROM users WHERE id = {uid}'\n"
                "    cursor.execute(q)\n"
            )
        },
    )
    taint_safe = tool_symbolic_exec_taint_oracle(
        "python_ast_taint_audit",
        {
            "source": (
                "def get_user(cursor):\n"
                "    uid = request.args.get('id')\n"
                "    cursor.execute('SELECT * FROM users WHERE id = ?', (uid,))\n"
            )
        },
    )

    iv_ovf = tool_symbolic_exec_taint_oracle(
        "interval_abstract_interp",
        {
            "source": (
                "def mid_buggy(lo, hi):\n"
                "    if lo <= hi:\n"
                "        return (lo + hi) // 2\n"
            ),
            "int_width": "u8",
        },
    )
    iv_safe = tool_symbolic_exec_taint_oracle(
        "interval_abstract_interp",
        {
            "source": (
                "def mid_safe(lo, hi):\n"
                "    if lo <= hi:\n"
                "        return lo + (hi - lo) // 2\n"
            ),
            "int_width": "u8",
        },
    )

    ct_vuln = tool_symbolic_exec_taint_oracle(
        "constant_time_crypto_audit",
        {
            "source": (
                "def verify(secret_mac, user_mac):\n"
                "    if secret_mac == user_mac:\n"
                "        return True\n"
                "    return False\n"
            )
        },
    )
    ct_safe = tool_symbolic_exec_taint_oracle(
        "constant_time_crypto_audit",
        {
            "source": (
                "import hmac\n"
                "def verify(secret_mac, user_mac):\n"
                "    return hmac.compare_digest(secret_mac, user_mac)\n"
            )
        },
    )

    sym_bug = tool_symbolic_exec_taint_oracle(
        "bounded_symbolic_paths",
        {
            "source": (
                "def check(x, y):\n"
                "    if x > 10:\n"
                "        if y == x - 5:\n"
                "            assert y != 12\n"
                "            return 100 // (x - 20)\n"
                "    return 0\n"
            )
        },
    )

    checks = {
        "taint_catches_sqli": bool(taint_vuln.get("ok") and not taint_vuln.get("safe") and taint_vuln.get("findings_count", 0) >= 1),
        "taint_allows_parameterized_sql": bool(taint_safe.get("ok") and taint_safe.get("safe") and taint_safe.get("suppressed_sanitized_count", 0) >= 1),
        "interval_catches_u8_midpoint_overflow": bool(iv_ovf.get("ok") and not iv_ovf.get("proven_safe")),
        "interval_proves_safe_u8_midpoint": bool(iv_safe.get("ok") and iv_safe.get("proven_safe")),
        "ct_catches_early_return_cmp": bool(ct_vuln.get("ok") and not ct_vuln.get("constant_time_safe")),
        "ct_allows_compare_digest": bool(ct_safe.get("ok") and ct_safe.get("constant_time_safe")),
        "symbolic_finds_verified_witness": bool(
            sym_bug.get("ok")
            and sym_bug.get("bugs_count", 0) >= 2
            and all(b.get("witness_verified") for b in sym_bug.get("bugs_found", []))
        ),
    }
    all_ok = all(checks.values())
    digest = hashlib.sha256(
        json.dumps({"checks": checks, "version": ORACLE_VERSION}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return _finalize_result({
        "ok": all_ok,
        "oracle": "symbolic_exec_taint_oracle",
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "demo_sha256": digest,
        "summary": {
            "taint_sqli_findings": taint_vuln.get("findings_count"),
            "taint_safe_suppressed": taint_safe.get("suppressed_sanitized_count"),
            "u8_midpoint_buggy_violations": iv_ovf.get("violations_count"),
            "u8_midpoint_safe_proven": iv_safe.get("proven_safe"),
            "ct_vuln_violations": ct_vuln.get("violations_count"),
            "ct_safe_verified": ct_safe.get("constant_time_safe"),
            "symbolic_bugs_found": sym_bug.get("bugs_count"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="symbolic_exec_taint_oracle",
        description="Tool #57: Deterministic Static Taint, Interval Abstract Interpretation & Bounded Symbolic Execution Verifier",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 defensive modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")
    sub.add_parser("schema", help="Print OpenAI function-calling tool schema as strict JSON.")
    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_SYMBOLIC_EXEC_TAINT_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #57 Symbolic Exec & Taint Oracle DEMO] "
                f"SQLi={s['taint_sqli_findings']} | SafeSQL_supp={s['taint_safe_suppressed']} | "
                f"u8Ovf={s['u8_midpoint_buggy_violations']} | u8Safe={s['u8_midpoint_safe_proven']} | "
                f"CT_vuln={s['ct_vuln_violations']} | CT_safe={s['ct_safe_verified']} | "
                f"SymBugs={s['symbolic_bugs_found']} | ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_symbolic_exec_taint_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
