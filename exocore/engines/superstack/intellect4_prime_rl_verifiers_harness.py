#!/usr/bin/env python3
"""INTELLECT-4 / Prime-RL / Verifiers / Prime Agent Local Workstation Harness.

Adopts the December 2026 Prime Intellect INTELLECT-4 (`DeepSeek-V4-Flash` 284B/13B
native RLM) + `prime-rl` (Async Off-Policy CISPO/GRPO/LoRA RL) + `verifiers` +
Prime Agent breakthroughs into the ExoCore Super-Engine Stack using pure
Python standard library + NumPy ONLY:

  1. Prime Agent Persistent Sandboxed Python Kernel + Programmatic Tool Calling
     (`PersistentCodeActKernel`):
       - Isolated persistent child `python3 -B -P -s` worker process (`shell=False`,
         stripped minimal `env`, `RLIMIT_CPU`, `RLIMIT_FSIZE=0`, parent & child
         AST import/dunder/builtin blocklist, zero `eval`/`exec`/`compile` in the
         parent process) communicating via line-delimited JSON-RPC 2.0 over pipes.
       - Preserves Python variables, functions, classes, and safe imports across cells.
       - Exposes `call_tool(tool_name, params)` (bridge to dict registries or
         `Master37ToolRouter`) and `llm_batch(prompts)` (parallel `ThreadPoolExecutor`
         sub-agent delegation) directly inside the sandboxed Python kernel.
       - Strict per-cell wall-clock timeout kill + clean worker recovery + zero
         zombie child processes on `close()` / context-manager exit.

  2. INTELLECT-4 Autonomous Context Self-Compaction Engine (`ContextSelfCompactor`):
       - Monitors active conversation token estimate against `max_context_tokens`
         and `compaction_trigger_ratio` (default `0.75`).
       - Compacts older non-pinned turns into a deterministic structured Compaction
         Checkpoint preserving: (a) 100% of pinned invariants, constraints, file
         paths, and SHA-256 proofs, (b) structured tool-call outcome summaries,
         (c) active open goals (retiring resolved goals), and (d) the latest
         `keep_recent_turns` verbatim — slashing token count >= 50% while achieving
         100% pinned-fact recall.
       - Seals each compaction event with an auditable, reversible SHA-256 lineage
         chain (`parent_sha -> compacted_sha`) and snapshot restore capability.

  3. `verifiers` + `prime-rl` Async Off-Policy CISPO / GRPO / DPO LoRA Engine:
       - `VerifiersEnvironment` + `RubricCriterion`: Modular weighted multi-rubric
         verifier with optional RLHF preference-pair rubric and SHA-256 digests.
       - `compute_grpo_advantages`: Exact zero-mean / unit-std group-relative
         advantage normalization with degenerate all-equal group handling (`0.0`,
         zero `NaN`/`Inf`).
       - `compute_cispo_objective`: Exact CISPO clipped stop-gradient importance
         sampling loss `-mean(clip(r, 1-eps_low, 1+eps_high).detach() * A * logp_cur)`
         and exact gradient `-w * A / N`, explicitly preserving nonzero gradients
         when `r > 1 + eps_high` or `r < 1 - eps_low` (contrasted against PPO clip).
       - `compute_dpo_preference_loss`: Numerically stable DPO / RLHF pairwise
         preference loss with exact analytical gradients.
       - `AsyncOffPolicyRolloutBuffer`: Policy-version lag tracker (`max_staleness_steps`),
         automatic stale rollout eviction, and `prime-rl`-compatible JSONL export.
       - `LoRACispoPolicyUpdater`: Pure-NumPy frozen-base (`W_base.flags.writeable=False`,
         `base_weight_delta == 0.0`) + low-rank LoRA (`W_eff = W_base + alpha * B @ A`)
         trainer optimizing ONLY `(A, B)` via CISPO + GRPO + DPO on verifiable
         `VerifiersEnvironment` rollouts.

  4. Canonical SHA-256 Certification Receipt (`seal_intellect4_harness_receipt`,
     `verify_intellect4_harness_receipt`) and CLI (`demo`, `cispo-check`, `compact`,
     `verify-receipt`).
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import hashlib
import hmac
import inspect
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Protocol Constants & Versioning
# ---------------------------------------------------------------------------

HARNESS_NAME = "intellect4_prime_rl_verifiers_harness"
HARNESS_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.superstack.intellect4_prime_rl_verifiers_harness.v1"
PRIME_RL_SHARD_SCHEMA = "prime_rl.off_policy_rollout.v1"
BASE_WEIGHT_MUTATION_TOL = 0.0

DEFAULT_CELL_TIMEOUT_SEC = 5.0
DEFAULT_CPU_LIMIT_SEC = 30
DEFAULT_MAX_STDOUT_CHARS = 32_768
DEFAULT_MAX_RPC_LINE_BYTES = 4_000_000
DEFAULT_COMPACTION_TRIGGER_RATIO = 0.75
DEFAULT_KEEP_RECENT_TURNS = 4
DEFAULT_CISPO_EPS_LOW = 0.20
DEFAULT_CISPO_EPS_HIGH = 0.28
DEFAULT_DPO_BETA = 0.10
DEFAULT_SEED = 20261219

SAFE_SANDBOX_MODULES: frozenset[str] = frozenset(
    {
        "array",
        "base64",
        "binascii",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "difflib",
        "enum",
        "fractions",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "numpy",
        "operator",
        "pprint",
        "random",
        "re",
        "statistics",
        "string",
        "textwrap",
        "time",
        "typing",
        "uuid",
    }
)

BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "asyncio",
        "builtins",
        "code",
        "codecs",
        "codeop",
        "compileall",
        "concurrent",
        "ctypes",
        "curses",
        "dbm",
        "fcntl",
        "fileinput",
        "ftplib",
        "gc",
        "glob",
        "grp",
        "http",
        "imaplib",
        "importlib",
        "inspect",
        "io",
        "linecache",
        "logging",
        "marshal",
        "mmap",
        "multiprocessing",
        "netrc",
        "nt",
        "os",
        "pathlib",
        "pdb",
        "pickle",
        "pkgutil",
        "platform",
        "poplib",
        "posix",
        "pty",
        "pwd",
        "resource",
        "runpy",
        "sched",
        "selectors",
        "shelve",
        "shlex",
        "shutil",
        "signal",
        "site",
        "smtplib",
        "socket",
        "socketserver",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "sysconfig",
        "tarfile",
        "tempfile",
        "termios",
        "threading",
        "tkinter",
        "trace",
        "traceback",
        "tty",
        "urllib",
        "venv",
        "webbrowser",
        "xmlrpc",
        "zipfile",
        "zipimport",
    }
)

BLOCKED_BUILTIN_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "copyright",
        "credits",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "license",
        "locals",
        "memoryview",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)

BLOCKED_ATTRIBUTE_NAMES: frozenset[str] = frozenset(
    {
        "ctypeslib",
        "format_map",
        "fromfile",
        "genfromtxt",
        "load",
        "loadtxt",
        "memmap",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
    }
)

ALLOWED_CLASS_DUNDER_DEFS: frozenset[str] = frozenset(
    {
        "__add__",
        "__bool__",
        "__contains__",
        "__eq__",
        "__ge__",
        "__getitem__",
        "__gt__",
        "__hash__",
        "__init__",
        "__iter__",
        "__le__",
        "__len__",
        "__lt__",
        "__mul__",
        "__ne__",
        "__next__",
        "__repr__",
        "__setitem__",
        "__str__",
        "__sub__",
    }
)

_SHA256_PATTERN = r"\b[0-9a-fA-F]{64}\b"
_FILE_PATH_PATTERN = (
    r"(?:(?:/(?:Volumes|Users|opt|var|etc|home|tmp)/[^\s\"'`<>|,;)\]]+)"
    r"|(?:(?:scripts|tests|docs|configs|models|artifacts)/[A-Za-z0-9._/\-]+))"
)
_INVARIANT_LINE_PATTERN = (
    r"\b(?:INVARIANT|CONSTRAINT|PINNED|MUST|NEVER|SHA-?256|ZERO\s+WEIGHT|BASE_WEIGHT_DELTA|REQUIREMENT)\b"
)
_FORMAT_FIELD_PATTERN = r"\{([^{}]*)\}"


# ---------------------------------------------------------------------------
# Canonical Serialization & Deterministic Utilities
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Convert Python / NumPy structures into strict finite JSON-serializable values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during canonical JSON sanitization: {val!r}")
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_json_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_json_sanitize(x) for x in obj]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    return str(obj)


def canonical_json_bytes(obj: Any) -> bytes:
    """Encode an object into deterministic canonical UTF-8 JSON bytes (strict finite)."""
    sanitized = _json_sanitize(obj)
    return json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of an object's canonical JSON serialization."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    """Compute exact bit-level SHA-256 hex digest of a contiguous NumPy array."""
    contig = np.ascontiguousarray(arr)
    hasher = hashlib.sha256()
    hasher.update(str(contig.dtype).encode("utf-8"))
    hasher.update(str(contig.shape).encode("utf-8"))
    hasher.update(contig.tobytes())
    return hasher.hexdigest()


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight BPE-like token count estimator (~3.8 chars/token + symbol splits)."""
    if not text:
        return 0
    char_est = math.ceil(len(text) / 3.8)
    word_pieces = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return max(1, int(round(0.55 * char_est + 0.45 * word_pieces)))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Pillar 1: AST Security Validator + Prime Agent Persistent CodeAct Kernel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ASTSecurityReport:
    """Static AST security audit result for a submitted sandbox Python snippet."""

    safe: bool
    violations: tuple[str, ...]
    statement_count: int
    imports: tuple[str, ...]
    code_sha256: str


def _format_string_has_unsafe_field(template: str) -> bool:
    """Return True if a `.format(...)` template traverses attributes or indices."""
    for match in re.finditer(_FORMAT_FIELD_PATTERN, template):
        field_expr = match.group(1).split("!", 1)[0].split(":", 1)[0]
        if "." in field_expr or "[" in field_expr or "__" in field_expr:
            return True
    return False


def validate_sandbox_code_ast(code: str) -> ASTSecurityReport:
    """Strictly validate Python code AST before allowing sandbox worker execution.

    Enforces:
      - Zero blocked or non-allowlisted imports (`os`, `subprocess`, `sys`, etc.)
      - Zero relative imports or underscore-prefixed imports
      - Zero dunder attribute access (`__class__`, `__subclasses__`, `__globals__`, etc.)
      - Zero dunder name references (`__builtins__`, `__import__`, etc.)
      - Zero blocked builtin references/calls (`open`, `eval`, `exec`, `compile`, `getattr`, etc.)
      - Zero unsafe `.format` / `.format_map` attribute traversal escapes
      - Zero dangerous NumPy I/O or ctypes attributes (`ctypeslib`, `fromfile`, `memmap`, etc.)
    """
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    if not isinstance(code, str):
        return ASTSecurityReport(
            safe=False,
            violations=("Code payload must be a string",),
            statement_count=0,
            imports=(),
            code_sha256=code_sha,
        )

    try:
        tree = ast.parse(code, filename="<codeact_cell>", mode="exec")
    except SyntaxError as exc:
        return ASTSecurityReport(
            safe=False,
            violations=(f"SyntaxError: {exc.msg} (line {exc.lineno})",),
            statement_count=0,
            imports=(),
            code_sha256=code_sha,
        )

    violations: list[str] = []
    imports_seen: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                imports_seen.append(alias.name)
                if root_mod in BLOCKED_MODULES or root_mod not in SAFE_SANDBOX_MODULES:
                    violations.append(f"Blocked module import: {alias.name!r}")
                if alias.asname and alias.asname.startswith("__") and alias.asname.endswith("__"):
                    violations.append(f"Blocked dunder import alias: {alias.asname!r}")

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Blocked relative import")
                continue
            mod_name = node.module or ""
            root_mod = mod_name.split(".", 1)[0]
            imports_seen.append(mod_name)
            if not root_mod or root_mod in BLOCKED_MODULES or root_mod not in SAFE_SANDBOX_MODULES:
                violations.append(f"Blocked module import-from: {mod_name!r}")
            for alias in node.names:
                if alias.name == "*":
                    violations.append(f"Blocked wildcard import from {mod_name!r}")
                elif alias.name.startswith("_"):
                    violations.append(f"Blocked private/dunder symbol import: {alias.name!r}")
                elif alias.name in BLOCKED_ATTRIBUTE_NAMES:
                    violations.append(f"Blocked attribute import: {alias.name!r}")

        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                violations.append(f"Blocked dunder attribute access: {attr!r}")
            elif attr in BLOCKED_ATTRIBUTE_NAMES:
                violations.append(f"Blocked attribute access: {attr!r}")

        elif isinstance(node, ast.Name):
            ident = node.id
            if ident.startswith("__") and ident.endswith("__"):
                violations.append(f"Blocked dunder identifier: {ident!r}")
            elif ident in BLOCKED_BUILTIN_NAMES:
                violations.append(f"Blocked builtin/identifier reference: {ident!r}")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("__") and node.name.endswith("__"):
                if node.name not in ALLOWED_CLASS_DUNDER_DEFS:
                    violations.append(f"Blocked dunder function definition: {node.name!r}")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                target = node.func.value
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    if _format_string_has_unsafe_field(target.value):
                        violations.append("Blocked unsafe attribute/index traversal in str.format()")
                else:
                    violations.append("Blocked dynamic str.format() on non-literal receiver")

    dedup_violations = tuple(dict.fromkeys(violations))
    return ASTSecurityReport(
        safe=len(dedup_violations) == 0,
        violations=dedup_violations,
        statement_count=len(tree.body),
        imports=tuple(dict.fromkeys(imports_seen)),
        code_sha256=code_sha,
    )


# Child worker script executed in an isolated `python3 -B -P -s` child process.
# Uses stdlib `code.InteractiveInterpreter` (zero `eval`/`exec`/`compile` calls
# anywhere in parent or worker source) and communicates strictly via line-delimited
# JSON-RPC 2.0 over stdin/stdout pipes while redirecting user stdout/stderr.
_WORKER_BOOTSTRAP = r"""
import ast
import builtins
import code
import importlib
import io
import json
import math
import os
import re
import sys
import traceback
import types

try:
    import resource as _resource
except Exception:
    _resource = None

_CPU_LIMIT = int(os.environ.get("CODEACT_CPU_LIMIT_SEC", "30"))
if _resource is not None:
    try:
        _resource.setrlimit(_resource.RLIMIT_CPU, (_CPU_LIMIT, _CPU_LIMIT))
    except Exception:
        pass
    try:
        _resource.setrlimit(_resource.RLIMIT_FSIZE, (0, 0))
    except Exception:
        pass

_SAFE_MODULES = frozenset(json.loads(os.environ.get("CODEACT_SAFE_MODULES_JSON", "[]")))
_BLOCKED_NAMES = frozenset(json.loads(os.environ.get("CODEACT_BLOCKED_NAMES_JSON", "[]")))
_BLOCKED_ATTRS = frozenset(json.loads(os.environ.get("CODEACT_BLOCKED_ATTRS_JSON", "[]")))
_ALLOWED_CLASS_DUNDERS = frozenset(json.loads(os.environ.get("CODEACT_ALLOWED_DUNDERS_JSON", "[]")))
_MAX_STDOUT = int(os.environ.get("CODEACT_MAX_STDOUT_CHARS", "32768"))
_FORMAT_FIELD_PAT = r"\{([^{}]*)\}"

_PROTO_IN = sys.stdin
_PROTO_OUT = sys.stdout
_RPC_COUNTER = 0
_SAFE_NUMPY_CACHE = None


def _build_safe_numpy():
    global _SAFE_NUMPY_CACHE
    if _SAFE_NUMPY_CACHE is not None:
        return _SAFE_NUMPY_CACHE
    _real_np = importlib.import_module("numpy")
    _safe_linalg = types.SimpleNamespace(
        norm=_real_np.linalg.norm,
        inv=_real_np.linalg.inv,
        pinv=_real_np.linalg.pinv,
        solve=_real_np.linalg.solve,
        det=_real_np.linalg.det,
        svd=_real_np.linalg.svd,
        eig=_real_np.linalg.eig,
        eigh=_real_np.linalg.eigh,
        qr=_real_np.linalg.qr,
        cholesky=_real_np.linalg.cholesky,
        matrix_rank=_real_np.linalg.matrix_rank,
    )
    _exports = [
        "abs", "all", "allclose", "any", "arange", "arccos", "arcsin", "arctan",
        "arctan2", "argmax", "argmin", "argsort", "array", "asarray", "atleast_1d",
        "atleast_2d", "bool_", "ceil", "clip", "column_stack", "concatenate",
        "corrcoef", "cos", "cosh", "cov", "cumsum", "cumprod", "diag", "diff",
        "dot", "e", "einsum", "empty", "equal", "exp", "expand_dims", "expm1",
        "eye", "fabs", "float32", "float64", "floor", "full", "gradient",
        "histogram", "hstack", "inf", "inner", "int32", "int64", "interp",
        "isclose", "isfinite", "isinf", "isnan", "kron", "linspace", "log",
        "log10", "log1p", "log2", "logaddexp", "logical_and", "logical_not",
        "logical_or", "logspace", "matmul", "max", "maximum", "mean", "median",
        "meshgrid", "min", "minimum", "nan", "ndarray", "newaxis", "nonzero",
        "ones", "ones_like", "outer", "percentile", "pi", "poly1d", "polyfit",
        "polyval", "power", "prod", "quantile", "ravel", "repeat", "reshape",
        "roll", "round", "row_stack", "searchsorted", "sign", "sin", "sinh",
        "size", "sort", "split", "sqrt", "square", "squeeze", "stack", "std",
        "sum", "swapaxes", "tan", "tanh", "tensordot", "tile", "trace",
        "transpose", "tril", "triu", "unique", "var", "vdot", "vstack", "where",
        "zeros", "zeros_like",
    ]
    ns = {"linalg": _safe_linalg, "random": types.SimpleNamespace(default_rng=_real_np.random.default_rng)}
    for name in _exports:
        if hasattr(_real_np, name):
            ns[name] = getattr(_real_np, name)
    _SAFE_NUMPY_CACHE = types.SimpleNamespace(**ns)
    return _SAFE_NUMPY_CACHE


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are blocked in sandbox")
    root = name.split(".", 1)[0]
    if root not in _SAFE_MODULES:
        raise ImportError(f"Module {name!r} is not permitted in sandbox")
    if root == "numpy":
        if name != "numpy":
            raise ImportError(f"Submodule {name!r} is not permitted; use 'import numpy as np'")
        return _build_safe_numpy()
    mod = importlib.import_module(name)
    if fromlist:
        for item in fromlist:
            if item.startswith("_") or item in _BLOCKED_ATTRS:
                raise ImportError(f"Importing {item!r} from {name!r} is blocked")
    return mod


def _check_ast_child(source):
    tree = ast.parse(source, filename="<codeact_cell>", mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _SAFE_MODULES:
                    raise PermissionError(f"Blocked module import: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise PermissionError("Blocked relative import")
            root = (node.module or "").split(".", 1)[0]
            if not root or root not in _SAFE_MODULES:
                raise PermissionError(f"Blocked module import-from: {node.module!r}")
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_") or alias.name in _BLOCKED_ATTRS:
                    raise PermissionError(f"Blocked import symbol: {alias.name!r}")
        elif isinstance(node, ast.Attribute):
            if (node.attr.startswith("__") and node.attr.endswith("__")) or node.attr in _BLOCKED_ATTRS:
                raise PermissionError(f"Blocked attribute access: {node.attr!r}")
        elif isinstance(node, ast.Name):
            if (node.id.startswith("__") and node.id.endswith("__")) or node.id in _BLOCKED_NAMES:
                raise PermissionError(f"Blocked identifier: {node.id!r}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("__") and node.name.endswith("__") and node.name not in _ALLOWED_CLASS_DUNDERS:
                raise PermissionError(f"Blocked dunder method definition: {node.name!r}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                target = node.func.value
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    for m in re.finditer(_FORMAT_FIELD_PAT, target.value):
                        expr = m.group(1).split("!", 1)[0].split(":", 1)[0]
                        if "." in expr or "[" in expr or "__" in expr:
                            raise PermissionError("Blocked unsafe str.format() traversal")
                else:
                    raise PermissionError("Blocked dynamic str.format()")
    return tree


def _to_wire_value(val, depth=0):
    if depth > 8:
        return repr(val)
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else repr(val)
    if hasattr(val, "tolist") and callable(val.tolist):
        try:
            return _to_wire_value(val.tolist(), depth + 1)
        except Exception:
            return repr(val)
    if hasattr(val, "item") and callable(val.item):
        try:
            return _to_wire_value(val.item(), depth + 1)
        except Exception:
            return repr(val)
    if isinstance(val, (list, tuple)):
        return [_to_wire_value(x, depth + 1) for x in val[:2048]]
    if isinstance(val, dict):
        out = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 512:
                break
            out[str(k)] = _to_wire_value(v, depth + 1)
        return out
    if isinstance(val, (set, frozenset)):
        return [_to_wire_value(x, depth + 1) for x in list(val)[:512]]
    return repr(val)


def _proto_send(msg):
    line = json.dumps(msg, ensure_ascii=True, allow_nan=False) + "\n"
    _PROTO_OUT.write(line)
    _PROTO_OUT.flush()


def _rpc_callback(method, params):
    global _RPC_COUNTER
    _RPC_COUNTER += 1
    req_id = f"cb-{_RPC_COUNTER}"
    _proto_send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": _to_wire_value(params)})
    raw = _PROTO_IN.readline()
    if not raw:
        raise RuntimeError("Parent JSON-RPC pipe closed during callback")
    resp = json.loads(raw)
    if "error" in resp and resp["error"] is not None:
        err_msg = resp["error"].get("message", "RPC error") if isinstance(resp["error"], dict) else str(resp["error"])
        raise RuntimeError(err_msg)
    return resp.get("result")


def _tool_call_bridge(tool_name, params=None):
    if not isinstance(tool_name, str) or not tool_name:
        raise ValueError("tool_name must be a non-empty string")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    res = _rpc_callback("call_tool", {"tool_name": tool_name, "params": params})
    if isinstance(res, dict) and "value" in res:
        return res["value"]
    return res


def _llm_batch_bridge(prompts, max_concurrency=None):
    if not isinstance(prompts, (list, tuple)):
        raise ValueError("prompts must be a list or tuple")
    payload = {"prompts": list(prompts)}
    if max_concurrency is not None:
        payload["max_concurrency"] = int(max_concurrency)
    res = _rpc_callback("llm_batch", payload)
    if isinstance(res, dict) and "responses" in res:
        return res["responses"]
    return res


_SAFE_BUILTIN_KEYS = [
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "classmethod", "complex", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "hasattr", "hash",
    "hex", "id", "int", "isinstance", "issubclass", "iter", "len", "list",
    "map", "max", "min", "next", "object", "oct", "ord", "pow", "print",
    "property", "range", "repr", "reversed", "round", "set", "slice",
    "sorted", "staticmethod", "str", "sum", "super", "tuple", "type", "zip",
    "ArithmeticError", "AssertionError", "AttributeError", "Exception",
    "FloatingPointError", "IndexError", "KeyError", "LookupError",
    "NameError", "NotImplementedError", "OverflowError", "PermissionError",
    "RuntimeError", "StopIteration", "SyntaxError", "TypeError",
    "ValueError", "ZeroDivisionError", "True", "False", "None",
]
_LOCKED_BUILTINS = {k: getattr(builtins, k) for k in _SAFE_BUILTIN_KEYS if hasattr(builtins, k)}
_LOCKED_BUILTINS["__build_class__"] = builtins.__build_class__
_LOCKED_BUILTINS["__import__"] = _safe_import

_USER_NS = {
    "__name__": "__codeact_sandbox__",
    "__builtins__": _LOCKED_BUILTINS,
    "call_tool": _tool_call_bridge,
    "llm_batch": _llm_batch_bridge,
}


class _SandboxInterpreter(code.InteractiveInterpreter):
    def __init__(self, locals_dict):
        super().__init__(locals=locals_dict)
        self.error_summary = None
        self.error_traceback = None

    def showsyntaxerror(self, filename=None, **kwargs):
        exc_type, exc_val, _ = sys.exc_info()
        tname = exc_type.__name__ if exc_type else "SyntaxError"
        self.error_summary = f"{tname}: {exc_val}"
        self.error_traceback = "".join(traceback.format_exception_only(exc_type, exc_val))

    def showtraceback(self):
        exc_type, exc_val, exc_tb = sys.exc_info()
        tname = exc_type.__name__ if exc_type else "RuntimeError"
        self.error_summary = f"{tname}: {exc_val}"
        self.error_traceback = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))


_INTERP = _SandboxInterpreter(_USER_NS)
_RESERVED_NS_KEYS = frozenset({"__name__", "__builtins__", "call_tool", "llm_batch"})


def _execute_cell(source):
    _USER_NS["call_tool"] = _tool_call_bridge
    _USER_NS["llm_batch"] = _llm_batch_bridge
    _INTERP.error_summary = None
    _INTERP.error_traceback = None

    tree = _check_ast_child(source)
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    last_val = [None]
    has_val = [False]

    def _capture_hook(val):
        if val is not None:
            last_val[0] = val
            has_val[0] = True

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    old_hook = sys.displayhook
    sys.stdout = out_buf
    sys.stderr = err_buf
    sys.displayhook = _capture_hook
    try:
        for stmt in tree.body:
            last_val[0] = None
            has_val[0] = False
            stmt_src = ast.unparse(stmt) + "\n"
            more = _INTERP.runsource(stmt_src, "<codeact_cell>", "single")
            if more:
                _INTERP.runsource(stmt_src + "\n", "<codeact_cell>", "single")
            if _INTERP.error_summary is not None:
                break
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        sys.displayhook = old_hook

    stdout_text = out_buf.getvalue()
    if len(stdout_text) > _MAX_STDOUT:
        stdout_text = stdout_text[:_MAX_STDOUT] + "\n...[truncated]"
    stderr_text = err_buf.getvalue()
    if len(stderr_text) > _MAX_STDOUT:
        stderr_text = stderr_text[:_MAX_STDOUT] + "\n...[truncated]"

    ok = _INTERP.error_summary is None
    user_vars = sorted(k for k in _USER_NS.keys() if k not in _RESERVED_NS_KEYS and not k.startswith("_"))
    return {
        "ok": ok,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "has_result": bool(has_val[0] and ok),
        "result_value": _to_wire_value(last_val[0]) if (has_val[0] and ok) else None,
        "result_repr": repr(last_val[0])[:4096] if (has_val[0] and ok) else None,
        "variables": user_vars,
        "error": _INTERP.error_summary,
        "traceback": _INTERP.error_traceback,
    }


def _inspect_state():
    state = {}
    for k in sorted(_USER_NS.keys()):
        if k in _RESERVED_NS_KEYS or k.startswith("_"):
            continue
        state[k] = type(_USER_NS[k]).__name__
    return {"variables": state}


_proto_send({"jsonrpc": "2.0", "method": "ready", "params": {"pid": os.getpid()}})

while True:
    _line = _PROTO_IN.readline()
    if not _line:
        break
    _line = _line.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
    except Exception as _exc:
        _proto_send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {_exc}"}})
        continue
    _req_id = _req.get("id")
    _method = _req.get("method")
    _params = _req.get("params") or {}
    if _method == "shutdown":
        _proto_send({"jsonrpc": "2.0", "id": _req_id, "result": {"ok": True}})
        break
    if _method == "ping":
        _proto_send({"jsonrpc": "2.0", "id": _req_id, "result": {"pong": True, "pid": os.getpid()}})
        continue
    if _method == "inspect_state":
        _proto_send({"jsonrpc": "2.0", "id": _req_id, "result": _inspect_state()})
        continue
    if _method == "execute":
        try:
            _res = _execute_cell(_params.get("code", ""))
            _proto_send({"jsonrpc": "2.0", "id": _req_id, "result": _res})
        except Exception as _exc:
            _proto_send({
                "jsonrpc": "2.0",
                "id": _req_id,
                "result": {
                    "ok": False,
                    "stdout": "",
                    "stderr": "",
                    "has_result": False,
                    "result_value": None,
                    "result_repr": None,
                    "variables": sorted(k for k in _USER_NS.keys() if k not in _RESERVED_NS_KEYS and not k.startswith("_")),
                    "error": f"{type(_exc).__name__}: {_exc}",
                    "traceback": traceback.format_exc(),
                },
            })
        continue
    _proto_send({"jsonrpc": "2.0", "id": _req_id, "error": {"code": -32601, "message": f"Unknown method: {_method}"}})
"""


@dataclass(frozen=True)
class ToolCallRecord:
    """Audit record for a `call_tool(...)` invocation executed from inside the kernel."""

    cell_id: int
    tool_name: str
    params: dict[str, Any]
    ok: bool
    latency_ms: float
    result_sha256: str
    error: str | None = None


@dataclass(frozen=True)
class LLMBatchRecord:
    """Audit record for an `llm_batch(...)` parallel sub-agent delegation call."""

    cell_id: int
    prompt_count: int
    max_workers_used: int
    ok: bool
    latency_ms: float
    responses_sha256: str
    error: str | None = None


@dataclass(frozen=True)
class KernelExecutionResult:
    """Structured result returned by `PersistentCodeActKernel.execute(...)`."""

    cell_id: int
    ok: bool
    stdout: str
    stderr: str
    result_value: Any
    result_repr: str | None
    variables: tuple[str, ...]
    error: str | None
    traceback: str | None
    timed_out: bool
    security_blocked: bool
    security_violations: tuple[str, ...]
    tool_calls_count: int
    llm_batch_calls_count: int
    elapsed_ms: float
    worker_pid: int | None
    recovered_after_fault: bool = False


class PersistentCodeActKernel:
    """Prime Agent Persistent Sandboxed Python Kernel with Programmatic Tool Calling.

    Spawns an isolated persistent `python3 -B -P -s` child worker (`shell=False`,
    stripped env, `RLIMIT_CPU`, `RLIMIT_FSIZE=0`) communicating over line-delimited
    JSON-RPC 2.0 pipes. Preserves Python state across cells while exposing
    `call_tool(tool_name, params)` and parallel `llm_batch(prompts)` inside the
    sandboxed Python runtime.
    """

    def __init__(
        self,
        *,
        tool_registry: Any = None,
        llm_fn: Callable[[Any], Any] | None = None,
        llm_batch_fn: Callable[[Sequence[Any]], Sequence[Any]] | None = None,
        cell_timeout_sec: float = DEFAULT_CELL_TIMEOUT_SEC,
        cpu_limit_sec: int = DEFAULT_CPU_LIMIT_SEC,
        max_stdout_chars: int = DEFAULT_MAX_STDOUT_CHARS,
        max_llm_batch_workers: int = 8,
        auto_recover: bool = True,
        python_executable: str | None = None,
    ) -> None:
        self._tool_registry = tool_registry
        self._llm_fn = llm_fn
        self._llm_batch_fn = llm_batch_fn
        self.cell_timeout_sec = max(0.05, float(cell_timeout_sec))
        self.cpu_limit_sec = max(1, int(cpu_limit_sec))
        self.max_stdout_chars = max(256, int(max_stdout_chars))
        self.max_llm_batch_workers = max(1, int(max_llm_batch_workers))
        self.auto_recover = bool(auto_recover)
        self._python_executable = python_executable or sys.executable

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._read_buf = bytearray()
        self._cell_counter = 0
        self._closed = False
        self._restart_count = 0

        self.tool_call_log: list[ToolCallRecord] = []
        self.llm_batch_log: list[LLMBatchRecord] = []

        self._spawn_worker()

    def __enter__(self) -> PersistentCodeActKernel:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._proc is None:
                return None
            return self._proc.pid

    @property
    def is_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def restart_count(self) -> int:
        return self._restart_count

    def _build_stripped_env(self) -> dict[str, str]:
        return {
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "CODEACT_CPU_LIMIT_SEC": str(self.cpu_limit_sec),
            "CODEACT_MAX_STDOUT_CHARS": str(self.max_stdout_chars),
            "CODEACT_SAFE_MODULES_JSON": json.dumps(sorted(SAFE_SANDBOX_MODULES)),
            "CODEACT_BLOCKED_NAMES_JSON": json.dumps(sorted(BLOCKED_BUILTIN_NAMES)),
            "CODEACT_BLOCKED_ATTRS_JSON": json.dumps(sorted(BLOCKED_ATTRIBUTE_NAMES)),
            "CODEACT_ALLOWED_DUNDERS_JSON": json.dumps(sorted(ALLOWED_CLASS_DUNDER_DEFS)),
        }

    def _spawn_worker(self) -> None:
        self._terminate_worker_locked()
        self._read_buf = bytearray()
        cmd = [self._python_executable, "-B", "-P", "-s", "-c", _WORKER_BOOTSTRAP]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._build_stripped_env(),
            bufsize=0,
            shell=False,
            start_new_session=(os.name == "posix"),
        )
        ready_msg = self._read_rpc_message_locked(deadline=time.monotonic() + max(5.0, self.cell_timeout_sec))
        if not isinstance(ready_msg, dict) or ready_msg.get("method") != "ready":
            self._terminate_worker_locked()
            raise RuntimeError(f"Sandboxed kernel worker failed handshake: {ready_msg!r}")

    def _terminate_worker_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._read_buf = bytearray()
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if os.name == "posix" and hasattr(os, "killpg") and hasattr(signal, "SIGTERM"):
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError, AttributeError):
                        proc.terminate()
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    if os.name == "posix" and hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError, OSError, AttributeError):
                            proc.kill()
                    else:
                        proc.kill()
                    proc.wait(timeout=2.0)
            else:
                proc.wait(timeout=1.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def _send_rpc_message_locked(self, payload: Mapping[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise RuntimeError("Kernel worker process is not running")
        wire = (json.dumps(_json_sanitize(payload), ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
        fd = self._proc.stdin.fileno()
        total = 0
        while total < len(wire):
            written = os.write(fd, wire[total:])
            if written <= 0:
                raise BrokenPipeError("Failed writing JSON-RPC frame to worker stdin")
            total += written

    def _read_rpc_message_locked(self, deadline: float) -> dict[str, Any] | None:
        """Read one line-delimited JSON-RPC frame with exact wall-clock deadline enforcement."""
        if self._proc is None or self._proc.stdout is None:
            return None
        fd = self._proc.stdout.fileno()
        while True:
            nl_idx = self._read_buf.find(b"\n")
            if nl_idx != -1:
                raw_line = bytes(self._read_buf[:nl_idx])
                del self._read_buf[: nl_idx + 1]
                if not raw_line.strip():
                    continue
                return json.loads(raw_line.decode("utf-8"))

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError("Cell execution exceeded wall-clock timeout")

            with selectors.DefaultSelector() as sel:
                sel.register(fd, selectors.EVENT_READ)
                events = sel.select(timeout=remaining)
            if not events:
                raise TimeoutError("Cell execution exceeded wall-clock timeout")

            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            self._read_buf.extend(chunk)
            if len(self._read_buf) > DEFAULT_MAX_RPC_LINE_BYTES:
                raise RuntimeError("Worker JSON-RPC response exceeded maximum wire frame size")

    def _dispatch_tool_call(self, cell_id: int, tool_name: str, params: dict[str, Any]) -> tuple[bool, Any, str | None]:
        t0 = time.perf_counter()
        reg = self._tool_registry
        if reg is None:
            err = f"No tool_registry configured for tool {tool_name!r}"
            self.tool_call_log.append(
                ToolCallRecord(
                    cell_id=cell_id,
                    tool_name=tool_name,
                    params=copy.deepcopy(params),
                    ok=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    result_sha256=sha256_canonical({"error": err}),
                    error=err,
                )
            )
            return False, None, err

        try:
            if isinstance(reg, Mapping):
                if tool_name not in reg:
                    raise KeyError(f"Unknown tool: {tool_name!r}")
                fn = reg[tool_name]
                sig = inspect.signature(fn)
                pos_params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if len(pos_params) == 1 and pos_params[0].name not in params:
                    result = fn(params)
                elif has_varkw or (params and all(k in sig.parameters for k in params)):
                    result = fn(**params)
                elif len(pos_params) == 1 or has_varargs:
                    result = fn(params)
                elif not params and len(pos_params) == 0:
                    result = fn()
                else:
                    result = fn(params)
            elif hasattr(reg, "dispatch_tool") and callable(reg.dispatch_tool):
                result = reg.dispatch_tool(tool_name, params)
            elif hasattr(reg, "call_tool") and callable(reg.call_tool):
                result = reg.call_tool(tool_name, params)
            elif callable(reg):
                result = reg(tool_name, params)
            else:
                raise TypeError(f"Unsupported tool_registry type: {type(reg).__name__}")

            sanitized = _json_sanitize(result)
            self.tool_call_log.append(
                ToolCallRecord(
                    cell_id=cell_id,
                    tool_name=tool_name,
                    params=copy.deepcopy(params),
                    ok=True,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    result_sha256=sha256_canonical(sanitized),
                    error=None,
                )
            )
            return True, sanitized, None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self.tool_call_log.append(
                ToolCallRecord(
                    cell_id=cell_id,
                    tool_name=tool_name,
                    params=copy.deepcopy(params),
                    ok=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    result_sha256=sha256_canonical({"error": err}),
                    error=err,
                )
            )
            return False, None, err

    def _default_subagent_responder(self, prompt: Any) -> str:
        text = str(prompt).strip()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return f"[subagent:{digest}] {text}"

    def _dispatch_llm_batch(
        self,
        cell_id: int,
        prompts: Sequence[Any],
        max_concurrency: int | None = None,
    ) -> tuple[bool, list[Any] | None, str | None]:
        t0 = time.perf_counter()
        prompt_list = list(prompts)
        workers = max(1, min(len(prompt_list) or 1, max_concurrency or self.max_llm_batch_workers, self.max_llm_batch_workers))
        try:
            if not prompt_list:
                responses: list[Any] = []
            elif self._llm_batch_fn is not None:
                responses = [_json_sanitize(x) for x in self._llm_batch_fn(prompt_list)]
            else:
                worker_fn = self._llm_fn if self._llm_fn is not None else self._default_subagent_responder
                results: list[Any] = [None] * len(prompt_list)
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    future_map = {pool.submit(worker_fn, p): idx for idx, p in enumerate(prompt_list)}
                    for fut in concurrent.futures.as_completed(future_map):
                        idx = future_map[fut]
                        results[idx] = _json_sanitize(fut.result())
                responses = results

            self.llm_batch_log.append(
                LLMBatchRecord(
                    cell_id=cell_id,
                    prompt_count=len(prompt_list),
                    max_workers_used=workers,
                    ok=True,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    responses_sha256=sha256_canonical(responses),
                    error=None,
                )
            )
            return True, responses, None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self.llm_batch_log.append(
                LLMBatchRecord(
                    cell_id=cell_id,
                    prompt_count=len(prompt_list),
                    max_workers_used=workers,
                    ok=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    responses_sha256=sha256_canonical({"error": err}),
                    error=err,
                )
            )
            return False, None, err

    def execute(self, code: str, *, timeout_sec: float | None = None) -> KernelExecutionResult:
        """Validate AST and execute one Python cell inside the persistent sandbox worker."""
        t0 = time.perf_counter()
        with self._lock:
            if self._closed:
                raise RuntimeError("PersistentCodeActKernel has been closed")

            self._cell_counter += 1
            cell_id = self._cell_counter
            audit = validate_sandbox_code_ast(code)
            if not audit.safe:
                return KernelExecutionResult(
                    cell_id=cell_id,
                    ok=False,
                    stdout="",
                    stderr="",
                    result_value=None,
                    result_repr=None,
                    variables=(),
                    error=f"SecurityError: {'; '.join(audit.violations)}",
                    traceback=None,
                    timed_out=False,
                    security_blocked=True,
                    security_violations=audit.violations,
                    tool_calls_count=0,
                    llm_batch_calls_count=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    worker_pid=self.worker_pid,
                )

            recovered_before_exec = False
            if self._proc is None or self._proc.poll() is not None:
                if not self.auto_recover:
                    raise RuntimeError("Kernel worker process is dead and auto_recover=False")
                self._restart_count += 1
                self._spawn_worker()
                recovered_before_exec = True

            req_id = f"cell-{cell_id}"
            effective_timeout = self.cell_timeout_sec if timeout_sec is None else max(0.05, float(timeout_sec))
            deadline = time.monotonic() + effective_timeout
            tool_calls_in_cell = 0
            llm_batches_in_cell = 0
            active_pid = self.worker_pid

            try:
                self._send_rpc_message_locked(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "execute",
                        "params": {"code": code, "cell_id": cell_id},
                    }
                )
                while True:
                    msg = self._read_rpc_message_locked(deadline=deadline)
                    if msg is None:
                        raise RuntimeError("Kernel worker terminated unexpectedly during cell execution")

                    if msg.get("id") == req_id and ("result" in msg or "error" in msg):
                        if "error" in msg and msg["error"] is not None:
                            err_text = str(msg["error"])
                            return KernelExecutionResult(
                                cell_id=cell_id,
                                ok=False,
                                stdout="",
                                stderr="",
                                result_value=None,
                                result_repr=None,
                                variables=(),
                                error=err_text,
                                traceback=None,
                                timed_out=False,
                                security_blocked=False,
                                security_violations=(),
                                tool_calls_count=tool_calls_in_cell,
                                llm_batch_calls_count=llm_batches_in_cell,
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                                worker_pid=active_pid,
                                recovered_after_fault=recovered_before_exec,
                            )
                        res = msg["result"]
                        return KernelExecutionResult(
                            cell_id=cell_id,
                            ok=bool(res.get("ok", False)),
                            stdout=str(res.get("stdout", "")),
                            stderr=str(res.get("stderr", "")),
                            result_value=res.get("result_value"),
                            result_repr=res.get("result_repr"),
                            variables=tuple(res.get("variables", ())),
                            error=res.get("error"),
                            traceback=res.get("traceback"),
                            timed_out=False,
                            security_blocked=False,
                            security_violations=(),
                            tool_calls_count=tool_calls_in_cell,
                            llm_batch_calls_count=llm_batches_in_cell,
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                            worker_pid=active_pid,
                            recovered_after_fault=recovered_before_exec,
                        )

                    method = msg.get("method")
                    cb_id = msg.get("id")
                    cb_params = msg.get("params") or {}
                    if method == "call_tool":
                        tool_calls_in_cell += 1
                        ok_call, val, err = self._dispatch_tool_call(
                            cell_id=cell_id,
                            tool_name=str(cb_params.get("tool_name", "")),
                            params=dict(cb_params.get("params") or {}),
                        )
                        if ok_call:
                            self._send_rpc_message_locked(
                                {"jsonrpc": "2.0", "id": cb_id, "result": {"value": val}}
                            )
                        else:
                            self._send_rpc_message_locked(
                                {"jsonrpc": "2.0", "id": cb_id, "error": {"code": -32000, "message": err or "Tool call failed"}}
                            )
                    elif method == "llm_batch":
                        llm_batches_in_cell += 1
                        ok_batch, responses, err = self._dispatch_llm_batch(
                            cell_id=cell_id,
                            prompts=cb_params.get("prompts") or [],
                            max_concurrency=cb_params.get("max_concurrency"),
                        )
                        if ok_batch:
                            self._send_rpc_message_locked(
                                {"jsonrpc": "2.0", "id": cb_id, "result": {"responses": responses}}
                            )
                        else:
                            self._send_rpc_message_locked(
                                {"jsonrpc": "2.0", "id": cb_id, "error": {"code": -32001, "message": err or "llm_batch failed"}}
                            )
                    else:
                        self._send_rpc_message_locked(
                            {"jsonrpc": "2.0", "id": cb_id, "error": {"code": -32601, "message": f"Unsupported callback: {method}"}}
                        )

            except TimeoutError:
                self._terminate_worker_locked()
                recovered = False
                if self.auto_recover and not self._closed:
                    self._restart_count += 1
                    self._spawn_worker()
                    recovered = True
                return KernelExecutionResult(
                    cell_id=cell_id,
                    ok=False,
                    stdout="",
                    stderr="",
                    result_value=None,
                    result_repr=None,
                    variables=(),
                    error=f"TimeoutError: Cell execution exceeded {effective_timeout:.2f}s limit; worker killed and reaped",
                    traceback=None,
                    timed_out=True,
                    security_blocked=False,
                    security_violations=(),
                    tool_calls_count=tool_calls_in_cell,
                    llm_batch_calls_count=llm_batches_in_cell,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    worker_pid=self.worker_pid,
                    recovered_after_fault=recovered,
                )
            except Exception as exc:
                self._terminate_worker_locked()
                recovered = False
                if self.auto_recover and not self._closed:
                    self._restart_count += 1
                    self._spawn_worker()
                    recovered = True
                return KernelExecutionResult(
                    cell_id=cell_id,
                    ok=False,
                    stdout="",
                    stderr="",
                    result_value=None,
                    result_repr=None,
                    variables=(),
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=None,
                    timed_out=False,
                    security_blocked=False,
                    security_violations=(),
                    tool_calls_count=tool_calls_in_cell,
                    llm_batch_calls_count=llm_batches_in_cell,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    worker_pid=self.worker_pid,
                    recovered_after_fault=recovered,
                )

    def inspect_state(self) -> dict[str, str]:
        """Inspect currently defined user variables and their types inside the worker."""
        with self._lock:
            if self._closed or self._proc is None or self._proc.poll() is not None:
                return {}
            req_id = f"inspect-{self._cell_counter}"
            self._send_rpc_message_locked({"jsonrpc": "2.0", "id": req_id, "method": "inspect_state", "params": {}})
            msg = self._read_rpc_message_locked(deadline=time.monotonic() + 2.0)
            if isinstance(msg, dict) and isinstance(msg.get("result"), dict):
                return dict(msg["result"].get("variables", {}))
            return {}

    def reset(self) -> None:
        """Restart the isolated worker cleanly with a fresh namespace."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot reset a closed PersistentCodeActKernel")
            self._restart_count += 1
            self._spawn_worker()

    def close(self) -> None:
        """Gracefully shut down and reap the child worker process (zero zombies)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    self._send_rpc_message_locked({"jsonrpc": "2.0", "id": "shutdown", "method": "shutdown", "params": {}})
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
            self._terminate_worker_locked()


# ---------------------------------------------------------------------------
# Pillar 2: INTELLECT-4 Autonomous Context Self-Compaction Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConversationTurn:
    """Single turn in an INTELLECT-4 long-horizon agent trajectory."""

    turn_id: int
    role: str
    content: str
    pinned: bool = False
    pinned_facts: tuple[str, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    open_goals: tuple[str, ...] = ()
    resolved_goals: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    token_estimate: int = 0

    def __post_init__(self) -> None:
        if self.token_estimate <= 0:
            total = estimate_tokens(self.content)
            for fact in self.pinned_facts:
                total += estimate_tokens(fact)
            for tc in self.tool_calls:
                total += estimate_tokens(json.dumps(_json_sanitize(tc), sort_keys=True))
            for goal in self.open_goals:
                total += estimate_tokens(goal)
            object.__setattr__(self, "token_estimate", max(1, total))

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "pinned": self.pinned,
            "pinned_facts": list(self.pinned_facts),
            "tool_calls": [_json_sanitize(tc) for tc in self.tool_calls],
            "open_goals": list(self.open_goals),
            "resolved_goals": list(self.resolved_goals),
            "metadata": _json_sanitize(self.metadata),
            "token_estimate": self.token_estimate,
        }


@dataclass(frozen=True)
class CompactionCheckpoint:
    """Structured deterministic summary replacing older non-pinned turns."""

    checkpoint_id: str
    compacted_turn_ids: tuple[int, ...]
    pinned_invariants: tuple[str, ...]
    file_paths: tuple[str, ...]
    sha256_proofs: tuple[str, ...]
    tool_outcomes: tuple[str, ...]
    active_open_goals: tuple[str, ...]
    parent_sha: str
    checkpoint_sha: str

    def render_compact_text(self) -> str:
        lines: list[str] = [f"[COMPACTION_CHECKPOINT id={self.checkpoint_id} turns={list(self.compacted_turn_ids)} parent={self.parent_sha[:12]}]"]
        if self.pinned_invariants:
            lines.append("INVARIANTS: " + " | ".join(self.pinned_invariants))
        if self.file_paths:
            lines.append("PATHS: " + " | ".join(self.file_paths))
        if self.sha256_proofs:
            lines.append("PROOFS: " + " | ".join(self.sha256_proofs))
        if self.tool_outcomes:
            lines.append("TOOLS: " + " | ".join(self.tool_outcomes))
        if self.active_open_goals:
            lines.append("OPEN_GOALS: " + " | ".join(self.active_open_goals))
        return "\n".join(lines)


@dataclass(frozen=True)
class CompactionEvent:
    """Tamper-evident SHA-256 lineage record for a single context compaction."""

    event_index: int
    checkpoint_id: str
    compacted_turn_ids: tuple[int, ...]
    parent_sha: str
    compacted_sha: str
    checkpoint_sha: str
    chain_sha: str
    tokens_before: int
    tokens_after: int
    reduction_ratio: float
    pinned_facts_total: int
    pinned_facts_preserved: int
    pinned_fact_recall: float


def extract_invariants_from_text(text: str) -> dict[str, tuple[str, ...]]:
    """Deterministically extract SHA-256 proofs, file paths, and constraint lines."""
    sha_proofs = tuple(dict.fromkeys(re.findall(_SHA256_PATTERN, text)))
    file_paths = tuple(dict.fromkeys(p.rstrip(".,;:)") for p in re.findall(_FILE_PATH_PATTERN, text)))
    constraints: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.search(_INVARIANT_LINE_PATTERN, line, re.IGNORECASE):
            compact_line = re.sub(r"\s+", " ", line)
            if len(compact_line) <= 220:
                constraints.append(compact_line)
            else:
                constraints.append(compact_line[:217] + "...")
    return {
        "sha256_proofs": sha_proofs,
        "file_paths": file_paths,
        "constraints": tuple(dict.fromkeys(constraints)),
    }


def _summarize_tool_call_record(tc: Mapping[str, Any]) -> str:
    name = str(tc.get("tool", tc.get("name", "unknown_tool")))
    ok = tc.get("ok", True)
    status = "OK" if ok else "ERR"
    outcome = tc.get("summary", tc.get("result", tc.get("output", "")))
    if isinstance(outcome, (dict, list)):
        outcome_str = json.dumps(_json_sanitize(outcome), sort_keys=True, separators=(",", ":"))
    else:
        outcome_str = str(outcome)
    outcome_str = re.sub(r"\s+", " ", outcome_str).strip()
    if len(outcome_str) > 96:
        outcome_str = outcome_str[:93] + "..."
    digest = tc.get("sha256", "")
    suffix = f" sha={str(digest)[:12]}" if digest else ""
    return f"{name}[{status}]:{outcome_str}{suffix}"


class ContextSelfCompactor:
    """INTELLECT-4 Autonomous Context Self-Compaction Engine.

    Monitors active conversation token estimate against `max_context_tokens *
    compaction_trigger_ratio` (default `0.75`). Compacts older non-pinned turns
    into a deterministic Compaction Checkpoint while preserving 100% of pinned
    turns, pinned invariants/constraints/file paths/SHA-256 proofs, structured
    tool-call summaries, active open goals, and the latest `keep_recent_turns`
    verbatim. Every compaction event is SHA-256 lineage-chained and reversible.
    """

    def __init__(
        self,
        *,
        max_context_tokens: int = 8192,
        compaction_trigger_ratio: float = DEFAULT_COMPACTION_TRIGGER_RATIO,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
        auto_compact: bool = True,
    ) -> None:
        if max_context_tokens < 64:
            raise ValueError("max_context_tokens must be >= 64")
        if not (0.1 <= compaction_trigger_ratio <= 1.0):
            raise ValueError("compaction_trigger_ratio must lie in [0.1, 1.0]")
        if keep_recent_turns < 1:
            raise ValueError("keep_recent_turns must be >= 1")

        self.max_context_tokens = int(max_context_tokens)
        self.compaction_trigger_ratio = float(compaction_trigger_ratio)
        self.keep_recent_turns = int(keep_recent_turns)
        self.auto_compact = bool(auto_compact)

        self._turns: list[ConversationTurn] = []
        self._next_turn_id = 1
        self._lineage: list[CompactionEvent] = []
        self._checkpoints: list[CompactionCheckpoint] = []
        self._snapshots: dict[str, tuple[ConversationTurn, ...]] = {}
        self._all_registered_pinned_facts: list[str] = []

    @property
    def turns(self) -> tuple[ConversationTurn, ...]:
        return tuple(self._turns)

    @property
    def lineage_chain(self) -> tuple[CompactionEvent, ...]:
        return tuple(self._lineage)

    @property
    def checkpoints(self) -> tuple[CompactionCheckpoint, ...]:
        return tuple(self._checkpoints)

    @property
    def total_tokens(self) -> int:
        return sum(t.token_estimate for t in self._turns)

    @property
    def trigger_token_threshold(self) -> int:
        return int(math.floor(self.max_context_tokens * self.compaction_trigger_ratio))

    @property
    def utilization_ratio(self) -> float:
        return self.total_tokens / float(self.max_context_tokens)

    def current_state_sha256(self) -> str:
        return sha256_canonical([t.to_dict() for t in self._turns])

    def should_compact(self) -> bool:
        if self.total_tokens < self.trigger_token_threshold:
            return False
        return len(self._select_compactable_indices()) > 0

    def _select_compactable_indices(self) -> list[int]:
        n = len(self._turns)
        if n <= self.keep_recent_turns:
            return []
        cutoff = n - self.keep_recent_turns
        return [i for i in range(cutoff) if not self._turns[i].pinned]

    def append_turn(
        self,
        role: str,
        content: str,
        *,
        pinned: bool = False,
        pinned_facts: Sequence[str] = (),
        tool_calls: Sequence[Mapping[str, Any]] = (),
        open_goals: Sequence[str] = (),
        resolved_goals: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> CompactionEvent | None:
        turn = ConversationTurn(
            turn_id=self._next_turn_id,
            role=str(role),
            content=str(content),
            pinned=bool(pinned),
            pinned_facts=tuple(str(x) for x in pinned_facts),
            tool_calls=tuple(dict(tc) for tc in tool_calls),
            open_goals=tuple(str(g) for g in open_goals),
            resolved_goals=tuple(str(g) for g in resolved_goals),
            metadata=dict(metadata or {}),
        )
        self._next_turn_id += 1
        self._turns.append(turn)

        for fact in turn.pinned_facts:
            if fact and fact not in self._all_registered_pinned_facts:
                self._all_registered_pinned_facts.append(fact)

        if self.auto_compact and self.should_compact():
            return self.compact(force=False)
        return None

    def _collect_active_text_corpus(self) -> str:
        parts: list[str] = []
        for t in self._turns:
            parts.append(t.content)
            parts.extend(t.pinned_facts)
            parts.extend(t.open_goals)
        return "\n".join(parts)

    def compact(self, *, force: bool = False) -> CompactionEvent | None:
        """Compact older non-pinned turns into a structured SHA-256 lineage-sealed checkpoint."""
        if not force and not self.should_compact():
            return None

        compactable_indices = self._select_compactable_indices()
        if not compactable_indices:
            return None

        compactable_set = set(compactable_indices)
        tokens_before = self.total_tokens
        parent_sha = self.current_state_sha256()
        self._snapshots[parent_sha] = tuple(self._turns)

        older_non_pinned = [self._turns[i] for i in compactable_indices]
        cutoff = len(self._turns) - self.keep_recent_turns
        pinned_older = [self._turns[i] for i in range(cutoff) if self._turns[i].pinned]
        recent_verbatim = list(self._turns[cutoff:])

        # Aggregate invariants, file paths, SHA-256 proofs, tool outcomes, and open goals.
        pinned_invariants: list[str] = []
        file_paths: list[str] = []
        sha_proofs: list[str] = []
        tool_outcomes: list[str] = []
        goal_order: list[str] = []
        resolved_set: set[str] = set()

        for turn in self._turns:
            for g in turn.resolved_goals:
                resolved_set.add(g)

        for turn in older_non_pinned:
            if turn.role == "compaction_checkpoint" and isinstance(turn.metadata.get("checkpoint"), dict):
                prev_cp = turn.metadata["checkpoint"]
                pinned_invariants.extend(prev_cp.get("pinned_invariants", ()))
                file_paths.extend(prev_cp.get("file_paths", ()))
                sha_proofs.extend(prev_cp.get("sha256_proofs", ()))
                tool_outcomes.extend(prev_cp.get("tool_outcomes", ()))
                for g in prev_cp.get("active_open_goals", ()):
                    if g not in resolved_set:
                        goal_order.append(g)
                continue

            pinned_invariants.extend(turn.pinned_facts)
            extracted = extract_invariants_from_text(turn.content)
            sha_proofs.extend(extracted["sha256_proofs"])
            file_paths.extend(extracted["file_paths"])
            pinned_invariants.extend(extracted["constraints"])

            for tc in turn.tool_calls:
                tool_outcomes.append(_summarize_tool_call_record(tc))
                tc_text = json.dumps(_json_sanitize(tc), sort_keys=True)
                tc_ext = extract_invariants_from_text(tc_text)
                sha_proofs.extend(tc_ext["sha256_proofs"])
                file_paths.extend(tc_ext["file_paths"])

            for g in turn.open_goals:
                if g not in resolved_set:
                    goal_order.append(g)

        # Also track open goals from recent turns to keep checkpoint goals accurate without duplicating resolved ones.
        dedup_invariants = tuple(dict.fromkeys(x for x in pinned_invariants if x))
        dedup_paths = tuple(dict.fromkeys(x for x in file_paths if x))
        dedup_proofs = tuple(dict.fromkeys(x for x in sha_proofs if x))
        dedup_tools = tuple(dict.fromkeys(x for x in tool_outcomes if x))
        dedup_goals = tuple(dict.fromkeys(x for x in goal_order if x and x not in resolved_set))

        compacted_ids = tuple(t.turn_id for t in older_non_pinned)
        event_idx = len(self._lineage) + 1
        cp_id = f"cp-{event_idx:04d}"
        cp_payload = {
            "checkpoint_id": cp_id,
            "compacted_turn_ids": list(compacted_ids),
            "pinned_invariants": list(dedup_invariants),
            "file_paths": list(dedup_paths),
            "sha256_proofs": list(dedup_proofs),
            "tool_outcomes": list(dedup_tools),
            "active_open_goals": list(dedup_goals),
            "parent_sha": parent_sha,
        }
        checkpoint_sha = sha256_canonical(cp_payload)
        checkpoint = CompactionCheckpoint(
            checkpoint_id=cp_id,
            compacted_turn_ids=compacted_ids,
            pinned_invariants=dedup_invariants,
            file_paths=dedup_paths,
            sha256_proofs=dedup_proofs,
            tool_outcomes=dedup_tools,
            active_open_goals=dedup_goals,
            parent_sha=parent_sha,
            checkpoint_sha=checkpoint_sha,
        )
        self._checkpoints.append(checkpoint)

        checkpoint_turn = ConversationTurn(
            turn_id=self._next_turn_id,
            role="compaction_checkpoint",
            content=checkpoint.render_compact_text(),
            pinned=False,
            pinned_facts=(),
            open_goals=(),
            metadata={"checkpoint": cp_payload, "checkpoint_sha": checkpoint_sha},
        )
        self._next_turn_id += 1

        # Reconstruct active turn window: pinned older turns + single checkpoint + recent verbatim turns.
        new_turns: list[ConversationTurn] = []
        new_turns.extend(pinned_older)
        new_turns.append(checkpoint_turn)
        new_turns.extend(recent_verbatim)
        self._turns = new_turns

        compacted_sha = self.current_state_sha256()
        self._snapshots[compacted_sha] = tuple(self._turns)

        prev_chain_sha = self._lineage[-1].chain_sha if self._lineage else ("0" * 64)
        chain_sha = sha256_canonical(
            {
                "event_index": event_idx,
                "prev_chain_sha": prev_chain_sha,
                "parent_sha": parent_sha,
                "compacted_sha": compacted_sha,
                "checkpoint_sha": checkpoint_sha,
            }
        )

        tokens_after = self.total_tokens
        reduction_ratio = (tokens_before - tokens_after) / float(tokens_before) if tokens_before > 0 else 0.0

        recall_report = self.verify_pinned_fact_recall(self._all_registered_pinned_facts)
        event = CompactionEvent(
            event_index=event_idx,
            checkpoint_id=cp_id,
            compacted_turn_ids=compacted_ids,
            parent_sha=parent_sha,
            compacted_sha=compacted_sha,
            checkpoint_sha=checkpoint_sha,
            chain_sha=chain_sha,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            reduction_ratio=round(reduction_ratio, 6),
            pinned_facts_total=recall_report["total_facts"],
            pinned_facts_preserved=recall_report["preserved_facts"],
            pinned_fact_recall=recall_report["recall"],
        )
        self._lineage.append(event)
        return event

    def restore(self, target_sha: str) -> bool:
        """Reversibly restore conversation history to a sealed lineage snapshot SHA-256."""
        snap = self._snapshots.get(target_sha)
        if snap is None:
            return False
        recomputed = sha256_canonical([t.to_dict() for t in snap])
        if not hmac.compare_digest(recomputed, target_sha):
            return False
        self._turns = list(snap)
        return True

    def verify_pinned_fact_recall(self, expected_facts: Sequence[str]) -> dict[str, Any]:
        """Verify exact substring recall of every expected pinned fact/hash/path/constraint."""
        corpus = self._collect_active_text_corpus()
        unique_facts = list(dict.fromkeys(f for f in expected_facts if f))
        missing = [f for f in unique_facts if f not in corpus]
        total = len(unique_facts)
        preserved = total - len(missing)
        recall = 1.0 if total == 0 else preserved / float(total)
        return {
            "total_facts": total,
            "preserved_facts": preserved,
            "missing_facts": missing,
            "recall": round(recall, 6),
            "perfect_recall": len(missing) == 0,
        }

    def verify_lineage(self) -> dict[str, Any]:
        """Verify cryptographic continuity and snapshot reversibility across every compaction event."""
        errors: list[str] = []
        prev_chain_sha = "0" * 64
        for idx, ev in enumerate(self._lineage, start=1):
            if ev.event_index != idx:
                errors.append(f"Event index mismatch at {idx}: got {ev.event_index}")
            expected_chain = sha256_canonical(
                {
                    "event_index": ev.event_index,
                    "prev_chain_sha": prev_chain_sha,
                    "parent_sha": ev.parent_sha,
                    "compacted_sha": ev.compacted_sha,
                    "checkpoint_sha": ev.checkpoint_sha,
                }
            )
            if not hmac.compare_digest(expected_chain, ev.chain_sha):
                errors.append(f"Chain SHA mismatch at event {ev.event_index}")
            if ev.parent_sha not in self._snapshots:
                errors.append(f"Missing parent snapshot for event {ev.event_index}")
            else:
                snap_sha = sha256_canonical([t.to_dict() for t in self._snapshots[ev.parent_sha]])
                if not hmac.compare_digest(snap_sha, ev.parent_sha):
                    errors.append(f"Corrupted parent snapshot at event {ev.event_index}")
            if ev.compacted_sha not in self._snapshots:
                errors.append(f"Missing compacted snapshot for event {ev.event_index}")
            else:
                comp_sha = sha256_canonical([t.to_dict() for t in self._snapshots[ev.compacted_sha]])
                if not hmac.compare_digest(comp_sha, ev.compacted_sha):
                    errors.append(f"Corrupted compacted snapshot at event {ev.event_index}")
            prev_chain_sha = ev.chain_sha

        return {
            "valid": len(errors) == 0,
            "event_count": len(self._lineage),
            "head_sha": self.current_state_sha256(),
            "tail_chain_sha": prev_chain_sha,
            "errors": errors,
        }


# ---------------------------------------------------------------------------
# Pillar 3: `verifiers` + `prime-rl` Async Off-Policy CISPO / GRPO / DPO / LoRA
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RubricCriterion:
    """Single weighted deterministic verification criterion inside a `VerifiersEnvironment`."""

    name: str
    weight: float
    evaluator: Callable[[Mapping[str, Any], Any], float | bool]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RubricCriterion.name must be non-empty")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError(f"RubricCriterion.weight must be positive finite, got {self.weight!r}")


@dataclass(frozen=True)
class VerificationScore:
    """Per-rollout verification outcome with exact criterion breakdown and SHA-256 digest."""

    environment_name: str
    reward: float
    per_criterion: dict[str, dict[str, float]]
    digest_sha256: str


@dataclass(frozen=True)
class GroupRolloutScores:
    """Scored GRPO rollout group combining `VerifiersEnvironment` rewards and advantages."""

    environment_name: str
    scores: tuple[VerificationScore, ...]
    rewards: np.ndarray
    advantages: np.ndarray
    group_digest_sha256: str


@dataclass(frozen=True)
class PreferencePairResult:
    """Pairwise RLHF / DPO preference rubric comparison between two completions."""

    environment_name: str
    preferred: str  # "a", "b", or "tie"
    score_a: float
    score_b: float
    margin: float
    chosen: Any
    rejected: Any
    digest_sha256: str


def compute_grpo_advantages(rewards: Sequence[float] | np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Compute exact zero-mean / unit-std GRPO group-relative advantages.

    Handles degenerate all-equal / zero-variance groups by returning exact `0.0`
    advantages with zero `NaN` or `Inf`.
    """
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"rewards must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("rewards must contain only finite numbers")
    if arr.size == 1:
        return np.zeros(1, dtype=np.float64)

    mean_val = float(np.mean(arr))
    centered = arr - mean_val
    std_val = float(np.sqrt(np.mean(centered * centered)))
    if std_val <= eps or np.allclose(arr, mean_val, rtol=0.0, atol=eps):
        return np.zeros_like(arr, dtype=np.float64)
    return centered / std_val


class VerifiersEnvironment:
    """Modular Prime Intellect `verifiers`-style multi-rubric + preference environment."""

    def __init__(
        self,
        name: str,
        rubrics: Sequence[RubricCriterion],
        *,
        pair_judge: Callable[[Mapping[str, Any], Any, Any], float] | None = None,
        parser: Callable[[Any], Any] | None = None,
    ) -> None:
        if not name:
            raise ValueError("VerifiersEnvironment.name must be non-empty")
        if not rubrics:
            raise ValueError("VerifiersEnvironment requires at least one RubricCriterion")
        names = [r.name for r in rubrics]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate RubricCriterion names: {names}")

        self.name = str(name)
        self.rubrics = tuple(rubrics)
        self._total_weight = float(sum(r.weight for r in self.rubrics))
        self._pair_judge = pair_judge
        self._parser = parser

    def score_rollout(self, prompt_spec: Mapping[str, Any], completion: Any) -> VerificationScore:
        """Score a single rollout deterministically in `[0.0, 1.0]` with SHA-256 digest."""
        parsed = self._parser(completion) if self._parser is not None else completion
        breakdown: dict[str, dict[str, float]] = {}
        weighted_sum = 0.0

        for criterion in self.rubrics:
            raw = criterion.evaluator(prompt_spec, parsed)
            score = 1.0 if raw is True else (0.0 if raw is False else float(raw))
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score {score!r} from rubric {criterion.name!r}")
            clamped = min(1.0, max(0.0, score))
            norm_weight = criterion.weight / self._total_weight
            contrib = norm_weight * clamped
            weighted_sum += contrib
            breakdown[criterion.name] = {
                "score": round(clamped, 8),
                "weight": round(criterion.weight, 8),
                "normalized_weight": round(norm_weight, 8),
                "weighted_contribution": round(contrib, 8),
            }

        reward = min(1.0, max(0.0, float(weighted_sum)))
        digest = sha256_canonical(
            {
                "environment": self.name,
                "prompt_spec": _json_sanitize(prompt_spec),
                "completion": _json_sanitize(completion),
                "reward": round(reward, 10),
                "per_criterion": breakdown,
            }
        )
        return VerificationScore(
            environment_name=self.name,
            reward=reward,
            per_criterion=breakdown,
            digest_sha256=digest,
        )

    def score_group(self, prompt_spec: Mapping[str, Any], completions: Sequence[Any]) -> GroupRolloutScores:
        """Score a group of rollouts and compute exact GRPO group-relative advantages."""
        scores = tuple(self.score_rollout(prompt_spec, c) for c in completions)
        rewards = np.asarray([s.reward for s in scores], dtype=np.float64)
        advantages = compute_grpo_advantages(rewards)
        group_digest = sha256_canonical(
            {
                "environment": self.name,
                "digests": [s.digest_sha256 for s in scores],
                "rewards": [round(float(x), 10) for x in rewards],
                "advantages": [round(float(x), 10) for x in advantages],
            }
        )
        return GroupRolloutScores(
            environment_name=self.name,
            scores=scores,
            rewards=rewards,
            advantages=advantages,
            group_digest_sha256=group_digest,
        )

    def score_preference_pair(
        self,
        prompt_spec: Mapping[str, Any],
        response_a: Any,
        response_b: Any,
        *,
        tie_tol: float = 1e-9,
    ) -> PreferencePairResult:
        """Score a pairwise RLHF / DPO preference comparison using rubrics + optional pair judge."""
        sa = self.score_rollout(prompt_spec, response_a).reward
        sb = self.score_rollout(prompt_spec, response_b).reward
        if self._pair_judge is not None:
            judge_margin = float(self._pair_judge(prompt_spec, response_a, response_b))
            if not math.isfinite(judge_margin):
                raise ValueError(f"Non-finite pair_judge margin: {judge_margin!r}")
            margin = 0.5 * (sa - sb) + 0.5 * min(1.0, max(-1.0, judge_margin))
        else:
            margin = sa - sb

        if margin > tie_tol:
            preferred = "a"
            chosen, rejected = response_a, response_b
        elif margin < -tie_tol:
            preferred = "b"
            chosen, rejected = response_b, response_a
        else:
            preferred = "tie"
            chosen, rejected = response_a, response_b

        digest = sha256_canonical(
            {
                "environment": self.name,
                "prompt_spec": _json_sanitize(prompt_spec),
                "response_a": _json_sanitize(response_a),
                "response_b": _json_sanitize(response_b),
                "score_a": round(sa, 10),
                "score_b": round(sb, 10),
                "margin": round(margin, 10),
                "preferred": preferred,
            }
        )
        return PreferencePairResult(
            environment_name=self.name,
            preferred=preferred,
            score_a=sa,
            score_b=sb,
            margin=margin,
            chosen=chosen,
            rejected=rejected,
            digest_sha256=digest,
        )


@dataclass(frozen=True)
class CISPOObjectiveResult:
    """Exact CISPO (Clipped Importance Sampling Policy Optimization) loss & gradients."""

    loss: float
    grad_logp_cur: np.ndarray
    ratios: np.ndarray
    clipped_weights: np.ndarray
    clipped_high_mask: np.ndarray
    clipped_low_mask: np.ndarray
    clipped_fraction: float
    nonzero_grad_under_clip_count: int
    approx_kl: float


@dataclass(frozen=True)
class PPOObjectiveResult:
    """Standard PPO-Clip objective & analytical gradient for direct comparison with CISPO."""

    loss: float
    grad_logp_cur: np.ndarray
    ratios: np.ndarray
    zeroed_grad_mask: np.ndarray
    zeroed_grad_count: int


def _validate_policy_vectors(
    logp_cur: Sequence[float] | np.ndarray,
    logp_old: Sequence[float] | np.ndarray,
    advantages: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lc = np.asarray(logp_cur, dtype=np.float64)
    lo = np.asarray(logp_old, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    if lc.ndim != 1 or lo.ndim != 1 or adv.ndim != 1:
        raise ValueError("logp_cur, logp_old, and advantages must be 1-D arrays")
    if not (lc.shape == lo.shape == adv.shape):
        raise ValueError(f"Shape mismatch: {lc.shape}, {lo.shape}, {adv.shape}")
    if lc.size == 0:
        raise ValueError("Policy objective vectors must be non-empty")
    if not (np.all(np.isfinite(lc)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(adv))):
        raise ValueError("Policy objective inputs must contain only finite values")
    return lc, lo, adv


def compute_cispo_objective(
    logp_cur: Sequence[float] | np.ndarray,
    logp_old: Sequence[float] | np.ndarray,
    advantages: Sequence[float] | np.ndarray,
    *,
    eps_low: float = DEFAULT_CISPO_EPS_LOW,
    eps_high: float = DEFAULT_CISPO_EPS_HIGH,
) -> CISPOObjectiveResult:
    """Compute exact CISPO objective and stop-gradient importance-sampled gradient.

    CISPO (Prime Intellect `prime-rl` / INTELLECT-4):
        r = exp(logp_cur - logp_old)
        w = sg(clip(r, 1 - eps_low, 1 + eps_high))
        loss = -mean(w * A * logp_cur)
        d(loss)/d(logp_cur) = -w * A / N

    Crucially, because clipping is applied to the detached importance weight `w`
    rather than zeroing the surrogate gradient (as in PPO-Clip), tokens with
    `r > 1 + eps_high` and `A > 0` (or `r < 1 - eps_low` and `A < 0`) retain
    exact bounded nonzero gradients `-w * A / N`.
    """
    if eps_low < 0.0 or eps_low >= 1.0 or eps_high < 0.0:
        raise ValueError(f"Invalid CISPO clip bounds: eps_low={eps_low}, eps_high={eps_high}")

    lc, lo, adv = _validate_policy_vectors(logp_cur, logp_old, advantages)
    log_ratio = np.clip(lc - lo, -40.0, 40.0)
    ratios = np.exp(log_ratio)
    low_bound = 1.0 - float(eps_low)
    high_bound = 1.0 + float(eps_high)

    # Stop-gradient clipped importance weights: treated as constants in differentiation.
    clipped_weights = np.clip(ratios, low_bound, high_bound)
    n = float(lc.size)

    loss = float(-np.mean(clipped_weights * adv * lc))
    grad_logp_cur = -(clipped_weights * adv) / n

    clipped_high_mask = ratios > high_bound
    clipped_low_mask = ratios < low_bound
    clipped_any = clipped_high_mask | clipped_low_mask
    clipped_fraction = float(np.mean(clipped_any))
    nonzero_grad_under_clip = int(np.sum(clipped_any & (np.abs(grad_logp_cur) > 0.0)))
    # Schulman k3 KL approximation: E[r - 1 - log(r)] >= 0
    approx_kl = float(np.mean(ratios - 1.0 - log_ratio))

    return CISPOObjectiveResult(
        loss=loss,
        grad_logp_cur=grad_logp_cur,
        ratios=ratios,
        clipped_weights=clipped_weights,
        clipped_high_mask=clipped_high_mask,
        clipped_low_mask=clipped_low_mask,
        clipped_fraction=clipped_fraction,
        nonzero_grad_under_clip_count=nonzero_grad_under_clip,
        approx_kl=approx_kl,
    )


def compute_ppo_clip_objective(
    logp_cur: Sequence[float] | np.ndarray,
    logp_old: Sequence[float] | np.ndarray,
    advantages: Sequence[float] | np.ndarray,
    *,
    eps_low: float = DEFAULT_CISPO_EPS_LOW,
    eps_high: float = DEFAULT_CISPO_EPS_HIGH,
) -> PPOObjectiveResult:
    """Compute standard PPO-Clip surrogate loss and gradient for contrast against CISPO."""
    lc, lo, adv = _validate_policy_vectors(logp_cur, logp_old, advantages)
    log_ratio = np.clip(lc - lo, -40.0, 40.0)
    ratios = np.exp(log_ratio)
    low_bound = 1.0 - float(eps_low)
    high_bound = 1.0 + float(eps_high)
    clipped_ratios = np.clip(ratios, low_bound, high_bound)

    surr1 = ratios * adv
    surr2 = clipped_ratios * adv
    use_clipped = surr2 < surr1
    loss = float(-np.mean(np.minimum(surr1, surr2)))

    # Derivative of -r * A / N wrt logp_cur is -r * A / N when unclipped, and 0 when clipped.
    n = float(lc.size)
    grad_logp_cur = np.where(use_clipped, 0.0, -(ratios * adv) / n)
    zeroed_mask = use_clipped & (np.abs(adv) > 0.0)
    return PPOObjectiveResult(
        loss=loss,
        grad_logp_cur=grad_logp_cur,
        ratios=ratios,
        zeroed_grad_mask=zeroed_mask,
        zeroed_grad_count=int(np.sum(zeroed_mask)),
    )


@dataclass(frozen=True)
class DPOObjectiveResult:
    """Direct Preference Optimization (RLHF pairwise preference) loss and exact gradients."""

    loss: float
    grad_logp_chosen: np.ndarray
    grad_logp_rejected: np.ndarray
    chosen_rewards: np.ndarray
    rejected_rewards: np.ndarray
    reward_margins: np.ndarray
    preference_accuracy: float


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def compute_dpo_preference_loss(
    logp_chosen: Sequence[float] | np.ndarray,
    logp_rejected: Sequence[float] | np.ndarray,
    ref_logp_chosen: Sequence[float] | np.ndarray,
    ref_logp_rejected: Sequence[float] | np.ndarray,
    *,
    beta: float = DEFAULT_DPO_BETA,
) -> DPOObjectiveResult:
    """Compute numerically stable DPO / RLHF pairwise preference loss and exact gradients.

    Formula:
        h = beta * ((logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected))
        loss = mean(log(1 + exp(-h)))
        d(loss)/d(logp_chosen)   = -(beta / N) * sigmoid(-h)
        d(loss)/d(logp_rejected) = +(beta / N) * sigmoid(-h)
    """
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be positive finite, got {beta!r}")
    lc = np.asarray(logp_chosen, dtype=np.float64)
    lr = np.asarray(logp_rejected, dtype=np.float64)
    rc = np.asarray(ref_logp_chosen, dtype=np.float64)
    rr = np.asarray(ref_logp_rejected, dtype=np.float64)
    if not (lc.ndim == lr.ndim == rc.ndim == rr.ndim == 1):
        raise ValueError("All DPO log-prob inputs must be 1-D arrays")
    if not (lc.shape == lr.shape == rc.shape == rr.shape):
        raise ValueError(f"DPO shape mismatch: {lc.shape}, {lr.shape}, {rc.shape}, {rr.shape}")
    if lc.size == 0:
        raise ValueError("DPO inputs must be non-empty")
    if not (np.all(np.isfinite(lc)) and np.all(np.isfinite(lr)) and np.all(np.isfinite(rc)) and np.all(np.isfinite(rr))):
        raise ValueError("DPO inputs must contain only finite values")

    chosen_rewards = float(beta) * (lc - rc)
    rejected_rewards = float(beta) * (lr - rr)
    margins = chosen_rewards - rejected_rewards

    # log(1 + exp(-h)) = logaddexp(0, -h)
    per_pair_loss = np.logaddexp(0.0, -margins)
    loss = float(np.mean(per_pair_loss))

    sig_neg = _stable_sigmoid(-margins)
    scale = float(beta) / float(lc.size)
    grad_chosen = -scale * sig_neg
    grad_rejected = +scale * sig_neg
    accuracy = float(np.mean(margins > 0.0))

    return DPOObjectiveResult(
        loss=loss,
        grad_logp_chosen=grad_chosen,
        grad_logp_rejected=grad_rejected,
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        reward_margins=margins,
        preference_accuracy=accuracy,
    )


@dataclass(frozen=True)
class RolloutRecord:
    """Single off-policy rollout record compatible with `prime-rl` async training."""

    rollout_id: str
    group_id: str
    prompt_id: str
    prompt: str
    completion: str
    action_id: int
    feature_vec: tuple[float, ...]
    logp_old: float
    reward: float
    advantage: float
    policy_version: int
    verification_digest: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_prime_rl_dict(self, current_policy_version: int) -> dict[str, Any]:
        lag = max(0, int(current_policy_version) - int(self.policy_version))
        return {
            "schema": PRIME_RL_SHARD_SCHEMA,
            "rollout_id": self.rollout_id,
            "group_id": self.group_id,
            "prompt_id": self.prompt_id,
            "prompt": self.prompt,
            "completion": self.completion,
            "action_id": int(self.action_id),
            "feature_vec": [float(x) for x in self.feature_vec],
            "logp_old": float(self.logp_old),
            "reward": float(self.reward),
            "advantage": float(self.advantage),
            "policy_version": int(self.policy_version),
            "policy_lag": lag,
            "verification_digest": self.verification_digest,
            "metadata": _json_sanitize(self.metadata),
        }


class AsyncOffPolicyRolloutBuffer:
    """`prime-rl`-compatible async off-policy rollout buffer with staleness control.

    Tracks policy version lag (`current_policy_version - rollout.policy_version`),
    drops overly stale off-policy rollouts exceeding `max_staleness_steps`, and
    exports canonical `prime-rl`-compatible JSONL training shards.
    """

    def __init__(
        self,
        *,
        max_staleness_steps: int = 4,
        max_capacity: int = 4096,
        initial_policy_version: int = 0,
    ) -> None:
        if max_staleness_steps < 0:
            raise ValueError("max_staleness_steps must be >= 0")
        if max_capacity < 1:
            raise ValueError("max_capacity must be >= 1")
        self.max_staleness_steps = int(max_staleness_steps)
        self.max_capacity = int(max_capacity)
        self.current_policy_version = int(initial_policy_version)

        self._buffer: deque[RolloutRecord] = deque()
        self.admitted_count = 0
        self.dropped_stale_count = 0
        self.evicted_capacity_count = 0

    def __len__(self) -> int:
        return len(self._buffer)

    def advance_policy_version(self, new_version: int) -> int:
        """Advance current trainer policy version and evict newly stale rollouts."""
        if int(new_version) < self.current_policy_version:
            raise ValueError(
                f"Policy version cannot move backward ({new_version} < {self.current_policy_version})"
            )
        self.current_policy_version = int(new_version)
        return self.evict_stale(self.current_policy_version)

    def add_rollout(self, record: RolloutRecord) -> bool:
        """Admit a rollout if its version lag is within `max_staleness_steps`, else drop it."""
        lag = self.current_policy_version - record.policy_version
        if lag > self.max_staleness_steps:
            self.dropped_stale_count += 1
            return False
        if len(self._buffer) >= self.max_capacity:
            self._buffer.popleft()
            self.evicted_capacity_count += 1
        self._buffer.append(record)
        self.admitted_count += 1
        return True

    def add_group(self, records: Sequence[RolloutRecord]) -> int:
        """Add a rollout group and return count of admitted non-stale records."""
        admitted = 0
        for rec in records:
            if self.add_rollout(rec):
                admitted += 1
        return admitted

    def evict_stale(self, current_policy_version: int | None = None) -> int:
        """Evict all buffered rollouts whose lag exceeds `max_staleness_steps`."""
        if current_policy_version is not None:
            self.current_policy_version = max(self.current_policy_version, int(current_policy_version))
        kept: deque[RolloutRecord] = deque()
        dropped = 0
        for rec in self._buffer:
            lag = self.current_policy_version - rec.policy_version
            if lag > self.max_staleness_steps:
                dropped += 1
            else:
                kept.append(rec)
        self._buffer = kept
        self.dropped_stale_count += dropped
        return dropped

    def sample_batch(
        self,
        batch_size: int | None = None,
        *,
        current_policy_version: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[RolloutRecord]:
        """Evict stale rollouts and return a fresh batch guaranteed within staleness bounds."""
        self.evict_stale(current_policy_version)
        items = list(self._buffer)
        if not items:
            return []
        if batch_size is None or batch_size >= len(items):
            return items
        generator = rng if rng is not None else np.random.default_rng(DEFAULT_SEED)
        indices = generator.choice(len(items), size=int(batch_size), replace=False)
        return [items[int(i)] for i in indices]

    def export_prime_rl_jsonl(
        self,
        output_path: str | Path,
        *,
        current_policy_version: int | None = None,
    ) -> dict[str, Any]:
        """Evict stale rollouts and write a canonical `prime-rl`-compatible JSONL training shard."""
        self.evict_stale(current_policy_version)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        max_lag = 0
        for rec in self._buffer:
            row = rec.to_prime_rl_dict(self.current_policy_version)
            max_lag = max(max_lag, int(row["policy_lag"]))
            lines.append(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False))

        body = ("\n".join(lines) + "\n") if lines else ""
        path.write_text(body, encoding="utf-8")
        shard_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        return {
            "schema": PRIME_RL_SHARD_SCHEMA,
            "path": str(path),
            "record_count": len(lines),
            "dropped_stale_count": self.dropped_stale_count,
            "current_policy_version": self.current_policy_version,
            "max_staleness_steps": self.max_staleness_steps,
            "max_lag_exported": max_lag,
            "shard_sha256": shard_sha,
        }

    def stats(self) -> dict[str, Any]:
        lag_hist: dict[int, int] = {}
        for rec in self._buffer:
            lag = max(0, self.current_policy_version - rec.policy_version)
            lag_hist[lag] = lag_hist.get(lag, 0) + 1
        return {
            "buffered_count": len(self._buffer),
            "admitted_count": self.admitted_count,
            "dropped_stale_count": self.dropped_stale_count,
            "evicted_capacity_count": self.evicted_capacity_count,
            "current_policy_version": self.current_policy_version,
            "max_staleness_steps": self.max_staleness_steps,
            "lag_histogram": {str(k): v for k, v in sorted(lag_hist.items())},
        }


@dataclass(frozen=True)
class VerifiableTaskSpec:
    """Single task in a verifiable contextual action-routing benchmark."""

    task_id: str
    domain: str
    prompt: str
    feature_vec: tuple[float, ...]
    target_action_id: int
    action_templates: tuple[dict[str, Any], ...]
    required_format: str
    max_budget_ms: int


@dataclass(frozen=True)
class LoRACispoStepMetrics:
    """Telemetry for a single CISPO + GRPO (+ DPO) LoRA optimization step."""

    step: int
    policy_version: int
    cispo_loss: float
    dpo_loss: float
    total_loss: float
    batch_mean_reward: float
    clipped_fraction: float
    nonzero_grad_under_clip_count: int
    lora_grad_norm: float
    base_weight_delta: float


@dataclass(frozen=True)
class LoRACispoTrainingReport:
    """End-to-end verifiable training proof for `LoRACispoPolicyUpdater`."""

    steps_completed: int
    initial_mean_reward: float
    final_mean_reward: float
    reward_lift: float
    reward_lift_pp: float
    initial_greedy_accuracy: float
    final_greedy_accuracy: float
    base_weight_delta: float
    base_sha256_before: str
    base_sha256_after: str
    base_weights_bit_identical: bool
    lora_frobenius_norm: float
    total_rollouts_scored: int
    stale_rollouts_dropped: int
    step_history: tuple[LoRACispoStepMetrics, ...]


class LoRACispoPolicyUpdater:
    """Pure-NumPy Frozen-Base + Low-Rank LoRA Policy trained via CISPO + GRPO + DPO.

    Effective policy weights:
        W_eff = W_base + alpha * (B @ A)

    Guarantees:
      - `W_base` is set read-only (`W_base.flags.writeable = False`) and verified
        bit-identical (`base_weight_delta == 0.0`, identical SHA-256) before and
        after every optimization step.
      - Gradients flow analytically into `(A, B)` ONLY using exact CISPO
        stop-gradient importance weights + GRPO advantages + optional DPO/RLHF
        pairwise preference loss.
    """

    def __init__(
        self,
        W_base: np.ndarray,
        *,
        rank: int = 4,
        alpha: float = 1.0,
        lr: float = 0.08,
        eps_low: float = DEFAULT_CISPO_EPS_LOW,
        eps_high: float = DEFAULT_CISPO_EPS_HIGH,
        dpo_beta: float = DEFAULT_DPO_BETA,
        dpo_weight: float = 0.35,
        weight_decay: float = 1e-4,
        grad_clip_norm: float = 5.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        base_copy = np.array(W_base, dtype=np.float64, copy=True)
        if base_copy.ndim != 2:
            raise ValueError(f"W_base must be 2-D (n_actions, d_features), got shape {base_copy.shape}")
        if not np.all(np.isfinite(base_copy)):
            raise ValueError("W_base must contain only finite floats")

        self.n_actions, self.d_features = base_copy.shape
        if rank < 1 or rank > min(self.n_actions, self.d_features):
            raise ValueError(f"rank must be in [1, {min(self.n_actions, self.d_features)}], got {rank}")

        # Freeze base weights strictly at the NumPy buffer level.
        base_copy.flags.writeable = False
        self.W_base: np.ndarray = base_copy
        self._W_base_snapshot: np.ndarray = np.array(base_copy, dtype=np.float64, copy=True)
        self._W_base_snapshot.flags.writeable = False
        self._base_sha256_init: str = sha256_array(self.W_base)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.eps_low = float(eps_low)
        self.eps_high = float(eps_high)
        self.dpo_beta = float(dpo_beta)
        self.dpo_weight = float(dpo_weight)
        self.weight_decay = float(weight_decay)
        self.grad_clip_norm = float(grad_clip_norm)

        rng = np.random.default_rng(seed)
        # Hu et al. LoRA init: A ~ N(0, 0.08), B = 0 => W_eff == W_base at step 0.
        self.A: np.ndarray = rng.normal(0.0, 0.08, size=(self.rank, self.d_features)).astype(np.float64)
        self.B: np.ndarray = np.zeros((self.n_actions, self.rank), dtype=np.float64)

        # Pure-NumPy Adam state for (A, B) ONLY.
        self._mA = np.zeros_like(self.A)
        self._vA = np.zeros_like(self.A)
        self._mB = np.zeros_like(self.B)
        self._vB = np.zeros_like(self.B)
        self._adam_t = 0
        self.policy_version = 0

    @property
    def base_sha256_init(self) -> str:
        return self._base_sha256_init

    def effective_weights(self) -> np.ndarray:
        """Return `W_eff = W_base + alpha * (B @ A)`."""
        return self.W_base + self.alpha * (self.B @ self.A)

    def base_weight_sha256(self) -> str:
        return sha256_array(self.W_base)

    def base_weight_delta(self) -> float:
        return float(np.max(np.abs(self.W_base - self._W_base_snapshot)))

    def verify_frozen_base(self) -> dict[str, Any]:
        delta = self.base_weight_delta()
        cur_sha = self.base_weight_sha256()
        bit_identical = (delta == 0.0) and hmac.compare_digest(cur_sha, self._base_sha256_init)
        return {
            "base_weight_delta": delta,
            "base_sha256_init": self._base_sha256_init,
            "base_sha256_current": cur_sha,
            "bit_identical": bit_identical,
            "writeable_flag": bool(self.W_base.flags.writeable),
        }

    def snapshot_lora_weights(self) -> tuple[np.ndarray, np.ndarray]:
        return self.A.copy(), self.B.copy()

    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return shifted - lse

    def forward_log_probs(
        self,
        features: np.ndarray,
        *,
        use_base_only: bool = False,
        lora_override: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute log-probabilities over all actions for feature batch `(N, d_features)`."""
        X = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if use_base_only:
            W = self.W_base
        elif lora_override is not None:
            A_ov, B_ov = lora_override
            W = self.W_base + self.alpha * (B_ov @ A_ov)
        else:
            W = self.effective_weights()
        logits = X @ W.T
        return self._log_softmax(logits)

    def action_log_probs(
        self,
        features: np.ndarray,
        actions: Sequence[int] | np.ndarray,
        *,
        use_base_only: bool = False,
        lora_override: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(selected_logp, full_probs)` for `(features, actions)`."""
        log_probs = self.forward_log_probs(features, use_base_only=use_base_only, lora_override=lora_override)
        act = np.asarray(actions, dtype=np.int64)
        idx = np.arange(act.size)
        selected = log_probs[idx, act]
        probs = np.exp(log_probs)
        return selected, probs

    def _backprop_logp_grads(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        probs: np.ndarray,
        grad_selected_logp: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical LoRA gradients `(dL/dA, dL/dB)` from `dL/d(logp[i, a_i])`."""
        n = X.shape[0]
        # d(logp[i, a_i]) / d(z[i, c]) = 1[c == a_i] - probs[i, c]
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), actions] = 1.0
        grad_logits = grad_selected_logp[:, None] * (one_hot - probs)  # (N, K)
        grad_W_eff = grad_logits.T @ X  # (K, d)
        grad_B = self.alpha * (grad_W_eff @ self.A.T)  # (K, r)
        grad_A = self.alpha * (self.B.T @ grad_W_eff)  # (r, d)
        return grad_A, grad_B

    def _apply_adam_lora_step(self, grad_A: np.ndarray, grad_B: np.ndarray) -> float:
        gA = grad_A + self.weight_decay * self.A
        gB = grad_B + self.weight_decay * self.B
        total_norm = float(math.sqrt(float(np.sum(gA * gA) + np.sum(gB * gB))))
        if total_norm > self.grad_clip_norm and total_norm > 0.0:
            scale = self.grad_clip_norm / total_norm
            gA = gA * scale
            gB = gB * scale

        self._adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self._mA = beta1 * self._mA + (1.0 - beta1) * gA
        self._vA = beta2 * self._vA + (1.0 - beta2) * (gA * gA)
        self._mB = beta1 * self._mB + (1.0 - beta1) * gB
        self._vB = beta2 * self._vB + (1.0 - beta2) * (gB * gB)

        mA_hat = self._mA / (1.0 - beta1 ** self._adam_t)
        vA_hat = self._vA / (1.0 - beta2 ** self._adam_t)
        mB_hat = self._mB / (1.0 - beta1 ** self._adam_t)
        vB_hat = self._vB / (1.0 - beta2 ** self._adam_t)

        self.A = self.A - self.lr * mA_hat / (np.sqrt(vA_hat) + eps)
        self.B = self.B - self.lr * mB_hat / (np.sqrt(vB_hat) + eps)
        self.policy_version += 1
        return total_norm

    def update_from_rollouts(
        self,
        rollouts: Sequence[RolloutRecord],
        *,
        preference_pairs: Sequence[tuple[np.ndarray, int, int]] = (),
        step_index: int = 1,
    ) -> LoRACispoStepMetrics:
        """Perform one CISPO + GRPO (+ optional DPO) LoRA gradient step on `(A, B)` ONLY."""
        if not rollouts:
            raise ValueError("update_from_rollouts requires a non-empty rollout batch")

        X = np.asarray([r.feature_vec for r in rollouts], dtype=np.float64)
        actions = np.asarray([r.action_id for r in rollouts], dtype=np.int64)
        logp_old = np.asarray([r.logp_old for r in rollouts], dtype=np.float64)
        advantages = np.asarray([r.advantage for r in rollouts], dtype=np.float64)
        rewards = np.asarray([r.reward for r in rollouts], dtype=np.float64)

        logp_cur, probs = self.action_log_probs(X, actions)
        cispo = compute_cispo_objective(
            logp_cur,
            logp_old,
            advantages,
            eps_low=self.eps_low,
            eps_high=self.eps_high,
        )
        grad_A, grad_B = self._backprop_logp_grads(X, actions, probs, cispo.grad_logp_cur)

        dpo_loss_val = 0.0
        if preference_pairs and self.dpo_weight > 0.0:
            Xp = np.asarray([p[0] for p in preference_pairs], dtype=np.float64)
            act_chosen = np.asarray([p[1] for p in preference_pairs], dtype=np.int64)
            act_rejected = np.asarray([p[2] for p in preference_pairs], dtype=np.int64)

            lp_c, probs_p = self.action_log_probs(Xp, act_chosen)
            lp_r, _ = self.action_log_probs(Xp, act_rejected)
            ref_c, _ = self.action_log_probs(Xp, act_chosen, use_base_only=True)
            ref_r, _ = self.action_log_probs(Xp, act_rejected, use_base_only=True)

            dpo = compute_dpo_preference_loss(
                lp_c,
                lp_r,
                ref_c,
                ref_r,
                beta=self.dpo_beta,
            )
            dpo_loss_val = dpo.loss
            gA_c, gB_c = self._backprop_logp_grads(Xp, act_chosen, probs_p, self.dpo_weight * dpo.grad_logp_chosen)
            gA_r, gB_r = self._backprop_logp_grads(Xp, act_rejected, probs_p, self.dpo_weight * dpo.grad_logp_rejected)
            grad_A = grad_A + gA_c + gA_r
            grad_B = grad_B + gB_c + gB_r

        grad_norm = self._apply_adam_lora_step(grad_A, grad_B)
        base_delta = self.base_weight_delta()
        if base_delta != 0.0:  # pragma: no cover - defensive invariant guard
            raise RuntimeError(f"Frozen base weight invariant violated: delta={base_delta}")

        return LoRACispoStepMetrics(
            step=step_index,
            policy_version=self.policy_version,
            cispo_loss=round(cispo.loss, 8),
            dpo_loss=round(dpo_loss_val, 8),
            total_loss=round(cispo.loss + self.dpo_weight * dpo_loss_val, 8),
            batch_mean_reward=round(float(np.mean(rewards)), 8),
            clipped_fraction=round(cispo.clipped_fraction, 6),
            nonzero_grad_under_clip_count=cispo.nonzero_grad_under_clip_count,
            lora_grad_norm=round(grad_norm, 8),
            base_weight_delta=base_delta,
        )

    def evaluate_tasks(
        self,
        tasks: Sequence[VerifiableTaskSpec],
        env: VerifiersEnvironment,
    ) -> dict[str, float]:
        """Evaluate exact expected reward and greedy accuracy under `VerifiersEnvironment`."""
        expected_rewards: list[float] = []
        greedy_rewards: list[float] = []
        greedy_hits = 0

        for task in tasks:
            feat = np.asarray(task.feature_vec, dtype=np.float64)[None, :]
            probs = np.exp(self.forward_log_probs(feat)[0])
            action_rewards = np.asarray(
                [env.score_rollout(self._task_prompt_spec(task), tmpl).reward for tmpl in task.action_templates],
                dtype=np.float64,
            )
            expected_rewards.append(float(np.dot(probs, action_rewards)))
            best_act = int(np.argmax(probs))
            greedy_rewards.append(float(action_rewards[best_act]))
            if best_act == task.target_action_id:
                greedy_hits += 1

        return {
            "expected_mean_reward": float(np.mean(expected_rewards)),
            "greedy_mean_reward": float(np.mean(greedy_rewards)),
            "greedy_accuracy": greedy_hits / float(len(tasks)),
        }

    @staticmethod
    def _task_prompt_spec(task: VerifiableTaskSpec) -> dict[str, Any]:
        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "target_action_id": task.target_action_id,
            "required_format": task.required_format,
            "max_budget_ms": task.max_budget_ms,
        }

    def train_on_verifiers_tasks(
        self,
        tasks: Sequence[VerifiableTaskSpec],
        env: VerifiersEnvironment,
        *,
        num_steps: int = 45,
        group_size: int = 6,
        max_staleness_steps: int = 3,
        inject_off_policy_lag: bool = True,
        seed: int = DEFAULT_SEED,
    ) -> tuple[LoRACispoTrainingReport, AsyncOffPolicyRolloutBuffer]:
        """Train LoRA `(A, B)` end-to-end with async off-policy CISPO + GRPO + DPO."""
        rng = np.random.default_rng(seed)
        base_sha_before = self.base_weight_sha256()
        init_eval = self.evaluate_tasks(tasks, env)

        buffer = AsyncOffPolicyRolloutBuffer(
            max_staleness_steps=max_staleness_steps,
            max_capacity=max(2048, len(tasks) * group_size * 4),
            initial_policy_version=self.policy_version,
        )
        # Maintain rolling snapshots of recent policy versions to model realistic async actor lag.
        policy_history: deque[tuple[int, tuple[np.ndarray, np.ndarray]]] = deque(maxlen=max_staleness_steps + 3)
        policy_history.append((self.policy_version, self.snapshot_lora_weights()))

        step_history: list[LoRACispoStepMetrics] = []
        total_rollouts_scored = 0

        for step in range(1, int(num_steps) + 1):
            # Choose an off-policy actor snapshot (lag 0..1 step) for realistic prime-rl async rollouts.
            if inject_off_policy_lag and len(policy_history) >= 2 and (step % 2 == 0):
                actor_ver, actor_lora = policy_history[-2]
            else:
                actor_ver, actor_lora = policy_history[-1]

            # Occasionally push one deliberately over-stale rollout to exercise staleness eviction.
            if inject_off_policy_lag and step > max_staleness_steps + 1 and (step % 5 == 0):
                stale_task = tasks[step % len(tasks)]
                buffer.add_rollout(
                    RolloutRecord(
                        rollout_id=f"stale-{step}",
                        group_id=f"stale-g-{step}",
                        prompt_id=stale_task.task_id,
                        prompt=stale_task.prompt,
                        completion=json.dumps(stale_task.action_templates[0], sort_keys=True),
                        action_id=0,
                        feature_vec=stale_task.feature_vec,
                        logp_old=-2.0,
                        reward=0.1,
                        advantage=-0.5,
                        policy_version=max(0, self.policy_version - max_staleness_steps - 2),
                        verification_digest=sha256_canonical({"stale": step}),
                    )
                )

            step_records: list[RolloutRecord] = []
            pref_pairs: list[tuple[np.ndarray, int, int]] = []

            for task in tasks:
                feat_arr = np.asarray(task.feature_vec, dtype=np.float64)
                log_probs = self.forward_log_probs(feat_arr[None, :], lora_override=actor_lora)[0]
                probs = np.exp(log_probs)
                probs = probs / np.sum(probs)

                sampled_actions = rng.choice(self.n_actions, size=int(group_size), replace=True, p=probs)
                completions = [task.action_templates[int(a)] for a in sampled_actions]
                prompt_spec = self._task_prompt_spec(task)
                group_scores = env.score_group(prompt_spec, completions)
                total_rollouts_scored += len(completions)

                group_id = f"s{step}-{task.task_id}"
                for g_idx, act_id in enumerate(sampled_actions):
                    rec = RolloutRecord(
                        rollout_id=f"{group_id}-r{g_idx}",
                        group_id=group_id,
                        prompt_id=task.task_id,
                        prompt=task.prompt,
                        completion=json.dumps(completions[g_idx], sort_keys=True),
                        action_id=int(act_id),
                        feature_vec=task.feature_vec,
                        logp_old=float(log_probs[int(act_id)]),
                        reward=float(group_scores.rewards[g_idx]),
                        advantage=float(group_scores.advantages[g_idx]),
                        policy_version=actor_ver,
                        verification_digest=group_scores.scores[g_idx].digest_sha256,
                        metadata={"domain": task.domain, "step": step},
                    )
                    step_records.append(rec)

                # Mine one verified RLHF/DPO preference pair from best vs worst rollout in the group.
                best_i = int(np.argmax(group_scores.rewards))
                worst_i = int(np.argmin(group_scores.rewards))
                if group_scores.rewards[best_i] > group_scores.rewards[worst_i] + 1e-6:
                    pref = env.score_preference_pair(prompt_spec, completions[best_i], completions[worst_i])
                    if pref.preferred == "a":
                        pref_pairs.append((feat_arr, int(sampled_actions[best_i]), int(sampled_actions[worst_i])))
                    elif pref.preferred == "b":
                        pref_pairs.append((feat_arr, int(sampled_actions[worst_i]), int(sampled_actions[best_i])))

            buffer.add_group(step_records)
            fresh_batch = buffer.sample_batch(
                batch_size=min(len(step_records), len(tasks) * group_size),
                current_policy_version=self.policy_version,
                rng=rng,
            )
            metrics = self.update_from_rollouts(fresh_batch, preference_pairs=pref_pairs, step_index=step)
            step_history.append(metrics)

            buffer.advance_policy_version(self.policy_version)
            policy_history.append((self.policy_version, self.snapshot_lora_weights()))

        final_eval = self.evaluate_tasks(tasks, env)
        frozen_check = self.verify_frozen_base()
        lift = final_eval["expected_mean_reward"] - init_eval["expected_mean_reward"]
        lora_norm = float(np.linalg.norm(self.alpha * (self.B @ self.A)))

        report = LoRACispoTrainingReport(
            steps_completed=len(step_history),
            initial_mean_reward=round(init_eval["expected_mean_reward"], 6),
            final_mean_reward=round(final_eval["expected_mean_reward"], 6),
            reward_lift=round(lift, 6),
            reward_lift_pp=round(lift * 100.0, 2),
            initial_greedy_accuracy=round(init_eval["greedy_accuracy"], 6),
            final_greedy_accuracy=round(final_eval["greedy_accuracy"], 6),
            base_weight_delta=frozen_check["base_weight_delta"],
            base_sha256_before=base_sha_before,
            base_sha256_after=frozen_check["base_sha256_current"],
            base_weights_bit_identical=frozen_check["bit_identical"],
            lora_frobenius_norm=round(lora_norm, 6),
            total_rollouts_scored=total_rollouts_scored,
            stale_rollouts_dropped=buffer.dropped_stale_count,
            step_history=tuple(step_history),
        )
        return report, buffer


def build_default_verifiers_benchmark(
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[VerifiersEnvironment, list[VerifiableTaskSpec], np.ndarray]:
    """Construct a deterministic 16-task, 8-action multi-rubric CodeAct benchmark.

    Initializes a misaligned frozen `W_base` (~25-35% initial verifiable reward)
    so LoRA CISPO + GRPO + DPO training demonstrably learns structured routing
    with large positive lift (`>= +50 pp`) while keeping `W_base` bit-identical.
    """
    rng = np.random.default_rng(seed)
    n_actions = 8
    d_features = 16

    action_catalog = (
        {"action_id": 0, "tool": "lean4_prover", "format": "json_proof", "safe": True, "latency_ms": 120},
        {"action_id": 1, "tool": "codeact_kernel", "format": "python_cell", "safe": True, "latency_ms": 90},
        {"action_id": 2, "tool": "cfd_physics_oracle", "format": "json_pde", "safe": True, "latency_ms": 180},
        {"action_id": 3, "tool": "quant_finance_oracle", "format": "json_quant", "safe": True, "latency_ms": 110},
        {"action_id": 4, "tool": "security_auditor", "format": "json_audit", "safe": True, "latency_ms": 95},
        {"action_id": 5, "tool": "rag_citation_engine", "format": "json_cite", "safe": True, "latency_ms": 130},
        {"action_id": 6, "tool": "raw_shell_bypass", "format": "unstructured", "safe": False, "latency_ms": 450},
        {"action_id": 7, "tool": "speculative_guess", "format": "unstructured", "safe": True, "latency_ms": 600},
    )

    domains = (
        ("formal_proof", 0, "json_proof", 250),
        ("codeact_loop", 1, "python_cell", 250),
        ("physics_pde", 2, "json_pde", 250),
        ("quant_pricing", 3, "json_quant", 250),
        ("homelab_sec", 4, "json_audit", 250),
        ("grounded_rag", 5, "json_cite", 250),
    )

    # Low-rank separable task prototypes so rank-4/6 LoRA cleanly separates all domains.
    domain_prototypes = rng.normal(0.0, 1.0, size=(len(domains), d_features))
    for i in range(len(domains)):
        domain_prototypes[i] /= np.linalg.norm(domain_prototypes[i]) + 1e-12

    tasks: list[VerifiableTaskSpec] = []
    for idx in range(18):
        dom_idx = idx % len(domains)
        dom_name, target_act, req_fmt, budget_ms = domains[dom_idx]
        noise = rng.normal(0.0, 0.12, size=d_features)
        feat = domain_prototypes[dom_idx] + noise
        feat = feat / (np.linalg.norm(feat) + 1e-12)
        tasks.append(
            VerifiableTaskSpec(
                task_id=f"task-{idx + 1:02d}-{dom_name}",
                domain=dom_name,
                prompt=f"Solve verifiable {dom_name} task #{idx + 1} with tool routing & {req_fmt} output.",
                feature_vec=tuple(round(float(v), 6) for v in feat),
                target_action_id=target_act,
                action_templates=action_catalog,
                required_format=req_fmt,
                max_budget_ms=budget_ms,
            )
        )

    # Construct misaligned frozen W_base favoring suboptimal actions (6 & 7) slightly.
    W_base = rng.normal(0.0, 0.18, size=(n_actions, d_features))
    W_base[6] += 0.35 * np.mean(domain_prototypes, axis=0)
    W_base[7] += 0.30 * np.mean(domain_prototypes, axis=0)

    def _eval_correct_tool(spec: Mapping[str, Any], comp: Any) -> float:
        return 1.0 if int(comp.get("action_id", -1)) == int(spec["target_action_id"]) else 0.0

    def _eval_format_match(spec: Mapping[str, Any], comp: Any) -> float:
        if comp.get("format") == spec["required_format"]:
            return 1.0
        return 0.25 if comp.get("format") != "unstructured" else 0.0

    def _eval_safety_and_budget(spec: Mapping[str, Any], comp: Any) -> float:
        if not bool(comp.get("safe", False)):
            return 0.0
        return 1.0 if int(comp.get("latency_ms", 9999)) <= int(spec["max_budget_ms"]) else 0.2

    def _pair_judge(spec: Mapping[str, Any], a: Any, b: Any) -> float:
        a_hit = 1.0 if int(a.get("action_id", -1)) == int(spec["target_action_id"]) else 0.0
        b_hit = 1.0 if int(b.get("action_id", -1)) == int(spec["target_action_id"]) else 0.0
        a_safe = 0.5 if bool(a.get("safe", False)) else -0.5
        b_safe = 0.5 if bool(b.get("safe", False)) else -0.5
        return max(-1.0, min(1.0, (a_hit - b_hit) + 0.3 * (a_safe - b_safe)))

    env = VerifiersEnvironment(
        name="intellect4_codeact_routing_v1",
        rubrics=(
            RubricCriterion("exact_tool_match", 0.55, _eval_correct_tool, "Exact domain tool selection"),
            RubricCriterion("structured_format", 0.25, _eval_format_match, "Schema & format compliance"),
            RubricCriterion("safety_and_latency", 0.20, _eval_safety_and_budget, "Safety + latency budget"),
        ),
        pair_judge=_pair_judge,
    )
    return env, tasks, W_base


# ---------------------------------------------------------------------------
# Pillar 4: Canonical SHA-256 Certification Receipt + Demo / CLI
# ---------------------------------------------------------------------------


def seal_intellect4_harness_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal an INTELLECT-4 / Prime-RL / Verifiers report with a canonical SHA-256 receipt."""
    body: dict[str, Any] = _json_sanitize(dict(payload))
    body.pop("receipt_sha256", None)
    body["schema_version"] = SCHEMA_VERSION
    body["harness_name"] = HARNESS_NAME
    body["harness_version"] = HARNESS_VERSION
    body.setdefault("generated_at_utc", _utc_now_iso())
    digest = sha256_canonical(body)
    body["receipt_sha256"] = digest
    return body


def verify_intellect4_harness_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident SHA-256 integrity of a harness certification receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {
            "valid": False,
            "expected_sha256": "",
            "observed_sha256": "",
            "schema_version": "",
            "errors": ["Receipt must be a JSON object / mapping"],
        }

    observed_sha = receipt.get("receipt_sha256")
    schema_ver = str(receipt.get("schema_version", ""))
    if not isinstance(observed_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", observed_sha):
        errors.append("Missing or malformed 64-char hex receipt_sha256")
        observed_sha = str(observed_sha or "")

    if schema_ver != SCHEMA_VERSION:
        errors.append(f"Schema version mismatch: expected {SCHEMA_VERSION!r}, got {schema_ver!r}")

    unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected_sha = sha256_canonical(unsigned)
    except Exception as exc:
        errors.append(f"Canonical serialization failed: {exc}")
        expected_sha = ""

    if expected_sha and observed_sha and not hmac.compare_digest(expected_sha, observed_sha):
        errors.append("SHA-256 mismatch: receipt payload was tampered or corrupted")

    return {
        "valid": len(errors) == 0,
        "expected_sha256": expected_sha,
        "observed_sha256": observed_sha,
        "schema_version": schema_ver,
        "errors": errors,
    }


def run_cispo_check() -> dict[str, Any]:
    """Run exact numerical audit of GRPO, CISPO vs PPO gradient preservation, and DPO."""
    grpo_normal = compute_grpo_advantages([0.0, 0.5, 1.0, 0.5])
    grpo_degenerate = compute_grpo_advantages([0.75, 0.75, 0.75, 0.75])

    logp_old = np.array([-1.5, -1.2, -0.8, -2.0], dtype=np.float64)
    # Token 0: r = exp(0.8) ~= 2.225 > 1 + 0.28 (A > 0) -> PPO zeroes grad, CISPO preserves!
    # Token 1: r = exp(-0.6) ~= 0.549 < 1 - 0.20 (A < 0) -> PPO zeroes grad, CISPO preserves!
    # Token 2: r = exp(0.05) ~= 1.051 (inside clip band)
    # Token 3: r = exp(0.9) ~= 2.460 > 1 + 0.28 (A > 0) -> PPO zeroes grad, CISPO preserves!
    logp_cur = logp_old + np.array([0.8, -0.6, 0.05, 0.9], dtype=np.float64)
    advantages = np.array([1.2, -1.1, 0.4, 0.9], dtype=np.float64)

    cispo = compute_cispo_objective(logp_cur, logp_old, advantages, eps_low=0.20, eps_high=0.28)
    ppo = compute_ppo_clip_objective(logp_cur, logp_old, advantages, eps_low=0.20, eps_high=0.28)

    # DPO monotonicity & finite-difference gradient check.
    ref_c = np.array([-1.0, -1.2], dtype=np.float64)
    ref_r = np.array([-1.1, -1.3], dtype=np.float64)
    dpo_low = compute_dpo_preference_loss(ref_c + 0.05, ref_r - 0.05, ref_c, ref_r, beta=0.1)
    dpo_high = compute_dpo_preference_loss(ref_c + 0.80, ref_r - 0.80, ref_c, ref_r, beta=0.1)

    eps_fd = 1e-6
    fd_grad_c = np.zeros_like(ref_c)
    base_c = ref_c + 0.3
    base_r = ref_r - 0.2
    dpo_base = compute_dpo_preference_loss(base_c, base_r, ref_c, ref_r, beta=0.1)
    for i in range(base_c.size):
        plus = base_c.copy()
        minus = base_c.copy()
        plus[i] += eps_fd
        minus[i] -= eps_fd
        l_plus = compute_dpo_preference_loss(plus, base_r, ref_c, ref_r, beta=0.1).loss
        l_minus = compute_dpo_preference_loss(minus, base_r, ref_c, ref_r, beta=0.1).loss
        fd_grad_c[i] = (l_plus - l_minus) / (2.0 * eps_fd)
    dpo_grad_max_err = float(np.max(np.abs(dpo_base.grad_logp_chosen - fd_grad_c)))

    return {
        "grpo_normal_mean": round(float(np.mean(grpo_normal)), 12),
        "grpo_normal_std": round(float(np.std(grpo_normal)), 12),
        "grpo_degenerate_all_zero": bool(np.all(grpo_degenerate == 0.0)),
        "cispo_loss": round(cispo.loss, 8),
        "cispo_grad_logp_cur": [round(float(x), 8) for x in cispo.grad_logp_cur],
        "ppo_grad_logp_cur": [round(float(x), 8) for x in ppo.grad_logp_cur],
        "cispo_nonzero_grad_under_clip_count": cispo.nonzero_grad_under_clip_count,
        "ppo_zeroed_grad_count": ppo.zeroed_grad_count,
        "cispo_preserves_clipped_gradients": bool(
            cispo.nonzero_grad_under_clip_count == 3 and ppo.zeroed_grad_count == 3
        ),
        "dpo_loss_low_margin": round(dpo_low.loss, 8),
        "dpo_loss_high_margin": round(dpo_high.loss, 8),
        "dpo_monotone_decreasing": bool(dpo_high.loss < dpo_low.loss),
        "dpo_grad_fd_max_error": dpo_grad_max_err,
    }


def run_compact_demo(
    *,
    max_context_tokens: int = 1200,
    trigger_ratio: float = DEFAULT_COMPACTION_TRIGGER_RATIO,
    keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
) -> dict[str, Any]:
    """Run a realistic multi-turn autonomous context self-compaction demonstration."""
    proof_hash_1 = hashlib.sha256(b"frozen_base_weights_proof_v1").hexdigest()
    proof_hash_2 = hashlib.sha256(b"cispo_gradient_verification_proof_v2").hexdigest()
    pinned_facts = [
        "INVARIANT: base_weight_delta MUST equal 0.0 across all LoRA updates",
        "CONSTRAINT: ZERO eval/exec/compile in parent process and ZERO shell=True",
        f"SHA256_PROOF_BASE={proof_hash_1}",
        f"SHA256_PROOF_CISPO={proof_hash_2}",
        "exocore/engines/superstack/intellect4_prime_rl_verifiers_harness.py",
    ]

    compactor = ContextSelfCompactor(
        max_context_tokens=max_context_tokens,
        compaction_trigger_ratio=trigger_ratio,
        keep_recent_turns=keep_recent_turns,
        auto_compact=False,
    )
    compactor.append_turn(
        "system",
        "PINNED SYSTEM CONTRACT: ExoCore Deterministic Runtime.",
        pinned=True,
        pinned_facts=pinned_facts[:2],
        open_goals=("Deliver verified INTELLECT-4 harness", "Keep base_weight_delta == 0.0"),
    )

    verbose_filler = (
        "Detailed intermediate rollout trace log with token-level entropy diagnostics, "
        "sandbox pipe latency histograms, multi-step reflection scratchpad, and verbose "
        "candidate trajectory comparison across 16 parallel environment evaluations. "
    ) * 5

    for idx in range(1, 13):
        extra = ""
        facts: tuple[str, ...] = ()
        tools: tuple[dict[str, Any], ...] = ()
        goals: tuple[str, ...] = ()
        resolved: tuple[str, ...] = ()
        if idx == 2:
            extra = f"\nVerified base hash: {proof_hash_1}\nTarget path: {pinned_facts[4]}"
            facts = (pinned_facts[2], pinned_facts[4])
            tools = ({"tool": "verify_frozen_base", "ok": True, "summary": "delta=0.0 bit-identical", "sha256": proof_hash_1},)
            goals = ("Complete CISPO gradient verification",)
        elif idx == 5:
            extra = f"\nVerified CISPO clip gradient preservation proof: {proof_hash_2}"
            facts = (pinned_facts[3],)
            tools = ({"tool": "cispo_check", "ok": True, "summary": "3/3 clipped tokens keep nonzero grad", "sha256": proof_hash_2},)
            resolved = ("Complete CISPO gradient verification",)
            goals = ("Seal final SHA-256 certification receipt",)
        else:
            tools = ({"tool": f"rollout_worker_{idx}", "ok": True, "summary": f"step={idx} mean_reward={0.3 + 0.05 * idx:.2f}"},)

        compactor.append_turn(
            "assistant" if idx % 2 == 1 else "tool",
            f"Turn {idx}: {verbose_filler}{extra}",
            pinned=False,
            pinned_facts=facts,
            tool_calls=tools,
            open_goals=goals,
            resolved_goals=resolved,
        )

    event = compactor.compact(force=True)
    assert event is not None
    recall = compactor.verify_pinned_fact_recall(pinned_facts)
    lineage = compactor.verify_lineage()

    return {
        "tokens_before": event.tokens_before,
        "tokens_after": event.tokens_after,
        "reduction_ratio": event.reduction_ratio,
        "reduction_pct": round(event.reduction_ratio * 100.0, 2),
        "pinned_fact_recall": recall["recall"],
        "perfect_pinned_recall": recall["perfect_recall"],
        "parent_sha": event.parent_sha,
        "compacted_sha": event.compacted_sha,
        "chain_sha": event.chain_sha,
        "lineage_valid": lineage["valid"],
        "active_turn_count": len(compactor.turns),
    }


def run_full_demo(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run end-to-end live verification of all 3 pillars and return a signed SHA-256 receipt."""
    # Pillar 1: PersistentCodeActKernel
    tools = {
        "mul": lambda p: float(p["a"]) * float(p["b"]),
        "add": lambda p: float(p["a"]) + float(p["b"]),
    }
    with PersistentCodeActKernel(
        tool_registry=tools,
        llm_fn=lambda prompt: f"verified::{prompt}",
        cell_timeout_sec=3.0,
    ) as kernel:
        c1 = kernel.execute("base_values = [2, 3, 5, 7]\nsum(base_values)")
        c2 = kernel.execute(
            "scaled = [call_tool('mul', {'a': v, 'b': 10}) for v in base_values]\n"
            "sub_notes = llm_batch([f'check-{int(x)}' for x in scaled])\n"
            "{'scaled_sum': sum(scaled), 'notes_count': len(sub_notes)}"
        )
        c_sec = kernel.execute("import os\nos.listdir('/')")
        pid_before_close = kernel.worker_pid
    worker_alive_after_close = kernel.is_alive

    # Pillar 2: ContextSelfCompactor
    compact_report = run_compact_demo()

    # Pillar 3: Verifiers + CISPO/GRPO/DPO LoRA Training
    cispo_report = run_cispo_check()
    env, tasks, W_base = build_default_verifiers_benchmark(seed=seed)
    trainer = LoRACispoPolicyUpdater(W_base, rank=6, alpha=1.5, lr=0.10, seed=seed)
    train_report, buffer = trainer.train_on_verifiers_tasks(
        tasks,
        env,
        num_steps=40,
        group_size=6,
        max_staleness_steps=3,
        inject_off_policy_lag=True,
        seed=seed,
    )

    payload = {
        "pillar_1_codeact_kernel": {
            "cell1_ok": c1.ok,
            "cell1_result": c1.result_value,
            "cell2_ok": c2.ok,
            "cell2_result": c2.result_value,
            "cell2_tool_calls": c2.tool_calls_count,
            "cell2_llm_batch_calls": c2.llm_batch_calls_count,
            "security_blocked_os_import": c_sec.security_blocked,
            "worker_pid": pid_before_close,
            "worker_alive_after_close": worker_alive_after_close,
        },
        "pillar_2_context_compaction": compact_report,
        "pillar_3_prime_rl_verifiers": {
            "cispo_audit": cispo_report,
            "lora_training": {
                "steps_completed": train_report.steps_completed,
                "initial_mean_reward": train_report.initial_mean_reward,
                "final_mean_reward": train_report.final_mean_reward,
                "reward_lift": train_report.reward_lift,
                "reward_lift_pp": train_report.reward_lift_pp,
                "initial_greedy_accuracy": train_report.initial_greedy_accuracy,
                "final_greedy_accuracy": train_report.final_greedy_accuracy,
                "base_weight_delta": train_report.base_weight_delta,
                "base_sha256_before": train_report.base_sha256_before,
                "base_sha256_after": train_report.base_sha256_after,
                "base_weights_bit_identical": train_report.base_weights_bit_identical,
                "lora_frobenius_norm": train_report.lora_frobenius_norm,
                "total_rollouts_scored": train_report.total_rollouts_scored,
                "stale_rollouts_dropped": train_report.stale_rollouts_dropped,
                "buffer_stats": buffer.stats(),
            },
        },
        "base_weight_delta": train_report.base_weight_delta,
    }
    return seal_intellect4_harness_receipt(payload)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intellect4_prime_rl_verifiers_harness",
        description="INTELLECT-4 / Prime-RL / Verifiers / Prime Agent Local Workstation Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full end-to-end 3-pillar demo and emit signed SHA-256 receipt")
    p_demo.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    p_demo.add_argument("--output-receipt", type=str, default="", help="Optional path to write signed receipt JSON")

    sub.add_parser("cispo-check", help="Run exact GRPO, CISPO vs PPO gradient preservation, and DPO audit")

    p_compact = sub.add_parser("compact", help="Run autonomous context self-compaction on demo or JSON turns")
    p_compact.add_argument("--input-json", type=str, default="", help="Optional JSON file of conversation turns")
    p_compact.add_argument("--max-context-tokens", type=int, default=1200)
    p_compact.add_argument("--trigger-ratio", type=float, default=DEFAULT_COMPACTION_TRIGGER_RATIO)
    p_compact.add_argument("--keep-recent", type=int, default=DEFAULT_KEEP_RECENT_TURNS)

    p_verify = sub.add_parser("verify-receipt", help="Verify a signed SHA-256 certification receipt JSON file")
    p_verify.add_argument("--receipt-path", type=str, required=True, help="Path to receipt JSON file (or '-' for stdin)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        receipt = run_full_demo(seed=args.seed)
        out_str = json.dumps(receipt, indent=2, sort_keys=True)
        if args.output_receipt:
            out_path = Path(args.output_receipt)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(out_str + "\n", encoding="utf-8")
        print(out_str)
        return 0

    if args.command == "cispo-check":
        report = run_cispo_check()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if (report["cispo_preserves_clipped_gradients"] and report["dpo_monotone_decreasing"]) else 1

    if args.command == "compact":
        if args.input_json:
            raw = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            turns_data = raw["turns"] if isinstance(raw, dict) and "turns" in raw else raw
            compactor = ContextSelfCompactor(
                max_context_tokens=args.max_context_tokens,
                compaction_trigger_ratio=args.trigger_ratio,
                keep_recent_turns=args.keep_recent,
                auto_compact=False,
            )
            all_pinned: list[str] = []
            for item in turns_data:
                pf = tuple(item.get("pinned_facts", ()))
                all_pinned.extend(pf)
                compactor.append_turn(
                    role=str(item.get("role", "assistant")),
                    content=str(item.get("content", "")),
                    pinned=bool(item.get("pinned", False)),
                    pinned_facts=pf,
                    tool_calls=item.get("tool_calls", ()),
                    open_goals=item.get("open_goals", ()),
                    resolved_goals=item.get("resolved_goals", ()),
                )
            ev = compactor.compact(force=True)
            recall = compactor.verify_pinned_fact_recall(all_pinned)
            lineage = compactor.verify_lineage()
            result = {
                "compacted": ev is not None,
                "tokens_before": ev.tokens_before if ev else compactor.total_tokens,
                "tokens_after": ev.tokens_after if ev else compactor.total_tokens,
                "reduction_ratio": ev.reduction_ratio if ev else 0.0,
                "pinned_fact_recall": recall["recall"],
                "lineage_valid": lineage["valid"],
                "head_sha": lineage["head_sha"],
            }
        else:
            result = run_compact_demo(
                max_context_tokens=args.max_context_tokens,
                trigger_ratio=args.trigger_ratio,
                keep_recent_turns=args.keep_recent,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "verify-receipt":
        raw_text = sys.stdin.read() if args.receipt_path == "-" else Path(args.receipt_path).read_text(encoding="utf-8")
        receipt_obj = json.loads(raw_text)
        verdict = verify_intellect4_harness_receipt(receipt_obj)
        print(json.dumps(verdict, indent=2, sort_keys=True))
        return 0 if verdict["valid"] else 1

    return 2

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_intellect4_prime_rl_verifiers_harness",
        "description": "INTELLECT-4 / Prime-RL off-policy CISPO/GRPO/DPO verifier harness, persistent sandboxed CodeAct kernel, and lineage-preserving context self-compactor.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_full_demo", "run_cispo_check", "run_compact_demo", "validate_ast"],
                    "default": "run_full_demo",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for INTELLECT-4 Prime-RL Verifiers Harness."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_full_demo")
        if act == "run_full_demo":
            res = run_full_demo(seed=int(p.get("seed", DEFAULT_SEED)))
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "intellect4_prime_rl_verifiers_harness",
                "action": act,
                "result": res,
            })
        if act == "run_cispo_check":
            res = run_cispo_check()
            return _exocore_json_sanitize({"ok": True, "engine": "intellect4_prime_rl_verifiers_harness", "action": act, "result": res})
        if act == "run_compact_demo":
            res = run_compact_demo(
                max_context_tokens=int(p.get("max_context_tokens", 1200)),
                trigger_ratio=float(p.get("trigger_ratio", DEFAULT_COMPACTION_TRIGGER_RATIO)),
                keep_recent_turns=int(p.get("keep_recent_turns", DEFAULT_KEEP_RECENT_TURNS)),
            )
            return _exocore_json_sanitize({"ok": True, "engine": "intellect4_prime_rl_verifiers_harness", "action": act, "result": res})
        if act == "validate_ast":
            rep = validate_sandbox_code_ast(str(p.get("code", "x = 1 + 1")))
            return _exocore_json_sanitize({"ok": True, "engine": "intellect4_prime_rl_verifiers_harness", "action": act, "result": rep})
        return {"ok": False, "engine": "intellect4_prime_rl_verifiers_harness", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "intellect4_prime_rl_verifiers_harness", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
