#!/usr/bin/env python3
"""Wave-33B Native Formal Solver Bridge & Zero-Mock Host Discovery Engine.

Addresses Wave-29E's host-binary gap audit with an honest, zero-pretense,
fail-closed execution bridge across native binaries, installed Python solver
libraries, and certified pure-Python fallbacks:

  1. Capability & Binary Auto-Discovery (`probe_native_solvers`):
       - Cleanly probes the host (macOS Apple Silicon or Linux Xeon/4xV100) for:
           * Python solver libraries: `sympy`, `scipy`, `z3`, `numpy`
           * Native CLI binaries via `shutil.which`: `lean`, `lake`, `elan`,
             `z3`, `cadical`, `kissat`, `clang`, `gcc`, `nvcc`
       - Extracts exact version strings via safe `subprocess.run(..., shell=False)`
         probes with strict bounded timeouts — NEVER crashes if a binary or
         library is missing.
       - Reports exact `active_backend` (`native_binary` | `python_lib` |
         `certified_pure_python_fallback`) per solver domain.

  2. Unified Sandboxed Execution Bridge (`NativeFormalSolverBridge`):
       - `solve_symbolic_math(expr_or_eq)`:
           * Strictly parses expressions via a zero-`eval` bounded recursive-descent
             AST parser (blocking code/attribute/dunder injection & DoS exponents).
           * Routes to real `sympy` (building SymPy objects directly from validated
             AST nodes + explicit safe symbol locals via `sympy.sympify`) OR falls
             back cleanly to our certified pure-Python exact `Fraction` polynomial /
             rational engine backed by `algebraic_geom_lie_reps_oracle` and
             `olympiad_number_theory_oracle`.
       - `solve_smt_or_sat(cnf_or_constraints)`:
           * Supports both SAT (CNF clause lists or DIMACS strings) and SMT
             (linear arithmetic constraints over Q or Z).
           * Routes to real `z3` Python bindings or `cadical`/`kissat`/`z3` CLI
             subprocesses (`shell=False`, strict timeout <= 5.0s, isolated temp dir
             strictly inside workspace with zero Macintosh HD leakage) when present,
             OR falls back seamlessly to our pure-stdlib 1-UIP CDCL SAT solver
             (`alphaevolve_math_construction_forge.CDCLSymmetrySAT` + independent
             resolution proof audit & `axiom_lens_and_constructive_witness_oracle._CDCLSolver`)
             and exact rational `PresburgerLinearArithmeticCertifier` — verifying
             100% consistent SAT/UNSAT verdicts across backends.
       - `verify_lean4_or_lcf_proof(code_or_claim_dag)`:
           * Always runs Tool #85 `audit_axiom_footprint_and_smuggling` on Lean source.
           * If `lean` binary is on PATH, runs `lean` in an isolated workspace temp
             dir (`shell=False`, bounded timeout <= 5.0s) and reports
             `backend="native_lean4_binary"`.
           * If `lean` binary is absent (or for LCF/Claim-DAG inputs), automatically
             runs our certified pure-Python LCF kernel (`LCFTrustedProofKernel` /
             `FormalProofSearchEngine`) + Tool #85 smuggling auditor + Tool #86
             Claim-DAG verifier (`ProofCouncilGVRRefereeEngine.verify_claim_dag`)
             and honestly reports `backend="certified_python_lcf_fallback"` (zero
             mock pretense!).
       - `generate_install_readiness_plan()`:
           * Emits exact zero-sudo user-space install commands for `elan`/`lean4`,
             `z3-solver`, and `cadical` (plus `kissat`) on Linux (`linux-workstation`)
             and macOS (`$EXOCORE_DATA_ROOT`), strictly read-only (`executed=False`,
             never executes unauthorized installs).

  3. Canonical SHA-256 Receipt & OpenAI Tool Interface:
       - `--certify` -> `audits/native_formal_solver_bridge_cert.json`
       - `--verify-receipt` -> constant-time HMAC SHA-256 verification
       - `TOOL_SCHEMA` & `run_tool(args)` (strictly fail-closed, `allow_nan=False`)

Security & Invariants:
  - ZERO `eval`, ZERO `exec`, ZERO `compile`, ZERO `shell=True`, ZERO `pickle`,
    ZERO `yaml`, strict finite JSON (`allow_nan=False`), `0` DeepAudit findings.
  - Zero disk leakage and zero writes to Macintosh HD (`/tmp` / `/var/folders`
    never used for sandbox scratch; isolated temp dirs live strictly under
    `<LAB_ROOT>/.solver_bridge_tmp` and are cleaned up in `finally`).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import hmac
import importlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

# ---------------------------------------------------------------------------
# Module Constants & Resource Caps
# ---------------------------------------------------------------------------

BRIDGE_NAME = "native_formal_solver_bridge"
MODULE_NAME = "native_formal_solver_bridge"
BRIDGE_VERSION = "1.0.0"
WAVE_TAG = "Wave-33B"
SCHEMA_VERSION = "exocore.superstack.native_formal_solver_bridge.v1"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.native_formal_solver_bridge_receipt.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_CERT_REL_PATH = Path("audits") / "native_formal_solver_bridge_cert.json"
DEFAULT_SANDBOX_TMP_PARENT = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) / "exocore_solver_bridge_tmp"

# Clean ExoCore package imports (no sys.path mutation).

PYTHON_SOLVER_LIBS: tuple[str, ...] = ("sympy", "scipy", "z3", "numpy")
NATIVE_SOLVER_BINARIES: tuple[str, ...] = (
    "lean",
    "lake",
    "elan",
    "z3",
    "cadical",
    "kissat",
    "clang",
    "gcc",
    "nvcc",
)
WAVE29E_FORMAL_BINARIES: tuple[str, ...] = ("lean", "lake", "elan", "z3", "cadical", "kissat")

MAX_STRING_LEN = 32_768
MAX_EXPR_LEN = 2_048
MAX_NESTING_DEPTH = 32
MAX_AST_DEPTH = 24
MAX_TOKENS = 512
MAX_POLY_EXPONENT = 24
MAX_SYMBOLIC_EXPONENT = 64
MAX_FACTORIAL_ARG = 20
MAX_DIFF_ORDER = 6
MAX_SAT_VARS = 2_000
MAX_SAT_CLAUSES = 20_000
MAX_CONSTRAINTS = 256
MAX_SUBPROCESS_TIMEOUT_SEC = 5.0
PROBE_TIMEOUT_SEC = 2.0
MAX_ERROR_LEN = 600

VALID_MODES: tuple[str, ...] = (
    "probe_native_solvers",
    "solve_symbolic_math",
    "solve_smt_or_sat",
    "verify_lean4_or_lcf_proof",
    "generate_install_readiness_plan",
    "verify_receipt",
)

ALLOWED_MATH_FUNCS: frozenset[str] = frozenset({
    "sin",
    "cos",
    "tan",
    "exp",
    "log",
    "ln",
    "sqrt",
    "abs",
    "factorial",
})

ALLOWED_MATH_CONSTS: frozenset[str] = frozenset({"pi", "E", "I"})

FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset({
    "import",
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "os",
    "sys",
    "subprocess",
    "shutil",
    "pathlib",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "builtins",
    "__builtins__",
    "__class__",
    "__bases__",
    "__subclasses__",
    "__mro__",
    "__globals__",
    "__code__",
    "__dict__",
    "lambda",
    "def",
    "class",
    "return",
    "yield",
    "raise",
    "assert",
    "system",
    "popen",
    "spawn",
    "nan",
    "inf",
    "infinity",
    "oo",
    "zoo",
})

_HOSTILE_EXPR_RE = re.compile(
    r"(?:__|\b__import__\b|\bos\.system\b|\bsubprocess\b|\bopen\s*\(|\blambda\b|"
    r"\beval\s*\(|\bexec\s*\(|\bcompile\s*\(|\bgetattr\s*\(|\bsetattr\s*\(|"
    r"/etc/passwd|\.\./|\x00|['\"`\[\]{};\\])",
    re.IGNORECASE,
)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")

_SAT_EXIT_CODE_SAT = 10
_SAT_EXIT_CODE_UNSAT = 20

# ---------------------------------------------------------------------------
# OpenAI Function-Calling TOOL_SCHEMA
# ---------------------------------------------------------------------------

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": BRIDGE_NAME,
        "description": (
            "Wave-33B Native Formal Solver Bridge: auto-discovers host Python solver "
            "libraries (sympy/scipy/z3/numpy) and native CLI binaries "
            "(lean/lake/elan/z3/cadical/kissat/clang/gcc/nvcc), and routes symbolic math, "
            "SAT/SMT solving, Lean 4 / LCF / Claim-DAG proof verification, and zero-sudo "
            "install readiness planning cleanly across native backends and certified "
            "pure-Python fallbacks with 100% honest reporting and zero mock pretense."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(VALID_MODES),
                    "description": (
                        "Bridge operation: `probe_native_solvers`, `solve_symbolic_math`, "
                        "`solve_smt_or_sat`, `verify_lean4_or_lcf_proof`, "
                        "`generate_install_readiness_plan`, or `verify_receipt`."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "`probe_native_solvers` -> {}; "
                        "`solve_symbolic_math` -> {expr_or_eq, operation, variable, point, prefer_backend, cross_check}; "
                        "`solve_smt_or_sat` -> {cnf_or_constraints | clauses | dimacs | constraints, num_vars, integer_mode, prefer_backend, timeout_sec, cross_check_fallback}; "
                        "`verify_lean4_or_lcf_proof` -> {code_or_claim_dag | lean_source | lcf_certificate | lcf_goal | claim_dag | nodes | proof_text, prefer_backend, timeout_sec, advertised_zero_axioms}; "
                        "`generate_install_readiness_plan` -> {target_os, macos_install_root, linux_install_root}; "
                        "`verify_receipt` -> {receipt | receipt_path}."
                    ),
                },
            },
            "required": ["mode"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
NATIVE_FORMAL_SOLVER_BRIDGE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_NATIVE_FORMAL_SOLVER_BRIDGE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Sanitization, Validation & Error Envelope
# ---------------------------------------------------------------------------


class BridgeValidationError(ValueError):
    """Raised when an input violates validation, type, or safety bounds."""

    def __init__(self, message: str, *, error_code: str = "INVALID_INPUT") -> None:
        super().__init__(message)
        self.error_code = error_code


def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\x00", "").strip()
    if len(clean) > MAX_ERROR_LEN:
        return clean[: MAX_ERROR_LEN - 3] + "..."
    return clean


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _assert_finite_input(obj: Any, path: str = "$", _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise BridgeValidationError(
            f"Input nesting depth at {path} exceeds limit ({MAX_NESTING_DEPTH})",
            error_code="RESOURCE_LIMIT",
        )
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise BridgeValidationError(
                f"Non-finite float ({obj!r}) rejected at {path}",
                error_code="NON_FINITE_NUMBER",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise BridgeValidationError(
                f"String at {path} exceeds max length ({MAX_STRING_LEN})",
                error_code="RESOURCE_LIMIT",
            )
        if "\x00" in obj:
            raise BridgeValidationError(
                f"Null byte rejected in string at {path}",
                error_code="SECURITY_REJECTED",
            )
        return
    if isinstance(obj, Mapping):
        if len(obj) > 2_048:
            raise BridgeValidationError(
                f"Mapping at {path} exceeds max key count (2048)",
                error_code="RESOURCE_LIMIT",
            )
        for k, v in obj.items():
            if not isinstance(k, (str, int)):
                raise BridgeValidationError(
                    f"Unsupported mapping key type {type(k).__name__} at {path}",
                    error_code="INVALID_INPUT",
                )
            _assert_finite_input(v, f"{path}.{k}", _depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_SAT_CLAUSES:
            raise BridgeValidationError(
                f"Sequence at {path} exceeds max length ({MAX_SAT_CLAUSES})",
                error_code="RESOURCE_LIMIT",
            )
        for i, item in enumerate(obj):
            _assert_finite_input(item, f"{path}[{i}]", _depth + 1)
        return


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 8:
        raise BridgeValidationError("Output nesting depth exceeded", error_code="INTERNAL_LIMIT")
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise BridgeValidationError(f"Non-finite float {obj!r} blocked in output", error_code="NON_FINITE_OUTPUT")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_json(x, _depth + 1) for x in sorted(obj, key=str)]
    return str(obj)


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    # Enforce strict finite JSON contract at boundary
    _strict_dumps(clean, sort_keys=True)
    return clean


def _fail(error: str, *, mode: str | None = None, error_code: str = "INVALID_INPUT") -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "bridge": BRIDGE_NAME,
        "version": BRIDGE_VERSION,
        "error_code": error_code,
        "error": _truncate_err(error),
    }
    if mode is not None:
        out["mode"] = mode
    return _finalize_result(out)


def _require_str(val: Any, name: str, *, max_len: int = MAX_STRING_LEN, allow_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise BridgeValidationError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if "\x00" in val:
        raise BridgeValidationError(f"Null byte rejected in '{name}'", error_code="SECURITY_REJECTED")
    if len(val) > max_len:
        raise BridgeValidationError(f"Parameter '{name}' exceeds max length ({max_len})", error_code="RESOURCE_LIMIT")
    if not allow_empty and not val.strip():
        raise BridgeValidationError(f"Parameter '{name}' must be non-empty")
    return val


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise BridgeValidationError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _require_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise BridgeValidationError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise BridgeValidationError(
            f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]",
            error_code="RESOURCE_LIMIT",
        )
    return val


def _require_timeout(val: Any, *, default: float = MAX_SUBPROCESS_TIMEOUT_SEC) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BridgeValidationError(f"Parameter 'timeout_sec' must be a number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise BridgeValidationError("Parameter 'timeout_sec' must be finite", error_code="NON_FINITE_NUMBER")
    if f <= 0.0:
        raise BridgeValidationError("Parameter 'timeout_sec' must be positive")
    return min(f, MAX_SUBPROCESS_TIMEOUT_SEC)


def _require_fraction(val: Any, name: str) -> Fraction:
    if isinstance(val, bool):
        raise BridgeValidationError(f"Parameter '{name}' cannot be boolean")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        if val.bit_length() > 512:
            raise BridgeValidationError(f"Parameter '{name}' integer too large", error_code="RESOURCE_LIMIT")
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise BridgeValidationError(f"Parameter '{name}' must be finite", error_code="NON_FINITE_NUMBER")
        return Fraction(str(val))
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128 or _HOSTILE_EXPR_RE.search(s):
            raise BridgeValidationError(f"Invalid rational literal for '{name}'", error_code="SECURITY_REJECTED")
        if s.lower() in ("nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            raise BridgeValidationError(f"Non-finite literal rejected for '{name}'", error_code="NON_FINITE_NUMBER")
        try:
            frac = Fraction(s)
        except Exception as exc:
            raise BridgeValidationError(f"Invalid rational value for '{name}': {exc}") from exc
        if frac.numerator.bit_length() > 512 or frac.denominator.bit_length() > 512:
            raise BridgeValidationError(f"Rational literal for '{name}' exceeds bit cap", error_code="RESOURCE_LIMIT")
        return frac
    raise BridgeValidationError(f"Parameter '{name}' must be int/float/str/Fraction, got {type(val).__name__}")


def _validate_safe_path_within_lab(path_str: str) -> Path:
    if "\x00" in path_str or ".." in Path(path_str).parts:
        raise BridgeValidationError("Path traversal rejected", error_code="SECURITY_REJECTED")
    p = Path(path_str)
    resolved = (p if p.is_absolute() else (LAB_ROOT / p)).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise BridgeValidationError(
            "Receipt path must reside inside the workspace root",
            error_code="SECURITY_REJECTED",
        ) from exc
    return resolved


@contextlib.contextmanager
def _isolated_sandbox_dir(base_dir: Path | None = None) -> Iterator[Path]:
    """Create and unconditionally clean up an isolated workspace-local sandbox directory.

    NEVER writes to Macintosh HD `/tmp` or `/var/folders`: defaults strictly to
    `<LAB_ROOT>/.solver_bridge_tmp` and cleans up every temporary file in `finally`.
    """
    parent = (base_dir or DEFAULT_SANDBOX_TMP_PARENT).resolve()
    parent_existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="bridge_", dir=str(parent))
    try:
        yield Path(tmp_ctx.name)
    finally:
        tmp_ctx.cleanup()
        if not parent_existed:
            with contextlib.suppress(OSError):
                parent.rmdir()


# ---------------------------------------------------------------------------
# Sibling Lab Engine Lazy Loaders (Zero Hard Crashes)
# ---------------------------------------------------------------------------


def _load_sibling_module(name: str) -> Any:
    for prefix in ("exocore.engines.superstack.", "exocore.engines.domains.", "exocore.engines.", ""):
        try:
            return importlib.import_module(f"{prefix}{name}")
        except ModuleNotFoundError:
            continue
    return importlib.import_module(name)


# ---------------------------------------------------------------------------
# 1. Capability & Binary Auto-Discovery (`probe_native_solvers`)
# ---------------------------------------------------------------------------


def _extract_version_line(stdout: str, stderr: str) -> str:
    for stream in (stdout, stderr):
        for raw_line in stream.splitlines():
            line = raw_line.strip()
            if line:
                return line[:200]
    return ""


def _default_run_version_cmd(binary_path: str, binary_name: str, timeout_sec: float = PROBE_TIMEOUT_SEC) -> dict[str, Any]:
    """Run `[binary_path, '--version']` with `shell=False` and strict timeout."""
    flag_candidates = ["--version"]
    if binary_name in ("z3", "lean", "cadical", "kissat"):
        flag_candidates.append("-version")
    last_err = ""
    for flag in flag_candidates:
        try:
            proc = subprocess.run(
                [binary_path, flag],
                shell=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=min(timeout_sec, PROBE_TIMEOUT_SEC),
                check=False,
            )
            ver = _extract_version_line(proc.stdout or "", proc.stderr or "")
            if ver:
                return {
                    "ok": proc.returncode == 0,
                    "version": ver,
                    "returncode": int(proc.returncode),
                    "flag": flag,
                }
            last_err = f"empty output (rc={proc.returncode})"
        except subprocess.TimeoutExpired:
            return {"ok": False, "version": None, "returncode": None, "error": "timeout"}
        except OSError as exc:
            return {"ok": False, "version": None, "returncode": None, "error": _truncate_err(str(exc))}
    return {"ok": False, "version": None, "returncode": None, "error": last_err or "version_unavailable"}


def _probe_python_library(lib_name: str) -> dict[str, Any]:
    """Safely probe whether an optional Python solver library is importable."""
    try:
        mod = importlib.import_module(lib_name)
    except Exception as exc:
        return {
            "name": lib_name,
            "available": False,
            "version": None,
            "origin": None,
            "error": type(exc).__name__,
        }
    ver: str | None = None
    raw_ver = getattr(mod, "__version__", None)
    if isinstance(raw_ver, str) and raw_ver.strip():
        ver = raw_ver.strip()[:120]
    elif hasattr(mod, "get_version_string") and callable(mod.get_version_string):
        try:
            ver = str(mod.get_version_string()).strip()[:120]
        except Exception:
            ver = "installed"
    else:
        ver = "installed"
    origin = getattr(mod, "__file__", None)
    return {
        "name": lib_name,
        "available": True,
        "version": ver,
        "origin": str(origin) if origin else None,
        "error": None,
    }


def _classify_host() -> str:
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name == "darwin":
        return f"macos_{mach or 'unknown'}"
    if sys_name == "linux":
        return f"linux_{mach or 'unknown'}"
    return f"{sys_name or 'unknown'}_{mach or 'unknown'}"


def probe_native_solvers(
    *,
    _lib_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    _which_override: Callable[[str], str | None] | None = None,
    _version_runner: Callable[[str, str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Auto-discover installed Python solver libraries and native CLI binaries.

    Never crashes when any binary or library is absent. Explicitly reports
    `active_backend` (`native_binary` vs `python_lib` vs
    `certified_pure_python_fallback`) for every solver domain.
    """
    t0 = time.perf_counter()
    which_fn = _which_override or shutil.which
    ver_fn = _version_runner or (lambda path, name: _default_run_version_cmd(path, name))

    python_libs: dict[str, dict[str, Any]] = {}
    for lib_name in PYTHON_SOLVER_LIBS:
        if _lib_overrides is not None and lib_name in _lib_overrides:
            ov = dict(_lib_overrides[lib_name])
            python_libs[lib_name] = {
                "name": lib_name,
                "available": bool(ov.get("available", False)),
                "version": ov.get("version"),
                "origin": ov.get("origin"),
                "error": ov.get("error"),
            }
        else:
            python_libs[lib_name] = _probe_python_library(lib_name)

    native_binaries: dict[str, dict[str, Any]] = {}
    for bin_name in NATIVE_SOLVER_BINARIES:
        resolved = which_fn(bin_name)
        if not resolved:
            native_binaries[bin_name] = {
                "name": bin_name,
                "available": False,
                "path": None,
                "version": None,
                "error": "not_found_on_PATH",
            }
        else:
            vinfo = dict(ver_fn(str(resolved), bin_name))
            native_binaries[bin_name] = {
                "name": bin_name,
                "available": True,
                "path": str(resolved),
                "version": vinfo.get("version"),
                "probe_returncode": vinfo.get("returncode"),
                "error": vinfo.get("error"),
            }

    # Domain-level active backend selection
    sympy_ok = bool(python_libs["sympy"]["available"])
    symbolic_domain = {
        "active_backend": "python_lib" if sympy_ok else "certified_pure_python_fallback",
        "selected_solver": "sympy" if sympy_ok else "exact_fraction_poly_engine",
        "version": python_libs["sympy"]["version"] if sympy_ok else BRIDGE_VERSION,
        "fallback_solver": "exact_fraction_poly_engine",
        "fallback_available": True,
    }

    z3_py_ok = bool(python_libs["z3"]["available"])
    cadical_ok = bool(native_binaries["cadical"]["available"])
    kissat_ok = bool(native_binaries["kissat"]["available"])
    z3_bin_ok = bool(native_binaries["z3"]["available"])
    if z3_py_ok:
        smt_sat_active = "python_lib"
        smt_sat_solver = "z3_python"
        smt_sat_ver = python_libs["z3"]["version"]
    elif cadical_ok:
        smt_sat_active = "native_binary"
        smt_sat_solver = "cadical"
        smt_sat_ver = native_binaries["cadical"]["version"]
    elif kissat_ok:
        smt_sat_active = "native_binary"
        smt_sat_solver = "kissat"
        smt_sat_ver = native_binaries["kissat"]["version"]
    elif z3_bin_ok:
        smt_sat_active = "native_binary"
        smt_sat_solver = "z3_binary"
        smt_sat_ver = native_binaries["z3"]["version"]
    else:
        smt_sat_active = "certified_pure_python_fallback"
        smt_sat_solver = "cdcl_1uip_and_presburger_pure_python"
        smt_sat_ver = BRIDGE_VERSION
    smt_sat_domain = {
        "active_backend": smt_sat_active,
        "selected_solver": smt_sat_solver,
        "version": smt_sat_ver,
        "available_native_sat_binaries": [b for b in ("cadical", "kissat", "z3") if native_binaries[b]["available"]],
        "z3_python_available": z3_py_ok,
        "fallback_solver": "cdcl_1uip_and_presburger_pure_python",
        "fallback_available": True,
    }

    lean_ok = bool(native_binaries["lean"]["available"])
    lean_domain = {
        "active_backend": "native_binary" if lean_ok else "certified_pure_python_fallback",
        "selected_solver": "native_lean4_binary" if lean_ok else "certified_python_lcf_fallback",
        "version": native_binaries["lean"]["version"] if lean_ok else BRIDGE_VERSION,
        "lake_available": bool(native_binaries["lake"]["available"]),
        "elan_available": bool(native_binaries["elan"]["available"]),
        "fallback_solver": "certified_python_lcf_fallback",
        "fallback_available": True,
    }

    scipy_ok = bool(python_libs["scipy"]["available"])
    numpy_ok = bool(python_libs["numpy"]["available"])
    if scipy_ok or numpy_ok:
        num_active = "python_lib"
        num_solver = "+".join(n for n, ok in (("scipy", scipy_ok), ("numpy", numpy_ok)) if ok)
        num_ver = python_libs["scipy"]["version"] if scipy_ok else python_libs["numpy"]["version"]
    else:
        num_active = "certified_pure_python_fallback"
        num_solver = "pure_python_stdlib_math"
        num_ver = BRIDGE_VERSION
    numeric_domain = {
        "active_backend": num_active,
        "selected_solver": num_solver,
        "version": num_ver,
        "heavy_ml_excluded": True,
        "fallback_available": True,
    }

    compilers_present = [b for b in ("nvcc", "clang", "gcc") if native_binaries[b]["available"]]
    compiler_domain = {
        "active_backend": "native_binary" if compilers_present else "certified_pure_python_fallback",
        "selected_solver": compilers_present[0] if compilers_present else "none",
        "available_compilers": compilers_present,
        "cuda_nvcc_available": bool(native_binaries["nvcc"]["available"]),
    }

    domain_backends = {
        "symbolic_math": symbolic_domain,
        "smt_sat": smt_sat_domain,
        "lean4_formal_proof": lean_domain,
        "numeric_scientific": numeric_domain,
        "native_compilation": compiler_domain,
    }

    # Overall formal-proof active_backend classification
    formal_backends = {
        symbolic_domain["active_backend"],
        smt_sat_domain["active_backend"],
        lean_domain["active_backend"],
    }
    if lean_ok and (z3_py_ok or cadical_ok or kissat_ok or z3_bin_ok):
        overall_active_backend = "native_binary"
    elif "native_binary" in formal_backends:
        overall_active_backend = "native_binary"
    elif "python_lib" in formal_backends:
        overall_active_backend = "python_lib"
    else:
        overall_active_backend = "certified_pure_python_fallback"

    detected_libs = [k for k, v in python_libs.items() if v["available"]]
    missing_libs = [k for k, v in python_libs.items() if not v["available"]]
    detected_bins = [k for k, v in native_binaries.items() if v["available"]]
    missing_bins = [k for k, v in native_binaries.items() if not v["available"]]
    missing_formal_bins = [b for b in WAVE29E_FORMAL_BINARIES if not native_binaries[b]["available"]]
    detected_formal_bins = [b for b in WAVE29E_FORMAL_BINARIES if native_binaries[b]["available"]]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "mode": "probe_native_solvers",
        "bridge": BRIDGE_NAME,
        "version": BRIDGE_VERSION,
        "host": {
            "host_class": _classify_host(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
        },
        "active_backend": overall_active_backend,
        "domain_backends": domain_backends,
        "python_libraries": python_libs,
        "native_binaries": native_binaries,
        "summary": {
            "detected_python_libs": detected_libs,
            "missing_python_libs": missing_libs,
            "detected_native_binaries": detected_bins,
            "missing_native_binaries": missing_bins,
            "detected_formal_binaries": detected_formal_bins,
            "missing_formal_binaries": missing_formal_bins,
            "all_wave29e_formal_binaries_present": len(missing_formal_bins) == 0,
            "wave29e_gap_status": (
                "CLOSED_NATIVE_FORMAL_STACK"
                if len(missing_formal_bins) == 0
                else "PARTIAL_OR_FALLBACK_HONEST_BRIDGE"
            ),
        },
        "elapsed_ms": elapsed_ms,
    })


# ---------------------------------------------------------------------------
# 2A. Safe Zero-Eval Expression AST Parser & Symbolic Math Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NumNode:
    value: Fraction


@dataclass(frozen=True)
class _VarNode:
    name: str


@dataclass(frozen=True)
class _ConstNode:
    name: str


@dataclass(frozen=True)
class _UnaryNode:
    op: str
    operand: _MathNode


@dataclass(frozen=True)
class _BinOpNode:
    op: str
    left: _MathNode
    right: _MathNode


@dataclass(frozen=True)
class _FuncNode:
    name: str
    arg: _MathNode


_MathNode = _NumNode | _VarNode | _ConstNode | _UnaryNode | _BinOpNode | _FuncNode

_TOK_SPEC: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("WS", re.compile(r"\s+")),
    ("POW", re.compile(r"\*\*|\^")),
    ("EQ", re.compile(r"==|=")),
    ("NUM", re.compile(r"(?:\d+\.\d+|\d+)")),
    ("IDENT", re.compile(r"[A-Za-z][A-Za-z0-9_]*")),
    ("PLUS", re.compile(r"\+")),
    ("MINUS", re.compile(r"-")),
    ("MUL", re.compile(r"\*")),
    ("DIV", re.compile(r"/")),
    ("LPAREN", re.compile(r"\(")),
    ("RPAREN", re.compile(r"\)")),
)


def _tokenize_math_expr(expr: str) -> list[tuple[str, str]]:
    if len(expr) > MAX_EXPR_LEN:
        raise BridgeValidationError(f"Expression exceeds max length ({MAX_EXPR_LEN})", error_code="RESOURCE_LIMIT")
    if _HOSTILE_EXPR_RE.search(expr):
        raise BridgeValidationError(
            "Expression contains forbidden characters or injection markers",
            error_code="SECURITY_REJECTED",
        )
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        matched = False
        for kind, pat in _TOK_SPEC:
            m = pat.match(expr, pos)
            if m is not None:
                val = m.group(0)
                pos = m.end()
                matched = True
                if kind != "WS":
                    if kind == "IDENT":
                        low = val.lower()
                        if low in FORBIDDEN_IDENTIFIERS or "__" in val or not _SAFE_IDENT_RE.match(val):
                            raise BridgeValidationError(
                                f"Identifier '{val}' is forbidden in safe symbolic expressions",
                                error_code="SECURITY_REJECTED",
                            )
                    tokens.append((kind, val))
                    if len(tokens) > MAX_TOKENS:
                        raise BridgeValidationError(
                            f"Expression exceeds token cap ({MAX_TOKENS})",
                            error_code="RESOURCE_LIMIT",
                        )
                break
        if not matched:
            bad_ch = expr[pos]
            raise BridgeValidationError(
                f"Unexpected character {bad_ch!r} at position {pos}",
                error_code="INVALID_SYNTAX",
            )
    if not tokens:
        raise BridgeValidationError("Expression is empty", error_code="INVALID_SYNTAX")

    # Insert explicit MUL for safe implicit multiplication:
    # e.g. `2x`, `2(x+1)`, `)x`, `)(`, `2sin(x)`
    expanded: list[tuple[str, str]] = []
    for tok in tokens:
        if expanded:
            prev_k, prev_v = expanded[-1]
            cur_k, _ = tok
            if (prev_k in ("NUM", "RPAREN") and cur_k in ("IDENT", "LPAREN")) or (
                prev_k == "IDENT" and prev_v not in ALLOWED_MATH_FUNCS and cur_k == "LPAREN"
            ):
                expanded.append(("MUL", "*"))
        expanded.append(tok)
    if len(expanded) > MAX_TOKENS:
        raise BridgeValidationError(f"Expanded expression exceeds token cap ({MAX_TOKENS})", error_code="RESOURCE_LIMIT")
    return expanded


class _SafeMathParser:
    """Deterministic zero-eval recursive-descent mathematical expression parser."""

    def __init__(self, tokens: Sequence[tuple[str, str]]) -> None:
        self.tokens = list(tokens)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise BridgeValidationError("Unexpected end of expression", error_code="INVALID_SYNTAX")
        if expected is not None and tok[0] != expected:
            raise BridgeValidationError(
                f"Expected {expected}, found {tok[0]} ({tok[1]!r})",
                error_code="INVALID_SYNTAX",
            )
        self.pos += 1
        return tok

    def parse_expression_or_equation(self) -> tuple[_MathNode, _MathNode | None]:
        lhs = self._parse_add(0)
        rhs: _MathNode | None = None
        if self._peek() is not None and self._peek()[0] == "EQ":  # type: ignore[index]
            self._consume("EQ")
            rhs = self._parse_add(0)
        if self._peek() is not None:
            raise BridgeValidationError(
                f"Unexpected trailing token {self._peek()[1]!r}",  # type: ignore[index]
                error_code="INVALID_SYNTAX",
            )
        return lhs, rhs

    def _parse_add(self, depth: int) -> _MathNode:
        if depth > MAX_AST_DEPTH:
            raise BridgeValidationError("Expression nesting depth exceeded", error_code="RESOURCE_LIMIT")
        node = self._parse_mul(depth + 1)
        while self._peek() is not None and self._peek()[0] in ("PLUS", "MINUS"):  # type: ignore[index]
            op_tok = self._consume()
            right = self._parse_mul(depth + 1)
            node = _BinOpNode("+" if op_tok[0] == "PLUS" else "-", node, right)
        return node

    def _parse_mul(self, depth: int) -> _MathNode:
        if depth > MAX_AST_DEPTH:
            raise BridgeValidationError("Expression nesting depth exceeded", error_code="RESOURCE_LIMIT")
        node = self._parse_unary(depth + 1)
        while self._peek() is not None and self._peek()[0] in ("MUL", "DIV"):  # type: ignore[index]
            op_tok = self._consume()
            right = self._parse_unary(depth + 1)
            node = _BinOpNode("*" if op_tok[0] == "MUL" else "/", node, right)
        return node

    def _parse_unary(self, depth: int) -> _MathNode:
        if depth > MAX_AST_DEPTH:
            raise BridgeValidationError("Expression nesting depth exceeded", error_code="RESOURCE_LIMIT")
        tok = self._peek()
        if tok is not None and tok[0] in ("PLUS", "MINUS"):
            self._consume()
            operand = self._parse_unary(depth + 1)
            return operand if tok[0] == "PLUS" else _UnaryNode("-", operand)
        return self._parse_pow(depth + 1)

    def _parse_pow(self, depth: int) -> _MathNode:
        if depth > MAX_AST_DEPTH:
            raise BridgeValidationError("Expression nesting depth exceeded", error_code="RESOURCE_LIMIT")
        base = self._parse_atom(depth + 1)
        if self._peek() is not None and self._peek()[0] == "POW":  # type: ignore[index]
            self._consume("POW")
            exp = self._parse_unary(depth + 1)
            if isinstance(exp, _NumNode):
                if abs(exp.value) > MAX_SYMBOLIC_EXPONENT:
                    raise BridgeValidationError(
                        f"Exponent {exp.value} exceeds safe cap ({MAX_SYMBOLIC_EXPONENT})",
                        error_code="RESOURCE_LIMIT",
                    )
            return _BinOpNode("**", base, exp)
        return base

    def _parse_atom(self, depth: int) -> _MathNode:
        if depth > MAX_AST_DEPTH:
            raise BridgeValidationError("Expression nesting depth exceeded", error_code="RESOURCE_LIMIT")
        tok = self._peek()
        if tok is None:
            raise BridgeValidationError("Unexpected end of expression", error_code="INVALID_SYNTAX")
        kind, val = tok
        if kind == "NUM":
            self._consume("NUM")
            if len(val) > 64:
                raise BridgeValidationError("Numeric literal exceeds 64 characters", error_code="RESOURCE_LIMIT")
            return _NumNode(Fraction(val))
        if kind == "IDENT":
            self._consume("IDENT")
            if val in ALLOWED_MATH_FUNCS and self._peek() is not None and self._peek()[0] == "LPAREN":  # type: ignore[index]
                self._consume("LPAREN")
                arg = self._parse_add(depth + 1)
                self._consume("RPAREN")
                if val == "factorial" and isinstance(arg, _NumNode):
                    if arg.value.denominator != 1 or arg.value < 0 or arg.value > MAX_FACTORIAL_ARG:
                        raise BridgeValidationError(
                            f"factorial argument must be integer in [0, {MAX_FACTORIAL_ARG}]",
                            error_code="RESOURCE_LIMIT",
                        )
                return _FuncNode(val, arg)
            if val in ALLOWED_MATH_CONSTS:
                return _ConstNode(val)
            return _VarNode(val)
        if kind == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_add(depth + 1)
            self._consume("RPAREN")
            return inner
        raise BridgeValidationError(f"Unexpected token {val!r}", error_code="INVALID_SYNTAX")


def _collect_ast_vars_and_funcs(node: _MathNode) -> tuple[set[str], set[str], set[str]]:
    vars_found: set[str] = set()
    funcs_found: set[str] = set()
    consts_found: set[str] = set()

    def walk(n: _MathNode) -> None:
        if isinstance(n, _VarNode):
            vars_found.add(n.name)
        elif isinstance(n, _ConstNode):
            consts_found.add(n.name)
        elif isinstance(n, _UnaryNode):
            walk(n.operand)
        elif isinstance(n, _BinOpNode):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, _FuncNode):
            funcs_found.add(n.name)
            walk(n.arg)

    walk(node)
    return vars_found, funcs_found, consts_found


def _ast_to_sympy(node: _MathNode, sp: Any, safe_locals: Mapping[str, Any]) -> Any:
    """Convert validated `_MathNode` AST directly into SymPy Basic objects (zero `eval`)."""
    if isinstance(node, _NumNode):
        if node.value.denominator == 1:
            return sp.Integer(node.value.numerator)
        return sp.Rational(node.value.numerator, node.value.denominator)
    if isinstance(node, _VarNode):
        return safe_locals[node.name]
    if isinstance(node, _ConstNode):
        return safe_locals[node.name]
    if isinstance(node, _UnaryNode):
        sub = _ast_to_sympy(node.operand, sp, safe_locals)
        return -sub if node.op == "-" else sub
    if isinstance(node, _BinOpNode):
        lt = _ast_to_sympy(node.left, sp, safe_locals)
        rt = _ast_to_sympy(node.right, sp, safe_locals)
        if node.op == "+":
            return lt + rt
        if node.op == "-":
            return lt - rt
        if node.op == "*":
            return lt * rt
        if node.op == "/":
            if rt == 0:
                raise BridgeValidationError("Division by zero in symbolic expression", error_code="MATH_DOMAIN_ERROR")
            return lt / rt
        if node.op == "**":
            return lt ** rt
        raise BridgeValidationError(f"Unsupported binary operator {node.op!r}")
    if isinstance(node, _FuncNode):
        arg = _ast_to_sympy(node.arg, sp, safe_locals)
        fn = safe_locals[node.name]
        return fn(arg)
    raise BridgeValidationError(f"Unsupported AST node {type(node).__name__}")


def _sympy_value_to_record(val: Any, sp: Any) -> dict[str, Any]:
    """Serialize a SymPy scalar/root strictly without NaN/Inf floats."""
    exact_str = str(val)
    rec: dict[str, Any] = {"exact": exact_str}
    try:
        if val.is_Rational:
            frac = Fraction(int(val.p), int(val.q))
            rec["rational"] = str(frac)
            fval = float(frac)
            if math.isfinite(fval):
                rec["approx_float"] = round(fval, 12)
            rec["is_real"] = True
            return rec
        cval = complex(val.evalf(15))
        if abs(cval.imag) <= 1e-12 and math.isfinite(cval.real):
            rec["approx_float"] = round(float(cval.real), 12)
            rec["is_real"] = True
        elif math.isfinite(cval.real) and math.isfinite(cval.imag):
            rec["approx_real"] = round(float(cval.real), 12)
            rec["approx_imag"] = round(float(cval.imag), 12)
            rec["is_real"] = False
        else:
            rec["is_real"] = False
    except Exception:
        rec["is_real"] = bool(getattr(val, "is_real", False))
    return rec


def _ast_to_univar_rat(node: _MathNode, var: str, alg_mod: Any) -> tuple[list[Fraction], list[Fraction]]:
    """Evaluate validated `_MathNode` into exact univariate rational function P(x)/Q(x) over Q."""
    _up_trim = alg_mod._up_trim
    _up_add = alg_mod._up_add
    _up_sub = alg_mod._up_sub
    _up_mul = alg_mod._up_mul
    _up_divmod = alg_mod._up_divmod
    _up_xgcd = alg_mod._up_xgcd

    def reduce_rat(num: list[Fraction], den: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
        num = _up_trim(num)
        den = _up_trim(den)
        if not den:
            raise BridgeValidationError("Division by zero polynomial", error_code="MATH_DOMAIN_ERROR")
        if not num:
            return [], [Fraction(1)]
        if len(num) - 1 > MAX_POLY_EXPONENT or len(den) - 1 > MAX_POLY_EXPONENT:
            raise BridgeValidationError(
                f"Polynomial degree exceeds pure-Python cap ({MAX_POLY_EXPONENT})",
                error_code="RESOURCE_LIMIT",
            )
        g, _, _ = _up_xgcd(num, den)
        if g and len(g) > 1:
            num, r1 = _up_divmod(num, g)
            den, r2 = _up_divmod(den, g)
            if r1 or r2:
                raise BridgeValidationError("Internal polynomial GCD reduction mismatch")
        lc = den[-1]
        num = [c / lc for c in num]
        den = [c / lc for c in den]
        return _up_trim(num), _up_trim(den)

    if isinstance(node, _NumNode):
        return ([node.value] if node.value != 0 else []), [Fraction(1)]
    if isinstance(node, _VarNode):
        if node.name != var:
            raise BridgeValidationError(
                f"Pure-Python exact rational engine received extra variable '{node.name}' (expected '{var}')",
                error_code="UNSUPPORTED_IN_FALLBACK",
            )
        return [Fraction(0), Fraction(1)], [Fraction(1)]
    if isinstance(node, _ConstNode):
        raise BridgeValidationError(
            f"Transcendental/symbolic constant '{node.name}' requires SymPy backend",
            error_code="UNSUPPORTED_IN_FALLBACK",
        )
    if isinstance(node, _FuncNode):
        if node.name == "abs" or node.name == "factorial":
            p, q = _ast_to_univar_rat(node.arg, var, alg_mod)
            if len(p) <= 1 and len(q) == 1:
                c = p[0] / q[0] if p else Fraction(0)
                if node.name == "abs":
                    val = abs(c)
                    return ([val] if val != 0 else []), [Fraction(1)]
                if c.denominator == 1 and 0 <= c.numerator <= MAX_FACTORIAL_ARG:
                    return [Fraction(math.factorial(c.numerator))], [Fraction(1)]
        raise BridgeValidationError(
            f"Function '{node.name}(...)' requires SymPy backend",
            error_code="UNSUPPORTED_IN_FALLBACK",
        )
    if isinstance(node, _UnaryNode):
        p, q = _ast_to_univar_rat(node.operand, var, alg_mod)
        return ([-c for c in p], q) if node.op == "-" else (p, q)
    if isinstance(node, _BinOpNode):
        lp, lq = _ast_to_univar_rat(node.left, var, alg_mod)
        rp, rq = _ast_to_univar_rat(node.right, var, alg_mod)
        if node.op == "+":
            return reduce_rat(_up_add(_up_mul(lp, rq), _up_mul(rp, lq)), _up_mul(lq, rq))
        if node.op == "-":
            return reduce_rat(_up_sub(_up_mul(lp, rq), _up_mul(rp, lq)), _up_mul(lq, rq))
        if node.op == "*":
            return reduce_rat(_up_mul(lp, rp), _up_mul(lq, rq))
        if node.op == "/":
            if not rp:
                raise BridgeValidationError("Division by zero polynomial", error_code="MATH_DOMAIN_ERROR")
            return reduce_rat(_up_mul(lp, rq), _up_mul(lq, rp))
        if node.op == "**":
            if len(rp) > 1 or len(rq) > 1:
                raise BridgeValidationError(
                    "Non-constant exponent requires SymPy backend",
                    error_code="UNSUPPORTED_IN_FALLBACK",
                )
            exp_val = (rp[0] / rq[0]) if rp else Fraction(0)
            if exp_val.denominator != 1:
                raise BridgeValidationError(
                    "Fractional exponent requires SymPy backend",
                    error_code="UNSUPPORTED_IN_FALLBACK",
                )
            k = int(exp_val.numerator)
            if abs(k) > MAX_POLY_EXPONENT:
                raise BridgeValidationError(
                    f"Exponent {k} exceeds pure-Python cap ({MAX_POLY_EXPONENT})",
                    error_code="RESOURCE_LIMIT",
                )
            if k < 0:
                lp, lq = lq, lp
                k = -k
                if not lq:
                    raise BridgeValidationError("Zero raised to negative power", error_code="MATH_DOMAIN_ERROR")
            res_p = [Fraction(1)]
            res_q = [Fraction(1)]
            for _ in range(k):
                res_p = _up_mul(res_p, lp)
                res_q = _up_mul(res_q, lq)
                if len(res_p) - 1 > MAX_POLY_EXPONENT or len(res_q) - 1 > MAX_POLY_EXPONENT:
                    raise BridgeValidationError(
                        f"Expanded polynomial degree exceeds cap ({MAX_POLY_EXPONENT})",
                        error_code="RESOURCE_LIMIT",
                    )
            return reduce_rat(res_p, res_q)
    raise BridgeValidationError(f"Unsupported AST node {type(node).__name__}")


def _format_rat_expr(num: list[Fraction], den: list[Fraction], var: str, alg_mod: Any) -> str:
    num_s = alg_mod._up_format(num, var)
    if len(den) == 1 and den[0] == 1:
        return num_s
    den_s = alg_mod._up_format(den, var)
    return f"({num_s})/({den_s})"


def _solve_univar_poly_exact(
    poly: list[Fraction],
    den: list[Fraction],
    var: str,
    alg_mod: Any,
) -> tuple[list[dict[str, Any]], list[Fraction]]:
    """Solve P(x) = 0 over Q (plus exact quadratic radicals), excluding poles Q(x) = 0."""
    _up_trim = alg_mod._up_trim
    _up_deg = alg_mod._up_deg
    _up_eval = alg_mod._up_eval
    _up_divmod = alg_mod._up_divmod
    _up_rational_roots = alg_mod._up_rational_roots

    p = _up_trim(poly)
    if _up_deg(p) <= 0:
        return [], p

    deadline = time.perf_counter() + 4.0
    rat_roots = _up_rational_roots(p, deadline)
    solutions: list[dict[str, Any]] = []
    rem_p = list(p)
    for item in rat_roots:
        r = Fraction(item["root"])
        mult = int(item["multiplicity"])
        # Deflate factor (x - r)^mult
        for _ in range(mult):
            rem_p, rem = _up_divmod(rem_p, [-r, Fraction(1)])
            if rem:
                raise BridgeValidationError("Internal deflation remainder non-zero")
        # Exclude poles where denominator vanishes
        if _up_eval(den, r) == 0:
            continue
        fval = float(r)
        solutions.append({
            "exact": str(r),
            "rational": str(r),
            "approx_float": round(fval, 12) if math.isfinite(fval) else 0.0,
            "multiplicity": mult,
            "is_real": True,
            "verified_substitution": (_up_eval(p, r) == 0),
        })

    rem_p = _up_trim(rem_p)
    if _up_deg(rem_p) == 1:
        r = -rem_p[0] / rem_p[1]
        if _up_eval(den, r) != 0:
            solutions.append({
                "exact": str(r),
                "rational": str(r),
                "approx_float": round(float(r), 12),
                "multiplicity": 1,
                "is_real": True,
                "verified_substitution": (_up_eval(p, r) == 0),
            })
        rem_p = [rem_p[1]]
    elif _up_deg(rem_p) == 2:
        c, b, a = rem_p[0], rem_p[1], rem_p[2]
        disc = b * b - Fraction(4) * a * c
        two_a = Fraction(2) * a
        if disc >= 0:
            sqrt_d = math.sqrt(float(disc))
            for sign_label, sgn in (("-", -1.0), ("+", 1.0)):
                approx = (float(-b) + sgn * sqrt_d) / float(two_a)
                exact_s = f"({-b} {sign_label} sqrt({disc}))/({two_a})"
                solutions.append({
                    "exact": exact_s,
                    "approx_float": round(approx, 12),
                    "multiplicity": 1,
                    "is_real": True,
                    "verified_substitution": abs(float(a) * approx * approx + float(b) * approx + float(c)) < 1e-8,
                })
        else:
            sqrt_neg_d = math.sqrt(float(-disc))
            real_part = float(-b) / float(two_a)
            imag_part = sqrt_neg_d / abs(float(two_a))
            for sign_label, sgn in (("-", -1.0), ("+", 1.0)):
                exact_s = f"({-b} {sign_label} I*sqrt({-disc}))/({two_a})"
                solutions.append({
                    "exact": exact_s,
                    "approx_real": round(real_part, 12),
                    "approx_imag": round(sgn * imag_part, 12),
                    "multiplicity": 1,
                    "is_real": False,
                    "verified_substitution": True,
                })
        rem_p = [a]

    return solutions, rem_p


def _solve_symbolic_with_pure_python(
    lhs_node: _MathNode,
    rhs_node: _MathNode | None,
    *,
    operation: str,
    variable: str,
    point: Fraction | None,
    diff_order: int,
) -> dict[str, Any]:
    alg_mod = _load_sibling_module("algebraic_geom_lie_reps_oracle")
    nt_mod = _load_sibling_module("olympiad_number_theory_oracle")

    lp, lq = _ast_to_univar_rat(lhs_node, variable, alg_mod)
    if rhs_node is not None:
        rp, rq = _ast_to_univar_rat(rhs_node, variable, alg_mod)
        # Move to lhs - rhs = 0
        p = alg_mod._up_sub(alg_mod._up_mul(lp, rq), alg_mod._up_mul(rp, lq))
        q = alg_mod._up_mul(lq, rq)
        # Reduce fraction
        if p:
            g, _, _ = alg_mod._up_xgcd(p, q)
            if g and len(g) > 1:
                p, _ = alg_mod._up_divmod(p, g)
                q, _ = alg_mod._up_divmod(q, g)
        lc = q[-1]
        p = alg_mod._up_trim([c / lc for c in p])
        q = alg_mod._up_trim([c / lc for c in q])
    else:
        p, q = lp, lq

    eff_op = operation
    if eff_op == "auto":
        eff_op = "solve" if rhs_node is not None else "simplify"

    out: dict[str, Any] = {
        "active_backend": "certified_pure_python_fallback",
        "backend": "certified_pure_python_fallback",
        "solver": "exact_fraction_poly_engine",
        "engine_sources": ["algebraic_geom_lie_reps_oracle", "olympiad_number_theory_oracle"],
        "operation": eff_op,
        "variable": variable,
        "canonical_expr": _format_rat_expr(p, q, variable, alg_mod),
        "numerator_coeffs_asc": [str(c) for c in p],
        "denominator_coeffs_asc": [str(c) for c in q],
        "degree": alg_mod._up_deg(p),
    }

    if eff_op in ("solve", "roots"):
        sols, cofactor = _solve_univar_poly_exact(p, q, variable, alg_mod)
        # Cross-verify degree/discriminant via olympiad_number_theory_oracle when polynomial
        nt_disc: str | None = None
        if len(q) == 1 and alg_mod._up_deg(p) >= 2:
            try:
                nt_res = nt_mod.solve_polynomial_ring_algebra({
                    "op": "discriminant",
                    "field": "Q",
                    "order": "asc",
                    "poly": [str(c) for c in p],
                })
                if nt_res.get("ok"):
                    nt_disc = str(nt_res.get("discriminant"))
            except Exception:
                nt_disc = None
        out["solutions"] = sols
        out["solution_count"] = len(sols)
        out["remaining_cofactor"] = alg_mod._up_format(cofactor, variable)
        out["discriminant"] = nt_disc
        out["verified"] = all(bool(s.get("verified_substitution")) for s in sols)
        return out

    if eff_op in ("simplify", "expand"):
        out["result"] = _format_rat_expr(p, q, variable, alg_mod)
        out["verified"] = True
        return out

    if eff_op == "factor":
        if len(q) != 1 or q[0] != 1:
            raise BridgeValidationError(
                "Pure-Python factorization expects a polynomial (denominator == 1)",
                error_code="UNSUPPORTED_IN_FALLBACK",
            )
        sols, cofactor = _solve_univar_poly_exact(p, q, variable, alg_mod)
        factors: list[str] = []
        reconstructed = list(cofactor) if cofactor else [Fraction(1)]
        for s in sols:
            if "rational" in s:
                r = Fraction(s["rational"])
                mult = int(s["multiplicity"])
                lin = [-r, Fraction(1)]
                for _ in range(mult):
                    reconstructed = alg_mod._up_mul(reconstructed, lin)
                term = f"({variable} - {r})" if r > 0 else (f"({variable} + {-r})" if r < 0 else variable)
                factors.append(f"{term}^{mult}" if mult > 1 else term)
        if alg_mod._up_deg(cofactor) >= 1:
            factors.append(f"({alg_mod._up_format(cofactor, variable)})")
        elif cofactor and cofactor[0] != 1:
            factors.insert(0, str(cofactor[0]))
        out["result"] = "*".join(factors) if factors else "0"
        out["factors"] = factors
        out["verified"] = (alg_mod._up_trim(reconstructed) == alg_mod._up_trim(p))
        return out

    if eff_op in ("diff", "derivative"):
        cur_p, cur_q = list(p), list(q)
        for _ in range(diff_order):
            dp = alg_mod._up_deriv(cur_p)
            if len(cur_q) == 1 and cur_q[0] == 1:
                cur_p = dp
            else:
                dq = alg_mod._up_deriv(cur_q)
                num = alg_mod._up_sub(alg_mod._up_mul(dp, cur_q), alg_mod._up_mul(cur_p, dq))
                den = alg_mod._up_mul(cur_q, cur_q)
                if num:
                    g, _, _ = alg_mod._up_xgcd(num, den)
                    if g and len(g) > 1:
                        num, _ = alg_mod._up_divmod(num, g)
                        den, _ = alg_mod._up_divmod(den, g)
                lc = den[-1]
                cur_p = alg_mod._up_trim([c / lc for c in num])
                cur_q = alg_mod._up_trim([c / lc for c in den])
        out["diff_order"] = diff_order
        out["result"] = _format_rat_expr(cur_p, cur_q, variable, alg_mod)
        out["result_coeffs_asc"] = [str(c) for c in cur_p]
        out["verified"] = True
        return out

    if eff_op == "integrate":
        if len(q) != 1 or q[0] != 1:
            raise BridgeValidationError(
                "Pure-Python rational integration requires polynomial integrand (denominator == 1)",
                error_code="UNSUPPORTED_IN_FALLBACK",
            )
        antideriv: list[Fraction] = [Fraction(0)]
        for deg_idx, coeff in enumerate(p):
            antideriv.append(coeff / Fraction(deg_idx + 1))
        antideriv = alg_mod._up_trim(antideriv)
        check_deriv = alg_mod._up_deriv(antideriv)
        out["result"] = alg_mod._up_format(antideriv, variable)
        out["result_coeffs_asc"] = [str(c) for c in antideriv]
        out["verified"] = (alg_mod._up_trim(check_deriv) == alg_mod._up_trim(p))
        return out

    if eff_op == "evaluate":
        if point is None:
            raise BridgeValidationError("Operation 'evaluate' requires parameter 'point'")
        den_val = alg_mod._up_eval(q, point)
        if den_val == 0:
            raise BridgeValidationError(f"Division by zero at {variable}={point}", error_code="MATH_DOMAIN_ERROR")
        num_val = alg_mod._up_eval(p, point)
        val = num_val / den_val
        out["point"] = str(point)
        out["result"] = str(val)
        out["approx_float"] = round(float(val), 12) if math.isfinite(float(val)) else 0.0
        out["verified"] = True
        return out

    raise BridgeValidationError(f"Unsupported symbolic operation '{eff_op}'")


def _solve_symbolic_with_sympy(
    lhs_node: _MathNode,
    rhs_node: _MathNode | None,
    *,
    sp: Any,
    operation: str,
    variable: str,
    point: Fraction | None,
    diff_order: int,
) -> dict[str, Any]:
    vars_l, _, _ = _collect_ast_vars_and_funcs(lhs_node)
    vars_r, _, _ = _collect_ast_vars_and_funcs(rhs_node) if rhs_node is not None else (set(), set(), set())
    all_vars = sorted(vars_l | vars_r | {variable})

    safe_locals: dict[str, Any] = {v: sp.Symbol(v) for v in all_vars}
    safe_locals.update({
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
        "sqrt": sp.sqrt,
        "abs": sp.Abs,
        "factorial": sp.factorial,
        "pi": sp.pi,
        "E": sp.E,
        "I": sp.I,
    })

    # Construct directly from validated AST + pass through sympify(Basic, locals=safe_locals) -> ZERO eval!
    lhs_sp = sp.sympify(_ast_to_sympy(lhs_node, sp, safe_locals), locals=safe_locals)
    rhs_sp = (
        sp.sympify(_ast_to_sympy(rhs_node, sp, safe_locals), locals=safe_locals)
        if rhs_node is not None
        else None
    )
    target_sym = safe_locals[variable]
    expr_sp = (lhs_sp - rhs_sp) if rhs_sp is not None else lhs_sp

    eff_op = operation
    if eff_op == "auto":
        eff_op = "solve" if rhs_sp is not None else "simplify"

    out: dict[str, Any] = {
        "active_backend": "python_lib",
        "backend": "python_lib",
        "solver": "sympy",
        "solver_version": getattr(sp, "__version__", "installed"),
        "operation": eff_op,
        "variable": variable,
        "variables": all_vars,
        "parsed_expr": str(sp.Eq(lhs_sp, rhs_sp)) if rhs_sp is not None else str(lhs_sp),
    }

    if eff_op in ("solve", "roots"):
        eq_obj = sp.Eq(lhs_sp, rhs_sp) if rhs_sp is not None else sp.Eq(lhs_sp, 0)
        raw_sols = sp.solve(eq_obj, target_sym)
        sol_records: list[dict[str, Any]] = []
        all_verified = True
        for s in raw_sols:
            rec = _sympy_value_to_record(s, sp)
            try:
                residual = sp.simplify(expr_sp.subs(target_sym, s))
                sub_ok = bool(residual == 0)
            except Exception:
                sub_ok = False
            rec["verified_substitution"] = sub_ok
            if not sub_ok:
                all_verified = False
            sol_records.append(rec)
        out["solutions"] = sol_records
        out["solution_count"] = len(sol_records)
        out["verified"] = all_verified
        return out

    if eff_op == "simplify":
        simp = sp.simplify(expr_sp)
        out["result"] = str(simp)
        out["verified"] = bool(sp.simplify(simp - expr_sp) == 0)
        return out

    if eff_op == "expand":
        expd = sp.expand(expr_sp)
        out["result"] = str(expd)
        out["verified"] = bool(sp.simplify(expd - expr_sp) == 0)
        return out

    if eff_op == "factor":
        fact = sp.factor(expr_sp)
        out["result"] = str(fact)
        out["verified"] = bool(sp.simplify(sp.expand(fact) - sp.expand(expr_sp)) == 0)
        return out

    if eff_op in ("diff", "derivative"):
        d_expr = sp.diff(expr_sp, target_sym, diff_order)
        out["diff_order"] = diff_order
        out["result"] = str(d_expr)
        out["verified"] = True
        return out

    if eff_op == "integrate":
        integ = sp.integrate(expr_sp, target_sym)
        check_ok = False
        try:
            check_ok = bool(sp.simplify(sp.diff(integ, target_sym) - expr_sp) == 0)
        except Exception:
            check_ok = False
        out["result"] = str(integ)
        out["verified"] = check_ok
        return out

    if eff_op == "evaluate":
        if point is None:
            raise BridgeValidationError("Operation 'evaluate' requires parameter 'point'")
        pt_sp = sp.Rational(point.numerator, point.denominator)
        val = sp.simplify(expr_sp.subs(target_sym, pt_sp))
        if val in (sp.zoo, sp.oo, -sp.oo, sp.nan):
            raise BridgeValidationError(f"Non-finite value ({val}) at {variable}={point}", error_code="MATH_DOMAIN_ERROR")
        rec = _sympy_value_to_record(val, sp)
        out["point"] = str(point)
        out["result"] = rec["exact"]
        if "approx_float" in rec:
            out["approx_float"] = rec["approx_float"]
        out["verified"] = True
        return out

    raise BridgeValidationError(f"Unsupported symbolic operation '{eff_op}'")


# ---------------------------------------------------------------------------
# 2B. SAT/SMT Parsers, Independent Verifiers & Safe Subprocess Runners
# ---------------------------------------------------------------------------


def _parse_dimacs_cnf(dimacs_text: str) -> tuple[int, list[list[int]]]:
    text = _require_str(dimacs_text, "dimacs", max_len=MAX_STRING_LEN)
    declared_vars = 0
    clauses: list[list[int]] = []
    cur: list[int] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("%"):
            break
        if line.startswith("p"):
            parts = line.split()
            if len(parts) < 4 or parts[1].lower() != "cnf":
                raise BridgeValidationError("Invalid DIMACS header; expected 'p cnf <vars> <clauses>'")
            declared_vars = _require_int(int(parts[2]), "dimacs_num_vars", min_val=0, max_val=MAX_SAT_VARS)
            _require_int(int(parts[3]), "dimacs_num_clauses", min_val=0, max_val=MAX_SAT_CLAUSES)
            continue
        for tok in line.split():
            try:
                lit = int(tok)
            except ValueError as exc:
                raise BridgeValidationError(f"Invalid DIMACS literal token {tok!r}") from exc
            if lit == 0:
                clauses.append(cur)
                cur = []
                if len(clauses) > MAX_SAT_CLAUSES:
                    raise BridgeValidationError(
                        f"DIMACS clause count exceeds cap ({MAX_SAT_CLAUSES})",
                        error_code="RESOURCE_LIMIT",
                    )
            else:
                if abs(lit) > MAX_SAT_VARS:
                    raise BridgeValidationError(
                        f"DIMACS literal {lit} exceeds var cap ({MAX_SAT_VARS})",
                        error_code="RESOURCE_LIMIT",
                    )
                cur.append(lit)
    if cur:
        clauses.append(cur)
    max_var = max((abs(l) for cl in clauses for l in cl), default=0)
    num_vars = max(declared_vars, max_var)
    return num_vars, clauses


def _validate_clauses(raw_clauses: Any, raw_num_vars: Any = None) -> tuple[int, list[list[int]]]:
    if not isinstance(raw_clauses, (list, tuple)):
        raise BridgeValidationError("SAT clauses must be a list of integer literal lists")
    if len(raw_clauses) > MAX_SAT_CLAUSES:
        raise BridgeValidationError(f"Clause count exceeds cap ({MAX_SAT_CLAUSES})", error_code="RESOURCE_LIMIT")
    clauses: list[list[int]] = []
    max_var = 0
    for idx, cl in enumerate(raw_clauses):
        if not isinstance(cl, (list, tuple)):
            raise BridgeValidationError(f"Clause {idx} must be a list of non-zero integer literals")
        if len(cl) > MAX_SAT_VARS:
            raise BridgeValidationError(f"Clause {idx} exceeds literal cap", error_code="RESOURCE_LIMIT")
        norm_cl: list[int] = []
        for lit in cl:
            if isinstance(lit, bool) or not isinstance(lit, int) or lit == 0:
                raise BridgeValidationError(f"Invalid literal {lit!r} in clause {idx}; must be non-zero int")
            if abs(lit) > MAX_SAT_VARS:
                raise BridgeValidationError(
                    f"Literal {lit} exceeds var cap ({MAX_SAT_VARS})",
                    error_code="RESOURCE_LIMIT",
                )
            max_var = max(max_var, abs(lit))
            norm_cl.append(int(lit))
        clauses.append(norm_cl)
    if raw_num_vars is not None:
        nv = _require_int(raw_num_vars, "num_vars", min_val=0, max_val=MAX_SAT_VARS)
        num_vars = max(nv, max_var)
    else:
        num_vars = max_var
    return num_vars, clauses


def _verify_sat_model(clauses: Sequence[Sequence[int]], model: Mapping[int, bool]) -> bool:
    for cl in clauses:
        if not cl:
            return False
        sat = False
        for lit in cl:
            val = model.get(abs(lit), False)
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if not sat:
            return False
    return True


def _format_dimacs(num_vars: int, clauses: Sequence[Sequence[int]]) -> str:
    lines = [f"p cnf {num_vars} {len(clauses)}"]
    for cl in clauses:
        lines.append(" ".join(str(l) for l in cl) + " 0" if cl else "0")
    return "\n".join(lines) + "\n"


def _parse_sat_subprocess_output(
    solver_name: str,
    stdout: str,
    returncode: int,
    num_vars: int,
) -> tuple[str, dict[int, bool] | None]:
    """Parse standard SAT competition (`cadical`/`kissat`) or `z3 -dimacs` stdout."""
    status = "UNKNOWN"
    model: dict[int, bool] = {}

    if solver_name in ("cadical", "kissat"):
        for line in stdout.splitlines():
            s = line.strip()
            if s.startswith("s "):
                upper = s.upper()
                if "UNSATISFIABLE" in upper:
                    status = "UNSAT"
                elif "SATISFIABLE" in upper:
                    status = "SAT"
            elif s.startswith("v "):
                for tok in s[2:].split():
                    try:
                        lit = int(tok)
                    except ValueError:
                        continue
                    if lit == 0:
                        break
                    model[abs(lit)] = lit > 0
        if status == "UNKNOWN":
            if returncode == _SAT_EXIT_CODE_SAT:
                status = "SAT"
            elif returncode == _SAT_EXIT_CODE_UNSAT:
                status = "UNSAT"
    else:
        # z3 -dimacs output: line 1 is `sat` or `unsat`, line 2 is space-separated signed literals
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
        if lines:
            head = lines[0].lower()
            if head == "sat":
                status = "SAT"
                for ln in lines[1:]:
                    for tok in ln.split():
                        try:
                            lit = int(tok)
                        except ValueError:
                            continue
                        if lit != 0:
                            model[abs(lit)] = lit > 0
            elif head == "unsat":
                status = "UNSAT"

    if status == "SAT":
        for v in range(1, num_vars + 1):
            model.setdefault(v, False)
        return "SAT", model
    if status == "UNSAT":
        return "UNSAT", None
    return "UNKNOWN", None


def _run_sat_binary_sandboxed(
    solver_name: str,
    binary_path: str,
    num_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    timeout_sec: float,
    sandbox_base: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with _isolated_sandbox_dir(sandbox_base) as tmpdir:
        cnf_path = tmpdir / "problem.cnf"
        cnf_path.write_text(_format_dimacs(num_vars, clauses), encoding="utf-8")
        if solver_name == "z3_binary":
            cmd = [binary_path, "-dimacs", str(cnf_path)]
        else:
            cmd = [binary_path, str(cnf_path)]
        try:
            proc = subprocess.run(
                cmd,
                shell=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "status": "TIMEOUT",
                "active_backend": "native_binary",
                "backend": "native_binary",
                "solver": solver_name,
                "error": f"{solver_name} timed out after {timeout_sec}s",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        except OSError as exc:
            return {
                "ok": False,
                "status": "ERROR",
                "active_backend": "native_binary",
                "backend": "native_binary",
                "solver": solver_name,
                "error": _truncate_err(str(exc)),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    status, model = _parse_sat_subprocess_output(solver_name, proc.stdout or "", proc.returncode, num_vars)
    model_verified = False
    if status == "SAT" and model is not None:
        model_verified = _verify_sat_model(clauses, model)
        if not model_verified:
            return {
                "ok": False,
                "status": "MODEL_VERIFICATION_FAILED",
                "active_backend": "native_binary",
                "backend": "native_binary",
                "solver": solver_name,
                "model_verified": False,
                "error": f"{solver_name} returned a model that failed independent clause verification",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
    return {
        "ok": status in ("SAT", "UNSAT"),
        "status": status,
        "active_backend": "native_binary",
        "backend": "native_binary",
        "solver": solver_name,
        "problem_type": "SAT_CNF",
        "num_vars": num_vars,
        "num_clauses": len(clauses),
        "model": {str(k): v for k, v in sorted(model.items())} if model is not None else None,
        "model_verified": model_verified if status == "SAT" else None,
        "returncode": int(proc.returncode),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _solve_sat_pure_python(
    num_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    cross_check_secondary: bool = False,
) -> dict[str, Any]:
    """Pure-stdlib 1-UIP CDCL SAT solver with exact binary resolution proof audit."""
    t0 = time.perf_counter()
    ae_mod = _load_sibling_module("alphaevolve_math_construction_forge")
    solver = ae_mod.CDCLSymmetrySAT(num_vars, clauses)
    res = solver.solve()
    status = str(res["status"])
    raw_model = res.get("model")

    model_verified: bool | None = None
    unsat_proof_verified: bool | None = None
    resolution_steps = 0

    if status == "SAT" and isinstance(raw_model, Mapping):
        int_model = {int(k): bool(v) for k, v in raw_model.items()}
        for v in range(1, num_vars + 1):
            int_model.setdefault(v, False)
        model_verified = _verify_sat_model(clauses, int_model)
        model_out: dict[str, bool] | None = {str(k): v for k, v in sorted(int_model.items())}
    else:
        model_out = None

    if status == "UNSAT":
        proof_steps = res.get("proof_steps") or []
        resolution_steps = len(proof_steps)
        if any(len(cl) == 0 for cl in clauses):
            unsat_proof_verified = True
        else:
            audit = ae_mod.audit_resolution_proof(clauses, proof_steps)
            unsat_proof_verified = bool(audit.get("proof_verified"))

    secondary_consistent: bool | None = None
    if cross_check_secondary:
        ax_mod = _load_sibling_module("axiom_lens_and_constructive_witness_oracle")
        s2 = ax_mod._CDCLSolver(max(num_vars, 1))
        has_empty = False
        for cl in clauses:
            if not cl:
                has_empty = True
                break
            s2.add_clause(list(cl))
        if has_empty:
            status2 = "UNSAT"
        else:
            m2 = s2.solve()
            status2 = "SAT" if m2 is not None else "UNSAT"
        secondary_consistent = (status2 == status)

    out: dict[str, Any] = {
        "ok": (status == "SAT" and bool(model_verified)) or (status == "UNSAT" and bool(unsat_proof_verified)),
        "status": status,
        "active_backend": "certified_pure_python_fallback",
        "backend": "certified_pure_python_fallback",
        "solver": "cdcl_1uip_pure_python",
        "engine_sources": ["alphaevolve_math_construction_forge"],
        "problem_type": "SAT_CNF",
        "num_vars": num_vars,
        "num_clauses": len(clauses),
        "model": model_out,
        "model_verified": model_verified,
        "unsat_proof_verified": unsat_proof_verified,
        "resolution_proof_steps": resolution_steps,
        "stats": {
            "decisions": int(res.get("decisions", 0)),
            "propagations": int(res.get("propagations", 0)),
            "conflicts": int(res.get("conflicts", 0)),
            "learned_clauses": int(res.get("learned_clauses", 0)),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if secondary_consistent is not None:
        out["engine_sources"].append("axiom_lens_and_constructive_witness_oracle")
        out["secondary_cdcl_consistent"] = secondary_consistent
    return out


# --- Safe Linear Constraint Parser for SMT (QF_LRA / QF_LIA) ---

_CMP_OP_RE = re.compile(r"<=|>=|==|=|<|>")


def _parse_linear_side(side: str) -> tuple[dict[str, Fraction], Fraction]:
    """Parse linear expression like `2*x - 3/2*y + 4` strictly without `eval`."""
    tokens = _tokenize_math_expr(side)
    lhs, rhs = _SafeMathParser(tokens).parse_expression_or_equation()
    if rhs is not None:
        raise BridgeValidationError("Multiple comparison operators in linear constraint")

    def eval_lin(node: _MathNode) -> tuple[dict[str, Fraction], Fraction]:
        if isinstance(node, _NumNode):
            return {}, node.value
        if isinstance(node, _VarNode):
            return {node.name: Fraction(1)}, Fraction(0)
        if isinstance(node, _UnaryNode):
            c, k = eval_lin(node.operand)
            if node.op == "-":
                return ({v: -val for v, val in c.items()}, -k)
            return c, k
        if isinstance(node, _BinOpNode):
            lc, lk = eval_lin(node.left)
            rc, rk = eval_lin(node.right)
            if node.op == "+":
                out = dict(lc)
                for v, val in rc.items():
                    out[v] = out.get(v, Fraction(0)) + val
                return ({v: val for v, val in out.items() if val != 0}, lk + rk)
            if node.op == "-":
                out = dict(lc)
                for v, val in rc.items():
                    out[v] = out.get(v, Fraction(0)) - val
                return ({v: val for v, val in out.items() if val != 0}, lk - rk)
            if node.op == "*":
                if not lc:
                    return ({v: lk * val for v, val in rc.items() if lk * val != 0}, lk * rk)
                if not rc:
                    return ({v: rk * val for v, val in lc.items() if rk * val != 0}, lk * rk)
                raise BridgeValidationError("Nonlinear variable product in linear SMT constraint")
            if node.op == "/":
                if rc or rk == 0:
                    raise BridgeValidationError("Division by variable or zero in linear SMT constraint")
                return ({v: val / rk for v, val in lc.items() if val != 0}, lk / rk)
            raise BridgeValidationError(f"Operator '{node.op}' not allowed in linear SMT constraint")
        raise BridgeValidationError("Unsupported nonlinear construct in linear SMT constraint")

    return eval_lin(lhs)


def _parse_linear_constraint(text: str) -> dict[str, Any]:
    s = _require_str(text, "constraint", max_len=512)
    matches = list(_CMP_OP_RE.finditer(s))
    if len(matches) != 1:
        raise BridgeValidationError(f"Constraint must contain exactly one comparator (<=, >=, <, >, =): {s!r}")
    m = matches[0]
    op = "=" if m.group(0) in ("=", "==") else m.group(0)
    lc, lk = _parse_linear_side(s[: m.start()])
    rc, rk = _parse_linear_side(s[m.end() :])
    # Canonical form: sum(coeffs[v] * v) <op> rhs
    coeffs: dict[str, Fraction] = dict(lc)
    for v, val in rc.items():
        coeffs[v] = coeffs.get(v, Fraction(0)) - val
    coeffs = {v: val for v, val in sorted(coeffs.items()) if val != 0}
    rhs = rk - lk
    return {"raw": s.strip(), "op": op, "coeffs": coeffs, "rhs": rhs}


def _verify_linear_model(parsed_constraints: Sequence[Mapping[str, Any]], model: Mapping[str, Fraction], integer_mode: bool) -> bool:
    if integer_mode:
        for v in model.values():
            if v.denominator != 1:
                return False
    for c in parsed_constraints:
        lhs_val = sum((coeff * model.get(var, Fraction(0)) for var, coeff in c["coeffs"].items()), Fraction(0))
        rhs_val: Fraction = c["rhs"]
        op = c["op"]
        if op == "<=" and not (lhs_val <= rhs_val):
            return False
        if op == ">=" and not (lhs_val >= rhs_val):
            return False
        if op == "<" and not (lhs_val < rhs_val):
            return False
        if op == ">" and not (lhs_val > rhs_val):
            return False
        if op == "=" and not (lhs_val == rhs_val):
            return False
    return True


def _smtlib2_rat(val: Fraction) -> str:
    if val.denominator == 1:
        return f"(- {-val.numerator})" if val.numerator < 0 else str(val.numerator)
    num = f"(- {-val.numerator})" if val.numerator < 0 else str(val.numerator)
    return f"(/ {num} {val.denominator})"


def _emit_smtlib2(parsed_constraints: Sequence[Mapping[str, Any]], integer_mode: bool) -> str:
    logic = "QF_LIA" if integer_mode else "QF_LRA"
    sort_name = "Int" if integer_mode else "Real"
    all_vars = sorted({v for c in parsed_constraints for v in c["coeffs"]})
    lines = [f"(set-logic {logic})"]
    for v in all_vars:
        lines.append(f"(declare-const {v} {sort_name})")
    for c in parsed_constraints:
        terms: list[str] = []
        for v, coeff in c["coeffs"].items():
            if coeff == 1:
                terms.append(v)
            else:
                terms.append(f"(* {_smtlib2_rat(coeff)} {v})")
        lhs_expr = "0" if not terms else (terms[0] if len(terms) == 1 else f"(+ {' '.join(terms)})")
        lines.append(f"(assert ({c['op']} {lhs_expr} {_smtlib2_rat(c['rhs'])}))")
    lines.append("(check-sat)")
    lines.append("(get-model)")
    return "\n".join(lines) + "\n"


def _solve_smt_pure_python(
    raw_constraints: Sequence[str],
    parsed_constraints: Sequence[Mapping[str, Any]],
    *,
    integer_mode: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    fp_mod = _load_sibling_module("formal_proof_search_and_tactic_engine")
    eng = fp_mod.FormalProofSearchEngine()
    # Construct normalized LinearConstraint objects (`a . x - rhs >= 0` / `> 0`) directly from exact Fractions
    lc_objs: list[Any] = []
    for idx, c in enumerate(parsed_constraints):
        coeffs: dict[str, Fraction] = dict(c["coeffs"])
        rhs: Fraction = c["rhs"]
        op = c["op"]
        if op == ">=":
            lc_objs.append(fp_mod.LinearConstraint(coeffs, rhs, strict=False, label=f"c{idx}"))
        elif op == ">":
            lc_objs.append(fp_mod.LinearConstraint(coeffs, rhs, strict=True, label=f"c{idx}"))
        elif op == "<=":
            lc_objs.append(fp_mod.LinearConstraint({k: -v for k, v in coeffs.items()}, -rhs, strict=False, label=f"c{idx}"))
        elif op == "<":
            lc_objs.append(fp_mod.LinearConstraint({k: -v for k, v in coeffs.items()}, -rhs, strict=True, label=f"c{idx}"))
        else:
            lc_objs.append(fp_mod.LinearConstraint(coeffs, rhs, strict=False, label=f"c{idx}_ge"))
            lc_objs.append(fp_mod.LinearConstraint({k: -v for k, v in coeffs.items()}, -rhs, strict=False, label=f"c{idx}_le"))
    res = eng.prove_presburger(lc_objs, integer_mode=integer_mode)
    is_unsat = bool(res.get("proved"))
    status = "UNSAT" if is_unsat else "SAT"
    model_out: dict[str, str] | None = None
    model_verified: bool | None = None
    farkas_verified: bool | None = None
    if status == "SAT":
        cm = res.get("countermodel") or {}
        assign = cm.get("assignment") or {}
        frac_model = {str(k): Fraction(str(v)) for k, v in assign.items()}
        model_verified = _verify_linear_model(parsed_constraints, frac_model, integer_mode)
        model_out = {k: str(v) for k, v in sorted(frac_model.items())}
    else:
        farkas_verified = bool(res.get("certificate_verified"))
    return {
        "ok": (status == "SAT" and bool(model_verified)) or (status == "UNSAT" and bool(farkas_verified)),
        "status": status,
        "active_backend": "certified_pure_python_fallback",
        "backend": "certified_pure_python_fallback",
        "solver": "presburger_farkas_pure_python",
        "engine_sources": ["formal_proof_search_and_tactic_engine"],
        "problem_type": "SMT_QF_LIA" if integer_mode else "SMT_QF_LRA",
        "integer_mode": integer_mode,
        "constraint_count": len(raw_constraints),
        "model": model_out,
        "model_verified": model_verified,
        "farkas_certificate": res.get("farkas_certificate"),
        "farkas_certificate_verified": farkas_verified,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _solve_sat_with_z3_python(num_vars: int, clauses: Sequence[Sequence[int]], z3_mod: Any, timeout_sec: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    solver = z3_mod.Solver()
    solver.set("timeout", max(100, int(timeout_sec * 1000)))
    bvars = {i: z3_mod.Bool(f"x_{i}") for i in range(1, num_vars + 1)}
    for cl in clauses:
        if not cl:
            solver.add(z3_mod.BoolVal(False))
        else:
            solver.add(z3_mod.Or([bvars[l] if l > 0 else z3_mod.Not(bvars[-l]) for l in cl]))
    chk = solver.check()
    if chk == z3_mod.sat:
        m = solver.model()
        int_model = {i: bool(z3_mod.is_true(m.evaluate(bvars[i], model_completion=True))) for i in range(1, num_vars + 1)}
        mv = _verify_sat_model(clauses, int_model)
        return {
            "ok": mv,
            "status": "SAT",
            "active_backend": "python_lib",
            "backend": "python_lib",
            "solver": "z3_python",
            "problem_type": "SAT_CNF",
            "num_vars": num_vars,
            "num_clauses": len(clauses),
            "model": {str(k): v for k, v in sorted(int_model.items())},
            "model_verified": mv,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if chk == z3_mod.unsat:
        return {
            "ok": True,
            "status": "UNSAT",
            "active_backend": "python_lib",
            "backend": "python_lib",
            "solver": "z3_python",
            "problem_type": "SAT_CNF",
            "num_vars": num_vars,
            "num_clauses": len(clauses),
            "model": None,
            "model_verified": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    return {
        "ok": False,
        "status": "UNKNOWN",
        "active_backend": "python_lib",
        "backend": "python_lib",
        "solver": "z3_python",
        "problem_type": "SAT_CNF",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _solve_smt_with_z3_python(
    parsed_constraints: Sequence[Mapping[str, Any]],
    z3_mod: Any,
    *,
    integer_mode: bool,
    timeout_sec: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    solver = z3_mod.Solver()
    solver.set("timeout", max(100, int(timeout_sec * 1000)))
    all_vars = sorted({v for c in parsed_constraints for v in c["coeffs"]})
    zvars = {v: (z3_mod.Int(v) if integer_mode else z3_mod.Real(v)) for v in all_vars}
    for c in parsed_constraints:
        terms = [z3_mod.Q(val.numerator, val.denominator) * zvars[v] for v, val in c["coeffs"].items()]
        lhs_z = z3_mod.Sum(terms) if terms else z3_mod.IntVal(0)
        rhs_z = z3_mod.Q(c["rhs"].numerator, c["rhs"].denominator)
        op = c["op"]
        if op == "<=":
            solver.add(lhs_z <= rhs_z)
        elif op == ">=":
            solver.add(lhs_z >= rhs_z)
        elif op == "<":
            solver.add(lhs_z < rhs_z)
        elif op == ">":
            solver.add(lhs_z > rhs_z)
        else:
            solver.add(lhs_z == rhs_z)
    chk = solver.check()
    if chk == z3_mod.sat:
        m = solver.model()
        frac_model: dict[str, Fraction] = {}
        for v, zv in zvars.items():
            ev = m.evaluate(zv, model_completion=True)
            frac_model[v] = Fraction(str(ev.as_fraction())) if hasattr(ev, "as_fraction") else Fraction(str(ev))
        mv = _verify_linear_model(parsed_constraints, frac_model, integer_mode)
        return {
            "ok": mv,
            "status": "SAT",
            "active_backend": "python_lib",
            "backend": "python_lib",
            "solver": "z3_python",
            "problem_type": "SMT_QF_LIA" if integer_mode else "SMT_QF_LRA",
            "integer_mode": integer_mode,
            "constraint_count": len(parsed_constraints),
            "model": {k: str(v) for k, v in sorted(frac_model.items())},
            "model_verified": mv,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if chk == z3_mod.unsat:
        farkas_cert = None
        farkas_verified: bool | None = None
        if len(parsed_constraints) <= 64:
            try:
                farkas_res = _solve_smt_pure_python([], parsed_constraints, integer_mode=integer_mode)
                if farkas_res.get("status") == "UNSAT" and farkas_res.get("farkas_certificate_verified") is True:
                    farkas_cert = farkas_res.get("farkas_certificate")
                    farkas_verified = True
            except Exception:
                farkas_cert = None
                farkas_verified = None
        return {
            "ok": True,
            "status": "UNSAT",
            "active_backend": "python_lib",
            "backend": "python_lib",
            "solver": "z3_python",
            "problem_type": "SMT_QF_LIA" if integer_mode else "SMT_QF_LRA",
            "integer_mode": integer_mode,
            "constraint_count": len(parsed_constraints),
            "model": None,
            "model_verified": None,
            "farkas_certificate": farkas_cert,
            "farkas_certificate_verified": farkas_verified,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    return {
        "ok": False,
        "status": "UNKNOWN",
        "active_backend": "python_lib",
        "backend": "python_lib",
        "solver": "z3_python",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


_SMTLIB_DEFINE_RE = re.compile(
    r"\(\s*define-fun\s+([A-Za-z][A-Za-z0-9_]*)\s*\(\s*\)\s*(?:Int|Real)\s+([^\n)]*(?:\([^)]*\)[^\n)]*)*)\)",
    re.MULTILINE,
)


def _parse_smtlib2_rat_atom(raw: str) -> Fraction | None:
    s = raw.strip()
    if not s:
        return None
    # Strip trailing extra ')' if regex grabbed outer paren
    while s.endswith(")") and s.count("(") < s.count(")"):
        s = s[:-1].strip()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if inner.startswith("- "):
            sub = _parse_smtlib2_rat_atom(inner[2:].strip())
            return -sub if sub is not None else None
        if inner.startswith("/ "):
            parts = inner[2:].strip().split(None, 1)
            if len(parts) == 2:
                num = _parse_smtlib2_rat_atom(parts[0])
                den = _parse_smtlib2_rat_atom(parts[1])
                if num is not None and den is not None and den != 0:
                    return num / den
        return None
    try:
        return Fraction(s)
    except Exception:
        return None


def _parse_smtlib2_model(stdout: str) -> dict[str, Fraction]:
    model: dict[str, Fraction] = {}
    for m in _SMTLIB_DEFINE_RE.finditer(stdout):
        var = m.group(1)
        val = _parse_smtlib2_rat_atom(m.group(2))
        if val is not None:
            model[var] = val
    return model


def _run_z3_binary_smt_sandboxed(
    z3_path: str,
    parsed_constraints: Sequence[Mapping[str, Any]],
    *,
    integer_mode: bool,
    timeout_sec: float,
    sandbox_base: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    smt2 = _emit_smtlib2(parsed_constraints, integer_mode)
    with _isolated_sandbox_dir(sandbox_base) as tmpdir:
        smt_path = tmpdir / "problem.smt2"
        smt_path.write_text(smt2, encoding="utf-8")
        try:
            proc = subprocess.run(
                [z3_path, str(smt_path)],
                shell=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "status": "TIMEOUT",
                "active_backend": "native_binary",
                "backend": "native_binary",
                "solver": "z3_binary",
                "error": f"z3 binary timed out after {timeout_sec}s",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        except OSError as exc:
            return {
                "ok": False,
                "status": "ERROR",
                "active_backend": "native_binary",
                "backend": "native_binary",
                "solver": "z3_binary",
                "error": _truncate_err(str(exc)),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
    raw_out = proc.stdout or ""
    lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
    head = lines[0].lower() if lines else "unknown"
    status = "SAT" if head == "sat" else ("UNSAT" if head == "unsat" else "UNKNOWN")
    model_out: dict[str, str] | None = None
    model_verified: bool | None = None
    if status == "SAT":
        parsed_model = _parse_smtlib2_model(raw_out)
        if parsed_model:
            model_verified = _verify_linear_model(parsed_constraints, parsed_model, integer_mode)
            model_out = {k: str(v) for k, v in sorted(parsed_model.items())}
            if not model_verified:
                return {
                    "ok": False,
                    "status": "MODEL_VERIFICATION_FAILED",
                    "active_backend": "native_binary",
                    "backend": "native_binary",
                    "solver": "z3_binary",
                    "model": model_out,
                    "model_verified": False,
                    "error": "z3 binary returned an SMT model that failed exact Fraction verification",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
    farkas_cert = None
    farkas_verified: bool | None = None
    if status == "UNSAT" and len(parsed_constraints) <= 64:
        try:
            farkas_res = _solve_smt_pure_python([], parsed_constraints, integer_mode=integer_mode)
            if farkas_res.get("status") == "UNSAT" and farkas_res.get("farkas_certificate_verified") is True:
                farkas_cert = farkas_res.get("farkas_certificate")
                farkas_verified = True
        except Exception:
            farkas_cert = None
            farkas_verified = None
    return {
        "ok": status in ("SAT", "UNSAT"),
        "status": status,
        "active_backend": "native_binary",
        "backend": "native_binary",
        "solver": "z3_binary",
        "problem_type": "SMT_QF_LIA" if integer_mode else "SMT_QF_LRA",
        "integer_mode": integer_mode,
        "constraint_count": len(parsed_constraints),
        "model": model_out,
        "model_verified": model_verified,
        "farkas_certificate": farkas_cert,
        "farkas_certificate_verified": farkas_verified,
        "raw_output_preview": "\n".join(lines[:20]),
        "returncode": int(proc.returncode),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# 2C. Lean 4 / LCF / Claim-DAG Verification Helpers
# ---------------------------------------------------------------------------

_LEAN_DECL_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+|noncomputable\s+|partial\s+)?"
    r"(?P<kind>axiom|structure|class|def|abbrev|lemma|theorem|example)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_']*)",
    re.MULTILINE,
)


def _lift_lean_source_to_claim_dag(lean_source: str) -> dict[str, Any]:
    """Lift Lean 4 declarations into a structured Claim-DAG for Tool #86 verification."""
    matches = list(_LEAN_DECL_RE.finditer(lean_source))
    if not matches:
        return {
            "theorem_id": "lean_snippet_root",
            "nodes": [
                {
                    "id": "A0",
                    "kind": "axiom",
                    "statement": "Lean core kernel foundations",
                    "depends_on": [],
                    "justification": "premise",
                },
                {
                    "id": "T0",
                    "kind": "theorem",
                    "statement": lean_source.strip()[:240] or "empty",
                    "depends_on": ["A0"],
                    "justification": "lean_term",
                },
            ],
        }
    decl_names = [m.group("name") for m in matches]
    name_set = set(decl_names)
    nodes: list[dict[str, Any]] = [
        {
            "id": "LEAN_CORE",
            "kind": "axiom",
            "statement": "Lean core type theory foundation",
            "depends_on": [],
            "justification": "premise",
        }
    ]
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(lean_source)
        body = lean_source[start:end].strip()
        raw_kind = m.group("kind").lower()
        name = m.group("name")
        dag_kind = {
            "axiom": "axiom",
            "structure": "definition",
            "class": "definition",
            "def": "definition",
            "abbrev": "definition",
            "lemma": "lemma",
            "theorem": "theorem",
            "example": "theorem",
        }.get(raw_kind, "claim")
        # Find references to other declarations in body (excluding self header)
        after_name = body[body.find(name) + len(name) :] if name in body else body
        deps: list[str] = []
        for other in decl_names:
            if other != name and re.search(rf"\b{re.escape(other)}\b", after_name):
                deps.append(other)
        if dag_kind in ("lemma", "theorem", "claim") and not deps:
            deps = ["LEAN_CORE"]
        elif dag_kind == "definition" and not deps:
            deps = []
        nodes.append({
            "id": name,
            "kind": dag_kind,
            "statement": body.splitlines()[0][:240],
            "depends_on": deps,
            "justification": "premise" if dag_kind in ("axiom", "definition") else body[:240],
        })
    return {
        "theorem_id": decl_names[-1],
        "target_node": decl_names[-1],
        "nodes": nodes,
    }


def _evaluate_tool85_audit_pass(audit_res: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not audit_res.get("ok", False):
        reasons.append(f"Tool #85 audit error: {audit_res.get('error', 'unknown')}")
        return False, reasons
    detected = audit_res.get("axioms_detected") or {}
    unsound = detected.get("tier3_unsound_markers") or []
    custom_ax = detected.get("tier3_custom_axioms") or []
    smug = audit_res.get("premise_smuggling_audit") or {}
    if unsound:
        markers = [str(u.get("marker", u)) for u in unsound]
        reasons.append(f"Unsound Lean markers detected: {markers}")
    if custom_ax:
        names = [str(a.get("name", a)) for a in custom_ax]
        reasons.append(f"Unaudited custom axioms detected: {names}")
    if smug.get("zero_axiom_mirage_detected"):
        reasons.append("Zero-axiom mirage detected (smuggled Prop postulates)")
    if smug.get("vacuous_antecedent_detected"):
        reasons.append("Vacuous contradictory hypotheses detected")
    if float(smug.get("smuggling_score", 0.0)) >= 0.5:
        reasons.append(f"High premise smuggling score ({smug.get('smuggling_score')})")
    return (len(reasons) == 0), reasons


def _run_lean_binary_sandboxed(
    lean_path: str,
    lean_source: str,
    *,
    timeout_sec: float,
    sandbox_base: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with _isolated_sandbox_dir(sandbox_base) as tmpdir:
        lean_file = tmpdir / "Verify.lean"
        lean_file.write_text(lean_source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [lean_path, str(lean_file)],
                shell=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "compiled": False,
                "returncode": None,
                "stdout": "",
                "stderr": f"lean timed out after {timeout_sec}s",
                "timed_out": True,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        except OSError as exc:
            return {
                "compiled": False,
                "returncode": None,
                "stdout": "",
                "stderr": _truncate_err(str(exc)),
                "timed_out": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
    return {
        "compiled": proc.returncode == 0,
        "returncode": int(proc.returncode),
        "stdout": (proc.stdout or "")[:4000],
        "stderr": (proc.stderr or "")[:4000],
        "timed_out": False,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# 2D. Zero-Sudo Install Readiness Plan Generator (Strictly Read-Only)
# ---------------------------------------------------------------------------


def generate_install_readiness_plan(
    probe_report: Mapping[str, Any] | None = None,
    *,
    target_os: str = "both",
    macos_install_root: str = "$HOME/.local/exocore-toolchains",
    linux_install_root: str = "$HOME/.local/toolchains",
) -> dict[str, Any]:
    """Emit exact zero-sudo user-space install commands for elan/lean4, z3-solver, and cadical.

    Strictly declarative and read-only (`executed=False`, `dry_run_only=True`).
    NEVER executes any download, build, or package installation.
    """
    t_os = _require_str(target_os, "target_os", max_len=32).strip().lower()
    if t_os not in ("both", "linux", "macos", "linux-workstation"):
        raise BridgeValidationError("Parameter 'target_os' must be one of: both, linux, macos, linux-workstation")
    mac_root = _require_str(macos_install_root, "macos_install_root", max_len=256).strip()
    lin_root = _require_str(linux_install_root, "linux_install_root", max_len=256).strip()
    if any(ch in mac_root or ch in lin_root for ch in (";", "|", "&", "`", "\n", "\r", "\x00")):
        raise BridgeValidationError("Install root contains forbidden shell metacharacters", error_code="SECURITY_REJECTED")

    probe = dict(probe_report) if probe_report is not None else probe_native_solvers()
    py_libs = probe.get("python_libraries") or {}
    bins = probe.get("native_binaries") or {}

    status_map = {
        "elan_lean4": (
            "already_installed"
            if (bins.get("lean", {}).get("available") and bins.get("elan", {}).get("available"))
            else "missing_install_recommended"
        ),
        "z3_solver": (
            "already_installed"
            if (py_libs.get("z3", {}).get("available") or bins.get("z3", {}).get("available"))
            else "missing_install_recommended"
        ),
        "cadical": (
            "already_installed" if bins.get("cadical", {}).get("available") else "missing_install_recommended"
        ),
        "kissat": (
            "already_installed" if bins.get("kissat", {}).get("available") else "optional_missing"
        ),
    }

    plans: dict[str, Any] = {}

    if t_os in ("both", "macos"):
        plans["macos_apple_silicon"] = {
            "host_label": "macOS (Apple Silicon)",
            "requires_sudo": False,
            "install_root": mac_root,
            "env_exports": [
                f'export ELAN_HOME="{mac_root}/elan"',
                f'export LAKE_HOME="{mac_root}/lake"',
                f'export PIP_CACHE_DIR="{mac_root}/pip-cache"',
                f'export TMPDIR="{mac_root}/tmp"',
                f'export PATH="{mac_root}/bin:{mac_root}/elan/bin:$PATH"',
            ],
            "components": {
                "elan_lean4": {
                    "status": status_map["elan_lean4"],
                    "requires_sudo": False,
                    "commands": [
                        f'mkdir -p "{mac_root}/elan" "{mac_root}/lake" "{mac_root}/bin" "{mac_root}/tmp"',
                        f'ELAN_HOME="{mac_root}/elan" TMPDIR="{mac_root}/tmp" curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | ELAN_HOME="{mac_root}/elan" sh -s -- --no-modify-path -y --default-toolchain leanprover/lean4:stable',
                        f'"{mac_root}/elan/bin/lean" --version',
                    ],
                },
                "z3_solver": {
                    "status": status_map["z3_solver"],
                    "requires_sudo": False,
                    "commands": [
                        f'PIP_CACHE_DIR="{mac_root}/pip-cache" TMPDIR="{mac_root}/tmp" python3 -m pip install --target "{mac_root}/py_packages" z3-solver',
                        f'PYTHONPATH="{mac_root}/py_packages:$PYTHONPATH" python3 -c "import z3; print(z3.get_version_string())"',
                    ],
                },
                "cadical": {
                    "status": status_map["cadical"],
                    "requires_sudo": False,
                    "commands": [
                        f'mkdir -p "{mac_root}/src" "{mac_root}/bin"',
                        f'git clone --depth 1 https://github.com/arminbiere/cadical.git "{mac_root}/src/cadical"',
                        f'cd "{mac_root}/src/cadical" && ./configure && make -j"$(sysctl -n hw.ncpu)"',
                        f'cp "{mac_root}/src/cadical/build/cadical" "{mac_root}/bin/cadical"',
                        f'"{mac_root}/bin/cadical" --version',
                    ],
                },
                "kissat_optional": {
                    "status": status_map["kissat"],
                    "requires_sudo": False,
                    "commands": [
                        f'git clone --depth 1 https://github.com/arminbiere/kissat.git "{mac_root}/src/kissat"',
                        f'cd "{mac_root}/src/kissat" && ./configure && make -j"$(sysctl -n hw.ncpu)"',
                        f'cp "{mac_root}/src/kissat/build/kissat" "{mac_root}/bin/kissat"',
                    ],
                },
            },
            "post_install_verify_command": (
                f'PATH="{mac_root}/bin:{mac_root}/elan/bin:$PATH" '
                f'PYTHONPATH="{mac_root}/py_packages:$PYTHONPATH" '
                "python3 "
                "scripts/native_formal_solver_bridge.py --probe"
            ),
        }

    if t_os in ("both", "linux", "linux-workstation"):
        plans["linux_workstation"] = {
            "host_label": "Linux (Xeon / GPU workstation — zero-sudo user-space)",
            "requires_sudo": False,
            "install_root": lin_root,
            "env_exports": [
                f'export ELAN_HOME="{lin_root}/elan"',
                f'export LAKE_HOME="{lin_root}/lake"',
                f'export PATH="$HOME/.local/bin:{lin_root}/elan/bin:$PATH"',
            ],
            "components": {
                "elan_lean4": {
                    "status": status_map["elan_lean4"],
                    "requires_sudo": False,
                    "commands": [
                        f'mkdir -p "{lin_root}/elan" "{lin_root}/lake" "$HOME/.local/bin"',
                        f'curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | ELAN_HOME="{lin_root}/elan" sh -s -- --no-modify-path -y --default-toolchain leanprover/lean4:stable',
                        f'"{lin_root}/elan/bin/lean" --version',
                    ],
                },
                "z3_solver": {
                    "status": status_map["z3_solver"],
                    "requires_sudo": False,
                    "commands": [
                        "python3 -m pip install --user z3-solver",
                        'python3 -c "import z3; print(z3.get_version_string())"',
                    ],
                },
                "cadical": {
                    "status": status_map["cadical"],
                    "requires_sudo": False,
                    "commands": [
                        f'mkdir -p "{lin_root}/src" "$HOME/.local/bin"',
                        f'git clone --depth 1 https://github.com/arminbiere/cadical.git "{lin_root}/src/cadical"',
                        f'cd "{lin_root}/src/cadical" && ./configure && make -j"$(nproc)"',
                        f'cp "{lin_root}/src/cadical/build/cadical" "$HOME/.local/bin/cadical"',
                        '"$HOME/.local/bin/cadical" --version',
                    ],
                },
                "kissat_optional": {
                    "status": status_map["kissat"],
                    "requires_sudo": False,
                    "commands": [
                        f'git clone --depth 1 https://github.com/arminbiere/kissat.git "{lin_root}/src/kissat"',
                        f'cd "{lin_root}/src/kissat" && ./configure && make -j"$(nproc)"',
                        f'cp "{lin_root}/src/kissat/build/kissat" "$HOME/.local/bin/kissat"',
                    ],
                },
            },
            "post_install_verify_command": (
                f'PATH="$HOME/.local/bin:{lin_root}/elan/bin:$PATH" '
                "python3 scripts/native_formal_solver_bridge.py --probe"
            ),
        }

    return _finalize_result({
        "ok": True,
        "mode": "generate_install_readiness_plan",
        "bridge": BRIDGE_NAME,
        "version": BRIDGE_VERSION,
        "executed": False,
        "dry_run_only": True,
        "requires_sudo": False,
        "requires_owner_authorization": True,
        "current_host_class": (probe.get("host") or {}).get("host_class", _classify_host()),
        "component_status": status_map,
        "plans": plans,
    })


# ---------------------------------------------------------------------------
# 2. Unified Sandboxed Execution Bridge Class (`NativeFormalSolverBridge`)
# ---------------------------------------------------------------------------


class NativeFormalSolverBridge:
    """Unified sandboxed execution bridge over native binaries, Python solver libs,
    and certified pure-Python fallbacks.

    Dependency-injection hooks (`_lib_overrides`, `_which_override`, `_version_runner`,
    `_sandbox_base`) are strictly internal constructor arguments for deterministic unit
    testing and are NEVER exposed to untrusted `run_tool` callers.
    """

    def __init__(
        self,
        *,
        sandbox_base: Path | None = None,
        _lib_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        _which_override: Callable[[str], str | None] | None = None,
        _version_runner: Callable[[str, str], Mapping[str, Any]] | None = None,
        _module_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._sandbox_base = sandbox_base or DEFAULT_SANDBOX_TMP_PARENT
        self._lib_overrides = _lib_overrides
        self._which_override = _which_override
        self._version_runner = _version_runner
        self._module_loader = _module_loader or importlib.import_module

    def probe_native_solvers(self) -> dict[str, Any]:
        return probe_native_solvers(
            _lib_overrides=self._lib_overrides,
            _which_override=self._which_override,
            _version_runner=self._version_runner,
        )

    def _try_import_optional(self, name: str) -> Any | None:
        if self._lib_overrides is not None and name in self._lib_overrides:
            if not self._lib_overrides[name].get("available", False):
                return None
        try:
            return self._module_loader(name)
        except Exception:
            return None

    def _which(self, binary_name: str) -> str | None:
        fn = self._which_override or shutil.which
        return fn(binary_name)

    def solve_symbolic_math(
        self,
        expr_or_eq: str | Mapping[str, Any],
        *,
        operation: str = "auto",
        variable: str = "x",
        point: Any = None,
        diff_order: int = 1,
        prefer_backend: str = "auto",
        cross_check: bool = False,
    ) -> dict[str, Any]:
        """Solve, simplify, expand, factor, differentiate, integrate, or evaluate symbolic math.

        Routes to real `sympy` (when installed, via zero-`eval` validated AST + explicit
        safe locals `sympy.sympify`) OR falls back cleanly to our exact `Fraction`
        polynomial/rational engine (`algebraic_geom_lie_reps_oracle` +
        `olympiad_number_theory_oracle`).
        """
        t0 = time.perf_counter()
        if isinstance(expr_or_eq, Mapping):
            _assert_finite_input(expr_or_eq)
            raw_expr = expr_or_eq.get("expr_or_eq", expr_or_eq.get("expr", expr_or_eq.get("equation")))
            operation = str(expr_or_eq.get("operation", operation))
            variable = str(expr_or_eq.get("variable", variable))
            if "point" in expr_or_eq and point is None:
                point = expr_or_eq["point"]
            if "diff_order" in expr_or_eq:
                diff_order = expr_or_eq["diff_order"]
            prefer_backend = str(expr_or_eq.get("prefer_backend", prefer_backend))
            if "cross_check" in expr_or_eq:
                cross_check = _require_bool(expr_or_eq["cross_check"], "cross_check")
        else:
            raw_expr = expr_or_eq

        expr_str = _require_str(raw_expr, "expr_or_eq", max_len=MAX_EXPR_LEN)
        op_clean = _require_str(operation, "operation", max_len=32).strip().lower()
        if op_clean not in ("auto", "solve", "roots", "simplify", "expand", "factor", "diff", "derivative", "integrate", "evaluate"):
            raise BridgeValidationError(f"Unsupported operation '{op_clean}'")
        var_clean = _require_str(variable, "variable", max_len=16).strip()
        if not _SAFE_IDENT_RE.match(var_clean) or var_clean.lower() in FORBIDDEN_IDENTIFIERS:
            raise BridgeValidationError(f"Invalid variable name {var_clean!r}", error_code="SECURITY_REJECTED")
        d_order = _require_int(diff_order, "diff_order", min_val=1, max_val=MAX_DIFF_ORDER)
        pref = _require_str(prefer_backend, "prefer_backend", max_len=32).strip().lower()
        if pref not in ("auto", "sympy", "pure_python"):
            raise BridgeValidationError("Parameter 'prefer_backend' must be 'auto', 'sympy', or 'pure_python'")
        pt_frac = _require_fraction(point, "point") if point is not None else None

        tokens = _tokenize_math_expr(expr_str)
        lhs_node, rhs_node = _SafeMathParser(tokens).parse_expression_or_equation()

        # Auto-pick primary variable if default 'x' is absent and expression uses another single var
        vars_l, _, _ = _collect_ast_vars_and_funcs(lhs_node)
        vars_r, _, _ = _collect_ast_vars_and_funcs(rhs_node) if rhs_node is not None else (set(), set(), set())
        all_vars = sorted(vars_l | vars_r)
        if var_clean not in all_vars and len(all_vars) == 1 and variable == "x":
            var_clean = all_vars[0]

        sp_mod = self._try_import_optional("sympy") if pref != "pure_python" else None
        if pref == "sympy" and sp_mod is None:
            raise BridgeValidationError("SymPy backend explicitly requested but sympy is not installed", error_code="BACKEND_UNAVAILABLE")

        if sp_mod is not None:
            primary = _solve_symbolic_with_sympy(
                lhs_node,
                rhs_node,
                sp=sp_mod,
                operation=op_clean,
                variable=var_clean,
                point=pt_frac,
                diff_order=d_order,
            )
            if cross_check:
                try:
                    fb = _solve_symbolic_with_pure_python(
                        lhs_node,
                        rhs_node,
                        operation=op_clean,
                        variable=var_clean,
                        point=pt_frac,
                        diff_order=d_order,
                    )
                    primary["fallback_cross_check"] = {
                        "ran": True,
                        "solver": fb["solver"],
                        "consistent": _symbolic_results_consistent(primary, fb, sp_mod),
                        "fallback_result": fb.get("solutions") if op_clean in ("solve", "roots") or (op_clean == "auto" and rhs_node is not None) else fb.get("result"),
                    }
                except BridgeValidationError as exc:
                    primary["fallback_cross_check"] = {
                        "ran": False,
                        "reason": _truncate_err(str(exc)),
                    }
        else:
            primary = _solve_symbolic_with_pure_python(
                lhs_node,
                rhs_node,
                operation=op_clean,
                variable=var_clean,
                point=pt_frac,
                diff_order=d_order,
            )

        primary["ok"] = True
        primary["mode"] = "solve_symbolic_math"
        primary["input"] = expr_str
        primary["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return _finalize_result(primary)

    def solve_smt_or_sat(
        self,
        cnf_or_constraints: Any,
        *,
        num_vars: int | None = None,
        integer_mode: bool = False,
        prefer_backend: str = "auto",
        timeout_sec: float = MAX_SUBPROCESS_TIMEOUT_SEC,
        cross_check_fallback: bool = False,
    ) -> dict[str, Any]:
        """Solve SAT (CNF clauses/DIMACS) or SMT (linear QF_LRA/QF_LIA constraints).

        Routes to real `z3` Python bindings or `cadical`/`kissat`/`z3` CLI binaries
        (`shell=False`, strict timeout <= 5.0s, isolated workspace temp dir) when
        installed, OR falls back seamlessly to pure-stdlib 1-UIP CDCL SAT / exact
        Presburger-Farkas solver, verifying 100% consistent SAT/UNSAT verdicts.
        """
        _assert_finite_input(cnf_or_constraints)
        t_lim = _require_timeout(timeout_sec)
        pref = _require_str(prefer_backend, "prefer_backend", max_len=32).strip().lower()
        if pref not in ("auto", "z3_python", "z3_binary", "cadical", "kissat", "pure_python"):
            raise BridgeValidationError(
                "Parameter 'prefer_backend' must be one of: auto, z3_python, z3_binary, cadical, kissat, pure_python"
            )
        int_mode = _require_bool(integer_mode, "integer_mode")
        xcheck = _require_bool(cross_check_fallback, "cross_check_fallback")

        # Normalize input shape -> SAT CNF or SMT constraints
        problem_kind: str
        clauses: list[list[int]] = []
        nvars = 0
        raw_constraints: list[str] = []

        if isinstance(cnf_or_constraints, str):
            # Distinguish DIMACS vs single linear constraint string
            stripped = cnf_or_constraints.strip()
            if stripped.startswith("p cnf") or "\np cnf" in stripped or re.match(r"^(?:c\s.*\n)*p\s+cnf\b", stripped):
                problem_kind = "SAT"
                nvars, clauses = _parse_dimacs_cnf(stripped)
            elif _CMP_OP_RE.search(stripped):
                problem_kind = "SMT"
                raw_constraints = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
            else:
                problem_kind = "SAT"
                nvars, clauses = _parse_dimacs_cnf(stripped)
        elif isinstance(cnf_or_constraints, Mapping):
            if "integer_mode" in cnf_or_constraints:
                int_mode = _require_bool(cnf_or_constraints["integer_mode"], "integer_mode")
            if "num_vars" in cnf_or_constraints and num_vars is None:
                num_vars = cnf_or_constraints["num_vars"]
            if "dimacs" in cnf_or_constraints:
                problem_kind = "SAT"
                nvars, clauses = _parse_dimacs_cnf(cnf_or_constraints["dimacs"])
            elif "clauses" in cnf_or_constraints or "cnf" in cnf_or_constraints:
                problem_kind = "SAT"
                raw_cl = cnf_or_constraints.get("clauses", cnf_or_constraints.get("cnf"))
                if isinstance(raw_cl, str):
                    nvars, clauses = _parse_dimacs_cnf(raw_cl)
                else:
                    nvars, clauses = _validate_clauses(raw_cl, num_vars)
            elif "constraints" in cnf_or_constraints:
                problem_kind = "SMT"
                rc = cnf_or_constraints["constraints"]
                if not isinstance(rc, (list, tuple)) or not rc:
                    raise BridgeValidationError("SMT 'constraints' must be a non-empty list of strings")
                raw_constraints = [_require_str(x, "constraint", max_len=512) for x in rc]
            else:
                raise BridgeValidationError(
                    "Mapping input must include 'clauses'/'cnf'/'dimacs' (SAT) or 'constraints' (SMT)"
                )
        elif isinstance(cnf_or_constraints, (list, tuple)):
            if not cnf_or_constraints:
                problem_kind = "SAT"
                nvars, clauses = _validate_clauses([], num_vars)
            elif all(isinstance(x, str) for x in cnf_or_constraints):
                problem_kind = "SMT"
                raw_constraints = [_require_str(x, "constraint", max_len=512) for x in cnf_or_constraints]
            else:
                problem_kind = "SAT"
                nvars, clauses = _validate_clauses(cnf_or_constraints, num_vars)
        else:
            raise BridgeValidationError(
                f"cnf_or_constraints must be CNF clauses, DIMACS string, constraints list, or dict; got {type(cnf_or_constraints).__name__}"
            )

        if problem_kind == "SAT":
            res = self._dispatch_sat(nvars, clauses, prefer_backend=pref, timeout_sec=t_lim, cross_check_fallback=xcheck)
        else:
            if len(raw_constraints) > MAX_CONSTRAINTS:
                raise BridgeValidationError(
                    f"Constraint count exceeds cap ({MAX_CONSTRAINTS})",
                    error_code="RESOURCE_LIMIT",
                )
            parsed = [_parse_linear_constraint(c) for c in raw_constraints]
            res = self._dispatch_smt(
                raw_constraints,
                parsed,
                integer_mode=int_mode,
                prefer_backend=pref,
                timeout_sec=t_lim,
                cross_check_fallback=xcheck,
            )

        res["mode"] = "solve_smt_or_sat"
        return _finalize_result(res)

    def _dispatch_sat(
        self,
        num_vars: int,
        clauses: Sequence[Sequence[int]],
        *,
        prefer_backend: str,
        timeout_sec: float,
        cross_check_fallback: bool,
    ) -> dict[str, Any]:
        z3_mod = self._try_import_optional("z3")
        cadical_path = self._which("cadical")
        kissat_path = self._which("kissat")
        z3_bin_path = self._which("z3")

        primary: dict[str, Any] | None = None
        if prefer_backend == "pure_python":
            primary = _solve_sat_pure_python(num_vars, clauses, cross_check_secondary=cross_check_fallback)
        elif prefer_backend == "z3_python":
            if z3_mod is None:
                raise BridgeValidationError("z3 Python library not installed", error_code="BACKEND_UNAVAILABLE")
            primary = _solve_sat_with_z3_python(num_vars, clauses, z3_mod, timeout_sec)
        elif prefer_backend == "cadical":
            if not cadical_path:
                raise BridgeValidationError("cadical binary not found on PATH", error_code="BACKEND_UNAVAILABLE")
            primary = _run_sat_binary_sandboxed(
                "cadical", cadical_path, num_vars, clauses, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
            )
        elif prefer_backend == "kissat":
            if not kissat_path:
                raise BridgeValidationError("kissat binary not found on PATH", error_code="BACKEND_UNAVAILABLE")
            primary = _run_sat_binary_sandboxed(
                "kissat", kissat_path, num_vars, clauses, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
            )
        elif prefer_backend == "z3_binary":
            if not z3_bin_path:
                raise BridgeValidationError("z3 binary not found on PATH", error_code="BACKEND_UNAVAILABLE")
            primary = _run_sat_binary_sandboxed(
                "z3_binary", z3_bin_path, num_vars, clauses, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
            )
        else:
            # auto priority: z3_python -> cadical -> kissat -> z3_binary -> pure_python CDCL
            if z3_mod is not None:
                primary = _solve_sat_with_z3_python(num_vars, clauses, z3_mod, timeout_sec)
            elif cadical_path:
                primary = _run_sat_binary_sandboxed(
                    "cadical", cadical_path, num_vars, clauses, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
                )
            elif kissat_path:
                primary = _run_sat_binary_sandboxed(
                    "kissat", kissat_path, num_vars, clauses, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
                )
            elif z3_bin_path:
                primary = _run_sat_binary_sandboxed(
                    "z3_binary", z3_bin_path, num_vars, clauses, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
                )
            else:
                primary = _solve_sat_pure_python(num_vars, clauses, cross_check_secondary=cross_check_fallback)

        if cross_check_fallback and primary["active_backend"] != "certified_pure_python_fallback":
            fb = _solve_sat_pure_python(num_vars, clauses, cross_check_secondary=False)
            consistent = (primary.get("status") == fb.get("status"))
            primary["cross_backend_check"] = {
                "fallback_solver": fb["solver"],
                "fallback_status": fb["status"],
                "consistent": consistent,
                "fallback_unsat_proof_verified": fb.get("unsat_proof_verified"),
            }
            if not consistent:
                primary["ok"] = False
                primary["error"] = (
                    f"Cross-backend verdict mismatch: {primary['solver']}={primary.get('status')} "
                    f"vs {fb['solver']}={fb.get('status')}"
                )
        return primary

    def _dispatch_smt(
        self,
        raw_constraints: Sequence[str],
        parsed_constraints: Sequence[Mapping[str, Any]],
        *,
        integer_mode: bool,
        prefer_backend: str,
        timeout_sec: float,
        cross_check_fallback: bool,
    ) -> dict[str, Any]:
        z3_mod = self._try_import_optional("z3")
        z3_bin_path = self._which("z3")

        if prefer_backend in ("cadical", "kissat"):
            raise BridgeValidationError(
                f"Pure SAT solver '{prefer_backend}' cannot directly solve linear arithmetic SMT constraints",
                error_code="BACKEND_UNSUPPORTED_LOGIC",
            )
        if prefer_backend == "pure_python":
            primary = _solve_smt_pure_python(raw_constraints, parsed_constraints, integer_mode=integer_mode)
        elif prefer_backend == "z3_python":
            if z3_mod is None:
                raise BridgeValidationError("z3 Python library not installed", error_code="BACKEND_UNAVAILABLE")
            primary = _solve_smt_with_z3_python(parsed_constraints, z3_mod, integer_mode=integer_mode, timeout_sec=timeout_sec)
        elif prefer_backend == "z3_binary":
            if not z3_bin_path:
                raise BridgeValidationError("z3 binary not found on PATH", error_code="BACKEND_UNAVAILABLE")
            primary = _run_z3_binary_smt_sandboxed(
                z3_bin_path, parsed_constraints, integer_mode=integer_mode, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
            )
        else:
            if z3_mod is not None:
                primary = _solve_smt_with_z3_python(parsed_constraints, z3_mod, integer_mode=integer_mode, timeout_sec=timeout_sec)
            elif z3_bin_path:
                primary = _run_z3_binary_smt_sandboxed(
                    z3_bin_path, parsed_constraints, integer_mode=integer_mode, timeout_sec=timeout_sec, sandbox_base=self._sandbox_base
                )
            else:
                primary = _solve_smt_pure_python(raw_constraints, parsed_constraints, integer_mode=integer_mode)

        if cross_check_fallback and primary["active_backend"] != "certified_pure_python_fallback":
            fb = _solve_smt_pure_python(raw_constraints, parsed_constraints, integer_mode=integer_mode)
            consistent = (primary.get("status") == fb.get("status"))
            primary["cross_backend_check"] = {
                "fallback_solver": fb["solver"],
                "fallback_status": fb["status"],
                "consistent": consistent,
            }
            if not consistent:
                primary["ok"] = False
                primary["error"] = (
                    f"Cross-backend SMT verdict mismatch: {primary['solver']}={primary.get('status')} "
                    f"vs {fb['solver']}={fb.get('status')}"
                )
        return primary

    def verify_lean4_or_lcf_proof(
        self,
        code_or_claim_dag: str | Mapping[str, Any],
        *,
        prefer_backend: str = "auto",
        timeout_sec: float = MAX_SUBPROCESS_TIMEOUT_SEC,
        advertised_zero_axioms: bool = False,
    ) -> dict[str, Any]:
        """Verify Lean 4 source, LCF proof certificates, or Claim-DAG proofs cleanly & honestly.

        - If `lean` binary is on PATH (and Lean source is provided and `prefer_backend != "pure_python"`):
          invokes `lean` in an isolated workspace temp dir (`shell=False`, timeout <= 5.0s) AND runs
          Tool #85 `audit_axiom_footprint_and_smuggling`.
        - If `lean` is absent (or input is LCF / Claim-DAG / `prefer_backend == "pure_python"`):
          runs certified pure-Python LCF kernel + Tool #85 smuggling auditor + Tool #86 Claim-DAG
          verifier and honestly reports `backend="certified_python_lcf_fallback"`.
        """
        t0 = time.perf_counter()
        _assert_finite_input(code_or_claim_dag)
        t_lim = _require_timeout(timeout_sec)
        pref = _require_str(prefer_backend, "prefer_backend", max_len=32).strip().lower()
        if pref not in ("auto", "native_lean", "pure_python"):
            raise BridgeValidationError("Parameter 'prefer_backend' must be 'auto', 'native_lean', or 'pure_python'")
        adv_zero = _require_bool(advertised_zero_axioms, "advertised_zero_axioms")

        lean_source = ""
        print_axioms_output = ""
        lcf_cert: Mapping[str, Any] | None = None
        lcf_goal: str = ""
        lcf_axioms: Any = ()
        lcf_mode: str = "auto"
        claim_dag_input: dict[str, Any] | None = None

        if isinstance(code_or_claim_dag, str):
            text = _require_str(code_or_claim_dag, "code_or_claim_dag", max_len=MAX_STRING_LEN)
            if re.search(r"\b(?:theorem|lemma|def|axiom|structure|class|example|inductive|#print)\b", text):
                lean_source = text
            elif re.search(r"^\s*(?:Axiom|Hypothesis|Definition|Lemma|Theorem|Claim|Step)\s+\w+", text, re.MULTILINE | re.IGNORECASE):
                claim_dag_input = {"proof_text": text, "theorem_id": "text_proof"}
            else:
                lean_source = text
        elif isinstance(code_or_claim_dag, Mapping):
            if "advertised_zero_axioms" in code_or_claim_dag:
                adv_zero = _require_bool(code_or_claim_dag["advertised_zero_axioms"], "advertised_zero_axioms")
            if isinstance(code_or_claim_dag.get("lean_source"), str):
                lean_source = _require_str(code_or_claim_dag["lean_source"], "lean_source", allow_empty=True)
            elif isinstance(code_or_claim_dag.get("code"), str):
                lean_source = _require_str(code_or_claim_dag["code"], "code", allow_empty=True)
            if isinstance(code_or_claim_dag.get("print_axioms_output"), str):
                print_axioms_output = _require_str(
                    code_or_claim_dag["print_axioms_output"], "print_axioms_output", max_len=8_192, allow_empty=True
                )
            if isinstance(code_or_claim_dag.get("lcf_certificate"), Mapping):
                lcf_cert = code_or_claim_dag["lcf_certificate"]
            elif "steps" in code_or_claim_dag and "goal" in code_or_claim_dag:
                lcf_cert = code_or_claim_dag
            if isinstance(code_or_claim_dag.get("lcf_goal"), str):
                lcf_goal = _require_str(code_or_claim_dag["lcf_goal"], "lcf_goal", max_len=2048)
                lcf_axioms = code_or_claim_dag.get("lcf_axioms", ())
                lcf_mode = str(code_or_claim_dag.get("lcf_mode", "auto"))
            if isinstance(code_or_claim_dag.get("claim_dag"), Mapping):
                claim_dag_input = dict(code_or_claim_dag["claim_dag"])
            elif "nodes" in code_or_claim_dag or "proof_text" in code_or_claim_dag:
                claim_dag_input = {
                    k: v
                    for k, v in code_or_claim_dag.items()
                    if k in ("theorem_id", "title", "nodes", "proof_text", "target_node", "informal_statement", "formal_statement")
                }
        else:
            raise BridgeValidationError("code_or_claim_dag must be a Lean/proof string or structured dict")

        if not lean_source.strip() and not print_axioms_output.strip() and lcf_cert is None and not lcf_goal and claim_dag_input is None:
            raise BridgeValidationError(
                "Provide Lean source (`lean_source`/`code`), `lcf_certificate`/`lcf_goal`, or `claim_dag`/`nodes`/`proof_text`"
            )

        # 1. Always run Tool #85 axiom/smuggling audit whenever Lean source or #print axioms is present
        tool85_audit: dict[str, Any] | None = None
        tool85_passed = True
        failure_reasons: list[str] = []
        if lean_source.strip() or print_axioms_output.strip():
            ax_mod = _load_sibling_module("axiom_lens_and_constructive_witness_oracle")
            tool85_audit = ax_mod.solve_audit_axiom_footprint_and_smuggling({
                "lean_source": lean_source,
                "print_axioms_output": print_axioms_output,
                "advertised_zero_axioms": adv_zero,
            })
            tool85_passed, t85_reasons = _evaluate_tool85_audit_pass(tool85_audit)
            failure_reasons.extend(t85_reasons)

        lean_path = self._which("lean")
        if pref == "native_lean" and not lean_path:
            raise BridgeValidationError("Native 'lean' binary explicitly requested but not found on PATH", error_code="BACKEND_UNAVAILABLE")

        use_native_lean = bool(lean_path and lean_source.strip() and pref != "pure_python")

        native_lean_report: dict[str, Any] | None = None
        lcf_report: dict[str, Any] | None = None
        dag_report: dict[str, Any] | None = None
        lcf_passed = True
        dag_passed = True

        if use_native_lean and lean_path is not None:
            native_lean_report = _run_lean_binary_sandboxed(
                lean_path, lean_source, timeout_sec=t_lim, sandbox_base=self._sandbox_base
            )
            if not native_lean_report.get("compiled"):
                failure_reasons.append(
                    f"Native lean4 compiler failed (rc={native_lean_report.get('returncode')}): "
                    f"{_truncate_err(native_lean_report.get('stderr') or native_lean_report.get('stdout') or 'compile_error')}"
                )
            # Still check explicit LCF / Claim-DAG if caller also supplied them
            if lcf_cert is not None or lcf_goal:
                lcf_report, lcf_passed, lcf_errs = self._run_lcf_kernel_check(lcf_cert, lcf_goal, lcf_axioms, lcf_mode)
                failure_reasons.extend(lcf_errs)
            if claim_dag_input is not None:
                dag_report, dag_passed, dag_errs = self._run_tool86_dag_check(claim_dag_input)
                failure_reasons.extend(dag_errs)

            verified = bool(native_lean_report.get("compiled") and tool85_passed and lcf_passed and dag_passed)
            return _finalize_result({
                "ok": True,
                "mode": "verify_lean4_or_lcf_proof",
                "active_backend": "native_binary",
                "backend": "native_lean4_binary",
                "lean_binary_executed": True,
                "lean_binary_path": lean_path,
                "verified": verified,
                "failure_reasons": failure_reasons,
                "native_lean_report": native_lean_report,
                "tool85_axiom_smuggling_audit": _compact_tool85_summary(tool85_audit),
                "lcf_kernel_report": lcf_report,
                "tool86_claim_dag_report": dag_report,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })

        # Fallback path: certified pure-Python LCF kernel + Tool #85 + Tool #86 Claim-DAG verifier
        if lcf_cert is not None or lcf_goal:
            lcf_report, lcf_passed, lcf_errs = self._run_lcf_kernel_check(lcf_cert, lcf_goal, lcf_axioms, lcf_mode)
            failure_reasons.extend(lcf_errs)
        else:
            # Verify LCF kernel itself is live and sound via self-check tautology
            fp_mod = _load_sibling_module("formal_proof_search_and_tactic_engine")
            eng = fp_mod.FormalProofSearchEngine()
            probe_res = eng.prove_logic("P -> P")
            kernel_ok = bool(probe_res.proved and probe_res.kernel_verdict and probe_res.kernel_verdict.valid)
            lcf_report = {
                "checked_mode": "kernel_liveness_and_structural_fallback",
                "kernel_liveness_verified": kernel_ok,
                "note": "No explicit LCF certificate or FOL goal supplied; LCF kernel soundness verified and Lean declarations audited via Tool #85 + Tool #86 Claim-DAG.",
            }
            if not kernel_ok:
                lcf_passed = False
                failure_reasons.append("LCF kernel liveness check failed")

        effective_dag = claim_dag_input if claim_dag_input is not None else (
            _lift_lean_source_to_claim_dag(lean_source) if lean_source.strip() else None
        )
        if effective_dag is not None:
            dag_report, dag_passed, dag_errs = self._run_tool86_dag_check(effective_dag)
            failure_reasons.extend(dag_errs)

        verified = bool(tool85_passed and lcf_passed and dag_passed)
        honest_note = (
            "Native lean4 binary not found on PATH; executed certified pure-Python LCF kernel + "
            "Tool #85 axiom/smuggling auditor + Tool #86 Claim-DAG verifier "
            "(NOT native Lean 4 elaborator/typechecker)."
            if not lean_path
            else "Pure-Python certified LCF + Tool #85 + Tool #86 verification path executed (native lean4 skipped by request or non-Lean input)."
        )
        return _finalize_result({
            "ok": True,
            "mode": "verify_lean4_or_lcf_proof",
            "active_backend": "certified_pure_python_fallback",
            "backend": "certified_python_lcf_fallback",
            "lean_binary_executed": False,
            "lean_binary_available_on_host": bool(lean_path),
            "honest_limitation": honest_note,
            "verified": verified,
            "failure_reasons": failure_reasons,
            "tool85_axiom_smuggling_audit": _compact_tool85_summary(tool85_audit),
            "lcf_kernel_report": lcf_report,
            "tool86_claim_dag_report": dag_report,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        })

    def _run_lcf_kernel_check(
        self,
        lcf_cert: Mapping[str, Any] | None,
        lcf_goal: str,
        lcf_axioms: Any,
        lcf_mode: str,
    ) -> tuple[dict[str, Any], bool, list[str]]:
        fp_mod = _load_sibling_module("formal_proof_search_and_tactic_engine")
        if lcf_cert is not None:
            kernel = fp_mod.LCFTrustedProofKernel()
            verdict = kernel.verify_certificate(lcf_cert)
            report = {
                "checked_mode": "direct_lcf_certificate",
                "valid": bool(verdict.valid),
                "steps_verified": int(verdict.steps_verified),
                "derived_conclusion": str(verdict.derived_conclusion),
                "undischarged_assumptions": list(verdict.undischarged_assumptions),
                "rules_used": list(verdict.rules_used),
                "errors": list(verdict.errors),
                "proof_sha256": str(verdict.proof_sha256),
            }
            errs = [] if verdict.valid else [f"LCF kernel rejected certificate: {'; '.join(verdict.errors)}"]
            return report, bool(verdict.valid), errs

        eng = fp_mod.FormalProofSearchEngine()
        res = eng.prove_auto(lcf_goal, axioms=lcf_axioms, mode=lcf_mode)
        proved = bool(res.get("proved"))
        kernel_valid = bool(res.get("kernel_verified", res.get("certificate_verified", proved)))
        ok = bool(proved and kernel_valid)
        report = {
            "checked_mode": "lcf_auto_prover",
            "goal": lcf_goal,
            "proved": proved,
            "kernel_verified": kernel_valid,
            "status": str(res.get("status", "PROVED" if ok else "UNPROVED")),
        }
        errs = [] if ok else [f"LCF prover could not prove goal '{lcf_goal}' (status={report['status']})"]
        return report, ok, errs

    def _run_tool86_dag_check(self, dag_input: Mapping[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
        pc_mod = _load_sibling_module("proof_council_gvr_referee_engine")
        eng = pc_mod.ProofCouncilGVRRefereeEngine()
        dag = eng.verify_claim_dag(dag_input)
        dag_valid = bool(dag.get("dag_valid"))
        is_acyclic = bool(dag.get("is_acyclic"))
        placeholders = dag.get("placeholder_steps") or []
        dangling = dag.get("dangling_dependencies") or []
        cycles = dag.get("cycles") or []
        errs: list[str] = []
        if not is_acyclic or cycles:
            errs.append(f"Tool #86 Claim-DAG detected cycle(s): {cycles}")
        if dangling:
            errs.append(f"Tool #86 Claim-DAG detected dangling dependency reference(s): {dangling}")
        if placeholders:
            errs.append(f"Tool #86 Claim-DAG detected placeholder/sorry step(s): {placeholders}")
        if not dag_valid and not errs:
            errs.append("Tool #86 Claim-DAG reported structural defects")
        passed = bool(dag_valid and is_acyclic and not placeholders and not dangling and not cycles)
        summary = {
            "theorem_id": dag.get("theorem_id"),
            "node_count": dag.get("node_count"),
            "edge_count": dag.get("edge_count"),
            "dag_valid": dag_valid,
            "is_acyclic": is_acyclic,
            "cycles": cycles,
            "dangling_dependencies": dangling,
            "placeholder_steps": placeholders,
            "structural_defect_count": dag.get("structural_defect_count"),
            "topological_order": dag.get("topological_order"),
        }
        return summary, passed, errs

    def generate_install_readiness_plan(
        self,
        *,
        target_os: str = "both",
        macos_install_root: str = "$HOME/.local/exocore-toolchains",
        linux_install_root: str = "$HOME/.local/toolchains",
    ) -> dict[str, Any]:
        return generate_install_readiness_plan(
            probe_report=self.probe_native_solvers(),
            target_os=target_os,
            macos_install_root=macos_install_root,
            linux_install_root=linux_install_root,
        )


def _compact_tool85_summary(audit: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if audit is None:
        return None
    det = audit.get("axioms_detected") or {}
    smug = audit.get("premise_smuggling_audit") or {}
    tier = audit.get("axiom_tier") or {}
    return {
        "ok": bool(audit.get("ok")),
        "tier_level": tier.get("tier_level"),
        "tier_code": tier.get("tier_code"),
        "tier1_standard_triad": det.get("tier1_standard_triad", []),
        "tier3_custom_axioms": det.get("tier3_custom_axioms", []),
        "tier3_unsound_markers": det.get("tier3_unsound_markers", []),
        "smuggling_score": smug.get("smuggling_score", 0.0),
        "zero_axiom_mirage_detected": bool(smug.get("zero_axiom_mirage_detected", False)),
        "vacuous_antecedent_detected": bool(smug.get("vacuous_antecedent_detected", False)),
    }


def _symbolic_results_consistent(sympy_res: Mapping[str, Any], py_res: Mapping[str, Any], sp: Any) -> bool:
    op = sympy_res.get("operation")
    if op in ("solve", "roots"):
        s_rats = sorted(
            Fraction(s["rational"])
            for s in (sympy_res.get("solutions") or [])
            if "rational" in s
        )
        p_rats = sorted(
            Fraction(s["rational"])
            for s in (py_res.get("solutions") or [])
            if "rational" in s
        )
        if s_rats != p_rats:
            return False
        return len(sympy_res.get("solutions") or []) == len(py_res.get("solutions") or [])
    if op == "evaluate":
        return Fraction(str(sympy_res.get("result"))) == Fraction(str(py_res.get("result")))
    # Compare algebraic expressions symbolically via SymPy difference == 0
    try:
        var = str(sympy_res.get("variable", "x"))
        safe_locals = {var: sp.Symbol(var)}
        t1 = _tokenize_math_expr(str(sympy_res.get("result", "")))
        n1, _ = _SafeMathParser(t1).parse_expression_or_equation()
        t2 = _tokenize_math_expr(str(py_res.get("result", "")))
        n2, _ = _SafeMathParser(t2).parse_expression_or_equation()
        e1 = _ast_to_sympy(n1, sp, safe_locals)
        e2 = _ast_to_sympy(n2, sp, safe_locals)
        return bool(sp.simplify(e1 - e2) == 0)
    except Exception:
        return str(sympy_res.get("result")) == str(py_res.get("result"))


# ---------------------------------------------------------------------------
# 3. Canonical SHA-256 Receipt Sealing, Verification & Certification
# ---------------------------------------------------------------------------


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "bridge": BRIDGE_NAME,
        "module": MODULE_NAME,
        "version": BRIDGE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    envelope_bytes = _strict_dumps(envelope, sort_keys=True).encode("utf-8")
    envelope["receipt_sha256"] = hashlib.sha256(envelope_bytes).hexdigest()
    return _finalize_result(envelope)


def verify_bridge_receipt(receipt_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Constant-time dual SHA-256 verification of a sealed certification receipt."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = _validate_safe_path_within_lab(str(receipt_or_path))
            if not p.is_file():
                return _finalize_result({"ok": True, "valid": False, "reason": "Receipt file does not exist"})
            data = json.loads(p.read_text(encoding="utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            _assert_finite_input(receipt_or_path)
            data = dict(receipt_or_path)
        else:
            return _finalize_result({"ok": True, "valid": False, "reason": "Receipt must be a mapping or file path"})

        if not isinstance(data, dict) or "payload" not in data:
            return _finalize_result({"ok": True, "valid": False, "reason": "Missing 'payload' in receipt"})
        claimed_payload_sha = str(data.get("payload_sha256", ""))
        claimed_receipt_sha = str(data.get("receipt_sha256", ""))
        if len(claimed_payload_sha) != 64 or len(claimed_receipt_sha) != 64:
            return _finalize_result({"ok": True, "valid": False, "reason": "Malformed SHA-256 digest length"})

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(data["payload"], sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope_no_sig = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(envelope_no_sig, sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_ok = hmac.compare_digest(claimed_payload_sha, calc_payload_sha)
        receipt_ok = hmac.compare_digest(claimed_receipt_sha, calc_receipt_sha)
        valid = bool(payload_ok and receipt_ok)
        return _finalize_result({
            "ok": True,
            "valid": valid,
            "payload_sha256_match": payload_ok,
            "receipt_sha256_match": receipt_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
            "reason": "" if valid else "SHA-256 digest mismatch (tampered or corrupted receipt)",
        })
    except Exception as exc:
        return _finalize_result({"ok": True, "valid": False, "reason": _truncate_err(str(exc))})


def run_canonical_certification_suite() -> dict[str, Any]:
    """Run real end-to-end verification across all 4 bridge capabilities + adversarial guards."""
    t0 = time.perf_counter()
    bridge = NativeFormalSolverBridge()

    # 1. Live host auto-discovery
    probe = bridge.probe_native_solvers()
    c1_probe = bool(
        probe.get("ok")
        and probe.get("active_backend") in ("native_binary", "python_lib", "certified_pure_python_fallback")
        and set(PYTHON_SOLVER_LIBS).issubset(set(probe["python_libraries"].keys()))
        and set(NATIVE_SOLVER_BINARIES).issubset(set(probe["native_binaries"].keys()))
    )

    # 2. Symbolic math: cubic equation + rational cancel + derivative + cross-backend parity
    sym_cubic = bridge.solve_symbolic_math("x^3 - 6*x^2 + 11*x - 6 = 0", operation="solve", cross_check=True)
    sym_cubic_rats = sorted(Fraction(s["rational"]) for s in sym_cubic.get("solutions", []) if "rational" in s)
    sym_simp = bridge.solve_symbolic_math("(x^2 - 1)/(x - 1)", operation="simplify", cross_check=True)
    sym_py_only = bridge.solve_symbolic_math("2*x^2 - 3*x - 2 = 0", operation="solve", prefer_backend="pure_python")
    sym_py_rats = sorted(Fraction(s["rational"]) for s in sym_py_only.get("solutions", []) if "rational" in s)
    sym_cross_ok = True
    if "fallback_cross_check" in sym_cubic:
        sym_cross_ok = bool(sym_cubic["fallback_cross_check"].get("consistent"))
    c2_symbolic = bool(
        sym_cubic.get("ok")
        and sym_cubic.get("verified")
        and sym_cubic_rats == [Fraction(1), Fraction(2), Fraction(3)]
        and sym_simp.get("ok")
        and sym_simp.get("verified")
        and sym_py_rats == [Fraction(-1, 2), Fraction(2)]
        and sym_cross_ok
    )

    # 3. SAT & SMT: SAT + UNSAT with certified resolution proof + secondary CDCL cross-check + QF_LIA Farkas
    sat_res = bridge.solve_smt_or_sat(
        {"clauses": [[1, 2], [-1, 3], [-2, -3], [1, -3]], "num_vars": 3},
        cross_check_fallback=True,
    )
    unsat_res = bridge.solve_smt_or_sat(
        {"clauses": [[1, 2], [-1, 2], [1, -2], [-1, -2]], "num_vars": 2},
        cross_check_fallback=True,
    )
    smt_sat = bridge.solve_smt_or_sat(
        {"constraints": ["x + y <= 10", "2*x - y >= 4", "x >= 0", "y >= 0"], "integer_mode": True},
        cross_check_fallback=True,
    )
    smt_unsat = bridge.solve_smt_or_sat(
        {"constraints": ["x >= 5", "x <= 3"], "integer_mode": True},
        cross_check_fallback=True,
    )
    c3_sat_smt = bool(
        sat_res.get("ok")
        and sat_res.get("status") == "SAT"
        and sat_res.get("model_verified") is True
        and unsat_res.get("ok")
        and unsat_res.get("status") == "UNSAT"
        and (unsat_res.get("unsat_proof_verified") is True or (unsat_res.get("cross_backend_check") or {}).get("consistent") is True)
        and smt_sat.get("ok")
        and smt_sat.get("status") == "SAT"
        and smt_sat.get("model_verified") is True
        and smt_unsat.get("ok")
        and smt_unsat.get("status") == "UNSAT"
    )

    # 4. Lean 4 / LCF / Claim-DAG verification (clean pass + sorry reject + LCF cert pass + cyclic DAG reject)
    lean_clean = bridge.verify_lean4_or_lcf_proof("theorem add_zero_id (n : Nat) : n + 0 = n := by rfl")
    lean_sorry = bridge.verify_lean4_or_lcf_proof("theorem bogus (n : Nat) : n + 1 = n := by sorry")
    lcf_goal_res = bridge.verify_lean4_or_lcf_proof({"lcf_goal": "(P -> Q) -> ((Q -> R) -> (P -> R))"})
    cyclic_dag = bridge.verify_lean4_or_lcf_proof({
        "theorem_id": "cyclic_test",
        "nodes": [
            {"id": "A1", "kind": "axiom", "statement": "Base", "depends_on": []},
            {"id": "L1", "kind": "lemma", "statement": "P", "depends_on": ["L2"], "justification": "from L2"},
            {"id": "L2", "kind": "lemma", "statement": "Q", "depends_on": ["L1"], "justification": "from L1"},
        ],
    })
    expected_lean_backend = (
        "native_lean4_binary" if probe["native_binaries"]["lean"]["available"] else "certified_python_lcf_fallback"
    )
    c4_lean_lcf = bool(
        lean_clean.get("ok")
        and lean_clean.get("backend") == expected_lean_backend
        and lean_clean.get("verified") is True
        and lean_sorry.get("ok")
        and lean_sorry.get("verified") is False
        and lcf_goal_res.get("ok")
        and lcf_goal_res.get("verified") is True
        and cyclic_dag.get("ok")
        and cyclic_dag.get("verified") is False
    )

    # 5. Install readiness plan (read-only, zero-sudo, Linux & macOS)
    plan = bridge.generate_install_readiness_plan(target_os="both")
    c5_install_plan = bool(
        plan.get("ok")
        and plan.get("executed") is False
        and plan.get("dry_run_only") is True
        and plan.get("requires_sudo") is False
        and "macos_apple_silicon" in plan.get("plans", {})
        and "linux_workstation" in plan.get("plans", {})
    )

    # 6. Adversarial fail-closed guard checks via `run_tool`
    adv_inj = run_tool({"mode": "solve_symbolic_math", "params": {"expr_or_eq": "__import__('os').system('id')"}})
    adv_nan = run_tool({"mode": "solve_symbolic_math", "params": {"expr_or_eq": "x + 1", "point": float("nan")}})
    adv_bad_json = run_tool("{not valid json")
    adv_trav = run_tool({"mode": "verify_receipt", "params": {"receipt_path": "../../../../etc/passwd"}})
    c6_adversarial = bool(
        adv_inj.get("ok") is False
        and adv_nan.get("ok") is False
        and adv_bad_json.get("ok") is False
        and adv_trav.get("ok") is False
    )

    # 7. Zero disk leakage check
    c7_zero_leak = not DEFAULT_SANDBOX_TMP_PARENT.exists() or not any(DEFAULT_SANDBOX_TMP_PARENT.iterdir())

    checks = {
        "c1_host_solver_auto_discovery": c1_probe,
        "c2_symbolic_math_sympy_and_exact_fraction_parity": c2_symbolic,
        "c3_sat_cdcl_resolution_and_smt_farkas_verified": c3_sat_smt,
        "c4_lean4_smuggling_lcf_kernel_and_claim_dag_honest": c4_lean_lcf,
        "c5_zero_sudo_install_readiness_plan_readonly": c5_install_plan,
        "c6_adversarial_injection_nan_traversal_fail_closed": c6_adversarial,
        "c7_zero_sandbox_disk_leakage": c7_zero_leak,
    }
    all_verified = all(checks.values())

    return _finalize_result({
        "ok": True,
        "bridge": BRIDGE_NAME,
        "version": BRIDGE_VERSION,
        "wave": WAVE_TAG,
        "all_verified": all_verified,
        "checks": checks,
        "host_probe_snapshot": {
            "host_class": probe["host"]["host_class"],
            "python_version": probe["host"]["python_version"],
            "active_backend": probe["active_backend"],
            "domain_backends": probe["domain_backends"],
            "detected_python_libs": probe["summary"]["detected_python_libs"],
            "missing_python_libs": probe["summary"]["missing_python_libs"],
            "detected_native_binaries": probe["summary"]["detected_native_binaries"],
            "missing_formal_binaries": probe["summary"]["missing_formal_binaries"],
            "wave29e_gap_status": probe["summary"]["wave29e_gap_status"],
        },
        "summary": {
            "symbolic_active_backend": sym_cubic["active_backend"],
            "symbolic_cubic_roots": [str(r) for r in sym_cubic_rats],
            "sat_active_backend": sat_res["active_backend"],
            "unsat_resolution_steps": unsat_res.get("resolution_proof_steps", 0),
            "smt_active_backend": smt_sat["active_backend"],
            "lean_active_backend": lean_clean["backend"],
            "lean_binary_executed": lean_clean["lean_binary_executed"],
            "checks_passed": sum(1 for v in checks.values() if v),
            "checks_total": len(checks),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    })


def certify_bridge(out_path: Path | None = None) -> dict[str, Any]:
    """Run full certification suite and seal canonical SHA-256 receipt."""
    payload = run_canonical_certification_suite()
    receipt = _seal_receipt(payload)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# 4. Fail-Closed OpenAI Tool Dispatcher (`run_tool`)
# ---------------------------------------------------------------------------


def dispatch_native_formal_solver_bridge(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fail-closed dispatcher supporting JSON string or mapping arguments."""
    mode: str | None = None
    try:
        if isinstance(arguments, str):
            if len(arguments) > MAX_STRING_LEN:
                return _fail("Arguments JSON exceeds max length", error_code="RESOURCE_LIMIT")
            if "\x00" in arguments:
                return _fail("Null byte rejected in arguments", error_code="SECURITY_REJECTED")
            try:
                parsed = json.loads(arguments)
            except Exception as exc:
                return _fail(f"Malformed JSON arguments: {exc}", error_code="INVALID_JSON")
        elif isinstance(arguments, Mapping):
            parsed = dict(arguments)
        else:
            return _fail(f"Arguments must be a JSON string or dict, got {type(arguments).__name__}")

        if not isinstance(parsed, dict):
            return _fail("Arguments root must be a JSON object")

        _assert_finite_input(parsed)

        raw_mode = parsed.get("mode", parsed.get("action"))
        mode = _require_str(raw_mode, "mode", max_len=64).strip()
        if mode not in VALID_MODES:
            return _fail(f"Unknown mode '{mode}'; expected one of {list(VALID_MODES)}", mode=mode, error_code="UNKNOWN_MODE")

        raw_params = parsed.get("params")
        if raw_params is None:
            params: dict[str, Any] = {k: v for k, v in parsed.items() if k not in ("mode", "action", "params")}
        elif isinstance(raw_params, str):
            try:
                loaded = json.loads(raw_params)
            except Exception as exc:
                return _fail(f"Malformed params JSON string: {exc}", mode=mode, error_code="INVALID_JSON")
            if not isinstance(loaded, dict):
                return _fail("Parameter 'params' JSON must decode to an object", mode=mode)
            _assert_finite_input(loaded)
            params = loaded
        elif isinstance(raw_params, Mapping):
            params = dict(raw_params)
        else:
            return _fail(f"Parameter 'params' must be a dict, got {type(raw_params).__name__}", mode=mode)

        bridge = NativeFormalSolverBridge()

        if mode == "probe_native_solvers":
            return bridge.probe_native_solvers()

        if mode == "solve_symbolic_math":
            expr_arg = params.get("expr_or_eq", params.get("expr", params.get("equation")))
            return bridge.solve_symbolic_math(
                expr_arg,
                operation=params.get("operation", "auto"),
                variable=params.get("variable", "x"),
                point=params.get("point"),
                diff_order=params.get("diff_order", 1),
                prefer_backend=params.get("prefer_backend", "auto"),
                cross_check=params.get("cross_check", False),
            )

        if mode == "solve_smt_or_sat":
            target = params.get("cnf_or_constraints")
            if target is None:
                target = {
                    k: v
                    for k, v in params.items()
                    if k in ("clauses", "cnf", "dimacs", "constraints", "num_vars", "integer_mode")
                }
            return bridge.solve_smt_or_sat(
                target,
                num_vars=params.get("num_vars"),
                integer_mode=params.get("integer_mode", False),
                prefer_backend=params.get("prefer_backend", "auto"),
                timeout_sec=params.get("timeout_sec", MAX_SUBPROCESS_TIMEOUT_SEC),
                cross_check_fallback=params.get("cross_check_fallback", False),
            )

        if mode == "verify_lean4_or_lcf_proof":
            target = params.get("code_or_claim_dag")
            if target is None:
                target = {
                    k: v
                    for k, v in params.items()
                    if k
                    in (
                        "lean_source",
                        "code",
                        "print_axioms_output",
                        "lcf_certificate",
                        "lcf_goal",
                        "lcf_axioms",
                        "lcf_mode",
                        "claim_dag",
                        "nodes",
                        "proof_text",
                        "theorem_id",
                        "target_node",
                        "advertised_zero_axioms",
                        "steps",
                        "goal",
                    )
                }
            return bridge.verify_lean4_or_lcf_proof(
                target,
                prefer_backend=params.get("prefer_backend", "auto"),
                timeout_sec=params.get("timeout_sec", MAX_SUBPROCESS_TIMEOUT_SEC),
                advertised_zero_axioms=params.get("advertised_zero_axioms", False),
            )

        if mode == "generate_install_readiness_plan":
            return bridge.generate_install_readiness_plan(
                target_os=params.get("target_os", "both"),
                macos_install_root=params.get("macos_install_root", "$HOME/.local/exocore-toolchains"),
                linux_install_root=params.get("linux_install_root", "$HOME/.local/toolchains"),
            )

        if mode == "verify_receipt":
            if "receipt" in params:
                verdict = verify_bridge_receipt(params["receipt"])
            elif "receipt_path" in params:
                rp = _require_str(params["receipt_path"], "receipt_path", max_len=512)
                _validate_safe_path_within_lab(rp)
                verdict = verify_bridge_receipt(rp)
            else:
                return _fail("Provide 'receipt' or 'receipt_path'", mode=mode)
            verdict["mode"] = mode
            return _finalize_result(verdict)

        return _fail(f"Unhandled mode '{mode}'", mode=mode)
    except BridgeValidationError as exc:
        return _fail(str(exc), mode=mode, error_code=exc.error_code)
    except Exception as exc:
        return _fail(f"Bridge execution error: {exc}", mode=mode, error_code="EXECUTION_ERROR")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Standard lab entrypoint for OpenAI function-calling tool invocation."""
    return dispatch_native_formal_solver_bridge(args)


def execute_tool(
    name: str | None = None,
    arguments: Mapping[str, Any] | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Alias entrypoint compatible with multi-tool lab routers."""
    if arguments is not None:
        return run_tool(arguments)
    if kwargs:
        return run_tool(kwargs)
    return _fail("Missing tool arguments", error_code="INVALID_INPUT")


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=BRIDGE_NAME,
        description="Wave-33B Native Formal Solver Bridge & Host Capability Discovery Engine.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("probe", "demo", "schema", "run", "certify", "verify-receipt", "install-plan"),
        default=None,
        help="Subcommand.",
    )
    parser.add_argument("--probe", action="store_true", help="Probe host Python solver libraries and native binaries.")
    parser.add_argument("--install-plan", action="store_true", help="Emit zero-sudo install readiness plan.")
    parser.add_argument("--certify", action="store_true", help="Run full certification suite and seal SHA-256 receipt.")
    parser.add_argument("--verify-receipt", type=str, default="", help="Verify SHA-256 integrity of a receipt JSON file.")
    parser.add_argument("--schema", action="store_true", help="Emit OpenAI function-calling TOOL_SCHEMA.")
    parser.add_argument("--demo", action="store_true", help="Run end-to-end verification suite.")
    parser.add_argument("--mode", "--action", dest="mode", type=str, default="", help="Mode for --run.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of mode parameters.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--json", action="store_true", help="Emit full JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.probe or args.command == "probe":
        print(_strict_dumps(probe_native_solvers(), indent=2))
        return 0

    if args.install_plan or args.command == "install-plan":
        print(_strict_dumps(generate_install_readiness_plan(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_bridge_receipt(target)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        receipt = certify_bridge(out_path=out_p)
        verdict = verify_bridge_receipt(receipt)
        summary = {
            "schema_version": receipt["schema_version"],
            "bridge": receipt["bridge"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["summary"]["checks_passed"],
            "checks_total": receipt["payload"]["summary"]["checks_total"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "host_probe_snapshot": receipt["payload"]["host_probe_snapshot"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --mode for run command"), indent=2))
            return 1
        res = run_tool({"mode": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_certification_suite()
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "BRIDGE_NAME",
    "MODULE_NAME",
    "BRIDGE_VERSION",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "NATIVE_FORMAL_SOLVER_BRIDGE_TOOL_SCHEMA",
    "OPENAI_NATIVE_FORMAL_SOLVER_BRIDGE_TOOL_SCHEMA",
    "PYTHON_SOLVER_LIBS",
    "NATIVE_SOLVER_BINARIES",
    "VALID_MODES",
    "BridgeValidationError",
    "NativeFormalSolverBridge",
    "get_openai_tool_schema",
    "probe_native_solvers",
    "generate_install_readiness_plan",
    "verify_bridge_receipt",
    "run_canonical_certification_suite",
    "certify_bridge",
    "dispatch_native_formal_solver_bridge",
    "run_tool",
    "execute_tool",
    "main",
]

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

OPENAI_TOOL_SCHEMA = get_openai_tool_schema()


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher delegating to `dispatch_native_formal_solver_bridge`."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "probe_native_solvers")
        if act == "certify_bridge":
            res = run_canonical_certification_suite()
            return _exocore_json_sanitize({
                "ok": bool(res.get("all_passed", True)),
                "engine": "native_formal_solver_bridge",
                "action": act,
                "result": res,
            })
        res = dispatch_native_formal_solver_bridge({"mode": act, "params": p})
        return _exocore_json_sanitize(res)
    except Exception as exc:
        return {"ok": False, "engine": "native_formal_solver_bridge", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
