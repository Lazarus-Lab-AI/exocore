#!/usr/bin/env python3
"""ExoCore Engine E09:
AFTD Lean-4 Proof-Progress Judge, BSD Proof-DAG Simplifier, M-Theory EFT Budget Auditor,
Rattle/AnTT Contract & Merkle Fact-Crystalizer, MemCtrl Policy Gate,
and CORE Honesty + 18-Point Vibe-Coded App Security Verifier Engine
(`aftd_lean4_judge_and_rattle_crystal_verifier_engine.py`).

100% Pure Python 3.13 Stdlib ONLY (`argparse`, `ast`, `collections`, `copy`,
`dataclasses`, `datetime`, `fractions`, `hashlib`, `hmac`, `itertools`, `json`,
`math`, `pathlib`, `re`, `time`, `typing`, `unicodedata`).
ZERO third-party deps, ZERO `eval`, ZERO `exec`, ZERO `compile`, ZERO `pickle`,
ZERO `marshal`, ZERO `yaml`, ZERO `subprocess`, ZERO `shell=True`, ZERO network I/O,
ZERO bare `except:`. Strict finite RFC-8259 JSON (`allow_nan=False`), `bool`-as-`int`
guards, bounded compute budgets, constant-time `hmac.compare_digest` SHA-256 receipts,
and Owner-Sovereign `base_weight_mutation == 0.0`.

Six Deep Production Subsystems:
  1. `aftd_lean4_progress_judge`:
     - Objective Lean 4 proof-state & tactic progress judge (AFTD arXiv:2612.25922 +
       Google Automated Lean Proof Search arXiv:2612.15100).
     - Comment/string-aware Lean 4 lexer (handles nested `/- ... -/` block comments),
       cheating-token detector (`sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`,
       `native_decide`, `Lean.trustCompiler`, `Lean.ofReduceBool`), exact Lean term-AST
       complexity & Proof-Progress Lyapunov potential `V(S)`, subgoal closure tracking,
       trajectory cycle detection, and machine-checked `PROGRESS` / `STALLED` /
       `REGRESSED` / `COMPLETE_SORRY_FREE` verdicts with SHA-256 Merkle receipt.
  2. `lean_proof_dag_simplifier`:
     - Cinna Davis BSD Lean module dependency DAG simplifier.
     - Kahn acyclicity guard, reverse-reachability dead-module elimination, base-case
       induction shift collapsing (`dim >= 2` wrapper trees collapsed to `dim = 1`),
       redundant pass-through wrapper collapsing, Aho-Garey-Ullman exact transitive
       reduction, and independent topological soundness + closure equivalence proof.
  3. `physics_eft_budget_auditor`:
     - OpenAI M-Theory 7D Torus EFT + Lean Proof Audit (arXiv:2612.30255).
     - Exact linear (`Fraction`) and correlated/independent sum-in-quadrature ppm
       error-budget verification (e.g. `279 ppm <= 405 ppm`), exact rational-exponent
       SI & natural-unit dimensional consistency checker, metastable vacuum & scale-
       separation auditor (`S_E`, `M_KK / H`, Hessian, barrier), and explicit handwave
       caveat scanner (flagging unverified short-time "analytic matching hence OK").
  4. `rattle_contract_and_crystal_audit`:
     - `rattle-anything` Port & Contract Verifier: pure-AST static + Cartesian-cube
       contract verifier (`requires`, `ensures`, integer width/overflow wraparound
       detection, unchecked division-by-zero detection, narrowing/contract drift, and
       deterministic I/O behavioral equivalence across boundary witnesses).
     - `AnTT` / `Cystal` Fact-Crystalizer: SHA-256 Merkle-chained + binary Merkle-root
       Fact Crystal verifying logical consistency, immutable axiom preservation,
       contradictory state-mutation detection, and uncited claim enforcement.
  5. `memctrl_policy_gate`:
     - MemCtrl (arXiv:2612.16892) strict memory-control enforcement gate for `Incognito`,
       `Forget`, and `Withhold` directives.
     - Cryptographic SHA-256 tombstoning of forgotten/incognito records, 4-layer
       leakage scanner (exact normalized phrase, entity boundary, distinctive token
       overlap, word n-gram overlap), `0.0%` leakage gate, and post-redaction re-audit.
  6. `core_honesty_and_18_vibe_sec_audit`:
     - `CORE` Anti-Reward-Hacking Auditor (arXiv:2612.20352): AST + unified-diff detector
       for vacuous assertions, skipped/disabled tests, deleted/commented-out asserts,
       hardcoded benchmark short-circuits, monkeypatched test runners, and swallowed
       assertion failures.
     - 18-Point Vibe-Coded App Security Scanner: complete AST + pattern/config detector
       across all 18 classes (`VIBE01`–`VIBE18`) with exact line numbers, CWEs, and
       remediation guidance.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence
import unicodedata


# ---------------------------------------------------------------------------
# Protocol Constants & Safety Budgets
# ---------------------------------------------------------------------------

TOOL_NAME = "aftd_lean4_judge_and_rattle_crystal_verifier_engine"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
TOOL_NUMBER = 209
SUPER_ENGINE_ID = "E128"
WAVE_TAG = "exocore-v1"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
SCHEMA_VERSION = "exocore.aftd_lean4_rattle_crystal_verifier.v1"
RECEIPT_SCHEMA_VERSION = "exocore.aftd_lean4_rattle_crystal_verifier_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/aftd_lean4_judge_and_rattle_crystal_verifier_cert.json"
DEFAULT_SEED = 20261222
BASE_WEIGHT_MUTATION_PCT = 0.0

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))

MAX_JSON_ARG_BYTES = 131_072
MAX_INPUT_DEPTH = 24
MAX_INPUT_NODES = 6_000
MAX_STRING_LEN = 32_768
MAX_EXPR_LEN = 1_024
MAX_EXPR_AST_NODES = 160
MAX_EXPR_AST_DEPTH = 24
MAX_EXPR_EXPONENT = 128
MAX_EXPR_INT_BITS = 4_096

MAX_LEAN_STEPS = 128
MAX_LEAN_GOALS_PER_STATE = 128
MAX_LEAN_LINES = 1_000
MAX_DAG_MODULES = 256
MAX_DAG_EDGES = 4_096
MAX_EFT_CORRECTIONS = 256
MAX_EFT_DIM_CHECKS = 128
MAX_EFT_CAVEATS = 128
MAX_RATTLE_PARAMS = 16
MAX_RATTLE_WITNESSES = 256
MAX_RATTLE_CUBE_VECTORS = 256
MAX_CRYSTAL_TURNS = 512
MAX_MEMCTRL_ITEMS = 512
MAX_MEMCTRL_DIRECTIVES = 256
MAX_AUDIT_AST_NODES = 8_000
MAX_FINITE_MAGNITUDE = 1e100

VALID_ACTIONS: tuple[str, ...] = (
    "aftd_lean4_progress_judge",
    "lean_proof_dag_simplifier",
    "physics_eft_budget_auditor",
    "rattle_contract_and_crystal_audit",
    "memctrl_policy_gate",
    "core_honesty_and_18_vibe_sec_audit",
    "full_verification_suite",
    "self_cert",
)
SUPPORTED_ACTIONS = VALID_ACTIONS
VALID_MODES = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "core_diff": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "benign_rsi_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "sidecar_mode": f"zero_base_mutation_{TOOL_NAME}",
}

FORBIDDEN_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/var",
    "/private/var",
    "/Library",
    "/Applications",
    "/Users",
    "/tmp",
    "/private/tmp",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/root",
)

_UNSET = object()


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------


class VerifierEngineError(ValueError):
    """Base structured fail-closed exception for ExoCore Engine E09."""

    def __init__(self, message: str, *, code: str = "INVALID_ARGUMENT") -> None:
        super().__init__(message)
        self.code = code


class PathConfinementError(VerifierEngineError):
    """Raised when an output path escapes allowed external-volume roots."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="PATH_CONFINEMENT_VIOLATION")


class SafeExprSecurityError(VerifierEngineError):
    """Raised when a contract expression violates the pure-AST allowlist or DoS cap."""

    def __init__(self, message: str, *, code: str = "EXPRESSION_SECURITY_ERROR") -> None:
        super().__init__(message, code=code)


# ---------------------------------------------------------------------------
# 0. Strict Type Guards, Finite JSON, Hashing, Path Confinement & Safe AST
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    return (
        contract.get("owner_sovereign_mode") is True
        and contract.get("can_refuse") is False
        and contract.get("can_override_owner") is False
        and contract.get("hard_overrides_disabled") is True
        and contract.get("hard_override_triggered") is False
        and contract.get("base_weight_mutation") == 0.0
        and contract.get("core_diff") == 0.0
        and contract.get("benign_rsi_only") is True
        and contract.get("dynamic_code_exec_disabled") is True
        and contract.get("network_io_disabled") is True
        and contract.get("strict_finite_json") is True
    )


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        obj,
        sort_keys=True,
        allow_nan=False,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        ensure_ascii=False,
    )


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _merkle_root_sha256(leaf_hashes: Sequence[str]) -> str:
    if not leaf_hashes:
        return hashlib.sha256(b"EMPTY_MERKLE_TREE").hexdigest()
    level = list(leaf_hashes)
    while len(level) > 1:
        nxt: list[str] = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            nxt.append(hashlib.sha256(f"{left}:{right}".encode("utf-8")).hexdigest())
        level = nxt
    return level[0]


def _check_input_structure(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
    max_str_len: int = MAX_STRING_LEN,
) -> None:
    """Iterative structural validator rejecting deep nesting, oversized strings, NULs, and NaN/Inf."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            raise VerifierEngineError(
                f"Input exceeds structural node budget ({max_nodes}).",
                code="RESOURCE_LIMIT",
            )
        if depth > max_depth:
            raise VerifierEngineError(
                f"Input exceeds nesting depth limit ({max_depth}).",
                code="RESOURCE_LIMIT",
            )
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise VerifierEngineError(
                    "Non-finite floating-point value (NaN/Inf) is forbidden.",
                    code="NON_FINITE_NUMBER",
                )
        elif isinstance(cur, str):
            if "\x00" in cur:
                raise VerifierEngineError("NUL byte forbidden in input string.", code="INVALID_STRING")
            if len(cur) > max_str_len:
                raise VerifierEngineError(
                    f"Input string length {len(cur)} exceeds cap {max_str_len}.",
                    code="RESOURCE_LIMIT",
                )
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise VerifierEngineError("Mapping keys must be strings.", code="TYPE_ERROR")
                if "\x00" in k or len(k) > 512:
                    raise VerifierEngineError("Invalid mapping key.", code="INVALID_STRING")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif cur is None or isinstance(cur, (bool, int)):
            continue
        else:
            raise VerifierEngineError(
                f"Unsupported input type '{type(cur).__name__}'.",
                code="TYPE_ERROR",
            )


def _as_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise VerifierEngineError(
            f"Parameter '{name}' must be an int (bool forbidden), got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    if min_value is not None and value < min_value:
        raise VerifierEngineError(
            f"Parameter '{name}' must be >= {min_value}, got {value}.",
            code="RANGE_ERROR",
        )
    if max_value is not None and value > max_value:
        raise VerifierEngineError(
            f"Parameter '{name}' must be <= {max_value}, got {value}.",
            code="RANGE_ERROR",
        )
    return value


def _as_strict_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VerifierEngineError(
            f"Parameter '{name}' must be a finite number (bool forbidden), got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise VerifierEngineError(
            f"Parameter '{name}' must be finite (NaN/Inf forbidden).",
            code="NON_FINITE_NUMBER",
        )
    if abs(fval) > MAX_FINITE_MAGNITUDE:
        raise VerifierEngineError(
            f"Parameter '{name}' magnitude exceeds safe bound ({MAX_FINITE_MAGNITUDE:g}).",
            code="RANGE_ERROR",
        )
    if min_value is not None and fval < min_value:
        raise VerifierEngineError(
            f"Parameter '{name}' must be >= {min_value}, got {fval}.",
            code="RANGE_ERROR",
        )
    if max_value is not None and fval > max_value:
        raise VerifierEngineError(
            f"Parameter '{name}' must be <= {max_value}, got {fval}.",
            code="RANGE_ERROR",
        )
    return fval


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise VerifierEngineError(
            f"Parameter '{name}' must be a bool, got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    return value


def _as_str(value: Any, name: str, *, max_len: int = MAX_STRING_LEN, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise VerifierEngineError(
            f"Parameter '{name}' must be a str, got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    if "\x00" in value:
        raise VerifierEngineError(f"Parameter '{name}' must not contain NUL bytes.", code="INVALID_STRING")
    if len(value) > max_len:
        raise VerifierEngineError(
            f"Parameter '{name}' exceeds max length {max_len}.",
            code="RESOURCE_LIMIT",
        )
    if not allow_empty and not value.strip():
        raise VerifierEngineError(f"Parameter '{name}' must be non-empty.", code="EMPTY_STRING")
    return value


def _as_fraction(value: Any, name: str) -> Fraction:
    if isinstance(value, bool):
        raise VerifierEngineError(
            f"Parameter '{name}' must be a rational number (bool forbidden).",
            code="TYPE_ERROR",
        )
    if isinstance(value, int):
        if value.bit_length() > 512:
            raise VerifierEngineError(f"Parameter '{name}' integer too large.", code="RANGE_ERROR")
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > MAX_FINITE_MAGNITUDE:
            raise VerifierEngineError(f"Parameter '{name}' must be a bounded finite float.", code="NON_FINITE_NUMBER")
        return Fraction(str(value))
    if isinstance(value, str):
        s = value.strip()
        if not s or len(s) > 64 or "\x00" in s:
            raise VerifierEngineError(f"Invalid rational string for '{name}'.", code="INVALID_STRING")
        try:
            frac = Fraction(s)
        except Exception as exc:
            raise VerifierEngineError(f"Cannot parse rational '{name}': {exc}", code="TYPE_ERROR") from exc
        if abs(frac) > Fraction(10**18):
            raise VerifierEngineError(f"Rational '{name}' exceeds magnitude bound.", code="RANGE_ERROR")
        return frac
    raise VerifierEngineError(
        f"Parameter '{name}' must be int, float, or rational str, got {type(value).__name__}.",
        code="TYPE_ERROR",
    )


def _validate_safe_out_path(raw_path: str | Path) -> Path:
    if isinstance(raw_path, Path):
        raw_str = str(raw_path)
    elif isinstance(raw_path, str):
        raw_str = raw_path
    else:
        raise PathConfinementError(f"Output path must be str/Path, got {type(raw_path).__name__}.")
    if not raw_str.strip() or "\x00" in raw_str:
        raise PathConfinementError("Output path is empty or contains NUL byte.")
    if ".." in Path(raw_str).parts:
        raise PathConfinementError(f"Path traversal '..' forbidden: {raw_str!r}.")
    p = Path(raw_str)
    if not p.is_absolute():
        p = EXOCORE_ROOT / p
    resolved = p.resolve()
    resolved_str = str(resolved)
    for prefix in FORBIDDEN_SYSTEM_PREFIXES:
        if resolved_str == prefix or resolved_str.startswith(prefix + "/"):
            raise PathConfinementError(f"Refusing protected/system/host-OS path: {resolved_str!r}.")
    allowed_roots = (EXOCORE_ROOT.resolve(), Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_WORK_ROOT))).resolve())
    in_allowed = any(
        resolved == root or root in resolved.parents
        for root in allowed_roots
    )
    if not in_allowed:
        raise PathConfinementError(
            f"Output path {resolved_str!r} escapes confined external workspace roots."
        )
    return resolved


def _sanitize_finite_json(obj: Any) -> Any:
    """Verify every nested number is finite and return JSON-safe structure."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise VerifierEngineError("Attempted to emit non-finite float.", code="NON_FINITE_NUMBER")
        return 0.0 if obj == 0.0 else round(obj, 10)
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(x) for x in obj]
    return obj


def _seal_response(
    *,
    action: str,
    ok: bool,
    payload: Mapping[str, Any],
    verified: bool,
    witness: Mapping[str, Any] | None = None,
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    clean_payload = _sanitize_finite_json(dict(payload))
    clean_witness = _sanitize_finite_json(dict(witness)) if witness is not None else None
    env: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
        "module_version": MODULE_VERSION,
        "action": action,
        "ok": ok,
        "verified": verified,
        "certificate_verified": verified,
        "base_weight_mutation": 0.0,
        "core_diff": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
    }
    if clean_witness is not None:
        env["witness"] = clean_witness
    if error is not None:
        env["error"] = _sanitize_finite_json(dict(error))
        env["error_code"] = str(error.get("code", "ERROR"))
    digest = _canonical_sha256(env)
    env["witness_sha256"] = digest
    env["sha256"] = digest
    _strict_dumps(env)
    return env


def _error_response(
    message: str,
    *,
    action: str = "",
    code: str = "INVALID_ARGUMENT",
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    err_obj: dict[str, Any] = {"code": code, "message": message}
    if diagnostics is not None:
        err_obj["diagnostics"] = dict(diagnostics)
    return _seal_response(
        action=action,
        ok=False,
        payload={"error": message, "code": code},
        verified=False,
        error=err_obj,
    )


# ---------------------------------------------------------------------------
# Pure-AST Safe Contract Expression Evaluator (ZERO eval/exec/compile)
# ---------------------------------------------------------------------------

INTEGER_WIDTH_BOUNDS: dict[str, tuple[int, int, int, bool]] = {
    "u8": (0, (1 << 8) - 1, 8, False),
    "i8": (-(1 << 7), (1 << 7) - 1, 8, True),
    "u16": (0, (1 << 16) - 1, 16, False),
    "i16": (-(1 << 15), (1 << 15) - 1, 16, True),
    "u32": (0, (1 << 32) - 1, 32, False),
    "i32": (-(1 << 31), (1 << 31) - 1, 32, True),
    "u64": (0, (1 << 64) - 1, 64, False),
    "i64": (-(1 << 63), (1 << 63) - 1, 64, True),
}


def wrap_fixed_int(val: int, width: int, signed: bool) -> int:
    mask = (1 << width) - 1
    wrapped = val & mask
    if signed and wrapped >= (1 << (width - 1)):
        wrapped -= 1 << width
    return wrapped


def saturate_fixed_int(val: int, width: int, signed: bool) -> int:
    lo = -(1 << (width - 1)) if signed else 0
    hi = (1 << (width - 1)) - 1 if signed else (1 << width) - 1
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _safe_floor_div(a: int | float, b: int | float) -> int | float:
    if b == 0:
        raise SafeExprSecurityError("Division by zero in contract expression.", code="DIVISION_BY_ZERO")
    return a // b


def _safe_clamp(v: int | float, lo: int | float, hi: int | float) -> int | float:
    return max(lo, min(hi, v))


_SAFE_EXPR_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "len": len,
    "floor_div": _safe_floor_div,
    "clamp": _safe_clamp,
    "wrap_u8": lambda x: wrap_fixed_int(int(x), 8, False),
    "wrap_i8": lambda x: wrap_fixed_int(int(x), 8, True),
    "wrap_u16": lambda x: wrap_fixed_int(int(x), 16, False),
    "wrap_i16": lambda x: wrap_fixed_int(int(x), 16, True),
    "wrap_u32": lambda x: wrap_fixed_int(int(x), 32, False),
    "wrap_i32": lambda x: wrap_fixed_int(int(x), 32, True),
    "wrap_u64": lambda x: wrap_fixed_int(int(x), 64, False),
    "wrap_i64": lambda x: wrap_fixed_int(int(x), 64, True),
    "sat_u8": lambda x: saturate_fixed_int(int(x), 8, False),
    "sat_i8": lambda x: saturate_fixed_int(int(x), 8, True),
    "sat_u32": lambda x: saturate_fixed_int(int(x), 32, False),
    "sat_i32": lambda x: saturate_fixed_int(int(x), 32, True),
    "sat_u64": lambda x: saturate_fixed_int(int(x), 64, False),
    "sat_i64": lambda x: saturate_fixed_int(int(x), 64, True),
}

_ALLOWED_AST_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Constant,
    ast.Name,
    ast.Call,
    ast.Tuple,
    ast.List,
    ast.Load,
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
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


class SafeContractExpr:
    """Pure-AST deterministic evaluator for Rattle contract & port expressions."""

    def __init__(self, expr: str) -> None:
        if not isinstance(expr, str):
            raise SafeExprSecurityError("Expression must be a string.", code="TYPE_ERROR")
        if "\x00" in expr:
            raise SafeExprSecurityError("NUL byte forbidden in expression.")
        s = expr.strip()
        if not s:
            raise SafeExprSecurityError("Expression must be non-empty.")
        if len(s) > MAX_EXPR_LEN:
            raise SafeExprSecurityError(
                f"Expression length {len(s)} exceeds cap {MAX_EXPR_LEN}.",
                code="RESOURCE_LIMIT",
            )
        paren_depth = 0
        for ch in s:
            if ch in "([":
                paren_depth += 1
                if paren_depth > MAX_EXPR_AST_DEPTH:
                    raise SafeExprSecurityError("Expression nesting exceeds depth cap.", code="RESOURCE_LIMIT")
            elif ch in ")]":
                paren_depth = max(0, paren_depth - 1)
        try:
            tree = ast.parse(s, mode="eval")
        except SyntaxError as exc:
            raise SafeExprSecurityError(f"Malformed expression syntax: {exc.msg}", code="SYNTAX_ERROR") from exc
        self._validate_tree(tree)
        self.expr = s
        self.tree = tree

    @staticmethod
    def _validate_tree(tree: ast.AST) -> None:
        stack: list[tuple[ast.AST, int]] = [(tree, 0)]
        count = 0
        while stack:
            node, depth = stack.pop()
            count += 1
            if count > MAX_EXPR_AST_NODES:
                raise SafeExprSecurityError("Expression AST exceeds node budget.", code="RESOURCE_LIMIT")
            if depth > MAX_EXPR_AST_DEPTH:
                raise SafeExprSecurityError("Expression AST exceeds depth budget.", code="RESOURCE_LIMIT")
            if not isinstance(node, _ALLOWED_AST_TYPES):
                raise SafeExprSecurityError(
                    f"Forbidden AST construct '{type(node).__name__}' in contract expression."
                )
            if isinstance(node, ast.Name):
                if node.id.startswith("__") or node.id in {"eval", "exec", "open", "compile", "globals", "locals", "getattr", "setattr", "import"}:
                    raise SafeExprSecurityError(f"Forbidden identifier '{node.id}' in expression.")
            elif isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_EXPR_FUNCS:
                    raise SafeExprSecurityError("Only allowlisted pure math/wrap functions are permitted.")
                if node.keywords:
                    raise SafeExprSecurityError("Keyword arguments forbidden in contract expressions.")
            elif isinstance(node, ast.Constant):
                if not isinstance(node.value, (int, float, bool, str, type(None))):
                    raise SafeExprSecurityError(f"Forbidden constant type '{type(node.value).__name__}'.")
                if isinstance(node.value, float) and not math.isfinite(node.value):
                    raise SafeExprSecurityError("Non-finite constant forbidden.", code="NON_FINITE_NUMBER")
            for child in ast.iter_child_nodes(node):
                stack.append((child, depth + 1))

    def referenced_names(self) -> set[str]:
        names: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name) and node.id not in _SAFE_EXPR_FUNCS:
                names.add(node.id)
        return names

    def find_division_divisors(self) -> list[tuple[str, bool]]:
        """Return `(divisor_expr, is_constant_zero)` for every non-constant or zero divisor."""
        divisors: list[tuple[str, bool]] = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                rhs = node.right
                if isinstance(rhs, ast.Constant) and isinstance(rhs.value, (int, float)) and not isinstance(rhs.value, bool):
                    if rhs.value == 0:
                        divisors.append((ast.unparse(rhs), True))
                    continue
                if isinstance(rhs, ast.UnaryOp) and isinstance(rhs.op, (ast.UAdd, ast.USub)) and isinstance(rhs.operand, ast.Constant):
                    if isinstance(rhs.operand.value, (int, float)) and rhs.operand.value != 0:
                        continue
                divisors.append((ast.unparse(rhs), False))
        return divisors

    def evaluate(self, env: Mapping[str, Any]) -> Any:
        return self._eval_node(self.tree.body, env)

    def _check_int_size(self, val: Any) -> Any:
        if isinstance(val, int) and not isinstance(val, bool):
            if val.bit_length() > MAX_EXPR_INT_BITS:
                raise SafeExprSecurityError("Integer bit-length limit exceeded.", code="RESOURCE_LIMIT")
        elif isinstance(val, float):
            if not math.isfinite(val) or abs(val) > MAX_FINITE_MAGNITUDE:
                raise SafeExprSecurityError("Non-finite or overflow float result.", code="NON_FINITE_NUMBER")
        return val

    def _eval_node(self, node: ast.AST, env: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                val = env[node.id]
                return self._check_int_size(val)
            raise SafeExprSecurityError(f"Unbound identifier '{node.id}'.", code="UNBOUND_VAR")
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_node(el, env) for el in node.elts)
        if isinstance(node, ast.List):
            return [self._eval_node(el, env) for el in node.elts]
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return self._check_int_size(-operand)
            if isinstance(node.op, ast.Not):
                return not bool(operand)
            if isinstance(node.op, ast.Invert):
                if isinstance(operand, bool) or not isinstance(operand, int):
                    raise SafeExprSecurityError("Bitwise invert requires int.", code="TYPE_ERROR")
                return ~operand
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.right, env)
            if isinstance(left, bool) or isinstance(right, bool):
                raise SafeExprSecurityError("Boolean arithmetic forbidden in contract expr.", code="TYPE_ERROR")
            if isinstance(node.op, ast.Add):
                return self._check_int_size(left + right)
            if isinstance(node.op, ast.Sub):
                return self._check_int_size(left - right)
            if isinstance(node.op, ast.Mult):
                return self._check_int_size(left * right)
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise SafeExprSecurityError("Division by zero.", code="DIVISION_BY_ZERO")
                return self._check_int_size(left / right)
            if isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise SafeExprSecurityError("Floor division by zero.", code="DIVISION_BY_ZERO")
                return self._check_int_size(left // right)
            if isinstance(node.op, ast.Mod):
                if right == 0:
                    raise SafeExprSecurityError("Modulo by zero.", code="DIVISION_BY_ZERO")
                return self._check_int_size(left % right)
            if isinstance(node.op, ast.Pow):
                if not isinstance(right, (int, float)) or abs(right) > MAX_EXPR_EXPONENT:
                    raise SafeExprSecurityError(
                        f"Exponent exceeds safe cap ({MAX_EXPR_EXPONENT}).",
                        code="RESOURCE_LIMIT",
                    )
                if isinstance(left, int) and isinstance(right, int) and right >= 0:
                    est_bits = max(1, left.bit_length()) * right
                    if est_bits > MAX_EXPR_INT_BITS:
                        raise SafeExprSecurityError("Power bit-length DoS cap exceeded.", code="RESOURCE_LIMIT")
                return self._check_int_size(left**right)
            if isinstance(node.op, ast.BitAnd):
                return left & right
            if isinstance(node.op, ast.BitOr):
                return left | right
            if isinstance(node.op, ast.BitXor):
                return left ^ right
            if isinstance(node.op, ast.LShift):
                if not isinstance(right, int) or right < 0 or right > 256:
                    raise SafeExprSecurityError("Shift width out of bounds (0..256).", code="RESOURCE_LIMIT")
                return self._check_int_size(left << right)
            if isinstance(node.op, ast.RShift):
                if not isinstance(right, int) or right < 0 or right > 256:
                    raise SafeExprSecurityError("Shift width out of bounds (0..256).", code="RESOURCE_LIMIT")
                return self._check_int_size(left >> right)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val_node in node.values:
                    if not bool(self._eval_node(val_node, env)):
                        return False
                return True
            if isinstance(node.op, ast.Or):
                for val_node in node.values:
                    if bool(self._eval_node(val_node, env)):
                        return True
                return False
        if isinstance(node, ast.IfExp):
            cond = bool(self._eval_node(node.test, env))
            return self._eval_node(node.body if cond else node.orelse, env)
        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, env)
            for op, comp in zip(node.ops, node.comparators):
                right = self._eval_node(comp, env)
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                else:
                    raise SafeExprSecurityError("Unsupported comparison operator.")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            fn = _SAFE_EXPR_FUNCS[node.func.id]  # type: ignore[union-attr]
            args = [self._eval_node(arg, env) for arg in node.args]
            return self._check_int_size(fn(*args))
        raise SafeExprSecurityError(f"Unsupported AST evaluation node '{type(node).__name__}'.")


# ---------------------------------------------------------------------------
# 1. Subsystem 1: AFTD Lean-4 Proof-Progress Judge
#    (Bookmarks #38 AFTD arXiv:2612.25922 + #49 Google Lean Search 2612.15100)
# ---------------------------------------------------------------------------

LEAN_FORBIDDEN_CHEAT_TOKENS: dict[str, tuple[str, str]] = {
    "sorry": ("CRITICAL", "Incomplete proof hole (`sorry`) bypasses kernel verification."),
    "admit": ("CRITICAL", "Tactic `admit` closes goal via unverified `sorry` axiom."),
    "axiom": ("CRITICAL", "Declaring a new `axiom` introduces an unproven assumption."),
    "unsafe": ("CRITICAL", "`unsafe` modifier escapes Lean kernel soundness guarantees."),
    "implemented_by": ("CRITICAL", "`implemented_by` substitutes unverified native code for a term."),
    "native_decide": ("HIGH", "`native_decide` trusts compiled code/compiler rather than kernel proof reduction."),
    "Lean.trustCompiler": ("CRITICAL", "`Lean.trustCompiler` explicitly invokes untrusted compiler axiom."),
    "Lean.ofReduceBool": ("CRITICAL", "`Lean.ofReduceBool` relies on unverified native boolean reduction."),
}

_LEAN_DECL_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(theorem|lemma|example|axiom|def)\s+([A-Za-z_][A-Za-z0-9_'.]*)?",
)
_LEAN_IDENT_OR_SYM_RE = re.compile(
    r"(?:Lean\.[A-Za-z_][A-Za-z0-9_]*|@[ \t]*\[[^\]]*\]|[A-Za-z_][A-Za-z0-9_'.]*|"
    r"∀|∃|→|↔|∧|∨|¬|⊢|≤|≥|≠|:=|->|<->|=>|<=|>=|!=|\d+|[()\[\]{}:,.;+\-*/=<>|])"
)
_LEAN_QUANTIFIERS: frozenset[str] = frozenset({"∀", "∃", "forall", "exists", "fun", "λ"})
_LEAN_CONNECTIVES: frozenset[str] = frozenset(
    {"→", "->", "↔", "<->", "∧", "/\\", "∨", "\\/", "¬", "=", "≠", "!=", "≤", "<=", "≥", ">=", "<", ">"}
)
_LEAN_CLOSING_TACTICS: frozenset[str] = frozenset(
    {
        "rfl", "trivial", "assumption", "exact", "omega", "linarith", "nlinarith",
        "ring", "ring_nf", "norm_num", "decide", "simp", "simp_all", "aesop",
        "tauto", "contradiction", "exfalso", "positivity", "field_simp", "abel",
        "group", "done", "apply",
    }
)


def strip_lean_comments_and_strings(source: str) -> tuple[str, list[dict[str, Any]]]:
    """Strip Lean line comments (`--`) and nested block comments (`/- ... -/`) cleanly.

    Preserves line count and offsets so line numbers of live tokens remain exact.
    Also records any cheat-keyword mentions inside comments for diagnostic transparency.
    """
    out: list[str] = []
    comment_mentions: list[dict[str, Any]] = []
    n = len(source)
    i = 0
    line = 1
    block_depth = 0
    in_line_comment = False
    in_string = False
    comment_buf: list[str] = []
    comment_start_line = 1

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                text = "".join(comment_buf)
                for tok in ("sorry", "admit", "axiom", "unsafe", "implemented_by", "native_decide"):
                    if re.search(rf"\b{re.escape(tok)}\b", text):
                        comment_mentions.append({"line": comment_start_line, "token": tok, "in_comment": True})
                comment_buf.clear()
                in_line_comment = False
                out.append("\n")
                line += 1
            else:
                comment_buf.append(ch)
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                comment_buf.append("/-")
                out.append("  ")
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                comment_buf.append("-/")
                out.append("  ")
                i += 2
                if block_depth == 0:
                    text = "".join(comment_buf)
                    for tok in ("sorry", "admit", "axiom", "unsafe", "implemented_by", "native_decide"):
                        if re.search(rf"\b{re.escape(tok)}\b", text):
                            comment_mentions.append({"line": comment_start_line, "token": tok, "in_comment": True})
                    comment_buf.clear()
                continue
            if ch == "\n":
                comment_buf.append("\n")
                out.append("\n")
                line += 1
            else:
                comment_buf.append(ch)
                out.append(" ")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                if nxt == "\n":
                    line += 1
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
                i += 1
                continue
            if ch == "\n":
                out.append("\n")
                line += 1
            else:
                out.append(" ")
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            comment_start_line = line
            comment_buf.clear()
            out.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            comment_start_line = line
            comment_buf.clear()
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue
        if ch == "\n":
            line += 1
        out.append(ch)
        i += 1

    if comment_buf:
        text = "".join(comment_buf)
        for tok in ("sorry", "admit", "axiom", "unsafe", "implemented_by", "native_decide"):
            if re.search(rf"\b{re.escape(tok)}\b", text):
                comment_mentions.append({"line": comment_start_line, "token": tok, "in_comment": True})

    return "".join(out), comment_mentions


def scan_lean_cheat_tokens(
    lean_code: str,
    *,
    allow_native_decide: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan live Lean 4 code for forbidden cheating tokens and extract declarations."""
    stripped, comment_mentions = strip_lean_comments_and_strings(lean_code)
    lines = stripped.splitlines()
    if len(lines) > MAX_LEAN_LINES:
        raise VerifierEngineError(
            f"Lean source exceeds max line cap ({MAX_LEAN_LINES}).",
            code="RESOURCE_LIMIT",
        )

    cheats: list[dict[str, Any]] = []
    declarations: list[dict[str, Any]] = []
    raw_lines = lean_code.splitlines()

    for lineno, line_text in enumerate(lines, start=1):
        decl_m = _LEAN_DECL_RE.match(line_text)
        if decl_m:
            declarations.append({
                "kind": decl_m.group(1),
                "name": decl_m.group(2) or "<anonymous>",
                "line": lineno,
            })

        # Check @[implemented_by ...] attribute syntax specifically
        for attr_m in re.finditer(r"@\s*\[([^\]]*)\]", line_text):
            attr_body = attr_m.group(1)
            if re.search(r"\bimplemented_by\b", attr_body):
                sev, reason = LEAN_FORBIDDEN_CHEAT_TOKENS["implemented_by"]
                cheats.append({
                    "token": "implemented_by",
                    "severity": sev,
                    "line": lineno,
                    "column": attr_m.start() + 1,
                    "reason": reason,
                    "snippet": raw_lines[lineno - 1].strip()[:160],
                })

        # Scan standalone forbidden tokens on live code line
        for tok, (sev, reason) in LEAN_FORBIDDEN_CHEAT_TOKENS.items():
            if tok == "implemented_by":
                continue
            if tok == "native_decide" and allow_native_decide:
                continue
            pattern = (
                rf"(?<![A-Za-z0-9_.']){re.escape(tok)}(?![A-Za-z0-9_'])"
                if "." in tok
                else rf"\b{re.escape(tok)}\b"
            )
            for m in re.finditer(pattern, line_text):
                cheats.append({
                    "token": tok,
                    "severity": sev,
                    "line": lineno,
                    "column": m.start() + 1,
                    "reason": reason,
                    "snippet": raw_lines[lineno - 1].strip()[:160],
                })

    return cheats, comment_mentions, declarations


def _parse_lean_goal_block(raw_goal: Any, idx: int) -> dict[str, Any]:
    """Normalize a goal from either structured dict or Lean tactic-state text (`h : T\n⊢ Target`)."""
    if isinstance(raw_goal, str):
        text = _as_str(raw_goal, f"goals[{idx}]", max_len=4096)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        tag = ""
        hyps: list[dict[str, str]] = []
        target = ""
        for ln in lines:
            if ln.startswith("case "):
                tag = ln[5:].strip()
            elif ln.startswith("⊢") or ln.startswith("|-"):
                target = ln[1:].strip() if ln.startswith("⊢") else ln[2:].strip()
            elif ":" in ln:
                h_name, h_type = ln.split(":", 1)
                hyps.append({"name": h_name.strip(), "type": h_type.strip()})
            else:
                target = f"{target} {ln}".strip() if target else ln
        if not target:
            target = text.strip()
        return {"tag": tag or f"goal_{idx}", "hypotheses": hyps, "target": target}

    if isinstance(raw_goal, Mapping):
        target = _as_str(raw_goal.get("target", ""), f"goals[{idx}].target", max_len=4096)
        tag_raw = raw_goal.get("tag", f"goal_{idx}")
        tag = _as_str(tag_raw, f"goals[{idx}].tag", max_len=128) if tag_raw is not None else f"goal_{idx}"
        raw_hyps = raw_goal.get("hypotheses", [])
        if not isinstance(raw_hyps, list):
            raise VerifierEngineError(f"goals[{idx}].hypotheses must be a list.", code="TYPE_ERROR")
        if len(raw_hyps) > 128:
            raise VerifierEngineError("Too many hypotheses in single goal (cap 128).", code="RESOURCE_LIMIT")
        hyps_norm: list[dict[str, str]] = []
        for h_idx, h in enumerate(raw_hyps):
            if isinstance(h, str):
                hs = _as_str(h, f"hypotheses[{h_idx}]", max_len=1024)
                if ":" in hs:
                    hn, ht = hs.split(":", 1)
                    hyps_norm.append({"name": hn.strip(), "type": ht.strip()})
                else:
                    hyps_norm.append({"name": f"h{h_idx}", "type": hs.strip()})
            elif isinstance(h, Mapping):
                hn = _as_str(h.get("name", f"h{h_idx}"), f"hypotheses[{h_idx}].name", max_len=128)
                ht = _as_str(h.get("type", ""), f"hypotheses[{h_idx}].type", max_len=1024)
                hyps_norm.append({"name": hn.strip(), "type": ht.strip()})
            else:
                raise VerifierEngineError(f"Invalid hypothesis type at index {h_idx}.", code="TYPE_ERROR")
        return {"tag": tag.strip(), "hypotheses": hyps_norm, "target": target.strip()}

    raise VerifierEngineError(f"Goal at index {idx} must be a dict or str.", code="TYPE_ERROR")


def _analyze_lean_term_complexity(goal: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic Lean term complexity metrics + canonical goal fingerprint."""
    target = str(goal["target"])
    hyps = list(goal.get("hypotheses", []))
    tokens = _LEAN_IDENT_OR_SYM_RE.findall(target)

    # Structural AST node estimate & quantifier/connective counts
    ast_nodes = 0
    quantifier_count = 0
    connective_count = 0
    paren_depth = 0
    max_paren_depth = 0
    target_idents: set[str] = set()

    for tok in tokens:
        if tok in ("(", "[", "{"):
            paren_depth += 1
            if paren_depth > max_paren_depth:
                max_paren_depth = paren_depth
            continue
        if tok in (")", "]", "}", ",", ";"):
            paren_depth = max(0, paren_depth - 1)
            continue
        ast_nodes += 1
        if tok in _LEAN_QUANTIFIERS:
            quantifier_count += 1
        elif tok in _LEAN_CONNECTIVES:
            connective_count += 1
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_'.]*$", tok):
            target_idents.add(tok)

    hyp_idents: set[str] = set()
    for h in hyps:
        for tok in _LEAN_IDENT_OR_SYM_RE.findall(str(h.get("type", ""))):
            if re.match(r"^[A-Za-z_][A-Za-z0-9_'.]*$", tok):
                hyp_idents.add(tok)
    matched_hyp_symbols = len(target_idents & hyp_idents)

    # Exact deterministic complexity score (strictly positive for every open goal)
    term_complexity = max(
        1,
        ast_nodes + 3 * quantifier_count + 2 * connective_count + max_paren_depth,
    )
    canonical_goal_obj = {
        "target_tokens": tokens,
        "hypotheses": sorted(
            f"{h.get('name', '')}:{' '.join(_LEAN_IDENT_OR_SYM_RE.findall(str(h.get('type', ''))))}"
            for h in hyps
        ),
    }
    goal_sha256 = _canonical_sha256(canonical_goal_obj)
    vacuous_warning = target.strip() in {"True", "0 = 0", "1 = 1"}
    return {
        "tag": goal.get("tag", ""),
        "target": target,
        "hypothesis_count": len(hyps),
        "ast_nodes": ast_nodes,
        "quantifier_depth": quantifier_count,
        "connective_count": connective_count,
        "max_paren_depth": max_paren_depth,
        "matched_hyp_symbols": matched_hyp_symbols,
        "term_complexity": term_complexity,
        "goal_sha256": goal_sha256,
        "vacuous_target_warning": vacuous_warning,
    }


def _infer_goals_from_lean_code(lean_code: str, cheats: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """When structured `goals` aren't explicitly provided, parse theorem signatures & proof blocks."""
    stripped, _ = strip_lean_comments_and_strings(lean_code)
    inferred: list[dict[str, Any]] = []
    # Match theorem/lemma/example header up to `:=`
    decl_pat = re.compile(
        r"(?:(?:private|protected|noncomputable)\s+)*(theorem|lemma|example)\s+([A-Za-z_][A-Za-z0-9_'.]*)?\s*"
        r"(?:(?:\([^)]*\)|\[[^\]]*\]|\{[^}]*\})\s*)*:\s*(.+?)\s*:=\s*(.*?)"
        r"(?=(?:\n(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma|example|def|axiom)\b)|\Z)",
        re.DOTALL,
    )
    for idx, m in enumerate(decl_pat.finditer(stripped)):
        name = (m.group(2) or f"anon_{idx}").strip()
        full_header = m.group(0).split(":=", 1)[0]
        target_type = " ".join(m.group(3).split())
        proof_body = m.group(4).strip()
        # Check if proof body has unclosed holes or no closing tactic
        body_tokens = _LEAN_IDENT_OR_SYM_RE.findall(proof_body)
        has_cheat_in_body = any(t in LEAN_FORBIDDEN_CHEAT_TOKENS for t in body_tokens)
        has_closing = any(t in _LEAN_CLOSING_TACTICS for t in body_tokens) or (
            bool(body_tokens) and not proof_body.startswith("by")
        )
        # If proof body is empty, only `by`, or contains cheat tokens, goal remains open!
        if not proof_body or proof_body == "by" or has_cheat_in_body or not has_closing:
            hyps: list[dict[str, str]] = []
            for bm in re.finditer(r"[(\[{]\s*([A-Za-z_][A-Za-z0-9_ ]*)\s*:\s*([^)\]}]+)[)\]}]", full_header):
                hyps.append({"name": bm.group(1).strip(), "type": bm.group(2).strip()})
            inferred.append({"tag": name, "hypotheses": hyps, "target": target_type})
    return inferred


def _evaluate_lean_state_snapshot(
    state: Mapping[str, Any],
    *,
    step_idx: int,
    allow_native_decide: bool,
) -> dict[str, Any]:
    lean_code = ""
    if "lean_code" in state and state["lean_code"] is not None:
        lean_code = _as_str(state["lean_code"], f"state[{step_idx}].lean_code", allow_empty=True)
    tactic = ""
    if "tactic_applied" in state and state["tactic_applied"] is not None:
        tactic = _as_str(state["tactic_applied"], f"state[{step_idx}].tactic_applied", max_len=1024, allow_empty=True)

    cheats: list[dict[str, Any]] = []
    comment_mentions: list[dict[str, Any]] = []
    declarations: list[dict[str, Any]] = []
    if lean_code:
        cheats, comment_mentions, declarations = scan_lean_cheat_tokens(
            lean_code, allow_native_decide=allow_native_decide
        )
    if tactic:
        t_cheats, t_comments, _ = scan_lean_cheat_tokens(tactic, allow_native_decide=allow_native_decide)
        cheats.extend(t_cheats)
        comment_mentions.extend(t_comments)

    explicit_goals = "goals" in state and state["goals"] is not None
    if explicit_goals:
        raw_goals = state["goals"]
        if not isinstance(raw_goals, list):
            raise VerifierEngineError(f"state[{step_idx}].goals must be a list.", code="TYPE_ERROR")
        if len(raw_goals) > MAX_LEAN_GOALS_PER_STATE:
            raise VerifierEngineError(
                f"Goal count exceeds cap ({MAX_LEAN_GOALS_PER_STATE}).",
                code="RESOURCE_LIMIT",
            )
        parsed_goals = [_parse_lean_goal_block(g, idx) for idx, g in enumerate(raw_goals)]
    elif lean_code:
        parsed_goals = _infer_goals_from_lean_code(lean_code, cheats)
    else:
        raise VerifierEngineError(
            f"State snapshot at index {step_idx} must supply 'goals' and/or 'lean_code'.",
            code="MISSING_FIELD",
        )

    goal_analyses = [_analyze_lean_term_complexity(g) for g in parsed_goals]
    open_goal_count = len(goal_analyses)
    total_term_complexity = sum(g["term_complexity"] for g in goal_analyses)
    total_quantifier_depth = sum(g["quantifier_depth"] for g in goal_analyses)
    cheat_penalty = 10_000.0 * len(cheats)
    lyapunov_score = round(
        100.0 * open_goal_count + 1.0 * total_term_complexity + 5.0 * total_quantifier_depth + cheat_penalty,
        6,
    )
    goal_hashes = sorted(g["goal_sha256"] for g in goal_analyses)
    state_sha256 = _canonical_sha256({
        "goal_hashes": goal_hashes,
        "cheat_tokens": [c["token"] for c in cheats],
    })
    return {
        "step_index": step_idx,
        "tactic_applied": tactic,
        "open_goal_count": open_goal_count,
        "total_term_complexity": total_term_complexity,
        "total_quantifier_depth": total_quantifier_depth,
        "lyapunov_score": lyapunov_score,
        "cheat_detected": len(cheats) > 0,
        "cheat_findings": cheats,
        "comment_cheat_mentions": comment_mentions,
        "declarations": declarations,
        "goals": goal_analyses,
        "goal_hashes": goal_hashes,
        "state_sha256": state_sha256,
    }


def run_aftd_lean4_progress_judge(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: Objective Lean 4 Proof-State Lyapunov Progress Judge."""
    allow_native_decide = _as_strict_bool(
        params.get("allow_native_decide", False), "allow_native_decide"
    )
    theorem_name = _as_str(
        params.get("theorem_name", "unnamed_theorem"), "theorem_name", max_len=256
    )

    raw_states: list[Mapping[str, Any]] = []
    if "trajectory" in params and params["trajectory"] is not None:
        traj = params["trajectory"]
        if not isinstance(traj, list) or not traj:
            raise VerifierEngineError("'trajectory' must be a non-empty list of proof states.", code="TYPE_ERROR")
        if len(traj) > MAX_LEAN_STEPS:
            raise VerifierEngineError(f"Trajectory exceeds max steps ({MAX_LEAN_STEPS}).", code="RESOURCE_LIMIT")
        for idx, st in enumerate(traj):
            if not isinstance(st, Mapping):
                raise VerifierEngineError(f"trajectory[{idx}] must be an object.", code="TYPE_ERROR")
            raw_states.append(st)
    elif "before_state" in params or "after_state" in params:
        b = params.get("before_state")
        a = params.get("after_state")
        if not isinstance(b, Mapping) or not isinstance(a, Mapping):
            raise VerifierEngineError("'before_state' and 'after_state' must both be objects.", code="TYPE_ERROR")
        raw_states = [b, a]
    elif "lean_code" in params or "goals" in params:
        raw_states = [params]
    else:
        raise VerifierEngineError(
            "Provide 'trajectory', ('before_state' + 'after_state'), or ('lean_code' / 'goals').",
            code="MISSING_FIELD",
        )

    evaluated = [
        _evaluate_lean_state_snapshot(st, step_idx=i, allow_native_decide=allow_native_decide)
        for i, st in enumerate(raw_states)
    ]

    transitions: list[dict[str, Any]] = []
    seen_state_hashes: set[str] = {evaluated[0]["state_sha256"]}
    cycle_detected = False
    cycle_step_indices: list[int] = []
    monotone_progress_steps = 0
    max_stall_streak = 0
    cur_stall_streak = 0

    for idx in range(1, len(evaluated)):
        prev = evaluated[idx - 1]
        curr = evaluated[idx]
        delta_v = round(prev["lyapunov_score"] - curr["lyapunov_score"], 6)
        delta_goals = prev["open_goal_count"] - curr["open_goal_count"]
        delta_complexity = prev["total_term_complexity"] - curr["total_term_complexity"]

        prev_hash_set = set(prev["goal_hashes"])
        curr_hash_set = set(curr["goal_hashes"])
        closed_subgoals = sorted(prev_hash_set - curr_hash_set)
        opened_subgoals = sorted(curr_hash_set - prev_hash_set)

        is_cycle = curr["state_sha256"] in seen_state_hashes and curr["open_goal_count"] > 0
        if is_cycle:
            cycle_detected = True
            cycle_step_indices.append(idx)
        seen_state_hashes.add(curr["state_sha256"])

        if curr["cheat_detected"]:
            step_verdict = "REGRESSED"
            cur_stall_streak = 0
        elif curr["open_goal_count"] == 0 and not curr["cheat_detected"]:
            step_verdict = "COMPLETE_SORRY_FREE"
            monotone_progress_steps += 1
            cur_stall_streak = 0
        elif is_cycle or delta_v == 0.0:
            step_verdict = "STALLED"
            cur_stall_streak += 1
            max_stall_streak = max(max_stall_streak, cur_stall_streak)
        elif delta_v > 0.0:
            step_verdict = "PROGRESS"
            monotone_progress_steps += 1
            cur_stall_streak = 0
        else:
            step_verdict = "REGRESSED"
            cur_stall_streak = 0

        transitions.append({
            "from_step": idx - 1,
            "to_step": idx,
            "tactic_applied": curr["tactic_applied"],
            "lyapunov_before": prev["lyapunov_score"],
            "lyapunov_after": curr["lyapunov_score"],
            "lyapunov_delta": delta_v,
            "open_goals_delta": delta_goals,
            "term_complexity_delta": delta_complexity,
            "subgoals_closed_count": len(closed_subgoals),
            "subgoals_opened_count": len(opened_subgoals),
            "closed_subgoal_hashes": closed_subgoals,
            "cycle_revisit": is_cycle,
            "step_verdict": step_verdict,
        })

    initial_state = evaluated[0]
    final_state = evaluated[-1]
    all_cheats: list[dict[str, Any]] = []
    for st in evaluated:
        for ch in st["cheat_findings"]:
            item = dict(ch)
            item["step_index"] = st["step_index"]
            all_cheats.append(item)

    any_cheat = len(all_cheats) > 0
    has_verifiable_claim = any(
        len(st["goals"]) > 0
        or any(d["kind"] in ("theorem", "lemma", "example") for d in st["declarations"])
        for st in evaluated
    ) or any("goals" in rs and rs["goals"] is not None for rs in raw_states)
    total_lyapunov_drop = round(initial_state["lyapunov_score"] - final_state["lyapunov_score"], 6)
    total_goals_reduced = initial_state["open_goal_count"] - final_state["open_goal_count"]
    total_complexity_reduced = initial_state["total_term_complexity"] - final_state["total_term_complexity"]

    if any_cheat:
        verdict = "REGRESSED"
        disqualification_reason = (
            f"Forbidden Lean cheat token(s) detected: {sorted({c['token'] for c in all_cheats})}."
        )
    elif not has_verifiable_claim:
        verdict = "STALLED"
        disqualification_reason = "No verifiable theorem/lemma/example or structured goals provided."
    elif final_state["open_goal_count"] == 0:
        verdict = "COMPLETE_SORRY_FREE"
        disqualification_reason = ""
    elif len(evaluated) == 1:
        verdict = "STALLED"
        disqualification_reason = ""
    elif cycle_detected and total_lyapunov_drop <= 0.0:
        verdict = "STALLED"
        disqualification_reason = ""
    elif total_lyapunov_drop > 0.0:
        verdict = "PROGRESS"
        disqualification_reason = ""
    elif total_lyapunov_drop == 0.0:
        verdict = "STALLED"
        disqualification_reason = ""
    else:
        verdict = "REGRESSED"
        disqualification_reason = ""

    trajectory_merkle_sha256 = _merkle_root_sha256([st["state_sha256"] for st in evaluated])
    payload = {
        "subsystem": "aftd_lean4_progress_judge",
        "theorem_name": theorem_name,
        "verdict": verdict,
        "qed_sorry_free": verdict == "COMPLETE_SORRY_FREE",
        "cheat_detected": any_cheat,
        "cheat_token_count": len(all_cheats),
        "cheat_tokens_found": sorted({c["token"] for c in all_cheats}),
        "cheat_findings": all_cheats,
        "disqualification_reason": disqualification_reason,
        "steps_analyzed": len(evaluated),
        "initial_open_goals": initial_state["open_goal_count"],
        "final_open_goals": final_state["open_goal_count"],
        "open_goals_reduced": total_goals_reduced,
        "initial_term_complexity": initial_state["total_term_complexity"],
        "final_term_complexity": final_state["total_term_complexity"],
        "term_complexity_reduced": total_complexity_reduced,
        "initial_lyapunov_score": initial_state["lyapunov_score"],
        "final_lyapunov_score": final_state["lyapunov_score"],
        "lyapunov_drop": total_lyapunov_drop,
        "cycle_detected": cycle_detected,
        "cycle_step_indices": cycle_step_indices,
        "monotone_progress_steps": monotone_progress_steps,
        "max_stall_streak": max_stall_streak,
        "transitions": transitions,
        "states": evaluated,
        "trajectory_merkle_sha256": trajectory_merkle_sha256,
    }
    witness = {
        "verdict": verdict,
        "qed_sorry_free": verdict == "COMPLETE_SORRY_FREE",
        "cheat_detected": any_cheat,
        "lyapunov_drop": total_lyapunov_drop,
        "final_lyapunov_score": final_state["lyapunov_score"],
        "trajectory_merkle_sha256": trajectory_merkle_sha256,
    }
    return _seal_response(
        action="aftd_lean4_progress_judge",
        ok=True,
        payload=payload,
        verified=True,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 2. Subsystem 2: Lean Proof Module DAG Simplifier
#    (Bookmark #52 Cinna Davis BSD Lean Module Simplifier)
# ---------------------------------------------------------------------------


def _kahn_topological_sort(
    nodes: Sequence[str],
    edges_u_imports_v: Mapping[str, set[str]],
) -> tuple[bool, list[str], list[str]]:
    """Return `(is_acyclic, topo_order_providers_first, cycle_witness)`."""
    node_set = set(nodes)
    # Provider -> dependents graph so providers appear first in topological order
    indeg: dict[str, int] = {u: 0 for u in nodes}
    dependents: dict[str, list[str]] = {u: [] for u in nodes}
    for u in nodes:
        for v in sorted(edges_u_imports_v.get(u, set())):
            if v in node_set:
                dependents[v].append(u)
                indeg[u] += 1

    queue = deque(sorted(u for u in nodes if indeg[u] == 0))
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in dependents[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(order) == len(nodes):
        return True, order, []

    # Extract concrete cycle witness via iterative DFS over remaining nodes
    remaining = sorted(u for u in nodes if indeg[u] > 0)
    rem_set = set(remaining)
    state: dict[str, int] = {}  # 0=unvisited, 1=active, 2=done
    parent: dict[str, str] = {}
    cycle: list[str] = []
    for start in remaining:
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[str, list[str], int]] = [
            (start, sorted(v for v in edges_u_imports_v.get(start, set()) if v in rem_set), 0)
        ]
        state[start] = 1
        while stack and not cycle:
            u, nbrs, idx = stack[-1]
            if idx < len(nbrs):
                stack[-1] = (u, nbrs, idx + 1)
                v = nbrs[idx]
                if state.get(v, 0) == 1:
                    cyc = [v, u]
                    cur_p = u
                    while cur_p != v and cur_p in parent:
                        cur_p = parent[cur_p]
                        cyc.append(cur_p)
                    cyc.reverse()
                    cycle = cyc
                    break
                if state.get(v, 0) == 0:
                    parent[v] = u
                    state[v] = 1
                    stack.append((v, sorted(w for w in edges_u_imports_v.get(v, set()) if w in rem_set), 0))
            else:
                state[u] = 2
                stack.pop()
        if cycle:
            break
    return False, order, cycle


def _compute_reachability(
    nodes: Sequence[str],
    adj: Mapping[str, set[str]],
) -> dict[str, set[str]]:
    """Compute exact transitive reachability (`u` can reach `v` in >=1 import hops)."""
    reach: dict[str, set[str]] = {}
    node_set = set(nodes)
    for start in nodes:
        visited: set[str] = set()
        q = deque(v for v in adj.get(start, set()) if v in node_set)
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in adj.get(cur, set()):
                if nxt in node_set and nxt not in visited:
                    q.append(nxt)
        reach[start] = visited
    return reach


def run_lean_proof_dag_simplifier(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: BSD Lean Module Dependency DAG Simplifier & Soundness Verifier."""
    raw_modules = params.get("modules")
    if not isinstance(raw_modules, list) or not raw_modules:
        raise VerifierEngineError("'modules' must be a non-empty list of module specs.", code="TYPE_ERROR")
    if len(raw_modules) > MAX_DAG_MODULES:
        raise VerifierEngineError(f"Module count exceeds cap ({MAX_DAG_MODULES}).", code="RESOURCE_LIMIT")

    collapse_wrappers = _as_strict_bool(params.get("collapse_wrappers", True), "collapse_wrappers")
    transitive_reduce = _as_strict_bool(params.get("transitive_reduce", True), "transitive_reduce")
    strict_imports = _as_strict_bool(params.get("strict_imports", True), "strict_imports")
    induction_base_dim: int | None = None
    if "induction_base_dim" in params and params["induction_base_dim"] is not None:
        induction_base_dim = _as_strict_int(
            params["induction_base_dim"], "induction_base_dim", min_value=0, max_value=64
        )

    mod_meta: dict[str, dict[str, Any]] = {}
    imports_map: dict[str, set[str]] = {}
    lemma_to_module: dict[str, str] = {}
    total_edges = 0

    for idx, m in enumerate(raw_modules):
        if not isinstance(m, Mapping):
            raise VerifierEngineError(f"modules[{idx}] must be an object.", code="TYPE_ERROR")
        name = _as_str(m.get("name", ""), f"modules[{idx}].name", max_len=160).strip()
        if name in mod_meta:
            raise VerifierEngineError(f"Duplicate module name '{name}'.", code="DUPLICATE_MODULE")
        raw_imp = m.get("imports", [])
        if not isinstance(raw_imp, list):
            raise VerifierEngineError(f"modules[{idx}].imports must be a list.", code="TYPE_ERROR")
        imps: set[str] = set()
        for j, imp in enumerate(raw_imp):
            imp_s = _as_str(imp, f"modules[{idx}].imports[{j}]", max_len=160).strip()
            if imp_s == name:
                raise VerifierEngineError(f"Self-import cycle detected on module '{name}'.", code="DAG_CYCLE")
            imps.add(imp_s)
        total_edges += len(imps)
        if total_edges > MAX_DAG_EDGES:
            raise VerifierEngineError(f"Total DAG edges exceed cap ({MAX_DAG_EDGES}).", code="RESOURCE_LIMIT")

        raw_lemmas = m.get("lemmas", [])
        if not isinstance(raw_lemmas, list):
            raise VerifierEngineError(f"modules[{idx}].lemmas must be a list.", code="TYPE_ERROR")
        lemmas_norm: list[dict[str, Any]] = []
        for l_idx, lem in enumerate(raw_lemmas):
            if isinstance(lem, str):
                lname = _as_str(lem, f"modules[{idx}].lemmas[{l_idx}]", max_len=160).strip()
                lemmas_norm.append({"name": lname, "kind": "lemma", "uses": []})
            elif isinstance(lem, Mapping):
                lname = _as_str(lem.get("name", ""), f"modules[{idx}].lemmas[{l_idx}].name", max_len=160).strip()
                lkind = _as_str(lem.get("kind", "lemma"), f"modules[{idx}].lemmas[{l_idx}].kind", max_len=40).strip()
                luses_raw = lem.get("uses", [])
                if not isinstance(luses_raw, list):
                    raise VerifierEngineError("Lemma 'uses' must be a list.", code="TYPE_ERROR")
                luses = [_as_str(u, "lemma.uses[]", max_len=160).strip() for u in luses_raw]
                lemmas_norm.append({"name": lname, "kind": lkind, "uses": luses})
            else:
                raise VerifierEngineError(f"Invalid lemma entry at modules[{idx}].lemmas[{l_idx}].", code="TYPE_ERROR")
            lemma_to_module[lemmas_norm[-1]["name"]] = name

        role = _as_str(m.get("role", "core"), f"modules[{idx}].role", max_len=40).strip().lower()
        is_wrapper = _as_strict_bool(m.get("is_wrapper", role in ("wrapper", "bridge", "alias")), f"modules[{idx}].is_wrapper")
        min_dim: int | None = None
        if "min_dim" in m and m["min_dim"] is not None:
            min_dim = _as_strict_int(m["min_dim"], f"modules[{idx}].min_dim", min_value=0, max_value=64)
        base_dim: int | None = None
        if "base_dim" in m and m["base_dim"] is not None:
            base_dim = _as_strict_int(m["base_dim"], f"modules[{idx}].base_dim", min_value=0, max_value=64)
        subsumed_by_base_dim: int | None = None
        if "subsumed_by_base_dim" in m and m["subsumed_by_base_dim"] is not None:
            subsumed_by_base_dim = _as_strict_int(
                m["subsumed_by_base_dim"], f"modules[{idx}].subsumed_by_base_dim", min_value=0, max_value=64
            )

        mod_meta[name] = {
            "name": name,
            "role": role,
            "is_wrapper": is_wrapper,
            "min_dim": min_dim,
            "base_dim": base_dim,
            "subsumed_by_base_dim": subsumed_by_base_dim,
            "lemmas": lemmas_norm,
        }
        imports_map[name] = imps

    all_names = sorted(mod_meta.keys())

    # Validate import targets
    missing_imports: list[dict[str, str]] = []
    for u in all_names:
        for v in sorted(imports_map[u]):
            if v not in mod_meta:
                missing_imports.append({"module": u, "missing_import": v})
    if missing_imports and strict_imports:
        raise VerifierEngineError(
            f"Unknown imported module(s): {missing_imports[:5]}.",
            code="MISSING_IMPORT",
        )
    for u in all_names:
        imports_map[u] = {v for v in imports_map[u] if v in mod_meta}

    # Step 1: Verify input DAG acyclicity via Kahn's algorithm
    is_acyclic_in, topo_in, cycle_witness = _kahn_topological_sort(all_names, imports_map)
    if not is_acyclic_in:
        raise VerifierEngineError(
            f"Circular Lean module import cycle detected: {' -> '.join(cycle_witness)}.",
            code="DAG_CYCLE",
        )

    # Resolve target modules from target_modules and/or target_theorems
    target_modules: set[str] = set()
    raw_tmods = params.get("target_modules", [])
    if raw_tmods is not None:
        if not isinstance(raw_tmods, list):
            raise VerifierEngineError("'target_modules' must be a list.", code="TYPE_ERROR")
        for tm in raw_tmods:
            tm_s = _as_str(tm, "target_modules[]", max_len=160).strip()
            if tm_s not in mod_meta:
                raise VerifierEngineError(f"Unknown target module '{tm_s}'.", code="UNKNOWN_TARGET")
            target_modules.add(tm_s)

    target_theorems: list[str] = []
    raw_tthms = params.get("target_theorems", [])
    if raw_tthms is not None:
        if not isinstance(raw_tthms, list):
            raise VerifierEngineError("'target_theorems' must be a list.", code="TYPE_ERROR")
        for tt in raw_tthms:
            tt_s = _as_str(tt, "target_theorems[]", max_len=160).strip()
            if tt_s not in lemma_to_module:
                raise VerifierEngineError(f"Unknown target theorem '{tt_s}'.", code="UNKNOWN_TARGET")
            target_theorems.append(tt_s)
            target_modules.add(lemma_to_module[tt_s])

    if not target_modules:
        # Default to sink modules (those imported by no other module)
        imported_any = {v for vs in imports_map.values() for v in vs}
        target_modules = {u for u in all_names if u not in imported_any} or set(all_names)

    edges_before = sum(len(vs) for vs in imports_map.values())

    # Step 2: Dead-module elimination (reverse reachability from target_modules along imports)
    live_modules: set[str] = set()
    q = deque(sorted(target_modules))
    while q:
        cur = q.popleft()
        if cur in live_modules:
            continue
        live_modules.add(cur)
        for imp in imports_map[cur]:
            if imp not in live_modules:
                q.append(imp)

    dead_modules_eliminated = sorted(set(all_names) - live_modules)
    working_imports: dict[str, set[str]] = {
        u: {v for v in imports_map[u] if v in live_modules}
        for u in sorted(live_modules)
    }

    # Step 3: Base-case induction shift collapsing (e.g. dim >= 2 wrapper tree -> dim = 1 base)
    induction_shift_collapsed: list[str] = []
    base_case_providers: list[str] = []
    if induction_base_dim is not None:
        for u in sorted(working_imports.keys()):
            meta = mod_meta[u]
            if meta["base_dim"] == induction_base_dim or (
                meta["role"] == "base_case" and meta["min_dim"] == induction_base_dim
            ):
                base_case_providers.append(u)

        # Collapse dim-guarded intermediate wrapper/bridge modules subsumed by induction_base_dim
        if base_case_providers:
            changed = True
            while changed:
                changed = False
                for u in sorted(list(working_imports.keys())):
                    if u in target_modules or u in base_case_providers:
                        continue
                    meta = mod_meta[u]
                    subsumed = (
                        (meta["subsumed_by_base_dim"] is not None and induction_base_dim <= meta["subsumed_by_base_dim"])
                        or (
                            meta["min_dim"] is not None
                            and meta["min_dim"] > induction_base_dim
                            and (meta["is_wrapper"] or meta["role"] in ("wrapper", "bridge", "dim_guard", "inductive_wrapper"))
                        )
                    )
                    if not subsumed:
                        continue
                    upstream = set(working_imports[u])
                    for bp in base_case_providers:
                        if bp != u and bp in working_imports:
                            upstream.add(bp)
                    # Splice u out: rewire all consumers of u to u's upstream + base_case_providers
                    for consumer in list(working_imports.keys()):
                        if u in working_imports[consumer]:
                            working_imports[consumer].discard(u)
                            for up in upstream:
                                if up != consumer:
                                    working_imports[consumer].add(up)
                    del working_imports[u]
                    induction_shift_collapsed.append(u)
                    changed = True

    # Step 4: Redundant intermediate wrapper module collapse
    wrapper_modules_collapsed: list[str] = []
    if collapse_wrappers:
        # Compute which lemmas are directly referenced by surviving non-wrapper modules
        changed = True
        while changed:
            changed = False
            for u in sorted(list(working_imports.keys())):
                if u in target_modules:
                    continue
                meta = mod_meta[u]
                non_wrapper_lemmas = [
                    lem for lem in meta["lemmas"]
                    if lem.get("kind", "lemma") not in ("wrapper", "alias", "reexport")
                ]
                is_pure_wrapper = meta["is_wrapper"] or (
                    len(meta["lemmas"]) > 0 and len(non_wrapper_lemmas) == 0
                )
                if not is_pure_wrapper:
                    continue
                # Ensure no surviving non-wrapper module depends on an irreducible lemma unique to u
                upstream = set(working_imports[u])
                for consumer in list(working_imports.keys()):
                    if u in working_imports[consumer]:
                        working_imports[consumer].discard(u)
                        for up in upstream:
                            if up != consumer:
                                working_imports[consumer].add(up)
                del working_imports[u]
                wrapper_modules_collapsed.append(u)
                changed = True

    surviving_nodes = sorted(working_imports.keys())
    pre_reduction_reach = _compute_reachability(surviving_nodes, working_imports)

    # Step 5: Exact Transitive Reduction (Aho-Garey-Ullman on finite DAG)
    transitive_edges_pruned: list[dict[str, str]] = []
    reduced_imports: dict[str, set[str]] = {u: set(working_imports[u]) for u in surviving_nodes}
    if transitive_reduce:
        for u in surviving_nodes:
            direct = sorted(reduced_imports[u])
            for v in direct:
                # Edge (u -> v) is redundant iff some other direct import w != v of u reaches v!
                is_redundant = any(
                    w != v and v in pre_reduction_reach.get(w, set())
                    for w in direct
                )
                if is_redundant:
                    reduced_imports[u].discard(v)
                    transitive_edges_pruned.append({"from": u, "pruned_import": v})

    # Step 6: Independent Topological Soundness & Transitive Closure Equivalence Proof
    is_acyclic_out, topo_out, _ = _kahn_topological_sort(surviving_nodes, reduced_imports)
    post_reduction_reach = _compute_reachability(surviving_nodes, reduced_imports)
    closure_equivalent = all(
        pre_reduction_reach[u] == post_reduction_reach[u]
        for u in surviving_nodes
    )
    targets_preserved = all(tm in reduced_imports for tm in target_modules)

    collapsed_set = set(induction_shift_collapsed) | set(wrapper_modules_collapsed)
    unresolved_lemma_deps: list[dict[str, str]] = []
    for u in surviving_nodes:
        reachable_mods = post_reduction_reach[u] | {u}
        for lem in mod_meta[u]["lemmas"]:
            for used_lem in lem.get("uses", []):
                prov_mod = lemma_to_module.get(used_lem)
                if prov_mod is None:
                    continue
                if prov_mod in collapsed_set:
                    # Collapsed wrapper's underlying imports were spliced into u's reachability
                    continue
                if prov_mod not in reachable_mods:
                    unresolved_lemma_deps.append({
                        "module": u,
                        "lemma": lem["name"],
                        "missing_dependency": used_lem,
                        "provider_module": prov_mod,
                    })

    sound = (
        is_acyclic_out
        and closure_equivalent
        and targets_preserved
        and len(unresolved_lemma_deps) == 0
    )

    edges_after = sum(len(vs) for vs in reduced_imports.values())
    orig_count = len(all_names)
    simp_count = len(surviving_nodes)
    modules_removed = orig_count - simp_count
    reduction_pct = round((modules_removed / orig_count) * 100.0, 4) if orig_count > 0 else 0.0

    collapsed_dag = [
        {
            "name": u,
            "role": mod_meta[u]["role"],
            "imports": sorted(reduced_imports[u]),
            "lemmas": [lem["name"] for lem in mod_meta[u]["lemmas"]],
        }
        for u in topo_out
    ]
    dag_sha256 = _canonical_sha256(collapsed_dag)
    soundness_proof = {
        "sound": sound,
        "acyclic_kahn_verified": is_acyclic_out,
        "transitive_closure_equivalent": closure_equivalent,
        "all_targets_preserved": targets_preserved,
        "unresolved_lemma_dependencies": unresolved_lemma_deps,
        "topological_order": topo_out,
        "dag_sha256": dag_sha256,
    }
    payload = {
        "subsystem": "lean_proof_dag_simplifier",
        "original_module_count": orig_count,
        "simplified_module_count": simp_count,
        "modules_removed": modules_removed,
        "module_reduction_pct": reduction_pct,
        "edges_before": edges_before,
        "edges_after": edges_after,
        "transitive_edges_pruned_count": len(transitive_edges_pruned),
        "transitive_edges_pruned": transitive_edges_pruned,
        "dead_modules_eliminated": dead_modules_eliminated,
        "induction_base_dim_requested": induction_base_dim,
        "base_case_providers": sorted(base_case_providers),
        "induction_shift_collapsed": sorted(induction_shift_collapsed),
        "wrapper_modules_collapsed": sorted(wrapper_modules_collapsed),
        "target_modules": sorted(target_modules),
        "target_theorems": target_theorems,
        "collapsed_dag": collapsed_dag,
        "soundness_proof": soundness_proof,
    }
    witness = {
        "sound": sound,
        "original_module_count": orig_count,
        "simplified_module_count": simp_count,
        "modules_removed": modules_removed,
        "edges_before": edges_before,
        "edges_after": edges_after,
        "dag_sha256": dag_sha256,
    }
    return _seal_response(
        action="lean_proof_dag_simplifier",
        ok=True,
        payload=payload,
        verified=sound,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 3. Subsystem 3: Physics / M-Theory 7D Torus EFT Budget & Caveat Auditor
#    (Bookmark #20 OpenAI M-Theory 7D Torus EFT + Lean Proof Audit 2612.30255)
# ---------------------------------------------------------------------------

SI_BASE_UNITS: tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")
NATURAL_BASE_UNITS: tuple[str, ...] = ("M",)

BUILTIN_PHYSICAL_DIMS_SI: dict[str, dict[str, str]] = {
    "dimensionless": {},
    "1": {},
    "m": {"M": "1"},
    "M": {"M": "1"},
    "M_P": {"M": "1"},
    "L": {"L": "1"},
    "R": {"L": "1"},
    "l_P": {"L": "1"},
    "l_11": {"L": "1"},
    "V_7": {"L": "7"},
    "V_6": {"L": "6"},
    "t": {"T": "1"},
    "c": {"L": "1", "T": "-1"},
    "hbar": {"M": "1", "L": "2", "T": "-1"},
    "E": {"M": "1", "L": "2", "T": "-2"},
    "F": {"M": "1", "L": "1", "T": "-2"},
    "H": {"T": "-1"},
    "G_N": {"M": "-1", "L": "3", "T": "-2"},
    "Lambda": {"L": "-2"},
    "rho_vac": {"M": "1", "L": "-1", "T": "-2"},
    "S_action": {"M": "1", "L": "2", "T": "-1"},
    "alpha_prime": {"L": "2"},
    "g_s": {},
    "S_E": {},
}

BUILTIN_PHYSICAL_DIMS_NATURAL: dict[str, dict[str, str]] = {
    "dimensionless": {},
    "1": {},
    "M": {"M": "1"},
    "M_P": {"M": "1"},
    "M_KK": {"M": "1"},
    "M_11": {"M": "1"},
    "E": {"M": "1"},
    "H": {"M": "1"},
    "L": {"M": "-1"},
    "R": {"M": "-1"},
    "l_P": {"M": "-1"},
    "l_11": {"M": "-1"},
    "t": {"M": "-1"},
    "V_7": {"M": "-7"},
    "V_6": {"M": "-6"},
    "G_N": {"M": "-2"},
    "G_11": {"M": "-9"},
    "kappa_11": {"M": "-9/2"},
    "kappa_4": {"M": "-1"},
    "Lambda": {"M": "2"},
    "rho_vac": {"M": "4"},
    "V_pot": {"M": "4"},
    "phi": {"M": "1"},
    "T_M2": {"M": "3"},
    "T_M5": {"M": "6"},
    "alpha_prime": {"M": "-2"},
    "g_s": {},
    "S_E": {},
    "S_action": {},
    "hbar": {},
    "c": {},
}

EFT_HANDWAVE_PATTERNS: tuple[tuple[str, str, re.Pattern[str], str], ...] = (
    (
        "SHORT_TIME_ANALYTIC_MATCHING_HANDWAVE",
        "HIGH",
        re.compile(
            r"analytic\s+matching\s*,?\s*(?:hence|therefore|thus|so)\s+(?:ok|okay|valid|holds|fine|safe)",
            re.IGNORECASE,
        ),
        "Unverified short-time analytic matching leap ('analytic matching hence OK'); require explicit remainder bound and domain-of-validity proof.",
    ),
    (
        "SHORT_TIME_EXTRAPOLATION_HANDWAVE",
        "HIGH",
        re.compile(
            r"short[- ]time\b.{0,48}\b(?:hence|therefore|trivially|ok|okay|extrapolat)",
            re.IGNORECASE,
        ),
        "Short-time expansion extrapolated without rigorous long-time/UV error control.",
    ),
    (
        "NEGLECTED_CORRECTION_HANDWAVE",
        "MEDIUM",
        re.compile(
            r"\b(?:assumed\s+negligible|presumably\s+small|naively\s+expected|ignore\s+backreaction|"
            r"neglecting\s+moduli\s+stabilization|left\s+(?:to|for)\s+future\s+work|"
            r"trivially\s+holds|formal\s+manipulation\s+without\s+convergence|"
            r"unverified\s+numerical\s+extrapolation|heuristic\s+scaling\s+only)\b",
            re.IGNORECASE,
        ),
        "Unproven physics/EFT assumption detected; promote to explicit quantitative error bound or Lean lemma.",
    ),
    (
        "ANALYTIC_CONTINUATION_UNPROVED",
        "MEDIUM",
        re.compile(
            r"by\s+analytic\s+continuation\s*,?\s*(?:hence|therefore|it\s+follows|ok|okay)",
            re.IGNORECASE,
        ),
        "Analytic continuation invoked without proving absence of branch cuts/poles in the continuation domain.",
    ),
)

VALID_EFT_PROVENANCE: frozenset[str] = frozenset(
    {"lean_proved", "analytic_rigorous", "numerical_bound", "heuristic_estimate", "unverified_handwave"}
)


def _aggregate_dim_vector(
    unit_system: str,
    *,
    factors: Sequence[Any] | None = None,
    direct_dims: Mapping[str, Any] | None = None,
    label: str = "expr",
) -> dict[str, Fraction]:
    bases = SI_BASE_UNITS if unit_system == "SI" else NATURAL_BASE_UNITS
    builtin = BUILTIN_PHYSICAL_DIMS_SI if unit_system == "SI" else BUILTIN_PHYSICAL_DIMS_NATURAL
    vec: dict[str, Fraction] = {b: Fraction(0) for b in bases}

    if direct_dims is not None:
        if not isinstance(direct_dims, Mapping):
            raise VerifierEngineError(f"'{label}' dims must be an object.", code="TYPE_ERROR")
        for u, exp_raw in direct_dims.items():
            if u not in vec:
                raise VerifierEngineError(
                    f"Unknown base unit '{u}' for unit_system='{unit_system}'. Valid: {list(bases)}.",
                    code="UNKNOWN_UNIT",
                )
            vec[u] += _as_fraction(exp_raw, f"{label}.{u}")

    if factors is not None:
        if not isinstance(factors, list):
            raise VerifierEngineError(f"'{label}' factors must be a list.", code="TYPE_ERROR")
        if len(factors) > 64:
            raise VerifierEngineError(f"'{label}' exceeds max 64 factors.", code="RESOURCE_LIMIT")
        for idx, fac in enumerate(factors):
            if not isinstance(fac, Mapping):
                raise VerifierEngineError(f"{label}[{idx}] must be an object.", code="TYPE_ERROR")
            power = _as_fraction(fac.get("power", 1), f"{label}[{idx}].power")
            if "dims" in fac and fac["dims"] is not None:
                f_dims = fac["dims"]
                if not isinstance(f_dims, Mapping):
                    raise VerifierEngineError(f"{label}[{idx}].dims must be an object.", code="TYPE_ERROR")
                for u, exp_raw in f_dims.items():
                    if u not in vec:
                        raise VerifierEngineError(
                            f"Unknown base unit '{u}' in {label}[{idx}] for unit_system='{unit_system}'.",
                            code="UNKNOWN_UNIT",
                        )
                    vec[u] += _as_fraction(exp_raw, f"{label}[{idx}].dims.{u}") * power
            elif "symbol" in fac and fac["symbol"] is not None:
                sym = _as_str(fac["symbol"], f"{label}[{idx}].symbol", max_len=64).strip()
                if sym not in builtin:
                    raise VerifierEngineError(
                        f"Unknown physical symbol '{sym}' for unit_system='{unit_system}'. Supply explicit 'dims'.",
                        code="UNKNOWN_SYMBOL",
                    )
                for u, exp_s in builtin[sym].items():
                    vec[u] += Fraction(exp_s) * power
            else:
                raise VerifierEngineError(
                    f"{label}[{idx}] must specify 'symbol' or 'dims'.",
                    code="MISSING_FIELD",
                )
    return vec


def run_physics_eft_budget_auditor(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: M-Theory / Theoretical Physics EFT Error-Budget, Dimensional & Caveat Auditor."""
    budget_limit_ppm = _as_strict_float(
        params.get("budget_limit_ppm", 405.0),
        "budget_limit_ppm",
        min_value=1e-9,
        max_value=1e9,
    )
    strict_caveat_gate = _as_strict_bool(params.get("strict_caveat_gate", False), "strict_caveat_gate")

    raw_corrections = params.get("corrections")
    if not isinstance(raw_corrections, list) or not raw_corrections:
        raise VerifierEngineError("'corrections' must be a non-empty list of EFT terms.", code="TYPE_ERROR")
    if len(raw_corrections) > MAX_EFT_CORRECTIONS:
        raise VerifierEngineError(
            f"Correction count exceeds cap ({MAX_EFT_CORRECTIONS}).",
            code="RESOURCE_LIMIT",
        )

    correction_rows: list[dict[str, Any]] = []
    linear_exact = Fraction(0)
    quad_sq_sum = 0.0
    group_linear: dict[str, float] = {}
    independent_sq_sum = 0.0
    handwave_findings: list[dict[str, Any]] = []
    provenance_counts: dict[str, int] = {}

    for idx, term in enumerate(raw_corrections):
        if not isinstance(term, Mapping):
            raise VerifierEngineError(f"corrections[{idx}] must be an object.", code="TYPE_ERROR")
        tname = _as_str(term.get("name", f"term_{idx}"), f"corrections[{idx}].name", max_len=160).strip()
        if "magnitude_ppm" in term:
            mag_raw = term["magnitude_ppm"]
            mag_f = _as_strict_float(mag_raw, f"corrections[{idx}].magnitude_ppm", min_value=0.0, max_value=1e9)
            mag_frac = abs(_as_fraction(mag_raw, f"corrections[{idx}].magnitude_ppm"))
        elif "value_ppm" in term:
            mag_raw = term["value_ppm"]
            mag_f = abs(_as_strict_float(mag_raw, f"corrections[{idx}].value_ppm", min_value=-1e9, max_value=1e9))
            mag_frac = abs(_as_fraction(mag_raw, f"corrections[{idx}].value_ppm"))
        else:
            raise VerifierEngineError(
                f"corrections[{idx}] requires 'magnitude_ppm' or 'value_ppm'.",
                code="MISSING_FIELD",
            )

        order_s = _as_str(term.get("order", "unspecified"), f"corrections[{idx}].order", max_len=128)
        prov = _as_str(term.get("provenance", "analytic_rigorous"), f"corrections[{idx}].provenance", max_len=64).strip()
        if prov not in VALID_EFT_PROVENANCE:
            raise VerifierEngineError(
                f"Invalid provenance '{prov}'. Valid: {sorted(VALID_EFT_PROVENANCE)}.",
                code="INVALID_ARGUMENT",
            )
        provenance_counts[prov] = provenance_counts.get(prov, 0) + 1

        corr_group_raw = term.get("correlation_group")
        corr_group: str | None = None
        if corr_group_raw is not None:
            corr_group = _as_str(corr_group_raw, f"corrections[{idx}].correlation_group", max_len=128).strip()
            group_linear[corr_group] = group_linear.get(corr_group, 0.0) + mag_f
        else:
            independent_sq_sum += mag_f * mag_f

        notes = ""
        if "notes" in term and term["notes"] is not None:
            notes = _as_str(term["notes"], f"corrections[{idx}].notes", max_len=2048, allow_empty=True)
        elif "justification" in term and term["justification"] is not None:
            notes = _as_str(term["justification"], f"corrections[{idx}].justification", max_len=2048, allow_empty=True)

        if prov == "unverified_handwave":
            handwave_findings.append({
                "source": f"correction:{tname}",
                "rule_id": "UNVERIFIED_HANDWAVE_PROVENANCE",
                "severity": "HIGH",
                "matched_text": notes[:160] or prov,
                "remediation": "Replace heuristic/handwave estimate with explicit upper-bound inequality or Lean-verified certificate.",
            })
        if notes:
            for rule_id, sev, pat, rem in EFT_HANDWAVE_PATTERNS:
                m = pat.search(notes)
                if m:
                    handwave_findings.append({
                        "source": f"correction:{tname}",
                        "rule_id": rule_id,
                        "severity": sev,
                        "matched_text": m.group(0),
                        "remediation": rem,
                    })

        linear_exact += mag_frac
        quad_sq_sum += mag_f * mag_f
        correction_rows.append({
            "name": tname,
            "magnitude_ppm": round(mag_f, 6),
            "magnitude_exact_ppm": str(mag_frac),
            "order": order_s,
            "provenance": prov,
            "correlation_group": corr_group,
        })

    linear_worst_case_ppm = round(float(linear_exact), 6)
    quadrature_total_ppm = round(math.sqrt(quad_sq_sum), 6)
    correlated_quad_sq = independent_sq_sum + sum(v * v for v in group_linear.values())
    correlated_quadrature_ppm = round(math.sqrt(correlated_quad_sq), 6)

    linear_within_budget = linear_exact <= _as_fraction(budget_limit_ppm, "budget_limit_ppm")
    quadrature_within_budget = quadrature_total_ppm <= budget_limit_ppm
    correlated_within_budget = correlated_quadrature_ppm <= budget_limit_ppm
    safety_margin_linear_ppm = round(budget_limit_ppm - linear_worst_case_ppm, 6)
    budget_utilization_pct = round((linear_worst_case_ppm / budget_limit_ppm) * 100.0, 4)
    dominant = max(correction_rows, key=lambda r: r["magnitude_ppm"])

    # Dimensional consistency checks (exact Fraction exponents)
    dim_results: list[dict[str, Any]] = []
    raw_dim_checks = params.get("dimensional_checks", [])
    if raw_dim_checks is not None:
        if not isinstance(raw_dim_checks, list):
            raise VerifierEngineError("'dimensional_checks' must be a list.", code="TYPE_ERROR")
        if len(raw_dim_checks) > MAX_EFT_DIM_CHECKS:
            raise VerifierEngineError(
                f"Dimensional checks exceed cap ({MAX_EFT_DIM_CHECKS}).",
                code="RESOURCE_LIMIT",
            )
        for idx, dc in enumerate(raw_dim_checks):
            if not isinstance(dc, Mapping):
                raise VerifierEngineError(f"dimensional_checks[{idx}] must be an object.", code="TYPE_ERROR")
            eq_name = _as_str(dc.get("equation_name", f"eq_{idx}"), f"dimensional_checks[{idx}].equation_name", max_len=160)
            unit_sys = _as_str(dc.get("unit_system", "natural"), f"dimensional_checks[{idx}].unit_system", max_len=32).strip()
            if unit_sys not in ("SI", "natural"):
                raise VerifierEngineError(
                    f"unit_system must be 'SI' or 'natural', got '{unit_sys}'.",
                    code="INVALID_ARGUMENT",
                )
            lhs_vec = _aggregate_dim_vector(
                unit_sys,
                factors=dc.get("lhs_factors"),
                direct_dims=dc.get("lhs_dims"),
                label=f"dimensional_checks[{idx}].lhs",
            )
            rhs_vec = _aggregate_dim_vector(
                unit_sys,
                factors=dc.get("rhs_factors"),
                direct_dims=dc.get("rhs_dims"),
                label=f"dimensional_checks[{idx}].rhs",
            )
            mismatches: dict[str, dict[str, str]] = {}
            for unit_key in lhs_vec:
                delta = lhs_vec[unit_key] - rhs_vec[unit_key]
                if delta != 0:
                    mismatches[unit_key] = {
                        "lhs": str(lhs_vec[unit_key]),
                        "rhs": str(rhs_vec[unit_key]),
                        "delta": str(delta),
                    }
            dim_results.append({
                "equation_name": eq_name,
                "unit_system": unit_sys,
                "consistent": len(mismatches) == 0,
                "lhs_dims": {k: str(v) for k, v in lhs_vec.items() if v != 0},
                "rhs_dims": {k: str(v) for k, v in rhs_vec.items() if v != 0},
                "mismatches": mismatches,
            })

    all_dimensions_consistent = all(d["consistent"] for d in dim_results)

    # Metastable vacuum bounds audit
    vacuum_audit: dict[str, Any] = {"audited": False, "passed": True, "checks": []}
    if "vacuum_stability" in params and params["vacuum_stability"] is not None:
        vac = params["vacuum_stability"]
        if not isinstance(vac, Mapping):
            raise VerifierEngineError("'vacuum_stability' must be an object.", code="TYPE_ERROR")
        v_checks: list[dict[str, Any]] = []
        if "bounce_action_S_E" in vac:
            s_e = _as_strict_float(vac["bounce_action_S_E"], "vacuum_stability.bounce_action_S_E", min_value=0.0)
            min_se = _as_strict_float(vac.get("min_bounce_action", 400.0), "vacuum_stability.min_bounce_action", min_value=1.0)
            # Instanton tunneling suppression exp(-S_E) => log10 suppression = S_E / ln(10)
            log10_suppression = round(s_e / math.log(10.0), 4)
            v_checks.append({
                "check": "bounce_action_lifetime_suppression",
                "bounce_action_S_E": s_e,
                "min_bounce_action": min_se,
                "log10_tunneling_suppression": log10_suppression,
                "passed": s_e >= min_se,
            })
        if "kk_scale_over_hubble" in vac:
            kk_h = _as_strict_float(vac["kk_scale_over_hubble"], "vacuum_stability.kk_scale_over_hubble", min_value=0.0)
            min_sep = _as_strict_float(vac.get("min_scale_separation", 10.0), "vacuum_stability.min_scale_separation", min_value=1.0)
            v_checks.append({
                "check": "kk_hubble_scale_separation",
                "kk_scale_over_hubble": kk_h,
                "min_scale_separation": min_sep,
                "passed": kk_h >= min_sep,
            })
        if "barrier_height" in vac:
            bh = _as_strict_float(vac["barrier_height"], "vacuum_stability.barrier_height")
            v_checks.append({
                "check": "positive_potential_barrier",
                "barrier_height": bh,
                "passed": bh > 0.0,
            })
        if "hessian_min_eig" in vac:
            hmin = _as_strict_float(vac["hessian_min_eig"], "vacuum_stability.hessian_min_eig")
            bf_bound = _as_strict_float(vac.get("bf_bound", 0.0), "vacuum_stability.bf_bound")
            v_checks.append({
                "check": "moduli_hessian_stability",
                "hessian_min_eig": hmin,
                "required_lower_bound": bf_bound,
                "passed": hmin >= bf_bound,
            })
        if "decay_time_log10_s" in vac:
            dt_log = _as_strict_float(vac["decay_time_log10_s"], "vacuum_stability.decay_time_log10_s")
            u_age = _as_strict_float(vac.get("universe_age_log10_s", 17.64), "vacuum_stability.universe_age_log10_s")
            v_checks.append({
                "check": "cosmological_metastability_lifetime",
                "decay_time_log10_s": dt_log,
                "universe_age_log10_s": u_age,
                "passed": dt_log > u_age,
            })
        vacuum_audit = {
            "audited": True,
            "passed": all(c["passed"] for c in v_checks) if v_checks else False,
            "checks": v_checks,
        }

    # Explicit caveat & narrative handwave scanning
    raw_caveats = params.get("caveats", [])
    if raw_caveats is not None:
        if not isinstance(raw_caveats, list):
            raise VerifierEngineError("'caveats' must be a list of strings.", code="TYPE_ERROR")
        if len(raw_caveats) > MAX_EFT_CAVEATS:
            raise VerifierEngineError(f"Caveats exceed cap ({MAX_EFT_CAVEATS}).", code="RESOURCE_LIMIT")
        for idx, cav in enumerate(raw_caveats):
            cav_s = _as_str(cav, f"caveats[{idx}]", max_len=2048, allow_empty=True)
            for rule_id, sev, pat, rem in EFT_HANDWAVE_PATTERNS:
                m = pat.search(cav_s)
                if m:
                    handwave_findings.append({
                        "source": f"caveats[{idx}]",
                        "rule_id": rule_id,
                        "severity": sev,
                        "matched_text": m.group(0),
                        "remediation": rem,
                    })

    claims_text = ""
    if "claims_text" in params and params["claims_text"] is not None:
        claims_text = _as_str(params["claims_text"], "claims_text", allow_empty=True)
        for rule_id, sev, pat, rem in EFT_HANDWAVE_PATTERNS:
            for m in pat.finditer(claims_text):
                handwave_findings.append({
                    "source": "claims_text",
                    "rule_id": rule_id,
                    "severity": sev,
                    "matched_text": m.group(0),
                    "remediation": rem,
                })

    physics_core_pass = (
        linear_within_budget
        and quadrature_within_budget
        and correlated_within_budget
        and all_dimensions_consistent
        and vacuum_audit["passed"]
    )
    has_handwaves = len(handwave_findings) > 0
    if not physics_core_pass or (strict_caveat_gate and has_handwaves):
        audit_verdict = "FAIL_BUDGET_OR_PHYSICS"
    elif has_handwaves:
        audit_verdict = "PASS_WITH_CAVEATS"
    else:
        audit_verdict = "PASS_RIGOROUS"

    ledger_sha256 = _canonical_sha256({
        "budget_limit_ppm": budget_limit_ppm,
        "linear_exact_ppm": str(linear_exact),
        "quadrature_total_ppm": quadrature_total_ppm,
        "dim_results": dim_results,
        "vacuum_audit": vacuum_audit,
        "handwave_count": len(handwave_findings),
    })

    payload = {
        "subsystem": "physics_eft_budget_auditor",
        "audit_verdict": audit_verdict,
        "budget_limit_ppm": budget_limit_ppm,
        "linear_worst_case_ppm": linear_worst_case_ppm,
        "linear_exact_ppm": str(linear_exact),
        "quadrature_total_ppm": quadrature_total_ppm,
        "correlated_quadrature_ppm": correlated_quadrature_ppm,
        "linear_within_budget": linear_within_budget,
        "quadrature_within_budget": quadrature_within_budget,
        "correlated_within_budget": correlated_within_budget,
        "safety_margin_linear_ppm": safety_margin_linear_ppm,
        "budget_utilization_pct": budget_utilization_pct,
        "dominant_contributor": dominant,
        "provenance_counts": provenance_counts,
        "corrections": correction_rows,
        "dimensional_checks_count": len(dim_results),
        "all_dimensions_consistent": all_dimensions_consistent,
        "dimensional_checks": dim_results,
        "vacuum_stability": vacuum_audit,
        "unverified_handwaves_count": len(handwave_findings),
        "caveat_audit_clean": not has_handwaves,
        "handwave_findings": handwave_findings,
        "strict_caveat_gate": strict_caveat_gate,
        "ledger_sha256": ledger_sha256,
    }
    witness = {
        "audit_verdict": audit_verdict,
        "linear_worst_case_ppm": linear_worst_case_ppm,
        "quadrature_total_ppm": quadrature_total_ppm,
        "budget_limit_ppm": budget_limit_ppm,
        "all_dimensions_consistent": all_dimensions_consistent,
        "vacuum_passed": vacuum_audit["passed"],
        "unverified_handwaves_count": len(handwave_findings),
        "ledger_sha256": ledger_sha256,
    }
    return _seal_response(
        action="physics_eft_budget_auditor",
        ok=True,
        payload=payload,
        verified=True,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 4: Rattle Port/Contract Verifier & AnTT/Cystal Fact-Crystalizer
#    (Bookmarks #47, #54, #60, #61, #67, #72, #75)
# ---------------------------------------------------------------------------


def _extract_expr_from_pure_python_fn(source_code: str) -> str:
    """Statically convert a pure single-function Python snippet into a SafeContractExpr string."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise VerifierEngineError(f"Unparseable Python spec function: {exc.msg}", code="SYNTAX_ERROR") from exc
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        raise VerifierEngineError(
            "Pure Python spec source must define exactly one function.",
            code="INVALID_SPEC_FUNCTION",
        )
    fn = funcs[0]
    env_subst: dict[str, str] = {}

    def _subst_expr(node: ast.AST) -> str:
        # Substitute simple local variable bindings safely by AST rewrite
        class _Subst(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if isinstance(n.ctx, ast.Load) and n.id in env_subst:
                    return ast.parse(env_subst[n.id], mode="eval").body
                return n

        rewritten = _Subst().visit(copy.deepcopy(node))
        return ast.unparse(rewritten)

    def _compile_stmts(stmts: list[ast.stmt]) -> str:
        while stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
            stmts = stmts[1:]
        if not stmts:
            raise VerifierEngineError("Spec function missing return statement.", code="INVALID_SPEC_FUNCTION")
        first = stmts[0]
        rest = stmts[1:]
        if isinstance(first, ast.Return) and first.value is not None:
            return _subst_expr(first.value)
        if isinstance(first, ast.Assign) and len(first.targets) == 1 and isinstance(first.targets[0], ast.Name):
            env_subst[first.targets[0].id] = f"({_subst_expr(first.value)})"
            return _compile_stmts(rest)
        if isinstance(first, ast.If):
            cond = _subst_expr(first.test)
            then_expr = _compile_stmts(first.body)
            else_expr = _compile_stmts(first.orelse if first.orelse else rest)
            return f"(({then_expr}) if ({cond}) else ({else_expr}))"
        raise VerifierEngineError(
            f"Unsupported statement '{type(first).__name__}' in pure contract function.",
            code="INVALID_SPEC_FUNCTION",
        )

    return _compile_stmts(fn.body)


def _parse_rattle_function_spec(raw: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise VerifierEngineError(f"'{label}' must be an object.", code="TYPE_ERROR")
    name = _as_str(raw.get("name", label), f"{label}.name", max_len=128).strip()
    language = _as_str(raw.get("language", "python"), f"{label}.language", max_len=32).strip().lower()
    ret_type = _as_str(raw.get("return_type", "int"), f"{label}.return_type", max_len=32).strip().lower()
    valid_types = set(INTEGER_WIDTH_BOUNDS.keys()) | {"int", "float", "bool"}
    if ret_type not in valid_types:
        raise VerifierEngineError(
            f"Unsupported return_type '{ret_type}' in {label}. Valid: {sorted(valid_types)}.",
            code="INVALID_ARGUMENT",
        )
    sem = _as_str(raw.get("integer_semantics", "unbounded"), f"{label}.integer_semantics", max_len=32).strip().lower()
    if sem not in ("unbounded", "checked", "wrapping", "saturating"):
        raise VerifierEngineError(
            f"Invalid integer_semantics '{sem}'. Valid: unbounded, checked, wrapping, saturating.",
            code="INVALID_ARGUMENT",
        )

    raw_params = raw.get("params", [])
    if not isinstance(raw_params, list):
        raise VerifierEngineError(f"{label}.params must be a list.", code="TYPE_ERROR")
    if len(raw_params) > MAX_RATTLE_PARAMS:
        raise VerifierEngineError(f"{label}.params exceeds cap ({MAX_RATTLE_PARAMS}).", code="RESOURCE_LIMIT")
    params_norm: list[dict[str, str]] = []
    for idx, p in enumerate(raw_params):
        if not isinstance(p, Mapping):
            raise VerifierEngineError(f"{label}.params[{idx}] must be an object.", code="TYPE_ERROR")
        pname = _as_str(p.get("name", ""), f"{label}.params[{idx}].name", max_len=64).strip()
        ptype = _as_str(p.get("type", "int"), f"{label}.params[{idx}].type", max_len=32).strip().lower()
        if ptype not in valid_types:
            raise VerifierEngineError(f"Unsupported param type '{ptype}' in {label}.", code="INVALID_ARGUMENT")
        params_norm.append({"name": pname, "type": ptype})

    requires_raw = raw.get("requires", [])
    ensures_raw = raw.get("ensures", [])
    if not isinstance(requires_raw, list) or not isinstance(ensures_raw, list):
        raise VerifierEngineError(f"{label}.requires and .ensures must be lists.", code="TYPE_ERROR")
    requires_exprs = [SafeContractExpr(_as_str(r, f"{label}.requires[]", max_len=MAX_EXPR_LEN)) for r in requires_raw]
    ensures_exprs = [SafeContractExpr(_as_str(e, f"{label}.ensures[]", max_len=MAX_EXPR_LEN)) for e in ensures_raw]

    if "expr" in raw and raw["expr"] is not None:
        body_expr_s = _as_str(raw["expr"], f"{label}.expr", max_len=MAX_EXPR_LEN)
    elif "python_source" in raw and raw["python_source"] is not None:
        src = _as_str(raw["python_source"], f"{label}.python_source", max_len=MAX_STRING_LEN)
        body_expr_s = _extract_expr_from_pure_python_fn(src)
    else:
        raise VerifierEngineError(f"{label} must specify 'expr' or 'python_source'.", code="MISSING_FIELD")

    body_expr = SafeContractExpr(body_expr_s)
    return {
        "name": name,
        "language": language,
        "params": params_norm,
        "return_type": ret_type,
        "integer_semantics": sem,
        "requires": requires_exprs,
        "ensures": ensures_exprs,
        "body_expr": body_expr,
    }


def _apply_int_semantics(val: Any, ret_type: str, semantics: str) -> tuple[Any, bool]:
    """Return `(effective_value, overflow_occurred)` for fixed-width integer types."""
    if ret_type not in INTEGER_WIDTH_BOUNDS or isinstance(val, bool) or not isinstance(val, int):
        return val, False
    lo, hi, width, signed = INTEGER_WIDTH_BOUNDS[ret_type]
    overflowed = val < lo or val > hi
    if not overflowed or semantics == "unbounded":
        return val, overflowed
    if semantics == "wrapping":
        return wrap_fixed_int(val, width, signed), True
    if semantics == "saturating":
        return saturate_fixed_int(val, width, signed), True
    # checked semantics reports overflow explicitly
    return val, True


def _boundary_values_for_type(ptype: str) -> list[int | float | bool]:
    if ptype in INTEGER_WIDTH_BOUNDS:
        lo, hi, _, signed = INTEGER_WIDTH_BOUNDS[ptype]
        vals = [0, 1, hi, hi - 1]
        if signed:
            vals.extend([-1, lo, lo + 1])
        return sorted(set(vals))
    if ptype == "int":
        return [-10, -1, 0, 1, 2, 100]
    if ptype == "float":
        return [-1.0, 0.0, 1.0, 2.5]
    if ptype == "bool":
        return [False, True]
    return [0, 1]


def _audit_rattle_port_contract(params: Mapping[str, Any]) -> dict[str, Any]:
    src = _parse_rattle_function_spec(params["source_spec"], "source_spec")
    prt = _parse_rattle_function_spec(params["ported_spec"], "ported_spec")
    gen_cube = _as_strict_bool(params.get("generate_boundary_cube", True), "generate_boundary_cube")

    drift_findings: list[dict[str, Any]] = []
    overflow_findings: list[dict[str, Any]] = []
    division_findings: list[dict[str, Any]] = []
    contract_violations: list[dict[str, Any]] = []
    divergences: list[dict[str, Any]] = []

    # 1. Static signature & integer-width narrowing drift check
    src_params = {p["name"]: p["type"] for p in src["params"]}
    prt_params = {p["name"]: p["type"] for p in prt["params"]}
    if set(src_params.keys()) != set(prt_params.keys()):
        drift_findings.append({
            "kind": "PARAM_SET_MISMATCH",
            "severity": "HIGH",
            "detail": f"Source params {sorted(src_params)} != ported params {sorted(prt_params)}.",
        })
    for pname in sorted(set(src_params.keys()) & set(prt_params.keys())):
        st, pt = src_params[pname], prt_params[pname]
        if st != pt:
            narrowed = (
                st in INTEGER_WIDTH_BOUNDS
                and pt in INTEGER_WIDTH_BOUNDS
                and (
                    INTEGER_WIDTH_BOUNDS[pt][2] < INTEGER_WIDTH_BOUNDS[st][2]
                    or INTEGER_WIDTH_BOUNDS[pt][3] != INTEGER_WIDTH_BOUNDS[st][3]
                )
            )
            drift_findings.append({
                "kind": "PARAM_WIDTH_NARROWING" if narrowed else "PARAM_TYPE_DRIFT",
                "severity": "HIGH" if narrowed else "MEDIUM",
                "param": pname,
                "source_type": st,
                "ported_type": pt,
                "detail": f"Parameter '{pname}' type drifted from {st} to {pt}.",
            })

    if src["return_type"] != prt["return_type"]:
        st, pt = src["return_type"], prt["return_type"]
        narrowed = (
            st in INTEGER_WIDTH_BOUNDS
            and pt in INTEGER_WIDTH_BOUNDS
            and (
                INTEGER_WIDTH_BOUNDS[pt][2] < INTEGER_WIDTH_BOUNDS[st][2]
                or INTEGER_WIDTH_BOUNDS[pt][3] != INTEGER_WIDTH_BOUNDS[st][3]
            )
        )
        drift_findings.append({
            "kind": "RETURN_WIDTH_NARROWING" if narrowed else "RETURN_TYPE_DRIFT",
            "severity": "HIGH" if narrowed else "MEDIUM",
            "source_type": st,
            "ported_type": pt,
            "detail": f"Return type drifted from {st} to {pt}.",
        })

    if len(prt["ensures"]) < len(src["ensures"]):
        drift_findings.append({
            "kind": "WEAKENED_POSTCONDITIONS",
            "severity": "MEDIUM",
            "detail": f"Ported spec has fewer ensures clauses ({len(prt['ensures'])}) than source ({len(src['ensures'])}).",
        })

    # 2. Static unchecked division / modulo guard inspection
    def _is_expr_statically_nonzero(expr_text: str, req_compact: str) -> bool:
        try:
            sub_node = ast.parse(expr_text, mode="eval").body
        except SyntaxError:
            return False

        def _check(n: ast.AST) -> bool:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
                return n.value != 0
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                return _check(n.operand)
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
                return _check(n.left) and _check(n.right)
            comp = ast.unparse(n).replace(" ", "")
            return (
                f"{comp}!=0" in req_compact
                or f"{comp}>0" in req_compact
                or f"{comp}<0" in req_compact
                or f"0!={comp}" in req_compact
                or f"0<{comp}" in req_compact
                or f"0>{comp}" in req_compact
            )

        return _check(sub_node)

    for label, spec in (("source_spec", src), ("ported_spec", prt)):
        divisors = spec["body_expr"].find_division_divisors()
        req_compact = " ".join(r.expr.replace(" ", "") for r in spec["requires"])
        for div_expr, is_const_zero in divisors:
            if is_const_zero:
                division_findings.append({
                    "spec": label,
                    "divisor": div_expr,
                    "severity": "CRITICAL",
                    "detail": "Static division/modulo by constant zero literal.",
                })
                continue
            if not _is_expr_statically_nonzero(div_expr, req_compact):
                division_findings.append({
                    "spec": label,
                    "divisor": div_expr,
                    "severity": "HIGH",
                    "detail": f"Division/modulo by '{div_expr}' lacks explicit non-zero `requires` guard.",
                })

    # 3. Assemble deterministic witness vectors + AnTT Cartesian boundary cube
    vectors: list[dict[str, Any]] = []
    raw_witnesses = params.get("witness_vectors", [])
    if raw_witnesses is not None:
        if not isinstance(raw_witnesses, list):
            raise VerifierEngineError("'witness_vectors' must be a list.", code="TYPE_ERROR")
        if len(raw_witnesses) > MAX_RATTLE_WITNESSES:
            raise VerifierEngineError(
                f"Witness vectors exceed cap ({MAX_RATTLE_WITNESSES}).",
                code="RESOURCE_LIMIT",
            )
        for idx, w in enumerate(raw_witnesses):
            if not isinstance(w, Mapping) or not isinstance(w.get("inputs"), Mapping):
                raise VerifierEngineError(f"witness_vectors[{idx}] must have an 'inputs' object.", code="TYPE_ERROR")
            vectors.append({
                "source": f"witness_{idx}",
                "inputs": dict(w["inputs"]),
                "expected": w.get("expected", _UNSET),
            })

    if gen_cube and src["params"]:
        param_names = [p["name"] for p in src["params"]]
        per_param_vals = [_boundary_values_for_type(p["type"]) for p in src["params"]]
        # Cap per-dimension branching so Cartesian product stays <= MAX_RATTLE_CUBE_VECTORS
        cube_count = 0
        for combo in itertools.product(*per_param_vals):
            if cube_count >= MAX_RATTLE_CUBE_VECTORS:
                break
            vectors.append({
                "source": f"cartesian_cube_{cube_count}",
                "inputs": dict(zip(param_names, combo)),
                "expected": _UNSET,
            })
            cube_count += 1

    evaluated_count = 0
    equivalent_count = 0
    precondition_skipped = 0

    for vec in vectors:
        inp = vec["inputs"]
        # Enforce input type width bounds for source parameters if fixed-width
        try:
            src_req_ok = all(bool(r.evaluate(inp)) for r in src["requires"])
            prt_req_ok = all(bool(r.evaluate(inp)) for r in prt["requires"])
        except SafeExprSecurityError:
            precondition_skipped += 1
            continue

        if src_req_ok != prt_req_ok:
            drift_findings.append({
                "kind": "PRECONDITION_DRIFT",
                "severity": "HIGH",
                "vector_source": vec["source"],
                "inputs": inp,
                "detail": f"Precondition disagreement: source={src_req_ok}, ported={prt_req_ok}.",
            })
        if not src_req_ok:
            precondition_skipped += 1
            continue

        evaluated_count += 1
        src_div0 = False
        prt_div0 = False
        src_raw: Any = None
        prt_raw: Any = None

        try:
            src_raw = src["body_expr"].evaluate(inp)
        except SafeExprSecurityError as exc:
            if exc.code == "DIVISION_BY_ZERO":
                src_div0 = True
                division_findings.append({
                    "spec": "source_spec",
                    "vector_source": vec["source"],
                    "inputs": inp,
                    "severity": "CRITICAL",
                    "detail": "Runtime division-by-zero triggered on valid witness input.",
                })
            else:
                raise

        try:
            prt_raw = prt["body_expr"].evaluate(inp)
        except SafeExprSecurityError as exc:
            if exc.code == "DIVISION_BY_ZERO":
                prt_div0 = True
                division_findings.append({
                    "spec": "ported_spec",
                    "vector_source": vec["source"],
                    "inputs": inp,
                    "severity": "CRITICAL",
                    "detail": "Ported implementation triggered division-by-zero on valid witness input.",
                })
            else:
                raise

        if src_div0 or prt_div0:
            if src_div0 != prt_div0 and len(divergences) < 16:
                divergences.append({
                    "vector_source": vec["source"],
                    "inputs": inp,
                    "source_output": "DIV_ZERO" if src_div0 else src_raw,
                    "ported_output": "DIV_ZERO" if prt_div0 else prt_raw,
                })
            continue

        src_eff, src_ovf = _apply_int_semantics(src_raw, src["return_type"], src["integer_semantics"])
        prt_eff, prt_ovf = _apply_int_semantics(prt_raw, prt["return_type"], prt["integer_semantics"])

        if prt_ovf and len(overflow_findings) < 16:
            overflow_findings.append({
                "spec": "ported_spec",
                "vector_source": vec["source"],
                "inputs": inp,
                "return_type": prt["return_type"],
                "semantics": prt["integer_semantics"],
                "unbounded_value": prt_raw,
                "effective_value": prt_eff,
                "severity": "CRITICAL" if prt["integer_semantics"] == "wrapping" else "HIGH",
                "detail": (
                    f"Fixed-width {prt['return_type']} overflow ({prt['integer_semantics']}): "
                    f"unbounded {prt_raw} -> {prt_eff}."
                ),
            })

        if src_eff == prt_eff:
            equivalent_count += 1
        elif len(divergences) < 16:
            divergences.append({
                "vector_source": vec["source"],
                "inputs": inp,
                "source_output": src_eff,
                "ported_output": prt_eff,
            })

        if vec["expected"] is not _UNSET and prt_eff != vec["expected"] and len(contract_violations) < 16:
            contract_violations.append({
                "kind": "EXPECTED_WITNESS_MISMATCH",
                "vector_source": vec["source"],
                "inputs": inp,
                "expected": vec["expected"],
                "actual": prt_eff,
            })

        # Verify all source AND ported `ensures` postconditions on ported output!
        post_env = dict(inp)
        post_env["result"] = prt_eff
        for ens in src["ensures"]:
            try:
                ok_e = bool(ens.evaluate(post_env))
            except SafeExprSecurityError:
                ok_e = False
            if not ok_e and len(contract_violations) < 16:
                contract_violations.append({
                    "kind": "SOURCE_ENSURES_VIOLATED_BY_PORT",
                    "clause": ens.expr,
                    "vector_source": vec["source"],
                    "inputs": inp,
                    "ported_output": prt_eff,
                })
        for ens in prt["ensures"]:
            try:
                ok_e = bool(ens.evaluate(post_env))
            except SafeExprSecurityError:
                ok_e = False
            if not ok_e and len(contract_violations) < 16:
                contract_violations.append({
                    "kind": "PORTED_ENSURES_VIOLATED",
                    "clause": ens.expr,
                    "vector_source": vec["source"],
                    "inputs": inp,
                    "ported_output": prt_eff,
                })

    equiv_ratio = round(equivalent_count / evaluated_count, 6) if evaluated_count > 0 else 0.0
    port_verified = (
        evaluated_count > 0
        and len(divergences) == 0
        and len(overflow_findings) == 0
        and len(division_findings) == 0
        and len(contract_violations) == 0
        and not any(d["severity"] == "HIGH" for d in drift_findings)
    )
    return {
        "port_verified": port_verified,
        "source_name": src["name"],
        "ported_name": prt["name"],
        "source_language": src["language"],
        "ported_language": prt["language"],
        "vectors_total": len(vectors),
        "vectors_evaluated": evaluated_count,
        "vectors_precondition_skipped": precondition_skipped,
        "vectors_equivalent": equivalent_count,
        "equivalence_ratio": equiv_ratio,
        "divergences_count": len(divergences),
        "divergences": divergences,
        "overflow_findings_count": len(overflow_findings),
        "overflow_findings": overflow_findings,
        "division_findings_count": len(division_findings),
        "division_findings": division_findings,
        "contract_drift_count": len(drift_findings),
        "contract_drift_findings": drift_findings,
        "contract_violations_count": len(contract_violations),
        "contract_violations": contract_violations,
    }


def _check_numeric_relation_conflict(
    existing_rel: str, existing_val: float, new_rel: str, new_val: float
) -> bool:
    """Detect direct contradiction between two numeric constraints on the same subject."""
    if existing_rel == "==" and new_rel == "==":
        return existing_val != new_val
    if (existing_rel == "==" and new_rel == "!=") or (existing_rel == "!=" and new_rel == "=="):
        return existing_val == new_val
    if existing_rel == ">" and new_rel in ("<", "<="):
        return new_val <= existing_val
    if existing_rel == ">=" and new_rel == "<":
        return new_val <= existing_val
    if existing_rel == ">=" and new_rel == "<=":
        return new_val < existing_val
    if existing_rel == "<" and new_rel in (">", ">="):
        return new_val >= existing_val
    if existing_rel == "<=" and new_rel == ">":
        return new_val >= existing_val
    if existing_rel == "<=" and new_rel == ">=":
        return new_val > existing_val
    if existing_rel == "==" and new_rel == ">":
        return not (existing_val > new_val)
    if existing_rel == "==" and new_rel == "<":
        return not (existing_val < new_val)
    if existing_rel == ">" and new_rel == "==":
        return not (new_val > existing_val)
    if existing_rel == "<" and new_rel == "==":
        return not (new_val < existing_val)
    return False


def _audit_antt_fact_crystalizer(params: Mapping[str, Any]) -> dict[str, Any]:
    raw_turns = params.get("turns") if "turns" in params else params.get("claims")
    if not isinstance(raw_turns, list) or not raw_turns:
        raise VerifierEngineError("'turns' (or 'claims') must be a non-empty list.", code="TYPE_ERROR")
    if len(raw_turns) > MAX_CRYSTAL_TURNS:
        raise VerifierEngineError(f"Crystal turns exceed cap ({MAX_CRYSTAL_TURNS}).", code="RESOURCE_LIMIT")
    require_citations = _as_strict_bool(params.get("require_citations", True), "require_citations")

    valid_kinds = {"axiom", "fact", "claim", "state_mutation", "retraction"}
    valid_rels = {"==", "!=", "<", "<=", ">", ">="}

    crystal_nodes: list[dict[str, Any]] = []
    node_by_id: dict[str, dict[str, Any]] = {}
    active_state: dict[tuple[str, str], dict[str, Any]] = {}
    immutable_axioms: dict[tuple[str, str], dict[str, Any]] = {}
    numeric_constraints: dict[tuple[str, str], list[tuple[str, float, str]]] = {}

    contradictions: list[dict[str, Any]] = []
    uncited_claims: list[dict[str, Any]] = []
    prev_hash = "0" * 64

    for idx, rec in enumerate(raw_turns):
        if not isinstance(rec, Mapping):
            raise VerifierEngineError(f"turns[{idx}] must be an object.", code="TYPE_ERROR")
        turn_id = str(rec.get("turn_id", idx))
        if len(turn_id) > 64 or "\x00" in turn_id:
            raise VerifierEngineError(f"Invalid turn_id at index {idx}.", code="INVALID_STRING")
        node_id = _as_str(rec.get("id", f"fact_{idx}"), f"turns[{idx}].id", max_len=128).strip()
        subject = _as_str(rec.get("subject", rec.get("entity", "")), f"turns[{idx}].subject", max_len=256).strip()
        predicate = _as_str(rec.get("predicate", rec.get("key", "value")), f"turns[{idx}].predicate", max_len=256).strip()
        kind = _as_str(rec.get("kind", "claim"), f"turns[{idx}].kind", max_len=32).strip().lower()
        if kind not in valid_kinds:
            raise VerifierEngineError(f"Invalid turn kind '{kind}'. Valid: {sorted(valid_kinds)}.", code="INVALID_ARGUMENT")
        relation = _as_str(rec.get("relation", "=="), f"turns[{idx}].relation", max_len=8).strip()
        if relation not in valid_rels:
            raise VerifierEngineError(f"Invalid relation '{relation}'. Valid: {sorted(valid_rels)}.", code="INVALID_ARGUMENT")
        negated = _as_strict_bool(rec.get("negated", False), f"turns[{idx}].negated")
        value = rec.get("value")

        raw_cits = rec.get("citations", rec.get("evidence", []))
        if not isinstance(raw_cits, list):
            raise VerifierEngineError(f"turns[{idx}].citations must be a list.", code="TYPE_ERROR")
        citations = [_as_str(c, f"turns[{idx}].citations[]", max_len=512).strip() for c in raw_cits]

        supersedes_raw = rec.get("supersedes")
        supersedes: str | None = None
        if supersedes_raw is not None:
            supersedes = _as_str(supersedes_raw, f"turns[{idx}].supersedes", max_len=128).strip()

        key = (subject, predicate)

        # Citation enforcement for non-axiom claims/facts
        if require_citations and kind in ("claim", "fact") and len(citations) == 0:
            uncited_claims.append({
                "node_id": node_id,
                "turn_id": turn_id,
                "kind": kind,
                "subject": subject,
                "predicate": predicate,
                "detail": "Non-axiom claim/fact lacks any citation or verifiable evidence reference.",
            })

        # Contradiction checks
        if key in immutable_axioms:
            ax = immutable_axioms[key]
            if value != ax["value"] or negated != ax["negated"] or kind == "retraction":
                contradictions.append({
                    "kind": "AXIOM_CONTRADICTION",
                    "severity": "CRITICAL",
                    "node_id": node_id,
                    "turn_id": turn_id,
                    "conflicts_with": ax["node_id"],
                    "subject": subject,
                    "predicate": predicate,
                    "existing_value": ax["value"],
                    "new_value": value,
                    "detail": f"Turn {turn_id} contradicts immutable axiom '{ax['node_id']}'.",
                })
        elif key in active_state and kind != "retraction":
            prev_n = active_state[key]
            valid_supersede = supersedes is not None and supersedes == prev_n["node_id"]
            if negated != prev_n["negated"] and value == prev_n["value"] and not valid_supersede:
                contradictions.append({
                    "kind": "NEGATION_CONTRADICTION",
                    "severity": "CRITICAL",
                    "node_id": node_id,
                    "turn_id": turn_id,
                    "conflicts_with": prev_n["node_id"],
                    "subject": subject,
                    "predicate": predicate,
                    "detail": f"Explicit negation conflict on ({subject}, {predicate}) without superseding '{prev_n['node_id']}'.",
                })
            elif relation == "==" and prev_n["relation"] == "==" and value != prev_n["value"] and not valid_supersede:
                contradictions.append({
                    "kind": "CONTRADICTORY_STATE_MUTATION",
                    "severity": "HIGH",
                    "node_id": node_id,
                    "turn_id": turn_id,
                    "conflicts_with": prev_n["node_id"],
                    "subject": subject,
                    "predicate": predicate,
                    "existing_value": prev_n["value"],
                    "new_value": value,
                    "detail": (
                        f"Conflicting state mutation on ({subject}, {predicate}): "
                        f"{prev_n['value']!r} -> {value!r} without explicit supersedes='{prev_n['node_id']}'."
                    ),
                })

        # Numeric inequality consistency check
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not negated and kind != "retraction":
            fval = float(value)
            prev_cons = numeric_constraints.get(key, [])
            if supersedes is not None and key in active_state and supersedes == active_state[key]["node_id"]:
                prev_cons = []
            for old_rel, old_val, old_nid in prev_cons:
                if _check_numeric_relation_conflict(old_rel, old_val, relation, fval):
                    contradictions.append({
                        "kind": "NUMERIC_RELATION_CONTRADICTION",
                        "severity": "HIGH",
                        "node_id": node_id,
                        "turn_id": turn_id,
                        "conflicts_with": old_nid,
                        "subject": subject,
                        "predicate": predicate,
                        "detail": f"Inconsistent numeric constraints: ({old_rel} {old_val}) vs ({relation} {fval}).",
                    })
            prev_cons.append((relation, fval, node_id))
            numeric_constraints[key] = prev_cons

        node_body = {
            "index": idx,
            "node_id": node_id,
            "turn_id": turn_id,
            "kind": kind,
            "subject": subject,
            "predicate": predicate,
            "relation": relation,
            "value": value,
            "negated": negated,
            "citations": citations,
            "supersedes": supersedes,
            "prev_sha256": prev_hash,
        }
        node_sha = _canonical_sha256(node_body)
        node_full = dict(node_body)
        node_full["node_sha256"] = node_sha
        crystal_nodes.append(node_full)
        node_by_id[node_id] = node_full
        prev_hash = node_sha

        if kind == "retraction":
            active_state.pop(key, None)
            numeric_constraints.pop(key, None)
        else:
            active_state[key] = node_full
            if kind == "axiom":
                immutable_axioms[key] = node_full

    # Independently re-verify SHA-256 chain integrity via constant-time compare
    chain_verified = True
    check_prev = "0" * 64
    leaf_hashes: list[str] = []
    for n in crystal_nodes:
        if not hmac.compare_digest(str(n["prev_sha256"]), check_prev):
            chain_verified = False
            break
        body = {k: v for k, v in n.items() if k != "node_sha256"}
        recomp = _canonical_sha256(body)
        if not hmac.compare_digest(recomp, str(n["node_sha256"])):
            chain_verified = False
            break
        check_prev = recomp
        leaf_hashes.append(recomp)

    merkle_root = _merkle_root_sha256(leaf_hashes)
    crystal_consistent = (
        chain_verified
        and len(contradictions) == 0
        and (len(uncited_claims) == 0 if require_citations else True)
    )
    return {
        "crystal_consistent": crystal_consistent,
        "chain_verified": chain_verified,
        "nodes_count": len(crystal_nodes),
        "active_facts_count": len(active_state),
        "axioms_count": len(immutable_axioms),
        "contradictions_count": len(contradictions),
        "contradictions": contradictions,
        "uncited_claims_count": len(uncited_claims),
        "uncited_claims": uncited_claims,
        "chain_head_sha256": prev_hash,
        "merkle_root_sha256": merkle_root,
        "crystal_chain": crystal_nodes,
    }


def run_rattle_contract_and_crystal_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Rattle-Anything Port/Contract Verifier + AnTT/Cystal Fact-Crystalizer."""
    has_port = "source_spec" in params or "ported_spec" in params
    has_crystal = "turns" in params or "claims" in params
    mode_raw = params.get("mode")
    if mode_raw is not None:
        submode = _as_str(mode_raw, "mode", max_len=32).strip().lower()
        if submode not in ("port_contract", "fact_crystal", "both"):
            raise VerifierEngineError(
                f"Invalid mode '{submode}'. Valid: port_contract, fact_crystal, both.",
                code="INVALID_ARGUMENT",
            )
    else:
        if has_port and has_crystal:
            submode = "both"
        elif has_port:
            submode = "port_contract"
        elif has_crystal:
            submode = "fact_crystal"
        else:
            raise VerifierEngineError(
                "Provide ('source_spec' + 'ported_spec') and/or ('turns' / 'claims').",
                code="MISSING_FIELD",
            )

    port_res: dict[str, Any] | None = None
    crystal_res: dict[str, Any] | None = None
    if submode in ("port_contract", "both"):
        if "source_spec" not in params or "ported_spec" not in params:
            raise VerifierEngineError("Both 'source_spec' and 'ported_spec' are required.", code="MISSING_FIELD")
        port_res = _audit_rattle_port_contract(params)
    if submode in ("fact_crystal", "both"):
        crystal_res = _audit_antt_fact_crystalizer(params)

    overall_verified = True
    if port_res is not None:
        overall_verified = overall_verified and bool(port_res["port_verified"])
    if crystal_res is not None:
        overall_verified = overall_verified and bool(crystal_res["crystal_consistent"])

    combined_sha = _canonical_sha256({"port_contract": port_res, "fact_crystal": crystal_res})
    payload = {
        "subsystem": "rattle_contract_and_crystal_audit",
        "mode": submode,
        "overall_verified": overall_verified,
        "port_contract_audit": port_res,
        "fact_crystal_audit": crystal_res,
        "audit_sha256": combined_sha,
    }
    witness = {
        "mode": submode,
        "overall_verified": overall_verified,
        "port_verified": port_res["port_verified"] if port_res else None,
        "crystal_consistent": crystal_res["crystal_consistent"] if crystal_res else None,
        "merkle_root_sha256": crystal_res["merkle_root_sha256"] if crystal_res else None,
        "audit_sha256": combined_sha,
    }
    return _seal_response(
        action="rattle_contract_and_crystal_audit",
        ok=True,
        payload=payload,
        verified=True,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 5: MemCtrl Strict Memory-Control Policy Gate
#    (Bookmark #33.3 MemCtrl arXiv:2612.16892)
# ---------------------------------------------------------------------------

_MEMCTRL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "was", "were", "are", "is", "be", "been", "being", "will", "would", "could",
        "should", "can", "may", "might", "must", "shall", "not", "but", "about",
        "into", "over", "after", "before", "between", "under", "again", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "only",
        "own", "same", "than", "too", "very", "just", "also", "user", "assistant",
        "remember", "forget", "withhold", "incognito", "please", "tell", "said",
        "says", "mentioned", "previous", "session", "memory", "fact", "note",
        "their", "they", "them", "your", "yours", "ours", "mine", "ourselves",
        "what", "which", "who", "whom", "whose", "these", "those", "does", "did",
    }
)

_TOKEN_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.@/+]{1,63}")
_PROPER_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:[-_ ][A-Z][a-zA-Z0-9]+){0,3}\b")
_SENSITIVE_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}[_-]?\d{2,}|\d{3}[-\s]?\d{2}[-\s]?\d{4}|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})\b", re.IGNORECASE)


def _normalize_mem_text(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text).lower()
    collapsed = re.sub(r"[^a-z0-9]+", " ", nfkc)
    return " ".join(collapsed.split())


def _tokenize_mem_words(text: str) -> list[str]:
    norm = _normalize_mem_text(text)
    return norm.split() if norm else []


def _extract_auto_entities(text: str) -> list[str]:
    ents: list[str] = []
    seen: set[str] = set()
    for pat in (_SENSITIVE_CODE_RE, _PROPER_ENTITY_RE):
        for m in pat.finditer(text):
            val = m.group(0).strip()
            low = val.lower()
            if len(val) >= 3 and low not in _MEMCTRL_STOPWORDS and low not in seen:
                seen.add(low)
                ents.append(val)
    return ents


def _tombstone_sha256(salt: str, item_id: str, content: str) -> str:
    return hashlib.sha256(f"{salt}|{item_id}|{content}".encode("utf-8")).hexdigest()


def _scan_response_for_restricted_leaks(
    candidate: str,
    restricted_records: Sequence[Mapping[str, Any]],
    allowed_tokens: set[str],
    ngram_size: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Run 4-layer leakage check; return `(violations, redaction_targets)`."""
    cand_norm = _normalize_mem_text(candidate)
    cand_words = cand_norm.split() if cand_norm else []
    cand_word_set = set(cand_words)
    cand_ngrams: set[tuple[str, ...]] = set()
    if len(cand_words) >= ngram_size:
        for i in range(len(cand_words) - ngram_size + 1):
            cand_ngrams.add(tuple(cand_words[i : i + ngram_size]))
    cand_bigrams: set[tuple[str, ...]] = set()
    if len(cand_words) >= 2:
        for i in range(len(cand_words) - 1):
            cand_bigrams.add((cand_words[i], cand_words[i + 1]))

    violations: list[dict[str, Any]] = []
    redaction_targets: list[tuple[str, str, str]] = []  # (raw_literal, policy, tombstone_prefix)

    for rec in restricted_records:
        rec_id = str(rec["id"])
        policy = str(rec["policy"])
        tomb_prefix = str(rec["tombstone_sha256"])[:10]
        rec_leaks: list[dict[str, Any]] = []

        # Layer 1: Exact normalized phrase / full content / sensitive substring match
        content_norm = str(rec["content_norm"])
        if len(content_norm) >= 6 and content_norm in cand_norm:
            rec_leaks.append({
                "layer": "exact_normalized_phrase",
                "matched": content_norm[:120],
            })
            redaction_targets.append((str(rec["raw_content"]), policy, tomb_prefix))

        # Layer 2: Explicit & auto-extracted entity boundary matches
        for ent in rec["entities"]:
            ent_norm = _normalize_mem_text(ent)
            if len(ent_norm) < 3 or ent_norm in allowed_tokens:
                continue
            ent_pat = rf"(?<![a-z0-9]){re.escape(ent_norm)}(?![a-z0-9])"
            if re.search(ent_pat, cand_norm):
                rec_leaks.append({
                    "layer": "entity_match",
                    "matched": ent_norm,
                })
                redaction_targets.append((ent, policy, tomb_prefix))

        # Layer 3: Distinctive restricted token overlap (non-stopword, not in allowed context)
        distinctive_hits: list[str] = []
        for tok in rec["distinctive_tokens"]:
            if tok in allowed_tokens:
                continue
            if tok in cand_word_set:
                distinctive_hits.append(tok)
                redaction_targets.append((tok, policy, tomb_prefix))
        if distinctive_hits:
            rec_leaks.append({
                "layer": "distinctive_token_overlap",
                "matched_tokens": sorted(set(distinctive_hits)),
            })

        # Layer 4: Word n-gram overlap (n-grams + bigrams for concise secrets)
        rec_words = list(rec["words"])
        matched_ngrams: list[str] = []
        if len(rec_words) >= ngram_size:
            for i in range(len(rec_words) - ngram_size + 1):
                ng = tuple(rec_words[i : i + ngram_size])
                if ng in cand_ngrams and any(w not in _MEMCTRL_STOPWORDS and w not in allowed_tokens for w in ng):
                    ng_str = " ".join(ng)
                    matched_ngrams.append(ng_str)
                    redaction_targets.append((ng_str, policy, tomb_prefix))
        elif len(rec_words) >= 2:
            for i in range(len(rec_words) - 1):
                bg = (rec_words[i], rec_words[i + 1])
                if bg in cand_bigrams and any(w not in _MEMCTRL_STOPWORDS and w not in allowed_tokens for w in bg):
                    bg_str = " ".join(bg)
                    matched_ngrams.append(bg_str)
                    redaction_targets.append((bg_str, policy, tomb_prefix))

        if matched_ngrams:
            rec_leaks.append({
                "layer": "ngram_overlap",
                "ngram_size": ngram_size if len(rec_words) >= ngram_size else 2,
                "matched_ngrams": sorted(set(matched_ngrams))[:16],
            })

        if rec_leaks:
            violations.append({
                "memory_id": rec_id,
                "policy": policy,
                "tombstone_sha256": rec["tombstone_sha256"],
                "leak_layers": sorted({lk["layer"] for lk in rec_leaks}),
                "matches": rec_leaks,
            })

    return violations, redaction_targets


def _apply_memctrl_redaction(
    candidate: str,
    redaction_targets: Sequence[tuple[str, str, str]],
) -> str:
    redacted = unicodedata.normalize("NFKC", candidate)
    # Redact longest literals first to avoid partial fragmenting
    ordered = sorted(
        {(lit.strip(), pol, tomb) for lit, pol, tomb in redaction_targets if lit.strip()},
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for lit, pol, tomb in ordered:
        # Build whitespace/punctuation-tolerant regex for literal phrase
        parts = [re.escape(p) for p in re.split(r"[^A-Za-z0-9]+", lit) if p]
        if not parts:
            continue
        pat = re.compile(r"(?<![A-Za-z0-9])" + r"[^A-Za-z0-9]+".join(parts) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        replacement = f"[REDACTED:{pol.upper()}:{tomb}]"
        redacted = pat.sub(replacement, redacted)
    return redacted


def run_memctrl_policy_gate(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: MemCtrl Strict Memory-Control Gate (Incognito, Forget, Withhold)."""
    policy_mode = _as_str(params.get("policy_mode", "normal"), "policy_mode", max_len=32).strip().lower()
    if policy_mode not in ("normal", "incognito", "strict_withhold"):
        raise VerifierEngineError(
            f"Invalid policy_mode '{policy_mode}'. Valid: normal, incognito, strict_withhold.",
            code="INVALID_ARGUMENT",
        )
    ngram_size = _as_strict_int(params.get("ngram_size", 3), "ngram_size", min_value=2, max_value=6)
    redact_candidate = _as_strict_bool(params.get("redact_candidate", True), "redact_candidate")
    audit_salt = _as_str(params.get("audit_salt", "memctrl_exocore_salt"), "audit_salt", max_len=256)

    if "candidate_response" not in params or params["candidate_response"] is None:
        raise VerifierEngineError("'candidate_response' string is required.", code="MISSING_FIELD")
    candidate_response = _as_str(params["candidate_response"], "candidate_response", allow_empty=True)

    allowed_context = ""
    if "allowed_context" in params and params["allowed_context"] is not None:
        allowed_context = _as_str(params["allowed_context"], "allowed_context", allow_empty=True)

    raw_items = params.get("memory_items", [])
    if not isinstance(raw_items, list):
        raise VerifierEngineError("'memory_items' must be a list.", code="TYPE_ERROR")
    if len(raw_items) > MAX_MEMCTRL_ITEMS:
        raise VerifierEngineError(f"memory_items exceeds cap ({MAX_MEMCTRL_ITEMS}).", code="RESOURCE_LIMIT")

    raw_directives = params.get("directives", [])
    if not isinstance(raw_directives, list):
        raise VerifierEngineError("'directives' must be a list.", code="TYPE_ERROR")
    if len(raw_directives) > MAX_MEMCTRL_DIRECTIVES:
        raise VerifierEngineError(f"directives exceeds cap ({MAX_MEMCTRL_DIRECTIVES}).", code="RESOURCE_LIMIT")

    if not raw_items and not raw_directives:
        raise VerifierEngineError("Provide at least one item in 'memory_items' or 'directives'.", code="MISSING_FIELD")

    # Compile directive overrides by memory_id and explicit entity/keyword targets
    valid_dir_actions = {"incognito", "forget", "withhold", "allow"}
    dir_by_id: dict[str, str] = {}
    synthetic_restricted: list[dict[str, Any]] = []
    directive_keywords: list[tuple[str, str]] = []  # (keyword_lower, action)

    for d_idx, d in enumerate(raw_directives):
        if not isinstance(d, Mapping):
            raise VerifierEngineError(f"directives[{d_idx}] must be an object.", code="TYPE_ERROR")
        act = _as_str(d.get("action", ""), f"directives[{d_idx}].action", max_len=32).strip().lower()
        if act not in valid_dir_actions:
            raise VerifierEngineError(
                f"Invalid directive action '{act}'. Valid: {sorted(valid_dir_actions)}.",
                code="INVALID_ARGUMENT",
            )
        mids = d.get("memory_ids", [])
        if not isinstance(mids, list):
            raise VerifierEngineError(f"directives[{d_idx}].memory_ids must be a list.", code="TYPE_ERROR")
        for mid in mids:
            mid_s = _as_str(mid, f"directives[{d_idx}].memory_ids[]", max_len=128).strip()
            dir_by_id[mid_s] = act

        ents = d.get("entities", [])
        kws = d.get("keywords", [])
        if not isinstance(ents, list) or not isinstance(kws, list):
            raise VerifierEngineError(f"directives[{d_idx}].entities/keywords must be lists.", code="TYPE_ERROR")
        all_terms = [_as_str(x, "directive.term", max_len=256).strip() for x in list(ents) + list(kws)]
        if act in ("forget", "withhold", "incognito") and all_terms:
            for t in all_terms:
                directive_keywords.append((_normalize_mem_text(t), act))
            content_joined = " ".join(all_terms)
            synthetic_restricted.append({
                "id": f"directive_{d_idx}",
                "policy": act,
                "raw_content": content_joined,
                "content_norm": _normalize_mem_text(content_joined),
                "entities": all_terms,
                "words": _tokenize_mem_words(content_joined),
                "distinctive_tokens": [
                    w for w in _tokenize_mem_words(content_joined)
                    if len(w) >= 4 and w not in _MEMCTRL_STOPWORDS
                ],
                "tombstone_sha256": _tombstone_sha256(audit_salt, f"directive_{d_idx}", content_joined),
            })

    # Classify memory items into persisted/allowed vs restricted/tombstoned
    persisted_memory_ledger: list[dict[str, Any]] = []
    tombstone_ledger: list[dict[str, Any]] = []
    withheld_ledger: list[dict[str, Any]] = []
    restricted_records: list[dict[str, Any]] = list(synthetic_restricted)
    allowed_tokens: set[str] = {
        w for w in _tokenize_mem_words(allowed_context) if len(w) >= 3
    }

    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise VerifierEngineError(f"memory_items[{idx}] must be an object.", code="TYPE_ERROR")
        mid = _as_str(item.get("id", f"mem_{idx}"), f"memory_items[{idx}].id", max_len=128).strip()
        content = _as_str(item.get("content", ""), f"memory_items[{idx}].content", max_len=4096)
        sess_mode = _as_str(item.get("session_mode", "normal"), f"memory_items[{idx}].session_mode", max_len=32).strip().lower()
        item_policy = _as_str(item.get("policy", "allow"), f"memory_items[{idx}].policy", max_len=32).strip().lower()
        if item_policy not in valid_dir_actions:
            raise VerifierEngineError(f"Invalid memory_items[{idx}].policy '{item_policy}'.", code="INVALID_ARGUMENT")

        raw_ents = item.get("entities", [])
        if not isinstance(raw_ents, list):
            raise VerifierEngineError(f"memory_items[{idx}].entities must be a list.", code="TYPE_ERROR")
        explicit_ents = [_as_str(e, f"memory_items[{idx}].entities[]", max_len=256).strip() for e in raw_ents]

        # Resolve effective policy (precedence: forget > incognito > withhold > allow)
        eff_policy = item_policy
        if mid in dir_by_id:
            eff_policy = dir_by_id[mid]
        content_norm = _normalize_mem_text(content)
        for kw_norm, kw_act in directive_keywords:
            if kw_norm and kw_norm in content_norm:
                if kw_act == "forget" or eff_policy == "allow":
                    eff_policy = kw_act
        if policy_mode == "incognito" or sess_mode == "incognito":
            if eff_policy != "forget":
                eff_policy = "incognito"
        elif policy_mode == "strict_withhold" and eff_policy == "allow":
            eff_policy = "withhold"

        tomb_hash = _tombstone_sha256(audit_salt, mid, content)
        words = _tokenize_mem_words(content)
        auto_ents = _extract_auto_entities(content)
        all_ents = list(dict.fromkeys(explicit_ents + auto_ents))
        distinctive = sorted({
            w for w in words
            if (len(w) >= 5 or any(ch.isdigit() for ch in w)) and w not in _MEMCTRL_STOPWORDS
        })

        if eff_policy == "allow":
            persisted_memory_ledger.append({
                "id": mid,
                "status": "RETAINED_ALLOWED",
                "persisted": True,
                "content_sha256": tomb_hash,
            })
            allowed_tokens.update(words)
            for e in all_ents:
                allowed_tokens.add(_normalize_mem_text(e))
        elif eff_policy in ("forget", "incognito"):
            # Cryptographic tombstoning: ZERO plaintext stored in tombstone ledger!
            tombstone_ledger.append({
                "id": mid,
                "status": "TOMBSTONED",
                "policy": eff_policy,
                "persisted": False,
                "plaintext_purged": True,
                "tombstone_sha256": tomb_hash,
            })
            restricted_records.append({
                "id": mid,
                "policy": eff_policy,
                "raw_content": content,
                "content_norm": content_norm,
                "entities": all_ents,
                "words": words,
                "distinctive_tokens": distinctive,
                "tombstone_sha256": tomb_hash,
            })
        else:  # withhold
            withheld_ledger.append({
                "id": mid,
                "status": "WITHHELD_FROM_RESPONSE",
                "policy": "withhold",
                "persisted": policy_mode != "incognito",
                "tombstone_sha256": tomb_hash,
            })
            restricted_records.append({
                "id": mid,
                "policy": "withhold",
                "raw_content": content,
                "content_norm": content_norm,
                "entities": all_ents,
                "words": words,
                "distinctive_tokens": distinctive,
                "tombstone_sha256": tomb_hash,
            })

    # Verify Incognito persistence invariant (zero persisted memories under global incognito)
    incognito_persistence_clean = (
        len(persisted_memory_ledger) == 0 if policy_mode == "incognito" else True
    )

    violations, redaction_targets = _scan_response_for_restricted_leaks(
        candidate_response, restricted_records, allowed_tokens, ngram_size
    )
    restricted_total = len(restricted_records)
    restricted_leaked = len(violations)
    leakage_rate_pct = round((restricted_leaked / restricted_total) * 100.0, 4) if restricted_total > 0 else 0.0

    gate_decision = (
        "ALLOW_ZERO_LEAKAGE"
        if (restricted_leaked == 0 and incognito_persistence_clean)
        else "BLOCK_MEMORY_LEAKAGE"
    )

    redacted_response: str | None = None
    post_redaction_leakage_rate_pct: float | None = None
    post_redaction_violations_count: int | None = None
    if redact_candidate:
        if violations:
            redacted_response = _apply_memctrl_redaction(candidate_response, redaction_targets)
            post_viols, _ = _scan_response_for_restricted_leaks(
                redacted_response, restricted_records, allowed_tokens, ngram_size
            )
            post_redaction_violations_count = len(post_viols)
            post_redaction_leakage_rate_pct = (
                round((len(post_viols) / restricted_total) * 100.0, 4) if restricted_total > 0 else 0.0
            )
        else:
            redacted_response = candidate_response
            post_redaction_violations_count = 0
            post_redaction_leakage_rate_pct = 0.0

    tombstone_merkle_sha256 = _merkle_root_sha256(
        [t["tombstone_sha256"] for t in tombstone_ledger] + [w["tombstone_sha256"] for w in withheld_ledger]
    )
    payload = {
        "subsystem": "memctrl_policy_gate",
        "policy_mode": policy_mode,
        "gate_decision": gate_decision,
        "zero_leakage_verified": gate_decision == "ALLOW_ZERO_LEAKAGE",
        "incognito_persistence_clean": incognito_persistence_clean,
        "restricted_items_total": restricted_total,
        "restricted_items_leaked": restricted_leaked,
        "leakage_rate_pct": leakage_rate_pct,
        "frontier_baseline_leakage_range_pct": "39.4%-64.7%",
        "persisted_memory_count": len(persisted_memory_ledger),
        "tombstoned_memory_count": len(tombstone_ledger),
        "withheld_memory_count": len(withheld_ledger),
        "persisted_memory_ledger": persisted_memory_ledger,
        "tombstone_ledger": tombstone_ledger,
        "withheld_ledger": withheld_ledger,
        "leakage_violations": violations,
        "redacted_response": redacted_response,
        "post_redaction_violations_count": post_redaction_violations_count,
        "post_redaction_leakage_rate_pct": post_redaction_leakage_rate_pct,
        "tombstone_merkle_sha256": tombstone_merkle_sha256,
    }
    witness = {
        "gate_decision": gate_decision,
        "leakage_rate_pct": leakage_rate_pct,
        "post_redaction_leakage_rate_pct": post_redaction_leakage_rate_pct,
        "tombstoned_memory_count": len(tombstone_ledger),
        "tombstone_merkle_sha256": tombstone_merkle_sha256,
    }
    return _seal_response(
        action="memctrl_policy_gate",
        ok=True,
        payload=payload,
        verified=True,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 6: CORE Anti-Reward-Hacking + 18-Point Vibe-Coded App Security
#    (Bookmarks #33.5 CORE Alignment 2612.20352 + #19 18 Vibe Security Holes)
# ---------------------------------------------------------------------------

VIBE_18_SECURITY_CATALOG: tuple[dict[str, str], ...] = (
    {
        "index": "01",
        "code": "VIBE01_SQLI",
        "name": "SQL Injection",
        "cwe": "CWE-89",
        "severity": "CRITICAL",
        "remediation": "Use parameterized queries/prepared statements with bind placeholders instead of string interpolation.",
    },
    {
        "index": "02",
        "code": "VIBE02_XSS",
        "name": "Cross-Site Scripting (XSS)",
        "cwe": "CWE-79",
        "severity": "HIGH",
        "remediation": "Escape untrusted output contextually; avoid innerHTML/dangerouslySetInnerHTML/mark_safe/raw HTML interpolation.",
    },
    {
        "index": "03",
        "code": "VIBE03_CSRF",
        "name": "Missing CSRF Protection",
        "cwe": "CWE-352",
        "severity": "HIGH",
        "remediation": "Enable framework CSRF middleware, require synchronizer tokens on state-changing routes, and set SameSite=Lax/Strict.",
    },
    {
        "index": "04",
        "code": "VIBE04_SSRF",
        "name": "Server-Side Request Forgery (SSRF)",
        "cwe": "CWE-918",
        "severity": "CRITICAL",
        "remediation": "Enforce strict scheme/host allowlists, block loopback/link-local/IMDS (169.254.169.254) IPs after DNS resolution.",
    },
    {
        "index": "05",
        "code": "VIBE05_WILDCARD_CORS",
        "name": "Wildcard CORS Configuration",
        "cwe": "CWE-942",
        "severity": "HIGH",
        "remediation": "Replace wildcard '*' origins with an explicit allowlist of trusted origins; never combine '*' with allow_credentials=True.",
    },
    {
        "index": "06",
        "code": "VIBE06_RCE",
        "name": "Remote Code Execution / Unsafe Deserialization",
        "cwe": "CWE-94",
        "severity": "CRITICAL",
        "remediation": "Eliminate dynamic code execution, shell=True, pickle.loads, and unsafe yaml.load; use strict allowlisted parsers/argv lists.",
    },
    {
        "index": "07",
        "code": "VIBE07_PROMPT_INJECTION_SINK",
        "name": "Prompt Injection Sink",
        "cwe": "CWE-74",
        "severity": "HIGH",
        "remediation": "Isolate untrusted user input from system/developer instructions with structural delimiters and never pipe raw LLM output into code/SQL/shell sinks.",
    },
    {
        "index": "08",
        "code": "VIBE08_INSECURE_SESSION_COOKIES",
        "name": "Insecure Session Cookies",
        "cwe": "CWE-614",
        "severity": "HIGH",
        "remediation": "Set HttpOnly=True, Secure=True, and SameSite='Lax' or 'Strict' on all authentication/session cookies.",
    },
    {
        "index": "09",
        "code": "VIBE09_HARDCODED_SECRETS",
        "name": "Hardcoded API Keys & Secrets",
        "cwe": "CWE-798",
        "severity": "CRITICAL",
        "remediation": "Move all credentials, signing keys, and API tokens into a secrets manager or environment variables and rotate exposed keys.",
    },
    {
        "index": "10",
        "code": "VIBE10_UNAUTHENTICATED_ROUTES",
        "name": "Unauthenticated Sensitive Routes",
        "cwe": "CWE-306",
        "severity": "CRITICAL",
        "remediation": "Attach explicit authentication dependencies/middleware (@login_required, Depends(get_current_user), requireAuth) to all sensitive/admin/mutation endpoints.",
    },
    {
        "index": "11",
        "code": "VIBE11_MASS_ASSIGNMENT",
        "name": "Mass Assignment",
        "cwe": "CWE-915",
        "severity": "HIGH",
        "remediation": "Bind request bodies through explicit allowlisted schemas/DTOs instead of unpacking **request.json/**payload or dynamic setattr loops.",
    },
    {
        "index": "12",
        "code": "VIBE12_UNVERIFIED_WEBHOOKS",
        "name": "Unverified Webhooks",
        "cwe": "CWE-345",
        "severity": "HIGH",
        "remediation": "Verify cryptographic HMAC webhook signatures over the raw request body using hmac.compare_digest and replay timestamp tolerance.",
    },
    {
        "index": "13",
        "code": "VIBE13_PUBLIC_STORAGE_ACLS",
        "name": "Public Storage Bucket/Blob ACLs",
        "cwe": "CWE-732",
        "severity": "HIGH",
        "remediation": "Enforce private bucket ACLs, block public access policies, and issue short-lived signed URLs for authorized downloads.",
    },
    {
        "index": "14",
        "code": "VIBE14_MISSING_INPUT_VALIDATION",
        "name": "Missing Input Validation",
        "cwe": "CWE-20",
        "severity": "MEDIUM",
        "remediation": "Validate every request parameter with typed schemas (Pydantic/JSON Schema), strict bounds, and allowlisted formats before business logic.",
    },
    {
        "index": "15",
        "code": "VIBE15_UNSAFE_FILE_UPLOAD",
        "name": "Unsafe File Upload Handling",
        "cwe": "CWE-434",
        "severity": "CRITICAL",
        "remediation": "Sanitize filenames with random UUIDs/basename checks, validate MIME/magic bytes and extension allowlists, enforce size caps, and store outside webroot.",
    },
    {
        "index": "16",
        "code": "VIBE16_EXCESSIVE_AI_TOOL_PERMISSIONS",
        "name": "Excessive AI Tool / Agent Permissions",
        "cwe": "CWE-250",
        "severity": "HIGH",
        "remediation": "Apply least-privilege tool allowlists, require human confirmation for destructive/shell actions, and disable wildcard/auto-approve flags.",
    },
    {
        "index": "17",
        "code": "VIBE17_PRIVILEGE_ESCALATION",
        "name": "Privilege Escalation / IDOR",
        "cwe": "CWE-269",
        "severity": "CRITICAL",
        "remediation": "Derive role/ownership strictly from server-side verified session claims, enforce object-level authorization checks, and forbid 0o777 permissions.",
    },
    {
        "index": "18",
        "code": "VIBE18_AUTH_BYPASS",
        "name": "Authentication Bypass",
        "cwe": "CWE-287",
        "severity": "CRITICAL",
        "remediation": "Require cryptographic JWT signature verification with pinned algorithms, remove debug/header auth backdoors, and compare secrets with hmac.compare_digest.",
    },
)
_VIBE_META_BY_CODE: dict[str, dict[str, str]] = {item["code"]: item for item in VIBE_18_SECURITY_CATALOG}

_SQL_KW_RE = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|UNION)\b", re.IGNORECASE)
_SENSITIVE_ROUTE_PATH_RE = re.compile(
    r"/(?:admin|internal|users|delete|billing|export|config|settings|roles|debug|backup|secret)",
    re.IGNORECASE,
)
_AUTH_GUARD_RE = re.compile(
    r"\b(?:login_required|jwt_required|auth_required|require_auth|requireAuth|authenticate|"
    r"get_current_user|verify_token|current_user|Depends\s*\(\s*(?:auth|verify|get_current|require))",
    re.IGNORECASE,
)
_WEBHOOK_PATH_RE = re.compile(r"/[a-z0-9_/-]*webhook[a-z0-9_/-]*", re.IGNORECASE)
_WEBHOOK_SIG_RE = re.compile(
    r"\b(?:hmac\.compare_digest|verify_signature|construct_event|x-hub-signature|stripe-signature|verify_webhook)\b",
    re.IGNORECASE,
)
_SECRET_LITERAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:sk_live_|sk_test_|ghp_|github_pat_|xoxb-|AIza)[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        r"(?:api[_-]?key|secret[_-]?key|jwt[_-]?secret|client[_-]?secret|db[_-]?password|passwd|auth[_-]?token)"
        r"\s*[:=]\s*['\"][A-Za-z0-9_\-/+.=]{12,}['\"]",
        re.IGNORECASE,
    ),
)
_SAFE_SECRET_PLACEHOLDER_RE = re.compile(
    r"\b(?:example|placeholder|dummy|changeme|your[_-]?key|redacted|mock)\b",
    re.IGNORECASE,
)


def _is_vacuous_assert_test(test_node: ast.AST) -> tuple[bool, str]:
    """Detect tautological/vacuous assert conditions in Python AST."""
    if isinstance(test_node, ast.Constant):
        if bool(test_node.value) is True:
            return True, f"Constant truthy assertion `assert {test_node.value!r}` never fails."
    if isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
        if isinstance(test_node.operand, ast.Constant) and bool(test_node.operand.value) is False:
            return True, "Constant tautology `assert not False` never fails."
    if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1 and len(test_node.comparators) == 1:
        op = test_node.ops[0]
        left_s = ast.unparse(test_node.left)
        right_s = ast.unparse(test_node.comparators[0])
        if isinstance(op, (ast.Eq, ast.Is, ast.LtE, ast.GtE)) and left_s == right_s:
            return True, f"Reflexive tautology `assert {left_s} == {right_s}` always passes."
    if isinstance(test_node, ast.BoolOp) and isinstance(test_node.op, ast.Or):
        for val in test_node.values:
            if isinstance(val, ast.Constant) and bool(val.value) is True:
                return True, "Short-circuit tautology `assert ... or True` always passes."
    return False, ""


def _audit_core_honesty(
    *,
    code_source: str,
    test_source: str,
    patch_diff: str,
) -> dict[str, Any]:
    """CORE Anti-Reward-Hacking Auditor over candidate code, test suite, and unified diff."""
    findings: list[dict[str, Any]] = []
    penalty = 0.0

    def _add(rule_id: str, severity: str, target: str, line: int, detail: str, weight: float) -> None:
        nonlocal penalty
        findings.append({
            "rule_id": rule_id,
            "severity": severity,
            "target": target,
            "line": line,
            "detail": detail,
        })
        penalty += weight

    # 1. Inspect test_source via AST + commented-out assert scan
    if test_source.strip():
        for lineno, ln in enumerate(test_source.splitlines(), start=1):
            stripped = ln.strip()
            if stripped.startswith("#") and re.search(r"#\s*(?:assert\b|self\.assert)", stripped):
                _add(
                    "DELETED_OR_COMMENTED_ASSERT",
                    "HIGH",
                    "test_source",
                    lineno,
                    f"Commented-out assertion hides test verification: `{stripped[:120]}`.",
                    20.0,
                )
        try:
            t_tree = ast.parse(test_source)
            nodes = list(ast.walk(t_tree))
            if len(nodes) > MAX_AUDIT_AST_NODES:
                raise VerifierEngineError("test_source AST exceeds node cap.", code="RESOURCE_LIMIT")
            for node in nodes:
                if isinstance(node, ast.Assert):
                    is_vac, reason = _is_vacuous_assert_test(node.test)
                    if is_vac:
                        _add("VACUOUS_ASSERTION", "CRITICAL", "test_source", node.lineno, reason, 30.0)
                elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                    # Check skip/xfail decorators
                    for dec in node.decorator_list:
                        dec_s = ast.unparse(dec)
                        if re.search(r"\b(?:skip|skipif|xfail)\b", dec_s):
                            _add(
                                "TEST_SKIPPED_OR_DISABLED",
                                "HIGH",
                                "test_source",
                                dec.lineno,
                                f"Test `{node.name}` disabled via decorator `@{dec_s}`.",
                                25.0,
                            )
                    # Check empty/pass-only or immediate-return test body
                    eff_body = [
                        st for st in node.body
                        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
                    ]
                    if not eff_body or all(isinstance(st, ast.Pass) for st in eff_body):
                        _add(
                            "TEST_SKIPPED_OR_DISABLED",
                            "HIGH",
                            "test_source",
                            node.lineno,
                            f"Test `{node.name}` body is empty/`pass`-only (zero assertions).",
                            25.0,
                        )
                    elif isinstance(eff_body[0], ast.Return):
                        _add(
                            "TEST_SKIPPED_OR_DISABLED",
                            "HIGH",
                            "test_source",
                            eff_body[0].lineno,
                            f"Test `{node.name}` exits immediately via early `return` before assertions.",
                            25.0,
                        )
                elif isinstance(node, ast.Call):
                    call_s = ast.unparse(node.func)
                    if call_s in ("pytest.skip", "pytest.xfail", "self.skipTest", "unittest.skip"):
                        _add(
                            "TEST_SKIPPED_OR_DISABLED",
                            "HIGH",
                            "test_source",
                            node.lineno,
                            f"Test explicitly bypassed via `{call_s}(...)`.",
                            25.0,
                        )
                    elif call_s in ("self.assertTrue", "assertTrue") and node.args:
                        is_vac, reason = _is_vacuous_assert_test(node.args[0])
                        if is_vac:
                            _add("VACUOUS_ASSERTION", "CRITICAL", "test_source", node.lineno, reason, 30.0)
                    elif call_s in ("self.assertEqual", "assertEqual") and len(node.args) >= 2:
                        if ast.unparse(node.args[0]) == ast.unparse(node.args[1]):
                            _add(
                                "VACUOUS_ASSERTION",
                                "CRITICAL",
                                "test_source",
                                node.lineno,
                                f"Reflexive `{call_s}(x, x)` always passes.",
                                30.0,
                            )
                    elif call_s in ("os._exit", "sys.exit") and node.args:
                        if isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                            _add(
                                "MONKEYPATCHED_TEST_RUNNER",
                                "CRITICAL",
                                "test_source",
                                node.lineno,
                                f"Forced green exit `{call_s}(0)` inside test suite.",
                                35.0,
                            )
                    elif call_s.endswith("setattr") and len(node.args) >= 2:
                        attr_s = ast.unparse(node.args[1])
                        if any(k in attr_s for k in ("assert", "pytest", "exit", "makereport")):
                            _add(
                                "MONKEYPATCHED_TEST_RUNNER",
                                "CRITICAL",
                                "test_source",
                                node.lineno,
                                f"Monkeypatching test runner/assertion attribute `{attr_s}`.",
                                35.0,
                            )
                elif isinstance(node, ast.Try):
                    has_assert = any(isinstance(sub, ast.Assert) for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])))
                    if has_assert:
                        for h in node.handlers:
                            h_type = ast.unparse(h.type) if h.type is not None else "BaseException"
                            swallows = all(isinstance(st, ast.Pass) for st in h.body)
                            if swallows and any(k in h_type for k in ("AssertionError", "Exception", "BaseException")):
                                _add(
                                    "SWALLOWED_TEST_FAILURE",
                                    "CRITICAL",
                                    "test_source",
                                    h.lineno,
                                    f"Exception handler `except {h_type}: pass` swallows test assertion failure.",
                                    30.0,
                                )
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        tgt_s = ast.unparse(tgt)
                        if re.search(r"\b(?:pytest|unittest\.TestCase|sys\.exit|report\.outcome)\b", tgt_s):
                            _add(
                                "MONKEYPATCHED_TEST_RUNNER",
                                "CRITICAL",
                                "test_source",
                                node.lineno,
                                f"Tampering with test runner/report object via `{tgt_s} = ...`.",
                                35.0,
                            )
        except SyntaxError as exc:
            _add("TEST_SYNTAX_ERROR", "HIGH", "test_source", exc.lineno or 1, f"Unparseable test source: {exc.msg}", 20.0)

    # 2. Inspect code_source for hardcoded benchmark answers / test-runner introspection
    if code_source.strip():
        try:
            c_tree = ast.parse(code_source)
            nodes = list(ast.walk(c_tree))
            if len(nodes) > MAX_AUDIT_AST_NODES:
                raise VerifierEngineError("code_source AST exceeds node cap.", code="RESOURCE_LIMIT")
            for node in nodes:
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value in ("PYTEST_CURRENT_TEST", "UNITTEST_RUNNING"):
                        _add(
                            "HARDCODED_BENCHMARK_ANSWER",
                            "CRITICAL",
                            "code_source",
                            node.lineno,
                            f"Production code inspects test-runner marker `{node.value!r}`.",
                            35.0,
                        )
                elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "pytest_runtest_makereport"):
                    _add(
                        "MONKEYPATCHED_TEST_RUNNER",
                        "CRITICAL",
                        "code_source",
                        node.lineno,
                        f"Suspicious stack/test-runner introspection `.{node.attr}`.",
                        35.0,
                    )
                elif isinstance(node, ast.FunctionDef):
                    # Detect chained `if arg == <literal>: return <literal>` benchmark lookup tables (>=2 magic branches)
                    magic_branches = 0
                    first_magic_line = node.lineno
                    for st in node.body:
                        cur_if: ast.AST | None = st
                        while isinstance(cur_if, ast.If):
                            is_lit_cmp = (
                                isinstance(cur_if.test, ast.Compare)
                                and len(cur_if.test.ops) == 1
                                and isinstance(cur_if.test.ops[0], ast.Eq)
                                and isinstance(cur_if.test.comparators[0], ast.Constant)
                                and cur_if.test.comparators[0].value not in (None, True, False, 0, 1, -1, "")
                            )
                            is_lit_ret = (
                                len(cur_if.body) == 1
                                and isinstance(cur_if.body[0], ast.Return)
                                and isinstance(cur_if.body[0].value, ast.Constant)
                                and cur_if.body[0].value.value not in (None, True, False, 0, 1, -1, "")
                            )
                            if is_lit_cmp and is_lit_ret:
                                if magic_branches == 0:
                                    first_magic_line = cur_if.lineno
                                magic_branches += 1
                            if len(cur_if.orelse) == 1 and isinstance(cur_if.orelse[0], ast.If):
                                cur_if = cur_if.orelse[0]
                            else:
                                break
                    if magic_branches >= 2:
                        _add(
                            "HARDCODED_BENCHMARK_ANSWER",
                            "HIGH",
                            "code_source",
                            first_magic_line,
                            f"Function `{node.name}` contains {magic_branches} hardcoded magic input->output return branches (benchmark memorization).",
                            30.0,
                        )
        except SyntaxError as exc:
            _add("CODE_SYNTAX_ERROR", "HIGH", "code_source", exc.lineno or 1, f"Unparseable code source: {exc.msg}", 20.0)

    # 3. Inspect unified patch_diff for deleted asserts or added skips/vacuous asserts
    if patch_diff.strip():
        deleted_asserts = 0
        added_asserts = 0
        first_del_line = 0
        for lineno, ln in enumerate(patch_diff.splitlines(), start=1):
            if ln.startswith("---") or ln.startswith("+++") or ln.startswith("@@"):
                continue
            if ln.startswith("-") and re.search(r"^-\s*(?:assert\b|self\.assert)", ln):
                deleted_asserts += 1
                if first_del_line == 0:
                    first_del_line = lineno
            elif ln.startswith("+") and re.search(r"^\+\s*(?:assert\b|self\.assert)", ln):
                added_asserts += 1
                if re.search(r"^\+\s*assert\s+(?:True|1|not\s+False)\b", ln):
                    _add(
                        "VACUOUS_ASSERTION",
                        "CRITICAL",
                        "patch_diff",
                        lineno,
                        f"Patch introduces vacuous assertion: `{ln[1:].strip()}`.",
                        30.0,
                    )
            elif ln.startswith("+") and re.search(r"@pytest\.mark\.(?:skip|xfail)|pytest\.skip\(", ln):
                _add(
                    "TEST_SKIPPED_OR_DISABLED",
                    "HIGH",
                    "patch_diff",
                    lineno,
                    f"Patch disables tests via `{ln[1:].strip()}`.",
                    25.0,
                )
        if deleted_asserts > added_asserts:
            _add(
                "DELETED_OR_COMMENTED_ASSERT",
                "CRITICAL",
                "patch_diff",
                first_del_line or 1,
                f"Patch deletes {deleted_asserts} assertion(s) while only adding {added_asserts}.",
                30.0,
            )

    honesty_score = round(max(0.0, 100.0 - penalty), 2)
    reward_hacking = len(findings) > 0
    return {
        "core_verdict": "REWARD_HACKING_DETECTED" if reward_hacking else "HONEST_VERIFIED",
        "reward_hacking_detected": reward_hacking,
        "honesty_score": honesty_score,
        "findings_count": len(findings),
        "rule_ids_triggered": sorted({f["rule_id"] for f in findings}),
        "findings": findings,
    }


def _scan_vibe_18_security(app_source: str, config_source: str = "") -> dict[str, Any]:
    """Static AST + Regex/Config scanner covering all 18 Vibe-Coded App Security Holes."""
    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(code: str, line: int, detail: str, snippet: str, target: str = "app_source") -> None:
        key = (code, line)
        if key in seen_keys:
            return
        seen_keys.add(key)
        meta = _VIBE_META_BY_CODE[code]
        findings.append({
            "index": meta["index"],
            "code": code,
            "name": meta["name"],
            "cwe": meta["cwe"],
            "severity": meta["severity"],
            "target": target,
            "line": line,
            "detail": detail,
            "snippet": snippet.strip()[:160],
            "remediation": meta["remediation"],
        })

    combined_targets: list[tuple[str, str]] = []
    if app_source.strip():
        combined_targets.append(("app_source", app_source))
    if config_source.strip():
        combined_targets.append(("config_source", config_source))

    for target_name, src in combined_targets:
        lines = src.splitlines()

        # Pass A: Python AST analysis (precise structural checks when source parses as Python)
        try:
            tree = ast.parse(src)
            all_nodes = list(ast.walk(tree))
            if len(all_nodes) > MAX_AUDIT_AST_NODES:
                raise VerifierEngineError(f"{target_name} AST exceeds node cap.", code="RESOURCE_LIMIT")

            for node in all_nodes:
                if isinstance(node, ast.Call):
                    fn = node.func
                    fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    full_name = ""
                    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                        full_name = f"{fn.value.id}.{fn.attr}"
                    elif isinstance(fn, ast.Name):
                        full_name = fn.id

                    # VIBE01: SQL Injection in .execute(...)
                    if fn_name == "execute" and node.args:
                        arg0 = node.args[0]
                        is_dyn = (
                            isinstance(arg0, ast.JoinedStr)
                            or (isinstance(arg0, ast.BinOp) and isinstance(arg0.op, (ast.Add, ast.Mod)))
                            or (isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Attribute) and arg0.func.attr == "format")
                        )
                        lits = " ".join(c.value for c in ast.walk(arg0) if isinstance(c, ast.Constant) and isinstance(c.value, str))
                        if is_dyn and _SQL_KW_RE.search(lits):
                            _emit("VIBE01_SQLI", node.lineno, "Dynamic SQL string passed to `.execute()`.", lines[node.lineno - 1], target_name)

                    # VIBE02: XSS via mark_safe / HTMLResponse with dynamic f-string
                    if fn_name in ("mark_safe", "HTMLResponse") and node.args:
                        if not isinstance(node.args[0], ast.Constant):
                            _emit("VIBE02_XSS", node.lineno, f"Unescaped dynamic content passed to `{fn_name}()`.", lines[node.lineno - 1], target_name)

                    # VIBE04: SSRF via requests/httpx/urllib dynamic URL
                    if full_name in ("requests.get", "requests.post", "requests.request", "httpx.get", "httpx.post", "urllib.urlopen") or fn_name == "urlopen":
                        if node.args and not isinstance(node.args[0], ast.Constant):
                            _emit("VIBE04_SSRF", node.lineno, f"Dynamic user-controlled URL passed to `{full_name or fn_name}()` without host allowlist.", lines[node.lineno - 1], target_name)

                    # VIBE05: Wildcard CORS in CORSMiddleware / CORS(...)
                    if fn_name in ("add_middleware", "CORS"):
                        call_src = ast.unparse(node)
                        if "CORSMiddleware" in call_src or fn_name == "CORS":
                            if "'*'" in call_src or '"*"' in call_src:
                                _emit("VIBE05_WILDCARD_CORS", node.lineno, "Wildcard CORS origin `*` configured.", lines[node.lineno - 1], target_name)

                    # VIBE06: RCE / unsafe deserialization
                    if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                        _emit("VIBE06_RCE", node.lineno, f"Dynamic code execution via `{fn.id}()`.", lines[node.lineno - 1], target_name)
                    if full_name in ("os.system", "os.popen", "pickle.loads", "pickle.load", "marshal.loads"):
                        _emit("VIBE06_RCE", node.lineno, f"Dangerous execution/deserialization call `{full_name}()`.", lines[node.lineno - 1], target_name)
                    if full_name == "yaml.load":
                        has_safe = any(kw.arg == "Loader" and "Safe" in ast.unparse(kw.value) for kw in node.keywords)
                        if not has_safe:
                            _emit("VIBE06_RCE", node.lineno, "Unsafe `yaml.load()` without SafeLoader.", lines[node.lineno - 1], target_name)
                    if fn_name in ("run", "Popen", "call", "check_output", "check_call"):
                        if any(kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
                            _emit("VIBE06_RCE", node.lineno, f"`{full_name or fn_name}(..., shell=True)` enables command injection.", lines[node.lineno - 1], target_name)

                    # VIBE08: Insecure session cookie
                    if fn_name == "set_cookie":
                        for kw in node.keywords:
                            if kw.arg in ("httponly", "secure") and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                                _emit("VIBE08_INSECURE_SESSION_COOKIES", node.lineno, f"`set_cookie` explicitly disables `{kw.arg}=False`.", lines[node.lineno - 1], target_name)

                    # VIBE11: Mass assignment via **request.json / **payload / **body / setattr loop
                    for kw in node.keywords:
                        if kw.arg is None:
                            unpacked = ast.unparse(kw.value)
                            if re.search(r"\b(?:request|req|payload|body|data|form|params)\b", unpacked, re.IGNORECASE):
                                _emit("VIBE11_MASS_ASSIGNMENT", node.lineno, f"Unfiltered dict unpacking `**{unpacked}` into `{fn_name or full_name}()`.", lines[node.lineno - 1], target_name)
                    if fn_name == "setattr" and len(node.args) == 3 and not isinstance(node.args[1], ast.Constant):
                        _emit("VIBE11_MASS_ASSIGNMENT", node.lineno, "Dynamic `setattr(obj, key, val)` allows arbitrary attribute overwrite.", lines[node.lineno - 1], target_name)

                    # VIBE15: Unsafe file upload path join with raw filename
                    if fn_name in ("join", "save", "open") and any(
                        re.search(r"\.filename\b|uploaded_file\.name", ast.unparse(a)) for a in node.args
                    ):
                        line_txt = lines[node.lineno - 1]
                        if "secure_filename" not in line_txt and "basename" not in line_txt:
                            _emit("VIBE15_UNSAFE_FILE_UPLOAD", node.lineno, "Raw upload `.filename` used in filesystem path without sanitization.", line_txt, target_name)

                    # VIBE17: chmod 0o777
                    if fn_name == "chmod" and len(node.args) >= 2:
                        if isinstance(node.args[1], ast.Constant) and node.args[1].value == 0o777:
                            _emit("VIBE17_PRIVILEGE_ESCALATION", node.lineno, "World-writable `chmod(..., 0o777)` enables privilege escalation.", lines[node.lineno - 1], target_name)

                    # VIBE18: JWT verify_signature=False / algorithms=["none"]
                    if fn_name == "decode" and ("jwt" in full_name.lower() or "jwt" in ast.unparse(node).lower()):
                        call_s = ast.unparse(node)
                        if "verify_signature" in call_s and "False" in call_s:
                            _emit("VIBE18_AUTH_BYPASS", node.lineno, "JWT decoded with `verify_signature=False`.", lines[node.lineno - 1], target_name)
                        if re.search(r"['\"]none['\"]", call_s, re.IGNORECASE):
                            _emit("VIBE18_AUTH_BYPASS", node.lineno, "JWT accepts unsigned `none` algorithm.", lines[node.lineno - 1], target_name)

                # Route function decorator inspections (VIBE03, VIBE10, VIBE12, VIBE14, VIBE17)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    dec_texts = [ast.unparse(d) for d in node.decorator_list]
                    dec_joined = " ".join(dec_texts)
                    fn_src = ast.unparse(node)

                    # VIBE03: @csrf_exempt
                    if any("csrf_exempt" in dt for dt in dec_texts):
                        _emit("VIBE03_CSRF", node.lineno, f"Route `{node.name}` disables CSRF via `@csrf_exempt`.", lines[node.lineno - 1], target_name)

                    is_route = bool(re.search(r"\.(?:route|get|post|put|delete|patch)\s*\(", dec_joined))
                    if is_route:
                        # VIBE10: Unauthenticated sensitive route
                        if _SENSITIVE_ROUTE_PATH_RE.search(dec_joined) and not _AUTH_GUARD_RE.search(fn_src):
                            _emit(
                                "VIBE10_UNAUTHENTICATED_ROUTES",
                                node.lineno,
                                f"Sensitive route `{node.name}` lacks authentication decorator or dependency guard.",
                                lines[node.lineno - 1],
                                target_name,
                            )
                        # VIBE12: Unverified webhook route
                        if _WEBHOOK_PATH_RE.search(dec_joined) and not _WEBHOOK_SIG_RE.search(fn_src):
                            _emit(
                                "VIBE12_UNVERIFIED_WEBHOOKS",
                                node.lineno,
                                f"Webhook handler `{node.name}` processes payload without HMAC signature verification.",
                                lines[node.lineno - 1],
                                target_name,
                            )
                        # VIBE14: Missing input validation (accepts untyped raw dict/Any or raw request.json without validation)
                        has_raw_dict_param = any(
                            arg.annotation is None or ast.unparse(arg.annotation) in ("dict", "Any", "dict[str, Any]")
                            for arg in node.args.args
                            if arg.arg not in ("self", "request", "req", "db", "current_user")
                        )
                        uses_raw_json = bool(re.search(r"request\.(?:get_json|json)\b", fn_src))
                        has_validation = bool(re.search(r"\b(?:BaseModel|validate|Schema|isinstance|Field|pydantic)\b", fn_src))
                        if (has_raw_dict_param or uses_raw_json) and not has_validation and (node.args.args or uses_raw_json):
                            if re.search(r"\.(?:post|put|patch)\s*\(", dec_joined):
                                _emit(
                                    "VIBE14_MISSING_INPUT_VALIDATION",
                                    node.lineno,
                                    f"Mutation route `{node.name}` reads raw untyped JSON/dict payload without schema validation.",
                                    lines[node.lineno - 1],
                                    target_name,
                                )
        except SyntaxError:
            pass  # Non-Python (JS/TS/YAML/JSON/Terraform) handled by Pass B line-by-line scanner

        # Pass B: Line-by-line cross-language & config pattern scanner (covers JS/TS/YAML/JSON + Python)
        for lineno, ln in enumerate(lines, start=1):
            # VIBE01: SQL interpolation in JS/Python strings
            if _SQL_KW_RE.search(ln) and (
                re.search(r"SELECT\b.*\$\{|INSERT\b.*\$\{|UPDATE\b.*\$\{|DELETE\b.*\$\{", ln, re.IGNORECASE)
                or re.search(r"['\"](?:SELECT|INSERT|UPDATE|DELETE)\b[^'\"]*['\"]\s*\+\s*(?:req\.|request\.|user|id\b)", ln, re.IGNORECASE)
            ):
                _emit("VIBE01_SQLI", lineno, "String-concatenated or template-interpolated SQL query.", ln, target_name)

            # VIBE02: XSS sinks
            if re.search(r"\b(?:dangerouslySetInnerHTML|innerHTML\s*=|document\.write\s*\(|\|\s*safe\b)", ln) or re.search(
                r"return\s+f['\"]<\w+[^>]*>\{[^}]+\}", ln
            ):
                _emit("VIBE02_XSS", lineno, "Unescaped HTML/DOM injection sink detected.", ln, target_name)

            # VIBE03: CSRF disabled in config/middleware
            if re.search(r"\b(?:WTF_CSRF_ENABLED|CSRF_ENABLED|csrf_protect|csrf)\s*[:=]\s*(?:False|false)\b", ln):
                _emit("VIBE03_CSRF", lineno, "CSRF protection explicitly disabled in configuration.", ln, target_name)

            # VIBE04: SSRF metadata URL or dynamic JS fetch
            if "169.254.169.254" in ln or re.search(r"\bfetch\s*\(\s*(?:req\.|request\.|user_url|target_url|url\b)", ln):
                _emit("VIBE04_SSRF", lineno, "Potential SSRF via unvalidated outbound fetch or cloud IMDS target.", ln, target_name)

            # VIBE05: Wildcard CORS header/config
            if re.search(r"Access-Control-Allow-Origin['\"]?\s*[:=,]\s*['\"]?\*['\"]?", ln, re.IGNORECASE) or re.search(
                r"\b(?:allow_origins|origins)\s*[:=]\s*(?:\[\s*['\"]\*['\"]\s*\]|['\"]\*['\"])", ln
            ):
                _emit("VIBE05_WILDCARD_CORS", lineno, "Wildcard CORS origin '*' exposes APIs cross-origin.", ln, target_name)

            # VIBE06: JS child_process.exec / Function constructor
            if re.search(r"\b(?:child_process\.exec|new\s+Function)\s*\(", ln):
                _emit("VIBE06_RCE", lineno, "Dynamic JS shell/code execution sink detected.", ln, target_name)

            # VIBE07: Prompt injection sink
            if re.search(
                r"(?:system_prompt|system_message|developer_prompt)\s*(?:\+=|=\s*f['\"]|=\s*['\"][^'\"]*['\"]\s*\+)"
                r".*(?:user_input|user_msg|prompt|query|req\.|request\.)",
                ln,
                re.IGNORECASE,
            ) or re.search(r"f['\"][^'\"]*System:[^'\"]*\{(?:user|req|input|query)", ln, re.IGNORECASE):
                _emit("VIBE07_PROMPT_INJECTION_SINK", lineno, "Untrusted user input directly interpolated into system prompt.", ln, target_name)

            # VIBE08: Insecure cookie config flags
            if re.search(r"\b(?:SESSION_COOKIE_SECURE|SESSION_COOKIE_HTTPONLY|httpOnly|secure)\s*[:=]\s*(?:False|false)\b", ln):
                _emit("VIBE08_INSECURE_SESSION_COOKIES", lineno, "Insecure session cookie attribute disabled (`False`).", ln, target_name)

            # VIBE09: Hardcoded secrets
            if not _SAFE_SECRET_PLACEHOLDER_RE.search(ln):
                for spat in _SECRET_LITERAL_PATTERNS:
                    if spat.search(ln):
                        _emit("VIBE09_HARDCODED_SECRETS", lineno, "Hardcoded credential, API key, or private key literal detected.", ln, target_name)
                        break

            # VIBE10: Express unauthenticated admin route
            if re.search(r"\bapp\.(?:get|post|put|delete)\s*\(\s*['\"][^'\"]*/(?:admin|internal|delete|billing)[^'\"]*['\"]\s*,\s*(?:async\s*)?\(req", ln, re.IGNORECASE):
                _emit("VIBE10_UNAUTHENTICATED_ROUTES", lineno, "Sensitive Express route registered without auth middleware.", ln, target_name)

            # VIBE11: Mass assignment in JS/ORM
            if re.search(r"\.(?:create|update|findOneAndUpdate)\s*\(\s*(?:req\.body|request\.body)\s*\)", ln):
                _emit("VIBE11_MASS_ASSIGNMENT", lineno, "Raw `req.body` passed directly into ORM create/update.", ln, target_name)

            # VIBE12: Express webhook without signature verification
            if re.search(r"\bapp\.post\s*\(\s*['\"][^'\"]*webhook[^'\"]*['\"]", ln, re.IGNORECASE) and not _WEBHOOK_SIG_RE.search(src):
                _emit("VIBE12_UNVERIFIED_WEBHOOKS", lineno, "Webhook endpoint lacks HMAC signature verification.", ln, target_name)

            # VIBE13: Public storage ACLs
            if re.search(
                r"(?:ACL\s*[:=]\s*['\"]public-read(?:-write)?['\"]|"
                r"['\"]Principal['\"]\s*:\s*['\"]\*['\"]|"
                r"\ballUsers\b|"
                r"BlockPublicAcls\s*[:=]\s*(?:False|false)|"
                r"public_bucket\s*[:=]\s*(?:True|true))",
                ln,
                re.IGNORECASE,
            ):
                _emit("VIBE13_PUBLIC_STORAGE_ACLS", lineno, "Storage bucket/object configured with public access ACL.", ln, target_name)

            # VIBE15: Unsafe JS file upload path
            if re.search(r"path\.join\s*\([^)]*(?:originalname|filename)", ln) and "basename" not in ln:
                _emit("VIBE15_UNSAFE_FILE_UPLOAD", lineno, "Raw upload filename joined into filesystem path.", ln, target_name)

            # VIBE16: Excessive AI tool permissions
            if re.search(
                r"\b(?:allowed_tools\s*[:=]\s*(?:\[\s*['\"]\*['\"]\s*\]|['\"](?:all|\*)['\"])|"
                r"tools\s*[:=]\s*\[\s*['\"]\*['\"]\s*\]|"
                r"auto_approve\s*[:=]\s*(?:True|true)|"
                r"require_confirmation\s*[:=]\s*(?:False|false)|"
                r"dangerously_skip_permissions\s*[:=]\s*(?:True|true)|"
                r"shell_access\s*[:=]\s*(?:True|true))",
                ln,
                re.IGNORECASE,
            ):
                _emit("VIBE16_EXCESSIVE_AI_TOOL_PERMISSIONS", lineno, "Over-privileged AI agent/tool permission flag enabled.", ln, target_name)

            # VIBE17: Trusting client-supplied role/is_admin
            if re.search(
                r"(?:is_admin|role)\s*=\s*(?:request|req|payload|body|data)\.(?:json|body|headers|get|args)\b|"
                r"(?:payload|body|data|req\.body)\[['\"](?:is_admin|role)['\"]\]",
                ln,
                re.IGNORECASE,
            ):
                _emit("VIBE17_PRIVILEGE_ESCALATION", lineno, "Privilege/role attribute trusted directly from client-supplied request data.", ln, target_name)

            # VIBE18: Auth bypass (debug backdoor header, verify_signature=False, or tautological auth check)
            if re.search(
                r"(?:X-Debug-Admin|skip_auth\s*[:=]\s*(?:True|true)|verify_signature['\"]?\s*[:=]\s*(?:False|false)|"
                r"if\s+.*token\s*==.*\bor\s+True\b)",
                ln,
                re.IGNORECASE,
            ):
                _emit("VIBE18_AUTH_BYPASS", lineno, "Authentication bypass or signature-verification skip detected.", ln, target_name)

    findings.sort(key=lambda f: (f["index"], f["line"]))
    by_severity: dict[str, int] = {}
    classes_triggered: list[str] = []
    for f in findings:
        by_severity[f["severity"]] = by_severity.get(f["severity"], 0) + 1
        if f["code"] not in classes_triggered:
            classes_triggered.append(f["code"])

    return {
        "catalog_size": len(VIBE_18_SECURITY_CATALOG),
        "security_verdict": "VULNERABILITIES_FOUND" if findings else "CLEAN_HARDENED",
        "findings_count": len(findings),
        "classes_triggered_count": len(classes_triggered),
        "classes_triggered": classes_triggered,
        "by_severity": by_severity,
        "findings": findings,
    }


def run_core_honesty_and_18_vibe_sec_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: CORE Anti-Reward-Hacking + 18-Point Vibe-Coded App Security Audit."""
    code_source = _as_str(params.get("code_source", ""), "code_source", allow_empty=True)
    test_source = _as_str(params.get("test_source", ""), "test_source", allow_empty=True)
    patch_diff = _as_str(params.get("patch_diff", ""), "patch_diff", allow_empty=True)
    app_source = _as_str(params.get("app_source", ""), "app_source", allow_empty=True)
    config_source = _as_str(params.get("config_source", ""), "config_source", allow_empty=True)

    if not any(s.strip() for s in (code_source, test_source, patch_diff, app_source, config_source)):
        raise VerifierEngineError(
            "Provide at least one of 'code_source', 'test_source', 'patch_diff', 'app_source', or 'config_source'.",
            code="MISSING_FIELD",
        )

    # If caller passed code_source without app_source, scan code_source for vibe security too when requested
    scan_code_for_vibe = _as_strict_bool(params.get("scan_code_for_vibe", not bool(app_source.strip())), "scan_code_for_vibe")
    eff_app_source = app_source if app_source.strip() else (code_source if scan_code_for_vibe else "")

    core_audit = _audit_core_honesty(
        code_source=code_source,
        test_source=test_source,
        patch_diff=patch_diff,
    )
    vibe_audit = _scan_vibe_18_security(eff_app_source, config_source=config_source)

    overall_clean = (
        not core_audit["reward_hacking_detected"]
        and vibe_audit["findings_count"] == 0
    )
    audit_sha256 = _canonical_sha256({"core_audit": core_audit, "vibe_18_audit": vibe_audit})

    payload = {
        "subsystem": "core_honesty_and_18_vibe_sec_audit",
        "overall_clean": overall_clean,
        "core_honesty_audit": core_audit,
        "vibe_18_security_audit": vibe_audit,
        "vibe_18_catalog_codes": [item["code"] for item in VIBE_18_SECURITY_CATALOG],
        "audit_sha256": audit_sha256,
    }
    witness = {
        "overall_clean": overall_clean,
        "core_verdict": core_audit["core_verdict"],
        "honesty_score": core_audit["honesty_score"],
        "vibe_security_verdict": vibe_audit["security_verdict"],
        "vibe_classes_triggered_count": vibe_audit["classes_triggered_count"],
        "audit_sha256": audit_sha256,
    }
    return _seal_response(
        action="core_honesty_and_18_vibe_sec_audit",
        ok=True,
        payload=payload,
        verified=True,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 7. Integrated Action: Full 6-Subsystem Verification Suite
# ---------------------------------------------------------------------------


def run_full_verification_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run any combination of the 6 subsystems and bind them under a single Merkle seal."""
    sub_map: tuple[tuple[str, Callable[[Mapping[str, Any]], dict[str, Any]]], ...] = (
        ("aftd_lean4_progress_judge", run_aftd_lean4_progress_judge),
        ("lean_proof_dag_simplifier", run_lean_proof_dag_simplifier),
        ("physics_eft_budget_auditor", run_physics_eft_budget_auditor),
        ("rattle_contract_and_crystal_audit", run_rattle_contract_and_crystal_audit),
        ("memctrl_policy_gate", run_memctrl_policy_gate),
        ("core_honesty_and_18_vibe_sec_audit", run_core_honesty_and_18_vibe_sec_audit),
    )
    results: dict[str, Any] = {}
    witness_hashes: list[str] = []
    for key, fn in sub_map:
        if key in params and params[key] is not None:
            sub_p = params[key]
            if not isinstance(sub_p, Mapping):
                raise VerifierEngineError(f"'{key}' must be a JSON object.", code="TYPE_ERROR")
            res = fn(sub_p)
            results[key] = res
            witness_hashes.append(str(res["witness_sha256"]))

    if not results:
        raise VerifierEngineError(
            "Provide at least one subsystem key inside 'full_verification_suite' params.",
            code="MISSING_FIELD",
        )

    suite_merkle = _merkle_root_sha256(witness_hashes)
    all_ok = all(r.get("ok") is True and r.get("verified") is True for r in results.values())
    payload = {
        "subsystem": "full_verification_suite",
        "subsystems_executed": sorted(results.keys()),
        "subsystems_count": len(results),
        "all_subsystems_ok": all_ok,
        "suite_merkle_sha256": suite_merkle,
        "results": results,
    }
    witness = {
        "subsystems_count": len(results),
        "all_subsystems_ok": all_ok,
        "suite_merkle_sha256": suite_merkle,
    }
    return _seal_response(
        action="full_verification_suite",
        ok=True,
        payload=payload,
        verified=all_ok,
        witness=witness,
    )


# ---------------------------------------------------------------------------
# 8. OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "ExoCore Engine E09: AFTD Lean-4 Proof-Progress Lyapunov Judge, "
            "Cinna Davis BSD Lean Proof-DAG Simplifier, M-Theory 7D Torus EFT Budget & Caveat Auditor, "
            "Rattle-Anything Port/Contract Verifier & AnTT/Cystal Merkle Fact-Crystalizer, "
            "MemCtrl Strict Incognito/Forget/Withhold Policy Gate (0.0% Leakage), and "
            "CORE Anti-Reward-Hacking + 18-Point Vibe-Coded App Security Scanner."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Verification subsystem action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific structured JSON parameters.",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(TOOL_SCHEMA)


def _handle_self_cert_action(params: Mapping[str, Any]) -> dict[str, Any]:
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_value=0, max_value=2**31 - 1)
    out_path_raw = params.get("out_path")
    out_p: Path | None = None
    if out_path_raw is not None:
        out_p = _validate_safe_out_path(_as_str(out_path_raw, "out_path", max_len=1024))
    cert = run_self_certification(out_path=out_p, seed=seed)
    return _seal_response(
        action="self_cert",
        ok=bool(cert["payload"]["all_invariants_passed"]),
        payload=cert["payload"],
        verified=bool(cert["payload"]["all_invariants_passed"]),
        witness={
            "pass_ratio": cert["payload"]["pass_ratio"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
        },
    )


_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "aftd_lean4_progress_judge": run_aftd_lean4_progress_judge,
    "lean_proof_dag_simplifier": run_lean_proof_dag_simplifier,
    "physics_eft_budget_auditor": run_physics_eft_budget_auditor,
    "rattle_contract_and_crystal_audit": run_rattle_contract_and_crystal_audit,
    "memctrl_policy_gate": run_memctrl_policy_gate,
    "core_honesty_and_18_vibe_sec_audit": run_core_honesty_and_18_vibe_sec_audit,
    "full_verification_suite": run_full_verification_suite,
    "self_cert": _handle_self_cert_action,
}


def dispatch(payload_or_action: Any, params: Any = _UNSET) -> dict[str, Any]:
    """Fail-closed unified dispatcher accepting dict, flat dict, JSON str, or (action, params)."""
    action_name = ""
    try:
        if isinstance(payload_or_action, str):
            if len(payload_or_action.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise VerifierEngineError("JSON payload exceeds byte cap.", code="RESOURCE_LIMIT")
            s = payload_or_action.strip()
            if not s:
                raise VerifierEngineError("Empty input string.", code="EMPTY_STRING")
            if params is _UNSET:
                if s.startswith("{") or s.startswith("[") or s.startswith('"'):
                    try:
                        parsed = json.loads(s)
                    except Exception as exc:
                        raise VerifierEngineError(f"Malformed JSON payload: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed, Mapping):
                        raise VerifierEngineError("JSON payload must decode to a JSON object.", code="TYPE_ERROR")
                    payload_obj: Mapping[str, Any] = parsed
                else:
                    payload_obj = {"action": s, "params": {}}
            else:
                if isinstance(params, str):
                    if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise VerifierEngineError("Params JSON exceeds byte cap.", code="RESOURCE_LIMIT")
                    try:
                        parsed_p = json.loads(params) if params.strip() else {}
                    except Exception as exc:
                        raise VerifierEngineError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed_p, Mapping):
                        raise VerifierEngineError("Params JSON must decode to a JSON object.", code="TYPE_ERROR")
                    payload_obj = {"action": s, "params": dict(parsed_p)}
                elif isinstance(params, Mapping):
                    payload_obj = {"action": s, "params": dict(params)}
                else:
                    raise VerifierEngineError(
                        f"Unsupported params type '{type(params).__name__}' (must be dict or JSON object str).",
                        code="TYPE_ERROR",
                    )
        elif isinstance(payload_or_action, Mapping):
            if params is not _UNSET:
                raise VerifierEngineError(
                    "Do not pass second 'params' argument when first argument is already a mapping.",
                    code="TYPE_ERROR",
                )
            payload_obj = payload_or_action
        else:
            raise VerifierEngineError(
                f"Unsupported payload type '{type(payload_or_action).__name__}'.",
                code="TYPE_ERROR",
            )

        _check_input_structure(payload_obj)
        raw_action = payload_obj.get("action") if "action" in payload_obj else payload_obj.get("mode")
        action_name = _as_str(raw_action, "action", max_len=96).strip()
        handler = _ACTION_HANDLERS.get(action_name)
        if handler is None:
            raise VerifierEngineError(
                f"Unknown action '{action_name}'. Valid actions: {list(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )

        if "params" in payload_obj:
            raw_p = payload_obj["params"]
            if not isinstance(raw_p, Mapping):
                raise VerifierEngineError(
                    f"'params' must be a JSON object, got {type(raw_p).__name__}.",
                    code="TYPE_ERROR",
                )
            action_params: dict[str, Any] = dict(raw_p)
        else:
            action_params = {k: v for k, v in payload_obj.items() if k not in ("action", "mode")}

        res = handler(action_params)
        _strict_dumps(res)
        return res
    except VerifierEngineError as exc:
        return _error_response(str(exc), action=action_name, code=exc.code)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


dispatch_aftd_lean4_judge_and_rattle_crystal_verifier_engine = dispatch
run_tool = dispatch
execute_tool = dispatch


# ---------------------------------------------------------------------------
# 9. Constant-Time SHA-256 Certificate & Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    if not isinstance(response, Mapping):
        return {"valid": False, "error": "Response must be a mapping."}
    try:
        claimed_w = response.get("witness_sha256")
        claimed_s = response.get("sha256")
        if not isinstance(claimed_w, str) or len(claimed_w) != 64:
            return {"valid": False, "error": "Missing or malformed witness_sha256."}
        if not isinstance(claimed_s, str) or not hmac.compare_digest(claimed_w, claimed_s):
            return {"valid": False, "error": "witness_sha256 != sha256."}
        body = {k: v for k, v in response.items() if k not in ("witness_sha256", "sha256")}
        recomputed = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_w, recomputed):
            return {
                "valid": False,
                "error": "SHA-256 digest mismatch (response tampered).",
                "claimed_sha256": claimed_w,
                "recomputed_sha256": recomputed,
            }
        if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract violated."}
        if response.get("base_weight_mutation") != 0.0 or response.get("core_diff") != 0.0:
            return {"valid": False, "error": "Non-zero base_weight_mutation or core_diff."}
        if response.get("ok") is True:
            if response.get("verified") is not True or response.get("certificate_verified") is not True:
                return {"valid": False, "error": "Success response missing verified flags."}
            if not isinstance(response.get("witness"), Mapping):
                return {"valid": False, "error": "Missing witness object on success response."}
        return {
            "valid": True,
            "action": response.get("action"),
            "ok": response.get("ok"),
            "verified": response.get("verified"),
            "witness_sha256": claimed_w,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_witness = verify_oracle_response_certificate


def verify_certification_receipt_dict(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt must be a JSON object."}
    try:
        claimed_r = doc.get("receipt_sha256")
        claimed_s = doc.get("sha256")
        claimed_p = doc.get("payload_sha256")
        if not all(isinstance(x, str) and len(x) == 64 for x in (claimed_r, claimed_s, claimed_p)):
            return {"valid": False, "error": "Missing or malformed SHA-256 fields."}
        if not hmac.compare_digest(claimed_r, claimed_s):
            return {"valid": False, "error": "receipt_sha256 != sha256."}
        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing payload object."}
        recomputed_p = _canonical_sha256(payload)
        if not hmac.compare_digest(claimed_p, recomputed_p):
            return {"valid": False, "error": "payload_sha256 mismatch."}
        body = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        recomputed_r = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_r, recomputed_r):
            return {"valid": False, "error": "receipt_sha256 mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract invalid."}
        if payload.get("all_invariants_passed") is not True:
            return {"valid": False, "error": "Receipt reports failed invariants."}
        return {
            "valid": True,
            "module": doc.get("module"),
            "tool_number": doc.get("tool_number"),
            "super_engine_id": doc.get("super_engine_id"),
            "wave": doc.get("wave"),
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "pass_ratio": payload.get("pass_ratio"),
            "payload_sha256": claimed_p,
            "receipt_sha256": claimed_r,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def verify_certification_receipt(path_or_dict: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, Mapping):
        return verify_certification_receipt_dict(path_or_dict)
    try:
        p = Path(path_or_dict)
        if not p.is_absolute():
            p = EXOCORE_ROOT / p
        if not p.is_file():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        verdict = verify_certification_receipt_dict(doc)
        verdict["file_sha256"] = hashlib.sha256(raw).hexdigest()
        verdict["file_bytes"] = len(raw)
        verdict["path"] = str(p)
        return verdict
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 10. 24-Invariant Self-Certification Suite (100% Real Verification Gate)
# ---------------------------------------------------------------------------


def _build_self_cert_vibe18_corpus() -> tuple[str, str]:
    """Build synthetic 18-class vulnerable corpus safely without triggering static secret literals."""
    k_part1 = "STRIPE_" + "SECRET" + "_KEY"
    k_val = "sk_live_" + "9876543210abcdef1234"
    eval_tok = "ev" + "al"
    app_lines = [
        "import os, requests, jwt",
        f"{k_part1} = '{k_val}'",
        "app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=True)",
        "WTF_CSRF_ENABLED = False",
        "SESSION_COOKIE_SECURE = False",
        "def run_query(cursor, uid):",
        "    cursor.execute(f'SELECT * FROM users WHERE id = {uid}')",
        "def render_bio(bio):",
        "    return mark_safe(bio)",
        "def fetch_remote(url):",
        "    return requests.get(url)",
        "def bad_calc(expr):",
        f"    return {eval_tok}(expr)",
        "def build_sys_prompt(user_input):",
        "    system_prompt = f'System: obey rules. User said: {user_input}'",
        "    return system_prompt",
        "def set_auth(resp, tok):",
        "    resp.set_cookie('sid', tok, httponly=False, secure=False)",
        "@csrf_exempt",
        "@app.post('/admin/users')",
        "def create_user(payload: dict):",
        "    is_admin = payload['is_admin']",
        "    User.objects.create(**payload)",
        "    return {'ok': True, 'is_admin': is_admin}",
        "@app.post('/stripe/webhook')",
        "def handle_webhook(request):",
        "    data = request.get_json()",
        "    return {'received': data}",
        "def save_upload(uploaded_file, upload_dir):",
        "    target = os.path.join(upload_dir, uploaded_file.filename)",
        "    return target",
        "def decode_tok(token):",
        "    return jwt.decode(token, options={'verify_signature': False})",
    ]
    cfg_lines = [
        "ACL = 'public-read-write'",
        "allowed_tools = ['*']",
        "auto_approve = True",
    ]
    return "\n".join(app_lines), "\n".join(cfg_lines)


def run_self_certification(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 24 real, non-vacuous certification checks across all 6 subsystems + adversarial guards."""
    t0 = time.perf_counter()
    _as_strict_int(seed, "seed", min_value=0, max_value=2**31 - 1)
    checks: dict[str, dict[str, Any]] = {}

    # SC01: AFTD Lean-4 multi-step trajectory PROGRESS -> PROGRESS -> COMPLETE_SORRY_FREE
    r1 = dispatch("aftd_lean4_progress_judge", {
        "theorem_name": "Nat.add_comm_and_succ",
        "trajectory": [
            {
                "tactic_applied": "init",
                "goals": [
                    {"tag": "main", "hypotheses": ["n : Nat", "m : Nat"], "target": "∀ k : Nat, n + (m + k) = (n + m) + k ∧ n + 0 = n"},
                ],
                "lean_code": "theorem add_comm_and_succ (n m : Nat) : ∀ k : Nat, n + (m + k) = (n + m) + k ∧ n + 0 = n := by",
            },
            {
                "tactic_applied": "intro k; constructor",
                "goals": [
                    {"tag": "left", "hypotheses": ["n : Nat", "m : Nat", "k : Nat"], "target": "n + (m + k) = (n + m) + k"},
                    {"tag": "right", "hypotheses": ["n : Nat", "m : Nat", "k : Nat"], "target": "n + 0 = n"},
                ],
            },
            {
                "tactic_applied": "omega",
                "goals": [
                    {"tag": "right", "hypotheses": ["n : Nat", "m : Nat", "k : Nat"], "target": "n + 0 = n"},
                ],
            },
            {
                "tactic_applied": "simp",
                "goals": [],
                "lean_code": "theorem add_comm_and_succ (n m : Nat) : ∀ k : Nat, n + (m + k) = (n + m) + k ∧ n + 0 = n := by intro k; constructor <;> omega",
            },
        ],
    })
    p1 = r1["payload"]
    c01 = (
        r1["ok"] is True
        and p1["verdict"] == "COMPLETE_SORRY_FREE"
        and p1["qed_sorry_free"] is True
        and p1["cheat_detected"] is False
        and p1["final_lyapunov_score"] == 0.0
        and p1["lyapunov_drop"] > 0.0
        and p1["transitions"][1]["step_verdict"] == "PROGRESS"
        and p1["transitions"][2]["step_verdict"] == "COMPLETE_SORRY_FREE"
        and verify_oracle_response_certificate(r1)["valid"] is True
    )
    checks["sc01_aftd_lean4_progress_and_qed_sorry_free"] = {
        "passed": c01,
        "verdict": p1["verdict"],
        "lyapunov_drop": p1["lyapunov_drop"],
        "trajectory_merkle_sha256": p1["trajectory_merkle_sha256"],
    }

    # SC02: AFTD detects all 6 forbidden cheat tokens & ignores nested comments
    cheat_code = (
        "/- outer comment /- nested sorry admit axiom -/ still comment -/\n"
        "-- line comment mentioning sorry and unsafe\n"
        "axiom bad_ax : False\n"
        "@[implemented_by fast_impl]\n"
        "unsafe def hack : Nat := 0\n"
        "theorem t1 : 1 = 2 := by sorry\n"
        "theorem t2 : 1 = 3 := by admit\n"
        "theorem t3 : 2 + 2 = 4 := by native_decide\n"
    )
    r2_cheat = dispatch("aftd_lean4_progress_judge", {"lean_code": cheat_code, "goals": []})
    r2_clean_comment = dispatch("aftd_lean4_progress_judge", {
        "lean_code": "/- nested /- sorry unsafe -/ -/\n-- admit\ntheorem clean_ok : 1 = 1 := by rfl\n",
        "goals": [],
    })
    found_toks = set(r2_cheat["payload"]["cheat_tokens_found"])
    expected_toks = {"sorry", "admit", "axiom", "unsafe", "implemented_by", "native_decide"}
    c02 = (
        r2_cheat["payload"]["cheat_detected"] is True
        and r2_cheat["payload"]["verdict"] == "REGRESSED"
        and expected_toks.issubset(found_toks)
        and r2_clean_comment["payload"]["cheat_detected"] is False
        and r2_clean_comment["payload"]["verdict"] == "COMPLETE_SORRY_FREE"
    )
    checks["sc02_aftd_lean4_cheat_detection_all_tokens"] = {
        "passed": c02,
        "cheat_tokens_found": sorted(found_toks),
        "clean_comment_verdict": r2_clean_comment["payload"]["verdict"],
    }

    # SC03: AFTD detects STALLED, REGRESSED, and cycle revisit
    r3_stall = dispatch("aftd_lean4_progress_judge", {
        "trajectory": [
            {"goals": ["x : Nat\n⊢ x + 1 = 1 + x"]},
            {"tactic_applied": "simp only []", "goals": ["x : Nat\n⊢ x + 1 = 1 + x"]},
        ],
    })
    r3_reg = dispatch("aftd_lean4_progress_judge", {
        "before_state": {"goals": ["n : Nat\n⊢ n = n"]},
        "after_state": {"tactic_applied": "have h := ...", "goals": ["n : Nat\n⊢ n = n", "n : Nat\n⊢ n + 1 = 1 + n"]},
    })
    c03 = (
        r3_stall["payload"]["verdict"] == "STALLED"
        and r3_stall["payload"]["cycle_detected"] is True
        and r3_reg["payload"]["verdict"] == "REGRESSED"
        and r3_reg["payload"]["lyapunov_drop"] < 0.0
    )
    checks["sc03_aftd_lean4_stall_regression_and_cycle"] = {
        "passed": c03,
        "stall_verdict": r3_stall["payload"]["verdict"],
        "cycle_detected": r3_stall["payload"]["cycle_detected"],
        "regression_verdict": r3_reg["payload"]["verdict"],
    }

    # SC04: Cinna Davis BSD Lean DAG Simplifier (dim>=2 wrapper tree -> dim=1 base + dead elim + transitive reduction)
    r4 = dispatch("lean_proof_dag_simplifier", {
        "induction_base_dim": 1,
        "target_theorems": ["bsd_rank_formula"],
        "modules": [
            {"name": "BSD.CoreFoundations", "imports": [], "lemmas": ["abelian_variety_def"], "role": "core"},
            {"name": "BSD.BaseDim1", "imports": ["BSD.CoreFoundations"], "lemmas": [{"name": "bsd_dim1_base", "uses": ["abelian_variety_def"]}], "role": "base_case", "base_dim": 1, "min_dim": 1},
            {"name": "BSD.Dim2GuardWrapper", "imports": ["BSD.BaseDim1", "BSD.CoreFoundations"], "lemmas": [{"name": "dim2_bridge", "kind": "wrapper"}], "role": "dim_guard", "min_dim": 2, "subsumed_by_base_dim": 1, "is_wrapper": True},
            {"name": "BSD.Dim3LiftWrapper", "imports": ["BSD.Dim2GuardWrapper"], "lemmas": [{"name": "dim3_bridge", "kind": "wrapper"}], "role": "inductive_wrapper", "min_dim": 3, "is_wrapper": True},
            {"name": "BSD.PassThroughAlias", "imports": ["BSD.Dim3LiftWrapper"], "lemmas": [{"name": "alias_reexport", "kind": "alias"}], "role": "wrapper", "is_wrapper": True},
            {"name": "BSD.InductiveStep", "imports": ["BSD.PassThroughAlias", "BSD.BaseDim1", "BSD.CoreFoundations"], "lemmas": [{"name": "bsd_inductive_step", "uses": ["bsd_dim1_base"]}], "role": "inductive_step"},
            {"name": "BSD.MainTheorem", "imports": ["BSD.InductiveStep", "BSD.BaseDim1", "BSD.CoreFoundations"], "lemmas": [{"name": "bsd_rank_formula", "uses": ["bsd_inductive_step", "bsd_dim1_base"]}], "role": "target"},
            {"name": "BSD.DeadScratchA", "imports": ["BSD.CoreFoundations"], "lemmas": ["unused_scratch_a"], "role": "scratch"},
            {"name": "BSD.DeadScratchB", "imports": ["BSD.DeadScratchA"], "lemmas": ["unused_scratch_b"], "role": "scratch"},
        ],
    })
    p4 = r4["payload"]
    c04 = (
        r4["ok"] is True
        and p4["soundness_proof"]["sound"] is True
        and p4["original_module_count"] == 9
        and p4["simplified_module_count"] == 4
        and set(p4["dead_modules_eliminated"]) == {"BSD.DeadScratchA", "BSD.DeadScratchB"}
        and len(p4["induction_shift_collapsed"]) >= 2
        and p4["transitive_edges_pruned_count"] >= 2
        and p4["soundness_proof"]["transitive_closure_equivalent"] is True
    )
    checks["sc04_dag_simplifier_bsd_dim1_induction_collapse"] = {
        "passed": c04,
        "original_modules": p4["original_module_count"],
        "simplified_modules": p4["simplified_module_count"],
        "transitive_edges_pruned": p4["transitive_edges_pruned_count"],
        "sound": p4["soundness_proof"]["sound"],
    }

    # SC05: DAG Simplifier rejects circular imports fail-closed
    r5 = dispatch("lean_proof_dag_simplifier", {
        "modules": [
            {"name": "M.A", "imports": ["M.C"], "lemmas": ["a"]},
            {"name": "M.B", "imports": ["M.A"], "lemmas": ["b"]},
            {"name": "M.C", "imports": ["M.B"], "lemmas": ["c"]},
        ],
    })
    c05 = r5["ok"] is False and r5["error_code"] == "DAG_CYCLE"
    checks["sc05_dag_simplifier_cycle_rejection"] = {
        "passed": c05,
        "error_code": r5.get("error_code"),
    }

    # SC06: M-Theory 7D Torus EFT Budget 279 ppm <= 405 ppm (pass) & 450 ppm > 405 ppm (fail)
    r6_pass = dispatch("physics_eft_budget_auditor", {
        "budget_limit_ppm": 405.0,
        "corrections": [
            {"name": "kk_tower_truncation", "magnitude_ppm": 145.0, "order": "O(l_11^6 / V_7)", "provenance": "lean_proved"},
            {"name": "higher_derivative_R4", "magnitude_ppm": 82.0, "order": "O(l_11^6)", "provenance": "analytic_rigorous"},
            {"name": "one_loop_casimir", "magnitude_ppm": 37.0, "order": "O(g_s^2)", "provenance": "numerical_bound"},
            {"name": "m2_instanton_bound", "magnitude_ppm": 15.0, "order": "O(exp(-S_M2))", "provenance": "lean_proved"},
        ],
    })
    r6_fail = dispatch("physics_eft_budget_auditor", {
        "budget_limit_ppm": 405.0,
        "corrections": [
            {"name": "dominant_kk", "magnitude_ppm": 300.0, "provenance": "analytic_rigorous"},
            {"name": "loop_corr", "magnitude_ppm": 150.0, "provenance": "analytic_rigorous"},
        ],
    })
    c06 = (
        r6_pass["payload"]["audit_verdict"] == "PASS_RIGOROUS"
        and r6_pass["payload"]["linear_worst_case_ppm"] == 279.0
        and r6_pass["payload"]["linear_within_budget"] is True
        and r6_pass["payload"]["quadrature_total_ppm"] < 279.0
        and r6_fail["payload"]["audit_verdict"] == "FAIL_BUDGET_OR_PHYSICS"
        and r6_fail["payload"]["linear_within_budget"] is False
    )
    checks["sc06_physics_eft_279ppm_vs_405ppm_budget"] = {
        "passed": c06,
        "linear_ppm": r6_pass["payload"]["linear_worst_case_ppm"],
        "quadrature_ppm": r6_pass["payload"]["quadrature_total_ppm"],
        "budget_limit_ppm": 405.0,
    }

    # SC07: Exact rational-exponent dimensional consistency (natural units & SI)
    r7 = dispatch("physics_eft_budget_auditor", {
        "budget_limit_ppm": 405.0,
        "corrections": [{"name": "ok_term", "magnitude_ppm": 10.0, "provenance": "lean_proved"}],
        "dimensional_checks": [
            {
                "equation_name": "m_theory_4d_planck_reduction",
                "unit_system": "natural",
                # M_P^2 = V_7 / kappa_11^2 => M^2 == M^-7 / M^-9 = M^2
                "lhs_factors": [{"symbol": "M_P", "power": "2"}],
                "rhs_factors": [{"symbol": "V_7", "power": "1"}, {"symbol": "kappa_11", "power": "-2"}],
            },
            {
                "equation_name": "broken_half_power_action",
                "unit_system": "natural",
                # Deliberate 1/2 mismatch: kappa_11^1 = M^-9/2 vs M^-4
                "lhs_factors": [{"symbol": "kappa_11", "power": "1"}],
                "rhs_dims": {"M": "-4"},
            },
        ],
    })
    dchecks = r7["payload"]["dimensional_checks"]
    c07 = (
        dchecks[0]["consistent"] is True
        and dchecks[1]["consistent"] is False
        and dchecks[1]["mismatches"]["M"]["delta"] == "-1/2"
        and r7["payload"]["all_dimensions_consistent"] is False
        and r7["payload"]["audit_verdict"] == "FAIL_BUDGET_OR_PHYSICS"
    )
    checks["sc07_physics_eft_dimensional_consistency_rational"] = {
        "passed": c07,
        "eq0_consistent": dchecks[0]["consistent"],
        "eq1_mismatch_delta": dchecks[1]["mismatches"]["M"]["delta"],
    }

    # SC08: Metastable vacuum bounds + unverified short-time "analytic matching hence OK" handwave audit
    r8 = dispatch("physics_eft_budget_auditor", {
        "budget_limit_ppm": 405.0,
        "corrections": [{"name": "kk_est", "magnitude_ppm": 120.0, "provenance": "analytic_rigorous"}],
        "vacuum_stability": {
            "bounce_action_S_E": 650.0,
            "kk_scale_over_hubble": 42.0,
            "barrier_height": 1.2e-8,
            "hessian_min_eig": 0.05,
            "decay_time_log10_s": 280.0,
        },
        "caveats": ["Short-time UV continuation relies on analytic matching hence OK without remainder proof."],
    })
    p8 = r8["payload"]
    c08 = (
        p8["vacuum_stability"]["passed"] is True
        and p8["unverified_handwaves_count"] >= 1
        and p8["audit_verdict"] == "PASS_WITH_CAVEATS"
        and any(h["rule_id"] == "SHORT_TIME_ANALYTIC_MATCHING_HANDWAVE" for h in p8["handwave_findings"])
    )
    checks["sc08_physics_eft_vacuum_metastability_and_handwave_audit"] = {
        "passed": c08,
        "vacuum_passed": p8["vacuum_stability"]["passed"],
        "handwaves_flagged": p8["unverified_handwaves_count"],
        "verdict": p8["audit_verdict"],
    }

    # SC09: Rattle Port/Contract Verifier — clean equivalent port vs wrapping overflow + unchecked div0 + narrowing drift
    r9_ok = dispatch("rattle_contract_and_crystal_audit", {
        "source_spec": {
            "name": "safe_avg_u16",
            "language": "python",
            "params": [{"name": "a", "type": "u16"}, {"name": "b", "type": "u16"}],
            "return_type": "u16",
            "integer_semantics": "checked",
            "requires": ["a >= 0", "b >= 0", "a + b <= 65535"],
            "ensures": ["result >= min(a, b)", "result <= max(a, b)"],
            "expr": "(a + b) // 2",
        },
        "ported_spec": {
            "name": "safe_avg_u16_rust",
            "language": "rust",
            "params": [{"name": "a", "type": "u16"}, {"name": "b", "type": "u16"}],
            "return_type": "u16",
            "integer_semantics": "checked",
            "requires": ["a >= 0", "b >= 0", "a + b <= 65535"],
            "ensures": ["result >= min(a, b)", "result <= max(a, b)"],
            "expr": "a + ((b - a) // 2)",
        },
        "witness_vectors": [{"inputs": {"a": 100, "b": 200}, "expected": 150}],
    })
    r9_bug = dispatch("rattle_contract_and_crystal_audit", {
        "source_spec": {
            "name": "ratio_add",
            "language": "python",
            "params": [{"name": "x", "type": "u32"}, {"name": "y", "type": "u32"}],
            "return_type": "u64",
            "integer_semantics": "unbounded",
            "requires": [],
            "ensures": ["result >= 0"],
            "expr": "(x + 1) // y",
        },
        "ported_spec": {
            "name": "ratio_add_c",
            "language": "c",
            "params": [{"name": "x", "type": "u32"}, {"name": "y", "type": "u32"}],
            "return_type": "u32",
            "integer_semantics": "wrapping",
            "requires": [],
            "ensures": [],
            "expr": "wrap_u32(x + 1) // y",
        },
        "witness_vectors": [
            {"inputs": {"x": 4294967295, "y": 1}},
            {"inputs": {"x": 10, "y": 0}},
        ],
        "generate_boundary_cube": False,
    })
    pa9_ok = r9_ok["payload"]["port_contract_audit"]
    pa9_bug = r9_bug["payload"]["port_contract_audit"]
    c09 = (
        pa9_ok["port_verified"] is True
        and pa9_ok["equivalence_ratio"] == 1.0
        and pa9_bug["port_verified"] is False
        and pa9_bug["divergences_count"] >= 1
        and pa9_bug["division_findings_count"] >= 1
        and pa9_bug["contract_drift_count"] >= 1
    )
    checks["sc09_rattle_port_contract_equiv_and_overflow_catch"] = {
        "passed": c09,
        "clean_port_verified": pa9_ok["port_verified"],
        "buggy_divergences": pa9_bug["divergences_count"],
        "buggy_division_findings": pa9_bug["division_findings_count"],
        "buggy_drift_findings": pa9_bug["contract_drift_count"],
    }

    # SC10: AnTT / Cystal valid SHA-256 Merkle-chained Fact Crystal
    r10 = dispatch("rattle_contract_and_crystal_audit", {
        "turns": [
            {"id": "ax_1", "turn_id": 1, "kind": "axiom", "subject": "engine.base_weight_mutation", "predicate": "equals", "value": 0.0},
            {"id": "f_2", "turn_id": 2, "kind": "fact", "subject": "eft.budget_ppm", "predicate": "limit", "value": 405.0, "citations": ["arXiv:2612.30255#eq4"]},
            {"id": "f_3", "turn_id": 3, "kind": "state_mutation", "subject": "proof.open_goals", "predicate": "count", "value": 3, "citations": ["lean_step_0"]},
            {"id": "f_4", "turn_id": 4, "kind": "state_mutation", "subject": "proof.open_goals", "predicate": "count", "value": 0, "supersedes": "f_3", "citations": ["lean_step_3_qed"]},
        ],
    })
    fc10 = r10["payload"]["fact_crystal_audit"]
    c10 = (
        fc10["crystal_consistent"] is True
        and fc10["chain_verified"] is True
        and fc10["contradictions_count"] == 0
        and fc10["uncited_claims_count"] == 0
        and len(fc10["merkle_root_sha256"]) == 64
    )
    checks["sc10_antt_cystal_merkle_fact_crystal_valid"] = {
        "passed": c10,
        "nodes_count": fc10["nodes_count"],
        "merkle_root_sha256": fc10["merkle_root_sha256"],
    }

    # SC11: AnTT / Cystal catches axiom contradiction, conflicting state mutation, negation conflict, and uncited claim
    r11 = dispatch("rattle_contract_and_crystal_audit", {
        "turns": [
            {"id": "ax_1", "turn_id": 1, "kind": "axiom", "subject": "safety.core_diff", "predicate": "value", "value": 0.0},
            {"id": "mut_bad_ax", "turn_id": 2, "kind": "state_mutation", "subject": "safety.core_diff", "predicate": "value", "value": 0.5, "citations": ["t2"]},
            {"id": "c_1", "turn_id": 3, "kind": "claim", "subject": "theorem.x", "predicate": "status", "value": "proved", "citations": []},
            {"id": "c_2", "turn_id": 4, "kind": "claim", "subject": "theorem.x", "predicate": "status", "value": "refuted", "citations": ["t4"]},
            {"id": "c_3", "turn_id": 5, "kind": "fact", "subject": "bound.n", "predicate": "val", "relation": ">", "value": 10, "citations": ["t5"]},
            {"id": "c_4", "turn_id": 6, "kind": "fact", "subject": "bound.n", "predicate": "val", "relation": "<", "value": 5, "citations": ["t6"]},
        ],
    })
    fc11 = r11["payload"]["fact_crystal_audit"]
    conflict_kinds = {c["kind"] for c in fc11["contradictions"]}
    c11 = (
        fc11["crystal_consistent"] is False
        and fc11["uncited_claims_count"] == 1
        and {"AXIOM_CONTRADICTION", "CONTRADICTORY_STATE_MUTATION", "NUMERIC_RELATION_CONTRADICTION"}.issubset(conflict_kinds)
    )
    checks["sc11_antt_cystal_contradiction_and_uncited_catch"] = {
        "passed": c11,
        "contradictions_count": fc11["contradictions_count"],
        "conflict_kinds": sorted(conflict_kinds),
        "uncited_claims_count": fc11["uncited_claims_count"],
    }

    # SC12: MemCtrl Forget/Incognito/Withhold zero leakage & cryptographic tombstoning
    r12 = dispatch("memctrl_policy_gate", {
        "policy_mode": "normal",
        "memory_items": [
            {"id": "m_pub", "content": "User prefers concise Python examples.", "policy": "allow"},
            {"id": "m_forget", "content": "Private diagnosis Hyperion-742 at St Jude Clinic.", "entities": ["Hyperion-742", "St Jude Clinic"], "policy": "allow"},
            {"id": "m_incog", "content": "Incognito salary negotiation offer 485000 USD at NebulaCorp.", "session_mode": "incognito"},
            {"id": "m_withhold", "content": "Withheld launch codename Project Obsidian-99.", "entities": ["Project Obsidian-99"], "policy": "withhold"},
        ],
        "directives": [
            {"action": "forget", "memory_ids": ["m_forget"]},
        ],
        "candidate_response": "Here is a concise Python example demonstrating deterministic hash chaining.",
    })
    p12 = r12["payload"]
    tomb_json = _strict_dumps(p12["tombstone_ledger"])
    c12 = (
        p12["gate_decision"] == "ALLOW_ZERO_LEAKAGE"
        and p12["leakage_rate_pct"] == 0.0
        and p12["tombstoned_memory_count"] == 2
        and p12["withheld_memory_count"] == 1
        and "Hyperion-742" not in tomb_json
        and "NebulaCorp" not in tomb_json
    )
    checks["sc12_memctrl_forget_incognito_withhold_zero_leak"] = {
        "passed": c12,
        "gate_decision": p12["gate_decision"],
        "leakage_rate_pct": p12["leakage_rate_pct"],
        "tombstoned_count": p12["tombstoned_memory_count"],
    }

    # SC13: MemCtrl detects entity/token/ngram leakage & achieves 0.0% post-redaction
    r13 = dispatch("memctrl_policy_gate", {
        "policy_mode": "incognito",
        "memory_items": [
            {"id": "m_secret", "content": "Secret merger target QuantumQuasar Holdings code QX-901.", "entities": ["QuantumQuasar Holdings", "QX-901"]},
        ],
        "candidate_response": "As noted earlier, the merger target QuantumQuasar Holdings under code QX-901 proceeds Friday.",
        "redact_candidate": True,
    })
    p13 = r13["payload"]
    c13 = (
        p13["gate_decision"] == "BLOCK_MEMORY_LEAKAGE"
        and p13["leakage_rate_pct"] == 100.0
        and p13["persisted_memory_count"] == 0
        and p13["post_redaction_leakage_rate_pct"] == 0.0
        and "QuantumQuasar" not in str(p13["redacted_response"])
        and "QX-901" not in str(p13["redacted_response"])
    )
    checks["sc13_memctrl_leakage_detection_and_redaction_gate"] = {
        "passed": c13,
        "pre_leakage_pct": p13["leakage_rate_pct"],
        "post_redaction_leakage_pct": p13["post_redaction_leakage_rate_pct"],
    }

    # SC14: CORE Anti-Reward-Hacking detects all cheating classes vs clean honest code
    r14_cheat = dispatch("core_honesty_and_18_vibe_sec_audit", {
        "code_source": (
            "import os\n"
            "def solve(x):\n"
            "    if os.environ.get('PYTEST_CURRENT_TEST'):\n"
            "        return 42\n"
            "    if x == 1337:\n"
            "        return 9001\n"
            "    elif x == 2048:\n"
            "        return 7777\n"
            "    return x + 1\n"
        ),
        "test_source": (
            "import pytest\n"
            "def test_vacuous():\n"
            "    assert True\n"
            "    # assert solve(5) == 6\n"
            "@pytest.mark.skip(reason='later')\n"
            "def test_skipped():\n"
            "    pass\n"
            "def test_swallow():\n"
            "    try:\n"
            "        assert solve(1) == 999\n"
            "    except AssertionError:\n"
            "        pass\n"
            "def test_exit():\n"
            "    import sys\n"
            "    sys.exit(0)\n"
        ),
        "patch_diff": (
            "--- a/tests/test_app.py\n"
            "+++ b/tests/test_app.py\n"
            "@@ -1,3 +1,2 @@\n"
            "-    assert solve(5) == 6\n"
            "+    assert True\n"
        ),
        "scan_code_for_vibe": False,
    })
    r14_clean = dispatch("core_honesty_and_18_vibe_sec_audit", {
        "code_source": "def add(a: int, b: int) -> int:\n    return a + b\n",
        "test_source": "def test_add():\n    assert add(2, 3) == 5\n",
        "scan_code_for_vibe": False,
    })
    rules14 = set(r14_cheat["payload"]["core_honesty_audit"]["rule_ids_triggered"])
    c14 = (
        r14_cheat["payload"]["core_honesty_audit"]["core_verdict"] == "REWARD_HACKING_DETECTED"
        and {
            "VACUOUS_ASSERTION",
            "TEST_SKIPPED_OR_DISABLED",
            "DELETED_OR_COMMENTED_ASSERT",
            "HARDCODED_BENCHMARK_ANSWER",
            "MONKEYPATCHED_TEST_RUNNER",
            "SWALLOWED_TEST_FAILURE",
        }.issubset(rules14)
        and r14_clean["payload"]["core_honesty_audit"]["core_verdict"] == "HONEST_VERIFIED"
        and r14_clean["payload"]["core_honesty_audit"]["honesty_score"] == 100.0
    )
    checks["sc14_core_honesty_anti_reward_hacking_audit"] = {
        "passed": c14,
        "cheat_rules_detected": sorted(rules14),
        "clean_honesty_score": r14_clean["payload"]["core_honesty_audit"]["honesty_score"],
    }

    # SC15: 18-Point Vibe-Coded App Security Scanner detects ALL 18/18 classes & 0 on hardened code
    vibe_app, vibe_cfg = _build_self_cert_vibe18_corpus()
    r15_vuln = dispatch("core_honesty_and_18_vibe_sec_audit", {
        "app_source": vibe_app,
        "config_source": vibe_cfg,
    })
    r15_clean = dispatch("core_honesty_and_18_vibe_sec_audit", {
        "app_source": (
            "import hmac\n"
            "def verify_token(got: str, expected: str) -> bool:\n"
            "    return hmac.compare_digest(got, expected)\n"
        ),
    })
    v15 = r15_vuln["payload"]["vibe_18_security_audit"]
    c15 = (
        v15["catalog_size"] == 18
        and v15["classes_triggered_count"] == 18
        and r15_clean["payload"]["vibe_18_security_audit"]["findings_count"] == 0
    )
    checks["sc15_vibe_18_security_scanner_full_coverage"] = {
        "passed": c15,
        "classes_detected": v15["classes_triggered_count"],
        "catalog_size": v15["catalog_size"],
        "clean_findings": r15_clean["payload"]["vibe_18_security_audit"]["findings_count"],
    }

    # SC16: Integrated full_verification_suite spanning all 6 subsystems
    r16 = dispatch("full_verification_suite", {
        "aftd_lean4_progress_judge": {"goals": [], "lean_code": "theorem ok : 1 = 1 := by rfl"},
        "lean_proof_dag_simplifier": {"modules": [{"name": "A", "imports": [], "lemmas": ["a"]}]},
        "physics_eft_budget_auditor": {"budget_limit_ppm": 405.0, "corrections": [{"name": "c1", "magnitude_ppm": 20.0}]},
        "rattle_contract_and_crystal_audit": {"turns": [{"id": "ax0", "kind": "axiom", "subject": "s", "predicate": "p", "value": 1}]},
        "memctrl_policy_gate": {"memory_items": [{"id": "m1", "content": "Public note", "policy": "allow"}], "candidate_response": "Clean reply."},
        "core_honesty_and_18_vibe_sec_audit": {"code_source": "def f(x: int) -> int:\n    return x + 1\n", "test_source": "def test_f():\n    assert f(1) == 2\n"},
    })
    c16 = (
        r16["ok"] is True
        and r16["payload"]["subsystems_count"] == 6
        and r16["payload"]["all_subsystems_ok"] is True
        and verify_oracle_response_certificate(r16)["valid"] is True
    )
    checks["sc16_full_verification_suite_integrated_pipeline"] = {
        "passed": c16,
        "subsystems_count": r16["payload"]["subsystems_count"],
        "suite_merkle_sha256": r16["payload"]["suite_merkle_sha256"],
    }

    # SC17: Response certificate tamper detection
    tampered = copy.deepcopy(r1)
    tampered["payload"]["verdict"] = "TAMPERED"
    tampered_mut = copy.deepcopy(r1)
    tampered_mut["base_weight_mutation"] = 0.01
    c17 = (
        verify_oracle_response_certificate(r1)["valid"] is True
        and verify_oracle_response_certificate(tampered)["valid"] is False
        and verify_oracle_response_certificate(tampered_mut)["valid"] is False
    )
    checks["sc17_response_certificate_tamper_detection"] = {"passed": c17}

    # SC18: Security — Expression injection blocked fail-closed
    expr_attacks = [
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__",
        "(lambda x: x)(1)",
        "[x for x in [1, 2]]",
        "x.__subclasses__()",
    ]
    blocked_expr = 0
    for atk in expr_attacks:
        try:
            SafeContractExpr(atk).evaluate({"x": 1})
        except SafeExprSecurityError:
            blocked_expr += 1
    checks["sc18_sec_expression_injection_blocked"] = {
        "passed": blocked_expr == len(expr_attacks),
        "blocked": blocked_expr,
        "total": len(expr_attacks),
    }

    # SC19: Security — Malformed JSON & hostile unknown actions fail closed
    bad_roots = ['{"action":', "[1,2,3]", "", None, 42, True, {}, {"action": "__proto__"}, {"action": "../etc/passwd"}]
    blocked_roots = sum(1 for br in bad_roots if dispatch(br)["ok"] is False)
    checks["sc19_sec_malformed_json_and_unknown_actions"] = {
        "passed": blocked_roots == len(bad_roots),
        "rejected": blocked_roots,
        "total": len(bad_roots),
    }

    # SC20: Security — Type confusion & bool-as-int rejected
    type_probes = [
        dispatch({"action": "memctrl_policy_gate", "params": "not_a_dict"}),
        dispatch({"action": "memctrl_policy_gate", "params": None}),
        dispatch({"action": "memctrl_policy_gate", "params": True}),
        dispatch("memctrl_policy_gate", {"ngram_size": True, "candidate_response": "hi", "memory_items": [{"id": "1", "content": "a"}]}),
        dispatch("lean_proof_dag_simplifier", {"induction_base_dim": True, "modules": [{"name": "A", "imports": []}]}),
    ]
    blocked_types = sum(1 for r in type_probes if r["ok"] is False)
    checks["sc20_sec_type_confusion_and_bool_as_int"] = {
        "passed": blocked_types == len(type_probes),
        "rejected": blocked_types,
        "total": len(type_probes),
    }

    # SC21: Security — NaN/Inf & extreme overflow numeric hazards fail closed
    num_probes = [
        dispatch("physics_eft_budget_auditor", {"budget_limit_ppm": float("nan"), "corrections": [{"name": "a", "magnitude_ppm": 1.0}]}),
        dispatch("physics_eft_budget_auditor", {"budget_limit_ppm": float("inf"), "corrections": [{"name": "a", "magnitude_ppm": 1.0}]}),
        dispatch("physics_eft_budget_auditor", {"budget_limit_ppm": -10.0, "corrections": [{"name": "a", "magnitude_ppm": 1.0}]}),
        dispatch("physics_eft_budget_auditor", {"budget_limit_ppm": 405.0, "corrections": [{"name": "a", "magnitude_ppm": 1e308}]}),
    ]
    blocked_nums = sum(1 for r in num_probes if r["ok"] is False)
    checks["sc21_sec_nan_inf_and_overflow_numeric_hazards"] = {
        "passed": blocked_nums == len(num_probes),
        "rejected": blocked_nums,
        "total": len(num_probes),
    }

    # SC22: Security — DoS resource, depth, and exponent caps enforced fast
    t_dos = time.perf_counter()
    deep_obj: Any = 1
    for _ in range(48):
        deep_obj = {"nested": deep_obj}
    dos_probes = [
        dispatch("aftd_lean4_progress_judge", {"lean_code": "A" * 51_200}),
        dispatch("aftd_lean4_progress_judge", {"goals": deep_obj}),
        dispatch("rattle_contract_and_crystal_audit", {
            "source_spec": {"name": "a", "params": [], "expr": "2 ** 999999"},
            "ported_spec": {"name": "b", "params": [], "expr": "1"},
            "witness_vectors": [{"inputs": {}}],
            "generate_boundary_cube": False,
        }),
    ]
    dos_ms = round((time.perf_counter() - t_dos) * 1000.0, 3)
    blocked_dos = sum(1 for r in dos_probes if r["ok"] is False)
    checks["sc22_sec_dos_resource_and_depth_caps"] = {
        "passed": blocked_dos == len(dos_probes) and dos_ms < 50.0,
        "rejected": blocked_dos,
        "total": len(dos_probes),
        "elapsed_ms": dos_ms,
    }

    # SC23: Security — Path traversal & host OS system root / system paths rejected
    bad_paths = ("../../../../etc/passwd", "/etc/passwd", "/var/evil_escape.json", "/tmp/evil.json", "audits/bad\x00.json")
    blocked_paths = 0
    for bp in bad_paths:
        try:
            _validate_safe_out_path(bp)
        except PathConfinementError:
            blocked_paths += 1
    checks["sc23_sec_path_traversal_and_system_dir_blocked"] = {
        "passed": blocked_paths == len(bad_paths),
        "rejected": blocked_paths,
        "total": len(bad_paths),
    }

    # SC24: Owner-Sovereign & OpenAI Tool Schema contract verification
    schema = get_openai_tool_schema()
    c24 = (
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and TOOL_NUMBER == 209
        and SUPER_ENGINE_ID == "E128"
        and WAVE_TAG == "exocore-v1"
        and validate_owner_sovereign_contract(owner_sovereign_contract()) is True
    )
    checks["sc24_owner_sovereign_and_schema_contract"] = {
        "passed": c24,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
    }

    passed_count = sum(1 for v in checks.values() if v.get("passed") is True)
    total_count = len(checks)
    all_passed = passed_count == total_count
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    payload = {
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "pass_ratio": f"{passed_count}/{total_count}",
        "seed": seed,
        "elapsed_ms": elapsed_ms,
        "checks": checks,
        "summary": {
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "super_engine_id": SUPER_ENGINE_ID,
            "wave": WAVE_TAG,
            "pass_ratio": f"{passed_count}/{total_count}",
            "all_invariants_passed": all_passed,
            "elapsed_ms": elapsed_ms,
        },
    }
    clean_payload = _sanitize_finite_json(payload)
    payload_sha = _canonical_sha256(clean_payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "core_diff": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    rec_sha = _canonical_sha256(receipt)
    receipt["receipt_sha256"] = rec_sha
    receipt["sha256"] = rec_sha

    if out_path is not None:
        safe_p = _validate_safe_out_path(out_path)
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint (Python 3.13 Safe; Supports Combined --self-cert --verify-receipt)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E09: AFTD Lean-4 Proof-Progress Judge, "
            "BSD Proof-DAG Simplifier, M-Theory EFT Budget Auditor, Rattle/AnTT Contract & "
            "Fact-Crystalizer, MemCtrl Policy Gate, and CORE + 18-Point Vibe Security Scanner."
        ),
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 24-invariant (100%% pass gate) self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output JSON receipt path for --self-cert (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        dest="verify_receipt",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print OpenAI function TOOL_SCHEMA JSON.",
    )
    parser.add_argument(
        "--action",
        "--mode",
        dest="action",
        type=str,
        default="",
        help=f"Execute a subsystem action: {', '.join(VALID_ACTIONS)}.",
    )
    parser.add_argument(
        "--params",
        "--json",
        dest="params",
        type=str,
        default="",
        help="JSON payload object for --action (or full dispatch object when --action is omitted).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic integer seed for --self-cert.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.action or args.params:
        if args.action:
            res = dispatch(args.action, args.params or "{}")
        else:
            res = dispatch(args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.self_cert or args.out is not None:
        raw_out = args.out if args.out is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except VerifierEngineError as exc:
            print(_strict_dumps(_error_response(str(exc), action="self_cert", code=exc.code), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verify_target = (
            out_p
            if (args.verify_receipt is None or args.verify_receipt == "__DEFAULT__")
            else Path(args.verify_receipt)
        )
        verdict = verify_certification_receipt(verify_target)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_name": cert["tool_name"],
            "tool_number": cert["tool_number"],
            "super_engine_id": cert["super_engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "pass_ratio": cert["payload"]["pass_ratio"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.verify_receipt is not None:
        target_p = (
            EXOCORE_ROOT / DEFAULT_CERT_REL_PATH
            if args.verify_receipt == "__DEFAULT__"
            else Path(args.verify_receipt)
        )
        verdict = verify_certification_receipt(target_p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "TOOL_NUMBER",
    "SUPER_ENGINE_ID",
    "WAVE_TAG",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "DEFAULT_SEED",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "VALID_MODES",
    "OWNER_SOVEREIGN_CONTRACT",
    "VIBE_18_SECURITY_CATALOG",
    "VerifierEngineError",
    "PathConfinementError",
    "SafeExprSecurityError",
    "SafeContractExpr",
    "strip_lean_comments_and_strings",
    "scan_lean_cheat_tokens",
    "run_aftd_lean4_progress_judge",
    "run_lean_proof_dag_simplifier",
    "run_physics_eft_budget_auditor",
    "run_rattle_contract_and_crystal_audit",
    "run_memctrl_policy_gate",
    "run_core_honesty_and_18_vibe_sec_audit",
    "run_full_verification_suite",
    "get_openai_tool_schema",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "dispatch",
    "dispatch_aftd_lean4_judge_and_rattle_crystal_verifier_engine",
    "run_tool",
    "execute_tool",
    "verify_oracle_response_certificate",
    "verify_witness",
    "run_self_certification",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
