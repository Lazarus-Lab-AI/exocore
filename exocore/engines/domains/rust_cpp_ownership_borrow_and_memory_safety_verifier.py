#!/usr/bin/env python3
"""Wave-49C — Tool #137 / Super-Engine #91: Rust/C++ Non-Lexical Lifetimes (NLL)
Ownership, Borrow-Graph & Memory-Safety Static Witness Verifier.

Pure Python Stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/
marshal/yaml/subprocess/network I/O, strict finite JSON `allow_nan=False`,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deterministic Formal Static-Analysis Subsystems:
  1. `nll_borrow_checker_polonius`:
     Control-Flow Graph (CFG) Non-Lexical Lifetimes (NLL) / Polonius-style
     borrow checker over structured MIR/IR (`alloc`, `move`, `copy`,
     `borrow_shared`, `borrow_mut`, `use`, `write`, `drop`, `branch`, `loop`,
     `goto`, `return`, `enter_scope`, `exit_scope`). Computes exact backward
     liveness fixed points, Polonius loan-origin propagation fixed points,
     forward move/initialization fixed points, and lexical-lifetime baseline
     comparison. Detects exclusive mutable aliasing conflicts (`&mut` vs `&`
     or `&mut`), use-after-move (including across loop backedges), mutation
     while borrowed, move/drop while borrowed, write through shared ref, and
     dangling local borrow returns — AND proves NLL-valid sequential reborrows
     and Polonius conditional-return cases where lexical borrow checkers
     falsely reject. Emits exact `(loan_id, point, live_path)` witnesses.

  2. `cpp_uaf_double_free_leak_analyzer`:
     Path-sensitive symbolic heap/stack typestate analyzer (`UNINIT`, `LIVE`,
     `FREED`, `MOVED`, `ESCAPED`) over C/C++ CFG IR with symbolic boolean
     path-condition pruning. Detects use-after-free (direct & aliased),
     double-free, memory leaks on exit/early-error paths, dangling pointer
     returns (`return &local`), free of stack/uninitialized memory,
     use-after-move, and uninitialized reads with explicit concrete CFG
     error traces.

  3. `aliasing_and_points_to_andersen`:
     Exact Andersen inclusion-based subset points-to analysis solving the
     constraint graph least fixed point `pts(p) >= pts(q)` for `addr_of`
     (`p = &x`), `copy` (`p = q`), `store` (`*p = q`), `load` (`p = *q`),
     field-sensitive GEP/field-load/field-store offsets, with independent
     zero-trust fixed-point constraint verification, derivation provenance
     chains, alias matrix, and `restrict` / `noalias` SIMD legality witnesses.

  4. `send_sync_data_race_checker`:
     Coinductive greatest-fixed-point Rust `Send`/`Sync` trait closure verifier
     over composite struct/enum/generic type trees (including `Arc`, `Mutex`,
     `RwLock`, `Rc`, `Cell`, `RefCell`, `UnsafeCell`, `MutexGuard`, `&T`,
     `&mut T`, `*const T`, `*mut T`, `mpsc`, recursive types) emitting exact
     failing field/type witness paths — PLUS Eraser-style lockset + points-to
     + happens-before cross-thread data race and AB-BA lock-order inversion
     verification emitting exact lockset witnesses.

  5. `raii_resource_scope_verifier`:
     Deterministic LIFO RAII destructor-ordering and zero-leak path verifier
     over multi-exit CFGs (normal return, early return, exception/unwind edges,
     loop break/continue) supporting both explicit CFG cleanup auditing and
     RAII unwind synthesis / raw-handle leak detection.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ===========================================================================
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ===========================================================================

TOOL_NAME = "rust_cpp_ownership_borrow_and_memory_safety_verifier"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-49C"
TOOL_NUMBER = 137
ENGINE_NUMBER = 91
SUPER_ENGINE_NUMBER = 91
ENGINE_ID = "super_engine_91"
SCHEMA_VERSION = "exocore.rust_cpp_ownership_borrow.v1"
RECEIPT_SCHEMA_VERSION = "exocore.rust_cpp_ownership_borrow_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "rust_cpp_ownership_borrow_cert.json"
DEFAULT_SEED = 20264991

VALID_ACTIONS: tuple[str, ...] = (
    "nll_borrow_checker_polonius",
    "cpp_uaf_double_free_leak_analyzer",
    "aliasing_and_points_to_andersen",
    "send_sync_data_race_checker",
    "raii_resource_scope_verifier",
    "certify_rust_cpp_ownership_borrow_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed resource caps preventing OOM, hangs, and fuzzer DoS
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 25_000
MAX_IDENT_LEN = 128
MAX_CFG_BLOCKS = 128
MAX_STMTS_PER_BLOCK = 128
MAX_TOTAL_POINTS = 1_024
MAX_EDGES = 512
MAX_VARS = 256
MAX_FIXED_POINT_ITERS = 2_048
MAX_SYMBOLIC_STATES_PER_BLOCK = 64
MAX_TOTAL_EXPLORED_STATES = 4_096
MAX_PATH_DEPTH = 64
MAX_ANDERSEN_CONSTRAINTS = 1_024
MAX_ANDERSEN_ITERS = 2_048
MAX_ANDERSEN_FIELD_DEPTH = 8
MAX_ALIAS_QUERIES = 512
MAX_TYPE_DEFS = 128
MAX_TYPE_CHECKS = 128
MAX_TYPE_DEPTH = 24
MAX_THREADS = 32
MAX_ACCESSES_PER_THREAD = 256
MAX_LOCKS = 64
MAX_HB_EDGES = 512
MAX_RAII_RESOURCES = 128
MAX_SCOPES = 64
MAX_VIOLATIONS_REPORTED = 256

_PARAMS_UNSET: Any = object()


class OwnershipVerifierError(ValueError):
    """Domain validation or analyzer cap exception (caught cleanly by dispatcher)."""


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


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to strict finite native JSON types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise OwnershipVerifierError(f"Non-finite floating value rejected: {val!r}")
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
            if not isinstance(k, str):
                k = str(k)
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise OwnershipVerifierError(f"Non-JSON-serializable value of type {type(obj).__name__}.")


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
            raise OwnershipVerifierError(f"Input payload exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if depth > MAX_INPUT_DEPTH:
            raise OwnershipVerifierError(f"Input payload exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        if cur is None or isinstance(cur, (bool, int)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise OwnershipVerifierError(f"Non-finite float value rejected: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_JSON_ARG_BYTES:
                raise OwnershipVerifierError("String field exceeds MAX_JSON_ARG_BYTES.")
            if "\x00" in cur:
                raise OwnershipVerifierError("Null byte rejected in string input.")
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise OwnershipVerifierError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if "\x00" in k:
                    raise OwnershipVerifierError("Null byte rejected in mapping key.")
                stack.append((v, depth + 1))
        else:
            raise OwnershipVerifierError(f"Unsupported input type {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise OwnershipVerifierError(f"Unexpected parameter keys for {ctx}: {extra}.")


def _assert_nonempty_str(val: Any, name: str, max_len: int = MAX_IDENT_LEN) -> str:
    if not isinstance(val, str) or not val.strip():
        raise OwnershipVerifierError(f"Parameter '{name}' must be a non-empty string.")
    s = val.strip()
    if len(s) > max_len:
        raise OwnershipVerifierError(f"Parameter '{name}' exceeds max length {max_len}.")
    return s


def _assert_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise OwnershipVerifierError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    return int(val)


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    iv = _assert_strict_int(val, name)
    if iv < lo or iv > hi:
        raise OwnershipVerifierError(f"Parameter '{name}' must be in [{lo}, {hi}], got {iv}.")
    return iv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise OwnershipVerifierError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    """Ensure any output receipt path stays strictly inside LAB_ROOT/audits."""
    if raw_path is None or raw_path == "":
        return None
    if not isinstance(raw_path, str):
        raise OwnershipVerifierError("Parameter 'out_path' must be a string.")
    if "\x00" in raw_path:
        raise OwnershipVerifierError("Null byte rejected in 'out_path'.")
    p = Path(raw_path)
    if ".." in p.parts:
        raise OwnershipVerifierError("Path traversal ('..') rejected in 'out_path'.")
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    audits_root = (LAB_ROOT / "audits").resolve()
    try:
        resolved.relative_to(audits_root)
    except ValueError as exc:
        raise OwnershipVerifierError(
            f"Output path must reside inside {audits_root}, got {resolved}."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise OwnershipVerifierError("Output path must end with '.json'.")
    return resolved


# ===========================================================================
# Shared Path Overlap & Place Algebra
# ===========================================================================


def _normalize_place_segments(path: str) -> tuple[str, ...]:
    """Split a dotted place path (`x`, `x.a`, `buf.0`) into non-empty segments."""
    cleaned = path.strip()
    if not cleaned:
        raise OwnershipVerifierError("Empty place/memory path rejected.")
    segs = tuple(seg.strip() for seg in cleaned.split(".") if seg.strip())
    if not segs:
        raise OwnershipVerifierError(f"Invalid place path {path!r}.")
    return segs


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Two memory paths overlap iff one is a structural prefix of the other."""
    sa = _normalize_place_segments(path_a)
    sb = _normalize_place_segments(path_b)
    k = min(len(sa), len(sb))
    return sa[:k] == sb[:k]


def _parse_place_expr(raw: str) -> tuple[bool, str, tuple[str, ...]]:
    """Parse a Rust place expression: `x`, `x.a.b`, `*r`, `(*r).a`, `*r.a`.

    Returns `(is_deref, root_var, fields_tuple)`.
    """
    s = raw.strip()
    if not s:
        raise OwnershipVerifierError("Place expression cannot be empty.")
    if s.startswith("(*"):
        close = s.find(")")
        if close <= 2:
            raise OwnershipVerifierError(f"Malformed deref place expression: {raw!r}.")
        inner = s[2:close].strip()
        rest = s[close + 1:].strip()
        if not inner:
            raise OwnershipVerifierError(f"Malformed deref inner variable: {raw!r}.")
        inner_segs = _normalize_place_segments(inner)
        if rest:
            if not rest.startswith("."):
                raise OwnershipVerifierError(f"Expected '.' after deref in {raw!r}.")
            tail_segs = _normalize_place_segments(rest[1:])
        else:
            tail_segs = ()
        return True, inner_segs[0], inner_segs[1:] + tail_segs
    if s.startswith("*"):
        inner = s[1:].strip()
        segs = _normalize_place_segments(inner)
        return True, segs[0], segs[1:]
    segs = _normalize_place_segments(s)
    return False, segs[0], segs[1:]


def _format_place(root: str, fields: tuple[str, ...]) -> str:
    return root if not fields else ".".join((root,) + fields)


def _join_field(base: str, field: str | int | None, *, max_depth: int = MAX_ANDERSEN_FIELD_DEPTH) -> str:
    if field is None or field == "":
        return base
    f_str = str(field).strip()
    if not f_str:
        return base
    segs = _normalize_place_segments(base)
    if len(segs) >= max_depth:
        # Sound k-limited field summary cell for cyclic linked-structure GEPs
        return base
    return f"{base}.{f_str}"


def _point_label(block_id: str, stmt_idx: int) -> str:
    return f"{block_id}:{stmt_idx}"


# ===========================================================================
# Subsystem 1: Rust NLL / Polonius Borrow Checker Over Structured CFG MIR
# ===========================================================================

VALID_NLL_OPS: frozenset[str] = frozenset({
    "alloc",
    "move",
    "copy",
    "borrow_shared",
    "borrow_mut",
    "use",
    "write",
    "drop",
    "branch",
    "loop",
    "goto",
    "return",
    "enter_scope",
    "exit_scope",
    "nop",
})


@dataclass(frozen=True)
class _NLLLoan:
    loan_id: str
    path: str
    root_var: str
    kind: str  # "shared" or "mut"
    holder: str
    issued_point: tuple[str, int]
    scope: str
    reborrow_from: str | None = None
    reborrow_parent_loans: tuple[str, ...] = ()


def _normalize_nll_blocks(raw_blocks: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Validate and normalize CFG blocks from list or dict representation."""
    block_list: list[dict[str, Any]] = []
    if isinstance(raw_blocks, Mapping):
        for bid, bbody in raw_blocks.items():
            bid_s = _assert_nonempty_str(bid, "block_id")
            if not isinstance(bbody, Mapping):
                raise OwnershipVerifierError(f"Block {bid_s!r} must be a mapping.")
            entry_d = dict(bbody)
            entry_d.setdefault("id", bid_s)
            block_list.append(entry_d)
    elif isinstance(raw_blocks, (list, tuple)):
        for idx, bbody in enumerate(raw_blocks):
            if not isinstance(bbody, Mapping):
                raise OwnershipVerifierError(f"blocks[{idx}] must be a mapping.")
            block_list.append(dict(bbody))
    else:
        raise OwnershipVerifierError("Parameter 'blocks' must be a list or dict of basic blocks.")

    if not block_list:
        raise OwnershipVerifierError("CFG must contain at least one basic block.")
    if len(block_list) > MAX_CFG_BLOCKS:
        raise OwnershipVerifierError(f"CFG exceeds MAX_CFG_BLOCKS ({len(block_list)} > {MAX_CFG_BLOCKS}).")

    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    total_points = 0
    for idx, blk in enumerate(block_list):
        bid = _assert_nonempty_str(blk.get("id"), f"blocks[{idx}].id")
        if bid in by_id:
            raise OwnershipVerifierError(f"Duplicate basic block id {bid!r}.")
        raw_stmts = blk.get("stmts", [])
        if not isinstance(raw_stmts, (list, tuple)):
            raise OwnershipVerifierError(f"Block {bid!r} field 'stmts' must be a list.")
        if len(raw_stmts) > MAX_STMTS_PER_BLOCK:
            raise OwnershipVerifierError(
                f"Block {bid!r} exceeds MAX_STMTS_PER_BLOCK ({len(raw_stmts)} > {MAX_STMTS_PER_BLOCK})."
            )
        stmts: list[dict[str, Any]] = []
        for s_idx, st in enumerate(raw_stmts):
            if not isinstance(st, Mapping):
                raise OwnershipVerifierError(f"Block {bid!r} stmt[{s_idx}] must be a mapping.")
            op = _assert_nonempty_str(st.get("op"), f"{bid}.stmts[{s_idx}].op")
            if op not in VALID_NLL_OPS:
                raise OwnershipVerifierError(
                    f"Unknown NLL op {op!r} at {bid}:{s_idx}. Valid ops: {sorted(VALID_NLL_OPS)}."
                )
            stmts.append(dict(st))
        if not stmts:
            stmts = [{"op": "nop"}]
        total_points += len(stmts)
        if total_points > MAX_TOTAL_POINTS:
            raise OwnershipVerifierError(f"CFG exceeds MAX_TOTAL_POINTS ({MAX_TOTAL_POINTS}).")

        raw_succs = blk.get("succs", [])
        if not isinstance(raw_succs, (list, tuple)):
            raise OwnershipVerifierError(f"Block {bid!r} field 'succs' must be a list.")
        succs: list[str] = [_assert_nonempty_str(s, f"{bid}.succs[{i}]") for i, s in enumerate(raw_succs)]
        scope = _assert_nonempty_str(blk.get("scope", "fn_body"), f"{bid}.scope")
        norm = {"id": bid, "stmts": stmts, "succs": succs, "scope": scope}
        by_id[bid] = norm
        ordered.append(norm)

    return ordered, by_id


def nll_borrow_checker_polonius(
    blocks: Any,
    *,
    entry: str | None = None,
    vars_decl: Mapping[str, Any] | None = None,
    max_iters: int = MAX_FIXED_POINT_ITERS,
) -> dict[str, Any]:
    """Run exact CFG Non-Lexical Lifetimes (NLL) / Polonius borrow checking and
    lexical-lifetime baseline comparison.
    """
    max_iters = _assert_int_range(max_iters, 1, MAX_FIXED_POINT_ITERS, "max_iters")
    ordered_blocks, block_map = _normalize_nll_blocks(blocks)
    entry_block = _assert_nonempty_str(entry, "entry") if entry is not None else ordered_blocks[0]["id"]
    if entry_block not in block_map:
        raise OwnershipVerifierError(f"Entry block {entry_block!r} not found in CFG blocks.")

    # Parse variable metadata (copy, param, static, scope, mutable)
    var_meta: dict[str, dict[str, Any]] = {}
    if vars_decl is not None:
        if not isinstance(vars_decl, Mapping):
            raise OwnershipVerifierError("Parameter 'vars' must be a mapping.")
        if len(vars_decl) > MAX_VARS:
            raise OwnershipVerifierError(f"Variable count exceeds MAX_VARS ({MAX_VARS}).")
        for vname, vspec in vars_decl.items():
            vn = _assert_nonempty_str(vname, "var_name")
            if not isinstance(vspec, Mapping):
                raise OwnershipVerifierError(f"vars[{vn!r}] must be a mapping.")
            var_meta[vn] = {
                "copy": _assert_bool(vspec.get("copy", False), f"vars.{vn}.copy"),
                "param": _assert_bool(vspec.get("param", False), f"vars.{vn}.param"),
                "static": _assert_bool(vspec.get("static", False), f"vars.{vn}.static"),
                "mutable": _assert_bool(vspec.get("mutable", True), f"vars.{vn}.mutable"),
                "scope": _assert_nonempty_str(vspec.get("scope", "fn_body"), f"vars.{vn}.scope"),
            }

    def _ensure_var(vname: str, *, copy_flag: bool | None = None, scope: str | None = None) -> dict[str, Any]:
        if vname not in var_meta:
            if len(var_meta) >= MAX_VARS:
                raise OwnershipVerifierError(f"Variable count exceeds MAX_VARS ({MAX_VARS}).")
            var_meta[vname] = {
                "copy": bool(copy_flag) if copy_flag is not None else False,
                "param": False,
                "static": False,
                "mutable": True,
                "scope": scope or "fn_body",
            }
        else:
            if copy_flag is not None:
                var_meta[vname]["copy"] = bool(copy_flag)
            if scope is not None:
                var_meta[vname]["scope"] = scope
        return var_meta[vname]

    # Build point-level CFG: point = (block_id, stmt_idx)
    all_points: list[tuple[str, int]] = []
    stmt_at: dict[tuple[str, int], dict[str, Any]] = {}
    block_scope_at: dict[tuple[str, int], str] = {}
    succ_pts: dict[tuple[str, int], list[tuple[str, int]]] = {}
    pred_pts: dict[tuple[str, int], list[tuple[str, int]]] = {}

    for blk in ordered_blocks:
        bid = blk["id"]
        stmts = blk["stmts"]
        for i, st in enumerate(stmts):
            pt = (bid, i)
            all_points.append(pt)
            stmt_at[pt] = st
            block_scope_at[pt] = blk["scope"]
            succ_pts[pt] = []
            pred_pts[pt] = []

    edge_count = 0

    def _add_edge(src_pt: tuple[str, int], dst_pt: tuple[str, int]) -> None:
        nonlocal edge_count
        if dst_pt not in succ_pts[src_pt]:
            edge_count += 1
            if edge_count > MAX_EDGES + MAX_TOTAL_POINTS:
                raise OwnershipVerifierError("CFG exceeds maximum edge cap.")
            succ_pts[src_pt].append(dst_pt)
            pred_pts[dst_pt].append(src_pt)

    for blk in ordered_blocks:
        bid = blk["id"]
        stmts = blk["stmts"]
        explicit_term_seen = False
        for i, st in enumerate(stmts):
            pt = (bid, i)
            op = st["op"]
            if op == "branch":
                targets = st.get("targets")
                if targets is None:
                    t1 = st.get("true_target")
                    t2 = st.get("false_target")
                    targets = [t for t in (t1, t2) if t is not None]
                if not isinstance(targets, (list, tuple)) or not targets:
                    raise OwnershipVerifierError(f"branch at {bid}:{i} requires non-empty 'targets'.")
                for t in targets:
                    ts = _assert_nonempty_str(t, f"{bid}:{i}.target")
                    if ts not in block_map:
                        raise OwnershipVerifierError(f"Unknown branch target block {ts!r} at {bid}:{i}.")
                    _add_edge(pt, (ts, 0))
                explicit_term_seen = True
                break
            if op == "goto":
                ts = _assert_nonempty_str(st.get("target"), f"{bid}:{i}.target")
                if ts not in block_map:
                    raise OwnershipVerifierError(f"Unknown goto target block {ts!r} at {bid}:{i}.")
                _add_edge(pt, (ts, 0))
                explicit_term_seen = True
                break
            if op == "loop":
                targets_raw = st.get("targets")
                if targets_raw is None:
                    targets_raw = [x for x in (st.get("header"), st.get("body"), st.get("target"), st.get("exit")) if x]
                if not isinstance(targets_raw, (list, tuple)) or not targets_raw:
                    raise OwnershipVerifierError(f"loop at {bid}:{i} requires target block(s).")
                for t in targets_raw:
                    ts = _assert_nonempty_str(t, f"{bid}:{i}.loop_target")
                    if ts not in block_map:
                        raise OwnershipVerifierError(f"Unknown loop target block {ts!r} at {bid}:{i}.")
                    _add_edge(pt, (ts, 0))
                explicit_term_seen = True
                break
            if op == "return":
                explicit_term_seen = True
                break
            if i + 1 < len(stmts):
                _add_edge(pt, (bid, i + 1))

        if not explicit_term_seen:
            last_pt = (bid, len(stmts) - 1)
            for s_bid in blk["succs"]:
                if s_bid not in block_map:
                    raise OwnershipVerifierError(f"Block {bid!r} successor {s_bid!r} not found in CFG.")
                _add_edge(last_pt, (s_bid, 0))
        else:
            # Validate block-level succs too if provided so typos don't slip through silently
            for s_bid in blk["succs"]:
                if s_bid not in block_map:
                    raise OwnershipVerifierError(f"Block {bid!r} successor {s_bid!r} not found in CFG.")

    # Compute reachable points from entry
    entry_pt = (entry_block, 0)
    reachable: set[tuple[str, int]] = set()
    q: deque[tuple[str, int]] = deque([entry_pt])
    reachable.add(entry_pt)
    while q:
        cur = q.popleft()
        for nxt in succ_pts[cur]:
            if nxt not in reachable:
                reachable.add(nxt)
                q.append(nxt)

    reachable_points = [pt for pt in all_points if pt in reachable]
    unreachable_blocks = sorted({blk["id"] for blk in ordered_blocks if (blk["id"], 0) not in reachable})

    # Pre-scan statements to register variables, use/def sets, and scope info
    use_vars: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    def_vars: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    ref_vars: set[str] = set()
    point_active_scope: dict[tuple[str, int], str] = {}

    # Compute simple forward active scope per point
    for blk in ordered_blocks:
        cur_scope = blk["scope"]
        for i, st in enumerate(blk["stmts"]):
            pt = (blk["id"], i)
            if pt not in reachable:
                continue
            if st["op"] == "enter_scope":
                cur_scope = _assert_nonempty_str(st.get("scope"), f"{blk['id']}:{i}.scope")
            point_active_scope[pt] = cur_scope
            if st["op"] == "exit_scope":
                cur_scope = blk["scope"]

    for pt in reachable_points:
        st = stmt_at[pt]
        op = st["op"]
        if op == "alloc":
            v = _assert_nonempty_str(st.get("var"), f"{pt}.var")
            cflag = _assert_bool(st["copy"], f"{pt}.copy") if "copy" in st else None
            sc = _assert_nonempty_str(st["scope"], f"{pt}.scope") if "scope" in st else point_active_scope[pt]
            _ensure_var(v, copy_flag=cflag, scope=sc)
            def_vars[pt].add(v)
        elif op in ("borrow_shared", "borrow_mut"):
            dst = _assert_nonempty_str(st.get("dst"), f"{pt}.dst")
            src = _assert_nonempty_str(st.get("src"), f"{pt}.src")
            is_deref, src_root, _ = _parse_place_expr(src)
            sc = _assert_nonempty_str(st["scope"], f"{pt}.scope") if "scope" in st else point_active_scope[pt]
            # Shared references (&T) are Copy; mutable references (&mut T) are Move
            _ensure_var(dst, copy_flag=(op == "borrow_shared"), scope=sc)
            _ensure_var(src_root)
            ref_vars.add(dst)
            def_vars[pt].add(dst)
            # Borrowing src uses src_root (crucially, if src is *r_parent, uses r_parent!)
            use_vars[pt].add(src_root)
        elif op in ("move", "copy"):
            src = _assert_nonempty_str(st.get("src"), f"{pt}.src")
            _, src_root, _ = _parse_place_expr(src)
            _ensure_var(src_root)
            use_vars[pt].add(src_root)
            if "dst" in st and st["dst"] is not None:
                dst = _assert_nonempty_str(st["dst"], f"{pt}.dst")
                _ensure_var(dst, scope=point_active_scope[pt])
                def_vars[pt].add(dst)
                if src_root in ref_vars:
                    ref_vars.add(dst)
        elif op == "use":
            raw_list: list[str] = []
            if "var" in st and st["var"] is not None:
                raw_list.append(_assert_nonempty_str(st["var"], f"{pt}.var"))
            if "path" in st and st["path"] is not None:
                raw_list.append(_assert_nonempty_str(st["path"], f"{pt}.path"))
            if "vars" in st and st["vars"] is not None:
                if not isinstance(st["vars"], (list, tuple)):
                    raise OwnershipVerifierError(f"{pt}.vars must be a list of strings.")
                for idx_v, rv in enumerate(st["vars"]):
                    raw_list.append(_assert_nonempty_str(rv, f"{pt}.vars[{idx_v}]"))
            if not raw_list:
                raise OwnershipVerifierError(f"use statement at {pt} requires 'var', 'path', or 'vars'.")
            for p_raw in raw_list:
                _, root_v, _ = _parse_place_expr(p_raw)
                _ensure_var(root_v)
                use_vars[pt].add(root_v)
        elif op == "write":
            raw_p = st.get("path", st.get("var"))
            p_str = _assert_nonempty_str(raw_p, f"{pt}.var")
            is_deref, root_v, fields = _parse_place_expr(p_str)
            _ensure_var(root_v)
            if is_deref:
                # Writing through *r uses the reference variable r!
                use_vars[pt].add(root_v)
            elif fields:
                # Field write x.a uses existing initialized x
                use_vars[pt].add(root_v)
            else:
                # Direct overwrite of whole variable x
                def_vars[pt].add(root_v)
        elif op == "drop":
            v = _assert_nonempty_str(st.get("var"), f"{pt}.var")
            _ensure_var(v)
            explicit = _assert_bool(st.get("explicit", True), f"{pt}.explicit")
            if explicit and v not in ref_vars:
                use_vars[pt].add(v)
            def_vars[pt].add(v)
        elif op == "branch":
            if "cond" in st and st["cond"] is not None:
                c = _assert_nonempty_str(st["cond"], f"{pt}.cond")
                if c.startswith("!"):
                    c = c[1:].strip()
                if c:
                    _ensure_var(c, copy_flag=True)
                    use_vars[pt].add(c)
        elif op == "return":
            if "var" in st and st["var"] is not None:
                rv = _assert_nonempty_str(st["var"], f"{pt}.var")
                _, root_v, _ = _parse_place_expr(rv)
                _ensure_var(root_v)
                use_vars[pt].add(root_v)

    # Second pass to propagate ref_vars transitively through copy/move chains
    ref_changed = True
    while ref_changed:
        ref_changed = False
        for pt in reachable_points:
            st = stmt_at[pt]
            if st["op"] in ("move", "copy") and st.get("dst") is not None:
                _, src_root, _ = _parse_place_expr(str(st["src"]))
                dst = str(st["dst"]).strip()
                if src_root in ref_vars and dst not in ref_vars:
                    ref_vars.add(dst)
                    ref_changed = True

    # ------------------------------------------------------------------
    # Phase 1: Backward Liveness Dataflow Fixed Point
    #   live_out[P] = U_{Q in succ(P)} live_in[Q]
    #   live_in[P]  = use(P) U (live_out[P] \ def(P))
    # ------------------------------------------------------------------
    live_in: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    live_out: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}

    liveness_iters = 0
    changed = True
    while changed:
        liveness_iters += 1
        if liveness_iters > max_iters:
            raise OwnershipVerifierError(f"Liveness fixed point exceeded max_iters ({max_iters}).")
        changed = False
        for pt in reversed(reachable_points):
            new_out: set[str] = set()
            for spt in succ_pts[pt]:
                if spt in live_in:
                    new_out |= live_in[spt]
            new_in = use_vars[pt] | (new_out - def_vars[pt])
            if new_out != live_out[pt] or new_in != live_in[pt]:
                live_out[pt] = new_out
                live_in[pt] = new_in
                changed = True

    # ------------------------------------------------------------------
    # Phase 2: Polonius Loan-Origin Propagation Fixed Point
    #   origin_in[P]: dict[origin_var -> set[loan_id]]
    # ------------------------------------------------------------------
    loans_by_id: dict[str, _NLLLoan] = {}
    point_issued_loan_id: dict[tuple[str, int], str] = {}

    # Pre-assign deterministic loan IDs for direct borrows (reborrows resolve targets during FP)
    seen_loan_ids: set[str] = set()
    for pt in reachable_points:
        st = stmt_at[pt]
        if st["op"] in ("borrow_shared", "borrow_mut"):
            lid = (
                _assert_nonempty_str(st["loan_id"], f"{pt}.loan_id")
                if "loan_id" in st and st["loan_id"] is not None
                else f"L_{pt[0]}_{pt[1]}"
            )
            if lid in seen_loan_ids:
                raise OwnershipVerifierError(f"Duplicate loan_id {lid!r} at {pt}.")
            seen_loan_ids.add(lid)
            point_issued_loan_id[pt] = lid
            dst = str(st["dst"]).strip()
            src = str(st["src"]).strip()
            is_deref, src_root, src_fields = _parse_place_expr(src)
            kind = "shared" if st["op"] == "borrow_shared" else "mut"
            scope = _assert_nonempty_str(st["scope"], f"{pt}.scope") if "scope" in st else point_active_scope[pt]
            if not is_deref:
                path_str = _format_place(src_root, src_fields)
                loans_by_id[lid] = _NLLLoan(
                    loan_id=lid,
                    path=path_str,
                    root_var=src_root,
                    kind=kind,
                    holder=dst,
                    issued_point=pt,
                    scope=scope,
                    reborrow_from=None,
                    reborrow_parent_loans=(),
                )
            else:
                # Reborrow placeholder — underlying resolved target loans updated in fixed point
                loans_by_id[lid] = _NLLLoan(
                    loan_id=lid,
                    path=_format_place(src_root, src_fields),
                    root_var=src_root,
                    kind=kind,
                    holder=dst,
                    issued_point=pt,
                    scope=scope,
                    reborrow_from=src_root,
                    reborrow_parent_loans=(),
                )

    origin_in: dict[tuple[str, int], dict[str, set[str]]] = {pt: {} for pt in reachable_points}
    reborrow_targets: dict[str, set[str]] = {}  # loan_id -> underlying loaned paths
    reborrow_parents: dict[str, set[str]] = {}  # loan_id -> parent loan_ids

    polonius_iters = 0
    changed = True
    while changed:
        polonius_iters += 1
        if polonius_iters > max_iters:
            raise OwnershipVerifierError(f"Polonius loan-origin fixed point exceeded max_iters ({max_iters}).")
        changed = False

        for pt in reachable_points:
            st = stmt_at[pt]
            op = st["op"]
            cur_map = origin_in[pt]

            # Build outgoing origin_out map from origin_in[pt]
            out_map: dict[str, set[str]] = {o: set(ls) for o, ls in cur_map.items()}

            if op in ("borrow_shared", "borrow_mut"):
                dst = str(st["dst"]).strip()
                src = str(st["src"]).strip()
                is_deref, src_root, src_fields = _parse_place_expr(src)
                lid = point_issued_loan_id[pt]
                if is_deref:
                    parent_lids = set(cur_map.get(src_root, set()))
                    if lid not in reborrow_parents:
                        reborrow_parents[lid] = set()
                    if lid not in reborrow_targets:
                        reborrow_targets[lid] = set()
                    old_p_len = len(reborrow_parents[lid])
                    old_t_len = len(reborrow_targets[lid])
                    reborrow_parents[lid] |= parent_lids
                    # Also transitively include ancestor parent loans
                    for plid in list(parent_lids):
                        reborrow_parents[lid] |= reborrow_parents.get(plid, set())
                        pl = loans_by_id[plid]
                        if pl.reborrow_from is None:
                            reborrow_targets[lid].add(_format_place(pl.path, src_fields))
                        else:
                            for tpath in reborrow_targets.get(plid, set()):
                                reborrow_targets[lid].add(_format_place(tpath, src_fields))
                    if len(reborrow_parents[lid]) != old_p_len or len(reborrow_targets[lid]) != old_t_len:
                        changed = True
                out_map[dst] = {lid}
            elif op in ("move", "copy") and st.get("dst") is not None:
                dst = str(st["dst"]).strip()
                _, src_root, _ = _parse_place_expr(str(st["src"]))
                src_loans = set(cur_map.get(src_root, set()))
                if src_loans:
                    out_map[dst] = src_loans
                else:
                    out_map.pop(dst, None)
                if op == "move" and not var_meta[src_root]["copy"]:
                    out_map.pop(src_root, None)
            elif op == "alloc":
                v = str(st["var"]).strip()
                out_map.pop(v, None)
            elif op == "drop":
                v = str(st["var"]).strip()
                out_map.pop(v, None)

            # Propagate out_map to every successor point
            for spt in succ_pts[pt]:
                if spt not in origin_in:
                    continue
                target_map = origin_in[spt]
                for o, ls in out_map.items():
                    if not ls:
                        continue
                    prev = target_map.get(o)
                    if prev is None:
                        target_map[o] = set(ls)
                        changed = True
                    elif not ls.issubset(prev):
                        prev |= ls
                        changed = True

    # Finalize reborrow parent metadata on loans_by_id
    for lid, loan in list(loans_by_id.items()):
        if loan.reborrow_from is not None:
            t_paths = sorted(reborrow_targets.get(lid, set()))
            loans_by_id[lid] = _NLLLoan(
                loan_id=loan.loan_id,
                path=t_paths[0] if t_paths else loan.path,
                root_var=loan.root_var,
                kind=loan.kind,
                holder=loan.holder,
                issued_point=loan.issued_point,
                scope=loan.scope,
                reborrow_from=loan.reborrow_from,
                reborrow_parent_loans=tuple(sorted(reborrow_parents.get(lid, set()))),
            )

    def _loan_covered_paths(lid: str) -> list[str]:
        loan = loans_by_id[lid]
        if loan.reborrow_from is not None:
            paths = sorted(reborrow_targets.get(lid, set()))
            # A reborrow of *r1 also locks direct access to r1 itself AND underlying target paths!
            if loan.reborrow_from not in paths:
                paths.append(loan.reborrow_from)
            return paths
        return [loan.path]

    # Compute NLL live loans at every point:
    #   Polonius theorem: loan_live_at(L, P) <=> exists O in live_in[P] s.t. L in origin_in[P][O]
    nll_live_loans: dict[tuple[str, int], dict[str, set[str]]] = {}
    for pt in reachable_points:
        l_map: dict[str, set[str]] = {}
        for o in live_in[pt]:
            for lid in origin_in[pt].get(o, ()):
                l_map.setdefault(lid, set()).add(o)
        nll_live_loans[pt] = l_map

    # ------------------------------------------------------------------
    # Phase 3: Lexical Borrow-Checker Baseline
    #   Under lexical lifetimes, loan L issued at P_issue into holder h in
    #   scope S stays live on ALL paths from succ(P_issue) while still inside
    #   scope S and before explicit drop(h) or overwrite of h.
    # ------------------------------------------------------------------
    lexical_live_loans: dict[tuple[str, int], dict[str, set[str]]] = {pt: {} for pt in reachable_points}
    for lid, loan in loans_by_id.items():
        p_issue = loan.issued_point
        holder = loan.holder
        loan_scope = loan.scope
        visited_lex: set[tuple[str, int]] = set()
        lex_q: deque[tuple[str, int]] = deque()
        for spt in succ_pts[p_issue]:
            if spt in reachable and spt not in visited_lex:
                visited_lex.add(spt)
                lex_q.append(spt)
        while lex_q:
            cur = lex_q.popleft()
            st = stmt_at[cur]
            op = st["op"]
            # If we already exited the loan's lexical scope before this point, lexical lifetime ended
            if op == "exit_scope" and str(st.get("scope", "")).strip() == loan_scope:
                continue
            lexical_live_loans[cur].setdefault(lid, set()).add(holder)
            # Explicit drop or overwrite of holder ends lexical loan AFTER cur
            if op == "drop" and str(st.get("var", "")).strip() == holder:
                continue
            if op in ("alloc", "borrow_shared", "borrow_mut") and str(st.get("dst", st.get("var", ""))).strip() == holder:
                continue
            for nxt in succ_pts[cur]:
                if nxt in reachable and nxt not in visited_lex:
                    visited_lex.add(nxt)
                    lex_q.append(nxt)

    # ------------------------------------------------------------------
    # Phase 4: Forward Initialization & Move Dataflow Fixed Point
    #   may_moved_in[P]: set of paths that MAY have been moved/dropped on some path to P
    #   may_uninit_in[P]: set of variables that MAY be uninitialized on some path to P
    # ------------------------------------------------------------------
    all_vars = sorted(var_meta.keys())
    init_uninit = {v for v in all_vars if not var_meta[v]["param"] and not var_meta[v]["static"]}

    may_moved_in: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    may_moved_out: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    may_uninit_in: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    may_uninit_out: dict[tuple[str, int], set[str]] = {pt: set() for pt in reachable_points}
    may_uninit_in[entry_pt] = set(init_uninit)

    move_iters = 0
    changed = True
    while changed:
        move_iters += 1
        if move_iters > max_iters:
            raise OwnershipVerifierError(f"Move/init fixed point exceeded max_iters ({max_iters}).")
        changed = False
        for pt in reachable_points:
            if pt == entry_pt:
                new_m_in: set[str] = set()
                new_u_in: set[str] = set(init_uninit)
                for p in pred_pts[pt]:
                    if p in reachable:
                        new_m_in |= may_moved_out[p]
                        new_u_in |= may_uninit_out[p]
            else:
                new_m_in = set()
                new_u_in = set()
                for p in pred_pts[pt]:
                    if p in reachable:
                        new_m_in |= may_moved_out[p]
                        new_u_in |= may_uninit_out[p]

            m_out = set(new_m_in)
            u_out = set(new_u_in)
            st = stmt_at[pt]
            op = st["op"]

            if op == "alloc":
                v = str(st["var"]).strip()
                m_out = {mp for mp in m_out if not _paths_overlap(mp, v)}
                u_out.discard(v)
            elif op in ("borrow_shared", "borrow_mut"):
                dst = str(st["dst"]).strip()
                m_out = {mp for mp in m_out if not _paths_overlap(mp, dst)}
                u_out.discard(dst)
            elif op == "move":
                src = str(st["src"]).strip()
                is_deref, src_root, src_fields = _parse_place_expr(src)
                if not is_deref and not var_meta[src_root]["copy"]:
                    m_out.add(_format_place(src_root, src_fields))
                if st.get("dst") is not None:
                    dst = str(st["dst"]).strip()
                    m_out = {mp for mp in m_out if not _paths_overlap(mp, dst)}
                    u_out.discard(dst)
            elif op == "copy":
                if st.get("dst") is not None:
                    dst = str(st["dst"]).strip()
                    m_out = {mp for mp in m_out if not _paths_overlap(mp, dst)}
                    u_out.discard(dst)
            elif op == "write":
                raw_p = str(st.get("path", st.get("var"))).strip()
                is_deref, root_v, fields = _parse_place_expr(raw_p)
                if not is_deref and not fields:
                    # Full overwrite re-initializes the variable
                    m_out = {mp for mp in m_out if not _paths_overlap(mp, root_v)}
                    u_out.discard(root_v)
            elif op == "drop":
                v = str(st["var"]).strip()
                m_out.add(v)

            if (
                new_m_in != may_moved_in[pt]
                or m_out != may_moved_out[pt]
                or new_u_in != may_uninit_in[pt]
                or u_out != may_uninit_out[pt]
            ):
                may_moved_in[pt] = new_m_in
                may_moved_out[pt] = m_out
                may_uninit_in[pt] = new_u_in
                may_uninit_out[pt] = u_out
                changed = True

    # ------------------------------------------------------------------
    # Phase 5: Conflict Witness Extraction (for both NLL and Lexical modes)
    # ------------------------------------------------------------------
    def _evaluate_conflicts(
        live_loans_map: dict[tuple[str, int], dict[str, set[str]]],
    ) -> list[dict[str, Any]]:
        violations: list[dict[str, Any]] = []

        def _add_v(v: dict[str, Any]) -> None:
            if len(violations) < MAX_VIOLATIONS_REPORTED:
                violations.append(v)

        for pt in reachable_points:
            st = stmt_at[pt]
            op = st["op"]
            active_loans = live_loans_map[pt]  # loan_id -> set[live_origins]
            pt_dict = {"block": pt[0], "stmt_index": pt[1], "op": op}

            def _check_moved_or_uninit(place_str: str, root_v: str) -> None:
                for mp in sorted(may_moved_in[pt]):
                    if _paths_overlap(mp, place_str):
                        _add_v({
                            "kind": "USE_AFTER_MOVE",
                            "loan_id": None,
                            "point": pt_dict,
                            "live_path": place_str,
                            "moved_path": mp,
                            "detail": f"Place '{place_str}' accessed at {_point_label(*pt)} after move/drop of '{mp}'.",
                        })
                        return
                if root_v in may_uninit_in[pt]:
                    _add_v({
                        "kind": "USE_BEFORE_INIT",
                        "loan_id": None,
                        "point": pt_dict,
                        "live_path": place_str,
                        "detail": f"Variable '{root_v}' accessed at {_point_label(*pt)} before initialization.",
                    })

            if op in ("borrow_shared", "borrow_mut"):
                dst = str(st["dst"]).strip()
                src = str(st["src"]).strip()
                is_deref, src_root, src_fields = _parse_place_expr(src)
                new_lid = point_issued_loan_id[pt]
                new_kind = "shared" if op == "borrow_shared" else "mut"
                new_loan = loans_by_id[new_lid]

                # Check source validity
                if is_deref:
                    _check_moved_or_uninit(src_root, src_root)
                    # If mutable reborrow of *r, r must carry a mut loan!
                    parent_lids = origin_in[pt].get(src_root, set())
                    if new_kind == "mut":
                        for plid in sorted(parent_lids):
                            if loans_by_id[plid].kind == "shared":
                                _add_v({
                                    "kind": "MUT_REBORROW_OF_SHARED_REF",
                                    "loan_id": plid,
                                    "conflicting_loan_id": new_lid,
                                    "point": pt_dict,
                                    "live_path": loans_by_id[plid].path,
                                    "live_origin": src_root,
                                    "loan_kind": "shared",
                                    "detail": (
                                        f"Cannot mutably reborrow '*{src_root}' at {_point_label(*pt)} "
                                        f"because '{src_root}' holds shared loan {plid}."
                                    ),
                                })
                    target_paths = _loan_covered_paths(new_lid)
                    exempt_lids = set(new_loan.reborrow_parent_loans) | set(parent_lids)
                else:
                    place_str = _format_place(src_root, src_fields)
                    _check_moved_or_uninit(place_str, src_root)
                    target_paths = [place_str]
                    exempt_lids = set()

                # Check against all live loans at pt
                for lid in sorted(active_loans.keys()):
                    if lid in exempt_lids:
                        continue
                    loan = loans_by_id[lid]
                    # For shared borrow, only conflicting with live MUT loans; for mut borrow, conflicts with ANY live loan!
                    if new_kind == "shared" and loan.kind == "shared":
                        continue
                    for lpath in _loan_covered_paths(lid):
                        if any(_paths_overlap(lpath, tp) for tp in target_paths):
                            _add_v({
                                "kind": "EXCLUSIVE_MUT_ALIASING_CONFLICT",
                                "loan_id": lid,
                                "conflicting_loan_id": new_lid,
                                "point": pt_dict,
                                "live_path": lpath,
                                "requested_path": target_paths[0],
                                "live_origin": sorted(active_loans[lid])[0],
                                "loan_kind": loan.kind,
                                "requested_kind": new_kind,
                                "loan_issued_at": {
                                    "block": loan.issued_point[0],
                                    "stmt_index": loan.issued_point[1],
                                },
                                "detail": (
                                    f"Cannot issue {new_kind} loan '{new_lid}' on '{target_paths[0]}' "
                                    f"at {_point_label(*pt)} while {loan.kind} loan '{lid}' on '{lpath}' "
                                    f"(via origin '{sorted(active_loans[lid])[0]}') is still live."
                                ),
                            })
                            break

                # Also check overwriting dst if dst itself is currently borrowed by another loan
                for lid in sorted(active_loans.keys()):
                    loan = loans_by_id[lid]
                    if any(_paths_overlap(lp, dst) for lp in _loan_covered_paths(lid)):
                        _add_v({
                            "kind": "MUTATION_WHILE_BORROWED",
                            "loan_id": lid,
                            "point": pt_dict,
                            "live_path": dst,
                            "live_origin": sorted(active_loans[lid])[0],
                            "loan_kind": loan.kind,
                            "detail": (
                                f"Assigning borrow destination '{dst}' at {_point_label(*pt)} "
                                f"while live {loan.kind} loan '{lid}' borrows '{dst}'."
                            ),
                        })

            elif op == "use":
                raw_list = []
                if "var" in st and st["var"] is not None:
                    raw_list.append(str(st["var"]).strip())
                if "path" in st and st["path"] is not None:
                    raw_list.append(str(st["path"]).strip())
                if "vars" in st and st["vars"] is not None:
                    raw_list.extend(str(v).strip() for v in st["vars"])
                for p_raw in raw_list:
                    is_deref, root_v, fields = _parse_place_expr(p_raw)
                    place_str = _format_place(root_v, fields)
                    _check_moved_or_uninit(place_str if not is_deref else root_v, root_v)
                    own_lids = origin_in[pt].get(root_v, set())
                    # Reading a direct place conflicts with any live MUTABLE loan overlapping it
                    # (unless root_v is the origin holding that loan!)
                    for lid in sorted(active_loans.keys()):
                        if lid in own_lids:
                            continue
                        loan = loans_by_id[lid]
                        if loan.kind != "mut":
                            continue
                        for lpath in _loan_covered_paths(lid):
                            if _paths_overlap(lpath, place_str if not is_deref else root_v):
                                _add_v({
                                    "kind": "EXCLUSIVE_MUT_ALIASING_CONFLICT",
                                    "loan_id": lid,
                                    "point": pt_dict,
                                    "live_path": lpath,
                                    "live_origin": sorted(active_loans[lid])[0],
                                    "loan_kind": loan.kind,
                                    "loan_issued_at": {
                                        "block": loan.issued_point[0],
                                        "stmt_index": loan.issued_point[1],
                                    },
                                    "detail": (
                                        f"Read of '{p_raw}' at {_point_label(*pt)} conflicts with live "
                                        f"mutable loan '{lid}' on '{lpath}' (via origin '{sorted(active_loans[lid])[0]}')."
                                    ),
                                })
                                break

            elif op == "write":
                raw_p = str(st.get("path", st.get("var"))).strip()
                is_deref, root_v, fields = _parse_place_expr(raw_p)
                if is_deref:
                    _check_moved_or_uninit(root_v, root_v)
                    own_lids = origin_in[pt].get(root_v, set())
                    # Verify root_v holds ONLY mutable loans!
                    for olid in sorted(own_lids):
                        if loans_by_id[olid].kind == "shared":
                            _add_v({
                                "kind": "WRITE_THROUGH_SHARED_REF",
                                "loan_id": olid,
                                "point": pt_dict,
                                "live_path": loans_by_id[olid].path,
                                "live_origin": root_v,
                                "loan_kind": "shared",
                                "detail": (
                                    f"Write through '*{root_v}' at {_point_label(*pt)} forbidden: "
                                    f"'{root_v}' holds shared loan '{olid}'."
                                ),
                            })
                    # Check if another live loan (e.g. active reborrow of *root_v) blocks writing through root_v
                    for lid in sorted(active_loans.keys()):
                        if lid in own_lids:
                            continue
                        loan = loans_by_id[lid]
                        if any(_paths_overlap(lp, root_v) for lp in _loan_covered_paths(lid)):
                            _add_v({
                                "kind": "MUTATION_WHILE_BORROWED",
                                "loan_id": lid,
                                "point": pt_dict,
                                "live_path": root_v,
                                "live_origin": sorted(active_loans[lid])[0],
                                "loan_kind": loan.kind,
                                "detail": (
                                    f"Write through '*{root_v}' at {_point_label(*pt)} conflicts with live "
                                    f"{loan.kind} reborrow loan '{lid}'."
                                ),
                            })
                else:
                    place_str = _format_place(root_v, fields)
                    if fields:
                        _check_moved_or_uninit(place_str, root_v)
                    # Direct write to x or x.a conflicts with ANY live loan (shared OR mut) overlapping place_str
                    for lid in sorted(active_loans.keys()):
                        loan = loans_by_id[lid]
                        for lpath in _loan_covered_paths(lid):
                            if _paths_overlap(lpath, place_str):
                                _add_v({
                                    "kind": "MUTATION_WHILE_BORROWED",
                                    "loan_id": lid,
                                    "point": pt_dict,
                                    "live_path": lpath,
                                    "live_origin": sorted(active_loans[lid])[0],
                                    "loan_kind": loan.kind,
                                    "loan_issued_at": {
                                        "block": loan.issued_point[0],
                                        "stmt_index": loan.issued_point[1],
                                    },
                                    "detail": (
                                        f"Mutation of '{place_str}' at {_point_label(*pt)} while {loan.kind} "
                                        f"loan '{lid}' on '{lpath}' (via origin '{sorted(active_loans[lid])[0]}') is live."
                                    ),
                                })
                                break

            elif op in ("move", "copy"):
                src = str(st["src"]).strip()
                is_deref, src_root, src_fields = _parse_place_expr(src)
                place_str = _format_place(src_root, src_fields)
                _check_moved_or_uninit(place_str if not is_deref else src_root, src_root)
                own_lids = origin_in[pt].get(src_root, set())
                for lid in sorted(active_loans.keys()):
                    if lid in own_lids:
                        continue
                    loan = loans_by_id[lid]
                    # Moving a non-Copy owner conflicts with ANY live loan; copying conflicts with MUT loan
                    if op == "copy" and loan.kind == "shared":
                        continue
                    if op == "move" and var_meta[src_root]["copy"] and loan.kind == "shared":
                        continue
                    for lpath in _loan_covered_paths(lid):
                        if _paths_overlap(lpath, place_str):
                            _add_v({
                                "kind": "MOVE_WHILE_BORROWED" if op == "move" else "EXCLUSIVE_MUT_ALIASING_CONFLICT",
                                "loan_id": lid,
                                "point": pt_dict,
                                "live_path": lpath,
                                "live_origin": sorted(active_loans[lid])[0],
                                "loan_kind": loan.kind,
                                "loan_issued_at": {
                                    "block": loan.issued_point[0],
                                    "stmt_index": loan.issued_point[1],
                                },
                                "detail": (
                                    f"Cannot {op} '{place_str}' at {_point_label(*pt)} while {loan.kind} "
                                    f"loan '{lid}' on '{lpath}' (via origin '{sorted(active_loans[lid])[0]}') is live."
                                ),
                            })
                            break

            elif op == "alloc":
                v = str(st["var"]).strip()
                for lid in sorted(active_loans.keys()):
                    loan = loans_by_id[lid]
                    for lpath in _loan_covered_paths(lid):
                        if _paths_overlap(lpath, v):
                            _add_v({
                                "kind": "MUTATION_WHILE_BORROWED",
                                "loan_id": lid,
                                "point": pt_dict,
                                "live_path": lpath,
                                "live_origin": sorted(active_loans[lid])[0],
                                "loan_kind": loan.kind,
                                "detail": f"Re-allocating '{v}' at {_point_label(*pt)} while loan '{lid}' is live.",
                            })
                            break

            elif op == "drop":
                v = str(st["var"]).strip()
                explicit = bool(st.get("explicit", True))
                if explicit and v not in ref_vars:
                    _check_moved_or_uninit(v, v)
                own_lids = origin_in[pt].get(v, set())
                for lid in sorted(active_loans.keys()):
                    if lid in own_lids:
                        continue
                    loan = loans_by_id[lid]
                    for lpath in _loan_covered_paths(lid):
                        if _paths_overlap(lpath, v):
                            _add_v({
                                "kind": "DROP_WHILE_BORROWED",
                                "loan_id": lid,
                                "point": pt_dict,
                                "live_path": lpath,
                                "live_origin": sorted(active_loans[lid])[0],
                                "loan_kind": loan.kind,
                                "loan_issued_at": {
                                    "block": loan.issued_point[0],
                                    "stmt_index": loan.issued_point[1],
                                },
                                "detail": (
                                    f"Cannot drop '{v}' at {_point_label(*pt)} while {loan.kind} "
                                    f"loan '{lid}' on '{lpath}' (via origin '{sorted(active_loans[lid])[0]}') is live."
                                ),
                            })
                            break

            elif op == "return" and st.get("var") is not None:
                rv = str(st["var"]).strip()
                is_deref, root_v, fields = _parse_place_expr(rv)
                _check_moved_or_uninit(_format_place(root_v, fields) if not is_deref else root_v, root_v)
                for lid in sorted(origin_in[pt].get(root_v, set())):
                    loan = loans_by_id[lid]
                    for lpath in _loan_covered_paths(lid):
                        base_root = _normalize_place_segments(lpath)[0]
                        if base_root in var_meta and not var_meta[base_root]["param"] and not var_meta[base_root]["static"]:
                            if base_root not in ref_vars:
                                _add_v({
                                    "kind": "DANGLING_BORROW_RETURN",
                                    "loan_id": lid,
                                    "point": pt_dict,
                                    "live_path": lpath,
                                    "live_origin": root_v,
                                    "loan_kind": loan.kind,
                                    "detail": (
                                        f"Returning reference '{rv}' at {_point_label(*pt)} escapes loan '{lid}' "
                                        f"borrowing stack-local '{base_root}'."
                                    ),
                                })
                                break

        return violations

    nll_violations = _evaluate_conflicts(nll_live_loans)
    lexical_violations = _evaluate_conflicts(lexical_live_loans)

    nll_valid = len(nll_violations) == 0
    lexical_valid = len(lexical_violations) == 0
    nll_proves_lexical_fp = bool(nll_valid and not lexical_valid)

    # Summarize per-loan NLL vs lexical live regions
    loans_summary: list[dict[str, Any]] = []
    for lid in sorted(loans_by_id.keys()):
        loan = loans_by_id[lid]
        nll_pts = [_point_label(*pt) for pt in reachable_points if lid in nll_live_loans[pt]]
        lex_pts = [_point_label(*pt) for pt in reachable_points if lid in lexical_live_loans[pt]]
        loans_summary.append({
            "loan_id": lid,
            "path": loan.path,
            "kind": loan.kind,
            "holder": loan.holder,
            "scope": loan.scope,
            "issued_at": _point_label(*loan.issued_point),
            "reborrow_from": loan.reborrow_from,
            "nll_live_points": nll_pts,
            "lexical_live_points": lex_pts,
            "nll_shortened_points": max(0, len(lex_pts) - len(nll_pts)),
        })

    liveness_report = {
        _point_label(*pt): sorted(live_in[pt])
        for pt in reachable_points
    }
    live_loans_report = {
        _point_label(*pt): [
            {
                "loan_id": lid,
                "path": loans_by_id[lid].path,
                "kind": loans_by_id[lid].kind,
                "live_origins": sorted(origins),
            }
            for lid, origins in sorted(nll_live_loans[pt].items())
        ]
        for pt in reachable_points
    }

    return {
        "ok": True,
        "action": "nll_borrow_checker_polonius",
        "nll_valid": nll_valid,
        "lexical_valid": lexical_valid,
        "nll_proves_lexical_false_positive": nll_proves_lexical_fp,
        "violation_count": len(nll_violations),
        "lexical_violation_count": len(lexical_violations),
        "violations": nll_violations,
        "lexical_violations": lexical_violations,
        "loans": loans_summary,
        "liveness_by_point": liveness_report,
        "live_loans_by_point": live_loans_report,
        "cfg_summary": {
            "entry": entry_block,
            "block_count": len(ordered_blocks),
            "reachable_points": len(reachable_points),
            "unreachable_blocks": unreachable_blocks,
            "edge_count": edge_count,
            "liveness_iterations": liveness_iters,
            "polonius_iterations": polonius_iters,
            "move_iterations": move_iters,
        },
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def nll_borrow_checker_polonius_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"blocks", "entry", "vars", "max_iters"}),
        "nll_borrow_checker_polonius",
    )
    if "blocks" not in params:
        raise OwnershipVerifierError("Missing required parameter 'blocks' for nll_borrow_checker_polonius.")
    return nll_borrow_checker_polonius(
        params["blocks"],
        entry=params.get("entry"),
        vars_decl=params.get("vars"),
        max_iters=params.get("max_iters", MAX_FIXED_POINT_ITERS),
    )


# ===========================================================================
# Subsystem 2: Path-Sensitive Symbolic C/C++ Heap Typestate Analyzer
# ===========================================================================

VALID_CPP_OPS: frozenset[str] = frozenset({
    "decl_uninit",
    "stack_alloc",
    "heap_alloc",
    "malloc",
    "calloc",
    "new",
    "addr_of",
    "alias",
    "ptr_copy",
    "move",
    "read",
    "load",
    "use",
    "write",
    "store",
    "init",
    "free",
    "delete",
    "escape",
    "store_global",
    "set_null",
    "branch",
    "goto",
    "return",
    "nop",
})


def _normalize_cpp_blocks(raw_blocks: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    block_list: list[dict[str, Any]] = []
    if isinstance(raw_blocks, Mapping):
        for bid, bbody in raw_blocks.items():
            bid_s = _assert_nonempty_str(bid, "block_id")
            if not isinstance(bbody, Mapping):
                raise OwnershipVerifierError(f"Block {bid_s!r} must be a mapping.")
            d = dict(bbody)
            d.setdefault("id", bid_s)
            block_list.append(d)
    elif isinstance(raw_blocks, (list, tuple)):
        for idx, bbody in enumerate(raw_blocks):
            if not isinstance(bbody, Mapping):
                raise OwnershipVerifierError(f"blocks[{idx}] must be a mapping.")
            block_list.append(dict(bbody))
    else:
        raise OwnershipVerifierError("Parameter 'blocks' must be a list or dict of basic blocks.")

    if not block_list:
        raise OwnershipVerifierError("C/C++ CFG must contain at least one basic block.")
    if len(block_list) > MAX_CFG_BLOCKS:
        raise OwnershipVerifierError(f"CFG exceeds MAX_CFG_BLOCKS ({MAX_CFG_BLOCKS}).")

    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    total_pts = 0
    for idx, blk in enumerate(block_list):
        bid = _assert_nonempty_str(blk.get("id"), f"blocks[{idx}].id")
        if bid in by_id:
            raise OwnershipVerifierError(f"Duplicate block id {bid!r}.")
        raw_stmts = blk.get("stmts", [])
        if not isinstance(raw_stmts, (list, tuple)):
            raise OwnershipVerifierError(f"Block {bid!r} field 'stmts' must be a list.")
        if len(raw_stmts) > MAX_STMTS_PER_BLOCK:
            raise OwnershipVerifierError(f"Block {bid!r} exceeds MAX_STMTS_PER_BLOCK.")
        stmts: list[dict[str, Any]] = []
        for s_idx, st in enumerate(raw_stmts):
            if not isinstance(st, Mapping):
                raise OwnershipVerifierError(f"Block {bid!r} stmt[{s_idx}] must be a mapping.")
            op = _assert_nonempty_str(st.get("op"), f"{bid}.stmts[{s_idx}].op")
            if op not in VALID_CPP_OPS:
                raise OwnershipVerifierError(
                    f"Unknown C/C++ IR op {op!r} at {bid}:{s_idx}. Valid ops: {sorted(VALID_CPP_OPS)}."
                )
            stmts.append(dict(st))
        total_pts += max(1, len(stmts))
        if total_pts > MAX_TOTAL_POINTS:
            raise OwnershipVerifierError(f"CFG exceeds MAX_TOTAL_POINTS ({MAX_TOTAL_POINTS}).")

        raw_succs = blk.get("succs", [])
        if not isinstance(raw_succs, (list, tuple)):
            raise OwnershipVerifierError(f"Block {bid!r} field 'succs' must be a list.")
        succs: list[dict[str, Any]] = []
        for i, item in enumerate(raw_succs):
            if isinstance(item, str):
                succs.append({"target": _assert_nonempty_str(item, f"{bid}.succs[{i}]"), "cond": None, "polarity": None})
            elif isinstance(item, Mapping):
                t = _assert_nonempty_str(item.get("target"), f"{bid}.succs[{i}].target")
                cond = item.get("cond")
                pol = item.get("polarity", True)
                if cond is not None:
                    cond = _assert_nonempty_str(cond, f"{bid}.succs[{i}].cond")
                    pol = _assert_bool(pol, f"{bid}.succs[{i}].polarity")
                succs.append({"target": t, "cond": cond, "polarity": pol if cond is not None else None})
            else:
                raise OwnershipVerifierError(f"Block {bid!r} succs[{i}] must be a string or dict.")
        norm = {"id": bid, "stmts": stmts, "succs": succs}
        by_id[bid] = norm
        ordered.append(norm)

    # Validate all targets exist
    for blk in ordered:
        for s in blk["succs"]:
            if s["target"] not in by_id:
                raise OwnershipVerifierError(f"Block {blk['id']!r} successor {s['target']!r} does not exist.")
        for s_idx, st in enumerate(blk["stmts"]):
            if st["op"] == "goto":
                t = _assert_nonempty_str(st.get("target"), f"{blk['id']}:{s_idx}.target")
                if t not in by_id:
                    raise OwnershipVerifierError(f"Unknown goto target {t!r} at {blk['id']}:{s_idx}.")
            elif st["op"] == "branch":
                if "true_target" in st or "false_target" in st:
                    for key in ("true_target", "false_target"):
                        if st.get(key) is not None:
                            t = _assert_nonempty_str(st[key], f"{blk['id']}:{s_idx}.{key}")
                            if t not in by_id:
                                raise OwnershipVerifierError(f"Unknown branch target {t!r} at {blk['id']}:{s_idx}.")
                elif "targets" in st:
                    tlist = st["targets"]
                    if not isinstance(tlist, (list, tuple)) or not tlist:
                        raise OwnershipVerifierError(f"branch at {blk['id']}:{s_idx} needs non-empty targets.")
                    for t in tlist:
                        ts = _assert_nonempty_str(t, f"{blk['id']}:{s_idx}.target")
                        if ts not in by_id:
                            raise OwnershipVerifierError(f"Unknown branch target {ts!r} at {blk['id']}:{s_idx}.")
                else:
                    raise OwnershipVerifierError(
                        f"branch at {blk['id']}:{s_idx} requires 'true_target'/'false_target' or 'targets'."
                    )
    return ordered, by_id


def _canonical_cpp_state_sig(
    vars_map: Mapping[str, tuple[str, str]],
    objs_map: Mapping[str, tuple[str, str, str]],
    path_cond: frozenset[tuple[str, bool]],
) -> tuple[Any, ...]:
    return (
        tuple(sorted(vars_map.items())),
        tuple(sorted(objs_map.items())),
        tuple(sorted(path_cond)),
    )


def _format_path_cond(path_cond: frozenset[tuple[str, bool]]) -> list[str]:
    return [f"{var} == {'true' if val else 'false'}" for var, val in sorted(path_cond)]


def _parse_cond_literal(raw_cond: str, default_polarity: bool = True) -> tuple[str, bool]:
    s = raw_cond.strip()
    pol = default_polarity
    while s.startswith("!"):
        pol = not pol
        s = s[1:].strip()
    if not s:
        raise OwnershipVerifierError(f"Empty branch condition literal: {raw_cond!r}.")
    return s, pol


def cpp_uaf_double_free_leak_analyzer(
    blocks: Any,
    *,
    entry: str | None = None,
    params_init: Sequence[str] | None = None,
    max_states: int = MAX_TOTAL_EXPLORED_STATES,
) -> dict[str, Any]:
    """Path-sensitive symbolic heap/stack typestate analyzer (`UNINIT`, `LIVE`,
    `FREED`, `MOVED`, `ESCAPED`) over C/C++ CFG IR.
    """
    max_states = _assert_int_range(max_states, 1, MAX_TOTAL_EXPLORED_STATES, "max_states")
    ordered_blocks, block_map = _normalize_cpp_blocks(blocks)
    entry_block = _assert_nonempty_str(entry, "entry") if entry is not None else ordered_blocks[0]["id"]
    if entry_block not in block_map:
        raise OwnershipVerifierError(f"Entry block {entry_block!r} not found in CFG.")

    init_vars: dict[str, tuple[str, str]] = {}
    init_objs: dict[str, tuple[str, str, str]] = {}
    if params_init is not None:
        if not isinstance(params_init, (list, tuple)):
            raise OwnershipVerifierError("Parameter 'params_init' must be a list of parameter names.")
        for idx_p, pname in enumerate(params_init):
            ps = _assert_nonempty_str(pname, f"params_init[{idx_p}]")
            init_vars[ps] = ("SCALAR_LIVE", "")

    # Worklist entries: (block_id, vars_map, objs_map, path_cond, trace_blocks)
    init_cond: frozenset[tuple[str, bool]] = frozenset()
    worklist: deque[
        tuple[str, dict[str, tuple[str, str]], dict[str, tuple[str, str, str]], frozenset[tuple[str, bool]], list[str]]
    ] = deque([(entry_block, init_vars, init_objs, init_cond, [entry_block])])

    seen_per_block: dict[str, set[tuple[Any, ...]]] = {blk["id"]: set() for blk in ordered_blocks}
    seen_per_block[entry_block].add(_canonical_cpp_state_sig(init_vars, init_objs, init_cond))

    violations: list[dict[str, Any]] = []
    seen_violation_keys: set[tuple[Any, ...]] = set()
    states_explored = 0
    exit_paths_verified = 0
    infeasible_edges_pruned = 0
    cap_hit = False

    def _record_violation(
        kind: str,
        block_id: str,
        stmt_idx: int,
        op: str,
        var: str | None,
        obj_id: str | None,
        obj_state: str | None,
        alloc_point: str | None,
        trace_blocks: list[str],
        path_cond: frozenset[tuple[str, bool]],
        detail: str,
    ) -> None:
        dedup_key = (kind, block_id, stmt_idx, var, obj_id, tuple(trace_blocks))
        if dedup_key in seen_violation_keys or len(violations) >= MAX_VIOLATIONS_REPORTED:
            return
        seen_violation_keys.add(dedup_key)
        violations.append({
            "kind": kind,
            "point": {"block": block_id, "stmt_index": stmt_idx, "op": op},
            "var": var,
            "object_id": obj_id,
            "typestate": obj_state,
            "alloc_point": alloc_point,
            "cfg_trace": list(trace_blocks),
            "path_condition": _format_path_cond(path_cond),
            "detail": detail,
        })

    def _drop_cond_var(pc: frozenset[tuple[str, bool]], var_name: str) -> frozenset[tuple[str, bool]]:
        return frozenset((k, v) for k, v in pc if k != var_name)

    while worklist:
        if states_explored >= max_states:
            cap_hit = True
            break
        bid, vmap, omap, pcond, trace = worklist.popleft()
        states_explored += 1
        blk = block_map[bid]
        stmts = blk["stmts"]

        cur_vars = dict(vmap)
        cur_objs = dict(omap)
        cur_cond = pcond
        terminated = False
        next_edges: list[tuple[str, frozenset[tuple[str, bool]]]] = []

        for s_idx, st in enumerate(stmts):
            op = st["op"]

            if op == "decl_uninit":
                var = _assert_nonempty_str(st.get("var"), f"{bid}:{s_idx}.var")
                cur_vars[var] = ("UNINIT", "")
                cur_cond = _drop_cond_var(cur_cond, var)

            elif op == "stack_alloc":
                var = _assert_nonempty_str(st.get("var"), f"{bid}:{s_idx}.var")
                is_init = _assert_bool(st.get("initialized", True), f"{bid}:{s_idx}.initialized")
                oid = _assert_nonempty_str(st["obj_id"], f"{bid}:{s_idx}.obj_id") if st.get("obj_id") else f"stack_{var}_{bid}_{s_idx}"
                cur_objs[oid] = ("stack", "LIVE" if is_init else "UNINIT", _point_label(bid, s_idx))
                cur_vars[var] = ("STACK_OBJ", oid)
                cur_cond = _drop_cond_var(cur_cond, var)

            elif op in ("heap_alloc", "malloc", "calloc", "new"):
                dst = _assert_nonempty_str(st.get("dst", st.get("var")), f"{bid}:{s_idx}.dst")
                default_init = True if op in ("heap_alloc", "calloc", "new", "malloc") else True
                is_init = _assert_bool(st.get("initialized", default_init), f"{bid}:{s_idx}.initialized")
                base_oid = (
                    _assert_nonempty_str(st["alloc_id"], f"{bid}:{s_idx}.alloc_id")
                    if st.get("alloc_id")
                    else f"heap_{bid}_{s_idx}"
                )
                # Loop-safe heap object ID: if base_oid already LIVE and unreferenced, flag leak!
                if base_oid in cur_objs and cur_objs[base_oid][1] in ("LIVE", "UNINIT"):
                    referenced = any(ref == base_oid and kind == "PTR" for kind, ref in cur_vars.values())
                    if not referenced or cur_vars.get(dst) == ("PTR", base_oid):
                        _record_violation(
                            "MEMORY_LEAK",
                            bid,
                            s_idx,
                            op,
                            dst,
                            base_oid,
                            cur_objs[base_oid][1],
                            cur_objs[base_oid][2],
                            trace,
                            cur_cond,
                            f"Re-allocation at {_point_label(bid, s_idx)} overwrites/leaks live heap object '{base_oid}'.",
                        )
                cur_objs[base_oid] = ("heap", "LIVE" if is_init else "UNINIT", _point_label(bid, s_idx))
                cur_vars[dst] = ("PTR", base_oid)
                cur_cond = _drop_cond_var(cur_cond, dst)

            elif op == "set_null":
                var = _assert_nonempty_str(st.get("var", st.get("dst")), f"{bid}:{s_idx}.var")
                cur_vars[var] = ("NULL", "")
                cur_cond = _drop_cond_var(cur_cond, var)

            elif op == "addr_of":
                dst = _assert_nonempty_str(st.get("dst"), f"{bid}:{s_idx}.dst")
                src = _assert_nonempty_str(st.get("src"), f"{bid}:{s_idx}.src")
                src_entry = cur_vars.get(src)
                if src_entry is None:
                    # Implicit stack local declaration for &local
                    oid = f"stack_{src}"
                    cur_objs[oid] = ("stack", "LIVE", _point_label(bid, s_idx))
                    cur_vars[src] = ("STACK_OBJ", oid)
                    cur_vars[dst] = ("PTR", oid)
                elif src_entry[0] == "STACK_OBJ":
                    cur_vars[dst] = ("PTR", src_entry[1])
                elif src_entry[0] in ("SCALAR_LIVE", "UNINIT"):
                    oid = f"stack_{src}"
                    cur_objs[oid] = ("stack", "LIVE" if src_entry[0] == "SCALAR_LIVE" else "UNINIT", _point_label(bid, s_idx))
                    cur_vars[src] = ("STACK_OBJ", oid)
                    cur_vars[dst] = ("PTR", oid)
                else:
                    # Address of pointer variable itself (stack slot)
                    oid = f"stack_slot_{src}"
                    cur_objs[oid] = ("stack", "LIVE", _point_label(bid, s_idx))
                    cur_vars[dst] = ("PTR", oid)
                cur_cond = _drop_cond_var(cur_cond, dst)

            elif op in ("alias", "ptr_copy"):
                dst = _assert_nonempty_str(st.get("dst"), f"{bid}:{s_idx}.dst")
                src = _assert_nonempty_str(st.get("src"), f"{bid}:{s_idx}.src")
                src_entry = cur_vars.get(src)
                if src_entry is None or src_entry[0] == "UNINIT":
                    _record_violation(
                        "UNINITIALIZED_READ",
                        bid,
                        s_idx,
                        op,
                        src,
                        None,
                        "UNINIT",
                        None,
                        trace,
                        cur_cond,
                        f"Copying uninitialized pointer/variable '{src}' at {_point_label(bid, s_idx)}.",
                    )
                    cur_vars[dst] = ("UNINIT", "")
                elif src_entry[0] == "MOVED":
                    _record_violation(
                        "USE_AFTER_MOVE",
                        bid,
                        s_idx,
                        op,
                        src,
                        src_entry[1] or None,
                        "MOVED",
                        None,
                        trace,
                        cur_cond,
                        f"Copying moved-from variable '{src}' at {_point_label(bid, s_idx)}.",
                    )
                    cur_vars[dst] = ("MOVED", src_entry[1])
                else:
                    cur_vars[dst] = src_entry
                cur_cond = _drop_cond_var(cur_cond, dst)

            elif op == "move":
                dst = _assert_nonempty_str(st.get("dst"), f"{bid}:{s_idx}.dst")
                src = _assert_nonempty_str(st.get("src"), f"{bid}:{s_idx}.src")
                src_entry = cur_vars.get(src)
                if src_entry is None or src_entry[0] == "UNINIT":
                    _record_violation(
                        "UNINITIALIZED_READ",
                        bid,
                        s_idx,
                        op,
                        src,
                        None,
                        "UNINIT",
                        None,
                        trace,
                        cur_cond,
                        f"Moving from uninitialized variable '{src}' at {_point_label(bid, s_idx)}.",
                    )
                    cur_vars[dst] = ("UNINIT", "")
                elif src_entry[0] == "MOVED":
                    _record_violation(
                        "USE_AFTER_MOVE",
                        bid,
                        s_idx,
                        op,
                        src,
                        src_entry[1] or None,
                        "MOVED",
                        None,
                        trace,
                        cur_cond,
                        f"Moving from already-moved variable '{src}' at {_point_label(bid, s_idx)}.",
                    )
                    cur_vars[dst] = ("MOVED", src_entry[1])
                else:
                    cur_vars[dst] = src_entry
                    cur_vars[src] = ("MOVED", src_entry[1])
                cur_cond = _drop_cond_var(cur_cond, dst)

            elif op in ("read", "load", "use"):
                var = _assert_nonempty_str(st.get("var", st.get("src")), f"{bid}:{s_idx}.var")
                entry_v = cur_vars.get(var)
                if entry_v is None or entry_v[0] == "UNINIT":
                    _record_violation(
                        "UNINITIALIZED_READ",
                        bid,
                        s_idx,
                        op,
                        var,
                        None,
                        "UNINIT",
                        None,
                        trace,
                        cur_cond,
                        f"Reading uninitialized variable '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] == "MOVED":
                    _record_violation(
                        "USE_AFTER_MOVE",
                        bid,
                        s_idx,
                        op,
                        var,
                        entry_v[1] or None,
                        "MOVED",
                        None,
                        trace,
                        cur_cond,
                        f"Dereferencing/reading moved-from handle '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] == "NULL":
                    _record_violation(
                        "NULL_DEREFERENCE",
                        bid,
                        s_idx,
                        op,
                        var,
                        None,
                        "NULL",
                        None,
                        trace,
                        cur_cond,
                        f"Dereferencing null pointer '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] in ("PTR", "STACK_OBJ"):
                    oid = entry_v[1]
                    storage, ostate, apoint = cur_objs[oid]
                    if ostate == "FREED":
                        _record_violation(
                            "USE_AFTER_FREE",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            "FREED",
                            apoint,
                            trace,
                            cur_cond,
                            f"Use-after-free on '{var}' (object '{oid}' allocated at {apoint}) at {_point_label(bid, s_idx)}.",
                        )
                    elif ostate == "UNINIT":
                        _record_violation(
                            "UNINITIALIZED_READ",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            "UNINIT",
                            apoint,
                            trace,
                            cur_cond,
                            f"Reading uninitialized {storage} object '{oid}' via '{var}' at {_point_label(bid, s_idx)}.",
                        )

            elif op in ("write", "store", "init"):
                var = _assert_nonempty_str(st.get("var", st.get("dst")), f"{bid}:{s_idx}.var")
                deref = _assert_bool(st.get("deref", False), f"{bid}:{s_idx}.deref")
                entry_v = cur_vars.get(var)
                if entry_v is None or entry_v[0] == "UNINIT":
                    if deref:
                        _record_violation(
                            "UNINITIALIZED_READ",
                            bid,
                            s_idx,
                            op,
                            var,
                            None,
                            "UNINIT",
                            None,
                            trace,
                            cur_cond,
                            f"Dereferencing uninitialized pointer '{var}' for write at {_point_label(bid, s_idx)}.",
                        )
                    else:
                        cur_vars[var] = ("SCALAR_LIVE", "")
                        cur_cond = _drop_cond_var(cur_cond, var)
                elif entry_v[0] == "MOVED":
                    _record_violation(
                        "USE_AFTER_MOVE",
                        bid,
                        s_idx,
                        op,
                        var,
                        entry_v[1] or None,
                        "MOVED",
                        None,
                        trace,
                        cur_cond,
                        f"Writing through moved-from handle '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] == "NULL":
                    _record_violation(
                        "NULL_DEREFERENCE",
                        bid,
                        s_idx,
                        op,
                        var,
                        None,
                        "NULL",
                        None,
                        trace,
                        cur_cond,
                        f"Writing through null pointer '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] in ("PTR", "STACK_OBJ"):
                    oid = entry_v[1]
                    storage, ostate, apoint = cur_objs[oid]
                    if ostate == "FREED":
                        _record_violation(
                            "USE_AFTER_FREE",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            "FREED",
                            apoint,
                            trace,
                            cur_cond,
                            f"Write use-after-free on '{var}' (object '{oid}' allocated at {apoint}) at {_point_label(bid, s_idx)}.",
                        )
                    elif ostate == "UNINIT":
                        cur_objs[oid] = (storage, "LIVE", apoint)
                else:
                    cur_cond = _drop_cond_var(cur_cond, var)

            elif op in ("free", "delete"):
                var = _assert_nonempty_str(st.get("var", st.get("src")), f"{bid}:{s_idx}.var")
                entry_v = cur_vars.get(var)
                if entry_v is None or entry_v[0] == "UNINIT":
                    _record_violation(
                        "FREE_OF_UNINITIALIZED",
                        bid,
                        s_idx,
                        op,
                        var,
                        None,
                        "UNINIT",
                        None,
                        trace,
                        cur_cond,
                        f"Freeing uninitialized pointer '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] in ("MOVED", "NULL"):
                    # In C++, delete nullptr / destroying moved-from unique_ptr is a safe no-op
                    pass
                elif entry_v[0] == "SCALAR_LIVE":
                    _record_violation(
                        "FREE_OF_NON_HEAP",
                        bid,
                        s_idx,
                        op,
                        var,
                        None,
                        "SCALAR_LIVE",
                        None,
                        trace,
                        cur_cond,
                        f"Freeing non-heap scalar '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] in ("PTR", "STACK_OBJ"):
                    oid = entry_v[1]
                    storage, ostate, apoint = cur_objs[oid]
                    if storage == "stack":
                        _record_violation(
                            "FREE_OF_STACK_MEMORY",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            ostate,
                            apoint,
                            trace,
                            cur_cond,
                            f"Attempting to free stack-allocated object '{oid}' via '{var}' at {_point_label(bid, s_idx)}.",
                        )
                    elif ostate == "FREED":
                        _record_violation(
                            "DOUBLE_FREE",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            "FREED",
                            apoint,
                            trace,
                            cur_cond,
                            f"Double-free on '{var}' (heap object '{oid}' allocated at {apoint}) at {_point_label(bid, s_idx)}.",
                        )
                    else:
                        cur_objs[oid] = (storage, "FREED", apoint)

            elif op in ("escape", "store_global"):
                var = _assert_nonempty_str(st.get("var", st.get("src")), f"{bid}:{s_idx}.var")
                entry_v = cur_vars.get(var)
                if entry_v is None or entry_v[0] == "UNINIT":
                    _record_violation(
                        "UNINITIALIZED_READ",
                        bid,
                        s_idx,
                        op,
                        var,
                        None,
                        "UNINIT",
                        None,
                        trace,
                        cur_cond,
                        f"Escaping uninitialized variable '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] == "MOVED":
                    _record_violation(
                        "USE_AFTER_MOVE",
                        bid,
                        s_idx,
                        op,
                        var,
                        entry_v[1] or None,
                        "MOVED",
                        None,
                        trace,
                        cur_cond,
                        f"Escaping moved-from variable '{var}' at {_point_label(bid, s_idx)}.",
                    )
                elif entry_v[0] in ("PTR", "STACK_OBJ"):
                    oid = entry_v[1]
                    storage, ostate, apoint = cur_objs[oid]
                    if storage == "stack":
                        _record_violation(
                            "DANGLING_POINTER_RETURN",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            ostate,
                            apoint,
                            trace,
                            cur_cond,
                            f"Escaping address of stack-local '{oid}' via '{var}' at {_point_label(bid, s_idx)}.",
                        )
                    elif ostate == "FREED":
                        _record_violation(
                            "USE_AFTER_FREE",
                            bid,
                            s_idx,
                            op,
                            var,
                            oid,
                            "FREED",
                            apoint,
                            trace,
                            cur_cond,
                            f"Escaping freed pointer '{var}' (object '{oid}') at {_point_label(bid, s_idx)}.",
                        )
                    else:
                        cur_objs[oid] = (storage, "ESCAPED", apoint)

            elif op == "return":
                if st.get("var") is not None:
                    rv = _assert_nonempty_str(st["var"], f"{bid}:{s_idx}.var")
                    entry_v = cur_vars.get(rv)
                    if entry_v is None or entry_v[0] == "UNINIT":
                        _record_violation(
                            "UNINITIALIZED_READ",
                            bid,
                            s_idx,
                            op,
                            rv,
                            None,
                            "UNINIT",
                            None,
                            trace,
                            cur_cond,
                            f"Returning uninitialized variable '{rv}' at {_point_label(bid, s_idx)}.",
                        )
                    elif entry_v[0] == "MOVED":
                        _record_violation(
                            "USE_AFTER_MOVE",
                            bid,
                            s_idx,
                            op,
                            rv,
                            entry_v[1] or None,
                            "MOVED",
                            None,
                            trace,
                            cur_cond,
                            f"Returning moved-from variable '{rv}' at {_point_label(bid, s_idx)}.",
                        )
                    elif entry_v[0] == "PTR":
                        oid = entry_v[1]
                        storage, ostate, apoint = cur_objs[oid]
                        if storage == "stack":
                            _record_violation(
                                "DANGLING_POINTER_RETURN",
                                bid,
                                s_idx,
                                op,
                                rv,
                                oid,
                                ostate,
                                apoint,
                                trace,
                                cur_cond,
                                (
                                    f"Dangling pointer return: '{rv}' points to stack-local '{oid}' "
                                    f"(allocated at {apoint}) at {_point_label(bid, s_idx)}."
                                ),
                            )
                        elif ostate == "FREED":
                            _record_violation(
                                "USE_AFTER_FREE",
                                bid,
                                s_idx,
                                op,
                                rv,
                                oid,
                                "FREED",
                                apoint,
                                trace,
                                cur_cond,
                                f"Returning freed pointer '{rv}' (object '{oid}') at {_point_label(bid, s_idx)}.",
                            )
                        else:
                            cur_objs[oid] = (storage, "ESCAPED", apoint)
                    elif entry_v[0] == "STACK_OBJ":
                        # Returning a stack object by value is valid (only check not UNINIT!)
                        oid = entry_v[1]
                        _, ostate, apoint = cur_objs[oid]
                        if ostate == "UNINIT":
                            _record_violation(
                                "UNINITIALIZED_READ",
                                bid,
                                s_idx,
                                op,
                                rv,
                                oid,
                                "UNINIT",
                                apoint,
                                trace,
                                cur_cond,
                                f"Returning uninitialized stack local '{rv}' at {_point_label(bid, s_idx)}.",
                            )

                # Exit-path memory leak audit
                exit_paths_verified += 1
                for oid, (storage, ostate, apoint) in sorted(cur_objs.items()):
                    if storage == "heap" and ostate in ("LIVE", "UNINIT"):
                        _record_violation(
                            "MEMORY_LEAK",
                            bid,
                            s_idx,
                            op,
                            None,
                            oid,
                            ostate,
                            apoint,
                            trace,
                            cur_cond,
                            (
                                f"Memory leak on exit at {_point_label(bid, s_idx)}: heap object '{oid}' "
                                f"(allocated at {apoint}, state={ostate}) neither freed nor escaped."
                            ),
                        )
                terminated = True
                break

            elif op == "goto":
                target = str(st["target"]).strip()
                next_edges.append((target, cur_cond))
                terminated = True
                break

            elif op == "branch":
                cond_raw = st.get("cond")
                if "true_target" in st or "false_target" in st:
                    t_tgt = st.get("true_target")
                    f_tgt = st.get("false_target")
                    if cond_raw is not None:
                        cvar, cpol = _parse_cond_literal(str(cond_raw), True)
                        if t_tgt is not None:
                            if (cvar, not cpol) in cur_cond:
                                infeasible_edges_pruned += 1
                            else:
                                next_edges.append((str(t_tgt).strip(), cur_cond | {(cvar, cpol)}))
                        if f_tgt is not None:
                            if (cvar, cpol) in cur_cond:
                                infeasible_edges_pruned += 1
                            else:
                                next_edges.append((str(f_tgt).strip(), cur_cond | {(cvar, not cpol)}))
                    else:
                        if t_tgt is not None:
                            next_edges.append((str(t_tgt).strip(), cur_cond))
                        if f_tgt is not None:
                            next_edges.append((str(f_tgt).strip(), cur_cond))
                else:
                    targets = [str(t).strip() for t in st["targets"]]
                    if cond_raw is not None and len(targets) == 2:
                        cvar, cpol = _parse_cond_literal(str(cond_raw), True)
                        if (cvar, not cpol) in cur_cond:
                            infeasible_edges_pruned += 1
                        else:
                            next_edges.append((targets[0], cur_cond | {(cvar, cpol)}))
                        if (cvar, cpol) in cur_cond:
                            infeasible_edges_pruned += 1
                        else:
                            next_edges.append((targets[1], cur_cond | {(cvar, not cpol)}))
                    else:
                        for t in targets:
                            next_edges.append((t, cur_cond))
                terminated = True
                break

        if not terminated:
            if not blk["succs"]:
                # Implicit function exit at block with no successors
                exit_paths_verified += 1
                for oid, (storage, ostate, apoint) in sorted(cur_objs.items()):
                    if storage == "heap" and ostate in ("LIVE", "UNINIT"):
                        _record_violation(
                            "MEMORY_LEAK",
                            bid,
                            max(0, len(stmts) - 1),
                            "implicit_exit",
                            None,
                            oid,
                            ostate,
                            apoint,
                            trace,
                            cur_cond,
                            (
                                f"Memory leak on implicit exit from block '{bid}': heap object '{oid}' "
                                f"(allocated at {apoint}, state={ostate}) neither freed nor escaped."
                            ),
                        )
            else:
                for edge in blk["succs"]:
                    tgt = edge["target"]
                    if edge["cond"] is not None:
                        cvar, cpol = _parse_cond_literal(edge["cond"], bool(edge["polarity"]))
                        if (cvar, not cpol) in cur_cond:
                            infeasible_edges_pruned += 1
                            continue
                        next_edges.append((tgt, cur_cond | {(cvar, cpol)}))
                    else:
                        next_edges.append((tgt, cur_cond))

        for nxt_bid, nxt_cond in next_edges:
            if len(trace) >= MAX_PATH_DEPTH:
                continue
            sig = _canonical_cpp_state_sig(cur_vars, cur_objs, nxt_cond)
            if sig in seen_per_block[nxt_bid]:
                continue
            if len(seen_per_block[nxt_bid]) >= MAX_SYMBOLIC_STATES_PER_BLOCK:
                cap_hit = True
                continue
            seen_per_block[nxt_bid].add(sig)
            worklist.append((nxt_bid, dict(cur_vars), dict(cur_objs), nxt_cond, trace + [nxt_bid]))

    by_kind: dict[str, int] = {}
    for v in violations:
        by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1

    return {
        "ok": True,
        "action": "cpp_uaf_double_free_leak_analyzer",
        "memory_safe": len(violations) == 0 and not cap_hit,
        "violation_count": len(violations),
        "violations_by_kind": by_kind,
        "violations": violations,
        "analysis_summary": {
            "entry": entry_block,
            "block_count": len(ordered_blocks),
            "states_explored": states_explored,
            "exit_paths_verified": exit_paths_verified,
            "infeasible_edges_pruned": infeasible_edges_pruned,
            "state_cap_hit": cap_hit,
        },
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def cpp_uaf_double_free_leak_analyzer_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"blocks", "entry", "params_init", "max_states"}),
        "cpp_uaf_double_free_leak_analyzer",
    )
    if "blocks" not in params:
        raise OwnershipVerifierError("Missing required parameter 'blocks' for cpp_uaf_double_free_leak_analyzer.")
    return cpp_uaf_double_free_leak_analyzer(
        params["blocks"],
        entry=params.get("entry"),
        params_init=params.get("params_init"),
        max_states=params.get("max_states", MAX_TOTAL_EXPLORED_STATES),
    )


# ===========================================================================
# Subsystem 3: Andersen Inclusion-Based Subset Points-To & `noalias` Oracle
# ===========================================================================

VALID_ANDERSEN_OPS: frozenset[str] = frozenset({
    "addr_of",
    "alloc",
    "copy",
    "load",
    "store",
    "gep",
    "field_addr",
    "field_load",
    "field_store",
})


def _extract_field_opt(st: Mapping[str, Any], ctx: str) -> str | None:
    if "field" in st and st["field"] is not None:
        if isinstance(st["field"], int) and not isinstance(st["field"], bool):
            return str(st["field"])
        return _assert_nonempty_str(st["field"], f"{ctx}.field")
    if "offset" in st and st["offset"] is not None:
        if isinstance(st["offset"], int) and not isinstance(st["offset"], bool):
            return str(st["offset"])
        return _assert_nonempty_str(st["offset"], f"{ctx}.offset")
    return None


def aliasing_and_points_to_andersen(
    constraints: Sequence[Mapping[str, Any]],
    *,
    queries: Sequence[Any] | None = None,
    restrict_groups: Sequence[Sequence[str]] | None = None,
    max_iters: int = MAX_ANDERSEN_ITERS,
) -> dict[str, Any]:
    """Exact Andersen inclusion-based subset points-to analysis solving
    `pts(p) >= pts(q)` with field sensitivity, independent fixed-point
    verification, derivation provenance chains, and `restrict`/`noalias`
    SIMD vectorization legality certification.
    """
    max_iters = _assert_int_range(max_iters, 1, MAX_ANDERSEN_ITERS, "max_iters")
    if not isinstance(constraints, (list, tuple)):
        raise OwnershipVerifierError("Parameter 'constraints' must be a list of constraint dicts.")
    if len(constraints) > MAX_ANDERSEN_CONSTRAINTS:
        raise OwnershipVerifierError(
            f"Constraints exceed MAX_ANDERSEN_CONSTRAINTS ({len(constraints)} > {MAX_ANDERSEN_CONSTRAINTS})."
        )

    norm_constraints: list[dict[str, Any]] = []
    declared_vars: set[str] = set()

    for idx, raw_c in enumerate(constraints):
        if not isinstance(raw_c, Mapping):
            raise OwnershipVerifierError(f"constraints[{idx}] must be a mapping.")
        op = _assert_nonempty_str(raw_c.get("op"), f"constraints[{idx}].op")
        if op not in VALID_ANDERSEN_OPS:
            raise OwnershipVerifierError(
                f"Unknown Andersen constraint op {op!r} at index {idx}. Valid ops: {sorted(VALID_ANDERSEN_OPS)}."
            )
        dst = _assert_nonempty_str(raw_c.get("dst"), f"constraints[{idx}].dst")
        src_val = raw_c.get("src", raw_c.get("obj"))
        src = _assert_nonempty_str(src_val, f"constraints[{idx}].src")
        field = _extract_field_opt(raw_c, f"constraints[{idx}]")
        if op in ("gep", "field_addr", "field_load", "field_store") and field is None:
            raise OwnershipVerifierError(f"Constraint op {op!r} at index {idx} requires 'field' or 'offset'.")
        norm_c = {"index": idx, "op": op, "dst": dst, "src": src, "field": field}
        norm_constraints.append(norm_c)
        declared_vars.add(dst)
        if op not in ("addr_of", "alloc"):
            declared_vars.add(src)

    pts: dict[str, set[str]] = {v: set() for v in declared_vars}
    # provenance[(var, target)] = (reason_str, parent_pair_or_None)
    provenance: dict[tuple[str, str], tuple[str, tuple[str, str] | None]] = {}
    # Explicit subset edges: src_node -> dict[dst_node -> reason_str]
    edges: dict[str, dict[str, str]] = {}

    def _add_pts(var: str, target: str, reason: str, parent: tuple[str, str] | None) -> bool:
        s = pts.setdefault(var, set())
        if target in s:
            return False
        if len(pts) > MAX_VARS * 8:
            raise OwnershipVerifierError("Andersen abstract location graph exceeded node safety cap.")
        s.add(target)
        provenance[(var, target)] = (reason, parent)
        return True

    def _add_edge(src_node: str, dst_node: str, reason: str) -> bool:
        em = edges.setdefault(src_node, {})
        if dst_node in em:
            return False
        em[dst_node] = reason
        return True

    # Seed base addr_of / alloc and static copy constraints
    for c in norm_constraints:
        op = c["op"]
        dst = c["dst"]
        src = c["src"]
        field = c["field"]
        idx = c["index"]
        if op in ("addr_of", "alloc"):
            target = _join_field(src, field)
            _add_pts(dst, target, f"c{idx}: {dst} = &{target}", None)
        elif op == "copy":
            _add_edge(src, dst, f"c{idx}: {dst} = {src}")

    # Fixed-point chaotic iteration
    iters = 0
    changed = True
    while changed:
        iters += 1
        if iters > max_iters:
            raise OwnershipVerifierError(f"Andersen fixed point exceeded max_iters ({max_iters}).")
        changed = False

        # 1. Propagate along all current inclusion edges
        for src_node in sorted(edges.keys()):
            src_pts = sorted(pts.get(src_node, ()))
            if not src_pts:
                continue
            for dst_node, reason in sorted(edges[src_node].items()):
                for tgt in src_pts:
                    if _add_pts(dst_node, tgt, reason, (src_node, tgt)):
                        changed = True

        # 2. Apply complex constraints (gep, load, store, field_load, field_store)
        for c in norm_constraints:
            op = c["op"]
            dst = c["dst"]
            src = c["src"]
            field = c["field"]
            idx = c["index"]

            if op in ("gep", "field_addr"):
                for base_obj in sorted(pts.get(src, ())):
                    gep_target = _join_field(base_obj, field)
                    if _add_pts(
                        dst,
                        gep_target,
                        f"c{idx}: {dst} = &({src}->{field}) via {base_obj}",
                        (src, base_obj),
                    ):
                        changed = True

            elif op in ("load", "field_load"):
                for base_obj in sorted(pts.get(src, ())):
                    cell = _join_field(base_obj, field)
                    reason = f"c{idx}: {dst} = *{src}{('.' + field) if field else ''} via {cell}"
                    if _add_edge(cell, dst, reason):
                        changed = True
                    for tgt in sorted(pts.get(cell, ())):
                        if _add_pts(dst, tgt, reason, (cell, tgt)):
                            changed = True

            elif op in ("store", "field_store"):
                for base_obj in sorted(pts.get(dst, ())):
                    cell = _join_field(base_obj, field)
                    reason = f"c{idx}: *{dst}{('.' + field) if field else ''} = {src} via {cell}"
                    if _add_edge(src, cell, reason):
                        changed = True
                    for tgt in sorted(pts.get(src, ())):
                        if _add_pts(cell, tgt, reason, (src, tgt)):
                            changed = True

    # Independent zero-trust verification of ALL Andersen subset invariants
    verification_failures: list[str] = []
    for c in norm_constraints:
        op = c["op"]
        dst = c["dst"]
        src = c["src"]
        field = c["field"]
        idx = c["index"]
        if op in ("addr_of", "alloc"):
            target = _join_field(src, field)
            if target not in pts.get(dst, set()):
                verification_failures.append(f"c{idx}: missing {target} in pts({dst})")
        elif op == "copy":
            if not pts.get(src, set()).issubset(pts.get(dst, set())):
                verification_failures.append(f"c{idx}: pts({src}) not subset of pts({dst})")
        elif op in ("gep", "field_addr"):
            for base_obj in pts.get(src, set()):
                gep_target = _join_field(base_obj, field)
                if gep_target not in pts.get(dst, set()):
                    verification_failures.append(f"c{idx}: missing gep {gep_target} in pts({dst})")
        elif op in ("load", "field_load"):
            for base_obj in pts.get(src, set()):
                cell = _join_field(base_obj, field)
                if not pts.get(cell, set()).issubset(pts.get(dst, set())):
                    verification_failures.append(f"c{idx}: pts({cell}) not subset of pts({dst})")
        elif op in ("store", "field_store"):
            for base_obj in pts.get(dst, set()):
                cell = _join_field(base_obj, field)
                if not pts.get(src, set()).issubset(pts.get(cell, set())):
                    verification_failures.append(f"c{idx}: pts({src}) not subset of pts({cell})")

    def _reconstruct_derivation(var: str, target: str) -> list[str]:
        chain: list[str] = []
        seen: set[tuple[str, str]] = set()
        cur: tuple[str, str] | None = (var, target)
        while cur is not None and cur not in seen and len(chain) < 64:
            seen.add(cur)
            entry = provenance.get(cur)
            if entry is None:
                break
            reason, parent = entry
            chain.append(reason)
            cur = parent
        chain.reverse()
        return chain

    def _pair_alias_witness(p: str, q: str) -> dict[str, Any]:
        pts_p = sorted(pts.get(p, set()))
        pts_q = sorted(pts.get(q, set()))
        overlapping_pairs: list[dict[str, Any]] = []
        for op_a in pts_p:
            for op_b in pts_q:
                if _paths_overlap(op_a, op_b):
                    overlapping_pairs.append({
                        "target_p": op_a,
                        "target_q": op_b,
                        "derivation_p": _reconstruct_derivation(p, op_a),
                        "derivation_q": _reconstruct_derivation(q, op_b),
                    })
        may_alias = len(overlapping_pairs) > 0
        return {
            "p": p,
            "q": q,
            "relation": "MAY_ALIAS" if may_alias else "MUST_NOT_ALIAS",
            "may_alias": may_alias,
            "noalias_legal": not may_alias,
            "simd_vectorize_safe": not may_alias,
            "pts_p": pts_p,
            "pts_q": pts_q,
            "overlap_witnesses": overlapping_pairs,
        }

    # Evaluate alias queries
    query_results: list[dict[str, Any]] = []
    if queries is not None:
        if not isinstance(queries, (list, tuple)):
            raise OwnershipVerifierError("Parameter 'queries' must be a list.")
        if len(queries) > MAX_ALIAS_QUERIES:
            raise OwnershipVerifierError(f"Alias queries exceed MAX_ALIAS_QUERIES ({MAX_ALIAS_QUERIES}).")
        for q_idx, raw_q in enumerate(queries):
            if isinstance(raw_q, (list, tuple)) and len(raw_q) == 2:
                p = _assert_nonempty_str(raw_q[0], f"queries[{q_idx}][0]")
                q = _assert_nonempty_str(raw_q[1], f"queries[{q_idx}][1]")
            elif isinstance(raw_q, Mapping):
                p = _assert_nonempty_str(raw_q.get("p"), f"queries[{q_idx}].p")
                q = _assert_nonempty_str(raw_q.get("q"), f"queries[{q_idx}].q")
            else:
                raise OwnershipVerifierError(f"queries[{q_idx}] must be [p, q] or {{'p': ..., 'q': ...}}.")
            query_results.append(_pair_alias_witness(p, q))

    # Evaluate restrict / noalias pointer groups (e.g. C `restrict` / LLVM `noalias` kernel args)
    restrict_reports: list[dict[str, Any]] = []
    all_restrict_legal = True
    if restrict_groups is not None:
        if not isinstance(restrict_groups, (list, tuple)):
            raise OwnershipVerifierError("Parameter 'restrict_groups' must be a list of pointer lists.")
        for g_idx, grp in enumerate(restrict_groups):
            if not isinstance(grp, (list, tuple)) or len(grp) < 2:
                raise OwnershipVerifierError(f"restrict_groups[{g_idx}] must be a list of >= 2 pointer names.")
            ptrs = [_assert_nonempty_str(x, f"restrict_groups[{g_idx}][{i}]") for i, x in enumerate(grp)]
            conflicts: list[dict[str, Any]] = []
            for i in range(len(ptrs)):
                for j in range(i + 1, len(ptrs)):
                    w = _pair_alias_witness(ptrs[i], ptrs[j])
                    if w["may_alias"]:
                        conflicts.append(w)
            g_legal = len(conflicts) == 0
            if not g_legal:
                all_restrict_legal = False
            restrict_reports.append({
                "group_index": g_idx,
                "pointers": ptrs,
                "noalias_legal": g_legal,
                "simd_vectorize_safe": g_legal,
                "conflicting_pairs": conflicts,
            })

    # Compute dense boolean alias matrix over declared variables using NumPy
    matrix_vars = sorted(declared_vars)
    n_vars = len(matrix_vars)
    alias_mat = np.zeros((n_vars, n_vars), dtype=np.int8)
    for i in range(n_vars):
        pi = pts.get(matrix_vars[i], set())
        for j in range(i, n_vars):
            pj = pts.get(matrix_vars[j], set())
            if any(_paths_overlap(a, b) for a in pi for b in pj):
                alias_mat[i, j] = 1
                alias_mat[j, i] = 1

    points_to_sets = {k: sorted(v) for k, v in sorted(pts.items()) if v or k in declared_vars}

    return {
        "ok": True,
        "action": "aliasing_and_points_to_andersen",
        "fixed_point_verified": len(verification_failures) == 0,
        "verification_failures": verification_failures,
        "iterations": iters,
        "constraint_count": len(norm_constraints),
        "points_to_sets": points_to_sets,
        "query_results": query_results,
        "restrict_groups": restrict_reports,
        "all_restrict_groups_legal": all_restrict_legal,
        "alias_matrix_vars": matrix_vars,
        "alias_matrix": alias_mat.tolist(),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def aliasing_and_points_to_andersen_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"constraints", "queries", "restrict_groups", "max_iters"}),
        "aliasing_and_points_to_andersen",
    )
    if "constraints" not in params:
        raise OwnershipVerifierError("Missing required parameter 'constraints' for aliasing_and_points_to_andersen.")
    return aliasing_and_points_to_andersen(
        params["constraints"],
        queries=params.get("queries"),
        restrict_groups=params.get("restrict_groups"),
        max_iters=params.get("max_iters", MAX_ANDERSEN_ITERS),
    )


# ===========================================================================
# Subsystem 4: Rust Send/Sync Trait Closure & Lockset Cross-Thread Race Checker
# ===========================================================================

RUST_PRIMITIVE_SEND_SYNC: frozenset[str] = frozenset({
    "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize",
    "f32", "f64", "bool", "char", "()", "unit", "str", "String",
    "AtomicBool", "AtomicI8", "AtomicI16", "AtomicI32", "AtomicI64", "AtomicIsize",
    "AtomicU8", "AtomicU16", "AtomicU32", "AtomicU64", "AtomicUsize",
    "Duration", "Instant", "PathBuf", "File",
})

RUST_TRANSPARENT_WRAPPERS: frozenset[str] = frozenset({
    "Box", "Vec", "Option", "Result", "Tuple", "Array", "Slice",
    "PhantomData", "Pin", "ManuallyDrop", "HashMap", "BTreeMap", "VecDeque",
})


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    depth_angle = 0
    depth_paren = 0
    depth_brack = 0
    start = 0
    for idx, ch in enumerate(s):
        if ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "," and depth_angle == 0 and depth_paren == 0 and depth_brack == 0:
            part = s[start:idx].strip()
            if part:
                parts.append(part)
            start = idx + 1
    if depth_angle != 0 or depth_paren != 0 or depth_brack != 0:
        raise OwnershipVerifierError(f"Unbalanced brackets in Rust type expression: {s!r}.")
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_rust_type_expr(raw: Any, depth: int = 0) -> dict[str, Any]:
    """Parse either a Rust type string (e.g. `Arc<Mutex<Vec<i32>>>`) or structured
    type AST dict into canonical AST form.
    """
    if depth > MAX_TYPE_DEPTH:
        raise OwnershipVerifierError(f"Type expression exceeds MAX_TYPE_DEPTH ({MAX_TYPE_DEPTH}).")
    if isinstance(raw, Mapping):
        kind = _assert_nonempty_str(raw.get("kind", raw.get("type")), "type.kind")
        if kind in ("struct", "enum"):
            name = _assert_nonempty_str(raw.get("name", kind), "type.name")
            raw_fields = raw.get("fields", {})
            if not isinstance(raw_fields, Mapping):
                raise OwnershipVerifierError(f"Composite type {name!r} 'fields' must be a mapping.")
            fields = {
                _assert_nonempty_str(fn, f"{name}.field"): _parse_rust_type_expr(ft, depth + 1)
                for fn, ft in raw_fields.items()
            }
            return {
                "kind": kind,
                "name": name,
                "fields": fields,
                "unsafe_send": bool(raw["unsafe_send"]) if "unsafe_send" in raw else None,
                "unsafe_sync": bool(raw["unsafe_sync"]) if "unsafe_sync" in raw else None,
            }
        raw_args = raw.get("args", [])
        if not isinstance(raw_args, (list, tuple)):
            raise OwnershipVerifierError(f"Type {kind!r} 'args' must be a list.")
        return {
            "kind": kind,
            "args": [_parse_rust_type_expr(a, depth + 1) for a in raw_args],
        }

    if not isinstance(raw, str) or not raw.strip():
        raise OwnershipVerifierError("Type expression must be a non-empty string or dict.")
    s = raw.strip()
    if s == "()":
        return {"kind": "()", "args": []}
    if s.startswith("&mut "):
        return {"kind": "RefMut", "args": [_parse_rust_type_expr(s[5:].strip(), depth + 1)]}
    if s.startswith("&"):
        inner = s[1:].strip()
        if inner.startswith("'"):
            # Strip lifetime annotation like &'a T or &'static mut T
            sp = inner.find(" ")
            if sp < 0:
                raise OwnershipVerifierError(f"Malformed reference lifetime in {s!r}.")
            inner = inner[sp + 1:].strip()
            if inner.startswith("mut "):
                return {"kind": "RefMut", "args": [_parse_rust_type_expr(inner[4:].strip(), depth + 1)]}
        return {"kind": "Ref", "args": [_parse_rust_type_expr(inner, depth + 1)]}
    if s.startswith("*const "):
        return {"kind": "RawConstPtr", "args": [_parse_rust_type_expr(s[7:].strip(), depth + 1)]}
    if s.startswith("*mut "):
        return {"kind": "RawMutPtr", "args": [_parse_rust_type_expr(s[5:].strip(), depth + 1)]}
    if s.startswith("(") and s.endswith(")"):
        elems = _split_top_level_commas(s[1:-1])
        return {"kind": "Tuple", "args": [_parse_rust_type_expr(e, depth + 1) for e in elems]}
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        semi = inner.rfind(";")
        elem_str = inner[:semi].strip() if semi >= 0 else inner
        return {"kind": "Array", "args": [_parse_rust_type_expr(elem_str, depth + 1)]}

    if "<" in s:
        if not s.endswith(">"):
            raise OwnershipVerifierError(f"Malformed generic type expression: {s!r}.")
        lt = s.find("<")
        head = s[:lt].strip()
        # Strip path prefix like std::sync::Arc -> Arc
        if "::" in head:
            head = head.split("::")[-1].strip()
        if not head:
            raise OwnershipVerifierError(f"Missing generic constructor name in {s!r}.")
        args_str = s[lt + 1:-1].strip()
        arg_parts = _split_top_level_commas(args_str)
        if not arg_parts:
            raise OwnershipVerifierError(f"Empty generic arguments in {s!r}.")
        return {"kind": head, "args": [_parse_rust_type_expr(a, depth + 1) for a in arg_parts]}

    head = s.split("::")[-1].strip() if "::" in s else s
    return {"kind": head, "args": []}


def _eval_send_sync_ast(
    node: Mapping[str, Any],
    trait: str,  # "Send" or "Sync"
    type_defs: Mapping[str, dict[str, Any]],
    def_traits: Mapping[str, dict[str, bool]],
    def_witnesses: Mapping[str, dict[str, list[str]]],
    path_prefix: str = "",
) -> tuple[bool, list[str]]:
    """Evaluate `Send` or `Sync` on a parsed Rust type AST, returning `(holds, witness_path)`."""
    kind = node["kind"]
    args: list[dict[str, Any]] = node.get("args", [])
    label = f"{path_prefix}.{kind}" if path_prefix else kind

    if kind in RUST_PRIMITIVE_SEND_SYNC:
        return True, []

    if kind in ("RawPtr", "RawConstPtr", "RawMutPtr"):
        return False, [f"{label}: raw pointer does not implement {trait}"]

    if kind == "Rc":
        return False, [f"{label}: Rc<T> uses non-atomic refcount and is neither Send nor Sync"]

    if kind in ("Cell", "RefCell", "UnsafeCell"):
        if len(args) != 1:
            raise OwnershipVerifierError(f"{kind} expects exactly 1 type argument.")
        if trait == "Sync":
            return False, [f"{label}: {kind}<T> provides unsynchronized interior mutability and is !Sync"]
        ok, w = _eval_send_sync_ast(args[0], "Send", type_defs, def_traits, def_witnesses, label)
        return ok, ([f"{label} requires T: Send"] + w if not ok else [])

    if kind == "Arc":
        if len(args) != 1:
            raise OwnershipVerifierError("Arc expects exactly 1 type argument.")
        # Arc<T>: Send <=> T: Send + Sync; Arc<T>: Sync <=> T: Send + Sync
        ok_s, ws = _eval_send_sync_ast(args[0], "Send", type_defs, def_traits, def_witnesses, label)
        if not ok_s:
            return False, [f"{label}: Arc<T>: {trait} requires T: Send + Sync"] + ws
        ok_y, wy = _eval_send_sync_ast(args[0], "Sync", type_defs, def_traits, def_witnesses, label)
        if not ok_y:
            return False, [f"{label}: Arc<T>: {trait} requires T: Send + Sync"] + wy
        return True, []

    if kind == "Mutex":
        if len(args) != 1:
            raise OwnershipVerifierError("Mutex expects exactly 1 type argument.")
        # Mutex<T>: Send <=> T: Send; Mutex<T>: Sync <=> T: Send (mutual exclusion lifts Send -> Sync!)
        ok_s, ws = _eval_send_sync_ast(args[0], "Send", type_defs, def_traits, def_witnesses, label)
        if not ok_s:
            return False, [f"{label}: Mutex<T>: {trait} requires T: Send"] + ws
        return True, []

    if kind == "RwLock":
        if len(args) != 1:
            raise OwnershipVerifierError("RwLock expects exactly 1 type argument.")
        if trait == "Send":
            ok_s, ws = _eval_send_sync_ast(args[0], "Send", type_defs, def_traits, def_witnesses, label)
            return ok_s, ([f"{label}: RwLock<T>: Send requires T: Send"] + ws if not ok_s else [])
        # RwLock<T>: Sync <=> T: Send + Sync (concurrent shared readers require T: Sync!)
        ok_s, ws = _eval_send_sync_ast(args[0], "Send", type_defs, def_traits, def_witnesses, label)
        if not ok_s:
            return False, [f"{label}: RwLock<T>: Sync requires T: Send + Sync"] + ws
        ok_y, wy = _eval_send_sync_ast(args[0], "Sync", type_defs, def_traits, def_witnesses, label)
        if not ok_y:
            return False, [f"{label}: RwLock<T>: Sync requires T: Send + Sync"] + wy
        return True, []

    if kind in ("MutexGuard", "RwLockReadGuard", "RwLockWriteGuard"):
        if len(args) != 1:
            raise OwnershipVerifierError(f"{kind} expects exactly 1 type argument.")
        if trait == "Send":
            return False, [f"{label}: {kind}<T> is !Send (lock must be released on acquiring thread)"]
        ok_y, wy = _eval_send_sync_ast(args[0], "Sync", type_defs, def_traits, def_witnesses, label)
        return ok_y, ([f"{label}: {kind}<T>: Sync requires T: Sync"] + wy if not ok_y else [])

    if kind == "Ref":
        if len(args) != 1:
            raise OwnershipVerifierError("Ref (&T) expects exactly 1 type argument.")
        # &T: Send <=> T: Sync; &T: Sync <=> T: Sync
        ok_y, wy = _eval_send_sync_ast(args[0], "Sync", type_defs, def_traits, def_witnesses, label)
        return ok_y, ([f"{label}: &T: {trait} requires T: Sync"] + wy if not ok_y else [])

    if kind == "RefMut":
        if len(args) != 1:
            raise OwnershipVerifierError("RefMut (&mut T) expects exactly 1 type argument.")
        ok, w = _eval_send_sync_ast(args[0], trait, type_defs, def_traits, def_witnesses, label)
        return ok, ([f"{label}: &mut T: {trait} requires T: {trait}"] + w if not ok else [])

    if kind in ("Sender", "Receiver", "ChannelSender", "ChannelReceiver"):
        if len(args) != 1:
            raise OwnershipVerifierError(f"{kind} expects exactly 1 type argument.")
        if trait == "Sync":
            return False, [f"{label}: mpsc::{kind}<T> is !Sync"]
        ok_s, ws = _eval_send_sync_ast(args[0], "Send", type_defs, def_traits, def_witnesses, label)
        return ok_s, ([f"{label}: {kind}<T>: Send requires T: Send"] + ws if not ok_s else [])

    if kind in RUST_TRANSPARENT_WRAPPERS:
        for idx_a, arg in enumerate(args):
            ok, w = _eval_send_sync_ast(arg, trait, type_defs, def_traits, def_witnesses, f"{label}[{idx_a}]")
            if not ok:
                return False, [f"{label}: container requires element {idx_a}: {trait}"] + w
        return True, []

    if kind in ("struct", "enum"):
        name = node["name"]
        u_override = node.get("unsafe_send") if trait == "Send" else node.get("unsafe_sync")
        if u_override is not None:
            return bool(u_override), ([] if u_override else [f"{name}: explicitly marked !{trait}"])
        for fname, ftype in sorted(node["fields"].items()):
            ok, w = _eval_send_sync_ast(ftype, trait, type_defs, def_traits, def_witnesses, f"{name}.{fname}")
            if not ok:
                return False, [f"{name}.{fname} violates {trait}"] + w
        return True, []

    if kind in type_defs:
        holds = def_traits[kind][trait]
        if holds:
            return True, []
        prev_w = def_witnesses.get(kind, {}).get(trait, [f"{kind} is !{trait}"])
        return False, [f"{label} -> {kind} is !{trait}"] + list(prev_w)

    raise OwnershipVerifierError(
        f"Unknown Rust type constructor {kind!r}. Declare custom structs/enums in 'type_defs'."
    )


def _solve_send_sync_closure(
    raw_type_defs: Mapping[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, bool]], dict[str, dict[str, list[str]]], list[str], int]:
    """Compute greatest fixed point (coinductive Rust auto-trait semantics) for all
    composite types in `type_defs`.
    """
    type_defs: dict[str, dict[str, Any]] = {}
    unsafe_assumptions: list[str] = []
    if raw_type_defs is not None:
        if not isinstance(raw_type_defs, Mapping):
            raise OwnershipVerifierError("Parameter 'type_defs' must be a mapping.")
        if len(raw_type_defs) > MAX_TYPE_DEFS:
            raise OwnershipVerifierError(f"type_defs exceeds MAX_TYPE_DEFS ({MAX_TYPE_DEFS}).")
        for tname, tspec in raw_type_defs.items():
            tn = _assert_nonempty_str(tname, "type_def_name")
            if not isinstance(tspec, Mapping):
                raise OwnershipVerifierError(f"type_defs[{tn!r}] must be a mapping.")
            tkind = _assert_nonempty_str(tspec.get("kind", "struct"), f"type_defs.{tn}.kind")
            if tkind not in ("struct", "enum"):
                raise OwnershipVerifierError(f"type_defs[{tn!r}].kind must be 'struct' or 'enum'.")
            raw_fields = tspec.get("fields", {})
            if not isinstance(raw_fields, Mapping):
                raise OwnershipVerifierError(f"type_defs[{tn!r}].fields must be a mapping.")
            fields = {
                _assert_nonempty_str(fn, f"{tn}.{fn}"): _parse_rust_type_expr(ft, 0)
                for fn, ft in raw_fields.items()
            }
            u_send = _assert_bool(tspec["unsafe_send"], f"{tn}.unsafe_send") if "unsafe_send" in tspec else None
            u_sync = _assert_bool(tspec["unsafe_sync"], f"{tn}.unsafe_sync") if "unsafe_sync" in tspec else None
            if u_send is True:
                unsafe_assumptions.append(f"unsafe impl Send for {tn}")
            if u_sync is True:
                unsafe_assumptions.append(f"unsafe impl Sync for {tn}")
            type_defs[tn] = {
                "kind": tkind,
                "name": tn,
                "fields": fields,
                "unsafe_send": u_send,
                "unsafe_sync": u_sync,
            }

    # Greatest fixed point: start optimistic (True) for auto-traits unless explicit override is False
    def_traits: dict[str, dict[str, bool]] = {}
    def_witnesses: dict[str, dict[str, list[str]]] = {}
    for tn, td in type_defs.items():
        def_traits[tn] = {
            "Send": bool(td["unsafe_send"]) if td["unsafe_send"] is not None else True,
            "Sync": bool(td["unsafe_sync"]) if td["unsafe_sync"] is not None else True,
        }
        def_witnesses[tn] = {"Send": [], "Sync": []}

    iters = 0
    changed = True
    while changed:
        iters += 1
        if iters > MAX_TYPE_DEFS * 4 + 8:
            raise OwnershipVerifierError("Send/Sync greatest fixed point exceeded safety iteration cap.")
        changed = False
        for tn in sorted(type_defs.keys()):
            td = type_defs[tn]
            for trait, u_key in (("Send", "unsafe_send"), ("Sync", "unsafe_sync")):
                if td[u_key] is not None:
                    continue
                if not def_traits[tn][trait]:
                    continue
                ok, w = _eval_send_sync_ast(td, trait, type_defs, def_traits, def_witnesses)
                if not ok:
                    def_traits[tn][trait] = False
                    def_witnesses[tn][trait] = w
                    changed = True

    return type_defs, def_traits, def_witnesses, sorted(unsafe_assumptions), iters


def send_sync_data_race_checker(
    *,
    type_defs: Mapping[str, Any] | None = None,
    type_checks: Sequence[Mapping[str, Any]] | None = None,
    threads: Sequence[Mapping[str, Any]] | None = None,
    points_to: Mapping[str, Sequence[str]] | None = None,
    andersen_constraints: Sequence[Mapping[str, Any]] | None = None,
    hb_edges: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify Rust `Send`/`Sync` trait closure over composite struct/generic trees
    AND check cross-thread lockset + points-to + happens-before data races and
    lock-order inversions.
    """
    # Part A: Rust Send/Sync trait closure
    parsed_defs, def_traits, def_witnesses, unsafe_assumptions, trait_iters = _solve_send_sync_closure(type_defs)

    trait_results: list[dict[str, Any]] = []
    trait_violations: list[dict[str, Any]] = []

    def _check_single_type(
        label: str,
        raw_type: Any,
        req_send: bool,
        req_sync: bool,
    ) -> dict[str, Any]:
        ast_node = _parse_rust_type_expr(raw_type, 0)
        is_send, send_w = _eval_send_sync_ast(ast_node, "Send", parsed_defs, def_traits, def_witnesses)
        is_sync, sync_w = _eval_send_sync_ast(ast_node, "Sync", parsed_defs, def_traits, def_witnesses)
        passes = (not req_send or is_send) and (not req_sync or is_sync)
        rec = {
            "name": label,
            "is_send": is_send,
            "is_sync": is_sync,
            "require_send": req_send,
            "require_sync": req_sync,
            "passes": passes,
            "send_failure_witness": send_w,
            "sync_failure_witness": sync_w,
        }
        trait_results.append(rec)
        if not passes:
            missing = []
            if req_send and not is_send:
                missing.append("Send")
            if req_sync and not is_sync:
                missing.append("Sync")
            trait_violations.append({
                "kind": "SEND_SYNC_TRAIT_VIOLATION",
                "name": label,
                "missing_traits": missing,
                "witness_path": send_w if ("Send" in missing) else sync_w,
                "detail": f"Type check '{label}' failed required trait bound(s): {missing}.",
            })
        return rec

    if type_checks is not None:
        if not isinstance(type_checks, (list, tuple)):
            raise OwnershipVerifierError("Parameter 'type_checks' must be a list.")
        if len(type_checks) > MAX_TYPE_CHECKS:
            raise OwnershipVerifierError(f"type_checks exceeds MAX_TYPE_CHECKS ({MAX_TYPE_CHECKS}).")
        for idx_c, tc in enumerate(type_checks):
            if not isinstance(tc, Mapping):
                raise OwnershipVerifierError(f"type_checks[{idx_c}] must be a mapping.")
            lbl = _assert_nonempty_str(tc.get("name", f"check_{idx_c}"), f"type_checks[{idx_c}].name")
            if "type" not in tc:
                raise OwnershipVerifierError(f"type_checks[{idx_c}] missing required field 'type'.")
            req_send = _assert_bool(tc.get("require_send", False), f"type_checks[{idx_c}].require_send")
            req_sync = _assert_bool(tc.get("require_sync", False), f"type_checks[{idx_c}].require_sync")
            _check_single_type(lbl, tc["type"], req_send, req_sync)

    # Part B: Points-to map resolution (manual + optional live Andersen integration!)
    pts_map: dict[str, set[str]] = {}
    andersen_summary: dict[str, Any] | None = None
    if andersen_constraints is not None:
        ares = aliasing_and_points_to_andersen(andersen_constraints)
        for var, tgts in ares["points_to_sets"].items():
            pts_map.setdefault(var, set()).update(tgts)
        andersen_summary = {
            "fixed_point_verified": ares["fixed_point_verified"],
            "iterations": ares["iterations"],
            "constraint_count": ares["constraint_count"],
        }
    if points_to is not None:
        if not isinstance(points_to, Mapping):
            raise OwnershipVerifierError("Parameter 'points_to' must be a mapping of var -> list of targets.")
        for var, tgts in points_to.items():
            vn = _assert_nonempty_str(var, "points_to.key")
            if not isinstance(tgts, (list, tuple)):
                raise OwnershipVerifierError(f"points_to[{vn!r}] must be a list of strings.")
            for t in tgts:
                pts_map.setdefault(vn, set()).add(_assert_nonempty_str(t, f"points_to[{vn}]"))

    def _resolve_locations(target: str) -> list[str]:
        if target in pts_map and pts_map[target]:
            return sorted(pts_map[target])
        return [target]

    # Part C: Normalize thread accesses, locksets, lock-order graph & happens-before
    normalized_accesses: list[dict[str, Any]] = []
    lock_order_edges: dict[tuple[str, str], dict[str, Any]] = {}
    lock_discipline_violations: list[dict[str, Any]] = []
    event_nodes: set[tuple[str, int]] = set()
    hb_adj: dict[tuple[str, int], set[tuple[str, int]]] = {}
    thread_ids: list[str] = []

    if threads is not None:
        if not isinstance(threads, (list, tuple)):
            raise OwnershipVerifierError("Parameter 'threads' must be a list.")
        if len(threads) > MAX_THREADS:
            raise OwnershipVerifierError(f"Thread count exceeds MAX_THREADS ({MAX_THREADS}).")
        seen_tids: set[str] = set()
        for t_idx, thr in enumerate(threads):
            if not isinstance(thr, Mapping):
                raise OwnershipVerifierError(f"threads[{t_idx}] must be a mapping.")
            tid = _assert_nonempty_str(thr.get("id"), f"threads[{t_idx}].id")
            if tid in seen_tids:
                raise OwnershipVerifierError(f"Duplicate thread id {tid!r}.")
            seen_tids.add(tid)
            thread_ids.append(tid)

            # Check thread-transferred Send/Sync payload types if declared
            if thr.get("spawned_payload_type") is not None:
                _check_single_type(f"thread:{tid}:spawn_payload", thr["spawned_payload_type"], True, False)
            if thr.get("shared_ref_types") is not None:
                if not isinstance(thr["shared_ref_types"], (list, tuple)):
                    raise OwnershipVerifierError(f"threads[{t_idx}].shared_ref_types must be a list.")
                for r_idx, rtype in enumerate(thr["shared_ref_types"]):
                    _check_single_type(f"thread:{tid}:shared_ref[{r_idx}]", rtype, False, True)

            # Mode 1: Sequential `events` list (lock/unlock/read/write/atomic_read/atomic_write)
            raw_events = thr.get("events")
            if raw_events is not None:
                if not isinstance(raw_events, (list, tuple)):
                    raise OwnershipVerifierError(f"Thread {tid!r} 'events' must be a list.")
                if len(raw_events) > MAX_ACCESSES_PER_THREAD:
                    raise OwnershipVerifierError(f"Thread {tid!r} exceeds MAX_ACCESSES_PER_THREAD.")
                held_locks: list[str] = []
                prev_ev: tuple[str, int] | None = None
                for seq, ev in enumerate(raw_events):
                    if not isinstance(ev, Mapping):
                        raise OwnershipVerifierError(f"Thread {tid!r} event[{seq}] must be a mapping.")
                    ev_op = _assert_nonempty_str(ev.get("op"), f"{tid}.events[{seq}].op")
                    ev_node = (tid, seq)
                    event_nodes.add(ev_node)
                    hb_adj.setdefault(ev_node, set())
                    if prev_ev is not None:
                        hb_adj[prev_ev].add(ev_node)
                    prev_ev = ev_node

                    if ev_op == "lock":
                        lk = _assert_nonempty_str(ev.get("lock"), f"{tid}.events[{seq}].lock")
                        if lk in held_locks:
                            lock_discipline_violations.append({
                                "kind": "DOUBLE_LOCK_SELF_DEADLOCK",
                                "thread": tid,
                                "seq": seq,
                                "lock": lk,
                                "detail": f"Thread '{tid}' re-acquires already-held non-reentrant lock '{lk}' at seq {seq}.",
                            })
                        else:
                            for prior_lk in held_locks:
                                lock_order_edges.setdefault(
                                    (prior_lk, lk),
                                    {"from": prior_lk, "to": lk, "thread": tid, "seq": seq},
                                )
                            if len(held_locks) >= MAX_LOCKS:
                                raise OwnershipVerifierError(f"Held locks exceed MAX_LOCKS ({MAX_LOCKS}).")
                            held_locks.append(lk)
                    elif ev_op == "unlock":
                        lk = _assert_nonempty_str(ev.get("lock"), f"{tid}.events[{seq}].lock")
                        if lk not in held_locks:
                            lock_discipline_violations.append({
                                "kind": "UNLOCK_UNHELD_LOCK",
                                "thread": tid,
                                "seq": seq,
                                "lock": lk,
                                "detail": f"Thread '{tid}' unlocks lock '{lk}' not currently held at seq {seq}.",
                            })
                        else:
                            held_locks.remove(lk)
                    elif ev_op in ("read", "write", "atomic_read", "atomic_write"):
                        target = _assert_nonempty_str(ev.get("target", ev.get("location")), f"{tid}.events[{seq}].target")
                        point = str(ev.get("point", f"{tid}:seq{seq}"))
                        normalized_accesses.append({
                            "thread": tid,
                            "seq": seq,
                            "point": point,
                            "target": target,
                            "locations": _resolve_locations(target),
                            "mode": ev_op,
                            "is_write": ev_op in ("write", "atomic_write"),
                            "is_atomic": ev_op in ("atomic_read", "atomic_write"),
                            "locks_held": sorted(set(held_locks)),
                        })
                    elif ev_op in ("nop", "sync_point", "barrier"):
                        pass
                    else:
                        raise OwnershipVerifierError(
                            f"Unknown thread event op {ev_op!r} in thread {tid!r} at seq {seq}."
                        )

            # Mode 2: Pre-annotated `accesses` list
            raw_accesses = thr.get("accesses")
            if raw_accesses is not None:
                if not isinstance(raw_accesses, (list, tuple)):
                    raise OwnershipVerifierError(f"Thread {tid!r} 'accesses' must be a list.")
                if len(raw_accesses) > MAX_ACCESSES_PER_THREAD:
                    raise OwnershipVerifierError(f"Thread {tid!r} exceeds MAX_ACCESSES_PER_THREAD.")
                base_seq = len(raw_events) if raw_events is not None else 0
                prev_ev = (tid, base_seq - 1) if base_seq > 0 else None
                for a_idx, acc in enumerate(raw_accesses):
                    if not isinstance(acc, Mapping):
                        raise OwnershipVerifierError(f"Thread {tid!r} accesses[{a_idx}] must be a mapping.")
                    seq = _assert_int_range(acc.get("seq", base_seq + a_idx), 0, 10_000, f"{tid}.accesses[{a_idx}].seq")
                    ev_node = (tid, seq)
                    event_nodes.add(ev_node)
                    hb_adj.setdefault(ev_node, set())
                    if prev_ev is not None and prev_ev != ev_node:
                        hb_adj[prev_ev].add(ev_node)
                    prev_ev = ev_node

                    target = _assert_nonempty_str(
                        acc.get("target", acc.get("location")), f"{tid}.accesses[{a_idx}].location"
                    )
                    mode = _assert_nonempty_str(acc.get("mode", "read"), f"{tid}.accesses[{a_idx}].mode")
                    if mode not in ("read", "write", "atomic_read", "atomic_write"):
                        raise OwnershipVerifierError(f"Invalid access mode {mode!r} in thread {tid!r}.")
                    raw_locks = acc.get("locks_held", [])
                    if not isinstance(raw_locks, (list, tuple)):
                        raise OwnershipVerifierError(f"locks_held must be a list in thread {tid!r}.")
                    if len(raw_locks) > MAX_LOCKS:
                        raise OwnershipVerifierError(f"locks_held exceeds MAX_LOCKS ({MAX_LOCKS}).")
                    locks_list = [_assert_nonempty_str(lk, f"{tid}.lock") for lk in raw_locks]
                    # Also record declared lock acquisition order when list has >=2 locks
                    for li in range(len(locks_list)):
                        for lj in range(li + 1, len(locks_list)):
                            if locks_list[li] != locks_list[lj]:
                                lock_order_edges.setdefault(
                                    (locks_list[li], locks_list[lj]),
                                    {"from": locks_list[li], "to": locks_list[lj], "thread": tid, "seq": seq},
                                )
                    point = str(acc.get("point", f"{tid}:seq{seq}"))
                    normalized_accesses.append({
                        "thread": tid,
                        "seq": seq,
                        "point": point,
                        "target": target,
                        "locations": _resolve_locations(target),
                        "mode": mode,
                        "is_write": mode in ("write", "atomic_write"),
                        "is_atomic": mode in ("atomic_read", "atomic_write"),
                        "locks_held": sorted(set(locks_list)),
                    })

    # Parse explicit happens-before edges and compute transitive closure
    if hb_edges is not None:
        if not isinstance(hb_edges, (list, tuple)):
            raise OwnershipVerifierError("Parameter 'hb_edges' must be a list.")
        if len(hb_edges) > MAX_HB_EDGES:
            raise OwnershipVerifierError(f"hb_edges exceeds MAX_HB_EDGES ({MAX_HB_EDGES}).")
        for h_idx, hbe in enumerate(hb_edges):
            if not isinstance(hbe, Mapping):
                raise OwnershipVerifierError(f"hb_edges[{h_idx}] must be a mapping.")
            bef = hbe.get("before")
            aft = hbe.get("after")
            if not (isinstance(bef, (list, tuple)) and len(bef) == 2 and isinstance(aft, (list, tuple)) and len(aft) == 2):
                raise OwnershipVerifierError(f"hb_edges[{h_idx}] requires 'before': [tid, seq] and 'after': [tid, seq].")
            u = (_assert_nonempty_str(bef[0], "hb.before.tid"), _assert_strict_int(bef[1], "hb.before.seq"))
            v = (_assert_nonempty_str(aft[0], "hb.after.tid"), _assert_strict_int(aft[1], "hb.after.seq"))
            event_nodes.add(u)
            event_nodes.add(v)
            hb_adj.setdefault(u, set()).add(v)
            hb_adj.setdefault(v, set())

    hb_reach: dict[tuple[str, int], set[tuple[str, int]]] = {}
    for start_node in sorted(event_nodes):
        seen_hb: set[tuple[str, int]] = set()
        dq: deque[tuple[str, int]] = deque(hb_adj.get(start_node, set()))
        while dq:
            cur = dq.popleft()
            if cur in seen_hb:
                continue
            seen_hb.add(cur)
            for nxt in hb_adj.get(cur, set()):
                if nxt not in seen_hb:
                    dq.append(nxt)
        hb_reach[start_node] = seen_hb

    # Cross-thread Lockset Data Race detection
    data_races: list[dict[str, Any]] = []
    n_acc = len(normalized_accesses)
    for i in range(n_acc):
        a = normalized_accesses[i]
        for j in range(i + 1, n_acc):
            b = normalized_accesses[j]
            if a["thread"] == b["thread"]:
                continue
            # Must have at least one write
            if not (a["is_write"] or b["is_write"]):
                continue
            # Two properly atomic accesses on the same atomic object do NOT constitute a data race
            if a["is_atomic"] and b["is_atomic"]:
                continue
            # Check happens-before ordering
            na = (a["thread"], a["seq"])
            nb = (b["thread"], b["seq"])
            if nb in hb_reach.get(na, set()) or na in hb_reach.get(nb, set()):
                continue
            # Check overlapping points-to memory locations
            shared_locs: list[str] = []
            for la in a["locations"]:
                for lb in b["locations"]:
                    if _paths_overlap(la, lb):
                        pair_label = la if la == lb else f"{la} <-> {lb}"
                        if pair_label not in shared_locs:
                            shared_locs.append(pair_label)
            if not shared_locs:
                continue
            # Eraser lockset intersection check
            inter = sorted(set(a["locks_held"]) & set(b["locks_held"]))
            if not inter:
                if len(data_races) < MAX_VIOLATIONS_REPORTED:
                    data_races.append({
                        "kind": "DATA_RACE",
                        "thread_a": a["thread"],
                        "thread_b": b["thread"],
                        "access_a": {
                            "point": a["point"],
                            "seq": a["seq"],
                            "target": a["target"],
                            "mode": a["mode"],
                            "locks_held": a["locks_held"],
                        },
                        "access_b": {
                            "point": b["point"],
                            "seq": b["seq"],
                            "target": b["target"],
                            "mode": b["mode"],
                            "locks_held": b["locks_held"],
                        },
                        "shared_memory_locations": sorted(shared_locs),
                        "lockset_a": a["locks_held"],
                        "lockset_b": b["locks_held"],
                        "lockset_intersection": [],
                        "detail": (
                            f"Data race between {a['thread']} ({a['mode']} {a['target']} at {a['point']}, "
                            f"locks={a['locks_held']}) and {b['thread']} ({b['mode']} {b['target']} at {b['point']}, "
                            f"locks={b['locks_held']}) on overlapping memory {sorted(shared_locs)}."
                        ),
                    })

    # Detect AB-BA lock-order inversion cycles across threads
    lock_inversions: list[dict[str, Any]] = []
    seen_inv_pairs: set[tuple[str, str]] = set()
    for (l1, l2), meta12 in sorted(lock_order_edges.items()):
        if (l2, l1) in lock_order_edges:
            canon = (min(l1, l2), max(l1, l2))
            if canon in seen_inv_pairs:
                continue
            meta21 = lock_order_edges[(l2, l1)]
            if meta12["thread"] != meta21["thread"]:
                seen_inv_pairs.add(canon)
                lock_inversions.append({
                    "kind": "LOCK_ORDER_INVERSION",
                    "locks": [l1, l2],
                    "order_a": {"thread": meta12["thread"], "order": [l1, l2], "seq": meta12["seq"]},
                    "order_b": {"thread": meta21["thread"], "order": [l2, l1], "seq": meta21["seq"]},
                    "detail": (
                        f"Potential AB-BA deadlock: {meta12['thread']} locks {l1}->{l2} "
                        f"while {meta21['thread']} locks {l2}->{l1}."
                    ),
                })

    all_send_sync_ok = len(trait_violations) == 0
    race_free = len(data_races) == 0 and len(lock_discipline_violations) == 0
    concurrency_safe = all_send_sync_ok and race_free and len(lock_inversions) == 0

    return {
        "ok": True,
        "action": "send_sync_data_race_checker",
        "concurrency_safe": concurrency_safe,
        "send_sync_valid": all_send_sync_ok,
        "data_race_free": race_free,
        "deadlock_order_free": len(lock_inversions) == 0,
        "defined_type_traits": {
            tn: {
                "is_send": def_traits[tn]["Send"],
                "is_sync": def_traits[tn]["Sync"],
                "send_failure_witness": def_witnesses[tn]["Send"],
                "sync_failure_witness": def_witnesses[tn]["Sync"],
            }
            for tn in sorted(def_traits.keys())
        },
        "trait_checks": trait_results,
        "trait_violations": trait_violations,
        "unsafe_impl_assumptions": unsafe_assumptions,
        "data_race_count": len(data_races),
        "data_races": data_races,
        "lock_discipline_violations": lock_discipline_violations,
        "lock_order_inversions": lock_inversions,
        "andersen_integration": andersen_summary,
        "summary": {
            "type_defs_count": len(parsed_defs),
            "trait_closure_iterations": trait_iters,
            "trait_checks_count": len(trait_results),
            "threads_analyzed": len(thread_ids),
            "memory_accesses_analyzed": n_acc,
        },
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def send_sync_data_race_checker_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"type_defs", "type_checks", "threads", "points_to", "andersen_constraints", "hb_edges"}),
        "send_sync_data_race_checker",
    )
    if not any(k in params for k in ("type_defs", "type_checks", "threads")):
        raise OwnershipVerifierError(
            "send_sync_data_race_checker requires at least one of 'type_defs', 'type_checks', or 'threads'."
        )
    return send_sync_data_race_checker(
        type_defs=params.get("type_defs"),
        type_checks=params.get("type_checks"),
        threads=params.get("threads"),
        points_to=params.get("points_to"),
        andersen_constraints=params.get("andersen_constraints"),
        hb_edges=params.get("hb_edges"),
    )


# ===========================================================================
# Subsystem 5: Deterministic LIFO RAII Resource Scope & Exception Verifier
# ===========================================================================

VALID_RAII_OPS: frozenset[str] = frozenset({
    "enter_scope",
    "exit_scope",
    "acquire",
    "release",
    "drop",
    "move_resource",
    "throw",
    "unwind",
    "break",
    "continue",
    "return",
    "branch",
    "goto",
    "nop",
})

VALID_RESOURCE_KINDS: frozenset[str] = frozenset({
    "file",
    "lock",
    "mutex_lock",
    "gpu_buffer",
    "gpu_handle",
    "cuda_stream",
    "socket",
    "memory",
    "fd",
    "custom",
})


def _normalize_raii_blocks(raw_blocks: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    block_list: list[dict[str, Any]] = []
    if isinstance(raw_blocks, Mapping):
        for bid, bbody in raw_blocks.items():
            bid_s = _assert_nonempty_str(bid, "block_id")
            if not isinstance(bbody, Mapping):
                raise OwnershipVerifierError(f"Block {bid_s!r} must be a mapping.")
            d = dict(bbody)
            d.setdefault("id", bid_s)
            block_list.append(d)
    elif isinstance(raw_blocks, (list, tuple)):
        for idx, bbody in enumerate(raw_blocks):
            if not isinstance(bbody, Mapping):
                raise OwnershipVerifierError(f"blocks[{idx}] must be a mapping.")
            block_list.append(dict(bbody))
    else:
        raise OwnershipVerifierError("Parameter 'blocks' must be a list or dict of basic blocks.")

    if not block_list:
        raise OwnershipVerifierError("RAII CFG must contain at least one basic block.")
    if len(block_list) > MAX_CFG_BLOCKS:
        raise OwnershipVerifierError(f"RAII CFG exceeds MAX_CFG_BLOCKS ({MAX_CFG_BLOCKS}).")

    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    total_pts = 0
    for idx, blk in enumerate(block_list):
        bid = _assert_nonempty_str(blk.get("id"), f"blocks[{idx}].id")
        if bid in by_id:
            raise OwnershipVerifierError(f"Duplicate RAII block id {bid!r}.")
        raw_stmts = blk.get("stmts", [])
        if not isinstance(raw_stmts, (list, tuple)):
            raise OwnershipVerifierError(f"Block {bid!r} 'stmts' must be a list.")
        if len(raw_stmts) > MAX_STMTS_PER_BLOCK:
            raise OwnershipVerifierError(f"Block {bid!r} exceeds MAX_STMTS_PER_BLOCK.")
        stmts: list[dict[str, Any]] = []
        for s_idx, st in enumerate(raw_stmts):
            if not isinstance(st, Mapping):
                raise OwnershipVerifierError(f"Block {bid!r} stmt[{s_idx}] must be a mapping.")
            op = _assert_nonempty_str(st.get("op"), f"{bid}.stmts[{s_idx}].op")
            if op not in VALID_RAII_OPS:
                raise OwnershipVerifierError(
                    f"Unknown RAII op {op!r} at {bid}:{s_idx}. Valid ops: {sorted(VALID_RAII_OPS)}."
                )
            stmts.append(dict(st))
        total_pts += max(1, len(stmts))
        if total_pts > MAX_TOTAL_POINTS:
            raise OwnershipVerifierError(f"RAII CFG exceeds MAX_TOTAL_POINTS ({MAX_TOTAL_POINTS}).")

        raw_succs = blk.get("succs", [])
        if not isinstance(raw_succs, (list, tuple)):
            raise OwnershipVerifierError(f"Block {bid!r} 'succs' must be a list.")
        succs: list[dict[str, Any]] = []
        for i, item in enumerate(raw_succs):
            if isinstance(item, str):
                succs.append({"target": _assert_nonempty_str(item, f"{bid}.succs[{i}]"), "edge_kind": "normal"})
            elif isinstance(item, Mapping):
                t = _assert_nonempty_str(item.get("target"), f"{bid}.succs[{i}].target")
                ek = _assert_nonempty_str(item.get("edge_kind", "normal"), f"{bid}.succs[{i}].edge_kind")
                succs.append({"target": t, "edge_kind": ek})
            else:
                raise OwnershipVerifierError(f"Block {bid!r} succs[{i}] must be string or mapping.")
        norm = {"id": bid, "stmts": stmts, "succs": succs}
        by_id[bid] = norm
        ordered.append(norm)

    # Validate all targets
    for blk in ordered:
        for s in blk["succs"]:
            if s["target"] not in by_id:
                raise OwnershipVerifierError(f"RAII block {blk['id']!r} successor {s['target']!r} not found.")
        for s_idx, st in enumerate(blk["stmts"]):
            op = st["op"]
            if op in ("goto", "break", "continue"):
                if st.get("target") is not None:
                    t = _assert_nonempty_str(st["target"], f"{blk['id']}:{s_idx}.target")
                    if t not in by_id:
                        raise OwnershipVerifierError(f"Unknown {op} target {t!r} at {blk['id']}:{s_idx}.")
            elif op in ("throw", "unwind"):
                if st.get("target") is not None:
                    t = _assert_nonempty_str(st["target"], f"{blk['id']}:{s_idx}.target")
                    if t not in by_id:
                        raise OwnershipVerifierError(f"Unknown {op} target {t!r} at {blk['id']}:{s_idx}.")
            elif op == "branch":
                targets = st.get("targets")
                if targets is None:
                    targets = [x for x in (st.get("true_target"), st.get("false_target")) if x is not None]
                if not isinstance(targets, (list, tuple)) or not targets:
                    raise OwnershipVerifierError(f"branch at {blk['id']}:{s_idx} requires target blocks.")
                for t in targets:
                    ts = _assert_nonempty_str(t, f"{blk['id']}:{s_idx}.target")
                    if ts not in by_id:
                        raise OwnershipVerifierError(f"Unknown branch target {ts!r} at {blk['id']}:{s_idx}.")
    return ordered, by_id


def raii_resource_scope_verifier(
    blocks: Any,
    *,
    entry: str | None = None,
    mode: str = "verify",
    root_scope: str = "fn_root",
    max_states: int = MAX_TOTAL_EXPLORED_STATES,
) -> dict[str, Any]:
    """Verify deterministic LIFO RAII destructor ordering and zero leaked
    file/lock/GPU handles across ALL CFG exit paths (normal return, early
    return, exception/unwind edges, loop break/continue).

    Modes:
      - `"verify"` (default): Audits explicit CFG release/drop sequences for
        exact LIFO ordering and zero leaked resources on every exit path.
      - `"synthesize_and_verify"`: Automatically synthesizes deterministic LIFO
        destructors for `raii=True` resources on scope exits / returns / unwinds /
        loop breaks, while auditing explicit releases and catching any raw
        (`raii=False`) handle leaks on exception/early-return paths.
    """
    if mode not in ("verify", "synthesize_and_verify"):
        raise OwnershipVerifierError("Parameter 'mode' must be 'verify' or 'synthesize_and_verify'.")
    root_scope = _assert_nonempty_str(root_scope, "root_scope")
    max_states = _assert_int_range(max_states, 1, MAX_TOTAL_EXPLORED_STATES, "max_states")
    ordered_blocks, block_map = _normalize_raii_blocks(blocks)
    entry_block = _assert_nonempty_str(entry, "entry") if entry is not None else ordered_blocks[0]["id"]
    if entry_block not in block_map:
        raise OwnershipVerifierError(f"Entry block {entry_block!r} not found in RAII CFG.")

    auto_unwind_default = mode == "synthesize_and_verify"

    # State tuple per path:
    #   block_id: str
    #   scope_stack: tuple[str, ...]
    #   res_stack: tuple[tuple[res_id, kind, scope_id, raii_bool, acq_pt], ...]
    #   released_ids: frozenset[str]
    #   destructor_trace: tuple[str, ...]
    #   trace_blocks: list[str]
    #   edge_tags: list[str]
    init_scopes = (root_scope,)
    init_res: tuple[tuple[str, str, str, bool, str], ...] = ()
    init_rel: frozenset[str] = frozenset()

    worklist: deque[
        tuple[
            str,
            tuple[str, ...],
            tuple[tuple[str, str, str, bool, str], ...],
            frozenset[str],
            list[str],
            list[str],
            list[str],
        ]
    ] = deque([(entry_block, init_scopes, init_res, init_rel, [], [entry_block], ["entry"])])

    def _state_sig(
        scopes: tuple[str, ...],
        rstack: tuple[tuple[str, str, str, bool, str], ...],
        incoming_edge_kind: str,
    ) -> tuple[Any, ...]:
        return (scopes, tuple((r[0], r[1], r[2], r[3]) for r in rstack), incoming_edge_kind)

    seen_per_block: dict[str, set[tuple[Any, ...]]] = {blk["id"]: set() for blk in ordered_blocks}
    seen_per_block[entry_block].add(_state_sig(init_scopes, init_res, "entry"))

    violations: list[dict[str, Any]] = []
    seen_v_keys: set[tuple[Any, ...]] = set()
    exit_paths: list[dict[str, Any]] = []
    states_explored = 0
    cap_hit = False

    def _record_v(
        kind: str,
        bid: str,
        s_idx: int,
        op: str,
        trace_blocks: list[str],
        edge_tags: list[str],
        extra: Mapping[str, Any],
        detail: str,
    ) -> None:
        key = (kind, bid, s_idx, tuple(trace_blocks), extra.get("resource"), extra.get("actual_drop"))
        if key in seen_v_keys or len(violations) >= MAX_VIOLATIONS_REPORTED:
            return
        seen_v_keys.add(key)
        entry_v = {
            "kind": kind,
            "point": {"block": bid, "stmt_index": s_idx, "op": op},
            "cfg_trace": list(trace_blocks),
            "edge_kinds": list(edge_tags),
            "detail": detail,
        }
        entry_v.update(extra)
        violations.append(entry_v)

    while worklist:
        if states_explored >= max_states:
            cap_hit = True
            break
        bid, scopes_t, rstack_t, released_s, dtor_trace, trace_blks, edge_tags = worklist.popleft()
        states_explored += 1
        blk = block_map[bid]
        stmts = blk["stmts"]

        cur_scopes = list(scopes_t)
        cur_rstack = list(rstack_t)
        cur_released = set(released_s)
        cur_dtors = list(dtor_trace)
        terminated = False
        next_edges: list[tuple[str, str]] = []

        def _unwind_scope_raii(scope_name: str, bid_c: str, s_idx_c: int, op_c: str, do_auto: bool) -> None:
            # Check or synthesize LIFO unwinding for all resources belonging to `scope_name`
            for idx_r in range(len(cur_rstack) - 1, -1, -1):
                rid, rkind, rscope, is_raii, acq_pt = cur_rstack[idx_r]
                if rscope != scope_name:
                    continue
                if do_auto and is_raii:
                    cur_rstack.pop(idx_r)
                    cur_released.add(rid)
                    cur_dtors.append(rid)
                else:
                    _record_v(
                        "SCOPE_EXIT_RESOURCE_LEAK" if is_raii else "RAW_HANDLE_LEAK_ON_SCOPE_EXIT",
                        bid_c,
                        s_idx_c,
                        op_c,
                        trace_blks,
                        edge_tags,
                        {
                            "resource": rid,
                            "resource_kind": rkind,
                            "scope": rscope,
                            "raii": is_raii,
                            "acquire_point": acq_pt,
                        },
                        (
                            f"Resource '{rid}' ({rkind}, raii={is_raii}, acquired at {acq_pt}) "
                            f"leaked upon exiting scope '{scope_name}' at {_point_label(bid_c, s_idx_c)}."
                        ),
                    )

        def _finalize_exit(exit_kind: str, bid_c: str, s_idx_c: int, op_c: str) -> None:
            if auto_unwind_default:
                # Deterministically unwind all remaining scopes innermost-to-outermost for RAII handles
                for sc in reversed(cur_scopes):
                    for idx_r in range(len(cur_rstack) - 1, -1, -1):
                        rid, rkind, rscope, is_raii, acq_pt = cur_rstack[idx_r]
                        if rscope == sc and is_raii:
                            cur_rstack.pop(idx_r)
                            cur_released.add(rid)
                            cur_dtors.append(rid)
                # Also unwind any remaining RAII handle whose scope wasn't explicitly pushed
                for idx_r in range(len(cur_rstack) - 1, -1, -1):
                    rid, rkind, rscope, is_raii, acq_pt = cur_rstack[idx_r]
                    if is_raii:
                        cur_rstack.pop(idx_r)
                        cur_released.add(rid)
                        cur_dtors.append(rid)

            leaked: list[dict[str, Any]] = []
            for rid, rkind, rscope, is_raii, acq_pt in cur_rstack:
                leaked.append({
                    "resource": rid,
                    "resource_kind": rkind,
                    "scope": rscope,
                    "raii": is_raii,
                    "acquire_point": acq_pt,
                })
                _record_v(
                    "RESOURCE_LEAK_ON_EXIT",
                    bid_c,
                    s_idx_c,
                    op_c,
                    trace_blks,
                    edge_tags,
                    {
                        "resource": rid,
                        "resource_kind": rkind,
                        "scope": rscope,
                        "raii": is_raii,
                        "exit_kind": exit_kind,
                        "acquire_point": acq_pt,
                    },
                    (
                        f"Leaked {rkind} handle '{rid}' (acquired at {acq_pt}, raii={is_raii}) "
                        f"on {exit_kind} exit at {_point_label(bid_c, s_idx_c)}."
                    ),
                )
            if len(exit_paths) < MAX_VIOLATIONS_REPORTED:
                exit_paths.append({
                    "exit_kind": exit_kind,
                    "exit_point": _point_label(bid_c, s_idx_c),
                    "cfg_trace": list(trace_blks),
                    "edge_kinds": list(edge_tags),
                    "destructor_order": list(cur_dtors),
                    "leaked_resources": leaked,
                    "leak_free": len(leaked) == 0,
                })

        for s_idx, st in enumerate(stmts):
            op = st["op"]

            if op == "enter_scope":
                sc = _assert_nonempty_str(st.get("scope"), f"{bid}:{s_idx}.scope")
                if len(cur_scopes) >= MAX_SCOPES:
                    raise OwnershipVerifierError(f"Nested scope depth exceeds MAX_SCOPES ({MAX_SCOPES}).")
                cur_scopes.append(sc)

            elif op == "acquire":
                rid = _assert_nonempty_str(st.get("resource"), f"{bid}:{s_idx}.resource")
                rkind = _assert_nonempty_str(st.get("kind", "custom"), f"{bid}:{s_idx}.kind")
                if rkind not in VALID_RESOURCE_KINDS:
                    raise OwnershipVerifierError(
                        f"Unknown resource kind {rkind!r} at {bid}:{s_idx}. Valid: {sorted(VALID_RESOURCE_KINDS)}."
                    )
                rscope = (
                    _assert_nonempty_str(st["scope"], f"{bid}:{s_idx}.scope")
                    if st.get("scope") is not None
                    else cur_scopes[-1]
                )
                is_raii = _assert_bool(st.get("raii", True), f"{bid}:{s_idx}.raii")
                if any(r[0] == rid for r in cur_rstack):
                    _record_v(
                        "DOUBLE_ACQUIRE",
                        bid,
                        s_idx,
                        op,
                        trace_blks,
                        edge_tags,
                        {"resource": rid, "resource_kind": rkind},
                        f"Resource '{rid}' acquired at {_point_label(bid, s_idx)} while already live.",
                    )
                else:
                    if len(cur_rstack) >= MAX_RAII_RESOURCES:
                        raise OwnershipVerifierError(f"Active RAII resources exceed MAX_RAII_RESOURCES ({MAX_RAII_RESOURCES}).")
                    cur_rstack.append((rid, rkind, rscope, is_raii, _point_label(bid, s_idx)))
                    cur_released.discard(rid)

            elif op == "move_resource":
                src = _assert_nonempty_str(st.get("src"), f"{bid}:{s_idx}.src")
                dst = _assert_nonempty_str(st.get("dst", src), f"{bid}:{s_idx}.dst")
                dst_scope = _assert_nonempty_str(st.get("dst_scope", "caller"), f"{bid}:{s_idx}.dst_scope")
                match_idx = next((i for i, r in enumerate(cur_rstack) if r[0] == src), None)
                if match_idx is None:
                    _record_v(
                        "MOVE_OF_UNACQUIRED_OR_RELEASED_RESOURCE",
                        bid,
                        s_idx,
                        op,
                        trace_blks,
                        edge_tags,
                        {"resource": src},
                        f"Cannot move resource '{src}' at {_point_label(bid, s_idx)}: not currently live.",
                    )
                else:
                    rid, rkind, _, is_raii, acq_pt = cur_rstack.pop(match_idx)
                    if dst_scope != "caller":
                        cur_rstack.append((dst, rkind, dst_scope, is_raii, acq_pt))

            elif op in ("release", "drop"):
                rid = _assert_nonempty_str(st.get("resource"), f"{bid}:{s_idx}.resource")
                match_idx = next((i for i, r in enumerate(cur_rstack) if r[0] == rid), None)
                if match_idx is None:
                    vkind = "DOUBLE_RELEASE" if rid in cur_released else "RELEASE_UNACQUIRED"
                    _record_v(
                        vkind,
                        bid,
                        s_idx,
                        op,
                        trace_blks,
                        edge_tags,
                        {"resource": rid},
                        f"{vkind}: releasing '{rid}' at {_point_label(bid, s_idx)} which is not live.",
                    )
                else:
                    target_entry = cur_rstack[match_idx]
                    is_raii = target_entry[3]
                    if is_raii:
                        # Strict LIFO check across active RAII resources above `match_idx`
                        raii_above = [r[0] for r in cur_rstack[match_idx + 1:] if r[3]]
                        if raii_above:
                            expected_next = raii_above[-1]
                            _record_v(
                                "LIFO_ORDER_VIOLATION",
                                bid,
                                s_idx,
                                op,
                                trace_blks,
                                edge_tags,
                                {
                                    "resource": rid,
                                    "actual_drop": rid,
                                    "expected_next_drop": expected_next,
                                    "newer_live_raii_resources": raii_above,
                                    "active_stack": [r[0] for r in cur_rstack],
                                },
                                (
                                    f"Deterministic LIFO violation at {_point_label(bid, s_idx)}: "
                                    f"dropped '{rid}' before newer live RAII resource(s) {raii_above} "
                                    f"(expected '{expected_next}' next)."
                                ),
                            )
                    cur_rstack.pop(match_idx)
                    cur_released.add(rid)
                    cur_dtors.append(rid)

            elif op == "exit_scope":
                sc = _assert_nonempty_str(st.get("scope", cur_scopes[-1]), f"{bid}:{s_idx}.scope")
                do_auto = _assert_bool(st.get("auto_unwind", auto_unwind_default), f"{bid}:{s_idx}.auto_unwind")
                _unwind_scope_raii(sc, bid, s_idx, op, do_auto)
                if cur_scopes and cur_scopes[-1] == sc and len(cur_scopes) > 1:
                    cur_scopes.pop()
                elif sc in cur_scopes and sc != root_scope:
                    cur_scopes.remove(sc)

            elif op in ("break", "continue"):
                exit_sc = st.get("exit_scope")
                if exit_sc is not None:
                    sc_name = _assert_nonempty_str(exit_sc, f"{bid}:{s_idx}.exit_scope")
                    do_auto = _assert_bool(st.get("auto_unwind", auto_unwind_default), f"{bid}:{s_idx}.auto_unwind")
                    _unwind_scope_raii(sc_name, bid, s_idx, op, do_auto)
                    if sc_name in cur_scopes and sc_name != root_scope:
                        cur_scopes.remove(sc_name)
                if st.get("target") is not None:
                    next_edges.append((str(st["target"]).strip(), f"loop_{op}"))
                    terminated = True
                    break

            elif op in ("throw", "unwind"):
                if st.get("target") is not None:
                    next_edges.append((str(st["target"]).strip(), "exception_unwind"))
                else:
                    _finalize_exit("exception_unwind", bid, s_idx, op)
                terminated = True
                break

            elif op == "return":
                ek = _assert_nonempty_str(st.get("exit_kind", "normal_return"), f"{bid}:{s_idx}.exit_kind")
                _finalize_exit(ek, bid, s_idx, op)
                terminated = True
                break

            elif op == "goto":
                t = _assert_nonempty_str(st.get("target"), f"{bid}:{s_idx}.target")
                ek = _assert_nonempty_str(st.get("edge_kind", "normal"), f"{bid}:{s_idx}.edge_kind")
                next_edges.append((t, ek))
                terminated = True
                break

            elif op == "branch":
                targets = st.get("targets")
                if targets is None:
                    targets = [x for x in (st.get("true_target"), st.get("false_target")) if x is not None]
                for t in targets:
                    next_edges.append((str(t).strip(), "branch"))
                terminated = True
                break

        if not terminated:
            if not blk["succs"]:
                _finalize_exit("normal_return", bid, max(0, len(stmts) - 1), "implicit_return")
            else:
                for edge in blk["succs"]:
                    next_edges.append((edge["target"], edge["edge_kind"]))

        new_scopes_t = tuple(cur_scopes)
        new_rstack_t = tuple(cur_rstack)
        new_rel_s = frozenset(cur_released)
        for nxt_bid, e_kind in next_edges:
            if len(trace_blks) >= MAX_PATH_DEPTH:
                continue
            sig = _state_sig(new_scopes_t, new_rstack_t, e_kind)
            if sig in seen_per_block[nxt_bid]:
                continue
            if len(seen_per_block[nxt_bid]) >= MAX_SYMBOLIC_STATES_PER_BLOCK:
                cap_hit = True
                continue
            seen_per_block[nxt_bid].add(sig)
            worklist.append((
                nxt_bid,
                new_scopes_t,
                new_rstack_t,
                new_rel_s,
                list(cur_dtors),
                trace_blks + [nxt_bid],
                edge_tags + [e_kind],
            ))

    by_kind: dict[str, int] = {}
    for v in violations:
        by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1

    leak_kinds = {"RESOURCE_LEAK_ON_EXIT", "SCOPE_EXIT_RESOURCE_LEAK", "RAW_HANDLE_LEAK_ON_SCOPE_EXIT"}
    all_leak_free = not any(v["kind"] in leak_kinds for v in violations)
    all_lifo = not any(v["kind"] == "LIFO_ORDER_VIOLATION" for v in violations)
    raii_safe = len(violations) == 0 and not cap_hit and len(exit_paths) > 0

    return {
        "ok": True,
        "action": "raii_resource_scope_verifier",
        "mode": mode,
        "raii_safe": raii_safe,
        "all_paths_leak_free": all_leak_free,
        "all_paths_lifo_ordered": all_lifo,
        "violation_count": len(violations),
        "violations_by_kind": by_kind,
        "violations": violations,
        "exit_paths_verified": len(exit_paths),
        "exit_paths": exit_paths,
        "analysis_summary": {
            "entry": entry_block,
            "block_count": len(ordered_blocks),
            "states_explored": states_explored,
            "state_cap_hit": cap_hit,
        },
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def raii_resource_scope_verifier_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"blocks", "entry", "mode", "root_scope", "max_states"}),
        "raii_resource_scope_verifier",
    )
    if "blocks" not in params:
        raise OwnershipVerifierError("Missing required parameter 'blocks' for raii_resource_scope_verifier.")
    return raii_resource_scope_verifier(
        params["blocks"],
        entry=params.get("entry"),
        mode=params.get("mode", "verify"),
        root_scope=params.get("root_scope", "fn_root"),
        max_states=params.get("max_states", MAX_TOTAL_EXPLORED_STATES),
    )


# ===========================================================================
# 16-Invariant Certification Suite & SHA-256 Receipt Sealer / Verifier
# ===========================================================================


def _build_and_sign_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    payload_sha = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return receipt


def verify_certification_receipt(path_or_doc: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify SHA-256 integrity, Owner-Sovereign contract, and invariant count."""
    if isinstance(path_or_doc, Mapping):
        doc = dict(path_or_doc)
    else:
        p = Path(path_or_doc)
        if not p.is_file():
            return {"ok": False, "verified": False, "error": f"Receipt file not found: {p}"}
        doc = json.loads(p.read_text(encoding="utf-8"))

    if not isinstance(doc, Mapping) or not isinstance(doc.get("payload"), Mapping):
        return {"ok": False, "verified": False, "error": "Malformed receipt structure."}

    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    expected_payload_sha = _canonical_sha256(doc["payload"])
    expected_receipt_sha = _canonical_sha256(doc)

    payload_ok = hmac.compare_digest(claimed_payload_sha, expected_payload_sha)
    receipt_ok = hmac.compare_digest(claimed_receipt_sha, expected_receipt_sha)
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_ok = (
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
        "payload_sha256": claimed_payload_sha,
        "receipt_sha256": claimed_receipt_sha,
    }


def certify_rust_cpp_ownership_borrow_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute full 16-invariant formal verification suite and optionally seal
    a SHA-256 signed certification receipt JSON.
    """
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # --- INV 01: NLL sequential reborrow valid while lexical falsely rejects ---
    r_nll_seq = nll_borrow_checker_polonius(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "alloc", "var": "x"},
                    {"op": "borrow_mut", "dst": "r1", "src": "x", "loan_id": "L1"},
                    {"op": "write", "path": "*r1"},
                    {"op": "use", "var": "r1"},
                    # r1 is DEAD here under NLL, still alive under lexical scope!
                    {"op": "borrow_mut", "dst": "r2", "src": "x", "loan_id": "L2"},
                    {"op": "write", "path": "*r2"},
                    {"op": "use", "var": "r2"},
                    {"op": "return"},
                ],
            }
        ],
    )
    checks["inv01_nll_sequential_reborrow_valid_and_lexical_false_positive_proved"] = bool(
        r_nll_seq["nll_valid"] is True
        and r_nll_seq["lexical_valid"] is False
        and r_nll_seq["nll_proves_lexical_false_positive"] is True
        and any(v["loan_id"] == "L1" for v in r_nll_seq["lexical_violations"])
    )

    # --- INV 02: Polonius NLL Problem Case #3 (conditional return of &mut) ---
    r_polonius_pc3 = nll_borrow_checker_polonius(
        vars_decl={"map": {"param": True}, "found": {"param": True, "copy": True}},
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "borrow_mut", "dst": "v", "src": "map", "loan_id": "L_map"},
                    {"op": "branch", "cond": "found", "targets": ["bb_some", "bb_none"]},
                ],
            },
            {
                "id": "bb_some",
                "stmts": [
                    {"op": "return", "var": "v"},
                ],
            },
            {
                "id": "bb_none",
                "stmts": [
                    # v is NOT used on bb_none, so Polonius drops L_map on this arm!
                    {"op": "write", "var": "map"},
                    {"op": "borrow_mut", "dst": "v2", "src": "map", "loan_id": "L_map2"},
                    {"op": "return", "var": "v2"},
                ],
            },
        ],
    )
    checks["inv02_nll_polonius_conditional_return_problem_case3_valid"] = bool(
        r_polonius_pc3["nll_valid"] is True
        and r_polonius_pc3["lexical_valid"] is False
        and r_polonius_pc3["nll_proves_lexical_false_positive"] is True
    )

    # --- INV 03: NLL exclusive &mut conflict, mutation while borrowed, UAM across loop, disjoint fields ---
    r_mut_conflict = nll_borrow_checker_polonius(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "alloc", "var": "x"},
                    {"op": "borrow_mut", "dst": "r1", "src": "x", "loan_id": "L_mut1"},
                    {"op": "borrow_shared", "dst": "r2", "src": "x", "loan_id": "L_sh2"},
                    {"op": "use", "vars": ["r1", "r2"]},
                    {"op": "return"},
                ],
            }
        ],
    )
    r_write_borrowed = nll_borrow_checker_polonius(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "alloc", "var": "x"},
                    {"op": "borrow_shared", "dst": "r", "src": "x", "loan_id": "L_sh"},
                    {"op": "write", "var": "x"},
                    {"op": "use", "var": "r"},
                    {"op": "return"},
                ],
            }
        ],
    )
    r_loop_uam = nll_borrow_checker_polonius(
        vars_decl={"cond": {"param": True, "copy": True}},
        blocks=[
            {"id": "bb0", "stmts": [{"op": "alloc", "var": "s"}], "succs": ["bb_hdr"]},
            {"id": "bb_hdr", "stmts": [{"op": "branch", "cond": "cond", "targets": ["bb_body", "bb_exit"]}]},
            {"id": "bb_body", "stmts": [{"op": "move", "dst": "t", "src": "s"}, {"op": "use", "var": "t"}], "succs": ["bb_hdr"]},
            {"id": "bb_exit", "stmts": [{"op": "return"}]},
        ],
    )
    r_disjoint_fields = nll_borrow_checker_polonius(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "alloc", "var": "s"},
                    {"op": "borrow_mut", "dst": "ra", "src": "s.a", "loan_id": "La"},
                    {"op": "borrow_mut", "dst": "rb", "src": "s.b", "loan_id": "Lb"},
                    {"op": "write", "path": "*ra"},
                    {"op": "write", "path": "*rb"},
                    {"op": "use", "vars": ["ra", "rb"]},
                    {"op": "return"},
                ],
            }
        ],
    )
    checks["inv03_nll_exclusive_mut_aliasing_mutation_while_borrowed_and_uam_witnesses"] = bool(
        not r_mut_conflict["nll_valid"]
        and any(
            v["kind"] == "EXCLUSIVE_MUT_ALIASING_CONFLICT" and v["loan_id"] == "L_mut1" and v["live_path"] == "x"
            for v in r_mut_conflict["violations"]
        )
        and not r_write_borrowed["nll_valid"]
        and any(
            v["kind"] == "MUTATION_WHILE_BORROWED" and v["loan_id"] == "L_sh" and v["live_path"] == "x"
            for v in r_write_borrowed["violations"]
        )
        and not r_loop_uam["nll_valid"]
        and any(v["kind"] == "USE_AFTER_MOVE" and v["live_path"] == "s" for v in r_loop_uam["violations"])
        and r_disjoint_fields["nll_valid"] is True
    )

    # --- INV 04: C++ direct UAF, aliased UAF, conditional double-free traces ---
    r_cpp_uaf_df = cpp_uaf_double_free_leak_analyzer(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "malloc", "dst": "p", "alloc_id": "H_buf"},
                    {"op": "alias", "dst": "q", "src": "p"},
                    {"op": "branch", "cond": "err", "true_target": "bb_err", "false_target": "bb_ok"},
                ],
            },
            {
                "id": "bb_err",
                "stmts": [
                    {"op": "free", "var": "p"},
                    {"op": "read", "var": "q"},  # Aliased UAF!
                    {"op": "goto", "target": "bb_merge"},
                ],
            },
            {
                "id": "bb_ok",
                "stmts": [
                    {"op": "read", "var": "q"},
                    {"op": "goto", "target": "bb_merge"},
                ],
            },
            {
                "id": "bb_merge",
                "stmts": [
                    {"op": "free", "var": "p"},  # Double-free on bb0->bb_err->bb_merge!
                    {"op": "return"},
                ],
            },
        ],
    )
    checks["inv04_cpp_uaf_and_aliased_double_free_concrete_traces"] = bool(
        r_cpp_uaf_df["memory_safe"] is False
        and any(
            v["kind"] == "USE_AFTER_FREE" and v["cfg_trace"] == ["bb0", "bb_err"] and v["object_id"] == "H_buf"
            for v in r_cpp_uaf_df["violations"]
        )
        and any(
            v["kind"] == "DOUBLE_FREE" and v["cfg_trace"] == ["bb0", "bb_err", "bb_merge"] and v["object_id"] == "H_buf"
            for v in r_cpp_uaf_df["violations"]
        )
    )

    # --- INV 05: C++ leak on early error path, dangling stack return, uninit read, AND path-sensitive zero-FP ---
    r_cpp_leak_dang = cpp_uaf_double_free_leak_analyzer(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "decl_uninit", "var": "u"},
                    {"op": "read", "var": "u"},
                    {"op": "malloc", "dst": "p", "alloc_id": "H_leak"},
                    {"op": "stack_alloc", "var": "local_arr"},
                    {"op": "addr_of", "dst": "sp", "src": "local_arr"},
                    {"op": "branch", "cond": "fail", "true_target": "bb_early", "false_target": "bb_clean"},
                ],
            },
            {
                "id": "bb_early",
                "stmts": [
                    # Leaks H_leak AND returns dangling pointer to local_arr!
                    {"op": "return", "var": "sp"},
                ],
            },
            {
                "id": "bb_clean",
                "stmts": [
                    {"op": "free", "var": "p"},
                    {"op": "return"},
                ],
            },
        ],
    )
    r_cpp_path_sens = cpp_uaf_double_free_leak_analyzer(
        blocks=[
            {
                "id": "bb0",
                "stmts": [{"op": "branch", "cond": "alloc_flag", "true_target": "bb_a", "false_target": "bb_mid"}],
            },
            {
                "id": "bb_a",
                "stmts": [{"op": "malloc", "dst": "p", "alloc_id": "H_cond"}],
                "succs": ["bb_mid"],
            },
            {
                "id": "bb_mid",
                "stmts": [{"op": "branch", "cond": "alloc_flag", "true_target": "bb_f", "false_target": "bb_end"}],
            },
            {
                "id": "bb_f",
                "stmts": [{"op": "free", "var": "p"}],
                "succs": ["bb_end"],
            },
            {
                "id": "bb_end",
                "stmts": [{"op": "return"}],
            },
        ],
    )
    checks["inv05_cpp_leak_on_early_error_path_dangling_stack_return_and_uninit_read"] = bool(
        r_cpp_leak_dang["memory_safe"] is False
        and r_cpp_leak_dang["violations_by_kind"].get("UNINITIALIZED_READ", 0) >= 1
        and r_cpp_leak_dang["violations_by_kind"].get("MEMORY_LEAK", 0) >= 1
        and r_cpp_leak_dang["violations_by_kind"].get("DANGLING_POINTER_RETURN", 0) >= 1
        and r_cpp_path_sens["memory_safe"] is True
        and r_cpp_path_sens["analysis_summary"]["infeasible_edges_pruned"] >= 2
    )

    # --- INV 06: Andersen points-to fixed point, field-sensitivity, and noalias SIMD cert ---
    r_andersen = aliasing_and_points_to_andersen(
        constraints=[
            {"op": "addr_of", "dst": "a", "src": "buf_a"},
            {"op": "addr_of", "dst": "b", "src": "buf_b"},
            {"op": "addr_of", "dst": "out", "src": "buf_out"},
            {"op": "addr_of", "dst": "sptr", "src": "pair_obj"},
            {"op": "gep", "dst": "f0", "src": "sptr", "field": "x"},
            {"op": "gep", "dst": "f1", "src": "sptr", "field": "y"},
            {"op": "addr_of", "dst": "pp", "src": "slot"},
            {"op": "store", "dst": "pp", "src": "a"},
            {"op": "load", "dst": "alias_a", "src": "pp"},
        ],
        queries=[
            {"p": "a", "q": "b"},
            {"p": "f0", "q": "f1"},
            {"p": "a", "q": "alias_a"},
            {"p": "sptr", "q": "f0"},
        ],
        restrict_groups=[
            ["a", "b", "out"],
            ["a", "alias_a"],
        ],
    )
    qmap = {(q["p"], q["q"]): q for q in r_andersen["query_results"]}
    checks["inv06_andersen_points_to_fixed_point_and_noalias_simd_certification"] = bool(
        r_andersen["fixed_point_verified"] is True
        and qmap[("a", "b")]["noalias_legal"] is True
        and qmap[("f0", "f1")]["noalias_legal"] is True
        and qmap[("a", "alias_a")]["may_alias"] is True
        and len(qmap[("a", "alias_a")]["overlap_witnesses"][0]["derivation_q"]) >= 1
        and qmap[("sptr", "f0")]["may_alias"] is True
        and r_andersen["restrict_groups"][0]["noalias_legal"] is True
        and r_andersen["restrict_groups"][1]["noalias_legal"] is False
    )

    # --- INV 07: Rust Send/Sync trait closure matrix + witness paths ---
    r_traits = send_sync_data_race_checker(
        type_defs={
            "SafeNode": {"kind": "struct", "fields": {"val": "i32", "next": "Option<Box<SafeNode>>"}},
            "BadServer": {"kind": "struct", "fields": {"cache": "Arc<RefCell<String>>"}},
        },
        type_checks=[
            {"name": "arc_mutex_i32", "type": "Arc<Mutex<i32>>", "require_send": True, "require_sync": True},
            {"name": "arc_refcell_i32", "type": "Arc<RefCell<i32>>", "require_send": True, "require_sync": True},
            {"name": "mutex_refcell_i32", "type": "Mutex<RefCell<i32>>", "require_send": True, "require_sync": True},
            {"name": "rwlock_refcell_i32", "type": "RwLock<RefCell<i32>>", "require_send": True, "require_sync": True},
            {"name": "mutex_rc_i32", "type": "Mutex<Rc<i32>>", "require_send": True, "require_sync": False},
            {"name": "mutex_guard_i32", "type": "MutexGuard<i32>", "require_send": True, "require_sync": False},
            {"name": "safe_recursive_node", "type": "SafeNode", "require_send": True, "require_sync": True},
            {"name": "bad_server", "type": "BadServer", "require_send": True, "require_sync": False},
        ],
    )
    tmap = {tc["name"]: tc for tc in r_traits["trait_checks"]}
    checks["inv07_rust_send_sync_trait_closure_matrix_and_witness_paths"] = bool(
        tmap["arc_mutex_i32"]["is_send"] is True and tmap["arc_mutex_i32"]["is_sync"] is True
        and tmap["arc_refcell_i32"]["is_send"] is False and tmap["arc_refcell_i32"]["is_sync"] is False
        and tmap["mutex_refcell_i32"]["is_send"] is True and tmap["mutex_refcell_i32"]["is_sync"] is True
        and tmap["rwlock_refcell_i32"]["is_send"] is True and tmap["rwlock_refcell_i32"]["is_sync"] is False
        and tmap["mutex_rc_i32"]["is_send"] is False and tmap["mutex_rc_i32"]["is_sync"] is False
        and tmap["mutex_guard_i32"]["is_send"] is False and tmap["mutex_guard_i32"]["is_sync"] is True
        and tmap["safe_recursive_node"]["is_send"] is True and tmap["safe_recursive_node"]["is_sync"] is True
        and tmap["bad_server"]["is_send"] is False and len(tmap["bad_server"]["send_failure_witness"]) >= 2
    )

    # --- INV 08: Lockset cross-thread data race, AB-BA lock inversion, and protected race-free ---
    r_race_bad = send_sync_data_race_checker(
        threads=[
            {
                "id": "T1",
                "events": [
                    {"op": "lock", "lock": "mu_a"},
                    {"op": "write", "target": "shared_x", "point": "T1:w"},
                    {"op": "lock", "lock": "mu_b"},
                    {"op": "unlock", "lock": "mu_b"},
                    {"op": "unlock", "lock": "mu_a"},
                ],
            },
            {
                "id": "T2",
                "events": [
                    {"op": "lock", "lock": "mu_b"},
                    {"op": "read", "target": "shared_x", "point": "T2:r"},
                    {"op": "lock", "lock": "mu_a"},
                    {"op": "unlock", "lock": "mu_a"},
                    {"op": "unlock", "lock": "mu_b"},
                ],
            },
        ],
    )
    r_race_good = send_sync_data_race_checker(
        threads=[
            {
                "id": "T1",
                "events": [
                    {"op": "lock", "lock": "mu_shared"},
                    {"op": "write", "target": "shared_x"},
                    {"op": "unlock", "lock": "mu_shared"},
                ],
            },
            {
                "id": "T2",
                "events": [
                    {"op": "lock", "lock": "mu_shared"},
                    {"op": "read", "target": "shared_x"},
                    {"op": "unlock", "lock": "mu_shared"},
                ],
            },
        ],
    )
    checks["inv08_lockset_cross_thread_data_race_and_protected_race_free_proof"] = bool(
        r_race_bad["data_race_free"] is False
        and r_race_bad["data_race_count"] == 1
        and r_race_bad["data_races"][0]["lockset_intersection"] == []
        and r_race_bad["deadlock_order_free"] is False
        and r_race_good["concurrency_safe"] is True
        and r_race_good["data_race_count"] == 0
    )

    # --- INV 09: RAII deterministic LIFO across normal, early-return, exception, loop-break ---
    r_raii_ok = raii_resource_scope_verifier(
        blocks=[
            {
                "id": "bb_entry",
                "stmts": [
                    {"op": "acquire", "resource": "file_fd", "kind": "file"},
                    {"op": "acquire", "resource": "gpu_buf", "kind": "gpu_buffer"},
                    {"op": "branch", "targets": ["bb_loop", "bb_early"]},
                ],
            },
            {
                "id": "bb_early",
                "stmts": [
                    {"op": "release", "resource": "gpu_buf"},
                    {"op": "release", "resource": "file_fd"},
                    {"op": "return", "exit_kind": "early_return"},
                ],
            },
            {
                "id": "bb_loop",
                "stmts": [
                    {"op": "enter_scope", "scope": "loop_s"},
                    {"op": "acquire", "resource": "mu_guard", "kind": "mutex_lock", "scope": "loop_s"},
                    {"op": "branch", "targets": ["bb_throw_path", "bb_break_path", "bb_normal_end"]},
                ],
            },
            {
                "id": "bb_throw_path",
                "stmts": [
                    {"op": "throw", "target": "bb_unwind"},
                ],
            },
            {
                "id": "bb_unwind",
                "stmts": [
                    {"op": "release", "resource": "mu_guard"},
                    {"op": "exit_scope", "scope": "loop_s"},
                    {"op": "release", "resource": "gpu_buf"},
                    {"op": "release", "resource": "file_fd"},
                    {"op": "return", "exit_kind": "exception_unwind"},
                ],
            },
            {
                "id": "bb_break_path",
                "stmts": [
                    {"op": "release", "resource": "mu_guard"},
                    {"op": "break", "exit_scope": "loop_s", "target": "bb_after_loop"},
                ],
            },
            {
                "id": "bb_normal_end",
                "stmts": [
                    {"op": "release", "resource": "mu_guard"},
                    {"op": "exit_scope", "scope": "loop_s"},
                    {"op": "goto", "target": "bb_after_loop"},
                ],
            },
            {
                "id": "bb_after_loop",
                "stmts": [
                    {"op": "release", "resource": "gpu_buf"},
                    {"op": "release", "resource": "file_fd"},
                    {"op": "return", "exit_kind": "normal_return"},
                ],
            },
        ],
        mode="verify",
    )
    checks["inv09_raii_lifo_destructor_order_across_normal_early_return_exception_loop_break"] = bool(
        r_raii_ok["raii_safe"] is True
        and r_raii_ok["all_paths_leak_free"] is True
        and r_raii_ok["all_paths_lifo_ordered"] is True
        and r_raii_ok["exit_paths_verified"] >= 4
    )

    # --- INV 10: RAII detects LIFO order violation and exception handle leak ---
    r_raii_bad_lifo = raii_resource_scope_verifier(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "acquire", "resource": "r_first", "kind": "lock"},
                    {"op": "acquire", "resource": "r_second", "kind": "gpu_buffer"},
                    {"op": "release", "resource": "r_first"},  # Out-of-order!
                    {"op": "release", "resource": "r_second"},
                    {"op": "return"},
                ],
            }
        ],
        mode="verify",
    )
    r_raii_raw_leak = raii_resource_scope_verifier(
        blocks=[
            {
                "id": "bb0",
                "stmts": [
                    {"op": "acquire", "resource": "raii_lock", "kind": "mutex_lock", "raii": True},
                    {"op": "acquire", "resource": "raw_cuda_mem", "kind": "gpu_buffer", "raii": False},
                    {"op": "throw"},
                ],
            }
        ],
        mode="synthesize_and_verify",
    )
    checks["inv10_raii_detects_out_of_order_drop_and_exception_handle_leak"] = bool(
        r_raii_bad_lifo["all_paths_lifo_ordered"] is False
        and r_raii_bad_lifo["violations_by_kind"].get("LIFO_ORDER_VIOLATION", 0) == 1
        and r_raii_raw_leak["all_paths_leak_free"] is False
        and any(v.get("resource") == "raw_cuda_mem" for v in r_raii_raw_leak["violations"])
        and "raii_lock" in r_raii_raw_leak["exit_paths"][0]["destructor_order"]
    )

    # --- INV 11: Cross-engine Andersen -> Data Race integration ---
    r_cross = send_sync_data_race_checker(
        andersen_constraints=[
            {"op": "addr_of", "dst": "p_orig", "src": "shared_tensor"},
            {"op": "addr_of", "dst": "slot_ptr", "src": "slot"},
            {"op": "store", "dst": "slot_ptr", "src": "p_orig"},
            {"op": "load", "dst": "p_alias", "src": "slot_ptr"},
        ],
        threads=[
            {"id": "WorkerA", "accesses": [{"location": "p_orig", "mode": "write", "locks_held": []}]},
            {"id": "WorkerB", "accesses": [{"location": "p_alias", "mode": "read", "locks_held": []}]},
        ],
    )
    checks["inv11_cross_engine_andersen_into_data_race_integration"] = bool(
        r_cross["andersen_integration"] is not None
        and r_cross["andersen_integration"]["fixed_point_verified"] is True
        and r_cross["data_race_count"] == 1
        and "shared_tensor" in r_cross["data_races"][0]["shared_memory_locations"]
    )

    # --- INV 12: Adversarial fuzzer contract (fail-closed, NaN, path traversal, caps, latency) ---
    adv_probes: list[Any] = [
        None,
        "",
        "{invalid json",
        {"action": "nonexistent_action"},
        {"action": "nll_borrow_checker_polonius", "params": {"blocks": [], "extra_nan": float("nan")}},
        {"action": "nll_borrow_checker_polonius", "params": {"blocks": [{"id": "b0", "stmts": [], "succs": ["missing"]}]}},
        {"action": "cpp_uaf_double_free_leak_analyzer", "params": {"blocks": [{"id": "b0", "stmts": [{"op": "bogus"}]}]}},
        {"action": "aliasing_and_points_to_andersen", "params": {"constraints": [{"op": "gep", "dst": "a", "src": "b"}]}},
        {"action": "send_sync_data_race_checker", "params": {}},
        {"action": "raii_resource_scope_verifier", "params": {"blocks": [{"id": "b0", "stmts": []}], "mode": "bad"}},
        {"action": "certify_rust_cpp_ownership_borrow_suite", "params": {"out_path": "../escape.json"}},
        {"action": "nll_borrow_checker_polonius", "params": {"blocks": [{"id": "b0\x00", "stmts": []}]}},
    ]
    adv_rejected = 0
    max_probe_ms = 0.0
    for probe in adv_probes:
        tp0 = time.perf_counter()
        out_p = dispatch_rust_cpp_ownership_borrow_oracle(probe)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        if dt_ms > max_probe_ms:
            max_probe_ms = dt_ms
        if isinstance(out_p, dict) and out_p.get("ok") is False and out_p.get("base_weight_mutation") == 0.0:
            adv_rejected += 1
    checks["inv12_fuzzer_contract_fail_closed_nan_traversal_caps_and_latency"] = bool(
        adv_rejected == len(adv_probes) and max_probe_ms < 50.0
    )

    # --- INV 13: Strict finite JSON & bit-exact determinism ---
    det_a = _strict_dumps(r_nll_seq)
    det_b = _strict_dumps(
        nll_borrow_checker_polonius(
            blocks=[
                {
                    "id": "bb0",
                    "stmts": [
                        {"op": "alloc", "var": "x"},
                        {"op": "borrow_mut", "dst": "r1", "src": "x", "loan_id": "L1"},
                        {"op": "write", "path": "*r1"},
                        {"op": "use", "var": "r1"},
                        {"op": "borrow_mut", "dst": "r2", "src": "x", "loan_id": "L2"},
                        {"op": "write", "path": "*r2"},
                        {"op": "use", "var": "r2"},
                        {"op": "return"},
                    ],
                }
            ],
        )
    )
    det_c1 = _strict_dumps(r_andersen)
    det_c2 = _strict_dumps(
        aliasing_and_points_to_andersen(
            constraints=[
                {"op": "addr_of", "dst": "a", "src": "buf_a"},
                {"op": "addr_of", "dst": "b", "src": "buf_b"},
                {"op": "addr_of", "dst": "out", "src": "buf_out"},
                {"op": "addr_of", "dst": "sptr", "src": "pair_obj"},
                {"op": "gep", "dst": "f0", "src": "sptr", "field": "x"},
                {"op": "gep", "dst": "f1", "src": "sptr", "field": "y"},
                {"op": "addr_of", "dst": "pp", "src": "slot"},
                {"op": "store", "dst": "pp", "src": "a"},
                {"op": "load", "dst": "alias_a", "src": "pp"},
            ],
            queries=[
                {"p": "a", "q": "b"},
                {"p": "f0", "q": "f1"},
                {"p": "a", "q": "alias_a"},
                {"p": "sptr", "q": "f0"},
            ],
            restrict_groups=[
                ["a", "b", "out"],
                ["a", "alias_a"],
            ],
        )
    )
    checks["inv13_strict_finite_json_and_bit_exact_determinism"] = bool(det_a == det_b and det_c1 == det_c2)

    # --- INV 14: OpenAI tool schema & defensive copy immutability ---
    sc_copy = get_openai_tool_schema()
    sc_fn = sc_copy["function"]
    enum_acts = sc_fn["parameters"]["properties"]["action"]["enum"]
    sc_fn["name"] = "mutated_copy"
    checks["inv14_openai_tool_schema_and_defensive_copy_contract"] = bool(
        RUST_CPP_OWNERSHIP_BORROW_SCHEMA["function"]["name"] == TOOL_NAME
        and TOOL_NUMBER == 137
        and ENGINE_NUMBER == 91
        and SCHEMA_VERSION == "exocore.rust_cpp_ownership_borrow.v1"
        and all(act in enum_acts for act in VALID_ACTIONS)
    )

    # --- INV 15: Owner-Sovereign contract & zero weight mutation ---
    osc = owner_sovereign_contract()
    checks["inv15_owner_sovereign_zero_weight_mutation_and_pure_stdlib_numpy"] = bool(
        validate_owner_sovereign_contract(osc) and osc["base_weight_mutation"] == 0.0
    )

    # --- INV 16: Receipt SHA-256 tamper-detection self-verification ---
    mini_payload = {
        "all_invariants_passed": True,
        "invariants_passed": 12,
        "invariants_total": 12,
        "base_weight_mutation": 0.0,
    }
    mini_receipt = _build_and_sign_receipt(mini_payload)
    tampered_receipt = copy.deepcopy(mini_receipt)
    tampered_receipt["payload"]["invariants_passed"] = 99
    checks["inv16_receipt_canonical_sha256_self_integrity"] = bool(
        verify_certification_receipt(mini_receipt)["verified"] is True
        and verify_certification_receipt(tampered_receipt)["verified"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    payload: dict[str, Any] = {
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module_version": MODULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": {
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "nll_seq_proves_lexical_fp": r_nll_seq["nll_proves_lexical_false_positive"],
            "nll_polonius_pc3_proves_lexical_fp": r_polonius_pc3["nll_proves_lexical_false_positive"],
            "cpp_path_sensitive_pruned_edges": r_cpp_path_sens["analysis_summary"]["infeasible_edges_pruned"],
            "andersen_fixed_point_verified": r_andersen["fixed_point_verified"],
            "andersen_iterations": r_andersen["iterations"],
            "send_sync_matrix_checks": len(r_traits["trait_checks"]),
            "cross_engine_andersen_races_caught": r_cross["data_race_count"],
            "raii_exit_paths_verified": r_raii_ok["exit_paths_verified"],
            "adversarial_probes_rejected": f"{adv_rejected}/{len(adv_probes)}",
            "adversarial_max_probe_ms": round(max_probe_ms, 3),
        },
    }
    receipt = _build_and_sign_receipt(payload)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ===========================================================================
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ===========================================================================

RUST_CPP_OWNERSHIP_BORROW_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #137 / Super-Engine #91: Rust/C++ Non-Lexical Lifetimes (NLL) / Polonius "
            "CFG Borrow Checker with Lexical False-Positive Comparison; Path-Sensitive Symbolic "
            "C/C++ Heap/Stack Typestate Analyzer (UAF, Double-Free, Leak, Dangling Return, Uninit); "
            "Exact Andersen Inclusion-Based Field-Sensitive Points-To & restrict/noalias SIMD "
            "Certification; Rust Send/Sync Coinductive Trait Closure & Eraser Lockset Data-Race / "
            "Deadlock Checker; and Deterministic LIFO RAII Multi-Exit Scope Verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Ownership, borrow-graph, points-to, concurrency, or RAII action to execute.",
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

OPENAI_TOOL_SCHEMA = RUST_CPP_OWNERSHIP_BORROW_SCHEMA
TOOL_SCHEMA = RUST_CPP_OWNERSHIP_BORROW_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a defensive deep copy of the OpenAI tool schema."""
    return copy.deepcopy(RUST_CPP_OWNERSHIP_BORROW_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def dispatch_rust_cpp_ownership_borrow_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed single-argument dispatcher for Tool #137 / Super-Engine #91."""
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

        if action_name == "nll_borrow_checker_polonius":
            res = nll_borrow_checker_polonius_action(p_dict)
        elif action_name == "cpp_uaf_double_free_leak_analyzer":
            res = cpp_uaf_double_free_leak_analyzer_action(p_dict)
        elif action_name == "aliasing_and_points_to_andersen":
            res = aliasing_and_points_to_andersen_action(p_dict)
        elif action_name == "send_sync_data_race_checker":
            res = send_sync_data_race_checker_action(p_dict)
        elif action_name == "raii_resource_scope_verifier":
            res = raii_resource_scope_verifier_action(p_dict)
        else:
            _validate_allowed_keys(
                p_dict, frozenset({"out_path", "seed"}), "certify_rust_cpp_ownership_borrow_suite"
            )
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_rust_cpp_ownership_borrow_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_rust_cpp_ownership_borrow_suite",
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
    except (OwnershipVerifierError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_rust_cpp_ownership_borrow_oracle = dispatch_rust_cpp_ownership_borrow_oracle
run_tool = dispatch_rust_cpp_ownership_borrow_oracle
execute_tool = dispatch_rust_cpp_ownership_borrow_oracle
certify_oracle = certify_rust_cpp_ownership_borrow_oracle


# ===========================================================================
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ===========================================================================


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-49C — Tool #137 / Super-Engine #91: Rust/C++ Non-Lexical Lifetimes (NLL) "
            "Ownership, Borrow-Graph & Memory-Safety Static Witness Verifier."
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
        help="Run full 16-invariant certification and seal audits/rust_cpp_ownership_borrow_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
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
        receipt = certify_rust_cpp_ownership_borrow_oracle(out_path=out_p, seed=args.seed)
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
        receipt = certify_rust_cpp_ownership_borrow_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps({
            "ok": receipt["payload"]["all_invariants_passed"],
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "summary": receipt["payload"]["summary"],
            "receipt_sha256": receipt["receipt_sha256"],
        }, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action value.", code="MISSING_ACTION"), indent=2))
            return 2
        res = dispatch_rust_cpp_ownership_borrow_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "RUST_CPP_OWNERSHIP_BORROW_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "OwnershipVerifierError",
    "nll_borrow_checker_polonius",
    "cpp_uaf_double_free_leak_analyzer",
    "aliasing_and_points_to_andersen",
    "send_sync_data_race_checker",
    "raii_resource_scope_verifier",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "get_openai_tool_schema",
    "dispatch_rust_cpp_ownership_borrow_oracle",
    "run_rust_cpp_ownership_borrow_oracle",
    "run_tool",
    "execute_tool",
    "certify_rust_cpp_ownership_borrow_oracle",
    "certify_oracle",
    "verify_certification_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
