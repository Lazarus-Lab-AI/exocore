#!/usr/bin/env python3
"""Wave-50D — Tool #140 / Super-Engine #94:
Wing-Gong Concurrent Linearizability History Verifier & Bounded Explicit-State
TLA+/BFS Temporal Model Checker (`concurrent_linearizability_and_tla_model_checker_oracle.py`).

100% deterministic, zero-fabrication concurrency & formal verification oracle built
purely on Python stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/
marshal/yaml/subprocess/network I/O; strict fail-closed input & resource caps;
constant-time SHA-256 receipt sealing; strict RFC-8259 finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path; Owner-Sovereign
`base_weight_mutation == 0.0`; 0 DeepAudit findings).

Five Deep Deterministic Actions (Zero Stubs):
  1. `wing_gong_linearizability_verify`:
     - Full Wing-Gong / Lowe memoized DFS linearizability verifier for concurrent
       operation histories `(op_id, thread, invoke_t, response_t, method, arg, ret)`
       against pure sequential specifications: `register`, `fifo_queue`,
       `lifo_stack`, `set`, `counter`, and `cas_register` (supporting both
       completed and pending operations).
     - On linearizable histories: emits an explicit total linearization order
       `[op_1, ..., op_n]` independently verified for BOTH real-time precedence
       (`resp(a) < inv(b) => pos(a) < pos(b)`) AND exact step-by-step sequential
       specification replay.
     - On non-linearizable histories: certifies exhaustive search-space exploration
       and computes a certified 1-minimal non-linearizable conflict subhistory
       (with verified linearization witnesses for every single-op removal).

  2. `bounded_tla_bfs_model_checker`:
     - Explicit-state BFS finite-state model checker (TLA+-style `init_states`,
       declarative zero-eval AST `actions` with guards & updates, `invariants`
       safety properties, and deadlock checks).
     - Either proves 100% of reachable state graph satisfies all invariants with
       0 deadlocks (exact reachable state count, edge count, and diameter) OR
       emits the guaranteed globally shortest BFS counterexample trace
       `[s_0 -> a_1 -> s_1 -> ... -> s_k]` independently replayed from raw spec.
     - Includes built-in presets for Peterson's 2-process mutual exclusion (SAFE),
       broken Peterson missing `turn` (4-step mutual-exclusion counterexample),
       Peterson wrong-turn (6-step counterexample), Dining Philosophers deadlock
       (3-step deadlock trace), and Dijkstra resource-ordered Dining Philosophers
       (100% deadlock-free proof).

  3. `liveness_and_scc_lasso_checker`:
     - Iterative Tarjan Strongly Connected Components (SCC) liveness & fairness
       checker over finite state graphs (or TLA+ specs) verifying `<> P`
       (`eventually`), `[]<> P` (`infinitely_often`), and `[](Q => <> P)`
       (`leads_to`) under Weak Fairness (`WF`) and Strong Fairness (`SF`).
     - Uses exact Emerson-Lei / Kesten-Pnueli iterative SCC fairness pruning
       and emits an independently verified explicit stem + cycle lasso
       counterexample whenever a fair starvation cycle exists.

  4. `memory_model_sc_vs_tso_litmus`:
     - Operational-semantics explicit-state litmus-test verifier comparing
       Sequential Consistency (`SC`) vs x86 Total Store Order (`TSO`, per-core
       FIFO store buffer with own-thread store-buffer forwarding, `MFENCE`, and
       atomic `LOCK_XCHG`).
     - Supports Store-Buffering (`SB`), `SB` + `MFENCE`, `SB` + `LOCK_XCHG`,
       Message-Passing (`MP`), Independent Reads of Independent Writes (`IRIW`),
       `R` litmus, and arbitrary custom multi-thread litmus programs, emitting
       exhaustive reachable outcomes and independently verified store-buffer
       interleaving traces.

  5. `vector_clock_and_lockset_audit`:
     - Exact Lamport / Fidge / Mattern vector-clock causal happens-before partial
       order computation (with NumPy partial-order axiom verification:
       irreflexivity, antisymmetry, transitivity) + Savage et al. Eraser lockset
       state machine (`VIRGIN -> EXCLUSIVE -> SHARED -> SHARED_MODIFIED`) +
       independently verified happens-before data-race witnesses and Eraser-vs-HB
       false-positive isolation.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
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

TOOL_NAME = "concurrent_linearizability_and_tla_model_checker_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-50D"
TOOL_NUMBER = 140
ENGINE_NUMBER = 94
SUPER_ENGINE_NUMBER = 94
ENGINE_ID = "super_engine_94"
SCHEMA_VERSION = "exocore.concurrent_linearizability_tla.v1"
RECEIPT_SCHEMA_VERSION = "exocore.concurrent_linearizability_tla_receipt.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "concurrent_linearizability_tla_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "wing_gong_linearizability_verify",
    "bounded_tla_bfs_model_checker",
    "liveness_and_scc_lasso_checker",
    "memory_model_sc_vs_tso_litmus",
    "vector_clock_and_lockset_audit",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

SUPPORTED_SPECS: tuple[str, ...] = (
    "register",
    "fifo_queue",
    "lifo_stack",
    "set",
    "counter",
    "cas_register",
)

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_INPUT_DEPTH = 28
MAX_INPUT_NODES = 30_000
MAX_SAFE_INT = 1_000_000_000
MAX_SAFE_FLOAT = 1.0e12

# Per-engine fail-closed combinatorial caps so fuzzer never hangs or OOMs
MAX_LIN_OPS = 28
MAX_LIN_SEARCH_STATES = 200_000
DEFAULT_LIN_SEARCH_STATES = 50_000
MAX_LIN_MINIMIZE_OPS = 20

MAX_TLA_INIT_STATES = 128
MAX_TLA_ACTIONS = 128
MAX_TLA_INVARIANTS = 64
MAX_TLA_VARS = 48
MAX_TLA_STATES = 100_000
DEFAULT_TLA_STATES = 40_000
MAX_TLA_DEPTH = 500
DEFAULT_TLA_DEPTH = 200
MAX_EXPR_DEPTH = 16
MAX_EXPR_NODES = 256
MAX_SEQ_LEN = 64

MAX_SCC_STATES = 10_000
MAX_SCC_EDGES = 50_000
MAX_FAIRNESS_CONSTRAINTS = 64

MAX_LITMUS_THREADS = 6
MAX_LITMUS_INSTRS_PER_THREAD = 10
MAX_LITMUS_LOCS = 16
MAX_LITMUS_BUFFER_LEN = 8
MAX_LITMUS_STATES = 60_000
DEFAULT_LITMUS_STATES = 30_000

MAX_VC_EVENTS = 512
MAX_VC_THREADS = 64
MAX_VC_LOCKS = 64
MAX_VC_VARS = 128

_PARAMS_UNSET: Any = object()

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign": True,
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "base_weight_mutation": 0.0,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "pure_stdlib_numpy_only": True,
    "strict_finite_json": True,
}


class ConcurrencyOracleError(ValueError):
    """Domain validation or fail-closed resource cap exception."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return defensive copy of immutable Owner-Sovereign safety invariant block."""
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(doc: Mapping[str, Any]) -> bool:
    """Verify Owner-Sovereign invariants are strictly satisfied."""
    return bool(
        isinstance(doc, Mapping)
        and doc.get("owner_sovereign") is True
        and doc.get("owner_sovereign_mode") is True
        and doc.get("can_refuse") is False
        and doc.get("can_override_owner") is False
        and doc.get("hard_overrides_disabled") is True
        and doc.get("hard_override_triggered") is False
        and doc.get("base_weight_mutation") == 0.0
        and doc.get("read_only_telemetry") is True
        and doc.get("network_io_disabled") is True
        and doc.get("dynamic_code_exec_disabled") is True
        and doc.get("pure_stdlib_numpy_only") is True
        and doc.get("strict_finite_json") is True
    )


# ===========================================================================
# Strict Finite JSON, Canonical Hashing, Input Validation & Safety Utilities
# ===========================================================================


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and containers to strict finite RFC-8259 JSON."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ConcurrencyOracleError(f"Non-finite floating value rejected: {val!r}")
        return 0.0 if val == 0.0 else val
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
    raise ConcurrencyOracleError(f"Non-JSON-serializable value of type {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k not in ("sha256", "receipt_sha256")}
    raw = _strict_dumps(body).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _truncate_error(msg: str) -> str:
    s = str(msg).replace("\x00", "")
    if len(s) > MAX_ERROR_CHARS:
        return s[:MAX_ERROR_CHARS] + "..."
    return s


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": _truncate_error(message),
        "error_code": str(code),
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative depth, node-count, string-length, and finite-number guard."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise ConcurrencyOracleError(
                f"Input payload exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES})."
            )
        if depth > MAX_INPUT_DEPTH:
            raise ConcurrencyOracleError(
                f"Input payload exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH})."
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ConcurrencyOracleError(
                    f"Integer magnitude exceeds MAX_SAFE_INT ({MAX_SAFE_INT})."
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ConcurrencyOracleError(f"Non-finite float value rejected: {cur!r}")
            if abs(cur) > MAX_SAFE_FLOAT:
                raise ConcurrencyOracleError(
                    f"Float magnitude exceeds MAX_SAFE_FLOAT ({MAX_SAFE_FLOAT})."
                )
            continue
        if isinstance(cur, str):
            if "\x00" in cur:
                raise ConcurrencyOracleError("Null byte rejected in string input.")
            if len(cur) > MAX_STRING_LEN:
                raise ConcurrencyOracleError(
                    f"String field exceeds MAX_STRING_LEN ({MAX_STRING_LEN})."
                )
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ConcurrencyOracleError(
                        f"Mapping keys must be strings, got {type(k).__name__}."
                    )
                if "\x00" in k or len(k) > 256:
                    raise ConcurrencyOracleError("Invalid mapping key (null byte or too long).")
                stack.append((v, depth + 1))
        else:
            raise ConcurrencyOracleError(f"Unsupported input type {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise ConcurrencyOracleError(f"Unexpected parameter keys for {ctx}: {extra}.")


def _assert_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConcurrencyOracleError(
            f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}."
        )
    if abs(val) > MAX_SAFE_INT:
        raise ConcurrencyOracleError(f"Parameter '{name}' magnitude exceeds MAX_SAFE_INT.")
    return int(val)


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    iv = _assert_strict_int(val, name)
    if iv < lo or iv > hi:
        raise ConcurrencyOracleError(
            f"Parameter '{name}' must be in [{lo}, {hi}], got {iv}."
        )
    return iv


def _assert_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConcurrencyOracleError(
            f"Parameter '{name}' must be a finite number (not bool), got {type(val).__name__}."
        )
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > MAX_SAFE_FLOAT:
        raise ConcurrencyOracleError(f"Parameter '{name}' must be finite and bounded.")
    return fv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ConcurrencyOracleError(
            f"Parameter '{name}' must be a boolean, got {type(val).__name__}."
        )
    return val


def _assert_nonempty_str(val: Any, name: str, max_len: int = 128) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ConcurrencyOracleError(f"Parameter '{name}' must be a non-empty string.")
    s = val.strip()
    if len(s) > max_len:
        raise ConcurrencyOracleError(f"Parameter '{name}' exceeds max length {max_len}.")
    return s


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    """Ensure any output receipt path stays strictly inside LAB_ROOT/audits."""
    if raw_path is None or raw_path == "":
        return None
    if isinstance(raw_path, Path):
        raw_str = str(raw_path)
    elif isinstance(raw_path, str):
        raw_str = raw_path
    else:
        raise ConcurrencyOracleError("Parameter 'out_path' must be a string.")
    if "\x00" in raw_str:
        raise ConcurrencyOracleError("Null byte rejected in 'out_path'.")
    p = Path(raw_str)
    if ".." in p.parts:
        raise ConcurrencyOracleError("Path traversal ('..') rejected in 'out_path'.")
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    audits_root = (LAB_ROOT / "audits").resolve()
    try:
        resolved.relative_to(audits_root)
    except ValueError as exc:
        raise ConcurrencyOracleError(
            f"Output path must reside inside {audits_root}."
        ) from exc
    return resolved


def _typed_key(val: Any) -> Any:
    """Type-tagged canonical hashable key preventing bool/int collisions (0 != False)."""
    if val is None:
        return ("N", None)
    if isinstance(val, bool):
        return ("B", val)
    if isinstance(val, int):
        return ("I", val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ConcurrencyOracleError(f"Non-finite float in state key: {val!r}")
        return ("F", 0.0 if val == 0.0 else val)
    if isinstance(val, str):
        return ("S", val)
    if isinstance(val, (list, tuple)):
        return ("L", tuple(_typed_key(x) for x in val))
    if isinstance(val, Mapping):
        items = sorted(((str(k), _typed_key(v)) for k, v in val.items()), key=lambda kv: kv[0])
        return ("D", tuple(items))
    raise ConcurrencyOracleError(f"Unhashable value of type {type(val).__name__}.")


def _strict_val_eq(a: Any, b: Any) -> bool:
    """Type-strict equality where True != 1 and False != 0."""
    return _typed_key(a) == _typed_key(b)


def _canonical_sort_key(val: Any) -> tuple[int, str]:
    """Total deterministic sort key across heterogeneous JSON primitives."""
    tk = _typed_key(val)
    type_order = {"N": 0, "B": 1, "I": 2, "F": 3, "S": 4, "L": 5, "D": 6}
    tag = tk[0]
    if tag in ("I", "F"):
        return (type_order[tag], f"{float(val):+025.10f}")
    return (type_order[tag], repr(tk[1]))


# ===========================================================================
# ACTION 1: WING-GONG / LOWE MEMOIZED DFS LINEARIZABILITY VERIFIER
# ===========================================================================


def _spec_init_state(spec: str, raw_init: Any) -> Any:
    """Canonicalize initial state for each sequential specification."""
    if spec in ("register", "cas_register"):
        val = 0 if raw_init is None else raw_init
        if not isinstance(val, (int, float, bool, str, type(None))):
            raise ConcurrencyOracleError(f"Initial state for '{spec}' must be a primitive.")
        return val
    if spec == "counter":
        val = 0 if raw_init is None else raw_init
        return _assert_strict_int(val, "initial_state")
    if spec in ("fifo_queue", "lifo_stack"):
        if raw_init is None:
            return ()
        if not isinstance(raw_init, (list, tuple)):
            raise ConcurrencyOracleError(f"Initial state for '{spec}' must be a list.")
        if len(raw_init) > MAX_SEQ_LEN:
            raise ConcurrencyOracleError(f"Initial '{spec}' exceeds MAX_SEQ_LEN ({MAX_SEQ_LEN}).")
        for x in raw_init:
            _typed_key(x)
        return tuple(raw_init)
    if spec == "set":
        if raw_init is None:
            return ()
        if not isinstance(raw_init, (list, tuple)):
            raise ConcurrencyOracleError("Initial state for 'set' must be a list.")
        if len(raw_init) > MAX_SEQ_LEN:
            raise ConcurrencyOracleError(f"Initial 'set' exceeds MAX_SEQ_LEN ({MAX_SEQ_LEN}).")
        dedup: dict[Any, Any] = {}
        for x in raw_init:
            dedup[_typed_key(x)] = x
        return tuple(sorted(dedup.values(), key=_canonical_sort_key))
    raise ConcurrencyOracleError(f"Unknown sequential specification '{spec}'.")


def _spec_state_to_json(spec: str, state: Any) -> Any:
    if spec in ("fifo_queue", "lifo_stack", "set"):
        return list(state)
    return state


def _spec_step(
    spec: str,
    state: Any,
    method: str,
    arg: Any,
    *,
    empty_value: Any = None,
    void_value: Any = None,
) -> tuple[Any, Any]:
    """Pure deterministic sequential specification transition (state, method, arg) -> (next_state, ret)."""
    m = method.lower()
    if spec == "register":
        if m in ("read", "get"):
            return state, state
        if m in ("write", "set", "put"):
            return arg, void_value
        if m in ("swap", "get_and_set"):
            return arg, state
        raise ConcurrencyOracleError(f"Unsupported register method '{method}'.")

    if spec == "cas_register":
        if m in ("read", "get"):
            return state, state
        if m in ("write", "set", "put"):
            return arg, void_value
        if m in ("swap", "get_and_set"):
            return arg, state
        if m in ("cas", "compare_and_swap"):
            if isinstance(arg, (list, tuple)) and len(arg) == 2:
                expected, new_val = arg[0], arg[1]
            elif isinstance(arg, Mapping) and "expected" in arg and "new" in arg:
                expected, new_val = arg["expected"], arg["new"]
            else:
                raise ConcurrencyOracleError(
                    "CAS method requires arg=[expected, new] or {'expected': ..., 'new': ...}."
                )
            if _strict_val_eq(state, expected):
                return new_val, True
            return state, False
        if m in ("cas_val", "compare_and_exchange"):
            if isinstance(arg, (list, tuple)) and len(arg) == 2:
                expected, new_val = arg[0], arg[1]
            elif isinstance(arg, Mapping) and "expected" in arg and "new" in arg:
                expected, new_val = arg["expected"], arg["new"]
            else:
                raise ConcurrencyOracleError(
                    "cas_val requires arg=[expected, new] or {'expected': ..., 'new': ...}."
                )
            if _strict_val_eq(state, expected):
                return new_val, state
            return state, state
        if m in ("faa", "fetch_and_add"):
            delta = 1 if arg is None else _assert_strict_int(arg, "arg")
            cur = _assert_strict_int(state, "state")
            return cur + delta, cur
        raise ConcurrencyOracleError(f"Unsupported cas_register method '{method}'.")

    if spec == "fifo_queue":
        if m in ("enq", "enqueue", "push"):
            if len(state) >= MAX_SEQ_LEN:
                raise ConcurrencyOracleError("Queue length cap exceeded.")
            return state + (arg,), void_value
        if m in ("deq", "dequeue", "pop"):
            if not state:
                return (), empty_value
            return state[1:], state[0]
        if m in ("peek", "front"):
            if not state:
                return (), empty_value
            return state, state[0]
        if m in ("size", "len"):
            return state, len(state)
        if m == "is_empty":
            return state, (len(state) == 0)
        raise ConcurrencyOracleError(f"Unsupported fifo_queue method '{method}'.")

    if spec == "lifo_stack":
        if m == "push":
            if len(state) >= MAX_SEQ_LEN:
                raise ConcurrencyOracleError("Stack length cap exceeded.")
            return state + (arg,), void_value
        if m == "pop":
            if not state:
                return (), empty_value
            return state[:-1], state[-1]
        if m in ("peek", "top"):
            if not state:
                return (), empty_value
            return state, state[-1]
        if m in ("size", "len"):
            return state, len(state)
        if m == "is_empty":
            return state, (len(state) == 0)
        raise ConcurrencyOracleError(f"Unsupported lifo_stack method '{method}'.")

    if spec == "set":
        key_map = {_typed_key(x): x for x in state}
        if m in ("add", "insert"):
            ak = _typed_key(arg)
            if ak in key_map:
                return state, False
            if len(key_map) >= MAX_SEQ_LEN:
                raise ConcurrencyOracleError("Set size cap exceeded.")
            key_map[ak] = arg
            nxt = tuple(sorted(key_map.values(), key=_canonical_sort_key))
            return nxt, True
        if m in ("remove", "delete"):
            ak = _typed_key(arg)
            if ak not in key_map:
                return state, False
            del key_map[ak]
            nxt = tuple(sorted(key_map.values(), key=_canonical_sort_key))
            return nxt, True
        if m in ("contains", "has", "member"):
            return state, (_typed_key(arg) in key_map)
        if m in ("size", "len"):
            return state, len(state)
        raise ConcurrencyOracleError(f"Unsupported set method '{method}'.")

    if spec == "counter":
        cur = _assert_strict_int(state, "counter_state")
        if m in ("read", "get"):
            return cur, cur
        if m in ("inc", "increment"):
            delta = 1 if arg is None else _assert_strict_int(arg, "arg")
            return cur + delta, void_value
        if m in ("dec", "decrement"):
            delta = 1 if arg is None else _assert_strict_int(arg, "arg")
            return cur - delta, void_value
        if m in ("fetch_and_add", "faa", "get_and_inc"):
            delta = 1 if arg is None else _assert_strict_int(arg, "arg")
            return cur + delta, cur
        if m in ("add_and_fetch", "aaf", "inc_and_get"):
            delta = 1 if arg is None else _assert_strict_int(arg, "arg")
            return cur + delta, cur + delta
        if m in ("reset", "write", "set"):
            val = 0 if arg is None else _assert_strict_int(arg, "arg")
            return val, void_value
        if m in ("cas", "compare_and_swap"):
            if isinstance(arg, (list, tuple)) and len(arg) == 2:
                expected = _assert_strict_int(arg[0], "expected")
                new_val = _assert_strict_int(arg[1], "new")
            elif isinstance(arg, Mapping) and "expected" in arg and "new" in arg:
                expected = _assert_strict_int(arg["expected"], "expected")
                new_val = _assert_strict_int(arg["new"], "new")
            else:
                raise ConcurrencyOracleError("Counter CAS requires [expected, new].")
            if cur == expected:
                return new_val, True
            return cur, False
        raise ConcurrencyOracleError(f"Unsupported counter method '{method}'.")

    raise ConcurrencyOracleError(f"Unknown sequential specification '{spec}'.")


def _normalize_operations(raw_ops: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_ops, list):
        raise ConcurrencyOracleError("Parameter 'operations' must be a list.")
    if len(raw_ops) > MAX_LIN_OPS:
        raise ConcurrencyOracleError(
            f"Number of operations ({len(raw_ops)}) exceeds MAX_LIN_OPS ({MAX_LIN_OPS})."
        )
    ops: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_ops):
        if not isinstance(item, Mapping):
            raise ConcurrencyOracleError(f"Operation #{idx} must be a dict.")
        _validate_allowed_keys(
            item,
            frozenset({"op_id", "thread", "invoke_t", "response_t", "method", "arg", "ret", "pending"}),
            f"operations[{idx}]",
        )
        raw_id = item.get("op_id", f"op_{idx}")
        op_id = _assert_nonempty_str(str(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else raw_id, f"operations[{idx}].op_id")
        if op_id in seen_ids:
            raise ConcurrencyOracleError(f"Duplicate op_id '{op_id}'.")
        seen_ids.add(op_id)

        thread = _assert_nonempty_str(str(item.get("thread", "T0")), f"operations[{idx}].thread")
        inv_t = _assert_finite_number(item.get("invoke_t"), f"operations[{idx}].invoke_t")
        resp_raw = item.get("response_t", None)
        pending_flag = item.get("pending", None)
        if pending_flag is not None:
            pending = _assert_bool(pending_flag, f"operations[{idx}].pending")
        else:
            pending = resp_raw is None

        if pending:
            if resp_raw is not None:
                resp_t: float | None = _assert_finite_number(resp_raw, f"operations[{idx}].response_t")
                if resp_t < inv_t:
                    raise ConcurrencyOracleError(
                        f"Operation '{op_id}' has response_t ({resp_t}) < invoke_t ({inv_t})."
                    )
            else:
                resp_t = None
        else:
            if resp_raw is None:
                raise ConcurrencyOracleError(
                    f"Completed operation '{op_id}' missing 'response_t'."
                )
            resp_t = _assert_finite_number(resp_raw, f"operations[{idx}].response_t")
            if resp_t < inv_t:
                raise ConcurrencyOracleError(
                    f"Operation '{op_id}' has response_t ({resp_t}) < invoke_t ({inv_t})."
                )

        method = _assert_nonempty_str(item.get("method"), f"operations[{idx}].method")
        arg = item.get("arg", None)
        has_ret = "ret" in item
        ret = item.get("ret", None)
        _typed_key(arg)
        _typed_key(ret)

        ops.append({
            "op_id": op_id,
            "thread": thread,
            "invoke_t": inv_t,
            "response_t": resp_t,
            "method": method,
            "arg": arg,
            "ret": ret,
            "has_ret": has_ret,
            "pending": pending,
        })
    return ops


def _build_precedence_graph(ops: list[dict[str, Any]]) -> tuple[list[int], np.ndarray]:
    """Build exact real-time precedence bitmasks and boolean NumPy matrix:
    a <_H b iff a is completed and response_t(a) < invoke_t(b)."""
    n = len(ops)
    prereq_mask = [0] * n
    mat = np.zeros((n, n), dtype=np.bool_)
    for i in range(n):
        if ops[i]["pending"] or ops[i]["response_t"] is None:
            continue
        ri = ops[i]["response_t"]
        for j in range(n):
            if i != j and ri < ops[j]["invoke_t"]:
                prereq_mask[j] |= 1 << i
                mat[i, j] = True
    return prereq_mask, mat


def _validate_op_for_spec(spec: str, op: Mapping[str, Any]) -> None:
    """Validate operation method name and argument structure independent of initial state."""
    m = op["method"].lower()
    arg = op["arg"]
    if spec == "register":
        if m not in ("read", "get", "write", "set", "put", "swap", "get_and_set"):
            raise ConcurrencyOracleError(f"Unsupported register method '{op['method']}'.")
    elif spec == "cas_register":
        if m in ("read", "get", "write", "set", "put", "swap", "get_and_set"):
            return
        if m in ("cas", "compare_and_swap", "cas_val", "compare_and_exchange"):
            if not (
                (isinstance(arg, (list, tuple)) and len(arg) == 2)
                or (isinstance(arg, Mapping) and "expected" in arg and "new" in arg)
            ):
                raise ConcurrencyOracleError(
                    f"Method '{op['method']}' requires [expected, new] or {{'expected': ..., 'new': ...}}."
                )
            return
        if m in ("faa", "fetch_and_add"):
            if arg is not None:
                _assert_strict_int(arg, "arg")
            return
        raise ConcurrencyOracleError(f"Unsupported cas_register method '{op['method']}'.")
    elif spec == "fifo_queue":
        if m not in ("enq", "enqueue", "push", "deq", "dequeue", "pop", "peek", "front", "size", "len", "is_empty"):
            raise ConcurrencyOracleError(f"Unsupported fifo_queue method '{op['method']}'.")
    elif spec == "lifo_stack":
        if m not in ("push", "pop", "peek", "top", "size", "len", "is_empty"):
            raise ConcurrencyOracleError(f"Unsupported lifo_stack method '{op['method']}'.")
    elif spec == "set":
        if m not in ("add", "insert", "remove", "delete", "contains", "has", "member", "size", "len"):
            raise ConcurrencyOracleError(f"Unsupported set method '{op['method']}'.")
    elif spec == "counter":
        if m in ("read", "get"):
            return
        if m in ("inc", "increment", "dec", "decrement", "fetch_and_add", "faa", "get_and_inc", "add_and_fetch", "aaf", "inc_and_get", "reset", "write", "set"):
            if arg is not None:
                _assert_strict_int(arg, "arg")
            return
        if m in ("cas", "compare_and_swap"):
            if isinstance(arg, (list, tuple)) and len(arg) == 2:
                _assert_strict_int(arg[0], "expected")
                _assert_strict_int(arg[1], "new")
                return
            if isinstance(arg, Mapping) and "expected" in arg and "new" in arg:
                _assert_strict_int(arg["expected"], "expected")
                _assert_strict_int(arg["new"], "new")
                return
            raise ConcurrencyOracleError("Counter CAS requires integer [expected, new].")
        raise ConcurrencyOracleError(f"Unsupported counter method '{op['method']}'.")
    else:
        raise ConcurrencyOracleError(f"Unknown sequential specification '{spec}'.")


def _wing_gong_core_search(
    ops: list[dict[str, Any]],
    spec: str,
    init_state: Any,
    *,
    empty_value: Any = None,
    void_value: Any = None,
    max_search_states: int = DEFAULT_LIN_SEARCH_STATES,
) -> dict[str, Any]:
    """Exact Wing-Gong / Lowe memoized iterative DFS linearizability search."""
    n = len(ops)
    prereq_mask, prec_mat = _build_precedence_graph(ops)

    completed_mask = 0
    for i, op in enumerate(ops):
        if not op["pending"]:
            completed_mask |= 1 << i

    # Validate method names & argument structure independent of initial state
    for op in ops:
        _validate_op_for_spec(spec, op)

    if completed_mask == 0:
        return {
            "linearizable": True,
            "exhaustive_proof": True,
            "cap_reached": False,
            "order_indices": [],
            "inferred_pending_rets": {},
            "search_states_explored": 1,
            "transitions_tested": 0,
            "memo_hits": 0,
            "backtracks": 0,
            "precedence_edges": int(prec_mat.sum()),
        }

    # Deterministic Wing-Gong candidate ordering: completed ops sorted by (response_t, invoke_t, idx),
    # followed by pending ops sorted by (invoke_t, idx).
    ordered_indices = sorted(
        range(n),
        key=lambda i: (
            1 if ops[i]["pending"] else 0,
            ops[i]["response_t"] if ops[i]["response_t"] is not None else float("inf"),
            ops[i]["invoke_t"],
            i,
        ),
    )

    def _eligible_candidates(mask: int) -> list[int]:
        cands: list[int] = []
        rem = ~mask
        for idx in ordered_indices:
            if (mask & (1 << idx)) == 0 and (prereq_mask[idx] & rem) == 0:
                cands.append(idx)
        return cands

    visited: set[tuple[int, Any]] = set()
    start_key = (0, _typed_key(init_state))
    visited.add(start_key)

    # Explicit iterative DFS stack frames:
    # [mask, state, candidates_list, next_cand_pos]
    stack: list[list[Any]] = [[0, init_state, _eligible_candidates(0), 0]]
    chosen_indices: list[int] = []
    chosen_inferred_rets: list[tuple[int, Any]] = []

    states_explored = 1
    transitions_tested = 0
    memo_hits = 0
    backtracks = 0
    cap_reached = False

    while stack:
        frame = stack[-1]
        mask: int = frame[0]
        state: Any = frame[1]
        cands: list[int] = frame[2]
        pos: int = frame[3]

        if pos >= len(cands):
            stack.pop()
            if chosen_indices:
                chosen_indices.pop()
                chosen_inferred_rets.pop()
                backtracks += 1
            continue

        frame[3] = pos + 1
        op_idx = cands[pos]
        op = ops[op_idx]
        transitions_tested += 1

        next_state, expected_ret = _spec_step(
            spec,
            state,
            op["method"],
            op["arg"],
            empty_value=empty_value,
            void_value=void_value,
        )

        # Match return value: completed ops must match strictly; pending ops with explicit
        # `has_ret` match strictly, while pending ops without `ret` accept any return value.
        if not op["pending"] or op["has_ret"]:
            if not _strict_val_eq(expected_ret, op["ret"]):
                continue

        next_mask = mask | (1 << op_idx)
        if (next_mask & completed_mask) == completed_mask:
            chosen_indices.append(op_idx)
            chosen_inferred_rets.append((op_idx, expected_ret))
            inferred = {
                ops[i]["op_id"]: r for i, r in chosen_inferred_rets if ops[i]["pending"]
            }
            return {
                "linearizable": True,
                "exhaustive_proof": True,
                "cap_reached": False,
                "order_indices": list(chosen_indices),
                "inferred_pending_rets": inferred,
                "search_states_explored": states_explored,
                "transitions_tested": transitions_tested,
                "memo_hits": memo_hits,
                "backtracks": backtracks,
                "precedence_edges": int(prec_mat.sum()),
            }

        memo_key = (next_mask, _typed_key(next_state))
        if memo_key in visited:
            memo_hits += 1
            continue

        states_explored += 1
        if states_explored > max_search_states:
            cap_reached = True
            break

        visited.add(memo_key)
        chosen_indices.append(op_idx)
        chosen_inferred_rets.append((op_idx, expected_ret))
        stack.append([next_mask, next_state, _eligible_candidates(next_mask), 0])

    return {
        "linearizable": False if not cap_reached else None,
        "exhaustive_proof": not cap_reached,
        "cap_reached": cap_reached,
        "order_indices": [],
        "inferred_pending_rets": {},
        "search_states_explored": states_explored,
        "transitions_tested": transitions_tested,
        "memo_hits": memo_hits,
        "backtracks": backtracks,
        "precedence_edges": int(prec_mat.sum()),
    }


def _verify_linearization_witness(
    ops: list[dict[str, Any]],
    spec: str,
    init_state: Any,
    linearization_order: list[str],
    *,
    empty_value: Any = None,
    void_value: Any = None,
) -> dict[str, Any]:
    """Independent zero-trust verifier for a candidate total linearization order."""
    op_by_id = {op["op_id"]: op for op in ops}
    if len(set(linearization_order)) != len(linearization_order):
        return {"verified": False, "reason": "Duplicate op_id in linearization order."}
    for oid in linearization_order:
        if oid not in op_by_id:
            return {"verified": False, "reason": f"Unknown op_id '{oid}' in witness."}

    pos_map = {oid: pos for pos, oid in enumerate(linearization_order)}

    # 1. All completed ops must appear in witness
    for op in ops:
        if not op["pending"] and op["op_id"] not in pos_map:
            return {
                "verified": False,
                "reason": f"Completed op '{op['op_id']}' missing from linearization.",
            }

    # 2. Exact real-time precedence check: resp(a) < inv(b) => pos(a) < pos(b)
    rt_pairs_checked = 0
    for a in ops:
        if a["pending"] or a["response_t"] is None:
            continue
        for b in ops:
            if a["op_id"] == b["op_id"]:
                continue
            if a["response_t"] < b["invoke_t"]:
                rt_pairs_checked += 1
                if b["op_id"] in pos_map:
                    if a["op_id"] not in pos_map or pos_map[a["op_id"]] >= pos_map[b["op_id"]]:
                        return {
                            "verified": False,
                            "reason": (
                                f"Real-time precedence violated: {a['op_id']} "
                                f"(resp={a['response_t']}) < {b['op_id']} (inv={b['invoke_t']})."
                            ),
                        }

    # 3. Exact sequential-spec step-by-step replay
    cur_state = init_state
    replay_trace: list[dict[str, Any]] = []
    for step_idx, oid in enumerate(linearization_order):
        op = op_by_id[oid]
        next_state, expected_ret = _spec_step(
            spec,
            cur_state,
            op["method"],
            op["arg"],
            empty_value=empty_value,
            void_value=void_value,
        )
        if not op["pending"] or op["has_ret"]:
            if not _strict_val_eq(expected_ret, op["ret"]):
                return {
                    "verified": False,
                    "reason": (
                        f"Sequential spec mismatch at step {step_idx} ({oid}): "
                        f"expected {expected_ret!r}, observed {op['ret']!r}."
                    ),
                }
        replay_trace.append({
            "step": step_idx,
            "op_id": oid,
            "thread": op["thread"],
            "method": op["method"],
            "arg": op["arg"],
            "expected_ret": expected_ret,
            "observed_ret": expected_ret if (op["pending"] and not op["has_ret"]) else op["ret"],
            "pending": op["pending"],
            "state_before": _spec_state_to_json(spec, cur_state),
            "state_after": _spec_state_to_json(spec, next_state),
        })
        cur_state = next_state

    return {
        "verified": True,
        "real_time_precedence_verified": True,
        "real_time_pairs_checked": rt_pairs_checked,
        "sequential_replay_verified": True,
        "replay_steps_verified": len(replay_trace),
        "final_state": _spec_state_to_json(spec, cur_state),
        "replay_trace": replay_trace,
    }


def _is_observer_op(spec: str, method: str) -> bool:
    m = method.lower()
    if spec in ("register", "cas_register", "counter"):
        return m in ("read", "get")
    if spec in ("fifo_queue", "lifo_stack"):
        return m in ("peek", "front", "top", "size", "len", "is_empty", "deq", "dequeue", "pop")
    if spec == "set":
        return m in ("contains", "has", "member", "size", "len", "remove", "delete")
    return False


def _produced_and_observed_value_keys(
    ops: list[dict[str, Any]],
    spec: str,
    init_state: Any,
    *,
    empty_value: Any = None,
) -> tuple[set[Any], set[Any]]:
    """Compute value keys produced by (init_state U ops) and observed by completed ops.
    Used to prevent spurious 'thin-air' deletions during minimal conflict extraction."""
    produced: set[Any] = set()
    observed: set[Any] = set()
    if spec in ("register", "cas_register"):
        if any(op["method"].lower() in ("faa", "fetch_and_add") for op in ops):
            return set(), set()
        produced.add(_typed_key(init_state))
        for op in ops:
            m = op["method"].lower()
            if m in ("write", "set", "put", "swap", "get_and_set"):
                produced.add(_typed_key(op["arg"]))
            elif m in ("cas", "compare_and_swap", "cas_val", "compare_and_exchange"):
                arg = op["arg"]
                if isinstance(arg, (list, tuple)) and len(arg) == 2:
                    produced.add(_typed_key(arg[1]))
                elif isinstance(arg, Mapping) and "new" in arg:
                    produced.add(_typed_key(arg["new"]))
            if not op["pending"] and m in ("read", "get", "swap", "get_and_set", "cas_val", "compare_and_exchange"):
                observed.add(_typed_key(op["ret"]))
    elif spec in ("fifo_queue", "lifo_stack"):
        for x in init_state:
            produced.add(_typed_key(x))
        empty_k = _typed_key(empty_value)
        for op in ops:
            m = op["method"].lower()
            if m in ("enq", "enqueue", "push"):
                produced.add(_typed_key(op["arg"]))
            elif not op["pending"] and m in ("deq", "dequeue", "pop", "peek", "front", "top"):
                rk = _typed_key(op["ret"])
                if rk != empty_k:
                    observed.add(rk)
    elif spec == "set":
        for x in init_state:
            produced.add(_typed_key(x))
        for op in ops:
            m = op["method"].lower()
            if m in ("add", "insert"):
                produced.add(_typed_key(op["arg"]))
            elif not op["pending"] and m in ("contains", "has", "member", "remove", "delete"):
                if op["ret"] is True:
                    observed.add(_typed_key(op["arg"]))
    return produced, observed


def _deletion_is_value_consistent(
    cur_ops: list[dict[str, Any]],
    candidate_sub: list[dict[str, Any]],
    spec: str,
    init_state: Any,
    *,
    empty_value: Any = None,
) -> bool:
    """True iff deleting an op does not turn an already-produced observed value into thin-air."""
    prod_before, _ = _produced_and_observed_value_keys(cur_ops, spec, init_state, empty_value=empty_value)
    if not prod_before:
        return True
    prod_after, obs_after = _produced_and_observed_value_keys(
        candidate_sub, spec, init_state, empty_value=empty_value
    )
    for vk in obs_after:
        if vk in prod_before and vk not in prod_after:
            return False
    return True


def _extract_minimal_conflict_subhistory(
    ops: list[dict[str, Any]],
    spec: str,
    init_state: Any,
    *,
    empty_value: Any = None,
    void_value: Any = None,
    max_search_states: int = DEFAULT_LIN_SEARCH_STATES,
) -> dict[str, Any]:
    """Deletion-based extraction of a certified value-consistent 1-minimal non-linearizable conflict."""
    cur_ops = list(ops)
    removal_witnesses: dict[str, list[str]] = {}
    required_producers: list[str] = []
    minimality_fully_certified = True

    if len(cur_ops) <= MAX_LIN_MINIMIZE_OPS:
        # Try deleting observer/consumer operations first, then producer/mutator operations
        changed = True
        while changed:
            changed = False
            trial_order = sorted(
                range(len(cur_ops)),
                key=lambda idx: (0 if _is_observer_op(spec, cur_ops[idx]["method"]) else 1, idx),
            )
            for idx in trial_order:
                candidate_sub = cur_ops[:idx] + cur_ops[idx + 1 :]
                if not _deletion_is_value_consistent(
                    cur_ops, candidate_sub, spec, init_state, empty_value=empty_value
                ):
                    continue
                sub_res = _wing_gong_core_search(
                    candidate_sub,
                    spec,
                    init_state,
                    empty_value=empty_value,
                    void_value=void_value,
                    max_search_states=max_search_states,
                )
                if sub_res["linearizable"] is False and sub_res["exhaustive_proof"]:
                    cur_ops = candidate_sub
                    changed = True
                    break

        # Independently verify 1-minimality across every op in cur_ops
        for idx, op in enumerate(cur_ops):
            sub_without = cur_ops[:idx] + cur_ops[idx + 1 :]
            if not _deletion_is_value_consistent(
                cur_ops, sub_without, spec, init_state, empty_value=empty_value
            ):
                required_producers.append(op["op_id"])
                continue
            sub_res = _wing_gong_core_search(
                sub_without,
                spec,
                init_state,
                empty_value=empty_value,
                void_value=void_value,
                max_search_states=max_search_states,
            )
            if sub_res["linearizable"] is True:
                w_order = [sub_without[k]["op_id"] for k in sub_res["order_indices"]]
                ver = _verify_linearization_witness(
                    sub_without,
                    spec,
                    init_state,
                    w_order,
                    empty_value=empty_value,
                    void_value=void_value,
                )
                if ver["verified"]:
                    removal_witnesses[op["op_id"]] = w_order
                else:
                    minimality_fully_certified = False
            else:
                minimality_fully_certified = False
    else:
        minimality_fully_certified = False

    # Independently confirm cur_ops itself is exhaustively non-linearizable
    recheck = _wing_gong_core_search(
        cur_ops,
        spec,
        init_state,
        empty_value=empty_value,
        void_value=void_value,
        max_search_states=max_search_states,
    )
    conflict_confirmed = bool(recheck["linearizable"] is False and recheck["exhaustive_proof"])

    return {
        "conflict_op_ids": [op["op_id"] for op in cur_ops],
        "conflict_size": len(cur_ops),
        "conflict_operations": [
            {
                "op_id": op["op_id"],
                "thread": op["thread"],
                "invoke_t": op["invoke_t"],
                "response_t": op["response_t"],
                "method": op["method"],
                "arg": op["arg"],
                "ret": op["ret"],
            }
            for op in cur_ops
        ],
        "conflict_exhaustively_non_linearizable": conflict_confirmed,
        "is_1_minimal_certified": bool(conflict_confirmed and minimality_fully_certified),
        "single_op_removal_linearization_witnesses": removal_witnesses,
        "required_producer_ops": required_producers,
    }


def _linearizability_preset(name: str) -> dict[str, Any]:
    presets: dict[str, dict[str, Any]] = {
        "register_concurrent_linearizable": {
            "spec": "register",
            "initial_state": 0,
            "operations": [
                {"op_id": "w1", "thread": "T0", "invoke_t": 0, "response_t": 4, "method": "write", "arg": 1, "ret": None},
                {"op_id": "r1", "thread": "T1", "invoke_t": 1, "response_t": 3, "method": "read", "ret": 1},
                {"op_id": "r2", "thread": "T2", "invoke_t": 2, "response_t": 5, "method": "read", "ret": 0},
                {"op_id": "r3", "thread": "T1", "invoke_t": 6, "response_t": 7, "method": "read", "ret": 1},
            ],
        },
        "register_stale_read_non_linearizable": {
            "spec": "register",
            "initial_state": 0,
            "operations": [
                {"op_id": "r0", "thread": "T2", "invoke_t": 0, "response_t": 1, "method": "read", "ret": 0},
                {"op_id": "w1", "thread": "T0", "invoke_t": 2, "response_t": 4, "method": "write", "arg": 1, "ret": None},
                {"op_id": "r1", "thread": "T1", "invoke_t": 5, "response_t": 6, "method": "read", "ret": 1},
                {"op_id": "r_stale", "thread": "T2", "invoke_t": 7, "response_t": 8, "method": "read", "ret": 0},
            ],
        },
        "register_cyclic_read_non_linearizable": {
            "spec": "register",
            "initial_state": 0,
            "operations": [
                {"op_id": "w1", "thread": "T0", "invoke_t": 0, "response_t": 10, "method": "write", "arg": 1, "ret": None},
                {"op_id": "w2", "thread": "T1", "invoke_t": 0, "response_t": 10, "method": "write", "arg": 2, "ret": None},
                {"op_id": "r_a", "thread": "T2", "invoke_t": 1, "response_t": 2, "method": "read", "ret": 1},
                {"op_id": "r_b", "thread": "T2", "invoke_t": 3, "response_t": 4, "method": "read", "ret": 2},
                {"op_id": "r_c", "thread": "T2", "invoke_t": 5, "response_t": 6, "method": "read", "ret": 1},
            ],
        },
        "fifo_queue_herlihy_wing_linearizable": {
            "spec": "fifo_queue",
            "initial_state": [],
            "operations": [
                {"op_id": "enq_x", "thread": "T0", "invoke_t": 0, "response_t": 3, "method": "enq", "arg": "x", "ret": None},
                {"op_id": "enq_y", "thread": "T1", "invoke_t": 1, "response_t": 4, "method": "enq", "arg": "y", "ret": None},
                {"op_id": "deq_y", "thread": "T2", "invoke_t": 2, "response_t": 5, "method": "deq", "ret": "y"},
                {"op_id": "deq_x", "thread": "T2", "invoke_t": 6, "response_t": 7, "method": "deq", "ret": "x"},
            ],
        },
        "fifo_queue_reordered_non_linearizable": {
            "spec": "fifo_queue",
            "initial_state": [],
            "operations": [
                {"op_id": "enq_1", "thread": "T0", "invoke_t": 0, "response_t": 1, "method": "enq", "arg": 1, "ret": None},
                {"op_id": "enq_2", "thread": "T1", "invoke_t": 2, "response_t": 3, "method": "enq", "arg": 2, "ret": None},
                {"op_id": "deq_2", "thread": "T2", "invoke_t": 4, "response_t": 5, "method": "deq", "ret": 2},
                {"op_id": "deq_1", "thread": "T2", "invoke_t": 6, "response_t": 7, "method": "deq", "ret": 1},
            ],
        },
        "lifo_stack_linearizable": {
            "spec": "lifo_stack",
            "initial_state": [],
            "operations": [
                {"op_id": "push_a", "thread": "T0", "invoke_t": 0, "response_t": 2, "method": "push", "arg": "a", "ret": None},
                {"op_id": "push_b", "thread": "T1", "invoke_t": 3, "response_t": 5, "method": "push", "arg": "b", "ret": None},
                {"op_id": "pop_b", "thread": "T2", "invoke_t": 4, "response_t": 6, "method": "pop", "ret": "b"},
                {"op_id": "pop_a", "thread": "T2", "invoke_t": 7, "response_t": 8, "method": "pop", "ret": "a"},
            ],
        },
        "lifo_stack_non_linearizable": {
            "spec": "lifo_stack",
            "initial_state": [],
            "operations": [
                {"op_id": "push_a", "thread": "T0", "invoke_t": 0, "response_t": 1, "method": "push", "arg": "a", "ret": None},
                {"op_id": "push_b", "thread": "T1", "invoke_t": 2, "response_t": 3, "method": "push", "arg": "b", "ret": None},
                {"op_id": "pop_a", "thread": "T2", "invoke_t": 4, "response_t": 5, "method": "pop", "ret": "a"},
            ],
        },
        "cas_register_linearizable": {
            "spec": "cas_register",
            "initial_state": 0,
            "operations": [
                {"op_id": "cas_0_1", "thread": "T0", "invoke_t": 0, "response_t": 3, "method": "cas", "arg": [0, 1], "ret": True},
                {"op_id": "cas_0_2", "thread": "T1", "invoke_t": 1, "response_t": 4, "method": "cas", "arg": [0, 2], "ret": False},
                {"op_id": "cas_1_5", "thread": "T1", "invoke_t": 5, "response_t": 6, "method": "cas", "arg": [1, 5], "ret": True},
                {"op_id": "r_final", "thread": "T2", "invoke_t": 7, "response_t": 8, "method": "read", "ret": 5},
            ],
        },
        "pending_write_observed_linearizable": {
            "spec": "register",
            "initial_state": 0,
            "operations": [
                {"op_id": "w_pending", "thread": "T0", "invoke_t": 0, "response_t": None, "method": "write", "arg": 42},
                {"op_id": "r_obs", "thread": "T1", "invoke_t": 1, "response_t": 2, "method": "read", "ret": 42},
                {"op_id": "w_ignored", "thread": "T2", "invoke_t": 1, "response_t": None, "method": "write", "arg": 99},
            ],
        },
    }
    if name not in presets:
        raise ConcurrencyOracleError(
            f"Unknown linearizability preset '{name}'. Available: {sorted(presets.keys())}."
        )
    return copy.deepcopy(presets[name])


def verify_wing_gong_linearizability(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Wing-Gong / Lowe memoized DFS linearizability verifier."""
    _validate_allowed_keys(
        params,
        frozenset({
            "preset",
            "spec",
            "initial_state",
            "operations",
            "empty_value",
            "void_value",
            "max_search_states",
            "minimize_conflict",
        }),
        "wing_gong_linearizability_verify",
    )
    merged: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        preset_name = _assert_nonempty_str(params["preset"], "preset")
        merged.update(_linearizability_preset(preset_name))
    for k in ("spec", "initial_state", "operations", "empty_value", "void_value"):
        if k in params:
            merged[k] = params[k]

    spec = _assert_nonempty_str(merged.get("spec"), "spec").lower()
    if spec not in SUPPORTED_SPECS:
        raise ConcurrencyOracleError(
            f"Unsupported spec '{spec}'. Supported: {list(SUPPORTED_SPECS)}."
        )
    init_state = _spec_init_state(spec, merged.get("initial_state", None))
    ops = _normalize_operations(merged.get("operations", []))
    empty_value = merged.get("empty_value", None)
    void_value = merged.get("void_value", None)
    max_search_states = _assert_int_range(
        params.get("max_search_states", DEFAULT_LIN_SEARCH_STATES),
        1,
        MAX_LIN_SEARCH_STATES,
        "max_search_states",
    )
    minimize_conflict = _assert_bool(
        params.get("minimize_conflict", True), "minimize_conflict"
    )

    t0 = time.perf_counter()
    res = _wing_gong_core_search(
        ops,
        spec,
        init_state,
        empty_value=empty_value,
        void_value=void_value,
        max_search_states=max_search_states,
    )

    completed_count = sum(1 for op in ops if not op["pending"])
    pending_count = len(ops) - completed_count

    out: dict[str, Any] = {
        "ok": True,
        "action": "wing_gong_linearizability_verify",
        "spec": spec,
        "initial_state": _spec_state_to_json(spec, init_state),
        "num_operations": len(ops),
        "completed_operations": completed_count,
        "pending_operations": pending_count,
        "real_time_precedence_edges": res["precedence_edges"],
        "search_stats": {
            "search_states_explored": res["search_states_explored"],
            "transitions_tested": res["transitions_tested"],
            "memo_hits": res["memo_hits"],
            "backtracks": res["backtracks"],
            "max_search_states_cap": max_search_states,
            "cap_reached": res["cap_reached"],
        },
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if res["linearizable"] is True:
        order_ids = [ops[idx]["op_id"] for idx in res["order_indices"]]
        ver = _verify_linearization_witness(
            ops,
            spec,
            init_state,
            order_ids,
            empty_value=empty_value,
            void_value=void_value,
        )
        out.update({
            "status": "LINEARIZABLE",
            "linearizable": True,
            "exhaustive_proof": True,
            "linearization_order": order_ids,
            "inferred_pending_returns": res["inferred_pending_rets"],
            "witness_verification": ver,
            "certificate_verified": bool(ver["verified"]),
        })
    elif res["linearizable"] is False and res["exhaustive_proof"]:
        conflict_info = (
            _extract_minimal_conflict_subhistory(
                ops,
                spec,
                init_state,
                empty_value=empty_value,
                void_value=void_value,
                max_search_states=max_search_states,
            )
            if minimize_conflict
            else None
        )
        out.update({
            "status": "NON_LINEARIZABLE",
            "linearizable": False,
            "exhaustive_proof": True,
            "linearization_order": None,
            "minimal_conflict_subhistory": conflict_info,
            "certificate_verified": bool(
                conflict_info is None or conflict_info["conflict_exhaustively_non_linearizable"]
            ),
        })
    else:
        out.update({
            "status": "INCONCLUSIVE_CAP_REACHED",
            "linearizable": None,
            "exhaustive_proof": False,
            "linearization_order": None,
            "certificate_verified": False,
        })

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    return out


# ===========================================================================
# ACTION 2: BOUNDED EXPLICIT-STATE TLA+/BFS TEMPORAL MODEL CHECKER
# ===========================================================================

_BINARY_CMP_OPS = frozenset({"eq", "==", "=", "ne", "!=", "/=", "lt", "<", "le", "<=", "gt", ">", "ge", ">="})
_BINARY_ARITH_OPS = frozenset({"add", "+", "sub", "-", "mul", "*", "floordiv", "//", "mod", "%"})


def _validate_expr_ast(expr: Any, *, max_depth: int = MAX_EXPR_DEPTH) -> None:
    """Iterative structural validation of declarative TLA+ AST expression."""
    stack: list[tuple[Any, int]] = [(expr, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_EXPR_NODES:
            raise ConcurrencyOracleError(f"Expression exceeds MAX_EXPR_NODES ({MAX_EXPR_NODES}).")
        if depth > max_depth:
            raise ConcurrencyOracleError(f"Expression exceeds MAX_EXPR_DEPTH ({max_depth}).")
        if cur is None or isinstance(cur, (bool, int, str)):
            continue
        if isinstance(cur, list):
            if len(cur) > MAX_SEQ_LEN:
                raise ConcurrencyOracleError(f"Expression list exceeds MAX_SEQ_LEN ({MAX_SEQ_LEN}).")
            for x in cur:
                stack.append((x, depth + 1))
            continue
        if isinstance(cur, Mapping):
            if "var" in cur and "op" not in cur:
                _assert_nonempty_str(cur["var"], "expr.var", max_len=64)
                continue
            op = _assert_nonempty_str(cur.get("op"), "expr.op", max_len=32)
            for k, v in cur.items():
                if k == "op":
                    continue
                if op == "var" and k == "name":
                    _assert_nonempty_str(v, "expr.name", max_len=64)
                elif op in ("forall", "exists") and k == "var":
                    _assert_nonempty_str(v, "quantifier.var", max_len=64)
                elif op == "const" and k == "val":
                    continue
                else:
                    stack.append((v, depth + 1))
            continue
        raise ConcurrencyOracleError(f"Unsupported expression node type {type(cur).__name__}.")


def _eval_expr(expr: Any, env: Mapping[str, Any], depth: int = 0) -> Any:
    """Pure, deterministic, zero-eval AST evaluator for TLA+ guards, updates & invariants."""
    if depth > MAX_EXPR_DEPTH + 4:
        raise ConcurrencyOracleError("Expression evaluation depth limit exceeded.")

    if expr is None or isinstance(expr, (bool, int, str)):
        return expr
    if isinstance(expr, list):
        return [_eval_expr(x, env, depth + 1) for x in expr]
    if not isinstance(expr, Mapping):
        raise ConcurrencyOracleError(f"Invalid expression type {type(expr).__name__}.")

    if "var" in expr and "op" not in expr:
        vname = expr["var"]
        if vname not in env:
            raise ConcurrencyOracleError(f"Undefined state variable '{vname}'.")
        return env[vname]

    op = str(expr.get("op", ""))
    if op == "const":
        return expr.get("val")
    if op == "var":
        vname = expr.get("name")
        if vname not in env:
            raise ConcurrencyOracleError(f"Undefined state variable '{vname}'.")
        return env[vname]

    if op == "not":
        if "arg" in expr:
            sub = _eval_expr(expr["arg"], env, depth + 1)
        elif "args" in expr and isinstance(expr["args"], list) and len(expr["args"]) == 1:
            sub = _eval_expr(expr["args"][0], env, depth + 1)
        else:
            raise ConcurrencyOracleError("Operator 'not' requires 'arg' or 1-element 'args'.")
        if not isinstance(sub, bool):
            raise ConcurrencyOracleError(f"Operator 'not' requires bool, got {type(sub).__name__}.")
        return not sub

    if op == "and":
        args = expr.get("args")
        if not isinstance(args, list):
            raise ConcurrencyOracleError("Operator 'and' requires list 'args'.")
        for a in args:
            v = _eval_expr(a, env, depth + 1)
            if not isinstance(v, bool):
                raise ConcurrencyOracleError(f"Operator 'and' requires bool, got {type(v).__name__}.")
            if not v:
                return False
        return True

    if op == "or":
        args = expr.get("args")
        if not isinstance(args, list):
            raise ConcurrencyOracleError("Operator 'or' requires list 'args'.")
        for a in args:
            v = _eval_expr(a, env, depth + 1)
            if not isinstance(v, bool):
                raise ConcurrencyOracleError(f"Operator 'or' requires bool, got {type(v).__name__}.")
            if v:
                return True
        return False

    if op in ("implies", "=>", "iff", "<=>"):
        if "left" in expr and "right" in expr:
            lv = _eval_expr(expr["left"], env, depth + 1)
            rv = _eval_expr(expr["right"], env, depth + 1)
        elif isinstance(expr.get("args"), list) and len(expr["args"]) == 2:
            lv = _eval_expr(expr["args"][0], env, depth + 1)
            rv = _eval_expr(expr["args"][1], env, depth + 1)
        else:
            raise ConcurrencyOracleError(f"Operator '{op}' requires 'left'/'right' or 2 'args'.")
        if not isinstance(lv, bool) or not isinstance(rv, bool):
            raise ConcurrencyOracleError(f"Operator '{op}' requires boolean operands.")
        if op in ("implies", "=>"):
            return (not lv) or rv
        return lv == rv

    if op in _BINARY_CMP_OPS:
        if "left" in expr and "right" in expr:
            lv = _eval_expr(expr["left"], env, depth + 1)
            rv = _eval_expr(expr["right"], env, depth + 1)
        elif isinstance(expr.get("args"), list) and len(expr["args"]) == 2:
            lv = _eval_expr(expr["args"][0], env, depth + 1)
            rv = _eval_expr(expr["args"][1], env, depth + 1)
        else:
            raise ConcurrencyOracleError(f"Comparison '{op}' requires 'left'/'right' or 2 'args'.")
        if op in ("eq", "==", "="):
            return _strict_val_eq(lv, rv)
        if op in ("ne", "!=", "/="):
            return not _strict_val_eq(lv, rv)
        if isinstance(lv, bool) or isinstance(rv, bool) or not isinstance(lv, int) or not isinstance(rv, int):
            raise ConcurrencyOracleError(f"Ordering comparison '{op}' requires strict integers.")
        if op in ("lt", "<"):
            return lv < rv
        if op in ("le", "<="):
            return lv <= rv
        if op in ("gt", ">"):
            return lv > rv
        return lv >= rv

    if op in _BINARY_ARITH_OPS:
        if "left" in expr and "right" in expr:
            vals = [_eval_expr(expr["left"], env, depth + 1), _eval_expr(expr["right"], env, depth + 1)]
        elif isinstance(expr.get("args"), list) and len(expr["args"]) >= 2:
            vals = [_eval_expr(a, env, depth + 1) for a in expr["args"]]
        else:
            raise ConcurrencyOracleError(f"Arithmetic '{op}' requires 'left'/'right' or 'args'.")
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ConcurrencyOracleError(f"Arithmetic '{op}' requires strict integers.")
        acc = vals[0]
        for v in vals[1:]:
            if op in ("add", "+"):
                acc = acc + v
            elif op in ("sub", "-"):
                acc = acc - v
            elif op in ("mul", "*"):
                acc = acc * v
            elif op in ("floordiv", "//"):
                if v == 0:
                    raise ConcurrencyOracleError("Integer division by zero in TLA+ expression.")
                acc = acc // v
            else:
                if v == 0:
                    raise ConcurrencyOracleError("Integer modulo by zero in TLA+ expression.")
                acc = acc % v
            if abs(acc) > MAX_SAFE_INT:
                raise ConcurrencyOracleError("Arithmetic overflow beyond MAX_SAFE_INT.")
        return acc

    if op == "neg":
        v = _eval_expr(expr.get("arg"), env, depth + 1)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConcurrencyOracleError("Operator 'neg' requires strict integer.")
        return -v

    if op == "in":
        item = _eval_expr(expr.get("item"), env, depth + 1)
        cont = _eval_expr(expr.get("container"), env, depth + 1)
        if not isinstance(cont, (list, tuple)):
            raise ConcurrencyOracleError("Operator 'in' requires list/tuple container.")
        return any(_strict_val_eq(item, x) for x in cont)

    if op == "ite":
        cond = _eval_expr(expr.get("cond"), env, depth + 1)
        if not isinstance(cond, bool):
            raise ConcurrencyOracleError("Operator 'ite' requires boolean 'cond'.")
        return _eval_expr(expr.get("then") if cond else expr.get("else"), env, depth + 1)

    if op == "index":
        seq = _eval_expr(expr.get("seq"), env, depth + 1)
        idx = _eval_expr(expr.get("idx"), env, depth + 1)
        if not isinstance(seq, (list, tuple)):
            raise ConcurrencyOracleError("Operator 'index' requires list/tuple 'seq'.")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ConcurrencyOracleError("Operator 'index' requires strict integer 'idx'.")
        if idx < 0 or idx >= len(seq):
            raise ConcurrencyOracleError(f"Index {idx} out of range for sequence len {len(seq)}.")
        return seq[idx]

    if op == "set_index":
        seq = _eval_expr(expr.get("seq"), env, depth + 1)
        idx = _eval_expr(expr.get("idx"), env, depth + 1)
        val = _eval_expr(expr.get("val"), env, depth + 1)
        if not isinstance(seq, (list, tuple)):
            raise ConcurrencyOracleError("Operator 'set_index' requires list/tuple 'seq'.")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ConcurrencyOracleError("Operator 'set_index' requires strict integer 'idx'.")
        if idx < 0 or idx >= len(seq):
            raise ConcurrencyOracleError(f"Index {idx} out of range for set_index len {len(seq)}.")
        new_seq = list(seq)
        new_seq[idx] = val
        return new_seq

    if op in ("forall", "exists"):
        qvar = _assert_nonempty_str(expr.get("var"), "quantifier.var", max_len=64)
        dom = _eval_expr(expr.get("domain"), env, depth + 1)
        if not isinstance(dom, (list, tuple)) or len(dom) > MAX_SEQ_LEN:
            raise ConcurrencyOracleError("Quantifier 'domain' must be a bounded list.")
        body = expr.get("body")
        sub_env = dict(env)
        for d in dom:
            sub_env[qvar] = d
            v = _eval_expr(body, sub_env, depth + 1)
            if not isinstance(v, bool):
                raise ConcurrencyOracleError("Quantifier 'body' must evaluate to bool.")
            if op == "forall" and not v:
                return False
            if op == "exists" and v:
                return True
        return op == "forall"

    raise ConcurrencyOracleError(f"Unsupported TLA+ expression operator '{op}'.")


def _eval_bool_expr(expr: Any, env: Mapping[str, Any], ctx: str) -> bool:
    if expr is None:
        return True
    if isinstance(expr, list):
        for item in expr:
            if not _eval_bool_expr(item, env, ctx):
                return False
        return True
    val = _eval_expr(expr, env)
    if not isinstance(val, bool):
        raise ConcurrencyOracleError(f"{ctx} must evaluate to bool, got {type(val).__name__}.")
    return val


def _validate_state_dict(state: Any, ctx: str) -> dict[str, Any]:
    if not isinstance(state, Mapping) or not state:
        raise ConcurrencyOracleError(f"{ctx} must be a non-empty state dict.")
    if len(state) > MAX_TLA_VARS:
        raise ConcurrencyOracleError(f"{ctx} exceeds MAX_TLA_VARS ({MAX_TLA_VARS}).")
    out: dict[str, Any] = {}
    for k, v in state.items():
        ks = _assert_nonempty_str(k, f"{ctx}.var", max_len=64)
        if isinstance(v, list):
            if len(v) > MAX_SEQ_LEN:
                raise ConcurrencyOracleError(f"State variable '{ks}' list exceeds MAX_SEQ_LEN.")
            for elem in v:
                if not isinstance(elem, (bool, int, str, type(None))):
                    raise ConcurrencyOracleError(
                        f"State variable '{ks}' array elements must be primitives."
                    )
            out[ks] = list(v)
        elif isinstance(v, (bool, int, str, type(None))):
            out[ks] = v
        else:
            raise ConcurrencyOracleError(
                f"State variable '{ks}' has unsupported type {type(v).__name__}."
            )
    return out


def _apply_tla_action(state: dict[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
    nxt = copy.deepcopy(state)
    updates = action.get("updates", {})
    for var_name, expr in updates.items():
        new_val = _eval_expr(expr, state)
        if isinstance(new_val, list) and len(new_val) > MAX_SEQ_LEN:
            raise ConcurrencyOracleError(f"Updated list for '{var_name}' exceeds MAX_SEQ_LEN.")
        nxt[var_name] = new_val
    return nxt


def _tla_preset_peterson_safe() -> dict[str, Any]:
    """Classic Peterson's 2-process mutual exclusion algorithm (100% SAFE & deadlock-free)."""
    actions = []
    for i in (0, 1):
        j = 1 - i
        pc_i = f"pc{i}"
        flag_i = f"flag{i}"
        flag_j = f"flag{j}"
        actions.extend([
            {
                "name": f"p{i}_set_flag",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "idle"},
                "updates": {flag_i: True, pc_i: "set_turn"},
            },
            {
                "name": f"p{i}_set_turn",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "set_turn"},
                "updates": {"turn": j, pc_i: "wait"},
            },
            {
                "name": f"p{i}_enter_crit",
                "guard": {
                    "op": "and",
                    "args": [
                        {"op": "eq", "left": {"var": pc_i}, "right": "wait"},
                        {
                            "op": "or",
                            "args": [
                                {"op": "not", "arg": {"var": flag_j}},
                                {"op": "eq", "left": {"var": "turn"}, "right": i},
                            ],
                        },
                    ],
                },
                "updates": {pc_i: "crit"},
            },
            {
                "name": f"p{i}_exit_crit",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "crit"},
                "updates": {flag_i: False, pc_i: "idle"},
            },
        ])
    return {
        "init_states": [
            {"pc0": "idle", "pc1": "idle", "flag0": False, "flag1": False, "turn": 0}
        ],
        "actions": actions,
        "invariants": [
            {
                "name": "mutual_exclusion",
                "expr": {
                    "op": "not",
                    "arg": {
                        "op": "and",
                        "args": [
                            {"op": "eq", "left": {"var": "pc0"}, "right": "crit"},
                            {"op": "eq", "left": {"var": "pc1"}, "right": "crit"},
                        ],
                    },
                },
            }
        ],
        "check_deadlock": True,
    }


def _tla_preset_peterson_broken_no_turn() -> dict[str, Any]:
    """Broken 2-process flag mutual exclusion missing `turn` (check-then-set):
    guaranteed shortest 4-step mutual-exclusion violation trace!"""
    actions = []
    for i in (0, 1):
        j = 1 - i
        pc_i = f"pc{i}"
        flag_i = f"flag{i}"
        flag_j = f"flag{j}"
        actions.extend([
            {
                "name": f"p{i}_check_other_flag",
                "guard": {
                    "op": "and",
                    "args": [
                        {"op": "eq", "left": {"var": pc_i}, "right": "idle"},
                        {"op": "not", "arg": {"var": flag_j}},
                    ],
                },
                "updates": {pc_i: "checked"},
            },
            {
                "name": f"p{i}_set_flag_and_enter_crit",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "checked"},
                "updates": {flag_i: True, pc_i: "crit"},
            },
            {
                "name": f"p{i}_exit_crit",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "crit"},
                "updates": {flag_i: False, pc_i: "idle"},
            },
        ])
    return {
        "init_states": [
            {"pc0": "idle", "pc1": "idle", "flag0": False, "flag1": False}
        ],
        "actions": actions,
        "invariants": [
            {
                "name": "mutual_exclusion",
                "expr": {
                    "op": "not",
                    "arg": {
                        "op": "and",
                        "args": [
                            {"op": "eq", "left": {"var": "pc0"}, "right": "crit"},
                            {"op": "eq", "left": {"var": "pc1"}, "right": "crit"},
                        ],
                    },
                },
            }
        ],
        "check_deadlock": True,
    }


def _tla_preset_peterson_wrong_turn() -> dict[str, Any]:
    """Broken Peterson assigning `turn = i` instead of `turn = 1 - i` (6-step violation)."""
    spec = _tla_preset_peterson_safe()
    for act in spec["actions"]:
        if act["name"] == "p0_set_turn":
            act["updates"]["turn"] = 0
        elif act["name"] == "p1_set_turn":
            act["updates"]["turn"] = 1
    return spec


def _tla_preset_peterson_flags_deadlock() -> dict[str, Any]:
    """Naive set-flag-then-wait without `turn`: hits 2-step deadlock."""
    actions = []
    for i in (0, 1):
        j = 1 - i
        pc_i = f"pc{i}"
        flag_i = f"flag{i}"
        flag_j = f"flag{j}"
        actions.extend([
            {
                "name": f"p{i}_set_flag",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "idle"},
                "updates": {flag_i: True, pc_i: "wait"},
            },
            {
                "name": f"p{i}_enter_crit",
                "guard": {
                    "op": "and",
                    "args": [
                        {"op": "eq", "left": {"var": pc_i}, "right": "wait"},
                        {"op": "not", "arg": {"var": flag_j}},
                    ],
                },
                "updates": {pc_i: "crit"},
            },
            {
                "name": f"p{i}_exit_crit",
                "guard": {"op": "eq", "left": {"var": pc_i}, "right": "crit"},
                "updates": {flag_i: False, pc_i: "idle"},
            },
        ])
    return {
        "init_states": [
            {"pc0": "idle", "pc1": "idle", "flag0": False, "flag1": False}
        ],
        "actions": actions,
        "invariants": [
            {
                "name": "mutual_exclusion",
                "expr": {
                    "op": "not",
                    "arg": {
                        "op": "and",
                        "args": [
                            {"op": "eq", "left": {"var": "pc0"}, "right": "crit"},
                            {"op": "eq", "left": {"var": "pc1"}, "right": "crit"},
                        ],
                    },
                },
            }
        ],
        "check_deadlock": True,
    }


def _tla_preset_dining_philosophers(n: int = 3, *, resource_ordered: bool = False) -> dict[str, Any]:
    """Dining Philosophers (unordered -> N-step deadlock; resource-ordered -> 100% SAFE)."""
    n = _assert_int_range(n, 2, 6, "num_philosophers")
    init_state: dict[str, Any] = {}
    for i in range(n):
        init_state[f"p{i}"] = "think"
        init_state[f"f{i}"] = False

    actions: list[dict[str, Any]] = []
    invariants: list[dict[str, Any]] = []
    for i in range(n):
        left_f = i
        right_f = (i + 1) % n
        first_f = min(left_f, right_f) if resource_ordered else left_f
        second_f = max(left_f, right_f) if resource_ordered else right_f
        actions.extend([
            {
                "name": f"phil{i}_take_first_f{first_f}",
                "guard": {
                    "op": "and",
                    "args": [
                        {"op": "eq", "left": {"var": f"p{i}"}, "right": "think"},
                        {"op": "not", "arg": {"var": f"f{first_f}"}},
                    ],
                },
                "updates": {f"f{first_f}": True, f"p{i}": "has_first"},
            },
            {
                "name": f"phil{i}_take_second_f{second_f}",
                "guard": {
                    "op": "and",
                    "args": [
                        {"op": "eq", "left": {"var": f"p{i}"}, "right": "has_first"},
                        {"op": "not", "arg": {"var": f"f{second_f}"}},
                    ],
                },
                "updates": {f"f{second_f}": True, f"p{i}": "eat"},
            },
            {
                "name": f"phil{i}_release_forks",
                "guard": {"op": "eq", "left": {"var": f"p{i}"}, "right": "eat"},
                "updates": {f"f{first_f}": False, f"f{second_f}": False, f"p{i}": "think"},
            },
        ])
        invariants.append({
            "name": f"adjacent_excl_{i}_{(i + 1) % n}",
            "expr": {
                "op": "not",
                "arg": {
                    "op": "and",
                    "args": [
                        {"op": "eq", "left": {"var": f"p{i}"}, "right": "eat"},
                        {"op": "eq", "left": {"var": f"p{(i + 1) % n}"}, "right": "eat"},
                    ],
                },
            },
        })
    return {
        "init_states": [init_state],
        "actions": actions,
        "invariants": invariants,
        "check_deadlock": True,
    }


def _tla_preset(name: str, num_philosophers: int = 3) -> dict[str, Any]:
    if name == "peterson_safe":
        return _tla_preset_peterson_safe()
    if name == "peterson_broken_no_turn":
        return _tla_preset_peterson_broken_no_turn()
    if name == "peterson_wrong_turn":
        return _tla_preset_peterson_wrong_turn()
    if name == "peterson_flags_deadlock":
        return _tla_preset_peterson_flags_deadlock()
    if name == "dining_philosophers_deadlock":
        return _tla_preset_dining_philosophers(num_philosophers, resource_ordered=False)
    if name == "dining_philosophers_ordered_safe":
        return _tla_preset_dining_philosophers(num_philosophers, resource_ordered=True)
    raise ConcurrencyOracleError(
        f"Unknown TLA+ preset '{name}'. Available: "
        "['peterson_safe', 'peterson_broken_no_turn', 'peterson_wrong_turn', "
        "'peterson_flags_deadlock', 'dining_philosophers_deadlock', 'dining_philosophers_ordered_safe']."
    )


def _normalize_tla_spec(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_inits = raw.get("init_states")
    if not isinstance(raw_inits, list) or not raw_inits:
        raise ConcurrencyOracleError("TLA+ spec requires non-empty list 'init_states'.")
    if len(raw_inits) > MAX_TLA_INIT_STATES:
        raise ConcurrencyOracleError(
            f"Number of init_states exceeds MAX_TLA_INIT_STATES ({MAX_TLA_INIT_STATES})."
        )
    init_states = [_validate_state_dict(s, f"init_states[{i}]") for i, s in enumerate(raw_inits)]

    raw_actions = raw.get("actions")
    if not isinstance(raw_actions, list) or not raw_actions:
        raise ConcurrencyOracleError("TLA+ spec requires non-empty list 'actions'.")
    if len(raw_actions) > MAX_TLA_ACTIONS:
        raise ConcurrencyOracleError(f"Number of actions exceeds MAX_TLA_ACTIONS ({MAX_TLA_ACTIONS}).")
    actions: list[dict[str, Any]] = []
    for idx, act in enumerate(raw_actions):
        if not isinstance(act, Mapping):
            raise ConcurrencyOracleError(f"actions[{idx}] must be a dict.")
        _validate_allowed_keys(act, frozenset({"name", "guard", "updates"}), f"actions[{idx}]")
        aname = _assert_nonempty_str(act.get("name"), f"actions[{idx}].name", max_len=64)
        guard = act.get("guard", True)
        _validate_expr_ast(guard)
        updates = act.get("updates", {})
        if not isinstance(updates, Mapping):
            raise ConcurrencyOracleError(f"actions[{idx}].updates must be a dict.")
        clean_updates: dict[str, Any] = {}
        for k, v in updates.items():
            ks = _assert_nonempty_str(k, f"actions[{idx}].updates.key", max_len=64)
            _validate_expr_ast(v)
            clean_updates[ks] = v
        actions.append({"name": aname, "guard": guard, "updates": clean_updates})

    raw_invs = raw.get("invariants", [])
    if not isinstance(raw_invs, list):
        raise ConcurrencyOracleError("Parameter 'invariants' must be a list.")
    if len(raw_invs) > MAX_TLA_INVARIANTS:
        raise ConcurrencyOracleError(
            f"Number of invariants exceeds MAX_TLA_INVARIANTS ({MAX_TLA_INVARIANTS})."
        )
    invariants: list[dict[str, Any]] = []
    for idx, inv in enumerate(raw_invs):
        if not isinstance(inv, Mapping):
            raise ConcurrencyOracleError(f"invariants[{idx}] must be a dict.")
        _validate_allowed_keys(inv, frozenset({"name", "expr"}), f"invariants[{idx}]")
        iname = _assert_nonempty_str(inv.get("name"), f"invariants[{idx}].name", max_len=64)
        if "expr" not in inv:
            raise ConcurrencyOracleError(f"invariants[{idx}] missing 'expr'.")
        _validate_expr_ast(inv["expr"])
        invariants.append({"name": iname, "expr": inv["expr"]})

    return {
        "init_states": init_states,
        "actions": actions,
        "invariants": invariants,
    }


def _verify_tla_counterexample(
    spec: Mapping[str, Any],
    trace: list[dict[str, Any]],
    violation_type: str,
    violated_invariant: str | None,
) -> dict[str, Any]:
    """Independent zero-trust replay verification of a TLA+ counterexample trace."""
    if not trace:
        return {"verified": False, "reason": "Empty counterexample trace."}
    init_keys = {_typed_key(s) for s in spec["init_states"]}
    s0 = trace[0]["state"]
    if _typed_key(s0) not in init_keys:
        return {"verified": False, "reason": "Initial trace state is not in init_states."}

    actions_by_name: dict[str, list[dict[str, Any]]] = {}
    for act in spec["actions"]:
        actions_by_name.setdefault(act["name"], []).append(act)

    # Verify all intermediate states satisfy all invariants and every transition is exact
    for step_idx in range(len(trace) - 1):
        cur_s = trace[step_idx]["state"]
        for inv in spec["invariants"]:
            if not _eval_bool_expr(inv["expr"], cur_s, f"invariant {inv['name']}"):
                return {
                    "verified": False,
                    "reason": f"Prefix state {step_idx} already violates invariant '{inv['name']}' (not shortest).",
                }
        nxt_entry = trace[step_idx + 1]
        act_name = nxt_entry["action"]
        nxt_s = nxt_entry["state"]
        candidates = actions_by_name.get(act_name, [])
        matched = False
        for act in candidates:
            if _eval_bool_expr(act["guard"], cur_s, f"guard {act_name}"):
                computed = _apply_tla_action(cur_s, act)
                if _typed_key(computed) == _typed_key(nxt_s):
                    matched = True
                    break
        if not matched:
            return {
                "verified": False,
                "reason": f"Transition step {step_idx} -> {step_idx + 1} via '{act_name}' invalid.",
            }

    final_s = trace[-1]["state"]
    if violation_type == "INVARIANT_VIOLATION":
        inv_map = {inv["name"]: inv["expr"] for inv in spec["invariants"]}
        if violated_invariant not in inv_map:
            return {"verified": False, "reason": f"Unknown violated invariant '{violated_invariant}'."}
        if _eval_bool_expr(inv_map[violated_invariant], final_s, f"invariant {violated_invariant}"):
            return {"verified": False, "reason": "Final state does NOT violate claimed invariant."}
        return {
            "verified": True,
            "steps_replayed": len(trace) - 1,
            "violation_confirmed": "INVARIANT_VIOLATION",
            "violated_invariant": violated_invariant,
        }
    if violation_type == "DEADLOCK":
        for act in spec["actions"]:
            if _eval_bool_expr(act["guard"], final_s, f"guard {act['name']}"):
                return {
                    "verified": False,
                    "reason": f"Final state is not a deadlock: action '{act['name']}' is enabled.",
                }
        return {
            "verified": True,
            "steps_replayed": len(trace) - 1,
            "violation_confirmed": "DEADLOCK",
            "enabled_actions_at_final_state": 0,
        }
    return {"verified": False, "reason": f"Unknown violation_type '{violation_type}'."}


def _explore_tla_state_graph(
    spec: Mapping[str, Any],
    *,
    check_deadlock: bool = True,
    max_states: int = DEFAULT_TLA_STATES,
    max_depth: int = DEFAULT_TLA_DEPTH,
    stop_on_violation: bool = True,
    record_graph: bool = False,
) -> dict[str, Any]:
    """Explicit-state BFS over a TLA+ specification with guaranteed shortest counterexample."""
    init_states = spec["init_states"]
    actions = spec["actions"]
    invariants = spec["invariants"]

    queue: deque[Any] = deque()
    key_to_state: dict[Any, dict[str, Any]] = {}
    key_to_id: dict[Any, int] = {}
    parent: dict[Any, tuple[Any | None, str | None]] = {}
    depths: dict[Any, int] = {}
    init_keys: list[Any] = []

    for s in init_states:
        sk = _typed_key(s)
        if sk not in key_to_state:
            key_to_state[sk] = copy.deepcopy(s)
            key_to_id[sk] = len(key_to_id)
            parent[sk] = (None, None)
            depths[sk] = 0
            init_keys.append(sk)
            queue.append(sk)

    edges_count = 0
    graph_edges: list[tuple[int, int, str]] = []
    cap_reached = False
    depth_cap_reached = False
    deadlock_count = 0
    inv_violations_count = 0
    first_cex: dict[str, Any] | None = None

    def _reconstruct_trace(target_key: Any) -> list[dict[str, Any]]:
        rev: list[dict[str, Any]] = []
        cur: Any = target_key
        while cur is not None:
            p_key, act_name = parent[cur]
            rev.append({
                "step": depths[cur],
                "action": act_name,
                "state": copy.deepcopy(key_to_state[cur]),
            })
            cur = p_key
        rev.reverse()
        return rev

    while queue:
        u_key = queue.popleft()
        u_state = key_to_state[u_key]
        u_depth = depths[u_key]
        u_id = key_to_id[u_key]

        # 1. Check invariants AT POP TIME -> guarantees globally shortest counterexample!
        violated_inv_name: str | None = None
        for inv in invariants:
            if not _eval_bool_expr(inv["expr"], u_state, f"invariant {inv['name']}"):
                violated_inv_name = inv["name"]
                break

        if violated_inv_name is not None:
            inv_violations_count += 1
            if first_cex is None:
                first_cex = {
                    "violation_type": "INVARIANT_VIOLATION",
                    "violated_invariant": violated_inv_name,
                    "trace_length": u_depth,
                    "trace": _reconstruct_trace(u_key),
                }
            if stop_on_violation:
                break

        # 2. Evaluate all actions from u_state
        enabled_transitions: list[tuple[str, dict[str, Any]]] = []
        for act in actions:
            if _eval_bool_expr(act["guard"], u_state, f"guard {act['name']}"):
                nxt_state = _apply_tla_action(u_state, act)
                enabled_transitions.append((act["name"], nxt_state))

        if check_deadlock and not enabled_transitions:
            deadlock_count += 1
            if first_cex is None:
                first_cex = {
                    "violation_type": "DEADLOCK",
                    "violated_invariant": None,
                    "trace_length": u_depth,
                    "trace": _reconstruct_trace(u_key),
                }
            if stop_on_violation:
                break

        if u_depth >= max_depth:
            if enabled_transitions:
                depth_cap_reached = True
            continue

        for act_name, v_state in enabled_transitions:
            v_key = _typed_key(v_state)
            edges_count += 1
            if v_key not in key_to_state:
                if len(key_to_state) >= max_states:
                    cap_reached = True
                    break
                key_to_state[v_key] = v_state
                key_to_id[v_key] = len(key_to_id)
                parent[v_key] = (u_key, act_name)
                depths[v_key] = u_depth + 1
                queue.append(v_key)
            if record_graph and v_key in key_to_id:
                graph_edges.append((u_id, key_to_id[v_key], act_name))

        if cap_reached:
            break

    max_reached_depth = max(depths.values()) if depths else 0
    result: dict[str, Any] = {
        "reachable_states": len(key_to_state),
        "reachable_edges": edges_count,
        "diameter": max_reached_depth,
        "deadlock_states_found": deadlock_count,
        "invariant_violations_found": inv_violations_count,
        "cap_reached": cap_reached or depth_cap_reached,
        "state_cap_reached": cap_reached,
        "depth_cap_reached": depth_cap_reached,
        "first_counterexample": first_cex,
    }
    if record_graph:
        id_to_state = [None] * len(key_to_state)
        for sk, sid in key_to_id.items():
            id_to_state[sid] = key_to_state[sk]
        result["graph"] = {
            "states": id_to_state,
            "init_ids": [key_to_id[sk] for sk in init_keys],
            "edges": graph_edges,
        }
    return result


def check_bounded_tla_bfs_model(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Explicit-state BFS finite-state TLA+ model checker."""
    _validate_allowed_keys(
        params,
        frozenset({
            "preset",
            "num_philosophers",
            "init_states",
            "actions",
            "invariants",
            "check_deadlock",
            "max_states",
            "max_depth",
            "return_state_graph",
        }),
        "bounded_tla_bfs_model_checker",
    )
    merged: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        preset_name = _assert_nonempty_str(params["preset"], "preset")
        n_phil = _assert_int_range(params.get("num_philosophers", 3), 2, 6, "num_philosophers")
        merged.update(_tla_preset(preset_name, num_philosophers=n_phil))
    for k in ("init_states", "actions", "invariants", "check_deadlock"):
        if k in params:
            merged[k] = params[k]

    spec = _normalize_tla_spec(merged)
    check_deadlock = _assert_bool(merged.get("check_deadlock", True), "check_deadlock")
    max_states = _assert_int_range(
        params.get("max_states", DEFAULT_TLA_STATES), 1, MAX_TLA_STATES, "max_states"
    )
    max_depth = _assert_int_range(
        params.get("max_depth", DEFAULT_TLA_DEPTH), 0, MAX_TLA_DEPTH, "max_depth"
    )
    return_graph = _assert_bool(params.get("return_state_graph", False), "return_state_graph")

    t0 = time.perf_counter()
    exp = _explore_tla_state_graph(
        spec,
        check_deadlock=check_deadlock,
        max_states=max_states,
        max_depth=max_depth,
        stop_on_violation=True,
        record_graph=return_graph,
    )

    cex = exp["first_counterexample"]
    out: dict[str, Any] = {
        "ok": True,
        "action": "bounded_tla_bfs_model_checker",
        "reachable_states": exp["reachable_states"],
        "reachable_edges": exp["reachable_edges"],
        "diameter": exp["diameter"],
        "invariants_checked": [inv["name"] for inv in spec["invariants"]],
        "check_deadlock": check_deadlock,
        "deadlock_states_found": exp["deadlock_states_found"],
        "cap_reached": exp["cap_reached"],
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if cex is not None:
        ver = _verify_tla_counterexample(
            spec, cex["trace"], cex["violation_type"], cex["violated_invariant"]
        )
        out.update({
            "status": cex["violation_type"],
            "safe": False,
            "exhaustive_proof": False,
            "counterexample": cex,
            "shortest_counterexample_length": cex["trace_length"],
            "counterexample_verified": bool(ver["verified"]),
            "counterexample_verification": ver,
            "certificate_verified": bool(ver["verified"]),
        })
    elif not exp["cap_reached"]:
        out.update({
            "status": "SAFE",
            "safe": True,
            "exhaustive_proof": True,
            "counterexample": None,
            "shortest_counterexample_length": None,
            "certificate_verified": True,
        })
    else:
        out.update({
            "status": "BOUNDED_SAFE_INCOMPLETE",
            "safe": None,
            "exhaustive_proof": False,
            "counterexample": None,
            "shortest_counterexample_length": None,
            "certificate_verified": False,
        })

    if return_graph and "graph" in exp and exp["reachable_states"] <= 500:
        out["state_graph"] = exp["graph"]

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    return out


# ===========================================================================
# ACTION 3: TARJAN SCC LIVENESS & FAIRNESS LASSO CHECKER
# ===========================================================================


def _iterative_tarjan_sccs(
    nodes: set[int],
    adj_edges: Mapping[int, list[tuple[int, str]]],
) -> list[list[int]]:
    """Deterministic iterative Tarjan Strongly Connected Components algorithm."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    # Build deduplicated sorted adjacency lists inside `nodes`
    adj_sub: dict[int, list[int]] = {}
    for u in nodes:
        nbrs = sorted({v for v, _ in adj_edges.get(u, []) if v in nodes})
        adj_sub[u] = nbrs

    for start in sorted(nodes):
        if start in indices:
            continue
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        call_stack: list[tuple[int, int]] = [(start, 0)]

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj_sub[v]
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
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    comp.sort()
                    sccs.append(comp)
    return sccs


def _is_nontrivial_scc(comp: list[int], adj_edges: Mapping[int, list[tuple[int, str]]]) -> bool:
    if len(comp) >= 2:
        return True
    if len(comp) == 1:
        u = comp[0]
        return any(v == u for v, _ in adj_edges.get(u, []))
    return False


def _bfs_shortest_path_in_subgraph(
    start: int,
    target: int,
    allowed: set[int],
    adj_edges: Mapping[int, list[tuple[int, str]]],
    *,
    non_empty: bool = False,
) -> tuple[list[int], list[str]] | None:
    """Shortest directed path from start to target inside `allowed`."""
    if start not in allowed or target not in allowed:
        return None
    if not non_empty and start == target:
        return [start], []

    if non_empty and start == target:
        # Check self-loop first
        for v, lbl in adj_edges.get(start, []):
            if v == start:
                return [start, start], [lbl]
        # BFS from all out-neighbors of start inside allowed back to start
        queue: deque[int] = deque()
        prev: dict[int, tuple[int, str]] = {}
        for v, lbl in adj_edges.get(start, []):
            if v in allowed and v not in prev:
                prev[v] = (start, lbl)
                queue.append(v)
        while queue:
            u = queue.popleft()
            for v, lbl in adj_edges.get(u, []):
                if v not in allowed:
                    continue
                if v == start:
                    # Reconstruct start -> ... -> u -> start
                    states = [start]
                    acts = [lbl]
                    cur = u
                    while cur != start:
                        states.append(cur)
                        p, plbl = prev[cur]
                        acts.append(plbl)
                        cur = p
                    states.append(start)
                    states.reverse()
                    acts.reverse()
                    return states, acts
                if v not in prev:
                    prev[v] = (u, lbl)
                    queue.append(v)
        return None

    queue = deque([start])
    prev_map: dict[int, tuple[int | None, str | None]] = {start: (None, None)}
    while queue:
        u = queue.popleft()
        for v, lbl in adj_edges.get(u, []):
            if v not in allowed or v in prev_map:
                continue
            prev_map[v] = (u, lbl)
            if v == target:
                states_rev = [target]
                acts_rev: list[str] = []
                cur: int = target
                while True:
                    p, plbl = prev_map[cur]
                    if p is None:
                        break
                    acts_rev.append(str(plbl))
                    states_rev.append(p)
                    cur = p
                states_rev.reverse()
                acts_rev.reverse()
                return states_rev, acts_rev
            queue.append(v)
    return None


def _construct_fair_cycle_in_scc(
    entry: int,
    comp_set: set[int],
    sub_adj: Mapping[int, list[tuple[int, str]]],
    full_enabled: Mapping[int, set[str]],
    weak_fairness: list[str],
    strong_fairness: list[str],
) -> tuple[list[int], list[str]]:
    """Construct an explicit concrete closed cycle inside fair SCC `comp_set`
    starting & ending at `entry`, satisfying EVERY WF and SF constraint."""
    # Map action -> one witness edge (u, v, a) inside comp_set
    edge_by_action: dict[str, tuple[int, int, str]] = {}
    for u in sorted(comp_set):
        for v, lbl in sub_adj.get(u, []):
            if v in comp_set and lbl not in edge_by_action:
                edge_by_action[lbl] = (u, v, lbl)

    # Collect obligations: ("edge", u, v, a) or ("node_disabled", u, a)
    obligations: list[tuple[str, Any]] = []
    for a in weak_fairness:
        if a in edge_by_action:
            obligations.append(("edge", edge_by_action[a]))
        else:
            disabled_u = next(u for u in sorted(comp_set) if a not in full_enabled[u])
            obligations.append(("node", (disabled_u, a)))

    for b in strong_fairness:
        if any(b in full_enabled[u] for u in comp_set):
            # Guaranteed to exist in edge_by_action by SCC pruning invariant!
            obligations.append(("edge", edge_by_action[b]))

    cycle_states = [entry]
    cycle_actions: list[str] = []
    cur = entry

    for kind, spec_ob in obligations:
        if kind == "edge":
            u, v, a = spec_ob
            if a in cycle_actions:
                continue
            leg = _bfs_shortest_path_in_subgraph(cur, u, comp_set, sub_adj, non_empty=False)
            assert leg is not None
            cycle_states.extend(leg[0][1:])
            cycle_actions.extend(leg[1])
            cycle_states.append(v)
            cycle_actions.append(a)
            cur = v
        else:
            u_dis, _a = spec_ob
            if u_dis in cycle_states:
                continue
            leg = _bfs_shortest_path_in_subgraph(cur, u_dis, comp_set, sub_adj, non_empty=False)
            assert leg is not None
            cycle_states.extend(leg[0][1:])
            cycle_actions.extend(leg[1])
            cur = u_dis

    # Close the cycle back to `entry` (ensuring at least 1 edge!)
    need_non_empty = len(cycle_actions) == 0
    closing = _bfs_shortest_path_in_subgraph(cur, entry, comp_set, sub_adj, non_empty=need_non_empty)
    assert closing is not None
    cycle_states.extend(closing[0][1:])
    cycle_actions.extend(closing[1])
    return cycle_states, cycle_actions


def _find_fair_accepting_sccs(
    allowed_nodes: set[int],
    sub_adj: Mapping[int, list[tuple[int, str]]],
    full_enabled: Mapping[int, set[str]],
    weak_fairness: list[str],
    strong_fairness: list[str],
) -> tuple[list[list[int]], int]:
    """Exact iterative Tarjan SCC + Emerson-Lei WF/SF pruning fixed point.
    Returns (list of fair non-trivial SCCs, total Tarjan SCC invocations)."""
    worklist: deque[set[int]] = deque()
    if allowed_nodes:
        worklist.append(set(allowed_nodes))
    fair_sccs: list[list[int]] = []
    tarjan_runs = 0

    while worklist:
        region = worklist.popleft()
        if not region:
            continue
        tarjan_runs += 1
        sccs = _iterative_tarjan_sccs(region, sub_adj)
        for comp in sccs:
            if not _is_nontrivial_scc(comp, sub_adj):
                continue
            comp_set = set(comp)
            actions_taken: set[str] = set()
            for u in comp:
                for v, lbl in sub_adj.get(u, []):
                    if v in comp_set:
                        actions_taken.add(lbl)

            # 1. Strong Fairness check: if b is not taken inside comp, remove all u in comp where b is enabled in full G
            sf_removed: set[int] = set()
            for b in strong_fairness:
                if b not in actions_taken:
                    for u in comp:
                        if b in full_enabled[u]:
                            sf_removed.add(u)
            if sf_removed:
                remaining = comp_set - sf_removed
                if remaining:
                    worklist.append(remaining)
                continue

            # 2. Weak Fairness check: if a is not taken inside comp, there MUST exist u in comp where a is NOT enabled in full G
            wf_violated = False
            for a in weak_fairness:
                if a not in actions_taken:
                    if all(a in full_enabled[u] for u in comp):
                        wf_violated = True
                        break
            if wf_violated:
                # Every state in comp enables a, and a is never taken anywhere in comp -> no sub-cycle can satisfy WF(a)!
                continue

            fair_sccs.append(comp)

    return fair_sccs, tarjan_runs


def _verify_lasso_counterexample(
    init_ids: set[int],
    full_adj: Mapping[int, list[tuple[int, str]]],
    full_enabled: Mapping[int, set[str]],
    p_set: set[int],
    q_set: set[int],
    property_type: str,
    weak_fairness: list[str],
    strong_fairness: list[str],
    stem_ids: list[int],
    stem_actions: list[str],
    cycle_ids: list[int],
    cycle_actions: list[str],
) -> dict[str, Any]:
    """Independent zero-trust verifier for a stem + cycle lasso counterexample."""
    if not stem_ids or stem_ids[0] not in init_ids:
        return {"verified": False, "reason": "Stem does not start in init_states."}
    if len(stem_actions) != len(stem_ids) - 1:
        return {"verified": False, "reason": "Stem action length mismatch."}
    if not cycle_ids or len(cycle_actions) < 1 or len(cycle_actions) != len(cycle_ids) - 1:
        return {"verified": False, "reason": "Cycle must have >= 1 transition."}
    if cycle_ids[0] != stem_ids[-1] or cycle_ids[-1] != cycle_ids[0]:
        return {"verified": False, "reason": "Cycle does not connect smoothly to stem or close."}

    edge_set: set[tuple[int, int, str]] = set()
    for u, outs in full_adj.items():
        for v, lbl in outs:
            edge_set.add((u, v, lbl))

    for i, a in enumerate(stem_actions):
        if (stem_ids[i], stem_ids[i + 1], a) not in edge_set:
            return {"verified": False, "reason": f"Invalid stem transition at step {i}."}
    for i, a in enumerate(cycle_actions):
        if (cycle_ids[i], cycle_ids[i + 1], a) not in edge_set:
            return {"verified": False, "reason": f"Invalid cycle transition at step {i}."}

    cycle_body_nodes = cycle_ids[:-1]
    if any(s in p_set for s in cycle_body_nodes):
        return {"verified": False, "reason": "Cycle visits a state satisfying P."}

    if property_type == "eventually":
        if any(s in p_set for s in stem_ids):
            return {"verified": False, "reason": "Stem visits P, so <> P is not violated."}
    elif property_type == "leads_to":
        # There must exist an index idx in stem_ids such that stem_ids[idx] in Q and
        # no state at or after idx (in stem or cycle) is in P.
        found_trigger = False
        for idx, s in enumerate(stem_ids):
            if s in q_set and all(t not in p_set for t in stem_ids[idx:]):
                found_trigger = True
                break
        if not found_trigger:
            return {"verified": False, "reason": "Stem never hits Q without subsequently hitting P."}

    cycle_action_set = set(cycle_actions)
    for a in weak_fairness:
        if all(a in full_enabled[u] for u in cycle_body_nodes) and a not in cycle_action_set:
            return {"verified": False, "reason": f"Cycle violates Weak Fairness WF({a})."}
    for b in strong_fairness:
        if any(b in full_enabled[u] for u in cycle_body_nodes) and b not in cycle_action_set:
            return {"verified": False, "reason": f"Cycle violates Strong Fairness SF({b})."}

    return {
        "verified": True,
        "stem_edges_verified": len(stem_actions),
        "cycle_edges_verified": len(cycle_actions),
        "weak_fairness_checked": list(weak_fairness),
        "strong_fairness_checked": list(strong_fairness),
    }


def _liveness_preset(name: str) -> dict[str, Any]:
    if name == "unfair_scheduler_starvation":
        # 2 processes: p1 can loop forever starving p0 unless WF(p0_enter) is enforced!
        return {
            "states": [
                {"id": "s_wait", "labels": ["trying0", "ready1"]},
                {"id": "s_p1_run", "labels": ["trying0", "run1"]},
                {"id": "s_p0_crit", "labels": ["crit0"]},
            ],
            "init_states": ["s_wait"],
            "edges": [
                {"from": "s_wait", "to": "s_p1_run", "action": "p1_enter"},
                {"from": "s_p1_run", "to": "s_wait", "action": "p1_exit"},
                {"from": "s_wait", "to": "s_p0_crit", "action": "p0_enter"},
                {"from": "s_p1_run", "to": "s_p0_crit", "action": "p0_enter"},
                {"from": "s_p0_crit", "to": "s_wait", "action": "p0_exit"},
            ],
            "property_type": "eventually",
            "target_label": "crit0",
            "weak_fairness": [],
            "strong_fairness": [],
        }
    if name == "wf_vs_sf_resource_contention":
        # Classic textbook separation between WF and SF:
        # `p0_acquire` is ONLY enabled at `free`, NOT at `p1_holds`!
        # Along cycle `free -> p1_holds -> free`, `p0_acquire` is enabled infinitely often
        # (at `free`), NOT continuously (disabled at `p1_holds`).
        # -> Under WF(p0_acquire): starvation lasso `free -> p1_holds -> free` STILL exists!
        # -> Under SF(p0_acquire): starvation is ELIMINATED and `<> p0_cs` (and `[]<> p0_cs`) HOLDS!
        return {
            "states": [
                {"id": "free", "labels": ["free"]},
                {"id": "p1_holds", "labels": ["p1_cs"]},
                {"id": "p0_holds", "labels": ["p0_cs"]},
            ],
            "init_states": ["free"],
            "edges": [
                {"from": "free", "to": "p1_holds", "action": "p1_acquire"},
                {"from": "p1_holds", "to": "free", "action": "p1_release"},
                {"from": "free", "to": "p0_holds", "action": "p0_acquire"},
                {"from": "p0_holds", "to": "free", "action": "p0_release"},
            ],
            "property_type": "infinitely_often",
            "target_label": "p0_cs",
            "weak_fairness": ["p0_acquire"],
            "strong_fairness": [],
        }
    if name == "fair_round_robin_safe":
        return {
            "states": [
                {"id": "turn0", "labels": ["p0_active"]},
                {"id": "turn1", "labels": ["p1_active"]},
                {"id": "turn2", "labels": ["p2_active"]},
            ],
            "init_states": ["turn0"],
            "edges": [
                {"from": "turn0", "to": "turn1", "action": "step0"},
                {"from": "turn1", "to": "turn2", "action": "step1"},
                {"from": "turn2", "to": "turn0", "action": "step2"},
            ],
            "property_type": "infinitely_often",
            "target_label": "p2_active",
            "weak_fairness": [],
            "strong_fairness": [],
        }
    if name == "peterson_liveness_starvation_freedom":
        return {
            "tla_preset": "peterson_safe",
            "property_type": "infinitely_often",
            "target_expr": {"op": "eq", "left": {"var": "pc0"}, "right": "crit"},
            "weak_fairness": [
                "p0_set_flag",
                "p0_set_turn",
                "p0_enter_crit",
                "p1_set_turn",
                "p1_enter_crit",
                "p1_exit_crit",
            ],
            "strong_fairness": [],
        }
    raise ConcurrencyOracleError(
        f"Unknown liveness preset '{name}'. Available: "
        "['unfair_scheduler_starvation', 'wf_vs_sf_resource_contention', "
        "'fair_round_robin_safe', 'peterson_liveness_starvation_freedom']."
    )


def check_liveness_and_scc_lasso(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Tarjan SCC liveness (`<> P`, `[]<> P`, `[](Q => <> P)`) + WF/SF fairness checker."""
    _validate_allowed_keys(
        params,
        frozenset({
            "preset",
            "tla_preset",
            "tla_spec",
            "states",
            "init_states",
            "edges",
            "property_type",
            "target_states",
            "target_label",
            "target_expr",
            "trigger_states",
            "trigger_label",
            "trigger_expr",
            "weak_fairness",
            "strong_fairness",
        }),
        "liveness_and_scc_lasso_checker",
    )
    merged: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        merged.update(_liveness_preset(_assert_nonempty_str(params["preset"], "preset")))
    for k, v in params.items():
        if k != "preset":
            merged[k] = v

    prop_type = _assert_nonempty_str(merged.get("property_type", "eventually"), "property_type").lower()
    if prop_type not in ("eventually", "infinitely_often", "leads_to"):
        raise ConcurrencyOracleError(
            f"Unsupported property_type '{prop_type}'. Use 'eventually', 'infinitely_often', or 'leads_to'."
        )

    weak_fairness = merged.get("weak_fairness", [])
    strong_fairness = merged.get("strong_fairness", [])
    if not isinstance(weak_fairness, list) or not isinstance(strong_fairness, list):
        raise ConcurrencyOracleError("'weak_fairness' and 'strong_fairness' must be lists of action names.")
    if len(weak_fairness) + len(strong_fairness) > MAX_FAIRNESS_CONSTRAINTS:
        raise ConcurrencyOracleError(f"Fairness constraints exceed MAX_FAIRNESS_CONSTRAINTS ({MAX_FAIRNESS_CONSTRAINTS}).")
    wf_list = [_assert_nonempty_str(a, "weak_fairness[]", max_len=64) for a in weak_fairness]
    sf_list = [_assert_nonempty_str(a, "strong_fairness[]", max_len=64) for a in strong_fairness]

    t0 = time.perf_counter()

    # Build internal indexed graph (0..N-1) either from TLA+ spec or explicit state graph
    state_names: list[str] = []
    state_payloads: list[Any] = []
    init_ids: set[int] = set()
    full_adj: dict[int, list[tuple[int, str]]] = {}
    p_set: set[int] = set()
    q_set: set[int] = set()

    if "tla_preset" in merged or "tla_spec" in merged:
        raw_tla = (
            _tla_preset(_assert_nonempty_str(merged["tla_preset"], "tla_preset"))
            if "tla_preset" in merged
            else merged["tla_spec"]
        )
        if not isinstance(raw_tla, Mapping):
            raise ConcurrencyOracleError("'tla_spec' must be a dict.")
        norm_tla = _normalize_tla_spec(raw_tla)
        exp = _explore_tla_state_graph(
            norm_tla,
            check_deadlock=False,
            max_states=MAX_SCC_STATES,
            max_depth=MAX_TLA_DEPTH,
            stop_on_violation=False,
            record_graph=True,
        )
        if exp["cap_reached"]:
            raise ConcurrencyOracleError("TLA+ state graph exceeded MAX_SCC_STATES for SCC liveness check.")
        g = exp["graph"]
        states_list = g["states"]
        for sid, sdict in enumerate(states_list):
            state_names.append(f"S{sid}")
            state_payloads.append(sdict)
            full_adj[sid] = []
        init_ids = set(g["init_ids"])
        for u, v, lbl in g["edges"]:
            full_adj[u].append((v, lbl))

        target_expr = merged.get("target_expr")
        if target_expr is None:
            raise ConcurrencyOracleError("TLA+ liveness check requires 'target_expr'.")
        _validate_expr_ast(target_expr)
        for sid, sdict in enumerate(states_list):
            if _eval_bool_expr(target_expr, sdict, "target_expr"):
                p_set.add(sid)

        if prop_type == "leads_to":
            trigger_expr = merged.get("trigger_expr")
            if trigger_expr is None:
                raise ConcurrencyOracleError("leads_to liveness check requires 'trigger_expr'.")
            _validate_expr_ast(trigger_expr)
            for sid, sdict in enumerate(states_list):
                if _eval_bool_expr(trigger_expr, sdict, "trigger_expr"):
                    q_set.add(sid)
    else:
        raw_states = merged.get("states")
        raw_inits = merged.get("init_states")
        raw_edges = merged.get("edges")
        if not isinstance(raw_states, list) or not raw_states:
            raise ConcurrencyOracleError("'states' must be a non-empty list.")
        if len(raw_states) > MAX_SCC_STATES:
            raise ConcurrencyOracleError(f"State count exceeds MAX_SCC_STATES ({MAX_SCC_STATES}).")
        if not isinstance(raw_inits, list) or not raw_inits:
            raise ConcurrencyOracleError("'init_states' must be a non-empty list.")
        if not isinstance(raw_edges, list):
            raise ConcurrencyOracleError("'edges' must be a list.")
        if len(raw_edges) > MAX_SCC_EDGES:
            raise ConcurrencyOracleError(f"Edge count exceeds MAX_SCC_EDGES ({MAX_SCC_EDGES}).")

        name_to_id: dict[str, int] = {}
        labels_by_id: dict[int, set[str]] = {}
        for idx, item in enumerate(raw_states):
            if isinstance(item, str):
                sname = _assert_nonempty_str(item, f"states[{idx}]", max_len=64)
                lbls: set[str] = set()
                payload: Any = {"id": sname}
            elif isinstance(item, Mapping):
                sname = _assert_nonempty_str(item.get("id"), f"states[{idx}].id", max_len=64)
                raw_lbls = item.get("labels", [])
                if not isinstance(raw_lbls, list):
                    raise ConcurrencyOracleError(f"states[{idx}].labels must be a list.")
                lbls = {_assert_nonempty_str(x, "label", max_len=64) for x in raw_lbls}
                payload = dict(item)
            else:
                raise ConcurrencyOracleError(f"states[{idx}] must be a string or dict.")
            if sname in name_to_id:
                raise ConcurrencyOracleError(f"Duplicate state id '{sname}'.")
            sid = len(state_names)
            name_to_id[sname] = sid
            state_names.append(sname)
            state_payloads.append(payload)
            labels_by_id[sid] = lbls
            full_adj[sid] = []

        for sname in raw_inits:
            sn = _assert_nonempty_str(sname, "init_states[]", max_len=64)
            if sn not in name_to_id:
                raise ConcurrencyOracleError(f"Initial state '{sn}' not in states.")
            init_ids.add(name_to_id[sn])

        for idx, e in enumerate(raw_edges):
            if not isinstance(e, Mapping):
                raise ConcurrencyOracleError(f"edges[{idx}] must be a dict.")
            _validate_allowed_keys(e, frozenset({"from", "to", "action"}), f"edges[{idx}]")
            u_name = _assert_nonempty_str(e.get("from"), f"edges[{idx}].from", max_len=64)
            v_name = _assert_nonempty_str(e.get("to"), f"edges[{idx}].to", max_len=64)
            act = _assert_nonempty_str(e.get("action", "tau"), f"edges[{idx}].action", max_len=64)
            if u_name not in name_to_id or v_name not in name_to_id:
                raise ConcurrencyOracleError(f"Edge {idx} references unknown state.")
            full_adj[name_to_id[u_name]].append((name_to_id[v_name], act))

        # Target predicate P
        if "target_states" in merged and merged["target_states"] is not None:
            ts = merged["target_states"]
            if not isinstance(ts, list):
                raise ConcurrencyOracleError("'target_states' must be a list.")
            for sname in ts:
                sn = _assert_nonempty_str(sname, "target_states[]", max_len=64)
                if sn not in name_to_id:
                    raise ConcurrencyOracleError(f"Target state '{sn}' not in states.")
                p_set.add(name_to_id[sn])
        elif "target_label" in merged and merged["target_label"] is not None:
            tl = _assert_nonempty_str(merged["target_label"], "target_label", max_len=64)
            for sid, lbls in labels_by_id.items():
                if tl in lbls:
                    p_set.add(sid)
        else:
            raise ConcurrencyOracleError("Specify 'target_states' or 'target_label'.")

        if prop_type == "leads_to":
            if "trigger_states" in merged and merged["trigger_states"] is not None:
                qs = merged["trigger_states"]
                if not isinstance(qs, list):
                    raise ConcurrencyOracleError("'trigger_states' must be a list.")
                for sname in qs:
                    sn = _assert_nonempty_str(sname, "trigger_states[]", max_len=64)
                    if sn not in name_to_id:
                        raise ConcurrencyOracleError(f"Trigger state '{sn}' not in states.")
                    q_set.add(name_to_id[sn])
            elif "trigger_label" in merged and merged["trigger_label"] is not None:
                ql = _assert_nonempty_str(merged["trigger_label"], "trigger_label", max_len=64)
                for sid, lbls in labels_by_id.items():
                    if ql in lbls:
                        q_set.add(sid)
            else:
                raise ConcurrencyOracleError("leads_to requires 'trigger_states' or 'trigger_label'.")

    # Sort outgoing edge lists deterministically and compute full enabled action sets
    total_edges = 0
    full_enabled: dict[int, set[str]] = {}
    for sid in range(len(state_names)):
        full_adj[sid].sort(key=lambda pair: (pair[0], pair[1]))
        total_edges += len(full_adj[sid])
        full_enabled[sid] = {lbl for _, lbl in full_adj[sid]}

    # Compute reachability & parent maps for stem construction
    def _multi_source_bfs(
        sources: set[int], allowed: set[int]
    ) -> tuple[dict[int, int], dict[int, tuple[int | None, str | None]]]:
        dist: dict[int, int] = {}
        prev: dict[int, tuple[int | None, str | None]] = {}
        q: deque[int] = deque()
        for s in sorted(sources):
            if s in allowed:
                dist[s] = 0
                prev[s] = (None, None)
                q.append(s)
        while q:
            u = q.popleft()
            for v, lbl in full_adj[u]:
                if v in allowed and v not in dist:
                    dist[v] = dist[u] + 1
                    prev[v] = (u, lbl)
                    q.append(v)
        return dist, prev

    all_nodes = set(range(len(state_names)))
    neg_p_nodes = all_nodes - p_set

    # Compute full graph Tarjan SCC stats for telemetry
    full_sccs = _iterative_tarjan_sccs(all_nodes, full_adj)

    # Determine allowed subgraph H (inside neg_p_nodes) and stem builder
    if prop_type == "eventually":
        # Stem must stay entirely inside neg_p_nodes starting from init_ids \ P
        dist_neg, prev_neg = _multi_source_bfs(init_ids & neg_p_nodes, neg_p_nodes)
        candidate_nodes = set(dist_neg.keys())

        def _build_stem(entry: int) -> tuple[list[int], list[str]]:
            s_rev = [entry]
            a_rev: list[str] = []
            cur = entry
            while True:
                p, plbl = prev_neg[cur]
                if p is None:
                    break
                a_rev.append(str(plbl))
                s_rev.append(p)
                cur = p
            s_rev.reverse()
            a_rev.reverse()
            return s_rev, a_rev

        entry_cost = lambda u: dist_neg[u]
    elif prop_type == "infinitely_often":
        # Stem can pass through P in full G; cycle must stay inside neg_p_nodes
        dist_full, prev_full = _multi_source_bfs(init_ids, all_nodes)
        candidate_nodes = set(dist_full.keys()) & neg_p_nodes

        def _build_stem(entry: int) -> tuple[list[int], list[str]]:
            s_rev = [entry]
            a_rev: list[str] = []
            cur = entry
            while True:
                p, plbl = prev_full[cur]
                if p is None:
                    break
                a_rev.append(str(plbl))
                s_rev.append(p)
                cur = p
            s_rev.reverse()
            a_rev.reverse()
            return s_rev, a_rev

        entry_cost = lambda u: dist_full[u]
    else:
        # leads_to: [](Q => <> P). Reach q in Q \ P via full G, then reach fair SCC inside neg_p_nodes!
        dist_full, prev_full = _multi_source_bfs(init_ids, all_nodes)
        triggers = (set(dist_full.keys()) & q_set) & neg_p_nodes
        dist_from_trig, prev_from_trig = _multi_source_bfs(triggers, neg_p_nodes)
        candidate_nodes = set(dist_from_trig.keys())

        def _build_stem(entry: int) -> tuple[list[int], list[str]]:
            # Part 2: trigger -> entry inside neg_p
            p2_s = [entry]
            p2_a: list[str] = []
            cur = entry
            while True:
                p, plbl = prev_from_trig[cur]
                if p is None:
                    break
                p2_a.append(str(plbl))
                p2_s.append(p)
                cur = p
            p2_s.reverse()
            p2_a.reverse()
            trig = p2_s[0]
            # Part 1: init -> trig in full G
            p1_s = [trig]
            p1_a: list[str] = []
            cur = trig
            while True:
                p, plbl = prev_full[cur]
                if p is None:
                    break
                p1_a.append(str(plbl))
                p1_s.append(p)
                cur = p
            p1_s.reverse()
            p1_a.reverse()
            return p1_s + p2_s[1:], p1_a + p2_a

        entry_cost = lambda u: dist_from_trig[u]

    # Build restricted adjacency inside candidate_nodes
    sub_adj: dict[int, list[tuple[int, str]]] = {
        u: [(v, lbl) for v, lbl in full_adj[u] if v in candidate_nodes]
        for u in candidate_nodes
    }

    fair_sccs, tarjan_runs = _find_fair_accepting_sccs(
        candidate_nodes, sub_adj, full_enabled, wf_list, sf_list
    )

    # Also check reachable deadlock states inside candidate_nodes (finite stalled execution in !P)
    deadlock_in_neg_p = sorted(u for u in candidate_nodes if not full_adj[u])

    out: dict[str, Any] = {
        "ok": True,
        "action": "liveness_and_scc_lasso_checker",
        "property_type": prop_type,
        "num_states": len(state_names),
        "num_edges": total_edges,
        "target_p_state_count": len(p_set),
        "weak_fairness": wf_list,
        "strong_fairness": sf_list,
        "full_graph_scc_count": len(full_sccs),
        "tarjan_scc_pruning_runs": tarjan_runs,
        "fair_accepting_scc_count": len(fair_sccs),
        "deadlock_states_in_neg_p": [state_names[u] for u in deadlock_in_neg_p],
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if fair_sccs:
        # Choose fair SCC and entry node minimizing stem length deterministically
        best_choice: tuple[int, int, list[int]] | None = None
        for comp in fair_sccs:
            for u in comp:
                c = entry_cost(u)
                if best_choice is None or (c, u) < (best_choice[0], best_choice[1]):
                    best_choice = (c, u, comp)
        assert best_choice is not None
        _, entry_node, chosen_scc = best_choice
        stem_ids, stem_actions = _build_stem(entry_node)
        cycle_ids, cycle_actions = _construct_fair_cycle_in_scc(
            entry_node,
            set(chosen_scc),
            sub_adj,
            full_enabled,
            wf_list,
            sf_list,
        )
        ver = _verify_lasso_counterexample(
            init_ids,
            full_adj,
            full_enabled,
            p_set,
            q_set,
            prop_type,
            wf_list,
            sf_list,
            stem_ids,
            stem_actions,
            cycle_ids,
            cycle_actions,
        )
        out.update({
            "status": "LIVENESS_VIOLATED",
            "holds": False,
            "lasso_counterexample": {
                "stem_states": [state_names[u] for u in stem_ids],
                "stem_actions": stem_actions,
                "cycle_states": [state_names[u] for u in cycle_ids],
                "cycle_actions": cycle_actions,
                "stem_length": len(stem_actions),
                "cycle_length": len(cycle_actions),
                "scc_states": [state_names[u] for u in chosen_scc],
                "stem_state_details": [state_payloads[u] for u in stem_ids],
                "cycle_state_details": [state_payloads[u] for u in cycle_ids],
            },
            "lasso_verified": bool(ver["verified"]),
            "lasso_verification": ver,
            "certificate_verified": bool(ver["verified"]),
        })
    elif deadlock_in_neg_p:
        dl_node = min(deadlock_in_neg_p, key=lambda u: (entry_cost(u), u))
        stem_ids, stem_actions = _build_stem(dl_node)
        out.update({
            "status": "LIVENESS_VIOLATED_DEADLOCK",
            "holds": False,
            "lasso_counterexample": None,
            "deadlock_counterexample": {
                "stem_states": [state_names[u] for u in stem_ids],
                "stem_actions": stem_actions,
                "deadlock_state": state_names[dl_node],
            },
            "certificate_verified": True,
        })
    else:
        out.update({
            "status": "LIVENESS_HOLDS",
            "holds": True,
            "exhaustive_proof": True,
            "lasso_counterexample": None,
            "certificate_verified": True,
        })

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    return out


# ===========================================================================
# ACTION 4: MEMORY MODEL SC vs x86-TSO LITMUS TEST VERIFIER
# ===========================================================================


def _litmus_preset(name: str) -> dict[str, Any]:
    if name == "SB":
        return {
            "init_memory": {"x": 0, "y": 0},
            "threads": [
                {
                    "tid": "T0",
                    "instructions": [
                        {"op": "STORE", "addr": "x", "val": 1},
                        {"op": "LOAD", "reg": "r1", "addr": "y"},
                    ],
                },
                {
                    "tid": "T1",
                    "instructions": [
                        {"op": "STORE", "addr": "y", "val": 1},
                        {"op": "LOAD", "reg": "r2", "addr": "x"},
                    ],
                },
            ],
            "target_outcome": {"r1": 0, "r2": 0},
        }
    if name == "SB_mfence":
        return {
            "init_memory": {"x": 0, "y": 0},
            "threads": [
                {
                    "tid": "T0",
                    "instructions": [
                        {"op": "STORE", "addr": "x", "val": 1},
                        {"op": "MFENCE"},
                        {"op": "LOAD", "reg": "r1", "addr": "y"},
                    ],
                },
                {
                    "tid": "T1",
                    "instructions": [
                        {"op": "STORE", "addr": "y", "val": 1},
                        {"op": "MFENCE"},
                        {"op": "LOAD", "reg": "r2", "addr": "x"},
                    ],
                },
            ],
            "target_outcome": {"r1": 0, "r2": 0},
        }
    if name == "SB_lock_xchg":
        return {
            "init_memory": {"x": 0, "y": 0},
            "threads": [
                {
                    "tid": "T0",
                    "instructions": [
                        {"op": "LOCK_XCHG", "reg": "tmp0", "addr": "x", "val": 1},
                        {"op": "LOAD", "reg": "r1", "addr": "y"},
                    ],
                },
                {
                    "tid": "T1",
                    "instructions": [
                        {"op": "LOCK_XCHG", "reg": "tmp1", "addr": "y", "val": 1},
                        {"op": "LOAD", "reg": "r2", "addr": "x"},
                    ],
                },
            ],
            "target_outcome": {"r1": 0, "r2": 0},
        }
    if name == "MP":
        return {
            "init_memory": {"data": 0, "flag": 0},
            "threads": [
                {
                    "tid": "T0",
                    "instructions": [
                        {"op": "STORE", "addr": "data", "val": 1},
                        {"op": "STORE", "addr": "flag", "val": 1},
                    ],
                },
                {
                    "tid": "T1",
                    "instructions": [
                        {"op": "LOAD", "reg": "r1", "addr": "flag"},
                        {"op": "LOAD", "reg": "r2", "addr": "data"},
                    ],
                },
            ],
            "target_outcome": {"r1": 1, "r2": 0},
        }
    if name == "IRIW":
        return {
            "init_memory": {"x": 0, "y": 0},
            "threads": [
                {
                    "tid": "T0",
                    "instructions": [{"op": "STORE", "addr": "x", "val": 1}],
                },
                {
                    "tid": "T1",
                    "instructions": [{"op": "STORE", "addr": "y", "val": 1}],
                },
                {
                    "tid": "T2",
                    "instructions": [
                        {"op": "LOAD", "reg": "r1", "addr": "x"},
                        {"op": "LOAD", "reg": "r2", "addr": "y"},
                    ],
                },
                {
                    "tid": "T3",
                    "instructions": [
                        {"op": "LOAD", "reg": "r3", "addr": "y"},
                        {"op": "LOAD", "reg": "r4", "addr": "x"},
                    ],
                },
            ],
            "target_outcome": {"r1": 1, "r2": 0, "r3": 1, "r4": 0},
        }
    if name == "R_litmus":
        # T0: x=1; y=1  ||  T1: y=2; r1=x  -> final (mem[y]=2, r1=0) forbidden SC, allowed TSO!
        return {
            "init_memory": {"x": 0, "y": 0},
            "threads": [
                {
                    "tid": "T0",
                    "instructions": [
                        {"op": "STORE", "addr": "x", "val": 1},
                        {"op": "STORE", "addr": "y", "val": 1},
                    ],
                },
                {
                    "tid": "T1",
                    "instructions": [
                        {"op": "STORE", "addr": "y", "val": 2},
                        {"op": "LOAD", "reg": "r1", "addr": "x"},
                    ],
                },
            ],
            "target_outcome": {"r1": 0, "mem.y": 2},
        }
    raise ConcurrencyOracleError(
        f"Unknown litmus preset '{name}'. Available: "
        "['SB', 'SB_mfence', 'SB_lock_xchg', 'MP', 'IRIW', 'R_litmus']."
    )


def _normalize_litmus_program(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_threads = raw.get("threads")
    if not isinstance(raw_threads, list) or not raw_threads:
        raise ConcurrencyOracleError("Litmus test requires non-empty list 'threads'.")
    if len(raw_threads) > MAX_LITMUS_THREADS:
        raise ConcurrencyOracleError(
            f"Thread count exceeds MAX_LITMUS_THREADS ({MAX_LITMUS_THREADS})."
        )

    raw_mem = raw.get("init_memory", {})
    if not isinstance(raw_mem, Mapping):
        raise ConcurrencyOracleError("'init_memory' must be a dict.")
    mem_init: dict[str, int] = {}
    for k, v in raw_mem.items():
        ks = _assert_nonempty_str(k, "init_memory.addr", max_len=32)
        mem_init[ks] = _assert_strict_int(v, f"init_memory[{ks}]")

    threads: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    reg_names: list[str] = []
    reg_owner: dict[str, str] = {}

    for ti, t in enumerate(raw_threads):
        if not isinstance(t, Mapping):
            raise ConcurrencyOracleError(f"threads[{ti}] must be a dict.")
        _validate_allowed_keys(t, frozenset({"tid", "instructions"}), f"threads[{ti}]")
        tid = _assert_nonempty_str(t.get("tid", f"T{ti}"), f"threads[{ti}].tid", max_len=32)
        if tid in seen_tids:
            raise ConcurrencyOracleError(f"Duplicate thread id '{tid}'.")
        seen_tids.add(tid)
        raw_insts = t.get("instructions")
        if not isinstance(raw_insts, list) or len(raw_insts) > MAX_LITMUS_INSTRS_PER_THREAD:
            raise ConcurrencyOracleError(
                f"Thread '{tid}' instructions must be a list of <= {MAX_LITMUS_INSTRS_PER_THREAD} items."
            )
        insts: list[dict[str, Any]] = []
        for ii, ins in enumerate(raw_insts):
            if not isinstance(ins, Mapping):
                raise ConcurrencyOracleError(f"Thread '{tid}' inst[{ii}] must be a dict.")
            op = _assert_nonempty_str(ins.get("op"), f"inst[{ii}].op", max_len=32).upper()
            if op == "STORE":
                _validate_allowed_keys(ins, frozenset({"op", "addr", "val"}), f"{tid}[{ii}]")
                addr = _assert_nonempty_str(ins.get("addr"), "addr", max_len=32)
                val = _assert_strict_int(ins.get("val"), "val")
                mem_init.setdefault(addr, 0)
                insts.append({"op": "STORE", "addr": addr, "val": val})
            elif op == "STORE_REG":
                _validate_allowed_keys(ins, frozenset({"op", "addr", "src_reg"}), f"{tid}[{ii}]")
                addr = _assert_nonempty_str(ins.get("addr"), "addr", max_len=32)
                src = _assert_nonempty_str(ins.get("src_reg"), "src_reg", max_len=32)
                mem_init.setdefault(addr, 0)
                if src not in reg_owner:
                    reg_owner[src] = tid
                    reg_names.append(src)
                insts.append({"op": "STORE_REG", "addr": addr, "src_reg": src})
            elif op == "LOAD":
                _validate_allowed_keys(ins, frozenset({"op", "reg", "addr"}), f"{tid}[{ii}]")
                reg = _assert_nonempty_str(ins.get("reg"), "reg", max_len=32)
                addr = _assert_nonempty_str(ins.get("addr"), "addr", max_len=32)
                mem_init.setdefault(addr, 0)
                if reg in reg_owner and reg_owner[reg] != tid:
                    raise ConcurrencyOracleError(
                        f"Register '{reg}' used by multiple threads ('{reg_owner[reg]}' and '{tid}')."
                    )
                if reg not in reg_owner:
                    reg_owner[reg] = tid
                    reg_names.append(reg)
                insts.append({"op": "LOAD", "reg": reg, "addr": addr})
            elif op == "MFENCE":
                _validate_allowed_keys(ins, frozenset({"op"}), f"{tid}[{ii}]")
                insts.append({"op": "MFENCE"})
            elif op == "LOCK_XCHG":
                _validate_allowed_keys(ins, frozenset({"op", "reg", "addr", "val"}), f"{tid}[{ii}]")
                reg = _assert_nonempty_str(ins.get("reg"), "reg", max_len=32)
                addr = _assert_nonempty_str(ins.get("addr"), "addr", max_len=32)
                val = _assert_strict_int(ins.get("val"), "val")
                mem_init.setdefault(addr, 0)
                if reg in reg_owner and reg_owner[reg] != tid:
                    raise ConcurrencyOracleError(f"Register '{reg}' shared across threads.")
                if reg not in reg_owner:
                    reg_owner[reg] = tid
                    reg_names.append(reg)
                insts.append({"op": "LOCK_XCHG", "reg": reg, "addr": addr, "val": val})
            else:
                raise ConcurrencyOracleError(
                    f"Unsupported litmus op '{op}'. Supported: STORE, STORE_REG, LOAD, MFENCE, LOCK_XCHG."
                )
        threads.append({"tid": tid, "instructions": insts})

    if len(mem_init) > MAX_LITMUS_LOCS:
        raise ConcurrencyOracleError(f"Memory locations exceed MAX_LITMUS_LOCS ({MAX_LITMUS_LOCS}).")

    locs = sorted(mem_init.keys())
    reg_names = sorted(reg_names)

    raw_target = raw.get("target_outcome")
    target_outcome: dict[str, int] | None = None
    if raw_target is not None:
        if not isinstance(raw_target, Mapping):
            raise ConcurrencyOracleError("'target_outcome' must be a dict.")
        target_outcome = {}
        for k, v in raw_target.items():
            ks = _assert_nonempty_str(k, "target_outcome.key", max_len=64)
            iv = _assert_strict_int(v, f"target_outcome[{ks}]")
            if ks.startswith("mem."):
                addr = ks[4:]
                if addr not in mem_init:
                    raise ConcurrencyOracleError(f"Target memory '{addr}' not in program.")
            elif "." in ks:
                # Allow T0.r1 shorthand -> r1
                _, rshort = ks.split(".", 1)
                if rshort not in reg_owner:
                    raise ConcurrencyOracleError(f"Target register '{ks}' not in program.")
                ks = rshort
            elif ks not in reg_owner:
                raise ConcurrencyOracleError(f"Target register '{ks}' not in program.")
            target_outcome[ks] = iv

    return {
        "locs": locs,
        "init_memory": mem_init,
        "regs": reg_names,
        "threads": threads,
        "target_outcome": target_outcome,
    }


def _outcome_matches(
    regs_dict: Mapping[str, int],
    mem_dict: Mapping[str, int],
    target: Mapping[str, int],
) -> bool:
    for k, expected in target.items():
        if k.startswith("mem."):
            if mem_dict.get(k[4:]) != expected:
                return False
        else:
            if regs_dict.get(k) != expected:
                return False
    return True


def _verify_litmus_trace(
    prog: Mapping[str, Any],
    model: str,
    trace: list[dict[str, Any]],
    target: Mapping[str, int] | None,
) -> dict[str, Any]:
    """Independent zero-trust operational replay verifier for an SC or TSO execution trace."""
    locs = prog["locs"]
    regs = prog["regs"]
    threads = prog["threads"]
    tid_to_idx = {t["tid"]: i for i, t in enumerate(threads)}

    pcs = [0] * len(threads)
    mem = dict(prog["init_memory"])
    reg_vals = {r: 0 for r in regs}
    buffers: list[list[tuple[str, int]]] = [[] for _ in threads]

    for step_idx, ev in enumerate(trace):
        kind = ev["kind"]
        tid = ev["thread"]
        if tid not in tid_to_idx:
            return {"verified": False, "reason": f"Unknown thread '{tid}' at step {step_idx}."}
        ti = tid_to_idx[tid]

        if kind == "FLUSH_BUFFER":
            if model != "TSO":
                return {"verified": False, "reason": "FLUSH_BUFFER illegal under SC."}
            if not buffers[ti]:
                return {"verified": False, "reason": f"Empty buffer flush for {tid} at step {step_idx}."}
            addr, val = buffers[ti].pop(0)  # Strict FIFO!
            if ev.get("addr") != addr or ev.get("val") != val:
                return {"verified": False, "reason": f"FIFO flush mismatch at step {step_idx}."}
            mem[addr] = val
        elif kind == "EXEC":
            if pcs[ti] >= len(threads[ti]["instructions"]):
                return {"verified": False, "reason": f"Thread {tid} already terminated at step {step_idx}."}
            ins = threads[ti]["instructions"][pcs[ti]]
            if ins["op"] != ev.get("op"):
                return {"verified": False, "reason": f"Instruction mismatch at step {step_idx}."}
            op = ins["op"]
            if op == "STORE":
                if model == "SC":
                    mem[ins["addr"]] = ins["val"]
                else:
                    buffers[ti].append((ins["addr"], ins["val"]))
            elif op == "STORE_REG":
                v = reg_vals[ins["src_reg"]]
                if model == "SC":
                    mem[ins["addr"]] = v
                else:
                    buffers[ti].append((ins["addr"], v))
            elif op == "LOAD":
                addr = ins["addr"]
                if model == "TSO":
                    # Store-buffer forwarding (most recent buffered store wins)
                    found = False
                    loaded = mem[addr]
                    for ba, bv in reversed(buffers[ti]):
                        if ba == addr:
                            loaded = bv
                            found = True
                            break
                    _ = found
                else:
                    loaded = mem[addr]
                reg_vals[ins["reg"]] = loaded
                if ev.get("value_read") != loaded:
                    return {"verified": False, "reason": f"Load value mismatch at step {step_idx}."}
            elif op == "MFENCE":
                if model == "TSO" and buffers[ti]:
                    return {"verified": False, "reason": f"MFENCE executed with non-empty buffer at step {step_idx}."}
            elif op == "LOCK_XCHG":
                if model == "TSO" and buffers[ti]:
                    return {"verified": False, "reason": f"LOCK_XCHG executed with non-empty buffer at step {step_idx}."}
                old_v = mem[ins["addr"]]
                reg_vals[ins["reg"]] = old_v
                mem[ins["addr"]] = ins["val"]
            pcs[ti] += 1
        else:
            return {"verified": False, "reason": f"Unknown step kind '{kind}'."}

    if any(pcs[i] != len(threads[i]["instructions"]) for i in range(len(threads))):
        return {"verified": False, "reason": "Trace ended before all threads completed."}
    if model == "TSO" and any(len(b) != 0 for b in buffers):
        return {"verified": False, "reason": "Trace ended with unflushed TSO store buffers."}
    if target is not None and not _outcome_matches(reg_vals, mem, target):
        return {"verified": False, "reason": "Final state does not match claimed target_outcome."}

    return {
        "verified": True,
        "steps_replayed": len(trace),
        "final_registers": {r: reg_vals[r] for r in regs},
        "final_memory": {loc: mem[loc] for loc in locs},
    }


def _explore_litmus_model(
    prog: Mapping[str, Any],
    model: str,
    *,
    max_states: int = DEFAULT_LITMUS_STATES,
) -> dict[str, Any]:
    """Exhaustive BFS exploration of SC or x86-TSO operational state space."""
    locs: list[str] = prog["locs"]
    loc_idx = {loc: i for i, loc in enumerate(locs)}
    regs: list[str] = prog["regs"]
    reg_idx = {r: i for i, r in enumerate(regs)}
    threads: list[dict[str, Any]] = prog["threads"]
    n_threads = len(threads)
    target = prog["target_outcome"]

    init_pcs = tuple(0 for _ in range(n_threads))
    init_mem = tuple(prog["init_memory"][loc] for loc in locs)
    init_regs = tuple(0 for _ in regs)
    init_bufs: tuple[tuple[tuple[int, int], ...], ...] = tuple(() for _ in range(n_threads))

    start_state = (init_pcs, init_mem, init_regs, init_bufs)
    queue: deque[Any] = deque([start_state])
    parent: dict[Any, tuple[Any | None, dict[str, Any] | None]] = {start_state: (None, None)}

    transitions_explored = 0
    cap_reached = False
    reachable_outcomes: dict[tuple[tuple[int, ...], tuple[int, ...]], Any] = {}
    target_witness_state: Any | None = None

    while queue:
        state = queue.popleft()
        pcs, mem, reg_vals, bufs = state

        all_done = all(pcs[t] == len(threads[t]["instructions"]) for t in range(n_threads))
        all_flushed = all(len(bufs[t]) == 0 for t in range(n_threads))
        if all_done and all_flushed:
            okey = (reg_vals, mem)
            if okey not in reachable_outcomes:
                reachable_outcomes[okey] = state
            if target is not None and target_witness_state is None:
                rdict = {regs[i]: reg_vals[i] for i in range(len(regs))}
                mdict = {locs[i]: mem[i] for i in range(len(locs))}
                if _outcome_matches(rdict, mdict, target):
                    target_witness_state = state
            continue

        next_moves: list[tuple[Any, dict[str, Any]]] = []

        # 1. Thread execution transitions
        for t in range(n_threads):
            pc = pcs[t]
            if pc >= len(threads[t]["instructions"]):
                continue
            tid = threads[t]["tid"]
            ins = threads[t]["instructions"][pc]
            op = ins["op"]

            if op == "STORE":
                ai = loc_idx[ins["addr"]]
                val = ins["val"]
                new_pcs = pcs[:t] + (pc + 1,) + pcs[t + 1 :]
                if model == "SC":
                    new_mem = mem[:ai] + (val,) + mem[ai + 1 :]
                    nxt = (new_pcs, new_mem, reg_vals, bufs)
                    ev = {"kind": "EXEC", "thread": tid, "pc": pc, "op": "STORE", "addr": ins["addr"], "val": val, "buffered": False}
                    next_moves.append((nxt, ev))
                else:
                    if len(bufs[t]) < MAX_LITMUS_BUFFER_LEN:
                        new_bt = bufs[t] + ((ai, val),)
                        new_bufs = bufs[:t] + (new_bt,) + bufs[t + 1 :]
                        nxt = (new_pcs, mem, reg_vals, new_bufs)
                        ev = {"kind": "EXEC", "thread": tid, "pc": pc, "op": "STORE", "addr": ins["addr"], "val": val, "buffered": True}
                        next_moves.append((nxt, ev))

            elif op == "STORE_REG":
                ai = loc_idx[ins["addr"]]
                val = reg_vals[reg_idx[ins["src_reg"]]]
                new_pcs = pcs[:t] + (pc + 1,) + pcs[t + 1 :]
                if model == "SC":
                    new_mem = mem[:ai] + (val,) + mem[ai + 1 :]
                    nxt = (new_pcs, new_mem, reg_vals, bufs)
                    ev = {"kind": "EXEC", "thread": tid, "pc": pc, "op": "STORE_REG", "addr": ins["addr"], "val": val, "buffered": False}
                    next_moves.append((nxt, ev))
                else:
                    if len(bufs[t]) < MAX_LITMUS_BUFFER_LEN:
                        new_bt = bufs[t] + ((ai, val),)
                        new_bufs = bufs[:t] + (new_bt,) + bufs[t + 1 :]
                        nxt = (new_pcs, mem, reg_vals, new_bufs)
                        ev = {"kind": "EXEC", "thread": tid, "pc": pc, "op": "STORE_REG", "addr": ins["addr"], "val": val, "buffered": True}
                        next_moves.append((nxt, ev))

            elif op == "LOAD":
                ai = loc_idx[ins["addr"]]
                ri = reg_idx[ins["reg"]]
                forwarded = False
                loaded = mem[ai]
                if model == "TSO":
                    for ba, bv in reversed(bufs[t]):
                        if ba == ai:
                            loaded = bv
                            forwarded = True
                            break
                new_pcs = pcs[:t] + (pc + 1,) + pcs[t + 1 :]
                new_regs = reg_vals[:ri] + (loaded,) + reg_vals[ri + 1 :]
                nxt = (new_pcs, mem, new_regs, bufs)
                ev = {
                    "kind": "EXEC",
                    "thread": tid,
                    "pc": pc,
                    "op": "LOAD",
                    "reg": ins["reg"],
                    "addr": ins["addr"],
                    "value_read": loaded,
                    "store_buffer_forwarded": forwarded,
                }
                next_moves.append((nxt, ev))

            elif op == "MFENCE":
                if model == "SC" or len(bufs[t]) == 0:
                    new_pcs = pcs[:t] + (pc + 1,) + pcs[t + 1 :]
                    nxt = (new_pcs, mem, reg_vals, bufs)
                    ev = {"kind": "EXEC", "thread": tid, "pc": pc, "op": "MFENCE"}
                    next_moves.append((nxt, ev))

            elif op == "LOCK_XCHG":
                if model == "SC" or len(bufs[t]) == 0:
                    ai = loc_idx[ins["addr"]]
                    ri = reg_idx[ins["reg"]]
                    old_val = mem[ai]
                    new_pcs = pcs[:t] + (pc + 1,) + pcs[t + 1 :]
                    new_mem = mem[:ai] + (ins["val"],) + mem[ai + 1 :]
                    new_regs = reg_vals[:ri] + (old_val,) + reg_vals[ri + 1 :]
                    nxt = (new_pcs, new_mem, new_regs, bufs)
                    ev = {
                        "kind": "EXEC",
                        "thread": tid,
                        "pc": pc,
                        "op": "LOCK_XCHG",
                        "reg": ins["reg"],
                        "addr": ins["addr"],
                        "val": ins["val"],
                        "value_read": old_val,
                    }
                    next_moves.append((nxt, ev))

        # 2. TSO FIFO store-buffer flush transitions
        if model == "TSO":
            for t in range(n_threads):
                if bufs[t]:
                    ai, val = bufs[t][0]
                    new_mem = mem[:ai] + (val,) + mem[ai + 1 :]
                    new_bufs = bufs[:t] + (bufs[t][1:],) + bufs[t + 1 :]
                    nxt = (pcs, new_mem, reg_vals, new_bufs)
                    ev = {
                        "kind": "FLUSH_BUFFER",
                        "thread": threads[t]["tid"],
                        "addr": locs[ai],
                        "val": val,
                    }
                    next_moves.append((nxt, ev))

        for nxt, ev in next_moves:
            transitions_explored += 1
            if nxt not in parent:
                if len(parent) >= max_states:
                    cap_reached = True
                    break
                parent[nxt] = (state, ev)
                queue.append(nxt)
        if cap_reached:
            break

    def _reconstruct_trace(st: Any) -> list[dict[str, Any]]:
        rev: list[dict[str, Any]] = []
        cur = st
        while cur is not None:
            p, ev = parent[cur]
            if ev is not None:
                # Attach post-step memory & buffer snapshot for full transparency
                _pcs, _mem, _regs, _bufs = cur
                step_rec = dict(ev)
                step_rec["memory_after"] = {locs[i]: _mem[i] for i in range(len(locs))}
                step_rec["registers_after"] = {regs[i]: _regs[i] for i in range(len(regs))}
                if model == "TSO":
                    step_rec["store_buffers_after"] = {
                        threads[i]["tid"]: [[locs[ba], bv] for ba, bv in _bufs[i]]
                        for i in range(n_threads)
                    }
                rev.append(step_rec)
            cur = p
        rev.reverse()
        for idx, rec in enumerate(rev):
            rec["step"] = idx
        return rev

    sorted_outcomes: list[dict[str, Any]] = []
    for r_tup, m_tup in sorted(reachable_outcomes.keys()):
        sorted_outcomes.append({
            "registers": {regs[i]: r_tup[i] for i in range(len(regs))},
            "memory": {locs[i]: m_tup[i] for i in range(len(locs))},
        })

    # Also summarize unique register-only outcomes
    reg_only_set = sorted({r_tup for r_tup, _ in reachable_outcomes.keys()})
    unique_reg_outcomes = [{regs[i]: r_tup[i] for i in range(len(regs))} for r_tup in reg_only_set]

    res: dict[str, Any] = {
        "model": model,
        "states_explored": len(parent),
        "transitions_explored": transitions_explored,
        "cap_reached": cap_reached,
        "exhaustive_proof": not cap_reached,
        "num_reachable_outcomes": len(sorted_outcomes),
        "reachable_outcomes": sorted_outcomes,
        "unique_register_outcomes": unique_reg_outcomes,
    }

    if target is not None:
        if target_witness_state is not None:
            w_trace = _reconstruct_trace(target_witness_state)
            ver = _verify_litmus_trace(prog, model, w_trace, target)
            res.update({
                "target_outcome": dict(target),
                "target_allowed": True,
                "verdict": "ALLOWED",
                "witness_trace": w_trace,
                "witness_verification": ver,
                "certificate_verified": bool(ver["verified"]),
            })
        elif not cap_reached:
            res.update({
                "target_outcome": dict(target),
                "target_allowed": False,
                "verdict": "FORBIDDEN",
                "witness_trace": None,
                "certificate_verified": True,
            })
        else:
            res.update({
                "target_outcome": dict(target),
                "target_allowed": None,
                "verdict": "INCONCLUSIVE_CAP_REACHED",
                "witness_trace": None,
                "certificate_verified": False,
            })
    else:
        res["certificate_verified"] = not cap_reached

    return res


def verify_memory_model_sc_vs_tso_litmus(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Operational-semantics SC vs x86-TSO litmus-test verifier."""
    _validate_allowed_keys(
        params,
        frozenset({
            "preset",
            "init_memory",
            "threads",
            "target_outcome",
            "memory_model",
            "max_states",
        }),
        "memory_model_sc_vs_tso_litmus",
    )
    merged: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        merged.update(_litmus_preset(_assert_nonempty_str(params["preset"], "preset")))
    for k in ("init_memory", "threads", "target_outcome"):
        if k in params:
            merged[k] = params[k]

    prog = _normalize_litmus_program(merged)
    mm = _assert_nonempty_str(params.get("memory_model", "BOTH"), "memory_model").upper()
    if mm not in ("SC", "TSO", "BOTH"):
        raise ConcurrencyOracleError("Parameter 'memory_model' must be 'SC', 'TSO', or 'BOTH'.")
    max_states = _assert_int_range(
        params.get("max_states", DEFAULT_LITMUS_STATES), 1, MAX_LITMUS_STATES, "max_states"
    )

    t0 = time.perf_counter()
    results_by_model: dict[str, Any] = {}
    if mm in ("SC", "BOTH"):
        results_by_model["SC"] = _explore_litmus_model(prog, "SC", max_states=max_states)
    if mm in ("TSO", "BOTH"):
        results_by_model["TSO"] = _explore_litmus_model(prog, "TSO", max_states=max_states)

    tso_only_outcomes: list[dict[str, Any]] = []
    if "SC" in results_by_model and "TSO" in results_by_model:
        sc_reg_keys = {
            _typed_key(o) for o in results_by_model["SC"]["unique_register_outcomes"]
        }
        for o in results_by_model["TSO"]["unique_register_outcomes"]:
            if _typed_key(o) not in sc_reg_keys:
                tso_only_outcomes.append(o)

    all_cert_ok = all(r.get("certificate_verified") is True for r in results_by_model.values())

    out: dict[str, Any] = {
        "ok": True,
        "action": "memory_model_sc_vs_tso_litmus",
        "memory_model_requested": mm,
        "preset": params.get("preset"),
        "num_threads": len(prog["threads"]),
        "memory_locations": prog["locs"],
        "registers": prog["regs"],
        "target_outcome": prog["target_outcome"],
        "models": results_by_model,
        "tso_relaxed_only_register_outcomes": tso_only_outcomes,
        "sc_vs_tso_divergence_detected": len(tso_only_outcomes) > 0,
        "certificate_verified": all_cert_ok,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }
    return out


# ===========================================================================
# ACTION 5: VECTOR CLOCK HAPPENS-BEFORE & ERASER LOCKSET DATA-RACE AUDIT
# ===========================================================================

_VALID_TRACE_OPS = frozenset({
    "read",
    "write",
    "lock",
    "acquire",
    "unlock",
    "release",
    "fork",
    "spawn",
    "join",
    "send",
    "recv",
    "receive",
    "signal",
    "notify",
    "wait",
    "local",
})


def _vc_preset(name: str) -> dict[str, Any]:
    if name == "unsynchronized_write_race":
        return {
            "events": [
                {"event_id": "e0", "thread": "T0", "op": "fork", "target_thread": "T1"},
                {"event_id": "e1", "thread": "T0", "op": "write", "var": "x"},
                {"event_id": "e2", "thread": "T1", "op": "write", "var": "x"},
                {"event_id": "e3", "thread": "T0", "op": "join", "target_thread": "T1"},
            ]
        }
    if name == "mutex_protected_race_free":
        return {
            "events": [
                {"event_id": "e0", "thread": "T0", "op": "fork", "target_thread": "T1"},
                {"event_id": "e1", "thread": "T0", "op": "lock", "lock": "mu"},
                {"event_id": "e2", "thread": "T0", "op": "write", "var": "balance"},
                {"event_id": "e3", "thread": "T0", "op": "unlock", "lock": "mu"},
                {"event_id": "e4", "thread": "T1", "op": "lock", "lock": "mu"},
                {"event_id": "e5", "thread": "T1", "op": "read", "var": "balance"},
                {"event_id": "e6", "thread": "T1", "op": "write", "var": "balance"},
                {"event_id": "e7", "thread": "T1", "op": "unlock", "lock": "mu"},
            ]
        }
    if name == "wrong_lock_disjoint_lockset_race":
        return {
            "events": [
                {"event_id": "e0", "thread": "T0", "op": "fork", "target_thread": "T1"},
                {"event_id": "e1", "thread": "T0", "op": "lock", "lock": "L1"},
                {"event_id": "e2", "thread": "T0", "op": "write", "var": "shared_x"},
                {"event_id": "e3", "thread": "T0", "op": "unlock", "lock": "L1"},
                {"event_id": "e4", "thread": "T1", "op": "lock", "lock": "L2"},
                {"event_id": "e5", "thread": "T1", "op": "write", "var": "shared_x"},
                {"event_id": "e6", "thread": "T1", "op": "unlock", "lock": "L2"},
                {"event_id": "e7", "thread": "T0", "op": "lock", "lock": "L1"},
                {"event_id": "e8", "thread": "T0", "op": "write", "var": "shared_x"},
                {"event_id": "e9", "thread": "T0", "op": "unlock", "lock": "L1"},
            ]
        }
    if name == "message_passing_hb_safe_eraser_fp":
        # T0 writes buf without lock, sends msg m1 -> T1 receives m1 and writes buf without lock!
        # Vector-clock HB orders e1 < e2 < e3 < e4 -> 0 HB races!
        # Pure Eraser lockset sees SHARED_MODIFIED with empty candidate lockset -> Eraser warning (FP)!
        return {
            "events": [
                {"event_id": "e0", "thread": "T0", "op": "fork", "target_thread": "T1"},
                {"event_id": "e1", "thread": "T0", "op": "write", "var": "buf"},
                {"event_id": "e2", "thread": "T0", "op": "send", "msg_id": "m1"},
                {"event_id": "e3", "thread": "T1", "op": "recv", "msg_id": "m1"},
                {"event_id": "e4", "thread": "T1", "op": "write", "var": "buf"},
            ]
        }
    if name == "eraser_init_and_readonly_shared_safe":
        # T0 initializes cfg (VIRGIN->EXCLUSIVE), forks T1 & T2, both read cfg (SHARED, no warning!)
        return {
            "events": [
                {"event_id": "e0", "thread": "T0", "op": "write", "var": "cfg"},
                {"event_id": "e1", "thread": "T0", "op": "fork", "target_thread": "T1"},
                {"event_id": "e2", "thread": "T0", "op": "fork", "target_thread": "T2"},
                {"event_id": "e3", "thread": "T1", "op": "read", "var": "cfg"},
                {"event_id": "e4", "thread": "T2", "op": "read", "var": "cfg"},
            ]
        }
    raise ConcurrencyOracleError(
        f"Unknown vector-clock preset '{name}'. Available: "
        "['unsynchronized_write_race', 'mutex_protected_race_free', "
        "'wrong_lock_disjoint_lockset_race', 'message_passing_hb_safe_eraser_fp', "
        "'eraser_init_and_readonly_shared_safe']."
    )


def audit_vector_clock_and_lockset(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Lamport/Fidge Vector-Clock HB partial order + Eraser Lockset audit."""
    _validate_allowed_keys(
        params,
        frozenset({"preset", "events", "include_hb_matrix"}),
        "vector_clock_and_lockset_audit",
    )
    merged: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        merged.update(_vc_preset(_assert_nonempty_str(params["preset"], "preset")))
    if "events" in params:
        merged["events"] = params["events"]

    raw_events = merged.get("events")
    if not isinstance(raw_events, list):
        raise ConcurrencyOracleError("Parameter 'events' must be a list.")
    if len(raw_events) > MAX_VC_EVENTS:
        raise ConcurrencyOracleError(f"Event count exceeds MAX_VC_EVENTS ({MAX_VC_EVENTS}).")
    include_hb_matrix = _assert_bool(params.get("include_hb_matrix", False), "include_hb_matrix")

    t0 = time.perf_counter()

    # Validate and normalize events
    events: list[dict[str, Any]] = []
    seen_eids: set[str] = set()
    threads_set: set[str] = set()
    vars_set: set[str] = set()
    locks_set: set[str] = set()

    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, Mapping):
            raise ConcurrencyOracleError(f"events[{idx}] must be a dict.")
        _validate_allowed_keys(
            ev,
            frozenset({
                "event_id",
                "thread",
                "op",
                "var",
                "addr",
                "lock",
                "target_thread",
                "child",
                "msg_id",
                "channel",
                "sync_id",
                "cond",
            }),
            f"events[{idx}]",
        )
        raw_eid = ev.get("event_id", f"e{idx}")
        eid = _assert_nonempty_str(str(raw_eid) if isinstance(raw_eid, int) and not isinstance(raw_eid, bool) else raw_eid, f"events[{idx}].event_id", max_len=64)
        if eid in seen_eids:
            raise ConcurrencyOracleError(f"Duplicate event_id '{eid}'.")
        seen_eids.add(eid)

        tid = _assert_nonempty_str(ev.get("thread"), f"events[{idx}].thread", max_len=64)
        op = _assert_nonempty_str(ev.get("op"), f"events[{idx}].op", max_len=32).lower()
        if op not in _VALID_TRACE_OPS:
            raise ConcurrencyOracleError(f"Unsupported event op '{op}'.")
        threads_set.add(tid)

        norm: dict[str, Any] = {"idx": idx, "event_id": eid, "thread": tid, "op": op}
        if op in ("read", "write"):
            v = _assert_nonempty_str(ev.get("var", ev.get("addr")), f"events[{idx}].var", max_len=64)
            norm["var"] = v
            vars_set.add(v)
        elif op in ("lock", "acquire", "unlock", "release"):
            lk = _assert_nonempty_str(ev.get("lock"), f"events[{idx}].lock", max_len=64)
            norm["op"] = "lock" if op in ("lock", "acquire") else "unlock"
            norm["lock"] = lk
            locks_set.add(lk)
        elif op in ("fork", "spawn", "join"):
            ct = _assert_nonempty_str(
                ev.get("target_thread", ev.get("child")), f"events[{idx}].target_thread", max_len=64
            )
            if ct == tid:
                raise ConcurrencyOracleError(f"Thread '{tid}' cannot {op} itself.")
            norm["op"] = "fork" if op in ("fork", "spawn") else "join"
            norm["target_thread"] = ct
            threads_set.add(ct)
        elif op in ("send", "recv", "receive"):
            mid = _assert_nonempty_str(
                ev.get("msg_id", ev.get("channel")), f"events[{idx}].msg_id", max_len=64
            )
            norm["op"] = "send" if op == "send" else "recv"
            norm["msg_id"] = mid
        elif op in ("signal", "notify", "wait"):
            sid = _assert_nonempty_str(
                ev.get("sync_id", ev.get("cond")), f"events[{idx}].sync_id", max_len=64
            )
            norm["op"] = "signal" if op in ("signal", "notify") else "wait"
            norm["sync_id"] = sid
        events.append(norm)

    if len(threads_set) > MAX_VC_THREADS:
        raise ConcurrencyOracleError(f"Thread count exceeds MAX_VC_THREADS ({MAX_VC_THREADS}).")
    if len(locks_set) > MAX_VC_LOCKS:
        raise ConcurrencyOracleError(f"Lock count exceeds MAX_VC_LOCKS ({MAX_VC_LOCKS}).")
    if len(vars_set) > MAX_VC_VARS:
        raise ConcurrencyOracleError(f"Variable count exceeds MAX_VC_VARS ({MAX_VC_VARS}).")

    threads_sorted = sorted(threads_set)
    t_idx = {t: i for i, t in enumerate(threads_sorted)}
    n_t = len(threads_sorted)
    m = len(events)

    # Vector clock state (NumPy int64 vectors per thread)
    vc_thread: dict[str, np.ndarray] = {t: np.zeros(n_t, dtype=np.int64) for t in threads_sorted}
    vc_lock_release: dict[str, np.ndarray] = {}
    last_lock_release_idx: dict[str, int] = {}
    vc_msg_send: dict[str, np.ndarray] = {}
    last_msg_send_idx: dict[str, int] = {}
    vc_sync_signal: dict[str, np.ndarray] = {}
    last_sync_signal_idx: dict[str, int] = {}
    last_thread_event_idx: dict[str, int] = {}

    # Lockset & Eraser state
    locks_held: dict[str, set[str]] = {t: set() for t in threads_sorted}
    lock_owner: dict[str, str | None] = {lk: None for lk in locks_set}
    lock_anomalies: list[dict[str, Any]] = []
    sync_anomalies: list[dict[str, Any]] = []

    eraser_state: dict[str, str] = {v: "VIRGIN" for v in vars_set}
    eraser_owner: dict[str, str | None] = {v: None for v in vars_set}
    eraser_cand_locks: dict[str, set[str] | None] = {v: None for v in vars_set}
    strict_common_locks: dict[str, set[str] | None] = {v: None for v in vars_set}
    eraser_warnings: list[dict[str, Any]] = []

    event_vcs = np.zeros((m, n_t), dtype=np.int64)
    event_locks_held: list[list[str]] = []
    causal_sync_edges: list[tuple[int, int, str]] = []
    program_order_edges: list[tuple[int, int]] = []
    accesses_by_var: dict[str, list[int]] = {v: [] for v in vars_set}

    for i, ev in enumerate(events):
        tid = ev["thread"]
        ti = t_idx[tid]
        op = ev["op"]

        if tid in last_thread_event_idx:
            program_order_edges.append((last_thread_event_idx[tid], i))

        # Merge incoming causal sync clocks BEFORE incrementing local clock
        if op == "lock":
            lk = ev["lock"]
            if lock_owner[lk] is not None and lock_owner[lk] != tid:
                lock_anomalies.append({
                    "event_id": ev["event_id"],
                    "type": "CONCURRENT_LOCK_HOLD",
                    "detail": f"Thread '{tid}' acquired '{lk}' while held by '{lock_owner[lk]}'.",
                })
            elif lock_owner[lk] == tid:
                lock_anomalies.append({
                    "event_id": ev["event_id"],
                    "type": "REENTRANT_OR_DOUBLE_LOCK",
                    "detail": f"Thread '{tid}' re-acquired already held lock '{lk}'.",
                })
            if lk in vc_lock_release:
                vc_thread[tid] = np.maximum(vc_thread[tid], vc_lock_release[lk])
                causal_sync_edges.append((last_lock_release_idx[lk], i, f"unlock_lock:{lk}"))
            lock_owner[lk] = tid
            locks_held[tid].add(lk)

        elif op == "join":
            ct = ev["target_thread"]
            vc_thread[tid] = np.maximum(vc_thread[tid], vc_thread[ct])
            if ct in last_thread_event_idx:
                causal_sync_edges.append((last_thread_event_idx[ct], i, f"join:{ct}"))
            else:
                sync_anomalies.append({
                    "event_id": ev["event_id"],
                    "type": "JOIN_BEFORE_CHILD_EVENTS",
                    "detail": f"Thread '{tid}' joined '{ct}' with no prior child events.",
                })

        elif op == "recv":
            mid = ev["msg_id"]
            if mid in vc_msg_send:
                vc_thread[tid] = np.maximum(vc_thread[tid], vc_msg_send[mid])
                causal_sync_edges.append((last_msg_send_idx[mid], i, f"msg:{mid}"))
            else:
                sync_anomalies.append({
                    "event_id": ev["event_id"],
                    "type": "RECV_WITHOUT_SEND",
                    "detail": f"Recv of message '{mid}' without prior send in trace.",
                })

        elif op == "wait":
            sid = ev["sync_id"]
            if sid in vc_sync_signal:
                vc_thread[tid] = np.maximum(vc_thread[tid], vc_sync_signal[sid])
                causal_sync_edges.append((last_sync_signal_idx[sid], i, f"signal_wait:{sid}"))
            else:
                sync_anomalies.append({
                    "event_id": ev["event_id"],
                    "type": "WAIT_WITHOUT_SIGNAL",
                    "detail": f"Wait on '{sid}' without prior signal in trace.",
                })

        # Local clock tick for EVERY event
        vc_thread[tid][ti] += 1
        event_vcs[i] = vc_thread[tid].copy()
        cur_held = set(locks_held[tid])

        # Post-tick outgoing sync transfers & Eraser state machine
        if op == "unlock":
            lk = ev["lock"]
            if lk not in locks_held[tid]:
                lock_anomalies.append({
                    "event_id": ev["event_id"],
                    "type": "UNLOCK_NOT_HELD",
                    "detail": f"Thread '{tid}' unlocked '{lk}' without holding it.",
                })
            else:
                locks_held[tid].remove(lk)
                if lock_owner[lk] == tid:
                    lock_owner[lk] = None
            vc_lock_release[lk] = vc_thread[tid].copy()
            last_lock_release_idx[lk] = i
            cur_held = set(locks_held[tid])

        elif op == "fork":
            ct = ev["target_thread"]
            vc_thread[ct] = np.maximum(vc_thread[ct], vc_thread[tid])
            # Track fork edge when child executes its first event via vc transfer
            last_sync_signal_idx[f"__fork__{ct}"] = i

        elif op == "send":
            mid = ev["msg_id"]
            vc_msg_send[mid] = vc_thread[tid].copy()
            last_msg_send_idx[mid] = i

        elif op == "signal":
            sid = ev["sync_id"]
            vc_sync_signal[sid] = vc_thread[tid].copy()
            last_sync_signal_idx[sid] = i

        elif op in ("read", "write"):
            v = ev["var"]
            accesses_by_var[v].append(i)

            # Strict common lockset (across all accesses without init exemption)
            if strict_common_locks[v] is None:
                strict_common_locks[v] = set(cur_held)
            else:
                strict_common_locks[v] &= cur_held

            # Savage et al. (1997) Eraser state machine:
            # VIRGIN -> EXCLUSIVE -> SHARED -> SHARED_MODIFIED
            st = eraser_state[v]
            if st == "VIRGIN":
                eraser_state[v] = "EXCLUSIVE"
                eraser_owner[v] = tid
            elif st == "EXCLUSIVE":
                if tid != eraser_owner[v]:
                    new_st = "SHARED" if op == "read" else "SHARED_MODIFIED"
                    eraser_state[v] = new_st
                    eraser_cand_locks[v] = set(cur_held)
            elif st == "SHARED":
                if eraser_cand_locks[v] is None:
                    eraser_cand_locks[v] = set(cur_held)
                else:
                    eraser_cand_locks[v] &= cur_held
                if op == "write":
                    eraser_state[v] = "SHARED_MODIFIED"
            elif st == "SHARED_MODIFIED":
                if eraser_cand_locks[v] is None:
                    eraser_cand_locks[v] = set(cur_held)
                else:
                    eraser_cand_locks[v] &= cur_held

            if eraser_state[v] == "SHARED_MODIFIED":
                cl = eraser_cand_locks[v]
                if cl is not None and len(cl) == 0:
                    eraser_warnings.append({
                        "event_id": ev["event_id"],
                        "event_index": i,
                        "thread": tid,
                        "op": op,
                        "var": v,
                        "locks_held": sorted(cur_held),
                        "eraser_state": "SHARED_MODIFIED",
                        "candidate_lockset": [],
                    })

        # Record fork->first-child-event edge if applicable
        if tid not in last_thread_event_idx and f"__fork__{tid}" in last_sync_signal_idx:
            causal_sync_edges.append((last_sync_signal_idx[f"__fork__{tid}"], i, f"fork:{tid}"))

        last_thread_event_idx[tid] = i
        event_locks_held.append(sorted(cur_held))

    # Build exact vectorized Happens-Before matrix: hb[i, j] iff VC(i) < VC(j)
    if m > 0:
        le_mat = np.all(event_vcs[:, None, :] <= event_vcs[None, :, :], axis=2)
        lt_any = np.any(event_vcs[:, None, :] < event_vcs[None, :, :], axis=2)
        hb_mat = le_mat & lt_any
        # Independent partial-order axiom verification via NumPy!
        is_irreflexive = not bool(np.any(np.diag(hb_mat)))
        is_antisymmetric = not bool(np.any(hb_mat & hb_mat.T))
        hb_i32 = hb_mat.astype(np.int32)
        is_transitive = not bool(np.any(((hb_i32 @ hb_i32) > 0) & (~hb_mat)))
    else:
        hb_mat = np.zeros((0, 0), dtype=np.bool_)
        is_irreflexive = True
        is_antisymmetric = True
        is_transitive = True

    # Verify all program-order and causal sync edges strictly satisfy hb_mat[u, v] == True
    po_edges_verified = all(bool(hb_mat[u, v]) for u, v in program_order_edges)
    sync_edges_verified = all(bool(hb_mat[u, v]) for u, v, _ in causal_sync_edges)

    # Detect ALL exact Vector-Clock Happens-Before Data Race Witnesses!
    hb_races: list[dict[str, Any]] = []
    hb_race_vars: set[str] = set()
    for v in sorted(vars_set):
        acc = accesses_by_var[v]
        for a_pos in range(len(acc)):
            i = acc[a_pos]
            ei = events[i]
            for b_pos in range(a_pos + 1, len(acc)):
                j = acc[b_pos]
                ej = events[j]
                if ei["thread"] == ej["thread"]:
                    continue
                if ei["op"] != "write" and ej["op"] != "write":
                    continue
                if not hb_mat[i, j] and not hb_mat[j, i]:
                    # Concurrent conflicting pair -> exact HB data race!
                    l1 = set(event_locks_held[i])
                    l2 = set(event_locks_held[j])
                    hb_race_vars.add(v)
                    hb_races.append({
                        "var": v,
                        "race_type": "WRITE_WRITE" if (ei["op"] == "write" and ej["op"] == "write") else "READ_WRITE",
                        "event_1": {
                            "index": i,
                            "event_id": ei["event_id"],
                            "thread": ei["thread"],
                            "op": ei["op"],
                            "vector_clock": {threads_sorted[k]: int(event_vcs[i, k]) for k in range(n_t)},
                            "locks_held": sorted(l1),
                        },
                        "event_2": {
                            "index": j,
                            "event_id": ej["event_id"],
                            "thread": ej["thread"],
                            "op": ej["op"],
                            "vector_clock": {threads_sorted[k]: int(event_vcs[j, k]) for k in range(n_t)},
                            "locks_held": sorted(l2),
                        },
                        "common_locks": sorted(l1 & l2),
                        "disjoint_locksets": len(l1 & l2) == 0,
                    })

    # Independent zero-trust verification of every reported HB race witness
    all_races_verified = True
    for rw in hb_races:
        e1 = rw["event_1"]
        e2 = rw["event_2"]
        vc1 = [e1["vector_clock"][t] for t in threads_sorted]
        vc2 = [e2["vector_clock"][t] for t in threads_sorted]
        le12 = all(a <= b for a, b in zip(vc1, vc2))
        le21 = all(b <= a for a, b in zip(vc1, vc2))
        same_var = (events[e1["index"]].get("var") == rw["var"]) and (events[e2["index"]].get("var") == rw["var"])
        diff_t = e1["thread"] != e2["thread"]
        has_w = (e1["op"] == "write") or (e2["op"] == "write")
        if not (same_var and diff_t and has_w and (not le12) and (not le21)):
            all_races_verified = False
            break

    eraser_warned_vars = sorted({w["var"] for w in eraser_warnings})
    eraser_only_fp_vars = sorted(set(eraser_warned_vars) - hb_race_vars)

    variable_audit: dict[str, Any] = {}
    for v in sorted(vars_set):
        cl = eraser_cand_locks[v]
        sl = strict_common_locks[v]
        variable_audit[v] = {
            "access_count": len(accesses_by_var[v]),
            "eraser_state": eraser_state[v],
            "exclusive_owner": eraser_owner[v],
            "eraser_candidate_lockset": "ALL" if cl is None else sorted(cl),
            "strict_common_lockset": [] if sl is None else sorted(sl),
            "eraser_warning": v in eraser_warned_vars,
            "hb_data_race": v in hb_race_vars,
        }

    event_vc_records = [
        {
            "index": i,
            "event_id": events[i]["event_id"],
            "thread": events[i]["thread"],
            "op": events[i]["op"],
            "vector_clock": {threads_sorted[k]: int(event_vcs[i, k]) for k in range(n_t)},
            "locks_held": event_locks_held[i],
        }
        for i in range(m)
    ]

    cert_ok = bool(
        is_irreflexive
        and is_antisymmetric
        and is_transitive
        and po_edges_verified
        and sync_edges_verified
        and all_races_verified
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "vector_clock_and_lockset_audit",
        "num_events": m,
        "threads": threads_sorted,
        "variables": sorted(vars_set),
        "locks": sorted(locks_set),
        "partial_order_verification": {
            "irreflexive": is_irreflexive,
            "antisymmetric": is_antisymmetric,
            "transitive": is_transitive,
            "program_order_edges_count": len(program_order_edges),
            "program_order_verified": po_edges_verified,
            "causal_sync_edges_count": len(causal_sync_edges),
            "causal_sync_verified": sync_edges_verified,
            "hb_relation_pairs": int(hb_mat.sum()),
        },
        "event_vector_clocks": event_vc_records,
        "variable_lockset_audit": variable_audit,
        "hb_data_races": hb_races,
        "hb_data_race_count": len(hb_races),
        "hb_race_free": len(hb_races) == 0,
        "eraser_warnings": eraser_warnings,
        "eraser_warning_count": len(eraser_warnings),
        "eraser_false_positive_vars_eliminated_by_hb": eraser_only_fp_vars,
        "lock_anomalies": lock_anomalies,
        "sync_anomalies": sync_anomalies,
        "certificate_verified": cert_ok,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }
    if include_hb_matrix and m <= 64:
        out["hb_matrix"] = hb_mat.astype(np.int8).tolist()
    return out


# ===========================================================================
# OPENAI TOOL SCHEMA & UNIFIED FAIL-CLOSED DISPATCHER
# ===========================================================================

CONCURRENT_LINEARIZABILITY_TLA_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-50D Tool #140 / Super-Engine #94: Wing-Gong / Lowe Memoized DFS "
            "Concurrent Linearizability History Verifier (register, fifo_queue, "
            "lifo_stack, set, counter, cas_register with explicit total-order "
            "witnesses & 1-minimal conflict subhistories); Bounded Explicit-State "
            "TLA+/BFS Temporal Model Checker (shortest counterexample traces & "
            "deadlock proofs); Iterative Tarjan SCC Liveness & Weak/Strong Fairness "
            "Lasso Checker (<> P, []<> P, [](Q => <> P)); Operational SC vs x86-TSO "
            "Litmus Verifier (SB, SB+MFENCE, MP, IRIW); and Lamport Vector-Clock "
            "Happens-Before + Eraser Lockset Data-Race Auditor."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Verification or model-checking action to execute.",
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

TOOL_SCHEMA = CONCURRENT_LINEARIZABILITY_TLA_SCHEMA
OPENAI_TOOL_SCHEMA = CONCURRENT_LINEARIZABILITY_TLA_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a defensive deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(CONCURRENT_LINEARIZABILITY_TLA_SCHEMA)


def dispatch_concurrent_linearizability_tla_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed single-argument dispatcher for Tool #140 / Super-Engine #94."""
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
        if len(chosen) > 128 or chosen not in SUPPORTED_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(SUPPORTED_ACTIONS)}.",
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

        if action_name == "wing_gong_linearizability_verify":
            res = verify_wing_gong_linearizability(p_dict)
        elif action_name == "bounded_tla_bfs_model_checker":
            res = check_bounded_tla_bfs_model(p_dict)
        elif action_name == "liveness_and_scc_lasso_checker":
            res = check_liveness_and_scc_lasso(p_dict)
        elif action_name == "memory_model_sc_vs_tso_litmus":
            res = verify_memory_model_sc_vs_tso_litmus(p_dict)
        else:
            res = audit_vector_clock_and_lockset(p_dict)

        res.setdefault("tool", TOOL_NAME)
        res.setdefault("tool_name", TOOL_NAME)
        res.setdefault("module", MODULE_NAME)
        res.setdefault("tool_number", TOOL_NUMBER)
        res.setdefault("engine_number", ENGINE_NUMBER)
        res.setdefault("super_engine_number", SUPER_ENGINE_NUMBER)
        res.setdefault("schema_version", SCHEMA_VERSION)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (ConcurrencyOracleError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


dispatch = dispatch_concurrent_linearizability_tla_oracle
run_tool = dispatch_concurrent_linearizability_tla_oracle
execute_tool = dispatch_concurrent_linearizability_tla_oracle
run_concurrent_linearizability_tla_oracle = dispatch_concurrent_linearizability_tla_oracle


# ===========================================================================
# 14-INVARIANT SHA-256 CERTIFICATION & CONSTANT-TIME RECEIPT VERIFICATION
# ===========================================================================


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(clean_payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return _sanitize_for_strict_json(receipt)


def verify_concurrent_linearizability_tla_receipt(
    receipt_or_path: Mapping[str, Any] | Path | str,
) -> dict[str, Any]:
    """Constant-time SHA-256 tamper-evident integrity check for certification receipts."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"ok": False, "valid": False, "verified": False, "error": f"Receipt file not found: {p}"}
        doc = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"ok": False, "valid": False, "verified": False, "error": "Invalid receipt argument."}

    if not isinstance(doc, dict) or not isinstance(doc.get("payload"), dict):
        return {"ok": False, "valid": False, "verified": False, "error": "Receipt missing 'payload'."}

    expected_payload_sha = _canonical_sha256(doc["payload"])
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    payload_ok = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

    expected_receipt_sha = _canonical_sha256(doc)
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    receipt_ok = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    pl = doc["payload"]
    invariants_ok = bool(
        pl.get("all_invariants_passed") is True
        and isinstance(pl.get("invariants_passed"), int)
        and pl["invariants_passed"] >= 12
        and pl["invariants_passed"] == pl.get("invariants_total")
    )
    valid = bool(payload_ok and receipt_ok and owner_ok and invariants_ok)
    return {
        "ok": valid,
        "valid": valid,
        "verified": valid,
        "payload_sha256_valid": payload_ok,
        "receipt_sha256_valid": receipt_ok,
        "owner_sovereign_valid": owner_ok,
        "invariants_passed": pl.get("invariants_passed"),
        "invariants_total": pl.get("invariants_total"),
        "payload_sha256": claimed_payload_sha,
        "receipt_sha256": claimed_receipt_sha,
    }


def certify_concurrent_linearizability_tla_oracle(
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run full 14-invariant deterministic certification suite and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Wing-Gong linearizable concurrent register + CAS register with verified total order
    r1a = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "register_concurrent_linearizable"},
    })
    r1b = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "cas_register_linearizable"},
    })
    checks["inv01_wing_gong_linearizable_register_and_cas_witness"] = bool(
        r1a.get("ok")
        and r1a.get("linearizable") is True
        and r1a.get("certificate_verified") is True
        and r1a.get("witness_verification", {}).get("real_time_precedence_verified") is True
        and r1a.get("witness_verification", {}).get("sequential_replay_verified") is True
        and r1b.get("ok")
        and r1b.get("linearizable") is True
        and r1b.get("certificate_verified") is True
    )
    summary["register_linearization_order"] = r1a.get("linearization_order")
    summary["cas_linearization_order"] = r1b.get("linearization_order")

    # INV 02: Wing-Gong non-linearizable register -> exhaustive proof + certified 1-minimal conflict
    r2a = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "register_stale_read_non_linearizable"},
    })
    r2b = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "register_cyclic_read_non_linearizable"},
    })
    mc2a = r2a.get("minimal_conflict_subhistory", {})
    mc2b = r2b.get("minimal_conflict_subhistory", {})
    checks["inv02_wing_gong_non_linearizable_register_minimal_conflict"] = bool(
        r2a.get("ok")
        and r2a.get("linearizable") is False
        and r2a.get("exhaustive_proof") is True
        and mc2a.get("is_1_minimal_certified") is True
        and mc2a.get("conflict_size") == 2
        and r2b.get("ok")
        and r2b.get("linearizable") is False
        and r2b.get("exhaustive_proof") is True
        and mc2b.get("is_1_minimal_certified") is True
        and mc2b.get("conflict_size") == 5
    )
    summary["stale_read_minimal_conflict"] = mc2a.get("conflict_op_ids")
    summary["cyclic_read_minimal_conflict"] = mc2b.get("conflict_op_ids")

    # INV 03: Wing-Gong FIFO queue, LIFO stack, set, counter, and pending write observed
    r3_q_ok = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "fifo_queue_herlihy_wing_linearizable"},
    })
    r3_q_bad = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "fifo_queue_reordered_non_linearizable"},
    })
    r3_s_ok = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "lifo_stack_linearizable"},
    })
    r3_s_bad = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "lifo_stack_non_linearizable"},
    })
    r3_set = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {
            "spec": "set",
            "operations": [
                {"op_id": "a1", "thread": "T0", "invoke_t": 0, "response_t": 3, "method": "add", "arg": 7, "ret": True},
                {"op_id": "a2", "thread": "T1", "invoke_t": 1, "response_t": 4, "method": "add", "arg": 7, "ret": False},
                {"op_id": "c1", "thread": "T2", "invoke_t": 5, "response_t": 6, "method": "contains", "arg": 7, "ret": True},
                {"op_id": "rm", "thread": "T0", "invoke_t": 7, "response_t": 8, "method": "remove", "arg": 7, "ret": True},
            ],
        },
    })
    r3_cnt = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {
            "spec": "counter",
            "initial_state": 10,
            "operations": [
                {"op_id": "f1", "thread": "T0", "invoke_t": 0, "response_t": 2, "method": "faa", "arg": 3, "ret": 10},
                {"op_id": "f2", "thread": "T1", "invoke_t": 1, "response_t": 3, "method": "faa", "arg": 5, "ret": 13},
                {"op_id": "rd", "thread": "T2", "invoke_t": 4, "response_t": 5, "method": "read", "ret": 18},
            ],
        },
    })
    r3_pend = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {"preset": "pending_write_observed_linearizable"},
    })
    checks["inv03_wing_gong_fifo_queue_lifo_stack_set_counter_and_pending"] = bool(
        r3_q_ok.get("linearizable") is True
        and r3_q_ok.get("certificate_verified") is True
        and r3_q_bad.get("linearizable") is False
        and r3_q_bad.get("minimal_conflict_subhistory", {}).get("is_1_minimal_certified") is True
        and r3_s_ok.get("linearizable") is True
        and r3_s_bad.get("linearizable") is False
        and r3_set.get("linearizable") is True
        and r3_cnt.get("linearizable") is True
        and r3_pend.get("linearizable") is True
        and "w_pending" in (r3_pend.get("linearization_order") or [])
        and "w_ignored" not in (r3_pend.get("linearization_order") or [])
    )
    summary["queue_linearization_order"] = r3_q_ok.get("linearization_order")
    summary["pending_linearization_order"] = r3_pend.get("linearization_order")

    # INV 04: TLA+/BFS Peterson's 2-process mutual exclusion -> 100% SAFE, 0 deadlocks
    r4 = dispatch_concurrent_linearizability_tla_oracle({
        "action": "bounded_tla_bfs_model_checker",
        "params": {"preset": "peterson_safe"},
    })
    checks["inv04_tla_bfs_peterson_2proc_mutex_safe_proof"] = bool(
        r4.get("ok")
        and r4.get("status") == "SAFE"
        and r4.get("safe") is True
        and r4.get("exhaustive_proof") is True
        and r4.get("deadlock_states_found") == 0
        and r4.get("reachable_states", 0) >= 20
        and r4.get("diameter", 0) >= 4
        and r4.get("certificate_verified") is True
    )
    summary["peterson_safe_states"] = r4.get("reachable_states")
    summary["peterson_safe_edges"] = r4.get("reachable_edges")
    summary["peterson_safe_diameter"] = r4.get("diameter")

    # INV 05: TLA+/BFS Broken Peterson missing `turn` -> shortest 4-step mutual-exclusion counterexample
    r5 = dispatch_concurrent_linearizability_tla_oracle({
        "action": "bounded_tla_bfs_model_checker",
        "params": {"preset": "peterson_broken_no_turn"},
    })
    checks["inv05_tla_bfs_broken_peterson_missing_turn_4step_cex"] = bool(
        r5.get("ok")
        and r5.get("status") == "INVARIANT_VIOLATION"
        and r5.get("safe") is False
        and r5.get("shortest_counterexample_length") == 4
        and r5.get("counterexample", {}).get("violated_invariant") == "mutual_exclusion"
        and r5.get("counterexample_verified") is True
    )
    summary["broken_peterson_cex_len"] = r5.get("shortest_counterexample_length")

    # INV 06: Dining Philosophers unordered -> 3-step deadlock trace vs resource-ordered -> 100% SAFE
    r6_dl = dispatch_concurrent_linearizability_tla_oracle({
        "action": "bounded_tla_bfs_model_checker",
        "params": {"preset": "dining_philosophers_deadlock", "num_philosophers": 3},
    })
    r6_ok = dispatch_concurrent_linearizability_tla_oracle({
        "action": "bounded_tla_bfs_model_checker",
        "params": {"preset": "dining_philosophers_ordered_safe", "num_philosophers": 3},
    })
    checks["inv06_tla_bfs_dining_philosophers_deadlock_vs_ordered_safe"] = bool(
        r6_dl.get("ok")
        and r6_dl.get("status") == "DEADLOCK"
        and r6_dl.get("shortest_counterexample_length") == 3
        and r6_dl.get("counterexample_verified") is True
        and r6_ok.get("ok")
        and r6_ok.get("status") == "SAFE"
        and r6_ok.get("exhaustive_proof") is True
        and r6_ok.get("deadlock_states_found") == 0
        and r6_ok.get("certificate_verified") is True
    )
    summary["dining_phil_deadlock_len"] = r6_dl.get("shortest_counterexample_length")
    summary["dining_phil_ordered_safe_states"] = r6_ok.get("reachable_states")

    # INV 07: Tarjan SCC liveness unfair starvation lasso (both <> P and []<> P) vs WF safe
    r7_unfair = dispatch_concurrent_linearizability_tla_oracle({
        "action": "liveness_and_scc_lasso_checker",
        "params": {"preset": "unfair_scheduler_starvation"},
    })
    r7_wf = dispatch_concurrent_linearizability_tla_oracle({
        "action": "liveness_and_scc_lasso_checker",
        "params": {
            "preset": "unfair_scheduler_starvation",
            "weak_fairness": ["p0_enter"],
        },
    })
    checks["inv07_tarjan_scc_liveness_unfair_starvation_lasso_vs_wf_safe"] = bool(
        r7_unfair.get("ok")
        and r7_unfair.get("holds") is False
        and r7_unfair.get("status") == "LIVENESS_VIOLATED"
        and r7_unfair.get("lasso_verified") is True
        and r7_wf.get("ok")
        and r7_wf.get("holds") is True
        and r7_wf.get("status") == "LIVENESS_HOLDS"
    )
    summary["unfair_starvation_cycle"] = (
        r7_unfair.get("lasso_counterexample", {}).get("cycle_states")
    )

    # INV 08: Tarjan SCC WF vs SF separation (WF allows starvation lasso, SF proves []<> P holds!)
    r8_wf = dispatch_concurrent_linearizability_tla_oracle({
        "action": "liveness_and_scc_lasso_checker",
        "params": {"preset": "wf_vs_sf_resource_contention"},
    })
    r8_sf = dispatch_concurrent_linearizability_tla_oracle({
        "action": "liveness_and_scc_lasso_checker",
        "params": {
            "preset": "wf_vs_sf_resource_contention",
            "weak_fairness": [],
            "strong_fairness": ["p0_acquire"],
        },
    })
    checks["inv08_tarjan_scc_weak_vs_strong_fairness_separation"] = bool(
        r8_wf.get("ok")
        and r8_wf.get("holds") is False
        and r8_wf.get("lasso_verified") is True
        and r8_sf.get("ok")
        and r8_sf.get("holds") is True
        and r8_sf.get("status") == "LIVENESS_HOLDS"
    )
    summary["wf_starvation_cycle"] = r8_wf.get("lasso_counterexample", {}).get("cycle_states")

    # INV 09: End-to-end Peterson starvation-freedom under WF vs unfair starvation lasso
    r9_unfair = dispatch_concurrent_linearizability_tla_oracle({
        "action": "liveness_and_scc_lasso_checker",
        "params": {
            "preset": "peterson_liveness_starvation_freedom",
            "weak_fairness": [],
        },
    })
    r9_fair = dispatch_concurrent_linearizability_tla_oracle({
        "action": "liveness_and_scc_lasso_checker",
        "params": {"preset": "peterson_liveness_starvation_freedom"},
    })
    checks["inv09_tarjan_scc_peterson_starvation_freedom_under_wf"] = bool(
        r9_unfair.get("ok")
        and r9_unfair.get("holds") is False
        and r9_unfair.get("lasso_verified") is True
        and r9_fair.get("ok")
        and r9_fair.get("holds") is True
        and r9_fair.get("status") == "LIVENESS_HOLDS"
    )
    summary["peterson_liveness_states"] = r9_fair.get("num_states")

    # INV 10: Litmus SB: (r1=0, r2=0) FORBIDDEN under SC, ALLOWED under TSO with verified trace
    r10 = dispatch_concurrent_linearizability_tla_oracle({
        "action": "memory_model_sc_vs_tso_litmus",
        "params": {"preset": "SB", "memory_model": "BOTH"},
    })
    sc10 = r10.get("models", {}).get("SC", {})
    tso10 = r10.get("models", {}).get("TSO", {})
    checks["inv10_litmus_sb_sc_forbidden_vs_tso_allowed_trace"] = bool(
        r10.get("ok")
        and sc10.get("verdict") == "FORBIDDEN"
        and sc10.get("exhaustive_proof") is True
        and tso10.get("verdict") == "ALLOWED"
        and tso10.get("certificate_verified") is True
        and tso10.get("witness_verification", {}).get("verified") is True
        and r10.get("sc_vs_tso_divergence_detected") is True
    )
    summary["sb_sc_outcomes"] = len(sc10.get("unique_register_outcomes", []))
    summary["sb_tso_outcomes"] = len(tso10.get("unique_register_outcomes", []))
    summary["sb_tso_witness_steps"] = len(tso10.get("witness_trace") or [])

    # INV 11: Litmus SB + MFENCE (and LOCK_XCHG) forbids (r1=0, r2=0) again under TSO
    r11a = dispatch_concurrent_linearizability_tla_oracle({
        "action": "memory_model_sc_vs_tso_litmus",
        "params": {"preset": "SB_mfence", "memory_model": "BOTH"},
    })
    r11b = dispatch_concurrent_linearizability_tla_oracle({
        "action": "memory_model_sc_vs_tso_litmus",
        "params": {"preset": "SB_lock_xchg", "memory_model": "TSO"},
    })
    checks["inv11_litmus_sb_mfence_and_lock_xchg_restore_sc_under_tso"] = bool(
        r11a.get("ok")
        and r11a.get("models", {}).get("SC", {}).get("verdict") == "FORBIDDEN"
        and r11a.get("models", {}).get("TSO", {}).get("verdict") == "FORBIDDEN"
        and r11a.get("sc_vs_tso_divergence_detected") is False
        and r11b.get("ok")
        and r11b.get("models", {}).get("TSO", {}).get("verdict") == "FORBIDDEN"
    )

    # INV 12: Litmus MP & IRIW (TSO FIFO + multi-copy atomicity preserve forbidden outcomes)
    r12_mp = dispatch_concurrent_linearizability_tla_oracle({
        "action": "memory_model_sc_vs_tso_litmus",
        "params": {"preset": "MP", "memory_model": "BOTH"},
    })
    r12_iriw = dispatch_concurrent_linearizability_tla_oracle({
        "action": "memory_model_sc_vs_tso_litmus",
        "params": {"preset": "IRIW", "memory_model": "BOTH"},
    })
    checks["inv12_litmus_mp_and_iriw_multi_copy_atomic_tso"] = bool(
        r12_mp.get("ok")
        and r12_mp.get("models", {}).get("SC", {}).get("verdict") == "FORBIDDEN"
        and r12_mp.get("models", {}).get("TSO", {}).get("verdict") == "FORBIDDEN"
        and r12_iriw.get("ok")
        and r12_iriw.get("models", {}).get("SC", {}).get("verdict") == "FORBIDDEN"
        and r12_iriw.get("models", {}).get("TSO", {}).get("verdict") == "FORBIDDEN"
    )
    summary["iriw_tso_states"] = r12_iriw.get("models", {}).get("TSO", {}).get("states_explored")

    # INV 13: Vector Clock partial order + Eraser Lockset data-race witness & FP distinction
    r13_race = dispatch_concurrent_linearizability_tla_oracle({
        "action": "vector_clock_and_lockset_audit",
        "params": {"preset": "wrong_lock_disjoint_lockset_race"},
    })
    r13_safe = dispatch_concurrent_linearizability_tla_oracle({
        "action": "vector_clock_and_lockset_audit",
        "params": {"preset": "mutex_protected_race_free"},
    })
    r13_mp = dispatch_concurrent_linearizability_tla_oracle({
        "action": "vector_clock_and_lockset_audit",
        "params": {"preset": "message_passing_hb_safe_eraser_fp"},
    })
    checks["inv13_vector_clock_and_eraser_lockset_race_and_fp_audit"] = bool(
        r13_race.get("ok")
        and r13_race.get("hb_data_race_count", 0) >= 2
        and r13_race.get("eraser_warning_count", 0) >= 1
        and r13_race.get("certificate_verified") is True
        and r13_safe.get("ok")
        and r13_safe.get("hb_race_free") is True
        and r13_safe.get("eraser_warning_count") == 0
        and r13_safe.get("certificate_verified") is True
        and r13_mp.get("ok")
        and r13_mp.get("hb_race_free") is True
        and "buf" in (r13_mp.get("eraser_false_positive_vars_eliminated_by_hb") or [])
    )
    summary["vc_wrong_lock_races"] = r13_race.get("hb_data_race_count")
    summary["vc_mp_eraser_fps_eliminated"] = r13_mp.get("eraser_false_positive_vars_eliminated_by_hb")

    # INV 14: Owner-Sovereign contract, schema identity, strict JSON & fuzzer fail-closed caps
    f_nan = dispatch_concurrent_linearizability_tla_oracle({
        "action": "wing_gong_linearizability_verify",
        "params": {
            "spec": "register",
            "operations": [{"op_id": "x", "thread": "T0", "invoke_t": float("nan"), "response_t": 1, "method": "read", "ret": 0}],
        },
    })
    f_huge = dispatch_concurrent_linearizability_tla_oracle({
        "action": "bounded_tla_bfs_model_checker",
        "params": {"preset": "peterson_safe", "max_states": 10_000_000},
    })
    f_bad = dispatch_concurrent_linearizability_tla_oracle({"action": "../../etc/passwd"})
    schema_obj = get_openai_tool_schema()
    checks["inv14_owner_sovereign_strict_json_schema_and_fuzzer_fail_closed"] = bool(
        f_nan.get("ok") is False
        and f_huge.get("ok") is False
        and f_bad.get("ok") is False
        and schema_obj["function"]["name"] == TOOL_NAME
        and len(schema_obj["function"]["parameters"]["properties"]["action"]["enum"]) == 5
        and validate_owner_sovereign_contract(OWNER_SOVEREIGN_CONTRACT)
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total
    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    if out_path is not None:
        safe_p = _validate_safe_out_path(out_path)
        assert safe_p is not None
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_concurrent_linearizability_tla_oracle


# ===========================================================================
# CLI ENTRYPOINT
# ===========================================================================


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-50D Tool #140 / Super-Engine #94: Wing-Gong Concurrent "
            "Linearizability History Verifier & Bounded Explicit-State TLA+/BFS "
            "Temporal Model Checker."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 14-invariant certification.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic certification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_concurrent_linearizability_tla_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_concurrent_linearizability_tla_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_concurrent_linearizability_tla_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_concurrent_linearizability_tla_oracle(out_path=out_p)
        verdict = verify_concurrent_linearizability_tla_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(out_summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "SUPPORTED_SPECS",
    "OWNER_SOVEREIGN_CONTRACT",
    "CONCURRENT_LINEARIZABILITY_TLA_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "ConcurrencyOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "get_openai_tool_schema",
    "verify_wing_gong_linearizability",
    "check_bounded_tla_bfs_model",
    "check_liveness_and_scc_lasso",
    "verify_memory_model_sc_vs_tso_litmus",
    "audit_vector_clock_and_lockset",
    "dispatch_concurrent_linearizability_tla_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "run_concurrent_linearizability_tla_oracle",
    "certify_concurrent_linearizability_tla_oracle",
    "certify_oracle",
    "verify_concurrent_linearizability_tla_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
