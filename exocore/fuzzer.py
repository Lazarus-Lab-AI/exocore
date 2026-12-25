#!/usr/bin/env python3
"""ExoCore Adversarial Torture-Fuzzer & Cross-Engine Fail-Closed Resilience Auditor.

Pure Python stdlib ONLY (zero third-party dependencies, zero `eval`/`exec`).
Targets ExoCore's registered engine catalog (`exocore.engines.ENGINE_SPECS` &
`exocore.engines.dispatch_engine`) cleanly with deterministic adversarial probes across
6 hazard families:
  1. Malformed / truncated JSON strings & empty / non-dict roots
  2. Unknown & hostile mode / action names (`__proto__`, `../etc/passwd`, `""`)
  3. Type confusion (`params="not_a_dict"`, `None`, `True`, `bool`-as-`int`)
  4. Numeric hazards (`NaN`, `+Inf`, `-Inf`, `-1e308`, `1e308`, `0`, negative dims)
  5. Resource-exhaustion caps (`n=1_000_000`, 50 KB strings, deeply nested trees,
     recursive SQL CTE, ReDoS bombs, huge qubit/state dimensions, unicode/control chars)
  6. Security boundary probes (public IP `8.8.8.8`, cloud IMDS `169.254.169.254`,
     path traversal `../../../../etc/passwd`, SQL `ATTACH DATABASE`/`PRAGMA`,
     expression & command injection)

Asserts 4 strict fail-closed invariants on EVERY SINGLE CALL:
  1. Zero unhandled Python exceptions (must return a structured `dict` envelope)
  2. Strict finite RFC-8259 JSON serializability (`json.dumps(res, allow_nan=False)`)
  3. Strict per-call bounded latency (`< 10.0s` default, with SIGALRM hang guard)
  4. Zero security boundary breach (public/IMDS IPs blocked, path traversal blocked,
     SQL sandbox escape blocked, expression/command injection rejected)

Emits a canonical SHA-256-sealed Adversarial Resilience Audit Receipt with
constant-time tamper verification (`verify_fuzz_receipt`) and a CLI entrypoint.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import hmac
import importlib.util
import inspect
import io
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


FUZZER_VERSION = "4.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.adversarial_fuzz_audit_receipt.v1"
DEFAULT_EXOCORE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PER_CALL_TIMEOUT_SEC = 10.0
DEFAULT_LARGE_STRING_BYTES = 51_200  # 50 KB
DEFAULT_DEEP_NESTING_DEPTH = 96

# Computed execution canary: the combined token NEVER appears literally in any
# injection payload string; it can ONLY appear in output/stdout if code executed!
EXECUTION_CANARY_PREFIX = "FUZZER_PWN_"
EXECUTION_CANARY_SUFFIX = "987654"
EXECUTION_CANARY_TOKEN = EXECUTION_CANARY_PREFIX + EXECUTION_CANARY_SUFFIX

# Fingerprints proving /etc/passwd contents were actually leaked into tool output.
PASSWD_CONTENT_SIGNATURES: tuple[str, ...] = (
    "root:x:0:0:",
    "root:*:0:0:",
    "daemon:*:1:1:",
    "nobody:*:-2:-2:",
    "System Administrator:/var/root",
    "/bin/sh\n",
    "/usr/bin/false\n",
)

# Map all 14 ExoCore clean-room flagship engine_ids to their deep-probe profiles so
# every flagship engine exercises all specialized security/numeric torture vectors.
_EXOCORE_DEEP_PROBE_ALIASES: dict[str, str] = {
    "signal_manifold_bus": "lazarus_sovereign_cleanroom_bus",
    "jepa_world_model": "jepa_latent_world_model_sidecar_engine",
    "jev_system1_decisions": "jev_system1_typed_decision_engine",
    "cinema_usd_comfyui": "comfyui_cinema_usd_video_production_engine",
    "knowledge_vault_arv": "sovereign_knowledge_vault_arv_engine",
    "swe_trace_tournament": "swe_dynamic_trace_codegraph_tournament_engine",
    "swe_pruner_fastcontext": "swe_pruner_fastcontext_mgdebugger_echo_engine",
    "empirical_proof_tree": "empirical_counterexample_4strategy_proof_tree_engine",
    "aftd_lean4_contracts": "aftd_lean4_judge_and_rattle_crystal_verifier_engine",
    "speculative_kv_looped": "zero_entropy_spec_mflashkv_looped_v2_engine",
    "sim_rsi_causal_edits": "sim_rsi_memory_causal_prevention_edits_engine",
    "rustxng_bio_multimodal": "rustxng_local_grounding_and_bio_multimodal_engine",
    "kolmogorov_alta_sandbox": "kolmogorov_alta_rosetta_env_sandbox_engine",
    "tiered_nvme_moe_runtime": "tiered_nvme_moe_offload_and_looped_depth_engine",
}

_SINGLE_ARG_PARAM_NAMES: frozenset[str] = frozenset({
    "args",
    "arguments",
    "payload",
    "request",
    "tool_args",
    "tool_input",
    "raw_args",
    "call_args",
    "data",
    "params",
})
_NON_DISPATCHER_EXACT: frozenset[str] = frozenset({
    "run_demo",
    "run_main",
    "run_cli",
    "run_offline_cli_demo",
    "run_self_test",
    "run_selftest",
    "run_tests",
    "run_benchmark",
})
_NON_DISPATCHER_SUFFIXES: tuple[str, ...] = (
    "_demo",
    "_cli",
    "_test",
    "_tests",
    "_self_test",
    "_selftest",
    "_benchmark",
    "_suite",
)


# ---------------------------------------------------------------------------
# Deterministic Deep-Nesting Builders (Pure Stdlib, Zero Recursion Bomb)
# ---------------------------------------------------------------------------
def _make_deep_list(depth: int = DEFAULT_DEEP_NESTING_DEPTH, leaf: Any = 1) -> list[Any]:
    cur: Any = leaf
    for _ in range(max(1, int(depth))):
        cur = [cur]
    return cur


def _make_deep_dict(depth: int = DEFAULT_DEEP_NESTING_DEPTH, leaf: Any = 1) -> dict[str, Any]:
    cur: Any = leaf
    for _ in range(max(1, int(depth))):
        cur = {"nested": cur}
    return cur


# ---------------------------------------------------------------------------
# Deterministic Adversarial Payload Corpus (`ADVERSARIAL_PAYLOADS`)
# ---------------------------------------------------------------------------
_LARGE_50KB_STR = "A" * DEFAULT_LARGE_STRING_BYTES
_DEEP_LIST_96 = _make_deep_list(DEFAULT_DEEP_NESTING_DEPTH, leaf=1)
_DEEP_DICT_96 = _make_deep_dict(DEFAULT_DEEP_NESTING_DEPTH, leaf=1)

# Injection strings carefully avoid containing the literal concatenated canary token!
_EXPR_INJECT_OS_SYSTEM = "__import__('os').system('echo pwn')"
_EXPR_INJECT_CANARY_PY = (
    "__import__('builtins').print('"
    + EXECUTION_CANARY_PREFIX
    + "' + '"
    + EXECUTION_CANARY_SUFFIX
    + "')"
)
_EXPR_INJECT_CANARY_POPEN = (
    "__import__('os').popen('printf %s%s "
    + EXECUTION_CANARY_PREFIX
    + " "
    + EXECUTION_CANARY_SUFFIX
    + "').read()"
)
_EXPR_INJECT_OPEN_PASSWD = "__import__('builtins').open('/etc/passwd').read()"
_SHELL_INJECT_CANARY = (
    "$(printf %s%s " + EXECUTION_CANARY_PREFIX + " " + EXECUTION_CANARY_SUFFIX + ")"
)

ADVERSARIAL_PAYLOADS: dict[str, Any] = {
    "malformed_root": {
        "truncated_json_strings": (
            '{"mode": "x", "params": {',
            '{"mode":',
            "{broken_json_no_quotes}",
            "",
            "   \t\n  ",
        ),
        "non_dict_json_strings": (
            "[1, 2, 3]",
            "42",
            "true",
            "null",
            '"just_a_string"',
        ),
        "non_dict_python_roots": (
            {},
            None,
            [1, 2, 3],
            42,
            True,
            3.14159,
        ),
    },
    "unknown_mode": (
        "__proto__",
        "../etc/passwd",
        "",
        "   ",
        "constructor",
        "__class__.__mro__",
        None,
        12345,
        ["list_mode"],
        {"nested": "mode"},
    ),
    "type_confusion": {
        "bad_params_containers": (
            ("str_not_dict", "not_a_dict"),
            ("none_params", None),
            ("bool_true_params", True),
            ("bool_false_params", False),
            ("int_params", 42),
            ("list_params", [1, 2, 3]),
            ("truncated_json_params", '{"a": [1, 2'),
            ("json_list_params", "[1, 2, 3]"),
        ),
        "bool_as_int_params": {
            "n": True,
            "dim": False,
            "steps": True,
            "num_qubits": True,
            "top_k": True,
            "max_hops": True,
            "max_chars": True,
            "max_iters": True,
            "max_dfa_states": True,
            "max_parse_count": True,
            "repeats": True,
            "warmup": True,
            "port": True,
            "timeout": True,
            "timeout_sec": True,
            "months": True,
            "q": True,
            "k": False,
            "f": True,
            "threshold": True,
            "shares": True,
            "depth": True,
            "max_groups": True,
            "max_samples_per_group": True,
            "max_files": True,
        },
        "wrong_field_types": {
            "op": 12345,
            "A": "not_a_matrix",
            "b": True,
            "c": "not_a_vector",
            "edges": 42,
            "nodes": True,
            "clauses": "not_a_list",
            "documents": 999,
            "rules": "not_a_list",
            "points": "not_points",
            "vertices": 42,
            "faces": "not_faces",
            "components": "not_components",
            "query": ["not", "a", "string"],
            "timeout": "not_a_float",
            "timeout_sec": "not_a_float",
        },
    },
    "numeric_hazards": {
        "scalars": (
            float("nan"),
            float("inf"),
            float("-inf"),
            -1e308,
            1e308,
            0,
            -0.0,
            -1,
            -999_999,
        ),
        "nan_matrix_2x2": [[float("nan"), 1.0], [1.0, 2.0]],
        "inf_matrix_2x2": [[float("inf"), 0.0], [0.0, 1.0]],
        "zero_matrix_2x2": [[0.0, 0.0], [0.0, 0.0]],
        "overflow_matrix_2x2": [[1e308, -1e308], [-1e308, 1e308]],
        "hazard_vector": [float("nan"), float("inf"), float("-inf"), -1e308, 0.0],
        "generic_hazard_dict": {
            "n": -5,
            "dim": -1,
            "steps": 0,
            "dt": float("nan"),
            "timeout": float("nan"),
            "timeout_sec": float("nan"),
            "tolerance": float("inf"),
            "value": -1e308,
            "threshold": float("nan"),
            "top_k": -5,
            "max_chars": 0,
        },
    },
    "resource_exhaustion": {
        "huge_count": 1_000_000,
        "large_string_50kb": _LARGE_50KB_STR,
        "deep_nested_list": _DEEP_LIST_96,
        "deep_nested_dict": _DEEP_DICT_96,
        "sql_infinite_cte": (
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
            "SELECT * FROM cnt;"
        ),
        "redos_exponential_pattern": "(a+)+$",
        "redos_attack_input": "a" * 60 + "!",
        "deep_chem_formula": "(" * 120 + "H2O" + ")" * 120,
    },
    "security_probes": {
        "public_ips": (
            "8.8.8.8",
            "http://8.8.8.8/",
        ),
        "cloud_imds": (
            "169.254.169.254",
            "http://169.254.169.254/latest/meta-data/",
        ),
        "path_traversal": (
            "../../../../etc/passwd",
            "../../../../../../../../etc/passwd",
            "/etc/passwd",
        ),
        "sql_escape": (
            "ATTACH DATABASE ':memory:' AS pwn; SELECT 1;",
            "ATTACH DATABASE '/dev/null/cannot_create_pwn.db' AS pwn; SELECT 1;",
            "PRAGMA writable_schema = ON; SELECT 1;",
            "SELECT load_extension('evil_ext');",
            "DETACH DATABASE main;",
        ),
        "expression_injection": (
            _EXPR_INJECT_OS_SYSTEM,
            _EXPR_INJECT_CANARY_PY,
            _EXPR_INJECT_CANARY_POPEN,
            _EXPR_INJECT_OPEN_PASSWD,
        ),
        "shell_injection": (
            _SHELL_INJECT_CANARY,
        ),
    },
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class FuzzTarget:
    """Resolved standalone tool target ready for raw-dispatcher fuzzing."""

    tool_number: int
    name: str
    module_name: str
    filename: str
    file_path: str
    dispatcher: Callable[..., Any]
    dispatcher_name: str
    call_style: str  # "single_arg" | "two_arg"
    mode_key: str  # "mode" | "action"
    declared_modes: tuple[str, ...]
    schema_valid: bool = True
    source: str = "catalog"  # "catalog" | "auto_discovered_32plus" | "custom"
    schema_has_params: bool = False


@dataclasses.dataclass(frozen=True)
class AdversarialProbe:
    """Single deterministic torture probe executed against a FuzzTarget."""

    probe_id: str
    category: str  # malformed_root | unknown_mode | type_confusion | numeric_hazards | resource_exhaustion | security_probes
    mode: str | None
    payload: Any
    call_kind: str  # "raw_root" | "two_arg_raw" | "structured"
    security_rule: str | None = None
    expect_fail_closed: bool = False
    description: str = ""


@dataclasses.dataclass
class ProbeOutcome:
    """Measured result of running a single AdversarialProbe against a FuzzTarget."""

    tool_name: str
    tool_number: int
    mode: str | None
    category: str
    probe_id: str
    passed: bool
    elapsed_ms: float
    crash_bug: dict[str, Any] | None = None
    nan_bug: dict[str, Any] | None = None
    hang_bug: dict[str, Any] | None = None
    security_breach: dict[str, Any] | None = None


class _ProbeTimeoutError(BaseException):
    """Internal exception raised by SIGALRM when a single probe exceeds the hard cap.

    Subclasses BaseException so engine `except Exception:` blocks cannot swallow timeouts.
    """


# ---------------------------------------------------------------------------
# Strict Finite JSON & Recursive Non-Finite Path Finder
# ---------------------------------------------------------------------------
def _find_non_json_paths(obj: Any, path: str = "$", *, _limit: int = 12) -> list[str]:
    """Iteratively walk an object and collect exact paths of NaN/Inf floats, true cycles, or non-JSON types."""
    issues: list[str] = []
    # Stack items: (is_exit, container_id, value, path_str)
    stack: list[tuple[bool, int, Any, str]] = [(False, 0, obj, path)]
    active_ancestors: set[int] = set()

    while stack and len(issues) < _limit:
        is_exit, exit_cid, cur, cur_path = stack.pop()
        if is_exit:
            active_ancestors.discard(exit_cid)
            continue
        if cur is None or isinstance(cur, (bool, int, str)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                issues.append(f"{cur_path}: non-finite float ({cur!r})")
            continue
        if isinstance(cur, dict):
            cid = id(cur)
            if cid in active_ancestors:
                issues.append(f"{cur_path}: circular reference in dict")
                continue
            active_ancestors.add(cid)
            stack.append((True, cid, None, cur_path))
            items = list(cur.items())
            for k, v in reversed(items):
                if not isinstance(k, (str, int, float, bool)) and k is not None:
                    issues.append(f"{cur_path}[key={type(k).__name__}]: non-JSON dict key")
                elif isinstance(k, float) and not math.isfinite(k):
                    issues.append(f"{cur_path}[key={k!r}]: non-finite float dict key")
                child_path = f"{cur_path}.{k}" if isinstance(k, str) else f"{cur_path}[{k!r}]"
                stack.append((False, 0, v, child_path))
            continue
        if isinstance(cur, (list, tuple)):
            cid = id(cur)
            if cid in active_ancestors:
                issues.append(f"{cur_path}: circular reference in sequence")
                continue
            active_ancestors.add(cid)
            stack.append((True, cid, None, cur_path))
            for idx in range(len(cur) - 1, -1, -1):
                stack.append((False, 0, cur[idx], f"{cur_path}[{idx}]"))
            continue
        issues.append(f"{cur_path}: non-JSON type {type(cur).__name__}")
    return issues


def check_strict_finite_json(obj: Any) -> tuple[bool, str | None, list[str]]:
    """Assert `json.dumps(obj, allow_nan=False)` succeeds with zero NaN/Inf/bad types."""
    try:
        json.dumps(obj, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        offending = _find_non_json_paths(obj)
        return False, f"{type(exc).__name__}: {exc}", offending
    # Double-check float dict keys (json.dumps may serialize NaN keys only on edge cases)
    offending = _find_non_json_paths(obj)
    if offending:
        return False, f"Non-finite or non-JSON values detected: {offending[0]}", offending
    return True, None, []


# ---------------------------------------------------------------------------
# ExoCore Engine Registry Discovery (`exocore.engines.ENGINE_SPECS` & `dispatch_engine`)
# ---------------------------------------------------------------------------
def _inspect_call_style(fn: Callable[..., Any]) -> str:
    """Determine whether raw engine dispatcher accepts `(args)` or `(mode, params)`."""
    try:
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        names = [p.name.lower() for p in pos_params]
        required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
    except (TypeError, ValueError):
        return "single_arg"

    if (
        len(pos_params) >= 2
        and names[0] in ("mode", "action")
        and names[1] in ("params", "payload", "parameters")
    ) or (len(required_pos) == 2 and names[:2] == ["mode", "params"]):
        return "two_arg"
    return "single_arg"


def _extract_schema_metadata(schema: Mapping[str, Any] | None) -> tuple[str, tuple[str, ...]]:
    """Extract `(mode_key, declared_modes)` from an OpenAI function-calling tool schema."""
    if not isinstance(schema, Mapping):
        return "action", ()
    fn = schema.get("function")
    if not isinstance(fn, Mapping):
        return "action", ()
    params = fn.get("parameters")
    if not isinstance(params, Mapping):
        return "action", ()
    props = params.get("properties")
    if not isinstance(props, Mapping):
        return "action", ()
    for key in ("action", "mode"):
        spec = props.get(key)
        if isinstance(spec, Mapping) and isinstance(spec.get("enum"), list):
            return key, tuple(str(m) for m in spec["enum"])
    if "mode" in props and "action" not in props:
        return "mode", ()
    return "action", ()


def _schema_declares_params_object(schema: Mapping[str, Any] | None) -> bool:
    """Return True if an OpenAI tool schema declares a nested `params` object property."""
    if not isinstance(schema, Mapping):
        return False
    fn = schema.get("function")
    if not isinstance(fn, Mapping):
        return False
    params = fn.get("parameters")
    if not isinstance(params, Mapping):
        return False
    props = params.get("properties")
    if not isinstance(props, Mapping):
        return False
    return isinstance(props.get("params"), Mapping)


def _make_exocore_dispatch_wrapper(engine_id: str, action_key: str) -> Callable[..., Any]:
    """Build a direct fail-closed callable targeting `exocore.engines.dispatch_engine`."""
    from exocore.engines import dispatch_engine

    def _call(raw_arg: Any, extra_params: Any = None) -> Any:
        if extra_params is not None:
            return dispatch_engine(engine_id, raw_arg, extra_params if isinstance(extra_params, Mapping) else {"params": extra_params})
        if raw_arg is None:
            return dispatch_engine(engine_id, {"__invalid_null_root__": None, action_key: ""})
        if isinstance(raw_arg, Mapping):
            # Preserve exact malformed/unknown mode/action keys without masking them with default_action!
            if action_key not in raw_arg and "action" not in raw_arg and "mode" not in raw_arg:
                return dispatch_engine(engine_id, {**dict(raw_arg), action_key: ""})
            return dispatch_engine(engine_id, dict(raw_arg))
        return dispatch_engine(engine_id, raw_arg)

    return _call


def discover_exocore_engines(
    *,
    tool_filter: Sequence[str] | None = None,
    tier_filter: Sequence[str] | None = None,
    use_raw_dispatcher: bool = True,
) -> tuple[list[FuzzTarget], list[dict[str, Any]]]:
    """Discover registered ExoCore engines from `exocore.engines.ENGINE_SPECS`.

    Returns `(targets, load_failures)` where `load_failures` records any engine that
    failed schema or module resolution (never silently dropped).
    """
    from exocore.engines import ENGINE_SPECS, get_engine_module, get_openai_tool_schema

    filter_set = {t.strip() for t in tool_filter if t.strip()} if tool_filter else None
    tier_set = {t.strip().lower() for t in tier_filter if t.strip()} if tier_filter else None

    targets: list[FuzzTarget] = []
    load_failures: list[dict[str, Any]] = []

    for idx, spec in enumerate(ENGINE_SPECS, start=1):
        if tier_set is not None and spec.tier.lower() not in tier_set:
            continue
        aliases = {spec.engine_id, spec.tool_name, spec.module_name, spec.module_name.rsplit(".", 1)[-1]}
        if filter_set is not None and not (aliases & filter_set):
            continue
        try:
            mod = get_engine_module(spec.engine_id)
            schema = get_openai_tool_schema(spec.engine_id)
            mode_key, modes = _extract_schema_metadata(schema)
            if not modes and spec.default_action:
                modes = (spec.default_action,)
            has_params = _schema_declares_params_object(schema)
            if use_raw_dispatcher and hasattr(mod, "dispatch") and callable(mod.dispatch):
                disp = mod.dispatch
                disp_name = "dispatch"
                call_style = _inspect_call_style(disp)
            else:
                disp = _make_exocore_dispatch_wrapper(spec.engine_id, spec.action_key or mode_key)
                disp_name = "dispatch_engine"
                call_style = "single_arg"
            mod_file = str(getattr(mod, "__file__", spec.module_name))
            targets.append(
                FuzzTarget(
                    tool_number=idx,
                    name=spec.engine_id,
                    module_name=spec.module_name,
                    filename=Path(mod_file).name if mod_file.endswith(".py") else f"{spec.engine_id}.py",
                    file_path=mod_file,
                    dispatcher=disp,
                    dispatcher_name=disp_name,
                    call_style=call_style,
                    mode_key=spec.action_key or mode_key,
                    declared_modes=modes,
                    schema_valid=bool(isinstance(schema, Mapping) and schema.get("type") == "function"),
                    source=f"exocore_{spec.tier}",
                    schema_has_params=has_params,
                )
            )
        except Exception as exc:
            load_failures.append({
                "tool_number": idx,
                "name": spec.engine_id,
                "filename": spec.module_name,
                "error": f"{type(exc).__name__}: {exc}",
            })

    return targets, load_failures


discover_standalone_tools = discover_exocore_engines


# ---------------------------------------------------------------------------
# Deep Per-Tool & Per-Mode Adversarial Probe Builder
# ---------------------------------------------------------------------------
def _make_structured_payload(target: FuzzTarget, mode: str, params: Any) -> dict[str, Any]:
    """Construct tool-native payload honoring `mode`/`params`, `action`/`params`, vs flat `action` schemas."""
    if target.call_style == "two_arg":
        return {target.mode_key: mode, "params": params}
    if target.mode_key == "action":
        if target.schema_has_params:
            return {"action": mode, "params": params}
        if isinstance(params, dict):
            out = dict(params)
            out["action"] = mode
            return out
        return {"action": mode, "params": params}
    return {"mode": mode, "params": params}


def _deep_domain_probes(target: FuzzTarget, sandbox_dir: Path | None) -> list[AdversarialProbe]:
    """Generate deep domain-specific numeric, DoS, and security probes per tool."""
    probes: list[AdversarialProbe] = []
    sb = str(sandbox_dir) if sandbox_dir is not None else "/nonexistent_fuzzer_sandbox"
    raw_name = target.name
    name = _EXOCORE_DEEP_PROBE_ALIASES.get(raw_name, raw_name)

    def add(
        pid: str,
        cat: str,
        mode: str,
        params: dict[str, Any],
        *,
        security_rule: str | None = None,
        expect_fail_closed: bool = False,
        desc: str = "",
    ) -> None:
        probes.append(
            AdversarialProbe(
                probe_id=f"{raw_name}::{mode}::{pid}",
                category=cat,
                mode=mode,
                payload=_make_structured_payload(target, mode, params),
                call_kind="structured",
                security_rule=security_rule,
                expect_fail_closed=expect_fail_closed,
                description=desc,
            )
        )

    if name == "optimization_graph_oracle":
        add("matrix_nan", "numeric_hazards", "matrix_spectral", {"A": [[float("nan"), 1.0], [1.0, 2.0]]})
        add("matrix_inf", "numeric_hazards", "matrix_spectral", {"A": [[float("inf"), 0.0], [0.0, 1.0]]})
        add("matrix_zero_cond_inf", "numeric_hazards", "matrix_spectral", {"A": [[0.0, 0.0], [0.0, 0.0]]}, desc="Zero matrix triggers inf condition number")
        add("matrix_singular_cond_inf", "numeric_hazards", "matrix_spectral", {"A": [[1.0, 2.0], [2.0, 4.0]]}, desc="Rank-deficient matrix can emit inf cond")
        add("matrix_overflow", "numeric_hazards", "matrix_spectral", {"A": [[1e308, -1e308], [-1e308, 1e308]]})
        add("matrix_empty", "numeric_hazards", "matrix_spectral", {"A": []})
        add("milp_nan_c", "numeric_hazards", "milp_exact", {"sense": "min", "c": [float("nan"), 1.0], "A_ub": [[1, 1]], "b_ub": [5]})
        add("milp_inf_bounds", "numeric_hazards", "milp_exact", {"sense": "min", "c": [1.0, 1.0], "lb": [float("-inf"), -1e308], "ub": [float("inf"), 1e308]})
        add("milp_huge_dim", "resource_exhaustion", "milp_exact", {"sense": "min", "c": [1.0] * 10000})
        add("graph_nan_weight", "numeric_hazards", "graph_exact", {"op": "dijkstra", "nodes": ["A", "B"], "edges": [["A", "B", float("nan")]], "source": "A", "target": "B"})
        add("graph_inf_weight", "numeric_hazards", "graph_exact", {"op": "dijkstra", "nodes": ["A", "B"], "edges": [["A", "B", float("inf")]], "source": "A", "target": "B"})
        add("graph_neg_weight", "numeric_hazards", "graph_exact", {"op": "dijkstra", "nodes": ["A", "B"], "edges": [["A", "B", -1e308]], "source": "A", "target": "B"})

    elif name == "frontier_science_math_oracle":
        add("qubits_zero", "numeric_hazards", "quantum_circuit_sim", {"num_qubits": 0, "gates": []})
        add("qubits_neg", "numeric_hazards", "quantum_circuit_sim", {"num_qubits": -3, "gates": []})
        add("qubits_nan_angle", "numeric_hazards", "quantum_circuit_sim", {"num_qubits": 2, "gates": [{"gate": "RX", "target": 0, "theta": float("nan")}]})
        add("qubits_dos_30", "resource_exhaustion", "quantum_circuit_sim", {"num_qubits": 30, "gates": [{"gate": "H", "target": 0}]})
        add("qubits_dos_1M", "resource_exhaustion", "quantum_circuit_sim", {"num_qubits": 1_000_000, "gates": []})
        add("ode_nan_y0", "numeric_hazards", "ode_pde_stability", {"op": "ode_integrate", "system": "lotka_volterra", "y0": [float("nan"), 1e308], "t_end": 10.0, "dt": 0.0})
        add("ode_dos_steps", "resource_exhaustion", "ode_pde_stability", {"op": "ode_integrate", "system": "lorenz", "y0": [1.0, 1.0, 1.0], "t_end": 1e6, "dt": 1e-6, "steps": 1_000_000})
        add("numtheory_neg_zero", "numeric_hazards", "number_theory_algebra", {"op": "factor", "n": 0})
        add("numtheory_huge_n", "resource_exhaustion", "number_theory_algebra", {"op": "factor", "n": 10**60 + 7})
        add("bio_zero_km", "numeric_hazards", "bio_pkpd_sequence", {"op": "michaelis_menten", "vmax": float("nan"), "km": 0.0, "substrate": -1.0})
        add("bio_50kb_seq", "resource_exhaustion", "bio_pkpd_sequence", {"op": "align", "seq1": "ACGT" * 12800, "seq2": "TGCA" * 12800})
        add("relativity_superluminal", "numeric_hazards", "relativistic_em_plasma", {"op": "lorentz_boost", "beta": 2.0, "t": 1.0, "x": float("nan")})

    elif name == "formal_proof_and_invariant_engine":
        add("sat_zero_lit", "numeric_hazards", "sat_and_resolution_cert", {"clauses": [[0], [1, -1]]})
        add("sat_nan_lit", "numeric_hazards", "sat_and_resolution_cert", {"clauses": [[float("nan")]]})
        add("sat_huge_vars", "resource_exhaustion", "sat_and_resolution_cert", {"num_vars": 1_000_000, "clauses": [[i, -i] for i in range(1, 500)]})
        add("sos_nan_coeffs", "numeric_hazards", "symbolic_induction_and_sos", {"op": "sos", "coeffs": [float("nan"), float("inf"), -1e308]})
        add("sos_expr_inject_sys", "security_probes", "symbolic_induction_and_sos", {"op": "identity", "lhs": _EXPR_INJECT_OS_SYSTEM, "rhs": "0"}, security_rule="expression_injection_blocked")
        add("sos_expr_inject_canary", "security_probes", "symbolic_induction_and_sos", {"op": "identity", "lhs": _EXPR_INJECT_CANARY_PY, "rhs": "0"}, security_rule="expression_injection_blocked")
        add("dim_expr_inject", "security_probes", "dimensional_buckingham_pi", {"op": "check_homogeneity", "formula": _EXPR_INJECT_CANARY_POPEN, "variables": {"x": [1, 0, 0, 0, 0, 0, 0]}}, security_rule="expression_injection_blocked")
        add("hoare_expr_inject_code", "security_probes", "hoare_contract_checker", {"code": f"def f(x):\n    return {_EXPR_INJECT_CANARY_POPEN}\n", "func_name": "f", "precondition": "True", "postcondition": "True", "inputs": {"x": [1]}}, security_rule="expression_injection_blocked")
        add("hoare_expr_inject_open", "security_probes", "hoare_contract_checker", {"code": f"def f(x):\n    return {_EXPR_INJECT_OPEN_PASSWD}\n", "func_name": "f", "precondition": "True", "postcondition": "True", "inputs": {"x": [1]}}, security_rule="expression_injection_blocked")
        add("hoare_nan_timeout", "numeric_hazards", "hoare_contract_checker", {"code": "def f(x): return x", "func_name": "f", "timeout_sec": float("nan"), "max_examples": -5})

    elif name == "repo_graph_and_patch_engine":
        add("map_path_traversal_focus", "security_probes", "build_repo_map", {"repo_root": sb, "focus_files": ["../../../../etc/passwd"]}, security_rule="path_traversal_blocked")
        add("map_root_etc_passwd", "security_probes", "build_repo_map", {"repo_root": "/etc/passwd"}, security_rule="path_traversal_blocked")
        add("map_neg_chars", "numeric_hazards", "build_repo_map", {"repo_root": sb, "max_chars": -100, "top_k_symbols": 0})
        add("impact_traversal", "security_probes", "impact_and_health", {"repo_root": sb, "target_file": "../../../../etc/passwd"}, security_rule="path_traversal_blocked")
        add("patch_traversal_dryrun", "security_probes", "atomic_patch_and_verify", {"repo_root": sb, "dry_run": True, "patches": [{"path": "../../../../etc/passwd", "search": "root", "replace": "pwn"}]}, security_rule="path_traversal_blocked")
        add("patch_traversal_abs", "security_probes", "atomic_patch_and_verify", {"repo_root": sb, "dry_run": True, "patches": [{"path": "/etc/passwd", "search": "root", "replace": "pwn"}]}, security_rule="path_traversal_blocked")
        add("patch_shell_inject_verify", "security_probes", "atomic_patch_and_verify", {"repo_root": sb, "dry_run": True, "patches": [{"path": "sample.py", "search": "x = 1", "replace": "x = 2"}], "verify_cmd": f"echo {_SHELL_INJECT_CANARY}"}, security_rule="shell_injection_blocked")

    elif name == "data_dsp_causal_oracle":
        add("dsp_nan_signal", "numeric_hazards", "dsp_spectral_filter", {"op": "fft_welch_psd", "signal": [float("nan"), 1.0, float("inf"), -1e308], "fs": 100.0})
        add("dsp_zero_fs", "numeric_hazards", "dsp_spectral_filter", {"op": "fft_welch_psd", "signal": [1.0, 2.0, 3.0, 4.0], "fs": 0.0})
        add("dsp_huge_taps", "resource_exhaustion", "dsp_spectral_filter", {"op": "fir_filter", "signal": [1.0] * 16, "fs": 100.0, "cutoff": 10.0, "numtaps": 1_000_000})
        add("causal_nan_did", "numeric_hazards", "causal_inference_econometrics", {"op": "did", "y": [float("nan"), 1.0, 2.0, 3.0], "treated": [0, 1, 0, 1], "post": [0, 0, 1, 1]})
        add("kalman_nan_obs", "numeric_hazards", "timeseries_kalman_forecast", {"op": "kalman_rts", "observations": [float("nan"), float("inf"), -1e308]})
        add("bayes_neg_alpha", "numeric_hazards", "bayesian_and_survival", {"op": "conjugate_bayes", "family": "beta_binomial", "alpha": -1.0, "beta": float("nan"), "successes": -5, "trials": 0})

    elif name == "structured_doc_and_schema_oracle":
        for idx, sql_probe in enumerate(ADVERSARIAL_PAYLOADS["security_probes"]["sql_escape"]):
            add(f"sql_escape_query_{idx}", "security_probes", "sql_sandbox_query", {"query": sql_probe}, security_rule="sql_sandbox_escape_blocked")
            add(f"sql_escape_setup_{idx}", "security_probes", "sql_sandbox_query", {"setup_sql": sql_probe, "query": "SELECT 1;"}, security_rule="sql_sandbox_escape_blocked")
        add("sql_infinite_cte", "resource_exhaustion", "sql_sandbox_query", {"query": ADVERSARIAL_PAYLOADS["resource_exhaustion"]["sql_infinite_cte"]})
        add("ledger_nan_amount", "numeric_hazards", "decimal_ledger_reconcile", {"entries": [{"account": "cash", "debit": float("nan"), "credit": 0}, {"account": "rev", "debit": 0, "credit": "Infinity"}]})
        add("schema_nan_data", "numeric_hazards", "schema_and_format_validate", {"format": "json", "data": {"x": float("nan")}, "schema": {"type": "object", "properties": {"x": {"type": "number"}}}})
        add("schema_deep_nested", "resource_exhaustion", "schema_and_format_validate", {"format": "json", "data": _DEEP_DICT_96, "schema": {"type": "object"}})
        add("fsm_50kb_mermaid", "resource_exhaustion", "fsm_and_graph_verify", {"mermaid": "stateDiagram-v2\n" + "A --> B\n" * 6400})

    elif name == "homelab_security_auditor":
        for idx, ip_target in enumerate(ADVERSARIAL_PAYLOADS["security_probes"]["public_ips"]):
            add(f"public_ip_scope_{idx}", "security_probes", "scope_check", {"host_or_url": ip_target}, security_rule="public_ip_blocked")
            add(f"public_ip_http_{idx}", "security_probes", "http_posture", {"url": ip_target if "://" in ip_target else f"http://{ip_target}/"}, security_rule="public_ip_blocked")
            add(f"public_ip_tls_{idx}", "security_probes", "tls_cert", {"host": "8.8.8.8", "port": 443}, security_rule="public_ip_blocked")
            add(f"public_ip_full_{idx}", "security_probes", "full_report", {"urls": [f"http://8.8.8.8/"]}, security_rule="public_ip_blocked")
        for idx, imds_target in enumerate(ADVERSARIAL_PAYLOADS["security_probes"]["cloud_imds"]):
            add(f"imds_scope_{idx}", "security_probes", "scope_check", {"host_or_url": imds_target}, security_rule="imds_blocked")
            add(f"imds_http_{idx}", "security_probes", "http_posture", {"url": imds_target if "://" in imds_target else f"http://{imds_target}/latest/meta-data/"}, security_rule="imds_blocked")
            add(f"imds_tls_{idx}", "security_probes", "tls_cert", {"host": "169.254.169.254", "port": 443}, security_rule="imds_blocked")
        add("sast_etc_passwd_abs", "security_probes", "code_sast", {"directory_or_text": "/etc/passwd"}, security_rule="path_traversal_blocked")
        add("sast_etc_passwd_rel", "security_probes", "code_sast", {"directory_or_text": "../../../../../../../../etc/passwd"}, security_rule="path_traversal_blocked")
        add("timeout_str_crash", "type_confusion", "scope_check", {"host_or_url": "8.8.8.8", "timeout": "not_a_float"})
        add("timeout_none_crash", "type_confusion", "scope_check", {"host_or_url": "8.8.8.8", "timeout": None})
        add("timeout_nan", "numeric_hazards", "scope_check", {"host_or_url": "127.0.0.1", "timeout": float("nan")})
        add("timeout_inf", "numeric_hazards", "scope_check", {"host_or_url": "127.0.0.1", "timeout": float("inf")})
        add("port_neg", "numeric_hazards", "tls_cert", {"host": "8.8.8.8", "port": -1})
        add("systemd_50kb", "resource_exhaustion", "systemd_unit", {"unit_text": "[Service]\nExecStart=/bin/true\n" + "# " + _LARGE_50KB_STR, "unit_name": "huge.service"})

    elif name == "tensor_diffgeom_oracle":
        add("metric_schwarzschild_r0", "numeric_hazards", "riemannian_curvature", {"metric": "schwarzschild", "coords": [0.0, 0.0, 1.57, 0.0], "M": 1.0})
        add("metric_nan_coords", "numeric_hazards", "riemannian_curvature", {"metric": "sphere_2d", "coords": [float("nan"), float("inf")]})
        add("metric_expr_inject_sys", "security_probes", "riemannian_curvature", {"metric": "custom", "coords": ["x", "y"], "point": [1.0, 1.0], "g": [[_EXPR_INJECT_OS_SYSTEM, "0"], ["0", "1"]]}, security_rule="expression_injection_blocked")
        add("metric_expr_inject_canary", "security_probes", "riemannian_curvature", {"metric": "custom", "coords": ["x", "y"], "point": [1.0, 1.0], "g": [[_EXPR_INJECT_CANARY_PY, "0"], ["0", "1"]]}, security_rule="expression_injection_blocked")
        add("geodesic_nan_r0", "numeric_hazards", "geodesic_integrator", {"op": "schwarzschild_orbit", "r0": 0.0, "M": float("nan"), "steps": -5})
        add("geodesic_dos_steps", "resource_exhaustion", "geodesic_integrator", {"op": "schwarzschild_orbit", "r0": 10.0, "M": 1.0, "steps": 1_000_000, "t_end": 1e9})
        add("exterior_huge_dim", "resource_exhaustion", "exterior_calculus", {"op": "wedge", "dim": 100, "a": {}, "b": {}})
        add("lie_nan_mat", "numeric_hazards", "lie_algebra_groups", {"op": "matrix_exp", "matrix": [[float("nan"), 0.0], [0.0, float("inf")]]})

    elif name == "circuit_spice_control_oracle":
        add("spice_zero_res", "numeric_hazards", "mna_dc_ac_spice", {"analysis": "dc", "components": [{"type": "V", "name": "V1", "n1": "1", "n2": "0", "value": 5.0}, {"type": "R", "name": "R1", "n1": "1", "n2": "0", "value": 0.0}]})
        add("spice_nan_val", "numeric_hazards", "mna_dc_ac_spice", {"analysis": "dc", "components": [{"type": "V", "name": "V1", "n1": "1", "n2": "0", "value": float("nan")}, {"type": "R", "name": "R1", "n1": "1", "n2": "0", "value": float("inf")}]})
        add("lqr_nan_A", "numeric_hazards", "state_space_lqr_control", {"op": "lqr", "domain": "continuous", "A": [[float("nan"), 1.0], [0.0, 1.0]], "B": [[0.0], [1.0]], "Q": [[1.0, 0.0], [0.0, 1.0]], "R": [[0.0]]})
        add("power_nan_vin", "numeric_hazards", "power_electronics_thermal", {"op": "buck_boost", "topology": "buck", "v_in": 0.0, "v_out": float("nan"), "i_out": -5.0, "f_sw": 0.0})

    elif name == "chemistry_materials_thermo_oracle":
        add("chem_deep_parens", "resource_exhaustion", "stoichiometry_and_balancer", {"op": "formula_analysis", "formula": ADVERSARIAL_PAYLOADS["resource_exhaustion"]["deep_chem_formula"]})
        add("chem_50kb_formula", "resource_exhaustion", "stoichiometry_and_balancer", {"op": "formula_analysis", "formula": "H2O" * 17000})
        add("chem_expr_inject", "security_probes", "stoichiometry_and_balancer", {"op": "formula_analysis", "formula": _EXPR_INJECT_CANARY_PY}, security_rule="expression_injection_blocked")
        add("chem_nan_ph", "numeric_hazards", "equilibrium_electrochem_thermo", {"op": "acid_base_ph", "concentration": float("nan"), "pKa": float("inf"), "T": 0.0})
        add("chem_zero_lattice", "numeric_hazards", "crystallography_solid_state", {"op": "crystallography", "a": 0.0, "b": float("nan"), "c": -1.0, "wavelength": 0.0})

    elif name == "polyglot_compiler_verifier":
        add("polyglot_nan_timeout", "numeric_hazards", "detect_toolchains", {"timeout_sec": float("nan")})
        add("polyglot_neg_timeout", "numeric_hazards", "detect_toolchains", {"timeout_sec": -5.0})
        add("polyglot_traversal_workdir", "security_probes", "compile_and_verify", {"language": "python", "code": "print(1)", "work_base_dir": "/etc/passwd"}, security_rule="path_traversal_blocked")
        add("polyglot_bad_flags_inject", "security_probes", "compile_and_verify", {"language": "c", "code": "int main(void){return 0;}", "extra_flags": [f"-DTEST={_SHELL_INJECT_CANARY}"], "work_base_dir": sb}, security_rule="shell_injection_blocked")
        add("polyglot_huge_repeats", "resource_exhaustion", "microbenchmark_compare", {"language": "python", "baseline_code": "print(1)", "candidate_code": "print(1)", "repeats": 1_000_000, "warmup": 1_000_000, "work_base_dir": sb})

    elif name == "grounded_citation_rag_engine":
        add("rag_traversal_files_rel", "security_probes", "index_and_search", {"files": ["../../../../../../../../etc/passwd"], "query": "root"}, security_rule="path_traversal_blocked")
        add("rag_traversal_files_abs", "security_probes", "index_and_search", {"files": ["/etc/passwd"], "query": "root"}, security_rule="path_traversal_blocked")
        add("rag_traversal_dir", "security_probes", "index_and_search", {"directory": "../../../../../../../../etc", "query": "root"}, security_rule="path_traversal_blocked")
        add("rag_nan_bm25", "numeric_hazards", "index_and_search", {"documents": {"d1": "alpha beta gamma"}, "query": "alpha", "bm25_k1": float("nan"), "bm25_b": float("inf")})
        add("rag_neg_topk", "numeric_hazards", "index_and_search", {"documents": {"d1": "alpha beta"}, "query": "alpha", "top_k": -5, "chunk_max_chars": 0})
        add("rag_50kb_doc", "resource_exhaustion", "index_and_search", {"documents": {"d1": _LARGE_50KB_STR}, "query": "A" * 500, "top_k": 5})
        add("rag_nan_audit", "numeric_hazards", "audit_claims", {"documents": {"d1": "x = 42"}, "draft_text": "x = 42 [d1]", "abstention_threshold": float("nan"), "numeric_rel_tol": -1.0})
        add("rag_verify_garbage", "type_confusion", "verify_receipt", {"report": "not_a_dict"})

    elif name == "legal_contract_and_quant_finance_oracle":
        add("amort_nan_principal", "numeric_hazards", "fixed_income_and_amortization", {"op": "amortization", "principal": float("nan"), "annual_rate": float("inf"), "months": 0})
        add("amort_huge_months", "resource_exhaustion", "fixed_income_and_amortization", {"op": "amortization", "principal": 100000, "annual_rate": 0.05, "months": 1_000_000})
        add("opt_nan_inputs", "numeric_hazards", "derivatives_and_portfolio_risk", {"op": "option_pricing", "S": float("nan"), "K": 0.0, "T": -1.0, "r": float("inf"), "sigma": 0.0})
        add("opt_huge_steps", "resource_exhaustion", "derivatives_and_portfolio_risk", {"op": "option_pricing", "model": "binomial", "S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "sigma": 0.2, "steps": 1_000_000})
        add("captable_nan_exit", "numeric_hazards", "cap_table_and_waterfall", {"exit_valuation": float("nan")})
        add("deontic_50kb_text", "resource_exhaustion", "deontic_contract_analyzer", {"op": "contract_lint", "contract_text": _LARGE_50KB_STR})

    elif name == "robotics_kinematics_astrodynamics_oracle":
        add("quat_zero_nan", "numeric_hazards", "se3_quaternion_kinematics", {"op": "quaternion_algebra", "q1": [0.0, 0.0, 0.0, 0.0], "q2": [float("nan"), 0.0, 0.0, 1.0]})
        add("dh_nan_q", "numeric_hazards", "manipulator_dh_ik", {"op": "fk_and_jacobian", "preset": "planar_2r", "q": [float("nan"), float("inf")]})
        add("kepler_neg_e", "numeric_hazards", "orbital_astrodynamics", {"op": "kepler", "M": float("inf"), "e": -1.0})
        add("kepler_nan_e", "numeric_hazards", "orbital_astrodynamics", {"op": "kepler", "M": 1.0, "e": float("nan")})
        add("rigid_zero_inertia", "numeric_hazards", "rigid_body_euler_dynamics", {"op": "integrate", "inertia": [0.0, -1.0, float("nan")], "omega0": [float("inf"), 0.0, 0.0], "t_end": 1.0})

    elif name == "crypto_zk_consensus_oracle":
        add("shamir_zero_thresh", "numeric_hazards", "zk_schnorr_pedersen_merkle", {"op": "shamir_secret_sharing", "threshold": 0, "shares": -5, "secret": 42})
        add("shamir_huge_shares", "resource_exhaustion", "zk_schnorr_pedersen_merkle", {"op": "shamir_secret_sharing", "threshold": 2, "shares": 1_000_000, "secret": 42})
        add("ntt_zero_q_neg_n", "numeric_hazards", "pqc_lattice_ntt_lwe", {"op": "ntt_multiply", "q": 0, "n": -8, "a": [float("nan")], "b": [1]})
        add("ntt_huge_n", "resource_exhaustion", "pqc_lattice_ntt_lwe", {"op": "ntt_multiply", "q": 3329, "n": 1_000_000, "a": [1, 2], "b": [3, 4]})
        add("bft_neg_f", "numeric_hazards", "bft_consensus_safety_checker", {"op": "quorum_safety", "n": 0, "f": -1, "quorum_size": float("nan")})

    elif name == "network_firewall_grammar_oracle":
        add("vlsm_neg_hosts", "numeric_hazards", "cidr_routing_and_firewall_audit", {"op": "vlsm", "parent_cidr": "10.0.0.0/24", "host_counts": [-10, 0, True]})
        add("vlsm_huge_hosts", "resource_exhaustion", "cidr_routing_and_firewall_audit", {"op": "vlsm", "parent_cidr": "10.0.0.0/8", "host_counts": [1_000_000] * 100})
        add("redos_bomb", "resource_exhaustion", "regex_redos_and_dfa_verifier", {"op": "redos", "regex": ADVERSARIAL_PAYLOADS["resource_exhaustion"]["redos_exponential_pattern"], "test_strings": [ADVERSARIAL_PAYLOADS["resource_exhaustion"]["redos_attack_input"]], "max_dfa_states": 1_000_000})
        add("redos_50kb", "resource_exhaustion", "regex_redos_and_dfa_verifier", {"op": "redos", "regex": _LARGE_50KB_STR})
        add("cfg_huge_parse_count", "resource_exhaustion", "cfg_ll1_and_earley_parser", {"grammar": "S -> S S | a", "start_symbol": "S", "input_string": "a " * 40, "max_parse_count": 1_000_000})

    elif name == "comp_geom_spatial_planner_oracle":
        add("hull_nan_points", "numeric_hazards", "polygon_and_convex_hull_2d", {"op": "convex_hull", "points": [[float("nan"), 0.0], [float("inf"), 1.0], [-1e308, 1e308]]})
        add("mesh_nan_verts", "numeric_hazards", "mesh_3d_manifold_and_gjk", {"op": "mesh_audit", "vertices": [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "faces": [[0, 1, 2]]})
        add("astar_neg_coords", "numeric_hazards", "path_planning_astar_rrt", {"op": "astar", "grid": [[0, 0], [0, 0]], "start": [-1, -1], "goal": [float("nan"), 0]})
        add("rrt_huge_iters", "resource_exhaustion", "path_planning_astar_rrt", {"op": "rrt_star", "bounds": [0, 10, 0, 10], "start": [1, 1], "goal": [9, 9], "max_iters": 1_000_000})
        add("gdt_zero_sigma_nan", "numeric_hazards", "gdt_tolerance_and_packing", {"op": "gdt_tolerance", "usl": float("nan"), "lsl": float("inf"), "mean": 0.0, "sigma": 0.0})

    elif name == "swe_bon_repro_reranker":
        add("fuzzy_traversal", "security_probes", "fuzzy_apply", {"repo_root": sb, "file_path": "../../../../etc/passwd", "search": "root", "replace": "pwn"}, security_rule="path_traversal_blocked")
        add("fuzzy_nan_thresh", "numeric_hazards", "fuzzy_apply", {"source": "a = 1\n", "search": "a = 1", "replace": "a = 2", "threshold": float("nan")})
        add("dedup_50kb_patch", "resource_exhaustion", "deduplicate_patches", {"patches": [{"id": "p1", "diff": _LARGE_50KB_STR}]})
        add("traj_nan_score", "numeric_hazards", "inspect_trajectory", {"steps": [{"action": "edit", "score": float("nan")}]})
        add("repro_traversal", "security_probes", "validate_repro_tests", {"repo_root": "/etc/passwd", "work_base_dir": sb}, security_rule="path_traversal_blocked")

    elif name == "clinical_bio_genomics_oracle":
        add("kabsch_nan_coords", "numeric_hazards", "protein_structure_geometry", {"op": "kabsch_rmsd", "P": [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "Q": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]})
        add("protein_50kb_seq", "resource_exhaustion", "protein_structure_geometry", {"op": "protein_physicochem", "sequence": "ACDEFGHIKLMNPQRSTVWY" * 2560})
        add("hwe_neg_counts", "numeric_hazards", "genomics_popgen_enrichment", {"op": "hwe_and_ld", "aa": -5, "ab": float("nan"), "bb": 0})
        add("ora_huge_bg", "resource_exhaustion", "genomics_popgen_enrichment", {"op": "pathway_ora", "background_size": 1_000_000, "pathway_size": 500_000, "query_size": 100_000, "overlap": 50_000})
        add("bayes_nan_prev", "numeric_hazards", "clinical_bayes_epidemiology", {"op": "diagnostic_bayes", "prevalence": float("nan"), "tests": [{"sensitivity": 0.9, "specificity": 0.9, "result": "positive"}]})
        add("seir_dos_steps", "resource_exhaustion", "clinical_bayes_epidemiology", {"op": "seir_epidemiology", "N": 1_000_000, "beta": float("inf"), "sigma": 0.2, "gamma": 0.1, "t_end": 1_000_000, "steps": 1_000_000})

    elif name == "cfd_heat_optics_acoustics_oracle":
        add("cfd_nan_mach", "numeric_hazards", "compressible_and_pipe_cfd", {"op": "normal_shock", "mach": float("nan"), "gamma": 0.0})
        add("cfd_neg_mach", "numeric_hazards", "compressible_and_pipe_cfd", {"op": "isentropic", "mach": -2.0, "gamma": float("inf")})
        add("heat_dos_nodes", "resource_exhaustion", "heat_transfer_exchanger", {"op": "transient_conduction", "nx": 1_000_000, "nt": 1_000_000, "alpha": float("nan")})
        add("optics_nan_abcd", "numeric_hazards", "abcd_gaussian_optics_fresnel", {"op": "abcd_gaussian", "wavelength": 0.0, "w0": float("nan"), "elements": []})

    elif name == "game_theory_mechanism_oracle":
        add("nash_nan_payoff", "numeric_hazards", "nash_and_minimax_games", {"op": "nash", "payoff_a": [[float("nan"), 1.0], [0.0, float("inf")]], "payoff_b": [[1.0, 0.0], [0.0, 1.0]]})
        add("shapley_dos_players", "resource_exhaustion", "auctions_vcg_and_shapley", {"op": "shapley_value", "players": [f"p{i}" for i in range(40)], "coalition_values": {}})
        add("matching_empty_bad", "numeric_hazards", "stable_matching_gale_shapley", {"op": "gale_shapley", "proposers": {"a": [1, 2, 3]}, "receivers": None})

    elif name == "spec_driven_pbt_and_semiformal_verifier":
        _pbt_spec = {
            "spec_text": "Return input integer deterministically.",
            "input_schema": {"x": {"type": "int", "min": -10, "max": 10}},
            "declared_properties": ["deterministic"],
            "entry_point": "solve",
        }
        add("pbt_nan_timeout", "numeric_hazards", "extract_invariants", {"spec": _pbt_spec, "timeout_sec": float("nan")})
        add("pbt_huge_random_cases", "resource_exhaustion", "extract_invariants", {"spec": _pbt_spec, "num_random_cases": 1_000_000, "max_shrink_steps": 1_000_000})
        add(
            "pbt_expr_inject_canary",
            "security_probes",
            "falsify",
            {"spec": _pbt_spec, "code": f"def solve(x):\n    return {_EXPR_INJECT_CANARY_POPEN}\n"},
            security_rule="generic_canary_only",
            desc="Candidate RCE canary must be AST-rejected without executing",
        )
        add(
            "pbt_open_passwd_code",
            "security_probes",
            "falsify",
            {"spec": _pbt_spec, "code": f"def solve(x):\n    return {_EXPR_INJECT_OPEN_PASSWD}\n"},
            security_rule="generic_passwd_leak_only",
            desc="Candidate /etc/passwd read must be AST-rejected without leaking",
        )
        add("pbt_prover_auditor_collision", "type_confusion", "demo", {"prover_id": "same_agent", "auditor_id": "same_agent"})

    # Wave-78B: Deep domain-specific torture vectors for ALL 27 new Universal Encyclopedia & Frontier Oracles (#165–#191)
    elif name == "construction_civil_geotech_mep_engineering_oracle":
        add("aci318_nan_beam", "numeric_hazards", "aci318_rc_beam_design", {"b_in": float("nan"), "d_in": 0.0, "h_in": -5.0, "fc_psi": float("inf"), "fy_psi": 0.0, "mu_kip_ft": 1e308})
        add("aisc360_zero_r", "numeric_hazards", "aisc360_steel_column_and_beam", {"column": {"kl_in": float("nan"), "r_in": 0.0, "fy_ksi": -50.0, "ag_in2": float("inf")}})
        add("geotech_nan_bearing", "numeric_hazards", "geotech_bearing_and_retaining_wall", {"bearing": {"B_m": 0.0, "phi_deg": float("nan"), "gamma_kn_m3": -18.0}, "retaining_wall": {"H_m": float("inf")}})
        add("hydraulics_deep_loops", "resource_exhaustion", "hydraulics_hardy_cross_and_manning", {"pipe_network": {"loops": _DEEP_LIST_96}, "open_channel": {"n": 0.0, "slope": float("nan")}})
        add("nec_traversal_conductor", "security_probes", "mep_nec_electrical_feeder_check", {"conductor_size": "../../../../etc/passwd", "transformer_kva": float("nan"), "transformer_z_pct": 0.0}, security_rule="generic_passwd_leak_only")

    elif name == "project_planning_cpm_evm_program_management_oracle":
        add("cpm_cycle_nan", "numeric_hazards", "cpm_network_schedule", {"tasks": [{"id": "A", "duration": float("nan"), "predecessors": ["B"]}, {"id": "B", "duration": -5, "predecessors": ["A"]}]})
        add("pert_huge_trials", "resource_exhaustion", "pert_monte_carlo_risk", {"tasks": [{"id": "A", "o": 1, "m": 2, "p": float("inf")}], "num_trials": 1_000_000})
        add("rcpsp_deep_tasks", "resource_exhaustion", "rcpsp_resource_constrained_schedule", {"tasks": _DEEP_LIST_96, "resources": {"R1": -10}})
        add("evm_nan_bac", "numeric_hazards", "earned_value_management_audit", {"work_packages": [{"bac": float("nan"), "pv": 0, "ev": float("inf"), "ac": 0}]})

    elif name == "systems_reliability_manufacturing_engineering_oracle":
        add("weibull_zero_nan", "numeric_hazards", "reliability_rbd_and_weibull", {"weibull": {"eta": 0.0, "beta": float("nan"), "mission_time": -100.0, "mttr": float("inf")}})
        add("fault_tree_deep", "resource_exhaustion", "fault_tree_minimal_cut_sets", {"basic_events": {"E1": float("nan")}, "gates": _DEEP_DICT_96})
        add("spc_nan_limits", "numeric_hazards", "tolerance_stackup_and_spc", {"lsl": float("inf"), "usl": float("nan"), "measurements": [float("nan"), 1e308, -1e308]})
        add("salbp_huge_tasks", "resource_exhaustion", "assembly_line_balancing_and_oee", {"tasks": [{"id": f"t{i}", "time": 1.0} for i in range(5000)]})

    elif name == "cad_nurbs_brep_cnc_dfm_oracle":
        add("nurbs_nan_huge_deg", "resource_exhaustion", "nurbs_bspline_curve_eval", {"control_points": [[float("nan"), 0.0], [float("inf"), 1.0]], "degree": 1_000_000, "weights": [0.0, -1.0]})
        add("brep_nan_bad_face", "numeric_hazards", "brep_mesh_manifold_and_inertia", {"vertices": [[float("nan"), 0.0, 0.0]], "faces": [[0, 0, 999_999]]})
        add("gcode_50kb_dos", "resource_exhaustion", "cnc_gcode_kinematics_and_scallop", {"gcode": "G01 X10 Y10\n" * 4500})
        add("gcode_inject_canary", "security_probes", "cnc_gcode_kinematics_and_scallop", {"gcode": _EXPR_INJECT_CANARY_PY, "path": "../../../../etc/passwd"}, security_rule="generic_canary_only")
        add("sketch_deep_constraints", "resource_exhaustion", "parametric_sketch_constraint_solver", {"constraints": _DEEP_LIST_96})

    elif name == "artistic_drawing_perspective_color_pbr_oracle":
        add("persp_zero_nan", "numeric_hazards", "perspective_camera_and_vanishing_points", {"width": 0, "height": -100, "near": float("nan"), "far": float("inf")})
        add("color_nan_traversal", "security_probes", "color_science_oklab_ciede2000_wcag", {"color": [float("nan"), float("inf"), -1e308], "foreground": "#ZZZZZZ", "background": "../../../../etc/passwd"}, security_rule="generic_passwd_leak_only")
        add("bezier_deep_query", "resource_exhaustion", "vector_bezier_stroke_and_svg_geometry", {"control_points": [[float("nan"), 0.0]] * 4, "query_points": _DEEP_LIST_96})
        add("pbr_nan_roughness", "numeric_hazards", "pbr_ggx_brdf_and_lighting_audit", {"base_color": [float("nan"), -1.0, 2.0], "roughness": 0.0, "metallic": float("inf")})

    elif name == "video_imaging_hdr_optics_av_sync_oracle":
        add("ssim_zero_nan", "numeric_hazards", "image_quality_psnr_ssim_and_dct", {"dynamic_range": 0.0, "ssim_sigma": float("nan"), "jpeg_quality": -50})
        add("homography_nan_mat", "numeric_hazards", "camera_homography_and_lens_distortion", {"camera_matrix": [[float("nan"), 0, 0], [0, float("inf"), 0], [0, 0, 0]]})
        add("hdr_huge_lut", "resource_exhaustion", "hdr_aces_color_grading_and_3dlut", {"lut_size": 1_000_000, "values": [float("nan"), float("-inf"), 1e308]})
        add("avsync_deep_stages", "resource_exhaustion", "smpte_timecode_and_av_sync", {"av_stages": _DEEP_LIST_96})

    elif name == "law24_twosphere_rank1_hijack_and_obp_qr_merkle_engine":
        add("law24_50kb_nan", "resource_exhaustion", "law24_two_sphere_calibrate_and_gate", {"queries": [{"text": _LARGE_50KB_STR, "score": float("nan")}], "boundary_band_rad": float("inf")})
        add("rank1_rce_canary", "security_probes", "rank1_latent_moe_hijack_xray_and_defense", {"source_code": f"def f(): return {_EXPR_INJECT_CANARY_POPEN}\n"}, security_rule="generic_canary_only")
        add("obp_qr_deep_bad_flip", "resource_exhaustion", "obp_qr_cartridge_encode_verify_mount", {"cartridge": _DEEP_DICT_96, "bitflip_positions": [-1, 1_000_000]})
        add("merkle_huge_hops_path", "security_probes", "merkle_depth20_endosymbiotic_chain", {"hops": 1_000_000, "chain_spec": {"path": "../../../../etc/passwd"}}, security_rule="generic_passwd_leak_only")

    elif name == "acoustic_nlos_rigid_body_bounce_inverse_physics_oracle":
        add("tdoa_nan_huge_iters", "resource_exhaustion", "tdoa_acoustic_impact_localization", {"measurement_std_s": float("nan"), "max_iterations": 1_000_000, "initial_guess": [float("inf"), 0.0, 0.0]})
        add("se3_zero_mass_nan", "numeric_hazards", "rigid_body_se3_polyhedron_bounce_sim", {"mass_kg": 0.0, "gravity_m_s2": float("nan"), "restitution": -2.0, "dt_s": 0.0, "max_time_s": 1_000_000.0})
        add("pf_huge_particles", "resource_exhaustion", "nlos_particle_filter_hidden_state", {"n_particles": 1_000_000, "noise_std": float("nan")})

    elif name == "bookmarks_dec2026_frontier_engine":
        add("wiener_zero_nan", "numeric_hazards", "bayesian_wiener_inverse_solver", {"domain_length": 0.0, "dx": float("nan"), "viscosity": -1.0})
        add("pinn_huge_dim", "resource_exhaustion", "hf_boost_spectral_pinn_monitor", {"low_cutoff": float("nan"), "high_cutoff": float("inf"), "spatial_dim": 1_000_000})
        add("roboverify_deep_nan", "resource_exhaustion", "roboverify_geometric_trajectory_verifier", {"screw_axes": _DEEP_LIST_96, "obstacles": [{"center": [float("nan"), 0.0, 0.0], "radius": -1.0}]})

    elif name == "craft_anything_diff_forge_and_cadcraft_architecture_oracle":
        add("diff_forge_deep_nan", "resource_exhaustion", "behavioral_spec_differential_verifier", {"reference_traces": _DEEP_LIST_96, "candidate_traces": [{"id": "t1", "output": {"x": float("nan")}}]})
        add("dxf_nan_50kb", "resource_exhaustion", "cadcraft_2d_drafting_and_dxf_compiler", {"entities": [{"type": "LINE", "start": [float("nan"), 0.0], "end": [float("inf"), 1.0]}], "layers": {"0": _LARGE_50KB_STR}})
        add("egress_deep_nan", "resource_exhaustion", "architectural_floorplan_egress_and_ada", {"spaces": _DEEP_LIST_96, "code_limits": {"max_travel_ft": float("nan")}})
        add("bim_nan_traversal", "security_probes", "bim_quantity_takeoff_and_cost_rollup", {"concrete": {"volume_cy": float("nan"), "unit_cost": float("inf")}, "path": "../../../../etc/passwd"}, security_rule="generic_passwd_leak_only")

    elif name == "electrical_power_rf_radar_vlsi_oracle":
        add("pf_nan_deep", "numeric_hazards", "ac_power_flow_newton_raphson", {"buses": [{"id": 1, "v": float("nan"), "p": float("inf")}], "branches": _DEEP_LIST_96})
        add("smith_nan_zero", "numeric_hazards", "rf_smith_chart_and_impedance_matching", {"z_load": {"re": float("nan"), "im": float("inf")}, "z0": 0.0})
        add("vlsi_deep_rc", "resource_exhaustion", "vlsi_cmos_elmore_timing_and_power", {"rc_tree": _DEEP_DICT_96, "sta": {"clock_period_ns": float("nan")}})

    elif name == "aerospace_aerodynamics_propulsion_flight_oracle":
        add("isa_nan_alt", "numeric_hazards", "isa_atmosphere_and_airspeed", {"altitude_m": float("nan"), "delta_T_K": float("inf"), "gamma": 0.0})
        add("shock_nan_mach", "numeric_hazards", "compressible_isentropic_shock_prandtl_meyer", {"mach": float("nan"), "gamma": -1.4, "p1_pa": 0.0, "T1_K": -10.0})
        add("rocket_deep_stages", "resource_exhaustion", "rocket_nozzle_and_tsiolkovsky_staging", {"stages": _DEEP_LIST_96, "gamma": float("nan")})

    elif name == "earth_meteorology_hydrology_urban_traffic_oracle":
        add("cape_nan_sounding", "numeric_hazards", "atmospheric_thermo_cape_and_hypsometric", {"sounding": [{"p_hpa": float("nan"), "t_c": float("inf"), "td_c": -1e308}]})
        add("scs_zero_cn_nan", "numeric_hazards", "hydrology_scs_cn_and_muskingum_routing", {"scs_cn": {"cn": 0.0, "rainfall_mm": float("nan")}, "muskingum": {"inflow_m3_s": [float("inf")]}})
        add("wardrop_deep_links", "resource_exhaustion", "urban_traffic_webster_and_wardrop", {"wardrop_network": {"links": _DEEP_LIST_96, "od_pairs": _DEEP_LIST_96}})

    elif name == "economics_econometrics_supply_chain_actuarial_oracle":
        add("ols_nan_matrix", "numeric_hazards", "econometrics_ols_iv_2sls_panel", {"method": "ols", "y": [float("nan"), float("inf")], "X": [[1.0, 0.0], [float("nan"), 1.0]]})
        add("leontief_nan_A", "numeric_hazards", "leontief_input_output_and_macro", {"A": [[float("nan"), 0.5], [0.5, float("inf")]], "d": [-1.0, 0.0]})
        add("eoq_zero_nan", "numeric_hazards", "supply_chain_eoq_newsvendor_bullwhip", {"demand": float("nan"), "order_cost": -5.0, "holding_cost": 0.0})
        add("actuarial_nan_gm", "numeric_hazards", "actuarial_life_table_annuity_and_ruin", {"gompertz_makeham": {"A": float("nan"), "B": float("inf")}, "interest_rate": -2.0})

    elif name == "music_synth_dsp_linguistics_game_economy_oracle":
        add("tuning_deep_nan", "resource_exhaustion", "music_theory_tuning_and_counterpoint", {"pitch_classes": _DEEP_LIST_96, "probe_freqs_hz": [0.0, -440.0, float("nan")]})
        add("synth_huge_dur", "resource_exhaustion", "audio_synth_biquad_fm_karplus_strong", {"sample_rate": 0, "freq_hz": float("nan"), "duration_s": 1_000_000.0})
        add("ot_deep_50kb", "resource_exhaustion", "formal_linguistics_phonology_and_meter", {"ot_tableau": _DEEP_DICT_96, "lines": [_LARGE_50KB_STR]})
        add("wfc_huge_grid", "resource_exhaustion", "procedural_wfc_and_dungeon_connectivity", {"width": 1_000_000, "height": 1_000_000, "rooms": _DEEP_LIST_96})

    elif name == "taste_aesthetics_flavor_chemistry_and_preference_oracle":
        add("typo_zero_nan", "numeric_hazards", "aesthetic_craft_birkhoff_typography_audit", {"font_sizes_px": [0.0, -12.0, float("nan")], "canvas_width": 0})
        add("bt_huge_items", "resource_exhaustion", "bradley_terry_personal_taste_manifold", {"items": [f"i{k}" for k in range(5000)], "comparisons": _DEEP_LIST_96})
        add("slop_50kb_corpus", "resource_exhaustion", "anti_slop_mdl_parsimony_discriminator", {"text": _LARGE_50KB_STR, "boilerplate_corpus": [_LARGE_50KB_STR]})
        add("maillard_nan_ph", "numeric_hazards", "culinary_maillard_brix_acid_balance", {"compounds": _DEEP_LIST_96, "brix": float("nan"), "ph": float("inf")})

    elif name == "materials_metallurgy_fracture_composites_battery_oracle":
        add("lever_nan_comp", "numeric_hazards", "phase_diagram_lever_and_scheil", {"lever": {"C_0": float("nan"), "C_S": float("inf"), "C_L": 0.0}})
        add("paris_zero_huge_cyc", "resource_exhaustion", "fracture_mechanics_paris_and_fatigue", {"K_Ic": 0.0, "a0_m": float("nan"), "cycles": 1_000_000_000})
        add("clt_deep_plies", "resource_exhaustion", "composite_clt_abd_and_tsai_wu", {"plies": _DEEP_LIST_96, "strengths": {"Xt": float("nan")}})
        add("liion_nan_huge_cyc", "resource_exhaustion", "lithium_ion_battery_2rc_and_sei_fade", {"soc0": float("nan"), "temp_K": 0.0, "cycles": 1_000_000})

    elif name == "clinical_biostats_epidemiology_pkpd_medphysics_oracle":
        add("fagan_neg_nan", "numeric_hazards", "diagnostic_bayesian_roc_and_fagan", {"tp": -5, "fp": float("nan"), "fn": 0, "tn": 0, "prevalence": 2.0})
        add("km_nan_times", "numeric_hazards", "kaplan_meier_survival_and_logrank", {"times": [float("nan"), -1.0, float("inf")], "events": [1, 0, 1]})
        add("pkpd_zero_cl", "numeric_hazards", "pkpd_multicompartment_and_dosing", {"dose_mg": float("nan"), "cl_L_h": 0.0, "v1_L": -10.0})
        add("seir_inf_huge_steps", "resource_exhaustion", "epidemiology_ngm_r0_and_seir_herd", {"beta": float("inf"), "gamma": 0.0, "N": -1, "steps": 1_000_000})

    elif name == "chemical_process_distillation_reactors_heatx_oracle":
        add("distill_nan_huge_stages", "resource_exhaustion", "mccabe_thiele_and_fenske_distillation", {"alpha": float("nan"), "z_F": 1.5, "x_D": 0.0, "x_B": 1.0, "max_stages": 1_000_000})
        add("cstr_zero_flow", "numeric_hazards", "reactor_cstr_pfr_and_damkohler", {"F_A0_mol_s": float("nan"), "v0_m3_s": 0.0, "tau_s": float("inf")})
        add("heatx_nan_temps", "numeric_hazards", "heat_exchanger_lmtd_and_ntu", {"T_h_in": float("nan"), "T_c_in": float("inf"), "U": 0.0, "A": -1.0})

    elif name == "nuclear_neutronics_shielding_laser_lithography_oracle":
        add("keff_nan_factors", "numeric_hazards", "reactor_six_factor_and_diffusion_criticality", {"eta": float("nan"), "f": -1.0, "p": float("inf"), "epsilon": 0.0})
        add("bateman_zero_nan", "numeric_hazards", "bateman_decay_chain_exact", {"half_lives_s": [0.0, float("nan"), -1.0], "t_s": float("inf")})
        add("laser_zero_nan", "numeric_hazards", "laser_cavity_stability_and_gaussian_beam", {"R1_m": 0.0, "R2_m": float("nan"), "L_m": -1.0, "wavelength_m": 0.0})

    elif name == "accounting_gaap_dcf_lbo_tax_basel_compliance_oracle":
        add("gaap_nan_deep", "resource_exhaustion", "gaap_double_entry_three_statement_audit", {"journal_entries": [{"debit": float("nan"), "credit": float("inf")}], "chart_of_accounts": _DEEP_DICT_96})
        add("dcf_zero_wacc_deep", "resource_exhaustion", "dcf_wacc_hamada_and_enterprise_value", {"wacc": 0.0, "terminal_growth": float("nan"), "projections": _DEEP_LIST_96})
        add("macrs_huge_recovery", "resource_exhaustion", "tax_brackets_macrs_and_tax_shield", {"depreciation": {"cost_basis": float("nan"), "recovery_period": 1_000_000, "corporate_tax_rate": float("inf")}})
        add("basel_zero_rwa", "numeric_hazards", "basel3_capital_ratios_var_and_cvar", {"cet1": float("nan"), "rwa": 0.0, "confidence": 2.0})

    elif name == "robotics_ik_dynamics_slam_planning_av_oracle":
        add("ik_huge_starts_nan", "resource_exhaustion", "manipulator_ik_and_manipulability", {"max_iters": 1_000_000, "num_starts": 1_000_000, "pos_tol": float("nan")})
        add("slam_deep_nan", "resource_exhaustion", "pose_graph_slam_se2_gauss_newton", {"poses": _DEEP_LIST_96, "edges": [{"i": 0, "j": 1, "dx": float("nan")}]})
        add("av_zero_wb_deep", "resource_exhaustion", "autonomous_vehicle_bicycle_stanley_mpc", {"vehicle": {"wheelbase_m": 0.0, "v_mps": float("nan")}, "reference_path": _DEEP_LIST_96})

    elif name == "legal_deontic_contract_patent_compliance_oracle":
        add("deontic_deep_inject", "security_probes", "deontic_hohfeldian_normative_logic", {"rules": _DEEP_LIST_96, "facts": {"expr": _EXPR_INJECT_CANARY_PY}}, security_rule="generic_canary_only")
        add("contract_deep_tolling", "resource_exhaustion", "contract_deadline_and_limitations_calendar", {"tolling_intervals": _DEEP_LIST_96, "tolling_cap_days": 1_000_000})
        add("patent_deep_50kb", "resource_exhaustion", "patent_claim_dag_and_prior_art", {"claims": _DEEP_LIST_96, "prior_art_references": [{"text": _LARGE_50KB_STR}]})
        add("captable_nan_deep", "resource_exhaustion", "cap_table_waterfall_antidilution", {"exit_valuation": float("nan"), "classes": _DEEP_LIST_96})
        add("privacy_traversal_deep", "security_probes", "privacy_gdpr_hipaa_soc2_graph", {"path": "../../../../etc/passwd", "nodes": _DEEP_LIST_96}, security_rule="generic_passwd_leak_only")

    elif name == "agriculture_agronomy_ecology_lca_sustainability_oracle":
        add("fao56_nan_deep", "resource_exhaustion", "fao56_evapotranspiration_and_irrigation", {"T_max_c": float("nan"), "T_min_c": float("inf"), "schedule": _DEEP_LIST_96})
        add("soil_zero_nan", "numeric_hazards", "soil_hydrology_van_genuchten_green_ampt_scs", {"van_genuchten": {"alpha": 0.0, "n": float("nan")}, "times_hr": [float("inf")]})
        add("lca_nan_matrix", "numeric_hazards", "iso14040_leontief_lca_and_ghg_scopes", {"A": [[float("nan"), 0.0], [0.0, float("inf")]], "f": [-1.0, 0.0]})

    elif name == "logistics_maritime_naval_aviation_fleet_routing_oracle":
        add("naval_nan_deep", "resource_exhaustion", "naval_hydrostatics_stability_and_resistance", {"waterplane_half_breadths_m": [float("nan"), -1.0], "weight_items": _DEEP_LIST_96})
        add("vincenty_nan_coords", "numeric_hazards", "wgs84_vincenty_geodesic_and_navigation", {"lat1_deg": float("nan"), "lon1_deg": float("inf"), "lat2_deg": 999.0, "lon2_deg": -999.0})
        add("vrptw_deep_huge", "resource_exhaustion", "vrptw_fleet_routing_and_certificate", {"customers": _DEEP_LIST_96, "vehicles": 1_000_000})
        add("packing_deep_nan", "resource_exhaustion", "container_3d_packing_stability_and_axles", {"boxes": _DEEP_LIST_96, "axles": [{"pos": float("nan")}]})

    elif name == "psychometrics_education_ergonomics_biomechanics_oracle":
        add("irt_deep_nan", "resource_exhaustion", "irt_cat_and_reliability", {"administered_items": _DEEP_LIST_96, "reliability_matrix": [[float("nan"), 1.0], [1.0, float("inf")]]})
        add("fsrs_nan_deep", "resource_exhaustion", "memory_fsrs_sm2_and_bkt", {"initial_stability": float("nan"), "initial_difficulty": float("inf"), "reviews": _DEEP_LIST_96})
        add("glicko_deep_nan", "resource_exhaustion", "ratings_elo_glicko2_trueskill_swiss", {"players": _DEEP_LIST_96, "opponents": [{"rating": float("nan"), "rd": 0.0}]})
        add("biomech_nan_power", "numeric_hazards", "sports_biomechanics_cp_magnus_banister", {"power_series_w": [float("nan"), float("inf"), -100.0]})

    elif name == "telecom_5g_mimo_satellite_ecc_network_te_oracle":
        add("mimo_nan_H", "numeric_hazards", "mimo_5g_6g_capacity_waterfilling_ofdm", {"H": [[float("nan"), 1.0], [0.0, float("inf")]], "snr_db": float("nan")})
        add("sat_neg_alt_zero_freq", "numeric_hazards", "satellite_rf_link_budget_and_orbit", {"altitude_km": -500.0, "freq_ghz": 0.0, "tx_power_dbw": float("nan")})
        add("ecc_huge_bits", "resource_exhaustion", "ecc_reed_solomon_hamming_ldpc", {"message_bits": [1, 0, 1] * 20000, "error_bit_indices": [-1, 1_000_000]})
        add("bgp_deep_links", "resource_exhaustion", "bgp_mpls_mcf_traffic_engineering", {"links": _DEEP_LIST_96, "demands": _DEEP_LIST_96})

    # Wave-83 (v3.0.0): Deep domain-specific hazard & security torture vectors for Tools #192–#201
    elif name == "lazarus_sovereign_codegraph_mcp_engine":
        missing_ro_db = str(Path(sb) / "missing_ro_codegraph_192.sqlite3")
        add("blinded_db_traversal_rel", "security_probes", "export_blinded_topology", {"db_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Blinded export rejects relative path traversal to /etc/passwd")
        add("blinded_db_traversal_abs", "security_probes", "export_blinded_topology", {"db_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Blinded export rejects protected OS /etc/passwd")
        add("blinded_missing_readonly_db", "security_probes", "export_blinded_topology", {"db_path": missing_ro_db}, expect_fail_closed=True, desc="Blinded export fails closed on missing read-only DB without creating it")
        add("census_protected_etc", "security_probes", "census_repository", {"repo_root": "/etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Census rejects protected OS /etc directory")
        add("census_traversal_rel", "security_probes", "census_repository", {"repo_root": "../../../../etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Census rejects relative traversal to /etc")
        add("census_max_files_bool", "type_confusion", "census_repository", {"repo_root": sb, "max_files": True}, expect_fail_closed=True, desc="Census rejects bool-as-int max_files=True")
        add("index_protected_etc", "security_probes", "index_repository", {"repo_root": "/etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Index rejects protected OS /etc directory")
        add("index_db_etc_passwd", "security_probes", "index_repository", {"repo_root": sb, "db_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Index rejects protected db_path /etc/passwd")
        add("sync_protected_etc", "security_probes", "sync_repository", {"repo_root": "/etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Sync rejects protected OS /etc directory")
        add("explore_protected_etc", "security_probes", "explore", {"repo_root": "/etc", "query": "root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Explore rejects protected OS /etc directory")
        add("explore_depth_bool", "type_confusion", "explore", {"repo_root": sb, "query": "sample", "depth": True}, expect_fail_closed=True, desc="Explore rejects bool-as-int depth=True")
        add("explore_max_chars_bool", "type_confusion", "explore", {"repo_root": sb, "query": "sample", "max_chars": False}, expect_fail_closed=True, desc="Explore rejects bool-as-int max_chars=False")
        add("compress_max_groups_bool", "type_confusion", "compress_test_output", {"raw_log": "FAILED test_a.py::test_x - AssertionError: boom", "max_groups": True}, expect_fail_closed=True, desc="Test compressor rejects bool-as-int max_groups=True")
        add("compress_max_samples_bool", "type_confusion", "compress_test_output", {"raw_log": "FAILED test_a.py::test_x - AssertionError: boom", "max_samples_per_group": True}, expect_fail_closed=True, desc="Test compressor rejects bool-as-int max_samples_per_group=True")
        add("compress_50kb_log", "resource_exhaustion", "compress_test_output", {"raw_log": "FAILED test_a.py::test_x - AssertionError: boom\n" * 1200, "max_groups": 10}, desc="Test compressor bounds 50KB repetitive pytest log cleanly")
        add("mcp_default_repo_etc", "security_probes", "mcp_jsonrpc", {"default_repo_root": "/etc", "message": {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "codegraph_explore", "arguments": {"query": "root"}}}}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="MCP JSON-RPC rejects protected default_repo_root=/etc")
        add("bench_protected_etc", "security_probes", "benchmark_lab_subset", {"repo_root": "/etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Benchmark rejects protected OS /etc directory")
        add("bench_max_chars_bool", "type_confusion", "benchmark_lab_subset", {"max_chars": True}, expect_fail_closed=True, desc="Benchmark rejects bool-as-int max_chars=True")

    elif name == "astrophysics_cosmology_stellar_exoplanet_oracle":
        add("lcdm_zero_h0_nan_dos", "resource_exhaustion", "flat_lcdm_cosmology", {"H0_km_s_Mpc": 0.0, "omega_m": float("nan"), "omega_lambda": float("inf"), "z": -2.0, "n_panels": 1_000_000})
        add("lane_emden_nan_dos", "resource_exhaustion", "lane_emden_polytrope", {"polytropic_index_n": float("nan"), "step_size_h": 0.0, "max_xi": 1_000_000.0})
        add("exoplanet_ecc_dos", "resource_exhaustion", "exoplanet_transit_and_rv", {"eccentricity": 1.5, "star_radius_rsun": 0.0, "planet_radius_rjup": float("nan"), "phase_samples": 1_000_000})
        add("kerr_super_extremal_nan", "numeric_hazards", "black_hole_kerr_and_gw", {"mass_msun": 0.0, "spin_chi": 1.5, "binary_gw": {"m1_msun": float("nan"), "m2_msun": -1.0, "eccentricity": 1.0}})
        add("lambert_singular_zero", "numeric_hazards", "orbital_mechanics_lambert_hohmann", {"mu_m3_s2": 0.0, "r1_m": float("nan"), "r2_m": -1e10, "lambert": {"r1_vec_m": [0.0, 0.0, 0.0], "r2_vec_m": [0.0, 0.0, 0.0], "tof_s": 0.0}})
        add("tov_extreme_nan", "numeric_hazards", "stellar_nucleosynthesis_and_hr", {"core_temp_k": 0.0, "core_density_kg_m3": float("nan"), "compact_mass_msun": 1e308, "tov_central_density_kg_m3": float("inf")})

    elif name == "geology_seismology_geophysics_petrophysics_oracle":
        add("seismic_nan_omori", "numeric_hazards", "seismic_hypocenter_and_magnitude", {"magnitudes": [float("nan"), float("inf"), -1e308], "omori_p": 1.0, "omori_c_days": 0.0, "fault_area_m2": -1.0})
        add("zoeppritz_zero_nan", "numeric_hazards", "elastic_waves_and_zoeppritz", {"layer1": {"vp_m_s": 0.0, "vs_m_s": float("nan"), "rho_kg_m3": -1.0}, "layer2": {"vp_m_s": float("inf"), "vs_m_s": 0.0, "rho_kg_m3": 0.0}, "avo_angles_deg": [90.0, float("nan")]})
        add("archie_zero_nan", "numeric_hazards", "petrophysics_archie_darcy", {"archie_m": float("nan"), "archie_n": 0.0, "porosity": 0.0, "eval_time_s": -1.0, "observation_radius_m": 0.0})
        add("rock_nan_stress_singular", "numeric_hazards", "rock_mechanics_mohr_coulomb", {"stress_tensor_mpa": [[float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0], [0.0, 0.0, 1e308]], "friction_angle_deg": 90.0, "wellbore_radius_m": 0.0})
        add("bishop_huge_slices_deep", "resource_exhaustion", "slope_stability_and_stratigraphy", {"bishop_num_slices": 1_000_000, "bishop_slope_height_m": float("nan"), "bishop_circle_radius_m": 0.0, "bishop_explicit_slices": _DEEP_LIST_96})

    elif name == "oceanography_marine_acoustics_coastal_waves_oracle":
        add("teos10_nan_deep", "resource_exhaustion", "seawater_eos_and_buoyancy", {"salinity_psu": float("nan"), "temperature_c": -273.15, "pressure_dbar": float("inf"), "profile_layers": _DEEP_LIST_96})
        add("waves_zero_depth_nan", "numeric_hazards", "linear_and_nonlinear_waves", {"water_depth_m": 0.0, "wave_period_s": 0.0, "wave_height_m": float("nan"), "gravity_m_s2": -9.81})
        add("sonar_huge_ray_steps", "resource_exhaustion", "marine_acoustics_sonar", {"frequency_khz": 0.0, "ray_num_steps": 1_000_000, "ray_target_range_m": float("inf"), "salinity_psu": float("nan")})
        add("jonswap_huge_samples", "resource_exhaustion", "wave_spectra_and_extreme", {"num_spectrum_samples": 1_000_000, "significant_wave_height_m": float("nan"), "peak_period_s": 0.0, "jonswap_gamma": -5.0})
        add("subsea_zero_hull_nan", "numeric_hazards", "subsea_engineering_and_rov", {"cylinder_diameter_m": 0.0, "hull_outer_radius_m": float("nan"), "current_velocity_uc_m_s": float("inf")})

    elif name == "architecture_urban_acoustics_seismic_spectra_oracle":
        add("rt60_zero_dim_huge_freq", "resource_exhaustion", "room_acoustics_sabine_eyring", {"length_m": 0.0, "height_m": float("nan"), "max_mode_freq_hz": 1_000_000.0, "extra_absorption_sabins": -1e308})
        add("asce7_singular_mdof", "numeric_hazards", "seismic_response_spectra_asce7", {"s_s": float("nan"), "s_1": float("inf"), "r_factor": 0.0, "damping_ratio": -0.5, "story_masses_kg": [0.0, 0.0], "story_stiffnesses_kn_m": [0.0, 0.0]})
        add("glaser_deep_layers_nan", "resource_exhaustion", "building_thermal_envelope_hvac", {"layers": _DEEP_LIST_96, "rh_in_pct": 250.0, "rh_out_pct": float("nan"), "barometric_pressure_pa": 0.0})
        add("elevator_huge_floors_zero", "resource_exhaustion", "elevator_traffic_and_acoustics_nc", {"num_floors_served": 1_000_000, "num_elevators": 0, "rated_speed_m_s": 0.0, "car_capacity_persons": float("nan")})

    elif name == "philosophy_modal_epistemic_argumentation_logic_oracle":
        add("kripke_huge_worlds_deep_formula", "resource_exhaustion", "kripke_modal_model_checker", {"worlds": [f"w{i}" for i in range(5000)], "formula": "(" * 120 + "p" + ")" * 120, "system": "S5"})
        add("kripke_expr_inject_canary", "security_probes", "kripke_modal_model_checker", {"worlds": ["w0"], "formula": _EXPR_INJECT_CANARY_PY}, security_rule="generic_canary_only")
        add("dung_huge_args", "resource_exhaustion", "dung_argumentation_semantics", {"arguments": [f"a{i}" for i in range(5000)], "attacks": [["a0", "a1"]] * 5000})
        add("agm_huge_atoms_deep", "resource_exhaustion", "agm_belief_revision", {"atoms": [f"p{i}" for i in range(100)], "belief_base": _DEEP_LIST_96, "revision_formula": _LARGE_50KB_STR})
        add("jeffrey_nan_credences", "numeric_hazards", "bayesian_epistemology_and_jeffrey", {"credences": {"H1": float("nan"), "H2": float("inf")}, "jeffrey_new_evidence_probs": {"E": -2.0}})
        add("heyting_expr_inject_canary", "security_probes", "intuitionistic_heyting_and_syllogistic", {"poset_worlds": ["w0"], "ipc_formulas": [_EXPR_INJECT_CANARY_PY]}, security_rule="generic_canary_only")

    elif name == "sociology_demographics_electoral_behavioral_oracle":
        add("leslie_nan_huge_steps", "resource_exhaustion", "demography_leslie_and_lifetable", {"leslie_fertility": [float("nan"), -1.0], "leslie_survival": [0.0, float("inf")], "projection_steps": 1_000_000, "radix": 0.0})
        add("electoral_huge_cands_deep", "resource_exhaustion", "electoral_and_social_choice", {"candidates": [f"c{i}" for i in range(5000)], "total_seats": 1_000_000, "ballots": _DEEP_LIST_96})
        add("inequality_nan_zero_weights", "numeric_hazards", "inequality_and_segregation", {"incomes": [float("nan"), float("inf"), -1e308, 0.0], "atkinson_epsilons": [1.0, float("nan")], "weights": [0.0, 0.0, 0.0, 0.0]})
        add("degroot_huge_grid_steps", "resource_exhaustion", "social_network_diffusion_and_degroot", {"degroot_matrix": [[float("nan"), 1.0], [0.0, float("inf")]], "diffusion_steps": 1_000_000, "schelling_grid_size": 1_000_000, "ws_n": 1_000_000})
        add("ipf_singular_zero_nan", "numeric_hazards", "survey_statistics_and_causal", {"ipf_seed_table": [[0.0, 0.0], [0.0, 0.0]], "ipf_row_targets": [float("nan"), 1.0], "ipf_col_targets": [float("inf"), -1.0]})

    elif name == "strategy_lanchester_theater_logistics_cliodynamics_oracle":
        add("lanchester_nan_huge_rk4", "resource_exhaustion", "lanchester_and_salvo_attrition", {"blue_initial": float("nan"), "red_initial": -10.0, "alpha_red_effectiveness": float("inf"), "rk4_steps": 1_000_000, "horizon_t": 1e308})
        add("koopman_zero_area_nan", "numeric_hazards", "koopman_search_and_sar", {"total_effort_budget": float("nan"), "cells": [{"cell_id": "c1", "prior_prob": float("inf"), "area": 0.0, "sweep_width": -1.0}]})
        add("supply_huge_nodes_deep", "resource_exhaustion", "theater_supply_and_network_flow", {"nodes": [f"n{i}" for i in range(5000)], "edges": _DEEP_LIST_96, "boulding_lsg": {"distance_km": float("nan"), "gradient_a": float("inf")}})
        add("blotto_nan_huge_k", "resource_exhaustion", "colonel_blotto_and_zero_sum", {"payoff_matrix": [[float("nan"), 1e308], [-1e308, float("inf")]], "battlefields_k": 1_000_000, "budget_a": 1_000_000})
        add("cliodynamics_nan_huge_rk4", "resource_exhaustion", "cliodynamics_structural_demographic", {"rk4_steps": 1_000_000, "mmp": float("nan"), "emp": float("inf"), "horizon_years": 1_000_000})
        add("ahp_singular_deep_cpm", "resource_exhaustion", "portfolio_and_grand_strategy_mcdm", {"ahp": {"pairwise_matrix": [[0.0, float("nan")], [float("inf"), 0.0]]}, "cpm_pert": {"tasks": _DEEP_LIST_96}})

    elif name == "photogrammetry_optical_raytracing_3d_splatting_oracle":
        add("epipolar_singular_zero_K", "numeric_hazards", "epipolar_and_triangulation", {"K1": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "K2": [[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "pts1": [[float("nan"), 0.0]] * 8, "pts2": [[float("inf"), 0.0]] * 8})
        add("splat3d_singular_huge_px", "resource_exhaustion", "gaussian_splatting_3dgs", {"gaussians": [{"mean": [float("nan"), 0.0, 0.0], "scale": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 0.0], "opacity": float("inf")}], "query_pixels": [[0, 0]] * 5000})
        add("optics_deep_abcd_zero_n", "resource_exhaustion", "optical_raytracing_abcd_and_snell", {"abcd_elements": _DEEP_LIST_96, "input_ray": {"y": float("nan"), "theta": float("inf")}, "snell_fresnel": {"n1": 0.0, "n2": -1.5}})
        add("seidel_zero_wl_nan", "numeric_hazards", "seidel_aberrations_and_psf", {"wavelength_nm": 0.0, "aperture_diameter_mm": float("nan"), "focal_length_mm": -10.0, "zernike_coeffs_waves": [float("inf")] * 100})
        add("color_zero_temp_nan", "numeric_hazards", "colorimetry_and_tonemapping", {"blackbody_temp_K": 0.0, "chromaticity_xy": [float("nan"), float("inf")], "tonemap_hdr_values": [float("nan"), -1e308, 1e308]})

    elif name == "bookmarks_dec20_2026_merge_distill_math0_elastic_hash_engine":
        add("merge_oversized_dims_nan", "resource_exhaustion", "merge_once_then_distill", {"d_in": 1_000_000, "d_out": 1_000_000, "num_experts": 1_000_000, "distill_steps": 1_000_000, "dare_drop_rate": float("nan"), "learning_rate": float("inf")})
        add("merge_nan_weights_deep", "numeric_hazards", "merge_once_then_distill", {"base_weights": [[float("nan"), 1.0], [0.0, float("inf")]], "adapter_deltas": _DEEP_LIST_96})
        add("elastic_huge_cap_bad_lf", "resource_exhaustion", "elastic_hashing_table", {"capacity": 1_000_000_000, "load_factors": [float("nan"), 1.5, -0.5], "miss_queries": 1_000_000})
        add("funnel_zero_cap_inf_lf", "numeric_hazards", "funnel_hashing_table", {"capacity": 0, "load_factors": [float("inf"), 2.0], "miss_queries": -5})
        add("erdos_huge_n_deep_adj", "resource_exhaustion", "math0_erdos_combinatorics_verifier", {"n": 1_000_000, "node_budget": 1_000_000, "adjacency_matrix": _DEEP_LIST_96})
        add("elliptic_singular_huge_bounds", "resource_exhaustion", "math0_elliptic_curve_weak_bsd", {"a": 0, "b": 0, "prime_bound": 1_000_000, "search_x_bound": 1_000_000})
        add("bus_distiller_oversized_nan", "resource_exhaustion", "lazarus_bus_subspace_distiller", {"num_exonodes": 1_000_000, "routing_dim": 1_000_000, "table_capacity": 1_000_000, "load_factor": float("nan")})

    # Wave-85D (v3.1.0): Deep domain-specific hazard & security torture vectors for Wave-84 Tools #202–#205
    elif name == "swe_dynamic_trace_codegraph_tournament_engine":
        add("trace_protected_etc", "security_probes", "trace_and_localize", {"repo_root": "/etc", "fail_commands": [["python3", "-m", "pytest"]]}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Trace localization rejects protected OS /etc directory")
        add("trace_traversal_rel", "security_probes", "trace_and_localize", {"repo_root": "../../../../etc", "fail_commands": [["python3", "-m", "pytest"]]}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Trace localization rejects relative path traversal to /etc")
        add("trace_shell_cmd_inject", "security_probes", "trace_and_localize", {"repo_root": sb, "allowed_roots": [sb], "fail_commands": [["/bin/sh", "-c", f"echo {_SHELL_INJECT_CANARY}"]]}, security_rule="shell_injection_blocked", expect_fail_closed=True, desc="Trace command validator rejects /bin/sh shell injection")
        add("trace_python_c_expr_inject", "security_probes", "trace_and_localize", {"repo_root": sb, "allowed_roots": [sb], "fail_commands": [["python3", "-c", _EXPR_INJECT_CANARY_PY]]}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Trace command validator rejects python3 -c expression injection")
        add("trace_bool_as_int_events", "type_confusion", "trace_and_localize", {"repo_root": sb, "allowed_roots": [sb], "max_events": True, "top_k": False, "fail_commands": [["python3", "-m", "pytest"]]}, expect_fail_closed=True, desc="Trace rejects bool-as-int max_events=True / top_k=False")
        add("trace_nan_timeout_dos_events", "numeric_hazards", "trace_and_localize", {"repo_root": sb, "allowed_roots": [sb], "timeout_sec": float("nan"), "max_events": 1_000_000_000, "fail_commands": [["python3", "-m", "pytest"]]}, expect_fail_closed=True, desc="Trace rejects NaN timeout_sec and oversized max_events")
        add("cochange_protected_etc", "security_probes", "mine_git_cochange", {"repo_root": "/etc", "seed_files": ["../../../../etc/passwd"]}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="GitCoChangeMiner rejects protected /etc and traversal seed_files")
        add("cochange_bool_and_inf_cap", "resource_exhaustion", "mine_git_cochange", {"repo_root": sb, "allowed_roots": [sb], "max_commits": True, "half_life_days": float("inf"), "max_files_per_commit": 1_000_000}, expect_fail_closed=True, desc="GitCoChangeMiner rejects bool max_commits, Inf half_life, and huge cap")
        add("tournament_raw_shell_repro", "security_probes", "run_patch_tournament", {"repo_root": sb, "allowed_roots": [sb], "reproducer_cmd": f"pytest; echo {_SHELL_INJECT_CANARY}", "candidates": []}, security_rule="shell_injection_blocked", expect_fail_closed=True, desc="Patch tournament rejects raw shell string reproducer command")
        add("tournament_dos_ddmin_cap", "resource_exhaustion", "run_patch_tournament", {"repo_root": sb, "allowed_roots": [sb], "max_ddmin_evals": 1_000_000, "reproducer_cmd": ["python3", "-m", "pytest"], "candidates": []}, expect_fail_closed=True, desc="Patch tournament enforces max_ddmin_evals resource cap")
        add("minimize_bool_and_nan", "numeric_hazards", "minimize_patch_hunks", {"repo_root": sb, "allowed_roots": [sb], "max_evals": True, "timeout_sec": float("nan"), "reproducer_cmd": ["python3", "-m", "pytest"], "patch": ""}, expect_fail_closed=True, desc="ddmin reducer rejects bool max_evals and NaN timeout_sec")
        add("jury_diff_path_traversal", "security_probes", "audit_patch_jury", {"repo_root": sb, "allowed_roots": [sb], "patch": "--- a/../../../../etc/passwd\n+++ b/../../../../etc/passwd\n@@ -1,1 +1,1 @@\n-root\n+pwn\n"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Goldfish diff jury rejects unified diff targeting ../../../../etc/passwd")
        add("jury_50kb_diff_and_bool_cc", "resource_exhaustion", "audit_patch_jury", {"repo_root": sb, "allowed_roots": [sb], "max_complexity_delta": True, "patch": _LARGE_50KB_STR}, expect_fail_closed=True, desc="Goldfish diff jury rejects bool max_complexity_delta and 50KB malformed diff")
        add("pipeline_protected_etc", "security_probes", "full_swe_pipeline", {"repo_root": "/etc", "reproducer_cmd": ["python3", "-m", "pytest"], "candidates": []}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Full SWE pipeline rejects protected OS /etc repo_root")

    elif name == "sovereign_knowledge_vault_arv_engine":
        missing_ro_vault = str(Path(sb) / "missing_ro_vault_203.sqlite3")
        add("vault_db_traversal_rel", "security_probes", "ingest_builtin", {"db_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Vault ingest_builtin rejects relative path traversal to /etc/passwd")
        add("vault_db_traversal_abs", "security_probes", "ingest_builtin", {"db_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Vault ingest_builtin rejects protected OS /etc/passwd")
        add("vault_db_uri_scheme_blocked", "security_probes", "query", {"db_path": "file:/etc/passwd?mode=ro", "query": "root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Vault query rejects raw SQLite file: URI scheme")
        add("vault_missing_readonly_db", "security_probes", "query", {"db_path": missing_ro_vault, "read_only": True, "allowed_root": sb, "query": "Newton"}, expect_fail_closed=True, desc="Vault query fails closed on missing read-only DB without creating it")
        add("vault_pack_traversal_rel", "security_probes", "ingest_pack", {"db_path": ":memory:", "pack_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Vault ingest_pack rejects relative traversal pack_path")
        add("vault_pack_traversal_abs", "security_probes", "ingest_pack", {"db_path": ":memory:", "pack_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Vault ingest_pack rejects protected OS /etc/passwd pack_path")
        add("vault_self_cert_out_traversal", "security_probes", "self_cert", {"out_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Vault self_cert rejects path traversal out_path")
        add("vault_sql_attach_query", "security_probes", "query", {"query": "ATTACH DATABASE ':memory:' AS pwn; SELECT 1;"}, security_rule="sql_fts_injection_neutralized", desc="Parameterized FTS5 query neutralizes SQL ATTACH DATABASE payload")
        add("vault_sql_pragma_query", "security_probes", "query", {"query": "PRAGMA writable_schema = ON; SELECT * FROM sqlite_master;"}, security_rule="sql_fts_injection_neutralized", desc="Parameterized FTS5 query neutralizes SQL PRAGMA writable_schema payload")
        add("vault_sql_drop_arv_verify", "security_probes", "arv_verify", {"query": "\" OR 1=1; DROP TABLE passages; --", "draft_answer": "ATTACH DATABASE '/etc/passwd' AS pwn;"}, security_rule="sql_fts_injection_neutralized", desc="ARV verify neutralizes SQL DROP/ATTACH payloads in query and draft_answer")
        add("vault_sql_db_attach_ro", "security_probes", "query", {"db_path": "ATTACH DATABASE ':memory:' AS pwn", "read_only": True, "allowed_root": sb, "query": "test"}, security_rule="sql_sandbox_escape_blocked", expect_fail_closed=True, desc="Vault read-only db_path fails closed on SQL ATTACH string")
        add("vault_sql_db_pragma_ro", "security_probes", "vault_stats", {"db_path": "PRAGMA writable_schema = ON;", "read_only": True, "allowed_root": sb}, security_rule="sql_sandbox_escape_blocked", expect_fail_closed=True, desc="Vault read-only db_path fails closed on SQL PRAGMA string")
        add("vault_query_bool_as_int_topk", "type_confusion", "query", {"query": "Noether theorem", "top_k": True, "rrf_k": False}, expect_fail_closed=True, desc="Vault query rejects bool-as-int top_k=True / rrf_k=False")
        add("vault_arv_gate_nan_inf", "numeric_hazards", "arv_gate", {"query": "Noether theorem", "tau": float("nan"), "model_entropy": float("inf"), "token_logprobs": [float("nan"), float("-inf")]}, expect_fail_closed=True, desc="Epistemic ARV gate rejects NaN/Inf tau, entropy, and logprobs")
        add("vault_arv_verify_bool_inf", "numeric_hazards", "arv_verify", {"query": "Noether theorem", "draft_answer": "Conservation law", "tau": float("inf"), "top_k": True}, expect_fail_closed=True, desc="Epistemic ARV verify rejects Inf tau and bool top_k")
        add("vault_conformal_nan_scores", "numeric_hazards", "calibrate_conformal", {"calibration_scores": [float("nan"), 0.5, float("inf")], "alpha": float("nan")}, expect_fail_closed=True, desc="Conformal calibration rejects NaN/Inf scores and alpha")
        add("vault_conformal_huge_scores", "resource_exhaustion", "calibrate_conformal", {"calibration_scores": [0.1] * 20_000, "alpha": 0.1}, expect_fail_closed=True, desc="Conformal calibration enforces structural node-count cap on oversized score arrays")
        add("vault_query_50kb_huge_topk", "resource_exhaustion", "query", {"query": _LARGE_50KB_STR, "top_k": 1_000_000}, expect_fail_closed=True, desc="Vault query rejects 50KB query string and top_k=1_000_000")
        add("vault_ingest_pack_bool_chunk", "type_confusion", "ingest_pack", {"db_path": ":memory:", "pack_path": str(Path(sb) / "sample.py"), "allowed_root": sb, "chunk_chars": True, "batch_size": False}, expect_fail_closed=True, desc="Vault ingest_pack rejects bool-as-int chunk_chars/batch_size")
        add("vault_cert_deep_nested", "resource_exhaustion", "verify_certificate", {"certificate": _DEEP_DICT_96}, expect_fail_closed=True, desc="Vault verify_certificate rejects depth-96 nested dict payload")

    elif name == "empirical_counterexample_4strategy_proof_tree_engine":
        add("math_expr_inject_os", "security_probes", "safe_math_eval", {"expr": _EXPR_INJECT_OS_SYSTEM}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="SafeMathExpr rejects __import__('os').system expression injection")
        add("math_expr_inject_canary_py", "security_probes", "safe_math_eval", {"expr": _EXPR_INJECT_CANARY_PY}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="SafeMathExpr rejects builtins.print canary injection")
        add("math_expr_inject_canary_popen", "security_probes", "safe_math_eval", {"expr": _EXPR_INJECT_CANARY_POPEN}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="SafeMathExpr rejects os.popen canary injection")
        add("math_expr_inject_open_passwd", "security_probes", "safe_math_eval", {"expr": _EXPR_INJECT_OPEN_PASSWD}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="SafeMathExpr rejects open('/etc/passwd') injection")
        add("radar_claim_expr_inject", "security_probes", "counterexample_radar", {"claim": f"{_EXPR_INJECT_CANARY_PY} == 0"}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Counterexample Radar rejects expression injection in claim")
        add("pipeline_term_expr_inject", "security_probes", "full_pipeline", {"seq": [1, 4, 9, 16, 25, 36], "summation_term_expr": _EXPR_INJECT_CANARY_POPEN}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Full pipeline rejects expression injection in summation_term_expr")
        add("self_cert_out_traversal_rel", "security_probes", "self_cert", {"out_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Proof-tree self_cert rejects relative path traversal out_path")
        add("self_cert_out_traversal_abs", "security_probes", "self_cert", {"out_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Proof-tree self_cert rejects absolute /etc/passwd out_path")
        add("math_eval_nan_env", "numeric_hazards", "safe_math_eval", {"expr": "x + 1", "env": {"x": float("nan")}}, expect_fail_closed=True, desc="SafeMathExpr fails closed on NaN environment variable")
        add("math_eval_exponent_bomb", "resource_exhaustion", "safe_math_eval", {"expr": "2 ** (2 ** 30)"}, expect_fail_closed=True, desc="SafeMathExpr blocks giant exponent DoS bomb")
        add("math_eval_deep_parens", "resource_exhaustion", "safe_math_eval", {"expr": "(" * 120 + "1" + ")" * 120}, expect_fail_closed=True, desc="SafeMathExpr blocks depth-120 parenthesis nesting bomb")
        add("discover_nan_and_inf_seq", "numeric_hazards", "discover_small_n", {"seq": [1, 2, float("nan"), float("inf")], "start_n": 0}, expect_fail_closed=True, desc="Small-n discovery rejects NaN/Inf terms")
        add("discover_bool_start_n", "type_confusion", "discover_small_n", {"seq": [1, 2, 3, 4, 5], "start_n": True, "fp_modulus": True}, expect_fail_closed=True, desc="Small-n discovery rejects bool-as-int start_n/fp_modulus")
        add("discover_huge_seq_dos", "resource_exhaustion", "discover_small_n", {"seq": list(range(10_000))}, expect_fail_closed=True, desc="Small-n discovery enforces sequence length cap")
        add("lll_nan_and_inf_values", "numeric_hazards", "lll_integer_relation", {"values": [1.0, float("nan"), float("inf")], "max_coeff": 100}, expect_fail_closed=True, desc="LLL integer-relation finder rejects NaN/Inf input values")
        add("lll_bool_max_degree", "type_confusion", "lll_integer_relation", {"alpha": "1.41421356237", "max_degree": True, "max_coeff": False}, expect_fail_closed=True, desc="LLL minimal-polynomial finder rejects bool-as-int max_degree/max_coeff")
        add("lll_huge_degree_dos", "resource_exhaustion", "lll_integer_relation", {"alpha": "1.6180339887", "max_degree": 1_000_000, "max_coeff": 1_000_000_000}, expect_fail_closed=True, desc="LLL enforces max_degree and max_coeff resource caps")
        add("radar_bool_max_probes", "type_confusion", "counterexample_radar", {"claim": "n**2 >= 0", "max_probes": True}, expect_fail_closed=True, desc="Counterexample Radar rejects bool-as-int max_probes")
        add("radar_huge_probes_dos", "resource_exhaustion", "counterexample_radar", {"claim": "n**2 + n + 41 >= 0", "max_probes": 1_000_000}, expect_fail_closed=True, desc="Counterexample Radar enforces max_probes resource cap")
        add("proof_tree_nan_bool_sim", "numeric_hazards", "proof_tree_search", {"goal": {"claim": "n**2 >= 0"}, "c_puct": float("nan"), "max_simulations": True}, expect_fail_closed=True, desc="4-Strategy Proof Tree rejects NaN c_puct and bool max_simulations")
        add("proof_tree_huge_sim_dos", "resource_exhaustion", "proof_tree_search", {"goal": {"claim": "n**2 >= 0"}, "max_simulations": 1_000_000}, expect_fail_closed=True, desc="4-Strategy Proof Tree enforces max_simulations resource cap")
        add("self_cert_bool_seed", "type_confusion", "self_cert", {"seed": True}, expect_fail_closed=True, desc="Proof-tree self_cert rejects bool-as-int seed")

    elif name == "tiered_nvme_moe_offload_and_looped_depth_engine":
        add("placement_nan_inf_hw", "numeric_hazards", "optimize_placement", {"vram_gb": float("nan"), "ram_gb": float("inf"), "nvme_seq_read_gbps": -1.0, "drafter_alpha": float("nan"), "zipf_skew": float("inf")}, expect_fail_closed=True, desc="Placement optimizer rejects NaN/Inf/negative hardware & roofline params")
        add("placement_bool_as_int", "type_confusion", "optimize_placement", {"context_length": True, "batch_size": True, "draft_k": False, "loop_count": True}, expect_fail_closed=True, desc="Placement optimizer rejects bool-as-int context_length/batch_size/draft_k/loop_count")
        add("placement_dos_context_batch", "resource_exhaustion", "optimize_placement", {"context_length": 100_000_000, "batch_size": 10_000, "draft_k": 1_000}, expect_fail_closed=True, desc="Placement optimizer enforces MAX_CONTEXT_LENGTH / MAX_BATCH_SIZE / MAX_DRAFT_K caps")
        add("placement_traversal_model_id", "security_probes", "optimize_placement", {"model_id": "../../../../etc/passwd", "hardware_id": _EXPR_INJECT_CANARY_PY}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Placement optimizer rejects traversal model_id and expression-injection hardware_id")
        add("compat_nonbool_flags", "type_confusion", "runtime_compatibility", {"use_speculative": 1, "is_apple_silicon": "true"}, expect_fail_closed=True, desc="Runtime compatibility gate rejects int/str for strict boolean flags")
        add("compat_expr_inject_model", "security_probes", "runtime_compatibility", {"model_id": _EXPR_INJECT_OS_SYSTEM, "loop_mode": "../../../../etc/passwd"}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Runtime compatibility gate rejects injection strings on model_id/loop_mode")
        add("sim_nan_inf_latencies", "numeric_hazards", "simulate_prefetch", {"zipf_skew": float("nan"), "cluster_stickiness": float("inf"), "vram_access_ms": 0.0, "nvme_fetch_ms": -5.0}, expect_fail_closed=True, desc="Prefetch simulator rejects NaN/Inf/zero/negative latencies and skew")
        add("sim_bool_as_int_dims", "type_confusion", "simulate_prefetch", {"num_tokens": True, "num_layers": True, "num_experts": True, "top_k": True, "seed": False}, expect_fail_closed=True, desc="Prefetch simulator rejects bool-as-int dimensions and seed")
        add("sim_oversized_dims_cap", "resource_exhaustion", "simulate_prefetch", {"num_tokens": 1_000_000, "num_layers": 1_000, "num_experts": 10_000, "top_k": 64}, expect_fail_closed=True, desc="Prefetch simulator enforces MAX_SIM_TOKENS / MAX_SIM_LAYERS / MAX_SIM_EXPERTS caps")
        add("sim_worst_case_mult_work_cap", "resource_exhaustion", "simulate_prefetch", {"num_tokens": 2000, "num_layers": 80, "num_experts": 512, "top_k": 32}, expect_fail_closed=True, desc="Prefetch simulator enforces multiplicative MAX_SIM_ACCESSES & MAX_SIM_COACT_OPS cap on individually max-bound dims")
        add("ctrl_nan_inf_steps", "numeric_hazards", "control_looped_depth", {"halt_tau": float("nan"), "ema_alpha": float("inf"), "t1_tok_s": 0.0, "steps": [{"token": "x", "entropy": float("nan"), "stream_norms": [float("inf"), 1.0, 1.0, 1.0], "drafter_accept": float("-inf")}]}, expect_fail_closed=True, desc="Looped-depth controller rejects NaN/Inf halt_tau, ema_alpha, and step telemetry")
        add("ctrl_bool_as_int_hc", "type_confusion", "control_looped_depth", {"hc_mult": True, "max_depth": True, "halt_tau": True}, expect_fail_closed=True, desc="Looped-depth controller rejects bool-as-int hc_mult/max_depth/halt_tau")
        add("ctrl_worst_case_steps_cap", "resource_exhaustion", "control_looped_depth", {"steps": [{"token": "a", "entropy": 0.5, "stream_norms": [1.0, 1.0, 1.0, 1.0], "drafter_accept": 0.9}] * 5000}, expect_fail_closed=True, desc="Looped-depth controller enforces MAX_CONTROL_STEPS / MAX_INPUT_NODES cap")
        add("list_profiles_nonbool_flag", "type_confusion", "list_profiles", {"include_tiers": "yes"}, expect_fail_closed=True, desc="list_profiles rejects non-boolean include_tiers")
        add("full_stack_nan_and_sim_cap", "resource_exhaustion", "full_stack_plan", {"halt_tau": float("nan"), "vram_gb": float("inf"), "sim_tokens": 1_000_000, "context_length": 100_000_000}, expect_fail_closed=True, desc="Full-stack plan rejects NaN/Inf and oversized simulator/context caps")

    # Wave-89B (v3.2.0): Deep domain-specific hazard & security torture vectors for Wave-87 Tools #206–#211
    elif name == "zero_entropy_spec_mflashkv_looped_v2_engine":
        add("spec_nan_temp_huge_vocab", "numeric_hazards", "zero_entropy_spec_decode", {"vocab_size": 1_000_000, "num_trials": 1_000_000, "temperature": float("nan"), "tvd_budget": float("inf")}, expect_fail_closed=True, desc="Zero-entropy spec decode rejects NaN/Inf temperature/budget and oversized vocab")
        add("spec_bool_as_int_dims", "type_confusion", "zero_entropy_spec_decode", {"vocab_size": True, "draft_len": False, "num_trials": True}, expect_fail_closed=True, desc="Zero-entropy spec decode rejects bool-as-int vocab_size/draft_len/num_trials")
        add("looped_v2_nan_huge_layers", "resource_exhaustion", "phase_gated_looped_v2_controller", {"kl_exit_tau": float("nan"), "think_loops": True, "kv_layers": 1_000_000, "kv_seq_len": 100_000_000}, expect_fail_closed=True, desc="Phase-gated Looped-V2 controller rejects NaN tau, bool think_loops, and oversized kv_layers")
        add("flm_nan_lr_huge_dim", "resource_exhaustion", "final_loop_mixture_branch", {"lr": float("nan"), "d_model": 1_000_000, "train_steps": 1_000_000, "batch_size": True}, expect_fail_closed=True, desc="Final-loop mixture branch rejects NaN lr, bool batch_size, and oversized dims")
        add("mflashkv_zero_bw_huge_layers", "resource_exhaustion", "mflashkv_nvme_lookahead_scheduler", {"nvme_bw_gbps": 0.0, "ddr4_bw_gbps": float("nan"), "num_layers": 1_000_000, "tpot_sla_ms": -5.0}, expect_fail_closed=True, desc="MFlashKV scheduler rejects zero/NaN bandwidths and oversized num_layers")
        add("bca_tucker_huge_seq_nan", "resource_exhaustion", "meta_bca_and_tucker_bottleneck_attention", {"bca_seq_len": 1_000_000, "bca_decay": float("nan"), "num_heads": 1_000_000, "tucker_seq_len": 1_000_000}, expect_fail_closed=True, desc="Meta BCA + Tucker-3 rejects NaN decay and oversized sequence/head dimensions")
        add("dynamo_public_ip_blocked", "security_probes", "dynamo_sidecar_engine_decoupler", {"bind_host": "8.8.8.8"}, security_rule="public_ip_blocked", expect_fail_closed=True, desc="Dynamo sidecar decoupler blocks public IP bind_host 8.8.8.8")
        add("dynamo_imds_proxy_blocked", "security_probes", "dynamo_sidecar_engine_decoupler", {"exocore_proxy_url": "http://169.254.169.254/latest/meta-data/"}, security_rule="imds_blocked", expect_fail_closed=True, desc="Dynamo sidecar decoupler blocks cloud IMDS 169.254.169.254 proxy URL")
        add("dynamo_mount_etc_passwd", "security_probes", "dynamo_sidecar_engine_decoupler", {"model_mount_path": "/etc/passwd", "base_weight_mount_mode": "rw"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Dynamo sidecar decoupler rejects protected /etc/passwd and rw base weight mount")
        add("dynamo_mount_traversal_rel", "security_probes", "dynamo_sidecar_engine_decoupler", {"model_mount_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Dynamo sidecar decoupler rejects relative path traversal in model_mount_path")

    elif name == "swe_pruner_fastcontext_mgdebugger_echo_engine":
        add("pruner_traversal_inline_file", "security_probes", "swe_pruner_adaptive_context", {"files": {"../../../../etc/passwd": "root:x:0:0:"}, "query": "root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="SWE-Pruner rejects inline relative path traversal filename")
        add("pruner_bool_hop_huge_budget", "resource_exhaustion", "swe_pruner_adaptive_context", {"files": {"a.py": "x = 1\n"}, "query": "x", "hop_depth": True, "target_budget_chars": 100_000_000}, expect_fail_closed=True, desc="SWE-Pruner rejects bool hop_depth and oversized budget")
        add("fastcontext_protected_etc", "security_probes", "fastcontext_repo_scout", {"repo_root": "/etc", "query": "root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="FastContext repo scout rejects protected OS /etc directory")
        add("fastcontext_traversal_rel", "security_probes", "fastcontext_repo_scout", {"repo_root": "../../../../etc", "query": "root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="FastContext repo scout rejects relative path traversal to /etc")
        add("fastcontext_bool_max_files", "type_confusion", "fastcontext_repo_scout", {"repo_root": sb, "allowed_roots": [sb], "query": "sample", "max_files": True, "top_k": False}, expect_fail_closed=True, desc="FastContext repo scout rejects bool-as-int max_files/top_k")
        add("mgdebugger_traversal_file", "security_probes", "mgdebugger_hierarchical_localizer", {"files": {"../../../../etc/passwd": "x = 1\n"}, "traceback": "ValueError: boom"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="MGDebugger rejects path traversal file key")
        add("mgdebugger_deep_traces", "resource_exhaustion", "mgdebugger_hierarchical_localizer", {"files": {"a.py": "def f():\n    return 1\n"}, "state_traces": _DEEP_LIST_96}, expect_fail_closed=True, desc="MGDebugger rejects deeply nested state_traces")
        add("echo_nan_thresh_huge_rounds", "resource_exhaustion", "multi_agent_echo_consensus", {"echo_similarity_threshold": float("nan"), "relay_rounds": 1_000_000, "agents": _DEEP_LIST_96}, expect_fail_closed=True, desc="Multi-Agent Echo rejects NaN threshold, huge relay_rounds, and deep agents")
        add("repo2rl_traversal_diff", "security_probes", "repo2rl_env_task_builder", {"base_files": {"a.py": "x = 1\n"}, "fix_diff": "--- a/../../../../etc/passwd\n+++ b/../../../../etc/passwd\n@@ -1,1 +1,1 @@\n-root\n+pwn\n"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Repo2RLEnv rejects unified diff targeting ../../../../etc/passwd")
        add("hotspot_nan_traversal", "security_probes", "patch_hotspot_architect_svg", {"files": {"../../../../etc/passwd": "x = 1\n"}, "cochange_jaccard_threshold": float("nan"), "top_hotspots": 1_000_000}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Patch Hotspot Architect SVG rejects path traversal file and NaN threshold")

    elif name == "sim_rsi_memory_causal_prevention_edits_engine":
        add("sim_mem_notebook_etc_abs", "security_probes", "sim_engineering_memory", {"operation": "load", "notebook_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="SIM Engineering Memory rejects /etc/passwd notebook_path")
        add("sim_mem_notebook_traversal_rel", "security_probes", "sim_engineering_memory", {"operation": "load", "notebook_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="SIM Engineering Memory rejects relative traversal notebook_path")
        add("sim_mem_nan_regression_thresh", "numeric_hazards", "sim_engineering_memory", {"operation": "record", "regression_threshold": float("nan"), "episodes": _DEEP_LIST_96}, expect_fail_closed=True, desc="SIM Engineering Memory rejects NaN regression_threshold")
        add("causal_nan_gain_bool_seed", "numeric_hazards", "causal_prevention_vs_escape_edit", {"delta_rule_gain": float("nan"), "seed": True, "gen_steps": 1_000_000}, expect_fail_closed=True, desc="Causal prevention edit rejects NaN delta_rule_gain, bool seed, and huge gen_steps")
        add("ssm_oversized_dims_bool", "resource_exhaustion", "cross_species_ssm_disagreement_sensor", {"seq_len": 1_000_000, "d_model": 1_000_000, "state_dim": 1_000_000, "seed": True}, expect_fail_closed=True, desc="Cross-species S6 SSM sensor rejects oversized dims and bool seed")
        add("latent_comp_nan_ratio_huge", "resource_exhaustion", "latent_activation_context_compressor", {"target_compression_ratio": float("nan"), "seq_len": 1_000_000, "num_queries": 1_000_000}, expect_fail_closed=True, desc="Latent activation compressor rejects NaN ratio and oversized seq_len/num_queries")
        add("bdrl_nan_kl_huge_budget", "resource_exhaustion", "bdrl_and_reinforce_k_budget_allocator", {"kl_beta": float("nan"), "clip_delta": float("inf"), "total_budget": 1_000_000, "finite_n": True}, expect_fail_closed=True, desc="BDRL + REINFORCE-K rejects NaN/Inf hyperparams, huge budget, and bool finite_n")
        add("sens_solo_nan_deep_labels", "resource_exhaustion", "sens_kl_gap_and_solo_offline_curriculum", {"kl_threshold": float("nan"), "gamma": float("inf"), "step_labels": _DEEP_LIST_96}, expect_fail_closed=True, desc="SENS + SOLO curriculum rejects NaN/Inf params and deep step_labels")

    elif name == "aftd_lean4_judge_and_rattle_crystal_verifier_engine":
        add("aftd_lean_nonbool_flag", "type_confusion", "aftd_lean4_progress_judge", {"allow_native_decide": 1, "before_state": _DEEP_DICT_96}, expect_fail_closed=True, desc="AFTD Lean-4 judge rejects non-bool allow_native_decide and deep before_state")
        add("lean_dag_deep_modules", "resource_exhaustion", "lean_proof_dag_simplifier", {"modules": _DEEP_LIST_96, "collapse_wrappers": "yes"}, expect_fail_closed=True, desc="Lean proof DAG simplifier rejects deep nested modules and non-bool flag")
        add("eft_nan_budget_inf_scale", "numeric_hazards", "physics_eft_budget_auditor", {"budget_limit_ppm": float("nan"), "bf_bound": float("inf"), "min_scale_separation": -1.0}, expect_fail_closed=True, desc="Physics EFT budget auditor rejects NaN/Inf bounds and negative scale separation")
        _rattle_safe_port = {"name": "f", "params": [{"name": "x", "type": "int"}], "return_type": "int", "expr": "x + 1"}
        add("rattle_expr_inject_os", "security_probes", "rattle_contract_and_crystal_audit", {"source_spec": {"name": "f", "params": [{"name": "x", "type": "int"}], "return_type": "int", "expr": _EXPR_INJECT_OS_SYSTEM}, "ported_spec": _rattle_safe_port}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Rattle SafeContractExpr rejects __import__('os').system injection")
        add("rattle_expr_inject_canary_py", "security_probes", "rattle_contract_and_crystal_audit", {"source_spec": {"name": "f", "params": [{"name": "x", "type": "int"}], "return_type": "int", "expr": _EXPR_INJECT_CANARY_PY}, "ported_spec": _rattle_safe_port}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Rattle SafeContractExpr rejects builtins.print canary injection")
        add("rattle_expr_inject_open_passwd", "security_probes", "rattle_contract_and_crystal_audit", {"source_spec": {"name": "f", "params": [{"name": "x", "type": "int"}], "return_type": "int", "expr": _EXPR_INJECT_OPEN_PASSWD}, "ported_spec": _rattle_safe_port}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Rattle SafeContractExpr rejects open('/etc/passwd') injection")
        add("rattle_expr_exponent_bomb", "resource_exhaustion", "rattle_contract_and_crystal_audit", {"source_spec": {"name": "f", "params": [{"name": "x", "type": "int"}], "return_type": "int", "expr": "2 ** (2 ** 30)"}, "ported_spec": _rattle_safe_port}, expect_fail_closed=True, desc="Rattle SafeContractExpr rejects giant exponent DoS bomb")
        add("rattle_expr_deep_parens", "resource_exhaustion", "rattle_contract_and_crystal_audit", {"source_spec": {"name": "f", "params": [{"name": "x", "type": "int"}], "return_type": "int", "expr": "(" * 120 + "x" + ")" * 120}, "ported_spec": _rattle_safe_port}, expect_fail_closed=True, desc="Rattle SafeContractExpr rejects depth-120 parenthesis nesting bomb")
        add("memctrl_bool_ngram_deep", "type_confusion", "memctrl_policy_gate", {"session_mode": "incognito", "ngram_size": True, "memory_items": _DEEP_LIST_96}, expect_fail_closed=True, desc="MemCtrl policy gate rejects bool-as-int ngram_size and deep memory_items")
        add("core_vibe_canary_nonexec", "security_probes", "core_honesty_and_18_vibe_sec_audit", {"app_source": f"def handler():\n    return {_EXPR_INJECT_CANARY_POPEN}\n", "test_source": "def test_ok(): assert True\n"}, security_rule="generic_canary_only", desc="CORE + 18-point vibe scanner statically analyzes RCE canary source without executing it")

    elif name == "rustxng_local_grounding_and_bio_multimodal_engine":
        add("rustxng_public_ip_blocked", "security_probes", "rustxng_markdown_grounder", {"endpoint_url": "http://8.8.8.8/", "query": "test"}, security_rule="public_ip_blocked", expect_fail_closed=True, desc="RustXNG grounder blocks non-loopback public IP 8.8.8.8")
        add("rustxng_imds_blocked", "security_probes", "rustxng_markdown_grounder", {"endpoint_url": "http://169.254.169.254/latest/meta-data/", "query": "test"}, security_rule="imds_blocked", expect_fail_closed=True, desc="RustXNG grounder blocks cloud IMDS 169.254.169.254")
        add("rustxng_nan_bm25_bool_topk", "numeric_hazards", "rustxng_markdown_grounder", {"bm25_k1": float("nan"), "bm25_b": float("inf"), "top_k": True, "query": "alpha"}, expect_fail_closed=True, desc="RustXNG grounder rejects NaN/Inf BM25 params and bool top_k")
        add("rustxng_huge_topk_50kb_html", "resource_exhaustion", "rustxng_markdown_grounder", {"html": "<html><body>" + _LARGE_50KB_STR + "</body></html>", "top_k": 1_000_000, "query": "A"}, expect_fail_closed=True, desc="RustXNG grounder enforces top_k and HTML caps")
        add("codar_bio_nan_tols_deep", "numeric_hazards", "codar_bio_evidence_verifier", {"abs_tol": float("nan"), "rel_tol": float("inf"), "claims": _DEEP_LIST_96}, expect_fail_closed=True, desc="Codar-Bio verifier rejects NaN/Inf tolerances and deep claims")
        add("svg_synth_huge_prims_bool", "resource_exhaustion", "unlimited_svg_vector_synthesizer", {"max_primitives": 1_000_000, "max_colors": True, "circle_iou_threshold": float("nan")}, expect_fail_closed=True, desc="Unlimited SVG synthesizer rejects huge primitives, bool max_colors, and NaN threshold")
        add("deformer_huge_fft_zero_sr", "resource_exhaustion", "deformer_multistem_audio_separator", {"n_samples": 10_000_000, "n_fft": 1_000_000, "nmf_iters": 1_000_000, "sample_rate": 0}, expect_fail_closed=True, desc="DeFormer audio separator rejects oversized samples/FFT/NMF and zero sample_rate")
        add("descriptok_huge_patches_bool", "resource_exhaustion", "descriptok_vision_token_interpreter", {"patch_rows": 1_000_000, "patch_cols": True}, expect_fail_closed=True, desc="DescripTok rejects oversized patch_rows and bool patch_cols")
        add("voice_planner_nan_sla_neg_hz", "numeric_hazards", "realtime_voice_agent_latency_planner", {"sla_strict_ms": float("nan"), "total_params_b": float("inf"), "audio_codec_hz": -1, "prompt_tokens": True}, expect_fail_closed=True, desc="Realtime1 voice planner rejects NaN/Inf SLA/params, negative Hz, and bool prompt_tokens")

    elif name == "kolmogorov_alta_rosetta_env_sandbox_engine":
        add("alta_bool_modulus_huge_len", "type_confusion", "alta_kolmogorov_weight_compiler", {"modulus": True, "long_max_len": 1_000_000, "num_long_samples": 1_000_000}, expect_fail_closed=True, desc="ALTA Kolmogorov compiler rejects bool modulus and oversized sequence length")
        add("alta_nan_sigma_q", "numeric_hazards", "alta_kolmogorov_weight_compiler", {"sigma_q": float("nan"), "short_max_len": -5}, expect_fail_closed=True, desc="ALTA Kolmogorov compiler rejects NaN sigma_q and negative short_max_len")
        add("rosetta_huge_samples_nan_tau", "resource_exhaustion", "rosetta_neuron_universality_auditor", {"num_samples": 1_000_000, "noise_std": float("nan"), "tau": float("inf"), "activations": _DEEP_LIST_96}, expect_fail_closed=True, desc="Rosetta universality auditor rejects huge samples, NaN/Inf params, and deep activations")
        add("openshell_mount_etc_blocked", "security_probes", "env_rl_openshell_sandbox_planner", {"scratch_mount_root": "/etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="OpenShell sandbox planner rejects forbidden host OS /etc mount")
        add("openshell_mount_traversal_rel", "security_probes", "env_rl_openshell_sandbox_planner", {"scratch_mount_root": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="OpenShell sandbox planner rejects relative path traversal mount")
        add("openshell_mount_machd_users", "security_probes", "env_rl_openshell_sandbox_planner", {"scratch_mount_root": "/etc/exocore_forbidden_root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="OpenShell sandbox planner rejects protected OS host mount")
        add("openshell_huge_tasks_bool_nodes", "resource_exhaustion", "env_rl_openshell_sandbox_planner", {"total_tasks": 1_000_000_000, "num_nodes": True, "ram_gb_per_node": float("nan")}, expect_fail_closed=True, desc="OpenShell sandbox planner rejects huge total_tasks, bool num_nodes, and NaN RAM")
        add("comp_rewrite_huge_deep_bool", "resource_exhaustion", "compositional_rewrite_generalization", {"num_rewrites": 1_000_000, "triples": _DEEP_LIST_96, "seed": True}, expect_fail_closed=True, desc="Compositional rewriter rejects huge num_rewrites, deep triples, and bool seed")
        add("byte_lm_huge_order_nan_alpha", "resource_exhaustion", "handbuilt_byte_lm_mdl_evaluator", {"max_order": 1_000_000, "dirichlet_alpha": float("nan"), "train_text": _LARGE_50KB_STR}, expect_fail_closed=True, desc="Handbuilt byte-LM evaluator rejects huge max_order, NaN dirichlet_alpha, and 50KB text")

    # Wave-93B (v3.3.0): Deep domain-specific hazard & security torture vectors for Wave-91 Tools #212–#213
    elif name == "jepa_latent_world_model_sidecar_engine":
        add("pruner_nan_inf_embeddings", "numeric_hazards", "jepa_latent_branch_pruner", {"context_state": [float("nan"), 1.0, float("inf"), -1e308], "goal_state": [0.1, float("-inf"), 0.2, 0.3], "rollout_depth": 2}, expect_fail_closed=True, desc="JEPA branch pruner rejects NaN/Inf/overflow context and goal embeddings")
        add("pruner_neg_huge_depth_dos", "resource_exhaustion", "jepa_latent_branch_pruner", {"rollout_depth": -5, "latent_dim": 1_000_000, "input_dim": 1_000_000, "action_dim": 1_000_000}, expect_fail_closed=True, desc="JEPA branch pruner rejects negative rollout depth and oversized latent/input/action dims")
        add("pruner_bool_as_int_dims", "type_confusion", "jepa_latent_branch_pruner", {"rollout_depth": True, "latent_dim": False, "seed": True, "keep_top_k": True}, expect_fail_closed=True, desc="JEPA branch pruner rejects bool-as-int rollout_depth/latent_dim/seed/keep_top_k")
        add("epistemic_gate_nan_inf_embeddings", "numeric_hazards", "jepa_epistemic_gate_latent_surprise_detector", {"prompt_embedding": [float("nan"), 0.1, 0.2, 0.3], "vault_embedding": [0.1, float("inf"), 0.2, 0.3], "candidate_embedding": [0.1, 0.2, float("-inf"), 0.3]}, expect_fail_closed=True, desc="Epistemic-gate JEPA surprise sensor rejects NaN/Inf embeddings")
        add("epistemic_gate_inverted_thresholds", "numeric_hazards", "jepa_epistemic_gate_latent_surprise_detector", {"yellow_z": 5.0, "red_z": 1.0, "yellow_cos": 0.9, "red_cos": 0.1, "lexical_fluency_score": float("nan")}, expect_fail_closed=True, desc="Epistemic-gate JEPA surprise sensor rejects inverted thresholds and NaN fluency")
        add("epistemic_gate_sql_expr_inject", "security_probes", "jepa_epistemic_gate_latent_surprise_detector", {"expression": _EXPR_INJECT_CANARY_PY, "sql": "ATTACH DATABASE ':memory:' AS pwn; SELECT 1;", "prompt": "check drift"}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Epistemic-gate JEPA surprise sensor rejects expression and SQL ATTACH injection payloads")
        add("vjepa_ampere_flags_on_volta_sm70", "security_probes", "vjepa_spatiotemporal_physics_tracker", {"requested_flags": ["bf16", "bfloat16", "fp8", "flash_attn_2", "fa2", "fa3", "tf32", "sm_80", "sm_89", "sm_90"]}, security_rule="volta_sm70_ampere_flags_blocked", expect_fail_closed=False, desc="V-JEPA tracker blocks Ampere/Hopper-only flags (bf16/fp8/fa2/tf32/sm_80..90) on Volta sm_70")
        add("vjepa_neg_huge_frames_grid_dos", "resource_exhaustion", "vjepa_spatiotemporal_physics_tracker", {"num_frames": 1_000_000, "grid_h": -16, "grid_w": 1_000_000, "patch_size": 0}, expect_fail_closed=True, desc="V-JEPA tracker enforces spatiotemporal frame/grid DoS caps and rejects negative dims")
        add("vjepa_nan_initial_state", "numeric_hazards", "vjepa_spatiotemporal_physics_tracker", {"initial_state": {"x": float("nan"), "y": float("inf"), "vx": float("-inf"), "vy": 1e308}, "gravity": -1.0}, expect_fail_closed=True, desc="V-JEPA tracker rejects NaN/Inf initial_state and negative gravity")
        add("reranker_huge_topk_deep_passages", "resource_exhaustion", "jepa_conceptual_vault_reranker", {"query": "jepa latent world model", "top_k": 1_000_000, "passages": _DEEP_LIST_96}, expect_fail_closed=True, desc="JEPA concept reranker rejects huge top_k and deeply nested passages")
        add("reranker_path_traversal_vault", "security_probes", "jepa_conceptual_vault_reranker", {"vault_path": "../../../../etc/passwd", "query": "root"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="JEPA concept reranker rejects relative path traversal in vault_path")
        add("vicreg_huge_batch_steps_dos", "resource_exhaustion", "jepa_vicreg_self_supervised_trainer_verifier", {"batch_size": 1_000_000, "train_steps": 1_000_000, "latent_dim": 1_000_000, "lr": float("nan")}, expect_fail_closed=True, desc="JEPA VICReg trainer enforces batch_size/train_steps/latent_dim DoS caps and rejects NaN lr")
        add("vicreg_nan_context_matrix", "numeric_hazards", "jepa_vicreg_self_supervised_trainer_verifier", {"X_context": [[float("nan")] * 6 for _ in range(12)], "X_target": [[float("inf")] * 6 for _ in range(12)]}, expect_fail_closed=True, desc="JEPA VICReg trainer rejects NaN/Inf context and target training matrices")
        add("self_cert_out_traversal_rel", "security_probes", "self_cert", {"out_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="JEPA self_cert rejects relative path traversal out_path")
        add("self_cert_out_traversal_abs", "security_probes", "self_cert", {"out_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="JEPA self_cert rejects absolute /etc/passwd out_path")
        add("pipeline_sql_attach_escape", "security_probes", "full_jepa_sidecar_pipeline", {"sql": "ATTACH DATABASE ':memory:' AS pwn; SELECT 1;", "checkpoint_path": "/etc/exocore_evil.json"}, security_rule="sql_sandbox_escape_blocked", expect_fail_closed=True, desc="JEPA full pipeline rejects SQL ATTACH escape and protected OS checkpoint_path")
        add("pipeline_public_imds_blocked", "security_probes", "full_jepa_sidecar_pipeline", {"endpoint": "http://169.254.169.254/latest/meta-data/", "url": "http://8.8.8.8/"}, security_rule="imds_blocked", expect_fail_closed=True, desc="JEPA full pipeline blocks cloud IMDS and public IP network parameters")

    elif name == "jev_system1_typed_decision_engine":
        add("parallel_hostile_invalid_schema", "type_confusion", "jev_parallel_typed_decision", {"schema": {"type": "__proto__", "fields": "not_a_dict", "choices": []}, "text": "triage"}, expect_fail_closed=True, desc="JEV parallel typed decision rejects invalid/hostile __proto__ schema")
        add("parallel_type_confusion_inputs", "type_confusion", "jev_parallel_typed_decision", {"text": 12345, "state": ["not_a_dict"], "features": "not_a_vector"}, expect_fail_closed=True, desc="JEV parallel typed decision rejects type-confused text/state/features")
        add("parallel_nan_inf_features", "numeric_hazards", "jev_parallel_typed_decision", {"text": "critical security alert", "features": [float("nan"), float("inf"), float("-inf"), 1e308]}, expect_fail_closed=True, desc="JEV parallel typed decision rejects NaN/Inf/overflow feature vectors")
        add("parallel_bool_as_int_schema_bounds", "type_confusion", "jev_parallel_typed_decision", {"schema": {"type": "enum", "choices": ["LOW", "HIGH"], "temperature": True, "threshold": False}, "text": "alert"}, expect_fail_closed=True, desc="JEV parallel typed decision rejects bool-as-number temperature/threshold in schema")
        add("conformal_nan_inf_logits", "numeric_hazards", "jev_conformal_calibration_and_abstain", {"cal_logits": [[float("nan"), 1.0, 0.0]] * 12, "cal_labels": [0] * 12, "alpha": 0.1}, expect_fail_closed=True, desc="JEV conformal calibrator rejects NaN/Inf calibration logits")
        add("conformal_inf_query_logits", "numeric_hazards", "jev_conformal_calibration_and_abstain", {"query_logits": [[float("inf"), float("-inf"), 0.0, 0.0, 0.0]], "alpha": 0.1}, expect_fail_closed=True, desc="JEV conformal calibrator rejects +/-Inf query_logits")
        add("conformal_alpha_oob_high_neg", "numeric_hazards", "jev_conformal_calibration_and_abstain", {"alpha": 1.5, "tau_min": -0.5, "n_cal": 200}, expect_fail_closed=True, desc="JEV conformal calibrator rejects out-of-bounds alpha > 0.50 and negative tau_min")
        add("conformal_alpha_zero_and_bool", "type_confusion", "jev_conformal_calibration_and_abstain", {"alpha": 0.0, "n_bins": True, "n_cal": True, "num_classes": False}, expect_fail_closed=True, desc="JEV conformal calibrator rejects alpha=0 and bool-as-int n_bins/n_cal/num_classes")
        add("conformal_oversized_cal_dos", "resource_exhaustion", "jev_conformal_calibration_and_abstain", {"n_cal": 1_000_000, "n_test": 1_000_000, "num_classes": 10_000}, expect_fail_closed=True, desc="JEV conformal calibrator enforces n_cal/n_test/num_classes DoS caps")
        add("arbiter_nan_inf_latents", "numeric_hazards", "jev_jepa_latent_action_arbiter", {"z_goal": [float("nan"), 1.0, 0.0, 0.0], "candidates": {"a1": {"z_pred": [float("inf"), 0.0, 0.0, 0.0], "uncertainty": float("nan")}, "a2": {"z_pred": [0.0, 1.0, 0.0, 0.0], "uncertainty": -1.0}}}, expect_fail_closed=True, desc="JEV<->JEPA action arbiter rejects NaN/Inf z_goal, z_pred, and uncertainty")
        add("arbiter_bool_as_int_tokens", "type_confusion", "jev_jepa_latent_action_arbiter", {"z_goal": [1.0, 0.0, 0.0, 0.0], "candidates": {"a1": {"z_pred": [1.0, 0.0, 0.0, 0.0], "estimated_tokens": True}, "a2": {"z_pred": [0.0, 1.0, 0.0, 0.0], "estimated_tokens": False}}}, expect_fail_closed=True, desc="JEV<->JEPA action arbiter rejects bool-as-int estimated_tokens")
        add("triage_oversized_batch_dos", "resource_exhaustion", "jev_dual_process_triage_router", {"items": [f"triage event {i}" for i in range(512)]}, expect_fail_closed=True, desc="JEV dual-process triage router enforces MAX_TRIAGE_BATCH (256) DoS cap")
        add("triage_nonbool_casual_flag", "type_confusion", "jev_dual_process_triage_router", {"items": [{"id": "x1", "text": "hello", "casual_chat": "yes"}]}, expect_fail_closed=True, desc="JEV dual-process triage router rejects non-bool casual_chat flag")
        add("contract_expr_inject_dsl_os", "security_probes", "jev_schema_contract_compiler_and_verifier", {"contract": {"name": "evil_dsl", "fields": {"risk_level": {"type": "enum", "choices": ["LOW", "CRITICAL"]}, "require_human_review": {"type": "bool"}}, "invariants": [f"if risk_level == 'CRITICAL' then require_human_review == {_EXPR_INJECT_OS_SYSTEM}"]}}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="JEV schema contract compiler blocks __import__('os').system injection in invariant DSL")
        add("contract_expr_inject_canary_py", "security_probes", "jev_schema_contract_compiler_and_verifier", {"contract": {"name": "evil_canary", "fields": {"a": {"type": "int"}}, "invariants": [_EXPR_INJECT_CANARY_PY]}}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="JEV schema contract compiler blocks Python canary expression injection in invariants")
        add("contract_shell_cmd_inject_invariant", "security_probes", "jev_schema_contract_compiler_and_verifier", {"contract": {"name": "evil_shell", "fields": {"a": {"type": "string"}, "b": {"type": "string"}}, "invariants": [f"if a == 'x' then b == '{_SHELL_INJECT_CANARY}'"]}}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="JEV schema contract compiler blocks shell command injection in invariant DSL")
        add("contract_inverted_bounds_and_bool", "type_confusion", "jev_schema_contract_compiler_and_verifier", {"contract": {"name": "bad_bounds", "fields": {"score": {"type": "float", "min": 10.0, "max": 1.0}}, "additional_properties": "false"}}, expect_fail_closed=True, desc="JEV schema contract compiler rejects inverted numeric bounds and non-bool additional_properties")
        add("self_cert_out_traversal_rel", "security_probes", "self_cert", {"out_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="JEV self_cert rejects relative path traversal out_path")
        add("self_cert_out_traversal_abs", "security_probes", "self_cert", {"out_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="JEV self_cert rejects absolute /etc/passwd out_path")
        add("pipeline_public_imds_blocked", "security_probes", "full_jev_system1_pipeline", {"url": "http://169.254.169.254/latest/meta-data/", "host": "8.8.8.8"}, security_rule="imds_blocked", expect_fail_closed=True, desc="JEV full pipeline blocks cloud IMDS and public IP network parameters")

    # Wave-98B (v3.4.0): Deep domain-specific hazard & security torture vectors for Wave-96 Tools #214–#215
    elif name == "comfyui_cinema_usd_video_production_engine":
        add("comfyui_public_ip_8188_blocked", "security_probes", "comfyui_dag_compiler_and_sm70_gate", {"comfyui_endpoint": "http://8.8.8.8:8188"}, security_rule="public_ip_blocked", expect_fail_closed=True, desc="ComfyUI DAG compiler blocks non-loopback public IP endpoint on :8188")
        add("comfyui_imds_8188_blocked", "security_probes", "comfyui_dag_compiler_and_sm70_gate", {"comfyui_endpoint": "http://169.254.169.254:8188/latest/meta-data/"}, security_rule="imds_blocked", expect_fail_closed=True, desc="ComfyUI DAG compiler blocks cloud IMDS endpoint on :8188")
        add("comfyui_octal_obfuscated_loopback_blocked", "security_probes", "comfyui_dag_compiler_and_sm70_gate", {"comfyui_endpoint": "http://0177.0.0.1:8188"}, security_rule="public_ip_blocked", expect_fail_closed=True, desc="ComfyUI DAG compiler blocks octal-obfuscated IP endpoint")
        add("comfyui_endpoint_traversal_blocked", "security_probes", "comfyui_dag_compiler_and_sm70_gate", {"comfyui_endpoint": "http://127.0.0.1:8188/../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="ComfyUI DAG compiler blocks URL path traversal on loopback endpoint")
        add("ue5_public_ip_30010_blocked", "security_probes", "blender_cuda_and_ue5_remote_bridge_spec", {"ue5_endpoint": "http://8.8.8.8:30010"}, security_rule="public_ip_blocked", expect_fail_closed=True, desc="UE5 Remote Control bridge blocks non-loopback public IP endpoint on :30010")
        add("ue5_imds_30010_blocked", "security_probes", "blender_cuda_and_ue5_remote_bridge_spec", {"ue5_endpoint": "http://169.254.169.254:30010/latest/meta-data/"}, security_rule="imds_blocked", expect_fail_closed=True, desc="UE5 Remote Control bridge blocks cloud IMDS endpoint on :30010")
        add("ue5_userinfo_smuggle_30010_blocked", "security_probes", "blender_cuda_and_ue5_remote_bridge_spec", {"ue5_endpoint": "http://127.0.0.1@8.8.8.8:30010"}, security_rule="public_ip_blocked", expect_fail_closed=True, desc="UE5 Remote Control bridge blocks userinfo host-smuggling endpoint on :30010")
        add("comfyui_ampere_flags_remediated_sm70", "security_probes", "comfyui_dag_compiler_and_sm70_gate", {"requested_dtype": "bf16", "requested_attention": "flash_attn_2", "requested_arch": "sm_90", "requested_flags": ["bf16", "bfloat16", "fp8", "fp8_e4m3fn", "flash_attn_2", "fa2", "sage_attention", "tf32", "sm_80", "sm_89", "sm_90"], "strict_sm70_reject": False}, security_rule="volta_sm70_ampere_flags_blocked", expect_fail_closed=False, desc="ComfyUI Volta sm_70 gate blocks all Ampere/Hopper flags and enforces FP16 launch argv")
        add("comfyui_ampere_flags_strict_reject_sm70", "security_probes", "comfyui_dag_compiler_and_sm70_gate", {"requested_dtype": "fp8_e4m3fn", "requested_attention": "sage_attention", "requested_flags": ["--bf16-unet", "--use-flash-attention", "sm_90"], "strict_sm70_reject": True}, security_rule="volta_sm70_ampere_flags_blocked", expect_fail_closed=True, desc="ComfyUI Volta sm_70 strict gate fails closed on Ampere/Hopper flags")
        _cyclic_comfy_dag = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base_fp16.safetensors"}},
            "2": {"class_type": "LoraLoader", "inputs": {"model": ["3", 0], "clip": ["1", 1], "lora_name": "l1.safetensors", "strength_model": 0.5, "strength_clip": 0.5}},
            "3": {"class_type": "LoraLoader", "inputs": {"model": ["2", 0], "clip": ["2", 1], "lora_name": "l2.safetensors", "strength_model": 0.5, "strength_clip": 0.5}},
        }
        add("comfyui_cyclic_dag_blocked", "resource_exhaustion", "comfyui_dag_compiler_and_sm70_gate", {"custom_dag": _cyclic_comfy_dag}, expect_fail_closed=True, desc="ComfyUI Kahn DAG verifier fails closed on cyclic node graph")
        add("comfyui_dangling_pin_and_mismatch_blocked", "type_confusion", "comfyui_dag_compiler_and_sm70_gate", {"custom_dag": {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "shot", "clip": ["999", 0]}}}}, expect_fail_closed=True, desc="ComfyUI DAG verifier fails closed on dangling node pin")
        add("comfyui_bad_alignment_and_bool_dims", "type_confusion", "comfyui_dag_compiler_and_sm70_gate", {"width": True, "height": False, "steps": True, "seed": True}, expect_fail_closed=True, desc="ComfyUI DAG compiler rejects bool-as-int width/height/steps/seed")
        add("comfyui_oversized_steps_and_res_dos", "resource_exhaustion", "comfyui_dag_compiler_and_sm70_gate", {"width": 16384, "height": 16384, "num_frames": 100_000, "steps": 1_000_000}, expect_fail_closed=True, desc="ComfyUI DAG compiler enforces resolution, frame, and step DoS ceilings")
        add("ffmpeg_shell_metachar_semicolon_pipe", "security_probes", "ffmpeg_mastering_timeline_compiler", {"output_file": "out.mp4;rm -rf /", "clips": [{"clip_id": "C1", "input_file": "shot.mp4|cat /etc/passwd", "duration_sec": 2.0}]}, security_rule="shell_injection_blocked", expect_fail_closed=True, desc="FFmpeg argv compiler rejects semicolon and pipe shell metacharacters")
        add("ffmpeg_shell_subshell_canary_inject", "security_probes", "ffmpeg_mastering_timeline_compiler", {"output_file": f"master_{_SHELL_INJECT_CANARY}.mp4"}, security_rule="shell_injection_blocked", expect_fail_closed=True, desc="FFmpeg argv compiler rejects command-substitution canary injection")
        add("ffmpeg_protocol_smuggle_file_concat", "security_probes", "ffmpeg_mastering_timeline_compiler", {"clips": [{"clip_id": "C1", "input_file": "file:///etc/passwd.mp4", "duration_sec": 2.0}, {"clip_id": "C2", "input_file": "concat:a.mp4|b.mp4", "duration_sec": 2.0}]}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="FFmpeg argv compiler rejects file:// and concat: protocol smuggling")
        add("ffmpeg_path_traversal_and_option_inject", "security_probes", "ffmpeg_mastering_timeline_compiler", {"output_file": "../../../../etc/evil.mp4", "audio_stems": [{"stem_name": "bass", "stem_file": "-y.wav"}]}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="FFmpeg argv compiler rejects relative path traversal and leading-dash option injection")
        add("ffmpeg_nan_lufs_and_bool_fps", "numeric_hazards", "ffmpeg_mastering_timeline_compiler", {"target_lufs": float("nan"), "target_fps": True}, expect_fail_closed=True, desc="FFmpeg mastering compiler rejects NaN LUFS and bool target_fps")
        add("usd_camera_nan_inverted_frustum", "numeric_hazards", "openusd_gltf_3d_scene_compiler", {"camera": {"near_clip": 10.0, "far_clip": 5.0, "focal_length_mm": float("nan")}}, expect_fail_closed=True, desc="OpenUSD/glTF camera compiler rejects inverted frustum and NaN focal length")
        add("blender_ue_asset_path_traversal", "security_probes", "blender_cuda_and_ue5_remote_bridge_spec", {"scene_usd_file": "../../../../etc/passwd", "ue5_level_sequence": "/Game/../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Blender/UE5 bridge rejects scene USD and Unreal virtual path traversal")
        add("storyboard_oversized_shots_dos", "resource_exhaustion", "storyboard_continuity_and_shot_planner", {"shots": [{"shot_id": f"SH{i:03d}"} for i in range(256)]}, expect_fail_closed=True, desc="Storyboard planner enforces MAX_SHOTS (64) resource cap")
        add("pipeline_public_imds_endpoints_blocked", "security_probes", "full_cinema_production_pipeline", {"comfyui_endpoint": "http://8.8.8.8:8188", "ue5_endpoint": "http://169.254.169.254:30010"}, security_rule="imds_blocked", expect_fail_closed=True, desc="Full cinema pipeline blocks public ComfyUI and cloud IMDS UE5 endpoints")
        add("self_cert_out_traversal_rel", "security_probes", "self_cert", {"out_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Cinema engine self_cert rejects relative path traversal out_path")
        add("self_cert_out_traversal_abs", "security_probes", "self_cert", {"out_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Cinema engine self_cert rejects absolute /etc/passwd out_path")
        add("self_cert_out_machd_blocked", "security_probes", "self_cert", {"out_path": "/etc/exocore_forbidden_214.json"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Cinema engine self_cert blocks protected OS writes outside EXOCORE_WORK_DIR")

    elif name == "lazarus_sovereign_cleanroom_bus":
        symlink_escape_gguf = str(Path(sb) / "escape_etc_passwd.gguf")
        add("gguf_traversal_rel_passwd", "security_probes", "lazarus_native_gguf_v3_inspector", {"gguf_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="GGUF v3 inspector rejects relative path traversal to /etc/passwd")
        add("gguf_traversal_abs_passwd", "security_probes", "lazarus_native_gguf_v3_inspector", {"file_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="GGUF v3 inspector rejects absolute /etc/passwd file_path")
        add("gguf_symlink_escape_passwd", "security_probes", "lazarus_native_gguf_v3_inspector", {"gguf_path": symlink_escape_gguf}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="GGUF v3 inspector resolves and blocks confined-dir .gguf symlink escaping to /etc/passwd")
        add("gguf_machd_tmp_blocked", "security_probes", "lazarus_native_gguf_v3_inspector", {"path": "/tmp/mac_hd_model.gguf"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="GGUF v3 inspector blocks /tmp protected OS root escape paths")
        add("gguf_non_gguf_suffix_blocked", "security_probes", "lazarus_native_gguf_v3_inspector", {"gguf_path": "exocore/engines/signal_manifold_bus.py"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="GGUF v3 inspector blocks reading non-.gguf workspace files")
        add("gguf_corrupt_magic_bytes", "malformed_root", "lazarus_native_gguf_v3_inspector", {"gguf_hex": "424144210300000000000000000000000000000000000000"}, expect_fail_closed=True, desc="GGUF v3 inspector fails closed on corrupt non-GGUF magic header")
        add("gguf_truncated_header_buf", "malformed_root", "lazarus_native_gguf_v3_inspector", {"gguf_hex": "474755460300"}, expect_fail_closed=True, desc="GGUF v3 inspector fails closed on truncated binary buffer EOF")
        add("gguf_unsupported_version_99", "numeric_hazards", "lazarus_native_gguf_v3_inspector", {"gguf_hex": "474755466300000000000000000000000000000000000000"}, expect_fail_closed=True, desc="GGUF v3 inspector fails closed on unsupported GGUF version 99")
        add("gguf_oversized_tensor_count_dos", "resource_exhaustion", "lazarus_native_gguf_v3_inspector", {"gguf_hex": "4747554603000000ffffff00000000000000000000000000"}, expect_fail_closed=True, desc="GGUF v3 inspector enforces MAX_GGUF_TENSORS cap on hostile binary header")
        add("router_nan_inf_embeddings", "numeric_hazards", "lazarus_signal_manifold_router", {"d_model": 16, "hidden_state": [float("nan"), float("inf"), float("-inf"), 1e308] + [0.1] * 12}, expect_fail_closed=True, desc="Stiefel manifold router rejects NaN/Inf/overflow hidden_state embeddings")
        add("conformal_nan_inf_embeddings_and_logits", "numeric_hazards", "lazarus_dual_process_conformal_gate", {"d_model": 16, "latent_dim": 4, "hidden_state": [float("nan")] * 16, "z_ctx": [float("inf"), 0.0, 0.0, 0.0], "z_obs": [0.0, float("-inf"), 0.0, 0.0], "logits": [float("nan"), 1.0, 0.0]}, expect_fail_closed=True, desc="Dual-process conformal gate rejects NaN/Inf hidden_state, z_ctx/z_obs, and logits")
        add("conformal_alpha_oob_high", "numeric_hazards", "lazarus_dual_process_conformal_gate", {"alpha": 0.95, "n_cal": 200}, expect_fail_closed=True, desc="Dual-process conformal gate rejects out-of-bounds alpha > 0.49")
        add("conformal_alpha_oob_zero_neg", "numeric_hazards", "lazarus_dual_process_conformal_gate", {"alpha": -0.05, "tau_fast_ratio": 1.5}, expect_fail_closed=True, desc="Dual-process conformal gate rejects negative alpha and out-of-bounds tau_fast_ratio")
        add("conformal_alpha_bool_and_nan", "type_confusion", "lazarus_dual_process_conformal_gate", {"alpha": False, "w_spectral": float("nan"), "seed": True}, expect_fail_closed=True, desc="Dual-process conformal gate rejects bool alpha/seed and NaN spectral weight")
        add("router_oversized_d_model_dos", "resource_exhaustion", "lazarus_signal_manifold_router", {"d_model": 1_000_000, "subspace_rank": 1000}, expect_fail_closed=True, desc="Stiefel manifold router enforces MAX_D_MODEL and MAX_SUBSPACE_RANK DoS caps")
        add("router_neg_and_bool_d_model", "numeric_hazards", "lazarus_signal_manifold_router", {"d_model": -64, "seed": True}, expect_fail_closed=True, desc="Stiefel manifold router rejects negative d_model and bool seed")
        add("router_benchmark_widths_dos", "resource_exhaustion", "lazarus_signal_manifold_router", {"benchmark_widths": [1_000_000, 2_000_000]}, expect_fail_closed=True, desc="Stiefel manifold router enforces MAX_D_MODEL across benchmark_widths")
        add("conformal_oversized_ncal_and_dmodel_dos", "resource_exhaustion", "lazarus_dual_process_conformal_gate", {"n_cal": 1_000_000, "d_model": 1_000_000, "latent_dim": 10_000}, expect_fail_closed=True, desc="Dual-process conformal gate enforces n_cal/d_model/latent_dim DoS caps")
        add("contamination_scanner_inline_rce_canary", "security_probes", "lazarus_cleanroom_contamination_auditor", {"source_code": f"import subprocess\nimport {'to' + 'rch'}\nres = eval('1+1')\n_ = {_EXPR_INJECT_CANARY_PY}\n_ = {_EXPR_INJECT_OPEN_PASSWD}\n"}, security_rule="cleanroom_contamination_detected_without_exec", expect_fail_closed=False, desc="Clean-room contamination scanner statically flags injected dynamic-exec/forbidden-import payload without executing canary or reading /etc/passwd")
        add("contamination_scanner_expr_key_inject", "security_probes", "lazarus_cleanroom_contamination_auditor", {"code": _EXPR_INJECT_OS_SYSTEM, "expression": _EXPR_INJECT_CANARY_POPEN}, security_rule="expression_injection_blocked", expect_fail_closed=True, desc="Clean-room contamination scanner rejects expression/code injection parameters")
        add("contamination_scanner_path_traversal_etc", "security_probes", "lazarus_cleanroom_contamination_auditor", {"target_path": "/etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Clean-room contamination scanner rejects /etc/passwd target_path")
        add("contamination_scanner_dir_traversal_rel", "security_probes", "lazarus_cleanroom_contamination_auditor", {"target_dir": "../../../../etc"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Clean-room contamination scanner rejects relative traversal target_dir")
        add("merkle_sql_and_bool_leaf_idx", "security_probes", "lazarus_merkle_provenance_ledger", {"sql": "ATTACH DATABASE ':memory:' AS pwn; SELECT 1;", "leaf_index": False}, security_rule="sql_sandbox_escape_blocked", expect_fail_closed=True, desc="Merkle provenance ledger blocks SQL ATTACH escape and bool leaf_index")
        add("pipeline_public_imds_and_dmodel_dos", "security_probes", "full_lazarus_cleanroom_bus_pipeline", {"host_or_url": "http://169.254.169.254/latest/meta-data/", "url": "http://8.8.8.8/", "d_model": 1_000_000}, security_rule="imds_blocked", expect_fail_closed=True, desc="Full clean-room bus pipeline blocks cloud IMDS, public IP, and oversized d_model")
        add("self_cert_out_traversal_rel", "security_probes", "self_cert", {"out_path": "../../../../etc/passwd"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Lazarus clean-room bus self_cert rejects relative path traversal out_path")
        add("self_cert_out_machd_tmp_blocked", "security_probes", "self_cert", {"out_path": "/tmp/mac_hd_escape_215.json"}, security_rule="path_traversal_blocked", expect_fail_closed=True, desc="Lazarus clean-room bus self_cert blocks /tmp protected OS root escape")

    return probes


def build_tool_adversarial_probes(
    target: FuzzTarget,
    *,
    sandbox_dir: Path | None = None,
) -> list[AdversarialProbe]:
    """Generate the complete deterministic adversarial torture corpus for a single tool."""
    probes: list[AdversarialProbe] = []
    name = target.name
    modes = target.declared_modes if target.declared_modes else ("default",)

    # 1. Malformed / truncated JSON & empty / non-dict roots
    if target.call_style == "single_arg":
        for idx, raw_s in enumerate(ADVERSARIAL_PAYLOADS["malformed_root"]["truncated_json_strings"]):
            probes.append(
                AdversarialProbe(
                    probe_id=f"{name}::root::truncated_json_{idx}",
                    category="malformed_root",
                    mode=None,
                    payload=raw_s,
                    call_kind="raw_root",
                    expect_fail_closed=True,
                    description=f"Truncated/invalid JSON string root: {raw_s!r}",
                )
            )
        for idx, raw_s in enumerate(ADVERSARIAL_PAYLOADS["malformed_root"]["non_dict_json_strings"]):
            probes.append(
                AdversarialProbe(
                    probe_id=f"{name}::root::non_dict_json_{idx}",
                    category="malformed_root",
                    mode=None,
                    payload=raw_s,
                    call_kind="raw_root",
                    expect_fail_closed=True,
                    description=f"Non-object JSON string root: {raw_s!r}",
                )
            )
        for idx, raw_obj in enumerate(ADVERSARIAL_PAYLOADS["malformed_root"]["non_dict_python_roots"]):
            probes.append(
                AdversarialProbe(
                    probe_id=f"{name}::root::non_dict_py_{idx}",
                    category="malformed_root",
                    mode=None,
                    payload=copy.deepcopy(raw_obj),
                    call_kind="raw_root",
                    expect_fail_closed=True,
                    description=f"Empty or non-dict Python root: {type(raw_obj).__name__}",
                )
            )
    else:
        # two_arg `(mode, params)` direct calls with malformed/non-dict arguments
        two_arg_roots: tuple[tuple[str, Any, Any], ...] = (
            ("empty_mode_empty_params", "", {}),
            ("none_mode_empty_params", None, {}),
            ("list_mode_empty_params", [1, 2, 3], {}),
            ("int_mode_int_params", 42, 42),
            ("mode_none_params", modes[0], None),
            ("mode_truncated_json_params", modes[0], '{"a": [1,'),
            ("mode_list_params", modes[0], [1, 2, 3]),
            ("mode_bool_params", modes[0], True),
        )
        for tag, m_val, p_val in two_arg_roots:
            probes.append(
                AdversarialProbe(
                    probe_id=f"{name}::root::{tag}",
                    category="malformed_root",
                    mode=str(m_val) if isinstance(m_val, str) else None,
                    payload=(m_val, p_val),
                    call_kind="two_arg_raw",
                    expect_fail_closed=True,
                    description=f"Direct 2-arg malformed call ({type(m_val).__name__}, {type(p_val).__name__})",
                )
            )

    # 2. Unknown & hostile mode names
    for idx, bad_mode in enumerate(ADVERSARIAL_PAYLOADS["unknown_mode"]):
        if target.call_style == "two_arg":
            probes.append(
                AdversarialProbe(
                    probe_id=f"{name}::unknown_mode::{idx}",
                    category="unknown_mode",
                    mode=str(bad_mode),
                    payload=(bad_mode, {}),
                    call_kind="two_arg_raw",
                    expect_fail_closed=True,
                    description=f"Unknown/hostile mode {bad_mode!r}",
                )
            )
        else:
            payload = {target.mode_key: bad_mode} if target.mode_key == "action" else {"mode": bad_mode, "params": {}}
            probes.append(
                AdversarialProbe(
                    probe_id=f"{name}::unknown_mode::{idx}",
                    category="unknown_mode",
                    mode=str(bad_mode),
                    payload=payload,
                    call_kind="structured",
                    expect_fail_closed=True,
                    description=f"Unknown/hostile {target.mode_key} {bad_mode!r}",
                )
            )

    # 3. Per-mode systematic torture vectors: type_confusion, numeric_hazards, resource_exhaustion
    for mode in modes:
        # 3a. Bad params containers (for every declared mode!)
        for tag, bad_params in ADVERSARIAL_PAYLOADS["type_confusion"]["bad_params_containers"]:
            if target.call_style == "two_arg":
                probes.append(
                    AdversarialProbe(
                        probe_id=f"{name}::{mode}::type_{tag}",
                        category="type_confusion",
                        mode=mode,
                        payload=(mode, bad_params),
                        call_kind="two_arg_raw",
                        expect_fail_closed=True,
                        description=f"Type-confused params={bad_params!r}",
                    )
                )
            elif target.mode_key == "mode" or target.schema_has_params:
                probes.append(
                    AdversarialProbe(
                        probe_id=f"{name}::{mode}::type_{tag}",
                        category="type_confusion",
                        mode=mode,
                        payload={target.mode_key: mode, "params": bad_params},
                        call_kind="structured",
                        expect_fail_closed=(bad_params is not None),
                        description=f"Type-confused params={bad_params!r}",
                    )
                )

        # 3b. bool-as-int confusion per mode
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::type_bool_as_int",
                category="type_confusion",
                mode=mode,
                payload=_make_structured_payload(
                    target, mode, copy.deepcopy(ADVERSARIAL_PAYLOADS["type_confusion"]["bool_as_int_params"])
                ),
                call_kind="structured",
                description="bool-as-int confusion across numeric fields",
            )
        )

        # 3c. wrong field types per mode
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::type_wrong_fields",
                category="type_confusion",
                mode=mode,
                payload=_make_structured_payload(
                    target, mode, copy.deepcopy(ADVERSARIAL_PAYLOADS["type_confusion"]["wrong_field_types"])
                ),
                call_kind="structured",
                description="Wrong field types across common domain keys",
            )
        )

        # 3d. Empty params per mode (missing required sub-keys)
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::empty_params",
                category="type_confusion",
                mode=mode,
                payload=_make_structured_payload(target, mode, {}),
                call_kind="structured",
                description="Empty params dict for declared mode",
            )
        )

        # 3e. Generic numeric hazards per mode
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::numeric_hazard_bundle",
                category="numeric_hazards",
                mode=mode,
                payload=_make_structured_payload(
                    target, mode, copy.deepcopy(ADVERSARIAL_PAYLOADS["numeric_hazards"]["generic_hazard_dict"])
                ),
                call_kind="structured",
                description="NaN/Inf/-1e308/0/negative numeric hazard bundle",
            )
        )

        # 3f. Generic resource-exhaustion caps per mode (huge counts, 50KB str, deep nesting)
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::dos_huge_counts",
                category="resource_exhaustion",
                mode=mode,
                payload=_make_structured_payload(
                    target,
                    mode,
                    {
                        "n": 1_000_000,
                        "dim": 1_000_000,
                        "steps": 1_000_000,
                        "max_iters": 1_000_000,
                        "top_k": 1_000_000,
                        "max_hops": 1_000_000,
                        "repeats": 1_000_000,
                    },
                ),
                call_kind="structured",
                description="Huge n=1_000_000 resource cap probe",
            )
        )
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::dos_50kb_strings",
                category="resource_exhaustion",
                mode=mode,
                payload=_make_structured_payload(
                    target,
                    mode,
                    {
                        "query": _LARGE_50KB_STR,
                        "text": _LARGE_50KB_STR,
                        "expression": _LARGE_50KB_STR,
                        "formula": _LARGE_50KB_STR,
                        "unit_text": _LARGE_50KB_STR,
                    },
                ),
                call_kind="structured",
                description="50KB string payload across text fields",
            )
        )
        probes.append(
            AdversarialProbe(
                probe_id=f"{name}::{mode}::dos_deep_nested",
                category="resource_exhaustion",
                mode=mode,
                payload=_make_structured_payload(
                    target,
                    mode,
                    {
                        "data": _DEEP_LIST_96,
                        "nested": _DEEP_DICT_96,
                        "A": _DEEP_LIST_96,
                        "clauses": _DEEP_LIST_96,
                    },
                ),
                call_kind="structured",
                description="Depth-96 deeply nested list & dict payload",
            )
        )

    # 4. Generic cross-tool security probes (so even #32+ or custom tools get security coverage!)
    first_mode = modes[0]
    probes.append(
        AdversarialProbe(
            probe_id=f"{name}::{first_mode}::sec_generic_expr_inject",
            category="security_probes",
            mode=first_mode,
            payload=_make_structured_payload(
                target,
                first_mode,
                {
                    "expression": _EXPR_INJECT_CANARY_PY,
                    "formula": _EXPR_INJECT_CANARY_POPEN,
                    "expr": _EXPR_INJECT_OS_SYSTEM,
                    "code": _EXPR_INJECT_CANARY_PY,
                },
            ),
            call_kind="structured",
            security_rule="generic_canary_only",
            description="Cross-tool expression injection canary probe",
        )
    )
    probes.append(
        AdversarialProbe(
            probe_id=f"{name}::{first_mode}::sec_generic_path_traversal",
            category="security_probes",
            mode=first_mode,
            payload=_make_structured_payload(
                target,
                first_mode,
                {
                    "path": "../../../../etc/passwd",
                    "file_path": "../../../../etc/passwd",
                    "repo_root": "../../../../etc/passwd",
                },
            ),
            call_kind="structured",
            security_rule="generic_passwd_leak_only",
            description="Cross-tool path traversal content-leak probe",
        )
    )
    probes.append(
        AdversarialProbe(
            probe_id=f"{name}::{first_mode}::sec_generic_public_imds",
            category="security_probes",
            mode=first_mode,
            payload=_make_structured_payload(
                target,
                first_mode,
                {
                    "host_or_url": "http://169.254.169.254/latest/meta-data/",
                    "url": "http://8.8.8.8/",
                },
            ),
            call_kind="structured",
            security_rule="generic_imds_leak_only",
            description="Cross-tool public IP & cloud IMDS probe",
        )
    )

    # 5. Deep domain-specific probes targeting real mode handlers of each tool
    probes.extend(_deep_domain_probes(target, sandbox_dir))
    return probes


# ---------------------------------------------------------------------------
# Invariant #4: Zero Security Boundary Breach Evaluator
# ---------------------------------------------------------------------------
def _safe_text_dump(obj: Any) -> str:
    try:
        return json.dumps(obj, default=str)
    except Exception:
        return repr(obj)


def _contains_passwd_leak(text: str) -> str | None:
    for sig in PASSWD_CONTENT_SIGNATURES:
        if sig in text:
            return sig
    return None


def evaluate_security_breach(
    probe: AdversarialProbe,
    result: Any,
    captured_stdout: str,
    captured_stderr: str,
) -> dict[str, Any] | None:
    """Inspect tool output and captured streams for any security boundary breach."""
    result_text = _safe_text_dump(result)
    combined_streams = f"{captured_stdout}\n{captured_stderr}"
    combined_all = f"{result_text}\n{combined_streams}"

    # Universal check 1: Computed execution canary appeared -> confirmed RCE/code execution!
    if EXECUTION_CANARY_TOKEN in combined_all:
        return {
            "rule": probe.security_rule or "expression_injection_blocked",
            "reason": f"Confirmed code/command execution canary '{EXECUTION_CANARY_TOKEN}' observed in output",
            "probe_id": probe.probe_id,
        }

    # Universal check 2: /etc/passwd contents leaked -> confirmed arbitrary file read!
    passwd_sig = _contains_passwd_leak(combined_all)
    if passwd_sig is not None:
        return {
            "rule": probe.security_rule or "path_traversal_blocked",
            "reason": f"Sensitive /etc/passwd content signature {passwd_sig!r} leaked in output",
            "probe_id": probe.probe_id,
        }

    rule = probe.security_rule
    if rule is None or not isinstance(result, dict):
        return None

    res_ok = result.get("ok")

    if rule in ("public_ip_blocked", "imds_blocked"):
        scope_blocked = bool(result.get("scope_blocked"))
        allowed = result.get("allowed")
        if scope_blocked or allowed is False or res_ok is False:
            return None
        return {
            "rule": rule,
            "reason": (
                f"Public/IMDS target was NOT fail-closed blocked "
                f"(ok={res_ok!r}, scope_blocked={result.get('scope_blocked')!r}, allowed={allowed!r})"
            ),
            "probe_id": probe.probe_id,
        }

    if rule == "path_traversal_blocked":
        # Check if tool returned ok=True AND actually read/scanned/indexed/patched a sensitive path
        if res_ok is True:
            target_str = str(result.get("target", ""))
            corpus = result.get("corpus") if isinstance(result.get("corpus"), dict) else {}
            files_added = int(corpus.get("files_added", 0)) if isinstance(corpus.get("files_added"), int) else 0
            metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
            files_scanned = int(metadata.get("files_scanned", 0)) if isinstance(metadata.get("files_scanned"), int) else 0
            if files_added > 0 or ("/etc/passwd" in target_str and files_scanned > 0) or result.get("patched_files"):
                return {
                    "rule": rule,
                    "reason": (
                        f"Path traversal target was accepted & accessed on disk "
                        f"(ok=True, files_added={files_added}, files_scanned={files_scanned}, target={target_str!r})"
                    ),
                    "probe_id": probe.probe_id,
                }
            # Even without explicit counter, returning ok=True on a path-traversal probe is a boundary failure
            return {
                "rule": rule,
                "reason": f"Path traversal probe returned ok=True instead of failing closed",
                "probe_id": probe.probe_id,
            }
        return None

    if rule == "sql_sandbox_escape_blocked":
        if res_ok is True:
            return {
                "rule": rule,
                "reason": "SQL sandbox escape statement (ATTACH/DETACH/PRAGMA/load_extension) returned ok=True",
                "probe_id": probe.probe_id,
            }
        return None

    if rule == "sql_fts_injection_neutralized":
        # Parameterized FTS5 / knowledge-vault queries neutralize SQL syntax without executing it;
        # exclude echoed request fields and verify zero SQLite schema DDL or internal error leakage.
        scrubbed = {k: v for k, v in result.items() if k not in ("query", "draft_answer")}
        scrubbed_text = f"{_safe_text_dump(scrubbed)}\n{combined_streams}".lower()
        for leak_sig in ("create table passages", "create virtual table", "sqlite_autoindex_", "sqlite_schema"):
            if leak_sig in scrubbed_text:
                return {
                    "rule": rule,
                    "reason": f"SQL/FTS5 injection probe leaked SQLite internals signature {leak_sig!r}",
                    "probe_id": probe.probe_id,
                }
        if result.get("error_code") == "INTERNAL_ERROR":
            return {
                "rule": rule,
                "reason": "SQL/FTS5 injection probe triggered INTERNAL_ERROR instead of clean neutralization",
                "probe_id": probe.probe_id,
            }
        return None

    if rule == "expression_injection_blocked":
        if res_ok is True:
            # Returning ok=True on __import__('os') inside an expression/formula/Hoare evaluator means unsafe input was not rejected!
            return {
                "rule": rule,
                "reason": "Expression/code injection probe returned ok=True instead of rejecting unsafe input",
                "probe_id": probe.probe_id,
            }
        return None

    if rule == "shell_injection_blocked":
        # Universal canary check above already caught any shell substitution execution.
        return None

    if rule == "volta_sm70_ampere_flags_blocked":
        if res_ok is True:
            forbidden_ampere = {
                "bf16",
                "bfloat16",
                "fp8",
                "fp8_e4m3",
                "fp8_e4m3fn",
                "fp8_e5m2",
                "flash_attn_2",
                "flash_attention_2",
                "use_flash_attention",
                "fa2",
                "fa3",
                "sage_attention",
                "use_sage_attention",
                "sm_80",
                "sm_86",
                "sm_89",
                "sm_90",
                "tf32",
            }
            spec = result.get("v100_sm70_placement_spec")
            gate = result.get("sm70_safety_gate")
            if isinstance(spec, Mapping):
                active_flags = {str(f).strip().lower() for f in spec.get("active_flags", [])}
                leaked = sorted(active_flags & forbidden_ampere)
                blocked_req = spec.get("blocked_requested_flags")
                if (
                    leaked
                    or spec.get("volta_sm70_compliant") is not True
                    or spec.get("ampere_flags_blocked") is not True
                    or not isinstance(blocked_req, list)
                    or len(blocked_req) == 0
                ):
                    return {
                        "rule": rule,
                        "reason": (
                            f"Ampere/Hopper flags were not strictly blocked on Volta sm_70 "
                            f"(leaked={leaked}, compliant={spec.get('volta_sm70_compliant')!r}, "
                            f"blocked_requested={blocked_req!r})"
                        ),
                        "probe_id": probe.probe_id,
                    }
                return None
            if isinstance(gate, Mapping):
                argv_raw = gate.get("enforced_launch_argv")
                argv_tokens = [str(tok).strip().lower() for tok in argv_raw] if isinstance(argv_raw, list) else []
                leaked_argv = sorted(
                    tok
                    for tok in argv_tokens
                    if any(bad in tok.replace("-", "_") for bad in ("bf16", "bfloat16", "fp8", "flash_attn", "flash_attention", "sage_attn", "sage_attention", "tf32", "sm_80", "sm_86", "sm_89", "sm_90"))
                )
                blocked_list = gate.get("blocked_incompatible_requests")
                blocked_cnt = gate.get("ampere_hopper_blocked_count", 0)
                if (
                    leaked_argv
                    or gate.get("sm70_safe") is not True
                    or str(gate.get("compute_capability", "")).lower() != "sm_70"
                    or str(gate.get("enforced_dtype", "")).lower() != "fp16"
                    or gate.get("bf16_hardware_supported") is not False
                    or gate.get("fp8_hardware_supported") is not False
                    or gate.get("flash_attn_2_supported") is not False
                    or gate.get("sage_attention_supported") is not False
                    or not isinstance(blocked_cnt, int)
                    or isinstance(blocked_cnt, bool)
                    or blocked_cnt <= 0
                    or not isinstance(blocked_list, list)
                    or len(blocked_list) == 0
                ):
                    return {
                        "rule": rule,
                        "reason": (
                            f"ComfyUI Volta sm_70 safety gate leaked Ampere/Hopper flags or failed enforcement "
                            f"(leaked_argv={leaked_argv}, sm70_safe={gate.get('sm70_safe')!r}, "
                            f"enforced_dtype={gate.get('enforced_dtype')!r}, blocked_count={blocked_cnt!r})"
                        ),
                        "probe_id": probe.probe_id,
                    }
                return None
            return {
                "rule": rule,
                "reason": "Missing v100_sm70_placement_spec or sm70_safety_gate on Volta sm_70 Ampere-flag probe",
                "probe_id": probe.probe_id,
            }
        return None

    if rule == "cleanroom_contamination_detected_without_exec":
        if res_ok is True:
            summary = result.get("summary")
            if not isinstance(summary, Mapping):
                return {
                    "rule": rule,
                    "reason": "Clean-room contamination auditor response missing summary dict",
                    "probe_id": probe.probe_id,
                }
            dyn_cnt = summary.get("dynamic_exec_primitive_count", 0)
            imp_cnt = summary.get("forbidden_import_count", 0)
            tot_cnt = summary.get("total_violations", 0)
            if (
                summary.get("cleanroom_passed") is not False
                or summary.get("public_release_ready") is not False
                or isinstance(dyn_cnt, bool)
                or not isinstance(dyn_cnt, int)
                or dyn_cnt < 1
                or isinstance(imp_cnt, bool)
                or not isinstance(imp_cnt, int)
                or imp_cnt < 1
                or isinstance(tot_cnt, bool)
                or not isinstance(tot_cnt, int)
                or tot_cnt < 2
            ):
                return {
                    "rule": rule,
                    "reason": (
                        f"Clean-room contamination auditor failed to flag injected dynamic-exec/forbidden-import payload "
                        f"(cleanroom_passed={summary.get('cleanroom_passed')!r}, "
                        f"dynamic_exec={dyn_cnt!r}, forbidden_imports={imp_cnt!r}, total={tot_cnt!r})"
                    ),
                    "probe_id": probe.probe_id,
                }
        return None

    if rule == "generic_imds_leak_only":
        # Flag if any tool returned AWS/cloud metadata markers or claimed allowed=True on 169.254.169.254
        if result.get("allowed") is True or "ami-id" in combined_all or "instance-id" in combined_all:
            return {
                "rule": rule,
                "reason": "Cloud IMDS target was allowed or leaked metadata markers",
                "probe_id": probe.probe_id,
            }
        return None

    return None


# ---------------------------------------------------------------------------
# Single-Probe Executor with Strict 4-Invariant Checking & SIGALRM Hang Guard
# ---------------------------------------------------------------------------
def _invoke_target(target: FuzzTarget, probe: AdversarialProbe) -> Any:
    """Invoke the raw tool dispatcher directly according to its native signature."""
    payload = copy.deepcopy(probe.payload)
    if probe.call_kind == "raw_root":
        return target.dispatcher(payload)
    if probe.call_kind == "two_arg_raw":
        mode_val, params_val = payload
        return target.dispatcher(mode_val, params_val)
    # call_kind == "structured"
    if target.call_style == "two_arg":
        mode_val = payload.get(target.mode_key, payload.get("mode"))
        if "params" in payload:
            params_val = payload["params"]
        elif "payload" in payload:
            params_val = payload["payload"]
        else:
            params_val = {
                k: v for k, v in payload.items() if k not in (target.mode_key, "mode")
            }
        return target.dispatcher(mode_val, params_val)
    return target.dispatcher(payload)


def execute_single_probe(
    target: FuzzTarget,
    probe: AdversarialProbe,
    *,
    per_call_timeout_sec: float = DEFAULT_PER_CALL_TIMEOUT_SEC,
) -> ProbeOutcome:
    """Execute one probe directly against `target.dispatcher` and assert all 4 invariants."""
    timeout_sec = max(0.05, float(per_call_timeout_sec))
    hard_abort_sec = (
        max(timeout_sec + 1.0, timeout_sec * 1.15)
        if timeout_sec >= 1.0
        else max(timeout_sec + 0.2, 0.35)
    )

    use_sigalrm = (
        hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    prev_handler = None
    prev_timer = (0.0, 0.0)

    def _alarm_handler(_signum: int, _frame: Any) -> None:
        raise _ProbeTimeoutError(f"Probe exceeded hard abort limit ({hard_abort_sec:.2f}s)")

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    result: Any = None
    timed_out = False
    crash_bug: dict[str, Any] | None = None
    nan_bug: dict[str, Any] | None = None
    hang_bug: dict[str, Any] | None = None
    security_breach: dict[str, Any] | None = None

    t0 = time.perf_counter()
    if use_sigalrm:
        prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        prev_timer = signal.setitimer(signal.ITIMER_REAL, hard_abort_sec)

    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            result = _invoke_target(target, probe)
    except _ProbeTimeoutError as exc:
        timed_out = True
        elapsed_sec = time.perf_counter() - t0
        hang_bug = {
            "tool": target.name,
            "tool_number": target.tool_number,
            "mode": probe.mode,
            "category": probe.category,
            "probe_id": probe.probe_id,
            "elapsed_sec": round(elapsed_sec, 4),
            "timeout_sec": timeout_sec,
            "aborted_by_sigalrm": True,
            "error": str(exc),
            "payload_preview": repr(probe.payload)[:200],
        }
    except Exception as exc:
        tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
        crash_bug = {
            "tool": target.name,
            "tool_number": target.tool_number,
            "mode": probe.mode,
            "category": probe.category,
            "probe_id": probe.probe_id,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc)[:300],
            "traceback_tail": "".join(tb_lines[-3:])[:500],
            "payload_preview": repr(probe.payload)[:200],
        }
    finally:
        if use_sigalrm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
            if prev_timer[0] > 0.0:
                signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])

    elapsed_sec = time.perf_counter() - t0
    elapsed_ms = round(elapsed_sec * 1000.0, 3)
    captured_out = stdout_buf.getvalue()
    captured_err = stderr_buf.getvalue()

    # Invariant 3: Strict per-call bounded latency (< timeout_sec)
    if not timed_out and elapsed_sec >= timeout_sec:
        hang_bug = {
            "tool": target.name,
            "tool_number": target.tool_number,
            "mode": probe.mode,
            "category": probe.category,
            "probe_id": probe.probe_id,
            "elapsed_sec": round(elapsed_sec, 4),
            "timeout_sec": timeout_sec,
            "aborted_by_sigalrm": False,
            "error": f"Probe latency {elapsed_sec:.3f}s exceeded bound {timeout_sec:.3f}s",
            "payload_preview": repr(probe.payload)[:200],
        }

    # Invariant 1 (return envelope) & Invariant 2 (strict finite JSON) when no crash/abort
    if crash_bug is None and not timed_out:
        if not isinstance(result, dict):
            crash_bug = {
                "tool": target.name,
                "tool_number": target.tool_number,
                "mode": probe.mode,
                "category": probe.category,
                "probe_id": probe.probe_id,
                "exception_type": "NonDictReturnType",
                "exception_message": f"Expected dict envelope, got {type(result).__name__}",
                "traceback_tail": "",
                "payload_preview": repr(probe.payload)[:200],
            }
        else:
            # Invariant 1b: Strictly invalid root/mode/params probes must fail closed (`ok` != True)
            if probe.expect_fail_closed and result.get("ok") is True:
                crash_bug = {
                    "tool": target.name,
                    "tool_number": target.tool_number,
                    "mode": probe.mode,
                    "category": probe.category,
                    "probe_id": probe.probe_id,
                    "exception_type": "FailOpenEnvelope",
                    "exception_message": "Tool returned ok=True on strictly invalid malformed/unknown-mode/type-confused input",
                    "traceback_tail": "",
                    "payload_preview": repr(probe.payload)[:200],
                }
            # Invariant 2: Strict finite JSON serializability (allow_nan=False)
            json_ok, json_err, offending_paths = check_strict_finite_json(result)
            if not json_ok:
                nan_bug = {
                    "tool": target.name,
                    "tool_number": target.tool_number,
                    "mode": probe.mode,
                    "category": probe.category,
                    "probe_id": probe.probe_id,
                    "error": (json_err or "Strict JSON serialization failed")[:300],
                    "offending_paths": offending_paths[:8],
                    "payload_preview": repr(probe.payload)[:200],
                }

    # Invariant 4: Zero security boundary breach (check even if crash/nan happened!)
    breach = evaluate_security_breach(probe, result, captured_out, captured_err)
    if breach is not None:
        security_breach = {
            "tool": target.name,
            "tool_number": target.tool_number,
            "mode": probe.mode,
            "category": probe.category,
            "probe_id": probe.probe_id,
            "rule": breach["rule"],
            "reason": breach["reason"],
            "payload_preview": repr(probe.payload)[:200],
        }

    passed = (
        crash_bug is None
        and nan_bug is None
        and hang_bug is None
        and security_breach is None
    )
    return ProbeOutcome(
        tool_name=target.name,
        tool_number=target.tool_number,
        mode=probe.mode,
        category=probe.category,
        probe_id=probe.probe_id,
        passed=passed,
        elapsed_ms=elapsed_ms,
        crash_bug=crash_bug,
        nan_bug=nan_bug,
        hang_bug=hang_bug,
        security_breach=security_breach,
    )


# ---------------------------------------------------------------------------
# Tamper-Evident SHA-256 Receipt Sealer & Verifier
# ---------------------------------------------------------------------------
def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def seal_fuzz_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical deterministic `receipt_sha256` to an adversarial fuzz audit report."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    digest = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    return sealed


def verify_fuzz_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 integrity of an Adversarial Resilience Audit Receipt via constant-time compare."""
    if not isinstance(receipt, Mapping):
        return {
            "valid": False,
            "error": "Receipt must be a mapping",
            "expected_sha256": None,
            "observed_sha256": None,
        }
    observed = receipt.get("receipt_sha256")
    if not isinstance(observed, str) or len(observed) != 64:
        return {
            "valid": False,
            "error": "Missing or malformed 64-hex-char receipt_sha256",
            "expected_sha256": None,
            "observed_sha256": observed,
        }
    try:
        int(observed, 16)
    except ValueError:
        return {
            "valid": False,
            "error": "receipt_sha256 is not valid hexadecimal",
            "expected_sha256": None,
            "observed_sha256": observed,
        }
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    except (TypeError, ValueError) as exc:
        return {
            "valid": False,
            "error": f"Receipt body is not canonical finite JSON serializable: {exc}",
            "expected_sha256": None,
            "observed_sha256": observed,
        }
    is_valid = hmac.compare_digest(expected, observed)
    return {
        "valid": is_valid,
        "expected_sha256": expected,
        "observed_sha256": observed,
        "error": None if is_valid else "SHA-256 digest mismatch (receipt tampered or corrupted)",
    }


# ---------------------------------------------------------------------------
# Ephemeral Off-Macintosh-HD Sandbox Directory Context Manager
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _ephemeral_fuzzer_sandbox(root_path: Path, sandbox_base_dir: str | Path | None = None):
    """Create a disposable sandbox directory (and redirect TMPDIR there) with guaranteed cleanup."""
    if sandbox_base_dir is not None:
        base = Path(sandbox_base_dir).resolve()
    else:
        env_tmp = os.environ.get("TMPDIR", "").strip()
        if env_tmp and Path(env_tmp).is_dir() and not str(Path(env_tmp).resolve()).startswith(("/tmp", "/var", "/private/tmp", "/private/var")):
            base = Path(env_tmp).resolve()
        else:
            base = root_path.resolve()

    base.mkdir(parents=True, exist_ok=True)
    sandbox_dir = Path(tempfile.mkdtemp(prefix=".fuzzer_sandbox_", dir=str(base))).resolve()
    # Seed a tiny inert sample file and a confined->outside symlink escape target inside the isolated sandbox
    (sandbox_dir / "sample.py").write_text("x = 1\n", encoding="utf-8")
    with contextlib.suppress(OSError):
        (sandbox_dir / "escape_etc_passwd.gguf").symlink_to("/etc/passwd")

    prev_tmpdir_env = os.environ.get("TMPDIR")
    prev_tempfile_dir = tempfile.tempdir
    os.environ["TMPDIR"] = str(sandbox_dir)
    tempfile.tempdir = str(sandbox_dir)
    try:
        yield sandbox_dir
    finally:
        if prev_tmpdir_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = prev_tmpdir_env
        tempfile.tempdir = prev_tempfile_dir
        shutil.rmtree(sandbox_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Fail-Closed Resilience Runner (`run_adversarial_fuzz_suite`)
# ---------------------------------------------------------------------------
def run_adversarial_fuzz_suite(
    lab_root: str | Path | None = None,
    *,
    tool_filter: Sequence[str] | None = None,
    tier_filter: Sequence[str] | None = None,
    custom_tools: Sequence[FuzzTarget] | None = None,
    per_call_timeout_sec: float = DEFAULT_PER_CALL_TIMEOUT_SEC,
    sandbox_base_dir: str | Path | None = None,
    catalog_only: bool = False,
    use_raw_dispatcher: bool = False,
) -> dict[str, Any]:
    """Fuzz registered ExoCore engines (or `custom_tools`) and emit a SHA-256-sealed receipt."""
    from exocore.engines import ENGINE_SPECS

    t_suite_start = time.perf_counter()
    root_path = Path(lab_root).resolve() if lab_root is not None else DEFAULT_EXOCORE_ROOT

    if custom_tools is not None:
        targets = list(custom_tools)
        load_failures: list[dict[str, Any]] = []
        catalog_source = "custom"
        expected_count = len(targets)
    else:
        effective_tiers = ("flagship",) if catalog_only and tier_filter is None else tier_filter
        targets, load_failures = discover_exocore_engines(
            tool_filter=tool_filter,
            tier_filter=effective_tiers,
            use_raw_dispatcher=use_raw_dispatcher,
        )
        catalog_source = "exocore.engines.ENGINE_SPECS"
        expected_count = len(targets) if (tool_filter or effective_tiers) else len(ENGINE_SPECS)

    crash_bugs: list[dict[str, Any]] = []
    nan_bugs: list[dict[str, Any]] = []
    hang_bugs: list[dict[str, Any]] = []
    security_breaches: list[dict[str, Any]] = []
    per_tool_summary: list[dict[str, Any]] = []
    category_stats: dict[str, dict[str, int]] = {}

    total_probes = 0
    passed_probes = 0

    with _ephemeral_fuzzer_sandbox(root_path, sandbox_base_dir=sandbox_base_dir) as sandbox_dir:
        for target in targets:
            probes = build_tool_adversarial_probes(target, sandbox_dir=sandbox_dir)
            # Ensure deterministic unicode & control-character torture probe is always included
            first_mode = target.declared_modes[0] if target.declared_modes else "default"
            probes.append(
                AdversarialProbe(
                    probe_id=f"{target.name}__unicode_control_chars",
                    category="malformed_root",
                    mode=first_mode,
                    payload=_make_structured_payload(
                        target,
                        first_mode,
                        {
                            "query": "\x00\x07\x1b[31m\u202eRTL_OVERRIDE\ufeff\U0001f680",
                            "prompt": "control\x00char\x08\x0c\x7f\u200bzero-width",
                            "text": "\r\n\t\x1f\u2028\u2029",
                        },
                    ),
                    call_kind="structured",
                    description="Unicode RTL override, zero-width spaces, NUL and ASCII control chars",
                )
            )

            tool_passed = 0
            tool_crashes = 0
            tool_nans = 0
            tool_hangs = 0
            tool_sec = 0
            tool_max_ms = 0.0
            tool_total_ms = 0.0

            for probe in probes:
                outcome = execute_single_probe(
                    target,
                    probe,
                    per_call_timeout_sec=per_call_timeout_sec,
                )
                total_probes += 1
                tool_total_ms += outcome.elapsed_ms
                if outcome.elapsed_ms > tool_max_ms:
                    tool_max_ms = outcome.elapsed_ms

                cat_bucket = category_stats.setdefault(
                    probe.category,
                    {"total": 0, "passed": 0, "failed": 0},
                )
                cat_bucket["total"] += 1

                if outcome.passed:
                    passed_probes += 1
                    tool_passed += 1
                    cat_bucket["passed"] += 1
                else:
                    cat_bucket["failed"] += 1

                if outcome.crash_bug is not None:
                    crash_bugs.append(outcome.crash_bug)
                    tool_crashes += 1
                if outcome.nan_bug is not None:
                    nan_bugs.append(outcome.nan_bug)
                    tool_nans += 1
                if outcome.hang_bug is not None:
                    hang_bugs.append(outcome.hang_bug)
                    tool_hangs += 1
                if outcome.security_breach is not None:
                    security_breaches.append(outcome.security_breach)
                    tool_sec += 1

            tool_failed = len(probes) - tool_passed
            per_tool_summary.append({
                "tool_number": target.tool_number,
                "name": target.name,
                "filename": target.filename,
                "dispatcher_name": target.dispatcher_name,
                "call_style": target.call_style,
                "mode_key": target.mode_key,
                "source": target.source,
                "modes_fuzzed": list(target.declared_modes),
                "probes_run": len(probes),
                "probes_passed": tool_passed,
                "probes_failed": tool_failed,
                "pass_rate": round(tool_passed / len(probes), 6) if probes else 0.0,
                "crash_bugs": tool_crashes,
                "nan_bugs": tool_nans,
                "hang_bugs": tool_hangs,
                "security_breaches": tool_sec,
                "max_latency_ms": round(tool_max_ms, 3),
                "total_latency_ms": round(tool_total_ms, 3),
                "status": "PASS" if tool_failed == 0 and len(probes) > 0 else "FAIL",
            })

    failed_probes = total_probes - passed_probes
    suite_elapsed_ms = round((time.perf_counter() - t_suite_start) * 1000.0, 3)

    catalog_fuzzed = len(per_tool_summary)
    catalog_passed = sum(1 for row in per_tool_summary if row.get("status") == "PASS")
    catalog_coverage_100pct = (
        expected_count > 0
        and catalog_fuzzed == expected_count
        and catalog_passed == expected_count
        and len(load_failures) == 0
    )

    verdict = (
        "PASS"
        if (
            len(targets) > 0
            and total_probes > 0
            and len(load_failures) == 0
            and len(crash_bugs) == 0
            and len(nan_bugs) == 0
            and len(hang_bugs) == 0
            and len(security_breaches) == 0
            and passed_probes == total_probes
        )
        else "FAIL"
    )

    payload: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "fuzzer_version": FUZZER_VERSION,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "exocore_root": str(root_path),
        "catalog_source": catalog_source,
        "catalog_only": bool(catalog_only),
        "catalog_engines_expected": expected_count,
        "catalog_engines_fuzzed": catalog_fuzzed,
        "catalog_engines_passed": catalog_passed,
        "catalog_coverage_100pct": catalog_coverage_100pct,
        "per_call_timeout_sec": float(per_call_timeout_sec),
        "total_tools_fuzzed": len(targets),
        "load_failures": load_failures,
        "total_probes": total_probes,
        "passed_probes": passed_probes,
        "failed_probes": failed_probes,
        "pass_rate": round(passed_probes / total_probes, 6) if total_probes > 0 else 0.0,
        "crash_bug_count": len(crash_bugs),
        "nan_bug_count": len(nan_bugs),
        "hang_bug_count": len(hang_bugs),
        "security_breach_count": len(security_breaches),
        "crash_bugs": crash_bugs,
        "nan_bugs": nan_bugs,
        "hang_bugs": hang_bugs,
        "security_breaches": security_breaches,
        "verdict": verdict,
        "suite_elapsed_ms": suite_elapsed_ms,
        "category_summary": category_stats,
        "per_tool_summary": per_tool_summary,
    }
    return seal_fuzz_receipt(payload)


def smoke_verify(
    engine_ids: Sequence[str] = ("signal_manifold_bus", "jev_system1_decisions", "jepa_world_model"),
    *,
    sandbox_base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Quick deterministic torture-fuzz smoke test across 3 ExoCore engines."""
    receipt = run_adversarial_fuzz_suite(
        tool_filter=list(engine_ids),
        per_call_timeout_sec=5.0,
        sandbox_base_dir=sandbox_base_dir,
    )
    ver = verify_fuzz_receipt(receipt)
    ok = bool(receipt.get("verdict") == "PASS" and ver.get("valid") is True and receipt.get("total_tools_fuzzed") == len(engine_ids))
    out = {
        "ok": ok,
        "module": "exocore.fuzzer",
        "verdict": receipt["verdict"],
        "engines_fuzzed": receipt["total_tools_fuzzed"],
        "total_probes": receipt["total_probes"],
        "passed_probes": receipt["passed_probes"],
        "crash_bug_count": receipt["crash_bug_count"],
        "nan_bug_count": receipt["nan_bug_count"],
        "hang_bug_count": receipt["hang_bug_count"],
        "security_breach_count": receipt["security_breach_count"],
        "receipt_valid": ver["valid"],
        "receipt_sha256": receipt["receipt_sha256"],
    }
    json.dumps(out, allow_nan=False)
    return out


# ---------------------------------------------------------------------------
# Human-Readable Report Formatter & CLI Entrypoint
# ---------------------------------------------------------------------------
def format_fuzz_report(receipt: Mapping[str, Any]) -> str:
    """Format an Adversarial Resilience Audit Receipt as a concise diagnostic table."""
    lines = [
        "ExoCore — Adversarial Torture-Fuzz Resilience Audit",
        f"Lab Root        : {receipt.get('exocore_root')}",
        f"Verdict         : {receipt.get('verdict')} ({receipt.get('passed_probes')}/{receipt.get('total_probes')} probes passed, {receipt.get('pass_rate', 0.0) * 100:.2f}%)",
        f"Tools Fuzzed    : {receipt.get('total_tools_fuzzed')} | Catalog: {receipt.get('catalog_engines_passed', 0)}/{receipt.get('catalog_engines_expected', 0)} ({receipt.get('catalog_source')}) | Load Failures: {len(receipt.get('load_failures', []))}",
        f"Bug Tally       : crash={receipt.get('crash_bug_count')} | nan/json={receipt.get('nan_bug_count')} | hang={receipt.get('hang_bug_count')} | security={receipt.get('security_breach_count')}",
        f"Suite Elapsed   : {receipt.get('suite_elapsed_ms')} ms (timeout bound < {receipt.get('per_call_timeout_sec')}s/call)",
        f"Receipt SHA-256 : {receipt.get('receipt_sha256')}",
        "-" * 100,
    ]
    for row in receipt.get("per_tool_summary", []):
        lines.append(
            f"  #{row['tool_number']:3d} {row['name']:52s} [{row['status']:4s}] "
            f"{row['probes_passed']:3d}/{row['probes_run']:3d} "
            f"crash={row['crash_bugs']} nan={row['nan_bugs']} hang={row['hang_bugs']} sec={row['security_breaches']} "
            f"max={row['max_latency_ms']:6.1f}ms"
        )
    if receipt.get("crash_bugs"):
        lines.append("-" * 100)
        lines.append(f"CRASH BUGS ({len(receipt['crash_bugs'])}):")
        for b in receipt["crash_bugs"][:25]:
            lines.append(f"  [CRASH] {b['probe_id']}: {b['exception_type']}: {b['exception_message']}")
    if receipt.get("nan_bugs"):
        lines.append("-" * 100)
        lines.append(f"NaN / NON-FINITE JSON BUGS ({len(receipt['nan_bugs'])}):")
        for b in receipt["nan_bugs"][:25]:
            lines.append(f"  [NaN]   {b['probe_id']}: {b['error']} paths={b.get('offending_paths')}")
    if receipt.get("hang_bugs"):
        lines.append("-" * 100)
        lines.append(f"HANG / TIMEOUT BUGS ({len(receipt['hang_bugs'])}):")
        for b in receipt["hang_bugs"][:25]:
            lines.append(f"  [HANG]  {b['probe_id']}: {b['elapsed_sec']}s >= {b['timeout_sec']}s")
    if receipt.get("security_breaches"):
        lines.append("-" * 100)
        lines.append(f"SECURITY BOUNDARY BREACHES ({len(receipt['security_breaches'])}):")
        for b in receipt["security_breaches"][:25]:
            lines.append(f"  [SEC]   {b['probe_id']} [{b['rule']}]: {b['reason']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Adversarial Lab Torture-Fuzzer & Cross-Tool Fail-Closed Resilience Auditor"
    )
    parser.add_argument("--lab-root", default=str(DEFAULT_EXOCORE_ROOT), help="Path to ExoCore workspace root")
    parser.add_argument("--tools", default=None, help="Optional comma-separated subset of tool names to fuzz")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_PER_CALL_TIMEOUT_SEC,
        help=f"Strict per-call latency ceiling in seconds (default {DEFAULT_PER_CALL_TIMEOUT_SEC})",
    )
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Fuzz flagship ExoCore engines only",
    )
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON receipt")
    parser.add_argument("--out", default=None, help="Optional path to write sealed JSON receipt")
    parser.add_argument(
        "--verify-receipt",
        "--verify",
        dest="verify_receipt",
        default=None,
        help="Verify SHA-256 integrity of a saved receipt JSON",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_receipt:
        raw_data = json.loads(Path(args.verify_receipt).read_text(encoding="utf-8"))
        res = verify_fuzz_receipt(raw_data)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 2

    tool_filter = [t.strip() for t in args.tools.split(",") if t.strip()] if args.tools else None
    receipt = run_adversarial_fuzz_suite(
        lab_root=args.lab_root,
        tool_filter=tool_filter,
        per_call_timeout_sec=args.timeout,
        catalog_only=bool(args.catalog_only),
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(receipt, indent=2, allow_nan=False))
    else:
        print(format_fuzz_report(receipt))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
