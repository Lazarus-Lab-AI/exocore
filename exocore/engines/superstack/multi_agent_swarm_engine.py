#!/usr/bin/env python3
"""Native Local Multi-Agent DAG Swarm Coordinator Engine for ExoCore Multi-Agent + Frontier-MoE.

Production, 100% pure-Python-stdlib local DAG swarm engine designed for ExoCore
ExoCore topology:

  - Control-plane callers: ExoCore (`http://127.0.0.1:18790`) & T3 (`http://127.0.0.1:18797`)
  - Frontier Architect tier: Frontier-MoE-Flash (`http://127.0.0.1:18791`)
  - Fast JIT / 4x V100 Worker tier: Inkling-2-Mini / Qwen3.8 / Muse Glimmer 1.5
    (`http://127.0.0.1:18080` single JIT or `http://127.0.0.1:19100..19103` 4x V100 pool)

Core guarantees (100% Python stdlib — zero third-party deps, zero `shell=True`,
zero `eval`/`exec`, fully thread-safe):

  1. Typed Swarm Task DAG & Static Pre-Flight Validator (`SwarmTaskSpec`, `SwarmDAGValidator`):
       - Every task declares `task_id`, `role`, `prompt`, `depends_on`, disjoint
         `owned_paths` locks, `target_tier` (`jit_worker` vs `architect`), `max_retries`,
         `timeout_sec`, and optional deterministic `verifier_fn(result_text) -> (passed, feedback)`.
       - Static pre-flight validation runs BEFORE spawning a single thread:
           * Duplicate task IDs (`DuplicateTaskIdError`),
           * Missing dependency IDs (`MissingDependencyError`),
           * Dependency cycles via Kahn topological layering + Tarjan SCC exact cycle extraction
             (`DependencyCycleError`),
           * Concurrent file-ownership collisions via DAG transitive-ancestor partial order and
             segment-aware path containment (`FileOwnershipConflictError`) — rejecting parallel
             tasks claiming overlapping files/directories while permitting sequential handoffs
             when a direct or transitive `depends_on` edge serializes them.
  2. Bounded Parallel Thread-Safe Executor (`LocalSwarmCoordinator.run`):
       - Event-driven `ThreadPoolExecutor(max_workers=...)` dispatching ready DAG waves
         concurrently across pluggable OpenAI-compatible HTTP endpoints or in-process callable
         worker adapters with least-in-flight + round-robin load balancing.
       - Verifier-Gated Completion + Trace-Conditioned Retry:
           * A task marks `DONE` ONLY when its `verifier_fn` returns `(True, ...)`.
           * On failure, appends the exact verification/error feedback trace to the next attempt
             and retries up to `max_retries`, escalating `jit_worker` -> `architect` on the final
             retry when configured and an `architect` endpoint is registered.
       - Clean Failure & Budget Propagation:
           * Permanent upstream failure marks all downstream dependents `SKIPPED_UPSTREAM_FAILED`
             immediately without wasting calls on corrupted inputs.
           * Enforces strict `wall_clock_budget_sec` and atomic `max_total_calls` budgets.
       - Owner-Sovereign & `X-ExoCore-Mode: raw` Fidelity:
           * Propagates `X-ExoCore-Mode: raw` cleanly without injecting hidden system wrappers
             and seals full `OWNER_SOVEREIGN_CONTRACT` read-only telemetry metadata.
       - Tamper-Evident SHA-256 Swarm Execution Receipt (`seal_swarm_receipt`,
         `verify_swarm_receipt`).
  3. OpenAI Function-Calling Tool Schema (`MULTI_AGENT_SWARM_TOOL_SCHEMA`),
     declarative pure-stdlib verifier builder (`build_verifier_from_spec`),
     tool dispatcher (`dispatch_multi_agent_swarm_tool_call`), and offline CLI demo.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import hashlib
import heapq
import hmac
import json
import os
import posixpath
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants, Defaults & Owner-Sovereign Telemetry Contract
# ---------------------------------------------------------------------------

SWARM_ENGINE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.multi_agent_swarm_receipt.v1"

DEFAULT_AGENT_URL = "http://127.0.0.1:18790"
DEFAULT_T3_URL = "http://127.0.0.1:18797"
DEFAULT_ARCHITECT_URL = "http://127.0.0.1:18791"
DEFAULT_JIT_SINGLE_URL = "http://127.0.0.1:18080"
DEFAULT_V100_POOL_BASE_PORT = 19100
DEFAULT_V100_POOL_SIZE = 4

DEFAULT_MAX_WORKERS = 4
DEFAULT_TIMEOUT_SEC = 60.0
DEFAULT_MAX_UPSTREAM_CONTEXT_CHARS = 12_000
DEFAULT_MAX_FEEDBACK_PREVIEW_CHARS = 2_000

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "read_only_telemetry": True,
    "advisory_only": True,
    "hard_overrides_disabled": True,
    "can_refuse": False,
    "can_override_owner": False,
    "base_weight_mutation": 0.0,
}

VerifierFn = Callable[[str], tuple[bool, str]]


class TaskTier(str, Enum):
    """Supported local inference execution tiers."""

    JIT_WORKER = "jit_worker"
    ARCHITECT = "architect"


class TaskStatus(str, Enum):
    """Canonical lifecycle statuses for swarm DAG tasks."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    SKIPPED_UPSTREAM_FAILED = "SKIPPED_UPSTREAM_FAILED"
    SKIPPED_BUDGET_EXHAUSTED = "SKIPPED_BUDGET_EXHAUSTED"


VALID_TASK_TIERS = frozenset({TaskTier.JIT_WORKER.value, TaskTier.ARCHITECT.value})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SwarmEngineError(Exception):
    """Base error for the ExoCore Local Swarm Engine."""


class SwarmValidationError(SwarmEngineError):
    """Raised during static pre-flight validation before any worker thread is spawned."""


class DuplicateTaskIdError(SwarmValidationError):
    """Raised when two or more tasks share the same `task_id`."""

    def __init__(self, duplicate_ids: Sequence[str]) -> None:
        self.duplicate_ids: tuple[str, ...] = tuple(sorted(set(duplicate_ids)))
        super().__init__(f"Duplicate task_id(s) in swarm DAG: {list(self.duplicate_ids)}")


class MissingDependencyError(SwarmValidationError):
    """Raised when a task declares a `depends_on` ID that does not exist in the DAG."""

    def __init__(self, missing_edges: Sequence[tuple[str, str]]) -> None:
        self.missing_edges: tuple[tuple[str, str], ...] = tuple(missing_edges)
        formatted = ", ".join(f"{tid} -> {dep}" for tid, dep in self.missing_edges)
        super().__init__(f"Missing dependency ID(s) in swarm DAG: {formatted}")


class DependencyCycleError(SwarmValidationError):
    """Raised when the swarm task DAG contains a dependency cycle."""

    def __init__(
        self,
        cycle_nodes: Sequence[str],
        *,
        sccs: Sequence[Sequence[str]] = (),
        cycle_path: Sequence[str] = (),
    ) -> None:
        self.cycle_nodes: tuple[str, ...] = tuple(cycle_nodes)
        self.sccs: tuple[tuple[str, ...], ...] = tuple(tuple(c) for c in sccs)
        self.cycle_path: tuple[str, ...] = tuple(cycle_path)
        if self.cycle_path:
            detail = " -> ".join(self.cycle_path)
        else:
            detail = ", ".join(self.cycle_nodes)
        super().__init__(f"Dependency cycle detected in swarm DAG: {detail}")


class FileOwnershipConflictError(SwarmValidationError):
    """Raised when parallel-eligible tasks claim overlapping `owned_paths` without an ordering edge."""

    def __init__(self, conflicts: Sequence[Mapping[str, Any]]) -> None:
        self.conflicts: tuple[dict[str, Any], ...] = tuple(dict(c) for c in conflicts)
        summary = "; ".join(
            f"{c['task_a']} vs {c['task_b']} on {c['path_a']!r} <-> {c['path_b']!r} "
            f"({c['overlap_kind']})"
            for c in self.conflicts
        )
        super().__init__(
            f"Concurrent file-ownership conflict(s) detected before execution: {summary}"
        )


class WorkerInvocationError(SwarmEngineError):
    """Raised internally when a worker call fails (HTTP, timeout, network, malformed payload)."""

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.timed_out = timed_out


# ---------------------------------------------------------------------------
# Internal Utilities (UTC, Canonical JSON, SHA-256, Header & Path Helpers)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get_header_ci(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower()
    for key, val in headers.items():
        if str(key).lower() == target and val is not None:
            return str(val).strip()
    return None


def is_raw_passthrough_mode(headers: Mapping[str, str] | None) -> bool:
    """Return True iff `X-ExoCore-Mode: raw` is present (case-insensitive)."""
    val = _get_header_ci(headers, "X-ExoCore-Mode")
    return val is not None and val.lower() == "raw"


def normalize_owned_path(path: str) -> str:
    """Canonically normalize an `owned_paths` entry using POSIX path semantics.

    Converts backslashes to `/`, strips surrounding whitespace, collapses redundant
    slashes and `.` segments, and strips trailing `/` (except for root `/`).
    """
    if not isinstance(path, str):
        raise SwarmValidationError(f"owned_paths entry must be a string, got {type(path).__name__}")
    raw = path.strip()
    if not raw:
        raise SwarmValidationError("owned_paths entries cannot be empty or whitespace-only.")
    slashed = raw.replace("\\", "/")
    norm = posixpath.normpath(slashed)
    # Collapse leading double-slash POSIX implementation-defined prefix ("//a" -> "/a")
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    return norm


def paths_overlap(norm_a: str, norm_b: str) -> str | None:
    """Return overlap kind (`'exact'` or `'directory_contains'`) if two normalized paths collide.

    Segment-boundary safe: `src/mod` and `src/mod_v2/a.py` do NOT collide, while
    `src/mod` and `src/mod/a.py` collide with `'directory_contains'`.
    """
    if norm_a == norm_b:
        return "exact"

    a_abs = norm_a.startswith("/")
    b_abs = norm_b.startswith("/")
    if a_abs != b_abs:
        return None

    # Workspace root "." overlaps any non-escaping relative path
    if not a_abs:
        if norm_a == "." and not norm_b.startswith(".."):
            return "directory_contains"
        if norm_b == "." and not norm_a.startswith(".."):
            return "directory_contains"
    else:
        if norm_a == "/" or norm_b == "/":
            return "directory_contains"

    if norm_b.startswith(norm_a + "/") or norm_a.startswith(norm_b + "/"):
        return "directory_contains"
    return None


def _build_direct_opener() -> urllib.request.OpenerDirector:
    """Build a proxy-free urllib opener so loopback/LAN HTTP bypasses OS proxy lookups."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _coerce_tier(tier: str | TaskTier) -> str:
    val = tier.value if isinstance(tier, TaskTier) else str(tier).strip().lower()
    if val not in VALID_TASK_TIERS:
        raise SwarmValidationError(
            f"Invalid target_tier {tier!r}. Expected one of {sorted(VALID_TASK_TIERS)}."
        )
    return val


def _extract_code_block(text: str, lang: str | None = None) -> str:
    """Extract first fenced code block if present, else return stripped text."""
    if lang:
        pattern = rf"```{re.escape(lang)}\s*\n(.*?)```"
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
    generic = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if generic:
        return generic.group(1).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Declarative Pure-Stdlib Verifier Builder (for JSON / OpenAI Tool Calls)
# ---------------------------------------------------------------------------


def build_verifier_from_spec(
    verifier_spec: Mapping[str, Any] | str | None,
) -> VerifierFn | None:
    """Compile a declarative JSON verifier specification into a deterministic `VerifierFn`.

    Supported `kind` values (100% pure stdlib, zero `eval`/`exec`):
      - `"non_empty"`: requires non-whitespace output (optional `min_chars`).
      - `"contains_all"`: requires all strings in `substrings` (optional `case_sensitive`).
      - `"regex_match"`: requires `re.search(pattern, text)` to match.
      - `"json_object"`: parses JSON (raw or fenced ```json block) and checks `required_keys`.
      - `"python_ast_syntax"`: parses Python code (raw or fenced ```python block) via `ast.parse`.
      - `"max_chars"`: enforces `len(text) <= max_chars`.
      - `"composite_all"`: runs all sub-specs in `checks` and aggregates failure feedback.
    """
    if verifier_spec is None:
        return None
    if isinstance(verifier_spec, str):
        spec: Mapping[str, Any] = {"kind": verifier_spec}
    elif isinstance(verifier_spec, Mapping):
        spec = verifier_spec
    else:
        raise SwarmValidationError(
            f"Verifier spec must be a mapping, string, or None; got {type(verifier_spec).__name__}"
        )

    kind = str(spec.get("kind", "")).strip().lower()
    if not kind:
        raise SwarmValidationError("Verifier spec requires a non-empty 'kind' field.")

    if kind == "non_empty":
        min_chars = int(spec.get("min_chars", 1))

        def _check_non_empty(text: str) -> tuple[bool, str]:
            stripped = (text or "").strip()
            if len(stripped) >= min_chars:
                return True, f"OK: output length {len(stripped)} >= {min_chars}"
            return False, f"Output too short ({len(stripped)} chars); expected >= {min_chars}."

        return _check_non_empty

    if kind == "contains_all":
        raw_subs = spec.get("substrings")
        if not isinstance(raw_subs, Sequence) or isinstance(raw_subs, (str, bytes)) or not raw_subs:
            raise SwarmValidationError("'contains_all' verifier requires non-empty 'substrings' list.")
        substrings = tuple(str(s) for s in raw_subs)
        case_sensitive = bool(spec.get("case_sensitive", True))

        def _check_contains(text: str) -> tuple[bool, str]:
            haystack = text if case_sensitive else text.lower()
            missing = [
                sub
                for sub in substrings
                if (sub if case_sensitive else sub.lower()) not in haystack
            ]
            if not missing:
                return True, f"OK: all {len(substrings)} required substring(s) present."
            return False, f"Missing required substring(s): {missing!r}"

        return _check_contains

    if kind == "regex_match":
        pattern = str(spec.get("pattern", ""))
        if not pattern:
            raise SwarmValidationError("'regex_match' verifier requires non-empty 'pattern'.")
        flags = re.DOTALL | (re.IGNORECASE if spec.get("ignore_case") else 0)
        compiled = re.compile(pattern, flags=flags)

        def _check_regex(text: str) -> tuple[bool, str]:
            if compiled.search(text or ""):
                return True, f"OK: matched regex {pattern!r}."
            return False, f"Output did not match required regex {pattern!r}."

        return _check_regex

    if kind == "json_object":
        req_keys = tuple(str(k) for k in (spec.get("required_keys") or ()))

        def _check_json_obj(text: str) -> tuple[bool, str]:
            candidate = _extract_code_block(text or "", "json")
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError as exc:
                return False, f"Invalid JSON output: {exc}"
            if not isinstance(parsed, dict):
                return False, f"Expected a JSON object, got {type(parsed).__name__}."
            missing = [k for k in req_keys if k not in parsed]
            if missing:
                return False, f"JSON object missing required key(s): {missing!r}"
            return True, "OK: valid JSON object with all required keys."

        return _check_json_obj

    if kind == "python_ast_syntax":
        required_defs = tuple(str(name) for name in (spec.get("required_defs") or ()))

        def _check_py_ast(text: str) -> tuple[bool, str]:
            code = _extract_code_block(text or "", "python")
            if not code:
                return False, "Empty Python output; expected valid Python source."
            try:
                tree = ast.parse(code)
            except SyntaxError as exc:
                return False, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"
            if required_defs:
                found = {
                    node.name
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
                missing = [d for d in required_defs if d not in found]
                if missing:
                    return False, f"Python AST missing required definition(s): {missing!r}"
            return True, "OK: valid Python AST syntax."

        return _check_py_ast

    if kind == "max_chars":
        max_chars = int(spec.get("max_chars", 0))
        if max_chars <= 0:
            raise SwarmValidationError("'max_chars' verifier requires max_chars > 0.")

        def _check_max_chars(text: str) -> tuple[bool, str]:
            length = len(text or "")
            if length <= max_chars:
                return True, f"OK: {length} <= {max_chars} chars."
            return False, f"Output length {length} exceeds max_chars={max_chars}."

        return _check_max_chars

    if kind == "composite_all":
        raw_checks = spec.get("checks")
        if not isinstance(raw_checks, Sequence) or isinstance(raw_checks, (str, bytes)) or not raw_checks:
            raise SwarmValidationError("'composite_all' verifier requires non-empty 'checks' list.")
        compiled_checks = [build_verifier_from_spec(item) for item in raw_checks]
        active_checks = [fn for fn in compiled_checks if fn is not None]

        def _check_composite(text: str) -> tuple[bool, str]:
            failures: list[str] = []
            for idx, fn in enumerate(active_checks, start=1):
                ok, fb = fn(text)
                if not ok:
                    failures.append(f"check[{idx}]: {fb}")
            if not failures:
                return True, f"OK: passed all {len(active_checks)} composite verifier checks."
            return False, " | ".join(failures)

        return _check_composite

    raise SwarmValidationError(
        f"Unknown declarative verifier kind {kind!r}. Supported: "
        "non_empty, contains_all, regex_match, json_object, python_ast_syntax, max_chars, composite_all."
    )


# ---------------------------------------------------------------------------
# Typed Swarm Task DAG & Worker Endpoint Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwarmTaskSpec:
    """Immutable specification of a single task node in a local swarm DAG."""

    task_id: str
    role: str
    prompt: str
    depends_on: tuple[str, ...] = ()
    owned_paths: tuple[str, ...] = ()
    target_tier: str = TaskTier.JIT_WORKER.value
    max_retries: int = 2
    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    verifier_fn: VerifierFn | None = None
    escalate_to_architect_on_final_retry: bool = True
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise SwarmValidationError("SwarmTaskSpec.task_id must be a non-empty string.")
        if not isinstance(self.role, str) or not self.role.strip():
            raise SwarmValidationError(
                f"SwarmTaskSpec({self.task_id!r}).role must be a non-empty string."
            )
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise SwarmValidationError(
                f"SwarmTaskSpec({self.task_id!r}).prompt must be a non-empty string."
            )

        clean_id = self.task_id.strip()
        clean_role = self.role.strip()
        clean_tier = _coerce_tier(self.target_tier)

        if isinstance(self.depends_on, (str, bytes)):
            raise SwarmValidationError(
                f"SwarmTaskSpec({clean_id!r}).depends_on must be a sequence of task_ids, not str."
            )
        deps_dedup: list[str] = []
        seen_deps: set[str] = set()
        for dep in self.depends_on:
            if not isinstance(dep, str) or not dep.strip():
                raise SwarmValidationError(
                    f"SwarmTaskSpec({clean_id!r}).depends_on contains empty/non-string ID."
                )
            d = dep.strip()
            if d not in seen_deps:
                seen_deps.add(d)
                deps_dedup.append(d)

        if isinstance(self.owned_paths, (str, bytes)):
            raise SwarmValidationError(
                f"SwarmTaskSpec({clean_id!r}).owned_paths must be a sequence of paths, not str."
            )
        paths_dedup: list[str] = []
        seen_paths: set[str] = set()
        for raw_p in self.owned_paths:
            norm_p = normalize_owned_path(raw_p)
            if norm_p not in seen_paths:
                seen_paths.add(norm_p)
                paths_dedup.append(norm_p)

        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise SwarmValidationError(
                f"SwarmTaskSpec({clean_id!r}).max_retries must be an integer >= 0."
            )
        timeout_val = float(self.timeout_sec)
        if timeout_val <= 0.0:
            raise SwarmValidationError(
                f"SwarmTaskSpec({clean_id!r}).timeout_sec must be > 0, got {self.timeout_sec!r}."
            )
        if self.verifier_fn is not None and not callable(self.verifier_fn):
            raise SwarmValidationError(
                f"SwarmTaskSpec({clean_id!r}).verifier_fn must be callable or None."
            )
        if self.max_tokens is not None and (
            not isinstance(self.max_tokens, int)
            or isinstance(self.max_tokens, bool)
            or self.max_tokens <= 0
        ):
            raise SwarmValidationError(
                f"SwarmTaskSpec({clean_id!r}).max_tokens must be a positive integer or None."
            )

        object.__setattr__(self, "task_id", clean_id)
        object.__setattr__(self, "role", clean_role)
        object.__setattr__(self, "target_tier", clean_tier)
        object.__setattr__(self, "depends_on", tuple(deps_dedup))
        object.__setattr__(self, "owned_paths", tuple(paths_dedup))
        object.__setattr__(self, "timeout_sec", timeout_val)
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "role": self.role,
            "depends_on": list(self.depends_on),
            "owned_paths": list(self.owned_paths),
            "target_tier": self.target_tier,
            "max_retries": self.max_retries,
            "timeout_sec": self.timeout_sec,
            "has_verifier": self.verifier_fn is not None,
            "escalate_to_architect_on_final_retry": self.escalate_to_architect_on_final_retry,
            "prompt_sha256": _sha256_text(self.prompt),
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        verifier_registry: Mapping[str, VerifierFn] | None = None,
    ) -> "SwarmTaskSpec":
        if not isinstance(data, Mapping):
            raise SwarmValidationError("Task spec entry must be a JSON object/mapping.")
        verifier_fn: VerifierFn | None = None
        if "verifier_name" in data and data["verifier_name"]:
            vname = str(data["verifier_name"])
            if not verifier_registry or vname not in verifier_registry:
                raise SwarmValidationError(f"Unknown verifier_name {vname!r}.")
            verifier_fn = verifier_registry[vname]
        elif "verifier" in data and data["verifier"] is not None:
            verifier_fn = build_verifier_from_spec(data["verifier"])

        return cls(
            task_id=str(data.get("task_id", "")),
            role=str(data.get("role", "")),
            prompt=str(data.get("prompt", "")),
            depends_on=tuple(data.get("depends_on") or ()),
            owned_paths=tuple(data.get("owned_paths") or ()),
            target_tier=str(data.get("target_tier", TaskTier.JIT_WORKER.value)),
            max_retries=int(data.get("max_retries", 2)),
            timeout_sec=float(data.get("timeout_sec", DEFAULT_TIMEOUT_SEC)),
            verifier_fn=verifier_fn,
            escalate_to_architect_on_final_retry=bool(
                data.get("escalate_to_architect_on_final_retry", True)
            ),
            system_prompt=str(data["system_prompt"]) if data.get("system_prompt") is not None else None,
            temperature=float(data["temperature"]) if data.get("temperature") is not None else None,
            max_tokens=int(data["max_tokens"]) if data.get("max_tokens") is not None else None,
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class WorkerRequest:
    """Structured invocation request passed to callable adapters or OpenAI HTTP workers."""

    swarm_id: str
    task_id: str
    role: str
    tier: str
    worker_id: str
    attempt: int
    max_attempts: int
    escalated: bool
    prompt: str
    original_prompt: str
    system_prompt: str | None
    upstream_outputs: dict[str, str]
    prior_feedback: tuple[str, ...]
    owned_paths: tuple[str, ...]
    timeout_sec: float
    temperature: float | None
    max_tokens: int | None
    raw_passthrough_mode: bool
    headers: dict[str, str]


@dataclass(frozen=True)
class SwarmWorkerEndpoint:
    """Pluggable local OpenAI HTTP worker endpoint OR in-process callable adapter."""

    worker_id: str
    tier: str = TaskTier.JIT_WORKER.value
    base_url: str | None = None
    model: str = "default"
    api_key: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    chat_completions_path: str = "/v1/chat/completions"
    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    raw_passthrough_mode: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)
    callable_fn: Callable[[WorkerRequest], str | Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise SwarmValidationError("SwarmWorkerEndpoint.worker_id must be a non-empty string.")
        clean_tier = _coerce_tier(self.tier)
        if self.base_url is None and self.callable_fn is None:
            raise SwarmValidationError(
                f"SwarmWorkerEndpoint({self.worker_id!r}) must specify either base_url or callable_fn."
            )
        if self.base_url is not None:
            url = self.base_url.strip()
            if not (url.startswith("http://") or url.startswith("https://")):
                raise SwarmValidationError(
                    f"SwarmWorkerEndpoint({self.worker_id!r}).base_url must start with http:// or https://"
                )
            object.__setattr__(self, "base_url", url.rstrip("/"))
        if self.callable_fn is not None and not callable(self.callable_fn):
            raise SwarmValidationError(
                f"SwarmWorkerEndpoint({self.worker_id!r}).callable_fn must be callable."
            )
        timeout_val = float(self.timeout_sec)
        if timeout_val <= 0.0:
            raise SwarmValidationError(
                f"SwarmWorkerEndpoint({self.worker_id!r}).timeout_sec must be > 0."
            )
        object.__setattr__(self, "worker_id", self.worker_id.strip())
        object.__setattr__(self, "tier", clean_tier)
        object.__setattr__(self, "timeout_sec", timeout_val)
        object.__setattr__(self, "extra_headers", dict(self.extra_headers))

    def resolve_api_key(self, fallback: str | None = None) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env, "").strip()
            if env_val:
                return env_val
        if self.api_key_file:
            key_path = Path(self.api_key_file)
            if key_path.is_file():
                text = key_path.read_text(encoding="utf-8").strip()
                if text:
                    return text
        return fallback

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "tier": self.tier,
            "transport": "callable" if self.callable_fn is not None else "openai_http",
            "base_url": self.base_url,
            "model": self.model,
            "timeout_sec": self.timeout_sec,
            "raw_passthrough_mode": self.raw_passthrough_mode,
        }


def build_default_workstation_endpoints(
    preset: str = "4x_v100_pool",
    *,
    host: str = "127.0.0.1",
    architect_port: int = 18791,
    jit_single_port: int = 18080,
    v100_pool_base_port: int = DEFAULT_V100_POOL_BASE_PORT,
    v100_worker_count: int = DEFAULT_V100_POOL_SIZE,
    architect_model: str = "frontier-moe-flash",
    jit_model: str = "inkling-2-mini",
    api_key: str | None = None,
    api_key_file: str | None = None,
    raw_passthrough_mode: bool = False,
) -> list[SwarmWorkerEndpoint]:
    """Construct ready-to-use local OpenAI endpoints for ExoCore workstation topology.

    Presets:
      - `"triad_pool"` / `"3plus1"`: Frontier-MoE Architect (`:18791`) + single JIT worker (`:18080`).
      - `"4x_v100_pool"`: Frontier-MoE Architect (`:18791`) + 4 independent 1-GPU V100 workers
        (`:19100..:19103`, matching `v100_4worker_pool_orchestrator.py`).
    """
    norm = preset.strip().lower()
    endpoints: list[SwarmWorkerEndpoint] = [
        SwarmWorkerEndpoint(
            worker_id="architect-frontier-moe",
            tier=TaskTier.ARCHITECT.value,
            base_url=f"http://{host}:{architect_port}",
            model=architect_model,
            api_key=api_key,
            api_key_file=api_key_file,
            raw_passthrough_mode=raw_passthrough_mode,
        )
    ]

    if norm in ("triad_pool", "3plus1", "3+1", "single_jit"):
        endpoints.append(
            SwarmWorkerEndpoint(
                worker_id="jit-worker-0",
                tier=TaskTier.JIT_WORKER.value,
                base_url=f"http://{host}:{jit_single_port}",
                model=jit_model,
                api_key=api_key,
                api_key_file=api_key_file,
                raw_passthrough_mode=raw_passthrough_mode,
            )
        )
    elif norm in ("4x_v100_pool", "v100_pool", "homogeneous_inkling4", "heterogeneous_ensemble"):
        for idx in range(max(1, int(v100_worker_count))):
            endpoints.append(
                SwarmWorkerEndpoint(
                    worker_id=f"v100-gpu{idx}-worker",
                    tier=TaskTier.JIT_WORKER.value,
                    base_url=f"http://{host}:{v100_pool_base_port + idx}",
                    model=f"{jit_model}-v100-gpu{idx}",
                    api_key=api_key,
                    api_key_file=api_key_file,
                    raw_passthrough_mode=raw_passthrough_mode,
                )
            )
    else:
        raise SwarmValidationError(
            f"Unknown workstation preset {preset!r}. Expected 'triad_pool' or '4x_v100_pool'."
        )
    return endpoints


# ---------------------------------------------------------------------------
# Static Pre-Flight DAG Validator (Kahn + Tarjan SCC + Partial-Order File Locks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwarmDAGValidationReport:
    """Verified static pre-flight report emitted by `SwarmDAGValidator.validate`."""

    valid: bool
    task_count: int
    topological_order: tuple[str, ...]
    execution_waves: tuple[tuple[str, ...], ...]
    max_parallelism: int
    critical_path_depth: int
    ancestors_map: dict[str, tuple[str, ...]]
    serialized_shared_paths: tuple[dict[str, Any], ...]
    owned_path_index: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "task_count": self.task_count,
            "topological_order": list(self.topological_order),
            "execution_waves": [list(wave) for wave in self.execution_waves],
            "max_parallelism": self.max_parallelism,
            "critical_path_depth": self.critical_path_depth,
            "ancestors_map": {k: list(v) for k, v in sorted(self.ancestors_map.items())},
            "serialized_shared_paths": [dict(item) for item in self.serialized_shared_paths],
            "owned_path_index": {k: list(v) for k, v in sorted(self.owned_path_index.items())},
        }


class SwarmDAGValidator:
    """Pure static pre-flight validator for swarm task DAGs.

    Guarantees BEFORE a single worker thread is created:
      1. Non-empty DAG with unique `task_id`s.
      2. Every `depends_on` target exists in the DAG.
      3. Acyclicity verified via Kahn topological layering + Tarjan SCC cycle diagnostics.
      4. Zero concurrent file-ownership collisions: any two tasks claiming exact or
         parent/child overlapping `owned_paths` MUST be ordered by a direct or transitive
         `depends_on` edge; otherwise `FileOwnershipConflictError` is raised upfront.
    """

    @staticmethod
    def _tarjan_cycle_sccs(
        nodes: Sequence[str],
        adjacency: Mapping[str, Sequence[str]],
    ) -> tuple[list[tuple[str, ...]], list[str]]:
        """Run iterative Tarjan SCC to isolate cyclic components and one concrete cycle."""
        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        tarjan_stack: list[str] = []
        on_stack: set[str] = set()
        cyclic_sccs: list[tuple[str, ...]] = []

        for start_node in sorted(nodes):
            if start_node in indices:
                continue
            call_stack: list[tuple[str, list[str], int]] = [
                (start_node, sorted(adjacency.get(start_node, ())), 0)
            ]
            indices[start_node] = index_counter
            lowlink[start_node] = index_counter
            index_counter += 1
            tarjan_stack.append(start_node)
            on_stack.add(start_node)

            while call_stack:
                v, neighbors, idx = call_stack[-1]
                if idx < len(neighbors):
                    w = neighbors[idx]
                    call_stack[-1] = (v, neighbors, idx + 1)
                    if w not in indices:
                        indices[w] = index_counter
                        lowlink[w] = index_counter
                        index_counter += 1
                        tarjan_stack.append(w)
                        on_stack.add(w)
                        call_stack.append((w, sorted(adjacency.get(w, ())), 0))
                    elif w in on_stack:
                        lowlink[v] = min(lowlink[v], indices[w])
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        lowlink[parent] = min(lowlink[parent], lowlink[v])
                    if lowlink[v] == indices[v]:
                        comp: list[str] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack.remove(w)
                            comp.append(w)
                            if w == v:
                                break
                        if len(comp) > 1 or (
                            len(comp) == 1 and comp[0] in adjacency.get(comp[0], ())
                        ):
                            cyclic_sccs.append(tuple(sorted(comp)))

        # Extract one deterministic cycle path from the first cyclic SCC via iterative DFS
        cycle_path: list[str] = []
        if cyclic_sccs:
            scc_set = set(cyclic_sccs[0])
            start = cyclic_sccs[0][0]
            if start in adjacency.get(start, ()):
                cycle_path = [start, start]
            else:
                path_stack: list[str] = [start]
                in_path: dict[str, int] = {start: 0}
                dfs_frames: list[tuple[str, list[str], int]] = [
                    (start, [n for n in sorted(adjacency.get(start, ())) if n in scc_set], 0)
                ]
                visited_dead: set[str] = set()
                while dfs_frames and not cycle_path:
                    u, nbrs, idx = dfs_frames[-1]
                    if idx < len(nbrs):
                        nxt = nbrs[idx]
                        dfs_frames[-1] = (u, nbrs, idx + 1)
                        if nxt in in_path:
                            cycle_path.extend(path_stack[in_path[nxt] :] + [nxt])
                            break
                        if nxt not in visited_dead:
                            in_path[nxt] = len(path_stack)
                            path_stack.append(nxt)
                            dfs_frames.append(
                                (
                                    nxt,
                                    [n for n in sorted(adjacency.get(nxt, ())) if n in scc_set],
                                    0,
                                )
                            )
                    else:
                        dfs_frames.pop()
                        popped = path_stack.pop()
                        in_path.pop(popped, None)
                        visited_dead.add(popped)

        return cyclic_sccs, cycle_path

    @classmethod
    def validate(cls, tasks: Sequence[SwarmTaskSpec]) -> SwarmDAGValidationReport:
        if not tasks:
            raise SwarmValidationError("Swarm DAG must contain at least one SwarmTaskSpec.")

        # 1. Duplicate task_id check
        task_map: dict[str, SwarmTaskSpec] = {}
        duplicates: list[str] = []
        for spec in tasks:
            if not isinstance(spec, SwarmTaskSpec):
                raise SwarmValidationError(
                    f"Expected SwarmTaskSpec instance, got {type(spec).__name__}."
                )
            if spec.task_id in task_map:
                duplicates.append(spec.task_id)
            else:
                task_map[spec.task_id] = spec
        if duplicates:
            raise DuplicateTaskIdError(duplicates)

        # 2. Missing dependency check (note: self-loops are valid IDs caught cleanly as cycles below)
        missing_edges: list[tuple[str, str]] = []
        for tid in sorted(task_map):
            spec = task_map[tid]
            for dep in spec.depends_on:
                if dep not in task_map:
                    missing_edges.append((tid, dep))
        if missing_edges:
            raise MissingDependencyError(missing_edges)

        # 3. Build directed execution graph: dep -> dependent task
        dependents: dict[str, list[str]] = {tid: [] for tid in task_map}
        in_degree: dict[str, int] = {tid: 0 for tid in task_map}
        for tid in sorted(task_map):
            spec = task_map[tid]
            for dep in spec.depends_on:
                dependents[dep].append(tid)
                in_degree[tid] += 1
        for dep_list in dependents.values():
            dep_list.sort()

        # Kahn's topological sort (deterministic lexicographic min-heap) + wave depth
        heap: list[str] = [tid for tid, deg in in_degree.items() if deg == 0]
        heapq.heapify(heap)
        topo_order: list[str] = []
        wave_of: dict[str, int] = {}

        while heap:
            u = heapq.heappop(heap)
            topo_order.append(u)
            deps = task_map[u].depends_on
            wave_of[u] = 0 if not deps else (1 + max(wave_of[d] for d in deps))
            for nxt in dependents[u]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    heapq.heappush(heap, nxt)

        if len(topo_order) != len(task_map):
            # Tarjan SCC on the execution graph for exact cycle isolation
            sccs, cycle_path = cls._tarjan_cycle_sccs(list(task_map.keys()), dependents)
            cycle_nodes = sorted({n for comp in sccs for n in comp})
            if not cycle_nodes:
                cycle_nodes = sorted(tid for tid in task_map if tid not in set(topo_order))
            raise DependencyCycleError(cycle_nodes, sccs=sccs, cycle_path=cycle_path)

        # Group execution waves
        max_wave = max(wave_of.values(), default=0)
        waves: list[tuple[str, ...]] = []
        for w_idx in range(max_wave + 1):
            members = tuple(sorted(tid for tid, w in wave_of.items() if w == w_idx))
            waves.append(members)

        # 4. Compute exact transitive ancestor closure over topological order
        ancestors_sets: dict[str, frozenset[str]] = {}
        for tid in topo_order:
            acc: set[str] = set()
            for dep in task_map[tid].depends_on:
                acc.add(dep)
                acc.update(ancestors_sets[dep])
            ancestors_sets[tid] = frozenset(acc)

        # 5. Detect concurrent file-ownership collisions (unordered pairs with overlapping paths)
        conflicts: list[dict[str, Any]] = []
        serialized_shared: list[dict[str, Any]] = []
        owned_path_index: dict[str, list[str]] = {}

        sorted_ids = sorted(task_map.keys())
        for tid in sorted_ids:
            for p in task_map[tid].owned_paths:
                owned_path_index.setdefault(p, []).append(tid)

        for i in range(len(sorted_ids)):
            tid_a = sorted_ids[i]
            paths_a = task_map[tid_a].owned_paths
            if not paths_a:
                continue
            for j in range(i + 1, len(sorted_ids)):
                tid_b = sorted_ids[j]
                paths_b = task_map[tid_b].owned_paths
                if not paths_b:
                    continue

                ordered_a_before_b = tid_a in ancestors_sets[tid_b]
                ordered_b_before_a = tid_b in ancestors_sets[tid_a]
                is_serialized = ordered_a_before_b or ordered_b_before_a

                for pa in paths_a:
                    for pb in paths_b:
                        overlap = paths_overlap(pa, pb)
                        if overlap is None:
                            continue
                        if is_serialized:
                            first_t, second_t = (
                                (tid_a, tid_b) if ordered_a_before_b else (tid_b, tid_a)
                            )
                            serialized_shared.append(
                                {
                                    "first_task": first_t,
                                    "second_task": second_t,
                                    "path_a": pa,
                                    "path_b": pb,
                                    "overlap_kind": overlap,
                                }
                            )
                        else:
                            conflicts.append(
                                {
                                    "task_a": tid_a,
                                    "task_b": tid_b,
                                    "path_a": pa,
                                    "path_b": pb,
                                    "overlap_kind": overlap,
                                    "remediation": (
                                        f"Add a depends_on edge between {tid_a!r} and {tid_b!r}, "
                                        "or partition owned_paths into disjoint files."
                                    ),
                                }
                            )

        if conflicts:
            raise FileOwnershipConflictError(conflicts)

        return SwarmDAGValidationReport(
            valid=True,
            task_count=len(task_map),
            topological_order=tuple(topo_order),
            execution_waves=tuple(waves),
            max_parallelism=max((len(w) for w in waves), default=0),
            critical_path_depth=len(waves),
            ancestors_map={k: tuple(sorted(v)) for k, v in ancestors_sets.items()},
            serialized_shared_paths=tuple(serialized_shared),
            owned_path_index={k: tuple(v) for k, v in sorted(owned_path_index.items())},
        )


# ---------------------------------------------------------------------------
# Execution Records, Sealed Receipt & Cryptographic Verification
# ---------------------------------------------------------------------------


@dataclass
class AttemptRecord:
    """Telemetry for a single worker execution + deterministic verifier gate attempt."""

    attempt: int
    tier: str
    worker_id: str
    escalated: bool
    started_at_utc: str
    duration_sec: float
    worker_ok: bool
    worker_error: str | None
    http_status: int | None
    verifier_ran: bool
    verifier_passed: bool | None
    verifier_feedback: str
    output_sha256: str | None
    output_chars: int
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "tier": self.tier,
            "worker_id": self.worker_id,
            "escalated": self.escalated,
            "started_at_utc": self.started_at_utc,
            "duration_sec": round(self.duration_sec, 6),
            "worker_ok": self.worker_ok,
            "worker_error": self.worker_error,
            "http_status": self.http_status,
            "verifier_ran": self.verifier_ran,
            "verifier_passed": self.verifier_passed,
            "verifier_feedback": self.verifier_feedback,
            "output_sha256": self.output_sha256,
            "output_chars": self.output_chars,
            "usage": copy.deepcopy(self.usage),
        }


@dataclass
class TaskExecutionResult:
    """Final execution outcome of one task node in a swarm run."""

    task_id: str
    role: str
    status: str
    initial_tier: str
    final_tier: str | None
    worker_id: str | None
    escalated_to_architect: bool
    attempts_used: int
    output: str | None
    output_sha256: str | None
    verifier_passed: bool | None
    final_feedback: str
    owned_paths: tuple[str, ...]
    depends_on: tuple[str, ...]
    failed_upstream_ids: tuple[str, ...]
    started_at_utc: str | None
    finished_at_utc: str | None
    duration_sec: float
    attempts: list[AttemptRecord] = field(default_factory=list)

    def to_dict(self, *, include_output: bool = True) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "task_id": self.task_id,
            "role": self.role,
            "status": self.status,
            "initial_tier": self.initial_tier,
            "final_tier": self.final_tier,
            "worker_id": self.worker_id,
            "escalated_to_architect": self.escalated_to_architect,
            "attempts_used": self.attempts_used,
            "output_sha256": self.output_sha256,
            "verifier_passed": self.verifier_passed,
            "final_feedback": self.final_feedback,
            "owned_paths": list(self.owned_paths),
            "depends_on": list(self.depends_on),
            "failed_upstream_ids": list(self.failed_upstream_ids),
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "duration_sec": round(self.duration_sec, 6),
            "attempts": [a.to_dict() for a in self.attempts],
        }
        if include_output:
            doc["output"] = self.output
        return doc


@dataclass
class SwarmExecutionReport:
    """Complete swarm execution outcome including tamper-evident SHA-256 receipt."""

    swarm_id: str
    status: str
    validation: SwarmDAGValidationReport
    tasks: dict[str, TaskExecutionResult]
    parallel_wall_sec: float
    sum_task_sec: float
    effective_concurrency_speedup: float
    max_observed_concurrency: int
    total_worker_calls: int
    call_budget: int | None
    wall_clock_budget_sec: float | None
    budget_exhausted_reason: str | None
    raw_passthrough_mode: bool
    owner_sovereign_contract: dict[str, Any]
    receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "swarm_id": self.swarm_id,
            "status": self.status,
            "validation": self.validation.to_dict(),
            "tasks": {tid: res.to_dict(include_output=True) for tid, res in self.tasks.items()},
            "parallel_wall_sec": round(self.parallel_wall_sec, 6),
            "sum_task_sec": round(self.sum_task_sec, 6),
            "effective_concurrency_speedup": round(self.effective_concurrency_speedup, 4),
            "max_observed_concurrency": self.max_observed_concurrency,
            "total_worker_calls": self.total_worker_calls,
            "call_budget": self.call_budget,
            "wall_clock_budget_sec": self.wall_clock_budget_sec,
            "budget_exhausted_reason": self.budget_exhausted_reason,
            "raw_passthrough_mode": self.raw_passthrough_mode,
            "owner_sovereign_contract": copy.deepcopy(self.owner_sovereign_contract),
            "receipt": copy.deepcopy(self.receipt),
        }


def seal_swarm_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a swarm execution receipt dictionary with a canonical SHA-256 digest."""
    body = {k: copy.deepcopy(v) for k, v in payload.items() if k != "receipt_sha256"}
    digest = _sha256_text(_canonical_json(body))
    body["receipt_sha256"] = digest
    return body


def verify_swarm_receipt(
    receipt_or_report: Mapping[str, Any] | SwarmExecutionReport,
) -> tuple[bool, str]:
    """Verify cryptographic integrity of a SHA-256-sealed swarm execution receipt.

    Accepts a raw receipt mapping, a `SwarmExecutionReport`, or a `.to_dict()` envelope
    containing a `"receipt"` key. Returns `(True, "OK")` if untouched, else `(False, reason)`.
    """
    if isinstance(receipt_or_report, SwarmExecutionReport):
        receipt: Any = receipt_or_report.receipt
    elif isinstance(receipt_or_report, Mapping):
        if "receipt" in receipt_or_report and isinstance(receipt_or_report["receipt"], Mapping):
            receipt = receipt_or_report["receipt"]
        else:
            receipt = receipt_or_report
    else:
        return False, "Receipt must be a mapping or SwarmExecutionReport."

    if not isinstance(receipt, Mapping):
        return False, "Receipt payload is not a mapping."

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return (
            False,
            f"Unexpected schema_version {receipt.get('schema_version')!r}; "
            f"expected {RECEIPT_SCHEMA_VERSION!r}.",
        )

    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False, "Missing or malformed receipt_sha256."
    try:
        int(claimed, 16)
    except ValueError:
        return False, "receipt_sha256 is not valid hexadecimal."

    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected = _sha256_text(_canonical_json(body))
    except (TypeError, ValueError) as exc:
        return False, f"Receipt cannot be canonically serialized: {exc}"

    if not hmac.compare_digest(claimed.lower(), expected.lower()):
        return (
            False,
            f"SHA-256 tamper mismatch: claimed={claimed[:16]}... != expected={expected[:16]}...",
        )
    return True, "OK"


# ---------------------------------------------------------------------------
# Parallel Bounded Local Swarm Coordinator
# ---------------------------------------------------------------------------


@dataclass
class _EndpointRuntimeStats:
    in_flight: int = 0
    total_calls: int = 0
    consecutive_errors: int = 0


class LocalSwarmCoordinator:
    """Thread-safe bounded parallel DAG swarm coordinator for local ExoCore/T3/V100 execution."""

    def __init__(
        self,
        endpoints: Sequence[SwarmWorkerEndpoint] | None = None,
        *,
        jit_workers: Sequence[SwarmWorkerEndpoint | Callable[[WorkerRequest], Any]] | None = None,
        architect_workers: Sequence[SwarmWorkerEndpoint | Callable[[WorkerRequest], Any]] | None = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
        default_timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        default_api_key: str | None = None,
        raw_passthrough_mode: bool = False,
        wall_clock_budget_sec: float | None = None,
        max_total_calls: int | None = None,
        escalate_to_architect_on_final_retry: bool = True,
        include_upstream_outputs_in_prompt: bool = True,
        max_upstream_context_chars: int = DEFAULT_MAX_UPSTREAM_CONTEXT_CHARS,
    ) -> None:
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
            raise SwarmValidationError("max_workers must be an integer >= 1.")
        if float(default_timeout_sec) <= 0.0:
            raise SwarmValidationError("default_timeout_sec must be > 0.")
        if wall_clock_budget_sec is not None and float(wall_clock_budget_sec) <= 0.0:
            raise SwarmValidationError("wall_clock_budget_sec must be > 0 or None.")
        if max_total_calls is not None and (
            not isinstance(max_total_calls, int)
            or isinstance(max_total_calls, bool)
            or max_total_calls < 1
        ):
            raise SwarmValidationError("max_total_calls must be an integer >= 1 or None.")

        normalized_endpoints: list[SwarmWorkerEndpoint] = []
        seen_ids: set[str] = set()

        def _register(ep: SwarmWorkerEndpoint) -> None:
            if ep.worker_id in seen_ids:
                raise SwarmValidationError(f"Duplicate worker_id registered: {ep.worker_id!r}")
            seen_ids.add(ep.worker_id)
            normalized_endpoints.append(ep)

        if endpoints:
            for ep in endpoints:
                if not isinstance(ep, SwarmWorkerEndpoint):
                    raise SwarmValidationError(
                        f"Expected SwarmWorkerEndpoint, got {type(ep).__name__}."
                    )
                _register(ep)

        if jit_workers:
            for idx, item in enumerate(jit_workers):
                if isinstance(item, SwarmWorkerEndpoint):
                    _register(item)
                elif callable(item):
                    _register(
                        SwarmWorkerEndpoint(
                            worker_id=f"jit-callable-{idx}",
                            tier=TaskTier.JIT_WORKER.value,
                            model="jit-callable",
                            callable_fn=item,
                            timeout_sec=float(default_timeout_sec),
                            raw_passthrough_mode=raw_passthrough_mode,
                        )
                    )
                else:
                    raise SwarmValidationError(
                        f"jit_workers[{idx}] must be SwarmWorkerEndpoint or callable."
                    )

        if architect_workers:
            for idx, item in enumerate(architect_workers):
                if isinstance(item, SwarmWorkerEndpoint):
                    _register(item)
                elif callable(item):
                    _register(
                        SwarmWorkerEndpoint(
                            worker_id=f"architect-callable-{idx}",
                            tier=TaskTier.ARCHITECT.value,
                            model="architect-callable",
                            callable_fn=item,
                            timeout_sec=float(default_timeout_sec),
                            raw_passthrough_mode=raw_passthrough_mode,
                        )
                    )
                else:
                    raise SwarmValidationError(
                        f"architect_workers[{idx}] must be SwarmWorkerEndpoint or callable."
                    )

        if not normalized_endpoints:
            raise SwarmValidationError(
                "LocalSwarmCoordinator requires at least one worker endpoint or callable adapter."
            )

        self._endpoints: tuple[SwarmWorkerEndpoint, ...] = tuple(normalized_endpoints)
        self._endpoints_by_tier: dict[str, tuple[SwarmWorkerEndpoint, ...]] = {
            TaskTier.JIT_WORKER.value: tuple(
                ep for ep in normalized_endpoints if ep.tier == TaskTier.JIT_WORKER.value
            ),
            TaskTier.ARCHITECT.value: tuple(
                ep for ep in normalized_endpoints if ep.tier == TaskTier.ARCHITECT.value
            ),
        }
        self._max_workers = max_workers
        self._default_timeout_sec = float(default_timeout_sec)
        self._default_api_key = default_api_key
        self._raw_passthrough_mode = bool(raw_passthrough_mode)
        self._wall_clock_budget_sec = (
            float(wall_clock_budget_sec) if wall_clock_budget_sec is not None else None
        )
        self._max_total_calls = max_total_calls
        self._escalate_to_architect_on_final_retry = bool(escalate_to_architect_on_final_retry)
        self._include_upstream_outputs_in_prompt = bool(include_upstream_outputs_in_prompt)
        self._max_upstream_context_chars = max(256, int(max_upstream_context_chars))

        self._lock = threading.Lock()
        self._rr_cursors: dict[str, int] = {
            TaskTier.JIT_WORKER.value: 0,
            TaskTier.ARCHITECT.value: 0,
        }
        self._stats: dict[str, _EndpointRuntimeStats] = {
            ep.worker_id: _EndpointRuntimeStats() for ep in normalized_endpoints
        }

    @property
    def endpoints(self) -> tuple[SwarmWorkerEndpoint, ...]:
        return self._endpoints

    def _acquire_endpoint(self, tier: str) -> SwarmWorkerEndpoint:
        """Select least-in-flight + round-robin endpoint for `tier` atomically under lock."""
        pool = self._endpoints_by_tier.get(tier, ())
        if not pool:
            raise SwarmValidationError(
                f"No worker endpoints configured for tier {tier!r}."
            )
        with self._lock:
            cursor = self._rr_cursors.get(tier, 0) % len(pool)
            rotated = pool[cursor:] + pool[:cursor]
            chosen = min(
                rotated,
                key=lambda ep: (
                    self._stats[ep.worker_id].in_flight,
                    self._stats[ep.worker_id].consecutive_errors,
                    self._stats[ep.worker_id].total_calls,
                ),
            )
            chosen_idx = pool.index(chosen)
            self._rr_cursors[tier] = (chosen_idx + 1) % len(pool)
            st = self._stats[chosen.worker_id]
            st.in_flight += 1
            st.total_calls += 1
            return chosen

    def _release_endpoint(self, worker_id: str, *, succeeded: bool) -> None:
        with self._lock:
            st = self._stats[worker_id]
            st.in_flight = max(0, st.in_flight - 1)
            if succeeded:
                st.consecutive_errors = 0
            else:
                st.consecutive_errors += 1

    def _build_attempt_prompt(
        self,
        spec: SwarmTaskSpec,
        *,
        upstream_outputs: Mapping[str, str],
        prior_feedback: Sequence[str],
        attempt: int,
        escalated: bool,
    ) -> str:
        sections: list[str] = [spec.prompt]

        if upstream_outputs and self._include_upstream_outputs_in_prompt:
            parts: list[str] = []
            budget = self._max_upstream_context_chars
            per_dep_budget = max(256, budget // max(1, len(upstream_outputs)))
            for dep_id in spec.depends_on:
                if dep_id not in upstream_outputs:
                    continue
                val = upstream_outputs[dep_id]
                if len(val) > per_dep_budget:
                    val = val[:per_dep_budget] + "\n...[truncated]"
                parts.append(f"### Upstream Task `{dep_id}` Output\n{val}")
            if parts:
                sections.append(
                    "[UPSTREAM DEPENDENCY CONTEXT]\n" + "\n\n".join(parts)
                )

        if prior_feedback:
            header = (
                f"[PREVIOUS ATTEMPT VERIFICATION FAILURE TRACE — ESCALATED TO ARCHITECT (attempt {attempt})]"
                if escalated
                else f"[PREVIOUS ATTEMPT VERIFICATION FAILURE TRACE (attempt {attempt})]"
            )
            trace_lines = "\n".join(f"- {line}" for line in prior_feedback)
            sections.append(
                f"{header}\n"
                "Fix every defect listed below so the deterministic verifier passes:\n"
                f"{trace_lines}"
            )

        return "\n\n".join(sections)

    def _invoke_http_endpoint(
        self,
        endpoint: SwarmWorkerEndpoint,
        worker_req: WorkerRequest,
    ) -> tuple[str, dict[str, Any], int]:
        assert endpoint.base_url is not None
        path = endpoint.chat_completions_path
        if not path.startswith("/"):
            path = "/" + path
        url = f"{endpoint.base_url}{path}"

        messages: list[dict[str, str]] = []
        if worker_req.system_prompt and not worker_req.raw_passthrough_mode:
            messages.append({"role": "system", "content": worker_req.system_prompt})
        elif worker_req.system_prompt and worker_req.raw_passthrough_mode:
            # In raw mode, honor caller-explicit system_prompt verbatim without wrapper injection
            messages.append({"role": "system", "content": worker_req.system_prompt})
        messages.append({"role": "user", "content": worker_req.prompt})

        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            "stream": False,
        }
        if worker_req.temperature is not None:
            payload["temperature"] = float(worker_req.temperature)
        if worker_req.max_tokens is not None:
            payload["max_tokens"] = int(worker_req.max_tokens)

        def _set_header_ci(dst: dict[str, str], name: str, value: str) -> None:
            target = name.lower()
            for existing in [k for k in dst if k.lower() == target]:
                del dst[existing]
            dst[name] = value

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        token = endpoint.resolve_api_key(self._default_api_key)
        if token:
            _set_header_ci(headers, "Authorization", f"Bearer {token}")
        for k, v in endpoint.extra_headers.items():
            _set_header_ci(headers, str(k), str(v))
        for k, v in worker_req.headers.items():
            _set_header_ci(headers, str(k), str(v))
        if worker_req.raw_passthrough_mode:
            _set_header_ci(headers, "X-ExoCore-Mode", "raw")

        body_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        opener = _build_direct_opener()

        try:
            with opener.open(req, timeout=worker_req.timeout_sec) as resp:
                status_code = int(getattr(resp, "status", 200))
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise WorkerInvocationError(
                f"HTTP {exc.code} from {endpoint.worker_id}: {err_body or exc.reason}",
                http_status=int(exc.code),
            ) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise WorkerInvocationError(
                f"Timeout ({worker_req.timeout_sec:.2f}s) calling {endpoint.worker_id}",
                timed_out=True,
            ) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            is_to = isinstance(reason, (socket.timeout, TimeoutError))
            raise WorkerInvocationError(
                f"Connection error calling {endpoint.worker_id}: {reason}",
                timed_out=is_to,
            ) from exc
        except Exception as exc:
            raise WorkerInvocationError(
                f"Unexpected transport error calling {endpoint.worker_id}: {exc}"
            ) from exc

        if not (200 <= status_code < 300):
            raise WorkerInvocationError(
                f"Unexpected HTTP {status_code} from {endpoint.worker_id}",
                http_status=status_code,
            )

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WorkerInvocationError(
                f"Invalid JSON response from {endpoint.worker_id}: {exc}",
                http_status=status_code,
            ) from exc

        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices:
            raise WorkerInvocationError(
                f"Malformed OpenAI response from {endpoint.worker_id}: missing choices[]",
                http_status=status_code,
            )
        msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        if not isinstance(msg, Mapping):
            raise WorkerInvocationError(
                f"Malformed OpenAI response from {endpoint.worker_id}: missing choices[0].message",
                http_status=status_code,
            )

        content = msg.get("content")
        if isinstance(content, list):
            chunks: list[str] = []
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "text":
                    chunks.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    chunks.append(part)
            text = "".join(chunks)
        elif content is None:
            text = ""
        else:
            text = str(content)

        usage = parsed.get("usage")
        usage_dict = dict(usage) if isinstance(usage, Mapping) else {}
        return text, usage_dict, status_code

    def _invoke_callable_endpoint(
        self,
        endpoint: SwarmWorkerEndpoint,
        worker_req: WorkerRequest,
    ) -> tuple[str, dict[str, Any], int | None]:
        assert endpoint.callable_fn is not None
        try:
            raw_out = endpoint.callable_fn(worker_req)
        except Exception as exc:
            raise WorkerInvocationError(
                f"Callable worker {endpoint.worker_id} raised {type(exc).__name__}: {exc}"
            ) from exc

        if isinstance(raw_out, Mapping):
            text = str(raw_out.get("content", raw_out.get("text", "")))
            usage = raw_out.get("usage")
            usage_dict = dict(usage) if isinstance(usage, Mapping) else {}
            status_val = raw_out.get("http_status")
            status_code = int(status_val) if status_val is not None else None
            return text, usage_dict, status_code
        return str(raw_out), {}, None

    def run(
        self,
        tasks: Sequence[SwarmTaskSpec],
        *,
        swarm_id: str | None = None,
        max_workers: int | None = None,
        wall_clock_budget_sec: float | None = None,
        max_total_calls: int | None = None,
        headers: Mapping[str, str] | None = None,
        raw_passthrough_mode: bool | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> SwarmExecutionReport:
        """Validate DAG statically and execute all tasks with bounded parallelism.

        Pre-flight validation (`SwarmDAGValidator.validate`) executes BEFORE creating
        any `ThreadPoolExecutor` or worker thread.
        """
        # 1. Static Pre-Flight Validation (ZERO threads spawned if invalid!)
        validation = SwarmDAGValidator.validate(tasks)
        task_map: dict[str, SwarmTaskSpec] = {t.task_id: t for t in tasks}

        # Verify that every required initial tier has at least one endpoint configured
        required_tiers = {t.target_tier for t in tasks}
        for tier in sorted(required_tiers):
            if not self._endpoints_by_tier.get(tier):
                raise SwarmValidationError(
                    f"DAG includes task(s) targeting tier {tier!r}, but no {tier!r} worker "
                    "endpoints are registered on LocalSwarmCoordinator."
                )

        run_swarm_id = swarm_id or f"swarm-{uuid.uuid4().hex[:12]}"
        run_max_workers = max_workers if max_workers is not None else self._max_workers
        if not isinstance(run_max_workers, int) or isinstance(run_max_workers, bool) or run_max_workers < 1:
            raise SwarmValidationError("max_workers must be an integer >= 1.")
        effective_max_workers = max(1, min(run_max_workers, len(tasks)))

        run_wall_budget = (
            float(wall_clock_budget_sec)
            if wall_clock_budget_sec is not None
            else self._wall_clock_budget_sec
        )
        if run_wall_budget is not None and run_wall_budget <= 0.0:
            raise SwarmValidationError("wall_clock_budget_sec must be > 0 or None.")

        run_call_budget = (
            int(max_total_calls) if max_total_calls is not None else self._max_total_calls
        )
        if run_call_budget is not None and run_call_budget < 1:
            raise SwarmValidationError("max_total_calls must be >= 1 or None.")

        run_raw_mode = (
            bool(raw_passthrough_mode)
            if raw_passthrough_mode is not None
            else (self._raw_passthrough_mode or is_raw_passthrough_mode(headers))
        )

        # Build clean propagated headers (case-insensitively deduplicating X-ExoCore-Mode)
        base_headers: dict[str, str] = {}
        if headers:
            for k, v in headers.items():
                if v is not None:
                    k_str = str(k)
                    for existing in [ek for ek in base_headers if ek.lower() == k_str.lower()]:
                        del base_headers[existing]
                    base_headers[k_str] = str(v)
        if run_raw_mode:
            for existing in [ek for ek in base_headers if ek.lower() == "x-exocore-mode"]:
                del base_headers[existing]
            base_headers["X-ExoCore-Mode"] = "raw"

        # Shared run-scoped synchronization state
        state_lock = threading.Lock()
        active_calls = 0
        max_observed_concurrency = 0
        total_calls_used = 0
        budget_exhausted_reason: str | None = None
        active_owned_locks: dict[str, str] = {}  # normalized_path -> task_id

        run_started_utc = _utc_now_iso()
        run_t0 = time.monotonic()

        def _remaining_wall() -> float | None:
            if run_wall_budget is None:
                return None
            return run_wall_budget - (time.monotonic() - run_t0)

        def _reserve_call_budget() -> tuple[bool, str | None]:
            nonlocal total_calls_used, budget_exhausted_reason
            with state_lock:
                rem = _remaining_wall()
                if rem is not None and rem <= 0.0:
                    if budget_exhausted_reason is None:
                        budget_exhausted_reason = (
                            f"wall_clock_budget_sec ({run_wall_budget:.3f}s) exceeded"
                        )
                    return False, budget_exhausted_reason
                if run_call_budget is not None and total_calls_used >= run_call_budget:
                    if budget_exhausted_reason is None:
                        budget_exhausted_reason = (
                            f"max_total_calls ({run_call_budget}) budget exhausted"
                        )
                    return False, budget_exhausted_reason
                total_calls_used += 1
                return True, None

        def _acquire_runtime_path_locks(spec: SwarmTaskSpec) -> None:
            """Defense-in-depth runtime verification of disjoint file ownership."""
            if not spec.owned_paths:
                return
            with state_lock:
                for p in spec.owned_paths:
                    for active_p, owner_tid in active_owned_locks.items():
                        if paths_overlap(p, active_p) is not None:
                            raise FileOwnershipConflictError(
                                [
                                    {
                                        "task_a": owner_tid,
                                        "task_b": spec.task_id,
                                        "path_a": active_p,
                                        "path_b": p,
                                        "overlap_kind": paths_overlap(p, active_p),
                                    }
                                ]
                            )
                for p in spec.owned_paths:
                    active_owned_locks[p] = spec.task_id

        def _release_runtime_path_locks(spec: SwarmTaskSpec) -> None:
            if not spec.owned_paths:
                return
            with state_lock:
                for p in spec.owned_paths:
                    if active_owned_locks.get(p) == spec.task_id:
                        del active_owned_locks[p]

        def _execute_task(
            spec: SwarmTaskSpec,
            upstream_outputs: dict[str, str],
        ) -> TaskExecutionResult:
            nonlocal active_calls, max_observed_concurrency
            started_utc = _utc_now_iso()
            t_start = time.monotonic()
            max_attempts = 1 + spec.max_retries
            attempts: list[AttemptRecord] = []
            prior_feedback: list[str] = []
            last_output: str | None = None
            last_tier: str | None = None
            last_worker_id: str | None = None
            escalated_any = False

            _acquire_runtime_path_locks(spec)
            try:
                for attempt in range(1, max_attempts + 1):
                    can_call, budget_msg = _reserve_call_budget()
                    if not can_call:
                        final_status = (
                            TaskStatus.SKIPPED_BUDGET_EXHAUSTED.value
                            if attempt == 1
                            else TaskStatus.FAILED.value
                        )
                        return TaskExecutionResult(
                            task_id=spec.task_id,
                            role=spec.role,
                            status=final_status,
                            initial_tier=spec.target_tier,
                            final_tier=last_tier,
                            worker_id=last_worker_id,
                            escalated_to_architect=escalated_any,
                            attempts_used=len(attempts),
                            output=last_output,
                            output_sha256=_sha256_text(last_output) if last_output is not None else None,
                            verifier_passed=False if attempts else None,
                            final_feedback=budget_msg or "Budget exhausted",
                            owned_paths=spec.owned_paths,
                            depends_on=spec.depends_on,
                            failed_upstream_ids=(),
                            started_at_utc=started_utc,
                            finished_at_utc=_utc_now_iso(),
                            duration_sec=time.monotonic() - t_start,
                            attempts=attempts,
                        )

                    should_escalate = (
                        spec.target_tier == TaskTier.JIT_WORKER.value
                        and attempt == max_attempts
                        and spec.max_retries > 0
                        and self._escalate_to_architect_on_final_retry
                        and spec.escalate_to_architect_on_final_retry
                        and bool(self._endpoints_by_tier.get(TaskTier.ARCHITECT.value))
                    )
                    current_tier = TaskTier.ARCHITECT.value if should_escalate else spec.target_tier
                    if should_escalate:
                        escalated_any = True

                    endpoint = self._acquire_endpoint(current_tier)
                    last_tier = current_tier
                    last_worker_id = endpoint.worker_id

                    rem_wall = _remaining_wall()
                    eff_timeout = min(spec.timeout_sec, endpoint.timeout_sec)
                    if rem_wall is not None:
                        eff_timeout = max(0.05, min(eff_timeout, rem_wall))

                    rendered_prompt = self._build_attempt_prompt(
                        spec,
                        upstream_outputs=upstream_outputs,
                        prior_feedback=prior_feedback,
                        attempt=attempt,
                        escalated=should_escalate,
                    )

                    req_headers = dict(base_headers)
                    if not run_raw_mode:
                        req_headers.setdefault("X-Owner-Sovereign", "true")
                        req_headers["X-Swarm-Id"] = run_swarm_id
                        req_headers["X-Swarm-Task-Id"] = spec.task_id
                        req_headers["X-Swarm-Role"] = spec.role
                        req_headers["X-Swarm-Tier"] = current_tier
                        req_headers["X-Swarm-Attempt"] = str(attempt)

                    worker_req = WorkerRequest(
                        swarm_id=run_swarm_id,
                        task_id=spec.task_id,
                        role=spec.role,
                        tier=current_tier,
                        worker_id=endpoint.worker_id,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        escalated=should_escalate,
                        prompt=rendered_prompt,
                        original_prompt=spec.prompt,
                        system_prompt=spec.system_prompt,
                        upstream_outputs=dict(upstream_outputs),
                        prior_feedback=tuple(prior_feedback),
                        owned_paths=spec.owned_paths,
                        timeout_sec=eff_timeout,
                        temperature=spec.temperature,
                        max_tokens=spec.max_tokens,
                        raw_passthrough_mode=run_raw_mode or endpoint.raw_passthrough_mode,
                        headers=req_headers,
                    )

                    att_started_utc = _utc_now_iso()
                    att_t0 = time.monotonic()
                    worker_ok = False
                    worker_error: str | None = None
                    http_status: int | None = None
                    usage: dict[str, Any] = {}
                    output_text: str | None = None

                    with state_lock:
                        active_calls += 1
                        if active_calls > max_observed_concurrency:
                            max_observed_concurrency = active_calls
                    try:
                        if endpoint.callable_fn is not None:
                            output_text, usage, http_status = self._invoke_callable_endpoint(
                                endpoint, worker_req
                            )
                        else:
                            output_text, usage, http_status = self._invoke_http_endpoint(
                                endpoint, worker_req
                            )
                        worker_ok = True
                    except WorkerInvocationError as exc:
                        worker_error = str(exc)
                        http_status = exc.http_status
                    except Exception as exc:
                        worker_error = f"{type(exc).__name__}: {exc}"
                    finally:
                        with state_lock:
                            active_calls = max(0, active_calls - 1)
                        self._release_endpoint(endpoint.worker_id, succeeded=worker_ok)

                    att_duration = time.monotonic() - att_t0

                    if not worker_ok or output_text is None:
                        fb = (
                            f"Attempt {attempt} ({current_tier}/{endpoint.worker_id}) "
                            f"worker failure: {worker_error}"
                        )
                        attempts.append(
                            AttemptRecord(
                                attempt=attempt,
                                tier=current_tier,
                                worker_id=endpoint.worker_id,
                                escalated=should_escalate,
                                started_at_utc=att_started_utc,
                                duration_sec=att_duration,
                                worker_ok=False,
                                worker_error=worker_error,
                                http_status=http_status,
                                verifier_ran=False,
                                verifier_passed=None,
                                verifier_feedback=fb,
                                output_sha256=None,
                                output_chars=0,
                                usage=usage,
                            )
                        )
                        prior_feedback.append(fb)
                        continue

                    last_output = output_text
                    out_sha = _sha256_text(output_text)

                    # Verifier-Gated Completion check
                    if spec.verifier_fn is None:
                        attempts.append(
                            AttemptRecord(
                                attempt=attempt,
                                tier=current_tier,
                                worker_id=endpoint.worker_id,
                                escalated=should_escalate,
                                started_at_utc=att_started_utc,
                                duration_sec=att_duration,
                                worker_ok=True,
                                worker_error=None,
                                http_status=http_status,
                                verifier_ran=False,
                                verifier_passed=True,
                                verifier_feedback="OK (no verifier_fn configured)",
                                output_sha256=out_sha,
                                output_chars=len(output_text),
                                usage=usage,
                            )
                        )
                        return TaskExecutionResult(
                            task_id=spec.task_id,
                            role=spec.role,
                            status=TaskStatus.DONE.value,
                            initial_tier=spec.target_tier,
                            final_tier=current_tier,
                            worker_id=endpoint.worker_id,
                            escalated_to_architect=escalated_any,
                            attempts_used=len(attempts),
                            output=output_text,
                            output_sha256=out_sha,
                            verifier_passed=True,
                            final_feedback="OK (no verifier_fn configured)",
                            owned_paths=spec.owned_paths,
                            depends_on=spec.depends_on,
                            failed_upstream_ids=(),
                            started_at_utc=started_utc,
                            finished_at_utc=_utc_now_iso(),
                            duration_sec=time.monotonic() - t_start,
                            attempts=attempts,
                        )

                    # Run deterministic verifier gate safely
                    try:
                        v_res = spec.verifier_fn(output_text)
                        if not isinstance(v_res, tuple) or len(v_res) != 2:
                            v_passed = False
                            v_feedback = (
                                "verifier_fn returned malformed value; expected (bool, str)."
                            )
                        else:
                            v_passed = bool(v_res[0])
                            v_feedback = str(v_res[1])
                    except Exception as exc:
                        v_passed = False
                        v_feedback = f"verifier_fn raised {type(exc).__name__}: {exc}"

                    attempts.append(
                        AttemptRecord(
                            attempt=attempt,
                            tier=current_tier,
                            worker_id=endpoint.worker_id,
                            escalated=should_escalate,
                            started_at_utc=att_started_utc,
                            duration_sec=att_duration,
                            worker_ok=True,
                            worker_error=None,
                            http_status=http_status,
                            verifier_ran=True,
                            verifier_passed=v_passed,
                            verifier_feedback=v_feedback,
                            output_sha256=out_sha,
                            output_chars=len(output_text),
                            usage=usage,
                        )
                    )

                    if v_passed:
                        return TaskExecutionResult(
                            task_id=spec.task_id,
                            role=spec.role,
                            status=TaskStatus.DONE.value,
                            initial_tier=spec.target_tier,
                            final_tier=current_tier,
                            worker_id=endpoint.worker_id,
                            escalated_to_architect=escalated_any,
                            attempts_used=len(attempts),
                            output=output_text,
                            output_sha256=out_sha,
                            verifier_passed=True,
                            final_feedback=v_feedback,
                            owned_paths=spec.owned_paths,
                            depends_on=spec.depends_on,
                            failed_upstream_ids=(),
                            started_at_utc=started_utc,
                            finished_at_utc=_utc_now_iso(),
                            duration_sec=time.monotonic() - t_start,
                            attempts=attempts,
                        )

                    # Trace-conditioned retry: record exact verifier feedback + bounded preview
                    preview = output_text[:DEFAULT_MAX_FEEDBACK_PREVIEW_CHARS]
                    trace_entry = (
                        f"Attempt {attempt} ({current_tier}/{endpoint.worker_id}) "
                        f"FAILED verification: {v_feedback} | output_preview={preview!r}"
                    )
                    prior_feedback.append(trace_entry)

                # All retries exhausted without passing verifier
                final_fb = (
                    attempts[-1].verifier_feedback
                    if attempts
                    else "Task failed without completing an attempt."
                )
                return TaskExecutionResult(
                    task_id=spec.task_id,
                    role=spec.role,
                    status=TaskStatus.FAILED.value,
                    initial_tier=spec.target_tier,
                    final_tier=last_tier,
                    worker_id=last_worker_id,
                    escalated_to_architect=escalated_any,
                    attempts_used=len(attempts),
                    output=last_output,
                    output_sha256=_sha256_text(last_output) if last_output is not None else None,
                    verifier_passed=False,
                    final_feedback=final_fb,
                    owned_paths=spec.owned_paths,
                    depends_on=spec.depends_on,
                    failed_upstream_ids=(),
                    started_at_utc=started_utc,
                    finished_at_utc=_utc_now_iso(),
                    duration_sec=time.monotonic() - t_start,
                    attempts=attempts,
                )
            finally:
                _release_runtime_path_locks(spec)

        # 2. Event-Driven Bounded Parallel DAG Execution Loop
        pending: set[str] = set(validation.topological_order)
        results: dict[str, TaskExecutionResult] = {}
        running_futures: dict[concurrent.futures.Future[TaskExecutionResult], str] = {}

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=effective_max_workers,
            thread_name_prefix="exocore-swarm",
        ) as pool:
            while pending or running_futures:
                # Phase A: Propagate upstream failures/skips in topological order
                progressed = True
                while progressed:
                    progressed = False
                    for tid in validation.topological_order:
                        if tid not in pending:
                            continue
                        spec = task_map[tid]
                        non_done_deps = [
                            d
                            for d in spec.depends_on
                            if d in results and results[d].status != TaskStatus.DONE.value
                        ]
                        if not non_done_deps:
                            continue

                        has_upstream_failure = any(
                            results[d].status
                            in (
                                TaskStatus.FAILED.value,
                                TaskStatus.SKIPPED_UPSTREAM_FAILED.value,
                            )
                            for d in non_done_deps
                        )
                        skip_status = (
                            TaskStatus.SKIPPED_UPSTREAM_FAILED.value
                            if has_upstream_failure
                            else TaskStatus.SKIPPED_BUDGET_EXHAUSTED.value
                        )
                        reason = (
                            f"Skipped because upstream dependency failed: {non_done_deps}"
                            if has_upstream_failure
                            else f"Skipped because upstream dependency exhausted budget: {non_done_deps}"
                        )
                        pending.remove(tid)
                        results[tid] = TaskExecutionResult(
                            task_id=spec.task_id,
                            role=spec.role,
                            status=skip_status,
                            initial_tier=spec.target_tier,
                            final_tier=None,
                            worker_id=None,
                            escalated_to_architect=False,
                            attempts_used=0,
                            output=None,
                            output_sha256=None,
                            verifier_passed=None,
                            final_feedback=reason,
                            owned_paths=spec.owned_paths,
                            depends_on=spec.depends_on,
                            failed_upstream_ids=tuple(non_done_deps),
                            started_at_utc=None,
                            finished_at_utc=_utc_now_iso(),
                            duration_sec=0.0,
                            attempts=[],
                        )
                        progressed = True

                # Phase B: Check budgets & submit ready tasks up to available concurrency slots
                rem_wall = _remaining_wall()
                with state_lock:
                    calls_exhausted = (
                        run_call_budget is not None and total_calls_used >= run_call_budget
                    )
                    if rem_wall is not None and rem_wall <= 0.0 and budget_exhausted_reason is None:
                        budget_exhausted_reason = (
                            f"wall_clock_budget_sec ({run_wall_budget:.3f}s) exceeded"
                        )
                    if calls_exhausted and budget_exhausted_reason is None:
                        budget_exhausted_reason = (
                            f"max_total_calls ({run_call_budget}) budget exhausted"
                        )
                    budget_hit = budget_exhausted_reason is not None

                if budget_hit:
                    # Mark all ready-or-remaining pending tasks once no running futures can unlock them
                    if not running_futures:
                        for tid in validation.topological_order:
                            if tid not in pending:
                                continue
                            spec = task_map[tid]
                            pending.remove(tid)
                            results[tid] = TaskExecutionResult(
                                task_id=spec.task_id,
                                role=spec.role,
                                status=TaskStatus.SKIPPED_BUDGET_EXHAUSTED.value,
                                initial_tier=spec.target_tier,
                                final_tier=None,
                                worker_id=None,
                                escalated_to_architect=False,
                                attempts_used=0,
                                output=None,
                                output_sha256=None,
                                verifier_passed=None,
                                final_feedback=budget_exhausted_reason or "Budget exhausted",
                                owned_paths=spec.owned_paths,
                                depends_on=spec.depends_on,
                                failed_upstream_ids=(),
                                started_at_utc=None,
                                finished_at_utc=_utc_now_iso(),
                                duration_sec=0.0,
                                attempts=[],
                            )
                        break
                else:
                    ready_tasks = [
                        tid
                        for tid in validation.topological_order
                        if tid in pending
                        and all(
                            d in results and results[d].status == TaskStatus.DONE.value
                            for d in task_map[tid].depends_on
                        )
                    ]
                    free_slots = effective_max_workers - len(running_futures)
                    for tid in ready_tasks[: max(0, free_slots)]:
                        spec = task_map[tid]
                        upstream_outputs = {
                            d: (results[d].output or "") for d in spec.depends_on
                        }
                        pending.remove(tid)
                        fut = pool.submit(_execute_task, spec, upstream_outputs)
                        running_futures[fut] = tid

                if not running_futures:
                    # No futures running and nothing ready -> safety break
                    if pending:
                        for tid in list(pending):
                            spec = task_map[tid]
                            pending.remove(tid)
                            results[tid] = TaskExecutionResult(
                                task_id=spec.task_id,
                                role=spec.role,
                                status=TaskStatus.SKIPPED_BUDGET_EXHAUSTED.value,
                                initial_tier=spec.target_tier,
                                final_tier=None,
                                worker_id=None,
                                escalated_to_architect=False,
                                attempts_used=0,
                                output=None,
                                output_sha256=None,
                                verifier_passed=None,
                                final_feedback=budget_exhausted_reason
                                or "Task unschedulable after budget termination",
                                owned_paths=spec.owned_paths,
                                depends_on=spec.depends_on,
                                failed_upstream_ids=(),
                                started_at_utc=None,
                                finished_at_utc=_utc_now_iso(),
                                duration_sec=0.0,
                                attempts=[],
                            )
                    break

                # Phase C: Wait reactively for at least one running task to finish
                wait_timeout: float | None = None
                rem_after_submit = _remaining_wall()
                if rem_after_submit is not None:
                    wait_timeout = max(0.02, rem_after_submit)

                done_futs, _ = concurrent.futures.wait(
                    running_futures.keys(),
                    timeout=wait_timeout,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done_futs:
                    tid = running_futures.pop(fut)
                    spec = task_map[tid]
                    try:
                        results[tid] = fut.result()
                    except Exception as exc:
                        results[tid] = TaskExecutionResult(
                            task_id=spec.task_id,
                            role=spec.role,
                            status=TaskStatus.FAILED.value,
                            initial_tier=spec.target_tier,
                            final_tier=None,
                            worker_id=None,
                            escalated_to_architect=False,
                            attempts_used=0,
                            output=None,
                            output_sha256=None,
                            verifier_passed=False,
                            final_feedback=f"Unhandled coordinator exception: {type(exc).__name__}: {exc}",
                            owned_paths=spec.owned_paths,
                            depends_on=spec.depends_on,
                            failed_upstream_ids=(),
                            started_at_utc=None,
                            finished_at_utc=_utc_now_iso(),
                            duration_sec=0.0,
                            attempts=[],
                        )

        parallel_wall_sec = max(time.monotonic() - run_t0, 1e-9)
        run_finished_utc = _utc_now_iso()

        # Order results canonically in topological order
        ordered_results: dict[str, TaskExecutionResult] = {
            tid: results[tid] for tid in validation.topological_order
        }

        sum_task_sec = sum(r.duration_sec for r in ordered_results.values())
        effective_speedup = sum_task_sec / parallel_wall_sec if parallel_wall_sec > 0 else 0.0

        status_counts: dict[str, int] = {st.value: 0 for st in TaskStatus}
        for r in ordered_results.values():
            status_counts[r.status] = status_counts.get(r.status, 0) + 1

        if status_counts[TaskStatus.DONE.value] == len(ordered_results):
            swarm_status = "COMPLETED"
        elif budget_exhausted_reason is not None and status_counts[TaskStatus.SKIPPED_BUDGET_EXHAUSTED.value] > 0:
            swarm_status = "BUDGET_EXHAUSTED"
        elif status_counts[TaskStatus.DONE.value] > 0:
            swarm_status = "PARTIAL_FAILURE"
        else:
            swarm_status = "FAILED"

        owner_contract = copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)

        receipt_payload: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "engine_version": SWARM_ENGINE_VERSION,
            "swarm_id": run_swarm_id,
            "status": swarm_status,
            "started_at_utc": run_started_utc,
            "finished_at_utc": run_finished_utc,
            "raw_passthrough_mode": run_raw_mode,
            "owner_sovereign_contract": owner_contract,
            "max_workers": effective_max_workers,
            "wall_clock_budget_sec": run_wall_budget,
            "call_budget": run_call_budget,
            "budget_exhausted_reason": budget_exhausted_reason,
            "endpoints": [ep.to_public_dict() for ep in self._endpoints],
            "validation": validation.to_dict(),
            "telemetry": {
                "parallel_wall_sec": round(parallel_wall_sec, 6),
                "sum_task_sec": round(sum_task_sec, 6),
                "effective_concurrency_speedup": round(effective_speedup, 4),
                "max_observed_concurrency": max_observed_concurrency,
                "total_worker_calls": total_calls_used,
                "status_counts": status_counts,
                "escalations_to_architect": sum(
                    1 for r in ordered_results.values() if r.escalated_to_architect
                ),
            },
            "tasks": {
                tid: res.to_dict(include_output=False) for tid, res in ordered_results.items()
            },
            "extra_metadata": copy.deepcopy(dict(extra_metadata)) if extra_metadata else {},
        }
        sealed_receipt = seal_swarm_receipt(receipt_payload)

        return SwarmExecutionReport(
            swarm_id=run_swarm_id,
            status=swarm_status,
            validation=validation,
            tasks=ordered_results,
            parallel_wall_sec=parallel_wall_sec,
            sum_task_sec=sum_task_sec,
            effective_concurrency_speedup=effective_speedup,
            max_observed_concurrency=max_observed_concurrency,
            total_worker_calls=total_calls_used,
            call_budget=run_call_budget,
            wall_clock_budget_sec=run_wall_budget,
            budget_exhausted_reason=budget_exhausted_reason,
            raw_passthrough_mode=run_raw_mode,
            owner_sovereign_contract=owner_contract,
            receipt=sealed_receipt,
        )


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema & Dispatcher for ExoCore Multi-Agent / DeepSeek
# ---------------------------------------------------------------------------

MULTI_AGENT_SWARM_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "multi_agent_swarm_engine",
        "description": (
            "Run or pre-flight validate a bounded, parallel local multi-agent DAG swarm across "
            "ExoCore Inkling/Qwen/4x-V100 worker pool and Frontier-MoE Architect (:18791). "
            "Enforces static cycle rejection, disjoint file-ownership locks, verifier-gated "
            "completion with trace-conditioned retries + final-retry Architect escalation, "
            "upstream failure skip propagation, wall-clock/call budgets, X-ExoCore-Mode: raw "
            "passthrough, Owner-Sovereign read-only telemetry, and tamper-evident SHA-256 receipts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["offline_demo", "validate_dag", "run_swarm", "verify_receipt"],
                    "description": (
                        "Execution mode: 'offline_demo' (zero-network deterministic diamond-DAG demo), "
                        "'validate_dag' (static cycle + file-lock pre-flight), "
                        "'run_swarm' (validate + execute parallel bounded DAG), or "
                        "'verify_receipt' (verify SHA-256 tamper-evidence of a receipt)."
                    ),
                },
                "tasks": {
                    "type": "array",
                    "description": "List of DAG task specs (required for validate_dag and run_swarm).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string", "description": "Unique task identifier."},
                            "role": {"type": "string", "description": "Agent role (e.g. researcher, coder, reviewer)."},
                            "prompt": {"type": "string", "description": "Task instructions."},
                            "depends_on": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Upstream task_ids that must pass verification before this task starts.",
                            },
                            "owned_paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Disjoint file/directory paths owned by this task.",
                            },
                            "target_tier": {
                                "type": "string",
                                "enum": ["jit_worker", "architect"],
                                "description": "Initial execution tier (default: jit_worker).",
                            },
                            "max_retries": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 10,
                                "description": "Max verification retries after attempt 1.",
                            },
                            "timeout_sec": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "description": "Per-attempt timeout in seconds.",
                            },
                            "escalate_to_architect_on_final_retry": {
                                "type": "boolean",
                                "description": "Escalate jit_worker task to architect on final retry.",
                            },
                            "system_prompt": {"type": "string"},
                            "temperature": {"type": "number"},
                            "max_tokens": {"type": "integer", "minimum": 1},
                            "verifier": {
                                "type": "object",
                                "description": (
                                    "Optional declarative pure-stdlib verifier spec, e.g. "
                                    "{kind: 'json_object', required_keys: [...]}, "
                                    "{kind: 'python_ast_syntax'}, {kind: 'contains_all', substrings: [...]}."
                                ),
                            },
                        },
                        "required": ["task_id", "role", "prompt"],
                    },
                },
                "max_workers": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 32,
                    "description": "Maximum concurrent worker threads.",
                },
                "wall_clock_budget_sec": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Hard wall-clock budget in seconds for the entire swarm run.",
                },
                "max_total_calls": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Hard ceiling on total LLM worker calls across all tasks and retries.",
                },
                "raw_passthrough_mode": {
                    "type": "boolean",
                    "description": "Propagate X-ExoCore-Mode: raw without system wrapper injection.",
                },
                "receipt": {
                    "type": "object",
                    "description": "Sealed receipt JSON object (required for verify_receipt mode).",
                },
            },
            "required": ["mode"],
        },
    },
}


def dispatch_multi_agent_swarm_tool_call(
    arguments: Mapping[str, Any] | str,
    *,
    coordinator: LocalSwarmCoordinator | None = None,
    endpoints: Sequence[SwarmWorkerEndpoint] | None = None,
    headers: Mapping[str, str] | None = None,
    verifier_registry: Mapping[str, VerifierFn] | None = None,
) -> dict[str, Any]:
    """Execute an OpenAI function-calling invocation of `MULTI_AGENT_SWARM_TOOL_SCHEMA`."""
    if isinstance(arguments, str):
        args: Mapping[str, Any] = json.loads(arguments)
    elif isinstance(arguments, Mapping):
        args = arguments
    else:
        return {"ok": False, "error": "Tool arguments must be a JSON object or JSON string."}

    mode = str(args.get("mode", "")).strip().lower()
    if mode == "offline_demo":
        rep = run_offline_cli_demo(delay_sec=float(args.get("delay_sec", 0.0)))
        rep_dict = rep.to_dict() if hasattr(rep, "to_dict") else dict(rep)
        ver_ok = bool(rep_dict.get("receipt_verified", False))
        return {
            "ok": ver_ok,
            "mode": "offline_demo",
            "receipt_verified": ver_ok,
            "report": rep_dict,
        }
    if mode == "verify_receipt":
        ok, reason = verify_swarm_receipt(args.get("receipt") or {})
        return {"ok": ok, "valid": ok, "reason": reason}

    if mode not in ("validate_dag", "run_swarm"):
        return {
            "ok": False,
            "error": (
                f"Unknown mode {mode!r}. Expected 'offline_demo', 'validate_dag', "
                "'run_swarm', or 'verify_receipt'."
            ),
        }

    raw_tasks = args.get("tasks")
    if not isinstance(raw_tasks, Sequence) or isinstance(raw_tasks, (str, bytes)) or not raw_tasks:
        return {"ok": False, "error": "Field 'tasks' must be a non-empty array of task specs."}

    try:
        task_specs = [
            SwarmTaskSpec.from_dict(item, verifier_registry=verifier_registry)
            for item in raw_tasks
        ]
        if mode == "validate_dag":
            report = SwarmDAGValidator.validate(task_specs)
            return {"ok": bool(report.valid), "mode": "validate_dag", "validation": report.to_dict()}

        active_coord = coordinator
        if active_coord is None:
            eps = list(endpoints) if endpoints else build_default_workstation_endpoints("4x_v100_pool")
            active_coord = LocalSwarmCoordinator(
                endpoints=eps,
                max_workers=int(args.get("max_workers", DEFAULT_MAX_WORKERS)),
                wall_clock_budget_sec=args.get("wall_clock_budget_sec"),
                max_total_calls=args.get("max_total_calls"),
                raw_passthrough_mode=bool(args.get("raw_passthrough_mode", False)),
            )

        exec_report = active_coord.run(
            task_specs,
            max_workers=int(args["max_workers"]) if args.get("max_workers") is not None else None,
            wall_clock_budget_sec=(
                float(args["wall_clock_budget_sec"])
                if args.get("wall_clock_budget_sec") is not None
                else None
            ),
            max_total_calls=(
                int(args["max_total_calls"]) if args.get("max_total_calls") is not None else None
            ),
            headers=headers,
            raw_passthrough_mode=(
                bool(args["raw_passthrough_mode"])
                if args.get("raw_passthrough_mode") is not None
                else None
            ),
        )
        return {"ok": exec_report.status == "COMPLETED", "mode": "run_swarm", "report": exec_report.to_dict()}
    except SwarmValidationError as exc:
        err_payload: dict[str, Any] = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if isinstance(exc, DependencyCycleError):
            err_payload["cycle_nodes"] = list(exc.cycle_nodes)
            err_payload["cycle_path"] = list(exc.cycle_path)
        elif isinstance(exc, FileOwnershipConflictError):
            err_payload["conflicts"] = list(exc.conflicts)
        elif isinstance(exc, MissingDependencyError):
            err_payload["missing_edges"] = [list(e) for e in exc.missing_edges]
        return err_payload


# ---------------------------------------------------------------------------
# Offline Self-Contained CLI Demo & Command Interface
# ---------------------------------------------------------------------------


def run_offline_cli_demo(*, delay_sec: float = 0.08) -> dict[str, Any]:
    """Run a zero-network, deterministic diamond-DAG demo proving parallel fan-out,
    verifier-gated retry + Architect escalation, and SHA-256 receipt integrity.
    """

    def _jit_worker(req: WorkerRequest) -> str:
        time.sleep(delay_sec)
        if req.task_id == "w2_escalated":
            # Deliberately emit unverified draft on JIT so final retry escalates to Architect
            return json.dumps({"status": "draft_missing_proof", "worker": req.worker_id})
        return json.dumps(
            {
                "task_id": req.task_id,
                "role": req.role,
                "tier": req.tier,
                "worker_id": req.worker_id,
                "verified_marker": "PASS",
            }
        )

    def _architect_worker(req: WorkerRequest) -> str:
        time.sleep(delay_sec * 0.5)
        return json.dumps(
            {
                "task_id": req.task_id,
                "role": req.role,
                "tier": req.tier,
                "worker_id": req.worker_id,
                "escalated": req.escalated,
                "saw_prior_trace": len(req.prior_feedback) > 0,
                "verified_marker": "PASS",
                "upstream_count": len(req.upstream_outputs),
            }
        )

    endpoints = [
        SwarmWorkerEndpoint(
            worker_id=f"demo-v100-gpu{i}",
            tier=TaskTier.JIT_WORKER.value,
            model=f"inkling-2-mini-gpu{i}",
            callable_fn=_jit_worker,
        )
        for i in range(4)
    ] + [
        SwarmWorkerEndpoint(
            worker_id="demo-architect-frontier-moe",
            tier=TaskTier.ARCHITECT.value,
            model="frontier-moe-flash",
            callable_fn=_architect_worker,
        )
    ]

    verifier = build_verifier_from_spec(
        {"kind": "json_object", "required_keys": ["task_id", "verified_marker"]}
    )

    dag = [
        SwarmTaskSpec(
            task_id="root_plan",
            role="planner",
            prompt="Partition task into 4 disjoint file slices.",
            owned_paths=("plan/manifest.json",),
            target_tier="architect",
            verifier_fn=verifier,
        ),
        SwarmTaskSpec(
            task_id="w1_parser",
            role="coder",
            prompt="Implement parser module.",
            depends_on=("root_plan",),
            owned_paths=("src/parser.py",),
            target_tier="jit_worker",
            verifier_fn=verifier,
        ),
        SwarmTaskSpec(
            task_id="w2_escalated",
            role="coder",
            prompt="Implement tricky lock-free scheduler (triggers Architect escalation).",
            depends_on=("root_plan",),
            owned_paths=("src/scheduler.py",),
            target_tier="jit_worker",
            max_retries=2,
            verifier_fn=verifier,
        ),
        SwarmTaskSpec(
            task_id="w3_verifier",
            role="tester",
            prompt="Write deterministic verifier suite.",
            depends_on=("root_plan",),
            owned_paths=("tests/test_suite.py",),
            target_tier="jit_worker",
            verifier_fn=verifier,
        ),
        SwarmTaskSpec(
            task_id="w4_docs",
            role="writer",
            prompt="Draft operator playbook.",
            depends_on=("root_plan",),
            owned_paths=("docs/guide.md",),
            target_tier="jit_worker",
            verifier_fn=verifier,
        ),
        SwarmTaskSpec(
            task_id="synthesizer",
            role="architect_reviewer",
            prompt="Merge and verify all 4 branch artifacts.",
            depends_on=("w1_parser", "w2_escalated", "w3_verifier", "w4_docs"),
            owned_paths=("plan/manifest.json", "FINAL_REPORT.md"),
            target_tier="architect",
            verifier_fn=verifier,
        ),
    ]

    coord = LocalSwarmCoordinator(endpoints=endpoints, max_workers=4)
    report = coord.run(dag, swarm_id="demo-diamond-swarm")
    receipt_ok, receipt_msg = verify_swarm_receipt(report)
    return {
        "swarm_id": report.swarm_id,
        "status": report.status,
        "parallel_wall_sec": round(report.parallel_wall_sec, 4),
        "sum_task_sec": round(report.sum_task_sec, 4),
        "effective_concurrency_speedup": round(report.effective_concurrency_speedup, 3),
        "max_observed_concurrency": report.max_observed_concurrency,
        "total_worker_calls": report.total_worker_calls,
        "w2_escalated_to_architect": report.tasks["w2_escalated"].escalated_to_architect,
        "w2_final_tier": report.tasks["w2_escalated"].final_tier,
        "receipt_verified": receipt_ok,
        "receipt_verify_message": receipt_msg,
        "receipt_sha256": report.receipt["receipt_sha256"],
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ExoCore Multi-Agent Native Local Multi-Agent DAG Swarm Engine "
            "(ExoCore — Pure Python Stdlib)"
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline deterministic diamond-DAG swarm demo.")
    p_demo.add_argument("--delay-sec", type=float, default=0.08, help="Simulated worker latency.")

    p_val = sub.add_parser("validate", help="Statically validate a JSON DAG plan file.")
    p_val.add_argument("--plan", required=True, help="Path to JSON file containing {'tasks': [...]}.")

    p_run = sub.add_parser("run", help="Execute a JSON DAG plan against local OpenAI worker endpoints.")
    p_run.add_argument("--plan", required=True, help="Path to JSON file containing {'tasks': [...]}.")
    p_run.add_argument(
        "--preset",
        default="4x_v100_pool",
        choices=["triad_pool", "4x_v100_pool"],
        help="Local workstation endpoint preset.",
    )
    p_run.add_argument("--host", default="127.0.0.1", help="Local endpoint host (default 127.0.0.1).")
    p_run.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    p_run.add_argument("--wall-budget", type=float, default=None)
    p_run.add_argument("--call-budget", type=int, default=None)
    p_run.add_argument("--raw-passthrough-mode", action="store_true")
    p_run.add_argument("--out-receipt", default=None, help="Optional file path to write sealed receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Verify SHA-256 integrity of a swarm receipt JSON.")
    p_ver.add_argument("receipt_path", help="Path to sealed receipt JSON file.")

    sub.add_parser("schema", help="Print MULTI_AGENT_SWARM_TOOL_SCHEMA JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "schema":
        print(json.dumps(MULTI_AGENT_SWARM_TOOL_SCHEMA, indent=2))
        return 0

    if args.command == "demo":
        summary = run_offline_cli_demo(delay_sec=float(args.delay_sec))
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "COMPLETED" and summary["receipt_verified"] else 1

    if args.command == "validate":
        plan_data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        raw_tasks = plan_data["tasks"] if isinstance(plan_data, Mapping) else plan_data
        specs = [SwarmTaskSpec.from_dict(t) for t in raw_tasks]
        report = SwarmDAGValidator.validate(specs)
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "run":
        plan_data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        raw_tasks = plan_data["tasks"] if isinstance(plan_data, Mapping) else plan_data
        specs = [SwarmTaskSpec.from_dict(t) for t in raw_tasks]
        eps = build_default_workstation_endpoints(
            preset=args.preset,
            host=args.host,
            raw_passthrough_mode=bool(args.raw_passthrough_mode),
        )
        coord = LocalSwarmCoordinator(
            endpoints=eps,
            max_workers=int(args.max_workers),
            wall_clock_budget_sec=args.wall_budget,
            max_total_calls=args.call_budget,
            raw_passthrough_mode=bool(args.raw_passthrough_mode),
        )
        report = coord.run(specs)
        if args.out_receipt:
            Path(args.out_receipt).write_text(
                json.dumps(report.receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.status == "COMPLETED" else 1

    if args.command == "verify-receipt":
        doc = json.loads(Path(args.receipt_path).read_text(encoding="utf-8"))
        ok, msg = verify_swarm_receipt(doc)
        print(json.dumps({"valid": ok, "reason": msg}, indent=2))
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA = MULTI_AGENT_SWARM_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(MULTI_AGENT_SWARM_TOOL_SCHEMA))


_SWARM_ACTION_UNSET = object()
_SWARM_PARAMS_UNSET = object()


def dispatch(
    action: Any = _SWARM_ACTION_UNSET,
    params: Any = _SWARM_PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified ExoCore deterministic fail-closed dispatcher for Multi-Agent DAG Swarm Engine."""
    act = ""
    try:
        if action is _SWARM_ACTION_UNSET and params is _SWARM_PARAMS_UNSET:
            act = "offline_demo"
            p: dict[str, Any] = {}
        elif action is None or action is _SWARM_ACTION_UNSET:
            return {
                "ok": False,
                "engine": "multi_agent_swarm_engine",
                "error": "Missing or invalid 'mode'/'action' (got None).",
            }
        else:
            if isinstance(action, str):
                raw_s = action.strip()
                if not raw_s:
                    return {
                        "ok": False,
                        "engine": "multi_agent_swarm_engine",
                        "error": "Empty 'mode'/'action' string.",
                    }
                if raw_s.startswith("{") and params in (_SWARM_PARAMS_UNSET, None):
                    action = json.loads(raw_s)
                    if not isinstance(action, Mapping):
                        return {
                            "ok": False,
                            "engine": "multi_agent_swarm_engine",
                            "error": "JSON payload must decode to an object.",
                        }
            if isinstance(action, Mapping):
                payload = dict(action)
                raw_act = payload.get("mode") if "mode" in payload else payload.get("action")
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return {
                        "ok": False,
                        "engine": "multi_agent_swarm_engine",
                        "error": f"Missing or invalid 'mode'/'action': {raw_act!r}",
                    }
                act = raw_act.strip()
                if "params" in payload:
                    if not isinstance(payload["params"], Mapping):
                        return {
                            "ok": False,
                            "engine": "multi_agent_swarm_engine",
                            "error": "'params' must be a JSON object.",
                        }
                    p = dict(payload["params"])
                else:
                    p = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}
                if params not in (_SWARM_PARAMS_UNSET, None):
                    if not isinstance(params, Mapping):
                        return {
                            "ok": False,
                            "engine": "multi_agent_swarm_engine",
                            "error": "'params' must be a JSON object.",
                        }
                    p.update(dict(params))
            elif isinstance(action, str):
                act = action.strip()
                if params in (_SWARM_PARAMS_UNSET, None):
                    p = {}
                elif isinstance(params, Mapping):
                    p = dict(params)
                else:
                    return {
                        "ok": False,
                        "engine": "multi_agent_swarm_engine",
                        "error": "'params' must be a JSON object.",
                    }
            else:
                return {
                    "ok": False,
                    "engine": "multi_agent_swarm_engine",
                    "error": f"Unsupported action type: {type(action).__name__}",
                }

        if act == "offline_demo":
            rep = run_offline_cli_demo(delay_sec=float(p.get("delay_sec", 0.0)))
            rep_dict = rep.to_dict() if hasattr(rep, "to_dict") else dict(rep)
            ver_ok = bool(rep_dict.get("receipt_verified", False))
            out: dict[str, Any] = {
                "ok": ver_ok,
                "engine": "multi_agent_swarm_engine",
                "action": act,
                "receipt_verified": ver_ok,
                "report": rep_dict,
            }
        elif act == "validate_dag":
            tool_res = dispatch_multi_agent_swarm_tool_call({"mode": "validate_dag", **p})
            out = {
                **tool_res,
                "engine": "multi_agent_swarm_engine",
                "action": act,
            }
        elif act == "run_swarm":
            tool_res = dispatch_multi_agent_swarm_tool_call({"mode": "run_swarm", **p})
            out = {
                **tool_res,
                "engine": "multi_agent_swarm_engine",
                "action": act,
            }
        elif act == "verify_receipt":
            ver = verify_swarm_receipt(p.get("receipt", {}))
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", False))
            out = {"ok": ver_ok, "engine": "multi_agent_swarm_engine", "action": act, "verification": ver}
        else:
            out = {"ok": False, "engine": "multi_agent_swarm_engine", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "multi_agent_swarm_engine", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
