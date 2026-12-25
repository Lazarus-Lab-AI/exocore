#!/usr/bin/env python3
"""Wave-46B: Tool #125 / Super-Engine #79 — Zero-Re-Prefill Parallel Tool-DAG Executor,
Subprocess RLM Map-Reduce Context Offloader & Conformal Inkling-First Cascade Coordinator.

Production-grade deterministic orchestration engine eliminating 2-4 serial CPU LLM prefill
rounds, solving 3.5K-10M-char structured long-context CPU prefill stalls without benchmark
hardcoding or prompt mutation, and coordinating conformal Inkling-first speculative cascades
between Inkling-2-Mini (:18994) and Frontier-MoE (:18791).

Core Pillars:
  1. Compiled Multi-Tool Dependency DAG Planner & Parallel Executor (`CompiledToolDAGExecutor`):
     - Validates acyclicity via Kahn's topological sort with deterministic exact cycle witness.
     - Executes independent topological layers in parallel (`ThreadPoolExecutor(max_workers=4)`)
       with strict per-node wall-clock timeout caps and sibling error isolation.
     - Passes resolved upstream outputs (`$ref:<node_id>` / `$ref:<node_id>.<field>`) cleanly
       into dependent nodes along declared edges only.
     - Cross-checks numerical/logical consistency using `SheafHypergraphGluingEngine`
       (exact coboundary energy `E_{H,F}(x) = ||delta_H x||_2^2 = x^T L_{H,F} x` and
       multi-way culprit localization) using pure-NumPy orthogonal cellular sheaf projections.
     - Compiles a compact `<verified_tool_certificate>` (`<= 600` chars / `<= 150` tokens)
       with canonical SHA-256 provenance digest.
  2. Pure-Deterministic Subprocess Map-Reduce Long-Context Offloader
     (`extract_structured_rlm_context_digest`):
     - Generic, benchmark-agnostic structured payload analyzer (JSONL, CSV/TSV, key=value
       telemetry, ledger rows) with exact `Decimal` sums/min/max/mean, category/tag counts,
       grouped numeric aggregates, and rare high-entropy `[A-Z0-9_-]{8,}` needle detection.
     - Supports both fast chunked in-process map-reduce and isolated subprocess map-reduce
       (`shell=False`, zero temp files, stdin/stdout pipe, bit-for-bit identical output).
     - Emits a strictly factual `[VERIFIED RLM STRUCTURAL DIGEST]` (`<= 480` chars / `< 120`
       tokens) with exact SHA-256 of the untouched prompt.
     - Stays 100% silent (`triggered=False`) on short prompts (`< 3500` chars) and normal
       prose / casual chat (zero false triggers).
  3. Conformal Inkling-First Speculative Cascade Policy (`ConformalInklingCascadeCoordinator`):
     - `plan_conformal_cascade(...)` routes casual/guard to `inkling_fast_guard` (`0` tools,
       `0` DeepSeek calls), hard multi-file code/compiler to `jit_brief_then_deepseek`
       (`<= 120`-token Inkling brief capped at `30s` -> `:18791`), and STEM/math/formal/
       physics/bio/chem/distributed/control/RLM-offloaded tracks to
       `inkling_first_verify_else_escalate` (`:18994` capped at `75s` with 1-shot tool
       verification -> immediate accept on finite clean answer + Conformal-Gate `GREEN`, else
       escalate to `:18791` forwarding compact `<verified_tool_facts>`).
     - `inspect_candidate_for_escalation(...)` catches empty outputs, `<｜DSML｜` / `<|DSML|`
       raw tool markup leaks, unclosed `<think>`, missing/invalid `FINAL_ANSWER` / python /
       JSON / numeric formats, Conformal-Gate non-GREEN, and timeouts.
  4. Standard Fuzzer-Ready Standalone Oracle Interface & SHA-256 Self-Certification:
     - `dispatch_zero_reprefill_tool_dag` / `run_zero_reprefill_tool_dag_and_rlm_offloader`,
       OpenAI schema `ZERO_REPREFILL_TOOL_DAG_SCHEMA`, strict fail-closed validation,
       `allow_nan=False` finite JSON, Owner-Sovereign contract (`owner_sovereign_mode=True`,
       `hard_override_triggered=False`, `base_weight_mutation=0.0`), and `--certify` CLI.

Pure Python 3.13 Stdlib + NumPy ONLY.
ZERO `eval`/`exec`/`compile`/`pickle`/`marshal`/`yaml`/`__import__`, ZERO `shell=True`.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import hmac
import inspect
import io
import json
import math
import operator
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# Ensure sibling lab scripts are importable without mutating caller env.
_SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

_ExternalSheafEngine = None


# ---------------------------------------------------------------------------
# Module Metadata, Constants & Hard Safety Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "zero_reprefill_tool_dag_and_rlm_offloader"
TOOL_NUMBER = 125
ENGINE_NUMBER = 79
MODULE_NAME = "zero_reprefill_tool_dag_and_rlm_offloader"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-46B"
SCHEMA_VERSION = "exocore.zero_reprefill_tool_dag.v1"
RECEIPT_SCHEMA_VERSION = "exocore.zero_reprefill_tool_dag_cert.v1"
DEFAULT_CERT_REL_PATH = Path("audits") / "zero_reprefill_tool_dag_cert.json"

DEFAULT_INKLING_ENDPOINT = "http://127.0.0.1:18994"
DEFAULT_DEEPSEEK_ENDPOINT = "http://127.0.0.1:18791"
DEFAULT_SHEAF_SEED = 20264600

# Strict safety & resource caps (fail-closed)
MAX_JSON_ARG_BYTES = 11_000_000  # Allows up to 10M-char RLM payloads while bounding DoS
MAX_NON_RLM_JSON_BYTES = 524_288
MAX_PROMPT_CHARS_STANDARD = 65_536
MAX_PROMPT_CHARS_RLM = 10_500_000
MAX_STRING_FIELD_LEN = 32_768
MAX_NESTING_DEPTH = 24
MAX_TREE_NODES = 20_000
MAX_DAG_NODES = 64
MAX_DAG_WORKERS = 8
DEFAULT_DAG_WORKERS = 4
MIN_NODE_TIMEOUT_SEC = 0.01
MAX_NODE_TIMEOUT_SEC = 30.0
DEFAULT_NODE_TIMEOUT_SEC = 5.0
DEFAULT_CERT_MAX_CHARS = 600
DEFAULT_CERT_MAX_TOKENS = 150
DEFAULT_RLM_MIN_TRIGGER_CHARS = 3500
RLM_MIN_TRIGGER_CHARS = DEFAULT_RLM_MIN_TRIGGER_CHARS
DEFAULT_RLM_MAX_DIGEST_CHARS = 480
DEFAULT_RLM_CHUNK_CHARS = 65_536
MAX_RLM_FIELDS = 64
MAX_RLM_DISTINCT_TAGS_PER_FIELD = 256
MAX_RLM_GROUP_KEYS = 512
MAX_RLM_NEEDLE_TOKENS = 512
MAX_EXPR_CHARS = 512
MAX_EXPR_AST_NODES = 128
MAX_MATRIX_DIM = 32
MAX_STATS_VECTOR_LEN = 10_000
MAX_ERROR_CHARS = 512
GIANT_ESCALATION_MIN_RAM_GB = 24.0

VALID_ACTIONS: tuple[str, ...] = (
    "execute_dag",
    "plan_dag",
    "extract_rlm_digest",
    "plan_cascade",
    "inspect_candidate",
    "run_full_pipeline",
    "certify",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

VALID_HARDWARE_PROFILES: frozenset[str] = frozenset({
    "cpu_haswell_xeon",
    "v100_4x_broadwell",
    "apple_silicon_dev",
})

VALID_CONFORMAL_GATE_STATES: frozenset[str] = frozenset({"GREEN", "YELLOW", "RED"})

CASUAL_GUARD_TRACKS: frozenset[str] = frozenset({
    "chat_tool_sovereign_guard",
    "casual_chat",
    "tool_decline",
    "chitchat",
    "general_chat",
})

CASUAL_GUARD_KINDS: frozenset[str] = frozenset({
    "chat_guard",
    "tool_guard",
})

HARD_CODE_COMPILER_TRACKS: frozenset[str] = frozenset({
    "swe_multi_file",
    "swe_multifile_repair",
    "compiler_cuda_v100",
    "brutal_code_swe",
    "compiler_systems",
})

INKLING_FIRST_STEM_TRACKS: frozenset[str] = frozenset({
    "olympiad_math",
    "formal_proof_smt",
    "physics_fusion_pde",
    "bio_chem_materials",
    "distributed_secops_crypto",
    "control_robotics_quant",
    "long_context_rlm_evolve",
    "science_physics",
    "math_single_shot",
    "bio_medical",
    "distributed_systems",
    "evolutionary_optimization",
})

_NODE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_REF_TOKEN_RE = re.compile(r"^\$ref:([A-Za-z0-9_.-]{1,192})$")
_PAYLOAD_UNSET: Any = object()


class ZeroReprefillError(ValueError):
    """Fail-closed validation or execution error raised inside Tool #125 / Engine #79."""


class DAGCycleError(ZeroReprefillError):
    """Raised when a Tool-DAG specification contains a dependency cycle."""

    def __init__(self, cycle: Sequence[str], message: str | None = None) -> None:
        self.cycle: tuple[str, ...] = tuple(str(x) for x in cycle)
        msg = message or f"Dependency cycle detected: {' -> '.join(self.cycle)}"
        super().__init__(msg)


# ---------------------------------------------------------------------------
# Owner-Sovereign Contract & Strict Finite JSON Utilities
# ---------------------------------------------------------------------------

def owner_sovereign_contract() -> dict[str, Any]:
    """Return immutable Owner-Sovereign telemetry contract."""
    return {
        "owner_sovereign_mode": True,
        "hard_override_triggered": False,
        "hard_overrides_disabled": True,
        "base_weight_mutation": 0.0,
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _clip_error(msg: str) -> str:
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", str(msg)).strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[: MAX_ERROR_CHARS - 3] + "..."
    return clean


def _assert_bool(val: Any, field_name: str) -> bool:
    if not isinstance(val, bool):
        raise ZeroReprefillError(f"Field '{field_name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ZeroReprefillError(f"Field '{field_name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise ZeroReprefillError(f"Field '{field_name}' must be in [{lo}, {hi}], got {val}.")
    return int(val)


def _assert_finite_float_range(val: Any, lo: float, hi: float, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ZeroReprefillError(f"Field '{field_name}' must be a finite number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ZeroReprefillError(f"Field '{field_name}' must be finite, got {val!r}.")
    if fval < lo or fval > hi:
        raise ZeroReprefillError(f"Field '{field_name}' must be in [{lo}, {hi}], got {fval}.")
    return 0.0 if fval == 0.0 else fval


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_NESTING_DEPTH,
    max_nodes: int = MAX_TREE_NODES,
    max_str_len: int = MAX_STRING_FIELD_LEN,
    large_str_keys: frozenset[str] = frozenset({"prompt"}),
    max_large_str_len: int = MAX_PROMPT_CHARS_RLM,
) -> None:
    """Iterative (non-recursive) validator rejecting deep nesting, huge trees, and NaN/Inf."""
    stack: list[tuple[Any, int, str]] = [(obj, 0, "$")]
    seen_nodes = 0
    while stack:
        cur, depth, cur_key = stack.pop()
        seen_nodes += 1
        if seen_nodes > max_nodes:
            raise ZeroReprefillError(f"Input exceeds MAX_TREE_NODES ({max_nodes}).")
        if depth > max_depth:
            raise ZeroReprefillError(f"Input nesting exceeds MAX_NESTING_DEPTH ({max_depth}).")
        if cur is None or isinstance(cur, (bool, int)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ZeroReprefillError(f"Non-finite float {cur!r} is forbidden at '{cur_key}'.")
            continue
        if isinstance(cur, str):
            limit = max_large_str_len if cur_key in large_str_keys else max_str_len
            if len(cur) > limit:
                raise ZeroReprefillError(f"String field '{cur_key}' exceeds max length ({limit}).")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > max_nodes:
                raise ZeroReprefillError(f"Mapping at '{cur_key}' exceeds node cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ZeroReprefillError(f"Mapping key at '{cur_key}' must be str, got {type(k).__name__}.")
                if len(k) > 256:
                    raise ZeroReprefillError(f"Mapping key exceeds 256 chars at '{cur_key}'.")
                stack.append((v, depth + 1, k))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > max_nodes:
                raise ZeroReprefillError(f"Sequence at '{cur_key}' exceeds node cap.")
            for item in cur:
                stack.append((item, depth + 1, cur_key))
            continue
        raise ZeroReprefillError(f"Unsupported input type {type(cur).__name__} at '{cur_key}'.")


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = set(mapping.keys()) - allowed
    if extra:
        raise ZeroReprefillError(f"Unknown keys for '{context}': {sorted(extra)}")


def _sanitize_for_strict_json(obj: Any, *, _depth: int = 0) -> Any:
    """Recursively convert structures into strict RFC-8259 finite JSON primitives."""
    if _depth > MAX_NESTING_DEPTH + 4:
        raise ZeroReprefillError("Output nesting depth exceeded during JSON sanitization.")
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ZeroReprefillError(f"Non-finite float encountered in output: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ZeroReprefillError(f"Non-finite Decimal encountered in output: {obj!r}")
        if obj == obj.to_integral_value():
            return int(obj)
        fval = float(obj)
        if not math.isfinite(fval):
            return str(obj)
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else int(obj.numerator)
    if isinstance(obj, np.generic):
        return _sanitize_for_strict_json(obj.item(), _depth=_depth + 1)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), _depth=_depth + 1)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v, _depth=_depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_sanitize_for_strict_json(v, _depth=_depth + 1) for v in obj)
    return str(obj)


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_safe_audits_out_path(raw_out: Any) -> Path | None:
    """Strictly confine any file output path inside `LAB_ROOT / 'audits'` (fail-closed)."""
    if raw_out is None or raw_out == "":
        return None
    if not isinstance(raw_out, (str, Path)):
        raise ZeroReprefillError("Field 'out_path' must be a string path inside audits/.")
    s = str(raw_out).strip()
    if not s or "\x00" in s or ".." in Path(s).parts:
        raise ZeroReprefillError(f"Unsafe 'out_path' rejected: {s!r}")
    audits_root = (LAB_ROOT / "audits").resolve()
    cand = Path(s)
    if not cand.is_absolute():
        cand = (LAB_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    try:
        cand.relative_to(audits_root)
    except ValueError as exc:
        raise ZeroReprefillError(f"Path traversal blocked: 'out_path' must stay inside {audits_root}.") from exc
    if cand.suffix.lower() != ".json":
        raise ZeroReprefillError("Certification output file must have a '.json' extension.")
    return cand


def _error_response(
    error_msg: str,
    *,
    action: str = "",
    error_code: str = "VALIDATION_ERROR",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "action": str(action),
        "error_code": str(error_code),
        "error": _clip_error(error_msg),
        "owner_sovereign": owner_sovereign_contract(),
    }
    if extra:
        for k, v in extra.items():
            if k not in resp:
                resp[k] = v
    clean = _sanitize_for_strict_json(resp)
    json.dumps(clean, allow_nan=False)
    return clean


# ---------------------------------------------------------------------------
# Standalone Pure-NumPy Sheaf Hypergraph Engine (Exact O(d) Coboundary)
# ---------------------------------------------------------------------------

def _random_orthogonal_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, dim)))
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return np.ascontiguousarray(q * signs[None, :], dtype=np.float64)


class SheafHypergraphGluingEngine:
    """Exact cellular sheaf hypergraph coboundary engine matching SheafHypergraphGluingEngine."""

    def __init__(
        self,
        *,
        clusters: Sequence[str],
        hyperedges: Sequence[tuple[str, Sequence[str]]],
        stalk_dim: int = 4,
        seed: int = DEFAULT_SHEAF_SEED,
    ) -> None:
        self.clusters = tuple(str(c) for c in clusters)
        self.cluster_to_idx = {c: i for i, c in enumerate(self.clusters)}
        self.stalk_dim = int(stalk_dim)
        self.total_v_dim = len(self.clusters) * self.stalk_dim
        self.hyperedges = tuple((str(n), tuple(str(m) for m in ms)) for n, ms in hyperedges)
        rng = np.random.default_rng(int(seed))
        self.vertex_frames = {c: _random_orthogonal_matrix(self.stalk_dim, rng) for c in self.clusters}
        self.hyperedge_frames = [_random_orthogonal_matrix(self.stalk_dim, rng) for _ in self.hyperedges]
        self.restriction_maps: list[dict[str, np.ndarray]] = []
        total_flags = sum(len(ms) for _n, ms in self.hyperedges)
        delta = np.zeros((total_flags * self.stalk_dim, self.total_v_dim), dtype=np.float64)
        row_cursor = 0
        for e_idx, (_name, members) in enumerate(self.hyperedges):
            r_e = self.hyperedge_frames[e_idx]
            inv_k = 1.0 / float(len(members))
            f_map = {v: np.ascontiguousarray(r_e @ self.vertex_frames[v].T, dtype=np.float64) for v in members}
            self.restriction_maps.append(f_map)
            for v in members:
                r0, r1 = row_cursor, row_cursor + self.stalk_dim
                for u in members:
                    ui = self.cluster_to_idx[u]
                    c0, c1 = ui * self.stalk_dim, (ui + 1) * self.stalk_dim
                    coeff = (1.0 - inv_k) if u == v else (-inv_k)
                    delta[r0:r1, c0:c1] = coeff * f_map[u]
                row_cursor = r1
        self.delta = np.ascontiguousarray(delta, dtype=np.float64)
        self.laplacian = np.ascontiguousarray(0.5 * (self.delta.T @ self.delta + (self.delta.T @ self.delta).T), dtype=np.float64)

    def encode_semantic_stalks(self, semantic_by_cluster: Mapping[str, Sequence[float] | np.ndarray]) -> np.ndarray:
        x = np.zeros((self.total_v_dim,), dtype=np.float64)
        for idx, cname in enumerate(self.clusters):
            vec = np.asarray(semantic_by_cluster[cname], dtype=np.float64).reshape((self.stalk_dim,))
            x[idx * self.stalk_dim : (idx + 1) * self.stalk_dim] = self.vertex_frames[cname] @ vec
        return x

    def sheaf_energy(self, x: np.ndarray) -> tuple[float, float]:
        dx = self.delta @ x
        return float(np.dot(dx, dx)), float(x @ (self.laplacian @ x))

    def bidirectional_cluster_hyperedge_pass(self, x: np.ndarray) -> dict[str, Any]:
        d = self.stalk_dim
        total_direct = 0.0
        details: list[dict[str, Any]] = []
        for e_idx, (e_name, members) in enumerate(self.hyperedges):
            f_map = self.restriction_maps[e_idx]
            projected = {
                v: f_map[v] @ x[self.cluster_to_idx[v] * d : (self.cluster_to_idx[v] + 1) * d]
                for v in members
            }
            z_bar = np.mean(np.stack(list(projected.values()), axis=0), axis=0)
            per_member: dict[str, float] = {}
            e_energy = 0.0
            for v in members:
                res = projected[v] - z_bar
                sq = float(np.dot(res, res))
                per_member[v] = sq
                e_energy += sq
            total_direct += e_energy
            ranked = sorted(per_member.items(), key=lambda kv: (-kv[1], kv[0]))
            culprit, c_val = ranked[0]
            runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
            contrast = float(c_val / runner_up) if runner_up > 1e-18 else (999999.0 if c_val > 1e-18 else 1.0)
            details.append({
                "hyperedge_index": e_idx,
                "hyperedge": e_name,
                "cardinality": len(members),
                "is_multiway": bool(len(members) >= 3),
                "members": list(members),
                "hyperedge_energy": round(e_energy, 8),
                "culprit_node": culprit if e_energy > 1e-12 else None,
                "culprit_residual_sq": round(c_val, 8),
                "culprit_contrast_ratio": round(contrast, 6) if math.isfinite(contrast) else 999999.0,
                "per_node_residual_sq": {k: round(v, 8) for k, v in per_member.items()},
            })
        return {"direct_energy": total_direct, "hyperedges": details}


# ---------------------------------------------------------------------------
# Safe Pure-AST Math Evaluator & Built-in Deterministic DAG Tools (ZERO eval!)
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _safe_factorial(x: float) -> float:
    if not math.isfinite(x) or x < 0 or x != int(x) or x > 100:
        raise ZeroReprefillError("factorial argument must be an integer in [0, 100].")
    return float(math.factorial(int(x)))


def _safe_gcd(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)) or a != int(a) or b != int(b):
        raise ZeroReprefillError("gcd arguments must be finite integers.")
    return float(math.gcd(int(a), int(b)))


def _safe_comb(n: float, k: float) -> float:
    if not (math.isfinite(n) and math.isfinite(k)) or n != int(n) or k != int(k) or n < 0 or k < 0 or n > 200:
        raise ZeroReprefillError("comb arguments must be integers with 0 <= k, n <= 200.")
    return float(math.comb(int(n), int(k)))


_SAFE_MATH_FUNCS: dict[str, tuple[int, Callable[..., float]]] = {
    "abs": (1, lambda x: abs(x)),
    "sqrt": (1, math.sqrt),
    "sin": (1, math.sin),
    "cos": (1, math.cos),
    "tan": (1, math.tan),
    "exp": (1, lambda x: math.exp(x) if x <= 300.0 else (_ for _ in ()).throw(ZeroReprefillError("exp overflow"))),
    "log": (1, math.log),
    "log10": (1, math.log10),
    "log2": (1, math.log2),
    "floor": (1, lambda x: float(math.floor(x))),
    "ceil": (1, lambda x: float(math.ceil(x))),
    "round": (1, lambda x: float(round(x))),
    "factorial": (1, _safe_factorial),
    "gcd": (2, _safe_gcd),
    "comb": (2, _safe_comb),
    "min": (2, min),
    "max": (2, max),
}

_FORBIDDEN_EXPR_SUBSTRINGS: tuple[str, ...] = (
    "__import__",
    "__builtins__",
    "__subclasses__",
    "__class__",
    "__mro__",
    "os.system",
    "os.popen",
    "subprocess",
    "open(",
    "eval(",
    "exec(",
    "compile(",
)


def safe_eval_math_expression(expr: str, variables: Mapping[str, float] | None = None) -> float:
    """Strictly AST-whitelisted finite math evaluator (ZERO eval/exec/compile)."""
    if not isinstance(expr, str):
        raise ZeroReprefillError("Expression must be a string.")
    text = expr.strip()
    if not text or len(text) > MAX_EXPR_CHARS:
        raise ZeroReprefillError(f"Expression length must be in [1, {MAX_EXPR_CHARS}].")
    lowered = text.lower()
    for bad in _FORBIDDEN_EXPR_SUBSTRINGS:
        if bad in lowered:
            raise ZeroReprefillError(f"Forbidden token in expression: {bad!r}")

    env: dict[str, float] = dict(_SAFE_MATH_CONSTANTS)
    if variables is not None:
        if not isinstance(variables, Mapping):
            raise ZeroReprefillError("Variables must be a mapping.")
        for k, v in variables.items():
            if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$", k):
                raise ZeroReprefillError(f"Invalid variable name {k!r}.")
            if k.startswith("__"):
                raise ZeroReprefillError(f"Dunder variable name {k!r} is forbidden.")
            env[k] = _assert_finite_float_range(v, -1e100, 1e100, f"variables.{k}")

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ZeroReprefillError(f"Invalid math expression syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_EXPR_AST_NODES:
        raise ZeroReprefillError(f"Expression AST exceeds cap ({MAX_EXPR_AST_NODES} nodes).")

    def _visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ZeroReprefillError("Only finite numeric literals are allowed.")
            val = float(node.value)
            if not math.isfinite(val):
                raise ZeroReprefillError("Non-finite constant in expression.")
            return val
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ZeroReprefillError(f"Unknown identifier in expression: {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_UNARYOPS.get(type(node.op))
            if op_fn is None:
                raise ZeroReprefillError(f"Unsupported unary operator: {type(node.op).__name__}")
            val = op_fn(_visit(node.operand))
            if not math.isfinite(val):
                raise ZeroReprefillError("Non-finite result from unary op.")
            return val
        if isinstance(node, ast.BinOp):
            left = _visit(node.left)
            right = _visit(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 256.0:
                    raise ZeroReprefillError("Exponent magnitude exceeds safety cap (256).")
                if abs(left) > 1e12 and right > 8.0:
                    raise ZeroReprefillError("Power base/exponent exceeds safety cap.")
                val = float(left ** right)
            else:
                op_fn = _SAFE_BINOPS.get(type(node.op))
                if op_fn is None:
                    raise ZeroReprefillError(f"Unsupported binary operator: {type(node.op).__name__}")
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
                    raise ZeroReprefillError("Division or modulo by zero.")
                val = float(op_fn(left, right))
            if not math.isfinite(val):
                raise ZeroReprefillError("Non-finite result from binary op.")
            return val
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ZeroReprefillError("Only direct whitelisted math function calls without kwargs are allowed.")
            spec = _SAFE_MATH_FUNCS.get(node.func.id)
            if spec is None:
                raise ZeroReprefillError(f"Function '{node.func.id}' is not whitelisted.")
            arity, fn = spec
            if len(node.args) != arity:
                raise ZeroReprefillError(f"Function '{node.func.id}' expects {arity} args, got {len(node.args)}.")
            args = [_visit(a) for a in node.args]
            try:
                val = float(fn(*args))
            except (ValueError, OverflowError, ZeroDivisionError) as exc:
                raise ZeroReprefillError(f"Math domain error in '{node.func.id}': {exc}") from exc
            if not math.isfinite(val):
                raise ZeroReprefillError(f"Non-finite output from '{node.func.id}'.")
            return val
        raise ZeroReprefillError(f"Disallowed AST node in expression: {type(node).__name__}")

    result = _visit(tree)
    if not math.isfinite(result):
        raise ZeroReprefillError("Non-finite expression output.")
    return 0.0 if result == 0.0 else result


def _builtin_math_expr_eval(payload: dict[str, Any], _upstream: dict[str, Any]) -> dict[str, Any]:
    expr = payload.get("expression", payload.get("expr"))
    variables = payload.get("variables")
    val = safe_eval_math_expression(expr, variables=variables)
    exact_int = int(val) if val.is_integer() and abs(val) < 1e15 else None
    return {
        "ok": True,
        "value": exact_int if exact_int is not None else round(val, 12),
        "float_value": val,
        "expression": str(expr).strip(),
    }


def _builtin_linear_algebra_solve(payload: dict[str, Any], _upstream: dict[str, Any]) -> dict[str, Any]:
    raw_a = payload.get("A")
    raw_b = payload.get("b")
    if not isinstance(raw_a, list) or not raw_a or len(raw_a) > MAX_MATRIX_DIM:
        raise ZeroReprefillError(f"'A' must be a non-empty square matrix (dim <= {MAX_MATRIX_DIM}).")
    n = len(raw_a)
    mat_rows: list[list[float]] = []
    for row in raw_a:
        if not isinstance(row, list) or len(row) != n:
            raise ZeroReprefillError("'A' must be a square 2D numeric matrix.")
        mat_rows.append([_assert_finite_float_range(v, -1e100, 1e100, "A") for v in row])
    a_mat = np.asarray(mat_rows, dtype=np.float64)
    det = float(np.linalg.det(a_mat))
    cond = float(np.linalg.cond(a_mat))
    if not math.isfinite(det) or abs(det) < 1e-14 or not math.isfinite(cond):
        raise ZeroReprefillError("Matrix 'A' is singular or ill-conditioned.")
    out: dict[str, Any] = {"ok": True, "dim": n, "determinant": round(det, 10), "cond": round(cond, 8)}
    if raw_b is not None:
        if not isinstance(raw_b, list) or len(raw_b) != n:
            raise ZeroReprefillError(f"'b' must be a vector of length {n}.")
        b_vec = np.asarray([_assert_finite_float_range(v, -1e100, 1e100, "b") for v in raw_b], dtype=np.float64)
        x_vec = np.linalg.solve(a_mat, b_vec)
        if not np.all(np.isfinite(x_vec)):
            raise ZeroReprefillError("Linear solve produced non-finite solution.")
        residual = float(np.linalg.norm(a_mat @ x_vec - b_vec))
        out["solution"] = [round(float(v), 10) for v in x_vec]
        out["value"] = round(float(np.sum(x_vec)), 10)
        out["residual_l2"] = round(residual, 12)
    else:
        out["value"] = round(det, 10)
    return out


def _builtin_numeric_stats(payload: dict[str, Any], _upstream: dict[str, Any]) -> dict[str, Any]:
    raw_vals = payload.get("values")
    if not isinstance(raw_vals, list) or not raw_vals or len(raw_vals) > MAX_STATS_VECTOR_LEN:
        raise ZeroReprefillError(f"'values' must be a non-empty list of <= {MAX_STATS_VECTOR_LEN} numbers.")
    arr = np.asarray(
        [_assert_finite_float_range(v, -1e100, 1e100, "values") for v in raw_vals],
        dtype=np.float64,
    )
    total = float(math.fsum(arr.tolist()))
    mean = float(total / len(arr))
    return {
        "ok": True,
        "count": int(len(arr)),
        "sum": round(total, 10),
        "mean": round(mean, 10),
        "median": round(float(np.median(arr)), 10),
        "min": round(float(np.min(arr)), 10),
        "max": round(float(np.max(arr)), 10),
        "std": round(float(np.std(arr)), 10),
        "value": round(total, 10),
    }


def _builtin_modular_arithmetic(payload: dict[str, Any], _upstream: dict[str, Any]) -> dict[str, Any]:
    op = str(payload.get("op", "crt")).strip().lower()
    if op == "powmod":
        base = _assert_int_range(payload.get("base"), -10**18, 10**18, "base")
        exp = _assert_int_range(payload.get("exp"), 0, 10**18, "exp")
        mod = _assert_int_range(payload.get("mod"), 1, 10**18, "mod")
        val = pow(base, exp, mod)
        return {"ok": True, "op": "powmod", "value": int(val), "mod": int(mod)}
    if op == "crt":
        congruences = payload.get("congruences")
        if not isinstance(congruences, list) or not congruences or len(congruences) > 32:
            raise ZeroReprefillError("'congruences' must be a list of 1..32 [remainder, modulus] pairs.")
        x = 0
        m_cur = 1
        for pair in congruences:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ZeroReprefillError("Each congruence must be [remainder, modulus].")
            r_i = _assert_int_range(pair[0], -10**12, 10**12, "remainder")
            m_i = _assert_int_range(pair[1], 1, 10**12, "modulus")
            g = math.gcd(m_cur, m_i)
            if (r_i - x) % g != 0:
                raise ZeroReprefillError("Inconsistent CRT congruence system (no solution).")
            lcm = (m_cur // g) * m_i
            if lcm > 10**30:
                raise ZeroReprefillError("CRT modulus product exceeds safety cap.")
            inv = pow(m_cur // g, -1, m_i // g)
            k = ((r_i - x) // g * inv) % (m_i // g)
            x = (x + m_cur * k) % lcm
            m_cur = lcm
        return {"ok": True, "op": "crt", "value": int(x), "modulus": int(m_cur)}
    raise ZeroReprefillError(f"Unknown modular_arithmetic op: {op!r}")


def _builtin_cross_check_verify(payload: dict[str, Any], upstream: dict[str, Any]) -> dict[str, Any]:
    rel_tol = _assert_finite_float_range(payload.get("rel_tol", 1e-6), 0.0, 1.0, "rel_tol")
    abs_tol = _assert_finite_float_range(payload.get("abs_tol", 1e-9), 0.0, 1e6, "abs_tol")
    values: list[Any] = []
    if isinstance(payload.get("values"), list):
        values = list(payload["values"])
    else:
        for dep_id in sorted(upstream.keys()):
            dep_out = upstream[dep_id]
            if isinstance(dep_out, Mapping) and "value" in dep_out:
                values.append(dep_out["value"])
            else:
                values.append(dep_out)
    if not values:
        raise ZeroReprefillError("cross_check_verify requires at least 1 value or upstream dependency.")
    numeric_vals: list[float] = []
    all_num = True
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            all_num = False
            break
        fv = float(v)
        if not math.isfinite(fv):
            raise ZeroReprefillError("Non-finite value in cross_check_verify.")
        numeric_vals.append(fv)
    if all_num:
        ref = numeric_vals[0]
        max_abs = max(abs(v - ref) for v in numeric_vals)
        denom = max(abs(ref), 1.0)
        max_rel = max_abs / denom
        agreed = all(math.isclose(v, ref, rel_tol=rel_tol, abs_tol=abs_tol) for v in numeric_vals)
        consensus = int(ref) if agreed and ref.is_integer() and abs(ref) < 1e15 else round(float(np.median(numeric_vals)), 10)
        return {
            "ok": True,
            "agreed": bool(agreed),
            "count": len(numeric_vals),
            "max_abs_diff": round(max_abs, 12),
            "max_rel_diff": round(max_rel, 12),
            "value": consensus,
        }
    canon = [_strict_dumps(v) for v in values]
    agreed = len(set(canon)) == 1
    return {
        "ok": True,
        "agreed": bool(agreed),
        "count": len(values),
        "value": values[0] if agreed else None,
    }


def _builtin_structured_extract(payload: dict[str, Any], _upstream: dict[str, Any]) -> dict[str, Any]:
    text = payload.get("prompt", payload.get("text", ""))
    if not isinstance(text, str):
        raise ZeroReprefillError("structured_extract requires string 'prompt' or 'text'.")
    max_chars = _assert_int_range(payload.get("max_digest_chars", DEFAULT_RLM_MAX_DIGEST_CHARS), 120, 2000, "max_digest_chars")
    min_chars = _assert_int_range(payload.get("min_trigger_chars", DEFAULT_RLM_MIN_TRIGGER_CHARS), 0, 1_000_000, "min_trigger_chars")
    res = extract_structured_rlm_context_digest(text, max_digest_chars=max_chars, min_trigger_chars=min_chars)
    return {
        "ok": True,
        "triggered": res["triggered"],
        "detected_format": res["detected_format"],
        "prompt_sha256": res["prompt_sha256"],
        "value": res["digest_text"] if res["triggered"] else "silent",
        "digest": res,
    }


def _builtin_compose_facts(payload: dict[str, Any], upstream: dict[str, Any]) -> dict[str, Any]:
    label = str(payload.get("label", "summary")).strip() or "summary"
    facts: dict[str, Any] = {}
    for dep_id in sorted(upstream.keys()):
        dep_out = upstream[dep_id]
        if isinstance(dep_out, Mapping) and "value" in dep_out:
            facts[dep_id] = dep_out["value"]
        else:
            facts[dep_id] = dep_out
    if isinstance(payload.get("extra_facts"), Mapping):
        for k, v in payload["extra_facts"].items():
            facts[str(k)] = v
    return {"ok": True, "label": label, "facts": facts, "value": facts}


def _builtin_json_schema_check(payload: dict[str, Any], _upstream: dict[str, Any]) -> dict[str, Any]:
    data = payload.get("data")
    required = payload.get("required_keys", [])
    if not isinstance(data, Mapping):
        return {"ok": True, "valid": False, "missing_keys": list(required) if isinstance(required, list) else [], "value": False}
    if not isinstance(required, list):
        raise ZeroReprefillError("'required_keys' must be a list of strings.")
    missing = [str(k) for k in required if str(k) not in data]
    valid = len(missing) == 0
    return {"ok": True, "valid": valid, "missing_keys": missing, "value": valid}


BUILTIN_DAG_TOOLS: dict[str, Callable[[dict[str, Any], dict[str, Any]], Any]] = {
    "math_expr_eval": _builtin_math_expr_eval,
    "linear_algebra_solve": _builtin_linear_algebra_solve,
    "numeric_stats": _builtin_numeric_stats,
    "modular_arithmetic": _builtin_modular_arithmetic,
    "cross_check_verify": _builtin_cross_check_verify,
    "structured_extract": _builtin_structured_extract,
    "compose_facts": _builtin_compose_facts,
    "json_schema_check": _builtin_json_schema_check,
}


# ---------------------------------------------------------------------------
# Pillar 1: Compiled Multi-Tool Dependency DAG Planner & Parallel Executor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolDAGNode:
    """Declarative node inside a compiled zero-re-prefill tool dependency DAG."""

    node_id: str
    tool_name: str
    payload: dict[str, Any] = field(default_factory=dict)
    deps: tuple[str, ...] = ()
    timeout_sec: float = DEFAULT_NODE_TIMEOUT_SEC
    consistency_group: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ToolDAGNode":
        if not isinstance(raw, Mapping):
            raise ZeroReprefillError("Each DAG node must be a mapping/object.")
        allowed = frozenset({"node_id", "tool_name", "payload", "deps", "timeout_sec", "consistency_group"})
        _reject_unknown_keys(raw, allowed, "dag_node")
        raw_id = raw.get("node_id")
        if not isinstance(raw_id, str) or not _NODE_ID_RE.match(raw_id.strip()):
            raise ZeroReprefillError(f"Invalid DAG node_id {raw_id!r}; must match ^[A-Za-z0-9_.-]{{1,64}}$.")
        raw_tool = raw.get("tool_name")
        if not isinstance(raw_tool, str) or not _NODE_ID_RE.match(raw_tool.strip()):
            raise ZeroReprefillError(f"Invalid DAG tool_name {raw_tool!r}.")
        raw_payload = raw.get("payload", {})
        if not isinstance(raw_payload, Mapping):
            raise ZeroReprefillError(f"Node '{raw_id}' payload must be an object/dict.")
        raw_deps = raw.get("deps", ())
        if isinstance(raw_deps, str) or not isinstance(raw_deps, (list, tuple)):
            raise ZeroReprefillError(f"Node '{raw_id}' deps must be a list/tuple of node_id strings.")
        deps_clean: list[str] = []
        seen_deps: set[str] = set()
        for d in raw_deps:
            if not isinstance(d, str) or not _NODE_ID_RE.match(d.strip()):
                raise ZeroReprefillError(f"Node '{raw_id}' has invalid dependency id {d!r}.")
            ds = d.strip()
            if ds not in seen_deps:
                seen_deps.add(ds)
                deps_clean.append(ds)
        timeout = _assert_finite_float_range(
            raw.get("timeout_sec", DEFAULT_NODE_TIMEOUT_SEC),
            MIN_NODE_TIMEOUT_SEC,
            MAX_NODE_TIMEOUT_SEC,
            f"node[{raw_id}].timeout_sec",
        )
        raw_grp = raw.get("consistency_group", "")
        if not isinstance(raw_grp, str) or len(raw_grp) > 64:
            raise ZeroReprefillError(f"Node '{raw_id}' consistency_group must be a string <= 64 chars.")
        return cls(
            node_id=raw_id.strip(),
            tool_name=raw_tool.strip(),
            payload=copy.deepcopy(dict(raw_payload)),
            deps=tuple(deps_clean),
            timeout_sec=timeout,
            consistency_group=raw_grp.strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "tool_name": self.tool_name,
            "payload": copy.deepcopy(self.payload),
            "deps": list(self.deps),
            "timeout_sec": self.timeout_sec,
            "consistency_group": self.consistency_group,
        }


def _extract_exact_cycle_witness(
    node_ids: Sequence[str],
    deps_by_id: Mapping[str, Sequence[str]],
) -> list[str]:
    """Deterministically extract a closed directed dependency cycle [v0, v1, ..., v0]."""
    # Edges go dependency -> dependent: u -> v means v depends on u.
    # A cycle in dependency edges corresponds to a cycle in dep pointers too.
    # For intuitive reporting, follow dep edges v -> u (v depends on u) and reverse,
    # OR build forward adjacency u -> v on remaining nodes and DFS iteratively.
    remaining = set(node_ids)
    adj: dict[str, list[str]] = {n: [] for n in sorted(remaining)}
    for v in sorted(remaining):
        for u in sorted(deps_by_id.get(v, ())):
            if u == v:
                return [v, v]
            if u in remaining:
                adj[u].append(v)

    # 0 = unvisited, 1 = on stack, 2 = done
    state: dict[str, int] = {n: 0 for n in remaining}
    parent: dict[str, str | None] = {}
    for start in sorted(remaining):
        if state[start] != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        state[start] = 1
        parent[start] = None
        while stack:
            cur, idx = stack[-1]
            nbrs = adj[cur]
            if idx < len(nbrs):
                stack[-1] = (cur, idx + 1)
                nxt = nbrs[idx]
                if state[nxt] == 0:
                    state[nxt] = 1
                    parent[nxt] = cur
                    stack.append((nxt, 0))
                elif state[nxt] == 1:
                    # Reconstruct closed cycle nxt -> ... -> cur -> nxt
                    path = [cur]
                    p = parent.get(cur)
                    while p is not None and p != nxt:
                        path.append(p)
                        p = parent.get(p)
                    path.append(nxt)
                    path.reverse()
                    path.append(nxt)
                    return path
            else:
                state[cur] = 2
                stack.pop()
    return sorted(remaining) + [sorted(remaining)[0]] if remaining else []


def _resolve_upstream_refs(obj: Any, allowed_upstream: Mapping[str, Any], *, _depth: int = 0) -> Any:
    """Resolve declarative `$ref:<dep_id>` or `$ref:<dep_id>.<field.path>` tokens safely."""
    if _depth > MAX_NESTING_DEPTH:
        raise ZeroReprefillError("Reference resolution nesting exceeded.")
    if isinstance(obj, str):
        m = _REF_TOKEN_RE.match(obj.strip())
        if not m:
            return obj
        ref_body = m.group(1)
        if ref_body in allowed_upstream:
            dep_id, dotted = ref_body, None
        else:
            dep_id = None
            dotted = None
            for cand in sorted(allowed_upstream.keys(), key=len, reverse=True):
                if ref_body.startswith(cand + "."):
                    dep_id = cand
                    dotted = ref_body[len(cand) + 1 :]
                    break
            if dep_id is None:
                raise ZeroReprefillError(f"Reference '{obj}' points to undeclared or unavailable dependency.")
        val = allowed_upstream[dep_id]
        if dotted:
            for part in dotted.split("."):
                if isinstance(val, Mapping) and part in val:
                    val = val[part]
                elif isinstance(val, list) and part.isdigit() and int(part) < len(val):
                    val = val[int(part)]
                else:
                    raise ZeroReprefillError(f"Reference path '{obj}' missing key '{part}'.")
        return copy.deepcopy(val)
    if isinstance(obj, Mapping):
        return {k: _resolve_upstream_refs(v, allowed_upstream, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_upstream_refs(v, allowed_upstream, _depth=_depth + 1) for v in obj]
    return obj


def _extract_primary_answer(result: Any) -> Any:
    if isinstance(result, Mapping):
        for key in ("value", "answer", "solution", "result", "valid", "agreed"):
            if key in result and result[key] is not None:
                return result[key]
    return result


def _compact_fact_value(val: Any, max_len: int = 44) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        s = str(val)
    elif isinstance(val, float):
        s = f"{val:.6g}"
    elif isinstance(val, str):
        s = re.sub(r"\s+", " ", val).strip()
    else:
        s = _strict_dumps(val)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _stable_unit_hash(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    iv = int.from_bytes(digest[:8], "big")
    return (iv / float(2**64 - 1)) * 2.0 - 1.0


class CompiledToolDAGExecutor:
    """Zero-re-prefill compiled multi-tool dependency DAG planner, parallel executor,
    sheaf consistency auditor, and compact `<verified_tool_certificate>` compiler."""

    def __init__(
        self,
        *,
        tool_registry: Mapping[str, Callable[..., Any]] | None = None,
        max_workers: int = DEFAULT_DAG_WORKERS,
        default_timeout_sec: float = DEFAULT_NODE_TIMEOUT_SEC,
        sheaf_seed: int = DEFAULT_SHEAF_SEED,
    ) -> None:
        self.max_workers = _assert_int_range(max_workers, 1, MAX_DAG_WORKERS, "max_workers")
        self.default_timeout_sec = _assert_finite_float_range(
            default_timeout_sec, MIN_NODE_TIMEOUT_SEC, MAX_NODE_TIMEOUT_SEC, "default_timeout_sec"
        )
        self.sheaf_seed = _assert_int_range(sheaf_seed, 0, 2**31 - 1, "sheaf_seed")
        self._registry: dict[str, Callable[..., Any]] = dict(BUILTIN_DAG_TOOLS)
        if tool_registry:
            for name, fn in tool_registry.items():
                self.register_tool(name, fn)

    def register_tool(self, tool_name: str, fn: Callable[..., Any]) -> None:
        if not isinstance(tool_name, str) or not _NODE_ID_RE.match(tool_name.strip()):
            raise ZeroReprefillError(f"Invalid tool_name {tool_name!r}.")
        if not callable(fn):
            raise ZeroReprefillError(f"Tool '{tool_name}' must be callable.")
        self._registry[tool_name.strip()] = fn

    def list_tools(self) -> list[str]:
        return sorted(self._registry.keys())

    @staticmethod
    def normalize_nodes(nodes: Sequence[ToolDAGNode | Mapping[str, Any]]) -> list[ToolDAGNode]:
        if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Sequence):
            raise ZeroReprefillError("DAG 'nodes' must be a sequence of node specifications.")
        if len(nodes) > MAX_DAG_NODES:
            raise ZeroReprefillError(f"DAG node count ({len(nodes)}) exceeds MAX_DAG_NODES ({MAX_DAG_NODES}).")
        parsed: list[ToolDAGNode] = []
        seen_ids: set[str] = set()
        for raw in nodes:
            node = raw if isinstance(raw, ToolDAGNode) else ToolDAGNode.from_mapping(raw)
            if node.node_id in seen_ids:
                raise ZeroReprefillError(f"Duplicate DAG node_id: {node.node_id!r}")
            seen_ids.add(node.node_id)
            parsed.append(node)
        for node in parsed:
            for dep in node.deps:
                if dep == node.node_id:
                    raise DAGCycleError([node.node_id, node.node_id])
                if dep not in seen_ids:
                    raise ZeroReprefillError(f"Node '{node.node_id}' references unknown dependency '{dep}'.")
        return parsed

    @classmethod
    def topological_layers(
        cls,
        nodes: Sequence[ToolDAGNode | Mapping[str, Any]],
    ) -> list[list[ToolDAGNode]]:
        """Validate acyclicity via Kahn's algorithm and partition into parallel layers."""
        parsed = cls.normalize_nodes(nodes)
        if not parsed:
            return []
        by_id = {n.node_id: n for n in parsed}
        dependents: dict[str, list[str]] = {n.node_id: [] for n in parsed}
        in_degree: dict[str, int] = {n.node_id: len(n.deps) for n in parsed}
        for n in parsed:
            for dep in n.deps:
                dependents[dep].append(n.node_id)

        ready = sorted(nid for nid, deg in in_degree.items() if deg == 0)
        layers: list[list[ToolDAGNode]] = []
        processed = 0
        while ready:
            current_layer = [by_id[nid] for nid in ready]
            layers.append(current_layer)
            processed += len(ready)
            next_ready: list[str] = []
            for nid in ready:
                for child in dependents[nid]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_ready.append(child)
            ready = sorted(next_ready)

        if processed != len(parsed):
            unvisited = sorted(nid for nid, deg in in_degree.items() if deg > 0)
            cycle = _extract_exact_cycle_witness(unvisited, {nid: by_id[nid].deps for nid in unvisited})
            raise DAGCycleError(cycle)
        return layers

    @classmethod
    def plan_dag_from_prompt(cls, prompt: str, *, max_nodes: int = 8) -> list[ToolDAGNode]:
        """Deterministically compile a multi-tool dependency DAG from a prompt (0 LLM calls)."""
        if not isinstance(prompt, str) or not prompt.strip():
            return []
        cap = _assert_int_range(max_nodes, 1, MAX_DAG_NODES, "max_nodes")
        text = prompt.strip()
        nodes: list[ToolDAGNode] = []

        # 1. Long structured context -> offload node
        if len(text) >= DEFAULT_RLM_MIN_TRIGGER_CHARS:
            probe = extract_structured_rlm_context_digest(text, max_digest_chars=DEFAULT_RLM_MAX_DIGEST_CHARS)
            if probe["triggered"]:
                nodes.append(
                    ToolDAGNode(
                        node_id="rlm_digest",
                        tool_name="structured_extract",
                        payload={"prompt": text, "max_digest_chars": DEFAULT_RLM_MAX_DIGEST_CHARS},
                        deps=(),
                    )
                )

        # 2. Detect explicit CRT congruences: x = r (mod m) or x ≡ r (mod m)
        crt_matches = re.findall(r"(-?\d+)\s*\(\s*mod\s+(\d+)\s*\)", text, flags=re.IGNORECASE)
        if len(crt_matches) >= 2 and len(nodes) < cap:
            congruences = [[int(r), int(m)] for r, m in crt_matches[:16] if int(m) > 0]
            if len(congruences) >= 2:
                nodes.append(
                    ToolDAGNode(
                        node_id="crt_solver",
                        tool_name="modular_arithmetic",
                        payload={"op": "crt", "congruences": congruences},
                        deps=(),
                    )
                )

        # 3. Detect explicit powmod expressions: a^b mod m or a**b mod m
        powmod_matches = re.findall(r"\b(\d{1,9})\s*(?:\*\*|\^)\s*(\d{1,9})\s*mod\s*(\d{1,12})\b", text, flags=re.IGNORECASE)
        for idx, (b_s, e_s, m_s) in enumerate(powmod_matches[:2]):
            if len(nodes) >= cap:
                break
            if int(m_s) > 0:
                nodes.append(
                    ToolDAGNode(
                        node_id=f"powmod_{idx + 1}",
                        tool_name="modular_arithmetic",
                        payload={"op": "powmod", "base": int(b_s), "exp": int(e_s), "mod": int(m_s)},
                        deps=(),
                    )
                )

        # 4. Detect explicit arithmetic expressions in backticks or after compute/evaluate/calculate
        expr_candidates: list[str] = []
        for m in re.finditer(r"`([0-9+\-*/().,\s^a-zA-Z_]{3,80})`", text):
            cand = m.group(1).strip().replace("^", "**")
            if re.search(r"\d", cand) and re.search(r"[+\-*/]", cand):
                expr_candidates.append(cand)
        for m in re.finditer(
            r"\b(?:compute|evaluate|calculate)\s+([0-9()+\-*/.\s]{3,64})(?:[?.!;\n]|$)",
            text,
            flags=re.IGNORECASE,
        ):
            cand = m.group(1).strip()
            if re.search(r"\d", cand) and re.search(r"[+\-*/]", cand):
                expr_candidates.append(cand)
        seen_exprs: set[str] = set()
        for idx, cand in enumerate(expr_candidates):
            if len(nodes) >= cap - 1 or cand in seen_exprs:
                break
            try:
                safe_eval_math_expression(cand)
            except ZeroReprefillError:
                continue
            seen_exprs.add(cand)
            nodes.append(
                ToolDAGNode(
                    node_id=f"expr_{len(seen_exprs)}",
                    tool_name="math_expr_eval",
                    payload={"expression": cand},
                    deps=(),
                )
            )

        # 5. If >= 2 independent Layer-0 nodes were planned, attach a Layer-1 composer node
        if len(nodes) >= 2 and len(nodes) < cap:
            layer0_ids = tuple(n.node_id for n in nodes)
            nodes.append(
                ToolDAGNode(
                    node_id="dag_summary",
                    tool_name="compose_facts",
                    payload={"label": "compiled_prompt_facts"},
                    deps=layer0_ids,
                )
            )
        return nodes[:cap]

    def _invoke_tool(self, fn: Callable[..., Any], payload: dict[str, Any], upstream: dict[str, Any]) -> Any:
        try:
            sig = inspect.signature(fn)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        except (TypeError, ValueError):
            params = []
            has_varargs = True
        if has_varargs or len(params) >= 2:
            return fn(payload, upstream)
        return fn(payload)

    def _run_sheaf_consistency_check(
        self,
        nodes: Sequence[ToolDAGNode],
        node_records: Mapping[str, Mapping[str, Any]],
        *,
        rel_tol: float = 1e-6,
        abs_tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Run exact cellular sheaf hypergraph gluing & numerical/logical consistency audit."""
        succeeded = [n for n in nodes if node_records.get(n.node_id, {}).get("status") == "ok"]
        if len(succeeded) < 2:
            return {
                "checked": False,
                "consistent": True,
                "engine": "SheafHypergraphGluingEngine" if _ExternalSheafEngine is not None else "FallbackSheafHypergraphEngine",
                "sheaf_energy": 0.0,
                "coboundary_energy": 0.0,
                "laplacian_energy": 0.0,
                "energy_identity_error": 0.0,
                "contradictions": [],
                "culprit_nodes": [],
                "hyperedges": [],
            }

        # Build hyperedges from explicit consistency groups; fall back to dependency cliques or global.
        groups: dict[str, list[str]] = defaultdict(list)
        for n in succeeded:
            if n.consistency_group:
                groups[n.consistency_group].append(n.node_id)

        hyperedge_specs: list[tuple[str, tuple[str, ...]]] = []
        explicit_groups: set[str] = set()
        for grp in sorted(groups.keys()):
            members = tuple(sorted(groups[grp]))
            if len(members) >= 2:
                hyperedge_specs.append((f"group:{grp}", members))
                explicit_groups.add(f"group:{grp}")

        if not hyperedge_specs:
            # Build dependency-clique hyperedges where a node + its succeeded deps form a check unit
            seen_member_sets: set[tuple[str, ...]] = set()
            for n in succeeded:
                dep_ok = [d for d in n.deps if node_records.get(d, {}).get("status") == "ok"]
                if dep_ok:
                    members = tuple(sorted(set(dep_ok + [n.node_id])))
                    if len(members) >= 2 and members not in seen_member_sets:
                        seen_member_sets.add(members)
                        hyperedge_specs.append((f"dep:{n.node_id}", members))
            if not hyperedge_specs:
                hyperedge_specs.append(("dag_layer_consensus", tuple(sorted(n.node_id for n in succeeded))))

        involved_nodes = sorted({m for _name, ms in hyperedge_specs for m in ms})

        # Compute direct numeric/logical contradictions per explicit consistency group
        contradictions: list[dict[str, Any]] = []
        primary_by_id: dict[str, Any] = {
            nid: _extract_primary_answer(node_records[nid].get("output")) for nid in involved_nodes
        }

        # Build canonical 4D semantic stalks normalized per group so identical values -> exact 0 energy
        group_numeric_scales: dict[str, float] = {}
        for he_name, members in hyperedge_specs:
            nums = [
                abs(float(primary_by_id[m]))
                for m in members
                if not isinstance(primary_by_id[m], bool) and isinstance(primary_by_id[m], (int, float)) and math.isfinite(float(primary_by_id[m]))
            ]
            scale = float(np.median(nums)) if nums else 1.0
            if scale < 1.0:
                scale = 1.0
            group_numeric_scales[he_name] = scale

            if he_name in explicit_groups:
                # Strict numerical/logical agreement check for consistency_group peers
                vals = [primary_by_id[m] for m in members]
                all_num = all(not isinstance(v, bool) and isinstance(v, (int, float)) for v in vals)
                if all_num:
                    fvals = [float(v) for v in vals]
                    med = float(np.median(fvals))
                    deviants = [
                        m for m, fv in zip(members, fvals)
                        if not math.isclose(fv, med, rel_tol=rel_tol, abs_tol=abs_tol)
                    ]
                    if deviants:
                        # Identify farthest member from median
                        farthest = max(zip(members, fvals), key=lambda kv: abs(kv[1] - med))[0]
                        contradictions.append({
                            "hyperedge": he_name,
                            "kind": "numeric_disagreement",
                            "members": list(members),
                            "median_value": round(med, 10),
                            "culprit_node": farthest,
                            "deviant_nodes": deviants,
                        })
                else:
                    canon_map = {m: _strict_dumps(primary_by_id[m]) for m in members}
                    counts = Counter(canon_map.values())
                    if len(counts) > 1:
                        majority_val = counts.most_common(1)[0][0]
                        deviants = [m for m in members if canon_map[m] != majority_val]
                        contradictions.append({
                            "hyperedge": he_name,
                            "kind": "logical_or_symbolic_disagreement",
                            "members": list(members),
                            "culprit_node": deviants[0] if deviants else members[0],
                            "deviant_nodes": deviants,
                        })

        # Map each involved node to a canonical 4D finite stalk vector
        global_scale = max(group_numeric_scales.values()) if group_numeric_scales else 1.0
        stalks: dict[str, np.ndarray] = {}
        for nid in involved_nodes:
            ans = primary_by_id[nid]
            out_obj = node_records[nid].get("output")
            if isinstance(ans, bool):
                s0 = 1.0 if ans else -1.0
                s2 = 1.0 if ans else -1.0
                s3 = 1.0
            elif isinstance(ans, (int, float)) and math.isfinite(float(ans)):
                fv = float(ans)
                s0 = fv / global_scale
                s2 = 1.0 if fv > 0 else (-1.0 if fv < 0 else 0.0)
                s3 = math.tanh(math.log1p(abs(fv)) / 5.0)
            else:
                canon = _strict_dumps(ans)
                s0 = _stable_unit_hash(canon)
                s2 = 1.0 if (isinstance(out_obj, Mapping) and out_obj.get("agreed", True)) else -1.0
                s3 = 0.5
            s1 = 1.0 if node_records[nid].get("status") == "ok" else -1.0
            stalks[nid] = np.asarray([s0, s1, s2, s3], dtype=np.float64)

        engine_cls = _ExternalSheafEngine if _ExternalSheafEngine is not None else SheafHypergraphGluingEngine
        engine = engine_cls(
            clusters=involved_nodes,
            hyperedges=hyperedge_specs,
            stalk_dim=4,
            seed=self.sheaf_seed,
        )
        x_vec = engine.encode_semantic_stalks(stalks)
        bidir = engine.bidirectional_cluster_hyperedge_pass(x_vec)
        e_cob, e_lap = engine.sheaf_energy(x_vec)
        e_direct = float(bidir["direct_energy"])
        id_err = max(abs(e_direct - e_cob), abs(e_direct - e_lap), abs(e_cob - e_lap))

        # Flag explicit-group sheaf energy contradictions even if non-standard
        culprit_nodes: list[str] = []
        for c in contradictions:
            cn = c.get("culprit_node")
            if isinstance(cn, str) and cn not in culprit_nodes:
                culprit_nodes.append(cn)
        for he in bidir["hyperedges"]:
            if he["hyperedge"] in explicit_groups and float(he["hyperedge_energy"]) > 1e-8:
                culprit = he.get("culprit_node")
                if isinstance(culprit, str) and culprit not in culprit_nodes:
                    culprit_nodes.append(culprit)

        consistent = len(contradictions) == 0 and all(
            float(he["hyperedge_energy"]) <= 1e-8
            for he in bidir["hyperedges"]
            if he["hyperedge"] in explicit_groups
        )
        return {
            "checked": True,
            "consistent": bool(consistent),
            "engine": engine_cls.__name__,
            "sheaf_energy": round(e_direct, 10),
            "coboundary_energy": round(e_cob, 10),
            "laplacian_energy": round(e_lap, 10),
            "energy_identity_error": round(id_err, 12),
            "contradictions": contradictions,
            "culprit_nodes": culprit_nodes,
            "hyperedges": bidir["hyperedges"],
        }

    @staticmethod
    def compile_verified_tool_certificate(
        *,
        node_records: Mapping[str, Mapping[str, Any]],
        layers: Sequence[Sequence[str]],
        sheaf_audit: Mapping[str, Any],
        provenance_sha256: str,
        max_chars: int = DEFAULT_CERT_MAX_CHARS,
    ) -> dict[str, Any]:
        """Compile compact `<verified_tool_certificate>` strictly bounded to <= 600 chars / <= 150 tokens."""
        cap = _assert_int_range(max_chars, 160, DEFAULT_CERT_MAX_CHARS, "max_chars")
        total_nodes = len(node_records)
        ok_nodes = sum(1 for r in node_records.values() if r.get("status") == "ok")
        sheaf_ok = bool(sheaf_audit.get("consistent", True))
        sheaf_e = float(sheaf_audit.get("sheaf_energy", 0.0))
        culprits = sheaf_audit.get("culprit_nodes") or []
        sheaf_tag = f"PASS(E={sheaf_e:.4f})" if sheaf_ok else f"CONFLICT(E={sheaf_e:.4f},culprit={culprits[0] if culprits else 'unk'})"

        open_tag = "<verified_tool_certificate>\n"
        close_tag = "\n</verified_tool_certificate>"
        header = f"dag={total_nodes}n/{len(layers)}L ok={ok_nodes}/{total_nodes} sheaf={sheaf_tag} sha256={provenance_sha256[:16]}"
        overhead = len(open_tag) + len(header) + len("\nfacts: ") + len(close_tag)
        facts_budget = max(0, cap - overhead)

        fact_pieces: list[str] = []
        used = 0
        ordered_ids = [nid for layer in layers for nid in layer]
        for nid in ordered_ids:
            rec = node_records[nid]
            if rec.get("status") == "ok":
                val_str = _compact_fact_value(_extract_primary_answer(rec.get("output")), max_len=40)
                piece = f"{nid}={val_str}"
            else:
                piece = f"{nid}=ERR({rec.get('status', 'error')})"
            sep_len = 2 if fact_pieces else 0
            if used + sep_len + len(piece) <= facts_budget:
                fact_pieces.append(piece)
                used += sep_len + len(piece)
            elif facts_budget - used >= 4:
                rem = facts_budget - used - sep_len
                if rem >= 4:
                    fact_pieces.append(piece[: rem - 3] + "...")
                break
            else:
                break

        facts_line = "; ".join(fact_pieces) if fact_pieces else "none"
        cert_text = f"{open_tag}{header}\nfacts: {facts_line}{close_tag}"
        if len(cert_text) > cap:
            # Hard guaranteed ceiling
            body_cap = cap - len(open_tag) - len(close_tag) - 3
            body = f"{header}\nfacts: {facts_line}"[: max(0, body_cap)] + "..."
            cert_text = f"{open_tag}{body}{close_tag}"

        return {
            "certificate_text": cert_text,
            "certificate_chars": len(cert_text),
            "approx_tokens": _approx_tokens(cert_text),
            "within_600_char_cap": len(cert_text) <= DEFAULT_CERT_MAX_CHARS,
            "within_150_token_cap": _approx_tokens(cert_text) <= DEFAULT_CERT_MAX_TOKENS,
            "provenance_sha256": provenance_sha256,
        }

    def execute_dag(
        self,
        nodes_or_prompt: Sequence[ToolDAGNode | Mapping[str, Any]] | str,
        *,
        max_workers: int | None = None,
        rel_tol: float = 1e-6,
        abs_tol: float = 1e-9,
        max_cert_chars: int = DEFAULT_CERT_MAX_CHARS,
    ) -> dict[str, Any]:
        """Compile (if prompt), topologically verify, execute in parallel layers, audit via sheaf,
        and emit compact SHA-256 `<verified_tool_certificate>`."""
        t_start = time.perf_counter()
        workers = self.max_workers if max_workers is None else _assert_int_range(max_workers, 1, MAX_DAG_WORKERS, "max_workers")

        if isinstance(nodes_or_prompt, str):
            parsed_nodes = self.plan_dag_from_prompt(nodes_or_prompt)
            compiled_from_prompt = True
        else:
            parsed_nodes = self.normalize_nodes(nodes_or_prompt)
            compiled_from_prompt = False

        layers = self.topological_layers(parsed_nodes)
        layer_ids = [[n.node_id for n in layer] for layer in layers]

        node_records: dict[str, dict[str, Any]] = {}
        layer_metrics: list[dict[str, Any]] = []
        sum_node_ms = 0.0

        for layer_idx, layer in enumerate(layers):
            layer_t0 = time.perf_counter()
            runnable: list[tuple[ToolDAGNode, dict[str, Any], dict[str, Any]]] = []
            for node in layer:
                failed_deps = [d for d in node.deps if node_records[d]["status"] != "ok"]
                if failed_deps:
                    node_records[node.node_id] = {
                        "node_id": node.node_id,
                        "tool_name": node.tool_name,
                        "layer": layer_idx,
                        "deps": list(node.deps),
                        "status": "skipped_upstream_error",
                        "failed_deps": failed_deps,
                        "elapsed_ms": 0.0,
                        "output": None,
                        "error": f"Skipped due to upstream dependency failures: {failed_deps}",
                    }
                    continue
                if node.tool_name not in self._registry:
                    node_records[node.node_id] = {
                        "node_id": node.node_id,
                        "tool_name": node.tool_name,
                        "layer": layer_idx,
                        "deps": list(node.deps),
                        "status": "error",
                        "elapsed_ms": 0.0,
                        "output": None,
                        "error": f"Unknown DAG tool '{node.tool_name}'.",
                    }
                    continue
                upstream_map = {d: copy.deepcopy(node_records[d]["output"]) for d in node.deps}
                try:
                    resolved_payload = _resolve_upstream_refs(node.payload, upstream_map)
                except ZeroReprefillError as exc:
                    node_records[node.node_id] = {
                        "node_id": node.node_id,
                        "tool_name": node.tool_name,
                        "layer": layer_idx,
                        "deps": list(node.deps),
                        "status": "error",
                        "elapsed_ms": 0.0,
                        "output": None,
                        "error": _clip_error(str(exc)),
                    }
                    continue
                runnable.append((node, resolved_payload, upstream_map))

            if runnable:
                pool_size = max(1, min(workers, len(runnable)))
                executor = ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="tool_dag")
                any_timed_out = False
                future_to_meta: dict[Future[Any], tuple[ToolDAGNode, float]] = {}

                def _run_one(
                    fn: Callable[..., Any],
                    pl: dict[str, Any],
                    up: dict[str, Any],
                ) -> tuple[Any, float]:
                    n_t0 = time.perf_counter()
                    res_val = self._invoke_tool(fn, pl, up)
                    clean_val = _sanitize_for_strict_json(res_val)
                    json.dumps(clean_val, allow_nan=False)
                    return clean_val, (time.perf_counter() - n_t0) * 1000.0

                try:
                    for node, resolved_payload, upstream_map in runnable:
                        fn = self._registry[node.tool_name]
                        submitted_at = time.perf_counter()
                        fut = executor.submit(_run_one, fn, resolved_payload, upstream_map)
                        future_to_meta[fut] = (node, submitted_at)

                    pending: set[Future[Any]] = set(future_to_meta.keys())
                    while pending:
                        now = time.perf_counter()
                        # Wait until the nearest node deadline expires (or any future completes)
                        next_wait = min(
                            max(0.0, future_to_meta[f][0].timeout_sec - (now - future_to_meta[f][1]))
                            for f in pending
                        )
                        done, pending = futures_wait(pending, timeout=max(0.002, next_wait), return_when=FIRST_COMPLETED)
                        for fut in done:
                            node, sub_t0 = future_to_meta[fut]
                            try:
                                out_val, exec_ms = fut.result()
                                sum_node_ms += exec_ms
                                node_records[node.node_id] = {
                                    "node_id": node.node_id,
                                    "tool_name": node.tool_name,
                                    "layer": layer_idx,
                                    "deps": list(node.deps),
                                    "status": "ok",
                                    "elapsed_ms": round(exec_ms, 4),
                                    "output": out_val,
                                    "error": None,
                                }
                            except Exception as exc:
                                elapsed_ms = (time.perf_counter() - sub_t0) * 1000.0
                                sum_node_ms += elapsed_ms
                                node_records[node.node_id] = {
                                    "node_id": node.node_id,
                                    "tool_name": node.tool_name,
                                    "layer": layer_idx,
                                    "deps": list(node.deps),
                                    "status": "error",
                                    "elapsed_ms": round(elapsed_ms, 4),
                                    "output": None,
                                    "error": _clip_error(f"{type(exc).__name__}: {exc}"),
                                }
                        # Check for expired deadlines among remaining pending futures
                        now_after = time.perf_counter()
                        expired = [
                            f for f in list(pending)
                            if (now_after - future_to_meta[f][1]) >= future_to_meta[f][0].timeout_sec
                        ]
                        for fut in expired:
                            pending.discard(fut)
                            fut.cancel()
                            any_timed_out = True
                            node, sub_t0 = future_to_meta[fut]
                            elapsed_ms = (now_after - sub_t0) * 1000.0
                            sum_node_ms += elapsed_ms
                            node_records[node.node_id] = {
                                "node_id": node.node_id,
                                "tool_name": node.tool_name,
                                "layer": layer_idx,
                                "deps": list(node.deps),
                                "status": "timeout",
                                "elapsed_ms": round(elapsed_ms, 4),
                                "output": None,
                                "error": f"Node '{node.node_id}' exceeded wall-clock timeout cap ({node.timeout_sec}s).",
                            }
                finally:
                    # Never block caller if a rogue node timed out!
                    executor.shutdown(wait=not any_timed_out, cancel_futures=any_timed_out)

            layer_elapsed_ms = (time.perf_counter() - layer_t0) * 1000.0
            layer_metrics.append({
                "layer": layer_idx,
                "nodes": [n.node_id for n in layer],
                "parallelism": len(layer),
                "layer_elapsed_ms": round(layer_elapsed_ms, 4),
            })

        total_wall_ms = (time.perf_counter() - t_start) * 1000.0
        sheaf_audit = self._run_sheaf_consistency_check(parsed_nodes, node_records, rel_tol=rel_tol, abs_tol=abs_tol)

        provenance_material = {
            "schema_version": SCHEMA_VERSION,
            "layers": layer_ids,
            "nodes": {
                nid: {
                    "tool_name": node_records[nid]["tool_name"],
                    "status": node_records[nid]["status"],
                    "output": node_records[nid]["output"],
                }
                for nid in sorted(node_records.keys())
            },
            "sheaf_consistent": sheaf_audit["consistent"],
            "sheaf_energy": sheaf_audit["sheaf_energy"],
        }
        provenance_sha256 = _canonical_sha256(provenance_material)

        cert = self.compile_verified_tool_certificate(
            node_records=node_records,
            layers=layer_ids,
            sheaf_audit=sheaf_audit,
            provenance_sha256=provenance_sha256,
            max_chars=max_cert_chars,
        )

        ok_count = sum(1 for r in node_records.values() if r["status"] == "ok")
        err_count = len(node_records) - ok_count
        prefill_rounds_saved = max(0, len(parsed_nodes) - 1) if len(parsed_nodes) >= 2 else 0
        speedup = round(sum_node_ms / max(total_wall_ms, 1e-4), 4) if sum_node_ms > 0 else 1.0

        return {
            "ok": True,
            "compiled_from_prompt": compiled_from_prompt,
            "node_count": len(parsed_nodes),
            "layer_count": len(layers),
            "topological_layers": layer_ids,
            "ok_nodes": ok_count,
            "failed_nodes": err_count,
            "all_nodes_succeeded": err_count == 0,
            "prefill_rounds_eliminated": prefill_rounds_saved,
            "timing": {
                "total_wall_ms": round(total_wall_ms, 4),
                "sum_node_elapsed_ms": round(sum_node_ms, 4),
                "parallel_speedup": speedup,
                "layers": layer_metrics,
            },
            "node_results": node_records,
            "sheaf_consistency": sheaf_audit,
            "verified_tool_certificate": cert["certificate_text"],
            "certificate_metadata": {
                "certificate_chars": cert["certificate_chars"],
                "approx_tokens": cert["approx_tokens"],
                "within_600_char_cap": cert["within_600_char_cap"],
                "within_150_token_cap": cert["within_150_token_cap"],
                "provenance_sha256": provenance_sha256,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }


# ---------------------------------------------------------------------------
# Pillar 2: Pure-Deterministic Subprocess Map-Reduce Long-Context Offloader
# ---------------------------------------------------------------------------

_KV_PAIR_RE = re.compile(
    r"(?:^|[\s,;|])([A-Za-z_][A-Za-z0-9_.-]{0,31})\s*[:=](?!//)\s*(\"[^\"]{0,120}\"|'[^']{0,120}'|[^\s,;|\]\})]{1,96})"
)
_STRICT_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
_NEEDLE_ID_RE = re.compile(r"\b[A-Z0-9][A-Z0-9_-]{7,63}\b")
_WORD_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{1,31}")
_HEADER_CELL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_ .\-/]{0,31}$")

_PRIORITY_TAG_KEYS: frozenset[str] = frozenset({
    "status", "severity", "level", "region", "service", "env", "environment",
    "category", "type", "state", "kind", "account", "currency", "cluster",
    "host", "component", "action", "result", "code", "tier", "zone", "dept",
    "department", "role", "channel", "method", "outcome", "priority", "tag",
})

_NON_GROUP_ID_KEYS: frozenset[str] = frozenset({
    "id", "uuid", "trace_id", "request_id", "req_id", "tx_id", "txn_id",
    "event_id", "timestamp", "ts", "time", "date", "message", "msg", "detail",
    "details", "hash", "sha256", "token", "needle", "payload", "body",
})


def _shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    counts = Counter(token)
    n = float(len(token))
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


def _is_high_entropy_needle(token: str) -> bool:
    """Detect genuine high-entropy [A-Z0-9_-]{8,} IDs/needles without normal-word noise."""
    if len(token) < 8 or len(token) > 64:
        return False
    has_upper = any("A" <= ch <= "Z" for ch in token)
    has_digit = any("0" <= ch <= "9" for ch in token)
    if not (has_upper and has_digit):
        # Pure hex-like or pure digit timestamps (e.g. 20261220) are excluded unless mixed
        return False
    # Reject pure ISO-date-like tokens such as 2026-12-20T12
    if re.match(r"^\d{4}-\d{2}-\d{2}(?:T\d{2})?$", token):
        return False
    # Require non-trivial character diversity & Shannon entropy >= 2.2
    if len(set(token)) < 5:
        return False
    return _shannon_entropy(token) >= 2.2


_MAX_SAFE_DECIMAL = Decimal("1e100")
_MIN_SAFE_NONZERO_DECIMAL = Decimal("1e-100")


def _parse_exact_decimal(raw: Any) -> Decimal | None:
    if isinstance(raw, bool) or raw is None:
        return None
    d: Decimal | None = None
    if isinstance(raw, int):
        d = Decimal(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        d = Decimal(str(raw))
    elif isinstance(raw, str):
        s = raw.strip()
        if not s or len(s) > 40:
            return None
        if s.startswith("$") and _STRICT_NUM_RE.match(s[1:]):
            s = s[1:]
        if not _STRICT_NUM_RE.match(s):
            return None
        try:
            d = Decimal(s)
        except InvalidOperation:
            return None
    if d is None or not d.is_finite():
        return None
    ad = abs(d)
    if ad > _MAX_SAFE_DECIMAL or (ad != 0 and ad < _MIN_SAFE_NONZERO_DECIMAL):
        return None
    return d


def _clean_tag_val(raw: Any) -> str | None:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    if not isinstance(raw, str):
        return None
    s = raw.strip().strip("\"'")
    if not s or len(s) > 48:
        return None
    # Reject multi-sentence prose values as categorical tags
    if len(s.split()) > 4:
        return None
    return s


def _detect_delimited_schema(lines: Sequence[str]) -> tuple[str | None, list[str] | None]:
    """Detect whether the payload contains a consistent CSV/TSV/pipe table with a header."""
    non_empty = [ln.strip() for ln in lines if ln.strip()][:80]
    if len(non_empty) < 4:
        return None, None

    for delim in ("\t", ",", "|"):
        # Scan first 30 lines for a candidate header row followed by >= 3 matching rows
        for idx in range(min(25, len(non_empty) - 3)):
            cand = non_empty[idx]
            if cand.startswith("{") or cand.startswith("#"):
                continue
            if delim not in cand:
                continue
            try:
                header_cells = [c.strip() for c in next(csv.reader([cand], delimiter=delim))]
            except Exception:
                continue
            ncol = len(header_cells)
            if ncol < 3 or ncol > 40:
                continue
            if not all(_HEADER_CELL_RE.match(c) for c in header_cells):
                continue
            if len(set(c.lower() for c in header_cells)) != ncol:
                continue
            # Check following rows for consistent column count and short cell widths
            matching_rows = 0
            numeric_hits = 0
            for nxt in non_empty[idx + 1 : idx + 25]:
                if delim not in nxt:
                    continue
                try:
                    row_cells = [c.strip() for c in next(csv.reader([nxt], delimiter=delim))]
                except Exception:
                    continue
                if len(row_cells) == ncol:
                    if sum(len(c.split()) for c in row_cells) <= ncol * 4:
                        matching_rows += 1
                        if any(_parse_exact_decimal(c) is not None for c in row_cells):
                            numeric_hits += 1
            if matching_rows >= 3 and (numeric_hits >= 1 or delim in ("\t", "|")):
                norm_headers = [re.sub(r"\s+", "_", h.strip()) for h in header_cells]
                return delim, norm_headers
    return None, None


def _split_lines_into_chunks(lines: list[str], chunk_chars: int) -> list[list[str]]:
    if not lines:
        return []
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        ln_len = len(ln) + 1
        if cur and cur_len + ln_len > chunk_chars:
            chunks.append(cur)
            cur = [ln]
            cur_len = ln_len
        else:
            cur.append(ln)
            cur_len += ln_len
    if cur:
        chunks.append(cur)
    return chunks


def _record_fields_into_partial(
    record: Mapping[str, Any],
    *,
    num_agg: dict[str, list[Any]],
    tag_counts: dict[str, Counter[str]],
    grouped_agg: dict[tuple[str, str, str], list[Any]],
) -> None:
    """Accumulate exact Decimal numeric stats, categorical tag counts, and grouped numeric stats."""
    parsed_nums: list[tuple[str, Decimal]] = []
    parsed_tags: list[tuple[str, str]] = []

    flat_items: list[tuple[str, Any]] = []
    for raw_k, raw_v in record.items():
        k = str(raw_k).strip()
        if not k or len(k) > 40:
            continue
        if isinstance(raw_v, Mapping) and len(raw_v) <= 16:
            for sub_k, sub_v in raw_v.items():
                sk = f"{k}.{str(sub_k).strip()}"
                if len(sk) <= 48 and not isinstance(sub_v, (Mapping, list)):
                    flat_items.append((sk, sub_v))
        else:
            flat_items.append((k, raw_v))

    for k, raw_v in flat_items:
        k_low = k.lower()
        k_leaf = k_low.rsplit(".", 1)[-1]
        dec = _parse_exact_decimal(raw_v)
        if dec is not None:
            if k in num_agg or len(num_agg) < MAX_RLM_FIELDS:
                parsed_nums.append((k, dec))
            continue
        tag_val = _clean_tag_val(raw_v)
        if tag_val is not None and k_low not in _NON_GROUP_ID_KEYS and k_leaf not in _NON_GROUP_ID_KEYS:
            if k in tag_counts or len(tag_counts) < MAX_RLM_FIELDS:
                parsed_tags.append((k, tag_val))

    for nk, dv in parsed_nums:
        slot = num_agg.get(nk)
        if slot is None:
            num_agg[nk] = [1, dv, dv, dv]  # [count, sum, min, max]
        else:
            slot[0] += 1
            slot[1] += dv
            if dv < slot[2]:
                slot[2] = dv
            if dv > slot[3]:
                slot[3] = dv

    for tk, tv in parsed_tags:
        ctr = tag_counts.get(tk)
        if ctr is None:
            ctr = Counter()
            tag_counts[tk] = ctr
        if tv in ctr or len(ctr) < MAX_RLM_DISTINCT_TAGS_PER_FIELD:
            ctr[tv] += 1

    # Grouped numeric aggregates: cross priority/low-cardinality tags with numeric fields
    if parsed_nums and parsed_tags:
        prio_tags = [(tk, tv) for tk, tv in parsed_tags if tk.lower() in _PRIORITY_TAG_KEYS]
        chosen_tags = prio_tags[:3] if prio_tags else parsed_tags[:2]
        for tk, tv in chosen_tags:
            for nk, dv in parsed_nums[:4]:
                gkey = (tk, tv, nk)
                slot = grouped_agg.get(gkey)
                if slot is None:
                    if len(grouped_agg) < MAX_RLM_GROUP_KEYS:
                        grouped_agg[gkey] = [1, dv, dv, dv]
                else:
                    slot[0] += 1
                    slot[1] += dv
                    if dv < slot[2]:
                        slot[2] = dv
                    if dv > slot[3]:
                        slot[3] = dv


def _map_chunk(
    lines: Sequence[str],
    *,
    delim: str | None,
    headers: Sequence[str] | None,
) -> dict[str, Any]:
    """Pure map worker processing one newline-aligned chunk deterministically."""
    total_lines = len(lines)
    non_empty_lines = 0
    format_counts: Counter[str] = Counter()
    num_agg: dict[str, list[Any]] = {}
    tag_counts: dict[str, Counter[str]] = {}
    grouped_agg: dict[tuple[str, str, str], list[Any]] = {}
    needle_counts: Counter[str] = Counter()
    instruction_words: Counter[str] = Counter()

    header_norm = [h.strip() for h in headers] if headers else None
    ncol = len(header_norm) if header_norm else 0

    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            continue
        non_empty_lines += 1

        # High-entropy needle scan (bounded O(L))
        for tok in _NEEDLE_ID_RE.findall(ln):
            if _is_high_entropy_needle(tok):
                if tok in needle_counts or len(needle_counts) < MAX_RLM_NEEDLE_TOKENS:
                    needle_counts[tok] += 1

        # 1. JSONL line detection
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
            except Exception:
                obj = None
            if isinstance(obj, dict) and obj:
                format_counts["jsonl"] += 1
                _record_fields_into_partial(obj, num_agg=num_agg, tag_counts=tag_counts, grouped_agg=grouped_agg)
                continue

        # 2. CSV / TSV / Pipe table row detection
        if delim is not None and header_norm is not None and delim in ln:
            try:
                cells = [c.strip() for c in next(csv.reader([ln], delimiter=delim))]
            except Exception:
                cells = []
            if len(cells) == ncol:
                norm_cells = [re.sub(r"\s+", "_", c) for c in cells]
                if norm_cells == header_norm:
                    format_counts["header"] += 1
                    continue
                if sum(len(c.split()) for c in cells) <= ncol * 4:
                    fmt_key = "tsv" if delim == "\t" else ("pipe" if delim == "|" else "csv")
                    format_counts[fmt_key] += 1
                    row_dict = {header_norm[i]: cells[i] for i in range(ncol)}
                    _record_fields_into_partial(row_dict, num_agg=num_agg, tag_counts=tag_counts, grouped_agg=grouped_agg)
                    continue

        # 3. Key=Value / Metric:Num telemetry line detection
        kv_matches = _KV_PAIR_RE.findall(ln)
        if len(kv_matches) >= 2:
            rec: dict[str, Any] = {}
            valid_kv = 0
            for k, v in kv_matches[:24]:
                v_clean = v.strip().strip("\"'")
                if not v_clean:
                    continue
                rec[k] = v_clean
                valid_kv += 1
            if valid_kv >= 2:
                # Also capture leading bracketed/word severity tags like [ERROR] or WARN
                sev_m = re.search(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL|OK|PASS|FAIL)\b", ln)
                if sev_m and "level" not in rec and "severity" not in rec and "status" not in rec:
                    rec["level"] = sev_m.group(1)
                format_counts["kv"] += 1
                _record_fields_into_partial(rec, num_agg=num_agg, tag_counts=tag_counts, grouped_agg=grouped_agg)
                continue

        format_counts["unstructured"] += 1
        # Collect instruction vocabulary from non-structured lines for relevance ranking
        if len(instruction_words) < 512:
            for w in _WORD_IDENT_RE.findall(ln.lower()):
                if len(w) >= 3:
                    instruction_words[w] += 1

    return {
        "total_lines": total_lines,
        "non_empty_lines": non_empty_lines,
        "format_counts": format_counts,
        "num_agg": num_agg,
        "tag_counts": tag_counts,
        "grouped_agg": grouped_agg,
        "needle_counts": needle_counts,
        "instruction_words": instruction_words,
    }


def _reduce_partials(partials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Associative, exact Decimal reducer across all map chunks."""
    total_lines = 0
    non_empty_lines = 0
    format_counts: Counter[str] = Counter()
    num_agg: dict[str, list[Any]] = {}
    tag_counts: dict[str, Counter[str]] = {}
    grouped_agg: dict[tuple[str, str, str], list[Any]] = {}
    needle_counts: Counter[str] = Counter()
    instruction_words: Counter[str] = Counter()

    for p in partials:
        total_lines += int(p["total_lines"])
        non_empty_lines += int(p["non_empty_lines"])
        format_counts.update(p["format_counts"])
        instruction_words.update(p["instruction_words"])

        for tok, cnt in p["needle_counts"].items():
            if tok in needle_counts or len(needle_counts) < MAX_RLM_NEEDLE_TOKENS:
                needle_counts[tok] += int(cnt)

        for nk, slot in p["num_agg"].items():
            cur = num_agg.get(nk)
            if cur is None:
                if len(num_agg) < MAX_RLM_FIELDS:
                    num_agg[nk] = [slot[0], slot[1], slot[2], slot[3]]
            else:
                cur[0] += slot[0]
                cur[1] += slot[1]
                if slot[2] < cur[2]:
                    cur[2] = slot[2]
                if slot[3] > cur[3]:
                    cur[3] = slot[3]

        for tk, ctr in p["tag_counts"].items():
            target = tag_counts.get(tk)
            if target is None:
                if len(tag_counts) < MAX_RLM_FIELDS:
                    target = Counter()
                    tag_counts[tk] = target
                else:
                    continue
            for tv, cnt in ctr.items():
                if tv in target or len(target) < MAX_RLM_DISTINCT_TAGS_PER_FIELD:
                    target[tv] += int(cnt)

        for gkey, slot in p["grouped_agg"].items():
            cur = grouped_agg.get(gkey)
            if cur is None:
                if len(grouped_agg) < MAX_RLM_GROUP_KEYS:
                    grouped_agg[gkey] = [slot[0], slot[1], slot[2], slot[3]]
            else:
                cur[0] += slot[0]
                cur[1] += slot[1]
                if slot[2] < cur[2]:
                    cur[2] = slot[2]
                if slot[3] > cur[3]:
                    cur[3] = slot[3]

    return {
        "total_lines": total_lines,
        "non_empty_lines": non_empty_lines,
        "format_counts": format_counts,
        "num_agg": num_agg,
        "tag_counts": tag_counts,
        "grouped_agg": grouped_agg,
        "needle_counts": needle_counts,
        "instruction_words": instruction_words,
    }


def _fmt_decimal_compact(d: Decimal) -> str:
    if d == d.to_integral_value() and abs(d) < Decimal("1e18"):
        return str(int(d))
    try:
        s = f"{d.normalize():f}"
    except InvalidOperation:
        s = str(d)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if len(s) > 12:
        fv = float(d)
        return f"{fv:.6g}" if math.isfinite(fv) else s[:12]
    return s


def _finalize_decimal_stats(slot: Sequence[Any]) -> dict[str, Any]:
    cnt = int(slot[0])
    s_dec: Decimal = slot[1]
    mn_dec: Decimal = slot[2]
    mx_dec: Decimal = slot[3]
    mean_dec = s_dec / Decimal(cnt) if cnt > 0 else Decimal(0)

    def _safe_num(val: Decimal) -> int | float:
        if val == val.to_integral_value() and abs(val) < Decimal("1e18"):
            return int(val)
        fv = float(val)
        return 0.0 if (not math.isfinite(fv) or fv == 0.0) else fv

    mean_f = float(mean_dec)
    return {
        "count": cnt,
        "sum": _safe_num(s_dec),
        "sum_exact_str": _fmt_decimal_compact(s_dec),
        "min": _safe_num(mn_dec),
        "max": _safe_num(mx_dec),
        "mean": round(mean_f, 8) if math.isfinite(mean_f) else 0.0,
    }


def _format_rlm_structural_digest(
    *,
    detected_format: str,
    total_lines: int,
    structured_lines: int,
    prompt_sha256: str,
    tag_counts: Mapping[str, Mapping[str, int]],
    numeric_aggregates: Mapping[str, Mapping[str, Any]],
    grouped_aggregates: Mapping[str, Mapping[str, Any]],
    ranked_needles: Sequence[str],
    instruction_words: Counter[str],
    max_digest_chars: int,
) -> str:
    """Format strictly factual `[VERIFIED RLM STRUCTURAL DIGEST]` <= max_digest_chars."""
    header = (
        f"[VERIFIED RLM STRUCTURAL DIGEST]\n"
        f"fmt={detected_format} lines={total_lines}(struct={structured_lines}) sha256={prompt_sha256[:16]}"
    )
    if len(header) >= max_digest_chars:
        return header[:max_digest_chars]

    lines_out: list[str] = [header]
    remaining = max_digest_chars - len(header)

    def _relevance(key_name: str) -> tuple[int, int, str]:
        kl = key_name.lower()
        instr_hit = 1 if (kl in instruction_words or any(tok in instruction_words for tok in kl.split("_"))) else 0
        prio_hit = 1 if kl in _PRIORITY_TAG_KEYS else 0
        return (-instr_hit, -prio_hit, kl)

    # 1. Numeric aggregates section
    if numeric_aggregates and remaining > 28:
        num_items: list[str] = []
        for nk in sorted(numeric_aggregates.keys(), key=_relevance):
            st = numeric_aggregates[nk]
            piece = f"{nk}(n={st['count']},sum={st['sum_exact_str']},min={st['min']},max={st['max']},avg={st['mean']:.4g})"
            num_items.append(piece)
        seg = "\nnums: "
        acc = seg
        for item in num_items:
            sep = " " if acc != seg else ""
            if len(acc) + len(sep) + len(item) <= min(remaining, max(120, remaining // 2)):
                acc += sep + item
            else:
                break
        if acc != seg:
            lines_out.append(acc)
            remaining -= len(acc)

    # 2. Tag/category counts section
    if tag_counts and remaining > 24:
        tag_items: list[str] = []
        for tk in sorted(tag_counts.keys(), key=_relevance):
            ctr = tag_counts[tk]
            top_pairs = sorted(ctr.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            inner = ",".join(f"{v}:{c}" for v, c in top_pairs)
            tag_items.append(f"{tk}{{{inner}}}")
        seg = "\ntags: "
        acc = seg
        for item in tag_items:
            sep = " " if acc != seg else ""
            if len(acc) + len(sep) + len(item) <= min(remaining, max(96, (remaining * 2) // 3)):
                acc += sep + item
            else:
                break
        if acc != seg:
            lines_out.append(acc)
            remaining -= len(acc)

    # 3. Grouped numeric aggregates section
    if grouped_aggregates and remaining > 26:
        def _grp_rank(gkey: str) -> tuple[int, int, str]:
            parts = re.split(r"[=.]", gkey.lower())
            hits = sum(1 for p in parts if p in instruction_words)
            return (-hits, -int(grouped_aggregates[gkey]["count"]), gkey)

        seg = "\ngrp: "
        acc = seg
        for gk in sorted(grouped_aggregates.keys(), key=_grp_rank):
            st = grouped_aggregates[gk]
            item = f"{gk}(sum={st['sum_exact_str']},n={st['count']})"
            sep = " " if acc != seg else ""
            if len(acc) + len(sep) + len(item) <= remaining - (24 if ranked_needles else 0):
                acc += sep + item
            else:
                break
        if acc != seg:
            lines_out.append(acc)
            remaining -= len(acc)

    # 4. High-entropy rare needle IDs section
    if ranked_needles and remaining > 16:
        seg = "\nids: "
        acc = seg
        for tok in ranked_needles[:8]:
            sep = "," if acc != seg else ""
            if len(acc) + len(sep) + len(tok) <= remaining:
                acc += sep + tok
            else:
                break
        if acc != seg:
            lines_out.append(acc)
            remaining -= len(acc)

    digest_text = "".join(lines_out)
    if len(digest_text) > max_digest_chars:
        digest_text = digest_text[:max_digest_chars]
    return digest_text


def _extract_structured_rlm_inprocess(
    prompt: str,
    *,
    max_digest_chars: int = DEFAULT_RLM_MAX_DIGEST_CHARS,
    min_trigger_chars: int = DEFAULT_RLM_MIN_TRIGGER_CHARS,
    chunk_chars: int = DEFAULT_RLM_CHUNK_CHARS,
    max_workers: int = DEFAULT_DAG_WORKERS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompt_chars = len(prompt)
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    if prompt_chars < min_trigger_chars:
        return {
            "ok": True,
            "triggered": False,
            "reason": "below_min_trigger_chars",
            "execution_mode": "inprocess_map_reduce",
            "prompt_chars": prompt_chars,
            "prompt_sha256": prompt_sha256,
            "detected_format": "none",
            "digest_text": "",
            "digest_chars": 0,
            "approx_digest_tokens": 0,
            "line_stats": {"total_lines": 0, "non_empty_lines": 0, "structured_lines": 0, "structured_ratio": 0.0},
            "category_counts": {},
            "numeric_aggregates": {},
            "grouped_numeric_aggregates": {},
            "high_entropy_tokens": [],
            "high_entropy_token_counts": {},
            "map_reduce_stats": {"chunks": 0, "workers": 1, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4)},
            "owner_sovereign": owner_sovereign_contract(),
        }

    lines = prompt.splitlines()
    delim, headers = _detect_delimited_schema(lines)
    chunks = _split_lines_into_chunks(lines, chunk_chars)

    if len(chunks) > 1 and max_workers > 1:
        pool_workers = min(max_workers, len(chunks))
        with ThreadPoolExecutor(max_workers=pool_workers, thread_name_prefix="rlm_mr") as ex:
            partials = list(ex.map(lambda ch: _map_chunk(ch, delim=delim, headers=headers), chunks))
    else:
        pool_workers = 1
        partials = [_map_chunk(ch, delim=delim, headers=headers) for ch in chunks]

    reduced = _reduce_partials(partials)
    fmt_counts: Counter[str] = reduced["format_counts"]
    structured_lines = sum(cnt for k, cnt in fmt_counts.items() if k not in ("unstructured", "header"))
    non_empty = int(reduced["non_empty_lines"])
    structured_ratio = float(structured_lines / max(non_empty, 1))
    has_signal = bool(reduced["num_agg"] or reduced["tag_counts"])

    # Strict structuredness gate -> 0 false triggers on casual chat or narrative prose!
    if structured_lines < 5 or (structured_ratio < 0.25 and structured_lines < 20) or not has_signal:
        return {
            "ok": True,
            "triggered": False,
            "reason": "unstructured_prose_or_casual",
            "execution_mode": "inprocess_map_reduce",
            "prompt_chars": prompt_chars,
            "prompt_sha256": prompt_sha256,
            "detected_format": "unstructured",
            "digest_text": "",
            "digest_chars": 0,
            "approx_digest_tokens": 0,
            "line_stats": {
                "total_lines": int(reduced["total_lines"]),
                "non_empty_lines": non_empty,
                "structured_lines": structured_lines,
                "structured_ratio": round(structured_ratio, 6),
            },
            "category_counts": {},
            "numeric_aggregates": {},
            "grouped_numeric_aggregates": {},
            "high_entropy_tokens": [],
            "high_entropy_token_counts": {},
            "map_reduce_stats": {
                "chunks": len(chunks),
                "workers": pool_workers,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    struct_fmt_pairs = [(k, v) for k, v in fmt_counts.items() if k not in ("unstructured", "header") and v > 0]
    struct_fmt_pairs.sort(key=lambda kv: (-kv[1], kv[0]))
    detected_format = struct_fmt_pairs[0][0] if len(struct_fmt_pairs) == 1 else "mixed:" + "+".join(k for k, _ in struct_fmt_pairs[:2])

    numeric_aggregates = {
        nk: _finalize_decimal_stats(reduced["num_agg"][nk])
        for nk in sorted(reduced["num_agg"].keys())
    }
    category_counts = {
        tk: dict(sorted(reduced["tag_counts"][tk].items(), key=lambda kv: (-kv[1], kv[0])))
        for tk in sorted(reduced["tag_counts"].keys())
    }
    grouped_numeric_aggregates: dict[str, dict[str, Any]] = {}
    for tk, tv, nk in sorted(reduced["grouped_agg"].keys()):
        glabel = f"{tk}={tv}.{nk}"
        grouped_numeric_aggregates[glabel] = _finalize_decimal_stats(reduced["grouped_agg"][(tk, tv, nk)])

    # Rank needles: rare occurrences first (true needles!), then highest Shannon entropy, then lex order
    needle_ctr: Counter[str] = reduced["needle_counts"]
    ranked_needles = sorted(
        needle_ctr.keys(),
        key=lambda tok: (needle_ctr[tok], -round(_shannon_entropy(tok), 6), tok),
    )

    digest_text = _format_rlm_structural_digest(
        detected_format=detected_format,
        total_lines=int(reduced["total_lines"]),
        structured_lines=structured_lines,
        prompt_sha256=prompt_sha256,
        tag_counts=category_counts,
        numeric_aggregates=numeric_aggregates,
        grouped_aggregates=grouped_numeric_aggregates,
        ranked_needles=ranked_needles,
        instruction_words=reduced["instruction_words"],
        max_digest_chars=max_digest_chars,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "triggered": True,
        "reason": "structured_long_context_offloaded",
        "execution_mode": "inprocess_map_reduce",
        "prompt_chars": prompt_chars,
        "prompt_sha256": prompt_sha256,
        "detected_format": detected_format,
        "digest_text": digest_text,
        "digest_chars": len(digest_text),
        "approx_digest_tokens": _approx_tokens(digest_text),
        "line_stats": {
            "total_lines": int(reduced["total_lines"]),
            "non_empty_lines": non_empty,
            "structured_lines": structured_lines,
            "structured_ratio": round(structured_ratio, 6),
            "format_breakdown": dict(sorted(fmt_counts.items())),
        },
        "category_counts": category_counts,
        "numeric_aggregates": numeric_aggregates,
        "grouped_numeric_aggregates": grouped_numeric_aggregates,
        "high_entropy_tokens": ranked_needles[:64],
        "high_entropy_token_counts": {t: int(needle_ctr[t]) for t in ranked_needles[:64]},
        "map_reduce_stats": {
            "chunks": len(chunks),
            "workers": pool_workers,
            "elapsed_ms": round(elapsed_ms, 4),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


def extract_structured_rlm_context_digest(
    prompt: str,
    *,
    max_digest_chars: int = DEFAULT_RLM_MAX_DIGEST_CHARS,
    min_trigger_chars: int = DEFAULT_RLM_MIN_TRIGGER_CHARS,
    chunk_chars: int = DEFAULT_RLM_CHUNK_CHARS,
    max_workers: int = DEFAULT_DAG_WORKERS,
    use_subprocess: bool = False,
    subprocess_timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Pure-deterministic map-reduce structured long-context offloader.

    Never mutates or deletes the prompt. Stays 100% silent (`triggered=False`) on short prompts
    (`< 3500` chars) and normal prose / casual chat. Supports isolated subprocess execution
    (`shell=False`, zero temp files) producing bit-for-bit identical digests.
    """
    if not isinstance(prompt, str):
        raise ZeroReprefillError(f"Field 'prompt' must be a string, got {type(prompt).__name__}.")
    if len(prompt) > MAX_PROMPT_CHARS_RLM:
        raise ZeroReprefillError(f"Prompt length ({len(prompt)}) exceeds MAX_PROMPT_CHARS_RLM ({MAX_PROMPT_CHARS_RLM}).")
    max_dc = _assert_int_range(max_digest_chars, 120, 2000, "max_digest_chars")
    min_tc = _assert_int_range(min_trigger_chars, 0, 1_000_000, "min_trigger_chars")
    cc = _assert_int_range(chunk_chars, 4096, 1_048_576, "chunk_chars")
    mw = _assert_int_range(max_workers, 1, MAX_DAG_WORKERS, "max_workers")
    use_sub = _assert_bool(use_subprocess, "use_subprocess")
    sub_to = _assert_finite_float_range(subprocess_timeout_sec, 0.5, 60.0, "subprocess_timeout_sec")

    # Fast short-circuit without spawning subprocess for short prompts
    if len(prompt) < min_tc or not use_sub:
        return _extract_structured_rlm_inprocess(
            prompt,
            max_digest_chars=max_dc,
            min_trigger_chars=min_tc,
            chunk_chars=cc,
            max_workers=mw,
        )

    # Isolated subprocess map-reduce (`shell=False`, zero temp files, pure stdin/stdout JSON pipe)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--rlm-worker",
        "--max-digest-chars",
        str(max_dc),
        "--min-trigger-chars",
        str(min_tc),
        "--chunk-chars",
        str(cc),
        "--max-workers",
        str(mw),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            shell=False,
            timeout=sub_to,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ZeroReprefillError(f"RLM subprocess worker timed out after {sub_to}s.") from exc
    if proc.returncode != 0:
        raise ZeroReprefillError(f"RLM subprocess worker exited with code {proc.returncode}: {_clip_error(proc.stderr)}")
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ZeroReprefillError(f"RLM subprocess returned invalid JSON: {exc}") from exc
    if not isinstance(res, dict):
        raise ZeroReprefillError("RLM subprocess returned non-dict payload.")
    res["execution_mode"] = "subprocess_map_reduce"
    res["subprocess_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    return _sanitize_for_strict_json(res)


# ---------------------------------------------------------------------------
# Pillar 3: Conformal Inkling-First Speculative Cascade Coordinator
# ---------------------------------------------------------------------------

_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|thanks|thank\s+you|"
    r"what'?s\s+up|yo+|sup|greetings|nice\s+to\s+meet\s+you)\b",
    re.IGNORECASE,
)
_TOOL_DECLINE_RE = re.compile(
    r"\b(?:do\s+not\s+use\s+(?:any\s+)?tools?|don'?t\s+call\s+(?:any\s+)?tools?|no\s+tools?\s+needed|"
    r"just\s+chat|plain\s+conversational\s+answer|without\s+calling\s+tools?)\b",
    re.IGNORECASE,
)
_TECHNICAL_TASK_RE = re.compile(
    r"(?:\b(?:solve|prove|theorem|lemma|integral|eigenvalue|differential|matrix|algorithm|implement|"
    r"refactor|patch|fix\s+the\s+bug|cuda|ptx|ssa\s+dominator|smt|z3|sympy|hamming|ldpc|schwarzschild|"
    r"navier|maxwell|hamiltonian|kinetics|equilibrium|kalman|lqr|consensus|byzantine|raft|paxos|"
    r"FINAL_ANSWER|```python|def\s+\w+|class\s+\w+)\b|[=≡∫∑∏√])",
    re.IGNORECASE,
)
_HARD_CODE_SIGNAL_RE = re.compile(
    r"\b(?:multi[-_\s]?file|patch\s+the\s+repo|diff\s+across|cuda|sm_70|v100|warp\s+shuffle|"
    r"ssa\s+dominator|dominance\s+frontier|register\s+allocation|llvm\s+ir|compiler\s+pass)\b",
    re.IGNORECASE,
)

# Escalation detection regexes
_DSML_OR_TOOL_XML_RE = re.compile(
    r"(?:<\s*/?\s*(?:｜|\|)DSML(?:｜|\|)|<\s*/?\s*(?:｜|\|)tool_call(?:s)?_(?:begin|end)(?:｜|\|)\s*>|"
    r"<\s*/?\s*tool_call\b|<\s*/?\s*function_calls\b|<\s*invoke\s+name\s*=)",
    re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"(?:^|\n)\s*(?:FINAL_ANSWER|Final\s+Answer)\s*[:=]\s*(.+)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def _strip_markup_for_facts(raw: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub(" ", raw)
    cleaned = _DSML_OR_TOOL_XML_RE.sub(" ", cleaned)
    cleaned = re.sub(r"<[^>]{1,80}>", " ", cleaned)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_sanitized_tool_facts(
    tools_executed: Sequence[Any] | Mapping[str, Any] | None,
    *,
    max_facts_chars: int = 520,
) -> str:
    """Compile clean, markup-free `<verified_tool_facts>` block for DeepSeek escalation."""
    if not tools_executed:
        return ""
    items: list[str] = []
    if isinstance(tools_executed, Mapping):
        for k in sorted(tools_executed.keys()):
            v = tools_executed[k]
            v_str = _strip_markup_for_facts(_compact_fact_value(v, max_len=80))
            if v_str:
                items.append(f"{_strip_markup_for_facts(str(k))}={v_str}")
    elif isinstance(tools_executed, Sequence) and not isinstance(tools_executed, (str, bytes)):
        for idx, entry in enumerate(tools_executed):
            if isinstance(entry, Mapping):
                if entry.get("status") not in (None, "ok") or entry.get("ok") is False:
                    continue
                name = str(entry.get("node_id") or entry.get("tool_name") or entry.get("name") or f"t{idx + 1}")
                val = _extract_primary_answer(entry.get("output", entry.get("result", entry)))
                v_str = _strip_markup_for_facts(_compact_fact_value(val, max_len=80))
                if v_str:
                    items.append(f"{_strip_markup_for_facts(name)}={v_str}")
            else:
                v_str = _strip_markup_for_facts(_compact_fact_value(entry, max_len=80))
                if v_str:
                    items.append(f"t{idx + 1}={v_str}")

    if not items:
        return ""
    open_t = "<verified_tool_facts>\n"
    close_t = "\n</verified_tool_facts>"
    budget = max(32, int(max_facts_chars) - len(open_t) - len(close_t))
    acc_parts: list[str] = []
    used = 0
    for piece in items:
        sep = "; " if acc_parts else ""
        if used + len(sep) + len(piece) <= budget:
            acc_parts.append(piece)
            used += len(sep) + len(piece)
        else:
            break
    if not acc_parts:
        acc_parts.append(items[0][: max(4, budget - 3)] + "...")
    return f"{open_t}{'; '.join(acc_parts)}{close_t}"


def _extract_final_answer_token(visible_text: str) -> str | None:
    matches = list(_FINAL_ANSWER_RE.finditer(visible_text))
    if matches:
        return matches[-1].group(1).strip()
    boxed = list(_BOXED_RE.finditer(visible_text))
    if boxed:
        return boxed[-1].group(1).strip()
    return None


def _has_unclosed_think(text: str) -> bool:
    opens = [m.start() for m in _THINK_OPEN_RE.finditer(text)]
    closes = [m.start() for m in _THINK_CLOSE_RE.finditer(text)]
    if not opens:
        return False
    if len(opens) > len(closes):
        return True
    if closes and opens[-1] > closes[-1]:
        return True
    # Check running depth left-to-right
    events = sorted([(pos, 1) for pos in opens] + [(pos, -1) for pos in closes])
    depth = 0
    for _pos, delta in events:
        depth += delta
        if depth < 0:
            depth = 0
    return depth > 0


def _validate_finite_json_obj(obj: Any) -> bool:
    try:
        json.dumps(obj, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


class ConformalInklingCascadeCoordinator:
    """Conformal hardware-aware speculative cascade coordinator for Inkling (:18994)
    and Frontier-MoE (:18791)."""

    def __init__(
        self,
        *,
        inkling_endpoint: str = DEFAULT_INKLING_ENDPOINT,
        deepseek_endpoint: str = DEFAULT_DEEPSEEK_ENDPOINT,
        conformal_alpha: float = 0.05,
    ) -> None:
        self.inkling_endpoint = str(inkling_endpoint)
        self.deepseek_endpoint = str(deepseek_endpoint)
        self.conformal_alpha = _assert_finite_float_range(conformal_alpha, 0.001, 0.5, "conformal_alpha")

    @staticmethod
    def is_casual_prompt(prompt: str, *, track: str = "", kind: str = "") -> bool:
        t_low = str(track or "").strip().lower()
        k_low = str(kind or "").strip().lower()
        if t_low in CASUAL_GUARD_TRACKS or k_low in CASUAL_GUARD_KINDS:
            return True
        if t_low in HARD_CODE_COMPILER_TRACKS or t_low in INKLING_FIRST_STEM_TRACKS:
            return False
        if k_low in {"code", "exact_int", "exact_fraction", "float_rel", "exact_json"}:
            return False
        text = str(prompt or "").strip()
        if not text:
            return True
        if len(text) >= 600:
            return False
        if _TOOL_DECLINE_RE.search(text):
            return True
        if _TECHNICAL_TASK_RE.search(text):
            return False
        if _CASUAL_GREETING_RE.search(text):
            return True
        # Short everyday conversational question without numbers/code/technical terms
        if len(text) <= 180 and not re.search(r"\d{2,}", text) and not re.search(r"[{}\[\]<>\\]", text):
            if re.match(r"^\s*(?:what|who|why|how|tell\s+me|can\s+you|explain\s+briefly|summarize\s+briefly)\b", text, re.IGNORECASE):
                return True
        return False

    @classmethod
    def plan_conformal_cascade(
        cls,
        prompt: str,
        *,
        track: str = "",
        kind: str = "",
        prompt_chars: int = 0,
        conformal_gate_state: str = "GREEN",
        free_ram_gb: float = 170.0,
        hardware_profile: str = "cpu_haswell_xeon",
    ) -> dict[str, Any]:
        """Deterministic conformal speculative cascade planner."""
        if not isinstance(prompt, str):
            raise ZeroReprefillError(f"Field 'prompt' must be a string, got {type(prompt).__name__}.")
        if not isinstance(track, str) or len(track) > 128:
            raise ZeroReprefillError("Field 'track' must be a string <= 128 chars.")
        if not isinstance(kind, str) or len(kind) > 64:
            raise ZeroReprefillError("Field 'kind' must be a string <= 64 chars.")
        pc = _assert_int_range(prompt_chars, 0, 100_000_000, "prompt_chars")
        eff_chars = pc if pc > 0 else len(prompt)
        o18 = str(conformal_gate_state).strip().upper()
        if o18 not in VALID_CONFORMAL_GATE_STATES:
            raise ZeroReprefillError(f"Invalid conformal_gate_state {conformal_gate_state!r}; expected one of {sorted(VALID_CONFORMAL_GATE_STATES)}.")
        ram = _assert_finite_float_range(free_ram_gb, 0.0, 16_384.0, "free_ram_gb")
        hw = str(hardware_profile).strip().lower()
        if hw not in VALID_HARDWARE_PROFILES:
            raise ZeroReprefillError(
                f"Invalid hardware_profile {hardware_profile!r}; expected one of {sorted(VALID_HARDWARE_PROFILES)}."
            )

        t_low = track.strip().lower()
        k_low = kind.strip().lower()
        is_v100 = hw == "v100_4x_broadwell"
        max_tools_hw = 4 if is_v100 else 2
        low_ram_warning = ram < GIANT_ESCALATION_MIN_RAM_GB

        # Route 1: Casual chat / tool-sovereign guard -> inkling_fast_guard (0 tools, 0 DeepSeek)
        if cls.is_casual_prompt(prompt, track=t_low, kind=k_low):
            return {
                "ok": True,
                "route": "inkling_fast_guard",
                "primary_endpoint": DEFAULT_INKLING_ENDPOINT,
                "escalation_endpoint": None,
                "deepseek_calls_planned": 0,
                "max_tools": 0,
                "inject_tools": False,
                "inkling_timeout_sec": 10.0 if is_v100 else 25.0,
                "deepseek_timeout_sec": 0.0,
                "jit_brief_max_tokens": 0,
                "tool_verification_shots": 0,
                "allow_escalation": False,
                "conformal_fast_accept_allowed": True,
                "rlm_offload_recommended": False,
                "forward_facts_tag": "",
                "expected_latency_window_sec": [0.5, 4.0] if is_v100 else [2.0, 15.0],
                "hardware_profile": hw,
                "conformal_gate_state": o18,
                "free_ram_gb": ram,
                "low_ram_warning": low_ram_warning,
                "prompt_chars": eff_chars,
                "track": t_low,
                "kind": k_low,
                "reason": "casual_or_tool_sovereign_guard_fast_path",
                "owner_sovereign": owner_sovereign_contract(),
            }

        # Route 2: Hard multi-file code / compiler -> jit_brief_then_deepseek
        is_hard_code = (
            t_low in HARD_CODE_COMPILER_TRACKS
            or (k_low == "code" and (eff_chars >= 1500 or bool(_HARD_CODE_SIGNAL_RE.search(prompt))))
        )
        if is_hard_code:
            return {
                "ok": True,
                "route": "jit_brief_then_deepseek",
                "primary_endpoint": DEFAULT_INKLING_ENDPOINT,
                "escalation_endpoint": DEFAULT_DEEPSEEK_ENDPOINT,
                "deepseek_calls_planned": 1,
                "max_tools": max_tools_hw,
                "inject_tools": True,
                "inkling_timeout_sec": 6.0 if is_v100 else 30.0,
                "deepseek_timeout_sec": 120.0 if is_v100 else 180.0,
                "jit_brief_max_tokens": 120,
                "tool_verification_shots": 1,
                "allow_escalation": not low_ram_warning,
                "conformal_fast_accept_allowed": False,
                "rlm_offload_recommended": eff_chars >= DEFAULT_RLM_MIN_TRIGGER_CHARS,
                "forward_facts_tag": "<verified_tool_facts>",
                "expected_latency_window_sec": [8.0, 30.0] if is_v100 else [65.0, 175.0],
                "hardware_profile": hw,
                "conformal_gate_state": o18,
                "free_ram_gb": ram,
                "low_ram_warning": low_ram_warning,
                "prompt_chars": eff_chars,
                "track": t_low,
                "kind": k_low,
                "reason": "hard_multifile_code_or_compiler_jit_brief_to_deepseek",
                "owner_sovereign": owner_sovereign_contract(),
            }

        # Route 3: Fast/medium STEM, math, formal, physics, bio/chem, distributed, control, RLM long-context
        rlm_recommended = eff_chars >= DEFAULT_RLM_MIN_TRIGGER_CHARS or t_low == "long_context_rlm_evolve"
        fast_accept_allowed = o18 == "GREEN"
        return {
            "ok": True,
            "route": "inkling_first_verify_else_escalate",
            "primary_endpoint": DEFAULT_INKLING_ENDPOINT,
            "escalation_endpoint": DEFAULT_DEEPSEEK_ENDPOINT,
            "deepseek_calls_planned": 0 if fast_accept_allowed else 1,
            "max_tools": max_tools_hw,
            "inject_tools": True,
            "inkling_timeout_sec": 20.0 if is_v100 else 75.0,
            "deepseek_timeout_sec": 110.0 if is_v100 else 165.0,
            "jit_brief_max_tokens": 0,
            "tool_verification_shots": 1,
            "allow_escalation": not low_ram_warning,
            "conformal_fast_accept_allowed": fast_accept_allowed,
            "rlm_offload_recommended": rlm_recommended,
            "forward_facts_tag": "<verified_tool_facts>",
            "accept_criteria": {
                "finite_valid_answer": True,
                "zero_raw_dsml_xml": True,
                "zero_unclosed_think": True,
                "conformal_gate_state_required": "GREEN",
            },
            "expected_latency_window_sec": [2.0, 10.0] if is_v100 else [20.0, 55.0],
            "hardware_profile": hw,
            "conformal_gate_state": o18,
            "free_ram_gb": ram,
            "low_ram_warning": low_ram_warning,
            "prompt_chars": eff_chars,
            "track": t_low,
            "kind": k_low,
            "reason": (
                "rlm_offloaded_inkling_first_verify_else_escalate"
                if rlm_recommended
                else "stem_inkling_first_verify_else_escalate"
            ),
            "owner_sovereign": owner_sovereign_contract(),
        }

    @staticmethod
    def inspect_candidate_for_escalation(
        text: Any,
        *,
        kind: str = "",
        tools_executed: Sequence[Any] | Mapping[str, Any] | None = None,
        elapsed_sec: float = 0.0,
        timed_out: bool = False,
        conformal_gate_state: str = "GREEN",
        max_facts_chars: int = 520,
    ) -> tuple[bool, str, str]:
        """Inspect a speculative Inkling candidate and decide whether to escalate to DeepSeek (:18791).

        Returns `(should_escalate, reason, sanitized_facts)`.
        """
        _assert_bool(timed_out, "timed_out")
        _assert_finite_float_range(elapsed_sec, 0.0, 86_400.0, "elapsed_sec")
        o18 = str(conformal_gate_state or "GREEN").strip().upper()
        if o18 not in VALID_CONFORMAL_GATE_STATES:
            raise ZeroReprefillError(f"Invalid conformal_gate_state {conformal_gate_state!r}.")
        sanitized_facts = _build_sanitized_tool_facts(tools_executed, max_facts_chars=max_facts_chars)

        if timed_out:
            return True, "candidate_timed_out", sanitized_facts

        if not isinstance(text, str) or not text.strip():
            return True, "empty_candidate_text", sanitized_facts

        # 1. Raw DSML / tool-call XML tag leak check
        if _DSML_OR_TOOL_XML_RE.search(text):
            return True, "raw_dsml_or_tool_xml_leak", sanitized_facts

        # 2. Unclosed <think> tag check
        if _has_unclosed_think(text):
            return True, "unclosed_think_tag", sanitized_facts

        visible = _THINK_BLOCK_RE.sub("", text).strip()
        if not visible:
            return True, "empty_after_think_strip", sanitized_facts

        # 3. Conformal-Gate conformal confidence gate
        if o18 != "GREEN":
            return True, f"conformal_gate_not_green:{o18}", sanitized_facts

        # 4. Required output format validation by kind
        k_low = str(kind or "").strip().lower()
        if k_low in ("exact_int", "int", "integer"):
            tok = _extract_final_answer_token(visible)
            if tok is None:
                return True, "missing_final_answer_for_exact_int", sanitized_facts
            cleaned = tok.strip().strip("`$., ")
            if not re.match(r"^[+-]?\d+$", cleaned):
                return True, "invalid_exact_int_format", sanitized_facts

        elif k_low in ("exact_fraction", "fraction", "rational"):
            tok = _extract_final_answer_token(visible)
            if tok is None:
                return True, "missing_final_answer_for_exact_fraction", sanitized_facts
            cleaned = tok.strip().strip("`$ ")
            if not re.match(r"^[+-]?\d+(?:\s*/\s*[+-]?\d+)?$", cleaned):
                return True, "invalid_exact_fraction_format", sanitized_facts
            try:
                Fraction(cleaned.replace(" ", ""))
            except (ValueError, ZeroDivisionError):
                return True, "invalid_exact_fraction_value", sanitized_facts

        elif k_low in ("float_rel", "float", "numeric"):
            tok = _extract_final_answer_token(visible)
            if tok is None:
                return True, "missing_final_answer_for_float", sanitized_facts
            cleaned = tok.strip().strip("`$ ")
            # Allow trailing punctuation or units after leading number token
            m_num = re.match(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)(?:$|\s|[,;)])", cleaned)
            if not m_num:
                return True, "invalid_finite_float_format", sanitized_facts
            try:
                fval = float(m_num.group(1))
            except ValueError:
                return True, "invalid_finite_float_value", sanitized_facts
            if not math.isfinite(fval):
                return True, "non_finite_float_answer", sanitized_facts

        elif k_low in ("exact_json", "json"):
            tok = _extract_final_answer_token(visible)
            candidates: list[str] = []
            if tok is not None:
                candidates.append(tok)
            for lang, body in _FENCED_BLOCK_RE.findall(visible):
                if lang.strip().lower() in ("json", ""):
                    candidates.append(body.strip())
            candidates.append(visible)
            parsed_ok = False
            for cand in candidates:
                try:
                    obj = json.loads(cand)
                except Exception:
                    continue
                if isinstance(obj, (dict, list)) and _validate_finite_json_obj(obj):
                    parsed_ok = True
                    break
            if not parsed_ok:
                return True, "missing_or_invalid_exact_json", sanitized_facts

        elif k_low in ("exact_str", "string"):
            tok = _extract_final_answer_token(visible)
            if not tok:
                return True, "missing_final_answer_for_exact_str", sanitized_facts

        elif k_low in ("code", "python", "python_code"):
            blocks = _FENCED_BLOCK_RE.findall(visible)
            py_candidates = [body for lang, body in blocks if lang.strip().lower() in ("python", "py", "")]
            if not py_candidates:
                return True, "missing_python_code_block", sanitized_facts
            valid_py = False
            for code_body in py_candidates:
                stripped = code_body.strip()
                if not stripped:
                    continue
                try:
                    ast.parse(stripped)
                    valid_py = True
                    break
                except SyntaxError:
                    continue
            if not valid_py:
                return True, "invalid_python_syntax_in_code_block", sanitized_facts

        else:
            # Generic check: if FINAL_ANSWER is present, reject explicit NaN/Inf tokens
            tok = _extract_final_answer_token(visible)
            if tok is not None and re.match(r"^[+-]?(?:nan|inf|infinity)$", tok.strip(), re.IGNORECASE):
                return True, "non_finite_final_answer", sanitized_facts

        return False, "accepted_conformal_green", sanitized_facts


# Module-level required convenience entrypoints
plan_conformal_cascade = ConformalInklingCascadeCoordinator.plan_conformal_cascade
inspect_candidate_for_escalation = ConformalInklingCascadeCoordinator.inspect_candidate_for_escalation


# ---------------------------------------------------------------------------
# Pillar 4: OpenAI Tool Schema, Fail-Closed Dispatcher & SHA-256 Certification
# ---------------------------------------------------------------------------

ZERO_REPREFILL_TOOL_DAG_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #125 / Super-Engine #79: Zero-Re-Prefill Parallel Tool-DAG Executor, "
            "Pure-Deterministic Subprocess Map-Reduce Long-Context Offloader, and "
            "Conformal Inkling-First Speculative Cascade Coordinator."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Operation to execute.",
                },
                "prompt": {
                    "type": "string",
                    "description": "User prompt or structured long-context payload (never mutated).",
                },
                "nodes": {
                    "type": "array",
                    "description": "Explicit Tool-DAG node list [{node_id, tool_name, payload, deps, timeout_sec, consistency_group}].",
                    "items": {"type": "object"},
                },
                "max_workers": {
                    "type": "integer",
                    "description": "Parallel worker threads for DAG layers or RLM chunks (1..8).",
                },
                "max_cert_chars": {
                    "type": "integer",
                    "description": "Max characters for <verified_tool_certificate> (160..600).",
                },
                "max_digest_chars": {
                    "type": "integer",
                    "description": "Max characters for [VERIFIED RLM STRUCTURAL DIGEST] (120..2000, default 480).",
                },
                "min_trigger_chars": {
                    "type": "integer",
                    "description": "Minimum prompt length to trigger RLM offloader (default 3500).",
                },
                "use_subprocess": {
                    "type": "boolean",
                    "description": "Run RLM map-reduce in an isolated shell=False subprocess.",
                },
                "track": {"type": "string", "description": "Benchmark or workload track identifier."},
                "kind": {"type": "string", "description": "Expected answer format kind (exact_int, exact_json, code, etc.)."},
                "prompt_chars": {"type": "integer", "description": "Optional precomputed prompt length."},
                "conformal_gate_state": {
                    "type": "string",
                    "enum": ["GREEN", "YELLOW", "RED"],
                    "description": "Conformal Conformal-Gate confidence state.",
                },
                "free_ram_gb": {"type": "number", "description": "Available host RAM in GB."},
                "hardware_profile": {
                    "type": "string",
                    "enum": sorted(VALID_HARDWARE_PROFILES),
                    "description": "Hardware latency calibration profile.",
                },
                "candidate_text": {"type": "string", "description": "Speculative Inkling output to inspect for escalation."},
                "tools_executed": {
                    "type": "array",
                    "description": "Executed tool fact records to sanitize for DeepSeek escalation.",
                    "items": {"type": "object"},
                },
                "elapsed_sec": {"type": "number", "description": "Elapsed seconds for candidate generation."},
                "timed_out": {"type": "boolean", "description": "Whether speculative attempt timed out."},
                "out_path": {"type": "string", "description": "Optional audits/*.json output path for certification."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}

OPENAI_ZERO_REPREFILL_TOOL_DAG_TOOL_SCHEMA: dict[str, Any] = ZERO_REPREFILL_TOOL_DAG_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ZERO_REPREFILL_TOOL_DAG_SCHEMA)


def _run_full_pipeline(sub_params: Mapping[str, Any]) -> dict[str, Any]:
    prompt = sub_params.get("prompt", "")
    if not isinstance(prompt, str):
        raise ZeroReprefillError("Field 'prompt' must be a string.")
    track = str(sub_params.get("track", ""))
    kind = str(sub_params.get("kind", ""))
    prompt_chars = sub_params.get("prompt_chars", 0)
    conformal_gate_state = str(sub_params.get("conformal_gate_state", "GREEN"))
    free_ram_gb = sub_params.get("free_ram_gb", 170.0)
    hardware_profile = str(sub_params.get("hardware_profile", "cpu_haswell_xeon"))
    max_digest_chars = sub_params.get("max_digest_chars", DEFAULT_RLM_MAX_DIGEST_CHARS)
    use_subprocess = _assert_bool(sub_params.get("use_subprocess", False), "use_subprocess")
    max_workers = sub_params.get("max_workers", DEFAULT_DAG_WORKERS)
    max_cert_chars = sub_params.get("max_cert_chars", DEFAULT_CERT_MAX_CHARS)

    cascade_plan = plan_conformal_cascade(
        prompt,
        track=track,
        kind=kind,
        prompt_chars=prompt_chars,
        conformal_gate_state=conformal_gate_state,
        free_ram_gb=free_ram_gb,
        hardware_profile=hardware_profile,
    )

    rlm_digest = extract_structured_rlm_context_digest(
        prompt,
        max_digest_chars=max_digest_chars,
        use_subprocess=use_subprocess,
        max_workers=max_workers,
    )

    dag_result: dict[str, Any] | None = None
    if cascade_plan["route"] != "inkling_fast_guard":
        executor = CompiledToolDAGExecutor(max_workers=max_workers)
        explicit_nodes = sub_params.get("nodes")
        if explicit_nodes is not None:
            dag_result = executor.execute_dag(explicit_nodes, max_workers=max_workers, max_cert_chars=max_cert_chars)
        else:
            planned = executor.plan_dag_from_prompt(prompt)
            if planned:
                dag_result = executor.execute_dag(planned, max_workers=max_workers, max_cert_chars=max_cert_chars)

    escalation_inspection: dict[str, Any] | None = None
    if "candidate_text" in sub_params:
        tools_exec = sub_params.get("tools_executed")
        if tools_exec is None and dag_result is not None:
            tools_exec = list(dag_result["node_results"].values())
        should_esc, reason, facts = inspect_candidate_for_escalation(
            sub_params.get("candidate_text"),
            kind=kind,
            tools_executed=tools_exec,
            elapsed_sec=sub_params.get("elapsed_sec", 0.0),
            timed_out=_assert_bool(sub_params.get("timed_out", False), "timed_out"),
            conformal_gate_state=conformal_gate_state,
        )
        escalation_inspection = {
            "should_escalate": should_esc,
            "reason": reason,
            "sanitized_facts": facts,
        }

    return {
        "ok": True,
        "cascade_plan": cascade_plan,
        "rlm_offload": rlm_digest,
        "dag_execution": dag_result,
        "escalation_inspection": escalation_inspection,
        "owner_sovereign": owner_sovereign_contract(),
    }


def dispatch_zero_reprefill_tool_dag(payload: Any = _PAYLOAD_UNSET) -> dict[str, Any]:
    """Fail-closed standalone oracle dispatcher for Tool #125 / Super-Engine #79."""
    action_name = ""
    try:
        if payload is _PAYLOAD_UNSET:
            raise ZeroReprefillError("Missing required argument 'payload' (dict or JSON object string).")
        if payload is None:
            raise ZeroReprefillError("Explicit payload=None is forbidden; pass a JSON object with 'action'.")

        if isinstance(payload, str):
            raw_bytes = len(payload.encode("utf-8", errors="ignore"))
            if raw_bytes > MAX_JSON_ARG_BYTES:
                raise ZeroReprefillError(f"JSON input exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).")
            if not payload.strip():
                raise ZeroReprefillError("Empty JSON string is forbidden.")
            parsed_root = json.loads(payload)
        elif isinstance(payload, Mapping):
            parsed_root = dict(payload)
        else:
            raise ZeroReprefillError(f"Payload must be a dict or JSON object string, got {type(payload).__name__}.")

        if not isinstance(parsed_root, dict):
            raise ZeroReprefillError("Root payload must decode to a JSON object.")

        _validate_input_tree(parsed_root)

        raw_action = parsed_root.get("action")
        raw_mode = parsed_root.get("mode")
        if raw_action is not None and raw_mode is not None:
            if not isinstance(raw_action, str) or not isinstance(raw_mode, str):
                raise ZeroReprefillError("Fields 'action' and 'mode' must be strings.")
            if raw_action.strip() != raw_mode.strip():
                raise ZeroReprefillError(f"Conflicting 'action' ({raw_action!r}) and 'mode' ({raw_mode!r}).")
            chosen = raw_action
        elif raw_action is not None:
            chosen = raw_action
        elif raw_mode is not None:
            chosen = raw_mode
        else:
            raise ZeroReprefillError("Missing required string field 'action'.")

        if not isinstance(chosen, str) or not chosen.strip() or len(chosen) > 128:
            raise ZeroReprefillError("Field 'action' must be a non-empty string (<= 128 chars).")
        action_name = chosen.strip()
        if action_name not in VALID_ACTIONS:
            raise ZeroReprefillError(f"Unknown action {action_name!r}. Valid actions: {list(VALID_ACTIONS)}")

        if "params" in parsed_root:
            sub_raw = parsed_root["params"]
            if sub_raw is None:
                raise ZeroReprefillError("Explicit nested params=None is forbidden.")
            extra_top = set(parsed_root.keys()) - {"action", "mode", "params"}
            if extra_top:
                raise ZeroReprefillError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}")
            if isinstance(sub_raw, str):
                if len(sub_raw.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    raise ZeroReprefillError("Nested params JSON exceeds MAX_JSON_ARG_BYTES.")
                sub_params = json.loads(sub_raw) if sub_raw.strip() else {}
            elif isinstance(sub_raw, Mapping):
                sub_params = dict(sub_raw)
            else:
                raise ZeroReprefillError(f"Nested 'params' must be a JSON object, got {type(sub_raw).__name__}.")
            if not isinstance(sub_params, dict):
                raise ZeroReprefillError("Nested 'params' must decode to a JSON object.")
            _validate_input_tree(sub_params)
        else:
            sub_params = {k: v for k, v in parsed_root.items() if k not in ("action", "mode")}

        # Enforce non-RLM size limit on prompt when action is not RLM/pipeline
        if action_name not in ("extract_rlm_digest", "run_full_pipeline"):
            if isinstance(sub_params.get("prompt"), str) and len(sub_params["prompt"]) > MAX_PROMPT_CHARS_STANDARD:
                raise ZeroReprefillError(f"Prompt exceeds MAX_PROMPT_CHARS_STANDARD ({MAX_PROMPT_CHARS_STANDARD}).")

        if action_name == "plan_dag":
            allowed = frozenset({"prompt", "nodes", "max_nodes"})
            _reject_unknown_keys(sub_params, allowed, action_name)
            if "nodes" in sub_params:
                layers = CompiledToolDAGExecutor.topological_layers(sub_params["nodes"])
                planned_nodes = [n.to_dict() for layer in layers for n in layer]
            elif "prompt" in sub_params:
                if not isinstance(sub_params["prompt"], str):
                    raise ZeroReprefillError("Field 'prompt' must be a string.")
                max_n = _assert_int_range(sub_params.get("max_nodes", 8), 1, MAX_DAG_NODES, "max_nodes")
                nodes_list = CompiledToolDAGExecutor.plan_dag_from_prompt(sub_params["prompt"], max_nodes=max_n)
                layers = CompiledToolDAGExecutor.topological_layers(nodes_list)
                planned_nodes = [n.to_dict() for n in nodes_list]
            else:
                raise ZeroReprefillError("Action 'plan_dag' requires either 'nodes' or 'prompt'.")
            res = {
                "ok": True,
                "action": action_name,
                "acyclic": True,
                "node_count": len(planned_nodes),
                "layer_count": len(layers),
                "topological_layers": [[n.node_id for n in layer] for layer in layers],
                "nodes": planned_nodes,
                "owner_sovereign": owner_sovereign_contract(),
            }

        elif action_name == "execute_dag":
            allowed = frozenset({"prompt", "nodes", "max_workers", "rel_tol", "abs_tol", "max_cert_chars", "sheaf_seed"})
            _reject_unknown_keys(sub_params, allowed, action_name)
            if "nodes" not in sub_params and "prompt" not in sub_params:
                raise ZeroReprefillError("Action 'execute_dag' requires either 'nodes' or 'prompt'.")
            mw = sub_params.get("max_workers", DEFAULT_DAG_WORKERS)
            seed = sub_params.get("sheaf_seed", DEFAULT_SHEAF_SEED)
            executor = CompiledToolDAGExecutor(max_workers=mw, sheaf_seed=seed)
            target = sub_params["nodes"] if "nodes" in sub_params else sub_params["prompt"]
            if "nodes" not in sub_params and not isinstance(target, str):
                raise ZeroReprefillError("Field 'prompt' must be a string.")
            res = executor.execute_dag(
                target,
                max_workers=mw,
                rel_tol=_assert_finite_float_range(sub_params.get("rel_tol", 1e-6), 0.0, 1.0, "rel_tol"),
                abs_tol=_assert_finite_float_range(sub_params.get("abs_tol", 1e-9), 0.0, 1e6, "abs_tol"),
                max_cert_chars=sub_params.get("max_cert_chars", DEFAULT_CERT_MAX_CHARS),
            )
            res["action"] = action_name

        elif action_name == "extract_rlm_digest":
            allowed = frozenset({
                "prompt", "max_digest_chars", "min_trigger_chars", "chunk_chars",
                "max_workers", "use_subprocess", "subprocess_timeout_sec",
            })
            _reject_unknown_keys(sub_params, allowed, action_name)
            if "prompt" not in sub_params:
                raise ZeroReprefillError("Action 'extract_rlm_digest' requires string field 'prompt'.")
            res = extract_structured_rlm_context_digest(
                sub_params["prompt"],
                max_digest_chars=sub_params.get("max_digest_chars", DEFAULT_RLM_MAX_DIGEST_CHARS),
                min_trigger_chars=sub_params.get("min_trigger_chars", DEFAULT_RLM_MIN_TRIGGER_CHARS),
                chunk_chars=sub_params.get("chunk_chars", DEFAULT_RLM_CHUNK_CHARS),
                max_workers=sub_params.get("max_workers", DEFAULT_DAG_WORKERS),
                use_subprocess=sub_params.get("use_subprocess", False),
                subprocess_timeout_sec=sub_params.get("subprocess_timeout_sec", 10.0),
            )
            res["action"] = action_name

        elif action_name == "plan_cascade":
            allowed = frozenset({
                "prompt", "track", "kind", "prompt_chars", "conformal_gate_state",
                "free_ram_gb", "hardware_profile",
            })
            _reject_unknown_keys(sub_params, allowed, action_name)
            if "prompt" not in sub_params:
                raise ZeroReprefillError("Action 'plan_cascade' requires string field 'prompt'.")
            res = plan_conformal_cascade(
                sub_params["prompt"],
                track=sub_params.get("track", ""),
                kind=sub_params.get("kind", ""),
                prompt_chars=sub_params.get("prompt_chars", 0),
                conformal_gate_state=sub_params.get("conformal_gate_state", "GREEN"),
                free_ram_gb=sub_params.get("free_ram_gb", 170.0),
                hardware_profile=sub_params.get("hardware_profile", "cpu_haswell_xeon"),
            )
            res["action"] = action_name

        elif action_name == "inspect_candidate":
            allowed = frozenset({
                "candidate_text", "text", "kind", "tools_executed",
                "elapsed_sec", "timed_out", "conformal_gate_state", "max_facts_chars",
            })
            _reject_unknown_keys(sub_params, allowed, action_name)
            cand_txt = sub_params.get("candidate_text", sub_params.get("text"))
            if "candidate_text" not in sub_params and "text" not in sub_params:
                raise ZeroReprefillError("Action 'inspect_candidate' requires 'candidate_text' (or 'text').")
            should_esc, reason, sanitized_facts = inspect_candidate_for_escalation(
                cand_txt,
                kind=sub_params.get("kind", ""),
                tools_executed=sub_params.get("tools_executed"),
                elapsed_sec=sub_params.get("elapsed_sec", 0.0),
                timed_out=sub_params.get("timed_out", False),
                conformal_gate_state=sub_params.get("conformal_gate_state", "GREEN"),
                max_facts_chars=_assert_int_range(sub_params.get("max_facts_chars", 520), 64, 1024, "max_facts_chars"),
            )
            res = {
                "ok": True,
                "action": action_name,
                "should_escalate": should_esc,
                "reason": reason,
                "sanitized_facts": sanitized_facts,
                "owner_sovereign": owner_sovereign_contract(),
            }

        elif action_name == "run_full_pipeline":
            allowed = frozenset({
                "prompt", "nodes", "track", "kind", "prompt_chars", "conformal_gate_state",
                "free_ram_gb", "hardware_profile", "max_digest_chars", "use_subprocess",
                "max_workers", "max_cert_chars", "candidate_text", "tools_executed",
                "elapsed_sec", "timed_out",
            })
            _reject_unknown_keys(sub_params, allowed, action_name)
            if "prompt" not in sub_params:
                raise ZeroReprefillError("Action 'run_full_pipeline' requires string field 'prompt'.")
            res = _run_full_pipeline(sub_params)
            res["action"] = action_name

        else:  # certify
            allowed = frozenset({"out_path"})
            _reject_unknown_keys(sub_params, allowed, action_name)
            safe_out = _validate_safe_audits_out_path(sub_params.get("out_path"))
            receipt = certify_zero_reprefill_tool_dag(out_path=safe_out)
            res = {
                "ok": bool(receipt["payload"]["all_invariants_passed"]),
                "action": action_name,
                "receipt": receipt,
                "owner_sovereign": owner_sovereign_contract(),
            }

        res["tool_name"] = TOOL_NAME
        res["tool_number"] = TOOL_NUMBER
        res["engine_number"] = ENGINE_NUMBER
        res["schema_version"] = SCHEMA_VERSION
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except DAGCycleError as exc:
        return _error_response(
            str(exc),
            action=action_name,
            error_code="DAG_CYCLE_ERROR",
            extra={"acyclic": False, "cycle_witness": list(exc.cycle)},
        )
    except (ZeroReprefillError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, error_code="VALIDATION_ERROR")


run_zero_reprefill_tool_dag_and_rlm_offloader = dispatch_zero_reprefill_tool_dag
run_tool = dispatch_zero_reprefill_tool_dag
execute_tool = dispatch_zero_reprefill_tool_dag


# ---------------------------------------------------------------------------
# Self-Certification Suite (16 Non-Vacuous Invariants + SHA-256 Receipt)
# ---------------------------------------------------------------------------

def _generate_synthetic_100kb_jsonl() -> tuple[str, dict[str, Any]]:
    """Deterministic 100KB+ JSONL telemetry corpus for exact map-reduce self-certification."""
    lines: list[str] = ["Analyze the following service telemetry JSONL ledger and compute exact totals by status."]
    expected_total_amount = Decimal(0)
    expected_err_amount = Decimal(0)
    expected_ok_count = 0
    expected_err_count = 0
    regions = ("us-east", "eu-west", "ap-south")
    services = ("billing", "auth", "compute", "storage")
    n_rows = 900
    for i in range(n_rows):
        status = "err" if (i % 5 == 0) else "ok"
        amt = Decimal(f"{10 + (i % 40)}.{(i * 7) % 100:02d}")
        lat = 15 + (i % 120)
        expected_total_amount += amt
        if status == "err":
            expected_err_amount += amt
            expected_err_count += 1
        else:
            expected_ok_count += 1
        rec: dict[str, Any] = {
            "seq": i,
            "status": status,
            "region": regions[i % len(regions)],
            "service": services[i % len(services)],
            "amount": str(amt),
            "latency_ms": lat,
            "trace": f"SVC-COMMON-00{(i % 3) + 1}",
        }
        if i == 451:
            rec["incident_id"] = "INC-9F4A2C8B7E"
        lines.append(json.dumps(rec, sort_keys=True))
    text = "\n".join(lines)
    return text, {
        "n_rows": n_rows,
        "total_amount": _fmt_decimal_compact(expected_total_amount),
        "err_amount": _fmt_decimal_compact(expected_err_amount),
        "ok_count": expected_ok_count,
        "err_count": expected_err_count,
        "needle": "INC-9F4A2C8B7E",
    }


def _generate_synthetic_csv_and_kv() -> tuple[str, str, dict[str, Any]]:
    csv_lines = ["Analyze this ledger CSV.", "account,status,region,amount,units"]
    csv_sum = Decimal(0)
    for i in range(240):
        amt = Decimal(f"{5 + (i % 25)}.{(i % 4) * 25:02d}")
        csv_sum += amt
        csv_lines.append(f"acct_{i % 4},{'settled' if i % 3 else 'pending'},us-west,{amt},{1 + (i % 5)}")
    csv_text = "\n".join(csv_lines)

    kv_lines = ["Inspect KV telemetry below."]
    kv_sum = Decimal(0)
    for i in range(220):
        cost = Decimal(f"{2 + (i % 15)}.5")
        kv_sum += cost
        lvl = "ERROR" if i % 4 == 0 else "INFO"
        kv_lines.append(f"ts=2026-12-20T00:{i % 60:02d}:00Z level={lvl} service=worker_{i % 3} cost={cost} retries={i % 3}")
    kv_text = "\n".join(kv_lines)
    return csv_text, kv_text, {
        "csv_sum": _fmt_decimal_compact(csv_sum),
        "kv_sum": _fmt_decimal_compact(kv_sum),
    }


def certify_zero_reprefill_tool_dag(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run all 16 non-vacuous certification invariants and emit a SHA-256 sealed receipt."""
    t0 = time.perf_counter()
    invariants: list[dict[str, Any]] = []

    def _record(inv_id: str, passed: bool, detail: dict[str, Any]) -> None:
        invariants.append({"id": inv_id, "passed": bool(passed), "detail": _sanitize_for_strict_json(detail)})

    # 1. Kahn topological layers exactness
    diamond_nodes = [
        {"node_id": "a", "tool_name": "math_expr_eval", "payload": {"expression": "6 * 7"}, "deps": []},
        {"node_id": "b", "tool_name": "math_expr_eval", "payload": {"expression": "3 * 14"}, "deps": []},
        {"node_id": "c", "tool_name": "math_expr_eval", "payload": {"expression": "x + y", "variables": {"x": "$ref:a.value", "y": "$ref:b.value"}}, "deps": ["a", "b"]},
        {"node_id": "d", "tool_name": "cross_check_verify", "payload": {"values": ["$ref:a.value", "$ref:b.value"]}, "deps": ["a", "b"]},
        {"node_id": "e", "tool_name": "compose_facts", "payload": {"label": "final"}, "deps": ["c", "d"]},
    ]
    layers = CompiledToolDAGExecutor.topological_layers(diamond_nodes)
    layer_names = [[n.node_id for n in layer] for layer in layers]
    _record(
        "dag_kahn_topological_layers_exact",
        layer_names == [["a", "b"], ["c", "d"], ["e"]],
        {"layers": layer_names},
    )

    # 2. Cycle rejection with exact witness
    cyclic_3 = [
        {"node_id": "n1", "tool_name": "math_expr_eval", "payload": {"expression": "1"}, "deps": ["n3"]},
        {"node_id": "n2", "tool_name": "math_expr_eval", "payload": {"expression": "2"}, "deps": ["n1"]},
        {"node_id": "n3", "tool_name": "math_expr_eval", "payload": {"expression": "3"}, "deps": ["n2"]},
    ]
    cyc_resp = dispatch_zero_reprefill_tool_dag({"action": "plan_dag", "nodes": cyclic_3})
    witness = cyc_resp.get("cycle_witness", [])
    cyc_ok = (
        cyc_resp.get("ok") is False
        and cyc_resp.get("error_code") == "DAG_CYCLE_ERROR"
        and len(witness) == 4
        and witness[0] == witness[-1]
        and set(witness[:-1]) == {"n1", "n2", "n3"}
    )
    _record("dag_cycle_rejection_with_exact_witness", cyc_ok, {"error_code": cyc_resp.get("error_code"), "cycle_witness": witness})

    # 3. Real parallel execution speedup across 4 independent nodes
    def _timed_worker(pl: dict[str, Any], _up: dict[str, Any]) -> dict[str, Any]:
        time.sleep(float(pl.get("delay", 0.04)))
        return {"ok": True, "value": int(pl.get("val", 1))}

    par_exec = CompiledToolDAGExecutor(tool_registry={"sleep_worker": _timed_worker}, max_workers=4)
    par_nodes = [
        {"node_id": f"w{i}", "tool_name": "sleep_worker", "payload": {"delay": 0.045, "val": i * 10}, "deps": []}
        for i in range(4)
    ]
    par_res = par_exec.execute_dag(par_nodes, max_workers=4)
    speedup = float(par_res["timing"]["parallel_speedup"])
    _record(
        "dag_parallel_execution_speedup",
        par_res["all_nodes_succeeded"] and speedup >= 2.0,
        {"parallel_speedup": speedup, "total_wall_ms": par_res["timing"]["total_wall_ms"], "sum_node_ms": par_res["timing"]["sum_node_elapsed_ms"]},
    )

    # 4. Per-node timeout & error isolation
    def _slow_or_boom(pl: dict[str, Any], _up: dict[str, Any]) -> dict[str, Any]:
        mode = pl.get("mode", "ok")
        if mode == "sleep":
            time.sleep(0.35)
            return {"ok": True, "value": 999}
        if mode == "fail":
            raise RuntimeError("injected_fault")
        return {"ok": True, "value": 7}

    iso_exec = CompiledToolDAGExecutor(tool_registry={"fault_tool": _slow_or_boom}, max_workers=4)
    iso_res = iso_exec.execute_dag([
        {"node_id": "good", "tool_name": "fault_tool", "payload": {"mode": "ok"}, "deps": [], "timeout_sec": 1.0},
        {"node_id": "slow", "tool_name": "fault_tool", "payload": {"mode": "sleep"}, "deps": [], "timeout_sec": 0.05},
        {"node_id": "boom", "tool_name": "fault_tool", "payload": {"mode": "fail"}, "deps": [], "timeout_sec": 1.0},
        {"node_id": "child", "tool_name": "compose_facts", "payload": {}, "deps": ["good", "boom"], "timeout_sec": 1.0},
    ])
    nr = iso_res["node_results"]
    iso_ok = (
        nr["good"]["status"] == "ok"
        and nr["slow"]["status"] == "timeout"
        and nr["boom"]["status"] == "error"
        and nr["child"]["status"] == "skipped_upstream_error"
        and iso_res["timing"]["total_wall_ms"] < 260.0
    )
    _record(
        "dag_per_node_timeout_and_error_isolation",
        iso_ok,
        {k: nr[k]["status"] for k in ("good", "slow", "boom", "child")},
    )

    # 5. Sheaf hypergraph consensus & 9:1 culprit localization (k=4)
    std_exec = CompiledToolDAGExecutor(max_workers=4)
    agree_res = std_exec.execute_dag([
        {"node_id": "s1", "tool_name": "math_expr_eval", "payload": {"expression": "6 * 7"}, "consistency_group": "ans"},
        {"node_id": "s2", "tool_name": "math_expr_eval", "payload": {"expression": "84 / 2"}, "consistency_group": "ans"},
        {"node_id": "s3", "tool_name": "math_expr_eval", "payload": {"expression": "40 + 2"}, "consistency_group": "ans"},
        {"node_id": "s4", "tool_name": "math_expr_eval", "payload": {"expression": "50 - 8"}, "consistency_group": "ans"},
    ])
    conflict_res = std_exec.execute_dag([
        {"node_id": "s1", "tool_name": "math_expr_eval", "payload": {"expression": "6 * 7"}, "consistency_group": "ans"},
        {"node_id": "s2", "tool_name": "math_expr_eval", "payload": {"expression": "84 / 2"}, "consistency_group": "ans"},
        {"node_id": "s3", "tool_name": "math_expr_eval", "payload": {"expression": "40 + 2"}, "consistency_group": "ans"},
        {"node_id": "s4", "tool_name": "math_expr_eval", "payload": {"expression": "999"}, "consistency_group": "ans"},
    ])
    sheaf_a = agree_res["sheaf_consistency"]
    sheaf_c = conflict_res["sheaf_consistency"]
    he_c = sheaf_c["hyperedges"][0] if sheaf_c["hyperedges"] else {}
    sheaf_ok = (
        sheaf_a["consistent"] is True
        and sheaf_a["sheaf_energy"] < 1e-10
        and sheaf_a["energy_identity_error"] < 1e-9
        and sheaf_c["consistent"] is False
        and sheaf_c["sheaf_energy"] > 1e-3
        and "s4" in sheaf_c["culprit_nodes"]
        and he_c.get("culprit_node") == "s4"
        and abs(float(he_c.get("culprit_contrast_ratio", 0.0)) - 9.0) < 1e-3
    )
    _record(
        "dag_sheaf_hypergraph_consensus_and_culprit",
        sheaf_ok,
        {
            "engine": sheaf_a["engine"],
            "agree_energy": sheaf_a["sheaf_energy"],
            "conflict_energy": sheaf_c["sheaf_energy"],
            "culprit": he_c.get("culprit_node"),
            "contrast_ratio": he_c.get("culprit_contrast_ratio"),
        },
    )

    # 6. Compact <verified_tool_certificate> cap & SHA-256 provenance
    dia_res = std_exec.execute_dag(diamond_nodes)
    cmeta = dia_res["certificate_metadata"]
    ctext = dia_res["verified_tool_certificate"]
    cert_ok = (
        ctext.startswith("<verified_tool_certificate>")
        and ctext.endswith("</verified_tool_certificate>")
        and cmeta["certificate_chars"] <= 600
        and cmeta["approx_tokens"] <= 150
        and len(cmeta["provenance_sha256"]) == 64
        and dia_res["node_results"]["c"]["output"]["value"] == 84
    )
    _record("verified_tool_certificate_compact_and_signed", cert_ok, cmeta)

    # 7. 100KB+ JSONL exact map-reduce offloader
    jsonl_text, j_exp = _generate_synthetic_100kb_jsonl()
    rlm_j = extract_structured_rlm_context_digest(jsonl_text, max_digest_chars=480)
    rlm_j_ok = (
        len(jsonl_text) >= 100_000
        and rlm_j["triggered"] is True
        and rlm_j["detected_format"] == "jsonl"
        and rlm_j["digest_chars"] <= 480
        and rlm_j["approx_digest_tokens"] <= 120
        and rlm_j["digest_text"].startswith("[VERIFIED RLM STRUCTURAL DIGEST]")
        and rlm_j["numeric_aggregates"]["amount"]["sum_exact_str"] == j_exp["total_amount"]
        and rlm_j["grouped_numeric_aggregates"]["status=err.amount"]["sum_exact_str"] == j_exp["err_amount"]
        and rlm_j["category_counts"]["status"]["ok"] == j_exp["ok_count"]
        and rlm_j["category_counts"]["status"]["err"] == j_exp["err_count"]
        and j_exp["needle"] in rlm_j["high_entropy_tokens"]
        and rlm_j["prompt_sha256"] == hashlib.sha256(jsonl_text.encode("utf-8")).hexdigest()
    )
    _record(
        "rlm_offloader_100kb_jsonl_exact_map_reduce",
        rlm_j_ok,
        {
            "prompt_chars": len(jsonl_text),
            "digest_chars": rlm_j["digest_chars"],
            "approx_tokens": rlm_j["approx_digest_tokens"],
            "sum_amount": rlm_j["numeric_aggregates"]["amount"]["sum_exact_str"],
            "err_sum_amount": rlm_j["grouped_numeric_aggregates"]["status=err.amount"]["sum_exact_str"],
            "needle_found": j_exp["needle"] in rlm_j["high_entropy_tokens"],
        },
    )

    # 8. CSV & KV ledger exactness
    csv_text, kv_text, ck_exp = _generate_synthetic_csv_and_kv()
    rlm_csv = extract_structured_rlm_context_digest(csv_text, max_digest_chars=480)
    rlm_kv = extract_structured_rlm_context_digest(kv_text, max_digest_chars=480)
    ck_ok = (
        rlm_csv["triggered"] is True
        and rlm_csv["detected_format"] == "csv"
        and rlm_csv["numeric_aggregates"]["amount"]["sum_exact_str"] == ck_exp["csv_sum"]
        and rlm_kv["triggered"] is True
        and rlm_kv["detected_format"] == "kv"
        and rlm_kv["numeric_aggregates"]["cost"]["sum_exact_str"] == ck_exp["kv_sum"]
    )
    _record(
        "rlm_offloader_csv_and_kv_ledger_exactness",
        ck_ok,
        {
            "csv_sum": rlm_csv["numeric_aggregates"].get("amount", {}).get("sum_exact_str"),
            "kv_sum": rlm_kv["numeric_aggregates"].get("cost", {}).get("sum_exact_str"),
        },
    )

    # 9. Subprocess vs in-process map-reduce bit-for-bit parity
    rlm_sub = extract_structured_rlm_context_digest(jsonl_text, max_digest_chars=480, use_subprocess=True)
    sub_parity_ok = (
        rlm_sub["execution_mode"] == "subprocess_map_reduce"
        and rlm_sub["digest_text"] == rlm_j["digest_text"]
        and rlm_sub["prompt_sha256"] == rlm_j["prompt_sha256"]
        and rlm_sub["numeric_aggregates"] == rlm_j["numeric_aggregates"]
    )
    _record(
        "rlm_offloader_subprocess_vs_inprocess_parity",
        sub_parity_ok,
        {"subprocess_wall_ms": rlm_sub.get("subprocess_wall_ms"), "digest_match": rlm_sub["digest_text"] == rlm_j["digest_text"]},
    )

    # 10. Zero false triggers on short prompts (< 3500 chars) & long casual prose
    short_res = extract_structured_rlm_context_digest("Hello, how are you today?")
    long_prose = ("The autumn wind moved steadily across the coastal valley while birds circled above the quiet harbor. " * 80)
    prose_res = extract_structured_rlm_context_digest(long_prose)
    silence_ok = (
        DEFAULT_RLM_MIN_TRIGGER_CHARS == 3500
        and short_res["triggered"] is False
        and short_res["digest_text"] == ""
        and len(long_prose) > 6000
        and prose_res["triggered"] is False
        and prose_res["digest_text"] == ""
    )
    _record(
        "rlm_offloader_zero_false_triggers_short_and_casual",
        silence_ok,
        {
            "min_trigger_chars": DEFAULT_RLM_MIN_TRIGGER_CHARS,
            "short_triggered": short_res["triggered"],
            "long_prose_chars": len(long_prose),
            "prose_triggered": prose_res["triggered"],
        },
    )

    # 11. Conformal cascade casual -> inkling_fast_guard (0 tools, 0 DeepSeek)
    c_t10 = plan_conformal_cascade("Just say hello concisely.", track="chat_tool_sovereign_guard")
    c_hi = plan_conformal_cascade("Hey! How is your morning going?")
    casual_route_ok = (
        c_t10["route"] == "inkling_fast_guard"
        and c_t10["max_tools"] == 0
        and c_t10["deepseek_calls_planned"] == 0
        and c_hi["route"] == "inkling_fast_guard"
        and c_hi["deepseek_calls_planned"] == 0
    )
    _record("conformal_cascade_casual_zero_deepseek", casual_route_ok, {"t10_route": c_t10["route"], "greeting_route": c_hi["route"]})

    # 12. Conformal cascade hard code/compiler -> jit_brief_then_deepseek
    h1 = plan_conformal_cascade("Repair multi-file parser bug", track="swe_multi_file")
    h2 = plan_conformal_cascade("Fix cross-module race condition", track="swe_multifile_repair")
    h3 = plan_conformal_cascade("Optimize sm_70 CUDA warp kernel", track="compiler_cuda_v100")
    hard_ok = all(
        r["route"] == "jit_brief_then_deepseek"
        and r["jit_brief_max_tokens"] <= 120
        and r["inkling_timeout_sec"] <= 30.0
        and r["escalation_endpoint"] == DEFAULT_DEEPSEEK_ENDPOINT
        for r in (h1, h2, h3)
    )
    _record("conformal_cascade_hard_code_jit_brief", hard_ok, {"routes": [h1["route"], h2["route"], h3["route"]]})

    # 13. Conformal cascade STEM/RLM -> inkling_first_verify_else_escalate
    stem_tracks = (
        "olympiad_math", "formal_proof_smt", "physics_fusion_pde",
        "bio_chem_materials", "distributed_secops_crypto", "control_robotics_quant",
        "long_context_rlm_evolve",
    )
    stem_plans = [plan_conformal_cascade("Solve exact problem", track=t, prompt_chars=8000 if "long" in t else 400) for t in stem_tracks]
    stem_ok = all(
        p["route"] == "inkling_first_verify_else_escalate"
        and p["primary_endpoint"] == DEFAULT_INKLING_ENDPOINT
        and p["escalation_endpoint"] == DEFAULT_DEEPSEEK_ENDPOINT
        and p["inkling_timeout_sec"] == 75.0
        and p["tool_verification_shots"] == 1
        for p in stem_plans
    ) and stem_plans[-1]["rlm_offload_recommended"] is True
    _record("conformal_cascade_stem_and_rlm_inkling_first", stem_ok, {"checked_tracks": len(stem_tracks)})

    # 14. Escalation candidate inspector precision
    e_empty = inspect_candidate_for_escalation("", kind="exact_int")
    e_dsml_fw = inspect_candidate_for_escalation("Result <｜DSML｜function_calls>bad", kind="exact_int")
    e_dsml_ascii = inspect_candidate_for_escalation("Result <|DSML|call>bad", kind="exact_int")
    e_think = inspect_candidate_for_escalation("<think>working forever... FINAL_ANSWER: 42", kind="exact_int")
    e_bad_json = inspect_candidate_for_escalation("FINAL_ANSWER: {broken", kind="exact_json")
    e_timeout = inspect_candidate_for_escalation("FINAL_ANSWER: 42", kind="exact_int", timed_out=True, tools_executed=[{"node_id": "n1", "status": "ok", "output": {"value": 42}}])
    e_good = inspect_candidate_for_escalation("<think>ok</think>\nFINAL_ANSWER: 42", kind="exact_int", conformal_gate_state="GREEN")
    esc_ok = (
        e_empty[0] is True
        and e_dsml_fw[0] is True and "dsml" in e_dsml_fw[1]
        and e_dsml_ascii[0] is True and "dsml" in e_dsml_ascii[1]
        and e_think[0] is True and "think" in e_think[1]
        and e_bad_json[0] is True
        and e_timeout[0] is True and "<verified_tool_facts>" in e_timeout[2]
        and e_good[0] is False and e_good[1] == "accepted_conformal_green"
    )
    _record("candidate_escalation_detector_precision", esc_ok, {"good_reason": e_good[1], "dsml_reason": e_dsml_fw[1]})

    # 15. Adversarial fail-closed & strict finite JSON checks
    deep_dict: Any = 1
    for _ in range(96):
        deep_dict = {"nested": deep_dict}
    adv_cases = [
        dispatch_zero_reprefill_tool_dag('{"action": "plan_dag",'),
        dispatch_zero_reprefill_tool_dag(None),
        dispatch_zero_reprefill_tool_dag({"action": "__proto__"}),
        dispatch_zero_reprefill_tool_dag({"action": "plan_cascade", "prompt": "hi", "free_ram_gb": float("nan")}),
        dispatch_zero_reprefill_tool_dag({"action": "plan_cascade", "prompt": "hi", "prompt_chars": True}),
        dispatch_zero_reprefill_tool_dag({"action": "plan_dag", "nodes": deep_dict}),
        dispatch_zero_reprefill_tool_dag({"action": "certify", "out_path": "../../../../etc/passwd"}),
        dispatch_zero_reprefill_tool_dag({
            "action": "execute_dag",
            "nodes": [{"node_id": "x", "tool_name": "math_expr_eval", "payload": {"expression": "__import__('os').system('echo pwn')"}}],
        }),
    ]
    # Last one executes DAG cleanly with node x status='error' (fail-closed expression rejection!)
    adv_ok = (
        all(r.get("ok") is False for r in adv_cases[:-1])
        and adv_cases[-1].get("ok") is True
        and adv_cases[-1]["node_results"]["x"]["status"] == "error"
        and all(_validate_finite_json_obj(r) for r in adv_cases)
    )
    _record("adversarial_fail_closed_and_strict_json", adv_ok, {"cases_tested": len(adv_cases)})

    # 16. Owner-sovereign contract & OpenAI schema compliance
    schema_obj = get_openai_tool_schema()
    own = owner_sovereign_contract()
    contract_ok = (
        own["owner_sovereign_mode"] is True
        and own["hard_override_triggered"] is False
        and own["base_weight_mutation"] == 0.0
        and schema_obj.get("type") == "function"
        and schema_obj["function"]["name"] == TOOL_NAME
        and len(schema_obj["function"]["name"]) <= 64
        and set(schema_obj["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
    )
    _record("owner_sovereign_and_zero_mutation_contract", contract_ok, {"tool_name": TOOL_NAME, "tool_number": TOOL_NUMBER, "engine_number": ENGINE_NUMBER})

    passed_count = sum(1 for inv in invariants if inv["passed"])
    total_count = len(invariants)
    all_passed = passed_count == total_count
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    payload_doc: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "module_version": MODULE_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "all_invariants_passed": all_passed,
        "elapsed_ms": elapsed_ms,
        "owner_sovereign": owner_sovereign_contract(),
        "summary": {
            "status": "PASS" if all_passed else "FAIL",
            "invariants_ratio": f"{passed_count}/{total_count}",
            "sheaf_engine": sheaf_a["engine"],
            "parallel_speedup": speedup,
            "rlm_100kb_digest_chars": rlm_j["digest_chars"],
            "rlm_min_trigger_chars": DEFAULT_RLM_MIN_TRIGGER_CHARS,
            "rlm_subprocess_parity": sub_parity_ok,
        },
        "invariants": invariants,
    }
    payload_sha256 = _canonical_sha256(payload_doc)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)
    serialized = json.dumps(clean_receipt, indent=2, sort_keys=True, allow_nan=False)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(serialized + "\n", encoding="utf-8")

    return clean_receipt


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify a SHA-256 signed certification receipt in constant time."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"valid": False, "error": f"Failed to parse receipt JSON: {exc}"}
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "error": "Receipt must be a mapping or file path."}

    if not isinstance(doc, dict) or "payload" not in doc or "payload_sha256" not in doc or "receipt_sha256" not in doc:
        return {"valid": False, "error": "Receipt missing required fields (payload, payload_sha256, receipt_sha256)."}
    try:
        expected_payload_sha = _canonical_sha256(doc["payload"])
        base_for_receipt = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(base_for_receipt)
    except Exception as exc:
        return {"valid": False, "error": f"Receipt canonicalization failed: {exc}"}

    p_match = hmac.compare_digest(str(doc["payload_sha256"]), expected_payload_sha)
    r_match = hmac.compare_digest(str(doc["receipt_sha256"]), expected_receipt_sha)
    all_inv = bool(isinstance(doc["payload"], Mapping) and doc["payload"].get("all_invariants_passed") is True)
    return {
        "valid": bool(p_match and r_match and all_inv),
        "payload_sha256_match": p_match,
        "receipt_sha256_match": r_match,
        "all_invariants_passed": all_inv,
        "receipt_sha256": str(doc["receipt_sha256"]),
        "invariants_passed": doc["payload"].get("invariants_passed") if isinstance(doc["payload"], Mapping) else 0,
        "invariants_total": doc["payload"].get("invariants_total") if isinstance(doc["payload"], Mapping) else 0,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--rlm-worker`)
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-46B Tool #125 / Super-Engine #79: Zero-Re-Prefill Parallel Tool-DAG Executor, "
            "Subprocess RLM Map-Reduce Context Offloader & Conformal Inkling-First Cascade Coordinator."
        ),
    )
    ap.add_argument("--certify", action="store_true", help="Run 16-invariant certification and write SHA-256 signed JSON.")
    ap.add_argument("--out", type=str, default="", help="Output path for certification receipt JSON.")
    ap.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt.",
    )
    ap.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    ap.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    ap.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    # Internal isolated subprocess map-reduce worker flags (shell=False, stdin -> stdout)
    ap.add_argument("--rlm-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--max-digest-chars", type=int, default=DEFAULT_RLM_MAX_DIGEST_CHARS, help=argparse.SUPPRESS)
    ap.add_argument("--min-trigger-chars", type=int, default=DEFAULT_RLM_MIN_TRIGGER_CHARS, help=argparse.SUPPRESS)
    ap.add_argument("--chunk-chars", type=int, default=DEFAULT_RLM_CHUNK_CHARS, help=argparse.SUPPRESS)
    ap.add_argument("--max-workers", type=int, default=DEFAULT_DAG_WORKERS, help=argparse.SUPPRESS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_cli_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.rlm_worker:
        raw_prompt = sys.stdin.read()
        res = _extract_structured_rlm_inprocess(
            raw_prompt,
            max_digest_chars=args.max_digest_chars,
            min_trigger_chars=args.min_trigger_chars,
            chunk_chars=args.chunk_chars,
            max_workers=args.max_workers,
        )
        sys.stdout.write(_strict_dumps(res))
        sys.stdout.flush()
        return 0

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.action:
        res = dispatch_zero_reprefill_tool_dag({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.certify or bool(args.out):
        target = args.out if args.out else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(target)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        receipt = certify_zero_reprefill_tool_dag(out_path=out_p)
        summary = {
            "ok": bool(receipt["payload"]["all_invariants_passed"]),
            "out_path": str(out_p),
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


_ZERO_REPREFILL_ACTION_UNSET = object()
_ZERO_REPREFILL_PARAMS_UNSET = object()


def dispatch(
    action: Any = _ZERO_REPREFILL_ACTION_UNSET,
    params: Any = _ZERO_REPREFILL_PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified ExoCore deterministic fail-closed dispatcher for Zero-Re-Prefill Tool-DAG & RLM Offloader."""
    if action is _ZERO_REPREFILL_ACTION_UNSET and params is _ZERO_REPREFILL_PARAMS_UNSET:
        act = "run_full_pipeline"
        p: dict[str, Any] = {}
    elif action is None or action is _ZERO_REPREFILL_ACTION_UNSET:
        return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": "Missing or invalid 'action' (got None)."}
    elif isinstance(action, str):
        s = action.strip()
        if not s:
            return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": "Action must be a non-empty string."}
        if s.startswith("{") and params in (_ZERO_REPREFILL_PARAMS_UNSET, None):
            return dispatch_zero_reprefill_tool_dag(s)
        act = s
        if params in (_ZERO_REPREFILL_PARAMS_UNSET, None):
            p = {}
        elif isinstance(params, Mapping):
            p = dict(params)
        else:
            return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": "'params' must be a JSON object."}
    elif isinstance(action, Mapping):
        payload = dict(action)
        raw_act = payload["action"] if "action" in payload else payload.get("mode")
        if type(raw_act) is not str or not raw_act.strip():
            return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": f"Missing or invalid 'action'/'mode': {raw_act!r}"}
        act = raw_act.strip()
        if "params" in payload:
            if not isinstance(payload["params"], Mapping):
                return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": "'params' must be a JSON object."}
            p = dict(payload["params"])
        else:
            p = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}
        if params not in (_ZERO_REPREFILL_PARAMS_UNSET, None):
            if not isinstance(params, Mapping):
                return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": "'params' must be a JSON object."}
            p.update(dict(params))
    else:
        return {"ok": False, "engine": "zero_reprefill_tool_dag_and_rlm_offloader", "error": f"Unsupported action type: {type(action).__name__}"}

    if act == "run_full_pipeline" and not p:
        p = {
            "prompt": "Compute 17 * 23 + 9 and check conformal cascade.",
            "track": "olympiad_math",
            "hardware_profile": "v100_4x_broadwell",
            "candidate_text": "FINAL_ANSWER: 400",
            "conformal_gate_state": "GREEN",
        }
    elif act in ("plan_dag", "execute_dag") and not p:
        p = {"prompt": "Evaluate (12 + 8) * 5 and verify mean([10, 20, 30])."}
    elif act == "plan_cascade" and not p:
        p = {"prompt": "Prove n^2 + n is even.", "track": "olympiad_math", "hardware_profile": "v100_4x_broadwell"}
    return dispatch_zero_reprefill_tool_dag({"action": act, "params": p})
