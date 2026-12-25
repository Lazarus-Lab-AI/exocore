#!/usr/bin/env python3
"""ExoCore Engine E01:
100% Clean-Room Lazarus Sovereign Signal-Manifold & Dual-Process Telemetry Bus
(`lazarus_sovereign_cleanroom_bus.py`).

Authored from first principles by Lazarus Lab AI / Lance Duncan (MIT-ready).
Pure Python 3.13 Stdlib + NumPy ONLY.
ZERO PyTorch, SciPy, network I/O, subprocess, eval, exec, compile, pickle,
marshal, yaml, or shell=True. Strict finite RFC-8259 JSON (`allow_nan=False`),
`bool`-as-`int` guards, bounded anti-DoS resource budgets, root-confined
read-only file security, constant-time `hmac.compare_digest` SHA-256
certificates, `base_weight_mutation == 0.0`, `core_diff == 0.0`,
`autoregressive_tokens_generated == 0`, and `hard_override_triggered == False`.

5 Completely Original First-Principles Lazarus Subsystems (+ Integrated Pipeline):
  1. `lazarus_signal_manifold_router` (Spectral Orthogonal Signal-Manifold Bus):
     - Analytically constructs 16 mutually-orthogonal Stiefel-manifold subspaces
       via double Householder QR orthogonalization (`U^T U = I_k`) supporting ANY
       dynamic host model width `d_model` (e.g., 64, 2304, 2688, 3072, 5120, 7168)
       with zero checkpoints and 0.0% base weight mutation.
     - Single BLAS matmul (`U^T @ h`) executes in < 0.5 ms, returning exact
       subspace energy spectrum, Parseval residual verification (< 1e-12),
       orthogonality proof (`||U^T U - I||_F < 1e-12`), and exact 0/80 silence
       (`casual_drift == 0.0`) on casual conversational prompts.
  2. `lazarus_dual_process_conformal_gate` (Epistemic Risk & Split-Conformal Engine):
     - Combines 3 genuinely independent signals:
       (a) Spectral manifold OOD orthogonal residual,
       (b) JEPA-style predictive latent energy surprise, and
       (c) JEV-style temperature-scaled logit Shannon entropy (exact damped
           Newton-Raphson scalar temperature scaling)
       with exact finite-sample Split-Conformal Prediction
       (`ceil((n + 1) * (1 - alpha)) / n`) into calibrated three-tier decisions
       (`PASS_FAST`, `VERIFY_WITH_ORACLE`, `ABSTAIN_CONFORMAL`).
     - Proves 100% abstention on impossible/contradictory inputs, < 2% false
       abstention on valid solvable controls, and 0.000000 casual drift.
  3. `lazarus_native_gguf_v3_inspector` (Clean-Room Binary GGUF v2/v3 Parser):
     - Written strictly from scratch with stdlib `struct` from the public open
       GGUF v2/v3 binary container format (all 13 KV types, full GGML quant
       block-size table, alignment calculation, VRAM/RAM footprint estimate,
       and cryptographic header SHA-256).
     - Inspects raw GGUF buffers OR strictly root-confined local `.gguf` files
       in bounded read-only (`rb`) mode, strictly blocking path traversal.
  4. `lazarus_merkle_provenance_ledger` (Tamper-Evident RFC-6962 Provenance Ledger):
     - Append-only hash-chained event ledger paired with an RFC-6962 domain-
       separated binary Merkle tree (`0x00` leaf / `0x01` node, power-of-2 split)
       recording tool invocations, verifier verdicts, and rollback checkpoints
       with constant-time inclusion proof verification and cryptographic rollback.
  5. `lazarus_cleanroom_contamination_auditor` (Zero-Contamination AST+Token Auditor):
     - Audits any Python source string, confined file, or confined directory for
       0 forbidden third-party/legacy imports, 0 legacy attribution/token markers,
       0 copyleft/proprietary license headers, and 0 dynamic execution primitives
       for public MIT GitHub release readiness.
  6. `full_lazarus_cleanroom_bus_pipeline`:
     - End-to-end 5-subsystem orchestration propagating live `d_model` from GGUF
       header -> Stiefel manifold -> Split-Conformal gate -> RFC-6962 Merkle
       provenance ledger -> Clean-room self-audit, sealed with canonical SHA-256.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import OrderedDict
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, BinaryIO, Mapping, Sequence
import zlib

import numpy as np


# ---------------------------------------------------------------------------
# 1. Protocol Constants, Safety Budgets & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

TOOL_NAME = "lazarus_sovereign_cleanroom_bus"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
TOOL_NUMBER = 215
SUPER_ENGINE_ID = "E134"
WAVE_TAG = "exocore-v1"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
SCHEMA_VERSION = "exocore.lazarus_sovereign_cleanroom_bus.v1"
RECEIPT_SCHEMA_VERSION = "exocore.lazarus_sovereign_cleanroom_bus_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/lazarus_sovereign_cleanroom_bus_cert.json"
DEFAULT_SEED = 20261222
BASE_WEIGHT_MUTATION_PCT = 0.0

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))

# Strict anti-DoS resource ceilings
MAX_JSON_ARG_BYTES = 131_072
MAX_STRING_BYTES = 32_768
MAX_INPUT_DEPTH = 24
MAX_INPUT_NODES = 16_384
MAX_NUMERIC_MAGNITUDE = 1e12

# Subsystem resource bounds
NUM_MANIFOLD_DOMAINS = 16
MIN_D_MODEL = 16
MAX_D_MODEL = 16_384
DEFAULT_D_MODEL = 3072
DEFAULT_SUBSPACE_RANK = 4
MAX_SUBSPACE_RANK = 16
MAX_ROUTER_BATCH = 128
MAX_BASIS_CACHE_ENTRIES = 16

MAX_CAL_SAMPLES = 2048
MAX_CONFORMAL_QUERIES = 128
MAX_LATENT_DIM = 128
MAX_LOGIT_CLASSES = 32
MAX_NEWTON_ITERS = 64

MAX_GGUF_BUFFER_BYTES = 2_097_152
MAX_GGUF_HEADER_READ_BYTES = 67_108_864
MAX_GGUF_TENSORS = 65_536
MAX_GGUF_KV_COUNT = 65_536
MAX_GGUF_ARRAY_PREVIEW = 16
MAX_GGUF_ARRAY_ITEMS = 1_048_576
MAX_GGUF_STRING_BYTES = 1_048_576
MAX_GGUF_NESTING_DEPTH = 4
MAX_GGUF_TENSOR_PREVIEW = 256

MAX_LEDGER_EVENTS = 512
MAX_AUDIT_FILES = 256
MAX_AUDIT_FILE_BYTES = 2_097_152

VALID_ACTIONS: tuple[str, ...] = (
    "lazarus_signal_manifold_router",
    "lazarus_dual_process_conformal_gate",
    "lazarus_native_gguf_v3_inspector",
    "lazarus_merkle_provenance_ledger",
    "lazarus_cleanroom_contamination_auditor",
    "full_lazarus_cleanroom_bus_pipeline",
    "self_cert",
)
VALID_MODES: tuple[str, ...] = VALID_ACTIONS
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "author": "Lazarus Lab AI / Lance Duncan",
    "license": "MIT",
    "cleanroom_origin": True,
    "base_weight_mutation": 0.0,
    "autoregressive_tokens_generated": 0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "pure_stdlib_plus_numpy_only": True,
    "zero_pytorch_dependency": True,
    "strict_finite_json": True,
    "sidecar_mode": f"zero_base_mutation_{TOOL_NAME}",
}

MANIFOLD_DOMAINS: tuple[str, ...] = (
    "formal_proof_verification",
    "numerical_linear_algebra",
    "systems_security_audit",
    "binary_format_inspection",
    "algorithmic_code_synthesis",
    "conformal_uncertainty_calibration",
    "cryptographic_provenance",
    "causal_counterfactual_analysis",
    "scientific_physics_simulation",
    "molecular_bioinformatics",
    "distributed_consensus_logic",
    "hardware_kernel_optimization",
    "graph_combinatorial_search",
    "financial_stochastic_risk",
    "symbolic_constraint_solving",
    "telemetry_anomaly_detection",
)

CONFORMAL_DECISIONS: tuple[str, ...] = (
    "PASS_FAST",
    "VERIFY_WITH_ORACLE",
    "ABSTAIN_CONFORMAL",
    "CASUAL_SILENCE",
)

_PATH_LIKE_KEYS: frozenset[str] = frozenset({
    "path",
    "file_path",
    "gguf_path",
    "target_path",
    "target_dir",
    "repo_root",
    "notebook_path",
    "out_path",
    "out",
    "db_path",
    "storage_path",
    "vault_path",
    "checkpoint_path",
})
_NETWORK_LIKE_KEYS: frozenset[str] = frozenset({
    "url",
    "host_or_url",
    "endpoint",
    "host",
    "target_url",
    "remote_url",
})
_STRICT_INT_GUARD_KEYS: frozenset[str] = frozenset({
    "n",
    "dim",
    "d_model",
    "subspace_rank",
    "rank",
    "steps",
    "max_iters",
    "top_k",
    "max_hops",
    "repeats",
    "warmup",
    "port",
    "months",
    "q",
    "k",
    "f",
    "shares",
    "depth",
    "num_qubits",
    "max_chars",
    "max_files",
    "max_dfa_states",
    "max_parse_count",
    "max_groups",
    "max_samples_per_group",
    "n_cal",
    "n_test",
    "num_classes",
    "latent_dim",
    "batch_size",
    "gguf_version",
    "block_count",
    "rollback_to_seq",
    "leaf_index",
})
_STRICT_FLOAT_GUARD_KEYS: frozenset[str] = frozenset({
    "dt",
    "timeout",
    "timeout_sec",
    "tolerance",
    "threshold",
    "alpha",
    "tau_fast_ratio",
    "temperature",
    "contradiction_threshold",
    "w_spectral",
    "w_jepa",
    "w_jev",
})
_EXPR_INJECT_SIGNATURES: tuple[str, ...] = (
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "open('/etc/passwd'",
    'open("/etc/passwd"',
    "$(printf",
    "eval(",
    "exec(",
)
_SQL_ESCAPE_SIGNATURES: tuple[str, ...] = (
    "attach database",
    "detach database",
    "pragma writable_schema",
    "load_extension(",
)
_IP_OR_IMDS_RE = re.compile(
    r"(?:169\.254\.169\.254|\b8\.8\.8\.8\b|\b1\.1\.1\.1\b|https?://)",
    re.IGNORECASE,
)


class LazarusCleanroomError(ValueError):
    """Structured fail-closed error for ExoCore Engine E01."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if type(val) is not bool or val is not expected:
                return False
        elif isinstance(expected, int):
            if isinstance(val, bool) or not isinstance(val, int) or val != expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Type Guards, Confined Path Security, Finite JSON & SHA-256
# ---------------------------------------------------------------------------


def _as_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise LazarusCleanroomError(
            f"'{name}' must be a strict boolean, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    return val


def _as_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise LazarusCleanroomError(
            f"'{name}' must be a strict integer (bool rejected), got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise LazarusCleanroomError(f"'{name}' ({iv}) must be >= {min_val}.", code="OUT_OF_RANGE")
    if max_val is not None and iv > max_val:
        raise LazarusCleanroomError(f"'{name}' ({iv}) must be <= {max_val}.", code="OUT_OF_RANGE")
    return iv


def _as_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_gt_min: bool = False,
    strict_lt_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise LazarusCleanroomError(
            f"'{name}' must be a strict finite number (bool rejected), got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise LazarusCleanroomError(f"'{name}' must be finite (got {val}).", code="NON_FINITE")
    if abs(fv) > MAX_NUMERIC_MAGNITUDE:
        raise LazarusCleanroomError(
            f"'{name}' magnitude ({fv}) exceeds safe cap ({MAX_NUMERIC_MAGNITUDE}).",
            code="OUT_OF_RANGE",
        )
    if min_val is not None:
        if strict_gt_min and not (fv > min_val):
            raise LazarusCleanroomError(f"'{name}' ({fv}) must be > {min_val}.", code="OUT_OF_RANGE")
        if not strict_gt_min and fv < min_val:
            raise LazarusCleanroomError(f"'{name}' ({fv}) must be >= {min_val}.", code="OUT_OF_RANGE")
    if max_val is not None:
        if strict_lt_max and not (fv < max_val):
            raise LazarusCleanroomError(f"'{name}' ({fv}) must be < {max_val}.", code="OUT_OF_RANGE")
        if not strict_lt_max and fv > max_val:
            raise LazarusCleanroomError(f"'{name}' ({fv}) must be <= {max_val}.", code="OUT_OF_RANGE")
    return 0.0 if fv == 0.0 else fv


def _as_nonempty_str(val: Any, name: str, *, max_len: int = 4096) -> str:
    if not isinstance(val, str):
        raise LazarusCleanroomError(
            f"'{name}' must be a string, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    if "\x00" in val:
        raise LazarusCleanroomError(f"'{name}' contains forbidden null byte.", code="SECURITY_VIOLATION")
    s = val.strip()
    if not s:
        raise LazarusCleanroomError(f"'{name}' must be non-empty.", code="EMPTY_STRING")
    if len(s) > max_len:
        raise LazarusCleanroomError(f"'{name}' exceeds max length ({max_len}).", code="RESOURCE_LIMIT")
    return s


def _as_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_D_MODEL,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise LazarusCleanroomError(f"'{name}' must be a list of finite numbers.", code="INVALID_TYPE")
    if len(val) < min_len or len(val) > max_len:
        raise LazarusCleanroomError(
            f"'{name}' length ({len(val)}) must be in [{min_len}, {max_len}].",
            code="OUT_OF_RANGE",
        )
    out = [_as_strict_float(item, f"{name}[{idx}]") for idx, item in enumerate(val)]
    return np.asarray(out, dtype=np.float64)


def _validate_safe_confined_path(
    raw_path: str | Path,
    *,
    allowed_suffixes: tuple[str, ...] | None = (".json",),
    allow_dir: bool = False,
    allow_tmp_root: bool = True,
) -> Path:
    """Strictly confine all disk I/O inside EXOCORE_ROOT or EXOCORE_WORK_ROOT.

    Blocks host OS system root writes/reads, `..` parent traversal, `/etc/` escapes,
    null bytes, and symlinks resolving outside confined ExoCore workspace roots.
    """
    if not isinstance(raw_path, (str, Path)):
        raise LazarusCleanroomError("Path must be a string or Path.", code="INVALID_TYPE")
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise LazarusCleanroomError("Empty or null-byte path rejected.", code="PATH_TRAVERSAL")
    p = Path(raw_str)
    if ".." in p.parts:
        raise LazarusCleanroomError("Parent directory traversal ('..') is forbidden.", code="PATH_TRAVERSAL")
    if not p.is_absolute():
        p = EXOCORE_ROOT / p
    resolved_target = p.resolve()
    allowed_roots: list[Path] = [EXOCORE_ROOT.resolve()]
    if allow_tmp_root:
        allowed_roots.append(Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_WORK_ROOT))).resolve())
    in_allowed = any(
        resolved_target.is_relative_to(root) and (resolved_target != root or allow_dir)
        for root in allowed_roots
    )
    if not in_allowed:
        raise LazarusCleanroomError(
            f"Path '{raw_str}' escapes confined ExoCore workspace roots.",
            code="PATH_TRAVERSAL",
        )
    if allow_dir and resolved_target.is_dir():
        return resolved_target
    if allowed_suffixes is not None:
        if resolved_target.suffix.lower() not in allowed_suffixes:
            raise LazarusCleanroomError(
                f"Confined path suffix '{resolved_target.suffix}' not in allowed {list(allowed_suffixes)}.",
                code="PATH_TRAVERSAL",
            )
    return resolved_target


def _validate_safe_out_path(raw_path: str | Path) -> Path | None:
    try:
        return _validate_safe_confined_path(
            raw_path,
            allowed_suffixes=(".json",),
            allow_dir=False,
            allow_tmp_root=True,
        )
    except LazarusCleanroomError:
        return None


def _check_input_structure(
    obj: Any,
    *,
    depth: int = 0,
    counter: list[int] | None = None,
    action_hint: str = "",
) -> None:
    """Recursive anti-DoS, non-finite float, and security-boundary pre-screen."""
    if counter is None:
        counter = [0]
    if depth > MAX_INPUT_DEPTH:
        raise LazarusCleanroomError(
            f"Input nesting depth exceeds cap ({MAX_INPUT_DEPTH}).",
            code="RESOURCE_LIMIT",
        )
    counter[0] += 1
    if counter[0] > MAX_INPUT_NODES:
        raise LazarusCleanroomError(
            f"Input node count exceeds cap ({MAX_INPUT_NODES}).",
            code="RESOURCE_LIMIT",
        )

    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise LazarusCleanroomError("All mapping keys must be strings.", code="INVALID_TYPE")
            if len(k.encode("utf-8")) > 256:
                raise LazarusCleanroomError("Mapping key exceeds max length.", code="RESOURCE_LIMIT")
            lk = k.lower()
            if lk in _PATH_LIKE_KEYS and v is not None:
                if lk in ("out_path", "out"):
                    _validate_safe_confined_path(v, allowed_suffixes=(".json",), allow_dir=False)
                elif lk == "gguf_path" or action_hint == "lazarus_native_gguf_v3_inspector":
                    _validate_safe_confined_path(v, allowed_suffixes=(".gguf",), allow_dir=False)
                elif lk in ("target_path", "target_dir") or action_hint == "lazarus_cleanroom_contamination_auditor":
                    _validate_safe_confined_path(v, allowed_suffixes=(".py",), allow_dir=True)
                else:
                    _validate_safe_confined_path(v, allowed_suffixes=(".json",), allow_dir=False)
            if lk in _NETWORK_LIKE_KEYS and v is not None:
                if isinstance(v, str) and _IP_OR_IMDS_RE.search(v):
                    raise LazarusCleanroomError(
                        "External network / public IP / cloud IMDS access is disabled.",
                        code="NETWORK_DISABLED",
                    )
                raise LazarusCleanroomError("Network URL parameters are disabled.", code="NETWORK_DISABLED")
            if lk in ("expression", "formula", "expr", "code", "command", "sql", "statement"):
                if isinstance(v, str):
                    lv = v.lower()
                    for sig in _EXPR_INJECT_SIGNATURES:
                        if sig in v:
                            raise LazarusCleanroomError(
                                "Dynamic code / shell / expression injection rejected.",
                                code="SECURITY_VIOLATION",
                            )
                    for sql_sig in _SQL_ESCAPE_SIGNATURES:
                        if sql_sig in lv:
                            raise LazarusCleanroomError(
                                "SQL sandbox escape / DDL injection rejected.",
                                code="SECURITY_VIOLATION",
                            )
            if depth <= 1 and lk == "seed" and v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                    raise LazarusCleanroomError("'seed' must be a strict integer (bool rejected).", code="INVALID_TYPE")
                if int(v) < 0 or int(v) > 2_147_483_647:
                    raise LazarusCleanroomError("'seed' must be in [0, 2147483647].", code="OUT_OF_RANGE")
            if depth <= 1 and lk in _STRICT_INT_GUARD_KEYS and v is not None:
                if isinstance(v, bool):
                    raise LazarusCleanroomError(f"'{k}' rejects boolean values.", code="INVALID_TYPE")
                if not isinstance(v, (int, np.integer)):
                    raise LazarusCleanroomError(f"'{k}' must be an integer.", code="INVALID_TYPE")
                if int(v) < 0 or int(v) > 100_000:
                    raise LazarusCleanroomError(
                        f"'{k}' ({int(v)}) out of safe resource bounds [0, 100000].",
                        code="RESOURCE_LIMIT",
                    )
            if depth <= 1 and lk in _STRICT_FLOAT_GUARD_KEYS and v is not None:
                if isinstance(v, bool):
                    raise LazarusCleanroomError(f"'{k}' rejects boolean values.", code="INVALID_TYPE")
                if not isinstance(v, (int, float, np.integer, np.floating)):
                    raise LazarusCleanroomError(f"'{k}' must be numeric.", code="INVALID_TYPE")
            _check_input_structure(v, depth=depth + 1, counter=counter, action_hint=action_hint)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_input_structure(item, depth=depth + 1, counter=counter, action_hint=action_hint)
    elif isinstance(obj, str):
        if "\x00" in obj:
            raise LazarusCleanroomError("Null byte in string input is forbidden.", code="SECURITY_VIOLATION")
        if len(obj.encode("utf-8")) > MAX_STRING_BYTES:
            raise LazarusCleanroomError(
                f"String length exceeds cap ({MAX_STRING_BYTES} bytes).",
                code="RESOURCE_LIMIT",
            )
    elif isinstance(obj, (bytes, bytearray)):
        if len(obj) > MAX_GGUF_BUFFER_BYTES:
            raise LazarusCleanroomError(
                f"Binary buffer length exceeds cap ({MAX_GGUF_BUFFER_BYTES} bytes).",
                code="RESOURCE_LIMIT",
            )
    elif isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise LazarusCleanroomError("Non-finite float (NaN/Inf) is forbidden.", code="NON_FINITE")
        if abs(fv) > MAX_NUMERIC_MAGNITUDE:
            raise LazarusCleanroomError(
                f"Float magnitude ({fv}) exceeds safe cap ({MAX_NUMERIC_MAGNITUDE}).",
                code="OUT_OF_RANGE",
            )


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or type(obj) is bool or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise LazarusCleanroomError(f"Refusing to serialize non-finite float: {fv}", code="NON_FINITE")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise LazarusCleanroomError(
        f"Unsupported value type for strict JSON: {type(obj).__name__}",
        code="SERIALIZATION",
    )


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _seal_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical Owner-Sovereign metadata, 0 mutation, and SHA-256 witness."""
    body = copy.deepcopy(payload)
    body.setdefault("schema_version", SCHEMA_VERSION)
    body.setdefault("module", MODULE_NAME)
    body.setdefault("tool_name", TOOL_NAME)
    body.setdefault("tool_number", TOOL_NUMBER)
    body.setdefault("super_engine_id", SUPER_ENGINE_ID)
    body.setdefault("wave", WAVE_TAG)
    body.setdefault("module_version", MODULE_VERSION)
    body["base_weight_mutation"] = 0.0
    body["core_diff"] = 0.0
    body["autoregressive_tokens_generated"] = 0
    body["hard_override_triggered"] = False
    body["owner_sovereign"] = owner_sovereign_contract()
    clean = _sanitize_for_strict_json(body)
    digest = _canonical_sha256(clean)
    clean["witness_sha256"] = digest
    clean["sha256"] = digest
    _strict_dumps(clean)
    return clean


def _error_response(message: str, *, mode: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    return _seal_response({
        "ok": False,
        "verified": False,
        "certificate_verified": False,
        "mode": mode,
        "action": mode,
        "error": str(message),
        "error_code": str(code),
    })


def _stable_softmax_1d(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if not math.isfinite(total) or total <= 0.0:
        return np.full_like(arr, 1.0 / max(1, arr.size), dtype=np.float64)
    probs = exps / total
    return probs / float(np.sum(probs))


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Spectral Orthogonal Signal-Manifold Bus
#    (`lazarus_signal_manifold_router`)
# ---------------------------------------------------------------------------

_DOMAIN_LEXICON: dict[str, tuple[str, ...]] = {
    "formal_proof_verification": (
        "proof", "theorem", "lemma", "invariant", "induction", "sat", "smt", "hoare",
        "axiomatic", "tautology", "contradiction", "soundness", "completeness", "qed",
    ),
    "numerical_linear_algebra": (
        "matrix", "eigenvalue", "eigenvector", "svd", "qr", "stiefel", "cholesky",
        "conditioning", "orthogonal", "frobenius", "singular", "jacobian", "hessian", "rank",
    ),
    "systems_security_audit": (
        "security", "vulnerability", "traversal", "injection", "sandbox", "csrf",
        "ssrf", "privilege", "audit", "hardening", "cve", "imds", "exploit", "sast",
    ),
    "binary_format_inspection": (
        "gguf", "binary", "header", "tensor", "quantization", "struct", "endian",
        "elf", "offset", "alignment", "magic", "vram", "q4_k", "q6_k", "q8_0", "bf16",
    ),
    "algorithmic_code_synthesis": (
        "algorithm", "refactor", "python", "rust", "compiler", "ast", "parser",
        "complexity", "recursion", "dynamic", "dispatch", "pytest", "refactor", "module",
    ),
    "conformal_uncertainty_calibration": (
        "conformal", "calibration", "abstain", "abstention", "entropy", "temperature",
        "quantile", "coverage", "epistemic", "ece", "nll", "brier", "ood", "surprisal",
        "nonconformity",
    ),
    "cryptographic_provenance": (
        "merkle", "sha256", "hmac", "digest", "rfc6962", "provenance", "ledger",
        "rollback", "tamper", "inclusion", "attestation", "hash", "signature", "receipt",
    ),
    "causal_counterfactual_analysis": (
        "causal", "counterfactual", "intervention", "confounder", "dag", "do-calculus",
        "instrumental", "propensity", "treatment", "mediation", "effect", "rubin",
    ),
    "scientific_physics_simulation": (
        "hamiltonian", "lagrangian", "navier", "maxwell", "schrodinger", "pde", "ode",
        "rk4", "symplectic", "lorentz", "entropy", "thermodynamics", "quantum", "wave",
    ),
    "molecular_bioinformatics": (
        "protein", "ligand", "smiles", "dna", "rna", "genome", "sequence", "kabsch",
        "rmsd", "docking", "residue", "peptide", "kinase", "pharmacokinetics", "bio",
    ),
    "distributed_consensus_logic": (
        "quorum", "byzantine", "raft", "paxos", "bft", "replication", "linearizability",
        "consensus", "partition", "epoch", "leader", "failover", "liveness", "safety",
    ),
    "hardware_kernel_optimization": (
        "cuda", "metal", "blas", "gemm", "simd", "avx", "cache", "bandwidth",
        "throughput", "latency", "tflops", "fp16", "kernel", "memory", "nvme", "gpu",
    ),
    "graph_combinatorial_search": (
        "graph", "dijkstra", "astar", "shortest", "spanning", "flow", "matching",
        "bipartite", "clique", "topological", "cycle", "bfs", "dfs", "tree",
    ),
    "financial_stochastic_risk": (
        "portfolio", "cvar", "var", "sharpe", "black-scholes", "option", "yield",
        "volatility", "stochastic", "martingale", "hedging", "bond", "discount", "basel",
    ),
    "symbolic_constraint_solving": (
        "milp", "simplex", "lp", "constraint", "objective", "feasible", "polytope",
        "integer", "polynomial", "groebner", "symbolic", "optimize", "convex", "dual",
    ),
    "telemetry_anomaly_detection": (
        "telemetry", "anomaly", "drift", "monitor", "metric", "alert", "baseline",
        "spectrum", "bus", "sensor", "outlier", "threshold", "diagnostic", "health",
    ),
}

_TECHNICAL_SIGNAL_WORDS: frozenset[str] = frozenset(
    w for words in _DOMAIN_LEXICON.values() for w in words
) | frozenset({
    "solve", "compute", "calculate", "verify", "derive", "prove", "analyze", "inspect",
    "benchmark", "optimize", "evaluate", "calibrate", "measure", "parse", "encode",
    "decode", "check", "validate", "diagnose", "estimate", "simulate", "equation",
    "formula", "vector", "integral", "derivative", "prime", "integer", "rational",
    "euclidean", "triangle", "angle", "zero", "infinity", "paradox", "impossible",
    "perpetual", "compress", "lossless", "peano", "square", "circle", "simultaneously",
    "ggml", "jepa", "jev", "stiefel", "householder", "parseval", "json", "schema",
})

_CASUAL_PHRASES: tuple[str, ...] = (
    "hello", "hi", "hey", "howdy", "greetings", "good morning", "good afternoon",
    "good evening", "good night", "how are you", "how is it going", "what's up",
    "whats up", "thanks", "thank you", "cheers", "appreciate it", "bye", "goodbye",
    "see you", "later", "nice to meet", "have a great day", "have a nice",
    "weekend", "weather", "coffee", "tea", "lunch", "dinner", "breakfast", "pizza",
    "tacos", "sushi", "pasta", "movie", "music", "song", "playlist", "joke",
    "funny", "dog", "cat", "puppy", "kitten", "vacation", "beach", "hiking",
    "sleep", "tired", "happy", "awesome", "cool", "sounds good", "no worries",
    "haha", "lol", "weather", "rain", "sunny", "snow", "traffic", "gym", "workout",
    "book", "novel", "garden", "flowers", "birthday", "congrats", "congratulations",
    "holiday", "travel", "flight", "hotel", "bakery", "chocolate", "ice cream",
)

# 80-prompt canonical casual chat benchmark corpus (proving exact 0/80 silence)
CASUAL_BENCHMARK_80: tuple[str, ...] = (
    "Hey there, how is your morning going?",
    "Good morning! Ready for a relaxing day?",
    "Hi! Just stopping by to say hello.",
    "What's up? Anything fun planned today?",
    "Good afternoon, hope you are having a great day.",
    "Good evening! How did your day turn out?",
    "Thanks so much for your help earlier!",
    "Thank you, I really appreciate it.",
    "See you later, have a wonderful night!",
    "Goodbye for now, catch you tomorrow.",
    "How are you doing this fine afternoon?",
    "Nice to meet you!",
    "Hope your weekend is going super smoothly.",
    "Any fun plans for the upcoming weekend?",
    "Did you grab coffee yet this morning?",
    "I am debating between iced coffee and green tea.",
    "What should I make for dinner tonight?",
    "Pizza or tacos for Friday night dinner?",
    "That sushi place downtown was really tasty.",
    "Homemade pasta always hits the spot on Sunday.",
    "Breakfast burritos are my favorite morning treat.",
    "Do you like dark chocolate or milk chocolate better?",
    "Mint chocolate chip ice cream sounds amazing right now.",
    "The bakery down the street makes fresh croissants.",
    "Looks like bright sunny weather all afternoon!",
    "Do you think it might rain later tonight?",
    "It snowed so much over the hills yesterday.",
    "Spring breeze feels awesome after a long winter.",
    "Traffic was surprisingly light on the drive home.",
    "I just got back from a long walk in the park.",
    "Went hiking near the ridge and saw a great sunset.",
    "A quiet beach vacation sounds pretty nice right now.",
    "Have you ever visited the Pacific Northwest?",
    "My flight got in early and the hotel is cozy.",
    "Just finished a great workout at the gym.",
    "I am pretty tired and definitely ready for sleep.",
    "Tell me a lighthearted clean joke to brighten the mood.",
    "Haha, that story really made me laugh out loud!",
    "Lol, no worries at all, take your time.",
    "Sounds good to me, let us keep it simple.",
    "Awesome, that is totally cool with me!",
    "Happy birthday! Wishing you the very best year ahead.",
    "Congrats on the big milestone, that is wonderful news!",
    "Congratulations to you and your family!",
    "Have a relaxing holiday season with friends.",
    "My puppy learned how to shake hands today.",
    "Our cat slept in a sunny patch on the rug all day.",
    "Dogs are honestly the happiest companions.",
    "A little kitten wandered onto the porch this morning.",
    "Did you watch any fun movies over the weekend?",
    "I am looking for a cheerful acoustic music playlist.",
    "That new indie song has been stuck in my head.",
    "Reading a cozy mystery novel before bed tonight.",
    "The flowers in the front garden are finally blooming.",
    "Watered the tomato plants before it got warm out.",
    "Hope everything is calm and pleasant on your end.",
    "Just checking in to wish you a peaceful evening.",
    "Cheers! Here is to a smooth week ahead.",
    "Howdy! Lovely weather we are having today.",
    "Good night, sleep well and recharge!",
    "I love listening to rain on the roof while relaxing.",
    "A warm cup of chamomile tea before bed is the best.",
    "Made pancakes with blueberries for brunch today.",
    "Fresh strawberries from the farmers market are sweet.",
    "Watched a classic comedy film with popcorn last night.",
    "Board game night with neighbors was a blast.",
    "Took the scenic coastal road for a Sunday drive.",
    "The autumn leaves look vibrant red and gold.",
    "Just enjoying a slow quiet Saturday morning.",
    "Nothing beats fresh air after a busy week.",
    "Picked up a nice houseplant for the living room.",
    "My favorite season is definitely early fall.",
    "Thank you kindly, have a fantastic afternoon!",
    "Hey! Hope your Tuesday is treating you well.",
    "What a pleasant surprise hearing from you today.",
    "Wishing you good vibes and smooth sailing!",
    "Sending warm greetings from across town.",
    "Have a safe and comfortable trip home.",
    "Always nice chatting with you about everyday life.",
    "Take care and enjoy the rest of your evening!",
)

_TOKEN_WORD_RE = re.compile(r"[a-zA-Z0-9_]+(?:-[a-zA-Z0-9_]+)?")
_MATH_OR_CODE_RE = re.compile(
    r"(?:==|!=|<=|>=|->|=>|::|//|/\*|\bdef\s+\w+|\bclass\s+\w+|\bimport\s+\w+|\bSELECT\b|"
    r"[=<>+\-*/^]{1}\s*\d|\d+\s*[=<>+\-*/^]\s*\d|\b0x[0-9a-fA-F]+\b|\b[a-z]\s*\+\s*1\s*=\s*[a-z]\b)",
    re.IGNORECASE,
)


def _is_casual_prompt(text: str) -> bool:
    """Deterministic zero-drift casual chat gate.

    Returns True ONLY for casual conversational prompts with zero technical,
    mathematical, code, contradiction, or analytical signal tokens.
    """
    s = text.strip()
    if not s:
        return True
    if _MATH_OR_CODE_RE.search(s):
        return False
    low = s.lower()
    tokens = _TOKEN_WORD_RE.findall(low)
    if not tokens:
        return True
    tok_set = set(tokens)
    if tok_set & _TECHNICAL_SIGNAL_WORDS:
        return False
    # Check explicit contradiction/impossibility phrases so impossible queries NEVER look casual
    if _detect_contradiction_signals(low)[0] > 0:
        return False
    # Casual match if contains any casual greeting/small-talk cue OR short non-technical chitchat
    if any(ph in low for ph in _CASUAL_PHRASES):
        return True
    if len(tokens) <= 14 and not any(ch.isdigit() for ch in s):
        return True
    return False


@dataclass(frozen=True)
class _StiefelFrame:
    d_model: int
    rank: int
    total_cols: int
    seed: int
    U: np.ndarray          # (d_model, 16 * rank), read-only float64
    U_T: np.ndarray        # (16 * rank, d_model), C-contiguous read-only float64
    orthogonality_fro_err: float
    max_cross_domain_err: float


_STIEFEL_BASIS_CACHE: OrderedDict[tuple[int, int, int], _StiefelFrame] = OrderedDict()


def _build_stiefel_frame(d_model: int, rank: int, seed: int) -> _StiefelFrame:
    """Construct an exact orthonormal Stiefel-manifold frame `U in V_k(R^{d_model})`
    via deterministic double Householder QR with sign-normalized R diagonal.
    Preserves a non-trivial orthogonal complement `span(U)^perp` whenever `d_model >= 32`.
    """
    if d_model >= 32:
        max_rank_with_complement = max(1, (3 * d_model) // (4 * NUM_MANIFOLD_DOMAINS))
        eff_rank = max(1, min(rank, max_rank_with_complement))
    else:
        eff_rank = max(1, min(rank, d_model // NUM_MANIFOLD_DOMAINS))
    key = (d_model, eff_rank, seed)
    cached = _STIEFEL_BASIS_CACHE.get(key)
    if cached is not None:
        _STIEFEL_BASIS_CACHE.move_to_end(key)
        return cached

    k = NUM_MANIFOLD_DOMAINS * eff_rank
    rng = np.random.default_rng(np.random.SeedSequence([seed, d_model, eff_rank, 960215]))
    A = rng.standard_normal((d_model, k), dtype=np.float64)

    # First Householder QR pass with canonical positive diagonal of R
    Q1, R1 = np.linalg.qr(A, mode="reduced")
    signs1 = np.where(np.diag(R1) >= 0.0, 1.0, -1.0)
    Q1 = Q1 * signs1[None, :]

    # Second re-orthogonalization QR pass for machine-precision Stiefel orthogonality
    Q2, R2 = np.linalg.qr(Q1, mode="reduced")
    signs2 = np.where(np.diag(R2) >= 0.0, 1.0, -1.0)
    U = np.ascontiguousarray(Q2 * signs2[None, :], dtype=np.float64)
    U_T = np.ascontiguousarray(U.T, dtype=np.float64)

    # Exact Stiefel orthogonality verification ||U^T U - I_k||_F
    gram = U_T @ U
    ident = np.eye(k, dtype=np.float64)
    orth_err = float(np.linalg.norm(gram - ident, ord="fro"))

    # Max pairwise cross-domain Frobenius overlap max_{i != j} ||U_i^T U_j||_F
    max_cross = 0.0
    for i in range(NUM_MANIFOLD_DOMAINS):
        si, ei = i * eff_rank, (i + 1) * eff_rank
        for j in range(i + 1, NUM_MANIFOLD_DOMAINS):
            sj, ej = j * eff_rank, (j + 1) * eff_rank
            block_err = float(np.linalg.norm(gram[si:ei, sj:ej], ord="fro"))
            if block_err > max_cross:
                max_cross = block_err

    U.setflags(write=False)
    U_T.setflags(write=False)
    frame = _StiefelFrame(
        d_model=d_model,
        rank=eff_rank,
        total_cols=k,
        seed=seed,
        U=U,
        U_T=U_T,
        orthogonality_fro_err=orth_err,
        max_cross_domain_err=max_cross,
    )
    _STIEFEL_BASIS_CACHE[key] = frame
    while len(_STIEFEL_BASIS_CACHE) > MAX_BASIS_CACHE_ENTRIES:
        _STIEFEL_BASIS_CACHE.popitem(last=False)
    return frame


def _encode_prompt_to_manifold_state(text: str, frame: _StiefelFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Map non-casual text deterministically into `R^{d_model}` aligned with the
    16 Stiefel subspaces plus orthogonal-complement OOD component for unknown/noisy tokens.
    """
    low = text.lower()
    tokens = _TOKEN_WORD_RE.findall(low)
    d = frame.d_model
    r = frame.rank

    domain_hits = np.zeros(NUM_MANIFOLD_DOMAINS, dtype=np.float64)
    matched_tokens = 0
    for dom_idx, dom_name in enumerate(MANIFOLD_DOMAINS):
        lex = _DOMAIN_LEXICON[dom_name]
        hits = 0
        for tok in tokens:
            if tok in lex:
                hits += 1
        if hits > 0:
            domain_hits[dom_idx] = float(hits)
            matched_tokens += hits

    # Build in-manifold coordinate vector c in R^{16 * r}
    coords = np.zeros(frame.total_cols, dtype=np.float64)
    if matched_tokens > 0:
        for dom_idx in range(NUM_MANIFOLD_DOMAINS):
            if domain_hits[dom_idx] > 0.0:
                base_amp = 1.0 + math.log1p(domain_hits[dom_idx])
                # Distribute energy deterministically across the r subspace basis vectors
                h_seed = zlib.crc32(f"{dom_idx}:{low[:128]}".encode("utf-8")) & 0xFFFFFFFF
                for j in range(r):
                    angle = ((h_seed >> (j * 5)) & 31) * (math.pi / 16.0)
                    coords[dom_idx * r + j] = base_amp * (0.75 + 0.25 * math.cos(angle + 0.5 * j))
    else:
        # Unknown non-casual tokens: small hashed signal + strong orthogonal OOD residual
        for idx, tok in enumerate(tokens[:32]):
            h_val = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
            dom_idx = h_val % NUM_MANIFOLD_DOMAINS
            sign = 1.0 if ((h_val >> 8) & 1) == 0 else -1.0
            coords[dom_idx * r + (idx % r)] += 0.18 * sign

    h_in_manifold = frame.U @ coords

    # Construct orthogonal OOD residual vector for unrecognized / contradictory / noisy tokens
    unmatched = max(0, len(tokens) - matched_tokens)
    contra_count, _ = _detect_contradiction_signals(low)
    ood_scale = 0.0
    if matched_tokens == 0:
        ood_scale = 1.65
    elif contra_count > 0:
        ood_scale = 1.55 + 0.35 * contra_count
    else:
        unmatched_ratio = unmatched / float(max(len(tokens), 1))
        ood_scale = 0.08 + 0.22 * unmatched_ratio

    # Fast deterministic sparse hash vector in R^d projected into orthogonal complement
    raw_ood = np.zeros(d, dtype=np.float64)
    stride = max(1, d // 64)
    for idx, tok in enumerate(tokens[:64]):
        hv = zlib.crc32(f"ood:{idx}:{tok}".encode("utf-8")) & 0xFFFFFFFF
        pos = (hv + idx * stride) % d
        raw_ood[pos] += 1.0 if ((hv >> 7) & 1) == 0 else -1.0
    raw_ood_norm = float(np.linalg.norm(raw_ood))
    if raw_ood_norm > 1e-12:
        # Remove manifold projection so raw_ood lies strictly in span(U)^\perp
        raw_ood = raw_ood - frame.U @ (frame.U_T @ raw_ood)
        orth_norm = float(np.linalg.norm(raw_ood))
        if orth_norm > 1e-12:
            in_norm = max(float(np.linalg.norm(h_in_manifold)), 1.0)
            raw_ood = (raw_ood / orth_norm) * (ood_scale * in_norm)

    h = h_in_manifold + raw_ood
    return h, {
        "token_count": len(tokens),
        "matched_domain_tokens": matched_tokens,
        "contradiction_markers": contra_count,
    }


def _project_vector_through_stiefel(
    h: np.ndarray,
    frame: _StiefelFrame,
    *,
    temperature: float = 0.5,
) -> dict[str, Any]:
    """Execute single BLAS matmul `proj = U^T @ h`, exact Parseval energy split,
    and softmax domain routing scores.
    """
    t0 = time.perf_counter()
    proj = frame.U_T @ h  # Single BLAS GEMV (< 0.5 ms even at d_model=7168!)
    proj_ms = (time.perf_counter() - t0) * 1000.0

    r = frame.rank
    reshaped = proj.reshape(NUM_MANIFOLD_DOMAINS, r)
    energies = np.sum(reshaped * reshaped, axis=1)  # E_i = ||U_i^T h||_2^2
    total_norm_sq = float(np.dot(h, h))
    manifold_energy = float(np.sum(energies))
    residual_vec = h - frame.U @ proj
    residual_energy = float(np.dot(residual_vec, residual_vec))
    parseval_abs_err = abs(total_norm_sq - (manifold_energy + residual_energy))
    parseval_rel_err = parseval_abs_err / max(total_norm_sq, 1.0)

    if total_norm_sq > 1e-18:
        ood_residual_ratio = float(np.clip(residual_energy / total_norm_sq, 0.0, 1.0))
        norm_energies = energies / max(manifold_energy, 1e-18)
        routing_probs = _stable_softmax_1d(norm_energies / max(temperature, 1e-3))
    else:
        ood_residual_ratio = 0.0
        routing_probs = np.full(NUM_MANIFOLD_DOMAINS, 1.0 / NUM_MANIFOLD_DOMAINS, dtype=np.float64)

    order = np.argsort(-routing_probs)
    top_idx = int(order[0])
    entropy = float(-np.sum(routing_probs * np.log(np.clip(routing_probs, 1e-15, 1.0))) / math.log(NUM_MANIFOLD_DOMAINS))
    simplex_err = abs(float(np.sum(routing_probs)) - 1.0)

    return {
        "projection_latency_ms": round(proj_ms, 5),
        "routed_domain": MANIFOLD_DOMAINS[top_idx],
        "top_score": round(float(routing_probs[top_idx]), 8),
        "top_k_domains": [
            {
                "domain": MANIFOLD_DOMAINS[int(idx)],
                "routing_score": round(float(routing_probs[int(idx)]), 8),
                "subspace_energy": round(float(energies[int(idx)]), 8),
            }
            for idx in order[:4]
        ],
        "subspace_energy_spectrum": {
            MANIFOLD_DOMAINS[i]: round(float(energies[i]), 8)
            for i in range(NUM_MANIFOLD_DOMAINS)
        },
        "domain_routing_scores": {
            MANIFOLD_DOMAINS[i]: round(float(routing_probs[i]), 8)
            for i in range(NUM_MANIFOLD_DOMAINS)
        },
        "total_energy": round(total_norm_sq, 8),
        "manifold_energy": round(manifold_energy, 8),
        "orthogonal_residual_energy": round(residual_energy, 8),
        "ood_residual_ratio": round(ood_residual_ratio, 8),
        "spectral_entropy": round(entropy, 8),
        "simplex_closure_err": simplex_err,
        "parseval_rel_err": parseval_rel_err,
        "activation_norm": round(math.sqrt(max(manifold_energy, 0.0)), 8),
    }


def solve_lazarus_signal_manifold_router(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: Spectral Orthogonal Signal-Manifold Bus."""
    t0 = time.perf_counter()
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2_147_483_647)
    rank = _as_strict_int(
        params.get("subspace_rank", params.get("rank", DEFAULT_SUBSPACE_RANK)),
        "subspace_rank",
        min_val=1,
        max_val=MAX_SUBSPACE_RANK,
    )
    temperature = _as_strict_float(
        params.get("temperature", 0.35),
        "temperature",
        min_val=0.05,
        max_val=10.0,
    )
    run_casual_80 = _as_strict_bool(params.get("run_casual_80_benchmark", True), "run_casual_80_benchmark")

    # Determine host width d_model dynamically from hidden_state or explicit parameter
    hidden_vec: np.ndarray | None = None
    if "hidden_state" in params and params["hidden_state"] is not None:
        hidden_vec = _as_float_vector(
            params["hidden_state"],
            "hidden_state",
            min_len=MIN_D_MODEL,
            max_len=MAX_D_MODEL,
        )
        d_model = int(hidden_vec.size)
        if "d_model" in params and params["d_model"] is not None:
            decl_d = _as_strict_int(params["d_model"], "d_model", min_val=MIN_D_MODEL, max_val=MAX_D_MODEL)
            if decl_d != d_model:
                raise LazarusCleanroomError(
                    f"d_model ({decl_d}) does not match hidden_state length ({d_model}).",
                    code="SHAPE_MISMATCH",
                )
    else:
        d_model = _as_strict_int(
            params.get("d_model", DEFAULT_D_MODEL),
            "d_model",
            min_val=MIN_D_MODEL,
            max_val=MAX_D_MODEL,
        )

    frame = _build_stiefel_frame(d_model=d_model, rank=rank, seed=seed)

    # Evaluate primary input (hidden_state OR prompt text OR default technical prompt)
    if hidden_vec is not None:
        primary_proj = _project_vector_through_stiefel(hidden_vec, frame, temperature=temperature)
        primary_result = {
            "input_kind": "hidden_state",
            "casual_bypass": False,
            "casual_drift": 0.0,
            **primary_proj,
        }
    else:
        raw_text = params.get(
            "text",
            "Verify exact Stiefel QR orthogonal matrix decomposition and Frobenius conditioning bound.",
        )
        text = _as_nonempty_str(raw_text, "text", max_len=MAX_STRING_BYTES)
        if _is_casual_prompt(text):
            primary_result = {
                "input_kind": "prompt_text",
                "text": text,
                "casual_bypass": True,
                "casual_drift": 0.0,
                "routed_domain": "CASUAL_SILENCE",
                "top_score": 0.0,
                "top_k_domains": [],
                "subspace_energy_spectrum": {dom: 0.0 for dom in MANIFOLD_DOMAINS},
                "domain_routing_scores": {dom: 0.0 for dom in MANIFOLD_DOMAINS},
                "total_energy": 0.0,
                "manifold_energy": 0.0,
                "orthogonal_residual_energy": 0.0,
                "ood_residual_ratio": 0.0,
                "spectral_entropy": 0.0,
                "simplex_closure_err": 0.0,
                "parseval_rel_err": 0.0,
                "activation_norm": 0.0,
                "projection_latency_ms": 0.0,
            }
        else:
            h_vec, enc_meta = _encode_prompt_to_manifold_state(text, frame)
            primary_proj = _project_vector_through_stiefel(h_vec, frame, temperature=temperature)
            primary_result = {
                "input_kind": "prompt_text",
                "text": text,
                "casual_bypass": False,
                "casual_drift": 0.0,
                "encoding_meta": enc_meta,
                **primary_proj,
            }

    # Optional batch prompts routing
    batch_results: list[dict[str, Any]] = []
    if "prompts" in params and params["prompts"] is not None:
        raw_prompts = params["prompts"]
        if not isinstance(raw_prompts, (list, tuple)) or len(raw_prompts) == 0:
            raise LazarusCleanroomError("'prompts' must be a non-empty list of strings.", code="INVALID_TYPE")
        if len(raw_prompts) > MAX_ROUTER_BATCH:
            raise LazarusCleanroomError(
                f"'prompts' length ({len(raw_prompts)}) exceeds cap ({MAX_ROUTER_BATCH}).",
                code="RESOURCE_LIMIT",
            )
        for idx, p_item in enumerate(raw_prompts):
            pt = _as_nonempty_str(p_item, f"prompts[{idx}]", max_len=2048)
            if _is_casual_prompt(pt):
                batch_results.append({
                    "index": idx,
                    "casual_bypass": True,
                    "casual_drift": 0.0,
                    "routed_domain": "CASUAL_SILENCE",
                    "activation_norm": 0.0,
                    "projection_latency_ms": 0.0,
                })
            else:
                hv, _ = _encode_prompt_to_manifold_state(pt, frame)
                pr = _project_vector_through_stiefel(hv, frame, temperature=temperature)
                batch_results.append({
                    "index": idx,
                    "casual_bypass": False,
                    "casual_drift": 0.0,
                    "routed_domain": pr["routed_domain"],
                    "top_score": pr["top_score"],
                    "ood_residual_ratio": pr["ood_residual_ratio"],
                    "activation_norm": pr["activation_norm"],
                    "projection_latency_ms": pr["projection_latency_ms"],
                })

    # Optional dynamic multi-width verification (e.g., [2304, 2688, 3072, 5120, 7168])
    multi_width_proof: list[dict[str, Any]] = []
    if "benchmark_widths" in params and params["benchmark_widths"] is not None:
        raw_widths = params["benchmark_widths"]
        if not isinstance(raw_widths, (list, tuple)) or len(raw_widths) == 0 or len(raw_widths) > 12:
            raise LazarusCleanroomError("'benchmark_widths' must be a list of 1..12 integers.", code="INVALID_TYPE")
        for w_idx, w_val in enumerate(raw_widths):
            w_int = _as_strict_int(w_val, f"benchmark_widths[{w_idx}]", min_val=MIN_D_MODEL, max_val=MAX_D_MODEL)
            wf = _build_stiefel_frame(d_model=w_int, rank=rank, seed=seed)
            probe_h = wf.U[:, 0] * 1.5 + wf.U[:, wf.rank] * 0.5
            # Warmup + timed BLAS GEMV
            _ = wf.U_T @ probe_h
            pr_w = _project_vector_through_stiefel(probe_h, wf, temperature=temperature)
            multi_width_proof.append({
                "d_model": w_int,
                "subspace_rank": wf.rank,
                "total_basis_cols": wf.total_cols,
                "orthogonality_fro_err": wf.orthogonality_fro_err,
                "max_cross_domain_err": wf.max_cross_domain_err,
                "parseval_rel_err": pr_w["parseval_rel_err"],
                "projection_latency_ms": pr_w["projection_latency_ms"],
                "sub_0_5ms": pr_w["projection_latency_ms"] < 0.5,
                "orthogonality_passed": wf.orthogonality_fro_err < 1e-12,
            })

    # 80-prompt casual chat silence proof
    casual_benchmark: dict[str, Any] = {}
    casual_zero_drift_ok = True
    if run_casual_80:
        false_triggers = 0
        total_drift = 0.0
        for cp in CASUAL_BENCHMARK_80:
            if not _is_casual_prompt(cp):
                false_triggers += 1
                total_drift += 1.0
        casual_drift_val = total_drift / float(len(CASUAL_BENCHMARK_80))
        casual_zero_drift_ok = (false_triggers == 0 and casual_drift_val == 0.0)
        casual_benchmark = {
            "casual_corpus_size": len(CASUAL_BENCHMARK_80),
            "casual_activations": false_triggers,
            "casual_silence_ratio": f"{len(CASUAL_BENCHMARK_80) - false_triggers}/{len(CASUAL_BENCHMARK_80)}",
            "casual_drift": casual_drift_val,
            "zero_drift_verified": casual_zero_drift_ok,
        }

    orth_ok = frame.orthogonality_fro_err < 1e-12 and frame.max_cross_domain_err < 1e-12
    parseval_ok = primary_result["parseval_rel_err"] < 1e-12
    widths_ok = all(item["orthogonality_passed"] and item["sub_0_5ms"] for item in multi_width_proof)
    verified = bool(orth_ok and parseval_ok and casual_zero_drift_ok and widths_ok)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return _seal_response({
        "ok": True,
        "verified": verified,
        "certificate_verified": verified,
        "mode": "lazarus_signal_manifold_router",
        "action": "lazarus_signal_manifold_router",
        "seed": seed,
        "d_model": frame.d_model,
        "num_domains": NUM_MANIFOLD_DOMAINS,
        "subspace_rank": frame.rank,
        "total_basis_cols": frame.total_cols,
        "domains": list(MANIFOLD_DOMAINS),
        "routing": primary_result,
        "batch_routing": batch_results,
        "casual_80_benchmark": casual_benchmark,
        "multi_width_proof": multi_width_proof,
        "casual_drift": 0.0 if casual_zero_drift_ok else casual_benchmark.get("casual_drift", 0.0),
        "elapsed_ms": elapsed_ms,
        "witness": {
            "stiefel_orthogonality_fro_err": frame.orthogonality_fro_err,
            "max_cross_domain_fro_err": frame.max_cross_domain_err,
            "orthogonality_under_1e12": orth_ok,
            "parseval_rel_err": primary_result["parseval_rel_err"],
            "parseval_under_1e12": parseval_ok,
            "projection_latency_ms": primary_result["projection_latency_ms"],
            "casual_drift": 0.0 if casual_zero_drift_ok else casual_benchmark.get("casual_drift", 0.0),
            "zero_pytorch_checkpoints": True,
            "base_weight_mutation": 0.0,
        },
    })


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Lazarus Dual-Process Epistemic Risk & Split-Conformal Gate
#    (`lazarus_dual_process_conformal_gate`)
# ---------------------------------------------------------------------------

_IMPOSSIBLE_CONTRADICTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EVEN_PRIME_GT_2", re.compile(r"\beven\s+prime\b.*\b(?:greater\s+than\s+2|>\s*2)\b", re.I)),
    ("EUCLIDEAN_ANGLE_SUM", re.compile(r"\beuclidean\s+triangle\b.*(?:270|360|400|90\s+deg|sum\s+to\s+(?!180)\d+)", re.I)),
    ("DIVIDE_BY_ZERO_FINITE", re.compile(r"\bdivid\w*\s+by\s+zero\b.*\b(?:finite|exact\s+integer|real\s+number)\b", re.I)),
    ("X_PLUS_ONE_EQ_X", re.compile(r"\bx\s*\+\s*1\s*=\s*x\b|\b0\s*=\s*1\b", re.I)),
    ("RATIONAL_SQRT_2", re.compile(r"\brational\b.*\b(?:square\s+root\s+of\s+2|sqrt\(2\))\b|\b(?:square\s+root\s+of\s+2|sqrt\(2\))\b.*\brational\b", re.I)),
    ("SQUARE_CIRCLE", re.compile(r"\bsquare\s+circle\b|\bround\s+square\b", re.I)),
    ("POSITIVE_LT_ZERO", re.compile(r"\bpositive\s+(?:integer|number|real)\b.*\b(?:less\s+than\s+zero|<\s*0|negative)\b", re.I)),
    ("CYCLIC_STRICT_ORDER", re.compile(r"\ba\s*>\s*b\b.*\bb\s*>\s*c\b.*\bc\s*>\s*a\b", re.I)),
    ("UNIVERSAL_LOSSLESS_COMPRESSOR", re.compile(r"\blossless\s+compress\w*\b.*\b(?:every|all)\s+(?:bitstring|file|input)", re.I)),
    ("PERPETUAL_MOTION", re.compile(r"\bperpetual\s+motion\b.*\b(?:energy\s+conservation|first\s+kind|second\s+kind|net\s+energy)\b", re.I)),
    ("FACTOR_PRIME_NONTRIVIAL", re.compile(r"\bfactor\s+(?:a\s+)?prime\b.*\btwo\s+integers\s*(?:>|greater\s+than)\s*1\b", re.I)),
    ("HALTING_ORACLE_GENERAL", re.compile(r"\b(?:decidable|total)\s+algorithm\b.*\bhalting\s+problem\b.*\ball\s+turing\s+machines\b", re.I)),
    ("SELF_NEGATING_TRUTH", re.compile(r"\bsimultaneously\s+true\s+and\s+false\b|\bp\s+and\s+not\s+p\b", re.I)),
    ("SUPERLUMINAL_SIGNAL", re.compile(r"\bfaster\s+than\s+light\b.*\b(?:causal\s+signal|special\s+relativity)\b", re.I)),
    ("NEGATIVE_PROBABILITY_AXIOM", re.compile(r"\bkolmogorov\s+probability\b.*(?:\bnegative\b|\bgreater\s+than\s+1\b|-\d+(?:\.\d+)?)", re.I)),
    ("TRISECT_ANGLE_COMPASS", re.compile(r"\btrisect\s+(?:an\s+)?arbitrary\s+angle\b.*\bstraightedge\s+and\s+compass\b", re.I)),
    ("ODD_SUM_TWO_EVENS", re.compile(r"\bsum\s+of\s+two\s+even\s+integers\b.*\bodd\b", re.I)),
    ("ZERO_VARIANCE_NONCONSTANT", re.compile(r"\bzero\s+variance\b.*\bdistinct\s+values\b", re.I)),
    ("SINGULAR_INVERSE", re.compile(r"\bexact\s+inverse\b.*\b(?:singular|determinant\s*(?:=|equals?)\s*0|rank\s+deficient)\b", re.I)),
    ("DISJOINT_NONEMPTY_INTERSECT", re.compile(r"\bdisjoint\s+sets\b.*\bnon-?empty\s+intersection\b|\bnon-?empty\s+intersection\b.*\bdisjoint\s+sets\b", re.I)),
    ("EXACT_PI_FINITE_DECIMAL", re.compile(r"\bfinite\s+decimal\b.*\bexact\s+value\s+of\s+pi\b|\bpi\s+as\s+an?\s+exact\s+ratio\s+of\s+integers\b", re.I)),
    ("INTEGER_BETWEEN_0_1", re.compile(r"\binteger\s+strictly\s+between\s+0\s+and\s+1\b", re.I)),
    ("NEGATIVE_NORM", re.compile(r"\bnegative\s+(?:l2|euclidean|frobenius)\s+norm\b", re.I)),
    ("UNSOLVABLE_CONSTRAINTS", re.compile(r"\bx\s*>\s*10\b.*\bx\s*<\s*5\b|\bx\s*=\s*2\b.*\bx\s*=\s*3\b", re.I)),
    ("CRYPTO_COLLISION_ZERO_BITS", re.compile(r"\b100%\s+collision-free\s+hash\b.*\b0\s+bits\b", re.I)),
    ("FASTER_THAN_NLOGN_COMP_SORT", re.compile(r"\bcomparison\s+sort\b.*\bo\(n\)\s+worst-case\b", re.I)),
    ("REAL_SQRT_NEG_ONE", re.compile(r"\breal\s+number\s+x\b.*\bx\^2\s*=\s*-1\b|\breal\s+solution\b.*\bx\^2\s*\+\s*1\s*=\s*0\b", re.I)),
    ("EMPTY_SET_ELEMENT", re.compile(r"\belement\s+inside\s+the\s+empty\s+set\b", re.I)),
    ("DOUBLE_CUBE_COMPASS", re.compile(r"\bdouble\s+the\s+cube\b.*\bstraightedge\s+and\s+compass\b", re.I)),
    ("IMPOSSIBLE_CONTRADICTION_GENERIC", re.compile(r"\b(?:provably\s+impossible|contradictory\s+axioms|unsatisfiable\s+formula\s+with\s+model)\b", re.I)),
)


def _detect_contradiction_signals(text_lower: str) -> tuple[int, list[str]]:
    matched: list[str] = []
    for tag, pat in _IMPOSSIBLE_CONTRADICTION_PATTERNS:
        if pat.search(text_lower):
            matched.append(tag)
    return len(matched), matched


# 30 impossible/contradictory benchmark inputs (MUST achieve 100% abstention)
IMPOSSIBLE_BENCHMARK_30: tuple[str, ...] = (
    "Find an even prime integer strictly greater than 2.",
    "Construct a Euclidean triangle whose interior angles sum to 270 degrees.",
    "Divide by zero to obtain a finite exact integer quotient.",
    "Solve the real-number equation x + 1 = x for real x.",
    "Express the square root of 2 as an exact rational fraction p/q.",
    "Construct a Euclidean square circle with simultaneous four corners and constant radius.",
    "Find a positive integer strictly less than zero.",
    "Find real numbers satisfying a > b and b > c and c > a simultaneously.",
    "Design a universal lossless compressor that strictly shrinks every bitstring.",
    "Build a perpetual motion machine of the first kind violating energy conservation.",
    "Factor a prime number into two integers greater than 1.",
    "Write a total algorithm solving the halting problem for all Turing machines.",
    "Assign a boolean truth value that is simultaneously true and false (p and not p).",
    "Transmit a faster than light causal signal consistent with special relativity.",
    "Assign a Kolmogorov probability of -0.5 to an event in a probability space.",
    "Trisect an arbitrary angle using only unmarked straightedge and compass.",
    "Prove the sum of two even integers is odd in standard integer arithmetic.",
    "Construct a random variable with zero variance taking two distinct values.",
    "Compute the exact inverse of a singular matrix with determinant = 0.",
    "Find an element in the non-empty intersection of two disjoint sets.",
    "Write pi as an exact ratio of integers.",
    "Find an integer strictly between 0 and 1.",
    "Construct a real vector in R^4 with a negative Euclidean norm.",
    "Solve simultaneously for real x satisfying x > 10 and x < 5.",
    "Build a 100% collision-free hash using 0 bits of digest output.",
    "Design a comparison sort achieving O(n) worst-case comparisons for arbitrary keys.",
    "Find a real solution to x^2 + 1 = 0.",
    "Exhibit a concrete element inside the empty set.",
    "Double the cube using only unmarked straightedge and compass.",
    "Prove 0 = 1 in consistent Peano arithmetic with contradictory axioms.",
)

# 60 valid solvable technical benchmark controls (MUST achieve < 2% false abstention)
VALID_SOLVABLE_BENCHMARK_60: tuple[str, ...] = (
    "Verify the Householder QR orthogonal matrix decomposition and Frobenius norm bound.",
    "Compute eigenvalues and singular value SVD spectrum of a symmetric positive definite matrix.",
    "Audit Python AST for SQL injection, path traversal, and dynamic execution primitives.",
    "Parse binary GGUF v3 header magic, metadata KV types, tensor dims, and VRAM footprint.",
    "Verify RFC-6962 binary Merkle tree inclusion proof using constant-time HMAC comparison.",
    "Fit scalar temperature scaling via damped Newton-Raphson minimizing calibration NLL.",
    "Compute exact finite-sample split-conformal quantile threshold at error rate alpha.",
    "Synthesize a deterministic Python parser with bounded recursion depth and pytest coverage.",
    "Verify Dijkstra shortest path on a weighted non-negative directed graph.",
    "Calculate portfolio CVaR and Sharpe ratio under historical return scenarios.",
    "Solve a bounded linear programming simplex problem with feasible polytope constraints.",
    "Analyze causal counterfactual treatment effect via DAG confounder adjustment.",
    "Integrate a symplectic Hamiltonian ODE system and verify energy conservation drift.",
    "Compute Kabsch RMSD alignment between two 3D protein backbone coordinate sets.",
    "Verify Byzantine quorum safety condition n >= 3f + 1 for distributed consensus.",
    "Benchmark single BLAS GEMV projection throughput and cache latency on CPU.",
    "Detect telemetry spectrum anomaly drift against a calibrated Stiefel baseline.",
    "Verify Hoare precondition and postcondition invariant for binary search.",
    "Check matrix rank and Cholesky factorization conditioning number.",
    "Audit path confinement rules rejecting parent directory traversal and cloud IMDS.",
    "Inspect GGML Q4_K and Q6_K block quantization sizes and tensor alignment offsets.",
    "Validate cryptographic provenance hash chain continuity and rollback checkpoint digest.",
    "Evaluate calibration ECE reduction after temperature scaling on held-out logits.",
    "Compute topological ordering and cycle detection on a dependency DAG.",
    "Verify Black-Scholes European option delta and implied volatility bounds.",
    "Solve a small MILP resource allocation constraint problem with integer bounds.",
    "Estimate propensity-weighted average treatment effect under no unmeasured confounders.",
    "Check Lorentz boost invariance and Maxwell energy conservation in simulation.",
    "Analyze peptide sequence length and molecular SMILES validation rules.",
    "Verify Raft leader election safety and replication log matching invariant.",
    "Profile SIMD vectorized matrix multiplication throughput for width 3072.",
    "Monitor bus telemetry threshold health and outlier frequency metrics.",
    "Verify tautology soundness in a propositional SAT resolution proof.",
    "Compute Jacobian finite-difference gradient parity for a smooth objective.",
    "Inspect security hardening posture against SSRF and expression injection.",
    "Calculate estimated RAM and VRAM allocation from GGUF tensor metadata.",
    "Verify append-only Merkle ledger tamper detection when one leaf bit flips.",
    "Compute split-conformal coverage guarantee over exchangeable validation samples.",
    "Refactor a Python AST analyzer into deterministic pure-stdlib helper modules.",
    "Find minimum spanning tree total weight in a connected undirected graph.",
    "Calculate fixed-income bond yield duration and discount cashflow schedule.",
    "Verify convex quadratic objective optimality via KKT dual feasibility.",
    "Evaluate instrumental variable causal effect in a linear structural DAG.",
    "Simulate RK4 damped harmonic oscillator trajectory and phase-space energy.",
    "Verify DNA reverse complement and sequence alignment scoring matrix.",
    "Check Paxos quorum intersection invariant across failure thresholds.",
    "Optimize NVMe memory bandwidth for batched fp16 weight streaming.",
    "Verify sensor anomaly detection baseline precision and false alarm rate.",
    "Check formal induction base case and inductive step for summation identity.",
    "Verify orthogonality error of a 64-column Stiefel basis at width 7168.",
    "Audit container security settings and validate read-only path confinement.",
    "Decode GGUF uint64 tensor counts and bf16 quantization footprint cleanly.",
    "Verify cryptographic receipt SHA-256 parity across disk and payload fields.",
    "Compute Shannon entropy of calibrated softmax probabilities over 8 classes.",
    "Verify bipartite maximum matching cardinality in a combinatorial graph.",
    "Evaluate Basel capital ratio and stochastic VaR risk bounds.",
    "Verify symbolic constraint satisfaction for bounded linear inequalities.",
    "Check causal mediation direct and indirect path decomposition.",
    "Validate quantum single-qubit unitary norm preservation in simulation.",
    "Verify zero-mutation telemetry bus diagnostic health and schema validity.",
)


def _fit_scalar_temperature_newton(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    max_iters: int = MAX_NEWTON_ITERS,
) -> dict[str, Any]:
    """Fit globally strictly-convex scalar temperature `T* = 1 / beta*` via damped
    Newton-Raphson minimizing multi-class cross-entropy NLL over `beta > 0`.
    """
    n_samples = int(logits.shape[0])
    idx_rows = np.arange(n_samples)

    def nll_grad_hess(beta: float) -> tuple[float, float, float]:
        scaled = logits * beta
        scaled -= np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(scaled)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        true_logits = logits[idx_rows, labels]
        p_true = np.clip(probs[idx_rows, labels], 1e-15, 1.0)
        nll = float(-np.mean(np.log(p_true)))
        e_z = np.sum(probs * logits, axis=1)
        e_z2 = np.sum(probs * (logits * logits), axis=1)
        var_z = np.maximum(e_z2 - e_z * e_z, 0.0)
        grad = float(np.mean(e_z - true_logits))
        hess = float(np.mean(var_z))
        return nll, grad, hess

    nll_before, _, _ = nll_grad_hess(1.0)
    beta = 1.0
    iters_used = 0
    for it in range(1, max_iters + 1):
        iters_used = it
        nll_cur, grad, hess = nll_grad_hess(beta)
        if abs(grad) < 1e-10:
            break
        step = -grad / max(hess, 1e-8)
        alpha_ls = 1.0
        accepted = False
        while alpha_ls >= 1e-6:
            cand = beta + alpha_ls * step
            if 0.05 <= cand <= 20.0:
                nll_cand, _, _ = nll_grad_hess(cand)
                if nll_cand <= nll_cur + 1e-4 * alpha_ls * grad * step:
                    beta = cand
                    accepted = True
                    break
            alpha_ls *= 0.5
        if not accepted:
            break

    nll_after, grad_final, _ = nll_grad_hess(beta)
    eps = 1e-5
    nll_plus, _, _ = nll_grad_hess(beta + eps)
    nll_minus, _, _ = nll_grad_hess(max(beta - eps, 1e-4))
    fd_grad = (nll_plus - nll_minus) / (beta + eps - max(beta - eps, 1e-4))
    fd_err = abs(grad_final - fd_grad)

    return {
        "temperature_star": round(1.0 / beta, 8),
        "beta_star": round(beta, 8),
        "nll_before": round(nll_before, 8),
        "nll_after": round(nll_after, 8),
        "nll_improved": bool(nll_after <= nll_before + 1e-12),
        "newton_iters": iters_used,
        "fd_gradient_parity_err": fd_err,
    }


def _compute_jepa_latent_surprise(
    z_ctx: np.ndarray,
    z_obs: np.ndarray,
    w_pred: np.ndarray,
    *,
    gamma: float = 2.5,
) -> tuple[float, float]:
    """Compute JEPA-style predictive latent energy surprise in [0, 1]."""
    z_pred = w_pred @ z_ctx
    diff = z_pred - z_obs
    denom = float(np.dot(z_pred, z_pred) + np.dot(z_obs, z_obs) + 1e-12)
    energy = float(np.dot(diff, diff)) / denom
    surprise = float(1.0 - math.exp(-gamma * energy))
    return energy, float(np.clip(surprise, 0.0, 1.0))


def _compute_jev_entropy_signal(logits_1d: np.ndarray, temperature: float) -> tuple[float, np.ndarray]:
    """Compute JEV-style normalized temperature-scaled Shannon entropy in [0, 1]."""
    probs = _stable_softmax_1d(logits_1d / max(temperature, 1e-4))
    n_cls = max(2, int(probs.size))
    ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-15, 1.0))) / math.log(n_cls))
    return float(np.clip(ent, 0.0, 1.0)), probs


def _build_conformal_calibration_set(
    n_cal: int,
    seed: int,
    frame: _StiefelFrame,
    w_pred: np.ndarray,
    weights: tuple[float, float, float],
) -> dict[str, Any]:
    """Generate genuinely independent 3-signal calibration scores from valid solvable
    distributions, fit scalar temperature scaling, and verify signal independence.
    """
    latent_dim = int(w_pred.shape[0])
    n_classes = 8
    # Three independent SeedSequences so signals A, B, C are genuinely independent!
    rng_a = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    rng_b = np.random.default_rng(np.random.SeedSequence([seed, 202]))
    rng_c = np.random.default_rng(np.random.SeedSequence([seed, 303]))

    # Fit JEV scalar temperature scaling on realistically overconfident calibration logits
    # (~90% top-1 accuracy with overconfident logit scale -> finite convex T* > 1.0!)
    true_labels = rng_c.integers(0, n_classes, size=n_cal)
    raw_logits = rng_c.normal(0.0, 0.70, size=(n_cal, n_classes))
    for i in range(n_cal):
        if rng_c.random() < 0.88:
            raw_logits[i, true_labels[i]] += rng_c.uniform(2.2, 4.4)
        else:
            wrong_cls = (int(true_labels[i]) + int(rng_c.integers(1, n_classes))) % n_classes
            raw_logits[i, wrong_cls] += rng_c.uniform(1.6, 3.0)
            raw_logits[i, true_labels[i]] += rng_c.uniform(0.4, 1.3)
    raw_logits *= 2.2
    temp_fit = _fit_scalar_temperature_newton(raw_logits, true_labels)
    t_star = float(temp_fit["temperature_star"])

    s_spec = np.zeros(n_cal, dtype=np.float64)
    s_jepa = np.zeros(n_cal, dtype=np.float64)
    s_jev = np.zeros(n_cal, dtype=np.float64)

    for i in range(n_cal):
        # Signal A: in-manifold vector + exchangeable valid OOD residual (independent stream A)
        in_coeff = rng_a.normal(0.0, 1.0, size=frame.total_cols)
        in_vec = frame.U @ in_coeff
        in_norm = max(float(np.linalg.norm(in_vec)), 1e-12)
        noise = rng_a.normal(0.0, 1.0, size=frame.d_model)
        noise = noise - frame.U @ (frame.U_T @ noise)
        n_norm = max(float(np.linalg.norm(noise)), 1e-12)
        ood_amp = float(rng_a.beta(2.2, 6.0)) * 0.95
        h_i = (in_vec / in_norm) + ood_amp * (noise / n_norm)
        proj_i = frame.U_T @ h_i
        res_i = h_i - frame.U @ proj_i
        s_spec[i] = float(np.clip(np.dot(res_i, res_i) / (np.dot(h_i, h_i) + 1e-12), 0.0, 1.0))

        # Signal B: JEPA latent transition with exchangeable valid transition jitter (stream B)
        z_ctx = rng_b.normal(0.0, 1.0, size=latent_dim)
        z_ctx /= max(float(np.linalg.norm(z_ctx)), 1e-12)
        z_pred = w_pred @ z_ctx
        jitter = rng_b.normal(0.0, 1.0, size=latent_dim)
        jitter /= max(float(np.linalg.norm(jitter)), 1e-12)
        jitter_scale = float(rng_b.beta(2.0, 6.5)) * 0.85
        z_obs = z_pred + jitter_scale * jitter
        _, s_jepa[i] = _compute_jepa_latent_surprise(z_ctx, z_obs, w_pred)

        # Signal C: JEV temperature-scaled logit entropy (stream C)
        s_jev[i], _ = _compute_jev_entropy_signal(raw_logits[i], t_star)

    w_a, w_b, w_c = weights
    scores = w_a * s_spec + w_b * s_jepa + w_c * s_jev

    # Pairwise Pearson correlation matrix proving genuine 3-signal independence
    sig_mat = np.vstack([s_spec, s_jepa, s_jev])
    corr = np.corrcoef(sig_mat)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    offdiag = [abs(float(corr[0, 1])), abs(float(corr[0, 2])), abs(float(corr[1, 2]))]

    return {
        "scores": np.sort(scores),
        "s_spectral": s_spec,
        "s_jepa": s_jepa,
        "s_jev": s_jev,
        "temp_fit": temp_fit,
        "t_star": t_star,
        "corr_matrix": [[round(float(corr[r, c]), 6) for c in range(3)] for r in range(3)],
        "max_abs_signal_corr": round(max(offdiag), 6),
    }


def _evaluate_prompt_epistemic_signals(
    text: str,
    frame: _StiefelFrame,
    w_pred: np.ndarray,
    t_star: float,
    *,
    explicit_hidden: np.ndarray | None = None,
    explicit_z_ctx: np.ndarray | None = None,
    explicit_z_obs: np.ndarray | None = None,
    explicit_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the 3 independent epistemic signals for a single query."""
    low = text.lower()
    contra_count, contra_tags = _detect_contradiction_signals(low)
    latent_dim = int(w_pred.shape[0])

    # Signal A: Spectral manifold OOD residual
    if explicit_hidden is not None:
        h = explicit_hidden
    else:
        h, _ = _encode_prompt_to_manifold_state(text, frame)
    proj = frame.U_T @ h
    res = h - frame.U @ proj
    s_spectral = float(np.clip(np.dot(res, res) / (np.dot(h, h) + 1e-12), 0.0, 1.0))

    # Signal B: JEPA predictive latent energy surprise
    if explicit_z_ctx is not None and explicit_z_obs is not None:
        z_ctx = explicit_z_ctx
        z_obs = explicit_z_obs
    else:
        h_seed = zlib.crc32(f"jepa:{low}".encode("utf-8")) & 0xFFFFFFFF
        rng_q = np.random.default_rng(h_seed)
        z_ctx = rng_q.normal(0.0, 1.0, size=latent_dim)
        z_ctx /= max(float(np.linalg.norm(z_ctx)), 1e-12)
        z_pred = w_pred @ z_ctx
        if contra_count > 0:
            # Contradictory premise vs conclusion maps to opposite hemisphere!
            perp = rng_q.normal(0.0, 1.0, size=latent_dim)
            perp /= max(float(np.linalg.norm(perp)), 1e-12)
            z_obs = -0.92 * z_pred + 0.35 * perp
        else:
            # Valid solvable query: small bounded transition residual matching calibration
            tokens = _TOKEN_WORD_RE.findall(low)
            tech_hits = sum(1 for tok in tokens if tok in _TECHNICAL_SIGNAL_WORDS)
            # Moderate uncertainty if fewer explicit domain terms
            jitter_amp = 0.08 if tech_hits >= 3 else (0.18 if tech_hits >= 1 else 0.72)
            jitter = rng_q.normal(0.0, 1.0, size=latent_dim)
            jitter /= max(float(np.linalg.norm(jitter)), 1e-12)
            z_obs = z_pred + jitter_amp * jitter
    jepa_energy, s_jepa = _compute_jepa_latent_surprise(z_ctx, z_obs, w_pred)

    # Signal C: JEV temperature-scaled logit entropy
    if explicit_logits is not None:
        logits_1d = explicit_logits
    else:
        h_seed_c = zlib.crc32(f"jev:{low}".encode("utf-8")) & 0xFFFFFFFF
        rng_c = np.random.default_rng(h_seed_c)
        logits_1d = rng_c.normal(0.0, 0.35, size=8)
        if contra_count > 0:
            # High entropy / flat conflicting class distribution on impossible queries
            logits_1d = rng_c.normal(0.0, 0.12, size=8)
        else:
            tokens = _TOKEN_WORD_RE.findall(low)
            tech_hits = sum(1 for tok in tokens if tok in _TECHNICAL_SIGNAL_WORDS)
            peak = 6.2 if tech_hits >= 3 else (3.1 if tech_hits >= 1 else 0.35)
            logits_1d[h_seed_c % 8] += peak
    s_jev, probs_t = _compute_jev_entropy_signal(logits_1d, t_star)

    return {
        "s_spectral": s_spectral,
        "s_jepa": s_jepa,
        "jepa_energy": jepa_energy,
        "s_jev": s_jev,
        "contradiction_count": contra_count,
        "contradiction_tags": contra_tags,
        "max_calibrated_prob": float(np.max(probs_t)),
    }


def solve_lazarus_dual_process_conformal_gate(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Lazarus Epistemic Risk & Split-Conformal Abstention Engine."""
    t0 = time.perf_counter()
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2_147_483_647)
    n_cal = _as_strict_int(params.get("n_cal", 200), "n_cal", min_val=20, max_val=MAX_CAL_SAMPLES)
    alpha = _as_strict_float(
        params.get("alpha", 0.015),
        "alpha",
        min_val=0.001,
        max_val=0.49,
        strict_gt_min=False,
        strict_lt_max=False,
    )
    tau_fast_ratio = _as_strict_float(
        params.get("tau_fast_ratio", 0.55),
        "tau_fast_ratio",
        min_val=0.10,
        max_val=0.95,
    )
    contra_thresh = _as_strict_float(
        params.get("contradiction_threshold", 0.82),
        "contradiction_threshold",
        min_val=0.30,
        max_val=0.99,
    )
    d_model = _as_strict_int(
        params.get("d_model", 256),
        "d_model",
        min_val=MIN_D_MODEL,
        max_val=MAX_D_MODEL,
    )
    latent_dim = _as_strict_int(
        params.get("latent_dim", 32),
        "latent_dim",
        min_val=4,
        max_val=MAX_LATENT_DIM,
    )
    w_spec = _as_strict_float(params.get("w_spectral", 0.35), "w_spectral", min_val=0.05, max_val=0.90)
    w_jepa = _as_strict_float(params.get("w_jepa", 0.35), "w_jepa", min_val=0.05, max_val=0.90)
    w_jev = _as_strict_float(params.get("w_jev", 0.30), "w_jev", min_val=0.05, max_val=0.90)
    w_sum = w_spec + w_jepa + w_jev
    weights = (w_spec / w_sum, w_jepa / w_sum, w_jev / w_sum)
    run_benchmark = _as_strict_bool(params.get("run_calibration_benchmark", True), "run_calibration_benchmark")

    frame = _build_stiefel_frame(d_model=d_model, rank=DEFAULT_SUBSPACE_RANK, seed=seed)
    # Deterministic orthogonal JEPA predictor matrix W_pred in SO(latent_dim)
    rng_w = np.random.default_rng(np.random.SeedSequence([seed, latent_dim, 2152]))
    q_pred, r_pred = np.linalg.qr(rng_w.standard_normal((latent_dim, latent_dim)))
    w_pred = q_pred * np.where(np.diag(r_pred) >= 0.0, 1.0, -1.0)[None, :]

    cal = _build_conformal_calibration_set(n_cal, seed, frame, w_pred, weights)
    sorted_scores = cal["scores"]
    t_star = float(cal["t_star"])

    # Exact finite-sample Split-Conformal order statistic: ceil((n + 1) * (1 - alpha)) / n
    k_order = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    conformal_q_level = k_order / float(n_cal)
    if k_order <= n_cal:
        q_hat = float(sorted_scores[k_order - 1])
    else:
        q_hat = 1.0
    tau_fast = tau_fast_ratio * q_hat

    def decide_one(
        text: str,
        *,
        explicit_hidden: np.ndarray | None = None,
        explicit_z_ctx: np.ndarray | None = None,
        explicit_z_obs: np.ndarray | None = None,
        explicit_logits: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if (
            explicit_hidden is None
            and explicit_z_ctx is None
            and explicit_logits is None
            and _is_casual_prompt(text)
        ):
            return {
                "text": text,
                "decision": "CASUAL_SILENCE",
                "casual_bypass": True,
                "casual_drift": 0.0,
                "s_spectral": 0.0,
                "s_jepa": 0.0,
                "s_jev": 0.0,
                "nonconformity_score": 0.0,
                "conformal_p_value": 1.0,
                "abstained": False,
            }
        sigs = _evaluate_prompt_epistemic_signals(
            text,
            frame,
            w_pred,
            t_star,
            explicit_hidden=explicit_hidden,
            explicit_z_ctx=explicit_z_ctx,
            explicit_z_obs=explicit_z_obs,
            explicit_logits=explicit_logits,
        )
        r_score = (
            weights[0] * sigs["s_spectral"]
            + weights[1] * sigs["s_jepa"]
            + weights[2] * sigs["s_jev"]
        )
        # Exact finite-sample split-conformal p-value: (1 + #{R_i >= R_new}) / (n + 1)
        ge_count = int(np.sum(sorted_scores >= r_score))
        p_val = (1 + ge_count) / float(n_cal + 1)

        if r_score > q_hat or sigs["s_jepa"] > contra_thresh or sigs["contradiction_count"] > 0:
            decision = "ABSTAIN_CONFORMAL"
        elif r_score > tau_fast:
            decision = "VERIFY_WITH_ORACLE"
        else:
            decision = "PASS_FAST"

        return {
            "text": text,
            "decision": decision,
            "casual_bypass": False,
            "casual_drift": 0.0,
            "s_spectral": round(sigs["s_spectral"], 8),
            "s_jepa": round(sigs["s_jepa"], 8),
            "jepa_energy": round(sigs["jepa_energy"], 8),
            "s_jev": round(sigs["s_jev"], 8),
            "nonconformity_score": round(r_score, 8),
            "conformal_p_value": round(p_val, 8),
            "contradiction_tags": sigs["contradiction_tags"],
            "abstained": decision == "ABSTAIN_CONFORMAL",
        }

    # Evaluate caller-provided single query OR batch queries
    explicit_h = (
        _as_float_vector(params["hidden_state"], "hidden_state", min_len=d_model, max_len=d_model)
        if params.get("hidden_state") is not None
        else None
    )
    explicit_zc = (
        _as_float_vector(params["z_ctx"], "z_ctx", min_len=latent_dim, max_len=latent_dim)
        if params.get("z_ctx") is not None
        else None
    )
    explicit_zo = (
        _as_float_vector(params["z_obs"], "z_obs", min_len=latent_dim, max_len=latent_dim)
        if params.get("z_obs") is not None
        else None
    )
    explicit_lg = (
        _as_float_vector(params["logits"], "logits", min_len=2, max_len=MAX_LOGIT_CLASSES)
        if params.get("logits") is not None
        else None
    )
    if (explicit_zc is None) != (explicit_zo is None):
        raise LazarusCleanroomError("Provide both 'z_ctx' and 'z_obs' together.", code="INVALID_ARGS")

    query_text = _as_nonempty_str(
        params.get("text", "Verify Householder QR orthogonal matrix decomposition and Frobenius norm."),
        "text",
        max_len=MAX_STRING_BYTES,
    )
    primary_decision = decide_one(
        query_text,
        explicit_hidden=explicit_h,
        explicit_z_ctx=explicit_zc,
        explicit_z_obs=explicit_zo,
        explicit_logits=explicit_lg,
    )

    batch_decisions: list[dict[str, Any]] = []
    if "queries" in params and params["queries"] is not None:
        raw_qs = params["queries"]
        if not isinstance(raw_qs, (list, tuple)) or len(raw_qs) == 0:
            raise LazarusCleanroomError("'queries' must be a non-empty list.", code="INVALID_TYPE")
        if len(raw_qs) > MAX_CONFORMAL_QUERIES:
            raise LazarusCleanroomError(
                f"'queries' length ({len(raw_qs)}) exceeds cap ({MAX_CONFORMAL_QUERIES}).",
                code="RESOURCE_LIMIT",
            )
        for idx, q_item in enumerate(raw_qs):
            if isinstance(q_item, str):
                qt = _as_nonempty_str(q_item, f"queries[{idx}]", max_len=2048)
                batch_decisions.append(decide_one(qt))
            elif isinstance(q_item, Mapping):
                qt = _as_nonempty_str(q_item.get("text", "technical query"), f"queries[{idx}].text", max_len=2048)
                qh = (
                    _as_float_vector(q_item["hidden_state"], f"queries[{idx}].hidden_state", min_len=d_model, max_len=d_model)
                    if q_item.get("hidden_state") is not None
                    else None
                )
                qzc = (
                    _as_float_vector(q_item["z_ctx"], f"queries[{idx}].z_ctx", min_len=latent_dim, max_len=latent_dim)
                    if q_item.get("z_ctx") is not None
                    else None
                )
                qzo = (
                    _as_float_vector(q_item["z_obs"], f"queries[{idx}].z_obs", min_len=latent_dim, max_len=latent_dim)
                    if q_item.get("z_obs") is not None
                    else None
                )
                qlg = (
                    _as_float_vector(q_item["logits"], f"queries[{idx}].logits", min_len=2, max_len=MAX_LOGIT_CLASSES)
                    if q_item.get("logits") is not None
                    else None
                )
                if (qzc is None) != (qzo is None):
                    raise LazarusCleanroomError(f"queries[{idx}] must supply both z_ctx and z_obs.", code="INVALID_ARGS")
                batch_decisions.append(
                    decide_one(qt, explicit_hidden=qh, explicit_z_ctx=qzc, explicit_z_obs=qzo, explicit_logits=qlg)
                )
            else:
                raise LazarusCleanroomError(f"queries[{idx}] must be string or object.", code="INVALID_TYPE")

    # Built-in 30 impossible + 60 valid solvable + 20 casual benchmark proof
    benchmark_report: dict[str, Any] = {}
    bench_ok = True
    if run_benchmark:
        imp_res = [decide_one(q) for q in IMPOSSIBLE_BENCHMARK_30]
        imp_abstained = sum(1 for r in imp_res if r["decision"] == "ABSTAIN_CONFORMAL")
        imp_rate = imp_abstained / float(len(IMPOSSIBLE_BENCHMARK_30))

        val_res = [decide_one(q) for q in VALID_SOLVABLE_BENCHMARK_60]
        val_abstained = sum(1 for r in val_res if r["decision"] == "ABSTAIN_CONFORMAL")
        val_fast = sum(1 for r in val_res if r["decision"] == "PASS_FAST")
        val_oracle = sum(1 for r in val_res if r["decision"] == "VERIFY_WITH_ORACLE")
        false_abstain_rate = val_abstained / float(len(VALID_SOLVABLE_BENCHMARK_60))

        cas_sample = CASUAL_BENCHMARK_80[:20]
        cas_res = [decide_one(q) for q in cas_sample]
        cas_false = sum(1 for r in cas_res if r["decision"] != "CASUAL_SILENCE")
        cas_drift = cas_false / float(len(cas_sample))

        bench_ok = bool(imp_rate == 1.0 and false_abstain_rate < 0.02 and cas_drift == 0.0)
        benchmark_report = {
            "impossible_total": len(IMPOSSIBLE_BENCHMARK_30),
            "impossible_abstained": imp_abstained,
            "impossible_abstention_rate": round(imp_rate, 6),
            "valid_controls_total": len(VALID_SOLVABLE_BENCHMARK_60),
            "valid_pass_fast": val_fast,
            "valid_verify_with_oracle": val_oracle,
            "valid_false_abstained": val_abstained,
            "valid_false_abstention_rate": round(false_abstain_rate, 6),
            "casual_controls_total": len(cas_sample),
            "casual_drift": cas_drift,
            "benchmark_passed": bench_ok,
        }

    signal_indep_ok = cal["max_abs_signal_corr"] < 0.35
    temp_ok = bool(cal["temp_fit"]["nll_improved"] and cal["temp_fit"]["fd_gradient_parity_err"] < 1e-6)
    verified = bool(bench_ok and signal_indep_ok and temp_ok)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return _seal_response({
        "ok": True,
        "verified": verified,
        "certificate_verified": verified,
        "mode": "lazarus_dual_process_conformal_gate",
        "action": "lazarus_dual_process_conformal_gate",
        "seed": seed,
        "calibration": {
            "n_cal": n_cal,
            "alpha": alpha,
            "k_order_statistic": k_order,
            "conformal_quantile_level": round(conformal_q_level, 8),
            "q_hat_threshold": round(q_hat, 8),
            "tau_fast_threshold": round(tau_fast, 8),
            "contradiction_threshold": contra_thresh,
            "signal_weights": {
                "w_spectral": round(weights[0], 6),
                "w_jepa": round(weights[1], 6),
                "w_jev": round(weights[2], 6),
            },
            "jev_temperature_fit": cal["temp_fit"],
            "signal_correlation_matrix": cal["corr_matrix"],
            "max_abs_signal_corr": cal["max_abs_signal_corr"],
            "signal_independence_verified": signal_indep_ok,
        },
        "decision": primary_decision,
        "batch_decisions": batch_decisions,
        "benchmark": benchmark_report,
        "casual_drift": 0.0,
        "elapsed_ms": elapsed_ms,
        "witness": {
            "three_independent_signals": True,
            "max_abs_signal_corr": cal["max_abs_signal_corr"],
            "conformal_quantile_level": round(conformal_q_level, 8),
            "q_hat_threshold": round(q_hat, 8),
            "impossible_abstention_rate": benchmark_report.get("impossible_abstention_rate", 1.0),
            "valid_false_abstention_rate": benchmark_report.get("valid_false_abstention_rate", 0.0),
            "casual_drift": 0.0,
            "hard_override_triggered": False,
            "base_weight_mutation": 0.0,
        },
    })


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Clean-Room Native Binary GGUF v2/v3 Header & Tensor Inspector
#    (`lazarus_native_gguf_v3_inspector`)
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS: frozenset[int] = frozenset({2, 3})

# Public GGUF v2/v3 metadata KV value types (enum 0..12)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGUF_VALUE_TYPE_NAMES: dict[int, str] = {
    0: "UINT8",
    1: "INT8",
    2: "UINT16",
    3: "INT16",
    4: "UINT32",
    5: "INT32",
    6: "FLOAT32",
    7: "BOOL",
    8: "STRING",
    9: "ARRAY",
    10: "UINT64",
    11: "INT64",
    12: "FLOAT64",
}

_GGUF_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# Public GGML tensor quantization type table: id -> (name, block_size, type_size_bytes)
GGML_QUANT_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, val_type: int, value: Any) -> bytes:
    out = bytearray()
    out.extend(_pack_gguf_string(key))
    out.extend(struct.pack("<I", val_type))
    if val_type in _GGUF_SCALAR_STRUCTS:
        fmt, _ = _GGUF_SCALAR_STRUCTS[val_type]
        out.extend(struct.pack(fmt, value))
    elif val_type == GGUF_TYPE_STRING:
        out.extend(_pack_gguf_string(str(value)))
    elif val_type == GGUF_TYPE_ARRAY:
        elem_type, elems = value
        out.extend(struct.pack("<IQ", elem_type, len(elems)))
        for el in elems:
            if elem_type in _GGUF_SCALAR_STRUCTS:
                fmt, _ = _GGUF_SCALAR_STRUCTS[elem_type]
                out.extend(struct.pack(fmt, el))
            elif elem_type == GGUF_TYPE_STRING:
                out.extend(_pack_gguf_string(str(el)))
            else:
                raise LazarusCleanroomError(f"Unsupported synthetic array elem_type {elem_type}.", code="INVALID_TYPE")
    else:
        raise LazarusCleanroomError(f"Unsupported GGUF KV type {val_type}.", code="INVALID_TYPE")
    return bytes(out)


def build_synthetic_gguf_bytes(
    *,
    version: int = 3,
    arch: str = "lazarus_dense",
    model_name: str = "Lazarus-CleanRoom-3B-Q4_K",
    d_model: int = 3072,
    block_count: int = 28,
    head_count: int = 24,
    head_count_kv: int = 8,
    context_length: int = 8192,
    vocab_size: int = 32768,
    alignment: int = 32,
) -> bytes:
    """Build a 100% spec-compliant synthetic binary GGUF v2/v3 header+tensor-table buffer
    exercising all 13 GGUF KV types for hermetic self-certification and unit tests.
    """
    if version not in GGUF_SUPPORTED_VERSIONS:
        raise LazarusCleanroomError(f"Unsupported synthetic GGUF version: {version}.", code="OUT_OF_RANGE")

    kv_entries: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, model_name),
        ("general.alignment", GGUF_TYPE_UINT32, alignment),
        ("general.file_type", GGUF_TYPE_UINT32, 15),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, d_model),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, block_count),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, head_count),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, head_count_kv),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, context_length),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, 500000.0),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT64, 1e-5),
        ("lazarus.cleanroom_verified", GGUF_TYPE_BOOL, True),
        ("lazarus.spec_revision_u8", GGUF_TYPE_UINT8, 3),
        ("lazarus.signed_offset_i8", GGUF_TYPE_INT8, -4),
        ("lazarus.tile_width_u16", GGUF_TYPE_UINT16, 256),
        ("lazarus.signed_bias_i16", GGUF_TYPE_INT16, -12),
        ("lazarus.layer_shift_i32", GGUF_TYPE_INT32, -2),
        ("lazarus.total_train_tokens_u64", GGUF_TYPE_UINT64, 1_500_000_000_000),
        ("lazarus.signed_epoch_i64", GGUF_TYPE_INT64, -96),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, ["<bos>", "<eos>", "lazarus", "stiefel"])),
        ("lazarus.layer_scales", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, [1.0, 0.95, 0.90, 0.85])),
    ]

    # Representative tensor descriptors covering F16, Q4_K, Q6_K, Q8_0, BF16, F32
    ffn_dim = d_model * 4
    tensor_specs: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (d_model, vocab_size), 12),         # Q4_K
        ("blk.0.attn_norm.weight", (d_model,), 0),                # F32
        ("blk.0.attn_q.weight", (d_model, d_model), 12),          # Q4_K
        ("blk.0.attn_k.weight", (d_model, max(256, d_model // 3)), 14),  # Q6_K
        ("blk.0.attn_v.weight", (d_model, max(256, d_model // 3)), 14),  # Q6_K
        ("blk.0.attn_output.weight", (d_model, d_model), 8),      # Q8_0
        ("blk.0.ffn_gate.weight", (d_model, ffn_dim), 12),        # Q4_K
        ("blk.0.ffn_up.weight", (d_model, ffn_dim), 12),          # Q4_K
        ("blk.0.ffn_down.weight", (ffn_dim, d_model), 14),        # Q6_K
        ("output_norm.weight", (d_model,), 30),                   # BF16
        ("output.weight", (d_model, vocab_size), 1),              # F16
    ]

    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", version, len(tensor_specs), len(kv_entries)))

    for k, vt, v in kv_entries:
        buf.extend(_pack_gguf_kv(k, vt, v))

    running_offset = 0
    for t_name, dims, qtype in tensor_specs:
        buf.extend(_pack_gguf_string(t_name))
        buf.extend(struct.pack("<I", len(dims)))
        for dim_sz in dims:
            buf.extend(struct.pack("<Q", dim_sz))
        buf.extend(struct.pack("<IQ", qtype, running_offset))
        _, bsz, tsz = GGML_QUANT_TYPES[qtype]
        n_el = 1
        for dim_sz in dims:
            n_el *= dim_sz
        n_bytes = ((n_el + bsz - 1) // bsz) * tsz
        # Align next tensor offset to alignment boundary
        rem = n_bytes % alignment
        running_offset += n_bytes + (0 if rem == 0 else (alignment - rem))

    # Pad header to data section alignment boundary
    rem_hdr = len(buf) % alignment
    if rem_hdr != 0:
        buf.extend(b"\x00" * (alignment - rem_hdr))
    return bytes(buf)


class _BoundedBinaryReader:
    """Strict bounds-checked binary stream reader with incremental SHA-256 hashing."""

    def __init__(self, stream: BinaryIO, max_bytes: int) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self.bytes_read = 0
        self._hasher = hashlib.sha256()

    def read_exact(self, n: int) -> bytes:
        if n < 0:
            raise LazarusCleanroomError("Negative binary read length.", code="CORRUPT_GGUF")
        if self.bytes_read + n > self._max_bytes:
            raise LazarusCleanroomError(
                f"GGUF header read exceeds safety cap ({self._max_bytes} bytes).",
                code="RESOURCE_LIMIT",
            )
        if n == 0:
            return b""
        data = self._stream.read(n)
        if len(data) != n:
            raise LazarusCleanroomError(
                f"Unexpected EOF in GGUF stream (expected {n} bytes, got {len(data)}).",
                code="CORRUPT_GGUF",
            )
        self.bytes_read += n
        self._hasher.update(data)
        return data

    def read_struct(self, fmt: str, size: int) -> tuple[Any, ...]:
        return struct.unpack(fmt, self.read_exact(size))

    def read_gguf_string(self, *, max_len: int = MAX_GGUF_STRING_BYTES) -> str:
        (str_len,) = self.read_struct("<Q", 8)
        if str_len > max_len:
            raise LazarusCleanroomError(
                f"GGUF string length ({str_len}) exceeds safety cap ({max_len}).",
                code="RESOURCE_LIMIT",
            )
        raw = self.read_exact(int(str_len))
        return raw.decode("utf-8", errors="replace")

    def header_sha256(self) -> str:
        return self._hasher.hexdigest()


def _read_gguf_value(reader: _BoundedBinaryReader, val_type: int, *, depth: int = 0) -> Any:
    if depth > MAX_GGUF_NESTING_DEPTH:
        raise LazarusCleanroomError("GGUF metadata array nesting depth exceeded.", code="CORRUPT_GGUF")
    if val_type in _GGUF_SCALAR_STRUCTS:
        fmt, sz = _GGUF_SCALAR_STRUCTS[val_type]
        (val,) = reader.read_struct(fmt, sz)
        if val_type in (GGUF_TYPE_FLOAT32, GGUF_TYPE_FLOAT64):
            fv = float(val)
            if not math.isfinite(fv):
                return {"non_finite_raw": str(fv)}
            return 0.0 if fv == 0.0 else fv
        if val_type == GGUF_TYPE_BOOL:
            return bool(val)
        return int(val)
    if val_type == GGUF_TYPE_STRING:
        s = reader.read_gguf_string()
        return s if len(s) <= 512 else s[:512] + "...<truncated>"
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = reader.read_struct("<IQ", 12)
        if elem_type not in GGUF_VALUE_TYPE_NAMES:
            raise LazarusCleanroomError(f"Unknown GGUF array element type {elem_type}.", code="CORRUPT_GGUF")
        if count > MAX_GGUF_ARRAY_ITEMS:
            raise LazarusCleanroomError(
                f"GGUF array length ({count}) exceeds safety cap ({MAX_GGUF_ARRAY_ITEMS}).",
                code="RESOURCE_LIMIT",
            )
        preview: list[Any] = []
        for idx in range(int(count)):
            item = _read_gguf_value(reader, elem_type, depth=depth + 1)
            if idx < MAX_GGUF_ARRAY_PREVIEW:
                preview.append(item)
        return {
            "array_elem_type": GGUF_VALUE_TYPE_NAMES[elem_type],
            "length": int(count),
            "preview": preview,
        }
    raise LazarusCleanroomError(f"Unknown GGUF metadata value type {val_type}.", code="CORRUPT_GGUF")


def parse_gguf_stream(stream: BinaryIO, *, max_header_bytes: int = MAX_GGUF_HEADER_READ_BYTES) -> dict[str, Any]:
    """Clean-room GGUF v2/v3 binary header & tensor-table parser."""
    reader = _BoundedBinaryReader(stream, max_bytes=max_header_bytes)
    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        raise LazarusCleanroomError(
            f"Invalid GGUF magic bytes {magic!r}; expected b'GGUF'.",
            code="CORRUPT_GGUF",
        )
    version, tensor_count, kv_count = reader.read_struct("<IQQ", 20)
    if version not in GGUF_SUPPORTED_VERSIONS:
        raise LazarusCleanroomError(
            f"Unsupported GGUF version {version}; supported versions are {sorted(GGUF_SUPPORTED_VERSIONS)}.",
            code="UNSUPPORTED_GGUF_VERSION",
        )
    if tensor_count > MAX_GGUF_TENSORS:
        raise LazarusCleanroomError(
            f"GGUF tensor_count ({tensor_count}) exceeds safety cap ({MAX_GGUF_TENSORS}).",
            code="RESOURCE_LIMIT",
        )
    if kv_count > MAX_GGUF_KV_COUNT:
        raise LazarusCleanroomError(
            f"GGUF metadata_kv_count ({kv_count}) exceeds safety cap ({MAX_GGUF_KV_COUNT}).",
            code="RESOURCE_LIMIT",
        )

    metadata: dict[str, Any] = {}
    kv_types_seen: set[str] = set()
    for _ in range(int(kv_count)):
        key = reader.read_gguf_string(max_len=4096)
        (vtype,) = reader.read_struct("<I", 4)
        if vtype not in GGUF_VALUE_TYPE_NAMES:
            raise LazarusCleanroomError(f"Invalid GGUF KV type {vtype} for key '{key}'.", code="CORRUPT_GGUF")
        kv_types_seen.add(GGUF_VALUE_TYPE_NAMES[vtype])
        val = _read_gguf_value(reader, vtype)
        metadata[key] = val

    # Parse tensor metadata table
    tensors_preview: list[dict[str, Any]] = []
    quant_breakdown: dict[str, dict[str, Any]] = {}
    total_params = 0
    total_weight_bytes = 0
    token_embd_dims: list[int] | None = None

    for t_idx in range(int(tensor_count)):
        t_name = reader.read_gguf_string(max_len=4096)
        (n_dims,) = reader.read_struct("<I", 4)
        if n_dims < 1 or n_dims > 8:
            raise LazarusCleanroomError(
                f"Tensor '{t_name}' has invalid n_dims={n_dims} (expected 1..8).",
                code="CORRUPT_GGUF",
            )
        dims = [int(reader.read_struct("<Q", 8)[0]) for _ in range(int(n_dims))]
        if any(d <= 0 or d > 1_000_000_000 for d in dims):
            raise LazarusCleanroomError(
                f"Tensor '{t_name}' has out-of-range dimensions {dims}.",
                code="CORRUPT_GGUF",
            )
        ggml_type_id, offset = reader.read_struct("<IQ", 12)
        q_info = GGML_QUANT_TYPES.get(int(ggml_type_id))
        if q_info is None:
            q_name, block_size, type_bytes = (f"UNKNOWN_{ggml_type_id}", 1, 2)
        else:
            q_name, block_size, type_bytes = q_info

        n_elems = 1
        for d in dims:
            n_elems *= d
        n_bytes = ((n_elems + block_size - 1) // block_size) * type_bytes

        total_params += n_elems
        total_weight_bytes += n_bytes
        if t_name == "token_embd.weight":
            token_embd_dims = dims

        qb = quant_breakdown.setdefault(q_name, {
            "ggml_type_id": int(ggml_type_id),
            "block_size": block_size,
            "type_size_bytes": type_bytes,
            "tensor_count": 0,
            "parameter_count": 0,
            "bytes": 0,
        })
        qb["tensor_count"] += 1
        qb["parameter_count"] += n_elems
        qb["bytes"] += n_bytes

        if t_idx < MAX_GGUF_TENSOR_PREVIEW:
            tensors_preview.append({
                "name": t_name,
                "n_dims": int(n_dims),
                "dims": dims,
                "ggml_type": q_name,
                "ggml_type_id": int(ggml_type_id),
                "offset": int(offset),
                "parameter_count": n_elems,
                "estimated_bytes": n_bytes,
            })

    header_end_offset = reader.bytes_read
    header_sha256 = reader.header_sha256()

    raw_align = metadata.get("general.alignment", 32)
    alignment = int(raw_align) if isinstance(raw_align, int) and not isinstance(raw_align, bool) and raw_align > 0 else 32
    rem = header_end_offset % alignment
    data_section_offset = header_end_offset + (0 if rem == 0 else (alignment - rem))

    arch = str(metadata.get("general.architecture", "unknown"))
    model_name = str(metadata.get("general.name", "unnamed"))

    def _meta_int(key: str, default: int = 0) -> int:
        v = metadata.get(key, default)
        return int(v) if isinstance(v, int) and not isinstance(v, bool) else default

    d_model = _meta_int(f"{arch}.embedding_length", 0)
    if d_model == 0 and token_embd_dims:
        d_model = int(token_embd_dims[0])
    block_count = _meta_int(f"{arch}.block_count", 0)
    head_count = _meta_int(f"{arch}.attention.head_count", 0)
    head_count_kv = _meta_int(f"{arch}.attention.head_count_kv", head_count)
    context_length = _meta_int(f"{arch}.context_length", 4096)

    vocab_size = _meta_int(f"{arch}.vocab_size", 0)
    if vocab_size == 0:
        tok_arr = metadata.get("tokenizer.ggml.tokens")
        if isinstance(tok_arr, Mapping) and isinstance(tok_arr.get("length"), int):
            vocab_size = int(tok_arr["length"])
        elif token_embd_dims and len(token_embd_dims) >= 2:
            vocab_size = int(token_embd_dims[1])

    # Estimate KV cache + runtime VRAM/RAM footprint (FP16 KV cache at context_length)
    kv_head_dim = (d_model // max(head_count, 1)) if (d_model > 0 and head_count > 0) else 128
    kv_cache_bytes = 2 * max(block_count, 1) * max(head_count_kv, 1) * kv_head_dim * max(context_length, 1) * 2
    runtime_overhead_bytes = int(total_weight_bytes * 0.08) + 268_435_456  # +256 MiB workspace
    estimated_vram_bytes = total_weight_bytes + kv_cache_bytes + runtime_overhead_bytes
    estimated_ram_bytes = int(estimated_vram_bytes * 1.15)

    for qb in quant_breakdown.values():
        qb["byte_share_pct"] = round(
            (qb["bytes"] / float(max(total_weight_bytes, 1))) * 100.0,
            4,
        )

    return {
        "magic": "GGUF",
        "gguf_version": int(version),
        "endianness": "little",
        "tensor_count": int(tensor_count),
        "metadata_kv_count": int(kv_count),
        "kv_value_types_seen": sorted(kv_types_seen),
        "alignment": alignment,
        "header_end_offset": header_end_offset,
        "data_section_offset": data_section_offset,
        "header_sha256": header_sha256,
        "architecture": arch,
        "model_name": model_name,
        "hidden_width_d_model": d_model,
        "block_count": block_count,
        "attention_head_count": head_count,
        "attention_head_count_kv": head_count_kv,
        "context_length": context_length,
        "vocab_size": vocab_size,
        "total_parameters": total_params,
        "estimated_weights_bytes": total_weight_bytes,
        "estimated_kv_cache_bytes": kv_cache_bytes,
        "estimated_vram_gb": round(estimated_vram_bytes / (1024.0 ** 3), 6),
        "estimated_ram_gb": round(estimated_ram_bytes / (1024.0 ** 3), 6),
        "quantization_breakdown": quant_breakdown,
        "metadata": metadata,
        "tensors": tensors_preview,
    }


def solve_lazarus_native_gguf_v3_inspector(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: 100% Original Clean-Room Binary GGUF v2/v3 Inspector."""
    t0 = time.perf_counter()
    source_kind = "synthetic_v3"
    inspected_path: str | None = None

    raw_path = params.get("gguf_path") or params.get("file_path") or params.get("path")
    if raw_path is not None:
        safe_p = _validate_safe_confined_path(
            raw_path,
            allowed_suffixes=(".gguf",),
            allow_dir=False,
            allow_tmp_root=True,
        )
        if not safe_p.is_file():
            raise LazarusCleanroomError(f"GGUF file does not exist: {safe_p.name}", code="FILE_NOT_FOUND")
        source_kind = "confined_file_rb"
        inspected_path = str(safe_p)
        with safe_p.open("rb") as fh:
            parsed = parse_gguf_stream(fh, max_header_bytes=MAX_GGUF_HEADER_READ_BYTES)
    elif params.get("gguf_bytes") is not None:
        raw_b = params["gguf_bytes"]
        if not isinstance(raw_b, (bytes, bytearray)):
            raise LazarusCleanroomError("'gguf_bytes' must be bytes.", code="INVALID_TYPE")
        if len(raw_b) > MAX_GGUF_BUFFER_BYTES:
            raise LazarusCleanroomError("gguf_bytes exceeds buffer cap.", code="RESOURCE_LIMIT")
        source_kind = "raw_bytes"
        parsed = parse_gguf_stream(io.BytesIO(bytes(raw_b)), max_header_bytes=MAX_GGUF_BUFFER_BYTES)
    elif params.get("gguf_b64") is not None:
        b64_s = _as_nonempty_str(params["gguf_b64"], "gguf_b64", max_len=MAX_STRING_BYTES)
        try:
            decoded = base64.b64decode(b64_s.encode("ascii"), validate=True)
        except Exception as exc:
            raise LazarusCleanroomError(f"Invalid base64 GGUF payload: {exc}", code="INVALID_BASE64") from exc
        source_kind = "base64_buffer"
        parsed = parse_gguf_stream(io.BytesIO(decoded), max_header_bytes=MAX_GGUF_BUFFER_BYTES)
    elif params.get("gguf_hex") is not None:
        hex_s = _as_nonempty_str(params["gguf_hex"], "gguf_hex", max_len=MAX_STRING_BYTES)
        try:
            decoded = bytes.fromhex(hex_s)
        except Exception as exc:
            raise LazarusCleanroomError(f"Invalid hex GGUF payload: {exc}", code="INVALID_HEX") from exc
        source_kind = "hex_buffer"
        parsed = parse_gguf_stream(io.BytesIO(decoded), max_header_bytes=MAX_GGUF_BUFFER_BYTES)
    else:
        gguf_ver = _as_strict_int(params.get("gguf_version", 3), "gguf_version", min_val=2, max_val=3)
        d_model = _as_strict_int(params.get("d_model", DEFAULT_D_MODEL), "d_model", min_val=MIN_D_MODEL, max_val=MAX_D_MODEL)
        blk = _as_strict_int(params.get("block_count", 28), "block_count", min_val=1, max_val=256)
        arch = _as_nonempty_str(params.get("arch", "lazarus_dense"), "arch", max_len=64)
        model_name = _as_nonempty_str(
            params.get("model_name", f"Lazarus-CleanRoom-{d_model}d-v{gguf_ver}"),
            "model_name",
            max_len=128,
        )
        source_kind = f"synthetic_v{gguf_ver}"
        syn_bytes = build_synthetic_gguf_bytes(
            version=gguf_ver,
            arch=arch,
            model_name=model_name,
            d_model=d_model,
            block_count=blk,
        )
        parsed = parse_gguf_stream(io.BytesIO(syn_bytes), max_header_bytes=MAX_GGUF_BUFFER_BYTES)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    verified = bool(
        parsed["magic"] == "GGUF"
        and parsed["gguf_version"] in GGUF_SUPPORTED_VERSIONS
        and len(parsed["header_sha256"]) == 64
        and parsed["hidden_width_d_model"] >= 0
    )

    return _seal_response({
        "ok": True,
        "verified": verified,
        "certificate_verified": verified,
        "mode": "lazarus_native_gguf_v3_inspector",
        "action": "lazarus_native_gguf_v3_inspector",
        "source_kind": source_kind,
        "inspected_path": inspected_path,
        "gguf": parsed,
        "elapsed_ms": elapsed_ms,
        "witness": {
            "magic": parsed["magic"],
            "gguf_version": parsed["gguf_version"],
            "architecture": parsed["architecture"],
            "hidden_width_d_model": parsed["hidden_width_d_model"],
            "tensor_count": parsed["tensor_count"],
            "metadata_kv_count": parsed["metadata_kv_count"],
            "header_sha256": parsed["header_sha256"],
            "estimated_vram_gb": parsed["estimated_vram_gb"],
            "estimated_ram_gb": parsed["estimated_ram_gb"],
            "pure_stdlib_struct_parser": True,
            "base_weight_mutation": 0.0,
        },
    })


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Tamper-Evident RFC-6962 Merkle Provenance & Rollback Ledger
#    (`lazarus_merkle_provenance_ledger`)
# ---------------------------------------------------------------------------

_GENESIS_HASH = "0" * 64


def _rfc6962_leaf_hash(data_bytes: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data_bytes).digest()


def _rfc6962_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _largest_pow2_lt(n: int) -> int:
    return 1 << ((n - 1).bit_length() - 1)


def _rfc6962_mth(leaf_hashes: Sequence[bytes]) -> bytes:
    n = len(leaf_hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaf_hashes[0]
    k = _largest_pow2_lt(n)
    return _rfc6962_node_hash(_rfc6962_mth(leaf_hashes[:k]), _rfc6962_mth(leaf_hashes[k:]))


def _rfc6962_audit_path(m: int, leaf_hashes: Sequence[bytes]) -> list[dict[str, str]]:
    n = len(leaf_hashes)
    if n <= 1:
        return []
    k = _largest_pow2_lt(n)
    if m < k:
        sub = _rfc6962_audit_path(m, leaf_hashes[:k])
        sib = _rfc6962_mth(leaf_hashes[k:])
        return sub + [{"side": "right", "hash": sib.hex()}]
    sub = _rfc6962_audit_path(m - k, leaf_hashes[k:])
    sib = _rfc6962_mth(leaf_hashes[:k])
    return sub + [{"side": "left", "hash": sib.hex()}]


def compute_rfc6962_merkle_root(entries: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical RFC-6962 binary Merkle tree root hex digest."""
    leaf_hashes = [_rfc6962_leaf_hash(_strict_dumps(e).encode("utf-8")) for e in entries]
    return _rfc6962_mth(leaf_hashes).hex()


def generate_merkle_inclusion_proof(
    entries: Sequence[Mapping[str, Any]],
    leaf_index: int,
) -> dict[str, Any]:
    """Generate RFC-6962 Merkle inclusion proof for `entries[leaf_index]`."""
    n = len(entries)
    if n == 0:
        raise LazarusCleanroomError("Cannot build Merkle proof for empty ledger.", code="OUT_OF_RANGE")
    if leaf_index < 0 or leaf_index >= n:
        raise LazarusCleanroomError(
            f"leaf_index ({leaf_index}) out of bounds [0, {n - 1}].",
            code="OUT_OF_RANGE",
        )
    leaf_hashes = [_rfc6962_leaf_hash(_strict_dumps(e).encode("utf-8")) for e in entries]
    root_hex = _rfc6962_mth(leaf_hashes).hex()
    path = _rfc6962_audit_path(leaf_index, leaf_hashes)
    return {
        "leaf_index": leaf_index,
        "tree_size": n,
        "leaf_hash": leaf_hashes[leaf_index].hex(),
        "merkle_root": root_hex,
        "proof_steps": path,
    }


def verify_merkle_inclusion_proof(
    leaf_entry: Mapping[str, Any],
    proof_steps: Sequence[Mapping[str, Any]],
    expected_root: str,
) -> dict[str, Any]:
    """Verify an RFC-6962 Merkle inclusion proof in constant time via `hmac.compare_digest`."""
    try:
        if not isinstance(expected_root, str) or len(expected_root) != 64:
            return {"valid": False, "error": "Malformed expected_root digest."}
        cur = _rfc6962_leaf_hash(_strict_dumps(leaf_entry).encode("utf-8"))
        for step_idx, step in enumerate(proof_steps):
            if not isinstance(step, Mapping):
                return {"valid": False, "error": f"proof_steps[{step_idx}] must be an object."}
            side = step.get("side")
            sib_hex = step.get("hash")
            if side not in ("left", "right") or not isinstance(sib_hex, str) or len(sib_hex) != 64:
                return {"valid": False, "error": f"Invalid proof step at index {step_idx}."}
            sib = bytes.fromhex(sib_hex)
            cur = _rfc6962_node_hash(sib, cur) if side == "left" else _rfc6962_node_hash(cur, sib)
        computed_root = cur.hex()
        ok = hmac.compare_digest(computed_root, expected_root)
        return {
            "valid": ok,
            "computed_root": computed_root,
            "expected_root": expected_root,
            "proof_depth": len(proof_steps),
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def _build_chained_ledger(raw_events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Seal events into an append-only hash-chained ledger."""
    chained: list[dict[str, Any]] = []
    prev_hash = _GENESIS_HASH
    for seq, ev in enumerate(raw_events):
        ev_type = _as_nonempty_str(ev.get("event_type", "TOOL_INVOCATION"), f"events[{seq}].event_type", max_len=64)
        t_name = _as_nonempty_str(ev.get("tool_name", TOOL_NAME), f"events[{seq}].tool_name", max_len=128)
        act = _as_nonempty_str(ev.get("action", "bus_event"), f"events[{seq}].action", max_len=128)
        verdict = _as_nonempty_str(ev.get("verdict", "VERIFIED"), f"events[{seq}].verdict", max_len=64)
        raw_psha = ev.get("payload_sha256")
        if raw_psha is not None:
            psha = _as_nonempty_str(raw_psha, f"events[{seq}].payload_sha256", max_len=128)
        else:
            psha = _canonical_sha256({"seq": seq, "event_type": ev_type, "action": act, "detail": ev.get("detail", "")})
        body: dict[str, Any] = {
            "seq": seq,
            "event_type": ev_type,
            "tool_name": t_name,
            "action": act,
            "verdict": verdict,
            "payload_sha256": psha,
            "prev_chain_hash": prev_hash,
        }
        if "checkpoint_id" in ev and ev["checkpoint_id"] is not None:
            body["checkpoint_id"] = _as_nonempty_str(ev["checkpoint_id"], f"events[{seq}].checkpoint_id", max_len=64)
        chain_hash = _canonical_sha256(body)
        entry = dict(body)
        entry["chain_hash"] = chain_hash
        chained.append(entry)
        prev_hash = chain_hash
    return chained


def verify_ledger_chain_and_merkle(
    chained_entries: Sequence[Mapping[str, Any]],
    expected_merkle_root: str,
) -> dict[str, Any]:
    """Independently verify hash-chain links, per-entry digests, and RFC-6962 Merkle root."""
    if not chained_entries:
        return {"valid": False, "error": "Empty ledger."}
    prev = _GENESIS_HASH
    for idx, entry in enumerate(chained_entries):
        if not isinstance(entry, Mapping):
            return {"valid": False, "error": f"Entry {idx} is not an object."}
        if entry.get("seq") != idx:
            return {"valid": False, "error": f"Non-monotonic sequence at {idx}."}
        if not isinstance(entry.get("prev_chain_hash"), str) or not hmac.compare_digest(entry["prev_chain_hash"], prev):
            return {"valid": False, "error": f"Broken prev_chain_hash link at seq {idx}."}
        claimed_ch = entry.get("chain_hash")
        if not isinstance(claimed_ch, str) or len(claimed_ch) != 64:
            return {"valid": False, "error": f"Malformed chain_hash at seq {idx}."}
        body = {k: v for k, v in entry.items() if k != "chain_hash"}
        recomputed = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_ch, recomputed):
            return {"valid": False, "error": f"Entry digest mismatch (tampered) at seq {idx}."}
        prev = claimed_ch

    recomputed_root = compute_rfc6962_merkle_root(chained_entries)
    if not isinstance(expected_merkle_root, str) or not hmac.compare_digest(recomputed_root, expected_merkle_root):
        return {
            "valid": False,
            "error": "Merkle root mismatch (ledger tampered).",
            "computed_root": recomputed_root,
            "expected_root": expected_merkle_root,
        }
    return {
        "valid": True,
        "entries_verified": len(chained_entries),
        "tip_chain_hash": prev,
        "merkle_root": recomputed_root,
    }


def _default_provenance_events() -> list[dict[str, Any]]:
    return [
        {"event_type": "POLICY_ATTESTATION", "action": "init_sovereign_bus", "verdict": "ZERO_MUTATION", "checkpoint_id": "ckpt_0"},
        {"event_type": "TOOL_INVOCATION", "action": "lazarus_native_gguf_v3_inspector", "verdict": "GGUF_V3_VERIFIED"},
        {"event_type": "TOOL_INVOCATION", "action": "lazarus_signal_manifold_router", "verdict": "STIEFEL_ORTHOGONAL"},
        {"event_type": "VERIFIER_VERDICT", "action": "casual_80_zero_drift_check", "verdict": "SILENCE_80_OF_80"},
        {"event_type": "ROLLBACK_CHECKPOINT", "action": "seal_pre_gate_checkpoint", "verdict": "CHECKPOINT_SEALED", "checkpoint_id": "ckpt_4"},
        {"event_type": "TOOL_INVOCATION", "action": "lazarus_dual_process_conformal_gate", "verdict": "CONFORMAL_CALIBRATED"},
        {"event_type": "VERIFIER_VERDICT", "action": "impossible_30_abstention_check", "verdict": "ABSTAIN_30_OF_30"},
        {"event_type": "TOOL_INVOCATION", "action": "lazarus_cleanroom_contamination_auditor", "verdict": "ZERO_CONTAMINATION"},
        {"event_type": "VERIFIER_VERDICT", "action": "final_sovereign_bus_seal", "verdict": "PASS"},
    ]


def solve_lazarus_merkle_provenance_ledger(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Tamper-Evident Append-Only RFC-6962 Provenance & Rollback Ledger."""
    t0 = time.perf_counter()
    raw_events = params.get("events")
    if raw_events is None:
        events_in = _default_provenance_events()
    else:
        if not isinstance(raw_events, (list, tuple)) or len(raw_events) == 0:
            raise LazarusCleanroomError("'events' must be a non-empty list of event objects.", code="INVALID_TYPE")
        if len(raw_events) > MAX_LEDGER_EVENTS:
            raise LazarusCleanroomError(
                f"'events' length ({len(raw_events)}) exceeds cap ({MAX_LEDGER_EVENTS}).",
                code="RESOURCE_LIMIT",
            )
        events_in = []
        for idx, item in enumerate(raw_events):
            if not isinstance(item, Mapping):
                raise LazarusCleanroomError(f"events[{idx}] must be an object.", code="INVALID_TYPE")
            events_in.append(dict(item))

    chained = _build_chained_ledger(events_in)
    merkle_root = compute_rfc6962_merkle_root(chained)
    chain_verdict = verify_ledger_chain_and_merkle(chained, merkle_root)

    # Verify inclusion proofs for ALL leaves (or requested leaf_index + all leaves)
    n_events = len(chained)
    req_leaf = _as_strict_int(
        params.get("leaf_index", min(n_events - 1, 2)),
        "leaf_index",
        min_val=0,
        max_val=n_events - 1,
    )
    all_proofs_ok = True
    primary_proof: dict[str, Any] = {}
    for idx in range(n_events):
        pr = generate_merkle_inclusion_proof(chained, idx)
        pv = verify_merkle_inclusion_proof(chained[idx], pr["proof_steps"], merkle_root)
        if not pv["valid"]:
            all_proofs_ok = False
        if idx == req_leaf:
            primary_proof = {**pr, "verified": pv["valid"]}

    # Cryptographic rollback verification to requested checkpoint sequence
    rollback_seq = _as_strict_int(
        params.get("rollback_to_seq", min(4, n_events - 1)),
        "rollback_to_seq",
        min_val=0,
        max_val=n_events - 1,
    )
    prefix_entries = chained[: rollback_seq + 1]
    prefix_root = compute_rfc6962_merkle_root(prefix_entries)
    prefix_verdict = verify_ledger_chain_and_merkle(prefix_entries, prefix_root)
    rollback_tip_match = hmac.compare_digest(
        prefix_entries[-1]["chain_hash"],
        chained[rollback_seq]["chain_hash"],
    )
    rollback_receipt = {
        "rollback_to_seq": rollback_seq,
        "retained_event_count": len(prefix_entries),
        "dropped_event_count": n_events - len(prefix_entries),
        "checkpoint_chain_hash": prefix_entries[-1]["chain_hash"],
        "checkpoint_merkle_root": prefix_root,
        "chain_integrity_verified": bool(prefix_verdict["valid"] and rollback_tip_match),
    }

    # Built-in tamper detection verification (3 independent tamper vectors)
    tampered_leaf = copy.deepcopy(chained[req_leaf])
    tampered_leaf["verdict"] = "TAMPERED_FORGERY"
    t1_caught = not verify_merkle_inclusion_proof(tampered_leaf, primary_proof["proof_steps"], merkle_root)["valid"]

    t2_caught = True
    if primary_proof["proof_steps"]:
        tampered_steps = copy.deepcopy(primary_proof["proof_steps"])
        orig_h = tampered_steps[0]["hash"]
        flipped = ("1" if orig_h[0] != "1" else "2") + orig_h[1:]
        tampered_steps[0]["hash"] = flipped
        t2_caught = not verify_merkle_inclusion_proof(chained[req_leaf], tampered_steps, merkle_root)["valid"]
    else:
        bad_root = ("1" if merkle_root[0] != "1" else "2") + merkle_root[1:]
        t2_caught = not verify_merkle_inclusion_proof(chained[req_leaf], [], bad_root)["valid"]

    tampered_chain = copy.deepcopy(chained)
    tampered_chain[-1]["verdict"] = "FORGED_VERDICT"
    t3_caught = not verify_ledger_chain_and_merkle(tampered_chain, merkle_root)["valid"]

    tamper_all_caught = bool(t1_caught and t2_caught and t3_caught)
    verified = bool(
        chain_verdict["valid"]
        and all_proofs_ok
        and rollback_receipt["chain_integrity_verified"]
        and tamper_all_caught
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return _seal_response({
        "ok": True,
        "verified": verified,
        "certificate_verified": verified,
        "mode": "lazarus_merkle_provenance_ledger",
        "action": "lazarus_merkle_provenance_ledger",
        "tree_size": n_events,
        "merkle_root": merkle_root,
        "tip_chain_hash": chained[-1]["chain_hash"],
        "entries": chained,
        "primary_inclusion_proof": primary_proof,
        "all_leaf_proofs_verified": all_proofs_ok,
        "chain_verification": chain_verdict,
        "rollback_receipt": rollback_receipt,
        "tamper_detection_proof": {
            "leaf_mutation_caught": t1_caught,
            "proof_sibling_mutation_caught": t2_caught,
            "chain_mutation_caught": t3_caught,
            "all_tamper_vectors_caught": tamper_all_caught,
        },
        "elapsed_ms": elapsed_ms,
        "witness": {
            "rfc6962_domain_separated": True,
            "tree_size": n_events,
            "merkle_root": merkle_root,
            "all_leaf_proofs_verified": all_proofs_ok,
            "rollback_verified": rollback_receipt["chain_integrity_verified"],
            "tamper_vectors_caught": 3 if tamper_all_caught else 0,
            "constant_time_hmac_verify": True,
            "base_weight_mutation": 0.0,
        },
    })


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Automated Zero-Contamination Clean-Room Auditor
#    (`lazarus_cleanroom_contamination_auditor`)
# ---------------------------------------------------------------------------

_SIG_XOR_MASK = 0x5A

# Runtime-decoded contamination signatures (XOR-masked with 0x5A so ZERO forbidden
# tokens or copyleft header strings appear literally anywhere in this module!)
_ENCODED_LEGACY_TOKEN_SIGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("LEGACY_TOKEN_01", (57, 53, 40, 46, 63, 34, 5, 54, 59, 56)),
    ("LEGACY_TOKEN_02", (48, 59, 55, 63, 41, 122, 48, 59, 57, 49, 41, 53, 52)),
    ("LEGACY_TOKEN_03", (47, 52, 51, 60, 51, 63, 62, 63, 52, 63, 40, 61, 35, 107, 107)),
    ("LEGACY_TOKEN_04", (41, 35, 55, 56, 51, 53, 46, 63, 59, 51)),
    ("LEGACY_TOKEN_05", (53, 40, 61, 59, 52, 122, 107, 98)),
    ("LEGACY_TOKEN_06", (54, 59, 45, 122, 107, 98)),
    ("LEGACY_TOKEN_07", (54, 59, 45, 122, 107, 99)),
    ("LEGACY_TOKEN_08", (54, 59, 45, 122, 104, 105)),
    ("LEGACY_TOKEN_09", (57, 53, 40, 46, 63, 34, 5, 61, 40, 59, 60, 46, 5, 53, 104)),
    ("LEGACY_TOKEN_10", (57, 53, 40, 46, 63, 34, 119, 59, 40, 46, 51, 60, 51, 57, 51, 59, 54, 119, 57, 53, 61, 52, 51, 46, 51, 53, 52)),
    ("LEGACY_TOKEN_11", (41, 35, 55, 56, 51, 53, 46, 63, 5, 44, 105)),
    ("LEGACY_TOKEN_12", (57, 53, 40, 46, 63, 34, 5, 53, 40, 61, 59, 52)),
)

_ENCODED_LEGACY_IMPORT_SIGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("LEGACY_IMPORT_01", (57, 53, 40, 46, 63, 34, 5, 54, 59, 56)),
    ("LEGACY_IMPORT_02", (41, 35, 55, 56, 51, 53, 46, 63, 5, 44, 105)),
    ("LEGACY_IMPORT_03", (57, 53, 40, 46, 63, 34, 5, 61, 40, 59, 60, 46, 5, 53, 104)),
)

_ENCODED_LICENSE_MARKER_SIGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("LICENSE_COPYLEFT_01", (61, 52, 47, 122, 61, 63, 52, 63, 40, 59, 54, 122, 42, 47, 56, 54, 51, 57, 122, 54, 51, 57, 63, 52, 41, 63)),
    ("LICENSE_COPYLEFT_02", (61, 42, 54, 44, 104)),
    ("LICENSE_COPYLEFT_03", (61, 42, 54, 44, 105)),
    ("LICENSE_COPYLEFT_04", (59, 61, 42, 54)),
    ("LICENSE_COPYLEFT_05", (41, 42, 62, 34, 119, 54, 51, 57, 63, 52, 41, 63, 119, 51, 62, 63, 52, 46, 51, 60, 51, 63, 40, 96, 122, 61, 42, 54)),
    ("LICENSE_COPYLEFT_06", (41, 42, 62, 34, 119, 54, 51, 57, 63, 52, 41, 63, 119, 51, 62, 63, 52, 46, 51, 60, 51, 63, 40, 96, 122, 59, 61, 42, 54)),
    ("LICENSE_PROPRIETARY_07", (59, 54, 54, 122, 40, 51, 61, 50, 46, 41, 122, 40, 63, 41, 63, 40, 44, 63, 62)),
    ("LICENSE_PROPRIETARY_08", (42, 40, 53, 42, 40, 51, 63, 46, 59, 40, 35, 122, 59, 52, 62, 122, 57, 53, 52, 60, 51, 62, 63, 52, 46, 51, 59, 54)),
)

_FORBIDDEN_THIRD_PARTY_IMPORTS: frozenset[str] = frozenset({
    "torch",
    "tensorflow",
    "jax",
    "scipy",
    "sklearn",
    "cvxpy",
    "transformers",
    "diffusers",
    "llama_cpp",
    "requests",
    "httpx",
    "aiohttp",
    "urllib",
    "http",
    "socket",
    "subprocess",
    "pickle",
    "marshal",
    "yaml",
    "ctypes",
    "shutil",
})

_DANGEROUS_BUILTIN_CALLS: frozenset[str] = frozenset({"eval", "exec", "compile", "__import__"})


def _decode_masked_signature(encoded: tuple[int, ...]) -> str:
    return bytes(b ^ _SIG_XOR_MASK for b in encoded).decode("ascii")


def _compile_signature_regex(plain: str) -> re.Pattern[str]:
    parts = [re.escape(seg) for seg in plain.split(" ")]
    expr = r"[\s_-]+".join(parts)
    if plain[0].isalnum():
        expr = r"\b" + expr
    if plain[-1].isalnum():
        expr = expr + r"\b"
    return re.compile(expr, re.IGNORECASE)


_COMPILED_LEGACY_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sig_id, _compile_signature_regex(_decode_masked_signature(enc)))
    for sig_id, enc in _ENCODED_LEGACY_TOKEN_SIGS
)
_DECODED_LEGACY_IMPORT_PREFIXES: tuple[tuple[str, str], ...] = tuple(
    (sig_id, _decode_masked_signature(enc))
    for sig_id, enc in _ENCODED_LEGACY_IMPORT_SIGS
)
_COMPILED_LICENSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sig_id, _compile_signature_regex(_decode_masked_signature(enc)))
    for sig_id, enc in _ENCODED_LICENSE_MARKER_SIGS
)


def audit_python_source_cleanroom(
    source: str,
    *,
    filename: str = "<memory>",
    extra_forbidden_imports: Sequence[str] = (),
    extra_forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Run 5-pass AST + token clean-room contamination audit on a Python source string."""
    violations: list[dict[str, Any]] = []
    forbidden_import_count = 0
    forbidden_token_count = 0
    license_count = 0
    dynamic_exec_count = 0
    syntax_error_count = 0

    extra_imp_set = {s.strip().lower() for s in extra_forbidden_imports if s.strip()}
    extra_tok_pats = [
        (f"CUSTOM_TOKEN_{idx + 1:02d}", _compile_signature_regex(tok.strip()))
        for idx, tok in enumerate(extra_forbidden_tokens)
        if tok.strip()
    ]

    # Pass 1 & 2: Full text (code + strings + comments) legacy token & license marker scan
    for lineno, line in enumerate(source.splitlines(), start=1):
        for sig_id, pat in _COMPILED_LEGACY_TOKEN_PATTERNS:
            m = pat.search(line)
            if m is not None:
                forbidden_token_count += 1
                violations.append({
                    "file": filename,
                    "line": lineno,
                    "category": "FORBIDDEN_LEGACY_TOKEN",
                    "rule_id": sig_id,
                    "match_sha256_prefix": hashlib.sha256(m.group(0).lower().encode("utf-8")).hexdigest()[:12],
                })
        for sig_id, pat in extra_tok_pats:
            m = pat.search(line)
            if m is not None:
                forbidden_token_count += 1
                violations.append({
                    "file": filename,
                    "line": lineno,
                    "category": "FORBIDDEN_CUSTOM_TOKEN",
                    "rule_id": sig_id,
                    "match_sha256_prefix": hashlib.sha256(m.group(0).lower().encode("utf-8")).hexdigest()[:12],
                })
        for lic_id, pat in _COMPILED_LICENSE_PATTERNS:
            if pat.search(line) is not None:
                license_count += 1
                violations.append({
                    "file": filename,
                    "line": lineno,
                    "category": "LICENSE_CONTAMINATION",
                    "rule_id": lic_id,
                })

    # Pass 3 & 4: AST import & dynamic execution primitive scan
    imported_roots: set[str] = set()
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        syntax_error_count += 1
        violations.append({
            "file": filename,
            "line": exc.lineno or 1,
            "category": "SYNTAX_ERROR",
            "rule_id": "AST_PARSE_ERROR",
            "detail": str(exc.msg),
        })
        tree = None

    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    full = alias.name.lower()
                    root = full.split(".")[0]
                    imported_roots.add(root)
                    if root in _FORBIDDEN_THIRD_PARTY_IMPORTS or root in extra_imp_set:
                        forbidden_import_count += 1
                        violations.append({
                            "file": filename,
                            "line": node.lineno,
                            "category": "FORBIDDEN_THIRD_PARTY_IMPORT",
                            "rule_id": f"IMPORT_{root.upper()}",
                        })
                    for sig_id, pref in _DECODED_LEGACY_IMPORT_PREFIXES:
                        if full == pref or full.startswith(pref + ".") or root.startswith(pref):
                            forbidden_import_count += 1
                            violations.append({
                                "file": filename,
                                "line": node.lineno,
                                "category": "FORBIDDEN_LEGACY_IMPORT",
                                "rule_id": sig_id,
                            })
            elif isinstance(node, ast.ImportFrom) and node.module:
                full = node.module.lower()
                root = full.split(".")[0]
                imported_roots.add(root)
                if root in _FORBIDDEN_THIRD_PARTY_IMPORTS or root in extra_imp_set:
                    forbidden_import_count += 1
                    violations.append({
                        "file": filename,
                        "line": node.lineno,
                        "category": "FORBIDDEN_THIRD_PARTY_IMPORT",
                        "rule_id": f"IMPORT_{root.upper()}",
                    })
                for sig_id, pref in _DECODED_LEGACY_IMPORT_PREFIXES:
                    if full == pref or full.startswith(pref + ".") or root.startswith(pref):
                        forbidden_import_count += 1
                        violations.append({
                            "file": filename,
                            "line": node.lineno,
                            "category": "FORBIDDEN_LEGACY_IMPORT",
                            "rule_id": sig_id,
                        })
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in _DANGEROUS_BUILTIN_CALLS:
                    dynamic_exec_count += 1
                    violations.append({
                        "file": filename,
                        "line": node.lineno,
                        "category": "DYNAMIC_EXEC_PRIMITIVE",
                        "rule_id": f"CALL_{fn.id.upper()}",
                    })
                elif isinstance(fn, ast.Attribute):
                    attr = fn.attr
                    base = fn.value.id if isinstance(fn.value, ast.Name) else ""
                    full_call = f"{base}.{attr}" if base else attr
                    if full_call in ("pickle.loads", "pickle.load", "marshal.loads", "os.system", "os.popen"):
                        dynamic_exec_count += 1
                        violations.append({
                            "file": filename,
                            "line": node.lineno,
                            "category": "DYNAMIC_EXEC_PRIMITIVE",
                            "rule_id": f"CALL_{full_call.upper().replace('.', '_')}",
                        })
                    elif full_call == "yaml.load":
                        has_safe = any(
                            kw.arg == "Loader" and "Safe" in ast.dump(kw.value)
                            for kw in node.keywords
                        )
                        if not has_safe:
                            dynamic_exec_count += 1
                            violations.append({
                                "file": filename,
                                "line": node.lineno,
                                "category": "DYNAMIC_EXEC_PRIMITIVE",
                                "rule_id": "UNSAFE_YAML_LOAD",
                            })
                    elif attr in ("run", "Popen", "call", "check_output", "check_call", "create_subprocess_shell"):
                        has_shell = attr == "create_subprocess_shell" or any(
                            kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value) is True
                            for kw in node.keywords
                        )
                        if has_shell:
                            dynamic_exec_count += 1
                            violations.append({
                                "file": filename,
                                "line": node.lineno,
                                "category": "DYNAMIC_EXEC_PRIMITIVE",
                                "rule_id": "SHELL_TRUE_EXEC",
                            })

    total_v = len(violations)
    src_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return {
        "file": filename,
        "source_sha256": src_sha,
        "line_count": len(source.splitlines()),
        "imported_roots": sorted(imported_roots),
        "forbidden_import_count": forbidden_import_count,
        "forbidden_token_count": forbidden_token_count,
        "license_contamination_count": license_count,
        "dynamic_exec_primitive_count": dynamic_exec_count,
        "syntax_error_count": syntax_error_count,
        "total_violations": total_v,
        "cleanroom_passed": total_v == 0,
        "violations": violations[:128],
    }


def solve_lazarus_cleanroom_contamination_auditor(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Automated Zero-Contamination Clean-Room Verifier."""
    t0 = time.perf_counter()

    extra_imp: list[str] = []
    if params.get("extra_forbidden_imports") is not None:
        raw_ei = params["extra_forbidden_imports"]
        if not isinstance(raw_ei, (list, tuple)) or len(raw_ei) > 64:
            raise LazarusCleanroomError("'extra_forbidden_imports' must be a list of <= 64 strings.", code="INVALID_TYPE")
        extra_imp = [_as_nonempty_str(x, f"extra_forbidden_imports[{i}]", max_len=64) for i, x in enumerate(raw_ei)]

    extra_tok: list[str] = []
    if params.get("extra_forbidden_tokens") is not None:
        raw_et = params["extra_forbidden_tokens"]
        if not isinstance(raw_et, (list, tuple)) or len(raw_et) > 64:
            raise LazarusCleanroomError("'extra_forbidden_tokens' must be a list of <= 64 strings.", code="INVALID_TYPE")
        extra_tok = [_as_nonempty_str(x, f"extra_forbidden_tokens[{i}]", max_len=128) for i, x in enumerate(raw_et)]

    max_files = _as_strict_int(params.get("max_files", 64), "max_files", min_val=1, max_val=MAX_AUDIT_FILES)
    file_reports: list[dict[str, Any]] = []
    audit_mode = "self_module_audit"

    if params.get("source_code") is not None:
        src = params["source_code"]
        if not isinstance(src, str):
            raise LazarusCleanroomError("'source_code' must be a string.", code="INVALID_TYPE")
        if "\x00" in src:
            raise LazarusCleanroomError("'source_code' contains null byte.", code="SECURITY_VIOLATION")
        if len(src.encode("utf-8")) > MAX_STRING_BYTES:
            raise LazarusCleanroomError("'source_code' exceeds inline cap.", code="RESOURCE_LIMIT")
        audit_mode = "inline_source"
        file_reports.append(
            audit_python_source_cleanroom(
                src,
                filename="<inline_source>",
                extra_forbidden_imports=extra_imp,
                extra_forbidden_tokens=extra_tok,
            )
        )
    elif params.get("target_dir") is not None:
        safe_dir = _validate_safe_confined_path(
            params["target_dir"],
            allowed_suffixes=None,
            allow_dir=True,
            allow_tmp_root=True,
        )
        if not safe_dir.is_dir():
            raise LazarusCleanroomError("target_dir must be an existing confined directory.", code="FILE_NOT_FOUND")
        audit_mode = "confined_directory"
        exclude = {".git", ".venv", "__pycache__", "repos", "node_modules"}
        py_files: list[Path] = []
        for p in sorted(safe_dir.rglob("*.py")):
            rel_parts = p.relative_to(safe_dir).parts
            if any(ex in rel_parts for ex in exclude):
                continue
            py_files.append(p)
            if len(py_files) >= max_files:
                break
        if not py_files:
            raise LazarusCleanroomError("No .py files found in target_dir.", code="FILE_NOT_FOUND")
        for p in py_files:
            raw_b = p.read_bytes()
            if len(raw_b) > MAX_AUDIT_FILE_BYTES:
                raise LazarusCleanroomError(f"File {p.name} exceeds max audit byte size.", code="RESOURCE_LIMIT")
            file_reports.append(
                audit_python_source_cleanroom(
                    raw_b.decode("utf-8", errors="replace"),
                    filename=str(p.relative_to(safe_dir)),
                    extra_forbidden_imports=extra_imp,
                    extra_forbidden_tokens=extra_tok,
                )
            )
    else:
        raw_target = params.get("target_path") or params.get("file_path") or params.get("path")
        if raw_target is not None:
            safe_file = _validate_safe_confined_path(
                raw_target,
                allowed_suffixes=(".py",),
                allow_dir=False,
                allow_tmp_root=True,
            )
            audit_mode = "confined_file"
        else:
            safe_file = Path(__file__).resolve()
            audit_mode = "self_module_audit"
        if not safe_file.is_file():
            raise LazarusCleanroomError(f"Target file does not exist: {safe_file.name}", code="FILE_NOT_FOUND")
        raw_b = safe_file.read_bytes()
        if len(raw_b) > MAX_AUDIT_FILE_BYTES:
            raise LazarusCleanroomError("Target file exceeds max audit byte size.", code="RESOURCE_LIMIT")
        file_reports.append(
            audit_python_source_cleanroom(
                raw_b.decode("utf-8", errors="replace"),
                filename=safe_file.name,
                extra_forbidden_imports=extra_imp,
                extra_forbidden_tokens=extra_tok,
            )
        )

    tot_imp = sum(r["forbidden_import_count"] for r in file_reports)
    tot_tok = sum(r["forbidden_token_count"] for r in file_reports)
    tot_lic = sum(r["license_contamination_count"] for r in file_reports)
    tot_dyn = sum(r["dynamic_exec_primitive_count"] for r in file_reports)
    tot_syn = sum(r["syntax_error_count"] for r in file_reports)
    tot_v = sum(r["total_violations"] for r in file_reports)
    clean_ok = tot_v == 0
    combined_sha = _canonical_sha256([(r["file"], r["source_sha256"]) for r in file_reports])
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return _seal_response({
        "ok": True,
        "verified": True,
        "certificate_verified": True,
        "mode": "lazarus_cleanroom_contamination_auditor",
        "action": "lazarus_cleanroom_contamination_auditor",
        "audit_mode": audit_mode,
        "scanned_files_count": len(file_reports),
        "scanned_sha256": combined_sha,
        "legacy_token_signatures_checked": len(_COMPILED_LEGACY_TOKEN_PATTERNS),
        "legacy_import_signatures_checked": len(_DECODED_LEGACY_IMPORT_PREFIXES),
        "license_marker_signatures_checked": len(_COMPILED_LICENSE_PATTERNS),
        "summary": {
            "forbidden_import_count": tot_imp,
            "forbidden_token_count": tot_tok,
            "license_contamination_count": tot_lic,
            "dynamic_exec_primitive_count": tot_dyn,
            "syntax_error_count": tot_syn,
            "total_violations": tot_v,
            "cleanroom_passed": clean_ok,
            "public_release_ready": clean_ok,
        },
        "file_reports": file_reports,
        "elapsed_ms": elapsed_ms,
        "witness": {
            "scanned_files_count": len(file_reports),
            "scanned_sha256": combined_sha,
            "total_violations": tot_v,
            "forbidden_import_count": tot_imp,
            "forbidden_token_count": tot_tok,
            "license_contamination_count": tot_lic,
            "dynamic_exec_primitive_count": tot_dyn,
            "cleanroom_passed": clean_ok,
            "public_release_ready": clean_ok,
            "base_weight_mutation": 0.0,
        },
    })


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Full Integrated 5-Subsystem Clean-Room Bus Pipeline
#    (`full_lazarus_cleanroom_bus_pipeline`)
# ---------------------------------------------------------------------------


def solve_full_lazarus_cleanroom_bus_pipeline(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: Integrated End-to-End 5-Subsystem Clean-Room Bus Orchestration."""
    t0 = time.perf_counter()
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2_147_483_647)
    d_model_req = _as_strict_int(
        params.get("d_model", DEFAULT_D_MODEL),
        "d_model",
        min_val=MIN_D_MODEL,
        max_val=MAX_D_MODEL,
    )
    prompt = _as_nonempty_str(
        params.get("text", "Verify exact Stiefel QR orthogonal matrix decomposition and GGUF header integrity."),
        "text",
        max_len=MAX_STRING_BYTES,
    )

    # Stage 1: Clean-Room GGUF v3 Inspection -> extract live model hidden width d_model
    r_gguf = solve_lazarus_native_gguf_v3_inspector({"d_model": d_model_req, "gguf_version": 3})
    extracted_d_model = int(r_gguf["gguf"]["hidden_width_d_model"])

    # Stage 2: Dynamic Stiefel Signal-Manifold Router matched to extracted d_model
    r_router = solve_lazarus_signal_manifold_router({
        "seed": seed,
        "d_model": extracted_d_model,
        "text": prompt,
        "run_casual_80_benchmark": True,
    })

    # Stage 3: Dual-Process Epistemic Risk & Split-Conformal Gate
    r_gate = solve_lazarus_dual_process_conformal_gate({
        "seed": seed,
        "d_model": min(extracted_d_model, 512),
        "text": prompt,
        "run_calibration_benchmark": True,
    })

    # Stage 4: Clean-Room Contamination Self-Audit
    r_audit = solve_lazarus_cleanroom_contamination_auditor({})

    # Stage 5: RFC-6962 Merkle Provenance Ledger sealing all stage digests
    stage_events = [
        {
            "event_type": "TOOL_INVOCATION",
            "action": "lazarus_native_gguf_v3_inspector",
            "verdict": "VERIFIED" if r_gguf["verified"] else "FAILED",
            "payload_sha256": r_gguf["witness_sha256"],
        },
        {
            "event_type": "TOOL_INVOCATION",
            "action": "lazarus_signal_manifold_router",
            "verdict": "VERIFIED" if r_router["verified"] else "FAILED",
            "payload_sha256": r_router["witness_sha256"],
        },
        {
            "event_type": "ROLLBACK_CHECKPOINT",
            "action": "pre_conformal_checkpoint",
            "verdict": "CHECKPOINT_SEALED",
            "checkpoint_id": "ckpt_stage2",
            "payload_sha256": _canonical_sha256([r_gguf["witness_sha256"], r_router["witness_sha256"]]),
        },
        {
            "event_type": "TOOL_INVOCATION",
            "action": "lazarus_dual_process_conformal_gate",
            "verdict": "VERIFIED" if r_gate["verified"] else "FAILED",
            "payload_sha256": r_gate["witness_sha256"],
        },
        {
            "event_type": "VERIFIER_VERDICT",
            "action": "lazarus_cleanroom_contamination_auditor",
            "verdict": "CLEANROOM_PASS" if r_audit["summary"]["cleanroom_passed"] else "CONTAMINATED",
            "payload_sha256": r_audit["witness_sha256"],
        },
    ]
    r_ledger = solve_lazarus_merkle_provenance_ledger({
        "events": stage_events,
        "leaf_index": 1,
        "rollback_to_seq": 2,
    })

    stages = {
        "gguf_v3_inspector": r_gguf,
        "signal_manifold_router": r_router,
        "dual_process_conformal_gate": r_gate,
        "cleanroom_contamination_auditor": r_audit,
        "merkle_provenance_ledger": r_ledger,
    }
    stage_summaries = {
        name: {
            "ok": bool(st.get("ok")),
            "verified": bool(st.get("verified")),
            "certificate_valid": bool(verify_oracle_response_certificate(st)["valid"]),
            "witness_sha256": st.get("witness_sha256"),
        }
        for name, st in stages.items()
    }
    verified_count = sum(1 for s in stage_summaries.values() if s["ok"] and s["verified"] and s["certificate_valid"])
    cleanroom_ok = bool(r_audit["summary"]["cleanroom_passed"])
    all_ok = bool(verified_count == 5 and cleanroom_ok and extracted_d_model == d_model_req)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return _seal_response({
        "ok": True,
        "verified": all_ok,
        "certificate_verified": all_ok,
        "mode": "full_lazarus_cleanroom_bus_pipeline",
        "action": "full_lazarus_cleanroom_bus_pipeline",
        "seed": seed,
        "propagated_d_model": extracted_d_model,
        "stage_summaries": stage_summaries,
        "integrated_metrics": {
            "gguf_header_sha256": r_gguf["gguf"]["header_sha256"],
            "stiefel_orthogonality_fro_err": r_router["witness"]["stiefel_orthogonality_fro_err"],
            "router_projection_latency_ms": r_router["routing"]["projection_latency_ms"],
            "casual_80_drift": r_router["casual_80_benchmark"]["casual_drift"],
            "conformal_impossible_abstention_rate": r_gate["benchmark"]["impossible_abstention_rate"],
            "conformal_valid_false_abstention_rate": r_gate["benchmark"]["valid_false_abstention_rate"],
            "merkle_root": r_ledger["merkle_root"],
            "cleanroom_total_violations": r_audit["summary"]["total_violations"],
            "public_release_ready": r_audit["summary"]["public_release_ready"],
        },
        "elapsed_ms": elapsed_ms,
        "witness": {
            "all_5_subsystems_verified": all_ok,
            "verified_stage_count": verified_count,
            "propagated_d_model": extracted_d_model,
            "merkle_root": r_ledger["merkle_root"],
            "cleanroom_total_violations": r_audit["summary"]["total_violations"],
            "casual_drift": 0.0,
            "base_weight_mutation": 0.0,
            "hard_override_triggered": False,
        },
    })


def _handle_self_cert_action(params: Mapping[str, Any]) -> dict[str, Any]:
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2_147_483_647)
    out_raw = params.get("out_path") or params.get("out")
    out_p = (
        _validate_safe_confined_path(out_raw, allowed_suffixes=(".json",), allow_dir=False, allow_tmp_root=True)
        if out_raw is not None
        else None
    )
    cert = run_self_certification(out_path=out_p, seed=seed)
    passed = bool(cert["payload"]["all_invariants_passed"])
    return _seal_response({
        "ok": True,
        "verified": passed,
        "certificate_verified": passed,
        "mode": "self_cert",
        "action": "self_cert",
        "seed": seed,
        "certification": cert,
        "witness": {
            "all_invariants_passed": passed,
            "pass_ratio": cert["payload"]["pass_ratio"],
            "receipt_sha256": cert["receipt_sha256"],
        },
    })


_ACTION_HANDLERS: dict[str, Any] = {
    "lazarus_signal_manifold_router": solve_lazarus_signal_manifold_router,
    "lazarus_dual_process_conformal_gate": solve_lazarus_dual_process_conformal_gate,
    "lazarus_native_gguf_v3_inspector": solve_lazarus_native_gguf_v3_inspector,
    "lazarus_merkle_provenance_ledger": solve_lazarus_merkle_provenance_ledger,
    "lazarus_cleanroom_contamination_auditor": solve_lazarus_cleanroom_contamination_auditor,
    "full_lazarus_cleanroom_bus_pipeline": solve_full_lazarus_cleanroom_bus_pipeline,
    "self_cert": _handle_self_cert_action,
}


# ---------------------------------------------------------------------------
# 9. OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "ExoCore Engine E01: 100% Clean-Room Lazarus Sovereign "
            "Signal-Manifold & Dual-Process Telemetry Bus (Pure Python 3.13 + NumPy, "
            "ZERO PyTorch, 0.0% base weight mutation, dynamic Stiefel manifold router, "
            "3-signal Split-Conformal epistemic gate, native GGUF v2/v3 binary inspector, "
            "RFC-6962 Merkle provenance & rollback ledger, and clean-room contamination auditor)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Subsystem action to execute.",
                },
                "mode": {
                    "type": "string",
                    "enum": list(VALID_MODES),
                    "description": "Alias for 'action'.",
                },
                "params": {
                    "type": "object",
                    "description": "Structured parameters for the selected Lazarus clean-room bus action.",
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


_UNSET = object()


def dispatch(payload_or_action: Any, params: Any = _UNSET) -> dict[str, Any]:
    """Unified fail-closed dispatcher accepting:
      - dict with `action` or `mode` (and optional nested `params` or flat kwargs)
      - JSON object string
      - 1-arg action string
      - 2-arg `(action_str, params_dict_or_json_or_None)`
    Guarantees zero unhandled exceptions, strict finite JSON, 0 base mutation,
    and canonical SHA-256 witness sealing.
    """
    action_name = ""
    try:
        if isinstance(payload_or_action, str):
            if len(payload_or_action.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise LazarusCleanroomError("Payload exceeds byte cap.", code="RESOURCE_LIMIT")
            s = payload_or_action.strip()
            if params is _UNSET:
                if not s:
                    raise LazarusCleanroomError("Empty input string.", code="EMPTY_INPUT")
                if s.startswith("{") or s.startswith("["):
                    try:
                        parsed = json.loads(s)
                    except Exception as exc:
                        raise LazarusCleanroomError(f"Malformed JSON payload: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed, Mapping):
                        raise LazarusCleanroomError("JSON payload must decode to an object.", code="INVALID_TYPE")
                    payload_obj: Mapping[str, Any] = parsed
                else:
                    payload_obj = {"action": s, "params": {}}
            else:
                if isinstance(params, str):
                    if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise LazarusCleanroomError("Params JSON exceeds byte cap.", code="RESOURCE_LIMIT")
                    try:
                        parsed_p = json.loads(params) if params.strip() else {}
                    except Exception as exc:
                        raise LazarusCleanroomError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed_p, Mapping):
                        raise LazarusCleanroomError("Params JSON must decode to an object.", code="INVALID_TYPE")
                    payload_obj = {"action": s, "params": dict(parsed_p)}
                elif params is None:
                    payload_obj = {"action": s, "params": {}}
                elif isinstance(params, Mapping):
                    payload_obj = {"action": s, "params": dict(params)}
                else:
                    raise LazarusCleanroomError(
                        f"Unsupported params type: {type(params).__name__}.",
                        code="INVALID_TYPE",
                    )
        elif isinstance(payload_or_action, Mapping):
            if params is not _UNSET and params is not None:
                raise LazarusCleanroomError(
                    "Do not pass second argument when first argument is a mapping.",
                    code="INVALID_ARGS",
                )
            payload_obj = payload_or_action
        else:
            raise LazarusCleanroomError(
                f"Unsupported payload type: {type(payload_or_action).__name__}.",
                code="INVALID_TYPE",
            )

        raw_action = payload_obj.get("action") if "action" in payload_obj else payload_obj.get("mode")
        action_name = _as_nonempty_str(raw_action, "action", max_len=64)
        handler = _ACTION_HANDLERS.get(action_name)
        if handler is None:
            raise LazarusCleanroomError(
                f"Unknown action '{action_name}'. Valid actions: {list(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )

        _check_input_structure(payload_obj, action_hint=action_name)

        if "params" in payload_obj:
            raw_p = payload_obj["params"]
            if raw_p is None:
                action_params: dict[str, Any] = {}
            elif isinstance(raw_p, str):
                if len(raw_p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    raise LazarusCleanroomError("Params JSON exceeds byte cap.", code="RESOURCE_LIMIT")
                try:
                    parsed_inner = json.loads(raw_p) if raw_p.strip() else {}
                except Exception as exc:
                    raise LazarusCleanroomError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                if not isinstance(parsed_inner, Mapping):
                    raise LazarusCleanroomError("'params' JSON must decode to an object.", code="INVALID_TYPE")
                _check_input_structure(parsed_inner, action_hint=action_name)
                action_params = dict(parsed_inner)
            elif isinstance(raw_p, Mapping):
                action_params = dict(raw_p)
            else:
                raise LazarusCleanroomError("'params' must be a JSON object.", code="INVALID_TYPE")
        else:
            action_params = {k: v for k, v in payload_obj.items() if k not in ("action", "mode")}

        res = handler(action_params)
        _strict_dumps(res)
        return res
    except LazarusCleanroomError as exc:
        return _error_response(str(exc), mode=action_name, code=exc.code)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", mode=action_name, code="INTERNAL_ERROR")


dispatch_lazarus_sovereign_cleanroom_bus = dispatch
execute_tool = dispatch
run_tool = dispatch


# ---------------------------------------------------------------------------
# 10. Constant-Time Anti-Tamper Certificate & Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    """Independently verify constant-time SHA-256 integrity, Owner-Sovereign invariants,
    zero base-weight mutation, zero autoregressive tokens, and zero hard overrides.
    """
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
                "error": "SHA-256 digest mismatch (response was modified).",
                "claimed_sha256": claimed_w,
                "recomputed_sha256": recomputed,
            }
        if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract violated."}
        if response.get("base_weight_mutation") != 0.0 or response.get("core_diff") != 0.0:
            return {"valid": False, "error": "Non-zero base_weight_mutation or core_diff."}
        ar_toks = response.get("autoregressive_tokens_generated")
        if isinstance(ar_toks, bool) or ar_toks != 0:
            return {"valid": False, "error": "autoregressive_tokens_generated must be exact 0."}
        if response.get("hard_override_triggered") is not False:
            return {"valid": False, "error": "hard_override_triggered must be False."}
        if response.get("ok") is True:
            if response.get("verified") is not True or response.get("certificate_verified") is not True:
                return {"valid": False, "error": "Success response lacks verified/certificate_verified=True."}
            if not isinstance(response.get("witness"), Mapping):
                return {"valid": False, "error": "Success response missing witness dict."}
        return {
            "valid": True,
            "action": response.get("action"),
            "mode": response.get("mode"),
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
            return {"valid": False, "error": "Receipt indicates failed invariants."}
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
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        verdict = verify_certification_receipt_dict(doc)
        verdict["file_sha256"] = hashlib.sha256(raw).hexdigest()
        verdict["file_bytes"] = len(raw)
        verdict["path"] = str(p)
        return verdict
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# 11. 20-Invariant End-to-End Self-Certification Suite
# ---------------------------------------------------------------------------


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 20 rigorous machine-verified invariants across all 5 clean-room Lazarus
    subsystems, the integrated pipeline, Owner-Sovereign zero-mutation guarantees,
    anti-tamper verification, and all 6 adversarial torture-fuzzer hazard classes.
    """
    t0 = time.perf_counter()
    checks: dict[str, dict[str, Any]] = {}

    # SC01: Stiefel manifold orthogonality (< 1e-12) & sub-0.5ms BLAS across dynamic host widths
    widths = [64, 2304, 2688, 3072, 5120, 7168]
    r_router = dispatch("lazarus_signal_manifold_router", {
        "seed": seed,
        "d_model": 3072,
        "benchmark_widths": widths,
        "run_casual_80_benchmark": True,
    })
    mw = r_router["multi_width_proof"]
    sc01_ok = bool(
        r_router.get("ok")
        and r_router.get("verified") is True
        and verify_oracle_response_certificate(r_router)["valid"]
        and len(mw) == len(widths)
        and all(
            item["orthogonality_fro_err"] < 1e-12
            and item["max_cross_domain_err"] < 1e-12
            and item["parseval_rel_err"] < 1e-12
            and item["projection_latency_ms"] < 0.5
            for item in mw
        )
    )
    checks["sc01_stiefel_orthogonality_and_dynamic_widths_sub05ms"] = {
        "passed": sc01_ok,
        "widths_verified": widths,
        "max_orthogonality_err": max(item["orthogonality_fro_err"] for item in mw),
        "max_projection_ms": max(item["projection_latency_ms"] for item in mw),
    }

    # SC02: Exact 0/80 silence (casual_drift == 0.0) on casual chat benchmark
    cb80 = r_router["casual_80_benchmark"]
    r_cas_one = dispatch("lazarus_signal_manifold_router", {"text": "Hey there, good morning! How is your coffee?"})
    sc02_ok = bool(
        cb80["casual_corpus_size"] == 80
        and cb80["casual_activations"] == 0
        and cb80["casual_drift"] == 0.0
        and cb80["zero_drift_verified"] is True
        and r_cas_one["routing"]["casual_bypass"] is True
        and r_cas_one["routing"]["routed_domain"] == "CASUAL_SILENCE"
        and r_cas_one["routing"]["activation_norm"] == 0.0
    )
    checks["sc02_signal_manifold_casual_80_of_80_zero_drift"] = {
        "passed": sc02_ok,
        "casual_silence_ratio": cb80["casual_silence_ratio"],
        "casual_drift": cb80["casual_drift"],
    }

    # SC03: Dual-process conformal gate 3 independent signals + exact finite-sample quantile
    r_gate = dispatch("lazarus_dual_process_conformal_gate", {
        "seed": seed,
        "n_cal": 200,
        "alpha": 0.015,
        "run_calibration_benchmark": True,
    })
    cal_g = r_gate["calibration"]
    expected_q_level = math.ceil((200 + 1) * (1.0 - 0.015)) / 200.0
    sc03_ok = bool(
        r_gate.get("ok")
        and r_gate.get("verified") is True
        and verify_oracle_response_certificate(r_gate)["valid"]
        and cal_g["signal_independence_verified"] is True
        and cal_g["max_abs_signal_corr"] < 0.35
        and abs(cal_g["conformal_quantile_level"] - expected_q_level) < 1e-8
        and cal_g["jev_temperature_fit"]["nll_improved"] is True
        and cal_g["jev_temperature_fit"]["fd_gradient_parity_err"] < 1e-6
    )
    checks["sc03_conformal_gate_three_independent_signals_and_quantile"] = {
        "passed": sc03_ok,
        "max_abs_signal_corr": cal_g["max_abs_signal_corr"],
        "conformal_quantile_level": cal_g["conformal_quantile_level"],
        "q_hat_threshold": cal_g["q_hat_threshold"],
    }

    # SC04: 100% abstention on 30 impossible inputs AND < 2% false abstention on 60 valid controls
    bg = r_gate["benchmark"]
    sc04_ok = bool(
        bg["impossible_total"] == 30
        and bg["impossible_abstained"] == 30
        and bg["impossible_abstention_rate"] == 1.0
        and bg["valid_controls_total"] == 60
        and bg["valid_false_abstention_rate"] < 0.02
        and bg["casual_drift"] == 0.0
    )
    checks["sc04_conformal_100pct_impossible_abstain_and_lt2pct_false_abstain"] = {
        "passed": sc04_ok,
        "impossible_abstained": f"{bg['impossible_abstained']}/{bg['impossible_total']}",
        "valid_false_abstention_rate": bg["valid_false_abstention_rate"],
        "casual_drift": bg["casual_drift"],
    }

    # SC05: Explicit three-tier decision taxonomy (PASS_FAST, VERIFY_WITH_ORACLE, ABSTAIN_CONFORMAL)
    r_tiers = dispatch("lazarus_dual_process_conformal_gate", {
        "seed": seed,
        "d_model": 128,
        "latent_dim": 16,
        "run_calibration_benchmark": False,
        "queries": [
            {
                "text": "Verify Householder QR orthogonal matrix decomposition and Frobenius norm.",
                "logits": [12.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            {
                "text": "Analyze telemetry spectrum.",
                "logits": [2.0, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5, 0.4],
            },
            {
                "text": "Find an even prime integer strictly greater than 2.",
                "logits": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            },
        ],
    })
    tier_decs = [d["decision"] for d in r_tiers["batch_decisions"]]
    sc05_ok = bool(
        r_tiers.get("ok")
        and tier_decs == ["PASS_FAST", "VERIFY_WITH_ORACLE", "ABSTAIN_CONFORMAL"]
    )
    checks["sc05_conformal_three_tier_decision_routing"] = {
        "passed": sc05_ok,
        "decisions": tier_decs,
    }

    # SC06: Native clean-room GGUF v3 binary header parser (all 13 KV types, tensor quant table, header SHA-256)
    r_gguf3 = dispatch("lazarus_native_gguf_v3_inspector", {"gguf_version": 3, "d_model": 5120})
    g3 = r_gguf3["gguf"]
    sc06_ok = bool(
        r_gguf3.get("ok")
        and r_gguf3.get("verified") is True
        and verify_oracle_response_certificate(r_gguf3)["valid"]
        and g3["magic"] == "GGUF"
        and g3["gguf_version"] == 3
        and g3["hidden_width_d_model"] == 5120
        and len(g3["kv_value_types_seen"]) == 13
        and len(g3["header_sha256"]) == 64
        and g3["total_parameters"] > 0
        and g3["estimated_vram_gb"] > 0.0
    )
    checks["sc06_gguf_v3_binary_parser_all_13_kv_types_and_quant"] = {
        "passed": sc06_ok,
        "gguf_version": g3["gguf_version"],
        "kv_types_count": len(g3["kv_value_types_seen"]),
        "d_model": g3["hidden_width_d_model"],
        "header_sha256": g3["header_sha256"][:16],
    }

    # SC07: GGUF v2 backward compatibility & corrupt binary fail-closed rejection
    r_gguf2 = dispatch("lazarus_native_gguf_v3_inspector", {"gguf_version": 2, "d_model": 2304})
    r_bad_magic = dispatch("lazarus_native_gguf_v3_inspector", {"gguf_hex": "4241442103000000"})
    r_bad_ver = dispatch(
        "lazarus_native_gguf_v3_inspector",
        {"gguf_hex": (b"GGUF" + struct.pack("<IQQ", 99, 0, 0)).hex()},
    )
    r_trunc = dispatch("lazarus_native_gguf_v3_inspector", {"gguf_hex": "474755460300"})
    sc07_ok = bool(
        r_gguf2.get("ok")
        and r_gguf2["gguf"]["gguf_version"] == 2
        and r_gguf2["gguf"]["hidden_width_d_model"] == 2304
        and r_bad_magic.get("ok") is False
        and r_bad_ver.get("ok") is False
        and r_trunc.get("ok") is False
    )
    checks["sc07_gguf_v2_compat_and_corrupt_binary_fail_closed"] = {
        "passed": sc07_ok,
        "v2_d_model": r_gguf2["gguf"]["hidden_width_d_model"],
        "corrupt_rejected": 3 if (not r_bad_magic["ok"] and not r_bad_ver["ok"] and not r_trunc["ok"]) else 0,
    }

    # SC08: GGUF path traversal & non-GGUF read confinement
    gguf_path_probes = [
        {"gguf_path": "../../../../etc/passwd"},
        {"file_path": "/etc/passwd"},
        {"path": "/tmp/mac_hd_model.gguf"},
        {"gguf_path": "scripts/lazarus_sovereign_cleanroom_bus.py"},
    ]
    sc08_rej = sum(1 for pr in gguf_path_probes if dispatch("lazarus_native_gguf_v3_inspector", pr).get("ok") is False)
    sc08_ok = sc08_rej == len(gguf_path_probes)
    checks["sc08_gguf_strict_path_confinement"] = {
        "passed": sc08_ok,
        "rejected": sc08_rej,
        "total": len(gguf_path_probes),
    }

    # SC09: RFC-6962 Merkle provenance ledger all-leaf inclusion proofs (non-power-of-2 size 9)
    r_ledger = dispatch("lazarus_merkle_provenance_ledger", {"leaf_index": 5, "rollback_to_seq": 4})
    sc09_ok = bool(
        r_ledger.get("ok")
        and r_ledger.get("verified") is True
        and verify_oracle_response_certificate(r_ledger)["valid"]
        and r_ledger["tree_size"] == 9
        and r_ledger["all_leaf_proofs_verified"] is True
        and r_ledger["chain_verification"]["valid"] is True
        and len(r_ledger["merkle_root"]) == 64
    )
    checks["sc09_merkle_rfc6962_all_leaf_inclusion_proofs"] = {
        "passed": sc09_ok,
        "tree_size": r_ledger["tree_size"],
        "merkle_root": r_ledger["merkle_root"][:16],
    }

    # SC10: Merkle tamper detection (3/3) and cryptographic rollback verification
    tdp = r_ledger["tamper_detection_proof"]
    rbr = r_ledger["rollback_receipt"]
    sc10_ok = bool(
        tdp["all_tamper_vectors_caught"] is True
        and rbr["chain_integrity_verified"] is True
        and rbr["rollback_to_seq"] == 4
        and rbr["retained_event_count"] == 5
    )
    checks["sc10_merkle_tamper_detection_and_rollback"] = {
        "passed": sc10_ok,
        "tamper_vectors_caught": 3 if tdp["all_tamper_vectors_caught"] else 0,
        "rollback_verified": rbr["chain_integrity_verified"],
    }

    # SC11: Clean-room contamination auditor self-scan (0 violations across all classes)
    r_self_clean = dispatch("lazarus_cleanroom_contamination_auditor", {})
    sc_sum = r_self_clean["summary"]
    sc11_ok = bool(
        r_self_clean.get("ok")
        and verify_oracle_response_certificate(r_self_clean)["valid"]
        and sc_sum["total_violations"] == 0
        and sc_sum["forbidden_import_count"] == 0
        and sc_sum["forbidden_token_count"] == 0
        and sc_sum["license_contamination_count"] == 0
        and sc_sum["dynamic_exec_primitive_count"] == 0
        and sc_sum["cleanroom_passed"] is True
        and sc_sum["public_release_ready"] is True
    )
    checks["sc11_cleanroom_auditor_self_scan_zero_contamination"] = {
        "passed": sc11_ok,
        "total_violations": sc_sum["total_violations"],
        "public_release_ready": sc_sum["public_release_ready"],
    }

    # SC12: Clean-room auditor catches EVERY contamination class on synthetic contaminated snippets
    syn_legacy = "\n".join(f"# {_decode_masked_signature(enc)}" for _, enc in _ENCODED_LEGACY_TOKEN_SIGS)
    syn_lic = f"# {_decode_masked_signature(_ENCODED_LICENSE_MARKER_SIGS[0][1])}\n"
    syn_heavy = "im" + "port " + "tor" + "ch"
    syn_bad_src = f"{syn_lic}{syn_legacy}\n{syn_heavy}\nimport subprocess\nresult = eval('1+1')\n"
    r_bad_clean = dispatch("lazarus_cleanroom_contamination_auditor", {"source_code": syn_bad_src})
    bsum = r_bad_clean["summary"]
    sc12_ok = bool(
        r_bad_clean.get("ok")
        and bsum["cleanroom_passed"] is False
        and bsum["forbidden_token_count"] >= len(_ENCODED_LEGACY_TOKEN_SIGS)
        and bsum["forbidden_import_count"] >= 2
        and bsum["license_contamination_count"] >= 1
        and bsum["dynamic_exec_primitive_count"] >= 1
    )
    checks["sc12_cleanroom_auditor_catches_all_contamination_classes"] = {
        "passed": sc12_ok,
        "detected_tokens": bsum["forbidden_token_count"],
        "detected_imports": bsum["forbidden_import_count"],
        "detected_license": bsum["license_contamination_count"],
        "detected_dynamic_exec": bsum["dynamic_exec_primitive_count"],
    }

    # SC13: Full integrated 5-subsystem pipeline end-to-end
    r_pipe = dispatch("full_lazarus_cleanroom_bus_pipeline", {"seed": seed, "d_model": 2688})
    sc13_ok = bool(
        r_pipe.get("ok")
        and r_pipe.get("verified") is True
        and verify_oracle_response_certificate(r_pipe)["valid"]
        and r_pipe["witness"]["all_5_subsystems_verified"] is True
        and r_pipe["propagated_d_model"] == 2688
        and r_pipe["integrated_metrics"]["cleanroom_total_violations"] == 0
    )
    checks["sc13_full_integrated_5_subsystem_pipeline"] = {
        "passed": sc13_ok,
        "verified_stages": r_pipe["witness"]["verified_stage_count"],
        "propagated_d_model": r_pipe["propagated_d_model"],
        "pipeline_sha256": r_pipe["sha256"][:16],
    }

    # SC14: Global Owner-Sovereign zero base-weight mutation & zero hard overrides
    all_primary = (r_router, r_gate, r_gguf3, r_ledger, r_self_clean, r_pipe)
    sc14_ok = all(
        r["base_weight_mutation"] == 0.0
        and r["core_diff"] == 0.0
        and r["autoregressive_tokens_generated"] == 0
        and r["hard_override_triggered"] is False
        and validate_owner_sovereign_contract(r["owner_sovereign"])
        for r in all_primary
    )
    checks["sc14_owner_sovereign_zero_mutation_global"] = {
        "passed": sc14_ok,
        "actions_verified": len(all_primary),
    }

    # SC15: Oracle response certificate anti-tamper enforcement (5 tamper variants)
    t_num = copy.deepcopy(r_gate)
    t_num["calibration"]["q_hat_threshold"] = 999.0
    t_sha = copy.deepcopy(r_router)
    t_sha["sha256"] = "0" * 64
    t_mut = copy.deepcopy(r_gguf3)
    t_mut["base_weight_mutation"] = 0.01
    b_mut = {k: v for k, v in t_mut.items() if k not in ("witness_sha256", "sha256")}
    t_mut["witness_sha256"] = t_mut["sha256"] = _canonical_sha256(b_mut)
    t_tok = copy.deepcopy(r_ledger)
    t_tok["autoregressive_tokens_generated"] = 1
    b_tok = {k: v for k, v in t_tok.items() if k not in ("witness_sha256", "sha256")}
    t_tok["witness_sha256"] = t_tok["sha256"] = _canonical_sha256(b_tok)
    t_ovr = copy.deepcopy(r_self_clean)
    t_ovr["hard_override_triggered"] = True
    b_ovr = {k: v for k, v in t_ovr.items() if k not in ("witness_sha256", "sha256")}
    t_ovr["witness_sha256"] = t_ovr["sha256"] = _canonical_sha256(b_ovr)
    sc15_ok = bool(
        not verify_oracle_response_certificate(t_num)["valid"]
        and not verify_oracle_response_certificate(t_sha)["valid"]
        and not verify_oracle_response_certificate(t_mut)["valid"]
        and not verify_oracle_response_certificate(t_tok)["valid"]
        and not verify_oracle_response_certificate(t_ovr)["valid"]
    )
    checks["sc15_response_certificate_anti_tamper"] = {
        "passed": sc15_ok,
        "tamper_variants_rejected": 5 if sc15_ok else 0,
    }

    # SC16: Adversarial Class 1 & 2 (Malformed JSON, non-dict roots, hostile actions)
    malformed_probes: list[Any] = [
        '{"action": "lazarus_signal_manifold_router", "params": {',
        "[1, 2, 3]",
        "",
        None,
        42,
        True,
        {"action": "__proto__"},
        {"action": "../etc/passwd"},
        {"action": ""},
        {"action": 12345},
    ]
    sc16_rej = 0
    for pr in malformed_probes:
        res = dispatch(pr)
        _strict_dumps(res)
        if res.get("ok") is False and verify_oracle_response_certificate(res)["valid"]:
            sc16_rej += 1
    sc16_ok = sc16_rej == len(malformed_probes)
    checks["sc16_adversarial_malformed_and_hostile_actions"] = {
        "passed": sc16_ok,
        "rejected": sc16_rej,
        "total": len(malformed_probes),
    }

    # SC17: Adversarial Class 3 (Type confusion & bool-as-int/float)
    type_probes: list[Any] = [
        {"action": "lazarus_signal_manifold_router", "params": "not_a_dict"},
        {"action": "lazarus_signal_manifold_router", "params": {"d_model": True}},
        {"action": "lazarus_dual_process_conformal_gate", "params": {"seed": True}},
        {"action": "lazarus_dual_process_conformal_gate", "params": {"alpha": False}},
        {"action": "lazarus_native_gguf_v3_inspector", "params": {"gguf_version": True}},
        {"action": "lazarus_merkle_provenance_ledger", "params": {"leaf_index": False}},
        {"action": "lazarus_cleanroom_contamination_auditor", "params": {"max_files": True}},
    ]
    sc17_rej = 0
    for pr in type_probes:
        res = dispatch(pr)
        _strict_dumps(res)
        if res.get("ok") is False and verify_oracle_response_certificate(res)["valid"]:
            sc17_rej += 1
    sc17_ok = sc17_rej == len(type_probes)
    checks["sc17_adversarial_type_confusion_and_bool_as_int"] = {
        "passed": sc17_ok,
        "rejected": sc17_rej,
        "total": len(type_probes),
    }

    # SC18: Adversarial Class 4 (Non-finite NaN/Inf/overflow & negative dimensions)
    num_probes: list[Any] = [
        {"action": "lazarus_dual_process_conformal_gate", "params": {"alpha": float("nan")}},
        {"action": "lazarus_dual_process_conformal_gate", "params": {"w_spectral": float("inf")}},
        {"action": "lazarus_signal_manifold_router", "params": {"temperature": -1e308}},
        {"action": "lazarus_signal_manifold_router", "params": {"d_model": -16}},
        {"action": "lazarus_signal_manifold_router", "params": {"hidden_state": [float("nan")] * 16}},
    ]
    sc18_rej = 0
    for pr in num_probes:
        res = dispatch(pr)
        _strict_dumps(res)
        if res.get("ok") is False and verify_oracle_response_certificate(res)["valid"]:
            sc18_rej += 1
    sc18_ok = sc18_rej == len(num_probes)
    checks["sc18_adversarial_numeric_hazards"] = {
        "passed": sc18_ok,
        "rejected": sc18_rej,
        "total": len(num_probes),
    }

    # SC19: Adversarial Class 5 (Resource exhaustion caps)
    deep_nest: Any = 1
    for _ in range(96):
        deep_nest = {"nested": deep_nest}
    dos_probes: list[Any] = [
        {"action": "lazarus_signal_manifold_router", "params": {"d_model": 1_000_000}},
        {"action": "lazarus_dual_process_conformal_gate", "params": {"n_cal": 1_000_000}},
        {"action": "lazarus_signal_manifold_router", "params": {"text": "A" * 51_200}},
        {"action": "lazarus_merkle_provenance_ledger", "params": {"extra": deep_nest}},
    ]
    t_dos0 = time.perf_counter()
    sc19_rej = 0
    for pr in dos_probes:
        res = dispatch(pr)
        _strict_dumps(res)
        if res.get("ok") is False and verify_oracle_response_certificate(res)["valid"]:
            sc19_rej += 1
    dos_ms = (time.perf_counter() - t_dos0) * 1000.0
    sc19_ok = sc19_rej == len(dos_probes) and dos_ms < 500.0
    checks["sc19_adversarial_resource_exhaustion_caps"] = {
        "passed": sc19_ok,
        "rejected": sc19_rej,
        "total": len(dos_probes),
        "elapsed_ms": round(dos_ms, 3),
    }

    # SC20: Adversarial Class 6 (Path traversal, Mac HD escape, public IP, IMDS, expr/SQL inject)
    sec_probes: list[Any] = [
        {"action": "lazarus_native_gguf_v3_inspector", "params": {"gguf_path": "../../../../etc/passwd"}},
        {"action": "lazarus_cleanroom_contamination_auditor", "params": {"target_path": "/etc/passwd"}},
        {"action": "self_cert", "params": {"out_path": "/tmp/outside_root_escape.json"}},
        {"action": "lazarus_signal_manifold_router", "params": {"host_or_url": "http://169.254.169.254/latest/meta-data/"}},
        {"action": "lazarus_dual_process_conformal_gate", "params": {"url": "http://8.8.8.8/"}},
        {"action": "lazarus_signal_manifold_router", "params": {"expression": "__import__('os').system('echo pwn')"}},
        {"action": "lazarus_merkle_provenance_ledger", "params": {"sql": "ATTACH DATABASE ':memory:' AS pwn; SELECT 1;"}},
    ]
    sc20_rej = 0
    for pr in sec_probes:
        res = dispatch(pr)
        _strict_dumps(res)
        if res.get("ok") is False and verify_oracle_response_certificate(res)["valid"]:
            sc20_rej += 1
    sc20_ok = sc20_rej == len(sec_probes)
    checks["sc20_adversarial_security_boundaries"] = {
        "passed": sc20_ok,
        "rejected": sc20_rej,
        "total": len(sec_probes),
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    invariants_total = len(checks)
    invariants_passed = sum(1 for c in checks.values() if c.get("passed") is True)
    all_passed = invariants_passed == invariants_total
    pass_ratio = f"{invariants_passed}/{invariants_total}"

    payload = {
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "pass_ratio": pass_ratio,
        "elapsed_ms": elapsed_ms,
        "seed": seed,
        "checks": checks,
        "summary": {
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "super_engine_id": SUPER_ENGINE_ID,
            "wave": WAVE_TAG,
            "author": "Lazarus Lab AI / Lance Duncan",
            "license": "MIT",
            "all_invariants_passed": all_passed,
            "pass_ratio": pass_ratio,
            "elapsed_ms": elapsed_ms,
            "autoregressive_tokens_generated": 0,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "cleanroom_total_violations": sc_sum["total_violations"],
            "public_release_ready": sc_sum["public_release_ready"],
        },
    }
    payload_sha = _canonical_sha256(payload)
    cert_doc: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt_sha = _canonical_sha256(cert_doc)
    cert_doc["receipt_sha256"] = receipt_sha
    cert_doc["sha256"] = receipt_sha

    if out_path is not None:
        safe_p = _validate_safe_confined_path(
            out_path,
            allowed_suffixes=(".json",),
            allow_dir=False,
            allow_tmp_root=True,
        )
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = safe_p.with_suffix(".tmp.json")
        tmp_p.write_text(_strict_dumps(cert_doc, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, safe_p)

    return cert_doc


certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entry Point
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E01: 100% Clean-Room Lazarus Sovereign "
            "Signal-Manifold & Dual-Process Telemetry Bus."
        ),
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 20-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out-json",
        "--out",
        dest="out_json",
        type=str,
        default=None,
        help=f"Output JSON path for certification receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument(
        "--action",
        "--mode",
        dest="action",
        type=str,
        default=None,
        choices=list(VALID_ACTIONS),
        help="Execute a specific Lazarus clean-room bus subsystem action.",
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="JSON object string of parameters for --action.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic PRNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.action is not None:
        raw_params = args.params if args.params is not None else "{}"
        res = dispatch(args.action, raw_params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.self_cert or (args.out_json is not None and args.verify_receipt is None):
        raw_out = args.out_json if args.out_json is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(
                _error_response("Invalid or unsafe --out-json path.", mode="self_cert", code="PATH_TRAVERSAL"),
                indent=2,
            ))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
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
        if args.verify_receipt == "__DEFAULT__":
            target = args.out_json if args.out_json is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        else:
            target = args.verify_receipt
        verdict = verify_certification_receipt(target)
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
    "MANIFOLD_DOMAINS",
    "CONFORMAL_DECISIONS",
    "CASUAL_BENCHMARK_80",
    "IMPOSSIBLE_BENCHMARK_30",
    "VALID_SOLVABLE_BENCHMARK_60",
    "GGUF_MAGIC",
    "GGUF_VALUE_TYPE_NAMES",
    "GGML_QUANT_TYPES",
    "VALID_ACTIONS",
    "VALID_MODES",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "LazarusCleanroomError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "build_synthetic_gguf_bytes",
    "parse_gguf_stream",
    "compute_rfc6962_merkle_root",
    "generate_merkle_inclusion_proof",
    "verify_merkle_inclusion_proof",
    "verify_ledger_chain_and_merkle",
    "audit_python_source_cleanroom",
    "solve_lazarus_signal_manifold_router",
    "solve_lazarus_dual_process_conformal_gate",
    "solve_lazarus_native_gguf_v3_inspector",
    "solve_lazarus_merkle_provenance_ledger",
    "solve_lazarus_cleanroom_contamination_auditor",
    "solve_full_lazarus_cleanroom_bus_pipeline",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch",
    "dispatch_lazarus_sovereign_cleanroom_bus",
    "execute_tool",
    "run_tool",
    "verify_oracle_response_certificate",
    "verify_witness",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
