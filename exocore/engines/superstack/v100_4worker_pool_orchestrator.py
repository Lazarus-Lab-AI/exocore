#!/usr/bin/env python3
"""4x V100 CUDA-Graph-Preserving Independent Worker Pool & Parallel Best-of-N Orchestrator.

Implements the verified Volta `sm_70` PCIe Gen3 (NO NVLink, Dual-Socket Workstation)
throughput & orchestration architecture for the ExoCore:

  1. CUDA-Graph-Preserving Worker Spec & Command Builder (`V100WorkerSpec`,
     `build_llama_server_argv`, `build_4v100_pool_specs`):
       - Enforces 4 independent 1-GPU `--parallel 1` workers (`CUDA_VISIBLE_DEVICES=0..3`)
         instead of multi-slot `-np 4` on a single server, preserving 100% CUDA Graph reuse
         (avoiding upstream llama.cpp `#34388`/`#28404` multi-slot CUDA graph disable) and
         eliminating PCIe 3.0 / dual-socket QPI `AllReduce` stalls.
       - Wires zero-VRAM `--spec-type ngram-mod --spec-ngram-mod-n-match 12
         --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16` (`PR #19164`, 2x-3.5x coding
         speedup) with opt-in DSpark (`PR #25173`) / DFlash (`PR #29279`) drafter stacking.
       - Wires upstream Hadamard KV quantization `-ctk q8_0 -ctv q4_0` (`PR #21038`) plus
         `--slots --cache-reuse 256` and `-fa on`.
       - Enforces `--split-mode layer` on PCIe-only Volta `sm_70` (hard-rejecting
         `--split-mode row` and `--split-mode tensor` unless `has_nvlink=True`).
       - Runs the Volta `sm_70` BF16 repack guard (`bf16_mma_hardware_available(700) == False`)
         flagging GPU-resident BF16 models/drafters/mmproj for `F16`/`Q8_0` repack to avoid
         the ~8x Volta BF16 emulation trap (via filename/dtype heuristics + minimal stdlib
         GGUF header `general.file_type` inspection when a local GGUF file exists).
       - Provides presets for homogeneous (`4x Inkling-2-Mini`), heterogeneous ensemble
         (`2x Inkling-2-Mini` + `2x Qwen4-35B-A3B`), and `3+1` Architect+JIT
         (`3x Frontier-MoE layer-split` on GPUs 0-2 + `1x Inkling-2-Mini / Muse-Glimmer-1.5`
         on GPU 3), plus exact Dual-Socket Workstation `nvidia-smi -pl 180` preflight commands.
  2. Concurrent Parallel Best-of-N Fan-Out Pool (`WorkerPoolOrchestrator`):
       - `ThreadPoolExecutor`-backed concurrent fan-out (`fanout_best_of_n`) with
         diversity-aware family spread + round-robin scheduling across healthy workers.
       - Supports per-request Bearer auth, `X-ExoCore-Mode: raw` passthrough, deterministic
         `score_fn(candidate_text)` selection (or canonical majority consensus fallback),
         per-worker wall-clock timeouts, and automatic failover/retry onto healthy peers
         when a worker returns `5xx`/429, times out, or refuses connections.
       - Emits a SHA-256-sealed pool telemetry receipt (`parallel_wall_sec`,
         `sum_worker_sec`, `effective_concurrency_speedup`, `worker_health`, candidates,
         winner) verifiable via `verify_pool_receipt`.
  3. Exportable Bash & Systemd Launch Script Generator (`generate_pool_launch_script`,
     `generate_systemd_service_unit`):
       - Produces safe, non-destructive `shlex.quote`-escaped launcher scripts with
         per-worker `CUDA_VISIBLE_DEVICES`, per-GPU `nvidia-smi -pl 180` power-cap guards,
         `/health` startup probes, and clean `trap` teardown.

100% Python stdlib only: zero third-party dependencies, zero `shell=True`, zero `eval`/`exec`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import hmac
import http.client
import json
import os
import re
import shlex
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants, Defaults & Exceptions
# ---------------------------------------------------------------------------

RECEIPT_SCHEMA_VERSION = "exocore.v100_4worker_pool_receipt.v1"
POOL_PLAN_SCHEMA_VERSION = "exocore.v100_4worker_pool_plan.v1"

VOLTA_SM_ARCH = 70
VOLTA_V100_VRAM_GIB = 32
DEFAULT_V100_POWER_LIMIT_WATTS = 180
HOST_1300W_SAFE_POWER_LIMIT_MAX_WATTS = 200
V100_PCIE_MAX_TDP_WATTS = 250
V100_PCIE_MIN_POWER_LIMIT_WATTS = 100

DEFAULT_LAB_ROOT = "."
DEFAULT_LLAMA_SERVER_BIN = (
    f"{DEFAULT_LAB_ROOT}/repos/llama.cpp/build-v100-sm70/bin/llama-server"
)
DEFAULT_MODELS_ROOT = "models"
DEFAULT_KV_SLOTS_ROOT = "kv-slots"

DEFAULT_INKLING2_MODEL = (
    f"{DEFAULT_MODELS_ROOT}/inkling-2-mini-uncensored-gguf/"
    "Inkling-2-Mini-Unbound-v3.1-Q8_0.gguf"
)
DEFAULT_INKLING2_DSPARK = (
    f"{DEFAULT_MODELS_ROOT}/inkling-2-mini-uncensored-gguf/"
    "dspark-Inkling-2-Mini-Q8_0.gguf"
)
DEFAULT_QWEN4_35B_MODEL = (
    f"{DEFAULT_MODELS_ROOT}/qwen4-35b-a3b-gguf/"
    "Qwen4-35B-A3B-Q4_K_M.gguf"
)
DEFAULT_QWEN4_DFLASH = (
    f"{DEFAULT_MODELS_ROOT}/qwen4-35b-a3b-gguf/"
    "dflash-Qwen4-35B-A3B-Q8_0.gguf"
)
DEFAULT_DEEPSEEK_1214_MODEL = (
    f"{DEFAULT_MODELS_ROOT}/frontier-moe-infatoshi-gguf/"
    "Frontier-MoE-Flash-Infatoshi-F16-MXFP4-00001-of-00008.gguf"
)
DEFAULT_DEEPSEEK_1214_DSPARK = (
    f"{DEFAULT_MODELS_ROOT}/frontier-moe-infatoshi-gguf/"
    "Frontier-MoE-Flash-Infatoshi-DSpark-Q8_0.gguf"
)
DEFAULT_MUSE_GLIMMER15_MODEL = (
    f"{DEFAULT_MODELS_ROOT}/muse-glimmer-1.5-gguf/"
    "Muse-Glimmer-1.5-30B-INT4-Q4_K_M.gguf"
)
DEFAULT_MUSE_GLIMMER15_DFLASH = (
    f"{DEFAULT_MODELS_ROOT}/muse-glimmer-1.5-gguf/"
    "dflash2-Muse-Glimmer-1.5-Q8_0.gguf"
)

DEFAULT_DEEPSEEK_CPU_OVERRIDES: tuple[str, ...] = (
    "per_layer_token_embd.*=CPU",
    r"blk\.([0-9]|1[0-9]|2[0-9]|3[0-1])\.ffn_.*_exps\.=CPU",
)

DEFAULT_BEST_OF_N_TEMPERATURES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.7)

VALID_SPLIT_MODES = ("layer", "none", "row", "tensor")
DISALLOWED_PCIE_SPLIT_MODES = ("row", "tensor")
VALID_SPEC_TYPES = ("ngram-mod", "draft-dspark", "draft-dflash", "ngram-cache", "none")
VALID_KV_TYPES = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
VALID_FLASH_ATTN = ("on", "off", "auto")

# GGUF binary header constants (for optional zero-dep BF16 file_type peek)
_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12
_GGUF_FILE_TYPE_MOSTLY_BF16 = 32

_BF16_TOKEN_RE = re.compile(r"(?:^|[-_.\s/])(?:bf16|bfloat16)(?:$|[-_.\s/])", re.IGNORECASE)

_PRESET_ALIASES: dict[str, str] = {
    "homogeneous_inkling4": "homogeneous_inkling4",
    "homogeneous": "homogeneous_inkling4",
    "4x_inkling": "homogeneous_inkling4",
    "4x_inkling2": "homogeneous_inkling4",
    "heterogeneous_ensemble": "heterogeneous_ensemble",
    "heterogeneous": "heterogeneous_ensemble",
    "ensemble_2x2": "heterogeneous_ensemble",
    "2x_inkling_2x_qwen4": "heterogeneous_ensemble",
    "architect_3plus1": "architect_3plus1",
    "3plus1": "architect_3plus1",
    "3+1": "architect_3plus1",
    "deepseek_3plus1": "architect_3plus1",
}

POOL_PRESETS: tuple[str, ...] = (
    "homogeneous_inkling4",
    "heterogeneous_ensemble",
    "architect_3plus1",
)


class VoltaSafetyError(ValueError):
    """Raised when a worker or pool configuration violates Volta sm_70 / PCIe 3.0 safety rules."""


class VoltaBF16RepackWarning(UserWarning):
    """Warning emitted when GPU-resident BF16 weights/drafters/mmproj target Volta sm_70."""


class PoolExhaustedError(RuntimeError):
    """Raised when all pool workers fail and zero rollouts can be completed."""


# ---------------------------------------------------------------------------
# Internal Utilities (UTC, Canonical JSON, Minimal GGUF BF16 Peek)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _peek_gguf_file_type(path: str | Path) -> int | None:
    """Zero-dependency GGUF v2/v3 peek returning `general.file_type` if file exists locally.

    Returns None if the path does not exist locally (e.g. a remote workstation path) or is
    not a readable GGUF header. Never loads tensor data into memory.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            magic = fh.read(4)
            if magic != _GGUF_MAGIC:
                return None
            header = fh.read(20)
            if len(header) < 20:
                return None
            version, _tensor_count, kv_count = struct.unpack("<IQQ", header)
            if version not in (2, 3) or kv_count > 65536:
                return None

            fixed_sizes = {
                _GGUF_TYPE_UINT8: 1,
                _GGUF_TYPE_INT8: 1,
                _GGUF_TYPE_UINT16: 2,
                _GGUF_TYPE_INT16: 2,
                _GGUF_TYPE_UINT32: 4,
                _GGUF_TYPE_INT32: 4,
                _GGUF_TYPE_FLOAT32: 4,
                _GGUF_TYPE_BOOL: 1,
                _GGUF_TYPE_UINT64: 8,
                _GGUF_TYPE_INT64: 8,
                _GGUF_TYPE_FLOAT64: 8,
            }

            def _read_u64() -> int:
                raw = fh.read(8)
                if len(raw) < 8:
                    raise EOFError("Truncated GGUF uint64")
                return struct.unpack("<Q", raw)[0]

            def _read_str() -> str:
                n = _read_u64()
                if n > 1_048_576:
                    raise ValueError("Oversized GGUF string")
                raw = fh.read(n)
                if len(raw) < n:
                    raise EOFError("Truncated GGUF string")
                return raw.decode("utf-8", errors="replace")

            def _skip_val(vtype: int) -> None:
                if vtype in fixed_sizes:
                    fh.seek(fixed_sizes[vtype], os.SEEK_CUR)
                elif vtype == _GGUF_TYPE_STRING:
                    n = _read_u64()
                    fh.seek(n, os.SEEK_CUR)
                elif vtype == _GGUF_TYPE_ARRAY:
                    raw = fh.read(12)
                    if len(raw) < 12:
                        raise EOFError("Truncated GGUF array header")
                    elem_type, arr_len = struct.unpack("<IQ", raw)
                    if elem_type in fixed_sizes:
                        fh.seek(fixed_sizes[elem_type] * arr_len, os.SEEK_CUR)
                    else:
                        for _ in range(arr_len):
                            _skip_val(elem_type)
                else:
                    raise ValueError(f"Unknown GGUF vtype {vtype}")

            for _ in range(kv_count):
                key = _read_str()
                raw_vt = fh.read(4)
                if len(raw_vt) < 4:
                    return None
                vtype = struct.unpack("<I", raw_vt)[0]
                if key == "general.file_type" and vtype in (_GGUF_TYPE_UINT32, _GGUF_TYPE_INT32):
                    raw_val = fh.read(4)
                    if len(raw_val) < 4:
                        return None
                    return struct.unpack("<I", raw_val)[0]
                _skip_val(vtype)
    except (OSError, EOFError, ValueError, struct.error):
        return None
    return None


def _is_bf16_indicator(path_or_dtype: str | None) -> bool:
    if not path_or_dtype:
        return False
    text = str(path_or_dtype).strip()
    if not text:
        return False
    if text.lower() in ("bf16", "bfloat16", "mostly_bf16"):
        return True
    basename = os.path.basename(text)
    if _BF16_TOKEN_RE.search(basename):
        return True
    file_type = _peek_gguf_file_type(text)
    if file_type == _GGUF_FILE_TYPE_MOSTLY_BF16:
        return True
    return False


# ---------------------------------------------------------------------------
# 1. CUDA-Graph-Preserving Worker Spec & Command Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V100WorkerSpec:
    """Declarative specification for a Volta sm_70 (V100 32GB PCIe) llama-server worker.

    Defaults enforce the verified Dual-Socket Workstation 4x V100 PCIe 3.0 rules:
      - `parallel_slots=1` (`--parallel 1`) to preserve 100% CUDA Graph reuse (avoiding
        upstream llama.cpp `#34388`/`#28404` multi-slot CUDA graph disable).
      - `split_mode="layer"` (`--split-mode layer`) with `has_nvlink=False` to reject
        `row`/`tensor` PCIe 3.0 AllReduce stalls.
      - Zero-VRAM `--spec-type ngram-mod --spec-ngram-mod-n-match 12
        --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16` (`PR #19164`) with opt-in
        DSpark/DFlash drafter stacking.
      - Upstream Hadamard KV cache quantization `-ctk q8_0 -ctv q4_0` (`PR #21038`) +
        `-fa on` + `--slots --cache-reuse 256`.
    """

    worker_id: str
    gpu_ids: tuple[int, ...]
    port: int
    model_path: str
    model_alias: str
    model_family: str = "inkling2"
    role: str = "worker"
    host: str = "127.0.0.1"
    llama_server_bin: str = DEFAULT_LLAMA_SERVER_BIN
    parallel_slots: int = 1
    preserve_cuda_graphs: bool = True
    ctx_size: int = 32768
    n_gpu_layers: int = 99
    flash_attn: str = "on"
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"
    split_mode: str = "layer"
    tensor_split: tuple[float, ...] | None = None
    has_nvlink: bool = False
    spec_type: str = "ngram-mod"
    spec_ngram_mod_n_match: int = 12
    spec_ngram_mod_n_min: int = 8
    spec_ngram_mod_n_max: int = 16
    draft_model_path: str | None = None
    draft_backend: str | None = None  # Optional: "dspark" | "dflash"
    stack_ngram_mod_with_drafter: bool = True
    draft_max: int | None = None
    draft_min: int | None = None
    enable_slots: bool = True
    cache_reuse: int = 256
    slot_save_path: str | None = None
    slot_prompt_similarity: float | None = 0.50
    threads: int | None = 6
    use_jinja: bool = True
    no_webui: bool = True
    no_warmup: bool = False
    api_key_file: str | None = None
    mmproj_path: str | None = None
    mmproj_no_offload: bool = True
    tensor_overrides: tuple[str, ...] = ()
    weight_dtype: str | None = None
    draft_dtype: str | None = None
    mmproj_dtype: str | None = None
    extra_args: tuple[str, ...] = ()

    @property
    def cuda_visible_devices(self) -> str:
        return ",".join(str(g) for g in self.gpu_ids)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["cuda_visible_devices"] = self.cuda_visible_devices
        data["base_url"] = self.base_url
        return data


def audit_volta_sm70_bf16_risk(spec: V100WorkerSpec) -> list[str]:
    """Audit a V100WorkerSpec for GPU-resident BF16 tensors on Volta sm_70.

    Volta (`cc=700`) has 125 TFLOPS FP16 Tensor Cores but ZERO native BF16 Tensor Cores
    (`bf16_mma_hardware_available(700) == False`), causing ~8x slower prefill via FP32
    emulation when BF16 weights, KV caches, drafters, or projectors reside in V100 HBM2.
    """
    findings: list[str] = []

    if spec.n_gpu_layers != 0:
        if _is_bf16_indicator(spec.weight_dtype) or _is_bf16_indicator(spec.model_path):
            findings.append(
                f"[{spec.worker_id}] GPU-resident BF16 base model detected "
                f"({spec.weight_dtype or os.path.basename(spec.model_path)}): Volta sm_70 "
                "lacks native BF16 Tensor Cores (~8x emulation trap). Repack to F16 or Q8_0 "
                "before offloading to V100 HBM2."
            )

    if spec.draft_model_path:
        if _is_bf16_indicator(spec.draft_dtype) or _is_bf16_indicator(spec.draft_model_path):
            findings.append(
                f"[{spec.worker_id}] GPU-resident BF16 drafter detected "
                f"({spec.draft_dtype or os.path.basename(spec.draft_model_path)}): repack "
                "DSpark/DFlash drafter to F16 or Q8_0 for Volta sm_70."
            )

    if spec.mmproj_path and not spec.mmproj_no_offload:
        if _is_bf16_indicator(spec.mmproj_dtype) or _is_bf16_indicator(spec.mmproj_path):
            findings.append(
                f"[{spec.worker_id}] GPU-offloaded BF16 vision mmproj detected "
                f"({spec.mmproj_dtype or os.path.basename(spec.mmproj_path)}): repack "
                "mmproj to F16 or keep --no-mmproj-offload on Volta sm_70."
            )

    if spec.cache_type_k.lower() == "bf16" or spec.cache_type_v.lower() == "bf16":
        findings.append(
            f"[{spec.worker_id}] BF16 KV cache (-ctk {spec.cache_type_k} -ctv "
            f"{spec.cache_type_v}) is unsupported natively on Volta sm_70 Tensor Cores: "
            "use -ctk q8_0 -ctv q4_0 (PR #21038 Hadamard KV) or f16."
        )

    return findings


def validate_v100_worker_spec(
    spec: V100WorkerSpec,
    *,
    strict_bf16: bool = False,
) -> list[str]:
    """Validate Volta sm_70 PCIe 3.0 & CUDA-Graph constraints; return BF16 warnings."""
    if not spec.worker_id or not spec.worker_id.strip():
        raise VoltaSafetyError("worker_id must be a non-empty string.")
    if not spec.gpu_ids:
        raise VoltaSafetyError(f"[{spec.worker_id}] gpu_ids must contain at least one GPU index.")
    if any((not isinstance(g, int) or g < 0) for g in spec.gpu_ids):
        raise VoltaSafetyError(f"[{spec.worker_id}] gpu_ids must be non-negative integers: {spec.gpu_ids!r}")
    if len(set(spec.gpu_ids)) != len(spec.gpu_ids):
        raise VoltaSafetyError(f"[{spec.worker_id}] duplicate GPU indices in gpu_ids: {spec.gpu_ids!r}")
    if not (1 <= int(spec.port) <= 65535):
        raise VoltaSafetyError(f"[{spec.worker_id}] port must be in 1..65535, got {spec.port}.")
    if not spec.model_path or not spec.model_path.strip():
        raise VoltaSafetyError(f"[{spec.worker_id}] model_path must be non-empty.")
    if not spec.model_alias or not spec.model_alias.strip():
        raise VoltaSafetyError(f"[{spec.worker_id}] model_alias must be non-empty.")
    if spec.ctx_size <= 0:
        raise VoltaSafetyError(f"[{spec.worker_id}] ctx_size must be positive, got {spec.ctx_size}.")
    if spec.parallel_slots <= 0:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] parallel_slots must be positive, got {spec.parallel_slots}."
        )

    # CUDA Graph reuse guard (#34388 / #28404)
    if spec.preserve_cuda_graphs and spec.parallel_slots != 1:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] Refusing --parallel {spec.parallel_slots} with "
            "preserve_cuda_graphs=True: multi-slot (-np > 1) disables CUDA Graph reuse in "
            "llama.cpp (#34388/#28404). Run independent 1-GPU --parallel 1 workers instead "
            "(or explicitly set preserve_cuda_graphs=False)."
        )

    # PCIe 3.0 Volta split-mode guard (NO NVLink on Dual-Socket Workstation!)
    split_mode = spec.split_mode.strip().lower()
    if split_mode not in VALID_SPLIT_MODES:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] Invalid split_mode {spec.split_mode!r}; expected one of {VALID_SPLIT_MODES}."
        )
    if split_mode in DISALLOWED_PCIE_SPLIT_MODES and not spec.has_nvlink:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] Refusing --split-mode {split_mode} on PCIe-only Volta sm_70 "
            "(has_nvlink=False): Dual-Socket Workstation has NO NVLink, so row/tensor splitting "
            "incurs severe PCIe 3.0 / QPI AllReduce stalls. Use --split-mode layer or "
            "independent 1-GPU workers (only pass has_nvlink=True on NVLink SXM2 systems)."
        )

    if spec.tensor_split is not None:
        if len(spec.tensor_split) != len(spec.gpu_ids):
            raise VoltaSafetyError(
                f"[{spec.worker_id}] tensor_split length ({len(spec.tensor_split)}) must match "
                f"gpu_ids length ({len(spec.gpu_ids)})."
            )
        if any(v <= 0 for v in spec.tensor_split):
            raise VoltaSafetyError(
                f"[{spec.worker_id}] tensor_split entries must be positive: {spec.tensor_split!r}"
            )

    # KV quantization & Flash Attention consistency
    ctk = spec.cache_type_k.strip().lower()
    ctv = spec.cache_type_v.strip().lower()
    fa = spec.flash_attn.strip().lower()
    if ctk not in VALID_KV_TYPES:
        raise VoltaSafetyError(f"[{spec.worker_id}] Unsupported cache_type_k {spec.cache_type_k!r}.")
    if ctv not in VALID_KV_TYPES:
        raise VoltaSafetyError(f"[{spec.worker_id}] Unsupported cache_type_v {spec.cache_type_v!r}.")
    if fa not in VALID_FLASH_ATTN:
        raise VoltaSafetyError(f"[{spec.worker_id}] Unsupported flash_attn {spec.flash_attn!r}.")
    if ctv != "f16" and ctv != "f32" and fa == "off":
        raise VoltaSafetyError(
            f"[{spec.worker_id}] Quantized V-cache (-ctv {ctv}) requires Flash Attention "
            "(-fa on or -fa auto)."
        )

    # Speculative decoding validation
    spec_type = spec.spec_type.strip().lower()
    if spec_type not in VALID_SPEC_TYPES:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] Unsupported spec_type {spec.spec_type!r}; expected one of {VALID_SPEC_TYPES}."
        )
    if spec.draft_backend is not None and spec.draft_backend.strip().lower() not in ("dspark", "dflash"):
        raise VoltaSafetyError(
            f"[{spec.worker_id}] draft_backend must be 'dspark', 'dflash', or None; got {spec.draft_backend!r}."
        )
    if spec_type in ("draft-dspark", "draft-dflash") and not spec.draft_model_path:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] spec_type={spec_type!r} requires draft_model_path to be set."
        )
    if spec.spec_ngram_mod_n_match < 1:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] spec_ngram_mod_n_match must be >= 1, got {spec.spec_ngram_mod_n_match}."
        )
    if spec.spec_ngram_mod_n_min < 1 or spec.spec_ngram_mod_n_max < spec.spec_ngram_mod_n_min:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] Invalid ngram-mod bounds: min={spec.spec_ngram_mod_n_min}, "
            f"max={spec.spec_ngram_mod_n_max}."
        )
    if spec.cache_reuse < 0:
        raise VoltaSafetyError(
            f"[{spec.worker_id}] cache_reuse must be >= 0, got {spec.cache_reuse}."
        )

    bf16_warnings = audit_volta_sm70_bf16_risk(spec)
    if strict_bf16 and bf16_warnings:
        raise VoltaSafetyError("; ".join(bf16_warnings))
    return bf16_warnings


def build_worker_env(spec: V100WorkerSpec) -> dict[str, str]:
    """Return isolated environment variables for a single V100 worker process."""
    return {
        "CUDA_VISIBLE_DEVICES": spec.cuda_visible_devices,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "HF_HUB_OFFLINE": "1",
    }


def build_llama_server_argv(
    spec: V100WorkerSpec,
    *,
    strict_bf16: bool = False,
    emit_warnings: bool = True,
) -> list[str]:
    """Build exact, validated `llama-server` argv list for a V100 sm_70 worker.

    Enforces CUDA-Graph preservation (`--parallel 1`), PCIe-safe `--split-mode layer`,
    zero-VRAM `--spec-type ngram-mod` (with optional DSpark/DFlash drafter stacking),
    Hadamard KV quantization `-ctk q8_0 -ctv q4_0`, and `--slots --cache-reuse 256`.
    """
    bf16_warnings = validate_v100_worker_spec(spec, strict_bf16=strict_bf16)
    if emit_warnings:
        for msg in bf16_warnings:
            warnings.warn(msg, VoltaBF16RepackWarning, stacklevel=2)

    argv: list[str] = [
        spec.llama_server_bin,
        "--model",
        spec.model_path,
        "--alias",
        spec.model_alias,
        "--host",
        spec.host,
        "--port",
        str(spec.port),
        "--parallel",
        str(spec.parallel_slots),
        "--ctx-size",
        str(spec.ctx_size),
        "-ngl",
        str(spec.n_gpu_layers),
        "-fa",
        spec.flash_attn.strip().lower(),
        "--split-mode",
        spec.split_mode.strip().lower(),
    ]

    if spec.tensor_split is not None:
        formatted = ",".join(
            str(int(v)) if float(v).is_integer() else str(v) for v in spec.tensor_split
        )
        argv.extend(["--tensor-split", formatted])

    # Hadamard KV quantization (PR #21038)
    argv.extend(["-ctk", spec.cache_type_k.strip().lower(), "-ctv", spec.cache_type_v.strip().lower()])

    # Slot management & prefix cache reuse
    if spec.enable_slots:
        argv.append("--slots")
    if spec.cache_reuse > 0:
        argv.extend(["--cache-reuse", str(spec.cache_reuse)])
    if spec.slot_save_path:
        argv.extend(["--slot-save-path", spec.slot_save_path])
    if spec.slot_prompt_similarity is not None:
        argv.extend(["--slot-prompt-similarity", f"{spec.slot_prompt_similarity:.2f}"])

    # Speculative decoding: zero-VRAM ngram-mod (PR #19164) + opt-in DSpark/DFlash stacking
    spec_type = spec.spec_type.strip().lower()
    if spec.draft_model_path:
        argv.extend(["--model-draft", spec.draft_model_path])

    effective_spec_type = spec_type
    if spec.draft_model_path and spec.draft_backend and spec_type == "ngram-mod":
        # Opt-in drafter stacking: keep --model-draft alongside ngram-mod or promote to draft-*
        # when stack_ngram_mod_with_drafter is False.
        if not spec.stack_ngram_mod_with_drafter:
            effective_spec_type = f"draft-{spec.draft_backend.strip().lower()}"

    if effective_spec_type != "none":
        argv.extend(["--spec-type", effective_spec_type])

    include_ngram_params = effective_spec_type == "ngram-mod" or (
        bool(spec.draft_model_path)
        and spec.stack_ngram_mod_with_drafter
        and effective_spec_type in ("draft-dspark", "draft-dflash")
    )
    if include_ngram_params:
        argv.extend(
            [
                "--spec-ngram-mod-n-match",
                str(spec.spec_ngram_mod_n_match),
                "--spec-ngram-mod-n-min",
                str(spec.spec_ngram_mod_n_min),
                "--spec-ngram-mod-n-max",
                str(spec.spec_ngram_mod_n_max),
            ]
        )

    if spec.draft_max is not None:
        argv.extend(["--draft-max", str(spec.draft_max)])
    if spec.draft_min is not None:
        argv.extend(["--draft-min", str(spec.draft_min)])

    # Optional vision projector
    if spec.mmproj_path:
        argv.extend(["--mmproj", spec.mmproj_path])
        if spec.mmproj_no_offload:
            argv.append("--no-mmproj-offload")

    # Repeatable tensor offload overrides (-ot)
    for override in spec.tensor_overrides:
        argv.extend(["-ot", override])

    if spec.threads is not None:
        argv.extend(["--threads", str(spec.threads)])
    if spec.use_jinja:
        argv.append("--jinja")
    if spec.no_webui:
        argv.append("--no-webui")
    if spec.no_warmup:
        argv.append("--no-warmup")
    if spec.api_key_file:
        argv.extend(["--api-key-file", spec.api_key_file])
    if spec.extra_args:
        argv.extend(spec.extra_args)

    return argv


def build_power_cap_preflight_commands(
    *,
    gpu_ids: Sequence[int] = (0, 1, 2, 3),
    power_limit_watts: int = DEFAULT_V100_POWER_LIMIT_WATTS,
    use_sudo: bool = True,
) -> list[list[str]]:
    """Build exact argv command list for Dual-Socket Workstation 4x V100 180W power-cap preflight.

    Returns pure argv lists (no shell strings) covering persistence mode, global/per-GPU
    `nvidia-smi -pl 180`, and CSV verification query.
    """
    if not gpu_ids:
        raise VoltaSafetyError("gpu_ids must be non-empty for power-cap preflight.")
    if not (V100_PCIE_MIN_POWER_LIMIT_WATTS <= power_limit_watts <= V100_PCIE_MAX_TDP_WATTS):
        raise VoltaSafetyError(
            f"power_limit_watts ({power_limit_watts}W) must be within V100 PCIe bounds "
            f"[{V100_PCIE_MIN_POWER_LIMIT_WATTS}W, {V100_PCIE_MAX_TDP_WATTS}W]."
        )
    if power_limit_watts > HOST_1300W_SAFE_POWER_LIMIT_MAX_WATTS:
        warnings.warn(
            f"Power limit {power_limit_watts}W exceeds Dual-Socket Workstation 1300W PSU safe envelope "
            f"(<= {HOST_1300W_SAFE_POWER_LIMIT_MAX_WATTS}W/GPU, recommended 180W = 720W total).",
            UserWarning,
            stacklevel=2,
        )

    prefix = ["sudo"] if use_sudo else []
    cmds: list[list[str]] = [
        [*prefix, "nvidia-smi", "-pm", "1"],
        [*prefix, "nvidia-smi", "-pl", str(power_limit_watts)],
    ]
    for gpu_id in gpu_ids:
        cmds.append([*prefix, "nvidia-smi", "-i", str(gpu_id), "-pl", str(power_limit_watts)])
    cmds.append(
        [
            "nvidia-smi",
            "--query-gpu=index,name,power.limit,temperature.gpu,memory.total",
            "--format=csv,noheader",
        ]
    )
    return cmds


def _validate_pool_gpu_partition(specs: Sequence[V100WorkerSpec]) -> None:
    seen: dict[int, str] = {}
    for spec in specs:
        for gpu_id in spec.gpu_ids:
            if gpu_id in seen:
                raise VoltaSafetyError(
                    f"GPU {gpu_id} is assigned to both {seen[gpu_id]!r} and {spec.worker_id!r}. "
                    "Each physical V100 must belong to an exclusive worker partition."
                )
            seen[gpu_id] = spec.worker_id
    ports = [s.port for s in specs]
    if len(set(ports)) != len(ports):
        raise VoltaSafetyError(f"Duplicate ports detected across pool specs: {ports!r}")


def build_4v100_pool_specs(
    preset: str = "homogeneous_inkling4",
    *,
    host: str = "127.0.0.1",
    base_port: int = 19100,
    llama_server_bin: str = DEFAULT_LLAMA_SERVER_BIN,
    api_key_file: str | None = None,
    enable_drafter: bool = False,
    stack_ngram_mod_with_drafter: bool = True,
    jit_variant: str = "muse_glimmer15",
    inkling_model_path: str = DEFAULT_INKLING2_MODEL,
    inkling_draft_path: str = DEFAULT_INKLING2_DSPARK,
    qwen4_model_path: str = DEFAULT_QWEN4_35B_MODEL,
    qwen4_draft_path: str = DEFAULT_QWEN4_DFLASH,
    deepseek_model_path: str = DEFAULT_DEEPSEEK_1214_MODEL,
    deepseek_draft_path: str = DEFAULT_DEEPSEEK_1214_DSPARK,
    muse_model_path: str = DEFAULT_MUSE_GLIMMER15_MODEL,
    muse_draft_path: str = DEFAULT_MUSE_GLIMMER15_DFLASH,
    ctx_size: int = 32768,
    architect_ctx_size: int = 65536,
    slot_save_root: str | None = DEFAULT_KV_SLOTS_ROOT,
) -> list[V100WorkerSpec]:
    """Build validated 4x V100 32GB PCIe worker specs for a named workstation preset.

    Supported presets:
      - `homogeneous_inkling4`: 4 independent 1-GPU `--parallel 1` Inkling-2-Mini workers
        (`CUDA_VISIBLE_DEVICES=0..3`) for 4x parallel Best-of-N with 100% CUDA Graph reuse.
      - `heterogeneous_ensemble`: 2x Inkling-2-Mini (GPUs 0, 1) + 2x Qwen4-35B-A3B (GPUs 2, 3),
        each `--parallel 1` for cross-family diversity without PCIe AllReduce.
      - `architect_3plus1`: 3-GPU Frontier-MoE layer-split Architect (`CUDA_VISIBLE_DEVICES=0,1,2`,
        `--split-mode layer --tensor-split 1,1,1`) + 1-GPU JIT agent (`CUDA_VISIBLE_DEVICES=3`,
        `jit_variant="muse_glimmer15"` or `"inkling2"`).
    """
    canonical = _PRESET_ALIASES.get(preset.strip().lower())
    if canonical is None:
        raise VoltaSafetyError(
            f"Unknown 4x V100 pool preset {preset!r}. Expected one of {POOL_PRESETS} "
            f"(aliases: {sorted(_PRESET_ALIASES)})."
        )

    def _slot_dir(name: str) -> str | None:
        return f"{slot_save_root.rstrip('/')}/{name}" if slot_save_root else None

    specs: list[V100WorkerSpec] = []

    if canonical == "homogeneous_inkling4":
        for gpu_idx in range(4):
            worker_id = f"v100-gpu{gpu_idx}-inkling2"
            specs.append(
                V100WorkerSpec(
                    worker_id=worker_id,
                    gpu_ids=(gpu_idx,),
                    host=host,
                    port=base_port + gpu_idx,
                    model_path=inkling_model_path,
                    model_alias=f"inkling-2-mini-v100-gpu{gpu_idx}",
                    model_family="inkling2",
                    role="worker",
                    llama_server_bin=llama_server_bin,
                    parallel_slots=1,
                    preserve_cuda_graphs=True,
                    ctx_size=ctx_size,
                    n_gpu_layers=99,
                    flash_attn="on",
                    cache_type_k="q8_0",
                    cache_type_v="q4_0",
                    split_mode="layer",
                    has_nvlink=False,
                    spec_type="ngram-mod",
                    spec_ngram_mod_n_match=12,
                    spec_ngram_mod_n_min=8,
                    spec_ngram_mod_n_max=16,
                    draft_model_path=inkling_draft_path if enable_drafter else None,
                    draft_backend="dspark" if enable_drafter else None,
                    stack_ngram_mod_with_drafter=stack_ngram_mod_with_drafter,
                    enable_slots=True,
                    cache_reuse=256,
                    slot_save_path=_slot_dir(worker_id),
                    threads=6,
                    api_key_file=api_key_file,
                )
            )

    elif canonical == "heterogeneous_ensemble":
        layout = [
            (0, "inkling2", inkling_model_path, inkling_draft_path, "dspark", "inkling-2-mini"),
            (1, "inkling2", inkling_model_path, inkling_draft_path, "dspark", "inkling-2-mini"),
            (2, "qwen4", qwen4_model_path, qwen4_draft_path, "dflash", "qwen4-35b-a3b"),
            (3, "qwen4", qwen4_model_path, qwen4_draft_path, "dflash", "qwen4-35b-a3b"),
        ]
        for gpu_idx, family, mpath, dpath, dbackend, slug in layout:
            worker_id = f"v100-gpu{gpu_idx}-{family}"
            specs.append(
                V100WorkerSpec(
                    worker_id=worker_id,
                    gpu_ids=(gpu_idx,),
                    host=host,
                    port=base_port + gpu_idx,
                    model_path=mpath,
                    model_alias=f"{slug}-v100-gpu{gpu_idx}",
                    model_family=family,
                    role="worker",
                    llama_server_bin=llama_server_bin,
                    parallel_slots=1,
                    preserve_cuda_graphs=True,
                    ctx_size=ctx_size,
                    n_gpu_layers=99,
                    flash_attn="on",
                    cache_type_k="q8_0",
                    cache_type_v="q4_0",
                    split_mode="layer",
                    has_nvlink=False,
                    spec_type="ngram-mod",
                    spec_ngram_mod_n_match=12,
                    spec_ngram_mod_n_min=8,
                    spec_ngram_mod_n_max=16,
                    draft_model_path=dpath if enable_drafter else None,
                    draft_backend=dbackend if enable_drafter else None,
                    stack_ngram_mod_with_drafter=stack_ngram_mod_with_drafter,
                    enable_slots=True,
                    cache_reuse=256,
                    slot_save_path=_slot_dir(worker_id),
                    threads=6,
                    api_key_file=api_key_file,
                )
            )

    elif canonical == "architect_3plus1":
        jit_norm = jit_variant.strip().lower()
        if jit_norm in ("muse", "muse_glimmer15", "muse-glimmer-1.5"):
            jit_family = "muse_glimmer15"
            jit_model = muse_model_path
            jit_draft = muse_draft_path
            jit_draft_backend = "dflash"
            jit_alias = "muse-glimmer-1.5-v100-gpu3"
        elif jit_norm in ("inkling", "inkling2", "inkling-2-mini"):
            jit_family = "inkling2"
            jit_model = inkling_model_path
            jit_draft = inkling_draft_path
            jit_draft_backend = "dspark"
            jit_alias = "inkling-2-mini-v100-gpu3"
        else:
            raise VoltaSafetyError(
                f"Unsupported jit_variant {jit_variant!r} for architect_3plus1; "
                "expected 'muse_glimmer15' or 'inkling2'."
            )

        specs.append(
            V100WorkerSpec(
                worker_id="v100-gpu012-deepseek1214",
                gpu_ids=(0, 1, 2),
                host=host,
                port=base_port,
                model_path=deepseek_model_path,
                model_alias="frontier-moe-flash-v100-gpu012",
                model_family="deepseek41",
                role="architect",
                llama_server_bin=llama_server_bin,
                parallel_slots=1,
                preserve_cuda_graphs=True,
                ctx_size=architect_ctx_size,
                n_gpu_layers=99,
                flash_attn="on",
                cache_type_k="q8_0",
                cache_type_v="q4_0",
                split_mode="layer",
                tensor_split=(1.0, 1.0, 1.0),
                has_nvlink=False,
                spec_type="ngram-mod",
                spec_ngram_mod_n_match=12,
                spec_ngram_mod_n_min=8,
                spec_ngram_mod_n_max=16,
                draft_model_path=deepseek_draft_path if enable_drafter else None,
                draft_backend="dspark" if enable_drafter else None,
                stack_ngram_mod_with_drafter=stack_ngram_mod_with_drafter,
                enable_slots=True,
                cache_reuse=256,
                slot_save_path=_slot_dir("v100-gpu012-deepseek1214"),
                threads=20,
                api_key_file=api_key_file,
                tensor_overrides=DEFAULT_DEEPSEEK_CPU_OVERRIDES,
            )
        )
        specs.append(
            V100WorkerSpec(
                worker_id=f"v100-gpu3-{jit_family}",
                gpu_ids=(3,),
                host=host,
                port=base_port + 1,
                model_path=jit_model,
                model_alias=jit_alias,
                model_family=jit_family,
                role="jit_agent",
                llama_server_bin=llama_server_bin,
                parallel_slots=1,
                preserve_cuda_graphs=True,
                ctx_size=ctx_size,
                n_gpu_layers=99,
                flash_attn="on",
                cache_type_k="q8_0",
                cache_type_v="q4_0",
                split_mode="layer",
                has_nvlink=False,
                spec_type="ngram-mod",
                spec_ngram_mod_n_match=12,
                spec_ngram_mod_n_min=8,
                spec_ngram_mod_n_max=16,
                draft_model_path=jit_draft if enable_drafter else None,
                draft_backend=jit_draft_backend if enable_drafter else None,
                stack_ngram_mod_with_drafter=stack_ngram_mod_with_drafter,
                enable_slots=True,
                cache_reuse=256,
                slot_save_path=_slot_dir(f"v100-gpu3-{jit_family}"),
                threads=6,
                api_key_file=api_key_file,
            )
        )

    _validate_pool_gpu_partition(specs)
    for spec in specs:
        validate_v100_worker_spec(spec)
    return specs


# ---------------------------------------------------------------------------
# 2. SHA-256 Sealed Pool Telemetry Receipts
# ---------------------------------------------------------------------------


def seal_pool_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 seal (`receipt_sha256`) to a pool telemetry receipt."""
    body = copy.deepcopy(dict(payload))
    body.pop("receipt_sha256", None)
    digest = _sha256_text(_canonical_json(body))
    body["receipt_sha256"] = digest
    return body


def verify_pool_receipt(receipt: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify integrity of a SHA-256-sealed pool telemetry receipt.

    Returns `(True, "OK")` when the canonical SHA-256 digest matches exactly, or
    `(False, reason)` on missing/malformed/tampered receipts.
    """
    if not isinstance(receipt, Mapping):
        return False, "Receipt must be a mapping."
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False, "Missing or malformed receipt_sha256."
    try:
        int(claimed, 16)
    except ValueError:
        return False, "receipt_sha256 is not valid hexadecimal."

    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    expected = _sha256_text(_canonical_json(body))
    if not hmac.compare_digest(claimed.lower(), expected.lower()):
        return False, f"SHA-256 mismatch: expected {expected}, got {claimed}."
    return True, "OK"


# ---------------------------------------------------------------------------
# 3. Concurrent Parallel Best-of-N Fan-Out Pool (`WorkerPoolOrchestrator`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolWorkerEndpoint:
    """Live HTTP endpoint descriptor for one independent llama-server pool worker."""

    worker_id: str
    base_url: str
    model_alias: str
    model_family: str = "generic"
    role: str = "worker"
    gpu_ids: tuple[int, ...] = (0,)
    api_key: str | None = None
    api_key_file: str | None = None
    raw_passthrough_mode: bool = False

    @classmethod
    def from_spec(
        cls,
        spec: V100WorkerSpec,
        *,
        api_key: str | None = None,
        raw_passthrough_mode: bool = False,
    ) -> PoolWorkerEndpoint:
        return cls(
            worker_id=spec.worker_id,
            base_url=spec.base_url,
            model_alias=spec.model_alias,
            model_family=spec.model_family,
            role=spec.role,
            gpu_ids=spec.gpu_ids,
            api_key=api_key,
            api_key_file=spec.api_key_file,
            raw_passthrough_mode=raw_passthrough_mode,
        )

    def resolve_api_key(self, override_key: str | None = None) -> str | None:
        if override_key is not None:
            return override_key.strip() or None
        if self.api_key is not None:
            return self.api_key.strip() or None
        if self.api_key_file:
            p = Path(self.api_key_file)
            if p.is_file():
                token = p.read_text(encoding="utf-8").strip()
                return token or None
        return None


@dataclass
class WorkerHealthState:
    worker_id: str
    base_url: str
    model_alias: str
    model_family: str
    gpu_ids: tuple[int, ...]
    healthy: bool = True
    consecutive_failures: int = 0
    total_requests: int = 0
    total_successes: int = 0
    total_failures: int = 0
    in_flight: int = 0
    last_error: str | None = None
    last_latency_sec: float | None = None
    last_updated_utc: str | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "base_url": self.base_url,
            "model_alias": self.model_alias,
            "model_family": self.model_family,
            "gpu_ids": list(self.gpu_ids),
            "healthy": self.healthy,
            "consecutive_failures": self.consecutive_failures,
            "total_requests": self.total_requests,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "last_error": self.last_error,
            "last_latency_sec": (
                round(self.last_latency_sec, 6) if self.last_latency_sec is not None else None
            ),
            "last_updated_utc": self.last_updated_utc,
        }


@dataclass(frozen=True)
class RolloutAttempt:
    worker_id: str
    model_family: str
    ok: bool
    latency_sec: float
    http_status: int | None = None
    error: str | None = None
    retryable: bool = False


@dataclass(frozen=True)
class CandidateRollout:
    rollout_index: int
    worker_id: str
    model_family: str
    model_alias: str
    temperature: float
    seed: int | None
    text: str
    latency_sec: float
    ok: bool
    score: float
    verified: bool
    score_details: dict[str, Any] = field(default_factory=dict)
    failover_from: tuple[str, ...] = ()
    attempts: tuple[RolloutAttempt, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_receipt_dict(self) -> dict[str, Any]:
        return {
            "rollout_index": self.rollout_index,
            "worker_id": self.worker_id,
            "model_family": self.model_family,
            "model_alias": self.model_alias,
            "temperature": self.temperature,
            "seed": self.seed,
            "ok": self.ok,
            "latency_sec": round(self.latency_sec, 6),
            "score": round(float(self.score), 6),
            "verified": bool(self.verified),
            "score_details": self.score_details,
            "text_len": len(self.text),
            "text_sha256": _sha256_text(self.text),
            "failover_from": list(self.failover_from),
            "attempts_count": len(self.attempts),
            "usage": self.usage,
            "error": self.error,
        }


@dataclass(frozen=True)
class BestOfNResult:
    winner: CandidateRollout
    candidates: tuple[CandidateRollout, ...]
    selection_method: str
    parallel_wall_sec: float
    sum_worker_sec: float
    effective_concurrency_speedup: float
    failover_count: int
    worker_health: dict[str, dict[str, Any]]
    receipt: dict[str, Any]


def _normalize_score_output(
    raw_score: float | int | Mapping[str, Any] | tuple[Any, ...],
) -> tuple[float, bool, dict[str, Any]]:
    if isinstance(raw_score, Mapping):
        score_val = float(raw_score.get("score", 0.0))
        verified = bool(raw_score.get("verified", score_val > 0.0))
        details = {
            str(k): v
            for k, v in raw_score.items()
            if k not in ("score", "verified")
        }
        return score_val, verified, details
    if isinstance(raw_score, tuple) and len(raw_score) == 2 and isinstance(raw_score[1], Mapping):
        score_val = float(raw_score[0])
        details = dict(raw_score[1])
        verified = bool(details.pop("verified", score_val > 0.0))
        return score_val, verified, details
    score_val = float(raw_score)
    return score_val, bool(score_val > 0.0), {}


def _build_direct_opener() -> urllib.request.OpenerDirector:
    """Build a proxy-free urllib opener so loopback/LAN calls bypass macOS/OS proxy lookups."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class WorkerPoolOrchestrator:
    """ThreadPoolExecutor-backed concurrent Best-of-N orchestrator over independent V100 workers."""

    def __init__(
        self,
        workers: Sequence[PoolWorkerEndpoint | V100WorkerSpec],
        *,
        default_api_key: str | None = None,
        default_timeout_sec: float = 60.0,
        default_raw_passthrough_mode: bool = False,
        max_pool_threads: int | None = None,
    ) -> None:
        if not workers:
            raise ValueError("WorkerPoolOrchestrator requires at least one worker.")
        endpoints: list[PoolWorkerEndpoint] = []
        seen_ids: set[str] = set()
        for item in workers:
            ep = (
                PoolWorkerEndpoint.from_spec(
                    item,
                    api_key=default_api_key,
                    raw_passthrough_mode=default_raw_passthrough_mode,
                )
                if isinstance(item, V100WorkerSpec)
                else item
            )
            if ep.worker_id in seen_ids:
                raise ValueError(f"Duplicate worker_id in pool: {ep.worker_id!r}")
            seen_ids.add(ep.worker_id)
            endpoints.append(ep)

        self._endpoints: tuple[PoolWorkerEndpoint, ...] = tuple(endpoints)
        self._by_id: dict[str, PoolWorkerEndpoint] = {ep.worker_id: ep for ep in endpoints}
        self._default_api_key = default_api_key
        self._default_timeout_sec = float(default_timeout_sec)
        self._default_raw_passthrough_mode = bool(default_raw_passthrough_mode)
        self._max_pool_threads = max_pool_threads

        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._health: dict[str, WorkerHealthState] = {
            ep.worker_id: WorkerHealthState(
                worker_id=ep.worker_id,
                base_url=ep.base_url,
                model_alias=ep.model_alias,
                model_family=ep.model_family,
                gpu_ids=ep.gpu_ids,
                healthy=True,
            )
            for ep in endpoints
        }

    @property
    def endpoints(self) -> tuple[PoolWorkerEndpoint, ...]:
        return self._endpoints

    def get_worker_health(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {wid: st.snapshot() for wid, st in self._health.items()}

    def reset_worker_health(self, worker_id: str | None = None) -> None:
        with self._lock:
            targets = [self._health[worker_id]] if worker_id is not None else list(self._health.values())
            for st in targets:
                st.healthy = True
                st.consecutive_failures = 0
                st.last_error = None
                st.last_updated_utc = _utc_now_iso()

    def probe_health(
        self,
        *,
        timeout_sec: float = 2.0,
        api_key: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Concurrently probe `GET /health` across all pool workers and update health states."""
        def _probe_one(ep: PoolWorkerEndpoint) -> None:
            url = f"{ep.base_url.rstrip('/')}/health"
            headers: dict[str, str] = {"Accept": "application/json"}
            token = ep.resolve_api_key(api_key if api_key is not None else self._default_api_key)
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(url, headers=headers, method="GET")
            opener = _build_direct_opener()
            t0 = time.monotonic()
            ok = False
            err_msg: str | None = None
            try:
                with opener.open(req, timeout=timeout_sec) as resp:
                    status = getattr(resp, "status", 200)
                    _ = resp.read()
                    ok = 200 <= int(status) < 300
                    if not ok:
                        err_msg = f"HTTP {status}"
            except urllib.error.HTTPError as exc:
                err_msg = f"HTTP {exc.code}: {exc.reason}"
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, http.client.HTTPException) as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
            dt = time.monotonic() - t0
            with self._lock:
                st = self._health[ep.worker_id]
                st.last_latency_sec = dt
                st.last_updated_utc = _utc_now_iso()
                if ok:
                    st.healthy = True
                    st.consecutive_failures = 0
                    st.last_error = None
                else:
                    st.healthy = False
                    st.consecutive_failures += 1
                    st.last_error = err_msg

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self._endpoints)) as pool:
            futs = [pool.submit(_probe_one, ep) for ep in self._endpoints]
            for fut in futs:
                fut.result()
        return self.get_worker_health()

    def _build_diverse_worker_order(self) -> list[PoolWorkerEndpoint]:
        """Return healthy-first, family-interleaved worker ordering starting from round-robin cursor."""
        with self._lock:
            healthy_eps = [ep for ep in self._endpoints if self._health[ep.worker_id].healthy]
            unhealthy_eps = [ep for ep in self._endpoints if not self._health[ep.worker_id].healthy]
            active = healthy_eps if healthy_eps else list(self._endpoints)

            # Group active endpoints by model_family while preserving stable family order
            family_order: list[str] = []
            buckets: dict[str, list[PoolWorkerEndpoint]] = defaultdict(list)
            for ep in active:
                if ep.model_family not in buckets:
                    family_order.append(ep.model_family)
                buckets[ep.model_family].append(ep)

            interleaved: list[PoolWorkerEndpoint] = []
            max_bucket = max((len(v) for v in buckets.values()), default=0)
            for slot in range(max_bucket):
                for fam in family_order:
                    if slot < len(buckets[fam]):
                        interleaved.append(buckets[fam][slot])

            if interleaved:
                shift = self._rr_cursor % len(interleaved)
                rotated = interleaved[shift:] + interleaved[:shift]
                self._rr_cursor = (self._rr_cursor + 1) % len(interleaved)
            else:
                rotated = []

            if healthy_eps:
                return rotated
            return rotated + [ep for ep in unhealthy_eps if ep not in rotated]

    def _select_failover_peer(
        self,
        tried_worker_ids: set[str],
        preferred_family: str | None = None,
    ) -> PoolWorkerEndpoint | None:
        """Select the best untried healthy peer (lowest active in_flight load, diversity-aware)."""
        with self._lock:
            candidates = [
                ep
                for ep in self._endpoints
                if ep.worker_id not in tried_worker_ids and self._health[ep.worker_id].healthy
            ]
            if not candidates:
                return None

            def _rank(ep: PoolWorkerEndpoint) -> tuple[int, int, int, int]:
                st = self._health[ep.worker_id]
                # Prefer lowest in_flight, fewest consecutive failures, then distinct/preferred family parity
                same_fam_penalty = 0 if (preferred_family and ep.model_family == preferred_family) else 1
                return (
                    st.in_flight,
                    st.consecutive_failures,
                    st.total_requests,
                    same_fam_penalty,
                )

            candidates.sort(key=_rank)
            return candidates[0]

    def _invoke_worker_once(
        self,
        ep: PoolWorkerEndpoint,
        *,
        messages: Sequence[Mapping[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int | None,
        api_key: str | None,
        passthrough_raw_mode: bool,
        extra_headers: Mapping[str, str] | None,
        extra_payload: Mapping[str, Any] | None,
        timeout_sec: float,
    ) -> tuple[str | None, dict[str, Any], RolloutAttempt]:
        url = f"{ep.base_url.rstrip('/')}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": ep.model_alias,
            "messages": [dict(m) for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if extra_payload:
            for k, v in extra_payload.items():
                payload[k] = v

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        token = ep.resolve_api_key(api_key if api_key is not None else self._default_api_key)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if passthrough_raw_mode or ep.raw_passthrough_mode or self._default_raw_passthrough_mode:
            headers["X-ExoCore-Mode"] = "raw"
        if extra_headers:
            for hk, hv in extra_headers.items():
                headers[str(hk)] = str(hv)

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        opener = _build_direct_opener()

        with self._lock:
            st = self._health[ep.worker_id]
            st.in_flight += 1
            st.total_requests += 1

        t0 = time.monotonic()
        http_status: int | None = None
        text: str | None = None
        usage: dict[str, Any] = {}
        err_msg: str | None = None
        retryable = False

        try:
            with opener.open(req, timeout=timeout_sec) as resp:
                http_status = int(getattr(resp, "status", 200))
                raw_bytes = resp.read()
            if not (200 <= http_status < 300):
                err_msg = f"HTTP {http_status}"
                retryable = http_status >= 500 or http_status == 429
            else:
                parsed = json.loads(raw_bytes.decode("utf-8"))
                choices = parsed.get("choices")
                if not isinstance(choices, list) or not choices:
                    err_msg = "Malformed OpenAI response: missing choices[]"
                    retryable = True
                else:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content")
                    if content is None:
                        content = choices[0].get("text", "")
                    text = str(content)
                    if isinstance(parsed.get("usage"), Mapping):
                        usage = dict(parsed["usage"])
        except urllib.error.HTTPError as exc:
            http_status = int(exc.code)
            err_msg = f"HTTP {exc.code}: {exc.reason}"
            retryable = http_status >= 500 or http_status == 429
        except (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            OSError,
            http.client.HTTPException,
        ) as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            retryable = True
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            err_msg = f"InvalidJSON: {exc}"
            retryable = True

        dt = time.monotonic() - t0
        ok = text is not None and err_msg is None

        with self._lock:
            st = self._health[ep.worker_id]
            st.in_flight = max(0, st.in_flight - 1)
            st.last_latency_sec = dt
            st.last_updated_utc = _utc_now_iso()
            if ok:
                st.healthy = True
                st.consecutive_failures = 0
                st.total_successes += 1
                st.last_error = None
            else:
                st.total_failures += 1
                st.consecutive_failures += 1
                st.last_error = err_msg
                if retryable:
                    st.healthy = False

        attempt = RolloutAttempt(
            worker_id=ep.worker_id,
            model_family=ep.model_family,
            ok=ok,
            latency_sec=dt,
            http_status=http_status,
            error=err_msg,
            retryable=retryable,
        )
        return text, usage, attempt

    def _run_single_rollout(
        self,
        *,
        rollout_index: int,
        initial_worker: PoolWorkerEndpoint,
        messages: Sequence[Mapping[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int | None,
        api_key: str | None,
        passthrough_raw_mode: bool,
        extra_headers: Mapping[str, str] | None,
        extra_payload: Mapping[str, Any] | None,
        worker_timeout_sec: float,
        max_retries: int,
        score_fn: Callable[[str], float | int | Mapping[str, Any] | tuple[Any, ...]] | None,
    ) -> CandidateRollout:
        attempts: list[RolloutAttempt] = []
        failover_from: list[str] = []
        tried: set[str] = set()
        current_ep: PoolWorkerEndpoint | None = initial_worker

        final_text = ""
        final_usage: dict[str, Any] = {}
        final_ok = False
        final_error: str | None = None
        chosen_ep = initial_worker

        for attempt_idx in range(max_retries + 1):
            if current_ep is None:
                break
            tried.add(current_ep.worker_id)
            chosen_ep = current_ep
            text, usage, attempt = self._invoke_worker_once(
                current_ep,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                api_key=api_key,
                passthrough_raw_mode=passthrough_raw_mode,
                extra_headers=extra_headers,
                extra_payload=extra_payload,
                timeout_sec=worker_timeout_sec,
            )
            attempts.append(attempt)
            if attempt.ok and text is not None:
                final_text = text
                final_usage = usage
                final_ok = True
                final_error = None
                break

            final_error = attempt.error
            if not attempt.retryable or attempt_idx >= max_retries:
                break

            next_ep = self._select_failover_peer(tried, preferred_family=initial_worker.model_family)
            if next_ep is None:
                break
            failover_from.append(current_ep.worker_id)
            current_ep = next_ep

        total_attempt_latency = sum(a.latency_sec for a in attempts)
        score_val = 0.0
        verified = False
        score_details: dict[str, Any] = {}
        if final_ok and score_fn is not None:
            raw_score = score_fn(final_text)
            score_val, verified, score_details = _normalize_score_output(raw_score)

        return CandidateRollout(
            rollout_index=rollout_index,
            worker_id=chosen_ep.worker_id,
            model_family=chosen_ep.model_family,
            model_alias=chosen_ep.model_alias,
            temperature=float(temperature),
            seed=seed,
            text=final_text,
            latency_sec=total_attempt_latency,
            ok=final_ok,
            score=score_val,
            verified=verified,
            score_details=score_details,
            failover_from=tuple(failover_from),
            attempts=tuple(attempts),
            usage=final_usage,
            error=final_error,
        )

    def fanout_best_of_n(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        n: int = 4,
        temperatures: Sequence[float] | None = None,
        max_tokens: int = 1024,
        seed_base: int | None = 42,
        api_key: str | None = None,
        passthrough_raw_mode: bool = False,
        extra_headers: Mapping[str, str] | None = None,
        extra_payload: Mapping[str, Any] | None = None,
        score_fn: Callable[[str], float | int | Mapping[str, Any] | tuple[Any, ...]] | None = None,
        worker_timeout_sec: float | None = None,
        max_retries_per_rollout: int | None = None,
    ) -> BestOfNResult:
        """Dispatch `n` parallel Best-of-N trajectories concurrently across healthy V100 workers."""
        if n <= 0:
            raise ValueError(f"n must be >= 1, got {n}.")
        if not messages:
            raise ValueError("messages must be non-empty.")

        temps_src = list(temperatures) if temperatures is not None else list(DEFAULT_BEST_OF_N_TEMPERATURES)
        if not temps_src:
            raise ValueError("temperatures must be non-empty when provided.")
        assigned_temps = [float(temps_src[i % len(temps_src)]) for i in range(n)]

        timeout = float(worker_timeout_sec) if worker_timeout_sec is not None else self._default_timeout_sec
        if timeout <= 0:
            raise ValueError(f"worker_timeout_sec must be > 0, got {timeout}.")

        retries = (
            int(max_retries_per_rollout)
            if max_retries_per_rollout is not None
            else max(0, len(self._endpoints) - 1)
        )
        if retries < 0:
            raise ValueError(f"max_retries_per_rollout must be >= 0, got {retries}.")

        # Build diversity-aware initial dispatch plan across workers
        ordered_workers = self._build_diverse_worker_order()
        assignments = [ordered_workers[i % len(ordered_workers)] for i in range(n)]

        max_workers = self._max_pool_threads or max(n, len(self._endpoints))
        wall_start = time.monotonic()

        candidates_by_idx: dict[int, CandidateRollout] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map: dict[concurrent.futures.Future[CandidateRollout], int] = {}
            for idx in range(n):
                seed = (seed_base + idx) if seed_base is not None else None
                fut = executor.submit(
                    self._run_single_rollout,
                    rollout_index=idx,
                    initial_worker=assignments[idx],
                    messages=messages,
                    temperature=assigned_temps[idx],
                    max_tokens=max_tokens,
                    seed=seed,
                    api_key=api_key,
                    passthrough_raw_mode=passthrough_raw_mode,
                    extra_headers=extra_headers,
                    extra_payload=extra_payload,
                    worker_timeout_sec=timeout,
                    max_retries=retries,
                    score_fn=score_fn,
                )
                future_map[fut] = idx

            for fut in concurrent.futures.as_completed(future_map):
                idx = future_map[fut]
                candidates_by_idx[idx] = fut.result()

        parallel_wall_sec = max(time.monotonic() - wall_start, 1e-9)
        ordered_candidates = [candidates_by_idx[i] for i in range(n)]
        succeeded = [c for c in ordered_candidates if c.ok]
        if not succeeded:
            errors = [f"rollout[{c.rollout_index}]={c.error}" for c in ordered_candidates]
            raise PoolExhaustedError(
                f"All {n} Best-of-N rollouts failed across {len(self._endpoints)} workers: "
                + "; ".join(errors)
            )

        # Selection: deterministic score_fn OR canonical majority consensus fallback
        if score_fn is not None:
            selection_method = "score_fn"
            winner = max(
                succeeded,
                key=lambda c: (1 if c.verified else 0, c.score, -c.rollout_index),
            )
        else:
            selection_method = "majority_consensus"
            norm_counts = Counter(c.text.strip() for c in succeeded)
            scored_consensus: list[CandidateRollout] = []
            for c in ordered_candidates:
                if c.ok:
                    freq = norm_counts[c.text.strip()]
                    scored_consensus.append(
                        CandidateRollout(
                            rollout_index=c.rollout_index,
                            worker_id=c.worker_id,
                            model_family=c.model_family,
                            model_alias=c.model_alias,
                            temperature=c.temperature,
                            seed=c.seed,
                            text=c.text,
                            latency_sec=c.latency_sec,
                            ok=c.ok,
                            score=float(freq) / float(len(succeeded)),
                            verified=False,
                            score_details={"consensus_votes": freq, "total_succeeded": len(succeeded)},
                            failover_from=c.failover_from,
                            attempts=c.attempts,
                            usage=c.usage,
                            error=c.error,
                        )
                    )
                else:
                    scored_consensus.append(c)
            ordered_candidates = scored_consensus
            succeeded = [c for c in ordered_candidates if c.ok]
            winner = max(
                succeeded,
                key=lambda c: (c.score, -c.rollout_index),
            )

        sum_worker_sec = sum(c.latency_sec for c in ordered_candidates)
        effective_concurrency_speedup = sum_worker_sec / parallel_wall_sec
        failover_count = sum(len(c.failover_from) for c in ordered_candidates)
        worker_health = self.get_worker_health()

        auth_configured = any(
            ep.resolve_api_key(api_key if api_key is not None else self._default_api_key) is not None
            for ep in self._endpoints
        )

        receipt_payload: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "created_at_utc": _utc_now_iso(),
            "n_requested": n,
            "n_succeeded": len(succeeded),
            "n_failed": n - len(succeeded),
            "failover_count": failover_count,
            "parallel_wall_sec": round(parallel_wall_sec, 6),
            "sum_worker_sec": round(sum_worker_sec, 6),
            "effective_concurrency_speedup": round(effective_concurrency_speedup, 6),
            "selection_method": selection_method,
            "dispatch_summary": {
                "workers_used": sorted({c.worker_id for c in succeeded}),
                "families_used": sorted({c.model_family for c in succeeded}),
                "temperatures_used": assigned_temps,
                "passthrough_raw_mode": bool(passthrough_raw_mode or self._default_raw_passthrough_mode),
                "auth_configured": auth_configured,
            },
            "winner": {
                "rollout_index": winner.rollout_index,
                "worker_id": winner.worker_id,
                "model_family": winner.model_family,
                "model_alias": winner.model_alias,
                "temperature": winner.temperature,
                "score": round(float(winner.score), 6),
                "verified": bool(winner.verified),
                "text_sha256": _sha256_text(winner.text),
            },
            "candidates": [c.to_receipt_dict() for c in ordered_candidates],
            "worker_health": worker_health,
        }
        sealed_receipt = seal_pool_receipt(receipt_payload)

        return BestOfNResult(
            winner=winner,
            candidates=tuple(ordered_candidates),
            selection_method=selection_method,
            parallel_wall_sec=parallel_wall_sec,
            sum_worker_sec=sum_worker_sec,
            effective_concurrency_speedup=effective_concurrency_speedup,
            failover_count=failover_count,
            worker_health=worker_health,
            receipt=sealed_receipt,
        )


# ---------------------------------------------------------------------------
# 4. Exportable Bash & Systemd Launch Script Generator
# ---------------------------------------------------------------------------


def generate_pool_launch_script(
    specs: Sequence[V100WorkerSpec],
    *,
    power_limit_watts: int = DEFAULT_V100_POWER_LIMIT_WATTS,
    apply_power_cap: bool = True,
    health_timeout_sec: int = 300,
    api_key_file: str | None = None,
    strict_bf16: bool = False,
    out_path: str | Path | None = None,
) -> str:
    """Generate a safe, non-destructive bash launcher script for a 4x V100 worker pool.

    Includes:
      - `set -euo pipefail` + clean `trap cleanup INT TERM EXIT` teardown of spawned PIDs;
      - Dual-Socket Workstation per-GPU `nvidia-smi -pl 180` power-cap preflight guard;
      - Per-worker `CUDA_VISIBLE_DEVICES` isolation + exact `shlex.quote`-escaped `llama-server`
        argv (`--parallel 1`, `--spec-type ngram-mod`, `-ctk q8_0 -ctv q4_0`, `--cache-reuse 256`,
        `--split-mode layer`);
      - Startup `/health` probe loop verifying every worker is healthy and alive.
    """
    if not specs:
        raise VoltaSafetyError("specs must contain at least one V100WorkerSpec.")
    _validate_pool_gpu_partition(specs)

    all_gpus = sorted({g for s in specs for g in s.gpu_ids})
    power_cmds = build_power_cap_preflight_commands(
        gpu_ids=all_gpus,
        power_limit_watts=power_limit_watts,
        use_sudo=True,
    )

    validated_entries: list[tuple[V100WorkerSpec, list[str], dict[str, str], list[str]]] = []
    for spec in specs:
        bf16_warns = audit_volta_sm70_bf16_risk(spec)
        argv = build_llama_server_argv(spec, strict_bf16=strict_bf16, emit_warnings=False)
        env = build_worker_env(spec)
        validated_entries.append((spec, argv, env, bf16_warns))

    effective_key_file = api_key_file
    if effective_key_file is None:
        for spec in specs:
            if spec.api_key_file:
                effective_key_file = spec.api_key_file
                break

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# ============================================================================",
        "# 4x NVIDIA V100 32GB (Volta sm_70, PCIe 3.0, NO NVLink) Worker Pool Launcher",
        "# Generated by scripts/v100_4worker_pool_orchestrator.py",
        "#   - Independent --parallel 1 workers preserve 100% CUDA Graph reuse (#34388/#28404)",
        "#   - Zero PCIe 3.0 AllReduce stalls (--split-mode layer enforced)",
        "#   - Zero-VRAM --spec-type ngram-mod (PR #19164) + Hadamard KV -ctk q8_0 -ctv q4_0 (PR #21038)",
        "# ============================================================================",
        "",
    ]

    for spec, _argv, _env, bf16_warns in validated_entries:
        for warn in bf16_warns:
            lines.append(f"# WARNING (Volta sm_70 BF16): {warn}")
    if any(w for _, _, _, w in validated_entries):
        lines.append("")

    lines.extend(
        [
            f"HEALTH_TIMEOUT_SEC={shlex.quote(str(int(health_timeout_sec)))}",
            f"POWER_LIMIT_WATTS={shlex.quote(str(int(power_limit_watts)))}",
            f"APPLY_POWER_CAP={shlex.quote('1' if apply_power_cap else '0')}",
            f"API_KEY_FILE={shlex.quote(effective_key_file or '')}",
            "",
            "WORKER_PIDS=()",
            "WORKER_NAMES=()",
            "WORKER_URLS=()",
            "",
            "cleanup() {",
            "  trap - INT TERM EXIT",
            "  local rc=$?",
            '  echo "[v100-pool] Shutting down ${#WORKER_PIDS[@]} worker(s)..."',
            '  if [[ ${#WORKER_PIDS[@]} -gt 0 ]]; then',
            '    for pid in "${WORKER_PIDS[@]}"; do',
            '      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then',
            '        kill -TERM "$pid" 2>/dev/null || true',
            "      fi",
            "    done",
            '    for pid in "${WORKER_PIDS[@]}"; do',
            '      if [[ -n "$pid" ]]; then',
            '        wait "$pid" 2>/dev/null || true',
            "      fi",
            "    done",
            "  fi",
            '  exit "$rc"',
            "}",
            "trap cleanup INT TERM EXIT",
            "",
            "# ----------------------------------------------------------------------------",
            "# [1/3] Dual-Socket Workstation 1300W PSU & Passive V100 HBM2 Power-Cap Guard",
            "# ----------------------------------------------------------------------------",
            'if [[ "$APPLY_POWER_CAP" == "1" && "${SKIP_POWER_CAP:-0}" != "1" ]]; then',
            "  if ! command -v nvidia-smi >/dev/null 2>&1; then",
            '    echo "[v100-pool] ERROR: nvidia-smi not found in PATH." >&2',
            "    exit 1",
            "  fi",
            '  echo "[v100-pool] Enforcing V100 persistence mode and ${POWER_LIMIT_WATTS}W power cap..."',
        ]
    )

    for cmd in power_cmds:
        quoted_cmd = " ".join(shlex.quote(tok) for tok in cmd)
        lines.append(f"  {quoted_cmd}")

    lines.extend(
        [
            "fi",
            "",
            "CURL_AUTH=()",
            'if [[ -n "$API_KEY_FILE" && -f "$API_KEY_FILE" ]]; then',
            '  CURL_AUTH=(-H "Authorization: Bearer $(tr -d \'\\r\\n\' < "$API_KEY_FILE")")',
            "fi",
            "",
            "# ----------------------------------------------------------------------------",
            "# [2/3] Launch Independent CUDA-Graph-Preserving V100 Workers",
            "# ----------------------------------------------------------------------------",
        ]
    )

    for spec, argv, env, _warns in validated_entries:
        if spec.slot_save_path:
            lines.append(f"mkdir -p {shlex.quote(spec.slot_save_path)}")
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        quoted_argv = " \\\n  ".join(shlex.quote(tok) for tok in argv)
        lines.extend(
            [
                f'echo "[v100-pool] Starting {spec.worker_id} (CUDA_VISIBLE_DEVICES={spec.cuda_visible_devices}, {spec.base_url})..."',
                f"{env_prefix} \\",
                f"  {quoted_argv} &",
                'WORKER_PIDS+=("$!")',
                f"WORKER_NAMES+=({shlex.quote(spec.worker_id)})",
                f"WORKER_URLS+=({shlex.quote(spec.base_url)})",
                "",
            ]
        )

    lines.extend(
        [
            "# ----------------------------------------------------------------------------",
            "# [3/3] Startup /health Probe Loop",
            "# ----------------------------------------------------------------------------",
            'for idx in "${!WORKER_PIDS[@]}"; do',
            '  pid="${WORKER_PIDS[$idx]}"',
            '  name="${WORKER_NAMES[$idx]}"',
            '  url="${WORKER_URLS[$idx]}"',
            "  ready=0",
            '  for (( sec=1; sec<=HEALTH_TIMEOUT_SEC; sec++ )); do',
            '    if ! kill -0 "$pid" 2>/dev/null; then',
            '      echo "[v100-pool] ERROR: worker ${name} (pid=${pid}) exited prematurely." >&2',
            "      exit 1",
            "    fi",
            '    health_ok=0',
            '    if [[ ${#CURL_AUTH[@]} -gt 0 ]]; then',
            '      if curl -sf "${CURL_AUTH[@]}" "${url}/health" >/dev/null 2>&1; then',
            '        health_ok=1',
            '      fi',
            '    else',
            '      if curl -sf "${url}/health" >/dev/null 2>&1; then',
            '        health_ok=1',
            '      fi',
            '    fi',
            '    if [[ "$health_ok" == "1" ]]; then',
            '      echo "[v100-pool] Worker ${name} healthy at ${url}/health (${sec}s)."',
            "      ready=1",
            "      break",
            "    fi",
            "    sleep 1",
            "  done",
            '  if [[ "$ready" != "1" ]]; then',
            '    echo "[v100-pool] ERROR: worker ${name} timed out waiting for ${url}/health." >&2',
            "    exit 1",
            "  fi",
            "done",
            "",
            'echo "[v100-pool] All ${#WORKER_PIDS[@]} V100 workers healthy and ready."',
            "wait",
            "",
        ]
    )

    script_text = "\n".join(lines)
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(script_text, encoding="utf-8")
        try:
            os.chmod(target, 0o755)
        except OSError:
            pass
    return script_text


def generate_systemd_service_unit(
    specs: Sequence[V100WorkerSpec],
    *,
    launcher_script_path: str = f"{DEFAULT_LAB_ROOT}/scripts/run_v100_4worker_pool.sh",
    service_name: str = "exocore-v100-4worker-pool",
    service_user: str = "exocore",
    working_directory: str = DEFAULT_LAB_ROOT,
    power_limit_watts: int = DEFAULT_V100_POWER_LIMIT_WATTS,
    out_path: str | Path | None = None,
) -> str:
    """Generate a non-destructive systemd unit supervising the 4x V100 worker pool launcher."""
    if not specs:
        raise VoltaSafetyError("specs must contain at least one V100WorkerSpec.")
    _validate_pool_gpu_partition(specs)
    for spec in specs:
        validate_v100_worker_spec(spec)

    worker_summary = ", ".join(f"{s.worker_id}@GPU[{s.cuda_visible_devices}]:{s.port}" for s in specs)
    unit_text = "\n".join(
        [
            "[Unit]",
            f"Description=4x V100 CUDA-Graph-Preserving Worker Pool ({service_name})",
            f"# Workers: {worker_summary}",
            "After=network-online.target nvidia-persistenced.service",
            "Wants=network-online.target",
            "",
            "[Service]",
            "Type=simple",
            f"User={service_user}",
            f"WorkingDirectory={working_directory}",
            "Environment=HF_HUB_OFFLINE=1",
            "Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID",
            f"Environment=POWER_LIMIT_WATTS={int(power_limit_watts)}",
            f"ExecStart=/usr/bin/env bash {shlex.quote(launcher_script_path)}",
            "KillMode=control-group",
            "KillSignal=SIGTERM",
            "TimeoutStopSec=30",
            "Restart=on-failure",
            "RestartSec=5",
            "LimitNOFILE=65535",
            "",
            "[Install]",
            "WantedBy=multi-user.target",
            "",
        ]
    )
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(unit_text, encoding="utf-8")
    return unit_text


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_plan_payload(
    preset: str,
    *,
    host: str,
    base_port: int,
    enable_drafter: bool,
    jit_variant: str,
    power_limit_watts: int,
    api_key_file: str | None,
) -> dict[str, Any]:
    specs = build_4v100_pool_specs(
        preset=preset,
        host=host,
        base_port=base_port,
        enable_drafter=enable_drafter,
        jit_variant=jit_variant,
        api_key_file=api_key_file,
    )
    all_gpus = sorted({g for s in specs for g in s.gpu_ids})
    workers_plan = []
    for spec in specs:
        bf16_warnings = audit_volta_sm70_bf16_risk(spec)
        argv = build_llama_server_argv(spec, emit_warnings=False)
        workers_plan.append(
            {
                "spec": spec.to_dict(),
                "env": build_worker_env(spec),
                "argv": argv,
                "bf16_warnings": bf16_warnings,
            }
        )
    return {
        "schema_version": POOL_PLAN_SCHEMA_VERSION,
        "preset": _PRESET_ALIASES[preset.strip().lower()],
        "power_cap_preflight_commands": build_power_cap_preflight_commands(
            gpu_ids=all_gpus,
            power_limit_watts=power_limit_watts,
        ),
        "workers": workers_plan,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="4x V100 CUDA-Graph-Preserving Worker Pool & Parallel Best-of-N Orchestrator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Print validated 4x V100 pool plan & llama-server argvs as JSON.")
    p_plan.add_argument("--preset", default="homogeneous_inkling4", choices=sorted(_PRESET_ALIASES))
    p_plan.add_argument("--host", default="127.0.0.1")
    p_plan.add_argument("--base-port", type=int, default=19100)
    p_plan.add_argument("--enable-drafter", action="store_true")
    p_plan.add_argument("--jit-variant", default="muse_glimmer15", choices=("muse_glimmer15", "inkling2"))
    p_plan.add_argument("--power-limit", type=int, default=DEFAULT_V100_POWER_LIMIT_WATTS)
    p_plan.add_argument("--api-key-file", default=None)

    p_gen = sub.add_parser("generate-script", help="Generate bash launcher (and optional systemd unit).")
    p_gen.add_argument("--preset", default="homogeneous_inkling4", choices=sorted(_PRESET_ALIASES))
    p_gen.add_argument("--host", default="127.0.0.1")
    p_gen.add_argument("--base-port", type=int, default=19100)
    p_gen.add_argument("--enable-drafter", action="store_true")
    p_gen.add_argument("--jit-variant", default="muse_glimmer15", choices=("muse_glimmer15", "inkling2"))
    p_gen.add_argument("--power-limit", type=int, default=DEFAULT_V100_POWER_LIMIT_WATTS)
    p_gen.add_argument("--api-key-file", default=None)
    p_gen.add_argument("--out", default=None, help="Explicit output path for generated bash script.")
    p_gen.add_argument("--systemd-out", default=None, help="Optional output path for systemd unit.")

    p_verify = sub.add_parser("verify-receipt", help="Verify SHA-256 integrity of a pool receipt JSON.")
    p_verify.add_argument("receipt_path", help="Path to JSON receipt file.")

    p_fanout = sub.add_parser("fanout", help="Run concurrent Best-of-N fan-out against live worker endpoints.")
    p_fanout.add_argument("--preset", default="homogeneous_inkling4", choices=sorted(_PRESET_ALIASES))
    p_fanout.add_argument("--host", default="127.0.0.1")
    p_fanout.add_argument("--base-port", type=int, default=19100)
    p_fanout.add_argument("--prompt", required=True, help="User prompt to dispatch.")
    p_fanout.add_argument("--system", default=None, help="Optional system prompt.")
    p_fanout.add_argument("-n", "--num-rollouts", type=int, default=4)
    p_fanout.add_argument("--temperatures", default="0.0,0.25,0.5,0.7")
    p_fanout.add_argument("--max-tokens", type=int, default=512)
    p_fanout.add_argument("--timeout", type=float, default=60.0)
    p_fanout.add_argument("--api-key-file", default=None)
    p_fanout.add_argument("--raw-passthrough", action="store_true")
    p_fanout.add_argument("--receipt-out", default=None)

    args = parser.parse_args(argv)

    if args.command == "plan":
        payload = _build_plan_payload(
            args.preset,
            host=args.host,
            base_port=args.base_port,
            enable_drafter=args.enable_drafter,
            jit_variant=args.jit_variant,
            power_limit_watts=args.power_limit,
            api_key_file=args.api_key_file,
        )
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "generate-script":
        specs = build_4v100_pool_specs(
            preset=args.preset,
            host=args.host,
            base_port=args.base_port,
            enable_drafter=args.enable_drafter,
            jit_variant=args.jit_variant,
            api_key_file=args.api_key_file,
        )
        script = generate_pool_launch_script(
            specs,
            power_limit_watts=args.power_limit,
            api_key_file=args.api_key_file,
            out_path=args.out,
        )
        if args.systemd_out:
            generate_systemd_service_unit(
                specs,
                launcher_script_path=args.out or f"{DEFAULT_LAB_ROOT}/scripts/run_v100_4worker_pool.sh",
                power_limit_watts=args.power_limit,
                out_path=args.systemd_out,
            )
        if not args.out:
            sys.stdout.write(script)
        return 0

    if args.command == "verify-receipt":
        raw = json.loads(Path(args.receipt_path).read_text(encoding="utf-8"))
        ok, reason = verify_pool_receipt(raw)
        print(json.dumps({"verified": ok, "reason": reason}, indent=2))
        return 0 if ok else 1

    if args.command == "fanout":
        specs = build_4v100_pool_specs(
            preset=args.preset,
            host=args.host,
            base_port=args.base_port,
            api_key_file=args.api_key_file,
        )
        orch = WorkerPoolOrchestrator(
            specs,
            default_timeout_sec=args.timeout,
            default_raw_passthrough_mode=args.raw_passthrough,
        )
        messages: list[dict[str, str]] = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
        temps = [float(x.strip()) for x in args.temperatures.split(",") if x.strip()]
        res = orch.fanout_best_of_n(
            messages,
            n=args.num_rollouts,
            temperatures=temps,
            max_tokens=args.max_tokens,
            passthrough_raw_mode=args.raw_passthrough,
            worker_timeout_sec=args.timeout,
        )
        if args.receipt_out:
            out_p = Path(args.receipt_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res.receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"winner_text": res.winner.text, "receipt": res.receipt}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_v100_4worker_pool_orchestrator",
        "description": (
            "4x V100 (Volta sm_70 PCIe Gen3, zero NVLink) CUDA-graph-preserving independent worker pool "
            "planner, BF16 repack risk auditor, launcher generator, and parallel Best-of-N orchestrator."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["plan_pool", "generate_script", "audit_bf16", "verify_receipt"],
                    "default": "plan_pool",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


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


def dispatch(action: Any = _EXOCORE_DISPATCH_UNSET, params: Any = _EXOCORE_DISPATCH_UNSET) -> dict[str, Any]:
    """Unified ExoCore deterministic dispatcher for 4x V100 Worker Pool Orchestrator."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'plan_pool')
        if act == "plan_pool":
            plan = _build_plan_payload(
                str(p.get("preset", "homogeneous_inkling4")),
                host=str(p.get("host", "127.0.0.1")),
                base_port=int(p.get("base_port", 19100)),
                enable_drafter=bool(p.get("enable_drafter", False)),
                jit_variant=str(p.get("jit_variant", "muse_glimmer15")),
                power_limit_watts=int(p.get("power_limit_watts", DEFAULT_V100_POWER_LIMIT_WATTS)),
                api_key_file=p.get("api_key_file"),
            )
            out: dict[str, Any] = {"ok": True, "engine": "v100_4worker_pool_orchestrator", "action": act, "plan": plan}
        elif act == "generate_script":
            specs = build_4v100_pool_specs(
                preset=str(p.get("preset", "homogeneous_inkling4")),
                host=str(p.get("host", "127.0.0.1")),
                base_port=int(p.get("base_port", 19100)),
            )
            script = generate_pool_launch_script(
                specs,
                power_limit_watts=int(p.get("power_limit_watts", DEFAULT_V100_POWER_LIMIT_WATTS)),
                out_path=None,
            )
            out = {
                "ok": True,
                "engine": "v100_4worker_pool_orchestrator",
                "action": act,
                "worker_count": len(specs),
                "script_sha256": _sha256_text(script),
                "script_lines": len(script.splitlines()),
            }
        elif act == "audit_bf16":
            specs = build_4v100_pool_specs(preset=str(p.get("preset", "architect_3plus1")))
            audits = [audit_volta_sm70_bf16_risk(s) for s in specs]
            out = {"ok": True, "engine": "v100_4worker_pool_orchestrator", "action": act, "audits": audits}
        elif act == "verify_receipt":
            ok, reason = verify_pool_receipt(p.get("receipt", {}))
            out = {"ok": bool(ok), "engine": "v100_4worker_pool_orchestrator", "action": act, "verified": ok, "reason": reason}
        else:
            out = {"ok": False, "engine": "v100_4worker_pool_orchestrator", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "v100_4worker_pool_orchestrator", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
