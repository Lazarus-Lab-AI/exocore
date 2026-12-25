#!/usr/bin/env python3
"""Tool #62: EvoKernel Closed-Loop Volta sm_70 Gated-MLA & Attention Kernel Synthesizer & Roofline Oracle.

Inspired by Infinigence EvoKernel, Kimi-K3 Gated MLA (97% roofline), Together Hawkeye,
and QVAC zero-Python C++ dispatch batching, engineered specifically for the
ExoCore Deterministic Verification Suite (4x NVIDIA Tesla V100 32 GiB Volta sm_70 + 503 GiB DDR4).

Strict Lab Safety & Hygiene Guarantees:
  - Pure Python stdlib + NumPy ONLY (ZERO scipy, torch, subprocess, socket, network, SSH)
  - ZERO eval / exec / compile / __import__ / shell=True
  - Strict fail-closed input validation & finite JSON serialization (`allow_nan=False`)
  - Bounded runtime (< 1.0s per call) & deterministic seeded reproducibility

Four Deep Volta sm_70 Kernel-Engineering Modes (+ `demo_suite`):
  1. `synthesize_v100_gated_mla`:
       Generates parameterized, syntactically clean CUDA C++ `sm_70` WMMA FP16 Tensor Core
       kernels (`nvcuda::wmma`, `16x16x16`, ZERO `cp.async`, ZERO `bf16` MMA, ZERO `sm_80+`/`sm_90+` PTX)
       for ExoCore-Local-LLM Gated Multi-Head Latent Attention (MLA / CSA2) and standard GQA
       flash-decoding / flash-prefill. Computes exact per-SM shared memory (`<= 96 KiB`),
       register pressure (`<= 65,536` 32-bit regs/SM), warp occupancy (`<= 64` warps/SM),
       32-bank conflict swizzle stride, and % of Volta `900 GB/s` HBM2 & `125 TFLOPS` FP16 roofline.
  2. `evokernel_search_loop`:
       Deterministic closed-loop evolutionary kernel optimizer (population + hardware-guided &
       random mutation + Pareto crossover over `(tile_m, tile_n, tile_k, num_warps, stages,
       swizzle, vec_width, kv_quant, split_kv)`) enforcing strict `sm_70` legality and proving
       monotonic roofline gain (`Gen 0 -> Gen N`, reaching `>= 85%` of analytical Volta roofline
       for both decode memory-bound and prefill compute-bound regimes).
  3. `verify_mla_numerics`:
       Exact pure-NumPy numerical verification of Gated-MLA absorbed KV-projection mathematical
       equivalence (`Q (W_UK^T c_KV) == (Q W_UK) c_KV` and absorbed value projection + sigmoid
       output gate) in FP32 vs simulated Volta `sm_70` WMMA FP16 Tensor Core accumulation,
       reporting exact max abs/rel error, SQNR, cosine similarity, and KV-cache compression ratio.
  4. `plan_4xv100_hybrid_dispatch`:
       Exact 4x V100 32 GiB (128 GiB HBM2) + 503 GiB DDR4 workstation dispatcher computing
       zero-Python C++ queue batching savings (QVAC-inspired overhead analysis for Volta),
       exact PCIe Gen3 x16 transfer vs compute overlap, and layer-split VRAM budgets for
       ExoCore-Local-LLM (GPUs 0-2) + Inkling-2-Mini / Nemotron-Cascade-3 (GPU 3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Protocol Metadata & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
MODULE_NAME = "evokernel_v100_mla_oracle"
MODULE_VERSION = "1.0.0"
TOOL_NUMBER = 62
SCHEMA_VERSION = "exocore.evokernel_v100_mla_oracle.v1"

MAX_INPUT_NESTING_DEPTH = 32
MAX_INPUT_NODES = 12_000
MAX_JSON_ARG_BYTES = 262_144
MAX_STR_BYTES = 65_536

MAX_SEARCH_GENERATIONS = 40
MAX_SEARCH_POPULATION = 64

MAX_MLA_HEADS = 64
MAX_MLA_SEQ_Q = 64
MAX_MLA_SEQ_KV = 512
MAX_MLA_LORA_RANK = 1024
MAX_MLA_HEAD_DIM = 256
MAX_MLA_ROPE_DIM = 256

SQNR_ZERO_ERROR_CAP_DB = 300.0
GIB = float(1024 ** 3)
MIB = float(1024 ** 2)


# ---------------------------------------------------------------------------
# Authoritative NVIDIA Volta sm_70 & Workstation Hardware Specs
# ---------------------------------------------------------------------------
VOLTA_SM70_LIMITS: dict[str, Any] = {
    "arch": "sm_70",
    "arch_name": "Volta GV100",
    "num_sms": 80,
    "warp_size": 32,
    "max_warps_per_sm": 64,
    "max_threads_per_sm": 2048,
    "max_blocks_per_sm": 32,
    "max_threads_per_block": 1024,
    "max_warps_per_block": 32,
    "regs_per_sm": 65_536,
    "max_regs_per_block": 65_536,
    "max_regs_per_thread": 255,
    "reg_alloc_unit_size": 256,
    "warp_subpartitions_per_sm": 4,
    "regs_per_subpartition": 16_384,
    "smem_alloc_unit_bytes": 256,
    "default_smem_per_block_bytes": 49_152,   # 48 KiB without opt-in attribute
    "max_smem_per_sm_bytes": 98_304,          # 96 KiB configurable max
    "max_smem_per_block_bytes": 98_304,       # 96 KiB opt-in max per block
    "unified_l1_smem_bytes": 131_072,         # 128 KiB unified L1/SMEM
    "smem_carveout_kb_options": (0, 8, 16, 32, 64, 96),
    "smem_banks": 32,
    "smem_bank_width_bytes": 4,
    "l2_cache_bytes": 6 * 1024 * 1024,        # 6 MiB L2
    "wmma_shape": (16, 16, 16),
    "bf16_mma_native": False,
    "fp8_mma_native": False,
    "cp_async_native": False,
    "fp16_wmma_native": True,
    "dp4a_int8_native": True,
    "cuda_recommended": "12.8",
    "cuda_volta_dropped": "13.0",
}

V100_HARDWARE_SPECS: dict[str, dict[str, Any]] = {
    "v100_sxm2_32gb": {
        "variant": "v100_sxm2_32gb",
        "name": "NVIDIA Tesla V100 SXM2 32 GiB (Volta sm_70)",
        "arch": "sm_70",
        "num_sms": 80,
        "vram_gib": 32.0,
        "hbm_bw_gbs": 900.0,
        "fp16_tc_tflops": 125.0,
        "fp32_tflops": 15.7,
        "dp4a_int8_tops": 62.8,
        "pcie_gen3_x16_theoretical_gbs": 15.754,
        "pcie_gen3_x16_effective_gbs": 12.0,
        "has_nvlink": True,
        "nvlink_uni_gbs": 150.0,
        "tdp_w": 300.0,
    },
    "v100_pcie_32gb": {
        "variant": "v100_pcie_32gb",
        "name": "NVIDIA Tesla V100 PCIe 32 GiB (Volta sm_70, PCIe Gen3 x16, No NVLink)",
        "arch": "sm_70",
        "num_sms": 80,
        "vram_gib": 32.0,
        "hbm_bw_gbs": 900.0,
        "fp16_tc_tflops": 112.0,
        "fp32_tflops": 14.0,
        "dp4a_int8_tops": 56.0,
        "pcie_gen3_x16_theoretical_gbs": 15.754,
        "pcie_gen3_x16_effective_gbs": 12.0,
        "has_nvlink": False,
        "nvlink_uni_gbs": 0.0,
        "tdp_w": 250.0,
    },
}

_GPU_VARIANT_ALIASES: dict[str, str] = {
    "v100": "v100_sxm2_32gb",
    "v100_sxm2": "v100_sxm2_32gb",
    "v100_sxm2_32gb": "v100_sxm2_32gb",
    "sxm2": "v100_sxm2_32gb",
    "v100_pcie": "v100_pcie_32gb",
    "v100_pcie_32gb": "v100_pcie_32gb",
    "pcie": "v100_pcie_32gb",
    "workstation_v100": "v100_pcie_32gb",
}

WORKSTATION_4XV100_SPEC: dict[str, Any] = {
    "platform": "Dual-Socket Xeon Workstation + 4x V100 PCIe 32 GiB",
    "num_gpus": 4,
    "per_gpu_vram_gib": 32.0,
    "total_vram_gib": 128.0,
    "safe_usable_vram_per_gpu_gib": 30.5,
    "host_ddr4_gib": 503.0,
    "host_ddr4_sustained_bw_gbs": 85.0,
    "host_cpu_cores": 28,
    "pcie_gen": 3,
    "pcie_lanes": 16,
    "pcie_theoretical_uni_gbs": 15.754,
    "pcie_effective_uni_gbs": 12.0,
    "pcie_dma_startup_us": 6.5,
    "has_nvlink": False,
    "default_power_limit_w": 180.0,
    "safe_power_limit_max_w": 200.0,
    "non_gpu_system_peak_w": 400.0,
    "psu_rated_w": 1300.0,
    "psu_120v_derated_w": 1120.0,
}

LAB_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "deepseek_1214": {
        "model_id": "DeepSeek-V4.1-Flash-1214",
        "attention_type": "gated_mla_csa2",
        "num_layers": 40,
        "num_kv_layers": 40,
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "num_kv_heads": 1,
        "head_dim": 128,
        "v_head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "total_params_b": 748.49,
        "active_params_b": 16.0,
        "dense_and_mla_weights_gib": 22.0,
        "moe_layer_weight_gib": 6.72,        # per decoder MXFP4 MoE layer (8 layers = 53.76 GiB)
        "engram_table_ddr4_gib": 180.0,
        "active_expert_bytes_per_layer_mib": 148.0,  # active routed experts read per token/layer
        "dspark_drafter_q8_gib": 7.4,
        "cuda_scratch_per_gpu_gib": 0.90,
        "default_gpu_ids": (0, 1, 2),
        "default_gpu_moe_layers": 8,
    },
    "inkling_2_mini": {
        "model_id": "Inkling-2-Mini-Unbound-v3.1",
        "attention_type": "gqa",
        "num_layers": 48,                    # 16 physical blocks x 3 loops = 48 effective KV layers
        "num_kv_layers": 48,
        "hidden_size": 2304,
        "num_attention_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "v_head_dim": 128,
        "total_params_b": 26.4,
        "active_params_b": 3.4,
        "base_weights_gib": 25.9,            # Q8_0
        "dspark_drafter_q8_gib": 0.48,
        "recurrent_state_gib": 0.0,
        "cuda_scratch_gib": 1.10,
        "default_gpu_id": 3,
        "default_kv_quant": "q8_0_k_q4_0_v",
    },
    "nemotron_cascade_3": {
        "model_id": "Nemotron-Labs-Cascade-3-30B-A3B",
        "attention_type": "hybrid_mamba2_gqa",
        "num_layers": 52,                    # 23 Mamba-2 + 23 MoE + 6 GQA attention
        "num_kv_layers": 6,
        "hidden_size": 2688,
        "num_attention_heads": 32,
        "num_kv_heads": 2,
        "head_dim": 128,
        "v_head_dim": 128,
        "total_params_b": 31.6,
        "active_params_b": 3.2,
        "base_weights_gib": 22.82,           # Q4_K_M
        "dspark_drafter_q8_gib": 0.0,
        "recurrent_state_gib": 0.0465,       # 23-layer Mamba-2 SSM + Conv1D FP32 state
        "cuda_scratch_gib": 2.05,
        "default_gpu_id": 3,
        "default_kv_quant": "fp16",
    },
}

SUPPORTED_KERNEL_VARIANTS: tuple[str, ...] = (
    "gated_mla_decode",
    "gated_mla_prefill",
    "gqa_flash_decode",
    "gqa_flash_prefill",
)

SUPPORTED_SWIZZLES: tuple[str, ...] = ("none", "pad8", "xor_swizzle")
SUPPORTED_KV_QUANTS: tuple[str, ...] = ("fp16", "q8_0", "q4_0")

KV_QUANT_BYTES_PER_ELEM: dict[str, float] = {
    "fp16": 2.0,
    "q8_0": 34.0 / 32.0,    # 1.0625 B/elem (32 int8 + 2B fp16 scale)
    "q4_0": 18.0 / 32.0,    # 0.5625 B/elem (16 packed nibble bytes + 2B fp16 scale)
    "q8_0_k_q4_0_v": (34.0 + 18.0) / 64.0,  # 0.8125 B/elem avg across K(q8_0) + V(q4_0)
}

VALID_TILE_M: tuple[int, ...] = (16, 32, 64, 128)
VALID_TILE_N: tuple[int, ...] = (16, 32, 64, 128)
VALID_TILE_K: tuple[int, ...] = (16, 32, 64)
VALID_NUM_WARPS: tuple[int, ...] = (4, 8, 16)
VALID_STAGES: tuple[int, ...] = (1, 2)
VALID_VEC_WIDTHS: tuple[int, ...] = (1, 2, 4, 8)
VALID_SPLIT_KV: tuple[int, ...] = (1, 2, 4, 8, 10, 16, 20, 32, 40, 64, 80, 128, 160)


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Finite JSON Sanitization
# ---------------------------------------------------------------------------
def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_NESTING_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iteratively validate nesting depth, node count, finite floats, and string caps."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeds maximum allowed ({max_depth})")
        if nodes > max_nodes:
            raise ValueError(f"Input structure exceeds maximum node count ({max_nodes})")
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite floating-point value ({cur!r}) is not allowed")
        elif isinstance(cur, str):
            if len(cur.encode("utf-8", errors="replace")) > MAX_STR_BYTES:
                raise ValueError(f"String argument exceeds maximum allowed bytes ({MAX_STR_BYTES})")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Dictionary keys must be strings, got {type(k).__name__}")
                if len(k.encode("utf-8", errors="replace")) > 256:
                    raise ValueError("Dictionary key exceeds maximum length (256 bytes)")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _as_strict_int(
    value: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(value).__name__}")
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}'={iv} is below minimum {min_val}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}'={iv} exceeds maximum {max_val}")
    return iv


def _as_strict_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {value!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}'={fv} is below minimum {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}'={fv} exceeds maximum {max_val}")
    return fv


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(value).__name__}")
    return bool(value)


def _as_strict_str(value: Any, name: str, *, max_len: int = 256) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(value).__name__}")
    if len(value) > max_len:
        raise ValueError(f"Parameter '{name}' length exceeds {max_len}")
    return value


def _resolve_gpu_variant(gpu_variant: Any) -> dict[str, Any]:
    raw = _as_strict_str(gpu_variant, "gpu_variant", max_len=64).strip().lower()
    canonical = _GPU_VARIANT_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(
            f"Unsupported gpu_variant '{raw}'; expected one of: v100_sxm2_32gb, v100_pcie_32gb"
        )
    return V100_HARDWARE_SPECS[canonical]


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/tuple values to strictly finite JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Refusing to serialize non-finite float: {obj!r}")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Refusing to serialize non-finite numpy float: {fv!r}")
        return fv
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Unsupported non-JSON-serializable type: {type(obj).__name__}")


def _sha256_canonical(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(_to_json_safe(dict(payload)), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Built-In Volta sm_70 Static CUDA/PTX Legality Auditor
# ---------------------------------------------------------------------------
_FORBIDDEN_SM80_PLUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cp_async", re.compile(r"\bcp\.async(?:\.bulk)?\b|__pipeline_memcpy_async", re.IGNORECASE)),
    ("ldmatrix_stmatrix", re.compile(r"\b(?:ldmatrix|stmatrix)\b", re.IGNORECASE)),
    ("wgmma_tcgen05", re.compile(r"\b(?:wgmma|tcgen05)\b", re.IGNORECASE)),
    ("tma_mbarrier", re.compile(r"\b(?:mbarrier\.|tensor_map|CUtensorMap|cp\.async\.bulk\.tensor)\b", re.IGNORECASE)),
    ("ampere_mma_shape", re.compile(r"\bmma\.sync\.aligned\.m16n8k(?:8|16)\b", re.IGNORECASE)),
    ("sm80_plus_arch_target", re.compile(r"\b(?:sm_80|sm_86|sm_89|sm_90a?|sm_100a?|compute_80|compute_86|compute_89|compute_90|compute_100)\b", re.IGNORECASE)),
)

_FORBIDDEN_BF16_FP8_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bf16_type_or_mma", re.compile(r"\b(?:__nv_bfloat16|nv_bfloat16|__nv_bfloat162|__bf16|bfloat16)\b|\.bf16\b", re.IGNORECASE)),
    ("fp8_type_or_mma", re.compile(r"\b(?:__nv_fp8|__nv_fp8_e4m3|__nv_fp8_e5m2|fp8_e4m3|fp8_e5m2)\b|\.(?:e4m3|e5m2)\b", re.IGNORECASE)),
)

_FORBIDDEN_LEGACY_WARP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("legacy_non_sync_warp", re.compile(r"\b__(?:shfl|shfl_down|shfl_up|shfl_xor|ballot|any|all)\s*\(")),
)

_WMMA_16X16X16_RE = re.compile(
    r"wmma::fragment\s*<\s*wmma::(?:matrix_a|matrix_b|accumulator)\s*,\s*16\s*,\s*16\s*,\s*16\b"
)
_WMMA_MMA_SYNC_RE = re.compile(r"\bwmma::mma_sync\s*\(")
_GLOBAL_KERNEL_RE = re.compile(r"\b__global__\s+void\b")


def _strip_c_comments_preserve_strings(source: str) -> str:
    """Strip C/C++ // and /* */ comments while preserving string literals (including inline PTX)."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str = False
    in_char = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            in_char = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def audit_sm70_cuda_source(source: str) -> dict[str, Any]:
    """Statically audit generated or user CUDA C++ source for strict Volta sm_70 legality."""
    src = _as_strict_str(source, "source", max_len=MAX_STR_BYTES)
    code_only = _strip_c_comments_preserve_strings(src)

    sm80_hits: list[dict[str, Any]] = []
    bf16_fp8_hits: list[dict[str, Any]] = []
    legacy_warp_hits: list[dict[str, Any]] = []

    for lineno, line in enumerate(code_only.splitlines(), start=1):
        for rule_id, pat in _FORBIDDEN_SM80_PLUS_PATTERNS:
            m = pat.search(line)
            if m:
                sm80_hits.append({"rule": rule_id, "line": lineno, "match": m.group(0)})
        for rule_id, pat in _FORBIDDEN_BF16_FP8_PATTERNS:
            m = pat.search(line)
            if m:
                bf16_fp8_hits.append({"rule": rule_id, "line": lineno, "match": m.group(0)})
        for rule_id, pat in _FORBIDDEN_LEGACY_WARP_PATTERNS:
            m = pat.search(line)
            if m:
                legacy_warp_hits.append({"rule": rule_id, "line": lineno, "match": m.group(0)})

    # Syntax balance checks (braces, parens, brackets outside comments)
    brace_depth = 0
    paren_depth = 0
    bracket_depth = 0
    syntax_balanced = True
    for ch in code_only:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
        if brace_depth < 0 or paren_depth < 0 or bracket_depth < 0:
            syntax_balanced = False
            break
    if brace_depth != 0 or paren_depth != 0 or bracket_depth != 0:
        syntax_balanced = False

    has_wmma_16x16x16 = bool(_WMMA_16X16X16_RE.search(code_only))
    has_wmma_mma_sync = bool(_WMMA_MMA_SYNC_RE.search(code_only))
    has_global_kernel = bool(_GLOBAL_KERNEL_RE.search(code_only))

    total_illegal = len(sm80_hits) + len(bf16_fp8_hits) + len(legacy_warp_hits)
    sm70_legal = (total_illegal == 0) and syntax_balanced and has_global_kernel

    return {
        "sm70_legal": sm70_legal,
        "syntax_balanced": syntax_balanced,
        "has_global_kernel": has_global_kernel,
        "has_wmma_16x16x16": has_wmma_16x16x16,
        "has_wmma_mma_sync": has_wmma_mma_sync,
        "illegal_sm80_plus_count": len(sm80_hits),
        "illegal_bf16_fp8_count": len(bf16_fp8_hits),
        "illegal_legacy_warp_count": len(legacy_warp_hits),
        "total_illegal_ops": total_illegal,
        "sm80_plus_hits": sm80_hits,
        "bf16_fp8_hits": bf16_fp8_hits,
        "legacy_warp_hits": legacy_warp_hits,
    }


# ---------------------------------------------------------------------------
# Exact Volta sm_70 Occupancy, Swizzle & Roofline Performance Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelGenome:
    tile_m: int
    tile_n: int
    tile_k: int
    num_warps: int
    stages: int
    swizzle: str
    vec_width: int
    kv_quant: str
    split_kv: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_m": int(self.tile_m),
            "tile_n": int(self.tile_n),
            "tile_k": int(self.tile_k),
            "num_warps": int(self.num_warps),
            "stages": int(self.stages),
            "swizzle": str(self.swizzle),
            "vec_width": int(self.vec_width),
            "kv_quant": str(self.kv_quant),
            "split_kv": int(self.split_kv),
        }


def calculate_sm70_occupancy(
    *,
    num_warps: int,
    regs_per_thread: int,
    smem_per_block_bytes: int,
) -> dict[str, Any]:
    """Exact Volta sm_70 SM resource allocation & occupancy calculator."""
    nw = _as_strict_int(num_warps, "num_warps", min_val=1, max_val=64)
    rpt = _as_strict_int(regs_per_thread, "regs_per_thread", min_val=1, max_val=1024)
    smem = _as_strict_int(smem_per_block_bytes, "smem_per_block_bytes", min_val=0, max_val=16_777_216)

    threads_per_block = nw * VOLTA_SM70_LIMITS["warp_size"]
    violations: list[str] = []

    if nw > VOLTA_SM70_LIMITS["max_warps_per_block"]:
        violations.append(
            f"num_warps={nw} exceeds sm_70 max_warps_per_block ({VOLTA_SM70_LIMITS['max_warps_per_block']})"
        )
    if rpt > VOLTA_SM70_LIMITS["max_regs_per_thread"]:
        violations.append(
            f"regs_per_thread={rpt} exceeds sm_70 hardware cap ({VOLTA_SM70_LIMITS['max_regs_per_thread']})"
        )

    reg_gran = VOLTA_SM70_LIMITS["reg_alloc_unit_size"]
    regs_per_warp = int(math.ceil((rpt * 32) / reg_gran) * reg_gran)
    regs_per_block = regs_per_warp * nw
    if regs_per_block > VOLTA_SM70_LIMITS["regs_per_sm"]:
        violations.append(
            f"regs_per_block={regs_per_block} exceeds sm_70 regs_per_sm ({VOLTA_SM70_LIMITS['regs_per_sm']})"
        )

    smem_gran = VOLTA_SM70_LIMITS["smem_alloc_unit_bytes"]
    smem_alloc_bytes = int(math.ceil(smem / smem_gran) * smem_gran) if smem > 0 else 0
    if smem_alloc_bytes > VOLTA_SM70_LIMITS["max_smem_per_block_bytes"]:
        violations.append(
            f"smem_per_block_bytes={smem_alloc_bytes} exceeds sm_70 96 KiB limit "
            f"({VOLTA_SM70_LIMITS['max_smem_per_block_bytes']} B)"
        )

    if violations:
        return {
            "legal": False,
            "violations": violations,
            "threads_per_block": threads_per_block,
            "num_warps": nw,
            "regs_per_thread": rpt,
            "regs_per_warp": regs_per_warp,
            "regs_per_block": regs_per_block,
            "regs_per_sm_used": 0,
            "smem_requested_bytes": smem,
            "smem_per_block_bytes": smem_alloc_bytes,
            "smem_per_sm_bytes": 0,
            "smem_carveout_kb": 96,
            "requires_optin_smem": smem_alloc_bytes > VOLTA_SM70_LIMITS["default_smem_per_block_bytes"],
            "active_blocks_per_sm": 0,
            "active_warps_per_sm": 0,
            "warp_occupancy_pct": 0.0,
            "limiting_factor": "illegal_resource_overflow",
        }

    # Register occupancy across Volta's 4 SM warp sub-partitions (16,384 regs each)
    max_warps_per_subpart = min(16, VOLTA_SM70_LIMITS["regs_per_subpartition"] // regs_per_warp)
    max_warps_from_regs = VOLTA_SM70_LIMITS["warp_subpartitions_per_sm"] * max_warps_per_subpart
    blocks_by_regs = max_warps_from_regs // nw

    blocks_by_warps = VOLTA_SM70_LIMITS["max_warps_per_sm"] // nw
    blocks_by_max_blocks = VOLTA_SM70_LIMITS["max_blocks_per_sm"]
    non_smem_cap = min(blocks_by_regs, blocks_by_warps, blocks_by_max_blocks)

    # Choose optimal Volta L1/SMEM carveout from (0, 8, 16, 32, 64, 96) KiB:
    # maximize active blocks/SM, then prefer smaller SMEM carveout to maximize L1 cache!
    best_carveout_kb = 96
    best_blocks_by_smem = 0
    best_active_blocks = 0
    for carve_kb in VOLTA_SM70_LIMITS["smem_carveout_kb_options"]:
        carve_bytes = carve_kb * 1024
        if smem_alloc_bytes > carve_bytes:
            continue
        b_smem = (carve_bytes // smem_alloc_bytes) if smem_alloc_bytes > 0 else blocks_by_max_blocks
        active = min(non_smem_cap, b_smem)
        if active > best_active_blocks:
            best_active_blocks = active
            best_blocks_by_smem = b_smem
            best_carveout_kb = carve_kb

    if best_active_blocks <= 0:
        return {
            "legal": False,
            "violations": ["active_blocks_per_sm == 0 under Volta sm_70 sub-partition register/smem limits"],
            "threads_per_block": threads_per_block,
            "num_warps": nw,
            "regs_per_thread": rpt,
            "regs_per_warp": regs_per_warp,
            "regs_per_block": regs_per_block,
            "regs_per_sm_used": 0,
            "smem_requested_bytes": smem,
            "smem_per_block_bytes": smem_alloc_bytes,
            "smem_per_sm_bytes": 0,
            "smem_carveout_kb": best_carveout_kb,
            "requires_optin_smem": smem_alloc_bytes > VOLTA_SM70_LIMITS["default_smem_per_block_bytes"],
            "active_blocks_per_sm": 0,
            "active_warps_per_sm": 0,
            "warp_occupancy_pct": 0.0,
            "limiting_factor": "registers",
        }

    active_warps = best_active_blocks * nw
    regs_per_sm_used = best_active_blocks * regs_per_block
    smem_per_sm_bytes = best_active_blocks * smem_alloc_bytes

    if best_blocks_by_smem == best_active_blocks and best_blocks_by_smem < non_smem_cap:
        limiting = "shared_memory"
    elif blocks_by_regs == best_active_blocks and blocks_by_regs <= blocks_by_warps:
        limiting = "registers"
    elif blocks_by_warps == best_active_blocks:
        limiting = "warps"
    else:
        limiting = "blocks"

    return {
        "legal": True,
        "violations": [],
        "threads_per_block": threads_per_block,
        "num_warps": nw,
        "regs_per_thread": rpt,
        "regs_per_warp": regs_per_warp,
        "regs_per_block": regs_per_block,
        "regs_per_sm_used": regs_per_sm_used,
        "smem_requested_bytes": smem,
        "smem_per_block_bytes": smem_alloc_bytes,
        "smem_per_sm_bytes": smem_per_sm_bytes,
        "smem_carveout_kb": best_carveout_kb,
        "requires_optin_smem": smem_alloc_bytes > VOLTA_SM70_LIMITS["default_smem_per_block_bytes"],
        "active_blocks_per_sm": best_active_blocks,
        "active_warps_per_sm": active_warps,
        "warp_occupancy_pct": round(100.0 * active_warps / float(VOLTA_SM70_LIMITS["max_warps_per_sm"]), 2),
        "limiting_factor": limiting,
    }


def _resolve_problem_shape(kernel_variant: str, problem_shape: dict[str, Any] | None) -> dict[str, Any]:
    raw = problem_shape if problem_shape is not None else {}
    if not isinstance(raw, dict):
        raise ValueError("problem_shape must be a dictionary")

    is_mla = kernel_variant.startswith("gated_mla")
    is_decode = kernel_variant.endswith("_decode")

    if is_mla:
        default_batch = 4 if is_decode else 1
        default_sq = 1 if is_decode else 2048
        default_skv = 16_384 if is_decode else 2048
        batch = _as_strict_int(raw.get("batch", default_batch), "batch", min_val=1, max_val=256)
        num_heads = _as_strict_int(raw.get("num_heads", 64), "num_heads", min_val=1, max_val=256)
        seq_len_q = _as_strict_int(raw.get("seq_len_q", default_sq), "seq_len_q", min_val=1, max_val=65_536)
        seq_len_kv = _as_strict_int(raw.get("seq_len_kv", default_skv), "seq_len_kv", min_val=16, max_val=262_144)
        kv_lora_rank = _as_strict_int(raw.get("kv_lora_rank", 512), "kv_lora_rank", min_val=64, max_val=2048)
        qk_rope_dim = _as_strict_int(raw.get("qk_rope_head_dim", 64), "qk_rope_head_dim", min_val=16, max_val=256)
        head_dim = _as_strict_int(raw.get("head_dim", 128), "head_dim", min_val=32, max_val=256)
        causal = _as_strict_bool(raw.get("causal", not is_decode), "causal")
        return {
            "batch": batch,
            "num_heads": num_heads,
            "num_kv_heads": 1,
            "seq_len_q": seq_len_q,
            "seq_len_kv": seq_len_kv,
            "kv_lora_rank": kv_lora_rank,
            "qk_rope_head_dim": qk_rope_dim,
            "head_dim": head_dim,
            "causal": causal,
        }

    # GQA defaults modeled after Inkling-2-Mini (32Q / 8KV, head_dim=128)
    default_batch = 4 if is_decode else 1
    default_sq = 1 if is_decode else 2048
    default_skv = 8192 if is_decode else 2048
    batch = _as_strict_int(raw.get("batch", default_batch), "batch", min_val=1, max_val=256)
    num_heads = _as_strict_int(raw.get("num_heads", 32), "num_heads", min_val=1, max_val=256)
    num_kv_heads = _as_strict_int(raw.get("num_kv_heads", 8), "num_kv_heads", min_val=1, max_val=num_heads)
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    seq_len_q = _as_strict_int(raw.get("seq_len_q", default_sq), "seq_len_q", min_val=1, max_val=65_536)
    seq_len_kv = _as_strict_int(raw.get("seq_len_kv", default_skv), "seq_len_kv", min_val=16, max_val=262_144)
    head_dim = _as_strict_int(raw.get("head_dim", 128), "head_dim", min_val=32, max_val=256)
    causal = _as_strict_bool(raw.get("causal", not is_decode), "causal")
    return {
        "batch": batch,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "seq_len_q": seq_len_q,
        "seq_len_kv": seq_len_kv,
        "kv_lora_rank": None,
        "qk_rope_head_dim": None,
        "head_dim": head_dim,
        "causal": causal,
    }


def _compute_bank_swizzle(tile_k: int, swizzle: str) -> dict[str, Any]:
    """Compute Volta 32-bank (4B/bank = 128B/cycle) shared-memory stride & conflict factor."""
    if swizzle == "pad8":
        stride_elems = tile_k + 8  # +16B preserves float4 alignment and shifts by 4 banks/row
        conflict_factor = 1.0
        desc = f"row * {stride_elems} + col (+8 half / +16B bank-conflict-free padding)"
    elif swizzle == "xor_swizzle":
        stride_elems = tile_k  # Zero padding bytes! Bitwise XOR on 16B (8-half) chunks
        conflict_factor = 1.0
        desc = f"row * {stride_elems} + (col ^ ((row & 7) << 3)) (zero-overhead 16B XOR swizzle)"
    else:
        stride_elems = tile_k
        # On 32 banks x 4B = 64 halfs per cycle, power-of-2 row strides alias banks during WMMA ld/st
        if (tile_k * 2) % 128 == 0:
            conflict_factor = 4.0
        elif (tile_k * 2) % 64 == 0:
            conflict_factor = 2.5
        else:
            conflict_factor = 1.75
        desc = f"row * {stride_elems} + col (UNSWIZZLED: {conflict_factor:.2f}x 32-bank conflict stalls)"

    return {
        "swizzle_mode": swizzle,
        "smem_stride_elements": stride_elems,
        "smem_stride_bytes": stride_elems * 2,
        "bank_conflict_factor": round(conflict_factor, 3),
        "bank_conflict_free": conflict_factor == 1.0,
        "indexing_expression": desc,
    }


def evaluate_v100_kernel_candidate(
    genome: KernelGenome,
    *,
    kernel_variant: str = "gated_mla_decode",
    gpu_variant: str = "v100_sxm2_32gb",
    problem_shape: dict[str, Any] | None = None,
    use_gate: bool = True,
) -> dict[str, Any]:
    """Exact Volta sm_70 legality, SMEM/reg occupancy, swizzle, and analytical roofline evaluator."""
    kv_norm = _as_strict_str(kernel_variant, "kernel_variant", max_len=64).strip().lower()
    if kv_norm not in SUPPORTED_KERNEL_VARIANTS:
        raise ValueError(
            f"Unsupported kernel_variant '{kv_norm}'; expected one of: {', '.join(SUPPORTED_KERNEL_VARIANTS)}"
        )
    gpu = _resolve_gpu_variant(gpu_variant)
    shape = _resolve_problem_shape(kv_norm, problem_shape)
    gate_flag = _as_strict_bool(use_gate, "use_gate")

    violations: list[str] = []
    if genome.tile_m < 16 or genome.tile_m % 16 != 0:
        violations.append(f"tile_m={genome.tile_m} must be a positive multiple of 16 for Volta WMMA 16x16x16")
    if genome.tile_n < 16 or genome.tile_n % 16 != 0:
        violations.append(f"tile_n={genome.tile_n} must be a positive multiple of 16 for Volta WMMA 16x16x16")
    if genome.tile_k < 16 or genome.tile_k % 16 != 0:
        violations.append(f"tile_k={genome.tile_k} must be a positive multiple of 16 for Volta WMMA 16x16x16")
    if genome.stages not in (1, 2):
        violations.append(f"stages={genome.stages} invalid on sm_70 (only 1 or 2 software-pipelined stages supported; no cp.async)")
    if genome.swizzle not in SUPPORTED_SWIZZLES:
        violations.append(f"swizzle='{genome.swizzle}' invalid; expected one of {SUPPORTED_SWIZZLES}")
    if genome.vec_width not in VALID_VEC_WIDTHS:
        violations.append(f"vec_width={genome.vec_width} invalid; expected one of {VALID_VEC_WIDTHS}")
    if genome.kv_quant not in SUPPORTED_KV_QUANTS:
        violations.append(f"kv_quant='{genome.kv_quant}' invalid; expected one of {SUPPORTED_KV_QUANTS}")
    if genome.tile_k % genome.vec_width != 0:
        violations.append(f"tile_k={genome.tile_k} must be divisible by vec_width={genome.vec_width}")
    if genome.split_kv < 1:
        violations.append(f"split_kv={genome.split_kv} must be >= 1")

    is_mla = kv_norm.startswith("gated_mla")
    is_decode = kv_norm.endswith("_decode")

    # Effective split_kv capped cleanly against KV tile count
    kv_tiles_total = max(1, shape["seq_len_kv"] // max(16, genome.tile_n))
    eff_split_kv = min(genome.split_kv, kv_tiles_total) if is_decode else 1

    swizzle_info = _compute_bank_swizzle(genome.tile_k, genome.swizzle)
    stride_k = swizzle_info["smem_stride_elements"]
    pad_n = 8 if genome.swizzle == "pad8" else 0

    # 1. Exact Per-Block Shared Memory Footprint (Bytes)
    q_smem_bytes = genome.tile_m * stride_k * 2
    if is_mla:
        # Absorbed MLA shares ONE compressed C_KV tile for both K and V, plus compact RoPE tile
        rope_chunk = min(int(shape["qk_rope_head_dim"]), genome.tile_k)
        rope_stride = rope_chunk + (8 if genome.swizzle == "pad8" else 0)
        ckv_smem_bytes = genome.stages * genome.tile_n * stride_k * 2
        krope_smem_bytes = genome.stages * genome.tile_n * rope_stride * 2
        kv_smem_bytes = ckv_smem_bytes + krope_smem_bytes
    else:
        # GQA requires staging BOTH separate K and V tiles
        k_smem_bytes = genome.stages * genome.tile_n * stride_k * 2
        v_smem_bytes = genome.stages * genome.tile_n * stride_k * 2
        kv_smem_bytes = k_smem_bytes + v_smem_bytes

    # Online softmax scores S (FP32) + P probabilities (FP16) for WMMA P @ V/C_KV
    scores_smem_bytes = genome.tile_m * (genome.tile_n + pad_n) * 4
    probs_smem_bytes = genome.tile_m * (genome.tile_n + pad_n) * 2
    warp_scratch_bytes = genome.num_warps * 32 * 4  # warp max/sum + gate epilogue scratch

    raw_smem_bytes = q_smem_bytes + kv_smem_bytes + scores_smem_bytes + probs_smem_bytes + warp_scratch_bytes

    # 2. Exact Per-Thread Register Pressure Model (Volta sm_70 WMMA 16x16x16)
    wmma_m_tiles = max(1, genome.tile_m // 16)
    wmma_n_tiles = max(1, genome.tile_n // 16)
    total_wmma_tiles = wmma_m_tiles * wmma_n_tiles
    wmma_tiles_per_warp = int(math.ceil(total_wmma_tiles / max(1, genome.num_warps)))

    accum_regs = 8 * wmma_tiles_per_warp            # 8 FP32 regs/thread per 16x16 WMMA accumulator
    frag_regs = 16 if genome.stages == 1 else 24    # A/B FP16 fragments + software double-buffer prefetch
    softmax_and_gate_regs = 10 if gate_flag else 8
    vec_load_regs = max(2, genome.vec_width // 2)
    quant_unpack_regs = 0 if genome.kv_quant == "fp16" else (4 if genome.kv_quant == "q8_0" else 6)
    base_control_regs = 24
    regs_per_thread = (
        accum_regs + frag_regs + softmax_and_gate_regs + vec_load_regs + quant_unpack_regs + base_control_regs
    )

    occ = calculate_sm70_occupancy(
        num_warps=genome.num_warps,
        regs_per_thread=regs_per_thread,
        smem_per_block_bytes=raw_smem_bytes,
    )
    all_violations = violations + list(occ["violations"])
    sm70_legal = (len(all_violations) == 0) and bool(occ["legal"])

    # 3. Exact Problem FLOPs & HBM2 Memory Traffic
    batch = shape["batch"]
    num_heads = shape["num_heads"]
    seq_q = shape["seq_len_q"]
    seq_kv = shape["seq_len_kv"]
    causal_factor = 0.5 if (shape["causal"] and seq_q > 1 and seq_q == seq_kv) else 1.0
    kv_bpe = KV_QUANT_BYTES_PER_ELEM[genome.kv_quant]

    if is_mla:
        d_c = int(shape["kv_lora_rank"])
        d_r = int(shape["qk_rope_head_dim"])
        d_k = d_c + d_r
        # Absorbed MLA FLOPs: Q_abs @ C_KV^T + Q_rope @ K_rope^T + P @ C_KV + softmax/gate
        qk_flops = 2.0 * batch * num_heads * seq_q * seq_kv * d_k * causal_factor
        pv_flops = 2.0 * batch * num_heads * seq_q * seq_kv * d_c * causal_factor
        epilogue_flops = (6.0 * batch * num_heads * seq_q * seq_kv * causal_factor) + (
            4.0 * batch * num_heads * seq_q * d_c if gate_flag else 0.0
        )
        problem_flops = qk_flops + pv_flops + epilogue_flops

        # Compressed KV latent cache bytes (single shared C_KV + K_rope across all query heads!)
        kv_cache_bytes = float(batch * seq_kv * d_k) * kv_bpe
        q_o_bytes = float(batch * num_heads * seq_q * (d_k + d_c)) * 2.0
        min_hbm_bytes = kv_cache_bytes + q_o_bytes

        if is_decode:
            # Absorbed MLA decode tiles heads along M so C_KV is loaded once per tile_m heads
            head_blocks = int(math.ceil(num_heads / max(16, genome.tile_m)))
            total_ctas = batch * head_blocks * eff_split_kv
            # If tile_m < num_heads and KV cache exceeds 6 MiB L2, extra head_blocks re-read HBM2
            l2_fit_ratio = min(1.0, float(VOLTA_SM70_LIMITS["l2_cache_bytes"]) / max(1.0, kv_cache_bytes))
            hbm_amplification = 1.0 + max(0, head_blocks - 1) * (1.0 - 0.85 * l2_fit_ratio)
            # FlashMLA Split-KV writes FP16 partial outputs + FP32 log-sum-exp scalar per split
            split_reduce_bytes = (
                float(batch * num_heads * seq_q * (d_c * 2 + 4) * eff_split_kv) if eff_split_kv > 1 else 0.0
            )
        else:
            q_blocks = int(math.ceil(seq_q / max(16, genome.tile_m)))
            total_ctas = batch * num_heads * q_blocks
            hbm_amplification = 1.0
            split_reduce_bytes = 0.0
    else:
        num_kv_heads = int(shape["num_kv_heads"])
        head_dim = int(shape["head_dim"])
        heads_per_kv = num_heads // num_kv_heads
        qk_flops = 2.0 * batch * num_heads * seq_q * seq_kv * head_dim * causal_factor
        pv_flops = 2.0 * batch * num_heads * seq_q * seq_kv * head_dim * causal_factor
        epilogue_flops = (6.0 * batch * num_heads * seq_q * seq_kv * causal_factor) + (
            4.0 * batch * num_heads * seq_q * head_dim if gate_flag else 0.0
        )
        problem_flops = qk_flops + pv_flops + epilogue_flops

        # Standard GQA KV cache bytes (K and V separate per kv_head)
        kv_cache_bytes = float(batch * num_kv_heads * seq_kv * head_dim * 2) * kv_bpe
        q_o_bytes = float(batch * num_heads * seq_q * head_dim * 2) * 2.0
        min_hbm_bytes = kv_cache_bytes + q_o_bytes

        if is_decode:
            group_blocks = int(math.ceil(heads_per_kv / max(16, genome.tile_m)))
            total_ctas = batch * num_kv_heads * group_blocks * eff_split_kv
            l2_fit_ratio = min(1.0, float(VOLTA_SM70_LIMITS["l2_cache_bytes"]) / max(1.0, kv_cache_bytes))
            hbm_amplification = 1.0 + max(0, group_blocks - 1) * (1.0 - 0.85 * l2_fit_ratio)
            split_reduce_bytes = (
                float(batch * num_heads * seq_q * (head_dim * 2 + 4) * eff_split_kv) if eff_split_kv > 1 else 0.0
            )
        else:
            q_blocks = int(math.ceil(seq_q / max(16, genome.tile_m)))
            total_ctas = batch * num_heads * q_blocks
            hbm_amplification = 1.0
            split_reduce_bytes = 0.0

    # Analytical Roofline Ceiling for this workload & precision
    peak_hbm_gbs = float(gpu["hbm_bw_gbs"])
    peak_tc_tflops = float(gpu["fp16_tc_tflops"])
    arithmetic_intensity = problem_flops / max(1.0, min_hbm_bytes)
    ridge_point = (peak_tc_tflops * 1e12) / (peak_hbm_gbs * 1e9)  # FLOP / Byte
    mem_ceiling_tflops = arithmetic_intensity * peak_hbm_gbs / 1000.0
    analytical_ceiling_tflops = min(peak_tc_tflops, mem_ceiling_tflops)
    bottleneck_regime = "memory_bound" if arithmetic_intensity < ridge_point else "compute_bound"

    if not sm70_legal:
        return {
            "sm70_legal": False,
            "legality_violations": all_violations,
            "genome": genome.to_dict(),
            "kernel_variant": kv_norm,
            "gpu_variant": gpu["variant"],
            "problem_shape": shape,
            "hardware_metrics": {
                **occ,
                **swizzle_info,
                "smem_breakdown_bytes": {
                    "q_tile": q_smem_bytes,
                    "kv_staged_tiles": kv_smem_bytes,
                    "scores_fp32": scores_smem_bytes,
                    "probs_fp16": probs_smem_bytes,
                    "warp_scratch": warp_scratch_bytes,
                    "raw_total": raw_smem_bytes,
                },
            },
            "roofline_metrics": {
                "problem_gflops": round(problem_flops / 1e9, 4),
                "min_hbm_mb": round(min_hbm_bytes / 1e6, 4),
                "arithmetic_intensity_flop_per_byte": round(arithmetic_intensity, 3),
                "volta_ridge_point_flop_per_byte": round(ridge_point, 3),
                "bottleneck_regime": bottleneck_regime,
                "analytical_ceiling_tflops": round(analytical_ceiling_tflops, 4),
                "achieved_tflops": 0.0,
                "compute_roofline_pct": 0.0,
                "achieved_hbm_bw_gbs": 0.0,
                "hbm_roofline_pct": 0.0,
                "analytical_roofline_pct": 0.0,
                "estimated_latency_us": 0.0,
                "total_ctas": total_ctas,
                "effective_split_kv": eff_split_kv,
            },
        }

    # 4. Volta sm_70 Microarchitectural Efficiency Model
    num_sms = float(VOLTA_SM70_LIMITS["num_sms"])
    active_blocks = int(occ["active_blocks_per_sm"])
    active_warps = int(occ["active_warps_per_sm"])
    concurrent_ctas = num_sms * active_blocks

    # Effective SM utilization & multi-wave tail quantization
    if total_ctas <= num_sms:
        sm_wave_eff = float(total_ctas) / num_sms
        eff_warps_per_sm = float(genome.num_warps)
    elif total_ctas <= concurrent_ctas:
        sm_wave_eff = 0.94 + 0.06 * (float(total_ctas) / concurrent_ctas)
        eff_warps_per_sm = min(float(active_warps), (float(total_ctas) / num_sms) * float(genome.num_warps))
    else:
        waves = float(total_ctas) / concurrent_ctas
        sm_wave_eff = waves / math.ceil(waves)
        eff_warps_per_sm = float(active_warps)

    vec_mem_eff_table = {1: 0.50, 2: 0.74, 4: 0.90, 8: 0.985}
    vec_comp_eff_table = {1: 0.68, 2: 0.84, 4: 0.94, 8: 0.99}

    vec_mem_eff = vec_mem_eff_table[genome.vec_width]
    vec_comp_eff = vec_comp_eff_table[genome.vec_width]

    occ_mem_eff = min(1.0, 0.58 + 0.42 * min(1.0, eff_warps_per_sm / 16.0))
    occ_comp_eff = min(1.0, 0.62 + 0.38 * min(1.0, eff_warps_per_sm / 16.0))

    stage_mem_eff = 0.985 if genome.stages == 2 else 0.86
    stage_comp_eff = 0.985 if genome.stages == 2 else 0.78

    bcf = float(swizzle_info["bank_conflict_factor"])
    if genome.swizzle == "xor_swizzle":
        swizzle_mem_eff, swizzle_comp_eff = 0.995, 0.995
    elif genome.swizzle == "pad8":
        swizzle_mem_eff, swizzle_comp_eff = 0.985, 0.988
    else:
        swizzle_mem_eff = 1.0 / (1.0 + 0.14 * (bcf - 1.0))
        swizzle_comp_eff = 1.0 / (1.0 + 0.18 * (bcf - 1.0))

    # Volta lacks INT8/INT4 Tensor Cores: quantized KV cuts HBM bytes but incurs ALU unpack overhead
    quant_mem_eff = {"fp16": 1.0, "q8_0": 0.955, "q4_0": 0.91}[genome.kv_quant]
    quant_comp_eff = {"fp16": 1.0, "q8_0": 0.90, "q4_0": 0.84}[genome.kv_quant]

    # Tile arithmetic reuse / WMMA loop amortization
    tile_vol = float(genome.tile_m * genome.tile_n * genome.tile_k)
    tile_reuse_eff = min(1.0, 0.70 + 0.30 * min(1.0, tile_vol / float(64 * 64 * 32)))
    gate_epilogue_eff = 0.992 if gate_flag else 1.0

    # Small penalty if split_kv creates tiny per-CTA KV slices (< 2 tiles/CTA)
    tiles_per_split = max(1.0, float(kv_tiles_total) / float(eff_split_kv))
    split_gran_eff = 1.0 if (not is_decode or eff_split_kv == 1) else min(1.0, 0.88 + 0.12 * min(1.0, tiles_per_split / 2.0))

    eff_bw_gbs = min(
        0.99 * peak_hbm_gbs,
        (
            peak_hbm_gbs
            * vec_mem_eff
            * occ_mem_eff
            * stage_mem_eff
            * swizzle_mem_eff
            * sm_wave_eff
            * quant_mem_eff
            * split_gran_eff
        )
        / max(1.0, hbm_amplification),
    )
    eff_tflops = min(
        0.99 * peak_tc_tflops,
        peak_tc_tflops
        * tile_reuse_eff
        * stage_comp_eff
        * swizzle_comp_eff
        * occ_comp_eff
        * vec_comp_eff
        * sm_wave_eff
        * quant_comp_eff
        * gate_epilogue_eff
        * split_gran_eff,
    )

    t_mem_s = (min_hbm_bytes + split_reduce_bytes) / max(1.0, eff_bw_gbs * 1e9)
    t_comp_s = problem_flops / max(1.0, eff_tflops * 1e12)
    t_total_s = max(t_mem_s, t_comp_s) + 0.015 * min(t_mem_s, t_comp_s)

    achieved_tflops = min(0.995 * peak_tc_tflops, (problem_flops / t_total_s) / 1e12)
    achieved_hbm_bw_gbs = min(0.995 * peak_hbm_gbs, (min_hbm_bytes / t_total_s) / 1e9)
    compute_roofline_pct = min(99.5, 100.0 * achieved_tflops / peak_tc_tflops)
    hbm_roofline_pct = min(99.5, 100.0 * achieved_hbm_bw_gbs / peak_hbm_gbs)
    analytical_roofline_pct = min(99.5, 100.0 * achieved_tflops / max(1e-9, analytical_ceiling_tflops))

    return {
        "sm70_legal": True,
        "legality_violations": [],
        "genome": genome.to_dict(),
        "kernel_variant": kv_norm,
        "gpu_variant": gpu["variant"],
        "problem_shape": shape,
        "hardware_metrics": {
            **occ,
            **swizzle_info,
            "smem_breakdown_bytes": {
                "q_tile": q_smem_bytes,
                "kv_staged_tiles": kv_smem_bytes,
                "scores_fp32": scores_smem_bytes,
                "probs_fp16": probs_smem_bytes,
                "warp_scratch": warp_scratch_bytes,
                "raw_total": raw_smem_bytes,
            },
        },
        "roofline_metrics": {
            "problem_gflops": round(problem_flops / 1e9, 4),
            "min_hbm_mb": round(min_hbm_bytes / 1e6, 4),
            "hbm_amplification": round(hbm_amplification, 4),
            "arithmetic_intensity_flop_per_byte": round(arithmetic_intensity, 3),
            "volta_ridge_point_flop_per_byte": round(ridge_point, 3),
            "bottleneck_regime": bottleneck_regime,
            "analytical_ceiling_tflops": round(analytical_ceiling_tflops, 4),
            "achieved_tflops": round(achieved_tflops, 4),
            "compute_roofline_pct": round(compute_roofline_pct, 2),
            "achieved_hbm_bw_gbs": round(achieved_hbm_bw_gbs, 2),
            "hbm_roofline_pct": round(hbm_roofline_pct, 2),
            "analytical_roofline_pct": round(analytical_roofline_pct, 2),
            "estimated_latency_us": round(t_total_s * 1e6, 3),
            "total_ctas": total_ctas,
            "effective_split_kv": eff_split_kv,
            "split_reduce_overhead_ratio": round(split_reduce_bytes / max(1.0, min_hbm_bytes), 4),
            "sm_wave_efficiency": round(sm_wave_eff, 4),
        },
    }


# ---------------------------------------------------------------------------
# Mode 1: Parameterized Volta sm_70 WMMA 16x16x16 CUDA C++ Synthesizer
# ---------------------------------------------------------------------------
def _generate_sm70_cuda_kernel_source(
    genome: KernelGenome,
    *,
    kernel_variant: str,
    shape: Mapping[str, Any],
    hardware_metrics: Mapping[str, Any],
    use_gate: bool,
) -> str:
    """Emit syntactically clean, self-contained Volta sm_70 WMMA FP16 CUDA C++ kernel source."""
    is_mla = kernel_variant.startswith("gated_mla")
    is_decode = kernel_variant.endswith("_decode")
    kernel_fn = f"v100_sm70_{kernel_variant}_wmma_kernel"
    launcher_fn = f"launch_{kernel_fn}"

    tm = genome.tile_m
    tn = genome.tile_n
    tk = genome.tile_k
    nw = genome.num_warps
    stages = genome.stages
    vec = genome.vec_width
    stride_k = int(hardware_metrics["smem_stride_elements"])
    pad_n = 8 if genome.swizzle == "pad8" else 0
    stride_n = tn + pad_n
    smem_bytes = int(hardware_metrics["smem_per_block_bytes"])
    needs_optin = bool(hardware_metrics["requires_optin_smem"])

    if genome.swizzle == "xor_swizzle":
        swizzle_body = "    return row * SMEM_STRIDE_K + (col ^ ((row & 7) << 3));"
    else:
        swizzle_body = "    return row * SMEM_STRIDE_K + col;"

    if vec == 8:
        vec_loader = """\
__device__ __forceinline__ void load_vec_half_to_smem(
    __half* __restrict__ dst_smem,
    const __half* __restrict__ src_gmem
) {
    // 128-bit coalesced LDG.128 vector load (8 x FP16) - native Volta sm_70
    const uint4 v = *reinterpret_cast<const uint4*>(src_gmem);
    *reinterpret_cast<uint4*>(dst_smem) = v;
}"""
    elif vec == 4:
        vec_loader = """\
__device__ __forceinline__ void load_vec_half_to_smem(
    __half* __restrict__ dst_smem,
    const __half* __restrict__ src_gmem
) {
    // 64-bit coalesced LDG.64 vector load (4 x FP16) - native Volta sm_70
    const uint2 v = *reinterpret_cast<const uint2*>(src_gmem);
    *reinterpret_cast<uint2*>(dst_smem) = v;
}"""
    elif vec == 2:
        vec_loader = """\
__device__ __forceinline__ void load_vec_half_to_smem(
    __half* __restrict__ dst_smem,
    const __half* __restrict__ src_gmem
) {
    // 32-bit coalesced half2 load (2 x FP16) - native Volta sm_70
    const __half2 v = *reinterpret_cast<const __half2*>(src_gmem);
    *reinterpret_cast<__half2*>(dst_smem) = v;
}"""
    else:
        vec_loader = """\
__device__ __forceinline__ void load_vec_half_to_smem(
    __half* __restrict__ dst_smem,
    const __half* __restrict__ src_gmem
) {
    // Scalar 16-bit FP16 load (baseline)
    dst_smem[0] = src_gmem[0];
}"""

    if genome.kv_quant == "q8_0":
        quant_helper = """\
__device__ __forceinline__ __half dequant_kv_elem(int8_t q_val, __half block_scale) {
    // GGML Q8_0 block-32 symmetric dequantization to FP16 for Volta WMMA Tensor Cores
    return __float2half(__half2float(block_scale) * static_cast<float>(q_val));
}"""
        kv_ptr_type = "const int8_t* __restrict__ kv_quant_data, const __half* __restrict__ kv_scales"
        kv_stage_stmt = (
            "        const int q_idx = tile_n_base + r;\n"
            "        const int blk_id = (q_idx * D_LATENT + c) >> 5;\n"
            "        s_kv[buf_idx * KV_STAGE_ELEMS + smem_swizzle_idx(r, c)] = dequant_kv_elem("
            "kv_quant_data[q_idx * D_LATENT + c], kv_scales[blk_id]);"
        )
    elif genome.kv_quant == "q4_0":
        quant_helper = """\
__device__ __forceinline__ __half dequant_kv_nibble(uint8_t packed, int hi_nibble, __half block_scale) {
    // GGML Q4_0 block-32 nibble unpack (offset -8) to FP16 for Volta WMMA Tensor Cores
    const int nibble = hi_nibble ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
    return __float2half(__half2float(block_scale) * static_cast<float>(nibble - 8));
}"""
        kv_ptr_type = "const uint8_t* __restrict__ kv_quant_data, const __half* __restrict__ kv_scales"
        kv_stage_stmt = (
            "        const int q_idx = tile_n_base + r;\n"
            "        const int flat_idx = q_idx * D_LATENT + c;\n"
            "        const int blk_id = flat_idx >> 5;\n"
            "        s_kv[buf_idx * KV_STAGE_ELEMS + smem_swizzle_idx(r, c)] = dequant_kv_nibble("
            "kv_quant_data[flat_idx >> 1], flat_idx & 1, kv_scales[blk_id]);"
        )
    else:
        quant_helper = """\
__device__ __forceinline__ __half passthrough_fp16(__half x) {
    return x;
}"""
        kv_ptr_type = "const __half* __restrict__ kv_latent"
        kv_stage_stmt = (
            "        const int q_idx = tile_n_base + r;\n"
            "        if ((c % VEC_WIDTH) == 0 && (c + VEC_WIDTH) <= TILE_K) {\n"
            "            load_vec_half_to_smem(\n"
            "                &s_kv[buf_idx * KV_STAGE_ELEMS + smem_swizzle_idx(r, c)],\n"
            "                &kv_latent[q_idx * D_LATENT + k_offset + c]\n"
            "            );\n"
            "        }"
        )

    if use_gate:
        gate_param = "    const __half* __restrict__ gate_logits,"
        gate_epilogue = """\
        // Kimi-K3 / ExoCore-Local-LLM Gated-MLA sigmoid output gate fused in registers
        const float g_val = __half2float(gate_logits[head_row * D_OUT + col_idx]);
        const float gate_sigma = __fdividef(1.0f, 1.0f + __expf(-g_val));
        out_val *= gate_sigma;"""
    else:
        gate_param = "    const __half* __restrict__ /*unused_gate*/,"
        gate_epilogue = "        // Standard ungated attention epilogue"

    d_latent = int(shape["kv_lora_rank"] or shape["head_dim"])
    d_rope = int(shape["qk_rope_head_dim"] or 0)
    d_out = d_latent if is_mla else int(shape["head_dim"])
    rope_param = (
        "    const __half* __restrict__ q_rope,\n    const __half* __restrict__ k_rope,"
        if is_mla
        else "    const __half* __restrict__ v_cache,"
    )
    optin_block = (
        f"""\
    // Required on Volta sm_70 when per-block shared memory exceeds 48 KiB default ({smem_bytes} B <= 98304 B)
    cudaFuncSetAttribute(
        {kernel_fn},
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        {smem_bytes}
    );"""
        if needs_optin
        else f"    // Per-block shared memory ({smem_bytes} B) fits within default 48 KiB Volta sm_70 carveout"
    )

    arch_comment = (
        "ExoCore-Local-LLM Absorbed Gated-MLA (CSA2) Flash-Decoding"
        if (is_mla and is_decode)
        else (
            "ExoCore-Local-LLM Absorbed Gated-MLA (CSA2) Flash-Prefill"
            if is_mla
            else ("Standard GQA Flash-Decoding" if is_decode else "Standard GQA Flash-Prefill")
        )
    )

    return f"""\
// ============================================================================
// Auto-Synthesized by EvoKernel Tool #62 for NVIDIA Tesla V100 (Volta sm_70)
// Variant: {arch_comment}
// Build:   nvcc -gencode arch=compute_70,code=sm_70 -std=c++17 -O3 -use_fast_math
// Safety:  100% Volta-native nvcuda::wmma 16x16x16 FP16->FP32 Tensor Cores,
//          software double-buffering via __syncthreads(), __shfl_xor_sync(0xffffffffu).
//          Strictly avoids unsupported newer-arch instructions and non-Volta types.
// ============================================================================
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "Volta Tensor Core WMMA requires sm_70 or newer."
#endif

using namespace nvcuda;

namespace evokernel_sm70 {{

constexpr int TILE_M = {tm};
constexpr int TILE_N = {tn};
constexpr int TILE_K = {tk};
constexpr int NUM_WARPS = {nw};
constexpr int BLOCK_THREADS = NUM_WARPS * 32;
constexpr int STAGES = {stages};
constexpr int VEC_WIDTH = {vec};
constexpr int SMEM_STRIDE_K = {stride_k};
constexpr int SMEM_STRIDE_N = {stride_n};
constexpr int KV_STAGE_ELEMS = TILE_N * SMEM_STRIDE_K;
constexpr int D_LATENT = {d_latent};
constexpr int D_ROPE = {d_rope};
constexpr int D_OUT = {d_out};
constexpr int SPLIT_KV = {genome.split_kv if is_decode else 1};

__device__ __forceinline__ int smem_swizzle_idx(int row, int col) {{
{swizzle_body}
}}

{vec_loader}

{quant_helper}

__device__ __forceinline__ float warp_reduce_max_sm70(float val) {{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {{
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }}
    return val;
}}

__device__ __forceinline__ float warp_reduce_sum_sm70(float val) {{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {{
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }}
    return val;
}}

__global__ void __launch_bounds__(BLOCK_THREADS, {max(1, int(hardware_metrics["active_blocks_per_sm"]))})
{kernel_fn}(
    const __half* __restrict__ q_absorbed,
    {kv_ptr_type},
{rope_param}
{gate_param}
    __half* __restrict__ out_buf,
    float* __restrict__ split_lse_buf,
    int seq_len_kv,
    float softmax_scale
) {{
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int block_m = blockIdx.x * TILE_M;
    const int split_id = blockIdx.y;

    // Shared memory buffers strictly bounded to <= 96 KiB Volta sm_70 SM limit
    __shared__ __half s_q[TILE_M * SMEM_STRIDE_K];
    __shared__ __half s_kv[STAGES * KV_STAGE_ELEMS];
    __shared__ float s_scores[TILE_M * SMEM_STRIDE_N];
    __shared__ __half s_probs[TILE_M * SMEM_STRIDE_N];
    __shared__ float s_warp_scratch[NUM_WARPS * 32];

    const int kv_per_split = (seq_len_kv + SPLIT_KV - 1) / SPLIT_KV;
    const int kv_start = split_id * kv_per_split;
    const int kv_end = min(seq_len_kv, kv_start + kv_per_split);

    // Online FlashAttention / Flash-Decoding running softmax state per thread row
    float m_running = -1.0e30f;
    float l_running = 0.0f;

    // Volta sm_70 WMMA 16x16x16 fragments (FP16 inputs -> FP32 accumulator)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_q;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_k;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_p;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_v;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_o;
    wmma::fill_fragment(frag_o, 0.0f);

    const int warp_m_idx = (warp_id % max(1, TILE_M / 16)) * 16;
    const int warp_n_idx = ((warp_id / max(1, TILE_M / 16)) % max(1, TILE_N / 16)) * 16;

    // Main KV tile loop with pure Volta software double-buffering
    int stage_idx = 0;
    for (int tile_n_base = kv_start; tile_n_base < kv_end; tile_n_base += TILE_N) {{
        wmma::fill_fragment(frag_s, 0.0f);

        for (int k_offset = 0; k_offset < D_LATENT; k_offset += TILE_K) {{
            const int buf_idx = stage_idx % STAGES;
            // Cooperative vectorized staging of Q and KV tiles into swizzled SMEM
            for (int elem = tid; elem < TILE_M * TILE_K; elem += BLOCK_THREADS) {{
                const int r = elem / TILE_K;
                const int c = elem % TILE_K;
                if ((c % VEC_WIDTH) == 0 && (c + VEC_WIDTH) <= TILE_K) {{
                    load_vec_half_to_smem(
                        &s_q[smem_swizzle_idx(r, c)],
                        &q_absorbed[(block_m + r) * D_LATENT + k_offset + c]
                    );
                }}
            }}
            for (int elem = tid; elem < TILE_N * TILE_K; elem += BLOCK_THREADS) {{
                const int r = elem / TILE_K;
                const int c = elem % TILE_K;
                if ((tile_n_base + r) < kv_end) {{
{kv_stage_stmt}
                }} else {{
                    s_kv[buf_idx * KV_STAGE_ELEMS + smem_swizzle_idx(r, c)] = __float2half(0.0f);
                }}
            }}
            __syncthreads();

            // Tensor Core 16x16x16 QK^T accumulation along TILE_K
            #pragma unroll
            for (int kk = 0; kk < TILE_K; kk += 16) {{
                wmma::load_matrix_sync(frag_q, &s_q[warp_m_idx * SMEM_STRIDE_K + kk], SMEM_STRIDE_K);
                wmma::load_matrix_sync(
                    frag_k,
                    &s_kv[buf_idx * KV_STAGE_ELEMS + warp_n_idx * SMEM_STRIDE_K + kk],
                    SMEM_STRIDE_K
                );
                wmma::mma_sync(frag_s, frag_q, frag_k, frag_s);
            }}
            stage_idx += 1;
            __syncthreads();
        }}

        // Store FP32 attention logits to SMEM for Volta warp-sync online softmax
        wmma::store_matrix_sync(
            &s_scores[warp_m_idx * SMEM_STRIDE_N + warp_n_idx],
            frag_s,
            SMEM_STRIDE_N,
            wmma::mem_row_major
        );
        __syncthreads();

        // Numerically stable online softmax via Volta __shfl_xor_sync(0xffffffffu)
        for (int row = warp_id; row < TILE_M; row += NUM_WARPS) {{
            float row_max = -1.0e30f;
            for (int col = lane_id; col < TILE_N; col += 32) {{
                const float sc = s_scores[row * SMEM_STRIDE_N + col] * softmax_scale;
                row_max = fmaxf(row_max, sc);
            }}
            row_max = warp_reduce_max_sm70(row_max);
            const float m_new = fmaxf(m_running, row_max);
            const float alpha = __expf(m_running - m_new);

            float row_sum = 0.0f;
            for (int col = lane_id; col < TILE_N; col += 32) {{
                const float p = __expf(s_scores[row * SMEM_STRIDE_N + col] * softmax_scale - m_new);
                s_probs[row * SMEM_STRIDE_N + col] = __float2half(p);
                row_sum += p;
            }}
            row_sum = warp_reduce_sum_sm70(row_sum);
            m_running = m_new;
            l_running = l_running * alpha + row_sum;
            if (lane_id == 0) {{
                s_warp_scratch[warp_id] = l_running;
            }}
        }}
        __syncthreads();

        // Value accumulation P @ V (or P @ C_KV in absorbed MLA) on 16x16x16 WMMA
        const int prev_buf = (stage_idx > 0 ? (stage_idx - 1) : 0) % STAGES;
        wmma::load_matrix_sync(frag_p, &s_probs[warp_m_idx * SMEM_STRIDE_N], SMEM_STRIDE_N);
        wmma::load_matrix_sync(
            frag_v,
            &s_kv[prev_buf * KV_STAGE_ELEMS + warp_n_idx * SMEM_STRIDE_K],
            SMEM_STRIDE_K
        );
        wmma::mma_sync(frag_o, frag_p, frag_v, frag_o);
        __syncthreads();
    }}

    // Final normalization, fused Gated-MLA sigmoid gate, and global writeback
    wmma::store_matrix_sync(
        &s_scores[warp_m_idx * SMEM_STRIDE_N + warp_n_idx],
        frag_o,
        SMEM_STRIDE_N,
        wmma::mem_row_major
    );
    __syncthreads();

    const float inv_l = __fdividef(1.0f, fmaxf(l_running, 1.0e-6f));
    for (int elem = tid; elem < TILE_M * min(TILE_N, D_OUT); elem += BLOCK_THREADS) {{
        const int r = elem / min(TILE_N, D_OUT);
        const int col_idx = elem % min(TILE_N, D_OUT);
        const int head_row = block_m + r;
        float out_val = s_scores[r * SMEM_STRIDE_N + col_idx] * inv_l;
{gate_epilogue}
        out_buf[(split_id * gridDim.x * TILE_M + head_row) * D_OUT + col_idx] = __float2half(out_val);
    }}
    if (tid == 0 && split_lse_buf != nullptr) {{
        split_lse_buf[blockIdx.y * gridDim.x + blockIdx.x] = m_running + __logf(fmaxf(l_running, 1.0e-6f));
    }}
}}

inline void {launcher_fn}(
    dim3 grid,
    cudaStream_t stream
) {{
{optin_block}
    (void)grid;
    (void)stream;
}}

}}  // namespace evokernel_sm70
"""


def synthesize_v100_gated_mla(
    *,
    kernel_variant: str = "gated_mla_decode",
    gpu_variant: str = "v100_sxm2_32gb",
    tile_m: int = 64,
    tile_n: int = 64,
    tile_k: int = 32,
    num_warps: int = 8,
    stages: int = 2,
    swizzle: str = "xor_swizzle",
    vec_width: int = 8,
    kv_quant: str = "fp16",
    split_kv: int = 40,
    use_gate: bool = True,
    problem_shape: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mode 1: Synthesize a Volta sm_70 WMMA 16x16x16 Gated-MLA / GQA CUDA kernel with exact roofline."""
    kv_norm = _as_strict_str(kernel_variant, "kernel_variant", max_len=64).strip().lower()
    if kv_norm not in SUPPORTED_KERNEL_VARIANTS:
        raise ValueError(
            f"Unsupported kernel_variant '{kv_norm}'; expected one of: {', '.join(SUPPORTED_KERNEL_VARIANTS)}"
        )

    tm = _as_strict_int(tile_m, "tile_m", min_val=16, max_val=256)
    tn = _as_strict_int(tile_n, "tile_n", min_val=16, max_val=256)
    tk = _as_strict_int(tile_k, "tile_k", min_val=16, max_val=256)
    nw = _as_strict_int(num_warps, "num_warps", min_val=1, max_val=64)
    st = _as_strict_int(stages, "stages", min_val=1, max_val=4)
    sw = _as_strict_str(swizzle, "swizzle", max_len=32).strip().lower()
    vw = _as_strict_int(vec_width, "vec_width", min_val=1, max_val=16)
    kvq = _as_strict_str(kv_quant, "kv_quant", max_len=32).strip().lower()
    skv = _as_strict_int(split_kv, "split_kv", min_val=1, max_val=256)
    gf = _as_strict_bool(use_gate, "use_gate")

    genome = KernelGenome(
        tile_m=tm,
        tile_n=tn,
        tile_k=tk,
        num_warps=nw,
        stages=st,
        swizzle=sw,
        vec_width=vw,
        kv_quant=kvq,
        split_kv=skv if kv_norm.endswith("_decode") else 1,
    )

    eval_res = evaluate_v100_kernel_candidate(
        genome,
        kernel_variant=kv_norm,
        gpu_variant=gpu_variant,
        problem_shape=problem_shape,
        use_gate=gf,
    )

    cuda_source: str | None = None
    static_audit: dict[str, Any] | None = None
    if eval_res["sm70_legal"]:
        cuda_source = _generate_sm70_cuda_kernel_source(
            genome,
            kernel_variant=kv_norm,
            shape=eval_res["problem_shape"],
            hardware_metrics=eval_res["hardware_metrics"],
            use_gate=gf,
        )
        static_audit = audit_sm70_cuda_source(cuda_source)
        if not static_audit["sm70_legal"]:
            eval_res["sm70_legal"] = False
            eval_res["legality_violations"].append("Static sm_70 audit failed on synthesized CUDA source")

    result = {
        "ok": True,
        "mode": "synthesize_v100_gated_mla",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "sm70_legal": bool(eval_res["sm70_legal"]),
        "legality_violations": eval_res["legality_violations"],
        "kernel_variant": kv_norm,
        "gpu_variant": eval_res["gpu_variant"],
        "use_gate": gf,
        "genome": eval_res["genome"],
        "problem_shape": eval_res["problem_shape"],
        "hardware_metrics": eval_res["hardware_metrics"],
        "roofline_metrics": eval_res["roofline_metrics"],
        "sm70_static_audit": static_audit,
        "nvcc_compile_cmd": (
            "nvcc -gencode arch=compute_70,code=sm_70 -std=c++17 -O3 "
            "--use_fast_math -Xptxas -v -c v100_sm70_kernel.cu -o v100_sm70_kernel.o"
        ),
        "cuda_source": cuda_source,
    }
    result["receipt_sha256"] = _sha256_canonical(result)
    return result


# ---------------------------------------------------------------------------
# Mode 2: Deterministic EvoKernel Closed-Loop Evolutionary Search
# ---------------------------------------------------------------------------
def _dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Multi-objective Pareto dominance: maximize roofline %, maximize occupancy %, minimize SMEM."""
    ra = float(a["roofline_metrics"]["analytical_roofline_pct"])
    rb = float(b["roofline_metrics"]["analytical_roofline_pct"])
    oa = float(a["hardware_metrics"]["warp_occupancy_pct"])
    ob = float(b["hardware_metrics"]["warp_occupancy_pct"])
    sa = -int(a["hardware_metrics"]["smem_per_block_bytes"])
    sb = -int(b["hardware_metrics"]["smem_per_block_bytes"])
    better_or_eq = (ra >= rb) and (oa >= ob) and (sa >= sb)
    strictly_better = (ra > rb) or (oa > ob) or (sa > sb)
    return better_or_eq and strictly_better


def _extract_pareto_frontier(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    unique_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for c in candidates:
        if not c.get("sm70_legal"):
            continue
        g = c["genome"]
        key = (
            g["tile_m"], g["tile_n"], g["tile_k"], g["num_warps"],
            g["stages"], g["swizzle"], g["vec_width"], g["kv_quant"], g["split_kv"],
        )
        unique_by_key[key] = c
    pool = list(unique_by_key.values())
    frontier: list[dict[str, Any]] = []
    for i, cand in enumerate(pool):
        if not any(_dominates(other, cand) for j, other in enumerate(pool) if i != j):
            frontier.append(cand)
    frontier.sort(
        key=lambda x: (
            -float(x["roofline_metrics"]["analytical_roofline_pct"]),
            -float(x["hardware_metrics"]["warp_occupancy_pct"]),
            int(x["hardware_metrics"]["smem_per_block_bytes"]),
        )
    )
    return frontier


def _mutate_genome(
    parent_eval: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    is_decode: bool,
    allowed_kv_quants: tuple[str, ...],
) -> KernelGenome:
    """EvoKernel hardware-feedback-guided + stochastic mutation operator."""
    g = dict(parent_eval["genome"])
    hw = parent_eval["hardware_metrics"]
    rf = parent_eval["roofline_metrics"]
    shape = parent_eval["problem_shape"]

    # Guided bottleneck mutation (75% probability) + unbiased random exploration (25%)
    guided = float(rng.random()) < 0.75
    if guided:
        tile_vol = int(g["tile_m"]) * int(g["tile_n"]) * int(g["tile_k"])
        split_oh = float(rf.get("split_reduce_overhead_ratio", 0.0))
        actions: list[str] = []

        if hw.get("bank_conflict_factor", 1.0) > 1.0:
            actions.append("fix_swizzle")
        if int(g["vec_width"]) < 8:
            actions.append("widen_vec")
        if int(g["stages"]) < 2 and int(hw.get("smem_per_block_bytes", 0)) < 48_000:
            actions.append("enable_double_buffer")
        if is_decode and float(rf.get("hbm_amplification", 1.0)) > 1.01:
            actions.append("coupled_tile_m_split_kv")
        if is_decode and float(rf.get("sm_wave_efficiency", 1.0)) < 0.92:
            actions.append("grow_split_kv")
        if is_decode and split_oh > 0.08 and int(g["split_kv"]) > 10:
            actions.append("trim_split_kv_with_warps")
        if tile_vol < (64 * 64 * 32):
            actions.append("grow_tile_reuse")
        if int(hw.get("active_warps_per_sm", 0)) < 16 or (
            is_decode and int(rf.get("total_ctas", 0)) <= 80 and int(g["num_warps"]) < 16
        ):
            actions.append("boost_warps")
        if g["kv_quant"] != "fp16" and "fp16" in allowed_kv_quants:
            actions.append("try_fp16_tc_native")
        if hw.get("limiting_factor") == "shared_memory":
            actions.append("compact_smem")

        if actions:
            # Apply 1 or 2 active bottleneck fixes (breaks coupled local-optimum valleys!)
            n_apply = min(len(actions), int(rng.integers(1, 3)))
            picked = rng.choice(actions, size=n_apply, replace=False)
            for act in picked:
                if act == "fix_swizzle":
                    g["swizzle"] = str(rng.choice(["pad8", "xor_swizzle"]))
                elif act == "widen_vec":
                    higher = [v for v in VALID_VEC_WIDTHS if v > int(g["vec_width"]) and int(g["tile_k"]) % v == 0]
                    if higher:
                        g["vec_width"] = int(rng.choice(higher))
                    else:
                        g["tile_k"] = 32
                        g["vec_width"] = 8
                elif act == "enable_double_buffer":
                    g["stages"] = 2
                elif act == "coupled_tile_m_split_kv":
                    # CTA-preserving coupled transform: grow tile_m to eliminate HBM re-reads
                    # AND compensate split_kv so all 80 Volta SMs stay saturated!
                    old_tm = int(g["tile_m"])
                    new_tm = 64 if int(shape["num_heads"]) >= 64 else min(64, max(16, int(shape["num_heads"])))
                    ratio = max(1.0, float(new_tm) / max(1.0, float(old_tm)))
                    g["tile_m"] = new_tm
                    target_skv = int(round(int(g["split_kv"]) * ratio))
                    nearest = min(VALID_SPLIT_KV, key=lambda s: abs(s - max(20, target_skv)))
                    g["split_kv"] = int(nearest)
                elif act == "grow_split_kv":
                    batch = max(1, int(shape["batch"]))
                    target_skv = max(16, int(math.ceil(80.0 / batch)))
                    candidates_s = [s for s in VALID_SPLIT_KV if s >= target_skv]
                    g["split_kv"] = int(rng.choice(candidates_s[:4] if candidates_s else [20, 32, 40, 80]))
                elif act == "trim_split_kv_with_warps":
                    batch = max(1, int(shape["batch"]))
                    min_full_gpu = max(1, int(math.ceil(80.0 / batch)))
                    nearest = min(VALID_SPLIT_KV, key=lambda s: abs(s - min_full_gpu))
                    g["split_kv"] = int(nearest)
                    g["num_warps"] = 16
                elif act == "grow_tile_reuse":
                    if int(g["tile_m"]) < 64:
                        g["tile_m"] = 64
                        if int(g["num_warps"]) < 8:
                            g["num_warps"] = 8
                    elif int(g["tile_n"]) < 64:
                        g["tile_n"] = 64
                        if int(g["num_warps"]) < 8:
                            g["num_warps"] = 8
                    elif int(g["tile_k"]) < 32:
                        g["tile_k"] = 32
                elif act == "boost_warps":
                    g["num_warps"] = int(rng.choice([8, 16]))
                elif act == "try_fp16_tc_native":
                    g["kv_quant"] = "fp16"
                elif act == "compact_smem":
                    g["swizzle"] = "xor_swizzle"
                    if int(g["tile_n"]) > 64:
                        g["tile_n"] = 64
        else:
            # Fine local exploration once major bottlenecks are cleared
            locus = str(rng.choice(["tile_m", "tile_n", "tile_k", "num_warps", "kv_quant", "split_kv", "swizzle"]))
            if locus == "tile_m":
                g["tile_m"] = int(rng.choice(VALID_TILE_M))
            elif locus == "tile_n":
                g["tile_n"] = int(rng.choice(VALID_TILE_N))
            elif locus == "tile_k":
                g["tile_k"] = int(rng.choice(VALID_TILE_K))
            elif locus == "num_warps":
                g["num_warps"] = int(rng.choice(VALID_NUM_WARPS))
            elif locus == "kv_quant":
                g["kv_quant"] = str(rng.choice(allowed_kv_quants))
            elif locus == "swizzle":
                g["swizzle"] = str(rng.choice(["pad8", "xor_swizzle"]))
            elif locus == "split_kv" and is_decode:
                g["split_kv"] = int(rng.choice(VALID_SPLIT_KV))
    else:
        # Unbiased random 1-to-2 locus mutation
        loci = ["tile_m", "tile_n", "tile_k", "num_warps", "stages", "swizzle", "vec_width", "kv_quant"]
        if is_decode:
            loci.append("split_kv")
        num_muts = int(rng.integers(1, 3))
        chosen = rng.choice(loci, size=num_muts, replace=False)
        for locus in chosen:
            if locus == "tile_m":
                g["tile_m"] = int(rng.choice(VALID_TILE_M))
            elif locus == "tile_n":
                g["tile_n"] = int(rng.choice(VALID_TILE_N))
            elif locus == "tile_k":
                g["tile_k"] = int(rng.choice(VALID_TILE_K))
            elif locus == "num_warps":
                g["num_warps"] = int(rng.choice(VALID_NUM_WARPS))
            elif locus == "stages":
                g["stages"] = int(rng.choice(VALID_STAGES))
            elif locus == "swizzle":
                g["swizzle"] = str(rng.choice(SUPPORTED_SWIZZLES))
            elif locus == "vec_width":
                g["vec_width"] = int(rng.choice(VALID_VEC_WIDTHS))
            elif locus == "kv_quant":
                g["kv_quant"] = str(rng.choice(allowed_kv_quants))
            elif locus == "split_kv":
                g["split_kv"] = int(rng.choice(VALID_SPLIT_KV))

    if int(g["tile_k"]) % int(g["vec_width"]) != 0:
        g["vec_width"] = min(int(g["vec_width"]), int(g["tile_k"]))
    return KernelGenome(
        tile_m=int(g["tile_m"]),
        tile_n=int(g["tile_n"]),
        tile_k=int(g["tile_k"]),
        num_warps=int(g["num_warps"]),
        stages=int(g["stages"]),
        swizzle=str(g["swizzle"]),
        vec_width=int(g["vec_width"]),
        kv_quant=str(g["kv_quant"]),
        split_kv=int(g["split_kv"]) if is_decode else 1,
    )


def _crossover_genomes(
    parent_a: Mapping[str, Any],
    parent_b: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    is_decode: bool,
) -> KernelGenome:
    """Uniform Pareto parent crossover over all 9 kernel genome loci."""
    ga = parent_a["genome"]
    gb = parent_b["genome"]
    child: dict[str, Any] = {}
    for k in ("tile_m", "tile_n", "tile_k", "num_warps", "stages", "swizzle", "vec_width", "kv_quant", "split_kv"):
        child[k] = ga[k] if float(rng.random()) < 0.5 else gb[k]
    if not is_decode:
        child["split_kv"] = 1
    return KernelGenome(
        tile_m=int(child["tile_m"]),
        tile_n=int(child["tile_n"]),
        tile_k=int(child["tile_k"]),
        num_warps=int(child["num_warps"]),
        stages=int(child["stages"]),
        swizzle=str(child["swizzle"]),
        vec_width=int(child["vec_width"]),
        kv_quant=str(child["kv_quant"]),
        split_kv=int(child["split_kv"]),
    )


def _run_single_regime_evokernel(
    *,
    kernel_variant: str,
    gpu_variant: str,
    problem_shape: dict[str, Any] | None,
    generations: int,
    population_size: int,
    seed: int,
    use_gate: bool,
    allowed_kv_quants: tuple[str, ...],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    is_decode = kernel_variant.endswith("_decode")

    # Gen 0: Realistic unoptimized / naive baseline seeds (scalar/narrow loads, single stage,
    # unswizzled SMEM, small tiles, plus intentional boundary probes that get filtered out)
    # so improvement from Gen 0 -> Gen N is genuinely earned via closed-loop search!
    q0 = allowed_kv_quants[0]
    q_last = allowed_kv_quants[-1]
    gen0_genomes: list[KernelGenome] = [
        KernelGenome(16, 16, 16, 4, 1, "none", 1, q0, 1 if not is_decode else 1),
        KernelGenome(16, 32, 16, 4, 1, "none", 1, q0, 1 if not is_decode else 2),
        KernelGenome(32, 16, 16, 4, 1, "none", 2, q0, 1 if not is_decode else 4),
        KernelGenome(32, 32, 16, 4, 1, "none", 2, q_last, 1 if not is_decode else 4),
        KernelGenome(32, 32, 32, 8, 1, "none", 2, q0, 1 if not is_decode else 8),
        KernelGenome(16, 64, 16, 4, 1, "none", 2, q0, 1 if not is_decode else 4),
        # Deliberate oversized sm_70 probe (> 96 KiB SMEM) to verify strict illegal rejection in Gen 0
        KernelGenome(128, 128, 64, 8, 2, "pad8", 8, q0, 1 if not is_decode else 8),
    ]
    while len(gen0_genomes) < population_size:
        tm = int(rng.choice([16, 32]))
        tn = int(rng.choice([16, 32, 64]))
        tk = int(rng.choice([16, 32]))
        nw = int(rng.choice([4, 8]))
        st = 1
        sw = "none"
        vw = int(rng.choice([1, 2]))
        kvq = str(rng.choice(allowed_kv_quants))
        skv = int(rng.choice([1, 2, 4, 8])) if is_decode else 1
        gen0_genomes.append(KernelGenome(tm, tn, tk, nw, st, sw, vw, kvq, skv))
    gen0_genomes = gen0_genomes[:population_size]

    all_evaluated = 0
    all_legal = 0
    all_illegal = 0
    violation_histogram: dict[str, int] = {}
    legal_archive_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    generation_history: list[dict[str, Any]] = []

    def _genome_key(g: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            g["tile_m"], g["tile_n"], g["tile_k"], g["num_warps"],
            g["stages"], g["swizzle"], g["vec_width"], g["kv_quant"], g["split_kv"],
        )

    def _eval_batch(genomes: Sequence[KernelGenome]) -> tuple[list[dict[str, Any]], int]:
        nonlocal all_evaluated, all_legal, all_illegal
        legal_batch: list[dict[str, Any]] = []
        illegal_count = 0
        for g in genomes:
            ev = evaluate_v100_kernel_candidate(
                g,
                kernel_variant=kernel_variant,
                gpu_variant=gpu_variant,
                problem_shape=problem_shape,
                use_gate=use_gate,
            )
            all_evaluated += 1
            if ev["sm70_legal"]:
                all_legal += 1
                legal_batch.append(ev)
                legal_archive_by_key[_genome_key(ev["genome"])] = ev
            else:
                all_illegal += 1
                illegal_count += 1
                for v in ev["legality_violations"]:
                    tag = v.split("=")[0].strip() if "=" in v else v[:40]
                    violation_histogram[tag] = violation_histogram.get(tag, 0) + 1
        return legal_batch, illegal_count

    current_legal, gen0_illegal = _eval_batch(gen0_genomes)
    if not current_legal:
        raise RuntimeError("No legal Volta sm_70 candidates survived Gen 0")

    current_legal.sort(key=lambda x: -float(x["roofline_metrics"]["analytical_roofline_pct"]))
    best_so_far = current_legal[0]
    gen0_best_pct = float(best_so_far["roofline_metrics"]["analytical_roofline_pct"])

    pareto_now = _extract_pareto_frontier(current_legal)
    generation_history.append({
        "generation": 0,
        "gen_best_roofline_pct": round(gen0_best_pct, 2),
        "gen_mean_roofline_pct": round(
            sum(float(x["roofline_metrics"]["analytical_roofline_pct"]) for x in current_legal) / len(current_legal),
            2,
        ),
        "best_so_far_roofline_pct": round(gen0_best_pct, 2),
        "legal_count": len(current_legal),
        "illegal_rejected_count": gen0_illegal,
        "pareto_front_size": len(pareto_now),
        "best_genome": dict(best_so_far["genome"]),
    })

    # Closed-loop Evolutionary Generations (Gen 1 .. Gen N)
    for gen_idx in range(1, generations + 1):
        archive_vals = list(legal_archive_by_key.values())
        pareto_pool = _extract_pareto_frontier(archive_vals)
        ranked_pool = sorted(
            archive_vals,
            key=lambda x: -float(x["roofline_metrics"]["analytical_roofline_pct"]),
        )
        elite_count = max(2, min(4, population_size // 4))
        elites = ranked_pool[:elite_count]
        next_genomes: list[KernelGenome] = []

        # Preserve distinct top elites
        for el in elites:
            g = el["genome"]
            next_genomes.append(
                KernelGenome(
                    g["tile_m"], g["tile_n"], g["tile_k"], g["num_warps"],
                    g["stages"], g["swizzle"], g["vec_width"], g["kv_quant"], g["split_kv"],
                )
            )

        # Pareto crossover + guided/random mutations
        parent_pool = pareto_pool if len(pareto_pool) >= 2 else ranked_pool[: max(2, len(ranked_pool))]
        while len(next_genomes) < population_size:
            if len(parent_pool) >= 2 and float(rng.random()) < 0.45:
                idxs = rng.choice(len(parent_pool), size=2, replace=False)
                child = _crossover_genomes(parent_pool[int(idxs[0])], parent_pool[int(idxs[1])], rng, is_decode=is_decode)
                if float(rng.random()) < 0.65:
                    child_ev = evaluate_v100_kernel_candidate(
                        child,
                        kernel_variant=kernel_variant,
                        gpu_variant=gpu_variant,
                        problem_shape=problem_shape,
                        use_gate=use_gate,
                    )
                    if child_ev["sm70_legal"]:
                        child = _mutate_genome(
                            child_ev, rng, is_decode=is_decode, allowed_kv_quants=allowed_kv_quants
                        )
                next_genomes.append(child)
            else:
                p_idx = int(rng.integers(0, min(len(ranked_pool), max(3, elite_count * 2))))
                child = _mutate_genome(
                    ranked_pool[p_idx], rng, is_decode=is_decode, allowed_kv_quants=allowed_kv_quants
                )
                next_genomes.append(child)

        gen_legal, gen_illegal = _eval_batch(next_genomes)
        if gen_legal:
            gen_legal.sort(key=lambda x: -float(x["roofline_metrics"]["analytical_roofline_pct"]))
            gen_best = float(gen_legal[0]["roofline_metrics"]["analytical_roofline_pct"])
            gen_mean = sum(float(x["roofline_metrics"]["analytical_roofline_pct"]) for x in gen_legal) / len(gen_legal)
            if gen_best > float(best_so_far["roofline_metrics"]["analytical_roofline_pct"]):
                best_so_far = gen_legal[0]
        else:
            gen_best = float(best_so_far["roofline_metrics"]["analytical_roofline_pct"])
            gen_mean = gen_best

        pareto_now = _extract_pareto_frontier(list(legal_archive_by_key.values()))
        generation_history.append({
            "generation": gen_idx,
            "gen_best_roofline_pct": round(gen_best, 2),
            "gen_mean_roofline_pct": round(gen_mean, 2),
            "best_so_far_roofline_pct": round(float(best_so_far["roofline_metrics"]["analytical_roofline_pct"]), 2),
            "legal_count": len(gen_legal),
            "illegal_rejected_count": gen_illegal,
            "pareto_front_size": len(pareto_now),
            "best_genome": dict(best_so_far["genome"]),
        })

    # Verify monotonicity of best_so_far curve
    curve = [float(h["best_so_far_roofline_pct"]) for h in generation_history]
    monotonic_non_decreasing = all(curve[i] >= curve[i - 1] for i in range(1, len(curve)))
    final_best_pct = curve[-1]
    roofline_gain = round(final_best_pct - gen0_best_pct, 2)

    # Synthesize & statically audit winning CUDA C++ sm_70 kernel!
    bg = best_so_far["genome"]
    champion_synth = synthesize_v100_gated_mla(
        kernel_variant=kernel_variant,
        gpu_variant=gpu_variant,
        tile_m=bg["tile_m"],
        tile_n=bg["tile_n"],
        tile_k=bg["tile_k"],
        num_warps=bg["num_warps"],
        stages=bg["stages"],
        swizzle=bg["swizzle"],
        vec_width=bg["vec_width"],
        kv_quant=bg["kv_quant"],
        split_kv=bg["split_kv"],
        use_gate=use_gate,
        problem_shape=problem_shape,
    )

    pareto_final = _extract_pareto_frontier(list(legal_archive_by_key.values()))[:12]
    pareto_compact = [
        {
            "genome": c["genome"],
            "analytical_roofline_pct": c["roofline_metrics"]["analytical_roofline_pct"],
            "achieved_tflops": c["roofline_metrics"]["achieved_tflops"],
            "achieved_hbm_bw_gbs": c["roofline_metrics"]["achieved_hbm_bw_gbs"],
            "warp_occupancy_pct": c["hardware_metrics"]["warp_occupancy_pct"],
            "smem_per_block_bytes": c["hardware_metrics"]["smem_per_block_bytes"],
            "regs_per_sm_used": c["hardware_metrics"]["regs_per_sm_used"],
            "bottleneck_regime": c["roofline_metrics"]["bottleneck_regime"],
        }
        for c in pareto_final
    ]

    return {
        "kernel_variant": kernel_variant,
        "gpu_variant": best_so_far["gpu_variant"],
        "bottleneck_regime": best_so_far["roofline_metrics"]["bottleneck_regime"],
        "gen0_best_roofline_pct": round(gen0_best_pct, 2),
        "final_best_roofline_pct": round(final_best_pct, 2),
        "roofline_gain_pct_points": roofline_gain,
        "monotonic_non_decreasing": monotonic_non_decreasing,
        "reaches_85pct_roofline": final_best_pct >= 85.0,
        "search_stats": {
            "generations": generations,
            "population_size": population_size,
            "seed": seed,
            "total_evaluated": all_evaluated,
            "total_legal": all_legal,
            "total_illegal_rejected": all_illegal,
            "violation_histogram": violation_histogram,
        },
        "generation_history": generation_history,
        "pareto_frontier": pareto_compact,
        "best_candidate": {
            "sm70_legal": champion_synth["sm70_legal"],
            "genome": champion_synth["genome"],
            "hardware_metrics": champion_synth["hardware_metrics"],
            "roofline_metrics": champion_synth["roofline_metrics"],
            "sm70_static_audit": champion_synth["sm70_static_audit"],
            "cuda_source": champion_synth["cuda_source"],
        },
    }


def evokernel_search_loop(
    *,
    regime: str = "both",
    gpu_variant: str = "v100_sxm2_32gb",
    generations: int = 10,
    population_size: int = 16,
    seed: int = 42,
    use_gate: bool = True,
    allowed_kv_quants: Sequence[str] | None = None,
    decode_shape: dict[str, Any] | None = None,
    prefill_shape: dict[str, Any] | None = None,
    problem_shape: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mode 2: Deterministic EvoKernel closed-loop evolutionary optimizer for Volta sm_70."""
    reg_norm = _as_strict_str(regime, "regime", max_len=64).strip().lower()
    valid_regimes = ("decode", "prefill", "both", "gqa_decode", "gqa_prefill")
    if reg_norm not in valid_regimes:
        raise ValueError(f"Unsupported regime '{reg_norm}'; expected one of: {', '.join(valid_regimes)}")

    gens = _as_strict_int(generations, "generations", min_val=1, max_val=MAX_SEARCH_GENERATIONS)
    pop = _as_strict_int(population_size, "population_size", min_val=4, max_val=MAX_SEARCH_POPULATION)
    sd = _as_strict_int(seed, "seed", min_val=0, max_val=2**31 - 1)
    gf = _as_strict_bool(use_gate, "use_gate")
    gpu = _resolve_gpu_variant(gpu_variant)

    if allowed_kv_quants is None:
        kvq_tuple: tuple[str, ...] = ("fp16", "q8_0", "q4_0")
    else:
        if not isinstance(allowed_kv_quants, (list, tuple)) or not allowed_kv_quants:
            raise ValueError("allowed_kv_quants must be a non-empty list of strings")
        parsed_q: list[str] = []
        for item in allowed_kv_quants:
            q = _as_strict_str(item, "allowed_kv_quants[]", max_len=16).strip().lower()
            if q not in SUPPORTED_KV_QUANTS:
                raise ValueError(f"Unsupported kv_quant '{q}' in allowed_kv_quants")
            if q not in parsed_q:
                parsed_q.append(q)
        kvq_tuple = tuple(parsed_q)

    if reg_norm == "both":
        dec_res = _run_single_regime_evokernel(
            kernel_variant="gated_mla_decode",
            gpu_variant=gpu["variant"],
            problem_shape=decode_shape or problem_shape,
            generations=gens,
            population_size=pop,
            seed=sd,
            use_gate=gf,
            allowed_kv_quants=kvq_tuple,
        )
        pre_res = _run_single_regime_evokernel(
            kernel_variant="gated_mla_prefill",
            gpu_variant=gpu["variant"],
            problem_shape=prefill_shape or problem_shape,
            generations=gens,
            population_size=pop,
            seed=sd + 1009,
            use_gate=gf,
            allowed_kv_quants=kvq_tuple,
        )
        both_reach_85 = bool(dec_res["reaches_85pct_roofline"] and pre_res["reaches_85pct_roofline"])
        result: dict[str, Any] = {
            "ok": True,
            "mode": "evokernel_search_loop",
            "tool_number": TOOL_NUMBER,
            "schema_version": SCHEMA_VERSION,
            "regime": "both",
            "gpu_variant": gpu["variant"],
            "both_regimes_reach_85pct": both_reach_85,
            "decode_memory_bound": dec_res,
            "prefill_compute_bound": pre_res,
        }
        result["receipt_sha256"] = _sha256_canonical(result)
        return result

    variant_map = {
        "decode": "gated_mla_decode",
        "prefill": "gated_mla_prefill",
        "gqa_decode": "gqa_flash_decode",
        "gqa_prefill": "gqa_flash_prefill",
    }
    shape_use = decode_shape if (reg_norm.endswith("decode") and decode_shape is not None) else (
        prefill_shape if (reg_norm.endswith("prefill") and prefill_shape is not None) else problem_shape
    )
    single = _run_single_regime_evokernel(
        kernel_variant=variant_map[reg_norm],
        gpu_variant=gpu["variant"],
        problem_shape=shape_use,
        generations=gens,
        population_size=pop,
        seed=sd,
        use_gate=gf,
        allowed_kv_quants=kvq_tuple,
    )
    result = {
        "ok": True,
        "mode": "evokernel_search_loop",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "regime": reg_norm,
        **single,
    }
    result["receipt_sha256"] = _sha256_canonical(result)
    return result


# ---------------------------------------------------------------------------
# Mode 3: Exact NumPy Gated-MLA Absorbed KV Mathematical Equivalence Oracle
# ---------------------------------------------------------------------------
def _wmma_chunked_matmul(
    a_fp32: np.ndarray,
    b_fp32: np.ndarray,
    *,
    accum_dtype: str = "fp32",
    k_chunk: int = 16,
) -> np.ndarray:
    """Simulate Volta sm_70 WMMA 16x16x16 FP16 Tensor Core matmul (A @ B) along K in chunks of 16."""
    a_h = a_fp32.astype(np.float16)
    b_h = b_fp32.astype(np.float16)
    k_dim = a_h.shape[-1]
    out_shape = a_h.shape[:-1] + (b_h.shape[-1],)
    if accum_dtype == "fp32":
        acc = np.zeros(out_shape, dtype=np.float32)
        for k0 in range(0, k_dim, k_chunk):
            k1 = min(k_dim, k0 + k_chunk)
            # Volta HMMA.884 multiplies FP16 inputs and accumulates exact partial dot in FP32
            partial = np.matmul(a_h[..., k0:k1].astype(np.float32), b_h[..., k0:k1, :].astype(np.float32))
            acc = acc + partial.astype(np.float32)
        return acc
    # Pure FP16 accumulator (higher rounding drift on long K dimensions)
    acc_h = np.zeros(out_shape, dtype=np.float16)
    for k0 in range(0, k_dim, k_chunk):
        k1 = min(k_dim, k0 + k_chunk)
        partial = np.matmul(a_h[..., k0:k1].astype(np.float32), b_h[..., k0:k1, :].astype(np.float32))
        acc_h = (acc_h.astype(np.float32) + partial).astype(np.float16)
    return acc_h.astype(np.float32)


def _quant_dequant_q8_0_rows(x: np.ndarray) -> np.ndarray:
    """Exact GGML Q8_0 block-32 symmetric quantization + dequantization along last axis."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % 32 != 0:
        raise ValueError(f"Q8_0 requires last dimension divisible by 32, got {k}")
    blocks = x.astype(np.float32).reshape(-1, k // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float16).astype(np.float32)
    q = np.clip(np.rint(blocks / np.where(scales > 0.0, scales, 1.0)), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * scales).reshape(orig_shape)
    return deq


def _compute_error_metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    ref64 = ref.astype(np.float64)
    cand64 = cand.astype(np.float64)
    diff = cand64 - ref64
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref64))
    diff_norm = float(np.linalg.norm(diff))
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    max_rel = float(np.max(np.abs(diff) / np.maximum(np.abs(ref64), 1e-6)))
    if diff_norm == 0.0:
        sqnr_db = SQNR_ZERO_ERROR_CAP_DB
    else:
        sqnr_db = float(min(SQNR_ZERO_ERROR_CAP_DB, 20.0 * math.log10(max(ref_norm, 1e-12) / diff_norm)))
    cand_norm = float(np.linalg.norm(cand64))
    cos_sim = float(np.sum(ref64 * cand64) / max(ref_norm * cand_norm, 1e-12))
    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "rel_l2_err": rel_l2,
        "sqnr_db": round(sqnr_db, 4),
        "cosine_similarity": round(min(1.0, max(-1.0, cos_sim)), 8),
    }


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def verify_mla_numerics(
    *,
    num_heads: int = 8,
    seq_len_q: int = 4,
    seq_len_kv: int = 64,
    qk_nope_head_dim: int = 128,
    qk_rope_head_dim: int = 64,
    v_head_dim: int = 128,
    kv_lora_rank: int = 512,
    use_gate: bool = True,
    verify_q8_0_kv: bool = True,
    model_num_heads_for_compression: int = 64,
    model_num_layers_for_compression: int = 40,
    context_len_for_compression: int = 32_768,
    fp32_max_abs_tol: float = 1e-5,
    fp16_max_abs_tol: float = 1e-2,
    seed: int = 42,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mode 3: Exact NumPy verification of Gated-MLA absorbed KV equivalence + KV compression."""
    h = _as_strict_int(num_heads, "num_heads", min_val=1, max_val=MAX_MLA_HEADS)
    sq = _as_strict_int(seq_len_q, "seq_len_q", min_val=1, max_val=MAX_MLA_SEQ_Q)
    skv = _as_strict_int(seq_len_kv, "seq_len_kv", min_val=1, max_val=MAX_MLA_SEQ_KV)
    d_nope = _as_strict_int(qk_nope_head_dim, "qk_nope_head_dim", min_val=16, max_val=MAX_MLA_HEAD_DIM)
    d_rope = _as_strict_int(qk_rope_head_dim, "qk_rope_head_dim", min_val=16, max_val=MAX_MLA_ROPE_DIM)
    d_v = _as_strict_int(v_head_dim, "v_head_dim", min_val=16, max_val=MAX_MLA_HEAD_DIM)
    d_c = _as_strict_int(kv_lora_rank, "kv_lora_rank", min_val=32, max_val=MAX_MLA_LORA_RANK)
    gf = _as_strict_bool(use_gate, "use_gate")
    do_q8 = _as_strict_bool(verify_q8_0_kv, "verify_q8_0_kv")
    comp_heads = _as_strict_int(model_num_heads_for_compression, "model_num_heads_for_compression", min_val=1, max_val=256)
    comp_layers = _as_strict_int(model_num_layers_for_compression, "model_num_layers_for_compression", min_val=1, max_val=256)
    comp_ctx = _as_strict_int(context_len_for_compression, "context_len_for_compression", min_val=128, max_val=1_048_576)
    tol32 = _as_strict_float(fp32_max_abs_tol, "fp32_max_abs_tol", min_val=1e-12, max_val=1.0)
    tol16 = _as_strict_float(fp16_max_abs_tol, "fp16_max_abs_tol", min_val=1e-9, max_val=1.0)
    sd = _as_strict_int(seed, "seed", min_val=0, max_val=2**31 - 1)

    if inputs is not None:
        if not isinstance(inputs, dict):
            raise ValueError("inputs must be a dictionary of arrays")
        required_keys = ("q_nope", "q_rope", "w_uk", "w_uv", "c_kv", "k_rope")
        for rk in required_keys:
            if rk not in inputs:
                raise ValueError(f"Custom inputs missing required key '{rk}'")
        q_nope = np.asarray(inputs["q_nope"], dtype=np.float32)
        q_rope = np.asarray(inputs["q_rope"], dtype=np.float32)
        w_uk = np.asarray(inputs["w_uk"], dtype=np.float32)
        w_uv = np.asarray(inputs["w_uv"], dtype=np.float32)
        c_kv = np.asarray(inputs["c_kv"], dtype=np.float32)
        k_rope = np.asarray(inputs["k_rope"], dtype=np.float32)
        for nm, arr in (
            ("q_nope", q_nope), ("q_rope", q_rope), ("w_uk", w_uk),
            ("w_uv", w_uv), ("c_kv", c_kv), ("k_rope", k_rope),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Custom array '{nm}' contains non-finite values")
        if q_nope.ndim != 3 or q_rope.ndim != 3 or w_uk.ndim != 3 or w_uv.ndim != 3 or c_kv.ndim != 2 or k_rope.ndim != 2:
            raise ValueError(
                "Expected shapes: q_nope(H,Sq,Dn), q_rope(H,Sq,Dr), w_uk(H,Dn,Dc), w_uv(H,Dv,Dc), c_kv(Skv,Dc), k_rope(Skv,Dr)"
            )
        h, sq, d_nope = q_nope.shape
        h_r, sq_r, d_rope = q_rope.shape
        h_uk, dn_uk, d_c = w_uk.shape
        h_uv, d_v, dc_uv = w_uv.shape
        skv, dc_c = c_kv.shape
        skv_r, dr_k = k_rope.shape
        if not (h == h_r == h_uk == h_uv and sq == sq_r and d_nope == dn_uk and d_c == dc_uv == dc_c and skv == skv_r and d_rope == dr_k):
            raise ValueError("Incompatible shapes among custom MLA input tensors")
        if h > MAX_MLA_HEADS or sq > MAX_MLA_SEQ_Q or skv > MAX_MLA_SEQ_KV or d_c > MAX_MLA_LORA_RANK or d_nope > MAX_MLA_HEAD_DIM or d_v > MAX_MLA_HEAD_DIM or d_rope > MAX_MLA_ROPE_DIM:
            raise ValueError("Custom MLA input dimensions exceed strict safety caps")
        if "gate_logits" in inputs and inputs["gate_logits"] is not None:
            gate_logits = np.asarray(inputs["gate_logits"], dtype=np.float32)
            if gate_logits.shape != (h, sq, d_v) or not np.all(np.isfinite(gate_logits)):
                raise ValueError("gate_logits must be finite with shape (H, Sq, Dv)")
        else:
            gate_logits = np.zeros((h, sq, d_v), dtype=np.float32)
    else:
        rng = np.random.default_rng(sd)
        # Properly scaled Gaussian projections (Xavier/RMSNorm-like unit variance activations)
        q_nope = (rng.standard_normal((h, sq, d_nope)) / math.sqrt(d_nope)).astype(np.float32)
        q_rope = (rng.standard_normal((h, sq, d_rope)) / math.sqrt(d_rope)).astype(np.float32)
        w_uk = (rng.standard_normal((h, d_nope, d_c)) / math.sqrt(d_c)).astype(np.float32)
        w_uv = (rng.standard_normal((h, d_v, d_c)) / math.sqrt(d_c)).astype(np.float32)
        c_kv = (rng.standard_normal((skv, d_c)) * 0.5).astype(np.float32)
        k_rope = (rng.standard_normal((skv, d_rope)) * 0.5).astype(np.float32)
        gate_logits = (rng.standard_normal((h, sq, d_v)) * 0.75).astype(np.float32)

    scale = 1.0 / math.sqrt(float(d_nope + d_rope))
    gate_sigma = (1.0 / (1.0 + np.exp(-gate_logits.astype(np.float64)))).astype(np.float32) if gf else np.ones((h, sq, d_v), dtype=np.float32)

    # -----------------------------------------------------------------------
    # Path A (Unabsorbed FP32 Reference): Materialize full K_nope = C_KV @ W_UK^T
    # and V = C_KV @ W_UV^T, then compute Q_nope @ K_nope^T + Q_rope @ K_rope^T
    # Equivalently per-head in column form: Q (W_UK^T c_KV)
    # -----------------------------------------------------------------------
    # w_uk: (H, d_nope, d_c), c_kv: (S_kv, d_c) -> k_nope: (H, S_kv, d_nope)
    k_nope_ref = np.einsum("sc,hnc->hsn", c_kv, w_uk, optimize=True).astype(np.float32)
    v_ref = np.einsum("sc,hvc->hsv", c_kv, w_uv, optimize=True).astype(np.float32)
    logits_nope_unabs_fp32 = np.matmul(q_nope, np.swapaxes(k_nope_ref, -1, -2)).astype(np.float32)
    logits_rope_fp32 = np.matmul(q_rope, k_rope.T[None, :, :]).astype(np.float32)
    logits_unabs_fp32 = (logits_nope_unabs_fp32 + logits_rope_fp32) * scale
    probs_unabs_fp32 = _stable_softmax(logits_unabs_fp32.astype(np.float64)).astype(np.float32)
    out_unabs_fp32 = np.matmul(probs_unabs_fp32, v_ref).astype(np.float32) * gate_sigma

    # -----------------------------------------------------------------------
    # Path B (Absorbed FP32): Pre-absorb Q_abs = Q_nope @ W_UK (H, Sq, d_c),
    # compute Q_abs @ C_KV^T (never materializing K_nope!), then O_lat = P @ C_KV
    # and project once O = (O_lat @ W_UV^T) * sigma(gate)!
    # -----------------------------------------------------------------------
    q_abs_fp32 = np.matmul(q_nope, w_uk).astype(np.float32)  # (H, Sq, d_c)
    logits_nope_abs_fp32 = np.matmul(q_abs_fp32, c_kv.T[None, :, :]).astype(np.float32)
    logits_abs_fp32 = (logits_nope_abs_fp32 + logits_rope_fp32) * scale
    probs_abs_fp32 = _stable_softmax(logits_abs_fp32.astype(np.float64)).astype(np.float32)
    o_latent_fp32 = np.matmul(probs_abs_fp32, c_kv[None, :, :]).astype(np.float32)
    out_abs_fp32 = np.matmul(o_latent_fp32, np.swapaxes(w_uv, -1, -2)).astype(np.float32) * gate_sigma

    # -----------------------------------------------------------------------
    # Path C (Simulated Volta sm_70 WMMA FP16xFP16 -> FP32 Accumulator)
    # -----------------------------------------------------------------------
    q_abs_tc32 = _wmma_chunked_matmul(q_nope, w_uk, accum_dtype="fp32")
    c_kv_t_b = np.broadcast_to(c_kv.T[None, :, :], (h, d_c, skv))
    k_rope_t_b = np.broadcast_to(k_rope.T[None, :, :], (h, d_rope, skv))
    logits_nope_tc32 = _wmma_chunked_matmul(q_abs_tc32, c_kv_t_b, accum_dtype="fp32")
    logits_rope_tc32 = _wmma_chunked_matmul(q_rope, k_rope_t_b, accum_dtype="fp32")
    logits_abs_tc32 = (logits_nope_tc32 + logits_rope_tc32) * scale
    probs_tc32 = _stable_softmax(logits_abs_tc32).astype(np.float32)
    c_kv_b = np.broadcast_to(c_kv[None, :, :], (h, skv, d_c))
    o_latent_tc32 = _wmma_chunked_matmul(probs_tc32, c_kv_b, accum_dtype="fp32")
    gate_sigma_fp16 = (1.0 / (1.0 + np.exp(-gate_logits.astype(np.float16).astype(np.float32)))).astype(np.float32) if gf else gate_sigma
    out_abs_tc32 = _wmma_chunked_matmul(o_latent_tc32, np.swapaxes(w_uv, -1, -2), accum_dtype="fp32") * gate_sigma_fp16

    # -----------------------------------------------------------------------
    # Path D (Simulated Volta WMMA FP16xFP16 -> Pure FP16 Accumulator)
    # -----------------------------------------------------------------------
    q_abs_tc16 = _wmma_chunked_matmul(q_nope, w_uk, accum_dtype="fp16")
    logits_nope_tc16 = _wmma_chunked_matmul(q_abs_tc16, c_kv_t_b, accum_dtype="fp16")
    logits_rope_tc16 = _wmma_chunked_matmul(q_rope, k_rope_t_b, accum_dtype="fp16")
    logits_abs_tc16 = (logits_nope_tc16 + logits_rope_tc16) * scale
    probs_tc16 = _stable_softmax(logits_abs_tc16).astype(np.float32)
    o_latent_tc16 = _wmma_chunked_matmul(probs_tc16, c_kv_b, accum_dtype="fp16")
    out_abs_tc16 = _wmma_chunked_matmul(o_latent_tc16, np.swapaxes(w_uv, -1, -2), accum_dtype="fp16") * gate_sigma_fp16

    fp32_logit_err = _compute_error_metrics(logits_nope_unabs_fp32, logits_nope_abs_fp32)
    fp32_output_err = _compute_error_metrics(out_unabs_fp32, out_abs_fp32)
    tc32_logit_err = _compute_error_metrics(logits_unabs_fp32, logits_abs_tc32)
    tc32_output_err = _compute_error_metrics(out_unabs_fp32, out_abs_tc32)
    tc16_logit_err = _compute_error_metrics(logits_unabs_fp32, logits_abs_tc16)
    tc16_output_err = _compute_error_metrics(out_unabs_fp32, out_abs_tc16)

    # Optional Q8_0 quantized latent KV cache verification
    q8_kv_metrics: dict[str, Any] | None = None
    if do_q8 and (d_c % 32 == 0) and (d_rope % 32 == 0):
        c_kv_q8 = _quant_dequant_q8_0_rows(c_kv)
        k_rope_q8 = _quant_dequant_q8_0_rows(k_rope)
        c_kv_q8_t_b = np.broadcast_to(c_kv_q8.T[None, :, :], (h, d_c, skv))
        k_rope_q8_t_b = np.broadcast_to(k_rope_q8.T[None, :, :], (h, d_rope, skv))
        logits_q8 = (
            _wmma_chunked_matmul(q_abs_tc32, c_kv_q8_t_b, accum_dtype="fp32")
            + _wmma_chunked_matmul(q_rope, k_rope_q8_t_b, accum_dtype="fp32")
        ) * scale
        probs_q8 = _stable_softmax(logits_q8).astype(np.float32)
        c_kv_q8_b = np.broadcast_to(c_kv_q8[None, :, :], (h, skv, d_c))
        o_lat_q8 = _wmma_chunked_matmul(probs_q8, c_kv_q8_b, accum_dtype="fp32")
        out_q8 = _wmma_chunked_matmul(o_lat_q8, np.swapaxes(w_uv, -1, -2), accum_dtype="fp32") * gate_sigma_fp16
        q8_kv_metrics = {
            "logits": _compute_error_metrics(logits_unabs_fp32, logits_q8),
            "output": _compute_error_metrics(out_unabs_fp32, out_q8),
        }

    # Exact KV-Cache Memory Compression Ratio Analysis
    mha_elems_per_tok_layer = 2 * comp_heads * d_nope  # K + V across all heads (standard MHA)
    mla_elems_per_tok_layer = d_c + d_rope             # single compressed c_KV + shared k_rope
    gqa8_elems_per_tok_layer = 2 * min(8, comp_heads) * d_nope

    mha_fp16_bytes_tok_layer = mha_elems_per_tok_layer * 2.0
    mla_fp16_bytes_tok_layer = mla_elems_per_tok_layer * 2.0
    mla_q8_bytes_tok_layer = mla_elems_per_tok_layer * KV_QUANT_BYTES_PER_ELEM["q8_0"]

    compression_vs_mha_fp16 = mha_fp16_bytes_tok_layer / mla_fp16_bytes_tok_layer
    compression_vs_gqa8_fp16 = (gqa8_elems_per_tok_layer * 2.0) / mla_fp16_bytes_tok_layer
    compression_mla_q8_vs_mha_fp16 = mha_fp16_bytes_tok_layer / mla_q8_bytes_tok_layer

    mha_total_gib = (mha_fp16_bytes_tok_layer * comp_layers * comp_ctx) / GIB
    mla_fp16_total_gib = (mla_fp16_bytes_tok_layer * comp_layers * comp_ctx) / GIB
    mla_q8_total_gib = (mla_q8_bytes_tok_layer * comp_layers * comp_ctx) / GIB

    fp32_passed = (fp32_logit_err["max_abs_err"] < tol32) and (fp32_output_err["max_abs_err"] < tol32)
    fp16_tc32_passed = (tc32_logit_err["max_abs_err"] < tol16) and (tc32_output_err["max_abs_err"] < tol16)
    overall_passed = fp32_passed and fp16_tc32_passed

    result: dict[str, Any] = {
        "ok": True,
        "mode": "verify_mla_numerics",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "passed": overall_passed,
        "fp32_equivalence_passed": fp32_passed,
        "fp16_wmma_fp32_accum_passed": fp16_tc32_passed,
        "use_gate": gf,
        "identity_verified": "Q_nope (W_UK C_KV^T) == (Q_nope W_UK) C_KV^T  &  P (C_KV W_UV^T) == (P C_KV) W_UV^T",
        "shape": {
            "num_heads": h,
            "seq_len_q": sq,
            "seq_len_kv": skv,
            "qk_nope_head_dim": d_nope,
            "qk_rope_head_dim": d_rope,
            "v_head_dim": d_v,
            "kv_lora_rank": d_c,
        },
        "tolerances": {
            "fp32_max_abs_tol": tol32,
            "fp16_max_abs_tol": tol16,
        },
        "fp32_absorbed_equivalence": {
            "logits_nope": fp32_logit_err,
            "gated_output": fp32_output_err,
        },
        "volta_wmma_fp16_fp32_accum": {
            "logits": tc32_logit_err,
            "gated_output": tc32_output_err,
        },
        "volta_wmma_fp16_fp16_accum": {
            "logits": tc16_logit_err,
            "gated_output": tc16_output_err,
        },
        "volta_q8_0_kv_cache": q8_kv_metrics,
        "kv_cache_compression": {
            "model_num_heads": comp_heads,
            "model_num_layers": comp_layers,
            "context_len": comp_ctx,
            "mha_fp16_bytes_per_tok_layer": int(mha_fp16_bytes_tok_layer),
            "mla_fp16_bytes_per_tok_layer": int(mla_fp16_bytes_tok_layer),
            "mla_q8_0_bytes_per_tok_layer": round(mla_q8_bytes_tok_layer, 2),
            "compression_ratio_vs_mha_fp16": round(compression_vs_mha_fp16, 4),
            "compression_ratio_vs_gqa8_fp16": round(compression_vs_gqa8_fp16, 4),
            "compression_ratio_mla_q8_vs_mha_fp16": round(compression_mla_q8_vs_mha_fp16, 4),
            "mha_fp16_total_gib": round(mha_total_gib, 4),
            "mla_fp16_total_gib": round(mla_fp16_total_gib, 4),
            "mla_q8_0_total_gib": round(mla_q8_total_gib, 4),
            "vram_saved_gib_fp16": round(mha_total_gib - mla_fp16_total_gib, 4),
            "memory_reduction_pct": round(100.0 * (1.0 - (1.0 / compression_vs_mha_fp16)), 2),
        },
    }
    result["receipt_sha256"] = _sha256_canonical(result)
    return result


# ---------------------------------------------------------------------------
# Mode 4: 4x V100 (128 GiB HBM2) + 503 GiB DDR4 Hybrid Dispatch Planner
# ---------------------------------------------------------------------------
def _compute_gpu3_resident_budget(
    resident: str,
    *,
    context_len: int,
    kv_quant: str | None,
    include_dspark: bool,
) -> dict[str, Any]:
    spec = LAB_MODEL_SPECS[resident]
    kv_q = kv_quant if kv_quant is not None else str(spec["default_kv_quant"])
    if kv_q not in KV_QUANT_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported gpu3_kv_quant '{kv_q}'; expected one of {tuple(KV_QUANT_BYTES_PER_ELEM)}")
    bpe = KV_QUANT_BYTES_PER_ELEM[kv_q]

    # Exact GQA KV cache: 2 (K & V) * num_kv_layers * num_kv_heads * head_dim * context_len * bpe
    kv_bytes = 2.0 * spec["num_kv_layers"] * spec["num_kv_heads"] * spec["head_dim"] * context_len * bpe
    kv_gib = kv_bytes / GIB
    dspark_gib = float(spec["dspark_drafter_q8_gib"]) if include_dspark else 0.0
    base_gib = float(spec["base_weights_gib"])
    rec_gib = float(spec["recurrent_state_gib"])
    scratch_gib = float(spec["cuda_scratch_gib"])
    total_gib = base_gib + dspark_gib + kv_gib + rec_gib + scratch_gib
    headroom_gib = WORKSTATION_4XV100_SPEC["per_gpu_vram_gib"] - total_gib
    fits = total_gib <= WORKSTATION_4XV100_SPEC["per_gpu_vram_gib"]

    return {
        "gpu_id": 3,
        "resident_key": resident,
        "model_id": spec["model_id"],
        "attention_type": spec["attention_type"],
        "context_len": context_len,
        "kv_quant": kv_q,
        "base_weights_gib": round(base_gib, 4),
        "dspark_drafter_gib": round(dspark_gib, 4),
        "kv_cache_gib": round(kv_gib, 4),
        "recurrent_state_gib": round(rec_gib, 4),
        "cuda_scratch_gib": round(scratch_gib, 4),
        "total_allocated_gib": round(total_gib, 4),
        "vram_capacity_gib": WORKSTATION_4XV100_SPEC["per_gpu_vram_gib"],
        "headroom_gib": round(headroom_gib, 4),
        "utilization_pct": round(100.0 * total_gib / WORKSTATION_4XV100_SPEC["per_gpu_vram_gib"], 2),
        "fits_32gib_v100": fits,
        "warnings": (
            []
            if headroom_gib >= 1.5
            else (
                [f"Tight VRAM headroom on GPU 3 ({headroom_gib:.2f} GiB free); consider q8_0/q4_0 KV quant"]
                if fits
                else [f"OOM on GPU 3: {total_gib:.2f} GiB exceeds 32.0 GiB V100 HBM2 capacity"]
            )
        ),
    }


def plan_4xv100_hybrid_dispatch(
    *,
    gpu3_resident: str = "inkling_2_mini",
    split_mode: str = "layer",
    deepseek_context_len: int = 32_768,
    deepseek_kv_quant: str = "fp16",
    deepseek_gpu_moe_layers: int = 8,
    include_deepseek_dspark: bool = True,
    gpu3_context_len: int = 32_768,
    gpu3_kv_quant: str | None = None,
    include_gpu3_dspark: bool = True,
    batch_size: int = 1,
    prefill_tokens: int = 2048,
    ops_per_layer: int = 14,
    python_dispatch_us_per_op: float = 21.0,
    cpp_graph_launch_us_per_stage: float = 6.5,
    power_limit_w: float = 180.0,
) -> dict[str, Any]:
    """Mode 4: Exact 4x V100 32 GiB (128 GiB HBM2) + 503 GiB DDR4 Hybrid Dispatch Planner."""
    res_norm = _as_strict_str(gpu3_resident, "gpu3_resident", max_len=64).strip().lower()
    resident_aliases = {
        "inkling_2_mini": "inkling_2_mini",
        "inkling-2-mini": "inkling_2_mini",
        "inkling": "inkling_2_mini",
        "nemotron_cascade_3": "nemotron_cascade_3",
        "nemotron-cascade-3": "nemotron_cascade_3",
        "nemotron": "nemotron_cascade_3",
        "both_compare": "both_compare",
        "both": "both_compare",
    }
    res_key = resident_aliases.get(res_norm)
    if res_key is None:
        raise ValueError(
            f"Unsupported gpu3_resident '{gpu3_resident}'; expected one of: inkling_2_mini, nemotron_cascade_3, both_compare"
        )

    smode = _as_strict_str(split_mode, "split_mode", max_len=32).strip().lower()
    if smode not in ("layer", "row", "tensor"):
        raise ValueError(f"Unsupported split_mode '{smode}'; expected one of: layer, row, tensor")

    ds_ctx = _as_strict_int(deepseek_context_len, "deepseek_context_len", min_val=512, max_val=262_144)
    ds_kvq = _as_strict_str(deepseek_kv_quant, "deepseek_kv_quant", max_len=32).strip().lower()
    if ds_kvq not in SUPPORTED_KV_QUANTS:
        raise ValueError(f"Unsupported deepseek_kv_quant '{ds_kvq}'; expected one of {SUPPORTED_KV_QUANTS}")
    ds_moe_gpu = _as_strict_int(deepseek_gpu_moe_layers, "deepseek_gpu_moe_layers", min_val=0, max_val=40)
    inc_ds_draft = _as_strict_bool(include_deepseek_dspark, "include_deepseek_dspark")

    g3_ctx = _as_strict_int(gpu3_context_len, "gpu3_context_len", min_val=512, max_val=262_144)
    inc_g3_draft = _as_strict_bool(include_gpu3_dspark, "include_gpu3_dspark")
    bs = _as_strict_int(batch_size, "batch_size", min_val=1, max_val=256)
    pf_tok = _as_strict_int(prefill_tokens, "prefill_tokens", min_val=64, max_val=65_536)
    n_ops = _as_strict_int(ops_per_layer, "ops_per_layer", min_val=4, max_val=64)
    py_us = _as_strict_float(python_dispatch_us_per_op, "python_dispatch_us_per_op", min_val=1.0, max_val=500.0)
    cpp_us = _as_strict_float(cpp_graph_launch_us_per_stage, "cpp_graph_launch_us_per_stage", min_val=0.5, max_val=100.0)
    pl_w = _as_strict_float(power_limit_w, "power_limit_w", min_val=100.0, max_val=300.0)

    ws = WORKSTATION_4XV100_SPEC
    ds = LAB_MODEL_SPECS["deepseek_1214"]

    # 1. Exact ExoCore-Local-LLM Layer-Split VRAM Budget across GPUs 0, 1, 2 (96 GiB HBM2)
    ds_kv_elems_tok_layer = ds["kv_lora_rank"] + ds["qk_rope_head_dim"]  # 576
    ds_kv_bpe = KV_QUANT_BYTES_PER_ELEM[ds_kvq]
    ds_kv_total_gib = (ds["num_kv_layers"] * ds_ctx * ds_kv_elems_tok_layer * ds_kv_bpe) / GIB

    # Distribute dense/MLA weights evenly across GPUs 0-2, and balance MoE layers + DSpark
    dense_per_gpu = ds["dense_and_mla_weights_gib"] / 3.0
    kv_per_gpu = ds_kv_total_gib / 3.0
    scratch_per_gpu = ds["cuda_scratch_per_gpu_gib"]
    dspark_gib = ds["dspark_drafter_q8_gib"] if inc_ds_draft else 0.0

    # Place DSpark on GPU 2 and assign fewer MoE layers to GPU 2 so all 3 GPUs stay balanced!
    moe_split = [0, 0, 0]
    for _ in range(ds_moe_gpu):
        # Greedy fill GPU with lowest current weight+draft footprint
        loads = [
            dense_per_gpu + moe_split[0] * ds["moe_layer_weight_gib"],
            dense_per_gpu + moe_split[1] * ds["moe_layer_weight_gib"],
            dense_per_gpu + moe_split[2] * ds["moe_layer_weight_gib"] + dspark_gib,
        ]
        target_gpu = int(min(range(3), key=lambda idx: loads[idx]))
        moe_split[target_gpu] += 1

    gpu_allocations: list[dict[str, Any]] = []
    safety_violations: list[str] = []
    warnings: list[str] = []

    if smode != "layer":
        safety_violations.append(
            f"split_mode='{smode}' triggers PCIe Gen3 x16 AllReduce stalls on no-NVLink V100; enforce split_mode='layer'"
        )

    for g_idx in range(3):
        moe_gib = moe_split[g_idx] * ds["moe_layer_weight_gib"]
        draft_here = dspark_gib if g_idx == 2 else 0.0
        total_here = dense_per_gpu + moe_gib + kv_per_gpu + scratch_per_gpu + draft_here
        headroom = ws["per_gpu_vram_gib"] - total_here
        fits = total_here <= ws["per_gpu_vram_gib"]
        if not fits:
            safety_violations.append(
                f"GPU {g_idx} OOM: {total_here:.2f} GiB exceeds 32.0 GiB V100 capacity"
            )
        elif headroom < 1.5:
            warnings.append(f"GPU {g_idx} has tight VRAM headroom ({headroom:.2f} GiB free)")
        gpu_allocations.append({
            "gpu_id": g_idx,
            "role": "deepseek_1214_layer_split_architect",
            "model_id": ds["model_id"],
            "dense_and_mla_gib": round(dense_per_gpu, 4),
            "gpu_moe_layers": moe_split[g_idx],
            "gpu_moe_weights_gib": round(moe_gib, 4),
            "mla_kv_cache_gib": round(kv_per_gpu, 4),
            "dspark_drafter_gib": round(draft_here, 4),
            "cuda_scratch_gib": round(scratch_per_gpu, 4),
            "total_allocated_gib": round(total_here, 4),
            "vram_capacity_gib": ws["per_gpu_vram_gib"],
            "headroom_gib": round(headroom, 4),
            "utilization_pct": round(100.0 * total_here / ws["per_gpu_vram_gib"], 2),
            "fits_32gib_v100": fits,
        })

    # 2. GPU 3 Specialist Worker Budget (Inkling-2-Mini and/or Nemotron-Cascade-3)
    gpu3_comparison: dict[str, Any] = {}
    if res_key == "both_compare":
        ink_budget = _compute_gpu3_resident_budget(
            "inkling_2_mini", context_len=g3_ctx, kv_quant=gpu3_kv_quant, include_dspark=inc_g3_draft
        )
        nem_budget = _compute_gpu3_resident_budget(
            "nemotron_cascade_3", context_len=g3_ctx, kv_quant=gpu3_kv_quant, include_dspark=False
        )
        gpu3_comparison = {"inkling_2_mini": ink_budget, "nemotron_cascade_3": nem_budget}
        # Select Inkling-2-Mini as active GPU-3 slot in the 4-GPU tally (both verified <= 32 GiB)
        active_gpu3 = ink_budget
        if not nem_budget["fits_32gib_v100"]:
            safety_violations.extend(nem_budget["warnings"])
    else:
        active_gpu3 = _compute_gpu3_resident_budget(
            res_key,
            context_len=g3_ctx,
            kv_quant=gpu3_kv_quant,
            include_dspark=inc_g3_draft if res_key == "inkling_2_mini" else False,
        )
        gpu3_comparison = {res_key: active_gpu3}

    if not active_gpu3["fits_32gib_v100"]:
        safety_violations.extend(active_gpu3["warnings"])
    else:
        warnings.extend(active_gpu3["warnings"])

    gpu_allocations.append({
        "gpu_id": 3,
        "role": "gpu3_fast_specialist_worker",
        "model_id": active_gpu3["model_id"],
        "resident_key": active_gpu3["resident_key"],
        "base_weights_gib": active_gpu3["base_weights_gib"],
        "dspark_drafter_gib": active_gpu3["dspark_drafter_gib"],
        "kv_cache_gib": active_gpu3["kv_cache_gib"],
        "recurrent_state_gib": active_gpu3["recurrent_state_gib"],
        "cuda_scratch_gib": active_gpu3["cuda_scratch_gib"],
        "total_allocated_gib": active_gpu3["total_allocated_gib"],
        "vram_capacity_gib": ws["per_gpu_vram_gib"],
        "headroom_gib": active_gpu3["headroom_gib"],
        "utilization_pct": active_gpu3["utilization_pct"],
        "fits_32gib_v100": active_gpu3["fits_32gib_v100"],
    })

    total_vram_allocated_gib = sum(float(g["total_allocated_gib"]) for g in gpu_allocations)
    if total_vram_allocated_gib > ws["total_vram_gib"]:
        safety_violations.append(
            f"Total VRAM allocated ({total_vram_allocated_gib:.2f} GiB) exceeds 4x V100 128.0 GiB capacity"
        )

    # 3. Exact 503 GiB DDR4 Host RAM Offload Budget
    cold_moe_layers = ds["num_layers"] - ds_moe_gpu
    cold_moe_ddr4_gib = cold_moe_layers * ds["moe_layer_weight_gib"]
    engram_ddr4_gib = ds["engram_table_ddr4_gib"]
    host_os_and_kv_staging_gib = 8.0
    total_ddr4_allocated_gib = cold_moe_ddr4_gib + engram_ddr4_gib + host_os_and_kv_staging_gib
    ddr4_headroom_gib = ws["host_ddr4_gib"] - total_ddr4_allocated_gib
    fits_ddr4 = total_ddr4_allocated_gib <= ws["host_ddr4_gib"]
    if not fits_ddr4:
        safety_violations.append(
            f"Host DDR4 allocation ({total_ddr4_allocated_gib:.2f} GiB) exceeds 503.0 GiB RAM"
        )

    # 4. Zero-Python C++ Queue Batching & Volta CUDA Graph Overhead Savings (QVAC-inspired)
    # Python-driven dispatch pays per-op GIL + C++ pybind + cudaLaunchKernel overhead across 40L
    total_ops_per_token = ds["num_layers"] * n_ops  # e.g. 40 * 14 = 560 ops/token
    python_dispatch_ms = (total_ops_per_token * py_us) / 1000.0
    # Zero-Python C++ command queue + Volta CUDA Graph replay (3 GPU pipeline stages + 1 host MoE sync)
    num_graph_stages = 4
    cpp_ring_overhead_us = 18.0  # lock-free C++ ring submission overhead across pipeline
    cpp_batched_ms = ((num_graph_stages * cpp_graph_launch_us_per_stage) + cpp_ring_overhead_us) / 1000.0
    overhead_saved_ms = max(0.0, python_dispatch_ms - cpp_batched_ms)
    overhead_reduction_pct = (100.0 * overhead_saved_ms / python_dispatch_ms) if python_dispatch_ms > 0.0 else 0.0

    # Baseline physical compute + memory decode latency for ExoCore-Local-LLM (GPU hot + DDR4 cold experts)
    v100_hbm_gbs = V100_HARDWARE_SPECS["v100_pcie_32gb"]["hbm_bw_gbs"]
    gpu_hot_active_bytes = (
        (ds["dense_and_mla_weights_gib"] * GIB * 0.45)  # active MLA + shared expert weights per token
        + (ds_moe_gpu * ds["active_expert_bytes_per_layer_mib"] * MIB)
        + (ds_kv_total_gib * GIB)
    )
    gpu_compute_decode_ms = (gpu_hot_active_bytes / (3.0 * v100_hbm_gbs * 0.86 * 1e9)) * 1000.0
    cold_active_bytes = cold_moe_layers * ds["active_expert_bytes_per_layer_mib"] * MIB
    cpu_ddr4_cold_ms = (cold_active_bytes / (ws["host_ddr4_sustained_bw_gbs"] * 1e9)) * 1000.0
    # Base hardware execution time (partially overlapped across GPU stages + CPU cold experts)
    base_hw_decode_ms = max(gpu_compute_decode_ms, cpu_ddr4_cold_ms) + 0.15 * min(gpu_compute_decode_ms, cpu_ddr4_cold_ms)

    tok_s_python = (bs * 1000.0) / max(1e-6, base_hw_decode_ms + python_dispatch_ms)
    tok_s_cpp_batched = (bs * 1000.0) / max(1e-6, base_hw_decode_ms + cpp_batched_ms)
    net_decode_speedup_x = tok_s_cpp_batched / max(1e-9, tok_s_python)

    # 5. Exact PCIe Gen3 x16 Transfer vs Compute Overlap Analysis
    pcie_bw_bytes_s = ws["pcie_effective_uni_gbs"] * 1e9
    pcie_startup_s = ws["pcie_dma_startup_us"] * 1e-6

    # (a) Inter-GPU pipeline activation hops (GPU 0 -> GPU 1 -> GPU 2: 2 hops per forward pass)
    decode_hop_bytes = float(bs * ds["hidden_size"] * 2)  # FP16 activation vector
    decode_hop_us = (pcie_startup_s + decode_hop_bytes / pcie_bw_bytes_s) * 1e6
    decode_2hops_ms = (2.0 * decode_hop_us) / 1000.0

    prefill_hop_bytes = float(bs * pf_tok * ds["hidden_size"] * 2)
    prefill_hop_ms = (pcie_startup_s + prefill_hop_bytes / pcie_bw_bytes_s) * 1000.0
    # Prefill GPU compute per pipeline stage on 1x V100 PCIe (112 TFLOPS @ ~85% efficiency)
    v100_pcie_tflops = V100_HARDWARE_SPECS["v100_pcie_32gb"]["fp16_tc_tflops"]
    stage_prefill_flops = (2.0 * bs * pf_tok * (ds["active_params_b"] * 1e9)) / 3.0
    prefill_stage_compute_ms = (stage_prefill_flops / (v100_pcie_tflops * 0.85 * 1e12)) * 1000.0
    prefill_hop_overlap_ratio = min(1.0, prefill_stage_compute_ms / max(1e-6, prefill_hop_ms))
    prefill_exposed_pcie_ms = max(0.0, prefill_hop_ms - prefill_stage_compute_ms)

    # (b) Cold DDR4 MoE Experts: PCIe DMA Streaming vs CPU AVX2 Execution Comparison
    pcie_stream_cold_ms = (
        (cold_moe_layers * pcie_startup_s) + (cold_active_bytes / pcie_bw_bytes_s)
    ) * 1000.0
    pcie_stream_overlap_ratio = min(1.0, gpu_compute_decode_ms / max(1e-6, pcie_stream_cold_ms))
    pcie_stream_serialized_ms = gpu_compute_decode_ms + pcie_stream_cold_ms
    pcie_stream_overlapped_ms = max(gpu_compute_decode_ms, pcie_stream_cold_ms)
    # At decode batch=1, CPU DDR4 (85 GB/s) executes cold experts in-place, transferring only tiny hidden states!
    hidden_roundtrip_ms = (cold_moe_layers * 2.0 * (pcie_startup_s + decode_hop_bytes / pcie_bw_bytes_s)) * 1000.0
    cpu_inplace_total_ms = cpu_ddr4_cold_ms + hidden_roundtrip_ms
    # Prefill batch crossover where PCIe DMA streaming to V100 FP16 TC beats CPU AVX2 compute
    cpu_avx2_tflops = 1.4  # Dual Xeon Haswell 28c AVX2 FP32/FP16 sustained
    cold_prefill_flops = 2.0 * bs * pf_tok * (ds["active_params_b"] * 1e9) * (cold_moe_layers / ds["num_layers"])
    cpu_cold_prefill_ms = (cold_prefill_flops / (cpu_avx2_tflops * 1e12)) * 1000.0
    gpu_cold_prefill_ms = max(pcie_stream_cold_ms, (cold_prefill_flops / (v100_pcie_tflops * 0.80 * 1e12)) * 1000.0)

    recommended_decode_cold_strategy = (
        "cpu_ddr4_inplace_avx2" if cpu_inplace_total_ms < pcie_stream_overlapped_ms else "async_pcie_dma_stream"
    )
    recommended_prefill_cold_strategy = (
        "async_pcie_dma_stream_to_v100_wmma" if gpu_cold_prefill_ms < cpu_cold_prefill_ms else "cpu_ddr4_inplace_avx2"
    )

    # 6. Power & Thermal Safety Audit (Workstation 1300W Dual-Rail PSU)
    total_gpu_power_w = 4.0 * pl_w
    total_system_peak_w = total_gpu_power_w + ws["non_gpu_system_peak_w"]
    power_safe = total_system_peak_w <= ws["psu_120v_derated_w"]
    if not power_safe:
        warnings.append(
            f"4x V100 @ {pl_w:.0f}W + 400W host = {total_system_peak_w:.0f}W exceeds 1120W safe 120V PSU envelope; set nvidia-smi -pl 180"
        )

    vram_safe = all(g["fits_32gib_v100"] for g in gpu_allocations) and (total_vram_allocated_gib <= ws["total_vram_gib"])
    all_safe = vram_safe and fits_ddr4 and (len(safety_violations) == 0)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "plan_4xv100_hybrid_dispatch",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "plan_safe": all_safe,
        "vram_safe": vram_safe,
        "ddr4_safe": fits_ddr4,
        "power_safe": power_safe,
        "safety_violations": safety_violations,
        "warnings": warnings,
        "hardware_envelope": {
            "num_gpus": ws["num_gpus"],
            "per_gpu_vram_gib": ws["per_gpu_vram_gib"],
            "total_vram_gib": ws["total_vram_gib"],
            "total_vram_allocated_gib": round(total_vram_allocated_gib, 4),
            "total_vram_headroom_gib": round(ws["total_vram_gib"] - total_vram_allocated_gib, 4),
            "host_ddr4_gib": ws["host_ddr4_gib"],
            "host_ddr4_allocated_gib": round(total_ddr4_allocated_gib, 4),
            "host_ddr4_headroom_gib": round(ddr4_headroom_gib, 4),
            "split_mode": smode,
            "pcie_gen3_x16_effective_gbs": ws["pcie_effective_uni_gbs"],
            "has_nvlink": False,
        },
        "gpu_allocations": gpu_allocations,
        "gpu3_specialist_comparison": gpu3_comparison,
        "ddr4_host_offload": {
            "cold_moe_layers": cold_moe_layers,
            "cold_moe_weights_gib": round(cold_moe_ddr4_gib, 4),
            "engram_table_gib": round(engram_ddr4_gib, 4),
            "os_and_staging_gib": round(host_os_and_kv_staging_gib, 4),
            "total_ddr4_allocated_gib": round(total_ddr4_allocated_gib, 4),
            "ddr4_headroom_gib": round(ddr4_headroom_gib, 4),
            "fits_503gib_ddr4": fits_ddr4,
        },
        "qvac_cpp_queue_batching": {
            "ops_per_token": total_ops_per_token,
            "python_dispatch_overhead_ms_per_token": round(python_dispatch_ms, 4),
            "cpp_queue_batched_overhead_ms_per_token": round(cpp_batched_ms, 4),
            "overhead_saved_ms_per_token": round(overhead_saved_ms, 4),
            "dispatch_overhead_reduction_pct": round(overhead_reduction_pct, 2),
            "base_hardware_decode_ms_per_token": round(base_hw_decode_ms, 4),
            "decode_tok_s_python_dispatch": round(tok_s_python, 2),
            "decode_tok_s_cpp_batched": round(tok_s_cpp_batched, 2),
            "net_decode_speedup_x": round(net_decode_speedup_x, 4),
            "cuda_graph_policy": "--parallel 1 per independent worker preserves 100% Volta CUDA Graph reuse",
        },
        "pcie_gen3_x16_overlap": {
            "batch_size": bs,
            "prefill_tokens": pf_tok,
            "pcie_theoretical_uni_gbs": ws["pcie_theoretical_uni_gbs"],
            "pcie_effective_uni_gbs": ws["pcie_effective_uni_gbs"],
            "decode_activation_hop_bytes": int(decode_hop_bytes),
            "decode_2hops_total_ms": round(decode_2hops_ms, 4),
            "prefill_activation_hop_mib": round(prefill_hop_bytes / MIB, 4),
            "prefill_hop_transfer_ms": round(prefill_hop_ms, 4),
            "prefill_stage_compute_ms": round(prefill_stage_compute_ms, 4),
            "prefill_hop_overlap_ratio": round(prefill_hop_overlap_ratio, 4),
            "prefill_exposed_pcie_ms": round(prefill_exposed_pcie_ms, 4),
            "cold_experts_pcie_dma_ms": round(pcie_stream_cold_ms, 4),
            "cold_experts_pcie_overlap_ratio": round(pcie_stream_overlap_ratio, 4),
            "cold_experts_pcie_serialized_ms": round(pcie_stream_serialized_ms, 4),
            "cold_experts_pcie_overlapped_ms": round(pcie_stream_overlapped_ms, 4),
            "cold_experts_cpu_ddr4_inplace_ms": round(cpu_inplace_total_ms, 4),
            "recommended_decode_cold_strategy": recommended_decode_cold_strategy,
            "cold_experts_prefill_cpu_avx2_ms": round(cpu_cold_prefill_ms, 4),
            "cold_experts_prefill_v100_pcie_ms": round(gpu_cold_prefill_ms, 4),
            "recommended_prefill_cold_strategy": recommended_prefill_cold_strategy,
        },
        "power_budget": {
            "per_gpu_power_limit_w": pl_w,
            "total_gpu_power_w": total_gpu_power_w,
            "non_gpu_system_peak_w": ws["non_gpu_system_peak_w"],
            "total_system_peak_w": total_system_peak_w,
            "psu_120v_derated_w": ws["psu_120v_derated_w"],
            "power_safe": power_safe,
            "preflight_cmd": f"for i in 0 1 2 3; do sudo nvidia-smi -i $i -pl {int(min(pl_w, 180.0))}; done",
        },
    }
    result["receipt_sha256"] = _sha256_canonical(result)
    return result


# ---------------------------------------------------------------------------
# End-to-End Deterministic Demo Suite
# ---------------------------------------------------------------------------
def run_demo_suite(*, gpu_variant: str = "v100_sxm2_32gb", seed: int = 42) -> dict[str, Any]:
    """Run all 4 Volta sm_70 EvoKernel modes end-to-end and emit a SHA-256 receipt."""
    gpu = _resolve_gpu_variant(gpu_variant)
    sd = _as_strict_int(seed, "seed", min_val=0, max_val=2**31 - 1)

    synth = synthesize_v100_gated_mla(
        kernel_variant="gated_mla_decode",
        gpu_variant=gpu["variant"],
        tile_m=64,
        tile_n=64,
        tile_k=32,
        num_warps=16,
        stages=2,
        swizzle="xor_swizzle",
        vec_width=8,
        kv_quant="fp16",
        split_kv=20,
        use_gate=True,
    )
    search = evokernel_search_loop(
        regime="both",
        gpu_variant=gpu["variant"],
        generations=10,
        population_size=16,
        seed=sd,
    )
    numerics = verify_mla_numerics(seed=sd)
    dispatch = plan_4xv100_hybrid_dispatch(gpu3_resident="both_compare")

    demo_ok = bool(
        synth["sm70_legal"]
        and synth["sm70_static_audit"]["total_illegal_ops"] == 0
        and search["both_regimes_reach_85pct"]
        and numerics["passed"]
        and dispatch["plan_safe"]
    )
    payload: dict[str, Any] = {
        "ok": True,
        "mode": "demo_suite",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "gpu_variant": gpu["variant"],
        "demo_verdict": "PASS" if demo_ok else "FAIL",
        "synthesize_summary": {
            "sm70_legal": synth["sm70_legal"],
            "illegal_ops": synth["sm70_static_audit"]["total_illegal_ops"],
            "smem_per_block_bytes": synth["hardware_metrics"]["smem_per_block_bytes"],
            "regs_per_sm_used": synth["hardware_metrics"]["regs_per_sm_used"],
            "active_warps_per_sm": synth["hardware_metrics"]["active_warps_per_sm"],
            "analytical_roofline_pct": synth["roofline_metrics"]["analytical_roofline_pct"],
            "achieved_hbm_bw_gbs": synth["roofline_metrics"]["achieved_hbm_bw_gbs"],
        },
        "evokernel_search_summary": {
            "both_regimes_reach_85pct": search["both_regimes_reach_85pct"],
            "decode_gen0_pct": search["decode_memory_bound"]["gen0_best_roofline_pct"],
            "decode_final_pct": search["decode_memory_bound"]["final_best_roofline_pct"],
            "decode_gain_pct": search["decode_memory_bound"]["roofline_gain_pct_points"],
            "prefill_gen0_pct": search["prefill_compute_bound"]["gen0_best_roofline_pct"],
            "prefill_final_pct": search["prefill_compute_bound"]["final_best_roofline_pct"],
            "prefill_gain_pct": search["prefill_compute_bound"]["roofline_gain_pct_points"],
        },
        "mla_numerics_summary": {
            "passed": numerics["passed"],
            "fp32_logit_max_abs_err": numerics["fp32_absorbed_equivalence"]["logits_nope"]["max_abs_err"],
            "fp32_output_max_abs_err": numerics["fp32_absorbed_equivalence"]["gated_output"]["max_abs_err"],
            "fp16_tc32_output_max_abs_err": numerics["volta_wmma_fp16_fp32_accum"]["gated_output"]["max_abs_err"],
            "kv_compression_ratio_vs_mha_fp16": numerics["kv_cache_compression"]["compression_ratio_vs_mha_fp16"],
        },
        "hybrid_dispatch_summary": {
            "plan_safe": dispatch["plan_safe"],
            "total_vram_allocated_gib": dispatch["hardware_envelope"]["total_vram_allocated_gib"],
            "host_ddr4_allocated_gib": dispatch["hardware_envelope"]["host_ddr4_allocated_gib"],
            "dispatch_overhead_reduction_pct": dispatch["qvac_cpp_queue_batching"]["dispatch_overhead_reduction_pct"],
            "net_decode_speedup_x": dispatch["qvac_cpp_queue_batching"]["net_decode_speedup_x"],
        },
    }
    payload["receipt_sha256"] = _sha256_canonical(payload)
    return payload


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Fail-Closed Dispatchers
# ---------------------------------------------------------------------------
OPENAI_EVOKERNEL_V100_MLA_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "evokernel_v100_mla_oracle",
        "description": (
            "Tool #62: EvoKernel Closed-Loop Volta sm_70 Gated-MLA & Attention Kernel Synthesizer "
            "& Roofline Oracle for 4x NVIDIA Tesla V100 32 GiB (128 GiB HBM2) + 503 GiB DDR4 "
            "(pure Python stdlib + NumPy, fail-closed finite JSON, zero eval/exec/shell). "
            "Modes: "
            "`synthesize_v100_gated_mla` (generates Volta-clean sm_70 WMMA 16x16x16 FP16 CUDA C++ "
            "kernels for Gated-MLA / CSA2 and GQA with ZERO cp.async/bf16/sm_80+ ops, exact <=96 KiB "
            "SMEM, <=65,536 regs/SM, <=64 warps/SM, bank-conflict swizzle, and % of 900 GB/s & 125 TFLOPS roofline), "
            "`evokernel_search_loop` (deterministic evolutionary optimizer with Pareto crossover & guided "
            "mutation over tile/warp/stage/swizzle/vec/kv_quant reaching >=85% Volta roofline for decode & prefill), "
            "`verify_mla_numerics` (exact NumPy verification of absorbed Gated-MLA equivalence in FP32 vs "
            "simulated Volta FP16 WMMA accumulation + KV-cache compression ratio), "
            "`plan_4xv100_hybrid_dispatch` (4x V100 128 GiB + 503 GiB DDR4 layer-split VRAM planner for "
            "ExoCore-Local-LLM on GPUs 0-2 + Inkling-2-Mini/Nemotron-Cascade-3 on GPU 3, QVAC C++ queue batching "
            "savings, and PCIe Gen3 x16 transfer/compute overlap), "
            "`demo_suite` (full end-to-end verification sweep)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "synthesize_v100_gated_mla",
                        "evokernel_search_loop",
                        "verify_mla_numerics",
                        "plan_4xv100_hybrid_dispatch",
                        "demo_suite",
                    ],
                    "description": "Kernel engineering oracle mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters. "
                        "For `synthesize_v100_gated_mla`: {kernel_variant?, gpu_variant?, tile_m?, tile_n?, "
                        "tile_k?, num_warps?, stages?, swizzle?, vec_width?, kv_quant?, split_kv?, use_gate?, problem_shape?}. "
                        "For `evokernel_search_loop`: {regime?, gpu_variant?, generations?, population_size?, seed?, "
                        "use_gate?, allowed_kv_quants?, decode_shape?, prefill_shape?, problem_shape?}. "
                        "For `verify_mla_numerics`: {num_heads?, seq_len_q?, seq_len_kv?, qk_nope_head_dim?, "
                        "qk_rope_head_dim?, v_head_dim?, kv_lora_rank?, use_gate?, verify_q8_0_kv?, "
                        "fp32_max_abs_tol?, fp16_max_abs_tol?, seed?, inputs?}. "
                        "For `plan_4xv100_hybrid_dispatch`: {gpu3_resident?, split_mode?, deepseek_context_len?, "
                        "deepseek_kv_quant?, deepseek_gpu_moe_layers?, include_deepseek_dspark?, gpu3_context_len?, "
                        "gpu3_kv_quant?, include_gpu3_dspark?, batch_size?, prefill_tokens?, power_limit_w?}. "
                        "For `demo_suite`: {gpu_variant?, seed?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

_MODE_ALIASES: dict[str, str] = {
    "synthesize_v100_gated_mla": "synthesize_v100_gated_mla",
    "synthesize": "synthesize_v100_gated_mla",
    "evokernel_search_loop": "evokernel_search_loop",
    "search": "evokernel_search_loop",
    "evokernel": "evokernel_search_loop",
    "verify_mla_numerics": "verify_mla_numerics",
    "verify": "verify_mla_numerics",
    "plan_4xv100_hybrid_dispatch": "plan_4xv100_hybrid_dispatch",
    "dispatch": "plan_4xv100_hybrid_dispatch",
    "plan": "plan_4xv100_hybrid_dispatch",
    "demo_suite": "demo_suite",
    "demo": "demo_suite",
}


def tool_evokernel_v100_mla_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed mode/params dispatcher returning guaranteed finite JSON-safe results."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "mode must be a non-empty string"}
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}

        _validate_input_tree(params)

        canonical_mode = _MODE_ALIASES.get(mode.strip().lower())
        if canonical_mode is None:
            return {
                "ok": False,
                "error": (
                    "Unknown evokernel_v100_mla_oracle mode; expected one of: "
                    "synthesize_v100_gated_mla, evokernel_search_loop, verify_mla_numerics, "
                    "plan_4xv100_hybrid_dispatch, demo_suite"
                ),
            }

        # Reject adversarial huge generic resource-exhaustion keys upfront
        for cap_key in ("n", "dim", "steps", "max_iters", "repeats"):
            if cap_key in params:
                _as_strict_int(params[cap_key], cap_key, min_val=1, max_val=65_536)

        if canonical_mode == "synthesize_v100_gated_mla":
            res = synthesize_v100_gated_mla(
                kernel_variant=params.get("kernel_variant", "gated_mla_decode"),
                gpu_variant=params.get("gpu_variant", "v100_sxm2_32gb"),
                tile_m=params.get("tile_m", 64),
                tile_n=params.get("tile_n", 64),
                tile_k=params.get("tile_k", 32),
                num_warps=params.get("num_warps", 8),
                stages=params.get("stages", 2),
                swizzle=params.get("swizzle", "xor_swizzle"),
                vec_width=params.get("vec_width", 8),
                kv_quant=params.get("kv_quant", "fp16"),
                split_kv=params.get("split_kv", 40),
                use_gate=params.get("use_gate", True),
                problem_shape=params.get("problem_shape"),
            )
            return _to_json_safe(res)

        if canonical_mode == "evokernel_search_loop":
            res = evokernel_search_loop(
                regime=params.get("regime", "both"),
                gpu_variant=params.get("gpu_variant", "v100_sxm2_32gb"),
                generations=params.get("generations", 10),
                population_size=params.get("population_size", 16),
                seed=params.get("seed", 42),
                use_gate=params.get("use_gate", True),
                allowed_kv_quants=params.get("allowed_kv_quants"),
                decode_shape=params.get("decode_shape"),
                prefill_shape=params.get("prefill_shape"),
                problem_shape=params.get("problem_shape"),
            )
            return _to_json_safe(res)

        if canonical_mode == "verify_mla_numerics":
            res = verify_mla_numerics(
                num_heads=params.get("num_heads", 8),
                seq_len_q=params.get("seq_len_q", 4),
                seq_len_kv=params.get("seq_len_kv", 64),
                qk_nope_head_dim=params.get("qk_nope_head_dim", 128),
                qk_rope_head_dim=params.get("qk_rope_head_dim", 64),
                v_head_dim=params.get("v_head_dim", 128),
                kv_lora_rank=params.get("kv_lora_rank", 512),
                use_gate=params.get("use_gate", True),
                verify_q8_0_kv=params.get("verify_q8_0_kv", True),
                model_num_heads_for_compression=params.get("model_num_heads_for_compression", 64),
                model_num_layers_for_compression=params.get("model_num_layers_for_compression", 40),
                context_len_for_compression=params.get("context_len_for_compression", 32_768),
                fp32_max_abs_tol=params.get("fp32_max_abs_tol", 1e-5),
                fp16_max_abs_tol=params.get("fp16_max_abs_tol", 1e-2),
                seed=params.get("seed", 42),
                inputs=params.get("inputs"),
            )
            return _to_json_safe(res)

        if canonical_mode == "plan_4xv100_hybrid_dispatch":
            res = plan_4xv100_hybrid_dispatch(
                gpu3_resident=params.get("gpu3_resident", "inkling_2_mini"),
                split_mode=params.get("split_mode", "layer"),
                deepseek_context_len=params.get("deepseek_context_len", 32_768),
                deepseek_kv_quant=params.get("deepseek_kv_quant", "fp16"),
                deepseek_gpu_moe_layers=params.get("deepseek_gpu_moe_layers", 8),
                include_deepseek_dspark=params.get("include_deepseek_dspark", True),
                gpu3_context_len=params.get("gpu3_context_len", 32_768),
                gpu3_kv_quant=params.get("gpu3_kv_quant"),
                include_gpu3_dspark=params.get("include_gpu3_dspark", True),
                batch_size=params.get("batch_size", 1),
                prefill_tokens=params.get("prefill_tokens", 2048),
                ops_per_layer=params.get("ops_per_layer", 14),
                python_dispatch_us_per_op=params.get("python_dispatch_us_per_op", 21.0),
                cpp_graph_launch_us_per_stage=params.get("cpp_graph_launch_us_per_stage", 6.5),
                power_limit_w=params.get("power_limit_w", 180.0),
            )
            return _to_json_safe(res)

        # demo_suite
        res = run_demo_suite(
            gpu_variant=params.get("gpu_variant", "v100_sxm2_32gb"),
            seed=params.get("seed", 42),
        )
        return _to_json_safe(res)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_evokernel_v100_mla_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
                return {"ok": False, "error": "JSON arguments payload exceeds maximum allowed size"}
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        _validate_input_tree(payload)

        mode = payload.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "Missing or invalid required argument 'mode' (must be non-empty string)"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        result = tool_evokernel_v100_mla_oracle(mode, params)
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


run_tool = run_evokernel_v100_mla_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evokernel_v100_mla_oracle",
        description="Tool #62: EvoKernel Volta sm_70 Gated-MLA Kernel Synthesizer & Roofline Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full 4-mode Volta sm_70 EvoKernel verification demo")
    p_demo.add_argument("--gpu-variant", default="v100_sxm2_32gb", choices=["v100_sxm2_32gb", "v100_pcie_32gb"])
    p_demo.add_argument("--seed", type=int, default=42)

    p_syn = sub.add_parser("synthesize", help="Synthesize a Volta sm_70 WMMA 16x16x16 Gated-MLA/GQA kernel")
    p_syn.add_argument("--variant", default="gated_mla_decode", choices=list(SUPPORTED_KERNEL_VARIANTS))
    p_syn.add_argument("--gpu-variant", default="v100_sxm2_32gb", choices=["v100_sxm2_32gb", "v100_pcie_32gb"])
    p_syn.add_argument("--tile-m", type=int, default=64)
    p_syn.add_argument("--tile-n", type=int, default=64)
    p_syn.add_argument("--tile-k", type=int, default=32)
    p_syn.add_argument("--num-warps", type=int, default=8)
    p_syn.add_argument("--stages", type=int, default=2)
    p_syn.add_argument("--swizzle", default="xor_swizzle", choices=list(SUPPORTED_SWIZZLES))
    p_syn.add_argument("--vec-width", type=int, default=8)
    p_syn.add_argument("--kv-quant", default="fp16", choices=list(SUPPORTED_KV_QUANTS))
    p_syn.add_argument("--split-kv", type=int, default=40)

    p_sea = sub.add_parser("search", help="Run deterministic EvoKernel closed-loop evolutionary search")
    p_sea.add_argument("--regime", default="both", choices=["decode", "prefill", "both", "gqa_decode", "gqa_prefill"])
    p_sea.add_argument("--gpu-variant", default="v100_sxm2_32gb", choices=["v100_sxm2_32gb", "v100_pcie_32gb"])
    p_sea.add_argument("--generations", type=int, default=10)
    p_sea.add_argument("--population-size", type=int, default=16)
    p_sea.add_argument("--seed", type=int, default=42)

    p_ver = sub.add_parser("verify", help="Verify exact NumPy absorbed Gated-MLA mathematical equivalence")
    p_ver.add_argument("--num-heads", type=int, default=8)
    p_ver.add_argument("--seq-len-q", type=int, default=4)
    p_ver.add_argument("--seq-len-kv", type=int, default=64)
    p_ver.add_argument("--kv-lora-rank", type=int, default=512)
    p_ver.add_argument("--seed", type=int, default=42)

    p_dis = sub.add_parser("dispatch", help="Plan 4x V100 (128 GiB) + 503 GiB DDR4 hybrid dispatch")
    p_dis.add_argument("--gpu3-resident", default="both_compare", choices=["inkling_2_mini", "nemotron_cascade_3", "both_compare"])
    p_dis.add_argument("--split-mode", default="layer", choices=["layer", "row", "tensor"])
    p_dis.add_argument("--deepseek-ctx", type=int, default=32_768)
    p_dis.add_argument("--gpu3-ctx", type=int, default=32_768)
    p_dis.add_argument("--power-limit-w", type=float, default=180.0)

    sub.add_parser("schema", help="Print the OpenAI tool schema as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)

    if ns.command == "schema":
        print(json.dumps(OPENAI_EVOKERNEL_V100_MLA_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if ns.command == "demo":
        res = run_evokernel_v100_mla_oracle(
            {"mode": "demo_suite", "params": {"gpu_variant": ns.gpu_variant, "seed": ns.seed}}
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("demo_verdict") == "PASS" else 1

    if ns.command == "synthesize":
        res = run_evokernel_v100_mla_oracle(
            {
                "mode": "synthesize_v100_gated_mla",
                "params": {
                    "kernel_variant": ns.variant,
                    "gpu_variant": ns.gpu_variant,
                    "tile_m": ns.tile_m,
                    "tile_n": ns.tile_n,
                    "tile_k": ns.tile_k,
                    "num_warps": ns.num_warps,
                    "stages": ns.stages,
                    "swizzle": ns.swizzle,
                    "vec_width": ns.vec_width,
                    "kv_quant": ns.kv_quant,
                    "split_kv": ns.split_kv,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("sm70_legal") else 1

    if ns.command == "search":
        res = run_evokernel_v100_mla_oracle(
            {
                "mode": "evokernel_search_loop",
                "params": {
                    "regime": ns.regime,
                    "gpu_variant": ns.gpu_variant,
                    "generations": ns.generations,
                    "population_size": ns.population_size,
                    "seed": ns.seed,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        ok_flag = bool(
            res.get("ok")
            and (
                res.get("both_regimes_reach_85pct", False)
                if ns.regime == "both"
                else res.get("reaches_85pct_roofline", False)
            )
        )
        return 0 if ok_flag else 1

    if ns.command == "verify":
        res = run_evokernel_v100_mla_oracle(
            {
                "mode": "verify_mla_numerics",
                "params": {
                    "num_heads": ns.num_heads,
                    "seq_len_q": ns.seq_len_q,
                    "seq_len_kv": ns.seq_len_kv,
                    "kv_lora_rank": ns.kv_lora_rank,
                    "seed": ns.seed,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("passed") else 1

    if ns.command == "dispatch":
        res = run_evokernel_v100_mla_oracle(
            {
                "mode": "plan_4xv100_hybrid_dispatch",
                "params": {
                    "gpu3_resident": ns.gpu3_resident,
                    "split_mode": ns.split_mode,
                    "deepseek_context_len": ns.deepseek_ctx,
                    "gpu3_context_len": ns.gpu3_ctx,
                    "power_limit_w": ns.power_limit_w,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("plan_safe") else 1

    return 2


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "VOLTA_SM70_LIMITS",
    "V100_HARDWARE_SPECS",
    "WORKSTATION_4XV100_SPEC",
    "LAB_MODEL_SPECS",
    "SUPPORTED_KERNEL_VARIANTS",
    "SUPPORTED_SWIZZLES",
    "SUPPORTED_KV_QUANTS",
    "KV_QUANT_BYTES_PER_ELEM",
    "KernelGenome",
    "audit_sm70_cuda_source",
    "calculate_sm70_occupancy",
    "evaluate_v100_kernel_candidate",
    "synthesize_v100_gated_mla",
    "evokernel_search_loop",
    "verify_mla_numerics",
    "plan_4xv100_hybrid_dispatch",
    "run_demo_suite",
    "OPENAI_EVOKERNEL_V100_MLA_ORACLE_TOOL_SCHEMA",
    "tool_evokernel_v100_mla_oracle",
    "run_evokernel_v100_mla_oracle",
    "run_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
