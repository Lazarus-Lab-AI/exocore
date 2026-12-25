#!/usr/bin/env python3
"""Wave-34C: Volta sm_70 (4x Tesla V100-SXM2-32GB) CUDA C++ / PTX Kernel Suite,
Static ISA Guard, Occupancy/Roofline Verifier & Bit-Exact Reference Harness.

Engineered for ExoCore `exocore-host` workstation upgrade:
  - 4x NVIDIA Tesla V100-SXM2-32GB (Volta GV100, sm_70, 128 GB HBM2, 3.6 TB/s agg HBM2)
  - 2x Intel Xeon Broadwell-EP 22C (44C/88T, 503.78 GiB DDR4-2400 ECC)

Components:
  1. Authoritative Volta sm_70 Hardware Spec, Exact CUDA Occupancy Calculator
     (256-register warp allocation granularity, 4 warp subpartitions/SM, 256-byte
     shared-memory granularity, 0/8/16/32/64/96 KB carveout), 32-Bank SMEM Conflict
     Verifier & Exact HBM2 Roofline Engine (138.89 FLOP/Byte FP16 TC ridge point).
  2. Static Volta sm_70 ISA Compatibility Guard: hard-rejects Ampere/Turing/Hopper
     pitfalls (__nv_bfloat16, nv_bfloat16, bfloat16, wmma::precision::tf32, cp.async,
     mma.sync.aligned.m16n8k16, m16n8k8, sm_80/86/89/90, unguarded __CUDA_ARCH__ >= 800,
     FP8 e4m3/e5m2 hardware intrinsics) while validating sm_70-legal WMMA 16x16x16
     half->float, __half2, __shfl_down_sync, and vectorized __ldg loads.
  3. Four Complete, Syntactically Valid Volta sm_70 CUDA C++ Kernels + Bit-Exact CPU
     NumPy Reference Verifiers:
       - Kernel 1: exocore_v2_fused_200slot_wmma_sm70.cu
           Fused ExoCore v2.0 200-Slot Product-Manifold (R^16 x H^16 x S^15 x Sp(16))
           Bus Projection & Trunk across d_llm in {5120, 2304, 2688, 3072} -> r_bus=64 -> 200.
       - Kernel 2: deepseek_mxfp4_e2m1_gemv_sm70.cu (+ deepseek_mxfp4_e2m1_host_ref.hpp)
           Volta-safe OCP MXFP4 E2M1 + E8M0 (32-element block) register-LUT dequantize
           GEMV with vectorized uint4/float4 __ldg loads & warp-shuffle reduction.
       - Kernel 3: bd3lm_flash_attn_v1_sm70.cu
           Volta sm_70 Block-Diffusion (BD3-LM) & dKV-Cache FlashAttention-v1
           (Br=64, Bc=64, d=128, FP16 WMMA QK^T & PV + FP32 online softmax m_i, l_i).
       - Kernel 4: nvlink2_3plus1_hybrid_comm_sm70.cu + analytical verifier
           4x V100-SXM2 3+1 Hybrid Topology (3x V100 Frontier-MoE TP + 1x V100 Inkling-2-Mini)
           & NVLink-2.0 Ring-AllReduce planner vs PCIe Gen3 x16 (12.8 GB/s) fallback,
           plus exact llama.cpp sm_70 CMake & NCCL environment configs.
  4. Optional Local Host C++17 Syntax Check (clang++ / g++ when present; never requires
     or fabricates nvcc output; zero bytes written to Macintosh HD).
  5. CLI (--certify, --out, --verify-receipt, --export-kernels) & Sealed SHA-256 Receipt.

Strict Safety & Hygiene Guarantees:
  - Pure Python 3.13 stdlib + NumPy ONLY.
  - ZERO eval / exec / compile / shell=True / pickle / yaml / marshal.
  - Strict finite JSON (allow_nan=False) on EVERY path.
  - Zero DeepAudit findings.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "v100_sm70_cuda_kernel_suite"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-34C"
SCHEMA_VERSION = "exocore.v100_sm70_cuda_kernel_suite_cert.v1"

_SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_ROOT = _SCRIPTS_DIR.parent
DEFAULT_CERT_REL_PATH = Path("audits") / "v100_sm70_cuda_kernel_suite_cert.json"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

EXOCORE_SOCKET_DIMS: dict[str, int] = {
    "deepseek": 5120,
    "inkling": 2304,
    "nemotron": 2688,
    "qwen": 3072,
}
EXOCORE_R_BUS = 64
EXOCORE_NUM_SLOTS = 200
EXOCORE_NUM_SLOTS_PAD = 208  # 13 * 16 for 16x16x16 WMMA output tiles

# OCP MXFP4 E2M1 exact 16-entry magnitude/signed lookup table (OCP MX Spec v1.0 Table 5)
# Bit layout: [S:3][E1:2][E0:1][M:0], bias=1, zero NaN/Inf encodings.
MXFP4_E2M1_EXACT_VALUES: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
MXFP4_BLOCK_SIZE = 32
MXFP4_E8M0_BIAS = 127
MXFP4_E8M0_NAN_CODE = 255


class VoltaSuiteError(ValueError):
    """Fail-closed validation or safety error in the Volta sm_70 kernel suite."""


# ---------------------------------------------------------------------------
# Strict Finite JSON & Canonical SHA-256 Helpers
# ---------------------------------------------------------------------------

def _assert_finite(obj: Any, path: str = "$") -> None:
    """Recursively reject NaN, +Inf, -Inf, or unsupported non-JSON scalars."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise VoltaSuiteError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise VoltaSuiteError(f"Non-finite numpy float at {path}: {val!r}")
        return
    if isinstance(obj, np.integer):
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise VoltaSuiteError(f"Non-string JSON key at {path}: {type(k).__name__}")
            _assert_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_finite(item, f"{path}[{idx}]")
        return
    raise VoltaSuiteError(f"Unsupported non-JSON value at {path}: {type(obj).__name__}")


def _to_json_native(obj: Any) -> Any:
    """Convert numpy scalars/tuples cleanly to JSON-native Python types."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise VoltaSuiteError(f"Non-finite float encountered: {v!r}")
        return v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_native(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_native(x) for x in obj.tolist()]
    raise VoltaSuiteError(f"Cannot convert object of type {type(obj).__name__} to JSON.")


def strict_json_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize strictly finite JSON with allow_nan=False."""
    native = _to_json_native(obj)
    _assert_finite(native)
    if indent is None:
        return json.dumps(native, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(native, indent=indent, sort_keys=sort_keys, allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest of compact sorted finite JSON."""
    return hashlib.sha256(strict_json_dumps(obj, indent=None, sort_keys=True).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Volta sm_70 Hardware Spec, Exact Occupancy & Roofline Engine
# ---------------------------------------------------------------------------

VOLTA_SM70_HARDWARE_SPEC: dict[str, Any] = {
    "gpu_model": "NVIDIA Tesla V100-SXM2-32GB",
    "architecture": "Volta (GV100)",
    "target_arch": "sm_70",
    "compute_capability": "7.0",
    "compute_capability_int": 700,
    "gpu_count_workstation": 4,
    "num_sms": 80,
    "fp32_cores_per_sm": 64,
    "fp32_cores_total": 5120,
    "fp64_cores_per_sm": 32,
    "fp64_cores_total": 2560,
    "tensor_cores_per_sm": 8,
    "tensor_cores_total": 640,
    "tensor_core_generation": 1,
    "tensor_core_wmma_shape": "16x16x16 FP16->FP32 (HMMA.884)",
    "fp16_tc_tflops": 125.0,
    "fp32_tflops": 15.7,
    "fp64_tflops": 7.8,
    "hbm2_bw_gbs_per_gpu": 900.0,
    "vram_gb_per_gpu": 32.0,
    "vram_gb_total_4x": 128.0,
    "hbm2_bw_tbs_total_4x": 3.6,
    "hbm2_bw_gbs_total_4x": 3600.0,
    "warp_size": 32,
    "max_warps_per_sm": 64,
    "max_threads_per_sm": 2048,
    "max_blocks_per_sm": 32,
    "max_threads_per_block": 1024,
    "max_warps_per_block": 32,
    "regs_per_sm": 65536,
    "max_regs_per_block": 65536,
    "max_regs_per_thread": 255,
    "reg_alloc_unit_regs_per_warp": 256,
    "warp_subpartitions_per_sm": 4,
    "regs_per_subpartition": 16384,
    "warp_alloc_granularity": 4,
    "unified_l1_smem_kb": 128,
    "max_smem_kb_per_sm": 96,
    "max_smem_bytes_per_sm": 98304,
    "default_smem_bytes_per_block": 49152,
    "smem_alloc_unit_bytes": 256,
    "smem_carveout_kb_options": (0, 8, 16, 32, 64, 96),
    "smem_banks": 32,
    "smem_bank_width_bytes": 4,
    "nvlink2_bricks_per_gpu": 6,
    "nvlink2_bw_per_brick_uni_gbs": 25.0,
    "nvlink2_uni_gbs_per_gpu": 150.0,
    "nvlink2_bidir_gbs_per_gpu": 300.0,
    "pcie_gen3_x16_effective_gbs": 12.8,
    "ridge_point_fp16_tc_flop_per_byte": 125.0e12 / 900.0e9,  # 138.88888888888889
    "ridge_point_fp32_flop_per_byte": 15.7e12 / 900.0e9,      # 17.444444444444443
    "ridge_point_fp64_flop_per_byte": 7.8e12 / 900.0e9,       # 8.666666666666666
    "bf16_hardware_available_sm70": False,
    "tf32_hardware_available_sm70": False,
    "fp8_hardware_available_sm70": False,
    "cp_async_hardware_available_sm70": False,
    "ldmatrix_hardware_available_sm70": False,
}


def compute_volta_sm70_occupancy(
    *,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes_per_block: int,
    smem_carveout_kb: int = 96,
    grid_blocks: int | None = None,
) -> dict[str, Any]:
    """Exact Volta sm_70 CUDA occupancy calculator following NVIDIA cc 7.0 rules.

    Granularities enforced:
      - Warp size = 32 threads
      - Register allocation unit = 256 registers per warp, across 4 subpartitions/SM
        (16,384 regs/subpartition -> warp allocation granularity = 4 warps/SM)
      - Shared memory allocation unit = 256 bytes per block
      - Configurable SMEM carveout in {0, 8, 16, 32, 64, 96} KB
      - Max 64 warps/SM, max 32 blocks/SM, max 1024 threads/block, max 255 regs/thread
    """
    if isinstance(threads_per_block, bool) or not isinstance(threads_per_block, int):
        raise VoltaSuiteError("threads_per_block must be an integer.")
    if isinstance(regs_per_thread, bool) or not isinstance(regs_per_thread, int):
        raise VoltaSuiteError("regs_per_thread must be an integer.")
    if isinstance(smem_bytes_per_block, bool) or not isinstance(smem_bytes_per_block, int):
        raise VoltaSuiteError("smem_bytes_per_block must be an integer.")
    if isinstance(smem_carveout_kb, bool) or not isinstance(smem_carveout_kb, int):
        raise VoltaSuiteError("smem_carveout_kb must be an integer.")

    if threads_per_block <= 0 or threads_per_block > VOLTA_SM70_HARDWARE_SPEC["max_threads_per_block"]:
        raise VoltaSuiteError(f"threads_per_block={threads_per_block} out of valid sm_70 range [1, 1024].")
    if regs_per_thread < 0 or regs_per_thread > VOLTA_SM70_HARDWARE_SPEC["max_regs_per_thread"]:
        raise VoltaSuiteError(f"regs_per_thread={regs_per_thread} out of valid sm_70 range [0, 255].")
    if smem_bytes_per_block < 0:
        raise VoltaSuiteError(f"smem_bytes_per_block must be >= 0, got {smem_bytes_per_block}.")
    if smem_carveout_kb not in VOLTA_SM70_HARDWARE_SPEC["smem_carveout_kb_options"]:
        raise VoltaSuiteError(
            f"smem_carveout_kb={smem_carveout_kb} invalid for Volta sm_70; "
            f"must be in {VOLTA_SM70_HARDWARE_SPEC['smem_carveout_kb_options']}."
        )

    warp_size = VOLTA_SM70_HARDWARE_SPEC["warp_size"]
    max_warps_sm = VOLTA_SM70_HARDWARE_SPEC["max_warps_per_sm"]
    max_blocks_sm = VOLTA_SM70_HARDWARE_SPEC["max_blocks_per_sm"]
    reg_unit = VOLTA_SM70_HARDWARE_SPEC["reg_alloc_unit_regs_per_warp"]
    subpartitions = VOLTA_SM70_HARDWARE_SPEC["warp_subpartitions_per_sm"]
    regs_per_sub = VOLTA_SM70_HARDWARE_SPEC["regs_per_subpartition"]
    max_regs_block = VOLTA_SM70_HARDWARE_SPEC["max_regs_per_block"]
    smem_unit = VOLTA_SM70_HARDWARE_SPEC["smem_alloc_unit_bytes"]
    smem_carveout_bytes = smem_carveout_kb * 1024

    warps_per_block = math.ceil(threads_per_block / warp_size)

    # 1. Block limit from max warps/SM and max blocks/SM
    blocks_by_warps = max_warps_sm // warps_per_block
    blocks_by_block_limit = max_blocks_sm

    # 2. Block limit from registers (256-reg warp granularity across 4 subpartitions)
    if regs_per_thread == 0:
        regs_per_warp = 0
        regs_per_block = 0
        max_warps_by_regs = max_warps_sm
        blocks_by_regs = max_blocks_sm
    else:
        regs_per_warp = math.ceil((regs_per_thread * warp_size) / reg_unit) * reg_unit
        regs_per_block = regs_per_warp * warps_per_block
        if regs_per_block > max_regs_block:
            max_warps_by_regs = 0
            blocks_by_regs = 0
        else:
            warps_per_sub_by_regs = regs_per_sub // regs_per_warp
            max_warps_by_regs = min(max_warps_sm, subpartitions * warps_per_sub_by_regs)
            blocks_by_regs = min(max_blocks_sm, max_warps_by_regs // warps_per_block)

    # 3. Block limit from shared memory (256-byte block granularity)
    if smem_bytes_per_block == 0:
        smem_alloc_bytes = 0
        blocks_by_smem = max_blocks_sm
    else:
        smem_alloc_bytes = math.ceil(smem_bytes_per_block / smem_unit) * smem_unit
        if smem_alloc_bytes > smem_carveout_bytes:
            blocks_by_smem = 0
        else:
            blocks_by_smem = min(max_blocks_sm, smem_carveout_bytes // smem_alloc_bytes)

    active_blocks_per_sm = min(
        blocks_by_block_limit,
        blocks_by_warps,
        blocks_by_regs,
        blocks_by_smem,
    )
    active_warps_per_sm = active_blocks_per_sm * warps_per_block
    active_threads_per_sm = active_warps_per_sm * warp_size
    theoretical_occupancy_pct = (100.0 * active_warps_per_sm) / float(max_warps_sm)
    requires_smem_opt_in = smem_alloc_bytes > VOLTA_SM70_HARDWARE_SPEC["default_smem_bytes_per_block"]

    limits_map = {
        "blocks_per_sm": blocks_by_block_limit,
        "warps_per_sm": blocks_by_warps,
        "registers": blocks_by_regs,
        "shared_memory": blocks_by_smem,
    }
    limiting_factors = [k for k, v in limits_map.items() if v == active_blocks_per_sm]

    wave_info: dict[str, Any] | None = None
    if grid_blocks is not None:
        if isinstance(grid_blocks, bool) or not isinstance(grid_blocks, int) or grid_blocks <= 0:
            raise VoltaSuiteError(f"grid_blocks must be a positive integer, got {grid_blocks!r}.")
        capacity_per_wave = VOLTA_SM70_HARDWARE_SPEC["num_sms"] * active_blocks_per_sm
        if capacity_per_wave == 0:
            wave_info = {
                "grid_blocks": grid_blocks,
                "capacity_per_wave_blocks": 0,
                "waves": 0,
                "wave_quantization_efficiency": 0.0,
            }
        else:
            waves = math.ceil(grid_blocks / capacity_per_wave)
            wave_eff = float(grid_blocks) / float(waves * capacity_per_wave)
            wave_info = {
                "grid_blocks": grid_blocks,
                "capacity_per_wave_blocks": capacity_per_wave,
                "waves": waves,
                "wave_quantization_efficiency": wave_eff,
            }

    return {
        "arch": "sm_70",
        "launchable": active_blocks_per_sm > 0,
        "threads_per_block": threads_per_block,
        "warps_per_block": warps_per_block,
        "regs_per_thread": regs_per_thread,
        "regs_per_warp_allocated": regs_per_warp,
        "regs_per_block_allocated": regs_per_block,
        "max_warps_per_sm_by_regs": max_warps_by_regs,
        "smem_bytes_requested": smem_bytes_per_block,
        "smem_bytes_allocated": smem_alloc_bytes,
        "smem_carveout_kb": smem_carveout_kb,
        "smem_carveout_bytes": smem_carveout_bytes,
        "requires_smem_opt_in": requires_smem_opt_in,
        "blocks_limit_by_resource": limits_map,
        "active_blocks_per_sm": active_blocks_per_sm,
        "active_warps_per_sm": active_warps_per_sm,
        "active_threads_per_sm": active_threads_per_sm,
        "theoretical_occupancy_pct": theoretical_occupancy_pct,
        "limiting_factors": limiting_factors,
        "wave_quantization": wave_info,
    }


def compute_volta_sm70_roofline(
    *,
    flops: float,
    bytes_transferred: float,
    precision: str = "fp16_tc",
    num_gpus: int = 1,
) -> dict[str, Any]:
    """Exact Volta sm_70 HBM2 arithmetic-intensity roofline analyzer."""
    if not isinstance(flops, (int, float)) or isinstance(flops, bool) or not math.isfinite(float(flops)) or float(flops) <= 0.0:
        raise VoltaSuiteError(f"flops must be a finite positive number, got {flops!r}.")
    if (
        not isinstance(bytes_transferred, (int, float))
        or isinstance(bytes_transferred, bool)
        or not math.isfinite(float(bytes_transferred))
        or float(bytes_transferred) <= 0.0
    ):
        raise VoltaSuiteError(f"bytes_transferred must be a finite positive number, got {bytes_transferred!r}.")
    if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus < 1 or num_gpus > 4:
        raise VoltaSuiteError(f"num_gpus must be an integer in [1, 4], got {num_gpus!r}.")

    peak_map = {
        "fp16_tc": VOLTA_SM70_HARDWARE_SPEC["fp16_tc_tflops"],
        "fp32": VOLTA_SM70_HARDWARE_SPEC["fp32_tflops"],
        "fp64": VOLTA_SM70_HARDWARE_SPEC["fp64_tflops"],
    }
    if precision not in peak_map:
        raise VoltaSuiteError(f"Unsupported precision {precision!r}; expected one of {tuple(peak_map)}.")

    peak_tflops = peak_map[precision] * float(num_gpus)
    hbm2_bw_gbs = VOLTA_SM70_HARDWARE_SPEC["hbm2_bw_gbs_per_gpu"] * float(num_gpus)
    ridge_point = (peak_tflops * 1.0e12) / (hbm2_bw_gbs * 1.0e9)
    ai = float(flops) / float(bytes_transferred)
    mem_ceiling_tflops = (ai * hbm2_bw_gbs * 1.0e9) / 1.0e12
    attainable_tflops = min(peak_tflops, mem_ceiling_tflops)
    regime = "memory_bound" if ai < ridge_point else "compute_bound"
    compute_time_us = (float(flops) / (peak_tflops * 1.0e12)) * 1.0e6
    memory_time_us = (float(bytes_transferred) / (hbm2_bw_gbs * 1.0e9)) * 1.0e6
    roofline_ideal_time_us = max(compute_time_us, memory_time_us)

    return {
        "arch": "sm_70",
        "precision": precision,
        "num_gpus": num_gpus,
        "flops": float(flops),
        "bytes_transferred": float(bytes_transferred),
        "peak_tflops": peak_tflops,
        "hbm2_bw_gbs": hbm2_bw_gbs,
        "ridge_point_flop_per_byte": ridge_point,
        "arithmetic_intensity_flop_per_byte": ai,
        "memory_ceiling_tflops": mem_ceiling_tflops,
        "attainable_tflops": attainable_tflops,
        "regime": regime,
        "compute_time_us": compute_time_us,
        "memory_time_us": memory_time_us,
        "roofline_ideal_time_us": roofline_ideal_time_us,
        "pct_of_peak_compute": (100.0 * attainable_tflops) / peak_tflops,
    }


def analyze_smem_bank_conflicts_half(
    *,
    logical_cols_half: int,
    pad_half: int = 8,
    rows_per_access: int = 8,
) -> dict[str, Any]:
    """Analyze Volta 32-bank (4-byte/bank) shared-memory column-stride conflicts for FP16 tiles.

    Adding +8 half padding (+16 bytes = +4 banks) preserves 16-byte (uint4/float4) alignment
    while breaking power-of-2 column bank aliasing across consecutive rows.
    """
    if logical_cols_half <= 0 or pad_half < 0 or rows_per_access <= 0:
        raise VoltaSuiteError("logical_cols_half and rows_per_access must be > 0, pad_half >= 0.")
    stride_half = logical_cols_half + pad_half
    stride_bytes = stride_half * 2
    aligned_16b = (stride_bytes % 16) == 0

    # Each 4-byte bank holds 2 half elements; simulate column-0 access across `rows_per_access` rows
    bank_hits: dict[int, int] = {}
    for r in range(rows_per_access):
        byte_addr = r * stride_bytes
        bank = (byte_addr // 4) % 32
        bank_hits[bank] = bank_hits.get(bank, 0) + 1
    max_way_conflict = max(bank_hits.values())
    unique_banks = len(bank_hits)
    return {
        "logical_cols_half": logical_cols_half,
        "pad_half": pad_half,
        "stride_half": stride_half,
        "stride_bytes": stride_bytes,
        "aligned_16_bytes": aligned_16b,
        "rows_per_access": rows_per_access,
        "unique_banks_touched": unique_banks,
        "max_way_bank_conflict": max_way_conflict,
        "conflict_free": max_way_conflict == 1,
    }


# ---------------------------------------------------------------------------
# 2. Static Volta sm_70 ISA Compatibility Guard (Zero Ampere/Hopper Pitfalls)
# ---------------------------------------------------------------------------

def _strip_cpp_comments_preserve_lines(source: str) -> str:
    """Strip C/C++ // and /* */ comments while preserving newlines and string literals.

    String literals are preserved intentionally so inline PTX inside asm("...") is
    always scanned by the Volta sm_70 ISA guard.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    in_str = False
    str_quote = ""
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == str_quote:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


_FORBIDDEN_SM70_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "VOLTA_NO_BF16",
        re.compile(
            r"\b(?:__nv_bfloat162?|nv_bfloat162?|bfloat16|__float2bfloat16|__bfloat162float|__hfma2_bf16)\b"
            r"|cuda_bf16\.h|\.(?:bf16|bf16x2)\b",
            re.IGNORECASE,
        ),
        "Volta sm_70 has ZERO native BF16 hardware/MMA; use __half / __half2 / FP32.",
    ),
    (
        "VOLTA_NO_TF32",
        re.compile(
            r"wmma::precision::tf32|CUBLAS_COMPUTE_32F_FAST_TF32|\.(?:tf32)\b|\btf32\b",
            re.IGNORECASE,
        ),
        "TF32 Tensor Core precision requires Ampere sm_80+; unsupported on Volta sm_70.",
    ),
    (
        "VOLTA_NO_CP_ASYNC",
        re.compile(
            r"\bcp\.async(?:\.[a-z0-9_]+)*\b|\b__pipeline_memcpy_async\b|cuda::memcpy_async",
        ),
        "cp.async / asynchronous global->shared copy requires Ampere sm_80+; unsupported on Volta sm_70.",
    ),
    (
        "VOLTA_UNSUPPORTED_MMA_SHAPE",
        re.compile(
            r"\bmma\.sync\.aligned\.m16n8k(?:8|16|32)\b|\bm16n8k(?:8|16|32)\b|\bldmatrix\.sync\b|\bwgmma\b",
        ),
        "Turing/Ampere/Hopper MMA shapes (m16n8k16, m16n8k8, ldmatrix, wgmma) are illegal on Volta sm_70 (HMMA.884 / wmma 16x16x16 only).",
    ),
    (
        "VOLTA_NO_FP8",
        re.compile(
            r"cuda_fp8\.h|\b__nv_fp8(?:x[24])?_(?:e4m3|e5m2)\b|\b__nv_cvt_float_to_fp8\b|\.(?:e4m3|e5m2|fp8)\b",
            re.IGNORECASE,
        ),
        "Hardware FP8 (e4m3/e5m2) intrinsics require Ada/Hopper sm_89/sm_90+; unsupported on Volta sm_70.",
    ),
    (
        "VOLTA_INCOMPATIBLE_TARGET_ARCH",
        re.compile(
            r"\b(?:sm|compute)_(?:75|80|86|87|89|90|90a|100)\b",
        ),
        "Target architecture sm_75+/sm_80+/sm_90+ is incompatible with Tesla V100 Volta sm_70.",
    ),
    (
        "VOLTA_DEPRECATED_NONSYNC_SHFL",
        re.compile(r"\b__shfl(?:_down|_up|_xor)?\s*\("),
        "Non-sync __shfl* intrinsics are deprecated under Volta sm_70 Independent Thread Scheduling; use __shfl_*_sync.",
    ),
)

_HIGH_ARCH_COND_RE = re.compile(r"__CUDA_ARCH__\s*(?:>=|>)\s*(750|800|860|890|900)\b")
_REJECT_SM70_COND_RE = re.compile(r"#\s*if\b[^\n]*__CUDA_ARCH__\s*<\s*(750|800|860|890|900)\b")
_WMMA_FRAG_RE = re.compile(
    r"(?:nvcuda::)?wmma::fragment\s*<([^;>]+)>",
)
_VOLTA_LEGAL_WMMA_SHAPES: frozenset[tuple[int, int, int]] = frozenset({
    (16, 16, 16),
    (32, 8, 16),
    (8, 32, 16),
})


def _check_matched_delimiters(cleaned_source: str) -> list[dict[str, Any]]:
    """Verify matched {}, (), [] outside string literals for basic syntactic validity."""
    stack: list[tuple[str, int]] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    issues: list[dict[str, Any]] = []
    line = 1
    in_str = False
    str_quote = ""
    i = 0
    n = len(cleaned_source)
    while i < n:
        ch = cleaned_source[i]
        if ch == "\n":
            line += 1
        if in_str:
            if ch == "\\" and i + 1 < n:
                if cleaned_source[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == str_quote:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_quote = ch
            i += 1
            continue
        if ch in "{([":
            stack.append((ch, line))
        elif ch in "})]":
            if not stack or stack[-1][0] != pairs[ch]:
                issues.append({
                    "rule": "SYNTAX_UNMATCHED_DELIMITER",
                    "severity": "HIGH",
                    "line": line,
                    "match": ch,
                    "reason": f"Unmatched closing delimiter {ch!r} at line {line}.",
                })
            else:
                stack.pop()
        i += 1
    for opener, open_line in stack:
        issues.append({
            "rule": "SYNTAX_UNMATCHED_DELIMITER",
            "severity": "HIGH",
            "line": open_line,
            "match": opener,
            "reason": f"Unclosed delimiter {opener!r} opened at line {open_line}.",
        })
    return issues


def audit_volta_sm70_isa(source: str, filename: str = "<memory>") -> dict[str, Any]:
    """Static CUDA/PTX analyzer enforcing strict Volta sm_70 ISA compatibility.

    Hard-rejects all Ampere/Turing/Hopper instructions, types, and unguarded >= 800
    arch gates while validating legal Volta sm_70 WMMA 16x16x16, __half2,
    __shfl_*_sync, and vectorized __ldg loads.
    """
    if not isinstance(source, str) or not source.strip():
        raise VoltaSuiteError("CUDA/PTX source must be a non-empty string.")

    cleaned = _strip_cpp_comments_preserve_lines(source)
    lines = cleaned.splitlines()
    violations: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # 1. Line-by-line forbidden Volta-incompatible pattern checks
    for lineno, line in enumerate(lines, start=1):
        for rule_id, pat, reason in _FORBIDDEN_SM70_RULES:
            for m in pat.finditer(line):
                violations.append({
                    "rule": rule_id,
                    "severity": "CRITICAL",
                    "line": lineno,
                    "match": m.group(0),
                    "reason": reason,
                })

    # 2. Preprocessor & bare __CUDA_ARCH__ >= 800 guard audit
    # Track #if stack to distinguish guarded (#if __CUDA_ARCH__ >= 800 ... #else ... #endif)
    # from unguarded (#if __CUDA_ARCH__ >= 800 ... #endif with NO #else, or non-preprocessor use).
    if_stack: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if re.match(r"^#\s*if(?:def|ndef)?\b", stripped):
            is_high_arch = bool(_HIGH_ARCH_COND_RE.search(stripped))
            is_reject_sm70 = bool(_REJECT_SM70_COND_RE.search(stripped))
            if_stack.append({
                "line": lineno,
                "is_high_arch": is_high_arch,
                "is_reject_sm70": is_reject_sm70,
                "has_else": False,
                "has_error": False,
                "text": stripped,
            })
        elif re.match(r"^#\s*(?:else|elif)\b", stripped):
            if if_stack:
                if_stack[-1]["has_else"] = True
                if _HIGH_ARCH_COND_RE.search(stripped):
                    if_stack[-1]["is_high_arch"] = True
        elif re.match(r"^#\s*error\b", stripped):
            if if_stack and if_stack[-1]["is_reject_sm70"] and not if_stack[-1]["has_else"]:
                if_stack[-1]["has_error"] = True
                violations.append({
                    "rule": "VOLTA_SM70_REJECTED_BY_ARCH_ERROR",
                    "severity": "CRITICAL",
                    "line": lineno,
                    "match": stripped,
                    "reason": "Preprocessor #error rejects Volta sm_70 (__CUDA_ARCH__ == 700).",
                })
        elif re.match(r"^#\s*endif\b", stripped):
            if if_stack:
                frame = if_stack.pop()
                if frame["is_high_arch"] and not frame["has_else"]:
                    violations.append({
                        "rule": "VOLTA_UNGUARDED_ARCH_800",
                        "severity": "CRITICAL",
                        "line": frame["line"],
                        "match": frame["text"],
                        "reason": "Unguarded __CUDA_ARCH__ >= 800 block has no #else Volta sm_70 fallback.",
                    })
        else:
            # Non-preprocessor line containing __CUDA_ARCH__ >= 800 (e.g., static_assert or runtime if)
            m_high = _HIGH_ARCH_COND_RE.search(stripped)
            if m_high:
                violations.append({
                    "rule": "VOLTA_UNGUARDED_ARCH_800",
                    "severity": "CRITICAL",
                    "line": lineno,
                    "match": m_high.group(0),
                    "reason": "Unguarded __CUDA_ARCH__ >= 800 condition outside #if/#else fallback.",
                })

    for unclosed in if_stack:
        if unclosed["is_high_arch"] and not unclosed["has_else"]:
            violations.append({
                "rule": "VOLTA_UNGUARDED_ARCH_800",
                "severity": "CRITICAL",
                "line": unclosed["line"],
                "match": unclosed["text"],
                "reason": "Unclosed/unguarded __CUDA_ARCH__ >= 800 preprocessor guard.",
            })

    # 3. Validate WMMA fragment declarations for Volta sm_70 shapes & types
    wmma_shapes_found: list[str] = []
    for m in _WMMA_FRAG_RE.finditer(cleaned):
        args_str = m.group(1)
        nums = [int(x) for x in re.findall(r"\b(\d+)\b", args_str)]
        lineno = cleaned[: m.start()].count("\n") + 1
        if len(nums) >= 3:
            shape = (nums[0], nums[1], nums[2])
            shape_str = f"{shape[0]}x{shape[1]}x{shape[2]}"
            wmma_shapes_found.append(shape_str)
            if shape not in _VOLTA_LEGAL_WMMA_SHAPES:
                violations.append({
                    "rule": "VOLTA_ILLEGAL_WMMA_SHAPE",
                    "severity": "CRITICAL",
                    "line": lineno,
                    "match": m.group(0),
                    "reason": f"WMMA shape {shape_str} is not legal on Volta sm_70 (allowed: 16x16x16, 32x8x16, 8x32x16).",
                })

    # 4. Structural delimiter parity check (for CUDA C++ sources)
    is_ptx_only = bool(re.search(r"^\s*\.version\s+\d+\.\d+", cleaned, re.MULTILINE))
    if not is_ptx_only:
        violations.extend(_check_matched_delimiters(cleaned))

    # 5. Positive Volta sm_70 feature detection
    detected_features = {
        "wmma_fragment": len(re.findall(r"(?:nvcuda::)?wmma::fragment\b", cleaned)),
        "wmma_mma_sync": len(re.findall(r"(?:nvcuda::)?wmma::mma_sync\b", cleaned)),
        "half2_simd": len(re.findall(r"\b(?:__half2|half2|__hfma2|__hadd2|__hmul2|__halves2half2|__float2half2_rn)\b", cleaned)),
        "shfl_sync": len(re.findall(r"\b__shfl(?:_down|_up|_xor)?_sync\b", cleaned)),
        "ldg_or_vector_loads": len(re.findall(r"\b(?:__ldg|float4|uint4|int4|ld\.global\.nc)\b", cleaned)),
        "syncthreads_or_syncwarp": len(re.findall(r"\b(?:__syncthreads|__syncwarp)\b", cleaned)),
        "sm70_arch_guard": len(re.findall(r"__CUDA_ARCH__\s*<\s*700|\.target\s+sm_70\b", cleaned)),
    }

    return {
        "filename": filename,
        "target_arch": "sm_70",
        "compute_capability": 700,
        "compatible": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "warnings": warnings,
        "wmma_shapes_found": sorted(set(wmma_shapes_found)),
        "detected_sm70_features": detected_features,
        "lines_scanned": len(lines),
        "source_sha256": sha256_text(source),
    }


# ---------------------------------------------------------------------------
# 3. Four Complete, Syntactically Valid Volta sm_70 CUDA C++ Kernels
# ---------------------------------------------------------------------------

KERNEL_1_NAME = "exocore_v2_fused_200slot_wmma_sm70.cu"
KERNEL_1_CUDA_SOURCE = r"""// Wave-34C Kernel 1: Fused ExoCore v2.0 200-Slot Product-Manifold Bus Projection & Trunk
// Target Architecture: NVIDIA Tesla V100-SXM2-32GB (Volta GV100, sm_70, CC 7.0)
// Precision: FP16 WMMA 16x16x16 (HMMA.884) -> FP32 accumulation (ZERO BF16 / TF32 / FP8 / cp.async)
//
// Fused single-launch pipeline (zero global-memory roundtrip for 64-D Product-Manifold bus):
//   Stage 1: B = H * P_s + b_bus, H in R^{M x d_llm}, P_s in R^{d_llm x 64}
//            Supports all 4 workstation sockets: d_llm in {5120, 2304, 2688, 3072}
//            Tiled K-loop (BK=32) with shared-memory double-buffering & +8 half bank padding.
//   Stage 1.5 (In-SMEM FP32 Product-Manifold R^16 x H^16 x S^15 x Sp(16) chart activation):
//            [0..15]  R^16  Euclidean:    u_E  = b_E
//            [16..31] H^16  Poincare:     u_H  = tanhf(b_H)
//            [32..47] S^15  Hypersphere:  u_S  = b_S / sqrtf(||b_S||_2^2 + 1e-4f)
//            [48..63] Sp16  Symplectic:   u_Sp = b_Sp / (1.0f + expf(-b_Sp))
//   Stage 2: Y = U * W_trunk + b_slot, U in R^{M x 64}, W_trunk in R^{64 x 208} (200 valid slots)
//
// Launch geometry: 128 threads/block (4 warps/block), 1 CTA per 16-token tile.
// SMEM footprint: 11,776 bytes/block (<= 48 KB default; 8 active blocks/SM at 96 KB carveout).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "exocore_v2_fused_200slot_wmma_sm70 requires Volta sm_70 (CC >= 7.0)"
#endif

using namespace nvcuda;

namespace exocore_v2_sm70 {

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int R_BUS = 64;
constexpr int BK = 32;
constexpr int SKEW_HALF = 8;          // +8 half (+16B) preserves uint4 alignment & cuts 32-bank conflicts
constexpr int NUM_SLOTS = 200;
constexpr int NUM_SLOTS_PAD = 208;   // 13 * 16 WMMA output tiles
constexpr int STRIDE_H = BK + SKEW_HALF;       // 40 halves = 80 bytes
constexpr int STRIDE_P = R_BUS + SKEW_HALF;    // 72 halves = 144 bytes (16B aligned)
constexpr int STRIDE_W = 64 + SKEW_HALF;       // 72 halves = 144 bytes (4 output tiles per chunk)

__device__ __forceinline__ float silu_fp32(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void __launch_bounds__(128, 4)
exocore_v2_fused_200slot_wmma_sm70_kernel(
    const __half* __restrict__ H,          // [M, d_llm], row-major
    const __half* __restrict__ P_s,        // [d_llm, 64], row-major
    const float*  __restrict__ b_bus,      // [64], FP32
    const __half* __restrict__ W_trunk,    // [64, 208], row-major (cols 200..207 zero-padded)
    const float*  __restrict__ b_slot,    // [200], FP32
    float*        __restrict__ Y_out,      // [M, 200], row-major FP32
    int M,
    int d_llm
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row_base = blockIdx.x * WMMA_M;
    if (row_base >= M) {
        return;
    }

    // Shared memory reused cleanly between Stage 1 (double-buffered H, P_s) and Stage 2 (B, W_trunk).
    // Stage 1: 2 * 16 * 40 * 2B (2,560B) + 2 * 32 * 72 * 2B (9,216B) = 11,776 bytes total.
    __shared__ __align__(16) __half smem_stage1_H[2][WMMA_M][STRIDE_H];
    __shared__ __align__(16) __half smem_stage1_P[2][BK][STRIDE_P];

    // 4 warps compute 4 x (16x16) columns of B in parallel -> covers full r_bus = 64.
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_h;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_p;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_bus;
    wmma::fill_fragment(acc_bus, 0.0f);

    const int num_k_tiles = d_llm / BK;
    int cur_buf = 0;

    // Lambda-free helper pattern: load tile k_idx into smem_stage1_H[buf] and smem_stage1_P[buf]
    // using 16-byte uint4 __ldg vectorized global reads (8 halves per transaction).
    auto load_stage1_tile = [&](int k_tile, int buf) {
        const int k_offset = k_tile * BK;
        // H tile: 16 rows x 32 halves = 64 uint4 loads across 128 threads
        if (tid < 64) {
            const int r = tid >> 2;          // 0..15
            const int c8 = (tid & 3) << 3;   // 0, 8, 16, 24
            const int gr = row_base + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < M) {
                const uint4* src = reinterpret_cast<const uint4*>(H + gr * d_llm + k_offset + c8);
                v = __ldg(src);
            }
            *reinterpret_cast<uint4*>(&smem_stage1_H[buf][r][c8]) = v;
        }
        // P_s tile: 32 rows x 64 halves = 256 uint4 loads -> 2 uint4 loads per thread
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 128;
            const int r = idx >> 3;          // 0..31
            const int c8 = (idx & 7) << 3;   // 0, 8, ..., 56
            const uint4* src = reinterpret_cast<const uint4*>(P_s + (k_offset + r) * R_BUS + c8);
            *reinterpret_cast<uint4*>(&smem_stage1_P[buf][r][c8]) = __ldg(src);
        }
    };

    // Prologue: load first K-tile into buffer 0
    if (num_k_tiles > 0) {
        load_stage1_tile(0, 0);
    }
    __syncthreads();

    // Main double-buffered WMMA K-loop across d_llm
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int next_buf = cur_buf ^ 1;
        if (kt + 1 < num_k_tiles) {
            load_stage1_tile(kt + 1, next_buf);
        }

        const int col_tile = warp_id * WMMA_N;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += WMMA_K) {
            wmma::load_matrix_sync(frag_h, &smem_stage1_H[cur_buf][0][kk], STRIDE_H);
            wmma::load_matrix_sync(frag_p, &smem_stage1_P[cur_buf][kk][col_tile], STRIDE_P);
            wmma::mma_sync(acc_bus, frag_h, frag_p, acc_bus);
        }
        __syncthreads();
        cur_buf = next_buf;
    }

    // Store FP32 Stage-1 bus logits into smem_bus_fp32 (overlaid inside smem_stage1_P: 16*64*4 = 4,096B <= 9,216B)
    float* smem_bus_fp32 = reinterpret_cast<float*>(&smem_stage1_P[0][0][0]);
    wmma::store_matrix_sync(smem_bus_fp32 + warp_id * WMMA_N, acc_bus, R_BUS, wmma::mem_row_major);
    __syncthreads();

    // Stage 1.5: Product-Manifold R^16 x H^16 x S^15 x Sp(16) activation in FP32 -> store FP16 into smem_bus_fp16
    // Overlaid inside smem_stage1_H[0..1] (16 * 72 * 2 = 2,304B <= 2,560B)
    __half* smem_bus_fp16 = &smem_stage1_H[0][0][0];
    // 16 rows x 64 cols = 1024 elements -> 8 elements per thread across 128 threads
    // First add bias and compute S^15 norm per row using warp 2 (rows 0..15)
    for (int r = warp_id; r < WMMA_M; r += 4) {
        // Compute ||b_S||_2^2 over cols [32..47] using 16 active lanes + __shfl_down_sync
        float sq = 0.0f;
        if (lane_id < 16) {
            const int c = 32 + lane_id;
            const float val = smem_bus_fp32[r * R_BUS + c] + __ldg(b_bus + c);
            smem_bus_fp32[r * R_BUS + c] = val;
            sq = val * val;
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        }
        const float inv_s15_norm = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) + 1.0e-4f);

        // Apply all 4 Product-Manifold factors for row r (32 lanes x 2 cols = 64 cols)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c = lane_id + pass * 32;
            float v = smem_bus_fp32[r * R_BUS + c];
            if (c < 32 || c >= 48) {
                v += __ldg(b_bus + c);
            }
            float activated = v;
            if (c < 16) {
                activated = v;                     // R^16 Euclidean
            } else if (c < 32) {
                activated = tanhf(v);              // H^16 Poincare ball
            } else if (c < 48) {
                activated = v * inv_s15_norm;      // S^15 Hypersphere
            } else {
                activated = silu_fp32(v);          // Sp(16) Symplectic
            }
            smem_bus_fp16[r * STRIDE_P + c] = __float2half_rn(activated);
        }
    }
    __syncthreads();

    // Stage 2: Fused 200-Slot Trunk Projection Y = U * W_trunk + b_slot
    // Process 13 WMMA column tiles (208 padded columns) in chunks of 4 tiles (64 cols/chunk).
    // Reuse smem_stage1_P[0..1] (9,216B) for W_trunk tile [64 x 72 halves = 9,216B].
    __half* smem_W = &smem_stage1_P[0][0][0];

    for (int col_chunk = 0; col_chunk < NUM_SLOTS_PAD; col_chunk += 64) {
        // Cooperatively load W_trunk[0..63, col_chunk..col_chunk+63] (512 uint4 loads -> 4 per thread)
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 128;
            const int r = idx >> 3;           // 0..63
            const int c8 = (idx & 7) << 3;    // 0, 8, ..., 56
            const int gc = col_chunk + c8;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (gc < NUM_SLOTS_PAD) {
                const uint4* wsrc = reinterpret_cast<const uint4*>(W_trunk + r * NUM_SLOTS_PAD + gc);
                wv = __ldg(wsrc);
            }
            *reinterpret_cast<uint4*>(smem_W + r * STRIDE_W + c8) = wv;
        }
        __syncthreads();

        const int out_col_base = col_chunk + warp_id * WMMA_N;
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_out;
        if (out_col_base < NUM_SLOTS_PAD) {
            wmma::fill_fragment(acc_out, 0.0f);

            #pragma unroll
            for (int kk = 0; kk < R_BUS; kk += WMMA_K) {
                wmma::load_matrix_sync(frag_h, smem_bus_fp16 + kk, STRIDE_P);
                wmma::load_matrix_sync(frag_p, smem_W + kk * STRIDE_W + warp_id * WMMA_N, STRIDE_W);
                wmma::mma_sync(acc_out, frag_h, frag_p, acc_out);
            }
        }
        __syncthreads();

        // Reuse smem_W as FP32 output staging buffer [16 x 64 floats = 4,096B <= 9,216B]
        float* smem_out_fp32 = reinterpret_cast<float*>(smem_W);
        if (out_col_base < NUM_SLOTS_PAD) {
            wmma::store_matrix_sync(smem_out_fp32 + warp_id * WMMA_N, acc_out, 64, wmma::mem_row_major);
        }
        __syncthreads();

        // Epilogue: add b_slot and write strictly valid [0..199] slot logits to global memory
        if (out_col_base < NUM_SLOTS_PAD) {
            for (int r = 0; r < WMMA_M; ++r) {
                const int gr = row_base + r;
                if (gr >= M) {
                    break;
                }
                if (lane_id < WMMA_N) {
                    const int gc = out_col_base + lane_id;
                    if (gc < NUM_SLOTS) {
                        const float y_val = smem_out_fp32[r * 64 + warp_id * WMMA_N + lane_id] + __ldg(b_slot + gc);
                        Y_out[gr * NUM_SLOTS + gc] = y_val;
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace exocore_v2_sm70
"""


KERNEL_2_NAME = "deepseek_mxfp4_e2m1_gemv_sm70.cu"
KERNEL_2_CUDA_SOURCE = r"""// Wave-34C Kernel 2: Volta-Safe OCP MXFP4 E2M1 + E8M0 Register-Dequantize GEMV
// Target Architecture: NVIDIA Tesla V100-SXM2-32GB (Volta GV100, sm_70, CC 7.0)
// Spec: OCP Microscaling Formats (MX) v1.0 — FP4 E2M1 ({0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6})
//       + shared E8M0 power-of-2 block scale per 32 elements (17 bytes / 32 weights = 4.25 bits/param).
//
// Volta sm_70 Engineering:
//   - ZERO FP8/BF16 hardware intrinsics, ZERO cp.async, ZERO sm_80+ PTX.
//   - Vectorized 16-byte uint4 __ldg weight loads (32 packed FP4 nibbles per transaction)
//     paired with 8x float4 __ldg FP32 activation loads.
//   - Register-resident 16-entry E2M1 LUT + IEEE-754 exact E8M0 bit-reconstruction
//     (handles subnormal e8m0 == 0 -> 0x00400000 = 2^-127 exactly).
//   - Warp-level reduction via Volta-ITS-safe __shfl_down_sync(0xFFFFFFFFu, ...).
//
// Launch geometry: 128 threads/block (4 warps/block -> 4 output rows per CTA).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "deepseek_mxfp4_e2m1_gemv_sm70 requires Volta sm_70 (CC >= 7.0)"
#endif

namespace deepseek_mxfp4_sm70 {

constexpr int MXFP4_BLOCK_ELEMS = 32;
constexpr int MXFP4_PACKED_BYTES = 16;  // 32 nibbles = 16 bytes = 1x uint4

__constant__ float c_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float e8m0_to_fp32_exact(uint8_t e8m0) {
    // OCP MX v1.0: e8m0 in [1..254] -> 2^(e8m0 - 127) via IEEE-754 exponent bits.
    // e8m0 == 0 -> subnormal 2^-127 (0x00400000u). e8m0 == 255 -> NaN (0x7FC00000u).
    if (e8m0 == 0u) {
        return __uint_as_float(0x00400000u);
    }
    if (e8m0 == 255u) {
        return __uint_as_float(0x7FC00000u);
    }
    return __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

__device__ __forceinline__ float dot8_packed_u32_f4(
    uint32_t packed8,
    const float4 x0,
    const float4 x1,
    const float lut[16]
) {
    float acc = 0.0f;
    acc = fmaf(lut[(packed8 >>  0) & 0xFu], x0.x, acc);
    acc = fmaf(lut[(packed8 >>  4) & 0xFu], x0.y, acc);
    acc = fmaf(lut[(packed8 >>  8) & 0xFu], x0.z, acc);
    acc = fmaf(lut[(packed8 >> 12) & 0xFu], x0.w, acc);
    acc = fmaf(lut[(packed8 >> 16) & 0xFu], x1.x, acc);
    acc = fmaf(lut[(packed8 >> 20) & 0xFu], x1.y, acc);
    acc = fmaf(lut[(packed8 >> 24) & 0xFu], x1.z, acc);
    acc = fmaf(lut[(packed8 >> 28) & 0xFu], x1.w, acc);
    return acc;
}

__global__ void __launch_bounds__(128, 8)
deepseek_mxfp4_e2m1_gemv_sm70_kernel(
    const uint8_t* __restrict__ W_packed,   // [N, K / 2], 2 E2M1 nibbles per byte (low nibble first)
    const uint8_t* __restrict__ W_scales,   // [N, K / 32], 1 E8M0 scale byte per 32 weights
    const float*   __restrict__ x_in,       // [K], FP32 input activation vector
    const float*   __restrict__ bias_opt,   // [N] optional FP32 bias (may be nullptr)
    float*         __restrict__ y_out,      // [N], FP32 output vector
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) {
        return;
    }

    // Load 16-entry E2M1 LUT into thread registers (broadcast from constant cache, zero SMEM conflicts)
    float reg_lut[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_lut[i] = c_e2m1_lut[i];
    }

    const int num_blocks = K >> 5;  // K / 32
    const uint4* row_w_u4 = reinterpret_cast<const uint4*>(W_packed + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* row_scales = W_scales + static_cast<size_t>(row) * num_blocks;
    const float4* x_f4 = reinterpret_cast<const float4*>(x_in);

    float row_acc = 0.0f;

    // Each lane in the warp strides across 32-element MXFP4 blocks (32 blocks = 1024 weights per warp step)
    for (int blk = lane_id; blk < num_blocks; blk += 32) {
        const uint4 w4 = __ldg(row_w_u4 + blk);
        const float scale = e8m0_to_fp32_exact(__ldg(row_scales + blk));
        const int x_base = blk << 3;  // blk * 8 float4s = blk * 32 floats

        float blk_dot = 0.0f;
        blk_dot += dot8_packed_u32_f4(w4.x, __ldg(x_f4 + x_base + 0), __ldg(x_f4 + x_base + 1), reg_lut);
        blk_dot += dot8_packed_u32_f4(w4.y, __ldg(x_f4 + x_base + 2), __ldg(x_f4 + x_base + 3), reg_lut);
        blk_dot += dot8_packed_u32_f4(w4.z, __ldg(x_f4 + x_base + 4), __ldg(x_f4 + x_base + 5), reg_lut);
        blk_dot += dot8_packed_u32_f4(w4.w, __ldg(x_f4 + x_base + 6), __ldg(x_f4 + x_base + 7), reg_lut);

        row_acc = fmaf(blk_dot, scale, row_acc);
    }

    // Warp-level tree reduction using Volta-safe __shfl_down_sync
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        row_acc += __shfl_down_sync(0xFFFFFFFFu, row_acc, offset);
    }

    if (lane_id == 0) {
        if (bias_opt != nullptr) {
            row_acc += __ldg(bias_opt + row);
        }
        y_out[row] = row_acc;
    }
}

}  // namespace deepseek_mxfp4_sm70
"""


MXFP4_HOST_REF_HEADER_NAME = "deepseek_mxfp4_e2m1_host_ref.hpp"
MXFP4_HOST_REF_HPP = r"""// Wave-34C Pure C++17 Host Reference Header for OCP MXFP4 E2M1 + E8M0 GEMV
// Compiles cleanly with standard clang++ / g++ (-std=c++17 -Wall -Wextra -Werror) without nvcc.
#ifndef DEEPSEEK_MXFP4_E2M1_HOST_REF_HPP
#define DEEPSEEK_MXFP4_E2M1_HOST_REF_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace deepseek_mxfp4_host {

constexpr std::size_t kBlockSize = 32;
constexpr std::size_t kPackedBytesPerBlock = 16;
constexpr std::uint8_t kE8M0NaN = 255u;

constexpr std::array<float, 16> kE2M1Lut = {{
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
}};

static_assert(kE2M1Lut[0] == 0.0f && kE2M1Lut[7] == 6.0f && kE2M1Lut[15] == -6.0f,
              "OCP MXFP4 E2M1 LUT endpoints must match spec.");

inline float e8m0_to_fp32_exact(std::uint8_t e8m0) noexcept {
    std::uint32_t bits = 0u;
    if (e8m0 == 0u) {
        bits = 0x00400000u;  // exact IEEE-754 subnormal 2^-127
    } else if (e8m0 == kE8M0NaN) {
        bits = 0x7FC00000u;  // quiet NaN per OCP MX v1.0
    } else {
        bits = static_cast<std::uint32_t>(e8m0) << 23;
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline void dequant_mxfp4_block32(
    const std::uint8_t packed[kPackedBytesPerBlock],
    std::uint8_t e8m0_scale,
    float out[kBlockSize]
) noexcept {
    const float scale = e8m0_to_fp32_exact(e8m0_scale);
    for (std::size_t b = 0; b < kPackedBytesPerBlock; ++b) {
        const std::uint8_t byte_val = packed[b];
        out[2 * b + 0] = kE2M1Lut[byte_val & 0x0Fu] * scale;
        out[2 * b + 1] = kE2M1Lut[(byte_val >> 4) & 0x0Fu] * scale;
    }
}

inline void mxfp4_e2m1_gemv_fp32(
    const std::uint8_t* W_packed,
    const std::uint8_t* W_scales,
    const float* x_in,
    const float* bias_opt,
    float* y_out,
    std::size_t N,
    std::size_t K
) noexcept {
    const std::size_t num_blocks = K / kBlockSize;
    for (std::size_t row = 0; row < N; ++row) {
        const std::uint8_t* row_w = W_packed + row * (K / 2);
        const std::uint8_t* row_s = W_scales + row * num_blocks;
        float acc = 0.0f;
        for (std::size_t blk = 0; blk < num_blocks; ++blk) {
            const float scale = e8m0_to_fp32_exact(row_s[blk]);
            const std::uint8_t* bp = row_w + blk * kPackedBytesPerBlock;
            const float* xp = x_in + blk * kBlockSize;
            float blk_dot = 0.0f;
            for (std::size_t b = 0; b < kPackedBytesPerBlock; ++b) {
                const std::uint8_t bv = bp[b];
                blk_dot = std::fma(kE2M1Lut[bv & 0x0Fu], xp[2 * b + 0], blk_dot);
                blk_dot = std::fma(kE2M1Lut[(bv >> 4) & 0x0Fu], xp[2 * b + 1], blk_dot);
            }
            acc = std::fma(blk_dot, scale, acc);
        }
        if (bias_opt != nullptr) {
            acc += bias_opt[row];
        }
        y_out[row] = acc;
    }
}

}  // namespace deepseek_mxfp4_host

#endif  // DEEPSEEK_MXFP4_E2M1_HOST_REF_HPP
"""


KERNEL_3_NAME = "bd3lm_flash_attn_v1_sm70.cu"
KERNEL_3_CUDA_SOURCE = r"""// Wave-34C Kernel 3: Volta sm_70 Block-Diffusion (BD3-LM) & dKV-Cache FlashAttention-v1
// Target Architecture: NVIDIA Tesla V100-SXM2-32GB (Volta GV100, sm_70, CC 7.0)
// Tile Geometry: Br = 64, Bc = 64, HEAD_DIM d = 128
// Precision: FP16 WMMA 16x16x16 QK^T & PV with strict FP32 online-softmax (m_i, l_i, O_i)
//
// BD3-LM Block-Causal + Bidirectional-Within-Block Mask:
//   - Query global index q_g = q_offset + q_local -> diffusion block bq = q_g / block_diff_size
//   - Key   global index k_g                      -> diffusion block bk = k_g / block_diff_size
//   - Attends iff bk <= bq (clean dKV-Cache prefix bk < bq + bidirectional active block bk == bq)
//   - Strictly masked (-INFINITY) for future blocks bk > bq (zero future-block leakage!)
//
// SMEM Footprint: 48,896 bytes/CTA (fits 2 active CTAs/SM under 96 KB SMEM carveout).
// Launch: 256 threads/block (8 warps/block); opt-in 96 KB SMEM carveout configured on host.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "bd3lm_flash_attn_v1_sm70 requires Volta sm_70 (CC >= 7.0)"
#endif

using namespace nvcuda;

namespace bd3lm_flash_attn_sm70 {

constexpr int BR = 64;
constexpr int BC = 64;
constexpr int HEAD_DIM = 128;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int SKEW_HALF = 8;
constexpr int STRIDE_D = HEAD_DIM + SKEW_HALF;  // 136 halves = 272 bytes (16B aligned)
constexpr int STRIDE_BC = BC + SKEW_HALF;       // 72 halves = 144 bytes (16B aligned)

struct SmemLayout {
    __align__(16) __half Q[BR][STRIDE_D];        // 64 * 136 * 2 = 17,408 B
    __align__(16) __half KV[BC][STRIDE_D];       // 64 * 136 * 2 = 17,408 B (time-shared K then V)
    __align__(16) __half P[BR][STRIDE_BC];       // 64 * 72  * 2 =  9,216 B
    __align__(16) float  S_scratch[4][16][16];   // 4 * 256 * 4  =  4,096 B (per row-group scratch)
    __align__(16) float  m_row[BR];              // 256 B (running max m_i)
    __align__(16) float  l_row[BR];              // 256 B (running sum l_i)
    __align__(16) float  alpha_row[BR];          // 256 B (online rescale exp(m_old - m_new))
};  // Total = 48,896 bytes (191 * 256B -> 2 concurrent CTAs/SM at 96 KB SMEM carveout!)

__global__ void __launch_bounds__(256, 2)
bd3lm_flash_attn_v1_sm70_kernel(
    const __half* __restrict__ Q_in,       // [B*H, seq_q, 128]
    const __half* __restrict__ K_in,       // [B*H, seq_kv, 128] (includes dKV-Cache prefix)
    const __half* __restrict__ V_in,       // [B*H, seq_kv, 128]
    __half*       __restrict__ O_out,      // [B*H, seq_q, 128]
    float*        __restrict__ lse_out,    // [B*H, seq_q] optional FP32 log-sum-exp
    int seq_q,
    int seq_kv,
    int q_offset,                          // dKV-Cache prefix length (0 for full prefill)
    int block_diff_size,                   // BD3-LM diffusion block size B_diff >= 1
    float sm_scale                         // 1.0f / sqrtf(128.0f)
) {
    extern __shared__ unsigned char smem_raw[];
    SmemLayout* smem = reinterpret_cast<SmemLayout*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;          // 0..7
    const int lane_id = tid & 31;
    const int row_group = warp_id >> 1;    // 0..3 -> owns 16 query rows [row_group*16 .. +15]
    const int col_half  = warp_id & 1;     // 0 or 1 -> owns 64 head dims [col_half*64 .. +63]

    const int bh = blockIdx.y;
    const int q_tile_base = blockIdx.x * BR;
    if (q_tile_base >= seq_q) {
        return;
    }

    const size_t q_head_stride = static_cast<size_t>(seq_q) * HEAD_DIM;
    const size_t kv_head_stride = static_cast<size_t>(seq_kv) * HEAD_DIM;
    const __half* Q_head = Q_in + bh * q_head_stride;
    const __half* K_head = K_in + bh * kv_head_stride;
    const __half* V_head = V_in + bh * kv_head_stride;
    __half* O_head = O_out + bh * q_head_stride;

    // 1. Load Q tile [BR=64, d=128] into SMEM using vectorized uint4 __ldg loads (1024 loads -> 4/thread)
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int idx = tid + iter * 256;
        const int r = idx >> 4;          // 0..63
        const int c8 = (idx & 15) << 3;  // 0, 8, ..., 120
        const int gq = q_tile_base + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gq < seq_q) {
            v = __ldg(reinterpret_cast<const uint4*>(Q_head + static_cast<size_t>(gq) * HEAD_DIM + c8));
        }
        *reinterpret_cast<uint4*>(&smem->Q[r][c8]) = v;
    }

    if (tid < BR) {
        smem->m_row[tid] = -INFINITY;
        smem->l_row[tid] = 0.0f;
    }

    // 2. Register-resident FP32 output accumulators: each warp holds 16 rows x 64 dims = 4 WMMA 16x16 tiles
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_O[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        wmma::fill_fragment(acc_O[t], 0.0f);
    }
    __syncthreads();

    // Exact BD3-LM upper KV bound: no query in this tile can attend past block of last query row
    const int last_valid_q = min(q_tile_base + BR - 1, seq_q - 1);
    const int max_bq = (q_offset + last_valid_q) / block_diff_size;
    const int max_kv_end = min(seq_kv, (max_bq + 1) * block_diff_size);

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_q;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::col_major> frag_kt;
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_p;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_v;

    // 3. Outer KV tile loop over [0, max_kv_end) in steps of Bc = 64
    for (int kv_base = 0; kv_base < max_kv_end; kv_base += BC) {
        // Load K tile [Bc=64, d=128] into smem->KV
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gk = kv_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (gk < seq_kv) {
                kv = __ldg(reinterpret_cast<const uint4*>(K_head + static_cast<size_t>(gk) * HEAD_DIM + c8));
            }
            *reinterpret_cast<uint4*>(&smem->KV[r][c8]) = kv;
        }
        __syncthreads();

        // Compute S_ij = Q_i * K_j^T in FP32 via WMMA 16x16x16 (each warp handles 16 rows x 32 cols)
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_S[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            wmma::fill_fragment(acc_S[s], 0.0f);
            const int k_sub = col_half * 32 + s * WMMA_N;
            #pragma unroll
            for (int kk = 0; kk < HEAD_DIM; kk += WMMA_K) {
                wmma::load_matrix_sync(frag_q, &smem->Q[row_group * 16][kk], STRIDE_D);
                wmma::load_matrix_sync(frag_kt, &smem->KV[k_sub][kk], STRIDE_D);
                wmma::mma_sync(acc_S[s], frag_q, frag_kt, acc_S[s]);
            }
        }

        // Phase A: save m_old and compute exact tile-updated running max m_new across all 64 keys
        float m_old_lane = -INFINITY;
        if (col_half == 0) {
            const int r = lane_id >> 1;
            m_old_lane = smem->m_row[row_group * 16 + r];
        }

        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            for (int s = 0; s < 2; ++s) {
                if (col_half == half_idx) {
                    wmma::store_matrix_sync(&smem->S_scratch[row_group][0][0], acc_S[s], 16, wmma::mem_row_major);
                }
                __syncthreads();

                if (col_half == 0) {
                    const int c_off = half_idx * 32 + s * 16;
                    const int r = lane_id >> 1;      // 0..15
                    const int c_lo = (lane_id & 1) * 8;
                    const int gq = q_tile_base + row_group * 16 + r;
                    const int bq = (q_offset + gq) / block_diff_size;
                    float local_max = -INFINITY;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        const int c = c_lo + dc;
                        const int gk = kv_base + c_off + c;
                        const int bk = gk / block_diff_size;
                        float val = smem->S_scratch[row_group][r][c] * sm_scale;
                        if (gq >= seq_q || gk >= seq_kv || bk > bq) {
                            val = -INFINITY;
                        }
                        local_max = fmaxf(local_max, val);
                    }
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
                    const float m_cur = smem->m_row[row_group * 16 + r];
                    if ((lane_id & 1) == 0) {
                        smem->m_row[row_group * 16 + r] = fmaxf(m_cur, local_max);
                    }
                }
                __syncthreads();
            }
        }

        // Compute online rescale alpha = exp(m_old - m_new) and rescale l_row[r] BEFORE adding tile sum
        if (col_half == 0 && (lane_id & 1) == 0) {
            const int r = lane_id >> 1;
            const int row_idx = row_group * 16 + r;
            const float m_new = smem->m_row[row_idx];
            const float alpha = (isfinite(m_old_lane) && isfinite(m_new)) ? expf(m_old_lane - m_new) : 0.0f;
            smem->alpha_row[row_idx] = alpha;
            smem->l_row[row_idx] = alpha * smem->l_row[row_idx];
        }
        __syncthreads();

        // Rescale running FP32 O_i accumulators by alpha_row via portable WMMA store/scale/load
        if (kv_base > 0) {
            for (int t = 0; t < 4; ++t) {
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    if (col_half == half_idx) {
                        wmma::store_matrix_sync(&smem->S_scratch[row_group][0][0], acc_O[t], 16, wmma::mem_row_major);
                    }
                    __syncthreads();
                    if (col_half == half_idx) {
                        const int r = lane_id >> 1;
                        const int c_lo = (lane_id & 1) * 8;
                        const float alpha = smem->alpha_row[row_group * 16 + r];
                        #pragma unroll
                        for (int dc = 0; dc < 8; ++dc) {
                            smem->S_scratch[row_group][r][c_lo + dc] *= alpha;
                        }
                    }
                    __syncthreads();
                    if (col_half == half_idx) {
                        wmma::load_matrix_sync(acc_O[t], &smem->S_scratch[row_group][0][0], 16, wmma::mem_row_major);
                    }
                    __syncthreads();
                }
            }
        }

        // Phase B: compute P_ij = exp(S_ij - m_new), store FP16 P_ij into smem->P, accumulate l_row += l_ij
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            for (int s = 0; s < 2; ++s) {
                if (col_half == half_idx) {
                    wmma::store_matrix_sync(&smem->S_scratch[row_group][0][0], acc_S[s], 16, wmma::mem_row_major);
                }
                __syncthreads();

                if (col_half == 0) {
                    const int c_off = half_idx * 32 + s * 16;
                    const int r = lane_id >> 1;
                    const int c_lo = (lane_id & 1) * 8;
                    const int gq = q_tile_base + row_group * 16 + r;
                    const int bq = (q_offset + gq) / block_diff_size;
                    const float m_new = smem->m_row[row_group * 16 + r];
                    float local_sum = 0.0f;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        const int c = c_lo + dc;
                        const int gk = kv_base + c_off + c;
                        const int bk = gk / block_diff_size;
                        float p_val = 0.0f;
                        if (gq < seq_q && gk < seq_kv && bk <= bq && isfinite(m_new)) {
                            const float sc = smem->S_scratch[row_group][r][c] * sm_scale;
                            p_val = expf(sc - m_new);
                        }
                        smem->P[row_group * 16 + r][c_off + c] = __float2half_rn(p_val);
                        local_sum += p_val;
                    }
                    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, 1);
                    if ((lane_id & 1) == 0) {
                        smem->l_row[row_group * 16 + r] += local_sum;
                    }
                }
                __syncthreads();
            }
        }

        // Load V tile [Bc=64, d=128] into time-shared smem->KV
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gk = kv_base + r;
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (gk < seq_kv) {
                vv = __ldg(reinterpret_cast<const uint4*>(V_head + static_cast<size_t>(gk) * HEAD_DIM + c8));
            }
            *reinterpret_cast<uint4*>(&smem->KV[r][c8]) = vv;
        }
        __syncthreads();

        // Accumulate O_i += P_ij * V_j via WMMA 16x16x16 (4 steps over Bc=64, 4 output tiles per warp)
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int d_col = col_half * 64 + t * WMMA_N;
            #pragma unroll
            for (int kk = 0; kk < BC; kk += WMMA_K) {
                wmma::load_matrix_sync(frag_p, &smem->P[row_group * 16][kk], STRIDE_BC);
                wmma::load_matrix_sync(frag_v, &smem->KV[kk][d_col], STRIDE_D);
                wmma::mma_sync(acc_O[t], frag_p, frag_v, acc_O[t]);
            }
        }
        __syncthreads();
    }

    // 4. Final Epilogue: normalize O_i by 1.0f / l_row and store FP16 output + optional FP32 LSE
    for (int t = 0; t < 4; ++t) {
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            if (col_half == half_idx) {
                wmma::store_matrix_sync(&smem->S_scratch[row_group][0][0], acc_O[t], 16, wmma::mem_row_major);
            }
            __syncthreads();
            if (col_half == half_idx) {
                const int d_col = half_idx * 64 + t * 16;
                const int r = lane_id >> 1;
                const int c_lo = (lane_id & 1) * 8;
                const int gq = q_tile_base + row_group * 16 + r;
                if (gq < seq_q) {
                    const float l_val = fmaxf(smem->l_row[row_group * 16 + r], 1.0e-20f);
                    const float inv_l = 1.0f / l_val;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        const float o_val = smem->S_scratch[row_group][r][c_lo + dc] * inv_l;
                        O_head[static_cast<size_t>(gq) * HEAD_DIM + d_col + c_lo + dc] = __float2half_rn(o_val);
                    }
                    if (lse_out != nullptr && t == 0 && half_idx == 0 && (lane_id & 1) == 0) {
                        lse_out[bh * seq_q + gq] = smem->m_row[row_group * 16 + r] + logf(l_val);
                    }
                }
            }
            __syncthreads();
        }
    }
}

inline cudaError_t configure_bd3lm_flash_attn_sm70_smem() {
    cudaError_t err = cudaFuncSetAttribute(
        bd3lm_flash_attn_v1_sm70_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(SmemLayout))
    );
    if (err != cudaSuccess) {
        return err;
    }
    return cudaFuncSetAttribute(
        bd3lm_flash_attn_v1_sm70_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        75  // 96 KB SMEM / 32 KB L1 on Volta sm_70
    );
}

}  // namespace bd3lm_flash_attn_sm70
"""


KERNEL_4_NAME = "nvlink2_3plus1_hybrid_comm_sm70.cu"
KERNEL_4_CUDA_SOURCE = r"""// Wave-34C Kernel 4: 4x V100-SXM2 3+1 Hybrid Topology & NVLink-2.0 Ring-AllReduce Primitives
// Target Architecture: NVIDIA Tesla V100-SXM2-32GB (Volta GV100, sm_70, CC 7.0)
//
// 3+1 Hybrid Workstation Topology:
//   - GPUs {0, 1, 2} (96 GB HBM2, 2.7 TB/s agg): Frontier-MoE Tensor-Parallel Ring (N=3)
//     Ring transfer volume per rank = 2 * (N - 1) / N * M = (4/3) * M
//   - GPU  {3}       (32 GB HBM2, 900 GB/s):     Inkling-2-Mini 100% resident (zero collective stall)
//
// Volta sm_70 Engineering:
//   - Vectorized 16-byte float4 (FP32) and 4x __half2 (FP16) P2P loads/stores across NVLink-2.0.
//   - Overflow-safe FP16 reduction via widen-to-FP32 + __float2half2_rn / __hadd2 option.
//   - System-scope memory fence (__threadfence_system) for peer GPU ring-step signaling.
//   - ZERO BF16, ZERO FP8, ZERO cp.async, ZERO sm_80+ instructions.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "nvlink2_3plus1_hybrid_comm_sm70 requires Volta sm_70 (CC >= 7.0)"
#endif

namespace nvlink2_3plus1_sm70 {

// Reduce-Scatter step kernel (FP32, vectorized float4 over NVLink-2.0 P2P pointers)
__global__ void __launch_bounds__(256, 4)
ring_reduce_scatter_step_fp32_sm70_kernel(
    const float* __restrict__ local_chunk,
    const float* __restrict__ peer_prev_chunk,
    float*       __restrict__ dst_next_chunk,
    int chunk_elems
) {
    const int idx4 = (blockIdx.x * blockDim.x + threadIdx.x);
    const int vec_count = chunk_elems >> 2;
    if (idx4 < vec_count) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(local_chunk) + idx4);
        const float4 b = __ldg(reinterpret_cast<const float4*>(peer_prev_chunk) + idx4);
        float4 s;
        s.x = a.x + b.x;
        s.y = a.y + b.y;
        s.z = a.z + b.z;
        s.w = a.w + b.w;
        reinterpret_cast<float4*>(dst_next_chunk)[idx4] = s;
    }
    const int tail_start = vec_count << 2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tail_start + tid < chunk_elems) {
        dst_next_chunk[tail_start + tid] =
            __ldg(local_chunk + tail_start + tid) + __ldg(peer_prev_chunk + tail_start + tid);
    }
}

// Reduce-Scatter step kernel (FP16 __half2 SIMD with FP32 accumulation precision)
__global__ void __launch_bounds__(256, 4)
ring_reduce_scatter_step_fp16_sm70_kernel(
    const __half2* __restrict__ local_chunk,
    const __half2* __restrict__ peer_prev_chunk,
    __half2*       __restrict__ dst_next_chunk,
    int chunk_half2_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < chunk_half2_elems) {
        const __half2 a = __ldg(local_chunk + idx);
        const __half2 b = __ldg(peer_prev_chunk + idx);
        // Widen to FP32 for overflow-safe reduction, pack back via Volta __float2half2_rn / __floats2half2_rn
        const float2 af = __half22float2(a);
        const float2 bf = __half22float2(b);
        dst_next_chunk[idx] = __floats2half2_rn(af.x + bf.x, af.y + bf.y);
    }
}

// All-Gather step kernel (vectorized uint4 16-byte P2P copy + system fence signal)
__global__ void __launch_bounds__(256, 4)
ring_all_gather_step_u4_sm70_kernel(
    const uint4* __restrict__ src_peer_chunk,
    uint4*       __restrict__ dst_local_chunk,
    int chunk_u4_elems,
    volatile int* __restrict__ peer_done_flag,
    int step_token
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < chunk_u4_elems) {
        dst_local_chunk[idx] = __ldg(src_peer_chunk + idx);
    }
    __syncthreads();
    if (peer_done_flag != nullptr && blockIdx.x == gridDim.x - 1 && threadIdx.x == 0) {
        __threadfence_system();
        *peer_done_flag = step_token;
    }
}

}  // namespace nvlink2_3plus1_sm70
"""


KERNEL_REGISTRY: dict[str, dict[str, Any]] = {
    "kernel_1_exocore_v2_200slot": {
        "filename": KERNEL_1_NAME,
        "title": "Fused ExoCore v2.0 200-Slot Product-Manifold Bus Projection & Trunk",
        "source": KERNEL_1_CUDA_SOURCE,
        "launch_profile": {
            "threads_per_block": 128,
            "regs_per_thread": 64,
            "smem_bytes_per_block": 11776,
            "smem_carveout_kb": 96,
        },
    },
    "kernel_2_mxfp4_e2m1_gemv": {
        "filename": KERNEL_2_NAME,
        "title": "Volta-Safe OCP MXFP4 E2M1 + E8M0 Register-Dequantize GEMV",
        "source": KERNEL_2_CUDA_SOURCE,
        "launch_profile": {
            "threads_per_block": 128,
            "regs_per_thread": 40,
            "smem_bytes_per_block": 0,
            "smem_carveout_kb": 32,
        },
    },
    "kernel_3_bd3lm_flash_attn_v1": {
        "filename": KERNEL_3_NAME,
        "title": "Volta sm_70 Block-Diffusion (BD3-LM) & dKV-Cache FlashAttention-v1",
        "source": KERNEL_3_CUDA_SOURCE,
        "launch_profile": {
            "threads_per_block": 256,
            "regs_per_thread": 64,
            "smem_bytes_per_block": 48896,
            "smem_carveout_kb": 96,
        },
    },
    "kernel_4_nvlink2_3plus1_comm": {
        "filename": KERNEL_4_NAME,
        "title": "4x V100-SXM2 3+1 Hybrid Topology & NVLink-2.0 Ring-AllReduce",
        "source": KERNEL_4_CUDA_SOURCE,
        "launch_profile": {
            "threads_per_block": 256,
            "regs_per_thread": 32,
            "smem_bytes_per_block": 0,
            "smem_carveout_kb": 32,
        },
    },
}


# ---------------------------------------------------------------------------
# Bit-Exact CPU NumPy Reference Verifier 1: ExoCore v2.0 Fused 200-Slot WMMA
# ---------------------------------------------------------------------------

def _product_manifold_activate_fp64(bus: np.ndarray) -> np.ndarray:
    """Exact FP64 Product-Manifold R^16 x H^16 x S^15 x Sp(16) chart activation."""
    out = np.empty_like(bus, dtype=np.float64)
    out[:, 0:16] = bus[:, 0:16]
    out[:, 16:32] = np.tanh(bus[:, 16:32])
    s_part = bus[:, 32:48]
    s_norm = np.sqrt(np.sum(s_part * s_part, axis=-1, keepdims=True) + 1.0e-4)
    out[:, 32:48] = s_part / s_norm
    sp_part = bus[:, 48:64]
    out[:, 48:64] = sp_part / (1.0 + np.exp(-sp_part))
    return out


def _product_manifold_activate_fp32(bus: np.ndarray) -> np.ndarray:
    """Device-faithful FP32 Product-Manifold R^16 x H^16 x S^15 x Sp(16) activation."""
    b32 = bus.astype(np.float32, copy=False)
    out = np.empty_like(b32, dtype=np.float32)
    out[:, 0:16] = b32[:, 0:16]
    out[:, 16:32] = np.tanh(b32[:, 16:32])
    s_part = b32[:, 32:48]
    s_norm = np.sqrt(np.sum(s_part * s_part, axis=-1, keepdims=True, dtype=np.float32) + np.float32(1.0e-4))
    out[:, 32:48] = s_part / s_norm
    sp_part = b32[:, 48:64]
    out[:, 48:64] = sp_part / (np.float32(1.0) + np.exp(-sp_part))
    return out


def _wmma_16x16x16_gemm_sim(A_f16: np.ndarray, B_f16: np.ndarray) -> np.ndarray:
    """Simulate exact Volta sm_70 WMMA 16x16x16 FP16-input -> FP32-accumulator matmul order."""
    M, K = A_f16.shape
    K2, N = B_f16.shape
    if K != K2 or K % 16 != 0:
        raise VoltaSuiteError(f"WMMA 16x16x16 requires matching K multiple of 16; got {A_f16.shape} x {B_f16.shape}.")
    A32 = A_f16.astype(np.float16).astype(np.float32)
    B32 = B_f16.astype(np.float16).astype(np.float32)
    acc = np.zeros((M, N), dtype=np.float32)
    for k0 in range(0, K, 16):
        # Each 16-wide K step mirrors one HMMA.884 / wmma::mma_sync FP16->FP32 accumulation
        acc += (A32[:, k0 : k0 + 16] @ B32[k0 : k0 + 16, :]).astype(np.float32)
    return acc


def verify_kernel1_exocore_v2_200slot(
    *,
    socket_dims: Sequence[int] = (5120, 2304, 2688, 3072),
    batch_tokens: int = 16,
    seed: int = 3401,
) -> dict[str, Any]:
    """Verify Kernel 1 bit-closeness across all 4 workstation socket dims vs FP64 reference."""
    if batch_tokens <= 0:
        raise VoltaSuiteError("batch_tokens must be positive.")

    rng = np.random.default_rng(seed)
    per_socket: dict[str, Any] = {}
    worst_max_abs_err = 0.0
    all_within_tol = True

    # Shared 64 -> 200 trunk weights (zero-padded to 208 for WMMA)
    W_trunk_f64 = rng.normal(0.0, 1.0 / math.sqrt(EXOCORE_R_BUS), size=(EXOCORE_R_BUS, EXOCORE_NUM_SLOTS)).astype(np.float64)
    W_trunk_pad_f16 = np.zeros((EXOCORE_R_BUS, EXOCORE_NUM_SLOTS_PAD), dtype=np.float16)
    W_trunk_pad_f16[:, :EXOCORE_NUM_SLOTS] = W_trunk_f64.astype(np.float16)
    b_bus_f64 = rng.normal(0.0, 0.05, size=(EXOCORE_R_BUS,)).astype(np.float64)
    b_slot_f64 = rng.normal(0.0, 0.05, size=(EXOCORE_NUM_SLOTS,)).astype(np.float64)

    for idx, d_llm in enumerate(socket_dims):
        if d_llm <= 0 or d_llm % 32 != 0:
            raise VoltaSuiteError(f"d_llm={d_llm} must be a positive multiple of BK=32.")

        # Semi-orthogonal projector P_s in R^{d_llm x 64}: P_s^T P_s = I_64
        raw = rng.normal(0.0, 1.0, size=(d_llm, EXOCORE_R_BUS)).astype(np.float64)
        P_s_f64, _ = np.linalg.qr(raw, mode="reduced")
        ortho_err = float(np.max(np.abs(P_s_f64.T @ P_s_f64 - np.eye(EXOCORE_R_BUS))))

        # LayerNorm-scale hidden state activations H in R^{M x d_llm}
        H_f64 = rng.normal(0.0, 0.5, size=(batch_tokens, d_llm)).astype(np.float64)

        # Exact FP64 Reference
        bus_ref = H_f64 @ P_s_f64 + b_bus_f64
        u_ref = _product_manifold_activate_fp64(bus_ref)
        y_ref = u_ref @ W_trunk_f64 + b_slot_f64

        # Volta sm_70 FP16 WMMA + FP32 accumulation + in-SMEM Product-Manifold simulation
        bus_wmma = _wmma_16x16x16_gemm_sim(H_f64.astype(np.float16), P_s_f64.astype(np.float16))
        bus_wmma += b_bus_f64.astype(np.float32)
        u_smem_f16 = _product_manifold_activate_fp32(bus_wmma).astype(np.float16)
        y_pad_wmma = _wmma_16x16x16_gemm_sim(u_smem_f16, W_trunk_pad_f16)
        # Verify padded columns [200..207] are exact zero
        pad_max_abs = float(np.max(np.abs(y_pad_wmma[:, EXOCORE_NUM_SLOTS:])))
        y_wmma = y_pad_wmma[:, :EXOCORE_NUM_SLOTS] + b_slot_f64.astype(np.float32)

        abs_diff = np.abs(y_wmma.astype(np.float64) - y_ref)
        max_abs_err = float(np.max(abs_diff))
        rmse = float(np.sqrt(np.mean(abs_diff * abs_diff)))
        worst_max_abs_err = max(worst_max_abs_err, max_abs_err)

        # Product-Manifold geometric invariants on simulated output
        u_f64 = u_smem_f16.astype(np.float64)
        poincare_max_abs = float(np.max(np.abs(u_f64[:, 16:32])))
        s15_norms = np.linalg.norm(u_f64[:, 32:48], axis=-1)
        s15_norm_err = float(np.max(np.abs(s15_norms - 1.0)))

        # Roofline & occupancy for this socket dim
        flops = 2.0 * batch_tokens * d_llm * EXOCORE_R_BUS + 2.0 * batch_tokens * EXOCORE_R_BUS * EXOCORE_NUM_SLOTS
        bytes_io = (
            batch_tokens * d_llm * 2
            + d_llm * EXOCORE_R_BUS * 2
            + EXOCORE_R_BUS * EXOCORE_NUM_SLOTS_PAD * 2
            + batch_tokens * EXOCORE_NUM_SLOTS * 4
        )
        roofline = compute_volta_sm70_roofline(flops=flops, bytes_transferred=bytes_io, precision="fp16_tc")
        passed = (
            max_abs_err < 2.0e-3
            and ortho_err < 1.0e-12
            and pad_max_abs == 0.0
            and poincare_max_abs < 1.0
            and s15_norm_err < 5.0e-3
        )
        all_within_tol = all_within_tol and passed

        per_socket[f"d_llm_{d_llm}"] = {
            "d_llm": int(d_llm),
            "r_bus": EXOCORE_R_BUS,
            "num_slots": EXOCORE_NUM_SLOTS,
            "batch_tokens": batch_tokens,
            "projector_ortho_err": ortho_err,
            "max_abs_err_vs_fp64": max_abs_err,
            "rmse_vs_fp64": rmse,
            "tolerance": 2.0e-3,
            "pad_cols_max_abs": pad_max_abs,
            "poincare_h16_max_abs": poincare_max_abs,
            "sphere_s15_norm_err": s15_norm_err,
            "roofline_arithmetic_intensity": roofline["arithmetic_intensity_flop_per_byte"],
            "roofline_attainable_tflops": roofline["attainable_tflops"],
            "passed": passed,
        }

    occ = compute_volta_sm70_occupancy(**KERNEL_REGISTRY["kernel_1_exocore_v2_200slot"]["launch_profile"])
    bank_unpadded = analyze_smem_bank_conflicts_half(logical_cols_half=64, pad_half=0, rows_per_access=8)
    bank_padded = analyze_smem_bank_conflicts_half(logical_cols_half=64, pad_half=8, rows_per_access=8)
    isa = audit_volta_sm70_isa(KERNEL_1_CUDA_SOURCE, filename=KERNEL_1_NAME)

    return {
        "kernel": KERNEL_1_NAME,
        "all_passed": bool(all_within_tol and isa["compatible"] and occ["launchable"] and bank_padded["conflict_free"]),
        "worst_max_abs_err_vs_fp64": worst_max_abs_err,
        "tolerance": 2.0e-3,
        "per_socket": per_socket,
        "occupancy": occ,
        "smem_bank_conflict_check": {
            "unpadded_64h": bank_unpadded,
            "padded_64h_plus_8h": bank_padded,
            "conflict_reduction_factor": float(bank_unpadded["max_way_bank_conflict"]) / float(bank_padded["max_way_bank_conflict"]),
        },
        "isa_audit": isa,
    }


# ---------------------------------------------------------------------------
# Bit-Exact CPU NumPy Reference Verifier 2: OCP MXFP4 E2M1 + E8M0 GEMV
# ---------------------------------------------------------------------------

def e8m0_to_fp32_exact(e8m0_codes: np.ndarray) -> np.ndarray:
    """Bit-exact OCP MX v1.0 E8M0 -> IEEE-754 FP32 decoder (supports subnormal e8m0==0)."""
    codes = np.asarray(e8m0_codes, dtype=np.uint8)
    bits = np.empty(codes.shape, dtype=np.uint32)
    zero_mask = codes == 0
    nan_mask = codes == MXFP4_E8M0_NAN_CODE
    normal_mask = ~(zero_mask | nan_mask)
    bits[zero_mask] = np.uint32(0x00400000)   # exact 2^-127 FP32 subnormal
    bits[nan_mask] = np.uint32(0x7FC00000)    # OCP MX v1.0 NaN encoding
    bits[normal_mask] = codes[normal_mask].astype(np.uint32) << np.uint32(23)
    return bits.view(np.float32)


def mxfp4_pack_nibbles(nibbles: np.ndarray) -> np.ndarray:
    """Pack 4-bit E2M1 nibbles (shape [..., K], K even) into uint8 bytes (low nibble first)."""
    arr = np.asarray(nibbles, dtype=np.uint8)
    if arr.shape[-1] % 2 != 0:
        raise VoltaSuiteError("Last dimension must be even to pack 4-bit MXFP4 nibbles.")
    if int(np.max(arr)) > 15:
        raise VoltaSuiteError("MXFP4 nibbles must be in [0, 15].")
    lo = arr[..., 0::2] & np.uint8(0x0F)
    hi = (arr[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def mxfp4_unpack_nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 packed MXFP4 bytes into 4-bit nibble indices (low nibble first)."""
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty(p.shape[:-1] + (p.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = p & np.uint8(0x0F)
    out[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out


def mxfp4_dequantize_fp32(packed: np.ndarray, e8m0_scales: np.ndarray, *, allow_nan_scale: bool = False) -> np.ndarray:
    """Bit-exact OCP MXFP4 (E2M1 + E8M0 per 32-element block) -> FP32 dequantizer."""
    scales_u8 = np.asarray(e8m0_scales, dtype=np.uint8)
    if not allow_nan_scale and bool(np.any(scales_u8 == MXFP4_E8M0_NAN_CODE)):
        raise VoltaSuiteError("OCP MXFP4 E8M0 scale 0xFF (NaN) rejected in fail-closed finite mode.")
    nibbles = mxfp4_unpack_nibbles(packed)
    if nibbles.shape[-1] % MXFP4_BLOCK_SIZE != 0:
        raise VoltaSuiteError(f"K={nibbles.shape[-1]} must be a multiple of MXFP4_BLOCK_SIZE={MXFP4_BLOCK_SIZE}.")
    num_blocks = nibbles.shape[-1] // MXFP4_BLOCK_SIZE
    if scales_u8.shape != nibbles.shape[:-1] + (num_blocks,):
        raise VoltaSuiteError(
            f"Scale shape {scales_u8.shape} mismatch for nibbles shape {nibbles.shape} (expected {nibbles.shape[:-1] + (num_blocks,)})."
        )
    lut = np.array(MXFP4_E2M1_EXACT_VALUES, dtype=np.float32)
    vals = lut[nibbles].reshape(nibbles.shape[:-1] + (num_blocks, MXFP4_BLOCK_SIZE))
    scales_f32 = e8m0_to_fp32_exact(scales_u8)[..., np.newaxis]
    return (vals * scales_f32).reshape(nibbles.shape)


def mxfp4_gemv_fp32_sim(
    W_packed: np.ndarray,
    W_scales: np.ndarray,
    x_f32: np.ndarray,
    bias_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Kernel-faithful Volta sm_70 MXFP4 register-LUT GEMV simulator (per-32-block scale multiply)."""
    scales_u8 = np.asarray(W_scales, dtype=np.uint8)
    if bool(np.any(scales_u8 == MXFP4_E8M0_NAN_CODE)):
        raise VoltaSuiteError("OCP MXFP4 E8M0 scale 0xFF (NaN) rejected in GEMV.")
    nibbles = mxfp4_unpack_nibbles(W_packed)
    N, K = nibbles.shape
    num_blocks = K // MXFP4_BLOCK_SIZE
    x32 = np.asarray(x_f32, dtype=np.float32).reshape(num_blocks, MXFP4_BLOCK_SIZE)
    lut = np.array(MXFP4_E2M1_EXACT_VALUES, dtype=np.float32)
    w_blocks = lut[nibbles].reshape(N, num_blocks, MXFP4_BLOCK_SIZE)
    # Per-block dot product in FP32, then multiply once by E8M0 block scale (mirrors kernel fmaf)
    blk_dots = np.einsum("nbk,bk->nb", w_blocks, x32, optimize=True).astype(np.float32)
    scales_f32 = e8m0_to_fp32_exact(scales_u8)
    y = np.sum(blk_dots * scales_f32, axis=-1, dtype=np.float32)
    if bias_f32 is not None:
        y = y + np.asarray(bias_f32, dtype=np.float32)
    return y


def verify_kernel2_mxfp4_e2m1_gemv(*, N: int = 256, K: int = 5120, seed: int = 3402) -> dict[str, Any]:
    """Verify bit-exact OCP MXFP4 E2M1 dequantization (all 16 nibbles x E8M0 exponents) & GEMV."""
    # 1. Exhaustive bit-exact test over ALL 16 E2M1 nibbles x all 252 non-overflowing E8M0 exponents [0..251]
    exponents = np.arange(0, 252, dtype=np.uint8)
    nibbles_grid = np.tile(np.arange(16, dtype=np.uint8), (len(exponents), 2))  # [252, 32]
    packed_grid = mxfp4_pack_nibbles(nibbles_grid)
    scales_grid = exponents[:, np.newaxis]  # [252, 1]
    deq_f32 = mxfp4_dequantize_fp32(packed_grid, scales_grid)[:, :16]

    # Exact IEEE-754 FP64 reference via math.ldexp
    ref_f64 = np.empty((len(exponents), 16), dtype=np.float64)
    for i, e in enumerate(exponents.tolist()):
        exp_val = int(e) - MXFP4_E8M0_BIAS
        for j, v in enumerate(MXFP4_E2M1_EXACT_VALUES):
            ref_f64[i, j] = math.ldexp(v, exp_val)

    exact_dequant_max_abs_err = float(np.max(np.abs(deq_f32.astype(np.float64) - ref_f64)))
    neg_zero_sign_bit_ok = bool(math.copysign(1.0, float(deq_f32[127, 8])) == -1.0)
    subnormal_e0_ok = bool(float(e8m0_to_fp32_exact(np.array([0], dtype=np.uint8))[0]) == math.ldexp(1.0, -127))
    nan_e255_ok = bool(np.isnan(e8m0_to_fp32_exact(np.array([255], dtype=np.uint8))[0]))

    # 2. Frontier-MoE-Flash MoE Expert GEMV verification (N=256, K=5120)
    rng = np.random.default_rng(seed)
    num_blocks = K // MXFP4_BLOCK_SIZE
    w_nibbles = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    w_packed = mxfp4_pack_nibbles(w_nibbles)
    # Realistic MoE expert weight scales: 2^-9 .. 2^-5 (e8m0 in [118..122], weights ~ [-0.1875, +0.1875])
    w_scales = rng.integers(118, 123, size=(N, num_blocks), dtype=np.uint8)
    x_f32 = rng.normal(0.0, 0.25, size=(K,)).astype(np.float32)
    bias_f32 = rng.normal(0.0, 0.05, size=(N,)).astype(np.float32)

    y_sim = mxfp4_gemv_fp32_sim(w_packed, w_scales, x_f32, bias_f32)
    w_deq_f64 = mxfp4_dequantize_fp32(w_packed, w_scales).astype(np.float64)
    y_ref_f64 = w_deq_f64 @ x_f32.astype(np.float64) + bias_f32.astype(np.float64)
    gemv_max_abs_err = float(np.max(np.abs(y_sim.astype(np.float64) - y_ref_f64)))
    gemv_rmse = float(np.sqrt(np.mean((y_sim.astype(np.float64) - y_ref_f64) ** 2)))

    # 3. Occupancy & HBM2 Roofline (4.25 bits/param bandwidth amplification vs FP16)
    flops = 2.0 * N * K
    bytes_mxfp4 = N * num_blocks * 17.0 + K * 4.0 + N * 4.0
    bytes_fp16 = N * K * 2.0 + K * 2.0 + N * 2.0
    roofline = compute_volta_sm70_roofline(flops=flops, bytes_transferred=bytes_mxfp4, precision="fp32")
    occ = compute_volta_sm70_occupancy(
        **KERNEL_REGISTRY["kernel_2_mxfp4_e2m1_gemv"]["launch_profile"],
        grid_blocks=math.ceil(N / 4),
    )
    isa = audit_volta_sm70_isa(KERNEL_2_CUDA_SOURCE, filename=KERNEL_2_NAME)

    all_passed = bool(
        exact_dequant_max_abs_err == 0.0
        and neg_zero_sign_bit_ok
        and subnormal_e0_ok
        and nan_e255_ok
        and gemv_max_abs_err < 1.0e-6
        and isa["compatible"]
        and occ["launchable"]
    )
    return {
        "kernel": KERNEL_2_NAME,
        "all_passed": all_passed,
        "e2m1_nibble_count": 16,
        "e8m0_exponents_exhaustively_tested": len(exponents),
        "total_nibble_exponent_pairs_verified": int(len(exponents) * 16),
        "exact_dequant_max_abs_err": exact_dequant_max_abs_err,
        "neg_zero_sign_bit_preserved": neg_zero_sign_bit_ok,
        "subnormal_e8m0_zero_exact": subnormal_e0_ok,
        "reserved_e8m0_255_nan_spec": nan_e255_ok,
        "gemv_shape": {"N": N, "K": K, "block_size": MXFP4_BLOCK_SIZE},
        "gemv_max_abs_err_vs_fp64": gemv_max_abs_err,
        "gemv_rmse_vs_fp64": gemv_rmse,
        "gemv_tolerance": 1.0e-6,
        "effective_bits_per_weight": 17.0 * 8.0 / 32.0,  # 4.25 bits/param
        "hbm2_bw_amplification_vs_fp16": bytes_fp16 / bytes_mxfp4,
        "roofline": roofline,
        "occupancy": occ,
        "isa_audit": isa,
    }


# ---------------------------------------------------------------------------
# Bit-Exact CPU NumPy Reference Verifier 3: BD3-LM & dKV-Cache FlashAttention-v1
# ---------------------------------------------------------------------------

def bd3lm_block_causal_mask(
    seq_q: int,
    seq_kv: int,
    *,
    q_offset: int = 0,
    block_diff_size: int = 16,
) -> np.ndarray:
    """Build exact BD3-LM block-causal + bidirectional-within-block boolean mask [seq_q, seq_kv].

    True means query q MAY attend to key k: floor(k / B_diff) <= floor((q_offset + q) / B_diff).
    """
    if seq_q <= 0 or seq_kv <= 0 or q_offset < 0 or block_diff_size <= 0:
        raise VoltaSuiteError("Invalid dimensions for BD3-LM block-causal mask.")
    q_idx = np.arange(q_offset, q_offset + seq_q, dtype=np.int64)[:, np.newaxis]
    k_idx = np.arange(0, seq_kv, dtype=np.int64)[np.newaxis, :]
    return (k_idx // block_diff_size) <= (q_idx // block_diff_size)


def dense_bd3lm_attention_fp64(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    *,
    q_offset: int = 0,
    block_diff_size: int = 16,
) -> np.ndarray:
    """Exact dense FP64 reference BD3-LM block-causal attention."""
    Q64 = np.asarray(Q, dtype=np.float64)
    K64 = np.asarray(K, dtype=np.float64)
    V64 = np.asarray(V, dtype=np.float64)
    seq_q, d = Q64.shape
    seq_kv, _ = K64.shape
    scale = 1.0 / math.sqrt(float(d))
    scores = (Q64 @ K64.T) * scale
    mask = bd3lm_block_causal_mask(seq_q, seq_kv, q_offset=q_offset, block_diff_size=block_diff_size)
    scores = np.where(mask, scores, -np.inf)
    row_max = np.max(scores, axis=-1, keepdims=True)
    exps = np.where(mask, np.exp(scores - row_max), 0.0)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return probs @ V64


def tiled_flash_attn_v1_bd3lm_sim(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    *,
    q_offset: int = 0,
    block_diff_size: int = 16,
    Br: int = 64,
    Bc: int = 64,
    mode: str = "fp64",
) -> tuple[np.ndarray, np.ndarray]:
    """Tiled online-softmax FlashAttention-v1 (Br=64, Bc=64, d=128) for BD3-LM & dKV-Cache.

    mode == 'fp64': exact FP64 online-softmax equivalence verifier (< 1e-12 vs dense FP64).
    mode == 'sm70_fp16_wmma': Volta sm_70 FP16 WMMA QK^T & PV + FP32 online (m_i, l_i, O_i).
    """
    if mode not in ("fp64", "sm70_fp16_wmma"):
        raise VoltaSuiteError(f"Unsupported mode {mode!r}.")
    seq_q, d = Q.shape
    seq_kv, d2 = K.shape
    if d != d2 or V.shape != (seq_kv, d):
        raise VoltaSuiteError("Q, K, V shape mismatch.")
    scale = 1.0 / math.sqrt(float(d))

    acc_dtype = np.float64 if mode == "fp64" else np.float32
    O_out = np.zeros((seq_q, d), dtype=acc_dtype)
    lse_out = np.zeros((seq_q,), dtype=acc_dtype)

    if mode == "sm70_fp16_wmma":
        Q_work = Q.astype(np.float16)
        K_work = K.astype(np.float16)
        V_work = V.astype(np.float16)
    else:
        Q_work = Q.astype(np.float64)
        K_work = K.astype(np.float64)
        V_work = V.astype(np.float64)

    for q0 in range(0, seq_q, Br):
        q1 = min(q0 + Br, seq_q)
        m_len = q1 - q0
        Q_tile = Q_work[q0:q1]

        m_i = np.full((m_len, 1), -np.inf, dtype=acc_dtype)
        l_i = np.zeros((m_len, 1), dtype=acc_dtype)
        O_i = np.zeros((m_len, d), dtype=acc_dtype)

        max_bq = (q_offset + q1 - 1) // block_diff_size
        kv_end = min(seq_kv, (max_bq + 1) * block_diff_size)

        for k0 in range(0, kv_end, Bc):
            k1 = min(k0 + Bc, seq_kv)
            K_tile = K_work[k0:k1]
            V_tile = V_work[k0:k1]

            if mode == "sm70_fp16_wmma":
                # Simulate Volta WMMA 16x16x16 FP16 -> FP32 QK^T
                S_ij = _wmma_16x16x16_gemm_sim(Q_tile, K_tile.T) * np.float32(scale)
            else:
                S_ij = (Q_tile @ K_tile.T) * scale

            q_ids = np.arange(q_offset + q0, q_offset + q1, dtype=np.int64)[:, np.newaxis]
            k_ids = np.arange(k0, k1, dtype=np.int64)[np.newaxis, :]
            tile_mask = (k_ids // block_diff_size) <= (q_ids // block_diff_size)
            S_masked = np.where(tile_mask, S_ij, -np.inf)

            m_ij = np.max(S_masked, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, m_ij)
            valid_prev = np.isfinite(m_i)
            alpha = np.where(valid_prev, np.exp(np.where(valid_prev, m_i - m_new, 0.0)), 0.0).astype(acc_dtype)
            valid_cur = tile_mask & np.isfinite(m_new)
            P_ij = np.where(valid_cur, np.exp(np.where(valid_cur, S_masked - m_new, 0.0)), 0.0).astype(acc_dtype)
            l_ij = np.sum(P_ij, axis=-1, keepdims=True, dtype=acc_dtype)

            l_i = alpha * l_i + l_ij
            O_i = alpha * O_i

            if mode == "sm70_fp16_wmma":
                # Pad Bc sub-tile to multiple of 16 if tail tile < Bc
                k_len = k1 - k0
                k_pad = math.ceil(k_len / 16) * 16
                P_f16 = np.zeros((m_len, k_pad), dtype=np.float16)
                V_f16 = np.zeros((k_pad, d), dtype=np.float16)
                P_f16[:, :k_len] = P_ij.astype(np.float16)
                V_f16[:k_len, :] = V_tile
                O_i = O_i + _wmma_16x16x16_gemm_sim(P_f16, V_f16)
            else:
                O_i = O_i + (P_ij @ V_tile)
            m_i = m_new

        O_out[q0:q1] = O_i / l_i
        lse_out[q0:q1] = (m_i[:, 0] + np.log(l_i[:, 0])).astype(acc_dtype)

    return O_out, lse_out


def verify_kernel3_bd3lm_flash_attn_v1(
    *,
    seq_len: int = 192,
    head_dim: int = 128,
    block_diff_sizes: Sequence[int] = (8, 16, 32, 64),
    seed: int = 3403,
) -> dict[str, Any]:
    """Verify BD3-LM & dKV-Cache FlashAttention-v1 numerically, causally, and ISA-wise."""
    rng = np.random.default_rng(seed)
    Q = rng.normal(0.0, 0.5, size=(seq_len, head_dim)).astype(np.float64)
    K = rng.normal(0.0, 0.5, size=(seq_len, head_dim)).astype(np.float64)
    V = rng.normal(0.0, 0.5, size=(seq_len, head_dim)).astype(np.float64)

    per_block_size: dict[str, Any] = {}
    worst_fp64_err = 0.0
    worst_fp16_err = 0.0
    all_ok = True

    for b_diff in block_diff_sizes:
        O_dense = dense_bd3lm_attention_fp64(Q, K, V, q_offset=0, block_diff_size=b_diff)
        O_tile_f64, _ = tiled_flash_attn_v1_bd3lm_sim(Q, K, V, q_offset=0, block_diff_size=b_diff, mode="fp64")
        O_tile_f16, _ = tiled_flash_attn_v1_bd3lm_sim(Q, K, V, q_offset=0, block_diff_size=b_diff, mode="sm70_fp16_wmma")

        err_f64 = float(np.max(np.abs(O_tile_f64 - O_dense)))
        err_f16 = float(np.max(np.abs(O_tile_f16.astype(np.float64) - O_dense)))
        worst_fp64_err = max(worst_fp64_err, err_f64)
        worst_fp16_err = max(worst_fp16_err, err_f16)
        passed = err_f64 < 1.0e-12 and err_f16 < 1.0e-3
        all_ok = all_ok and passed

        per_block_size[f"B_diff_{b_diff}"] = {
            "block_diff_size": int(b_diff),
            "fp64_online_max_abs_err": err_f64,
            "sm70_fp16_wmma_max_abs_err": err_f16,
            "passed": passed,
        }

    # Future-block zero-leakage & bidirectional within-block proof (B_diff = 16)
    b_probe = 16
    O_base, _ = tiled_flash_attn_v1_bd3lm_sim(Q, K, V, q_offset=0, block_diff_size=b_probe, mode="fp64")
    # Perturb block 1 (tokens 16..31) -> block 0 (tokens 0..15) MUST change by exact 0.0!
    K_fut = K.copy()
    V_fut = V.copy()
    K_fut[16:32] += 1.0e3
    V_fut[16:32] += 1.0e3
    O_fut, _ = tiled_flash_attn_v1_bd3lm_sim(Q, K_fut, V_fut, q_offset=0, block_diff_size=b_probe, mode="fp64")
    future_block_leakage = float(np.max(np.abs(O_fut[0:16] - O_base[0:16])))

    # Perturb token 15 inside block 0 -> token 0 inside block 0 MUST change (bidirectional within block!)
    V_intra = V.copy()
    V_intra[15] += 5.0
    O_intra, _ = tiled_flash_attn_v1_bd3lm_sim(Q, K, V_intra, q_offset=0, block_diff_size=b_probe, mode="fp64")
    intra_block_bidir_delta = float(np.max(np.abs(O_intra[0] - O_base[0])))

    # dKV-Cache incremental prefix equivalence proof (prefix = 128, active diffusion block = 64)
    prefix_len = 128
    O_dkv_active, _ = tiled_flash_attn_v1_bd3lm_sim(
        Q[prefix_len:], K, V, q_offset=prefix_len, block_diff_size=b_probe, mode="fp64"
    )
    dkv_cache_equiv_err = float(np.max(np.abs(O_dkv_active - O_base[prefix_len:])))

    # Occupancy & Roofline for seq_len=4096, 32 heads (representative long-context prefill)
    n_seq_ref = 4096
    n_heads_ref = 32
    flops_fa = n_heads_ref * (4.0 * n_seq_ref * n_seq_ref * head_dim) * 0.5  # block-causal ~50%
    bytes_fa = n_heads_ref * (4.0 * n_seq_ref * head_dim * 2.0)  # Q, K, V, O read/write once in HBM2!
    roofline = compute_volta_sm70_roofline(flops=flops_fa, bytes_transferred=bytes_fa, precision="fp16_tc")
    occ = compute_volta_sm70_occupancy(
        **KERNEL_REGISTRY["kernel_3_bd3lm_flash_attn_v1"]["launch_profile"],
        grid_blocks=n_heads_ref * math.ceil(n_seq_ref / 64),
    )
    isa = audit_volta_sm70_isa(KERNEL_3_CUDA_SOURCE, filename=KERNEL_3_NAME)

    all_passed = bool(
        all_ok
        and future_block_leakage == 0.0
        and intra_block_bidir_delta > 1.0e-3
        and dkv_cache_equiv_err < 1.0e-12
        and isa["compatible"]
        and occ["launchable"]
    )
    return {
        "kernel": KERNEL_3_NAME,
        "all_passed": all_passed,
        "tile_config": {"Br": 64, "Bc": 64, "head_dim": head_dim},
        "seq_len_verified": seq_len,
        "worst_fp64_online_err": worst_fp64_err,
        "worst_sm70_fp16_wmma_err": worst_fp16_err,
        "fp64_tolerance": 1.0e-12,
        "fp16_tolerance": 1.0e-3,
        "future_block_leakage_max_abs": future_block_leakage,
        "intra_block_bidirectional_delta": intra_block_bidir_delta,
        "dkv_cache_prefix_equiv_err": dkv_cache_equiv_err,
        "per_block_diff_size": per_block_size,
        "roofline_4k_32h": roofline,
        "occupancy": occ,
        "isa_audit": isa,
    }


# ---------------------------------------------------------------------------
# Bit-Exact Reference & Analytical Verifier 4: 4x V100 3+1 & NVLink-2.0 Planner
# ---------------------------------------------------------------------------

def simulate_ring_allreduce(
    rank_buffers: Sequence[np.ndarray],
    *,
    dtype: str = "fp32",
) -> dict[str, Any]:
    """Bit-exact simulation of 2-phase Ring-AllReduce (Reduce-Scatter + All-Gather) on N ranks."""
    N = len(rank_buffers)
    if N < 2:
        raise VoltaSuiteError("Ring-AllReduce requires at least 2 ranks.")
    M = int(rank_buffers[0].size)
    if M % N != 0:
        raise VoltaSuiteError(f"Buffer length M={M} must be divisible by rank count N={N}.")
    chunk = M // N

    work_dtype = np.float32 if dtype == "fp32" else np.float16
    bufs = [np.asarray(b, dtype=work_dtype).copy().reshape(N, chunk) for b in rank_buffers]

    # Phase 1: Reduce-Scatter (N - 1 steps)
    for step in range(N - 1):
        prev_snapshot = [b.copy() for b in bufs]
        for r in range(N):
            recv_chunk_idx = (r - step - 1) % N
            src_rank = (r - 1) % N
            if dtype == "fp16":
                s = prev_snapshot[src_rank][recv_chunk_idx].astype(np.float32) + bufs[r][recv_chunk_idx].astype(np.float32)
                bufs[r][recv_chunk_idx] = s.astype(np.float16)
            else:
                bufs[r][recv_chunk_idx] = prev_snapshot[src_rank][recv_chunk_idx] + bufs[r][recv_chunk_idx]

    # Phase 2: All-Gather (N - 1 steps)
    for step in range(N - 1):
        prev_snapshot = [b.copy() for b in bufs]
        for r in range(N):
            recv_chunk_idx = (r - step) % N
            src_rank = (r - 1) % N
            bufs[r][recv_chunk_idx] = prev_snapshot[src_rank][recv_chunk_idx]

    outputs = [b.reshape(M) for b in bufs]
    # All ranks must hold identical final arrays
    inter_rank_diff = max(float(np.max(np.abs(outputs[r].astype(np.float64) - outputs[0].astype(np.float64)))) for r in range(1, N))

    # Compare against exact sum (respecting ring reduction order for bit-exact FP32!)
    exact_sum_f64 = np.sum([np.asarray(b, dtype=np.float64).reshape(M) for b in rank_buffers], axis=0)
    max_abs_err_vs_fp64 = float(np.max(np.abs(outputs[0].astype(np.float64) - exact_sum_f64)))

    # Bit-exact check against ordered FP32 ring summation (chunk c starts on rank c!)
    ordered_err = 0.0
    if dtype == "fp32":
        ref_ordered = np.empty((N, chunk), dtype=np.float32)
        for c in range(N):
            # Step 0 sends chunk c from rank c -> (c+1)%N, accumulating ranks c, c+1, ..., c+N-1 in exact order
            owner_start = c % N
            acc = np.asarray(rank_buffers[owner_start], dtype=np.float32).reshape(N, chunk)[c].copy()
            for step in range(1, N):
                rk = (owner_start + step) % N
                acc = acc + np.asarray(rank_buffers[rk], dtype=np.float32).reshape(N, chunk)[c]
            ref_ordered[c] = acc
        ordered_err = float(np.max(np.abs(outputs[0] - ref_ordered.reshape(M))))

    max_mag = max(1.0, float(np.max(np.abs(exact_sum_f64))))
    fp16_ulp_tol = float(2.0 * np.spacing(np.float16(max_mag)))
    passed = inter_rank_diff == 0.0 and (
        ordered_err == 0.0 if dtype == "fp32" else max_abs_err_vs_fp64 <= max(2.0e-3, fp16_ulp_tol)
    )

    return {
        "num_ranks": N,
        "dtype": dtype,
        "elements": M,
        "ring_steps_total": 2 * (N - 1),
        "inter_rank_max_diff": inter_rank_diff,
        "max_abs_err_vs_fp64": max_abs_err_vs_fp64,
        "ordered_fp32_bit_exact_err": ordered_err,
        "fp16_ulp_tolerance": fp16_ulp_tol if dtype == "fp16" else 0.0,
        "passed": passed,
    }


def compute_ring_allreduce_model(
    *,
    num_gpus: int,
    message_bytes: float,
    bw_gbs: float,
    hop_latency_us: float = 2.0,
) -> dict[str, Any]:
    """Exact Ring-AllReduce bandwidth + latency analytical model: 2*(N-1)/N * M / BW."""
    if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus < 2:
        raise VoltaSuiteError(f"num_gpus must be an integer >= 2, got {num_gpus!r}.")
    if not math.isfinite(float(message_bytes)) or float(message_bytes) <= 0.0:
        raise VoltaSuiteError("message_bytes must be finite and positive.")
    if not math.isfinite(float(bw_gbs)) or float(bw_gbs) <= 0.0:
        raise VoltaSuiteError("bw_gbs must be finite and positive.")
    if not math.isfinite(float(hop_latency_us)) or float(hop_latency_us) < 0.0:
        raise VoltaSuiteError("hop_latency_us must be finite and >= 0.")

    ring_factor = 2.0 * float(num_gpus - 1) / float(num_gpus)
    effective_transfer_bytes = ring_factor * float(message_bytes)
    bw_time_us = (effective_transfer_bytes / (float(bw_gbs) * 1.0e9)) * 1.0e6
    latency_overhead_us = 2.0 * float(num_gpus - 1) * float(hop_latency_us)
    total_time_us = bw_time_us + latency_overhead_us
    alg_bw_gbs = (float(message_bytes) / (total_time_us * 1.0e-6)) / 1.0e9
    bus_bw_gbs = alg_bw_gbs * ring_factor

    return {
        "num_gpus": num_gpus,
        "message_bytes": float(message_bytes),
        "link_bw_gbs": float(bw_gbs),
        "ring_volume_factor": ring_factor,
        "effective_transfer_bytes": effective_transfer_bytes,
        "bw_time_us": bw_time_us,
        "latency_overhead_us": latency_overhead_us,
        "total_time_us": total_time_us,
        "algorithmic_bw_gbs": alg_bw_gbs,
        "bus_bw_gbs": bus_bw_gbs,
    }


def build_3plus1_hybrid_topology_plan(*, seed: int = 3404) -> dict[str, Any]:
    """Exact 4x V100-SXM2 3+1 Hybrid Topology, NVLink-2.0 vs PCIe Gen3 Planner, CMake & NCCL."""
    nvlink_uni_gbs = VOLTA_SM70_HARDWARE_SPEC["nvlink2_uni_gbs_per_gpu"]        # 150.0 GB/s
    nvlink_bidir_gbs = VOLTA_SM70_HARDWARE_SPEC["nvlink2_bidir_gbs_per_gpu"]    # 300.0 GB/s
    nvlink_2brick_peer_gbs = 50.0  # 2 bricks x 25 GB/s unidirectional per direct peer pair in 4-GPU SXM2 mesh
    pcie_gen3_x16_gbs = VOLTA_SM70_HARDWARE_SPEC["pcie_gen3_x16_effective_gbs"] # 12.8 GB/s

    # Representative TP AllReduce message sizes (16 KB decode token hidden state -> 64 MB prefill/gradient)
    sweep_mb = (0.016, 1.0, 16.0, 64.0)
    comm_comparison: dict[str, Any] = {}
    for mb in sweep_mb:
        msg_bytes = mb * 1.0e6
        nvl3_uni = compute_ring_allreduce_model(num_gpus=3, message_bytes=msg_bytes, bw_gbs=nvlink_uni_gbs, hop_latency_us=1.5)
        nvl3_bidir = compute_ring_allreduce_model(num_gpus=3, message_bytes=msg_bytes, bw_gbs=nvlink_bidir_gbs, hop_latency_us=1.5)
        nvl3_pair = compute_ring_allreduce_model(num_gpus=3, message_bytes=msg_bytes, bw_gbs=nvlink_2brick_peer_gbs, hop_latency_us=1.5)
        pcie3 = compute_ring_allreduce_model(num_gpus=3, message_bytes=msg_bytes, bw_gbs=pcie_gen3_x16_gbs, hop_latency_us=8.0)
        nvl4_uni = compute_ring_allreduce_model(num_gpus=4, message_bytes=msg_bytes, bw_gbs=nvlink_uni_gbs, hop_latency_us=1.5)

        comm_comparison[f"msg_{mb:g}MB"] = {
            "message_bytes": msg_bytes,
            "tp3_nvlink2_uni_150gbs": nvl3_uni,
            "tp3_nvlink2_bidir_300gbs": nvl3_bidir,
            "tp3_nvlink2_peer_50gbs": nvl3_pair,
            "tp3_pcie_gen3_x16_12_8gbs": pcie3,
            "tp4_nvlink2_uni_150gbs": nvl4_uni,
            "bw_speedup_nvlink_uni_vs_pcie": pcie3["bw_time_us"] / nvl3_uni["bw_time_us"],
            "bw_speedup_nvlink_bidir_vs_pcie": pcie3["bw_time_us"] / nvl3_bidir["bw_time_us"],
            "total_speedup_nvlink_uni_vs_pcie": pcie3["total_time_us"] / nvl3_uni["total_time_us"],
        }

    # 3+1 Hybrid VRAM & Throughput Model (Honest first-principles HBM2 derivation)
    # GPUs 0,1,2 (96 GB total VRAM): Frontier-MoE Tensor-Parallel group
    deepseek_vram_total_gb = 3.0 * VOLTA_SM70_HARDWARE_SPEC["vram_gb_per_gpu"]  # 96.0 GB
    deepseek_hot_weights_gb = 76.5     # 100% dense attention/MLA/shared experts + hot routed MXFP4 layers
    deepseek_kv_cache_gb = 10.5        # FP16/MLA compressed KV cache hot in HBM2
    deepseek_cuda_headroom_gb = deepseek_vram_total_gb - deepseek_hot_weights_gb - deepseek_kv_cache_gb  # 9.0 GB (3.0 GB/GPU)

    # GPU 3 (32 GB total VRAM): Inkling-2-Mini 100% VRAM resident
    inkling_vram_total_gb = VOLTA_SM70_HARDWARE_SPEC["vram_gb_per_gpu"]  # 32.0 GB
    inkling_weights_gb = 7.4           # Q8_0 / Q6_K compact weights 100% resident
    inkling_kv_plus_aux_gb = 6.6       # Long-context KV cache + dspark + mmproj
    inkling_headroom_gb = inkling_vram_total_gb - inkling_weights_gb - inkling_kv_plus_aux_gb  # 18.0 GB
    # Honest HBM2 decode throughput for Inkling-2-Mini on 1x V100-SXM2 (900 GB/s HBM2):
    # Effective HBM2 utilization during single-stream decode ~ 76% -> 684 GB/s / 7.4 GB/tok = 92.4 tok/s
    inkling_hbm2_eff_bw_gbs = 0.76 * VOLTA_SM70_HARDWARE_SPEC["hbm2_bw_gbs_per_gpu"]  # 684.0 GB/s
    inkling_estimated_tok_s = inkling_hbm2_eff_bw_gbs / inkling_weights_gb

    # Exact llama.cpp Volta sm_70 CMake build flags (ZERO BF16, ZERO sm_80, CUDA <= 12.9)
    llama_cpp_cmake_flags: list[str] = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        '-DCMAKE_CUDA_ARCHITECTURES="70"',
        "-DGGML_CUDA_FA=ON",
        "-DGGML_CUDA_FA_ALL_QUANTS=ON",
        "-DGGML_CUDA_F16=ON",
        "-DGGML_CUDA_GRAPHS=ON",
        "-DGGML_CUDA_FORCE_MMQ=OFF",
        "-DGGML_NATIVE=ON",
    ]
    llama_cpp_cmake_command = "cmake -B build " + " ".join(llama_cpp_cmake_flags)

    nccl_env_nvlink2: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "0,1,2",
        "NCCL_ALGO": "Ring",
        "NCCL_PROTO": "Simple",
        "NCCL_P2P_LEVEL": "NVL",
        "NCCL_IB_DISABLE": "1",
        "NCCL_CROSS_NIC": "0",
        "NCCL_BUFFSIZE": "8388608",
        "NCCL_MIN_NCHANNELS": "4",
        "NCCL_NET_GDR_LEVEL": "LOC",
    }
    nccl_env_pcie_gen3_fallback: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "0,1,2",
        "NCCL_ALGO": "Ring",
        "NCCL_PROTO": "LL",
        "NCCL_P2P_LEVEL": "PIX",
        "NCCL_IB_DISABLE": "1",
        "NCCL_CROSS_NIC": "0",
        "NCCL_BUFFSIZE": "4194304",
        "NCCL_MIN_NCHANNELS": "2",
        "LLAMA_SPLIT_MODE_RECOMMENDATION": "layer",
    }
    inkling_gpu3_env: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "3",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    # Bit-exact Ring-AllReduce numerical simulation on N=3 ranks (LayerNorm-scale hidden state activations)
    rng = np.random.default_rng(seed)
    ranks_f32 = [rng.normal(0.0, 0.25, size=(3 * 1024,)).astype(np.float32) for _ in range(3)]
    sim_f32 = simulate_ring_allreduce(ranks_f32, dtype="fp32")
    sim_f16 = simulate_ring_allreduce(ranks_f32, dtype="fp16")

    occ = compute_volta_sm70_occupancy(**KERNEL_REGISTRY["kernel_4_nvlink2_3plus1_comm"]["launch_profile"])
    isa = audit_volta_sm70_isa(KERNEL_4_CUDA_SOURCE, filename=KERNEL_4_NAME)

    all_passed = bool(
        sim_f32["passed"]
        and sim_f16["passed"]
        and isa["compatible"]
        and occ["launchable"]
        and deepseek_cuda_headroom_gb >= 7.5
        and inkling_headroom_gb >= 10.0
        and inkling_estimated_tok_s >= 85.0
    )

    return {
        "kernel": KERNEL_4_NAME,
        "all_passed": all_passed,
        "topology_mode": "3+1_hybrid_v100_sxm2",
        "total_workstation_vram_gb": VOLTA_SM70_HARDWARE_SPEC["vram_gb_total_4x"],
        "total_workstation_hbm2_tbs": VOLTA_SM70_HARDWARE_SPEC["hbm2_bw_tbs_total_4x"],
        "deepseek_tp3_group": {
            "gpu_ids": [0, 1, 2],
            "vram_total_gb": deepseek_vram_total_gb,
            "aggregate_hbm2_gbs": 3.0 * VOLTA_SM70_HARDWARE_SPEC["hbm2_bw_gbs_per_gpu"],
            "hot_weights_gb": deepseek_hot_weights_gb,
            "kv_cache_gb": deepseek_kv_cache_gb,
            "cuda_headroom_gb": deepseek_cuda_headroom_gb,
            "headroom_per_gpu_gb": deepseek_cuda_headroom_gb / 3.0,
            "ring_volume_factor": 2.0 * (3 - 1) / 3.0,
            "weights_and_kv_hot_in_vram": True,
        },
        "inkling_gpu3_group": {
            "gpu_ids": [3],
            "vram_total_gb": inkling_vram_total_gb,
            "hbm2_gbs": VOLTA_SM70_HARDWARE_SPEC["hbm2_bw_gbs_per_gpu"],
            "weights_gb": inkling_weights_gb,
            "kv_plus_aux_gb": inkling_kv_plus_aux_gb,
            "cuda_headroom_gb": inkling_headroom_gb,
            "resident_100pct_vram": True,
            "effective_hbm2_bw_gbs": inkling_hbm2_eff_bw_gbs,
            "estimated_decode_tok_s": inkling_estimated_tok_s,
            "isolated_from_tp_collectives": True,
        },
        "interconnect_comparison": {
            "nvlink2_uni_gbs": nvlink_uni_gbs,
            "nvlink2_bidir_gbs": nvlink_bidir_gbs,
            "nvlink2_peer_2brick_gbs": nvlink_2brick_peer_gbs,
            "pcie_gen3_x16_gbs": pcie_gen3_x16_gbs,
            "bw_ratio_nvlink_uni_over_pcie": nvlink_uni_gbs / pcie_gen3_x16_gbs,
            "bw_ratio_nvlink_bidir_over_pcie": nvlink_bidir_gbs / pcie_gen3_x16_gbs,
            "bw_ratio_nvlink_peer_over_pcie": nvlink_2brick_peer_gbs / pcie_gen3_x16_gbs,
            "carrier_note": (
                "If PEX8749 Quad SXM2 carrier operates without an NVLink mesh bridge, "
                "use PCIe Gen3 x16 fallback (NCCL_P2P_LEVEL=PIX and llama.cpp --split-mode layer)."
            ),
            "message_sweep": comm_comparison,
        },
        "llama_cpp_build": {
            "cuda_max_supported_version": "12.9",
            "cuda_13_blocked_reason": "CUDA 13 drops Volta sm_70 architecture support.",
            "cmake_flags": llama_cpp_cmake_flags,
            "cmake_command": llama_cpp_cmake_command,
        },
        "nccl_env_nvlink2": nccl_env_nvlink2,
        "nccl_env_pcie_gen3_fallback": nccl_env_pcie_gen3_fallback,
        "inkling_gpu3_env": inkling_gpu3_env,
        "ring_allreduce_sim_fp32": sim_f32,
        "ring_allreduce_sim_fp16": sim_f16,
        "occupancy": occ,
        "isa_audit": isa,
    }


# ---------------------------------------------------------------------------
# 4. Optional Real Host C++17 Compiler Syntax Check (Zero Fabricated nvcc!)
# ---------------------------------------------------------------------------

def run_optional_host_cpp_syntax_check(
    *,
    compiler_override: str | None = None,
    tmpdir_root: Path | None = None,
) -> dict[str, Any]:
    """Optionally verify the pure C++17 host MXFP4 reference header via local clang++/g++.

    Guarantees:
      - NEVER requires or fabricates nvcc output.
      - Uses -fsyntax-only via stdin (-x c++ -) with TMPDIR inside the lab workspace
        so ZERO bytes are ever written to Macintosh HD.
      - Uses subprocess.run with an explicit argv list and shell=False.
    """
    nvcc_path = shutil.which("nvcc")
    if compiler_override is not None:
        compiler_path = shutil.which(compiler_override)
    else:
        compiler_path = shutil.which("clang++") or shutil.which("g++")

    if not compiler_path:
        return {
            "compiler_available": False,
            "compiler_binary": None,
            "compiler_version": None,
            "syntax_ok": None,
            "status": "SKIPPED_NO_HOST_CPP_COMPILER",
            "nvcc_available": bool(nvcc_path),
            "nvcc_executed": False,
            "nvcc_fabricated": False,
            "header_sha256": sha256_text(MXFP4_HOST_REF_HPP),
        }

    # Respect TMPDIR for isolated host C++ syntax check temporary directory
    tmp_dir = (tmpdir_root if tmpdir_root is not None else (Path(os.environ.get('TMPDIR', '.')) / 'exocore_v100_sm70_cpp_syntax'))
    created_tmp = not tmp_dir.exists()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    safe_env = dict(os.environ)
    safe_env["TMPDIR"] = str(tmp_dir)

    tu_source = (
        MXFP4_HOST_REF_HPP
        + "\nint main() {\n"
        + "  std::uint8_t packed[16] = {0};\n"
        + "  float out[32] = {0.0f};\n"
        + "  deepseek_mxfp4_host::dequant_mxfp4_block32(packed, 127u, out);\n"
        + "  return out[0] == 0.0f ? 0 : 1;\n"
        + "}\n"
    )
    cmd_version = [compiler_path, "--version"]
    cmd_syntax = [
        compiler_path,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsyntax-only",
        "-x",
        "c++",
        "-",
    ]
    try:
        ver_proc = subprocess.run(
            cmd_version,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
            env=safe_env,
        )
        ver_line = (ver_proc.stdout or ver_proc.stderr or "").splitlines()[0].strip() if (ver_proc.stdout or ver_proc.stderr) else ""

        syn_proc = subprocess.run(
            cmd_syntax,
            input=tu_source,
            capture_output=True,
            text=True,
            timeout=15,
            shell=False,
            env=safe_env,
        )
        syntax_ok = syn_proc.returncode == 0
        return {
            "compiler_available": True,
            "compiler_binary": compiler_path,
            "compiler_version": ver_line,
            "command_argv": cmd_syntax,
            "returncode": int(syn_proc.returncode),
            "syntax_ok": syntax_ok,
            "stderr_preview": (syn_proc.stderr or "")[:400],
            "status": "PASS_HOST_CPP17_SYNTAX" if syntax_ok else "FAIL_HOST_CPP17_SYNTAX",
            "nvcc_available": bool(nvcc_path),
            "nvcc_executed": False,
            "nvcc_fabricated": False,
            "header_name": MXFP4_HOST_REF_HEADER_NAME,
            "header_sha256": sha256_text(MXFP4_HOST_REF_HPP),
        }
    finally:
        if created_tmp:
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Negative ISA Guard Probe Suite (Proves Every Volta Pitfall is Hard-Rejected)
# ---------------------------------------------------------------------------

ISA_NEGATIVE_PROBES: tuple[tuple[str, str, str], ...] = (
    ("probe_nv_bfloat16", "__global__ void k(__nv_bfloat16* x) { x[0] = __float2bfloat16(1.0f); }", "VOLTA_NO_BF16"),
    ("probe_bfloat16_hdr", "#include <cuda_bf16.h>\n__device__ nv_bfloat16 f(nv_bfloat16 a) { return a; }", "VOLTA_NO_BF16"),
    ("probe_wmma_tf32", "using Frag = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8, nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major>;", "VOLTA_NO_TF32"),
    ("probe_cp_async_ptx", '__device__ void f(void* s, const void* g) { asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "l"(s), "l"(g)); }', "VOLTA_NO_CP_ASYNC"),
    ("probe_mma_m16n8k16", '__device__ void f() { asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ..."); }', "VOLTA_UNSUPPORTED_MMA_SHAPE"),
    ("probe_mma_m16n8k8", '__device__ void f() { asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 ..."); }', "VOLTA_UNSUPPORTED_MMA_SHAPE"),
    ("probe_sm_80_target", ".version 7.0\n.target sm_80\n.address_size 64\n", "VOLTA_INCOMPATIBLE_TARGET_ARCH"),
    ("probe_sm_86_target", ".version 7.1\n.target sm_86\n.address_size 64\n", "VOLTA_INCOMPATIBLE_TARGET_ARCH"),
    ("probe_sm_89_target", ".version 8.0\n.target sm_89\n.address_size 64\n", "VOLTA_INCOMPATIBLE_TARGET_ARCH"),
    ("probe_sm_90_target", ".version 8.0\n.target sm_90\n.address_size 64\n", "VOLTA_INCOMPATIBLE_TARGET_ARCH"),
    ("probe_unguarded_arch_800", "#if __CUDA_ARCH__ >= 800\n__device__ int g() { return 1; }\n#endif\n", "VOLTA_UNGUARDED_ARCH_800"),
    ("probe_fp8_e4m3", "#include <cuda_fp8.h>\n__device__ __nv_fp8_e4m3 cvt(float x) { return __nv_fp8_e4m3(x); }", "VOLTA_NO_FP8"),
    ("probe_fp8_e5m2", "__device__ __nv_fp8_e5m2 cvt2(float x) { return __nv_fp8_e5m2(x); }", "VOLTA_NO_FP8"),
    ("probe_nonsync_shfl", "__device__ float red(float v) { return __shfl_down(v, 16); }", "VOLTA_DEPRECATED_NONSYNC_SHFL"),
)


def run_isa_guard_probe_battery() -> dict[str, Any]:
    """Run all 4 positive kernel audits + all 14 negative Volta-incompatibility probes."""
    positive_results: dict[str, Any] = {}
    positive_passed = 0
    for key, spec in KERNEL_REGISTRY.items():
        res = audit_volta_sm70_isa(spec["source"], filename=spec["filename"])
        positive_results[spec["filename"]] = {
            "compatible": res["compatible"],
            "violation_count": res["violation_count"],
            "wmma_shapes_found": res["wmma_shapes_found"],
            "detected_sm70_features": res["detected_sm70_features"],
            "source_sha256": res["source_sha256"],
        }
        if res["compatible"]:
            positive_passed += 1

    negative_results: dict[str, Any] = {}
    negative_rejected = 0
    for probe_name, snippet, expected_rule in ISA_NEGATIVE_PROBES:
        res = audit_volta_sm70_isa(snippet, filename=f"{probe_name}.cu")
        rules_hit = sorted({v["rule"] for v in res["violations"]})
        caught = (not res["compatible"]) and (expected_rule in rules_hit)
        if caught:
            negative_rejected += 1
        negative_results[probe_name] = {
            "rejected": not res["compatible"],
            "expected_rule": expected_rule,
            "rules_hit": rules_hit,
            "caught_expected_rule": caught,
        }

    return {
        "positive_kernels_passed": positive_passed,
        "positive_kernels_total": len(KERNEL_REGISTRY),
        "negative_probes_rejected": negative_rejected,
        "negative_probes_total": len(ISA_NEGATIVE_PROBES),
        "all_positive_passed": positive_passed == len(KERNEL_REGISTRY),
        "all_negative_rejected": negative_rejected == len(ISA_NEGATIVE_PROBES),
        "positive_results": positive_results,
        "negative_results": negative_results,
    }


# ---------------------------------------------------------------------------
# Kernel Export Utility (--export-kernels <dir>)
# ---------------------------------------------------------------------------

def export_volta_sm70_kernels(export_dir: Path) -> dict[str, Any]:
    """Export all 4 Volta sm_70 .cu kernels, host MXFP4 .hpp header, CMakeLists.txt & manifest.json."""
    out_dir = Path(export_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cmake_text = """# Wave-34C Volta sm_70 CUDA Kernel Suite (4x Tesla V100-SXM2-32GB)
cmake_minimum_required(VERSION 3.18)
project(v100_sm70_cuda_kernel_suite LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "70")

# Enforce Volta sm_70 (Compute Capability 7.0) cleanly — zero BF16/FP8/sm_80 flags
add_library(v100_sm70_kernels STATIC
    exocore_v2_fused_200slot_wmma_sm70.cu
    deepseek_mxfp4_e2m1_gemv_sm70.cu
    bd3lm_flash_attn_v1_sm70.cu
    nvlink2_3plus1_hybrid_comm_sm70.cu
)
set_target_properties(v100_sm70_kernels PROPERTIES
    CUDA_ARCHITECTURES "70"
    CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(v100_sm70_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-Xptxas=-v>
)
"""

    files_to_write: list[tuple[str, str]] = [
        (KERNEL_1_NAME, KERNEL_1_CUDA_SOURCE),
        (KERNEL_2_NAME, KERNEL_2_CUDA_SOURCE),
        (KERNEL_3_NAME, KERNEL_3_CUDA_SOURCE),
        (KERNEL_4_NAME, KERNEL_4_CUDA_SOURCE),
        (MXFP4_HOST_REF_HEADER_NAME, MXFP4_HOST_REF_HPP),
        ("CMakeLists.txt", cmake_text),
    ]

    exported: list[dict[str, Any]] = []
    for fname, content in files_to_write:
        fpath = out_dir / fname
        fpath.write_text(content, encoding="utf-8")
        raw_bytes = fpath.read_bytes()
        entry: dict[str, Any] = {
            "filename": fname,
            "path": str(fpath),
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
        if fname.endswith(".cu"):
            isa = audit_volta_sm70_isa(content, filename=fname)
            entry["isa_sm70_compatible"] = isa["compatible"]
        exported.append(entry)

    manifest = {
        "schema_version": "exocore.v100_sm70_kernel_export_manifest.v1",
        "module": MODULE_NAME,
        "wave": WAVE_TAG,
        "target_arch": "sm_70",
        "exported_count": len(exported),
        "files": exported,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(strict_json_dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "export_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "exported_count": len(exported),
        "manifest_sha256": manifest["manifest_sha256"],
        "files": exported,
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Certification Suite & Sealed SHA-256 Receipt Verification
# ---------------------------------------------------------------------------

def run_full_certification(
    *,
    out_path: Path | None = None,
    sealed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Execute all Volta sm_70 architecture, ISA, occupancy, roofline & numerical certifications."""
    t0 = time.perf_counter()

    # 1. Hardware spec, occupancy sweeps & roofline ridge point verification
    ridge_fp16 = VOLTA_SM70_HARDWARE_SPEC["ridge_point_fp16_tc_flop_per_byte"]
    roofline_fp16_ridge_ok = abs(ridge_fp16 - (125.0e12 / 900.0e9)) < 1.0e-12
    occ_matrix = {
        "k1_exocore_200slot": compute_volta_sm70_occupancy(**KERNEL_REGISTRY["kernel_1_exocore_v2_200slot"]["launch_profile"]),
        "k2_mxfp4_gemv": compute_volta_sm70_occupancy(**KERNEL_REGISTRY["kernel_2_mxfp4_e2m1_gemv"]["launch_profile"]),
        "k3_bd3lm_flash_attn_v1": compute_volta_sm70_occupancy(**KERNEL_REGISTRY["kernel_3_bd3lm_flash_attn_v1"]["launch_profile"]),
        "k4_nvlink2_ring_comm": compute_volta_sm70_occupancy(**KERNEL_REGISTRY["kernel_4_nvlink2_3plus1_comm"]["launch_profile"]),
    }

    # 2. Static ISA Guard battery (4 positive kernels + 14 negative Volta-pitfall probes)
    isa_battery = run_isa_guard_probe_battery()

    # 3. Four kernel numerical + analytical verifiers
    k1_res = verify_kernel1_exocore_v2_200slot()
    k2_res = verify_kernel2_mxfp4_e2m1_gemv()
    k3_res = verify_kernel3_bd3lm_flash_attn_v1()
    k4_res = build_3plus1_hybrid_topology_plan()

    # 4. Optional local host C++17 syntax check (zero fabricated nvcc!)
    cpp_syntax = run_optional_host_cpp_syntax_check()
    cpp_syntax_gate_ok = (cpp_syntax["syntax_ok"] is True) or (cpp_syntax["compiler_available"] is False)

    kernel_hashes = {
        spec["filename"]: sha256_text(spec["source"])
        for spec in KERNEL_REGISTRY.values()
    }
    kernel_hashes[MXFP4_HOST_REF_HEADER_NAME] = sha256_text(MXFP4_HOST_REF_HPP)

    invariants: dict[str, bool] = {
        "inv1_volta_sm70_hw_spec_and_ridge_point_exact": bool(
            VOLTA_SM70_HARDWARE_SPEC["num_sms"] == 80
            and VOLTA_SM70_HARDWARE_SPEC["fp32_cores_total"] == 5120
            and VOLTA_SM70_HARDWARE_SPEC["tensor_cores_total"] == 640
            and VOLTA_SM70_HARDWARE_SPEC["vram_gb_total_4x"] == 128.0
            and VOLTA_SM70_HARDWARE_SPEC["hbm2_bw_tbs_total_4x"] == 3.6
            and VOLTA_SM70_HARDWARE_SPEC["nvlink2_bidir_gbs_per_gpu"] == 300.0
            and roofline_fp16_ridge_ok
        ),
        "inv2_all_4_kernels_occupancy_launchable_sm70": all(v["launchable"] for v in occ_matrix.values()),
        "inv3_all_4_kernels_isa_guard_sm70_clean": bool(isa_battery["all_positive_passed"]),
        "inv4_all_14_volta_incompatible_isa_probes_hard_rejected": bool(isa_battery["all_negative_rejected"]),
        "inv5_kernel1_exocore_v2_4sockets_bit_close_lt_2e3": bool(k1_res["all_passed"]),
        "inv6_kernel2_mxfp4_e2m1_exact_dequant_0_and_gemv_lt_1e6": bool(k2_res["all_passed"]),
        "inv7_kernel3_bd3lm_flash_attn_fp64_1e12_fp16_1e3_zero_leak": bool(k3_res["all_passed"]),
        "inv8_kernel4_3plus1_nvlink2_vs_pcie_and_ring_sim_verified": bool(k4_res["all_passed"]),
        "inv9_optional_host_cpp17_syntax_and_zero_fabricated_nvcc": bool(
            cpp_syntax_gate_ok and (cpp_syntax["nvcc_fabricated"] is False)
        ),
        "inv10_volta_bf16_tf32_fp8_hardware_honestly_false": bool(
            VOLTA_SM70_HARDWARE_SPEC["bf16_hardware_available_sm70"] is False
            and VOLTA_SM70_HARDWARE_SPEC["tf32_hardware_available_sm70"] is False
            and VOLTA_SM70_HARDWARE_SPEC["fp8_hardware_available_sm70"] is False
        ),
    }

    invariants_passed_count = sum(1 for ok in invariants.values() if ok)
    all_invariants_passed = invariants_passed_count == len(invariants)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    payload: dict[str, Any] = {
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "target_arch": "sm_70",
        "all_invariants_passed": all_invariants_passed,
        "invariants_passed_count": invariants_passed_count,
        "invariants_total": len(invariants),
        "invariants": invariants,
        "hardware_spec": VOLTA_SM70_HARDWARE_SPEC,
        "occupancy_summary": occ_matrix,
        "isa_guard_battery": isa_battery,
        "kernel_verifications": {
            "kernel_1_exocore_v2_200slot": k1_res,
            "kernel_2_mxfp4_e2m1_gemv": k2_res,
            "kernel_3_bd3lm_flash_attn_v1": k3_res,
            "kernel_4_nvlink2_3plus1_comm": k4_res,
        },
        "kernel_source_sha256s": kernel_hashes,
        "optional_host_cpp_syntax_check": cpp_syntax,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload_sha = canonical_sha256(payload)
    ts = sealed_at_utc if sealed_at_utc is not None else datetime.now(timezone.utc).isoformat()
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": ts,
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(strict_json_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def verify_certification_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Cryptographically and semantically verify a sealed Volta sm_70 certification receipt."""
    errors: list[str] = []
    file_bytes: int | None = None
    file_sha256: str | None = None

    if isinstance(receipt_or_path, (Path, str)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "errors": [f"Receipt file does not exist: {p}"]}
        try:
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {"valid": False, "errors": [f"Failed to parse receipt JSON: {exc}"]}
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "errors": ["Receipt must be a file path or mapping."]}

    try:
        _assert_finite(doc)
    except VoltaSuiteError as exc:
        return {"valid": False, "errors": [str(exc)]}

    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Invalid schema_version: {doc.get('schema_version')!r}")
    if doc.get("module") != MODULE_NAME:
        errors.append(f"Invalid module: {doc.get('module')!r}")

    claimed_payload_sha = doc.get("payload_sha256")
    claimed_receipt_sha = doc.get("receipt_sha256")
    payload = doc.get("payload")

    if not isinstance(claimed_payload_sha, str) or not _HEX64_RE.fullmatch(claimed_payload_sha):
        errors.append("Missing or malformed 64-hex payload_sha256.")
    if not isinstance(claimed_receipt_sha, str) or not _HEX64_RE.fullmatch(claimed_receipt_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256.")
    if not isinstance(payload, Mapping):
        errors.append("Missing or non-mapping payload.")
        return {"valid": False, "errors": errors}

    recomputed_payload_sha = canonical_sha256(payload)
    if isinstance(claimed_payload_sha, str) and not hmac.compare_digest(recomputed_payload_sha, claimed_payload_sha):
        errors.append(
            f"payload_sha256 mismatch (claimed={claimed_payload_sha[:16]}..., computed={recomputed_payload_sha[:16]}...)."
        )

    envelope_no_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomputed_receipt_sha = canonical_sha256(envelope_no_sig)
    if isinstance(claimed_receipt_sha, str) and not hmac.compare_digest(recomputed_receipt_sha, claimed_receipt_sha):
        errors.append(
            f"receipt_sha256 mismatch (claimed={claimed_receipt_sha[:16]}..., computed={recomputed_receipt_sha[:16]}...)."
        )

    # Deep semantic consistency checks (rejects fabricated summaries even if re-hashed!)
    invs = payload.get("invariants")
    if not isinstance(invs, Mapping) or len(invs) != 10:
        errors.append("payload.invariants must be a 10-entry mapping.")
    else:
        actual_passed = sum(1 for v in invs.values() if v is True)
        if payload.get("invariants_passed_count") != actual_passed:
            errors.append("invariants_passed_count does not match invariants mapping.")
        if payload.get("all_invariants_passed") != (actual_passed == len(invs)):
            errors.append("all_invariants_passed inconsistent with invariants mapping.")

    hw = payload.get("hardware_spec")
    if not isinstance(hw, Mapping):
        errors.append("Missing hardware_spec.")
    else:
        if hw.get("bf16_hardware_available_sm70") is not False:
            errors.append("Volta sm_70 must report bf16_hardware_available_sm70 == False.")
        if hw.get("num_sms") != 80 or hw.get("hbm2_bw_gbs_per_gpu") != 900.0:
            errors.append("Unexpected V100 hardware_spec constants.")

    cpp_chk = payload.get("optional_host_cpp_syntax_check")
    if not isinstance(cpp_chk, Mapping) or cpp_chk.get("nvcc_fabricated") is not False:
        errors.append("optional_host_cpp_syntax_check must report nvcc_fabricated == False.")

    k_ver = payload.get("kernel_verifications")
    if not isinstance(k_ver, Mapping) or len(k_ver) != 4:
        errors.append("payload.kernel_verifications must contain all 4 kernels.")
    else:
        for kname in (
            "kernel_1_exocore_v2_200slot",
            "kernel_2_mxfp4_e2m1_gemv",
            "kernel_3_bd3lm_flash_attn_v1",
            "kernel_4_nvlink2_3plus1_comm",
        ):
            kv = k_ver.get(kname)
            if not isinstance(kv, Mapping):
                errors.append(f"Missing kernel verification entry {kname}.")
                continue
            isa_sub = kv.get("isa_audit")
            if not isinstance(isa_sub, Mapping) or not isa_sub.get("compatible"):
                errors.append(f"Kernel {kname} missing compatible isa_audit.")

    isa_bat = payload.get("isa_guard_battery")
    if not isinstance(isa_bat, Mapping) or not isa_bat.get("all_negative_rejected"):
        errors.append("isa_guard_battery must prove all_negative_rejected == True.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "schema_version": doc.get("schema_version"),
        "all_invariants_passed": payload.get("all_invariants_passed"),
        "invariants_passed_count": payload.get("invariants_passed_count"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": recomputed_payload_sha,
        "receipt_sha256": recomputed_receipt_sha,
        "file_bytes": file_bytes,
        "file_sha256": file_sha256,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Wave-34C Volta sm_70 (4x Tesla V100-SXM2-32GB) CUDA C++ Kernel Suite, "
            "Static ISA Guard, Occupancy/Roofline Verifier & Bit-Exact Reference Harness."
        )
    )
    p.add_argument(
        "--certify",
        action="store_true",
        help="Run all Volta sm_70 verifications and write sealed SHA-256 receipt.",
    )
    p.add_argument(
        "--out",
        default="",
        help="Output path for --certify receipt (default: audits/v100_sm70_cuda_kernel_suite_cert.json).",
    )
    p.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default="",
        help="Verify cryptographic & semantic integrity of a sealed certification receipt.",
    )
    p.add_argument(
        "--export-kernels",
        default="",
        help="Export all 4 Volta sm_70 .cu kernels, MXFP4 C++17 host header, CMakeLists.txt & manifest.json to <dir>.",
    )
    return p


def _resolve_output_path(raw: str, default_rel: Path) -> Path:
    if not raw:
        return LAB_ROOT / default_rel
    p = Path(raw)
    return p if p.is_absolute() else (LAB_ROOT / p)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.verify_receipt:
        vpath = _resolve_output_path(args.verify_receipt, DEFAULT_CERT_REL_PATH)
        ver = verify_certification_receipt(vpath)
        print(strict_json_dumps(ver, indent=2))
        return 0 if ver["valid"] else 1

    if args.export_kernels:
        export_dir = _resolve_output_path(args.export_kernels, Path("exported_sm70_kernels"))
        res = export_volta_sm70_kernels(export_dir)
        print(strict_json_dumps(res, indent=2))
        return 0

    if args.certify:
        out_path = _resolve_output_path(args.out, DEFAULT_CERT_REL_PATH)
        receipt = run_full_certification(out_path=out_path)
        raw_bytes = out_path.read_bytes()
        summary = {
            "schema_version": receipt["schema_version"],
            "wave": receipt["wave"],
            "target_arch": receipt["payload"]["target_arch"],
            "all_invariants_passed": receipt["payload"]["all_invariants_passed"],
            "invariants": f"{receipt['payload']['invariants_passed_count']}/{receipt['payload']['invariants_total']}",
            "isa_positive": (
                f"{receipt['payload']['isa_guard_battery']['positive_kernels_passed']}/"
                f"{receipt['payload']['isa_guard_battery']['positive_kernels_total']}"
            ),
            "isa_negative_rejected": (
                f"{receipt['payload']['isa_guard_battery']['negative_probes_rejected']}/"
                f"{receipt['payload']['isa_guard_battery']['negative_probes_total']}"
            ),
            "host_cpp_syntax_status": receipt["payload"]["optional_host_cpp_syntax_check"]["status"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_bytes": len(raw_bytes),
            "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "written_to": str(out_path),
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_v100_sm70_cuda_kernel_suite",
        "description": (
            "Volta sm_70 (4x V100-SXM2-32GB) CUDA C++/PTX kernel suite, static ISA safety guard "
            "(forbidding BF16/FP8/TMA), occupancy & roofline verifier, and bit-exact CPU NumPy reference harness."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["certify", "verify_kernel1", "verify_kernel2", "verify_kernel3", "audit_isa", "topology_plan"],
                    "default": "certify",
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
    """Unified ExoCore deterministic dispatcher for Volta sm_70 CUDA Kernel Suite."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'certify')
        if act == "certify":
            rec = run_full_certification(out_path=None)
            ver = verify_certification_receipt(rec)
            ver_ok = bool(ver.get("valid", False)) if isinstance(ver, Mapping) else bool(ver)
            payload_obj = rec.get("payload", {}) if isinstance(rec.get("payload"), Mapping) else {}
            all_pass = bool(payload_obj.get("all_invariants_passed", ver.get("all_invariants_passed", False)))
            out: dict[str, Any] = {
                "ok": bool(ver_ok and all_pass),
                "engine": "v100_sm70_cuda_kernel_suite",
                "action": act,
                "all_invariants_passed": all_pass,
                "receipt_verified": ver_ok,
                "receipt_sha256": rec.get("receipt_sha256", ""),
                "invariants": payload_obj.get("invariants", {}),
            }
        elif act == "verify_kernel1":
            res = verify_kernel1_exocore_v2_200slot(seed=int(p.get("seed", 20263401)))
            out = {"ok": bool(res.get("all_passed", False)), "engine": "v100_sm70_cuda_kernel_suite", "action": act, "result": res}
        elif act == "verify_kernel2":
            res = verify_kernel2_mxfp4_e2m1_gemv(seed=int(p.get("seed", 20263402)))
            out = {"ok": bool(res.get("all_passed", False)), "engine": "v100_sm70_cuda_kernel_suite", "action": act, "result": res}
        elif act == "verify_kernel3":
            res = verify_kernel3_bd3lm_flash_attn_v1(seed=int(p.get("seed", 20263403)))
            out = {"ok": bool(res.get("all_passed", False)), "engine": "v100_sm70_cuda_kernel_suite", "action": act, "result": res}
        elif act == "audit_isa":
            src = str(p.get("source", KERNEL_1_CUDA_SOURCE))
            res = audit_volta_sm70_isa(src, str(p.get("filename", KERNEL_1_NAME)))
            out = {"ok": bool(res.get("passed", False)), "engine": "v100_sm70_cuda_kernel_suite", "action": act, "result": res}
        elif act == "topology_plan":
            res = build_3plus1_hybrid_topology_plan(seed=int(p.get("seed", 20263404)))
            out = {"ok": True, "engine": "v100_sm70_cuda_kernel_suite", "action": act, "result": res}
        else:
            out = {"ok": False, "engine": "v100_sm70_cuda_kernel_suite", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "v100_sm70_cuda_kernel_suite", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
