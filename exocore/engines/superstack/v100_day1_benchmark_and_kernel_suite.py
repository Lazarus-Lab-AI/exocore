#!/usr/bin/env python3
"""Wave 21H: Tool #72 & Super-Engine #39 — Volta sm_70 & Dual-Xeon Broadwell-EP 44C
Day-1 Physical Hardware Activation, Benchmark & Kernel Engineering Suite.

Engineered specifically for ExoCore `exocore-host` workstation upgrade:
  - Chassis / Host: Dual-Socket Workstation (`1300W` internal PSU, low-line 115-120V derate vs 230-240V)
  - CPU Upgrade: Dual Xeon Haswell-EP 28C (`28C/56T`, 70 MB L3, DDR4-2133, 2.60 GHz base)
              -> Dual Xeon Broadwell-EP 44C (`44C/88T`, 110 MB L3, DDR4-2400, 2.20 GHz base)
  - GPU Rig: 4x NVIDIA Tesla V100-SXM2-32GB (`128 GiB` total HBM2, Volta `sm_70`, 300W stock TDP)
             on quad SXM2 carrier via PEX8749 PCIe Gen3 switch / 4x SFF-8654 (SlimSAS)
  - Dedicated GPU PSU: Corsair HX1500i (`1500W` on 200-240V / `~1200-1300W` safe continuous on 120V)
  - Memory & Storage: `503.78 GiB` DDR4 ECC RDIMM + `3.7 TB` NVMe SSD

Six Deep, Execution-Verified Hardware & Kernel Engineering Actions:
  1. `plan_4xv100_model_placement`:
       Exact VRAM & host RAM placement solver for `Frontier-MoE-Flash` (367 GB BF16/MXFP4
       + DSpark + F16 vision), `Inkling-2-Mini` (Q8_0), `Nemotron-Cascade-3` (30B-A3B), and
       `Qwen3.8-27B` across 4x V100 32 GB (`128 GiB` total HBM2). Strictly enforces `>= 2.5 GiB`
       per-card CUDA/KV headroom, Volta `bf16_mma_hardware_available(700) == False` -> F16/Q8_0
       repack math, PCIe Gen3 `--split-mode layer` vs NVLink topology check, and exact generated
       `llama-server` `-ngl` & `-ot` flags (plus 3+1 multi-model co-residency verification).
  2. `volta_sm70_kernel_roofline`:
       Exact Volta `sm_70` (GV100) hardware roofline, occupancy, and NumPy-simulated 32-bank
       shared-memory conflict calculator (`80` SMs, `64` warps/SM max, `65,536` 32-bit regs/SM,
       `96 KB` configurable shared memory/SM, `900 GB/s` HBM2, `125 TFLOP/s` FP16 Tensor Core
       HMMA.884, `15.7 TFLOP/s` FP32, `7.8 TFLOP/s` FP64, zero BF16/FP8/cp.async/ldmatrix).
       Analyzes GEMM / MLA / FlashAttention tile configs, arithmetic intensity, exact occupancy
       limiter (`registers` vs `shared_memory` vs `warps_per_block` vs `blocks_per_sm`), wave
       quantization across 80 SMs, and exact 32-bank conflict serialization stride.
  3. `xeon_broadwell_numa_topology_plan`:
       Compares Dual Xeon Haswell-EP 28C (`28C/56T`, 70 MB L3, DDR4-2133, 2.60 GHz) vs Dual Xeon
       Broadwell-EP 44C (`44C/88T`, 110 MB L3, DDR4-2400, 2.20 GHz) for CPU-resident MoE experts +
       Engram table. Computes exact NUMA node pinning, optimal physical core count for
       `llama-server -t` (never hyperthreads for AVX2 FMA!), OpenBLAS/PyTorch single-thread guard
       for tiny ExoCore bus tensors, and exact 8-channel DDR4 bandwidth ceilings (`~136.5 GB/s` v3
       vs `153.6 GB/s` v4) to yield HONEST, non-inflated tok/s bounds.
  4. `power_thermal_psu_envelope_audit`:
       Exact electrical & thermal safety verifier for Dual-Socket Workstation (`1300W` internal PSU, low-line
       115V/120V derate vs 230V/240V) + external Corsair HX1500i (`1500W` on 240V / `~1200-1300W`
       continuous safe budget on 120V) powering 4x V100 SXM2 (300W stock TDP vs `-pl 180/200/250`).
       Computes exact wall AC draw via PSU load-efficiency curves, NEC 80% continuous load rule
       breaker margins (15A / 20A circuits, single vs split circuits), and passive-heatsink HBM2
       85C thermal airflow CFM requirements.
  5. `day1_driver_and_build_gate_check`:
       Validates a live or simulated hardware probe dict (`driver_version`, `cuda_version`,
       `kernel_version`, `gpu_list`, `pcie_link_width`, `nvlink_matrix`, `cpu_model`, `ecc_errors`)
       against all strict Volta `sm_70` gates: closed proprietary driver branch `580.x` (NOT open
       kernel modules!), CUDA `12.x <= 12.9` (NOT CUDA 13 which drops Volta!),
       `-DCMAKE_CUDA_ARCHITECTURES=70`, PCIe Gen3 x16/x8 link verification, ECC clean check, and
       returns a structured `GO / HOLD` decision with exact remediation commands.
  6. `generate_day1_acceptance_protocol`:
       Generates a complete, tamper-evident SHA-256-sealed Day-1 bring-up & A/B benchmark
       specification comparing pre-upgrade CPU baselines (`5.12 tok/s` DeepSeek, `7.47-11.8 tok/s`
       Inkling, `14.2-15.7 tok/s` Nemotron, `2.12 tok/s` Qwen3.8-27B) against Day-1 4x V100 +
       Broadwell-EP 44C targets/measurements with explicit pass/fail and rollback criteria.

Strict Lab Safety & Hygiene Guarantees:
  - Pure Python stdlib + NumPy ONLY (ZERO scipy, torch, subprocess, socket, network, SSH)
  - ZERO eval / exec / compile / __import__ / pickle / yaml / shell=True
  - Strict fail-closed input validation & finite JSON serialization (`allow_nan=False`)
  - Deterministic, zero side effects, 0 DeepAudit findings
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import re
import shlex
import sys
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Fail-Closed Resource Limits
# ---------------------------------------------------------------------------
MODULE_NAME = "v100_day1_benchmark_and_kernel_suite"
MODULE_VERSION = "1.0.0"
TOOL_NUMBER = 72
SUPER_ENGINE_NUMBER = 39
WAVE_TAG = "Wave 21H"
SCHEMA_VERSION = "exocore.v100_day1_benchmark_and_kernel_suite.v1"
PROTOCOL_SCHEMA_VERSION = "exocore.v100_day1_acceptance_protocol.v1"

MAX_INPUT_NESTING_DEPTH = 24
MAX_INPUT_NODES = 8_000
MAX_JSON_ARG_BYTES = 262_144
MAX_STR_BYTES = 32_768
MAX_ERROR_CHARS = 600

GIB_BYTES = float(1024 ** 3)
MIB_BYTES = float(1024 ** 2)
GB_SI_BYTES = float(1000 ** 3)
GIB_PER_GB_SI = GB_SI_BYTES / GIB_BYTES  # 0.9313225746154785

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "plan_4xv100_model_placement",
    "volta_sm70_kernel_roofline",
    "xeon_broadwell_numa_topology_plan",
    "power_thermal_psu_envelope_audit",
    "day1_driver_and_build_gate_check",
    "generate_day1_acceptance_protocol",
)


# ---------------------------------------------------------------------------
# Authoritative Volta sm_70, Xeon E5 v3/v4, PSU & Workstation Specs
# ---------------------------------------------------------------------------
VOLTA_SM70_SPECS: dict[str, Any] = {
    "arch": "sm_70",
    "compute_capability": 700,
    "compute_capability_str": "7.0",
    "gpu_name": "NVIDIA Tesla V100-SXM2-32GB",
    "die": "GV100",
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
    "default_smem_per_block_bytes": 49_152,   # 48 KiB default without opt-in
    "max_smem_per_sm_bytes": 98_304,          # 96 KiB max configurable out of 128 KiB L1/SMEM
    "max_smem_per_block_bytes": 98_304,       # 96 KiB opt-in max per CTA
    "unified_l1_smem_bytes": 131_072,         # 128 KiB unified L1/SMEM
    "smem_carveout_kb_options": (0, 8, 16, 32, 64, 96),
    "smem_banks": 32,
    "smem_bank_width_bytes": 4,
    "l2_cache_mib": 6.0,
    "vram_gib": 32.0,
    "ecc_usable_vram_gib": 31.75,             # ~32,510 MiB ECC-usable
    "hbm2_bw_gbs": 900.0,
    "fp16_tc_tflops": 125.0,                  # HMMA.884 Tensor Core FP16
    "fp32_tflops": 15.7,
    "fp64_tflops": 7.8,
    "int8_dp4a_tops": 62.8,
    "tdp_sxm2_w": 300.0,
    "tdp_pcie_w": 250.0,
    "hbm2_max_temp_c": 85.0,
    "core_throttle_temp_c": 87.0,
    "nvlink2_uni_gbs": 150.0,
    "pcie_gen3_x16_theoretical_gbs": 15.754,
    "pcie_gen3_x16_effective_gbs": 12.0,
    "pcie_gen3_x8_theoretical_gbs": 7.877,
    "pcie_gen3_x8_effective_gbs": 6.2,
    "wmma_instruction": "HMMA.884 (wmma 16x16x16 FP16)",
    "bf16_mma_native": False,
    "fp8_mma_native": False,
    "cp_async_native": False,
    "ldmatrix_native": False,
    "tma_wgmma_native": False,
    "fp16_tc_ridge_flop_per_byte": round(125_000.0 / 900.0, 4),  # 138.8889
    "fp32_ridge_flop_per_byte": round(15_700.0 / 900.0, 4),      # 17.4444
    "fp64_ridge_flop_per_byte": round(7_800.0 / 900.0, 4),       # 8.6667
    "recommended_driver_branch": "580.x (proprietary closed kernel modules ONLY)",
    "open_kernel_modules_supported": False,
    "cuda_min_supported": "11.8",
    "cuda_optimal_range": "12.6-12.8",
    "cuda_max_supported": "12.9",
    "cuda_volta_dropped": "13.0",
}

WORKSTATION_SPEC: dict[str, Any] = {
    "hostname": "exocore-host",
    "chassis": "Dual-Socket Workstation",
    "num_gpus": 4,
    "gpu_sku": "v100_sxm2_32gb",
    "gpu_carrier": "Quad SXM2 carrier via PEX8749 PCIe Gen3 switch / 4x SFF-8654",
    "per_gpu_vram_gib": 32.0,
    "total_vram_gib": 128.0,
    "min_cuda_kv_headroom_per_gpu_gib": 2.5,
    "host_ram_gib": 503.78,
    "nvme_tb": 3.7,
    "internal_psu_name": "Dual-Socket Workstation 1300W (80 Plus Gold)",
    "internal_psu_240v_dc_w": 1300.0,
    "internal_psu_120v_derated_dc_w": 1100.0,
    "external_psu_name": "Corsair HX1500i (80 Plus Platinum)",
    "external_psu_240v_dc_w": 1500.0,
    "external_psu_120v_continuous_safe_dc_w": 1250.0,
    "external_psu_120v_budget_range_w": (1200.0, 1300.0),
}

XEON_CPU_SPECS: dict[str, dict[str, Any]] = {
    "xeon_haswell_28c": {
        "sku": "xeon_haswell_28c",
        "display_name": "Dual Intel Xeon Haswell-EP 28C",
        "microarchitecture": "Haswell-EP (22nm)",
        "sockets": 2,
        "cores_per_socket": 14,
        "physical_cores": 28,
        "logical_threads": 56,
        "l3_cache_per_socket_mb": 35.0,
        "total_l3_cache_mb": 70.0,
        "ddr4_speed_mts": 2133.3333,
        "ddr4_label": "DDR4-2133",
        "channels_per_socket": 4,
        "total_channels": 8,
        "theoretical_ddr4_bw_gbs": round(8.0 * 2133.3333 * 8.0 / 1000.0, 2),  # 136.53 GB/s
        "sustained_stream_efficiency": 0.72,
        "moe_gather_bw_efficiency": 0.61,
        "base_clock_ghz": 2.60,
        "all_core_avx2_ghz": 2.80,
        "max_turbo_ghz": 3.60,
        "avx2_fma_units_per_core": 2,
        "qpi_links": 2,
        "qpi_gt_s": 9.6,
        "tdp_per_socket_w": 145.0,
        "total_cpu_tdp_w": 290.0,
        "os_reserve_cores": 4,
        "optimal_decode_threads": 24,
        "optimal_prefill_threads": 26,
        "socket0_physical_range": "0-13",
        "socket1_physical_range": "14-27",
        "ht_sibling_range": "28-55",
    },
    "xeon_broadwell_44c": {
        "sku": "xeon_broadwell_44c",
        "display_name": "Dual Intel Xeon Broadwell-EP 44C",
        "microarchitecture": "Broadwell-EP (14nm)",
        "sockets": 2,
        "cores_per_socket": 22,
        "physical_cores": 44,
        "logical_threads": 88,
        "l3_cache_per_socket_mb": 55.0,
        "total_l3_cache_mb": 110.0,
        "ddr4_speed_mts": 2400.0,
        "ddr4_label": "DDR4-2400",
        "channels_per_socket": 4,
        "total_channels": 8,
        "theoretical_ddr4_bw_gbs": round(8.0 * 2400.0 * 8.0 / 1000.0, 2),  # 153.60 GB/s
        "sustained_stream_efficiency": 0.74,
        "moe_gather_bw_efficiency": 0.64,
        "base_clock_ghz": 2.20,
        "all_core_avx2_ghz": 2.50,
        "max_turbo_ghz": 3.60,
        "avx2_fma_units_per_core": 2,
        "qpi_links": 2,
        "qpi_gt_s": 9.6,
        "tdp_per_socket_w": 145.0,
        "total_cpu_tdp_w": 290.0,
        "os_reserve_cores": 4,
        "optimal_decode_threads": 36,     # Saturates 8x DDR4-2400 channels with lower barrier sync tax
        "optimal_prefill_threads": 40,    # Maximizes AVX2 FMA throughput while preserving OS/CUDA feeder cores
        "socket0_physical_range": "0-21",
        "socket1_physical_range": "22-43",
        "ht_sibling_range": "44-87",
    },
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q8_0_q4_0": (34.0 + 18.0) / 64.0,
}

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "frontier_moe_flash": {
        "model_key": "frontier_moe_flash",
        "display_name": "Frontier-MoE-Flash",
        "architecture": "deepseek41_moe_mla_engram",
        "total_params_b": 748.49,
        "active_params_b": 16.0,
        "total_disk_gb": 367.0,
        "total_disk_gib": round(367.0 * GIB_PER_GB_SI, 2),  # 341.80 GiB
        "num_layers": 40,
        "encoder_layer_range": (0, 19),
        "decoder_layer_range": (20, 39),
        "dense_attn_shared_gib": 22.0,       # All 40 layers dense + CSA2/MLA + shared experts (F16/BF16)
        "moe_layer_mxfp4_gib": 6.7236,       # 268.945 GiB / 40 routed MXFP4 expert layers
        "engram_table_default_gib": 50.85,   # Compact 367 GB GGUF Engram table (or 185.0 GiB full BF16)
        "engram_table_full_bf16_gib": 185.0,
        "dspark_q8_gib": 7.40,
        "dspark_bf16_gib": 14.20,
        "mmproj_f16_gib": 0.90,
        "mmproj_bf16_gib": 0.90,
        "default_weight_dtype": "bf16_mxfp4",
        "default_drafter_dtype": "q8_0",
        "default_mmproj_dtype": "f16",
        "attention_type": "mla_csa2",
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "num_kv_heads": 1,
        "head_dim": 128,
        "default_ctx": 65_536,
        "default_kv_k": "q8_0",
        "default_kv_v": "q8_0",
        "default_gpu_ids": (0, 1, 2),
        "active_expert_bytes_per_layer_mib": 148.0,
        "gguf_path_template": "models/frontier-moe-infatoshi-gguf/Frontier-MoE-Flash-Infatoshi-F16-MXFP4-00001-of-00008.gguf",
        "dspark_path_template": "models/frontier-moe-infatoshi-gguf/Frontier-MoE-Flash-Infatoshi-DSpark-Q8_0.gguf",
        "mmproj_path_template": "models/frontier-moe-infatoshi-gguf/mmproj-Frontier-MoE-Flash-Infatoshi-F16.gguf",
        "is_hybrid_cpu_moe": True,
    },
    "inkling_2_mini": {
        "model_key": "inkling_2_mini",
        "display_name": "Inkling-2-Mini-Unbound-v3.1",
        "architecture": "looped_moe_gqa_3x",
        "total_params_b": 26.4,
        "active_params_b": 3.4,
        "num_layers": 48,        # 16 physical blocks x 3 loops = 48 effective KV layers
        "physical_layers": 16,
        "weights_by_quant_gib": {
            "Q8_0": 25.90,
            "Q6_K": 20.60,
            "Q4_K_M": 15.20,
            "F16": 49.17,
            "BF16": 49.17,
        },
        "default_quant": "Q8_0",
        "dspark_q8_gib": 0.48,
        "dspark_bf16_gib": 0.92,
        "mmproj_f16_gib": 0.95,
        "mmproj_bf16_gib": 0.95,
        "default_drafter_dtype": "q8_0",
        "default_mmproj_dtype": "f16",
        "attention_type": "gqa",
        "num_kv_layers": 48,
        "num_kv_heads": 8,
        "head_dim": 128,
        "default_ctx": 32_768,
        "default_kv_k": "q8_0",
        "default_kv_v": "q4_0",
        "default_gpu_ids": (3,),
        "gguf_path_template": "models/inkling-2-mini-uncensored-gguf/Inkling-2-Mini-Unbound-v3.1-Q8_0.gguf",
        "dspark_path_template": "models/inkling-2-mini-uncensored-gguf/dspark-Inkling-2-Mini-Q8_0.gguf",
        "mmproj_path_template": "models/inkling-2-mini-uncensored-gguf/mmproj-Inkling-2-Mini-F16.gguf",
        "is_hybrid_cpu_moe": False,
    },
    "nemotron_cascade_3": {
        "model_key": "nemotron_cascade_3",
        "display_name": "NVIDIA-Nemotron-Cascade-3-30B-A3B",
        "architecture": "hybrid_mamba2_moe_gqa",
        "total_params_b": 31.6,
        "active_params_b": 3.2,
        "num_layers": 52,        # 23 Mamba-2 + 23 MoE + 6 GQA attention
        "weights_by_quant_gib": {
            "IQ4_XS": 20.15,
            "Q4_K_S": 21.65,
            "Q4_K_M": 22.82,
            "Q5_K_M": 24.85,
            "Q6_K": 26.64,
            "Q8_0": 33.58,
            "BF16": 58.86,
            "F16": 58.86,
        },
        "default_quant": "Q4_K_M",
        "recurrent_state_gib": 0.0465,
        "dspark_q8_gib": 0.0,
        "mmproj_f16_gib": 0.0,
        "attention_type": "gqa",
        "num_kv_layers": 6,
        "num_kv_heads": 2,
        "head_dim": 128,
        "default_ctx": 65_536,
        "default_kv_k": "f16",
        "default_kv_v": "f16",
        "default_gpu_ids": (3,),
        "gguf_path_template": "models/nemotron-cascade-3-30b-a3b/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf",
        "is_hybrid_cpu_moe": False,
    },
    "qwen3_8_27b": {
        "model_key": "qwen3_8_27b",
        "display_name": "Qwen3.8-27B",
        "architecture": "dense_gqa_hybrid",
        "total_params_b": 27.0,
        "active_params_b": 27.0,
        "num_layers": 64,
        "weights_by_quant_gib": {
            "Q4_K_M": 16.40,
            "Q5_K_M": 19.10,
            "Q6_K": 21.90,
            "Q8_0": 28.60,
            "F16": 50.29,
            "BF16": 50.29,
        },
        "default_quant": "Q6_K",
        "dflash_q8_gib": 1.90,
        "mmproj_f16_gib": 0.90,
        "mmproj_bf16_gib": 0.90,
        "default_drafter_dtype": "q8_0",
        "default_mmproj_dtype": "f16",
        "attention_type": "gqa",
        "num_kv_layers": 16,     # Hybrid GatedDeltaNet + 16 full GQA attention layers
        "num_kv_heads": 8,
        "head_dim": 128,
        "recurrent_state_gib": 0.12,
        "default_ctx": 65_536,
        "default_kv_k": "q8_0",
        "default_kv_v": "q8_0",
        "default_gpu_ids": (3,),
        "gguf_path_template": "models/qwen3.8-27b-gguf/Qwen3.8-27B-Q6_K.gguf",
        "dflash_path_template": "models/qwen3.8-27b-gguf/dflash2-Qwen3.8-27B-Q8_0.gguf",
        "mmproj_path_template": "models/qwen3.8-27b-gguf/mmproj-Qwen3.8-27B-F16.gguf",
        "is_hybrid_cpu_moe": False,
    },
}

_MODEL_ALIASES: dict[str, str] = {
    "deepseek": "frontier_moe_flash",
    "frontier_moe": "frontier_moe_flash",
    "frontier-moe": "frontier_moe_flash",
    "frontier-moe-flash": "frontier_moe_flash",
    "frontier_moe_flash": "frontier_moe_flash",
    "inkling": "inkling_2_mini",
    "inkling2": "inkling_2_mini",
    "inkling-2-mini": "inkling_2_mini",
    "inkling_2_mini": "inkling_2_mini",
    "inkling-2-mini-unbound-v3.1": "inkling_2_mini",
    "nemotron": "nemotron_cascade_3",
    "nemotron-cascade-3": "nemotron_cascade_3",
    "nemotron_cascade_3": "nemotron_cascade_3",
    "nemotron-cascade-3-30b-a3b": "nemotron_cascade_3",
    "nemotron_30b_a3b": "nemotron_cascade_3",
    "qwen": "qwen3_8_27b",
    "qwen27b": "qwen3_8_27b",
    "qwen3.8-27b": "qwen3_8_27b",
    "qwen3_8_27b": "qwen3_8_27b",
}

PRE_UPGRADE_CPU_BASELINES: dict[str, dict[str, Any]] = {
    "frontier_moe_flash": {
        "model_name": "Frontier-MoE-Flash",
        "baseline_hardware": "Dual-Socket Workstation Dual Xeon Haswell-EP 28C (28C/56T) CPU-only, 503.78 GiB DDR4-2133",
        "decode_tps_low": 5.12,
        "decode_tps_high": 5.12,
        "decode_tps_reference": 5.12,
        "day1_expected_range_tps": (9.5, 16.5),
        "day1_min_accept_tps": 8.0,
        "min_vram_used_gib": 70.0,
        "assigned_gpus": [0, 1, 2],
        "notes": "Hybrid 3x V100 (all dense/CSA2/shared + DSpark + 8 MXFP4 decoder layers) + Broadwell-EP 44C DDR4-2400 CPU MoE/Engram.",
    },
    "inkling_2_mini": {
        "model_name": "Inkling-2-Mini (Q8_0 + DSpark)",
        "baseline_hardware": "Dual-Socket Workstation Dual Xeon Haswell-EP 28C (28C/56T) CPU-only",
        "decode_tps_low": 7.47,
        "decode_tps_high": 11.80,
        "decode_tps_reference": 9.635,
        "day1_expected_range_tps": (65.0, 125.0),
        "day1_min_accept_tps": 45.0,
        "min_vram_used_gib": 24.0,
        "assigned_gpus": [3],
        "notes": "100% resident on 1x V100 32 GB (900 GB/s HBM2) with Q8_0 weights + DSpark Q8_0 + q8_0/q4_0 KV.",
    },
    "nemotron_cascade_3": {
        "model_name": "Nemotron-Cascade-3 (30B-A3B Q4_K_M)",
        "baseline_hardware": "Dual-Socket Workstation Dual Xeon Haswell-EP 28C (28C/56T) CPU-only",
        "decode_tps_low": 14.20,
        "decode_tps_high": 15.70,
        "decode_tps_reference": 14.95,
        "day1_expected_range_tps": (85.0, 155.0),
        "day1_min_accept_tps": 60.0,
        "min_vram_used_gib": 21.0,
        "assigned_gpus": [3],
        "notes": "100% resident on 1x V100 32 GB (25.75 GiB @ 64K FP16 KV) with ngram-mod + --reasoning-budget.",
    },
    "qwen3_8_27b": {
        "model_name": "Qwen3.8-27B (Q6_K + DFlash-2)",
        "baseline_hardware": "Dual-Socket Workstation Dual Xeon Haswell-EP 28C (28C/56T) CPU-only (:18080 incumbent)",
        "decode_tps_low": 2.12,
        "decode_tps_high": 2.12,
        "decode_tps_reference": 2.12,
        "day1_expected_range_tps": (26.0, 48.0),
        "day1_min_accept_tps": 20.0,
        "min_vram_used_gib": 20.0,
        "assigned_gpus": [3],
        "notes": "Dense 27B Q6_K (~21.9 GiB) on 1x V100 32 GB (900 GB/s HBM2): ~28-35 tok/s raw, up to ~48 tok/s w/ DFlash-2.",
    },
}


# ---------------------------------------------------------------------------
# Volta sm_70 Hardware Capability Predicate
# ---------------------------------------------------------------------------
def bf16_mma_hardware_available(compute_capability: int = 700) -> bool:
    """Return True iff the CUDA compute capability has native BF16 Tensor Core MMA.

    Volta GV100 (`sm_70`, `compute_capability == 700`) and Turing (`sm_75`, `750`)
    have ZERO native BF16 MMA hardware; BF16 Tensor Cores arrived with Ampere (`sm_80`, `800`).
    """
    if isinstance(compute_capability, bool) or not isinstance(compute_capability, (int, np.integer)):
        raise ValueError("compute_capability must be an integer (e.g. 700 for sm_70, 800 for sm_80)")
    cc = int(compute_capability)
    if cc < 100 or cc > 2000:
        raise ValueError(f"compute_capability out of valid range [100, 2000]: {cc}")
    return cc >= 800


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Sanitization
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_NESTING_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iteratively validate nesting depth, node count, finite floats, and string byte caps."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeds maximum allowed ({max_depth})")
        if nodes > max_nodes:
            raise ValueError(f"Input node count exceeds maximum allowed ({max_nodes})")
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise ValueError(f"Non-finite floating-point value rejected: {cur!r}")
        elif isinstance(cur, str):
            if len(cur.encode("utf-8", errors="replace")) > MAX_STR_BYTES:
                raise ValueError(f"String argument exceeds maximum allowed bytes ({MAX_STR_BYTES})")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Object keys must be strings, got {type(k).__name__}")
                if len(k.encode("utf-8", errors="replace")) > MAX_STR_BYTES:
                    raise ValueError("Object key exceeds maximum allowed bytes")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert Python/NumPy objects to strictly finite JSON primitives."""
    if _depth > MAX_INPUT_NESTING_DEPTH + 4:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite output float detected: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(x, _depth + 1) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x, _depth + 1) for x in obj]
    raise TypeError(f"Unsupported type in JSON output: {type(obj).__name__}")


def _canonical_json(obj: Any) -> str:
    safe = _to_json_safe(obj)
    return json.dumps(safe, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _as_strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"'{name}' must be an integer, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}, got {iv}")
    return iv


def _as_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"'{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"'{name}' must be finite, got {val!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"'{name}' must be a boolean, got {type(val).__name__}")
    return val


def _normalize_model_key(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Model identifier must be a non-empty string")
    key = raw.strip().lower().replace(" ", "_")
    if key in _MODEL_ALIASES:
        return _MODEL_ALIASES[key]
    for alias, canon in _MODEL_ALIASES.items():
        if alias == key.replace("-", "_"):
            return canon
    raise ValueError(
        f"Unknown model '{raw}'. Supported models: {sorted(MODEL_CATALOG.keys())}"
    )


def _parse_version_tuple(version_str: Any, name: str) -> tuple[int, int, int]:
    if not isinstance(version_str, str) or not version_str.strip():
        raise ValueError(f"'{name}' must be a non-empty version string")
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", version_str.strip())
    if not m:
        raise ValueError(f"Could not parse '{name}' version string: {version_str!r}")
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) is not None else 0
    patch = int(m.group(3)) if m.group(3) is not None else 0
    return (major, minor, patch)


# ---------------------------------------------------------------------------
# Action 1: plan_4xv100_model_placement
# ---------------------------------------------------------------------------
def _compute_kv_cache_gib(
    spec: Mapping[str, Any],
    context_len: int,
    kv_k: str,
    kv_v: str,
    parallel_slots: int = 1,
) -> float:
    kv_k_l = kv_k.lower()
    kv_v_l = kv_v.lower()
    if kv_k_l not in KV_BYTES_PER_ELEM or kv_v_l not in KV_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported KV quant types: ctk={kv_k!r}, ctv={kv_v!r}")
    b_k = KV_BYTES_PER_ELEM[kv_k_l]
    b_v = KV_BYTES_PER_ELEM[kv_v_l]

    if spec["attention_type"] == "mla_csa2":
        # Frontier-MoE-Flash MLA/CSA2 stores compressed c_KV (kv_lora_rank) + k_rope per layer
        # (avg byte width across K/V cache quant types)
        avg_b = 0.5 * (b_k + b_v)
        bytes_per_tok_per_layer = (spec["kv_lora_rank"] + spec["qk_rope_head_dim"]) * avg_b
        total_bytes = spec["num_layers"] * bytes_per_tok_per_layer * context_len * parallel_slots
        return total_bytes / GIB_BYTES

    num_kv_layers = int(spec.get("num_kv_layers", spec["num_layers"]))
    num_kv_heads = int(spec["num_kv_heads"])
    head_dim = int(spec["head_dim"])
    bytes_per_tok = num_kv_layers * num_kv_heads * head_dim * (b_k + b_v)
    return (bytes_per_tok * context_len * parallel_slots) / GIB_BYTES


def _build_layer_range_regex(start_layer: int, end_layer: int) -> str:
    """Build exact llama.cpp `-ot` regex matching layer indices [start_layer..end_layer]."""
    if start_layer > end_layer:
        return ""
    if start_layer == 0 and end_layer == 39:
        return r"blk\.([0-9]|[1-3][0-9])\.ffn_.*_exps\.=CPU"
    indices = "|".join(str(i) for i in range(start_layer, end_layer + 1))
    return rf"blk\.({indices})\.ffn_.*_exps\.=CPU"


def _evaluate_bf16_repack(
    components: list[tuple[str, float, str]],
    compute_capability: int = 700,
) -> dict[str, Any]:
    """Audit GPU-resident BF16 components against Volta sm_70 `bf16_mma_hardware_available`."""
    bf16_hw = bf16_mma_hardware_available(compute_capability)
    flagged: list[dict[str, Any]] = []
    total_bf16_gib = 0.0
    total_q8_repack_gib = 0.0
    for comp_name, gib, dtype in components:
        dl = dtype.lower()
        if "bf16" in dl and not bf16_hw:
            q8_gib = gib * (KV_BYTES_PER_ELEM["q8_0"] / 2.0)  # 1.0625 / 2.0 = 0.53125
            total_bf16_gib += gib
            total_q8_repack_gib += q8_gib
            flagged.append({
                "component": comp_name,
                "current_dtype": dtype,
                "current_gib": round(gib, 3),
                "recommended_f16_gib": round(gib, 3),
                "recommended_q8_0_gib": round(q8_gib, 3),
                "vram_saved_if_q8_0_gib": round(gib - q8_gib, 3),
                "estimated_prefill_penalty_avoided_x": 8.0,
                "reason": (
                    "Volta sm_70 has bf16_mma_hardware_available(700) == False; GPU-resident "
                    "BF16 falls back to FP32 SIMT emulation (~8x slower prefill). Repack to F16 "
                    "for 125 TFLOP/s HMMA.884 Tensor Cores or Q8_0 for 46.9% VRAM savings."
                ),
            })
    return {
        "compute_capability": compute_capability,
        "bf16_mma_hardware_available": bf16_hw,
        "repack_required": len(flagged) > 0,
        "flagged_components": flagged,
        "total_bf16_on_gpu_gib": round(total_bf16_gib, 3),
        "total_after_f16_repack_gib": round(total_bf16_gib, 3),
        "total_after_q8_0_repack_gib": round(total_q8_repack_gib, 3),
        "total_vram_saved_if_q8_0_gib": round(total_bf16_gib - total_q8_repack_gib, 3),
    }


def _plan_single_model_placement(
    model_key: str,
    *,
    gpu_ids: Sequence[int],
    headroom_per_gpu_gib: float,
    use_ecc_usable_vram: bool,
    context_len: int | None,
    quant: str | None,
    weight_dtype: str | None,
    include_drafter: bool,
    drafter_dtype: str | None,
    include_vision: bool,
    mmproj_dtype: str | None,
    kv_k: str | None,
    kv_v: str | None,
    engram_table_gib: float | None,
    requested_split_mode: str | None,
    has_nvlink: bool,
    pcie_link_width: int,
    port: int,
    host_ram_gib: float,
) -> dict[str, Any]:
    spec = MODEL_CATALOG[model_key]
    num_gpus = len(gpu_ids)
    per_gpu_nominal_gib = VOLTA_SM70_SPECS["vram_gib"]
    per_gpu_physical_gib = (
        VOLTA_SM70_SPECS["ecc_usable_vram_gib"] if use_ecc_usable_vram else per_gpu_nominal_gib
    )
    usable_per_gpu_gib = per_gpu_physical_gib - headroom_per_gpu_gib
    total_gross_vram_gib = num_gpus * per_gpu_nominal_gib
    total_physical_vram_gib = num_gpus * per_gpu_physical_gib
    total_headroom_reserved_gib = num_gpus * headroom_per_gpu_gib
    total_usable_vram_gib = num_gpus * usable_per_gpu_gib

    ctx = context_len if context_len is not None else int(spec["default_ctx"])
    ctk = (kv_k or spec["default_kv_k"]).lower()
    ctv = (kv_v or spec["default_kv_v"]).lower()

    # Topology & split-mode check
    interconnect_label = (
        "NVLink 2.0 mesh (150 GB/s uni/GPU)"
        if has_nvlink
        else f"PCIe Gen3 x{pcie_link_width} via PEX8749 / 4x SFF-8654 (NO NVLink)"
    )
    if num_gpus == 1:
        effective_split_mode = "none"
        split_mode_warning = None
        split_mode_rejected = False
    else:
        req_sm = (requested_split_mode or "layer").lower()
        if req_sm not in ("layer", "row", "tensor", "none"):
            raise ValueError(f"Unsupported split_mode '{req_sm}'; expected layer|row|tensor|none")
        if req_sm in ("row", "tensor") and not has_nvlink:
            effective_split_mode = "layer"
            split_mode_rejected = True
            split_mode_warning = (
                f"Requested --split-mode {req_sm} REJECTED on PCIe Gen3 x{pcie_link_width} "
                f"(no NVLink): per-layer AllReduce stalls over PEX8749 PCIe Gen3. "
                f"Enforcing --split-mode layer."
            )
        else:
            effective_split_mode = req_sm if req_sm != "none" else "layer"
            split_mode_rejected = False
            split_mode_warning = (
                "NVLink verified; --split-mode layer still recommended on Day-1 for CUDA Graph stability."
                if (has_nvlink and req_sm in ("row", "tensor"))
                else None
            )

    kv_gib = _compute_kv_cache_gib(spec, ctx, ctk, ctv, parallel_slots=1)

    ot_flags: list[str] = []
    bf16_components: list[tuple[str, float, str]] = []
    per_gpu_used: list[float] = []
    notes: list[str] = []

    if model_key == "frontier_moe_flash":
        w_dtype = (weight_dtype or spec["default_weight_dtype"]).lower()
        d_dtype = (drafter_dtype or spec["default_drafter_dtype"]).lower()
        m_dtype = (mmproj_dtype or spec["default_mmproj_dtype"]).lower()

        dense_gib = float(spec["dense_attn_shared_gib"])
        if "q8" in w_dtype and "bf16" not in w_dtype:
            dense_gib = round(dense_gib * (KV_BYTES_PER_ELEM["q8_0"] / 2.0), 3)
        bf16_components.append(("deepseek_dense_attn_shared", dense_gib, w_dtype))

        drafter_gib = 0.0
        if include_drafter:
            drafter_gib = float(spec["dspark_bf16_gib"] if "bf16" in d_dtype else spec["dspark_q8_gib"])
            bf16_components.append(("deepseek_dspark_drafter", drafter_gib, d_dtype))

        vision_gib = 0.0
        if include_vision:
            vision_gib = float(spec["mmproj_bf16_gib"] if "bf16" in m_dtype else spec["mmproj_f16_gib"])
            bf16_components.append(("deepseek_vision_mmproj", vision_gib, m_dtype))

        fixed_gpu_gib = dense_gib + drafter_gib + vision_gib + kv_gib
        remaining_for_moe_gib = total_usable_vram_gib - fixed_gpu_gib
        moe_per_layer_gib = float(spec["moe_layer_mxfp4_gib"])
        total_layers = int(spec["num_layers"])

        if remaining_for_moe_gib < 0.0:
            gpu_moe_layers = 0
            fits_vram = False
        else:
            gpu_moe_layers = min(total_layers, int(math.floor(remaining_for_moe_gib / moe_per_layer_gib)))
            fits_vram = True

        cpu_moe_layers = total_layers - gpu_moe_layers
        # Prioritize decoder layers blk.20..39 on GPU (specifically highest decoder layers first!)
        gpu_moe_start = total_layers - gpu_moe_layers
        gpu_moe_layer_indices = list(range(gpu_moe_start, total_layers))
        cpu_moe_layer_indices = list(range(0, gpu_moe_start))

        gpu_moe_gib = gpu_moe_layers * moe_per_layer_gib
        total_gpu_allocated_gib = fixed_gpu_gib + gpu_moe_gib

        # Distribute across assigned GPUs proportionally
        base_share = total_gpu_allocated_gib / float(num_gpus)
        per_gpu_used = [round(base_share, 3) for _ in gpu_ids]

        # Host RAM footprint: Engram table + CPU-resident MXFP4 layers + OS/runtime buffer
        engram_gib = (
            float(engram_table_gib)
            if engram_table_gib is not None
            else float(spec["engram_table_default_gib"])
        )
        cpu_moe_gib = cpu_moe_layers * moe_per_layer_gib
        host_ram_used_gib = engram_gib + cpu_moe_gib + 8.0  # +8 GiB OS/llama host buffers
        host_ram_free_gib = host_ram_gib - host_ram_used_gib
        fits_ram = host_ram_free_gib >= 24.0

        # Exact `-ot` tensor overrides
        ot_flags.append("per_layer_token_embd.*=CPU")
        if cpu_moe_layers > 0:
            ot_flags.append(_build_layer_range_regex(0, gpu_moe_start - 1))

        ngl_value = 99  # All layers offload dense/attn/shared to GPU; `-ot` pins cold MXFP4 + Engram to CPU
        cuda_visible = ",".join(str(g) for g in gpu_ids)
        argv = [
            "llama-server",
            "-m", spec["gguf_path_template"],
            "-ngl", str(ngl_value),
            "--split-mode", effective_split_mode,
            "-c", str(ctx),
            "-fa", "on",
            "-ctk", ctk,
            "-ctv", ctv,
            "--numa", "distribute",
            "--parallel", "1",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if num_gpus > 1:
            split_weights = ",".join(["1"] * num_gpus)
            argv.extend(["--tensor-split", split_weights])
        if include_drafter:
            argv.extend(["--spec-type", "draft-dspark", "-md", spec["dspark_path_template"]])
        if include_vision:
            argv.extend(["--mmproj", spec["mmproj_path_template"]])
        for ot in ot_flags:
            argv.extend(["-ot", ot])

        notes.append(
            f"Offloads ALL {total_layers} layers' dense/CSA2-attention/shared experts + "
            f"{gpu_moe_layers} decoder MXFP4 routed expert layers (blk.{gpu_moe_start}..{total_layers - 1}) "
            f"to GPUs [{cuda_visible}], keeping {cpu_moe_layers} cold MXFP4 layers + Engram in DDR4."
        )
        placement_breakdown = {
            "dense_attn_shared_gpu_gib": round(dense_gib, 3),
            "dspark_gpu_gib": round(drafter_gib, 3),
            "vision_mmproj_gpu_gib": round(vision_gib, 3),
            "kv_cache_gpu_gib": round(kv_gib, 3),
            "moe_routed_gpu_layers": gpu_moe_layers,
            "moe_routed_gpu_layer_range": (
                f"blk.{gpu_moe_start}..blk.{total_layers - 1}" if gpu_moe_layers > 0 else "none"
            ),
            "moe_routed_gpu_gib": round(gpu_moe_gib, 3),
            "moe_routed_cpu_layers": cpu_moe_layers,
            "moe_routed_cpu_layer_range": (
                f"blk.0..blk.{gpu_moe_start - 1}" if cpu_moe_layers > 0 else "none"
            ),
            "moe_routed_cpu_gib": round(cpu_moe_gib, 3),
            "engram_cpu_gib": round(engram_gib, 3),
            "gpu_moe_layer_indices": gpu_moe_layer_indices,
            "cpu_moe_layer_indices": cpu_moe_layer_indices,
        }
        quant_used = w_dtype.upper()
    else:
        q_sel = (quant or spec["default_quant"]).upper()
        weights_map = spec["weights_by_quant_gib"]
        if q_sel not in weights_map:
            raise ValueError(
                f"Unsupported quant '{q_sel}' for {spec['display_name']}; "
                f"valid options: {sorted(weights_map.keys())}"
            )
        base_w_gib = float(weights_map[q_sel])
        w_dtype_eff = (weight_dtype or q_sel).lower()
        bf16_components.append((f"{model_key}_weights", base_w_gib, w_dtype_eff))

        drafter_gib = 0.0
        drafter_spec_type = None
        drafter_path = None
        if include_drafter:
            d_dtype = (drafter_dtype or spec.get("default_drafter_dtype", "q8_0")).lower()
            if spec.get("dspark_q8_gib", 0.0) > 0.0:
                drafter_gib = float(spec["dspark_bf16_gib"] if "bf16" in d_dtype else spec["dspark_q8_gib"])
                drafter_spec_type = "draft-dspark"
                drafter_path = spec.get("dspark_path_template")
                bf16_components.append((f"{model_key}_dspark", drafter_gib, d_dtype))
            elif spec.get("dflash_q8_gib", 0.0) > 0.0:
                drafter_gib = float(spec["dflash_q8_gib"])
                drafter_spec_type = "draft-dflash"
                drafter_path = spec.get("dflash_path_template")
                bf16_components.append((f"{model_key}_dflash", drafter_gib, d_dtype))

        vision_gib = 0.0
        if include_vision and spec.get("mmproj_f16_gib", 0.0) > 0.0:
            m_dtype = (mmproj_dtype or spec.get("default_mmproj_dtype", "f16")).lower()
            vision_gib = float(spec.get("mmproj_bf16_gib", spec["mmproj_f16_gib"]) if "bf16" in m_dtype else spec["mmproj_f16_gib"])
            bf16_components.append((f"{model_key}_mmproj", vision_gib, m_dtype))

        recurrent_gib = float(spec.get("recurrent_state_gib", 0.0))
        total_gpu_allocated_gib = base_w_gib + drafter_gib + vision_gib + recurrent_gib + kv_gib
        fits_vram = total_gpu_allocated_gib <= total_usable_vram_gib

        if fits_vram:
            ngl_value = 99
            cpu_spill_layers = 0
            host_ram_used_gib = 4.0
        else:
            # Compute partial offload ngl safely so caller sees exact CPU spill
            per_layer_gib = base_w_gib / float(spec["num_layers"])
            avail_for_weights = max(0.0, total_usable_vram_gib - (drafter_gib + vision_gib + recurrent_gib + kv_gib))
            ngl_value = min(int(spec["num_layers"]), int(math.floor(avail_for_weights / max(per_layer_gib, 1e-6))))
            cpu_spill_layers = int(spec["num_layers"]) - ngl_value
            host_ram_used_gib = 4.0 + cpu_spill_layers * per_layer_gib
            notes.append(
                f"Full GPU offload ({total_gpu_allocated_gib:.2f} GiB) exceeds usable VRAM "
                f"({total_usable_vram_gib:.2f} GiB after {headroom_per_gpu_gib:.2f} GiB/GPU headroom). "
                f"Either reduce context/KV quant, step down quant, or allocate {num_gpus + 1} GPUs."
            )

        host_ram_free_gib = host_ram_gib - host_ram_used_gib
        fits_ram = host_ram_free_gib >= 24.0
        share = min(total_gpu_allocated_gib, total_usable_vram_gib) / float(num_gpus) if not fits_vram else total_gpu_allocated_gib / float(num_gpus)
        per_gpu_used = [round(share, 3) for _ in gpu_ids]

        cuda_visible = ",".join(str(g) for g in gpu_ids)
        argv = [
            "llama-server",
            "-m", spec["gguf_path_template"],
            "-ngl", str(ngl_value),
            "--split-mode", effective_split_mode,
            "-c", str(ctx),
            "-fa", "on",
            "-ctk", ctk,
            "-ctv", ctv,
            "--parallel", "1",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if num_gpus > 1:
            argv.extend(["--tensor-split", ",".join(["1"] * num_gpus)])
        if model_key == "nemotron_cascade_3":
            argv.extend([
                "--ctx-checkpoints", "8",
                "--cache-ram", "8192",
                "--reasoning-budget", "1152",
                "--spec-type", "ngram-mod",
                "--spec-ngram-mod-n-max", "8",
                "--jinja",
            ])
        elif drafter_spec_type and drafter_path:
            argv.extend(["--spec-type", drafter_spec_type, "-md", drafter_path])
        if include_vision and spec.get("mmproj_path_template"):
            argv.extend(["--mmproj", spec["mmproj_path_template"]])

        placement_breakdown = {
            "base_weights_gpu_gib": round(base_w_gib, 3),
            "drafter_gpu_gib": round(drafter_gib, 3),
            "vision_mmproj_gpu_gib": round(vision_gib, 3),
            "recurrent_state_gpu_gib": round(recurrent_gib, 3),
            "kv_cache_gpu_gib": round(kv_gib, 3),
            "cpu_spill_layers": cpu_spill_layers,
        }
        quant_used = q_sel

    bf16_audit = _evaluate_bf16_repack(bf16_components, compute_capability=700)
    per_gpu_headroom = [round(per_gpu_physical_gib - u, 3) for u in per_gpu_used]
    min_actual_headroom = min(per_gpu_headroom) if per_gpu_headroom else 0.0
    headroom_preserved = all(h >= headroom_per_gpu_gib - 1e-6 for h in per_gpu_headroom) and fits_vram

    shell_cmd = f"CUDA_VISIBLE_DEVICES={cuda_visible} " + " ".join(shlex.quote(a) for a in argv)

    return {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "quant_or_dtype": quant_used,
        "assigned_gpu_ids": list(gpu_ids),
        "num_gpus": num_gpus,
        "context_len": ctx,
        "kv_cache_types": {"ctk": ctk, "ctv": ctv},
        "vram_budget": {
            "per_gpu_nominal_gib": per_gpu_nominal_gib,
            "per_gpu_physical_gib": per_gpu_physical_gib,
            "enforced_headroom_per_gpu_gib": round(headroom_per_gpu_gib, 3),
            "total_gross_vram_gib": round(total_gross_vram_gib, 3),
            "total_physical_vram_gib": round(total_physical_vram_gib, 3),
            "total_headroom_reserved_gib": round(total_headroom_reserved_gib, 3),
            "total_usable_vram_gib": round(total_usable_vram_gib, 3),
            "total_allocated_vram_gib": round(total_gpu_allocated_gib, 3),
            "remaining_spare_vram_gib": round(total_usable_vram_gib - total_gpu_allocated_gib, 3),
            "per_gpu_allocated_gib": per_gpu_used,
            "per_gpu_actual_headroom_gib": per_gpu_headroom,
            "min_actual_headroom_per_gpu_gib": round(min_actual_headroom, 3),
            "headroom_policy_satisfied": headroom_preserved,
        },
        "host_ram_budget": {
            "total_host_ram_gib": round(host_ram_gib, 2),
            "allocated_host_ram_gib": round(host_ram_used_gib, 3),
            "free_host_ram_gib": round(host_ram_free_gib, 3),
            "fits_host_ram": fits_ram,
        },
        "placement_breakdown": placement_breakdown,
        "volta_bf16_audit": bf16_audit,
        "topology": {
            "interconnect": interconnect_label,
            "has_nvlink": has_nvlink,
            "pcie_link_width": pcie_link_width,
            "effective_split_mode": effective_split_mode,
            "requested_split_mode_rejected": split_mode_rejected,
            "split_mode_warning": split_mode_warning,
        },
        "llama_server_launch": {
            "cuda_visible_devices": cuda_visible,
            "ngl": ngl_value,
            "ot_flags": ot_flags,
            "split_mode": effective_split_mode,
            "argv": argv,
            "command": shell_cmd,
        },
        "fits_vram": fits_vram,
        "fits_all_constraints": bool(fits_vram and fits_ram and headroom_preserved),
        "notes": notes,
    }


def plan_4xv100_model_placement(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact 4x V100 32 GB (128 GiB HBM2) + 503.78 GiB DDR4 model placement solver."""
    headroom_per_gpu_gib = _as_strict_float(
        params.get("headroom_per_gpu_gib", 2.5),
        "headroom_per_gpu_gib",
        min_val=2.5,
        max_val=16.0,
    )
    use_ecc_usable_vram = _as_strict_bool(params.get("use_ecc_usable_vram", False), "use_ecc_usable_vram")
    has_nvlink = _as_strict_bool(params.get("has_nvlink", False), "has_nvlink")
    pcie_link_width = _as_strict_int(params.get("pcie_link_width", 16), "pcie_link_width", min_val=1, max_val=16)
    host_ram_gib = _as_strict_float(params.get("host_ram_gib", WORKSTATION_SPEC["host_ram_gib"]), "host_ram_gib", min_val=32.0, max_val=4096.0)
    requested_split_mode = params.get("split_mode")
    if requested_split_mode is not None and not isinstance(requested_split_mode, str):
        raise ValueError("'split_mode' must be a string")

    preset = params.get("preset")
    if preset is not None:
        if not isinstance(preset, str):
            raise ValueError("'preset' must be a string")
        preset_l = preset.strip().lower()
        gpu3_choice = _normalize_model_key(str(params.get("gpu3_model", "nemotron_cascade_3")))
        if preset_l in ("3plus1", "3+1", "architect_3plus1", "all_4_models_compare"):
            deepseek_plan = _plan_single_model_placement(
                "frontier_moe_flash",
                gpu_ids=(0, 1, 2),
                headroom_per_gpu_gib=headroom_per_gpu_gib,
                use_ecc_usable_vram=use_ecc_usable_vram,
                context_len=_as_strict_int(params["deepseek_ctx"], "deepseek_ctx", min_val=1024, max_val=262_144) if "deepseek_ctx" in params else None,
                quant=None,
                weight_dtype=str(params.get("deepseek_weight_dtype", "f16_mxfp4")),
                include_drafter=_as_strict_bool(params.get("include_drafter", True), "include_drafter"),
                drafter_dtype=str(params.get("drafter_dtype", "q8_0")),
                include_vision=_as_strict_bool(params.get("include_vision", True), "include_vision"),
                mmproj_dtype=str(params.get("mmproj_dtype", "f16")),
                kv_k=str(params.get("deepseek_kv_k", "q8_0")),
                kv_v=str(params.get("deepseek_kv_v", "q8_0")),
                engram_table_gib=_as_strict_float(params["engram_table_gib"], "engram_table_gib", min_val=10.0, max_val=300.0) if "engram_table_gib" in params else None,
                requested_split_mode=requested_split_mode,
                has_nvlink=has_nvlink,
                pcie_link_width=pcie_link_width,
                port=18799,
                host_ram_gib=host_ram_gib,
            )
            gpu3_candidates = (
                ("inkling_2_mini", "nemotron_cascade_3", "qwen3_8_27b")
                if preset_l == "all_4_models_compare"
                else (gpu3_choice,)
            )
            gpu3_plans = {}
            for cand in gpu3_candidates:
                gpu3_plans[cand] = _plan_single_model_placement(
                    cand,
                    gpu_ids=(3,),
                    headroom_per_gpu_gib=headroom_per_gpu_gib,
                    use_ecc_usable_vram=use_ecc_usable_vram,
                    context_len=_as_strict_int(params["gpu3_ctx"], "gpu3_ctx", min_val=1024, max_val=262_144) if "gpu3_ctx" in params else None,
                    quant=params.get("gpu3_quant"),
                    weight_dtype=params.get("gpu3_weight_dtype"),
                    include_drafter=_as_strict_bool(params.get("include_gpu3_drafter", True), "include_gpu3_drafter"),
                    drafter_dtype=str(params.get("gpu3_drafter_dtype", "q8_0")),
                    include_vision=_as_strict_bool(params.get("include_gpu3_vision", cand != "inkling_2_mini"), "include_gpu3_vision"),
                    mmproj_dtype=str(params.get("gpu3_mmproj_dtype", "f16")),
                    kv_k=params.get("gpu3_kv_k"),
                    kv_v=params.get("gpu3_kv_v"),
                    engram_table_gib=None,
                    requested_split_mode="none",
                    has_nvlink=has_nvlink,
                    pcie_link_width=pcie_link_width,
                    port=18994,
                    host_ram_gib=host_ram_gib,
                )
            active_gpu3 = gpu3_plans[gpu3_choice] if gpu3_choice in gpu3_plans else next(iter(gpu3_plans.values()))
            total_vram_used = (
                deepseek_plan["vram_budget"]["total_allocated_vram_gib"]
                + active_gpu3["vram_budget"]["total_allocated_vram_gib"]
            )
            total_ram_used = (
                deepseek_plan["host_ram_budget"]["allocated_host_ram_gib"]
                + active_gpu3["host_ram_budget"]["allocated_host_ram_gib"]
            )
            return {
                "ok": True,
                "action": "plan_4xv100_model_placement",
                "mode": "co_resident_preset",
                "preset": preset_l,
                "workstation_total_vram_gib": 128.0,
                "workstation_host_ram_gib": round(host_ram_gib, 2),
                "enforced_headroom_per_gpu_gib": round(headroom_per_gpu_gib, 3),
                "bf16_mma_hardware_available": bf16_mma_hardware_available(700),
                "deepseek_gpus_0_2": deepseek_plan,
                "gpu3_candidates": gpu3_plans,
                "active_gpu3_model": active_gpu3["model_key"],
                "cluster_summary": {
                    "total_allocated_vram_gib": round(total_vram_used, 3),
                    "total_workstation_vram_gib": 128.0,
                    "total_headroom_reserved_gib": round(4.0 * headroom_per_gpu_gib, 3),
                    "total_host_ram_used_gib": round(total_ram_used, 3),
                    "total_host_ram_free_gib": round(host_ram_gib - total_ram_used, 3),
                    "co_residency_safe": bool(
                        deepseek_plan["fits_all_constraints"]
                        and active_gpu3["fits_all_constraints"]
                        and (host_ram_gib - total_ram_used) >= 24.0
                    ),
                },
            }
        raise ValueError(f"Unknown preset '{preset}'. Supported: architect_3plus1, all_4_models_compare")

    model_key = _normalize_model_key(str(params.get("model", "frontier_moe_flash")))
    spec = MODEL_CATALOG[model_key]
    raw_gpu_ids = params.get("gpu_ids", list(spec["default_gpu_ids"]))
    if not isinstance(raw_gpu_ids, (list, tuple)) or not raw_gpu_ids:
        raise ValueError("'gpu_ids' must be a non-empty list of GPU indices in 0..3")
    gpu_ids = [_as_strict_int(g, "gpu_id", min_val=0, max_val=3) for g in raw_gpu_ids]
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"Duplicate GPU indices in 'gpu_ids': {gpu_ids}")

    ctx = _as_strict_int(params["context_len"], "context_len", min_val=512, max_val=262_144) if "context_len" in params else None
    port = _as_strict_int(params.get("port", 18799), "port", min_val=1024, max_val=65535)
    include_drafter = _as_strict_bool(params.get("include_drafter", True), "include_drafter")
    include_vision = _as_strict_bool(
        params.get("include_vision", model_key != "inkling_2_mini"),
        "include_vision",
    )
    engram_gib = (
        _as_strict_float(params["engram_table_gib"], "engram_table_gib", min_val=10.0, max_val=300.0)
        if "engram_table_gib" in params
        else None
    )

    plan = _plan_single_model_placement(
        model_key,
        gpu_ids=gpu_ids,
        headroom_per_gpu_gib=headroom_per_gpu_gib,
        use_ecc_usable_vram=use_ecc_usable_vram,
        context_len=ctx,
        quant=str(params["quant"]) if "quant" in params and params["quant"] is not None else None,
        weight_dtype=str(params["weight_dtype"]) if "weight_dtype" in params and params["weight_dtype"] is not None else None,
        include_drafter=include_drafter,
        drafter_dtype=str(params["drafter_dtype"]) if "drafter_dtype" in params and params["drafter_dtype"] is not None else None,
        include_vision=include_vision,
        mmproj_dtype=str(params["mmproj_dtype"]) if "mmproj_dtype" in params and params["mmproj_dtype"] is not None else None,
        kv_k=str(params["kv_k"]) if "kv_k" in params and params["kv_k"] is not None else None,
        kv_v=str(params["kv_v"]) if "kv_v" in params and params["kv_v"] is not None else None,
        engram_table_gib=engram_gib,
        requested_split_mode=requested_split_mode,
        has_nvlink=has_nvlink,
        pcie_link_width=pcie_link_width,
        port=port,
        host_ram_gib=host_ram_gib,
    )
    return {
        "ok": True,
        "action": "plan_4xv100_model_placement",
        "mode": "single_model",
        "workstation_total_vram_gib": 128.0,
        "workstation_host_ram_gib": round(host_ram_gib, 2),
        "bf16_mma_hardware_available": bf16_mma_hardware_available(700),
        "plan": plan,
    }


# ---------------------------------------------------------------------------
# Action 2: volta_sm70_kernel_roofline
# ---------------------------------------------------------------------------
def _simulate_sm70_bank_conflicts(
    row_stride_bytes: int,
    elem_bytes: int,
    swizzle_mode: str,
) -> dict[str, Any]:
    """Exact NumPy simulation of Volta 32-bank (4B wide) shared memory access for a 32-lane warp."""
    num_banks = VOLTA_SM70_SPECS["smem_banks"]          # 32
    bank_width = VOLTA_SM70_SPECS["smem_bank_width_bytes"]  # 4
    lanes = np.arange(32, dtype=np.int64)

    # Column-major / transposed warp load: lane i reads row i, col 0 (worst-case for GEMM/Attention tiles)
    if swizzle_mode == "none":
        eff_stride = row_stride_bytes
        addrs = lanes * eff_stride
    elif swizzle_mode == "pad_8_fp16":
        # +16 bytes (8 FP16 elems = 4 banks) breaks power-of-2 128B/256B 32-way bank conflicts
        # Note: for 32-lane column access, +4 bytes (1 bank) or +20 bytes (5 banks, gcd(5,32)=1) is 1-way!
        # Padding by +16 bytes (4 banks) gives gcd(4,32)=4 (4-way); +8 FP16 for 8-row WMMA fragments is 1-way.
        # Compute exact bank index under actual byte stride!
        eff_stride = row_stride_bytes + 16
        addrs = lanes * eff_stride
    elif swizzle_mode == "pad_odd_bank":
        # +4 bytes (1 bank = +2 FP16 or +1 FP32) guarantees gcd(stride_banks, 32) == 1 when base stride is mult of 32B
        eff_stride = row_stride_bytes + 4
        addrs = lanes * eff_stride
    elif swizzle_mode == "xor_swizzle":
        # Exact CuTe/CUTLASS Swizzle<B=k, M=2, S=5-k> bijection across all 32 banks:
        # Let stride_banks = row_stride_bytes // bank_width; extract trailing zeros k = v_2(stride_banks) (0..5).
        # base_banks uses the low (5-k) bits of lane; XORing with (lane >> (5-k)) fills the colliding low k bits,
        # guaranteeing a mathematically exact 1-way bijection on {0..31} for EVERY aligned stride!
        eff_stride = row_stride_bytes
        stride_banks = max(1, eff_stride // bank_width)
        k = 0
        tmp = stride_banks
        while k < 5 and (tmp & 1) == 0:
            k += 1
            tmp >>= 1
        base_banks = ((lanes * eff_stride) // bank_width) % num_banks
        swizzled_banks = np.bitwise_xor(base_banks, np.right_shift(lanes, 5 - k)) % num_banks
        addrs = swizzled_banks * bank_width
    else:
        raise ValueError(
            f"Unsupported swizzle_mode '{swizzle_mode}'; expected none|pad_8_fp16|pad_odd_bank|xor_swizzle"
        )

    banks = (addrs // bank_width) % num_banks
    counts = np.bincount(banks, minlength=num_banks)
    max_way = int(np.max(counts))
    unique_banks = int(np.count_nonzero(counts))
    # Also simulate 8-row WMMA fragment access (Volta HMMA.884 / ldmatrix-free 8-row tile load)
    wmma_lanes = lanes % 8
    wmma_cols = lanes // 8  # 4 columns per 4B bank group
    if swizzle_mode == "xor_swizzle":
        wmma_base = ((wmma_lanes * eff_stride + wmma_cols * max(elem_bytes, 4)) // bank_width) % num_banks
        wmma_banks = np.bitwise_xor(wmma_base, wmma_lanes) % num_banks
    else:
        wmma_addrs = wmma_lanes * eff_stride + wmma_cols * max(elem_bytes, 4)
        wmma_banks = (wmma_addrs // bank_width) % num_banks
    wmma_counts = np.bincount(wmma_banks, minlength=num_banks)
    wmma_max_way = int(np.max(wmma_counts))

    # Find smallest bank-conflict-free stride >= row_stride_bytes (gcd(stride/4, 32) == 1)
    rec_stride = row_stride_bytes
    while (rec_stride % bank_width != 0) or (math.gcd(rec_stride // bank_width, num_banks) != 1):
        rec_stride += bank_width

    return {
        "row_stride_bytes": row_stride_bytes,
        "effective_stride_bytes": eff_stride,
        "swizzle_mode": swizzle_mode,
        "smem_banks": num_banks,
        "bank_width_bytes": bank_width,
        "column_access_max_way_conflict": max_way,
        "column_access_unique_banks_hit": unique_banks,
        "column_access_conflict_free": max_way == 1,
        "wmma_8x4_max_way_conflict": wmma_max_way,
        "conflict_serialization_factor": float(max_way),
        "recommended_conflict_free_stride_bytes": rec_stride,
        "recommended_pad_bytes": rec_stride - row_stride_bytes,
    }


def volta_sm70_kernel_roofline(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Volta sm_70 hardware roofline, occupancy, and bank-conflict analyzer."""
    kernel_type = str(params.get("kernel_type", "gemm")).strip().lower()
    if kernel_type not in ("gemm", "mla_decode", "mla_prefill", "flash_attention"):
        raise ValueError(
            f"Unsupported kernel_type '{kernel_type}'; expected gemm|mla_decode|mla_prefill|flash_attention"
        )

    dtype = str(params.get("dtype", "fp16_tc")).strip().lower()
    tile_m = _as_strict_int(params.get("tile_m", 64), "tile_m", min_val=8, max_val=512)
    tile_n = _as_strict_int(params.get("tile_n", 64), "tile_n", min_val=8, max_val=512)
    tile_k = _as_strict_int(params.get("tile_k", 32), "tile_k", min_val=8, max_val=512)
    num_warps = _as_strict_int(params.get("num_warps", 8), "num_warps", min_val=1, max_val=64)
    regs_per_thread = _as_strict_int(params.get("regs_per_thread", 64), "regs_per_thread", min_val=8, max_val=512)
    stages = _as_strict_int(params.get("stages", 2), "stages", min_val=1, max_val=8)
    uses_cp_async = _as_strict_bool(params.get("uses_cp_async", False), "uses_cp_async")
    uses_ldmatrix = _as_strict_bool(params.get("uses_ldmatrix", False), "uses_ldmatrix")
    swizzle_mode = str(params.get("swizzle_mode", "xor_swizzle")).strip().lower()

    threads_per_block = num_warps * VOLTA_SM70_SPECS["warp_size"]

    # Determine element size and peak TFLOP/s
    peak_map = {
        "fp16_tc": (2, VOLTA_SM70_SPECS["fp16_tc_tflops"], "FP16 Tensor Core (HMMA.884)"),
        "fp16": (2, VOLTA_SM70_SPECS["fp16_tc_tflops"], "FP16 Tensor Core (HMMA.884)"),
        "fp32": (4, VOLTA_SM70_SPECS["fp32_tflops"], "FP32 FMA"),
        "fp64": (8, VOLTA_SM70_SPECS["fp64_tflops"], "FP64 FMA"),
        "bf16": (2, VOLTA_SM70_SPECS["fp32_tflops"], "ILLEGAL on sm_70 (BF16 falls back to FP32)"),
        "fp8": (1, 0.0, "ILLEGAL on sm_70 (FP8 requires sm_89+/sm_90+)"),
    }
    if dtype not in peak_map:
        raise ValueError(f"Unsupported dtype '{dtype}'; expected fp16_tc|fp16|fp32|fp64|bf16|fp8")
    elem_bytes, peak_tflops, dtype_desc = peak_map[dtype]

    # Compute or accept explicit shared memory bytes per CTA
    if "smem_bytes" in params and params["smem_bytes"] is not None:
        smem_bytes = _as_strict_int(params["smem_bytes"], "smem_bytes", min_val=0, max_val=524_288)
    else:
        if kernel_type == "gemm":
            smem_bytes = stages * (tile_m * tile_k + tile_k * tile_n) * elem_bytes
        elif kernel_type in ("mla_decode", "mla_prefill"):
            # Q tile (tile_m x tile_k) + compressed c_KV tile (tile_n x tile_k) + softmax scratch (tile_m x tile_n FP32)
            smem_bytes = stages * (tile_m * tile_k + tile_n * tile_k) * elem_bytes + tile_m * tile_n * 4
        else:
            # FlashAttention: Q (tile_m x tile_k) + K,V (2 * tile_n * tile_k) + S/P scratch
            smem_bytes = (tile_m * tile_k + stages * tile_n * tile_k) * elem_bytes + tile_m * tile_n * 4

    # Strict Volta sm_70 legality checks
    violations: list[str] = []
    warnings_list: list[str] = []

    if dtype == "bf16":
        violations.append(
            "SM70_ILLEGAL_BF16_MMA: Volta sm_70 has bf16_mma_hardware_available(700) == False; use fp16_tc."
        )
    if dtype == "fp8":
        violations.append(
            "SM70_ILLEGAL_FP8_MMA: Volta sm_70 has zero FP8 Tensor Core instructions (sm_89+/sm_90+ only)."
        )
    if uses_cp_async:
        violations.append(
            "SM70_ILLEGAL_CP_ASYNC: cp.async requires Ampere sm_80+; Volta sm_70 must use register-staged loads."
        )
    if uses_ldmatrix:
        violations.append(
            "SM70_ILLEGAL_LDMATRIX: ldmatrix requires Turing sm_75+; Volta sm_70 must use nvcuda::wmma::load_matrix_sync."
        )
    if threads_per_block > VOLTA_SM70_SPECS["max_threads_per_block"]:
        violations.append(
            f"SM70_EXCEEDS_MAX_THREADS_PER_BLOCK: {threads_per_block} > {VOLTA_SM70_SPECS['max_threads_per_block']}."
        )
    if regs_per_thread > VOLTA_SM70_SPECS["max_regs_per_thread"]:
        violations.append(
            f"SM70_EXCEEDS_MAX_REGS_PER_THREAD: {regs_per_thread} > {VOLTA_SM70_SPECS['max_regs_per_thread']}."
        )
    if smem_bytes > VOLTA_SM70_SPECS["max_smem_per_block_bytes"]:
        violations.append(
            f"SM70_EXCEEDS_MAX_SMEM_96KB: {smem_bytes} B > {VOLTA_SM70_SPECS['max_smem_per_block_bytes']} B (96 KiB)."
        )
    elif smem_bytes > VOLTA_SM70_SPECS["default_smem_per_block_bytes"]:
        warnings_list.append(
            f"Shared memory ({smem_bytes} B > 48 KiB default) requires explicit "
            f"cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_bytes})."
        )
    if dtype in ("fp16_tc", "fp16") and (tile_m % 16 != 0 or tile_n % 16 != 0 or tile_k % 16 != 0):
        violations.append(
            f"SM70_WMMA_ALIGNMENT: FP16 Tensor Core tiles ({tile_m}x{tile_n}x{tile_k}) must be multiples of 16."
        )

    # Exact Volta sm_70 Occupancy Calculator
    smem_carveout_kb = _as_strict_int(params.get("smem_carveout_kb", 96), "smem_carveout_kb", min_val=0, max_val=96)
    if smem_carveout_kb not in VOLTA_SM70_SPECS["smem_carveout_kb_options"]:
        raise ValueError(
            f"smem_carveout_kb must be one of {VOLTA_SM70_SPECS['smem_carveout_kb_options']}, got {smem_carveout_kb}"
        )
    available_smem_per_sm = smem_carveout_kb * 1024

    # 1. Warps limit
    blocks_by_warps = VOLTA_SM70_SPECS["max_warps_per_sm"] // num_warps if num_warps <= VOLTA_SM70_SPECS["max_warps_per_block"] else 0

    # 2. Register limit (Volta: 256-reg alloc unit per warp, 4 warp sub-partitions x 16,384 regs each)
    if regs_per_thread <= VOLTA_SM70_SPECS["max_regs_per_thread"]:
        regs_per_warp_raw = regs_per_thread * VOLTA_SM70_SPECS["warp_size"]
        alloc_unit = VOLTA_SM70_SPECS["reg_alloc_unit_size"]
        regs_per_warp_alloc = int(math.ceil(regs_per_warp_raw / alloc_unit)) * alloc_unit
        warps_per_subpart = VOLTA_SM70_SPECS["regs_per_subpartition"] // regs_per_warp_alloc
        max_warps_by_regs = VOLTA_SM70_SPECS["warp_subpartitions_per_sm"] * warps_per_subpart
        blocks_by_regs = max_warps_by_regs // num_warps
        regs_per_block_alloc = regs_per_warp_alloc * num_warps
    else:
        regs_per_warp_alloc = 0
        max_warps_by_regs = 0
        blocks_by_regs = 0
        regs_per_block_alloc = 0

    # 3. Shared memory limit (256-byte allocation granularity on Volta)
    smem_unit = VOLTA_SM70_SPECS["smem_alloc_unit_bytes"]
    smem_per_block_alloc = int(math.ceil(smem_bytes / smem_unit)) * smem_unit if smem_bytes > 0 else 0
    if smem_per_block_alloc == 0:
        blocks_by_smem = VOLTA_SM70_SPECS["max_blocks_per_sm"]
    elif smem_per_block_alloc > available_smem_per_sm:
        blocks_by_smem = 0
    else:
        blocks_by_smem = available_smem_per_sm // smem_per_block_alloc

    # 4. Max blocks per SM limit
    blocks_by_sm_cap = VOLTA_SM70_SPECS["max_blocks_per_sm"]

    active_blocks_per_sm = min(blocks_by_warps, blocks_by_regs, blocks_by_smem, blocks_by_sm_cap)
    active_warps_per_sm = active_blocks_per_sm * num_warps
    active_threads_per_sm = active_warps_per_sm * VOLTA_SM70_SPECS["warp_size"]
    occupancy_pct = (active_warps_per_sm / float(VOLTA_SM70_SPECS["max_warps_per_sm"])) * 100.0

    # Identify exact occupancy limiter(s)
    limit_map = {
        "warps_per_block": blocks_by_warps,
        "registers": blocks_by_regs,
        "shared_memory": blocks_by_smem,
        "blocks_per_sm": blocks_by_sm_cap,
    }
    limiting_factors = [k for k, v in limit_map.items() if v == active_blocks_per_sm]
    primary_limiter = (
        "shared_memory"
        if "shared_memory" in limiting_factors
        else (
            "registers"
            if "registers" in limiting_factors
            else (
                "warps_per_block" if "warps_per_block" in limiting_factors else "blocks_per_sm"
            )
        )
    )

    # Exact FLOPs, HBM2 Traffic, Grid CTAs, and Arithmetic Intensity
    if kernel_type == "gemm":
        m_dim = _as_strict_int(params.get("problem_m", 4096), "problem_m", min_val=1, max_val=1_048_576)
        n_dim = _as_strict_int(params.get("problem_n", 4096), "problem_n", min_val=1, max_val=1_048_576)
        k_dim = _as_strict_int(params.get("problem_k", 4096), "problem_k", min_val=1, max_val=1_048_576)
        flops = 2.0 * m_dim * n_dim * k_dim
        # Include L2 miss reuse model: ideal cold bytes vs tiled CTA traffic
        ideal_hbm_bytes = float((m_dim * k_dim + k_dim * n_dim + m_dim * n_dim) * elem_bytes)
        grid_m = int(math.ceil(m_dim / tile_m))
        grid_n = int(math.ceil(n_dim / tile_n))
        total_ctas = grid_m * grid_n
        # Realistic tiled HBM traffic accounting for finite 6 MiB L2 cache reuse
        l2_bytes = VOLTA_SM70_SPECS["l2_cache_mib"] * MIB_BYTES
        reuse_penalty = 1.0 if ideal_hbm_bytes <= l2_bytes else 1.0 + 0.12 * (tile_k / max(tile_m, tile_n))
        effective_hbm_bytes = ideal_hbm_bytes * reuse_penalty
        problem_desc = {"M": m_dim, "N": n_dim, "K": k_dim}
    elif kernel_type in ("mla_decode", "mla_prefill"):
        batch_size = _as_strict_int(params.get("batch_size", 1), "batch_size", min_val=1, max_val=512)
        num_heads = _as_strict_int(params.get("num_heads", 64), "num_heads", min_val=1, max_val=256)
        seq_q = _as_strict_int(
            params.get("seq_q", 1 if kernel_type == "mla_decode" else 2048),
            "seq_q",
            min_val=1,
            max_val=131_072,
        )
        seq_kv = _as_strict_int(params.get("seq_kv", 8192), "seq_kv", min_val=1, max_val=262_144)
        kv_lora_rank = _as_strict_int(params.get("kv_lora_rank", 512), "kv_lora_rank", min_val=32, max_val=2048)
        rope_dim = _as_strict_int(params.get("qk_rope_head_dim", 64), "qk_rope_head_dim", min_val=16, max_val=256)
        d_total = kv_lora_rank + rope_dim
        # Absorbed MLA: Q_absorbed @ c_KV^T + P @ c_KV (shared across all num_heads!)
        flops = 2.0 * batch_size * num_heads * seq_q * seq_kv * (d_total + kv_lora_rank)
        # HBM reads: Q (B*H*Sq*d_total) + shared compressed c_KV+k_rope ONCE per batch (B*Skv*d_total) + O (B*H*Sq*kv_lora_rank)
        ideal_hbm_bytes = float(
            batch_size * (
                num_heads * seq_q * (d_total + kv_lora_rank)
                + seq_kv * d_total
            ) * elem_bytes
        )
        effective_hbm_bytes = ideal_hbm_bytes
        split_kv = _as_strict_int(params.get("split_kv", 16 if kernel_type == "mla_decode" else 1), "split_kv", min_val=1, max_val=256)
        total_ctas = batch_size * int(math.ceil((num_heads * seq_q) / tile_m)) * split_kv
        problem_desc = {
            "batch_size": batch_size,
            "num_heads": num_heads,
            "seq_q": seq_q,
            "seq_kv": seq_kv,
            "kv_lora_rank": kv_lora_rank,
            "qk_rope_head_dim": rope_dim,
            "split_kv": split_kv,
        }
    else:
        # FlashAttention (GQA/MHA)
        batch_size = _as_strict_int(params.get("batch_size", 1), "batch_size", min_val=1, max_val=512)
        num_heads = _as_strict_int(params.get("num_heads", 32), "num_heads", min_val=1, max_val=256)
        num_kv_heads = _as_strict_int(params.get("num_kv_heads", 8), "num_kv_heads", min_val=1, max_val=256)
        seq_q = _as_strict_int(params.get("seq_q", 2048), "seq_q", min_val=1, max_val=131_072)
        seq_kv = _as_strict_int(params.get("seq_kv", 8192), "seq_kv", min_val=1, max_val=262_144)
        head_dim = _as_strict_int(params.get("head_dim", 128), "head_dim", min_val=32, max_val=256)
        causal = _as_strict_bool(params.get("causal", True), "causal")
        causal_factor = 0.5 if (causal and seq_q == seq_kv and seq_q > 1) else 1.0
        flops = 4.0 * batch_size * num_heads * seq_q * seq_kv * head_dim * causal_factor
        # FlashAttention HBM traffic: O(Q + K + V + O) without N x N matrix materialization
        ideal_hbm_bytes = float(
            batch_size * (2 * num_heads * seq_q + 2 * num_kv_heads * seq_kv) * head_dim * elem_bytes
        )
        effective_hbm_bytes = ideal_hbm_bytes
        total_ctas = batch_size * num_heads * int(math.ceil(seq_q / tile_m))
        problem_desc = {
            "batch_size": batch_size,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "seq_q": seq_q,
            "seq_kv": seq_kv,
            "head_dim": head_dim,
            "causal": causal,
        }

    ai_flop_per_byte = flops / max(effective_hbm_bytes, 1.0)
    hbm2_bw_gbs = VOLTA_SM70_SPECS["hbm2_bw_gbs"]
    ridge_point = (peak_tflops * 1000.0) / hbm2_bw_gbs if peak_tflops > 0.0 else 0.0
    bw_ceiling_tflops = (hbm2_bw_gbs * ai_flop_per_byte) / 1000.0
    roofline_tflops = min(peak_tflops, bw_ceiling_tflops)
    regime = "memory_bound" if ai_flop_per_byte < ridge_point else "compute_bound"

    # Wave quantization across 80 Volta SMs
    full_wave_ctas = VOLTA_SM70_SPECS["num_sms"] * active_blocks_per_sm
    if full_wave_ctas > 0:
        num_waves = int(math.ceil(total_ctas / float(full_wave_ctas)))
        wave_efficiency = total_ctas / float(num_waves * full_wave_ctas)
    else:
        num_waves = 0
        wave_efficiency = 0.0

    # Bank conflict analysis on shared-memory tile stride
    default_stride = tile_k * elem_bytes
    row_stride_bytes = _as_strict_int(
        params.get("smem_stride_bytes", default_stride),
        "smem_stride_bytes",
        min_val=4,
        max_val=16_384,
    )
    bank_analysis = _simulate_sm70_bank_conflicts(row_stride_bytes, elem_bytes, swizzle_mode)

    # Realistic achievable TFLOP/s accounting for occupancy latency hiding + wave efficiency + bank conflicts
    latency_hide_factor = min(1.0, active_warps_per_sm / 16.0) if active_warps_per_sm > 0 else 0.0
    bank_penalty = 1.0 / (1.0 + 0.08 * (bank_analysis["column_access_max_way_conflict"] - 1.0))
    sm70_legal = len(violations) == 0 and active_blocks_per_sm > 0
    estimated_achieved_tflops = (
        roofline_tflops * latency_hide_factor * wave_efficiency * bank_penalty
        if sm70_legal
        else 0.0
    )
    roofline_utilization_pct = (
        (estimated_achieved_tflops / roofline_tflops) * 100.0 if roofline_tflops > 0.0 else 0.0
    )
    est_kernel_time_ms = (
        (flops / (estimated_achieved_tflops * 1e12)) * 1000.0
        if estimated_achieved_tflops > 0.0
        else 0.0
    )

    return {
        "ok": True,
        "action": "volta_sm70_kernel_roofline",
        "hardware_specs": {
            "arch": VOLTA_SM70_SPECS["arch"],
            "num_sms": VOLTA_SM70_SPECS["num_sms"],
            "max_warps_per_sm": VOLTA_SM70_SPECS["max_warps_per_sm"],
            "regs_per_sm": VOLTA_SM70_SPECS["regs_per_sm"],
            "max_smem_per_sm_bytes": VOLTA_SM70_SPECS["max_smem_per_sm_bytes"],
            "hbm2_bw_gbs": VOLTA_SM70_SPECS["hbm2_bw_gbs"],
            "fp16_tc_tflops": VOLTA_SM70_SPECS["fp16_tc_tflops"],
            "fp32_tflops": VOLTA_SM70_SPECS["fp32_tflops"],
            "fp64_tflops": VOLTA_SM70_SPECS["fp64_tflops"],
            "unsupported_post_volta_ops": ["bf16_mma", "fp8_mma", "cp.async", "ldmatrix", "tma", "wgmma"],
        },
        "kernel_config": {
            "kernel_type": kernel_type,
            "dtype": dtype,
            "dtype_description": dtype_desc,
            "tile_m": tile_m,
            "tile_n": tile_n,
            "tile_k": tile_k,
            "num_warps": num_warps,
            "threads_per_block": threads_per_block,
            "regs_per_thread": regs_per_thread,
            "stages": stages,
            "smem_bytes": smem_bytes,
            "smem_carveout_kb": smem_carveout_kb,
            "problem": problem_desc,
        },
        "sm70_legality": {
            "sm70_legal": sm70_legal,
            "bf16_mma_hardware_available": bf16_mma_hardware_available(700),
            "violations": violations,
            "warnings": warnings_list,
        },
        "occupancy": {
            "regs_per_warp_allocated": regs_per_warp_alloc,
            "regs_per_block_allocated": regs_per_block_alloc,
            "smem_per_block_allocated_bytes": smem_per_block_alloc,
            "available_smem_per_sm_bytes": available_smem_per_sm,
            "blocks_per_sm_by_warps": blocks_by_warps,
            "blocks_per_sm_by_registers": blocks_by_regs,
            "blocks_per_sm_by_shared_memory": blocks_by_smem,
            "blocks_per_sm_by_sm_cap": blocks_by_sm_cap,
            "active_blocks_per_sm": active_blocks_per_sm,
            "active_warps_per_sm": active_warps_per_sm,
            "active_threads_per_sm": active_threads_per_sm,
            "achieved_occupancy_pct": round(occupancy_pct, 2),
            "primary_limiter": primary_limiter,
            "all_limiting_factors": limiting_factors,
        },
        "roofline": {
            "total_flops": round(flops, 2),
            "effective_hbm2_bytes": round(effective_hbm_bytes, 2),
            "arithmetic_intensity_flop_per_byte": round(ai_flop_per_byte, 4),
            "ridge_point_flop_per_byte": round(ridge_point, 4),
            "regime": regime,
            "hardware_peak_tflops": peak_tflops,
            "bandwidth_ceiling_tflops": round(bw_ceiling_tflops, 4),
            "roofline_attainable_tflops": round(roofline_tflops, 4),
            "total_ctas": total_ctas,
            "full_wave_ctas_80sm": full_wave_ctas,
            "num_waves": num_waves,
            "wave_quantization_efficiency": round(wave_efficiency, 4),
            "estimated_achieved_tflops": round(estimated_achieved_tflops, 4),
            "roofline_utilization_pct": round(roofline_utilization_pct, 2),
            "estimated_kernel_time_ms": round(est_kernel_time_ms, 4),
        },
        "bank_conflict_analysis": bank_analysis,
    }


# ---------------------------------------------------------------------------
# Action 3: xeon_broadwell_numa_topology_plan
# ---------------------------------------------------------------------------
def _compute_cpu_moe_bounds(
    cpu: Mapping[str, Any],
    *,
    cpu_moe_layers: int,
    gpu_moe_layers: int,
    active_expert_bytes_per_layer_mib: float,
    engram_bytes_per_token_mib: float,
    gpu_dense_and_moe_step_ms: float,
    pcie_transfer_ms: float,
    l3_engram_hit_boost: float,
) -> dict[str, Any]:
    """Compute HONEST bandwidth-grounded CPU MoE + Engram decode and prefill bounds."""
    expert_traffic_gb = (cpu_moe_layers * active_expert_bytes_per_layer_mib * MIB_BYTES) / GB_SI_BYTES
    # Larger L3 (110 MB v4 vs 70 MB v3) absorbs more hot Engram lookups & router tables
    effective_engram_gb = ((engram_bytes_per_token_mib * MIB_BYTES) / GB_SI_BYTES) * (1.0 - l3_engram_hit_boost)
    total_ddr4_read_gb_per_tok = expert_traffic_gb + effective_engram_gb

    theo_bw = float(cpu["theoretical_ddr4_bw_gbs"])
    stream_bw = theo_bw * float(cpu["sustained_stream_efficiency"])
    moe_gather_bw = theo_bw * float(cpu["moe_gather_bw_efficiency"])

    # Pure DDR4 bandwidth ceiling (absolute physical upper bound if zero latency/GPU overhead)
    ddr4_theoretical_ceiling_tps = (
        theo_bw / total_ddr4_read_gb_per_tok if total_ddr4_read_gb_per_tok > 0.0 else 9999.0
    )

    # Realistic sustained step time: CPU DDR4 read + cross-socket sync + GPU layer time + PCIe hops
    cpu_sync_ms = 1.8 if cpu["physical_cores"] <= 28 else 2.2
    cpu_read_ms_low = (total_ddr4_read_gb_per_tok / stream_bw) * 1000.0
    cpu_read_ms_mid = (total_ddr4_read_gb_per_tok / moe_gather_bw) * 1000.0
    cpu_read_ms_high = cpu_read_ms_mid * 1.18  # Conservative NUMA / pointer-chasing tail

    total_ms_optimistic = cpu_read_ms_low + gpu_dense_and_moe_step_ms + pcie_transfer_ms + cpu_sync_ms
    total_ms_mid = cpu_read_ms_mid + gpu_dense_and_moe_step_ms + pcie_transfer_ms + cpu_sync_ms
    total_ms_conservative = cpu_read_ms_high + gpu_dense_and_moe_step_ms + pcie_transfer_ms + cpu_sync_ms

    # Compute-bound AVX2 FP32 peak (2x 256-bit FMA = 16 FP32 FLOPs/cycle/core * 2 units = 32 FLOPs/cycle/core)
    avx2_fp32_gflops = float(cpu["physical_cores"]) * float(cpu["all_core_avx2_ghz"]) * 32.0

    return {
        "sku": cpu["sku"],
        "display_name": cpu["display_name"],
        "physical_cores": cpu["physical_cores"],
        "logical_threads": cpu["logical_threads"],
        "total_l3_cache_mb": cpu["total_l3_cache_mb"],
        "ddr4_label": cpu["ddr4_label"],
        "theoretical_ddr4_bw_gbs": theo_bw,
        "sustained_stream_triad_bw_gbs": round(stream_bw, 2),
        "sustained_moe_gather_bw_gbs": round(moe_gather_bw, 2),
        "avx2_fp32_peak_gflops": round(avx2_fp32_gflops, 1),
        "ddr4_bytes_read_per_token_gb": round(total_ddr4_read_gb_per_tok, 4),
        "ddr4_theoretical_ceiling_tps": round(ddr4_theoretical_ceiling_tps, 2),
        "honest_sustained_tps_conservative": round(1000.0 / total_ms_conservative, 2),
        "honest_sustained_tps_expected": round(1000.0 / total_ms_mid, 2),
        "honest_sustained_tps_optimistic": round(1000.0 / total_ms_optimistic, 2),
        "step_latency_breakdown_ms": {
            "cpu_ddr4_moe_engram_ms": round(cpu_read_ms_mid, 2),
            "gpu_offloaded_layers_ms": round(gpu_dense_and_moe_step_ms, 2),
            "pcie_activation_transfer_ms": round(pcie_transfer_ms, 2),
            "openmp_qpi_sync_ms": round(cpu_sync_ms, 2),
            "total_step_ms": round(total_ms_mid, 2),
        },
        "llama_server_thread_policy": {
            "recommended_decode_t": cpu["optimal_decode_threads"],
            "recommended_prefill_tb": cpu["optimal_prefill_threads"],
            "hyperthreads_forbidden": True,
            "max_safe_physical_threads": cpu["physical_cores"],
            "numa_flag": "--numa distribute",
            "socket0_physical_cpus": cpu["socket0_physical_range"],
            "socket1_physical_cpus": cpu["socket1_physical_range"],
            "excluded_ht_siblings": cpu["ht_sibling_range"],
            "numactl_command_prefix": (
                f"numactl --interleave=all taskset -c "
                f"0-{cpu['physical_cores'] - 1}"
            ),
        },
    }


def xeon_broadwell_numa_topology_plan(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Dual Xeon Haswell-EP 28C vs Broadwell-EP 44C NUMA, thread, ExoCore guard & honest BW bounds."""
    cpu_moe_layers = _as_strict_int(params.get("cpu_moe_layers", 32), "cpu_moe_layers", min_val=0, max_val=80)
    gpu_moe_layers = _as_strict_int(params.get("gpu_moe_layers", 8), "gpu_moe_layers", min_val=0, max_val=80)
    active_expert_mib = _as_strict_float(
        params.get("active_expert_bytes_per_layer_mib", 148.0),
        "active_expert_bytes_per_layer_mib",
        min_val=1.0,
        max_val=2048.0,
    )
    engram_mib_per_tok = _as_strict_float(
        params.get("engram_bytes_per_token_mib", 320.0),
        "engram_bytes_per_token_mib",
        min_val=0.0,
        max_val=8192.0,
    )
    requested_threads = params.get("requested_threads")
    target_cpu_key = str(params.get("target_cpu", "xeon_broadwell_44c")).strip().lower()
    if target_cpu_key not in XEON_CPU_SPECS:
        raise ValueError(f"Unsupported target_cpu '{target_cpu_key}'; expected xeon_haswell_28c|xeon_broadwell_44c")

    # Estimate GPU offloaded layer + PCIe activation transfer time (40 layers * 2 hops * 5120 FP16 = 0.8 MB/tok -> ~2-4ms)
    gpu_step_ms = _as_strict_float(
        params.get("gpu_step_ms", 12.0 if gpu_moe_layers > 0 else 0.0),
        "gpu_step_ms",
        min_val=0.0,
        max_val=500.0,
    )
    pcie_ms = _as_strict_float(
        params.get("pcie_transfer_ms", 3.5 if gpu_moe_layers > 0 else 0.0),
        "pcie_transfer_ms",
        min_val=0.0,
        max_val=200.0,
    )

    v3 = _compute_cpu_moe_bounds(
        XEON_CPU_SPECS["xeon_haswell_28c"],
        cpu_moe_layers=cpu_moe_layers,
        gpu_moe_layers=gpu_moe_layers,
        active_expert_bytes_per_layer_mib=active_expert_mib,
        engram_bytes_per_token_mib=engram_mib_per_tok,
        gpu_dense_and_moe_step_ms=gpu_step_ms,
        pcie_transfer_ms=pcie_ms,
        l3_engram_hit_boost=0.08,   # 70 MB L3
    )
    v4 = _compute_cpu_moe_bounds(
        XEON_CPU_SPECS["xeon_broadwell_44c"],
        cpu_moe_layers=cpu_moe_layers,
        gpu_moe_layers=gpu_moe_layers,
        active_expert_bytes_per_layer_mib=active_expert_mib,
        engram_bytes_per_token_mib=engram_mib_per_tok,
        gpu_dense_and_moe_step_ms=gpu_step_ms,
        pcie_transfer_ms=pcie_ms,
        l3_engram_hit_boost=0.14,   # 110 MB L3 (+57% larger LLC catches more hot Engram entries)
    )

    # Honest comparison ratios
    ddr4_bw_ratio = v4["theoretical_ddr4_bw_gbs"] / v3["theoretical_ddr4_bw_gbs"]
    decode_tps_ratio = v4["honest_sustained_tps_expected"] / max(v3["honest_sustained_tps_expected"], 1e-6)
    avx2_compute_ratio = v4["avx2_fp32_peak_gflops"] / v3["avx2_fp32_peak_gflops"]
    naive_core_ratio = v4["physical_cores"] / float(v3["physical_cores"])
    l3_cache_ratio = v4["total_l3_cache_mb"] / v3["total_l3_cache_mb"]

    # Check if caller requested hyperthreads (strict AVX2 FMA warning/rejection)
    target_spec = XEON_CPU_SPECS[target_cpu_key]
    thread_audit: dict[str, Any] = {
        "target_cpu": target_cpu_key,
        "physical_cores": target_spec["physical_cores"],
        "logical_threads": target_spec["logical_threads"],
        "requested_threads": requested_threads,
        "hyperthread_violation": False,
        "recommended_t": target_spec["optimal_decode_threads"],
        "recommended_tb": target_spec["optimal_prefill_threads"],
        "message": "Using physical cores only (zero hyperthread sibling contention on AVX2 FMA ports).",
    }
    if requested_threads is not None:
        req_t = _as_strict_int(requested_threads, "requested_threads", min_val=1, max_val=256)
        thread_audit["requested_threads"] = req_t
        if req_t > target_spec["physical_cores"]:
            thread_audit["hyperthread_violation"] = True
            thread_audit["message"] = (
                f"VIOLATION: requested -t {req_t} exceeds {target_spec['physical_cores']} physical cores "
                f"on {target_spec['display_name']}. Hyperthreads share 2x256-bit AVX2 FMA execution "
                f"ports & 32 KiB L1d cache, degrading MoE decode throughput. Clamp to -t "
                f"{target_spec['optimal_decode_threads']} (max {target_spec['physical_cores']})."
            )

    # OpenBLAS / PyTorch single-thread guard for tiny ExoCore 144-slot signal-bus tensors
    exocore_dim = _as_strict_int(params.get("exocore_hidden_dim", 5120), "exocore_hidden_dim", min_val=64, max_val=32_768)
    exocore_rank = _as_strict_int(params.get("exocore_slot_rank", 64), "exocore_slot_rank", min_val=4, max_val=1024)
    exocore_flops = 2.0 * exocore_dim * exocore_rank  # [1, d] x [d, r]
    # Single-thread AVX2 core (~70 GFLOP/s effective on L1/L2 resident weights):
    single_thread_us = (exocore_flops / (70e9)) * 1e6 + 1.5  # ~10-12 us
    # Unconstrained 44-thread OpenMP/OpenBLAS barrier wakeup + futex spin across 2 NUMA sockets:
    unconstrained_mt_us = single_thread_us + (18.0 * target_spec["physical_cores"])  # ~800 us on 44C!
    guard_speedup = unconstrained_mt_us / max(single_thread_us, 1e-6)

    exocore_guard = {
        "tensor_shape": f"[1, {exocore_dim}] x [{exocore_dim}, {exocore_rank}]",
        "total_flops": int(exocore_flops),
        "single_thread_latency_us": round(single_thread_us, 2),
        "unconstrained_multithread_latency_us": round(unconstrained_mt_us, 2),
        "guard_speedup_x": round(guard_speedup, 2),
        "required_env_vars": {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        },
        "required_python_calls": [
            "torch.set_num_threads(1)",
            "torch.set_num_interop_threads(1)",
        ],
        "rationale": (
            f"ExoCore signal-bus slot projections ({int(exocore_flops):,} FLOPs) finish in ~{single_thread_us:.1f} us "
            f"on 1 core; spawning {target_spec['physical_cores']} OpenBLAS/OpenMP threads across 2 NUMA sockets "
            f"adds ~{unconstrained_mt_us - single_thread_us:.0f} us futex/QPI barrier overhead."
        ),
    }

    return {
        "ok": True,
        "action": "xeon_broadwell_numa_topology_plan",
        "workload_parameters": {
            "cpu_moe_layers": cpu_moe_layers,
            "gpu_moe_layers": gpu_moe_layers,
            "active_expert_bytes_per_layer_mib": active_expert_mib,
            "engram_bytes_per_token_mib": engram_mib_per_tok,
            "host_ram_gib": WORKSTATION_SPEC["host_ram_gib"],
            "numa_nodes": 2,
            "ram_per_numa_node_gib": round(WORKSTATION_SPEC["host_ram_gib"] / 2.0, 2),
        },
        "xeon_haswell_28c_pre_upgrade": v3,
        "xeon_broadwell_44c_post_upgrade": v4,
        "upgrade_comparison": {
            "ddr4_theoretical_bw_gain_ratio": round(ddr4_bw_ratio, 4),
            "ddr4_theoretical_bw_gain_pct": round((ddr4_bw_ratio - 1.0) * 100.0, 2),
            "l3_cache_gain_ratio": round(l3_cache_ratio, 4),
            "l3_cache_gain_pct": round((l3_cache_ratio - 1.0) * 100.0, 2),
            "avx2_prefill_compute_gain_ratio": round(avx2_compute_ratio, 4),
            "avx2_prefill_compute_gain_pct": round((avx2_compute_ratio - 1.0) * 100.0, 2),
            "honest_decode_tps_gain_ratio": round(decode_tps_ratio, 4),
            "honest_decode_tps_gain_pct": round((decode_tps_ratio - 1.0) * 100.0, 2),
            "naive_core_count_ratio_do_not_claim_for_decode": round(naive_core_ratio, 4),
            "honesty_verdict": (
                f"HONEST BOUND: CPU MoE decode is DDR4 memory-bandwidth-bound "
                f"({v3['theoretical_ddr4_bw_gbs']} -> {v4['theoretical_ddr4_bw_gbs']} GB/s = "
                f"+{(ddr4_bw_ratio - 1.0) * 100.0:.1f}% BW), yielding ~+{(decode_tps_ratio - 1.0) * 100.0:.1f}% "
                f"decode gain (NOT naive core scaling +{(naive_core_ratio - 1.0) * 100.0:.1f}%). "
                f"True +{(avx2_compute_ratio - 1.0) * 100.0:.1f}% compute gain shines in prompt prefill, "
                f"parallel tool/compiler workers, and +{(l3_cache_ratio - 1.0) * 100.0:.1f}% L3 Engram caching."
            ),
        },
        "thread_audit": thread_audit,
        "exocore_single_thread_guard": exocore_guard,
    }


# ---------------------------------------------------------------------------
# Action 4: power_thermal_psu_envelope_audit
# ---------------------------------------------------------------------------
def _psu_efficiency(psu_class: str, load_fraction: float, mains_voltage_v: float) -> float:
    """Piecewise-interpolated realistic 80 Plus Gold/Platinum efficiency curve (NumPy)."""
    lf = float(np.clip(load_fraction, 0.05, 1.25))
    load_pts = np.array([0.10, 0.20, 0.50, 0.80, 1.00, 1.20], dtype=np.float64)
    if psu_class == "platinum_hx1500i":
        eff_115v = np.array([0.890, 0.915, 0.922, 0.912, 0.898, 0.880], dtype=np.float64)
        high_line_bonus = 0.018 if mains_voltage_v >= 200.0 else 0.0
    else:
        # Dual-Socket Workstation 1300W 80 Plus Gold
        eff_115v = np.array([0.865, 0.890, 0.902, 0.890, 0.875, 0.855], dtype=np.float64)
        high_line_bonus = 0.016 if mains_voltage_v >= 200.0 else 0.0
    eff = float(np.interp(lf, load_pts, eff_115v)) + high_line_bonus
    return float(np.clip(eff, 0.78, 0.95))


def power_thermal_psu_envelope_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact electrical, NEC 80% breaker margin, PSU derate, and HBM2 85C CFM safety audit."""
    num_gpus = _as_strict_int(params.get("num_gpus", 4), "num_gpus", min_val=1, max_val=8)
    gpu_sku = str(params.get("gpu_sku", "v100_sxm2_32gb")).strip().lower()
    if gpu_sku not in ("v100_sxm2_32gb", "v100_pcie_32gb"):
        raise ValueError(f"Unsupported gpu_sku '{gpu_sku}'; expected v100_sxm2_32gb|v100_pcie_32gb")
    stock_tdp_w = VOLTA_SM70_SPECS["tdp_sxm2_w"] if gpu_sku == "v100_sxm2_32gb" else VOLTA_SM70_SPECS["tdp_pcie_w"]

    gpu_power_limit_w = _as_strict_float(
        params.get("gpu_power_limit_w", 180.0),
        "gpu_power_limit_w",
        min_val=100.0,
        max_val=350.0,
    )
    psu_topology = str(params.get("psu_topology", "dual_psu_hx1500i")).strip().lower()
    if psu_topology not in ("dual_psu_hx1500i", "single_psu_host_1300w_1300w"):
        raise ValueError(
            f"Unsupported psu_topology '{psu_topology}'; expected dual_psu_hx1500i|single_psu_host_1300w_1300w"
        )

    mains_voltage_v = _as_strict_float(params.get("mains_voltage_v", 120.0), "mains_voltage_v", min_val=100.0, max_val=250.0)
    breaker_amps = _as_strict_float(params.get("breaker_amps", 15.0), "breaker_amps", min_val=10.0, max_val=60.0)
    circuit_split = str(params.get("circuit_split", "same_circuit")).strip().lower()
    if circuit_split not in ("same_circuit", "dedicated_split_circuits"):
        raise ValueError(
            f"Unsupported circuit_split '{circuit_split}'; expected same_circuit|dedicated_split_circuits"
        )
    if psu_topology == "single_psu_host_1300w_1300w":
        circuit_split = "same_circuit"

    # Host chassis steady full-load DC breakdown (Dual Xeon + 503.78 GiB DDR4 + NVMe + fans + carrier)
    cpu_active_w = _as_strict_float(params.get("cpu_active_w", 265.0), "cpu_active_w", min_val=40.0, max_val=500.0)
    ram_w = _as_strict_float(params.get("ram_w", 80.0), "ram_w", min_val=10.0, max_val=200.0)
    storage_board_fans_w = _as_strict_float(params.get("storage_board_fans_w", 75.0), "storage_board_fans_w", min_val=15.0, max_val=250.0)
    carrier_aux_w = _as_strict_float(params.get("carrier_aux_w", 30.0 if gpu_sku == "v100_sxm2_32gb" else 0.0), "carrier_aux_w", min_val=0.0, max_val=150.0)
    transient_spike_pct = _as_strict_float(params.get("transient_spike_pct", 10.0), "transient_spike_pct", min_val=0.0, max_val=35.0)

    ambient_temp_c = _as_strict_float(params.get("ambient_temp_c", 24.0), "ambient_temp_c", min_val=10.0, max_val=45.0)
    target_hbm2_temp_c = _as_strict_float(params.get("target_hbm2_temp_c", 75.0), "target_hbm2_temp_c", min_val=45.0, max_val=84.0)
    hbm2_max_temp_c = VOLTA_SM70_SPECS["hbm2_max_temp_c"]  # 85.0 C

    host_dc_w = cpu_active_w + ram_w + storage_board_fans_w
    gpus_dc_w = num_gpus * gpu_power_limit_w + carrier_aux_w
    total_dc_w = host_dc_w + gpus_dc_w

    is_high_line = mains_voltage_v >= 200.0
    host_1300w_max_dc_w = (
        WORKSTATION_SPEC["internal_psu_240v_dc_w"]
        if is_high_line
        else WORKSTATION_SPEC["internal_psu_120v_derated_dc_w"]
    )
    hx1500i_max_dc_w = (
        WORKSTATION_SPEC["external_psu_240v_dc_w"]
        if is_high_line
        else WORKSTATION_SPEC["external_psu_120v_continuous_safe_dc_w"]
    )

    hazards: list[str] = []
    warnings_list: list[str] = []
    remediation: list[str] = []

    if gpu_power_limit_w > stock_tdp_w:
        warnings_list.append(
            f"Requested gpu_power_limit_w ({gpu_power_limit_w}W) exceeds {gpu_sku} stock TDP ({stock_tdp_w}W)."
        )

    # PSU loading & wall AC draw calculation
    if psu_topology == "single_psu_host_1300w_1300w":
        host_1300w_dc_load_w = total_dc_w
        hx1500i_dc_load_w = 0.0
        host_1300w_eff = _psu_efficiency("gold_host_1300w", host_1300w_dc_load_w / host_1300w_max_dc_w, mains_voltage_v)
        hx1500i_eff = 0.0
        host_1300w_ac_w = host_1300w_dc_load_w / host_1300w_eff
        hx1500i_ac_w = 0.0
        host_1300w_psu_safe = host_1300w_dc_load_w <= host_1300w_max_dc_w
        hx1500i_psu_safe = True
        if not host_1300w_psu_safe:
            hazards.append(
                f"PSU_OCP_TRIP_RISK: Single Workstation-1300W PSU load ({host_1300w_dc_load_w:.1f}W DC) exceeds "
                f"{'240V' if is_high_line else '120V low-line derated'} ceiling ({host_1300w_max_dc_w:.1f}W DC)."
            )
            remediation.append("Use dedicated external Corsair HX1500i for the 4x V100 SXM2 carrier AND enforce nvidia-smi -pl 180.")
    else:
        host_1300w_dc_load_w = host_dc_w
        hx1500i_dc_load_w = gpus_dc_w
        host_1300w_eff = _psu_efficiency("gold_host_1300w", host_1300w_dc_load_w / host_1300w_max_dc_w, mains_voltage_v)
        hx1500i_eff = _psu_efficiency("platinum_hx1500i", hx1500i_dc_load_w / hx1500i_max_dc_w, mains_voltage_v)
        host_1300w_ac_w = host_1300w_dc_load_w / host_1300w_eff
        hx1500i_ac_w = hx1500i_dc_load_w / hx1500i_eff
        host_1300w_psu_safe = host_1300w_dc_load_w <= host_1300w_max_dc_w
        hx1500i_psu_safe = hx1500i_dc_load_w <= hx1500i_max_dc_w
        if not host_1300w_psu_safe:
            hazards.append(
                f"HOST_PSU_OVERLOAD: Workstation-1300W internal PSU load ({host_1300w_dc_load_w:.1f}W DC) exceeds {host_1300w_max_dc_w:.1f}W DC."
            )
        if not hx1500i_psu_safe:
            hazards.append(
                f"HX1500I_OVERLOAD: Corsair HX1500i load ({hx1500i_dc_load_w:.1f}W DC) exceeds "
                f"{'240V' if is_high_line else '120V continuous safe'} rating ({hx1500i_max_dc_w:.1f}W DC)."
            )
            remediation.append("Lower GPU power limit via `sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 180` (or use 240V mains).")

    total_wall_ac_w = host_1300w_ac_w + hx1500i_ac_w
    peak_transient_wall_ac_w = total_wall_ac_w * (1.0 + transient_spike_pct / 100.0)

    # NEC 210.20(A) 80% Continuous Load Breaker Check
    breaker_rated_w = mains_voltage_v * breaker_amps
    nec_continuous_max_w = 0.80 * breaker_rated_w

    if circuit_split == "same_circuit":
        circuits = [
            {
                "circuit_id": "circuit_shared",
                "loads": ["Dual-Socket Workstation Host", "Corsair HX1500i (4x V100)"] if psu_topology == "dual_psu_hx1500i" else ["Dual-Socket Workstation Combined"],
                "steady_wall_ac_w": round(total_wall_ac_w, 2),
                "transient_wall_ac_w": round(peak_transient_wall_ac_w, 2),
                "steady_current_a": round(total_wall_ac_w / mains_voltage_v, 2),
                "breaker_rated_w": round(breaker_rated_w, 2),
                "nec_80pct_continuous_limit_w": round(nec_continuous_max_w, 2),
                "nec_margin_w": round(nec_continuous_max_w - total_wall_ac_w, 2),
                "nec_margin_pct": round(((nec_continuous_max_w - total_wall_ac_w) / nec_continuous_max_w) * 100.0, 2),
                "exceeds_nec_80pct": total_wall_ac_w > nec_continuous_max_w,
                "exceeds_breaker_100pct": total_wall_ac_w > breaker_rated_w,
            }
        ]
    else:
        c_host_trans = host_1300w_ac_w * (1.0 + transient_spike_pct / 100.0)
        c_gpu_trans = hx1500i_ac_w * (1.0 + transient_spike_pct / 100.0)
        circuits = [
            {
                "circuit_id": "circuit_a_host_host_1300w",
                "loads": ["Dual-Socket Workstation Host"],
                "steady_wall_ac_w": round(host_1300w_ac_w, 2),
                "transient_wall_ac_w": round(c_host_trans, 2),
                "steady_current_a": round(host_1300w_ac_w / mains_voltage_v, 2),
                "breaker_rated_w": round(breaker_rated_w, 2),
                "nec_80pct_continuous_limit_w": round(nec_continuous_max_w, 2),
                "nec_margin_w": round(nec_continuous_max_w - host_1300w_ac_w, 2),
                "nec_margin_pct": round(((nec_continuous_max_w - host_1300w_ac_w) / nec_continuous_max_w) * 100.0, 2),
                "exceeds_nec_80pct": host_1300w_ac_w > nec_continuous_max_w,
                "exceeds_breaker_100pct": host_1300w_ac_w > breaker_rated_w,
            },
            {
                "circuit_id": "circuit_b_gpu_hx1500i",
                "loads": ["Corsair HX1500i (4x V100 SXM2)"],
                "steady_wall_ac_w": round(hx1500i_ac_w, 2),
                "transient_wall_ac_w": round(c_gpu_trans, 2),
                "steady_current_a": round(hx1500i_ac_w / mains_voltage_v, 2),
                "breaker_rated_w": round(breaker_rated_w, 2),
                "nec_80pct_continuous_limit_w": round(nec_continuous_max_w, 2),
                "nec_margin_w": round(nec_continuous_max_w - hx1500i_ac_w, 2),
                "nec_margin_pct": round(((nec_continuous_max_w - hx1500i_ac_w) / nec_continuous_max_w) * 100.0, 2),
                "exceeds_nec_80pct": hx1500i_ac_w > nec_continuous_max_w,
                "exceeds_breaker_100pct": hx1500i_ac_w > breaker_rated_w,
            },
        ]

    breaker_all_nec_safe = True
    for c in circuits:
        if c["exceeds_breaker_100pct"]:
            breaker_all_nec_safe = False
            hazards.append(
                f"BREAKER_TRIP_IMMINENT ({c['circuit_id']}): {c['steady_wall_ac_w']:.1f}W AC "
                f"({c['steady_current_a']:.1f}A) exceeds 100% breaker rating ({c['breaker_rated_w']:.1f}W)!"
            )
            remediation.append(
                "Split Dual-Socket Workstation and Corsair HX1500i onto two separate breakers (dedicated_split_circuits) "
                "OR move to a 20A/240V circuit, AND cap GPUs with `sudo nvidia-smi -pl 180`."
            )
        elif c["exceeds_nec_80pct"]:
            breaker_all_nec_safe = False
            hazards.append(
                f"NEC_80PCT_CONTINUOUS_VIOLATION ({c['circuit_id']}): {c['steady_wall_ac_w']:.1f}W AC "
                f"exceeds NEC 80% continuous safe limit ({c['nec_80pct_continuous_limit_w']:.1f}W)!"
            )
            remediation.append(
                "Reduce GPU power limit (`sudo nvidia-smi -pl 180`) or split PSUs across two separate 15A/20A circuits."
            )
        elif c["transient_wall_ac_w"] > c["breaker_rated_w"]:
            warnings_list.append(
                f"Transient spike on {c['circuit_id']} ({c['transient_wall_ac_w']:.1f}W) approaches/exceeds "
                f"breaker rating ({c['breaker_rated_w']:.1f}W); split circuits or lower -pl recommended."
            )

    # Exact Thermodynamic Passive-Heatsink HBM2 85C Airflow (CFM) Model
    # Dry sea-level air: rho = 1.204 kg/m^3, c_p = 1005 J/(kg*K), 1 CFM = 0.000471947 m^3/s
    # Q_dot (W) = 0.5711 * CFM * delta_T_air_C  =>  CFM = Q_dot / (0.5711 * delta_T_air_C)
    air_heat_coeff_w_per_cfm_c = 1.204 * 1005.0 * 0.000471947  # 0.57107 W / (CFM * C)
    # Passive SXM2 fin-stack thermal resistance from HBM2 junction to exit air (~0.115 C/W under high static pressure)
    r_theta_hs_c_per_w = _as_strict_float(
        params.get("heatsink_r_theta_c_per_w", 0.115),
        "heatsink_r_theta_c_per_w",
        min_val=0.05,
        max_val=0.35,
    )
    hs_rise_c = gpu_power_limit_w * r_theta_hs_c_per_w
    max_air_rise_for_target_c = target_hbm2_temp_c - ambient_temp_c - hs_rise_c
    max_air_rise_for_85c = hbm2_max_temp_c - ambient_temp_c - hs_rise_c

    thermal_feasible_at_target = max_air_rise_for_target_c > 2.0
    thermal_feasible_below_85c = max_air_rise_for_85c > 2.0

    if thermal_feasible_at_target:
        min_cfm_per_gpu_target = gpu_power_limit_w / (air_heat_coeff_w_per_cfm_c * max_air_rise_for_target_c)
    else:
        # Clamp delta_T_air to 4C minimum high-flow floor and flag thermal impossibility at that PL/ambient
        min_cfm_per_gpu_target = gpu_power_limit_w / (air_heat_coeff_w_per_cfm_c * 4.0)
        warnings_list.append(
            f"At {gpu_power_limit_w:.0f}W/GPU and {ambient_temp_c:.1f}C ambient, heatsink delta-T alone "
            f"is {hs_rise_c:.1f}C, leaving <= 2C air rise for target {target_hbm2_temp_c:.1f}C HBM2! "
            f"Lower -pl to 180-200W or upgrade blower static pressure / liquid block."
        )

    if thermal_feasible_below_85c:
        min_cfm_per_gpu_85c_limit = gpu_power_limit_w / (air_heat_coeff_w_per_cfm_c * max_air_rise_for_85c)
    else:
        min_cfm_per_gpu_85c_limit = gpu_power_limit_w / (air_heat_coeff_w_per_cfm_c * 2.0)
        hazards.append(
            f"HBM2_85C_THERMAL_EXCEEDANCE: Passive heatsink at {gpu_power_limit_w:.0f}W + "
            f"{ambient_temp_c:.1f}C ambient cannot hold HBM2 below 85C without extreme airflow or liquid cooling."
        )

    # Evaluate preset power limit sweep (180W, 200W, 250W, 300W) for comparison
    pl_sweep = []
    for pl_w in (180.0, 200.0, 250.0, 300.0):
        g_dc = num_gpus * pl_w + carrier_aux_w
        tot_dc = host_dc_w + g_dc
        if psu_topology == "dual_psu_hx1500i":
            eff_g = _psu_efficiency("platinum_hx1500i", g_dc / hx1500i_max_dc_w, mains_voltage_v)
            eff_h = _psu_efficiency("gold_host_1300w", host_dc_w / host_1300w_max_dc_w, mains_voltage_v)
            w_ac = (g_dc / eff_g) + (host_dc_w / eff_h)
            max_ckt_ac = max(g_dc / eff_g, host_dc_w / eff_h) if circuit_split == "dedicated_split_circuits" else w_ac
            psu_ok = (g_dc <= hx1500i_max_dc_w) and (host_dc_w <= host_1300w_max_dc_w)
        else:
            eff_s = _psu_efficiency("gold_host_1300w", tot_dc / host_1300w_max_dc_w, mains_voltage_v)
            w_ac = tot_dc / eff_s
            max_ckt_ac = w_ac
            psu_ok = tot_dc <= host_1300w_max_dc_w
        # Decode throughput retention (V100 decode is HBM2 bandwidth-bound; 180W retains ~95-98% decode tok/s!)
        decode_retention_pct = round(min(100.0, 82.0 + 18.0 * math.sqrt(min(pl_w, 250.0) / 250.0)), 1)
        pl_sweep.append({
            "power_limit_w": pl_w,
            "total_gpu_dc_w": round(g_dc, 1),
            "total_wall_ac_w": round(w_ac, 1),
            "max_single_circuit_ac_w": round(max_ckt_ac, 1),
            "passes_psu_and_nec_80pct": bool(psu_ok and max_ckt_ac <= nec_continuous_max_w),
            "estimated_decode_tps_retention_pct": decode_retention_pct,
        })

    overall_safe = bool(host_1300w_psu_safe and hx1500i_psu_safe and breaker_all_nec_safe and thermal_feasible_below_85c)
    if not overall_safe and not remediation:
        remediation.append("Enforce `sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 180` and verify split circuits + blower shrouds.")

    return {
        "ok": True,
        "action": "power_thermal_psu_envelope_audit",
        "configuration": {
            "num_gpus": num_gpus,
            "gpu_sku": gpu_sku,
            "gpu_stock_tdp_w": stock_tdp_w,
            "gpu_power_limit_w": gpu_power_limit_w,
            "psu_topology": psu_topology,
            "mains_voltage_v": mains_voltage_v,
            "breaker_amps": breaker_amps,
            "circuit_split": circuit_split,
            "ambient_temp_c": ambient_temp_c,
            "target_hbm2_temp_c": target_hbm2_temp_c,
        },
        "dc_power_breakdown": {
            "host_cpu_active_w": cpu_active_w,
            "host_ddr4_ram_w": ram_w,
            "host_nvme_board_fans_w": storage_board_fans_w,
            "host_total_dc_w": round(host_dc_w, 2),
            "gpus_total_dc_w": round(gpus_dc_w, 2),
            "carrier_aux_w": carrier_aux_w,
            "combined_system_dc_w": round(total_dc_w, 2),
        },
        "psu_audit": {
            "host_1300w_internal_psu_dc_load_w": round(host_1300w_dc_load_w, 2),
            "host_1300w_internal_psu_max_dc_w": round(host_1300w_max_dc_w, 2),
            "host_1300w_efficiency": round(host_1300w_eff, 4),
            "host_1300w_wall_ac_w": round(host_1300w_ac_w, 2),
            "host_1300w_psu_safe": host_1300w_psu_safe,
            "hx1500i_external_psu_dc_load_w": round(hx1500i_dc_load_w, 2),
            "hx1500i_external_psu_max_dc_w": round(hx1500i_max_dc_w, 2),
            "hx1500i_efficiency": round(hx1500i_eff, 4),
            "hx1500i_wall_ac_w": round(hx1500i_ac_w, 2),
            "hx1500i_psu_safe": hx1500i_psu_safe,
            "total_wall_ac_w": round(total_wall_ac_w, 2),
            "peak_transient_wall_ac_w": round(peak_transient_wall_ac_w, 2),
        },
        "breaker_nec_audit": {
            "nec_continuous_rule_fraction": 0.80,
            "breaker_rated_w": round(breaker_rated_w, 2),
            "nec_continuous_max_w": round(nec_continuous_max_w, 2),
            "circuits": circuits,
            "all_circuits_nec_safe": breaker_all_nec_safe,
        },
        "thermal_airflow_audit": {
            "hbm2_hard_ceiling_c": hbm2_max_temp_c,
            "target_hbm2_temp_c": target_hbm2_temp_c,
            "ambient_temp_c": ambient_temp_c,
            "heatsink_r_theta_c_per_w": r_theta_hs_c_per_w,
            "heatsink_delta_t_c": round(hs_rise_c, 2),
            "max_air_rise_for_target_c": round(max_air_rise_for_target_c, 2),
            "min_cfm_per_gpu_for_target": round(min_cfm_per_gpu_target, 1),
            "min_total_4gpu_cfm_for_target": round(min_cfm_per_gpu_target * num_gpus, 1),
            "min_cfm_per_gpu_for_85c_limit": round(min_cfm_per_gpu_85c_limit, 1),
            "min_total_4gpu_cfm_for_85c_limit": round(min_cfm_per_gpu_85c_limit * num_gpus, 1),
            "recommended_blower_static_pressure_mmh2o": 15.0 if gpu_power_limit_w <= 200.0 else 28.0,
            "thermal_feasible_at_target": thermal_feasible_at_target,
            "thermal_feasible_below_85c": thermal_feasible_below_85c,
        },
        "power_limit_sweep_comparison": pl_sweep,
        "verdict": "SAFE" if overall_safe else "UNSAFE",
        "overall_safe": overall_safe,
        "hazards": hazards,
        "warnings": warnings_list,
        "remediation": remediation,
        "recommended_commands": [
            "sudo nvidia-smi -pm 1",
            f"sudo nvidia-smi -pl {int(min(gpu_power_limit_w, 180.0))}",
            "nvidia-smi --query-gpu=index,power.draw,power.limit,temperature.gpu,clocks.sm --format=csv",
        ],
    }


# ---------------------------------------------------------------------------
# Action 5: day1_driver_and_build_gate_check
# ---------------------------------------------------------------------------
def day1_driver_and_build_gate_check(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Strict Volta sm_70 Day-1 driver, CUDA, CMake, PCIe, NVLink & ECC GO/HOLD verifier."""
    probe = params.get("probe") if isinstance(params.get("probe"), Mapping) else params
    if not isinstance(probe, Mapping):
        raise ValueError("Hardware probe must be a JSON object")

    expected_gpus = _as_strict_int(params.get("expected_gpus", 4), "expected_gpus", min_val=1, max_val=8)
    checks: list[dict[str, Any]] = []
    blocking_reasons: list[str] = []
    warnings_list: list[str] = []
    remediation_commands: list[str] = []

    def _add_check(gate: str, status: str, detail: str, fix_cmd: str | None = None) -> None:
        checks.append({"gate": gate, "status": status, "detail": detail})
        if status == "HOLD":
            blocking_reasons.append(f"{gate}: {detail}")
        elif status == "WARN":
            warnings_list.append(f"{gate}: {detail}")
        if fix_cmd and fix_cmd not in remediation_commands:
            remediation_commands.append(fix_cmd)

    # 1. NVIDIA Driver Branch (Closed Proprietary 580.x REQUIRED; NO open kernel modules!)
    driver_version = probe.get("driver_version")
    if not isinstance(driver_version, str) or not driver_version.strip():
        _add_check(
            "driver_version",
            "HOLD",
            "Missing driver_version in probe.",
            "sudo apt-get install -y nvidia-driver-580-server && sudo reboot",
        )
    else:
        d_maj, d_min, _ = _parse_version_tuple(driver_version, "driver_version")
        if d_maj == 580:
            _add_check("driver_version", "PASS", f"NVIDIA R580 branch ({driver_version}) verified for Volta sm_70.")
        elif d_maj >= 590:
            _add_check(
                "driver_version",
                "HOLD",
                f"Driver {driver_version} (R{d_maj}) drops/deprecates Volta GV100 support; pin closed branch 580.x!",
                "sudo apt-get purge -y 'nvidia-*' && sudo apt-get install -y nvidia-driver-580-server",
            )
        elif 550 <= d_maj < 580:
            _add_check(
                "driver_version",
                "WARN",
                f"Driver {driver_version} is older than recommended R580 closed branch (580.x).",
                "sudo apt-get install -y nvidia-driver-580-server",
            )
        else:
            _add_check(
                "driver_version",
                "HOLD",
                f"Driver {driver_version} is too old (< R550) for CUDA 12.6-12.9 & modern llama.cpp.",
                "sudo apt-get install -y nvidia-driver-580-server",
            )

    # 2. Kernel Module Type (MUST be proprietary closed; nvidia-open HARD-HOLD on Volta sm_70!)
    open_mod_flag = probe.get("driver_open_kernel_modules")
    mod_type_raw = str(probe.get("kernel_module_type", "")).strip().lower()
    modinfo_lic = str(probe.get("modinfo_license", "")).strip().lower()
    is_open_modules = (
        (open_mod_flag is True)
        or ("open" in mod_type_raw)
        or ("open" in str(driver_version or "").lower())
        or ("mit" in modinfo_lic or "gpl" in modinfo_lic)
    )
    if is_open_modules:
        _add_check(
            "kernel_module_type",
            "HOLD",
            "NVIDIA OPEN kernel modules (`nvidia-open`) detected! Open modules ONLY support Turing sm_75+ "
            "and HARD-FAIL to bind Volta GV100 sm_70 GPUs.",
            "sudo apt-get purge -y '*nvidia*open*' && sudo apt-get install -y nvidia-driver-580-server",
        )
    else:
        _add_check(
            "kernel_module_type",
            "PASS",
            "Closed proprietary NVIDIA kernel modules confirmed (required for Volta GV100 sm_70).",
        )

    # 3. CUDA Toolkit Version (12.x <= 12.9 REQUIRED; CUDA 13.0+ HARD HOLD!)
    cuda_version = probe.get("cuda_version")
    if not isinstance(cuda_version, str) or not cuda_version.strip():
        _add_check(
            "cuda_version",
            "HOLD",
            "Missing cuda_version in probe.",
            "sudo apt-get install -y cuda-toolkit-12-8",
        )
    else:
        c_maj, c_min, _ = _parse_version_tuple(cuda_version, "cuda_version")
        if c_maj >= 13:
            _add_check(
                "cuda_version",
                "HOLD",
                f"CUDA {cuda_version} HARD-BLOCKED: CUDA 13+ dropped native Volta sm_70 support!",
                "sudo apt-get install -y cuda-toolkit-12-8 && export PATH=/usr/local/cuda-12.8/bin:$PATH",
            )
        elif (c_maj, c_min) < (12, 0):
            _add_check(
                "cuda_version",
                "HOLD",
                f"CUDA {cuda_version} is below required CUDA 12.x (12.6-12.8 optimal, <= 12.9 max).",
                "sudo apt-get install -y cuda-toolkit-12-8",
            )
        elif c_maj == 12 and c_min == 9:
            _add_check(
                "cuda_version",
                "WARN",
                f"CUDA {cuda_version} satisfies <= 12.9 Volta gate, but CUDA 12.9 deprecated sm_70 "
                f"and has known cudaMallocAsync regressions; prefer pinning CUDA 12.8.",
                "sudo apt-get install -y cuda-toolkit-12-8",
            )
        elif c_maj == 12 and 6 <= c_min <= 8:
            _add_check("cuda_version", "PASS", f"CUDA {cuda_version} is in optimal verified Volta sm_70 range (12.6-12.8).")
        else:
            _add_check(
                "cuda_version",
                "WARN",
                f"CUDA {cuda_version} works on Volta sm_70 but upgrading to 12.8 is recommended for llama.cpp.",
                "sudo apt-get install -y cuda-toolkit-12-8",
            )

    # 4. CMake Build Arch Gate (`-DCMAKE_CUDA_ARCHITECTURES=70`)
    cmake_flags = probe.get("cmake_flags", probe.get("build_flags", ""))
    cuda_arch_field = probe.get("cuda_architectures")
    cmake_str = " ".join(str(x) for x in cmake_flags) if isinstance(cmake_flags, (list, tuple)) else str(cmake_flags)
    arch_match = re.search(r"-DCMAKE_CUDA_ARCHITECTURES\s*=\s*([^\s\"']+)", cmake_str)
    arch_tokens: list[str] = []
    if arch_match:
        arch_tokens = [t.strip() for t in re.split(r"[;,]", arch_match.group(1)) if t.strip()]
    elif cuda_arch_field is not None:
        if isinstance(cuda_arch_field, (list, tuple)):
            arch_tokens = [str(t).strip() for t in cuda_arch_field]
        else:
            arch_tokens = [t.strip() for t in re.split(r"[;,]", str(cuda_arch_field)) if t.strip()]

    if "70" in arch_tokens or "70-real" in arch_tokens:
        _add_check("cmake_cuda_architectures", "PASS", f"Volta sm_70 target verified in build flags ({arch_tokens}).")
    elif not arch_tokens:
        _add_check(
            "cmake_cuda_architectures",
            "HOLD",
            "Missing -DCMAKE_CUDA_ARCHITECTURES=70 in build flags; refusing unpinned CUDA arch build.",
            "cmake -B build-v100-sm70 -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_F16=ON -DGGML_CUDA_GRAPHS=ON",
        )
    else:
        _add_check(
            "cmake_cuda_architectures",
            "HOLD",
            f"Build flags target {arch_tokens} without Volta '70' (-DCMAKE_CUDA_ARCHITECTURES=70 required)!",
            "cmake -B build-v100-sm70 -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_F16=ON -DGGML_CUDA_GRAPHS=ON",
        )

    if "GGML_CUDA_FORCE_MMQ=ON" in cmake_str.upper():
        _add_check(
            "ggml_cuda_force_mmq",
            "WARN",
            "GGML_CUDA_FORCE_MMQ=ON hurts Volta sm_70 prefill (V100 has 125 TFLOP/s FP16 TC, zero INT8 TC); set OFF.",
            "cmake -B build-v100-sm70 -DGGML_CUDA_FORCE_MMQ=OFF",
        )

    # 5. Linux Kernel Version Check
    kernel_version = probe.get("kernel_version")
    if isinstance(kernel_version, str) and kernel_version.strip():
        k_maj, k_min, _ = _parse_version_tuple(kernel_version, "kernel_version")
        if (k_maj, k_min) < (5, 15):
            _add_check(
                "kernel_version",
                "WARN",
                f"Kernel {kernel_version} is older than Ubuntu 22.04/24.04 LTS baseline (5.15+/6.8+).",
            )
        elif (k_maj, k_min) >= (6, 17):
            _add_check(
                "kernel_version",
                "WARN",
                f"Kernel {kernel_version} is very recent; verify NVIDIA R580 DKMS module compiled cleanly.",
                "sudo dkms status && lsmod | grep nvidia",
            )
        else:
            _add_check("kernel_version", "PASS", f"Linux kernel {kernel_version} compatible with NVIDIA R580 DKMS.")
    else:
        _add_check("kernel_version", "WARN", "kernel_version omitted from probe; verify with `uname -r`.")

    # 6. GPU Enumeration, Compute Capability 7.0 & 32 GB HBM2 Check
    gpu_list = probe.get("gpu_list", [])
    if not isinstance(gpu_list, list):
        raise ValueError("'gpu_list' must be a list of GPU dicts")
    if len(gpu_list) != expected_gpus:
        _add_check(
            "gpu_enumeration",
            "HOLD",
            f"Detected {len(gpu_list)} GPUs, expected {expected_gpus}x V100-SXM2-32GB (check SFF-8654 cables, HX1500i rails, and Above 4G Decoding in Workstation-1300W BIOS).",
            "lspci -nn | grep -i nvidia && sudo dmesg | grep -iE 'nvrm|pcie|bar'",
        )
    else:
        bad_gpus = []
        hot_gpus = []
        uncapped_gpus = []
        for idx, g in enumerate(gpu_list):
            if not isinstance(g, Mapping):
                raise ValueError(f"gpu_list[{idx}] must be a dict")
            g_name = str(g.get("name", ""))
            cc = str(g.get("compute_capability", "7.0"))
            vram_mib = _as_strict_float(g.get("vram_mib", 32768.0), f"gpu_list[{idx}].vram_mib", min_val=0.0, max_val=1_048_576.0)
            temp_c = _as_strict_float(g.get("temp_c", 45.0), f"gpu_list[{idx}].temp_c", min_val=0.0, max_val=130.0)
            pl_w = _as_strict_float(g.get("power_limit_w", 180.0), f"gpu_list[{idx}].power_limit_w", min_val=50.0, max_val=500.0)
            if "v100" not in g_name.lower() or cc not in ("7.0", "70", "700", "sm_70"):
                bad_gpus.append(f"gpu{idx}({g_name}, cc={cc})")
            if vram_mib < 32_000.0:
                bad_gpus.append(f"gpu{idx}(vram={vram_mib:.0f}MiB < 32GB)")
            if temp_c >= VOLTA_SM70_SPECS["hbm2_max_temp_c"]:
                hot_gpus.append(f"gpu{idx}({temp_c:.1f}C >= 85C)")
            if pl_w > 220.0:
                uncapped_gpus.append(f"gpu{idx}({pl_w:.0f}W)")
        if bad_gpus:
            _add_check(
                "gpu_enumeration",
                "HOLD",
                f"GPU hardware mismatch (expected 32GB Volta V100 sm_70): {', '.join(bad_gpus)}.",
                "nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv",
            )
        else:
            _add_check("gpu_enumeration", "PASS", f"All {expected_gpus}x Tesla V100 32 GB (Volta sm_70) enumerated cleanly.")
        if hot_gpus:
            _add_check(
                "gpu_thermal",
                "HOLD",
                f"HBM2 thermal limit exceeded (>= 85C): {', '.join(hot_gpus)}!",
                "sudo nvidia-smi -pl 180 && # verify passive V100 blower shrouds immediately",
            )
        if uncapped_gpus:
            _add_check(
                "gpu_power_cap",
                "WARN",
                f"GPUs above 220W PL on Day-1 ({', '.join(uncapped_gpus)}); enforce -pl 180 on 120V circuits.",
                "sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 180",
            )

    # 7. PCIe Gen3 x16/x8 Link Verification
    raw_widths = probe.get("pcie_link_width")
    raw_gens = probe.get("pcie_link_gen", 3)
    widths: list[int] = []
    if isinstance(raw_widths, list):
        widths = [_as_strict_int(w, "pcie_link_width[]", min_val=1, max_val=16) for w in raw_widths]
    elif isinstance(raw_widths, int) and not isinstance(raw_widths, bool):
        widths = [raw_widths] * max(len(gpu_list), 1)
    elif gpu_list and all("pcie_width" in g for g in gpu_list):
        widths = [_as_strict_int(g["pcie_width"], "gpu.pcie_width", min_val=1, max_val=16) for g in gpu_list]

    gens: list[int] = []
    if isinstance(raw_gens, list):
        gens = [_as_strict_int(g, "pcie_link_gen[]", min_val=1, max_val=5) for g in raw_gens]
    elif isinstance(raw_gens, int) and not isinstance(raw_gens, bool):
        gens = [raw_gens] * max(len(widths), 1)

    if not widths:
        _add_check(
            "pcie_link_width",
            "HOLD",
            "Missing pcie_link_width telemetry; cannot verify PEX8749 / SFF-8654 PCIe Gen3 x16/x8 links.",
            "nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current --format=csv",
        )
    else:
        min_w = min(widths)
        min_g = min(gens) if gens else 3
        if min_g < 3 or min_w <= 2:
            _add_check(
                "pcie_link_width",
                "HOLD",
                f"Severely degraded PCIe link detected (min Gen{min_g} x{min_w}, widths={widths}); "
                f"reseat SFF-8654 SlimSAS cables and check Workstation-1300W BIOS PCIe Gen3 bifurcation!",
                "nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current --format=csv",
            )
        elif min_w < 8:
            _add_check(
                "pcie_link_width",
                "WARN",
                f"PCIe Gen{min_g} x{min_w} bottleneck (widths={widths}); Gen3 x8 or x16 expected on PEX8749.",
                "nvidia-smi topo -m",
            )
        else:
            _add_check(
                "pcie_link_width",
                "PASS",
                f"PCIe Gen{min_g} link width verified across all GPUs (widths={widths}, >= x8).",
            )

    # 8. NVLink Matrix & Interconnect Topology Analysis
    nvlink_matrix = probe.get("nvlink_matrix")
    has_active_nvlink = False
    if isinstance(nvlink_matrix, list):
        for row in nvlink_matrix:
            if isinstance(row, list):
                for cell in row:
                    cs = str(cell).upper()
                    if cs.startswith("NV") and cs != "NV0":
                        has_active_nvlink = True
    elif isinstance(nvlink_matrix, Mapping):
        for v in nvlink_matrix.values():
            if "NV" in str(v).upper() and "NO" not in str(v).upper():
                has_active_nvlink = True

    recommended_split_mode = "layer"
    _add_check(
        "nvlink_topology",
        "PASS",
        (
            "Active NVLink links detected in carrier matrix (still default to --split-mode layer on Day-1 for CUDA Graphs)."
            if has_active_nvlink
            else "PCIe-only PEX8749 topology detected (no active NVLink mesh) -> enforce --split-mode layer."
        ),
    )

    # 9. ECC Error Clean Check (HARD HOLD on any uncorrected ECC > 0!)
    ecc_raw = probe.get("ecc_errors", 0)
    uncorrected_ecc = 0
    corrected_ecc = 0
    if isinstance(ecc_raw, Mapping):
        uncorrected_ecc = _as_strict_int(
            ecc_raw.get("uncorrected", ecc_raw.get("volatile_uncorrected", 0))
            + ecc_raw.get("aggregate_uncorrected", 0),
            "ecc_errors.uncorrected",
            min_val=0,
        )
        corrected_ecc = _as_strict_int(
            ecc_raw.get("corrected", ecc_raw.get("volatile_corrected", 0)),
            "ecc_errors.corrected",
            min_val=0,
        )
    elif isinstance(ecc_raw, list):
        uncorrected_ecc = sum(_as_strict_int(x, "ecc_errors[]", min_val=0) for x in ecc_raw)
    else:
        uncorrected_ecc = _as_strict_int(ecc_raw, "ecc_errors", min_val=0)

    if uncorrected_ecc > 0:
        _add_check(
            "ecc_clean",
            "HOLD",
            f"Uncorrected HBM2 ECC errors detected ({uncorrected_ecc} > 0)! Do NOT run production/OC; inspect card seating & cooling.",
            "nvidia-smi --query-gpu=index,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total --format=csv",
        )
    elif corrected_ecc > 100:
        _add_check(
            "ecc_clean",
            "WARN",
            f"0 uncorrected ECC errors, but elevated corrected ECC count ({corrected_ecc}); monitor HBM2 thermals.",
        )
    else:
        _add_check("ecc_clean", "PASS", f"HBM2 ECC clean (0 uncorrected, {corrected_ecc} corrected).")

    # 10. CPU Model Verification (Broadwell-EP 44C upgrade vs Haswell-EP 28C baseline)
    cpu_model = str(probe.get("cpu_model", "")).strip()
    if "2699" in cpu_model and "v4" in cpu_model.lower():
        cpu_status = "upgraded_xeon_broadwell_44c"
        _add_check("cpu_model", "PASS", f"Upgraded Broadwell-EP CPU confirmed: {cpu_model} (44C/88T, DDR4-2400).")
    elif "2697" in cpu_model and "v3" in cpu_model.lower():
        cpu_status = "pre_upgrade_xeon_haswell_28c"
        _add_check("cpu_model", "WARN", f"Pre-upgrade Haswell-EP CPU still installed ({cpu_model}); Broadwell-EP 44C upgrade pending.")
    elif cpu_model:
        cpu_status = "other_cpu"
        _add_check("cpu_model", "PASS", f"Host CPU detected: {cpu_model}.")
    else:
        cpu_status = "unknown"
        _add_check("cpu_model", "WARN", "cpu_model omitted from probe; verify via `lscpu`.")

    decision = "GO" if len(blocking_reasons) == 0 else "HOLD"
    return {
        "ok": True,
        "action": "day1_driver_and_build_gate_check",
        "decision": decision,
        "go_with_warnings": bool(decision == "GO" and len(warnings_list) > 0),
        "summary": {
            "total_gates": len(checks),
            "passed": sum(1 for c in checks if c["status"] == "PASS"),
            "warnings": len(warnings_list),
            "holding_blockers": len(blocking_reasons),
            "has_active_nvlink": has_active_nvlink,
            "recommended_split_mode": recommended_split_mode,
            "cpu_status": cpu_status,
        },
        "checks": checks,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings_list,
        "remediation_commands": remediation_commands,
    }


# ---------------------------------------------------------------------------
# Action 6: generate_day1_acceptance_protocol (+ Independent Seal Verifier)
# ---------------------------------------------------------------------------
def verify_acceptance_protocol_seal(protocol_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Cryptographically verify the SHA-256 tamper-evident seal of a Day-1 acceptance protocol."""
    if not isinstance(protocol_doc, Mapping):
        return {"valid": False, "reason": "Protocol document must be a mapping"}
    stored_sha = protocol_doc.get("receipt_sha256")
    if not isinstance(stored_sha, str) or len(stored_sha) != 64:
        return {"valid": False, "reason": "Missing or malformed 64-hex receipt_sha256"}
    payload_copy = {k: v for k, v in protocol_doc.items() if k != "receipt_sha256"}
    recomputed_sha = _sha256_hex(_canonical_json(payload_copy))
    matches = hmac.compare_digest(stored_sha, recomputed_sha)
    return {
        "valid": matches,
        "stored_sha256": stored_sha,
        "recomputed_sha256": recomputed_sha,
        "reason": "SHA-256 seal verified bit-exact." if matches else "TAMPER DETECTED: SHA-256 mismatch!",
    }


def generate_day1_acceptance_protocol(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: Tamper-evident SHA-256-sealed Day-1 bring-up & A/B benchmark acceptance protocol."""
    operator = str(params.get("operator", "ExoCore Operator")).strip() or "ExoCore Operator"
    timestamp_utc = str(params.get("timestamp_utc", "2026-12-19T00:00:00Z")).strip()
    power_limit_w = _as_strict_float(params.get("power_limit_w", 180.0), "power_limit_w", min_val=100.0, max_val=300.0)
    max_soak_temp_c = _as_strict_float(params.get("max_soak_temp_c", 82.0), "max_soak_temp_c", min_val=60.0, max_val=84.5)
    min_soak_minutes = _as_strict_int(params.get("min_soak_minutes", 30), "min_soak_minutes", min_val=5, max_val=480)
    observed = params.get("observed_measurements")

    if observed is not None and not isinstance(observed, Mapping):
        raise ValueError("'observed_measurements' must be a dict keyed by model name when provided")

    model_evaluations: dict[str, Any] = {}
    failed_models: list[str] = []
    rollback_triggers_hit: list[str] = []

    for mkey, base in PRE_UPGRADE_CPU_BASELINES.items():
        entry: dict[str, Any] = {
            "model_key": mkey,
            "model_name": base["model_name"],
            "pre_upgrade_cpu_baseline": {
                "decode_tps_low": base["decode_tps_low"],
                "decode_tps_high": base["decode_tps_high"],
                "decode_tps_reference": base["decode_tps_reference"],
                "hardware": base["baseline_hardware"],
            },
            "day1_acceptance_gates": {
                "assigned_gpus": list(base["assigned_gpus"]),
                "expected_decode_tps_range": list(base["day1_expected_range_tps"]),
                "min_pass_decode_tps": base["day1_min_accept_tps"],
                "min_speedup_vs_cpu_ref": round(base["day1_min_accept_tps"] / base["decode_tps_reference"], 2),
                "min_vram_allocated_gib": base["min_vram_used_gib"],
                "max_hbm2_temp_c": max_soak_temp_c,
                "max_uncorrected_ecc": 0,
                "zero_bf16_emulation_fallback": True,
            },
            "notes": base["notes"],
        }

        if observed is not None and mkey in observed:
            obs = observed[mkey]
            if not isinstance(obs, Mapping):
                raise ValueError(f"observed_measurements['{mkey}'] must be a dict")
            obs_tps = _as_strict_float(obs.get("decode_tps", 0.0), f"{mkey}.decode_tps", min_val=0.0, max_val=10_000.0)
            obs_vram = _as_strict_float(obs.get("vram_used_gib", 0.0), f"{mkey}.vram_used_gib", min_val=0.0, max_val=128.0)
            obs_temp = _as_strict_float(obs.get("max_temp_c", 50.0), f"{mkey}.max_temp_c", min_val=0.0, max_val=120.0)
            obs_ecc = _as_strict_int(obs.get("ecc_uncorrected", 0), f"{mkey}.ecc_uncorrected", min_val=0)
            bf16_fallback = _as_strict_bool(obs.get("bf16_emulation_detected", False), f"{mkey}.bf16_emulation_detected")

            speedup_vs_ref = obs_tps / base["decode_tps_reference"]
            speedup_vs_low = obs_tps / base["decode_tps_low"]
            checks_ok = {
                "beats_min_decode_tps": obs_tps >= base["day1_min_accept_tps"],
                "non_zero_vram_offload_proven": obs_vram >= base["min_vram_used_gib"],
                "hbm2_temp_within_soak_ceiling": obs_temp <= max_soak_temp_c,
                "ecc_uncorrected_zero": obs_ecc == 0,
                "no_bf16_emulation_trap": not bf16_fallback,
            }
            passed = all(checks_ok.values())
            if not passed:
                failed_models.append(mkey)
                if obs_ecc > 0:
                    rollback_triggers_hit.append(f"{mkey}: Uncorrected ECC error ({obs_ecc}) — hardware rollback required!")
                if obs_temp >= VOLTA_SM70_SPECS["hbm2_max_temp_c"]:
                    rollback_triggers_hit.append(f"{mkey}: HBM2 temp {obs_temp:.1f}C >= 85C thermal ceiling!")
                if obs_vram < base["min_vram_used_gib"]:
                    rollback_triggers_hit.append(f"{mkey}: Silent CPU fallback suspected (VRAM {obs_vram:.1f} GiB < {base['min_vram_used_gib']} GiB)!")
                if obs_tps < base["day1_min_accept_tps"]:
                    rollback_triggers_hit.append(f"{mkey}: Throughput {obs_tps:.2f} tok/s < min gate {base['day1_min_accept_tps']:.2f} tok/s!")
                if bf16_fallback:
                    rollback_triggers_hit.append(f"{mkey}: BF16 SIMT emulation detected on Volta sm_70 — repack to F16/Q8_0!")

            entry["observed_day1"] = {
                "decode_tps": round(obs_tps, 3),
                "vram_used_gib": round(obs_vram, 3),
                "max_temp_c": round(obs_temp, 2),
                "ecc_uncorrected": obs_ecc,
                "bf16_emulation_detected": bf16_fallback,
                "speedup_vs_cpu_reference_x": round(speedup_vs_ref, 2),
                "speedup_vs_cpu_low_x": round(speedup_vs_low, 2),
                "gate_checks": checks_ok,
                "verdict": "PASS" if passed else "FAIL",
            }
        model_evaluations[mkey] = entry

    if observed is None:
        protocol_mode = "specification_ready_for_day1"
        overall_verdict = "READY_FOR_EXECUTION"
    else:
        evaluated_count = sum(1 for v in model_evaluations.values() if "observed_day1" in v)
        if evaluated_count == 0:
            protocol_mode = "evaluation_empty"
            overall_verdict = "INCOMPLETE"
        elif failed_models:
            protocol_mode = "evaluation_completed"
            overall_verdict = "ROLLBACK_REQUIRED"
        elif evaluated_count < len(PRE_UPGRADE_CPU_BASELINES):
            protocol_mode = "evaluation_partial"
            overall_verdict = "PARTIAL_PASS_PENDING_REMAINING_MODELS"
        else:
            protocol_mode = "evaluation_completed"
            overall_verdict = "ACCEPT"

    bringup_phases = [
        {
            "phase": 1,
            "name": "Cold-Boot Electrical, BIOS & PCIe Enumeration Gate",
            "commands": [
                "lscpu | grep -E 'Model name|Core|Socket|NUMA'",
                "numactl --hardware",
                "lspci -nn | grep -i nvidia",
                "nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv",
                "nvidia-smi topo -m",
            ],
            "pass_criteria": "4x Tesla V100-SXM2-32GB enumerated at PCIe Gen3 x8/x16, 44C/88T Broadwell-EP 44C & 503.78 GiB DDR4-2400 across 2 NUMA nodes.",
        },
        {
            "phase": 2,
            "name": "Power Cap, Persistence Mode, Closed R580 Driver & CUDA 12.8 Build Gate",
            "commands": [
                f"sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl {int(power_limit_w)}",
                "modinfo nvidia | grep -E '^version:|^license:'",
                "nvcc --version",
                "cmake -B build-v100-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_F16=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_NATIVE=ON",
                "cmake --build build-v100-sm70 -j 40",
            ],
            "pass_criteria": "Proprietary NVIDIA R580 closed module, CUDA 12.6-12.8 (NEVER 13.0), clean sm_70 binary, power limits locked.",
        },
        {
            "phase": 3,
            "name": "Isolated A/B Throughput & Real VRAM Offload Proof",
            "commands": [
                "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1 ./build-v100-sm70/bin/llama-bench -m <model.gguf> -ngl 99 -fa 1 -p 512 -n 128",
                "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv",
            ],
            "pass_criteria": "Every model meets min_pass_decode_tps, proves real non-zero CUDA0..CUDA3 VRAM allocation, and logs zero BF16 emulation.",
        },
        {
            "phase": 4,
            "name": f"{min_soak_minutes}-Minute 4-GPU Sustained Thermal, Power & ECC Soak",
            "commands": [
                "nvidia-smi --query-gpu=timestamp,index,temperature.gpu,power.draw,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -l 5",
            ],
            "pass_criteria": f"All 4 cards hold HBM2 <= {max_soak_temp_c}C (< 85C limit), 0 uncorrected ECC errors, 0 thermal/power-brake throttle events, NEC 80% breaker margin preserved.",
        },
    ]

    rollback_criteria = {
        "hard_rollback_triggers": [
            "Any uncorrected HBM2 ECC error (> 0) on any of GPUs 0-3.",
            "HBM2 temperature >= 85.0C or HW thermal/power-brake throttling during soak.",
            "PSU OCP trip or single-circuit wall AC exceeding NEC 80% continuous rating.",
            "Any GPU dropping to PCIe Gen1/Gen2 or x1/x2 link width under load.",
            "Silent CPU fallback (VRAM allocated < min_vram_allocated_gib) or decode throughput below CPU baseline.",
            "Quality regression on 24-task coding / 16-task anti-sycophancy verification gate.",
        ],
        "rollback_procedure": [
            "1. Stop GPU llama-server units immediately and leave existing production CPU systemd services (:18791 Frontier-MoE, :18080 Qwen3.8-27B) active.",
            "2. Capture `nvidia-smi -q`, `dmesg`, and `journalctl` diagnostic bundle to audits/ before rebooting.",
            "3. Verify SFF-8654 cable seating, Corsair HX1500i 12V rail load equilibrium, and blower shroud static pressure before re-attempting bring-up.",
        ],
    }

    protocol_body: dict[str, Any] = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "tool": MODULE_NAME,
        "wave": WAVE_TAG,
        "operator": operator,
        "timestamp_utc": timestamp_utc,
        "protocol_mode": protocol_mode,
        "overall_verdict": overall_verdict,
        "target_hardware": {
            "host": "Dual-Socket Workstation (exocore-host)",
            "cpu_upgrade": "Dual Xeon Haswell-EP 28C (28C/56T) -> Dual Xeon Broadwell-EP 44C (44C/88T)",
            "gpus": "4x NVIDIA Tesla V100-SXM2-32GB (128 GiB HBM2, Volta sm_70) on quad SXM2 carrier via PEX8749 / 4x SFF-8654",
            "power": f"Workstation-1300W 1300W + Corsair HX1500i, Day-1 GPU PL = {power_limit_w:.0f}W",
            "ram_and_nvme": "503.78 GiB DDR4 ECC + 3.7 TB NVMe",
        },
        "bringup_phases": bringup_phases,
        "models_ab_matrix": model_evaluations,
        "failed_models": failed_models,
        "rollback_triggers_hit": rollback_triggers_hit,
        "rollback_criteria": rollback_criteria,
    }
    seal = _sha256_hex(_canonical_json(protocol_body))
    protocol_body["receipt_sha256"] = seal

    return {
        "ok": True,
        "action": "generate_day1_acceptance_protocol",
        "protocol": protocol_body,
        "receipt_sha256": seal,
        "seal_verified": verify_acceptance_protocol_seal(protocol_body)["valid"],
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Deterministic Dispatcher
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": MODULE_NAME,
        "description": (
            "Tool #72 & Super-Engine #39 (Wave 21H): Deterministic Volta sm_70 (4x NVIDIA Tesla "
            "V100-SXM2-32GB on quad SXM2 carrier via PEX8749/4x SFF-8654) + Dual Xeon Broadwell-EP 44C "
            "(44C/88T, 503.78 GiB DDR4) + Corsair HX1500i Day-1 hardware activation, placement, "
            "roofline, electrical/thermal safety, and acceptance protocol suite. Pure stdlib + NumPy, "
            "zero network, strict finite JSON. Actions: "
            "`plan_4xv100_model_placement` (VRAM/RAM solver for Frontier-MoE-Flash 367GB, "
            "Inkling-2-Mini Q8_0, Nemotron-Cascade-3 30B-A3B, Qwen3.8-27B enforcing >=2.5 GiB/GPU "
            "headroom, Volta bf16_mma_hardware_available(700)==False repack math, PCIe Gen3 layer-split "
            "enforcement & exact llama-server -ngl/-ot flags), "
            "`volta_sm70_kernel_roofline` (exact GV100 80-SM roofline, occupancy limiter & 32-bank "
            "NumPy conflict simulation for GEMM/MLA/FlashAttention), "
            "`xeon_broadwell_numa_topology_plan` (Dual Xeon Haswell-EP 28C vs Broadwell-EP 44C NUMA pinning, physical-core "
            "only -t, OpenBLAS/PyTorch single-thread ExoCore guard & honest 8-channel DDR4 tok/s ceilings), "
            "`power_thermal_psu_envelope_audit` (Workstation-1300W 1300W + Corsair HX1500i wall draw, PSU efficiency "
            "curves, NEC 80% 15A/20A breaker margins & HBM2 85C passive-heatsink CFM), "
            "`day1_driver_and_build_gate_check` (closed R580 driver, NO open kernel modules, CUDA 12.x<=12.9, "
            "-DCMAKE_CUDA_ARCHITECTURES=70, PCIe Gen3 x16/x8, ECC clean GO/HOLD verifier), "
            "`generate_day1_acceptance_protocol` (SHA-256 tamper-evident Day-1 A/B benchmark & rollback spec)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Day-1 V100 / Xeon hardware engineering action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific structured parameters (flat top-level parameters also accepted).",
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
V100_DAY1_BENCHMARK_AND_KERNEL_SUITE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_V100_DAY1_BENCHMARK_AND_KERNEL_SUITE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a fresh deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


_ACTION_HANDLERS = {
    "plan_4xv100_model_placement": plan_4xv100_model_placement,
    "volta_sm70_kernel_roofline": volta_sm70_kernel_roofline,
    "xeon_broadwell_numa_topology_plan": xeon_broadwell_numa_topology_plan,
    "power_thermal_psu_envelope_audit": power_thermal_psu_envelope_audit,
    "day1_driver_and_build_gate_check": day1_driver_and_build_gate_check,
    "generate_day1_acceptance_protocol": generate_day1_acceptance_protocol,
}


def dispatch_v100_day1_benchmark_and_kernel_suite(
    arguments: Mapping[str, Any] | str,
) -> dict[str, Any]:
    """Fail-closed deterministic dispatcher accepting dict or JSON string; guarantees finite JSON."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
                return {
                    "ok": False,
                    "tool": MODULE_NAME,
                    "schema_version": SCHEMA_VERSION,
                    "error": f"JSON arguments exceed maximum allowed size ({MAX_JSON_ARG_BYTES} bytes)",
                }
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return {
                    "ok": False,
                    "tool": MODULE_NAME,
                    "schema_version": SCHEMA_VERSION,
                    "error": "JSON arguments must decode to a JSON object",
                }
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return {
                "ok": False,
                "tool": MODULE_NAME,
                "schema_version": SCHEMA_VERSION,
                "error": f"Arguments must be a dict or JSON string, got {type(arguments).__name__}",
            }

        _validate_input_tree(payload)

        raw_action = payload.get("action", payload.get("mode"))
        if not isinstance(raw_action, str) or not raw_action.strip():
            return {
                "ok": False,
                "tool": MODULE_NAME,
                "schema_version": SCHEMA_VERSION,
                "error": (
                    "Missing required string field 'action' (or 'mode'). "
                    f"Supported actions: {list(SUPPORTED_ACTIONS)}"
                ),
            }
        action = raw_action.strip()
        if action not in _ACTION_HANDLERS:
            return {
                "ok": False,
                "tool": MODULE_NAME,
                "schema_version": SCHEMA_VERSION,
                "error": f"Unknown action '{action}'. Supported actions: {list(SUPPORTED_ACTIONS)}",
            }

        if "params" in payload and payload["params"] is not None:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, Mapping):
                return {
                    "ok": False,
                    "tool": MODULE_NAME,
                    "schema_version": SCHEMA_VERSION,
                    "error": "'params' must be a JSON object",
                }
            params: dict[str, Any] = dict(raw_params)
        else:
            params = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}

        result = _ACTION_HANDLERS[action](params)
        result.setdefault("tool", MODULE_NAME)
        result.setdefault("tool_number", TOOL_NUMBER)
        result.setdefault("super_engine_number", SUPER_ENGINE_NUMBER)
        result.setdefault("schema_version", SCHEMA_VERSION)
        safe = _to_json_safe(result)
        # Strict finite-JSON verification before returning
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        err_doc = {
            "ok": False,
            "tool": MODULE_NAME,
            "tool_number": TOOL_NUMBER,
            "super_engine_number": SUPER_ENGINE_NUMBER,
            "schema_version": SCHEMA_VERSION,
            "error": _truncate_err(f"{type(exc).__name__}: {exc}"),
        }
        json.dumps(err_doc, allow_nan=False)
        return err_doc


def execute_tool(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Standard lab tool entrypoint alias for `dispatch_v100_day1_benchmark_and_kernel_suite`."""
    return dispatch_v100_day1_benchmark_and_kernel_suite(arguments)


run_tool = dispatch_v100_day1_benchmark_and_kernel_suite


def run_demo_suite() -> dict[str, Any]:
    """Execute all 6 Day-1 V100 + Xeon Broadwell-EP 44C engineering actions and verify end-to-end."""
    r1 = execute_tool({"action": "plan_4xv100_model_placement", "params": {"preset": "all_4_models_compare"}})
    r2 = execute_tool({
        "action": "volta_sm70_kernel_roofline",
        "params": {"kernel_type": "gemm", "tile_m": 64, "tile_n": 64, "tile_k": 32, "num_warps": 8, "regs_per_thread": 64},
    })
    r3 = execute_tool({"action": "xeon_broadwell_numa_topology_plan", "params": {"cpu_moe_layers": 32, "gpu_moe_layers": 8}})
    r4_safe = execute_tool({
        "action": "power_thermal_psu_envelope_audit",
        "params": {
            "num_gpus": 4,
            "gpu_power_limit_w": 180.0,
            "psu_topology": "dual_psu_hx1500i",
            "mains_voltage_v": 120.0,
            "breaker_amps": 15.0,
            "circuit_split": "dedicated_split_circuits",
        },
    })
    r5_go = execute_tool({
        "action": "day1_driver_and_build_gate_check",
        "params": {
            "driver_version": "580.95.05",
            "kernel_module_type": "proprietary",
            "cuda_version": "12.8.1",
            "kernel_version": "6.8.0-51-generic",
            "cmake_flags": "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON",
            "gpu_list": [
                {"index": i, "name": "Tesla V100-SXM2-32GB", "compute_capability": "7.0", "vram_mib": 32768, "temp_c": 42, "power_limit_w": 180}
                for i in range(4)
            ],
            "pcie_link_width": [16, 16, 16, 16],
            "nvlink_matrix": [["X", "PIX", "PIX", "PIX"]] * 4,
            "cpu_model": "Intel(R) Xeon(R) Broadwell-EP 44C @ 2.20GHz",
            "ecc_errors": 0,
        },
    })
    r6 = execute_tool({"action": "generate_day1_acceptance_protocol", "params": {"power_limit_w": 180.0}})
    all_ok = all(r.get("ok") is True for r in (r1, r2, r3, r4_safe, r5_go, r6))
    return _to_json_safe({
        "ok": all_ok,
        "tool": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "actions_verified": 6 if all_ok else 0,
        "results": {
            "placement": r1,
            "roofline": r2,
            "numa": r3,
            "power_safe": r4_safe,
            "gate_go": r5_go,
            "acceptance_protocol": r6,
        },
    })


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description="Tool #72 & Super-Engine #39: 4x V100-SXM2-32GB + Dual Xeon Broadwell-EP 44C Day-1 Suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema JSON")
    sub.add_parser("demo", help="Run all 6 actions end-to-end and emit strictly finite JSON")
    p_exec = sub.add_parser("exec", help="Execute an action from a JSON payload string")
    p_exec.add_argument("--json", required=True, help="JSON object payload with 'action' and 'params'")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.command == "schema":
        print(json.dumps(get_openai_tool_schema(), indent=2, allow_nan=False))
        return 0
    if ns.command == "demo":
        res = run_demo_suite()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1
    if ns.command == "exec":
        res = execute_tool(ns.json)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1
    return 2


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "PROTOCOL_SCHEMA_VERSION",
    "SUPPORTED_ACTIONS",
    "VOLTA_SM70_SPECS",
    "WORKSTATION_SPEC",
    "XEON_CPU_SPECS",
    "MODEL_CATALOG",
    "PRE_UPGRADE_CPU_BASELINES",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "V100_DAY1_BENCHMARK_AND_KERNEL_SUITE_TOOL_SCHEMA",
    "OPENAI_V100_DAY1_BENCHMARK_AND_KERNEL_SUITE_TOOL_SCHEMA",
    "bf16_mma_hardware_available",
    "plan_4xv100_model_placement",
    "volta_sm70_kernel_roofline",
    "xeon_broadwell_numa_topology_plan",
    "power_thermal_psu_envelope_audit",
    "day1_driver_and_build_gate_check",
    "generate_day1_acceptance_protocol",
    "verify_acceptance_protocol_seal",
    "get_openai_tool_schema",
    "dispatch_v100_day1_benchmark_and_kernel_suite",
    "execute_tool",
    "run_tool",
    "run_demo_suite",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())


_V100_BENCH_ACTION_UNSET = object()
_V100_BENCH_PARAMS_UNSET = object()


def dispatch(
    action: Any = _V100_BENCH_ACTION_UNSET,
    params: Any = _V100_BENCH_PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified ExoCore deterministic fail-closed dispatcher for Volta sm_70 Day-1 Benchmark & Kernel Suite."""
    if action is _V100_BENCH_ACTION_UNSET and params is _V100_BENCH_PARAMS_UNSET:
        return dispatch_v100_day1_benchmark_and_kernel_suite({"action": "volta_sm70_kernel_roofline", "params": {}})
    if action is None or action is _V100_BENCH_ACTION_UNSET:
        return {"ok": False, "engine": "v100_day1_benchmark_and_kernel_suite", "error": "Missing or invalid 'action' (got None)."}
    if isinstance(action, str):
        s = action.strip()
        if not s:
            return {"ok": False, "engine": "v100_day1_benchmark_and_kernel_suite", "error": "Action must be a non-empty string."}
        if s.startswith("{") and params in (_V100_BENCH_PARAMS_UNSET, None):
            return dispatch_v100_day1_benchmark_and_kernel_suite(s)
        if params in (_V100_BENCH_PARAMS_UNSET, None):
            p: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            p = dict(params)
        else:
            return {"ok": False, "engine": "v100_day1_benchmark_and_kernel_suite", "error": "'params' must be a JSON object."}
        return dispatch_v100_day1_benchmark_and_kernel_suite({"action": s, "params": p})
    if isinstance(action, Mapping):
        payload = dict(action)
        if params not in (_V100_BENCH_PARAMS_UNSET, None):
            if not isinstance(params, Mapping):
                return {"ok": False, "engine": "v100_day1_benchmark_and_kernel_suite", "error": "'params' must be a JSON object."}
            payload.update(dict(params))
        return dispatch_v100_day1_benchmark_and_kernel_suite(payload)
    return {"ok": False, "engine": "v100_day1_benchmark_and_kernel_suite", "error": f"Unsupported action type: {type(action).__name__}"}
