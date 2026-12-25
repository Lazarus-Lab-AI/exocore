#!/usr/bin/env python3
"""Tool #35: Deterministic GPU Roofline, Volta SM70 Occupancy & Bit-Exact Hadamard/MXFP4/Q4_0 Quantization Simulator Oracle.

100% deterministic, zero-fabrication LLM hardware roofline analyzer, bit-exact
block-quantization & Fast Walsh-Hadamard Transform (FWHT) error simulator, and
CUDA Streaming Multiprocessor (SM) occupancy calculator built purely on Python
stdlib + NumPy (ZERO SciPy, ZERO PyTorch, ZERO eval/exec/compile/__import__,
strict resource caps, guaranteed finite JSON-serializable responses without NaN/Inf).

Modes:
  1. `llm_roofline_and_vram`:
     - Built-in verified hardware specs (`v100_pcie_32gb`, `v100_sxm2_32gb`,
       `rtx_4090_24gb`, `a100_80gb`, `h100_80gb`, `xeon_haswell_workstation_ddr4`) plus
       full custom hardware overrides (`hbm_gbps`, `fp16_tflops`, `fp32_tflops`,
       `vram_gib`, `pcie_gbps`, `has_nvlink`, `bf16_native`).
     - Exact LLM active-weight byte transfer (dense and MoE Coupon-Collector
       touched-expert transfer), KV-cache footprint (standard MHA/GQA/MQA and
       DeepSeek MLA compressed latent `c_KV + k_R`, supporting symmetric and
       asymmetric `-ctk`/`-ctv` quantization across `f32`/`f16`/`bf16`/`fp8`/
       `q8_0`/`q4_0`/`mxfp4`), arithmetic intensity (`FLOPs/Byte`), hardware ridge
       point, `compute_bound` vs `memory_bound` classification, PCIe AllReduce
       overhead penalty (`--split-mode tensor`/`row` vs `--split-mode layer`),
       Volta `sm_70` BF16 emulation penalty check (`bf16_native=False`), VRAM fit
       audit, and theoretical upper-bound prefill/decode `tok/s` ceilings.

  2. `bit_exact_quant_and_hadamard`:
     - Exact NumPy block-quantization & dequantization engines:
       * `Q8_0`: block size 32, symmetric int8 (`[-127..127]`) + IEEE FP16 scale
         (34 bytes / 32 elems = 8.5 bpp).
       * `Q4_0`: block size 32, signed 4-bit nibble (`[-8..+7]`) + IEEE FP16 scale
         (18 bytes / 32 elems = 4.5 bpp).
       * `MXFP4`: OCP Microscaling v1.0 E2M1 4-bit codebook
         `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` with IEEE roundTiesToEven +
         shared E8M0 power-of-2 exponent (17 bytes / 32 elems = 4.25 bpp).
       * Exact bit-level IEEE `FP16` (binary16: 1s/5e/10m) vs `BF16` (bfloat16:
         1s/8e/7m) roundTiesToEven simulator using exact `uint32`/`uint16` bit
         arithmetic (proving 10-bit vs 7-bit mantissa precision & exact dynamic
         range / overflow / underflow / subnormal behavior).
     - Exact O(N log N) normalized orthogonal Fast Walsh-Hadamard Transform
       (`fwht`, `H = H^T`, `H H^T = I`, exact Parseval energy preservation)
       pre-rotation (`llama.cpp PR #21038` / `PR #23615`) with optional
       deterministic random signs (`H D`), computing exact `MSE`, `RMSE`, `MAE`,
       `max_abs_err`, `cosine_similarity`, `relative_l2_err`, and `SQNR (dB)`.

  3. `cuda_sm_occupancy`:
     - Exact NVIDIA `cuda_occupancy.h` Streaming Multiprocessor occupancy engine
       for `sm_70` (Volta V100: 80 SMs, 64 warps/SM, 65536 regs/SM, 256-reg warp
       allocation granularity across 4 sub-partitions, max 32 blocks/SM, up to
       96 KB configurable shared memory/SM), `sm_80` (Ampere A100), `sm_89`
       (Ada Lovelace RTX 4090), and `sm_90` (Hopper H100).
     - Returns exact per-resource block caps, primary & tied limiting resources
       (`warps`, `registers`, `shared_memory`, `blocks_per_sm`), active blocks/SM,
       active warps/SM, active threads/SM, exact achieved occupancy %, register
       cliff analysis, and optimal block-size sweep.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_VECTOR_ELEMS = 262_144  # 256K elements max per call (fast O(N log N) FWHT)
_MAX_MATRIX_ROWS = 4_096
_MAX_SWEEP_BLOCK_SIZES = 64
_MAX_RETURN_RECONSTRUCTED = 4_096
_SQNR_EXACT_ZERO_CAP_DB = 300.0
_GIB = float(1024 ** 3)
_MIB = float(1024 ** 2)


# ---------------------------------------------------------------------------
# Verified Hardware Specifications (Official NVIDIA / Intel Datasheets)
# ---------------------------------------------------------------------------
HARDWARE_SPECS: dict[str, dict[str, Any]] = {
    "v100_pcie_32gb": {
        "name": "NVIDIA Tesla V100 PCIe 32GB",
        "arch": "volta",
        "sm_version": "sm_70",
        "is_cpu": False,
        "hbm_gbps": 900.0,
        "fp16_tflops": 112.0,       # Volta Tensor Core FP16 (250W PCIe datasheet)
        "fp32_tflops": 14.0,        # FP32 CUDA Cores (250W PCIe datasheet)
        "vram_gib": 32.0,
        "pcie_gbps": 15.75,         # PCIe Gen3 x16 unidirectional theoretical
        "has_nvlink": False,
        "nvlink_gbps": 0.0,
        "bf16_native": False,       # Volta sm_70 lacks BF16 MMA hardware
        "num_sms": 80,
        "tdp_w": 250.0,
    },
    "v100_sxm2_32gb": {
        "name": "NVIDIA Tesla V100 SXM2 32GB",
        "arch": "volta",
        "sm_version": "sm_70",
        "is_cpu": False,
        "hbm_gbps": 900.0,
        "fp16_tflops": 125.0,       # Volta Tensor Core FP16 (300W SXM2 -> 138.89 FLOPs/Byte)
        "fp32_tflops": 15.7,        # FP32 CUDA Cores (300W SXM2 datasheet)
        "vram_gib": 32.0,
        "pcie_gbps": 15.75,         # PCIe Gen3 x16 host interface
        "has_nvlink": True,
        "nvlink_gbps": 150.0,       # NVLink 2.0: 300 GB/s bidirectional = 150 GB/s unidirectional
        "bf16_native": False,       # Volta sm_70 lacks BF16 MMA hardware
        "num_sms": 80,
        "tdp_w": 300.0,
    },
    "rtx_4090_24gb": {
        "name": "NVIDIA GeForce RTX 4090 24GB",
        "arch": "ada",
        "sm_version": "sm_89",
        "is_cpu": False,
        "hbm_gbps": 1008.0,         # 384-bit GDDR6X @ 21 Gbps
        "fp16_tflops": 330.3,       # Dense FP16 Tensor Core (FP16 accum; FP32 accum is 165.2)
        "fp32_tflops": 82.6,        # FP32 CUDA Cores
        "vram_gib": 24.0,
        "pcie_gbps": 31.5,          # PCIe Gen4 x16 unidirectional
        "has_nvlink": False,
        "nvlink_gbps": 0.0,
        "bf16_native": True,        # Native BF16 Tensor Cores on sm_89
        "num_sms": 128,
        "tdp_w": 450.0,
    },
    "a100_80gb": {
        "name": "NVIDIA A100 SXM4 80GB",
        "arch": "ampere",
        "sm_version": "sm_80",
        "is_cpu": False,
        "hbm_gbps": 2039.0,         # HBM2e 5120-bit
        "fp16_tflops": 312.0,       # Dense FP16/BF16 Tensor Core
        "fp32_tflops": 19.5,        # FP32 CUDA Cores (TF32 TC is 156 TFLOPS)
        "vram_gib": 80.0,
        "pcie_gbps": 31.5,          # PCIe Gen4 x16
        "has_nvlink": True,
        "nvlink_gbps": 300.0,       # NVLink 3.0: 600 GB/s bidirectional = 300 GB/s unidirectional
        "bf16_native": True,        # Native BF16 Tensor Cores on sm_80
        "num_sms": 108,
        "tdp_w": 400.0,
    },
    "h100_80gb": {
        "name": "NVIDIA H100 SXM5 80GB",
        "arch": "hopper",
        "sm_version": "sm_90",
        "is_cpu": False,
        "hbm_gbps": 3350.0,         # HBM3 5120-bit
        "fp16_tflops": 989.4,       # Dense FP16/BF16 Tensor Core (1978.9 w/ 2:4 sparsity)
        "fp32_tflops": 66.9,        # FP32 CUDA Cores
        "vram_gib": 80.0,
        "pcie_gbps": 63.0,          # PCIe Gen5 x16
        "has_nvlink": True,
        "nvlink_gbps": 450.0,       # NVLink 4.0: 900 GB/s bidirectional = 450 GB/s unidirectional
        "bf16_native": True,        # Native BF16 Tensor Cores on sm_90
        "num_sms": 132,
        "tdp_w": 700.0,
    },
    "xeon_haswell_workstation_ddr4": {
        "name": "Dual-Socket Xeon Haswell-EP Workstation (8-ch DDR4-2133)",
        "arch": "x86_haswell_avx2",
        "sm_version": None,
        "is_cpu": True,
        "hbm_gbps": 136.5,          # 2 sockets x 4 ch x 2133 MT/s x 8 B = 136.53 GB/s theoretical
        "fp16_tflops": 1.2,         # Haswell lacks native FP16 compute (F16C converts to FP32 AVX2)
        "fp32_tflops": 1.2,         # Dual-socket AVX2 FMA3 FP32 peak (~28-36 cores)
        "vram_gib": 256.0,          # System DDR4 capacity
        "pcie_gbps": 15.75,         # PCIe Gen3 x16 slot
        "has_nvlink": False,
        "nvlink_gbps": 0.0,
        "bf16_native": False,       # Haswell lacks AVX-512 BF16
        "num_sms": 0,
        "tdp_w": 290.0,
    },
}

_HARDWARE_ALIASES: dict[str, str] = {
    "v100_pcie": "v100_pcie_32gb",
    "v100_pcie_32g": "v100_pcie_32gb",
    "v100_sxm2": "v100_sxm2_32gb",
    "v100_sxm2_32g": "v100_sxm2_32gb",
    "v100_32gb": "v100_sxm2_32gb",
    "rtx4090": "rtx_4090_24gb",
    "4090": "rtx_4090_24gb",
    "a100": "a100_80gb",
    "a100_sxm4_80gb": "a100_80gb",
    "h100": "h100_80gb",
    "h100_sxm5_80gb": "h100_80gb",
    "workstation_haswell": "xeon_haswell_workstation_ddr4",
    "xeon_haswell_workstation": "xeon_haswell_workstation_ddr4",
}


# ---------------------------------------------------------------------------
# Built-In LLM Architecture Presets (GQA & DeepSeek MLA)
# ---------------------------------------------------------------------------
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "llama3_8b": {
        "name": "Llama-3-8B",
        "total_params_b": 8.03,
        "active_params_b": 8.03,
        "num_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "v_head_dim": 128,
        "attention_type": "gqa",
    },
    "llama3_70b": {
        "name": "Llama-3-70B",
        "total_params_b": 70.6,
        "active_params_b": 70.6,
        "num_layers": 80,
        "hidden_size": 8192,
        "num_attention_heads": 64,
        "num_kv_heads": 8,
        "head_dim": 128,
        "v_head_dim": 128,
        "attention_type": "gqa",
    },
    "qwen2_5_32b": {
        "name": "Qwen2.5-32B",
        "total_params_b": 32.5,
        "active_params_b": 32.5,
        "num_layers": 64,
        "hidden_size": 5120,
        "num_attention_heads": 40,
        "num_kv_heads": 8,
        "head_dim": 128,
        "v_head_dim": 128,
        "attention_type": "gqa",
    },
    "deepseek_v3_671b_mla": {
        "name": "DeepSeek-V3/R1-671B (MLA MoE)",
        "total_params_b": 671.0,
        "active_params_b": 37.0,
        "num_layers": 61,
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "num_kv_heads": 128,
        "head_dim": 128,
        "v_head_dim": 128,
        "attention_type": "mla",
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "num_routed_experts": 256,
        "num_active_experts": 8,
    },
    "deepseek_v4_1_flash_1214": {
        "name": "DeepSeek-V4.1-Flash-1214 (MLA MoE)",
        "total_params_b": 120.0,
        "active_params_b": 14.0,
        "num_layers": 48,
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "num_kv_heads": 64,
        "head_dim": 128,
        "v_head_dim": 128,
        "attention_type": "mla",
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "num_routed_experts": 128,
        "num_active_experts": 8,
    },
}


# ---------------------------------------------------------------------------
# Exact Weight & KV Quantization Bits-Per-Parameter (Including Block Metadata)
# ---------------------------------------------------------------------------
QUANT_BITS_PER_PARAM: dict[str, float] = {
    "f32": 32.0,
    "fp32": 32.0,
    "f16": 16.0,
    "fp16": 16.0,
    "bf16": 16.0,
    "fp8": 8.0,
    "fp8_e4m3": 8.0,
    "fp8_e5m2": 8.0,
    "int8": 8.0,
    "q8_0": 34.0 * 8.0 / 32.0,      # 8.5000 bpp: 32 int8 + 2B fp16 scale
    "q6_k": 210.0 * 8.0 / 256.0,    # 6.5625 bpp: exact GGML block_q6_K
    "q5_0": 22.0 * 8.0 / 32.0,      # 5.5000 bpp: exact GGML block_q5_0
    "q5_1": 24.0 * 8.0 / 32.0,      # 6.0000 bpp: exact GGML block_q5_1
    "q5_k_m": 5.65,
    "q4_k_m": 4.85,
    "q4_1": 20.0 * 8.0 / 32.0,      # 5.0000 bpp: exact GGML block_q4_1
    "q4_0": 18.0 * 8.0 / 32.0,      # 4.5000 bpp: 16B nibbles + 2B fp16 scale
    "iq4_nl": 18.0 * 8.0 / 32.0,    # 4.5000 bpp
    "iq4_xs": 136.0 * 8.0 / 256.0,  # 4.2500 bpp
    "mxfp4": 17.0 * 8.0 / 32.0,     # 4.2500 bpp: 16B E2M1 + 1B E8M0 scale
    "q3_k_m": 3.89,
    "q2_k": 84.0 * 8.0 / 256.0,     # 2.6250 bpp
}


# ---------------------------------------------------------------------------
# Exact CUDA Streaming Multiprocessor Architecture Specifications
# (Official NVIDIA CUDA C++ Programming Guide & cuda_occupancy.h)
# ---------------------------------------------------------------------------
CUDA_SM_SPECS: dict[str, dict[str, Any]] = {
    "sm_70": {
        "arch": "sm_70",
        "arch_name": "Volta",
        "reference_gpu": "NVIDIA Tesla V100",
        "default_num_sms": 80,
        "warp_size": 32,
        "max_warps_per_sm": 64,
        "max_threads_per_sm": 2048,
        "max_blocks_per_sm": 32,
        "max_threads_per_block": 1024,
        "regs_per_sm": 65536,
        "max_regs_per_block": 65536,
        "max_regs_per_thread": 255,
        "reg_alloc_unit_size": 256,
        "warp_alloc_granularity": 4,        # 4 warp schedulers / sub-partitions per SM
        "smem_alloc_unit_bytes": 256,
        "max_smem_per_sm_bytes": 98304,     # 96 KB configurable out of 128 KB unified L1/SMEM
        "default_smem_per_block_bytes": 49152,
        "max_smem_per_block_bytes": 98304,  # 96 KB max opt-in per block on sm_70
        "smem_carveout_options_kb": [0, 8, 16, 32, 64, 96],
        "bf16_native": False,
        "fp16_tensor_core": True,
    },
    "sm_80": {
        "arch": "sm_80",
        "arch_name": "Ampere",
        "reference_gpu": "NVIDIA A100",
        "default_num_sms": 108,
        "warp_size": 32,
        "max_warps_per_sm": 64,
        "max_threads_per_sm": 2048,
        "max_blocks_per_sm": 32,
        "max_threads_per_block": 1024,
        "regs_per_sm": 65536,
        "max_regs_per_block": 65536,
        "max_regs_per_thread": 255,
        "reg_alloc_unit_size": 256,
        "warp_alloc_granularity": 4,
        "smem_alloc_unit_bytes": 128,
        "max_smem_per_sm_bytes": 167936,    # 164 KB out of 192 KB unified L1/SMEM
        "default_smem_per_block_bytes": 49152,
        "max_smem_per_block_bytes": 166912, # 163 KB max opt-in per block (1 KB reserved)
        "smem_carveout_options_kb": [0, 8, 16, 32, 64, 100, 132, 164],
        "bf16_native": True,
        "fp16_tensor_core": True,
    },
    "sm_89": {
        "arch": "sm_89",
        "arch_name": "Ada Lovelace",
        "reference_gpu": "NVIDIA GeForce RTX 4090",
        "default_num_sms": 128,
        "warp_size": 32,
        "max_warps_per_sm": 48,
        "max_threads_per_sm": 1536,
        "max_blocks_per_sm": 24,
        "max_threads_per_block": 1024,
        "regs_per_sm": 65536,
        "max_regs_per_block": 65536,
        "max_regs_per_thread": 255,
        "reg_alloc_unit_size": 256,
        "warp_alloc_granularity": 4,
        "smem_alloc_unit_bytes": 128,
        "max_smem_per_sm_bytes": 102400,    # 100 KB out of 128 KB unified L1/SMEM
        "default_smem_per_block_bytes": 49152,
        "max_smem_per_block_bytes": 101376, # 99 KB max opt-in per block (1 KB reserved)
        "smem_carveout_options_kb": [0, 8, 16, 32, 64, 100],
        "bf16_native": True,
        "fp16_tensor_core": True,
    },
    "sm_90": {
        "arch": "sm_90",
        "arch_name": "Hopper",
        "reference_gpu": "NVIDIA H100",
        "default_num_sms": 132,
        "warp_size": 32,
        "max_warps_per_sm": 64,
        "max_threads_per_sm": 2048,
        "max_blocks_per_sm": 32,
        "max_threads_per_block": 1024,
        "regs_per_sm": 65536,
        "max_regs_per_block": 65536,
        "max_regs_per_thread": 255,
        "reg_alloc_unit_size": 256,
        "warp_alloc_granularity": 4,
        "smem_alloc_unit_bytes": 128,
        "max_smem_per_sm_bytes": 233472,    # 228 KB out of 256 KB unified L1/SMEM
        "default_smem_per_block_bytes": 49152,
        "max_smem_per_block_bytes": 232448, # 227 KB max opt-in per block (1 KB reserved)
        "smem_carveout_options_kb": [0, 8, 16, 32, 64, 100, 132, 164, 196, 228],
        "bf16_native": True,
        "fp16_tensor_core": True,
    },
}

_SM_ARCH_ALIASES: dict[str, str] = {
    "volta": "sm_70",
    "v100": "sm_70",
    "70": "sm_70",
    "7.0": "sm_70",
    "sm70": "sm_70",
    "ampere": "sm_80",
    "a100": "sm_80",
    "80": "sm_80",
    "8.0": "sm_80",
    "sm80": "sm_80",
    "ada": "sm_89",
    "ada_lovelace": "sm_89",
    "rtx4090": "sm_89",
    "rtx_4090": "sm_89",
    "89": "sm_89",
    "8.9": "sm_89",
    "sm89": "sm_89",
    "hopper": "sm_90",
    "h100": "sm_90",
    "90": "sm_90",
    "9.0": "sm_90",
    "sm90": "sm_90",
}

# OCP MXFP4 E2M1 positive codebook (codes 0..7)
_MXFP4_E2M1_POS_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
# Exact round-to-nearest-ties-to-even midpoints between consecutive positive values
_MXFP4_E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
GPU_ROOFLINE_QUANT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "gpu_roofline_quant_oracle",
        "description": (
            "100% deterministic LLM Hardware Roofline, Volta/Ampere/Ada/Hopper CUDA SM Occupancy, "
            "and Bit-Exact Quantization & Fast Walsh-Hadamard Transform (FWHT) Simulator Oracle "
            "(pure Python stdlib + NumPy; zero SciPy/PyTorch, zero eval/exec). Modes: "
            "`llm_roofline_and_vram` (verified specs `v100_pcie_32gb`, `v100_sxm2_32gb`, "
            "`rtx_4090_24gb`, `a100_80gb`, `h100_80gb`, `xeon_haswell_workstation_ddr4` + custom specs; "
            "exact active-weight bytes, GQA & DeepSeek MLA compressed KV-cache footprint with "
            "`f16`/`q8_0`/`q4_0`/`mxfp4` quant, arithmetic intensity FLOPs/Byte, ridge point, "
            "compute-bound vs memory-bound classification, PCIe AllReduce penalty comparing "
            "`--split-mode tensor` vs `--split-mode layer`, Volta sm_70 BF16 emulation penalty "
            "check, VRAM fit audit, and prefill/decode tok/s ceilings), "
            "`bit_exact_quant_and_hadamard` (ops: `quantize`, `compare_hadamard`, `fwht_verify`, "
            "`fp16_vs_bf16`: exact block-32 `Q8_0`, `Q4_0`, OCP `MXFP4` E2M1+E8M0, bit-level IEEE "
            "`FP16` vs `BF16` rounding simulator, exact O(N log N) orthogonal FWHT pre-rotation "
            "for llama.cpp PR #21038 / #23615 with MSE/MAE/max_abs_err/cosine_similarity/SQNR dB), "
            "`cuda_sm_occupancy` (ops: `occupancy`, `sweep`: exact NVIDIA cuda_occupancy.h SM "
            "occupancy calculator for `sm_70`, `sm_80`, `sm_89`, `sm_90` with 256-reg 4-subpartition "
            "allocation granularity, configurable shared-memory carveouts, limiting resource, active "
            "blocks/warps/SM, exact occupancy %, register cliff analysis, and block-size sweep)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "llm_roofline_and_vram",
                        "bit_exact_quant_and_hadamard",
                        "cuda_sm_occupancy",
                    ],
                    "description": (
                        "Oracle mode: LLM roofline/VRAM analysis, bit-exact quantization & "
                        "Hadamard simulation, or CUDA SM occupancy calculator."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Validation, Parsing & JSON-Safety Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None and x < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {x}")
    if max_val is not None and x > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {x}")
    return x


def _as_strict_int(val: Any, name: str, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    out: int
    if isinstance(val, (int, np.integer)):
        out = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        out = int(s, 10)
    elif isinstance(val, (float, np.floating)):
        f = float(val)
        if not (math.isfinite(f) and f.is_integer()):
            raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
        out = int(f)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {out}")
    return out


def _as_bool(val: Any, name: str) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"Parameter '{name}' must be a boolean, got {val!r}")


def _ceil_to_multiple(value: int, unit: int) -> int:
    if value <= 0:
        return 0
    return ((value + unit - 1) // unit) * unit


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy types to strict finite JSON-serializable Python types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in output: {f!r}")
        return f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


# ===========================================================================
# MODE 1: LLM Hardware Roofline, VRAM, KV-Cache (GQA/MLA) & Split-Mode Engine
# ===========================================================================
def _resolve_hardware_spec(params: dict[str, Any]) -> dict[str, Any]:
    raw_hw = params.get("hardware", params.get("hardware_preset", params.get("gpu")))
    custom_spec_dict = params.get("custom_hardware")
    if custom_spec_dict is not None and not isinstance(custom_spec_dict, dict):
        raise ValueError("'custom_hardware' must be a dictionary")

    if raw_hw is None:
        if custom_spec_dict is not None or any(
            k in params for k in ("hbm_gbps", "fp16_tflops", "fp32_tflops", "vram_gib")
        ):
            hw_key = "custom"
        else:
            hw_key = "v100_pcie_32gb"
    else:
        hw_key = str(raw_hw).strip().lower()
        hw_key = _HARDWARE_ALIASES.get(hw_key, hw_key)

    if hw_key in HARDWARE_SPECS:
        spec = dict(HARDWARE_SPECS[hw_key])
        spec["preset_id"] = hw_key
    elif hw_key == "custom":
        spec = {
            "preset_id": "custom",
            "name": str(params.get("hardware_name", "Custom Accelerator")),
            "arch": str(params.get("arch", "custom")),
            "sm_version": params.get("sm_version"),
            "is_cpu": False,
            "hbm_gbps": 900.0,
            "fp16_tflops": 125.0,
            "fp32_tflops": 15.7,
            "vram_gib": 32.0,
            "pcie_gbps": 15.75,
            "has_nvlink": False,
            "nvlink_gbps": 0.0,
            "bf16_native": False,
            "num_sms": 0,
            "tdp_w": 300.0,
        }
    else:
        raise ValueError(
            f"Unknown hardware preset '{raw_hw}'. Expected 'custom' or one of: "
            + ", ".join(sorted(HARDWARE_SPECS.keys()))
        )

    # Apply overrides from custom_hardware dict first, then top-level overrides
    override_sources: list[dict[str, Any]] = []
    if custom_spec_dict is not None:
        override_sources.append(custom_spec_dict)
    override_sources.append(params)

    float_fields = ("hbm_gbps", "fp16_tflops", "fp32_tflops", "vram_gib", "pcie_gbps", "nvlink_gbps", "tdp_w")
    for src in override_sources:
        for fld in float_fields:
            if fld in src and src[fld] is not None:
                min_v = 0.0 if fld in ("nvlink_gbps", "tdp_w") else 1e-9
                spec[fld] = _as_finite_float(src[fld], fld, min_val=min_v)
        if "has_nvlink" in src and src["has_nvlink"] is not None:
            spec["has_nvlink"] = _as_bool(src["has_nvlink"], "has_nvlink")
        if "bf16_native" in src and src["bf16_native"] is not None:
            spec["bf16_native"] = _as_bool(src["bf16_native"], "bf16_native")
        if "is_cpu" in src and src["is_cpu"] is not None:
            spec["is_cpu"] = _as_bool(src["is_cpu"], "is_cpu")
        if "sm_version" in src and src["sm_version"] is not None:
            spec["sm_version"] = str(src["sm_version"]).strip().lower()
        if "arch" in src and src["arch"] is not None:
            spec["arch"] = str(src["arch"]).strip().lower()
        if "hardware_name" in src and src["hardware_name"] is not None:
            spec["name"] = str(src["hardware_name"])

    if spec["has_nvlink"] and spec["nvlink_gbps"] <= 0.0:
        spec["nvlink_gbps"] = 150.0  # Default NVLink 2.0 unidirectional bandwidth if enabled on custom spec
    if not spec["has_nvlink"]:
        spec["nvlink_gbps"] = 0.0

    return spec


def _resolve_quant_bpp(quant_spec: Any, field_name: str) -> tuple[str, float]:
    if isinstance(quant_spec, (int, float, np.integer, np.floating)) and not isinstance(quant_spec, bool):
        bpp = _as_finite_float(quant_spec, field_name, min_val=0.5, max_val=64.0)
        return (f"custom_{bpp:g}bpp", bpp)
    q = str(quant_spec).strip().lower()
    if q in QUANT_BITS_PER_PARAM:
        return (q, QUANT_BITS_PER_PARAM[q])
    raise ValueError(
        f"Unknown quantization format '{quant_spec}' for '{field_name}'. "
        f"Supported: {', '.join(sorted(QUANT_BITS_PER_PARAM.keys()))}"
    )


def _resolve_model_spec(params: dict[str, Any]) -> dict[str, Any]:
    preset_name = params.get("model_preset", params.get("model"))
    if preset_name is not None:
        key = str(preset_name).strip().lower()
        if key not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown model_preset '{preset_name}'. Supported: {', '.join(sorted(MODEL_PRESETS.keys()))}"
            )
        model = dict(MODEL_PRESETS[key])
        model["preset_id"] = key
    else:
        # Sensible 7B/8B-class defaults if fields omitted
        model = {
            "preset_id": "custom",
            "name": str(params.get("model_name", "Custom LLM")),
            "total_params_b": 8.0,
            "active_params_b": None,
            "num_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_kv_heads": 8,
            "head_dim": None,
            "v_head_dim": None,
            "attention_type": "gqa",
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "num_routed_experts": None,
            "num_active_experts": None,
        }

    # Explicit overrides
    if "total_params_b" in params and params["total_params_b"] is not None:
        model["total_params_b"] = _as_finite_float(params["total_params_b"], "total_params_b", min_val=1e-4)
    if "active_params_b" in params and params["active_params_b"] is not None:
        model["active_params_b"] = _as_finite_float(params["active_params_b"], "active_params_b", min_val=1e-4)
    elif model.get("active_params_b") is None:
        model["active_params_b"] = model["total_params_b"]

    if model["active_params_b"] > model["total_params_b"] * (1.0 + 1e-9):
        raise ValueError(
            f"active_params_b ({model['active_params_b']}) cannot exceed total_params_b ({model['total_params_b']})"
        )
    model["active_params_b"] = min(model["active_params_b"], model["total_params_b"])

    for int_field, alias in (
        ("num_layers", "n_layers"),
        ("hidden_size", "d_model"),
        ("num_attention_heads", "n_heads"),
        ("num_kv_heads", "n_kv_heads"),
        ("head_dim", "d_head"),
        ("v_head_dim", None),
        ("kv_lora_rank", "d_c"),
        ("qk_rope_head_dim", "d_r"),
        ("num_routed_experts", None),
        ("num_active_experts", None),
    ):
        raw_v = params.get(int_field)
        if raw_v is None and alias is not None:
            raw_v = params.get(alias)
        if raw_v is not None:
            model[int_field] = _as_strict_int(raw_v, int_field, min_val=1)

    if model.get("head_dim") is None:
        model["head_dim"] = max(1, model["hidden_size"] // model["num_attention_heads"])
    if model.get("v_head_dim") is None:
        model["v_head_dim"] = model["head_dim"]

    attn_raw = params.get("attention_type", model.get("attention_type", "gqa"))
    attn_type = str(attn_raw).strip().lower()
    if attn_type in ("mha", "mqa", "gqa"):
        if attn_type == "mha" and "num_kv_heads" not in params and "n_kv_heads" not in params and preset_name is None:
            model["num_kv_heads"] = model["num_attention_heads"]
        elif attn_type == "mqa" and "num_kv_heads" not in params and "n_kv_heads" not in params and preset_name is None:
            model["num_kv_heads"] = 1
        model["attention_type"] = "gqa"
        model["attention_subtype"] = attn_type
    elif attn_type == "mla":
        model["attention_type"] = "mla"
        model["attention_subtype"] = "mla"
        if model.get("kv_lora_rank") is None:
            model["kv_lora_rank"] = 512
        if model.get("qk_rope_head_dim") is None:
            model["qk_rope_head_dim"] = 64
    else:
        raise ValueError(f"Unknown attention_type '{attn_raw}'; expected 'gqa', 'mha', 'mqa', or 'mla'")

    if model.get("num_kv_heads", 1) > model["num_attention_heads"]:
        raise ValueError(
            f"num_kv_heads ({model['num_kv_heads']}) cannot exceed num_attention_heads ({model['num_attention_heads']})"
        )

    if model.get("num_routed_experts") is not None and model.get("num_active_experts") is not None:
        if model["num_active_experts"] > model["num_routed_experts"]:
            raise ValueError("num_active_experts cannot exceed num_routed_experts")

    return model


def _moe_expected_active_weight_bytes(
    total_weight_bytes: float,
    active_weight_bytes: float,
    tokens_in_step: int,
    num_routed_experts: int | None,
    num_active_experts: int | None,
) -> float:
    """Exact Coupon-Collector expected weight bytes read across `tokens_in_step` tokens."""
    if active_weight_bytes >= total_weight_bytes or tokens_in_step <= 1:
        return active_weight_bytes
    if not num_routed_experts or not num_active_experts or num_routed_experts <= num_active_experts:
        # Without explicit expert topology, approximate sparse routed pool growth capped at total
        return min(total_weight_bytes, active_weight_bytes * (1.0 + 0.25 * math.log2(tokens_in_step)))
    # Decompose active = shared + k * single_expert, total = shared + E * single_expert
    # => routed_pool = (total - active) * E / (E - k), shared = total - routed_pool
    e_total = float(num_routed_experts)
    k_act = float(num_active_experts)
    routed_pool = (total_weight_bytes - active_weight_bytes) * (e_total / (e_total - k_act))
    routed_pool = min(total_weight_bytes, max(0.0, routed_pool))
    shared_bytes = max(0.0, total_weight_bytes - routed_pool)
    # Probability a specific routed expert is hit by at least 1 of T tokens:
    p_hit = 1.0 - ((1.0 - k_act / e_total) ** tokens_in_step)
    return min(total_weight_bytes, shared_bytes + routed_pool * p_hit)


def _compute_multigpu_step_metrics(
    *,
    split_mode: str,
    num_gpus: int,
    has_nvlink: bool,
    pcie_gbps: float,
    nvlink_gbps: float,
    single_gpu_flops_per_s: float,
    single_gpu_hbm_bps: float,
    total_flops: float,
    total_bytes: float,
    tokens_per_step: int,
    num_layers: int,
    hidden_size: int,
    activation_bytes: float,
    allreduces_per_layer: int,
    pcie_efficiency: float,
    nvlink_efficiency: float,
) -> dict[str, Any]:
    """First-principles multi-GPU roofline + PCIe/NVLink interconnect timing model.

    Models:
      - `none` (1 GPU): zero interconnect traffic.
      - `layer` (`--split-mode layer`, pipeline-sequential across GPUs):
        Each GPU executes L/N layers sequentially (1x active GPU compute & HBM for
        a single microbatch), with only (N - 1) point-to-point activation handoffs.
      - `tensor` (`--split-mode tensor` / `row`, tensor-parallel across GPUs):
        Weights & matmuls shard across N GPUs (Nx compute & Nx HBM), requiring
        `allreduces_per_layer * num_layers` collective AllReduces per forward pass.
        * With NVLink (`has_nvlink=True`): full-duplex Ring AllReduce over NVLink
          (`2 * (N-1)/N * M` bytes/GPU, low ~5 us/hop latency).
        * Without NVLink (`has_nvlink=False`, PCIe Gen3/4 without P2P mesh):
          star gather-reduce-scatter bounced through main_gpu / host PCIe root
          complex (`2 * (N-1) * M` bytes traversing the bottleneck PCIe link +
          high PCIe/host synchronization latency per AllReduce).
    """
    payload_bytes = float(tokens_per_step) * float(hidden_size) * float(activation_bytes)

    if num_gpus <= 1 or split_mode == "none":
        eff_flops_s = single_gpu_flops_per_s
        eff_hbm_bps = single_gpu_hbm_bps
        t_compute = total_flops / eff_flops_s
        t_memory = total_bytes / eff_hbm_bps
        t_roofline = max(t_compute, t_memory)
        return {
            "split_mode": "none" if num_gpus <= 1 else split_mode,
            "effective_compute_tflops": eff_flops_s / 1e12,
            "effective_hbm_gbps": eff_hbm_bps / 1e9,
            "comm_ops_per_step": 0,
            "comm_bytes_per_step": 0.0,
            "comm_bandwidth_time_ms": 0.0,
            "comm_latency_time_ms": 0.0,
            "comm_total_time_ms": 0.0,
            "compute_time_ms": t_compute * 1e3,
            "memory_time_ms": t_memory * 1e3,
            "roofline_time_ms": t_roofline * 1e3,
            "total_step_time_ms": t_roofline * 1e3,
            "comm_overhead_fraction": 0.0,
            "tok_s_ceiling": float(tokens_per_step) / t_roofline,
        }

    eff_pcie_bps = max(1e6, pcie_gbps * 1e9 * pcie_efficiency)
    eff_nvlink_bps = max(1e6, nvlink_gbps * 1e9 * nvlink_efficiency) if has_nvlink else 0.0
    link_bps = eff_nvlink_bps if has_nvlink else eff_pcie_bps

    if split_mode == "layer":
        # Sequential pipeline layer split: 1 active GPU at a time, only (N - 1) P2P hops
        eff_flops_s = single_gpu_flops_per_s
        eff_hbm_bps = single_gpu_hbm_bps
        t_compute = total_flops / eff_flops_s
        t_memory = total_bytes / eff_hbm_bps
        t_roofline = max(t_compute, t_memory)

        num_hops = num_gpus - 1
        hop_latency_s = 4e-6 if has_nvlink else 18e-6
        comm_bytes = float(num_hops) * payload_bytes
        comm_bw_s = comm_bytes / link_bps
        comm_lat_s = float(num_hops) * hop_latency_s
        comm_total_s = comm_bw_s + comm_lat_s
        total_s = t_roofline + comm_total_s
        return {
            "split_mode": "layer",
            "effective_compute_tflops": eff_flops_s / 1e12,
            "effective_hbm_gbps": eff_hbm_bps / 1e9,
            "comm_ops_per_step": num_hops,
            "comm_bytes_per_step": comm_bytes,
            "comm_bandwidth_time_ms": comm_bw_s * 1e3,
            "comm_latency_time_ms": comm_lat_s * 1e3,
            "comm_total_time_ms": comm_total_s * 1e3,
            "compute_time_ms": t_compute * 1e3,
            "memory_time_ms": t_memory * 1e3,
            "roofline_time_ms": t_roofline * 1e3,
            "total_step_time_ms": total_s * 1e3,
            "comm_overhead_fraction": comm_total_s / total_s if total_s > 0.0 else 0.0,
            "tok_s_ceiling": float(tokens_per_step) / total_s,
        }

    # split_mode == "tensor" (aka "row")
    eff_flops_s = single_gpu_flops_per_s * float(num_gpus)
    eff_hbm_bps = single_gpu_hbm_bps * float(num_gpus)
    t_compute = total_flops / eff_flops_s
    t_memory = total_bytes / eff_hbm_bps
    t_roofline = max(t_compute, t_memory)

    num_allreduces = allreduces_per_layer * num_layers
    if has_nvlink:
        # Full-duplex NVLink Ring AllReduce: 2 * ((N - 1) / N) * M per GPU
        bytes_per_allreduce_bottleneck = 2.0 * ((num_gpus - 1.0) / float(num_gpus)) * payload_bytes
        latency_per_allreduce_s = 5e-6 * float(num_gpus - 1)
    else:
        # PCIe without NVLink: root-complex / host-bounced star gather-reduce-scatter
        # through main_gpu PCIe link: 2 * (N - 1) * M bytes + host/PCIe sync overhead
        bytes_per_allreduce_bottleneck = 2.0 * float(num_gpus - 1) * payload_bytes
        latency_per_allreduce_s = (120e-6 + 80e-6 * float(num_gpus - 1))

    comm_bytes = float(num_allreduces) * bytes_per_allreduce_bottleneck
    comm_bw_s = comm_bytes / link_bps
    comm_lat_s = float(num_allreduces) * latency_per_allreduce_s
    comm_total_s = comm_bw_s + comm_lat_s
    total_s = t_roofline + comm_total_s

    return {
        "split_mode": "tensor",
        "effective_compute_tflops": eff_flops_s / 1e12,
        "effective_hbm_gbps": eff_hbm_bps / 1e9,
        "comm_ops_per_step": num_allreduces,
        "comm_bytes_per_step": comm_bytes,
        "comm_bandwidth_time_ms": comm_bw_s * 1e3,
        "comm_latency_time_ms": comm_lat_s * 1e3,
        "comm_total_time_ms": comm_total_s * 1e3,
        "compute_time_ms": t_compute * 1e3,
        "memory_time_ms": t_memory * 1e3,
        "roofline_time_ms": t_roofline * 1e3,
        "total_step_time_ms": total_s * 1e3,
        "comm_overhead_fraction": comm_total_s / total_s if total_s > 0.0 else 0.0,
        "tok_s_ceiling": float(tokens_per_step) / total_s,
    }


def solve_llm_roofline_and_vram(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1: Exact LLM Hardware Roofline, KV-Cache (GQA/MLA), BF16 & Split-Mode Analyzer."""
    hw = _resolve_hardware_spec(params)
    model = _resolve_model_spec(params)

    # Quantization & precision parameters
    weight_quant_raw = params.get("weight_quant", params.get("weight_bits_per_param", "fp16"))
    weight_quant_name, weight_bpp = _resolve_quant_bpp(weight_quant_raw, "weight_quant")

    kv_quant_raw = params.get("kv_quant", "f16")
    kv_k_raw = params.get("kv_k_quant", kv_quant_raw)
    kv_v_raw = params.get("kv_v_quant", kv_quant_raw)
    kv_k_name, kv_k_bpp = _resolve_quant_bpp(kv_k_raw, "kv_k_quant")
    kv_v_name, kv_v_bpp = _resolve_quant_bpp(kv_v_raw, "kv_v_quant")
    kv_k_bytes_per_elem = kv_k_bpp / 8.0
    kv_v_bytes_per_elem = kv_v_bpp / 8.0

    compute_dtype = str(params.get("compute_dtype", "fp16")).strip().lower()
    if compute_dtype in ("f16", "half"):
        compute_dtype = "fp16"
    elif compute_dtype in ("f32", "float32"):
        compute_dtype = "fp32"
    elif compute_dtype in ("bfloat16",):
        compute_dtype = "bf16"
    if compute_dtype not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"Unsupported compute_dtype '{compute_dtype}'; expected 'fp16', 'bf16', or 'fp32'")

    activation_dtype = str(params.get("activation_dtype", compute_dtype)).strip().lower()
    if activation_dtype in ("f16", "half"):
        activation_dtype = "fp16"
    elif activation_dtype in ("f32", "float32"):
        activation_dtype = "fp32"
    elif activation_dtype in ("bfloat16",):
        activation_dtype = "bf16"
    act_bytes = 4.0 if activation_dtype == "fp32" else 2.0

    # Workload parameters
    batch_size = _as_strict_int(params.get("batch_size", 1), "batch_size", min_val=1, max_val=65536)
    prompt_len = _as_strict_int(params.get("prompt_len", 2048), "prompt_len", min_val=1, max_val=4_194_304)
    context_len = _as_strict_int(params.get("context_len", prompt_len), "context_len", min_val=1, max_val=4_194_304)
    num_gpus = _as_strict_int(params.get("num_gpus", 1), "num_gpus", min_val=1, max_val=1024)

    split_raw = str(params.get("split_mode", "none" if num_gpus == 1 else "layer")).strip().lower()
    if split_raw in ("row", "tp", "tensor_parallel"):
        split_mode = "tensor"
    elif split_raw in ("pp", "pipeline"):
        split_mode = "layer"
    elif split_raw in ("none", "single", "layer", "tensor"):
        split_mode = "none" if split_raw == "single" else split_raw
    else:
        raise ValueError(f"Unknown split_mode '{split_raw}'; expected 'none', 'layer', or 'tensor'/'row'")

    if num_gpus == 1 and split_mode != "none":
        effective_split_mode = "none"
    else:
        effective_split_mode = split_mode

    mla_rope_fp16 = _as_bool(params.get("mla_rope_fp16", False), "mla_rope_fp16")
    allreduces_per_layer = _as_strict_int(params.get("allreduces_per_layer", 2), "allreduces_per_layer", min_val=1, max_val=16)
    bandwidth_efficiency = _as_finite_float(params.get("bandwidth_efficiency", 1.0), "bandwidth_efficiency", min_val=0.05, max_val=1.0)
    compute_efficiency = _as_finite_float(params.get("compute_efficiency", 1.0), "compute_efficiency", min_val=0.05, max_val=1.0)
    pcie_efficiency = _as_finite_float(params.get("pcie_efficiency", 0.75), "pcie_efficiency", min_val=0.1, max_val=1.0)
    nvlink_efficiency = _as_finite_float(params.get("nvlink_efficiency", 0.85), "nvlink_efficiency", min_val=0.1, max_val=1.0)
    runtime_overhead_gib = _as_finite_float(params.get("runtime_overhead_gib", 0.5), "runtime_overhead_gib", min_val=0.0, max_val=64.0)

    # ------------------------------------------------------------------
    # 1. Volta / Non-Native BF16 Emulation Penalty Audit
    # ------------------------------------------------------------------
    bf16_sources: list[str] = []
    if compute_dtype == "bf16":
        bf16_sources.append("compute_dtype=bf16")
    if weight_quant_name == "bf16":
        bf16_sources.append("weight_quant=bf16")
    if kv_k_name == "bf16":
        bf16_sources.append("kv_k_quant=bf16")
    if kv_v_name == "bf16":
        bf16_sources.append("kv_v_quant=bf16")
    if activation_dtype == "bf16":
        bf16_sources.append("activation_dtype=bf16")

    bf16_requested = len(bf16_sources) > 0
    bf16_emulation_penalty_active = bf16_requested and (not hw["bf16_native"])

    nominal_fp16_tflops = hw["fp16_tflops"]
    nominal_fp32_tflops = hw["fp32_tflops"]
    nominal_hbm_gbps = hw["hbm_gbps"]

    # Nominal hardware FP16 Tensor Core ridge point (exact FLOPs / Byte)
    nominal_fp16_ridge_point = (nominal_fp16_tflops * 1000.0) / nominal_hbm_gbps
    nominal_fp32_ridge_point = (nominal_fp32_tflops * 1000.0) / nominal_hbm_gbps

    if compute_dtype == "fp32":
        active_peak_tflops_unscaled = nominal_fp32_tflops
        bf16_slowdown_factor = 1.0
    elif bf16_emulation_penalty_active:
        # Without native BF16 MMA (e.g. Volta sm_70), BF16 falls back to FP32 SIMT emulation
        active_peak_tflops_unscaled = nominal_fp32_tflops
        bf16_slowdown_factor = nominal_fp16_tflops / nominal_fp32_tflops
    else:
        active_peak_tflops_unscaled = nominal_fp16_tflops
        bf16_slowdown_factor = 1.0

    single_gpu_peak_tflops = active_peak_tflops_unscaled * compute_efficiency
    single_gpu_hbm_gbps = nominal_hbm_gbps * bandwidth_efficiency
    ridge_point_flops_per_byte = (single_gpu_peak_tflops * 1000.0) / single_gpu_hbm_gbps

    # ------------------------------------------------------------------
    # 2. Exact Weight & KV-Cache Footprint (GQA & DeepSeek MLA)
    # ------------------------------------------------------------------
    weight_bytes_total = model["total_params_b"] * 1e9 * (weight_bpp / 8.0)
    weight_bytes_active = model["active_params_b"] * 1e9 * (weight_bpp / 8.0)

    n_layers = model["num_layers"]
    hidden_size = model["hidden_size"]
    n_heads = model["num_attention_heads"]
    n_kv_heads = model["num_kv_heads"]
    head_dim = model["head_dim"]
    v_head_dim = model["v_head_dim"]
    attn_type = model["attention_type"]

    # Standard equivalent MHA F16 KV bytes per token (for MLA compression comparison)
    mha_f16_kv_bytes_per_token = float(n_layers * n_heads * (head_dim + v_head_dim) * 2.0)

    if attn_type == "mla":
        d_c = model["kv_lora_rank"]
        d_r = model["qk_rope_head_dim"]
        rope_bpe = 2.0 if mla_rope_fp16 else kv_k_bytes_per_elem
        kv_bytes_per_token_per_layer = float(d_c) * kv_k_bytes_per_elem + float(d_r) * rope_bpe
        kv_elements_per_token_per_layer = int(d_c + d_r)
        kv_bytes_per_token = float(n_layers) * kv_bytes_per_token_per_layer
        mla_compression_vs_mha_f16 = mha_f16_kv_bytes_per_token / kv_bytes_per_token
        mla_compression_vs_mha_same_quant = (
            float(n_layers * n_heads * (head_dim * kv_k_bytes_per_elem + v_head_dim * kv_v_bytes_per_elem))
            / kv_bytes_per_token
        )
    else:
        kv_bytes_per_token_per_layer = float(n_kv_heads) * (
            float(head_dim) * kv_k_bytes_per_elem + float(v_head_dim) * kv_v_bytes_per_elem
        )
        kv_elements_per_token_per_layer = int(n_kv_heads * (head_dim + v_head_dim))
        kv_bytes_per_token = float(n_layers) * kv_bytes_per_token_per_layer
        mla_compression_vs_mha_f16 = None
        mla_compression_vs_mha_same_quant = None

    kv_cache_bytes_at_context = float(batch_size * context_len) * kv_bytes_per_token
    kv_cache_bytes_prefill_write = float(batch_size * prompt_len) * kv_bytes_per_token
    kv_cache_bytes_decode_write = float(batch_size) * kv_bytes_per_token

    # Transient activation scratchpad (FlashAttention tiled workspace: ~4x hidden per token)
    activation_workspace_bytes = float(batch_size * max(prompt_len, 1) * hidden_size) * act_bytes * 4.0
    runtime_overhead_bytes_total = runtime_overhead_gib * _GIB * float(num_gpus)
    total_vram_required_bytes = (
        weight_bytes_total + kv_cache_bytes_at_context + activation_workspace_bytes + runtime_overhead_bytes_total
    )
    total_vram_available_bytes = hw["vram_gib"] * _GIB * float(num_gpus)
    vram_per_gpu_required_gib = (total_vram_required_bytes / float(num_gpus)) / _GIB
    vram_headroom_gib = (total_vram_available_bytes - total_vram_required_bytes) / _GIB
    fits_in_vram = total_vram_required_bytes <= total_vram_available_bytes

    remaining_for_kv_bytes = max(
        0.0,
        total_vram_available_bytes - weight_bytes_total - runtime_overhead_bytes_total,
    )
    max_context_len_fitting = int(remaining_for_kv_bytes // (float(batch_size) * kv_bytes_per_token))

    # ------------------------------------------------------------------
    # 3. Exact Decode & Prefill FLOPs, Bytes, Arithmetic Intensity & Ceilings
    # ------------------------------------------------------------------
    # DECODE (1 new token per sequence across `batch_size` sequences at `context_len`)
    decode_linear_flops = 2.0 * (model["active_params_b"] * 1e9) * float(batch_size)
    if attn_type == "mla":
        # Absorbed MLA decode attention: Q @ c_KV^T + Q_r @ k_R^T + P @ c_KV
        d_c = model["kv_lora_rank"]
        d_r = model["qk_rope_head_dim"]
        decode_attn_flops = 2.0 * float(batch_size * n_layers * n_heads * context_len * (2 * d_c + d_r))
    else:
        decode_attn_flops = 2.0 * float(batch_size * n_layers * n_heads * context_len * (head_dim + v_head_dim))

    decode_total_flops = decode_linear_flops + decode_attn_flops
    decode_weight_bytes_read = _moe_expected_active_weight_bytes(
        weight_bytes_total,
        weight_bytes_active,
        batch_size,
        model.get("num_routed_experts"),
        model.get("num_active_experts"),
    )
    decode_total_bytes = decode_weight_bytes_read + kv_cache_bytes_at_context + kv_cache_bytes_decode_write
    decode_ai = decode_total_flops / decode_total_bytes
    decode_bound = "compute_bound" if decode_ai >= ridge_point_flops_per_byte else "memory_bound"

    # PREFILL (`prompt_len` tokens per sequence across `batch_size` sequences)
    prefill_tokens = batch_size * prompt_len
    prefill_linear_flops = 2.0 * (model["active_params_b"] * 1e9) * float(prefill_tokens)
    if attn_type == "mla":
        d_r = model["qk_rope_head_dim"]
        # Causal self-attention (factor 1/2 already applied: 2 * 1/2 = 1)
        prefill_attn_flops = float(batch_size * n_layers * n_heads) * (float(prompt_len) ** 2) * float(head_dim + d_r + v_head_dim)
    else:
        prefill_attn_flops = float(batch_size * n_layers * n_heads) * (float(prompt_len) ** 2) * float(head_dim + v_head_dim)

    prefill_total_flops = prefill_linear_flops + prefill_attn_flops
    prefill_weight_bytes_read = _moe_expected_active_weight_bytes(
        weight_bytes_total,
        weight_bytes_active,
        prefill_tokens,
        model.get("num_routed_experts"),
        model.get("num_active_experts"),
    )
    # FlashAttention tiled HBM traffic: weights read once + KV written once + residual stream I/O
    prefill_act_hbm_bytes = 2.0 * float(prefill_tokens * n_layers * hidden_size) * act_bytes
    prefill_total_bytes = prefill_weight_bytes_read + kv_cache_bytes_prefill_write + prefill_act_hbm_bytes
    prefill_ai = prefill_total_flops / prefill_total_bytes
    prefill_bound = "compute_bound" if prefill_ai >= ridge_point_flops_per_byte else "memory_bound"

    # Step timing for selected split_mode + side-by-side layer vs tensor comparison
    single_flops_s = single_gpu_peak_tflops * 1e12
    single_hbm_bps = single_gpu_hbm_gbps * 1e9

    common_step_kwargs = {
        "num_gpus": num_gpus,
        "has_nvlink": hw["has_nvlink"],
        "pcie_gbps": hw["pcie_gbps"],
        "nvlink_gbps": hw["nvlink_gbps"],
        "single_gpu_flops_per_s": single_flops_s,
        "single_gpu_hbm_bps": single_hbm_bps,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "activation_bytes": act_bytes,
        "allreduces_per_layer": allreduces_per_layer,
        "pcie_efficiency": pcie_efficiency,
        "nvlink_efficiency": nvlink_efficiency,
    }

    decode_timing = _compute_multigpu_step_metrics(
        split_mode=effective_split_mode,
        total_flops=decode_total_flops,
        total_bytes=decode_total_bytes,
        tokens_per_step=batch_size,
        **common_step_kwargs,
    )
    prefill_timing = _compute_multigpu_step_metrics(
        split_mode=effective_split_mode,
        total_flops=prefill_total_flops,
        total_bytes=prefill_total_bytes,
        tokens_per_step=prefill_tokens,
        **common_step_kwargs,
    )

    # Always compute explicit layer vs tensor split comparison when num_gpus > 1 (or requested)
    split_comparison: dict[str, Any] | None = None
    warnings: list[str] = []

    if num_gpus > 1:
        dec_layer = _compute_multigpu_step_metrics(
            split_mode="layer",
            total_flops=decode_total_flops,
            total_bytes=decode_total_bytes,
            tokens_per_step=batch_size,
            **common_step_kwargs,
        )
        dec_tensor = _compute_multigpu_step_metrics(
            split_mode="tensor",
            total_flops=decode_total_flops,
            total_bytes=decode_total_bytes,
            tokens_per_step=batch_size,
            **common_step_kwargs,
        )
        pre_layer = _compute_multigpu_step_metrics(
            split_mode="layer",
            total_flops=prefill_total_flops,
            total_bytes=prefill_total_bytes,
            tokens_per_step=prefill_tokens,
            **common_step_kwargs,
        )
        pre_tensor = _compute_multigpu_step_metrics(
            split_mode="tensor",
            total_flops=prefill_total_flops,
            total_bytes=prefill_total_bytes,
            tokens_per_step=prefill_tokens,
            **common_step_kwargs,
        )
        tensor_slower_decode = dec_tensor["tok_s_ceiling"] < dec_layer["tok_s_ceiling"]
        tensor_slower_prefill = pre_tensor["tok_s_ceiling"] < pre_layer["tok_s_ceiling"]
        recommended_split = "layer" if (not hw["has_nvlink"] and tensor_slower_decode) else (
            "tensor" if not tensor_slower_decode else "layer"
        )
        split_comparison = {
            "num_gpus": num_gpus,
            "has_nvlink": hw["has_nvlink"],
            "interconnect": "NVLink" if hw["has_nvlink"] else "PCIe (no NVLink)",
            "decode_layer_tok_s": dec_layer["tok_s_ceiling"],
            "decode_tensor_tok_s": dec_tensor["tok_s_ceiling"],
            "decode_layer_step_ms": dec_layer["total_step_time_ms"],
            "decode_tensor_step_ms": dec_tensor["total_step_time_ms"],
            "decode_tensor_comm_ms": dec_tensor["comm_total_time_ms"],
            "decode_layer_comm_ms": dec_layer["comm_total_time_ms"],
            "decode_tensor_vs_layer_speedup": dec_tensor["tok_s_ceiling"] / dec_layer["tok_s_ceiling"],
            "prefill_layer_tok_s": pre_layer["tok_s_ceiling"],
            "prefill_tensor_tok_s": pre_tensor["tok_s_ceiling"],
            "prefill_tensor_comm_ms": pre_tensor["comm_total_time_ms"],
            "prefill_layer_comm_ms": pre_layer["comm_total_time_ms"],
            "prefill_tensor_vs_layer_speedup": pre_tensor["tok_s_ceiling"] / pre_layer["tok_s_ceiling"],
            "pcie_tensor_split_slower_than_layer": (not hw["has_nvlink"]) and tensor_slower_decode,
            "tensor_slower_than_layer_decode": tensor_slower_decode,
            "tensor_slower_than_layer_prefill": tensor_slower_prefill,
            "recommended_split_mode": recommended_split,
        }
        if (not hw["has_nvlink"]) and effective_split_mode == "tensor":
            warnings.append(
                f"PCIe AllReduce penalty: `--split-mode tensor` across {num_gpus} GPUs without NVLink "
                f"incurs {dec_tensor['comm_total_time_ms']:.2f} ms/token PCIe sync/bounce overhead "
                f"({dec_tensor['tok_s_ceiling']:.2f} tok/s vs {dec_layer['tok_s_ceiling']:.2f} tok/s "
                f"with `--split-mode layer`). Use `--split-mode layer` on PCIe-only rigs."
            )

    if bf16_emulation_penalty_active:
        sm_label = hw["sm_version"] or hw["arch"]
        warnings.append(
            f"BF16 emulation trap on {sm_label} (`bf16_native=False`, sources: {', '.join(bf16_sources)}): "
            f"no native BF16 Tensor Cores; compute falls back from {nominal_fp16_tflops:.1f} TFLOPS FP16 "
            f"to {nominal_fp32_tflops:.1f} TFLOPS FP32 emulation ({bf16_slowdown_factor:.2f}x slowdown). "
            f"Repack BF16 tensors to FP16 or Q8_0."
        )

    if not fits_in_vram:
        warnings.append(
            f"VRAM OOM: requires {total_vram_required_bytes / _GIB:.2f} GiB total "
            f"({vram_per_gpu_required_gib:.2f} GiB/GPU) vs {hw['vram_gib']:.2f} GiB/GPU available."
        )

    return {
        "ok": True,
        "mode": "llm_roofline_and_vram",
        "hardware": {
            "preset_id": hw["preset_id"],
            "name": hw["name"],
            "arch": hw["arch"],
            "sm_version": hw["sm_version"],
            "is_cpu": hw["is_cpu"],
            "num_gpus": num_gpus,
            "hbm_gbps": nominal_hbm_gbps,
            "effective_single_gpu_hbm_gbps": single_gpu_hbm_gbps,
            "fp16_tflops": nominal_fp16_tflops,
            "fp32_tflops": nominal_fp32_tflops,
            "effective_single_gpu_tflops": single_gpu_peak_tflops,
            "vram_gib_per_gpu": hw["vram_gib"],
            "total_vram_gib": hw["vram_gib"] * float(num_gpus),
            "pcie_gbps": hw["pcie_gbps"],
            "has_nvlink": hw["has_nvlink"],
            "nvlink_gbps": hw["nvlink_gbps"],
            "bf16_native": hw["bf16_native"],
        },
        "model": {
            "preset_id": model["preset_id"],
            "name": model["name"],
            "total_params_b": model["total_params_b"],
            "active_params_b": model["active_params_b"],
            "is_moe": model["active_params_b"] < model["total_params_b"],
            "num_layers": n_layers,
            "hidden_size": hidden_size,
            "num_attention_heads": n_heads,
            "num_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "v_head_dim": v_head_dim,
            "attention_type": attn_type,
            "kv_lora_rank": model["kv_lora_rank"] if attn_type == "mla" else None,
            "qk_rope_head_dim": model["qk_rope_head_dim"] if attn_type == "mla" else None,
            "weight_quant": weight_quant_name,
            "weight_bits_per_param": weight_bpp,
            "kv_k_quant": kv_k_name,
            "kv_v_quant": kv_v_name,
            "kv_k_bytes_per_elem": kv_k_bytes_per_elem,
            "kv_v_bytes_per_elem": kv_v_bytes_per_elem,
            "compute_dtype": compute_dtype,
        },
        "workload": {
            "batch_size": batch_size,
            "prompt_len": prompt_len,
            "context_len": context_len,
            "split_mode": effective_split_mode,
        },
        "roofline": {
            "nominal_fp16_ridge_point_flops_per_byte": nominal_fp16_ridge_point,
            "nominal_fp32_ridge_point_flops_per_byte": nominal_fp32_ridge_point,
            "effective_ridge_point_flops_per_byte": ridge_point_flops_per_byte,
            "decode_arithmetic_intensity_flops_per_byte": decode_ai,
            "decode_regime": decode_bound,
            "decode_ridge_ratio": decode_ai / ridge_point_flops_per_byte,
            "prefill_arithmetic_intensity_flops_per_byte": prefill_ai,
            "prefill_regime": prefill_bound,
            "prefill_ridge_ratio": prefill_ai / ridge_point_flops_per_byte,
        },
        "bf16_audit": {
            "bf16_native": hw["bf16_native"],
            "bf16_requested": bf16_requested,
            "bf16_sources": bf16_sources,
            "bf16_emulation_penalty_active": bf16_emulation_penalty_active,
            "bf16_emulation_slowdown_factor": bf16_slowdown_factor,
            "remediation": (
                "Repack BF16 weights/KV/mmproj to FP16 or Q8_0 for native Tensor Core acceleration."
                if bf16_emulation_penalty_active
                else "No BF16 emulation penalty."
            ),
        },
        "memory_and_vram": {
            "weight_bytes_total": weight_bytes_total,
            "weight_bytes_active": weight_bytes_active,
            "weight_gib_total": weight_bytes_total / _GIB,
            "weight_gib_active": weight_bytes_active / _GIB,
            "kv_elements_per_token_per_layer": kv_elements_per_token_per_layer,
            "kv_bytes_per_token": kv_bytes_per_token,
            "kv_cache_bytes_at_context": kv_cache_bytes_at_context,
            "kv_cache_gib_at_context": kv_cache_bytes_at_context / _GIB,
            "kv_cache_mib_at_context": kv_cache_bytes_at_context / _MIB,
            "mla_kv_compression_vs_mha_f16": mla_compression_vs_mha_f16,
            "mla_kv_compression_vs_mha_same_quant": mla_compression_vs_mha_same_quant,
            "activation_workspace_gib": activation_workspace_bytes / _GIB,
            "runtime_overhead_gib_total": runtime_overhead_bytes_total / _GIB,
            "total_vram_required_gib": total_vram_required_bytes / _GIB,
            "vram_per_gpu_required_gib": vram_per_gpu_required_gib,
            "total_vram_available_gib": total_vram_available_bytes / _GIB,
            "vram_headroom_gib": vram_headroom_gib,
            "fits_in_vram": fits_in_vram,
            "max_context_len_fitting": max_context_len_fitting,
        },
        "decode": {
            "linear_flops": decode_linear_flops,
            "attention_flops": decode_attn_flops,
            "total_flops": decode_total_flops,
            "weight_bytes_read": decode_weight_bytes_read,
            "kv_bytes_transferred": kv_cache_bytes_at_context + kv_cache_bytes_decode_write,
            "total_bytes_transferred": decode_total_bytes,
            "arithmetic_intensity_flops_per_byte": decode_ai,
            "regime": decode_bound,
            "tok_s_ceiling": decode_timing["tok_s_ceiling"],
            "tok_s_per_user_ceiling": decode_timing["tok_s_ceiling"] / float(batch_size),
            "step_time_ms": decode_timing["total_step_time_ms"],
            "timing": decode_timing,
        },
        "prefill": {
            "linear_flops": prefill_linear_flops,
            "attention_flops": prefill_attn_flops,
            "total_flops": prefill_total_flops,
            "weight_bytes_read": prefill_weight_bytes_read,
            "kv_bytes_written": kv_cache_bytes_prefill_write,
            "activation_hbm_bytes": prefill_act_hbm_bytes,
            "total_bytes_transferred": prefill_total_bytes,
            "arithmetic_intensity_flops_per_byte": prefill_ai,
            "regime": prefill_bound,
            "tok_s_ceiling": prefill_timing["tok_s_ceiling"],
            "ttft_ms_ceiling": prefill_timing["total_step_time_ms"],
            "timing": prefill_timing,
        },
        "split_mode_comparison": split_comparison,
        "warnings": warnings,
    }


# ===========================================================================
# MODE 2: Bit-Exact Quantization (Q8_0, Q4_0, MXFP4, FP16/BF16) & FWHT Engine
# ===========================================================================
def fwht(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Exact O(N log N) normalized orthogonal Fast Walsh-Hadamard Transform along last axis.

    For power-of-2 N = 2^k, computes y = H_N x where H_N = H_N^T and H_N H_N^T = I_N.
    Exact involution: fwht(fwht(x)) == x to machine epsilon (~1e-15 in float64)
    and exact Parseval energy preservation: ||fwht(x)||_2 == ||x||_2.
    """
    arr = np.asarray(x, dtype=np.float64).copy()
    if arr.ndim == 0:
        raise ValueError("FWHT input must be at least 1D")
    n = arr.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT last dimension must be a positive power of 2, got {n}")
    if n == 1:
        return arr

    h = 1
    while h < n:
        view = arr.reshape(*arr.shape[:-1], n // (2 * h), 2, h)
        a = view[..., 0, :].copy()
        b = view[..., 1, :]
        view[..., 0, :] = a + b
        view[..., 1, :] = a - b
        h *= 2

    if normalize:
        arr *= 1.0 / math.sqrt(float(n))
    return arr


def ifwht(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Exact inverse Fast Walsh-Hadamard Transform (identical to fwht when normalized)."""
    if normalize:
        return fwht(x, normalize=True)
    arr = fwht(x, normalize=False)
    return arr / float(arr.shape[-1])


def _apply_block_hadamard(
    x: np.ndarray,
    block_size: int,
    signs: np.ndarray | None = None,
    inverse: bool = False,
) -> np.ndarray:
    """Apply exact block-wise orthogonal Hadamard rotation (optionally with +-1 signs).

    Forward: y = H (D x). Inverse: x = D (H y). Since H^T = H, D^T = D, H^2 = D^2 = I,
    this transform is strictly orthogonal: ||y||_2 == ||x||_2 and inverse(forward(x)) == x.
    """
    arr = np.asarray(x, dtype=np.float64)
    n_last = arr.shape[-1]
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"hadamard_block_size must be a power of 2, got {block_size}")
    if n_last % block_size != 0:
        raise ValueError(
            f"Input last dimension ({n_last}) must be divisible by hadamard_block_size ({block_size})"
        )

    blocks = arr.reshape(*arr.shape[:-1], n_last // block_size, block_size)
    if not inverse:
        if signs is not None:
            blocks = blocks * signs
        out = fwht(blocks, normalize=True)
    else:
        out = fwht(blocks, normalize=True)
        if signs is not None:
            out = out * signs
    return out.reshape(arr.shape)


def _pad_to_block(flat: np.ndarray, block_size: int = 32) -> tuple[np.ndarray, int]:
    n = flat.size
    rem = n % block_size
    if rem == 0:
        return flat.reshape(-1, block_size), 0
    pad = block_size - rem
    padded = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    return padded.reshape(-1, block_size), pad


def quantize_dequantize_q8_0(x: np.ndarray, block_size: int = 32) -> dict[str, Any]:
    """Exact GGML Q8_0 block quantization & dequantization (block size 32, int8 + FP16 scale)."""
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    blocks, pad_elems = _pad_to_block(arr.ravel(), block_size)

    amax = np.max(np.abs(blocks), axis=1)
    scales_f64 = amax / 127.0
    scale_overflow_blocks = int(np.sum(np.abs(scales_f64) > 65504.0))
    # Store scale as exact IEEE-754 binary16 (saturating at FP16 max 65504.0 to avoid 0*inf NaN)
    scales_f16 = np.clip(scales_f64, -65504.0, 65504.0).astype(np.float16)
    scales_eff = scales_f16.astype(np.float64)

    inv_scales = np.zeros_like(scales_eff)
    np.divide(1.0, scales_eff, out=inv_scales, where=scales_eff != 0.0)
    scaled = blocks * inv_scales[:, None]
    # GGML roundf (round half away from zero) clamped to symmetric [-127, 127]
    q = np.clip(np.trunc(scaled + np.copysign(0.5, scaled)), -127.0, 127.0).astype(np.int8)
    deq_blocks = q.astype(np.float64) * scales_eff[:, None]

    deq_flat = deq_blocks.ravel()[: arr.size]
    n_blocks = blocks.shape[0]
    storage_bytes = n_blocks * (block_size + 2)  # 32 int8 + 2B FP16 scale = 34 B/block

    return {
        "format": "q8_0",
        "block_size": block_size,
        "num_blocks": n_blocks,
        "padded_elements": pad_elems,
        "scale_overflow_blocks": scale_overflow_blocks,
        "storage_bytes": storage_bytes,
        "effective_bits_per_element": (storage_bytes * 8.0) / float(n_blocks * block_size),
        "scales_fp16": scales_f16,
        "quantized_codes": q,
        "dequantized": deq_flat.reshape(orig_shape),
    }


def quantize_dequantize_q4_0(x: np.ndarray, block_size: int = 32) -> dict[str, Any]:
    """Exact GGML Q4_0 block quantization & dequantization (block size 32, 4-bit signed [-8..+7] + FP16 scale)."""
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    blocks, pad_elems = _pad_to_block(arr.ravel(), block_size)

    # Exact GGML Q4_0: pick signed element with maximum absolute value; d = max_signed / -8.0
    idx_max = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(blocks.shape[0]), idx_max]
    scales_f64 = max_signed / -8.0
    scale_overflow_blocks = int(np.sum(np.abs(scales_f64) > 65504.0))
    scales_f16 = np.clip(scales_f64, -65504.0, 65504.0).astype(np.float16)
    scales_eff = scales_f16.astype(np.float64)

    inv_scales = np.zeros_like(scales_eff)
    np.divide(1.0, scales_eff, out=inv_scales, where=scales_eff != 0.0)
    x0 = blocks * inv_scales[:, None]
    # Exact GGML nibble formula: uint8 q in [0, 15], signed value is (q - 8) in [-8, +7]
    nibbles = np.clip(np.floor(x0 + 8.5), 0.0, 15.0).astype(np.uint8)
    deq_blocks = (nibbles.astype(np.float64) - 8.0) * scales_eff[:, None]

    deq_flat = deq_blocks.ravel()[: arr.size]
    n_blocks = blocks.shape[0]
    storage_bytes = n_blocks * (block_size // 2 + 2)  # 16B packed nibbles + 2B FP16 scale = 18 B/block

    return {
        "format": "q4_0",
        "block_size": block_size,
        "num_blocks": n_blocks,
        "padded_elements": pad_elems,
        "scale_overflow_blocks": scale_overflow_blocks,
        "storage_bytes": storage_bytes,
        "effective_bits_per_element": (storage_bytes * 8.0) / float(n_blocks * block_size),
        "scales_fp16": scales_f16,
        "quantized_codes": nibbles,
        "dequantized": deq_flat.reshape(orig_shape),
    }


def _quantize_e2m1_rtne(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact OCP FP4 E2M1 quantization with IEEE-754 roundTiesToEven.

    Positive codebook (codes 0..7): [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].
    Even codes (0, 2, 4, 6 -> m=0) win exact midpoint ties.
    Returns (u4_codes in 0..15 with bit3=sign, dequantized E2M1 float64 values).
    """
    neg_mask = np.signbit(vals)
    mag = np.abs(vals)

    # Start with index 0; advance across exact IEEE roundTiesToEven boundaries:
    # Even-to-odd transitions (0->1, 2->3, 4->5, 6->7) require STRICT '>' (ties go to even).
    # Odd-to-even transitions (1->2, 3->4, 5->6) use '>=' (ties go to even).
    code_mag = np.zeros(mag.shape, dtype=np.uint8)
    code_mag = np.where(mag > 0.25, np.uint8(1), code_mag)
    code_mag = np.where(mag >= 0.75, np.uint8(2), code_mag)
    code_mag = np.where(mag > 1.25, np.uint8(3), code_mag)
    code_mag = np.where(mag >= 1.75, np.uint8(4), code_mag)
    code_mag = np.where(mag > 2.50, np.uint8(5), code_mag)
    code_mag = np.where(mag >= 3.50, np.uint8(6), code_mag)
    code_mag = np.where(mag > 5.00, np.uint8(7), code_mag)

    deq_mag = _MXFP4_E2M1_POS_VALUES[code_mag]
    deq = np.where(neg_mask, -deq_mag, deq_mag)
    u4_codes = (np.where(neg_mask, np.uint8(8), np.uint8(0)) | code_mag).astype(np.uint8)
    return u4_codes, deq


def quantize_dequantize_mxfp4(
    x: np.ndarray,
    block_size: int = 32,
    scale_mode: str = "ceil",
) -> dict[str, Any]:
    """Exact OCP MXFP4 (E2M1 4-bit + shared E8M0 power-of-2 block exponent, block size 32).

    `scale_mode`:
      - `"ceil"` (default, GGML/no-clipping): smallest power-of-2 E8M0 scale X = 2^e
        such that 6.0 * X >= max(|block|).
      - `"ocp_floor"` (OCP MX v1.0 Sec 6.3): e = floor(log2(max(|block|))) - 2.
      - `"mse_optimal"`: evaluates both {e_ceil, e_ceil - 1} E8M0 exponents per block
        and selects the exact lower-MSE legal E8M0 + E2M1 representation.
    """
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    blocks, pad_elems = _pad_to_block(arr.ravel(), block_size)

    amax = np.max(np.abs(blocks), axis=1)
    nonzero = amax > 0.0

    if scale_mode in ("ceil", "ocp_floor"):
        exp_unbiased = np.full(blocks.shape[0], -127, dtype=np.int32)
        if np.any(nonzero):
            if scale_mode == "ceil":
                e_raw = np.ceil(np.log2(amax[nonzero] / 6.0)).astype(np.int32)
            else:
                e_raw = (np.floor(np.log2(amax[nonzero])).astype(np.int32)) - 2
            exp_unbiased[nonzero] = np.clip(e_raw, -127, 127)

        e8m0_u8 = (exp_unbiased + 127).astype(np.uint8)
        scales = np.where(nonzero, np.ldexp(np.ones_like(amax), exp_unbiased), 0.0)
        inv_scales = np.where(nonzero, np.ldexp(np.ones_like(amax), -exp_unbiased), 0.0)
        scaled = blocks * inv_scales[:, None]
        u4_codes, deq_e2m1 = _quantize_e2m1_rtne(scaled)
        deq_blocks = deq_e2m1 * scales[:, None]
    elif scale_mode == "mse_optimal":
        e_ceil = np.full(blocks.shape[0], -127, dtype=np.int32)
        if np.any(nonzero):
            e_ceil[nonzero] = np.clip(np.ceil(np.log2(amax[nonzero] / 6.0)).astype(np.int32), -127, 127)
        best_exp = e_ceil.copy()
        best_scales = np.zeros_like(amax)
        best_codes = np.zeros(blocks.shape, dtype=np.uint8)
        best_deq = np.zeros_like(blocks)
        best_mse = np.full(blocks.shape[0], np.inf, dtype=np.float64)
        for delta in (0, -1):
            cand_exp = np.where(nonzero, np.clip(e_ceil + delta, -127, 127), -127)
            cand_s = np.where(nonzero, np.ldexp(np.ones_like(amax), cand_exp), 0.0)
            cand_inv = np.where(nonzero, np.ldexp(np.ones_like(amax), -cand_exp), 0.0)
            cand_codes, cand_e2m1 = _quantize_e2m1_rtne(blocks * cand_inv[:, None])
            cand_deq = cand_e2m1 * cand_s[:, None]
            cand_mse = np.mean((blocks - cand_deq) ** 2, axis=1)
            better = cand_mse < best_mse
            best_exp[better] = cand_exp[better]
            best_scales[better] = cand_s[better]
            best_codes[better] = cand_codes[better]
            best_deq[better] = cand_deq[better]
            best_mse[better] = cand_mse[better]
        e8m0_u8 = (best_exp + 127).astype(np.uint8)
        scales = best_scales
        u4_codes = best_codes
        deq_blocks = best_deq
    else:
        raise ValueError(
            f"Unknown mxfp4 scale_mode '{scale_mode}'; expected 'ceil', 'ocp_floor', or 'mse_optimal'"
        )

    deq_flat = deq_blocks.ravel()[: arr.size]
    n_blocks = blocks.shape[0]
    storage_bytes = n_blocks * (block_size // 2 + 1)  # 16B E2M1 + 1B E8M0 = 17 B/block

    return {
        "format": "mxfp4",
        "scale_mode": scale_mode,
        "block_size": block_size,
        "num_blocks": n_blocks,
        "padded_elements": pad_elems,
        "storage_bytes": storage_bytes,
        "effective_bits_per_element": (storage_bytes * 8.0) / float(n_blocks * block_size),
        "scales_e8m0_u8": e8m0_u8,
        "scales_pow2": scales,
        "quantized_codes": u4_codes,
        "dequantized": deq_flat.reshape(orig_shape),
    }


def round_fp16_exact(x: np.ndarray) -> dict[str, Any]:
    """Exact bit-level IEEE-754 binary16 (FP16: 1s / 5e / 10m) rounding simulator."""
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        fp16 = arr.astype(np.float16)
    bits_u16 = fp16.view(np.uint16)
    exp_bits = (bits_u16 >> np.uint16(10)) & np.uint16(0x1F)
    mant_bits = bits_u16 & np.uint16(0x03FF)

    deq = fp16.astype(np.float64)
    input_finite = np.isfinite(arr)
    overflow_mask = input_finite & np.isinf(deq)
    underflow_to_zero_mask = (arr != 0.0) & (deq == 0.0)
    subnormal_mask = (exp_bits == 0) & (mant_bits != 0)

    return {
        "format": "fp16",
        "sign_bits": 1,
        "exponent_bits": 5,
        "mantissa_bits": 10,
        "exponent_bias": 15,
        "machine_epsilon": float(2.0 ** -10),
        "max_finite": 65504.0,
        "min_positive_normal": float(2.0 ** -14),
        "min_positive_subnormal": float(2.0 ** -24),
        "bits_u16": bits_u16,
        "dequantized": deq,
        "overflow_count": int(np.sum(overflow_mask)),
        "underflow_to_zero_count": int(np.sum(underflow_to_zero_mask)),
        "subnormal_count": int(np.sum(subnormal_mask)),
        "effective_bits_per_element": 16.0,
    }


def round_bf16_exact(x: np.ndarray) -> dict[str, Any]:
    """Exact bit-level IEEE BFloat16 (BF16: 1s / 8e / 7m) roundTiesToEven simulator.

    Performs bit-exact FP32 -> BF16 uint32 round-to-nearest-even (identical to
    hardware `cvt.rn.bf16.f32`), preserving FP32 exponent range ([-126, +127]),
    signed zeros, subnormals, infinities, and canonical quiet NaNs.
    """
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        f32 = arr.astype(np.float32)

    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Overflow wrap only possible on NaN inputs, which are explicitly masked below
    with np.errstate(over="ignore"):
        rounded = u32 + rounding_bias
    bits_u16 = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        qnan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
        bits_u16 = np.where(is_nan, qnan_bits, bits_u16)

    exp_bits = (bits_u16 >> np.uint16(7)) & np.uint16(0xFF)
    mant_bits = bits_u16 & np.uint16(0x007F)

    deq_u32 = bits_u16.astype(np.uint32) << np.uint32(16)
    deq = deq_u32.view(np.float32).astype(np.float64)

    input_finite = np.isfinite(arr)
    overflow_mask = input_finite & np.isinf(deq)
    underflow_to_zero_mask = (arr != 0.0) & (deq == 0.0)
    subnormal_mask = (exp_bits == 0) & (mant_bits != 0)

    return {
        "format": "bf16",
        "sign_bits": 1,
        "exponent_bits": 8,
        "mantissa_bits": 7,
        "exponent_bias": 127,
        "machine_epsilon": float(2.0 ** -7),
        "max_finite": float(255.0 * (2.0 ** 120)),   # (2 - 2^-7) * 2^127 = 3.38953139e38
        "min_positive_normal": float(2.0 ** -126),
        "min_positive_subnormal": float(2.0 ** -133),
        "bits_u16": bits_u16,
        "dequantized": deq,
        "overflow_count": int(np.sum(overflow_mask)),
        "underflow_to_zero_count": int(np.sum(underflow_to_zero_mask)),
        "subnormal_count": int(np.sum(subnormal_mask)),
        "effective_bits_per_element": 16.0,
    }


def compute_error_metrics(reference: np.ndarray, reconstructed: np.ndarray) -> dict[str, Any]:
    """Compute exact float64 MSE, RMSE, MAE, max_abs_err, cosine_similarity, and SQNR (dB)."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    rec = np.asarray(reconstructed, dtype=np.float64).ravel()
    if ref.shape != rec.shape:
        raise ValueError(f"Shape mismatch: reference {ref.shape} vs reconstructed {rec.shape}")
    if ref.size == 0:
        raise ValueError("Cannot compute error metrics on empty tensor")

    finite_mask = np.isfinite(ref) & np.isfinite(rec)
    nonfinite_count = int(ref.size - np.sum(finite_mask))
    if nonfinite_count > 0:
        # Compute finite-subset metrics cleanly while flagging overflow/nonfinite explicitly
        if not np.any(finite_mask):
            return {
                "all_finite": False,
                "nonfinite_count": nonfinite_count,
                "mse": None,
                "rmse": None,
                "mae": None,
                "max_abs_err": None,
                "signal_power": float(np.mean(ref[np.isfinite(ref)] ** 2)) if np.any(np.isfinite(ref)) else 0.0,
                "sqnr_db": None,
                "cosine_similarity": None,
                "relative_l2_err": None,
                "exact_zero_error": False,
            }
        ref_f = ref[finite_mask]
        rec_f = rec[finite_mask]
    else:
        ref_f = ref
        rec_f = rec

    diff = ref_f - rec_f
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    mae = float(np.mean(abs_diff))
    max_abs_err = float(np.max(abs_diff))

    sig_power = float(np.mean(ref_f * ref_f))
    ref_norm = float(np.linalg.norm(ref_f))
    rec_norm = float(np.linalg.norm(rec_f))
    err_norm = float(np.linalg.norm(diff))

    exact_zero_error = (mse == 0.0) and (nonfinite_count == 0)
    if sig_power == 0.0:
        sqnr_db = _SQNR_EXACT_ZERO_CAP_DB if mse == 0.0 else 0.0
    elif mse == 0.0:
        sqnr_db = _SQNR_EXACT_ZERO_CAP_DB
    else:
        sqnr_db = float(10.0 * math.log10(sig_power / mse))

    if ref_norm == 0.0 and rec_norm == 0.0:
        cos_sim = 1.0
    elif ref_norm == 0.0 or rec_norm == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float(np.clip(np.dot(ref_f, rec_f) / (ref_norm * rec_norm), -1.0, 1.0))

    rel_l2 = 0.0 if ref_norm == 0.0 else float(err_norm / ref_norm)

    return {
        "all_finite": nonfinite_count == 0,
        "nonfinite_count": nonfinite_count,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_abs_err": max_abs_err,
        "signal_power": sig_power,
        "sqnr_db": sqnr_db,
        "cosine_similarity": cos_sim,
        "relative_l2_err": rel_l2,
        "exact_zero_error": exact_zero_error,
    }


def _parse_or_generate_tensor(params: dict[str, Any]) -> tuple[np.ndarray, str]:
    if "values" in params and params["values"] is not None:
        raw = params["values"]
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim not in (1, 2):
            raise ValueError(f"'values' must be 1D or 2D array, got {arr.ndim}D")
        if arr.size == 0:
            raise ValueError("'values' cannot be empty")
        if arr.size > _MAX_VECTOR_ELEMS:
            raise ValueError(f"'values' element count ({arr.size}) exceeds cap ({_MAX_VECTOR_ELEMS})")
        if arr.ndim == 2 and arr.shape[0] > _MAX_MATRIX_ROWS:
            raise ValueError(f"'values' row count ({arr.shape[0]}) exceeds cap ({_MAX_MATRIX_ROWS})")
        if not np.all(np.isfinite(arr)):
            raise ValueError("'values' must contain only finite numbers")
        return arr, "explicit"

    gen_kind = str(params.get("generator", "outlier_kv")).strip().lower()
    seed = _as_strict_int(params.get("seed", 42), "seed", min_val=0, max_val=2**31 - 1)
    rng = np.random.default_rng(seed)

    if "shape" in params and params["shape"] is not None:
        raw_shape = params["shape"]
        if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) not in (1, 2):
            raise ValueError("'shape' must be a 1-element or 2-element list of positive ints")
        shape = tuple(_as_strict_int(d, "shape", min_val=1) for d in raw_shape)
    else:
        length = _as_strict_int(params.get("length", 1024), "length", min_val=1, max_val=_MAX_VECTOR_ELEMS)
        shape = (length,)

    total = int(math.prod(shape))
    if total > _MAX_VECTOR_ELEMS:
        raise ValueError(f"Generated tensor size ({total}) exceeds cap ({_MAX_VECTOR_ELEMS})")

    if gen_kind == "gaussian":
        std = _as_finite_float(params.get("std", 1.0), "std", min_val=1e-9)
        arr = rng.normal(0.0, std, size=shape)
    elif gen_kind == "uniform":
        low = _as_finite_float(params.get("low", -1.0), "low")
        high = _as_finite_float(params.get("high", 1.0), "high")
        if high <= low:
            raise ValueError("'high' must be greater than 'low'")
        arr = rng.uniform(low, high, size=shape)
    elif gen_kind in ("outlier_kv", "outlier"):
        std = _as_finite_float(params.get("std", 1.0), "std", min_val=1e-9)
        outlier_scale = _as_finite_float(params.get("outlier_scale", 30.0), "outlier_scale", min_val=1.0)
        outlier_fraction = _as_finite_float(params.get("outlier_fraction", 0.03), "outlier_fraction", min_val=1e-4, max_val=0.5)
        arr = rng.normal(0.0, std, size=shape)
        d_last = shape[-1]
        n_outlier_channels = max(1, int(round(d_last * outlier_fraction)))
        outlier_idx = rng.choice(d_last, size=n_outlier_channels, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_outlier_channels)
        if arr.ndim == 1:
            arr[outlier_idx] = signs * outlier_scale * std + rng.normal(0.0, 0.25 * std, size=n_outlier_channels)
        else:
            arr[:, outlier_idx] = (
                signs[None, :] * outlier_scale * std
                + rng.normal(0.0, 0.25 * std, size=(shape[0], n_outlier_channels))
            )
    else:
        raise ValueError(f"Unknown generator '{gen_kind}'; expected 'gaussian', 'uniform', or 'outlier_kv'")

    return arr, f"generated:{gen_kind}(seed={seed})"


def _largest_pow2_divisor(n: int) -> int:
    return n & (-n)


def _run_single_format(
    arr: np.ndarray,
    fmt: str,
    *,
    use_hadamard: bool,
    hadamard_block_size: int | None,
    use_random_signs: bool,
    seed: int,
    mxfp4_scale_mode: str,
    return_reconstructed: bool,
) -> dict[str, Any]:
    fmt_low = str(fmt).strip().lower()
    if fmt_low not in ("q8_0", "q4_0", "mxfp4", "fp16", "bf16"):
        raise ValueError(f"Unknown quantization format '{fmt}'; expected 'q8_0', 'q4_0', 'mxfp4', 'fp16', or 'bf16'")

    working = arr
    used_had_block: int | None = None
    signs: np.ndarray | None = None

    if use_hadamard:
        d_last = arr.shape[-1]
        if hadamard_block_size is None:
            used_had_block = _largest_pow2_divisor(d_last)
            if used_had_block < 2:
                raise ValueError(
                    f"Cannot apply Hadamard rotation: last dimension {d_last} has no power-of-2 divisor >= 2"
                )
        else:
            used_had_block = _as_strict_int(hadamard_block_size, "hadamard_block_size", min_val=2)
        if use_random_signs:
            rng = np.random.default_rng(seed + 104729)
            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=used_had_block)
        working = _apply_block_hadamard(arr, used_had_block, signs=signs, inverse=False)

    if fmt_low == "q8_0":
        qres = quantize_dequantize_q8_0(working)
    elif fmt_low == "q4_0":
        qres = quantize_dequantize_q4_0(working)
    elif fmt_low == "mxfp4":
        qres = quantize_dequantize_mxfp4(working, scale_mode=mxfp4_scale_mode)
    elif fmt_low == "fp16":
        qres = round_fp16_exact(working)
    else:
        qres = round_bf16_exact(working)

    rec = qres["dequantized"]
    if use_hadamard:
        assert used_had_block is not None
        if np.all(np.isfinite(rec)):
            rec = _apply_block_hadamard(rec, used_had_block, signs=signs, inverse=True)

    metrics = compute_error_metrics(arr, rec)
    eff_bpp = float(qres["effective_bits_per_element"])

    out: dict[str, Any] = {
        "format": fmt_low,
        "use_hadamard": use_hadamard,
        "hadamard_block_size": used_had_block,
        "use_random_signs": use_random_signs if use_hadamard else False,
        "effective_bits_per_element": eff_bpp,
        "compression_ratio_vs_fp16": 16.0 / eff_bpp,
        **metrics,
    }
    if "block_size" in qres:
        out["block_size"] = int(qres["block_size"])
        out["num_blocks"] = int(qres["num_blocks"])
        out["storage_bytes"] = int(qres["storage_bytes"])
        out["padded_elements"] = int(qres["padded_elements"])
    if fmt_low == "mxfp4":
        out["scale_mode"] = qres["scale_mode"]
    if fmt_low in ("fp16", "bf16"):
        out["overflow_count"] = int(qres["overflow_count"])
        out["underflow_to_zero_count"] = int(qres["underflow_to_zero_count"])
        out["subnormal_count"] = int(qres["subnormal_count"])
        out["mantissa_bits"] = int(qres["mantissa_bits"])
        out["exponent_bits"] = int(qres["exponent_bits"])
        out["machine_epsilon"] = float(qres["machine_epsilon"])
        out["max_finite"] = float(qres["max_finite"])

    if return_reconstructed:
        if arr.size > _MAX_RETURN_RECONSTRUCTED:
            raise ValueError(
                f"return_reconstructed=True refused for tensor size {arr.size} > {_MAX_RETURN_RECONSTRUCTED}"
            )
        if np.all(np.isfinite(rec)):
            out["reconstructed"] = rec.tolist()
        else:
            out["reconstructed"] = [None if not math.isfinite(v) else float(v) for v in rec.ravel()]

    return out


def solve_bit_exact_quant_and_hadamard(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2: Bit-Exact Q8_0 / Q4_0 / MXFP4 / FP16 / BF16 & Orthogonal FWHT Simulator."""
    op = str(params.get("op", "")).strip().lower()
    if not op:
        if params.get("compare_hadamard"):
            op = "compare_hadamard"
        elif "format" in params or "formats" in params:
            op = "quantize"
        else:
            op = "compare_hadamard"

    seed = _as_strict_int(params.get("seed", 42), "seed", min_val=0, max_val=2**31 - 1)
    mxfp4_scale_mode = str(params.get("mxfp4_scale_mode", "ceil")).strip().lower()
    use_random_signs = _as_bool(params.get("use_random_signs", False), "use_random_signs")
    hadamard_block_size = params.get("hadamard_block_size")
    if hadamard_block_size is not None:
        hadamard_block_size = _as_strict_int(hadamard_block_size, "hadamard_block_size", min_val=2)
    return_reconstructed = _as_bool(params.get("return_reconstructed", False), "return_reconstructed")

    # ------------------------------------------------------------------
    # op == "fwht_verify" / "fwht"
    # ------------------------------------------------------------------
    if op in ("fwht_verify", "fwht", "hadamard_verify"):
        arr, source = _parse_or_generate_tensor(params)
        n_last = arr.shape[-1]
        if (n_last & (n_last - 1)) != 0:
            raise ValueError(f"fwht_verify requires power of 2 last dimension, got {n_last}")

        y = fwht(arr, normalize=True)
        x_roundtrip = fwht(y, normalize=True)

        rt_err = x_roundtrip - arr
        rt_l2 = float(np.linalg.norm(rt_err))
        rt_linf = float(np.max(np.abs(rt_err)))
        norm_in = float(np.linalg.norm(arr))
        norm_out = float(np.linalg.norm(y))
        energy_diff = abs(norm_out - norm_in)
        energy_rel_diff = energy_diff / norm_in if norm_in > 0.0 else 0.0

        rms_in = float(np.sqrt(np.mean(arr * arr)))
        rms_out = float(np.sqrt(np.mean(y * y)))
        crest_in = float(np.max(np.abs(arr)) / rms_in) if rms_in > 0.0 else 0.0
        crest_out = float(np.max(np.abs(y)) / rms_out) if rms_out > 0.0 else 0.0

        res: dict[str, Any] = {
            "ok": True,
            "mode": "bit_exact_quant_and_hadamard",
            "op": "fwht_verify",
            "source": source,
            "shape": list(arr.shape),
            "length_last_axis": n_last,
            "input_l2_norm": norm_in,
            "output_l2_norm": norm_out,
            "energy_preservation_abs_err": energy_diff,
            "energy_preservation_rel_err": energy_rel_diff,
            "roundtrip_l2_err": rt_l2,
            "roundtrip_max_abs_err": rt_linf,
            "orthogonal_verified": (rt_l2 < 1e-12) and (energy_diff < 1e-12),
            "crest_factor_before": crest_in,
            "crest_factor_after": crest_out,
            "crest_factor_reduction": crest_in / crest_out if crest_out > 0.0 else 1.0,
        }
        if return_reconstructed:
            if arr.size > _MAX_RETURN_RECONSTRUCTED:
                raise ValueError("Tensor too large for return_reconstructed=True")
            res["transformed"] = y.tolist()
            res["roundtrip"] = x_roundtrip.tolist()
        return res

    # ------------------------------------------------------------------
    # op == "fp16_vs_bf16"
    # ------------------------------------------------------------------
    if op in ("fp16_vs_bf16", "ieee_fp16_bf16"):
        if "values" in params and params["values"] is not None:
            arr, source = _parse_or_generate_tensor(params)
        else:
            # Default: deterministic Gaussian probe + optional extreme-range values
            arr, source = _parse_or_generate_tensor({**params, "generator": params.get("generator", "gaussian")})

        fp16_res = round_fp16_exact(arr)
        bf16_res = round_bf16_exact(arr)
        fp16_metrics = compute_error_metrics(arr, fp16_res["dequantized"])
        bf16_metrics = compute_error_metrics(arr, bf16_res["dequantized"])

        sqnr_diff = None
        if fp16_metrics["sqnr_db"] is not None and bf16_metrics["sqnr_db"] is not None:
            sqnr_diff = fp16_metrics["sqnr_db"] - bf16_metrics["sqnr_db"]

        out: dict[str, Any] = {
            "ok": True,
            "mode": "bit_exact_quant_and_hadamard",
            "op": "fp16_vs_bf16",
            "source": source,
            "shape": list(arr.shape),
            "num_elements": int(arr.size),
            "fp16": {
                "sign_bits": 1,
                "exponent_bits": 5,
                "mantissa_bits": 10,
                "exponent_bias": 15,
                "machine_epsilon": fp16_res["machine_epsilon"],
                "max_finite": fp16_res["max_finite"],
                "min_positive_normal": fp16_res["min_positive_normal"],
                "min_positive_subnormal": fp16_res["min_positive_subnormal"],
                "overflow_count": fp16_res["overflow_count"],
                "underflow_to_zero_count": fp16_res["underflow_to_zero_count"],
                "subnormal_count": fp16_res["subnormal_count"],
                **fp16_metrics,
            },
            "bf16": {
                "sign_bits": 1,
                "exponent_bits": 8,
                "mantissa_bits": 7,
                "exponent_bias": 127,
                "machine_epsilon": bf16_res["machine_epsilon"],
                "max_finite": bf16_res["max_finite"],
                "min_positive_normal": bf16_res["min_positive_normal"],
                "min_positive_subnormal": bf16_res["min_positive_subnormal"],
                "overflow_count": bf16_res["overflow_count"],
                "underflow_to_zero_count": bf16_res["underflow_to_zero_count"],
                "subnormal_count": bf16_res["subnormal_count"],
                **bf16_metrics,
            },
            "precision_ratio_fp16_over_bf16": bf16_res["machine_epsilon"] / fp16_res["machine_epsilon"],  # exact 8.0x
            "theoretical_sqnr_advantage_fp16_db": float(20.0 * math.log10(8.0)),  # exact 18.0618 dB
            "observed_sqnr_advantage_fp16_db": sqnr_diff,
            "bf16_dynamic_range_advantage": bf16_res["overflow_count"] < fp16_res["overflow_count"]
            or bf16_res["underflow_to_zero_count"] < fp16_res["underflow_to_zero_count"],
        }
        if arr.size <= 64 or return_reconstructed:
            if arr.size <= _MAX_RETURN_RECONSTRUCTED:
                out["fp16"]["hex_bits"] = [f"0x{int(b):04x}" for b in fp16_res["bits_u16"].ravel()]
                out["bf16"]["hex_bits"] = [f"0x{int(b):04x}" for b in bf16_res["bits_u16"].ravel()]
                out["fp16"]["rounded_values"] = [
                    None if not math.isfinite(v) else float(v) for v in fp16_res["dequantized"].ravel()
                ]
                out["bf16"]["rounded_values"] = [
                    None if not math.isfinite(v) else float(v) for v in bf16_res["dequantized"].ravel()
                ]
        return out

    # ------------------------------------------------------------------
    # op == "quantize"
    # ------------------------------------------------------------------
    if op == "quantize":
        arr, source = _parse_or_generate_tensor(params)
        use_hadamard = _as_bool(params.get("use_hadamard", False), "use_hadamard")

        if "formats" in params and params["formats"] is not None:
            raw_fmts = params["formats"]
            if not isinstance(raw_fmts, (list, tuple)) or len(raw_fmts) == 0:
                raise ValueError("'formats' must be a non-empty list")
            fmts = [str(f).strip().lower() for f in raw_fmts]
            results_map = {
                f: _run_single_format(
                    arr,
                    f,
                    use_hadamard=use_hadamard,
                    hadamard_block_size=hadamard_block_size,
                    use_random_signs=use_random_signs,
                    seed=seed,
                    mxfp4_scale_mode=mxfp4_scale_mode,
                    return_reconstructed=return_reconstructed,
                )
                for f in fmts
            }
            return {
                "ok": True,
                "mode": "bit_exact_quant_and_hadamard",
                "op": "quantize",
                "source": source,
                "shape": list(arr.shape),
                "num_elements": int(arr.size),
                "use_hadamard": use_hadamard,
                "results": results_map,
            }

        fmt = str(params.get("format", "q4_0")).strip().lower()
        single = _run_single_format(
            arr,
            fmt,
            use_hadamard=use_hadamard,
            hadamard_block_size=hadamard_block_size,
            use_random_signs=use_random_signs,
            seed=seed,
            mxfp4_scale_mode=mxfp4_scale_mode,
            return_reconstructed=return_reconstructed,
        )
        return {
            "ok": True,
            "mode": "bit_exact_quant_and_hadamard",
            "op": "quantize",
            "source": source,
            "shape": list(arr.shape),
            "num_elements": int(arr.size),
            **single,
        }

    # ------------------------------------------------------------------
    # op == "compare_hadamard"
    # ------------------------------------------------------------------
    if op == "compare_hadamard":
        arr, source = _parse_or_generate_tensor(params)
        raw_fmts = params.get("formats", ["q8_0", "q4_0", "mxfp4"])
        if isinstance(raw_fmts, str):
            fmts = [raw_fmts.strip().lower()]
        elif isinstance(raw_fmts, (list, tuple)) and len(raw_fmts) > 0:
            fmts = [str(f).strip().lower() for f in raw_fmts]
        else:
            raise ValueError("'formats' must be a non-empty list of format names")

        d_last = arr.shape[-1]
        used_had_block = hadamard_block_size if hadamard_block_size is not None else _largest_pow2_divisor(d_last)
        if used_had_block < 2:
            raise ValueError(
                f"compare_hadamard requires last dimension ({d_last}) to have power-of-2 divisor >= 2"
            )

        # Independently verify FWHT orthogonality on this exact tensor
        signs = None
        if use_random_signs:
            rng = np.random.default_rng(seed + 104729)
            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=used_had_block)
        y_rot = _apply_block_hadamard(arr, used_had_block, signs=signs, inverse=False)
        x_inv = _apply_block_hadamard(y_rot, used_had_block, signs=signs, inverse=True)
        rt_l2 = float(np.linalg.norm(x_inv - arr))
        energy_err = abs(float(np.linalg.norm(y_rot)) - float(np.linalg.norm(arr)))
        rms_in = float(np.sqrt(np.mean(arr * arr)))
        rms_rot = float(np.sqrt(np.mean(y_rot * y_rot)))
        crest_before = float(np.max(np.abs(arr)) / rms_in) if rms_in > 0.0 else 0.0
        crest_after = float(np.max(np.abs(y_rot)) / rms_rot) if rms_rot > 0.0 else 0.0

        comparisons: dict[str, Any] = {}
        for f in fmts:
            base = _run_single_format(
                arr,
                f,
                use_hadamard=False,
                hadamard_block_size=None,
                use_random_signs=False,
                seed=seed,
                mxfp4_scale_mode=mxfp4_scale_mode,
                return_reconstructed=return_reconstructed,
            )
            rot = _run_single_format(
                arr,
                f,
                use_hadamard=True,
                hadamard_block_size=used_had_block,
                use_random_signs=use_random_signs,
                seed=seed,
                mxfp4_scale_mode=mxfp4_scale_mode,
                return_reconstructed=return_reconstructed,
            )
            sqnr_gain = None
            if base["sqnr_db"] is not None and rot["sqnr_db"] is not None:
                sqnr_gain = rot["sqnr_db"] - base["sqnr_db"]
            mse_ratio = None
            if base["mse"] is not None and rot["mse"] is not None and rot["mse"] > 0.0:
                mse_ratio = base["mse"] / rot["mse"]

            comparisons[f] = {
                "unrotated": base,
                "hadamard_rotated": rot,
                "sqnr_gain_db": sqnr_gain,
                "mse_reduction_factor": mse_ratio,
                "hadamard_improves_sqnr": bool(sqnr_gain is not None and sqnr_gain > 0.0),
            }

        return {
            "ok": True,
            "mode": "bit_exact_quant_and_hadamard",
            "op": "compare_hadamard",
            "source": source,
            "shape": list(arr.shape),
            "num_elements": int(arr.size),
            "hadamard_block_size": used_had_block,
            "use_random_signs": use_random_signs,
            "fwht_certificate": {
                "roundtrip_l2_err": rt_l2,
                "energy_preservation_abs_err": energy_err,
                "orthogonal_verified": (rt_l2 < 1e-12) and (energy_err < 1e-12),
                "crest_factor_before": crest_before,
                "crest_factor_after": crest_after,
            },
            "comparisons": comparisons,
        }

    return {
        "ok": False,
        "error": (
            f"Unknown bit_exact_quant_and_hadamard op '{op}'; "
            "expected 'quantize', 'compare_hadamard', 'fwht_verify', or 'fp16_vs_bf16'"
        ),
    }


# ===========================================================================
# MODE 3: Exact CUDA SM Occupancy Calculator (sm_70 / sm_80 / sm_89 / sm_90)
# ===========================================================================
def _resolve_sm_spec(arch_raw: Any) -> dict[str, Any]:
    key = str(arch_raw or "sm_70").strip().lower()
    key = _SM_ARCH_ALIASES.get(key, key)
    if key not in CUDA_SM_SPECS:
        raise ValueError(
            f"Unknown CUDA SM architecture '{arch_raw}'; expected one of: "
            + ", ".join(sorted(CUDA_SM_SPECS.keys()))
        )
    return dict(CUDA_SM_SPECS[key])


def calculate_cuda_occupancy(
    *,
    arch: str = "sm_70",
    block_size: int = 256,
    regs_per_thread: int = 32,
    shared_mem_per_block_bytes: int = 0,
    smem_per_sm_bytes: int | None = None,
    num_sms: int | None = None,
) -> dict[str, Any]:
    """Exact NVIDIA `cuda_occupancy.h` SM occupancy calculation for sm_70/80/89/90."""
    spec = _resolve_sm_spec(arch)

    warp_size = int(spec["warp_size"])
    max_warps_per_sm = int(spec["max_warps_per_sm"])
    max_blocks_per_sm = int(spec["max_blocks_per_sm"])
    max_threads_per_block = int(spec["max_threads_per_block"])
    regs_per_sm = int(spec["regs_per_sm"])
    max_regs_per_block = int(spec["max_regs_per_block"])
    max_regs_per_thread = int(spec["max_regs_per_thread"])
    reg_alloc_unit = int(spec["reg_alloc_unit_size"])
    warp_alloc_gran = int(spec["warp_alloc_granularity"])
    smem_alloc_unit = int(spec["smem_alloc_unit_bytes"])
    max_smem_per_sm = int(spec["max_smem_per_sm_bytes"])
    max_smem_per_block = int(spec["max_smem_per_block_bytes"])
    eff_num_sms = int(spec["default_num_sms"]) if num_sms is None else int(num_sms)

    if block_size < 1 or block_size > max_threads_per_block:
        raise ValueError(f"block_size must be in [1, {max_threads_per_block}], got {block_size}")
    if regs_per_thread < 0 or regs_per_thread > max_regs_per_thread:
        raise ValueError(f"regs_per_thread must be in [0, {max_regs_per_thread}], got {regs_per_thread}")
    if shared_mem_per_block_bytes < 0:
        raise ValueError(f"shared_mem_per_block_bytes must be >= 0, got {shared_mem_per_block_bytes}")
    if eff_num_sms < 1:
        raise ValueError(f"num_sms must be >= 1, got {eff_num_sms}")

    eff_smem_per_sm = max_smem_per_sm if smem_per_sm_bytes is None else int(smem_per_sm_bytes)
    if eff_smem_per_sm < 0 or eff_smem_per_sm > max_smem_per_sm:
        raise ValueError(
            f"smem_per_sm_bytes ({eff_smem_per_sm}) must be in [0, {max_smem_per_sm}] for {spec['arch']}"
        )

    # 1. Warps per block & warp-limited active blocks
    warps_per_block = (block_size + warp_size - 1) // warp_size
    blocks_by_warps = max_warps_per_sm // warps_per_block

    # 2. Max blocks per SM hardware cap
    blocks_by_max_blocks = max_blocks_per_sm

    # 3. Exact warp-granularity, 4-subpartition register allocation limit (cuda_occupancy.h)
    if regs_per_thread == 0:
        regs_per_warp = 0
        regs_per_block = 0
        max_warps_by_regs = max_warps_per_sm
        blocks_by_regs = max_blocks_per_sm
    else:
        regs_per_warp = _ceil_to_multiple(regs_per_thread * warp_size, reg_alloc_unit)
        regs_per_block = regs_per_warp * warps_per_block
        if regs_per_block > max_regs_per_block:
            max_warps_by_regs = 0
            blocks_by_regs = 0
        else:
            regs_per_subpartition = regs_per_sm // warp_alloc_gran
            max_warps_per_subpartition = regs_per_subpartition // regs_per_warp
            max_warps_by_regs = max_warps_per_subpartition * warp_alloc_gran
            blocks_by_regs = max_warps_by_regs // warps_per_block

    # 4. Shared memory limit (with architecture-specific allocation unit granularity)
    smem_allocated_per_block = _ceil_to_multiple(shared_mem_per_block_bytes, smem_alloc_unit)
    if smem_allocated_per_block == 0:
        blocks_by_smem = max_blocks_per_sm
    elif smem_allocated_per_block > max_smem_per_block or smem_allocated_per_block > eff_smem_per_sm:
        blocks_by_smem = 0
    else:
        blocks_by_smem = eff_smem_per_sm // smem_allocated_per_block

    # 5. Active blocks, warps, threads, and achieved occupancy
    active_blocks_per_sm = min(blocks_by_warps, blocks_by_max_blocks, blocks_by_regs, blocks_by_smem)
    active_warps_per_sm = active_blocks_per_sm * warps_per_block
    active_threads_per_sm = active_blocks_per_sm * block_size
    occupancy_ratio = float(active_warps_per_sm) / float(max_warps_per_sm)
    occupancy_pct = 100.0 * occupancy_ratio

    # 6. Identify exact limiting resource(s) cleanly without falsely blaming non-bottleneck regs/smem
    limiting_resources: list[str] = []
    reg_strictly_constraining = (
        regs_per_thread > 0
        and blocks_by_regs == active_blocks_per_sm
        and (max_warps_by_regs < max_warps_per_sm or blocks_by_regs < blocks_by_warps)
    )
    smem_strictly_constraining = (
        smem_allocated_per_block > 0
        and blocks_by_smem == active_blocks_per_sm
        and (blocks_by_smem < blocks_by_warps or active_blocks_per_sm == 0)
    )
    blocks_cap_constraining = (
        blocks_by_max_blocks == active_blocks_per_sm and blocks_by_max_blocks < blocks_by_warps
    )

    if reg_strictly_constraining:
        limiting_resources.append("registers")
    if smem_strictly_constraining:
        limiting_resources.append("shared_memory")
    if blocks_cap_constraining:
        limiting_resources.append("blocks_per_sm")
    if blocks_by_warps == active_blocks_per_sm and (not limiting_resources or active_warps_per_sm == max_warps_per_sm):
        limiting_resources.append("warps")

    if not limiting_resources:
        limiting_resources.append("warps")

    # Primary limiting resource: if 100% warp occupancy is reached, warps are saturated;
    # otherwise prioritize registers / shared_memory / blocks_per_sm / warps.
    if active_warps_per_sm == max_warps_per_sm:
        primary_limiter = "warps"
    else:
        primary_limiter = limiting_resources[0]

    # 7. Exact register cliff diagnostics (--maxrregcount guidance)
    max_regs_same_occupancy: int | None = None
    target_regs_next_block: int | None = None
    if regs_per_thread > 0 and active_blocks_per_sm > 0:
        # Largest regs_per_thread that still achieves >= active_blocks_per_sm (from register cap)
        needed_warps = active_blocks_per_sm * warps_per_block
        needed_warps_per_subp = (needed_warps + warp_alloc_gran - 1) // warp_alloc_gran
        if needed_warps_per_subp > 0:
            max_regs_per_warp_allowed = ((regs_per_sm // warp_alloc_gran) // needed_warps_per_subp)
            max_regs_per_warp_allowed = (max_regs_per_warp_allowed // reg_alloc_unit) * reg_alloc_unit
            max_regs_same_occupancy = min(max_regs_per_thread, max_regs_per_warp_allowed // warp_size)

        if reg_strictly_constraining and active_blocks_per_sm < min(blocks_by_warps, blocks_by_max_blocks, blocks_by_smem):
            next_warps = (active_blocks_per_sm + 1) * warps_per_block
            next_warps_per_subp = (next_warps + warp_alloc_gran - 1) // warp_alloc_gran
            if next_warps_per_subp > 0:
                max_rpw_next = ((regs_per_sm // warp_alloc_gran) // next_warps_per_subp)
                max_rpw_next = (max_rpw_next // reg_alloc_unit) * reg_alloc_unit
                cand = min(max_regs_per_thread, max_rpw_next // warp_size)
                if cand >= 1:
                    target_regs_next_block = cand

    return {
        "arch": spec["arch"],
        "arch_name": spec["arch_name"],
        "reference_gpu": spec["reference_gpu"],
        "num_sms": eff_num_sms,
        "bf16_native": spec["bf16_native"],
        "launch_config": {
            "block_size": block_size,
            "warps_per_block": warps_per_block,
            "regs_per_thread": regs_per_thread,
            "regs_per_warp_allocated": regs_per_warp,
            "regs_per_block_allocated": regs_per_block,
            "shared_mem_per_block_requested_bytes": shared_mem_per_block_bytes,
            "shared_mem_per_block_allocated_bytes": smem_allocated_per_block,
            "smem_per_sm_configured_bytes": eff_smem_per_sm,
        },
        "sm_limits": {
            "max_warps_per_sm": max_warps_per_sm,
            "max_threads_per_sm": int(spec["max_threads_per_sm"]),
            "max_blocks_per_sm": max_blocks_per_sm,
            "regs_per_sm": regs_per_sm,
            "reg_alloc_unit_size": reg_alloc_unit,
            "warp_alloc_granularity": warp_alloc_gran,
            "smem_alloc_unit_bytes": smem_alloc_unit,
            "max_smem_per_sm_bytes": max_smem_per_sm,
            "max_smem_per_block_bytes": max_smem_per_block,
            "smem_carveout_options_kb": list(spec["smem_carveout_options_kb"]),
        },
        "block_caps_per_sm": {
            "warps": blocks_by_warps,
            "blocks_per_sm": blocks_by_max_blocks,
            "registers": blocks_by_regs,
            "shared_memory": blocks_by_smem,
        },
        "launchable": active_blocks_per_sm > 0,
        "active_blocks_per_sm": active_blocks_per_sm,
        "active_warps_per_sm": active_warps_per_sm,
        "active_threads_per_sm": active_threads_per_sm,
        "occupancy_ratio": occupancy_ratio,
        "occupancy_pct": occupancy_pct,
        "limiting_resource": primary_limiter,
        "limiting_resources": limiting_resources,
        "device_totals": {
            "active_blocks_device": active_blocks_per_sm * eff_num_sms,
            "active_warps_device": active_warps_per_sm * eff_num_sms,
            "active_threads_device": active_threads_per_sm * eff_num_sms,
            "max_warps_device": max_warps_per_sm * eff_num_sms,
        },
        "register_cliff_analysis": {
            "max_warps_per_sm_by_registers": max_warps_by_regs,
            "max_regs_per_thread_for_current_occupancy": max_regs_same_occupancy,
            "target_regs_per_thread_for_next_block": target_regs_next_block,
        },
    }


def solve_cuda_sm_occupancy(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3: Exact CUDA SM Occupancy Calculator & Block-Size Sweep Optimizer."""
    op = str(params.get("op", "occupancy")).strip().lower()
    arch = str(params.get("arch", params.get("sm", params.get("sm_version", "sm_70")))).strip()

    regs_raw = params.get("regs_per_thread", params.get("regs", params.get("registers_per_thread", 32)))
    regs_per_thread = _as_strict_int(regs_raw, "regs_per_thread", min_val=0, max_val=255)

    # Support explicit shared_mem_per_block_bytes OR static + dynamic aliases
    if any(k in params for k in ("shared_mem_per_block_bytes", "smem_bytes", "smem", "shared_memory_bytes", "smem_per_block")):
        smem_raw = (
            params.get("shared_mem_per_block_bytes")
            if params.get("shared_mem_per_block_bytes") is not None
            else params.get("smem_bytes")
            if params.get("smem_bytes") is not None
            else params.get("smem")
            if params.get("smem") is not None
            else params.get("shared_memory_bytes")
            if params.get("shared_memory_bytes") is not None
            else params.get("smem_per_block")
        )
        smem_block_bytes = _as_strict_int(smem_raw, "shared_mem_per_block_bytes", min_val=0)
    else:
        static_smem = _as_strict_int(params.get("static_smem_bytes", 0), "static_smem_bytes", min_val=0)
        dyn_smem = _as_strict_int(params.get("dynamic_smem_bytes", 0), "dynamic_smem_bytes", min_val=0)
        smem_block_bytes = static_smem + dyn_smem

    smem_per_sm_bytes: int | None = None
    if params.get("smem_per_sm_bytes") is not None:
        smem_per_sm_bytes = _as_strict_int(params["smem_per_sm_bytes"], "smem_per_sm_bytes", min_val=0)
    elif params.get("smem_carveout_kb") is not None:
        smem_per_sm_bytes = _as_strict_int(params["smem_carveout_kb"], "smem_carveout_kb", min_val=0) * 1024

    num_sms: int | None = None
    if params.get("num_sms") is not None:
        num_sms = _as_strict_int(params["num_sms"], "num_sms", min_val=1, max_val=4096)

    if op in ("occupancy", "single", "calculate"):
        block_size = _as_strict_int(params.get("block_size", params.get("threads_per_block", 256)), "block_size", min_val=1, max_val=1024)
        res = calculate_cuda_occupancy(
            arch=arch,
            block_size=block_size,
            regs_per_thread=regs_per_thread,
            shared_mem_per_block_bytes=smem_block_bytes,
            smem_per_sm_bytes=smem_per_sm_bytes,
            num_sms=num_sms,
        )
        return {
            "ok": True,
            "mode": "cuda_sm_occupancy",
            "op": "occupancy",
            **res,
        }

    if op in ("sweep", "optimize_block_size", "block_size_sweep"):
        raw_bs = params.get("block_sizes", [32, 64, 96, 128, 160, 192, 256, 320, 384, 512, 768, 1024])
        if not isinstance(raw_bs, (list, tuple)) or len(raw_bs) == 0:
            raise ValueError("'block_sizes' must be a non-empty list of integers")
        if len(raw_bs) > _MAX_SWEEP_BLOCK_SIZES:
            raise ValueError(f"'block_sizes' length ({len(raw_bs)}) exceeds cap ({_MAX_SWEEP_BLOCK_SIZES})")
        block_sizes = [_as_strict_int(b, "block_sizes[]", min_val=1, max_val=1024) for b in raw_bs]

        entries: list[dict[str, Any]] = []
        for bs in block_sizes:
            r = calculate_cuda_occupancy(
                arch=arch,
                block_size=bs,
                regs_per_thread=regs_per_thread,
                shared_mem_per_block_bytes=smem_block_bytes,
                smem_per_sm_bytes=smem_per_sm_bytes,
                num_sms=num_sms,
            )
            entries.append(
                {
                    "block_size": bs,
                    "active_blocks_per_sm": r["active_blocks_per_sm"],
                    "active_warps_per_sm": r["active_warps_per_sm"],
                    "occupancy_pct": r["occupancy_pct"],
                    "limiting_resource": r["limiting_resource"],
                    "launchable": r["launchable"],
                }
            )
        best = max(entries, key=lambda e: (e["occupancy_pct"], e["active_warps_per_sm"], -e["block_size"]))
        return {
            "ok": True,
            "mode": "cuda_sm_occupancy",
            "op": "sweep",
            "arch": _resolve_sm_spec(arch)["arch"],
            "regs_per_thread": regs_per_thread,
            "shared_mem_per_block_bytes": smem_block_bytes,
            "best_block_size": best["block_size"],
            "best_occupancy_pct": best["occupancy_pct"],
            "best_active_blocks_per_sm": best["active_blocks_per_sm"],
            "best_active_warps_per_sm": best["active_warps_per_sm"],
            "sweep_results": entries,
        }

    return {
        "ok": False,
        "error": f"Unknown cuda_sm_occupancy op '{op}'; expected 'occupancy' or 'sweep'",
    }


# ===========================================================================
# Unified Tool Dispatchers
# ===========================================================================
def tool_gpu_roofline_quant_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").strip().lower()
        if m == "llm_roofline_and_vram":
            return _to_json_safe(solve_llm_roofline_and_vram(params))
        if m == "bit_exact_quant_and_hadamard":
            return _to_json_safe(solve_bit_exact_quant_and_hadamard(params))
        if m == "cuda_sm_occupancy":
            return _to_json_safe(solve_cuda_sm_occupancy(params))
        return {
            "ok": False,
            "error": (
                f"Unknown gpu_roofline_quant_oracle mode '{mode}'; expected one of: "
                "llm_roofline_and_vram, bit_exact_quant_and_hadamard, cuda_sm_occupancy"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_gpu_roofline_quant_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_gpu_roofline_quant_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


__all__ = [
    "GPU_ROOFLINE_QUANT_TOOL_SCHEMA",
    "HARDWARE_SPECS",
    "MODEL_PRESETS",
    "QUANT_BITS_PER_PARAM",
    "CUDA_SM_SPECS",
    "tool_gpu_roofline_quant_oracle",
    "run_gpu_roofline_quant_oracle",
    "solve_llm_roofline_and_vram",
    "solve_bit_exact_quant_and_hadamard",
    "solve_cuda_sm_occupancy",
    "fwht",
    "ifwht",
    "quantize_dequantize_q8_0",
    "quantize_dequantize_q4_0",
    "quantize_dequantize_mxfp4",
    "round_fp16_exact",
    "round_bf16_exact",
    "compute_error_metrics",
    "calculate_cuda_occupancy",
]
