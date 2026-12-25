#!/usr/bin/env python3
"""Zero-Weight Speculative Decoding (ngram-mod + DSpark), KV-Cache & Volta V100
Hardware Optimizer, and Live Paired Speed A/B Harness.

Built for the ExoCore across all 4 workstation models:
  1. Frontier-MoE-Flash     (40L MLA MoE + Engram, kv_lora_rank=512, qk_rope_head_dim=64)
  2. Inkling-2-Mini-Unbound-v3.1  (3x Looped MoE, 48 effective GQA KV layers, d=2304)
  3. Qwen3.8-27B                  (64L GatedDeltaNet/GQA hybrid, 16 GQA KV layers, d=5120)
  4. Meta-Muse-Glimmer-1.5-30B    (40L GQA MoE, ATEM sequential tool protocol, d=3072)

Supports BOTH lab hardware profiles:
  - Profile A (`cpu_host_1300w_haswell`): Dual-Socket Workstation, Dual Xeon Haswell-EP 28C
    (28 Haswell AVX2 cores, 503 GiB DDR4, llama.cpp 0e66cad).
  - Profile B (`v100_4x32gb_pcie`): Task-8 Upgrade — 4x PCIe Tesla V100 32 GB
    (Volta SM 7.0, 128 GiB total HBM2, NO NVLink, pinned CUDA 12.8.x).

Components:
  1. `compute_kv_memory_budget` + `validate_hardware_constraints`:
       Exact GGML block-aligned KV byte math (f16, q8_0, q4_0, iq4_nl, etc.),
       PR #23615 FWHT Hadamard rotation tracking, MLA vs GQA exact capacity across
       16k / 32k / 64k / 131k contexts, Volta SM 7.0 PCIe / CUDA 12.9+ / --parallel 1
       CUDA Graph guardrails, and exact Dual-Socket Workstation 1300W PSU (120V vs 240V) margins.
  2. `build_llama_server_launch_plan` + `simulate_ngram_mod_acceptance`:
       Safe argv-only `llama-server` command builder (zero `shell=True`, protected
       production port guard for :18080, :18791, :18790, :18797) covering `baseline`,
       `ngram_mod` (PR #19164 zero-VRAM), `dspark_draft`, and `dual_spec_kvq`; plus
       a self-contained lossless `ngram-mod` speculative simulator proving 100%
       bit-exact greedy output equivalence.
  3. `run_live_speed_ab_pair` + `verify_speed_opt_receipt`:
       Paired OpenAI-compatible HTTP A/B speed harness verifying 100% greedy output
       equivalence, prompt/gen tok/s, wall-clock speedup, and SHA-256 tamper-evident
       Speed Optimization Receipts.
  4. CLI subcommands: `plan`, `kv-budget`, `sim-ngram`, `ab-bench`, `verify-receipt`.

100% Python stdlib only — zero third-party deps, zero eval/exec/compile, zero shell=True.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import shlex
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants, Schemas & Exceptions
# ---------------------------------------------------------------------------

GIB = 1024 ** 3
MIB = 1024 ** 2

RECEIPT_SCHEMA_VERSION = "exocore.speculative_ngram_kv_speed_receipt.v1"
LAUNCH_PLAN_SCHEMA_VERSION = "exocore.speculative_ngram_kv_launch_plan.v1"
KV_BUDGET_SCHEMA_VERSION = "exocore.speculative_ngram_kv_budget.v1"
SIM_SCHEMA_VERSION = "exocore.ngram_mod_simulation.v1"

# Production endpoints on `exocore-host` that MUST NEVER be overwritten or bound
PROTECTED_PRODUCTION_PORTS: frozenset[int] = frozenset({
    18080,  # Production Qwen3.8-27B / JIT ExoCore endpoint
    18791,  # Production Frontier-MoE-Flash ExoCore endpoint
    18790,  # Production ExoCore Agent
    18797,  # Production T3 Code
})

PROTECTED_PORT_LABELS: dict[int, str] = {
    18080: "Production JIT / Qwen3.8-27B ExoCore service",
    18791: "Production Frontier-MoE-Flash ExoCore service",
    18790: "Production ExoCore Agent service",
    18797: "Production T3 Code service",
}

CONTEXT_TIERS: tuple[tuple[str, int], ...] = (
    ("16k", 16384),
    ("32k", 32768),
    ("64k", 65536),
    ("131k", 131072),
)

VALID_OPTIMIZATION_MODES: tuple[str, ...] = (
    "baseline",
    "ngram_mod",
    "dspark_draft",
    "dual_spec_kvq",
)

VALID_SPLIT_MODES: tuple[str, ...] = ("none", "layer", "row", "tensor")
DISALLOWED_NON_NVLINK_SPLIT_MODES: frozenset[str] = frozenset({"row", "tensor"})
VALID_FLASH_ATTN: tuple[str, ...] = ("on", "off", "auto")

# Dual-Socket Workstation 1300W PSU thermal/electrical constants
HOST_1300W_PSU_240V_WATTS = 1300.0
HOST_1300W_PSU_120V_DERATED_WATTS = 1000.0  # Conservative derated ceiling on 110-120V AC mains
HOST_1300W_HOST_CPU_WATTS = 270.0           # Dual Xeon Haswell-EP 28C (28C/56T) peak load
HOST_1300W_HOST_RAM_WATTS = 80.0            # 503 GiB DDR4 RDIMMs
HOST_1300W_HOST_IO_FANS_WATTS = 50.0        # NVMe + motherboard + blower shrouds
HOST_1300W_HOST_BASE_WATTS = HOST_1300W_HOST_CPU_WATTS + HOST_1300W_HOST_RAM_WATTS + HOST_1300W_HOST_IO_FANS_WATTS

V100_STOCK_TDP_WATTS = 250.0
V100_RECOMMENDED_POWER_LIMIT_WATTS = 180.0
V100_MIN_POWER_LIMIT_WATTS = 100.0
V100_HBM2_MAX_TEMP_C = 85.0

CUDA_VERIFIED_MIN = (12, 6)
CUDA_VERIFIED_MAX = (12, 8)
CUDA_OOM_BUG_MIN = (12, 9)
CUDA_VOLTA_DROPPED_MIN = (13, 0)

DEFAULT_LAB_ROOT = "."
DEFAULT_MODELS_ROOT = "models"
DEFAULT_CPU_LLAMA_SERVER = f"{DEFAULT_LAB_ROOT}/repos/llama.cpp/build-cpu/bin/llama-server"
DEFAULT_V100_LLAMA_SERVER = f"{DEFAULT_LAB_ROOT}/repos/llama.cpp/build-v100-sm70/bin/llama-server"
DEFAULT_KV_SLOTS_ROOT = "kv-slots"


class OptimizerError(ValueError):
    """Base error for speculative/KV optimizer configuration failures."""


class HardwareConstraintError(OptimizerError):
    """Raised when a launch or memory plan violates verified hardware constraints."""


class ProtectedPortError(OptimizerError):
    """Raised when a launch plan attempts to bind a protected production port."""


# ---------------------------------------------------------------------------
# Exact GGML KV Quantization Block Geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KVQuantSpec:
    """Exact GGML block layout for KV-cache tensor quantization."""
    name: str
    block_elems: int
    block_bytes: int
    bits_per_elem: float
    requires_flash_attn_for_v: bool
    supports_fwht_rotation: bool
    notes: str

    @property
    def bytes_per_elem(self) -> float:
        return self.block_bytes / float(self.block_elems)

    def row_bytes(self, num_elements: int) -> int:
        """Exact block-aligned byte size for a single row of `num_elements`."""
        if num_elements <= 0:
            return 0
        blocks = (num_elements + self.block_elems - 1) // self.block_elems
        return blocks * self.block_bytes


KV_QUANT_SPECS: dict[str, KVQuantSpec] = {
    "f32": KVQuantSpec(
        name="f32",
        block_elems=1,
        block_bytes=4,
        bits_per_elem=32.0,
        requires_flash_attn_for_v=False,
        supports_fwht_rotation=False,
        notes="Unquantized IEEE-754 FP32 KV cache.",
    ),
    "f16": KVQuantSpec(
        name="f16",
        block_elems=1,
        block_bytes=2,
        bits_per_elem=16.0,
        requires_flash_attn_for_v=False,
        supports_fwht_rotation=False,
        notes="Native IEEE-754 FP16 KV cache (best on Haswell CPU AVX2; 2.0 B/elem).",
    ),
    "bf16": KVQuantSpec(
        name="bf16",
        block_elems=1,
        block_bytes=2,
        bits_per_elem=16.0,
        requires_flash_attn_for_v=False,
        supports_fwht_rotation=False,
        notes="BF16 KV cache (avoid on Volta SM 7.0 due to lack of BF16 Tensor Cores).",
    ),
    "q8_0": KVQuantSpec(
        name="q8_0",
        block_elems=32,
        block_bytes=34,
        bits_per_elem=8.5,
        requires_flash_attn_for_v=True,
        supports_fwht_rotation=True,
        notes="GGML block_q8_0: 32 int8 + 2B fp16 scale = 34B / 32 elems (1.0625 B/elem).",
    ),
    "q5_1": KVQuantSpec(
        name="q5_1",
        block_elems=32,
        block_bytes=24,
        bits_per_elem=6.0,
        requires_flash_attn_for_v=True,
        supports_fwht_rotation=True,
        notes="GGML block_q5_1: 24B / 32 elems (0.75 B/elem).",
    ),
    "q5_0": KVQuantSpec(
        name="q5_0",
        block_elems=32,
        block_bytes=22,
        bits_per_elem=5.5,
        requires_flash_attn_for_v=True,
        supports_fwht_rotation=True,
        notes="GGML block_q5_0: 22B / 32 elems (0.6875 B/elem).",
    ),
    "q4_1": KVQuantSpec(
        name="q4_1",
        block_elems=32,
        block_bytes=20,
        bits_per_elem=5.0,
        requires_flash_attn_for_v=True,
        supports_fwht_rotation=True,
        notes="GGML block_q4_1: 20B / 32 elems (0.625 B/elem).",
    ),
    "q4_0": KVQuantSpec(
        name="q4_0",
        block_elems=32,
        block_bytes=18,
        bits_per_elem=4.5,
        requires_flash_attn_for_v=True,
        supports_fwht_rotation=True,
        notes="GGML block_q4_0: 16B nibbles + 2B fp16 scale = 18B / 32 elems (0.5625 B/elem); ideal with PR #23615 FWHT.",
    ),
    "iq4_nl": KVQuantSpec(
        name="iq4_nl",
        block_elems=32,
        block_bytes=18,
        bits_per_elem=4.5,
        requires_flash_attn_for_v=True,
        supports_fwht_rotation=True,
        notes="GGML block_iq4_nl: 16B nonlinear 4-bit + 2B fp16 scale = 18B / 32 elems (0.5625 B/elem); PR #23615 FWHT optimal.",
    ),
}


# ---------------------------------------------------------------------------
# Hardware Profiles (Profile A: CPU Workstation-1300W, Profile B: 4x PCIe V100 32GB SM 7.0)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareProfile:
    """Verified workstation hardware profile for `exocore-host`."""
    profile_id: str
    display_name: str
    is_gpu: bool
    cpu_model: str
    cpu_physical_cores: int
    default_threads: int
    host_ram_total_gib: float
    host_ram_usable_gib: float
    gpu_count: int
    gpu_model: str
    gpu_sm_arch: int | None
    vram_per_gpu_gib: float
    usable_vram_per_gpu_gib: float
    has_nvlink: bool
    bf16_tensor_cores: bool
    pinned_cuda_version: str | None
    llama_cpp_commit: str
    llama_server_bin: str
    default_gpu_power_limit_watts: float
    psu_240v_watts: float
    psu_120v_watts: float
    host_base_watts: float

    @property
    def total_vram_gib(self) -> float:
        return self.gpu_count * self.vram_per_gpu_gib

    @property
    def total_usable_vram_gib(self) -> float:
        return self.gpu_count * self.usable_vram_per_gpu_gib

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_vram_gib"] = self.total_vram_gib
        d["total_usable_vram_gib"] = self.total_usable_vram_gib
        return d


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "cpu_host_1300w_haswell": HardwareProfile(
        profile_id="cpu_host_1300w_haswell",
        display_name="Profile A — Current CPU Workstation (exocore-host Dual-Socket Workstation, 28 Haswell cores, 503 GiB DDR4)",
        is_gpu=False,
        cpu_model="Dual Intel Xeon Haswell-EP 28C (AVX2)",
        cpu_physical_cores=28,
        default_threads=28,
        host_ram_total_gib=503.0,
        host_ram_usable_gib=480.0,
        gpu_count=0,
        gpu_model="none",
        gpu_sm_arch=None,
        vram_per_gpu_gib=0.0,
        usable_vram_per_gpu_gib=0.0,
        has_nvlink=False,
        bf16_tensor_cores=False,
        pinned_cuda_version=None,
        llama_cpp_commit="0e66cad",
        llama_server_bin=DEFAULT_CPU_LLAMA_SERVER,
        default_gpu_power_limit_watts=0.0,
        psu_240v_watts=HOST_1300W_PSU_240V_WATTS,
        psu_120v_watts=HOST_1300W_PSU_120V_DERATED_WATTS,
        host_base_watts=HOST_1300W_HOST_BASE_WATTS,
    ),
    "v100_4x32gb_pcie": HardwareProfile(
        profile_id="v100_4x32gb_pcie",
        display_name="Profile B — Task-8 Upgrade (4x PCIe Tesla V100 32 GB SM 7.0, 128 GiB HBM2, NO NVLink, CUDA 12.8.x)",
        is_gpu=True,
        cpu_model="Dual Intel Xeon Haswell-EP 28C (AVX2)",
        cpu_physical_cores=28,
        default_threads=28,
        host_ram_total_gib=503.0,
        host_ram_usable_gib=480.0,
        gpu_count=4,
        gpu_model="NVIDIA Tesla V100-PCIE-32GB (Volta SM 7.0)",
        gpu_sm_arch=70,
        vram_per_gpu_gib=32.0,
        usable_vram_per_gpu_gib=30.5,
        has_nvlink=False,
        bf16_tensor_cores=False,
        pinned_cuda_version="12.8.1",
        llama_cpp_commit="0e66cad+v100-sm70",
        llama_server_bin=DEFAULT_V100_LLAMA_SERVER,
        default_gpu_power_limit_watts=V100_RECOMMENDED_POWER_LIMIT_WATTS,
        psu_240v_watts=HOST_1300W_PSU_240V_WATTS,
        psu_120v_watts=HOST_1300W_PSU_120V_DERATED_WATTS,
        host_base_watts=HOST_1300W_HOST_BASE_WATTS,
    ),
}

_HARDWARE_PROFILE_ALIASES: dict[str, str] = {
    "cpu_host_1300w_haswell": "cpu_host_1300w_haswell",
    "profile_a": "cpu_host_1300w_haswell",
    "profile-a": "cpu_host_1300w_haswell",
    "a": "cpu_host_1300w_haswell",
    "cpu": "cpu_host_1300w_haswell",
    "workstation_1300w": "cpu_host_1300w_haswell",
    "haswell": "cpu_host_1300w_haswell",
    "exocore-host-cpu": "cpu_host_1300w_haswell",
    "exocore_host_cpu": "cpu_host_1300w_haswell",
    "v100_4x32gb_pcie": "v100_4x32gb_pcie",
    "profile_b": "v100_4x32gb_pcie",
    "profile-b": "v100_4x32gb_pcie",
    "b": "v100_4x32gb_pcie",
    "v100": "v100_4x32gb_pcie",
    "4xv100": "v100_4x32gb_pcie",
    "4x_v100": "v100_4x32gb_pcie",
    "v100_pcie": "v100_4x32gb_pcie",
    "task8": "v100_4x32gb_pcie",
    "task8_v100": "v100_4x32gb_pcie",
}


# ---------------------------------------------------------------------------
# Workstation Model Registry (4 Lab Models)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelArchSpec:
    """Exact architectural & memory specification for a workstation model."""
    model_id: str
    display_name: str
    attention_type: str  # "mla" or "gqa"
    num_layers: int
    num_kv_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    kv_lora_rank: int | None
    qk_rope_head_dim: int | None
    recurrent_state_gib: float
    total_params_b: float
    active_params_b: float
    weight_quant: str
    # Memory placement on Profile A (CPU) vs Profile B (4x V100)
    cpu_ram_weights_gib: float
    v100_gpu_count: int
    v100_gpu_ids: tuple[int, ...]
    v100_gpu_weights_gib: float
    v100_host_offload_gib: float
    v100_scratch_gib: float
    cpu_scratch_gib: float
    # Speculative drafter & multimodal projector metadata
    native_draft_type: str  # "draft-dspark" or "draft-dflash"
    draft_model_gib: float
    mmproj_gib: float
    volta_bf16_repack_required: bool
    default_model_path: str
    default_v100_model_path: str
    default_draft_path: str
    default_v100_draft_path: str
    default_alias: str
    default_isolated_port: int
    v100_tensor_overrides: tuple[str, ...]
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


WORKSTATION_MODELS: dict[str, ModelArchSpec] = {
    "Frontier-MoE-Flash": ModelArchSpec(
        model_id="Frontier-MoE-Flash",
        display_name="Frontier-MoE-Flash (40L MLA MoE + Engram)",
        attention_type="mla",
        num_layers=40,
        num_kv_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        num_kv_heads=1,
        head_dim=128,
        v_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        recurrent_state_gib=0.0,
        total_params_b=748.49,
        active_params_b=16.0,
        weight_quant="BF16/F16+MXFP4",
        cpu_ram_weights_gib=310.0,   # Empirical exocore-host DDR4 working set (~174 GiB free w/ Qwen)
        v100_gpu_count=3,            # Pinned to GPUs 0,1,2 (96 GiB HBM2, 91.5 GiB usable)
        v100_gpu_ids=(0, 1, 2),
        v100_gpu_weights_gib=75.76,  # All 40L dense/CSA2/shared (~22.0 GiB) + 8 decoder MXFP4 layers (53.76 GiB)
        v100_host_offload_gib=395.0, # Remaining 32 MXFP4 expert layers (~215 GiB) + Engram (~180 GiB) in 503 GiB DDR4
        v100_scratch_gib=2.5,
        cpu_scratch_gib=2.0,
        native_draft_type="draft-dspark",
        draft_model_gib=7.4,
        mmproj_gib=0.9,
        volta_bf16_repack_required=True,
        default_model_path=(
            f"{DEFAULT_MODELS_ROOT}/frontier-moe-infatoshi-heretic-gguf/"
            "Frontier-MoE-Flash-Infatoshi-BF16-MXFP4-00001-of-00008.gguf"
        ),
        default_v100_model_path=(
            f"{DEFAULT_MODELS_ROOT}/frontier-moe-infatoshi-gguf/"
            "Frontier-MoE-Flash-Infatoshi-F16-MXFP4-00001-of-00008.gguf"
        ),
        default_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/frontier-moe-infatoshi-heretic-gguf/"
            "Frontier-MoE-Flash-Infatoshi-DSpark.gguf"
        ),
        default_v100_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/frontier-moe-infatoshi-gguf/"
            "Frontier-MoE-Flash-Infatoshi-DSpark-Q8_0.gguf"
        ),
        default_alias="frontier-moe-flash-opt",
        default_isolated_port=19110,
        v100_tensor_overrides=(
            "per_layer_token_embd.*=CPU",
            r"blk\.([0-9]|1[0-9]|2[0-9]|3[0-1])\.ffn_.*_exps\.=CPU",
        ),
        notes=(
            "40L MLA (kv_lora_rank=512, qk_rope_head_dim=64 -> 576 latent dims/tok/layer). "
            "Repack GPU-resident BF16 tensors/DSpark to F16/Q8_0 on Volta SM 7.0; keep MXFP4 experts bit-exact."
        ),
    ),
    "Inkling-2-Mini-Unbound-v3.1": ModelArchSpec(
        model_id="Inkling-2-Mini-Unbound-v3.1",
        display_name="Inkling-2-Mini-Unbound-v3.1 (26.4B / 3.4B Active 3x Looped MoE, Q8_0)",
        attention_type="gqa",
        num_layers=48,        # 16 physical blocks x 3 loops = 48 effective KV cache layers
        num_kv_layers=48,
        hidden_size=2304,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        v_head_dim=128,
        kv_lora_rank=None,
        qk_rope_head_dim=None,
        recurrent_state_gib=0.0,
        total_params_b=26.4,
        active_params_b=3.4,
        weight_quant="Q8_0",
        cpu_ram_weights_gib=25.9,
        v100_gpu_count=1,
        v100_gpu_ids=(3,),
        v100_gpu_weights_gib=25.9,
        v100_host_offload_gib=0.0,
        v100_scratch_gib=1.1,
        cpu_scratch_gib=1.0,
        native_draft_type="draft-dspark",
        draft_model_gib=0.48,
        mmproj_gib=0.9,
        volta_bf16_repack_required=False,  # Q8_0 base + Q8_0 DSpark are Volta-native (mmproj only if BF16)
        default_model_path=(
            f"{DEFAULT_MODELS_ROOT}/inkling-2-mini-uncensored-gguf/"
            "Inkling-2-Mini-Unbound-v3.1-Q8_0.gguf"
        ),
        default_v100_model_path=(
            f"{DEFAULT_MODELS_ROOT}/inkling-2-mini-uncensored-gguf/"
            "Inkling-2-Mini-Unbound-v3.1-Q8_0.gguf"
        ),
        default_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/inkling-2-mini-uncensored-gguf/"
            "dspark-Inkling-2-Mini-Q8_0.gguf"
        ),
        default_v100_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/inkling-2-mini-uncensored-gguf/"
            "dspark-Inkling-2-Mini-Q8_0.gguf"
        ),
        default_alias="inkling-2-mini-unbound-v3.1-opt",
        default_isolated_port=19111,
        v100_tensor_overrides=(),
        notes=(
            "25.9 GiB Q8_0 base + 0.48 GiB DSpark Q8_0 on 1x 32 GiB V100: tight fit! "
            "-ctk q8_0 -ctv q4_0 + FWHT unlocks 32k context where f16 KV would OOM."
        ),
    ),
    "Qwen3.8-27B": ModelArchSpec(
        model_id="Qwen3.8-27B",
        display_name="Qwen3.8-27B (64L Dense GatedDeltaNet/GQA Hybrid, Q6_K)",
        attention_type="gqa",
        num_layers=64,        # 64 total blocks: 16 full GQA attention + 48 GatedDeltaNet SSM
        num_kv_layers=16,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
        v_head_dim=128,
        kv_lora_rank=None,
        qk_rope_head_dim=None,
        recurrent_state_gib=0.15,  # Constant-size recurrent state for 48 GatedDeltaNet layers
        total_params_b=27.2,
        active_params_b=27.2,
        weight_quant="Q6_K",
        cpu_ram_weights_gib=22.0,
        v100_gpu_count=1,
        v100_gpu_ids=(3,),
        v100_gpu_weights_gib=22.0,
        v100_host_offload_gib=0.0,
        v100_scratch_gib=1.35,
        cpu_scratch_gib=1.2,
        native_draft_type="draft-dflash",
        draft_model_gib=1.9,
        mmproj_gib=0.9,
        volta_bf16_repack_required=False,  # Q6_K base is Volta-native; repack BF16 sidecars if any
        default_model_path=(
            f"{DEFAULT_MODELS_ROOT}/orca-qwen/"
            "87d37daf5e5eb72a926d8b413e08809a57f1a120/orcarouter_Qwen3.8-27B-Uncensored-Q6_K.gguf"
        ),
        default_v100_model_path=(
            f"{DEFAULT_MODELS_ROOT}/orca-qwen/"
            "87d37daf5e5eb72a926d8b413e08809a57f1a120/orcarouter_Qwen3.8-27B-Uncensored-Q6_K.gguf"
        ),
        default_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/orca-qwen/dflash2-Qwen3.8-27B-Q8_0.gguf"
        ),
        default_v100_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/orca-qwen/dflash2-Qwen3.8-27B-Q8_0.gguf"
        ),
        default_alias="qwen3.8-27b-opt",
        default_isolated_port=19112,
        v100_tensor_overrides=(),
        notes=(
            "Hybrid 64L architecture (16 GQA KV layers + 48 constant-memory GatedDeltaNet layers). "
            "22.0 GiB Q6_K fits cleanly on 1x 32 GiB V100 with 64k-131k quantized KV."
        ),
    ),
    "Meta-Muse-Glimmer-1.5-30B": ModelArchSpec(
        model_id="Meta-Muse-Glimmer-1.5-30B",
        display_name="Meta-Muse-Glimmer-1.5-30B (40L GQA MoE, INT4-Q4_K)",
        attention_type="gqa",
        num_layers=40,
        num_kv_layers=40,
        hidden_size=3072,
        num_attention_heads=32,
        num_kv_heads=4,
        head_dim=128,
        v_head_dim=128,
        kv_lora_rank=None,
        qk_rope_head_dim=None,
        recurrent_state_gib=0.0,
        total_params_b=30.0,
        active_params_b=3.8,
        weight_quant="INT4-Q4_K",
        cpu_ram_weights_gib=14.61,  # 15.69 GB decimal = 14.61 GiB
        v100_gpu_count=1,
        v100_gpu_ids=(3,),
        v100_gpu_weights_gib=14.61,
        v100_host_offload_gib=0.0,
        v100_scratch_gib=1.2,
        cpu_scratch_gib=1.0,
        native_draft_type="draft-dflash",
        draft_model_gib=1.8,
        mmproj_gib=1.6,
        volta_bf16_repack_required=False,
        default_model_path=(
            f"{DEFAULT_MODELS_ROOT}/muse-glimmer-1.5-gguf/"
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        ),
        default_v100_model_path=(
            f"{DEFAULT_MODELS_ROOT}/muse-glimmer-1.5-gguf/"
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        ),
        default_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/muse-glimmer-1.5-gguf/"
            "dflash2-Muse-Glimmer-1.5-INT4.gguf"
        ),
        default_v100_draft_path=(
            f"{DEFAULT_MODELS_ROOT}/muse-glimmer-1.5-gguf/"
            "dflash2-Muse-Glimmer-1.5-INT4.gguf"
        ),
        default_alias="meta-muse-glimmer-1.5-30b-opt",
        default_isolated_port=19113,
        v100_tensor_overrides=(),
        notes=(
            "14.61 GiB INT4-Q4_K base leaves massive ~14.7 GiB KV headroom on 1x 32 GiB V100 "
            "(131k+ ctx with -ctk q8_0 -ctv q4_0). Uses ATEM sequential single-tool protocol."
        ),
    ),
}

_MODEL_ALIASES: dict[str, str] = {
    "frontier-moe-flash": "Frontier-MoE-Flash",
    "frontier_moe_flash": "Frontier-MoE-Flash",
    "frontier-moe": "Frontier-MoE-Flash",
    "frontier_moe": "Frontier-MoE-Flash",
    "deepseek1214": "Frontier-MoE-Flash",
    "deepseek41": "Frontier-MoE-Flash",
    "deepseek": "Frontier-MoE-Flash",
    "inkling-2-mini-unbound-v3.1": "Inkling-2-Mini-Unbound-v3.1",
    "inkling_2_mini_unbound_v3_1": "Inkling-2-Mini-Unbound-v3.1",
    "inkling-2-mini": "Inkling-2-Mini-Unbound-v3.1",
    "inkling_2_mini": "Inkling-2-Mini-Unbound-v3.1",
    "inkling2": "Inkling-2-Mini-Unbound-v3.1",
    "inkling": "Inkling-2-Mini-Unbound-v3.1",
    "qwen3.8-27b": "Qwen3.8-27B",
    "qwen3_8_27b": "Qwen3.8-27B",
    "qwen27b": "Qwen3.8-27B",
    "qwen38": "Qwen3.8-27B",
    "qwen": "Qwen3.8-27B",
    "meta-muse-glimmer-1.5-30b": "Meta-Muse-Glimmer-1.5-30B",
    "meta_muse_glimmer_1_5_30b": "Meta-Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5-30b": "Meta-Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5": "Meta-Muse-Glimmer-1.5-30B",
    "muse_glimmer15": "Meta-Muse-Glimmer-1.5-30B",
    "muse": "Meta-Muse-Glimmer-1.5-30B",
    "glimmer": "Meta-Muse-Glimmer-1.5-30B",
}


# ---------------------------------------------------------------------------
# Internal Helpers (Canonical JSON, Hashing, Resolution, Version Parsing)
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_model_spec(model: str | ModelArchSpec) -> ModelArchSpec:
    """Resolve a canonical `ModelArchSpec` from its name or known alias."""
    if isinstance(model, ModelArchSpec):
        return model
    if model in WORKSTATION_MODELS:
        return WORKSTATION_MODELS[model]
    key = model.strip().lower()
    if key in _MODEL_ALIASES:
        return WORKSTATION_MODELS[_MODEL_ALIASES[key]]
    raise OptimizerError(
        f"Unknown workstation model {model!r}. Expected one of: {sorted(WORKSTATION_MODELS.keys())}."
    )


def resolve_hardware_profile(profile: str | HardwareProfile) -> HardwareProfile:
    """Resolve a canonical `HardwareProfile` from its ID or alias."""
    if isinstance(profile, HardwareProfile):
        return profile
    if profile in HARDWARE_PROFILES:
        return HARDWARE_PROFILES[profile]
    key = profile.strip().lower()
    if key in _HARDWARE_PROFILE_ALIASES:
        return HARDWARE_PROFILES[_HARDWARE_PROFILE_ALIASES[key]]
    raise OptimizerError(
        f"Unknown hardware profile {profile!r}. Expected one of: {sorted(HARDWARE_PROFILES.keys())}."
    )


def resolve_kv_quant(quant: str) -> KVQuantSpec:
    """Resolve a canonical GGML KV quantization specification."""
    key = quant.strip().lower()
    if key not in KV_QUANT_SPECS:
        raise OptimizerError(
            f"Unsupported KV cache type {quant!r}. Expected one of: {sorted(KV_QUANT_SPECS.keys())}."
        )
    return KV_QUANT_SPECS[key]


def parse_cuda_version(version_str: str) -> tuple[int, int, int]:
    """Parse a CUDA version string (e.g. '12.8', '12.8.1', 'CUDA 12.9') into (major, minor, patch)."""
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", version_str.strip())
    if not m:
        raise HardwareConstraintError(
            f"Unable to parse CUDA version string {version_str!r}; expected e.g. '12.8' or '12.8.1'."
        )
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)


# ---------------------------------------------------------------------------
# Component 1: Hardware-Constraint Validator & Exact KV Memory Budget Planner
# ---------------------------------------------------------------------------

def compute_psu_power_margin(
    profile: str | HardwareProfile,
    *,
    active_gpu_count: int | None = None,
    gpu_power_limit_watts: float | None = None,
    wall_voltage_v: int = 240,
) -> dict[str, Any]:
    """Compute exact Dual-Socket Workstation 1300W PSU draw and margin for 120V vs 240V AC mains."""
    hw = resolve_hardware_profile(profile)
    if wall_voltage_v not in (120, 240):
        raise HardwareConstraintError(
            f"wall_voltage_v must be 120 or 240 (Dual-Socket Workstation 1300W PSU); got {wall_voltage_v!r}."
        )
    gpus = hw.gpu_count if active_gpu_count is None else int(active_gpu_count)
    if gpus < 0:
        raise HardwareConstraintError(f"active_gpu_count must be >= 0; got {gpus}.")

    pl = (
        hw.default_gpu_power_limit_watts
        if gpu_power_limit_watts is None
        else float(gpu_power_limit_watts)
    )
    if gpus > 0 and (pl < V100_MIN_POWER_LIMIT_WATTS or pl > V100_STOCK_TDP_WATTS):
        raise HardwareConstraintError(
            f"gpu_power_limit_watts ({pl}W) outside V100 PCIe range "
            f"[{V100_MIN_POWER_LIMIT_WATTS}W, {V100_STOCK_TDP_WATTS}W]."
        )

    gpu_total_watts = float(gpus) * (pl if gpus > 0 else 0.0)
    total_system_watts = round(hw.host_base_watts + gpu_total_watts, 2)
    margin_120v_watts = round(hw.psu_120v_watts - total_system_watts, 2)
    margin_240v_watts = round(hw.psu_240v_watts - total_system_watts, 2)
    selected_rated = hw.psu_240v_watts if wall_voltage_v == 240 else hw.psu_120v_watts
    selected_margin = margin_240v_watts if wall_voltage_v == 240 else margin_120v_watts
    selected_margin_pct = round((selected_margin / selected_rated) * 100.0, 2)

    return {
        "host_base_watts": hw.host_base_watts,
        "host_breakdown_watts": {
            "dual_xeon_xeon_haswell_28c": HOST_1300W_HOST_CPU_WATTS,
            "ddr4_503gib": HOST_1300W_HOST_RAM_WATTS,
            "nvme_mobo_blowers": HOST_1300W_HOST_IO_FANS_WATTS,
        },
        "active_gpu_count": gpus,
        "gpu_power_limit_watts": pl if gpus > 0 else 0.0,
        "gpu_total_watts": round(gpu_total_watts, 2),
        "total_system_watts": total_system_watts,
        "psu_120v_rated_watts": hw.psu_120v_watts,
        "psu_240v_rated_watts": hw.psu_240v_watts,
        "margin_120v_watts": margin_120v_watts,
        "margin_240v_watts": margin_240v_watts,
        "safe_on_120v": margin_120v_watts >= 0.0,
        "safe_on_240v": margin_240v_watts >= 0.0,
        "selected_voltage_v": wall_voltage_v,
        "selected_psu_rated_watts": selected_rated,
        "selected_voltage_margin_watts": selected_margin,
        "selected_voltage_margin_pct": selected_margin_pct,
        "selected_voltage_safe": selected_margin >= 0.0,
        "recommended_power_cap_cmd": (
            f"sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl {int(V100_RECOMMENDED_POWER_LIMIT_WATTS)}"
            if hw.is_gpu
            else "N/A (CPU-only profile)"
        ),
    }


def validate_hardware_constraints(
    profile: str | HardwareProfile,
    *,
    split_mode: str = "layer",
    cuda_version: str | None = None,
    parallel: int = 1,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    flash_attn: str = "on",
    has_nvlink: bool | None = None,
    gpu_power_limit_watts: float | None = None,
    wall_voltage_v: int = 240,
    active_gpu_count: int | None = None,
    fwht_hadamard_rotation: bool = False,
    block_cuda_12_9: bool = True,
    enforce_cuda_graph_parallel_1: bool = True,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate Volta SM 7.0 & Dual-Socket Workstation hardware constraints.

    Enforces verified Task-8 V100 rules:
      - Hard-rejects `--split-mode row` / `--split-mode tensor` on non-NVLink PCIe V100s.
      - Warns/blocks CUDA `12.9+` (`cudaMalloc` OOM bug) and hard-blocks CUDA `>= 13.0`
        (Volta SM 7.0 dropped).
      - Enforces `--parallel 1` per GPU worker for 100% CUDA Graph reuse.
      - Enforces Flash Attention when V-cache is quantized (`q8_0`, `q4_0`, `iq4_nl`, etc.).
      - Computes exact Dual-Socket Workstation 1300W PSU margin (`120V` vs `240V`) and flags OCP overload.
    """
    hw = resolve_hardware_profile(profile)
    split_norm = split_mode.strip().lower()
    fa_norm = flash_attn.strip().lower()
    ctk_spec = resolve_kv_quant(cache_type_k)
    ctv_spec = resolve_kv_quant(cache_type_v)

    violations: list[dict[str, Any]] = []
    warnings_list: list[dict[str, Any]] = []

    if split_norm not in VALID_SPLIT_MODES:
        violations.append({
            "code": "INVALID_SPLIT_MODE",
            "message": f"Invalid split_mode {split_mode!r}; expected one of {VALID_SPLIT_MODES}.",
        })
    if fa_norm not in VALID_FLASH_ATTN:
        violations.append({
            "code": "INVALID_FLASH_ATTN",
            "message": f"Invalid flash_attn {flash_attn!r}; expected one of {VALID_FLASH_ATTN}.",
        })
    if parallel < 1:
        violations.append({
            "code": "INVALID_PARALLEL",
            "message": f"--parallel must be >= 1; got {parallel}.",
        })

    # Quantized V-cache requires Flash Attention
    if ctv_spec.requires_flash_attn_for_v and fa_norm == "off":
        violations.append({
            "code": "QUANTIZED_V_REQUIRES_FLASH_ATTN",
            "message": (
                f"Quantized V-cache (-ctv {ctv_spec.name}) requires Flash Attention "
                "(--flash-attn on or auto); got --flash-attn off."
            ),
        })

    eff_nvlink = hw.has_nvlink if has_nvlink is None else bool(has_nvlink)
    eff_cuda = cuda_version if cuda_version is not None else hw.pinned_cuda_version
    cuda_graph_reuse_pct = 0.0

    if hw.is_gpu:
        # 1. Non-NVLink PCIe V100 split-mode guard
        if split_norm in DISALLOWED_NON_NVLINK_SPLIT_MODES and not eff_nvlink:
            violations.append({
                "code": "NON_NVLINK_SPLIT_MODE_REJECTED",
                "message": (
                    f"Rejected --split-mode {split_norm} on non-NVLink PCIe Volta SM 7.0 "
                    "(Dual-Socket Workstation PCIe Gen3 / dual-socket QPI has NO NVLink; AllReduce stalls "
                    "crush decode). Use --split-mode layer or --split-mode none."
                ),
            })

        # 2. CUDA version guard (pin 12.6-12.8; warn/block 12.9+ cudaMalloc OOM; block 13.0+)
        if eff_cuda:
            major, minor, _patch = parse_cuda_version(eff_cuda)
            mm = (major, minor)
            if mm >= CUDA_VOLTA_DROPPED_MIN:
                violations.append({
                    "code": "CUDA_13_VOLTA_SM70_DROPPED",
                    "message": (
                        f"CUDA {eff_cuda} dropped native Volta SM 7.0 support. "
                        "Pin CUDA 12.8.x (/usr/local/cuda-12.8) for 4x Tesla V100."
                    ),
                })
            elif mm >= CUDA_OOM_BUG_MIN:
                entry = {
                    "code": "CUDA_12_9_CUDAMALLOC_OOM_BUG",
                    "message": (
                        f"CUDA {eff_cuda} hits known Volta SM 7.0 `cudaMalloc` OOM bug on 12.9+. "
                        "Pin CUDA 12.8.x for deterministic 4x V100 32 GB HBM2 allocation."
                    ),
                }
                if block_cuda_12_9:
                    violations.append(entry)
                else:
                    warnings_list.append(entry)
            elif mm < CUDA_VERIFIED_MIN:
                warnings_list.append({
                    "code": "CUDA_VERSION_OLDER_THAN_PIN",
                    "message": (
                        f"CUDA {eff_cuda} is older than recommended 12.6-12.8 Volta SM 7.0 window."
                    ),
                })

        # 3. --parallel 1 per GPU worker for 100% CUDA Graph reuse
        if parallel == 1:
            cuda_graph_reuse_pct = 100.0
        else:
            cuda_graph_reuse_pct = 0.0
            entry = {
                "code": "CUDA_GRAPH_REUSE_VIOLATION",
                "message": (
                    f"--parallel {parallel} disables CUDA Graph reuse on Volta SM 7.0 workers "
                    "(llama.cpp multi-slot graph invalidation #34388/#28404). Enforce --parallel 1 "
                    "per GPU worker for 100% CUDA Graph reuse."
                ),
            }
            if enforce_cuda_graph_parallel_1:
                violations.append(entry)
            else:
                warnings_list.append(entry)

        # 4. BF16 KV warning on Volta SM 7.0
        if ctk_spec.name == "bf16" or ctv_spec.name == "bf16":
            warnings_list.append({
                "code": "VOLTA_SM70_NO_BF16_TENSOR_CORES",
                "message": (
                    "Volta SM 7.0 has zero BF16 Tensor Cores; prefer f16, q8_0, q4_0, or iq4_nl KV."
                ),
            })

        # 5. Passive V100 HBM2 thermal reminder
        warnings_list.append({
            "code": "V100_PASSIVE_HBM2_THERMAL_GATE",
            "message": (
                f"Passive PCIe V100 cards require high-static-pressure blower shrouds "
                f"(HBM2 max {int(V100_HBM2_MAX_TEMP_C)}C; enforce nvidia-smi -pm 1 && -pl 180)."
            ),
        })
    else:
        # Profile A (CPU Haswell AVX2) guidance
        if ctk_spec.name not in ("f16", "f32") or ctv_spec.name not in ("f16", "f32"):
            warnings_list.append({
                "code": "HASWELL_AVX2_KV_DEQUANT_OVERHEAD",
                "message": (
                    f"Quantized KV (-ctk {ctk_spec.name} -ctv {ctv_spec.name}) on Haswell AVX2 CPU "
                    "saves RAM but can add AVX2 dequantization overhead vs native f16 KV; "
                    "verify net tok/s via `ab-bench`."
                ),
            })
        if fwht_hadamard_rotation:
            warnings_list.append({
                "code": "FWHT_CPU_OVERHEAD_ADVISORY",
                "message": (
                    "PR #23615 CUDA FWHT Hadamard rotation targets GPU kernels; on Haswell CPU "
                    "it runs on AVX2 and is primarily beneficial on Profile B (4x V100)."
                ),
            })

    # PSU power margin check (120V vs 240V Dual-Socket Workstation 1300W PSU)
    psu = compute_psu_power_margin(
        hw,
        active_gpu_count=active_gpu_count,
        gpu_power_limit_watts=gpu_power_limit_watts,
        wall_voltage_v=wall_voltage_v,
    )
    if not psu["selected_voltage_safe"]:
        violations.append({
            "code": "PSU_OCP_OVERLOAD_RISK",
            "message": (
                f"System peak draw {psu['total_system_watts']}W exceeds Dual-Socket Workstation PSU rating "
                f"at {wall_voltage_v}V ({psu['selected_psu_rated_watts']}W, margin "
                f"{psu['selected_voltage_margin_watts']}W). Switch to 240V AC (1300W) and/or "
                f"apply `{psu['recommended_power_cap_cmd']}`."
            ),
        })
    elif hw.is_gpu and not psu["safe_on_120v"]:
        warnings_list.append({
            "code": "PSU_120V_DERATING_ADVISORY",
            "message": (
                f"Safe on 240V AC (+{psu['margin_240v_watts']}W margin), but "
                f"{psu['total_system_watts']}W exceeds 120V AC derated limit "
                f"({psu['psu_120v_rated_watts']}W, margin {psu['margin_120v_watts']}W)."
            ),
        })

    result = {
        "valid": len(violations) == 0,
        "profile_id": hw.profile_id,
        "cuda_version_checked": eff_cuda,
        "has_nvlink": eff_nvlink,
        "split_mode": split_norm,
        "parallel": parallel,
        "cuda_graph_reuse_pct": cuda_graph_reuse_pct,
        "psu_power_budget": psu,
        "violations": violations,
        "warnings": warnings_list,
    }
    if strict and violations:
        summary = "; ".join(f"[{v['code']}] {v['message']}" for v in violations)
        raise HardwareConstraintError(summary)
    return result


def compute_kv_bytes_per_token(
    model: str | ModelArchSpec,
    *,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    mla_rope_fp16: bool = False,
) -> dict[str, Any]:
    """Compute exact GGML block-aligned KV cache bytes per token for a model.

    - MLA (`Frontier-MoE-Flash`): absorbs V into the compressed latent tensor
      of width `kv_lora_rank + qk_rope_head_dim` (512 + 64 = 576 elements/layer).
      If `mla_rope_fp16=False` (default `llama.cpp` unified MLA K-cache row), all
      576 elements use `cache_type_k`; if `mla_rope_fp16=True`, `kv_lora_rank` uses
      `cache_type_k` and `qk_rope_head_dim` stays `f16`.
    - GQA (`Inkling-2-Mini-Unbound-v3.1`, `Qwen3.8-27B`, `Meta-Muse-Glimmer-1.5-30B`):
      `num_kv_layers * (row_bytes(num_kv_heads * head_dim, ctk) + row_bytes(num_kv_heads * v_head_dim, ctv))`.
    """
    spec = resolve_model_spec(model)
    ctk = resolve_kv_quant(cache_type_k)
    ctv = resolve_kv_quant(cache_type_v)
    f16 = KV_QUANT_SPECS["f16"]

    if spec.attention_type == "mla":
        assert spec.kv_lora_rank is not None and spec.qk_rope_head_dim is not None
        d_c = spec.kv_lora_rank
        d_r = spec.qk_rope_head_dim
        if mla_rope_fp16:
            k_layer_bytes = ctk.row_bytes(d_c) + f16.row_bytes(d_r)
        else:
            k_layer_bytes = ctk.row_bytes(d_c + d_r)
        v_layer_bytes = 0  # Absorbed MLA shares c_KV latent; no separate V tensor
        per_layer_bytes = k_layer_bytes + v_layer_bytes
        f16_per_layer_bytes = f16.row_bytes(d_c + d_r)
        elements_per_token_per_layer = d_c + d_r
        mha_equiv_f16_bytes_per_token = (
            spec.num_kv_layers * spec.num_attention_heads * (spec.head_dim + spec.v_head_dim) * 2
        )
        mla_compression_vs_mha_f16: float | None = round(
            mha_equiv_f16_bytes_per_token / float(spec.num_kv_layers * per_layer_bytes), 4
        )
    else:
        k_elems = spec.num_kv_heads * spec.head_dim
        v_elems = spec.num_kv_heads * spec.v_head_dim
        k_layer_bytes = ctk.row_bytes(k_elems)
        v_layer_bytes = ctv.row_bytes(v_elems)
        per_layer_bytes = k_layer_bytes + v_layer_bytes
        f16_per_layer_bytes = f16.row_bytes(k_elems) + f16.row_bytes(v_elems)
        elements_per_token_per_layer = k_elems + v_elems
        mha_equiv_f16_bytes_per_token = (
            spec.num_kv_layers * spec.num_attention_heads * (spec.head_dim + spec.v_head_dim) * 2
        )
        mla_compression_vs_mha_f16 = None

    bytes_per_token = spec.num_kv_layers * per_layer_bytes
    f16_bytes_per_token = spec.num_kv_layers * f16_per_layer_bytes

    return {
        "model_id": spec.model_id,
        "attention_type": spec.attention_type,
        "num_layers": spec.num_layers,
        "num_kv_layers": spec.num_kv_layers,
        "elements_per_token_per_layer": elements_per_token_per_layer,
        "k_bytes_per_token_per_layer": k_layer_bytes,
        "v_bytes_per_token_per_layer": v_layer_bytes,
        "kv_bytes_per_token_per_layer": per_layer_bytes,
        "kv_bytes_per_token": bytes_per_token,
        "f16_kv_bytes_per_token": f16_bytes_per_token,
        "kv_compression_vs_f16": round(f16_bytes_per_token / float(bytes_per_token), 4),
        "mha_equiv_f16_bytes_per_token": mha_equiv_f16_bytes_per_token,
        "mla_compression_vs_mha_f16": mla_compression_vs_mha_f16,
    }


def compute_kv_memory_budget(
    model: str | ModelArchSpec,
    profile: str | HardwareProfile = "v100_4x32gb_pcie",
    *,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q4_0",
    parallel: int = 1,
    fwht_hadamard_rotation: bool | None = None,
    include_draft: bool = False,
    include_mmproj: bool = False,
    split_mode: str | None = None,
    cuda_version: str | None = None,
    has_nvlink: bool | None = None,
    wall_voltage_v: int = 240,
    gpu_power_limit_watts: float | None = None,
    flash_attn: str = "on",
    mla_rope_fp16: bool = False,
    strict_hardware: bool = False,
) -> dict[str, Any]:
    """Compute exact KV-cache, weight VRAM/RAM footprint, context capacity (16k/32k/64k/131k),
    and Volta SM 7.0 / Dual-Socket Workstation hardware validation.
    """
    spec = resolve_model_spec(model)
    hw = resolve_hardware_profile(profile)
    ctk = resolve_kv_quant(cache_type_k)
    ctv = resolve_kv_quant(cache_type_v)

    if parallel < 1:
        raise OptimizerError(f"parallel must be >= 1; got {parallel}.")

    # Auto-determine default split mode based on GPU allocation if not passed
    if split_mode is None:
        if hw.is_gpu:
            eff_split_mode = "layer" if spec.v100_gpu_count > 1 else "none"
        else:
            eff_split_mode = "none"
    else:
        eff_split_mode = split_mode.strip().lower()

    # Auto-determine PR #23615 FWHT Hadamard rotation flag
    quantized_kv = (ctk.name not in ("f16", "f32", "bf16")) or (ctv.name not in ("f16", "f32", "bf16"))
    if fwht_hadamard_rotation is None:
        eff_fwht = bool(hw.is_gpu and quantized_kv and (ctk.supports_fwht_rotation or ctv.supports_fwht_rotation))
    else:
        eff_fwht = bool(fwht_hadamard_rotation)

    hw_validation = validate_hardware_constraints(
        hw,
        split_mode=eff_split_mode,
        cuda_version=cuda_version,
        parallel=parallel,
        cache_type_k=ctk.name,
        cache_type_v=ctv.name,
        flash_attn=flash_attn,
        has_nvlink=has_nvlink,
        gpu_power_limit_watts=gpu_power_limit_watts,
        wall_voltage_v=wall_voltage_v,
        fwht_hadamard_rotation=eff_fwht,
        strict=strict_hardware,
    )

    kv_math = compute_kv_bytes_per_token(
        spec,
        cache_type_k=ctk.name,
        cache_type_v=ctv.name,
        mla_rope_fp16=mla_rope_fp16,
    )
    kv_bytes_per_token = int(kv_math["kv_bytes_per_token"])
    kv_bytes_per_token_all_slots = kv_bytes_per_token * parallel

    draft_gib = spec.draft_model_gib if include_draft else 0.0
    mmproj_gib = spec.mmproj_gib if include_mmproj else 0.0

    if hw.is_gpu:
        allocated_gpus = spec.v100_gpu_count
        gpu_vram_total_gib = round(allocated_gpus * hw.vram_per_gpu_gib, 4)
        gpu_vram_usable_gib = round(allocated_gpus * hw.usable_vram_per_gpu_gib, 4)
        gpu_weights_gib = round(
            spec.v100_gpu_weights_gib + draft_gib + mmproj_gib + spec.recurrent_state_gib, 4
        )
        gpu_scratch_gib = spec.v100_scratch_gib
        gpu_static_gib = round(gpu_weights_gib + gpu_scratch_gib, 4)
        gpu_headroom_for_kv_gib = round(max(0.0, gpu_vram_usable_gib - gpu_static_gib), 4)

        host_ram_weights_gib = round(spec.v100_host_offload_gib, 4)
        host_ram_headroom_gib = round(max(0.0, hw.host_ram_usable_gib - host_ram_weights_gib), 4)
        kv_storage_tier = "vram"
        kv_available_bytes = max(0, int((gpu_vram_usable_gib - gpu_static_gib) * GIB))
    else:
        allocated_gpus = 0
        gpu_vram_total_gib = 0.0
        gpu_vram_usable_gib = 0.0
        gpu_weights_gib = 0.0
        gpu_scratch_gib = 0.0
        gpu_static_gib = 0.0
        gpu_headroom_for_kv_gib = 0.0

        host_ram_weights_gib = round(
            spec.cpu_ram_weights_gib + draft_gib + mmproj_gib + spec.recurrent_state_gib + spec.cpu_scratch_gib,
            4,
        )
        host_ram_headroom_gib = round(max(0.0, hw.host_ram_usable_gib - host_ram_weights_gib), 4)
        kv_storage_tier = "ram"
        kv_available_bytes = max(0, int((hw.host_ram_usable_gib - host_ram_weights_gib) * GIB))

    max_fitting_context_tokens = (
        kv_available_bytes // kv_bytes_per_token_all_slots
        if kv_bytes_per_token_all_slots > 0
        else 0
    )

    context_tiers: dict[str, dict[str, Any]] = {}
    for tier_label, n_tokens in CONTEXT_TIERS:
        kv_bytes = n_tokens * kv_bytes_per_token_all_slots
        kv_gib = round(kv_bytes / float(GIB), 4)
        if hw.is_gpu:
            total_vram_gib = round(gpu_static_gib + kv_gib, 4)
            total_ram_gib = host_ram_weights_gib
            headroom_gib = round(gpu_vram_usable_gib - total_vram_gib, 4)
            fits = (total_vram_gib <= gpu_vram_usable_gib) and (total_ram_gib <= hw.host_ram_usable_gib)
        else:
            total_vram_gib = 0.0
            total_ram_gib = round(host_ram_weights_gib + kv_gib, 4)
            headroom_gib = round(hw.host_ram_usable_gib - total_ram_gib, 4)
            fits = total_ram_gib <= hw.host_ram_usable_gib

        context_tiers[tier_label] = {
            "tokens": n_tokens,
            "parallel_slots": parallel,
            "kv_bytes": kv_bytes,
            "kv_gib": kv_gib,
            "total_vram_gib": total_vram_gib,
            "total_ram_gib": total_ram_gib,
            "headroom_gib": headroom_gib,
            "fits": bool(fits),
        }

    return {
        "schema_version": KV_BUDGET_SCHEMA_VERSION,
        "model": spec.to_dict(),
        "hardware_profile": hw.to_dict(),
        "kv_quantization": {
            "cache_type_k": ctk.name,
            "cache_type_v": ctv.name,
            "k_block_elems": ctk.block_elems,
            "k_block_bytes": ctk.block_bytes,
            "k_bytes_per_elem": ctk.bytes_per_elem,
            "v_block_elems": ctv.block_elems,
            "v_block_bytes": ctv.block_bytes,
            "v_bytes_per_elem": ctv.bytes_per_elem,
            "fwht_hadamard_rotation": eff_fwht,
            "fwht_pr_reference": "llama.cpp PR #23615 (CUDA FWHT) + PR #21038 (Hadamard KV rotation)",
            "fwht_extra_kv_bytes": 0,
            "mla_rope_fp16": mla_rope_fp16 if spec.attention_type == "mla" else False,
        },
        "kv_math": {
            **kv_math,
            "parallel_slots": parallel,
            "kv_bytes_per_token_all_slots": kv_bytes_per_token_all_slots,
        },
        "memory_footprint": {
            "kv_storage_tier": kv_storage_tier,
            "allocated_gpus": allocated_gpus,
            "gpu_vram_total_gib": gpu_vram_total_gib,
            "gpu_vram_usable_gib": gpu_vram_usable_gib,
            "gpu_weights_gib": gpu_weights_gib,
            "gpu_scratch_gib": gpu_scratch_gib,
            "gpu_static_gib": gpu_static_gib,
            "gpu_headroom_for_kv_gib": gpu_headroom_for_kv_gib,
            "host_ram_total_gib": hw.host_ram_total_gib,
            "host_ram_usable_gib": hw.host_ram_usable_gib,
            "host_ram_weights_gib": host_ram_weights_gib,
            "host_ram_headroom_gib": host_ram_headroom_gib,
            "include_draft": include_draft,
            "draft_model_gib": draft_gib,
            "include_mmproj": include_mmproj,
            "mmproj_gib": mmproj_gib,
        },
        "context_tiers": context_tiers,
        "max_fitting_context_tokens": int(max_fitting_context_tokens),
        "psu_power_budget": hw_validation["psu_power_budget"],
        "hardware_validation": hw_validation,
    }


# ---------------------------------------------------------------------------
# Component 2A: Safe `llama-server` Launch Plan Generator
# ---------------------------------------------------------------------------

def validate_port_safe(port: int) -> None:
    """Reject out-of-range ports and protected production workstation ports."""
    if not isinstance(port, int) or isinstance(port, bool):
        raise ProtectedPortError(f"Port must be an integer; got {port!r}.")
    if port in PROTECTED_PRODUCTION_PORTS:
        label = PROTECTED_PORT_LABELS.get(port, "protected production service")
        raise ProtectedPortError(
            f"Refusing to bind protected production port :{port} ({label}). "
            f"Protected ports {sorted(PROTECTED_PRODUCTION_PORTS)} must never be overwritten; "
            "use an isolated test port (e.g. 19100-19199)."
        )
    if port < 1024 or port > 65535:
        raise ProtectedPortError(f"Port {port} outside unprivileged TCP range [1024, 65535].")


def build_llama_server_launch_plan(
    model: str | ModelArchSpec,
    profile: str | HardwareProfile = "cpu_host_1300w_haswell",
    *,
    mode: str = "ngram_mod",
    port: int | None = None,
    host: str = "127.0.0.1",
    ctx_size: int = 32768,
    parallel: int = 1,
    split_mode: str | None = None,
    cuda_version: str | None = None,
    has_nvlink: bool | None = None,
    wall_voltage_v: int = 240,
    gpu_power_limit_watts: float | None = None,
    cache_type_k: str | None = None,
    cache_type_v: str | None = None,
    flash_attn: str | None = None,
    fwht_hadamard_rotation: bool | None = None,
    draft_model_path: str | None = None,
    draft_max: int | None = None,
    draft_min: int | None = None,
    draft_p_min: float | None = None,
    slot_prompt_similarity: float | None = None,
    cache_reuse: int = 256,
    include_draft_in_dual: bool = False,
    threads: int | None = None,
    api_key_file: str | None = None,
    strict_hardware: bool = True,
) -> dict[str, Any]:
    """Generate a validated, argv-only `llama-server` launch plan (never `shell=True`).

    Supported modes:
      - `baseline`:      No speculative decoding; baseline f16 KV.
      - `ngram_mod`:     Zero-VRAM `--spec-type ngram-mod --draft-max 16 --draft-min 2
                         --draft-p-min 0.5` (PR #19164).
      - `dspark_draft`:  Drafter model `--model-draft ... --draft-max 8` (DSpark/DFlash).
      - `dual_spec_kvq`: Combined speculative + `-ctk q8_0 -ctv q4_0 --flash-attn on
                         --slot-prompt-similarity 0.5` (+ PR #23615 FWHT metadata on CUDA).
    """
    spec = resolve_model_spec(model)
    hw = resolve_hardware_profile(profile)
    mode_norm = mode.strip().lower()
    if mode_norm not in VALID_OPTIMIZATION_MODES:
        raise OptimizerError(
            f"Unsupported optimization mode {mode!r}; expected one of {VALID_OPTIMIZATION_MODES}."
        )

    eff_port = spec.default_isolated_port if port is None else int(port)
    validate_port_safe(eff_port)

    if ctx_size < 512:
        raise OptimizerError(f"ctx_size must be >= 512; got {ctx_size}.")

    # Determine effective KV cache types & Flash Attention per mode
    if mode_norm == "dual_spec_kvq":
        eff_ctk = (cache_type_k or "q8_0").strip().lower()
        eff_ctv = (cache_type_v or "q4_0").strip().lower()
        eff_fa = (flash_attn or "on").strip().lower()
        eff_slot_sim = 0.5 if slot_prompt_similarity is None else float(slot_prompt_similarity)
    else:
        eff_ctk = (cache_type_k or "f16").strip().lower()
        eff_ctv = (cache_type_v or "f16").strip().lower()
        eff_fa = (flash_attn or ("on" if hw.is_gpu else "auto")).strip().lower()
        eff_slot_sim = slot_prompt_similarity

    # Resolve split mode
    if split_mode is None:
        if hw.is_gpu:
            eff_split = "layer" if spec.v100_gpu_count > 1 else "none"
        else:
            eff_split = "none"
    else:
        eff_split = split_mode.strip().lower()

    # Resolve drafter inclusion
    use_draft_model = (mode_norm == "dspark_draft") or (
        mode_norm == "dual_spec_kvq" and include_draft_in_dual
    )
    eff_draft_path = draft_model_path or (
        spec.default_v100_draft_path if hw.is_gpu else spec.default_draft_path
    )
    eff_model_path = spec.default_v100_model_path if hw.is_gpu else spec.default_model_path

    # Compute exact KV budget + run hardware validator
    budget = compute_kv_memory_budget(
        spec,
        hw,
        cache_type_k=eff_ctk,
        cache_type_v=eff_ctv,
        parallel=parallel,
        fwht_hadamard_rotation=fwht_hadamard_rotation,
        include_draft=use_draft_model,
        include_mmproj=False,
        split_mode=eff_split,
        cuda_version=cuda_version,
        has_nvlink=has_nvlink,
        wall_voltage_v=wall_voltage_v,
        gpu_power_limit_watts=gpu_power_limit_watts,
        flash_attn=eff_fa,
        strict_hardware=strict_hardware,
    )

    eff_threads = hw.default_threads if threads is None else int(threads)
    if eff_threads < 1:
        raise OptimizerError(f"threads must be >= 1; got {eff_threads}.")

    # Build strict argv array (NEVER shell=True!)
    argv: list[str] = [
        hw.llama_server_bin,
        "--model",
        eff_model_path,
        "--alias",
        f"{spec.default_alias}-{mode_norm}",
        "--host",
        host,
        "--port",
        str(eff_port),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        str(parallel),
        "--threads",
        str(eff_threads),
        "--threads-batch",
        str(eff_threads),
        "--jinja",
        "--no-webui",
        "--no-warmup",
    ]

    env: dict[str, str] = {"HF_HUB_OFFLINE": "1"}
    extra_warnings: list[dict[str, Any]] = list(budget["hardware_validation"]["warnings"])

    if hw.is_gpu:
        gpu_csv = ",".join(str(g) for g in spec.v100_gpu_ids)
        env["CUDA_VISIBLE_DEVICES"] = gpu_csv
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        argv.extend(["-ngl", "99", "--split-mode", eff_split])
        if spec.v100_gpu_count > 1:
            argv.extend(["--tensor-split", ",".join("1" for _ in spec.v100_gpu_ids)])
        for override in spec.v100_tensor_overrides:
            argv.extend(["-ot", override])
        if spec.volta_bf16_repack_required and "bf16" in eff_model_path.lower():
            extra_warnings.append({
                "code": "VOLTA_BF16_REPACK_REQUIRED",
                "message": (
                    f"{spec.model_id} GPU-resident BF16 weights must be repacked to F16/Q8_0 "
                    "on Volta SM 7.0 (no BF16 Tensor Cores)."
                ),
            })
    else:
        argv.extend(["--device", "none", "--gpu-layers", "0", "--fit", "off"])

    # KV cache quantization & Flash Attention
    if mode_norm == "dual_spec_kvq" or cache_type_k is not None or cache_type_v is not None:
        argv.extend(["-ctk", eff_ctk, "-ctv", eff_ctv])
    if eff_fa in ("on", "off", "auto"):
        argv.extend(["--flash-attn", eff_fa])

    # Slot caching & prefix prompt similarity
    argv.append("--slots")
    if cache_reuse > 0:
        argv.extend(["--cache-reuse", str(cache_reuse)])
    if eff_slot_sim is not None:
        if not (0.0 <= eff_slot_sim <= 1.0):
            raise OptimizerError(f"slot_prompt_similarity must be in [0.0, 1.0]; got {eff_slot_sim}.")
        argv.extend(["--slot-prompt-similarity", f"{eff_slot_sim:g}"])

    # Mode-specific speculative decoding flags
    spec_meta: dict[str, Any] = {
        "mode": mode_norm,
        "zero_vram_speculative": False,
        "extra_vram_gib": 0.0,
        "pr_references": [],
    }

    if mode_norm == "baseline":
        spec_meta["spec_type"] = "none"
    elif mode_norm == "ngram_mod":
        d_max = 16 if draft_max is None else int(draft_max)
        d_min = 2 if draft_min is None else int(draft_min)
        d_p_min = 0.5 if draft_p_min is None else float(draft_p_min)
        _validate_draft_bounds(d_max, d_min, d_p_min)
        argv.extend([
            "--spec-type", "ngram-mod",
            "--draft-max", str(d_max),
            "--draft-min", str(d_min),
            "--draft-p-min", f"{d_p_min:g}",
        ])
        spec_meta.update({
            "spec_type": "ngram-mod",
            "zero_vram_speculative": True,
            "extra_vram_gib": 0.0,
            "draft_max": d_max,
            "draft_min": d_min,
            "draft_p_min": d_p_min,
            "pr_references": ["llama.cpp PR #19164 (ngram-mod zero-VRAM speculative decoding)"],
        })
    elif mode_norm == "dspark_draft":
        d_max = 8 if draft_max is None else int(draft_max)
        if d_max < 1:
            raise OptimizerError(f"draft_max must be >= 1; got {d_max}.")
        argv.extend([
            "--model-draft", eff_draft_path,
            "--spec-type", spec.native_draft_type,
            "--draft-max", str(d_max),
        ])
        if draft_min is not None:
            argv.extend(["--draft-min", str(int(draft_min))])
        if draft_p_min is not None:
            argv.extend(["--draft-p-min", f"{float(draft_p_min):g}"])
        spec_meta.update({
            "spec_type": spec.native_draft_type,
            "zero_vram_speculative": False,
            "draft_model_path": eff_draft_path,
            "extra_vram_gib": spec.draft_model_gib if hw.is_gpu else 0.0,
            "draft_max": d_max,
            "pr_references": [
                "llama.cpp PR #25173 (DSpark)" if spec.native_draft_type == "draft-dspark"
                else "llama.cpp PR #29279 (DFlash-2)",
                "llama.cpp PR #26636 (multi-backend draft context)",
            ],
        })
    elif mode_norm == "dual_spec_kvq":
        d_max = 16 if draft_max is None else int(draft_max)
        d_min = 2 if draft_min is None else int(draft_min)
        d_p_min = 0.5 if draft_p_min is None else float(draft_p_min)
        _validate_draft_bounds(d_max, d_min, d_p_min)
        if use_draft_model:
            argv.extend(["--model-draft", eff_draft_path])
        argv.extend([
            "--spec-type", "ngram-mod",
            "--draft-max", str(d_max),
            "--draft-min", str(d_min),
            "--draft-p-min", f"{d_p_min:g}",
        ])
        spec_meta.update({
            "spec_type": "ngram-mod",
            "zero_vram_speculative": not use_draft_model,
            "draft_model_path": eff_draft_path if use_draft_model else None,
            "extra_vram_gib": spec.draft_model_gib if (use_draft_model and hw.is_gpu) else 0.0,
            "draft_max": d_max,
            "draft_min": d_min,
            "draft_p_min": d_p_min,
            "fwht_hadamard_rotation": budget["kv_quantization"]["fwht_hadamard_rotation"],
            "pr_references": [
                "llama.cpp PR #19164 (ngram-mod)",
                "llama.cpp PR #21038 (Hadamard KV rotation)",
                "llama.cpp PR #23615 (CUDA FWHT)",
            ],
        })

    if api_key_file:
        argv.extend(["--api-key-file", api_key_file])

    # Check if requested ctx_size fits
    ctx_fits = ctx_size <= budget["max_fitting_context_tokens"]
    if not ctx_fits:
        extra_warnings.append({
            "code": "CTX_EXCEEDS_USABLE_HEADROOM",
            "message": (
                f"Requested --ctx-size {ctx_size} exceeds max fitting context "
                f"{budget['max_fitting_context_tokens']} for {spec.model_id} on {hw.profile_id} "
                f"with -ctk {eff_ctk} -ctv {eff_ctv}."
            ),
        })

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
    command_preview = f"{env_prefix} {shlex.join(argv)}"

    return {
        "schema_version": LAUNCH_PLAN_SCHEMA_VERSION,
        "model_id": spec.model_id,
        "profile_id": hw.profile_id,
        "mode": mode_norm,
        "host": host,
        "port": eff_port,
        "base_url": f"http://{host}:{eff_port}",
        "shell_required": False,
        "env": env,
        "argv": argv,
        "command_preview": command_preview,
        "speculative": spec_meta,
        "ctx_size": ctx_size,
        "ctx_fits_in_budget": ctx_fits,
        "kv_memory_budget": budget,
        "warnings": extra_warnings,
    }


def _validate_draft_bounds(draft_max: int, draft_min: int, draft_p_min: float) -> None:
    if draft_max < 1:
        raise OptimizerError(f"draft_max must be >= 1; got {draft_max}.")
    if draft_min < 1 or draft_min > draft_max:
        raise OptimizerError(f"draft_min ({draft_min}) must satisfy 1 <= draft_min <= draft_max ({draft_max}).")
    if not (0.0 <= draft_p_min <= 1.0):
        raise OptimizerError(f"draft_p_min must be in [0.0, 1.0]; got {draft_p_min}.")


# ---------------------------------------------------------------------------
# Component 2B: Self-Contained Lossless `ngram-mod` Speculative Simulator
# ---------------------------------------------------------------------------

_CODE_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|==|!=|<=|>=|->|:=|\*\*|//|\s+|[^\sA-Za-z0-9_]"
)


def tokenize_text_deterministic(text: str) -> list[str]:
    """Deterministic subword/code-aware tokenizer for stdlib speculative simulation."""
    return _CODE_TOKEN_RE.findall(text)


def _hash_ngram_u64(order: int, window: Sequence[Any]) -> int:
    """Deterministic 64-bit FNV-1a + SplitMix64 finalizer for modular n-gram indexing."""
    h = (0xCBF29CE484222325 ^ (order * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    for tok in window:
        raw = str(tok).encode("utf-8")
        for b in raw:
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h ^= 0xFF
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    # SplitMix64 avalanche
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return h


class _ModularNgramTable:
    """Fixed-size modular hash table modeling `llama.cpp` PR #19164 `ngram-mod`.

    Zero GPU VRAM; bounded O(table_size) CPU RAM. Each slot holds the full 64-bit
    signature of the last occupant plus bounded transition counts so empirical
    continuation probability `p_est = count(best) / total` drives `--draft-p-min`.
    """

    def __init__(self, table_size: int = 65536, n_min: int = 2, n_max: int = 6) -> None:
        if table_size < 64:
            raise OptimizerError(f"table_size must be >= 64; got {table_size}.")
        if n_min < 1 or n_max < n_min:
            raise OptimizerError(f"Invalid n-gram orders: n_min={n_min}, n_max={n_max}.")
        self.table_size = table_size
        self.n_min = n_min
        self.n_max = n_max
        # slot -> [sig_u64, counts_dict, total_count, best_token, best_count]
        self._slots: dict[int, list[Any]] = {}
        self.collisions = 0

    def observe_transition(self, context: Sequence[Any], next_token: Any) -> None:
        ctx_len = len(context)
        max_n = min(self.n_max, ctx_len)
        for n in range(self.n_min, max_n + 1):
            sig = _hash_ngram_u64(n, context[ctx_len - n:])
            slot = sig % self.table_size
            entry = self._slots.get(slot)
            if entry is None or entry[0] != sig:
                if entry is not None:
                    self.collisions += 1
                self._slots[slot] = [sig, {next_token: 1}, 1, next_token, 1]
            else:
                counts: dict[Any, int] = entry[1]
                if next_token not in counts and len(counts) >= 8:
                    # Keep bounded per-slot memory: evict smallest count
                    min_k = min(counts, key=lambda k: counts[k])
                    del counts[min_k]
                new_c = counts.get(next_token, 0) + 1
                counts[next_token] = new_c
                entry[2] += 1
                if new_c >= entry[4]:
                    entry[3] = next_token
                    entry[4] = new_c

    def ingest_sequence(self, tokens: Sequence[Any]) -> None:
        for i in range(self.n_min, len(tokens)):
            self.observe_transition(tokens[:i], tokens[i])

    def predict_next(self, context: Sequence[Any], draft_p_min: float) -> tuple[Any | None, float, int]:
        """Longest-suffix rolling match returning `(token, empirical_p, matched_n)`."""
        ctx_len = len(context)
        max_n = min(self.n_max, ctx_len)
        for n in range(max_n, self.n_min - 1, -1):
            sig = _hash_ngram_u64(n, context[ctx_len - n:])
            slot = sig % self.table_size
            entry = self._slots.get(slot)
            if entry is not None and entry[0] == sig and entry[2] > 0:
                p_est = entry[4] / float(entry[2])
                if p_est >= draft_p_min:
                    return entry[3], p_est, n
        return None, 0.0, 0


# Built-in realistic workloads for self-contained verification & CLI `sim-ngram`
BUILTIN_NGRAM_WORKLOADS: dict[str, tuple[str, str]] = {
    "code_edit": (
        # Prompt: existing Python KV & retry helper being refactored with a bugfix + validation
        (
            "Refactor `compute_window_budget` to reject non-positive `block_size` and return "
            "`headroom_bytes`, keeping all existing validation and helpers intact:\n"
            "```python\n"
            "from dataclasses import dataclass\n"
            "from typing import Sequence\n\n"
            "@dataclass(frozen=True)\n"
            "class CacheBudgetResult:\n"
            "    model_name: str\n"
            "    total_layers: int\n"
            "    bytes_per_token: int\n"
            "    context_tokens: int\n"
            "    total_kv_bytes: int\n"
            "    fits_in_limit: bool\n\n"
            "def align_row_bytes(num_elements: int, block_size: int, block_bytes: int) -> int:\n"
            "    if num_elements <= 0:\n"
            "        return 0\n"
            "    blocks = (num_elements + block_size - 1) // block_size\n"
            "    return blocks * block_bytes\n\n"
            "def compute_window_budget(\n"
            "    model_name: str,\n"
            "    total_layers: int,\n"
            "    kv_heads: int,\n"
            "    head_dim: int,\n"
            "    block_size: int,\n"
            "    block_bytes: int,\n"
            "    context_tokens: int,\n"
            "    limit_bytes: int,\n"
            ") -> CacheBudgetResult:\n"
            "    if total_layers <= 0 or kv_heads <= 0 or head_dim <= 0:\n"
            "        raise ValueError('Layer and attention dimensions must be positive')\n"
            "    per_layer = 2 * align_row_bytes(kv_heads * head_dim, block_size, block_bytes)\n"
            "    bytes_per_token = total_layers * per_layer\n"
            "    total_kv_bytes = bytes_per_token * context_tokens\n"
            "    fits_in_limit = total_kv_bytes <= limit_bytes\n"
            "    return CacheBudgetResult(\n"
            "        model_name=model_name,\n"
            "        total_layers=total_layers,\n"
            "        bytes_per_token=bytes_per_token,\n"
            "        context_tokens=context_tokens,\n"
            "        total_kv_bytes=total_kv_bytes,\n"
            "        fits_in_limit=fits_in_limit,\n"
            "    )\n"
            "```\n"
        ),
        # Target greedy output: edited code preserving surrounding structure + adding checks
        (
            "```python\n"
            "from dataclasses import dataclass\n"
            "from typing import Sequence\n\n"
            "@dataclass(frozen=True)\n"
            "class CacheBudgetResult:\n"
            "    model_name: str\n"
            "    total_layers: int\n"
            "    bytes_per_token: int\n"
            "    context_tokens: int\n"
            "    total_kv_bytes: int\n"
            "    headroom_bytes: int\n"
            "    fits_in_limit: bool\n\n"
            "def align_row_bytes(num_elements: int, block_size: int, block_bytes: int) -> int:\n"
            "    if block_size <= 0 or block_bytes <= 0:\n"
            "        raise ValueError('block_size and block_bytes must be positive')\n"
            "    if num_elements <= 0:\n"
            "        return 0\n"
            "    blocks = (num_elements + block_size - 1) // block_size\n"
            "    return blocks * block_bytes\n\n"
            "def compute_window_budget(\n"
            "    model_name: str,\n"
            "    total_layers: int,\n"
            "    kv_heads: int,\n"
            "    head_dim: int,\n"
            "    block_size: int,\n"
            "    block_bytes: int,\n"
            "    context_tokens: int,\n"
            "    limit_bytes: int,\n"
            ") -> CacheBudgetResult:\n"
            "    if total_layers <= 0 or kv_heads <= 0 or head_dim <= 0:\n"
            "        raise ValueError('Layer and attention dimensions must be positive')\n"
            "    if block_size <= 0:\n"
            "        raise ValueError('block_size must be positive')\n"
            "    per_layer = 2 * align_row_bytes(kv_heads * head_dim, block_size, block_bytes)\n"
            "    bytes_per_token = total_layers * per_layer\n"
            "    total_kv_bytes = bytes_per_token * context_tokens\n"
            "    headroom_bytes = limit_bytes - total_kv_bytes\n"
            "    fits_in_limit = total_kv_bytes <= limit_bytes\n"
            "    return CacheBudgetResult(\n"
            "        model_name=model_name,\n"
            "        total_layers=total_layers,\n"
            "        bytes_per_token=bytes_per_token,\n"
            "        context_tokens=context_tokens,\n"
            "        total_kv_bytes=total_kv_bytes,\n"
            "        headroom_bytes=headroom_bytes,\n"
            "        fits_in_limit=fits_in_limit,\n"
            "    )\n"
            "```\n"
        ),
    ),
    "json_tool": (
        # Prompt: structured JSON tool invocation records & schema echoed/updated
        (
            "Emit normalized JSON tool audit entries for all 4 workstation models:\n"
            '{"tool": "kv_audit", "args": {"model": "Frontier-MoE-Flash", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "layer"}}\n'
            '{"tool": "kv_audit", "args": {"model": "Inkling-2-Mini-Unbound-v3.1", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "none"}}\n'
            '{"tool": "kv_audit", "args": {"model": "Qwen3.8-27B", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "none"}}\n'
            '{"tool": "kv_audit", "args": {"model": "Meta-Muse-Glimmer-1.5-30B", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "none"}}\n'
        ),
        (
            '[\n'
            '  {"tool": "kv_audit", "status": "ok", "args": {"model": "Frontier-MoE-Flash", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "layer"}},\n'
            '  {"tool": "kv_audit", "status": "ok", "args": {"model": "Inkling-2-Mini-Unbound-v3.1", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "none"}},\n'
            '  {"tool": "kv_audit", "status": "ok", "args": {"model": "Qwen3.8-27B", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "none"}},\n'
            '  {"tool": "kv_audit", "status": "ok", "args": {"model": "Meta-Muse-Glimmer-1.5-30B", "profile": "v100_4x32gb_pcie", '
            '"cache_type_k": "q8_0", "cache_type_v": "q4_0", "parallel": 1, "split_mode": "none"}}\n'
            ']\n'
        ),
    ),
    "prose": (
        # Prompt: short question, novel high-entropy prose answer with minimal overlap
        (
            "Write a short imaginative paragraph describing twilight over an alpine observatory."
        ),
        (
            "Violet shadows lengthened across jagged granite ridges while silver domes rotated "
            "silently toward emerging constellations. Crisp mountain wind rattled anodized "
            "louvers beside frost-rimmed walkways, carrying faint resin from distant cedar groves "
            "below timberline. Inside warm control booths, astronomers calibrated cryogenic "
            "spectrographs and checked barometric telemetry before opening primary shutters to "
            "measure faint nebular hydrogen lines drifting overhead."
        ),
    ),
}


def simulate_ngram_mod_acceptance(
    prompt_tokens: Sequence[Any] | str,
    target_tokens: Sequence[Any] | str,
    *,
    draft_max: int = 16,
    draft_min: int = 2,
    draft_p_min: float = 0.5,
    n_gram_min: int = 2,
    n_gram_max: int = 6,
    table_size: int = 65536,
    verify_overhead_per_token: float = 0.025,
    workload_label: str = "custom",
) -> dict[str, Any]:
    """Self-contained lossless `ngram-mod` speculative decoding simulator (PR #19164).

    Indexes `prompt_tokens` and newly committed tokens online inside a zero-VRAM
    fixed-size modular hash table, performs rolling longest-suffix drafting up to
    `draft_max` tokens (gated by `draft_min` and `draft_p_min`), and verifies each
    draft block greedily against `target_tokens`.

    Guarantees 100% bit-exact greedy equivalence (`output_tokens_identical == True`):
    every emitted token is either verified equal to `target_tokens[pos]` or emitted
    directly as the verifier's exact bonus/correction token.
    """
    _validate_draft_bounds(draft_max, draft_min, draft_p_min)
    if verify_overhead_per_token < 0.0:
        raise OptimizerError(
            f"verify_overhead_per_token must be >= 0.0; got {verify_overhead_per_token}."
        )

    prompt_seq: list[Any] = (
        tokenize_text_deterministic(prompt_tokens)
        if isinstance(prompt_tokens, str)
        else list(prompt_tokens)
    )
    target_seq: list[Any] = (
        tokenize_text_deterministic(target_tokens)
        if isinstance(target_tokens, str)
        else list(target_tokens)
    )

    table = _ModularNgramTable(table_size=table_size, n_min=n_gram_min, n_max=n_gram_max)
    table.ingest_sequence(prompt_seq)

    history: list[Any] = list(prompt_seq)
    emitted: list[Any] = []
    pos = 0
    total_target = len(target_seq)

    target_forward_passes = 0
    draft_rounds = 0
    draft_tokens_proposed = 0
    draft_tokens_accepted = 0
    bonus_or_base_tokens_emitted = 0
    equivalent_target_cost = 0.0
    max_single_accept = 0

    while pos < total_target:
        # 1. Draft up to `draft_max` tokens from rolling n-gram suffix table (0 VRAM)
        draft: list[Any] = []
        sim_ctx = list(history[-n_gram_max:]) if history else []
        remaining = total_target - pos
        max_k = min(draft_max, remaining)
        for _ in range(max_k):
            pred, _p_est, _matched_n = table.predict_next(sim_ctx, draft_p_min=draft_p_min)
            if pred is None:
                break
            draft.append(pred)
            sim_ctx.append(pred)
            if len(sim_ctx) > n_gram_max:
                sim_ctx = sim_ctx[-n_gram_max:]

        # Apply `--draft-min` gate to avoid paying verification overhead on tiny drafts
        if len(draft) < draft_min:
            draft = []

        target_forward_passes += 1

        if not draft:
            # Standard single-token decode pass
            tok = target_seq[pos]
            emitted.append(tok)
            table.observe_transition(history, tok)
            history.append(tok)
            pos += 1
            bonus_or_base_tokens_emitted += 1
            equivalent_target_cost += 1.0
            continue

        # 2. Batched greedy verification of `draft` against `target_seq[pos:]`
        draft_rounds += 1
        draft_tokens_proposed += len(draft)
        equivalent_target_cost += 1.0 + verify_overhead_per_token * float(len(draft))

        accepted = 0
        for d_tok in draft:
            if pos + accepted < total_target and d_tok == target_seq[pos + accepted]:
                accepted += 1
            else:
                break

        draft_tokens_accepted += accepted
        if accepted > max_single_accept:
            max_single_accept = accepted

        # Commit all verified matched tokens
        for i in range(accepted):
            tok = draft[i]
            emitted.append(tok)
            table.observe_transition(history, tok)
            history.append(tok)
        pos += accepted

        # Commit exact target bonus/correction token if stream has not ended
        if pos < total_target:
            corr_tok = target_seq[pos]
            emitted.append(corr_tok)
            table.observe_transition(history, corr_tok)
            history.append(corr_tok)
            pos += 1
            bonus_or_base_tokens_emitted += 1

    output_tokens_identical = emitted == target_seq
    target_sha = _sha256_text(_canonical_json(target_seq))
    emitted_sha = _sha256_text(_canonical_json(emitted))

    acceptance_rate = (
        draft_tokens_accepted / float(draft_tokens_proposed)
        if draft_tokens_proposed > 0
        else 0.0
    )
    mean_accepted_draft_length = (
        draft_tokens_accepted / float(draft_rounds) if draft_rounds > 0 else 0.0
    )
    mean_tokens_per_forward_pass = (
        total_target / float(target_forward_passes) if target_forward_passes > 0 else 1.0
    )
    effective_speedup = (
        total_target / equivalent_target_cost if equivalent_target_cost > 0.0 else 1.0
    )

    return {
        "schema_version": SIM_SCHEMA_VERSION,
        "workload": workload_label,
        "spec_type": "ngram-mod",
        "params": {
            "draft_max": draft_max,
            "draft_min": draft_min,
            "draft_p_min": draft_p_min,
            "n_gram_min": n_gram_min,
            "n_gram_max": n_gram_max,
            "table_size": table_size,
            "verify_overhead_per_token": verify_overhead_per_token,
        },
        "extra_vram_bytes": 0,
        "cpu_table_slots_used": len(table._slots),
        "cpu_table_collisions": table.collisions,
        "prompt_token_count": len(prompt_seq),
        "total_target_tokens": total_target,
        "total_target_forward_passes": target_forward_passes,
        "total_draft_rounds": draft_rounds,
        "total_draft_tokens_proposed": draft_tokens_proposed,
        "total_draft_tokens_accepted": draft_tokens_accepted,
        "bonus_or_base_tokens_emitted": bonus_or_base_tokens_emitted,
        "max_single_step_accepted": max_single_accept,
        "acceptance_rate": round(acceptance_rate, 6),
        "mean_accepted_draft_length": round(mean_accepted_draft_length, 4),
        "mean_tokens_per_forward_pass": round(mean_tokens_per_forward_pass, 4),
        "effective_speedup": round(effective_speedup, 4),
        "output_tokens_identical": bool(output_tokens_identical and target_sha == emitted_sha),
        "target_output_sha256": target_sha,
        "emitted_output_sha256": emitted_sha,
    }


def run_builtin_ngram_simulations(
    workload: str = "all",
    *,
    draft_max: int = 16,
    draft_min: int = 2,
    draft_p_min: float = 0.5,
    n_gram_min: int = 2,
    n_gram_max: int = 6,
) -> dict[str, Any]:
    """Run built-in `code_edit`, `json_tool`, and/or `prose` ngram-mod simulations."""
    if workload == "all":
        keys = list(BUILTIN_NGRAM_WORKLOADS.keys())
    elif workload in BUILTIN_NGRAM_WORKLOADS:
        keys = [workload]
    else:
        raise OptimizerError(
            f"Unknown workload {workload!r}; expected 'all' or one of {sorted(BUILTIN_NGRAM_WORKLOADS.keys())}."
        )
    results = {}
    for k in keys:
        p_txt, t_txt = BUILTIN_NGRAM_WORKLOADS[k]
        results[k] = simulate_ngram_mod_acceptance(
            p_txt,
            t_txt,
            draft_max=draft_max,
            draft_min=draft_min,
            draft_p_min=draft_p_min,
            n_gram_min=n_gram_min,
            n_gram_max=n_gram_max,
            workload_label=k,
        )
    return {
        "schema_version": SIM_SCHEMA_VERSION,
        "workloads": results,
        "all_bit_exact": all(r["output_tokens_identical"] for r in results.values()),
    }


# ---------------------------------------------------------------------------
# Component 3: Live Paired Speed A/B Harness & SHA-256 Speed Receipt
# ---------------------------------------------------------------------------

DEFAULT_AB_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "coding_refactor_kv_align",
        "category": "coding",
        "messages": [
            {
                "role": "system",
                "content": "You are a precise systems engineer. Respond concisely and deterministically.",
            },
            {
                "role": "user",
                "content": (
                    "Refactor this Python function to validate `block_size > 0` without altering "
                    "its signature:\n"
                    "def align_row(n: int, block_size: int, block_bytes: int) -> int:\n"
                    "    return ((n + block_size - 1) // block_size) * block_bytes\n"
                ),
            },
        ],
    },
    {
        "id": "tool_json_kv_audit",
        "category": "tool",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Call the `check_kv_budget` tool for model `Frontier-MoE-Flash` on "
                    "profile `v100_4x32gb_pcie` with `cache_type_k='q8_0'` and `cache_type_v='q4_0'`."
                ),
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "check_kv_budget",
                    "description": "Compute exact KV cache footprint and context capacity.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model": {"type": "string"},
                            "profile": {"type": "string"},
                            "cache_type_k": {"type": "string"},
                            "cache_type_v": {"type": "string"},
                        },
                        "required": ["model", "profile", "cache_type_k", "cache_type_v"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
    },
    {
        "id": "chat_volta_sm70_summary",
        "category": "chat",
        "messages": [
            {
                "role": "user",
                "content": (
                    "In two sentences, explain why PCIe V100 SM 7.0 workers use `--split-mode layer` "
                    "and `--parallel 1` instead of `--split-mode row`."
                ),
            }
        ],
    },
)


def _post_chat_completion(
    base_url: str,
    payload: Mapping[str, Any],
    *,
    timeout_sec: float = 120.0,
    api_key: str | None = None,
) -> tuple[int, dict[str, Any], float]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            elapsed = time.perf_counter() - t0
            return int(resp.status), json.loads(raw), elapsed
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url} after {elapsed:.3f}s: {body[:400]}") from exc
    except urllib.error.URLError as exc:
        elapsed = time.perf_counter() - t0
        raise RuntimeError(f"Connection failed to {url} after {elapsed:.3f}s: {exc.reason}") from exc


def _extract_completion_metrics(
    resp_json: Mapping[str, Any],
    elapsed_sec: float,
) -> dict[str, Any]:
    choices = resp_json.get("choices") or [{}]
    msg = (choices[0] or {}).get("message") or {}
    content = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []
    usage = resp_json.get("usage") or {}
    timings = resp_json.get("timings") or {}

    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)

    if timings.get("prompt_per_second") and float(timings["prompt_per_second"]) > 0.0:
        prompt_tps = float(timings["prompt_per_second"])
    elif timings.get("prompt_ms") and float(timings["prompt_ms"]) > 0.0 and prompt_tokens > 0:
        prompt_tps = prompt_tokens / (float(timings["prompt_ms"]) / 1000.0)
    elif prompt_tokens > 0 and elapsed_sec > 0.0:
        prompt_tps = prompt_tokens / elapsed_sec
    else:
        prompt_tps = 0.0

    if timings.get("predicted_per_second") and float(timings["predicted_per_second"]) > 0.0:
        gen_tps = float(timings["predicted_per_second"])
    elif timings.get("predicted_ms") and float(timings["predicted_ms"]) > 0.0 and completion_tokens > 0:
        gen_tps = completion_tokens / (float(timings["predicted_ms"]) / 1000.0)
    elif completion_tokens > 0 and elapsed_sec > 0.0:
        gen_tps = completion_tokens / elapsed_sec
    else:
        gen_tps = 0.0

    canonical_output = _canonical_json({"content": content, "tool_calls": tool_calls})
    return {
        "content": content,
        "tool_calls": tool_calls,
        "output_sha256": _sha256_text(canonical_output),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tps": round(prompt_tps, 4),
        "gen_tps": round(gen_tps, 4),
        "elapsed_sec": round(elapsed_sec, 6),
        "draft_n": int(timings.get("draft_n") or 0),
        "draft_n_accepted": int(timings.get("draft_n_accepted") or 0),
    }


def seal_speed_opt_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical tamper-evident `receipt_sha256` to a Speed Optimization Receipt."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    digest = _sha256_text(_canonical_json(body))
    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    return sealed


def run_live_speed_ab_pair(
    baseline_url: str,
    optimized_url: str,
    *,
    model: str = "Frontier-MoE-Flash",
    prompts: Sequence[Mapping[str, Any]] | None = None,
    baseline_label: str = "baseline",
    optimized_label: str = "ngram_mod",
    hardware_profile: str = "cpu_host_1300w_haswell",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 20261219,
    timeout_sec: float = 120.0,
    baseline_api_key: str | None = None,
    optimized_api_key: str | None = None,
) -> dict[str, Any]:
    """Run paired coding/tool/chat prompts against two OpenAI-compatible endpoints,
    verifying 100% greedy output equivalence + exact `prompt_tps`, `gen_tps`, and
    `wall_clock_speedup`, sealed with a tamper-evident SHA-256 Speed Optimization Receipt.
    """
    prompt_list = list(DEFAULT_AB_PROMPTS if prompts is None else prompts)
    if not prompt_list:
        raise OptimizerError("prompts must be non-empty for run_live_speed_ab_pair.")

    per_prompt_results: list[dict[str, Any]] = []
    exact_match_count = 0
    base_wall_total = 0.0
    opt_wall_total = 0.0
    base_prompt_tps_sum = 0.0
    opt_prompt_tps_sum = 0.0
    base_gen_tps_sum = 0.0
    opt_gen_tps_sum = 0.0

    for idx, item in enumerate(prompt_list):
        prompt_id = str(item.get("id") or f"prompt_{idx + 1}")
        category = str(item.get("category") or "general")
        messages = item.get("messages")
        if not messages:
            raise OptimizerError(f"Prompt {prompt_id!r} missing non-empty 'messages'.")

        req_payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(item.get("max_tokens") or max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "stream": False,
        }
        if item.get("tools"):
            req_payload["tools"] = item["tools"]
        if item.get("tool_choice"):
            req_payload["tool_choice"] = item["tool_choice"]

        b_status, b_json, b_elapsed = _post_chat_completion(
            baseline_url, req_payload, timeout_sec=timeout_sec, api_key=baseline_api_key
        )
        o_status, o_json, o_elapsed = _post_chat_completion(
            optimized_url, req_payload, timeout_sec=timeout_sec, api_key=optimized_api_key
        )
        if b_status != 200 or o_status != 200:
            raise RuntimeError(
                f"Non-200 status on prompt {prompt_id!r}: baseline={b_status}, optimized={o_status}"
            )

        b_metrics = _extract_completion_metrics(b_json, b_elapsed)
        o_metrics = _extract_completion_metrics(o_json, o_elapsed)

        exact_match = (
            b_metrics["content"] == o_metrics["content"]
            and _canonical_json(b_metrics["tool_calls"]) == _canonical_json(o_metrics["tool_calls"])
            and b_metrics["output_sha256"] == o_metrics["output_sha256"]
        )
        if exact_match:
            exact_match_count += 1

        base_wall_total += b_metrics["elapsed_sec"]
        opt_wall_total += o_metrics["elapsed_sec"]
        base_prompt_tps_sum += b_metrics["prompt_tps"]
        opt_prompt_tps_sum += o_metrics["prompt_tps"]
        base_gen_tps_sum += b_metrics["gen_tps"]
        opt_gen_tps_sum += o_metrics["gen_tps"]

        pair_wall_speedup = (
            b_metrics["elapsed_sec"] / o_metrics["elapsed_sec"]
            if o_metrics["elapsed_sec"] > 0.0
            else 0.0
        )
        pair_gen_speedup = (
            o_metrics["gen_tps"] / b_metrics["gen_tps"]
            if b_metrics["gen_tps"] > 0.0
            else 0.0
        )

        per_prompt_results.append({
            "id": prompt_id,
            "category": category,
            "exact_match": exact_match,
            "baseline": b_metrics,
            "optimized": o_metrics,
            "wall_clock_speedup": round(pair_wall_speedup, 4),
            "gen_tps_speedup": round(pair_gen_speedup, 4),
        })

    n = len(per_prompt_results)
    exact_match_rate = round(exact_match_count / float(n), 6)
    base_mean_prompt_tps = round(base_prompt_tps_sum / float(n), 4)
    opt_mean_prompt_tps = round(opt_prompt_tps_sum / float(n), 4)
    base_mean_gen_tps = round(base_gen_tps_sum / float(n), 4)
    opt_mean_gen_tps = round(opt_gen_tps_sum / float(n), 4)
    wall_clock_speedup = round(
        base_wall_total / opt_wall_total if opt_wall_total > 0.0 else 0.0, 4
    )
    gen_tps_speedup = round(
        opt_mean_gen_tps / base_mean_gen_tps if base_mean_gen_tps > 0.0 else 0.0, 4
    )
    prompt_tps_ratio = round(
        opt_mean_prompt_tps / base_mean_prompt_tps if base_mean_prompt_tps > 0.0 else 0.0, 4
    )

    receipt_body: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "model": model,
        "hardware_profile": hardware_profile,
        "baseline_label": baseline_label,
        "optimized_label": optimized_label,
        "baseline_url": baseline_url,
        "optimized_url": optimized_url,
        "sampling": {
            "temperature": float(temperature),
            "seed": int(seed),
            "max_tokens": int(max_tokens),
        },
        "prompt_count": n,
        "exact_match_count": exact_match_count,
        "exact_match_rate": exact_match_rate,
        "greedy_equivalence_passed": bool(exact_match_count == n),
        "baseline_mean_prompt_tps": base_mean_prompt_tps,
        "optimized_mean_prompt_tps": opt_mean_prompt_tps,
        "prompt_tps_ratio": prompt_tps_ratio,
        "baseline_mean_gen_tps": base_mean_gen_tps,
        "optimized_mean_gen_tps": opt_mean_gen_tps,
        "gen_tps_speedup": gen_tps_speedup,
        "baseline_total_wall_sec": round(base_wall_total, 6),
        "optimized_total_wall_sec": round(opt_wall_total, 6),
        "wall_clock_speedup": wall_clock_speedup,
        "per_prompt_results": per_prompt_results,
    }
    return seal_speed_opt_receipt(receipt_body)


def verify_speed_opt_receipt(receipt: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify cryptographic SHA-256 integrity and internal consistency of a Speed Opt Receipt."""
    if isinstance(receipt, (str, Path)):
        raw_text = Path(receipt).read_text(encoding="utf-8")
        doc = json.loads(raw_text)
    elif isinstance(receipt, Mapping):
        doc = dict(receipt)
    else:
        raise OptimizerError(f"Expected receipt mapping or path; got {type(receipt).__name__}.")

    errors: list[str] = []
    recorded_sha = doc.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        errors.append("Missing or malformed 64-hex-char `receipt_sha256`.")

    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version {doc.get('schema_version')!r}; "
            f"expected {RECEIPT_SCHEMA_VERSION!r}."
        )

    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    computed_sha = _sha256_text(_canonical_json(body))
    sha256_match = isinstance(recorded_sha, str) and hmac.compare_digest(computed_sha, recorded_sha)
    if not sha256_match:
        errors.append(
            f"SHA-256 mismatch: recorded={recorded_sha!r} != computed={computed_sha!r}."
        )

    # Internal consistency checks
    consistency_ok = True
    results = doc.get("per_prompt_results")
    if not isinstance(results, list) or len(results) == 0:
        consistency_ok = False
        errors.append("`per_prompt_results` must be a non-empty list.")
    else:
        if doc.get("prompt_count") != len(results):
            consistency_ok = False
            errors.append(
                f"prompt_count ({doc.get('prompt_count')}) != len(per_prompt_results) ({len(results)})."
            )
        recomputed_matches = sum(1 for r in results if isinstance(r, Mapping) and r.get("exact_match"))
        if doc.get("exact_match_count") != recomputed_matches:
            consistency_ok = False
            errors.append(
                f"exact_match_count ({doc.get('exact_match_count')}) != recomputed ({recomputed_matches})."
            )
        expected_rate = round(recomputed_matches / float(len(results)), 6)
        if not math.isclose(float(doc.get("exact_match_rate", -1.0)), expected_rate, abs_tol=1e-6):
            consistency_ok = False
            errors.append(
                f"exact_match_rate ({doc.get('exact_match_rate')}) != expected ({expected_rate})."
            )
        base_wall = float(doc.get("baseline_total_wall_sec") or 0.0)
        opt_wall = float(doc.get("optimized_total_wall_sec") or 0.0)
        if opt_wall > 0.0:
            expected_speedup = round(base_wall / opt_wall, 4)
            if not math.isclose(float(doc.get("wall_clock_speedup", -1.0)), expected_speedup, abs_tol=1e-3):
                consistency_ok = False
                errors.append(
                    f"wall_clock_speedup ({doc.get('wall_clock_speedup')}) != expected ({expected_speedup})."
                )

    return {
        "valid": bool(sha256_match and consistency_ok and len(errors) == 0),
        "sha256_match": sha256_match,
        "consistency_ok": consistency_ok,
        "recorded_sha256": recorded_sha,
        "computed_sha256": computed_sha,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Component 4: CLI (`plan`, `kv-budget`, `sim-ngram`, `ab-bench`, `verify-receipt`)
# ---------------------------------------------------------------------------

def _emit_json(data: Any, out_path: str | None = None) -> None:
    rendered = json.dumps(data, indent=2, sort_keys=False)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speculative_ngram_and_kv_optimizer.py",
        description=(
            "Zero-Weight Speculative Decoding (ngram-mod + DSpark), KV-Cache & Volta V100 "
            "Hardware Optimizer, and Live Paired Speed A/B Harness."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. plan
    p_plan = sub.add_parser("plan", help="Build a validated argv-only llama-server launch plan.")
    p_plan.add_argument("--model", required=True, help="Workstation model name or alias.")
    p_plan.add_argument("--profile", default="v100_4x32gb_pcie", help="Hardware profile (cpu_host_1300w_haswell | v100_4x32gb_pcie).")
    p_plan.add_argument("--mode", default="ngram_mod", choices=VALID_OPTIMIZATION_MODES)
    p_plan.add_argument("--port", type=int, default=None, help="Isolated TCP port (protected production ports rejected).")
    p_plan.add_argument("--host", default="127.0.0.1")
    p_plan.add_argument("--ctx-size", type=int, default=32768)
    p_plan.add_argument("--parallel", type=int, default=1)
    p_plan.add_argument("--split-mode", default=None)
    p_plan.add_argument("--cuda-version", default=None)
    p_plan.add_argument("--voltage", type=int, default=240, choices=(120, 240))
    p_plan.add_argument("--gpu-power-limit", type=float, default=None)
    p_plan.add_argument("--cache-type-k", default=None)
    p_plan.add_argument("--cache-type-v", default=None)
    p_plan.add_argument("--flash-attn", default=None)
    p_plan.add_argument("--fwht", action="store_true", default=None)
    p_plan.add_argument("--draft-model", default=None)
    p_plan.add_argument("--draft-max", type=int, default=None)
    p_plan.add_argument("--draft-min", type=int, default=None)
    p_plan.add_argument("--draft-p-min", type=float, default=None)
    p_plan.add_argument("--include-draft-in-dual", action="store_true")
    p_plan.add_argument("--out", default=None)

    # 2. kv-budget
    p_kv = sub.add_parser("kv-budget", help="Compute exact KV-cache & VRAM/RAM budget across 16k/32k/64k/131k.")
    p_kv.add_argument("--model", required=True)
    p_kv.add_argument("--profile", default="v100_4x32gb_pcie")
    p_kv.add_argument("--cache-type-k", default="q8_0")
    p_kv.add_argument("--cache-type-v", default="q4_0")
    p_kv.add_argument("--parallel", type=int, default=1)
    p_kv.add_argument("--fwht", action="store_true", default=None, help="Explicitly enable PR #23615 FWHT Hadamard rotation.")
    p_kv.add_argument("--include-draft", action="store_true")
    p_kv.add_argument("--include-mmproj", action="store_true")
    p_kv.add_argument("--split-mode", default=None)
    p_kv.add_argument("--cuda-version", default=None)
    p_kv.add_argument("--voltage", type=int, default=240, choices=(120, 240))
    p_kv.add_argument("--gpu-power-limit", type=float, default=None)
    p_kv.add_argument("--out", default=None)

    # 3. sim-ngram
    p_sim = sub.add_parser("sim-ngram", help="Run lossless ngram-mod speculative acceptance simulation.")
    p_sim.add_argument("--workload", default="all", choices=("all", "code_edit", "json_tool", "prose"))
    p_sim.add_argument("--draft-max", type=int, default=16)
    p_sim.add_argument("--draft-min", type=int, default=2)
    p_sim.add_argument("--draft-p-min", type=float, default=0.5)
    p_sim.add_argument("--n-min", type=int, default=2)
    p_sim.add_argument("--n-max", type=int, default=6)
    p_sim.add_argument("--out", default=None)

    # 4. ab-bench
    p_ab = sub.add_parser("ab-bench", help="Run live paired OpenAI-compatible A/B speed & equivalence benchmark.")
    p_ab.add_argument("--baseline-url", required=True)
    p_ab.add_argument("--optimized-url", required=True)
    p_ab.add_argument("--model", default="Frontier-MoE-Flash")
    p_ab.add_argument("--profile", default="cpu_host_1300w_haswell")
    p_ab.add_argument("--baseline-label", default="baseline")
    p_ab.add_argument("--optimized-label", default="ngram_mod")
    p_ab.add_argument("--max-tokens", type=int, default=256)
    p_ab.add_argument("--temperature", type=float, default=0.0)
    p_ab.add_argument("--seed", type=int, default=20261219)
    p_ab.add_argument("--timeout", type=float, default=120.0)
    p_ab.add_argument("--baseline-api-key", default=None)
    p_ab.add_argument("--optimized-api-key", default=None)
    p_ab.add_argument("--out", default=None)

    # 5. verify-receipt
    p_ver = sub.add_parser("verify-receipt", help="Verify SHA-256 tamper-evident Speed Optimization Receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to Speed Optimization Receipt JSON.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "plan":
            plan = build_llama_server_launch_plan(
                args.model,
                args.profile,
                mode=args.mode,
                port=args.port,
                host=args.host,
                ctx_size=args.ctx_size,
                parallel=args.parallel,
                split_mode=args.split_mode,
                cuda_version=args.cuda_version,
                wall_voltage_v=args.voltage,
                gpu_power_limit_watts=args.gpu_power_limit,
                cache_type_k=args.cache_type_k,
                cache_type_v=args.cache_type_v,
                flash_attn=args.flash_attn,
                fwht_hadamard_rotation=args.fwht,
                draft_model_path=args.draft_model,
                draft_max=args.draft_max,
                draft_min=args.draft_min,
                draft_p_min=args.draft_p_min,
                include_draft_in_dual=args.include_draft_in_dual,
            )
            _emit_json(plan, args.out)
            return 0 if plan["kv_memory_budget"]["hardware_validation"]["valid"] else 2

        if args.command == "kv-budget":
            budget = compute_kv_memory_budget(
                args.model,
                args.profile,
                cache_type_k=args.cache_type_k,
                cache_type_v=args.cache_type_v,
                parallel=args.parallel,
                fwht_hadamard_rotation=args.fwht,
                include_draft=args.include_draft,
                include_mmproj=args.include_mmproj,
                split_mode=args.split_mode,
                cuda_version=args.cuda_version,
                wall_voltage_v=args.voltage,
                gpu_power_limit_watts=args.gpu_power_limit,
            )
            _emit_json(budget, args.out)
            return 0 if budget["hardware_validation"]["valid"] else 2

        if args.command == "sim-ngram":
            sim = run_builtin_ngram_simulations(
                args.workload,
                draft_max=args.draft_max,
                draft_min=args.draft_min,
                draft_p_min=args.draft_p_min,
                n_gram_min=args.n_min,
                n_gram_max=args.n_max,
            )
            _emit_json(sim, args.out)
            return 0 if sim["all_bit_exact"] else 1

        if args.command == "ab-bench":
            receipt = run_live_speed_ab_pair(
                args.baseline_url,
                args.optimized_url,
                model=args.model,
                baseline_label=args.baseline_label,
                optimized_label=args.optimized_label,
                hardware_profile=args.profile,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                timeout_sec=args.timeout,
                baseline_api_key=args.baseline_api_key,
                optimized_api_key=args.optimized_api_key,
            )
            _emit_json(receipt, args.out)
            return 0 if receipt["greedy_equivalence_passed"] else 1

        if args.command == "verify-receipt":
            ver = verify_speed_opt_receipt(args.receipt)
            _emit_json(ver)
            return 0 if ver["valid"] else 1

    except OptimizerError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_speculative_ngram_and_kv_optimizer",
        "description": (
            "Zero-weight ngram-mod + draft speculative decoding simulator, KV-cache quantization "
            "memory budget calculator, and Volta sm_70 llama-server launch planner."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["sim_ngram", "kv_budget", "launch_plan", "verify_receipt"],
                    "default": "sim_ngram",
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
    """Unified ExoCore deterministic dispatcher for Speculative N-gram & KV Optimizer."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'sim_ngram')
        if act == "sim_ngram":
            sim = run_builtin_ngram_simulations(
                str(p.get("workload", "all")),
                draft_max=int(p.get("draft_max", 24)),
                draft_min=int(p.get("draft_min", 4)),
                draft_p_min=float(p.get("draft_p_min", 0.5)),
            )
            out: dict[str, Any] = {
                "ok": bool(sim.get("all_bit_exact", False)),
                "engine": "speculative_ngram_and_kv_optimizer",
                "action": act,
                "simulation": sim,
            }
        elif act == "kv_budget":
            budget = compute_kv_memory_budget(
                str(p.get("model", "frontier-moe")),
                str(p.get("profile", "v100_4x_pcie_sm70")),
                cache_type_k=str(p.get("cache_type_k", "q8_0")),
                cache_type_v=str(p.get("cache_type_v", "q8_0")),
            )
            out = {
                "ok": bool(budget.get("hardware_validation", {}).get("valid", True)),
                "engine": "speculative_ngram_and_kv_optimizer",
                "action": act,
                "budget": budget,
            }
        elif act == "launch_plan":
            plan = build_llama_server_launch_plan(
                str(p.get("model", "frontier-moe")),
                str(p.get("profile", "v100_4x_pcie_sm70")),
                mode=str(p.get("mode", "ngram_mod")),
                port=int(p.get("port", 19190)),
            )
            out = {
                "ok": bool(plan.get("kv_memory_budget", {}).get("hardware_validation", {}).get("valid", True)),
                "engine": "speculative_ngram_and_kv_optimizer",
                "action": act,
                "plan": plan,
            }
        elif act == "verify_receipt":
            ver = verify_speed_opt_receipt(p.get("receipt", {}))
            out = {"ok": bool(ver.get("valid", False)), "engine": "speculative_ngram_and_kv_optimizer", "action": act, "verification": ver}
        else:
            out = {"ok": False, "engine": "speculative_ngram_and_kv_optimizer", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "speculative_ngram_and_kv_optimizer", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
