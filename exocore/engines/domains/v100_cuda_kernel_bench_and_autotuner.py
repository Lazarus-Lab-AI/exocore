#!/usr/bin/env python3
"""Tool #39: Tesla V100 (Volta sm_70) CUDA/PTX Kernel Static Linter, Roofline Autotuner & Numeric Equivalence Oracle.

Inspired by OpenAI+Etched 97% Roofline MLA, Infinigence EvoKernel, and Together Hawkeye,
tailored for Day-1 kernel engineering on 4x NVIDIA Tesla V100 32 GB (Volta sm_70)
with 0% GPU hardware required today and zero `nvcc` dependency.

Pure Python stdlib + NumPy ONLY:
  - ZERO `scipy`, ZERO `torch`, ZERO `subprocess`, ZERO network/SSH calls
  - ZERO `eval` / `exec` / `compile` / `__import__`
  - Strict fail-closed adversarial resilience (`json.dumps(..., allow_nan=False)`,
    strict finite bounds, recursion/size caps, < 5.0s latency guarantee)

Core Components:
  1. Volta `sm_70` CUDA C++ / PTX Static Compatibility & Hazard Auditor (`audit_cuda_sm70_kernel`):
     - Detects unsupported Ampere/Hopper/Blackwell instructions & types with exact 1-based line
       numbers and actionable `sm_70` rewrites: `cp.async`, `ldmatrix`, `wgmma`, `tma`,
       `__nv_bfloat16`/`nv_bfloat16`/`__bf16`, `__nv_fp8`/`fp8_e4m3`/`fp8_e5m2`,
       `mma.sync.aligned.m16n8k16`/`m16n8k8` (suggesting Volta `wmma::mma_sync` /
       `mma.sync.aligned.m8n8k4`), Hopper cluster/Blackwell `tcgen05`, and legacy non-`_sync`
       warp intrinsics incompatible with Volta Independent Thread Scheduling.
     - Detects CUDA `12.9+` allocator/deprecation warnings and CUDA `13.0+` hard Volta removal.
     - Detects shared-memory 32-bank conflict patterns (stride-32/64 indexing & unpadded 2D
       shared arrays -> suggests `+1` float / `+8` half padding or XOR swizzle).
     - Statically parses `#define`/`constexpr` constants and `__shared__` / PTX `.shared`
       allocations to flag `> 96 KiB` Volta SM overflow (ERROR) and `> 48 KiB` opt-in
       carveout requirements (WARNING), plus intra-warp divergence, conditional
       `__syncthreads()` deadlocks, and uncoalesced strided global memory accesses.

  2. Exact Volta `sm_70` Roofline & Tile Autotuner (`autotune_v100_tile_schedule`):
     - Models Tesla V100 SXM2 / PCIe exact hardware specs (`80` SMs, `96 KiB` configurable
       shared memory/SM, `65,536` 32-bit registers/SM, `64` max warps/SM, `900 GB/s` HBM2,
       `125` SXM2 / `112` PCIe TFLOPS FP16 Tensor Core, `15.7` / `14.0` TFLOPS FP32,
       `7.8` / `7.0` TFLOPS FP64, PCIe Gen3 x16 `12.0-15.75 GB/s` inter-GPU no-NVLink).
     - Sweeps `(BM, BN, BK, warps, stages)` tile schedules for `gemm_fp16_wmma`,
       `mla_decode_v100`, `mamba2_ssm_scan_v100`, and `q8_0_matvec_v100`, strictly rejecting
       any config exceeding `96 KiB` shared memory or `65,536` regs/SM, and extracting the
       Pareto frontier ranked by achieved % of Volta roofline.

  3. Pure-NumPy Kernel Numerical Equivalence & Precision Verifier (`verify_kernel_numerics`):
     - Verifies FP32 reference vs simulated Volta FP16 Tensor Core / Q8_0 `__dp4a` / FWHT
       kernels for:
         (a) `mla_decode` (DeepSeek absorbed MLA compressed KV decode, `kv_lora_rank=512`),
         (b) `mamba2_ssm_scan` (Mamba-2 SSD chunked scan vs sequential scan for Nemotron-Cascade-3),
         (c) `q8_0_dot` (exact GGML Q8_0 block-32 + Q8_1 `__dp4a` dot product), and
         (d) `fwht_kv_rotation` (exact orthogonal Fast Walsh-Hadamard KV rotation & outlier suppression).
     - Returns exact `max_abs_err`, `rel_l2_err`, `sqnr_db`, `cosine_similarity`, and `passed`.

  4. OpenAI Tool Schema & Fail-Closed Dispatcher + CLI:
     - `V100_KERNEL_AUTOTUNER_TOOL_SCHEMA`
     - `tool_v100_cuda_kernel_autotuner(mode, params)`
     - `run_v100_cuda_kernel_autotuner(args)`
     - CLI subcommands: `demo`, `audit`, `autotune`, `verify`, `schema`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Protocol Metadata & Strict Safety/Resource Caps
# ---------------------------------------------------------------------------
MODULE_NAME = "v100_cuda_kernel_bench_and_autotuner"
MODULE_VERSION = "1.0.0"
TOOL_NUMBER = 39
SCHEMA_VERSION = "exocore.v100_cuda_kernel_autotuner.v1"

MAX_INPUT_NESTING_DEPTH = 32
MAX_INPUT_NODES = 12_000
MAX_SOURCE_BYTES = 262_144  # 256 KiB cap for static CUDA/PTX audit
MAX_SOURCE_LINES = 8_000
MAX_FINDINGS = 500
MAX_CANDIDATES = 512
MAX_TOP_K = 50

# Numerical verifier strict caps (guaranteed << 1.0s execution in pure NumPy)
MAX_MLA_HEADS = 64
MAX_MLA_SEQ_LEN = 512
MAX_MLA_LORA_RANK = 1024
MAX_MLA_ROPE_DIM = 256

MAX_MAMBA_SEQ_LEN = 512
MAX_MAMBA_HEADS = 32
MAX_MAMBA_HEAD_DIM = 128
MAX_MAMBA_D_STATE = 128

MAX_Q8_ROWS = 256
MAX_Q8_K = 16_384
MAX_Q8_TOTAL_ELEMS = 262_144

MAX_FWHT_ROWS = 256
MAX_FWHT_DIM = 2048
MAX_FWHT_TOTAL_ELEMS = 262_144

SQNR_ZERO_ERROR_CAP_DB = 300.0


# ---------------------------------------------------------------------------
# Official NVIDIA Volta sm_70 Hardware Specifications
# ---------------------------------------------------------------------------
VOLTA_SM70_LIMITS: dict[str, Any] = {
    "arch": "sm_70",
    "arch_name": "Volta",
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
    "warp_alloc_granularity": 4,       # 4 warp schedulers / sub-partitions per SM
    "regs_per_subpartition": 16_384,   # 65,536 / 4
    "smem_alloc_unit_bytes": 256,
    "default_smem_per_block_bytes": 49_152,   # 48 KiB default without opt-in attribute
    "max_smem_per_sm_bytes": 98_304,          # 96 KiB configurable max out of 128 KiB L1/SMEM
    "max_smem_per_block_bytes": 98_304,       # 96 KiB max opt-in per block on sm_70
    "unified_l1_smem_bytes": 131_072,         # 128 KiB unified L1 + shared memory
    "smem_carveout_kb_options": [0, 8, 16, 32, 64, 96],
    "l2_cache_bytes": 6 * 1024 * 1024,        # 6 MiB L2 cache on GV100
    "bf16_native": False,
    "fp8_native": False,
    "fp16_tensor_core_native": True,
    "dp4a_int8_native": True,
    "cuda_recommended_min": "12.6",
    "cuda_recommended_max": "12.8",
    "cuda_deprecation_warn": "12.9",
    "cuda_volta_dropped": "13.0",
}

V100_HARDWARE_SPECS: dict[str, dict[str, Any]] = {
    "v100_sxm2_32gb": {
        "variant": "v100_sxm2_32gb",
        "name": "NVIDIA Tesla V100 SXM2 32GB (Volta sm_70)",
        "arch": "sm_70",
        "num_sms": 80,
        "vram_gib": 32.0,
        "hbm_bw_gbs": 900.0,
        "fp16_tc_tflops": 125.0,
        "fp32_tflops": 15.7,
        "fp64_tflops": 7.8,
        "int8_dp4a_tops": 62.8,
        "pcie_gen3_x16_effective_gbs": 12.0,
        "pcie_gen3_x16_theoretical_gbs": 15.75,
        "has_nvlink": True,
        "nvlink_uni_gbs": 150.0,
        "inter_gpu_no_nvlink_gbs": 12.0,
        "tdp_w": 300.0,
        "max_smem_per_sm_bytes": 98_304,
        "regs_per_sm": 65_536,
        "max_warps_per_sm": 64,
    },
    "v100_pcie_32gb": {
        "variant": "v100_pcie_32gb",
        "name": "NVIDIA Tesla V100 PCIe 32GB (Volta sm_70, No NVLink)",
        "arch": "sm_70",
        "num_sms": 80,
        "vram_gib": 32.0,
        "hbm_bw_gbs": 900.0,
        "fp16_tc_tflops": 112.0,
        "fp32_tflops": 14.0,
        "fp64_tflops": 7.0,
        "int8_dp4a_tops": 56.0,
        "pcie_gen3_x16_effective_gbs": 12.0,
        "pcie_gen3_x16_theoretical_gbs": 15.75,
        "has_nvlink": False,
        "nvlink_uni_gbs": 0.0,
        "inter_gpu_no_nvlink_gbs": 12.0,
        "tdp_w": 250.0,
        "max_smem_per_sm_bytes": 98_304,
        "regs_per_sm": 65_536,
        "max_warps_per_sm": 64,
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

SUPPORTED_WORKLOADS: tuple[str, ...] = (
    "gemm_fp16_wmma",
    "mla_decode_v100",
    "mamba2_ssm_scan_v100",
    "q8_0_matvec_v100",
)

SUPPORTED_NUMERIC_KERNELS: tuple[str, ...] = (
    "mla_decode",
    "mamba2_ssm_scan",
    "q8_0_dot",
    "fwht_kv_rotation",
)


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Finite JSON Sanitization Helpers
# ---------------------------------------------------------------------------
def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_NESTING_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iteratively validate nesting depth, node count, and finite floats (fail-closed)."""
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
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Dictionary keys must be strings, got {type(k).__name__}")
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
        raise ValueError(f"'{name}' must be an integer (bool not allowed), got {type(value).__name__}")
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise ValueError(f"'{name}' ({iv}) must be >= {min_val}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"'{name}' ({iv}) must be <= {max_val}")
    return iv


def _as_strict_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"'{name}' must be a finite number (bool not allowed), got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"'{name}' must be finite, got {value!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"'{name}' ({fv}) must be >= {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"'{name}' ({fv}) must be <= {max_val}")
    return fv


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a boolean, got {type(value).__name__}")
    return value


def _as_strict_str(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
    max_len: int = MAX_SOURCE_BYTES,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    if len(value.encode("utf-8", errors="replace")) > max_len:
        raise ValueError(f"'{name}' exceeds maximum allowed size of {max_len} bytes")
    return value


def _to_json_safe(obj: Any) -> Any:
    """Convert nested structures to strictly finite JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Refusing to emit non-finite float: {fv!r}")
        return fv
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_INPUT_NODES:
            raise ValueError(f"Refusing to serialize oversized array of {obj.size} elements")
        return [_to_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Unsupported non-JSON type in output: {type(obj).__name__}")


def _round6(val: float) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite numeric result encountered: {fv!r}")
    return round(fv, 6)


def _round4(val: float) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite numeric result encountered: {fv!r}")
    return round(fv, 4)


# ---------------------------------------------------------------------------
# Pure Safe Integer Expression Evaluator (Zero eval/exec/compile!)
# ---------------------------------------------------------------------------
_INT_EXPR_TOKEN_RE = re.compile(
    r"\s*(?:(0x[0-9a-fA-F]+|\d+)|([A-Za-z_]\w*)|(<<|>>|[+\-*/()%]))"
)


def _eval_const_int_expr(expr: str, constants: Mapping[str, int]) -> int | None:
    """Safely evaluate simple C/PTX integer dimension expressions without eval()."""
    if not expr or len(expr) > 256:
        return None
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _INT_EXPR_TOKEN_RE.match(expr, pos)
        if m is None:
            return None
        if m.group(1) is not None:
            tokens.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("ID", m.group(2)))
        else:
            tokens.append(("OP", m.group(3)))
        pos = m.end()
    if not tokens:
        return None

    idx = 0

    def peek() -> tuple[str, str] | None:
        return tokens[idx] if idx < len(tokens) else None

    def consume() -> tuple[str, str]:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def parse_shift(depth: int) -> int | None:
        if depth > 16:
            return None
        val = parse_add(depth + 1)
        if val is None:
            return None
        while (t := peek()) is not None and t[0] == "OP" and t[1] in ("<<", ">>"):
            op = consume()[1]
            rhs = parse_add(depth + 1)
            if rhs is None or rhs < 0 or rhs > 30:
                return None
            val = (val << rhs) if op == "<<" else (val >> rhs)
            if abs(val) > 10**12:
                return None
        return val

    def parse_add(depth: int) -> int | None:
        if depth > 16:
            return None
        val = parse_mul(depth + 1)
        if val is None:
            return None
        while (t := peek()) is not None and t[0] == "OP" and t[1] in ("+", "-"):
            op = consume()[1]
            rhs = parse_mul(depth + 1)
            if rhs is None:
                return None
            val = (val + rhs) if op == "+" else (val - rhs)
            if abs(val) > 10**12:
                return None
        return val

    def parse_mul(depth: int) -> int | None:
        if depth > 16:
            return None
        val = parse_unary(depth + 1)
        if val is None:
            return None
        while (t := peek()) is not None and t[0] == "OP" and t[1] in ("*", "/", "%"):
            op = consume()[1]
            rhs = parse_unary(depth + 1)
            if rhs is None:
                return None
            if op == "*":
                val = val * rhs
            elif op == "/":
                if rhs == 0:
                    return None
                val = val // rhs
            else:
                if rhs == 0:
                    return None
                val = val % rhs
            if abs(val) > 10**12:
                return None
        return val

    def parse_unary(depth: int) -> int | None:
        if depth > 16:
            return None
        t = peek()
        if t is None:
            return None
        if t[0] == "OP" and t[1] in ("+", "-"):
            op = consume()[1]
            sub = parse_unary(depth + 1)
            if sub is None:
                return None
            return sub if op == "+" else -sub
        if t[0] == "OP" and t[1] == "(":
            consume()
            sub = parse_shift(depth + 1)
            if sub is None:
                return None
            closing = peek()
            if closing is None or closing != ("OP", ")"):
                return None
            consume()
            return sub
        if t[0] == "NUM":
            consume()
            return int(t[1], 0)
        if t[0] == "ID":
            consume()
            name = t[1]
            if name in constants:
                return constants[name]
            return None
        return None

    result = parse_shift(0)
    if result is None or idx != len(tokens):
        return None
    return result


# ===========================================================================
# Component 1: Volta sm_70 CUDA C++ / PTX Static Compatibility & Hazard Auditor
# ===========================================================================
_CUDA_TYPE_SIZES: dict[str, int] = {
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "short": 2,
    "unsigned short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "__nv_bfloat16": 2,
    "nv_bfloat16": 2,
    "__bf16": 2,
    "float": 4,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "half2": 4,
    "__half2": 4,
    "__nv_bfloat162": 4,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "long long": 8,
    "unsigned long long": 8,
    "float2": 8,
    "int2": 8,
    "uint2": 8,
    "float4": 16,
    "int4": 16,
    "uint4": 16,
    "double2": 16,
}

_PTX_TYPE_SIZES: dict[str, int] = {
    "b8": 1,
    "u8": 1,
    "s8": 1,
    "b16": 2,
    "u16": 2,
    "s16": 2,
    "f16": 2,
    "b32": 4,
    "u32": 4,
    "s32": 4,
    "f32": 4,
    "b64": 8,
    "u64": 8,
    "s64": 8,
    "f64": 8,
}


def _strip_comments_preserve_lines(source: str) -> str:
    """Strip C/C++ `//` and `/* ... */` comments while preserving exact line/column offsets.

    Preserves string literals (`"..."`) intact so inline PTX inside `asm volatile("...")`
    is fully audited without losing any instruction tokens!
    """
    out: list[str] = []
    i = 0
    n = len(source)
    in_str: str | None = None
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch in ('"', "'"):
            in_str = ch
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


def _parse_cuda_version_tuple(version_str: str) -> tuple[int, int] | None:
    m = re.search(r"(\d+)\.(\d+)", version_str)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _extract_const_defs(clean_lines: Sequence[str]) -> dict[str, int]:
    """Extract simple `#define NAME EXPR` and `constexpr int NAME = EXPR;` integer constants."""
    consts: dict[str, int] = {}
    re_define = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+([^\n]+)$")
    re_constexpr = re.compile(
        r"\b(?:constexpr|static\s+const|const)\s+(?:unsigned\s+)?(?:int|size_t|int32_t|uint32_t|long)\s+"
        r"([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for line in clean_lines:
        m = re_define.match(line)
        if m:
            val = _eval_const_int_expr(m.group(2).strip(), consts)
            if val is not None:
                consts[m.group(1)] = val
            continue
        for m2 in re_constexpr.finditer(line):
            val = _eval_const_int_expr(m2.group(2).strip(), consts)
            if val is not None:
                consts[m2.group(1)] = val
    return consts


# Linear-time regex rules (NO catastrophic backtracking!)
_STATIC_LINE_RULES: tuple[dict[str, Any], ...] = (
    # --- Ampere/Hopper/Blackwell Instructions & Data Types (HARD ERRORS) ---
    {
        "rule_id": "SM70_ERR_TMA",
        "severity": "ERROR",
        "category": "unsupported_instruction",
        "min_required_sm": "sm_90",
        "pattern": re.compile(
            r"\b(?:cp\.async\.bulk(?:\.tensor)?|cp\.reduce\.async\.bulk\.tensor|"
            r"tensormap\.replace|prefetch\.tensormap|CUtensorMap|"
            r"cp_async_bulk_tensor\w*|SM90_TMA_(?:LOAD|STORE)\w*|"
            r"TMA_(?:LOAD|STORE|COPY|DESC)\w*|tma_(?:load|store|copy|desc)\w*|"
            r"tma\.(?:load|store)\w*|arrive_tx)\b"
        ),
        "message": (
            "Hopper TMA (Tensor Memory Accelerator) bulk tensor copy instruction/API is "
            "unsupported on Volta sm_70 (requires sm_90+)."
        ),
        "sm70_rewrite": (
            "Replace TMA bulk descriptors with explicit 2D bounds-checked 128-bit vectorized "
            "`float4`/`int4` global loads into register-staged double-buffered `__shared__` "
            "tiles (total <= 96 KiB per SM on sm_70)."
        ),
    },
    {
        "rule_id": "SM70_ERR_CP_ASYNC",
        "severity": "ERROR",
        "category": "unsupported_instruction",
        "min_required_sm": "sm_80",
        "pattern": re.compile(
            r"(?:\bcp\.async(?!\.bulk)\b(?:\.[a-z0-9_]+)*|"
            r"\b(?:cuda::memcpy_async|__pipeline_memcpy_async|__pipeline_commit|"
            r"__pipeline_wait_prior|cuda::pipeline)\b|"
            r"<\s*cuda/pipeline\s*>)"
        ),
        "message": (
            "Ampere asynchronous global-to-shared copy (`cp.async` / `cuda::memcpy_async`) "
            "does not exist on Volta sm_70 (requires sm_80+)."
        ),
        "sm70_rewrite": (
            "Replace `cp.async` with synchronous 128-bit vectorized `float4`/`uint4` global-to-"
            "register loads (`LDG.E.128`) followed by register-to-shared stores (`STS.128`), "
            "double-buffering in registers and overlapping memory fetch with `wmma::mma_sync`."
        ),
    },
    {
        "rule_id": "SM70_ERR_LDMATRIX",
        "severity": "ERROR",
        "category": "unsupported_instruction",
        "min_required_sm": "sm_75",
        "pattern": re.compile(
            r"\b(?:ldmatrix(?:\.[a-z0-9_]+)*|SM75_U(?:32|16)x\d+_LDSM_[NT]|"
            r"ldmatrix_x[124](?:_trans)?)\b"
        ),
        "message": (
            "Turing/Ampere `ldmatrix` shared-memory matrix load instruction is unsupported "
            "on Volta sm_70 (requires sm_75+)."
        ),
        "sm70_rewrite": (
            "Replace `ldmatrix` with Volta-compatible `nvcuda::wmma::load_matrix_sync(frag, smem, ldm)` "
            "or explicit per-lane `LDS.128`/`LDS.64` (`uint4`/`uint2`) shared-memory loads with "
            "`+8` half (`+16` byte) stride padding to stay bank-conflict-free."
        ),
    },
    {
        "rule_id": "SM70_ERR_WGMMA",
        "severity": "ERROR",
        "category": "unsupported_instruction",
        "min_required_sm": "sm_90a",
        "pattern": re.compile(
            r"\b(?:wgmma(?:\.[a-z0-9_]+)*|warpgroup_(?:arrive|commit_batch|wait)|"
            r"SM90_64x\d+x\d+_F\w+_SS|tcgen05(?:\.[a-z0-9_]+)*)\b"
        ),
        "message": (
            "Hopper/Blackwell warpgroup/tensor-memory MMA (`wgmma` / `tcgen05`) is unsupported "
            "on Volta sm_70 (requires sm_90a / sm_100)."
        ),
        "sm70_rewrite": (
            "Replace 128-thread `wgmma` with warp-level Volta `nvcuda::wmma::mma_sync` "
            "(16x16x16 FP16->FP32/FP16) or inline PTX `mma.sync.aligned.m8n8k4.{row,col}."
            "{row,col}.f32.f16.f16.f32` tiled across 4-8 warps per CTA."
        ),
    },
    {
        "rule_id": "SM70_ERR_UNSUPPORTED_MMA_SHAPE",
        "severity": "ERROR",
        "category": "unsupported_instruction",
        "min_required_sm": "sm_80",
        "pattern": re.compile(
            r"\b(?:mma\.sync\.aligned\.(?:m16n8k16|m16n8k8|m16n8k32|m16n8k4|m8n8k16|m8n8k32)"
            r"(?:\.[a-z0-9_]+)*|mma\.sp\.sync(?:\.[a-z0-9_]+)*|"
            r"SM(?:75|80)_16x8x(?:8|16|32)\w*)\b"
        ),
        "message": (
            "Turing/Ampere MMA shape (`m16n8k16` / `m16n8k8` / sparse `mma.sp`) is illegal on "
            "Volta sm_70; Volta Tensor Cores ONLY implement native HMMA.884 (`m8n8k4`)."
        ),
        "sm70_rewrite": (
            "Replace with Volta-native `nvcuda::wmma::mma_sync` (16x16x16 / 32x8x16 / 8x32x16 "
            "FP16->FP32) or Volta-native inline PTX `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`."
        ),
    },
    {
        "rule_id": "SM70_ERR_BF16_UNSUPPORTED",
        "severity": "ERROR",
        "category": "unsupported_type",
        "min_required_sm": "sm_80",
        "pattern": re.compile(
            r"(?:\b(?:__nv_bfloat162?|nv_bfloat162?|__bf16|bfloat16_t|"
            r"__float2bfloat16\w*|__bfloat162float\w*|wmma::precision::bf16)\b|"
            r"cuda_bf16\.h|(?<=\.)bf16\b)"
        ),
        "message": (
            "BFloat16 (`__nv_bfloat16` / `nv_bfloat16` / `__bf16`) has ZERO hardware Tensor Core "
            "or native ALU support on Volta sm_70 (requires sm_80+); causes compile failure or "
            "severe software FP32 emulation slowdown."
        ),
        "sm70_rewrite": (
            "Convert BF16 tensors to IEEE FP16 (`__half` / `__half2`, `<cuda_fp16.h>`) with "
            "FP32 accumulation (`float` accumulators in `wmma::mma_sync`) to run on Volta's "
            "native 112-125 TFLOPS FP16 Tensor Cores."
        ),
    },
    {
        "rule_id": "SM70_ERR_FP8_UNSUPPORTED",
        "severity": "ERROR",
        "category": "unsupported_type",
        "min_required_sm": "sm_89",
        "pattern": re.compile(
            r"(?:\b(?:__nv_fp8(?:x[24])?(?:_e4m3|_e5m2)?|fp8_e4m3|fp8_e5m2|"
            r"float8_e4m3fn|float8_e5m2|__nv_fp4\w*|fp4_e2m1)\b|"
            r"cuda_fp8\.h|(?<=\.)(?:e4m3|e5m2)(?:x2)?\b)"
        ),
        "message": (
            "FP8/FP4 (`__nv_fp8` / `fp8_e4m3` / `fp8_e5m2` / `fp4_e2m1`) hardware formats are "
            "unsupported on Volta sm_70 (requires sm_89 / sm_90 / sm_100)."
        ),
        "sm70_rewrite": (
            "Replace FP8/FP4 hardware paths on sm_70 with GGML `Q8_0` (block-32 int8 + FP16 scale, "
            "using Volta-native `__dp4a`) or IEEE FP16 (`__half` / `__half2`) with FP32 accumulation."
        ),
    },
    {
        "rule_id": "SM70_ERR_HOPPER_CLUSTER",
        "severity": "ERROR",
        "category": "unsupported_instruction",
        "min_required_sm": "sm_90",
        "pattern": re.compile(
            r"\b(?:__cluster_dims__|barrier\.cluster(?:\.[a-z0-9_]+)*|"
            r"cluster\.(?:arrive|wait)|shared::cluster|cudaLaunchAttributeClusterDimension)\b"
        ),
        "message": (
            "Hopper Thread Block Clusters / Distributed Shared Memory (`shared::cluster` / "
            "`__cluster_dims__`) are unsupported on Volta sm_70 (requires sm_90+)."
        ),
        "sm70_rewrite": (
            "Remove cluster annotations and decompose into independent per-SM CTAs communicating "
            "through L2/HBM2 or split-K epilogue reduction."
        ),
    },
    {
        "rule_id": "SM70_ERR_PTX_TARGET_MISMATCH",
        "severity": "ERROR",
        "category": "target_mismatch",
        "min_required_sm": "sm_75+",
        "pattern": re.compile(
            r"(?:\.target\s+sm_(?:75|80|86|87|89|90a?|100a?|120a?)\b|"
            r"-arch=(?:sm|compute)_(?:75|80|86|87|89|90a?|100a?|120a?)\b)"
        ),
        "message": (
            "PTX `.target` or compiler `-arch` targets post-Volta SM (> sm_70), which will fail "
            "to load/execute (`CUDA_ERROR_NO_BINARY_FOR_GPU`) on Tesla V100."
        ),
        "sm70_rewrite": (
            "Pin PTX `.target sm_70` and compile with `-gencode arch=compute_70,code=sm_70` "
            "using CUDA Toolkit 12.6-12.8."
        ),
    },
    {
        "rule_id": "SM70_ERR_LEGACY_WARP_NO_SYNC",
        "severity": "ERROR",
        "category": "volta_its_hazard",
        "min_required_sm": "sm_70",
        "pattern": re.compile(
            r"\b(?:__shfl|__shfl_up|__shfl_down|__shfl_xor|__ballot|__any|__all)\s*\("
        ),
        "message": (
            "Pre-Volta non-`_sync` warp intrinsic is invalid/removed under Volta sm_70 "
            "Independent Thread Scheduling (ITS)."
        ),
        "sm70_rewrite": (
            "Replace with explicit active-mask `_sync` variant: `__shfl_sync(0xffffffff, ...)`, "
            "`__shfl_down_sync(0xffffffff, ...)`, `__shfl_xor_sync(0xffffffff, ...)`, or "
            "`__ballot_sync(0xffffffff, pred)`."
        ),
    },
    # --- CUDA 12.9+ / 13.0+ Volta Deprecation & Allocator Hazards ---
    {
        "rule_id": "SM70_ERR_CUDA13_VOLTA_DROPPED",
        "severity": "ERROR",
        "category": "toolchain_deprecation",
        "min_required_sm": "sm_75+",
        "pattern": re.compile(
            r"(?:\b(?:CUDART_VERSION|CUDA_VERSION)\s*(?:>=|==|>)\s*130\d\d\b|"
            r"\.version\s+(?:9\.\d+|1\d\.\d+)\b|"
            r"\bCUDA[ _-]?13\.\d+\b)"
        ),
        "message": (
            "CUDA 13.0+ / PTX 9.0+ dropped Volta sm_70 architecture support completely."
        ),
        "sm70_rewrite": (
            "Pin CUDA Toolkit to 12.6-12.8 (PTX ISA <= 8.7, recommended CUDA 12.8) and "
            "compile with `-gencode arch=compute_70,code=sm_70`."
        ),
    },
    {
        "rule_id": "SM70_WARN_CUDA129_SM70_ALLOCATOR_HAZARD",
        "severity": "WARNING",
        "category": "toolchain_deprecation",
        "min_required_sm": None,
        "pattern": re.compile(
            r"(?:\b(?:cudaMallocAsync|cudaFreeAsync|cudaMallocFromPoolAsync|"
            r"cudaMemPoolCreate|cudaMemPoolSetAttribute|cudaDeviceSetMemPool)\b|"
            r"\b(?:CUDART_VERSION|CUDA_VERSION)\s*(?:>=|==)\s*12090\b|"
            r"\bCUDA[ _-]?12\.9\b)"
        ),
        "message": (
            "CUDA 12.9+ deprecated Volta sm_70 and stream-ordered pool allocators "
            "(`cudaMallocAsync` / `cudaMemPool*`) trigger known sm_70 OOM/fragmentation hazards."
        ),
        "sm70_rewrite": (
            "Pin CUDA 12.6-12.8 for Volta sm_70 and replace per-step `cudaMallocAsync` with "
            "a pre-allocated persistent VRAM arena (`cudaMalloc` once at startup)."
        ),
    },
)

# Shared-memory declaration patterns
_CUDA_SMEM_DECL_RE = re.compile(
    r"\b__shared__\s+"
    r"(?:alignas\s*\([^)]+\)\s+|volatile\s+)*"
    r"(?P<type>(?:unsigned\s+|signed\s+)?(?:long\s+long|char|short|int|long|float|double|"
    r"__half2?|half2?|__nv_bfloat162?|nv_bfloat162?|__bf16|"
    r"uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|"
    r"float2|float4|int2|int4|uint2|uint4|double2|bool))\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"(?P<dims>(?:\[[^\]]+\])+)"
)

_PTX_SMEM_DECL_RE = re.compile(
    r"\.shared\s+(?:\.align\s+\d+\s+)?\.(?P<ptype>b8|u8|s8|b16|u16|s16|f16|b32|u32|s32|f32|b64|u64|s64|f64)\s+"
    r"(?P<name>[A-Za-z_%$]\w*)\s*\[\s*(?P<count>[^\]]+)\s*\]"
)

_OPTIN_SMEM_ATTR_RE = re.compile(
    r"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*([^)]+)\)"
)

# Indexing & divergence hazard patterns
_TID_TOKEN = r"(?:threadIdx\.x|tid|tx|lane(?:_?id)?)"
_STRIDE_POW2_32_RE = re.compile(
    rf"\b(?P<arr>[A-Za-z_]\w*)\s*\[\s*(?:{_TID_TOKEN}\s*\*\s*(?P<stride>32|64|128|256)\b|"
    rf"(?P<stride2>32|64|128|256)\s*\*\s*{_TID_TOKEN}\b)"
)
_STRIDE_VAR_GLOBAL_RE = re.compile(
    rf"\b(?P<arr>[A-Za-z_]\w*)\s*\[\s*{_TID_TOKEN}\s*\*\s*(?P<stride>[A-Za-z_]\w*|\d+)\b"
)
_WARP_DIV_RE = re.compile(
    rf"\bif\s*\(\s*\(?\s*{_TID_TOKEN}\s*(?:%\s*(?:2|4|8|16)\b|&\s*(?:1|3|7|15)\b)"
)
_WARP_HALF_SPLIT_RE = re.compile(
    rf"\bif\s*\(\s*{_TID_TOKEN}\s*(?:<|<=|>|>=)\s*(?:1|2|4|8|16)\b"
)


def _is_power_of_two_multiple_of(val: int, base: int) -> bool:
    return val > 0 and (val % base == 0)


def audit_cuda_sm70_kernel(
    source: str,
    *,
    cuda_version: str | None = None,
    nvcc_flags: str | Sequence[str] | None = None,
    dynamic_smem_bytes: int = 0,
    kernel_name: str | None = None,
) -> dict[str, Any]:
    """Statically audit CUDA C++ / PTX source for Volta `sm_70` compatibility & hazards."""
    src = _as_strict_str(source, "source", allow_empty=False, max_len=MAX_SOURCE_BYTES)
    dyn_smem = _as_strict_int(dynamic_smem_bytes, "dynamic_smem_bytes", min_val=0, max_val=16 * 1024 * 1024)
    if cuda_version is not None:
        cuda_version = _as_strict_str(cuda_version, "cuda_version", allow_empty=False, max_len=64)
    if kernel_name is not None:
        kernel_name = _as_strict_str(kernel_name, "kernel_name", allow_empty=False, max_len=128)

    flags_str = ""
    if nvcc_flags is not None:
        if isinstance(nvcc_flags, str):
            flags_str = _as_strict_str(nvcc_flags, "nvcc_flags", allow_empty=True, max_len=4096)
        elif isinstance(nvcc_flags, (list, tuple)):
            parts = [_as_strict_str(x, "nvcc_flags[]", allow_empty=True, max_len=256) for x in nvcc_flags[:128]]
            flags_str = " ".join(parts)
        else:
            raise ValueError("'nvcc_flags' must be a string or list of strings")

    raw_lines = src.splitlines()
    if len(raw_lines) > MAX_SOURCE_LINES:
        raise ValueError(f"Source exceeds maximum line count ({MAX_SOURCE_LINES})")

    clean_src = _strip_comments_preserve_lines(src)
    clean_lines = clean_src.splitlines()
    consts = _extract_const_defs(clean_lines)

    findings: list[dict[str, Any]] = []

    def add_finding(
        *,
        rule_id: str,
        severity: str,
        category: str,
        line: int,
        column: int,
        matched_token: str,
        line_text: str,
        min_required_sm: str | None,
        message: str,
        sm70_rewrite: str,
    ) -> None:
        if len(findings) >= MAX_FINDINGS:
            return
        findings.append(
            {
                "rule_id": rule_id,
                "severity": severity,
                "category": category,
                "line": int(line),
                "column": int(column),
                "matched_token": matched_token[:120],
                "line_text": line_text.strip()[:200],
                "min_required_sm": min_required_sm,
                "message": message,
                "sm70_rewrite": sm70_rewrite,
            }
        )

    # 1. Toolchain version & compiler flag checks
    if cuda_version is not None:
        ver_tuple = _parse_cuda_version_tuple(cuda_version)
        if ver_tuple is None:
            raise ValueError(f"Invalid cuda_version '{cuda_version}'; expected 'MAJOR.MINOR' e.g. '12.8'")
        if ver_tuple >= (13, 0):
            add_finding(
                rule_id="SM70_ERR_CUDA13_VOLTA_DROPPED",
                severity="ERROR",
                category="toolchain_deprecation",
                line=1,
                column=1,
                matched_token=f"cuda_version={cuda_version}",
                line_text=f"toolchain: CUDA {cuda_version}",
                min_required_sm="sm_75+",
                message=f"CUDA {cuda_version} dropped Volta sm_70 support completely.",
                sm70_rewrite="Downgrade/pin CUDA Toolkit to 12.6-12.8 (recommended 12.8) for Tesla V100 sm_70.",
            )
        elif ver_tuple == (12, 9):
            add_finding(
                rule_id="SM70_WARN_CUDA129_SM70_ALLOCATOR_HAZARD",
                severity="WARNING",
                category="toolchain_deprecation",
                line=1,
                column=1,
                matched_token=f"cuda_version={cuda_version}",
                line_text=f"toolchain: CUDA {cuda_version}",
                min_required_sm=None,
                message=(
                    "CUDA 12.9 deprecated Volta sm_70 and carries a known sm_70 cudaMalloc / "
                    "allocator OOM hazard."
                ),
                sm70_rewrite="Pin CUDA 12.6-12.8 and avoid per-iteration `cudaMallocAsync` pools on V100.",
            )
        elif ver_tuple < (11, 8):
            add_finding(
                rule_id="SM70_WARN_CUDA_OLD_TOOLCHAIN",
                severity="WARNING",
                category="toolchain_deprecation",
                line=1,
                column=1,
                matched_token=f"cuda_version={cuda_version}",
                line_text=f"toolchain: CUDA {cuda_version}",
                min_required_sm=None,
                message=f"CUDA {cuda_version} is below recommended Volta toolchain baseline (12.6-12.8).",
                sm70_rewrite="Upgrade CUDA Toolkit to 12.6-12.8 for optimal Volta sm_70 codegen.",
            )

    if flags_str:
        m_flag = re.search(
            r"(?:-arch=(?:sm|compute)_(?:75|80|86|87|89|90a?|100a?|120a?)|"
            r"arch=compute_(?:75|80|86|87|89|90a?|100a?|120a?),code=sm_(?:75|80|86|87|89|90a?|100a?|120a?))",
            flags_str,
        )
        if m_flag and "sm_70" not in flags_str:
            add_finding(
                rule_id="SM70_ERR_PTX_TARGET_MISMATCH",
                severity="ERROR",
                category="target_mismatch",
                line=1,
                column=1,
                matched_token=m_flag.group(0),
                line_text=f"nvcc_flags: {flags_str}",
                min_required_sm="sm_75+",
                message=(
                    f"nvcc flags '{m_flag.group(0)}' omit Volta sm_70 SASS/PTX; Tesla V100 "
                    "will fail at launch with CUDA_ERROR_NO_BINARY_FOR_GPU."
                ),
                sm70_rewrite="Compile with `-gencode arch=compute_70,code=sm_70`.",
            )

    # 2. Parse __shared__ / .shared declarations to track static smem bytes & 2D bank conflict risk
    shared_vars: dict[str, dict[str, Any]] = {}
    static_smem_bytes = 0
    has_optin_smem_attr = False
    optin_smem_attr_bytes = 0

    for lineno, cline in enumerate(clean_lines, start=1):
        raw_line = raw_lines[lineno - 1] if lineno - 1 < len(raw_lines) else cline

        # Check explicit opt-in dynamic smem attribute
        for m_opt in _OPTIN_SMEM_ATTR_RE.finditer(cline):
            has_optin_smem_attr = True
            val = _eval_const_int_expr(m_opt.group(1).strip(), consts)
            if val is not None and val > optin_smem_attr_bytes:
                optin_smem_attr_bytes = val

        # Check CUDA C++ __shared__ array declarations
        for m_sm in _CUDA_SMEM_DECL_RE.finditer(cline):
            ctype = re.sub(r"\s+", " ", m_sm.group("type").strip())
            vname = m_sm.group("name")
            dims_raw = re.findall(r"\[([^\]]+)\]", m_sm.group("dims"))
            elem_bytes = _CUDA_TYPE_SIZES.get(ctype, 4)
            dim_vals: list[int] = []
            all_resolved = True
            for d_expr in dims_raw:
                dv = _eval_const_int_expr(d_expr.strip(), consts)
                if dv is None or dv <= 0:
                    all_resolved = False
                    break
                dim_vals.append(dv)
            total_b = elem_bytes
            if all_resolved:
                for dv in dim_vals:
                    total_b *= dv
                static_smem_bytes += total_b
            else:
                total_b = 0

            shared_vars[vname] = {
                "name": vname,
                "type": ctype,
                "elem_bytes": elem_bytes,
                "dims": dim_vals,
                "bytes": total_b,
                "line": lineno,
            }

            # Check 2D+ unpadded power-of-2 bank-conflict layout on __shared__ declaration
            if len(dim_vals) >= 2:
                inner = dim_vals[-1]
                bank_stride_elems = max(1, 128 // elem_bytes)  # 32 for 4B float, 64 for 2B half
                if _is_power_of_two_multiple_of(inner, bank_stride_elems):
                    # Check whether XOR swizzle is used with this variable anywhere in source
                    has_swizzle = bool(
                        re.search(rf"\b{re.escape(vname)}\s*\[[^\]]*\]\s*\[[^\]]*\^", clean_src)
                    )
                    if not has_swizzle:
                        pad_hint = "+1 (e.g. +1 float)" if elem_bytes == 4 else "+8 half (+16B, preserving 128-bit alignment)"
                        add_finding(
                            rule_id="SM70_WARN_SMEM_BANK_CONFLICT",
                            severity="WARNING",
                            category="bank_conflict",
                            line=lineno,
                            column=m_sm.start() + 1,
                            matched_token=m_sm.group(0),
                            line_text=raw_line,
                            min_required_sm=None,
                            message=(
                                f"Shared memory array `{vname}` has unpadded innermost dimension "
                                f"`{inner}` ({inner * elem_bytes} B = multiple of 128 B / 32 banks), "
                                "causing 32-way bank conflicts on column-wise/strided warp reads."
                            ),
                            sm70_rewrite=(
                                f"Pad innermost dimension by {pad_hint} (e.g. `[{inner + (1 if elem_bytes == 4 else 8)}]`), "
                                "or apply XOR swizzle `col ^ ((row & 7) << 3)` on shared-memory accesses."
                            ),
                        )

        # Check PTX .shared declarations
        for m_ptx in _PTX_SMEM_DECL_RE.finditer(cline):
            ptype = m_ptx.group("ptype")
            vname = m_ptx.group("name")
            cnt = _eval_const_int_expr(m_ptx.group("count").strip(), consts)
            elem_bytes = _PTX_TYPE_SIZES.get(ptype, 1)
            total_b = (cnt * elem_bytes) if (cnt is not None and cnt > 0) else 0
            static_smem_bytes += total_b
            shared_vars[vname] = {
                "name": vname,
                "type": f".{ptype}",
                "elem_bytes": elem_bytes,
                "dims": [cnt] if cnt else [],
                "bytes": total_b,
                "line": lineno,
            }

        # Also catch extern __shared__ declarations so var name is recognized as shared memory
        for m_ext in re.finditer(r"\bextern\s+__shared__\s+[A-Za-z_]\w*(?:\s+\w+)?\s+([A-Za-z_]\w*)\s*\[", cline):
            vname = m_ext.group(1)
            if vname not in shared_vars:
                shared_vars[vname] = {"name": vname, "type": "extern", "elem_bytes": 4, "dims": [], "bytes": 0, "line": lineno}

    # 3. Line-by-line pattern scan (instructions, types, bank conflicts, divergence, coalescing)
    cond_branch_depth = 0
    in_thread_cond = False
    thread_cond_brace_depth = 0
    brace_depth = 0

    for lineno, cline in enumerate(clean_lines, start=1):
        raw_line = raw_lines[lineno - 1] if lineno - 1 < len(raw_lines) else cline

        # Apply static instruction/type/deprecation rules
        for rule in _STATIC_LINE_RULES:
            for m in rule["pattern"].finditer(cline):
                add_finding(
                    rule_id=rule["rule_id"],
                    severity=rule["severity"],
                    category=rule["category"],
                    line=lineno,
                    column=m.start() + 1,
                    matched_token=m.group(0),
                    line_text=raw_line,
                    min_required_sm=rule["min_required_sm"],
                    message=rule["message"],
                    sm70_rewrite=rule["sm70_rewrite"],
                )

        # Shared-memory 1D stride-32/64/128/256 bank conflict pattern (`smem[tid * 32]`)
        matched_smem_spans: list[tuple[int, int]] = []
        for m_bc in _STRIDE_POW2_32_RE.finditer(cline):
            arr = m_bc.group("arr")
            stride_val = int(m_bc.group("stride") or m_bc.group("stride2"))
            is_shared_name = (
                arr in shared_vars
                or arr.lower().startswith(("smem", "sh_", "shared", "s_"))
                or "smem" in arr.lower()
            )
            if is_shared_name:
                matched_smem_spans.append((m_bc.start(), m_bc.end()))
                add_finding(
                    rule_id="SM70_WARN_SMEM_BANK_CONFLICT",
                    severity="WARNING",
                    category="bank_conflict",
                    line=lineno,
                    column=m_bc.start() + 1,
                    matched_token=m_bc.group(0),
                    line_text=raw_line,
                    min_required_sm=None,
                    message=(
                        f"Stride-{stride_val} thread-indexed shared memory access `{m_bc.group(0)}` "
                        "maps all 32 warp lanes to the same shared-memory bank (32-way conflict)."
                    ),
                    sm70_rewrite=(
                        f"Add `+1` stride padding (`{arr}[tid * {stride_val + 1}]` for FP32, or "
                        f"`+8` half padding for 128-bit FP16 WMMA) or apply XOR bank swizzle "
                        "`idx ^ (idx >> 5)`."
                    ),
                )

        # Uncoalesced strided global memory access (`gmem[tid * stride]`, excluding shared memory)
        for m_gl in _STRIDE_VAR_GLOBAL_RE.finditer(cline):
            if any(s <= m_gl.start() < e for s, e in matched_smem_spans):
                continue
            arr = m_gl.group("arr")
            stride_tok = m_gl.group("stride")
            is_shared_name = (
                arr in shared_vars
                or arr.lower().startswith(("smem", "sh_", "shared", "s_"))
                or "smem" in arr.lower()
            )
            if is_shared_name:
                continue
            # Ignore small vectorized strides like tid * 2, tid * 4, tid * 8 (float4/vec loads)
            if stride_tok.isdigit() and int(stride_tok) < 16:
                continue
            if stride_tok in ("2", "4", "8", "sizeof"):
                continue
            add_finding(
                rule_id="SM70_WARN_UNCOALESCED_GLOBAL_ACCESS",
                severity="WARNING",
                category="memory_coalescing",
                line=lineno,
                column=m_gl.start() + 1,
                matched_token=m_gl.group(0),
                line_text=raw_line,
                min_required_sm=None,
                message=(
                    f"Thread-strided global memory access `{m_gl.group(0)}` breaks 128-byte HBM2 "
                    "warp coalescing (up to 32x wasted DRAM transactions on V100)."
                ),
                sm70_rewrite=(
                    "Remap `threadIdx.x` to the contiguous innermost column dimension "
                    "(e.g. `arr[row * stride + threadIdx.x]`) or load a coalesced `float4` tile "
                    "into padded `__shared__` memory before transposing."
                ),
            )

        # Intra-warp divergence checks
        m_div = _WARP_DIV_RE.search(cline) or _WARP_HALF_SPLIT_RE.search(cline)
        if m_div:
            add_finding(
                rule_id="SM70_WARN_WARP_DIVERGENCE",
                severity="WARNING",
                category="warp_divergence",
                line=lineno,
                column=m_div.start() + 1,
                matched_token=m_div.group(0),
                line_text=raw_line,
                min_required_sm=None,
                message=(
                    f"Intra-warp divergent branch `{m_div.group(0)}` splits warp execution paths "
                    "and halves SIMD/Tensor Core throughput."
                ),
                sm70_rewrite=(
                    "Partition work at warp granularity (`warp_id = threadIdx.x >> 5`), or use "
                    "branchless predication / `__shfl_xor_sync(0xffffffff, ...)` warp exchanges."
                ),
            )

        # Track thread-dependent conditionals for `__syncthreads()` deadlock check
        if re.search(rf"\bif\s*\([^)]*{_TID_TOKEN}", cline):
            if "{" in cline:
                if not in_thread_cond:
                    in_thread_cond = True
                    thread_cond_brace_depth = brace_depth + 1
                cond_branch_depth += 1
            elif "__syncthreads" in cline:
                add_finding(
                    rule_id="SM70_ERR_CONDITIONAL_SYNCTHREADS",
                    severity="ERROR",
                    category="volta_its_hazard",
                    min_required_sm="sm_70",
                    line=lineno,
                    column=cline.find("__syncthreads") + 1,
                    matched_token="__syncthreads()",
                    line_text=raw_line,
                    message=(
                        "`__syncthreads()` inside a thread-dependent branch causes barrier "
                        "deadlock under Volta sm_70 Independent Thread Scheduling."
                    ),
                    sm70_rewrite=(
                        "Hoist `__syncthreads()` outside thread-dependent branches so every active "
                        "thread in the CTA unconditionally reaches the barrier, or use `__syncwarp(mask)`."
                    ),
                )

        brace_depth += cline.count("{") - cline.count("}")
        if in_thread_cond and "__syncthreads" in cline and not re.search(rf"\bif\s*\([^)]*{_TID_TOKEN}", cline):
            add_finding(
                rule_id="SM70_ERR_CONDITIONAL_SYNCTHREADS",
                severity="ERROR",
                category="volta_its_hazard",
                min_required_sm="sm_70",
                line=lineno,
                column=cline.find("__syncthreads") + 1,
                matched_token="__syncthreads()",
                line_text=raw_line,
                message=(
                    "`__syncthreads()` inside a thread-dependent conditional block risks CTA "
                    "deadlock on Volta sm_70."
                ),
                sm70_rewrite=(
                    "Move `__syncthreads()` to uniform CTA control flow where all threads converge."
                ),
            )
        if in_thread_cond and brace_depth < thread_cond_brace_depth:
            in_thread_cond = False
            cond_branch_depth = max(0, cond_branch_depth - 1)

    # 4. Total Shared Memory Budget Audit (96 KiB Volta hard limit; 48 KiB default limit)
    effective_dyn_smem = max(dyn_smem, optin_smem_attr_bytes)
    total_smem_bytes = static_smem_bytes + effective_dyn_smem
    smem_line = next((v["line"] for v in shared_vars.values() if v["bytes"] > 0), 1)
    smem_line_text = raw_lines[smem_line - 1] if 0 < smem_line <= len(raw_lines) else ""

    if total_smem_bytes > VOLTA_SM70_LIMITS["max_smem_per_sm_bytes"]:
        add_finding(
            rule_id="SM70_ERR_SMEM_EXCEEDS_96KB",
            severity="ERROR",
            category="shared_memory_limit",
            line=smem_line,
            column=1,
            matched_token=f"{total_smem_bytes} bytes > 98304 bytes (96 KiB)",
            line_text=smem_line_text,
            min_required_sm="sm_80",
            message=(
                f"Total per-block shared memory ({total_smem_bytes} bytes = "
                f"{total_smem_bytes / 1024.0:.2f} KiB) exceeds Volta sm_70 hardware maximum "
                "of 98,304 bytes (96 KiB/SM)."
            ),
            sm70_rewrite=(
                "Shrink tile dimensions (BM/BN/BK) or reduce pipeline stages from 3->2 so total "
                "shared memory stays <= 98,304 B (<= 49,152 B for 2 blocks/SM occupancy on V100)."
            ),
        )
    elif (
        total_smem_bytes > VOLTA_SM70_LIMITS["default_smem_per_block_bytes"]
        and not has_optin_smem_attr
    ):
        add_finding(
            rule_id="SM70_WARN_SMEM_NEEDS_OPTIN_48KB",
            severity="WARNING",
            category="shared_memory_limit",
            line=smem_line,
            column=1,
            matched_token=f"{total_smem_bytes} bytes > 49152 bytes (48 KiB default)",
            line_text=smem_line_text,
            min_required_sm=None,
            message=(
                f"Shared memory ({total_smem_bytes} bytes = {total_smem_bytes / 1024.0:.2f} KiB) "
                "exceeds the 48 KiB default per-block limit on Volta sm_70 without opt-in "
                "`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`."
            ),
            sm70_rewrite=(
                "Call `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, "
                f"{total_smem_bytes})` and set `cudaFuncAttributePreferredSharedMemoryCarveout` "
                "to 75% (96 KiB) on V100, or shrink tiles <= 48 KiB for 2 blocks/SM."
            ),
        )

    # Sort deterministically by (line, column, rule_id)
    findings.sort(key=lambda f: (f["line"], f["column"], f["rule_id"]))

    error_count = sum(1 for f in findings if f["severity"] == "ERROR")
    warning_count = sum(1 for f in findings if f["severity"] == "WARNING")
    info_count = sum(1 for f in findings if f["severity"] == "INFO")

    rule_counts: dict[str, int] = {}
    for f in findings:
        rid = f["rule_id"]
        rule_counts[rid] = rule_counts.get(rid, 0) + 1

    compatible_sm70 = error_count == 0
    if error_count > 0:
        verdict = "FAIL"
    elif warning_count > 0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    summary = (
        f"Volta sm_70 audit {verdict}: {error_count} error(s), {warning_count} warning(s) "
        f"across {len(raw_lines)} lines (smem={total_smem_bytes} B / 98304 B max)."
    )

    return {
        "ok": True,
        "mode": "audit_sm70_kernel",
        "kernel_name": kernel_name or "unnamed_kernel",
        "target_arch": "sm_70",
        "cuda_version": cuda_version,
        "compatible_sm70": compatible_sm70,
        "verdict": verdict,
        "lines_scanned": len(raw_lines),
        "estimated_static_smem_bytes": static_smem_bytes,
        "dynamic_smem_bytes": effective_dyn_smem,
        "total_smem_bytes": total_smem_bytes,
        "volta_max_smem_bytes": VOLTA_SM70_LIMITS["max_smem_per_sm_bytes"],
        "shared_arrays_detected": [
            {
                "name": v["name"],
                "type": v["type"],
                "dims": v["dims"],
                "bytes": v["bytes"],
                "line": v["line"],
            }
            for v in sorted(shared_vars.values(), key=lambda x: (x["line"], x["name"]))
        ],
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": info_count,
        "rule_counts": rule_counts,
        "findings": findings,
        "summary": summary,
    }


# ===========================================================================
# Component 2: Exact Volta sm_70 Occupancy, Roofline & Tile Autotuner
# ===========================================================================
def calculate_sm70_occupancy(
    *,
    warps_per_block: int,
    regs_per_thread: int,
    smem_per_block_bytes: int,
    smem_carveout_bytes: int = 98_304,
) -> dict[str, Any]:
    """Exact NVIDIA `cuda_occupancy.h` calculation for Volta `sm_70`."""
    warps = _as_strict_int(warps_per_block, "warps_per_block", min_val=1, max_val=64)
    rpt = _as_strict_int(regs_per_thread, "regs_per_thread", min_val=0, max_val=1024)
    smem_req = _as_strict_int(smem_per_block_bytes, "smem_per_block_bytes", min_val=0, max_val=16 * 1024 * 1024)
    smem_cap = _as_strict_int(smem_carveout_bytes, "smem_carveout_bytes", min_val=0, max_val=98_304)

    max_warps_block = VOLTA_SM70_LIMITS["max_warps_per_block"]
    max_warps_sm = VOLTA_SM70_LIMITS["max_warps_per_sm"]
    max_blocks_sm = VOLTA_SM70_LIMITS["max_blocks_per_sm"]
    regs_per_sm = VOLTA_SM70_LIMITS["regs_per_sm"]
    max_rpt = VOLTA_SM70_LIMITS["max_regs_per_thread"]
    reg_unit = VOLTA_SM70_LIMITS["reg_alloc_unit_size"]
    subpartitions = VOLTA_SM70_LIMITS["warp_alloc_granularity"]
    regs_per_sub = regs_per_sm // subpartitions
    smem_unit = VOLTA_SM70_LIMITS["smem_alloc_unit_bytes"]

    rejection_reasons: list[str] = []
    if warps > max_warps_block:
        rejection_reasons.append("warps_exceeds_32")
    if rpt > max_rpt:
        rejection_reasons.append("regs_per_thread_exceeds_255")

    regs_per_warp = 0 if rpt == 0 else ((rpt * 32 + reg_unit - 1) // reg_unit) * reg_unit
    regs_per_block = regs_per_warp * warps
    if regs_per_block > regs_per_sm:
        rejection_reasons.append("regs_exceeds_65536")

    smem_aligned = 0 if smem_req == 0 else ((smem_req + smem_unit - 1) // smem_unit) * smem_unit
    if smem_aligned > smem_cap:
        rejection_reasons.append("smem_exceeds_96kb")

    if rejection_reasons:
        return {
            "launchable": False,
            "rejection_reasons": rejection_reasons,
            "warps_per_block": warps,
            "threads_per_block": warps * 32,
            "regs_per_thread": rpt,
            "regs_per_warp_aligned": regs_per_warp,
            "regs_per_block": regs_per_block,
            "smem_per_block_aligned": smem_aligned,
            "active_blocks_per_sm": 0,
            "active_warps_per_sm": 0,
            "occupancy_pct": 0.0,
            "limiting_resource": rejection_reasons[0],
            "blocks_by_warps": 0,
            "blocks_by_regs": 0,
            "blocks_by_smem": 0,
            "blocks_by_sm_limit": max_blocks_sm,
        }

    blocks_by_warps = max_warps_sm // warps
    if regs_per_warp == 0:
        blocks_by_regs = max_blocks_sm
    else:
        warps_per_sub = regs_per_sub // regs_per_warp
        max_warps_by_regs = warps_per_sub * subpartitions
        blocks_by_regs = max_warps_by_regs // warps

    blocks_by_smem = max_blocks_sm if smem_aligned == 0 else (smem_cap // smem_aligned)

    active_blocks = min(blocks_by_warps, blocks_by_regs, blocks_by_smem, max_blocks_sm)
    if active_blocks <= 0:
        return {
            "launchable": False,
            "rejection_reasons": ["zero_occupancy"],
            "warps_per_block": warps,
            "threads_per_block": warps * 32,
            "regs_per_thread": rpt,
            "regs_per_warp_aligned": regs_per_warp,
            "regs_per_block": regs_per_block,
            "smem_per_block_aligned": smem_aligned,
            "active_blocks_per_sm": 0,
            "active_warps_per_sm": 0,
            "occupancy_pct": 0.0,
            "limiting_resource": "registers" if blocks_by_regs == 0 else "shared_memory",
            "blocks_by_warps": blocks_by_warps,
            "blocks_by_regs": blocks_by_regs,
            "blocks_by_smem": blocks_by_smem,
            "blocks_by_sm_limit": max_blocks_sm,
        }

    limits_map = {
        "warps": blocks_by_warps,
        "registers": blocks_by_regs,
        "shared_memory": blocks_by_smem,
        "blocks_per_sm": max_blocks_sm,
    }
    tied = [k for k, v in limits_map.items() if v == active_blocks]
    active_warps = active_blocks * warps
    occupancy_pct = 100.0 * active_warps / float(max_warps_sm)

    return {
        "launchable": True,
        "rejection_reasons": [],
        "warps_per_block": warps,
        "threads_per_block": warps * 32,
        "regs_per_thread": rpt,
        "regs_per_warp_aligned": regs_per_warp,
        "regs_per_block": regs_per_block,
        "regs_per_sm_used": regs_per_block * active_blocks,
        "smem_per_block_aligned": smem_aligned,
        "smem_per_sm_used": smem_aligned * active_blocks,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "occupancy_pct": _round4(occupancy_pct),
        "limiting_resource": tied[0],
        "tied_limiting_resources": tied,
        "blocks_by_warps": blocks_by_warps,
        "blocks_by_regs": blocks_by_regs,
        "blocks_by_smem": blocks_by_smem,
        "blocks_by_sm_limit": max_blocks_sm,
    }


def _default_candidates_for_workload(workload: str) -> list[dict[str, int]]:
    """Generate deterministic sweep grid including valid high-roofline & intentionally oversized tiles."""
    cands: list[dict[str, int]] = []
    if workload == "gemm_fp16_wmma":
        for bm in (64, 128, 256):
            for bn in (64, 128, 256):
                if bm == 256 and bn == 256:
                    # Include oversized tile to exercise >96 KiB / >255 reg rejection
                    cands.append({"BM": 256, "BN": 256, "BK": 64, "warps": 8, "stages": 3})
                    continue
                for bk in (16, 32, 64):
                    for warps in (4, 8):
                        for stages in (1, 2, 3):
                            cands.append({"BM": bm, "BN": bn, "BK": bk, "warps": warps, "stages": stages})
    elif workload == "mla_decode_v100":
        for bm in (16, 32, 64):
            for bn in (32, 64, 128):
                for bk in (32, 64, 128):
                    for warps in (4, 8):
                        for stages in (1, 2, 3):
                            cands.append({"BM": bm, "BN": bn, "BK": bk, "warps": warps, "stages": stages})
    elif workload == "mamba2_ssm_scan_v100":
        for bm in (32, 64, 128):
            for bn in (32, 64):
                for bk in (32, 64, 128):
                    for warps in (4, 8, 16):
                        for stages in (1, 2, 3):
                            cands.append({"BM": bm, "BN": bn, "BK": bk, "warps": warps, "stages": stages})
    elif workload == "q8_0_matvec_v100":
        for bm in (1, 2, 4, 8):
            for bn in (8, 16, 32, 64, 128):
                for bk in (128, 256, 512, 1024):
                    for warps in (4, 8, 16):
                        for stages in (1, 2):
                            cands.append({"BM": bm, "BN": bn, "BK": bk, "warps": warps, "stages": stages})
    return cands[:MAX_CANDIDATES]


def _extract_pareto_frontier(valid_results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract non-dominated Pareto configs maximizing (roofline_pct, occupancy_pct, -smem_bytes)."""
    # Sort descending by roofline_pct, then occupancy_pct, then ascending smem
    ordered = sorted(
        valid_results,
        key=lambda r: (-r["roofline_pct"], -r["occupancy_pct"], r["smem_per_block_bytes"]),
    )
    pareto: list[dict[str, Any]] = []
    for cand in ordered:
        dominated = False
        for kept in pareto:
            better_or_eq_all = (
                kept["roofline_pct"] >= cand["roofline_pct"]
                and kept["occupancy_pct"] >= cand["occupancy_pct"]
                and kept["smem_per_block_bytes"] <= cand["smem_per_block_bytes"]
            )
            strictly_better_one = (
                kept["roofline_pct"] > cand["roofline_pct"]
                or kept["occupancy_pct"] > cand["occupancy_pct"]
                or kept["smem_per_block_bytes"] < cand["smem_per_block_bytes"]
            )
            if better_or_eq_all and strictly_better_one:
                dominated = True
                break
        if not dominated:
            pareto.append(cand)
    return pareto


def autotune_v100_tile_schedule(
    workload: str = "gemm_fp16_wmma",
    *,
    gpu_variant: str = "v100_sxm2_32gb",
    problem_shape: Mapping[str, Any] | None = None,
    candidates: Sequence[Mapping[str, Any]] | None = None,
    num_gpus: int = 1,
    split_mode: str = "layer",
    top_k: int = 10,
) -> dict[str, Any]:
    """Sweep Volta `sm_70` tile configs, reject >96KiB smem / >65536 regs, rank Pareto roofline."""
    wl = _as_strict_str(workload, "workload", max_len=64).strip().lower()
    if wl not in SUPPORTED_WORKLOADS:
        raise ValueError(f"Unsupported workload '{workload}'; expected one of {list(SUPPORTED_WORKLOADS)}")

    gv_raw = _as_strict_str(gpu_variant, "gpu_variant", max_len=64).strip().lower()
    gv_key = _GPU_VARIANT_ALIASES.get(gv_raw)
    if gv_key is None:
        raise ValueError(
            f"Unsupported gpu_variant '{gpu_variant}'; expected 'v100_sxm2_32gb' or 'v100_pcie_32gb'"
        )
    hw = V100_HARDWARE_SPECS[gv_key]

    ngpus = _as_strict_int(num_gpus, "num_gpus", min_val=1, max_val=8)
    smode = _as_strict_str(split_mode, "split_mode", max_len=32).strip().lower()
    if smode not in ("layer", "tensor", "row"):
        raise ValueError(f"Unsupported split_mode '{split_mode}'; expected 'layer', 'tensor', or 'row'")
    tk = _as_strict_int(top_k, "top_k", min_val=1, max_val=MAX_TOP_K)

    shape: dict[str, Any] = dict(problem_shape) if problem_shape is not None else {}
    if problem_shape is not None and not isinstance(problem_shape, Mapping):
        raise ValueError("'problem_shape' must be a dict")

    # Resolve workload geometry & theoretical Volta roofline ceiling
    num_sms = hw["num_sms"]
    hbm_bw_gbs = hw["hbm_bw_gbs"]
    l2_bytes = float(VOLTA_SM70_LIMITS["l2_cache_bytes"])

    if wl == "gemm_fp16_wmma":
        M = _as_strict_int(shape.get("M", 4096), "M", min_val=16, max_val=1_048_576)
        N = _as_strict_int(shape.get("N", 4096), "N", min_val=16, max_val=1_048_576)
        K = _as_strict_int(shape.get("K", 4096), "K", min_val=16, max_val=1_048_576)
        resolved_shape = {"M": M, "N": N, "K": K}
        peak_tflops = hw["fp16_tc_tflops"]
        problem_flops = 2.0 * M * N * K
        problem_bytes = 2.0 * (M * K + K * N + M * N)
        allreduce_bytes = float(M * N * 2) if smode in ("tensor", "row") else 0.0

    elif wl == "mla_decode_v100":
        batch = _as_strict_int(shape.get("batch_size", 16), "batch_size", min_val=1, max_val=4096)
        seq_len = _as_strict_int(shape.get("seq_len", 4096), "seq_len", min_val=32, max_val=262_144)
        num_heads = _as_strict_int(shape.get("num_heads", 64), "num_heads", min_val=16, max_val=256)
        kv_lora_rank = _as_strict_int(shape.get("kv_lora_rank", 512), "kv_lora_rank", min_val=64, max_val=2048)
        qk_rope_dim = _as_strict_int(shape.get("qk_rope_head_dim", 64), "qk_rope_head_dim", min_val=16, max_val=256)
        kv_bpe = _as_strict_float(shape.get("kv_bytes_per_elem", 2.0), "kv_bytes_per_elem", min_val=0.5, max_val=4.0)
        resolved_shape = {
            "batch_size": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "kv_lora_rank": kv_lora_rank,
            "qk_rope_head_dim": qk_rope_dim,
            "kv_bytes_per_elem": kv_bpe,
        }
        peak_tflops = hw["fp16_tc_tflops"]
        d_k = kv_lora_rank + qk_rope_dim
        problem_flops = 2.0 * batch * seq_len * num_heads * (d_k + kv_lora_rank)
        kv_cache_bytes = batch * seq_len * d_k * kv_bpe
        q_out_bytes = batch * num_heads * (d_k + kv_lora_rank) * 2.0
        problem_bytes = kv_cache_bytes + q_out_bytes
        allreduce_bytes = float(batch * num_heads * kv_lora_rank * 2) if smode in ("tensor", "row") else 0.0

    elif wl == "mamba2_ssm_scan_v100":
        batch = _as_strict_int(shape.get("batch_size", 8), "batch_size", min_val=1, max_val=1024)
        seq_len = _as_strict_int(shape.get("seq_len", 2048), "seq_len", min_val=32, max_val=131_072)
        num_heads = _as_strict_int(shape.get("num_heads", 64), "num_heads", min_val=4, max_val=256)
        head_dim = _as_strict_int(shape.get("head_dim", 64), "head_dim", min_val=16, max_val=256)
        d_state = _as_strict_int(shape.get("d_state", 128), "d_state", min_val=16, max_val=512)
        ngroups = _as_strict_int(shape.get("ngroups", 8), "ngroups", min_val=1, max_val=num_heads)
        ref_chunk = _as_strict_int(shape.get("ref_chunk_size", 64), "ref_chunk_size", min_val=16, max_val=256)
        resolved_shape = {
            "batch_size": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "d_state": d_state,
            "ngroups": ngroups,
            "ref_chunk_size": ref_chunk,
        }
        peak_tflops = hw["fp16_tc_tflops"]
        # Mamba-2 SSD FLOPs: intra-chunk (CB^T) and (L*CB^T)X + inter-chunk state projection
        intra_flops = 2.0 * batch * num_heads * seq_len * ref_chunk * (d_state + head_dim)
        inter_flops = 4.0 * batch * num_heads * seq_len * d_state * head_dim
        problem_flops = intra_flops + inter_flops
        x_y_bytes = 2.0 * batch * num_heads * seq_len * head_dim * 2.0
        b_c_bytes = 2.0 * batch * ngroups * seq_len * d_state * 2.0
        state_dt_bytes = batch * num_heads * (seq_len * 4.0 + d_state * head_dim * 4.0)
        problem_bytes = x_y_bytes + b_c_bytes + state_dt_bytes
        allreduce_bytes = float(batch * num_heads * seq_len * head_dim * 2) if smode in ("tensor", "row") else 0.0

    else:  # q8_0_matvec_v100
        M = _as_strict_int(shape.get("M", shape.get("batch_size", 1)), "M", min_val=1, max_val=64)
        N = _as_strict_int(shape.get("N", 5120), "N", min_val=32, max_val=262_144)
        K = _as_strict_int(shape.get("K", 14336), "K", min_val=32, max_val=262_144)
        resolved_shape = {"M": M, "N": N, "K": K}
        # Q8_0 uses Volta native dp4a (int8 dot) + FP32 scale accum
        peak_tflops = hw["int8_dp4a_tops"]
        problem_flops = 2.0 * M * N * K
        w_q8_0_bytes = N * K * (34.0 / 32.0)  # Exact GGML block_q8_0: 34B / 32 elems
        x_q8_1_bytes = M * K * (36.0 / 32.0)  # Exact GGML block_q8_1: 36B / 32 elems
        y_bytes = M * N * 2.0
        problem_bytes = w_q8_0_bytes + x_q8_1_bytes + y_bytes
        allreduce_bytes = float(M * N * 2) if smode in ("tensor", "row") else 0.0

    # Roofline ceiling calculation (Williams-Waterman-Patterson)
    ai_flops_per_byte = problem_flops / max(problem_bytes, 1.0)
    ridge_point = (peak_tflops * 1000.0) / hbm_bw_gbs  # FLOPs / Byte
    mem_ceiling_tflops = (ai_flops_per_byte * hbm_bw_gbs) / 1000.0
    roofline_ceiling_tflops = min(peak_tflops, mem_ceiling_tflops)
    roofline_ceiling_bw_gbs = min(hbm_bw_gbs, (peak_tflops * 1000.0) / max(ai_flops_per_byte, 1e-12))
    bottleneck_regime = "compute_bound" if ai_flops_per_byte >= ridge_point else "memory_bound"

    # Build candidate list
    if candidates is not None:
        if not isinstance(candidates, (list, tuple)) or len(candidates) == 0:
            raise ValueError("'candidates' must be a non-empty list of tile dicts")
        if len(candidates) > MAX_CANDIDATES:
            raise ValueError(f"'candidates' count ({len(candidates)}) exceeds cap ({MAX_CANDIDATES})")
        cand_list: list[dict[str, int]] = []
        for idx, c in enumerate(candidates):
            if not isinstance(c, Mapping):
                raise ValueError(f"candidates[{idx}] must be a dict")
            item: dict[str, int] = {
                "BM": _as_strict_int(c.get("BM"), f"candidates[{idx}].BM", min_val=1, max_val=2048),
                "BN": _as_strict_int(c.get("BN"), f"candidates[{idx}].BN", min_val=1, max_val=2048),
                "BK": _as_strict_int(c.get("BK"), f"candidates[{idx}].BK", min_val=1, max_val=4096),
                "warps": _as_strict_int(c.get("warps"), f"candidates[{idx}].warps", min_val=1, max_val=64),
                "stages": _as_strict_int(c.get("stages", 2), f"candidates[{idx}].stages", min_val=1, max_val=8),
            }
            if c.get("regs_per_thread") is not None:
                item["regs_per_thread"] = _as_strict_int(
                    c["regs_per_thread"], f"candidates[{idx}].regs_per_thread", min_val=0, max_val=1024
                )
            if c.get("smem_bytes") is not None:
                item["smem_bytes"] = _as_strict_int(
                    c["smem_bytes"], f"candidates[{idx}].smem_bytes", min_val=0, max_val=16 * 1024 * 1024
                )
            cand_list.append(item)
    else:
        cand_list = _default_candidates_for_workload(wl)

    valid_results: list[dict[str, Any]] = []
    rejected_samples: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}

    def record_rejection(cfg: dict[str, int], reasons: list[str], smem_b: int, rpt: int) -> None:
        for r in reasons:
            rejection_counts[r] = rejection_counts.get(r, 0) + 1
        if len(rejected_samples) < 25:
            rejected_samples.append(
                {
                    **cfg,
                    "smem_per_block_bytes": smem_b,
                    "regs_per_thread": rpt,
                    "rejection_reasons": reasons,
                }
            )

    for cfg in cand_list:
        BM = cfg["BM"]
        BN = cfg["BN"]
        BK = cfg["BK"]
        warps = cfg["warps"]
        stages = cfg["stages"]
        threads = warps * 32

        # Workload-specific alignment, shared-memory, register, and roofline model
        align_errs: list[str] = []
        if wl == "gemm_fp16_wmma":
            if BM % 16 != 0 or BN % 16 != 0 or BK % 16 != 0:
                align_errs.append("alignment_invalid_wmma_16")
            pad = 8  # +16 bytes bank-conflict-free 128-bit alignment for FP16 WMMA
            smem_bytes = stages * (BM * (BK + pad) * 2 + BK * (BN + pad) * 2)
            acc_regs = math.ceil((BM * BN) / threads)
            frag_regs = math.ceil(((BM + BN) * 16) / threads)
            overhead_regs = 24 + 4 * max(0, stages - 1)
            rpt = acc_regs + frag_regs + overhead_regs

        elif wl == "mla_decode_v100":
            if BM % 16 != 0 or BN % 16 != 0 or BK % 16 != 0:
                align_errs.append("alignment_invalid_wmma_16")
            pad = 8
            smem_q = BM * (BK + pad) * 2
            smem_kv = stages * BN * (BK + pad) * 2
            smem_scores = BM * (BN + 1) * 4  # FP32 online softmax tile
            smem_bytes = smem_q + smem_kv + smem_scores
            acc_regs = math.ceil((BM * min(BK, 64)) / threads) + math.ceil((BM * BN) / (threads * 2))
            frag_regs = math.ceil(((BM + BN) * 16) / threads)
            softmax_regs = 22 + 4 * max(0, stages - 1)
            rpt = acc_regs + frag_regs + softmax_regs

        elif wl == "mamba2_ssm_scan_v100":
            if BM % 16 != 0 or BN % 16 != 0 or BK % 16 != 0:
                align_errs.append("alignment_invalid_wmma_16")
            pad = 8
            smem_x = BM * (BN + pad) * 2
            smem_bc = stages * 2 * BM * (BK + pad) * 2
            smem_state = BN * (BK + 1) * 4  # FP32 recurrent SSM state
            smem_bytes = smem_x + smem_bc + smem_state
            state_regs = math.ceil((BN * BK) / threads)
            frag_regs = math.ceil(((BM + BN + BK) * 8) / threads)
            decay_regs = 24 + 4 * max(0, stages - 1)
            rpt = state_regs + frag_regs + decay_regs

        else:  # q8_0_matvec_v100
            if BK % 32 != 0:
                align_errs.append("alignment_invalid_q8_block32")
            # Shared memory: input x (Q8_1) + staged W_q8_0 block tile + warp reduction scratch
            smem_x = stages * BM * (BK + (BK // 32) * 4)
            smem_w = stages * BN * ((BK // 32) * 34)
            smem_red = warps * BN * 4
            smem_bytes = smem_x + smem_w + smem_red
            acc_regs = math.ceil((BM * BN) / warps) + 4
            load_regs = 18 + 3 * max(0, stages - 1)
            rpt = acc_regs + load_regs

        if "smem_bytes" in cfg:
            smem_bytes = cfg["smem_bytes"]
        if "regs_per_thread" in cfg:
            rpt = cfg["regs_per_thread"]

        if align_errs:
            record_rejection(cfg, align_errs, smem_bytes, rpt)
            continue

        occ = calculate_sm70_occupancy(
            warps_per_block=warps,
            regs_per_thread=rpt,
            smem_per_block_bytes=smem_bytes,
            smem_carveout_bytes=VOLTA_SM70_LIMITS["max_smem_per_sm_bytes"],
        )
        if not occ["launchable"]:
            record_rejection(cfg, occ["rejection_reasons"], smem_bytes, rpt)
            continue

        active_blocks_sm = occ["active_blocks_per_sm"]
        active_warps_sm = occ["active_warps_per_sm"]
        concurrent_blocks = active_blocks_sm * num_sms

        # Pipeline & microarchitectural efficiency model (strictly <= 0.97 ceiling)
        stage_eff = {1: 0.78, 2: 0.955, 3: 0.97}.get(stages, 0.965)

        if wl == "gemm_fp16_wmma":
            M_p, N_p, K_p = resolved_shape["M"], resolved_shape["N"], resolved_shape["K"]
            num_tiles = math.ceil(M_p / BM) * math.ceil(N_p / BN)
            waves = math.ceil(num_tiles / concurrent_blocks)
            wave_eff = num_tiles / (waves * concurrent_blocks)
            # Volta has 4 SM sub-partitions; saturates HMMA issue at >=16 active warps/SM
            warp_issue_eff = min(1.0, active_warps_sm / 16.0)
            wmma_tiles_per_cta = (BM // 16) * (BN // 16)
            warp_util_eff = min(1.0, wmma_tiles_per_cta / float(warps))
            # Tile data reuse & L2 cache hit amplification
            tile_ai = (BM * BN) / float(BM + BN)
            l2_working_set = float(min(num_tiles, concurrent_blocks) * (BM * BK + BK * BN) * 2)
            l2_reuse_mult = 1.0 + 1.8 * min(1.0, l2_bytes / max(l2_working_set, 1.0))
            eff_tile_ai = min(ai_flops_per_byte, tile_ai * l2_reuse_mult)
            compute_eff = 0.97 * stage_eff * warp_issue_eff * warp_util_eff * (0.35 + 0.65 * wave_eff)
            mem_eff = 0.95 * stage_eff * min(1.0, active_warps_sm / 16.0) * (0.4 + 0.6 * wave_eff)
            ach_tflops_compute = peak_tflops * compute_eff
            ach_tflops_mem = (eff_tile_ai * hbm_bw_gbs * mem_eff) / 1000.0
            achieved_tflops = min(ach_tflops_compute, ach_tflops_mem, roofline_ceiling_tflops * 0.97)
            achieved_bw_gbs = min(hbm_bw_gbs * 0.97, (achieved_tflops * 1000.0) / max(ai_flops_per_byte, 1e-12))

        elif wl == "mla_decode_v100":
            B_p = resolved_shape["batch_size"]
            S_p = resolved_shape["seq_len"]
            H_p = resolved_shape["num_heads"]
            d_k_p = resolved_shape["kv_lora_rank"] + resolved_shape["qk_rope_head_dim"]
            kv_bpe_p = resolved_shape["kv_bytes_per_elem"]
            head_tiles = math.ceil(H_p / BM)
            base_ctas = B_p * head_tiles
            # FlashMLA split-K across seq_len to saturate all 80 Volta SMs
            max_splits = max(1, S_p // BN)
            split_k = min(max_splits, max(1, math.ceil(concurrent_blocks / max(base_ctas, 1))))
            num_tiles = base_ctas * split_k
            waves = math.ceil(num_tiles / concurrent_blocks)
            wave_eff = num_tiles / (waves * concurrent_blocks)
            # Head sharing factor: if BM < H, c_KV is re-read head_tiles times (penalizes small BM!)
            head_reuse_eff = min(1.0, float(min(BM, H_p)) / float(H_p))
            # Effective KV traffic includes head-tile re-reads when BM < num_heads, softened by L2 cache
            kv_re_read_factor = 1.0 + (head_tiles - 1) * max(0.15, 1.0 - min(0.8, l2_bytes / max(problem_bytes, 1.0)))
            # Split-K reduction overhead (tiny when split_k <= 16)
            split_overhead = 1.0 / (1.0 + 0.008 * max(0, split_k - 1))
            warp_issue_eff = min(1.0, active_warps_sm / 16.0)
            bk_eff = min(1.0, BK / 64.0) * 0.12 + 0.88
            mem_eff = (0.965 * stage_eff * warp_issue_eff * (0.45 + 0.55 * wave_eff) * split_overhead * bk_eff) / kv_re_read_factor
            compute_eff = 0.96 * stage_eff * warp_issue_eff * (0.45 + 0.55 * wave_eff) * split_overhead * (0.7 + 0.3 * head_reuse_eff)
            ach_tflops_mem = (ai_flops_per_byte * hbm_bw_gbs * min(0.97, mem_eff)) / 1000.0
            ach_tflops_compute = peak_tflops * min(0.97, compute_eff)
            achieved_tflops = min(ach_tflops_mem, ach_tflops_compute, roofline_ceiling_tflops * 0.97)
            achieved_bw_gbs = min(hbm_bw_gbs * 0.97, (achieved_tflops * 1000.0) / max(ai_flops_per_byte, 1e-12))

        elif wl == "mamba2_ssm_scan_v100":
            B_p = resolved_shape["batch_size"]
            S_p = resolved_shape["seq_len"]
            H_p = resolved_shape["num_heads"]
            P_p = resolved_shape["head_dim"]
            N_s = resolved_shape["d_state"]
            num_tiles = B_p * H_p * math.ceil(P_p / BN) * math.ceil(N_s / BK)
            waves = math.ceil(num_tiles / concurrent_blocks)
            wave_eff = num_tiles / (waves * concurrent_blocks)
            # Chunk size BM balances intra-chunk TC utilization vs quadratic chunk overhead
            chunk_tc_eff = min(1.0, BM / 64.0) * 0.20 + 0.80
            state_tile_eff = min(1.0, (BN * BK) / float(64 * 64)) * 0.18 + 0.82
            warp_issue_eff = min(1.0, active_warps_sm / 16.0)
            compute_eff = 0.95 * stage_eff * warp_issue_eff * chunk_tc_eff * state_tile_eff * (0.4 + 0.6 * wave_eff)
            mem_eff = 0.94 * stage_eff * min(1.0, active_warps_sm / 16.0) * (0.45 + 0.55 * wave_eff)
            ach_tflops_compute = peak_tflops * min(0.96, compute_eff)
            ach_tflops_mem = (ai_flops_per_byte * hbm_bw_gbs * min(0.96, mem_eff)) / 1000.0
            achieved_tflops = min(ach_tflops_compute, ach_tflops_mem, roofline_ceiling_tflops * 0.96)
            achieved_bw_gbs = min(hbm_bw_gbs * 0.96, (achieved_tflops * 1000.0) / max(ai_flops_per_byte, 1e-12))

        else:  # q8_0_matvec_v100
            M_p, N_p, K_p = resolved_shape["M"], resolved_shape["N"], resolved_shape["K"]
            row_tiles = math.ceil(N_p / BN)
            batch_tiles = math.ceil(M_p / BM)
            num_tiles = row_tiles * batch_tiles
            waves = math.ceil(num_tiles / concurrent_blocks)
            wave_eff = num_tiles / (waves * concurrent_blocks)
            # Memory-bound HBM2 streaming efficiency benefits from high occupancy (>=32 warps/SM)
            occ_bw_eff = min(1.0, active_warps_sm / 32.0) * 0.30 + 0.70
            # Coalescing efficiency: BK >= 256 allows clean 128-bit LDG bursts across warp
            coal_eff = 0.97 if BK >= 256 else 0.89
            # Waste penalty if BM > M_p
            batch_eff = min(1.0, M_p / float(BM))
            batch_penalty = 0.85 + 0.15 * batch_eff
            bw_eff = min(0.95, 0.95 * stage_eff * occ_bw_eff * coal_eff * batch_penalty * (0.45 + 0.55 * wave_eff))
            achieved_bw_gbs = min(hbm_bw_gbs * 0.95, hbm_bw_gbs * bw_eff)
            achieved_tflops = min(
                roofline_ceiling_tflops * 0.95,
                (achieved_bw_gbs * ai_flops_per_byte) / 1000.0,
            )

        roofline_pct = 100.0 * achieved_tflops / max(roofline_ceiling_tflops, 1e-12)
        roofline_pct = min(100.0, max(0.0, roofline_pct))
        latency_ms = (problem_flops / max(achieved_tflops * 1e12, 1e-12)) * 1000.0

        valid_results.append(
            {
                "BM": BM,
                "BN": BN,
                "BK": BK,
                "warps": warps,
                "stages": stages,
                "threads_per_block": threads,
                "smem_per_block_bytes": occ["smem_per_block_aligned"],
                "smem_per_sm_used_bytes": occ["smem_per_sm_used"],
                "regs_per_thread": rpt,
                "regs_per_block": occ["regs_per_block"],
                "regs_per_sm_used": occ["regs_per_sm_used"],
                "active_blocks_per_sm": active_blocks_sm,
                "active_warps_per_sm": active_warps_sm,
                "occupancy_pct": occ["occupancy_pct"],
                "limiting_resource": occ["limiting_resource"],
                "achieved_tflops": _round4(achieved_tflops),
                "achieved_bw_gbs": _round4(achieved_bw_gbs),
                "roofline_pct": _round4(roofline_pct),
                "estimated_latency_ms": _round6(latency_ms),
            }
        )

    valid_results.sort(
        key=lambda r: (-r["roofline_pct"], -r["occupancy_pct"], r["smem_per_block_bytes"])
    )
    pareto_frontier = _extract_pareto_frontier(valid_results)
    best_config = valid_results[0] if valid_results else None

    # Multi-GPU PCIe Gen3 x16 (no-NVLink) vs NVLink AllReduce overhead analysis
    multi_gpu_analysis: dict[str, Any] = {
        "num_gpus": ngpus,
        "split_mode": smode,
        "has_nvlink": hw["has_nvlink"],
        "inter_gpu_link_gbs": hw["nvlink_uni_gbs"] if hw["has_nvlink"] else hw["pcie_gen3_x16_effective_gbs"],
        "pcie_gen3_x16_gbs_range": [
            hw["pcie_gen3_x16_effective_gbs"],
            hw["pcie_gen3_x16_theoretical_gbs"],
        ],
        "allreduce_bytes_per_layer": allreduce_bytes if ngpus > 1 else 0.0,
        "allreduce_latency_ms": 0.0,
        "recommended_split_mode": "layer" if (ngpus > 1 and not hw["has_nvlink"]) else smode,
    }
    if ngpus > 1 and smode in ("tensor", "row") and allreduce_bytes > 0.0:
        # Ring AllReduce transfers 2 * (P - 1) / P * bytes over slowest inter-GPU link
        ring_factor = 2.0 * (ngpus - 1) / float(ngpus)
        link_gbs = hw["nvlink_uni_gbs"] if hw["has_nvlink"] else hw["pcie_gen3_x16_effective_gbs"]
        ar_ms = ((ring_factor * allreduce_bytes) / (link_gbs * 1e9)) * 1000.0
        multi_gpu_analysis["allreduce_latency_ms"] = _round6(ar_ms)
        if not hw["has_nvlink"]:
            multi_gpu_analysis["pcie_no_nvlink_warning"] = (
                f"{ngpus}x Tesla V100 PCIe lacks NVLink (PCIe Gen3 x16 12-15.75 GB/s); "
                f"tensor-parallel Ring AllReduce adds {ar_ms:.4f} ms/op. Prefer `--split-mode layer` "
                "(pipeline parallelism) over tensor parallelism on PCIe V100."
            )

    return {
        "ok": True,
        "mode": "autotune_v100_tiles",
        "workload": wl,
        "gpu_spec": dict(hw),
        "problem_shape": resolved_shape,
        "roofline_model": {
            "problem_flops": _round4(problem_flops),
            "problem_bytes": _round4(problem_bytes),
            "arithmetic_intensity_flops_per_byte": _round4(ai_flops_per_byte),
            "hardware_ridge_point_flops_per_byte": _round4(ridge_point),
            "bottleneck_regime": bottleneck_regime,
            "peak_compute_tflops": peak_tflops,
            "peak_hbm_bw_gbs": hbm_bw_gbs,
            "roofline_ceiling_tflops": _round4(roofline_ceiling_tflops),
            "roofline_ceiling_bw_gbs": _round4(roofline_ceiling_bw_gbs),
        },
        "sweep_summary": {
            "total_candidates": len(cand_list),
            "valid_count": len(valid_results),
            "rejected_count": len(cand_list) - len(valid_results),
            "pareto_count": len(pareto_frontier),
            "rejection_counts": rejection_counts,
        },
        "best_config": best_config,
        "pareto_frontier": pareto_frontier[:tk],
        "top_configs": valid_results[:tk],
        "rejected_samples": rejected_samples,
        "multi_gpu_analysis": multi_gpu_analysis,
    }


# ===========================================================================
# Component 3: Pure-NumPy Kernel Numerical Equivalence & Precision Verifier
# ===========================================================================
def _compute_numeric_metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    """Compute exact float64 numerical discrepancy metrics between ref and candidate arrays."""
    r64 = np.asarray(ref, dtype=np.float64)
    c64 = np.asarray(cand, dtype=np.float64)
    if r64.shape != c64.shape:
        raise ValueError(f"Shape mismatch: ref {r64.shape} vs cand {c64.shape}")
    if r64.size == 0:
        raise ValueError("Cannot compute error metrics on empty arrays")
    if not (np.all(np.isfinite(r64)) and np.all(np.isfinite(c64))):
        raise ValueError("Non-finite values detected during numerical verification")

    diff = c64 - r64
    max_abs_err = float(np.max(np.abs(diff)))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ref_l2 = float(np.linalg.norm(r64))
    cand_l2 = float(np.linalg.norm(c64))
    diff_l2 = float(np.linalg.norm(diff))
    rel_l2_err = 0.0 if (ref_l2 == 0.0 and diff_l2 == 0.0) else (diff_l2 / max(ref_l2, 1e-30))

    sig_pow = float(np.sum(r64 * r64))
    noise_pow = float(np.sum(diff * diff))
    if noise_pow == 0.0:
        sqnr_db = SQNR_ZERO_ERROR_CAP_DB
    elif sig_pow == 0.0:
        sqnr_db = 0.0
    else:
        sqnr_db = max(-SQNR_ZERO_ERROR_CAP_DB, min(SQNR_ZERO_ERROR_CAP_DB, 10.0 * math.log10(sig_pow / noise_pow)))

    denom = max(ref_l2, 1e-30) * max(cand_l2, 1e-30)
    cos_sim = 1.0 if (ref_l2 == 0.0 and cand_l2 == 0.0) else float(np.dot(r64.ravel(), c64.ravel()) / denom)
    cos_sim = max(-1.0, min(1.0, cos_sim))

    return {
        "max_abs_err": float(max_abs_err),
        "mae": float(mae),
        "rmse": float(rmse),
        "rel_l2_err": float(rel_l2_err),
        "sqnr_db": _round4(sqnr_db),
        "cosine_similarity": _round6(cos_sim),
    }


def _volta_hmma_matmul(
    a: np.ndarray,
    b: np.ndarray,
    *,
    accum_dtype: Any = np.float32,
    k_tile: int = 4,
) -> np.ndarray:
    """Simulate Volta sm_70 Tensor Core HMMA.884 (k=4) FP16 matmul with FP32 or FP16 accum."""
    a16 = np.asarray(a, dtype=np.float16)
    b16 = np.asarray(b, dtype=np.float16)
    m, k = a16.shape
    k2, n = b16.shape
    if k != k2:
        raise ValueError(f"Inner dimension mismatch: {k} vs {k2}")
    acc = np.zeros((m, n), dtype=accum_dtype)
    for k0 in range(0, k, k_tile):
        k1 = min(k, k0 + k_tile)
        # Volta HMMA computes 4-element FP16 dot products in FP32, then rounds to accum_dtype
        prod = np.matmul(a16[:, k0:k1].astype(np.float32), b16[k0:k1, :].astype(np.float32))
        if accum_dtype == np.float16:
            acc = (acc.astype(np.float32) + prod).astype(np.float16)
        else:
            acc = acc + prod.astype(np.float32)
    return acc.astype(np.float32)


def quantize_q8_0_blocks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact GGML Q8_0 block-32 symmetric int8 quantization with IEEE FP16 scale."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % 32 != 0:
        raise ValueError(f"Q8_0 requires last dimension multiple of 32, got {arr.shape[-1]}")
    orig_prefix = arr.shape[:-1]
    nb = arr.shape[-1] // 32
    blocks = arr.reshape(-1, nb, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    scales_fp16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_fp16.astype(np.float32)
    inv_scales = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.rint(blocks * inv_scales[..., None]), -127.0, 127.0).astype(np.int8)
    return qs.reshape(*orig_prefix, nb, 32), scales_fp16.reshape(*orig_prefix, nb)


def dequantize_q8_0_blocks(qs: np.ndarray, scales_fp16: np.ndarray) -> np.ndarray:
    """Exact GGML Q8_0 block-32 dequantization to FP32."""
    out = qs.astype(np.float32) * scales_fp16.astype(np.float32)[..., None]
    return out.reshape(*qs.shape[:-2], qs.shape[-2] * 32)


def fwht_normalized(x: np.ndarray) -> np.ndarray:
    """Exact O(N log N) orthogonal Fast Walsh-Hadamard Transform along the last axis (H = H^T, H H^T = I)."""
    arr = np.asarray(x, dtype=np.float64).copy()
    dim = arr.shape[-1]
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension >= 2, got {dim}")
    flat = arr.reshape(-1, dim)
    h = 1
    while h < dim:
        reshaped = flat.reshape(-1, dim // (2 * h), 2, h)
        u = reshaped[:, :, 0, :].copy()
        v = reshaped[:, :, 1, :].copy()
        reshaped[:, :, 0, :] = u + v
        reshaped[:, :, 1, :] = u - v
        h *= 2
    flat /= math.sqrt(float(dim))
    return flat.reshape(arr.shape)


def _verify_mla_decode(
    *,
    precision: str,
    seed: int,
    shape: Mapping[str, Any],
    tolerances: Mapping[str, float],
    inputs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """(a) DeepSeek Absorbed MLA Compressed KV Decode (`kv_lora_rank=512`)."""
    prec = precision.strip().lower()
    if prec not in ("fp16_tc_fp32_accum", "fp16_tc_fp16_accum", "q8_0_kv"):
        raise ValueError(
            f"Unsupported mla_decode precision '{precision}'; expected "
            "'fp16_tc_fp32_accum', 'fp16_tc_fp16_accum', or 'q8_0_kv'"
        )

    rng = np.random.default_rng(seed)
    if inputs is not None and all(k in inputs for k in ("q_nope", "q_rope", "c_kv", "k_rope")):
        q_nope = np.asarray(inputs["q_nope"], dtype=np.float32)
        q_rope = np.asarray(inputs["q_rope"], dtype=np.float32)
        c_kv = np.asarray(inputs["c_kv"], dtype=np.float32)
        k_rope = np.asarray(inputs["k_rope"], dtype=np.float32)
        if q_nope.ndim != 2 or q_rope.ndim != 2 or c_kv.ndim != 2 or k_rope.ndim != 2:
            raise ValueError("Custom MLA tensors must all be 2D matrices")
        num_heads, kv_lora_rank = q_nope.shape
        seq_len, kv_rank2 = c_kv.shape
        h2, qk_rope_dim = q_rope.shape
        s2, rope2 = k_rope.shape
        if kv_lora_rank != kv_rank2 or num_heads != h2 or seq_len != s2 or qk_rope_dim != rope2:
            raise ValueError("Incompatible custom MLA tensor shapes")
        if num_heads > MAX_MLA_HEADS or seq_len > MAX_MLA_SEQ_LEN or kv_lora_rank > MAX_MLA_LORA_RANK or qk_rope_dim > MAX_MLA_ROPE_DIM:
            raise ValueError("Custom MLA tensor dimensions exceed verifier safety caps")
    else:
        num_heads = _as_strict_int(shape.get("num_heads", 8), "num_heads", min_val=1, max_val=MAX_MLA_HEADS)
        seq_len = _as_strict_int(shape.get("seq_len", 64), "seq_len", min_val=2, max_val=MAX_MLA_SEQ_LEN)
        kv_lora_rank = _as_strict_int(shape.get("kv_lora_rank", 512), "kv_lora_rank", min_val=32, max_val=MAX_MLA_LORA_RANK)
        qk_rope_dim = _as_strict_int(shape.get("qk_rope_head_dim", 64), "qk_rope_head_dim", min_val=16, max_val=MAX_MLA_ROPE_DIM)
        if prec == "q8_0_kv" and (kv_lora_rank % 32 != 0 or qk_rope_dim % 32 != 0):
            raise ValueError("q8_0_kv requires kv_lora_rank and qk_rope_head_dim divisible by 32")
        inv_sqrt_d = 1.0 / math.sqrt(float(kv_lora_rank))
        q_nope = (rng.standard_normal((num_heads, kv_lora_rank)) * inv_sqrt_d).astype(np.float32)
        q_rope = (rng.standard_normal((num_heads, qk_rope_dim)) / math.sqrt(float(qk_rope_dim))).astype(np.float32)
        c_kv = (rng.standard_normal((seq_len, kv_lora_rank)) * 0.5).astype(np.float32)
        k_rope = (rng.standard_normal((seq_len, qk_rope_dim)) * 0.5).astype(np.float32)

    scale = np.float32(1.0 / math.sqrt(192.0))  # DeepSeek-V3/V4.1 qk_nope(128) + qk_rope(64)

    # Exact FP32 reference
    logits_ref = (np.matmul(q_nope, c_kv.T) + np.matmul(q_rope, k_rope.T)) * scale
    logits_ref_shifted = logits_ref - np.max(logits_ref, axis=-1, keepdims=True)
    exp_ref = np.exp(logits_ref_shifted)
    probs_ref = exp_ref / np.sum(exp_ref, axis=-1, keepdims=True)
    out_ref = np.matmul(probs_ref, c_kv)

    # Simulated Volta sm_70 kernel
    if prec == "fp16_tc_fp32_accum":
        logits_sim = (
            _volta_hmma_matmul(q_nope, c_kv.T, accum_dtype=np.float32, k_tile=4)
            + _volta_hmma_matmul(q_rope, k_rope.T, accum_dtype=np.float32, k_tile=4)
        ) * scale
        l_shift = logits_sim - np.max(logits_sim, axis=-1, keepdims=True)
        probs_sim = np.exp(l_shift) / np.sum(np.exp(l_shift), axis=-1, keepdims=True)
        out_sim = _volta_hmma_matmul(probs_sim, c_kv, accum_dtype=np.float32, k_tile=4)
        default_tol = {"max_abs_err": 1e-2, "rel_l2_err": 3e-3, "min_sqnr_db": 50.0}

    elif prec == "fp16_tc_fp16_accum":
        logits_sim = (
            _volta_hmma_matmul(q_nope, c_kv.T, accum_dtype=np.float16, k_tile=4)
            + _volta_hmma_matmul(q_rope, k_rope.T, accum_dtype=np.float16, k_tile=4)
        ) * scale
        l_shift = logits_sim - np.max(logits_sim, axis=-1, keepdims=True)
        probs_sim = np.exp(l_shift) / np.sum(np.exp(l_shift), axis=-1, keepdims=True)
        out_sim = _volta_hmma_matmul(probs_sim, c_kv, accum_dtype=np.float16, k_tile=4)
        default_tol = {"max_abs_err": 5e-2, "rel_l2_err": 1.5e-2, "min_sqnr_db": 36.0}

    else:  # q8_0_kv
        c_qs, c_sc = quantize_q8_0_blocks(c_kv)
        k_qs, k_sc = quantize_q8_0_blocks(k_rope)
        c_deq = dequantize_q8_0_blocks(c_qs, c_sc)
        k_deq = dequantize_q8_0_blocks(k_qs, k_sc)
        logits_sim = (
            _volta_hmma_matmul(q_nope, c_deq.T, accum_dtype=np.float32, k_tile=4)
            + _volta_hmma_matmul(q_rope, k_deq.T, accum_dtype=np.float32, k_tile=4)
        ) * scale
        l_shift = logits_sim - np.max(logits_sim, axis=-1, keepdims=True)
        probs_sim = np.exp(l_shift) / np.sum(np.exp(l_shift), axis=-1, keepdims=True)
        out_sim = _volta_hmma_matmul(probs_sim, c_deq, accum_dtype=np.float32, k_tile=4)
        default_tol = {"max_abs_err": 5e-2, "rel_l2_err": 2.5e-2, "min_sqnr_db": 32.0}

    metrics = _compute_numeric_metrics(out_ref, out_sim)
    tol_max_abs = _as_strict_float(tolerances.get("max_abs_err", default_tol["max_abs_err"]), "max_abs_err", min_val=0.0)
    tol_rel_l2 = _as_strict_float(tolerances.get("rel_l2_err", default_tol["rel_l2_err"]), "rel_l2_err", min_val=0.0)
    tol_sqnr = _as_strict_float(tolerances.get("min_sqnr_db", default_tol["min_sqnr_db"]), "min_sqnr_db", min_val=-300.0)

    passed = (
        metrics["max_abs_err"] <= tol_max_abs
        and metrics["rel_l2_err"] <= tol_rel_l2
        and metrics["sqnr_db"] >= tol_sqnr
    )

    return {
        "ok": True,
        "mode": "verify_kernel_numerics",
        "kernel": "mla_decode",
        "precision": prec,
        "seed": seed,
        "shape": {
            "num_heads": int(num_heads),
            "seq_len": int(seq_len),
            "kv_lora_rank": int(kv_lora_rank),
            "qk_rope_head_dim": int(qk_rope_dim),
        },
        "thresholds": {
            "max_abs_err": tol_max_abs,
            "rel_l2_err": tol_rel_l2,
            "min_sqnr_db": tol_sqnr,
        },
        **metrics,
        "passed": bool(passed),
    }


def _verify_mamba2_ssm_scan(
    *,
    precision: str,
    seed: int,
    shape: Mapping[str, Any],
    tolerances: Mapping[str, float],
) -> dict[str, Any]:
    """(b) Mamba-2 SSM Diagonal Scan (Exact Sequential FP32 vs Chunked SSD Volta Kernel)."""
    prec = precision.strip().lower()
    if prec not in ("fp16_tc_fp32_state", "fp32_ssd_exact"):
        raise ValueError(
            f"Unsupported mamba2_ssm_scan precision '{precision}'; expected "
            "'fp16_tc_fp32_state' or 'fp32_ssd_exact'"
        )

    seq_len = _as_strict_int(shape.get("seq_len", 64), "seq_len", min_val=4, max_val=MAX_MAMBA_SEQ_LEN)
    num_heads = _as_strict_int(shape.get("num_heads", 4), "num_heads", min_val=1, max_val=MAX_MAMBA_HEADS)
    head_dim = _as_strict_int(shape.get("head_dim", 16), "head_dim", min_val=4, max_val=MAX_MAMBA_HEAD_DIM)
    d_state = _as_strict_int(shape.get("d_state", 32), "d_state", min_val=4, max_val=MAX_MAMBA_D_STATE)
    chunk_size = _as_strict_int(shape.get("chunk_size", 16), "chunk_size", min_val=2, max_val=min(128, seq_len))
    if seq_len % chunk_size != 0:
        raise ValueError(f"seq_len ({seq_len}) must be divisible by chunk_size ({chunk_size})")

    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((num_heads, seq_len, head_dim)) * 0.5).astype(np.float32)
    B_mat = (rng.standard_normal((num_heads, seq_len, d_state)) / math.sqrt(float(d_state))).astype(np.float32)
    C_mat = (rng.standard_normal((num_heads, seq_len, d_state)) / math.sqrt(float(d_state))).astype(np.float32)
    # Stable negative A_h and positive dt_t => 0 < exp(dt * A) < 1
    A_vec = (-rng.uniform(0.5, 2.5, size=(num_heads,))).astype(np.float32)
    dt = rng.uniform(0.02, 0.15, size=(num_heads, seq_len)).astype(np.float32)
    D_skip = rng.uniform(0.5, 1.5, size=(num_heads,)).astype(np.float32)

    # 1. Exact FP32 sequential state-space recurrence reference
    y_ref = np.zeros((num_heads, seq_len, head_dim), dtype=np.float32)
    h_ref = np.zeros((num_heads, d_state, head_dim), dtype=np.float32)
    for t in range(seq_len):
        a_t = np.exp(dt[:, t] * A_vec)  # (H,)
        # h_t = a_t * h_{t-1} + (dt_t * B_t) outer x_t
        bx = (dt[:, t, None] * B_mat[:, t, :])[:, :, None] * x[:, t, None, :]  # (H, N, P)
        h_ref = a_t[:, None, None] * h_ref + bx
        # y_t = C_t^T h_t + D * x_t
        y_ref[:, t, :] = np.einsum("hn,hnp->hp", C_mat[:, t, :], h_ref) + D_skip[:, None] * x[:, t, :]

    # 2. Chunked Mamba-2 SSD algorithm (exact FP32 or Volta FP16 Tensor Core + FP32 state)
    n_chunks = seq_len // chunk_size
    y_sim = np.zeros((num_heads, seq_len, head_dim), dtype=np.float32)
    h_sim = np.zeros((num_heads, d_state, head_dim), dtype=np.float32)
    tril_mask = np.tril(np.ones((chunk_size, chunk_size), dtype=np.float32))

    for head in range(num_heads):
        h_state = np.zeros((d_state, head_dim), dtype=np.float32)
        for ci in range(n_chunks):
            t0 = ci * chunk_size
            t1 = t0 + chunk_size
            x_c = x[head, t0:t1, :]          # (Q, P)
            b_c = B_mat[head, t0:t1, :]      # (Q, N)
            c_c = C_mat[head, t0:t1, :]      # (Q, N)
            dt_c = dt[head, t0:t1]           # (Q,)
            log_a_c = dt_c * A_vec[head]     # (Q,)
            csum = np.cumsum(log_a_c)        # (Q,)

            # Lower-triangular decay matrix L[i, j] = exp(csum[i] - csum[j]) for i >= j
            diff_mat = csum[:, None] - csum[None, :]
            L_mat = np.where(tril_mask > 0.0, np.exp(np.clip(diff_mat, -40.0, 0.0)), 0.0).astype(np.float32)
            bx_scale = dt_c[None, :]  # multiply B_j by dt_j

            if prec == "fp16_tc_fp32_state":
                cb = _volta_hmma_matmul(c_c, b_c.T, accum_dtype=np.float32, k_tile=4)
                M_intra = (cb * L_mat * bx_scale).astype(np.float32)
                y_diag = _volta_hmma_matmul(M_intra, x_c, accum_dtype=np.float32, k_tile=4)
                # Off-diagonal contribution from previous chunk state H_prev
                decay_from_start = np.exp(csum)[:, None]  # (Q, 1)
                y_off = decay_from_start * _volta_hmma_matmul(c_c, h_state, accum_dtype=np.float32, k_tile=4)
                # Chunk state update in FP32
                decay_to_end = np.exp(csum[-1] - csum) * dt_c  # (Q,)
                b_weighted = (b_c * decay_to_end[:, None]).astype(np.float32)
                d_state_chunk = _volta_hmma_matmul(b_weighted.T, x_c, accum_dtype=np.float32, k_tile=4)
            else:
                cb = np.matmul(c_c, b_c.T)
                M_intra = cb * L_mat * bx_scale
                y_diag = np.matmul(M_intra, x_c)
                decay_from_start = np.exp(csum)[:, None]
                y_off = decay_from_start * np.matmul(c_c, h_state)
                decay_to_end = np.exp(csum[-1] - csum) * dt_c
                b_weighted = b_c * decay_to_end[:, None]
                d_state_chunk = np.matmul(b_weighted.T, x_c)

            y_sim[head, t0:t1, :] = y_diag + y_off + D_skip[head] * x_c
            h_state = np.exp(csum[-1]) * h_state + d_state_chunk
        h_sim[head] = h_state

    metrics = _compute_numeric_metrics(y_ref, y_sim)
    state_metrics = _compute_numeric_metrics(h_ref, h_sim)

    if prec == "fp32_ssd_exact":
        default_tol = {"max_abs_err": 1e-5, "rel_l2_err": 1e-5, "min_sqnr_db": 100.0}
    else:
        default_tol = {"max_abs_err": 5e-3, "rel_l2_err": 3e-3, "min_sqnr_db": 50.0}

    tol_max_abs = _as_strict_float(tolerances.get("max_abs_err", default_tol["max_abs_err"]), "max_abs_err", min_val=0.0)
    tol_rel_l2 = _as_strict_float(tolerances.get("rel_l2_err", default_tol["rel_l2_err"]), "rel_l2_err", min_val=0.0)
    tol_sqnr = _as_strict_float(tolerances.get("min_sqnr_db", default_tol["min_sqnr_db"]), "min_sqnr_db", min_val=-300.0)

    passed = (
        metrics["max_abs_err"] <= tol_max_abs
        and metrics["rel_l2_err"] <= tol_rel_l2
        and metrics["sqnr_db"] >= tol_sqnr
    )

    return {
        "ok": True,
        "mode": "verify_kernel_numerics",
        "kernel": "mamba2_ssm_scan",
        "precision": prec,
        "seed": seed,
        "shape": {
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "d_state": d_state,
            "chunk_size": chunk_size,
        },
        "thresholds": {
            "max_abs_err": tol_max_abs,
            "rel_l2_err": tol_rel_l2,
            "min_sqnr_db": tol_sqnr,
        },
        **metrics,
        "final_state_max_abs_err": state_metrics["max_abs_err"],
        "final_state_sqnr_db": state_metrics["sqnr_db"],
        "passed": bool(passed),
    }


def _verify_q8_0_dot(
    *,
    precision: str,
    seed: int,
    shape: Mapping[str, Any],
    tolerances: Mapping[str, float],
    inputs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """(c) Exact GGML Q8_0 Block-32 Dot Product (Volta `__dp4a` int32 accum vs FP32 ref)."""
    prec = precision.strip().lower()
    if prec not in ("q8_0_x_q8_1_dp4a", "q8_0_x_fp32"):
        raise ValueError(
            f"Unsupported q8_0_dot precision '{precision}'; expected 'q8_0_x_q8_1_dp4a' or 'q8_0_x_fp32'"
        )

    rng = np.random.default_rng(seed)
    if inputs is not None and "weights" in inputs and "activations" in inputs:
        w = np.asarray(inputs["weights"], dtype=np.float32)
        x = np.asarray(inputs["activations"], dtype=np.float32)
        if w.ndim == 1:
            w = w[None, :]
        if w.ndim != 2 or x.ndim != 1:
            raise ValueError("'weights' must be 1D/2D and 'activations' must be 1D")
        rows, k = w.shape
        if x.shape[0] != k:
            raise ValueError(f"Dimension mismatch: weights K={k} vs activations len={x.shape[0]}")
        if rows > MAX_Q8_ROWS or k > MAX_Q8_K or rows * k > MAX_Q8_TOTAL_ELEMS:
            raise ValueError("Custom Q8_0 inputs exceed verifier safety caps")
    else:
        rows = _as_strict_int(shape.get("rows", 64), "rows", min_val=1, max_val=MAX_Q8_ROWS)
        k = _as_strict_int(shape.get("k", 2048), "k", min_val=32, max_val=MAX_Q8_K)
        if rows * k > MAX_Q8_TOTAL_ELEMS:
            raise ValueError(f"rows * k ({rows * k}) exceeds cap ({MAX_Q8_TOTAL_ELEMS})")
        w = (rng.standard_normal((rows, k)) / math.sqrt(float(k))).astype(np.float32)
        x = (rng.standard_normal((k,)) * 0.8).astype(np.float32)

    if k % 32 != 0:
        raise ValueError(f"Q8_0 block-32 dot product requires k divisible by 32, got {k}")

    # Exact FP32 reference
    y_ref = np.matmul(w.astype(np.float32), x.astype(np.float32))

    # Exact Q8_0 quantization of weights
    w_qs, w_sc = quantize_q8_0_blocks(w)  # (rows, nb, 32), (rows, nb)

    if prec == "q8_0_x_q8_1_dp4a":
        # Quantize activation x to Q8_1 block-32 int8 + FP16 scale, run exact int32 __dp4a per block
        x_qs, x_sc = quantize_q8_0_blocks(x)  # (nb, 32), (nb,)
        # Integer dot product over each 32-element block (exact Volta 8x __dp4a sum in int32)
        block_dots_i32 = np.sum(
            w_qs.astype(np.int32) * x_qs[None, :, :].astype(np.int32),
            axis=-1,
            dtype=np.int32,
        )
        block_scales = w_sc.astype(np.float32) * x_sc[None, :].astype(np.float32)
        y_sim = np.sum(block_dots_i32.astype(np.float32) * block_scales, axis=-1, dtype=np.float32)
        default_tol = {"max_abs_err": 5e-2, "rel_l2_err": 2.5e-2, "min_sqnr_db": 32.0}
    else:
        w_deq = dequantize_q8_0_blocks(w_qs, w_sc)
        y_sim = np.matmul(w_deq, x.astype(np.float32))
        default_tol = {"max_abs_err": 3e-2, "rel_l2_err": 1.5e-2, "min_sqnr_db": 36.0}

    metrics = _compute_numeric_metrics(y_ref, y_sim)
    tol_max_abs = _as_strict_float(tolerances.get("max_abs_err", default_tol["max_abs_err"]), "max_abs_err", min_val=0.0)
    tol_rel_l2 = _as_strict_float(tolerances.get("rel_l2_err", default_tol["rel_l2_err"]), "rel_l2_err", min_val=0.0)
    tol_sqnr = _as_strict_float(tolerances.get("min_sqnr_db", default_tol["min_sqnr_db"]), "min_sqnr_db", min_val=-300.0)

    passed = (
        metrics["max_abs_err"] <= tol_max_abs
        and metrics["rel_l2_err"] <= tol_rel_l2
        and metrics["sqnr_db"] >= tol_sqnr
    )

    return {
        "ok": True,
        "mode": "verify_kernel_numerics",
        "kernel": "q8_0_dot",
        "precision": prec,
        "seed": seed,
        "shape": {"rows": int(rows), "k": int(k), "num_blocks_per_row": int(k // 32)},
        "bytes_per_weight": 34.0 / 32.0,
        "thresholds": {
            "max_abs_err": tol_max_abs,
            "rel_l2_err": tol_rel_l2,
            "min_sqnr_db": tol_sqnr,
        },
        **metrics,
        "passed": bool(passed),
    }


def _verify_fwht_kv_rotation(
    *,
    precision: str,
    seed: int,
    shape: Mapping[str, Any],
    tolerances: Mapping[str, float],
    inputs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """(d) Orthogonal FWHT Walsh-Hadamard KV Rotation: inner-product invariance & Q8_0 outlier gain."""
    prec = precision.strip().lower()
    if prec not in ("fp16_kv", "fp32_exact", "q8_0_kv"):
        raise ValueError(
            f"Unsupported fwht_kv_rotation precision '{precision}'; expected "
            "'fp16_kv', 'fp32_exact', or 'q8_0_kv'"
        )

    rng = np.random.default_rng(seed)
    if inputs is not None and "q" in inputs and "k" in inputs:
        q = np.asarray(inputs["q"], dtype=np.float32)
        k_mat = np.asarray(inputs["k"], dtype=np.float32)
        if q.ndim != 2 or k_mat.ndim != 2 or q.shape[1] != k_mat.shape[1]:
            raise ValueError("Custom FWHT inputs 'q' and 'k' must be 2D matrices with matching dim")
        num_q, dim = q.shape
        num_k = k_mat.shape[0]
        if num_q > MAX_FWHT_ROWS or num_k > MAX_FWHT_ROWS or dim > MAX_FWHT_DIM:
            raise ValueError("Custom FWHT input dimensions exceed verifier safety caps")
    else:
        num_q = _as_strict_int(shape.get("num_queries", 16), "num_queries", min_val=1, max_val=MAX_FWHT_ROWS)
        num_k = _as_strict_int(shape.get("seq_len", 64), "seq_len", min_val=2, max_val=MAX_FWHT_ROWS)
        dim = _as_strict_int(shape.get("dim", 512), "dim", min_val=32, max_val=MAX_FWHT_DIM)
        if num_k * dim > MAX_FWHT_TOTAL_ELEMS:
            raise ValueError(f"seq_len * dim ({num_k * dim}) exceeds cap ({MAX_FWHT_TOTAL_ELEMS})")
        q = (rng.standard_normal((num_q, dim)) / math.sqrt(float(dim))).astype(np.float32)
        k_mat = (rng.standard_normal((num_k, dim)) * 0.5).astype(np.float32)
        # Inject realistic LLM attention-sink channel outliers to prove FWHT outlier suppression
        outlier_channels = [0, 7, 19, 31] if dim >= 32 else [0]
        for ch in outlier_channels:
            k_mat[:, ch] += (rng.choice([-1.0, 1.0], size=(num_k,)) * 14.0).astype(np.float32)

    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"FWHT KV rotation requires power-of-2 dim, got {dim}")
    if prec == "q8_0_kv" and dim % 32 != 0:
        raise ValueError(f"q8_0_kv requires dim divisible by 32, got {dim}")

    # Randomized Walsh-Hadamard orthogonal transform R(x) = H (D x), R^{-1}(y) = D (H y)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(dim,))

    q_rot_f64 = fwht_normalized(q.astype(np.float64) * signs[None, :])
    k_rot_f64 = fwht_normalized(k_mat.astype(np.float64) * signs[None, :])
    k_roundtrip_f64 = fwht_normalized(k_rot_f64) * signs[None, :]

    # Exact orthogonality & Parseval invariants
    orthogonality_max_err = float(np.max(np.abs(k_roundtrip_f64 - k_mat.astype(np.float64))))
    norm_orig = float(np.linalg.norm(k_mat.astype(np.float64)))
    norm_rot = float(np.linalg.norm(k_rot_f64))
    parseval_rel_err = abs(norm_rot - norm_orig) / max(norm_orig, 1e-30)

    # Reference inner products (attention logits before softmax)
    logits_ref = np.matmul(q.astype(np.float32), k_mat.astype(np.float32).T)

    if prec == "fp32_exact":
        logits_sim = np.matmul(q_rot_f64.astype(np.float32), k_rot_f64.astype(np.float32).T)
        default_tol = {"max_abs_err": 1e-4, "rel_l2_err": 1e-5, "min_sqnr_db": 100.0}
    elif prec == "fp16_kv":
        # Store rotated KV cache in FP16 and compute Volta HMMA logits
        logits_sim = _volta_hmma_matmul(
            q_rot_f64.astype(np.float32),
            k_rot_f64.astype(np.float32).T,
            accum_dtype=np.float32,
            k_tile=4,
        )
        default_tol = {"max_abs_err": 2e-2, "rel_l2_err": 3e-3, "min_sqnr_db": 50.0}
    else:  # q8_0_kv
        k_rot_qs, k_rot_sc = quantize_q8_0_blocks(k_rot_f64.astype(np.float32))
        k_rot_deq = dequantize_q8_0_blocks(k_rot_qs, k_rot_sc)
        logits_sim = _volta_hmma_matmul(
            q_rot_f64.astype(np.float32),
            k_rot_deq.T,
            accum_dtype=np.float32,
            k_tile=4,
        )
        default_tol = {"max_abs_err": 8e-2, "rel_l2_err": 1.5e-2, "min_sqnr_db": 36.0}

    metrics = _compute_numeric_metrics(logits_ref, logits_sim)

    # Measure Q8_0 KV quantization SQNR gain WITH vs WITHOUT FWHT rotation (when dim % 32 == 0)
    q8_no_rot_sqnr_db = 0.0
    q8_with_rot_sqnr_db = 0.0
    q8_sqnr_gain_db = 0.0
    if dim % 32 == 0:
        k_raw_qs, k_raw_sc = quantize_q8_0_blocks(k_mat)
        k_raw_deq = dequantize_q8_0_blocks(k_raw_qs, k_raw_sc)
        k_rot_qs2, k_rot_sc2 = quantize_q8_0_blocks(k_rot_f64.astype(np.float32))
        k_rot_deq2 = dequantize_q8_0_blocks(k_rot_qs2, k_rot_sc2)
        k_rot_back = (fwht_normalized(k_rot_deq2.astype(np.float64)) * signs[None, :]).astype(np.float32)
        q8_no_rot_sqnr_db = _compute_numeric_metrics(k_mat, k_raw_deq)["sqnr_db"]
        q8_with_rot_sqnr_db = _compute_numeric_metrics(k_mat, k_rot_back)["sqnr_db"]
        q8_sqnr_gain_db = _round4(q8_with_rot_sqnr_db - q8_no_rot_sqnr_db)

    tol_max_abs = _as_strict_float(tolerances.get("max_abs_err", default_tol["max_abs_err"]), "max_abs_err", min_val=0.0)
    tol_rel_l2 = _as_strict_float(tolerances.get("rel_l2_err", default_tol["rel_l2_err"]), "rel_l2_err", min_val=0.0)
    tol_sqnr = _as_strict_float(tolerances.get("min_sqnr_db", default_tol["min_sqnr_db"]), "min_sqnr_db", min_val=-300.0)

    passed = (
        metrics["max_abs_err"] <= tol_max_abs
        and metrics["rel_l2_err"] <= tol_rel_l2
        and metrics["sqnr_db"] >= tol_sqnr
        and orthogonality_max_err < 1e-10
        and parseval_rel_err < 1e-12
    )

    return {
        "ok": True,
        "mode": "verify_kernel_numerics",
        "kernel": "fwht_kv_rotation",
        "precision": prec,
        "seed": seed,
        "shape": {"num_queries": int(num_q), "seq_len": int(num_k), "dim": int(dim)},
        "thresholds": {
            "max_abs_err": tol_max_abs,
            "rel_l2_err": tol_rel_l2,
            "min_sqnr_db": tol_sqnr,
        },
        **metrics,
        "orthogonality_roundtrip_max_abs_err": float(orthogonality_max_err),
        "parseval_energy_rel_err": float(parseval_rel_err),
        "q8_0_kv_sqnr_without_fwht_db": q8_no_rot_sqnr_db,
        "q8_0_kv_sqnr_with_fwht_db": q8_with_rot_sqnr_db,
        "q8_0_outlier_sqnr_gain_db": q8_sqnr_gain_db,
        "passed": bool(passed),
    }


def verify_kernel_numerics(
    kernel: str = "mla_decode",
    *,
    precision: str | None = None,
    seed: int = 42,
    shape: Mapping[str, Any] | None = None,
    tolerances: Mapping[str, float] | None = None,
    inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-NumPy numerical equivalence oracle for Volta sm_70 MLA/Mamba-2/Q8_0/FWHT kernels."""
    kname = _as_strict_str(kernel, "kernel", max_len=64).strip().lower()
    if kname not in SUPPORTED_NUMERIC_KERNELS:
        raise ValueError(
            f"Unsupported kernel '{kernel}'; expected one of {list(SUPPORTED_NUMERIC_KERNELS)}"
        )
    seed_int = _as_strict_int(seed, "seed", min_val=0, max_val=2**31 - 1)
    if shape is not None and not isinstance(shape, Mapping):
        raise ValueError("'shape' must be a dict")
    if tolerances is not None and not isinstance(tolerances, Mapping):
        raise ValueError("'tolerances' must be a dict")
    if inputs is not None and not isinstance(inputs, Mapping):
        raise ValueError("'inputs' must be a dict")

    sh = dict(shape) if shape is not None else {}
    tol = dict(tolerances) if tolerances is not None else {}

    if kname == "mla_decode":
        prec = _as_strict_str(precision or "fp16_tc_fp32_accum", "precision", max_len=64)
        return _verify_mla_decode(precision=prec, seed=seed_int, shape=sh, tolerances=tol, inputs=inputs)

    if kname == "mamba2_ssm_scan":
        prec = _as_strict_str(precision or "fp16_tc_fp32_state", "precision", max_len=64)
        return _verify_mamba2_ssm_scan(precision=prec, seed=seed_int, shape=sh, tolerances=tol)

    if kname == "q8_0_dot":
        prec = _as_strict_str(precision or "q8_0_x_q8_1_dp4a", "precision", max_len=64)
        return _verify_q8_0_dot(precision=prec, seed=seed_int, shape=sh, tolerances=tol, inputs=inputs)

    prec = _as_strict_str(precision or "fp16_kv", "precision", max_len=64)
    return _verify_fwht_kv_rotation(precision=prec, seed=seed_int, shape=sh, tolerances=tol, inputs=inputs)


# ===========================================================================
# Built-In Reference Volta Kernels & End-to-End Demo Suite
# ===========================================================================
CLEAN_VOLTA_SM70_WMMA_KERNEL = """\
// Clean Volta sm_70 FP16 WMMA + FP32 Accumulator GEMM Kernel (CUDA 12.8)
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define BM 128
#define BN 128
#define BK 32
#define PAD 8

__global__ void v100_sm70_wmma_gemm(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Bank-conflict-free +8 half (+16B) padded double-buffered shared memory: 37,888 B <= 48 KiB
    __shared__ __half sA[2][BM][BK + PAD];
    __shared__ __half sB[2][BK][BN + PAD];

    const int lane_id = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int row = blockIdx.y * BM + warp_id * 16;
    const int col = blockIdx.x * BN + lane_id;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k_tile = 0; k_tile < K; k_tile += BK) {
        int buf = (k_tile / BK) & 1;
        // Coalesced global load into padded shared memory
        if (row < M && (k_tile + lane_id) < K) {
            sA[buf][warp_id * 16][lane_id] = A[row * K + k_tile + lane_id];
        }
        if ((k_tile + warp_id) < K && col < N) {
            sB[buf][warp_id][lane_id] = B[(k_tile + warp_id) * N + col];
        }
        __syncthreads();
        wmma::load_matrix_sync(a_frag, &sA[buf][0][0], BK + PAD);
        wmma::load_matrix_sync(b_frag, &sB[buf][0][0], BN + PAD);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }
    float val = __shfl_down_sync(0xffffffff, c_frag.x[0], 1);
    if (row < M && col < N) {
        C[row * N + col] = val;
    }
}
"""

HAZARDOUS_AMP_HOPPER_KERNEL = """\
// Intentionally incompatible Ampere/Hopper kernel for Volta sm_70 audit demonstration
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda/pipeline>

__global__ void hopper_ampere_mla_kernel(
    const __nv_bfloat16* A,
    const __nv_fp8_e4m3* B,
    float* C,
    int stride
) {
    __shared__ float smem[128][256]; // 131,072 B > 96 KiB Volta limit + bank conflict!
    int tid = threadIdx.x;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(0), "l"(A));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :: "r"(0),"r"(0),"r"(0),"r"(0),"r"(0));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0}, {%1}, {%2}, {%3};" :: "f"(0.f),"r"(0),"r"(0),"f"(0.f));
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 ...;");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile ...;");
    float x = smem[tid * 32];
    float g = C[tid * stride];
    if ((tid % 2) == 0) {
        C[tid] = x + g;
    }
}
"""


def run_demo_suite(*, gpu_variant: str = "v100_sxm2_32gb", seed: int = 42) -> dict[str, Any]:
    """Execute end-to-end Tool #39 demonstration across static audit, 4-workload autotune, and 4 numeric oracles."""
    clean_audit = audit_cuda_sm70_kernel(
        CLEAN_VOLTA_SM70_WMMA_KERNEL,
        cuda_version="12.8",
        nvcc_flags="-gencode arch=compute_70,code=sm_70",
        kernel_name="v100_sm70_wmma_gemm",
    )
    hazard_audit = audit_cuda_sm70_kernel(
        HAZARDOUS_AMP_HOPPER_KERNEL,
        cuda_version="13.0",
        nvcc_flags="-arch=sm_90",
        kernel_name="hopper_ampere_mla_kernel",
    )

    autotune_results: dict[str, Any] = {}
    for wl in SUPPORTED_WORKLOADS:
        res = autotune_v100_tile_schedule(
            workload=wl,
            gpu_variant=gpu_variant,
            num_gpus=4 if gpu_variant == "v100_pcie_32gb" else 1,
            split_mode="tensor" if gpu_variant == "v100_pcie_32gb" else "layer",
            top_k=5,
        )
        autotune_results[wl] = {
            "bottleneck_regime": res["roofline_model"]["bottleneck_regime"],
            "roofline_ceiling_tflops": res["roofline_model"]["roofline_ceiling_tflops"],
            "valid_count": res["sweep_summary"]["valid_count"],
            "rejected_count": res["sweep_summary"]["rejected_count"],
            "pareto_count": res["sweep_summary"]["pareto_count"],
            "best_config": res["best_config"],
        }

    numeric_results: dict[str, Any] = {}
    for kn in SUPPORTED_NUMERIC_KERNELS:
        nres = verify_kernel_numerics(kernel=kn, seed=seed)
        numeric_results[kn] = {
            "precision": nres["precision"],
            "max_abs_err": nres["max_abs_err"],
            "rel_l2_err": nres["rel_l2_err"],
            "sqnr_db": nres["sqnr_db"],
            "passed": nres["passed"],
        }

    all_numeric_passed = all(v["passed"] for v in numeric_results.values())
    all_autotuned_valid = all(v["best_config"] is not None for v in autotune_results.values())
    demo_ok = (
        clean_audit["verdict"] == "PASS"
        and hazard_audit["verdict"] == "FAIL"
        and all_autotuned_valid
        and all_numeric_passed
    )

    payload = {
        "ok": True,
        "mode": "demo_suite",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "gpu_variant": gpu_variant,
        "demo_verdict": "PASS" if demo_ok else "FAIL",
        "static_audit_demo": {
            "clean_volta_kernel": {
                "verdict": clean_audit["verdict"],
                "compatible_sm70": clean_audit["compatible_sm70"],
                "error_count": clean_audit["error_count"],
                "warning_count": clean_audit["warning_count"],
                "total_smem_bytes": clean_audit["total_smem_bytes"],
            },
            "hazardous_hopper_ampere_kernel": {
                "verdict": hazard_audit["verdict"],
                "compatible_sm70": hazard_audit["compatible_sm70"],
                "error_count": hazard_audit["error_count"],
                "warning_count": hazard_audit["warning_count"],
                "rule_counts": hazard_audit["rule_counts"],
            },
        },
        "autotuner_demo": autotune_results,
        "numeric_oracle_demo": numeric_results,
    }
    canonical = json.dumps(_to_json_safe(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


# ===========================================================================
# Component 4: OpenAI Tool Schema & Adversarial-Safe Fail-Closed Dispatchers
# ===========================================================================
V100_KERNEL_AUTOTUNER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "v100_cuda_kernel_autotuner",
        "description": (
            "Tool #39: Deterministic Tesla V100 (Volta sm_70) CUDA/PTX Kernel Static Linter, "
            "Exact Volta Roofline & Tile Autotuner, and Pure-NumPy Numerical Equivalence Oracle "
            "(zero GPU/nvcc required, pure stdlib + NumPy, fail-closed finite JSON). "
            "Modes: "
            "`audit_sm70_kernel` (static CUDA C++/PTX linter catching cp.async, ldmatrix, wgmma, "
            "TMA, BF16, FP8, mma m16n8k16/m16n8k8 -> Volta wmma/m8n8k4 rewrites, CUDA 12.9/13.0 "
            "hazards, 32-bank smem conflicts, >96 KiB smem overflow, warp divergence, uncoalesced global loads), "
            "`autotune_v100_tiles` (sweeps (BM, BN, BK, warps, stages) for gemm_fp16_wmma, "
            "mla_decode_v100, mamba2_ssm_scan_v100, q8_0_matvec_v100 on V100 SXM2/PCIe sm_70, "
            "rejecting >96 KiB smem or >65,536 regs/SM and ranking Pareto roofline configs), "
            "`verify_kernel_numerics` (pure-NumPy FP32 vs FP16 TC / Q8_0 dp4a / FWHT equivalence "
            "oracle for mla_decode, mamba2_ssm_scan, q8_0_dot, fwht_kv_rotation), "
            "`demo_suite` (full deterministic Day-1 V100 verification sweep)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "audit_sm70_kernel",
                        "autotune_v100_tiles",
                        "verify_kernel_numerics",
                        "demo_suite",
                    ],
                    "description": "Operation mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters. "
                        "For `audit_sm70_kernel`: {source, cuda_version?, nvcc_flags?, dynamic_smem_bytes?, kernel_name?}. "
                        "For `autotune_v100_tiles`: {workload?, gpu_variant?, problem_shape?, candidates?, num_gpus?, split_mode?, top_k?}. "
                        "For `verify_kernel_numerics`: {kernel?, precision?, seed?, shape?, tolerances?, inputs?}. "
                        "For `demo_suite`: {gpu_variant?, seed?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

_MODE_ALIASES: dict[str, str] = {
    "audit_sm70_kernel": "audit_sm70_kernel",
    "audit": "audit_sm70_kernel",
    "autotune_v100_tiles": "autotune_v100_tiles",
    "autotune": "autotune_v100_tiles",
    "verify_kernel_numerics": "verify_kernel_numerics",
    "verify": "verify_kernel_numerics",
    "demo_suite": "demo_suite",
    "demo": "demo_suite",
}


def tool_v100_cuda_kernel_autotuner(mode: str, params: dict[str, Any]) -> dict[str, Any]:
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
                    f"Unknown v100_cuda_kernel_autotuner mode '{mode}'; expected one of: "
                    "audit_sm70_kernel, autotune_v100_tiles, verify_kernel_numerics, demo_suite"
                ),
            }

        # Reject obvious adversarial numeric/resource confusion on top-level generic keys if present
        for cap_key in ("n", "dim", "steps", "max_iters", "top_k", "repeats"):
            if cap_key in params:
                _as_strict_int(params[cap_key], cap_key, min_val=1, max_val=65_536)

        if canonical_mode == "audit_sm70_kernel":
            src = params.get("source")
            if src is None:
                src = params.get("code")
            if src is None:
                return {"ok": False, "error": "Missing required parameter 'source' (CUDA C++ or PTX code string)"}
            res = audit_cuda_sm70_kernel(
                source=src,
                cuda_version=params.get("cuda_version"),
                nvcc_flags=params.get("nvcc_flags"),
                dynamic_smem_bytes=params.get("dynamic_smem_bytes", 0),
                kernel_name=params.get("kernel_name"),
            )
            return _to_json_safe(res)

        if canonical_mode == "autotune_v100_tiles":
            res = autotune_v100_tile_schedule(
                workload=params.get("workload", "gemm_fp16_wmma"),
                gpu_variant=params.get("gpu_variant", "v100_sxm2_32gb"),
                problem_shape=params.get("problem_shape"),
                candidates=params.get("candidates"),
                num_gpus=params.get("num_gpus", 1),
                split_mode=params.get("split_mode", "layer"),
                top_k=params.get("top_k", 10),
            )
            return _to_json_safe(res)

        if canonical_mode == "verify_kernel_numerics":
            res = verify_kernel_numerics(
                kernel=params.get("kernel", "mla_decode"),
                precision=params.get("precision"),
                seed=params.get("seed", 42),
                shape=params.get("shape"),
                tolerances=params.get("tolerances"),
                inputs=params.get("inputs"),
            )
            return _to_json_safe(res)

        # demo_suite
        gv = params.get("gpu_variant", "v100_sxm2_32gb")
        gv_norm = _GPU_VARIANT_ALIASES.get(_as_strict_str(gv, "gpu_variant", max_len=64).strip().lower())
        if gv_norm is None:
            return {"ok": False, "error": f"Unsupported gpu_variant '{gv}'"}
        sd = _as_strict_int(params.get("seed", 42), "seed", min_val=0, max_val=2**31 - 1)
        return _to_json_safe(run_demo_suite(gpu_variant=gv_norm, seed=sd))

    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_v100_cuda_kernel_autotuner(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="replace")) > MAX_SOURCE_BYTES + 65_536:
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

        result = tool_v100_cuda_kernel_autotuner(mode, params)
        # Final guarantee: strictly finite JSON-serializable envelope
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# Aliases so automated lab fuzzers/catalog scanners discover the raw dispatcher by module stem
run_v100_cuda_kernel_bench_and_autotuner = run_v100_cuda_kernel_autotuner
tool_v100_cuda_kernel_bench_and_autotuner = tool_v100_cuda_kernel_autotuner
run_tool = run_v100_cuda_kernel_autotuner


# ===========================================================================
# CLI Entrypoint (`demo`, `audit`, `autotune`, `verify`, `schema`)
# ===========================================================================
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v100_cuda_kernel_bench_and_autotuner",
        description="Tool #39: Tesla V100 (Volta sm_70) CUDA/PTX Static Linter, Roofline Autotuner & Numeric Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full Day-1 Volta sm_70 audit + autotune + numeric oracle demo")
    p_demo.add_argument("--gpu-variant", default="v100_sxm2_32gb", choices=["v100_sxm2_32gb", "v100_pcie_32gb"])
    p_demo.add_argument("--seed", type=int, default=42)

    p_audit = sub.add_parser("audit", help="Statically audit a CUDA C++ or PTX kernel for Volta sm_70")
    p_audit.add_argument("--file", help="Path to .cu/.cuh/.ptx source file to audit")
    p_audit.add_argument("--code", help="Inline CUDA/PTX code snippet to audit")
    p_audit.add_argument("--cuda-version", default=None, help="Target CUDA toolkit version e.g. 12.8")
    p_audit.add_argument("--nvcc-flags", default=None, help="Compiler flags string")
    p_audit.add_argument("--dynamic-smem-bytes", type=int, default=0)

    p_auto = sub.add_parser("autotune", help="Autotune Volta sm_70 tile schedules against exact roofline")
    p_auto.add_argument("--workload", default="gemm_fp16_wmma", choices=list(SUPPORTED_WORKLOADS))
    p_auto.add_argument("--gpu-variant", default="v100_sxm2_32gb", choices=["v100_sxm2_32gb", "v100_pcie_32gb"])
    p_auto.add_argument("--num-gpus", type=int, default=1)
    p_auto.add_argument("--split-mode", default="layer", choices=["layer", "tensor", "row"])
    p_auto.add_argument("--top-k", type=int, default=5)
    p_auto.add_argument("--shape-json", default=None, help="Optional JSON object overriding problem_shape")

    p_ver = sub.add_parser("verify", help="Verify pure-NumPy numerical equivalence for Volta kernels")
    p_ver.add_argument("--kernel", default="mla_decode", choices=list(SUPPORTED_NUMERIC_KERNELS))
    p_ver.add_argument("--precision", default=None)
    p_ver.add_argument("--seed", type=int, default=42)
    p_ver.add_argument("--shape-json", default=None, help="Optional JSON object overriding shape")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)

    if ns.command == "schema":
        print(json.dumps(V100_KERNEL_AUTOTUNER_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if ns.command == "demo":
        res = run_v100_cuda_kernel_autotuner(
            {"mode": "demo_suite", "params": {"gpu_variant": ns.gpu_variant, "seed": ns.seed}}
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("demo_verdict") == "PASS" else 1

    if ns.command == "audit":
        if ns.file and ns.code:
            print(json.dumps({"ok": False, "error": "Specify either --file or --code, not both"}, allow_nan=False))
            return 2
        if ns.file:
            p = Path(ns.file)
            if not p.is_file():
                print(json.dumps({"ok": False, "error": f"File not found: {ns.file}"}, allow_nan=False))
                return 2
            source = p.read_text(encoding="utf-8", errors="replace")
            kname = p.name
        elif ns.code:
            source = ns.code
            kname = "inline_cli_kernel"
        else:
            source = CLEAN_VOLTA_SM70_WMMA_KERNEL
            kname = "builtin_v100_sm70_wmma_gemm"

        res = run_v100_cuda_kernel_autotuner(
            {
                "mode": "audit_sm70_kernel",
                "params": {
                    "source": source,
                    "cuda_version": ns.cuda_version,
                    "nvcc_flags": ns.nvcc_flags,
                    "dynamic_smem_bytes": ns.dynamic_smem_bytes,
                    "kernel_name": kname,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("compatible_sm70") else 1

    if ns.command == "autotune":
        shape = None
        if ns.shape_json:
            try:
                shape = json.loads(ns.shape_json)
            except json.JSONDecodeError as exc:
                print(json.dumps({"ok": False, "error": f"Invalid --shape-json: {exc}"}, allow_nan=False))
                return 2
        res = run_v100_cuda_kernel_autotuner(
            {
                "mode": "autotune_v100_tiles",
                "params": {
                    "workload": ns.workload,
                    "gpu_variant": ns.gpu_variant,
                    "num_gpus": ns.num_gpus,
                    "split_mode": ns.split_mode,
                    "top_k": ns.top_k,
                    "problem_shape": shape,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("best_config") is not None else 1

    if ns.command == "verify":
        shape = None
        if ns.shape_json:
            try:
                shape = json.loads(ns.shape_json)
            except json.JSONDecodeError as exc:
                print(json.dumps({"ok": False, "error": f"Invalid --shape-json: {exc}"}, allow_nan=False))
                return 2
        res = run_v100_cuda_kernel_autotuner(
            {
                "mode": "verify_kernel_numerics",
                "params": {
                    "kernel": ns.kernel,
                    "precision": ns.precision,
                    "seed": ns.seed,
                    "shape": shape,
                },
            }
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") and res.get("passed") else 1

    return 2


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "VOLTA_SM70_LIMITS",
    "V100_HARDWARE_SPECS",
    "SUPPORTED_WORKLOADS",
    "SUPPORTED_NUMERIC_KERNELS",
    "CLEAN_VOLTA_SM70_WMMA_KERNEL",
    "HAZARDOUS_AMP_HOPPER_KERNEL",
    "V100_KERNEL_AUTOTUNER_TOOL_SCHEMA",
    "audit_cuda_sm70_kernel",
    "calculate_sm70_occupancy",
    "autotune_v100_tile_schedule",
    "verify_kernel_numerics",
    "quantize_q8_0_blocks",
    "dequantize_q8_0_blocks",
    "fwht_normalized",
    "run_demo_suite",
    "tool_v100_cuda_kernel_autotuner",
    "run_v100_cuda_kernel_autotuner",
    "run_v100_cuda_kernel_bench_and_autotuner",
    "tool_v100_cuda_kernel_bench_and_autotuner",
    "run_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
