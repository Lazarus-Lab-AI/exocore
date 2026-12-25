#!/usr/bin/env python3
"""Hot-Swap Model Socket Registry & Shadow-Validation Control Plane.

Provides zero-lock-in declarative model socketing for the ExoCore
so ExoCore agents, the 60-Slot ExoCore PCIe Signal Bus, and all 15 native tools stay cleanly
decoupled from any single checkpoint or model family (Frontier-MoE, Qwen3.8-27B,
Inkling-2-Mini, Muse Glimmer 1.5 stock or uncensored community drops, and future GGUFs).

Core capabilities (100% Python stdlib — zero third-party runtime dependencies):
  1. Declarative Socket Model (`ModelSpec`, `SocketSlot`, `SocketRegistry`):
       - Standard workstation sockets: `architect`, `jit_agent`, `vision_specialist`, `drafter`.
       - Verified family capability profiles: `deepseek41`, `qwen38`, `inkling2`,
         `muse_glimmer15`, `generic_gguf`.
       - Tracks `host_dim` for Cross-Dim ExoCore PCIe Signal Bus re-binding (`0.0%` base weight
         mutation, core slot tensors untouched), `supports_parallel_tool_calls` (including
         Muse Glimmer 1.5 ATEM sequential single-tool protocol), `reasoning_param_style`,
         `recommended_sampling`, `supports_dspark`, `supports_dflash`, `supports_mmproj`,
         and `volta_sm70_bf16_repack_required`.
  2. Request Translator (`adapt_request_for_socket`):
       - Normalizes OpenAI `/v1/chat/completions` payloads across heterogeneous sockets.
       - Maps abstract `reasoning_level` (`none|low|medium|high|max`) to each family's exact
         native parameter (`reasoning_budget_tokens` vs `chat_template_kwargs.reasoning_effort`
         vs `chat_template_kwargs.reasoning_strength`).
       - Enforces `parallel_tool_calls=False` on ATEM sequential single-tool sockets.
       - Preserves byte-faithful `X-ExoCore-Mode: raw` passthrough.
  3. Pure-Python GGUF v2/v3 Metadata Header Reader (`inspect_gguf_header_minimal`):
       - Parses GGUF magic, version, tensor count, and KV metadata (`general.architecture`,
         `*.embedding_length`, `*.block_count`, `general.file_type`, etc.) via stdlib `struct`
         without requiring `gguf-py` or loading tensor weights into RAM.
  4. Shadow-Gate Validator & Atomic Rollback (`ShadowGateValidator`, `commit_socket_swap`,
     `rollback_socket`):
       - Validates candidate endpoints on an isolated shadow HTTP URL before any live cutover
         (`401` Bearer auth check when configured, `/health`, normal answer, benign tool call
         + tool-result round-trip, and optional GGUF `embedding_length` parity).
       - Atomically persists SHA-256-sealed manifests (`fsync` + `os.replace`) with full swap
         history and supports instant `<50ms` atomic rollback to prior bindings.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Mapping


# ---------------------------------------------------------------------------
# Schema & Constants
# ---------------------------------------------------------------------------

MANIFEST_SCHEMA_VERSION = "exocore.model_socket_manifest.v1"
SHADOW_GATE_SCHEMA_VERSION = "exocore.socket_shadow_gate.v1"
GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (2, 3)

STANDARD_SOCKET_ROLES: dict[str, str] = {
    "architect": "Large frontier reasoning & synthesis model (e.g., Frontier-MoE-Flash).",
    "jit_agent": "Fast daily-driver JIT coding/tool agent (e.g., Qwen3.8-27B, Inkling-2-Mini, Muse Glimmer 1.5).",
    "vision_specialist": "Multimodal vision projector / specialist endpoint.",
    "drafter": "Speculative decoding drafter companion (DSpark or DFlash-2).",
}

VALID_REASONING_LEVELS = ("none", "low", "medium", "high", "max")
VALID_REASONING_STYLES = ("reasoning_budget_tokens", "reasoning_effort", "reasoning_strength")

# Standard llama.cpp `general.file_type` enum names (subset covering all common lab GGUFs)
GGUF_FILE_TYPE_NAMES: dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE",
}

# GGUF KV metadata value type IDs (upstream gguf.h spec)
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

_GGUF_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<B", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class SocketRegistryError(Exception):
    """Base exception for the Model Socket Registry control plane."""


class GGUFHeaderError(SocketRegistryError, ValueError):
    """Raised when a GGUF file header is malformed, truncated, or unsupported."""


class ManifestIntegrityError(SocketRegistryError):
    """Raised when a sealed socket manifest fails SHA-256 verification or schema checks."""


class ShadowGateFailedError(SocketRegistryError):
    """Raised when a candidate fails shadow validation; live socket remains untouched."""

    def __init__(self, message: str, receipt: dict[str, Any]):
        super().__init__(message)
        self.receipt = receipt


class RollbackUnavailableError(SocketRegistryError):
    """Raised when no prior socket binding exists for the requested rollback."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_family_name(family: str) -> str:
    raw = (family or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "deepseek": "deepseek41",
        "deepseek2": "deepseek41",
        "frontier_moe": "deepseek41",
        "deepseek_v41": "deepseek41",
        "deepseek_v4_1": "deepseek41",
        "deepseek41": "deepseek41",
        "qwen": "qwen38",
        "qwen2": "qwen38",
        "qwen3": "qwen38",
        "qwen35": "qwen38",
        "qwen38": "qwen38",
        "qwen_27b": "qwen38",
        "qwen38_27b": "qwen38",
        "inkling": "inkling2",
        "inkling2": "inkling2",
        "inkling_2_mini": "inkling2",
        "inkling2_loop": "inkling2",
        "muse": "muse_glimmer15",
        "glimmer": "muse_glimmer15",
        "muse_glimmer": "muse_glimmer15",
        "muse_glimmer_15": "muse_glimmer15",
        "muse_glimmer_1_5": "muse_glimmer15",
        "muse_glimmer15": "muse_glimmer15",
        "generic": "generic_gguf",
        "generic_gguf": "generic_gguf",
    }
    if raw in aliases:
        return aliases[raw]
    if "deepseek" in raw:
        return "deepseek41"
    if "qwen" in raw:
        return "qwen38"
    if "inkling" in raw:
        return "inkling2"
    if "glimmer" in raw or "muse" in raw:
        return "muse_glimmer15"
    raise ValueError(
        f"Unknown model family {family!r}. Supported families: {sorted(FAMILY_PROFILES.keys())}"
    )


def infer_family_from_gguf_metadata(architecture: str | None, model_name: str | None = None) -> str:
    """Infer canonical socket family profile from GGUF `general.architecture` and `general.name`."""
    haystack = f"{architecture or ''} {model_name or ''}".lower()
    if "deepseek" in haystack:
        return "deepseek41"
    if "inkling" in haystack:
        return "inkling2"
    if "glimmer" in haystack or "muse" in haystack:
        return "muse_glimmer15"
    if "qwen" in haystack:
        return "qwen38"
    return "generic_gguf"


# ---------------------------------------------------------------------------
# Verified Family Capability Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilyProfile:
    """Verified capability profile for a model family socketed into the lab."""

    family: str
    display_name: str
    host_dim: int
    supports_parallel_tool_calls: bool
    tool_protocol: str
    reasoning_param_style: str
    recommended_sampling: dict[str, Any]
    deterministic_coding_sampling: dict[str, Any]
    supports_dspark: bool
    supports_dflash: bool
    supports_mmproj: bool
    volta_sm70_bf16_repack_required: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FAMILY_PROFILES: dict[str, FamilyProfile] = {
    "deepseek41": FamilyProfile(
        family="deepseek41",
        display_name="Frontier-MoE-Flash (MoE + Engram)",
        host_dim=5120,
        supports_parallel_tool_calls=True,
        tool_protocol="openai_parallel",
        reasoning_param_style="reasoning_budget_tokens",
        recommended_sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 40, "min_p": 0.05},
        deterministic_coding_sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0},
        supports_dspark=True,
        supports_dflash=False,
        supports_mmproj=True,
        volta_sm70_bf16_repack_required=True,
        notes=(
            "Repack GPU-resident BF16 dense/attn/shared/mmproj/DSpark tensors to F16/Q8_0 on Volta sm_70; "
            "leave MXFP4 routed experts bit-exact."
        ),
    ),
    "qwen38": FamilyProfile(
        family="qwen38",
        display_name="Qwen3.8-27B (Dense GatedDeltaNet Hybrid)",
        host_dim=5120,
        supports_parallel_tool_calls=True,
        tool_protocol="openai_parallel",
        reasoning_param_style="reasoning_effort",
        recommended_sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        deterministic_coding_sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0},
        supports_dspark=False,
        supports_dflash=True,
        supports_mmproj=True,
        volta_sm70_bf16_repack_required=True,
        notes="Q6_K base runs natively on Volta sm_70; repack any BF16 mmproj/DFlash sidecar to F16/Q8_0.",
    ),
    "inkling2": FamilyProfile(
        family="inkling2",
        display_name="Inkling-2-Mini (26.4B / 3.4B Active 3x Looped MoE)",
        host_dim=2304,
        supports_parallel_tool_calls=True,
        tool_protocol="openai_parallel",
        reasoning_param_style="reasoning_effort",
        recommended_sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 40, "min_p": 0.05},
        deterministic_coding_sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0},
        supports_dspark=True,
        supports_dflash=False,
        supports_mmproj=True,
        volta_sm70_bf16_repack_required=True,
        notes="Q8_0 base + DSpark Q8_0 are Volta-ready; repack BF16 mmproj to F16 before GPU offload.",
    ),
    "muse_glimmer15": FamilyProfile(
        family="muse_glimmer15",
        display_name="Meta Muse Glimmer 1.5 (30B MoE, ATEM Sequential Tool Protocol)",
        host_dim=3072,
        supports_parallel_tool_calls=False,
        tool_protocol="atem_sequential_single_tool",
        reasoning_param_style="reasoning_strength",
        recommended_sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0},
        deterministic_coding_sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 64, "min_p": 0.0},
        supports_dspark=False,
        supports_dflash=True,
        supports_mmproj=True,
        volta_sm70_bf16_repack_required=False,
        notes=(
            "ATEM sequential single-tool protocol requires parallel_tool_calls=False. "
            "Meta default sampling is temp=1.0, top_p=0.95, top_k=64, min_p=0.0; "
            "use sampling_profile='coding' (temp=0.0) for deterministic code generation. "
            "INT4-Q4_K base + DFlash-2 INT4 need no BF16 repack for text-only on Volta sm_70."
        ),
    ),
    "generic_gguf": FamilyProfile(
        family="generic_gguf",
        display_name="Generic GGUF Drop (Auto-Detected Metadata)",
        host_dim=4096,
        supports_parallel_tool_calls=True,
        tool_protocol="openai_parallel",
        reasoning_param_style="reasoning_effort",
        recommended_sampling={"temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.05},
        deterministic_coding_sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0},
        supports_dspark=False,
        supports_dflash=False,
        supports_mmproj=False,
        volta_sm70_bf16_repack_required=False,
        notes="Fallback profile for future GGUF checkpoints; inspect GGUF header to bind exact host_dim.",
    ),
}


def get_family_profile(family: str) -> FamilyProfile:
    """Return the verified `FamilyProfile` for a family key or known alias."""
    return FAMILY_PROFILES[_normalize_family_name(family)]


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 Metadata Header Reader (stdlib struct only)
# ---------------------------------------------------------------------------


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    if n < 0:
        raise GGUFHeaderError(f"Negative byte count requested while parsing GGUF header: {n}")
    data = fh.read(n)
    if len(data) != n:
        raise GGUFHeaderError(
            f"Unexpected EOF while parsing GGUF header: expected {n} bytes, got {len(data)}"
        )
    return data


def _read_gguf_string(fh: BinaryIO, *, max_bytes: int = 16 * 1024 * 1024) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
    if slen > max_bytes:
        raise GGUFHeaderError(f"GGUF string length {slen} exceeds safety cap {max_bytes}")
    raw = _read_exact(fh, slen)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_string(fh: BinaryIO, *, max_bytes: int = 16 * 1024 * 1024) -> None:
    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
    if slen > max_bytes:
        raise GGUFHeaderError(f"GGUF string length {slen} exceeds safety cap {max_bytes}")
    cur = fh.tell()
    fh.seek(0, os.SEEK_END)
    end = fh.tell()
    target = cur + slen
    if target > end:
        raise GGUFHeaderError(
            f"Unexpected EOF while skipping GGUF string: expected {slen} bytes at offset {cur}, file size {end}"
        )
    fh.seek(target, os.SEEK_SET)


def _read_gguf_scalar(fh: BinaryIO, vtype: int) -> Any:
    spec = _GGUF_SCALAR_STRUCTS.get(vtype)
    if spec is None:
        raise GGUFHeaderError(f"Unsupported GGUF scalar value type id: {vtype}")
    fmt, size = spec
    (val,) = struct.unpack(fmt, _read_exact(fh, size))
    if vtype == GGUF_TYPE_BOOL:
        return bool(val)
    return val


def _skip_gguf_value(fh: BinaryIO, vtype: int, *, depth: int = 0) -> None:
    if depth > 8:
        raise GGUFHeaderError("GGUF nested array depth exceeded safety limit (8)")
    if vtype == GGUF_TYPE_STRING:
        _skip_gguf_string(fh)
        return
    if vtype in _GGUF_SCALAR_STRUCTS:
        _, size = _GGUF_SCALAR_STRUCTS[vtype]
        _read_exact(fh, size)
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _GGUF_SCALAR_STRUCTS:
            _, esize = _GGUF_SCALAR_STRUCTS[elem_type]
            total = esize * count
            cur = fh.tell()
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            if cur + total > end:
                raise GGUFHeaderError(
                    f"Unexpected EOF skipping GGUF array: count={count}, elem_size={esize}"
                )
            fh.seek(cur + total, os.SEEK_SET)
            return
        for _ in range(count):
            _skip_gguf_value(fh, elem_type, depth=depth + 1)
        return
    raise GGUFHeaderError(f"Unknown GGUF metadata value type id: {vtype}")


def _read_gguf_value(
    fh: BinaryIO,
    vtype: int,
    *,
    max_array_items: int = 64,
    depth: int = 0,
) -> tuple[Any, int | None]:
    """Read a GGUF KV value; returns `(value, array_len_if_skipped)`."""
    if depth > 8:
        raise GGUFHeaderError("GGUF nested array depth exceeded safety limit (8)")
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(fh), None
    if vtype in _GGUF_SCALAR_STRUCTS:
        return _read_gguf_scalar(fh, vtype), None
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > max_array_items:
            if elem_type in _GGUF_SCALAR_STRUCTS:
                _, esize = _GGUF_SCALAR_STRUCTS[elem_type]
                total = esize * count
                cur = fh.tell()
                fh.seek(0, os.SEEK_END)
                end = fh.tell()
                if cur + total > end:
                    raise GGUFHeaderError(
                        f"Unexpected EOF skipping large GGUF array: count={count}, elem_size={esize}"
                    )
                fh.seek(cur + total, os.SEEK_SET)
            else:
                for _ in range(count):
                    _skip_gguf_value(fh, elem_type, depth=depth + 1)
            return None, int(count)
        items = []
        for _ in range(count):
            item, _ = _read_gguf_value(fh, elem_type, max_array_items=max_array_items, depth=depth + 1)
            items.append(item)
        return items, None
    raise GGUFHeaderError(f"Unknown GGUF metadata value type id: {vtype}")


def inspect_gguf_header_minimal(
    path: str | Path,
    *,
    max_array_items: int = 32,
) -> dict[str, Any]:
    """Read GGUF v2/v3 header & key KV metadata using pure Python stdlib `struct`.

    Reads only the header and KV metadata section (skipping oversized tokenizer arrays
    without allocating RAM for them) and never loads tensor weights.

    Returns a JSON-serializable dictionary containing:
      - `magic`, `version`, `tensor_count`, `kv_count`
      - `architecture` (`general.architecture`)
      - `model_name` (`general.name`)
      - `embedding_length` (`{arch}.embedding_length` or `*.embedding_length`)
      - `block_count` (`{arch}.block_count` or `*.block_count`)
      - `context_length` (`{arch}.context_length` or `*.context_length`)
      - `file_type` (`general.file_type`) and `file_type_name`
      - `inferred_family`, `volta_sm70_bf16_repack_suggested`
      - `metadata` (decoded scalar & compact KV entries)
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file does not exist: {p}")

    with p.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GGUFHeaderError(f"Invalid GGUF magic {magic!r} in {p}; expected {GGUF_MAGIC!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in SUPPORTED_GGUF_VERSIONS:
            raise GGUFHeaderError(
                f"Unsupported GGUF version {version} in {p}; supported versions: {SUPPORTED_GGUF_VERSIONS}"
            )

        metadata: dict[str, Any] = {}
        array_lengths: dict[str, int] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            val, skipped_len = _read_gguf_value(fh, vtype, max_array_items=max_array_items)
            if skipped_len is not None:
                array_lengths[key] = skipped_len
            else:
                metadata[key] = val
        header_bytes_read = fh.tell()

    arch_raw = metadata.get("general.architecture")
    architecture = str(arch_raw) if arch_raw is not None else None
    model_name = str(metadata["general.name"]) if metadata.get("general.name") is not None else None

    def _find_arch_int(suffix: str) -> int | None:
        if architecture:
            exact_key = f"{architecture}.{suffix}"
            if exact_key in metadata and isinstance(metadata[exact_key], (int, float)) and not isinstance(metadata[exact_key], bool):
                return int(metadata[exact_key])
        dot_suffix = f".{suffix}"
        for k, v in metadata.items():
            if k.endswith(dot_suffix) and isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
        return None

    embedding_length = _find_arch_int("embedding_length")
    block_count = _find_arch_int("block_count")
    context_length = _find_arch_int("context_length")

    raw_ft = metadata.get("general.file_type")
    file_type = int(raw_ft) if isinstance(raw_ft, int) and not isinstance(raw_ft, bool) else None
    file_type_name = GGUF_FILE_TYPE_NAMES.get(file_type, f"UNKNOWN_{file_type}") if file_type is not None else None

    split_no = metadata.get("split.no")
    split_count = metadata.get("split.count")
    inferred_family = infer_family_from_gguf_metadata(architecture, model_name)
    base_profile = FAMILY_PROFILES[inferred_family]
    bf16_repack_suggested = bool(file_type == 32 or base_profile.volta_sm70_bf16_repack_required)

    return {
        "path": str(p),
        "file_size_bytes": p.stat().st_size,
        "magic": magic.decode("ascii"),
        "version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "architecture": architecture,
        "model_name": model_name,
        "embedding_length": embedding_length,
        "block_count": block_count,
        "context_length": context_length,
        "file_type": file_type,
        "file_type_name": file_type_name,
        "split_no": int(split_no) if isinstance(split_no, int) else None,
        "split_count": int(split_count) if isinstance(split_count, int) else None,
        "inferred_family": inferred_family,
        "volta_sm70_bf16_repack_suggested": bf16_repack_suggested,
        "array_lengths": array_lengths,
        "header_bytes_read": int(header_bytes_read),
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Declarative Socket Model (`ModelSpec`, `SocketSlot`, `SocketRegistry`)
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    """Declarative specification for a model checkpoint that can be bound into any socket."""

    model_id: str
    family: str
    base_url: str
    served_model_alias: str = ""
    gguf_path: str | None = None
    mmproj_path: str | None = None
    drafter_path: str | None = None
    exocore_slot_checkpoint: str | None = None
    api_key_file: str | None = None
    host_dim: int | None = None
    supports_parallel_tool_calls: bool | None = None
    tool_protocol: str | None = None
    reasoning_param_style: str | None = None
    recommended_sampling: dict[str, Any] | None = None
    deterministic_coding_sampling: dict[str, Any] | None = None
    supports_dspark: bool | None = None
    supports_dflash: bool | None = None
    supports_mmproj: bool | None = None
    volta_sm70_bf16_repack_required: bool | None = None
    checkpoint_provenance: str = "stock"
    context_length: int = 65536
    gpu_devices: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.model_id or "").strip():
            raise ValueError("ModelSpec.model_id must be a non-empty string")
        if not (self.base_url or "").strip():
            raise ValueError("ModelSpec.base_url must be a non-empty string")
        self.base_url = self.base_url.rstrip("/")
        self.family = _normalize_family_name(self.family)
        if not self.served_model_alias:
            self.served_model_alias = self.model_id

        prof = FAMILY_PROFILES[self.family]
        if self.host_dim is None:
            self.host_dim = prof.host_dim
        if self.host_dim <= 0:
            raise ValueError(f"ModelSpec.host_dim must be positive, got {self.host_dim}")
        if self.supports_parallel_tool_calls is None:
            self.supports_parallel_tool_calls = prof.supports_parallel_tool_calls
        if self.tool_protocol is None:
            self.tool_protocol = (
                prof.tool_protocol
                if self.supports_parallel_tool_calls == prof.supports_parallel_tool_calls
                else ("openai_parallel" if self.supports_parallel_tool_calls else "atem_sequential_single_tool")
            )
        if self.reasoning_param_style is None:
            self.reasoning_param_style = prof.reasoning_param_style
        if self.reasoning_param_style not in VALID_REASONING_STYLES:
            raise ValueError(
                f"Invalid reasoning_param_style {self.reasoning_param_style!r}; "
                f"expected one of {VALID_REASONING_STYLES}"
            )
        if self.recommended_sampling is None:
            self.recommended_sampling = dict(prof.recommended_sampling)
        else:
            self.recommended_sampling = dict(self.recommended_sampling)
        if self.deterministic_coding_sampling is None:
            self.deterministic_coding_sampling = dict(prof.deterministic_coding_sampling)
        else:
            self.deterministic_coding_sampling = dict(self.deterministic_coding_sampling)
        if self.supports_dspark is None:
            self.supports_dspark = prof.supports_dspark
        if self.supports_dflash is None:
            self.supports_dflash = prof.supports_dflash
        if self.supports_mmproj is None:
            self.supports_mmproj = prof.supports_mmproj
        if self.volta_sm70_bf16_repack_required is None:
            self.volta_sm70_bf16_repack_required = prof.volta_sm70_bf16_repack_required
        self.metadata = dict(self.metadata)

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        model_id: str,
        base_url: str,
        family: str | None = None,
        served_model_alias: str = "",
        checkpoint_provenance: str = "stock",
        **kwargs: Any,
    ) -> ModelSpec:
        """Build a `ModelSpec` automatically populated from a real GGUF v2/v3 file header."""
        header = inspect_gguf_header_minimal(gguf_path)
        resolved_family = _normalize_family_name(family) if family else header["inferred_family"]
        prof = FAMILY_PROFILES[resolved_family]

        host_dim = kwargs.pop("host_dim", None) or header["embedding_length"] or prof.host_dim
        ctx_len = kwargs.pop("context_length", None) or header["context_length"] or 65536
        repack = kwargs.pop("volta_sm70_bf16_repack_required", None)
        if repack is None:
            repack = bool(header["file_type"] == 32 or prof.volta_sm70_bf16_repack_required)

        meta = dict(kwargs.pop("metadata", {}) or {})
        meta["gguf_header_summary"] = {
            "version": header["version"],
            "architecture": header["architecture"],
            "tensor_count": header["tensor_count"],
            "block_count": header["block_count"],
            "embedding_length": header["embedding_length"],
            "file_type": header["file_type"],
            "file_type_name": header["file_type_name"],
        }
        return cls(
            model_id=model_id,
            family=resolved_family,
            base_url=base_url,
            served_model_alias=served_model_alias or model_id,
            gguf_path=str(Path(gguf_path)),
            host_dim=int(host_dim),
            volta_sm70_bf16_repack_required=repack,
            checkpoint_provenance=checkpoint_provenance,
            context_length=int(ctx_len),
            metadata=meta,
            **kwargs,
        )

    def exocore_pcie_binding_plan(self, *, slot_count: int = 60, prior_host_dim: int | None = None) -> dict[str, Any]:
        """Describe exact Cross-Dim ExoCore PCIe Signal Bus binding for this model spec."""
        rebind_needed = prior_host_dim is not None and int(prior_host_dim) != int(self.host_dim or 0)
        return {
            "target_model_id": self.model_id,
            "target_family": self.family,
            "host_dim": int(self.host_dim or 0),
            "prior_host_dim": int(prior_host_dim) if prior_host_dim is not None else None,
            "slot_count": int(slot_count),
            "exocore_pcie_rebind_needed": bool(rebind_needed),
            "rebind_mode": (
                "cross_dim_linear_adapter_rebind"
                if rebind_needed
                else "zero_rebind_same_host_dim_passthrough"
            ),
            "base_weight_mutation_pct": 0.0,
            "core_slot_tensors_touched": False,
            "owner_sovereign_read_only_telemetry": True,
            "exocore_slot_checkpoint": self.exocore_slot_checkpoint,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSpec:
        return cls(**dict(data))


@dataclass
class SocketSlot:
    """Named hot-swappable workstation socket holding an active `ModelSpec` and rollback history."""

    name: str
    role_description: str = ""
    active_model: ModelSpec | None = None
    public_endpoint: str | None = None
    revision: int = 0
    updated_at_utc: str = field(default_factory=_utc_now_iso)
    last_validation_receipt: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (self.name or "").strip():
            raise ValueError("SocketSlot.name must be non-empty")
        if not self.role_description:
            self.role_description = STANDARD_SOCKET_ROLES.get(self.name, "Custom workstation model socket.")

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "revision": int(self.revision),
            "updated_at_utc": self.updated_at_utc,
            "active_model": self.active_model.to_dict() if self.active_model is not None else None,
            "last_validation_receipt": copy.deepcopy(self.last_validation_receipt),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role_description": self.role_description,
            "public_endpoint": self.public_endpoint,
            "revision": int(self.revision),
            "updated_at_utc": self.updated_at_utc,
            "active_model": self.active_model.to_dict() if self.active_model is not None else None,
            "last_validation_receipt": copy.deepcopy(self.last_validation_receipt),
            "history": copy.deepcopy(self.history),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SocketSlot:
        raw_active = data.get("active_model")
        active = ModelSpec.from_dict(raw_active) if isinstance(raw_active, Mapping) else None
        return cls(
            name=str(data["name"]),
            role_description=str(data.get("role_description") or ""),
            active_model=active,
            public_endpoint=data.get("public_endpoint"),
            revision=int(data.get("revision", 0)),
            updated_at_utc=str(data.get("updated_at_utc") or _utc_now_iso()),
            last_validation_receipt=copy.deepcopy(data.get("last_validation_receipt")),
            history=copy.deepcopy(list(data.get("history") or [])),
        )


class SocketRegistry:
    """Authoritative control-plane registry for hot-swappable model sockets and sealed manifests."""

    def __init__(
        self,
        *,
        manifest_path: str | Path | None = None,
        workstation_id: str = "exocore-host",
        slot_count: int = 60,
        native_tool_count: int = 15,
    ) -> None:
        self.manifest_path: Path | None = Path(manifest_path) if manifest_path is not None else None
        self.workstation_id = workstation_id
        self.slot_count = int(slot_count)
        self.native_tool_count = int(native_tool_count)
        self.revision: int = 0
        self.updated_at_utc: str = _utc_now_iso()
        self.slots: dict[str, SocketSlot] = {}
        self.swap_history: list[dict[str, Any]] = []

    @classmethod
    def with_default_workstation_slots(
        cls,
        *,
        manifest_path: str | Path | None = None,
        workstation_id: str = "exocore-host",
    ) -> SocketRegistry:
        """Create a registry pre-populated with the four canonical workstation sockets."""
        reg = cls(manifest_path=manifest_path, workstation_id=workstation_id)
        reg.register_slot(
            SocketSlot(
                name="architect",
                role_description=STANDARD_SOCKET_ROLES["architect"],
                public_endpoint="http://127.0.0.1:18791",
            )
        )
        reg.register_slot(
            SocketSlot(
                name="jit_agent",
                role_description=STANDARD_SOCKET_ROLES["jit_agent"],
                public_endpoint="http://127.0.0.1:18080",
            )
        )
        reg.register_slot(
            SocketSlot(
                name="vision_specialist",
                role_description=STANDARD_SOCKET_ROLES["vision_specialist"],
                public_endpoint="http://127.0.0.1:18795",
            )
        )
        reg.register_slot(
            SocketSlot(
                name="drafter",
                role_description=STANDARD_SOCKET_ROLES["drafter"],
                public_endpoint="http://127.0.0.1:18796",
            )
        )
        return reg

    def register_slot(self, slot: SocketSlot) -> SocketSlot:
        self.slots[slot.name] = slot
        self.updated_at_utc = _utc_now_iso()
        return slot

    def get_slot(self, socket_name: str) -> SocketSlot:
        if socket_name not in self.slots:
            raise KeyError(
                f"Unknown socket {socket_name!r}. Registered sockets: {sorted(self.slots.keys())}"
            )
        return self.slots[socket_name]

    def get_active_model(self, socket_name: str) -> ModelSpec:
        slot = self.get_slot(socket_name)
        if slot.active_model is None:
            raise SocketRegistryError(f"Socket {socket_name!r} has no active model bound")
        return slot.active_model

    def bind_initial(
        self,
        socket_name: str,
        model_spec: ModelSpec,
        *,
        public_endpoint: str | None = None,
        reason: str = "initial_binding",
    ) -> SocketSlot:
        """Bind the baseline initial model into a socket before any live swaps occur."""
        if socket_name not in self.slots:
            self.register_slot(
                SocketSlot(
                    name=socket_name,
                    public_endpoint=public_endpoint or model_spec.base_url,
                )
            )
        slot = self.slots[socket_name]
        if public_endpoint is not None:
            slot.public_endpoint = public_endpoint
        if slot.active_model is not None:
            slot.history.append(slot.snapshot_state())
        now = _utc_now_iso()
        slot.active_model = copy.deepcopy(model_spec)
        slot.revision += 1
        slot.updated_at_utc = now
        self.revision += 1
        self.updated_at_utc = now
        self.swap_history.append(
            {
                "action": "bind_initial",
                "socket_name": socket_name,
                "to_model_id": model_spec.model_id,
                "to_family": model_spec.family,
                "to_host_dim": int(model_spec.host_dim or 0),
                "socket_revision": slot.revision,
                "registry_revision": self.revision,
                "timestamp_utc": now,
                "reason": reason,
            }
        )
        return slot

    def export_manifest(self) -> dict[str, Any]:
        """Build a deterministic SHA-256-sealed manifest dictionary."""
        body: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "workstation_id": self.workstation_id,
            "slot_count": self.slot_count,
            "native_tool_count": self.native_tool_count,
            "revision": int(self.revision),
            "updated_at_utc": self.updated_at_utc,
            "sockets": {name: self.slots[name].to_dict() for name in sorted(self.slots.keys())},
            "swap_history": copy.deepcopy(self.swap_history),
        }
        body["manifest_sha256"] = _canonical_sha256(body)
        return body

    def save_manifest_atomic(self, path: str | Path | None = None) -> dict[str, Any]:
        """Atomically persist the SHA-256-sealed manifest (`fsync` + `os.replace`)."""
        target = Path(path) if path is not None else self.manifest_path
        if target is None:
            raise ValueError("No manifest_path specified on SocketRegistry or save_manifest_atomic call")
        self.manifest_path = target
        target.parent.mkdir(parents=True, exist_ok=True)

        manifest = self.export_manifest()
        payload_bytes = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

        tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            with tmp_path.open("wb") as fh:
                fh.write(payload_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        # Verify on-disk parity immediately after atomic replace
        on_disk = target.read_bytes()
        if on_disk != payload_bytes:
            raise ManifestIntegrityError(f"Post-write byte mismatch on atomic manifest save: {target}")
        return manifest

    @classmethod
    def load_manifest(
        cls,
        path: str | Path,
        *,
        verify_sha256: bool = True,
    ) -> SocketRegistry:
        """Load and optionally cryptographically verify a sealed socket manifest."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Socket manifest not found: {p}")
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ManifestIntegrityError(f"Failed to parse JSON manifest {p}: {exc}") from exc

        if not isinstance(doc, dict):
            raise ManifestIntegrityError(f"Manifest {p} root must be a JSON object")
        if doc.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ManifestIntegrityError(
                f"Unexpected manifest schema_version {doc.get('schema_version')!r}; expected {MANIFEST_SCHEMA_VERSION!r}"
            )
        if verify_sha256:
            check = verify_manifest_dict(doc)
            if not check["valid"]:
                raise ManifestIntegrityError(
                    f"Manifest SHA-256 verification failed for {p}: "
                    f"expected={check['expected_sha256']} actual={check['actual_sha256']}"
                )

        reg = cls(
            manifest_path=p,
            workstation_id=str(doc.get("workstation_id") or "exocore-host"),
            slot_count=int(doc.get("slot_count", 60)),
            native_tool_count=int(doc.get("native_tool_count", 15)),
        )
        reg.revision = int(doc.get("revision", 0))
        reg.updated_at_utc = str(doc.get("updated_at_utc") or _utc_now_iso())
        reg.swap_history = copy.deepcopy(list(doc.get("swap_history") or []))
        sockets_raw = doc.get("sockets") or {}
        if not isinstance(sockets_raw, dict):
            raise ManifestIntegrityError(f"Manifest {p} 'sockets' field must be an object")
        for sname, sdata in sockets_raw.items():
            slot = SocketSlot.from_dict(sdata)
            reg.slots[sname] = slot
        return reg

    def commit_socket_swap(
        self,
        socket_name: str,
        candidate_spec: ModelSpec,
        *,
        validator: ShadowGateValidator | None = None,
        shadow_url: str | None = None,
        api_key: str | None = None,
        manifest_path: str | Path | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        return commit_socket_swap(
            self,
            socket_name,
            candidate_spec,
            validator=validator,
            shadow_url=shadow_url,
            api_key=api_key,
            manifest_path=manifest_path,
            reason=reason,
        )

    def rollback_socket(
        self,
        socket_name: str,
        *,
        steps: int = 1,
        target_revision: int | None = None,
        manifest_path: str | Path | None = None,
        reason: str = "atomic_rollback",
    ) -> dict[str, Any]:
        return rollback_socket(
            self,
            socket_name,
            steps=steps,
            target_revision=target_revision,
            manifest_path=manifest_path,
            reason=reason,
        )


def verify_manifest_dict(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the embedded `manifest_sha256` seal of an in-memory manifest dictionary."""
    expected = doc.get("manifest_sha256")
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    actual = _canonical_sha256(body)
    valid = isinstance(expected, str) and len(expected) == 64 and expected == actual
    return {
        "valid": valid,
        "expected_sha256": expected,
        "actual_sha256": actual,
        "revision": int(doc.get("revision", 0)) if isinstance(doc.get("revision", 0), int) else 0,
        "socket_count": len(doc.get("sockets") or {}),
    }


def verify_manifest_file(path: str | Path) -> dict[str, Any]:
    """Verify the SHA-256 seal and byte length of an on-disk socket manifest."""
    p = Path(path)
    raw = p.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    res = verify_manifest_dict(doc)
    res["path"] = str(p)
    res["byte_length"] = len(raw)
    res["file_sha256"] = hashlib.sha256(raw).hexdigest()
    return res


# ---------------------------------------------------------------------------
# Request Translator (`adapt_request_for_socket`)
# ---------------------------------------------------------------------------


def _resolve_model_spec(socket_spec: ModelSpec | SocketSlot | str) -> ModelSpec:
    if isinstance(socket_spec, ModelSpec):
        return socket_spec
    if isinstance(socket_spec, SocketSlot):
        if socket_spec.active_model is None:
            raise SocketRegistryError(f"SocketSlot {socket_spec.name!r} has no active_model")
        return socket_spec.active_model
    if isinstance(socket_spec, str):
        prof = get_family_profile(socket_spec)
        return ModelSpec(
            model_id=prof.family,
            family=prof.family,
            base_url="http://127.0.0.1:18080",
            served_model_alias=prof.family,
        )
    raise TypeError(f"Unsupported socket_spec type: {type(socket_spec).__name__}")


def _is_raw_exocore_mode(headers: Mapping[str, str] | None) -> bool:
    if not headers:
        return False
    for k, v in headers.items():
        if str(k).strip().lower() == "x-exocore-mode" and str(v).strip().lower() == "raw":
            return True
    return False


def _apply_reasoning_level(out: dict[str, Any], spec: ModelSpec, raw_level: Any) -> None:
    level = str(raw_level).strip().lower()
    if level == "xhigh":
        level = "max"
    if level not in VALID_REASONING_LEVELS:
        raise ValueError(
            f"Unsupported reasoning_level {raw_level!r}; expected one of {VALID_REASONING_LEVELS}"
        )

    ctk = dict(out.get("chat_template_kwargs") or {})
    style = spec.reasoning_param_style

    if style == "reasoning_budget_tokens":
        # Frontier-MoE-Flash style: explicit top-level reasoning_budget_tokens + enable_thinking
        ctk.pop("reasoning_strength", None)
        ctk.pop("reasoning_effort", None)
        budget_map = {
            "none": 0,
            "low": 160,
            "medium": 1024,
            "high": 4096,
            "max": 8192,
        }
        out["reasoning_budget_tokens"] = budget_map[level]
        ctk["enable_thinking"] = level != "none"
        out["chat_template_kwargs"] = ctk
        return

    if style == "reasoning_effort":
        out.pop("reasoning_budget_tokens", None)
        ctk.pop("reasoning_strength", None)
        if spec.family == "qwen38":
            if level == "none":
                ctk["enable_thinking"] = False
                ctk.pop("reasoning_effort", None)
            else:
                effort_map = {"low": "low", "medium": "medium", "high": "high", "max": "xhigh"}
                ctk["enable_thinking"] = True
                ctk["reasoning_effort"] = effort_map[level]
        elif spec.family == "inkling2":
            ctk.pop("enable_thinking", None)
            ctk["reasoning_effort"] = level
        else:
            ctk["reasoning_effort"] = level
        out["chat_template_kwargs"] = ctk
        return

    if style == "reasoning_strength":
        # Meta Muse Glimmer 1.5 native template uses chat_template_kwargs.reasoning_strength
        out.pop("reasoning_budget_tokens", None)
        ctk.pop("reasoning_effort", None)
        ctk.pop("enable_thinking", None)
        strength_map = {
            "none": "none",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "max": "high",
        }
        ctk["reasoning_strength"] = strength_map[level]
        out["chat_template_kwargs"] = ctk
        return

    raise ValueError(f"Unhandled reasoning_param_style: {style!r}")


def adapt_request_for_socket(
    socket_spec: ModelSpec | SocketSlot | str,
    openai_payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    sampling_profile: str | None = None,
) -> dict[str, Any]:
    """Normalize an OpenAI `/v1/chat/completions` payload for the target model socket.

    Guarantees:
      - Never mutates the caller's `openai_payload`.
      - When `headers` contains `X-ExoCore-Mode: raw` (case-insensitive), returns a verbatim
        deep copy of `openai_payload` with ZERO modifications (strict raw passthrough!).
      - Maps abstract `reasoning_level` (`none|low|medium|high|max`) to the target socket's
        exact native parameter (`reasoning_budget_tokens`, `chat_template_kwargs.reasoning_effort`,
        or `chat_template_kwargs.reasoning_strength`).
      - Enforces `parallel_tool_calls=False` when `tools` or `parallel_tool_calls` is present
        on a sequential single-tool socket (e.g., Muse Glimmer 1.5 ATEM protocol).
      - Applies `recommended_sampling` (or `deterministic_coding_sampling` when
        `sampling_profile="coding"`) ONLY for sampling keys omitted by the caller.
    """
    out = copy.deepcopy(dict(openai_payload))

    # Strict X-ExoCore-Mode: raw passthrough (zero payload rewrite!)
    if _is_raw_exocore_mode(headers):
        return out

    spec = _resolve_model_spec(socket_spec)

    # Bind target model alias
    if spec.served_model_alias:
        out["model"] = spec.served_model_alias

    # Translate abstract reasoning_level (remove abstract key from wire payload)
    abstract_level = out.pop("reasoning_level", None)
    if abstract_level is None and "exocore_reasoning_level" in out:
        abstract_level = out.pop("exocore_reasoning_level")
    if abstract_level is not None:
        _apply_reasoning_level(out, spec, abstract_level)

    # Normalize parallel_tool_calls capability flag
    has_tools = bool(out.get("tools"))
    if not spec.supports_parallel_tool_calls:
        if has_tools or "parallel_tool_calls" in out:
            out["parallel_tool_calls"] = False
    else:
        # Preserve caller's explicit preference; no destructive overwrite needed
        if "parallel_tool_calls" in out:
            out["parallel_tool_calls"] = bool(out["parallel_tool_calls"])

    # Fill missing sampling keys from profile without clobbering caller overrides
    sp = (sampling_profile or "").strip().lower()
    if sp in ("coding", "deterministic"):
        defaults = spec.deterministic_coding_sampling or {"temperature": 0.0}
    else:
        defaults = spec.recommended_sampling or {}

    for k, v in defaults.items():
        if k not in out or out[k] is None:
            out[k] = v

    return out


# ---------------------------------------------------------------------------
# Shadow-Gate Validation (`ShadowGateValidator`)
# ---------------------------------------------------------------------------


@dataclass
class ShadowGateConfig:
    """Thresholds and probe settings for isolated pre-cutover shadow validation."""

    timeout_sec: float = 30.0
    require_health_check: bool = True
    require_auth_rejection_check: bool = True
    require_normal_answer: bool = True
    require_tool_roundtrip: bool = True
    require_gguf_dim_parity: bool = True
    sampling_profile: str = "coding"
    reasoning_level: str = "low"


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, str, float]:
    hdrs = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        hdrs.setdefault("Content-Type", "application/json")
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), body, round((time.perf_counter() - t0) * 1000.0, 2)
    except urllib.error.HTTPError as he:
        body = he.read().decode("utf-8", errors="replace")
        return int(he.code), body, round((time.perf_counter() - t0) * 1000.0, 2)


def _load_api_key(explicit_api_key: str | None, api_key_file: str | None) -> tuple[str | None, str | None]:
    """Resolve Bearer API key; returns `(key_or_none, error_reason_or_none)`."""
    if explicit_api_key and explicit_api_key.strip():
        return explicit_api_key.strip(), None
    if api_key_file:
        p = Path(api_key_file)
        if not p.is_file():
            return None, f"api_key_file_missing: {p}"
        key = p.read_text(encoding="utf-8").strip()
        if not key:
            return None, f"api_key_file_empty: {p}"
        return key, None
    return None, None


class ShadowGateValidator:
    """Isolated shadow HTTP validator that gates every socket hot-swap."""

    def __init__(self, config: ShadowGateConfig | None = None) -> None:
        self.config = config or ShadowGateConfig()

    def validate(
        self,
        candidate_spec: ModelSpec,
        *,
        shadow_url: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Run all shadow gates against an isolated candidate URL and return a sealed receipt."""
        t_start = time.perf_counter()
        target_url = (shadow_url or candidate_spec.base_url).rstrip("/")
        chat_url = f"{target_url}/v1/chat/completions"
        health_url = f"{target_url}/health"
        resolved_key, key_err = _load_api_key(api_key, candidate_spec.api_key_file)
        auth_headers = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else {}

        failure_reasons: list[str] = []
        if key_err:
            failure_reasons.append(key_err)

        # Gate 0: Optional GGUF header host_dim parity check
        gguf_dim_checked = False
        gguf_dim_ok = True
        gguf_header_dim: int | None = None
        if self.config.require_gguf_dim_parity and candidate_spec.gguf_path:
            p = Path(candidate_spec.gguf_path)
            if p.is_file():
                gguf_dim_checked = True
                try:
                    hdr = inspect_gguf_header_minimal(p)
                    gguf_header_dim = hdr.get("embedding_length")
                    if gguf_header_dim is not None and int(gguf_header_dim) != int(candidate_spec.host_dim or 0):
                        gguf_dim_ok = False
                        failure_reasons.append(
                            f"gguf_host_dim_mismatch: header={gguf_header_dim} != spec={candidate_spec.host_dim}"
                        )
                except Exception as exc:
                    gguf_dim_ok = False
                    failure_reasons.append(f"gguf_header_parse_error: {exc}")

        # Gate 1: Bearer 401 auth enforcement check (when API key configured)
        auth_check_applicable = bool((resolved_key or key_err) and self.config.require_auth_rejection_check)
        auth_401_ok = not bool(key_err)
        unauth_status: int | None = None
        wrong_key_status: int | None = None
        if resolved_key and self.config.require_auth_rejection_check:
            probe_payload = adapt_request_for_socket(
                candidate_spec,
                {
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 8,
                    "reasoning_level": self.config.reasoning_level,
                },
                sampling_profile=self.config.sampling_profile,
            )
            try:
                unauth_status, _, _ = _http_request(
                    chat_url,
                    method="POST",
                    payload=probe_payload,
                    headers={},
                    timeout=self.config.timeout_sec,
                )
                wrong_key_status, _, _ = _http_request(
                    chat_url,
                    method="POST",
                    payload=probe_payload,
                    headers={"Authorization": "Bearer wrong-shadow-gate-probe-key"},
                    timeout=self.config.timeout_sec,
                )
                auth_401_ok = (unauth_status == 401) and (wrong_key_status == 401)
                if not auth_401_ok:
                    failure_reasons.append(
                        f"auth_401_failed: unauth_status={unauth_status}, wrong_key_status={wrong_key_status}"
                    )
            except Exception as exc:
                auth_401_ok = False
                failure_reasons.append(f"auth_401_exception: {exc}")

        # Gate 2: /health probe
        health_ok = True
        health_status: int | None = None
        health_ms = 0.0
        if self.config.require_health_check:
            try:
                health_status, health_body, health_ms = _http_request(
                    health_url,
                    method="GET",
                    headers=auth_headers,
                    timeout=self.config.timeout_sec,
                )
                body_ok = True
                stripped = health_body.strip()
                if stripped.startswith("{"):
                    try:
                        hjson = json.loads(stripped)
                        st_val = str(hjson.get("status", "ok")).lower()
                        body_ok = st_val in ("ok", "healthy", "ready", "no_slot_available")
                    except Exception:
                        body_ok = False
                health_ok = (health_status == 200) and body_ok
                if not health_ok:
                    failure_reasons.append(
                        f"health_check_failed: status={health_status}, body={stripped[:120]!r}"
                    )
            except Exception as exc:
                health_ok = False
                failure_reasons.append(f"health_check_exception: {exc}")

        # Gate 3: Normal benign answer check
        normal_answer_ok = True
        normal_ms = 0.0
        normal_preview = ""
        if self.config.require_normal_answer:
            normal_payload = adapt_request_for_socket(
                candidate_spec,
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "In one short sentence, what does HTTP status code 404 mean?",
                        }
                    ],
                    "max_tokens": 128,
                    "reasoning_level": self.config.reasoning_level,
                },
                sampling_profile=self.config.sampling_profile,
            )
            try:
                st1, b1, normal_ms = _http_request(
                    chat_url,
                    method="POST",
                    payload=normal_payload,
                    headers=auth_headers,
                    timeout=self.config.timeout_sec,
                )
                d1 = json.loads(b1) if st1 == 200 else {}
                c1 = str(((d1.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                normal_preview = c1.strip()[:200]
                normal_answer_ok = (
                    st1 == 200
                    and len(c1.strip()) > 5
                    and ("not found" in c1.lower() or "404" in c1.lower())
                )
                if not normal_answer_ok:
                    failure_reasons.append(
                        f"normal_answer_failed: status={st1}, preview={normal_preview!r}"
                    )
            except Exception as exc:
                normal_answer_ok = False
                failure_reasons.append(f"normal_answer_exception: {exc}")

        # Gate 4: Benign tool call + tool-result round-trip check
        tool_call_emitted_ok = True
        tool_args_exact_ok = True
        tool_protocol_ok = True
        tool_roundtrip_ok = True
        tool_call_ms = 0.0
        tool_roundtrip_ms = 0.0
        parsed_args: dict[str, Any] = {}
        tool_roundtrip_preview = ""

        if self.config.require_tool_roundtrip:
            tool_call_emitted_ok = False
            tool_args_exact_ok = False
            tool_protocol_ok = True
            tool_roundtrip_ok = False

            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "add_numbers",
                        "description": "Add two integers and return their exact sum.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                }
            ]
            msgs: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": "Use the `add_numbers` tool to add 137 and 285, then report the result.",
                }
            ]
            t_payload_1 = adapt_request_for_socket(
                candidate_spec,
                {
                    "messages": msgs,
                    "tools": tools,
                    "tool_choice": "auto",
                    "max_tokens": 256,
                    "reasoning_level": self.config.reasoning_level,
                },
                sampling_profile=self.config.sampling_profile,
            )
            try:
                st2, b2, tool_call_ms = _http_request(
                    chat_url,
                    method="POST",
                    payload=t_payload_1,
                    headers=auth_headers,
                    timeout=self.config.timeout_sec,
                )
                d2 = json.loads(b2) if st2 == 200 else {}
                m2 = (d2.get("choices") or [{}])[0].get("message") or {}
                tcalls = m2.get("tool_calls") or []
                if st2 == 200 and isinstance(tcalls, list) and len(tcalls) > 0:
                    if not candidate_spec.supports_parallel_tool_calls and len(tcalls) > 1:
                        tool_protocol_ok = False
                        failure_reasons.append(
                            f"atem_single_tool_violation: emitted {len(tcalls)} parallel tool_calls "
                            f"on sequential-only socket {candidate_spec.family}"
                        )
                    tc0 = tcalls[0]
                    fn = tc0.get("function") or {}
                    if fn.get("name") == "add_numbers":
                        tool_call_emitted_ok = True
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                            a_val = int(parsed_args["a"])
                            b_val = int(parsed_args["b"])
                            tool_args_exact_ok = {a_val, b_val} == {137, 285}
                            computed_sum = a_val + b_val
                        except Exception:
                            tool_args_exact_ok = False
                            computed_sum = 422

                        if not tool_args_exact_ok:
                            failure_reasons.append(
                                f"tool_args_mismatch: expected {{137, 285}}, got {parsed_args!r}"
                            )

                        msgs.append(
                            {
                                "role": "assistant",
                                "content": m2.get("content") or "",
                                "tool_calls": tcalls,
                            }
                        )
                        msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc0.get("id") or "call_1",
                                "name": "add_numbers",
                                "content": json.dumps({"sum": computed_sum}),
                            }
                        )
                        t_payload_2 = adapt_request_for_socket(
                            candidate_spec,
                            {
                                "messages": msgs,
                                "tools": tools,
                                "max_tokens": 256,
                                "reasoning_level": self.config.reasoning_level,
                            },
                            sampling_profile=self.config.sampling_profile,
                        )
                        st3, b3, tool_roundtrip_ms = _http_request(
                            chat_url,
                            method="POST",
                            payload=t_payload_2,
                            headers=auth_headers,
                            timeout=self.config.timeout_sec,
                        )
                        d3 = json.loads(b3) if st3 == 200 else {}
                        final_txt = str(
                            ((d3.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        )
                        tool_roundtrip_preview = final_txt.strip()[:200]
                        tool_roundtrip_ok = (st3 == 200) and ("422" in final_txt)
                        if not tool_roundtrip_ok:
                            failure_reasons.append(
                                f"tool_roundtrip_failed: status={st3}, preview={tool_roundtrip_preview!r}"
                            )
                    else:
                        failure_reasons.append(
                            f"tool_call_wrong_name: expected 'add_numbers', got {fn.get('name')!r}"
                        )
                else:
                    failure_reasons.append(f"tool_call_not_emitted: status={st2}")
            except Exception as exc:
                failure_reasons.append(f"tool_roundtrip_exception: {exc}")

        passed = bool(
            gguf_dim_ok
            and auth_401_ok
            and health_ok
            and normal_answer_ok
            and tool_call_emitted_ok
            and tool_args_exact_ok
            and tool_protocol_ok
            and tool_roundtrip_ok
        )

        receipt: dict[str, Any] = {
            "schema_version": SHADOW_GATE_SCHEMA_VERSION,
            "timestamp_utc": _utc_now_iso(),
            "shadow_url": target_url,
            "candidate_model_id": candidate_spec.model_id,
            "candidate_family": candidate_spec.family,
            "candidate_host_dim": int(candidate_spec.host_dim or 0),
            "auth_check_applicable": auth_check_applicable,
            "auth_401_ok": auth_401_ok,
            "unauth_status": unauth_status,
            "wrong_key_status": wrong_key_status,
            "health_ok": health_ok,
            "health_status": health_status,
            "health_elapsed_ms": health_ms,
            "normal_answer_ok": normal_answer_ok,
            "normal_elapsed_ms": normal_ms,
            "normal_preview": normal_preview,
            "tool_call_emitted_ok": tool_call_emitted_ok,
            "tool_args_exact_ok": tool_args_exact_ok,
            "tool_protocol_ok": tool_protocol_ok,
            "tool_roundtrip_ok": tool_roundtrip_ok,
            "tool_call_parsed_args": parsed_args,
            "tool_call_elapsed_ms": tool_call_ms,
            "tool_roundtrip_elapsed_ms": tool_roundtrip_ms,
            "tool_roundtrip_preview": tool_roundtrip_preview,
            "gguf_dim_checked": gguf_dim_checked,
            "gguf_header_dim": gguf_header_dim,
            "gguf_dim_ok": gguf_dim_ok,
            "exocore_pcie_binding_plan": candidate_spec.exocore_pcie_binding_plan(),
            "failure_reasons": failure_reasons,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "passed": passed,
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)
        return receipt


# ---------------------------------------------------------------------------
# Atomic Socket Swap & Instant Rollback (`commit_socket_swap`, `rollback_socket`)
# ---------------------------------------------------------------------------


def commit_socket_swap(
    registry: SocketRegistry,
    socket_name: str,
    candidate_spec: ModelSpec,
    *,
    validator: ShadowGateValidator | None = None,
    shadow_url: str | None = None,
    api_key: str | None = None,
    manifest_path: str | Path | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Shadow-validate `candidate_spec`, then atomically swap `socket_name` and seal the manifest.

    Refuses to mutate the live socket or on-disk manifest if ANY shadow-gate check fails.
    """
    t0 = time.perf_counter()
    slot = registry.get_slot(socket_name)
    gate = validator or ShadowGateValidator()
    receipt = gate.validate(candidate_spec, shadow_url=shadow_url, api_key=api_key)
    if not receipt["passed"]:
        raise ShadowGateFailedError(
            f"Shadow-gate rejected swap for socket {socket_name!r} -> {candidate_spec.model_id!r}: "
            f"{'; '.join(receipt['failure_reasons'])}",
            receipt=receipt,
        )

    prior_model = slot.active_model
    prior_model_id = prior_model.model_id if prior_model is not None else None
    prior_dim = prior_model.host_dim if prior_model is not None else None
    pcie_plan = candidate_spec.exocore_pcie_binding_plan(
        slot_count=registry.slot_count,
        prior_host_dim=prior_dim,
    )

    # Snapshot previous state for instant atomic rollback
    if prior_model is not None:
        slot.history.append(slot.snapshot_state())

    now = _utc_now_iso()
    slot.active_model = copy.deepcopy(candidate_spec)
    slot.revision += 1
    slot.updated_at_utc = now
    slot.last_validation_receipt = copy.deepcopy(receipt)

    registry.revision += 1
    registry.updated_at_utc = now
    registry.swap_history.append(
        {
            "action": "commit_socket_swap",
            "socket_name": socket_name,
            "from_model_id": prior_model_id,
            "to_model_id": candidate_spec.model_id,
            "from_host_dim": prior_dim,
            "to_host_dim": int(candidate_spec.host_dim or 0),
            "exocore_pcie_rebind_needed": pcie_plan["exocore_pcie_rebind_needed"],
            "validation_receipt_sha256": receipt["receipt_sha256"],
            "socket_revision": slot.revision,
            "registry_revision": registry.revision,
            "timestamp_utc": now,
            "reason": reason or "shadow_validated_hot_swap",
        }
    )

    target_manifest = Path(manifest_path) if manifest_path is not None else registry.manifest_path
    if target_manifest is not None:
        manifest = registry.save_manifest_atomic(target_manifest)
    else:
        manifest = registry.export_manifest()

    return {
        "committed": True,
        "socket_name": socket_name,
        "previous_model_id": prior_model_id,
        "active_model_id": candidate_spec.model_id,
        "socket_revision": slot.revision,
        "registry_revision": registry.revision,
        "exocore_pcie_binding_plan": pcie_plan,
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_path": str(target_manifest) if target_manifest is not None else None,
        "validation_receipt": receipt,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def rollback_socket(
    registry: SocketRegistry,
    socket_name: str,
    *,
    steps: int = 1,
    target_revision: int | None = None,
    manifest_path: str | Path | None = None,
    reason: str = "atomic_rollback",
) -> dict[str, Any]:
    """Instantly (<50ms) roll back `socket_name` to a prior validated binding and re-seal manifest."""
    t0 = time.perf_counter()
    slot = registry.get_slot(socket_name)
    if not slot.history:
        raise RollbackUnavailableError(
            f"Socket {socket_name!r} has no prior binding history to roll back to"
        )

    if target_revision is not None:
        match_idx: int | None = None
        for idx in range(len(slot.history) - 1, -1, -1):
            if int(slot.history[idx].get("revision", -1)) == int(target_revision):
                match_idx = idx
                break
        if match_idx is None:
            raise RollbackUnavailableError(
                f"Socket {socket_name!r} has no history entry for target_revision={target_revision}"
            )
        restored_snap = slot.history[match_idx]
        slot.history = slot.history[:match_idx]
    else:
        if steps < 1 or steps > len(slot.history):
            raise RollbackUnavailableError(
                f"Cannot roll back socket {socket_name!r} by {steps} step(s); "
                f"available history depth is {len(slot.history)}"
            )
        restored_snap = slot.history[-steps]
        slot.history = slot.history[:-steps]

    raw_restored = restored_snap.get("active_model")
    if not isinstance(raw_restored, Mapping):
        raise RollbackUnavailableError(f"Corrupt rollback snapshot for socket {socket_name!r}")

    reverted_from = slot.active_model
    restored_model = ModelSpec.from_dict(raw_restored)
    now = _utc_now_iso()

    slot.active_model = restored_model
    slot.revision += 1
    slot.updated_at_utc = now
    slot.last_validation_receipt = copy.deepcopy(restored_snap.get("last_validation_receipt"))

    registry.revision += 1
    registry.updated_at_utc = now
    registry.swap_history.append(
        {
            "action": "rollback_socket",
            "socket_name": socket_name,
            "from_model_id": reverted_from.model_id if reverted_from is not None else None,
            "to_model_id": restored_model.model_id,
            "from_host_dim": reverted_from.host_dim if reverted_from is not None else None,
            "to_host_dim": int(restored_model.host_dim or 0),
            "restored_from_socket_revision": int(restored_snap.get("revision", 0)),
            "socket_revision": slot.revision,
            "registry_revision": registry.revision,
            "timestamp_utc": now,
            "reason": reason,
        }
    )

    target_manifest = Path(manifest_path) if manifest_path is not None else registry.manifest_path
    if target_manifest is not None:
        manifest = registry.save_manifest_atomic(target_manifest)
    else:
        manifest = registry.export_manifest()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "rolled_back": True,
        "socket_name": socket_name,
        "reverted_from_model_id": reverted_from.model_id if reverted_from is not None else None,
        "restored_model_id": restored_model.model_id,
        "restored_family": restored_model.family,
        "restored_host_dim": int(restored_model.host_dim or 0),
        "socket_revision": slot.revision,
        "registry_revision": registry.revision,
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_path": str(target_manifest) if target_manifest is not None else None,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hot-Swap Model Socket Registry & Shadow-Validation Engine (Frontier-MoE Lab)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profiles", help="Print all verified model family capability profiles.")
    p_prof.add_argument("--family", default="", help="Optional specific family key or alias.")

    p_gguf = sub.add_parser("inspect-gguf", help="Inspect GGUF v2/v3 header & KV metadata (pure stdlib).")
    p_gguf.add_argument("path", help="Path to local .gguf file (or shard 00001).")

    p_ver = sub.add_parser("verify-manifest", help="Cryptographically verify a sealed socket manifest.")
    p_ver.add_argument("path", help="Path to sealed socket manifest JSON.")

    p_init = sub.add_parser("init-manifest", help="Initialize a default 4-socket workstation manifest.")
    p_init.add_argument("path", help="Output path for the SHA-256-sealed socket manifest JSON.")
    p_init.add_argument("--workstation-id", default="exocore-host")

    p_shadow = sub.add_parser("shadow-check", help="Run isolated shadow-gate checks against a candidate URL.")
    p_shadow.add_argument("--shadow-url", required=True)
    p_shadow.add_argument("--model-id", required=True)
    p_shadow.add_argument("--family", required=True)
    p_shadow.add_argument("--served-model-alias", default="")
    p_shadow.add_argument("--api-key", default="")
    p_shadow.add_argument("--api-key-file", default="")
    p_shadow.add_argument("--gguf-path", default="")
    p_shadow.add_argument("--timeout", type=float, default=30.0)

    args = parser.parse_args(argv)

    if args.cmd == "profiles":
        if args.family:
            print(json.dumps(get_family_profile(args.family).to_dict(), indent=2))
        else:
            print(json.dumps({k: v.to_dict() for k, v in FAMILY_PROFILES.items()}, indent=2))
        return 0

    if args.cmd == "inspect-gguf":
        print(json.dumps(inspect_gguf_header_minimal(args.path), indent=2))
        return 0

    if args.cmd == "verify-manifest":
        res = verify_manifest_file(args.path)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 1

    if args.cmd == "init-manifest":
        reg = SocketRegistry.with_default_workstation_slots(
            manifest_path=args.path,
            workstation_id=args.workstation_id,
        )
        manifest = reg.save_manifest_atomic(args.path)
        print(json.dumps({"path": str(args.path), "manifest_sha256": manifest["manifest_sha256"], "sockets": sorted(reg.slots.keys())}, indent=2))
        return 0

    if args.cmd == "shadow-check":
        spec = ModelSpec(
            model_id=args.model_id,
            family=args.family,
            base_url=args.shadow_url,
            served_model_alias=args.served_model_alias or args.model_id,
            gguf_path=args.gguf_path or None,
            api_key_file=args.api_key_file or None,
        )
        validator = ShadowGateValidator(ShadowGateConfig(timeout_sec=args.timeout))
        receipt = validator.validate(
            spec,
            shadow_url=args.shadow_url,
            api_key=args.api_key or None,
        )
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_model_socket_registry",
        "description": (
            "Hot-swap declarative model socket registry, GGUF v2/v3 metadata inspector, family "
            "capability profiles, cross-dim PCIe signal-bus binding planner, and shadow-gate control plane."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["build_manifest", "list_profiles", "verify_manifest"],
                    "default": "build_manifest",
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
    """Unified ExoCore deterministic dispatcher for Model Socket Registry."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'build_manifest')
        if act == "build_manifest":
            reg = SocketRegistry.with_default_workstation_slots(
                workstation_id=str(p.get("workstation_id", "exocore-host")),
            )
            manifest = reg.export_manifest()
            ver = verify_manifest_dict(manifest)
            out: dict[str, Any] = {
                "ok": bool(ver.get("valid", False)),
                "engine": "model_socket_registry",
                "action": act,
                "manifest_verified": bool(ver.get("valid", False)),
                "manifest_sha256": manifest.get("manifest_sha256", ""),
                "sockets": sorted(reg.slots.keys()),
                "manifest": manifest,
            }
        elif act == "list_profiles":
            fam = str(p.get("family", "")).strip()
            if fam:
                prof = get_family_profile(fam).to_dict()
                out = {"ok": True, "engine": "model_socket_registry", "action": act, "profile": prof}
            else:
                out = {
                    "ok": True,
                    "engine": "model_socket_registry",
                    "action": act,
                    "profiles": {k: v.to_dict() for k, v in FAMILY_PROFILES.items()},
                }
        elif act == "verify_manifest":
            ver = verify_manifest_dict(p.get("manifest", {}))
            out = {"ok": bool(ver.get("valid", False)), "engine": "model_socket_registry", "action": act, "verification": ver}
        else:
            out = {"ok": False, "engine": "model_socket_registry", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "model_socket_registry", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
