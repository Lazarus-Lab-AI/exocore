#!/usr/bin/env python3
"""Task-8 4x NVIDIA Tesla V100 32GB (Volta sm_70) Day-1 Automated Hardware Bring-Up
& Real GPU Offload Certification Verifier.

Tailored for ExoCore Dual-Socket Workstation (`exocore-host`: Dual Xeon Haswell-EP 28C,
503 GiB DDR4, 1300W PSU derated to ~1000-1100W on 110-120V US mains, passive
4x Tesla V100 32GB PCIe Gen3 cards with 85C HBM2 thermal ceiling and no NVLink).

Implements three strict, zero-shortcut verification gates plus a canonical
SHA-256-sealed Task-8 certification receipt:

  1. Strict Volta `sm_70` Hardware Telemetry Parser & Auditor
     (`parse_nvidia_smi_csv`, `audit_v100_hardware_state`):
       - Exact GPU count verification (`expected_gpus=4`), Volta architecture &
         32768 MiB HBM2 capacity verification (`Tesla V100` / `sm_70`),
       - CUDA toolchain safety gate (`12.6-12.8` PASS; `12.9+` WARN for known
         `sm_70` `cudaMalloc` OOM bug; `>= 13.0` HARD FAIL since Volta was
         dropped; `< 11.8` HARD FAIL),
       - Persistence mode (`Enabled`) & Workstation-1300W 1300W PSU power-limit audit
         (`<= 180W` per card PASS; warns/flags `> 180W` and uncapped `250W` PSU
         OCP hazard),
       - Passive V100 HBM2 thermal safety gate (`< 78C` PASS, `78-84C` WARN,
         `>= 85C` HARD FAIL),
       - PCIe Gen3 link width/speed audit (flags `x1`/`x2` critical degradation
         and `x4` / `< Gen3` bottleneck vs `x16`/`x8` Gen3),
       - Uncorrected ECC error gate (`== 0` required; any `> 0` is HARD FAIL).

  2. Real GPU Offload & Speed Verification Gate
     (`parse_llama_server_offload_log`, `parse_compute_apps_csv`,
      `verify_real_v100_offload_and_speed`):
       - Enforces ExoCore explicit rule: never assume newer-GPU numbers apply on
         Volta; verify actual `sm_70` offload and live `tok/s` directly.
       - Audits `llama-server` startup logs for `offloaded X/Y layers to GPU`,
         non-zero `CUDA0..CUDA3` HBM2 buffer allocations, absence of CUDA init /
         OOM errors, and absence of Volta `sm_70` `BF16` emulation traps.
       - Audits `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory` VRAM
         allocations (refusing certification if VRAM is near-zero — silent CPU
         fallback is caught immediately).
       - Executes a real live HTTP prompt/generation check verifying non-empty
         output, `tok/s > min_expected_tps`, and `vram_used_mib >= min_vram_mib`.

  3. Thermal Soak Monitor (`evaluate_thermal_soak_samples`, `parse_thermal_soak_csv`)
     & Canonical SHA-256 Task-8 Certification Receipt
     (`seal_task8_certification`, `verify_task8_certification`):
       - Evaluates multi-sample thermal/power/clock/ECC/throttle soak logs
         (`max_temp_c < 82.0`, `throttle_events == 0`, `ecc_errors == 0`) and
         gates conditional `nvdriver` HBM2 OC eligibility strictly on
         `max_temp_c < 78.0 and ecc_errors == 0 and throttle_events == 0`.
       - Emits and verifies canonical SHA-256-sealed receipts using schema
         `exocore.task8_v100_certification.v1` with tamper detection
         and internal consistency enforcement.

100% Python stdlib only: zero third-party dependencies, zero `shell=True`,
zero `eval`/`exec`/`compile`.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import hmac
import io
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants, Thresholds & Schema Identifiers
# ---------------------------------------------------------------------------

TASK8_CERTIFICATION_SCHEMA = "exocore.task8_v100_certification.v1"

EXPECTED_V100_COUNT = 4
EXPECTED_V100_SM_ARCH = "7.0"
EXPECTED_V100_NOMINAL_VRAM_MIB = 32768
MIN_V100_32GB_VRAM_MIB = 32000  # Allows ECC-reserved ~32510 MiB, rejects 16GB (16384 MiB)

HOST_1300W_SAFE_POWER_LIMIT_W = 180.0
HOST_1300W_UNCAPPED_V100_TDP_W = 250.0
HOST_1300W_NON_GPU_SYSTEM_PEAK_W = 400.0  # Dual Xeon Haswell-EP 28C (~270W) + 503 GiB DDR4 (~80W) + NVMe/fans (~50W)
HOST_1300W_120V_DERATED_PSU_W = 1100.0
HOST_1300W_240V_RATED_PSU_W = 1300.0

V100_TEMP_WARN_C = 78.0
V100_TEMP_HARD_FAIL_C = 85.0  # Passive V100 HBM2 thermal ceiling
V100_SOAK_MAX_TEMP_C = 82.0
V100_NVDRIVER_HBM_OC_MAX_TEMP_C = 78.0

CUDA_MIN_SUPPORTED = (11, 8)
CUDA_RECOMMENDED_MIN = (12, 6)
CUDA_RECOMMENDED_MAX = (12, 8)
CUDA_SM70_OOM_WARN_MIN = (12, 9)
CUDA_VOLTA_DROPPED_MIN = (13, 0)

PCIE_MIN_GEN = 3
PCIE_MIN_WIDTH_PASS = 8
PCIE_MIN_WIDTH_WARN = 4

# NVML clocks_throttle_reasons.active bitmask definitions
NVML_THROTTLE_GPU_IDLE = 0x0000000000000001
NVML_THROTTLE_APP_CLOCKS = 0x0000000000000002
NVML_THROTTLE_SW_POWER_CAP = 0x0000000000000004
NVML_THROTTLE_HW_SLOWDOWN = 0x0000000000000008
NVML_THROTTLE_SYNC_BOOST = 0x0000000000000010
NVML_THROTTLE_SW_THERMAL = 0x0000000000000020
NVML_THROTTLE_HW_THERMAL = 0x0000000000000040
NVML_THROTTLE_HW_POWER_BRAKE = 0x0000000000000080
NVML_THROTTLE_DISPLAY_CLOCK = 0x0000000000000100

HAZARD_THROTTLE_MASK = (
    NVML_THROTTLE_HW_SLOWDOWN
    | NVML_THROTTLE_SW_THERMAL
    | NVML_THROTTLE_HW_THERMAL
    | NVML_THROTTLE_HW_POWER_BRAKE
)

DEFAULT_NVIDIA_SMI_QUERY_FIELDS: tuple[str, ...] = (
    "index",
    "uuid",
    "name",
    "pci.bus_id",
    "driver_version",
    "memory.total",
    "memory.used",
    "persistence_mode",
    "power.limit",
    "power.draw",
    "temperature.gpu",
    "pcie.link.gen.current",
    "pcie.link.gen.max",
    "pcie.link.width.current",
    "pcie.link.width.max",
    "ecc.errors.uncorrected.volatile.total",
    "ecc.errors.uncorrected.aggregate.total",
)

DEFAULT_COMPUTE_APPS_QUERY_FIELDS: tuple[str, ...] = (
    "pid",
    "gpu_uuid",
    "used_memory",
)

DEFAULT_SOAK_QUERY_FIELDS: tuple[str, ...] = (
    "timestamp",
    "index",
    "temperature.gpu",
    "power.draw",
    "clocks.current.sm",
    "clocks.current.memory",
    "ecc.errors.uncorrected.volatile.total",
    "clocks_throttle_reasons.active",
)

_MISSING_TOKENS = frozenset(
    {
        "",
        "n/a",
        "[n/a]",
        "na",
        "none",
        "null",
        "[not supported]",
        "not supported",
        "[unknown error]",
        "unknown",
    }
)

_HEADER_ALIAS_MAP: dict[str, str] = {
    "index": "index",
    "gpu_index": "index",
    "uuid": "uuid",
    "gpu_uuid": "uuid",
    "name": "name",
    "gpu_name": "name",
    "pci.bus_id": "pci_bus_id",
    "gpu_bus_id": "pci_bus_id",
    "pci_bus_id": "pci_bus_id",
    "driver_version": "driver_version",
    "compute_cap": "compute_cap",
    "memory.total": "memory_total_mib",
    "memory_total": "memory_total_mib",
    "memory_total_mib": "memory_total_mib",
    "memory.used": "memory_used_mib",
    "memory_used": "memory_used_mib",
    "memory_used_mib": "memory_used_mib",
    "memory.free": "memory_free_mib",
    "persistence_mode": "persistence_mode",
    "power.limit": "power_limit_w",
    "enforced.power.limit": "power_limit_w",
    "power.management.limit": "power_limit_w",
    "power_limit": "power_limit_w",
    "power_limit_w": "power_limit_w",
    "power.draw": "power_draw_w",
    "power_draw": "power_draw_w",
    "power_draw_w": "power_draw_w",
    "temperature.gpu": "temperature_c",
    "temperature_gpu": "temperature_c",
    "temperature_c": "temperature_c",
    "temp_c": "temperature_c",
    "temperature.memory": "memory_temperature_c",
    "memory_temperature_c": "memory_temperature_c",
    "pcie.link.gen.current": "pcie_gen_current",
    "pcie_gen_current": "pcie_gen_current",
    "link_gen_current": "pcie_gen_current",
    "pcie.link.gen.max": "pcie_gen_max",
    "pcie_gen_max": "pcie_gen_max",
    "link_gen_max": "pcie_gen_max",
    "pcie.link.width.current": "pcie_width_current",
    "pcie_width_current": "pcie_width_current",
    "link_width_current": "pcie_width_current",
    "pcie.link.width.max": "pcie_width_max",
    "pcie_width_max": "pcie_width_max",
    "link_width_max": "pcie_width_max",
    "ecc.errors.uncorrected.volatile.total": "ecc_uncorrected_volatile",
    "ecc.errors.uncorrected.total": "ecc_uncorrected_volatile",
    "ecc_errors_uncorrected": "ecc_uncorrected_volatile",
    "ecc_uncorrected_volatile": "ecc_uncorrected_volatile",
    "ecc.errors.uncorrected.aggregate.total": "ecc_uncorrected_aggregate",
    "ecc_uncorrected_aggregate": "ecc_uncorrected_aggregate",
    "ecc.mode.current": "ecc_mode",
    "clocks.current.sm": "sm_clock_mhz",
    "clocks.sm": "sm_clock_mhz",
    "sm_clock_mhz": "sm_clock_mhz",
    "clocks.current.memory": "mem_clock_mhz",
    "clocks.mem": "mem_clock_mhz",
    "mem_clock_mhz": "mem_clock_mhz",
    "clocks_throttle_reasons.active": "throttle_reasons_hex",
    "clocks_event_reasons.active": "throttle_reasons_hex",
    "throttle_reasons_hex": "throttle_reasons_hex",
    "utilization.gpu": "utilization_gpu_pct",
    "utilization.memory": "utilization_mem_pct",
    "timestamp": "timestamp",
    "timestamp_sec": "timestamp_sec",
}

_COMPUTE_APP_ALIAS_MAP: dict[str, str] = {
    "pid": "pid",
    "gpu_uuid": "gpu_uuid",
    "uuid": "gpu_uuid",
    "used_memory": "used_memory_mib",
    "used_gpu_memory": "used_memory_mib",
    "used_memory_mib": "used_memory_mib",
    "process_name": "process_name",
    "name": "process_name",
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_CUDA_BANNER_RE = re.compile(r"CUDA\s+Version\s*:\s*(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_BARE_VERSION_RE = re.compile(r"\b(\d+\.\d+(?:\.\d+)?)\b")

_OFFLOAD_LAYERS_RE = re.compile(
    r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU",
    re.IGNORECASE,
)
_CUDA_DEVICE_FOUND_RE = re.compile(
    r"Device\s+(\d+)\s*:\s*([^,\n]+?)(?:,\s*compute\s+capability\s+(\d+\.\d+))?",
    re.IGNORECASE,
)
_CUDA_BUFFER_RE = re.compile(
    r"\bCUDA(\d+)\b[^=\n]*?\bbuffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|KiB|B)\b",
    re.IGNORECASE,
)
_HOST_OR_CPU_BUFFER_RE = re.compile(
    r"\b(CUDA_Host|CPU)\b[^=\n]*?\bbuffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|KiB|B)\b",
    re.IGNORECASE,
)
_CUDA_FATAL_LOG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ggml_cuda_init\s*:\s*failed", re.IGNORECASE),
    re.compile(r"no\s+CUDA(?:-capable)?\s+devices?\s+(?:are\s+)?(?:detected|found)", re.IGNORECASE),
    re.compile(r"cudaMalloc\s+failed", re.IGNORECASE),
    re.compile(r"CUDA\s+(?:error|out\s+of\s+memory)", re.IGNORECASE),
    re.compile(r"failed\s+to\s+allocate\s+CUDA\d+\s+buffer", re.IGNORECASE),
)
_ROW_SPLIT_RE = re.compile(
    r"(?:--split-mode\s+row\b|split[_\s-]?mode\s*[:=]\s*row\b)",
    re.IGNORECASE,
)

# BF16 Volta sm_70 emulation trap detectors (with explicit negative-context exclusion)
_BF16_BENIGN_EXCLUSION_RE = re.compile(
    r"(?:"
    r"\b0\s+bf16\b"
    r"|\bno\s+bf16\b"
    r"|\bzero\s+bf16\b"
    r"|\brepack(?:ed|ing)?\b.*\bbf16\b.*\b(?:f16|fp16|q8_0)\b"
    r"|\bbf16\b.*\b(?:->|to)\s*(?:f16|fp16|q8_0)\b"
    r"|\bassigned\s+to\s+device\s+CPU\b"
    r"|\b=CPU\b"
    r"|\bbf16\s*[:=]\s*(?:0|false|off|none|disabled)\b"
    r")",
    re.IGNORECASE,
)
_BF16_TRAP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"file\s+type\s*=\s*(?:MOSTLY_)?BF16\b", re.IGNORECASE),
    re.compile(r"\bGGML_TYPE_BF16\b", re.IGNORECASE),
    re.compile(r"\bCUDA\d+\b[^\n]*\b(?:bf16|bfloat16)\b", re.IGNORECASE),
    re.compile(r"\b(?:bf16|bfloat16)\b[^\n]*\bCUDA\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:type_k|type_v|kv_type|mmproj|draft)\b[^\n]*\b(?:bf16|bfloat16)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:bf16|bfloat16)\b[^\n]*(?:emulat|fallback|not\s+(?:natively\s+)?support|unsupported|simt|slow)",
        re.IGNORECASE,
    ),
    re.compile(r"bf16_mma_hardware_available\s*\(\s*700\s*\)\s*==?\s*(?:false|0)", re.IGNORECASE),
)


# ---------------------------------------------------------------------------
# Internal Helpers (UTC, Canonical JSON, Numeric & Version Parsing)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _normalize_header(raw: str) -> str:
    # Strip unit bracket suffixes like "memory.total [MiB]" -> "memory.total"
    cleaned = re.sub(r"\[[^\]]*\]", "", raw).strip().lower()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned


def _is_missing_cell(raw: str | None) -> bool:
    if raw is None:
        return True
    return raw.strip().lower() in _MISSING_TOKENS


def _parse_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if _is_missing_cell(text):
        return None
    match = _NUM_RE.search(text)
    if not match:
        return None
    val = float(match.group(0))
    return val if math.isfinite(val) else None


def _parse_int(raw: Any) -> int | None:
    val = _parse_float(raw)
    if val is None:
        return None
    return int(round(val))


def _parse_persistence_mode(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "Enabled" if raw else "Disabled"
    text = str(raw).strip().lower()
    if _is_missing_cell(text):
        return None
    if text in {"enabled", "on", "1", "true", "yes"}:
        return "Enabled"
    if text in {"disabled", "off", "0", "false", "no"}:
        return "Disabled"
    return str(raw).strip()


def _parse_pcie_gen(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if _is_missing_cell(text):
        return None
    m = re.search(r"(?:gen\s*)?(\d+)", text, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _parse_pcie_width(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if _is_missing_cell(text):
        return None
    m = re.search(r"x?\s*(\d+)\s*x?", text, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _to_mib(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u == "mib":
        return value
    if u == "gib":
        return value * 1024.0
    if u == "mb":
        return value * (1_000_000.0 / (1024.0 * 1024.0))
    if u == "gb":
        return value * (1_000_000_000.0 / (1024.0 * 1024.0))
    if u == "kib":
        return value / 1024.0
    if u == "b":
        return value / (1024.0 * 1024.0)
    return value


def parse_cuda_version(text: str | None) -> str | None:
    """Extract a CUDA version string (e.g. '12.8' or '12.9') from a bare version,
    an `nvidia-smi` banner, or `nvcc --version` output.
    """
    if not text:
        return None
    s = str(text).strip()
    if not s:
        return None
    for pat in (_CUDA_BANNER_RE, _NVCC_RELEASE_RE):
        m = pat.search(s)
        if m:
            return m.group(1)
    # Bare version like "12.8" or "12.8.1"
    m_full = re.fullmatch(r"v?(\d+\.\d+(?:\.\d+)?)", s, re.IGNORECASE)
    if m_full:
        return m_full.group(1)
    m_any = _BARE_VERSION_RE.search(s)
    return m_any.group(1) if m_any else None


def parse_version_tuple(version: str) -> tuple[int, int, int]:
    """Parse '12.8' or '12.8.93' into a 3-tuple of ints `(major, minor, patch)`."""
    parsed = parse_cuda_version(version)
    if not parsed:
        raise ValueError(f"Unable to parse version string: {version!r}")
    parts = [int(p) for p in parsed.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _parse_throttle_mask(raw: Any) -> tuple[int | None, bool, bool]:
    """Return `(mask_int, hazard_throttle_active, sw_power_cap_active)`."""
    if raw is None:
        return (None, False, False)
    if isinstance(raw, bool):
        return (None, raw, False)
    if isinstance(raw, int):
        return (
            raw,
            bool(raw & HAZARD_THROTTLE_MASK),
            bool(raw & NVML_THROTTLE_SW_POWER_CAP),
        )
    text = str(raw).strip()
    if _is_missing_cell(text):
        return (None, False, False)
    lower = text.lower()
    if lower in {"not active", "none", "false", "0", "0x0"}:
        return (0, False, False)
    if lower.startswith("0x"):
        try:
            mask = int(lower, 16)
            return (
                mask,
                bool(mask & HAZARD_THROTTLE_MASK),
                bool(mask & NVML_THROTTLE_SW_POWER_CAP),
            )
        except ValueError:
            pass
    if lower.isdigit():
        mask = int(lower, 10)
        return (
            mask,
            bool(mask & HAZARD_THROTTLE_MASK),
            bool(mask & NVML_THROTTLE_SW_POWER_CAP),
        )
    hazard_keywords = (
        "thermal",
        "hw_slowdown",
        "hw slowdown",
        "power_brake",
        "power brake",
        "active",
        "true",
    )
    sw_pcap = "sw_power_cap" in lower or "sw power cap" in lower
    hazard = any(k in lower for k in hazard_keywords) and not (
        "not active" in lower or lower == "gpu_idle"
    )
    return (None, hazard, sw_pcap)


def _parse_timestamp_to_sec(raw: Any, fallback_index: int) -> float:
    if raw is None:
        return float(fallback_index)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    text = str(raw).strip()
    if _is_missing_cell(text):
        return float(fallback_index)
    try:
        return float(text)
    except ValueError:
        pass
    # Common nvidia-smi timestamp formats: "2026/12/19 04:00:01.123" or ISO-8601
    for fmt in (
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return float(fallback_index)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuTelemetry:
    """Normalized per-GPU telemetry parsed from `nvidia-smi --query-gpu=...` CSV."""

    index: int
    name: str
    uuid: str = ""
    pci_bus_id: str = ""
    driver_version: str = ""
    compute_cap: str | None = None
    memory_total_mib: int | None = None
    memory_used_mib: int | None = None
    memory_free_mib: int | None = None
    persistence_mode: str | None = None
    power_limit_w: float | None = None
    power_draw_w: float | None = None
    temperature_c: float | None = None
    memory_temperature_c: float | None = None
    pcie_gen_current: int | None = None
    pcie_gen_max: int | None = None
    pcie_width_current: int | None = None
    pcie_width_max: int | None = None
    ecc_uncorrected_volatile: int | None = None
    ecc_uncorrected_aggregate: int | None = None
    ecc_mode: str | None = None
    sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    throttle_reasons_hex: str | None = None
    utilization_gpu_pct: float | None = None
    utilization_mem_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditFinding:
    """Single deterministic check result (PASS / WARN / FAIL) with remediation."""

    check_id: str
    severity: str  # "PASS", "WARN", "FAIL"
    message: str
    gpu_index: int | None = None
    observed: Any = None
    expected: Any = None
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareAuditResult:
    """Structured result from `audit_v100_hardware_state`."""

    status: str  # "PASS", "WARN", "FAIL"
    passed: bool
    hard_failed: bool
    expected_gpus: int
    detected_gpus: int
    cuda_version: str | None
    nvcc_cuda_version: str | None
    cuda_status: str  # "PASS", "WARN", "FAIL", "UNKNOWN"
    total_vram_mib: int
    total_power_limit_w: float | None
    estimated_host_1300w_peak_w: float | None
    psu_hazard_detected: bool
    max_temp_c: float | None
    total_ecc_uncorrected_errors: int
    gpus: list[GpuTelemetry] = field(default_factory=list)
    checks: list[AuditFinding] = field(default_factory=list)
    failures: list[AuditFinding] = field(default_factory=list)
    warnings: list[AuditFinding] = field(default_factory=list)
    remediation_commands: list[str] = field(default_factory=list)
    audited_at_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "hard_failed": self.hard_failed,
            "expected_gpus": self.expected_gpus,
            "detected_gpus": self.detected_gpus,
            "cuda_version": self.cuda_version,
            "nvcc_cuda_version": self.nvcc_cuda_version,
            "cuda_status": self.cuda_status,
            "total_vram_mib": self.total_vram_mib,
            "total_power_limit_w": self.total_power_limit_w,
            "estimated_host_1300w_peak_w": self.estimated_host_1300w_peak_w,
            "psu_hazard_detected": self.psu_hazard_detected,
            "max_temp_c": self.max_temp_c,
            "total_ecc_uncorrected_errors": self.total_ecc_uncorrected_errors,
            "gpus": [g.to_dict() for g in self.gpus],
            "checks": [c.to_dict() for c in self.checks],
            "failures": [f.to_dict() for f in self.failures],
            "warnings": [w.to_dict() for w in self.warnings],
            "remediation_commands": list(self.remediation_commands),
            "audited_at_utc": self.audited_at_utc,
        }


@dataclass(frozen=True)
class ComputeAppAllocation:
    """Single GPU process allocation from `nvidia-smi --query-compute-apps=...`."""

    pid: int
    gpu_uuid: str
    used_memory_mib: float
    process_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LlamaServerLogAudit:
    """Parsed Volta `sm_70` offload evidence from `llama-server` startup logs."""

    cuda_devices_discovered: list[dict[str, Any]]
    layer_offload_entries: list[dict[str, int]]
    offloaded_layers: int
    total_layers: int
    cuda_buffer_mib_by_device: dict[str, float]
    total_cuda_buffer_mib: float
    cpu_or_host_buffer_mib_by_device: dict[str, float]
    bf16_trap_detected: bool
    bf16_trap_lines: list[str]
    cuda_error_detected: bool
    cuda_error_lines: list[str]
    pcie_row_split_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiveGenerationProbe:
    """Result of executing a real live prompt/generation HTTP check."""

    ok: bool
    base_url: str
    endpoint: str
    http_status: int | None
    model: str | None
    completion_tokens: int
    prompt_tokens: int
    elapsed_sec: float
    wall_clock_tps: float
    server_reported_tps: float | None
    measured_tps: float
    response_preview: str
    health_ok: bool | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OffloadVerificationResult:
    """Combined Gate-2 verdict proving genuine Volta GPU offload & tok/s."""

    offload_verified: bool
    status: str  # "PASS", "FAIL"
    silent_cpu_fallback_detected: bool
    vram_used_mib: float
    min_vram_mib: float
    active_gpu_count: int
    active_gpu_uuids: list[str]
    per_gpu_vram_mib: dict[str, float]
    measured_tps: float
    min_expected_tps: float
    log_audit: LlamaServerLogAudit
    compute_apps: list[ComputeAppAllocation]
    generation_probe: LiveGenerationProbe
    failures: list[AuditFinding] = field(default_factory=list)
    warnings: list[AuditFinding] = field(default_factory=list)
    verified_at_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "offload_verified": self.offload_verified,
            "status": self.status,
            "silent_cpu_fallback_detected": self.silent_cpu_fallback_detected,
            "vram_used_mib": round(self.vram_used_mib, 3),
            "min_vram_mib": self.min_vram_mib,
            "active_gpu_count": self.active_gpu_count,
            "active_gpu_uuids": list(self.active_gpu_uuids),
            "per_gpu_vram_mib": {k: round(v, 3) for k, v in self.per_gpu_vram_mib.items()},
            "measured_tps": round(self.measured_tps, 4),
            "min_expected_tps": self.min_expected_tps,
            "log_audit": self.log_audit.to_dict(),
            "compute_apps": [a.to_dict() for a in self.compute_apps],
            "generation_probe": self.generation_probe.to_dict(),
            "failures": [f.to_dict() for f in self.failures],
            "warnings": [w.to_dict() for w in self.warnings],
            "verified_at_utc": self.verified_at_utc,
        }


@dataclass(frozen=True)
class ThermalSoakSample:
    """Single GPU telemetry observation during sustained thermal soak."""

    timestamp_sec: float
    gpu_index: int
    temperature_c: float
    power_draw_w: float = 0.0
    sm_clock_mhz: float = 0.0
    mem_clock_mhz: float = 877.0
    ecc_uncorrected_errors: int = 0
    throttle_reasons_hex: str = "0x0000000000000000"
    throttle_active: bool | None = None
    memory_temperature_c: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThermalSoakResult:
    """Result from `evaluate_thermal_soak_samples` including `nvdriver` HBM OC gate."""

    soak_passed: bool
    status: str  # "PASS", "FAIL"
    nvdriver_hbm_oc_eligible: bool
    sample_count: int
    gpu_count: int
    duration_sec: float
    max_temp_c: float | None
    mean_temp_c: float | None
    max_memory_temp_c: float | None
    max_power_draw_w: float | None
    mean_power_draw_w: float | None
    min_sm_clock_mhz: float | None
    mean_sm_clock_mhz: float | None
    throttle_events: int
    sw_power_cap_events: int
    ecc_errors: int
    max_soak_temp_threshold_c: float
    nvdriver_hbm_oc_temp_threshold_c: float
    per_gpu: dict[str, dict[str, Any]]
    failures: list[AuditFinding] = field(default_factory=list)
    warnings: list[AuditFinding] = field(default_factory=list)
    evaluated_at_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "soak_passed": self.soak_passed,
            "status": self.status,
            "nvdriver_hbm_oc_eligible": self.nvdriver_hbm_oc_eligible,
            "sample_count": self.sample_count,
            "gpu_count": self.gpu_count,
            "duration_sec": round(self.duration_sec, 3),
            "max_temp_c": round(self.max_temp_c, 3) if self.max_temp_c is not None else None,
            "mean_temp_c": round(self.mean_temp_c, 3) if self.mean_temp_c is not None else None,
            "max_memory_temp_c": (
                round(self.max_memory_temp_c, 3) if self.max_memory_temp_c is not None else None
            ),
            "max_power_draw_w": (
                round(self.max_power_draw_w, 3) if self.max_power_draw_w is not None else None
            ),
            "mean_power_draw_w": (
                round(self.mean_power_draw_w, 3) if self.mean_power_draw_w is not None else None
            ),
            "min_sm_clock_mhz": (
                round(self.min_sm_clock_mhz, 3) if self.min_sm_clock_mhz is not None else None
            ),
            "mean_sm_clock_mhz": (
                round(self.mean_sm_clock_mhz, 3) if self.mean_sm_clock_mhz is not None else None
            ),
            "throttle_events": self.throttle_events,
            "sw_power_cap_events": self.sw_power_cap_events,
            "ecc_errors": self.ecc_errors,
            "max_soak_temp_threshold_c": self.max_soak_temp_threshold_c,
            "nvdriver_hbm_oc_temp_threshold_c": self.nvdriver_hbm_oc_temp_threshold_c,
            "per_gpu": self.per_gpu,
            "failures": [f.to_dict() for f in self.failures],
            "warnings": [w.to_dict() for w in self.warnings],
            "evaluated_at_utc": self.evaluated_at_utc,
        }


# ---------------------------------------------------------------------------
# 1. Strict Volta sm_70 Hardware Telemetry Parser & Auditor
# ---------------------------------------------------------------------------


def _row_looks_like_header(row: Sequence[str], alias_map: Mapping[str, str]) -> bool:
    if not row:
        return False
    hits = sum(1 for cell in row if _normalize_header(cell) in alias_map)
    return hits >= max(2, min(len(row), 2)) or (len(row) == 1 and hits == 1)


def parse_nvidia_smi_csv(
    csv_text: str,
    *,
    columns: Sequence[str] | None = None,
) -> list[GpuTelemetry]:
    """Parse `nvidia-smi --query-gpu=... --format=csv` (with or without header/units)
    into normalized `GpuTelemetry` records.
    """
    if not csv_text or not csv_text.strip():
        return []

    lines = [
        ln
        for ln in csv_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        return []

    reader = csv.reader(io.StringIO("\n".join(lines)), skipinitialspace=True)
    rows = [[cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)]
    if not rows:
        return []

    if _row_looks_like_header(rows[0], _HEADER_ALIAS_MAP):
        raw_headers = rows[0]
        data_rows = rows[1:]
    else:
        raw_headers = list(columns) if columns is not None else list(DEFAULT_NVIDIA_SMI_QUERY_FIELDS)
        data_rows = rows

    mapped_headers = [_HEADER_ALIAS_MAP.get(_normalize_header(h), _normalize_header(h)) for h in raw_headers]

    gpus: list[GpuTelemetry] = []
    for row_idx, row in enumerate(data_rows):
        if len(row) == 1 and "no devices were found" in row[0].lower():
            continue
        record: dict[str, str] = {}
        for col_idx, field_name in enumerate(mapped_headers):
            if col_idx < len(row):
                record[field_name] = row[col_idx]

        gpu_index = _parse_int(record.get("index"))
        if gpu_index is None:
            gpu_index = row_idx

        name = record.get("name", "").strip()
        if not name and not record.get("uuid") and _parse_int(record.get("memory_total_mib")) is None:
            continue

        raw_cc = record.get("compute_cap")
        compute_cap = None if _is_missing_cell(raw_cc) else str(raw_cc).strip()

        raw_ecc_mode = record.get("ecc_mode")
        ecc_mode = None if _is_missing_cell(raw_ecc_mode) else str(raw_ecc_mode).strip()

        raw_throttle = record.get("throttle_reasons_hex")
        throttle_hex = None if _is_missing_cell(raw_throttle) else str(raw_throttle).strip()

        gpus.append(
            GpuTelemetry(
                index=gpu_index,
                name=name,
                uuid="" if _is_missing_cell(record.get("uuid")) else record["uuid"].strip(),
                pci_bus_id=(
                    "" if _is_missing_cell(record.get("pci_bus_id")) else record["pci_bus_id"].strip()
                ),
                driver_version=(
                    ""
                    if _is_missing_cell(record.get("driver_version"))
                    else record["driver_version"].strip()
                ),
                compute_cap=compute_cap,
                memory_total_mib=_parse_int(record.get("memory_total_mib")),
                memory_used_mib=_parse_int(record.get("memory_used_mib")),
                memory_free_mib=_parse_int(record.get("memory_free_mib")),
                persistence_mode=_parse_persistence_mode(record.get("persistence_mode")),
                power_limit_w=_parse_float(record.get("power_limit_w")),
                power_draw_w=_parse_float(record.get("power_draw_w")),
                temperature_c=_parse_float(record.get("temperature_c")),
                memory_temperature_c=_parse_float(record.get("memory_temperature_c")),
                pcie_gen_current=_parse_pcie_gen(record.get("pcie_gen_current")),
                pcie_gen_max=_parse_pcie_gen(record.get("pcie_gen_max")),
                pcie_width_current=_parse_pcie_width(record.get("pcie_width_current")),
                pcie_width_max=_parse_pcie_width(record.get("pcie_width_max")),
                ecc_uncorrected_volatile=_parse_int(record.get("ecc_uncorrected_volatile")),
                ecc_uncorrected_aggregate=_parse_int(record.get("ecc_uncorrected_aggregate")),
                ecc_mode=ecc_mode,
                sm_clock_mhz=_parse_float(record.get("sm_clock_mhz")),
                mem_clock_mhz=_parse_float(record.get("mem_clock_mhz")),
                throttle_reasons_hex=throttle_hex,
                utilization_gpu_pct=_parse_float(record.get("utilization_gpu_pct")),
                utilization_mem_pct=_parse_float(record.get("utilization_mem_pct")),
            )
        )

    return gpus


def _evaluate_cuda_version_gate(
    version_str: str | None,
    *,
    source_label: str,
) -> AuditFinding:
    if not version_str:
        return AuditFinding(
            check_id=f"{source_label}_cuda_version_unknown",
            severity="WARN",
            message=f"CUDA version ({source_label}) was not provided or could not be parsed.",
            observed=None,
            expected="12.6 - 12.8",
            remediation="Verify with `nvidia-smi` and `nvcc --version` (pin CUDA 12.6-12.8 for Volta sm_70).",
        )

    major, minor, _patch = parse_version_tuple(version_str)
    mm = (major, minor)

    if mm < CUDA_MIN_SUPPORTED:
        return AuditFinding(
            check_id=f"{source_label}_cuda_version_too_old",
            severity="FAIL",
            message=(
                f"CUDA {version_str} ({source_label}) is below minimum supported 11.8 for "
                "Volta sm_70 llama.cpp FlashAttention & CUDA Graph stack."
            ),
            observed=version_str,
            expected="12.6 - 12.8 (>= 11.8 required)",
            remediation="Install NVIDIA R580 driver and CUDA Toolkit 12.6-12.8.",
        )

    if mm >= CUDA_VOLTA_DROPPED_MIN:
        return AuditFinding(
            check_id=f"{source_label}_cuda_13_volta_dropped",
            severity="FAIL",
            message=(
                f"CUDA {version_str} ({source_label}) dropped native Volta sm_70 support; "
                "cannot compile or run native sm_70 kernels."
            ),
            observed=version_str,
            expected="12.6 - 12.8 (< 13.0 required)",
            remediation="Switch CUDA_HOME/PATH to `/usr/local/cuda-12.8` (do NOT use CUDA 13 on Volta).",
        )

    if mm >= CUDA_SM70_OOM_WARN_MIN:
        return AuditFinding(
            check_id=f"{source_label}_cuda_12_9_sm70_oom_risk",
            severity="WARN",
            message=(
                f"CUDA {version_str} ({source_label}) triggers known Volta sm_70 `cudaMalloc` "
                "OOM bug on 12.9+; pin CUDA 12.6-12.8 for reliable 4x V100 HBM2 allocation."
            ),
            observed=version_str,
            expected="12.6 - 12.8",
            remediation="Pin CUDA Toolkit 12.8 (`/usr/local/cuda-12.8`) and rebuild `build-v100-sm70`.",
        )

    if CUDA_RECOMMENDED_MIN <= mm <= CUDA_RECOMMENDED_MAX:
        return AuditFinding(
            check_id=f"{source_label}_cuda_version_volta_verified",
            severity="PASS",
            message=f"CUDA {version_str} ({source_label}) is in the verified Volta sm_70 window (12.6-12.8).",
            observed=version_str,
            expected="12.6 - 12.8",
        )

    return AuditFinding(
        check_id=f"{source_label}_cuda_version_suboptimal",
        severity="WARN",
        message=(
            f"CUDA {version_str} ({source_label}) is older than the recommended 12.6-12.8 Volta pin."
        ),
        observed=version_str,
        expected="12.6 - 12.8",
        remediation="Upgrade CUDA Toolkit to 12.6-12.8 for optimal Volta sm_70 kernel support.",
    )


def audit_v100_hardware_state(
    nvidia_smi_input: str | Sequence[GpuTelemetry],
    *,
    cuda_version: str | None = None,
    nvcc_output: str | None = None,
    nvidia_smi_banner: str | None = None,
    expected_gpus: int = EXPECTED_V100_COUNT,
    min_vram_per_gpu_mib: int = MIN_V100_32GB_VRAM_MIB,
    max_safe_power_limit_w: float = HOST_1300W_SAFE_POWER_LIMIT_W,
    temp_warn_c: float = V100_TEMP_WARN_C,
    temp_fail_c: float = V100_TEMP_HARD_FAIL_C,
    min_pcie_gen: int = PCIE_MIN_GEN,
    min_pcie_width_pass: int = PCIE_MIN_WIDTH_PASS,
    min_pcie_width_warn: int = PCIE_MIN_WIDTH_WARN,
    strict_psu_120v_gate: bool = False,
    allow_idle_pcie_gen_downclock: bool = False,
) -> HardwareAuditResult:
    """Audit 4x NVIDIA Tesla V100 32GB (Volta sm_70) hardware readiness on Dual-Socket Workstation."""
    if isinstance(nvidia_smi_input, str):
        gpus = parse_nvidia_smi_csv(nvidia_smi_input)
    else:
        gpus = list(nvidia_smi_input)

    checks: list[AuditFinding] = []
    remediations: list[str] = []

    def _add_remediation(cmd: str | None) -> None:
        if cmd and cmd not in remediations:
            remediations.append(cmd)

    # 1. Exact GPU count check
    detected = len(gpus)
    if detected != expected_gpus:
        finding = AuditFinding(
            check_id="gpu_count_mismatch",
            severity="FAIL",
            message=(
                f"Detected {detected}/{expected_gpus} GPUs; expected exactly {expected_gpus} "
                "Tesla V100 32GB cards."
            ),
            observed=detected,
            expected=expected_gpus,
            remediation=(
                "Verify physical seating, 8-pin EPS/PCIe power cables, and BIOS Above 4G Decoding; "
                "check `lspci | grep -i nvidia`."
            ),
        )
        checks.append(finding)
        _add_remediation(finding.remediation)
    else:
        checks.append(
            AuditFinding(
                check_id="gpu_count_exact",
                severity="PASS",
                message=f"Detected exact expected GPU count ({detected}/{expected_gpus}).",
                observed=detected,
                expected=expected_gpus,
            )
        )

    # 2. CUDA version gate (driver / explicit + optional nvcc toolkit)
    effective_cuda = parse_cuda_version(cuda_version) or parse_cuda_version(nvidia_smi_banner)
    nvcc_cuda = parse_cuda_version(nvcc_output)
    if effective_cuda is None and nvcc_cuda is not None:
        effective_cuda = nvcc_cuda

    cuda_finding = _evaluate_cuda_version_gate(effective_cuda, source_label="runtime")
    checks.append(cuda_finding)
    if cuda_finding.severity != "PASS":
        _add_remediation(cuda_finding.remediation)

    cuda_status = "UNKNOWN" if effective_cuda is None else cuda_finding.severity
    if nvcc_cuda is not None and nvcc_cuda != effective_cuda:
        nvcc_finding = _evaluate_cuda_version_gate(nvcc_cuda, source_label="nvcc")
        checks.append(nvcc_finding)
        if nvcc_finding.severity != "PASS":
            _add_remediation(nvcc_finding.remediation)
        if nvcc_finding.severity == "FAIL" or (
            nvcc_finding.severity == "WARN" and cuda_status == "PASS"
        ):
            cuda_status = nvcc_finding.severity

    # 3. Per-GPU strict Volta sm_70 / VRAM / Power / Thermal / PCIe / ECC checks
    seen_uuids: set[str] = set()
    total_vram_mib = 0
    power_limits: list[float] = []
    temps: list[float] = []
    total_ecc_errors = 0
    psu_hazard_detected = False

    for gpu in gpus:
        # Duplicate UUID sanity check
        if gpu.uuid:
            if gpu.uuid in seen_uuids:
                checks.append(
                    AuditFinding(
                        check_id="duplicate_gpu_uuid",
                        severity="FAIL",
                        gpu_index=gpu.index,
                        message=f"GPU {gpu.index} shares duplicate UUID {gpu.uuid}.",
                        observed=gpu.uuid,
                        expected="unique GPU UUID",
                    )
                )
            seen_uuids.add(gpu.uuid)

        # Architecture: Tesla V100 / Volta sm_70
        is_v100 = bool(re.search(r"\bv100\b", gpu.name, re.IGNORECASE))
        if not is_v100:
            checks.append(
                AuditFinding(
                    check_id="gpu_architecture_mismatch",
                    severity="FAIL",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} is {gpu.name!r}, not a Volta Tesla V100 (sm_70).",
                    observed=gpu.name,
                    expected="Tesla V100 (sm_70)",
                )
            )
        else:
            checks.append(
                AuditFinding(
                    check_id="gpu_architecture_volta_v100",
                    severity="PASS",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} confirmed as {gpu.name}.",
                    observed=gpu.name,
                    expected="Tesla V100",
                )
            )

        if gpu.compute_cap is not None:
            if gpu.compute_cap.strip() != EXPECTED_V100_SM_ARCH:
                checks.append(
                    AuditFinding(
                        check_id="compute_capability_mismatch",
                        severity="FAIL",
                        gpu_index=gpu.index,
                        message=(
                            f"GPU {gpu.index} compute capability is {gpu.compute_cap}, expected sm_70 (7.0)."
                        ),
                        observed=gpu.compute_cap,
                        expected=EXPECTED_V100_SM_ARCH,
                    )
                )
            else:
                checks.append(
                    AuditFinding(
                        check_id="compute_capability_sm70",
                        severity="PASS",
                        gpu_index=gpu.index,
                        message=f"GPU {gpu.index} compute capability verified as sm_70 (7.0).",
                        observed=gpu.compute_cap,
                        expected=EXPECTED_V100_SM_ARCH,
                    )
                )

        # HBM2 VRAM capacity check (32768 MiB nominal, >= 32000 MiB required)
        if gpu.memory_total_mib is None:
            checks.append(
                AuditFinding(
                    check_id="vram_capacity_unknown",
                    severity="FAIL",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} reported missing total VRAM capacity.",
                    observed=None,
                    expected=f">= {min_vram_per_gpu_mib} MiB (32768 MiB nominal)",
                )
            )
        else:
            total_vram_mib += gpu.memory_total_mib
            if gpu.memory_total_mib < min_vram_per_gpu_mib:
                checks.append(
                    AuditFinding(
                        check_id="vram_capacity_mismatch",
                        severity="FAIL",
                        gpu_index=gpu.index,
                        message=(
                            f"GPU {gpu.index} has {gpu.memory_total_mib} MiB VRAM; expected 32GB V100 "
                            f"(>= {min_vram_per_gpu_mib} MiB, nominal {EXPECTED_V100_NOMINAL_VRAM_MIB} MiB)."
                        ),
                        observed=gpu.memory_total_mib,
                        expected=EXPECTED_V100_NOMINAL_VRAM_MIB,
                    )
                )
            else:
                checks.append(
                    AuditFinding(
                        check_id="vram_capacity_32gb",
                        severity="PASS",
                        gpu_index=gpu.index,
                        message=f"GPU {gpu.index} HBM2 capacity verified ({gpu.memory_total_mib} MiB).",
                        observed=gpu.memory_total_mib,
                        expected=f">= {min_vram_per_gpu_mib} MiB",
                    )
                )

        # Persistence mode check
        if gpu.persistence_mode != "Enabled":
            finding = AuditFinding(
                check_id="persistence_mode_disabled",
                severity="FAIL" if strict_psu_120v_gate else "WARN",
                gpu_index=gpu.index,
                message=(
                    f"GPU {gpu.index} persistence mode is {gpu.persistence_mode!r}; "
                    "must be 'Enabled' so 180W power caps persist across idle periods."
                ),
                observed=gpu.persistence_mode,
                expected="Enabled",
                remediation="sudo nvidia-smi -pm 1",
            )
            checks.append(finding)
            _add_remediation(finding.remediation)
        else:
            checks.append(
                AuditFinding(
                    check_id="persistence_mode_enabled",
                    severity="PASS",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} persistence mode Enabled.",
                    observed="Enabled",
                    expected="Enabled",
                )
            )

        # Power limit check (<= 180W per card for Workstation-1300W 1300W PSU safety on 120V)
        if gpu.power_limit_w is None:
            finding = AuditFinding(
                check_id="power_limit_unknown",
                severity="WARN",
                gpu_index=gpu.index,
                message=f"GPU {gpu.index} power limit is unavailable from telemetry.",
                observed=None,
                expected=f"<= {max_safe_power_limit_w:.0f}W",
                remediation=f"sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl {int(max_safe_power_limit_w)}",
            )
            checks.append(finding)
            _add_remediation(finding.remediation)
        else:
            power_limits.append(gpu.power_limit_w)
            if gpu.power_limit_w > max_safe_power_limit_w:
                psu_hazard_detected = True
                is_uncapped = gpu.power_limit_w >= 225.0
                check_id = (
                    "power_limit_uncapped_psu_hazard"
                    if is_uncapped
                    else "power_limit_above_180w"
                )
                severity = "FAIL" if strict_psu_120v_gate else "WARN"
                finding = AuditFinding(
                    check_id=check_id,
                    severity=severity,
                    gpu_index=gpu.index,
                    message=(
                        f"GPU {gpu.index} power limit is {gpu.power_limit_w:.1f}W "
                        f"(exceeds {max_safe_power_limit_w:.0f}W Workstation-1300W 120V PSU safety cap"
                        + ("; UNCAPPED 250W TDP RISKS PSU OCP TRIP!" if is_uncapped else "")
                        + ")."
                    ),
                    observed=gpu.power_limit_w,
                    expected=f"<= {max_safe_power_limit_w:.0f}W",
                    remediation=f"sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl {int(max_safe_power_limit_w)}",
                )
                checks.append(finding)
                _add_remediation(finding.remediation)
            else:
                checks.append(
                    AuditFinding(
                        check_id="power_limit_safe",
                        severity="PASS",
                        gpu_index=gpu.index,
                        message=(
                            f"GPU {gpu.index} power cap {gpu.power_limit_w:.1f}W <= "
                            f"{max_safe_power_limit_w:.0f}W Workstation-1300W limit."
                        ),
                        observed=gpu.power_limit_w,
                        expected=f"<= {max_safe_power_limit_w:.0f}W",
                    )
                )

        # Thermal safety gate (< 78C PASS, 78-84C WARN, >= 85C HARD FAIL)
        effective_temp = gpu.temperature_c
        if gpu.memory_temperature_c is not None and (
            effective_temp is None or gpu.memory_temperature_c > effective_temp
        ):
            effective_temp = gpu.memory_temperature_c

        if effective_temp is None:
            checks.append(
                AuditFinding(
                    check_id="thermal_unknown",
                    severity="WARN",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} temperature telemetry unavailable.",
                    observed=None,
                    expected=f"< {temp_warn_c:.0f}C",
                )
            )
        else:
            temps.append(effective_temp)
            if effective_temp >= temp_fail_c:
                finding = AuditFinding(
                    check_id="thermal_hbm2_wall_exceeded",
                    severity="FAIL",
                    gpu_index=gpu.index,
                    message=(
                        f"GPU {gpu.index} temperature {effective_temp:.1f}C reached/exceeded "
                        f"the {temp_fail_c:.0f}C passive V100 HBM2 thermal wall (HARD FAIL)!"
                    ),
                    observed=effective_temp,
                    expected=f"< {temp_fail_c:.0f}C (target < {temp_warn_c:.0f}C)",
                    remediation=(
                        "Halt GPU workload immediately; inspect blower shrouds, chassis airflow, "
                        "thermal paste, and enforce `sudo nvidia-smi -pl 180`."
                    ),
                )
                checks.append(finding)
                _add_remediation(finding.remediation)
            elif effective_temp >= temp_warn_c:
                finding = AuditFinding(
                    check_id="thermal_elevated_warn",
                    severity="WARN",
                    gpu_index=gpu.index,
                    message=(
                        f"GPU {gpu.index} temperature {effective_temp:.1f}C is in elevated warning band "
                        f"({temp_warn_c:.0f}-{temp_fail_c - 1:.0f}C); approaching 85C HBM2 wall."
                    ),
                    observed=effective_temp,
                    expected=f"< {temp_warn_c:.0f}C",
                    remediation="Increase blower fan curve / verify passive V100 shroud ducting.",
                )
                checks.append(finding)
                _add_remediation(finding.remediation)
            else:
                checks.append(
                    AuditFinding(
                        check_id="thermal_safe",
                        severity="PASS",
                        gpu_index=gpu.index,
                        message=f"GPU {gpu.index} temperature {effective_temp:.1f}C < {temp_warn_c:.0f}C.",
                        observed=effective_temp,
                        expected=f"< {temp_warn_c:.0f}C",
                    )
                )

        # PCIe Gen3 link width/speed audit
        width = gpu.pcie_width_current if gpu.pcie_width_current is not None else gpu.pcie_width_max
        if width is None:
            checks.append(
                AuditFinding(
                    check_id="pcie_link_width_unknown",
                    severity="WARN",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} PCIe link width unavailable.",
                    observed=None,
                    expected=f">= x{min_pcie_width_pass}",
                )
            )
        elif width < min_pcie_width_warn:
            finding = AuditFinding(
                check_id="pcie_link_width_critical_degradation",
                severity="FAIL",
                gpu_index=gpu.index,
                message=(
                    f"GPU {gpu.index} PCIe link degraded to x{width} (severe riser/slot degradation; "
                    f"expected x16 or x{min_pcie_width_pass})."
                ),
                observed=f"x{width}",
                expected=f"x16 or x{min_pcie_width_pass}",
                remediation=(
                    "Reseat V100 card/riser in a Workstation-1300W PCIe Gen3 x16/x8 slot and inspect BIOS PCIe bifurcation."
                ),
            )
            checks.append(finding)
            _add_remediation(finding.remediation)
        elif width < min_pcie_width_pass:
            finding = AuditFinding(
                check_id="pcie_link_width_degraded",
                severity="WARN",
                gpu_index=gpu.index,
                message=(
                    f"GPU {gpu.index} PCIe link width is x{width} (riser/slot bottleneck vs x16/x{min_pcie_width_pass})."
                ),
                observed=f"x{width}",
                expected=f"x16 or x{min_pcie_width_pass}",
                remediation="Move card to a native x16 or x8 PCIe Gen3 slot to avoid activation/KV transfer stalls.",
            )
            checks.append(finding)
            _add_remediation(finding.remediation)
        else:
            checks.append(
                AuditFinding(
                    check_id="pcie_link_width_ok",
                    severity="PASS",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} PCIe link width verified at x{width}.",
                    observed=f"x{width}",
                    expected=f">= x{min_pcie_width_pass}",
                )
            )

        gen_effective = gpu.pcie_gen_current
        if allow_idle_pcie_gen_downclock and gpu.pcie_gen_max is not None:
            gen_effective = gpu.pcie_gen_max
        elif gen_effective is None:
            gen_effective = gpu.pcie_gen_max

        if gen_effective is None:
            checks.append(
                AuditFinding(
                    check_id="pcie_link_gen_unknown",
                    severity="WARN",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} PCIe generation telemetry unavailable.",
                    observed=None,
                    expected=f"Gen{min_pcie_gen}",
                )
            )
        elif gen_effective < min_pcie_gen:
            finding = AuditFinding(
                check_id="pcie_link_gen_degraded",
                severity="WARN",
                gpu_index=gpu.index,
                message=(
                    f"GPU {gpu.index} PCIe speed is Gen{gen_effective} (expected Gen{min_pcie_gen}; "
                    f"max=Gen{gpu.pcie_gen_max})."
                ),
                observed=f"Gen{gen_effective}",
                expected=f"Gen{min_pcie_gen}",
                remediation="Verify PCIe Gen3 link speed under load and check riser signal integrity.",
            )
            checks.append(finding)
            _add_remediation(finding.remediation)
        else:
            checks.append(
                AuditFinding(
                    check_id="pcie_link_gen_ok",
                    severity="PASS",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} PCIe generation verified at Gen{gen_effective}.",
                    observed=f"Gen{gen_effective}",
                    expected=f">= Gen{min_pcie_gen}",
                )
            )

        # ECC uncorrected error gate (== 0 required!)
        vol_ecc = gpu.ecc_uncorrected_volatile
        agg_ecc = gpu.ecc_uncorrected_aggregate
        if vol_ecc is None and agg_ecc is None:
            checks.append(
                AuditFinding(
                    check_id="ecc_telemetry_unavailable",
                    severity="WARN",
                    gpu_index=gpu.index,
                    message=f"GPU {gpu.index} uncorrected ECC error count unavailable (verify ECC enabled).",
                    observed=None,
                    expected=0,
                    remediation="Run `sudo nvidia-smi -e 1` and reboot to enable HBM2 ECC protection.",
                )
            )
        else:
            gpu_ecc = max(vol_ecc or 0, agg_ecc or 0)
            total_ecc_errors += gpu_ecc
            if gpu_ecc > 0:
                finding = AuditFinding(
                    check_id="ecc_uncorrected_errors_detected",
                    severity="FAIL",
                    gpu_index=gpu.index,
                    message=(
                        f"GPU {gpu.index} reported {gpu_ecc} uncorrected HBM2 ECC error(s) "
                        f"(volatile={vol_ecc}, aggregate={agg_ecc}); 0 required (HARD FAIL)."
                    ),
                    observed={"volatile": vol_ecc, "aggregate": agg_ecc},
                    expected=0,
                    remediation=(
                        "Inspect GPU HBM2 thermals/seating, disable any memory OC immediately, "
                        "and run `nvidia-smi -q -d ECC,PAGE_RETIREMENT` before trusting card."
                    ),
                )
                checks.append(finding)
                _add_remediation(finding.remediation)
            else:
                checks.append(
                    AuditFinding(
                        check_id="ecc_uncorrected_zero",
                        severity="PASS",
                        gpu_index=gpu.index,
                        message=f"GPU {gpu.index} uncorrected ECC errors verified at 0.",
                        observed=0,
                        expected=0,
                    )
                )

    # Aggregate Dual-Socket Workstation 1300W PSU headroom summary check
    total_power_limit_w: float | None = None
    estimated_host_1300w_peak_w: float | None = None
    if power_limits and len(power_limits) == len(gpus):
        total_power_limit_w = round(sum(power_limits), 2)
        estimated_host_1300w_peak_w = round(total_power_limit_w + HOST_1300W_NON_GPU_SYSTEM_PEAK_W, 2)
        safe_gpu_aggregate_w = round(expected_gpus * max_safe_power_limit_w, 2)
        if (
            total_power_limit_w > safe_gpu_aggregate_w
            or estimated_host_1300w_peak_w > HOST_1300W_240V_RATED_PSU_W
        ):
            psu_hazard_detected = True
            exceeds_240v = estimated_host_1300w_peak_w > HOST_1300W_240V_RATED_PSU_W
            finding = AuditFinding(
                check_id="host_1300w_aggregate_psu_budget_exceeded",
                severity="FAIL" if strict_psu_120v_gate else "WARN",
                message=(
                    f"Aggregate GPU cap ({total_power_limit_w:.0f}W > {safe_gpu_aggregate_w:.0f}W safe budget) "
                    f"+ Workstation-1300W host (~{HOST_1300W_NON_GPU_SYSTEM_PEAK_W:.0f}W) = {estimated_host_1300w_peak_w:.0f}W "
                    + (
                        f"exceeds even the 240V {HOST_1300W_240V_RATED_PSU_W:.0f}W Workstation-1300W PSU rating (OCP trip risk!)."
                        if exceeds_240v
                        else f"exceeds safe 120V Workstation-1300W PSU margin (~{HOST_1300W_120V_DERATED_PSU_W:.0f}W derated)."
                    )
                ),
                observed=estimated_host_1300w_peak_w,
                expected=f"<= {safe_gpu_aggregate_w:.0f}W GPU aggregate ({safe_gpu_aggregate_w + HOST_1300W_NON_GPU_SYSTEM_PEAK_W:.0f}W system peak)",
                remediation=f"sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl {int(max_safe_power_limit_w)}",
            )
            checks.append(finding)
            _add_remediation(finding.remediation)

    failures = [c for c in checks if c.severity == "FAIL"]
    warnings = [c for c in checks if c.severity == "WARN"]

    if failures:
        status = "FAIL"
    elif warnings:
        status = "WARN"
    else:
        status = "PASS"

    return HardwareAuditResult(
        status=status,
        passed=(status == "PASS"),
        hard_failed=bool(failures),
        expected_gpus=expected_gpus,
        detected_gpus=detected,
        cuda_version=effective_cuda,
        nvcc_cuda_version=nvcc_cuda,
        cuda_status=cuda_status,
        total_vram_mib=total_vram_mib,
        total_power_limit_w=total_power_limit_w,
        estimated_host_1300w_peak_w=estimated_host_1300w_peak_w,
        psu_hazard_detected=psu_hazard_detected,
        max_temp_c=max(temps) if temps else None,
        total_ecc_uncorrected_errors=total_ecc_errors,
        gpus=gpus,
        checks=checks,
        failures=failures,
        warnings=warnings,
        remediation_commands=remediations,
    )


def collect_local_nvidia_smi_csv(
    *,
    fields: Sequence[str] = DEFAULT_NVIDIA_SMI_QUERY_FIELDS,
    nvidia_smi_bin: str = "nvidia-smi",
    timeout_sec: float = 15.0,
) -> tuple[str, str | None]:
    """Safely invoke local `nvidia-smi` (no shell=True) and return `(csv_output, cuda_version)`."""
    query = ",".join(fields)
    proc = subprocess.run(
        [nvidia_smi_bin, f"--query-gpu={query}", "--format=csv"],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout_sec,
        shell=False,
    )
    banner_cuda: str | None = None
    try:
        banner_proc = subprocess.run(
            [nvidia_smi_bin],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
            shell=False,
        )
        banner_cuda = parse_cuda_version(banner_proc.stdout)
    except OSError:
        banner_cuda = None
    return proc.stdout, banner_cuda


def collect_local_compute_apps_csv(
    *,
    fields: Sequence[str] = DEFAULT_COMPUTE_APPS_QUERY_FIELDS,
    nvidia_smi_bin: str = "nvidia-smi",
    timeout_sec: float = 15.0,
) -> str:
    """Safely invoke local `nvidia-smi --query-compute-apps=...` (no shell=True)."""
    query = ",".join(fields)
    proc = subprocess.run(
        [nvidia_smi_bin, f"--query-compute-apps={query}", "--format=csv"],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout_sec,
        shell=False,
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# 2. Real GPU Offload & Speed Verification Gate
# ---------------------------------------------------------------------------


def parse_llama_server_offload_log(log_text: str) -> LlamaServerLogAudit:
    """Parse `llama-server` startup logs for CUDA devices, offloaded layers,
    per-device `CUDA0..CUDA3` buffer MiB, CUDA init errors, and Volta BF16 traps.
    """
    devices: list[dict[str, Any]] = []
    seen_dev_ids: set[int] = set()
    layer_entries: list[dict[str, int]] = []
    cuda_buf_mib: dict[str, float] = {}
    host_buf_mib: dict[str, float] = {}
    bf16_lines: list[str] = []
    cuda_error_lines: list[str] = []
    row_split_detected = False

    for raw_line in (log_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_dev = _CUDA_DEVICE_FOUND_RE.search(line)
        if m_dev:
            dev_id = int(m_dev.group(1))
            if dev_id not in seen_dev_ids:
                seen_dev_ids.add(dev_id)
                devices.append(
                    {
                        "device_index": dev_id,
                        "name": m_dev.group(2).strip(),
                        "compute_cap": m_dev.group(3).strip() if m_dev.group(3) else None,
                    }
                )

        m_off = _OFFLOAD_LAYERS_RE.search(line)
        if m_off:
            layer_entries.append(
                {
                    "offloaded": int(m_off.group(1)),
                    "total": int(m_off.group(2)),
                }
            )

        for m_buf in _CUDA_BUFFER_RE.finditer(line):
            dev_key = f"CUDA{int(m_buf.group(1))}"
            mib = _to_mib(float(m_buf.group(2)), m_buf.group(3))
            cuda_buf_mib[dev_key] = round(cuda_buf_mib.get(dev_key, 0.0) + mib, 3)

        for m_hbuf in _HOST_OR_CPU_BUFFER_RE.finditer(line):
            dev_key = m_hbuf.group(1)
            mib = _to_mib(float(m_hbuf.group(2)), m_hbuf.group(3))
            host_buf_mib[dev_key] = round(host_buf_mib.get(dev_key, 0.0) + mib, 3)

        if _ROW_SPLIT_RE.search(line):
            row_split_detected = True

        for err_pat in _CUDA_FATAL_LOG_PATTERNS:
            if err_pat.search(line):
                cuda_error_lines.append(line)
                break

        if not _BF16_BENIGN_EXCLUSION_RE.search(line):
            for bf16_pat in _BF16_TRAP_PATTERNS:
                if bf16_pat.search(line):
                    bf16_lines.append(line)
                    break

    # Primary model layer count: pick the entry with largest total layers (target model over drafter)
    if layer_entries:
        primary = max(layer_entries, key=lambda item: (item["total"], item["offloaded"]))
        offloaded_layers = primary["offloaded"]
        total_layers = primary["total"]
    else:
        offloaded_layers = 0
        total_layers = 0

    total_cuda_mib = round(sum(cuda_buf_mib.values()), 3)

    return LlamaServerLogAudit(
        cuda_devices_discovered=devices,
        layer_offload_entries=layer_entries,
        offloaded_layers=offloaded_layers,
        total_layers=total_layers,
        cuda_buffer_mib_by_device=dict(sorted(cuda_buf_mib.items())),
        total_cuda_buffer_mib=total_cuda_mib,
        cpu_or_host_buffer_mib_by_device=dict(sorted(host_buf_mib.items())),
        bf16_trap_detected=bool(bf16_lines),
        bf16_trap_lines=bf16_lines,
        cuda_error_detected=bool(cuda_error_lines),
        cuda_error_lines=cuda_error_lines,
        pcie_row_split_detected=row_split_detected,
    )


def parse_compute_apps_csv(
    csv_text: str,
    *,
    columns: Sequence[str] | None = None,
) -> list[ComputeAppAllocation]:
    """Parse `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv`
    output into `ComputeAppAllocation` entries.
    """
    if not csv_text or not csv_text.strip():
        return []

    lines = [
        ln
        for ln in csv_text.splitlines()
        if ln.strip()
        and not ln.strip().startswith("#")
        and "no running" not in ln.lower()
    ]
    if not lines:
        return []

    reader = csv.reader(io.StringIO("\n".join(lines)), skipinitialspace=True)
    rows = [[cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)]
    if not rows:
        return []

    if _row_looks_like_header(rows[0], _COMPUTE_APP_ALIAS_MAP):
        raw_headers = rows[0]
        data_rows = rows[1:]
    else:
        raw_headers = list(columns) if columns is not None else list(DEFAULT_COMPUTE_APPS_QUERY_FIELDS)
        data_rows = rows

    mapped = [
        _COMPUTE_APP_ALIAS_MAP.get(_normalize_header(h), _normalize_header(h))
        for h in raw_headers
    ]

    apps: list[ComputeAppAllocation] = []
    for row in data_rows:
        rec: dict[str, str] = {}
        for i, key in enumerate(mapped):
            if i < len(row):
                rec[key] = row[i]
        pid = _parse_int(rec.get("pid"))
        gpu_uuid = rec.get("gpu_uuid", "").strip()
        used_mib = _parse_float(rec.get("used_memory_mib"))
        if pid is None and not gpu_uuid and used_mib is None:
            continue
        if pid is None:
            continue
        raw_pname = rec.get("process_name")
        pname = None if _is_missing_cell(raw_pname) else str(raw_pname).strip()
        apps.append(
            ComputeAppAllocation(
                pid=pid,
                gpu_uuid=gpu_uuid,
                used_memory_mib=float(used_mib) if used_mib is not None else 0.0,
                process_name=pname,
            )
        )
    return apps


def _read_api_key(api_key: str | None, api_key_file: str | Path | None) -> str | None:
    if api_key is not None and api_key.strip():
        return api_key.strip()
    if api_key_file is not None:
        raw = Path(api_key_file).read_text(encoding="utf-8").strip()
        if raw:
            return raw
    return None


def probe_llama_server_generation(
    base_url: str,
    *,
    prompt: str = "Summarize Volta V100 HBM2 memory bandwidth and FP16 Tensor Core architecture in two sentences.",
    model: str | None = None,
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout_sec: float = 60.0,
    endpoint_mode: str = "chat",
    check_health: bool = True,
    api_key: str | None = None,
    api_key_file: str | Path | None = None,
) -> LiveGenerationProbe:
    """Execute a live HTTP prompt/generation probe against a running `llama-server`."""
    normalized_base = base_url.rstrip("/")
    token = _read_api_key(api_key, api_key_file)
    base_headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        base_headers["Authorization"] = f"Bearer {token}"

    health_ok: bool | None = None
    if check_health:
        health_req = urllib.request.Request(
            f"{normalized_base}/health",
            headers=base_headers,
            method="GET",
        )
        try:
            with urllib.request.urlopen(health_req, timeout=min(timeout_sec, 10.0)) as resp:
                health_ok = 200 <= int(resp.status) < 300
        except (urllib.error.URLError, TimeoutError, OSError):
            health_ok = False

    if endpoint_mode == "completion":
        endpoint = "/completion"
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
    else:
        endpoint = "/v1/chat/completions"
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if model:
            payload["model"] = model

    req_headers = dict(base_headers)
    req_headers["Content-Type"] = "application/json"
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{normalized_base}{endpoint}",
        data=body_bytes,
        headers=req_headers,
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            http_status = int(resp.status)
            raw_bytes = resp.read()
        elapsed = max(time.perf_counter() - t0, 1e-6)
    except urllib.error.HTTPError as exc:
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return LiveGenerationProbe(
            ok=False,
            base_url=normalized_base,
            endpoint=endpoint,
            http_status=int(exc.code),
            model=model,
            completion_tokens=0,
            prompt_tokens=0,
            elapsed_sec=round(elapsed, 6),
            wall_clock_tps=0.0,
            server_reported_tps=None,
            measured_tps=0.0,
            response_preview="",
            health_ok=health_ok,
            error=f"HTTP {exc.code}: {exc.reason}",
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return LiveGenerationProbe(
            ok=False,
            base_url=normalized_base,
            endpoint=endpoint,
            http_status=None,
            model=model,
            completion_tokens=0,
            prompt_tokens=0,
            elapsed_sec=round(elapsed, 6),
            wall_clock_tps=0.0,
            server_reported_tps=None,
            measured_tps=0.0,
            response_preview="",
            health_ok=health_ok,
            error=f"Connection error: {exc}",
        )

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return LiveGenerationProbe(
            ok=False,
            base_url=normalized_base,
            endpoint=endpoint,
            http_status=http_status,
            model=model,
            completion_tokens=0,
            prompt_tokens=0,
            elapsed_sec=round(elapsed, 6),
            wall_clock_tps=0.0,
            server_reported_tps=None,
            measured_tps=0.0,
            response_preview="",
            health_ok=health_ok,
            error=f"Invalid JSON response: {exc}",
        )

    # Extract generated text
    text = ""
    if isinstance(data, Mapping):
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0]
            if isinstance(c0, Mapping):
                msg = c0.get("message")
                if isinstance(msg, Mapping):
                    text = str(msg.get("content") or msg.get("reasoning_content") or "")
                elif "text" in c0:
                    text = str(c0.get("text") or "")
        elif "content" in data:
            text = str(data.get("content") or "")

    # Extract token counts & server-reported decode speed
    usage = data.get("usage") if isinstance(data, Mapping) and isinstance(data.get("usage"), Mapping) else {}
    timings = (
        data.get("timings")
        if isinstance(data, Mapping) and isinstance(data.get("timings"), Mapping)
        else {}
    )

    completion_tokens = (
        _parse_int(usage.get("completion_tokens"))
        or _parse_int(timings.get("predicted_n"))
        or _parse_int(data.get("tokens_predicted") if isinstance(data, Mapping) else None)
        or 0
    )
    prompt_tokens = (
        _parse_int(usage.get("prompt_tokens"))
        or _parse_int(timings.get("prompt_n"))
        or _parse_int(data.get("tokens_evaluated") if isinstance(data, Mapping) else None)
        or 0
    )

    server_reported_tps = _parse_float(timings.get("predicted_per_second"))
    if server_reported_tps is None:
        pred_ms = _parse_float(timings.get("predicted_ms"))
        pred_n = _parse_int(timings.get("predicted_n"))
        if pred_ms is not None and pred_ms > 0 and pred_n is not None and pred_n > 0:
            server_reported_tps = pred_n / (pred_ms / 1000.0)

    wall_clock_tps = (completion_tokens / elapsed) if completion_tokens > 0 else 0.0
    measured_tps = (
        server_reported_tps
        if (server_reported_tps is not None and server_reported_tps > 0.0)
        else wall_clock_tps
    )
    resp_model = (
        str(data.get("model"))
        if isinstance(data, Mapping) and data.get("model") is not None
        else model
    )

    ok = (200 <= http_status < 300) and bool(text.strip()) and completion_tokens > 0
    error_msg: str | None = None
    if not ok:
        if not text.strip():
            error_msg = "Server returned empty completion text."
        elif completion_tokens <= 0:
            error_msg = "Server reported 0 completion tokens."

    return LiveGenerationProbe(
        ok=ok,
        base_url=normalized_base,
        endpoint=endpoint,
        http_status=http_status,
        model=resp_model,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        elapsed_sec=round(elapsed, 6),
        wall_clock_tps=round(wall_clock_tps, 4),
        server_reported_tps=round(server_reported_tps, 4) if server_reported_tps is not None else None,
        measured_tps=round(measured_tps, 4),
        response_preview=text.strip()[:200],
        health_ok=health_ok,
        error=error_msg,
    )


def verify_real_v100_offload_and_speed(
    *,
    base_url: str,
    llama_server_log: str,
    compute_apps_csv: str | Sequence[ComputeAppAllocation],
    min_expected_tps: float = 5.0,
    min_vram_mib: float = 1024.0,
    min_cuda_buffer_mib: float | None = None,
    min_offloaded_layers: int = 1,
    require_all_layers_offloaded: bool = False,
    expected_cuda_devices: Sequence[str] | None = None,
    expected_min_active_gpus: int = 1,
    expected_pid: int | None = None,
    allow_bf16_emulation: bool = False,
    prompt: str = "Summarize Volta V100 HBM2 memory bandwidth and FP16 Tensor Core architecture in two sentences.",
    model: str | None = None,
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout_sec: float = 60.0,
    endpoint_mode: str = "chat",
    check_health: bool = True,
    api_key: str | None = None,
    api_key_file: str | Path | None = None,
) -> OffloadVerificationResult:
    """Gate 2: Verify genuine Volta sm_70 GPU offload using ALL THREE independent sources:
      1. `llama-server` startup log (layers offloaded, `CUDA0..3` buffers, no BF16 trap),
      2. `nvidia-smi --query-compute-apps` real HBM2 VRAM allocation (catches silent CPU fallback!),
      3. Live HTTP generation probe verifying `measured_tps > min_expected_tps`.
    """
    log_audit = parse_llama_server_offload_log(llama_server_log)

    if isinstance(compute_apps_csv, str):
        all_apps = parse_compute_apps_csv(compute_apps_csv)
    else:
        all_apps = list(compute_apps_csv)

    apps = (
        [a for a in all_apps if a.pid == expected_pid]
        if expected_pid is not None
        else all_apps
    )

    per_gpu_vram: dict[str, float] = {}
    for app in apps:
        key = app.gpu_uuid or f"pid-{app.pid}"
        per_gpu_vram[key] = round(per_gpu_vram.get(key, 0.0) + max(0.0, app.used_memory_mib), 3)

    vram_used_mib = round(sum(per_gpu_vram.values()), 3)
    active_gpu_uuids = sorted(k for k, v in per_gpu_vram.items() if v > 0.0)

    probe = probe_llama_server_generation(
        base_url,
        prompt=prompt,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout_sec=timeout_sec,
        endpoint_mode=endpoint_mode,
        check_health=check_health,
        api_key=api_key,
        api_key_file=api_key_file,
    )

    failures: list[AuditFinding] = []
    warnings: list[AuditFinding] = []
    silent_cpu_fallback = False

    # Check A: Live compute-app VRAM allocation (anti-silent-CPU-fallback gate)
    if vram_used_mib < min_vram_mib:
        silent_cpu_fallback = True
        failures.append(
            AuditFinding(
                check_id="silent_cpu_fallback_low_vram",
                severity="FAIL",
                message=(
                    f"Compute-app VRAM allocation is {vram_used_mib:.1f} MiB (< required "
                    f"{min_vram_mib:.1f} MiB); refusing offload certification (silent CPU fallback!)."
                ),
                observed=vram_used_mib,
                expected=f">= {min_vram_mib:.1f} MiB",
                remediation=(
                    "Confirm `llama-server` was compiled with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70`, "
                    "pass `-ngl 99`, and verify `CUDA_VISIBLE_DEVICES`."
                ),
            )
        )

    if len(active_gpu_uuids) < expected_min_active_gpus:
        if len(active_gpu_uuids) == 0:
            silent_cpu_fallback = True
        failures.append(
            AuditFinding(
                check_id="insufficient_active_gpus",
                severity="FAIL",
                message=(
                    f"Only {len(active_gpu_uuids)} GPU(s) hold active compute-app VRAM; "
                    f"expected >= {expected_min_active_gpus}."
                ),
                observed=len(active_gpu_uuids),
                expected=f">= {expected_min_active_gpus}",
            )
        )

    # Check B: `llama-server` startup log offload evidence
    if log_audit.cuda_error_detected:
        failures.append(
            AuditFinding(
                check_id="llama_log_cuda_error",
                severity="FAIL",
                message=f"CUDA error detected in llama-server log: {log_audit.cuda_error_lines[0]}",
                observed=log_audit.cuda_error_lines,
                expected="0 CUDA init/OOM errors",
            )
        )

    if not log_audit.layer_offload_entries or log_audit.offloaded_layers < min_offloaded_layers:
        silent_cpu_fallback = True
        failures.append(
            AuditFinding(
                check_id="llama_log_layers_not_offloaded",
                severity="FAIL",
                message=(
                    f"llama-server log shows {log_audit.offloaded_layers}/{log_audit.total_layers} "
                    f"layers offloaded to GPU (required >= {min_offloaded_layers})."
                ),
                observed=f"{log_audit.offloaded_layers}/{log_audit.total_layers}",
                expected=f">= {min_offloaded_layers} layers offloaded",
            )
        )
    elif require_all_layers_offloaded and log_audit.offloaded_layers < log_audit.total_layers:
        failures.append(
            AuditFinding(
                check_id="llama_log_partial_layer_offload",
                severity="FAIL",
                message=(
                    f"Partial offload ({log_audit.offloaded_layers}/{log_audit.total_layers} layers) "
                    "when full GPU layer offload was required."
                ),
                observed=f"{log_audit.offloaded_layers}/{log_audit.total_layers}",
                expected=f"{log_audit.total_layers}/{log_audit.total_layers}",
            )
        )

    effective_min_buf = (
        float(min_cuda_buffer_mib) if min_cuda_buffer_mib is not None else min(min_vram_mib, 512.0)
    )
    if log_audit.total_cuda_buffer_mib < effective_min_buf:
        silent_cpu_fallback = True
        failures.append(
            AuditFinding(
                check_id="llama_log_cuda_buffers_missing",
                severity="FAIL",
                message=(
                    f"llama-server log CUDA buffer allocations total {log_audit.total_cuda_buffer_mib:.1f} MiB "
                    f"(< {effective_min_buf:.1f} MiB)."
                ),
                observed=log_audit.cuda_buffer_mib_by_device,
                expected=f">= {effective_min_buf:.1f} MiB across CUDA0..CUDA3",
            )
        )

    if expected_cuda_devices:
        missing_devs = [
            dev
            for dev in expected_cuda_devices
            if log_audit.cuda_buffer_mib_by_device.get(dev.upper(), 0.0) <= 0.0
        ]
        if missing_devs:
            failures.append(
                AuditFinding(
                    check_id="llama_log_expected_cuda_device_unused",
                    severity="FAIL",
                    message=(
                        f"Expected CUDA device(s) {missing_devs} have 0 MiB allocated in llama-server log."
                    ),
                    observed=log_audit.cuda_buffer_mib_by_device,
                    expected=list(expected_cuda_devices),
                )
            )

    if log_audit.bf16_trap_detected:
        finding = AuditFinding(
            check_id="volta_bf16_emulation_trap",
            severity="WARN" if allow_bf16_emulation else "FAIL",
            message=(
                "Detected GPU-resident BF16 tensor/config on Volta sm_70 (no native BF16 Tensor Cores; "
                "causes ~8x FP32 emulation slowdown). Repack GPU weights/mmproj/drafter to F16 or Q8_0."
            ),
            observed=log_audit.bf16_trap_lines,
            expected="0 GPU-resident BF16 tensors (use F16/Q8_0/MXFP4)",
            remediation="Repack BF16 dense/mmproj/drafter GGUF tensors to F16 or Q8_0 before V100 offload.",
        )
        if allow_bf16_emulation:
            warnings.append(finding)
        else:
            failures.append(finding)

    if log_audit.pcie_row_split_detected:
        warnings.append(
            AuditFinding(
                check_id="pcie_row_split_warning",
                severity="WARN",
                message=(
                    "Detected `--split-mode row` in llama-server log; use `--split-mode layer` on "
                    "PCIe Gen3 V100s without NVLink to avoid AllReduce stalls."
                ),
                observed="row",
                expected="layer",
                remediation="Replace `--split-mode row` with `--split-mode layer`.",
            )
        )

    # Check C: Live HTTP generation probe & throughput gate (tok/s > min_expected_tps)
    if not probe.ok:
        failures.append(
            AuditFinding(
                check_id="live_http_generation_failed",
                severity="FAIL",
                message=f"Live generation probe failed at {probe.base_url}{probe.endpoint}: {probe.error}",
                observed={"http_status": probe.http_status, "error": probe.error},
                expected="HTTP 200 with non-empty completion and > 0 tokens",
            )
        )
    elif not (probe.measured_tps > min_expected_tps):
        failures.append(
            AuditFinding(
                check_id="live_generation_speed_below_threshold",
                severity="FAIL",
                message=(
                    f"Measured generation speed {probe.measured_tps:.2f} tok/s is not strictly greater "
                    f"than required > {min_expected_tps:.2f} tok/s."
                ),
                observed=probe.measured_tps,
                expected=f"> {min_expected_tps:.2f} tok/s",
            )
        )

    offload_verified = len(failures) == 0

    return OffloadVerificationResult(
        offload_verified=offload_verified,
        status="PASS" if offload_verified else "FAIL",
        silent_cpu_fallback_detected=silent_cpu_fallback,
        vram_used_mib=vram_used_mib,
        min_vram_mib=min_vram_mib,
        active_gpu_count=len(active_gpu_uuids),
        active_gpu_uuids=active_gpu_uuids,
        per_gpu_vram_mib=per_gpu_vram,
        measured_tps=probe.measured_tps,
        min_expected_tps=min_expected_tps,
        log_audit=log_audit,
        compute_apps=apps,
        generation_probe=probe,
        failures=failures,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 3. Thermal Soak Monitor & Canonical SHA-256 Task-8 Certification Receipt
# ---------------------------------------------------------------------------


def parse_thermal_soak_csv(
    csv_text: str,
    *,
    columns: Sequence[str] | None = None,
) -> list[ThermalSoakSample]:
    """Parse multi-sample `nvidia-smi -l <sec> --query-gpu=... --format=csv` soak logs."""
    if not csv_text or not csv_text.strip():
        return []

    lines = [
        ln
        for ln in csv_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        return []

    reader = csv.reader(io.StringIO("\n".join(lines)), skipinitialspace=True)
    rows = [[cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)]
    if not rows:
        return []

    if _row_looks_like_header(rows[0], _HEADER_ALIAS_MAP):
        raw_headers = rows[0]
        data_rows = rows[1:]
    else:
        raw_headers = list(columns) if columns is not None else list(DEFAULT_SOAK_QUERY_FIELDS)
        data_rows = rows

    mapped = [_HEADER_ALIAS_MAP.get(_normalize_header(h), _normalize_header(h)) for h in raw_headers]
    samples: list[ThermalSoakSample] = []

    for idx, row in enumerate(data_rows):
        # Skip repeated header rows emitted if logs were concatenated
        if _row_looks_like_header(row, _HEADER_ALIAS_MAP):
            continue
        rec: dict[str, str] = {}
        for i, key in enumerate(mapped):
            if i < len(row):
                rec[key] = row[i]

        temp_c = _parse_float(rec.get("temperature_c"))
        if temp_c is None:
            continue
        gpu_index = _parse_int(rec.get("index"))
        if gpu_index is None:
            gpu_index = 0
        ts_raw = rec.get("timestamp_sec") if "timestamp_sec" in rec else rec.get("timestamp")
        ts_sec = _parse_timestamp_to_sec(ts_raw, idx)
        power_w = _parse_float(rec.get("power_draw_w")) or 0.0
        sm_mhz = _parse_float(rec.get("sm_clock_mhz")) or 0.0
        mem_mhz = _parse_float(rec.get("mem_clock_mhz")) or 877.0
        ecc = _parse_int(rec.get("ecc_uncorrected_volatile")) or 0
        raw_thr = rec.get("throttle_reasons_hex")
        thr_hex = "0x0000000000000000" if _is_missing_cell(raw_thr) else str(raw_thr).strip()
        mem_temp = _parse_float(rec.get("memory_temperature_c"))

        samples.append(
            ThermalSoakSample(
                timestamp_sec=ts_sec,
                gpu_index=gpu_index,
                temperature_c=temp_c,
                power_draw_w=power_w,
                sm_clock_mhz=sm_mhz,
                mem_clock_mhz=mem_mhz,
                ecc_uncorrected_errors=ecc,
                throttle_reasons_hex=thr_hex,
                memory_temperature_c=mem_temp,
            )
        )

    return samples


def _coerce_soak_sample(item: ThermalSoakSample | Mapping[str, Any], idx: int) -> ThermalSoakSample:
    if isinstance(item, ThermalSoakSample):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"Soak sample must be ThermalSoakSample or Mapping, got {type(item).__name__}")
    temp_val = item.get("temperature_c", item.get("temp_c", item.get("temperature.gpu")))
    temp_c = _parse_float(temp_val)
    if temp_c is None:
        raise ValueError(f"Soak sample {idx} missing finite temperature_c.")
    ts_raw = item.get("timestamp_sec", item.get("timestamp"))
    thr_active = item.get("throttle_active", item.get("throttled"))
    if thr_active is not None:
        thr_active = bool(thr_active)
    return ThermalSoakSample(
        timestamp_sec=_parse_timestamp_to_sec(ts_raw, idx),
        gpu_index=int(item.get("gpu_index", item.get("index", 0))),
        temperature_c=temp_c,
        power_draw_w=_parse_float(item.get("power_draw_w", item.get("power_w", 0.0))) or 0.0,
        sm_clock_mhz=_parse_float(item.get("sm_clock_mhz", 0.0)) or 0.0,
        mem_clock_mhz=_parse_float(item.get("mem_clock_mhz", 877.0)) or 877.0,
        ecc_uncorrected_errors=int(
            _parse_int(item.get("ecc_uncorrected_errors", item.get("ecc_errors", 0))) or 0
        ),
        throttle_reasons_hex=str(
            item.get("throttle_reasons_hex", item.get("throttle_reasons", "0x0000000000000000"))
        ),
        throttle_active=thr_active,
        memory_temperature_c=_parse_float(item.get("memory_temperature_c")),
    )


def evaluate_thermal_soak_samples(
    samples: Sequence[ThermalSoakSample | Mapping[str, Any]],
    *,
    max_soak_temp_c: float = V100_SOAK_MAX_TEMP_C,
    nvdriver_hbm_oc_max_temp_c: float = V100_NVDRIVER_HBM_OC_MAX_TEMP_C,
    min_samples: int = 1,
    max_allowed_power_draw_w: float | None = None,
) -> ThermalSoakResult:
    """Evaluate multi-sample thermal/power/clock/ECC soak logs.

    Hard soak gate:
      - `sample_count >= min_samples`
      - `max_temp_c < max_soak_temp_c` (default `< 82.0C`)
      - `throttle_events == 0`
      - `ecc_errors == 0`

    Conditional `nvdriver` per-BDF HBM2 overclock eligibility:
      - `nvdriver_hbm_oc_eligible = (soak_passed and max_temp_c < 78.0 and ecc_errors == 0 and throttle_events == 0)`
    """
    coerced = [_coerce_soak_sample(s, i) for i, s in enumerate(samples)]
    failures: list[AuditFinding] = []
    warnings: list[AuditFinding] = []

    if len(coerced) < min_samples:
        failures.append(
            AuditFinding(
                check_id="soak_insufficient_samples",
                severity="FAIL",
                message=f"Thermal soak provided {len(coerced)} sample(s); minimum {min_samples} required.",
                observed=len(coerced),
                expected=f">= {min_samples}",
            )
        )
        return ThermalSoakResult(
            soak_passed=False,
            status="FAIL",
            nvdriver_hbm_oc_eligible=False,
            sample_count=len(coerced),
            gpu_count=0,
            duration_sec=0.0,
            max_temp_c=None,
            mean_temp_c=None,
            max_memory_temp_c=None,
            max_power_draw_w=None,
            mean_power_draw_w=None,
            min_sm_clock_mhz=None,
            mean_sm_clock_mhz=None,
            throttle_events=0,
            sw_power_cap_events=0,
            ecc_errors=0,
            max_soak_temp_threshold_c=max_soak_temp_c,
            nvdriver_hbm_oc_temp_threshold_c=nvdriver_hbm_oc_max_temp_c,
            per_gpu={},
            failures=failures,
            warnings=warnings,
        )

    per_gpu_buckets: dict[int, list[ThermalSoakSample]] = {}
    all_temps: list[float] = []
    all_mem_temps: list[float] = []
    all_powers: list[float] = []
    all_sm_clocks: list[float] = []
    all_ts: list[float] = []
    total_throttle_events = 0
    total_sw_pcap_events = 0

    for sample in coerced:
        per_gpu_buckets.setdefault(sample.gpu_index, []).append(sample)
        eff_temp = sample.temperature_c
        if sample.memory_temperature_c is not None:
            all_mem_temps.append(sample.memory_temperature_c)
            if sample.memory_temperature_c > eff_temp:
                eff_temp = sample.memory_temperature_c
        all_temps.append(eff_temp)
        all_powers.append(sample.power_draw_w)
        if sample.sm_clock_mhz > 0.0:
            all_sm_clocks.append(sample.sm_clock_mhz)
        all_ts.append(sample.timestamp_sec)

    per_gpu_summary: dict[str, dict[str, Any]] = {}
    total_ecc_errors = 0

    for gpu_idx in sorted(per_gpu_buckets):
        bucket = per_gpu_buckets[gpu_idx]
        gpu_temps = [
            max(s.temperature_c, s.memory_temperature_c)
            if s.memory_temperature_c is not None
            else s.temperature_c
            for s in bucket
        ]
        gpu_powers = [s.power_draw_w for s in bucket]
        gpu_clocks = [s.sm_clock_mhz for s in bucket if s.sm_clock_mhz > 0.0]

        gpu_throttles = 0
        gpu_sw_pcap = 0
        for s in bucket:
            _mask, mask_hazard, mask_sw_pcap = _parse_throttle_mask(s.throttle_reasons_hex)
            is_hazard = bool(s.throttle_active) or mask_hazard
            if is_hazard:
                gpu_throttles += 1
            if mask_sw_pcap:
                gpu_sw_pcap += 1

        # ECC counters in nvidia-smi are cumulative per GPU: take max per GPU to avoid double-counting.
        gpu_ecc = max((s.ecc_uncorrected_errors for s in bucket), default=0)
        total_ecc_errors += gpu_ecc
        total_throttle_events += gpu_throttles
        total_sw_pcap_events += gpu_sw_pcap

        gpu_max_temp = max(gpu_temps)
        gpu_hbm_oc_ok = (
            gpu_max_temp < nvdriver_hbm_oc_max_temp_c
            and gpu_ecc == 0
            and gpu_throttles == 0
        )
        per_gpu_summary[str(gpu_idx)] = {
            "gpu_index": gpu_idx,
            "sample_count": len(bucket),
            "max_temp_c": round(gpu_max_temp, 3),
            "mean_temp_c": round(sum(gpu_temps) / len(gpu_temps), 3),
            "max_power_draw_w": round(max(gpu_powers), 3),
            "mean_power_draw_w": round(sum(gpu_powers) / len(gpu_powers), 3),
            "min_sm_clock_mhz": round(min(gpu_clocks), 3) if gpu_clocks else None,
            "mean_sm_clock_mhz": (
                round(sum(gpu_clocks) / len(gpu_clocks), 3) if gpu_clocks else None
            ),
            "throttle_events": gpu_throttles,
            "sw_power_cap_events": gpu_sw_pcap,
            "ecc_errors": gpu_ecc,
            "nvdriver_hbm_oc_eligible": gpu_hbm_oc_ok,
        }

    max_temp_c = max(all_temps)
    mean_temp_c = sum(all_temps) / len(all_temps)
    max_mem_temp_c = max(all_mem_temps) if all_mem_temps else None
    max_power_w = max(all_powers)
    mean_power_w = sum(all_powers) / len(all_powers)
    min_sm_clock = min(all_sm_clocks) if all_sm_clocks else None
    mean_sm_clock = (sum(all_sm_clocks) / len(all_sm_clocks)) if all_sm_clocks else None
    duration_sec = max(0.0, max(all_ts) - min(all_ts))

    if not (max_temp_c < max_soak_temp_c):
        failures.append(
            AuditFinding(
                check_id="soak_max_temp_exceeded",
                severity="FAIL",
                message=(
                    f"Thermal soak peak temperature {max_temp_c:.1f}C >= {max_soak_temp_c:.1f}C limit."
                ),
                observed=max_temp_c,
                expected=f"< {max_soak_temp_c:.1f}C",
                remediation="Improve passive V100 blower shroud airflow or lower GPU power cap before deployment.",
            )
        )

    if total_throttle_events > 0:
        failures.append(
            AuditFinding(
                check_id="soak_throttle_events_detected",
                severity="FAIL",
                message=(
                    f"Thermal soak recorded {total_throttle_events} hazardous thermal/HW throttle event(s); "
                    "0 required."
                ),
                observed=total_throttle_events,
                expected=0,
                remediation="Check blower cooling, seating, and PSU rails before certifying Task 8.",
            )
        )

    if total_ecc_errors > 0:
        failures.append(
            AuditFinding(
                check_id="soak_ecc_errors_detected",
                severity="FAIL",
                message=(
                    f"Thermal soak recorded {total_ecc_errors} uncorrected HBM2 ECC error(s); 0 required."
                ),
                observed=total_ecc_errors,
                expected=0,
                remediation="Disable HBM OC and isolate affected GPU with `nvidia-smi -q -d ECC`.",
            )
        )

    if max_allowed_power_draw_w is not None and max_power_w > max_allowed_power_draw_w:
        warnings.append(
            AuditFinding(
                check_id="soak_power_draw_above_cap",
                severity="WARN",
                message=(
                    f"Observed peak GPU power draw {max_power_w:.1f}W exceeded "
                    f"{max_allowed_power_draw_w:.1f}W budget."
                ),
                observed=max_power_w,
                expected=f"<= {max_allowed_power_draw_w:.1f}W",
                remediation="Re-apply `sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 180`.",
            )
        )

    soak_passed = len(failures) == 0
    nvdriver_hbm_oc_eligible = (
        soak_passed
        and (max_temp_c < nvdriver_hbm_oc_max_temp_c)
        and (total_ecc_errors == 0)
        and (total_throttle_events == 0)
    )

    if soak_passed and not nvdriver_hbm_oc_eligible:
        warnings.append(
            AuditFinding(
                check_id="nvdriver_hbm_oc_gated_off",
                severity="WARN",
                message=(
                    f"Soak passed (< {max_soak_temp_c:.0f}C) at peak {max_temp_c:.1f}C, "
                    f"but `nvdriver` HBM2 OC is GATED OFF (requires < {nvdriver_hbm_oc_max_temp_c:.0f}C "
                    "and 0 ECC errors). Remain on stock NVIDIA R580 driver."
                ),
                observed=max_temp_c,
                expected=f"< {nvdriver_hbm_oc_max_temp_c:.0f}C for nvdriver HBM OC",
            )
        )

    return ThermalSoakResult(
        soak_passed=soak_passed,
        status="PASS" if soak_passed else "FAIL",
        nvdriver_hbm_oc_eligible=nvdriver_hbm_oc_eligible,
        sample_count=len(coerced),
        gpu_count=len(per_gpu_buckets),
        duration_sec=duration_sec,
        max_temp_c=max_temp_c,
        mean_temp_c=mean_temp_c,
        max_memory_temp_c=max_mem_temp_c,
        max_power_draw_w=max_power_w,
        mean_power_draw_w=mean_power_w,
        min_sm_clock_mhz=min_sm_clock,
        mean_sm_clock_mhz=mean_sm_clock,
        throttle_events=total_throttle_events,
        sw_power_cap_events=total_sw_pcap_events,
        ecc_errors=total_ecc_errors,
        max_soak_temp_threshold_c=max_soak_temp_c,
        nvdriver_hbm_oc_temp_threshold_c=nvdriver_hbm_oc_max_temp_c,
        per_gpu=per_gpu_summary,
        failures=failures,
        warnings=warnings,
    )


def _as_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return copy.deepcopy(obj.to_dict())
    if isinstance(obj, Mapping):
        return copy.deepcopy(dict(obj))
    raise TypeError(f"Expected dataclass with to_dict() or Mapping, got {type(obj).__name__}")


def _compute_expected_certification_summary(
    hardware_dict: Mapping[str, Any],
    offload_dict: Mapping[str, Any] | None,
    soak_dict: Mapping[str, Any] | None,
) -> dict[str, Any]:
    hw_status = str(hardware_dict.get("status", "FAIL"))
    hw_passed = hw_status == "PASS" and not bool(hardware_dict.get("hard_failed", True))
    hw_no_hard_fail = not bool(hardware_dict.get("hard_failed", True)) and hw_status != "FAIL"

    offload_present = offload_dict is not None
    offload_ok = bool(offload_dict.get("offload_verified", False)) if offload_present else False

    soak_present = soak_dict is not None
    soak_ok = bool(soak_dict.get("soak_passed", False)) if soak_present else False
    soak_hbm_oc = bool(soak_dict.get("nvdriver_hbm_oc_eligible", False)) if soak_present else False
    hw_ecc = int(hardware_dict.get("total_ecc_uncorrected_errors", 0) or 0)

    nvdriver_hbm_oc_eligible = bool(soak_hbm_oc and hw_no_hard_fail and hw_ecc == 0)

    task8_certified = bool(hw_passed and offload_ok and soak_ok)
    if task8_certified:
        cert_status = "CERTIFIED"
    elif (
        not hw_no_hard_fail
        or (offload_present and not offload_ok)
        or (soak_present and not soak_ok)
    ):
        cert_status = "FAILED"
    elif not hw_passed:
        cert_status = "PROVISIONAL_WARN"
    else:
        cert_status = "INCOMPLETE"

    return {
        "certification_status": cert_status,
        "task8_certified": task8_certified,
        "hardware_passed": hw_passed,
        "hardware_no_hard_failures": hw_no_hard_fail,
        "offload_verified": offload_ok,
        "thermal_soak_passed": soak_ok,
        "nvdriver_hbm_oc_eligible": nvdriver_hbm_oc_eligible,
    }


def seal_task8_certification(
    hardware_audit: HardwareAuditResult | Mapping[str, Any],
    *,
    offload_verification: OffloadVerificationResult | Mapping[str, Any] | None = None,
    thermal_soak: ThermalSoakResult | Mapping[str, Any] | None = None,
    host: str = "exocore-host",
    workstation_model: str = "Dual-Socket Workstation",
    notes: str | None = None,
    sealed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Emit a canonical SHA-256-sealed Task-8 hardware certification receipt
    (schema `exocore.task8_v100_certification.v1`).
    """
    hw_dict = _as_plain_dict(hardware_audit)
    offload_dict = _as_plain_dict(offload_verification) if offload_verification is not None else None
    soak_dict = _as_plain_dict(thermal_soak) if thermal_soak is not None else None

    summary = _compute_expected_certification_summary(hw_dict, offload_dict, soak_dict)

    body: dict[str, Any] = {
        "schema_version": TASK8_CERTIFICATION_SCHEMA,
        "sealed_at_utc": sealed_at_utc or _utc_now_iso(),
        "host": host,
        "workstation_model": workstation_model,
        **summary,
        "hardware_audit": hw_dict,
        "offload_verification": offload_dict,
        "thermal_soak": soak_dict,
    }
    if notes is not None:
        body["notes"] = notes

    canonical = _canonical_json_bytes(body)
    digest = hashlib.sha256(canonical).hexdigest()

    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    return sealed


def verify_task8_certification(receipt: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify SHA-256 cryptographic seal, schema version, and logical consistency
    of a Task-8 V100 certification receipt.
    """
    if not isinstance(receipt, Mapping):
        return (False, "Receipt must be a JSON object/mapping.")

    schema = receipt.get("schema_version")
    if schema != TASK8_CERTIFICATION_SCHEMA:
        return (
            False,
            f"Unexpected schema_version {schema!r}; expected {TASK8_CERTIFICATION_SCHEMA!r}.",
        )

    claimed_sha = receipt.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or not _HEX64_RE.fullmatch(claimed_sha):
        return (False, "Missing or malformed 64-char lowercase hex `receipt_sha256`.")

    body = copy.deepcopy(dict(receipt))
    body.pop("receipt_sha256", None)
    try:
        computed_sha = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    except (TypeError, ValueError) as exc:
        return (False, f"Receipt payload cannot be canonically serialized: {exc}")

    if not hmac.compare_digest(computed_sha, claimed_sha):
        return (
            False,
            f"SHA-256 mismatch (tampered receipt): expected {computed_sha}, got {claimed_sha}.",
        )

    # Internal logical consistency check: prevent re-signed fabricated certification claims
    hw = body.get("hardware_audit")
    if not isinstance(hw, Mapping):
        return (False, "Receipt missing `hardware_audit` object.")
    offload = body.get("offload_verification")
    if offload is not None and not isinstance(offload, Mapping):
        return (False, "Receipt `offload_verification` must be an object or null.")
    soak = body.get("thermal_soak")
    if soak is not None and not isinstance(soak, Mapping):
        return (False, "Receipt `thermal_soak` must be an object or null.")

    expected_summary = _compute_expected_certification_summary(hw, offload, soak)
    for key, exp_val in expected_summary.items():
        if body.get(key) != exp_val:
            return (
                False,
                f"INCONSISTENT_CERTIFICATION_CLAIM: field `{key}` is {body.get(key)!r}, "
                f"but underlying gate evidence requires {exp_val!r}.",
            )

    return (True, "OK")


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint (`audit-hardware`, `verify-offload`, `evaluate-soak`,
#    `certify`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _write_json_out(path_str: str | None, payload: Mapping[str, Any]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task-8 4x V100 32GB (Volta sm_70) Day-1 Bring-Up & Offload Certification Harness"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit-hardware
    p_hw = sub.add_parser(
        "audit-hardware",
        help="Audit 4x Tesla V100 32GB Volta sm_70 hardware telemetry (live nvidia-smi or CSV file).",
    )
    p_hw.add_argument("--nvidia-smi-csv", default=None, help="Path to captured nvidia-smi CSV file.")
    p_hw.add_argument("--cuda-version", default=None, help="Explicit CUDA version (e.g. 12.8).")
    p_hw.add_argument("--nvcc-output-file", default=None, help="Optional file containing `nvcc --version` output.")
    p_hw.add_argument("--expected-gpus", type=int, default=EXPECTED_V100_COUNT)
    p_hw.add_argument("--max-power-limit", type=float, default=HOST_1300W_SAFE_POWER_LIMIT_W)
    p_hw.add_argument("--strict-psu-120v", action="store_true")
    p_hw.add_argument("--out", default=None, help="Optional output JSON report path.")

    # verify-offload
    p_off = sub.add_parser(
        "verify-offload",
        help="Verify genuine Volta GPU offload via llama-server log, compute-app VRAM, and live HTTP generation.",
    )
    p_off.add_argument("--base-url", required=True, help="Running llama-server base URL (e.g. http://127.0.0.1:18799).")
    p_off.add_argument("--log-file", required=True, help="Path to llama-server startup log file.")
    p_off.add_argument(
        "--compute-apps-csv",
        default=None,
        help="Optional captured `nvidia-smi --query-compute-apps=...` CSV; queries live nvidia-smi if omitted.",
    )
    p_off.add_argument("--model", default=None)
    p_off.add_argument("--api-key-file", default=None)
    p_off.add_argument("--min-expected-tps", type=float, default=5.0)
    p_off.add_argument("--min-vram-mib", type=float, default=1024.0)
    p_off.add_argument("--min-offloaded-layers", type=int, default=1)
    p_off.add_argument("--require-all-layers", action="store_true")
    p_off.add_argument("--expected-cuda-devices", default=None, help="Comma-separated list e.g. CUDA0,CUDA1,CUDA2")
    p_off.add_argument("--expected-min-active-gpus", type=int, default=1)
    p_off.add_argument("--expected-pid", type=int, default=None)
    p_off.add_argument("--prompt", default="Summarize Volta V100 HBM2 memory bandwidth in two sentences.")
    p_off.add_argument("--max-tokens", type=int, default=64)
    p_off.add_argument("--timeout", type=float, default=60.0)
    p_off.add_argument("--endpoint-mode", default="chat", choices=("chat", "completion"))
    p_off.add_argument("--skip-health", action="store_true")
    p_off.add_argument("--out", default=None, help="Optional output JSON report path.")

    # evaluate-soak
    p_soak = sub.add_parser(
        "evaluate-soak",
        help="Evaluate multi-sample V100 thermal soak logs and gate nvdriver HBM OC eligibility.",
    )
    soak_src = p_soak.add_mutually_exclusive_group(required=True)
    soak_src.add_argument("--soak-csv", default=None, help="Path to multi-sample nvidia-smi CSV soak log.")
    soak_src.add_argument("--soak-json", default=None, help="Path to JSON list of thermal soak sample objects.")
    p_soak.add_argument("--max-temp", type=float, default=V100_SOAK_MAX_TEMP_C)
    p_soak.add_argument("--hbm-oc-temp", type=float, default=V100_NVDRIVER_HBM_OC_MAX_TEMP_C)
    p_soak.add_argument("--min-samples", type=int, default=1)
    p_soak.add_argument("--out", default=None)

    # certify
    p_cert = sub.add_parser(
        "certify",
        help="Seal a canonical SHA-256 Task-8 V100 certification receipt from gate JSON files.",
    )
    p_cert.add_argument("--hardware-json", required=True)
    p_cert.add_argument("--offload-json", default=None)
    p_cert.add_argument("--soak-json", default=None)
    p_cert.add_argument("--host", default="exocore-host")
    p_cert.add_argument("--workstation-model", default="Dual-Socket Workstation")
    p_cert.add_argument("--notes", default=None)
    p_cert.add_argument("--out", default=None)

    # verify-receipt
    p_vr = sub.add_parser(
        "verify-receipt",
        help="Verify SHA-256 integrity and logical consistency of a Task-8 V100 certification receipt.",
    )
    p_vr.add_argument("receipt_path", help="Path to sealed Task-8 JSON receipt file.")

    args = parser.parse_args(argv)

    if args.command == "audit-hardware":
        banner_cuda: str | None = None
        if args.nvidia_smi_csv:
            csv_text = Path(args.nvidia_smi_csv).read_text(encoding="utf-8")
        else:
            csv_text, banner_cuda = collect_local_nvidia_smi_csv()

        nvcc_text = (
            Path(args.nvcc_output_file).read_text(encoding="utf-8")
            if args.nvcc_output_file
            else None
        )
        res = audit_v100_hardware_state(
            csv_text,
            cuda_version=args.cuda_version,
            nvcc_output=nvcc_text,
            nvidia_smi_banner=banner_cuda,
            expected_gpus=args.expected_gpus,
            max_safe_power_limit_w=args.max_power_limit,
            strict_psu_120v_gate=args.strict_psu_120v,
        )
        payload = res.to_dict()
        _write_json_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        if res.status == "PASS":
            return 0
        if res.status == "WARN":
            return 2
        return 1

    if args.command == "verify-offload":
        log_text = Path(args.log_file).read_text(encoding="utf-8")
        if args.compute_apps_csv:
            apps_csv = Path(args.compute_apps_csv).read_text(encoding="utf-8")
        else:
            apps_csv = collect_local_compute_apps_csv()

        exp_devs = (
            [d.strip().upper() for d in args.expected_cuda_devices.split(",") if d.strip()]
            if args.expected_cuda_devices
            else None
        )
        res = verify_real_v100_offload_and_speed(
            base_url=args.base_url,
            llama_server_log=log_text,
            compute_apps_csv=apps_csv,
            min_expected_tps=args.min_expected_tps,
            min_vram_mib=args.min_vram_mib,
            min_offloaded_layers=args.min_offloaded_layers,
            require_all_layers_offloaded=args.require_all_layers,
            expected_cuda_devices=exp_devs,
            expected_min_active_gpus=args.expected_min_active_gpus,
            expected_pid=args.expected_pid,
            prompt=args.prompt,
            model=args.model,
            max_tokens=args.max_tokens,
            timeout_sec=args.timeout,
            endpoint_mode=args.endpoint_mode,
            check_health=not args.skip_health,
            api_key_file=args.api_key_file,
        )
        payload = res.to_dict()
        _write_json_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0 if res.offload_verified else 1

    if args.command == "evaluate-soak":
        if args.soak_csv:
            soak_samples: Sequence[ThermalSoakSample | Mapping[str, Any]] = parse_thermal_soak_csv(
                Path(args.soak_csv).read_text(encoding="utf-8")
            )
        else:
            soak_samples = json.loads(Path(args.soak_json).read_text(encoding="utf-8"))
        res = evaluate_thermal_soak_samples(
            soak_samples,
            max_soak_temp_c=args.max_temp,
            nvdriver_hbm_oc_max_temp_c=args.hbm_oc_temp,
            min_samples=args.min_samples,
        )
        payload = res.to_dict()
        _write_json_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0 if res.soak_passed else 1

    if args.command == "certify":
        hw_data = json.loads(Path(args.hardware_json).read_text(encoding="utf-8"))
        off_data = (
            json.loads(Path(args.offload_json).read_text(encoding="utf-8"))
            if args.offload_json
            else None
        )
        soak_data = (
            json.loads(Path(args.soak_json).read_text(encoding="utf-8"))
            if args.soak_json
            else None
        )
        receipt = seal_task8_certification(
            hw_data,
            offload_verification=off_data,
            thermal_soak=soak_data,
            host=args.host,
            workstation_model=args.workstation_model,
            notes=args.notes,
        )
        _write_json_out(args.out, receipt)
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["task8_certified"] else 1

    if args.command == "verify-receipt":
        raw = json.loads(Path(args.receipt_path).read_text(encoding="utf-8"))
        ok, reason = verify_task8_certification(raw)
        print(
            json.dumps(
                {
                    "verified": ok,
                    "reason": reason,
                    "schema_version": raw.get("schema_version") if isinstance(raw, dict) else None,
                    "task8_certified": raw.get("task8_certified") if isinstance(raw, dict) else None,
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_v100_day1_bringup_verifier",
        "description": (
            "Volta sm_70 (4x Tesla V100 32GB) automated hardware telemetry audit, CUDA 12.x / BF16 guard, "
            "thermal soak evaluator, and cryptographic SHA-256 bring-up certification receipt verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["audit_hardware", "evaluate_soak", "certify_sample", "verify_receipt"],
                    "default": "certify_sample",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


def _default_sample_v100_csv() -> str:
    header = (
        "index, name, uuid, memory.total, memory.used, memory.free, "
        "temperature.gpu, power.draw, power.limit, power.max_limit, "
        "persistence_mode, pcie.link.gen.current, pcie.link.gen.max, "
        "pcie.link.width.current, pcie.link.width.max, compute_cap, driver_version, "
        "ecc.errors.uncorrected.aggregate.total"
    )
    rows = [
        f"{i}, Tesla V100-SXM2-32GB, GPU-00000000-0000-0000-0000-00000000000{i}, "
        "32768 MiB, 512 MiB, 32256 MiB, 42, 48.0 W, 180.0 W, 300.0 W, Enabled, 3, 3, 16, 16, 7.0, 550.90.07, 0"
        for i in range(4)
    ]
    return "\n".join([header] + rows)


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
    """Unified ExoCore deterministic dispatcher for V100 Day-1 Bring-Up Verifier."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'certify_sample')
        if act in ("audit_hardware", "certify_sample"):
            csv_text = str(p.get("nvidia_smi_csv") or _default_sample_v100_csv())
            cuda_ver = str(p.get("cuda_version") or "12.8")
            hw = audit_v100_hardware_state(
                csv_text,
                cuda_version=cuda_ver,
                expected_gpus=int(p.get("expected_gpus", 4)),
                max_safe_power_limit_w=float(p.get("max_safe_power_limit_w", 180.0)),
            )
            if act == "audit_hardware":
                out: dict[str, Any] = {
                    "ok": hw.status in ("PASS", "WARN"),
                    "engine": "v100_day1_bringup_verifier",
                    "action": act,
                    "hardware_audit": hw.to_dict(),
                }
            else:
                soak_samples = [
                    ThermalSoakSample(
                        timestamp_sec=float(i * 60),
                        gpu_index=g,
                        temperature_c=58.0 + g,
                        power_draw_w=172.0,
                        sm_clock_mhz=1380.0,
                        mem_clock_mhz=877.0,
                        throttle_reasons_hex="0x0000000000000000",
                    )
                    for i in range(3)
                    for g in range(4)
                ]
                soak = evaluate_thermal_soak_samples(soak_samples)
                receipt = seal_task8_certification(
                    hw.to_dict(),
                    thermal_soak=soak.to_dict(),
                    host=str(p.get("host", "exocore-host")),
                    workstation_model=str(p.get("workstation_model", "Dual-Socket Workstation")),
                )
                ver_ok, ver_reason = verify_task8_certification(receipt)
                out = {
                    "ok": bool(ver_ok and hw.status == "PASS" and soak.soak_passed),
                    "engine": "v100_day1_bringup_verifier",
                    "action": act,
                    "hardware_status": hw.status,
                    "soak_passed": soak.soak_passed,
                    "receipt_verified": ver_ok,
                    "receipt_reason": ver_reason,
                    "receipt": receipt,
                }
        elif act == "evaluate_soak":
            raw_samples = p.get("samples", [])
            soak = evaluate_thermal_soak_samples(raw_samples)
            out = {"ok": bool(soak.soak_passed), "engine": "v100_day1_bringup_verifier", "action": act, "soak": soak.to_dict()}
        elif act == "verify_receipt":
            ok, reason = verify_task8_certification(p.get("receipt", {}))
            out = {"ok": bool(ok), "engine": "v100_day1_bringup_verifier", "action": act, "verified": ok, "reason": reason}
        else:
            out = {"ok": False, "engine": "v100_day1_bringup_verifier", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "v100_day1_bringup_verifier", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
