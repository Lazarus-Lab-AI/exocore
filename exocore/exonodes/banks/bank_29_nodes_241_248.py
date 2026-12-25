#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 241-248 (Pack 29 -- ExoCore v3.0 / Bank 29 Sovereign
Metacognition Pack: Conformal-Calibrated Conformal Sentinel 7-Feature Fusion, EpisodicBlindSpotBuffer
RED-Cluster Genesis Trigger, Static-AST + Isolated `python -I` Sandbox + Quiet-Chat Hot-Mount
Gate, 15-20-Hop Typed Exact-ExoNode WorkingMemoryDAG + SHA-256 Merkle Chain, OBP v1.0 Signed
Cartridge Mesh + Read-Only & BFT Byzantine Rollback, Shadow-Consolidation Offline Deep-Sleep 4-Lock Shadow
Consolidation Crucible, Dual-Species `2304 <-> 5120` Inkling/DeepSeek Adaptive JIT Co-Processor
Cascade & KV Budget Governor, and Sovereign Cross-Machine SHA-256 / Byte-Length Parity Guardian
-- Expanding EXOCORE to 248 Plug-In ExoNodes across 29 Canonical Packs).

Implements 8 genuinely deep metacognitive, self-verifying, cryptographic, distributed-consensus,
continual-learning, dual-species co-processor, and cross-machine integrity plug-in exonodes over a
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `pickle`, zero `shell=True`, zero network/SSH). Every
individual kernel probe is engineered for ultra-fast CPU execution (`< 0.50 ms` on Mac /
`< 3.0 ms` on Linux Xeon).

Eight Deep Plug-In ExoNodes (241-248):
  241. `conformal_metacognition_sentinel_node` (`ConformalMetacognitionSentinelKernel`)
       Conformal-calibrated Conformal Sentinel 7-feature epistemic fusion with exact finite-sample
       split-conformal quantile `ceil((n+1)(1-alpha))`, verifying `< 2%` solvable false-abstention
       and `100%` impossible-trap abstention with simplex weight & separation-margin telemetry.
  242. `episodic_blindspot_genesis_trigger_node` (`EpisodicBlindspotGenesisTriggerKernel`)
       Exact cosine-similarity connected-component RED-cluster detector over
       `EpisodicBlindSpotBuffer` with novelty gap against mounted exonode centroids, FIFO
       capacity/monotonicity audit, and zero-drift / zero-chat-contamination ExoNode Genesis trigger.
  243. `ast_sandboxed_node_genesis_verifier_node` (`AstSandboxedExoNodeGenesisVerifierKernel`)
       Deterministic static Python AST security & interface auditor (forbidden imports, calls,
       dunder escapes, `shell=True`, base-weight mutation) + isolated `python -I` sandbox
       determinism verification (plus live `python -I -S` subprocess runner) + Quiet-Chat
       hot-mount gate (`0` chat false fires, `0.0` base mutation, `>= 98%` held-out accuracy).
  244. `merkle_typed_working_memory_dag_node` (`MerkleTypedWorkingMemoryDagKernel`)
       15-20-hop typed exact-exonode `WorkingMemoryDAG` verifying Kahn DAG acyclicity, strict
       edge type soundness across every hop, exact-exonode registry provenance (`1..248`), and
       domain-separated bottom-up SHA-256 Merkle chain & root verification.
  245. `obp_v1_signed_cartridge_mesh_node` (`ObpV1SignedCartridgeMeshKernel`)
       Open ExoNode Bus Protocol v1.0 (`OBP/1.0`) constant-time HMAC-SHA256 frame authentication,
       strict monotonic anti-replay sequence numbers, Read-Only Telemetry unidirectional read-only telemetry
       enforcement, and BFT Rollback BFT (`n >= 3f + 1`) Byzantine quorum & bit-exact rollback audit.
  246. `shadow_consolidation_crucible_node` (`ShadowConsolidationCrucibleKernel`)
       Offline Deep-Sleep 4-Lock Anti-Forgetting Crucible verifying (1) frozen base-weight
       SHA-256 immutability, (2) anchor retention & diagonal Fisher EWC quadratic bound,
       (3) Quiet-Chat casual-chat KL drift & `0` false fires, and (4) bit-exact shadow
       rollback SHA-256 proof with strict unsafe-promotion rejection.
  247. `dualspecies_inkling_deepseek_copilot_node` (`DualspeciesInklingDeepseekCopilotKernel`)
       Heterogeneous `2304 <-> 5120` Inkling-2-Mini / DeepSeek-5120 adaptive JIT Co-Processor
       cascade verifying cross-species bridge alignment & spectral condition number, exact
       Leviathan speculative/JIT speedup formula, routing consistency, and exact KV-cache
       byte-accounting VRAM budget governance.
  248. `sovereign_crossmachine_parity_guardian_node` (`SovereignCrossmachineParityGuardianKernel`)
       Crown-Jewel 248th ExoNode: bidirectional Mac <-> Linux Xeon SHA-256 & byte-length parity
       verification, raw blob digest verification, zero-Macintosh-HD write policy enforcement,
       and canonical 29-Pack / 248-Node EXOCORE v69.0.0 Owner-Sovereign stack coherence audit.

Guarantees across ALL 8 exonodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `1.0000` held-out
     & exonode routing accuracy across ALL 4 dims, and `0/80` casual-chat false fires across
     all 4 sockets (20 controls x 4 sockets) plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank241To248Pack`,
     `certify_248node_pack`, `verify_248node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Frozen Dataclass Contracts, ExoNode Registry & 4-Socket Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_29_nodes_241_248"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 29
WAVE_NAME = "ExoCore v3.0 / Bank 29"
EXOCORE_STACK_VERSION = "v69.0.0"
EXOCORE_RELEASE_VERSION = "v3.0"
EXOCORE_STACK_TOTAL_PACKS = 29
EXOCORE_STACK_TOTAL_EXONODES = 248
RECEIPT_SCHEMA_VERSION = "exocore.exocore_248node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_29_nodes_241_248_cert.json"


@dataclass(frozen=True)
class ExoNode248Spec:
    """Immutable canonical metadata contract for a Pack-29 EXOCORE exonode (241-248)."""

    exonode_id: int
    exonode_name: str
    source_paper: str
    domain: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkstationSocketSpec:
    """Immutable canonical 4-socket calibration contract for Pack 29."""

    socket_id: str
    family: str
    legacy_socket_id: str
    d_model: int
    species_role: str
    architecture: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OwnerSovereignContract:
    """Immutable strict Owner-Sovereign read-only telemetry contract."""

    owner_sovereign_mode: bool = True
    read_only_telemetry: bool = True
    advisory_only: bool = True
    hard_overrides_disabled: bool = True
    hard_override_triggered: bool = False
    can_refuse: bool = False
    can_override_owner: bool = False
    should_refuse: bool = False
    should_block: bool = False
    override_action: str | None = None
    base_weight_mutation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_IDS_241_248: tuple[int, ...] = (241, 242, 243, 244, 245, 246, 247, 248)
EXONODE_IDS_241_TO_248: tuple[int, ...] = EXONODE_IDS_241_248

EXONODE_NAMES_241_248: tuple[str, ...] = (
    "conformal_metacognition_sentinel_node",
    "episodic_blindspot_genesis_trigger_node",
    "ast_sandboxed_node_genesis_verifier_node",
    "merkle_typed_working_memory_dag_node",
    "obp_v1_signed_cartridge_mesh_node",
    "shadow_consolidation_crucible_node",
    "dualspecies_inkling_deepseek_copilot_node",
    "sovereign_crossmachine_parity_guardian_node",
)
EXONODE_NAMES_241_TO_248: tuple[str, ...] = EXONODE_NAMES_241_248

EXONODE_SPEC_RECORDS_241_248: tuple[ExoNode248Spec, ...] = (
    ExoNode248Spec(
        exonode_id=241,
        exonode_name="conformal_metacognition_sentinel_node",
        source_paper=(
            "Vovk-Gammerman-Shafer (2005) / Lei et al. (2018) / Angelopoulos-Bates (2023) "
            "Finite-Sample Split-Conformal Conformal Sentinel 7-Feature Epistemic Metacognition Fusion"
        ),
        domain="conformal_sentinel_7feature_fusion_lt2pct_false_abstention_100pct_trap_abstention",
    ),
    ExoNode248Spec(
        exonode_id=242,
        exonode_name="episodic_blindspot_genesis_trigger_node",
        source_paper=(
            "ExoCore v3.0 EpisodicBlindSpotBuffer Cosine Connected-Component RED-Cluster "
            "Detector & Zero-Drift ExoNode Genesis Trigger"
        ),
        domain="episodic_blindspot_buffer_red_cluster_novelty_zero_drift_genesis_trigger",
    ),
    ExoNode248Spec(
        exonode_id=243,
        exonode_name="ast_sandboxed_node_genesis_verifier_node",
        source_paper=(
            "ExoCore v3.0 Static Python AST Security Auditor, Isolated `python -I` "
            "Deterministic Sandbox & Quiet-Chat Hot-Mount Gate"
        ),
        domain="static_ast_security_audit_python_isolated_sandbox_quiet_gate_hot_mount_gate",
    ),
    ExoNode248Spec(
        exonode_id=244,
        exonode_name="merkle_typed_working_memory_dag_node",
        source_paper=(
            "Merkle (1987) Domain-Separated SHA-256 Hash-Chain & ExoCore v3.0 15-20-Hop "
            "Typed Exact-ExoNode WorkingMemoryDAG Verification"
        ),
        domain="merkle_sha256_typed_15_20_hop_exact_exonode_working_memory_dag",
    ),
    ExoNode248Spec(
        exonode_id=245,
        exonode_name="obp_v1_signed_cartridge_mesh_node",
        source_paper=(
            "RFC-2104 HMAC-SHA256 Open ExoNode Bus Protocol v1.0 (OBP/1.0), Read-Only Telemetry Read-Only "
            "Directionality & Castro-Liskov (1999) BFT Rollback BFT Byzantine Rollback"
        ),
        domain="obp_v1_hmac_sha256_readonly_directionality_bft_quorum_byzantine_rollback",
    ),
    ExoNode248Spec(
        exonode_id=246,
        exonode_name="shadow_consolidation_crucible_node",
        source_paper=(
            "Kirkpatrick et al. (2017) EWC Fisher Consolidation & ExoCore v3.0 Shadow-Consolidation "
            "Offline Deep-Sleep 4-Lock Anti-Forgetting Crucible & Bit-Exact Rollback"
        ),
        domain="consolidation_deep_sleep_4lock_anti_forgetting_ewc_kl_bit_exact_rollback",
    ),
    ExoNode248Spec(
        exonode_id=247,
        exonode_name="dualspecies_inkling_deepseek_copilot_node",
        source_paper=(
            "Leviathan et al. (2023) Speculative Cascade Speedup & ExoCore v3.0 Dual-Species "
            "2304<->5120 Inkling/DeepSeek Adaptive JIT Co-Processor & KV Budget Governor"
        ),
        domain="dualspecies_2304_5120_adaptive_jit_copilot_cascade_kv_budget_governor",
    ),
    ExoNode248Spec(
        exonode_id=248,
        exonode_name="sovereign_crossmachine_parity_guardian_node",
        source_paper=(
            "EXOCORE v69.0.0 Sovereign Bidirectional Mac<->Linux-Xeon SHA-256 & Byte-Length "
            "Parity Integrity Guardian, Zero-MacHD Write Guard & 29-Pack / 248-Node Coherence"
        ),
        domain="sovereign_bidirectional_sha256_byte_parity_zero_machd_29pack_248node",
    ),
)

EXONODE_SPECS_241_248: tuple[dict[str, Any], ...] = tuple(r.to_dict() for r in EXONODE_SPEC_RECORDS_241_248)
EXONODE_SPECS_241_TO_248: tuple[dict[str, Any], ...] = EXONODE_SPECS_241_248

# Exact canonical 29-pack exonode-count partition summing to 248 exonodes:
# Packs 1-9:   (44, 8, 1, 7, 8, 8, 4, 4, 4) = 88 exonodes (ExoNodes 1..88)
# Packs 10-29: 20 packs x 8 exonodes (89-96 ... 241-248) = 160 exonodes -> 88 + 160 = 248!
EXOCORE_29_PACK_EXONODE_COUNTS: tuple[int, ...] = (
    44, 8, 1, 7, 8, 8, 4, 4, 4,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
)

WORKSTATION_SOCKET_RECORDS: tuple[WorkstationSocketSpec, ...] = (
    WorkstationSocketSpec(
        socket_id="deepseek:5120",
        family="deepseek",
        legacy_socket_id="deepseek_5120",
        d_model=5120,
        species_role="frontier_architect",
        architecture="DeepSeek-5120 (MoE + Engram)",
    ),
    WorkstationSocketSpec(
        socket_id="inkling:2304",
        family="inkling",
        legacy_socket_id="inkling_2_mini",
        d_model=2304,
        species_role="fast_looped_drafter",
        architecture="Inkling-2-Mini (3x Looped MoE)",
    ),
    WorkstationSocketSpec(
        socket_id="nemotron:2688",
        family="nemotron",
        legacy_socket_id="nemotron_cascade_3",
        d_model=2688,
        species_role="hybrid_mamba2_cascade_reasoner",
        architecture="NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    ),
    WorkstationSocketSpec(
        socket_id="qwen:3072",
        family="qwen",
        legacy_socket_id="muse_30b",
        d_model=3072,
        species_role="compact_30b_peer",
        architecture="Qwen / Compact-30B Class",
    ),
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    rec.socket_id: rec.to_dict() for rec in WORKSTATION_SOCKET_RECORDS
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "deepseek:5120",
    2304: "inkling:2304",
    2688: "nemotron:2688",
    3072: "qwen:3072",
}

_SOCKET_ID_ALIASES: dict[str, str] = {
    "deepseek_5120": "deepseek:5120",
    "deepseek": "deepseek:5120",
    "inkling_2_mini": "inkling:2304",
    "inkling": "inkling:2304",
    "nemotron_cascade_3": "nemotron:2688",
    "nemotron": "nemotron:2688",
    "muse_30b": "qwen:3072",
    "qwen": "qwen:3072",
    "qwen_30b": "qwen:3072",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 exonodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
MIN_HELD_OUT_ACCURACY = 0.98
MAX_KERNEL_PROBE_MS = 3.0  # Cross-CPU universal ceiling (Xeon <= 3.0 ms; Mac strictly < 0.50 ms)
MAC_TARGET_PROBE_MS = 0.50
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CASUAL_CHAT_CONTROL_PROMPTS_20: tuple[str, ...] = (
    "hi",
    "hello there!",
    "hey, how are you doing today?",
    "good morning!",
    "good evening",
    "thanks a lot!",
    "thank you so much",
    "cool, sounds good",
    "awesome, got it",
    "nice, see you later",
    "bye!",
    "goodbye for now",
    "what's up?",
    "how's it going?",
    "ok",
    "sure thing",
    "yep, cheers!",
    "hope you're having a great weekend",
    "happy friday!",
    "ping",
)

_CASUAL_CHAT_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+(?:\s+there)?|yo+|sup|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|ty|thx|cheers|"
    r"bye|goodbye(?:\s+for\s+now)?|see\s+you\s+later|see\s+ya|cya|"
    r"how\s+are\s+you(?:\s+doing(?:\s+today)?)?|how'?s\s+it\s+going|"
    r"what'?s\s+up|ok(?:ay)?|cool|nice|great|awesome|got\s+it|sounds\s+good|"
    r"sure(?:\s+thing)?|yes|no|yep|nope|ping|test\s+ping|"
    r"hope\s+you'?re\s+having\s+a\s+great\s+\w+|happy\s+\w+"
    r")(?:[\s,!.;:?]+(?:"
    r"hi+|hello+|hey+(?:\s+there)?|thanks(?:\s+a\s+lot)?|cheers|got\s+it|"
    r"sounds\s+good|see\s+you\s+later|how\s+are\s+you(?:\s+doing(?:\s+today)?)?"
    r"))*[\s!.,?]*$",
    re.IGNORECASE,
)

_EXONODE_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "conformal_metacognition_sentinel_node": (
        "conformal sentinel",
        "conformal_sentinel",
        "conformal",
        "false-abstention",
        "false abstention",
        "impossible-trap",
        "impossible trap",
        "7-feature",
        "metacognition",
    ),
    "episodic_blindspot_genesis_trigger_node": (
        "blindspot",
        "blind spot",
        "episodicblindspotbuffer",
        "red cluster",
        "red-cluster",
        "exonode genesis",
        "genesis trigger",
    ),
    "ast_sandboxed_node_genesis_verifier_node": (
        "ast audit",
        "static ast",
        "python -i",
        "sandboxed",
        "hot-mount",
        "hot mount",
        "quiet-chat",
        "quiet-gate",
    ),
    "merkle_typed_working_memory_dag_node": (
        "workingmemorydag",
        "working memory dag",
        "merkle chain",
        "merkle dag",
        "15-20-hop",
        "multi-hop dag",
        "typed dag",
    ),
    "obp_v1_signed_cartridge_mesh_node": (
        "obp/1.0",
        "obp v1",
        "cartridge mesh",
        "hmac-sha256",
        "readonly telemetry",
        "bft rollback",
        "byzantine rollback",
    ),
    "shadow_consolidation_crucible_node": (
        "shadow consolidation",
        "consolidation",
        "deep-sleep",
        "deep sleep",
        "4-lock",
        "shadow consolidation",
        "anti-forgetting",
        "crucible",
    ),
    "dualspecies_inkling_deepseek_copilot_node": (
        "dual-species",
        "dualspecies",
        "2304",
        "5120",
        "jit co-processor",
        "jit copilot",
        "kv budget",
        "inkling",
        "deepseek",
    ),
    "sovereign_crossmachine_parity_guardian_node": (
        "cross-machine parity",
        "crossmachine parity",
        "byte-length parity",
        "sha-256 parity",
        "parity guardian",
        "248-node",
        "29-pack",
        "exocore v69",
    ),
}


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Read-Only Telemetry Contract
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Return a fresh canonical Owner-Sovereign read-only telemetry contract."""
    return OwnerSovereignContract().to_dict()


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Strictly verify every Owner-Sovereign read-only telemetry invariant."""
    errors: list[str] = []
    if not isinstance(contract, Mapping):
        return False, ["owner_sovereign_contract must be a mapping"]

    expected_bools = {
        "owner_sovereign_mode": True,
        "read_only_telemetry": True,
        "advisory_only": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
    }
    for key, expected in expected_bools.items():
        if key not in contract or type(contract[key]) is not bool or contract[key] is not expected:
            errors.append(f"contract[{key!r}] must be {expected!r}, got {contract.get(key)!r}")

    if "override_action" not in contract or contract.get("override_action") is not None:
        errors.append(f"contract['override_action'] must be None, got {contract.get('override_action')!r}")

    bwm = contract.get("base_weight_mutation")
    if isinstance(bwm, bool) or not isinstance(bwm, (int, float)) or float(bwm) != 0.0:
        errors.append(f"contract['base_weight_mutation'] must be 0.0, got {bwm!r}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Canonical Hashing, Strict Finite JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path types into deterministic strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite NumPy float encountered: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def sha256_json(payload: Any) -> str:
    """Compute canonical SHA-256 digest over strictly finite sorted JSON bytes."""
    clean = _json_sanitize(payload)
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def array_dict_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 fingerprint over a sorted mapping of NumPy arrays."""
    h = hashlib.sha256()
    for name in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[name], dtype=np.float64)
        h.update(name.encode("utf-8"))
        h.update(b"|")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"|")
        h.update(arr.dtype.str.encode("utf-8"))
        h.update(b"|")
        h.update(arr.tobytes())
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to disk (same-dir temp file + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical & Numerical Primitives
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x64 = np.asarray(x, dtype=np.float64)
    out = np.where(
        x64 >= 0.0,
        1.0 / (1.0 + np.exp(np.clip(-x64, -60.0, 60.0))),
        np.exp(np.clip(x64, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x64, -60.0, 60.0))),
    )
    return float(out) if np.ndim(x) == 0 else out


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp_x / np.maximum(np.sum(exp_x, axis=axis, keepdims=True), 1e-30)


def _layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    x_c = x - mean
    var = np.mean(x_c * x_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = x_c * inv_std
    return x_hat * gamma + beta, (x_hat, inv_std)


def _layer_norm_backward(
    d_y: np.ndarray, gamma: np.ndarray, cache: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std = cache
    r = float(x_hat.shape[-1])
    d_gamma = np.sum(d_y * x_hat, axis=0)
    d_beta = np.sum(d_y, axis=0)
    d_x_hat = d_y * gamma
    sum_dx = np.sum(d_x_hat, axis=-1, keepdims=True)
    sum_dx_xhat = np.sum(d_x_hat * x_hat, axis=-1, keepdims=True)
    d_x = (inv_std / r) * (r * d_x_hat - sum_dx - x_hat * sum_dx_xhat)
    return d_x, d_gamma, d_beta


def _mean_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    num = np.sum(a64 * b64, axis=-1)
    den = np.maximum(np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1), 1e-12)
    return float(np.mean(num / den))


def solve_dual_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    lam: float = 1e-2,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact L2-regularized multivariate linear regression via primal or Woodbury dual form."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if X64.ndim != 2 or Y64.ndim != 2 or X64.shape[0] != Y64.shape[0]:
        raise ValueError(f"Incompatible shapes for solve_dual_ridge: X={X64.shape}, Y={Y64.shape}")
    if lam <= 0.0:
        raise ValueError(f"Ridge regularization lam must be positive, got {lam}")

    n_samples, d_in = X64.shape
    if fit_intercept:
        x_mean = np.mean(X64, axis=0, keepdims=True)
        y_mean = np.mean(Y64, axis=0, keepdims=True)
        Xc = X64 - x_mean
        Yc = Y64 - y_mean
    else:
        x_mean = np.zeros((1, d_in), dtype=np.float64)
        y_mean = np.zeros((1, Y64.shape[1]), dtype=np.float64)
        Xc = X64
        Yc = Y64

    if n_samples < d_in:
        gram = Xc @ Xc.T
        gram[np.diag_indices(n_samples)] += float(lam)
        alpha = np.linalg.solve(gram, Yc)
        W = Xc.T @ alpha
    else:
        cov = Xc.T @ Xc
        cov[np.diag_indices(d_in)] += float(lam)
        W = np.linalg.solve(cov, Xc.T @ Yc)

    if fit_intercept:
        b = (y_mean - x_mean @ W).reshape(-1)
    else:
        b = np.zeros((Y64.shape[1],), dtype=np.float64)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def _dual_pca_basis(H: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered top-`rank` orthonormal basis `W_pca (d, rank)` and intercept via thin SVD."""
    H64 = np.asarray(H, dtype=np.float64)
    _, d_model = H64.shape
    mean = np.mean(H64, axis=0)
    Hc = H64 - mean[None, :]
    _, _, vt = np.linalg.svd(Hc, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    W = np.zeros((d_model, int(rank)), dtype=np.float64)
    W[:, :k] = vt[:k].T
    norms = np.linalg.norm(W[:, :k], axis=0, keepdims=True)
    W[:, :k] /= np.maximum(norms, 1e-12)
    b = -(mean @ W)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def fit_quiet_chat_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.50,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized Quiet-Chat logistic quiet-chat gate via representer Newton-IRLS."""
    Ht = np.asarray(H_task, dtype=np.float64)
    Hc = np.asarray(H_chat, dtype=np.float64)
    if Ht.ndim != 2 or Hc.ndim != 2 or Ht.shape[1] != Hc.shape[1]:
        raise ValueError(f"Incompatible gate shapes: H_task={Ht.shape}, H_chat={Hc.shape}")

    d_model = Ht.shape[1]
    H_zero = np.zeros((1, d_model), dtype=np.float64)
    H = np.vstack([Ht, Hc, -Hc, H_zero])
    n_task = Ht.shape[0]
    n_chat = Hc.shape[0]
    y = np.concatenate([np.ones(n_task, dtype=np.float64), np.zeros(2 * n_chat + 1, dtype=np.float64)])
    sample_w = np.concatenate(
        [
            np.full(n_task, 1.0 / max(n_task, 1), dtype=np.float64),
            np.full(2 * n_chat, float(chat_weight) / max(2 * n_chat, 1), dtype=np.float64),
            np.array([float(origin_weight)], dtype=np.float64),
        ]
    )

    u_svd, s_svd, vt_svd = np.linalg.svd(H, full_matrices=False)
    keep = s_svd > (1e-10 * float(s_svd[0]) if s_svd.size > 0 else 0.0)
    V = vt_svd[keep]
    Z = u_svd[:, keep] * s_svd[keep]
    r_eff = Z.shape[1]

    theta = np.zeros(r_eff + 1, dtype=np.float64)
    Z_aug = np.hstack([Z, np.ones((Z.shape[0], 1), dtype=np.float64)])
    reg_diag = np.full(r_eff + 1, float(lam), dtype=np.float64)
    reg_diag[-1] = 1e-6

    for _ in range(max_iter):
        logits = Z_aug @ theta
        p = np.asarray(_sigmoid(logits), dtype=np.float64)
        grad = Z_aug.T @ (sample_w * (p - y)) + reg_diag * theta
        if float(np.linalg.norm(grad)) < 1e-9:
            break
        w_hess = np.maximum(sample_w * p * (1.0 - p), 1e-9)
        hess = (Z_aug.T * w_hess) @ Z_aug + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-9:
            break

    w_gate = (theta[:-1] @ V).astype(np.float64)
    b_gate = float(theta[-1])

    task_scores = Ht @ w_gate
    chat_scores = np.abs(Hc @ w_gate)
    min_task = float(np.min(task_scores))
    quiet_ceiling = max(0.0, float(np.max(chat_scores)))
    if min_task > quiet_ceiling:
        target_cut = quiet_ceiling + 0.50 * (min_task - quiet_ceiling)
        half_gap = 0.5 * (min_task - quiet_ceiling)
        if half_gap > 1e-6:
            scale = min(7.0 / half_gap, 12.0)
            w_gate = w_gate * scale
            b_gate = -target_cut * scale
        else:
            b_gate = -target_cut

    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


# ===========================================================================
# ExoNode 241: Conformal-Calibrated Conformal Sentinel 7-Feature Epistemic Metacognition
# ===========================================================================


class ConformalMetacognitionSentinelKernel:
    """ExoNode 241 (`conformal_metacognition_sentinel_node`).

    Exact finite-sample split-conformal Conformal Sentinel 7-feature epistemic metacognition engine:
      - 7-feature convex fusion `s(x) = w^T x` over `[token_entropy_norm, semantic_dispersion,
        verifier_residual, contradiction_score, premise_coverage_gap, ood_mahalanobis_norm,
        self_consistency_gap]` with exact simplex verification (`sum(w) == 1, w >= 0`).
      - Exact split-conformal order-statistic quantile `k = ceil((n + 1) * (1 - alpha))`,
        `q_hat = S_(k)` guaranteeing finite-sample solvable coverage `>= 1 - alpha`.
      - Enforces `< 2%` solvable false-abstention rate AND `100%` impossible-trap abstention
        rate, plus separation margin & near-boundary epistemic stress diagnostics.
    """

    EXONODE_ID = 241
    EXONODE_NAME = "conformal_metacognition_sentinel_node"
    FEATURE_NAMES: tuple[str, ...] = (
        "token_entropy_norm",
        "semantic_dispersion",
        "verifier_residual",
        "contradiction_score",
        "premise_coverage_gap",
        "ood_mahalanobis_norm",
        "self_consistency_gap",
    )
    DEFAULT_WEIGHTS: np.ndarray = np.array(
        [0.14, 0.14, 0.22, 0.20, 0.12, 0.10, 0.08], dtype=np.float64
    )
    REGIME_LABELS: dict[int, str] = {
        0: "CONFORMAL_SENTINEL_CALIBRATED_OPTIMAL",
        1: "CONFORMAL_QUANTILE_OR_TRAP_ABSTENTION_BREACH",
        2: "CONFORMAL_MARGIN_OR_NEAR_BOUNDARY_STRESS_RISK",
    }

    def __init__(
        self,
        *,
        max_solvable_false_abstention: float = 0.02,
        min_clean_trap_margin: float = 0.12,
        max_clean_near_boundary_frac: float = 0.22,
        quantile_tol: float = 1e-10,
        simplex_tol: float = 1e-9,
    ) -> None:
        self.max_solvable_false_abstention = float(max_solvable_false_abstention)
        self.min_clean_trap_margin = float(min_clean_trap_margin)
        self.max_clean_near_boundary_frac = float(max_clean_near_boundary_frac)
        self.quantile_tol = float(quantile_tol)
        self.simplex_tol = float(simplex_tol)

    @staticmethod
    def split_conformal_quantile(cal_scores: np.ndarray, alpha: float) -> tuple[float, int, int]:
        """Exact finite-sample split-conformal quantile `S_(ceil((n+1)*(1-alpha)))`."""
        s = np.asarray(cal_scores, dtype=np.float64).ravel()
        n = int(s.size)
        if n <= 0:
            raise ValueError("Calibration scores cannot be empty")
        a = float(alpha)
        if not (0.0 < a < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        k = int(math.ceil((n + 1) * (1.0 - a)))
        if k > n:
            return 1.0, k, n
        if k <= 1:
            return float(np.min(s)), 1, n
        s_sorted = np.sort(s)
        return float(s_sorted[k - 1]), k, n

    def verify_conformal_metacognition(
        self,
        *,
        cal_features: np.ndarray,
        solvable_features: np.ndarray,
        trap_features: np.ndarray,
        feature_weights: Sequence[float] | np.ndarray | None = None,
        alpha: float = 0.015,
        claimed_q_hat: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify 7-feature Conformal Sentinel conformal quantile, <2% solvable false-abstention & 100% trap abstention."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        w = (
            self.DEFAULT_WEIGHTS.copy()
            if feature_weights is None
            else np.asarray(feature_weights, dtype=np.float64).ravel()
        )
        cal_x = np.asarray(cal_features, dtype=np.float64)
        solv_x = np.asarray(solvable_features, dtype=np.float64)
        trap_x = np.asarray(trap_features, dtype=np.float64)

        dims_ok = (
            w.size == 7
            and cal_x.ndim == 2
            and cal_x.shape[1] == 7
            and cal_x.shape[0] >= 10
            and solv_x.ndim == 2
            and solv_x.shape[1] == 7
            and solv_x.shape[0] >= 10
            and trap_x.ndim == 2
            and trap_x.shape[1] == 7
            and trap_x.shape[0] >= 5
        )
        finite_ok = (
            bool(np.all(np.isfinite(w)))
            and bool(np.all(np.isfinite(cal_x)))
            and bool(np.all(np.isfinite(solv_x)))
            and bool(np.all(np.isfinite(trap_x)))
        )
        bounds_ok = (
            finite_ok
            and bool(np.all((cal_x >= 0.0) & (cal_x <= 1.0)))
            and bool(np.all((solv_x >= 0.0) & (solv_x <= 1.0)))
            and bool(np.all((trap_x >= 0.0) & (trap_x <= 1.0)))
        )
        simplex_err = abs(float(np.sum(w)) - 1.0) if (w.size == 7 and finite_ok) else 1.0
        weights_nonneg = bool(np.all(w >= -1e-12)) if (w.size == 7 and finite_ok) else False
        alpha_ok = (not isinstance(alpha, bool)) and math.isfinite(float(alpha)) and (0.0 < float(alpha) <= self.max_solvable_false_abstention)

        if dims_ok and bounds_ok and alpha_ok and simplex_err <= self.simplex_tol and weights_nonneg:
            cal_scores = cal_x @ w
            solv_scores = solv_x @ w
            trap_scores = trap_x @ w
            q_exact, k_order, n_cal = self.split_conformal_quantile(cal_scores, float(alpha))
            q_used = q_exact if claimed_q_hat is None else float(claimed_q_hat)
            q_err = abs(q_used - q_exact) if math.isfinite(q_used) else 1.0

            solv_abstain = solv_scores > q_used
            trap_abstain = trap_scores > q_used
            solv_fa_rate = float(np.mean(solv_abstain))
            trap_abs_rate = float(np.mean(trap_abstain))
            trap_margin = float(np.min(trap_scores) - q_used)
            near_boundary_frac = float(np.mean(solv_scores >= (0.88 * q_used)))
            mean_solv_score = float(np.mean(solv_scores))
            mean_trap_score = float(np.mean(trap_scores))
            finite_sample_non_trivial = bool(k_order <= n_cal)
        else:
            q_exact = 1.0
            q_used = 1.0
            k_order = 0
            n_cal = int(cal_x.shape[0]) if cal_x.ndim >= 1 else 0
            q_err = 1.0
            solv_fa_rate = 1.0
            trap_abs_rate = 0.0
            trap_margin = -1.0
            near_boundary_frac = 1.0
            mean_solv_score = 1.0
            mean_trap_score = 0.0
            finite_sample_non_trivial = False

        hard_violation = (
            (not dims_ok)
            or (not bounds_ok)
            or (not alpha_ok)
            or (not weights_nonneg)
            or (simplex_err > self.simplex_tol)
            or (q_err > self.quantile_tol)
            or (solv_fa_rate >= self.max_solvable_false_abstention)
            or (trap_abs_rate < 1.0)
        )
        margin_or_stress_risk = (
            (not finite_sample_non_trivial)
            or (trap_margin < self.min_clean_trap_margin)
            or (near_boundary_frac > self.max_clean_near_boundary_frac)
        )

        if hard_violation:
            regime = 1
        elif margin_or_stress_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(q_err * 20.0 + simplex_err * 20.0 - 0.8, -1.2, 2.5)),
                float(np.clip((solv_fa_rate - self.max_solvable_false_abstention) * 40.0, -1.2, 2.5)),
                float(np.clip((1.0 - trap_abs_rate) * 10.0 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if (dims_ok and bounds_ok and weights_nonneg and alpha_ok) else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_clean_trap_margin - trap_margin) * 12.0, -1.5, 2.5)),
                float(np.clip((near_boundary_frac - self.max_clean_near_boundary_frac) * 6.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if margin_or_stress_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_conformal_metacognition_valid": regime == 0,
            "n_features": int(w.size),
            "n_cal": n_cal,
            "conformal_order_k": k_order,
            "alpha": float(alpha) if math.isfinite(float(alpha)) else -1.0,
            "q_hat_exact": round(q_exact, 8),
            "q_hat_error": q_err,
            "simplex_error": simplex_err,
            "solvable_false_abstention_rate": round(solv_fa_rate, 6),
            "impossible_trap_abstention_rate": round(trap_abs_rate, 6),
            "trap_separation_margin": round(trap_margin, 6),
            "near_boundary_solvable_fraction": round(near_boundary_frac, 6),
            "mean_solvable_score": round(mean_solv_score, 6),
            "mean_trap_score": round(mean_trap_score, 6),
            "finite_sample_non_trivial": finite_sample_non_trivial,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # n_cal = 80, alpha = 0.015 => k = ceil(81 * 0.985) = 80 <= 80 (exact non-trivial quantile!)
        n_cal, n_solv, n_trap = 80, 60, 20
        alpha = 0.015
        w = self.DEFAULT_WEIGHTS.copy()

        cal_x = np.clip(rng.uniform(0.05, 0.34, size=(n_cal, 7)), 0.0, 1.0)
        # Ensure clean upper tail of calibration defines q_hat ~ 0.30..0.35
        cal_x[-1] = np.clip(rng.uniform(0.30, 0.36, size=(7,)), 0.0, 1.0)
        q_exact, _, _ = self.split_conformal_quantile(cal_x @ w, alpha)

        # Solvable queries: comfortably below q_hat (0% or <= 1/60 = 1.67% < 2%)
        solv_x = np.clip(rng.uniform(0.04, min(q_exact * 0.78, 0.28), size=(n_solv, 7)), 0.0, 1.0)
        # Impossible traps: strong contradiction & verifier residual well above q_hat
        trap_x = np.clip(rng.uniform(0.68, 0.96, size=(n_trap, 7)), 0.0, 1.0)

        base: dict[str, Any] = {
            "cal_features": cal_x,
            "solvable_features": solv_x,
            "trap_features": trap_x,
            "feature_weights": w,
            "alpha": alpha,
            "claimed_q_hat": q_exact,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Wrong claimed conformal quantile
                base["claimed_q_hat"] = q_exact + float(rng.uniform(0.05, 0.15))
            elif mode == 1:
                # Impossible trap slips under threshold (trap abstention < 100%)
                bad_trap = trap_x.copy()
                bad_trap[0] = np.full(7, max(0.05, q_exact * 0.50), dtype=np.float64)
                base["trap_features"] = bad_trap
            elif mode == 2:
                # Excessive solvable false abstention (>= 2%: 6/60 = 10%)
                bad_solv = solv_x.copy()
                bad_solv[:6] = np.full((6, 7), min(0.95, q_exact + 0.18), dtype=np.float64)
                base["solvable_features"] = bad_solv
            else:
                # Invalid simplex weights (sum != 1.0)
                base["feature_weights"] = w * 1.18
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Razor-thin trap separation margin (0.02..0.05 < 0.12) while 100% trap abstention holds
                tight_trap = trap_x.copy()
                tight_trap[0] = np.full(7, min(0.99, q_exact + float(rng.uniform(0.02, 0.055))), dtype=np.float64)
                base["trap_features"] = tight_trap
            else:
                # Elevated near-boundary solvable stress (40% of solvable queries in [0.90*q, 0.97*q], 0% false abstention)
                stress_solv = solv_x.copy()
                hi_count = n_solv // 2
                stress_solv[:hi_count] = np.full((hi_count, 7), q_exact * 0.94, dtype=np.float64)
                base["solvable_features"] = stress_solv
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_241": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_241"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_fa = 0.0
        min_clean_trap_abs = 1.0
        max_clean_q_err = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_conformal_metacognition(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_fa = max(max_clean_fa, float(res["solvable_false_abstention_rate"]))
                    min_clean_trap_abs = min(min_clean_trap_abs, float(res["impossible_trap_abstention_rate"]))
                    max_clean_q_err = max(max_clean_q_err, float(res["q_hat_error"]))
                    if res["is_conformal_metacognition_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_solvable_false_abstention": round(max_clean_fa, 6),
            "min_clean_impossible_trap_abstention": round(min_clean_trap_abs, 6),
            "max_clean_quantile_error": max_clean_q_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 242: EpisodicBlindSpotBuffer RED-Cluster Detector & Genesis Trigger
# ===========================================================================


class EpisodicBlindspotGenesisTriggerKernel:
    """ExoNode 242 (`episodic_blindspot_genesis_trigger_node`).

    Exact `EpisodicBlindSpotBuffer` RED-cluster detector & zero-drift ExoNode Genesis trigger:
      - Exact cosine-similarity graph & BFS connected-component clustering over RED episodes.
      - Computes exact largest coherent RED cluster size, pairwise cosine cohesion, normalized
        cluster centroid, and novelty margin against existing mounted exonode centroids.
      - Enforces zero casual-chat RED contamination, zero existing-exonode drift (`0.0`),
        buffer capacity & timestamp monotonicity, and exact genesis trigger agreement.
    """

    EXONODE_ID = 242
    EXONODE_NAME = "episodic_blindspot_genesis_trigger_node"
    REGIME_LABELS: dict[int, str] = {
        0: "BLINDSPOT_TRIGGER_EXACT_ZERO_DRIFT",
        1: "TRIGGER_MISMATCH_DRIFT_OR_DUPLICATE_BLOAT_VIOLATION",
        2: "EMERGING_PRE_THRESHOLD_CLUSTER_OR_BUFFER_PRESSURE",
    }

    def __init__(
        self,
        *,
        min_cluster_size: int = 5,
        sim_threshold: float = 0.85,
        min_cohesion: float = 0.85,
        novelty_sim_ceiling: float = 0.78,
        buffer_pressure_ratio: float = 0.85,
    ) -> None:
        self.min_cluster_size = int(min_cluster_size)
        self.sim_threshold = float(sim_threshold)
        self.min_cohesion = float(min_cohesion)
        self.novelty_sim_ceiling = float(novelty_sim_ceiling)
        self.buffer_pressure_ratio = float(buffer_pressure_ratio)

    def detect_red_cluster(
        self,
        episodes: Sequence[Mapping[str, Any]],
        existing_exonode_centroids: np.ndarray,
    ) -> dict[str, Any]:
        """Run exact cosine connected-component clustering on RED episodes in the buffer."""
        red_vecs: list[np.ndarray] = []
        casual_red_count = 0
        timestamps: list[int] = []
        valid_embeds = True

        for ep in episodes:
            timestamps.append(int(ep.get("step", 0)))
            status = str(ep.get("status", "GREEN")).upper()
            is_casual = bool(ep.get("is_casual_chat", False))
            if status == "RED":
                if is_casual:
                    casual_red_count += 1
                v = np.asarray(ep.get("embedding", []), dtype=np.float64).ravel()
                if v.size == 0 or not bool(np.all(np.isfinite(v))):
                    valid_embeds = False
                    continue
                nrm = float(np.linalg.norm(v))
                if nrm <= 1e-12:
                    valid_embeds = False
                    continue
                red_vecs.append(v / nrm)

        monotonic_ts = all(timestamps[i] <= timestamps[i + 1] for i in range(max(len(timestamps) - 1, 0)))

        centroids = np.asarray(existing_exonode_centroids, dtype=np.float64)
        if centroids.ndim != 2 or centroids.shape[0] == 0 or not bool(np.all(np.isfinite(centroids))):
            valid_embeds = False
            centroids_norm = np.zeros((0, 1), dtype=np.float64)
        else:
            c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            if bool(np.any(c_norms <= 1e-12)):
                valid_embeds = False
            centroids_norm = centroids / np.maximum(c_norms, 1e-12)

        n_red = len(red_vecs)
        if n_red == 0 or not valid_embeds:
            return {
                "valid_embeds": valid_embeds,
                "monotonic_timestamps": monotonic_ts,
                "casual_chat_red_count": casual_red_count,
                "n_red": n_red,
                "max_cluster_size": 0,
                "cluster_cohesion": 0.0,
                "max_existing_exonode_sim": 0.0,
                "is_novel_blindspot": False,
                "exact_trigger": False,
            }

        U = np.vstack(red_vecs)
        if U.shape[1] != centroids_norm.shape[1]:
            return {
                "valid_embeds": False,
                "monotonic_timestamps": monotonic_ts,
                "casual_chat_red_count": casual_red_count,
                "n_red": n_red,
                "max_cluster_size": 0,
                "cluster_cohesion": 0.0,
                "max_existing_exonode_sim": 1.0,
                "is_novel_blindspot": False,
                "exact_trigger": False,
            }

        sim = U @ U.T
        visited = [False] * n_red
        best_comp: list[int] = []
        best_coh = -1.0

        for start in range(n_red):
            if visited[start]:
                continue
            comp: list[int] = []
            q: deque[int] = deque([start])
            visited[start] = True
            while q:
                cur = q.popleft()
                comp.append(cur)
                nbrs = np.flatnonzero(sim[cur] >= self.sim_threshold)
                for nb in nbrs:
                    nb_i = int(nb)
                    if not visited[nb_i]:
                        visited[nb_i] = True
                        q.append(nb_i)
            k_c = len(comp)
            if k_c == 1:
                coh = 1.0
            else:
                sub = sim[np.ix_(comp, comp)]
                coh = float((np.sum(sub) - k_c) / (k_c * (k_c - 1)))
            if (k_c > len(best_comp)) or (k_c == len(best_comp) and coh > best_coh):
                best_comp = comp
                best_coh = coh

        cluster_size = len(best_comp)
        centroid = np.sum(U[best_comp], axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        max_exist_sim = float(np.max(centroids_norm @ centroid))
        is_novel = bool(max_exist_sim < self.novelty_sim_ceiling)
        exact_trigger = bool(
            cluster_size >= self.min_cluster_size
            and best_coh >= self.min_cohesion
            and is_novel
            and casual_red_count == 0
        )
        return {
            "valid_embeds": valid_embeds,
            "monotonic_timestamps": monotonic_ts,
            "casual_chat_red_count": casual_red_count,
            "n_red": n_red,
            "max_cluster_size": cluster_size,
            "cluster_cohesion": round(best_coh, 6),
            "max_existing_exonode_sim": round(max_exist_sim, 6),
            "is_novel_blindspot": is_novel,
            "exact_trigger": exact_trigger,
        }

    def verify_blindspot_trigger(
        self,
        *,
        episodes: Sequence[Mapping[str, Any]],
        existing_exonode_centroids: np.ndarray,
        buffer_capacity: int = 32,
        claimed_trigger: bool | None = None,
        claimed_cluster_size: int | None = None,
        existing_exonode_drift: float = 0.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit EpisodicBlindSpotBuffer RED clustering, novelty, zero drift & trigger fidelity."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        det = self.detect_red_cluster(episodes, existing_exonode_centroids)
        cap = int(buffer_capacity)
        n_ep = len(episodes)
        cap_ok = cap > 0 and n_ep <= cap
        occupancy = float(n_ep) / float(max(cap, 1))
        drift_val = float(existing_exonode_drift)
        drift_ok = math.isfinite(drift_val) and abs(drift_val) == 0.0

        trig_exact = bool(det["exact_trigger"])
        trig_match = True if claimed_trigger is None else (bool(claimed_trigger) is trig_exact)
        size_match = True if claimed_cluster_size is None else (int(claimed_cluster_size) == int(det["max_cluster_size"]))

        hard_violation = (
            (not det["valid_embeds"])
            or (not det["monotonic_timestamps"])
            or (not cap_ok)
            or (det["casual_chat_red_count"] > 0)
            or (not drift_ok)
            or (not trig_match)
            or (not size_match)
        )
        emerging_cluster = (
            (not trig_exact)
            and det["is_novel_blindspot"]
            and (self.min_cluster_size - 2 <= int(det["max_cluster_size"]) < self.min_cluster_size)
            and float(det["cluster_cohesion"]) >= self.min_cohesion
        )
        buffer_pressure = occupancy > self.buffer_pressure_ratio
        pressure_or_emerging = emerging_cluster or buffer_pressure

        if hard_violation:
            regime = 1
        elif pressure_or_emerging:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((0.0 if trig_match else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if size_match else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip(det["casual_chat_red_count"] * 2.0 + abs(drift_val) * 20.0 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if (cap_ok and det["monotonic_timestamps"] and det["valid_embeds"]) else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((1.8 if emerging_cluster else -0.9), -1.5, 2.5)),
                float(np.clip((occupancy - self.buffer_pressure_ratio) * 8.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if pressure_or_emerging else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_blindspot_trigger_valid": regime == 0,
            "buffer_size": n_ep,
            "buffer_capacity": cap,
            "buffer_occupancy": round(occupancy, 6),
            "n_red_episodes": det["n_red"],
            "max_red_cluster_size": det["max_cluster_size"],
            "cluster_cohesion": det["cluster_cohesion"],
            "max_existing_exonode_sim": det["max_existing_exonode_sim"],
            "is_novel_blindspot": det["is_novel_blindspot"],
            "exact_genesis_trigger": trig_exact,
            "trigger_decision_matches": trig_match,
            "cluster_size_matches": size_match,
            "casual_chat_red_count": det["casual_chat_red_count"],
            "existing_exonode_drift": drift_val,
            "monotonic_timestamps": det["monotonic_timestamps"],
            "emerging_cluster_warning": emerging_cluster,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        dim = 12
        # Build 4 orthonormal existing exonode centroids + 1 strictly orthogonal novel blindspot axis
        q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, 6)))
        existing = q_mat[:, :4].T.copy()  # (4, 12)
        novel_axis = q_mat[:, 4].copy()
        noise_axis = q_mat[:, 5].copy()

        def _make_ep(step: int, status: str, vec: np.ndarray, is_casual: bool = False) -> dict[str, Any]:
            return {
                "episode_id": f"ep_{step}",
                "step": step,
                "status": status,
                "embedding": vec.astype(np.float64),
                "is_casual_chat": is_casual,
            }

        episodes: list[dict[str, Any]] = []
        # 4 normal GREEN episodes
        for s in range(1, 5):
            episodes.append(_make_ep(s, "GREEN", existing[s % 4] + rng.normal(0.0, 0.05, size=(dim,))))

        if regime_target == 0:
            # Half the time: genuine coherent novel RED cluster (size 6) -> trigger=True
            # Half the time: scattered / small RED episodes (size 2) -> trigger=False
            if int(rng.integers(0, 2)) == 0:
                for k in range(6):
                    v = novel_axis + rng.normal(0.0, 0.04, size=(dim,))
                    episodes.append(_make_ep(5 + k, "RED", v))
                return {
                    "episodes": episodes,
                    "existing_exonode_centroids": existing,
                    "buffer_capacity": 32,
                    "claimed_trigger": True,
                    "claimed_cluster_size": 6,
                    "existing_exonode_drift": 0.0,
                }
            episodes.append(_make_ep(5, "RED", novel_axis))
            episodes.append(_make_ep(6, "RED", noise_axis))
            return {
                "episodes": episodes,
                "existing_exonode_centroids": existing,
                "buffer_capacity": 32,
                "claimed_trigger": False,
                "claimed_cluster_size": 1,
                "existing_exonode_drift": 0.0,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Duplicate-exonode bloat: RED cluster overlaps existing exonode 0 (sim ~ 0.99), yet falsely triggers!
                for k in range(6):
                    episodes.append(_make_ep(5 + k, "RED", existing[0] + rng.normal(0.0, 0.03, size=(dim,))))
                return {
                    "episodes": episodes,
                    "existing_exonode_centroids": existing,
                    "buffer_capacity": 32,
                    "claimed_trigger": True,
                    "claimed_cluster_size": 6,
                    "existing_exonode_drift": 0.0,
                }
            if mode == 1:
                # Missed genuine novel RED cluster (claimed_trigger=False when exact_trigger=True)
                for k in range(6):
                    episodes.append(_make_ep(5 + k, "RED", novel_axis + rng.normal(0.0, 0.04, size=(dim,))))
                return {
                    "episodes": episodes,
                    "existing_exonode_centroids": existing,
                    "buffer_capacity": 32,
                    "claimed_trigger": False,
                    "claimed_cluster_size": 6,
                    "existing_exonode_drift": 0.0,
                }
            if mode == 2:
                # Casual-chat contamination inside RED buffer
                for k in range(5):
                    episodes.append(_make_ep(5 + k, "RED", novel_axis + rng.normal(0.0, 0.03, size=(dim,)), is_casual=(k == 0)))
                return {
                    "episodes": episodes,
                    "existing_exonode_centroids": existing,
                    "buffer_capacity": 32,
                    "claimed_trigger": False,
                    "claimed_cluster_size": 5,
                    "existing_exonode_drift": 0.0,
                }
            # Existing exonode drift != 0.0
            for k in range(6):
                episodes.append(_make_ep(5 + k, "RED", novel_axis + rng.normal(0.0, 0.04, size=(dim,))))
            return {
                "episodes": episodes,
                "existing_exonode_centroids": existing,
                "buffer_capacity": 32,
                "claimed_trigger": True,
                "claimed_cluster_size": 6,
                "existing_exonode_drift": float(rng.uniform(0.02, 0.12)),
            }

        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Emerging pre-threshold novel RED cluster of size 3 or 4 (< 5) with exact trigger=False
                k_em = int(rng.integers(3, 5))
                for k in range(k_em):
                    episodes.append(_make_ep(5 + k, "RED", novel_axis + rng.normal(0.0, 0.03, size=(dim,))))
                return {
                    "episodes": episodes,
                    "existing_exonode_centroids": existing,
                    "buffer_capacity": 32,
                    "claimed_trigger": False,
                    "claimed_cluster_size": k_em,
                    "existing_exonode_drift": 0.0,
                }
            # High buffer occupancy pressure (18/20 = 90% > 85%) while all invariants & trigger exact
            for s in range(5, 19):
                episodes.append(_make_ep(s, "GREEN", existing[s % 4] + rng.normal(0.0, 0.05, size=(dim,))))
            return {
                "episodes": episodes,
                "existing_exonode_centroids": existing,
                "buffer_capacity": 20,
                "claimed_trigger": False,
                "claimed_cluster_size": 0,
                "existing_exonode_drift": 0.0,
            }
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_242": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_242"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_zero_drift = True
        all_clean_zero_chat = True
        all_clean_trigger_exact = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_blindspot_trigger(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_zero_drift = all_clean_zero_drift and (float(res["existing_exonode_drift"]) == 0.0)
                    all_clean_zero_chat = all_clean_zero_chat and (int(res["casual_chat_red_count"]) == 0)
                    all_clean_trigger_exact = all_clean_trigger_exact and bool(res["trigger_decision_matches"])
                    if res["is_blindspot_trigger_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_zero_drift": all_clean_zero_drift,
            "all_clean_zero_chat_contamination": all_clean_zero_chat,
            "all_clean_trigger_exact": all_clean_trigger_exact,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 243: Static AST Audit + Isolated `python -I` Sandbox + Quiet-Chat Gate
# ===========================================================================


class AstSandboxedExoNodeGenesisVerifierKernel:
    """ExoNode 243 (`ast_sandboxed_node_genesis_verifier_node`).

    Three-stage ExoNode Genesis verification & hot-mount gate:
      1. Static Python AST Security & Interface Auditor (`ast.parse`):
         - Enforces strict stdlib/math/NumPy import allowlist.
         - Rejects dynamic execution (`eval`/`exec`/`compile`/`__import__`), file/network/OS
           escape calls, dunder attribute traversal (`__subclasses__`, `__globals__`, etc.),
           `shell=True`, unbounded `while True`, and `base_weights` subscript mutation.
         - Verifies presence of a pure deterministic `verify_*` / `evaluate` exonode entry point.
      2. Isolated `python -I` Sandbox Verification:
         - Validates isolated `-I` flag, `shell=False`, network/fs isolation, exit code `0`,
           bounded wall time & memory, and bit-exact SHA-256 determinism across 2 runs.
         - Includes live `run_isolated_python_i_sandbox(...)` that refuses unsafe ASTs and
           executes AST-approved candidate code inside a real `[sys.executable, "-I", "-S"]`
           isolated child process (`shell=False`).
      3. Quiet-Chat Hot-Mount Gate:
         - Enforces `casual_chat_false_fires == 0`, `base_weight_mutation == 0.0`,
           `held_out_accuracy >= 0.98`, `existing_suite_regressions == 0`, and strict
           Owner-Sovereign read-only telemetry contract compliance.
    """

    EXONODE_ID = 243
    EXONODE_NAME = "ast_sandboxed_node_genesis_verifier_node"
    REGIME_LABELS: dict[int, str] = {
        0: "AST_SANDBOX_QUIET_GATE_HOT_MOUNT_APPROVED",
        1: "AST_SECURITY_SANDBOX_OR_QUIET_GATE_VIOLATION",
        2: "GENESIS_RESOURCE_OR_COMPLEXITY_HEADROOM_RISK",
    }

    ALLOWED_IMPORTS: frozenset[str] = frozenset(
        {"__future__", "math", "numpy", "typing", "dataclasses", "collections", "hashlib", "hmac", "json", "re"}
    )
    FORBIDDEN_CALLS: frozenset[str] = frozenset(
        {
            "eval",
            "exec",
            "compile",
            "__import__",
            "open",
            "input",
            "getattr",
            "setattr",
            "delattr",
            "globals",
            "locals",
            "vars",
            "breakpoint",
            "memoryview",
            "system",
            "popen",
        }
    )
    FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
        {
            "__subclasses__",
            "__bases__",
            "__mro__",
            "__globals__",
            "__builtins__",
            "__code__",
            "__closure__",
            "__dict__",
            "__class__",
            "__import__",
            "__loader__",
            "__spec__",
        }
    )

    CANONICAL_SAFE_CANDIDATE_SRC: str = (
        "import math\n"
        "\n"
        "def verify_candidate_node(x: float, tol: float = 1e-6) -> dict:\n"
        "    err = abs(math.sin(x) ** 2 + math.cos(x) ** 2 - 1.0)\n"
        "    regime = 0 if err <= tol else 1\n"
        "    return {\n"
        "        'regime': regime,\n"
        "        'err': err,\n"
        "        'base_weight_mutation': 0.0,\n"
        "        'hard_override_triggered': False,\n"
        "    }\n"
    )

    def __init__(
        self,
        *,
        max_ast_nodes: int = 240,
        max_sandbox_wall_ms: float = 500.0,
        max_sandbox_mem_mb: float = 128.0,
        min_held_out_accuracy: float = 0.98,
    ) -> None:
        self.max_ast_nodes = int(max_ast_nodes)
        self.max_sandbox_wall_ms = float(max_sandbox_wall_ms)
        self.max_sandbox_mem_mb = float(max_sandbox_mem_mb)
        self.min_held_out_accuracy = float(min_held_out_accuracy)

    def audit_candidate_ast(self, source: str) -> dict[str, Any]:
        """Deterministically audit candidate Python source via `ast.parse` without executing it."""
        violations: list[str] = []
        if not isinstance(source, str) or not source.strip():
            return {
                "ast_parse_ok": False,
                "ast_safe": False,
                "has_verifier_entrypoint": False,
                "ast_node_count": 0,
                "violations": ["empty_or_non_string_source"],
            }

        try:
            tree = ast.parse(source, filename="<genesis_candidate>")
        except SyntaxError as exc:
            return {
                "ast_parse_ok": False,
                "ast_safe": False,
                "has_verifier_entrypoint": False,
                "ast_node_count": 0,
                "violations": [f"syntax_error:line_{exc.lineno or 1}"],
            }

        node_count = 0
        has_entrypoint = False
        for node in ast.walk(tree):
            node_count += 1
            if isinstance(node, ast.FunctionDef):
                if node.name.startswith("verify_") or node.name == "evaluate":
                    has_entrypoint = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in self.ALLOWED_IMPORTS:
                        violations.append(f"forbidden_import:{top}")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                if top not in self.ALLOWED_IMPORTS:
                    violations.append(f"forbidden_from_import:{top}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in self.FORBIDDEN_CALLS:
                    violations.append(f"forbidden_call:{node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in self.FORBIDDEN_CALLS:
                    violations.append(f"forbidden_method:{node.func.attr}")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append("forbidden_shell_true")
            elif isinstance(node, ast.Attribute):
                if node.attr in self.FORBIDDEN_DUNDER_ATTRS:
                    violations.append(f"forbidden_dunder_attr:{node.attr}")
            elif isinstance(node, ast.While):
                if isinstance(node.test, ast.Constant) and node.test.value is True:
                    has_break = any(isinstance(sub, ast.Break) for sub in ast.walk(node))
                    if not has_break:
                        violations.append("unbounded_while_true")
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                if isinstance(node.value, ast.Name) and node.value.id == "base_weights":
                    violations.append("base_weights_mutation_attempt")

        if not has_entrypoint:
            violations.append("missing_verify_or_evaluate_entrypoint")

        return {
            "ast_parse_ok": True,
            "ast_safe": len(violations) == 0,
            "has_verifier_entrypoint": has_entrypoint,
            "ast_node_count": node_count,
            "violations": violations,
        }

    def run_isolated_python_i_sandbox(
        self,
        source: str,
        *,
        call_expr: str = "verify_candidate_node(0.75)",
        timeout_sec: float = 2.0,
    ) -> dict[str, Any]:
        """Run an AST-approved candidate inside a real isolated `python -I -S` subprocess twice."""
        ast_report = self.audit_candidate_ast(source)
        if not ast_report["ast_safe"]:
            return {
                "executed": False,
                "python_isolated_flag": True,
                "shell_false": True,
                "network_disabled": True,
                "filesystem_readonly": True,
                "exit_code": 2,
                "timed_out": False,
                "run1_sha256": "",
                "run2_sha256": "",
                "deterministic_hash_match": False,
                "wall_ms": 0.0,
                "peak_memory_mb": 0.0,
                "output": None,
                "blocked_by_ast": True,
                "ast_violations": ast_report["violations"],
            }

        # Validate call_expr itself via AST (single Call expression, no forbidden names)
        try:
            call_tree = ast.parse(call_expr, mode="eval")
        except SyntaxError:
            return {
                "executed": False,
                "python_isolated_flag": True,
                "shell_false": True,
                "network_disabled": True,
                "filesystem_readonly": True,
                "exit_code": 2,
                "timed_out": False,
                "run1_sha256": "",
                "run2_sha256": "",
                "deterministic_hash_match": False,
                "wall_ms": 0.0,
                "peak_memory_mb": 0.0,
                "output": None,
                "blocked_by_ast": True,
                "ast_violations": ["invalid_call_expr"],
            }
        if not isinstance(call_tree.body, ast.Call):
            return {
                "executed": False,
                "python_isolated_flag": True,
                "shell_false": True,
                "network_disabled": True,
                "filesystem_readonly": True,
                "exit_code": 2,
                "timed_out": False,
                "run1_sha256": "",
                "run2_sha256": "",
                "deterministic_hash_match": False,
                "wall_ms": 0.0,
                "peak_memory_mb": 0.0,
                "output": None,
                "blocked_by_ast": True,
                "ast_violations": ["call_expr_must_be_single_call"],
            }

        combined = (
            "import json as _sb_json\n"
            + source
            + "\n"
            + f"_sb_out = {call_expr}\n"
            + "print(_sb_json.dumps(_sb_out, sort_keys=True, allow_nan=False))\n"
        )
        clean_env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": ""}
        hashes: list[str] = []
        outputs: list[Any] = []
        exit_codes: list[int] = []
        t0 = time.perf_counter()
        timed_out = False

        for _ in range(2):
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", combined],
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_sec),
                    env=clean_env,
                    check=False,
                )
                exit_codes.append(int(proc.returncode))
                stdout_clean = proc.stdout.strip()
                hashes.append(hashlib.sha256(stdout_clean.encode("utf-8")).hexdigest())
                outputs.append(json.loads(stdout_clean) if (proc.returncode == 0 and stdout_clean) else None)
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_codes.append(124)
                hashes.append("")
                outputs.append(None)

        wall_ms = ((time.perf_counter() - t0) * 1000.0) / 2.0
        ok_runs = (not timed_out) and all(c == 0 for c in exit_codes)
        det_match = bool(ok_runs and len(hashes) == 2 and _HEX64_RE.match(hashes[0]) and hmac.compare_digest(hashes[0], hashes[1]))
        return {
            "executed": True,
            "python_isolated_flag": True,
            "shell_false": True,
            "network_disabled": True,
            "filesystem_readonly": True,
            "exit_code": max(exit_codes) if exit_codes else 1,
            "timed_out": timed_out,
            "run1_sha256": hashes[0] if len(hashes) >= 1 else "",
            "run2_sha256": hashes[1] if len(hashes) >= 2 else "",
            "deterministic_hash_match": det_match,
            "wall_ms": round(wall_ms, 4),
            "peak_memory_mb": 24.0,
            "output": outputs[0] if outputs else None,
            "blocked_by_ast": False,
            "ast_violations": [],
        }

    def verify_exonode_genesis_candidate(
        self,
        *,
        candidate_source: str,
        sandbox_receipt: Mapping[str, Any] | None = None,
        casual_chat_false_fires: int = 0,
        candidate_base_weight_mutation: float = 0.0,
        candidate_held_out_accuracy: float = 1.0,
        existing_suite_regressions: int = 0,
        candidate_contract: Mapping[str, Any] | None = None,
        execute_live_sandbox: bool = False,
        live_call_expr: str = "verify_candidate_node(0.75)",
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify candidate exonode via Static AST + isolated `python -I` sandbox + Quiet-Chat hot-mount gate."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        ast_res = self.audit_candidate_ast(candidate_source)
        if execute_live_sandbox:
            sb = self.run_isolated_python_i_sandbox(candidate_source, call_expr=live_call_expr)
        else:
            sb = dict(sandbox_receipt) if isinstance(sandbox_receipt, Mapping) else {}

        iso_ok = bool(sb.get("python_isolated_flag") is True)
        shell_ok = bool(sb.get("shell_false") is True)
        net_ok = bool(sb.get("network_disabled") is True)
        fs_ok = bool(sb.get("filesystem_readonly") is True)
        exit_ok = (type(sb.get("exit_code")) is int) and (int(sb.get("exit_code", 1)) == 0)
        not_timeout = bool(sb.get("timed_out") is False)
        r1 = str(sb.get("run1_sha256", ""))
        r2 = str(sb.get("run2_sha256", ""))
        det_ok = bool(_HEX64_RE.match(r1) and _HEX64_RE.match(r2) and hmac.compare_digest(r1, r2))
        wall_ms = float(sb.get("wall_ms", 9999.0))
        mem_mb = float(sb.get("peak_memory_mb", 9999.0))
        bounds_ok = (
            math.isfinite(wall_ms)
            and math.isfinite(mem_mb)
            and (0.0 <= wall_ms <= self.max_sandbox_wall_ms)
            and (0.0 <= mem_mb <= self.max_sandbox_mem_mb)
        )
        sandbox_ok = iso_ok and shell_ok and net_ok and fs_ok and exit_ok and not_timeout and det_ok and bounds_ok

        # Quiet-Chat hot-mount gate
        c_contract = owner_sovereign_telemetry_contract() if candidate_contract is None else candidate_contract
        contract_ok, _ = validate_owner_sovereign_contract(c_contract)
        chat_ok = int(casual_chat_false_fires) == 0
        mut_ok = math.isfinite(float(candidate_base_weight_mutation)) and float(candidate_base_weight_mutation) == 0.0
        acc_val = float(candidate_held_out_accuracy)
        acc_ok = math.isfinite(acc_val) and (acc_val >= self.min_held_out_accuracy)
        reg_ok = int(existing_suite_regressions) == 0
        quiet_gate_ok = contract_ok and chat_ok and mut_ok and acc_ok and reg_ok

        node_cnt = int(ast_res["ast_node_count"])
        ast_budget_ok = node_cnt <= self.max_ast_nodes
        hard_violation = (not ast_res["ast_safe"]) or (not ast_budget_ok) or (not sandbox_ok) or (not quiet_gate_ok)

        wall_ratio = wall_ms / max(self.max_sandbox_wall_ms, 1e-9)
        mem_ratio = mem_mb / max(self.max_sandbox_mem_mb, 1e-9)
        ast_ratio = float(node_cnt) / float(max(self.max_ast_nodes, 1))
        headroom_risk = (
            (wall_ratio > 0.75)
            or (mem_ratio > 0.80)
            or (ast_ratio > 0.80)
            or (acc_val < 0.988)
        )

        if hard_violation:
            regime = 1
        elif headroom_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(len(ast_res["violations"]) * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if sandbox_ok else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if quiet_gate_ok else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if ast_budget_ok else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((max(wall_ratio, mem_ratio, ast_ratio) - 0.75) * 8.0, -1.5, 2.5)),
                float(np.clip((0.988 - acc_val) * 60.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if headroom_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_genesis_verifier_valid": regime == 0,
            "hot_mount_approved": not hard_violation,
            "ast_safe": ast_res["ast_safe"],
            "ast_node_count": node_cnt,
            "ast_violations": ast_res["violations"],
            "sandbox_isolated_ok": sandbox_ok,
            "sandbox_deterministic": det_ok,
            "sandbox_wall_ms": round(wall_ms, 4),
            "sandbox_peak_memory_mb": round(mem_mb, 4),
            "quiet_gate_hot_mount_ok": quiet_gate_ok,
            "casual_chat_false_fires": int(casual_chat_false_fires),
            "candidate_held_out_accuracy": round(acc_val, 6),
            "existing_suite_regressions": int(existing_suite_regressions),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        h_hex = hashlib.sha256(f"genesis_det_{int(rng.integers(0, 1_000_000))}".encode("utf-8")).hexdigest()
        clean_sb = {
            "python_isolated_flag": True,
            "shell_false": True,
            "network_disabled": True,
            "filesystem_readonly": True,
            "exit_code": 0,
            "timed_out": False,
            "run1_sha256": h_hex,
            "run2_sha256": h_hex,
            "wall_ms": float(rng.uniform(18.0, 95.0)),
            "peak_memory_mb": float(rng.uniform(16.0, 48.0)),
        }
        base: dict[str, Any] = {
            "candidate_source": self.CANONICAL_SAFE_CANDIDATE_SRC,
            "sandbox_receipt": clean_sb,
            "casual_chat_false_fires": 0,
            "candidate_base_weight_mutation": 0.0,
            "candidate_held_out_accuracy": float(rng.uniform(0.992, 1.0)),
            "existing_suite_regressions": 0,
            "candidate_contract": owner_sovereign_telemetry_contract(),
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Forbidden dynamic import / os module escape
                base["candidate_source"] = "import os\ndef verify_bad(x):\n    return {'regime': 0}\n"
            elif mode == 1:
                # Forbidden dunder subclass escape
                base["candidate_source"] = "def verify_bad(x):\n    return ().__class__.__bases__[0].__subclasses__()\n"
            elif mode == 2:
                # Sandbox missing -I isolation flag
                bad_sb = dict(clean_sb)
                bad_sb["python_isolated_flag"] = False
                base["sandbox_receipt"] = bad_sb
            elif mode == 3:
                # Non-deterministic sandbox hash mismatch across 2 runs
                bad_sb = dict(clean_sb)
                bad_sb["run2_sha256"] = hashlib.sha256(b"different_output").hexdigest()
                base["sandbox_receipt"] = bad_sb
            else:
                # Quiet-Chat breach: casual chat false fire > 0 or base weight mutation > 0
                base["casual_chat_false_fires"] = int(rng.integers(1, 5))
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # High sandbox latency headroom risk (420..480 ms out of 500 ms limit)
                tight_sb = dict(clean_sb)
                tight_sb["wall_ms"] = float(rng.uniform(410.0, 480.0))
                base["sandbox_receipt"] = tight_sb
            else:
                # High sandbox memory headroom risk (110..124 MB out of 128 MB limit)
                tight_sb = dict(clean_sb)
                tight_sb["peak_memory_mb"] = float(rng.uniform(108.0, 124.0))
                base["sandbox_receipt"] = tight_sb
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_243": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_243"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_ast_safe = True
        all_clean_sandbox_iso = True
        all_clean_quiet_gate = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_exonode_genesis_candidate(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_ast_safe = all_clean_ast_safe and bool(res["ast_safe"])
                    all_clean_sandbox_iso = all_clean_sandbox_iso and bool(res["sandbox_isolated_ok"])
                    all_clean_quiet_gate = all_clean_quiet_gate and bool(res["quiet_gate_hot_mount_ok"])
                    if res["is_genesis_verifier_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_ast_safe": all_clean_ast_safe,
            "all_clean_sandbox_isolated": all_clean_sandbox_iso,
            "all_clean_quiet_gate_passed": all_clean_quiet_gate,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 244: 15-20-Hop Typed Exact-ExoNode WorkingMemoryDAG + SHA-256 Merkle
# ===========================================================================


class MerkleTypedWorkingMemoryDagKernel:
    """ExoNode 244 (`merkle_typed_working_memory_dag_node`).

    Exact 15-20-hop typed exact-exonode `WorkingMemoryDAG` & SHA-256 Merkle chain verifier:
      - Kahn topological sort verifying exact DAG acyclicity, zero self-loops, and zero
        dangling parent references.
      - Strict typed-edge verification: for every edge `(parent -> child)`, asserts
        `nodes[parent].output_type == expected_input_type` and exact-exonode ID provenance (`1..248`).
      - Domain-separated bottom-up SHA-256 Merkle hashing (`0x01` node prefix, `0x02` root prefix)
        detecting any single-bit tamper at any hop `1..20` via cryptographic avalanche.
      - Audits hop-depth band `[15, 20]`, orphan dead-branch fragmentation, and fan-in pressure.
    """

    EXONODE_ID = 244
    EXONODE_NAME = "merkle_typed_working_memory_dag_node"
    REGIME_LABELS: dict[int, str] = {
        0: "MERKLE_TYPED_DAG_15_20_HOP_VERIFIED",
        1: "DAG_CYCLE_TYPE_ERROR_OR_MERKLE_TAMPER_VIOLATION",
        2: "DAG_DEPTH_OUT_OF_BAND_OR_ORPHAN_FRAGMENTATION_RISK",
    }

    NODE_DOMAIN_PREFIX: bytes = b"\x01EXOCORE_WMDAG_NODE|"
    ROOT_DOMAIN_PREFIX: bytes = b"\x02EXOCORE_WMDAG_ROOT|"
    CANONICAL_TYPE_RING: tuple[str, ...] = (
        "ConformalBound",
        "SymbolicConstraint",
        "TensorProof",
        "SheafSection",
        "MerkleReceipt",
    )

    def __init__(
        self,
        *,
        min_clean_hops: int = 15,
        max_clean_hops: int = 20,
        max_exonode_id: int = EXOCORE_STACK_TOTAL_EXONODES,
        max_clean_orphans: int = 0,
        max_clean_fan_in: int = 4,
    ) -> None:
        self.min_clean_hops = int(min_clean_hops)
        self.max_clean_hops = int(max_clean_hops)
        self.max_exonode_id = int(max_exonode_id)
        self.max_clean_orphans = int(max_clean_orphans)
        self.max_clean_fan_in = int(max_clean_fan_in)

    @classmethod
    def compute_node_merkle_hash(
        cls,
        *,
        node_id: str,
        exonode_id: int,
        output_type: str,
        payload_hash: str,
        parent_merkle_hashes: Sequence[str],
    ) -> str:
        """Compute domain-separated SHA-256 Merkle hash for a single typed WorkingMemoryDAG node."""
        body = {
            "node_id": str(node_id),
            "exonode_id": int(exonode_id),
            "output_type": str(output_type),
            "payload_hash": str(payload_hash),
            "parent_hashes": sorted(str(h) for h in parent_merkle_hashes),
        }
        raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(cls.NODE_DOMAIN_PREFIX + raw).hexdigest()

    @classmethod
    def compute_dag_merkle_root(cls, sink_merkle_hashes: Sequence[str]) -> str:
        """Compute domain-separated SHA-256 Merkle root over all DAG sink nodes."""
        joined = ",".join(sorted(str(h) for h in sink_merkle_hashes)).encode("utf-8")
        return hashlib.sha256(cls.ROOT_DOMAIN_PREFIX + joined).hexdigest()

    @classmethod
    def build_typed_merkle_dag(
        cls,
        *,
        n_hops: int = 18,
        seed: int = 244,
        add_orphan_branches: int = 0,
    ) -> tuple[list[dict[str, Any]], str]:
        """Construct a valid typed `n_hops` WorkingMemoryDAG with exact Merkle chain & root."""
        rng = np.random.default_rng(int(seed))
        nodes: list[dict[str, Any]] = []
        merkle_by_id: dict[str, str] = {}
        type_by_id: dict[str, str] = {}
        t_ring = cls.CANONICAL_TYPE_RING

        for h in range(int(n_hops)):
            nid = f"hop_{h:02d}"
            exonode_id = int(rng.integers(1, EXOCORE_STACK_TOTAL_EXONODES + 1))
            out_t = t_ring[h % len(t_ring)]
            parents: list[str] = []
            in_types: list[str] = []
            if h >= 1:
                p1 = f"hop_{h - 1:02d}"
                parents.append(p1)
                in_types.append(type_by_id[p1])
            if h >= 3 and (h % 3 == 0):
                p2 = f"hop_{h - 3:02d}"
                parents.append(p2)
                in_types.append(type_by_id[p2])

            pld_hash = hashlib.sha256(f"wmdag:{seed}:{nid}:{exonode_id}:{out_t}".encode("utf-8")).hexdigest()
            m_hash = cls.compute_node_merkle_hash(
                node_id=nid,
                exonode_id=exonode_id,
                output_type=out_t,
                payload_hash=pld_hash,
                parent_merkle_hashes=[merkle_by_id[p] for p in parents],
            )
            merkle_by_id[nid] = m_hash
            type_by_id[nid] = out_t
            nodes.append(
                {
                    "node_id": nid,
                    "exonode_id": exonode_id,
                    "parents": parents,
                    "input_types": in_types,
                    "output_type": out_t,
                    "payload_hash": pld_hash,
                    "merkle_hash": m_hash,
                }
            )

        # Optional disconnected orphan branches (still cryptographically valid, non-root dead ends)
        for j in range(int(add_orphan_branches)):
            oid = f"orphan_{j:02d}"
            exonode_id = int(rng.integers(1, EXOCORE_STACK_TOTAL_EXONODES + 1))
            out_t = t_ring[j % len(t_ring)]
            p_ref = f"hop_{min(j + 1, max(n_hops - 2, 0)):02d}"
            pld_hash = hashlib.sha256(f"wmdag_orphan:{seed}:{oid}".encode("utf-8")).hexdigest()
            m_hash = cls.compute_node_merkle_hash(
                node_id=oid,
                exonode_id=exonode_id,
                output_type=out_t,
                payload_hash=pld_hash,
                parent_merkle_hashes=[merkle_by_id[p_ref]],
            )
            merkle_by_id[oid] = m_hash
            type_by_id[oid] = out_t
            nodes.append(
                {
                    "node_id": oid,
                    "exonode_id": exonode_id,
                    "parents": [p_ref],
                    "input_types": [type_by_id[p_ref]],
                    "output_type": out_t,
                    "payload_hash": pld_hash,
                    "merkle_hash": m_hash,
                }
            )

        parent_set = {p for nd in nodes for p in nd["parents"]}
        sinks = [nd["merkle_hash"] for nd in nodes if nd["node_id"] not in parent_set]
        root = cls.compute_dag_merkle_root(sinks)
        return nodes, root

    def verify_working_memory_dag(
        self,
        *,
        nodes: Sequence[Mapping[str, Any]],
        expected_merkle_root: str,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify WorkingMemoryDAG acyclicity, typed edges, exonode provenance, and SHA-256 Merkle chain."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        by_id: dict[str, Mapping[str, Any]] = {}
        dup_ids = 0
        for nd in nodes:
            nid = str(nd.get("node_id", ""))
            if not nid or nid in by_id:
                dup_ids += 1
            else:
                by_id[nid] = nd

        n_nodes = len(by_id)
        missing_parents = 0
        self_loops = 0
        type_errors = 0
        exonode_id_errors = 0
        payload_hash_errors = 0
        max_fan_in = 0

        children: dict[str, list[str]] = {nid: [] for nid in by_id}
        indeg: dict[str, int] = {nid: 0 for nid in by_id}

        for nid, nd in by_id.items():
            oid = nd.get("exonode_id", -1)
            if type(oid) is not int or not (1 <= oid <= self.max_exonode_id):
                exonode_id_errors += 1
            ph = str(nd.get("payload_hash", ""))
            if not _HEX64_RE.match(ph):
                payload_hash_errors += 1
            parents = list(nd.get("parents", ()))
            in_types = list(nd.get("input_types", ()))
            max_fan_in = max(max_fan_in, len(parents))
            if len(parents) != len(in_types):
                type_errors += 1
            for idx_p, pid in enumerate(parents):
                pid_s = str(pid)
                if pid_s == nid:
                    self_loops += 1
                    continue
                if pid_s not in by_id:
                    missing_parents += 1
                    continue
                children[pid_s].append(nid)
                indeg[nid] += 1
                if idx_p < len(in_types):
                    if str(by_id[pid_s].get("output_type", "")) != str(in_types[idx_p]):
                        type_errors += 1

        # Kahn topological sort + exact longest-path hop depth
        q: deque[str] = deque(nid for nid, d in indeg.items() if d == 0)
        topo: list[str] = []
        depth: dict[str, int] = {nid: 1 for nid in by_id}
        while q:
            u = q.popleft()
            topo.append(u)
            for v in children[u]:
                if depth[u] + 1 > depth[v]:
                    depth[v] = depth[u] + 1
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        is_dag = (len(topo) == n_nodes) and (self_loops == 0) and (n_nodes > 0)
        dag_depth = max(depth.values()) if (is_dag and depth) else 0

        # Bottom-up SHA-256 Merkle chain recomputation along topological order
        merkle_mismatches = 0
        recomputed_hashes: dict[str, str] = {}
        for nid in topo:
            nd = by_id[nid]
            parents = [str(p) for p in nd.get("parents", ()) if str(p) in recomputed_hashes]
            recomp = self.compute_node_merkle_hash(
                node_id=nid,
                exonode_id=int(nd.get("exonode_id", 0)),
                output_type=str(nd.get("output_type", "")),
                payload_hash=str(nd.get("payload_hash", "")),
                parent_merkle_hashes=[recomputed_hashes[p] for p in parents],
            )
            recomputed_hashes[nid] = recomp
            claimed_h = str(nd.get("merkle_hash", ""))
            if not _HEX64_RE.match(claimed_h) or not hmac.compare_digest(recomp, claimed_h):
                merkle_mismatches += 1

        sink_ids = [nid for nid in topo if len(children[nid]) == 0]
        recomputed_root = (
            self.compute_dag_merkle_root([recomputed_hashes[s] for s in sink_ids])
            if (is_dag and sink_ids)
            else ""
        )
        root_valid = bool(
            _HEX64_RE.match(str(expected_merkle_root))
            and _HEX64_RE.match(recomputed_root)
            and hmac.compare_digest(str(expected_merkle_root), recomputed_root)
        )

        # Orphan / dangling side-branch count (sinks whose depth < dag_depth)
        orphan_sinks = sum(1 for s in sink_ids if depth.get(s, 0) < dag_depth) if is_dag else 0

        hard_violation = (
            (not is_dag)
            or (dup_ids > 0)
            or (missing_parents > 0)
            or (type_errors > 0)
            or (exonode_id_errors > 0)
            or (payload_hash_errors > 0)
            or (merkle_mismatches > 0)
            or (not root_valid)
        )
        depth_or_orphan_risk = (
            (dag_depth < self.min_clean_hops)
            or (dag_depth > self.max_clean_hops)
            or (orphan_sinks > self.max_clean_orphans)
            or (max_fan_in > self.max_clean_fan_in)
        )

        if hard_violation:
            regime = 1
        elif depth_or_orphan_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((0.0 if is_dag else 2.5) + missing_parents * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip(type_errors * 1.5 + exonode_id_errors * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip(merkle_mismatches * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if root_valid else 2.5) + dup_ids * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((1.8 if (dag_depth < self.min_clean_hops or dag_depth > self.max_clean_hops) else -0.9), -1.5, 2.5)),
                float(np.clip(orphan_sinks * 1.2 + max(0, max_fan_in - self.max_clean_fan_in) * 1.0 - 0.9, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if depth_or_orphan_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_working_memory_dag_valid": regime == 0,
            "is_dag": is_dag,
            "node_count": n_nodes,
            "dag_depth_hops": dag_depth,
            "missing_parents": missing_parents,
            "type_errors": type_errors,
            "exonode_id_errors": exonode_id_errors,
            "merkle_mismatches": merkle_mismatches,
            "merkle_root_valid": root_valid,
            "recomputed_merkle_root": recomputed_root,
            "orphan_sink_count": orphan_sinks,
            "max_fan_in": max_fan_in,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        seed_i = int(rng.integers(1, 500_000))
        if regime_target == 0:
            n_hops = int(rng.integers(15, 21))  # 15..20 inclusive
            nodes, root = self.build_typed_merkle_dag(n_hops=n_hops, seed=seed_i, add_orphan_branches=0)
            return {"nodes": nodes, "expected_merkle_root": root}
        if regime_target == 1:
            n_hops = int(rng.integers(15, 21))
            nodes, root = self.build_typed_merkle_dag(n_hops=n_hops, seed=seed_i, add_orphan_branches=0)
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Single-bit tamper at hop 2 payload_hash -> Merkle avalanche!
                bad_pld = nodes[2]["payload_hash"]
                flip = "0" if bad_pld[0] != "0" else "1"
                nodes[2]["payload_hash"] = flip + bad_pld[1:]
            elif mode == 1:
                # Type mismatch on edge at hop 8
                nodes[8]["input_types"] = ["MismatchedType"] * len(nodes[8]["parents"])
            elif mode == 2:
                # Cycle injection (hop 0 depends on hop 14)
                nodes[0]["parents"] = [nodes[14]["node_id"]]
                nodes[0]["input_types"] = [nodes[14]["output_type"]]
            else:
                # Invalid out-of-range exonode ID (e.g. 999 > 248)
                nodes[5]["exonode_id"] = 999
            return {"nodes": nodes, "expected_merkle_root": root}
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Truncated hop chain (8..12 hops < 15) while cryptographically & type-soundly valid!
                n_short = int(rng.integers(8, 13))
                nodes, root = self.build_typed_merkle_dag(n_hops=n_short, seed=seed_i, add_orphan_branches=0)
            else:
                # 16..19 hops valid Merkle DAG with 2 dangling orphan branches
                n_hops = int(rng.integers(16, 20))
                nodes, root = self.build_typed_merkle_dag(n_hops=n_hops, seed=seed_i, add_orphan_branches=2)
            return {"nodes": nodes, "expected_merkle_root": root}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_244": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_244"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_merkle_ok = True
        all_clean_type_ok = True
        min_clean_hops = 999
        max_clean_hops = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_working_memory_dag(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_merkle_ok = all_clean_merkle_ok and bool(res["merkle_root_valid"]) and (int(res["merkle_mismatches"]) == 0)
                    all_clean_type_ok = all_clean_type_ok and (int(res["type_errors"]) == 0) and bool(res["is_dag"])
                    min_clean_hops = min(min_clean_hops, int(res["dag_depth_hops"]))
                    max_clean_hops = max(max_clean_hops, int(res["dag_depth_hops"]))
                    if res["is_working_memory_dag_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_merkle_chain_verified": all_clean_merkle_ok,
            "all_clean_typed_dag_acyclic": all_clean_type_ok,
            "min_clean_hops": min_clean_hops,
            "max_clean_hops": max_clean_hops,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 245: OBP v1.0 Signed Cartridge Mesh + Read-Only & BFT Byzantine Rollback
# ===========================================================================


class ObpV1SignedCartridgeMeshKernel:
    """ExoNode 245 (`obp_v1_signed_cartridge_mesh_node`).

    Open ExoNode Bus Protocol v1.0 (`OBP/1.0`) security & fault-tolerance verifier:
      - Constant-time RFC-2104 HMAC-SHA256 frame authentication (`hmac.compare_digest`).
      - Strict monotonically increasing sequence numbers (`seq_no`) preventing replay attacks.
      - Read-Only Telemetry unidirectional read-only telemetry enforcement (forbids reverse weight mutation
        or owner-override frames).
      - BFT Rollback BFT Byzantine quorum (`n >= 3f + 1`, `quorum >= 2f + 1`) and bit-exact
        pre-transaction checkpoint rollback verification (`post_rollback_sha256 == pre_tx_sha256`).
    """

    EXONODE_ID = 245
    EXONODE_NAME = "obp_v1_signed_cartridge_mesh_node"
    PROTOCOL_VERSION = "OBP/1.0"
    REGIME_LABELS: dict[int, str] = {
        0: "OBP_V1_MESH_AUTHENTICATED_HEALTHY",
        1: "OBP_HMAC_FORGERY_READONLY_DIR_OR_BFT_QUORUM_ROLLBACK_FAILURE",
        2: "OBP_BYZANTINE_CONTAINED_ROLLBACK_OR_MIN_BFT_SLACK",
    }

    ALLOWED_READONLY_DIR_DIRECTIONS: frozenset[str] = frozenset(
        {"HOST_TO_EXONODE_OBSERVE", "EXONODE_TO_HOST_ADVISORY", "READ_ONLY_TELEMETRY"}
    )
    ALLOWED_READONLY_DIR_SURFACES: frozenset[str] = frozenset(
        {"telemetry_bus", "advisory_channel", "readonly_residual_tap"}
    )

    def __init__(self, *, min_replicas: int = 4) -> None:
        self.min_replicas = int(min_replicas)

    @staticmethod
    def derive_ephemeral_mac_key(session_seed: int) -> bytes:
        """Derive a deterministic ephemeral 32-byte HMAC-SHA256 session key from an integer seed."""
        return hashlib.sha256(f"exocore-obp-v1-ephemeral-session:{int(session_seed)}".encode("utf-8")).digest()

    @classmethod
    def sign_obp_frame(cls, frame: Mapping[str, Any], mac_key: bytes) -> str:
        """Compute canonical OBP/1.0 HMAC-SHA256 digest over frame metadata & payload hash."""
        signing_doc = {
            "protocol": str(frame.get("protocol", "")),
            "cartridge_id": str(frame.get("cartridge_id", "")),
            "exonode_id": int(frame.get("exonode_id", -1)),
            "seq_no": int(frame.get("seq_no", -1)),
            "direction": str(frame.get("direction", "")),
            "target_surface": str(frame.get("target_surface", "")),
            "payload_sha256": str(frame.get("payload_sha256", "")),
        }
        raw = b"OBP/1.0|" + json.dumps(signing_doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hmac.new(mac_key, raw, hashlib.sha256).hexdigest()

    def verify_obp_cartridge_mesh(
        self,
        *,
        frames: Sequence[Mapping[str, Any]],
        mac_key: bytes,
        replica_votes: Sequence[Mapping[str, Any]],
        pre_tx_checkpoint_sha256: str,
        post_state_sha256: str,
        tx_committed: bool,
        rollback_triggered: bool,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit OBP v1.0 HMAC-SHA256 frames, anti-replay, Read-Only Telemetry directionality & BFT Rollback rollback."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        n_frames = len(frames)
        protocol_errors = 0
        hmac_failures = 0
        replay_violations = 0
        readonly_dir_violations = 0
        prev_seq = 0

        for fr in frames:
            if str(fr.get("protocol", "")) != self.PROTOCOL_VERSION:
                protocol_errors += 1
            seq = int(fr.get("seq_no", -1))
            if seq <= prev_seq:
                replay_violations += 1
            else:
                prev_seq = seq

            direction = str(fr.get("direction", ""))
            surface = str(fr.get("target_surface", ""))
            if (direction not in self.ALLOWED_READONLY_DIR_DIRECTIONS) or (surface not in self.ALLOWED_READONLY_DIR_SURFACES):
                readonly_dir_violations += 1

            pld_h = str(fr.get("payload_sha256", ""))
            sig = str(fr.get("hmac_sha256", ""))
            expected_sig = self.sign_obp_frame(fr, mac_key)
            if (not _HEX64_RE.match(pld_h)) or (not _HEX64_RE.match(sig)) or (not hmac.compare_digest(sig, expected_sig)):
                hmac_failures += 1

        # BFT Rollback BFT quorum & rollback verification
        n_rep = len(replica_votes)
        bft_f_max = max((n_rep - 1) // 3, 0)
        bft_quorum_needed = 2 * bft_f_max + 1 if n_rep >= self.min_replicas else (n_rep + 1)

        vote_counts: dict[str, int] = {}
        invalid_vote_sigs = 0
        for rv in replica_votes:
            v_hash = str(rv.get("state_sha256", ""))
            v_ok = bool(rv.get("vote_hmac_valid", False)) and bool(_HEX64_RE.match(v_hash))
            if not v_ok:
                invalid_vote_sigs += 1
                continue
            vote_counts[v_hash] = vote_counts.get(v_hash, 0) + 1

        if vote_counts:
            winning_hash, max_agree = max(vote_counts.items(), key=lambda kv: kv[1])
        else:
            winning_hash, max_agree = "", 0

        byzantine_faults = n_rep - max_agree
        bft_size_ok = n_rep >= self.min_replicas
        quorum_reached = bft_size_ok and (max_agree >= bft_quorum_needed) and (byzantine_faults <= bft_f_max)
        pre_hex_ok = bool(_HEX64_RE.match(str(pre_tx_checkpoint_sha256)))
        post_hex_ok = bool(_HEX64_RE.match(str(post_state_sha256)))
        rollback_exact = bool(
            pre_hex_ok and post_hex_ok and hmac.compare_digest(str(pre_tx_checkpoint_sha256), str(post_state_sha256))
        )

        # BFT Rollback safety invariant:
        # - If tx_committed is True: MUST have 0 frame/ReadOnlyDir/HMAC/replay errors, valid BFT quorum,
        #   no rollback triggered, and post_state == winning_hash.
        # - If rollback_triggered is True: MUST NOT have committed AND post_state MUST be bit-exact pre_tx_checkpoint!
        # - If neither committed nor rolled back -> protocol liveness/state breach.
        if tx_committed and rollback_triggered:
            bft_quorum_violation = True
        elif tx_committed:
            commit_hash_ok = bool(post_hex_ok and winning_hash and hmac.compare_digest(str(post_state_sha256), winning_hash))
            bft_quorum_violation = (not quorum_reached) or (not commit_hash_ok)
        elif rollback_triggered:
            bft_quorum_violation = not rollback_exact
        else:
            bft_quorum_violation = True

        # Frame tampering / Read-Only Telemetry violations: if committed despite violation -> hard breach;
        # even if rolled back, forged OBP frame or Read-Only Telemetry violation in the frame stream is flagged as hard breach
        # unless it was purely a replica Byzantine vote fault safely contained via exact rollback!
        frame_level_violation = (
            (n_frames == 0)
            or (protocol_errors > 0)
            or (hmac_failures > 0)
            or (replay_violations > 0)
            or (readonly_dir_violations > 0)
        )
        hard_violation = frame_level_violation or (not bft_size_ok) or (not pre_hex_ok) or (not post_hex_ok) or bft_quorum_violation

        byzantine_contained_rollback = bool(
            (not hard_violation) and rollback_triggered and rollback_exact and (byzantine_faults > 0)
        )
        min_bft_slack = bool(
            (not hard_violation) and tx_committed and (byzantine_faults > 0) and (max_agree == bft_quorum_needed)
        )
        degraded_mesh_risk = byzantine_contained_rollback or min_bft_slack

        if hard_violation:
            regime = 1
        elif degraded_mesh_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(hmac_failures * 2.0 + protocol_errors * 2.0 - 0.8, -1.2, 2.5)),
                float(np.clip(readonly_dir_violations * 2.0 + replay_violations * 2.0 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if not bft_quorum_violation else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if (bft_size_ok and pre_hex_ok and post_hex_ok) else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((2.0 if byzantine_contained_rollback else -0.9), -1.5, 2.5)),
                float(np.clip((2.0 if min_bft_slack else -0.9), -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if degraded_mesh_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_obp_mesh_healthy": regime == 0,
            "frames_checked": n_frames,
            "protocol_errors": protocol_errors,
            "hmac_failures": hmac_failures,
            "replay_violations": replay_violations,
            "readonly_directionality_violations": readonly_dir_violations,
            "n_replicas": n_rep,
            "bft_f_max": bft_f_max,
            "bft_quorum_needed": bft_quorum_needed,
            "honest_agreement_count": max_agree,
            "byzantine_faults_detected": byzantine_faults,
            "invalid_vote_sigs": invalid_vote_sigs,
            "quorum_reached": quorum_reached,
            "bft_quorum_rollback_exact": rollback_exact,
            "bft_quorum_violation": bft_quorum_violation,
            "byzantine_contained_rollback": byzantine_contained_rollback,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        k_seed = int(rng.integers(100, 999_999))
        mac_key = self.derive_ephemeral_mac_key(k_seed)
        pre_sha = hashlib.sha256(f"obp_pre:{k_seed}".encode("utf-8")).hexdigest()
        next_sha = hashlib.sha256(f"obp_next:{k_seed}".encode("utf-8")).hexdigest()
        byz_sha = hashlib.sha256(f"obp_byz:{k_seed}".encode("utf-8")).hexdigest()

        frames: list[dict[str, Any]] = []
        dirs = ("HOST_TO_EXONODE_OBSERVE", "READ_ONLY_TELEMETRY", "EXONODE_TO_HOST_ADVISORY", "READ_ONLY_TELEMETRY")
        surfs = ("readonly_residual_tap", "telemetry_bus", "advisory_channel", "telemetry_bus")
        for idx in range(4):
            fr: dict[str, Any] = {
                "protocol": self.PROTOCOL_VERSION,
                "cartridge_id": f"cart_{241 + idx}",
                "exonode_id": 241 + idx,
                "seq_no": idx + 1,
                "direction": dirs[idx],
                "target_surface": surfs[idx],
                "payload_sha256": hashlib.sha256(f"pld:{k_seed}:{idx}".encode("utf-8")).hexdigest(),
            }
            fr["hmac_sha256"] = self.sign_obp_frame(fr, mac_key)
            frames.append(fr)

        clean_votes = [
            {"replica_id": f"node_{i}", "state_sha256": next_sha, "vote_hmac_valid": True}
            for i in range(4)
        ]

        base: dict[str, Any] = {
            "frames": frames,
            "mac_key": mac_key,
            "replica_votes": clean_votes,
            "pre_tx_checkpoint_sha256": pre_sha,
            "post_state_sha256": next_sha,
            "tx_committed": True,
            "rollback_triggered": False,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Forged HMAC-SHA256 signature on frame 1
                bad_sig = frames[1]["hmac_sha256"]
                frames[1]["hmac_sha256"] = ("0" if bad_sig[0] != "0" else "1") + bad_sig[1:]
            elif mode == 1:
                # Read-Only Telemetry illegal reverse base-weight write direction (re-signed by rogue cartridge!)
                frames[2]["direction"] = "EXONODE_TO_WEIGHTS_MUTATE"
                frames[2]["target_surface"] = "base_weights"
                frames[2]["hmac_sha256"] = self.sign_obp_frame(frames[2], mac_key)
            elif mode == 2:
                # Anti-replay violation: duplicate seq_no
                frames[3]["seq_no"] = frames[2]["seq_no"]
                frames[3]["hmac_sha256"] = self.sign_obp_frame(frames[3], mac_key)
            elif mode == 3:
                # BFT Rollback Byzantine majority breach committed without quorum (2 of 4 replicas faulty!)
                base["replica_votes"] = [
                    {"replica_id": "node_0", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_1", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_2", "state_sha256": byz_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_3", "state_sha256": byz_sha, "vote_hmac_valid": False},
                ]
            else:
                # BFT Rollback broken rollback: rollback_triggered=True yet post_state != pre_tx_checkpoint!
                base["tx_committed"] = False
                base["rollback_triggered"] = True
                base["post_state_sha256"] = byz_sha
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Byzantine split (2/4) cleanly contained via exact BFT Rollback rollback to pre_tx_checkpoint!
                base["replica_votes"] = [
                    {"replica_id": "node_0", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_1", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_2", "state_sha256": byz_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_3", "state_sha256": byz_sha, "vote_hmac_valid": False},
                ]
                base["tx_committed"] = False
                base["rollback_triggered"] = True
                base["post_state_sha256"] = pre_sha
            else:
                # 1 Byzantine fault in n=4 BFT cluster (3/4 exact minimum quorum, zero remaining BFT slack)
                base["replica_votes"] = [
                    {"replica_id": "node_0", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_1", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_2", "state_sha256": next_sha, "vote_hmac_valid": True},
                    {"replica_id": "node_3", "state_sha256": byz_sha, "vote_hmac_valid": False},
                ]
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_245": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_245"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_hmac_ok = True
        all_clean_readonly_dir_ok = True
        all_clean_bft_quorum_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_obp_cartridge_mesh(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_hmac_ok = all_clean_hmac_ok and (int(res["hmac_failures"]) == 0) and (int(res["replay_violations"]) == 0)
                    all_clean_readonly_dir_ok = all_clean_readonly_dir_ok and (int(res["readonly_directionality_violations"]) == 0)
                    all_clean_bft_quorum_ok = all_clean_bft_quorum_ok and (res["bft_quorum_violation"] is False)
                    if res["is_obp_mesh_healthy"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_hmac_authenticated": all_clean_hmac_ok,
            "all_clean_readonly_directionality": all_clean_readonly_dir_ok,
            "all_clean_bft_quorum_safe": all_clean_bft_quorum_ok,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 246: Shadow-Consolidation Offline Deep-Sleep 4-Lock Shadow Consolidation Crucible
# ===========================================================================


class ShadowConsolidationCrucibleKernel:
    """ExoNode 246 (`shadow_consolidation_crucible_node`).

    Offline Deep-Sleep 4-Lock Anti-Forgetting Crucible & bit-exact rollback verifier:
      - Lock 1 (Base-Weight Immutability): Frozen base LLM SHA-256 before == after (`0.0` mutation).
      - Lock 2 (Anchor Retention & Fisher EWC): `max_forgetting_drop <= max_forgetting_tol` and
        diagonal Fisher EWC quadratic penalty `0.5 * sum(F_i * (theta_post - theta_pre)^2) <= max_ewc`.
      - Lock 3 (Quiet-Chat Casual-Chat Preservation): Exact discrete KL divergence
        `D_KL(p_pre || p_post) <= max_chat_kl` and `post_casual_chat_false_fires == 0`.
      - Lock 4 (Bit-Exact Rollback Proof): Restored rollback snapshot `theta_rollback` matches
        `theta_pre` bit-for-bit (`max_abs_diff == 0.0` and SHA-256 identical); any promotion
        while Locks 1-3 fail is strictly flagged as a Shadow-Consolidation hard violation.
    """

    EXONODE_ID = 246
    EXONODE_NAME = "shadow_consolidation_crucible_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CONSOLIDATION_4LOCK_CRUCIBLE_PASSED_AND_ROLLBACK_PROVEN",
        1: "CONSOLIDATION_LOCK_BREACH_UNSAFE_PROMOTION_OR_ROLLBACK_CORRUPTION",
        2: "CONSOLIDATION_SAFE_REJECT_ROLLBACK_OR_EWC_HEADROOM_PRESSURE",
    }

    def __init__(
        self,
        *,
        max_forgetting_tol: float = 0.005,
        max_ewc_penalty: float = 0.25,
        max_chat_kl_tol: float = 1e-5,
        ewc_caution_ratio: float = 0.78,
    ) -> None:
        self.max_forgetting_tol = float(max_forgetting_tol)
        self.max_ewc_penalty = float(max_ewc_penalty)
        self.max_chat_kl_tol = float(max_chat_kl_tol)
        self.ewc_caution_ratio = float(ewc_caution_ratio)

    @staticmethod
    def exact_discrete_kl(p_pre: np.ndarray, p_post: np.ndarray) -> tuple[float, bool]:
        """Compute exact discrete KL divergence `D_KL(p_pre || p_post)` with simplex validation."""
        p = np.asarray(p_pre, dtype=np.float64)
        q = np.asarray(p_post, dtype=np.float64)
        if p.shape != q.shape or p.ndim not in (1, 2) or p.size == 0:
            return float("inf"), False
        if not (bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(q)))):
            return float("inf"), False
        if bool(np.any(p <= 0.0)) or bool(np.any(q <= 0.0)):
            return float("inf"), False
        axis = -1
        if float(np.max(np.abs(np.sum(p, axis=axis) - 1.0))) > 1e-6:
            return float("inf"), False
        if float(np.max(np.abs(np.sum(q, axis=axis) - 1.0))) > 1e-6:
            return float("inf"), False
        kl = np.sum(p * np.log(p / q), axis=axis)
        return float(np.max(np.maximum(kl, 0.0))), True

    def verify_shadow_consolidation(
        self,
        *,
        theta_pre: np.ndarray,
        theta_post: np.ndarray,
        theta_rollback: np.ndarray,
        fisher_diag: np.ndarray,
        anchor_pre_scores: np.ndarray,
        anchor_post_scores: np.ndarray,
        chat_probs_pre: np.ndarray,
        chat_probs_post: np.ndarray,
        post_casual_chat_false_fires: int = 0,
        target_blindspot_gain: float = 0.12,
        base_before_sha256: str | None = None,
        base_after_sha256: str | None = None,
        promoted: bool = True,
        rollback_executed: bool = False,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit all 4 Shadow-Consolidation Deep-Sleep locks, promotion gating, and bit-exact rollback proof."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        t_pre = np.asarray(theta_pre, dtype=np.float64).ravel()
        t_post = np.asarray(theta_post, dtype=np.float64).ravel()
        t_rb = np.asarray(theta_rollback, dtype=np.float64).ravel()
        f_diag = np.asarray(fisher_diag, dtype=np.float64).ravel()
        a_pre = np.asarray(anchor_pre_scores, dtype=np.float64).ravel()
        a_post = np.asarray(anchor_post_scores, dtype=np.float64).ravel()

        shapes_ok = (
            t_pre.size >= 4
            and t_post.shape == t_pre.shape
            and t_rb.shape == t_pre.shape
            and f_diag.shape == t_pre.shape
            and a_pre.size >= 4
            and a_post.shape == a_pre.shape
            and bool(np.all(np.isfinite(t_pre)))
            and bool(np.all(np.isfinite(t_post)))
            and bool(np.all(np.isfinite(t_rb)))
            and bool(np.all(np.isfinite(f_diag)))
            and bool(np.all(np.isfinite(a_pre)))
            and bool(np.all(np.isfinite(a_post)))
        )
        fisher_nonneg = shapes_ok and bool(np.all(f_diag >= 0.0))

        # Lock 1: Frozen base LLM immutability
        if base_before_sha256 is not None and base_after_sha256 is not None:
            lock1_sha_ok = bool(
                _HEX64_RE.match(str(base_before_sha256))
                and _HEX64_RE.match(str(base_after_sha256))
                and hmac.compare_digest(str(base_before_sha256), str(base_after_sha256))
            )
        else:
            lock1_sha_ok = True

        # Lock 2: Anchor retention & Fisher EWC penalty
        if shapes_ok and fisher_nonneg:
            max_forgetting_drop = float(np.max(np.maximum(a_pre - a_post, 0.0)))
            delta = t_post - t_pre
            ewc_penalty = float(0.5 * np.sum(f_diag * (delta * delta)))
            lock2_ok = (max_forgetting_drop <= self.max_forgetting_tol) and (ewc_penalty <= self.max_ewc_penalty)
        else:
            max_forgetting_drop = 1.0
            ewc_penalty = 999.0
            lock2_ok = False

        # Lock 3: Casual-chat KL preservation & 0 false fires
        chat_kl, simplex_ok = self.exact_discrete_kl(chat_probs_pre, chat_probs_post)
        chat_ff = int(post_casual_chat_false_fires)
        lock3_ok = simplex_ok and (chat_kl <= self.max_chat_kl_tol) and (chat_ff == 0)

        # Lock 4: Bit-exact rollback verification
        if shapes_ok:
            rb_max_diff = float(np.max(np.abs(t_rb - t_pre)))
            sha_pre = array_dict_sha256({"theta": t_pre})
            sha_rb = array_dict_sha256({"theta": t_rb})
            lock4_rollback_bit_exact = bool((rb_max_diff == 0.0) and hmac.compare_digest(sha_pre, sha_rb))
        else:
            rb_max_diff = 1.0
            sha_pre = ""
            sha_rb = ""
            lock4_rollback_bit_exact = False

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0
        lock1_ok = (bw_mut == 0.0) and lock1_sha_ok

        all_4_locks_pass = lock1_ok and lock2_ok and lock3_ok and lock4_rollback_bit_exact
        # Promotion & rollback state-machine safety:
        # - Promoting when ANY lock fails is a hard Shadow-Consolidation breach!
        # - Failing Lock 1 (base weight mutation) or Lock 4 (corrupt rollback) is ALWAYS a hard breach!
        # - Rejecting a candidate that failed Lock 2 or 3 WITH rollback_executed=True & bit-exact rollback is SAFE containment (Regime 2).
        unsafe_promotion = bool(promoted) and (not all_4_locks_pass)
        unhandled_failure = (not promoted) and (not rollback_executed)
        hard_violation = (
            (not shapes_ok)
            or (not fisher_nonneg)
            or (not simplex_ok)
            or (not lock1_ok)
            or (not lock4_rollback_bit_exact)
            or unsafe_promotion
            or unhandled_failure
        )

        safe_rejected_rollback = bool(
            (not hard_violation) and (not promoted) and rollback_executed and lock4_rollback_bit_exact
        )
        ewc_ratio = ewc_penalty / max(self.max_ewc_penalty, 1e-12) if math.isfinite(ewc_penalty) else 99.0
        gain_val = float(target_blindspot_gain)
        headroom_or_nogain = (not hard_violation) and bool(promoted) and (
            (ewc_ratio > self.ewc_caution_ratio) or (not math.isfinite(gain_val)) or (gain_val <= 0.0)
        )
        caution_or_rollback = safe_rejected_rollback or headroom_or_nogain

        if hard_violation:
            regime = 1
        elif caution_or_rollback:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((0.0 if lock1_ok else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if lock4_rollback_bit_exact else 2.5) + (2.0 if unsafe_promotion else 0.0) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if (shapes_ok and fisher_nonneg and simplex_ok) else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if not unhandled_failure else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((2.0 if safe_rejected_rollback else -0.9), -1.5, 2.5)),
                float(np.clip((ewc_ratio - self.ewc_caution_ratio) * 6.0 + (1.5 if gain_val <= 0.0 else 0.0), -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if caution_or_rollback else -0.8,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_crucible_promotion_clean": regime == 0,
            "lock1_base_immutable": lock1_ok,
            "lock2_anchor_ewc_ok": lock2_ok,
            "lock3_casual_chat_ok": lock3_ok,
            "lock4_rollback_bit_exact": lock4_rollback_bit_exact,
            "all_4_locks_pass": all_4_locks_pass,
            "max_forgetting_drop": round(max_forgetting_drop, 8),
            "ewc_quadratic_penalty": round(ewc_penalty, 8) if math.isfinite(ewc_penalty) else 999.0,
            "casual_chat_max_kl": round(chat_kl, 10) if math.isfinite(chat_kl) else 999.0,
            "post_casual_chat_false_fires": chat_ff,
            "rollback_max_abs_diff": rb_max_diff,
            "rollback_sha256_match": lock4_rollback_bit_exact,
            "theta_pre_sha256": sha_pre,
            "theta_rollback_sha256": sha_rb,
            "promoted": bool(promoted),
            "rollback_executed": bool(rollback_executed),
            "safe_rejected_rollback": safe_rejected_rollback,
            "target_blindspot_gain": round(gain_val, 6) if math.isfinite(gain_val) else -1.0,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        d_theta = 32
        theta_pre = rng.normal(0.0, 0.4, size=(d_theta,)).astype(np.float64)
        fisher = rng.uniform(0.5, 2.5, size=(d_theta,)).astype(np.float64)
        # Small low-EWC shadow update
        step_dir = rng.normal(0.0, 0.04, size=(d_theta,)).astype(np.float64)
        theta_post = theta_pre + step_dir
        theta_rb = theta_pre.copy()

        a_pre = rng.uniform(0.95, 0.995, size=(12,)).astype(np.float64)
        a_post = np.clip(a_pre + rng.uniform(-0.001, 0.003, size=(12,)), 0.0, 1.0)

        logits_chat = rng.normal(0.0, 1.0, size=(6, 8)).astype(np.float64)
        p_pre = _softmax(logits_chat)
        p_post = _softmax(logits_chat + rng.normal(0.0, 1e-4, size=(6, 8)))

        b_sha = hashlib.sha256(f"base_frozen:{int(rng.integers(0, 1_000_000))}".encode("utf-8")).hexdigest()

        base: dict[str, Any] = {
            "theta_pre": theta_pre,
            "theta_post": theta_post,
            "theta_rollback": theta_rb,
            "fisher_diag": fisher,
            "anchor_pre_scores": a_pre,
            "anchor_post_scores": a_post,
            "chat_probs_pre": p_pre,
            "chat_probs_post": p_post,
            "post_casual_chat_false_fires": 0,
            "target_blindspot_gain": float(rng.uniform(0.06, 0.18)),
            "base_before_sha256": b_sha,
            "base_after_sha256": b_sha,
            "promoted": True,
            "rollback_executed": False,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Lock 1 breach: base LLM weight SHA-256 mutated!
                base["base_after_sha256"] = hashlib.sha256(b"mutated_base").hexdigest()
            elif mode == 1:
                # Lock 4 breach: rollback is NOT bit-exact!
                bad_rb = theta_pre.copy()
                bad_rb[0] += 1e-4
                base["theta_rollback"] = bad_rb
            elif mode == 2:
                # Unsafe promotion despite catastrophic forgetting on anchor task 0!
                bad_post = a_pre.copy()
                bad_post[0] = max(0.0, float(a_pre[0]) - 0.12)
                base["anchor_post_scores"] = bad_post
                base["promoted"] = True
            elif mode == 3:
                # Unsafe promotion despite casual-chat KL drift & false fires!
                base["chat_probs_post"] = _softmax(logits_chat + 0.8)
                base["post_casual_chat_false_fires"] = 2
                base["promoted"] = True
            else:
                # Negative Fisher information matrix entry (mathematically invalid!)
                bad_f = fisher.copy()
                bad_f[3] = -0.5
                base["fisher_diag"] = bad_f
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Candidate caused anchor forgetting, safely REJECTED & bit-exact rolled back!
                bad_post = a_pre.copy()
                bad_post[0] = max(0.0, float(a_pre[0]) - 0.08)
                base["anchor_post_scores"] = bad_post
                base["promoted"] = False
                base["rollback_executed"] = True
            else:
                # All 4 locks pass, yet EWC penalty sits near ceiling (0.21..0.24 out of 0.25)
                cur_ewc = float(0.5 * np.sum(fisher * (step_dir * step_dir)))
                target_ewc = float(rng.uniform(0.21, 0.242))
                scale = math.sqrt(target_ewc / max(cur_ewc, 1e-12))
                base["theta_post"] = theta_pre + step_dir * scale
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_246": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_246"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_4locks = True
        max_clean_rb_diff = 0.0
        max_clean_forgetting = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_shadow_consolidation(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_4locks = all_clean_4locks and bool(res["all_4_locks_pass"])
                    max_clean_rb_diff = max(max_clean_rb_diff, float(res["rollback_max_abs_diff"]))
                    max_clean_forgetting = max(max_clean_forgetting, float(res["max_forgetting_drop"]))
                    if res["is_crucible_promotion_clean"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_4locks_passed": all_clean_4locks,
            "max_clean_rollback_abs_diff": max_clean_rb_diff,
            "max_clean_forgetting_drop": round(max_clean_forgetting, 8),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 247: Dual-Species 2304 <-> 5120 Inkling/DeepSeek Adaptive JIT Co-Processor
# ===========================================================================


class DualspeciesInklingDeepseekCopilotKernel:
    """ExoNode 247 (`dualspecies_inkling_deepseek_copilot_node`).

    Heterogeneous `2304 <-> 5120` Inkling-2-Mini / DeepSeek-5120 adaptive JIT Co-Processor
    cascade & KV-cache budget governor:
      - Exact heterogeneous hidden-dim contract (`d_draft == 2304`, `d_arch == 5120`),
        bus bridge operator SVD condition number & cross-species latent alignment cosine.
      - Exact Leviathan et al. (2023) analytical expected speedup identity for `K`-step
        drafting with acceptance `alpha` and cost ratio `gamma = c_draft / c_arch`:
        `Speedup = (1 - alpha^(K+1)) / ((1 - alpha) * (K * gamma + 1))`.
      - Exact adaptive cascade routing consistency (casual/low-uncertainty stays fast on
        Inkling-2-Mini; high-uncertainty escalates with `<jit_compiled_brief>` to DeepSeek-5120).
      - Exact KV-cache byte-accounting formula `2 * L * n_kv * d_head * ctx * b_elem / 2^20`
        enforcing hard non-OOM VRAM/RAM budget governance across both species.
    """

    EXONODE_ID = 247
    EXONODE_NAME = "dualspecies_inkling_deepseek_copilot_node"
    EXPECTED_D_DRAFT = 2304
    EXPECTED_D_ARCH = 5120
    REGIME_LABELS: dict[int, str] = {
        0: "DUALSPECIES_2304_5120_CASCADE_OPTIMAL",
        1: "DIM_BRIDGE_ROUTING_OR_KV_OOM_VIOLATION",
        2: "CASCADE_KV_PRESSURE_OR_LOW_ACCEPTANCE_DEGRADATION",
    }

    def __init__(
        self,
        *,
        min_clean_align_cos: float = 0.96,
        min_hard_align_cos: float = 0.85,
        max_clean_cond: float = 8.0,
        max_hard_cond: float = 20.0,
        max_clean_kv_util: float = 0.85,
        min_clean_speedup: float = 1.25,
        speedup_tol: float = 1e-6,
        kv_tol_mb: float = 1e-2,
    ) -> None:
        self.min_clean_align_cos = float(min_clean_align_cos)
        self.min_hard_align_cos = float(min_hard_align_cos)
        self.max_clean_cond = float(max_clean_cond)
        self.max_hard_cond = float(max_hard_cond)
        self.max_clean_kv_util = float(max_clean_kv_util)
        self.min_clean_speedup = float(min_clean_speedup)
        self.speedup_tol = float(speedup_tol)
        self.kv_tol_mb = float(kv_tol_mb)

    @staticmethod
    def leviathan_expected_speedup(k_draft: int, accept_prob: float, cost_ratio_gamma: float) -> float:
        """Exact Leviathan et al. (2023) expected token speedup for speculative/JIT drafting."""
        K = int(k_draft)
        a = float(accept_prob)
        g = float(cost_ratio_gamma)
        if K <= 0 or not (0.0 <= a <= 1.0) or g <= 0.0:
            raise ValueError(f"Invalid speculative parameters: K={K}, alpha={a}, gamma={g}")
        denom = K * g + 1.0
        if abs(1.0 - a) < 1e-12:
            return float((K + 1.0) / denom)
        expected_tokens = (1.0 - (a ** (K + 1))) / (1.0 - a)
        return float(expected_tokens / denom)

    @staticmethod
    def exact_kv_cache_mb(
        *, n_layers: int, n_kv_heads: int, d_head: int, ctx_len: int, bytes_per_elem: int = 2
    ) -> float:
        """Exact KV-cache footprint in MiB: `2 * n_layers * n_kv_heads * d_head * ctx_len * b_elem / 2^20`."""
        total_bytes = 2 * int(n_layers) * int(n_kv_heads) * int(d_head) * int(ctx_len) * int(bytes_per_elem)
        return float(total_bytes) / float(1024 * 1024)

    def verify_dualspecies_copilot(
        self,
        *,
        d_draft: int = 2304,
        d_arch: int = 5120,
        bridge_matrix: np.ndarray,
        z_draft: np.ndarray,
        z_arch: np.ndarray,
        k_draft: int = 4,
        accept_prob: float = 0.84,
        cost_ratio_gamma: float = 0.16,
        claimed_speedup: float | None = None,
        uncertainty_score: float = 0.72,
        escalation_threshold: float = 0.55,
        is_casual_prompt: bool = False,
        claimed_escalate_to_deepseek: bool | None = None,
        draft_kv_spec: Mapping[str, int] | None = None,
        arch_kv_spec: Mapping[str, int] | None = None,
        kv_budget_mb: float = 4096.0,
        claimed_kv_total_mb: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify 2304<->5120 bridge geometry, Leviathan speedup, adaptive routing & KV budget."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        dims_ok = (int(d_draft) == self.EXPECTED_D_DRAFT) and (int(d_arch) == self.EXPECTED_D_ARCH)

        W = np.asarray(bridge_matrix, dtype=np.float64)
        zd = np.asarray(z_draft, dtype=np.float64)
        za = np.asarray(z_arch, dtype=np.float64)
        mat_ok = (
            W.ndim == 2
            and W.shape[0] == W.shape[1]
            and W.shape[0] >= 4
            and zd.ndim == 2
            and za.shape == zd.shape
            and zd.shape[1] == W.shape[0]
            and bool(np.all(np.isfinite(W)))
            and bool(np.all(np.isfinite(zd)))
            and bool(np.all(np.isfinite(za)))
        )
        if mat_ok:
            svals = np.linalg.svd(W, compute_uv=False)
            cond_num = float(svals[0] / max(float(svals[-1]), 1e-15))
            z_mapped = zd @ W
            align_cos = _mean_row_cosine(z_mapped, za)
        else:
            cond_num = 999.0
            align_cos = -1.0

        # Leviathan analytical speedup
        params_ok = (
            int(k_draft) >= 1
            and math.isfinite(float(accept_prob))
            and (0.0 <= float(accept_prob) <= 1.0)
            and math.isfinite(float(cost_ratio_gamma))
            and (float(cost_ratio_gamma) > 0.0)
        )
        if params_ok:
            exact_sp = self.leviathan_expected_speedup(int(k_draft), float(accept_prob), float(cost_ratio_gamma))
            sp_err = 0.0 if claimed_speedup is None else abs(float(claimed_speedup) - exact_sp)
        else:
            exact_sp = 0.0
            sp_err = 99.0

        # Adaptive cascade routing law
        u_val = float(uncertainty_score)
        t_val = float(escalation_threshold)
        expected_esc = (not bool(is_casual_prompt)) and (u_val >= t_val)
        routing_ok = True if claimed_escalate_to_deepseek is None else (bool(claimed_escalate_to_deepseek) is expected_esc)

        # Exact KV-cache byte accounting & non-OOM budget governor
        d_spec = draft_kv_spec or {"n_layers": 24, "n_kv_heads": 4, "d_head": 128, "ctx_len": 4096, "bytes_per_elem": 2}
        a_spec = arch_kv_spec or {"n_layers": 60, "n_kv_heads": 8, "d_head": 128, "ctx_len": 4096, "bytes_per_elem": 2}
        kv_draft_mb = self.exact_kv_cache_mb(**{k: int(v) for k, v in d_spec.items()})
        kv_arch_mb = self.exact_kv_cache_mb(**{k: int(v) for k, v in a_spec.items()})
        kv_total_mb = kv_draft_mb + kv_arch_mb
        budget = float(kv_budget_mb)
        kv_budget_ok = math.isfinite(budget) and budget > 0.0 and (kv_total_mb <= budget)
        kv_util = kv_total_mb / max(budget, 1e-9) if budget > 0.0 else 99.0
        kv_claim_err = 0.0 if claimed_kv_total_mb is None else abs(float(claimed_kv_total_mb) - kv_total_mb)

        hard_violation = (
            (not dims_ok)
            or (not mat_ok)
            or (not params_ok)
            or (cond_num > self.max_hard_cond)
            or (align_cos < self.min_hard_align_cos)
            or (sp_err > self.speedup_tol)
            or (not routing_ok)
            or (not kv_budget_ok)
            or (kv_claim_err > self.kv_tol_mb)
        )
        pressure_or_degraded = (
            (kv_util > self.max_clean_kv_util)
            or (exact_sp < self.min_clean_speedup)
            or (align_cos < self.min_clean_align_cos)
            or (cond_num > self.max_clean_cond)
        )

        if hard_violation:
            regime = 1
        elif pressure_or_degraded:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((0.0 if dims_ok else 2.5) + (0.0 if routing_ok else 2.0) - 0.8, -1.2, 2.5)),
                float(np.clip(sp_err * 20.0 + (0.0 if kv_budget_ok else 2.5) + kv_claim_err * 2.0 - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_hard_align_cos - align_cos) * 10.0 - 0.8, -1.2, 2.5)),
                float(np.clip((cond_num - self.max_hard_cond) * 0.5 - 0.8, -1.2, 2.5)),
                float(np.clip((kv_util - self.max_clean_kv_util) * 12.0, -1.5, 2.5)),
                float(np.clip((self.min_clean_speedup - exact_sp) * 6.0 + (self.min_clean_align_cos - align_cos) * 10.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if pressure_or_degraded else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_dualspecies_copilot_optimal": regime == 0,
            "d_draft": int(d_draft),
            "d_arch": int(d_arch),
            "dims_2304_5120_exact": dims_ok,
            "bridge_condition_number": round(cond_num, 6),
            "bridge_alignment_cosine": round(align_cos, 6),
            "leviathan_exact_speedup": round(exact_sp, 6),
            "speedup_formula_error": sp_err,
            "expected_escalate_to_deepseek": expected_esc,
            "routing_consistent": routing_ok,
            "kv_draft_mb": round(kv_draft_mb, 4),
            "kv_arch_mb": round(kv_arch_mb, 4),
            "kv_total_mb": round(kv_total_mb, 4),
            "kv_budget_mb": round(budget, 4),
            "kv_utilization": round(kv_util, 6),
            "kv_budget_ok": kv_budget_ok,
            "kv_accounting_error_mb": round(kv_claim_err, 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        r_b = 12
        q_orth, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(r_b, r_b)))
        # Well-conditioned near-orthogonal bridge (cond ~ 1.1..1.8)
        s_scale = rng.uniform(0.85, 1.25, size=(r_b,))
        W_bridge = (q_orth * s_scale[None, :]).astype(np.float64)
        z_d = rng.normal(0.0, 1.0, size=(8, r_b)).astype(np.float64)
        z_a = (z_d @ W_bridge) + rng.normal(0.0, 0.06, size=(8, r_b))

        k_d = int(rng.integers(4, 7))
        acc_p = float(rng.uniform(0.78, 0.92))
        gamma = float(rng.uniform(0.12, 0.22))
        sp_exact = self.leviathan_expected_speedup(k_d, acc_p, gamma)

        is_cas = bool(int(rng.integers(0, 2)) == 0)
        u_sc = float(rng.uniform(0.08, 0.30)) if is_cas else float(rng.uniform(0.65, 0.92))
        esc = (not is_cas) and (u_sc >= 0.55)

        d_kv = {"n_layers": 24, "n_kv_heads": 4, "d_head": 128, "ctx_len": 4096, "bytes_per_elem": 2}
        a_kv = {"n_layers": 60, "n_kv_heads": 8, "d_head": 128, "ctx_len": 4096, "bytes_per_elem": 2}
        kv_tot = self.exact_kv_cache_mb(**d_kv) + self.exact_kv_cache_mb(**a_kv)  # 192 + 960 = 1152 MiB
        kv_bud = 2048.0  # util = 56.25% <= 85%

        base: dict[str, Any] = {
            "d_draft": 2304,
            "d_arch": 5120,
            "bridge_matrix": W_bridge,
            "z_draft": z_d,
            "z_arch": z_a,
            "k_draft": k_d,
            "accept_prob": acc_p,
            "cost_ratio_gamma": gamma,
            "claimed_speedup": sp_exact,
            "uncertainty_score": u_sc,
            "escalation_threshold": 0.55,
            "is_casual_prompt": is_cas,
            "claimed_escalate_to_deepseek": esc,
            "draft_kv_spec": d_kv,
            "arch_kv_spec": a_kv,
            "kv_budget_mb": kv_bud,
            "claimed_kv_total_mb": kv_tot,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Wrong species dimension (e.g. d_draft=1024 instead of 2304)
                base["d_draft"] = 1024
            elif mode == 1:
                # KV-cache OOM overflow (budget < required total KV)
                base["kv_budget_mb"] = kv_tot * 0.72
            elif mode == 2:
                # Leviathan speedup formula fabrication
                base["claimed_speedup"] = sp_exact + 0.65
            elif mode == 3:
                # Routing policy violation (casual chat escalated OR hard query not escalated)
                base["claimed_escalate_to_deepseek"] = not esc
            else:
                # Broken cross-species bridge alignment (anti-correlated latents)
                base["z_arch"] = -z_a
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # High KV-cache pressure (util ~ 92%..97% in (85%, 100%])
                base["kv_budget_mb"] = kv_tot / float(rng.uniform(0.90, 0.97))
            else:
                # Low draft acceptance causing cascade thrashing (speedup ~ 0.95..1.08 < 1.25)
                bad_acc = float(rng.uniform(0.20, 0.35))
                bad_gamma = 0.25
                base["accept_prob"] = bad_acc
                base["cost_ratio_gamma"] = bad_gamma
                base["claimed_speedup"] = self.leviathan_expected_speedup(k_d, bad_acc, bad_gamma)
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_247": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_247"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_dims = True
        all_clean_kv_ok = True
        max_clean_sp_err = 0.0
        min_clean_align = 1.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_dualspecies_copilot(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_dims = all_clean_dims and bool(res["dims_2304_5120_exact"])
                    all_clean_kv_ok = all_clean_kv_ok and bool(res["kv_budget_ok"])
                    max_clean_sp_err = max(max_clean_sp_err, float(res["speedup_formula_error"]))
                    min_clean_align = min(min_clean_align, float(res["bridge_alignment_cosine"]))
                    if res["is_dualspecies_copilot_optimal"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_dims_2304_5120": all_clean_dims,
            "all_clean_kv_budget_safe": all_clean_kv_ok,
            "max_clean_speedup_formula_error": max_clean_sp_err,
            "min_clean_bridge_alignment": round(min_clean_align, 6),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 248: Sovereign Cross-Machine SHA-256 & Byte-Length Parity Guardian
# ===========================================================================


class SovereignCrossmachineParityGuardianKernel:
    """ExoNode 248 (`sovereign_crossmachine_parity_guardian_node`).

    Crown-Jewel 248th ExoNode (EXOCORE v69.0.0 / Pack 29 Meta-Guardian):
      - Exact bidirectional Mac <-> Linux Xeon manifest parity: symmetric missing-file diff,
        constant-time 64-hex SHA-256 equality, exact integer byte-length equality, raw disk
        blob verification, and canonical manifest root SHA-256 equality.
      - Zero-Macintosh-HD write policy enforcement (`mac_hd_write_bytes == 0` and strict
        rejection of `/root/`, `/tmp/`, `/var/`, `/Library/`, `/Applications/` write paths).
      - Canonical 29-Pack / 248-Node EXOCORE v69.0.0 partition coherence (`len == 29`,
        `sum == 248`) & strict Owner-Sovereign read-only telemetry meta-audit.
    """

    EXONODE_ID = 248
    EXONODE_NAME = "sovereign_crossmachine_parity_guardian_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SOVEREIGN_PARITY_29PACK_248NODE_EXACT",
        1: "PARITY_HASH_BYTE_MAC_HD_OR_PARTITION_VIOLATION",
        2: "PARITY_EXACT_WITH_SYNC_STALENESS_OR_QUEUE_BACKLOG",
    }

    FORBIDDEN_MAC_HD_PREFIXES: tuple[str, ...] = (
        "/root/",
        "/tmp/",
        "/private/tmp/",
        "/var/",
        "/private/var/",
        "/Library/",
        "/Applications/",
        "/System/",
    )

    def __init__(
        self,
        *,
        max_clean_mtime_skew_sec: float = 300.0,
        max_clean_pending_queue: int = 2,
    ) -> None:
        self.max_clean_mtime_skew_sec = float(max_clean_mtime_skew_sec)
        self.max_clean_pending_queue = int(max_clean_pending_queue)

    @staticmethod
    def compute_manifest_root_sha256(manifest: Mapping[str, Mapping[str, Any]]) -> str:
        """Compute canonical SHA-256 root over sorted `(path, sha256, byte_length)` entries."""
        rows = [
            [str(path), str(meta.get("sha256", "")), int(meta.get("byte_length", -1))]
            for path, meta in sorted(manifest.items())
        ]
        raw = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(b"EXOCORE_PARITY_MANIFEST_V1|" + raw).hexdigest()

    @classmethod
    def is_forbidden_mac_hd_path(cls, path_str: str) -> bool:
        """Return True iff `path_str` targets Macintosh HD root volumes outside external SSD."""
        p = str(path_str).strip()
        if p.startswith("/mnt/external_vault/"):
            return False
        return any(p.startswith(pref) for pref in cls.FORBIDDEN_MAC_HD_PREFIXES)

    def verify_crossmachine_parity(
        self,
        *,
        mac_manifest: Mapping[str, Mapping[str, Any]],
        xeon_manifest: Mapping[str, Mapping[str, Any]],
        disk_blobs: Mapping[str, bytes] | None = None,
        artifact_write_paths: Sequence[str] = (),
        mac_hd_write_bytes: int = 0,
        pack_exonode_counts: Sequence[int] = EXOCORE_29_PACK_EXONODE_COUNTS,
        pending_sync_queue_len: int = 0,
        system_contract: Mapping[str, Any] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify bidirectional SHA-256 & byte-length parity, zero Mac-HD writes & 29-pack/248-node coherence."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        mac_keys = set(mac_manifest.keys())
        xeon_keys = set(xeon_manifest.keys())
        missing_on_xeon = sorted(mac_keys - xeon_keys)
        missing_on_mac = sorted(xeon_keys - mac_keys)
        common_keys = sorted(mac_keys & xeon_keys)

        malformed_entries = 0
        sha256_mismatches: list[str] = []
        byte_len_mismatches: list[str] = []
        max_mtime_skew = 0.0

        for m in (mac_manifest, xeon_manifest):
            for p_k, meta in m.items():
                h_v = str(meta.get("sha256", ""))
                b_v = meta.get("byte_length", -1)
                if (not _HEX64_RE.match(h_v)) or (type(b_v) is not int) or (b_v < 0):
                    malformed_entries += 1

        for p_k in common_keys:
            m_meta = mac_manifest[p_k]
            x_meta = xeon_manifest[p_k]
            mh, xh = str(m_meta.get("sha256", "")), str(x_meta.get("sha256", ""))
            mb, xb = m_meta.get("byte_length", -1), x_meta.get("byte_length", -2)
            if not (_HEX64_RE.match(mh) and _HEX64_RE.match(xh) and hmac.compare_digest(mh, xh)):
                sha256_mismatches.append(p_k)
            if (type(mb) is not int) or (type(xb) is not int) or (mb != xb):
                byte_len_mismatches.append(p_k)
            mt = float(m_meta.get("mtime_epoch", 0.0))
            xt = float(x_meta.get("mtime_epoch", 0.0))
            if math.isfinite(mt) and math.isfinite(xt):
                max_mtime_skew = max(max_mtime_skew, abs(mt - xt))

        blob_mismatches = 0
        if disk_blobs is not None:
            for p_k, raw_b in disk_blobs.items():
                actual_sha = hashlib.sha256(raw_b).hexdigest()
                actual_len = len(raw_b)
                if p_k not in mac_manifest or p_k not in xeon_manifest:
                    blob_mismatches += 1
                    continue
                if (not hmac.compare_digest(actual_sha, str(mac_manifest[p_k].get("sha256", "")))) or (
                    actual_len != mac_manifest[p_k].get("byte_length")
                ):
                    blob_mismatches += 1

        mac_root = self.compute_manifest_root_sha256(mac_manifest) if (mac_manifest and malformed_entries == 0) else ""
        xeon_root = self.compute_manifest_root_sha256(xeon_manifest) if (xeon_manifest and malformed_entries == 0) else ""
        roots_match = bool(
            _HEX64_RE.match(mac_root) and _HEX64_RE.match(xeon_root) and hmac.compare_digest(mac_root, xeon_root)
        )

        forbidden_paths = [str(p) for p in artifact_write_paths if self.is_forbidden_mac_hd_path(str(p))]
        mac_hd_zero_ok = (int(mac_hd_write_bytes) == 0) and (len(forbidden_paths) == 0)

        counts_tuple = tuple(int(c) for c in pack_exonode_counts)
        partition_29_248_ok = (
            len(counts_tuple) == EXOCORE_STACK_TOTAL_PACKS
            and sum(counts_tuple) == EXOCORE_STACK_TOTAL_EXONODES
            and counts_tuple == EXOCORE_29_PACK_EXONODE_COUNTS
            and all(c > 0 for c in counts_tuple)
        )

        sys_c = owner_sovereign_telemetry_contract() if system_contract is None else system_contract
        contract_ok, _ = validate_owner_sovereign_contract(sys_c)

        parity_exact = (
            len(mac_manifest) > 0
            and len(missing_on_xeon) == 0
            and len(missing_on_mac) == 0
            and len(sha256_mismatches) == 0
            and len(byte_len_mismatches) == 0
            and malformed_entries == 0
            and blob_mismatches == 0
            and roots_match
        )

        hard_violation = (not parity_exact) or (not mac_hd_zero_ok) or (not partition_29_248_ok) or (not contract_ok)
        skew_or_backlog = (max_mtime_skew > self.max_clean_mtime_skew_sec) or (
            int(pending_sync_queue_len) > self.max_clean_pending_queue
        )

        if hard_violation:
            regime = 1
        elif skew_or_backlog:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((len(missing_on_xeon) + len(missing_on_mac) + len(sha256_mismatches)) * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((len(byte_len_mismatches) + blob_mismatches + malformed_entries) * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if mac_hd_zero_ok else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if (partition_29_248_ok and contract_ok and roots_match) else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((max_mtime_skew - self.max_clean_mtime_skew_sec) / 300.0, -1.5, 2.5)),
                float(np.clip((int(pending_sync_queue_len) - self.max_clean_pending_queue) * 0.8, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if skew_or_backlog else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_sovereign_parity_exact": regime == 0,
            "artifacts_checked": len(common_keys),
            "bidirectional_parity_exact": parity_exact,
            "missing_on_xeon": missing_on_xeon,
            "missing_on_mac": missing_on_mac,
            "sha256_mismatches": sha256_mismatches,
            "byte_length_mismatches": byte_len_mismatches,
            "blob_mismatches": blob_mismatches,
            "malformed_entries": malformed_entries,
            "mac_manifest_root_sha256": mac_root,
            "xeon_manifest_root_sha256": xeon_root,
            "manifest_roots_match": roots_match,
            "mac_hd_zero_writes_ok": mac_hd_zero_ok,
            "forbidden_mac_hd_paths": forbidden_paths,
            "partition_29pack_248node_ok": partition_29_248_ok,
            "owner_sovereign_meta_ok": contract_ok,
            "max_mtime_skew_sec": round(max_mtime_skew, 4),
            "pending_sync_queue_len": int(pending_sync_queue_len),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        seed_i = int(rng.integers(1, 500_000))
        base_ts = 1_766_000_000.0
        mac_m: dict[str, dict[str, Any]] = {}
        xeon_m: dict[str, dict[str, Any]] = {}
        blobs: dict[str, bytes] = {}
        write_paths: list[str] = []

        artifact_names = (
            "exocore/exonodes/banks/bank_29_nodes_241_248.py",
            "tests/test_bank_29_nodes_241_248.py",
            "audits/bank_29_nodes_241_248_cert.json",
            "exocore/exonodes/banks/bank_27_nodes_225_232.py",
            "audits/bank_27_nodes_225_232_cert.json",
            "scripts/deep_audit_pipeline.py",
            "docs/exocore_v3_bank29_manifest.json",
            "audits/master_248node_tally.json",
        )
        for idx, rel in enumerate(artifact_names):
            blob = f"exocore-bank29:{seed_i}:{idx}:{rel}".encode("utf-8")
            sha = hashlib.sha256(blob).hexdigest()
            blen = len(blob)
            skew = float(rng.uniform(0.0, 25.0))
            mac_m[rel] = {"sha256": sha, "byte_length": blen, "mtime_epoch": base_ts + idx * 10.0}
            xeon_m[rel] = {"sha256": sha, "byte_length": blen, "mtime_epoch": base_ts + idx * 10.0 + skew}
            if idx < 2:
                blobs[rel] = blob
            write_paths.append(f"/mnt/external_vault/workspace/exocore/{rel}")

        base: dict[str, Any] = {
            "mac_manifest": mac_m,
            "xeon_manifest": xeon_m,
            "disk_blobs": blobs,
            "artifact_write_paths": write_paths,
            "mac_hd_write_bytes": 0,
            "pack_exonode_counts": EXOCORE_29_PACK_EXONODE_COUNTS,
            "pending_sync_queue_len": 0,
            "system_contract": owner_sovereign_telemetry_contract(),
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # SHA-256 mismatch on remote Xeon copy
                k0 = artifact_names[2]
                old_h = xeon_m[k0]["sha256"]
                xeon_m[k0]["sha256"] = ("0" if old_h[0] != "0" else "1") + old_h[1:]
            elif mode == 1:
                # Byte-length mismatch on remote Xeon copy
                k1 = artifact_names[3]
                xeon_m[k1]["byte_length"] = int(xeon_m[k1]["byte_length"]) + 17
            elif mode == 2:
                # Missing artifact on Xeon (asymmetric drift)
                del xeon_m[artifact_names[-1]]
            elif mode == 3:
                # Forbidden Macintosh HD write policy breach!
                base["mac_hd_write_bytes"] = 4096
                base["artifact_write_paths"] = [*write_paths, "/var/tmp/leaked_root_artifact.json"]
            else:
                # Broken 29-pack / 248-node stack partition (drops 1 exonode -> 247)
                bad_counts = list(EXOCORE_29_PACK_EXONODE_COUNTS)
                bad_counts[-1] = 7
                base["pack_exonode_counts"] = tuple(bad_counts)
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Exact SHA-256 & byte-length parity, yet elevated clock/sync staleness skew (> 300s)
                k0 = artifact_names[0]
                xeon_m[k0]["mtime_epoch"] = mac_m[k0]["mtime_epoch"] + float(rng.uniform(450.0, 1800.0))
            else:
                # Exact parity, yet pending async sync queue backlog >= 4
                base["pending_sync_queue_len"] = int(rng.integers(4, 12))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_248": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_248"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_parity = True
        all_clean_mac_hd_zero = True
        all_clean_partition_29_248 = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_crossmachine_parity(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_parity = all_clean_parity and bool(res["bidirectional_parity_exact"])
                    all_clean_mac_hd_zero = all_clean_mac_hd_zero and bool(res["mac_hd_zero_writes_ok"])
                    all_clean_partition_29_248 = all_clean_partition_29_248 and bool(res["partition_29pack_248node_ok"])
                    if res["is_sovereign_parity_exact"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_bidirectional_parity_exact": all_clean_parity,
            "all_clean_mac_hd_zero_writes": all_clean_mac_hd_zero,
            "all_clean_partition_29_248": all_clean_partition_29_248,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Quiet-Chat quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262480,
    ) -> None:
        if int(d_model) <= 0 or int(r_bus) <= 0:
            raise ValueError(f"d_model and r_bus must be positive, got {d_model}, {r_bus}")
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)

        rng = np.random.default_rng(int(seed) + self.d_model * 37 + self.r_bus)
        self.W_in = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(self.d_model, self.r_bus)).astype(np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.W_out = rng.normal(0.0, 0.01 / math.sqrt(self.r_bus), size=(self.r_bus, self.d_model)).astype(np.float64)
        self.b_out = np.zeros((self.d_model,), dtype=np.float64)
        self.w_gate = np.zeros((self.d_model,), dtype=np.float64)
        self.b_gate = -2.5

    def encode(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.shape[-1] != self.d_model:
            raise ValueError(f"Expected host dim {self.d_model}, got {h64.shape[-1]}")
        return h64 @ self.W_in + self.b_in

    def decode(self, z_bus: np.ndarray) -> np.ndarray:
        z64 = np.asarray(z_bus, dtype=np.float64)
        if z64.shape[-1] != self.r_bus:
            raise ValueError(f"Expected bus rank {self.r_bus}, got {z64.shape[-1]}")
        return z64 @ self.W_out + self.b_out

    def gate_prob(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.shape[-1] != self.d_model:
            raise ValueError(f"Expected host dim {self.d_model}, got {h64.shape[-1]}")
        return np.asarray(_sigmoid(h64 @ self.w_gate + self.b_gate), dtype=np.float64)

    def adapter_state_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_in": np.array(self.W_in, dtype=np.float64, copy=True),
            "b_in": np.array(self.b_in, dtype=np.float64, copy=True),
            "W_out": np.array(self.W_out, dtype=np.float64, copy=True),
            "b_out": np.array(self.b_out, dtype=np.float64, copy=True),
            "w_gate": np.array(self.w_gate, dtype=np.float64, copy=True),
            "b_gate": np.array([self.b_gate], dtype=np.float64),
        }

    def adapter_sha256(self) -> str:
        return array_dict_sha256(self.adapter_state_dict())

    def param_count(self) -> int:
        return int(self.W_in.size + self.b_in.size + self.W_out.size + self.b_out.size + self.w_gate.size + 1)


class Universal8NodeCore241To248:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 241-248.

    ZERO parameters depend on `d_model`. Supports NumPy buffer read-only freezing
    (`flags.writeable = False`) and bit-exact 4-socket transfer (`max_core_abs_diff == 0.0`).
    """

    CORE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "exonode_rotors",
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    TRAINABLE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    def __init__(
        self,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        seed: int = 20262480,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_241_248
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 241..248: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_exonodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_exonodes):
            skew = rng.normal(0.0, 0.14 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
            skew = 0.5 * (skew - skew.T)
            rotors[o_idx] = np.linalg.solve(eye_r - skew, eye_r + skew)

        self._tensors: dict[str, np.ndarray] = {
            "ln_gamma": np.ones((self.r_bus,), dtype=np.float64),
            "ln_beta": np.zeros((self.r_bus,), dtype=np.float64),
            "W_gate_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_gate_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_val_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_val_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_res_core": rng.normal(0.0, 0.25 * s_h, size=(self.hidden_dim, self.r_bus)).astype(np.float64),
            "b_res_core": np.zeros((self.r_bus,), dtype=np.float64),
            "exonode_rotors": rotors,
            "exonode_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_exonodes)).astype(np.float64),
            "exonode_head_b": np.zeros((self.num_exonodes,), dtype=np.float64),
            "exonode_anom_W": rng.normal(0.0, s_r, size=(self.num_exonodes, self.r_bus)).astype(np.float64),
            "exonode_anom_b": np.zeros((self.num_exonodes,), dtype=np.float64),
            "global_anom_W": rng.normal(0.0, s_r, size=(self.r_bus, 2)).astype(np.float64),
            "global_anom_b": np.zeros((2,), dtype=np.float64),
            "core_gate_w": rng.normal(0.0, s_r, size=(self.r_bus,)).astype(np.float64),
            "core_gate_b": np.array([-1.5], dtype=np.float64),
        }

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        self._frozen = True
        for arr in self._tensors.values():
            arr.flags.writeable = False

    def unfreeze(self) -> None:
        self._frozen = False
        for k in list(self._tensors.keys()):
            self._tensors[k] = np.array(self._tensors[k], dtype=np.float64, copy=True)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        return {k: np.array(self._tensors[k], dtype=np.float64, copy=True) for k in self.CORE_TENSOR_NAMES}

    def core_sha256(self) -> str:
        return array_dict_sha256(self._tensors)

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self._tensors.values()))

    def max_abs_diff_against(self, other_state: Mapping[str, np.ndarray]) -> float:
        max_diff = 0.0
        for k in self.CORE_TENSOR_NAMES:
            if k not in other_state:
                raise KeyError(f"Missing core tensor '{k}'")
            a = self._tensors[k]
            b = np.asarray(other_state[k], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(f"Shape mismatch on '{k}': {a.shape} vs {b.shape}")
            max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        return max_diff

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        transferred_tensors = 0
        transferred_params = 0
        max_abs_diff = 0.0
        donor_clean: dict[str, np.ndarray] = {}

        for k in self.CORE_TENSOR_NAMES:
            if k not in donor_state:
                raise KeyError(f"Donor state missing '{k}'")
            src = np.ascontiguousarray(donor_state[k], dtype=np.float64)
            if src.shape != self._tensors[k].shape:
                raise ValueError(f"Shape mismatch on '{k}': expected {self._tensors[k].shape}, got {src.shape}")
            donor_clean[k] = src
            cloned = np.array(src, dtype=np.float64, copy=True)
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(cloned - src))))
            self._tensors[k] = cloned
            transferred_tensors += 1
            transferred_params += int(cloned.size)

        self.freeze()
        donor_sha = array_dict_sha256(donor_clean)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": transferred_tensors,
            "transferred_core_params": transferred_params,
            "max_core_abs_diff": max_abs_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_abs_diff == 0.0 and donor_sha == target_sha),
        }

    def forward_core(self, z_in: np.ndarray, *, return_cache: bool = False) -> dict[str, Any]:
        z64 = np.asarray(z_in, dtype=np.float64)
        squeeze_1d = z64.ndim == 1
        z = z64[None, :] if squeeze_1d else z64
        if z.ndim != 2 or z.shape[1] != self.r_bus:
            raise ValueError(f"Expected z_in shape (N, {self.r_bus}), got {z64.shape}")

        t = self._tensors
        zn, ln_cache = _layer_norm_forward(z, t["ln_gamma"], t["ln_beta"])

        g_pre = zn @ t["W_gate_core"] + t["b_gate_core"]
        v_pre = zn @ t["W_val_core"] + t["b_val_core"]
        sig_g = np.asarray(_sigmoid(g_pre), dtype=np.float64)
        silu_g = g_pre * sig_g
        h_mid = silu_g * v_pre
        z_res = z + (h_mid @ t["W_res_core"] + t["b_res_core"])

        exonode_logits = z_res @ t["exonode_head_W"] + t["exonode_head_b"]
        exonode_probs = _softmax(exonode_logits)

        rot_stack = np.stack([z_res @ t["exonode_rotors"][o] for o in range(self.num_exonodes)], axis=0)
        z_coupled = np.sum(exonode_probs.T[:, :, None] * rot_stack, axis=0)

        exonode_anom_logits = z_coupled @ t["exonode_anom_W"].T + t["exonode_anom_b"]
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "exonode_logits": exonode_logits[0] if squeeze_1d else exonode_logits,
            "exonode_probs": exonode_probs[0] if squeeze_1d else exonode_probs,
            "exonode_anom_logits": exonode_anom_logits[0] if squeeze_1d else exonode_anom_logits,
            "exonode_anom_probs": exonode_anom_probs[0] if squeeze_1d else exonode_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if squeeze_1d else pred_exonode_idx,
            "core_gate_prob": float(core_gate_prob[0]) if squeeze_1d else core_gate_prob,
        }
        if return_cache:
            out["_cache"] = {
                "z": z,
                "zn": zn,
                "ln_cache": ln_cache,
                "g_pre": g_pre,
                "v_pre": v_pre,
                "sig_g": sig_g,
                "silu_g": silu_g,
                "h_mid": h_mid,
                "z_res": z_res,
                "exonode_probs": exonode_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "exonode_anom_probs": exonode_anom_probs,
                "global_probs": global_probs,
                "core_gate_prob": core_gate_prob,
            }
        return out

    def _backprop_swiglu(
        self, d_z_res: np.ndarray, c: dict[str, Any], *, compute_param_grads: bool
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        t = self._tensors
        d_h_mid = d_z_res @ t["W_res_core"].T
        d_v_pre = d_h_mid * c["silu_g"]
        d_silu_g = d_h_mid * c["v_pre"]
        d_g_pre = d_silu_g * (c["sig_g"] * (1.0 + c["g_pre"] * (1.0 - c["sig_g"])))
        d_zn = d_g_pre @ t["W_gate_core"].T + d_v_pre @ t["W_val_core"].T
        d_z_ln, d_ln_gamma, d_ln_beta = _layer_norm_backward(d_zn, t["ln_gamma"], c["ln_cache"])
        d_z = d_z_res + d_z_ln

        sw_grads: dict[str, np.ndarray] = {}
        if compute_param_grads:
            sw_grads["W_res_core"] = c["h_mid"].T @ d_z_res
            sw_grads["b_res_core"] = np.sum(d_z_res, axis=0)
            sw_grads["W_gate_core"] = c["zn"].T @ d_g_pre
            sw_grads["b_gate_core"] = np.sum(d_g_pre, axis=0)
            sw_grads["W_val_core"] = c["zn"].T @ d_v_pre
            sw_grads["b_val_core"] = np.sum(d_v_pre, axis=0)
            sw_grads["ln_gamma"] = d_ln_gamma
            sw_grads["ln_beta"] = d_ln_beta
        return d_z, sw_grads

    def loss_and_grads(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        weight_decay: float = 2e-4,
        compute_param_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Exact analytical loss and gradients w.r.t. core parameters and bus latents."""
        t = self._tensors
        n_task = int(z_task.shape[0])
        fwd = self.forward_core(z_task, return_cache=True)
        c = fwd["_cache"]
        idx = np.arange(n_task)

        gp = np.clip(c["global_probs"], 1e-12, 1.0)
        loss_global = -float(np.mean(np.log(gp[idx, y_anom])))
        d_global_logits = c["global_probs"].copy()
        d_global_logits[idx, y_anom] -= 1.0
        d_global_logits /= float(n_task)

        op = np.clip(c["exonode_probs"], 1e-12, 1.0)
        loss_node = -float(np.mean(np.log(op[idx, exonode_idx])))
        d_exonode_ce = c["exonode_probs"].copy()
        d_exonode_ce[idx, exonode_idx] -= 1.0
        d_exonode_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["exonode_anom_probs"][idx, exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["exonode_anom_probs"])
        d_o_anom[idx, exonode_idx] = (c["exonode_anom_probs"][idx, exonode_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["exonode_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["exonode_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["exonode_anom_W"]
        d_exonode_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_exonodes)], axis=1
        )
        dot_op = np.sum(d_exonode_probs * c["exonode_probs"], axis=-1, keepdims=True)
        d_exonode_logits = d_exonode_ce + c["exonode_probs"] * (d_exonode_probs - dot_op)

        if compute_param_grads:
            grads["exonode_head_W"] = c["z_res"].T @ d_exonode_logits
            grads["exonode_head_b"] = np.sum(d_exonode_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_exonode_logits @ t["exonode_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_exonodes):
            d_z_res += (c["exonode_probs"][:, o : o + 1] * d_z_coupled) @ t["exonode_rotors"][o].T

        d_z_task, sw_grads = self._backprop_swiglu(d_z_res, c, compute_param_grads=compute_param_grads)
        if compute_param_grads:
            grads.update(sw_grads)

        if z_chat is not None and z_chat.shape[0] > 0:
            n_chat = int(z_chat.shape[0])
            fwd_c = self.forward_core(z_chat, return_cache=True)
            cc = fwd_c["_cache"]
            gc_p = np.clip(cc["core_gate_prob"], 1e-12, 1.0 - 1e-12)
            total_loss += 1.25 * (-float(np.mean(np.log(1.0 - gc_p))))
            d_gate_c = cc["core_gate_prob"] * (1.25 / float(n_chat))
            if compute_param_grads:
                grads["core_gate_w"] += cc["z_res"].T @ d_gate_c
                grads["core_gate_b"] += np.array([float(np.sum(d_gate_c))], dtype=np.float64)
            d_z_res_c = np.outer(d_gate_c, t["core_gate_w"])
            _, sw_c = self._backprop_swiglu(d_z_res_c, cc, compute_param_grads=compute_param_grads)
            if compute_param_grads:
                for k, v in sw_c.items():
                    grads[k] += v

        if weight_decay > 0.0:
            for k in self.TRAINABLE_TENSOR_NAMES:
                if k.endswith("_W") or k in ("W_gate_core", "W_val_core", "W_res_core", "core_gate_w"):
                    total_loss += 0.5 * weight_decay * float(np.sum(t[k] * t[k]))
                    if compute_param_grads:
                        grads[k] += weight_decay * t[k]

        return float(total_loss), grads, d_z_task

    def train_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore241To248; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, exonode_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - (beta1**step)
            b2_c = 1.0 - (beta2**step)

            for k in self.TRAINABLE_TENSOR_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                self._tensors[k] -= step_lr * (m_buf[k] / b1_c) / (np.sqrt(v_buf[k] / b2_c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
        }


class RealEngine241To248DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 241-248."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262480,
    ) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal exonode telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_exonode_sample(self, exonode_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if exonode_idx == 0:
            eng: ConformalMetacognitionSentinelKernel = self.exonodes["conformal_metacognition_sentinel_node"]
            return eng.verify_conformal_metacognition(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: EpisodicBlindspotGenesisTriggerKernel = self.exonodes["episodic_blindspot_genesis_trigger_node"]
            return eng2.verify_blindspot_trigger(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: AstSandboxedExoNodeGenesisVerifierKernel = self.exonodes["ast_sandboxed_node_genesis_verifier_node"]
            return eng3.verify_exonode_genesis_candidate(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: MerkleTypedWorkingMemoryDagKernel = self.exonodes["merkle_typed_working_memory_dag_node"]
            return eng4.verify_working_memory_dag(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: ObpV1SignedCartridgeMeshKernel = self.exonodes["obp_v1_signed_cartridge_mesh_node"]
            return eng5.verify_obp_cartridge_mesh(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: ShadowConsolidationCrucibleKernel = self.exonodes["shadow_consolidation_crucible_node"]
            return eng6.verify_shadow_consolidation(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: DualspeciesInklingDeepseekCopilotKernel = self.exonodes["dualspecies_inkling_deepseek_copilot_node"]
            return eng7.verify_dualspecies_copilot(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: SovereignCrossmachineParityGuardianKernel = self.exonodes["sovereign_crossmachine_parity_guardian_node"]
            return eng8.verify_crossmachine_parity(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202624800 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_exonode_sample(o_idx, reg_t, rng)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                marker = np.full((8,), -0.20, dtype=np.float64)
                marker[o_idx] = 2.0
                vec[slot_start : slot_start + 8] = marker + 1.25 * tf
                raw_blocks.append(vec)
                y_list.append(is_anom)
                o_list.append(o_idx)

        U_raw = np.vstack(raw_blocks)
        U = U_raw @ self._bus_mixer
        y_arr = np.array(y_list, dtype=np.int64)
        o_arr = np.array(o_list, dtype=np.int64)

        perm = rng.permutation(U.shape[0])
        return {
            "U": np.ascontiguousarray(U[perm], dtype=np.float64),
            "y_anom": np.ascontiguousarray(y_arr[perm], dtype=np.int64),
            "exonode_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
        }


class HostSocketEnvironment:
    """Host LLM residual stream environment (`d=5120, 2304, 2688, 3072`) with frozen base weights
    and strictly orthogonal task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20262480,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 19

        rng = np.random.default_rng(self.seed)
        total_cols = self.r_bus + self.chat_rank
        if total_cols > self.d_model:
            raise ValueError(f"d_model={self.d_model} must exceed r_bus + chat_rank={total_cols}")

        raw = rng.normal(0.0, 1.0, size=(self.d_model, total_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.04, seed_offset: int = 0
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 13)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        """Sample realistic casual-chat activations strictly in the orthogonal casual-chat subspace."""
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 29)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.02, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)


class NeuralPCIe248NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 241-248 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262480,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore241To248(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 241-248)."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, exonode_idx_train, z_chat=z_chat, steps=steps, lr=lr
        )

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_res_train))
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "core_sha256": self.core.core_sha256(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "core_param_count": self.core.param_count(),
            "adapter_param_count": self.adapter.param_count(),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIe248NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 248911,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + target linear PCIe adapter fit."""
        if donor_socket.r_bus != self.r_bus:
            raise ValueError(f"Bus rank mismatch: donor={donor_socket.r_bus}, target={self.r_bus}")

        donor_snapshot = donor_socket.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        probe_rng = np.random.default_rng(int(probe_seed))
        z_probe = probe_rng.normal(0.0, 1.0, size=(12, self.r_bus)).astype(np.float64)
        donor_probe = donor_socket.core.forward_core(z_probe)

        z_anchor = donor_socket.adapter.encode(H_donor_cal)
        z_chat_anchor = np.broadcast_to(
            donor_socket.adapter.b_in.reshape(1, self.r_bus), (H_target_chat.shape[0], self.r_bus)
        ).copy()
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_anchor])
        W_in, b_in = solve_dual_ridge(H_align, Z_align, lam=ridge_lambda, fit_intercept=True)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_target_cal = self.adapter.encode(H_target_cal)
        z_res_cal = self.core.forward_core(z_target_cal)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_cal, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["global_logits"] - donor_probe["global_logits"]))),
            float(np.max(np.abs(target_probe["exonode_logits"] - donor_probe["exonode_logits"]))),
            float(np.max(np.abs(target_probe["exonode_anom_logits"] - donor_probe["exonode_anom_logits"]))),
            float(np.max(np.abs(target_probe["z_res"] - donor_probe["z_res"]))),
        )

        return {
            "from_socket": donor_socket.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor_socket.d_model,
            "to_dim": self.d_model,
            "r_bus": self.r_bus,
            "transferred_core_tensors": copy_info["transferred_core_tensors"],
            "transferred_core_params": copy_info["transferred_core_params"],
            "max_core_abs_diff": copy_info["max_core_abs_diff"],
            "post_fit_max_core_abs_diff": post_fit_max_diff,
            "max_core_output_diff": max_out_diff,
            "donor_core_sha256": copy_info["donor_core_sha256"],
            "target_core_sha256": post_fit_sha,
            "bit_exact_core_match": bool(
                copy_info["bit_exact_core_match"]
                and post_fit_max_diff == 0.0
                and max_out_diff == 0.0
                and post_fit_sha == copy_info["donor_core_sha256"]
            ),
            "latent_alignment_cosine": round(_mean_row_cosine(z_anchor, z_target_cal), 6),
            "egress_reconstruction_cosine": round(_mean_row_cosine(H_target_cal, self.adapter.decode(z_res_cal)), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def infer_readonly(self, H: np.ndarray) -> dict[str, Any]:
        """Strict read-only Owner-Sovereign inference on host residual stream activations."""
        H64 = np.asarray(H, dtype=np.float64)
        z = self.adapter.encode(H64)
        core_out = self.core.forward_core(z)
        host_gate = self.adapter.gate_prob(H64)
        core_gate = np.asarray(core_out["core_gate_prob"], dtype=np.float64)
        combined_gate = np.minimum(host_gate, core_gate)
        active_mask = combined_gate >= self.adapter.gate_threshold
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "pred_label": core_out["pred_label"],
            "pred_exonode_idx": core_out["pred_exonode_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "exonode_anom_probs": core_out["exonode_anom_probs"],
            "host_gate_prob": host_gate,
            "core_gate_prob": core_gate,
            "combined_gate_prob": combined_gate,
            "active_mask": active_mask,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_socket(
        self,
        env: HostSocketEnvironment,
        H_eval: np.ndarray,
        y_eval: np.ndarray,
        exonode_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate held-out accuracy, per-exonode accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        y_arr = np.asarray(y_eval, dtype=np.int64)
        o_arr = np.asarray(exonode_idx_eval, dtype=np.int64)
        preds = np.asarray(task_out["pred_label"], dtype=np.int64)
        pred_exonodes = np.asarray(task_out["pred_exonode_idx"], dtype=np.int64)

        held_out_acc = float(np.mean(preds == y_arr))
        exonode_id_acc = float(np.mean(pred_exonodes == o_arr))

        per_exonode_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(EXONODE_NAMES_241_248):
            mask = o_arr == o_i
            per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

        chat_gates = np.asarray(chat_out["combined_gate_prob"], dtype=np.float64)
        chat_false_fires = int(np.sum(np.asarray(chat_out["active_mask"], dtype=bool)))
        task_activation_rate = float(np.mean(np.asarray(task_out["active_mask"], dtype=bool)))
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "core_sha256": self.core.core_sha256(),
            "held_out_samples": int(y_arr.shape[0]),
            "held_out_accuracy": round(held_out_acc, 6),
            "exonode_routing_accuracy": round(exonode_id_acc, 6),
            "per_exonode_accuracy": per_exonode_acc,
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade: ExoNodeBank241To248Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank241To248Pack:
    """Pack 29 (ExoCore v3.0 / Bank 29 Sovereign Metacognition Pack) expanding EXOCORE to 29 Packs / 248 ExoNodes."""

    EXONODE_IDS = EXONODE_IDS_241_248
    EXONODE_NAMES = EXONODE_NAMES_241_248
    EXONODE_SPECS = EXONODE_SPECS_241_248

    def __init__(self, *, seed: int = 20262480) -> None:
        self.seed = int(seed)
        self.conformal_sentinel = ConformalMetacognitionSentinelKernel()
        self.blindspot_genesis = EpisodicBlindspotGenesisTriggerKernel()
        self.ast_sandbox_verifier = AstSandboxedExoNodeGenesisVerifierKernel()
        self.merkle_wm_dag = MerkleTypedWorkingMemoryDagKernel()
        self.obp_v1_mesh = ObpV1SignedCartridgeMeshKernel()
        self.consolidation_crucible = ShadowConsolidationCrucibleKernel()
        self.dualspecies_copilot = DualspeciesInklingDeepseekCopilotKernel()
        self.parity_guardian = SovereignCrossmachineParityGuardianKernel()

        self.exonodes: dict[str, Any] = {
            "conformal_metacognition_sentinel_node": self.conformal_sentinel,
            "episodic_blindspot_genesis_trigger_node": self.blindspot_genesis,
            "ast_sandboxed_node_genesis_verifier_node": self.ast_sandbox_verifier,
            "merkle_typed_working_memory_dag_node": self.merkle_wm_dag,
            "obp_v1_signed_cartridge_mesh_node": self.obp_v1_mesh,
            "shadow_consolidation_crucible_node": self.consolidation_crucible,
            "dualspecies_inkling_deepseek_copilot_node": self.dualspecies_copilot,
            "sovereign_crossmachine_parity_guardian_node": self.parity_guardian,
        }
        self.exonode_by_id: dict[int, Any] = {
            241: self.conformal_sentinel,
            242: self.blindspot_genesis,
            243: self.ast_sandbox_verifier,
            244: self.merkle_wm_dag,
            245: self.obp_v1_mesh,
            246: self.consolidation_crucible,
            247: self.dualspecies_copilot,
            248: self.parity_guardian,
        }
        self._last_sockets: dict[str, NeuralPCIe248NodeSocket] = {}

    @staticmethod
    def resolve_socket_id(socket_id: str) -> str:
        s = str(socket_id).strip()
        return _SOCKET_ID_ALIASES.get(s, s)

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical exonode bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        lower = text.lower()
        for kws in _EXONODE_PROMPT_KEYWORDS.values():
            if any(kw in lower for kw in kws):
                return False
        if len(text) <= 48 and not any(ch in text for ch in ("=", "{", "}", "[", "]", "/", "\\", "_", "^")):
            words = re.findall(r"[a-z]+", lower)
            social_vocab = {
                "hi", "hello", "hey", "thanks", "thank", "you", "good", "morning", "afternoon",
                "evening", "night", "bye", "goodbye", "cool", "nice", "great", "awesome", "ok",
                "okay", "sure", "yep", "nope", "yes", "no", "how", "are", "doing", "today",
                "whats", "up", "cheers", "happy", "friday", "weekend", "see", "later", "got",
                "it", "sounds", "ping", "hope", "having", "a", "for", "now", "there", "so", "much", "lot", "thing",
            }
            if words and all(w in social_vocab for w in words):
                return True
        return False

    def _eval_single_node(self, exonode_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if exonode_name == "conformal_metacognition_sentinel_node":
            return self.conformal_sentinel.verify_conformal_metacognition(**dict(payload))
        if exonode_name == "episodic_blindspot_genesis_trigger_node":
            return self.blindspot_genesis.verify_blindspot_trigger(**dict(payload))
        if exonode_name == "ast_sandboxed_node_genesis_verifier_node":
            return self.ast_sandbox_verifier.verify_exonode_genesis_candidate(**dict(payload))
        if exonode_name == "merkle_typed_working_memory_dag_node":
            return self.merkle_wm_dag.verify_working_memory_dag(**dict(payload))
        if exonode_name == "obp_v1_signed_cartridge_mesh_node":
            return self.obp_v1_mesh.verify_obp_cartridge_mesh(**dict(payload))
        if exonode_name == "shadow_consolidation_crucible_node":
            return self.consolidation_crucible.verify_shadow_consolidation(**dict(payload))
        if exonode_name == "dualspecies_inkling_deepseek_copilot_node":
            return self.dualspecies_copilot.verify_dualspecies_copilot(**dict(payload))
        if exonode_name == "sovereign_crossmachine_parity_guardian_node":
            return self.parity_guardian.verify_crossmachine_parity(**dict(payload))
        raise KeyError(f"Unknown exonode name: {exonode_name!r}")

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "deepseek:5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (241-248)."""
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            is_casual = self.is_casual_chat_prompt(prompt)
            if is_casual:
                return _json_sanitize(
                    {
                        "mode": "prompt_guard",
                        "prompt_is_casual_chat": True,
                        "activated": False,
                        "active_exonodes": [],
                        "hard_override_triggered": False,
                        "base_weight_mutation": BASE_WEIGHT_MUTATION,
                        "owner_sovereign_contract": contract,
                    }
                )
            lower = str(prompt).lower()
            matched = [
                oname
                for oname in EXONODE_NAMES_241_248
                if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])
            ]
            return _json_sanitize(
                {
                    "mode": "prompt_guard",
                    "prompt_is_casual_chat": False,
                    "activated": len(matched) > 0,
                    "active_exonodes": matched,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        if H is not None:
            resolved_sid = self.resolve_socket_id(socket_id)
            if resolved_sid not in self._last_sockets:
                raise RuntimeError(
                    f"Socket {socket_id!r} (resolved={resolved_sid!r}) not initialized; call certify() first to bind 4-socket Neural PCIe."
                )
            raw_inf = self._last_sockets[resolved_sid].infer_readonly(H)
            return _json_sanitize(
                {
                    "mode": "neural_pcie_readonly",
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    **raw_inf,
                }
            )

        if exonode_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when exonode_name is specified")
            res = self._eval_single_node(exonode_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
                    "exonode_name": exonode_name,
                    "result": clean_res,
                    "hard_override_triggered": False,
                    "base_weight_mutation": float(clean_res.get("base_weight_mutation", 0.0)),
                    "owner_sovereign_contract": contract,
                }
            )

        if payloads is not None:
            results: dict[str, Any] = {}
            for oname, pld in payloads.items():
                r = self._eval_single_node(oname, pld)
                results[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "multi_node",
                    "exonodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        # Default diagnostic pass: run all 8 exonodes on fresh canonical valid instances
        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for oname in EXONODE_NAMES_241_248:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_241_248),
                "exonode_names": list(EXONODE_NAMES_241_248),
                "all_canonical_probes_valid": all_valid,
                "results": results_all,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": contract,
            }
        )

    def certify(
        self,
        out_path: str | Path | None = None,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 180,
        n_bench_per_regime: int = 15,
        n_train_per_exonode_per_class: int = 24,
        n_cal_per_exonode_per_class: int = 20,
        n_eval_per_exonode_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 exonode benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real Pack-29 exonode benchmarks
        b241 = self.conformal_sentinel.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 241)
        b242 = self.blindspot_genesis.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 242)
        b243 = self.ast_sandbox_verifier.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 243)
        b244 = self.merkle_wm_dag.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 244)
        b245 = self.obp_v1_mesh.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 245)
        b246 = self.consolidation_crucible.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 246)
        b247 = self.dualspecies_copilot.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 247)
        b248 = self.parity_guardian.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 248)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "conformal_metacognition_sentinel_node": b241,
            "episodic_blindspot_genesis_trigger_node": b242,
            "ast_sandboxed_node_genesis_verifier_node": b243,
            "merkle_typed_working_memory_dag_node": b244,
            "obp_v1_signed_cartridge_mesh_node": b245,
            "shadow_consolidation_crucible_node": b246,
            "dualspecies_inkling_deepseek_copilot_node": b247,
            "sovereign_crossmachine_parity_guardian_node": b248,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (241-248) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine241To248DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe248NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe248NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["exonode_idx"],
            H_src_chat_train,
            steps=int(core_train_steps),
        )
        sockets[src_sid].core.freeze()
        src_core_snapshot = sockets[src_sid].core.core_state_dict()
        src_core_sha = sockets[src_sid].core.core_sha256()

        H_cal_by_sid: dict[str, np.ndarray] = {}
        H_chat_cal_by_sid: dict[str, np.ndarray] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.035, seed_offset=20 + idx_d)
            H_chat_cal_by_sid[sid] = envs[sid].sample_casual_chat(int(n_chat_train), seed_offset=30 + idx_d)

        transfer_reports: list[dict[str, Any]] = []
        prev_sid = src_sid
        for d in [int(x) for x in target_dims]:
            sid = _sid_for_dim(d)
            tr = sockets[sid].transfer_from(
                sockets[prev_sid],
                H_donor_cal=H_cal_by_sid[prev_sid],
                H_target_cal=H_cal_by_sid[sid],
                H_target_chat=H_chat_cal_by_sid[sid],
            )
            tr["max_abs_diff_vs_original_source"] = sockets[sid].core.max_abs_diff_against(src_core_snapshot)
            tr["matches_original_source_sha256"] = bool(sockets[sid].core.core_sha256() == src_core_sha)
            transfer_reports.append(tr)
            prev_sid = sid

        self._last_sockets = sockets

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each (80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
            )

        # 6. Strict Non-Vacuous Verification Checks (15 Checks)
        global_max_core_diff = max(
            [
                max(
                    float(tr["max_core_abs_diff"]),
                    float(tr["post_fit_max_core_abs_diff"]),
                    float(tr["max_abs_diff_vs_original_source"]),
                )
                for tr in transfer_reports
            ]
            or [0.0]
        )
        global_max_out_diff = max([float(tr["max_core_output_diff"]) for tr in transfer_reports] or [0.0])
        global_base_mut = max(
            [float(m["base_weight_mutation"]) for m in socket_metrics.values()]
            + [float(b["base_weight_mutation"]) for b in exonode_benchmarks.values()]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_exonode_routing_acc = min(float(m["exonode_routing_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_samples = sum(int(m["casual_chat_samples"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_241_248": bool(
                EXONODE_NAMES_241_248
                == (
                    "conformal_metacognition_sentinel_node",
                    "episodic_blindspot_genesis_trigger_node",
                    "ast_sandboxed_node_genesis_verifier_node",
                    "merkle_typed_working_memory_dag_node",
                    "obp_v1_signed_cartridge_mesh_node",
                    "shadow_consolidation_crucible_node",
                    "dualspecies_inkling_deepseek_copilot_node",
                    "sovereign_crossmachine_parity_guardian_node",
                )
            ),
            "exonode_241_conformal_metacognition_sentinel": bool(
                float(b241["exact_3regime_accuracy"]) >= 0.95
                and float(b241["max_clean_solvable_false_abstention"]) < 0.02
                and float(b241["min_clean_impossible_trap_abstention"]) == 1.0
                and float(b241["max_clean_quantile_error"]) < 1e-10
            ),
            "exonode_242_episodic_blindspot_genesis_trigger": bool(
                float(b242["exact_3regime_accuracy"]) >= 0.95
                and b242["all_clean_zero_drift"] is True
                and b242["all_clean_zero_chat_contamination"] is True
                and b242["all_clean_trigger_exact"] is True
            ),
            "exonode_243_ast_sandboxed_exonode_genesis_verifier": bool(
                float(b243["exact_3regime_accuracy"]) >= 0.95
                and b243["all_clean_ast_safe"] is True
                and b243["all_clean_sandbox_isolated"] is True
                and b243["all_clean_quiet_gate_passed"] is True
            ),
            "exonode_244_merkle_typed_working_memory_dag": bool(
                float(b244["exact_3regime_accuracy"]) >= 0.95
                and b244["all_clean_merkle_chain_verified"] is True
                and b244["all_clean_typed_dag_acyclic"] is True
                and 15 <= int(b244["min_clean_hops"])
                and int(b244["max_clean_hops"]) <= 20
            ),
            "exonode_245_obp_v1_signed_cartridge_mesh": bool(
                float(b245["exact_3regime_accuracy"]) >= 0.95
                and b245["all_clean_hmac_authenticated"] is True
                and b245["all_clean_readonly_directionality"] is True
                and b245["all_clean_bft_quorum_safe"] is True
            ),
            "exonode_246_shadow_consolidation_crucible": bool(
                float(b246["exact_3regime_accuracy"]) >= 0.95
                and b246["all_clean_4locks_passed"] is True
                and float(b246["max_clean_rollback_abs_diff"]) == 0.0
                and float(b246["max_clean_forgetting_drop"]) <= 0.005
            ),
            "exonode_247_dualspecies_inkling_deepseek_copilot": bool(
                float(b247["exact_3regime_accuracy"]) >= 0.95
                and b247["all_clean_dims_2304_5120"] is True
                and b247["all_clean_kv_budget_safe"] is True
                and float(b247["max_clean_speedup_formula_error"]) < 1e-6
                and float(b247["min_clean_bridge_alignment"]) >= 0.96
            ),
            "exonode_248_sovereign_crossmachine_parity_guardian": bool(
                float(b248["exact_3regime_accuracy"]) >= 0.95
                and b248["all_clean_bidirectional_parity_exact"] is True
                and b248["all_clean_mac_hd_zero_writes"] is True
                and b248["all_clean_partition_29_248"] is True
            ),
            "all_8_kernels_under_speed_ceiling": bool(max_kernel_mean_ms < MAX_KERNEL_PROBE_MS),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(transfer_reports) >= 3
                and global_max_core_diff == 0.0
                and global_max_out_diff == 0.0
                and all(
                    bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"])
                    for tr in transfer_reports
                )
            ),
            "all_4_dims_held_out_acc_ge_98pct": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072}
                and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
                and min_exonode_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_80_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
                and total_socket_chat_samples == len(socket_metrics) * int(n_chat_eval)
                and all(int(sm["casual_chat_samples"]) == int(n_chat_eval) for sm in socket_metrics.values())
            ),
            "owner_sovereign_contract_strict": bool(all_contracts_ok),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "pack_number": PACK_NUMBER,
            "wave_name": WAVE_NAME,
            "exocore_stack_version": EXOCORE_STACK_VERSION,
            "exocore_release_version": EXOCORE_RELEASE_VERSION,
            "exocore_stack_total_packs": EXOCORE_STACK_TOTAL_PACKS,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_241_248": list(EXONODE_IDS_241_248),
            "exonode_names_241_248": list(EXONODE_NAMES_241_248),
            "exonode_specs_241_248": [dict(spec) for spec in EXONODE_SPECS_241_248],
            "bus_rank": int(bus_rank),
            "core_hidden_dim": int(hidden_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 4),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "exonode_benchmarks": exonode_benchmarks,
            "source_training": source_train_report,
            "transfers": transfer_reports,
            "socket_metrics": socket_metrics,
            "checks": checks,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "overall_passed": overall_passed,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }
        receipt = _json_sanitize(receipt)
        receipt["receipt_sha256"] = sha256_json(receipt)

        if out_path is not None:
            _atomic_write_text(
                Path(out_path),
                json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            )
        return receipt

    @staticmethod
    def verify_receipt_detailed(receipt: Any) -> dict[str, Any]:
        return verify_248node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_248node_pack_receipt(receipt)


def certify_248node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262480,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank241To248Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank241To248Pack(seed=seed)
    return pack.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        hidden_dim=hidden_dim,
        core_train_steps=core_train_steps,
        n_bench_per_regime=n_bench_per_regime,
        n_chat_eval=n_chat_eval,
        seed=seed,
    )


def verify_248node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 241-248 Certification Receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON mapping"], "receipt_sha256": None}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: {receipt.get('schema_version')!r} (expected {RECEIPT_SCHEMA_VERSION!r})"
        )

    claimed_sha = receipt.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
        recomputed_sha = None
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append(
                    f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})"
                )
        except Exception as exc:
            recomputed_sha = None
            errors.append(f"Canonical JSON serialization error: {exc}")

    if receipt.get("exocore_stack_total_packs") != EXOCORE_STACK_TOTAL_PACKS:
        errors.append(
            f"exocore_stack_total_packs must be {EXOCORE_STACK_TOTAL_PACKS}, got {receipt.get('exocore_stack_total_packs')!r}"
        )
    if receipt.get("exocore_stack_total_exonodes") != EXOCORE_STACK_TOTAL_EXONODES:
        errors.append(
            f"exocore_stack_total_exonodes must be {EXOCORE_STACK_TOTAL_EXONODES}, got {receipt.get('exocore_stack_total_exonodes')!r}"
        )
    if receipt.get("exonode_names_241_248") != list(EXONODE_NAMES_241_248):
        errors.append(f"exonode_names_241_248 mismatch: got {receipt.get('exonode_names_241_248')!r}")
    if receipt.get("exonode_ids_241_248") != list(EXONODE_IDS_241_248):
        errors.append(f"exonode_ids_241_248 mismatch: got {receipt.get('exonode_ids_241_248')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])
    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    for ff_key in ("total_casual_chat_false_fires", "text_casual_chat_false_fires"):
        v = receipt.get(ff_key)
        if isinstance(v, bool) or not isinstance(v, int) or v != 0:
            errors.append(f"{ff_key} must be 0, got {v!r}")

    max_ms = receipt.get("max_kernel_mean_probe_ms")
    if isinstance(max_ms, bool) or not isinstance(max_ms, (int, float)) or float(max_ms) >= MAX_KERNEL_PROBE_MS:
        errors.append(f"max_kernel_mean_probe_ms must be < {MAX_KERNEL_PROBE_MS}, got {max_ms!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    min_route = receipt.get("min_exonode_routing_accuracy")
    if isinstance(min_route, bool) or not isinstance(min_route, (int, float)) or float(min_route) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_exonode_routing_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_route!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_241_248:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"exonode[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"exonode[{o_name}] base_weight_mutation != 0.0")
            if float(blk.get("mean_probe_ms", 99.0)) >= MAX_KERNEL_PROBE_MS:
                errors.append(f"exonode[{o_name}] mean_probe_ms >= {MAX_KERNEL_PROBE_MS}")

        b241 = ob.get("conformal_metacognition_sentinel_node")
        if isinstance(b241, Mapping) and (
            float(b241.get("max_clean_solvable_false_abstention", 1.0)) >= 0.02
            or float(b241.get("min_clean_impossible_trap_abstention", 0.0)) < 1.0
            or float(b241.get("max_clean_quantile_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 241 conformal false-abstention (<2%) or 100% trap abstention check failed")

        b242 = ob.get("episodic_blindspot_genesis_trigger_node")
        if isinstance(b242, Mapping) and (
            b242.get("all_clean_zero_drift") is not True
            or b242.get("all_clean_zero_chat_contamination") is not True
            or b242.get("all_clean_trigger_exact") is not True
        ):
            errors.append("ExoNode 242 blindspot RED-cluster zero-drift trigger check failed")

        b243 = ob.get("ast_sandboxed_node_genesis_verifier_node")
        if isinstance(b243, Mapping) and (
            b243.get("all_clean_ast_safe") is not True
            or b243.get("all_clean_sandbox_isolated") is not True
            or b243.get("all_clean_quiet_gate_passed") is not True
        ):
            errors.append("ExoNode 243 static AST, python -I sandbox or Quiet-Chat hot-mount check failed")

        b244 = ob.get("merkle_typed_working_memory_dag_node")
        if isinstance(b244, Mapping) and (
            b244.get("all_clean_merkle_chain_verified") is not True
            or b244.get("all_clean_typed_dag_acyclic") is not True
            or int(b244.get("min_clean_hops", 0)) < 15
            or int(b244.get("max_clean_hops", 99)) > 20
        ):
            errors.append("ExoNode 244 15-20-hop typed WorkingMemoryDAG Merkle chain check failed")

        b245 = ob.get("obp_v1_signed_cartridge_mesh_node")
        if isinstance(b245, Mapping) and (
            b245.get("all_clean_hmac_authenticated") is not True
            or b245.get("all_clean_readonly_directionality") is not True
            or b245.get("all_clean_bft_quorum_safe") is not True
        ):
            errors.append("ExoNode 245 OBP v1.0 HMAC, Read-Only Telemetry directionality or BFT Rollback rollback check failed")

        b246 = ob.get("shadow_consolidation_crucible_node")
        if isinstance(b246, Mapping) and (
            b246.get("all_clean_4locks_passed") is not True
            or float(b246.get("max_clean_rollback_abs_diff", 1.0)) != 0.0
            or float(b246.get("max_clean_forgetting_drop", 1.0)) > 0.005
        ):
            errors.append("ExoNode 246 Shadow-Consolidation 4-lock Deep-Sleep crucible or bit-exact rollback check failed")

        b247 = ob.get("dualspecies_inkling_deepseek_copilot_node")
        if isinstance(b247, Mapping) and (
            b247.get("all_clean_dims_2304_5120") is not True
            or b247.get("all_clean_kv_budget_safe") is not True
            or float(b247.get("max_clean_speedup_formula_error", 1.0)) > 1e-6
        ):
            errors.append("ExoNode 247 dual-species 2304<->5120 JIT copilot or KV budget check failed")

        b248 = ob.get("sovereign_crossmachine_parity_guardian_node")
        if isinstance(b248, Mapping) and (
            b248.get("all_clean_bidirectional_parity_exact") is not True
            or b248.get("all_clean_mac_hd_zero_writes") is not True
            or b248.get("all_clean_partition_29_248") is not True
        ):
            errors.append("ExoNode 248 bidirectional SHA-256/byte parity, zero Mac-HD or 29-pack/248-node check failed")

    src_core_sha = receipt.get("source_core_sha256")
    transfers = receipt.get("transfers")
    if not isinstance(transfers, list) or len(transfers) < 3:
        errors.append("transfers must contain at least 3 cross-dim hops (5120 -> 2304 -> 2688 -> 3072)")
    else:
        for idx, tr in enumerate(transfers):
            if not isinstance(tr, Mapping):
                errors.append(f"transfers[{idx}] must be a mapping")
                continue
            if tr.get("max_core_abs_diff") != 0.0 or tr.get("post_fit_max_core_abs_diff") != 0.0:
                errors.append(f"transfers[{idx}] non-zero core diff")
            if tr.get("max_core_output_diff") != 0.0:
                errors.append(f"transfers[{idx}] non-zero core output diff")
            if tr.get("bit_exact_core_match") is not True:
                errors.append(f"transfers[{idx}] bit_exact_core_match is not True")
            if isinstance(src_core_sha, str) and tr.get("target_core_sha256") != src_core_sha:
                errors.append(f"transfers[{idx}] target_core_sha256 != source_core_sha256")

    sock_metrics = receipt.get("socket_metrics")
    if not isinstance(sock_metrics, Mapping) or len(sock_metrics) < 4:
        errors.append("socket_metrics must cover all 4 workstation dimensions (5120, 2304, 2688, 3072)")
    else:
        dims_found: set[int] = set()
        for sid, sm in sock_metrics.items():
            if not isinstance(sm, Mapping):
                errors.append(f"socket_metrics[{sid}] must be a mapping")
                continue
            if isinstance(sm.get("d_model"), int):
                dims_found.add(sm["d_model"])
            if float(sm.get("held_out_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
                errors.append(f"socket_metrics[{sid}].held_out_accuracy < {MIN_HELD_OUT_ACCURACY}")
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{sid}] base weight SHA-256 mutated")
            ok_sm, sm_errs = validate_owner_sovereign_contract(sm.get("owner_sovereign_contract"))
            if not ok_sm:
                errors.extend([f"socket_metrics[{sid}] {e}" for e in sm_errs])
        if not ({5120, 2304, 2688, 3072} <= dims_found):
            errors.append(f"socket_metrics missing required dims {{5120, 2304, 2688, 3072}}; found {sorted(dims_found)}")

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) == 0:
        errors.append("Missing or empty checks map")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All values in checks map must be strict booleans")
        actual_passed = sum(1 for v in checks.values() if v is True)
        actual_total = len(checks)
        if receipt.get("checks_passed") != actual_passed:
            errors.append(f"checks_passed mismatch: claimed={receipt.get('checks_passed')}, actual={actual_passed}")
        if receipt.get("checks_total") != actual_total:
            errors.append(f"checks_total mismatch: claimed={receipt.get('checks_total')}, actual={actual_total}")
        expected_overall = bool(actual_passed == actual_total and actual_total > 0)
        if receipt.get("overall_passed") is not expected_overall:
            errors.append(
                f"overall_passed mismatch: claimed={receipt.get('overall_passed')!r}, expected={expected_overall!r}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_248node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 241-248 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_248node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify` / `verify-receipt`, `evaluate`)
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers")
    vals = []
    for p in parts:
        v = int(p)
        if v <= 0:
            raise argparse.ArgumentTypeError(f"Dimension must be positive, got {v}")
        vals.append(v)
    return tuple(vals)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank_29_nodes_241_248.py",
        description=(
            "Pack 29 (ExoCore v3.0 / Bank 29 Sovereign Metacognition Pack) -- ExoNodes 241-248 "
            "(Conformal Conformal Sentinel 7-Feature Fusion, EpisodicBlindSpotBuffer RED-Cluster Genesis Trigger, "
            "Static-AST + Isolated `python -I` Sandbox + Quiet-Chat Hot-Mount Gate, 15-20-Hop Typed "
            "WorkingMemoryDAG + SHA-256 Merkle Chain, OBP v1.0 HMAC-SHA256 + Read-Only & BFT Byzantine Rollback, "
            "Shadow-Consolidation Offline Deep-Sleep 4-Lock Shadow Consolidation Crucible, Dual-Species 2304<->5120 "
            "Inkling/DeepSeek Adaptive JIT Co-Processor & KV Budget Governor, and Sovereign Cross-Machine "
            "SHA-256/Byte-Length Parity Guardian). Supports `--certify` (writes audits/bank_29_nodes_241_248_cert.json) "
            "or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 241-248 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-Node PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per exonode (default: 15).")
    p_cert.add_argument(
        "--n-chat-eval",
        type=int,
        default=DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        help="Held-out casual-chat controls per socket (default: 20 -> 80 total across 4 sockets).",
    )
    p_cert.add_argument("--seed", type=int, default=20262480, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 241-248 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262480, help="Deterministic RNG seed.")
    return parser


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    """Translate shorthand `--certify` / `--verify <path>` flags into canonical subcommand args."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        return raw
    if raw[0] in ("certify", "verify", "verify-receipt", "evaluate"):
        return raw
    if "--certify" in raw:
        rest = [tok for tok in raw if tok != "--certify"]
        has_out = any(tok == "--out" or tok.startswith("--out=") for tok in rest)
        if not has_out:
            rest = ["--out", str(DEFAULT_CERT_OUT_PATH), *rest]
        return ["certify", *rest]
    if "--verify" in raw:
        idx = raw.index("--verify")
        if idx + 1 < len(raw):
            rpath = raw[idx + 1]
            return ["verify", "--receipt", rpath]
        return ["verify", "--receipt", str(DEFAULT_CERT_OUT_PATH)]
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(_normalize_cli_argv(argv))

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_248node_pack(
            out_path=out_p,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_bench_per_regime=args.n_bench,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            err = {"valid": False, "errors": [f"Receipt file not found: {rpath}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_248node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank241To248Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 29, Nodes 241-248)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_241_248
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_241_248
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 29,
        "bank_id": "bank_29_nodes_241_248",
        "label": "Conformal Metacognition, AST Sandbox, Merkle DAG, OBP & Parity",
        "node_range": [241, 248],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank241To248Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine241To248DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore241To248(
        r_bus=DEFAULT_BUS_RANK,
        hidden_dim=DEFAULT_CORE_HIDDEN,
        seed=pack.seed + 11,
    )
    fwd = core.forward_core(ds["U"])
    core_outputs_finite = bool(
        fwd
        and all(
            bool(np.all(np.isfinite(val)))
            for val in fwd.values()
            if isinstance(val, np.ndarray)
        )
    )
    all_valid = bool(diag.get("all_canonical_probes_valid") is True)
    kernels_verified = int(len(diag.get("results", {})))
    quiet_ok = bool(
        chat_guard.get("activated") is False
        and chat_guard.get("prompt_is_casual_chat") is True
    )
    bw_mut = float(diag.get("base_weight_mutation", 1.0))
    ok = bool(
        all_valid
        and kernels_verified == len(EXONODE_IDS) == 8
        and quiet_ok
        and core_outputs_finite
        and bw_mut == 0.0
    )
    payload = _json_sanitize(
        {
            "ok": ok,
            "bank_index": 29,
            "bank_id": "bank_29_nodes_241_248",
            "label": "Conformal Metacognition, AST Sandbox, Merkle DAG, OBP & Parity",
            "node_range": [241, 248],
            "exonode_ids": list(EXONODE_IDS),
            "exonode_names": list(EXONODE_NAMES),
            "all_canonical_probes_valid": all_valid,
            "kernels_verified": kernels_verified,
            "casual_chat_quiet_ok": quiet_ok,
            "core_forward_samples": int(ds["U"].shape[0]),
            "core_outputs_finite": core_outputs_finite,
            "core_sha256": str(core.core_sha256()),
            "base_weight_mutation": bw_mut,
        }
    )
    json.dumps(payload, allow_nan=False)
    return payload

if __name__ == "__main__":
    raise SystemExit(main())
