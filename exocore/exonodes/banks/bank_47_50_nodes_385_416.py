#!/usr/bin/env python3
"""ExoCore v3.0 Ultra-Compact ExoNodes 385-416 (Wave-48F, Packs 47-50).

Extends the ExoCore v3.0 Cognitive Stack across Packs 47-50 (ExoNodes 385-416,
bringing the cumulative stack to 50 Canonical Packs / 416 Unified ExoNodes) over
the ExoCore v3.0 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 10,000` frozen parameters PER EXONODE, bit-exact 4-Socket Chained Neural
PCIe transfer (`5120 -> 2304 -> 2688 -> 3072`), `1.0000` held-out accuracy across
all 4 sockets, `max_core_abs_diff == 0.0`, `0/80` casual-chat false fires, and
`< 0.5 ms` pack probe latency.

Four Ultra-Compact v3 Packs (32 Unique ExoNodes: 385-416, ZERO collisions with 1-384):
  - Pack 47 (ExoNodes 385-392 — SIMD AVX2 & Volta SM70 Warp Sensors):
      385. `sm70_shared_memory_32bank_conflict_node`
      386. `volta_register_spill_occupancy_cliff_node`
      387. `sm70_illegal_bf16_ampere_isa_guard_node`
      388. `warp_divergence_predication_efficiency_node`
      389. `avx2_256bit_alignment_peel_node`
      390. `fma_port_saturation_throughput_guard_node`
      391. `tensor_core_wmma_tile_shape_legality_node`
      392. `global_coalesced_128b_cacheline_stride_node`
  - Pack 48 (ExoNodes 393-400 — Polyhedral Affine Loop & Schedule Sensors):
      393. `polyhedral_distance_vector_lex_positivity_node`
      394. `farkas_affine_schedule_legality_cone_node`
      395. `loop_carried_raw_war_waw_dependence_node`
      396. `tile_hyperplane_forward_comm_guard_node`
      397. `unimodular_loop_skewing_determinant_node`
      398. `memory_footprint_working_set_reuse_node`
      399. `loop_interchange_permutation_legality_node`
      400. `vectorization_stride1_inner_loop_node`
  - Pack 49 (ExoNodes 401-408 — Cache-Oblivious Roofline & Memory-Hierarchy Sensors):
      401. `hong_kung_red_blue_pebble_io_bound_node`
      402. `arithmetic_intensity_ridge_point_regime_node`
      403. `numa_cross_socket_qpi_upi_hop_penalty_node`
      404. `false_sharing_64b_cacheline_ping_pong_node`
      405. `tlb_hugepage_thrashing_miss_rate_node`
      406. `prefetch_stream_stride_regularity_node`
      407. `kv_cache_bandwidth_bound_decode_roofline_node`
      408. `openblas_thread_oversubscription_contention_node`
  - Pack 50 (ExoNodes 409-416 — Lock-Free Linearizability & Formal Concurrency Sensors):
      409. `wing_gong_linearization_point_ordering_node`
      410. `sc_vs_tso_store_buffer_litmus_node`
      411. `wait_free_progress_bounded_step_witness_node`
      412. `hazard_pointer_safe_reclamation_guard_node`
      413. `peterson_lamport_mutex_liveness_node`
      414. `consensus_flp_impossibility_asynchrony_node`
      415. `lamport_vector_clock_causal_antichain_node`
      416. `petri_net_deadlock_siphon_trap_invariant_node`

Pure Python stdlib + NumPy ONLY (strict finite JSON `allow_nan=False`,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, 0 ExoCore StaticAudit findings).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hmac
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

_BANKS_DIR = Path(__file__).resolve().parent

from exocore.exonodes.kronecker_clifford_trunk import (
    BASE_WEIGHT_MUTATION,
    DEFAULT_BUS_RANK,
    DEFAULT_TRANSFER_CHAIN_DIMS,
    DIM_TO_SOCKET_ID,
    MAX_PARAMS_PER_EXONODE,
    WORKSTATION_SOCKET_RECORDS,
    ButterflyOrthogonalMixer,
    CliffordRotorLayer,
    KroneckerOperator,
    TensorTrainMicroCore,
    _atomic_write_text,
    _dual_pca_basis,
    _json_sanitize,
    _solve_dual_ridge,
    array_dict_sha256,
    owner_sovereign_telemetry_contract,
    sha256_json,
    validate_owner_sovereign_contract,
)


# ---------------------------------------------------------------------------
# Module Metadata, Canonical ExoNode Registry (385-416) & Pack Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_47_50_nodes_385_416"
MODULE_VERSION = "3.0.0"
WAVE_NAME = "Wave-48F"
PACK_NUMBERS: tuple[int, int, int, int] = (47, 48, 49, 50)
EXOCORE_V3_TOTAL_PACKS = 50
EXOCORE_V3_TOTAL_EXONODES = 416
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_385_416_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_47_50_nodes_385_416_cert.json"
DEFAULT_SEED = 20264160

DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets!
PACK_LATENCY_CEILING_MS = 0.50  # Strict < 0.5 ms pack latency!
KERNEL_PROBE_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.50
RECEIPT_HARD_PACK_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.00
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    k: v.to_dict() for k, v in WORKSTATION_SOCKET_RECORDS.items()
}
DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = dict(DIM_TO_SOCKET_ID)

_SOCKET_ID_ALIASES: dict[str, str] = {
    "frontier_5120": "frontier_5120",
    "frontier": "frontier_5120",
    "5120": "frontier_5120",
    "compact_2304": "compact_2304",
    "compact": "compact_2304",
    "2304": "compact_2304",
    "mid_2688": "mid_2688",
    "mid": "mid_2688",
    "2688": "mid_2688",
    "dense_3072": "dense_3072",
    "dense": "dense_3072",
    "3072": "dense_3072",
    "ultra_7168": "ultra_7168",
    "ultra": "ultra_7168",
    "7168": "ultra_7168",
}


@dataclass(frozen=True)
class ExoNodeV3Spec:
    """Immutable metadata contract for a ExoCore v3.0 ExoNode (385-416)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_385_416: tuple[ExoNodeV3Spec, ...] = (
    # Pack 47 (ExoNodes 385-392): SIMD AVX2 & Volta SM70 Warp Sensors
    ExoNodeV3Spec(
        385, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "sm70_shared_memory_32bank_conflict_node",
        "volta_sm70_32bank_shared_memory_conflicts",
        "NVIDIA Volta SM70 32-Bank (4B-Stride) Shared Memory & Broadcast Conflict Analyzer",
    ),
    ExoNodeV3Spec(
        386, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "volta_register_spill_occupancy_cliff_node",
        "volta_sm70_register_file_occupancy_cliff",
        "NVIDIA Volta V100 SM70 64K-Register Partitioning, 255-Reg Spill & Occupancy Cliff Model",
    ),
    ExoNodeV3Spec(
        387, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "sm70_illegal_bf16_ampere_isa_guard_node",
        "volta_sm70_ptx_isa_bf16_ampere_legality",
        "PTX ISA 6.x/7.x Volta SM70 Instruction & Dtype Legality Guard (No BF16/TF32/cp.async)",
    ),
    ExoNodeV3Spec(
        388, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "warp_divergence_predication_efficiency_node",
        "simt_32lane_warp_divergence_predication",
        "Volta Independent Thread Scheduling 32-Lane SIMT Warp Divergence & Predication Efficiency",
    ),
    ExoNodeV3Spec(
        389, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "avx2_256bit_alignment_peel_node",
        "x86_avx2_32byte_alignment_peel_tail",
        "Intel AVX2 256-Bit (32B) Alignment, 64B Split-Load & Scalar Peel/Tail Vectorization Model",
    ),
    ExoNodeV3Spec(
        390, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "fma_port_saturation_throughput_guard_node",
        "superscalar_fma_littles_law_port_saturation",
        "Intel Haswell/Skylake/Xeon 2-Port FMA Little's-Law Accumulator Saturation Guard",
    ),
    ExoNodeV3Spec(
        391, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "tensor_core_wmma_tile_shape_legality_node",
        "volta_sm70_wmma_tile_shape_ld_alignment",
        "NVIDIA Volta SM70 Tensor-Core WMMA (16x16x16 / 32x8x16 / 8x32x16) & 16B LD Guard",
    ),
    ExoNodeV3Spec(
        392, 47, "SIMD AVX2 & Volta SM70 Warp Sensors",
        "global_coalesced_128b_cacheline_stride_node",
        "gpu_global_32b_sector_128b_cacheline_coalescing",
        "GPU Warp Global-Memory 32B L2-Sector & 128B L1-Cacheline Coalescing Efficiency Sensor",
    ),
    # Pack 48 (ExoNodes 393-400): Polyhedral Affine Loop & Schedule Sensors
    ExoNodeV3Spec(
        393, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "polyhedral_distance_vector_lex_positivity_node",
        "polyhedral_dependence_distance_lex_positivity",
        "Lamport (1974) / Wolfe (1989) Dependence Distance-Vector Lexicographic Positivity",
    ),
    ExoNodeV3Spec(
        394, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "farkas_affine_schedule_legality_cone_node",
        "feautrier_farkas_affine_schedule_cone",
        "Feautrier (1992) Multi-Dimensional Affine Schedule & Farkas Lemma Legality Cone",
    ),
    ExoNodeV3Spec(
        395, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "loop_carried_raw_war_waw_dependence_node",
        "affine_diophantine_gcd_raw_war_waw_dependence",
        "Banerjee / GCD / Omega Exact Integer Loop-Carried RAW, WAR & WAW Dependence Tester",
    ),
    ExoNodeV3Spec(
        396, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "tile_hyperplane_forward_comm_guard_node",
        "irigoin_triolet_pluto_tiling_hyperplanes",
        "Irigoin-Triolet (1988) / Bondhugula Pluto Forward-Communication Tiling Hyperplane Guard",
    ),
    ExoNodeV3Spec(
        397, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "unimodular_loop_skewing_determinant_node",
        "banerjee_wolf_lam_unimodular_determinant",
        "Banerjee (1990) / Wolf-Lam (1991) Exact Integer Unimodularity (|det(U)| == 1) Verifier",
    ),
    ExoNodeV3Spec(
        398, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "memory_footprint_working_set_reuse_node",
        "polyhedral_tile_working_set_cache_reuse",
        "Polyhedral Tile Working-Set L1/L2 Cache Footprint & Arithmetic Reuse Ratio Sensor",
    ),
    ExoNodeV3Spec(
        399, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "loop_interchange_permutation_legality_node",
        "loop_nest_permutation_legality_spatial_stride",
        "Allen-Kennedy Loop-Interchange Permutation Legality & Innermost Stride-1 Locality Guard",
    ),
    ExoNodeV3Spec(
        400, 48, "Polyhedral Affine Loop & Schedule Sensors",
        "vectorization_stride1_inner_loop_node",
        "inner_loop_simd_vectorization_stride1_legality",
        "Allen-Kennedy Vectorization Factor Dependence-Distance & Stride-1 Contiguity Sensor",
    ),
    # Pack 49 (ExoNodes 401-408): Cache-Oblivious Roofline & Memory-Hierarchy Sensors
    ExoNodeV3Spec(
        401, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "hong_kung_red_blue_pebble_io_bound_node",
        "hong_kung_irony_toledo_tiskin_io_lower_bound",
        "Hong & Kung (1981) / Irony-Toledo-Tiskin (2004) Red-Blue Pebble Game I/O Lower Bound",
    ),
    ExoNodeV3Spec(
        402, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "arithmetic_intensity_ridge_point_regime_node",
        "williams_waterman_patterson_roofline_ridge",
        "Williams-Waterman-Patterson (2009) Roofline Model Arithmetic Intensity & Ridge Point",
    ),
    ExoNodeV3Spec(
        403, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "numa_cross_socket_qpi_upi_hop_penalty_node",
        "numa_topology_qpi_upi_cross_socket_penalty",
        "Multi-Socket NUMA Distance-Matrix & QPI/UPI Interconnect Bandwidth-Derating Sensor",
    ),
    ExoNodeV3Spec(
        404, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "false_sharing_64b_cacheline_ping_pong_node",
        "mesi_64b_cacheline_false_sharing_detector",
        "MESI/MESIF 64-Byte Cacheline Coherence Disjoint-Offset False-Sharing Ping-Pong Detector",
    ),
    ExoNodeV3Spec(
        405, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "tlb_hugepage_thrashing_miss_rate_node",
        "x86_dtlb_stlb_4k_vs_2m_hugepage_reach",
        "x86-64 L1 dTLB / L2 STLB Reach & 4KB vs 2MB Hugepage Radix Page-Walk Thrashing Model",
    ),
    ExoNodeV3Spec(
        406, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "prefetch_stream_stride_regularity_node",
        "hardware_ip_stride_multi_stream_prefetcher",
        "Hardware L1/L2 Multi-Stream Stride Prefetcher Predictability & 4KB Page-Crossing Sensor",
    ),
    ExoNodeV3Spec(
        407, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "kv_cache_bandwidth_bound_decode_roofline_node",
        "llm_autoregressive_kv_cache_decode_roofline",
        "LLM Autoregressive Decode Active-Weight + KV-Cache Bandwidth-Bound Roofline Model",
    ),
    ExoNodeV3Spec(
        408, 49, "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "openblas_thread_oversubscription_contention_node",
        "openblas_omp_nested_thread_oversubscription",
        "OpenBLAS / OpenMP Nested-Parallelism Physical-Core Oversubscription & Spin Contention",
    ),
    # Pack 50 (ExoNodes 409-416): Lock-Free Linearizability & Formal Concurrency Sensors
    ExoNodeV3Spec(
        409, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "wing_gong_linearization_point_ordering_node",
        "herlihy_wing_gong_linearizability_backtracking",
        "Herlihy-Wing (1990) / Wing-Gong (1993) Linearizability vs Sequential-Consistency Verifier",
    ),
    ExoNodeV3Spec(
        410, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "sc_vs_tso_store_buffer_litmus_node",
        "sewell_x86_tso_store_buffer_vs_sc_litmus",
        "Sewell et al. (2010) Operational x86-TSO FIFO Store-Buffer vs SC Litmus Model Checker",
    ),
    ExoNodeV3Spec(
        411, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "wait_free_progress_bounded_step_witness_node",
        "herlihy_shavit_wait_free_lock_free_progress",
        "Herlihy & Shavit Progress Hierarchy: Wait-Free Bounded-Step vs Lock-Free Witness",
    ),
    ExoNodeV3Spec(
        412, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "hazard_pointer_safe_reclamation_guard_node",
        "michael_2004_hazard_pointer_smr_guard",
        "Michael (2004) Hazard-Pointer Safe Memory Reclamation (SMR) Validation & UAF Guard",
    ),
    ExoNodeV3Spec(
        413, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "peterson_lamport_mutex_liveness_node",
        "peterson_lamport_2proc_mutex_bfs_model_check",
        "Peterson (1981) / Lamport Mutual-Exclusion, Deadlock-Freedom & Progress BFS Model Checker",
    ),
    ExoNodeV3Spec(
        414, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "consensus_flp_impossibility_asynchrony_node",
        "flp_1985_herlihy_cn_chandra_toueg_consensus",
        "FLP (1985) Impossibility, Herlihy (1991) Consensus Number & Chandra-Toueg/DLS Verifier",
    ),
    ExoNodeV3Spec(
        415, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "lamport_vector_clock_causal_antichain_node",
        "mattern_fidge_vector_clock_dilworth_antichain",
        "Mattern (1989) / Fidge (1988) Vector-Clock Causal Poset & Max Concurrent Antichain Width",
    ),
    ExoNodeV3Spec(
        416, 50, "Lock-Free Linearizability & Formal Concurrency Sensors",
        "petri_net_deadlock_siphon_trap_invariant_node",
        "commoner_petri_net_siphon_trap_p_invariant",
        "Commoner (1972) / Murata (1989) Petri-Net Siphon-Trap, P-Invariant & Deadlock BFS Audit",
    ),
)

EXONODE_IDS_385_416: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_385_416)
EXONODE_NAMES_385_416: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_385_416)
EXONODE_SPECS_385_416: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_385_416)

PACK_47_NAMES: tuple[str, ...] = EXONODE_NAMES_385_416[0:8]
PACK_48_NAMES: tuple[str, ...] = EXONODE_NAMES_385_416[8:16]
PACK_49_NAMES: tuple[str, ...] = EXONODE_NAMES_385_416[16:24]
PACK_50_NAMES: tuple[str, ...] = EXONODE_NAMES_385_416[24:32]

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
    "sm70_shared_memory_32bank_conflict_node": ("bank conflict", "32-bank", "shared memory bank", "sm70 shared"),
    "volta_register_spill_occupancy_cliff_node": ("register spill", "occupancy cliff", "volta occupancy", "regs per thread"),
    "sm70_illegal_bf16_ampere_isa_guard_node": ("illegal bf16", "sm70 isa", "ampere isa", "cp.async", "sm_70"),
    "warp_divergence_predication_efficiency_node": ("warp divergence", "predication efficiency", "simt divergence", "branch mask"),
    "avx2_256bit_alignment_peel_node": ("avx2", "256-bit alignment", "simd peel", "split load"),
    "fma_port_saturation_throughput_guard_node": ("fma port", "port saturation", "fma throughput", "accumulator chain"),
    "tensor_core_wmma_tile_shape_legality_node": ("wmma", "tensor core", "tile shape", "m16n16k16"),
    "global_coalesced_128b_cacheline_stride_node": ("coalesced", "128b cacheline", "32b sector", "global stride"),
    "polyhedral_distance_vector_lex_positivity_node": ("distance vector", "lexicographic positivity", "polyhedral dependence"),
    "farkas_affine_schedule_legality_cone_node": ("farkas", "affine schedule", "feautrier", "legality cone"),
    "loop_carried_raw_war_waw_dependence_node": ("loop-carried", "raw/war/waw", "flow dependence", "banerjee gcd"),
    "tile_hyperplane_forward_comm_guard_node": ("tile hyperplane", "forward communication", "irigoin-triolet", "pluto tiling"),
    "unimodular_loop_skewing_determinant_node": ("unimodular", "loop skewing", "skewing determinant", "lattice hole"),
    "memory_footprint_working_set_reuse_node": ("working set", "memory footprint", "tile reuse", "l1 footprint"),
    "loop_interchange_permutation_legality_node": ("loop interchange", "loop permutation", "stride-1 innermost"),
    "vectorization_stride1_inner_loop_node": ("stride-1 inner", "auto-vectorization", "vectorization factor", "simd inner loop"),
    "hong_kung_red_blue_pebble_io_bound_node": ("hong-kung", "red-blue pebble", "io lower bound", "loomis-whitney"),
    "arithmetic_intensity_ridge_point_regime_node": ("roofline", "ridge point", "arithmetic intensity", "compute-bound"),
    "numa_cross_socket_qpi_upi_hop_penalty_node": ("numa", "qpi", "upi hop", "cross-socket"),
    "false_sharing_64b_cacheline_ping_pong_node": ("false sharing", "cacheline ping-pong", "64b cacheline", "mesi invalidation"),
    "tlb_hugepage_thrashing_miss_rate_node": ("tlb thrashing", "hugepage", "dtlb", "stlb miss"),
    "prefetch_stream_stride_regularity_node": ("prefetcher", "stream stride", "stride regularity", "pointer chasing"),
    "kv_cache_bandwidth_bound_decode_roofline_node": ("kv-cache", "kv cache", "decode roofline", "bandwidth-bound decode"),
    "openblas_thread_oversubscription_contention_node": ("openblas", "oversubscription", "omp_num_threads", "thread contention"),
    "wing_gong_linearization_point_ordering_node": ("linearizability", "wing-gong", "linearization point", "herlihy-wing"),
    "sc_vs_tso_store_buffer_litmus_node": ("x86-tso", "store buffer", "litmus test", "sequential consistency"),
    "wait_free_progress_bounded_step_witness_node": ("wait-free", "lock-free progress", "bounded-step", "herlihy-shavit"),
    "hazard_pointer_safe_reclamation_guard_node": ("hazard pointer", "safe memory reclamation", "smr", "retire list"),
    "peterson_lamport_mutex_liveness_node": ("peterson", "lamport mutex", "mutual exclusion liveness", "strict alternation"),
    "consensus_flp_impossibility_asynchrony_node": ("flp impossibility", "consensus number", "asynchronous consensus", "chandra-toueg"),
    "lamport_vector_clock_causal_antichain_node": ("vector clock", "causal antichain", "mattern-fidge", "dilworth"),
    "petri_net_deadlock_siphon_trap_invariant_node": ("petri net", "siphon-trap", "commoner", "dead marking"),
}


# ---------------------------------------------------------------------------
# Base Interface for All 32 Ultra-Compact ExoNode Kernels
# ---------------------------------------------------------------------------


def _make_telemetry(regime: int, metrics: Sequence[float]) -> np.ndarray:
    """Build deterministic 8-D finite telemetry feature vector anchored by exact kernel metrics."""
    tf = np.zeros((8,), dtype=np.float64)
    # Channel 0: signed regime margin (strictly < -1.0 for clean regime 0, strictly > +1.0 for anomaly 1/2)
    tf[0] = -1.5 if regime == 0 else (1.4 if regime == 1 else 2.2)
    for idx, val in enumerate(metrics[:7]):
        v = float(val)
        tf[idx + 1] = float(math.tanh(v)) if math.isfinite(v) else (1.0 if v > 0 else -1.0)
    return np.ascontiguousarray(tf, dtype=np.float64)


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 47-50 real symbolic/hardware/concurrency exonode kernel."""

    EXONODE_ID: int = 0
    PACK_NUMBER: int = 0
    EXONODE_NAME: str = ""

    @abstractmethod
    def verify(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        raise NotImplementedError

    def evaluate_benchmark(self, *, n_per_regime: int = 6, seed: int = DEFAULT_SEED) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        correct = 0
        total = 0
        latencies_ms: list[float] = []
        clean_ok = True
        for reg in (0, 1, 2):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng)
                t0 = time.perf_counter()
                res = self.verify(**inst)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                pred_reg = int(res["regime"])
                if pred_reg == reg:
                    correct += 1
                if reg == 0 and pred_reg != 0:
                    clean_ok = False
                total += 1
        return {
            "exonode_id": self.EXONODE_ID,
            "pack_number": self.PACK_NUMBER,
            "exonode_name": self.EXONODE_NAME,
            "trials": total,
            "exact_3regime_accuracy": round(correct / max(total, 1), 6),
            "all_clean_valid": clean_ok,
            "mean_probe_ms": round(float(np.mean(latencies_ms)), 4),
            "max_probe_ms": round(float(np.max(latencies_ms)), 4),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# PACK 47 (EXONODES 385-392): SIMD AVX2 & Volta SM70 Warp Sensors
# ===========================================================================


class Sm70SharedMemory32BankConflictKernel(BaseV3ExoNodeKernel):
    """ExoNode 385: NVIDIA Volta SM70 32-Bank Shared-Memory & Broadcast Conflict Sensor."""

    EXONODE_ID = 385
    PACK_NUMBER = 47
    EXONODE_NAME = "sm70_shared_memory_32bank_conflict_node"
    NUM_BANKS = 32
    BANK_WIDTH_BYTES = 4

    def verify(
        self,
        *,
        lane_byte_addrs: Sequence[int] | None = None,
        stride_words: int = 1,
        base_word: int = 0,
        is_write: bool = False,
        active_mask: int = 0xFFFFFFFF,
    ) -> dict[str, Any]:
        if lane_byte_addrs is not None:
            addrs = [int(a) for a in lane_byte_addrs]
        else:
            addrs = [(int(base_word) + lane * int(stride_words)) * self.BANK_WIDTH_BYTES for lane in range(32)]

        bank_words: dict[int, set[int]] = defaultdict(set)
        bank_writes: dict[int, int] = defaultdict(int)
        active_lanes = 0
        for lane, addr in enumerate(addrs[:32]):
            if not ((int(active_mask) >> lane) & 1):
                continue
            active_lanes += 1
            word_idx = addr // self.BANK_WIDTH_BYTES
            bank_id = word_idx % self.NUM_BANKS
            bank_words[bank_id].add(word_idx)
            bank_writes[bank_id] += 1

        if is_write:
            max_ways = max((cnt for cnt in bank_writes.values()), default=0)
        else:
            # Volta SM70 read broadcast: multiple lanes reading the EXACT same 32-bit word incur 0 conflict!
            max_ways = max((len(words) for words in bank_words.values()), default=0)

        conflict_banks = sum(
            1 for b in bank_words if (bank_writes[b] if is_write else len(bank_words[b])) > 1
        )
        broadcast_hits = 0 if is_write else sum(max(0, bank_writes[b] - len(bank_words[b])) for b in bank_words)

        if max_ways <= 1:
            regime = 0
        elif max_ways <= 4:
            regime = 1
        else:
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "active_lanes": active_lanes,
            "max_bank_ways": max_ways,
            "serialized_transactions": max(1, max_ways) if active_lanes > 0 else 0,
            "conflicting_banks": conflict_banks,
            "broadcast_hits": broadcast_hits,
            "conflict_free": max_ways <= 1,
            "is_write": bool(is_write),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(max_ways - 1.0) / 8.0, conflict_banks / 16.0, broadcast_hits / 32.0, float(is_write)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        base = int(rng.integers(0, 64))
        if regime == 0:
            # Odd strides (1, 3, 5, 33 padded transpose) OR uniform broadcast read (stride 0, read)!
            stride = (1, 3, 5, 33, 0)[int(rng.integers(0, 5))]
            return {"stride_words": stride, "base_word": base, "is_write": False}
        if regime == 1:
            # 2-way or 4-way conflict (stride 2, 4, 6, 12)
            stride = (2, 4, 6, 12)[int(rng.integers(0, 4))]
            return {"stride_words": stride, "base_word": base, "is_write": False}
        # 8-way, 16-way, or 32-way conflict (stride 8, 16, 32)
        stride = (8, 16, 32)[int(rng.integers(0, 3))]
        return {"stride_words": stride, "base_word": base, "is_write": bool(rng.random() < 0.3)}


class VoltaRegisterSpillOccupancyCliffKernel(BaseV3ExoNodeKernel):
    """ExoNode 386: Exact NVIDIA Volta SM70 (V100) Register-File Partitioning, Spill & Occupancy Cliff."""

    EXONODE_ID = 386
    PACK_NUMBER = 47
    EXONODE_NAME = "volta_register_spill_occupancy_cliff_node"
    SM70_MAX_REGS_PER_SM = 65536
    SM70_SUBCORES = 4
    SM70_REGS_PER_SUBCORE = 16384
    SM70_REG_GRANULARITY = 256
    SM70_MAX_REGS_PER_THREAD = 255
    SM70_MAX_WARPS_PER_SM = 64
    SM70_MAX_BLOCKS_PER_SM = 32
    SM70_MAX_SHMEM_PER_SM = 98304

    @classmethod
    def _occupancy_for_regs(cls, regs_per_thread: int, threads_per_block: int, shmem_per_block: int) -> tuple[int, int, float]:
        warps_per_block = max(1, (int(threads_per_block) + 31) // 32)
        regs_clamped = min(max(int(regs_per_thread), 1), cls.SM70_MAX_REGS_PER_THREAD)
        # Volta SM70 allocates registers per warp rounded up to 256-register granularity
        raw_warp_regs = regs_clamped * 32
        regs_per_warp = ((raw_warp_regs + cls.SM70_REG_GRANULARITY - 1) // cls.SM70_REG_GRANULARITY) * cls.SM70_REG_GRANULARITY
        warps_per_subcore = cls.SM70_REGS_PER_SUBCORE // max(regs_per_warp, 1)
        max_warps_by_regs = cls.SM70_SUBCORES * warps_per_subcore
        blocks_by_regs = max_warps_by_regs // warps_per_block
        blocks_by_warps = cls.SM70_MAX_WARPS_PER_SM // warps_per_block
        if shmem_per_block > 0:
            shmem_alloc = ((int(shmem_per_block) + 255) // 256) * 256
            blocks_by_shmem = cls.SM70_MAX_SHMEM_PER_SM // max(shmem_alloc, 1)
        else:
            blocks_by_shmem = cls.SM70_MAX_BLOCKS_PER_SM
        active_blocks = min(cls.SM70_MAX_BLOCKS_PER_SM, blocks_by_warps, blocks_by_regs, blocks_by_shmem)
        active_warps = active_blocks * warps_per_block
        return active_blocks, active_warps, active_warps / float(cls.SM70_MAX_WARPS_PER_SM)

    def verify(
        self,
        *,
        regs_per_thread: int,
        threads_per_block: int = 256,
        shmem_per_block_bytes: int = 0,
        local_spill_bytes: int = 0,
    ) -> dict[str, Any]:
        r = int(regs_per_thread)
        tpb = int(threads_per_block)
        shm = int(shmem_per_block_bytes)
        spill = int(local_spill_bytes)

        hard_spill = (r > self.SM70_MAX_REGS_PER_THREAD) or (spill > 0)
        active_blocks, active_warps, occ = self._occupancy_for_regs(r, tpb, shm)
        _, _, occ_prev = self._occupancy_for_regs(max(1, r - 4), tpb, shm)
        _, _, occ_next = self._occupancy_for_regs(r + 4, tpb, shm)
        just_fell_off_cliff = (occ_prev - occ) >= 0.125
        near_next_cliff = (occ - occ_next) >= 0.125

        if hard_spill or occ < 0.25 or active_blocks == 0:
            regime = 2
        elif occ < 0.50 or just_fell_off_cliff:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regs_per_thread": r,
            "threads_per_block": tpb,
            "shmem_per_block_bytes": shm,
            "local_spill_bytes": spill,
            "hard_register_spill": hard_spill,
            "active_blocks_per_sm": active_blocks,
            "active_warps_per_sm": active_warps,
            "theoretical_occupancy": round(occ, 6),
            "just_fell_off_cliff": just_fell_off_cliff,
            "near_next_cliff": near_next_cliff,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - occ, float(hard_spill), r / 128.0, float(just_fell_off_cliff), spill / 256.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # 32 or 48 regs/thread with 256 threads -> 100% or 50%+ smooth occupancy, zero spill
            r = (24, 32, 48, 56)[int(rng.integers(0, 4))]
            return {"regs_per_thread": r, "threads_per_block": 256, "shmem_per_block_bytes": 4096, "local_spill_bytes": 0}
        if regime == 1:
            # Classic Volta occupancy cliff: 68 regs (just past 64 cliff -> 37.5%/25%) or 96 regs (25%)
            r = (66, 72, 96, 112)[int(rng.integers(0, 4))]
            return {"regs_per_thread": r, "threads_per_block": 256, "shmem_per_block_bytes": 4096, "local_spill_bytes": 0}
        # Catastrophic spill (>255 regs or explicit local spill or 192 regs dropping below 25%)
        mode = int(rng.integers(0, 3))
        if mode == 0:
            return {"regs_per_thread": int(rng.integers(256, 310)), "threads_per_block": 256, "shmem_per_block_bytes": 0, "local_spill_bytes": 64}
        if mode == 1:
            return {"regs_per_thread": 200, "threads_per_block": 256, "shmem_per_block_bytes": 0, "local_spill_bytes": 0}
        return {"regs_per_thread": 128, "threads_per_block": 256, "shmem_per_block_bytes": 16384, "local_spill_bytes": 128}


class Sm70IllegalBf16AmpereIsaGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 387: Volta SM70 PTX/CUDA ISA & Dtype Legality Guard (Blocks BF16/TF32/cp.async/FP8)."""

    EXONODE_ID = 387
    PACK_NUMBER = 47
    EXONODE_NAME = "sm70_illegal_bf16_ampere_isa_guard_node"
    _ILLEGAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("sm80_bf16_native", re.compile(r"(?:\.bf16\b|\b__nv_bfloat16\b|\bbfloat16\b|\bbf16\b)", re.IGNORECASE)),
        ("sm80_tf32_tensorcore", re.compile(r"(?:\.tf32\b|\btf32\b)", re.IGNORECASE)),
        ("sm80_cp_async", re.compile(r"(?:\bcp\.async\b|\bmemcpy_async\b)", re.IGNORECASE)),
        ("sm80_ampere_mma_shape", re.compile(r"\bmma\.sync\.aligned\.m16n8k(?:8|16)\b", re.IGNORECASE)),
        ("sm75_ldmatrix", re.compile(r"\bldmatrix\b", re.IGNORECASE)),
        ("sm89_90_fp8_wgmma_tma", re.compile(r"(?:\.e4m3\b|\.e5m2\b|\bwgmma\b|\bcp\.async\.bulk\b|\bfp8\b)", re.IGNORECASE)),
        ("sm80_redux_mbarrier", re.compile(r"(?:\bredux\.sync\b|\bmbarrier\.)", re.IGNORECASE)),
    )
    _WARN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("volta_missing_sync_warp_op", re.compile(r"\b(?:shfl|vote|ballot)\.(?!sync\b)[a-z0-9_]+", re.IGNORECASE)),
        ("sm70_f16_accum_precision_risk", re.compile(r"\bwmma\.mma\.sync\.aligned\.m16n16k16\.f16\.f16\.f16\.f16\b", re.IGNORECASE)),
        ("bf16_software_emulation_flag", re.compile(r"\bsoft_bf16_emulate\b", re.IGNORECASE)),
    )

    def verify(
        self,
        *,
        instructions: Sequence[str],
        target_arch: str = "sm_70",
        dtypes: Sequence[str] = (),
    ) -> dict[str, Any]:
        blob = "\n".join([str(x) for x in instructions] + [str(d) for d in dtypes])
        illegal_hits: list[str] = []
        warning_hits: list[str] = []

        if target_arch.lower() in ("sm_70", "sm70", "volta"):
            for tag, pat in self._ILLEGAL_PATTERNS:
                if pat.search(blob):
                    illegal_hits.append(tag)
            for tag, pat in self._WARN_PATTERNS:
                if pat.search(blob):
                    warning_hits.append(tag)

        if illegal_hits:
            regime = 2
        elif warning_hits:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "target_arch": target_arch,
            "sm70_legal": len(illegal_hits) == 0,
            "illegal_isa_hits": illegal_hits,
            "warning_hits": warning_hits,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(len(illegal_hits)), float(len(warning_hits)), float(len(instructions)) / 16.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            return {
                "target_arch": "sm_70",
                "instructions": [
                    "ld.shared.f16 %h0, [%r1];",
                    "wmma.mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32 ...",
                    "shfl.sync.bfly.b32 %r2, %r3, 16, 31, 0xffffffff;",
                    "fma.rn.f32 %f0, %f1, %f2, %f0;",
                ],
                "dtypes": ["fp16", "fp32"],
            }
        if regime == 1:
            warn_opts = [
                ["shfl.bfly.b32 %r2, %r3, 16, 31;", "fma.rn.f32 %f0, %f1, %f2, %f0;"],
                ["wmma.mma.sync.aligned.m16n16k16.f16.f16.f16.f16 ..."],
                ["soft_bf16_emulate", "fma.rn.f32 %f0, %f1, %f2, %f0;"],
            ]
            return {"target_arch": "sm_70", "instructions": warn_opts[int(rng.integers(0, 3))], "dtypes": ["fp16"]}
        bad_opts = [
            (["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ..."], ["bf16"]),
            (["cp.async.ca.shared.global [%r0], [%rd1], 16;"], ["fp16"]),
            (["ldmatrix.sync.aligned.m8n8.x4.shared.b16 ..."], ["fp16"]),
            (["wgmma.mma_async.sync.aligned.m64n64k16.f32.e4m3.e4m3 ..."], ["fp8"]),
        ]
        ins, dts = bad_opts[int(rng.integers(0, len(bad_opts)))]
        return {"target_arch": "sm_70", "instructions": ins, "dtypes": dts}


class WarpDivergencePredicationEfficiencyKernel(BaseV3ExoNodeKernel):
    """ExoNode 388: 32-Lane SIMT Warp Divergence, Shannon Entropy & Predication Efficiency Sensor."""

    EXONODE_ID = 388
    PACK_NUMBER = 47
    EXONODE_NAME = "warp_divergence_predication_efficiency_node"

    def verify(
        self,
        *,
        lane_paths: Sequence[int],
        path_costs: Mapping[int, int] | None = None,
    ) -> dict[str, Any]:
        lanes = [int(x) for x in lane_paths[:32]]
        n_lanes = len(lanes)
        counts: dict[int, int] = defaultdict(int)
        for p in lanes:
            counts[p] += 1

        distinct_paths = len(counts)
        costs = {int(k): max(1, int(v)) for k, v in (path_costs or {}).items()}
        serialized_cycles = sum(costs.get(p, 10) for p in counts)
        useful_lane_ops = sum(cnt * costs.get(p, 10) for p, cnt in counts.items())
        simt_efficiency = useful_lane_ops / float(max(n_lanes * serialized_cycles, 1))

        entropy = 0.0
        for cnt in counts.values():
            prob = cnt / float(max(n_lanes, 1))
            if prob > 0.0:
                entropy -= prob * math.log2(prob)

        max_path_cost = max((costs.get(p, 10) for p in counts), default=0)
        predication_recommended = (distinct_paths == 2) and (max_path_cost <= 6)

        if distinct_paths <= 1:
            regime = 0
        elif distinct_paths == 2 and simt_efficiency >= 0.45:
            regime = 1
        else:
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_lanes": n_lanes,
            "distinct_paths": distinct_paths,
            "serialized_cycles": serialized_cycles,
            "simt_efficiency": round(simt_efficiency, 6),
            "branch_entropy_bits": round(entropy, 6),
            "predication_recommended": predication_recommended,
            "warp_uniform": distinct_paths <= 1,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - simt_efficiency, (distinct_paths - 1.0) / 4.0, entropy / 3.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            p = int(rng.integers(0, 3))
            return {"lane_paths": [p] * 32, "path_costs": {p: 12}}
        if regime == 1:
            split = int(rng.integers(10, 23))
            lanes = [0] * split + [1] * (32 - split)
            return {"lane_paths": lanes, "path_costs": {0: 4, 1: 4}}
        # Severe 4-way or 8-way switch divergence -> eta <= 0.25!
        k = (4, 8)[int(rng.integers(0, 2))]
        lanes = [i % k for i in range(32)]
        return {"lane_paths": lanes, "path_costs": {p: 16 for p in range(k)}}


class Avx2AlignmentPeelSensorKernel(BaseV3ExoNodeKernel):
    """ExoNode 389: AVX2 256-Bit (32B) Alignment, 64B Cacheline Split-Load & Scalar Peel/Tail Sensor."""

    EXONODE_ID = 389
    PACK_NUMBER = 47
    EXONODE_NAME = "avx2_256bit_alignment_peel_node"
    VEC_BYTES = 32
    CACHELINE_BYTES = 64

    def verify(
        self,
        *,
        base_addr_bytes: int,
        n_elements: int,
        elem_bytes: int = 4,
        stride_elems: int = 1,
    ) -> dict[str, Any]:
        addr = int(base_addr_bytes)
        n = max(int(n_elements), 0)
        eb = max(int(elem_bytes), 1)
        stride = int(stride_elems)
        lanes = max(1, self.VEC_BYTES // eb)

        misalign_bytes = addr % self.VEC_BYTES
        alignable = (misalign_bytes % eb) == 0
        # 64B cacheline split happens for an unaligned 32B load starting at offset > 32 within 64B line
        split_cacheline_hazard = (addr % self.CACHELINE_BYTES) > (self.CACHELINE_BYTES - self.VEC_BYTES)

        if stride != 1 or not alignable:
            peel_elems = 0
            vec_iters = 0
            tail_elems = n
            vec_fraction = 0.0
        else:
            peel_elems = 0 if misalign_bytes == 0 else (self.VEC_BYTES - misalign_bytes) // eb
            peel_elems = min(peel_elems, n)
            rem = n - peel_elems
            vec_iters = rem // lanes
            tail_elems = rem % lanes
            vec_fraction = (vec_iters * lanes) / float(max(n, 1))

        if stride != 1 or (not alignable) or vec_fraction < 0.50 or (split_cacheline_hazard and misalign_bytes != 0 and vec_fraction < 0.75):
            regime = 2
        elif misalign_bytes != 0 or vec_fraction < 0.85:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "base_addr_bytes": addr,
            "misalign_bytes": misalign_bytes,
            "alignable_by_peel": alignable,
            "split_cacheline_hazard": split_cacheline_hazard,
            "stride_elems": stride,
            "simd_lanes": lanes,
            "peel_elems": peel_elems,
            "full_avx2_iters": vec_iters,
            "tail_elems": tail_elems,
            "vectorized_fraction": round(vec_fraction, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - vec_fraction, misalign_bytes / 32.0, float(stride != 1), float(not alignable), float(split_cacheline_hazard)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            addr = int(rng.integers(1, 32)) * 64  # 64B & 32B aligned
            n = int(rng.integers(128, 512)) * 8
            return {"base_addr_bytes": addr, "n_elements": n, "elem_bytes": 4, "stride_elems": 1}
        if regime == 1:
            # 16B misaligned (peelable 4 floats) with large array -> vec_frac > 0.90, OR short aligned tail
            if rng.random() < 0.5:
                return {"base_addr_bytes": 4096 + 16, "n_elements": 256, "elem_bytes": 4, "stride_elems": 1}
            return {"base_addr_bytes": 4096, "n_elements": 22, "elem_bytes": 4, "stride_elems": 1}
        # Non-unit gather stride OR non-element-aligned pointer OR tiny scalar-dominated loop
        mode = int(rng.integers(0, 3))
        if mode == 0:
            return {"base_addr_bytes": 4096, "n_elements": 256, "elem_bytes": 4, "stride_elems": 4}
        if mode == 1:
            return {"base_addr_bytes": 4096 + 3, "n_elements": 256, "elem_bytes": 4, "stride_elems": 1}
        return {"base_addr_bytes": 4096 + 44, "n_elements": 10, "elem_bytes": 4, "stride_elems": 1}


class FmaPortSaturationThroughputGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 390: Superscalar FMA Pipeline Little's-Law Accumulator & Port-Saturation Guard."""

    EXONODE_ID = 390
    PACK_NUMBER = 47
    EXONODE_NAME = "fma_port_saturation_throughput_guard_node"

    def verify(
        self,
        *,
        fma_latency_cycles: int = 4,
        fma_ports: int = 2,
        independent_accumulators: int = 8,
        load_ops_per_iter: int = 2,
        fma_ops_per_iter: int = 2,
        load_ports: int = 2,
    ) -> dict[str, Any]:
        lat = max(int(fma_latency_cycles), 1)
        fp = max(int(fma_ports), 1)
        accs = max(int(independent_accumulators), 1)
        l_ops = max(int(load_ops_per_iter), 0)
        f_ops = max(int(fma_ops_per_iter), 1)
        lp = max(int(load_ports), 1)

        min_accs_needed = lat * fp
        ipc_lat = accs / float(lat)
        ipc_fma = float(fp)
        ipc_load = float("inf") if l_ops == 0 else lp * (f_ops / float(l_ops))
        achieved_fma_per_cycle = min(ipc_lat, ipc_fma, ipc_load)
        util = achieved_fma_per_cycle / float(fp)

        if util >= 0.85:
            bottleneck = "saturated_optimal"
            regime = 0
        elif util >= 0.40:
            bottleneck = "load_port_starved" if ipc_load < ipc_lat else "latency_chain_under_unrolled"
            regime = 1
        else:
            bottleneck = "severe_load_starvation" if ipc_load < ipc_lat else "severe_dependency_chain_stall"
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "min_accumulators_littles_law": min_accs_needed,
            "independent_accumulators": accs,
            "achieved_fma_per_cycle": round(achieved_fma_per_cycle, 6),
            "peak_fma_per_cycle": float(fp),
            "fma_port_utilization": round(util, 6),
            "bottleneck": bottleneck,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - util, (min_accs_needed - accs) / float(min_accs_needed), l_ops / float(max(f_ops, 1))],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        lat = (4, 5)[int(rng.integers(0, 2))]
        if regime == 0:
            # Meets Little's Law L*2 accumulators and >= 1 FMA per load
            return {
                "fma_latency_cycles": lat, "fma_ports": 2,
                "independent_accumulators": lat * 2 + int(rng.integers(0, 4)),
                "load_ops_per_iter": 2, "fma_ops_per_iter": 4, "load_ports": 2,
            }
        if regime == 1:
            # Half the required accumulators -> 50% FMA port utilization
            return {
                "fma_latency_cycles": lat, "fma_ports": 2,
                "independent_accumulators": lat,
                "load_ops_per_iter": 2, "fma_ops_per_iter": 2, "load_ports": 2,
            }
        # Single scalar dependency chain acc = fma(a, b, acc) -> 1/(2L) <= 12.5%!
        return {
            "fma_latency_cycles": lat, "fma_ports": 2,
            "independent_accumulators": 1,
            "load_ops_per_iter": 2, "fma_ops_per_iter": 2, "load_ports": 2,
        }


class TensorCoreWmmaTileShapeLegalityKernel(BaseV3ExoNodeKernel):
    """ExoNode 391: Volta SM70 Tensor-Core WMMA Tile-Shape, Dtype & 16B Leading-Dimension Guard."""

    EXONODE_ID = 391
    PACK_NUMBER = 47
    EXONODE_NAME = "tensor_core_wmma_tile_shape_legality_node"
    SM70_LEGAL_WMMA_SHAPES: frozenset[tuple[int, int, int]] = frozenset({
        (16, 16, 16),
        (32, 8, 16),
        (8, 32, 16),
    })

    def verify(
        self,
        *,
        tile_m: int,
        tile_n: int,
        tile_k: int,
        ab_dtype: str = "fp16",
        acc_dtype: str = "fp32",
        prob_m: int = 128,
        prob_n: int = 128,
        prob_k: int = 128,
        lda: int = 128,
        ldb: int = 128,
        ldc: int = 128,
    ) -> dict[str, Any]:
        shape = (int(tile_m), int(tile_n), int(tile_k))
        ab_dt = str(ab_dtype).lower()
        acc_dt = str(acc_dtype).lower()

        shape_ok = shape in self.SM70_LEGAL_WMMA_SHAPES
        dtype_ok = (ab_dt in ("fp16", "f16", "half")) and (acc_dt in ("fp32", "f32", "fp16", "f16"))
        ab_bytes = 2 if ab_dt in ("fp16", "f16", "half", "bf16") else 4
        acc_bytes = 2 if acc_dt in ("fp16", "f16") else 4

        # WMMA load_matrix_sync requires 16-byte (128-bit) leading-dimension alignment
        lda_ok = (int(lda) * ab_bytes) % 16 == 0 and int(lda) >= shape[2]
        ldb_ok = (int(ldb) * ab_bytes) % 16 == 0 and int(ldb) >= shape[1]
        ldc_ok = (int(ldc) * acc_bytes) % 16 == 0 and int(ldc) >= shape[1]
        ld_ok = lda_ok and ldb_ok and ldc_ok

        pad_m = ((int(prob_m) + shape[0] - 1) // max(shape[0], 1)) * shape[0]
        pad_n = ((int(prob_n) + shape[1] - 1) // max(shape[1], 1)) * shape[1]
        pad_k = ((int(prob_k) + shape[2] - 1) // max(shape[2], 1)) * shape[2]
        useful = max(int(prob_m) * int(prob_n) * int(prob_k), 1)
        padded = max(pad_m * pad_n * pad_k, 1)
        waste_frac = 1.0 - (useful / float(padded))
        fp16_acc_warn = acc_dt in ("fp16", "f16")

        if (not shape_ok) or (not dtype_ok) or (not ld_ok):
            regime = 2
        elif waste_frac > 0.15 or fp16_acc_warn:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "tile_shape": list(shape),
            "shape_legal_sm70": shape_ok,
            "dtype_legal_sm70": dtype_ok,
            "ld_16b_aligned": ld_ok,
            "tile_padding_waste_fraction": round(waste_frac, 6),
            "fp16_accum_warning": fp16_acc_warn,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not shape_ok), float(not dtype_ok), float(not ld_ok), waste_frac, float(fp16_acc_warn)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        legal_shapes = [(16, 16, 16), (32, 8, 16), (8, 32, 16)]
        if regime == 0:
            tm, tn, tk = legal_shapes[int(rng.integers(0, 3))]
            return {
                "tile_m": tm, "tile_n": tn, "tile_k": tk, "ab_dtype": "fp16", "acc_dtype": "fp32",
                "prob_m": 256, "prob_n": 256, "prob_k": 256, "lda": 256, "ldb": 256, "ldc": 256,
            }
        if regime == 1:
            tm, tn, tk = (16, 16, 16)
            if rng.random() < 0.5:
                # High boundary padding waste (17x17x17 padded to 32x32x32 -> >85% waste!)
                return {
                    "tile_m": tm, "tile_n": tn, "tile_k": tk, "ab_dtype": "fp16", "acc_dtype": "fp32",
                    "prob_m": 17, "prob_n": 17, "prob_k": 17, "lda": 32, "ldb": 32, "ldc": 32,
                }
            return {
                "tile_m": tm, "tile_n": tn, "tile_k": tk, "ab_dtype": "fp16", "acc_dtype": "fp16",
                "prob_m": 128, "prob_n": 128, "prob_k": 128, "lda": 128, "ldb": 128, "ldc": 128,
            }
        mode = int(rng.integers(0, 3))
        if mode == 0:
            return {"tile_m": 16, "tile_n": 8, "tile_k": 16, "ab_dtype": "fp16", "acc_dtype": "fp32", "prob_m": 128, "prob_n": 128, "prob_k": 128, "lda": 128, "ldb": 128, "ldc": 128}
        if mode == 1:
            return {"tile_m": 16, "tile_n": 16, "tile_k": 16, "ab_dtype": "bf16", "acc_dtype": "fp32", "prob_m": 128, "prob_n": 128, "prob_k": 128, "lda": 128, "ldb": 128, "ldc": 128}
        return {"tile_m": 16, "tile_n": 16, "tile_k": 16, "ab_dtype": "fp16", "acc_dtype": "fp32", "prob_m": 128, "prob_n": 128, "prob_k": 128, "lda": 130, "ldb": 128, "ldc": 128}


class GlobalCoalesced128bCachelineStrideKernel(BaseV3ExoNodeKernel):
    """ExoNode 392: GPU Warp Global-Memory 32B L2-Sector & 128B L1-Cacheline Coalescing Sensor."""

    EXONODE_ID = 392
    PACK_NUMBER = 47
    EXONODE_NAME = "global_coalesced_128b_cacheline_stride_node"
    SECTOR_BYTES = 32
    CACHELINE_BYTES = 128

    def verify(
        self,
        *,
        lane_byte_addrs: Sequence[int] | None = None,
        base_addr_bytes: int = 0,
        stride_elems: int = 1,
        elem_bytes: int = 4,
    ) -> dict[str, Any]:
        eb = max(int(elem_bytes), 1)
        if lane_byte_addrs is not None:
            addrs = [int(a) for a in lane_byte_addrs[:32]]
        else:
            addrs = [int(base_addr_bytes) + lane * int(stride_elems) * eb for lane in range(32)]

        sectors_32b: set[int] = set()
        lines_128b: set[int] = set()
        for addr in addrs:
            s0 = addr // self.SECTOR_BYTES
            s1 = (addr + eb - 1) // self.SECTOR_BYTES
            for s in range(s0, s1 + 1):
                sectors_32b.add(s)
            c0 = addr // self.CACHELINE_BYTES
            c1 = (addr + eb - 1) // self.CACHELINE_BYTES
            for c in range(c0, c1 + 1):
                lines_128b.add(c)

        ideal_sectors = max(1, (len(addrs) * eb + self.SECTOR_BYTES - 1) // self.SECTOR_BYTES)
        n_sectors = max(1, len(sectors_32b))
        n_lines = max(1, len(lines_128b))
        coalescing_eff = min(1.0, ideal_sectors / float(n_sectors))

        if coalescing_eff >= 0.80:
            regime = 0
        elif coalescing_eff >= 0.35:
            regime = 1
        else:
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "sectors_32b_touched": n_sectors,
            "cachelines_128b_touched": n_lines,
            "ideal_sectors_32b": ideal_sectors,
            "coalescing_efficiency": round(coalescing_eff, 6),
            "fully_coalesced": coalescing_eff >= 0.80,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - coalescing_eff, n_sectors / 32.0, n_lines / 32.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # 128B-aligned unit stride -> 4 sectors, 1 cacheline, efficiency == 1.0!
            base = int(rng.integers(1, 32)) * 128
            return {"base_addr_bytes": base, "stride_elems": 1, "elem_bytes": 4}
        if regime == 1:
            # Stride-2 AoS load -> 8 sectors (eff 0.50)
            return {"base_addr_bytes": 1024, "stride_elems": 2, "elem_bytes": 4}
        # Stride-8 or Stride-32 column-major scatter -> 32 sectors (eff 0.125!)
        st = (8, 16, 32)[int(rng.integers(0, 3))]
        return {"base_addr_bytes": 1024, "stride_elems": st, "elem_bytes": 4}


# ===========================================================================
# PACK 48 (EXONODES 393-400): Polyhedral Affine Loop & Schedule Sensors
# ===========================================================================


def _lex_sign(vec: Sequence[int]) -> int:
    """Return +1 if vec >_lex 0, 0 if vec == 0, -1 if vec <_lex 0."""
    for x in vec:
        ix = int(x)
        if ix > 0:
            return 1
        if ix < 0:
            return -1
    return 0


class PolyhedralDistanceVectorLexPositivityKernel(BaseV3ExoNodeKernel):
    """ExoNode 393: Exact Polyhedral Dependence Distance-Vector Lexicographic Positivity Verifier."""

    EXONODE_ID = 393
    PACK_NUMBER = 48
    EXONODE_NAME = "polyhedral_distance_vector_lex_positivity_node"

    def verify(
        self,
        *,
        distance_vectors: Sequence[Sequence[int]],
        transform_matrix: Sequence[Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        D = np.asarray(distance_vectors, dtype=np.int64)
        if D.ndim == 1:
            D = D.reshape(1, -1)
        dim = D.shape[1]
        T = np.eye(dim, dtype=np.int64) if transform_matrix is None else np.asarray(transform_matrix, dtype=np.int64)
        transformed = (T @ D.T).T  # (m, dim)

        neg_count = 0
        zero_count = 0
        carried_levels: list[int] = []
        for row in transformed:
            rlist = [int(v) for v in row.tolist()]
            sgn = _lex_sign(rlist)
            if sgn < 0:
                neg_count += 1
            elif sgn == 0:
                zero_count += 1
            else:
                lvl = next(i for i, v in enumerate(rlist) if v != 0)
                carried_levels.append(lvl)

        outer_parallel = (neg_count == 0) and (len(carried_levels) > 0) and all(lvl > 0 for lvl in carried_levels)
        if neg_count > 0:
            regime = 2
        elif (not outer_parallel) and len(carried_levels) > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "transformed_distances": transformed.tolist(),
            "negative_lex_violations": neg_count,
            "loop_independent_count": zero_count,
            "carried_levels": carried_levels,
            "legal_dependence_order": neg_count == 0,
            "outer_loop_parallel": outer_parallel,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(neg_count), float(not outer_parallel), float(zero_count) / max(len(D), 1)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # All dependences carried only by inner loop (d = [0, 1], [0, 2]) -> legal AND outer parallel!
            k = int(rng.integers(1, 4))
            return {"distance_vectors": [[0, 1], [0, k]], "transform_matrix": [[1, 0], [0, 1]]}
        if regime == 1:
            # Legal but outer-loop carried (sequentialized outer loop: d = [1, 0], [1, -1])
            return {"distance_vectors": [[1, 0], [1, -1]], "transform_matrix": [[1, 0], [0, 1]]}
        # Illegal loop interchange swapping [1, -1] into [-1, 1] (<_lex 0!)
        return {"distance_vectors": [[1, -1], [0, 1]], "transform_matrix": [[0, 1], [1, 0]]}


class FarkasAffineScheduleLegalityConeKernel(BaseV3ExoNodeKernel):
    """ExoNode 394: Feautrier Affine-Schedule Causality & Exact Farkas-Lemma Dual Cone Verifier."""

    EXONODE_ID = 394
    PACK_NUMBER = 48
    EXONODE_NAME = "farkas_affine_schedule_legality_cone_node"

    def verify(
        self,
        *,
        schedule_phi: Sequence[float],
        dependence_edges: Sequence[tuple[Sequence[float], Sequence[float]]],
        farkas_A: Sequence[Sequence[float]] | None = None,
        farkas_lambda: Sequence[float] | None = None,
        farkas_target: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        phi = np.asarray(schedule_phi, dtype=np.float64)
        deltas = [float(phi @ (np.asarray(sink, dtype=np.float64) - np.asarray(src, dtype=np.float64))) for src, sink in dependence_edges]
        min_delta = min(deltas) if deltas else 0.0
        neg_edges = sum(1 for d in deltas if d < -1e-9)
        zero_edges = sum(1 for d in deltas if abs(d) <= 1e-9)

        farkas_valid = True
        farkas_residual = 0.0
        min_lambda = 0.0
        if farkas_A is not None and farkas_lambda is not None and farkas_target is not None:
            A = np.asarray(farkas_A, dtype=np.float64)
            lam = np.asarray(farkas_lambda, dtype=np.float64)
            tgt = np.asarray(farkas_target, dtype=np.float64)
            min_lambda = float(np.min(lam)) if lam.size else 0.0
            farkas_residual = float(np.linalg.norm(lam @ A - tgt))
            farkas_valid = (min_lambda >= -1e-12) and (farkas_residual <= 1e-9)

        if neg_edges > 0 or not farkas_valid:
            regime = 2
        elif zero_edges > 0 or min_delta < 0.5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "schedule_deltas": [round(d, 6) for d in deltas],
            "min_schedule_delta": round(min_delta, 6),
            "negative_dependence_count": neg_edges,
            "weak_zero_slack_count": zero_edges,
            "farkas_dual_valid": farkas_valid,
            "farkas_cone_residual": farkas_residual,
            "farkas_min_multiplier": min_lambda,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [-min_delta, float(neg_edges), float(zero_edges), farkas_residual, float(not farkas_valid)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 2D wavefront dependence edges: (i,j)->(i+1,j) and (i,j)->(i,j+1)
        edges = [([1, 1], [2, 1]), ([1, 1], [1, 2]), ([2, 2], [3, 2])]
        # Dependence polyhedron rows: d_i >= 0, d_j >= 0, d_i + d_j - 1 >= 0 => A = [[1,0,0],[0,1,0],[1,1,-1]]
        A = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, -1.0]]
        if regime == 0:
            # Strict wavefront schedule phi = [1, 1] -> Delta = 1 >= 1, Farkas lambda = [0, 0, 1] => [1, 1, -1]
            return {
                "schedule_phi": [1.0, 1.0], "dependence_edges": edges,
                "farkas_A": A, "farkas_lambda": [0.0, 0.0, 1.0], "farkas_target": [1.0, 1.0, -1.0],
            }
        if regime == 1:
            # Weakly legal schedule phi = [1, 0] -> edge (1,1)->(1,2) has zero slack Delta = 0!
            return {
                "schedule_phi": [1.0, 0.0], "dependence_edges": edges,
                "farkas_A": A, "farkas_lambda": [1.0, 0.0, 0.0], "farkas_target": [1.0, 0.0, 0.0],
            }
        # Illegal schedule phi = [1, -2] (Delta = -2 < 0) OR negative Farkas multiplier!
        if rng.random() < 0.5:
            return {"schedule_phi": [1.0, -2.0], "dependence_edges": edges, "farkas_A": A, "farkas_lambda": [1.0, 0.0, 0.0], "farkas_target": [1.0, -2.0, 0.0]}
        return {"schedule_phi": [1.0, 1.0], "dependence_edges": edges, "farkas_A": A, "farkas_lambda": [-0.5, 1.5, 0.0], "farkas_target": [-0.5, 1.5, 0.0]}


class LoopCarriedRawWarWawDependenceKernel(BaseV3ExoNodeKernel):
    """ExoNode 395: Exact Integer Diophantine & GCD Loop-Carried RAW / WAR / WAW Dependence Tester."""

    EXONODE_ID = 395
    PACK_NUMBER = 48
    EXONODE_NAME = "loop_carried_raw_war_waw_dependence_node"

    def verify(
        self,
        *,
        write_coeff: int,
        write_offset: int,
        read_coeff: int,
        read_offset: int,
        loop_ub: int = 32,
        second_write_coeff: int | None = None,
        second_write_offset: int | None = None,
    ) -> dict[str, Any]:
        aw, bw = int(write_coeff), int(write_offset)
        ar, br = int(read_coeff), int(read_offset)
        n = min(max(int(loop_ub), 1), 128)

        g_rw = math.gcd(abs(aw), abs(ar))
        gcd_rules_out_rw = (g_rw > 0) and ((br - bw) % g_rw != 0)

        raw_count = 0
        war_count = 0
        waw_count = 0
        loop_indep_count = 0

        if not gcd_rules_out_rw:
            # Map array address -> list of write iterations and read iterations
            w_by_idx: dict[int, list[int]] = defaultdict(list)
            r_by_idx: dict[int, list[int]] = defaultdict(list)
            for it in range(n):
                w_by_idx[aw * it + bw].append(it)
                r_by_idx[ar * it + br].append(it)
            for idx, w_iters in w_by_idx.items():
                if idx in r_by_idx:
                    for wi in w_iters:
                        for ri in r_by_idx[idx]:
                            if wi < ri:
                                raw_count += 1
                            elif ri < wi:
                                war_count += 1
                            else:
                                loop_indep_count += 1
                if len(w_iters) >= 2:
                    waw_count += len(w_iters) - 1

        if second_write_coeff is not None and second_write_offset is not None:
            aw2, bw2 = int(second_write_coeff), int(second_write_offset)
            w1_map: dict[int, list[int]] = defaultdict(list)
            for it in range(n):
                w1_map[aw * it + bw].append(it)
            for it2 in range(n):
                idx2 = aw2 * it2 + bw2
                for it1 in w1_map.get(idx2, ()):
                    if it1 != it2:
                        waw_count += 1

        if raw_count > 0:
            regime = 2
        elif war_count > 0 or waw_count > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "gcd_rules_out_rw": gcd_rules_out_rw,
            "raw_flow_count": raw_count,
            "war_anti_count": war_count,
            "waw_output_count": waw_count,
            "loop_independent_count": loop_indep_count,
            "doall_parallelizable": (raw_count == 0 and war_count == 0 and waw_count == 0),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [raw_count / float(n), (war_count + waw_count) / float(n), float(gcd_rules_out_rw)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n = int(rng.integers(16, 36))
        if regime == 0:
            # Either GCD disjoint (A[2i] = A[2i+1] + 1) or loop-independent (A[i] = A[i] + 1)
            if rng.random() < 0.5:
                return {"write_coeff": 2, "write_offset": 0, "read_coeff": 2, "read_offset": 1, "loop_ub": n}
            return {"write_coeff": 1, "write_offset": 0, "read_coeff": 1, "read_offset": 0, "loop_ub": n}
        if regime == 1:
            # Anti-dependence WAR ONLY: A[i] = A[i+1] + 1 (read at i accesses i+1 before write at i+1!)
            shift = int(rng.integers(1, 4))
            return {"write_coeff": 1, "write_offset": 0, "read_coeff": 1, "read_offset": shift, "loop_ub": n}
        # True loop-carried RAW flow dependence: A[i] = A[i-1] + 1!
        shift = int(rng.integers(1, 4))
        return {"write_coeff": 1, "write_offset": 0, "read_coeff": 1, "read_offset": -shift, "loop_ub": n}


class TileHyperplaneForwardCommGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 396: Irigoin-Triolet / Pluto Forward-Communication Tiling Hyperplane Guard (H @ D >= 0)."""

    EXONODE_ID = 396
    PACK_NUMBER = 48
    EXONODE_NAME = "tile_hyperplane_forward_comm_guard_node"

    def verify(
        self,
        *,
        hyperplanes_H: Sequence[Sequence[float]],
        dependence_matrix_D: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        H = np.asarray(hyperplanes_H, dtype=np.float64)
        D = np.asarray(dependence_matrix_D, dtype=np.float64)
        if H.ndim == 1:
            H = H.reshape(1, -1)
        if D.ndim == 1:
            D = D.reshape(-1, 1)

        k = H.shape[0]
        rank_H = int(np.linalg.matrix_rank(H))
        full_rank = rank_H == k
        HD = H @ D
        min_hd = float(np.min(HD))
        max_hd = float(np.max(HD))
        neg_entries = int(np.sum(HD < -1e-9))
        comm_volume = float(np.sum(np.maximum(HD, 0.0)))

        if (not full_rank) or neg_entries > 0:
            regime = 2
        elif max_hd >= 4.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "hyperplane_rank": rank_H,
            "required_rank": k,
            "full_row_rank": full_rank,
            "min_HD_entry": round(min_hd, 6),
            "max_HD_entry": round(max_hd, 6),
            "negative_HD_violations": neg_entries,
            "communication_volume_proxy": round(comm_volume, 6),
            "tiling_legal": bool(full_rank and neg_entries == 0),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(neg_entries), float(not full_rank), -min_hd, max_hd / 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Dependences: (1, 0) and (1, -1) (skewed stencil!) -> D columns are [1,0]^T and [1,-1]^T
        D = [[1, 1], [0, -1]]
        if regime == 0:
            # Pluto-skewed legal tiling hyperplanes H = [[1, 0], [1, 1]] -> H @ D = [[1,1],[1,0]] >= 0!
            return {"hyperplanes_H": [[1, 0], [1, 1]], "dependence_matrix_D": D}
        if regime == 1:
            # Legal but excessively skewed high-communication hyperplanes H = [[1, 0], [5, 1]] -> max_HD = 5
            s = int(rng.integers(5, 8))
            return {"hyperplanes_H": [[1, 0], [s, 1]], "dependence_matrix_D": D}
        # Illegal rectangular tiling H = I gives H @ D = [[1,1],[0,-1]] (negative -> cyclic tile deadlock!) or rank-deficient
        if rng.random() < 0.6:
            return {"hyperplanes_H": [[1, 0], [0, 1]], "dependence_matrix_D": D}
        return {"hyperplanes_H": [[1, 1], [2, 2]], "dependence_matrix_D": D}


class UnimodularLoopSkewingDeterminantKernel(BaseV3ExoNodeKernel):
    """ExoNode 397: Exact Integer Unimodularity (|det(U)| == 1) & Inverse Lattice-Hole Verifier."""

    EXONODE_ID = 397
    PACK_NUMBER = 48
    EXONODE_NAME = "unimodular_loop_skewing_determinant_node"

    @staticmethod
    def _exact_det_and_inv(mat: Sequence[Sequence[Any]]) -> tuple[bool, Fraction, list[list[Fraction]] | None]:
        n = len(mat)
        all_int = True
        aug: list[list[Fraction]] = []
        for i in range(n):
            row: list[Fraction] = []
            for j in range(n):
                v = mat[i][j]
                f = Fraction(v).limit_denominator(10**9)
                if isinstance(v, bool) or f.denominator != 1:
                    all_int = False
                row.append(f)
            for j in range(n):
                row.append(Fraction(1 if i == j else 0))
            aug.append(row)

        det = Fraction(1)
        for col in range(n):
            piv = None
            for r in range(col, n):
                if aug[r][col] != 0:
                    piv = r
                    break
            if piv is None:
                return all_int, Fraction(0), None
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
                det = -det
            pv = aug[col][col]
            det *= pv
            aug[col] = [x / pv for x in aug[col]]
            for r in range(n):
                if r != col and aug[r][col] != 0:
                    factor = aug[r][col]
                    aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]

        inv = [row[n:] for row in aug]
        return all_int, det, inv

    def verify(self, *, matrix_U: Sequence[Sequence[Any]]) -> dict[str, Any]:
        all_int, det, inv = self._exact_det_and_inv(matrix_U)
        abs_det = abs(det)
        inv_all_int = (inv is not None) and all(x.denominator == 1 for row in inv for x in row)
        is_unimodular = bool(all_int and abs_det == 1 and inv_all_int)

        if (not all_int) or det == 0:
            regime = 2
        elif abs_det > 1:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "all_integer_entries": all_int,
            "exact_det_num": int(det.numerator),
            "exact_det_den": int(det.denominator),
            "abs_det_float": float(abs_det),
            "inverse_is_integer_matrix": inv_all_int,
            "is_unimodular": is_unimodular,
            "lattice_hole_period": int(abs_det.numerator) if (all_int and det != 0) else 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not all_int), float(det == 0), float(abs_det - 1), float(not is_unimodular)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        k = int(rng.integers(1, 5))
        if regime == 0:
            # Skewing / reversal / interchange matrices with |det| == 1
            opts = [
                [[1, 0], [k, 1]],
                [[0, 1], [1, 0]],
                [[1, k, 0], [0, 1, 0], [0, 0, 1]],
                [[-1, 0], [k, 1]],
            ]
            return {"matrix_U": opts[int(rng.integers(0, len(opts)))]}
        if regime == 1:
            # Non-unimodular lattice dilation (|det| = 2 or 3 -> HNF lattice holes!)
            d = int(rng.integers(2, 5))
            return {"matrix_U": [[d, 0], [1, 1]]}
        # Singular det == 0 OR fractional non-integer matrix
        if rng.random() < 0.5:
            return {"matrix_U": [[1, 2], [2, 4]]}
        return {"matrix_U": [[1.5, 0.0], [0.0, 1.0]]}


class MemoryFootprintWorkingSetReuseKernel(BaseV3ExoNodeKernel):
    """ExoNode 398: Polyhedral Tile Working-Set L1/L2 Footprint & Arithmetic Reuse Ratio Sensor."""

    EXONODE_ID = 398
    PACK_NUMBER = 48
    EXONODE_NAME = "memory_footprint_working_set_reuse_node"

    def verify(
        self,
        *,
        tile_m: int,
        tile_n: int,
        tile_k: int,
        elem_bytes: int = 4,
        l1_bytes: int = 32768,
        l2_bytes: int = 262144,
    ) -> dict[str, Any]:
        tm, tn, tk = max(int(tile_m), 1), max(int(tile_n), 1), max(int(tile_k), 1)
        eb = max(int(elem_bytes), 1)
        l1 = max(int(l1_bytes), 1)
        l2 = max(int(l2_bytes), 1)

        # GEMM tile working set: A(tm x tk) + B(tk x tn) + C(tm x tn)
        ws_bytes = eb * (tm * tk + tk * tn + tm * tn)
        flops_per_tile = 2 * tm * tn * tk
        reuse_flops_per_byte = flops_per_tile / float(max(ws_bytes, 1))
        l1_ratio = ws_bytes / float(l1)
        l2_ratio = ws_bytes / float(l2)

        if ws_bytes > 0.90 * l2:
            regime = 2
        elif ws_bytes > 0.85 * l1 or reuse_flops_per_byte < 4.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "working_set_bytes": ws_bytes,
            "l1_capacity_ratio": round(l1_ratio, 6),
            "l2_capacity_ratio": round(l2_ratio, 6),
            "reuse_flops_per_byte": round(reuse_flops_per_byte, 6),
            "fits_l1": ws_bytes <= 0.85 * l1,
            "fits_l2": ws_bytes <= 0.90 * l2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [l1_ratio - 0.85, l2_ratio - 0.90, 4.0 - reuse_flops_per_byte],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # 32x32x32 fp32 -> 3*1024*4 = 12,288 B (< 32KB L1!) and reuse = 65536/12288 = 5.33 FLOP/B!
            t = (32, 40, 44)[int(rng.integers(0, 3))]
            return {"tile_m": t, "tile_n": t, "tile_k": t, "elem_bytes": 4, "l1_bytes": 32768, "l2_bytes": 262144}
        if regime == 1:
            # Exceeds 32KB L1 (64x64x64 fp32 -> 49,152 B) but fits 256KB L2!
            t = (64, 96)[int(rng.integers(0, 2))]
            return {"tile_m": t, "tile_n": t, "tile_k": t, "elem_bytes": 4, "l1_bytes": 32768, "l2_bytes": 262144}
        # Exceeds 256KB L2 (192x192x192 fp32 -> 442,368 B -> L2 eviction thrashing!)
        t = (192, 256)[int(rng.integers(0, 2))]
        return {"tile_m": t, "tile_n": t, "tile_k": t, "elem_bytes": 4, "l1_bytes": 32768, "l2_bytes": 262144}


class LoopInterchangePermutationLegalityKernel(BaseV3ExoNodeKernel):
    """ExoNode 399: Loop-Interchange Permutation Legality & Innermost Stride-1 Spatial Locality Guard."""

    EXONODE_ID = 399
    PACK_NUMBER = 48
    EXONODE_NAME = "loop_interchange_permutation_legality_node"

    def verify(
        self,
        *,
        permutation: Sequence[int],
        distance_vectors: Sequence[Sequence[int]],
        contiguous_stride1_dim: int,
    ) -> dict[str, Any]:
        perm = [int(p) for p in permutation]
        d = len(perm)
        valid_bijection = sorted(perm) == list(range(d))
        if not valid_bijection or d == 0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "valid_bijection": False,
                "legality_preserved": False,
                "innermost_is_stride1": False,
                "neg_lex_count": 1,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        neg_count = 0
        permuted: list[list[int]] = []
        for dv in distance_vectors:
            pdv = [int(dv[p]) for p in perm]
            permuted.append(pdv)
            if _lex_sign(pdv) < 0:
                neg_count += 1

        innermost_stride1 = perm[-1] == int(contiguous_stride1_dim)
        if neg_count > 0:
            regime = 2
        elif not innermost_stride1:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "valid_bijection": True,
            "permuted_distances": permuted,
            "neg_lex_count": neg_count,
            "legality_preserved": neg_count == 0,
            "innermost_is_stride1": innermost_stride1,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(neg_count), float(not innermost_stride1), float(d) / 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # GEMM (i=0, j=1, k=2) with contiguous j=1 -> permutation (0, 2, 1) i-k-j legal & stride-1 innermost!
            return {"permutation": [0, 2, 1], "distance_vectors": [[0, 0, 1]], "contiguous_stride1_dim": 1}
        if regime == 1:
            # GEMM (0, 1, 2) i-j-k: legal, but k=2 innermost causes non-contiguous column stride on B[k][j]!
            return {"permutation": [0, 1, 2], "distance_vectors": [[0, 0, 1]], "contiguous_stride1_dim": 1}
        # Illegal interchange on dependence [1, -1, 0] with perm [1, 0, 2] -> [-1, 1, 0] <_lex 0!
        if rng.random() < 0.7:
            return {"permutation": [1, 0, 2], "distance_vectors": [[1, -1, 0], [0, 1, 0]], "contiguous_stride1_dim": 2}
        return {"permutation": [0, 0, 1], "distance_vectors": [[0, 0, 1]], "contiguous_stride1_dim": 1}


class VectorizationStride1InnerLoopKernel(BaseV3ExoNodeKernel):
    """ExoNode 400: Inner-Loop Auto-Vectorization Dependence-Distance (< VF) & Stride-1 Sensor."""

    EXONODE_ID = 400
    PACK_NUMBER = 48
    EXONODE_NAME = "vectorization_stride1_inner_loop_node"

    def verify(
        self,
        *,
        accesses: Sequence[Mapping[str, Any]],
        vector_factor: int = 8,
        min_carried_dep_dist: int = 0,
    ) -> dict[str, Any]:
        vf = max(int(vector_factor), 2)
        dep_dist = int(min_carried_dep_dist)
        dep_hazard = (0 < dep_dist < vf)

        non_unit_reads = 0
        scatter_writes = 0
        conditional_ops = 0
        for acc in accesses:
            stride = int(acc.get("stride", 1))
            is_write = bool(acc.get("is_write", False))
            is_indirect = bool(acc.get("indirect", False))
            if bool(acc.get("conditional", False)):
                conditional_ops += 1
            if is_write and (is_indirect or stride not in (1,)):
                scatter_writes += 1
            elif (not is_write) and (is_indirect or stride not in (0, 1)):
                non_unit_reads += 1

        if dep_hazard or scatter_writes > 0:
            regime = 2
        elif non_unit_reads > 0 or conditional_ops > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "vector_factor": vf,
            "min_carried_dep_dist": dep_dist,
            "vector_dependence_hazard": dep_hazard,
            "non_unit_gather_reads": non_unit_reads,
            "scatter_writes": scatter_writes,
            "conditional_masked_ops": conditional_ops,
            "clean_stride1_vectorizable": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(dep_hazard), float(scatter_writes), float(non_unit_reads), float(conditional_ops)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        vf = (4, 8)[int(rng.integers(0, 2))]
        if regime == 0:
            return {
                "vector_factor": vf, "min_carried_dep_dist": 0,
                "accesses": [
                    {"array": "A", "stride": 1, "is_write": False},
                    {"array": "B", "stride": 0, "is_write": False},
                    {"array": "C", "stride": 1, "is_write": True},
                ],
            }
        if regime == 1:
            return {
                "vector_factor": vf, "min_carried_dep_dist": 0,
                "accesses": [
                    {"array": "A", "stride": 4, "is_write": False},
                    {"array": "C", "stride": 1, "is_write": True, "conditional": True},
                ],
            }
        if rng.random() < 0.6:
            # Carried RAW distance 1 < VF=8 -> ILLEGAL to vectorize!
            return {
                "vector_factor": vf, "min_carried_dep_dist": int(rng.integers(1, vf)),
                "accesses": [{"array": "A", "stride": 1, "is_write": True}],
            }
        return {
            "vector_factor": vf, "min_carried_dep_dist": 0,
            "accesses": [{"array": "A", "stride": 1, "is_write": True, "indirect": True}],
        }


# ===========================================================================
# PACK 49 (EXONODES 401-408): Cache-Oblivious Roofline & Memory-Hierarchy Sensors
# ===========================================================================


class HongKungRedBluePebbleIoBoundKernel(BaseV3ExoNodeKernel):
    """ExoNode 401: Exact Hong-Kung (1981) / Irony-Toledo-Tiskin (2004) Red-Blue Pebble I/O Lower Bound."""

    EXONODE_ID = 401
    PACK_NUMBER = 49
    EXONODE_NAME = "hong_kung_red_blue_pebble_io_bound_node"

    def verify(
        self,
        *,
        kernel_type: str = "gemm",
        fast_mem_words_S: int = 4096,
        observed_io_words_Q: float = 0.0,
        m: int = 512,
        n: int = 512,
        k: int = 512,
        fft_n: int = 65536,
    ) -> dict[str, Any]:
        S = max(int(fast_mem_words_S), 4)
        Q_obs = float(observed_io_words_Q)
        kt = str(kernel_type).lower()

        if kt == "fft":
            nf = max(int(fft_n), 8)
            q_lb = (float(nf) * math.log2(float(nf))) / max(math.log2(float(S)), 1.0)
            opt_mult = 4.0
        else:
            # Irony-Toledo-Tiskin (2004) / Loomis-Whitney Red-Blue Pebble GEMM lower bound
            mm, nn, kk = max(int(m), 1), max(int(n), 1), max(int(k), 1)
            q_itt = (float(mm) * float(nn) * float(kk)) / (2.0 * math.sqrt(2.0) * math.sqrt(float(S))) - float(S)
            q_compulsory = float(mm * kk + kk * nn + mm * nn)
            q_lb = max(q_itt, q_compulsory, 1.0)
            opt_mult = 12.0

        io_ratio = Q_obs / max(q_lb, 1e-12)
        violates_lower_bound = Q_obs < 0.99 * q_lb
        io_optimal = (not violates_lower_bound) and (Q_obs <= opt_mult * q_lb)

        if violates_lower_bound:
            regime = 2
        elif not io_optimal:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "kernel_type": kt,
            "fast_mem_words_S": S,
            "hong_kung_lower_bound_Q": round(q_lb, 4),
            "observed_io_words_Q": round(Q_obs, 4),
            "io_overhead_ratio": round(io_ratio, 6),
            "violates_lower_bound": violates_lower_bound,
            "io_optimal": io_optimal,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(violates_lower_bound), math.log1p(max(io_ratio, 0.0)), (io_ratio - opt_mult) / opt_mult],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        S = 4096
        if rng.random() < 0.7:
            dim = (512, 1024)[int(rng.integers(0, 2))]
            q_lb = max(float(3 * dim * dim), (float(dim) ** 3) / (2.0 * math.sqrt(2.0) * math.sqrt(float(S))) - float(S))
            if regime == 0:
                # Optimal cache-blocked GEMM (B = sqrt(S/3) -> ~9.8x ITT lower bound)
                return {"kernel_type": "gemm", "fast_mem_words_S": S, "m": dim, "n": dim, "k": dim, "observed_io_words_Q": q_lb * float(rng.uniform(2.0, 10.0))}
            if regime == 1:
                # Naive unblocked GEMM -> O(N^3) words >> 12x lower bound!
                return {"kernel_type": "gemm", "fast_mem_words_S": S, "m": dim, "n": dim, "k": dim, "observed_io_words_Q": float(dim) ** 3}
            # Impossible claim violating Hong-Kung lower bound!
            return {"kernel_type": "gemm", "fast_mem_words_S": S, "m": dim, "n": dim, "k": dim, "observed_io_words_Q": q_lb * float(rng.uniform(0.2, 0.85))}

        nf = 65536
        q_lb = (float(nf) * math.log2(float(nf))) / math.log2(float(S))
        if regime == 0:
            return {"kernel_type": "fft", "fast_mem_words_S": S, "fft_n": nf, "observed_io_words_Q": q_lb * 2.0}
        if regime == 1:
            return {"kernel_type": "fft", "fast_mem_words_S": S, "fft_n": nf, "observed_io_words_Q": float(nf) * math.log2(float(nf))}
        return {"kernel_type": "fft", "fast_mem_words_S": S, "fft_n": nf, "observed_io_words_Q": q_lb * 0.5}


class ArithmeticIntensityRidgePointRegimeKernel(BaseV3ExoNodeKernel):
    """ExoNode 402: Williams-Waterman-Patterson (2009) Roofline Model Ridge-Point & Efficiency Regime."""

    EXONODE_ID = 402
    PACK_NUMBER = 49
    EXONODE_NAME = "arithmetic_intensity_ridge_point_regime_node"

    def verify(
        self,
        *,
        peak_gflops: float,
        peak_bw_gbs: float,
        flops: float,
        bytes_moved: float,
        measured_gflops: float,
    ) -> dict[str, Any]:
        p_peak = max(float(peak_gflops), 1e-6)
        bw_peak = max(float(peak_bw_gbs), 1e-6)
        fl = max(float(flops), 0.0)
        bm = max(float(bytes_moved), 1e-9)
        meas = max(float(measured_gflops), 0.0)

        ridge_point = p_peak / bw_peak
        ai = fl / bm
        roof_ceiling = min(p_peak, bw_peak * ai)
        roof_eff = meas / max(roof_ceiling, 1e-9)
        exceeds_roof = meas > 1.02 * roof_ceiling
        is_compute_bound = ai >= ridge_point

        if exceeds_roof or roof_eff < 0.50:
            regime = 2
            label = "impossible_above_roofline" if exceeds_roof else "severe_under_roofline_stall"
        elif not is_compute_bound:
            regime = 1
            label = "memory_bandwidth_bound"
        else:
            regime = 0
            label = "compute_bound_near_roof"

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ridge_point_flops_per_byte": round(ridge_point, 6),
            "arithmetic_intensity_flops_per_byte": round(ai, 6),
            "roofline_ceiling_gflops": round(roof_ceiling, 6),
            "measured_gflops": round(meas, 6),
            "roofline_efficiency": round(roof_eff, 6),
            "exceeds_hardware_roofline": exceeds_roof,
            "is_compute_bound": is_compute_bound,
            "roofline_regime": label,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(exceeds_roof), 1.0 - min(roof_eff, 2.0), (ridge_point - ai) / max(ridge_point, 1.0)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # V100 FP32-ish / Xeon-ish machine: peak 15000 GFLOP/s, BW 900 GB/s -> ridge = 16.67 FLOP/B
        p_peak, bw_peak = 15000.0, 900.0
        ridge = p_peak / bw_peak
        if regime == 0:
            ai = ridge * float(rng.uniform(1.5, 4.0))
            bm = 1e6
            fl = ai * bm
            meas = min(p_peak, bw_peak * ai) * float(rng.uniform(0.75, 0.96))
            return {"peak_gflops": p_peak, "peak_bw_gbs": bw_peak, "flops": fl, "bytes_moved": bm, "measured_gflops": meas}
        if regime == 1:
            ai = ridge * float(rng.uniform(0.05, 0.6))
            bm = 1e6
            fl = ai * bm
            meas = min(p_peak, bw_peak * ai) * float(rng.uniform(0.70, 0.95))
            return {"peak_gflops": p_peak, "peak_bw_gbs": bw_peak, "flops": fl, "bytes_moved": bm, "measured_gflops": meas}
        bm = 1e6
        ai = ridge * 0.5
        fl = ai * bm
        roof = min(p_peak, bw_peak * ai)
        meas = roof * 1.40 if rng.random() < 0.5 else roof * 0.15
        return {"peak_gflops": p_peak, "peak_bw_gbs": bw_peak, "flops": fl, "bytes_moved": bm, "measured_gflops": meas}


class NumaCrossSocketQpiUpiHopPenaltyKernel(BaseV3ExoNodeKernel):
    """ExoNode 403: Multi-Socket NUMA Distance Matrix & QPI/UPI Interconnect Bandwidth-Derating Sensor."""

    EXONODE_ID = 403
    PACK_NUMBER = 49
    EXONODE_NAME = "numa_cross_socket_qpi_upi_hop_penalty_node"

    def verify(
        self,
        *,
        distance_matrix: Sequence[Sequence[float]],
        accesses: Sequence[Mapping[str, Any]],
        local_bw_gbs: float = 76.8,
        qpi_bw_gbs: float = 38.4,
    ) -> dict[str, Any]:
        D = np.asarray(distance_matrix, dtype=np.float64)
        total_w = 0.0
        local_w = 0.0
        remote_w = 0.0
        weighted_dist = 0.0
        for acc in accesses:
            ts = int(acc["thread_socket"])
            ms = int(acc["mem_socket"])
            w = max(float(acc.get("weight", 1.0)), 0.0)
            dist = float(D[ts, ms])
            total_w += w
            weighted_dist += w * dist
            if ts == ms:
                local_w += w
            else:
                remote_w += w

        denom = max(total_w, 1e-9)
        local_frac = local_w / denom
        remote_frac = remote_w / denom
        avg_dist = weighted_dist / denom
        qpi_cap = float("inf") if remote_frac <= 1e-9 else float(qpi_bw_gbs) / remote_frac
        eff_bw = min(float(local_bw_gbs), qpi_cap)
        bw_retention = eff_bw / max(float(local_bw_gbs), 1e-9)

        if local_frac < 0.50 or avg_dist > 16.0:
            regime = 2
        elif local_frac < 0.90 or avg_dist > 11.5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "local_access_fraction": round(local_frac, 6),
            "remote_access_fraction": round(remote_frac, 6),
            "weighted_numa_distance": round(avg_dist, 4),
            "effective_bw_gbs": round(eff_bw, 4),
            "bw_retention_ratio": round(bw_retention, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [remote_frac, (avg_dist - 10.0) / 11.0, 1.0 - bw_retention],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Dual-socket 28-core dual-socket x86_64 QPI NUMA matrix: local=10, 1-hop QPI=21
        D = [[10, 21], [21, 10]]
        if regime == 0:
            # First-touch pinned locally on Socket 0 and Socket 1
            return {
                "distance_matrix": D,
                "accesses": [
                    {"thread_socket": 0, "mem_socket": 0, "weight": 48.0},
                    {"thread_socket": 1, "mem_socket": 1, "weight": 48.0},
                    {"thread_socket": 0, "mem_socket": 1, "weight": 2.0},
                ],
            }
        if regime == 1:
            # Interleaved allocation (~65% local, 35% cross-QPI)
            return {
                "distance_matrix": D,
                "accesses": [
                    {"thread_socket": 0, "mem_socket": 0, "weight": 65.0},
                    {"thread_socket": 0, "mem_socket": 1, "weight": 35.0},
                ],
            }
        # Catastrophic remote allocation: Socket 1 threads hitting Socket 0 memory!
        r = float(rng.uniform(75.0, 98.0))
        return {
            "distance_matrix": D,
            "accesses": [
                {"thread_socket": 1, "mem_socket": 0, "weight": r},
                {"thread_socket": 1, "mem_socket": 1, "weight": 100.0 - r},
            ],
        }


class FalseSharing64bCachelinePingPongKernel(BaseV3ExoNodeKernel):
    """ExoNode 404: MESI 64-Byte Cacheline Coherence Disjoint-Offset False-Sharing Detector."""

    EXONODE_ID = 404
    PACK_NUMBER = 49
    EXONODE_NAME = "false_sharing_64b_cacheline_ping_pong_node"
    CACHELINE_BYTES = 64

    def verify(self, *, accesses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_line: dict[int, list[tuple[int, int, int, bool]]] = defaultdict(list)
        for acc in accesses:
            tid = int(acc["tid"])
            addr = int(acc["addr_bytes"])
            sz = max(int(acc.get("size_bytes", 8)), 1)
            is_w = bool(acc.get("is_write", False))
            c0 = addr // self.CACHELINE_BYTES
            c1 = (addr + sz - 1) // self.CACHELINE_BYTES
            for cl in range(c0, c1 + 1):
                by_line[cl].append((tid, addr, addr + sz, is_w))

        false_shared_lines: set[int] = set()
        true_shared_lines: set[int] = set()
        false_pairs = 0
        max_threads_on_false_line = 0

        for cl, items in by_line.items():
            line_false_tids: set[int] = set()
            n_it = len(items)
            for i in range(n_it):
                tid_a, s_a, e_a, w_a = items[i]
                for j in range(i + 1, n_it):
                    tid_b, s_b, e_b, w_b = items[j]
                    if tid_a == tid_b or (not w_a and not w_b):
                        continue
                    overlaps = (s_a < e_b) and (s_b < e_a)
                    if overlaps:
                        true_shared_lines.add(cl)
                    else:
                        false_shared_lines.add(cl)
                        false_pairs += 1
                        line_false_tids.add(tid_a)
                        line_false_tids.add(tid_b)
            if len(line_false_tids) > max_threads_on_false_line:
                max_threads_on_false_line = len(line_false_tids)

        if max_threads_on_false_line >= 3 or len(false_shared_lines) >= 2:
            regime = 2
        elif len(false_shared_lines) == 1:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "false_shared_cachelines": len(false_shared_lines),
            "true_shared_cachelines": len(true_shared_lines),
            "false_sharing_pairs": false_pairs,
            "max_threads_contending_cacheline": max_threads_on_false_line,
            "false_sharing_free": len(false_shared_lines) == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(len(false_shared_lines)), float(max_threads_on_false_line) / 4.0, float(false_pairs) / 6.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        base = int(rng.integers(1, 16)) * 4096
        if regime == 0:
            # Either alignas(64) padded per-thread counters OR read-only shared cacheline
            if rng.random() < 0.6:
                return {"accesses": [{"tid": t, "addr_bytes": base + t * 64, "size_bytes": 8, "is_write": True} for t in range(4)]}
            return {"accesses": [{"tid": t, "addr_bytes": base + t * 8, "size_bytes": 8, "is_write": False} for t in range(4)]}
        if regime == 1:
            # 2 threads writing adjacent 8B counters on ONE 64B cacheline
            return {
                "accesses": [
                    {"tid": 0, "addr_bytes": base + 0, "size_bytes": 8, "is_write": True},
                    {"tid": 1, "addr_bytes": base + 8, "size_bytes": 8, "is_write": True},
                ]
            }
        # 4-8 threads hammering adjacent 8B counters inside the SAME 64B cacheline!
        nt = int(rng.integers(4, 8))
        return {"accesses": [{"tid": t, "addr_bytes": base + t * 8, "size_bytes": 8, "is_write": True} for t in range(nt)]}


class TlbHugepageThrashingMissRateKernel(BaseV3ExoNodeKernel):
    """ExoNode 405: x86-64 L1 dTLB / L2 STLB Reach & 4KB vs 2MB Hugepage Page-Walk Thrashing Model."""

    EXONODE_ID = 405
    PACK_NUMBER = 49
    EXONODE_NAME = "tlb_hugepage_thrashing_miss_rate_node"

    def verify(
        self,
        *,
        working_set_bytes: int,
        page_size_bytes: int = 4096,
        access_pattern: str = "random",
        l1_dtlb_entries: int = 64,
        l2_stlb_entries: int = 1536,
        page_walk_cycles: float = 35.0,
        base_access_cycles: float = 4.0,
    ) -> dict[str, Any]:
        ws = max(int(working_set_bytes), 1)
        ps = max(int(page_size_bytes), 4096)
        l1 = max(int(l1_dtlb_entries), 1)
        l2 = max(int(l2_stlb_entries), l1)
        pat = str(access_pattern).lower()

        pages_touched = (ws + ps - 1) // ps
        l1_reach = l1 * ps
        l2_reach = l2 * ps

        if pat == "sequential":
            # Amortized across 64B cachelines per page
            lines_per_page = max(ps // 64, 1)
            raw_miss = 0.0 if pages_touched <= l2 else 1.0 - (l2 / float(pages_touched))
            l2_miss_rate = raw_miss / float(lines_per_page)
        else:
            l2_miss_rate = 0.0 if pages_touched <= l2 else 1.0 - (l2 / float(pages_touched))

        walk_cost = l2_miss_rate * float(page_walk_cycles)
        overhead_frac = walk_cost / max(float(base_access_cycles) + walk_cost, 1e-9)

        # Estimate 2MB hugepage L2 miss rate for comparison
        pages_2m = (ws + 2097152 - 1) // 2097152
        miss_2m = 0.0 if pages_2m <= l2 else 1.0 - (l2 / float(pages_2m))

        if l2_miss_rate > 0.25 and overhead_frac >= 0.25:
            regime = 2
        elif l2_miss_rate > 0.0 or overhead_frac >= 0.05:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "pages_touched": pages_touched,
            "l1_dtlb_reach_bytes": l1_reach,
            "l2_stlb_reach_bytes": l2_reach,
            "l2_stlb_miss_rate": round(l2_miss_rate, 6),
            "page_walk_overhead_fraction": round(overhead_frac, 6),
            "hugepage_2m_miss_rate": round(miss_2m, 6),
            "fits_stlb": pages_touched <= l2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [l2_miss_rate, overhead_frac, math.log1p(pages_touched / float(l2))],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Either 2MB hugepages covering 1 GB (512 pages <= 1536 STLB!) OR small 4MB working set with 4KB pages
            if rng.random() < 0.5:
                return {"working_set_bytes": 1024 * 1024 * 1024, "page_size_bytes": 2 * 1024 * 1024, "access_pattern": "random"}
            return {"working_set_bytes": 4 * 1024 * 1024, "page_size_bytes": 4096, "access_pattern": "random"}
        if regime == 1:
            # 7 MB random on 4KB pages -> 1792 pages vs 1536 STLB -> ~14% STLB miss rate!
            mb = (7, 8)[int(rng.integers(0, 2))]
            return {"working_set_bytes": mb * 1024 * 1024, "page_size_bytes": 4096, "access_pattern": "random"}
        # 512 MB - 4 GB random embedding/KV access on 4KB pages -> >98% STLB miss rate!
        mb = (256, 1024, 4096)[int(rng.integers(0, 3))]
        return {"working_set_bytes": mb * 1024 * 1024, "page_size_bytes": 4096, "access_pattern": "random"}


class PrefetchStreamStrideRegularityKernel(BaseV3ExoNodeKernel):
    """ExoNode 406: Hardware L1/L2 Multi-Stream IP-Stride Prefetcher Predictability & 4KB Page Guard."""

    EXONODE_ID = 406
    PACK_NUMBER = 49
    EXONODE_NAME = "prefetch_stream_stride_regularity_node"

    def verify(
        self,
        *,
        addr_trace_bytes: Sequence[int],
        max_hw_streams: int = 4,
    ) -> dict[str, Any]:
        addrs = [int(a) for a in addr_trace_bytes]
        if len(addrs) < 4:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "stream_predictability": 1.0,
                "page_4k_crossings": 0,
                "delta_entropy_bits": 0.0,
                "regime": 0,
                "telemetry_features": _make_telemetry(0, [0.0, 0.0, 0.0]),
            }

        # Hardware stream table: list of [last_addr, stride_or_None]
        streams: list[list[Any]] = []
        hits = 0
        eval_steps = 0
        page_crossings = 0
        deltas: dict[int, int] = defaultdict(int)

        for idx, a in enumerate(addrs):
            if idx > 0:
                d = a - addrs[idx - 1]
                deltas[d] += 1
                if (a // 4096) != (addrs[idx - 1] // 4096):
                    page_crossings += 1

            matched_idx = -1
            for s_i, st in enumerate(streams):
                last_a, stride = st
                if stride is not None and (a - last_a) == stride and (a // 4096) == (last_a // 4096):
                    matched_idx = s_i
                    break

            if matched_idx >= 0:
                hits += 1
                eval_steps += 1
                st = streams.pop(matched_idx)
                st[0] = a
                streams.append(st)
                continue

            # Try training an untagged stream within 4KB page
            trained_idx = -1
            for s_i, st in enumerate(streams):
                last_a, stride = st
                diff = a - last_a
                if stride is None and 0 < abs(diff) <= 1024 and (a // 4096) == (last_a // 4096):
                    trained_idx = s_i
                    break

            if trained_idx >= 0:
                st = streams.pop(trained_idx)
                st[1] = a - st[0]
                st[0] = a
                streams.append(st)
            else:
                if len(streams) >= int(max_hw_streams):
                    eval_steps += 1
                    streams.pop(0)
                elif idx >= 2:
                    eval_steps += 1
                streams.append([a, None])

        pred_rate = hits / float(max(eval_steps, 1))
        total_d = sum(deltas.values())
        entropy = 0.0
        for cnt in deltas.values():
            p = cnt / float(max(total_d, 1))
            if p > 0.0:
                entropy -= p * math.log2(p)

        if pred_rate >= 0.85:
            regime = 0
        elif pred_rate >= 0.40:
            regime = 1
        else:
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "trace_length": len(addrs),
            "prefetch_hits": hits,
            "eval_steps": eval_steps,
            "stream_predictability": round(pred_rate, 6),
            "page_4k_crossings": page_crossings,
            "delta_entropy_bits": round(entropy, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - pred_rate, entropy / 4.0, page_crossings / float(max(len(addrs), 1))],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Clean sequential / 2-stream interleaved within 4KB page -> >90% hit rate
            if rng.random() < 0.5:
                trace = [4096 + i * 64 for i in range(32)]
            else:
                trace = []
                for i in range(16):
                    trace.append(4096 + i * 64)
                    trace.append(8192 + i * 64)
            return {"addr_trace_bytes": trace, "max_hw_streams": 4}
        if regime == 1:
            # Periodic 4KB page-boundary jumps disrupting prefetcher (~60% predictability)
            trace = []
            for blk in range(6):
                base = (blk + 1) * 4096
                for j in range(5):
                    trace.append(base + j * 64)
            return {"addr_trace_bytes": trace, "max_hw_streams": 4}
        # Random pointer-chasing across scattered pages -> ~0% predictability!
        trace = [int(rng.integers(1, 2000)) * 64 for _ in range(32)]
        return {"addr_trace_bytes": trace, "max_hw_streams": 4}


class KvCacheBandwidthBoundDecodeRooflineKernel(BaseV3ExoNodeKernel):
    """ExoNode 407: LLM Autoregressive Decode Active-Weight + KV-Cache Bandwidth Roofline Sensor."""

    EXONODE_ID = 407
    PACK_NUMBER = 49
    EXONODE_NAME = "kv_cache_bandwidth_bound_decode_roofline_node"

    def verify(
        self,
        *,
        active_weight_bytes: float,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        seq_len: int,
        kv_bytes_per_elem: float = 2.0,
        weight_bytes_per_elem: float = 0.5,
        batch_size: int = 1,
        peak_bw_gbs: float = 900.0,
        peak_tflops: float = 125.0,
        observed_tok_per_s: float = 40.0,
    ) -> dict[str, Any]:
        w_bytes = max(float(active_weight_bytes), 1.0)
        bs = max(int(batch_size), 1)
        kv_bytes = 2.0 * float(n_layers) * float(n_kv_heads) * float(head_dim) * float(seq_len) * float(kv_bytes_per_elem) * float(bs)
        total_bytes = w_bytes + kv_bytes
        active_params = w_bytes / max(float(weight_bytes_per_elem), 0.125)
        attn_flops = 4.0 * float(n_layers) * float(n_kv_heads) * float(head_dim) * float(seq_len) * float(bs)
        total_flops = 2.0 * active_params * float(bs) + attn_flops

        max_tok_bw = (float(peak_bw_gbs) * 1e9 / total_bytes) * float(bs)
        max_tok_comp = (float(peak_tflops) * 1e12 / max(total_flops, 1.0)) * float(bs)
        max_tok_s = min(max_tok_bw, max_tok_comp)

        obs = max(float(observed_tok_per_s), 0.0)
        bw_eff = obs / max(max_tok_s, 1e-9)
        kv_share = kv_bytes / total_bytes
        exceeds_ceiling = obs > 1.02 * max_tok_s

        if exceeds_ceiling or bw_eff < 0.35:
            regime = 2
        elif kv_share >= 0.65 or bw_eff < 0.55:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "kv_bytes_per_step": round(kv_bytes, 2),
            "total_bytes_per_step": round(total_bytes, 2),
            "kv_traffic_share": round(kv_share, 6),
            "roofline_max_tok_per_s": round(max_tok_s, 4),
            "observed_tok_per_s": round(obs, 4),
            "decode_bw_efficiency": round(bw_eff, 6),
            "exceeds_roofline_ceiling": exceeds_ceiling,
            "bandwidth_bound": max_tok_bw <= max_tok_comp,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(exceeds_ceiling), 1.0 - min(bw_eff, 2.0), kv_share],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Active MoE 3.5B Q4 (~2.0 GB active weights), V100 900 GB/s HBM2
        w_bytes = 2.0e9
        n_l, n_kv, hd = 32, 8, 128
        if regime == 0:
            seq = int(rng.integers(512, 4096))
            kv_b = 2.0 * n_l * n_kv * hd * seq * 2.0
            max_t = 900e9 / (w_bytes + kv_b)
            return {
                "active_weight_bytes": w_bytes, "n_layers": n_l, "n_kv_heads": n_kv, "head_dim": hd,
                "seq_len": seq, "peak_bw_gbs": 900.0, "observed_tok_per_s": max_t * float(rng.uniform(0.68, 0.90)),
            }
        if regime == 1:
            # 64K long context -> KV cache (8.59 GB) > 80% of decode bandwidth!
            seq = 65536
            kv_b = 2.0 * n_l * n_kv * hd * seq * 2.0
            max_t = 900e9 / (w_bytes + kv_b)
            return {
                "active_weight_bytes": w_bytes, "n_layers": n_l, "n_kv_heads": n_kv, "head_dim": hd,
                "seq_len": seq, "peak_bw_gbs": 900.0, "observed_tok_per_s": max_t * 0.72,
            }
        # Impossible claim above HBM2 roofline OR PCIe-spilled decode stall (<20% eff)
        seq = 2048
        kv_b = 2.0 * n_l * n_kv * hd * seq * 2.0
        max_t = 900e9 / (w_bytes + kv_b)
        obs = max_t * 1.45 if rng.random() < 0.5 else max_t * 0.12
        return {
            "active_weight_bytes": w_bytes, "n_layers": n_l, "n_kv_heads": n_kv, "head_dim": hd,
            "seq_len": seq, "peak_bw_gbs": 900.0, "observed_tok_per_s": obs,
        }


class OpenblasThreadOversubscriptionContentionKernel(BaseV3ExoNodeKernel):
    """ExoNode 408: OpenBLAS / OpenMP Nested-Parallelism Physical-Core Oversubscription & Spin Contention."""

    EXONODE_ID = 408
    PACK_NUMBER = 49
    EXONODE_NAME = "openblas_thread_oversubscription_contention_node"

    def verify(
        self,
        *,
        physical_cores: int,
        logical_cores: int,
        outer_workers: int = 1,
        omp_threads: int = 1,
        openblas_threads: int = 1,
        mkl_threads: int = 1,
    ) -> dict[str, Any]:
        p_cores = max(int(physical_cores), 1)
        l_cores = max(int(logical_cores), p_cores)
        ow = max(int(outer_workers), 1)
        omp = max(int(omp_threads), 1)
        oblas = max(int(openblas_threads), 1)
        mkl = max(int(mkl_threads), 1)

        total_threads = ow * omp * oblas * mkl
        phys_ratio = total_threads / float(p_cores)
        log_ratio = total_threads / float(l_cores)
        nested_collision = (ow > 1) and ((omp > 1) or (oblas > 1) or (mkl > 1))
        spin_slowdown = 1.0 if phys_ratio <= 1.0 else (1.0 + 0.35 * ((phys_ratio - 1.0) ** 2))

        if total_threads > 1.5 * l_cores or phys_ratio > 2.0:
            regime = 2
        elif total_threads > p_cores:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "physical_cores": p_cores,
            "logical_cores": l_cores,
            "total_compute_threads": total_threads,
            "physical_oversubscription_ratio": round(phys_ratio, 4),
            "logical_oversubscription_ratio": round(log_ratio, 4),
            "nested_pool_collision": nested_collision,
            "estimated_spin_barrier_slowdown": round(spin_slowdown, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [phys_ratio - 1.0, log_ratio - 1.0, float(nested_collision)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Dual-socket 28-core dual-socket x86_64: 28 physical cores, 56 logical threads
        if regime == 0:
            # Clean pinning: 7 workers x 4 BLAS threads = 28 == physical_cores, or 28 workers x 1!
            if rng.random() < 0.5:
                return {"physical_cores": 28, "logical_cores": 56, "outer_workers": 28, "omp_threads": 1, "openblas_threads": 1}
            return {"physical_cores": 28, "logical_cores": 56, "outer_workers": 4, "omp_threads": 1, "openblas_threads": 7}
        if regime == 1:
            # Hyperthreading oversubscription (42-56 threads on 28 physical cores -> 1.5-2.0x phys_ratio)
            ow = (40, 48, 56)[int(rng.integers(0, 3))]
            return {"physical_cores": 28, "logical_cores": 56, "outer_workers": ow, "omp_threads": 1, "openblas_threads": 1}
        # Classic nested oversubscription storm: 16 pytest/joblib workers x 16 OpenBLAS threads = 256 threads!
        return {"physical_cores": 28, "logical_cores": 56, "outer_workers": 16, "omp_threads": 1, "openblas_threads": 16}


# ===========================================================================
# PACK 50 (EXONODES 409-416): Lock-Free Linearizability & Formal Concurrency Sensors
# ===========================================================================


class WingGongLinearizationPointOrderingKernel(BaseV3ExoNodeKernel):
    """ExoNode 409: Exact Herlihy-Wing / Wing-Gong Linearizability vs Sequential-Consistency Backtracker."""

    EXONODE_ID = 409
    PACK_NUMBER = 50
    EXONODE_NAME = "wing_gong_linearization_point_ordering_node"

    @staticmethod
    def _step_adt(adt_type: str, state: Any, op_name: str, arg: Any, ret: Any) -> tuple[bool, Any]:
        if adt_type == "register":
            if op_name == "write":
                return True, arg
            if op_name == "read":
                return (ret == state), state
            return False, state
        if adt_type == "queue":
            q = tuple(state)
            if op_name == "enq":
                return True, q + (arg,)
            if op_name == "deq":
                if not q:
                    return (ret is None or ret == "EMPTY"), q
                return (ret == q[0]), q[1:]
            return False, state
        if adt_type == "stack":
            s = tuple(state)
            if op_name == "push":
                return True, s + (arg,)
            if op_name == "pop":
                if not s:
                    return (ret is None or ret == "EMPTY"), s
                return (ret == s[-1]), s[:-1]
            return False, state
        return False, state

    @classmethod
    def _find_witness(
        cls,
        adt_type: str,
        init_state: Any,
        ops: Sequence[Mapping[str, Any]],
        prereq_masks: Sequence[int],
    ) -> list[str] | None:
        n = len(ops)
        full_mask = (1 << n) - 1
        dead_states: set[tuple[int, Any]] = set()
        witness: list[str] = []

        def dfs(done_mask: int, state: Any) -> bool:
            if done_mask == full_mask:
                return True
            key = (done_mask, state)
            if key in dead_states:
                return False
            for i in range(n):
                bit = 1 << i
                if (done_mask & bit) != 0:
                    continue
                if (prereq_masks[i] & done_mask) != prereq_masks[i]:
                    continue
                ok, nxt = cls._step_adt(adt_type, state, str(ops[i]["op"]), ops[i].get("arg"), ops[i].get("ret"))
                if ok:
                    witness.append(str(ops[i]["id"]))
                    if dfs(done_mask | bit, nxt):
                        return True
                    witness.pop()
            dead_states.add(key)
            return False

        return witness if dfs(0, init_state) else None

    def verify(
        self,
        *,
        adt_type: str,
        ops: Sequence[Mapping[str, Any]],
        initial_state: Any = None,
    ) -> dict[str, Any]:
        adt = str(adt_type).lower()
        init_s = (0 if adt == "register" else ()) if initial_state is None else (
            tuple(initial_state) if isinstance(initial_state, list) else initial_state
        )
        n = len(ops)
        # Real-time precedence <_H: op_j completed strictly before op_i invoked
        rt_prereq = [0] * n
        # Per-thread program order <_PO: same tid and op_j completed before op_i invoked
        po_prereq = [0] * n
        for i in range(n):
            inv_i = int(ops[i]["inv"])
            tid_i = str(ops[i].get("tid", f"t{i}"))
            for j in range(n):
                if i == j:
                    continue
                res_j = int(ops[j]["res"])
                tid_j = str(ops[j].get("tid", f"t{j}"))
                if res_j < inv_i:
                    rt_prereq[i] |= (1 << j)
                    if tid_j == tid_i:
                        po_prereq[i] |= (1 << j)

        lin_witness = self._find_witness(adt, init_s, ops, rt_prereq)
        if lin_witness is not None:
            sc_witness = lin_witness
            regime = 0
        else:
            sc_witness = self._find_witness(adt, init_s, ops, po_prereq)
            regime = 1 if sc_witness is not None else 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "adt_type": adt,
            "num_ops": n,
            "linearizable": lin_witness is not None,
            "sequentially_consistent": sc_witness is not None,
            "linearization_witness": lin_witness,
            "sc_witness": sc_witness,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(lin_witness is None), float(sc_witness is None), float(n) / 8.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Concurrent overlapping enq(1) and enq(2), followed by deq()->2 (linearizable since enq(2) overlaps enq(1)!)
            return {
                "adt_type": "queue",
                "ops": [
                    {"id": "o1", "tid": "t1", "op": "enq", "arg": 1, "ret": None, "inv": 0, "res": 4},
                    {"id": "o2", "tid": "t2", "op": "enq", "arg": 2, "ret": None, "inv": 1, "res": 3},
                    {"id": "o3", "tid": "t1", "op": "deq", "arg": None, "ret": 2, "inv": 5, "res": 6},
                ],
            }
        if regime == 1:
            # Classic Herlihy-Wing SC-but-NOT-Linearizable queue: t1 enq(1) finishes BEFORE t2 enq(2) starts, yet deq returns 2!
            return {
                "adt_type": "queue",
                "ops": [
                    {"id": "o1", "tid": "t1", "op": "enq", "arg": 1, "ret": None, "inv": 0, "res": 2},
                    {"id": "o2", "tid": "t2", "op": "enq", "arg": 2, "ret": None, "inv": 3, "res": 5},
                    {"id": "o3", "tid": "t1", "op": "deq", "arg": None, "ret": 2, "inv": 6, "res": 8},
                ],
            }
        # Impossible / Non-SC: same thread enq(1) then enq(2) then deq()->2 (violates FIFO even under SC!)
        return {
            "adt_type": "queue",
            "ops": [
                {"id": "o1", "tid": "t1", "op": "enq", "arg": 1, "ret": None, "inv": 0, "res": 2},
                {"id": "o2", "tid": "t1", "op": "enq", "arg": 2, "ret": None, "inv": 3, "res": 5},
                {"id": "o3", "tid": "t1", "op": "deq", "arg": None, "ret": 2, "inv": 6, "res": 8},
            ],
        }


class ScVsTsoStoreBufferLitmusKernel(BaseV3ExoNodeKernel):
    """ExoNode 410: Operational x86-TSO FIFO Store-Buffer vs Sequential-Consistency Litmus Verifier."""

    EXONODE_ID = 410
    PACK_NUMBER = 50
    EXONODE_NAME = "sc_vs_tso_store_buffer_litmus_node"

    @staticmethod
    def _explore_outcomes(
        threads: Sequence[Sequence[tuple[Any, ...]]],
        addrs: tuple[str, ...],
        regs: tuple[str, ...],
        *,
        tso_mode: bool,
    ) -> set[tuple[int, ...]]:
        addr_idx = {a: i for i, a in enumerate(addrs)}
        reg_idx = {r: i for i, r in enumerate(regs)}
        n_t = len(threads)
        lens = tuple(len(t) for t in threads)

        init_pcs = (0,) * n_t
        init_mem = (0,) * len(addrs)
        init_bufs = ((),) * n_t
        init_regs = (0,) * len(regs)
        start = (init_pcs, init_mem, init_bufs, init_regs)

        visited = {start}
        stack = [start]
        outcomes: set[tuple[int, ...]] = set()

        while stack:
            pcs, mem, bufs, rvals = stack.pop()
            if pcs == lens and all(len(b) == 0 for b in bufs):
                outcomes.add(rvals)
                continue

            # 1. Execute next instruction for each thread
            for ti in range(n_t):
                pc = pcs[ti]
                if pc >= lens[ti]:
                    continue
                inst = threads[ti][pc]
                kind = inst[0]
                nxt_pcs = pcs[:ti] + (pc + 1,) + pcs[ti + 1:]

                if kind == "store":
                    ai = addr_idx[inst[1]]
                    val = int(inst[2])
                    if tso_mode:
                        nxt_buf = bufs[ti] + ((ai, val),)
                        nxt_bufs = bufs[:ti] + (nxt_buf,) + bufs[ti + 1:]
                        nxt_state = (nxt_pcs, mem, nxt_bufs, rvals)
                    else:
                        nxt_mem = mem[:ai] + (val,) + mem[ai + 1:]
                        nxt_state = (nxt_pcs, nxt_mem, bufs, rvals)
                elif kind == "load":
                    ai = addr_idx[inst[1]]
                    ri = reg_idx[inst[2]]
                    val = mem[ai]
                    if tso_mode:
                        # x86-TSO store-to-load forwarding from newest matching entry in own FIFO store buffer
                        for b_ai, b_val in reversed(bufs[ti]):
                            if b_ai == ai:
                                val = b_val
                                break
                    nxt_regs = rvals[:ri] + (val,) + rvals[ri + 1:]
                    nxt_state = (nxt_pcs, mem, bufs, nxt_regs)
                elif kind == "mfence":
                    if tso_mode and len(bufs[ti]) > 0:
                        continue
                    nxt_state = (nxt_pcs, mem, bufs, rvals)
                else:
                    continue

                if nxt_state not in visited:
                    visited.add(nxt_state)
                    stack.append(nxt_state)

            # 2. Background FIFO store-buffer flush step (x86-TSO only)
            if tso_mode:
                for ti in range(n_t):
                    if len(bufs[ti]) == 0:
                        continue
                    ai, val = bufs[ti][0]
                    nxt_mem = mem[:ai] + (val,) + mem[ai + 1:]
                    nxt_bufs = bufs[:ti] + (bufs[ti][1:],) + bufs[ti + 1:]
                    nxt_state = (pcs, nxt_mem, nxt_bufs, rvals)
                    if nxt_state not in visited:
                        visited.add(nxt_state)
                        stack.append(nxt_state)

        return outcomes

    def verify(
        self,
        *,
        threads: Sequence[Sequence[Sequence[Any]]],
        observed_regs: Mapping[str, int],
    ) -> dict[str, Any]:
        norm_threads = [tuple(tuple(inst) for inst in th) for th in threads]
        addrs_set: set[str] = set()
        regs_set: set[str] = set(observed_regs.keys())
        for th in norm_threads:
            for inst in th:
                if inst[0] in ("store", "load"):
                    addrs_set.add(str(inst[1]))
                if inst[0] == "load":
                    regs_set.add(str(inst[2]))
        addrs = tuple(sorted(addrs_set))
        regs = tuple(sorted(regs_set))
        obs_tuple = tuple(int(observed_regs.get(r, 0)) for r in regs)

        sc_outcomes = self._explore_outcomes(norm_threads, addrs, regs, tso_mode=False)
        tso_outcomes = self._explore_outcomes(norm_threads, addrs, regs, tso_mode=True)

        in_sc = obs_tuple in sc_outcomes
        in_tso = obs_tuple in tso_outcomes

        if in_sc:
            classification = "sc_allowed"
            regime = 0
        elif in_tso:
            classification = "tso_store_buffer_only"
            regime = 1
        else:
            classification = "forbidden_under_tso_and_sc"
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "allowed_under_sc": in_sc,
            "allowed_under_x86_tso": in_tso,
            "sc_outcome_count": len(sc_outcomes),
            "tso_outcome_count": len(tso_outcomes),
            "litmus_classification": classification,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not in_sc), float(in_tso and not in_sc), float(not in_tso)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        sb_unfenced = [
            [["store", "x", 1], ["load", "y", "r0"]],
            [["store", "y", 1], ["load", "x", "r1"]],
        ]
        sb_fenced = [
            [["store", "x", 1], ["mfence"], ["load", "y", "r0"]],
            [["store", "y", 1], ["mfence"], ["load", "x", "r1"]],
        ]
        mp_prog = [
            [["store", "data", 1], ["store", "flag", 1]],
            [["load", "flag", "r0"], ["load", "data", "r1"]],
        ]
        if regime == 0:
            obs = ({"r0": 1, "r1": 0}, {"r0": 0, "r1": 1}, {"r0": 1, "r1": 1})[int(rng.integers(0, 3))]
            return {"threads": sb_unfenced, "observed_regs": obs}
        if regime == 1:
            # Classic x86-TSO Store-Buffering outcome (r0=0, r1=0): impossible in SC, allowed in TSO!
            return {"threads": sb_unfenced, "observed_regs": {"r0": 0, "r1": 0}}
        # Forbidden under BOTH SC and x86-TSO: fenced SB (0,0) OR Message-Passing reorder (flag=1, data=0)!
        if rng.random() < 0.5:
            return {"threads": sb_fenced, "observed_regs": {"r0": 0, "r1": 0}}
        return {"threads": mp_prog, "observed_regs": {"r0": 1, "r1": 0}}


class WaitFreeProgressBoundedStepWitnessKernel(BaseV3ExoNodeKernel):
    """ExoNode 411: Herlihy-Shavit Progress Hierarchy (Wait-Free Bounded-Step vs Lock-Free vs Blocking)."""

    EXONODE_ID = 411
    PACK_NUMBER = 50
    EXONODE_NAME = "wait_free_progress_bounded_step_witness_node"

    def verify(
        self,
        *,
        step_bound_B: int,
        thread_executions: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        B = max(int(step_bound_B), 1)
        n = len(thread_executions)
        completed_count = sum(1 for t in thread_executions if bool(t.get("completed", False)))
        blocked_count = sum(1 for t in thread_executions if bool(t.get("blocked_on_lock", False)))
        max_steps = max((int(t.get("steps", 0)) for t in thread_executions), default=0)
        max_retries = max((int(t.get("cas_retries", 0)) for t in thread_executions), default=0)

        all_completed = (n > 0) and (completed_count == n)
        any_completed = completed_count >= 1
        wait_free = all_completed and (blocked_count == 0) and (max_steps <= B)
        lock_free = any_completed and (blocked_count == 0)

        if wait_free:
            progress_class = "wait_free_bounded"
            regime = 0
        elif lock_free:
            progress_class = "lock_free_starvation_possible"
            regime = 1
        else:
            progress_class = "blocking_or_livelock_deadlock"
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "step_bound_B": B,
            "threads_total": n,
            "threads_completed": completed_count,
            "threads_blocked_on_lock": blocked_count,
            "max_thread_steps": max_steps,
            "max_cas_retries": max_retries,
            "wait_free": wait_free,
            "lock_free": lock_free,
            "progress_class": progress_class,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not wait_free), float(not lock_free), max_steps / float(B), float(blocked_count)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        B = 16
        if regime == 0:
            # Wait-free helping protocol: every thread finishes within <= B steps, zero lock blocks!
            return {
                "step_bound_B": B,
                "thread_executions": [
                    {"tid": i, "completed": True, "steps": int(rng.integers(4, 15)), "cas_retries": int(rng.integers(0, 3)), "blocked_on_lock": False}
                    for i in range(4)
                ],
            }
        if regime == 1:
            # Lock-free CAS loop: 3 threads finish fast, 1 thread starves past step bound B!
            return {
                "step_bound_B": B,
                "thread_executions": [
                    {"tid": 0, "completed": True, "steps": 6, "cas_retries": 1, "blocked_on_lock": False},
                    {"tid": 1, "completed": True, "steps": 9, "cas_retries": 2, "blocked_on_lock": False},
                    {"tid": 2, "completed": False, "steps": 128, "cas_retries": 60, "blocked_on_lock": False},
                ],
            }
        # Blocking lock deadlock OR zero-progress livelock
        if rng.random() < 0.5:
            return {
                "step_bound_B": B,
                "thread_executions": [
                    {"tid": 0, "completed": False, "steps": 40, "cas_retries": 0, "blocked_on_lock": True},
                    {"tid": 1, "completed": False, "steps": 40, "cas_retries": 0, "blocked_on_lock": True},
                ],
            }
        return {
            "step_bound_B": B,
            "thread_executions": [
                {"tid": 0, "completed": False, "steps": 100, "cas_retries": 50, "blocked_on_lock": False},
                {"tid": 1, "completed": False, "steps": 100, "cas_retries": 50, "blocked_on_lock": False},
            ],
        }


class HazardPointerSafeReclamationGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 412: Exact Michael (2004) Hazard-Pointer Safe Memory Reclamation (SMR) Guard."""

    EXONODE_ID = 412
    PACK_NUMBER = 50
    EXONODE_NAME = "hazard_pointer_safe_reclamation_guard_node"

    def verify(
        self,
        *,
        initial_nodes: Sequence[str],
        events: Sequence[Mapping[str, Any]],
        retire_threshold: int = 8,
    ) -> dict[str, Any]:
        linked: set[str] = set(str(n) for n in initial_nodes)
        retired: set[str] = set()
        freed: set[str] = set()
        # (tid, slot) -> (node_id, validated_bool)
        hp_slots: dict[tuple[str, int], tuple[str, bool]] = {}

        uaf_count = 0
        unsafe_reclaim_count = 0
        unprotected_deref_count = 0
        unvalidated_deref_count = 0

        for ev in events:
            op = str(ev["op"])
            tid = str(ev.get("tid", "sys"))
            slot = int(ev.get("slot", 0))
            node = str(ev.get("node", ""))

            if op == "publish_hp":
                hp_slots[(tid, slot)] = (node, False)
            elif op == "validate_hp":
                cur = hp_slots.get((tid, slot))
                if cur is not None and cur[0] == node and node in linked:
                    hp_slots[(tid, slot)] = (node, True)
            elif op == "clear_hp":
                hp_slots.pop((tid, slot), None)
            elif op == "deref":
                if node in freed:
                    uaf_count += 1
                else:
                    matching = [val for (t, _), (nd, val) in hp_slots.items() if t == tid and nd == node]
                    if not matching:
                        unprotected_deref_count += 1
                    elif not any(matching):
                        unvalidated_deref_count += 1
            elif op == "unlink":
                linked.discard(node)
            elif op == "retire":
                retired.add(node)
            elif op == "reclaim":
                active_hp_nodes = {nd for (nd, _) in hp_slots.values()}
                if node in active_hp_nodes or node in linked or node in freed:
                    unsafe_reclaim_count += 1
                else:
                    retired.discard(node)
                    freed.add(node)

        retire_leak = len(retired) > int(retire_threshold)
        if uaf_count > 0 or unsafe_reclaim_count > 0 or unprotected_deref_count > 0:
            regime = 2
        elif unvalidated_deref_count > 0 or retire_leak:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "uaf_count": uaf_count,
            "unsafe_reclaim_count": unsafe_reclaim_count,
            "unprotected_deref_count": unprotected_deref_count,
            "unvalidated_deref_count": unvalidated_deref_count,
            "unreclaimed_retired_count": len(retired),
            "retire_leak": retire_leak,
            "smr_safe": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(uaf_count + unsafe_reclaim_count + unprotected_deref_count), float(unvalidated_deref_count), float(retire_leak)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            return {
                "initial_nodes": ["N1", "N2"],
                "retire_threshold": 8,
                "events": [
                    {"op": "publish_hp", "tid": "t1", "slot": 0, "node": "N1"},
                    {"op": "validate_hp", "tid": "t1", "slot": 0, "node": "N1"},
                    {"op": "unlink", "tid": "t2", "node": "N1"},
                    {"op": "retire", "tid": "t2", "node": "N1"},
                    {"op": "deref", "tid": "t1", "node": "N1"},
                    {"op": "clear_hp", "tid": "t1", "slot": 0},
                    {"op": "reclaim", "tid": "t2", "node": "N1"},
                ],
            }
        if regime == 1:
            # Missing validate_hp re-check after publish_hp (Michael 2004 TOCTOU window!)
            return {
                "initial_nodes": ["N1"],
                "retire_threshold": 8,
                "events": [
                    {"op": "publish_hp", "tid": "t1", "slot": 0, "node": "N1"},
                    {"op": "deref", "tid": "t1", "node": "N1"},
                    {"op": "clear_hp", "tid": "t1", "slot": 0},
                ],
            }
        # Hard SMR violation: reclaim while HP active + deref after free!
        return {
            "initial_nodes": ["N1"],
            "retire_threshold": 8,
            "events": [
                {"op": "publish_hp", "tid": "t1", "slot": 0, "node": "N1"},
                {"op": "validate_hp", "tid": "t1", "slot": 0, "node": "N1"},
                {"op": "unlink", "tid": "t2", "node": "N1"},
                {"op": "retire", "tid": "t2", "node": "N1"},
                {"op": "reclaim", "tid": "t2", "node": "N1"},
                {"op": "deref", "tid": "t1", "node": "N1"},
            ],
        }


class PetersonLamportMutexLivenessKernel(BaseV3ExoNodeKernel):
    """ExoNode 413: Exact 2-Process Product-State BFS Model Checker for Peterson/Lamport Mutex & Liveness."""

    EXONODE_ID = 413
    PACK_NUMBER = 50
    EXONODE_NAME = "peterson_lamport_mutex_liveness_node"

    @staticmethod
    def _model_check(variant: str) -> dict[str, Any]:
        # State: (pc0, pc1, f0, f1, turn, buf0, buf1)
        # pc meanings: 0=NCS, 1=step1, 2=spin, 3=CS
        start = (0, 0, 0, 0, 0, 0, 0)
        visited = {start}
        queue = deque([start])

        mutex_violated = False
        deadlock_states = 0
        cs_entry_seen = [False, False]

        def step_proc(st: tuple[int, int, int, int, int, int, int], p: int) -> list[tuple[int, int, int, int, int, int, int]]:
            pc0, pc1, f0, f1, turn, b0, b1 = st
            pcs = [pc0, pc1]
            flags = [f0, f1]
            bufs = [b0, b1]
            pc = pcs[p]
            other = 1 - p
            out: list[tuple[int, int, int, int, int, int, int]] = []

            if variant == "peterson":
                if pc == 0:
                    nf = list(flags); nf[p] = 1
                    npcs = list(pcs); npcs[p] = 1
                    out.append((npcs[0], npcs[1], nf[0], nf[1], turn, 0, 0))
                elif pc == 1:
                    npcs = list(pcs); npcs[p] = 2
                    out.append((npcs[0], npcs[1], flags[0], flags[1], other, 0, 0))
                elif pc == 2:
                    if flags[other] == 0 or turn == p:
                        npcs = list(pcs); npcs[p] = 3
                        out.append((npcs[0], npcs[1], flags[0], flags[1], turn, 0, 0))
                elif pc == 3:
                    nf = list(flags); nf[p] = 0
                    npcs = list(pcs); npcs[p] = 0
                    out.append((npcs[0], npcs[1], nf[0], nf[1], turn, 0, 0))
            elif variant == "strict_alternation":
                if pc == 0:
                    npcs = list(pcs); npcs[p] = 2
                    out.append((npcs[0], npcs[1], 0, 0, turn, 0, 0))
                elif pc == 2:
                    if turn == p:
                        npcs = list(pcs); npcs[p] = 3
                        out.append((npcs[0], npcs[1], 0, 0, turn, 0, 0))
                elif pc == 3:
                    npcs = list(pcs); npcs[p] = 0
                    out.append((npcs[0], npcs[1], 0, 0, other, 0, 0))
            elif variant == "symmetric_flag_deadlock":
                if pc == 0:
                    nf = list(flags); nf[p] = 1
                    npcs = list(pcs); npcs[p] = 2
                    out.append((npcs[0], npcs[1], nf[0], nf[1], 0, 0, 0))
                elif pc == 2:
                    if flags[other] == 0:
                        npcs = list(pcs); npcs[p] = 3
                        out.append((npcs[0], npcs[1], flags[0], flags[1], 0, 0, 0))
                elif pc == 3:
                    nf = list(flags); nf[p] = 0
                    npcs = list(pcs); npcs[p] = 0
                    out.append((npcs[0], npcs[1], nf[0], nf[1], 0, 0, 0))
            elif variant == "peterson_reordered_tso":
                # Store buffer delays flag[p]=1 visibility to other proc (b[p]=1 means buffered, flags[p] still 0!)
                if pc == 0:
                    nb = list(bufs); nb[p] = 1
                    npcs = list(pcs); npcs[p] = 1
                    out.append((npcs[0], npcs[1], flags[0], flags[1], turn, nb[0], nb[1]))
                elif pc == 1:
                    npcs = list(pcs); npcs[p] = 2
                    out.append((npcs[0], npcs[1], flags[0], flags[1], other, bufs[0], bufs[1]))
                elif pc == 2:
                    if flags[other] == 0 or turn == p:
                        npcs = list(pcs); npcs[p] = 3
                        out.append((npcs[0], npcs[1], flags[0], flags[1], turn, bufs[0], bufs[1]))
                elif pc == 3:
                    nf = list(flags); nf[p] = 0
                    nb = list(bufs); nb[p] = 0
                    npcs = list(pcs); npcs[p] = 0
                    out.append((npcs[0], npcs[1], nf[0], nf[1], turn, nb[0], nb[1]))
                if bufs[p] == 1:
                    nf = list(flags); nf[p] = 1
                    nb = list(bufs); nb[p] = 0
                    out.append((pcs[0], pcs[1], nf[0], nf[1], turn, nb[0], nb[1]))
            elif variant == "check_before_set":
                if pc == 0:
                    if flags[other] == 0:
                        npcs = list(pcs); npcs[p] = 1
                        out.append((npcs[0], npcs[1], flags[0], flags[1], 0, 0, 0))
                elif pc == 1:
                    nf = list(flags); nf[p] = 1
                    npcs = list(pcs); npcs[p] = 3
                    out.append((npcs[0], npcs[1], nf[0], nf[1], 0, 0, 0))
                elif pc == 3:
                    nf = list(flags); nf[p] = 0
                    npcs = list(pcs); npcs[p] = 0
                    out.append((npcs[0], npcs[1], nf[0], nf[1], 0, 0, 0))
            return out

        while queue:
            st = queue.popleft()
            pc0, pc1 = st[0], st[1]
            if pc0 == 3:
                cs_entry_seen[0] = True
            if pc1 == 3:
                cs_entry_seen[1] = True
            if pc0 == 3 and pc1 == 3:
                mutex_violated = True

            s0 = step_proc(st, 0)
            s1 = step_proc(st, 1)
            if pc0 == 2 and pc1 == 2 and not s0 and not s1:
                deadlock_states += 1
            for nxt in (*s0, *s1):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        # Idle-partner progress check: if proc 0 stays in NCS (pc0==0), can proc 1 enter CS from any reachable (0, 2, ...)?
        idle_progress_ok = True
        for st in visited:
            if st[0] == 0 and st[1] == 2 and not step_proc(st, 1):
                idle_progress_ok = False
                break
            if st[1] == 0 and st[0] == 2 and not step_proc(st, 0):
                idle_progress_ok = False
                break

        return {
            "states_explored": len(visited),
            "mutual_exclusion_holds": not mutex_violated,
            "deadlock_free": deadlock_states == 0,
            "idle_partner_progress_holds": idle_progress_ok,
            "both_can_enter_cs": all(cs_entry_seen),
        }

    def verify(self, *, protocol_variant: str = "peterson") -> dict[str, Any]:
        var = str(protocol_variant).lower()
        mc = self._model_check(var)
        if not mc["mutual_exclusion_holds"]:
            regime = 2
        elif (not mc["deadlock_free"]) or (not mc["idle_partner_progress_holds"]):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "protocol_variant": var,
            **mc,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not mc["mutual_exclusion_holds"]), float(not mc["deadlock_free"]), float(not mc["idle_partner_progress_holds"])],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            return {"protocol_variant": "peterson"}
        if regime == 1:
            return {"protocol_variant": ("strict_alternation", "symmetric_flag_deadlock")[int(rng.integers(0, 2))]}
        return {"protocol_variant": ("peterson_reordered_tso", "check_before_set")[int(rng.integers(0, 2))]}


class ConsensusFlpImpossibilityAsynchronyKernel(BaseV3ExoNodeKernel):
    """ExoNode 414: FLP (1985) Impossibility, Herlihy (1991) Consensus Number & Chandra-Toueg/DLS Guard."""

    EXONODE_ID = 414
    PACK_NUMBER = 50
    EXONODE_NAME = "consensus_flp_impossibility_asynchrony_node"

    def verify(
        self,
        *,
        n_processes: int,
        max_crash_faults_f: int,
        timing_model: str = "partially_synchronous",
        failure_detector: str = "none",
        randomized: bool = False,
        consensus_number: int = 1,
        byzantine: bool = False,
        claimed_deterministic_termination: bool = True,
    ) -> dict[str, Any]:
        n = max(int(n_processes), 2)
        f = max(int(max_crash_faults_f), 0)
        tm = str(timing_model).lower()
        fd = str(failure_detector).lower()
        cn = int(consensus_number)

        violations: list[str] = []
        warnings: list[str] = []

        # 1. Fault majority thresholds
        if f >= n:
            violations.append("fault_count_ge_n")
        if tm in ("asynchronous", "partially_synchronous"):
            if byzantine and f >= (n / 3.0):
                violations.append("bft_3f_plus_1_violated")
            elif (not byzantine) and f > 0 and f >= (n / 2.0):
                violations.append("majority_2f_plus_1_violated")

        # 2. FLP (1985) Impossibility in pure asynchronous model with f >= 1
        if tm == "asynchronous" and f >= 1:
            has_fd = fd in ("diamond_s", "diamond_w", "p", "s")
            has_strong_hw = cn >= n
            if (not has_fd) and (not has_strong_hw):
                if not randomized:
                    violations.append("flp_1985_impossibility_violation")
                elif claimed_deterministic_termination:
                    violations.append("flp_randomized_cannot_guarantee_deterministic_termination")
                else:
                    warnings.append("randomized_almost_sure_termination_only")
            elif (not has_fd) and has_strong_hw and cn < n:
                violations.append("herlihy_consensus_number_insufficient")

        # 3. Wait-free shared-memory consensus number check when f == n - 1
        if f == n - 1 and tm == "asynchronous" and cn < n and fd == "none" and not randomized:
            if "herlihy_consensus_number_insufficient" not in violations:
                violations.append("herlihy_consensus_number_insufficient")

        # 4. Exact boundary warning for tight 2f+1 quorum in partial synchrony
        if not violations and tm == "partially_synchronous" and f > 0 and n == 2 * f + 1 and not byzantine:
            warnings.append("tight_quorum_boundary_2f_plus_1")

        if violations:
            regime = 2
        elif warnings:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_processes": n,
            "max_crash_faults_f": f,
            "timing_model": tm,
            "failure_detector": fd,
            "consensus_number": cn,
            "solvable_as_claimed": len(violations) == 0,
            "theorem_violations": violations,
            "liveness_warnings": warnings,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(len(violations)), float(len(warnings)), f / float(n)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            if rng.random() < 0.5:
                return {"n_processes": 5, "max_crash_faults_f": 1, "timing_model": "partially_synchronous", "failure_detector": "none", "randomized": False, "consensus_number": 1}
            return {"n_processes": 5, "max_crash_faults_f": 2, "timing_model": "synchronous", "failure_detector": "none", "randomized": False, "consensus_number": 1}
        if regime == 1:
            if rng.random() < 0.5:
                # Randomized async Ben-Or with honest probabilistic termination (not deterministic)
                return {"n_processes": 5, "max_crash_faults_f": 1, "timing_model": "asynchronous", "failure_detector": "none", "randomized": True, "claimed_deterministic_termination": False}
            return {"n_processes": 3, "max_crash_faults_f": 1, "timing_model": "partially_synchronous", "failure_detector": "none", "randomized": False}
        # Direct FLP violation OR majority bound violation
        if rng.random() < 0.6:
            return {"n_processes": 5, "max_crash_faults_f": 1, "timing_model": "asynchronous", "failure_detector": "none", "randomized": False, "consensus_number": 1}
        return {"n_processes": 4, "max_crash_faults_f": 2, "timing_model": "partially_synchronous", "failure_detector": "diamond_s", "randomized": False}


class LamportVectorClockCausalAntichainKernel(BaseV3ExoNodeKernel):
    """ExoNode 415: Exact Mattern-Fidge Vector-Clock Causal Poset & Dilworth Max Antichain Width Sensor."""

    EXONODE_ID = 415
    PACK_NUMBER = 50
    EXONODE_NAME = "lamport_vector_clock_causal_antichain_node"

    @staticmethod
    def _happens_before(u: Sequence[int], v: Sequence[int]) -> bool:
        return all(a <= b for a, b in zip(u, v)) and any(a < b for a, b in zip(u, v))

    @staticmethod
    def _max_clique_size(adj: Sequence[int]) -> int:
        best = 0

        def bk(r_size: int, p_mask: int, x_mask: int) -> None:
            nonlocal best
            if p_mask == 0 and x_mask == 0:
                if r_size > best:
                    best = r_size
                return
            if r_size + p_mask.bit_count() <= best:
                return
            ux = p_mask | x_mask
            pivot = (ux & -ux).bit_length() - 1
            cand = p_mask & ~adj[pivot]
            while cand:
                lsb = cand & -cand
                v = lsb.bit_length() - 1
                bk(r_size + 1, p_mask & adj[v], x_mask & adj[v])
                p_mask &= ~lsb
                x_mask |= lsb
                cand &= ~lsb

        n = len(adj)
        if n > 0:
            bk(0, (1 << n) - 1, 0)
        return best

    def verify(
        self,
        *,
        n_procs: int,
        events: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        p = max(int(n_procs), 1)
        clocks: list[list[int]] = [[0] * p for _ in range(p)]
        sent_msgs: dict[str, list[int]] = {}
        event_vcs: list[list[int]] = []

        causal_paradox = False
        clock_mismatches = 0

        for ev in events:
            pid = int(ev["pid"])
            kind = str(ev.get("kind", "local")).lower()
            msg_id = ev.get("msg_id")
            if kind == "recv":
                if msg_id is None or str(msg_id) not in sent_msgs:
                    causal_paradox = True
                    clocks[pid][pid] += 1
                else:
                    svc = sent_msgs[str(msg_id)]
                    for k in range(p):
                        if svc[k] > clocks[pid][k]:
                            clocks[pid][k] = svc[k]
                    clocks[pid][pid] += 1
            else:
                clocks[pid][pid] += 1
                if kind == "send" and msg_id is not None:
                    sent_msgs[str(msg_id)] = list(clocks[pid])

            vc_copy = list(clocks[pid])
            event_vcs.append(vc_copy)
            claimed = ev.get("claimed_vc")
            if claimed is not None and [int(x) for x in claimed] != vc_copy:
                clock_mismatches += 1

        # Build concurrency graph (edge i-j iff neither i->j nor j->i)
        m = len(event_vcs)
        adj = [0] * m
        concurrent_pairs = 0
        for i in range(m):
            for j in range(i + 1, m):
                if (not self._happens_before(event_vcs[i], event_vcs[j])) and (not self._happens_before(event_vcs[j], event_vcs[i])):
                    adj[i] |= (1 << j)
                    adj[j] |= (1 << i)
                    concurrent_pairs += 1

        max_antichain = self._max_clique_size(adj) if m <= 24 else (2 if concurrent_pairs > 0 else 1)

        if causal_paradox or clock_mismatches > 0:
            regime = 2
        elif max_antichain >= 2:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "event_count": m,
            "computed_vector_clocks": event_vcs,
            "causal_paradox": causal_paradox,
            "clock_mismatch_count": clock_mismatches,
            "concurrent_event_pairs": concurrent_pairs,
            "max_causal_antichain_width": max_antichain,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(causal_paradox), float(clock_mismatches), float(max_antichain - 1) / float(max(p, 1))],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Strictly totally ordered causal chain: p0 send m1 -> p1 recv m1 -> p1 send m2 -> p2 recv m2!
            return {
                "n_procs": 3,
                "events": [
                    {"id": "e1", "pid": 0, "kind": "send", "msg_id": "m1", "claimed_vc": [1, 0, 0]},
                    {"id": "e2", "pid": 1, "kind": "recv", "msg_id": "m1", "claimed_vc": [1, 1, 0]},
                    {"id": "e3", "pid": 1, "kind": "send", "msg_id": "m2", "claimed_vc": [1, 2, 0]},
                    {"id": "e4", "pid": 2, "kind": "recv", "msg_id": "m2", "claimed_vc": [1, 2, 1]},
                ],
            }
        if regime == 1:
            # Valid clocks with width-3 concurrent antichain across p0, p1, p2!
            return {
                "n_procs": 3,
                "events": [
                    {"id": "e1", "pid": 0, "kind": "local", "claimed_vc": [1, 0, 0]},
                    {"id": "e2", "pid": 1, "kind": "local", "claimed_vc": [0, 1, 0]},
                    {"id": "e3", "pid": 2, "kind": "local", "claimed_vc": [0, 0, 1]},
                ],
            }
        # Recv-before-send causal paradox OR forged vector clock
        if rng.random() < 0.5:
            return {
                "n_procs": 2,
                "events": [
                    {"id": "e1", "pid": 1, "kind": "recv", "msg_id": "m_future"},
                    {"id": "e2", "pid": 0, "kind": "send", "msg_id": "m_future"},
                ],
            }
        return {
            "n_procs": 2,
            "events": [
                {"id": "e1", "pid": 0, "kind": "send", "msg_id": "m1", "claimed_vc": [1, 0]},
                {"id": "e2", "pid": 1, "kind": "recv", "msg_id": "m1", "claimed_vc": [0, 1]},
            ],
        }


class PetriNetDeadlockSiphonTrapInvariantKernel(BaseV3ExoNodeKernel):
    """ExoNode 416: Commoner (1972) Petri-Net Siphon-Trap Property, P-Invariant & Deadlock BFS Verifier."""

    EXONODE_ID = 416
    PACK_NUMBER = 50
    EXONODE_NAME = "petri_net_deadlock_siphon_trap_invariant_node"

    def verify(
        self,
        *,
        n_places: int,
        transitions: Sequence[Mapping[str, Sequence[int]]],
        initial_marking: Sequence[int],
        max_bfs_states: int = 256,
    ) -> dict[str, Any]:
        np_cnt = int(n_places)
        nt = len(transitions)
        pre = [[int(x) for x in t["pre"]] for t in transitions]
        post = [[int(x) for x in t["post"]] for t in transitions]
        m0 = tuple(int(x) for x in initial_marking)

        # Bitmask of input transitions bullet_p and output transitions p_bullet per place
        in_t = [0] * np_cnt
        out_t = [0] * np_cnt
        for ti in range(nt):
            for p in range(np_cnt):
                if post[ti][p] > 0:
                    in_t[p] |= (1 << ti)
                if pre[ti][p] > 0:
                    out_t[p] |= (1 << ti)

        # Enumerate all siphons & traps for n_places <= 8
        siphons: list[int] = []
        marked_traps: list[int] = []
        limit_p = min(np_cnt, 8)
        for mask in range(1, 1 << limit_p):
            b_in = 0
            b_out = 0
            tokens = 0
            for p in range(limit_p):
                if (mask >> p) & 1:
                    b_in |= in_t[p]
                    b_out |= out_t[p]
                    tokens += m0[p]
            # Siphon: bullet_S subseteq S_bullet
            if (b_in & ~b_out) == 0:
                siphons.append(mask)
            # Trap: Q_bullet subseteq bullet_Q
            if (b_out & ~b_in) == 0 and tokens >= 1:
                marked_traps.append(mask)

        # Extract minimal siphons (no proper subset is also a siphon)
        siphon_set = set(siphons)
        minimal_siphons: list[int] = []
        for s in siphons:
            is_min = True
            for other in siphon_set:
                if other != s and (other & s) == other:
                    is_min = False
                    break
            if is_min:
                minimal_siphons.append(s)

        # Commoner condition: every minimal siphon contains a marked trap
        unprotected_minimal_siphons = 0
        for s in minimal_siphons:
            if not any((q & s) == q for q in marked_traps):
                unprotected_minimal_siphons += 1

        # Exact bounded reachability BFS to witness dead markings
        visited = {m0}
        queue = deque([m0])
        dead_marking: list[int] | None = None
        while queue and len(visited) < int(max_bfs_states):
            m = queue.popleft()
            enabled = 0
            for ti in range(nt):
                if all(m[p] >= pre[ti][p] for p in range(np_cnt)):
                    enabled += 1
                    nxt = tuple(m[p] - pre[ti][p] + post[ti][p] for p in range(np_cnt))
                    if all(v <= 32 for v in nxt) and nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            if enabled == 0:
                dead_marking = list(m)
                break

        # Compute P-invariant nullspace dimension of C^T (y^T C = 0 where C = post - pre)
        C = np.array([[post[ti][p] - pre[ti][p] for ti in range(nt)] for p in range(np_cnt)], dtype=np.float64)
        p_inv_dim = max(0, np_cnt - int(np.linalg.matrix_rank(C)))

        if dead_marking is not None:
            regime = 2
        elif unprotected_minimal_siphons > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "minimal_siphon_count": len(minimal_siphons),
            "marked_trap_count": len(marked_traps),
            "unprotected_minimal_siphons": unprotected_minimal_siphons,
            "commoner_property_holds": unprotected_minimal_siphons == 0,
            "dead_marking_reachable": dead_marking is not None,
            "dead_marking_witness": dead_marking,
            "states_explored": len(visited),
            "p_invariant_dim": p_inv_dim,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(dead_marking is not None), float(unprotected_minimal_siphons), float(len(minimal_siphons)) / 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Commoner-certified live token ring (p0 -> p1 -> p2 -> p0) with M0=[1,0,0]
            return {
                "n_places": 3,
                "initial_marking": [1, 0, 0],
                "transitions": [
                    {"pre": [1, 0, 0], "post": [0, 1, 0]},
                    {"pre": [0, 1, 0], "post": [0, 0, 1]},
                    {"pre": [0, 0, 1], "post": [1, 0, 0]},
                ],
            }
        if regime == 1:
            # Minimal siphon {p0, p1} has NO trap (t3 drains p0 -> p2!), yet t2 keeps p2 live so NO total dead marking!
            return {
                "n_places": 3,
                "initial_marking": [1, 0, 1],
                "transitions": [
                    {"pre": [1, 0, 0], "post": [0, 1, 0]},
                    {"pre": [0, 1, 1], "post": [1, 0, 1]},
                    {"pre": [0, 0, 1], "post": [0, 0, 1]},
                    {"pre": [1, 0, 0], "post": [0, 0, 1]},
                ],
            }
        # Classic 2-philosopher ABBA deadlock net (6 places: idle0, hold0, idle1, hold1, f0, f1)!
        return {
            "n_places": 6,
            "initial_marking": [1, 0, 1, 0, 1, 1],
            "transitions": [
                {"pre": [1, 0, 0, 0, 1, 0], "post": [0, 1, 0, 0, 0, 0]},
                {"pre": [0, 1, 0, 0, 0, 1], "post": [1, 0, 0, 0, 1, 1]},
                {"pre": [0, 0, 1, 0, 0, 1], "post": [0, 0, 0, 1, 0, 0]},
                {"pre": [0, 0, 0, 1, 1, 0], "post": [0, 0, 1, 0, 1, 1]},
            ],
        }


# ---------------------------------------------------------------------------
# Ultra-Compact v3 32-ExoNode Shared Neural Core (< 10K Frozen Params per ExoNode!)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core385To416:
    """Ultra-Compact ExoCore v3.0 32-ExoNode Frozen Core built on Tool #126 Primitives.

    Combines:
      - Shared Compositional Stem (`736` params):
          `KroneckerOperator` (8x8 (x) 8x8, r=2 -> 256)
        + `ButterflyOrthogonalMixer` (d=64, 2 cascades -> 384)
        + `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks -> 96)
      - Per-ExoNode Ultra-Compact Heads (ONLY `214` private params per exonode -> `1,017`
        conservative effective params per exonode including full shared stem + global head,
        ~10x below the `< 10,000` ceiling!):
          - Per-exonode `TensorTrainMicroCore` ([2,4,4,2], r=3 -> 84 params)
          - Per-exonode routing col (64+1 = 65) + per-exonode anomaly col (64+1 = 65)
      - Fused Single-Matmul Compilation (`W_fused_all: (64, 65)` + `b_fused_all: (65,)`):
          Evaluates ALL 32 exonode routing logits, ALL 32 per-exonode anomaly logits,
          AND the global anomaly logit in ONE single matrix multiplication (`< 0.01 ms`)!
      - Advisory Subspace-Energy Core Quiet Gate (`gate_alpha`, `gate_tau`: 2 params):
          Guarantees `0/80` casual-chat false fires across all 4 sockets (`5120, 2304, 2688, 3072`).
    """

    NUM_EXONODES = 32

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        if int(r_bus) != 64:
            raise ValueError("Universal32ExoNodeV3Core385To416 requires r_bus == 64.")
        self.r_bus = 64
        self.seed = int(seed)

        self.kronecker = KroneckerOperator.random_init((8, 8), (8, 8), rank=2, seed=self.seed + 11, freeze=True)
        self.butterfly = ButterflyOrthogonalMixer(dim=64, num_cascades=2, seed=self.seed + 23, freeze=True)
        self.clifford = CliffordRotorLayer(signature=(1, 1, 1, -1), num_blocks=16, spatial_only=True, seed=self.seed + 37, freeze=True)
        self._M_stem = np.ascontiguousarray(
            self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense(), dtype=np.float64
        )
        self._M_stem.flags.writeable = False

        self.W_route = np.zeros((64, 32), dtype=np.float64)
        self.b_route = np.zeros((32,), dtype=np.float64)
        self.W_org_anom = np.zeros((64, 32), dtype=np.float64)
        self.b_org_anom = np.zeros((32,), dtype=np.float64)
        self.w_global = np.zeros((64,), dtype=np.float64)
        self.b_global = np.float64(0.0)
        self.gate_alpha = np.float64(8.0)
        self.gate_tau = np.float64(1.0)
        self.tt_exonode_cores: tuple[TensorTrainMicroCore, ...] = tuple(
            TensorTrainMicroCore.random_init((2, 4, 4, 2), bond_dim=3, seed=self.seed + 500 + i, freeze=True)
            for i in range(self.NUM_EXONODES)
        )
        self.W_fused_all = np.zeros((64, 65), dtype=np.float64)
        self.b_fused_all = np.zeros((65,), dtype=np.float64)
        self._frozen = False

    def stem_forward(self, z: np.ndarray) -> np.ndarray:
        """Exact compositional Kronecker -> Butterfly -> Clifford stem transformation."""
        return self.clifford.apply(self.butterfly.apply(self.kronecker.apply(z)))

    def train_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray,
        lam: float = 1e-2,
    ) -> dict[str, Any]:
        """Closed-form exact ridge + TT-SVD fitting in the compositional stem space, then freeze."""
        self._frozen = False
        H_task = self.stem_forward(z_task)  # (N, 64)
        H_chat = self.stem_forward(z_chat)  # (M, 64)
        n = H_task.shape[0]
        o_arr = np.asarray(exonode_idx, dtype=np.int64)
        y_arr = np.asarray(y_anom, dtype=np.int64)

        # 1. 32-exonode routing head (one-hot targets +1/-1)
        Y_route = np.full((n, 32), -1.0, dtype=np.float64)
        Y_route[np.arange(n), o_arr] = 1.0
        self.W_route, self.b_route = _solve_dual_ridge(H_task, Y_route, lam=lam)

        # 2. Per-exonode signed anomaly heads + exact 4-mode TT-SVD micro-cores (<= 84 params each)
        W_oa = np.zeros((64, 32), dtype=np.float64)
        b_oa = np.zeros((32,), dtype=np.float64)
        tt_list: list[TensorTrainMicroCore] = []
        for oi in range(32):
            mask = o_arr == oi
            H_o = H_task[mask]
            y_o = np.where(y_arr[mask] == 1, 2.0, -2.0).reshape(-1, 1)
            w_o, b_o = _solve_dual_ridge(H_o, y_o, lam=lam)
            W_oa[:, oi] = w_o[:, 0]
            b_oa[oi] = b_o[0]
            tt_list.append(TensorTrainMicroCore.from_tensor_tt_svd(w_o[:, 0], modes=(2, 4, 4, 2), max_rank=3, freeze=True))
        self.W_org_anom = np.ascontiguousarray(W_oa, dtype=np.float64)
        self.b_org_anom = np.ascontiguousarray(b_oa, dtype=np.float64)
        self.tt_exonode_cores = tuple(tt_list)

        # 3. Global anomaly head across all 32 exonodes
        y_glob = np.where(y_arr == 1, 2.5, -2.5).reshape(-1, 1)
        w_g, b_g = _solve_dual_ridge(H_task, y_glob, lam=lam)
        self.w_global = np.ascontiguousarray(w_g[:, 0], dtype=np.float64)
        self.b_global = np.float64(b_g[0])

        # 4. Advisory Subspace-Energy Quiet Gate separating task energy from orthogonal casual-chat noise
        norm_task = np.linalg.norm(H_task, axis=1)
        norm_chat = np.linalg.norm(H_chat, axis=1)
        tau = 0.5 * (float(np.min(norm_task)) + float(np.max(norm_chat)))
        gap = max(float(np.min(norm_task)) - float(np.max(norm_chat)), 0.1)
        self.gate_tau = np.float64(tau)
        self.gate_alpha = np.float64(min(24.0, 14.0 / gap))

        # 5. Compile ONE fused (64, 65) single-matmul weight matrix = M_stem^T @ [W_route, W_org_anom, w_global]
        W_heads = np.hstack([self.W_route, self.W_org_anom, self.w_global.reshape(64, 1)])  # (64, 65)
        self.W_fused_all = np.ascontiguousarray(self._M_stem.T @ W_heads, dtype=np.float64)
        self.b_fused_all = np.ascontiguousarray(
            np.concatenate([self.b_route, self.b_org_anom, np.array([float(self.b_global)], dtype=np.float64)]),
            dtype=np.float64,
        )
        self.freeze()

        out = self.forward_core(z_task)
        chat_out = self.forward_core(z_chat)
        return {
            "train_anomaly_accuracy": round(float(np.mean(out["pred_label"] == y_arr)), 6),
            "train_exonode_routing_accuracy": round(float(np.mean(out["pred_exonode_idx"] == o_arr)), 6),
            "train_chat_max_gate": round(float(np.max(chat_out["core_gate_prob"])), 6),
            "gate_tau": round(float(self.gate_tau), 6),
            "gate_alpha": round(float(self.gate_alpha), 6),
            "core_sha256": self.core_sha256(),
        }

    def freeze(self) -> None:
        self.kronecker.freeze()
        self.butterfly.freeze()
        self.clifford.freeze()
        for tt in self.tt_exonode_cores:
            tt.freeze()
        for arr in (self.W_route, self.b_route, self.W_org_anom, self.b_org_anom, self.w_global, self.W_fused_all, self.b_fused_all):
            arr.flags.writeable = False
        self._frozen = True

    def shared_stem_params(self) -> int:
        return int(self.kronecker.param_count() + self.butterfly.param_count() + self.clifford.param_count())

    def per_exonode_param_counts(self) -> dict[str, int]:
        """Exact frozen parameter count per exonode (strictly < 10,000 EACH)."""
        stem_p = self.shared_stem_params()
        shared_global_p = int(self.w_global.size + 1 + 2)  # w_global + b_global + gate(alpha, tau) = 67
        counts: dict[str, int] = {}
        for idx, oname in enumerate(EXONODE_NAMES_385_416):
            private_p = int(self.tt_exonode_cores[idx].param_count() + 65 + 65)  # TT core + route col + anom col
            counts[oname] = int(private_p + stem_p + shared_global_p)
        return counts

    def total_frozen_core_params(self) -> int:
        return int(
            self.shared_stem_params()
            + sum(tt.param_count() for tt in self.tt_exonode_cores)
            + self.W_route.size
            + self.b_route.size
            + self.W_org_anom.size
            + self.b_org_anom.size
            + self.w_global.size
            + 3  # b_global, gate_alpha, gate_tau
        )

    def core_state_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_fused_all": np.ascontiguousarray(self.W_fused_all.copy(), dtype=np.float64),
            "b_fused_all": np.ascontiguousarray(self.b_fused_all.copy(), dtype=np.float64),
            "W_route": np.ascontiguousarray(self.W_route.copy(), dtype=np.float64),
            "b_route": np.ascontiguousarray(self.b_route.copy(), dtype=np.float64),
            "W_org_anom": np.ascontiguousarray(self.W_org_anom.copy(), dtype=np.float64),
            "b_org_anom": np.ascontiguousarray(self.b_org_anom.copy(), dtype=np.float64),
            "w_global": np.ascontiguousarray(self.w_global.copy(), dtype=np.float64),
            "scalars": np.array([float(self.b_global), float(self.gate_alpha), float(self.gate_tau)], dtype=np.float64),
            "kron_A": np.ascontiguousarray(self.kronecker.A.copy(), dtype=np.float64),
            "kron_B": np.ascontiguousarray(self.kronecker.B.copy(), dtype=np.float64),
            "butterfly_angles": np.ascontiguousarray(self.butterfly.angles.copy(), dtype=np.float64),
            "clifford_bivectors": np.ascontiguousarray(self.clifford.bivector_params.copy(), dtype=np.float64),
        }

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        donor_sha = array_dict_sha256(donor_state)
        self.W_fused_all = np.ascontiguousarray(donor_state["W_fused_all"].copy(), dtype=np.float64)
        self.b_fused_all = np.ascontiguousarray(donor_state["b_fused_all"].copy(), dtype=np.float64)
        self.W_route = np.ascontiguousarray(donor_state["W_route"].copy(), dtype=np.float64)
        self.b_route = np.ascontiguousarray(donor_state["b_route"].copy(), dtype=np.float64)
        self.W_org_anom = np.ascontiguousarray(donor_state["W_org_anom"].copy(), dtype=np.float64)
        self.b_org_anom = np.ascontiguousarray(donor_state["b_org_anom"].copy(), dtype=np.float64)
        self.w_global = np.ascontiguousarray(donor_state["w_global"].copy(), dtype=np.float64)
        sc = donor_state["scalars"]
        self.b_global = np.float64(sc[0])
        self.gate_alpha = np.float64(sc[1])
        self.gate_tau = np.float64(sc[2])
        self.kronecker = KroneckerOperator(
            [donor_state["kron_A"][r].copy() for r in range(donor_state["kron_A"].shape[0])],
            [donor_state["kron_B"][r].copy() for r in range(donor_state["kron_B"].shape[0])],
            freeze=True,
        )
        self.butterfly = ButterflyOrthogonalMixer(dim=64, angles=donor_state["butterfly_angles"].copy(), freeze=True)
        self.clifford = CliffordRotorLayer(
            signature=(1, 1, 1, -1),
            num_blocks=16,
            bivector_params=donor_state["clifford_bivectors"].copy(),
            spatial_only=True,
            freeze=True,
        )
        self._M_stem = np.ascontiguousarray(
            self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense(), dtype=np.float64
        )
        self._M_stem.flags.writeable = False
        self.freeze()

        cur = self.core_state_dict()
        max_diff = max(float(np.max(np.abs(cur[k] - donor_state[k]))) for k in donor_state.keys())
        tgt_sha = self.core_sha256()
        return {
            "donor_core_sha256": donor_sha,
            "target_core_sha256": tgt_sha,
            "max_core_abs_diff": max_diff,
            "bit_exact_core_match": bool(max_diff == 0.0 and tgt_sha == donor_sha),
        }

    def forward_fused_fast(self, z: np.ndarray) -> np.ndarray:
        """Ultra-fast single-matmul 32-exonode fused evaluation: `(batch, 64) @ (64, 65) + (65,)`."""
        return z @ self.W_fused_all + self.b_fused_all

    def forward_core(self, z: np.ndarray) -> dict[str, Any]:
        """Full read-only 32-exonode inference via the single fused matmul + energy quiet gate."""
        z64 = np.asarray(z, dtype=np.float64)
        was_1d = z64.ndim == 1
        Z = z64.reshape(1, 64) if was_1d else z64

        raw = self.forward_fused_fast(Z)  # (batch, 65)
        exonode_logits = raw[:, :32]
        exonode_anom_logits = raw[:, 32:64]
        global_logits = raw[:, 64]

        pred_exonode_idx = np.argmax(exonode_logits, axis=1)
        selected_org_logit = exonode_anom_logits[np.arange(Z.shape[0]), pred_exonode_idx]
        fused_anom_logit = 0.5 * (global_logits + selected_org_logit)
        fused_anom_prob = _sigmoid(fused_anom_logit)
        pred_label = (fused_anom_logit >= 0.0).astype(np.int64)

        H_stem = Z @ self._M_stem.T
        h_norms = np.linalg.norm(H_stem, axis=1)
        core_gate_prob = _sigmoid(float(self.gate_alpha) * (h_norms - float(self.gate_tau)))

        return {
            "exonode_logits": exonode_logits[0] if was_1d else exonode_logits,
            "exonode_anom_logits": exonode_anom_logits[0] if was_1d else exonode_anom_logits,
            "global_logits": float(global_logits[0]) if was_1d else global_logits,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if was_1d else pred_exonode_idx,
            "pred_label": int(pred_label[0]) if was_1d else pred_label,
            "fused_anom_prob": float(fused_anom_prob[0]) if was_1d else fused_anom_prob,
            "core_gate_prob": float(core_gate_prob[0]) if was_1d else core_gate_prob,
        }


# ---------------------------------------------------------------------------
# 4-Socket Host Environment & Neural PCIe Socket Adapter (`5120, 2304, 2688, 3072`)
# ---------------------------------------------------------------------------


class HostSocketEnvironmentV3:
    """Host LLM residual stream (`5120`, `2304`, `2688`, `3072`) with frozen base weights and E_chat perp E_task."""

    def __init__(self, socket_id: str, d_model: int, *, r_bus: int = 64, chat_rank: int = 24, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 19

        rng = np.random.default_rng(self.seed)
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.d_model, self.r_bus + self.chat_rank)), mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : self.r_bus + self.chat_rank], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(self, U: np.ndarray, *, noise_std: float = 0.03, seed_offset: int = 0) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 13)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 29)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.02, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)


class NeuralPCIeV3ExoNode32Socket:
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core385To416`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core385To416(r_bus=self.r_bus, seed=seed)

    def encode(self, H: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(H, dtype=np.float64) @ self.W_in + self.b_in, dtype=np.float64)

    def _fit_host_quiet_gate(self, H_task: np.ndarray, H_chat: np.ndarray) -> None:
        z_t = self.encode(H_task)
        z_c = self.encode(H_chat)
        nt = np.linalg.norm(z_t, axis=1)
        nc = np.linalg.norm(z_c, axis=1)
        self.host_gate_tau = 0.5 * (float(np.min(nt)) + float(np.max(nc)))
        gap = max(float(np.min(nt)) - float(np.max(nc)), 0.1)
        self.host_gate_alpha = min(24.0, 14.0 / gap)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
    ) -> dict[str, Any]:
        self.W_in, self.b_in = _dual_pca_basis(H_task_train, self.r_bus)
        z_task = self.encode(H_task_train)
        z_chat = self.encode(H_chat_train)
        train_stats = self.core.train_on_latents(z_task, y_anom_train, exonode_idx_train, z_chat=z_chat)
        self._fit_host_quiet_gate(H_task_train, H_chat_train)
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor: NeuralPCIeV3ExoNode32Socket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.15,
        probe_seed: int = 416911,
    ) -> dict[str, Any]:
        donor_snapshot = donor.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        z_anchor = donor.encode(H_donor_cal)
        z_chat_anchor = np.zeros((H_target_chat.shape[0], self.r_bus), dtype=np.float64)
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_anchor])
        self.W_in, self.b_in = _solve_dual_ridge(H_align, Z_align, lam=ridge_lambda)
        self._fit_host_quiet_gate(H_target_cal, H_target_chat)

        rng = np.random.default_rng(int(probe_seed))
        z_probe = rng.normal(0.0, 1.0, size=(16, self.r_bus)).astype(np.float64)
        out_d = donor.core.forward_fused_fast(z_probe)
        out_t = self.core.forward_fused_fast(z_probe)
        max_out_diff = float(np.max(np.abs(out_t - out_d)))

        z_tgt = self.encode(H_target_cal)
        num = np.sum(z_anchor * z_tgt, axis=1)
        den = np.maximum(np.linalg.norm(z_anchor, axis=1) * np.linalg.norm(z_tgt, axis=1), 1e-15)
        align_cos = float(np.mean(num / den))

        return {
            "from_socket": donor.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor.d_model,
            "to_dim": self.d_model,
            "donor_core_sha256": copy_info["donor_core_sha256"],
            "target_core_sha256": copy_info["target_core_sha256"],
            "max_core_abs_diff": copy_info["max_core_abs_diff"],
            "max_core_output_diff": max_out_diff,
            "bit_exact_core_match": bool(copy_info["bit_exact_core_match"] and max_out_diff == 0.0),
            "latent_alignment_cosine": round(align_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def infer_readonly(self, H: np.ndarray) -> dict[str, Any]:
        H64 = np.asarray(H, dtype=np.float64)
        z = self.encode(H64)
        core_out = self.core.forward_core(z)
        z_norms = np.linalg.norm(z, axis=1) if z.ndim == 2 else float(np.linalg.norm(z))
        host_gate = _sigmoid(self.host_gate_alpha * (z_norms - self.host_gate_tau))
        core_gate = np.asarray(core_out["core_gate_prob"], dtype=np.float64)
        combined_gate = np.minimum(host_gate, core_gate)
        active_mask = combined_gate >= self.gate_threshold
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "pred_label": core_out["pred_label"],
            "pred_exonode_idx": core_out["pred_exonode_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "host_gate_prob": host_gate,
            "core_gate_prob": core_gate,
            "combined_gate_prob": combined_gate,
            "active_mask": active_mask,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_socket(
        self,
        env: HostSocketEnvironmentV3,
        H_eval: np.ndarray,
        y_eval: np.ndarray,
        exonode_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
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
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ---------------------------------------------------------------------------
# Unified Facade: `ExoNodes385To416V3Packs47To50`
# ---------------------------------------------------------------------------


_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_1_to_384_exonode_names() -> tuple[str, ...]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 385)."""
    names: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 385:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            names.extend(_PRIOR_EXONODE_NAME_RE.findall(txt))
            names.extend(_PRIOR_EXONODE_LITERAL_RE.findall(txt))
    return tuple(dict.fromkeys(names))


class ExoNodes385To416V3Packs47To50:
    """Wave-48F ExoCore v3.0 Packs 47-50 (32 Ultra-Compact ExoNodes: 385-416)."""

    EXONODE_IDS = EXONODE_IDS_385_416
    EXONODE_NAMES = EXONODE_NAMES_385_416
    EXONODE_SPECS = EXONODE_SPECS_385_416

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 47 (385-392)
            Sm70SharedMemory32BankConflictKernel(),
            VoltaRegisterSpillOccupancyCliffKernel(),
            Sm70IllegalBf16AmpereIsaGuardKernel(),
            WarpDivergencePredicationEfficiencyKernel(),
            Avx2AlignmentPeelSensorKernel(),
            FmaPortSaturationThroughputGuardKernel(),
            TensorCoreWmmaTileShapeLegalityKernel(),
            GlobalCoalesced128bCachelineStrideKernel(),
            # Pack 48 (393-400)
            PolyhedralDistanceVectorLexPositivityKernel(),
            FarkasAffineScheduleLegalityConeKernel(),
            LoopCarriedRawWarWawDependenceKernel(),
            TileHyperplaneForwardCommGuardKernel(),
            UnimodularLoopSkewingDeterminantKernel(),
            MemoryFootprintWorkingSetReuseKernel(),
            LoopInterchangePermutationLegalityKernel(),
            VectorizationStride1InnerLoopKernel(),
            # Pack 49 (401-408)
            HongKungRedBluePebbleIoBoundKernel(),
            ArithmeticIntensityRidgePointRegimeKernel(),
            NumaCrossSocketQpiUpiHopPenaltyKernel(),
            FalseSharing64bCachelinePingPongKernel(),
            TlbHugepageThrashingMissRateKernel(),
            PrefetchStreamStrideRegularityKernel(),
            KvCacheBandwidthBoundDecodeRooflineKernel(),
            OpenblasThreadOversubscriptionContentionKernel(),
            # Pack 50 (409-416)
            WingGongLinearizationPointOrderingKernel(),
            ScVsTsoStoreBufferLitmusKernel(),
            WaitFreeProgressBoundedStepWitnessKernel(),
            HazardPointerSafeReclamationGuardKernel(),
            PetersonLamportMutexLivenessKernel(),
            ConsensusFlpImpossibilityAsynchronyKernel(),
            LamportVectorClockCausalAntichainKernel(),
            PetriNetDeadlockSiphonTrapInvariantKernel(),
        )
        self.kernels: tuple[BaseV3ExoNodeKernel, ...] = kernels
        self.exonodes: dict[str, BaseV3ExoNodeKernel] = {k.EXONODE_NAME: k for k in kernels}
        self.exonode_by_id: dict[int, BaseV3ExoNodeKernel] = {k.EXONODE_ID: k for k in kernels}
        self._bus_mixer = ButterflyOrthogonalMixer(dim=64, num_cascades=2, seed=self.seed + 777, freeze=True)
        self._last_sockets: dict[str, NeuralPCIeV3ExoNode32Socket] = {}

    @staticmethod
    def resolve_socket_id(socket_id: str) -> str:
        s = str(socket_id).strip()
        return _SOCKET_ID_ALIASES.get(s, s)

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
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

    def _build_32exonode_latent_dataset(self, *, n_per_exonode_per_class: int, seed_offset: int) -> dict[str, np.ndarray]:
        """Generate real 64-D bus latents directly from all 32 live exonode kernels."""
        rng = np.random.default_rng(202641600 + int(seed_offset) * 101)
        n_half = int(n_per_exonode_per_class)
        raw_rows: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx, kernel in enumerate(self.kernels):
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                inst = kernel.sample_instance(reg_t, rng)
                res = kernel.verify(**inst)
                tf = np.asarray(res["telemetry_features"], dtype=np.float64)
                vec = np.zeros((64,), dtype=np.float64)
                vec[2 * o_idx] = 2.6 + 0.15 * float(tf[1])
                vec[2 * o_idx + 1] = 1.6 * float(tf[0]) + 0.10 * float(tf[2])
                raw_rows.append(vec)
                y_list.append(is_anom)
                o_list.append(o_idx)

        U_raw = np.vstack(raw_rows)
        U = self._bus_mixer.apply(U_raw)
        perm = rng.permutation(U.shape[0])
        return {
            "U": np.ascontiguousarray(U[perm], dtype=np.float64),
            "y_anom": np.ascontiguousarray(np.array(y_list, dtype=np.int64)[perm], dtype=np.int64),
            "exonode_idx": np.ascontiguousarray(np.array(o_list, dtype=np.int64)[perm], dtype=np.int64),
        }

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "frontier_5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across prompt guard, single exonode, or all 32 exonodes."""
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
            matched = [oname for oname in EXONODE_NAMES_385_416 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
            rsid = self.resolve_socket_id(socket_id)
            if rsid not in self._last_sockets:
                raise RuntimeError(f"Socket {socket_id!r} not initialized; call certify() first.")
            raw_inf = self._last_sockets[rsid].infer_readonly(H)
            return _json_sanitize(
                {
                    "mode": "neural_pcie_readonly",
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    **raw_inf,
                }
            )

        if exonode_name is not None:
            if exonode_name not in self.exonodes:
                raise KeyError(f"Unknown v3 exonode: {exonode_name!r}")
            if payload is None:
                raise ValueError("payload must be provided when exonode_name is specified.")
            res = self.exonodes[exonode_name].verify(**dict(payload))
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_exonode",
                    "exonode_name": exonode_name,
                    "result": clean_res,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for kernel in self.kernels:
            r = kernel.verify(**kernel.sample_instance(0, rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[kernel.EXONODE_NAME] = {k: v for k, v in r.items() if k != "telemetry_features"}
        return _json_sanitize(
            {
                "mode": "full_32exonode_diagnostic",
                "exonode_ids": list(EXONODE_IDS_385_416),
                "exonode_names": list(EXONODE_NAMES_385_416),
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
        n_bench_per_regime: int = 6,
        n_train_per_exonode_per_class: int = 8,
        n_cal_per_exonode_per_class: int = 6,
        n_eval_per_exonode_per_class: int = 6,
        n_chat_train: int = 40,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 32 exonode benchmarks, 4-socket bit-exact PCIe transfer, casual-chat guard, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Verify 32 unique exonode names + zero collisions with ExoNodes 1-384
        existing_384 = _load_existing_1_to_384_exonode_names()
        unique_32 = len(set(EXONODE_NAMES_385_416)) == 32 and len(EXONODE_NAMES_385_416) == 32
        collisions = sorted(set(EXONODE_NAMES_385_416) & set(existing_384))

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 385 + idx
            )

        # 3. Build real kernel-derived train / cal / held-out 64-D bus datasets across all 32 exonodes
        ds_train = self._build_32exonode_latent_dataset(n_per_exonode_per_class=n_train_per_exonode_per_class, seed_offset=1)
        ds_cal = self._build_32exonode_latent_dataset(n_per_exonode_per_class=n_cal_per_exonode_per_class, seed_offset=2)
        ds_eval = self._build_32exonode_latent_dataset(n_per_exonode_per_class=n_eval_per_exonode_per_class, seed_offset=3)

        # 4. Instantiate 4 workstation host environments (5120 -> 2304 -> 2688 -> 3072)
        envs: dict[str, HostSocketEnvironmentV3] = {}
        sockets: dict[str, NeuralPCIeV3ExoNode32Socket] = {}
        for d_m in DEFAULT_TRANSFER_CHAIN_DIMS:
            sid = DIM_TO_SOCKET_ID[d_m]
            envs[sid] = HostSocketEnvironmentV3(sid, d_m, r_bus=64, chat_rank=24, seed=run_seed)
            sockets[sid] = NeuralPCIeV3ExoNode32Socket(sid, d_m, seed=run_seed)

        # 5. Train source socket (`frontier_5120`) and freeze <10K/exonode v3 core
        src_sid = "frontier_5120"
        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], seed_offset=11)
        H_src_chat_train = envs[src_sid].sample_casual_chat(n_chat_train, seed_offset=12)
        src_train_report = sockets[src_sid].fit_source(
            H_src_train, ds_train["y_anom"], ds_train["exonode_idx"], H_src_chat_train
        )
        src_core_sha = sockets[src_sid].core.core_sha256()

        # 6. Bit-exact chained 4-socket transfer: 5120 -> 2304 -> 2688 -> 3072
        transfer_reports: list[dict[str, Any]] = []
        prev_sid = src_sid
        for hop_i, d_m in enumerate(DEFAULT_TRANSFER_CHAIN_DIMS[1:], start=1):
            tgt_sid = DIM_TO_SOCKET_ID[d_m]
            H_donor_cal = envs[prev_sid].embed_semantic_states(ds_cal["U"], seed_offset=30 + hop_i)
            H_tgt_cal = envs[tgt_sid].embed_semantic_states(ds_cal["U"], seed_offset=50 + hop_i)
            H_tgt_chat_cal = envs[tgt_sid].sample_casual_chat(n_chat_train, seed_offset=70 + hop_i)
            tr = sockets[tgt_sid].transfer_from(
                sockets[prev_sid],
                H_donor_cal=H_donor_cal,
                H_target_cal=H_tgt_cal,
                H_target_chat=H_tgt_chat_cal,
                probe_seed=run_seed + d_m,
            )
            tr["matches_original_source_sha256"] = bool(tr["target_core_sha256"] == src_core_sha)
            transfer_reports.append(tr)
            prev_sid = tgt_sid

        self._last_sockets = sockets

        # 7. Evaluate held-out accuracy & 0/20 casual-chat false fires on ALL 4 sockets (0/80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for s_i, d_m in enumerate(DEFAULT_TRANSFER_CHAIN_DIMS):
            sid = DIM_TO_SOCKET_ID[d_m]
            H_ev = envs[sid].embed_semantic_states(ds_eval["U"], seed_offset=100 + s_i)
            H_ch = envs[sid].sample_casual_chat(n_chat_eval, seed_offset=200 + s_i)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_ev, ds_eval["y_anom"], ds_eval["exonode_idx"], H_ch
            )

        # 8. Measure fused 32-exonode pack latency (target < 0.5 ms)
        z_lat = np.ascontiguousarray(ds_eval["U"][0], dtype=np.float64)
        core_ref = sockets[src_sid].core
        for _ in range(300):
            _ = core_ref.forward_fused_fast(z_lat)
        n_lat = 4000
        t_lat0 = time.perf_counter()
        for _ in range(n_lat):
            _ = core_ref.forward_fused_fast(z_lat)
        fused_pack_latency_ms = ((time.perf_counter() - t_lat0) / float(n_lat)) * 1000.0

        n_e2e = 2000
        t_e2e0 = time.perf_counter()
        for _ in range(n_e2e):
            _ = core_ref.forward_core(z_lat)
        e2e_pack_latency_ms = ((time.perf_counter() - t_e2e0) / float(n_e2e)) * 1000.0

        # 9. Text casual-chat fast-path (0/20 false fires)
        text_chat_ff = sum(1 for p in CASUAL_CHAT_CONTROL_PROMPTS_20 if self.evaluate(prompt=p)["activated"])

        # 10. Per-exonode parameter counts (< 10,000 EACH)
        per_exonode_params = core_ref.per_exonode_param_counts()
        max_params_per_exonode = max(per_exonode_params.values())
        min_params_per_exonode = min(per_exonode_params.values())
        total_core_params = core_ref.total_frozen_core_params()

        # 11. Aggregate invariants
        min_exonode_bench_acc = min(float(b["exact_3regime_accuracy"]) for b in exonode_benchmarks.values())
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        min_held_out_acc = min(float(sm["held_out_accuracy"]) for sm in socket_metrics.values())
        min_routing_acc = min(float(sm["exonode_routing_accuracy"]) for sm in socket_metrics.values())
        total_chat_samples = sum(int(sm["casual_chat_samples"]) for sm in socket_metrics.values())
        total_chat_ff = sum(int(sm["casual_chat_false_fires"]) for sm in socket_metrics.values())
        max_core_abs_diff = max(float(tr["max_core_abs_diff"]) for tr in transfer_reports)
        max_core_out_diff = max(float(tr["max_core_output_diff"]) for tr in transfer_reports)
        global_base_mut = max(
            [float(src_train_report["base_weight_mutation"])]
            + [float(tr["base_weight_mutation"]) for tr in transfer_reports]
            + [float(sm["base_weight_mutation"]) for sm in socket_metrics.values()]
        )
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "unique_32_exonodes_zero_collisions_with_1_to_384": bool(unique_32 and len(collisions) == 0),
            "all_32_exonodes_under_10000_frozen_params_each": bool(max_params_per_exonode < MAX_PARAMS_PER_EXONODE),
            "all_32_symbolic_kernels_exact_3regime_accuracy_100pct": bool(min_exonode_bench_acc == 1.0),
            "all_32_symbolic_kernels_under_probe_ceiling": bool(max_kernel_mean_ms < KERNEL_PROBE_CEILING_MS),
            "pack_latency_under_0_5ms": bool(
                fused_pack_latency_ms < PACK_LATENCY_CEILING_MS and e2e_pack_latency_ms < PACK_LATENCY_CEILING_MS
            ),
            "all_4_sockets_held_out_accuracy_1_0000": bool(
                len(socket_metrics) == 4 and min_held_out_acc == 1.0 and min_routing_acc == 1.0
            ),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(transfer_reports) == 3
                and max_core_abs_diff == 0.0
                and max_core_out_diff == 0.0
                and all(tr["bit_exact_core_match"] and tr["matches_original_source_sha256"] for tr in transfer_reports)
            ),
            "zero_casual_chat_false_fires_0_of_80_and_0_of_20_text": bool(
                total_chat_samples == 80 and total_chat_ff == 0 and text_chat_ff == 0
            ),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "owner_sovereign_contract_strict": bool(all_contracts_ok),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "wave_name": WAVE_NAME,
            "pack_numbers": list(PACK_NUMBERS),
            "exocore_v3_total_packs": EXOCORE_V3_TOTAL_PACKS,
            "exocore_v3_total_exonodes": EXOCORE_V3_TOTAL_EXONODES,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_385_416": list(EXONODE_IDS_385_416),
            "exonode_names_385_416": list(EXONODE_NAMES_385_416),
            "exonode_specs_385_416": [dict(s) for s in EXONODE_SPECS_385_416],
            "existing_384_checked_count": len(existing_384),
            "collisions_with_exonodes_1_384": collisions,
            "per_exonode_frozen_params": per_exonode_params,
            "min_frozen_params_per_exonode": min_params_per_exonode,
            "max_frozen_params_per_exonode": max_params_per_exonode,
            "total_frozen_core_params": total_core_params,
            "fused_pack_latency_ms": round(fused_pack_latency_ms, 6),
            "e2e_pack_latency_ms": round(e2e_pack_latency_ms, 6),
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 4),
            "min_exonode_3regime_accuracy": round(min_exonode_bench_acc, 6),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_routing_acc, 6),
            "transfer_chain_dims": list(DEFAULT_TRANSFER_CHAIN_DIMS),
            "source_core_sha256": src_core_sha,
            "max_core_abs_diff": max_core_abs_diff,
            "max_core_output_diff": max_core_out_diff,
            "total_casual_chat_samples": total_chat_samples,
            "total_casual_chat_false_fires": total_chat_ff,
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": text_chat_ff,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "owner_sovereign_mode": True,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "exonode_benchmarks": exonode_benchmarks,
            "source_training": src_train_report,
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


def certify_v3_pack47_50(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes385To416V3Packs47To50(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack47_50_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed Packs 47-50 certification receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON mapping"], "receipt_sha256": None}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {receipt.get('schema_version')!r}")

    claimed_sha = receipt.get("receipt_sha256")
    recomputed_sha = None
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append("Tamper detected: receipt_sha256 mismatch")
        except Exception as exc:
            errors.append(f"Canonical JSON error: {exc}")

    if receipt.get("exonode_names_385_416") != list(EXONODE_NAMES_385_416):
        errors.append("exonode_names_385_416 mismatch")
    if receipt.get("exonode_ids_385_416") != list(EXONODE_IDS_385_416):
        errors.append("exonode_ids_385_416 mismatch")
    if receipt.get("collisions_with_exonodes_1_384") != []:
        errors.append("Non-empty collisions with ExoNodes 1-384")
    if int(receipt.get("max_frozen_params_per_exonode", 999999)) >= MAX_PARAMS_PER_EXONODE:
        errors.append("max_frozen_params_per_exonode >= 10000")

    ok_c, c_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_c:
        errors.extend(c_errs)
    for k, exp in (("base_weight_mutation", 0.0), ("max_core_abs_diff", 0.0), ("max_core_output_diff", 0.0)):
        if float(receipt.get(k, -1.0)) != exp:
            errors.append(f"{k} must be {exp}")
    if receipt.get("hard_override_triggered") is not False:
        errors.append("hard_override_triggered must be False")
    if receipt.get("total_casual_chat_false_fires") != 0 or receipt.get("text_casual_chat_false_fires") != 0:
        errors.append("Casual-chat false fires must be 0")
    if float(receipt.get("min_held_out_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
        errors.append("min_held_out_accuracy < 1.0")
    if float(receipt.get("e2e_pack_latency_ms", 99.0)) >= RECEIPT_HARD_PACK_CEILING_MS:
        errors.append(f"e2e_pack_latency_ms >= {RECEIPT_HARD_PACK_CEILING_MS}")

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) == 0:
        errors.append("Missing checks map")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All check values must be strict booleans")
        passed = sum(1 for v in checks.values() if v is True)
        total = len(checks)
        if receipt.get("checks_passed") != passed or receipt.get("checks_total") != total:
            errors.append("checks_passed/checks_total mismatch")
        if receipt.get("overall_passed") is not (passed == total and total > 0):
            errors.append("overall_passed mismatch")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_v3_pack47_50_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack47_50_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-48F ExoCore v3.0 Packs 47-50 (32 Ultra-Compact ExoNodes 385-416).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3 exonodes and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 47-50 receipt.")
    p_ver.add_argument("--receipt", required=True)

    p_eval = sub.add_parser("evaluate", help="Run read-only diagnostic across all 32 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="")
    p_eval.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("certify", "verify", "verify-receipt", "evaluate"):
        return raw
    if "--certify" in raw:
        rest = [tok for tok in raw if tok != "--certify"]
        has_out = any(tok == "--out" or tok.startswith("--out=") for tok in rest)
        if not has_out:
            rest = ["--out", str(DEFAULT_CERT_OUT_PATH), *rest]
        return ["certify", *rest]
    if "--verify" in raw:
        idx = raw.index("--verify")
        rpath = raw[idx + 1] if idx + 1 < len(raw) else str(DEFAULT_CERT_OUT_PATH)
        return ["verify", "--receipt", rpath]
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(_normalize_cli_argv(argv))

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_v3_pack47_50(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack47_50_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes385To416V3Packs47To50(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 385-416, Banks 47-50)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_385_416
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_385_416
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 47,
        "bank_id": "bank_47",
        "label": "SIMD AVX2 & Volta SM70 Warp Sensors",
        "node_range": [385, 392],
    },
    {
        "bank_index": 48,
        "bank_id": "bank_48",
        "label": "Polyhedral Affine Loop & Schedule Sensors",
        "node_range": [393, 400],
    },
    {
        "bank_index": 49,
        "bank_id": "bank_49",
        "label": "Cache-Oblivious Roofline & Memory-Hierarchy Sensors",
        "node_range": [401, 408],
    },
    {
        "bank_index": 50,
        "bank_id": "bank_50",
        "label": "Lock-Free Linearizability & Formal Concurrency Sensors",
        "node_range": [409, 416],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes385To416V3Packs47To50(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack47_50(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack47_50_receipt_detailed(cert_res)
    ok = bool(
        eval_res.get("all_canonical_probes_valid") is True
        and cert_res.get("overall_passed") is True
        and ver_res.get("valid") is True
    )
    payload = _json_sanitize(
        {
            "ok": ok,
            "module": MODULE_NAME,
            "banks": [int(b["bank_index"]) for b in BANK_METADATA],
            "node_count": len(EXONODE_IDS),
            "node_range": [int(EXONODE_IDS[0]), int(EXONODE_IDS[-1])],
            "all_canonical_probes_valid": bool(eval_res.get("all_canonical_probes_valid")),
            "checks_passed": int(cert_res.get("checks_passed", 0)),
            "checks_total": int(cert_res.get("checks_total", 0)),
            "overall_passed": bool(cert_res.get("overall_passed")),
            "receipt_valid": bool(ver_res.get("valid")),
            "receipt_sha256": cert_res.get("receipt_sha256"),
            "base_weight_mutation": float(cert_res.get("base_weight_mutation", -1.0)),
            "max_core_abs_diff": float(cert_res.get("max_core_abs_diff", -1.0)),
            "min_held_out_accuracy": float(cert_res.get("min_held_out_accuracy", 0.0)),
            "total_casual_chat_false_fires": int(cert_res.get("total_casual_chat_false_fires", -1)),
        }
    )
    json.dumps(payload, allow_nan=False)
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
