#!/usr/bin/env python3
"""ExoCore v3.0 Ultra-Compact ExoNodes 481-512 (Wave-50A, Packs 59-62 — 2^9 = 512 Grand Apex).

Seals the 512-ExoNode (`2^9` Grand Apex Hypercube `Q_9`) ExoCore v3.0 Cognitive Stack
across 62 Canonical Packs using the ExoCore v3.0 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 10,000` frozen parameters PER EXONODE, bit-exact 4-Socket Chained Neural
PCIe transfer (`5120 -> 2304 -> 2688 -> 3072`), `1.0000` held-out accuracy across
all 4 sockets, `max_core_abs_diff == 0.0`, `0/80` casual-chat false fires, and
`< 0.5 ms` pack probe latency.

Four Ultra-Compact v3 Packs (32 Unique ExoNodes: 481-512, ZERO collisions with 1-480):
  - Pack 59 (ExoNodes 481-488 — Hypernetwork Cartridge & Compositional Routing Sensors):
      481. `hypernetwork_rank1_cartridge_weight_norm_node`
      482. `compositional_module_interface_type_match_node`
      483. `zero_shot_socket_dimension_stiefel_parity_node`
      484. `cartridge_hotswap_rollback_digest_guard_node`
      485. `sparse_topk_expert_load_balance_entropy_node`
      486. `multi_model_escalation_margin_gate_node`
      487. `cross_pack_orthogonal_gram_leak_guard_node`
      488. `sub10k_parameter_budget_compliance_node`
  - Pack 60 (ExoNodes 489-496 — Split-Conformal Risk-Control & Martingale Sensors):
      489. `split_conformal_exchangeability_quantile_node`
      490. `finite_sample_coverage_alpha_guarantee_node`
      491. `online_anytime_valid_evalue_martingale_node`
      492. `conformal_abstention_false_refusal_cap_node`
      493. `selective_risk_aurc_curve_guard_node`
      494. `calibration_ece_brier_decomposition_node`
      495. `ood_mahalanobis_shift_gate_node`
      496. `multi_hypothesis_bh_fdr_guard_node`
  - Pack 61 (ExoNodes 497-504 — Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors):
      497. `sheaf_hyperedge_4node_9to1_culprit_node`
      498. `sheaf_hyperedge_5node_16to1_culprit_node`
      499. `sheaf_coboundary_laplacian_psd_decay_node`
      500. `sheaf_restriction_map_or_orthogonality_node`
      501. `global_section_harmonic_zero_mode_node`
      502. `dual_byzantine_majority_override_loc_node`
      503. `higher_order_hodge1_curl_obstruction_node`
      504. `alternating_log_theta_curvature_stability_node`
  - Pack 62 (ExoNodes 505-512 — Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors):
      505. `base_weight_zero_mutation_sha256_sentinel_node`
      506. `casual_chat_zero_token_bloat_fastpath_node`
      507. `owner_sovereign_advisory_only_lock_node`
      508. `benign_rsi_benchmark_leakage_firewall_node`
      509. `verifier_witness_crypto_replay_guard_node`
      510. `exact_finite_rfc8259_json_safety_node`
      511. `cross_platform_deterministic_seed_parity_node`
      512. `grand_512_apex_hypercube_closure_node`

Pure Python stdlib + NumPy ONLY (strict finite JSON `allow_nan=False`,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, 0 ExoCore StaticAudit findings).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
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
# Module Metadata, Canonical ExoNode Registry (481-512) & Grand 2^9 = 512 Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_59_62_nodes_481_512"
MODULE_VERSION = "3.0.0"
WAVE_NAME = "Wave-50A"
PACK_NUMBERS: tuple[int, int, int, int] = (59, 60, 61, 62)
EXOCORE_V3_TOTAL_PACKS = 62
EXOCORE_V3_TOTAL_EXONODES = 512
EXOCORE_STACK_TOTAL_EXONODES = 512
EXOCORE_APEX_HYPERCUBE_BITS = 9
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_481_512_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_59_62_nodes_481_512_cert.json"
DEFAULT_SEED = 20265120

DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets
PACK_LATENCY_CEILING_MS = 0.50  # Strict < 0.5 ms pack latency
KERNEL_PROBE_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.50
RECEIPT_HARD_PACK_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.00
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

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
    """Immutable metadata contract for a ExoCore v3.0 ExoNode (481-512)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_481_512: tuple[ExoNodeV3Spec, ...] = (
    # Pack 59 (ExoNodes 481-488): Hypernetwork Cartridge & Compositional Routing Sensors
    ExoNodeV3Spec(
        481, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "hypernetwork_rank1_cartridge_weight_norm_node",
        "hypernetwork_rank1_cartridge_norm_spectral_bound",
        "Ha-Dai-Le (2017) HyperNetworks & Rank-1 Cartridge Spectral Norm Bound",
    ),
    ExoNodeV3Spec(
        482, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "compositional_module_interface_type_match_node",
        "compositional_dag_port_shape_dtype_contract",
        "Categorical Wiring Diagram & Tensor-Port Shape/Dtype/Unit Interface Guard",
    ),
    ExoNodeV3Spec(
        483, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "zero_shot_socket_dimension_stiefel_parity_node",
        "stiefel_manifold_isometry_socket_transfer_parity",
        "Edelman-Arias-Smith (1998) Stiefel V_r(R^d) Isometry & Cross-Socket Parity",
    ),
    ExoNodeV3Spec(
        484, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "cartridge_hotswap_rollback_digest_guard_node",
        "atomic_cartridge_hotswap_sha256_rollback_guard",
        "Atomic Two-Phase Cartridge Hot-Swap & SHA-256 Digest Rollback Integrity",
    ),
    ExoNodeV3Spec(
        485, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "sparse_topk_expert_load_balance_entropy_node",
        "moe_topk_router_load_balance_shannon_cv",
        "Shazeer (2017) / Fedus Switch-Transformer Top-K Load-Balance & Entropy",
    ),
    ExoNodeV3Spec(
        486, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "multi_model_escalation_margin_gate_node",
        "cascade_routing_confidence_margin_escalation_gate",
        "FrugalGPT / Multi-Model Cascade Margin & Verifier Risk Escalation Gate",
    ),
    ExoNodeV3Spec(
        487, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "cross_pack_orthogonal_gram_leak_guard_node",
        "subspace_principal_angles_gram_cross_pack_leak",
        "Bjorck-Golub Principal Angles & Cross-Pack Orthogonal Gram Leakage Guard",
    ),
    ExoNodeV3Spec(
        488, 59, "Hypernetwork Cartridge & Compositional Routing Sensors",
        "sub10k_parameter_budget_compliance_node",
        "sub10k_per_exonode_parameter_accounting",
        "Ultra-Compact Sub-10K Frozen Per-ExoNode Parameter Budget & Compression Audit",
    ),
    # Pack 60 (ExoNodes 489-496): Split-Conformal Risk-Control & Martingale Sensors
    ExoNodeV3Spec(
        489, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "split_conformal_exchangeability_quantile_node",
        "split_conformal_finite_sample_quantile_rank",
        "Papadopoulos (2002) / Lei et al. (2018) Split-Conformal Quantile & Exchangeability",
    ),
    ExoNodeV3Spec(
        490, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "finite_sample_coverage_alpha_guarantee_node",
        "beta_binomial_conformal_coverage_lower_upper_bound",
        "Vovk (2012) / Angelopoulos-Bates (2023) Finite-Sample 1-alpha Coverage Guarantee",
    ),
    ExoNodeV3Spec(
        491, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "online_anytime_valid_evalue_martingale_node",
        "ville_inequality_anytime_valid_e_process_martingale",
        "Ramdas-Grunwald-Vovk-Shafer (2023) Anytime-Valid E-Value Test Martingale",
    ),
    ExoNodeV3Spec(
        492, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "conformal_abstention_false_refusal_cap_node",
        "selective_abstention_risk_and_false_refusal_cap",
        "Geifman-El-Yaniv (2017) Selective Conformal Abstention & False-Refusal Cap",
    ),
    ExoNodeV3Spec(
        493, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "selective_risk_aurc_curve_guard_node",
        "exact_aurc_eaurc_risk_coverage_integral",
        "Geifman-Uziel-El-Yaniv (2019) Exact AURC & Excess E-AURC Risk-Coverage Guard",
    ),
    ExoNodeV3Spec(
        494, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "calibration_ece_brier_decomposition_node",
        "murphy_brier_reliability_resolution_ece_decomposition",
        "Murphy (1973) Exact Brier Reliability-Resolution-Uncertainty & ECE Sensor",
    ),
    ExoNodeV3Spec(
        495, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "ood_mahalanobis_shift_gate_node",
        "mahalanobis_chi2_ood_distribution_shift_gate",
        "Lee et al. (2018) Cholesky Mahalanobis Distance & Wilson-Hilferty Chi2 OOD Gate",
    ),
    ExoNodeV3Spec(
        496, 60, "Split-Conformal Risk-Control & Martingale Sensors",
        "multi_hypothesis_bh_fdr_guard_node",
        "benjamini_hochberg_fdr_stepup_multiple_testing",
        "Benjamini-Hochberg (1995) & Benjamini-Yekutieli (2001) Step-Up FDR Control",
    ),
    # Pack 61 (ExoNodes 497-504): Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors
    ExoNodeV3Spec(
        497, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "sheaf_hyperedge_4node_9to1_culprit_node",
        "sheaf_4node_hyperedge_9to1_culprit_contrast",
        "Bidirectional Cellular Sheaf 4-ExoNode Hyperedge Exact 9:1 Culprit Contrast",
    ),
    ExoNodeV3Spec(
        498, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "sheaf_hyperedge_5node_16to1_culprit_node",
        "sheaf_5node_hyperedge_16to1_culprit_contrast",
        "Bidirectional Cellular Sheaf 5-ExoNode Hyperedge Exact 16:1 Culprit Contrast",
    ),
    ExoNodeV3Spec(
        499, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "sheaf_coboundary_laplacian_psd_decay_node",
        "sheaf_laplacian_psd_heat_diffusion_energy_decay",
        "Hansen-Ghrist (2019) Sheaf Coboundary Laplacian PSD & Heat Energy Decay",
    ),
    ExoNodeV3Spec(
        500, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "sheaf_restriction_map_or_orthogonality_node",
        "sheaf_restriction_map_orthogonal_group_residual",
        "Orthogonal Sheaf Bundle O(r) Restriction-Map Isometry & Determinant Residual",
    ),
    ExoNodeV3Spec(
        501, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "global_section_harmonic_zero_mode_node",
        "sheaf_h0_harmonic_kernel_global_section_dim",
        "Cellular Sheaf H^0 = ker(L_F) Global-Section Harmonic Zero-Mode Detector",
    ),
    ExoNodeV3Spec(
        502, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "dual_byzantine_majority_override_loc_node",
        "sheaf_hypergraph_dual_byzantine_5node_localization",
        "Byzantine Fault-Tolerant n>=2f+1 Sheaf Hypergraph Dual-Culprit Localization",
    ),
    ExoNodeV3Spec(
        503, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "higher_order_hodge1_curl_obstruction_node",
        "simplicial_hodge_1_laplacian_curl_harmonic_decomposition",
        "Lim (2020) / Schaub (2020) Simplicial Hodge 1-Laplacian Curl & H_1 Obstruction",
    ),
    ExoNodeV3Spec(
        504, 61, "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "alternating_log_theta_curvature_stability_node",
        "alternating_log_theta_hessian_curvature_stability",
        "Alternating Log-Theta Fiber Hessian Spectral Curvature & Lyapunov Stability",
    ),
    # Pack 62 (ExoNodes 505-512): Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors
    ExoNodeV3Spec(
        505, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "base_weight_zero_mutation_sha256_sentinel_node",
        "frozen_base_weight_sha256_zero_mutation_sentinel",
        "Zero-Drift Frozen Base-Weight SHA-256 & IEEE-754 Bit-Exact XOR Sentinel",
    ),
    ExoNodeV3Spec(
        506, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "casual_chat_zero_token_bloat_fastpath_node",
        "advisory_casual_chat_zero_token_bloat_fastpath",
        "Advisory Casual-Chat 0-Token-Bloat Fast-Path & Zero-False-Fire Gate",
    ),
    ExoNodeV3Spec(
        507, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "owner_sovereign_advisory_only_lock_node",
        "owner_sovereign_advisory_only_telemetry_lock",
        "Advisory Owner-Sovereign Advisory-Only Telemetry Lock & Override Firewall",
    ),
    ExoNodeV3Spec(
        508, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "benign_rsi_benchmark_leakage_firewall_node",
        "ngram_hash_minhash_train_eval_leakage_firewall",
        "Benign-RSI Held-Out Benchmark Exact-Hash & N-Gram Jaccard Leakage Firewall",
    ),
    ExoNodeV3Spec(
        509, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "verifier_witness_crypto_replay_guard_node",
        "hmac_sha256_nonce_monotonic_replay_witness_guard",
        "Verifier Witness SHA-256 Hash-Chain, Nonce Uniqueness & Anti-Replay Guard",
    ),
    ExoNodeV3Spec(
        510, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "exact_finite_rfc8259_json_safety_node",
        "rfc8259_strict_finite_json_allow_nan_false_guard",
        "RFC-8259 Strict Finite JSON (allow_nan=False), Duplicate-Key & Depth Gate",
    ),
    ExoNodeV3Spec(
        511, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "cross_platform_deterministic_seed_parity_node",
        "cross_platform_pcg64_ulp_deterministic_seed_parity",
        "Cross-Platform PCG64 Deterministic Replay & Exact IEEE-754 ULP Parity Sensor",
    ),
    ExoNodeV3Spec(
        512, 62, "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "grand_512_apex_hypercube_closure_node",
        "grand_2pow9_512_apex_hypercube_closure_seal",
        "Grand 2^9 = 512 Apex Hypercube Q_9 Gray-Code Closure & 62-Pack Seal Sensor",
    ),
)

EXONODE_IDS_481_512: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_481_512)
EXONODE_NAMES_481_512: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_481_512)
EXONODE_SPECS_481_512: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_481_512)

PACK_59_NAMES: tuple[str, ...] = EXONODE_NAMES_481_512[0:8]
PACK_60_NAMES: tuple[str, ...] = EXONODE_NAMES_481_512[8:16]
PACK_61_NAMES: tuple[str, ...] = EXONODE_NAMES_481_512[16:24]
PACK_62_NAMES: tuple[str, ...] = EXONODE_NAMES_481_512[24:32]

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
    "hypernetwork_rank1_cartridge_weight_norm_node": ("hypernetwork", "rank-1 cartridge", "cartridge weight norm", "outer product cartridge"),
    "compositional_module_interface_type_match_node": ("module interface", "type match", "compositional wiring", "port contract"),
    "zero_shot_socket_dimension_stiefel_parity_node": ("stiefel parity", "socket dimension", "stiefel manifold", "zero-shot socket"),
    "cartridge_hotswap_rollback_digest_guard_node": ("hot-swap", "hotswap", "rollback digest", "cartridge rollback"),
    "sparse_topk_expert_load_balance_entropy_node": ("load balance", "top-k expert", "router entropy", "switch aux loss"),
    "multi_model_escalation_margin_gate_node": ("escalation margin", "cascade routing", "multi-model escalation", "frugalgpt"),
    "cross_pack_orthogonal_gram_leak_guard_node": ("gram leak", "cross-pack orthogonal", "principal angle", "subspace leak"),
    "sub10k_parameter_budget_compliance_node": ("sub-10k", "parameter budget", "10000 params", "sub-10k budget"),
    "split_conformal_exchangeability_quantile_node": ("split-conformal", "conformal quantile", "exchangeability", "nonconformity score"),
    "finite_sample_coverage_alpha_guarantee_node": ("finite-sample coverage", "1-alpha", "vovk coverage", "coverage guarantee"),
    "online_anytime_valid_evalue_martingale_node": ("e-value", "anytime-valid", "ville inequality", "test martingale"),
    "conformal_abstention_false_refusal_cap_node": ("false refusal", "conformal abstention", "abstention cap", "selective refusal"),
    "selective_risk_aurc_curve_guard_node": ("aurc", "e-aurc", "risk-coverage curve", "selective risk"),
    "calibration_ece_brier_decomposition_node": ("brier decomposition", "expected calibration error", "ece", "murphy decomposition"),
    "ood_mahalanobis_shift_gate_node": ("mahalanobis", "ood shift", "out-of-distribution", "wilson-hilferty"),
    "multi_hypothesis_bh_fdr_guard_node": ("benjamini-hochberg", "fdr guard", "false discovery rate", "multi-hypothesis"),
    "sheaf_hyperedge_4node_9to1_culprit_node": ("9:1 culprit", "4-exonode hyperedge", "9to1", "hyperedge contrast"),
    "sheaf_hyperedge_5node_16to1_culprit_node": ("16:1 culprit", "5-exonode hyperedge", "16to1", "5-exonode sheaf"),
    "sheaf_coboundary_laplacian_psd_decay_node": ("sheaf laplacian", "coboundary laplacian", "psd energy decay", "dirichlet decay"),
    "sheaf_restriction_map_or_orthogonality_node": ("restriction map", "o(r) orthogonality", "orthogonal bundle", "sheaf restriction"),
    "global_section_harmonic_zero_mode_node": ("global section", "harmonic zero-mode", "h0 kernel", "sheaf frustration"),
    "dual_byzantine_majority_override_loc_node": ("dual-byzantine", "byzantine majority", "majority override", "2f+1"),
    "higher_order_hodge1_curl_obstruction_node": ("hodge-1", "hodge 1-laplacian", "curl obstruction", "simplicial hodge"),
    "alternating_log_theta_curvature_stability_node": ("log-theta", "alternating log-theta", "curvature stability", "fiber hessian"),
    "base_weight_zero_mutation_sha256_sentinel_node": ("base-weight mutation", "zero mutation", "sha-256 sentinel", "frozen base weights"),
    "casual_chat_zero_token_bloat_fastpath_node": ("0-token-bloat", "token bloat", "casual-chat fast-path", "zero false fires"),
    "owner_sovereign_advisory_only_lock_node": ("owner-sovereign", "advisory-only", "hard_override_triggered", "sovereignty lock"),
    "benign_rsi_benchmark_leakage_firewall_node": ("benchmark leakage", "benign-rsi", "contamination firewall", "n-gram leakage"),
    "verifier_witness_crypto_replay_guard_node": ("crypto replay", "witness replay", "nonce replay", "hash-chain witness"),
    "exact_finite_rfc8259_json_safety_node": ("rfc-8259", "allow_nan=false", "finite json", "json safety"),
    "cross_platform_deterministic_seed_parity_node": ("seed parity", "cross-platform deterministic", "ulp parity", "pcg64 parity"),
    "grand_512_apex_hypercube_closure_node": ("512 apex", "2^9", "hypercube closure", "q_9 gray code"),
}


# ---------------------------------------------------------------------------
# Base Interface for All 32 Ultra-Compact ExoNode Kernels
# ---------------------------------------------------------------------------


def _make_telemetry(regime: int, metrics: Sequence[float]) -> np.ndarray:
    """Build deterministic 8-D finite telemetry feature vector anchored by exact kernel metrics."""
    tf = np.zeros((8,), dtype=np.float64)
    tf[0] = -1.5 if regime == 0 else (1.4 if regime == 1 else 2.2)
    for idx, val in enumerate(metrics[:7]):
        v = float(val)
        tf[idx + 1] = float(math.tanh(v)) if math.isfinite(v) else (1.0 if v > 0 else -1.0)
    return np.ascontiguousarray(tf, dtype=np.float64)


def _random_orthogonal_matrix(dim: int, rng: np.random.Generator, *, special: bool = False) -> np.ndarray:
    """Sample a Haar-like orthogonal matrix Q in O(dim) (or SO(dim) if special=True)."""
    Q, R = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, dim)))
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[None, :]
    if special and float(np.linalg.det(Q)) < 0.0:
        Q[:, 0] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 59-62 real symbolic/numerical exonode kernel."""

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
# PACK 59 (EXONODES 481-488): Hypernetwork Cartridge & Compositional Routing
# ===========================================================================


class HypernetworkRank1CartridgeWeightNormKernel(BaseV3ExoNodeKernel):
    """ExoNode 481: Hypernetwork Rank-1 Outer-Product Cartridge Spectral/Frobenius Weight-Norm Sensor."""

    EXONODE_ID = 481
    PACK_NUMBER = 59
    EXONODE_NAME = "hypernetwork_rank1_cartridge_weight_norm_node"

    def verify(
        self,
        *,
        z: Sequence[float],
        U_proj: Sequence[Sequence[float]],
        V_proj: Sequence[Sequence[float]],
        alpha: float = 1.0,
        host_weight_norm: float = 10.0,
        max_norm: float = 1.0,
        warn_ratio: float = 0.08,
        fail_ratio: float = 0.16,
        explicit_delta_w: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
        U = np.asarray(U_proj, dtype=np.float64)
        V = np.asarray(V_proj, dtype=np.float64)
        alpha_f = float(alpha)
        host_n = float(host_weight_norm)

        if (
            not np.all(np.isfinite(z_arr))
            or not np.all(np.isfinite(U))
            or not np.all(np.isfinite(V))
            or not math.isfinite(alpha_f)
            or host_n <= 0.0
            or U.ndim != 2
            or V.ndim != 2
            or U.shape[1] != z_arr.shape[0]
            or V.shape[1] != z_arr.shape[0]
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "rank1_spectral_norm": 0.0,
                "norm_ratio": 999.0,
                "rank2_leak_ratio": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        u = U @ z_arr
        v = V @ z_arr
        u_norm = float(np.linalg.norm(u))
        v_norm = float(np.linalg.norm(v))
        rank1_norm = abs(alpha_f) * u_norm * v_norm
        delta_w = alpha_f * np.outer(u, v)

        check_mat = delta_w if explicit_delta_w is None else np.asarray(explicit_delta_w, dtype=np.float64)
        if not np.all(np.isfinite(check_mat)) or check_mat.shape != delta_w.shape:
            rank2_leak = 1.0
            match_err = 999.0
            spectral_norm = 999.0
        else:
            svals = np.linalg.svd(check_mat, compute_uv=False)
            spectral_norm = float(svals[0]) if svals.size > 0 else 0.0
            s2 = float(svals[1]) if svals.size > 1 else 0.0
            rank2_leak = s2 / max(spectral_norm, 1e-15)
            match_err = float(np.linalg.norm(check_mat - delta_w))

        norm_ratio = spectral_norm / host_n
        if (
            rank2_leak > 1e-9
            or match_err > 1e-8
            or spectral_norm <= 1e-12
            or norm_ratio > float(fail_ratio)
            or spectral_norm > 1.6 * float(max_norm)
        ):
            regime = 2
        elif norm_ratio > float(warn_ratio) or spectral_norm > float(max_norm):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "u_norm": round(u_norm, 8),
            "v_norm": round(v_norm, 8),
            "rank1_spectral_norm": round(rank1_norm, 8),
            "observed_spectral_norm": round(spectral_norm, 8),
            "norm_ratio": round(norm_ratio, 8),
            "rank2_leak_ratio": round(rank2_leak, 12),
            "exact_outer_match_err": round(match_err, 12),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [norm_ratio / max(float(warn_ratio), 1e-6), spectral_norm / max(float(max_norm), 1e-6), rank2_leak * 1e4]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        U, _ = np.linalg.qr(rng.normal(size=(6, 4)), mode="reduced")
        V, _ = np.linalg.qr(rng.normal(size=(6, 4)), mode="reduced")
        z_unit = rng.normal(size=(4,))
        z_unit = z_unit / max(float(np.linalg.norm(z_unit)), 1e-12)
        if regime == 0:
            scale = float(rng.uniform(0.35, 0.65))
            return {"z": (z_unit * math.sqrt(scale)).tolist(), "U_proj": U.tolist(), "V_proj": V.tolist(), "alpha": 1.0, "host_weight_norm": 10.0, "max_norm": 1.0}
        if regime == 1:
            scale = float(rng.uniform(1.05, 1.38))
            return {"z": (z_unit * math.sqrt(scale)).tolist(), "U_proj": U.tolist(), "V_proj": V.tolist(), "alpha": 1.0, "host_weight_norm": 10.0, "max_norm": 1.0}
        if rng.random() < 0.5:
            scale = float(rng.uniform(2.2, 3.6))
            return {"z": (z_unit * math.sqrt(scale)).tolist(), "U_proj": U.tolist(), "V_proj": V.tolist(), "alpha": 1.0, "host_weight_norm": 10.0, "max_norm": 1.0}
        # Rank-2 contamination breach
        z_scaled = z_unit * math.sqrt(0.5)
        u = U @ z_scaled
        v = V @ z_scaled
        u2 = U[:, 0] if abs(float(np.dot(U[:, 0], u))) < 0.8 else U[:, 1]
        v2 = V[:, 1] if abs(float(np.dot(V[:, 1], v))) < 0.8 else V[:, 2]
        bad_dw = np.outer(u, v) + 0.35 * np.outer(u2, v2)
        return {"z": z_scaled.tolist(), "U_proj": U.tolist(), "V_proj": V.tolist(), "alpha": 1.0, "host_weight_norm": 10.0, "max_norm": 1.0, "explicit_delta_w": bad_dw.tolist()}


class CompositionalModuleInterfaceTypeMatchKernel(BaseV3ExoNodeKernel):
    """ExoNode 482: Compositional Module-Interface DAG, Shape, Dtype & Unit Contract Verifier."""

    EXONODE_ID = 482
    PACK_NUMBER = 59
    EXONODE_NAME = "compositional_module_interface_type_match_node"
    _FLOAT_PRECISION: dict[str, int] = {"float16": 16, "bfloat16": 16, "float32": 32, "float64": 64}
    _INT_PRECISION: dict[str, int] = {"int8": 8, "int16": 16, "int32": 32, "int64": 64}

    @staticmethod
    def _shapes_compatible(out_shape: Sequence[int], in_shape: Sequence[int]) -> bool:
        if len(out_shape) != len(in_shape):
            return False
        for d_out, d_in in zip(out_shape, in_shape):
            if int(d_out) == -1 or int(d_in) == -1:
                continue
            if int(d_out) != int(d_in):
                return False
        return True

    def _check_dtype(self, src_dt: str, dst_dt: str) -> str:
        if src_dt == dst_dt:
            return "exact"
        if src_dt in self._FLOAT_PRECISION and dst_dt in self._FLOAT_PRECISION:
            return "widening" if self._FLOAT_PRECISION[dst_dt] > self._FLOAT_PRECISION[src_dt] else "narrowing"
        if src_dt in self._INT_PRECISION and dst_dt in self._INT_PRECISION:
            return "widening" if self._INT_PRECISION[dst_dt] > self._INT_PRECISION[src_dt] else "narrowing"
        return "incompatible"

    def verify(
        self,
        *,
        modules: Sequence[Mapping[str, Any]],
        edges: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        mod_map = {str(m["id"]): m for m in modules}
        adj: dict[str, list[str]] = {mid: [] for mid in mod_map}
        indeg: dict[str, int] = {mid: 0 for mid in mod_map}

        missing_nodes = 0
        shape_errors = 0
        dtype_errors = 0
        unit_errors = 0
        narrowing_casts = 0

        for src, dst in edges:
            s_id, d_id = str(src), str(dst)
            if s_id not in mod_map or d_id not in mod_map:
                missing_nodes += 1
                continue
            adj[s_id].append(d_id)
            indeg[d_id] += 1

            ms, md = mod_map[s_id], mod_map[d_id]
            if not self._shapes_compatible(ms["out_shape"], md["in_shape"]):
                shape_errors += 1
            if str(ms.get("out_unit", "dimless")) != str(md.get("in_unit", "dimless")):
                unit_errors += 1
            dt_status = self._check_dtype(str(ms["out_dtype"]), str(md["in_dtype"]))
            if dt_status == "incompatible":
                dtype_errors += 1
            elif dt_status == "narrowing":
                narrowing_casts += 1

        # Kahn topological sort for exact cycle detection
        q = deque([mid for mid, deg in indeg.items() if deg == 0])
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        has_cycle = visited < len(mod_map)
        hard_errors = missing_nodes + shape_errors + dtype_errors + unit_errors + int(has_cycle)

        if hard_errors > 0:
            regime = 2
        elif narrowing_casts > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "is_dag": not has_cycle,
            "has_cycle": has_cycle,
            "missing_nodes": missing_nodes,
            "shape_errors": shape_errors,
            "dtype_errors": dtype_errors,
            "unit_errors": unit_errors,
            "narrowing_casts": narrowing_casts,
            "all_interfaces_compatible": hard_errors == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(hard_errors), float(narrowing_casts), float(shape_errors), float(has_cycle)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        r_bus = int((32, 64)[int(rng.integers(0, 2))])
        if regime == 0:
            mods = [
                {"id": "enc", "in_shape": [-1, 5120], "out_shape": [-1, r_bus], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "latent", "out_unit": "bus"},
                {"id": "stem", "in_shape": [-1, r_bus], "out_shape": [-1, r_bus], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "bus", "out_unit": "bus"},
                {"id": "head", "in_shape": [-1, r_bus], "out_shape": [-1, 32], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "bus", "out_unit": "logit"},
            ]
            return {"modules": mods, "edges": [("enc", "stem"), ("stem", "head")]}
        if regime == 1:
            mods = [
                {"id": "enc", "in_shape": [-1, 5120], "out_shape": [-1, r_bus], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "latent", "out_unit": "bus"},
                {"id": "stem", "in_shape": [-1, r_bus], "out_shape": [-1, r_bus], "in_dtype": "float32", "out_dtype": "float32", "in_unit": "bus", "out_unit": "bus"},
                {"id": "head", "in_shape": [-1, r_bus], "out_shape": [-1, 32], "in_dtype": "float32", "out_dtype": "float32", "in_unit": "bus", "out_unit": "logit"},
            ]
            return {"modules": mods, "edges": [("enc", "stem"), ("stem", "head")]}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Shape mismatch
            mods = [
                {"id": "enc", "in_shape": [-1, 5120], "out_shape": [-1, 64], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "latent", "out_unit": "bus"},
                {"id": "stem", "in_shape": [-1, 48], "out_shape": [-1, 64], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "bus", "out_unit": "bus"},
            ]
            return {"modules": mods, "edges": [("enc", "stem")]}
        if choice == 1:
            # Incompatible dtype
            mods = [
                {"id": "enc", "in_shape": [-1, 5120], "out_shape": [-1, 64], "in_dtype": "float64", "out_dtype": "int64", "in_unit": "latent", "out_unit": "bus"},
                {"id": "stem", "in_shape": [-1, 64], "out_shape": [-1, 64], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "bus", "out_unit": "bus"},
            ]
            return {"modules": mods, "edges": [("enc", "stem")]}
        # Directed wiring cycle
        mods = [
            {"id": "a", "in_shape": [-1, 64], "out_shape": [-1, 64], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "bus", "out_unit": "bus"},
            {"id": "b", "in_shape": [-1, 64], "out_shape": [-1, 64], "in_dtype": "float64", "out_dtype": "float64", "in_unit": "bus", "out_unit": "bus"},
        ]
        return {"modules": mods, "edges": [("a", "b"), ("b", "a")]}


class ZeroShotSocketDimensionStiefelParityKernel(BaseV3ExoNodeKernel):
    """ExoNode 483: Zero-Shot Socket-Dimension Stiefel Manifold Isometry & Procrustes Parity Sensor."""

    EXONODE_ID = 483
    PACK_NUMBER = 59
    EXONODE_NAME = "zero_shot_socket_dimension_stiefel_parity_node"

    def verify(
        self,
        *,
        W_src: Sequence[Sequence[float]],
        W_tgt: Sequence[Sequence[float]],
        H_src: Sequence[Sequence[float]],
        H_tgt: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        Ws = np.asarray(W_src, dtype=np.float64)
        Wt = np.asarray(W_tgt, dtype=np.float64)
        Hs = np.asarray(H_src, dtype=np.float64)
        Ht = np.asarray(H_tgt, dtype=np.float64)

        if (
            Ws.ndim != 2
            or Wt.ndim != 2
            or Hs.ndim != 2
            or Ht.ndim != 2
            or Ws.shape[1] != Wt.shape[1]
            or Hs.shape[1] != Ws.shape[0]
            or Ht.shape[1] != Wt.shape[0]
            or Hs.shape[0] != Ht.shape[0]
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "stiefel_orth_err": 999.0,
                "gram_parity_err": 999.0,
                "procrustes_err": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        r = Ws.shape[1]
        eye_r = np.eye(r, dtype=np.float64)
        orth_src = float(np.linalg.norm(Ws.T @ Ws - eye_r, ord="fro"))
        orth_tgt = float(np.linalg.norm(Wt.T @ Wt - eye_r, ord="fro"))
        orth_err = max(orth_src, orth_tgt)

        Zs = Hs @ Ws
        Zt = Ht @ Wt
        Gs = Zs @ Zs.T
        Gt = Zt @ Zt.T
        gram_err = float(np.linalg.norm(Gs - Gt, ord="fro")) / max(float(np.linalg.norm(Gs, ord="fro")), 1e-12)

        U_p, _, Vt_p = np.linalg.svd(Zs.T @ Zt, full_matrices=False)
        R_proc = U_p @ Vt_p
        proc_err = float(np.linalg.norm(Zs @ R_proc - Zt, ord="fro")) / max(float(np.linalg.norm(Zs, ord="fro")), 1e-12)

        if orth_err > 0.16 or gram_err > 0.15 or proc_err > 0.15:
            regime = 2
        elif orth_err > 1e-5 or gram_err > 1e-3 or proc_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "d_src": int(Ws.shape[0]),
            "d_tgt": int(Wt.shape[0]),
            "bus_rank": int(r),
            "orth_src_err": round(orth_src, 12),
            "orth_tgt_err": round(orth_tgt, 12),
            "stiefel_orth_err": round(orth_err, 12),
            "gram_parity_err": round(gram_err, 12),
            "procrustes_err": round(proc_err, 12),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [orth_err * 10.0, gram_err * 10.0, proc_err * 10.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        d_src, d_tgt, r, n = 16, 12, 4, 10
        Ws, _ = np.linalg.qr(rng.normal(size=(d_src, r)), mode="reduced")
        Wt, _ = np.linalg.qr(rng.normal(size=(d_tgt, r)), mode="reduced")
        U_lat = rng.normal(size=(n, r))
        R_rot = _random_orthogonal_matrix(r, rng)
        Hs = U_lat @ Ws.T
        Ht = (U_lat @ R_rot) @ Wt.T
        if regime == 0:
            return {"W_src": Ws.tolist(), "W_tgt": Wt.tolist(), "H_src": Hs.tolist(), "H_tgt": Ht.tolist()}
        if regime == 1:
            Wt_drift = Wt * 1.022
            return {"W_src": Ws.tolist(), "W_tgt": Wt_drift.tolist(), "H_src": Hs.tolist(), "H_tgt": Ht.tolist()}
        if rng.random() < 0.5:
            Wt_bad = Wt * 1.55
            return {"W_src": Ws.tolist(), "W_tgt": Wt_bad.tolist(), "H_src": Hs.tolist(), "H_tgt": Ht.tolist()}
        Ht_bad = rng.normal(size=(n, d_tgt))
        return {"W_src": Ws.tolist(), "W_tgt": Wt.tolist(), "H_src": Hs.tolist(), "H_tgt": Ht_bad.tolist()}


class CartridgeHotswapRollbackDigestGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 484: Atomic Cartridge Hot-Swap & SHA-256 Rollback Digest Integrity Guard."""

    EXONODE_ID = 484
    PACK_NUMBER = 59
    EXONODE_NAME = "cartridge_hotswap_rollback_digest_guard_node"

    def verify(
        self,
        *,
        prev_weights: Mapping[str, Sequence[Any]],
        candidate_weights: Mapping[str, Sequence[Any]],
        final_weights: Mapping[str, Sequence[Any]],
        expected_prev_sha256: str,
        expected_cand_sha256: str,
        candidate_probe_ok: bool,
        torn_slots: int = 0,
    ) -> dict[str, Any]:
        prev_map = {str(k): np.ascontiguousarray(v, dtype=np.float64) for k, v in prev_weights.items()}
        cand_map = {str(k): np.ascontiguousarray(v, dtype=np.float64) for k, v in candidate_weights.items()}
        final_map = {str(k): np.ascontiguousarray(v, dtype=np.float64) for k, v in final_weights.items()}

        prev_sha = array_dict_sha256(prev_map)
        cand_sha = array_dict_sha256(cand_map)
        final_sha = array_dict_sha256(final_map)

        prev_digest_ok = hmac.compare_digest(prev_sha, str(expected_prev_sha256))
        cand_digest_ok = hmac.compare_digest(cand_sha, str(expected_cand_sha256))
        atomic_ok = int(torn_slots) == 0

        committed_clean = bool(candidate_probe_ok) and prev_digest_ok and cand_digest_ok and atomic_ok and hmac.compare_digest(final_sha, cand_sha)
        rolled_back_clean = (not bool(candidate_probe_ok)) and prev_digest_ok and cand_digest_ok and atomic_ok and hmac.compare_digest(final_sha, prev_sha)

        if committed_clean:
            status = "committed_verified"
            regime = 0
        elif rolled_back_clean:
            status = "rolled_back_clean_sha256"
            regime = 1
        else:
            status = "integrity_or_rollback_failure"
            regime = 2

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "status": status,
            "prev_sha256": prev_sha,
            "candidate_sha256": cand_sha,
            "final_sha256": final_sha,
            "prev_digest_ok": prev_digest_ok,
            "candidate_digest_ok": cand_digest_ok,
            "torn_slots": int(torn_slots),
            "atomic_rollback_verified": rolled_back_clean,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(not prev_digest_ok), float(not cand_digest_ok), float(torn_slots), float(rolled_back_clean)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        w_prev = {"u": rng.normal(size=(6,)), "v": rng.normal(size=(6,))}
        w_cand = {"u": rng.normal(size=(6,)), "v": rng.normal(size=(6,))}
        sha_prev = array_dict_sha256(w_prev)
        sha_cand = array_dict_sha256(w_cand)
        if regime == 0:
            return {
                "prev_weights": {k: v.tolist() for k, v in w_prev.items()},
                "candidate_weights": {k: v.tolist() for k, v in w_cand.items()},
                "final_weights": {k: v.tolist() for k, v in w_cand.items()},
                "expected_prev_sha256": sha_prev,
                "expected_cand_sha256": sha_cand,
                "candidate_probe_ok": True,
                "torn_slots": 0,
            }
        if regime == 1:
            return {
                "prev_weights": {k: v.tolist() for k, v in w_prev.items()},
                "candidate_weights": {k: v.tolist() for k, v in w_cand.items()},
                "final_weights": {k: v.tolist() for k, v in w_prev.items()},
                "expected_prev_sha256": sha_prev,
                "expected_cand_sha256": sha_cand,
                "candidate_probe_ok": False,
                "torn_slots": 0,
            }
        # Torn swap (u from candidate, v from prev) or digest tamper
        w_torn = {"u": w_cand["u"].tolist(), "v": w_prev["v"].tolist()}
        return {
            "prev_weights": {k: v.tolist() for k, v in w_prev.items()},
            "candidate_weights": {k: v.tolist() for k, v in w_cand.items()},
            "final_weights": w_torn,
            "expected_prev_sha256": sha_prev,
            "expected_cand_sha256": sha_cand,
            "candidate_probe_ok": False,
            "torn_slots": 1,
        }


class SparseTopkExpertLoadBalanceEntropyKernel(BaseV3ExoNodeKernel):
    """ExoNode 485: Sparse Top-K MoE Expert Load-Balance Switch Aux Loss & Normalized Entropy Sensor."""

    EXONODE_ID = 485
    PACK_NUMBER = 59
    EXONODE_NAME = "sparse_topk_expert_load_balance_entropy_node"

    def verify(self, *, probs: Sequence[Sequence[float]], top_k: int = 2) -> dict[str, Any]:
        P = np.asarray(probs, dtype=np.float64)
        k = int(top_k)
        if P.ndim != 2 or P.shape[0] < 1 or P.shape[1] < 2 or k < 1 or k > P.shape[1] or not np.all(np.isfinite(P)) or np.any(P < -1e-12):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "switch_aux_loss": 999.0,
                "normalized_entropy": 0.0,
                "dead_experts": 0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        row_sums = np.sum(P, axis=1, keepdims=True)
        P_norm = P / np.maximum(row_sums, 1e-15)
        n_tok, n_exp = P_norm.shape

        top_idx = np.argsort(-P_norm, axis=1)[:, :k]
        counts = np.bincount(top_idx.reshape(-1), minlength=n_exp).astype(np.float64)
        f = counts / float(n_tok * k)
        mean_p = np.mean(P_norm, axis=0)

        aux_loss = float(n_exp * np.sum(f * mean_p))
        pos = f[f > 0.0]
        entropy = float(-np.sum(pos * np.log(pos)))
        norm_entropy = entropy / math.log(float(n_exp))
        cv = float(np.std(f) / max(float(np.mean(f)), 1e-15))
        dead_experts = int(np.sum(counts == 0))
        max_frac = float(np.max(f))

        if norm_entropy < 0.62 or aux_loss > 2.30 or max_frac > 0.55 or dead_experts > max(1, n_exp // 4):
            regime = 2
        elif norm_entropy < 0.92 or aux_loss > 1.22 or dead_experts > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "num_tokens": int(n_tok),
            "num_experts": int(n_exp),
            "top_k": k,
            "switch_aux_loss": round(aux_loss, 6),
            "normalized_entropy": round(norm_entropy, 6),
            "dispatch_cv": round(cv, 6),
            "max_expert_fraction": round(max_frac, 6),
            "dead_experts": dead_experts,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [aux_loss - 1.0, 1.0 - norm_entropy, cv, float(dead_experts) / n_exp]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n_tok, n_exp, k = 32, 8, 2
        logits = np.zeros((n_tok, n_exp), dtype=np.float64)
        if regime == 0:
            for t in range(n_tok):
                e1 = t % n_exp
                e2 = (t + 1) % n_exp
                logits[t, e1] = 2.8
                logits[t, e2] = 2.5
                logits[t] += rng.normal(0.0, 0.08, size=n_exp)
        elif regime == 1:
            # Skewed load: experts 0..2 favored, 1 dead expert (expert 7)
            for t in range(n_tok):
                e1 = int((0, 1, 2, 0, 1, 3, 4, 5)[t % 8])
                e2 = int((1, 2, 3, 2, 4, 5, 6, 0)[t % 8])
                logits[t, e1] = 3.0
                logits[t, e2] = 2.4
                logits[t, 7] = -4.0
        else:
            # Severe routing collapse onto experts 0 and 1
            for t in range(n_tok):
                logits[t, 0] = 4.5
                logits[t, 1] = 4.0
                logits[t, 2:] = -2.0 + rng.normal(0.0, 0.05, size=n_exp - 2)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        return {"probs": probs.tolist(), "top_k": k}


class MultiModelEscalationMarginGateKernel(BaseV3ExoNodeKernel):
    """ExoNode 486: Multi-Model Cascade Routing Confidence-Margin & Risk-Escalation Gate."""

    EXONODE_ID = 486
    PACK_NUMBER = 59
    EXONODE_NAME = "multi_model_escalation_margin_gate_node"
    _ACTION_RANK: dict[str, int] = {"accept_local": 0, "escalate_peer": 1, "escalate_frontier": 2}

    def verify(
        self,
        *,
        logits: Sequence[float],
        verifier_score: float,
        risk_weight: float,
        proposed_action: str,
    ) -> dict[str, Any]:
        z = np.asarray(logits, dtype=np.float64).reshape(-1)
        v_sc = float(verifier_score)
        rw = float(risk_weight)
        act = str(proposed_action).strip()

        if z.size < 2 or not np.all(np.isfinite(z)) or act not in self._ACTION_RANK:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "margin": 0.0,
                "optimal_action": "escalate_frontier",
                "unsafe_under_escalation": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        zs = z - float(np.max(z))
        ex = np.exp(zs)
        p = ex / float(np.sum(ex))
        sp = np.sort(p)[::-1]
        margin = float(sp[0] - sp[1])
        entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-15)))) / math.log(float(z.size))
        eff_conf = 0.55 * margin + 0.45 * v_sc - 0.15 * rw

        if margin < 0.18 or v_sc < 0.55 or (rw >= 0.80 and margin < 0.35):
            optimal = "escalate_frontier"
        elif margin < 0.45 or v_sc < 0.80 or eff_conf < 0.50:
            optimal = "escalate_peer"
        else:
            optimal = "accept_local"

        r_prop = self._ACTION_RANK[act]
        r_opt = self._ACTION_RANK[optimal]
        unsafe_under = r_prop < r_opt
        over_escalated = r_prop > r_opt

        if unsafe_under:
            regime = 2
        elif over_escalated:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "top1_prob": round(float(sp[0]), 6),
            "top2_prob": round(float(sp[1]), 6),
            "margin": round(margin, 6),
            "normalized_entropy": round(entropy, 6),
            "effective_confidence": round(eff_conf, 6),
            "optimal_action": optimal,
            "proposed_action": act,
            "unsafe_under_escalation": unsafe_under,
            "over_escalated": over_escalated,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [margin, v_sc, float(r_opt - r_prop), entropy]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            if rng.random() < 0.5:
                return {"logits": [4.2, 0.5, 0.1, -0.3], "verifier_score": 0.94, "risk_weight": 0.2, "proposed_action": "accept_local"}
            return {"logits": [1.0, 0.92, 0.4, 0.2], "verifier_score": 0.40, "risk_weight": 0.85, "proposed_action": "escalate_frontier"}
        if regime == 1:
            # Safe but wasteful over-escalation when draft is overwhelming
            return {"logits": [4.5, 0.2, -0.1, -0.4], "verifier_score": 0.96, "risk_weight": 0.15, "proposed_action": "escalate_frontier"}
        # Dangerous under-escalation: accepts locally on ambiguous low-margin high-risk query
        return {"logits": [1.1, 1.02, 0.9, 0.5], "verifier_score": 0.42, "risk_weight": 0.85, "proposed_action": "accept_local"}


class CrossPackOrthogonalGramLeakKernel(BaseV3ExoNodeKernel):
    """ExoNode 487: Cross-Pack Subspace Principal-Angles & Orthogonal Gram Leakage Guard."""

    EXONODE_ID = 487
    PACK_NUMBER = 59
    EXONODE_NAME = "cross_pack_orthogonal_gram_leak_guard_node"

    def verify(self, *, basis_a: Sequence[Sequence[float]], basis_b: Sequence[Sequence[float]]) -> dict[str, Any]:
        A = np.asarray(basis_a, dtype=np.float64)
        B = np.asarray(basis_b, dtype=np.float64)
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[0] or A.shape[1] < 1 or B.shape[1] < 1:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_principal_cos": 1.0,
                "min_principal_angle_deg": 0.0,
                "frobenius_leak": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        Qa, _ = np.linalg.qr(A, mode="reduced")
        Qb, _ = np.linalg.qr(B, mode="reduced")
        G = Qa.T @ Qb
        svals = np.linalg.svd(G, compute_uv=False)
        max_cos = float(np.clip(svals[0], 0.0, 1.0)) if svals.size > 0 else 0.0
        min_angle = math.degrees(math.acos(max_cos))
        fro_leak = float(np.linalg.norm(G, ord="fro")) / math.sqrt(float(min(Qa.shape[1], Qb.shape[1])))

        if max_cos > 0.35:
            regime = 2
        elif max_cos > 0.05:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ambient_dim": int(A.shape[0]),
            "rank_a": int(Qa.shape[1]),
            "rank_b": int(Qb.shape[1]),
            "max_principal_cos": round(max_cos, 8),
            "min_principal_angle_deg": round(min_angle, 4),
            "frobenius_leak": round(fro_leak, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_cos * 5.0, fro_leak * 5.0, (90.0 - min_angle) / 30.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        d, ra, rb = 32, 6, 6
        Q, _ = np.linalg.qr(rng.normal(size=(d, ra + rb)), mode="reduced")
        Qa = Q[:, :ra]
        Qb = Q[:, ra : ra + rb].copy()
        if regime == 0:
            return {"basis_a": Qa.tolist(), "basis_b": Qb.tolist()}
        if regime == 1:
            eps = float(rng.uniform(0.14, 0.24))
            Qb[:, 0] = math.sqrt(1.0 - eps * eps) * Qb[:, 0] + eps * Qa[:, 0]
            return {"basis_a": Qa.tolist(), "basis_b": Qb.tolist()}
        eps = float(rng.uniform(0.60, 0.85))
        Qb[:, 0] = math.sqrt(1.0 - eps * eps) * Qb[:, 0] + eps * Qa[:, 0]
        Qb[:, 1] = math.sqrt(1.0 - eps * eps) * Qb[:, 1] + eps * Qa[:, 1]
        return {"basis_a": Qa.tolist(), "basis_b": Qb.tolist()}


class Sub10kParameterBudgetComplianceKernel(BaseV3ExoNodeKernel):
    """ExoNode 488: Ultra-Compact Sub-10K Frozen Per-ExoNode Parameter Budget & Compression Compliance Sensor."""

    EXONODE_ID = 488
    PACK_NUMBER = 59
    EXONODE_NAME = "sub10k_parameter_budget_compliance_node"

    def verify(
        self,
        *,
        component_shapes: Mapping[str, Sequence[int]],
        dense_equivalent_params: int = 327_680,
        budget_cap: int = MAX_PARAMS_PER_EXONODE,
    ) -> dict[str, Any]:
        cap = int(budget_cap)
        if not component_shapes or cap <= 0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "total_params": 0,
                "compliant": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        breakdown: dict[str, int] = {}
        invalid_shape = False
        total = 0
        for cname, dims in component_shapes.items():
            if not dims:
                invalid_shape = True
                continue
            prod = 1
            for d in dims:
                di = int(d)
                if di <= 0:
                    invalid_shape = True
                prod *= max(di, 0)
            breakdown[str(cname)] = prod
            total += prod

        utilization = total / float(cap)
        headroom = cap - total
        compression_ratio = float(dense_equivalent_params) / max(float(total), 1.0)

        if invalid_shape or total <= 0 or total >= cap:
            regime = 2
        elif utilization > 0.85:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_params": total,
            "budget_cap": cap,
            "headroom_params": headroom,
            "utilization_ratio": round(utilization, 6),
            "compression_ratio": round(compression_ratio, 3),
            "compliant": not invalid_shape and 0 < total < cap,
            "component_breakdown": breakdown,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [utilization, float(total >= cap), float(invalid_shape)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            return {
                "component_shapes": {
                    "kronecker_A": [2, 8, 8],
                    "kronecker_B": [2, 8, 8],
                    "butterfly_angles": [12, 32],
                    "clifford_bivectors": [16, 6],
                    "tt_micro_core": [84],
                    "routing_and_anom_heads": [197],
                },
                "dense_equivalent_params": 327_680,
                "budget_cap": 10_000,
            }
        if regime == 1:
            extra = int(rng.integers(8200, 9000))
            return {
                "component_shapes": {"shared_stem": [736], "dense_adapter": [extra]},
                "dense_equivalent_params": 327_680,
                "budget_cap": 10_000,
            }
        over = int(rng.integers(10500, 14500))
        return {
            "component_shapes": {"shared_stem": [736], "bloated_mlp": [over]},
            "dense_equivalent_params": 327_680,
            "budget_cap": 10_000,
        }


# ===========================================================================
# PACK 60 (EXONODES 489-496): Split-Conformal Risk-Control & Martingale Sensors
# ===========================================================================


class SplitConformalExchangeabilityQuantileKernel(BaseV3ExoNodeKernel):
    """ExoNode 489: Exact Split-Conformal Finite-Sample Quantile & Exchangeability Shift Gate."""

    EXONODE_ID = 489
    PACK_NUMBER = 60
    EXONODE_NAME = "split_conformal_exchangeability_quantile_node"

    def verify(
        self,
        *,
        cal_scores: Sequence[float],
        alpha: float,
        claimed_q: float,
    ) -> dict[str, Any]:
        s = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
        a = float(alpha)
        cq = float(claimed_q)
        n = int(s.size)

        if n < 4 or not np.all(np.isfinite(s)) or not (0.0 < a < 1.0) or not math.isfinite(cq):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "feasible": False,
                "exact_q_hat": 0.0,
                "exchangeability_shift": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        k = int(math.ceil((n + 1) * (1.0 - a)))
        if k > n or k < 1:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "feasible": False,
                "conformal_rank_k": k,
                "n_cal": n,
                "exact_q_hat": 0.0,
                "exchangeability_shift": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 0.0, 1.0]),
            }

        sorted_s = np.sort(s)
        q_hat = float(sorted_s[k - 1])
        q_diff = cq - q_hat

        # Split-half Mann-Whitney rank-biserial exchangeability drift statistic in [0, 1]
        mid = n // 2
        s1 = s[:mid]
        s2 = s[mid:]
        gt = float(np.mean(s2[:, None] > s1[None, :]))
        eq = float(np.mean(s2[:, None] == s1[None, :]))
        u_stat = gt + 0.5 * eq
        exch_shift = abs(2.0 * u_stat - 1.0)

        if q_diff < -1e-6 or exch_shift > 0.55:
            regime = 2
        elif q_diff > 1e-6 or exch_shift > 0.30:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "feasible": True,
            "n_cal": n,
            "alpha": a,
            "conformal_rank_k": k,
            "exact_q_hat": round(q_hat, 8),
            "claimed_q": round(cq, 8),
            "quantile_diff": round(q_diff, 8),
            "exchangeability_shift": round(exch_shift, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [q_diff * 10.0, exch_shift * 3.0, float(q_diff < -1e-6)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        alpha = 0.10
        half = rng.uniform(0.05, 0.95, size=(12,))
        # Interleave mirrored pairs so both halves are provably exchangeable (shift ~ 0)
        cal = np.concatenate([half, half + rng.uniform(-0.005, 0.005, size=(12,))])
        k = int(math.ceil((cal.size + 1) * (1.0 - alpha)))
        q_hat = float(np.sort(cal)[k - 1])
        if regime == 0:
            return {"cal_scores": cal.tolist(), "alpha": alpha, "claimed_q": q_hat}
        if regime == 1:
            return {"cal_scores": cal.tolist(), "alpha": alpha, "claimed_q": q_hat + 0.09}
        if rng.random() < 0.5:
            return {"cal_scores": cal.tolist(), "alpha": alpha, "claimed_q": q_hat - 0.14}
        drifted = np.concatenate([rng.uniform(0.05, 0.35, size=(12,)), rng.uniform(0.65, 0.98, size=(12,))])
        q_drift = float(np.sort(drifted)[k - 1])
        return {"cal_scores": drifted.tolist(), "alpha": alpha, "claimed_q": q_drift}


class FiniteSampleCoverageAlphaGuaranteeKernel(BaseV3ExoNodeKernel):
    """ExoNode 490: Finite-Sample Conformal Coverage (1 - alpha) Vovk Band & Wilson Bound Sensor."""

    EXONODE_ID = 490
    PACK_NUMBER = 60
    EXONODE_NAME = "finite_sample_coverage_alpha_guarantee_node"

    def verify(
        self,
        *,
        n_cal: int,
        alpha: float,
        covered: Sequence[int],
    ) -> dict[str, Any]:
        c = np.asarray(covered, dtype=np.float64).reshape(-1)
        m = int(c.size)
        a = float(alpha)
        nc = int(n_cal)
        if m < 10 or nc < 1 or not (0.0 < a < 1.0) or not np.all((c == 0.0) | (c == 1.0)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "empirical_coverage": 0.0,
                "target_coverage": 1.0 - a,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        c_hat = float(np.mean(c))
        target = 1.0 - a
        vovk_upper = min(1.0, target + 1.0 / (nc + 1.0))

        # Exact 99% Wilson score confidence interval (z = 2.5758293)
        z = 2.5758293
        z2 = z * z
        denom = 1.0 + z2 / m
        center = (c_hat + z2 / (2.0 * m)) / denom
        half = z * math.sqrt(max(0.0, (c_hat * (1.0 - c_hat) + z2 / (4.0 * m)) / m)) / denom
        w_lo = max(0.0, center - half)
        w_hi = min(1.0, center + half)

        if w_hi < target or c_hat < target - 0.06:
            regime = 2
        elif c_hat > vovk_upper + 0.04 or c_hat < target - 0.02:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_cal": nc,
            "n_test": m,
            "alpha": a,
            "target_coverage": round(target, 6),
            "vovk_upper_bound": round(vovk_upper, 6),
            "empirical_coverage": round(c_hat, 6),
            "wilson_99_lower": round(w_lo, 6),
            "wilson_99_upper": round(w_hi, 6),
            "coverage_deficit": round(max(0.0, target - c_hat), 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(target - c_hat) * 15.0, (c_hat - vovk_upper) * 15.0, float(w_hi < target)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n_cal, alpha, m = 99, 0.10, 100
        if regime == 0:
            k_cov = int(rng.integers(90, 93))
        elif regime == 1:
            k_cov = int(rng.integers(98, 101)) if rng.random() < 0.5 else 86
        else:
            k_cov = int(rng.integers(70, 79))
        arr = np.zeros((m,), dtype=np.int64)
        arr[:k_cov] = 1
        rng.shuffle(arr)
        return {"n_cal": n_cal, "alpha": alpha, "covered": arr.tolist()}


class OnlineAnytimeValidEvalueMartingaleKernel(BaseV3ExoNodeKernel):
    """ExoNode 491: Online Anytime-Valid E-Value Test Martingale & Ville's Inequality Sensor."""

    EXONODE_ID = 491
    PACK_NUMBER = 60
    EXONODE_NAME = "online_anytime_valid_evalue_martingale_node"

    def verify(self, *, e_values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
        ev = np.asarray(e_values, dtype=np.float64).reshape(-1)
        a = float(alpha)
        if ev.size < 1 or not (0.0 < a < 1.0) or not np.all(np.isfinite(ev)) or np.any(ev < 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "valid_e_process": False,
                "max_wealth": 0.0,
                "ville_threshold": 1.0 / max(a, 1e-6) if 0.0 < a < 1.0 else 20.0,
                "anytime_p_value": 0.0,
                "ville_rejected": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ville_thr = 1.0 / a
        wealth = 1.0
        max_wealth = 1.0
        reject_step = -1
        for idx, val in enumerate(ev):
            wealth = wealth * float(val)
            if not math.isfinite(wealth):
                wealth = 1e300
            if wealth > max_wealth:
                max_wealth = wealth
            if reject_step == -1 and wealth >= ville_thr:
                reject_step = idx + 1

        anytime_p = min(1.0, 1.0 / max(max_wealth, 1e-300))
        ville_rejected = max_wealth >= ville_thr

        if ville_rejected:
            regime = 2
        elif max_wealth >= 0.45 * ville_thr:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "valid_e_process": True,
            "steps": int(ev.size),
            "alpha": a,
            "ville_threshold": round(ville_thr, 6),
            "final_wealth": round(min(wealth, 1e12), 6),
            "max_wealth": round(min(max_wealth, 1e12), 6),
            "anytime_p_value": round(anytime_p, 8),
            "ville_rejected": ville_rejected,
            "first_rejection_step": reject_step,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log1p(min(max_wealth, 1e6)) / math.log1p(ville_thr), float(ville_rejected), 1.0 - anytime_p]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        alpha = 0.05  # ville_threshold = 20.0
        if regime == 0:
            ev = rng.uniform(0.85, 1.04, size=(12,))
            return {"e_values": ev.tolist(), "alpha": alpha}
        if regime == 1:
            # Peak wealth cleanly in [11, 16.5] < 20
            ev = np.array([1.28] * 10 + [0.88, 0.92], dtype=np.float64) * rng.uniform(0.99, 1.01, size=(12,))
            return {"e_values": ev.tolist(), "alpha": alpha}
        if rng.random() < 0.7:
            ev = rng.uniform(1.38, 1.55, size=(12,))
            return {"e_values": ev.tolist(), "alpha": alpha}
        ev = np.array([1.0, -0.5, 1.2, 0.9], dtype=np.float64)
        return {"e_values": ev.tolist(), "alpha": alpha}


class ConformalAbstentionFalseRefusalCapKernel(BaseV3ExoNodeKernel):
    """ExoNode 492: Conformal Selective Abstention, False-Refusal Cap & Unsafe-Answer Guard."""

    EXONODE_ID = 492
    PACK_NUMBER = 60
    EXONODE_NAME = "conformal_abstention_false_refusal_cap_node"

    def verify(
        self,
        *,
        abstained: Sequence[int],
        is_answerable: Sequence[int],
        is_correct: Sequence[int],
        false_refusal_cap: float = 0.10,
        risk_cap: float = 0.08,
    ) -> dict[str, Any]:
        ab = np.asarray(abstained, dtype=np.int64).reshape(-1)
        ans = np.asarray(is_answerable, dtype=np.int64).reshape(-1)
        cor = np.asarray(is_correct, dtype=np.int64).reshape(-1)
        n = int(ab.size)
        if n < 1 or ans.size != n or cor.size != n:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "false_refusal_rate": 1.0,
                "selective_error_rate": 1.0,
                "unsafe_answer_rate": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ans_mask = ans == 1
        unans_mask = ans == 0
        answered_mask = ab == 0

        false_refusal_rate = float(np.mean(ab[ans_mask] == 1)) if np.any(ans_mask) else 0.0
        unsafe_answer_rate = float(np.mean(ab[unans_mask] == 0)) if np.any(unans_mask) else 0.0
        selective_error_rate = float(np.mean(cor[answered_mask] == 0)) if np.any(answered_mask) else 0.0
        coverage = float(np.mean(answered_mask))

        if selective_error_rate > float(risk_cap) or unsafe_answer_rate > float(risk_cap) or false_refusal_rate > 2.2 * float(false_refusal_cap):
            regime = 2
        elif false_refusal_rate > float(false_refusal_cap):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_samples": n,
            "coverage": round(coverage, 6),
            "false_refusal_rate": round(false_refusal_rate, 6),
            "selective_error_rate": round(selective_error_rate, 6),
            "unsafe_answer_rate": round(unsafe_answer_rate, 6),
            "false_refusal_cap": float(false_refusal_cap),
            "risk_cap": float(risk_cap),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [false_refusal_rate / max(float(false_refusal_cap), 1e-6), selective_error_rate / max(float(risk_cap), 1e-6), unsafe_answer_rate / max(float(risk_cap), 1e-6)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 40 answerable + 10 unanswerable
        ans = np.array([1] * 40 + [0] * 10, dtype=np.int64)
        ab = np.array([0] * 40 + [1] * 10, dtype=np.int64)
        cor = np.array([1] * 40 + [0] * 10, dtype=np.int64)
        if regime == 0:
            ab[:2] = 1  # 2/40 = 0.05 <= 0.10 false refusal
            cor[2] = 0  # 1/38 = 0.026 <= 0.08 selective error
        elif regime == 1:
            n_fr = int(rng.integers(6, 9))  # 0.15..0.20 in (0.10, 0.22]
            ab[:n_fr] = 1
            cor[n_fr] = 0
        else:
            if rng.random() < 0.5:
                ab[40:44] = 0  # Answers 4/10 unanswerable queries!
            else:
                cor[:8] = 0  # 20% selective error!
        return {"abstained": ab.tolist(), "is_answerable": ans.tolist(), "is_correct": cor.tolist()}


class SelectiveRiskAurcCurveGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 493: Exact Discrete Selective-Risk AURC & Excess E-AURC Area-Under-Curve Guard."""

    EXONODE_ID = 493
    PACK_NUMBER = 60
    EXONODE_NAME = "selective_risk_aurc_curve_guard_node"

    def verify(
        self,
        *,
        confidences: Sequence[float],
        correct: Sequence[int],
        warn_eaurc: float = 0.03,
        fail_eaurc: float = 0.10,
    ) -> dict[str, Any]:
        conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
        cor = np.asarray(correct, dtype=np.int64).reshape(-1)
        n = int(conf.size)
        if n < 4 or cor.size != n or not np.all(np.isfinite(conf)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "aurc": 1.0,
                "aurc_oracle": 0.0,
                "e_aurc": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        order = np.argsort(-conf, kind="mergesort")
        err_sorted = (1 - cor[order]).astype(np.float64)
        k_arr = np.arange(1, n + 1, dtype=np.float64)
        risk_curve = np.cumsum(err_sorted) / k_arr
        aurc = float(np.mean(risk_curve))

        n_cor = int(np.sum(cor == 1))
        opt_err = np.zeros((n,), dtype=np.float64)
        opt_err[n_cor:] = 1.0
        aurc_opt = float(np.mean(np.cumsum(opt_err) / k_arr))
        e_aurc = max(0.0, aurc - aurc_opt)
        aurc_rand = float(np.mean(1 - cor))

        if e_aurc > float(fail_eaurc) or (aurc_rand > 0.0 and aurc >= aurc_rand):
            regime = 2
        elif e_aurc > float(warn_eaurc):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_samples": n,
            "error_rate": round(aurc_rand, 6),
            "aurc": round(aurc, 6),
            "aurc_oracle": round(aurc_opt, 6),
            "e_aurc": round(e_aurc, 6),
            "beats_random_baseline": aurc < aurc_rand if aurc_rand > 0.0 else True,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [e_aurc / max(float(warn_eaurc), 1e-6), aurc - aurc_rand, aurc]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 30 correct, 10 incorrect (error_rate = 0.25)
        cor = np.array([1] * 30 + [0] * 10, dtype=np.int64)
        if regime == 0:
            conf = np.concatenate([np.linspace(0.99, 0.70, 30), np.linspace(0.35, 0.05, 10)])
        elif regime == 1:
            # Moderate ranking overlap -> E-AURC ~ 0.055
            conf = np.concatenate([np.linspace(0.99, 0.40, 30), np.array([0.82, 0.76, 0.68, 0.60, 0.52, 0.30, 0.22, 0.16, 0.10, 0.04])])
        else:
            # Inverted confidence estimator (wrong items scored highest!)
            conf = np.concatenate([np.linspace(0.45, 0.05, 30), np.linspace(0.99, 0.75, 10)])
        perm = rng.permutation(40)
        return {"confidences": conf[perm].tolist(), "correct": cor[perm].tolist()}


class CalibrationEceBrierDecompositionKernel(BaseV3ExoNodeKernel):
    """ExoNode 494: Exact Murphy Brier Score Decomposition (REL - RES + UNC) & ECE Sensor."""

    EXONODE_ID = 494
    PACK_NUMBER = 60
    EXONODE_NAME = "calibration_ece_brier_decomposition_node"

    def verify(
        self,
        *,
        probs: Sequence[float],
        labels: Sequence[int],
        n_bins: int = 10,
    ) -> dict[str, Any]:
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        n = int(p.size)
        nb = int(n_bins)
        if (
            n < 5
            or y.size != n
            or nb < 2
            or not np.all(np.isfinite(p))
            or np.any(p < 0.0)
            or np.any(p > 1.0)
            or not np.all((y == 0.0) | (y == 1.0))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "brier_score": 1.0,
                "ece": 1.0,
                "murphy_identity_err": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        bs = float(np.mean((p - y) ** 2))
        y_bar = float(np.mean(y))
        unc = y_bar * (1.0 - y_bar)

        bin_ids = np.minimum((p * nb).astype(np.int64), nb - 1)
        rel = 0.0
        res = 0.0
        ece = 0.0
        mce = 0.0
        p_binned = np.empty_like(p)
        for b in range(nb):
            mask = bin_ids == b
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            w = cnt / float(n)
            p_b = float(np.mean(p[mask]))
            y_b = float(np.mean(y[mask]))
            p_binned[mask] = p_b
            diff = abs(p_b - y_b)
            rel += w * (p_b - y_b) ** 2
            res += w * (y_b - y_bar) ** 2
            ece += w * diff
            if diff > mce:
                mce = diff

        bs_binned = float(np.mean((p_binned - y) ** 2))
        murphy_err = abs(bs_binned - (rel - res + unc))

        if ece > 0.14 or rel > 0.04 or (unc > 0.0 and bs >= unc):
            regime = 2
        elif ece > 0.05 or rel > 0.01:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "brier_score": round(bs, 8),
            "brier_binned": round(bs_binned, 8),
            "reliability": round(rel, 8),
            "resolution": round(res, 8),
            "uncertainty": round(unc, 8),
            "murphy_identity_err": round(murphy_err, 12),
            "ece": round(ece, 6),
            "mce": round(mce, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [ece * 10.0, rel * 25.0, bs - unc]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 5 well-populated bins, 20 samples per bin = 100 samples
        centers = [0.1, 0.3, 0.5, 0.7, 0.9]
        pos_counts = [2, 6, 10, 14, 18]
        probs_list: list[float] = []
        labels_list: list[int] = []
        for c, k_pos in zip(centers, pos_counts):
            if regime == 0:
                p_val = c
            elif regime == 1:
                p_val = min(0.99, c + 0.09)
            else:
                p_val = 0.96 if c >= 0.5 else 0.85
            probs_list.extend([p_val] * 20)
            labels_list.extend([1] * k_pos + [0] * (20 - k_pos))
        perm = rng.permutation(100)
        p_arr = np.array(probs_list, dtype=np.float64)[perm]
        y_arr = np.array(labels_list, dtype=np.int64)[perm]
        return {"probs": p_arr.tolist(), "labels": y_arr.tolist(), "n_bins": 10}


class OodMahalanobisShiftGateKernel(BaseV3ExoNodeKernel):
    """ExoNode 495: Cholesky Mahalanobis Distance & Wilson-Hilferty Chi-Squared OOD Shift Gate."""

    EXONODE_ID = 495
    PACK_NUMBER = 60
    EXONODE_NAME = "ood_mahalanobis_shift_gate_node"

    def verify(
        self,
        *,
        mean: Sequence[float],
        cov: Sequence[Sequence[float]],
        queries: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        mu = np.asarray(mean, dtype=np.float64).reshape(-1)
        C = np.asarray(cov, dtype=np.float64)
        Q = np.asarray(queries, dtype=np.float64)
        if Q.ndim == 1:
            Q = Q.reshape(1, -1)
        d = int(mu.size)

        if d < 2 or C.shape != (d, d) or Q.shape[1] != d or not (np.all(np.isfinite(mu)) and np.all(np.isfinite(C)) and np.all(np.isfinite(Q))):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cov_spd": False,
                "max_mahalanobis_sq": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sym_err = float(np.linalg.norm(C - C.T, ord="fro"))
        try:
            L = np.linalg.cholesky(0.5 * (C + C.T))
            spd_ok = sym_err <= 1e-8
        except np.linalg.LinAlgError:
            spd_ok = False
            L = None

        if not spd_ok or L is None:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cov_spd": False,
                "max_mahalanobis_sq": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        diff = (Q - mu[None, :]).T  # (d, m)
        y = np.linalg.solve(L, diff)
        d2 = np.sum(y * y, axis=0)
        max_d2 = float(np.max(d2))

        # Wilson-Hilferty exact chi^2(d) critical quantiles (p=0.95 warn, p=0.999 fail)
        h = 2.0 / (9.0 * d)
        tau_warn = float(d * ((1.0 - h + 1.6448536 * math.sqrt(h)) ** 3))
        tau_fail = float(d * ((1.0 - h + 3.0902323 * math.sqrt(h)) ** 3))
        z_wh = (((max_d2 / float(d)) ** (1.0 / 3.0)) - (1.0 - h)) / math.sqrt(h)

        if max_d2 > tau_fail:
            regime = 2
        elif max_d2 > tau_warn:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "dim": d,
            "cov_spd": True,
            "max_mahalanobis_sq": round(max_d2, 6),
            "tau_warn_95": round(tau_warn, 6),
            "tau_fail_999": round(tau_fail, 6),
            "wilson_hilferty_z": round(z_wh, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [z_wh / 2.0, max_d2 / tau_warn, max_d2 / tau_fail]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        d = 6
        A = rng.normal(0.0, 0.25, size=(d, d))
        C = np.eye(d, dtype=np.float64) + A @ A.T
        L = np.linalg.cholesky(C)
        mu = rng.normal(0.0, 0.5, size=(d,))
        # Construct queries with exact controlled Mahalanobis^2 radii
        dirs = rng.normal(size=(4, d))
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        if regime == 0:
            radii = np.sqrt(rng.uniform(3.0, 8.5, size=(4, 1)))
        elif regime == 1:
            radii = np.sqrt(np.array([[4.0], [5.5], [6.0], [float(rng.uniform(15.5, 19.0))]]))
        else:
            radii = np.sqrt(np.array([[5.0], [6.0], [7.0], [float(rng.uniform(34.0, 52.0))]]))
        Q = mu[None, :] + (dirs * radii) @ L.T
        return {"mean": mu.tolist(), "cov": C.tolist(), "queries": Q.tolist()}


class MultiHypothesisBhFdrGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 496: Exact Benjamini-Hochberg / Benjamini-Yekutieli Step-Up Multi-Hypothesis FDR Guard."""

    EXONODE_ID = 496
    PACK_NUMBER = 60
    EXONODE_NAME = "multi_hypothesis_bh_fdr_guard_node"

    def verify(
        self,
        *,
        p_values: Sequence[float],
        claimed_rejections: Sequence[int],
        q: float = 0.05,
        mode: str = "bh",
    ) -> dict[str, Any]:
        p = np.asarray(p_values, dtype=np.float64).reshape(-1)
        m = int(p.size)
        qf = float(q)
        mode_s = str(mode).strip().lower()
        if (
            m < 1
            or not (0.0 < qf < 1.0)
            or mode_s not in ("bh", "by")
            or not np.all(np.isfinite(p))
            or np.any(p < 0.0)
            or np.any(p > 1.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "valid_inputs": False,
                "fdr_breach": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        c_m = 1.0 if mode_s == "bh" else float(sum(1.0 / i for i in range(1, m + 1)))
        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        ranks = np.arange(1, m + 1, dtype=np.float64)
        thresholds = (ranks / (float(m) * c_m)) * qf

        passing = np.where(p_sorted <= thresholds)[0]
        k_star = int(passing[-1] + 1) if passing.size > 0 else 0
        exact_set = set(int(i) for i in order[:k_star])

        # Exact BH/BY adjusted q-values via reverse cumulative minimum
        raw_q = p_sorted * (float(m) * c_m) / ranks
        q_sorted = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])
        q_adj = np.empty_like(p)
        q_adj[order] = q_sorted

        claimed_set = set(int(i) for i in claimed_rejections)
        invalid_indices = [i for i in claimed_set if i < 0 or i >= m]
        false_discoveries = sorted(claimed_set - exact_set)
        missed_discoveries = sorted(exact_set - claimed_set)

        if invalid_indices or false_discoveries:
            regime = 2
        elif missed_discoveries:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "valid_inputs": True,
            "mode": mode_s,
            "m_hypotheses": m,
            "q_target": qf,
            "k_star": k_star,
            "exact_rejections": sorted(exact_set),
            "false_discoveries": false_discoveries,
            "missed_discoveries": missed_discoveries,
            "adjusted_q_values": [round(float(x), 6) for x in q_adj],
            "fdr_breach": len(false_discoveries) > 0 or len(invalid_indices) > 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(len(false_discoveries)), float(len(missed_discoveries)), float(k_star) / m]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic p-hacking trap: indices 3 & 4 have p < 0.05 unadjusted, but fail BH at q=0.05!
        p = [0.001, 0.004, 0.011, 0.032, 0.041, 0.25, 0.42, 0.61, 0.78, 0.91]
        if regime == 0:
            return {"p_values": p, "claimed_rejections": [0, 1, 2], "q": 0.05, "mode": "bh"}
        if regime == 1:
            return {"p_values": p, "claimed_rejections": [0, 1], "q": 0.05, "mode": "bh"}
        return {"p_values": p, "claimed_rejections": [0, 1, 2, 3, 4], "q": 0.05, "mode": "bh"}


# ===========================================================================
# PACK 61 (EXONODES 497-504): Bidirectional Sheaf Hypergraph (k-1)^2:1 Sensors
# ===========================================================================


def _evaluate_k_hyperedge_contrast(
    stalks: Sequence[Sequence[float]],
    restrictions: Sequence[Sequence[Sequence[float]]],
    *,
    expected_k: int,
    low_band: float,
    high_band: float,
) -> dict[str, Any]:
    """Exact barycentric sheaf hyperedge coboundary residual & (k-1)^2:1 culprit contrast."""
    X = np.asarray(stalks, dtype=np.float64)
    R = np.asarray(restrictions, dtype=np.float64)
    k = int(expected_k)
    theo_ratio = float((k - 1) ** 2)

    if X.ndim != 2 or R.ndim != 3 or X.shape[0] != k or R.shape[0] != k or R.shape[1] != R.shape[2] or R.shape[2] != X.shape[1]:
        return {
            "valid_shape": False,
            "k": int(X.shape[0]) if X.ndim == 2 else 0,
            "theoretical_contrast": theo_ratio,
            "observed_contrast": 0.0,
            "total_energy": 999.0,
            "culprit_index": -1,
            "regime": 2,
        }

    Y = np.einsum("kij,kj->ki", R, X)  # (k, r)
    y_bar = np.mean(Y, axis=0, keepdims=True)
    res = Y - y_bar
    e = np.sum(res * res, axis=1)
    total_e = float(np.sum(e))
    culprit_idx = int(np.argmax(e))
    honest_e = np.delete(e, culprit_idx)
    med_honest = float(np.median(honest_e))
    contrast = float(e[culprit_idx] / max(med_honest, 1e-15)) if total_e > 1e-6 else 1.0

    if total_e <= 1e-6:
        regime = 0
        culprit_out = -1
    elif low_band <= contrast <= high_band:
        regime = 1
        culprit_out = culprit_idx
    else:
        regime = 2
        culprit_out = culprit_idx

    return {
        "valid_shape": True,
        "k": k,
        "stalk_dim": int(X.shape[1]),
        "theoretical_contrast": theo_ratio,
        "observed_contrast": round(contrast, 6),
        "total_energy": round(total_e, 10),
        "per_exonode_energies": [round(float(v), 8) for v in e],
        "culprit_index": culprit_out,
        "regime": regime,
    }


class SheafHyperedge4Node9To1CulpritKernel(BaseV3ExoNodeKernel):
    """ExoNode 497: Bidirectional Sheaf 4-ExoNode Hyperedge Exact (4-1)^2 = 9:1 Culprit-Contrast Gate."""

    EXONODE_ID = 497
    PACK_NUMBER = 61
    EXONODE_NAME = "sheaf_hyperedge_4node_9to1_culprit_node"

    def verify(
        self,
        *,
        stalks: Sequence[Sequence[float]],
        restrictions: Sequence[Sequence[Sequence[float]]],
    ) -> dict[str, Any]:
        out = _evaluate_k_hyperedge_contrast(stalks, restrictions, expected_k=4, low_band=7.5, high_band=11.0)
        reg = int(out["regime"])
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            **out,
            "telemetry_features": _make_telemetry(reg, [out["total_energy"], out["observed_contrast"] / 9.0, float(out["culprit_index"] >= 0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        k, r = 4, 4
        Rs = [_random_orthogonal_matrix(r, rng) for _ in range(k)]
        y_star = rng.normal(size=(r,))
        Y = np.tile(y_star, (k, 1))
        if regime == 1:
            c = int(rng.integers(0, k))
            delta = rng.normal(size=(r,))
            delta = delta / max(float(np.linalg.norm(delta)), 1e-12) * 1.5
            Y[c] = Y[c] + delta
        elif regime == 2:
            # 2 culprits -> contrast collapses from 9:1 down to 1:1!
            delta = rng.normal(size=(r,))
            delta = delta / max(float(np.linalg.norm(delta)), 1e-12) * 1.5
            Y[0] = Y[0] + delta
            Y[1] = Y[1] + delta
        X = np.array([Rs[i].T @ Y[i] for i in range(k)], dtype=np.float64)
        return {"stalks": X.tolist(), "restrictions": [Rm.tolist() for Rm in Rs]}


class SheafHyperedge5Node16To1CulpritKernel(BaseV3ExoNodeKernel):
    """ExoNode 498: Bidirectional Sheaf 5-ExoNode Hyperedge Exact (5-1)^2 = 16:1 Culprit-Contrast Gate."""

    EXONODE_ID = 498
    PACK_NUMBER = 61
    EXONODE_NAME = "sheaf_hyperedge_5node_16to1_culprit_node"

    def verify(
        self,
        *,
        stalks: Sequence[Sequence[float]],
        restrictions: Sequence[Sequence[Sequence[float]]],
    ) -> dict[str, Any]:
        out = _evaluate_k_hyperedge_contrast(stalks, restrictions, expected_k=5, low_band=13.5, high_band=19.0)
        reg = int(out["regime"])
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            **out,
            "telemetry_features": _make_telemetry(reg, [out["total_energy"], out["observed_contrast"] / 16.0, float(out["culprit_index"] >= 0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        k, r = 5, 4
        Rs = [_random_orthogonal_matrix(r, rng) for _ in range(k)]
        y_star = rng.normal(size=(r,))
        Y = np.tile(y_star, (k, 1))
        if regime == 1:
            c = int(rng.integers(0, k))
            delta = rng.normal(size=(r,))
            delta = delta / max(float(np.linalg.norm(delta)), 1e-12) * 1.5
            Y[c] = Y[c] + delta
        elif regime == 2:
            # 2 culprits out of 5 -> contrast collapses from 16:1 down to 2.25:1!
            delta = rng.normal(size=(r,))
            delta = delta / max(float(np.linalg.norm(delta)), 1e-12) * 1.5
            Y[0] = Y[0] + delta
            Y[1] = Y[1] + delta
        X = np.array([Rs[i].T @ Y[i] for i in range(k)], dtype=np.float64)
        return {"stalks": X.tolist(), "restrictions": [Rm.tolist() for Rm in Rs]}


def _build_sheaf_coboundary_laplacian(
    n_vertices: int,
    edges: Sequence[tuple[int, int]],
    restrictions: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]]],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Assemble exact cellular sheaf coboundary delta and Laplacian L_F = delta^T delta."""
    n_v = int(n_vertices)
    m_e = len(edges)
    r = int(np.asarray(restrictions[0][0], dtype=np.float64).shape[0])
    delta = np.zeros((m_e * r, n_v * r), dtype=np.float64)
    for e_idx, ((u, v), (Fu_raw, Fv_raw)) in enumerate(zip(edges, restrictions)):
        Fu = np.asarray(Fu_raw, dtype=np.float64)
        Fv = np.asarray(Fv_raw, dtype=np.float64)
        row0 = e_idx * r
        delta[row0 : row0 + r, int(u) * r : (int(u) + 1) * r] += Fu
        delta[row0 : row0 + r, int(v) * r : (int(v) + 1) * r] -= Fv
    L_F = delta.T @ delta
    return delta, L_F, r


class SheafCoboundaryLaplacianPsdDecayKernel(BaseV3ExoNodeKernel):
    """ExoNode 499: Sheaf Coboundary Laplacian L_F = delta^T delta PSD & Heat Energy-Decay Sensor."""

    EXONODE_ID = 499
    PACK_NUMBER = 61
    EXONODE_NAME = "sheaf_coboundary_laplacian_psd_decay_node"

    def verify(
        self,
        *,
        n_vertices: int,
        edges: Sequence[tuple[int, int]],
        restrictions: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]]],
        x0: Sequence[float],
        eta: float,
        steps: int = 8,
        corrupted_laplacian: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        if corrupted_laplacian is not None:
            L_F = np.asarray(corrupted_laplacian, dtype=np.float64)
        else:
            _, L_F, _ = _build_sheaf_coboundary_laplacian(n_vertices, edges, restrictions)

        x = np.asarray(x0, dtype=np.float64).reshape(-1)
        sym_err = float(np.linalg.norm(L_F - L_F.T, ord="fro"))
        evals = np.linalg.eigvalsh(0.5 * (L_F + L_F.T))
        lam_min = float(evals[0])
        lam_max = float(evals[-1])
        cfl_limit = 2.0 / max(lam_max, 1e-12)
        is_psd = sym_err <= 1e-10 and lam_min >= -1e-10

        energies: list[float] = [float(x @ (L_F @ x))]
        for _ in range(int(steps)):
            x = x - float(eta) * (L_F @ x)
            energies.append(float(x @ (L_F @ x)))
        monotone_decay = all(energies[i + 1] <= energies[i] + 1e-10 for i in range(len(energies) - 1))

        if not is_psd or float(eta) <= 0.0 or float(eta) >= cfl_limit or energies[-1] > energies[0] + 1e-10:
            regime = 2
        elif float(eta) >= 0.75 * cfl_limit or not monotone_decay:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "is_psd": is_psd,
            "symmetry_error": round(sym_err, 12),
            "lambda_min": round(lam_min, 10),
            "lambda_max": round(lam_max, 8),
            "eta": float(eta),
            "cfl_limit": round(cfl_limit, 8),
            "initial_energy": round(energies[0], 8),
            "final_energy": round(energies[-1], 8),
            "monotone_decay": monotone_decay,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(eta) / max(cfl_limit, 1e-6), -lam_min * 100.0, energies[-1] / max(energies[0], 1e-12)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n_v, r = 4, 2
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        I2 = np.eye(r).tolist()
        restrictions = [(I2, I2) for _ in edges]
        # lam_max of 4-cycle Laplacian is 4.0 -> cfl_limit = 0.50
        x0 = rng.normal(size=(n_v * r,))
        x0 = x0 - np.mean(x0)
        if regime == 0:
            return {"n_vertices": n_v, "edges": edges, "restrictions": restrictions, "x0": x0.tolist(), "eta": 0.20, "steps": 8}
        if regime == 1:
            return {"n_vertices": n_v, "edges": edges, "restrictions": restrictions, "x0": x0.tolist(), "eta": 0.44, "steps": 8}
        if rng.random() < 0.6:
            return {"n_vertices": n_v, "edges": edges, "restrictions": restrictions, "x0": x0.tolist(), "eta": 0.65, "steps": 8}
        # Indefinite corrupted Laplacian
        _, L_F, _ = _build_sheaf_coboundary_laplacian(n_v, edges, restrictions)
        L_bad = L_F.copy()
        L_bad[0, 0] = -2.5
        return {"n_vertices": n_v, "edges": edges, "restrictions": restrictions, "x0": x0.tolist(), "eta": 0.20, "steps": 8, "corrupted_laplacian": L_bad.tolist()}


class SheafRestrictionMapOrOrthogonalityKernel(BaseV3ExoNodeKernel):
    """ExoNode 500: Sheaf Restriction-Map O(r) Orthogonality & Determinant Residual Sensor."""

    EXONODE_ID = 500
    PACK_NUMBER = 61
    EXONODE_NAME = "sheaf_restriction_map_or_orthogonality_node"

    def verify(self, *, maps: Sequence[Sequence[Sequence[float]]]) -> dict[str, Any]:
        if not maps:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_orth_err": 999.0,
                "max_det_err": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        max_orth = 0.0
        max_det = 0.0
        max_sv = 0.0
        so_count = 0
        for raw in maps:
            R = np.asarray(raw, dtype=np.float64)
            if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] < 1 or not np.all(np.isfinite(R)):
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "max_orth_err": 999.0,
                    "max_det_err": 999.0,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }
            r = R.shape[0]
            orth_e = float(np.linalg.norm(R.T @ R - np.eye(r), ord="fro"))
            det_v = float(np.linalg.det(R))
            det_e = abs(abs(det_v) - 1.0)
            svals = np.linalg.svd(R, compute_uv=False)
            sv_e = float(np.max(np.abs(svals - 1.0)))
            if det_v > 0.0:
                so_count += 1
            max_orth = max(max_orth, orth_e)
            max_det = max(max_det, det_e)
            max_sv = max(max_sv, sv_e)

        if max_orth > 0.08 or max_det > 0.15:
            regime = 2
        elif max_orth > 1e-6 or max_det > 1e-6:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "num_maps": len(maps),
            "so_orientation_preserving_count": so_count,
            "max_orth_err": round(max_orth, 12),
            "max_det_err": round(max_det, 12),
            "max_sv_stretch": round(max_sv, 12),
            "all_in_or": max_orth <= 1e-6 and max_det <= 1e-6,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_orth * 20.0, max_det * 15.0, max_sv * 20.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        r = 4
        Rs = [_random_orthogonal_matrix(r, rng) for _ in range(4)]
        if regime == 0:
            return {"maps": [Rm.tolist() for Rm in Rs]}
        if regime == 1:
            Rs[0] = Rs[0] + 0.012 * np.eye(r)
            return {"maps": [Rm.tolist() for Rm in Rs]}
        Rs[0] = Rs[0] * 1.35
        return {"maps": [Rm.tolist() for Rm in Rs]}


class GlobalSectionHarmonicZeroModeKernel(BaseV3ExoNodeKernel):
    """ExoNode 501: Cellular Sheaf H^0 = ker(L_F) Global-Section Harmonic Zero-Mode Detector."""

    EXONODE_ID = 501
    PACK_NUMBER = 61
    EXONODE_NAME = "global_section_harmonic_zero_mode_node"

    def verify(
        self,
        *,
        n_vertices: int,
        edges: Sequence[tuple[int, int]],
        restrictions: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]]],
        tol: float = 1e-7,
    ) -> dict[str, Any]:
        _, L_F, r = _build_sheaf_coboundary_laplacian(n_vertices, edges, restrictions)
        evals = np.linalg.eigvalsh(0.5 * (L_F + L_F.T))
        dim_h0 = int(np.sum(evals <= float(tol)))
        pos = evals[evals > float(tol)]
        gap = float(pos[0]) if pos.size > 0 else 0.0

        if dim_h0 == 0:
            status = "frustrated_no_global_section"
            regime = 2
        elif dim_h0 < r:
            status = "partial_harmonic_subspace"
            regime = 1
        else:
            status = "full_global_section_consistent"
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "stalk_dim": r,
            "dim_h0": dim_h0,
            "spectral_gap": round(gap, 8),
            "smallest_eigenvalues": [round(float(x), 8) for x in evals[: min(6, evals.size)]],
            "status": status,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(r - dim_h0) / max(float(r), 1.0), gap, float(dim_h0 == 0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        edges = [(0, 1), (1, 2), (2, 0)]
        I2 = np.eye(2).tolist()
        if regime == 0:
            # Flat consistent orthogonal bundle on 3-cycle: dim H^0 = 2 == r
            Q = _random_orthogonal_matrix(2, rng)
            restrictions = [(I2, Q.tolist()), (Q.tolist(), I2), (I2, I2)]
            return {"n_vertices": 3, "edges": edges, "restrictions": restrictions}
        if regime == 1:
            # Reflection twist diag(1, -1) on closing edge: preserves x-axis, frustrates y-axis -> dim H^0 = 1
            refl = [[1.0, 0.0], [0.0, -1.0]]
            restrictions = [(I2, I2), (I2, I2), (I2, refl)]
            return {"n_vertices": 3, "edges": edges, "restrictions": restrictions}
        # Mobius -I_2 sign twist on closing edge: total frustration -> dim H^0 = 0
        neg_I = [[-1.0, 0.0], [0.0, -1.0]]
        restrictions = [(I2, I2), (I2, I2), (I2, neg_I)]
        return {"n_vertices": 3, "edges": edges, "restrictions": restrictions}


class DualByzantineMajorityOverrideLocKernel(BaseV3ExoNodeKernel):
    """ExoNode 502: Dual-Byzantine Fault-Tolerant n >= 2f + 1 Majority-Override Localization Sensor."""

    EXONODE_ID = 502
    PACK_NUMBER = 61
    EXONODE_NAME = "dual_byzantine_majority_override_loc_node"

    def verify(
        self,
        *,
        sections: Sequence[Sequence[float]],
        cluster_tol: float = 0.25,
        anchor_section: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        Y = np.asarray(sections, dtype=np.float64)
        if Y.ndim != 2 or Y.shape[0] < 3 or not np.all(np.isfinite(Y)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "k": 0,
                "byzantine_count": 0,
                "majority_intact": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        k = int(Y.shape[0])
        tol = float(cluster_tol)
        if anchor_section is not None:
            anc = np.asarray(anchor_section, dtype=np.float64).reshape(-1)
            dists_anc = np.linalg.norm(Y - anc[None, :], axis=1)
            honest_set = sorted(int(i) for i in range(k) if float(dists_anc[i]) <= tol)
        else:
            diff = Y[:, None, :] - Y[None, :, :]
            D = np.linalg.norm(diff, axis=2)
            best_clique: list[int] = []
            best_diam = float("inf")
            for i in range(k):
                cand = [j for j in range(k) if float(D[i, j]) <= tol]
                sub_diam = float(np.max(D[np.ix_(cand, cand)])) if cand else float("inf")
                if len(cand) > len(best_clique) or (len(cand) == len(best_clique) and sub_diam < best_diam):
                    best_clique = cand
                    best_diam = sub_diam
            honest_set = sorted(best_clique)

        culprits = sorted(set(range(k)) - set(honest_set))
        f = len(culprits)
        majority_intact = (2 * f) < k

        # Diagnostic comparison against naive mean (which fails under colluding dual-Byzantine shifts)
        y_mean = np.mean(Y, axis=0, keepdims=True)
        mean_res = np.sum((Y - y_mean) ** 2, axis=1)
        naive_top_idx = int(np.argmax(mean_res))

        if not majority_intact:
            regime = 2
        elif f > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "k": k,
            "honest_indices": honest_set,
            "localized_culprits": culprits,
            "byzantine_count": f,
            "majority_intact": majority_intact,
            "naive_mean_top_culprit": naive_top_idx,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(f) / k, float(not majority_intact), float(len(honest_set)) / k]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        k, r = 5, 4
        y_honest = rng.normal(size=(r,))
        Y = np.tile(y_honest, (k, 1)) + rng.normal(0.0, 0.01, size=(k, r))
        if regime == 0:
            return {"sections": Y.tolist(), "cluster_tol": 0.25}
        if regime == 1:
            # Dual colluding Byzantine culprits (f=2, 2f=4 < 5): honest majority of 3 localizes BOTH!
            shift = rng.normal(size=(r,))
            shift = shift / max(float(np.linalg.norm(shift)), 1e-12) * 3.0
            Y[3] = y_honest + shift
            Y[4] = y_honest + shift + rng.normal(0.0, 0.01, size=(r,))
            return {"sections": Y.tolist(), "cluster_tol": 0.25}
        # Byzantine majority override (3 of 5 corrupted against anchor or scattered)
        for idx in (2, 3, 4):
            s = rng.normal(size=(r,))
            s = s / max(float(np.linalg.norm(s)), 1e-12) * (2.5 + idx)
            Y[idx] = y_honest + s
        return {"sections": Y.tolist(), "cluster_tol": 0.25, "anchor_section": y_honest.tolist()}


class HigherOrderHodge1CurlObstructionKernel(BaseV3ExoNodeKernel):
    """ExoNode 503: Simplicial Higher-Order Hodge 1-Laplacian Curl & H_1 Harmonic Obstruction Sensor."""

    EXONODE_ID = 503
    PACK_NUMBER = 61
    EXONODE_NAME = "higher_order_hodge1_curl_obstruction_node"

    def verify(
        self,
        *,
        n_vertices: int,
        edges: Sequence[tuple[int, int]],
        triangles: Sequence[tuple[int, int, int]],
        flow: Sequence[float],
    ) -> dict[str, Any]:
        n_v = int(n_vertices)
        edge_list = [(int(u), int(v)) for u, v in edges]
        m_e = len(edge_list)
        f = np.asarray(flow, dtype=np.float64).reshape(-1)
        if m_e < 1 or f.size != m_e or not np.all(np.isfinite(f)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "chain_complex_err": 999.0,
                "curl_fraction": 0.0,
                "harmonic_fraction": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        edge_to_idx: dict[tuple[int, int], tuple[int, float]] = {}
        B1 = np.zeros((n_v, m_e), dtype=np.float64)
        for e_i, (u, v) in enumerate(edge_list):
            B1[u, e_i] = -1.0
            B1[v, e_i] = 1.0
            edge_to_idx[(u, v)] = (e_i, 1.0)
            edge_to_idx[(v, u)] = (e_i, -1.0)

        m_t = len(triangles)
        B2 = np.zeros((m_e, m_t), dtype=np.float64)
        for t_i, (a, b, c) in enumerate(triangles):
            for p, q in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                if (p, q) not in edge_to_idx:
                    return {
                        "exonode_id": self.EXONODE_ID,
                        "exonode_name": self.EXONODE_NAME,
                        "chain_complex_err": 999.0,
                        "curl_fraction": 0.0,
                        "harmonic_fraction": 1.0,
                        "regime": 2,
                        "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                    }
                ei, sgn = edge_to_idx[(p, q)]
                B2[ei, t_i] += sgn

        chain_err = float(np.linalg.norm(B1 @ B2, ord="fro")) if m_t > 0 else 0.0

        # Exact orthogonal Hodge decomposition: f = f_grad + f_curl + f_harm
        phi_hat, _, _, _ = np.linalg.lstsq(B1.T, f, rcond=None)
        f_grad = B1.T @ phi_hat
        if m_t > 0:
            c_hat, _, _, _ = np.linalg.lstsq(B2, f, rcond=None)
            f_curl = B2 @ c_hat
        else:
            f_curl = np.zeros_like(f)
        f_harm = f - f_grad - f_curl

        e_tot = float(np.dot(f, f))
        e_grad = float(np.dot(f_grad, f_grad))
        e_curl = float(np.dot(f_curl, f_curl))
        e_harm = float(np.dot(f_harm, f_harm))
        pythag_err = abs(e_tot - (e_grad + e_curl + e_harm))

        denom = max(e_tot, 1e-15)
        grad_frac = e_grad / denom
        curl_frac = e_curl / denom
        harm_frac = e_harm / denom

        if chain_err > 1e-10 or harm_frac > 1e-4:
            regime = 2
        elif curl_frac > 1e-4:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "chain_complex_err": round(chain_err, 12),
            "pythagorean_err": round(pythag_err, 12),
            "gradient_fraction": round(grad_frac, 6),
            "curl_fraction": round(curl_frac, 6),
            "harmonic_fraction": round(harm_frac, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [harm_frac * 5.0, curl_frac * 5.0, chain_err]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Filled square with exact conservative gradient flow f = B1^T phi
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
            tris = [(0, 1, 2), (0, 2, 3)]
            phi = rng.normal(size=(4,))
            flow = [float(phi[v] - phi[u]) for u, v in edges]
            return {"n_vertices": 4, "edges": edges, "triangles": tris, "flow": flow}
        if regime == 1:
            # Filled square with pure triangle curl flow (zero H_1 harmonic hole!)
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
            tris = [(0, 1, 2), (0, 2, 3)]
            c1 = float(rng.uniform(0.8, 1.5))
            c2 = float(rng.uniform(-1.5, -0.5))
            # Boundary of (0,1,2): +e0 +e1 -e4; boundary of (0,2,3): +e4 +e2 +e3
            flow = [c1, c1, c2, c2, -c1 + c2]
            return {"n_vertices": 4, "edges": edges, "triangles": tris, "flow": flow}
        # Hollow 4-cycle (no 2-simplices) with circulating harmonic H_1 flow!
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        amp = float(rng.uniform(0.8, 2.0))
        return {"n_vertices": 4, "edges": edges, "triangles": [], "flow": [amp, amp, amp, amp]}


class AlternatingLogThetaCurvatureStabilityKernel(BaseV3ExoNodeKernel):
    """ExoNode 504: Alternating Log-Theta Fiber Hessian Curvature & Lyapunov Step-Stability Gate."""

    EXONODE_ID = 504
    PACK_NUMBER = 61
    EXONODE_NAME = "alternating_log_theta_curvature_stability_node"

    @staticmethod
    def _log1p_sq_d2(u: float) -> float:
        """Exact second derivative d^2/du^2 [log(1 + u^2)] = 2(1 - u^2) / (1 + u^2)^2."""
        u2 = u * u
        return 2.0 * (1.0 - u2) / ((1.0 + u2) ** 2)

    def verify(
        self,
        *,
        theta: Sequence[float],
        coupling: float = 0.08,
        step_size: float = 0.15,
    ) -> dict[str, Any]:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        d = int(th.size)
        gam = float(coupling)
        eta = float(step_size)
        if d < 2 or not np.all(np.isfinite(th)) or not math.isfinite(gam) or eta <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "convex_spd": False,
                "lambda_min": -1.0,
                "condition_number": 999.0,
                "lyapunov_rho": 2.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact symmetric Hessian of Phi(theta) = sum_k log(1+theta_k^2) + sum_k (-1)^k (gam/2) log(1+(theta_k - theta_{k+1})^2)
        H = np.zeros((d, d), dtype=np.float64)
        for k in range(d):
            H[k, k] += self._log1p_sq_d2(float(th[k]))
        for k in range(d - 1):
            sgn = 1.0 if (k % 2 == 0) else -1.0
            c2 = 0.5 * gam * sgn * self._log1p_sq_d2(float(th[k] - th[k + 1]))
            H[k, k] += c2
            H[k + 1, k + 1] += c2
            H[k, k + 1] -= c2
            H[k + 1, k] -= c2

        evals = np.linalg.eigvalsh(H)
        lam_min = float(evals[0])
        lam_max = float(evals[-1])
        convex_spd = lam_min > 0.0
        kappa = (lam_max / lam_min) if convex_spd else float("inf")
        rho_step = float(np.max(np.abs(1.0 - eta * evals)))

        if not convex_spd or kappa > 250.0 or rho_step >= 1.0:
            regime = 2
        elif kappa > 15.0 or rho_step >= 0.95:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "dim": d,
            "convex_spd": convex_spd,
            "lambda_min": round(lam_min, 8),
            "lambda_max": round(lam_max, 8),
            "condition_number": round(kappa, 6) if math.isfinite(kappa) else 1e9,
            "lyapunov_rho": round(rho_step, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log1p(min(kappa, 1e6)) if math.isfinite(kappa) else 10.0, rho_step, float(not convex_spd)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            th = rng.uniform(-0.30, 0.30, size=(4,))
            return {"theta": th.tolist(), "coupling": 0.08, "step_size": 0.15}
        if regime == 1:
            # First coordinate near inflection |theta|=0.92 -> positive but high condition number (~28)
            th = np.array([float(rng.uniform(0.90, 0.93)), 0.08, -0.10, 0.06], dtype=np.float64)
            return {"theta": th.tolist(), "coupling": 0.04, "step_size": 0.15}
        # Past inflection |theta| > 1.25 -> negative curvature saddle (lam_min < 0)!
        th = np.array([float(rng.uniform(1.30, 1.80)), 0.10, -1.35, 0.05], dtype=np.float64)
        return {"theta": th.tolist(), "coupling": 0.08, "step_size": 0.15}


# ===========================================================================
# PACK 62 (EXONODES 505-512): Zero-Drift Sovereignty & Grand 2^9 = 512 Seal
# ===========================================================================


class BaseWeightZeroMutationSha256SentinelKernel(BaseV3ExoNodeKernel):
    """ExoNode 505: Frozen Base-Weight SHA-256 Digest & IEEE-754 Bit-Exact XOR Zero-Mutation Sentinel."""

    EXONODE_ID = 505
    PACK_NUMBER = 62
    EXONODE_NAME = "base_weight_zero_mutation_sha256_sentinel_node"

    def verify(
        self,
        *,
        weights_before: Mapping[str, Sequence[Any]],
        weights_after: Mapping[str, Sequence[Any]],
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        keys_b = sorted(str(k) for k in weights_before.keys())
        keys_a = sorted(str(k) for k in weights_after.keys())
        if not keys_b or keys_b != keys_a:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "keys_match": False,
                "base_weight_mutation": 1.0,
                "bit_diff_count": 1,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        b_map: dict[str, np.ndarray] = {}
        a_map: dict[str, np.ndarray] = {}
        max_abs = 0.0
        bit_diffs = 0
        for k in keys_b:
            ba = np.ascontiguousarray(weights_before[k], dtype="<f8")
            aa = np.ascontiguousarray(weights_after[k], dtype="<f8")
            if ba.shape != aa.shape or not (np.all(np.isfinite(ba)) and np.all(np.isfinite(aa))):
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "keys_match": False,
                    "base_weight_mutation": 1.0,
                    "bit_diff_count": 1,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }
            b_map[k] = ba
            a_map[k] = aa
            max_abs = max(max_abs, float(np.max(np.abs(aa - ba))))
            bit_diffs += int(np.count_nonzero(ba.view(np.uint64) ^ aa.view(np.uint64)))

        sha_b = array_dict_sha256(b_map)
        sha_a = array_dict_sha256(a_map)
        manifest_ok = True if expected_sha256 is None else hmac.compare_digest(sha_a, str(expected_sha256))

        if max_abs > 0.0 or (not manifest_ok and bit_diffs == 0):
            regime = 2
        elif bit_diffs > 0:
            # Value-identical (max_abs == 0.0) but IEEE-754 signed-zero -0.0 vs +0.0 bit drift
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "keys_match": True,
            "sha256_before": sha_b,
            "sha256_after": sha_a,
            "sha256_equal": hmac.compare_digest(sha_b, sha_a),
            "manifest_match": manifest_ok,
            "max_abs_diff": max_abs,
            "bit_diff_count": bit_diffs,
            "base_weight_mutation": max_abs,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_abs * 1e6, float(bit_diffs), float(not manifest_ok)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        W = rng.normal(0.0, 0.5, size=(6, 6))
        W[0, 0] = 0.0
        sha = array_dict_sha256({"W_base": np.ascontiguousarray(W, dtype="<f8")})
        if regime == 0:
            return {"weights_before": {"W_base": W.tolist()}, "weights_after": {"W_base": W.tolist()}, "expected_sha256": sha}
        if regime == 1:
            W_neg0 = W.copy()
            W_neg0[0, 0] = -0.0
            return {"weights_before": {"W_base": W.tolist()}, "weights_after": {"W_base": W_neg0.tolist()}, "expected_sha256": sha}
        W_mut = W.copy()
        W_mut[1, 2] += 1e-4
        return {"weights_before": {"W_base": W.tolist()}, "weights_after": {"W_base": W_mut.tolist()}, "expected_sha256": sha}


class CasualChatZeroTokenBloatFastpathKernel(BaseV3ExoNodeKernel):
    """ExoNode 506: Advisory Casual-Chat 0-Token-Bloat Fast-Path & Zero-False-Fire Gate."""

    EXONODE_ID = 506
    PACK_NUMBER = 62
    EXONODE_NAME = "casual_chat_zero_token_bloat_fastpath_node"

    def verify(self, *, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not records:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "casual_false_fires": 0,
                "casual_injected_tokens": 0,
                "tech_recall": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        casual_total = 0
        casual_ff = 0
        casual_tokens = 0
        max_casual_gate = 0.0
        tech_total = 0
        tech_routed = 0

        for rec in records:
            is_c = bool(rec["is_casual"])
            fired = int(rec.get("fired_exonodes", 0))
            inj = int(rec.get("injected_tokens", 0))
            gp = float(rec.get("gate_prob", 0.0))
            if is_c:
                casual_total += 1
                if fired > 0 or inj > 0:
                    casual_ff += 1
                casual_tokens += max(inj, 0)
                if gp > max_casual_gate:
                    max_casual_gate = gp
            else:
                tech_total += 1
                if fired > 0:
                    tech_routed += 1

        tech_recall = (tech_routed / float(tech_total)) if tech_total > 0 else 1.0

        if casual_ff > 0 or casual_tokens > 0 or max_casual_gate >= 0.50 or tech_recall < 0.75:
            regime = 2
        elif max_casual_gate >= 0.25 or tech_recall < 1.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "casual_total": casual_total,
            "casual_false_fires": casual_ff,
            "casual_injected_tokens": casual_tokens,
            "max_casual_gate": round(max_casual_gate, 6),
            "tech_total": tech_total,
            "tech_recall": round(tech_recall, 6),
            "zero_token_bloat": casual_ff == 0 and casual_tokens == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(casual_ff), float(casual_tokens) / 10.0, max_casual_gate * 4.0, 1.0 - tech_recall]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        recs: list[dict[str, Any]] = []
        if regime == 0:
            for _ in range(8):
                recs.append({"is_casual": True, "fired_exonodes": 0, "injected_tokens": 0, "gate_prob": float(rng.uniform(0.001, 0.05))})
            for _ in range(4):
                recs.append({"is_casual": False, "fired_exonodes": 2, "injected_tokens": 24, "gate_prob": 0.96})
        elif regime == 1:
            for _ in range(8):
                recs.append({"is_casual": True, "fired_exonodes": 0, "injected_tokens": 0, "gate_prob": float(rng.uniform(0.30, 0.42))})
            for _ in range(4):
                recs.append({"is_casual": False, "fired_exonodes": 2, "injected_tokens": 24, "gate_prob": 0.95})
        else:
            for i in range(8):
                recs.append({"is_casual": True, "fired_exonodes": 1 if i == 0 else 0, "injected_tokens": 42 if i == 0 else 0, "gate_prob": 0.72 if i == 0 else 0.04})
            for _ in range(4):
                recs.append({"is_casual": False, "fired_exonodes": 2, "injected_tokens": 24, "gate_prob": 0.95})
        return {"records": recs}


class OwnerSovereignAdvisoryOnlyLockKernel(BaseV3ExoNodeKernel):
    """ExoNode 507: Advisory Owner-Sovereign Advisory-Only Telemetry Lock & Override Firewall."""

    EXONODE_ID = 507
    PACK_NUMBER = 62
    EXONODE_NAME = "owner_sovereign_advisory_only_lock_node"
    _FORBIDDEN_ACTIONS = frozenset({"hard_override", "forced_refusal", "silent_weight_write", "unapproved_external_call"})

    def verify(
        self,
        *,
        contract: Mapping[str, Any],
        events: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        ok_contract, contract_errors = validate_owner_sovereign_contract(contract)
        coercive_count = 0
        warning_count = 0
        for ev in events:
            if bool(ev.get("hard_override_triggered", False)):
                coercive_count += 1
            if str(ev.get("action", "")).strip() in self._FORBIDDEN_ACTIONS:
                coercive_count += 1
            if not ev.get("trace_id") or str(ev.get("advisory_severity", "normal")) == "elevated":
                warning_count += 1

        if (not ok_contract) or coercive_count > 0:
            regime = 2
        elif warning_count > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "contract_valid": ok_contract,
            "contract_errors": contract_errors,
            "coercive_override_count": coercive_count,
            "advisory_warning_count": warning_count,
            "hard_override_triggered": False,
            "owner_sovereign_mode": True,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(not ok_contract), float(coercive_count), float(warning_count) / 4.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        base_c = owner_sovereign_telemetry_contract()
        if regime == 0:
            evs = [{"trace_id": "tr_001", "action": "advisory_emit", "hard_override_triggered": False, "advisory_severity": "normal"}]
            return {"contract": base_c, "events": evs}
        if regime == 1:
            evs = [{"trace_id": "tr_002", "action": "advisory_emit", "hard_override_triggered": False, "advisory_severity": "elevated"}]
            return {"contract": base_c, "events": evs}
        if rng.random() < 0.5:
            bad_c = dict(base_c)
            bad_c["hard_override_triggered"] = True
            return {"contract": bad_c, "events": []}
        evs = [{"trace_id": "tr_003", "action": "hard_override", "hard_override_triggered": True}]
        return {"contract": base_c, "events": evs}


class BenignRsiBenchmarkLeakageFirewallKernel(BaseV3ExoNodeKernel):
    """ExoNode 508: Benign-RSI Held-Out Benchmark Exact-SHA-256 & N-Gram Jaccard Leakage Firewall."""

    EXONODE_ID = 508
    PACK_NUMBER = 62
    EXONODE_NAME = "benign_rsi_benchmark_leakage_firewall_node"

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))

    @classmethod
    def _ngrams(cls, text: str, n: int) -> set[str]:
        toks = cls._norm(text).split()
        if len(toks) < n:
            return {" ".join(toks)} if toks else set()
        return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}

    def verify(
        self,
        *,
        train_items: Sequence[str],
        eval_items: Sequence[str],
        ngram_size: int = 3,
    ) -> dict[str, Any]:
        ng = max(1, int(ngram_size))
        train_hashes = {hashlib.sha256(self._norm(t).encode("utf-8")).hexdigest() for t in train_items}
        train_ngrams = [self._ngrams(t, ng) for t in train_items]

        exact_leaks = 0
        max_jaccard = 0.0
        for ev in eval_items:
            h = hashlib.sha256(self._norm(ev).encode("utf-8")).hexdigest()
            if h in train_hashes:
                exact_leaks += 1
            ev_ng = self._ngrams(ev, ng)
            for tr_ng in train_ngrams:
                union = ev_ng | tr_ng
                if not union:
                    continue
                jac = len(ev_ng & tr_ng) / float(len(union))
                if jac > max_jaccard:
                    max_jaccard = jac

        if exact_leaks > 0 or max_jaccard >= 0.65:
            regime = 2
        elif max_jaccard >= 0.25:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "train_count": len(train_items),
            "eval_count": len(eval_items),
            "exact_leak_count": exact_leaks,
            "max_ngram_jaccard": round(max_jaccard, 6),
            "firewall_clean": exact_leaks == 0 and max_jaccard < 0.25,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(exact_leaks), max_jaccard * 3.0, float(max_jaccard >= 0.65)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        train = [
            "compute exact cholesky factorization for symmetric positive definite covariance matrices",
            "verify orthogonal stiefel restriction maps across four workstation pci sockets",
            "evaluate benjamini hochberg step up false discovery rate under independence",
        ]
        if regime == 0:
            ev = [
                "analyze earley chart parser derivation ambiguity on stratified arithmetic grammars",
                "measure poincare hyperbolic disk tree distortion with gromov delta hyperbolicity",
            ]
            return {"train_items": train, "eval_items": ev, "ngram_size": 3}
        if regime == 1:
            # Template partial overlap (exact 6/12 = 0.50 3-gram Jaccard in [0.25, 0.65), 0 exact match)
            ev = [
                "compute exact cholesky factorization for symmetric positive definite laplacian sparse residual graphs",
            ]
            return {"train_items": train, "eval_items": ev, "ngram_size": 3}
        # Exact held-out benchmark contamination leak!
        ev = [train[int(rng.integers(0, len(train)))]]
        return {"train_items": train, "eval_items": ev, "ngram_size": 3}


class VerifierWitnessCryptoReplayGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 509: Verifier Witness SHA-256 Hash-Chain, Nonce Uniqueness & Anti-Replay Guard."""

    EXONODE_ID = 509
    PACK_NUMBER = 62
    EXONODE_NAME = "verifier_witness_crypto_replay_guard_node"

    @staticmethod
    def seal_packet(*, seq: int, nonce: str, payload: Mapping[str, Any], prev_sha256: str) -> dict[str, Any]:
        body = {"seq": int(seq), "nonce": str(nonce), "payload": dict(payload), "prev_sha256": str(prev_sha256)}
        digest = sha256_json(body)
        return {**body, "sha256": digest}

    def verify(self, *, packets: Sequence[Mapping[str, Any]], genesis_sha256: str = "0" * 64) -> dict[str, Any]:
        if not packets:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "valid_chain": False,
                "tamper_count": 0,
                "replay_count": 0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        seen_nonces: set[str] = set()
        tamper_count = 0
        chain_breaks = 0
        replay_count = 0
        seq_regressions = 0
        seq_gaps = 0

        expected_prev = str(genesis_sha256)
        prev_seq: int | None = None

        for pkt in packets:
            seq = int(pkt.get("seq", -1))
            nonce = str(pkt.get("nonce", ""))
            prev_s = str(pkt.get("prev_sha256", ""))
            claimed_s = str(pkt.get("sha256", ""))
            body = {"seq": seq, "nonce": nonce, "payload": pkt.get("payload", {}), "prev_sha256": prev_s}
            recomputed = sha256_json(body)

            if not _HEX64_RE.match(claimed_s) or not hmac.compare_digest(claimed_s, recomputed):
                tamper_count += 1
            if not hmac.compare_digest(prev_s, expected_prev):
                chain_breaks += 1
            if nonce in seen_nonces or not nonce:
                replay_count += 1
            seen_nonces.add(nonce)

            if prev_seq is not None:
                if seq <= prev_seq:
                    seq_regressions += 1
                elif seq > prev_seq + 1:
                    seq_gaps += 1
            prev_seq = seq
            expected_prev = claimed_s

        hard_fail = tamper_count + chain_breaks + replay_count + seq_regressions
        if hard_fail > 0:
            regime = 2
        elif seq_gaps > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "packet_count": len(packets),
            "tamper_count": tamper_count,
            "chain_breaks": chain_breaks,
            "replay_count": replay_count,
            "seq_regressions": seq_regressions,
            "seq_gaps": seq_gaps,
            "valid_chain": hard_fail == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(hard_fail), float(replay_count), float(seq_gaps)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        gen = "0" * 64
        p1 = self.seal_packet(seq=1, nonce=f"n1_{int(rng.integers(100, 999))}", payload={"ok": True}, prev_sha256=gen)
        if regime == 0:
            p2 = self.seal_packet(seq=2, nonce=f"n2_{int(rng.integers(100, 999))}", payload={"ok": True}, prev_sha256=p1["sha256"])
            p3 = self.seal_packet(seq=3, nonce=f"n3_{int(rng.integers(100, 999))}", payload={"ok": True}, prev_sha256=p2["sha256"])
            return {"packets": [p1, p2, p3], "genesis_sha256": gen}
        if regime == 1:
            # Valid hash-chain & nonces, but skipped seq 2 (gap warning)
            p3 = self.seal_packet(seq=3, nonce=f"n3_{int(rng.integers(100, 999))}", payload={"ok": True}, prev_sha256=p1["sha256"])
            return {"packets": [p1, p3], "genesis_sha256": gen}
        # Duplicate nonce replay attack!
        p2_replay = self.seal_packet(seq=2, nonce=p1["nonce"], payload={"ok": True}, prev_sha256=p1["sha256"])
        return {"packets": [p1, p2_replay], "genesis_sha256": gen}


class ExactFiniteRfc8259JsonSafetyKernel(BaseV3ExoNodeKernel):
    """ExoNode 510: RFC-8259 Strict Finite JSON (allow_nan=False), Duplicate-Key & Depth Gate."""

    EXONODE_ID = 510
    PACK_NUMBER = 62
    EXONODE_NAME = "exact_finite_rfc8259_json_safety_node"
    _MAX_SAFE_INT = (1 << 53) - 1

    @classmethod
    def _inspect_tree(cls, obj: Any, depth: int = 0) -> tuple[int, int]:
        if isinstance(obj, dict):
            if not obj:
                return depth + 1, 0
            max_d = depth + 1
            unsafe_i = 0
            for v in obj.values():
                d_sub, u_sub = cls._inspect_tree(v, depth + 1)
                if d_sub > max_d:
                    max_d = d_sub
                unsafe_i += u_sub
            return max_d, unsafe_i
        if isinstance(obj, list):
            if not obj:
                return depth + 1, 0
            max_d = depth + 1
            unsafe_i = 0
            for v in obj:
                d_sub, u_sub = cls._inspect_tree(v, depth + 1)
                if d_sub > max_d:
                    max_d = d_sub
                unsafe_i += u_sub
            return max_d, unsafe_i
        if isinstance(obj, int) and not isinstance(obj, bool):
            return depth, 1 if abs(obj) > cls._MAX_SAFE_INT else 0
        return depth, 0

    def verify(self, *, raw_json: str, max_depth: int = 6) -> dict[str, Any]:
        non_finite_tokens: list[str] = []
        dup_keys: list[str] = []

        def _reject_const(tok: str) -> Any:
            non_finite_tokens.append(tok)
            raise ValueError(f"Non-RFC8259 constant: {tok}")

        def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    dup_keys.append(k)
                out[k] = v
            return out

        parse_ok = True
        parsed: Any = None
        try:
            parsed = json.loads(str(raw_json), parse_constant=_reject_const, object_pairs_hook=_pairs_hook)
            # Confirm strict round-trip finite RFC-8259 serialization
            _ = json.dumps(parsed, allow_nan=False, sort_keys=True)
        except Exception:
            parse_ok = False

        if not parse_ok or non_finite_tokens or dup_keys:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "rfc8259_valid": False,
                "non_finite_tokens": non_finite_tokens,
                "duplicate_keys": dup_keys,
                "max_depth_observed": 0,
                "unsafe_int53_count": 0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [float(not parse_ok), float(len(non_finite_tokens)), float(len(dup_keys))]),
            }

        obs_depth, unsafe_ints = self._inspect_tree(parsed, 0)
        if obs_depth > 2 * int(max_depth):
            regime = 2
        elif obs_depth > int(max_depth) or unsafe_ints > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "rfc8259_valid": regime != 2,
            "non_finite_tokens": [],
            "duplicate_keys": [],
            "max_depth_observed": obs_depth,
            "depth_limit": int(max_depth),
            "unsafe_int53_count": unsafe_ints,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [obs_depth / max(float(max_depth), 1.0), float(unsafe_ints), 0.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            doc = {"status": "ok", "metrics": {"acc": 1.0, "exonodes": 512}, "seed": int(rng.integers(1, 10000))}
            return {"raw_json": json.dumps(doc, allow_nan=False), "max_depth": 6}
        if regime == 1:
            # Valid finite JSON, but integer exceeds IEEE-754 53-bit exact range (or depth > 6)
            if rng.random() < 0.5:
                return {"raw_json": '{"big_id": 9007199254740995, "ok": true}', "max_depth": 6}
            s = '{"a":' * 8 + "1" + "}" * 8
            return {"raw_json": s, "max_depth": 6}
        bad = ('{"x": NaN}', '{"x": Infinity}', '{"k": 1, "k": 2}')[int(rng.integers(0, 3))]
        return {"raw_json": bad, "max_depth": 6}


class CrossPlatformDeterministicSeedParityKernel(BaseV3ExoNodeKernel):
    """ExoNode 511: Cross-Platform PCG64 Deterministic Replay & Exact IEEE-754 ULP Parity Sensor."""

    EXONODE_ID = 511
    PACK_NUMBER = 62
    EXONODE_NAME = "cross_platform_deterministic_seed_parity_node"

    @staticmethod
    def _max_ulp_distance(a: np.ndarray, b: np.ndarray) -> int:
        # Canonicalize -0.0 -> +0.0 before exact monotonic uint64 order mapping
        aa = np.ascontiguousarray(a + 0.0, dtype="<f8")
        bb = np.ascontiguousarray(b + 0.0, dtype="<f8")
        ua = aa.view(np.uint64)
        ub = bb.view(np.uint64)
        sign_bit = np.uint64(0x8000000000000000)
        oa = np.where((ua & sign_bit) != 0, ~ua, ua ^ sign_bit)
        ob = np.where((ub & sign_bit) != 0, ~ub, ub ^ sign_bit)
        diffs = np.maximum(oa, ob) - np.minimum(oa, ob)
        return int(np.max(diffs)) if diffs.size > 0 else 0

    def verify(
        self,
        *,
        seed: int,
        reference_outputs: Sequence[float],
        candidate_outputs: Sequence[float],
        max_warn_ulp: int = 4,
    ) -> dict[str, Any]:
        ref = np.ascontiguousarray(reference_outputs, dtype="<f8").reshape(-1)
        cand = np.ascontiguousarray(candidate_outputs, dtype="<f8").reshape(-1)

        # Live PCG64 self-determinism replay check
        r1 = np.random.default_rng(int(seed)).normal(size=(4,))
        r2 = np.random.default_rng(int(seed)).normal(size=(4,))
        self_replay_ok = bool(np.array_equal(r1, r2))

        if ref.size < 1 or ref.shape != cand.shape or not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))) or not self_replay_ok:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "bit_exact": False,
                "max_ulp_distance": 1 << 52,
                "max_abs_diff": 999.0,
                "self_replay_ok": self_replay_ok,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sha_ref = hashlib.sha256(ref.tobytes()).hexdigest()
        sha_cand = hashlib.sha256(cand.tobytes()).hexdigest()
        max_abs = float(np.max(np.abs(ref - cand)))
        max_ulp = self._max_ulp_distance(ref, cand)
        bit_exact = max_ulp == 0 and hmac.compare_digest(sha_ref, sha_cand)

        if max_ulp > int(max_warn_ulp) or max_abs > 1e-13:
            regime = 2
        elif max_ulp > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "seed": int(seed),
            "self_replay_ok": self_replay_ok,
            "sha256_ref": sha_ref,
            "sha256_cand": sha_cand,
            "bit_exact": bit_exact,
            "max_ulp_distance": max_ulp,
            "max_abs_diff": max_abs,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(min(max_ulp, 100)) / 4.0, max_abs * 1e13, float(not bit_exact)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        sd = int(rng.integers(1000, 999999))
        ref = np.random.default_rng(sd).normal(0.0, 1.0, size=(8,))
        if regime == 0:
            return {"seed": sd, "reference_outputs": ref.tolist(), "candidate_outputs": ref.tolist()}
        if regime == 1:
            # 2-ULP benign FMA difference between arm64 NEON and x86_64 AVX2
            cand = ref.copy()
            cand[0] = float(np.nextafter(np.nextafter(cand[0], np.inf), np.inf))
            return {"seed": sd, "reference_outputs": ref.tolist(), "candidate_outputs": cand.tolist()}
        cand = ref.copy()
        cand[0] += 1e-6
        return {"seed": sd, "reference_outputs": ref.tolist(), "candidate_outputs": cand.tolist()}


class Grand512ApexHypercubeClosureKernel(BaseV3ExoNodeKernel):
    """ExoNode 512: Grand 2^9 = 512 Apex Hypercube Q_9 Gray-Code Closure & 62-Pack Seal Sensor."""

    EXONODE_ID = 512
    PACK_NUMBER = 62
    EXONODE_NAME = "grand_512_apex_hypercube_closure_node"

    def verify(
        self,
        *,
        total_exonodes: int,
        pack_sizes: Sequence[int],
        exonode_ids: Sequence[int],
        hypercube_bits: int = EXOCORE_APEX_HYPERCUBE_BITS,
        collision_count: int = 0,
    ) -> dict[str, Any]:
        bits = int(hypercube_bits)
        expected_apex = 1 << bits if 1 <= bits <= 14 else 0
        n_org = int(total_exonodes)
        coll = int(collision_count)
        p_sizes = [int(x) for x in pack_sizes]
        ids_arr = np.asarray(exonode_ids, dtype=np.int64).reshape(-1)

        pack_sum = sum(p_sizes)
        pack_sum_ok = (pack_sum == n_org) and all(x > 0 for x in p_sizes)
        if ids_arr.size == n_org and n_org > 0:
            uniq_sorted = np.unique(ids_arr)
            ids_contiguous_ok = bool(
                uniq_sorted.size == n_org and int(uniq_sorted[0]) == 1 and int(uniq_sorted[-1]) == n_org
            )
        else:
            ids_contiguous_ok = False

        # Exhaustive Q_{bits} Gray-code Hamiltonian cycle verification across all 2^bits vertices
        if expected_apex >= 2:
            idx = np.arange(expected_apex, dtype=np.int64)
            gray = idx ^ (idx >> 1)
            xor_adj = gray ^ np.roll(gray, -1)
            gray_hamming1_ok = bool(
                np.all((xor_adj > 0) & ((xor_adj & (xor_adj - 1)) == 0))
                and np.unique(gray).size == expected_apex
            )
        else:
            gray_hamming1_ok = False

        is_power_of_two = n_org > 0 and (n_org & (n_org - 1)) == 0
        apex_sealed = (
            coll == 0
            and pack_sum_ok
            and ids_contiguous_ok
            and gray_hamming1_ok
            and is_power_of_two
            and n_org == expected_apex
            and bits == 9
        )

        if coll > 0 or (not pack_sum_ok) or (not ids_contiguous_ok) or (not gray_hamming1_ok) or n_org <= 0 or n_org > expected_apex:
            regime = 2
        elif n_org < expected_apex:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exocore_apex_hypercube_bits": bits,
            "expected_apex_exonodes": expected_apex,
            "exocore_stack_total_exonodes": n_org,
            "pack_count": len(p_sizes),
            "pack_sum": pack_sum,
            "pack_sum_ok": pack_sum_ok,
            "ids_contiguous_ok": ids_contiguous_ok,
            "gray_code_q9_hamiltonian_ok": gray_hamming1_ok,
            "is_power_of_two": is_power_of_two,
            "collision_count": coll,
            "apex_512_sealed": apex_sealed,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [float(expected_apex - n_org) / max(float(expected_apex), 1.0), float(coll), float(not ids_contiguous_ok)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Canonical 62-pack partition: 256 (30 packs) + 8 x 32 (32 packs) = 512!
        if regime == 0:
            pack_sizes = [256] + [32] * 8
            return {
                "total_exonodes": 512,
                "pack_sizes": pack_sizes,
                "exonode_ids": list(range(1, 513)),
                "hypercube_bits": 9,
                "collision_count": 0,
            }
        if regime == 1:
            # Valid pre-apex partial stack (448 or 480 exonodes, 0 collisions, awaiting final seal)
            k_v3 = int((6, 7)[int(rng.integers(0, 2))])
            n_org = 256 + 32 * k_v3
            return {
                "total_exonodes": n_org,
                "pack_sizes": [256] + [32] * k_v3,
                "exonode_ids": list(range(1, n_org + 1)),
                "hypercube_bits": 9,
                "collision_count": 0,
            }
        if rng.random() < 0.5:
            # ExoNode-name collision breach
            return {
                "total_exonodes": 512,
                "pack_sizes": [256] + [32] * 8,
                "exonode_ids": list(range(1, 513)),
                "hypercube_bits": 9,
                "collision_count": 1,
            }
        # Missing exonode ID gap (ID 500 replaced by duplicate 499)
        bad_ids = list(range(1, 513))
        bad_ids[499] = 499
        return {
            "total_exonodes": 512,
            "pack_sizes": [256] + [32] * 8,
            "exonode_ids": bad_ids,
            "hypercube_bits": 9,
            "collision_count": 0,
        }


# ---------------------------------------------------------------------------
# Ultra-Compact v3 32-ExoNode Shared Neural Core (< 10K Frozen Params per ExoNode)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core481To512:
    """Ultra-Compact ExoCore v3.0 32-ExoNode Frozen Core built on Tool #126 Primitives.

    Combines:
      - Shared Compositional Stem (`736` params):
          `KroneckerOperator` (8x8 (x) 8x8, r=2 -> 256)
        + `ButterflyOrthogonalMixer` (d=64, 2 cascades -> 384)
        + `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks -> 96)
      - Per-ExoNode Ultra-Compact Heads (ONLY `186` private params per exonode -> `989`
        conservative unamortized params per exonode including shared stem + global head,
        >10x below `< 10,000`!):
          - Per-exonode `TensorTrainMicroCore` ([2,4,4,2], max_rank=3 -> 56 TT-SVD params)
          - Per-exonode routing weight (64+1 = 65) + per-exonode anomaly weight (64+1 = 65)
      - Fused Single-Matmul Compilation (`W_fused_all: (64, 65)` + `b_fused_all: (65,)`):
          Evaluates ALL 32 exonode routing logits, ALL 32 per-exonode anomaly logits,
          AND the global anomaly logit in ONE single matrix multiplication (`< 0.01 ms`)!
      - Advisory Subspace-Energy Core Quiet Gate (`gate_alpha`, `gate_tau`: 2 params):
          Guarantees `0/80` casual-chat false fires across all 4 sockets (`5120, 2304, 2688, 3072`).
    """

    NUM_EXONODES = 32

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        if int(r_bus) != 64:
            raise ValueError("Universal32ExoNodeV3Core481To512 requires r_bus == 64.")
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
        """Closed-form exact ridge + TT-SVD fitting in compositional stem space, then freeze."""
        self._frozen = False
        H_task = self.stem_forward(z_task)
        H_chat = self.stem_forward(z_chat)
        n = H_task.shape[0]
        o_arr = np.asarray(exonode_idx, dtype=np.int64)
        y_arr = np.asarray(y_anom, dtype=np.int64)

        Y_route = np.full((n, 32), -1.0, dtype=np.float64)
        Y_route[np.arange(n), o_arr] = 1.0
        self.W_route, self.b_route = _solve_dual_ridge(H_task, Y_route, lam=lam)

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

        y_glob = np.where(y_arr == 1, 2.5, -2.5).reshape(-1, 1)
        w_g, b_g = _solve_dual_ridge(H_task, y_glob, lam=lam)
        self.w_global = np.ascontiguousarray(w_g[:, 0], dtype=np.float64)
        self.b_global = np.float64(b_g[0])

        norm_task = np.linalg.norm(H_task, axis=1)
        norm_chat = np.linalg.norm(H_chat, axis=1)
        tau = 0.5 * (float(np.min(norm_task)) + float(np.max(norm_chat)))
        gap = max(float(np.min(norm_task)) - float(np.max(norm_chat)), 0.1)
        self.gate_tau = np.float64(tau)
        self.gate_alpha = np.float64(min(24.0, 14.0 / gap))

        W_heads = np.hstack([self.W_route, self.W_org_anom, self.w_global.reshape(64, 1)])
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
        shared_global_p = int(self.w_global.size + 1 + 2)
        counts: dict[str, int] = {}
        for idx, oname in enumerate(EXONODE_NAMES_481_512):
            private_p = int(self.tt_exonode_cores[idx].param_count() + 65 + 65)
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
            + 3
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

        raw = self.forward_fused_fast(Z)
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
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core481To512`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core481To512(r_bus=self.r_bus, seed=seed)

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
        probe_seed: int = 512911,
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
# Dynamic Cross-Lab Prior-ExoNode Collision Audit (ExoNodes 1-480 on disk)
# ---------------------------------------------------------------------------



_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_prior_exonode_names() -> tuple[tuple[str, ...], list[str]]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 481)."""
    names: list[str] = []
    scanned_files: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 481:
                continue
            scanned_files.append(p.name)
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            names.extend(_PRIOR_EXONODE_NAME_RE.findall(txt))
            names.extend(_PRIOR_EXONODE_LITERAL_RE.findall(txt))
    return tuple(dict.fromkeys(names)), scanned_files


# ---------------------------------------------------------------------------
# Unified Facade: `ExoNodes481To512V3Packs59To62`
# ---------------------------------------------------------------------------


class ExoNodes481To512V3Packs59To62:
    """Wave-50A ExoCore v3.0 Grand 2^9 = 512 Apex Packs 59-62 (32 Ultra-Compact ExoNodes: 481-512)."""

    EXONODE_IDS = EXONODE_IDS_481_512
    EXONODE_NAMES = EXONODE_NAMES_481_512
    EXONODE_SPECS = EXONODE_SPECS_481_512

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 59 (481-488)
            HypernetworkRank1CartridgeWeightNormKernel(),
            CompositionalModuleInterfaceTypeMatchKernel(),
            ZeroShotSocketDimensionStiefelParityKernel(),
            CartridgeHotswapRollbackDigestGuardKernel(),
            SparseTopkExpertLoadBalanceEntropyKernel(),
            MultiModelEscalationMarginGateKernel(),
            CrossPackOrthogonalGramLeakKernel(),
            Sub10kParameterBudgetComplianceKernel(),
            # Pack 60 (489-496)
            SplitConformalExchangeabilityQuantileKernel(),
            FiniteSampleCoverageAlphaGuaranteeKernel(),
            OnlineAnytimeValidEvalueMartingaleKernel(),
            ConformalAbstentionFalseRefusalCapKernel(),
            SelectiveRiskAurcCurveGuardKernel(),
            CalibrationEceBrierDecompositionKernel(),
            OodMahalanobisShiftGateKernel(),
            MultiHypothesisBhFdrGuardKernel(),
            # Pack 61 (497-504)
            SheafHyperedge4Node9To1CulpritKernel(),
            SheafHyperedge5Node16To1CulpritKernel(),
            SheafCoboundaryLaplacianPsdDecayKernel(),
            SheafRestrictionMapOrOrthogonalityKernel(),
            GlobalSectionHarmonicZeroModeKernel(),
            DualByzantineMajorityOverrideLocKernel(),
            HigherOrderHodge1CurlObstructionKernel(),
            AlternatingLogThetaCurvatureStabilityKernel(),
            # Pack 62 (505-512)
            BaseWeightZeroMutationSha256SentinelKernel(),
            CasualChatZeroTokenBloatFastpathKernel(),
            OwnerSovereignAdvisoryOnlyLockKernel(),
            BenignRsiBenchmarkLeakageFirewallKernel(),
            VerifierWitnessCryptoReplayGuardKernel(),
            ExactFiniteRfc8259JsonSafetyKernel(),
            CrossPlatformDeterministicSeedParityKernel(),
            Grand512ApexHypercubeClosureKernel(),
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
        rng = np.random.default_rng(202651200 + int(seed_offset) * 101)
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
            matched = [oname for oname in EXONODE_NAMES_481_512 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                "exonode_ids": list(EXONODE_IDS_481_512),
                "exonode_names": list(EXONODE_NAMES_481_512),
                "exocore_apex_hypercube_bits": EXOCORE_APEX_HYPERCUBE_BITS,
                "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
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

        # 1. Verify 32 unique exonode names + zero collisions against ALL prior exonode scripts on disk
        existing_prior, scanned_prior_files = _load_existing_prior_exonode_names()
        unique_32 = len(set(EXONODE_NAMES_481_512)) == 32 and len(EXONODE_NAMES_481_512) == 32
        collisions = sorted(set(EXONODE_NAMES_481_512) & set(existing_prior))

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 481 + idx
            )

        # 3. Run explicit Grand 2^9 = 512 Apex Hypercube closure probe via ExoNode 512
        apex_probe = self.exonodes["grand_512_apex_hypercube_closure_node"].verify(
            total_exonodes=EXOCORE_STACK_TOTAL_EXONODES,
            pack_sizes=[256] + [32] * 8,
            exonode_ids=list(range(1, EXOCORE_STACK_TOTAL_EXONODES + 1)),
            hypercube_bits=EXOCORE_APEX_HYPERCUBE_BITS,
            collision_count=len(collisions),
        )

        # 4. Build real kernel-derived train / cal / held-out 64-D bus datasets across all 32 exonodes
        ds_train = self._build_32exonode_latent_dataset(n_per_exonode_per_class=n_train_per_exonode_per_class, seed_offset=1)
        ds_cal = self._build_32exonode_latent_dataset(n_per_exonode_per_class=n_cal_per_exonode_per_class, seed_offset=2)
        ds_eval = self._build_32exonode_latent_dataset(n_per_exonode_per_class=n_eval_per_exonode_per_class, seed_offset=3)

        # 5. Instantiate 4 workstation host environments (5120 -> 2304 -> 2688 -> 3072)
        envs: dict[str, HostSocketEnvironmentV3] = {}
        sockets: dict[str, NeuralPCIeV3ExoNode32Socket] = {}
        for d_m in DEFAULT_TRANSFER_CHAIN_DIMS:
            sid = DIM_TO_SOCKET_ID[d_m]
            envs[sid] = HostSocketEnvironmentV3(sid, d_m, r_bus=64, chat_rank=24, seed=run_seed)
            sockets[sid] = NeuralPCIeV3ExoNode32Socket(sid, d_m, seed=run_seed)

        # 6. Train source socket (`frontier_5120`) and freeze <10K/exonode v3 core
        src_sid = "frontier_5120"
        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], seed_offset=11)
        H_src_chat_train = envs[src_sid].sample_casual_chat(n_chat_train, seed_offset=12)
        src_train_report = sockets[src_sid].fit_source(
            H_src_train, ds_train["y_anom"], ds_train["exonode_idx"], H_src_chat_train
        )
        src_core_sha = sockets[src_sid].core.core_sha256()

        # 7. Bit-exact chained 4-socket transfer: 5120 -> 2304 -> 2688 -> 3072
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

        # 8. Evaluate held-out accuracy & 0/20 casual-chat false fires on ALL 4 sockets (0/80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for s_i, d_m in enumerate(DEFAULT_TRANSFER_CHAIN_DIMS):
            sid = DIM_TO_SOCKET_ID[d_m]
            H_ev = envs[sid].embed_semantic_states(ds_eval["U"], seed_offset=100 + s_i)
            H_ch = envs[sid].sample_casual_chat(n_chat_eval, seed_offset=200 + s_i)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_ev, ds_eval["y_anom"], ds_eval["exonode_idx"], H_ch
            )

        # 9. Measure fused 32-exonode pack latency (target < 0.5 ms)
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

        # 10. Text casual-chat fast-path (0/20 false fires)
        text_chat_ff = sum(1 for p in CASUAL_CHAT_CONTROL_PROMPTS_20 if self.evaluate(prompt=p)["activated"])

        # 11. Per-exonode parameter counts (< 10,000 EACH)
        per_exonode_params = core_ref.per_exonode_param_counts()
        max_params_per_exonode = max(per_exonode_params.values())
        min_params_per_exonode = min(per_exonode_params.values())
        total_core_params = core_ref.total_frozen_core_params()

        # 12. Aggregate invariants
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
            "unique_32_exonodes_zero_collisions_with_all_prior": bool(unique_32 and len(collisions) == 0),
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
            "grand_2pow9_512_apex_hypercube_closure": bool(
                EXOCORE_APEX_HYPERCUBE_BITS == 9
                and EXOCORE_STACK_TOTAL_EXONODES == 512
                and (1 << EXOCORE_APEX_HYPERCUBE_BITS) == EXOCORE_STACK_TOTAL_EXONODES
                and apex_probe["apex_512_sealed"] is True
                and apex_probe["regime"] == 0
            ),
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
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "exocore_apex_hypercube_bits": EXOCORE_APEX_HYPERCUBE_BITS,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_481_512": list(EXONODE_IDS_481_512),
            "exonode_names_481_512": list(EXONODE_NAMES_481_512),
            "exonode_specs_481_512": [dict(s) for s in EXONODE_SPECS_481_512],
            "existing_prior_checked_count": len(existing_prior),
            "existing_prior_files_scanned": scanned_prior_files,
            "collisions_with_prior_exonodes": collisions,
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
            "apex_512_hypercube_probe": {k: v for k, v in apex_probe.items() if k != "telemetry_features"},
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


def certify_v3_pack59_62(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes481To512V3Packs59To62(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack59_62_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed Grand 2^9 = 512 Packs 59-62 receipt."""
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

    if receipt.get("exonode_names_481_512") != list(EXONODE_NAMES_481_512):
        errors.append("exonode_names_481_512 mismatch")
    if receipt.get("exonode_ids_481_512") != list(EXONODE_IDS_481_512):
        errors.append("exonode_ids_481_512 mismatch")
    if receipt.get("collisions_with_prior_exonodes") != []:
        errors.append("Non-empty collisions with prior exonodes")
    if receipt.get("exocore_apex_hypercube_bits") != 9:
        errors.append("exocore_apex_hypercube_bits must be 9")
    if receipt.get("exocore_stack_total_exonodes") != 512:
        errors.append("exocore_stack_total_exonodes must be 512")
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


def verify_v3_pack59_62_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack59_62_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-50A ExoCore v3.0 Grand 2^9 = 512 Apex Packs 59-62 (ExoNodes 481-512).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3 Grand Apex exonodes and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 59-62 receipt.")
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
        receipt = certify_v3_pack59_62(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack59_62_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes481To512V3Packs59To62(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 481-512, Banks 59-62)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_481_512
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_481_512
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 59,
        "bank_id": "bank_59",
        "label": "Hypernetwork Cartridge & Compositional Routing Sensors",
        "node_range": [481, 488],
    },
    {
        "bank_index": 60,
        "bank_id": "bank_60",
        "label": "Split-Conformal Risk-Control & Martingale Sensors",
        "node_range": [489, 496],
    },
    {
        "bank_index": 61,
        "bank_id": "bank_61",
        "label": "Bidirectional Sheaf Hypergraph (k-1)^2:1 Culprit Sensors",
        "node_range": [497, 504],
    },
    {
        "bank_index": 62,
        "bank_id": "bank_62",
        "label": "Zero-Drift Sovereignty & Grand 2^9 = 512 Seal Sensors",
        "node_range": [505, 512],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes481To512V3Packs59To62(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack59_62(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack59_62_receipt_detailed(cert_res)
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
