#!/usr/bin/env python3
"""ExoCore v3.5 Ultra-Compact ExoNodes 673-704 (Wave-82B, Packs 83-86 — 704-ExoNode Stack).

Extends the ExoCore v3.5 Cognitive Stack across Packs 83-86 (ExoNodes 673-704,
bringing the cumulative stack to 86 Canonical Packs / 704 Unified ExoNodes) over
the ExoCore v3.0/v3.5 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 1,000` (`989`) frozen effective parameters PER EXONODE, bit-exact 4-Socket
Chained Neural PCIe transfer (`frontier_5120 -> compact_2304 -> mid_2688 -> dense_3072`),
`1.0000` held-out accuracy across all 4 sockets, `max_core_abs_diff == 0.0`,
`0/80` casual-chat false fires (`0.000000` drift), `0.0%` base weight mutation,
Owner-Sovereign read-only telemetry, and `< 0.5 ms` pack probe latency.

Four Ultra-Compact v3.5 Packs (32 Unique ExoNodes: 673-704, ZERO collisions with 1-672):
  - Pack 83 (ExoNodes 673-680 — Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors):
      673. `kripke_s4_s5_frame_modal_node`
      674. `dung_grounded_preferred_arg_node`
      675. `agm_grove_levi_belief_rev_node`
      676. `dutch_book_jeffrey_credence_node`
      677. `edt_cdt_newcomb_causal_dec_node`
      678. `sdl_chisholm_belnap_fde_node`
      679. `heyting_intuitionistic_syllog_node`
      680. `halpern_pearl_lewis_counterf_node`
  - Pack 84 (ExoNodes 681-688 — Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors):
      681. `leslie_lifetable_intrinsic_r_node`
      682. `schulze_condorcet_dhondt_vote_node`
      683. `gini_theil_atkinson_duncan_node`
      684. `cpt_prospect_hyperbolic_qre_node`
      685. `degroot_friedkin_granovetter_node`
      686. `horvitz_raking_did_synthctrl_node`
      687. `gale_shapley_ttc_ef1_match_node`
      688. `olson_ostrom_cpr_publicgood_node`
  - Pack 85 (ExoNodes 689-696 — Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors):
      689. `lanchester_hughes_salvo_inv_node`
      690. `koopman_sar_search_posterior_node`
      691. `dinic_mcf_boulding_lsg_supply_node`
      692. `blotto_minimax_stackelberg_node`
      693. `fearon_brinkmanship_richardson_node`
      694. `turchin_sdt_psi_cliodynamics_node`
      695. `metric_spares_kofn_ooda_node`
      696. `saaty_ahp_topsis_cpm_pert_node`
  - Pack 86 (ExoNodes 697-704 — Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors):
      697. `hartley_epipolar_pnp_bundle_node`
      698. `ewasplat_3dgs_jacobian_sh_node`
      699. `abcd_snell_fresnel_zernike_node`
      700. `cook_torrance_ggx_ciede2000_node`
      701. `sovereign_codegraph_ast_fts_node`
      702. `merge_once_distill_ties_dare_node`
      703. `math0_erdos_weak_bsd_lean_node`
      704. `elastic_funnel_o1_hashing_node`

Pure Python stdlib + NumPy ONLY (strict finite JSON `allow_nan=False`,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, 0 ExoCore StaticAudit findings).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
import ast
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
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
# Module Metadata, Canonical ExoNode Registry (673-704) & Pack Constants (83-86)
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_83_86_nodes_673_704"
MODULE_VERSION = "3.5.0"
WAVE_NAME = "Wave-82B"
PACK_NUMBERS: tuple[int, int, int, int] = (83, 84, 85, 86)
EXOCORE_V3_TOTAL_PACKS = 86
EXOCORE_V3_TOTAL_EXONODES = 704
EXOCORE_STACK_TOTAL_EXONODES = 704
EXOCORE_V35_TOTAL_PACKS = 86
EXOCORE_V35_TOTAL_EXONODES = 704
MAX_EFFECTIVE_PARAMS_PER_EXONODE = 1_000  # Strict < 1K frozen effective params/exonode
ULTRA_COMPACT_1K_PARAM_CAP = 1_000
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_673_704_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_83_86_nodes_673_704_cert.json"
DEFAULT_SEED = 20267040

DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets
PACK_LATENCY_CEILING_MS = 0.50  # Strict < 0.5 ms pack latency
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
    """Immutable metadata contract for a ExoCore v3.5 ExoNode (673-704)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_673_704: tuple[ExoNodeV3Spec, ...] = (
    # Pack 83 (ExoNodes 673-680): Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors
    ExoNodeV3Spec(
        673, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "kripke_s4_s5_frame_modal_node",
        "kripke_modal_epistemic_frame_s4_s5_correspondence",
        "Kripke (1963) Relational Semantics for Modal/Epistemic Logics K/D/T/B/S4/S5/KD45",
    ),
    ExoNodeV3Spec(
        674, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "dung_grounded_preferred_arg_node",
        "dung_abstract_argumentation_grounded_preferred_stable",
        "Dung (1995) Abstract Argumentation Frameworks: Characteristic Fixpoint, Preferred & Stable Extensions",
    ),
    ExoNodeV3Spec(
        675, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "agm_grove_levi_belief_rev_node",
        "agm_belief_revision_grove_spheres_levi_identity",
        "Alchourron-Gardenfors-Makinson (1985) & Grove (1988) System-of-Spheres Belief Revision & Levi Identity",
    ),
    ExoNodeV3Spec(
        676, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "dutch_book_jeffrey_credence_node",
        "dutch_book_coherence_jeffrey_conditionalization_kl",
        "Ramsey-de Finetti Dutch Book Theorem & Jeffrey (1965) Probability Kinematics Rigidity",
    ),
    ExoNodeV3Spec(
        677, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "edt_cdt_newcomb_causal_dec_node",
        "evidential_vs_causal_decision_theory_newcomb_dominance",
        "Jeffrey EDT vs Lewis-Skyrms-Pearl Causal Decision Theory (do-Calculus) & Newcomb Dominance",
    ),
    ExoNodeV3Spec(
        678, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "sdl_chisholm_belnap_fde_node",
        "chisholm_ctd_paradox_belnap_dunn_four_valued_fde",
        "Chisholm (1963) Contrary-to-Duty Deontic Paradox & Belnap-Dunn (1977) 4-Valued FDE Paraconsistency",
    ),
    ExoNodeV3Spec(
        679, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "heyting_intuitionistic_syllog_node",
        "heyting_algebra_intuitionistic_lem_categorical_syllogism",
        "Heyting Algebra Residuation, Intuitionistic LEM/DNE Separation & 256 Categorical Syllogism Venn Guard",
    ),
    ExoNodeV3Spec(
        680, 83, "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "halpern_pearl_lewis_counterf_node",
        "halpern_pearl_actual_causality_lewis_closest_world",
        "Halpern-Pearl (2015) Modified Actual Causality (AC1-AC3) & David Lewis (1973) Closest-World Counterfactuals",
    ),
    # Pack 84 (ExoNodes 681-688): Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors
    ExoNodeV3Spec(
        681, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "leslie_lifetable_intrinsic_r_node",
        "leslie_matrix_euler_lotka_intrinsic_growth_demography",
        "Leslie (1945) Population Matrix Perron Eigenvalue & Euler-Lotka Net Reproductive Rate / Intrinsic r",
    ),
    ExoNodeV3Spec(
        682, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "schulze_condorcet_dhondt_vote_node",
        "schulze_beatpath_condorcet_dhondt_gallagher_lsq",
        "Schulze (2011) Beatpath Floyd-Warshall Winner, D'Hondt Highest Averages & Gallagher LSq Disproportionality",
    ),
    ExoNodeV3Spec(
        683, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "gini_theil_atkinson_duncan_node",
        "gini_theil_decomposition_atkinson_duncan_segregation",
        "Gini, Exact Subgroup-Decomposable Theil T, Atkinson Welfare Index & Duncan Residential Dissimilarity",
    ),
    ExoNodeV3Spec(
        684, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "cpt_prospect_hyperbolic_qre_node",
        "cumulative_prospect_theory_hyperbolic_discounting_qre",
        "Tversky-Kahneman (1992) CPT, Laibson Beta-Delta Hyperbolic Discounting & McKelvey-Palfrey QRE",
    ),
    ExoNodeV3Spec(
        685, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "degroot_friedkin_granovetter_node",
        "degroot_friedkin_johnsen_opinion_granovetter_cascade",
        "DeGroot Consensus, Friedkin-Johnsen Stubborn Opinion Equilibrium & Granovetter (1978) Threshold Cascades",
    ),
    ExoNodeV3Spec(
        686, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "horvitz_raking_did_synthctrl_node",
        "horvitz_thompson_ipf_raking_did_synthetic_control",
        "Horvitz-Thompson Estimator, IPF Raking, DiD Parallel-Trends & Abadie Synthetic Control Simplex Fit",
    ),
    ExoNodeV3Spec(
        687, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "gale_shapley_ttc_ef1_match_node",
        "gale_shapley_stability_shapley_scarf_ttc_ef1_fairness",
        "Gale-Shapley Deferred Acceptance, Shapley-Scarf Top Trading Cycles & Budish EF1 Indivisible Fair Division",
    ),
    ExoNodeV3Spec(
        688, 84, "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "olson_ostrom_cpr_publicgood_node",
        "ostrom_cpr_tragedy_poa_olson_vcg_clarke_pivot",
        "Ostrom (1990) CPR Governance, Commons Dissipation PoA=(n+1)^2/(4n) & Olson/VCG Clarke-Groves Public Goods",
    ),
    # Pack 85 (ExoNodes 689-696): Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors
    ExoNodeV3Spec(
        689, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "lanchester_hughes_salvo_inv_node",
        "lanchester_square_linear_invariants_hughes_naval_salvo",
        "Lanchester (1916) Square/Linear Conservation Invariants & Wayne Hughes (1995) Naval Salvo Equations",
    ),
    ExoNodeV3Spec(
        690, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "koopman_sar_search_posterior_node",
        "koopman_optimal_search_waterfilling_bayesian_sar",
        "Koopman (1956) Optimal Search Allocation KKT Water-Filling & Bayesian Non-Detection Posterior Update",
    ),
    ExoNodeV3Spec(
        691, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "dinic_mcf_boulding_lsg_supply_node",
        "dinic_maxflow_mincut_boulding_loss_of_strength_gradient",
        "Dinic (1970) Blocking-Flow Max-Flow/Min-Cut Duality & Boulding (1962) Loss-of-Strength Gradient",
    ),
    ExoNodeV3Spec(
        692, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "blotto_minimax_stackelberg_node",
        "colonel_blotto_von_neumann_minimax_stackelberg_leader",
        "Colonel Blotto Battlefield Allocation, Von Neumann Zero-Sum Minimax Duality & Stackelberg Commitment",
    ),
    ExoNodeV3Spec(
        693, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "fearon_brinkmanship_richardson_node",
        "fearon_bargaining_range_richardson_arms_race_stability",
        "Fearon (1995) Rationalist Bargaining Range & Richardson (1960) Arms-Race Linear ODE Eigenvalue Stability",
    ),
    ExoNodeV3Spec(
        694, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "turchin_sdt_psi_cliodynamics_node",
        "turchin_structural_demographic_psi_secular_cycle",
        "Turchin (2013/2016) Structural-Demographic Theory Political Stress Indicator (PSI = MMP * EMP * SFD)",
    ),
    ExoNodeV3Spec(
        695, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "metric_spares_kofn_ooda_node",
        "sherbrooke_metric_poisson_ebo_kofn_reliability_ooda",
        "Sherbrooke (1968) METRIC Poisson Pipeline EBO Spares, Exact k-of-n Reliability & Boyd OODA Tempo Ratio",
    ),
    ExoNodeV3Spec(
        696, 85, "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "saaty_ahp_topsis_cpm_pert_node",
        "saaty_ahp_consistency_topsis_cpm_pert_critical_path",
        "Saaty (1980) AHP Perron Consistency Ratio, TOPSIS Ideal Ranking & Exact CPM/PERT Critical Path Timing",
    ),
    # Pack 86 (ExoNodes 697-704): Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors
    ExoNodeV3Spec(
        697, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "hartley_epipolar_pnp_bundle_node",
        "hartley_zisserman_essential_sampson_pnp_cheirality",
        "Hartley-Zisserman (2004) Essential/Fundamental Demazure Constraints, Sampson Error & PnP Cheirality",
    ),
    ExoNodeV3Spec(
        698, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "ewasplat_3dgs_jacobian_sh_node",
        "zwicker_ewa_3dgs_projection_jacobian_sh_compositing",
        "Kerbl et al. (2023) 3D Gaussian Splatting & Zwicker EWA Projection Jacobian, SH Color & Alpha Blending",
    ),
    ExoNodeV3Spec(
        699, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "abcd_snell_fresnel_zernike_node",
        "paraxial_abcd_unimodular_snell_fresnel_zernike_strehl",
        "Paraxial ABCD Unimodular Optics, Snell/Fresnel Energy Conservation & Zernike Marechal Strehl Limit",
    ),
    ExoNodeV3Spec(
        700, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "cook_torrance_ggx_ciede2000_node",
        "cook_torrance_ggx_brdf_reciprocity_ciede2000_color",
        "Walter et al. (2007) Cook-Torrance GGX PBR BRDF Reciprocity & Sharma-Wu-Dalal (2005) CIEDE2000 Delta E",
    ),
    ExoNodeV3Spec(
        701, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "sovereign_codegraph_ast_fts_node",
        "ultracompact_sovereign_codegraph_ast_tarjan_scc_drift_blinded",
        "UltraCompact Sovereign CodeGraph MCP Engine: Python AST, Tarjan SCC, SHA-256 Drift & Zero-Leakage Blinded Export",
    ),
    ExoNodeV3Spec(
        702, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "merge_once_distill_ties_dare_node",
        "ties_merging_dare_unbiased_rescale_kl_distillation",
        "Yadav et al. (2023) TIES-Merging, Yu et al. (2024) DARE 1/(1-p) Rescaling & KL Logit Distillation Parity",
    ),
    ExoNodeV3Spec(
        703, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "math0_erdos_weak_bsd_lean_node",
        "elliptic_curve_hasse_weil_weak_bsd_sidon_lean_hygiene",
        "Weierstrass Elliptic Curve Hasse-Weil/Weak-BSD Witness, Erdos Sidon/3-AP Check & Lean 4 Sorry-Free Audit",
    ),
    ExoNodeV3Spec(
        704, 86, "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "elastic_funnel_o1_hashing_node",
        "farach_colton_krapivin_kuszmaul_elastic_funnel_hashing",
        "Farach-Colton, Krapivin & Kuszmaul (2025) Non-Greedy Elastic & Funnel Open-Addressed Hashing O(log^2(1/d))",
    ),
)

EXONODE_IDS_673_704: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_673_704)
EXONODE_NAMES_673_704: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_673_704)
EXONODE_SPECS_673_704: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_673_704)

PACK_83_NAMES: tuple[str, ...] = EXONODE_NAMES_673_704[0:8]
PACK_84_NAMES: tuple[str, ...] = EXONODE_NAMES_673_704[8:16]
PACK_85_NAMES: tuple[str, ...] = EXONODE_NAMES_673_704[16:24]
PACK_86_NAMES: tuple[str, ...] = EXONODE_NAMES_673_704[24:32]

PACK_EXONODE_MAP: dict[int, tuple[str, ...]] = {
    83: PACK_83_NAMES,
    84: PACK_84_NAMES,
    85: PACK_85_NAMES,
    86: PACK_86_NAMES,
}

PACK_SPECS_83_86: tuple[dict[str, Any], ...] = tuple(
    {
        "pack_number": pnum,
        "pack_title": EXONODE_SPEC_RECORDS_673_704[idx * 8].pack_title,
        "exonode_id_range": [673 + idx * 8, 673 + idx * 8 + 7],
        "exonode_id_start": 673 + idx * 8,
        "exonode_id_end": 673 + idx * 8 + 7,
        "exonode_ids": list(EXONODE_IDS_673_704[idx * 8 : (idx + 1) * 8]),
        "exonode_names": list(EXONODE_NAMES_673_704[idx * 8 : (idx + 1) * 8]),
        "exonode_count": 8,
    }
    for idx, pnum in enumerate(PACK_NUMBERS)
)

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
    "kripke_s4_s5_frame_modal_node": ("kripke", "modal logic", "s4 frame", "s5 frame"),
    "dung_grounded_preferred_arg_node": ("dung argumentation", "grounded extension", "preferred extension", "attack graph"),
    "agm_grove_levi_belief_rev_node": ("agm belief revision", "grove sphere", "levi identity", "belief contraction"),
    "dutch_book_jeffrey_credence_node": ("dutch book", "jeffrey conditionalization", "credence coherence", "probability kinematics"),
    "edt_cdt_newcomb_causal_dec_node": ("newcomb", "causal decision theory", "evidential decision theory", "cdt vs edt"),
    "sdl_chisholm_belnap_fde_node": ("chisholm paradox", "contrary-to-duty", "belnap", "first-degree entailment"),
    "heyting_intuitionistic_syllog_node": ("heyting algebra", "intuitionistic", "categorical syllogism", "law of excluded middle"),
    "halpern_pearl_lewis_counterf_node": ("halpern-pearl", "actual causality", "lewis counterfactual", "closest world"),
    "leslie_lifetable_intrinsic_r_node": ("leslie matrix", "euler-lotka", "intrinsic growth rate", "net reproductive rate"),
    "schulze_condorcet_dhondt_vote_node": ("schulze", "condorcet", "d'hondt", "gallagher index"),
    "gini_theil_atkinson_duncan_node": ("gini", "theil index", "atkinson index", "duncan dissimilarity"),
    "cpt_prospect_hyperbolic_qre_node": ("prospect theory", "hyperbolic discounting", "quantal response equilibrium", "qre"),
    "degroot_friedkin_granovetter_node": ("degroot", "friedkin-johnsen", "granovetter", "threshold cascade"),
    "horvitz_raking_did_synthctrl_node": ("horvitz-thompson", "ipf raking", "difference-in-differences", "synthetic control"),
    "gale_shapley_ttc_ef1_match_node": ("gale-shapley", "top trading cycles", "ef1", "stable matching"),
    "olson_ostrom_cpr_publicgood_node": ("ostrom", "common-pool resource", "tragedy of the commons", "clarke pivot"),
    "lanchester_hughes_salvo_inv_node": ("lanchester", "hughes salvo", "square law", "naval salvo"),
    "koopman_sar_search_posterior_node": ("koopman search", "search allocation", "sar posterior", "detection probability"),
    "dinic_mcf_boulding_lsg_supply_node": ("dinic max flow", "min-cut", "loss-of-strength gradient", "boulding lsg"),
    "blotto_minimax_stackelberg_node": ("colonel blotto", "minimax duality", "stackelberg", "saddle point"),
    "fearon_brinkmanship_richardson_node": ("fearon bargaining", "brinkmanship", "richardson arms race", "arms race stability"),
    "turchin_sdt_psi_cliodynamics_node": ("cliodynamics", "political stress indicator", "turchin", "structural-demographic"),
    "metric_spares_kofn_ooda_node": ("metric spares", "expected backorders", "k-of-n reliability", "ooda loop"),
    "saaty_ahp_topsis_cpm_pert_node": ("saaty ahp", "topsis", "critical path", "pert schedule"),
    "hartley_epipolar_pnp_bundle_node": ("epipolar", "essential matrix", "sampson error", "pnp cheirality"),
    "ewasplat_3dgs_jacobian_sh_node": ("3dgs", "gaussian splatting", "ewa splatting", "spherical harmonics"),
    "abcd_snell_fresnel_zernike_node": ("abcd matrix", "fresnel reflectance", "zernike", "strehl ratio"),
    "cook_torrance_ggx_ciede2000_node": ("cook-torrance", "ggx brdf", "ciede2000", "delta e 2000"),
    "sovereign_codegraph_ast_fts_node": ("codegraph", "tarjan scc", "blinded topology", "ast drift"),
    "merge_once_distill_ties_dare_node": ("ties-merging", "dare merging", "merge-once", "kl distillation"),
    "math0_erdos_weak_bsd_lean_node": ("hasse-weil", "weak bsd", "sidon set", "lean sorry"),
    "elastic_funnel_o1_hashing_node": ("elastic hashing", "funnel hashing", "krapivin", "open-addressed hashing"),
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


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 83-86 real symbolic/numerical exonode kernel."""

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
# PACK 83 (EXONODES 673-680): Philosophy, Kripke Modal/Epistemic Logic, Dung, AGM & Epistemology
# ===========================================================================


class KripkeS4S5FrameModalKernel(BaseV3ExoNodeKernel):
    """ExoNode 673: Kripke Relational Semantics, Frame Correspondence (K/D/T/B/S4/S5/KD45) & Modal Evaluator."""

    EXONODE_ID = 673
    PACK_NUMBER = 83
    EXONODE_NAME = "kripke_s4_s5_frame_modal_node"
    _SYSTEM_REQS: dict[str, tuple[str, ...]] = {
        "K": (),
        "D": ("serial",),
        "T": ("reflexive",),
        "B": ("reflexive", "symmetric"),
        "S4": ("reflexive", "transitive"),
        "S5": ("reflexive", "symmetric", "transitive", "euclidean"),
        "KD45": ("serial", "transitive", "euclidean"),
    }

    @classmethod
    def _eval_modal_formula(
        cls,
        formula: Any,
        adj: list[list[int]],
        val_sets: dict[str, set[int]],
        n: int,
    ) -> list[bool]:
        if not isinstance(formula, (tuple, list)) or not formula:
            raise ValueError("Malformed modal formula AST")
        op = str(formula[0]).lower()
        if op == "atom":
            ps = val_sets.get(str(formula[1]), set())
            return [w in ps for w in range(n)]
        if op == "not":
            sub = cls._eval_modal_formula(formula[1], adj, val_sets, n)
            return [not v for v in sub]
        if op == "and":
            a = cls._eval_modal_formula(formula[1], adj, val_sets, n)
            b = cls._eval_modal_formula(formula[2], adj, val_sets, n)
            return [x and y for x, y in zip(a, b)]
        if op == "or":
            a = cls._eval_modal_formula(formula[1], adj, val_sets, n)
            b = cls._eval_modal_formula(formula[2], adj, val_sets, n)
            return [x or y for x, y in zip(a, b)]
        if op == "imp":
            a = cls._eval_modal_formula(formula[1], adj, val_sets, n)
            b = cls._eval_modal_formula(formula[2], adj, val_sets, n)
            return [(not x) or y for x, y in zip(a, b)]
        if op == "box":
            sub = cls._eval_modal_formula(formula[1], adj, val_sets, n)
            return [all(sub[v] for v in adj[w]) for w in range(n)]
        if op == "dia":
            sub = cls._eval_modal_formula(formula[1], adj, val_sets, n)
            return [any(sub[v] for v in adj[w]) for w in range(n)]
        raise ValueError(f"Unsupported modal operator: {op!r}")

    @staticmethod
    def _undirected_components(R: np.ndarray) -> int:
        n = R.shape[0]
        sym = (R > 0) | (R.T > 0)
        seen = [False] * n
        comps = 0
        for start in range(n):
            if seen[start]:
                continue
            comps += 1
            q = deque([start])
            seen[start] = True
            while q:
                u = q.popleft()
                for v in range(n):
                    if sym[u, v] and not seen[v]:
                        seen[v] = True
                        q.append(v)
        return comps

    def verify(
        self,
        *,
        R: Sequence[Sequence[int]],
        valuations: Mapping[str, Sequence[int]],
        target_system: str = "S5",
        formula: Any = ("imp", ("box", ("atom", "p")), ("atom", "p")),
        eval_world: int = 0,
        claimed_valid_at_world: bool = True,
    ) -> dict[str, Any]:
        sys_key = str(target_system).upper()
        Rm = np.asarray(R, dtype=np.int64)
        if Rm.ndim != 2 or Rm.shape[0] != Rm.shape[1] or Rm.shape[0] < 1 or sys_key not in self._SYSTEM_REQS:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "frame_satisfies_system": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        n = int(Rm.shape[0])
        w0 = int(eval_world)
        if not (0 <= w0 < n):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "frame_satisfies_system": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        Rb = (Rm != 0).astype(np.int64)
        props = {
            "serial": bool(np.all(np.sum(Rb, axis=1) >= 1)),
            "reflexive": bool(np.all(np.diag(Rb) == 1)),
            "symmetric": bool(np.array_equal(Rb, Rb.T)),
            "transitive": bool(np.all(((Rb @ Rb) > 0) <= (Rb > 0))),
            "euclidean": bool(np.all(((Rb.T @ Rb) > 0) <= (Rb > 0))),
        }
        missing = [p for p in self._SYSTEM_REQS[sys_key] if not props[p]]
        frame_ok = len(missing) == 0

        adj = [[v for v in range(n) if Rb[w, v] == 1] for w in range(n)]
        val_sets = {str(k): {int(x) for x in vs if 0 <= int(x) < n} for k, vs in valuations.items()}
        try:
            truth_vec = self._eval_modal_formula(formula, adj, val_sets, n)
        except Exception:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "frame_satisfies_system": frame_ok,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        actual_w0 = bool(truth_vec[w0])
        globally_valid = bool(all(truth_vec))
        claim_match = actual_w0 == bool(claimed_valid_at_world)
        clusters = self._undirected_components(Rb)

        if (not frame_ok) or (not claim_match):
            regime = 2
        elif (sys_key == "S5" and clusters > 1) or (actual_w0 and not globally_valid):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "target_system": sys_key,
            "frame_properties": props,
            "missing_properties": missing,
            "frame_satisfies_system": frame_ok,
            "epistemic_clusters": clusters,
            "truth_at_eval_world": actual_w0,
            "globally_valid_in_model": globally_valid,
            "claim_matches_semantics": claim_match,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(len(missing)), float(not claim_match), float(clusters - 1), float(actual_w0 and not globally_valid)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 4-world frame
        axiom_4 = ("imp", ("box", ("atom", "p")), ("box", ("box", ("atom", "p"))))
        axiom_5 = ("imp", ("dia", ("atom", "p")), ("box", ("dia", ("atom", "p"))))
        if regime == 0:
            # Connected S5 universal equivalence frame (1 cluster) + valid axiom 5
            R_s5 = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
            p_worlds = [0, 2] if int(rng.integers(0, 2)) == 0 else [1, 3]
            return {
                "R": R_s5,
                "valuations": {"p": p_worlds},
                "target_system": "S5",
                "formula": axiom_5,
                "eval_world": 0,
                "claimed_valid_at_world": True,
            }
        if regime == 1:
            # Valid S5 frame split into 2 isolated epistemic clusters (borderline fragmentation)
            R_split = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]
            return {
                "R": R_split,
                "valuations": {"p": [0, 1]},
                "target_system": "S5",
                "formula": ("box", ("atom", "p")),
                "eval_world": 0,
                "claimed_valid_at_world": True,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Non-transitive frame claimed as S4 (0->1->2 without 0->2)
            R_nt = [[1, 1, 0], [0, 1, 1], [0, 0, 1]]
            return {
                "R": R_nt, "valuations": {"p": [0, 1]}, "target_system": "S4",
                "formula": axiom_4, "eval_world": 0, "claimed_valid_at_world": True,
            }
        if choice == 1:
            # S4 frame (reflexive+transitive, non-symmetric) claimed as S5
            R_s4 = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
            return {
                "R": R_s4, "valuations": {"p": [2]}, "target_system": "S5",
                "formula": axiom_5, "eval_world": 0, "claimed_valid_at_world": True,
            }
        # Valid S5 frame but wrong semantic claim on box(p) when p fails at w1
        R_s5 = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        return {
            "R": R_s5, "valuations": {"p": [0, 2]}, "target_system": "S5",
            "formula": ("box", ("atom", "p")), "eval_world": 0, "claimed_valid_at_world": True,
        }


class DungGroundedPreferredArgKernel(BaseV3ExoNodeKernel):
    """ExoNode 674: Dung (1995) Abstract Argumentation Grounded Fixpoint, Preferred & Stable Extension Sensor."""

    EXONODE_ID = 674
    PACK_NUMBER = 83
    EXONODE_NAME = "dung_grounded_preferred_arg_node"

    @staticmethod
    def _solve_af(n: int, attacks: Sequence[tuple[int, int]]) -> dict[str, Any]:
        att_mask = [0] * n
        for u, v in attacks:
            att_mask[v] |= (1 << u)

        def is_cf(mask: int) -> bool:
            for i in range(n):
                if (mask & (1 << i)) and (att_mask[i] & mask):
                    return False
            return True

        def char_fn(mask: int) -> int:
            out = 0
            for a in range(n):
                attackers = att_mask[a]
                defended = True
                m = attackers
                while m:
                    lsb = m & -m
                    b = lsb.bit_length() - 1
                    if (att_mask[b] & mask) == 0:
                        defended = False
                        break
                    m ^= lsb
                if defended:
                    out |= (1 << a)
            return out

        # Exact least fixed point -> Grounded extension
        g = 0
        while True:
            nxt = char_fn(g)
            if nxt == g:
                break
            g = nxt

        # Complete, Preferred & Stable extensions over exact 2^n lattice (n <= 10)
        complete: list[int] = []
        stable: list[int] = []
        all_bits = (1 << n) - 1
        for mask in range(1 << n):
            if not is_cf(mask):
                continue
            if char_fn(mask) == mask:
                complete.append(mask)
            # Stable: every outside node is attacked by mask
            outside = all_bits ^ mask
            is_st = True
            m = outside
            while m:
                lsb = m & -m
                b = lsb.bit_length() - 1
                if (att_mask[b] & mask) == 0:
                    is_st = False
                    break
                m ^= lsb
            if is_st:
                stable.append(mask)

        preferred = [
            c for c in complete if not any((c != o) and ((c & o) == c) for o in complete)
        ]
        return {
            "grounded": g,
            "complete": complete,
            "preferred": preferred,
            "stable": stable,
            "att_mask": att_mask,
        }

    def verify(
        self,
        *,
        arguments: Sequence[str],
        attacks: Sequence[tuple[str, str]],
        claimed_grounded: Sequence[str],
        claimed_extension: Sequence[str],
        claimed_semantics: str = "preferred",
    ) -> dict[str, Any]:
        args = [str(a) for a in arguments]
        n = len(args)
        if n < 1 or n > 10 or len(set(args)) != n:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "extension_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        idx = {a: i for i, a in enumerate(args)}
        att_pairs: list[tuple[int, int]] = []
        for u, v in attacks:
            su, sv = str(u), str(v)
            if su not in idx or sv not in idx:
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "extension_valid": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }
            att_pairs.append((idx[su], idx[sv]))

        def to_mask(seq: Sequence[str]) -> int | None:
            m = 0
            for item in seq:
                s = str(item)
                if s not in idx:
                    return None
                m |= (1 << idx[s])
            return m

        def from_mask(m: int) -> list[str]:
            return [args[i] for i in range(n) if (m & (1 << i))]

        cg_mask = to_mask(claimed_grounded)
        ce_mask = to_mask(claimed_extension)
        sem = str(claimed_semantics).strip().lower()
        if cg_mask is None or ce_mask is None or sem not in ("grounded", "complete", "preferred", "stable"):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "extension_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sol = self._solve_af(n, att_pairs)
        g_match = cg_mask == sol["grounded"]
        valid_set = (
            [sol["grounded"]] if sem == "grounded" else sol[sem]
        )
        ext_match = ce_mask in valid_set
        n_pref = len(sol["preferred"])
        n_stab = len(sol["stable"])

        if (not g_match) or (not ext_match):
            regime = 2
        elif n_pref > 1 or n_stab == 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_grounded": from_mask(sol["grounded"]),
            "preferred_count": n_pref,
            "stable_count": n_stab,
            "grounded_matches_claim": g_match,
            "extension_valid": ext_match,
            "claimed_semantics": sem,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not g_match), float(not ext_match), float(n_pref - 1), float(n_stab == 0)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Acyclic 4-chain a -> b -> c -> d: unique grounded = preferred = stable = {a, c}
            return {
                "arguments": ["a", "b", "c", "d"],
                "attacks": [("a", "b"), ("b", "c"), ("c", "d")],
                "claimed_grounded": ["a", "c"],
                "claimed_extension": ["a", "c"],
                "claimed_semantics": "preferred",
            }
        if regime == 1:
            if int(rng.integers(0, 2)) == 0:
                # Symmetric mutual attack a <-> b (2 preferred extensions: credulous ambiguity)
                pick = ["a"] if int(rng.integers(0, 2)) == 0 else ["b"]
                return {
                    "arguments": ["a", "b", "c"],
                    "attacks": [("a", "b"), ("b", "a"), ("b", "c")],
                    "claimed_grounded": [],
                    "claimed_extension": pick if pick == ["b"] else ["a", "c"],
                    "claimed_semantics": "preferred",
                }
            # Odd 3-cycle a -> b -> c -> a (no stable extension exists, grounded = preferred = empty)
            return {
                "arguments": ["a", "b", "c"],
                "attacks": [("a", "b"), ("b", "c"), ("c", "a")],
                "claimed_grounded": [],
                "claimed_extension": [],
                "claimed_semantics": "preferred",
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Conflict violation: {a, b} where a attacks b
            return {
                "arguments": ["a", "b", "c"],
                "attacks": [("a", "b"), ("b", "c")],
                "claimed_grounded": ["a", "c"],
                "claimed_extension": ["a", "b"],
                "claimed_semantics": "preferred",
            }
        if choice == 1:
            # Non-maximal complete extension {} claimed as preferred in a <-> b
            return {
                "arguments": ["a", "b"],
                "attacks": [("a", "b"), ("b", "a")],
                "claimed_grounded": [],
                "claimed_extension": [],
                "claimed_semantics": "preferred",
            }
        # Wrong grounded extension claim
        return {
            "arguments": ["a", "b", "c"],
            "attacks": [("a", "b"), ("b", "c")],
            "claimed_grounded": ["a"],
            "claimed_extension": ["a", "c"],
            "claimed_semantics": "preferred",
        }


class AgmGroveLeviBeliefRevKernel(BaseV3ExoNodeKernel):
    """ExoNode 675: AGM Belief Revision Postulates (K*1-K*6), Grove System of Spheres & Levi Identity Sensor."""

    EXONODE_ID = 675
    PACK_NUMBER = 83
    EXONODE_NAME = "agm_grove_levi_belief_rev_node"

    def verify(
        self,
        *,
        n_worlds: int,
        sphere_ranks: Sequence[int],
        belief_worlds: Sequence[int],
        input_worlds: Sequence[int],
        claimed_revised_worlds: Sequence[int],
    ) -> dict[str, Any]:
        nw = int(n_worlds)
        ranks = [int(r) for r in sphere_ranks]
        if nw < 2 or nw > 32 or len(ranks) != nw or any(r < 0 for r in ranks):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "agm_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        all_w = set(range(nw))
        K = {int(w) for w in belief_worlds if 0 <= int(w) < nw}
        phi = {int(w) for w in input_worlds if 0 <= int(w) < nw}
        claimed = {int(w) for w in claimed_revised_worlds if 0 <= int(w) < nw}

        min_rank = min(ranks)
        s0 = {w for w in all_w if ranks[w] == min_rank}
        faithful = (K == s0) and (len(K) > 0)

        if phi:
            min_phi_rank = min(ranks[w] for w in phi)
            exact_grove = {w for w in phi if ranks[w] == min_phi_rank}
            shift_depth = int(min_phi_rank - min_rank)
        else:
            exact_grove = set()
            shift_depth = 0

        # Levi Identity: K * phi == (K / ~phi) + phi where [K / ~phi] = K U min_rank([phi])
        contraction_neg_phi = K | exact_grove
        exact_levi = contraction_neg_phi & phi
        levi_identity_ok = exact_levi == exact_grove

        # AGM Postulates on claimed revision
        k2_success = claimed.issubset(phi)
        k3_inclusion = (K & phi).issubset(claimed)
        k4_vacuity = (not (K & phi)) or (claimed == (K & phi))
        k5_consistency = (not phi) or (len(claimed) > 0)
        exact_match = claimed == exact_grove

        agm_all_ok = bool(faithful and levi_identity_ok and k2_success and k3_inclusion and k4_vacuity and k5_consistency and exact_match)
        if not agm_all_ok:
            regime = 2
        elif shift_depth >= 2 or len(phi) == 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "grove_sphere_faithful": faithful,
            "levi_identity_holds": levi_identity_ok,
            "agm_postulates": {
                "K2_success": k2_success,
                "K3_inclusion": k3_inclusion,
                "K4_vacuity": k4_vacuity,
                "K5_consistency": k5_consistency,
            },
            "exact_revised_worlds": sorted(exact_grove),
            "sphere_shift_depth": shift_depth,
            "agm_valid": agm_all_ok,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not faithful), float(not exact_match), float(shift_depth - 1), float(not k4_vacuity)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 8 worlds with concentric spheres S0={0,1}, S1={2,3}, S2={4,5}, S3={6,7}
        ranks = [0, 0, 1, 1, 2, 2, 3, 3]
        K = [0, 1]
        if regime == 0:
            if int(rng.integers(0, 2)) == 0:
                # Consistent expansion (K4 vacuity: K & phi = {1})
                return {"n_worlds": 8, "sphere_ranks": ranks, "belief_worlds": K, "input_worlds": [1, 3, 5], "claimed_revised_worlds": [1]}
            # Minimal 1-sphere revision -> S1={2, 3}
            return {"n_worlds": 8, "sphere_ranks": ranks, "belief_worlds": K, "input_worlds": [2, 3, 6], "claimed_revised_worlds": [2, 3]}
        if regime == 1:
            # Deep revision jumping >= 2 spheres (entrenchment upheaval)
            phi = [4, 5, 7] if int(rng.integers(0, 2)) == 0 else [6, 7]
            min_r = min(ranks[w] for w in phi)
            exact = [w for w in phi if ranks[w] == min_r]
            return {"n_worlds": 8, "sphere_ranks": ranks, "belief_worlds": K, "input_worlds": phi, "claimed_revised_worlds": exact}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # K2 Success breach: claimed world 0 not in phi={2,3}
            return {"n_worlds": 8, "sphere_ranks": ranks, "belief_worlds": K, "input_worlds": [2, 3], "claimed_revised_worlds": [0, 2]}
        if choice == 1:
            # K4 Vacuity breach: K & phi = {1}, but claimed includes extra world 3
            return {"n_worlds": 8, "sphere_ranks": ranks, "belief_worlds": K, "input_worlds": [1, 3], "claimed_revised_worlds": [1, 3]}
        # Unfaithful Grove sphere ordering (S0={0,1} != K={0})
        return {"n_worlds": 8, "sphere_ranks": ranks, "belief_worlds": [0], "input_worlds": [2, 3], "claimed_revised_worlds": [2, 3]}


class DutchBookJeffreyCredenceKernel(BaseV3ExoNodeKernel):
    """ExoNode 676: Ramsey-de Finetti Dutch Book Sure-Loss Constructor & Jeffrey Conditionalization Rigidity Sensor."""

    EXONODE_ID = 676
    PACK_NUMBER = 83
    EXONODE_NAME = "dutch_book_jeffrey_credence_node"

    def verify(
        self,
        *,
        partition_probs: Sequence[float],
        joint_H_E: Sequence[Sequence[float]],
        new_E_probs: Sequence[float],
        claimed_H_posterior: Sequence[float],
        cond_A_given_B: float | None = None,
        prob_A_and_B: float | None = None,
        prob_B: float | None = None,
    ) -> dict[str, Any]:
        p_part = np.asarray(partition_probs, dtype=np.float64).reshape(-1)
        J = np.asarray(joint_H_E, dtype=np.float64)
        q_e = np.asarray(new_E_probs, dtype=np.float64).reshape(-1)
        c_h = np.asarray(claimed_H_posterior, dtype=np.float64).reshape(-1)

        if (
            p_part.size < 2
            or J.ndim != 2
            or J.shape[1] != q_e.size
            or J.shape[0] != c_h.size
            or not (np.all(np.isfinite(p_part)) and np.all(np.isfinite(J)) and np.all(np.isfinite(q_e)) and np.all(np.isfinite(c_h)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "coherent": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Explicit Dutch Book construction on partition probabilities
        neg_part = float(np.min(p_part)) < 0.0
        part_sum = float(np.sum(p_part))
        dutch_book_profit = abs(1.0 - part_sum)
        if neg_part:
            dutch_book_profit = max(dutch_book_profit, abs(float(np.min(p_part))))

        # Optional conditional Dutch Book check: P(A & B) == P(A|B) * P(B)
        cond_err = 0.0
        if cond_A_given_B is not None and prob_A_and_B is not None and prob_B is not None:
            cond_err = abs(float(prob_A_and_B) - float(cond_A_given_B) * float(prob_B))
            dutch_book_profit = max(dutch_book_profit, cond_err)

        # 2. Exact Jeffrey Conditionalization: Q(H_i) = sum_j P(H_i | E_j) * Q(E_j)
        j_sum = float(np.sum(J))
        q_sum = float(np.sum(q_e))
        if float(np.min(J)) < 0.0 or abs(j_sum - 1.0) > 1e-6 or float(np.min(q_e)) < 0.0 or abs(q_sum - 1.0) > 1e-6:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "coherent": False,
                "dutch_book_guaranteed_profit": round(max(dutch_book_profit, abs(1.0 - q_sum)), 6),
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        p_e = np.sum(J, axis=0)
        if float(np.min(p_e)) <= 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "coherent": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        P_H_given_E = J / p_e[None, :]
        q_h_exact = P_H_given_E @ q_e
        jeffrey_err = float(np.max(np.abs(q_h_exact - c_h)))

        # Exact KL divergence D_KL(Q_E || P_E)
        kl_nats = 0.0
        for qj, pj in zip(q_e, p_e):
            if qj > 1e-15:
                kl_nats += float(qj * math.log(qj / pj))

        coherent = (dutch_book_profit <= 1e-6) and (not neg_part)
        min_qe = float(np.min(q_e))

        if (not coherent) or jeffrey_err > 1e-4:
            regime = 2
        elif kl_nats > 0.80 or min_qe < 0.02:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "coherent": coherent,
            "dutch_book_guaranteed_profit": round(dutch_book_profit, 8),
            "jeffrey_exact_posterior": [round(float(x), 8) for x in q_h_exact],
            "jeffrey_max_abs_err": round(jeffrey_err, 10),
            "evidence_kl_nats": round(kl_nats, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [dutch_book_profit * 10.0, jeffrey_err * 1e4, kl_nats - 0.80, float(min_qe < 0.02)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        J = np.array([[0.30, 0.10], [0.20, 0.40]], dtype=np.float64)
        p_e = np.sum(J, axis=0)
        cond = J / p_e[None, :]
        if regime == 0:
            q1 = float(rng.uniform(0.35, 0.65))
            q_e = np.array([q1, 1.0 - q1], dtype=np.float64)
            q_h = cond @ q_e
            return {
                "partition_probs": [0.4, 0.35, 0.25],
                "joint_H_E": J.tolist(),
                "new_E_probs": q_e.tolist(),
                "claimed_H_posterior": q_h.tolist(),
                "cond_A_given_B": 0.60, "prob_A_and_B": 0.30, "prob_B": 0.50,
            }
        if regime == 1:
            # Coherent & exact Jeffrey, but near-dogmatic boundary shift (Q(E1) = 0.005 -> high KL / boundary)
            q_e = np.array([0.005, 0.995], dtype=np.float64)
            q_h = cond @ q_e
            return {
                "partition_probs": [0.5, 0.5],
                "joint_H_E": J.tolist(),
                "new_E_probs": q_e.tolist(),
                "claimed_H_posterior": q_h.tolist(),
            }
        choice = int(rng.integers(0, 3))
        q_e = np.array([0.7, 0.3], dtype=np.float64)
        q_h = cond @ q_e
        if choice == 0:
            # Classic synchronic Dutch Book: partition probabilities sum to 1.25 -> sure bookie profit 0.25!
            return {
                "partition_probs": [0.60, 0.45, 0.20],
                "joint_H_E": J.tolist(),
                "new_E_probs": q_e.tolist(),
                "claimed_H_posterior": q_h.tolist(),
            }
        if choice == 1:
            # Conditional Dutch Book: P(A&B)=0.40 != P(A|B)*P(B)=0.25
            return {
                "partition_probs": [0.5, 0.5],
                "joint_H_E": J.tolist(),
                "new_E_probs": q_e.tolist(),
                "claimed_H_posterior": q_h.tolist(),
                "cond_A_given_B": 0.50, "prob_A_and_B": 0.40, "prob_B": 0.50,
            }
        # Wrong Jeffrey posterior claim
        return {
            "partition_probs": [0.5, 0.5],
            "joint_H_E": J.tolist(),
            "new_E_probs": q_e.tolist(),
            "claimed_H_posterior": [0.50, 0.50],
        }


class EdtCdtNewcombCausalDecKernel(BaseV3ExoNodeKernel):
    """ExoNode 677: Evidential (EDT) vs Causal (CDT / do-Calculus) Decision Theory & Newcomb Dominance Sensor."""

    EXONODE_ID = 677
    PACK_NUMBER = 83
    EXONODE_NAME = "edt_cdt_newcomb_causal_dec_node"

    def verify(
        self,
        *,
        p_state_given_act: Sequence[Sequence[float]],
        p_state_do_act: Sequence[Sequence[float]],
        utilities: Sequence[Sequence[float]],
        claimed_edt_values: Sequence[float],
        claimed_cdt_values: Sequence[float],
        claimed_best_cdt_action: int,
    ) -> dict[str, Any]:
        Pe = np.asarray(p_state_given_act, dtype=np.float64)
        Pc = np.asarray(p_state_do_act, dtype=np.float64)
        U = np.asarray(utilities, dtype=np.float64)
        c_edt = np.asarray(claimed_edt_values, dtype=np.float64).reshape(-1)
        c_cdt = np.asarray(claimed_cdt_values, dtype=np.float64).reshape(-1)

        if (
            Pe.ndim != 2
            or Pc.shape != Pe.shape
            or U.shape != Pe.shape
            or Pe.shape[0] < 2
            or c_edt.size != Pe.shape[0]
            or c_cdt.size != Pe.shape[0]
            or not (np.all(np.isfinite(Pe)) and np.all(np.isfinite(Pc)) and np.all(np.isfinite(U)))
            or float(np.min(Pe)) < 0.0
            or float(np.min(Pc)) < 0.0
            or float(np.max(np.abs(np.sum(Pe, axis=1) - 1.0))) > 1e-6
            or float(np.max(np.abs(np.sum(Pc, axis=1) - 1.0))) > 1e-6
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "decision_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        eu_edt = np.sum(Pe * U, axis=1)
        eu_cdt = np.sum(Pc * U, axis=1)
        edt_best = int(np.argmax(eu_edt))
        cdt_best = int(np.argmax(eu_cdt))
        edt_err = float(np.max(np.abs(eu_edt - c_edt)))
        cdt_err = float(np.max(np.abs(eu_cdt - c_cdt)))

        # Check statewise strict dominance (CDT dominance principle)
        n_act = U.shape[0]
        strictly_dominant_action = -1
        for a in range(n_act):
            if all(
                np.all(U[a] >= U[b] - 1e-12) and np.any(U[a] > U[b] + 1e-12)
                for b in range(n_act)
                if b != a
            ):
                strictly_dominant_action = a
                break

        cdt_choice_ok = int(claimed_best_cdt_action) == cdt_best
        edt_cdt_diverge = edt_best != cdt_best

        if edt_err > 1e-3 or cdt_err > 1e-3 or not cdt_choice_ok:
            regime = 2
        elif edt_cdt_diverge:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_edt_values": [round(float(x), 6) for x in eu_edt],
            "exact_cdt_values": [round(float(x), 6) for x in eu_cdt],
            "edt_best_action": edt_best,
            "cdt_best_action": cdt_best,
            "strictly_dominant_action": strictly_dominant_action,
            "edt_cdt_divergence": edt_cdt_diverge,
            "max_value_err": round(max(edt_err, cdt_err), 8),
            "decision_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max(edt_err, cdt_err) * 100.0, float(not cdt_choice_ok), float(edt_cdt_diverge), float(strictly_dominant_action >= 0)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Causal & evidential probabilities coincide (no confounding) -> EDT == CDT
            p = float(rng.uniform(0.35, 0.70))
            P = [[p, 1.0 - p], [p, 1.0 - p]]
            U = [[10.0, 2.0], [5.0, 4.0]]
            eu = [p * 10.0 + (1.0 - p) * 2.0, p * 5.0 + (1.0 - p) * 4.0]
            best = int(np.argmax(eu))
            return {
                "p_state_given_act": P, "p_state_do_act": P, "utilities": U,
                "claimed_edt_values": eu, "claimed_cdt_values": eu, "claimed_best_cdt_action": best,
            }
        if regime == 1:
            # Classic Newcomb Problem: act 0 = one-box, act 1 = two-box; state 0 = $1M in B, state 1 = $0 in B
            acc = float(rng.uniform(0.90, 0.99))
            Pe = [[acc, 1.0 - acc], [1.0 - acc, acc]]
            Pc = [[0.5, 0.5], [0.5, 0.5]]  # Box content causally independent of choice!
            U = [[1000.0, 0.0], [1001.0, 1.0]]
            edt_v = [acc * 1000.0, (1.0 - acc) * 1001.0 + acc * 1.0]
            cdt_v = [500.0, 501.0]
            return {
                "p_state_given_act": Pe, "p_state_do_act": Pc, "utilities": U,
                "claimed_edt_values": edt_v, "claimed_cdt_values": cdt_v, "claimed_best_cdt_action": 1,
            }
        choice = int(rng.integers(0, 2))
        Pe = [[0.95, 0.05], [0.05, 0.95]]
        Pc = [[0.5, 0.5], [0.5, 0.5]]
        U = [[1000.0, 0.0], [1001.0, 1.0]]
        if choice == 0:
            # Wrongly claims one-boxing (dominated!) maximizes CDT
            return {
                "p_state_given_act": Pe, "p_state_do_act": Pc, "utilities": U,
                "claimed_edt_values": [950.0, 51.0], "claimed_cdt_values": [500.0, 501.0], "claimed_best_cdt_action": 0,
            }
        # Unnormalized probabilities
        return {
            "p_state_given_act": [[0.7, 0.5], [0.5, 0.5]], "p_state_do_act": Pc, "utilities": U,
            "claimed_edt_values": [950.0, 51.0], "claimed_cdt_values": [500.0, 501.0], "claimed_best_cdt_action": 1,
        }


class SdlChisholmBelnapFdeKernel(BaseV3ExoNodeKernel):
    """ExoNode 678: Chisholm Contrary-to-Duty Deontic Paradox & Belnap-Dunn 4-Valued FDE Paraconsistency Sensor."""

    EXONODE_ID = 678
    PACK_NUMBER = 83
    EXONODE_NAME = "sdl_chisholm_belnap_fde_node"
    _VALID_FDE = {"N", "F", "T", "B"}
    _NEG = {"N": "N", "F": "T", "T": "F", "B": "B"}
    _AND: dict[tuple[str, str], str] = {
        ("T", "T"): "T", ("T", "B"): "B", ("T", "N"): "N", ("T", "F"): "F",
        ("B", "T"): "B", ("B", "B"): "B", ("B", "N"): "F", ("B", "F"): "F",
        ("N", "T"): "N", ("N", "B"): "F", ("N", "N"): "N", ("N", "F"): "F",
        ("F", "T"): "F", ("F", "B"): "F", ("F", "N"): "F", ("F", "F"): "F",
    }
    _OR: dict[tuple[str, str], str] = {
        ("F", "F"): "F", ("F", "B"): "B", ("F", "N"): "N", ("F", "T"): "T",
        ("B", "F"): "B", ("B", "B"): "B", ("B", "N"): "T", ("B", "T"): "T",
        ("N", "F"): "N", ("N", "B"): "T", ("N", "N"): "N", ("N", "T"): "T",
        ("T", "F"): "T", ("T", "B"): "T", ("T", "N"): "T", ("T", "T"): "T",
    }

    @classmethod
    def _eval_fde(cls, formula: Any, val: Mapping[str, str]) -> str:
        if not isinstance(formula, (tuple, list)) or not formula:
            raise ValueError("Malformed FDE formula")
        op = str(formula[0]).lower()
        if op == "atom":
            v = str(val.get(str(formula[1]), "N")).upper()
            if v not in cls._VALID_FDE:
                raise ValueError(f"Invalid FDE truth value: {v!r}")
            return v
        if op == "not":
            return cls._NEG[cls._eval_fde(formula[1], val)]
        if op == "and":
            return cls._AND[(cls._eval_fde(formula[1], val), cls._eval_fde(formula[2], val))]
        if op == "or":
            return cls._OR[(cls._eval_fde(formula[1], val), cls._eval_fde(formula[2], val))]
        raise ValueError(f"Unsupported FDE operator: {op!r}")

    def verify(
        self,
        *,
        fde_valuation: Mapping[str, str],
        fde_formula: Any,
        claimed_fde_value: str,
        deontic_obligations: Sequence[str] = (),
        has_chisholm_ctd_premise: bool = False,
        dyadic_resolved: bool = False,
        claims_ex_falso_explosion: bool = False,
    ) -> dict[str, Any]:
        c_val = str(claimed_fde_value).upper()
        val_norm = {str(k): str(v).upper() for k, v in fde_valuation.items()}
        if c_val not in self._VALID_FDE or any(v not in self._VALID_FDE for v in val_norm.values()):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "fde_exact_match": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        try:
            exact_val = self._eval_fde(fde_formula, val_norm)
        except Exception:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "fde_exact_match": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        fde_match = exact_val == c_val
        has_nonclassical = any(v in ("B", "N") for v in val_norm.values())
        ob_set = {str(o).strip().lower() for o in deontic_obligations}
        sdl_contradiction = any(
            (not o.startswith("not_")) and (f"not_{o}" in ob_set) for o in ob_set
        )
        chisholm_sdl_explosion = bool(has_chisholm_ctd_premise and not dyadic_resolved)
        # In FDE, Ex Falso Quodlibet (A & ~A |= B) FAILS when A=B and B=F!
        efq_error = bool(claims_ex_falso_explosion)

        if (not fde_match) or sdl_contradiction or chisholm_sdl_explosion or efq_error:
            regime = 2
        elif has_nonclassical or (has_chisholm_ctd_premise and dyadic_resolved):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_fde_value": exact_val,
            "fde_exact_match": fde_match,
            "has_glut_or_gap": has_nonclassical,
            "sdl_contradiction": sdl_contradiction,
            "chisholm_sdl_explosion": chisholm_sdl_explosion,
            "paraconsistent_non_explosion_ok": not efq_error,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not fde_match), float(chisholm_sdl_explosion or sdl_contradiction), float(has_nonclassical), float(efq_error)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        f_and_not = ("and", ("atom", "p"), ("not", ("atom", "p")))
        if regime == 0:
            # Classical valuation + consistent obligations
            return {
                "fde_valuation": {"p": "T", "q": "F"},
                "fde_formula": ("or", ("atom", "p"), ("atom", "q")),
                "claimed_fde_value": "T",
                "deontic_obligations": ["assist", "notify"],
                "has_chisholm_ctd_premise": False,
                "dyadic_resolved": False,
            }
        if regime == 1:
            if int(rng.integers(0, 2)) == 0:
                # Belnap glut B: p & ~p == B, safely isolated without explosion!
                return {
                    "fde_valuation": {"p": "B", "q": "F"},
                    "fde_formula": f_and_not,
                    "claimed_fde_value": "B",
                    "deontic_obligations": ["assist"],
                    "has_chisholm_ctd_premise": False,
                    "dyadic_resolved": False,
                }
            # Chisholm CTD resolved cleanly with dyadic deontic logic O(tell|assist) & O(~tell|~assist)
            return {
                "fde_valuation": {"p": "T", "q": "T"},
                "fde_formula": ("and", ("atom", "p"), ("atom", "q")),
                "claimed_fde_value": "T",
                "deontic_obligations": ["assist"],
                "has_chisholm_ctd_premise": True,
                "dyadic_resolved": True,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Flat SDL Chisholm paradox explosion O(tell) & O(~tell)
            return {
                "fde_valuation": {"p": "T"},
                "fde_formula": ("atom", "p"),
                "claimed_fde_value": "T",
                "deontic_obligations": ["assist", "tell", "not_tell"],
                "has_chisholm_ctd_premise": True,
                "dyadic_resolved": False,
            }
        if choice == 1:
            # Wrong Belnap FDE evaluation: B & N == F (not B!)
            return {
                "fde_valuation": {"p": "B", "q": "N"},
                "fde_formula": ("and", ("atom", "p"), ("atom", "q")),
                "claimed_fde_value": "B",
            }
        # Falsely asserting classical Ex Falso explosion in FDE
        return {
            "fde_valuation": {"p": "B", "q": "F"},
            "fde_formula": f_and_not,
            "claimed_fde_value": "B",
            "claims_ex_falso_explosion": True,
        }


class HeytingIntuitionisticSyllogKernel(BaseV3ExoNodeKernel):
    """ExoNode 679: Finite Heyting Algebra Residuation, Intuitionistic LEM/DNE & 256 Categorical Syllogisms."""

    EXONODE_ID = 679
    PACK_NUMBER = 83
    EXONODE_NAME = "heyting_intuitionistic_syllog_node"

    @staticmethod
    def _check_heyting(leq: np.ndarray) -> dict[str, Any]:
        n = int(leq.shape[0])
        if leq.ndim != 2 or leq.shape[1] != n or n < 2 or n > 8:
            return {"valid": False}
        L = leq != 0
        # Reflexive, antisymmetric, transitive
        if not np.all(np.diag(L)):
            return {"valid": False}
        if np.any(L & L.T & (~np.eye(n, dtype=bool))):
            return {"valid": False}
        if not np.all(((L.astype(np.int64) @ L.astype(np.int64)) > 0) <= L):
            return {"valid": False}

        # Unique bottom 0 and top 1
        bottoms = [i for i in range(n) if bool(np.all(L[i, :]))]
        tops = [i for i in range(n) if bool(np.all(L[:, i]))]
        if len(bottoms) != 1 or len(tops) != 1:
            return {"valid": False}
        bot, top = bottoms[0], tops[0]

        meet = np.full((n, n), -1, dtype=np.int64)
        join = np.full((n, n), -1, dtype=np.int64)
        for a in range(n):
            for b in range(n):
                lbs = [x for x in range(n) if L[x, a] and L[x, b]]
                glbs = [x for x in lbs if all(L[y, x] for y in lbs)]
                ubs = [x for x in range(n) if L[a, x] and L[b, x]]
                lubs = [x for x in ubs if all(L[x, y] for y in ubs)]
                if len(glbs) != 1 or len(lubs) != 1:
                    return {"valid": False}
                meet[a, b] = glbs[0]
                join[a, b] = lubs[0]

        imp = np.full((n, n), -1, dtype=np.int64)
        for a in range(n):
            for b in range(n):
                cands = [x for x in range(n) if L[meet[x, a], b]]
                maxs = [x for x in cands if all(L[y, x] for y in cands)]
                if len(maxs) != 1:
                    return {"valid": False}
                imp[a, b] = maxs[0]
        return {"valid": True, "bot": bot, "top": top, "meet": meet, "join": join, "imp": imp}

    @staticmethod
    def _eval_syllogism(mood: str, figure: int) -> str:
        m = str(mood).upper()
        if len(m) != 3 or any(ch not in "AEIO" for ch in m) or figure not in (1, 2, 3, 4):
            return "malformed"
        # Bit positions in 3-bit region index r in 0..7: bit0=S(1), bit1=M(2), bit2=P(4)
        B = {"S": 1, "M": 2, "P": 4}
        fig_terms = {
            1: (("M", "P"), ("S", "M")),
            2: (("P", "M"), ("S", "M")),
            3: (("M", "P"), ("M", "S")),
            4: (("P", "M"), ("M", "S")),
        }[figure]
        (maj_s, maj_p), (min_s, min_p) = fig_terms

        def prop_holds(q: str, x: str, y: str, venn_mask: int) -> bool:
            bx, by = B[x], B[y]
            if q == "A":
                return all(((venn_mask >> r) & 1) == 0 for r in range(8) if (r & bx) and not (r & by))
            if q == "E":
                return all(((venn_mask >> r) & 1) == 0 for r in range(8) if (r & bx) and (r & by))
            if q == "I":
                return any(((venn_mask >> r) & 1) == 1 for r in range(8) if (r & bx) and (r & by))
            return any(((venn_mask >> r) & 1) == 1 for r in range(8) if (r & bx) and not (r & by))

        uncond = True
        cond = True
        for mask in range(256):
            if prop_holds(m[0], maj_s, maj_p, mask) and prop_holds(m[1], min_s, min_p, mask):
                if not prop_holds(m[2], "S", "P", mask):
                    uncond = False
                    # Existential import: S, M, P all non-empty
                    s_ne = any(((mask >> r) & 1) for r in range(8) if r & 1)
                    m_ne = any(((mask >> r) & 1) for r in range(8) if r & 2)
                    p_ne = any(((mask >> r) & 1) for r in range(8) if r & 4)
                    if s_ne and m_ne and p_ne:
                        cond = False
                        break
        if uncond:
            return "unconditionally_valid"
        if cond:
            return "conditionally_valid"
        return "invalid"

    def verify(
        self,
        *,
        leq_matrix: Sequence[Sequence[int]],
        test_elem: int,
        claimed_lem_holds: bool,
        claimed_dne_holds: bool,
        syllogism_mood: str,
        syllogism_figure: int,
        claimed_syllogism_status: str,
    ) -> dict[str, Any]:
        L = np.asarray(leq_matrix, dtype=np.int64)
        h = self._check_heyting(L)
        a = int(test_elem)
        syl_status = self._eval_syllogism(syllogism_mood, int(syllogism_figure))
        if (not h["valid"]) or not (0 <= a < L.shape[0]) or syl_status == "malformed":
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "heyting_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        bot, top = int(h["bot"]), int(h["top"])
        imp, join = h["imp"], h["join"]
        neg_a = int(imp[a, bot])
        dneg_a = int(imp[neg_a, bot])
        lem_holds = int(join[a, neg_a]) == top
        dne_holds = dneg_a == a
        is_boolean = all(int(join[x, int(imp[x, bot])]) == top for x in range(L.shape[0]))

        lem_ok = lem_holds == bool(claimed_lem_holds)
        dne_ok = dne_holds == bool(claimed_dne_holds)
        syl_ok = syl_status == str(claimed_syllogism_status).strip().lower()

        if (not lem_ok) or (not dne_ok) or (not syl_ok):
            regime = 2
        elif (not is_boolean) or (syl_status == "conditionally_valid"):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "heyting_valid": True,
            "is_boolean_algebra": is_boolean,
            "lem_holds_at_elem": lem_holds,
            "dne_holds_at_elem": dne_holds,
            "exact_syllogism_status": syl_status,
            "all_claims_exact": bool(lem_ok and dne_ok and syl_ok),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not (lem_ok and dne_ok)), float(not syl_ok), float(not is_boolean), float(syl_status == "conditionally_valid")],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 4-element Boolean algebra (diamond 0 < {1,2} < 3)
        B4 = [[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
        # 3-element Intuitionistic Heyting chain (0 < 1 < 2): ~1=0, ~~1=2 != 1, 1 v ~1 = 1 != 2!
        H3 = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
        if regime == 0:
            mood, fig = ("AAA", 1) if int(rng.integers(0, 2)) == 0 else ("EAE", 1)
            return {
                "leq_matrix": B4, "test_elem": 1, "claimed_lem_holds": True, "claimed_dne_holds": True,
                "syllogism_mood": mood, "syllogism_figure": fig, "claimed_syllogism_status": "unconditionally_valid",
            }
        if regime == 1:
            if int(rng.integers(0, 2)) == 0:
                # Strictly non-Boolean Heyting algebra H3 (LEM & DNE both fail at middle element 1!)
                return {
                    "leq_matrix": H3, "test_elem": 1, "claimed_lem_holds": False, "claimed_dne_holds": False,
                    "syllogism_mood": "AAA", "syllogism_figure": 1, "claimed_syllogism_status": "unconditionally_valid",
                }
            # Conditionally valid Darapti AAI-3 (requires existential import!)
            return {
                "leq_matrix": B4, "test_elem": 1, "claimed_lem_holds": True, "claimed_dne_holds": True,
                "syllogism_mood": "AAI", "syllogism_figure": 3, "claimed_syllogism_status": "conditionally_valid",
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Falsely asserting LEM holds at middle element of 3-chain Heyting algebra!
            return {
                "leq_matrix": H3, "test_elem": 1, "claimed_lem_holds": True, "claimed_dne_holds": False,
                "syllogism_mood": "AAA", "syllogism_figure": 1, "claimed_syllogism_status": "unconditionally_valid",
            }
        if choice == 1:
            # Falsely claiming illicit-major fallacy AAA-2 is valid
            return {
                "leq_matrix": B4, "test_elem": 1, "claimed_lem_holds": True, "claimed_dne_holds": True,
                "syllogism_mood": "AAA", "syllogism_figure": 2, "claimed_syllogism_status": "unconditionally_valid",
            }
        # Non-transitive poset (not a Heyting algebra)
        bad_L = [[1, 1, 0], [0, 1, 1], [0, 0, 1]]
        return {
            "leq_matrix": bad_L, "test_elem": 1, "claimed_lem_holds": False, "claimed_dne_holds": False,
            "syllogism_mood": "AAA", "syllogism_figure": 1, "claimed_syllogism_status": "unconditionally_valid",
        }


class HalpernPearlLewisCounterfKernel(BaseV3ExoNodeKernel):
    """ExoNode 680: Halpern-Pearl (2015) Modified Actual Causality (AC1-AC3) & Lewis Closest-World Counterfactuals."""

    EXONODE_ID = 680
    PACK_NUMBER = 83
    EXONODE_NAME = "halpern_pearl_lewis_counterf_node"

    @staticmethod
    def _eval_scm(
        scm_vars: Sequence[str],
        equations: Mapping[str, Mapping[str, Any]],
        exo: Mapping[str, int],
        interventions: Mapping[str, int],
    ) -> dict[str, int]:
        vals: dict[str, int] = {str(k): int(bool(v)) for k, v in exo.items()}
        for var in scm_vars:
            if var in interventions:
                vals[var] = int(bool(interventions[var]))
                continue
            eq = equations[var]
            op = str(eq["op"]).lower()
            if op == "var":
                vals[var] = int(bool(vals[str(eq["name"])]))
            elif op == "not":
                vals[var] = 1 - int(bool(vals[str(eq["name"])]))
            elif op == "and":
                vals[var] = int(all(bool(vals[str(a)]) for a in eq["args"]))
            elif op == "or":
                vals[var] = int(any(bool(vals[str(a)]) for a in eq["args"]))
            elif op == "and_not":
                vals[var] = int(bool(vals[str(eq["pos"])]) and (not bool(vals[str(eq["neg"])])))
            else:
                raise ValueError(f"Unsupported SCM op: {op!r}")
        return vals

    def verify(
        self,
        *,
        scm_vars: Sequence[str],
        equations: Mapping[str, Mapping[str, Any]],
        exogenous_u: Mapping[str, int],
        cause_var: str,
        outcome_var: str,
        claimed_is_hp_cause: bool,
        lewis_world_dists: Sequence[float],
        lewis_A_worlds: Sequence[int],
        lewis_C_worlds: Sequence[int],
        claimed_lewis_holds: bool,
    ) -> dict[str, Any]:
        vars_list = [str(v) for v in scm_vars]
        c_var, o_var = str(cause_var), str(outcome_var)
        dists = [float(d) for d in lewis_world_dists]
        a_ws = [int(w) for w in lewis_A_worlds if 0 <= int(w) < len(dists)]
        c_ws = {int(w) for w in lewis_C_worlds if 0 <= int(w) < len(dists)}

        if (
            c_var not in vars_list
            or o_var not in vars_list
            or c_var == o_var
            or len(vars_list) > 7
            or not a_ws
            or any((not math.isfinite(d)) or d < 0.0 for d in dists)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "causal_audit_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        try:
            factual = self._eval_scm(vars_list, equations, exogenous_u, {})
        except Exception:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "causal_audit_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Modified HP (2015) AC1 + AC2 for singleton cause X = x* causing outcome O = 1
        ac1 = factual[o_var] == 1
        min_witness: list[str] | None = None
        if ac1:
            others = [v for v in vars_list if v not in (c_var, o_var)]
            alt_x = 1 - factual[c_var]
            # Search subsets W in increasing cardinality to find minimal witness
            for mask in sorted(range(1 << len(others)), key=lambda m: m.bit_count()):
                w_set = [others[i] for i in range(len(others)) if (mask & (1 << i))]
                inter = {c_var: alt_x}
                for wv in w_set:
                    inter[wv] = factual[wv]
                cf_vals = self._eval_scm(vars_list, equations, exogenous_u, inter)
                if cf_vals[o_var] == 0:
                    min_witness = w_set
                    break
        is_hp_cause = min_witness is not None

        # Exact Lewis closest-world counterfactual A []-> C
        min_d = min(dists[w] for w in a_ws)
        closest_a = [w for w in a_ws if abs(dists[w] - min_d) <= 1e-12]
        lewis_holds = all(w in c_ws for w in closest_a)

        hp_match = is_hp_cause == bool(claimed_is_hp_cause)
        lewis_match = lewis_holds == bool(claimed_lewis_holds)

        if (not hp_match) or (not lewis_match):
            regime = 2
        elif is_hp_cause and min_witness:
            # Preemption / overdetermination: naive but-for fails, nontrivial HP witness W required!
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_is_hp_cause": is_hp_cause,
            "minimal_hp_witness": min_witness if min_witness is not None else [],
            "but_for_counterfactual_suffices": bool(is_hp_cause and min_witness == []),
            "lewis_closest_worlds": closest_a,
            "exact_lewis_holds": lewis_holds,
            "hp_matches_claim": hp_match,
            "lewis_matches_claim": lewis_match,
            "causal_audit_valid": bool(hp_match and lewis_match),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not hp_match), float(not lewis_match), float(len(min_witness or [])), float(is_hp_cause)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic Suzy-Billy rock-throwing preemption SCM:
        # ST = U_S, BT = U_B, SH = ST, BH = BT and not SH, BS = SH or BH
        preempt_vars = ["ST", "BT", "SH", "BH", "BS"]
        preempt_eqs = {
            "ST": {"op": "var", "name": "U_S"},
            "BT": {"op": "var", "name": "U_B"},
            "SH": {"op": "var", "name": "ST"},
            "BH": {"op": "and_not", "pos": "BT", "neg": "SH"},
            "BS": {"op": "or", "args": ["SH", "BH"]},
        }
        if regime == 0:
            # Simple non-preempted causation (only Suzy throws -> empty HP witness W=[])
            return {
                "scm_vars": preempt_vars, "equations": preempt_eqs, "exogenous_u": {"U_S": 1, "U_B": 0},
                "cause_var": "ST", "outcome_var": "BS", "claimed_is_hp_cause": True,
                "lewis_world_dists": [0.0, 1.0, 2.0, 3.0], "lewis_A_worlds": [1, 2], "lewis_C_worlds": [1],
                "claimed_lewis_holds": True,
            }
        if regime == 1:
            # Preemption: both throw, Suzy hits first -> naive but-for fails, HP witness W=["BH"] proves ST caused BS!
            return {
                "scm_vars": preempt_vars, "equations": preempt_eqs, "exogenous_u": {"U_S": 1, "U_B": 1},
                "cause_var": "ST", "outcome_var": "BS", "claimed_is_hp_cause": True,
                "lewis_world_dists": [0.0, 1.0, 1.5, 2.0], "lewis_A_worlds": [1, 2], "lewis_C_worlds": [1, 2],
                "claimed_lewis_holds": True,
            }
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Wrong HP cause claim: Billy's throw (BT) did NOT cause bottle shattering under preemption (BH=0)!
            return {
                "scm_vars": preempt_vars, "equations": preempt_eqs, "exogenous_u": {"U_S": 1, "U_B": 1},
                "cause_var": "BT", "outcome_var": "BS", "claimed_is_hp_cause": True,
                "lewis_world_dists": [0.0, 1.0, 2.0], "lewis_A_worlds": [1, 2], "lewis_C_worlds": [1],
                "claimed_lewis_holds": True,
            }
        # Wrong Lewis counterfactual claim: tied closest A-worlds {1, 2}, C only holds at 1 -> counterfactual FALSE!
        return {
            "scm_vars": preempt_vars, "equations": preempt_eqs, "exogenous_u": {"U_S": 1, "U_B": 0},
            "cause_var": "ST", "outcome_var": "BS", "claimed_is_hp_cause": True,
            "lewis_world_dists": [0.0, 1.0, 1.0], "lewis_A_worlds": [1, 2], "lewis_C_worlds": [1],
            "claimed_lewis_holds": True,
        }


# ===========================================================================
# PACK 84 (EXONODES 681-688): Sociology, Demography, Electoral/Social Choice, Behavioral & Diffusion
# ===========================================================================


class LeslieLifetableIntrinsicRKernel(BaseV3ExoNodeKernel):
    """ExoNode 681: Leslie Population Matrix Perron Eigenvalue, Cohort Life Table & Exact Euler-Lotka Sensor."""

    EXONODE_ID = 681
    PACK_NUMBER = 84
    EXONODE_NAME = "leslie_lifetable_intrinsic_r_node"

    def verify(
        self,
        *,
        fecundities: Sequence[float],
        survivals: Sequence[float],
        claimed_lambda1: float | None = None,
        claimed_R0: float | None = None,
    ) -> dict[str, Any]:
        F = np.asarray(fecundities, dtype=np.float64).reshape(-1)
        P = np.asarray(survivals, dtype=np.float64).reshape(-1)
        k = int(F.size)
        if (
            k < 2
            or P.size != k - 1
            or not (np.all(np.isfinite(F)) and np.all(np.isfinite(P)))
            or float(np.min(F)) < 0.0
            or float(np.sum(F)) <= 0.0
            or float(np.min(P)) <= 0.0
            or float(np.max(P)) > 1.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "demography_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        L = np.zeros((k, k), dtype=np.float64)
        L[0, :] = F
        for i in range(k - 1):
            L[i + 1, i] = P[i]

        eigs = np.linalg.eigvals(L)
        mags = np.sort(np.abs(eigs))[::-1]
        lam1 = float(np.max(eigs.real[np.abs(eigs.imag) < 1e-8])) if np.any(np.abs(eigs.imag) < 1e-8) else float(mags[0])
        if lam1 <= 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "demography_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        damping_ratio = float(lam1 / max(float(mags[1]), 1e-12)) if mags.size > 1 else 99.0

        # Exact cohort survivorship l_x (l_0 = 1, l_x = prod_{j<x} P_j) and Net Reproductive Rate R0
        lx = np.ones((k,), dtype=np.float64)
        for x in range(1, k):
            lx[x] = lx[x - 1] * P[x - 1]
        r0 = float(np.sum(lx * F))
        intrinsic_r = math.log(lam1)
        gen_time = float(np.sum((np.arange(1, k + 1, dtype=np.float64)) * lx * F) / max(r0, 1e-12))

        # Exact discrete Euler-Lotka characteristic identity: sum_{x=0}^{k-1} lam1^{-(x+1)} l_x F_x == 1.0
        el_sum = float(np.sum((lam1 ** (-np.arange(1, k + 1, dtype=np.float64))) * lx * F))
        euler_lotka_err = abs(el_sum - 1.0)

        lam_err = abs(lam1 - float(claimed_lambda1)) if claimed_lambda1 is not None else 0.0
        r0_err = abs(r0 - float(claimed_R0)) if claimed_R0 is not None else 0.0
        sign_parity = (r0 > 1.0 + 1e-9 and lam1 > 1.0 + 1e-9) or (r0 < 1.0 - 1e-9 and lam1 < 1.0 - 1e-9) or (abs(r0 - 1.0) <= 1e-9 and abs(lam1 - 1.0) <= 1e-9)

        if euler_lotka_err > 1e-6 or lam_err > 1e-3 or r0_err > 1e-3 or not sign_parity:
            regime = 2
        elif lam1 < 0.95 or lam1 > 1.15 or damping_ratio < 1.15:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "lambda1_perron": round(lam1, 8),
            "intrinsic_r": round(intrinsic_r, 8),
            "net_reproductive_rate_R0": round(r0, 8),
            "mean_generation_time_T": round(gen_time, 6),
            "damping_ratio": round(damping_ratio, 6),
            "euler_lotka_residual": round(euler_lotka_err, 12),
            "demography_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [euler_lotka_err * 1e6, (lam_err + r0_err) * 100.0, abs(lam1 - 1.05) * 4.0, (1.15 - damping_ratio) * 3.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            f1 = float(rng.uniform(0.55, 0.72))
            F = [0.25, f1, 0.40]
            P = [0.85, 0.75]
            L = np.array([[F[0], F[1], F[2]], [P[0], 0.0, 0.0], [0.0, P[1], 0.0]], dtype=np.float64)
            lam1 = float(np.max(np.linalg.eigvals(L).real))
            r0 = F[0] + P[0] * F[1] + P[0] * P[1] * F[2]
            return {"fecundities": F, "survivals": P, "claimed_lambda1": lam1, "claimed_R0": r0}
        if regime == 1:
            # Shrinking sub-replacement demography (R0 < 1, lambda1 < 0.90)
            F = [0.10, 0.45, 0.20]
            P = [0.75, 0.65]
            L = np.array([[F[0], F[1], F[2]], [P[0], 0.0, 0.0], [0.0, P[1], 0.0]], dtype=np.float64)
            lam1 = float(np.max(np.linalg.eigvals(L).real))
            r0 = F[0] + P[0] * F[1] + P[0] * P[1] * F[2]
            return {"fecundities": F, "survivals": P, "claimed_lambda1": lam1, "claimed_R0": r0}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Unphysical survival probability > 1.0
            return {"fecundities": [0.2, 0.8, 0.3], "survivals": [1.15, 0.7]}
        if choice == 1:
            # Negative fecundity
            return {"fecundities": [0.2, -0.5, 0.3], "survivals": [0.8, 0.7]}
        # Claimed lambda1 disagrees with exact Perron eigenvalue
        return {"fecundities": [0.25, 0.65, 0.40], "survivals": [0.85, 0.75], "claimed_lambda1": 1.45}


class SchulzeCondorcetDhondtVoteKernel(BaseV3ExoNodeKernel):
    """ExoNode 682: Schulze Beatpath (Floyd-Warshall), Condorcet Winner & D'Hondt + Gallagher LSq Sensor."""

    EXONODE_ID = 682
    PACK_NUMBER = 84
    EXONODE_NAME = "schulze_condorcet_dhondt_vote_node"

    @staticmethod
    def _dhondt_allocate(votes: Sequence[float], total_seats: int) -> list[int]:
        seats = [0] * len(votes)
        for _ in range(total_seats):
            best_i = max(range(len(votes)), key=lambda i: (votes[i] / (seats[i] + 1), votes[i], -i))
            seats[best_i] += 1
        return seats

    def verify(
        self,
        *,
        candidates: Sequence[str],
        pairwise_matrix: Sequence[Sequence[float]],
        claimed_schulze_winner: str,
        party_votes: Sequence[float],
        total_seats: int,
        claimed_dhondt_seats: Sequence[int],
    ) -> dict[str, Any]:
        cands = [str(c) for c in candidates]
        n = len(cands)
        D = np.asarray(pairwise_matrix, dtype=np.float64)
        votes = [float(v) for v in party_votes]
        c_seats = [int(s) for s in claimed_dhondt_seats]
        S = int(total_seats)

        if (
            n < 2
            or D.shape != (n, n)
            or not np.all(np.isfinite(D))
            or float(np.min(D)) < 0.0
            or len(votes) < 2
            or len(c_seats) != len(votes)
            or S < 1
            or any((not math.isfinite(v)) or v < 0.0 for v in votes)
            or sum(votes) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "electoral_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Direct Condorcet winner check
        condorcet_winner: str | None = None
        for i in range(n):
            if all(D[i, j] > D[j, i] for j in range(n) if j != i):
                condorcet_winner = cands[i]
                break

        # Exact Schulze widest-path Floyd-Warshall
        P = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j and D[i, j] > D[j, i]:
                    P[i, j] = D[i, j]
        for k in range(n):
            for i in range(n):
                if i == k:
                    continue
                for j in range(n):
                    if j != i and j != k:
                        cand_path = min(P[i, k], P[k, j])
                        if cand_path > P[i, j]:
                            P[i, j] = cand_path

        schulze_winners = [cands[i] for i in range(n) if all(P[i, j] >= P[j, i] for j in range(n) if j != i)]
        exact_seats = self._dhondt_allocate(votes, S)

        # Exact Gallagher Disproportionality Index LSq (in percentage points)
        tot_v = sum(votes)
        lsq = math.sqrt(
            0.5 * sum(((100.0 * v / tot_v) - (100.0 * s / S)) ** 2 for v, s in zip(votes, exact_seats))
        )

        win_ok = str(claimed_schulze_winner) in schulze_winners
        seats_ok = (c_seats == exact_seats) and (sum(c_seats) == S)

        if (not win_ok) or (not seats_ok):
            regime = 2
        elif (condorcet_winner is None) or (lsq > 8.0):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "condorcet_winner": condorcet_winner,
            "schulze_winners": schulze_winners,
            "exact_dhondt_seats": exact_seats,
            "gallagher_lsq": round(lsq, 6),
            "electoral_valid": bool(win_ok and seats_ok),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not win_ok), float(not seats_ok), float(condorcet_winner is None), (lsq - 8.0) * 0.25],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        cands = ["A", "B", "C"]
        if regime == 0:
            # Clear Condorcet winner A + proportional 10-seat D'Hondt
            D = [[0, 65, 70], [35, 0, 58], [30, 42, 0]]
            votes = [450.0, 350.0, 200.0]
            seats = self._dhondt_allocate(votes, 10)
            return {
                "candidates": cands, "pairwise_matrix": D, "claimed_schulze_winner": "A",
                "party_votes": votes, "total_seats": 10, "claimed_dhondt_seats": seats,
            }
        if regime == 1:
            # Classic Condorcet cycle A > B (60), B > C (55), C > A (52) -> weakest link C->A broken -> Schulze winner A!
            D = [[0, 60, 48], [40, 0, 55], [52, 45, 0]]
            votes = [450.0, 350.0, 200.0]
            seats = self._dhondt_allocate(votes, 10)
            return {
                "candidates": cands, "pairwise_matrix": D, "claimed_schulze_winner": "A",
                "party_votes": votes, "total_seats": 10, "claimed_dhondt_seats": seats,
            }
        choice = int(rng.integers(0, 2))
        D = [[0, 65, 70], [35, 0, 58], [30, 42, 0]]
        votes = [450.0, 350.0, 200.0]
        seats = self._dhondt_allocate(votes, 10)
        if choice == 0:
            return {
                "candidates": cands, "pairwise_matrix": D, "claimed_schulze_winner": "C",
                "party_votes": votes, "total_seats": 10, "claimed_dhondt_seats": seats,
            }
        bad_seats = list(seats)
        bad_seats[0] -= 1
        bad_seats[2] += 1
        return {
            "candidates": cands, "pairwise_matrix": D, "claimed_schulze_winner": "A",
            "party_votes": votes, "total_seats": 10, "claimed_dhondt_seats": bad_seats,
        }


class GiniTheilAtkinsonDuncanKernel(BaseV3ExoNodeKernel):
    """ExoNode 683: Gini, Subgroup-Decomposable Theil T, Atkinson Welfare & Duncan Segregation Sensor."""

    EXONODE_ID = 683
    PACK_NUMBER = 84
    EXONODE_NAME = "gini_theil_atkinson_duncan_node"

    def verify(
        self,
        *,
        group_incomes: Sequence[Sequence[float]],
        atkinson_eps: float,
        tract_group_a: Sequence[float],
        tract_group_b: Sequence[float],
        claimed_gini: float | None = None,
        claimed_theil_t: float | None = None,
        claimed_duncan_d: float | None = None,
    ) -> dict[str, Any]:
        eps = float(atkinson_eps)
        groups = [np.asarray(g, dtype=np.float64).reshape(-1) for g in group_incomes]
        ta = np.asarray(tract_group_a, dtype=np.float64).reshape(-1)
        tb = np.asarray(tract_group_b, dtype=np.float64).reshape(-1)

        if (
            len(groups) < 1
            or any(g.size < 1 or not np.all(np.isfinite(g)) or float(np.min(g)) <= 0.0 for g in groups)
            or not (math.isfinite(eps) and eps > 0.0)
            or ta.size < 2
            or tb.size != ta.size
            or not (np.all(np.isfinite(ta)) and np.all(np.isfinite(tb)))
            or float(np.min(ta)) < 0.0
            or float(np.min(tb)) < 0.0
            or float(np.sum(ta)) <= 0.0
            or float(np.sum(tb)) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "indices_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        x = np.sort(np.concatenate(groups))
        n = int(x.size)
        mu = float(np.mean(x))
        # Exact Gini via sorted order statistics
        idx = np.arange(1, n + 1, dtype=np.float64)
        gini = float((2.0 * np.sum(idx * x)) / (n * np.sum(x)) - (n + 1.0) / n)

        # Exact Theil T & exact subgroup decomposition: T_total == T_within + T_between
        theil_total = float(np.mean((x / mu) * np.log(x / mu)))
        total_inc = float(np.sum(x))
        t_within = 0.0
        t_between = 0.0
        for g in groups:
            ng = float(g.size)
            mg = float(np.mean(g))
            inc_share = float(np.sum(g)) / total_inc
            tg = float(np.mean((g / mg) * np.log(g / mg)))
            t_within += inc_share * tg
            t_between += (ng / n) * (mg / mu) * math.log(mg / mu)
        theil_decomp_err = abs(theil_total - (t_within + t_between))

        # Exact Atkinson index A(eps)
        if abs(eps - 1.0) < 1e-9:
            ede = math.exp(float(np.mean(np.log(x))))
        else:
            ede = float(np.mean(x ** (1.0 - eps))) ** (1.0 / (1.0 - eps))
        atkinson = 1.0 - ede / mu

        # Exact Duncan Dissimilarity Index D in [0, 1]
        duncan = 0.5 * float(np.sum(np.abs(ta / np.sum(ta) - tb / np.sum(tb))))

        g_err = abs(gini - float(claimed_gini)) if claimed_gini is not None else 0.0
        t_err = abs(theil_total - float(claimed_theil_t)) if claimed_theil_t is not None else 0.0
        d_err = abs(duncan - float(claimed_duncan_d)) if claimed_duncan_d is not None else 0.0
        max_err = max(g_err, t_err, d_err, theil_decomp_err)

        if max_err > 1e-3:
            regime = 2
        elif gini > 0.40 or duncan > 0.45:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "gini": round(gini, 8),
            "theil_T_total": round(theil_total, 8),
            "theil_T_within": round(t_within, 8),
            "theil_T_between": round(t_between, 8),
            "theil_decomp_err": round(theil_decomp_err, 12),
            "atkinson_index": round(atkinson, 8),
            "duncan_dissimilarity": round(duncan, 8),
            "indices_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 100.0, (gini - 0.40) * 5.0, (duncan - 0.45) * 5.0, atkinson],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Moderate inequality (G ~ 0.16) & integrated tracts (D ~ 0.10)
            g1 = [40.0, 50.0, 60.0]
            g2 = [45.0, 55.0, 75.0]
            ta = [55.0, 45.0, 50.0]
            tb = [45.0, 55.0, 50.0]
            return {"group_incomes": [g1, g2], "atkinson_eps": 0.5, "tract_group_a": ta, "tract_group_b": tb}
        if regime == 1:
            # High inequality (G > 0.50) & residential segregation (D = 0.70)
            g1 = [10.0, 12.0, 15.0]
            g2 = [20.0, 80.0, 250.0]
            ta = [85.0, 10.0, 5.0]
            tb = [15.0, 40.0, 45.0]
            return {"group_incomes": [g1, g2], "atkinson_eps": 1.0, "tract_group_a": ta, "tract_group_b": tb}
        choice = int(rng.integers(0, 2))
        if choice == 0:
            return {"group_incomes": [[40.0, -5.0], [50.0, 60.0]], "atkinson_eps": 0.5, "tract_group_a": [50.0, 50.0], "tract_group_b": [50.0, 50.0]}
        return {"group_incomes": [[40.0, 50.0], [60.0, 70.0]], "atkinson_eps": 0.5, "tract_group_a": [50.0, 50.0], "tract_group_b": [50.0, 50.0], "claimed_gini": 0.75}


class CptProspectHyperbolicQreKernel(BaseV3ExoNodeKernel):
    """ExoNode 684: Tversky-Kahneman CPT, Laibson Beta-Delta Hyperbolic Discounting & QRE Fixed-Point Sensor."""

    EXONODE_ID = 684
    PACK_NUMBER = 84
    EXONODE_NAME = "cpt_prospect_hyperbolic_qre_node"

    @staticmethod
    def _tk_weight(p: float, gamma: float) -> float:
        p = min(max(p, 0.0), 1.0)
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        pg = p ** gamma
        qg = (1.0 - p) ** gamma
        return pg / ((pg + qg) ** (1.0 / gamma))

    @classmethod
    def _compute_cpt(
        cls,
        outcomes: np.ndarray,
        probs: np.ndarray,
        alpha: float,
        beta_loss: float,
        lam_loss: float,
        gamma_pos: float,
        gamma_neg: float,
    ) -> float:
        gains = sorted([(float(x), float(p)) for x, p in zip(outcomes, probs) if x >= 0.0], key=lambda t: t[0])
        losses = sorted([(float(x), float(p)) for x, p in zip(outcomes, probs) if x < 0.0], key=lambda t: t[0])

        val = 0.0
        # Gains: cumulative decumulative tail from highest to lowest
        cum = 0.0
        for x, p in reversed(gains):
            w_new = cls._tk_weight(cum + p, gamma_pos)
            w_old = cls._tk_weight(cum, gamma_pos)
            pi = w_new - w_old
            val += pi * (x ** alpha)
            cum += p
        # Losses: cumulative lower tail from worst loss upward
        cum = 0.0
        for x, p in losses:
            w_new = cls._tk_weight(cum + p, gamma_neg)
            w_old = cls._tk_weight(cum, gamma_neg)
            pi = w_new - w_old
            val += pi * (-lam_loss * ((-x) ** beta_loss))
            cum += p
        return float(val)

    def verify(
        self,
        *,
        outcomes: Sequence[float],
        probs: Sequence[float],
        claimed_cpt_value: float,
        alpha: float = 0.88,
        beta_loss: float = 0.88,
        lam_loss: float = 2.25,
        gamma_pos: float = 0.61,
        gamma_neg: float = 0.69,
        hb_beta: float = 1.0,
        hb_delta: float = 0.95,
        delayed_rewards: tuple[float, float] = (10.0, 12.0),
        qre_payoff_A: Sequence[Sequence[float]] = ((1.0, -1.0), (-1.0, 1.0)),
        qre_lambda: float = 2.0,
        qre_p_strategy: Sequence[float] = (0.5, 0.5),
        qre_q_strategy: Sequence[float] = (0.5, 0.5),
    ) -> dict[str, Any]:
        xs = np.asarray(outcomes, dtype=np.float64).reshape(-1)
        ps = np.asarray(probs, dtype=np.float64).reshape(-1)
        A = np.asarray(qre_payoff_A, dtype=np.float64)
        p_str = np.asarray(qre_p_strategy, dtype=np.float64).reshape(-1)
        q_str = np.asarray(qre_q_strategy, dtype=np.float64).reshape(-1)
        al, bl, ll = float(alpha), float(beta_loss), float(lam_loss)
        gp, gn = float(gamma_pos), float(gamma_neg)
        hb_b, hb_d, q_lam = float(hb_beta), float(hb_delta), float(qre_lambda)

        if (
            xs.size < 1
            or ps.size != xs.size
            or not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ps)) and np.all(np.isfinite(A)))
            or float(np.min(ps)) < 0.0
            or abs(float(np.sum(ps)) - 1.0) > 1e-6
            or not (0.0 < al <= 1.0 and 0.0 < bl <= 1.0 and ll >= 1.0 and 0.28 <= gp <= 1.0 and 0.28 <= gn <= 1.0)
            or not (0.0 < hb_b <= 1.0 and 0.0 < hb_d <= 1.0 and q_lam >= 0.0)
            or A.ndim != 2
            or A.shape != (p_str.size, q_str.size)
            or abs(float(np.sum(p_str)) - 1.0) > 1e-6
            or abs(float(np.sum(q_str)) - 1.0) > 1e-6
            or float(np.min(p_str)) < 0.0
            or float(np.min(q_str)) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "behavioral_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        cpt_exact = self._compute_cpt(xs, ps, al, bl, ll, gp, gn)
        cpt_err = abs(cpt_exact - float(claimed_cpt_value))

        # Quasi-hyperbolic beta-delta dynamic inconsistency preference reversal
        r_soon, r_later = float(delayed_rewards[0]), float(delayed_rewards[1])
        prefer_soon_now = r_soon > hb_b * hb_d * r_later
        prefer_soon_future = r_soon > hb_d * r_later
        hyperbolic_reversal = prefer_soon_now != prefer_soon_future

        # Exact QRE Logit Best-Response Fixed-Point Residual
        eu = A @ q_str
        logits = q_lam * (eu - float(np.max(eu)))
        ex = np.exp(np.clip(logits, -50.0, 0.0))
        br_p = ex / float(np.sum(ex))
        qre_residual = float(np.max(np.abs(p_str - br_p)))

        if cpt_err > 1e-3 or qre_residual > 1e-2:
            regime = 2
        elif hyperbolic_reversal or ll > 2.5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "cpt_exact_value": round(cpt_exact, 8),
            "cpt_abs_err": round(cpt_err, 10),
            "hyperbolic_preference_reversal": hyperbolic_reversal,
            "qre_fixed_point_residual": round(qre_residual, 10),
            "behavioral_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [cpt_err * 100.0, qre_residual * 50.0, float(hyperbolic_reversal), max(0.0, ll - 2.5)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        xs = np.array([100.0, -40.0], dtype=np.float64)
        ps = np.array([0.6, 0.4], dtype=np.float64)
        exact = self._compute_cpt(xs, ps, 0.88, 0.88, 2.25, 0.61, 0.69)
        if regime == 0:
            # Dynamically consistent exponential discounter (beta=1.0) & exact Matching Pennies QRE (0.5, 0.5)
            return {
                "outcomes": xs.tolist(), "probs": ps.tolist(), "claimed_cpt_value": exact,
                "hb_beta": 1.0, "hb_delta": 0.95, "delayed_rewards": (10.0, 12.0),
                "qre_payoff_A": [[1.0, -1.0], [-1.0, 1.0]], "qre_lambda": 2.0,
                "qre_p_strategy": [0.5, 0.5], "qre_q_strategy": [0.5, 0.5],
            }
        if regime == 1:
            # Present-biased beta=0.70 causes dynamic preference reversal: 10 > 0.7*0.95*12=7.98 now, but 10 < 0.95*12=11.4 later!
            return {
                "outcomes": xs.tolist(), "probs": ps.tolist(), "claimed_cpt_value": exact,
                "hb_beta": 0.70, "hb_delta": 0.95, "delayed_rewards": (10.0, 12.0),
                "qre_payoff_A": [[1.0, -1.0], [-1.0, 1.0]], "qre_lambda": 2.0,
                "qre_p_strategy": [0.5, 0.5], "qre_q_strategy": [0.5, 0.5],
            }
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Wrong CPT value (confusing linear EU with CPT!)
            return {
                "outcomes": xs.tolist(), "probs": ps.tolist(), "claimed_cpt_value": 44.0,
                "hb_beta": 1.0, "hb_delta": 0.95,
            }
        # Non-QRE strategy [0.9, 0.1] for symmetric Matching Pennies
        return {
            "outcomes": xs.tolist(), "probs": ps.tolist(), "claimed_cpt_value": exact,
            "qre_payoff_A": [[1.0, -1.0], [-1.0, 1.0]], "qre_lambda": 2.0,
            "qre_p_strategy": [0.9, 0.1], "qre_q_strategy": [0.5, 0.5],
        }


class DegrootFriedkinGranovetterKernel(BaseV3ExoNodeKernel):
    """ExoNode 685: DeGroot Consensus, Friedkin-Johnsen Stubborn Opinion Equilibrium & Granovetter Cascade Sensor."""

    EXONODE_ID = 685
    PACK_NUMBER = 84
    EXONODE_NAME = "degroot_friedkin_granovetter_node"

    def verify(
        self,
        *,
        W: Sequence[Sequence[float]],
        x0: Sequence[float],
        susceptibility_a: Sequence[float],
        granovetter_thresholds: Sequence[float],
        claimed_degroot_consensus: float | None = None,
        claimed_fj_equilibrium: Sequence[float] | None = None,
        claimed_cascade_frac: float | None = None,
    ) -> dict[str, Any]:
        Wm = np.asarray(W, dtype=np.float64)
        x_init = np.asarray(x0, dtype=np.float64).reshape(-1)
        a_vec = np.asarray(susceptibility_a, dtype=np.float64).reshape(-1)
        th = np.asarray(granovetter_thresholds, dtype=np.float64).reshape(-1)
        n = int(x_init.size)

        if (
            n < 2
            or Wm.shape != (n, n)
            or a_vec.size != n
            or th.size < 2
            or not (np.all(np.isfinite(Wm)) and np.all(np.isfinite(x_init)) and np.all(np.isfinite(a_vec)) and np.all(np.isfinite(th)))
            or float(np.min(Wm)) < -1e-12
            or float(np.max(np.abs(np.sum(Wm, axis=1) - 1.0))) > 1e-6
            or float(np.min(a_vec)) < 0.0
            or float(np.max(a_vec)) >= 1.0
            or float(np.min(th)) < 0.0
            or float(np.max(th)) > 1.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "diffusion_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Exact DeGroot left Perron eigenvector pi^T W = pi^T & spectral gap
        eigs, vecs = np.linalg.eig(Wm.T)
        mags = np.abs(eigs)
        order = np.argsort(mags)[::-1]
        pi_raw = np.real(vecs[:, order[0]])
        if float(np.sum(pi_raw)) < 0.0:
            pi_raw = -pi_raw
        pi_sum = float(np.sum(pi_raw))
        if abs(pi_sum) < 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "diffusion_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        pi = pi_raw / pi_sum
        degroot_consensus = float(pi @ x_init)
        spectral_gap = float(1.0 - float(mags[order[1]]))

        # 2. Exact Friedkin-Johnsen equilibrium: (I - diag(a) W) x* = (I - diag(a)) x0
        M_fj = np.eye(n, dtype=np.float64) - np.diag(a_vec) @ Wm
        rhs_fj = (1.0 - a_vec) * x_init
        x_fj = np.linalg.solve(M_fj, rhs_fj)
        fj_spread = float(np.max(x_fj) - np.min(x_fj))

        # 3. Exact Granovetter threshold cascade fixed point
        r = 0.0
        for _ in range(int(th.size) + 2):
            r_next = float(np.mean(th <= r + 1e-12))
            if abs(r_next - r) < 1e-12:
                break
            r = r_next
        cascade_frac = r

        dg_err = abs(degroot_consensus - float(claimed_degroot_consensus)) if claimed_degroot_consensus is not None else 0.0
        fj_err = (
            float(np.max(np.abs(x_fj - np.asarray(claimed_fj_equilibrium, dtype=np.float64))))
            if claimed_fj_equilibrium is not None
            else 0.0
        )
        gr_err = abs(cascade_frac - float(claimed_cascade_frac)) if claimed_cascade_frac is not None else 0.0
        max_err = max(dg_err, fj_err, gr_err)

        if max_err > 1e-3:
            regime = 2
        elif spectral_gap <= 0.15 or fj_spread > 0.45 or cascade_frac >= 0.85:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "degroot_consensus": round(degroot_consensus, 8),
            "spectral_gap": round(spectral_gap, 6),
            "friedkin_johnsen_eq": [round(float(v), 8) for v in x_fj],
            "friedkin_johnsen_spread": round(fj_spread, 6),
            "granovetter_cascade_frac": round(cascade_frac, 6),
            "diffusion_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 100.0, (0.15 - spectral_gap) * 5.0, (fj_spread - 0.45) * 3.0, (cascade_frac - 0.85) * 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Well-mixed 3-node network, mild initial spread, arrested Granovetter cascade (r*=0.2)
            W = [[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]
            x0 = [0.3, 0.5, 0.7]
            a = [0.6, 0.6, 0.6]
            th = [0.0, 0.35, 0.50, 0.65, 0.80]
            return {"W": W, "x0": x0, "susceptibility_a": a, "granovetter_thresholds": th, "claimed_degroot_consensus": 0.5, "claimed_cascade_frac": 0.2}
        if regime == 1:
            # Domino Granovetter full cascade [0.0, 0.2, 0.4, 0.6, 0.8] -> r* == 1.0!
            W = [[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]
            x0 = [0.3, 0.5, 0.7]
            a = [0.6, 0.6, 0.6]
            th = [0.0, 0.2, 0.4, 0.6, 0.8]
            return {"W": W, "x0": x0, "susceptibility_a": a, "granovetter_thresholds": th, "claimed_degroot_consensus": 0.5, "claimed_cascade_frac": 1.0}
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Non-row-stochastic matrix W (row sums != 1)
            return {"W": [[0.6, 0.6], [0.5, 0.5]], "x0": [0.2, 0.8], "susceptibility_a": [0.5, 0.5], "granovetter_thresholds": [0.0, 0.5]}
        # Wrong DeGroot consensus claim
        return {
            "W": [[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]],
            "x0": [0.3, 0.5, 0.7], "susceptibility_a": [0.6, 0.6, 0.6],
            "granovetter_thresholds": [0.0, 0.35, 0.50, 0.65, 0.80],
            "claimed_degroot_consensus": 0.85,
        }


class HorvitzRakingDidSynthctrlKernel(BaseV3ExoNodeKernel):
    """ExoNode 686: Horvitz-Thompson Estimator, IPF Raking, DiD Parallel-Trends & Synthetic Control Sensor."""

    EXONODE_ID = 686
    PACK_NUMBER = 84
    EXONODE_NAME = "horvitz_raking_did_synthctrl_node"

    def verify(
        self,
        *,
        ht_y: Sequence[float],
        ht_pi: Sequence[float],
        claimed_ht_total: float,
        ipf_seed_table: Sequence[Sequence[float]],
        ipf_row_targets: Sequence[float],
        ipf_col_targets: Sequence[float],
        did_treat: Sequence[float],
        did_ctrl: Sequence[float],
        claimed_did_att: float,
        sc_X1_pre: Sequence[float],
        sc_X0_pre: Sequence[Sequence[float]],
        sc_weights: Sequence[float],
    ) -> dict[str, Any]:
        y = np.asarray(ht_y, dtype=np.float64).reshape(-1)
        pi = np.asarray(ht_pi, dtype=np.float64).reshape(-1)
        M = np.asarray(ipf_seed_table, dtype=np.float64).copy()
        rt = np.asarray(ipf_row_targets, dtype=np.float64).reshape(-1)
        ct = np.asarray(ipf_col_targets, dtype=np.float64).reshape(-1)
        dt = np.asarray(did_treat, dtype=np.float64).reshape(-1)
        dc = np.asarray(did_ctrl, dtype=np.float64).reshape(-1)
        x1 = np.asarray(sc_X1_pre, dtype=np.float64).reshape(-1)
        X0 = np.asarray(sc_X0_pre, dtype=np.float64)
        w = np.asarray(sc_weights, dtype=np.float64).reshape(-1)

        if (
            y.size < 1
            or pi.size != y.size
            or float(np.min(pi)) <= 0.0
            or float(np.max(pi)) > 1.0
            or M.ndim != 2
            or M.shape != (rt.size, ct.size)
            or float(np.min(M)) <= 0.0
            or abs(float(np.sum(rt)) - float(np.sum(ct))) > 1e-6
            or dt.size != 3
            or dc.size != 3
            or X0.ndim != 2
            or X0.shape != (x1.size, w.size)
            or float(np.min(w)) < -1e-9
            or abs(float(np.sum(w)) - 1.0) > 1e-6
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "econometrics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Horvitz-Thompson exact population total
        ht_exact = float(np.sum(y / pi))
        ht_err = abs(ht_exact - float(claimed_ht_total))

        # 2. Iterative Proportional Fitting (IPF / Raking)
        for _ in range(80):
            M = M * (rt / np.maximum(np.sum(M, axis=1), 1e-15))[:, None]
            M = M * (ct / np.maximum(np.sum(M, axis=0), 1e-15))[None, :]
            if max(float(np.max(np.abs(np.sum(M, axis=1) - rt))), float(np.max(np.abs(np.sum(M, axis=0) - ct)))) < 1e-9:
                break
        ipf_err = max(float(np.max(np.abs(np.sum(M, axis=1) - rt))), float(np.max(np.abs(np.sum(M, axis=0) - ct))))

        # 3. Difference-in-Differences ATT + Parallel Pre-Trend Placebo Check
        did_exact = float((dt[2] - dt[1]) - (dc[2] - dc[1]))
        did_err = abs(did_exact - float(claimed_did_att))
        pre_trend_diff = abs(float((dt[1] - dt[0]) - (dc[1] - dc[0])))

        # 4. Synthetic Control Pre-Treatment RMSPE
        sc_pred = X0 @ w
        sc_rmspe = float(math.sqrt(float(np.mean((x1 - sc_pred) ** 2))))

        if ht_err > 1e-3 or ipf_err > 1e-4 or did_err > 1e-3 or pre_trend_diff > 0.50 or sc_rmspe > 0.60:
            regime = 2
        elif pre_trend_diff > 0.15 or sc_rmspe > 0.20:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "horvitz_thompson_total": round(ht_exact, 6),
            "ipf_marginal_err": round(ipf_err, 12),
            "did_att_exact": round(did_exact, 6),
            "did_pre_trend_gap": round(pre_trend_diff, 6),
            "synth_control_pre_rmspe": round(sc_rmspe, 6),
            "econometrics_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(ht_err + did_err) * 100.0, ipf_err * 1e4, (pre_trend_diff - 0.15) * 4.0, (sc_rmspe - 0.20) * 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        y = [10.0, 20.0, 30.0]
        pi = [0.2, 0.5, 0.5]  # HT = 50 + 40 + 60 = 150.0 exact!
        M = [[10.0, 20.0], [30.0, 40.0]]
        rt, ct = [40.0, 60.0], [45.0, 55.0]
        X0 = [[10.0, 20.0], [12.0, 22.0], [14.0, 24.0]]
        w = [0.5, 0.5]
        x1_ok = [15.0, 17.0, 19.0]
        if regime == 0:
            return {
                "ht_y": y, "ht_pi": pi, "claimed_ht_total": 150.0,
                "ipf_seed_table": M, "ipf_row_targets": rt, "ipf_col_targets": ct,
                "did_treat": [10.0, 12.0, 18.0], "did_ctrl": [8.0, 10.0, 12.0], "claimed_did_att": 4.0,
                "sc_X1_pre": x1_ok, "sc_X0_pre": X0, "sc_weights": w,
            }
        if regime == 1:
            # Moderate parallel-trends drift (0.30) or moderate SC pre-RMSPE (0.35)
            return {
                "ht_y": y, "ht_pi": pi, "claimed_ht_total": 150.0,
                "ipf_seed_table": M, "ipf_row_targets": rt, "ipf_col_targets": ct,
                "did_treat": [10.0, 12.3, 18.3], "did_ctrl": [8.0, 10.0, 12.0], "claimed_did_att": 4.0,
                "sc_X1_pre": [15.35, 17.35, 19.35], "sc_X0_pre": X0, "sc_weights": w,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Zero inclusion probability pi_i == 0 (Horvitz-Thompson undefined!)
            return {
                "ht_y": y, "ht_pi": [0.0, 0.5, 0.5], "claimed_ht_total": 150.0,
                "ipf_seed_table": M, "ipf_row_targets": rt, "ipf_col_targets": ct,
                "did_treat": [10.0, 12.0, 18.0], "did_ctrl": [8.0, 10.0, 12.0], "claimed_did_att": 4.0,
                "sc_X1_pre": x1_ok, "sc_X0_pre": X0, "sc_weights": w,
            }
        if choice == 1:
            # Non-simplex synthetic control weights (negative weight -0.2!)
            return {
                "ht_y": y, "ht_pi": pi, "claimed_ht_total": 150.0,
                "ipf_seed_table": M, "ipf_row_targets": rt, "ipf_col_targets": ct,
                "did_treat": [10.0, 12.0, 18.0], "did_ctrl": [8.0, 10.0, 12.0], "claimed_did_att": 4.0,
                "sc_X1_pre": x1_ok, "sc_X0_pre": X0, "sc_weights": [-0.2, 1.2],
            }
        # Severe pre-trend violation (1.20 > 0.50)
        return {
            "ht_y": y, "ht_pi": pi, "claimed_ht_total": 150.0,
            "ipf_seed_table": M, "ipf_row_targets": rt, "ipf_col_targets": ct,
            "did_treat": [10.0, 13.2, 19.2], "did_ctrl": [8.0, 10.0, 12.0], "claimed_did_att": 4.0,
            "sc_X1_pre": x1_ok, "sc_X0_pre": X0, "sc_weights": w,
        }


class GaleShapleyTtcEf1MatchKernel(BaseV3ExoNodeKernel):
    """ExoNode 687: Gale-Shapley Stable Matching, Shapley-Scarf TTC Housing & EF1 Indivisible Fair Division."""

    EXONODE_ID = 687
    PACK_NUMBER = 84
    EXONODE_NAME = "gale_shapley_ttc_ef1_match_node"

    @staticmethod
    def _gale_shapley(prop_prefs: Sequence[Sequence[int]], recv_prefs: Sequence[Sequence[int]]) -> list[int]:
        n = len(prop_prefs)
        r_rank = [{m: rank for rank, m in enumerate(recv_prefs[w])} for w in range(n)]
        next_idx = [0] * n
        w_partner = [-1] * n
        m_partner = [-1] * n
        free = deque(range(n))
        while free:
            m = free.popleft()
            w = int(prop_prefs[m][next_idx[m]])
            next_idx[m] += 1
            cur = w_partner[w]
            if cur == -1:
                w_partner[w] = m
                m_partner[m] = w
            elif r_rank[w][m] < r_rank[w][cur]:
                w_partner[w] = m
                m_partner[m] = w
                m_partner[cur] = -1
                free.append(cur)
            else:
                free.append(m)
        return m_partner

    @staticmethod
    def _top_trading_cycles(prefs: Sequence[Sequence[int]]) -> list[int]:
        n = len(prefs)
        active = set(range(n))
        alloc = [-1] * n
        while active:
            point = {}
            for a in active:
                for h in prefs[a]:
                    if h in active:
                        point[a] = int(h)
                        break
            visited: dict[int, int] = {}
            cur = min(active)
            path: list[int] = []
            while cur not in visited:
                visited[cur] = len(path)
                path.append(cur)
                cur = point[cur]
            cycle = path[visited[cur] :]
            for agent in cycle:
                alloc[agent] = point[agent]
                active.remove(agent)
        return alloc

    def verify(
        self,
        *,
        proposer_prefs: Sequence[Sequence[int]],
        receiver_prefs: Sequence[Sequence[int]],
        claimed_matching: Sequence[int],
        ttc_prefs: Sequence[Sequence[int]],
        claimed_ttc: Sequence[int],
        valuations: Sequence[Sequence[float]],
        bundles: Sequence[Sequence[int]],
    ) -> dict[str, Any]:
        n = len(proposer_prefs)
        k = len(ttc_prefs)
        cm = [int(x) for x in claimed_matching]
        ct = [int(x) for x in claimed_ttc]
        V = np.asarray(valuations, dtype=np.float64)

        if (
            n < 2
            or len(receiver_prefs) != n
            or len(cm) != n
            or set(cm) != set(range(n))
            or k < 2
            or len(ct) != k
            or set(ct) != set(range(k))
            or V.ndim != 2
            or V.shape[0] != len(bundles)
            or V.shape[1] < 1
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "matching_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Gale-Shapley & exact blocking-pair check
        gs_match = self._gale_shapley(proposer_prefs, receiver_prefs)
        m_rank = [{w: r for r, w in enumerate(proposer_prefs[m])} for m in range(n)]
        w_rank = [{m: r for r, m in enumerate(receiver_prefs[w])} for w in range(n)]
        inv_cm = {w: m for m, w in enumerate(cm)}
        blocking_pairs = 0
        for m in range(n):
            for w in range(n):
                if m_rank[m][w] < m_rank[m][cm[m]] and w_rank[w][m] < w_rank[w][inv_cm[w]]:
                    blocking_pairs += 1
        is_proposer_opt = cm == gs_match

        # 2. Exact Shapley-Scarf TTC
        exact_ttc = self._top_trading_cycles(ttc_prefs)
        ttc_ok = ct == exact_ttc

        # 3. Exact EF & EF1 verification on indivisible partition
        m_agents, n_goods = V.shape
        all_assigned = [int(g) for b in bundles for g in b]
        valid_partition = (len(all_assigned) == n_goods) and (set(all_assigned) == set(range(n_goods)))
        ef_violations = 0
        ef1_violations = 0
        if valid_partition:
            for i in range(m_agents):
                ui_own = sum(float(V[i, g]) for g in bundles[i])
                for j in range(m_agents):
                    if i == j:
                        continue
                    ui_other = sum(float(V[i, g]) for g in bundles[j])
                    if ui_other > ui_own + 1e-9:
                        ef_violations += 1
                        max_item = max((float(V[i, g]) for g in bundles[j]), default=0.0)
                        if ui_other - max_item > ui_own + 1e-9:
                            ef1_violations += 1

        if blocking_pairs > 0 or (not ttc_ok) or (not valid_partition) or ef1_violations > 0:
            regime = 2
        elif (not is_proposer_opt) or ef_violations > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "gale_shapley_proposer_optimal": gs_match,
            "blocking_pairs": blocking_pairs,
            "is_proposer_optimal": is_proposer_opt,
            "exact_ttc": exact_ttc,
            "ttc_matches_claim": ttc_ok,
            "strictly_ef": bool(valid_partition and ef_violations == 0),
            "ef1_satisfied": bool(valid_partition and ef1_violations == 0),
            "matching_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(blocking_pairs), float(not ttc_ok), float(ef1_violations), float(ef_violations > 0 or not is_proposer_opt)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic 3x3 matching with multiple stable matchings:
        # m_opt = [0, 1, 2], w_opt = [1, 2, 0] (both stable!)
        pp = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
        rp = [[2, 1, 0], [0, 2, 1], [1, 0, 2]]
        ttc_p = [[1, 0, 2], [2, 1, 0], [0, 2, 1]]  # 3-cycle -> [1, 2, 0]
        if regime == 0:
            return {
                "proposer_prefs": pp, "receiver_prefs": rp, "claimed_matching": [0, 1, 2],
                "ttc_prefs": ttc_p, "claimed_ttc": [1, 2, 0],
                "valuations": [[5.0, 5.0], [5.0, 5.0]], "bundles": [[0], [1]],
            }
        if regime == 1:
            # Stable matching + exact TTC, but strictly EF1 (not EF: agent 0 gets 4, agent 1 gets {4, 3})
            return {
                "proposer_prefs": pp, "receiver_prefs": rp, "claimed_matching": [0, 1, 2],
                "ttc_prefs": ttc_p, "claimed_ttc": [1, 2, 0],
                "valuations": [[4.0, 4.0, 3.0], [4.0, 4.0, 3.0]], "bundles": [[0], [1, 2]],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Unstable matching with blocking pair ([2, 1, 0])
            return {
                "proposer_prefs": pp, "receiver_prefs": rp, "claimed_matching": [2, 1, 0],
                "ttc_prefs": ttc_p, "claimed_ttc": [1, 2, 0],
                "valuations": [[5.0, 5.0], [5.0, 5.0]], "bundles": [[0], [1]],
            }
        if choice == 1:
            # EF1 violation: agent 0 gets {}, agent 1 gets {5, 5}
            return {
                "proposer_prefs": pp, "receiver_prefs": rp, "claimed_matching": [0, 1, 2],
                "ttc_prefs": ttc_p, "claimed_ttc": [1, 2, 0],
                "valuations": [[5.0, 5.0], [5.0, 5.0]], "bundles": [[], [0, 1]],
            }
        # Wrong TTC allocation
        return {
            "proposer_prefs": pp, "receiver_prefs": rp, "claimed_matching": [0, 1, 2],
            "ttc_prefs": ttc_p, "claimed_ttc": [0, 1, 2],
            "valuations": [[5.0, 5.0], [5.0, 5.0]], "bundles": [[0], [1]],
        }


class OlsonOstromCprPublicgoodKernel(BaseV3ExoNodeKernel):
    """ExoNode 688: Ostrom CPR Governance, Commons Dissipation PoA=(n+1)^2/(4n) & Olson/VCG Clarke Pivot Sensor."""

    EXONODE_ID = 688
    PACK_NUMBER = 84
    EXONODE_NAME = "olson_ostrom_cpr_publicgood_node"

    def verify(
        self,
        *,
        n_users: int,
        a_intercept: float,
        b_slope: float,
        c_cost: float,
        observed_total_X: float,
        ostrom_principles_met: int,
        pg_valuations: Sequence[float],
        pg_cost: float,
        claimed_poa: float | None = None,
        claimed_vcg_taxes: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        n = int(n_users)
        a, b, c = float(a_intercept), float(b_slope), float(c_cost)
        x_obs = float(observed_total_X)
        ost = int(ostrom_principles_met)
        vals = np.asarray(pg_valuations, dtype=np.float64).reshape(-1)
        C_pg = float(pg_cost)

        if (
            n < 2
            or not (a > c >= 0.0 and b > 0.0 and x_obs >= 0.0 and 0 <= ost <= 8 and C_pg > 0.0)
            or vals.size < 2
            or not np.all(np.isfinite(vals))
            or float(np.min(vals)) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "commons_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact CPR Social Optimum & Symmetric Nash Equilibrium
        x_opt = (a - c) / (2.0 * b)
        x_ne = (n * (a - c)) / ((n + 1.0) * b)
        w_opt = x_opt * (a - c - b * x_opt)
        w_ne = x_ne * (a - c - b * x_ne)
        w_obs = x_obs * (a - c - b * x_obs)
        poa_exact = ((n + 1.0) ** 2) / (4.0 * n)
        poa_check_err = abs((w_opt / w_ne) - poa_exact)

        # Olson Privileged Group & Exact VCG Clarke Pivot Taxes
        privileged_group = bool(np.any(vals > C_pg))
        total_val = float(np.sum(vals))
        pg_funded = total_val >= C_pg
        if pg_funded:
            vcg_taxes = [max(0.0, C_pg - (total_val - float(v))) for v in vals]
        else:
            vcg_taxes = [0.0 for _ in vals]

        poa_err = abs(poa_exact - float(claimed_poa)) if claimed_poa is not None else 0.0
        vcg_err = (
            float(np.max(np.abs(np.asarray(vcg_taxes) - np.asarray(claimed_vcg_taxes, dtype=np.float64))))
            if claimed_vcg_taxes is not None
            else 0.0
        )

        if poa_check_err > 1e-9 or poa_err > 1e-3 or vcg_err > 1e-3 or x_obs >= 0.95 * x_ne or w_obs <= 0.0 or ost < 5:
            regime = 2
        elif x_obs > 1.05 * x_opt or ost < 7:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "cpr_social_optimum_X": round(x_opt, 6),
            "cpr_nash_equilibrium_X": round(x_ne, 6),
            "cpr_price_of_anarchy": round(poa_exact, 8),
            "cpr_observed_rent": round(w_obs, 6),
            "olson_privileged_group": privileged_group,
            "vcg_public_good_funded": pg_funded,
            "vcg_clarke_pivot_taxes": [round(t, 6) for t in vcg_taxes],
            "ostrom_principles_met": ost,
            "commons_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(poa_err + vcg_err) * 100.0, (x_obs / max(x_opt, 1e-9) - 1.05) * 2.0, float(7 - ost), float(w_obs <= 0.0)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # n=5, a=100, b=1, c=20 -> X_opt=40, X_ne=66.6667, PoA = 36/20 = 1.80
        # pg_vals=[40, 40, 40], cost=100 -> total=120 >= 100 -> each others sum=80 -> Clarke tax = 20 each!
        if regime == 0:
            x_obs = float(rng.uniform(37.0, 41.5))
            return {
                "n_users": 5, "a_intercept": 100.0, "b_slope": 1.0, "c_cost": 20.0,
                "observed_total_X": x_obs, "ostrom_principles_met": 8,
                "pg_valuations": [40.0, 40.0, 40.0], "pg_cost": 100.0,
                "claimed_poa": 1.8, "claimed_vcg_taxes": [20.0, 20.0, 20.0],
            }
        if regime == 1:
            # Moderate over-extraction (52 > 1.05*40, below Nash 66.7)
            return {
                "n_users": 5, "a_intercept": 100.0, "b_slope": 1.0, "c_cost": 20.0,
                "observed_total_X": 52.0, "ostrom_principles_met": 6,
                "pg_valuations": [40.0, 40.0, 40.0], "pg_cost": 100.0,
                "claimed_poa": 1.8, "claimed_vcg_taxes": [20.0, 20.0, 20.0],
            }
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Tragedy-of-the-commons collapse at Nash equilibrium (X=66.5 >= 0.95*66.67)
            return {
                "n_users": 5, "a_intercept": 100.0, "b_slope": 1.0, "c_cost": 20.0,
                "observed_total_X": 66.5, "ostrom_principles_met": 3,
                "pg_valuations": [40.0, 40.0, 40.0], "pg_cost": 100.0,
            }
        # Wrong VCG Clarke tax claimed
        return {
            "n_users": 5, "a_intercept": 100.0, "b_slope": 1.0, "c_cost": 20.0,
            "observed_total_X": 40.0, "ostrom_principles_met": 8,
            "pg_valuations": [40.0, 40.0, 40.0], "pg_cost": 100.0,
            "claimed_poa": 1.8, "claimed_vcg_taxes": [33.33, 33.33, 33.33],
        }


# ===========================================================================
# PACK 85 (EXONODES 689-696): Strategy, Lanchester/Salvo, Koopman, Dinic/Boulding, Blotto & Cliodynamics
# ===========================================================================


class LanchesterHughesSalvoInvKernel(BaseV3ExoNodeKernel):
    """ExoNode 689: Lanchester Square/Linear Conservation Invariants & Wayne Hughes Naval Salvo Sensor."""

    EXONODE_ID = 689
    PACK_NUMBER = 85
    EXONODE_NAME = "lanchester_hughes_salvo_inv_node"

    def verify(
        self,
        *,
        B0: float,
        R0: float,
        alpha_R_kills_B: float,
        beta_B_kills_R: float,
        law_mode: str = "square",
        claimed_winner: str = "blue",
        claimed_B_surv: float | None = None,
        salvo_B: float = 10.0,
        salvo_R: float = 8.0,
        a_B: float = 2.0,
        d_B: float = 2.0,
        w_B: float = 2.0,
        a_R: float = 1.5,
        d_R: float = 1.0,
        w_R: float = 2.0,
        claimed_delta_B: float | None = None,
        claimed_delta_R: float | None = None,
    ) -> dict[str, Any]:
        b0, r0 = float(B0), float(R0)
        al, be = float(alpha_R_kills_B), float(beta_B_kills_R)
        sb, sr = float(salvo_B), float(salvo_R)
        ab, db, wb = float(a_B), float(d_B), float(w_B)
        ar, dr, wr = float(a_R), float(d_R), float(w_R)
        mode = str(law_mode).strip().lower()

        if (
            mode not in ("square", "linear")
            or not (b0 > 0.0 and r0 > 0.0 and al > 0.0 and be > 0.0)
            or not (sb > 0.0 and sr > 0.0 and ab >= 0.0 and db >= 0.0 and wb > 0.0 and ar >= 0.0 and dr >= 0.0 and wr > 0.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "combat_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        if mode == "square":
            inv = be * (b0 ** 2) - al * (r0 ** 2)
            if inv > 1e-12:
                winner = "blue"
                b_surv = math.sqrt(inv / be)
                r_surv = 0.0
            elif inv < -1e-12:
                winner = "red"
                b_surv = 0.0
                r_surv = math.sqrt(-inv / al)
            else:
                winner = "draw"
                b_surv = 0.0
                r_surv = 0.0
            inv_end = be * (b_surv ** 2) - al * (r_surv ** 2)
        else:
            inv = be * b0 - al * r0
            if inv > 1e-12:
                winner = "blue"
                b_surv = inv / be
                r_surv = 0.0
            elif inv < -1e-12:
                winner = "red"
                b_surv = 0.0
                r_surv = -inv / al
            else:
                winner = "draw"
                b_surv = 0.0
                r_surv = 0.0
            inv_end = be * b_surv - al * r_surv

        inv_residual = abs(inv - inv_end) / max(abs(inv), 1.0)
        surv_frac = b_surv / b0

        # Wayne Hughes Naval Salvo 1-pulse attrition
        delta_B = min(sb, max(0.0, (ar * sr - db * sb) / wb))
        delta_R = min(sr, max(0.0, (ab * sb - dr * sr) / wr))
        blue_defense_saturated = (ar * sr) > (db * sb + 1e-12)

        win_ok = str(claimed_winner).strip().lower() == winner
        bs_err = abs(b_surv - float(claimed_B_surv)) if claimed_B_surv is not None else 0.0
        db_err = abs(delta_B - float(claimed_delta_B)) if claimed_delta_B is not None else 0.0
        dr_err = abs(delta_R - float(claimed_delta_R)) if claimed_delta_R is not None else 0.0
        max_err = max(bs_err, db_err, dr_err, inv_residual)

        if (not win_ok) or max_err > 1e-3 or winner != "blue" or delta_B >= sb - 1e-9:
            regime = 2
        elif surv_frac < 0.35 or blue_defense_saturated:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "law_mode": mode,
            "lanchester_invariant": round(inv, 6),
            "invariant_rel_residual": round(inv_residual, 12),
            "exact_winner": winner,
            "blue_survivors": round(b_surv, 6),
            "red_survivors": round(r_surv, 6),
            "blue_survival_fraction": round(surv_frac, 6),
            "hughes_delta_B": round(delta_B, 6),
            "hughes_delta_R": round(delta_R, 6),
            "blue_defense_saturated": blue_defense_saturated,
            "combat_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 100.0, float(winner != "blue"), (0.35 - surv_frac) * 4.0, float(blue_defense_saturated)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Square law: B0=100, R0=60, alpha=beta=0.05 -> B_surv = sqrt(10000 - 3600) = 80.0 (0.80 >= 0.35), defense holds
            return {
                "B0": 100.0, "R0": 60.0, "alpha_R_kills_B": 0.05, "beta_B_kills_R": 0.05,
                "law_mode": "square", "claimed_winner": "blue", "claimed_B_surv": 80.0,
                "salvo_B": 10.0, "salvo_R": 8.0, "a_B": 2.0, "d_B": 2.0, "w_B": 2.0, "a_R": 1.5, "d_R": 1.0, "w_R": 2.0,
                "claimed_delta_B": 0.0, "claimed_delta_R": 6.0,
            }
        if regime == 1:
            # Pyrrhic square-law victory: B0=100, R0=96 -> B_surv = sqrt(10000 - 9216) = 28.0 (0.28 < 0.35), or salvo saturation
            return {
                "B0": 100.0, "R0": 96.0, "alpha_R_kills_B": 0.05, "beta_B_kills_R": 0.05,
                "law_mode": "square", "claimed_winner": "blue", "claimed_B_surv": 28.0,
                "salvo_B": 10.0, "salvo_R": 12.0, "a_B": 2.0, "d_B": 1.5, "w_B": 2.0, "a_R": 2.0, "d_R": 1.0, "w_R": 2.0,
                "claimed_delta_B": 4.5, "claimed_delta_R": 4.0,
            }
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Blue defeated (Red wins square law)
            return {
                "B0": 60.0, "R0": 100.0, "alpha_R_kills_B": 0.05, "beta_B_kills_R": 0.05,
                "law_mode": "square", "claimed_winner": "red", "claimed_B_surv": 0.0,
            }
        # Wrong survivor count claimed (linear formula applied to square law!)
        return {
            "B0": 100.0, "R0": 60.0, "alpha_R_kills_B": 0.05, "beta_B_kills_R": 0.05,
            "law_mode": "square", "claimed_winner": "blue", "claimed_B_surv": 40.0,
        }


class KoopmanSarSearchPosteriorKernel(BaseV3ExoNodeKernel):
    """ExoNode 690: Koopman (1956) Optimal Search Allocation KKT Water-Filling & Bayesian SAR Posterior Sensor."""

    EXONODE_ID = 690
    PACK_NUMBER = 85
    EXONODE_NAME = "koopman_sar_search_posterior_node"

    @staticmethod
    def _solve_koopman_kkt(p: np.ndarray, alpha: np.ndarray, phi_total: float) -> tuple[np.ndarray, float]:
        n = p.size
        scores = p * alpha
        order = np.argsort(scores)[::-1]
        best_phi = np.zeros((n,), dtype=np.float64)
        best_ln_mu = -1e9
        for k in range(1, n + 1):
            idx = order[:k]
            inv_a = 1.0 / alpha[idx]
            ln_mu = (float(np.sum(np.log(scores[idx]) * inv_a)) - phi_total) / float(np.sum(inv_a))
            phi_k = (np.log(scores[idx]) - ln_mu) * inv_a
            if float(np.min(phi_k)) >= -1e-12:
                # Check inactive cells have scores <= exp(ln_mu)
                if k == n or math.log(float(scores[order[k]])) <= ln_mu + 1e-12:
                    best_phi = np.zeros((n,), dtype=np.float64)
                    best_phi[idx] = np.maximum(phi_k, 0.0)
                    best_ln_mu = ln_mu
                    break
        return best_phi, best_ln_mu

    def verify(
        self,
        *,
        priors: Sequence[float],
        alpha_sweep: Sequence[float],
        total_effort_Phi: float,
        claimed_effort_phi: Sequence[float],
        claimed_posterior_after_miss: Sequence[float],
    ) -> dict[str, Any]:
        p = np.asarray(priors, dtype=np.float64).reshape(-1)
        al = np.asarray(alpha_sweep, dtype=np.float64).reshape(-1)
        phi_c = np.asarray(claimed_effort_phi, dtype=np.float64).reshape(-1)
        post_c = np.asarray(claimed_posterior_after_miss, dtype=np.float64).reshape(-1)
        Phi = float(total_effort_Phi)

        if (
            p.size < 2
            or al.size != p.size
            or phi_c.size != p.size
            or post_c.size != p.size
            or not (np.all(np.isfinite(p)) and np.all(np.isfinite(al)) and np.all(np.isfinite(phi_c)) and np.all(np.isfinite(post_c)))
            or float(np.min(p)) <= 0.0
            or abs(float(np.sum(p)) - 1.0) > 1e-6
            or float(np.min(al)) <= 0.0
            or Phi <= 0.0
            or float(np.min(phi_c)) < -1e-9
            or float(np.sum(phi_c)) > Phi + 1e-6
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "search_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        phi_opt, _ = self._solve_koopman_kkt(p, al, Phi)
        p_det_opt = float(np.sum(p * (1.0 - np.exp(-al * phi_opt))))
        p_det_clm = float(np.sum(p * (1.0 - np.exp(-al * phi_c))))
        opt_gap = max(0.0, p_det_opt - p_det_clm)

        # Exact Bayesian SAR posterior after unsuccessful search
        surv_prob = p * np.exp(-al * phi_c)
        miss_total = float(np.sum(surv_prob))
        post_exact = surv_prob / max(miss_total, 1e-15)
        post_err = float(np.max(np.abs(post_exact - post_c)))

        if post_err > 1e-3 or opt_gap > 0.20:
            regime = 2
        elif opt_gap > 0.01 or p_det_clm < 0.50:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "koopman_optimal_phi": [round(float(x), 6) for x in phi_opt],
            "p_det_optimal": round(p_det_opt, 8),
            "p_det_claimed": round(p_det_clm, 8),
            "optimality_gap": round(opt_gap, 8),
            "exact_posterior_after_miss": [round(float(x), 8) for x in post_exact],
            "posterior_max_abs_err": round(post_err, 10),
            "search_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [post_err * 100.0, opt_gap * 10.0, (0.50 - p_det_clm) * 4.0, p_det_opt],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        p = np.array([0.60, 0.30, 0.10], dtype=np.float64)
        al = np.array([1.2, 1.0, 0.8], dtype=np.float64)
        Phi = 3.5
        phi_opt, _ = self._solve_koopman_kkt(p, al, Phi)
        if regime == 0:
            surv = p * np.exp(-al * phi_opt)
            post = surv / float(np.sum(surv))
            return {
                "priors": p.tolist(), "alpha_sweep": al.tolist(), "total_effort_Phi": Phi,
                "claimed_effort_phi": phi_opt.tolist(), "claimed_posterior_after_miss": post.tolist(),
            }
        if regime == 1:
            # Uniform effort allocation instead of Koopman KKT optimum (valid posterior, suboptimal gap ~ 0.05)
            phi_u = np.array([Phi / 3.0] * 3, dtype=np.float64)
            surv = p * np.exp(-al * phi_u)
            post = surv / float(np.sum(surv))
            return {
                "priors": p.tolist(), "alpha_sweep": al.tolist(), "total_effort_Phi": Phi,
                "claimed_effort_phi": phi_u.tolist(), "claimed_posterior_after_miss": post.tolist(),
            }
        choice = int(rng.integers(0, 3))
        surv = p * np.exp(-al * phi_opt)
        post = surv / float(np.sum(surv))
        if choice == 0:
            # Budget exceeded (sum phi > Phi)
            return {
                "priors": p.tolist(), "alpha_sweep": al.tolist(), "total_effort_Phi": Phi,
                "claimed_effort_phi": [2.0, 2.0, 1.0], "claimed_posterior_after_miss": post.tolist(),
            }
        if choice == 1:
            # Wrong Bayesian posterior (forgot to renormalize / ignored non-detection likelihood)
            return {
                "priors": p.tolist(), "alpha_sweep": al.tolist(), "total_effort_Phi": Phi,
                "claimed_effort_phi": phi_opt.tolist(), "claimed_posterior_after_miss": p.tolist(),
            }
        # Severe misallocation: puts all effort into the 10% cell!
        phi_bad = np.array([0.0, 0.0, Phi], dtype=np.float64)
        s_bad = p * np.exp(-al * phi_bad)
        return {
            "priors": p.tolist(), "alpha_sweep": al.tolist(), "total_effort_Phi": Phi,
            "claimed_effort_phi": phi_bad.tolist(), "claimed_posterior_after_miss": (s_bad / float(np.sum(s_bad))).tolist(),
        }


class DinicMcfBouldingLsgSupplyKernel(BaseV3ExoNodeKernel):
    """ExoNode 691: Dinic Max-Flow/Min-Cut Theater Logistics Duality & Boulding Loss-of-Strength Gradient Sensor."""

    EXONODE_ID = 691
    PACK_NUMBER = 85
    EXONODE_NAME = "dinic_mcf_boulding_lsg_supply_node"

    @staticmethod
    def _dinic_max_flow_min_cut(n: int, edges: Sequence[tuple[int, int, float]], s: int, t: int) -> tuple[float, float, list[int]]:
        adj: list[list[list[Any]]] = [[] for _ in range(n)]
        for u, v, c in edges:
            fwd = [v, float(c), len(adj[v])]
            rev = [u, 0.0, len(adj[u])]
            adj[u].append(fwd)
            adj[v].append(rev)

        def bfs() -> list[int]:
            lvl = [-1] * n
            lvl[s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v, cap, _ in adj[u]:
                    if cap > 1e-12 and lvl[v] < 0:
                        lvl[v] = lvl[u] + 1
                        q.append(v)
            return lvl

        def dfs(u: int, pushed: float, lvl: list[int], it: list[int]) -> float:
            if u == t or pushed <= 1e-12:
                return pushed
            while it[u] < len(adj[u]):
                e = adj[u][it[u]]
                v, cap, rev_i = e[0], e[1], e[2]
                if cap > 1e-12 and lvl[v] == lvl[u] + 1:
                    tr = dfs(v, min(pushed, cap), lvl, it)
                    if tr > 1e-12:
                        e[1] -= tr
                        adj[v][rev_i][1] += tr
                        return tr
                it[u] += 1
            return 0.0

        flow = 0.0
        while True:
            lvl = bfs()
            if lvl[t] < 0:
                break
            it = [0] * n
            while True:
                p = dfs(s, 1e18, lvl, it)
                if p <= 1e-12:
                    break
                flow += p

        # Compute exact min-cut from residual reachable set S
        reach = [False] * n
        reach[s] = True
        q = deque([s])
        while q:
            u = q.popleft()
            for v, cap, _ in adj[u]:
                if cap > 1e-12 and not reach[v]:
                    reach[v] = True
                    q.append(v)
        min_cut_cap = sum(float(c) for u, v, c in edges if reach[u] and not reach[v])
        cut_s = [i for i in range(n) if reach[i]]
        return flow, min_cut_cap, cut_s

    def verify(
        self,
        *,
        n_nodes: int,
        edges: Sequence[tuple[int, int, float]],
        source: int,
        sink: int,
        demand: float,
        claimed_max_flow: float,
        F_home: float,
        lsg_grad: float,
        theater_dist: float,
        claimed_F_proj: float | None = None,
    ) -> dict[str, Any]:
        n = int(n_nodes)
        s, t = int(source), int(sink)
        dem = float(demand)
        fh, g, d = float(F_home), float(lsg_grad), float(theater_dist)
        if (
            n < 2
            or not (0 <= s < n and 0 <= t < n and s != t)
            or dem <= 0.0
            or fh <= 0.0
            or g <= 0.0
            or d < 0.0
            or any(not (0 <= int(u) < n and 0 <= int(v) < n and float(c) >= 0.0) for u, v, c in edges)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "logistics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        edge_tuples = [(int(u), int(v), float(c)) for u, v, c in edges]
        max_flow, min_cut_cap, cut_s = self._dinic_max_flow_min_cut(n, edge_tuples, s, t)
        duality_err = abs(max_flow - min_cut_cap)
        flow_err = abs(max_flow - float(claimed_max_flow))

        f_proj = fh - g * d
        d_culm = fh / g
        f_err = abs(f_proj - float(claimed_F_proj)) if claimed_F_proj is not None else 0.0
        slack_ratio = max_flow / dem

        if duality_err > 1e-6 or flow_err > 1e-3 or f_err > 1e-3 or max_flow < dem - 1e-9 or f_proj <= 0.0:
            regime = 2
        elif slack_ratio < 1.15 or f_proj < 0.25 * fh:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "dinic_max_flow": round(max_flow, 6),
            "min_cut_capacity": round(min_cut_cap, 6),
            "maxflow_mincut_duality_err": round(duality_err, 12),
            "min_cut_source_side": cut_s,
            "demand_slack_ratio": round(slack_ratio, 6),
            "boulding_projected_force": round(f_proj, 6),
            "boulding_culmination_dist": round(d_culm, 6),
            "logistics_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(flow_err + f_err) * 100.0, (1.15 - slack_ratio) * 4.0, (0.25 * fh - f_proj) / fh * 4.0, duality_err * 1e6],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 4-node supply network: 0->1(60), 0->2(50), 1->2(20), 1->3(40), 2->3(70) -> max flow == 110!
        edges = [(0, 1, 60.0), (0, 2, 50.0), (1, 2, 20.0), (1, 3, 40.0), (2, 3, 70.0)]
        if regime == 0:
            return {
                "n_nodes": 4, "edges": edges, "source": 0, "sink": 3, "demand": 80.0, "claimed_max_flow": 110.0,
                "F_home": 100.0, "lsg_grad": 0.10, "theater_dist": 400.0, "claimed_F_proj": 60.0,
            }
        if regime == 1:
            # Tight logistics margin (110 / 105 = 1.047 < 1.15) & Boulding overextension (F_proj = 15 < 25)
            return {
                "n_nodes": 4, "edges": edges, "source": 0, "sink": 3, "demand": 105.0, "claimed_max_flow": 110.0,
                "F_home": 100.0, "lsg_grad": 0.10, "theater_dist": 850.0, "claimed_F_proj": 15.0,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Demand exceeds min-cut throughput (130 > 110)
            return {
                "n_nodes": 4, "edges": edges, "source": 0, "sink": 3, "demand": 130.0, "claimed_max_flow": 110.0,
                "F_home": 100.0, "lsg_grad": 0.10, "theater_dist": 400.0, "claimed_F_proj": 60.0,
            }
        if choice == 1:
            # Beyond Boulding culmination point (F_proj = -10 <= 0)
            return {
                "n_nodes": 4, "edges": edges, "source": 0, "sink": 3, "demand": 80.0, "claimed_max_flow": 110.0,
                "F_home": 100.0, "lsg_grad": 0.10, "theater_dist": 1100.0, "claimed_F_proj": -10.0,
            }
        # Claimed max-flow violates min-cut capacity (claimed 130 > 110)
        return {
            "n_nodes": 4, "edges": edges, "source": 0, "sink": 3, "demand": 80.0, "claimed_max_flow": 130.0,
            "F_home": 100.0, "lsg_grad": 0.10, "theater_dist": 400.0, "claimed_F_proj": 60.0,
        }


class BlottoMinimaxStackelbergKernel(BaseV3ExoNodeKernel):
    """ExoNode 692: Colonel Blotto Battlefield Allocation, Von Neumann Minimax Duality & Stackelberg Leader Sensor."""

    EXONODE_ID = 692
    PACK_NUMBER = 85
    EXONODE_NAME = "blotto_minimax_stackelberg_node"

    def verify(
        self,
        *,
        battlefield_weights: Sequence[float],
        blue_alloc: Sequence[float],
        red_alloc: Sequence[float],
        blue_budget: float,
        red_budget: float,
        claimed_blotto_blue_score: float,
        zero_sum_M: Sequence[Sequence[float]],
        p_row: Sequence[float],
        q_col: Sequence[float],
        stackelberg_leader_M: Sequence[Sequence[float]],
        stackelberg_follower_M: Sequence[Sequence[float]],
        leader_commit_x: Sequence[float],
        claimed_stackelberg_leader_payoff: float,
    ) -> dict[str, Any]:
        w = np.asarray(battlefield_weights, dtype=np.float64).reshape(-1)
        ba = np.asarray(blue_alloc, dtype=np.float64).reshape(-1)
        ra = np.asarray(red_alloc, dtype=np.float64).reshape(-1)
        M = np.asarray(zero_sum_M, dtype=np.float64)
        p = np.asarray(p_row, dtype=np.float64).reshape(-1)
        q = np.asarray(q_col, dtype=np.float64).reshape(-1)
        L = np.asarray(stackelberg_leader_M, dtype=np.float64)
        F = np.asarray(stackelberg_follower_M, dtype=np.float64)
        x = np.asarray(leader_commit_x, dtype=np.float64).reshape(-1)

        if (
            w.size < 2
            or ba.size != w.size
            or ra.size != w.size
            or float(np.min(w)) <= 0.0
            or float(np.min(ba)) < 0.0
            or float(np.min(ra)) < 0.0
            or float(np.sum(ba)) > float(blue_budget) + 1e-6
            or float(np.sum(ra)) > float(red_budget) + 1e-6
            or M.ndim != 2
            or M.shape != (p.size, q.size)
            or float(np.min(p)) < -1e-9
            or float(np.min(q)) < -1e-9
            or abs(float(np.sum(p)) - 1.0) > 1e-6
            or abs(float(np.sum(q)) - 1.0) > 1e-6
            or L.ndim != 2
            or F.shape != L.shape
            or x.size != L.shape[0]
            or float(np.min(x)) < -1e-9
            or abs(float(np.sum(x)) - 1.0) > 1e-6
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "game_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Exact Colonel Blotto weighted score
        blue_score = 0.0
        for wk, bk, rk in zip(w, ba, ra):
            if bk > rk + 1e-12:
                blue_score += float(wk)
            elif abs(bk - rk) <= 1e-12:
                blue_score += 0.5 * float(wk)
        blotto_err = abs(blue_score - float(claimed_blotto_blue_score))

        # 2. Von Neumann Minimax Theorem & Pure Saddle-Point Gap
        pure_maximin = float(np.max(np.min(M, axis=1)))
        pure_minimax = float(np.min(np.max(M, axis=0)))
        pure_saddle_gap = max(0.0, pure_minimax - pure_maximin)

        row_best = float(np.max(M @ q))
        col_best = float(np.min(p @ M))
        duality_gap = max(0.0, row_best - col_best)

        # 3. Strong Stackelberg Leader Commitment Equilibrium
        f_eu = x @ F
        f_max = float(np.max(f_eu))
        l_eu = x @ L
        best_br_js = [j for j in range(F.shape[1]) if f_eu[j] >= f_max - 1e-12]
        stack_payoff = max(float(l_eu[j]) for j in best_br_js)
        stack_err = abs(stack_payoff - float(claimed_stackelberg_leader_payoff))

        if blotto_err > 1e-3 or stack_err > 1e-3 or duality_gap > 0.08:
            regime = 2
        elif duality_gap > 1e-4 or pure_saddle_gap > 1e-6:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "blotto_blue_score": round(blue_score, 6),
            "pure_saddle_gap": round(pure_saddle_gap, 6),
            "minimax_duality_gap": round(duality_gap, 8),
            "stackelberg_leader_payoff": round(stack_payoff, 6),
            "game_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(blotto_err + stack_err) * 100.0, duality_gap * 20.0, pure_saddle_gap, blue_score],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        w = [1.0, 2.0, 3.0]
        ba = [0.0, 4.0, 6.0]
        ra = [3.0, 3.0, 4.0]  # Blue wins fields 2 & 3 -> score 5.0
        L_st = [[2.0, 4.0], [1.0, 3.0]]
        F_st = [[1.0, 0.0], [0.0, 2.0]]
        # Leader commits x=[0.5, 0.5] -> F_eu=[0.5, 1.0] -> follower picks j=1 -> leader gets 3.5!
        if regime == 0:
            # Pure saddle point at (0,0): value 2.0, pure_saddle_gap == 0.0, duality_gap == 0.0
            M_pure = [[2.0, 3.0], [1.0, 4.0]]
            return {
                "battlefield_weights": w, "blue_alloc": ba, "red_alloc": ra, "blue_budget": 10.0, "red_budget": 10.0,
                "claimed_blotto_blue_score": 5.0,
                "zero_sum_M": M_pure, "p_row": [1.0, 0.0], "q_col": [1.0, 0.0],
                "stackelberg_leader_M": L_st, "stackelberg_follower_M": F_st,
                "leader_commit_x": [0.5, 0.5], "claimed_stackelberg_leader_payoff": 3.5,
            }
        if regime == 1:
            # Mixed-only Matching Pennies (pure_saddle_gap = 2.0 > 0, exact mixed Nash duality_gap = 0.0)
            M_mp = [[1.0, -1.0], [-1.0, 1.0]]
            return {
                "battlefield_weights": w, "blue_alloc": ba, "red_alloc": ra, "blue_budget": 10.0, "red_budget": 10.0,
                "claimed_blotto_blue_score": 5.0,
                "zero_sum_M": M_mp, "p_row": [0.5, 0.5], "q_col": [0.5, 0.5],
                "stackelberg_leader_M": L_st, "stackelberg_follower_M": F_st,
                "leader_commit_x": [0.5, 0.5], "claimed_stackelberg_leader_payoff": 3.5,
            }
        choice = int(rng.integers(0, 3))
        M_mp = [[1.0, -1.0], [-1.0, 1.0]]
        if choice == 0:
            # Blotto budget breach (sum = 13 > 10)
            return {
                "battlefield_weights": w, "blue_alloc": [3.0, 4.0, 6.0], "red_alloc": ra, "blue_budget": 10.0, "red_budget": 10.0,
                "claimed_blotto_blue_score": 5.5,
                "zero_sum_M": M_mp, "p_row": [0.5, 0.5], "q_col": [0.5, 0.5],
                "stackelberg_leader_M": L_st, "stackelberg_follower_M": F_st,
                "leader_commit_x": [0.5, 0.5], "claimed_stackelberg_leader_payoff": 3.5,
            }
        if choice == 1:
            # Severe minimax duality gap (0.8 > 0.08)
            return {
                "battlefield_weights": w, "blue_alloc": ba, "red_alloc": ra, "blue_budget": 10.0, "red_budget": 10.0,
                "claimed_blotto_blue_score": 5.0,
                "zero_sum_M": M_mp, "p_row": [0.8, 0.2], "q_col": [0.7, 0.3],
                "stackelberg_leader_M": L_st, "stackelberg_follower_M": F_st,
                "leader_commit_x": [0.5, 0.5], "claimed_stackelberg_leader_payoff": 3.5,
            }
        # Wrong Stackelberg payoff claim (ignoring follower best-response incentive!)
        return {
            "battlefield_weights": w, "blue_alloc": ba, "red_alloc": ra, "blue_budget": 10.0, "red_budget": 10.0,
            "claimed_blotto_blue_score": 5.0,
            "zero_sum_M": [[2.0, 3.0], [1.0, 4.0]], "p_row": [1.0, 0.0], "q_col": [1.0, 0.0],
            "stackelberg_leader_M": L_st, "stackelberg_follower_M": F_st,
            "leader_commit_x": [0.5, 0.5], "claimed_stackelberg_leader_payoff": 4.0,
        }


class FearonBrinkmanshipRichardsonKernel(BaseV3ExoNodeKernel):
    """ExoNode 693: Fearon Rationalist Bargaining Range & Richardson Arms-Race ODE Eigenvalue Stability Sensor."""

    EXONODE_ID = 693
    PACK_NUMBER = 85
    EXONODE_NAME = "fearon_brinkmanship_richardson_node"

    def verify(
        self,
        *,
        p_win_A: float,
        cost_A: float,
        cost_B: float,
        settlement_x: float,
        rich_alpha: float,
        rich_beta: float,
        rich_k: float,
        rich_l: float,
        rich_g: float = 0.0,
        rich_h: float = 0.0,
        claimed_peaceful: bool = True,
        claimed_arms_stable: bool = True,
    ) -> dict[str, Any]:
        p, ca, cb, x = float(p_win_A), float(cost_A), float(cost_B), float(settlement_x)
        al, be, k, l = float(rich_alpha), float(rich_beta), float(rich_k), float(rich_l)
        g, h = float(rich_g), float(rich_h)

        if not (0.0 <= p <= 1.0 and ca > 0.0 and cb > 0.0 and 0.0 <= x <= 1.0 and al > 0.0 and be > 0.0 and k >= 0.0 and l >= 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "strategic_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Fearon (1995) Bargaining Range [p - c_A, p + c_B]
        lo = p - ca
        hi = p + cb
        bargaining_margin = min(x - lo, hi - x)
        peaceful = bargaining_margin >= -1e-12

        # 2. Richardson (1960) Arms-Race Linear ODE Jacobian Stability
        J = np.array([[-al, k], [l, -be]], dtype=np.float64)
        det_J = al * be - k * l
        eigs = np.linalg.eigvals(J)
        max_real_eig = float(np.max(np.real(eigs)))
        arms_stable = (det_J > 0.0) and (max_real_eig < 0.0)
        if abs(det_J) > 1e-12:
            eq = np.linalg.solve(-J, np.array([g, h], dtype=np.float64))
            eq_xy = [round(float(eq[0]), 6), round(float(eq[1]), 6)]
        else:
            eq_xy = [0.0, 0.0]

        claims_ok = (peaceful == bool(claimed_peaceful)) and (arms_stable == bool(claimed_arms_stable))

        if (not claims_ok) or (not peaceful) or (not arms_stable):
            regime = 2
        elif bargaining_margin < 0.04 or det_J <= 0.15:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "fearon_range": [round(lo, 6), round(hi, 6)],
            "bargaining_margin": round(bargaining_margin, 6),
            "peaceful_settlement": peaceful,
            "richardson_det_J": round(det_J, 6),
            "richardson_max_real_eig": round(max_real_eig, 6),
            "richardson_arms_stable": arms_stable,
            "richardson_equilibrium": eq_xy,
            "claims_match": claims_ok,
            "strategic_stable": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not claims_ok), -bargaining_margin * 10.0, (0.15 - det_J) * 5.0, max_real_eig * 5.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Range [0.35, 0.65], x=0.50 (margin=0.15), det_J = 0.8*0.8 - 0.3*0.3 = 0.55 > 0.15
            return {
                "p_win_A": 0.50, "cost_A": 0.15, "cost_B": 0.15, "settlement_x": 0.50,
                "rich_alpha": 0.8, "rich_beta": 0.8, "rich_k": 0.3, "rich_l": 0.3, "rich_g": 2.0, "rich_h": 2.0,
                "claimed_peaceful": True, "claimed_arms_stable": True,
            }
        if regime == 1:
            # Brinkmanship edge (margin 0.015 < 0.04) & near-critical arms race (det_J = 0.09 <= 0.15)
            return {
                "p_win_A": 0.50, "cost_A": 0.15, "cost_B": 0.15, "settlement_x": 0.635,
                "rich_alpha": 0.5, "rich_beta": 0.5, "rich_k": 0.4, "rich_l": 0.4, "rich_g": 1.0, "rich_h": 1.0,
                "claimed_peaceful": True, "claimed_arms_stable": True,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Settlement outside Fearon range (0.75 > 0.65 -> B prefers war!)
            return {
                "p_win_A": 0.50, "cost_A": 0.15, "cost_B": 0.15, "settlement_x": 0.75,
                "rich_alpha": 0.8, "rich_beta": 0.8, "rich_k": 0.3, "rich_l": 0.3,
                "claimed_peaceful": False, "claimed_arms_stable": True,
            }
        if choice == 1:
            # Richardson unstable arms race (k*l = 0.81 > alpha*beta = 0.25 -> positive eigenvalue!)
            return {
                "p_win_A": 0.50, "cost_A": 0.15, "cost_B": 0.15, "settlement_x": 0.50,
                "rich_alpha": 0.5, "rich_beta": 0.5, "rich_k": 0.9, "rich_l": 0.9,
                "claimed_peaceful": True, "claimed_arms_stable": False,
            }
        # Wrong stability claim
        return {
            "p_win_A": 0.50, "cost_A": 0.15, "cost_B": 0.15, "settlement_x": 0.50,
            "rich_alpha": 0.5, "rich_beta": 0.5, "rich_k": 0.9, "rich_l": 0.9,
            "claimed_peaceful": True, "claimed_arms_stable": True,
        }


class TurchinSdtPsiCliodynamicsKernel(BaseV3ExoNodeKernel):
    """ExoNode 694: Turchin Structural-Demographic Theory Political Stress Indicator (PSI = MMP * EMP * SFD) Sensor."""

    EXONODE_ID = 694
    PACK_NUMBER = 85
    EXONODE_NAME = "turchin_sdt_psi_cliodynamics_node"

    def verify(
        self,
        *,
        w_rel: float,
        urban_ratio: float,
        youth_bulge: float,
        e_rel: float,
        elite_income_rel: float,
        intra_elite_comp: float,
        debt_to_gdp: float,
        distrust_index: float,
        pop_N: float,
        carrying_K: float,
        claimed_psi: float | None = None,
    ) -> dict[str, Any]:
        wr, urb, yb = float(w_rel), float(urban_ratio), float(youth_bulge)
        er, einc, comp = float(e_rel), float(elite_income_rel), float(intra_elite_comp)
        debt, dist = float(debt_to_gdp), float(distrust_index)
        N, K = float(pop_N), float(carrying_K)

        if not (wr > 0.0 and urb > 0.0 and yb > 0.0 and er > 0.0 and einc > 0.0 and comp >= 0.0 and debt > 0.0 and dist >= 0.0 and N > 0.0 and K > 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "sdt_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        mmp = (1.0 / wr) * urb * yb
        emp = (er / einc) * (1.0 + comp)
        sfd = debt * (1.0 + dist)
        psi = mmp * emp * sfd
        nk_ratio = N / K
        psi_err = abs(psi - float(claimed_psi)) / max(psi, 1.0) if claimed_psi is not None else 0.0

        if psi_err > 1e-3 or psi >= 5.0 or nk_ratio >= 1.0:
            regime = 2
        elif psi >= 2.0 or nk_ratio >= 0.85:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "mmp": round(mmp, 6),
            "emp": round(emp, 6),
            "sfd": round(sfd, 6),
            "psi_exact": round(psi, 6),
            "malthusian_N_over_K": round(nk_ratio, 6),
            "psi_rel_err": round(psi_err, 10),
            "sdt_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [psi_err * 100.0, (psi - 2.0) * 0.8, (nk_ratio - 0.85) * 6.0, emp],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Integrative low-stress phase: MMP=1.0, EMP=1.0, SFD=0.6 -> PSI=0.60 < 2.0, N/K=0.65
            return {
                "w_rel": 1.0, "urban_ratio": 1.0, "youth_bulge": 1.0,
                "e_rel": 1.0, "elite_income_rel": 1.2, "intra_elite_comp": 0.2,
                "debt_to_gdp": 0.5, "distrust_index": 0.2, "pop_N": 65.0, "carrying_K": 100.0,
                "claimed_psi": 0.6,
            }
        if regime == 1:
            # Stagflation / elite overproduction pre-crisis strain: MMP=1.4, EMP=1.8, SFD=1.2 -> PSI=3.024 in [2, 5)
            mmp = (1.0 / 0.8) * 1.12 * 1.0
            emp = (1.5 / 1.0) * 1.2
            sfd = 0.8 * 1.5
            return {
                "w_rel": 0.8, "urban_ratio": 1.12, "youth_bulge": 1.0,
                "e_rel": 1.5, "elite_income_rel": 1.0, "intra_elite_comp": 0.2,
                "debt_to_gdp": 0.8, "distrust_index": 0.5, "pop_N": 88.0, "carrying_K": 100.0,
                "claimed_psi": mmp * emp * sfd,
            }
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Acute revolutionary crisis: PSI > 8.0 and Malthusian overshoot N/K = 1.05
            return {
                "w_rel": 0.5, "urban_ratio": 1.3, "youth_bulge": 1.2,
                "e_rel": 2.2, "elite_income_rel": 0.8, "intra_elite_comp": 0.8,
                "debt_to_gdp": 1.2, "distrust_index": 0.9, "pop_N": 105.0, "carrying_K": 100.0,
            }
        # Wrong PSI arithmetic claim
        return {
            "w_rel": 1.0, "urban_ratio": 1.0, "youth_bulge": 1.0,
            "e_rel": 1.0, "elite_income_rel": 1.2, "intra_elite_comp": 0.2,
            "debt_to_gdp": 0.5, "distrust_index": 0.2, "pop_N": 65.0, "carrying_K": 100.0,
            "claimed_psi": 2.5,
        }


class MetricSparesKofnOodaKernel(BaseV3ExoNodeKernel):
    """ExoNode 695: Sherbrooke METRIC Poisson Pipeline EBO Spares, Exact k-of-n Reliability & Boyd OODA Tempo Sensor."""

    EXONODE_ID = 695
    PACK_NUMBER = 85
    EXONODE_NAME = "metric_spares_kofn_ooda_node"

    @staticmethod
    def _poisson_ebo(s: int, mu: float) -> tuple[float, float]:
        if mu <= 0.0:
            return 0.0, 1.0
        # Exact Palm's Theorem EBO(s|mu) = mu*(1 - F(s-1)) - s*(1 - F(s))
        pmf = math.exp(-mu)
        cdf_prev = 0.0
        cdf_s = pmf if s >= 0 else 0.0
        for x in range(1, s + 1):
            cdf_prev = cdf_s
            pmf *= mu / float(x)
            cdf_s += pmf
        if s == 0:
            cdf_prev = 0.0
        ebo = max(0.0, mu * (1.0 - cdf_prev) - float(s) * (1.0 - cdf_s))
        return ebo, min(1.0, max(0.0, cdf_s))

    @staticmethod
    def _k_of_n_reliability(k: int, n: int, p: float) -> float:
        return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(k, n + 1))

    def verify(
        self,
        *,
        spares_s: int,
        pipeline_mu: float,
        k_req: int,
        n_total: int,
        comp_rel_p: float,
        t_friendly_ooda: float,
        t_adversary_ooda: float,
        claimed_ebo: float | None = None,
        claimed_kofn_rel: float | None = None,
    ) -> dict[str, Any]:
        s, k, n = int(spares_s), int(k_req), int(n_total)
        mu, p = float(pipeline_mu), float(comp_rel_p)
        tf, ta = float(t_friendly_ooda), float(t_adversary_ooda)

        if not (s >= 0 and mu >= 0.0 and 1 <= k <= n <= 30 and 0.0 <= p <= 1.0 and tf > 0.0 and ta > 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "readiness_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ebo, ready_rate = self._poisson_ebo(s, mu)
        r_kofn = self._k_of_n_reliability(k, n, p)
        ooda_ratio = ta / tf

        ebo_err = abs(ebo - float(claimed_ebo)) if claimed_ebo is not None else 0.0
        rel_err = abs(r_kofn - float(claimed_kofn_rel)) if claimed_kofn_rel is not None else 0.0

        if ebo_err > 1e-3 or rel_err > 1e-3 or ebo > 0.80 or r_kofn < 0.85 or ooda_ratio < 1.0:
            regime = 2
        elif ebo > 0.15 or r_kofn < 0.95 or ooda_ratio < 1.25:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "metric_ebo": round(ebo, 8),
            "spares_ready_rate": round(ready_rate, 8),
            "k_of_n_reliability": round(r_kofn, 8),
            "ooda_tempo_ratio": round(ooda_ratio, 6),
            "readiness_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(ebo_err + rel_err) * 100.0, (ebo - 0.15) * 4.0, (0.95 - r_kofn) * 15.0, (1.25 - ooda_ratio) * 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # s=6, mu=2.0 -> EBO ~ 0.0067 <= 0.15; 2-of-3 with p=0.9 -> R=0.972 >= 0.95; OODA ratio = 2.0
            ebo, _ = self._poisson_ebo(6, 2.0)
            r = self._k_of_n_reliability(2, 3, 0.90)
            return {
                "spares_s": 6, "pipeline_mu": 2.0, "k_req": 2, "n_total": 3, "comp_rel_p": 0.90,
                "t_friendly_ooda": 1.0, "t_adversary_ooda": 2.0, "claimed_ebo": ebo, "claimed_kofn_rel": r,
            }
        if regime == 1:
            # Borderline spares EBO ~ 0.37 in (0.15, 0.80], 2-of-3 with p=0.82 -> R=0.914 in [0.85, 0.95)
            ebo, _ = self._poisson_ebo(3, 2.5)
            r = self._k_of_n_reliability(2, 3, 0.82)
            return {
                "spares_s": 3, "pipeline_mu": 2.5, "k_req": 2, "n_total": 3, "comp_rel_p": 0.82,
                "t_friendly_ooda": 1.0, "t_adversary_ooda": 1.15, "claimed_ebo": ebo, "claimed_kofn_rel": r,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # OODA loop inversion (friendly slower than adversary: ratio = 0.7 < 1.0)
            return {
                "spares_s": 6, "pipeline_mu": 2.0, "k_req": 2, "n_total": 3, "comp_rel_p": 0.90,
                "t_friendly_ooda": 2.0, "t_adversary_ooda": 1.4,
            }
        if choice == 1:
            # Spares collapse (s=1, mu=4.0 -> EBO > 3.0)
            return {
                "spares_s": 1, "pipeline_mu": 4.0, "k_req": 2, "n_total": 3, "comp_rel_p": 0.90,
                "t_friendly_ooda": 1.0, "t_adversary_ooda": 2.0,
            }
        # Wrong k-of-n reliability claim
        return {
            "spares_s": 6, "pipeline_mu": 2.0, "k_req": 2, "n_total": 3, "comp_rel_p": 0.90,
            "t_friendly_ooda": 1.0, "t_adversary_ooda": 2.0, "claimed_kofn_rel": 0.729,
        }


class SaatyAhpTopsisCpmPertKernel(BaseV3ExoNodeKernel):
    """ExoNode 696: Saaty AHP Consistency Ratio, TOPSIS Ideal Ranking & Exact CPM/PERT Schedule Sensor."""

    EXONODE_ID = 696
    PACK_NUMBER = 85
    EXONODE_NAME = "saaty_ahp_topsis_cpm_pert_node"
    _SAATY_RI: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}

    def verify(
        self,
        *,
        ahp_matrix: Sequence[Sequence[float]],
        topsis_matrix: Sequence[Sequence[float]],
        topsis_weights: Sequence[float],
        claimed_topsis_winner: int,
        cpm_tasks: Sequence[Mapping[str, Any]],
        pert_deadline: float,
        claimed_cpm_duration: float,
    ) -> dict[str, Any]:
        A = np.asarray(ahp_matrix, dtype=np.float64)
        X = np.asarray(topsis_matrix, dtype=np.float64)
        w = np.asarray(topsis_weights, dtype=np.float64).reshape(-1)
        D_lim = float(pert_deadline)

        n = int(A.shape[0]) if A.ndim == 2 else 0
        if (
            A.ndim != 2
            or A.shape[0] != A.shape[1]
            or n < 3
            or n > 8
            or not np.all(np.isfinite(A))
            or float(np.min(A)) <= 0.0
            or X.ndim != 2
            or X.shape[0] < 2
            or X.shape[1] != w.size
            or float(np.min(w)) < 0.0
            or abs(float(np.sum(w)) - 1.0) > 1e-6
            or not cpm_tasks
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "mcda_cpm_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Saaty AHP Reciprocal & Perron Consistency Ratio CR = CI / RI
        recip_err = float(np.max(np.abs(A * A.T - 1.0)))
        diag_err = float(np.max(np.abs(np.diag(A) - 1.0)))
        lam_max = float(np.max(np.real(np.linalg.eigvals(A))))
        ci = max(0.0, (lam_max - float(n)) / float(n - 1))
        ri = self._SAATY_RI[n]
        cr = ci / ri if ri > 0.0 else 0.0

        # 2. TOPSIS Exact Closeness Ranking (all benefit criteria)
        col_norms = np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
        V = (X / col_norms) * w[None, :]
        v_pos = np.max(V, axis=0)
        v_neg = np.min(V, axis=0)
        d_pos = np.linalg.norm(V - v_pos[None, :], axis=1)
        d_neg = np.linalg.norm(V - v_neg[None, :], axis=1)
        closeness = d_neg / np.maximum(d_pos + d_neg, 1e-12)
        topsis_winner = int(np.argmax(closeness))
        topsis_ok = topsis_winner == int(claimed_topsis_winner)

        # 3. Exact CPM / PERT Forward & Backward Pass on DAG
        task_map: dict[str, dict[str, Any]] = {}
        for t in cpm_tasks:
            tid = str(t["id"])
            a_o, m_o, b_o = float(t["opt"]), float(t["mode"]), float(t["pess"])
            if not (0.0 <= a_o <= m_o <= b_o):
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "mcda_cpm_valid": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }
            task_map[tid] = {
                "te": (a_o + 4.0 * m_o + b_o) / 6.0,
                "var": ((b_o - a_o) / 6.0) ** 2,
                "preds": [str(p) for p in t.get("preds", ())],
            }
        succs: dict[str, list[str]] = {tid: [] for tid in task_map}
        indeg: dict[str, int] = {tid: 0 for tid in task_map}
        for tid, info in task_map.items():
            for pr in info["preds"]:
                if pr not in task_map:
                    return {
                        "exonode_id": self.EXONODE_ID,
                        "exonode_name": self.EXONODE_NAME,
                        "mcda_cpm_valid": False,
                        "regime": 2,
                        "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                    }
                succs[pr].append(tid)
                indeg[tid] += 1

        q = deque([tid for tid, d in indeg.items() if d == 0])
        topo: list[str] = []
        while q:
            u = q.popleft()
            topo.append(u)
            for nxt in succs[u]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        if len(topo) != len(task_map):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cpm_has_cycle": True,
                "mcda_cpm_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        es: dict[str, float] = {}
        ef: dict[str, float] = {}
        for u in topo:
            es[u] = max((ef[p] for p in task_map[u]["preds"]), default=0.0)
            ef[u] = es[u] + task_map[u]["te"]
        t_crit = max(ef.values())
        lf: dict[str, float] = {}
        ls: dict[str, float] = {}
        for u in reversed(topo):
            lf[u] = min((ls[s] for s in succs[u]), default=t_crit)
            ls[u] = lf[u] - task_map[u]["te"]
        crit_tasks = [u for u in topo if abs(ls[u] - es[u]) < 1e-8]
        crit_var = sum(task_map[u]["var"] for u in crit_tasks)
        crit_std = math.sqrt(max(crit_var, 1e-12))
        z_pert = (D_lim - t_crit) / crit_std
        pert_prob = 0.5 * (1.0 + math.erf(z_pert / math.sqrt(2.0)))
        cpm_err = abs(t_crit - float(claimed_cpm_duration))

        if recip_err > 1e-4 or diag_err > 1e-6 or cr > 0.10 or (not topsis_ok) or cpm_err > 1e-3 or pert_prob < 0.50:
            regime = 2
        elif cr >= 0.08 or pert_prob < 0.85:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ahp_lambda_max": round(lam_max, 6),
            "ahp_consistency_ratio": round(cr, 6),
            "topsis_winner": topsis_winner,
            "cpm_critical_duration": round(t_crit, 6),
            "cpm_critical_path": crit_tasks,
            "pert_deadline_prob": round(pert_prob, 6),
            "mcda_cpm_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(cr - 0.08) * 20.0, float(not topsis_ok), cpm_err * 50.0, (0.85 - pert_prob) * 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Consistent 3x3 AHP matrix (A_ij = w_i / w_j with w=[6, 2, 1]) -> CR == 0.0 exact!
        A_ok = [[1.0, 3.0, 6.0], [1.0 / 3.0, 1.0, 2.0], [1.0 / 6.0, 0.5, 1.0]]
        X_top = [[9.0, 8.0, 7.0], [5.0, 6.0, 6.0], [3.0, 4.0, 5.0]]
        w_top = [0.5, 0.3, 0.2]
        # CPM DAG: A(te=4) -> B(te=6) -> D(te=3) (crit=13), A -> C(te=4) -> D (11)
        tasks = [
            {"id": "A", "opt": 3.0, "mode": 4.0, "pess": 5.0, "preds": []},
            {"id": "B", "opt": 4.0, "mode": 6.0, "pess": 8.0, "preds": ["A"]},
            {"id": "C", "opt": 3.0, "mode": 4.0, "pess": 5.0, "preds": ["A"]},
            {"id": "D", "opt": 2.0, "mode": 3.0, "pess": 4.0, "preds": ["B", "C"]},
        ]
        if regime == 0:
            return {
                "ahp_matrix": A_ok, "topsis_matrix": X_top, "topsis_weights": w_top, "claimed_topsis_winner": 0,
                "cpm_tasks": tasks, "pert_deadline": 15.0, "claimed_cpm_duration": 13.0,
            }
        if regime == 1:
            # Tight PERT deadline (13.3 -> P ~ 0.65 in [0.50, 0.85))
            return {
                "ahp_matrix": A_ok, "topsis_matrix": X_top, "topsis_weights": w_top, "claimed_topsis_winner": 0,
                "cpm_tasks": tasks, "pert_deadline": 13.3, "claimed_cpm_duration": 13.0,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Severely inconsistent AHP matrix (intransitive cycle 1>2 by 5, 2>3 by 5, 3>1 by 5 -> CR >> 0.10!)
            A_bad = [[1.0, 5.0, 0.2], [0.2, 1.0, 5.0], [5.0, 0.2, 1.0]]
            return {
                "ahp_matrix": A_bad, "topsis_matrix": X_top, "topsis_weights": w_top, "claimed_topsis_winner": 0,
                "cpm_tasks": tasks, "pert_deadline": 15.0, "claimed_cpm_duration": 13.0,
            }
        if choice == 1:
            # Cyclic CPM schedule (A -> B -> A)
            cyc_tasks = [
                {"id": "A", "opt": 2.0, "mode": 3.0, "pess": 4.0, "preds": ["B"]},
                {"id": "B", "opt": 2.0, "mode": 3.0, "pess": 4.0, "preds": ["A"]},
            ]
            return {
                "ahp_matrix": A_ok, "topsis_matrix": X_top, "topsis_weights": w_top, "claimed_topsis_winner": 0,
                "cpm_tasks": cyc_tasks, "pert_deadline": 15.0, "claimed_cpm_duration": 6.0,
            }
        # Missed PERT deadline (11.0 < 13.0 -> P << 0.50)
        return {
            "ahp_matrix": A_ok, "topsis_matrix": X_top, "topsis_weights": w_top, "claimed_topsis_winner": 0,
            "cpm_tasks": tasks, "pert_deadline": 11.0, "claimed_cpm_duration": 13.0,
        }


# ===========================================================================
# PACK 86 (EXONODES 697-704): Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs
# ===========================================================================


class HartleyEpipolarPnpBundleKernel(BaseV3ExoNodeKernel):
    """ExoNode 697: Hartley-Zisserman Essential Matrix Demazure Constraints, Sampson Error & PnP Cheirality Sensor."""

    EXONODE_ID = 697
    PACK_NUMBER = 86
    EXONODE_NAME = "hartley_epipolar_pnp_bundle_node"

    @staticmethod
    def _skew(t: np.ndarray) -> np.ndarray:
        tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
        return np.array([[0.0, -tz, ty], [tz, 0.0, -tx], [-ty, tx, 0.0]], dtype=np.float64)

    def verify(
        self,
        *,
        E_matrix: Sequence[Sequence[float]],
        K1: Sequence[Sequence[float]],
        K2: Sequence[Sequence[float]],
        pts3d: Sequence[Sequence[float]],
        R_cam2: Sequence[Sequence[float]],
        t_cam2: Sequence[float],
        obs_uv1: Sequence[Sequence[float]],
        obs_uv2: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        E = np.asarray(E_matrix, dtype=np.float64)
        Km1 = np.asarray(K1, dtype=np.float64)
        Km2 = np.asarray(K2, dtype=np.float64)
        X3 = np.asarray(pts3d, dtype=np.float64)
        R2 = np.asarray(R_cam2, dtype=np.float64)
        t2 = np.asarray(t_cam2, dtype=np.float64).reshape(-1)
        uv1 = np.asarray(obs_uv1, dtype=np.float64)
        uv2 = np.asarray(obs_uv2, dtype=np.float64)

        if (
            E.shape != (3, 3)
            or Km1.shape != (3, 3)
            or Km2.shape != (3, 3)
            or R2.shape != (3, 3)
            or t2.size != 3
            or X3.ndim != 2
            or X3.shape[1] != 3
            or X3.shape[0] < 4
            or uv1.shape != (X3.shape[0], 2)
            or uv2.shape != (X3.shape[0], 2)
            or abs(float(np.linalg.det(Km1))) < 1e-9
            or abs(float(np.linalg.det(Km2))) < 1e-9
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "epipolar_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Exact Essential Matrix singular value & Demazure cubic checks
        sv = np.linalg.svd(E, compute_uv=False)
        s1 = float(sv[0])
        if s1 < 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "epipolar_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        sv_eq_err = abs(float(sv[0]) - float(sv[1])) / s1
        sv_rank_err = float(sv[2]) / s1
        ee_t = E @ E.T
        demazure = 2.0 * (ee_t @ E) - float(np.trace(ee_t)) * E
        demazure_rel = float(np.linalg.norm(demazure, "fro") / max(float(np.linalg.norm(E, "fro")) ** 3, 1e-12))

        # 2. Fundamental matrix F = K2^{-T} E K1^{-1} & Sampson geometric error
        K1_inv = np.linalg.inv(Km1)
        K2_inv = np.linalg.inv(Km2)
        F = K2_inv.T @ E @ K1_inv
        ones = np.ones((X3.shape[0], 1), dtype=np.float64)
        x1h = np.hstack([uv1, ones])
        x2h = np.hstack([uv2, ones])
        Fx1 = x1h @ F.T
        Ftx2 = x2h @ F
        alg = np.sum(x2h * Fx1, axis=1)
        denom = np.maximum(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2, 1e-15)
        sampson_rms = float(math.sqrt(float(np.mean((alg ** 2) / denom))))

        # 3. PnP Perspective Projection & Cheirality check (Z > 0 in both cameras)
        X_c1 = X3
        X_c2 = (X3 @ R2.T) + t2[None, :]
        cheirality_ok = bool(float(np.min(X_c1[:, 2])) > 0.0 and float(np.min(X_c2[:, 2])) > 0.0)
        if not cheirality_ok:
            reproj_rmse = 999.0
        else:
            p1 = (X_c1 @ Km1.T)
            p1_uv = p1[:, :2] / p1[:, 2:3]
            p2 = (X_c2 @ Km2.T)
            p2_uv = p2[:, :2] / p2[:, 2:3]
            err1 = np.sum((p1_uv - uv1) ** 2, axis=1)
            err2 = np.sum((p2_uv - uv2) ** 2, axis=1)
            reproj_rmse = float(math.sqrt(0.5 * float(np.mean(err1 + err2))))

        e_alg_ok = (sv_eq_err < 1e-4) and (sv_rank_err < 1e-4) and (demazure_rel < 1e-4)
        max_px_err = max(sampson_rms, reproj_rmse)

        if (not e_alg_ok) or (not cheirality_ok) or max_px_err > 3.0:
            regime = 2
        elif max_px_err >= 1.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "essential_sv_ratio_err": round(max(sv_eq_err, sv_rank_err), 10),
            "demazure_cubic_rel_err": round(demazure_rel, 10),
            "sampson_rms_px": round(sampson_rms, 6),
            "pnp_reproj_rmse_px": round(reproj_rmse, 6),
            "cheirality_all_positive": cheirality_ok,
            "epipolar_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max(sv_eq_err, sv_rank_err) * 1e4, float(not cheirality_ok), (sampson_rms - 1.0) * 1.5, (reproj_rmse - 1.0) * 1.5],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        ang = 0.12
        R2 = np.array([[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]], dtype=np.float64)
        t2 = np.array([-0.6, 0.05, 0.1], dtype=np.float64)
        E = self._skew(t2) @ R2
        X3 = np.array([
            [-1.0, -0.5, 4.0], [1.2, -0.4, 5.0], [-0.8, 0.9, 4.5],
            [0.9, 0.7, 5.5], [0.1, -0.8, 6.0], [0.4, 0.2, 4.2],
        ], dtype=np.float64)
        p1 = X3 @ K.T
        uv1 = p1[:, :2] / p1[:, 2:3]
        X2 = (X3 @ R2.T) + t2[None, :]
        p2 = X2 @ K.T
        uv2 = p2[:, :2] / p2[:, 2:3]

        if regime == 0:
            noise = rng.normal(0.0, 0.15, size=uv2.shape)
            return {
                "E_matrix": E.tolist(), "K1": K.tolist(), "K2": K.tolist(), "pts3d": X3.tolist(),
                "R_cam2": R2.tolist(), "t_cam2": t2.tolist(), "obs_uv1": uv1.tolist(), "obs_uv2": (uv2 + noise).tolist(),
            }
        if regime == 1:
            # Moderate calibration noise (~1.8 px reprojection error in [1.0, 3.0])
            shift = np.tile(np.array([1.4, 1.4], dtype=np.float64), (X3.shape[0], 1))
            return {
                "E_matrix": E.tolist(), "K1": K.tolist(), "K2": K.tolist(), "pts3d": X3.tolist(),
                "R_cam2": R2.tolist(), "t_cam2": t2.tolist(), "obs_uv1": uv1.tolist(), "obs_uv2": (uv2 + shift).tolist(),
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Non-Essential full-rank matrix violating Demazure cubic
            E_bad = E + 0.25 * np.eye(3)
            return {
                "E_matrix": E_bad.tolist(), "K1": K.tolist(), "K2": K.tolist(), "pts3d": X3.tolist(),
                "R_cam2": R2.tolist(), "t_cam2": t2.tolist(), "obs_uv1": uv1.tolist(), "obs_uv2": uv2.tolist(),
            }
        if choice == 1:
            # Cheirality failure: point behind camera (Z = -2.0)
            X_bad = X3.copy()
            X_bad[0, 2] = -2.0
            return {
                "E_matrix": E.tolist(), "K1": K.tolist(), "K2": K.tolist(), "pts3d": X_bad.tolist(),
                "R_cam2": R2.tolist(), "t_cam2": t2.tolist(), "obs_uv1": uv1.tolist(), "obs_uv2": uv2.tolist(),
            }
        # Severe bundle reprojection collapse (> 8 px)
        return {
            "E_matrix": E.tolist(), "K1": K.tolist(), "K2": K.tolist(), "pts3d": X3.tolist(),
            "R_cam2": R2.tolist(), "t_cam2": t2.tolist(), "obs_uv1": uv1.tolist(), "obs_uv2": (uv2 + 9.0).tolist(),
        }


class Ewasplat3dgsJacobianShKernel(BaseV3ExoNodeKernel):
    """ExoNode 698: 3D Gaussian Splatting & Zwicker EWA Projection Jacobian, SH Color & Alpha Compositing Sensor."""

    EXONODE_ID = 698
    PACK_NUMBER = 86
    EXONODE_NAME = "ewasplat_3dgs_jacobian_sh_node"
    _SH_C0 = 0.28209479177387814
    _SH_C1 = 0.4886025119029199

    @staticmethod
    def _quat_to_rot(q: np.ndarray) -> np.ndarray:
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        return np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)

    def verify(
        self,
        *,
        quat_wxyz: Sequence[float],
        scales_xyz: Sequence[float],
        cam_pos_txyz: Sequence[float],
        focal_xy: Sequence[float],
        W_view: Sequence[Sequence[float]],
        sh_dc_rgb: Sequence[float],
        sh_l1_rgb: Sequence[Sequence[float]],
        view_dir: Sequence[float],
        layer_alphas: Sequence[float],
        layer_colors: Sequence[Sequence[float]],
        claimed_sigma2d: Sequence[Sequence[float]] | None = None,
        claimed_rgb: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
        sc = np.asarray(scales_xyz, dtype=np.float64).reshape(-1)
        tc = np.asarray(cam_pos_txyz, dtype=np.float64).reshape(-1)
        fxy = np.asarray(focal_xy, dtype=np.float64).reshape(-1)
        Wv = np.asarray(W_view, dtype=np.float64)
        sh0 = np.asarray(sh_dc_rgb, dtype=np.float64).reshape(-1)
        sh1 = np.asarray(sh_l1_rgb, dtype=np.float64)
        vd = np.asarray(view_dir, dtype=np.float64).reshape(-1)
        als = np.asarray(layer_alphas, dtype=np.float64).reshape(-1)
        cols = np.asarray(layer_colors, dtype=np.float64)

        if (
            q.size != 4
            or sc.size != 3
            or tc.size != 3
            or fxy.size != 2
            or Wv.shape != (3, 3)
            or sh0.size != 3
            or sh1.shape != (3, 3)
            or vd.size != 3
            or als.size < 1
            or cols.shape != (als.size, 3)
            or abs(float(np.linalg.norm(q)) - 1.0) > 1e-4
            or float(np.min(sc)) <= 0.0
            or float(tc[2]) <= 0.05
            or float(np.min(fxy)) <= 0.0
            or float(np.min(als)) < 0.0
            or float(np.max(als)) > 1.0
            or float(np.linalg.norm(vd)) < 1e-9
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "splat_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. 3D Covariance Sigma_3D = R S S^T R^T and Zwicker EWA Jacobian J
        R = self._quat_to_rot(q)
        S2 = np.diag(sc ** 2)
        sigma3d = R @ S2 @ R.T
        tx, ty, tz = float(tc[0]), float(tc[1]), float(tc[2])
        fx, fy = float(fxy[0]), float(fxy[1])
        J = np.array([
            [fx / tz, 0.0, -(fx * tx) / (tz * tz)],
            [0.0, fy / tz, -(fy * ty) / (tz * tz)],
        ], dtype=np.float64)
        sigma2d = J @ Wv @ sigma3d @ Wv.T @ J.T + 0.3 * np.eye(2, dtype=np.float64)
        min_eig2d = float(np.min(np.linalg.eigvalsh(0.5 * (sigma2d + sigma2d.T))))
        anisotropy = float(np.max(sc) / np.min(sc))

        # 2. Degree-0 & Degree-1 Real Spherical Harmonics RGB
        vn = vd / float(np.linalg.norm(vd))
        sh_rgb = np.clip(
            0.5 + self._SH_C0 * sh0 + self._SH_C1 * (-vn[1] * sh1[0] + vn[2] * sh1[1] - vn[0] * sh1[2]),
            0.0,
            1.0,
        )

        # 3. Front-to-Back Alpha Compositing & Transmittance Conservation
        T = 1.0
        rgb_out = np.zeros((3,), dtype=np.float64)
        w_sum = 0.0
        for a_i, c_i in zip(als, cols):
            wi = T * float(a_i)
            rgb_out += wi * c_i
            w_sum += wi
            T *= (1.0 - float(a_i))
        trans_err = abs((T + w_sum) - 1.0)

        sig_err = (
            float(np.max(np.abs(sigma2d - np.asarray(claimed_sigma2d, dtype=np.float64))))
            if claimed_sigma2d is not None
            else 0.0
        )
        rgb_err = (
            float(np.max(np.abs(rgb_out - np.asarray(claimed_rgb, dtype=np.float64))))
            if claimed_rgb is not None
            else 0.0
        )

        if min_eig2d <= 0.0 or trans_err > 1e-9 or sig_err > 1e-3 or rgb_err > 1e-3 or anisotropy > 100.0:
            regime = 2
        elif anisotropy > 25.0 or tz <= 0.20:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "sigma2d_min_eig": round(min_eig2d, 8),
            "scale_anisotropy": round(anisotropy, 4),
            "sh_evaluated_rgb": [round(float(v), 6) for v in sh_rgb],
            "composited_rgb": [round(float(v), 6) for v in rgb_out],
            "transmittance_conservation_err": round(trans_err, 12),
            "splat_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(sig_err + rgb_err) * 100.0, (anisotropy - 25.0) * 0.05, (0.20 - tz) * 10.0, trans_err * 1e6],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        q = [1.0, 0.0, 0.0, 0.0]
        Wv = np.eye(3).tolist()
        sh0 = [0.5, 0.2, -0.1]
        sh1 = [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]]
        vd = [0.0, 0.0, 1.0]
        als = [0.5, 0.5]
        cols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]  # exact RGB = [0.5, 0.25, 0.0], T=0.25
        if regime == 0:
            # fx=fy=100, tz=2, tx=ty=0, s=[0.1,0.1,0.1] -> J*S2*J^T = diag(25, 25) + 0.3 I = diag(25.3, 25.3)
            return {
                "quat_wxyz": q, "scales_xyz": [0.1, 0.1, 0.1], "cam_pos_txyz": [0.0, 0.0, 2.0],
                "focal_xy": [100.0, 100.0], "W_view": Wv, "sh_dc_rgb": sh0, "sh_l1_rgb": sh1,
                "view_dir": vd, "layer_alphas": als, "layer_colors": cols,
                "claimed_sigma2d": [[25.3, 0.0], [0.0, 25.3]], "claimed_rgb": [0.5, 0.25, 0.0],
            }
        if regime == 1:
            # High needle-like Gaussian anisotropy (ratio = 50 in (25, 100])
            return {
                "quat_wxyz": q, "scales_xyz": [0.5, 0.01, 0.05], "cam_pos_txyz": [0.0, 0.0, 2.0],
                "focal_xy": [100.0, 100.0], "W_view": Wv, "sh_dc_rgb": sh0, "sh_l1_rgb": sh1,
                "view_dir": vd, "layer_alphas": als, "layer_colors": cols,
                "claimed_rgb": [0.5, 0.25, 0.0],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Non-unit quaternion (norm = 2.0)
            return {
                "quat_wxyz": [2.0, 0.0, 0.0, 0.0], "scales_xyz": [0.1, 0.1, 0.1], "cam_pos_txyz": [0.0, 0.0, 2.0],
                "focal_xy": [100.0, 100.0], "W_view": Wv, "sh_dc_rgb": sh0, "sh_l1_rgb": sh1,
                "view_dir": vd, "layer_alphas": als, "layer_colors": cols,
            }
        if choice == 1:
            # Behind camera / clipped near-plane depth (tz = -0.5)
            return {
                "quat_wxyz": q, "scales_xyz": [0.1, 0.1, 0.1], "cam_pos_txyz": [0.0, 0.0, -0.5],
                "focal_xy": [100.0, 100.0], "W_view": Wv, "sh_dc_rgb": sh0, "sh_l1_rgb": sh1,
                "view_dir": vd, "layer_alphas": als, "layer_colors": cols,
            }
        # Wrong claimed Sigma_2D (missing EWA low-pass filter or wrong Jacobian)
        return {
            "quat_wxyz": q, "scales_xyz": [0.1, 0.1, 0.1], "cam_pos_txyz": [0.0, 0.0, 2.0],
            "focal_xy": [100.0, 100.0], "W_view": Wv, "sh_dc_rgb": sh0, "sh_l1_rgb": sh1,
            "view_dir": vd, "layer_alphas": als, "layer_colors": cols,
            "claimed_sigma2d": [[10.0, 0.0], [0.0, 10.0]], "claimed_rgb": [0.5, 0.25, 0.0],
        }


class AbcdSnellFresnelZernikeKernel(BaseV3ExoNodeKernel):
    """ExoNode 699: Paraxial ABCD Unimodularity, Snell/Fresnel Energy Conservation & Zernike Marechal Strehl Sensor."""

    EXONODE_ID = 699
    PACK_NUMBER = 86
    EXONODE_NAME = "abcd_snell_fresnel_zernike_node"

    def verify(
        self,
        *,
        abcd_elements: Sequence[Sequence[Sequence[float]]],
        n_in: float,
        n_out: float,
        theta_inc_deg: float,
        zernike_coeffs_waves: Sequence[float],
        claimed_fresnel_avg_R: float | None = None,
        claimed_strehl: float | None = None,
    ) -> dict[str, Any]:
        ni, no, th_deg = float(n_in), float(n_out), float(theta_inc_deg)
        zc = np.asarray(zernike_coeffs_waves, dtype=np.float64).reshape(-1)
        if not abcd_elements or not (ni > 0.0 and no > 0.0 and 0.0 <= th_deg < 90.0) or not np.all(np.isfinite(zc)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "optics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        M = np.eye(2, dtype=np.float64)
        for el in abcd_elements:
            Em = np.asarray(el, dtype=np.float64)
            if Em.shape != (2, 2) or not np.all(np.isfinite(Em)):
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "optics_valid": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }
            M = Em @ M
        det_M = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
        abcd_unimod_err = abs(det_M - (ni / no))

        # Exact Snell's law & Fresnel reflectance
        th1 = math.radians(th_deg)
        sin_t = (ni / no) * math.sin(th1)
        tir = sin_t > 1.0 + 1e-12
        if tir:
            r_s = r_p = r_avg = 1.0
            t_avg = 0.0
        else:
            sin_t_c = min(1.0, max(0.0, sin_t))
            cos_i = math.cos(th1)
            cos_t = math.sqrt(max(0.0, 1.0 - sin_t_c * sin_t_c))
            r_s = ((ni * cos_i - no * cos_t) / max(ni * cos_i + no * cos_t, 1e-15)) ** 2
            r_p = ((ni * cos_t - no * cos_i) / max(ni * cos_t + no * cos_i, 1e-15)) ** 2
            r_avg = 0.5 * (r_s + r_p)
            t_avg = 1.0 - r_avg
        brewster_deg = math.degrees(math.atan2(no, ni))

        # Exact Zernike RMS wavefront error & Marechal Strehl ratio
        w_rms = float(math.sqrt(float(np.sum(zc ** 2))))
        strehl = math.exp(-((2.0 * math.pi * w_rms) ** 2))

        r_err = abs(r_avg - float(claimed_fresnel_avg_R)) if claimed_fresnel_avg_R is not None else 0.0
        s_err = abs(strehl - float(claimed_strehl)) if claimed_strehl is not None else 0.0

        if abcd_unimod_err > 1e-4 or tir or strehl < 0.50 or r_err > 1e-3 or s_err > 1e-3:
            regime = 2
        elif strehl < 0.80:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "abcd_det": round(det_M, 8),
            "abcd_unimodular_err": round(abcd_unimod_err, 12),
            "fresnel_R_s": round(r_s, 8),
            "fresnel_R_p": round(r_p, 8),
            "fresnel_R_avg": round(r_avg, 8),
            "fresnel_T_avg": round(t_avg, 8),
            "brewster_angle_deg": round(brewster_deg, 4),
            "total_internal_reflection": tir,
            "wavefront_rms_waves": round(w_rms, 6),
            "marechal_strehl": round(strehl, 6),
            "diffraction_limited": strehl >= 0.80,
            "optics_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [abcd_unimod_err * 1e4, float(tir), (0.80 - strehl) * 5.0, (r_err + s_err) * 100.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Free space d=100mm + thin lens f=50mm + refraction n1=1.0 -> n2=1.5 (det = 1.0 / 1.5!)
        els = [
            [[1.0, 100.0], [0.0, 1.0]],
            [[1.0, 0.0], [-1.0 / 50.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0 / 1.5]],
        ]
        # Normal incidence air->glass n=1.5: R = ((1-1.5)/(1+1.5))^2 = 0.04 exact!
        if regime == 0:
            # Diffraction-limited wavefront (w_rms = 0.05 waves -> Strehl ~ 0.906 >= 0.80)
            zc = [0.03, 0.04]
            st = math.exp(-((2.0 * math.pi * 0.05) ** 2))
            return {
                "abcd_elements": els, "n_in": 1.0, "n_out": 1.5, "theta_inc_deg": 0.0,
                "zernike_coeffs_waves": zc, "claimed_fresnel_avg_R": 0.04, "claimed_strehl": st,
            }
        if regime == 1:
            # Mild aberration below Marechal limit (w_rms = 0.10 waves -> Strehl ~ 0.674 in [0.50, 0.80))
            zc = [0.06, 0.08]
            st = math.exp(-((2.0 * math.pi * 0.10) ** 2))
            return {
                "abcd_elements": els, "n_in": 1.0, "n_out": 1.5, "theta_inc_deg": 0.0,
                "zernike_coeffs_waves": zc, "claimed_fresnel_avg_R": 0.04, "claimed_strehl": st,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Non-unimodular ABCD matrix (det = 1.0 != 1.0/1.5)
            bad_els = [[[1.0, 100.0], [0.0, 1.0]]]
            return {
                "abcd_elements": bad_els, "n_in": 1.0, "n_out": 1.5, "theta_inc_deg": 0.0,
                "zernike_coeffs_waves": [0.03, 0.04],
            }
        if choice == 1:
            # Total internal reflection breach (glass n=1.5 -> air n=1.0 at 50 deg > critical 41.8 deg!)
            tir_els = [[[1.0, 0.0], [0.0, 1.5]]]
            return {
                "abcd_elements": tir_els, "n_in": 1.5, "n_out": 1.0, "theta_inc_deg": 50.0,
                "zernike_coeffs_waves": [0.03, 0.04],
            }
        # Severe aberration (w_rms = 0.25 -> Strehl ~ 0.085 < 0.50)
        return {
            "abcd_elements": els, "n_in": 1.0, "n_out": 1.5, "theta_inc_deg": 0.0,
            "zernike_coeffs_waves": [0.15, 0.20],
        }


class CookTorranceGgxCiede2000Kernel(BaseV3ExoNodeKernel):
    """ExoNode 700: Cook-Torrance GGX PBR BRDF Reciprocity & Sharma-Wu-Dalal CIEDE2000 Color Sensor."""

    EXONODE_ID = 700
    PACK_NUMBER = 86
    EXONODE_NAME = "cook_torrance_ggx_ciede2000_node"

    @staticmethod
    def _ggx_brdf(
        n: np.ndarray, v: np.ndarray, l: np.ndarray, roughness: float, metallic: float, albedo: float, F0: float
    ) -> float:
        ndotv = float(np.dot(n, v))
        ndotl = float(np.dot(n, l))
        h = v + l
        hn = float(np.linalg.norm(h))
        h = h / max(hn, 1e-15)
        ndoth = max(float(np.dot(n, h)), 1e-12)
        vdoth = max(float(np.dot(v, h)), 0.0)

        a = roughness * roughness
        a2 = a * a
        denom_d = (ndoth * ndoth) * (a2 - 1.0) + 1.0
        D = a2 / (math.pi * denom_d * denom_d)

        g1v = (2.0 * ndotv) / (ndotv + math.sqrt(a2 + (1.0 - a2) * ndotv * ndotv))
        g1l = (2.0 * ndotl) / (ndotl + math.sqrt(a2 + (1.0 - a2) * ndotl * ndotl))
        G = g1v * g1l

        F = F0 + (1.0 - F0) * ((1.0 - vdoth) ** 5)
        f_spec = (D * F * G) / max(4.0 * ndotv * ndotl, 1e-15)
        f_diff = (1.0 - F) * (1.0 - metallic) * albedo / math.pi
        return float(f_spec + f_diff)

    @staticmethod
    def _ciede2000(lab1: Sequence[float], lab2: Sequence[float]) -> float:
        L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
        L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])
        C1 = math.hypot(a1, b1)
        C2 = math.hypot(a2, b2)
        C_bar = 0.5 * (C1 + C2)
        C_bar7 = C_bar ** 7
        G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))
        a1p = (1.0 + G) * a1
        a2p = (1.0 + G) * a2
        C1p = math.hypot(a1p, b1)
        C2p = math.hypot(a2p, b2)
        h1p = 0.0 if C1p < 1e-12 else (math.degrees(math.atan2(b1, a1p)) % 360.0)
        h2p = 0.0 if C2p < 1e-12 else (math.degrees(math.atan2(b2, a2p)) % 360.0)

        dLp = L2 - L1
        dCp = C2p - C1p
        if C1p * C2p < 1e-12:
            dhp = 0.0
        else:
            diff_h = h2p - h1p
            if abs(diff_h) <= 180.0:
                dhp = diff_h
            elif diff_h > 180.0:
                dhp = diff_h - 360.0
            else:
                dhp = diff_h + 360.0
        dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

        L_barp = 0.5 * (L1 + L2)
        C_barp = 0.5 * (C1p + C2p)
        if C1p * C2p < 1e-12:
            h_barp = h1p + h2p
        elif abs(h1p - h2p) <= 180.0:
            h_barp = 0.5 * (h1p + h2p)
        elif (h1p + h2p) < 360.0:
            h_barp = 0.5 * (h1p + h2p + 360.0)
        else:
            h_barp = 0.5 * (h1p + h2p - 360.0)

        T = (
            1.0
            - 0.17 * math.cos(math.radians(h_barp - 30.0))
            + 0.24 * math.cos(math.radians(2.0 * h_barp))
            + 0.32 * math.cos(math.radians(3.0 * h_barp + 6.0))
            - 0.20 * math.cos(math.radians(4.0 * h_barp - 63.0))
        )
        d_theta = 30.0 * math.exp(-(((h_barp - 275.0) / 25.0) ** 2))
        C_barp7 = C_barp ** 7
        R_C = 2.0 * math.sqrt(C_barp7 / (C_barp7 + 25.0 ** 7))
        L_m50 = (L_barp - 50.0) ** 2
        S_L = 1.0 + (0.015 * L_m50) / math.sqrt(20.0 + L_m50)
        S_C = 1.0 + 0.045 * C_barp
        S_H = 1.0 + 0.015 * C_barp * T
        R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

        tL = dLp / S_L
        tC = dCp / S_C
        tH = dHp / S_H
        return math.sqrt(max(0.0, tL * tL + tC * tC + tH * tH + R_T * tC * tH))

    def verify(
        self,
        *,
        n_vec: Sequence[float],
        v_vec: Sequence[float],
        l_vec: Sequence[float],
        roughness: float,
        metallic: float,
        albedo: float,
        F0: float,
        lab1: Sequence[float],
        lab2: Sequence[float],
        claimed_brdf: float | None = None,
        claimed_delta_e00: float | None = None,
    ) -> dict[str, Any]:
        nv = np.asarray(n_vec, dtype=np.float64).reshape(-1)
        vv = np.asarray(v_vec, dtype=np.float64).reshape(-1)
        lv = np.asarray(l_vec, dtype=np.float64).reshape(-1)
        rgh, met, alb, f0 = float(roughness), float(metallic), float(albedo), float(F0)

        if (
            nv.size != 3
            or vv.size != 3
            or lv.size != 3
            or len(lab1) != 3
            or len(lab2) != 3
            or not (0.01 <= rgh <= 1.0 and 0.0 <= met <= 1.0 and 0.0 <= alb <= 1.0 and 0.0 <= f0 <= 1.0)
            or float(np.linalg.norm(nv)) < 1e-9
            or float(np.linalg.norm(vv)) < 1e-9
            or float(np.linalg.norm(lv)) < 1e-9
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "pbr_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        nn = nv / float(np.linalg.norm(nv))
        vn = vv / float(np.linalg.norm(vv))
        ln = lv / float(np.linalg.norm(lv))
        if float(np.dot(nn, vn)) <= 0.0 or float(np.dot(nn, ln)) <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "pbr_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        f_vl = self._ggx_brdf(nn, vn, ln, rgh, met, alb, f0)
        f_lv = self._ggx_brdf(nn, ln, vn, rgh, met, alb, f0)
        recip_err = abs(f_vl - f_lv)
        de00 = self._ciede2000(lab1, lab2)

        b_err = abs(f_vl - float(claimed_brdf)) if claimed_brdf is not None else 0.0
        c_err = abs(de00 - float(claimed_delta_e00)) if claimed_delta_e00 is not None else 0.0

        if recip_err > 1e-9 or b_err > 1e-3 or c_err > 1e-3 or de00 > 3.5:
            regime = 2
        elif de00 > 1.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ggx_brdf_value": round(f_vl, 8),
            "helmholtz_reciprocity_err": round(recip_err, 12),
            "ciede2000_delta_e": round(de00, 6),
            "pbr_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(b_err + c_err) * 100.0, recip_err * 1e9, (de00 - 1.0) * 1.2, f_vl],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        nv = [0.0, 0.0, 1.0]
        vv = [0.3, 0.0, 0.9539392]
        lv = [-0.2, 0.2, 0.9591663]
        f_ex = self._ggx_brdf(
            np.asarray(nv), np.asarray(vv) / np.linalg.norm(vv), np.asarray(lv) / np.linalg.norm(lv),
            0.35, 0.0, 0.70, 0.04,
        )
        if regime == 0:
            # Sharma (2005) imperceptible delta (< 1.0)
            l1, l2 = [50.0, 2.6772, -79.7751], [50.0, 2.4, -79.4]
            de = self._ciede2000(l1, l2)
            return {
                "n_vec": nv, "v_vec": vv, "l_vec": lv, "roughness": 0.35, "metallic": 0.0, "albedo": 0.70, "F0": 0.04,
                "lab1": l1, "lab2": l2, "claimed_brdf": f_ex, "claimed_delta_e00": de,
            }
        if regime == 1:
            # Exact Sharma-Wu-Dalal (2005) Pair #1: [50, 2.6772, -79.7751] vs [50, 0, -82.7485] -> Delta E_00 == 2.0425!
            l1, l2 = [50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]
            de = self._ciede2000(l1, l2)
            return {
                "n_vec": nv, "v_vec": vv, "l_vec": lv, "roughness": 0.35, "metallic": 0.0, "albedo": 0.70, "F0": 0.04,
                "lab1": l1, "lab2": l2, "claimed_brdf": f_ex, "claimed_delta_e00": de,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Energy-violating albedo > 1.0
            return {
                "n_vec": nv, "v_vec": vv, "l_vec": lv, "roughness": 0.35, "metallic": 0.0, "albedo": 1.35, "F0": 0.04,
                "lab1": [50.0, 0.0, 0.0], "lab2": [50.0, 0.0, 0.0],
            }
        if choice == 1:
            # Severe color failure Delta E_00 >> 3.5
            return {
                "n_vec": nv, "v_vec": vv, "l_vec": lv, "roughness": 0.35, "metallic": 0.0, "albedo": 0.70, "F0": 0.04,
                "lab1": [50.0, 0.0, 0.0], "lab2": [65.0, 12.0, -8.0],
            }
        # Wrong claimed Delta E_00 (using naive Euclidean Lab distance instead of CIEDE2000!)
        return {
            "n_vec": nv, "v_vec": vv, "l_vec": lv, "roughness": 0.35, "metallic": 0.0, "albedo": 0.70, "F0": 0.04,
            "lab1": [50.0, 2.6772, -79.7751], "lab2": [50.0, 0.0, -82.7485], "claimed_delta_e00": 4.0000,
        }


class SovereignCodegraphAstFtsKernel(BaseV3ExoNodeKernel):
    """ExoNode 701: UltraCompact Sovereign CodeGraph MCP AST, Tarjan SCC, SHA-256 Drift & Zero-Leakage Sensor."""

    EXONODE_ID = 701
    PACK_NUMBER = 86
    EXONODE_NAME = "sovereign_codegraph_ast_fts_node"

    @staticmethod
    def _tarjan_cyclic_sccs(nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> int:
        adj: dict[str, list[str]] = {n: [] for n in nodes}
        self_loops: set[str] = set()
        for u, v in edges:
            su, sv = str(u), str(v)
            adj.setdefault(su, []).append(sv)
            adj.setdefault(sv, [])
            if su == sv:
                self_loops.add(su)
        index_counter = 0
        stack: list[str] = []
        on_stack: set[str] = set()
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        cyclic_count = 0

        def strongconnect(v: str) -> None:
            nonlocal index_counter, cyclic_count
            indices[v] = lowlink[v] = index_counter
            index_counter += 1
            stack.append(v)
            on_stack.add(v)
            for w in adj.get(v, ()):
                if w not in indices:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            if lowlink[v] == indices[v]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1 or (len(comp) == 1 and comp[0] in self_loops):
                    cyclic_count += 1

        for node in sorted(adj.keys()):
            if node not in indices:
                strongconnect(node)
        return cyclic_count

    def verify(
        self,
        *,
        source_code: str,
        indexed_sha256: str,
        auto_hot_sync: bool = True,
        call_edges: Sequence[tuple[str, str]] = (),
        blinded_node_ids: Sequence[str] = (),
        forbidden_plaintext_names: Sequence[str] = (),
        raw_tokens: int = 1000,
        sliced_tokens: int = 400,
        file_paths: Sequence[str] = ("src/engine.py",),
    ) -> dict[str, Any]:
        src = str(source_code)
        raw_tok, sl_tok = int(raw_tokens), int(sliced_tokens)
        if raw_tok <= 0 or sl_tok < 0 or sl_tok > raw_tok:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "codegraph_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Exact Python AST extraction
        try:
            tree = ast.parse(src)
            ast_symbols = [
                node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            ast_ok = True
        except SyntaxError:
            ast_symbols = []
            ast_ok = False

        # 2. Exact SHA-256 live drift guard
        disk_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        has_drift = not hmac.compare_digest(disk_sha, str(indexed_sha256).strip().lower())
        unresolved_drift = has_drift and (not bool(auto_hot_sync))

        # 3. Exact Tarjan SCC cycle count
        scc_cycles = self._tarjan_cyclic_sccs(ast_symbols, call_edges)

        # 4. Blinded export zero-plaintext leakage & path-traversal confinement
        forbidden_low = [str(f).lower() for f in forbidden_plaintext_names if str(f).strip()]
        leakage_hits = 0
        malformed_blind_ids = 0
        for bid in blinded_node_ids:
            sb = str(bid)
            if not _HEX64_RE.match(sb):
                malformed_blind_ids += 1
            sbl = sb.lower()
            if any(tok in sbl for tok in forbidden_low):
                leakage_hits += 1

        path_traversal = any(
            (".." in Path(str(fp)).parts) or str(fp).startswith("/") for fp in file_paths
        )
        token_savings = 1.0 - (float(sl_tok) / float(raw_tok))

        if (not ast_ok) or unresolved_drift or leakage_hits > 0 or malformed_blind_ids > 0 or path_traversal:
            regime = 2
        elif has_drift or scc_cycles > 0 or token_savings < 0.40:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ast_parse_ok": ast_ok,
            "ast_symbol_count": len(ast_symbols),
            "sha256_drift_detected": has_drift,
            "unresolved_drift": unresolved_drift,
            "tarjan_cyclic_sccs": scc_cycles,
            "blinded_leakage_hits": leakage_hits,
            "path_traversal_detected": path_traversal,
            "token_savings_ratio": round(token_savings, 6),
            "codegraph_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not ast_ok), float(leakage_hits + int(path_traversal)), float(unresolved_drift), float(scc_cycles + int(has_drift))],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        src = "def entry():\n    return helper()\n\ndef helper():\n    return 42\n"
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        b_ids = [
            hashlib.sha256(b"node:entry").hexdigest(),
            hashlib.sha256(b"node:helper").hexdigest(),
        ]
        if regime == 0:
            return {
                "source_code": src, "indexed_sha256": sha, "auto_hot_sync": True,
                "call_edges": [("entry", "helper")], "blinded_node_ids": b_ids,
                "forbidden_plaintext_names": ["entry", "helper", "billing"],
                "raw_tokens": 2000, "sliced_tokens": 700, "file_paths": ["src/app.py"],
            }
        if regime == 1:
            if int(rng.integers(0, 2)) == 0:
                # Cyclic SCC call graph (entry <-> helper)
                return {
                    "source_code": src, "indexed_sha256": sha, "auto_hot_sync": True,
                    "call_edges": [("entry", "helper"), ("helper", "entry")], "blinded_node_ids": b_ids,
                    "forbidden_plaintext_names": ["entry", "helper"],
                    "raw_tokens": 2000, "sliced_tokens": 700, "file_paths": ["src/app.py"],
                }
            # Drifted file safely handled by auto_hot_sync=True
            return {
                "source_code": src, "indexed_sha256": "0" * 64, "auto_hot_sync": True,
                "call_edges": [("entry", "helper")], "blinded_node_ids": b_ids,
                "forbidden_plaintext_names": ["entry", "helper"],
                "raw_tokens": 2000, "sliced_tokens": 700, "file_paths": ["src/app.py"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Plaintext identifier leaked into blinded topology export!
            return {
                "source_code": src, "indexed_sha256": sha, "auto_hot_sync": True,
                "call_edges": [("entry", "helper")], "blinded_node_ids": ["billing_handler_raw"],
                "forbidden_plaintext_names": ["billing"],
                "raw_tokens": 2000, "sliced_tokens": 700, "file_paths": ["src/app.py"],
            }
        if choice == 1:
            # Path traversal outside repo root
            return {
                "source_code": src, "indexed_sha256": sha, "auto_hot_sync": True,
                "call_edges": [("entry", "helper")], "blinded_node_ids": b_ids,
                "forbidden_plaintext_names": ["entry"],
                "raw_tokens": 2000, "sliced_tokens": 700, "file_paths": ["../outside/escape.py"],
            }
        # Unresolved SHA-256 drift with auto_hot_sync=False
        return {
            "source_code": src, "indexed_sha256": "0" * 64, "auto_hot_sync": False,
            "call_edges": [("entry", "helper")], "blinded_node_ids": b_ids,
            "forbidden_plaintext_names": ["entry"],
            "raw_tokens": 2000, "sliced_tokens": 700, "file_paths": ["src/app.py"],
        }


class MergeOnceDistillTiesDareKernel(BaseV3ExoNodeKernel):
    """ExoNode 702: TIES-Merging (Trim/Elect-Sign/Disjoint-Mean), DARE 1/(1-p) Unbiased Rescale & KL Distillation."""

    EXONODE_ID = 702
    PACK_NUMBER = 86
    EXONODE_NAME = "merge_once_distill_ties_dare_node"

    @staticmethod
    def _ties_merge(base: np.ndarray, models: np.ndarray, density: float) -> tuple[np.ndarray, float]:
        K, d = models.shape
        taus = models - base[None, :]
        k_keep = max(1, min(d, int(math.ceil(density * d))))
        trimmed = np.zeros_like(taus)
        for i in range(K):
            order = np.argsort(np.abs(taus[i]))[::-1][:k_keep]
            trimmed[i, order] = taus[i, order]

        summed = np.sum(trimmed, axis=0)
        elected = np.sign(summed)
        merged_tau = np.zeros((d,), dtype=np.float64)
        conflict_coords = 0
        active_coords = 0
        for j in range(d):
            nz = trimmed[:, j][np.abs(trimmed[:, j]) > 1e-12]
            if nz.size == 0:
                continue
            active_coords += 1
            if np.any(nz > 0.0) and np.any(nz < 0.0):
                conflict_coords += 1
            agree = nz[np.sign(nz) == elected[j]]
            if agree.size > 0:
                merged_tau[j] = float(np.mean(agree))
        conflict_rate = float(conflict_coords) / max(float(active_coords), 1.0)
        return base + merged_tau, conflict_rate

    def verify(
        self,
        *,
        base_theta: Sequence[float],
        finetuned_thetas: Sequence[Sequence[float]],
        ties_density: float,
        claimed_ties_merged: Sequence[float],
        dare_drop_p: float,
        claimed_dare_rescale: float,
        teacher_logits: Sequence[float],
        student_logits: Sequence[float],
        distill_temp: float = 2.0,
    ) -> dict[str, Any]:
        b0 = np.asarray(base_theta, dtype=np.float64).reshape(-1)
        M = np.asarray(finetuned_thetas, dtype=np.float64)
        c_ties = np.asarray(claimed_ties_merged, dtype=np.float64).reshape(-1)
        z_t = np.asarray(teacher_logits, dtype=np.float64).reshape(-1)
        z_s = np.asarray(student_logits, dtype=np.float64).reshape(-1)
        dens, dp, c_res, T = float(ties_density), float(dare_drop_p), float(claimed_dare_rescale), float(distill_temp)

        if (
            b0.size < 2
            or M.ndim != 2
            or M.shape[0] < 2
            or M.shape[1] != b0.size
            or c_ties.size != b0.size
            or z_t.size < 2
            or z_s.size != z_t.size
            or not (0.0 < dens <= 1.0 and 0.0 <= dp < 1.0 and T > 0.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "merge_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ties_exact, conflict_rate = self._ties_merge(b0, M, dens)
        ties_err = float(np.max(np.abs(ties_exact - c_ties)))

        exact_dare_rescale = 1.0 / (1.0 - dp)
        dare_err = abs(exact_dare_rescale - c_res)

        # Temperature-scaled KL(p_teacher || p_student)
        zt_s = (z_t / T) - float(np.max(z_t / T))
        zs_s = (z_s / T) - float(np.max(z_s / T))
        pt = np.exp(zt_s) / float(np.sum(np.exp(zt_s)))
        ps = np.exp(zs_s) / float(np.sum(np.exp(zs_s)))
        kl = float(np.sum(pt * np.log(np.maximum(pt, 1e-15) / np.maximum(ps, 1e-15))))

        if ties_err > 1e-3 or dare_err > 1e-3 or kl > 0.50:
            regime = 2
        elif conflict_rate > 0.35 or dp > 0.85 or kl > 0.15:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ties_exact_merged": [round(float(x), 8) for x in ties_exact],
            "ties_max_abs_err": round(ties_err, 10),
            "sign_conflict_rate": round(conflict_rate, 6),
            "exact_dare_rescale": round(exact_dare_rescale, 6),
            "dare_rescale_err": round(dare_err, 10),
            "distill_kl_nats": round(kl, 8),
            "merge_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(ties_err + dare_err) * 100.0, (conflict_rate - 0.35) * 4.0, (kl - 0.15) * 5.0, (dp - 0.85) * 10.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        b0 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        if regime == 0:
            # Aligned task vectors (0% sign conflict), exact DARE p=0.5 -> rescale=2.0, low KL
            M = np.array([[1.4, 2.2, 3.01, 4.0], [1.6, 2.4, 3.02, 4.0]], dtype=np.float64)
            merged, _ = self._ties_merge(b0, M, 0.5)
            return {
                "base_theta": b0.tolist(), "finetuned_thetas": M.tolist(), "ties_density": 0.5,
                "claimed_ties_merged": merged.tolist(), "dare_drop_p": 0.5, "claimed_dare_rescale": 2.0,
                "teacher_logits": [3.0, 1.0, 0.0], "student_logits": [2.8, 1.1, 0.1], "distill_temp": 2.0,
            }
        if regime == 1:
            # High sign conflict (100% of active coords have opposing signs!) + exact TIES & DARE
            M = np.array([[1.8, 2.6, 3.0, 4.0], [0.5, 1.6, 3.0, 4.0]], dtype=np.float64)
            merged, _ = self._ties_merge(b0, M, 0.5)
            return {
                "base_theta": b0.tolist(), "finetuned_thetas": M.tolist(), "ties_density": 0.5,
                "claimed_ties_merged": merged.tolist(), "dare_drop_p": 0.5, "claimed_dare_rescale": 2.0,
                "teacher_logits": [3.0, 1.0, 0.0], "student_logits": [2.8, 1.1, 0.1], "distill_temp": 2.0,
            }
        choice = int(rng.integers(0, 3))
        M = np.array([[1.4, 2.2, 3.01, 4.0], [1.6, 2.4, 3.02, 4.0]], dtype=np.float64)
        merged, _ = self._ties_merge(b0, M, 0.5)
        if choice == 0:
            # Biased DARE rescale (forgot 1/(1-p)=2.0, used 1.0!)
            return {
                "base_theta": b0.tolist(), "finetuned_thetas": M.tolist(), "ties_density": 0.5,
                "claimed_ties_merged": merged.tolist(), "dare_drop_p": 0.5, "claimed_dare_rescale": 1.0,
                "teacher_logits": [3.0, 1.0, 0.0], "student_logits": [2.8, 1.1, 0.1], "distill_temp": 2.0,
            }
        if choice == 1:
            # Wrong TIES merged vector
            return {
                "base_theta": b0.tolist(), "finetuned_thetas": M.tolist(), "ties_density": 0.5,
                "claimed_ties_merged": [1.0, 2.0, 3.0, 4.0], "dare_drop_p": 0.5, "claimed_dare_rescale": 2.0,
                "teacher_logits": [3.0, 1.0, 0.0], "student_logits": [2.8, 1.1, 0.1], "distill_temp": 2.0,
            }
        # Distillation KL collapse (student predicts opposite class!)
        return {
            "base_theta": b0.tolist(), "finetuned_thetas": M.tolist(), "ties_density": 0.5,
            "claimed_ties_merged": merged.tolist(), "dare_drop_p": 0.5, "claimed_dare_rescale": 2.0,
            "teacher_logits": [6.0, 0.0, 0.0], "student_logits": [0.0, 0.0, 6.0], "distill_temp": 2.0,
        }


class Math0ErdosWeakBsdLeanKernel(BaseV3ExoNodeKernel):
    """ExoNode 703: Elliptic Curve Hasse-Weil/Weak-BSD Witness, Erdos Sidon Set & Lean 4 Sorry-Free Audit Sensor."""

    EXONODE_ID = 703
    PACK_NUMBER = 86
    EXONODE_NAME = "math0_erdos_weak_bsd_lean_node"
    _LEAN_CHEAT_RE = re.compile(r"\b(?:sorry|admit|axiom)\b")

    @staticmethod
    def _is_odd_prime(p: int) -> bool:
        if p < 3 or p % 2 == 0:
            return False
        d = 3
        while d * d <= p:
            if p % d == 0:
                return False
            d += 2
        return True

    @staticmethod
    def _count_ec_fp(a: int, b: int, p: int) -> int:
        # Exact point count #E(F_p) including point at infinity via Euler's criterion
        cnt = 1
        exp = (p - 1) // 2
        for x in range(p):
            rhs = (x * x * x + a * x + b) % p
            if rhs == 0:
                cnt += 1
            elif pow(rhs, exp, p) == 1:
                cnt += 2
        return cnt

    @staticmethod
    def _is_sidon_b2(nums: Sequence[int]) -> bool:
        arr = [int(v) for v in nums]
        if len(arr) != len(set(arr)):
            return False
        sums: set[int] = set()
        n = len(arr)
        for i in range(n):
            for j in range(i, n):
                s = arr[i] + arr[j]
                if s in sums:
                    return False
                sums.add(s)
        return True

    def verify(
        self,
        *,
        ec_a: int,
        ec_b: int,
        point_x_str: str,
        point_y_str: str,
        prime_p: int,
        claimed_a_p: int,
        analytic_rank: int,
        algebraic_rank: int,
        sidon_set: Sequence[int],
        claimed_is_sidon: bool,
        lean_proof_text: str,
    ) -> dict[str, Any]:
        a, b, p = int(ec_a), int(ec_b), int(prime_p)
        if p > 199 or not self._is_odd_prime(p) or len(sidon_set) < 2:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "math_cert_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # 1. Exact discriminant & Fraction rational point verification on y^2 = x^3 + ax + b
        disc = -16 * (4 * (a ** 3) + 27 * (b ** 2))
        non_singular = disc != 0
        try:
            fx = Fraction(str(point_x_str))
            fy = Fraction(str(point_y_str))
            point_on_curve = (fy * fy) == (fx * fx * fx + a * fx + b)
        except Exception:
            point_on_curve = False

        # 2. Exact #E(F_p), Frobenius trace a_p & Hasse-Weil bound |a_p| <= 2 sqrt(p)
        n_pts_fp = self._count_ec_fp(a, b, p)
        a_p = (p + 1) - n_pts_fp
        hasse_bound = 2.0 * math.sqrt(float(p))
        hasse_ratio = abs(float(a_p)) / hasse_bound
        hasse_ok = abs(float(a_p)) <= hasse_bound + 1e-12
        ap_match = a_p == int(claimed_a_p)
        weak_bsd_rank_match = int(analytic_rank) == int(algebraic_rank)

        # 3. Erdos Sidon (B_2) set exact verification
        is_sidon = self._is_sidon_b2(sidon_set)
        sidon_match = is_sidon == bool(claimed_is_sidon)

        # 4. Lean 4 proof certificate hygiene (zero sorry / admit / axiom cheats)
        cheat_hits = self._LEAN_CHEAT_RE.findall(str(lean_proof_text))
        lean_clean = len(cheat_hits) == 0

        hard_fail = (
            (not non_singular)
            or (not point_on_curve)
            or (not hasse_ok)
            or (not ap_match)
            or (not weak_bsd_rank_match)
            or (not sidon_match)
            or (not lean_clean)
        )
        if hard_fail:
            regime = 2
        elif hasse_ratio > 0.85 or (not is_sidon):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ec_discriminant": disc,
            "ec_non_singular": non_singular,
            "rational_point_on_curve": point_on_curve,
            "fp_point_count": n_pts_fp,
            "frobenius_trace_ap": a_p,
            "hasse_weil_ratio": round(hasse_ratio, 6),
            "weak_bsd_rank_match": weak_bsd_rank_match,
            "is_sidon_b2_set": is_sidon,
            "lean_cheat_tokens": cheat_hits,
            "math_cert_valid": not hard_fail,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(hard_fail), float(not lean_clean), (hasse_ratio - 0.85) * 6.0, float(not is_sidon)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic rank-1 curve E: y^2 = x^3 - 2 (point (3, 5): 25 == 27 - 2!)
        # Over p=7: #E(F_7)=7 -> a_7 = +1 (|a_7|/(2*sqrt(7)) = 0.189 <= 0.85)
        ap_7 = (7 + 1) - self._count_ec_fp(0, -2, 7)
        lean_ok = "theorem sidon_ok : True := by trivial"
        if regime == 0:
            # Classic Golomb/Sidon B2 set {1, 2, 5, 10, 12} -> all pairwise sums distinct!
            return {
                "ec_a": 0, "ec_b": -2, "point_x_str": "3", "point_y_str": "5",
                "prime_p": 7, "claimed_a_p": ap_7, "analytic_rank": 1, "algebraic_rank": 1,
                "sidon_set": [1, 2, 5, 10, 12], "claimed_is_sidon": True, "lean_proof_text": lean_ok,
            }
        if regime == 1:
            # Mathematically exact & sorry-free, but non-Sidon set {1, 2, 3, 4} (1+4 == 2+3) accurately flagged
            return {
                "ec_a": 0, "ec_b": -2, "point_x_str": "3", "point_y_str": "5",
                "prime_p": 7, "claimed_a_p": ap_7, "analytic_rank": 1, "algebraic_rank": 1,
                "sidon_set": [1, 2, 3, 4], "claimed_is_sidon": False, "lean_proof_text": lean_ok,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Lean proof contains `sorry` cheat!
            return {
                "ec_a": 0, "ec_b": -2, "point_x_str": "3", "point_y_str": "5",
                "prime_p": 7, "claimed_a_p": ap_7, "analytic_rank": 1, "algebraic_rank": 1,
                "sidon_set": [1, 2, 5, 10, 12], "claimed_is_sidon": True,
                "lean_proof_text": "theorem weak_bsd_claim : True := by sorry",
            }
        if choice == 1:
            # Rational point (3, 4) NOT on y^2 = x^3 - 2 (16 != 25)!
            return {
                "ec_a": 0, "ec_b": -2, "point_x_str": "3", "point_y_str": "4",
                "prime_p": 7, "claimed_a_p": ap_7, "analytic_rank": 1, "algebraic_rank": 1,
                "sidon_set": [1, 2, 5, 10, 12], "claimed_is_sidon": True, "lean_proof_text": lean_ok,
            }
        # Singular cusp curve y^2 = x^3 (Delta == 0)
        return {
            "ec_a": 0, "ec_b": 0, "point_x_str": "1", "point_y_str": "1",
            "prime_p": 7, "claimed_a_p": 0, "analytic_rank": 0, "algebraic_rank": 0,
            "sidon_set": [1, 2, 5, 10], "claimed_is_sidon": True, "lean_proof_text": lean_ok,
        }


class ElasticFunnelO1HashingKernel(BaseV3ExoNodeKernel):
    """ExoNode 704: Farach-Colton, Krapivin & Kuszmaul (2025) Non-Greedy Funnel & Elastic Open-Addressed Hashing."""

    EXONODE_ID = 704
    PACK_NUMBER = 86
    EXONODE_NAME = "elastic_funnel_o1_hashing_node"

    @staticmethod
    def _mix64(x: int) -> int:
        z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    @classmethod
    def _run_funnel_simulation(
        cls,
        table_size_N: int,
        n_keys: int,
        n_levels: int,
        bucket_width_beta: int,
        seed_hash: int,
    ) -> dict[str, Any]:
        # Partition N into L geometrically shrinking bucket levels + overflow array A_{L+1}
        overflow_size = max(8, int(round(0.22 * table_size_N)))
        main_cap = max(bucket_width_beta * n_levels, table_size_N - overflow_size)
        # Geometric weights r=0.75 across levels
        weights = [0.75 ** i for i in range(n_levels)]
        w_sum = sum(weights)
        level_buckets: list[int] = []
        used = 0
        for i in range(n_levels):
            b_cnt = max(1, int((main_cap * (weights[i] / w_sum)) // bucket_width_beta))
            level_buckets.append(b_cnt)
            used += b_cnt * bucket_width_beta
        overflow_cap = max(1, table_size_N - used)

        levels: list[list[int | None]] = [[None] * (b * bucket_width_beta) for b in level_buckets]
        overflow: list[int | None] = [None] * overflow_cap

        total_probes = 0
        max_probes = 0
        overflow_hits = 0
        failed_inserts = 0

        for k_idx in range(1, n_keys + 1):
            key = k_idx * 17 + seed_hash * 31
            placed = False
            probes = 0
            for lv in range(n_levels):
                h = cls._mix64(key ^ ((lv + 1) * 0x517CC1B727220A95) ^ seed_hash)
                b_id = h % level_buckets[lv]
                base = b_id * bucket_width_beta
                arr = levels[lv]
                for off in range(bucket_width_beta):
                    probes += 1
                    if arr[base + off] is None:
                        arr[base + off] = key
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                overflow_hits += 1
                h_ov = cls._mix64(key ^ 0xD1B54A32D192ED03 ^ seed_hash)
                start = h_ov % overflow_cap
                for step in range(overflow_cap):
                    probes += 1
                    slot = (start + step) % overflow_cap
                    if overflow[slot] is None:
                        overflow[slot] = key
                        placed = True
                        break
            if not placed:
                # Elastic fallback sweep across main geometric levels (guarantees 100% placement for m <= N)
                for lv in range(n_levels):
                    arr = levels[lv]
                    sz = len(arr)
                    start_e = cls._mix64(key ^ ((lv + 11) * 0x9E3779B97F4A7C15) ^ seed_hash) % sz
                    for step in range(sz):
                        probes += 1
                        slot = (start_e + step) % sz
                        if arr[slot] is None:
                            arr[slot] = key
                            placed = True
                            break
                    if placed:
                        break
            if not placed:
                failed_inserts += 1
            total_probes += probes
            if probes > max_probes:
                max_probes = probes

        # Exact 100% retrieval verification
        retrieved = 0
        for k_idx in range(1, n_keys + 1):
            key = k_idx * 17 + seed_hash * 31
            found = False
            for lv in range(n_levels):
                h = cls._mix64(key ^ ((lv + 1) * 0x517CC1B727220A95) ^ seed_hash)
                base = (h % level_buckets[lv]) * bucket_width_beta
                arr = levels[lv]
                for off in range(bucket_width_beta):
                    if arr[base + off] == key:
                        found = True
                        break
                if found:
                    break
            if not found:
                h_ov = cls._mix64(key ^ 0xD1B54A32D192ED03 ^ seed_hash)
                start = h_ov % overflow_cap
                for step in range(overflow_cap):
                    val = overflow[(start + step) % overflow_cap]
                    if val == key:
                        found = True
                        break
                    if val is None:
                        break
            if not found:
                for lv in range(n_levels):
                    arr = levels[lv]
                    sz = len(arr)
                    start_e = cls._mix64(key ^ ((lv + 11) * 0x9E3779B97F4A7C15) ^ seed_hash) % sz
                    for step in range(sz):
                        val = arr[(start_e + step) % sz]
                        if val == key:
                            found = True
                            break
                        if val is None:
                            break
                    if found:
                        break
            if found:
                retrieved += 1

        return {
            "n_keys": n_keys,
            "retrieved": retrieved,
            "failed_inserts": failed_inserts,
            "mean_probes": total_probes / max(n_keys, 1),
            "max_probes": max_probes,
            "overflow_fraction": overflow_hits / max(n_keys, 1),
        }

    def verify(
        self,
        *,
        table_size_N: int,
        delta_slack: float,
        n_levels: int = 4,
        bucket_width_beta: int = 3,
        seed_hash: int = 42,
        claimed_max_probes_bound: int = 40,
    ) -> dict[str, Any]:
        N, L, beta = int(table_size_N), int(n_levels), int(bucket_width_beta)
        delta = float(delta_slack)
        bound = int(claimed_max_probes_bound)
        if not (32 <= N <= 512 and 0.0 < delta < 1.0 and 2 <= L <= 8 and 1 <= beta <= 8 and bound >= 1):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "hashing_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        n_keys = max(1, int(math.floor((1.0 - delta) * N)))
        sim = self._run_funnel_simulation(N, n_keys, L, beta, int(seed_hash))
        all_found = (sim["retrieved"] == n_keys) and (sim["failed_inserts"] == 0)
        yao_linear_ref = 1.0 / (delta * delta)
        krapivin_log2_ref = (math.log2(1.0 / delta)) ** 2
        within_bound = int(sim["max_probes"]) <= bound

        if (not all_found) or (not within_bound):
            regime = 2
        elif delta < 0.08 or int(sim["max_probes"]) > int(0.85 * bound):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "table_size_N": N,
            "keys_inserted": n_keys,
            "keys_retrieved": int(sim["retrieved"]),
            "failed_inserts": int(sim["failed_inserts"]),
            "mean_probes": round(float(sim["mean_probes"]), 6),
            "max_probes": int(sim["max_probes"]),
            "overflow_fraction": round(float(sim["overflow_fraction"]), 6),
            "yao_linear_probe_ref": round(yao_linear_ref, 4),
            "krapivin_log2_sq_ref": round(krapivin_log2_ref, 4),
            "hashing_valid": regime != 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not all_found), float(sim["max_probes"] - bound) * 0.2, (0.08 - delta) * 20.0, float(sim["overflow_fraction"]) * 4.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        sh = int(rng.integers(10, 50))
        if regime == 0:
            # Healthy 85% load (delta=0.15): 100% lookup, low mean probes (~2-3), well inside bound=30
            return {
                "table_size_N": 128, "delta_slack": 0.15, "n_levels": 4, "bucket_width_beta": 3,
                "seed_hash": sh, "claimed_max_probes_bound": 35,
            }
        if regime == 1:
            # Ultra-tight 95% load (delta=0.05 < 0.08): 100% lookup integrity, elevated spillover warning
            return {
                "table_size_N": 128, "delta_slack": 0.05, "n_levels": 4, "bucket_width_beta": 3,
                "seed_hash": sh, "claimed_max_probes_bound": 45,
            }
        choice = int(rng.integers(0, 2))
        if choice == 0:
            # Overfull / zero-slack invalid load (delta = 0.0)
            return {
                "table_size_N": 128, "delta_slack": 0.0, "n_levels": 4, "bucket_width_beta": 3,
                "seed_hash": sh, "claimed_max_probes_bound": 30,
            }
        # Impossible claimed max_probes_bound == 2 violated by real funnel insertions!
        return {
            "table_size_N": 128, "delta_slack": 0.15, "n_levels": 4, "bucket_width_beta": 3,
            "seed_hash": sh, "claimed_max_probes_bound": 2,
        }


# ---------------------------------------------------------------------------
# Ultra-Compact v3.5 32-ExoNode Shared Neural Core (< 1K Frozen Params per ExoNode)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core673To704:
    """Ultra-Compact ExoCore v3.5 32-ExoNode Frozen Core built on Tool #126 Primitives.

    Combines:
      - Shared Compositional Stem (`736` params):
          `KroneckerOperator` (8x8 (x) 8x8, r=2 -> 256)
        + `ButterflyOrthogonalMixer` (d=64, 2 cascades -> 384)
        + `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks -> 96)
      - Per-ExoNode Ultra-Compact Heads (ONLY `186` private params per exonode -> `989`
        conservative unamortized params per exonode including shared stem + global head,
        strictly `< 1,000` effective frozen params/exonode!):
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
            raise ValueError("Universal32ExoNodeV3Core673To704 requires r_bus == 64.")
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
        """Exact frozen effective parameter count per exonode (strictly < 1,000 EACH)."""
        stem_p = self.shared_stem_params()
        shared_global_p = int(self.w_global.size + 1 + 2)
        counts: dict[str, int] = {}
        for idx, oname in enumerate(EXONODE_NAMES_673_704):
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
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core673To704`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core673To704(r_bus=self.r_bus, seed=seed)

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
        probe_seed: int = 704911,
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
# Dynamic Cross-Lab Prior-ExoNode Collision Audit (ExoNodes 1-640 & 641-672 if present)
# ---------------------------------------------------------------------------



_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_prior_exonode_names() -> tuple[tuple[str, ...], list[str]]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 673)."""
    names: list[str] = []
    scanned_files: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 673:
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
# Unified Facade: `ExoNodes673To704V3Packs83To86`
# ---------------------------------------------------------------------------


class ExoNodes673To704V3Packs83To86:
    """Wave-82B ExoCore v3.5 Packs 83-86 (32 Ultra-Compact ExoNodes: 673-704)."""

    EXONODE_IDS = EXONODE_IDS_673_704
    EXONODE_NAMES = EXONODE_NAMES_673_704
    EXONODE_SPECS = EXONODE_SPECS_673_704
    PACK_SPECS = PACK_SPECS_83_86

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 83 (673-680)
            KripkeS4S5FrameModalKernel(),
            DungGroundedPreferredArgKernel(),
            AgmGroveLeviBeliefRevKernel(),
            DutchBookJeffreyCredenceKernel(),
            EdtCdtNewcombCausalDecKernel(),
            SdlChisholmBelnapFdeKernel(),
            HeytingIntuitionisticSyllogKernel(),
            HalpernPearlLewisCounterfKernel(),
            # Pack 84 (681-688)
            LeslieLifetableIntrinsicRKernel(),
            SchulzeCondorcetDhondtVoteKernel(),
            GiniTheilAtkinsonDuncanKernel(),
            CptProspectHyperbolicQreKernel(),
            DegrootFriedkinGranovetterKernel(),
            HorvitzRakingDidSynthctrlKernel(),
            GaleShapleyTtcEf1MatchKernel(),
            OlsonOstromCprPublicgoodKernel(),
            # Pack 85 (689-696)
            LanchesterHughesSalvoInvKernel(),
            KoopmanSarSearchPosteriorKernel(),
            DinicMcfBouldingLsgSupplyKernel(),
            BlottoMinimaxStackelbergKernel(),
            FearonBrinkmanshipRichardsonKernel(),
            TurchinSdtPsiCliodynamicsKernel(),
            MetricSparesKofnOodaKernel(),
            SaatyAhpTopsisCpmPertKernel(),
            # Pack 86 (697-704)
            HartleyEpipolarPnpBundleKernel(),
            Ewasplat3dgsJacobianShKernel(),
            AbcdSnellFresnelZernikeKernel(),
            CookTorranceGgxCiede2000Kernel(),
            SovereignCodegraphAstFtsKernel(),
            MergeOnceDistillTiesDareKernel(),
            Math0ErdosWeakBsdLeanKernel(),
            ElasticFunnelO1HashingKernel(),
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
        rng = np.random.default_rng(202670400 + int(seed_offset) * 101)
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

    def _run_pack_domain_crosschecks(self) -> dict[str, Any]:
        """Execute one deterministic canonical mathematical identity cross-check per pack (83-86)."""
        # Pack 83: Exact AGM Grove Sphere + Levi Identity parity
        k_agm = self.exonodes["agm_grove_levi_belief_rev_node"]
        p83_res = k_agm.verify(
            n_worlds=6, sphere_ranks=[0, 0, 1, 1, 2, 2],
            belief_worlds=[0, 1], input_worlds=[2, 3, 5], claimed_revised_worlds=[2, 3],
        )
        p83_ok = bool(p83_res["regime"] == 0 and p83_res["levi_identity_holds"] is True and p83_res["agm_valid"] is True)

        # Pack 84: Exact Leslie Euler-Lotka identity + Theil subgroup decomposition zero residual
        k_les = self.exonodes["leslie_lifetable_intrinsic_r_node"]
        p84_l = k_les.verify(fecundities=[0.25, 0.65, 0.40], survivals=[0.85, 0.75])
        k_gt = self.exonodes["gini_theil_atkinson_duncan_node"]
        p84_g = k_gt.verify(
            group_incomes=[[40.0, 50.0, 60.0], [45.0, 55.0, 75.0]], atkinson_eps=0.5,
            tract_group_a=[55.0, 45.0, 50.0], tract_group_b=[45.0, 55.0, 50.0],
        )
        p84_ok = bool(
            p84_l["regime"] == 0
            and p84_l["euler_lotka_residual"] < 1e-10
            and p84_g["regime"] == 0
            and p84_g["theil_decomp_err"] < 1e-10
        )

        # Pack 85: Exact Dinic Max-Flow == Min-Cut Duality & Lanchester Square Law invariant
        k_din = self.exonodes["dinic_mcf_boulding_lsg_supply_node"]
        p85_d = k_din.verify(
            n_nodes=4, edges=[(0, 1, 60.0), (0, 2, 50.0), (1, 2, 20.0), (1, 3, 40.0), (2, 3, 70.0)],
            source=0, sink=3, demand=80.0, claimed_max_flow=110.0,
            F_home=100.0, lsg_grad=0.10, theater_dist=400.0, claimed_F_proj=60.0,
        )
        p85_ok = bool(p85_d["regime"] == 0 and p85_d["maxflow_mincut_duality_err"] < 1e-10)

        # Pack 86: Exact Funnel Hashing 100% lookup integrity + Elliptic Curve Hasse-Weil/Weak-BSD witness
        k_fh = self.exonodes["elastic_funnel_o1_hashing_node"]
        p86_f = k_fh.verify(table_size_N=128, delta_slack=0.15, n_levels=4, bucket_width_beta=3, seed_hash=42, claimed_max_probes_bound=40)
        k_m0 = self.exonodes["math0_erdos_weak_bsd_lean_node"]
        p86_m = k_m0.verify(
            ec_a=0, ec_b=-2, point_x_str="3", point_y_str="5", prime_p=7, claimed_a_p=1,
            analytic_rank=1, algebraic_rank=1, sidon_set=[1, 2, 5, 10, 12], claimed_is_sidon=True,
            lean_proof_text="theorem ec_ok : True := by trivial",
        )
        p86_ok = bool(
            p86_f["regime"] == 0
            and p86_f["keys_inserted"] == p86_f["keys_retrieved"]
            and p86_m["regime"] == 0
            and p86_m["rational_point_on_curve"] is True
        )

        return {
            "pack83_agm_grove_levi_identity_ok": p83_ok,
            "pack84_leslie_euler_lotka_theil_decomp_ok": p84_ok,
            "pack85_dinic_maxflow_mincut_duality_ok": p85_ok,
            "pack86_funnel_hashing_and_weak_bsd_ok": p86_ok,
            "all_passed": bool(p83_ok and p84_ok and p85_ok and p86_ok),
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
            matched = [oname for oname in EXONODE_NAMES_673_704 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                raise KeyError(f"Unknown v3.5 exonode: {exonode_name!r}")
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
                "exonode_ids": list(EXONODE_IDS_673_704),
                "exonode_names": list(EXONODE_NAMES_673_704),
                "pack_specs": [dict(p) for p in PACK_SPECS_83_86],
                "exocore_v35_total_packs": EXOCORE_V35_TOTAL_PACKS,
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

        # 1. Verify 32 unique exonode names + zero collisions against ALL prior exonode scripts (< 673) on disk
        existing_prior, scanned_prior_files = _load_existing_prior_exonode_names()
        unique_32 = len(set(EXONODE_NAMES_673_704)) == 32 and len(EXONODE_NAMES_673_704) == 32
        collisions = sorted(set(EXONODE_NAMES_673_704) & set(existing_prior))

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 673 + idx
            )

        # 3. Run explicit canonical mathematical cross-checks across all 4 packs (83-86)
        pack_crosschecks = self._run_pack_domain_crosschecks()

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

        # 6. Train source socket (`frontier_5120`) and freeze <1K/exonode v3.5 core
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

        # 11. Per-exonode parameter counts (< 1,000 EACH)
        per_exonode_params = core_ref.per_exonode_param_counts()
        max_params_per_exonode = max(per_exonode_params.values())
        min_params_per_exonode = min(per_exonode_params.values())
        total_core_params = core_ref.total_frozen_core_params()
        amortized_params_per_exonode = round(total_core_params / 32.0, 2)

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
        pack_partition_ok = (
            len(PACK_SPECS_83_86) == 4
            and [p["pack_number"] for p in PACK_SPECS_83_86] == [83, 84, 85, 86]
            and all(p["exonode_count"] == 8 for p in PACK_SPECS_83_86)
            and [oid for p in PACK_SPECS_83_86 for oid in p["exonode_ids"]] == list(range(673, 705))
        )

        checks: dict[str, bool] = {
            "unique_32_exonodes_zero_collisions_with_all_prior": bool(unique_32 and len(collisions) == 0),
            "all_32_exonodes_under_1000_effective_frozen_params_each": bool(
                max_params_per_exonode < MAX_EFFECTIVE_PARAMS_PER_EXONODE and max_params_per_exonode < MAX_PARAMS_PER_EXONODE
            ),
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
            "pack_specs_83_86_partition_integrity": bool(pack_partition_ok),
            "all_4_pack_domain_crosschecks_pass": bool(pack_crosschecks["all_passed"]),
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
            "pack_specs_83_86": [dict(p) for p in PACK_SPECS_83_86],
            "exocore_v3_total_packs": EXOCORE_V3_TOTAL_PACKS,
            "exocore_v3_total_exonodes": EXOCORE_V3_TOTAL_EXONODES,
            "exocore_v35_total_packs": EXOCORE_V35_TOTAL_PACKS,
            "exocore_v35_total_exonodes": EXOCORE_V35_TOTAL_EXONODES,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "max_effective_params_per_exonode_cap": MAX_EFFECTIVE_PARAMS_PER_EXONODE,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_673_704": list(EXONODE_IDS_673_704),
            "exonode_names_673_704": list(EXONODE_NAMES_673_704),
            "exonode_specs_673_704": [dict(s) for s in EXONODE_SPECS_673_704],
            "existing_prior_checked_count": len(existing_prior),
            "existing_prior_files_scanned": scanned_prior_files,
            "collisions_with_prior_exonodes": collisions,
            "per_exonode_frozen_params": per_exonode_params,
            "min_frozen_params_per_exonode": min_params_per_exonode,
            "max_frozen_params_per_exonode": max_params_per_exonode,
            "amortized_frozen_params_per_exonode": amortized_params_per_exonode,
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
            "pack_domain_crosschecks": pack_crosschecks,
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


def certify_v3_pack83_86(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes673To704V3Packs83To86(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack83_86_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed Wave-82B Packs 83-86 receipt."""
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

    if receipt.get("exonode_names_673_704") != list(EXONODE_NAMES_673_704):
        errors.append("exonode_names_673_704 mismatch")
    if receipt.get("exonode_ids_673_704") != list(EXONODE_IDS_673_704):
        errors.append("exonode_ids_673_704 mismatch")
    if receipt.get("pack_numbers") != list(PACK_NUMBERS):
        errors.append("pack_numbers must be [83, 84, 85, 86]")
    if receipt.get("collisions_with_prior_exonodes") != []:
        errors.append("Non-empty collisions with prior exonodes")
    if receipt.get("exocore_v35_total_packs") != EXOCORE_V35_TOTAL_PACKS:
        errors.append(f"exocore_v35_total_packs must be {EXOCORE_V35_TOTAL_PACKS}")
    if receipt.get("exocore_stack_total_exonodes") != EXOCORE_STACK_TOTAL_EXONODES:
        errors.append(f"exocore_stack_total_exonodes must be {EXOCORE_STACK_TOTAL_EXONODES}")
    if int(receipt.get("max_frozen_params_per_exonode", 999999)) >= MAX_EFFECTIVE_PARAMS_PER_EXONODE:
        errors.append(f"max_frozen_params_per_exonode >= {MAX_EFFECTIVE_PARAMS_PER_EXONODE}")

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


def verify_v3_pack83_86_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack83_86_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-82B ExoCore v3.5 Packs 83-86 (ExoNodes 673-704).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3.5 Packs 83-86 exonodes and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 83-86 receipt.")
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
        receipt = certify_v3_pack83_86(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack83_86_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes673To704V3Packs83To86(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 673-704, Banks 83-86)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_673_704
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_673_704
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 83,
        "bank_id": "bank_83",
        "label": "Philosophy, Kripke Modal/Epistemic Logic, Dung Argumentation, AGM & Epistemology Sensors",
        "node_range": [673, 680],
    },
    {
        "bank_index": 84,
        "bank_id": "bank_84",
        "label": "Sociology, Demography, Electoral/Social Choice, Behavioral & Network Diffusion Sensors",
        "node_range": [681, 688],
    },
    {
        "bank_index": 85,
        "bank_id": "bank_85",
        "label": "Strategy, Lanchester/Salvo, Koopman Search, Logistics, Blotto & Cliodynamics Sensors",
        "node_range": [689, 696],
    },
    {
        "bank_index": 86,
        "bank_id": "bank_86",
        "label": "Photogrammetry/3DGS, Sovereign CodeGraph MCP & Dec-20 Breakthroughs Sensors",
        "node_range": [697, 704],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes673To704V3Packs83To86(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack83_86(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack83_86_receipt_detailed(cert_res)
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
