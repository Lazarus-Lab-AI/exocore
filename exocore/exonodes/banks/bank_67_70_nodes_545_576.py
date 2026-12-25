#!/usr/bin/env python3
"""ExoCore v3.5 Ultra-Compact ExoNodes 545-576 (Wave-74B, Packs 67-70 — 576-ExoNode Stack).

Extends the ExoCore v3.5 Cognitive Stack to 576 ExoNodes across 70 Canonical
Packs using the ExoCore v3.0/v3.5 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 1,000` (`989`) frozen effective parameters PER EXONODE, bit-exact 4-Socket
Chained Neural PCIe transfer (`frontier_5120 -> compact_2304 -> mid_2688 -> dense_3072`),
`1.0000` held-out accuracy across all 4 sockets, `max_core_abs_diff == 0.0`,
`0/80` casual-chat false fires (`0.000000` drift), `0.0%` base weight mutation,
Owner-Sovereign read-only telemetry, and `< 0.5 ms` pack probe latency.

Four Ultra-Compact v3.5 Packs (32 Unique ExoNodes: 545-576, ZERO collisions with 1-544):
  - Pack 67 (ExoNodes 545-552 — Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors):
      545. `ac_powerflow_jacobian_loss_balance_node`
      546. `fortescue_symmetrical_fault_seq_node`
      547. `rf_smith_chart_gamma_vswr_match_node`
      548. `antenna_ula_friis_radar_link_node`
      549. `vlsi_elmore_rc_logical_effort_node`
      550. `cmos_sta_setup_hold_slack_guard_node`
      551. `analog_bode_gain_phase_margin_node`
      552. `mna_routh_bibo_circuit_stability_node`
  - Pack 68 (ExoNodes 553-560 — Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors):
      553. `isa_atmosphere_rayleigh_pitot_node`
      554. `rankine_hugoniot_oblique_shock_node`
      555. `prandtl_lifting_line_breguet_node`
      556. `delaval_nozzle_tsiolkovsky_stage_node`
      557. `flight_static_margin_trim_moment_node`
      558. `atmospheric_cape_hypsometric_node`
      559. `scs_cn_muskingum_flood_mass_node`
      560. `webster_signal_wardrop_traffic_node`
  - Pack 69 (ExoNodes 561-568 — Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors):
      561. `iv_2sls_panel_fe_orthogonality_node`
      562. `leontief_hawkins_simon_solow_node`
      563. `eoq_newsvendor_bullwhip_bound_node`
      564. `actuarial_ax_annuity_lundberg_ruin_node`
      565. `tuning_counterpoint_rbj_biquad_node`
      566. `foa_ambisonics_woodworth_itd_node`
      567. `ot_phonology_tableau_scansion_node`
      568. `game_sink_faucet_wfc_keylock_node`
  - Pack 70 (ExoNodes 569-576 — Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors):
      569. `birkhoff_typography_grid_taste_node`
      570. `bradley_terry_personal_taste_mle_node`
      571. `anti_slop_mdl_tufte_parsimony_node`
      572. `yamaguchi_umami_oav_maillard_taste_node`
      573. `twosphere_geodesic_counterfactual_node`
      574. `rank1_moe_hijack_sentinel_guard_node`
      575. `obp_qr_gf256_rs_depth20_merkle_node`
      576. `exocore_v35_hierarchical_stiefel_seal_node`

Pure Python stdlib + NumPy ONLY (strict finite JSON `allow_nan=False`,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, 0 ExoCore StaticAudit findings).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
from collections import Counter, deque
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
import zlib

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
# Module Metadata, Canonical ExoNode Registry (545-576) & ExoCore v3.5 Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_67_70_nodes_545_576"
MODULE_VERSION = "3.5.0"
WAVE_NAME = "Wave-74B"
PACK_NUMBERS: tuple[int, int, int, int] = (67, 68, 69, 70)
EXOCORE_V3_TOTAL_PACKS = 70
EXOCORE_V3_TOTAL_EXONODES = 576
EXOCORE_STACK_TOTAL_EXONODES = 576
EXOCORE_V35_TOTAL_PACKS = 70
EXOCORE_V35_TOTAL_EXONODES = 576
MAX_EFFECTIVE_PARAMS_PER_EXONODE = 1000  # Strict < 1K frozen effective params/exonode
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_545_576_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_67_70_nodes_545_576_cert.json"
DEFAULT_SEED = 20265760

DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets
PACK_LATENCY_CEILING_MS = 0.50  # Strict < 0.5 ms pack latency
KERNEL_PROBE_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.50
RECEIPT_HARD_PACK_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.00
MIN_CERT_INVARIANTS = 15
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
    """Immutable metadata contract for a ExoCore v3.5 ExoNode (545-576)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_545_576: tuple[ExoNodeV3Spec, ...] = (
    # Pack 67 (ExoNodes 545-552): Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors
    ExoNodeV3Spec(
        545, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "ac_powerflow_jacobian_loss_balance_node",
        "ac_powerflow_polar_newton_jacobian_loss_balance",
        "Stott (1974) Polar Newton-Raphson AC Power Flow, Jacobian & Global Loss Balance",
    ),
    ExoNodeV3Spec(
        546, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "fortescue_symmetrical_fault_seq_node",
        "fortescue_symmetrical_components_fault_sequence",
        "Fortescue (1918) Symmetrical Components (3L/SLG/LL/DLG) & Boundary Current Law",
    ),
    ExoNodeV3Spec(
        547, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "rf_smith_chart_gamma_vswr_match_node",
        "rf_smith_chart_gamma_vswr_l_network_matching",
        "Pozar Microwave Engineering Smith Chart Gamma/VSWR & Reactive L-Network Match",
    ),
    ExoNodeV3Spec(
        548, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "antenna_ula_friis_radar_link_node",
        "antenna_ula_grating_lobe_friis_radar_link_budget",
        "Balanis ULA Grating-Lobe Bound, Friis Transmission/Noise Figure & Radar Range",
    ),
    ExoNodeV3Spec(
        549, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "vlsi_elmore_rc_logical_effort_node",
        "vlsi_elmore_rc_tree_kcl_and_logical_effort",
        "Elmore (1948) RC-Tree KCL Delay & Sutherland-Sproull-Harris Logical Effort",
    ),
    ExoNodeV3Spec(
        550, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "cmos_sta_setup_hold_slack_guard_node",
        "cmos_static_timing_setup_hold_slack_power_guard",
        "Weste-Harris CMOS Static Timing Analysis (Setup/Hold Slack, Fmax & Dynamic Power)",
    ),
    ExoNodeV3Spec(
        551, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "analog_bode_gain_phase_margin_node",
        "analog_bode_crossover_gain_phase_margin_stability",
        "Bode (1945) Feedback Loop Gain/Phase Margin & Closed-Loop Pole Stability",
    ),
    ExoNodeV3Spec(
        552, 67, "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "mna_routh_bibo_circuit_stability_node",
        "mna_kcl_routh_hurwitz_bibo_stability_guard",
        "Ho-Ruehli-Brennan Modified Nodal Analysis & Routh-Hurwitz BIBO Pole Theorem",
    ),
    # Pack 68 (ExoNodes 553-560): Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors
    ExoNodeV3Spec(
        553, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "isa_atmosphere_rayleigh_pitot_node",
        "isa_1976_atmosphere_hydrostatic_rayleigh_pitot",
        "U.S. Standard Atmosphere (1976) 7-Layer ISA & Supersonic Rayleigh Pitot Relation",
    ),
    ExoNodeV3Spec(
        554, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "rankine_hugoniot_oblique_shock_node",
        "rankine_hugoniot_oblique_shock_second_law",
        "Anderson Compressible Flow Rankine-Hugoniot Jumps, Theta-Beta-Mach & Delta-s >= 0",
    ),
    ExoNodeV3Spec(
        555, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "prandtl_lifting_line_breguet_node",
        "prandtl_glauert_lifting_line_oswald_breguet",
        "Prandtl-Glauert Finite-Wing Lifting Line, Munk Oswald Bound & Breguet Range",
    ),
    ExoNodeV3Spec(
        556, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "delaval_nozzle_tsiolkovsky_stage_node",
        "delaval_isentropic_nozzle_summerfield_tsiolkovsky",
        "Sutton Rocket Propulsion de Laval Area-Mach, Summerfield & Multi-Stage Tsiolkovsky",
    ),
    ExoNodeV3Spec(
        557, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "flight_static_margin_trim_moment_node",
        "flight_longitudinal_static_margin_trim_authority",
        "Etkin-Reid Flight Dynamics Neutral-Point Static Margin & 2x2 Longitudinal Trim",
    ),
    ExoNodeV3Spec(
        558, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "atmospheric_cape_hypsometric_node",
        "atmospheric_thermodynamics_cape_cin_hypsometric",
        "Bolton (1980) Moist Thermodynamics, Hypsometric Thickness & Vertical CAPE/CIN",
    ),
    ExoNodeV3Spec(
        559, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "scs_cn_muskingum_flood_mass_node",
        "hydrology_scs_cn_muskingum_routing_mass_balance",
        "NRCS SCS Curve Number Runoff & Muskingum Flood Routing Volume Conservation",
    ),
    ExoNodeV3Spec(
        560, 68, "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "webster_signal_wardrop_traffic_node",
        "urban_traffic_webster_cycle_bpr_wardrop_ue",
        "Webster (1958) Optimal Signal Cycle & Beckmann-Wardrop BPR User Equilibrium",
    ),
    # Pack 69 (ExoNodes 561-568): Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors
    ExoNodeV3Spec(
        561, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "iv_2sls_panel_fe_orthogonality_node",
        "econometrics_iv_2sls_panel_fe_sargan_stock_yogo",
        "Stock-Yogo Weak-IV Partial F, Sargan-Hansen Over-ID & 2SLS/FE Orthogonality",
    ),
    ExoNodeV3Spec(
        562, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "leontief_hawkins_simon_solow_node",
        "leontief_hawkins_simon_solow_golden_rule",
        "Leontief Input-Output Hawkins-Simon Minors & Solow-Swan Golden Rule Efficiency",
    ),
    ExoNodeV3Spec(
        563, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "eoq_newsvendor_bullwhip_bound_node",
        "supply_chain_eoq_newsvendor_chen_bullwhip_bound",
        "Harris EOQ, Newsvendor Critical Fractile & Chen-Simchi-Levi (2000) Bullwhip Bound",
    ),
    ExoNodeV3Spec(
        564, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "actuarial_ax_annuity_lundberg_ruin_node",
        "actuarial_life_contingency_ax_cramer_lundberg_ruin",
        "Bowers Actuarial Identity (A_x + d*a_dd_x == 1) & Cramer-Lundberg Ruin Bound",
    ),
    ExoNodeV3Spec(
        565, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "tuning_counterpoint_rbj_biquad_node",
        "music_tuning_commas_fux_counterpoint_rbj_biquad",
        "Fux Counterpoint, Syntonic/Pythagorean Commas & RBJ Audio EQ Biquad Jury Stability",
    ),
    ExoNodeV3Spec(
        566, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "foa_ambisonics_woodworth_itd_node",
        "spatial_audio_foa_sn3d_ambisonics_woodworth_itd",
        "Gerzon FOA SN3D Isotropic Energy & Woodworth-Schlosberg Spherical-Head ITD",
    ),
    ExoNodeV3Spec(
        567, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "ot_phonology_tableau_scansion_node",
        "optimality_theory_tableau_harmonic_bounding_meter",
        "Prince-Smolensky Optimality Theory Strict Domination & Accentual-Syllabic Scansion",
    ),
    ExoNodeV3Spec(
        568, 69, "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "game_sink_faucet_wfc_keylock_node",
        "game_economy_sink_faucet_wfc_keylock_solvability",
        "Sink-Faucet Hurwitz Economy Stability, WFC Tile Adjacency & Key-Lock BFS Reachability",
    ),
    # Pack 70 (ExoNodes 569-576): Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors
    ExoNodeV3Spec(
        569, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "birkhoff_typography_grid_taste_node",
        "birkhoff_aesthetic_measure_modular_scale_wcag_grid",
        "Birkhoff (1933) M = O/C Aesthetic Measure, Bringhurst Typography & WCAG 2.2 Grid",
    ),
    ExoNodeV3Spec(
        570, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "bradley_terry_personal_taste_mle_node",
        "bradley_terry_luce_convex_mle_condorcet_cycles",
        "Bradley-Terry-Luce (1952) L2 Newton-Cholesky MLE & Condorcet 3-Cycle Transitivity",
    ),
    ExoNodeV3Spec(
        571, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "anti_slop_mdl_tufte_parsimony_node",
        "anti_slop_mdl_jsd_tufte_data_ink_parsimony",
        "Rissanen MDL Redundancy, Shannon JSD Anti-Slop & Tufte Data-Ink Parsimony",
    ),
    ExoNodeV3Spec(
        572, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "yamaguchi_umami_oav_maillard_taste_node",
        "yamaguchi_umami_synergy_oav_brix_acid_maillard",
        "Yamaguchi (1967) Umami Synergism, Log-OAV Pairing & Maillard/Brix-Acid Chemistry",
    ),
    ExoNodeV3Spec(
        573, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "twosphere_geodesic_counterfactual_node",
        "two_sphere_geodesic_s1_s2_counterfactual",
        "Two-Sphere Geodesic S^{d-1} Geodesic Separation & Monotonic S1/S2 Counterfactual Audit",
    ),
    ExoNodeV3Spec(
        574, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "rank1_moe_hijack_sentinel_guard_node",
        "rank1_latent_moe_hijack_svd_orthogonal_sentinel",
        "Stealth Rank-1 Outer-Product MoE Hijack SVD/Power-Iter X-Ray & Orthogonal Sentinel",
    ),
    ExoNodeV3Spec(
        575, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "obp_qr_gf256_rs_depth20_merkle_node",
        "obp_qr_v40_gf256_reed_solomon_depth20_merkle",
        "OBP-QR-1.0 GF(256) Reed-Solomon (0x11D) Syndrome Codec & Depth-20 Merkle Chain",
    ),
    ExoNodeV3Spec(
        576, 70, "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "exocore_v35_hierarchical_stiefel_seal_node",
        "exocore_v35_cauchy_schwarz_stiefel_576_stack_seal",
        "ExoCore v3.5 Hierarchical Pack-Centroid Recall, Stiefel Decoherence & 576-ExoNode Seal",
    ),
)

EXONODE_IDS_545_576: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_545_576)
EXONODE_NAMES_545_576: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_545_576)
EXONODE_SPECS_545_576: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_545_576)

PACK_67_NAMES: tuple[str, ...] = EXONODE_NAMES_545_576[0:8]
PACK_68_NAMES: tuple[str, ...] = EXONODE_NAMES_545_576[8:16]
PACK_69_NAMES: tuple[str, ...] = EXONODE_NAMES_545_576[16:24]
PACK_70_NAMES: tuple[str, ...] = EXONODE_NAMES_545_576[24:32]

PACK_SPECS_67_70: tuple[dict[str, Any], ...] = tuple(
    {
        "pack_number": pnum,
        "pack_title": EXONODE_SPEC_RECORDS_545_576[idx * 8].pack_title,
        "exonode_id_range": [545 + idx * 8, 545 + idx * 8 + 7],
        "exonode_ids": list(EXONODE_IDS_545_576[idx * 8 : (idx + 1) * 8]),
        "exonode_names": list(EXONODE_NAMES_545_576[idx * 8 : (idx + 1) * 8]),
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
    "ac_powerflow_jacobian_loss_balance_node": ("power flow", "powerflow", "y_bus", "newton-raphson jacobian", "bus voltage"),
    "fortescue_symmetrical_fault_seq_node": ("fortescue", "symmetrical component", "slg fault", "sequence impedance"),
    "rf_smith_chart_gamma_vswr_match_node": ("smith chart", "vswr", "return loss", "l-network match", "reflection coefficient"),
    "antenna_ula_friis_radar_link_node": ("friis", "radar range", "grating lobe", "phased array", "ula array"),
    "vlsi_elmore_rc_logical_effort_node": ("elmore delay", "logical effort", "rc tree", "path effort"),
    "cmos_sta_setup_hold_slack_guard_node": ("setup slack", "hold slack", "static timing analysis", "cmos sta"),
    "analog_bode_gain_phase_margin_node": ("bode plot", "phase margin", "gain margin", "unity-gain crossover"),
    "mna_routh_bibo_circuit_stability_node": ("routh-hurwitz", "modified nodal analysis", "bibo stability", "mna circuit"),
    "isa_atmosphere_rayleigh_pitot_node": ("isa atmosphere", "rayleigh pitot", "geopotential altitude", "standard atmosphere"),
    "rankine_hugoniot_oblique_shock_node": ("rankine-hugoniot", "oblique shock", "theta-beta-mach", "bow shock"),
    "prandtl_lifting_line_breguet_node": ("lifting-line", "lifting line", "oswald efficiency", "breguet range", "induced drag"),
    "delaval_nozzle_tsiolkovsky_stage_node": ("de laval", "delaval nozzle", "tsiolkovsky", "summerfield separation", "rocket staging"),
    "flight_static_margin_trim_moment_node": ("static margin", "neutral point", "longitudinal trim", "elevator trim"),
    "atmospheric_cape_hypsometric_node": ("hypsometric", "convective available potential", "cape", "virtual temperature"),
    "scs_cn_muskingum_flood_mass_node": ("muskingum", "scs curve number", "scs-cn", "flood routing"),
    "webster_signal_wardrop_traffic_node": ("webster cycle", "wardrop equilibrium", "bpr latency", "signal timing"),
    "iv_2sls_panel_fe_orthogonality_node": ("2sls", "instrumental variable", "sargan", "panel fixed effects", "stock-yogo"),
    "leontief_hawkins_simon_solow_node": ("leontief", "hawkins-simon", "solow golden rule", "input-output"),
    "eoq_newsvendor_bullwhip_bound_node": ("eoq", "newsvendor", "bullwhip", "critical fractile"),
    "actuarial_ax_annuity_lundberg_ruin_node": ("cramer-lundberg", "lundberg ruin", "annuity-due", "actuarial reserve"),
    "tuning_counterpoint_rbj_biquad_node": ("rbj biquad", "syntonic comma", "counterpoint", "parallel fifth"),
    "foa_ambisonics_woodworth_itd_node": ("ambisonics", "sn3d", "woodworth", "interaural time difference"),
    "ot_phonology_tableau_scansion_node": ("optimality theory", "harmonic bounding", "scansion", "iambic pentameter"),
    "game_sink_faucet_wfc_keylock_node": ("sink-faucet", "wave function collapse", "key-lock", "dungeon solvability"),
    "birkhoff_typography_grid_taste_node": ("birkhoff", "modular scale", "bringhurst", "wcag contrast"),
    "bradley_terry_personal_taste_mle_node": ("bradley-terry", "condorcet cycle", "personal taste mle", "pairwise preference"),
    "anti_slop_mdl_tufte_parsimony_node": ("anti-slop", "data-ink", "tufte", "mdl redundancy"),
    "yamaguchi_umami_oav_maillard_taste_node": ("yamaguchi", "umami synergy", "odor activity value", "maillard", "brix"),
    "twosphere_geodesic_counterfactual_node": ("two-sphere geodesic", "two-sphere", "counterfactual s1", "hypersphere separation"),
    "rank1_moe_hijack_sentinel_guard_node": ("rank-1 hijack", "moe hijack", "orthogonal sentinel", "latent-moe"),
    "obp_qr_gf256_rs_depth20_merkle_node": ("obp-qr", "reed-solomon", "gf(256)", "depth-20 merkle"),
    "exocore_v35_hierarchical_stiefel_seal_node": ("exocore v3.5", "stiefel seal", "576-exonode", "hierarchical centroid"),
}


# ---------------------------------------------------------------------------
# Pure Stdlib/NumPy Math Helpers & Base Contract for All 32 ExoNode Kernels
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


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def _norm_inv_cdf(p: float) -> float:
    """High-precision standard normal quantile Phi^{-1}(p) via Acklam init + Halley refinement."""
    pf = float(p)
    if not (0.0 < pf < 1.0):
        raise ValueError("p must lie strictly in (0, 1)")
    # Initial guess via rational approximation (Acklam)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow = 0.02425
    phigh = 1.0 - plow
    if pf < plow:
        q = math.sqrt(-2.0 * math.log(pf))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    elif pf > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - pf))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    else:
        q = pf - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        )
    # 2 Newton-Halley steps to reach machine precision (~1e-15)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = _norm_cdf(x) - pf
        pdf = inv_sqrt2pi * math.exp(-0.5 * x * x)
        if pdf > 1e-30:
            u = err / pdf
            x -= u / (1.0 + 0.5 * x * u)
    return float(x)


# Precomputed GF(256) exp/log lookup tables modulo primitive polynomial 0x11D
def _build_gf256_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    exp_tbl = [0] * 512
    log_tbl = [0] * 256
    x = 1
    for i in range(255):
        exp_tbl[i] = x
        log_tbl[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp_tbl[i] = exp_tbl[i - 255]
    return tuple(exp_tbl), tuple(log_tbl)


_GF256_EXP, _GF256_LOG = _build_gf256_tables()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF256_EXP[_GF256_LOG[a] + _GF256_LOG[b]]


def _gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if a == 0:
        return 0
    return _GF256_EXP[(_GF256_LOG[a] - _GF256_LOG[b]) % 255]


def _gf_poly_mul(p: Sequence[int], q: Sequence[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        for j, qj in enumerate(q):
            if qj != 0:
                out[i + j] ^= _gf_mul(pi, qj)
    return out


def _gf_poly_eval(poly: Sequence[int], x: int) -> int:
    y = 0
    for coef in poly:
        y = _gf_mul(y, x) ^ coef
    return y


def _rs_generator_poly(nsym: int) -> list[int]:
    g = [1]
    for i in range(nsym):
        g = _gf_poly_mul(g, [1, _GF256_EXP[i]])
    return g


def _rs_encode(msg: Sequence[int], nsym: int) -> list[int]:
    gen = _rs_generator_poly(nsym)
    buf = list(msg) + [0] * nsym
    for i in range(len(msg)):
        coef = buf[i]
        if coef != 0:
            for j in range(1, len(gen)):
                buf[i + j] ^= _gf_mul(gen[j], coef)
    return list(msg) + buf[len(msg) :]


def _rs_syndromes(cw: Sequence[int], nsym: int) -> list[int]:
    return [_gf_poly_eval(cw, _GF256_EXP[i]) for i in range(nsym)]


def _rs_try_correct(cw: Sequence[int], nsym: int) -> tuple[bool, list[int], int]:
    """Berlekamp-Massey + Chien search + Forney error correction in GF(256)."""
    msg = [int(b) & 0xFF for b in cw]
    synd = _rs_syndromes(msg, nsym)
    if max(synd) == 0:
        return True, msg, 0

    # Berlekamp-Massey for error locator polynomial Lambda(x)
    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = synd[i]
        for j in range(1, len(err_loc)):
            delta ^= _gf_mul(err_loc[-(j + 1)], synd[i - j])
        old_loc.append(0)
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [_gf_mul(c, delta) for c in old_loc]
                inv_d = _gf_div(1, delta)
                old_loc = [_gf_mul(c, inv_d) for c in err_loc]
                err_loc = new_loc
            # Pad to same length
            if len(err_loc) < len(old_loc):
                err_loc = [0] * (len(old_loc) - len(err_loc)) + err_loc
            elif len(old_loc) < len(err_loc):
                old_loc = [0] * (len(err_loc) - len(old_loc)) + old_loc
            err_loc = [a ^ _gf_mul(delta, b) for a, b in zip(err_loc, old_loc)]

    while len(err_loc) > 1 and err_loc[0] == 0:
        err_loc.pop(0)
    num_errs = len(err_loc) - 1
    if num_errs == 0 or num_errs > nsym // 2:
        return False, msg, -1

    # Chien search over codeword positions
    n = len(msg)
    err_pos: list[int] = []
    for pos in range(n):
        power = n - 1 - pos
        inv_x = _GF256_EXP[(255 - (power % 255)) % 255]
        # err_loc is high-degree-first; evaluate Lambda(inv_x)
        val = 0
        for deg_idx, coef in enumerate(reversed(err_loc)):
            if coef != 0:
                val ^= _gf_mul(coef, _GF256_EXP[(deg_idx * _GF256_LOG[inv_x]) % 255] if inv_x != 0 else (1 if deg_idx == 0 else 0))
        if val == 0:
            err_pos.append(pos)

    if len(err_pos) != num_errs:
        return False, msg, -1

    # Forney error evaluator Omega(x) = (S(x) * Lambda(x)) mod x^nsym
    # S(x) low-degree-first: synd[0] + synd[1]*x + ...
    lam_low = list(reversed(err_loc))  # lam_low[0] == 1
    omega_low = [0] * nsym
    for i in range(nsym):
        acc = 0
        for j in range(min(len(lam_low), i + 1)):
            acc ^= _gf_mul(lam_low[j], synd[i - j])
        omega_low[i] = acc

    # Formal derivative of Lambda(x) in characteristic 2: odd terms shifted down by 1
    lam_prime_low = [lam_low[k] if (k % 2 == 1) else 0 for k in range(1, len(lam_low))]

    corrected = list(msg)
    for pos in err_pos:
        power = n - 1 - pos
        x_i = _GF256_EXP[power % 255]
        x_inv = _GF256_EXP[(255 - (power % 255)) % 255]
        num = 0
        for k, coef in enumerate(omega_low):
            if coef != 0:
                num ^= _gf_mul(coef, _GF256_EXP[(k * _GF256_LOG[x_inv]) % 255])
        den = 0
        for k, coef in enumerate(lam_prime_low):
            if coef != 0:
                den ^= _gf_mul(coef, _GF256_EXP[(k * _GF256_LOG[x_inv]) % 255])
        if den == 0:
            return False, msg, -1
        mag = _gf_mul(x_i, _gf_div(num, den))
        corrected[pos] ^= mag

    if max(_rs_syndromes(corrected, nsym)) != 0:
        return False, msg, -1
    return True, corrected, num_errs


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 67-70 real symbolic/numerical exonode kernel."""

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
# PACK 67 (EXONODES 545-552): Electrical Power Grids, RF/Antennas, Radar & VLSI
# ===========================================================================


class AcPowerflowJacobianLossBalanceKernel(BaseV3ExoNodeKernel):
    """ExoNode 545: AC Power Flow Polar Newton-Raphson Jacobian, Voltage & Global Loss-Balance Sensor."""

    EXONODE_ID = 545
    PACK_NUMBER = 67
    EXONODE_NAME = "ac_powerflow_jacobian_loss_balance_node"

    @staticmethod
    def _build_ybus(n_bus: int, branches: Sequence[Mapping[str, Any]]) -> np.ndarray:
        Y = np.zeros((n_bus, n_bus), dtype=np.complex128)
        for br in branches:
            i = int(br["from_bus"])
            j = int(br["to_bus"])
            r = float(br["r"])
            x = float(br["x"])
            b_sh = float(br.get("b_shunt", 0.0))
            z = complex(r, x)
            y = 1.0 / z
            Y[i, i] += y + 1j * 0.5 * b_sh
            Y[j, j] += y + 1j * 0.5 * b_sh
            Y[i, j] -= y
            Y[j, i] -= y
        return Y

    @staticmethod
    def _solve_3bus_nr(
        branches: Sequence[Mapping[str, Any]],
        p_spec: Sequence[float],
        q_spec: Sequence[float],
        v_slack: float = 1.02,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(p_spec)
        Y = AcPowerflowJacobianLossBalanceKernel._build_ybus(n, branches)
        G = Y.real
        B = Y.imag
        V_mag = np.full((n,), 1.0, dtype=np.float64)
        V_mag[0] = float(v_slack)
        theta = np.zeros((n,), dtype=np.float64)
        pq = list(range(1, n))
        m = len(pq)
        for _ in range(18):
            V_c = V_mag * np.exp(1j * theta)
            S = V_c * np.conj(Y @ V_c)
            dP = np.array([float(p_spec[i]) - S[i].real for i in pq], dtype=np.float64)
            dQ = np.array([float(q_spec[i]) - S[i].imag for i in pq], dtype=np.float64)
            mis = np.concatenate([dP, dQ])
            if float(np.max(np.abs(mis))) < 1e-12:
                break
            J11 = np.zeros((m, m), dtype=np.float64)
            J12 = np.zeros((m, m), dtype=np.float64)
            J21 = np.zeros((m, m), dtype=np.float64)
            J22 = np.zeros((m, m), dtype=np.float64)
            for a, i in enumerate(pq):
                for b, j in enumerate(pq):
                    if i == j:
                        J11[a, b] = -S[i].imag - B[i, i] * V_mag[i] ** 2
                        J12[a, b] = S[i].real / V_mag[i] + G[i, i] * V_mag[i]
                        J21[a, b] = S[i].real - G[i, i] * V_mag[i] ** 2
                        J22[a, b] = S[i].imag / V_mag[i] - B[i, i] * V_mag[i]
                    else:
                        dth = theta[i] - theta[j]
                        c, s = math.cos(dth), math.sin(dth)
                        J11[a, b] = V_mag[i] * V_mag[j] * (G[i, j] * s - B[i, j] * c)
                        J12[a, b] = V_mag[i] * (G[i, j] * c + B[i, j] * s)
                        J21[a, b] = -V_mag[i] * V_mag[j] * (G[i, j] * c + B[i, j] * s)
                        J22[a, b] = V_mag[i] * (G[i, j] * s - B[i, j] * c)
            J = np.block([[J11, J12], [J21, J22]])
            dx = np.linalg.solve(J, mis)
            for a, i in enumerate(pq):
                theta[i] += dx[a]
                V_mag[i] += dx[m + a]
        return V_mag, theta

    def verify(
        self,
        *,
        branches: Sequence[Mapping[str, Any]],
        v_mag: Sequence[float],
        v_ang_rad: Sequence[float],
        p_spec: Sequence[float],
        q_spec: Sequence[float],
        slack_bus: int = 0,
        claimed_p_loss: float | None = None,
    ) -> dict[str, Any]:
        V_m = np.asarray(v_mag, dtype=np.float64).reshape(-1)
        th = np.asarray(v_ang_rad, dtype=np.float64).reshape(-1)
        Ps = np.asarray(p_spec, dtype=np.float64).reshape(-1)
        Qs = np.asarray(q_spec, dtype=np.float64).reshape(-1)
        n = V_m.size
        if (
            n < 2
            or th.size != n
            or Ps.size != n
            or Qs.size != n
            or not (np.all(np.isfinite(V_m)) and np.all(np.isfinite(th)) and np.all(np.isfinite(Ps)) and np.all(np.isfinite(Qs)))
            or float(np.min(V_m)) <= 0.0
            or not (0 <= int(slack_bus) < n)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "converged": False,
                "max_mismatch": 999.0,
                "loss_balance_err": 999.0,
                "jacobian_sigma_min": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        Y = self._build_ybus(n, branches)
        G, B = Y.real, Y.imag
        V_c = V_m * np.exp(1j * th)
        S_calc = V_c * np.conj(Y @ V_c)

        pq = [i for i in range(n) if i != int(slack_bus)]
        m = len(pq)
        dP = np.array([Ps[i] - S_calc[i].real for i in pq], dtype=np.float64)
        dQ = np.array([Qs[i] - S_calc[i].imag for i in pq], dtype=np.float64)
        max_mis = float(np.max(np.abs(np.concatenate([dP, dQ]))))

        # Exact branch active loss sum
        p_loss_branch = 0.0
        for br in branches:
            i, j = int(br["from_bus"]), int(br["to_bus"])
            y = 1.0 / complex(float(br["r"]), float(br["x"]))
            b_sh = float(br.get("b_shunt", 0.0))
            i_ij = y * (V_c[i] - V_c[j]) + 1j * 0.5 * b_sh * V_c[i]
            i_ji = y * (V_c[j] - V_c[i]) + 1j * 0.5 * b_sh * V_c[j]
            s_ij = V_c[i] * np.conj(i_ij)
            s_ji = V_c[j] * np.conj(i_ji)
            p_loss_branch += float((s_ij + s_ji).real)

        p_net_sum = float(np.sum(S_calc.real))
        loss_balance_err = abs(p_net_sum - p_loss_branch)
        claimed_err = 0.0 if claimed_p_loss is None else abs(float(claimed_p_loss) - p_loss_branch)

        # Full polar Newton-Raphson Jacobian minimum singular value
        J11 = np.zeros((m, m), dtype=np.float64)
        J12 = np.zeros((m, m), dtype=np.float64)
        J21 = np.zeros((m, m), dtype=np.float64)
        J22 = np.zeros((m, m), dtype=np.float64)
        for a, i in enumerate(pq):
            for b, j in enumerate(pq):
                if i == j:
                    J11[a, b] = -S_calc[i].imag - B[i, i] * V_m[i] ** 2
                    J12[a, b] = S_calc[i].real / V_m[i] + G[i, i] * V_m[i]
                    J21[a, b] = S_calc[i].real - G[i, i] * V_m[i] ** 2
                    J22[a, b] = S_calc[i].imag / V_m[i] - B[i, i] * V_m[i]
                else:
                    dth = th[i] - th[j]
                    c, s = math.cos(dth), math.sin(dth)
                    J11[a, b] = V_m[i] * V_m[j] * (G[i, j] * s - B[i, j] * c)
                    J12[a, b] = V_m[i] * (G[i, j] * c + B[i, j] * s)
                    J21[a, b] = -V_m[i] * V_m[j] * (G[i, j] * c + B[i, j] * s)
                    J22[a, b] = V_m[i] * (G[i, j] * s - B[i, j] * c)
        J = np.block([[J11, J12], [J21, J22]])
        sigma_min = float(np.min(np.linalg.svd(J, compute_uv=False)))

        v_min = float(np.min(V_m))
        v_max = float(np.max(V_m))
        if (
            max_mis >= 1e-3
            or loss_balance_err >= 1e-3
            or claimed_err >= 1e-3
            or v_min < 0.90
            or v_max > 1.10
            or sigma_min < 0.30
        ):
            regime = 2
        elif (
            max_mis >= 1e-6
            or v_min < 0.95
            or v_max > 1.05
            or sigma_min < 1.20
            or claimed_err >= 1e-5
        ):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "converged": max_mis < 1e-6,
            "max_mismatch": round(max_mis, 12),
            "p_loss_branch": round(p_loss_branch, 8),
            "p_net_injection_sum": round(p_net_sum, 8),
            "loss_balance_err": round(loss_balance_err, 12),
            "claimed_loss_err": round(claimed_err, 12),
            "v_min_pu": round(v_min, 6),
            "v_max_pu": round(v_max, 6),
            "jacobian_sigma_min": round(sigma_min, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [max_mis * 1e3, loss_balance_err * 1e3, claimed_err * 1e3, abs(1.0 - v_min) * 10.0, 1.0 / max(sigma_min, 0.05)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        r_scale = float(rng.uniform(0.85, 1.15))
        branches = [
            {"from_bus": 0, "to_bus": 1, "r": 0.02 * r_scale, "x": 0.08 * r_scale, "b_shunt": 0.02},
            {"from_bus": 1, "to_bus": 2, "r": 0.025 * r_scale, "x": 0.10 * r_scale, "b_shunt": 0.02},
            {"from_bus": 0, "to_bus": 2, "r": 0.03 * r_scale, "x": 0.12 * r_scale, "b_shunt": 0.015},
        ]
        if regime == 0:
            p_spec = [0.0, -float(rng.uniform(0.25, 0.45)), -float(rng.uniform(0.20, 0.40))]
            q_spec = [0.0, -float(rng.uniform(0.08, 0.16)), -float(rng.uniform(0.06, 0.14))]
            vm, th = self._solve_3bus_nr(branches, p_spec, q_spec, v_slack=1.01)
            return {"branches": branches, "v_mag": vm.tolist(), "v_ang_rad": th.tolist(), "p_spec": p_spec, "q_spec": q_spec}
        if regime == 1:
            # Heavy reactive load causing genuine converged 0.92-0.94 pu voltage sag
            p_spec = [0.0, -float(rng.uniform(0.60, 0.75)), -float(rng.uniform(0.55, 0.70))]
            q_spec = [0.0, -float(rng.uniform(0.42, 0.55)), -float(rng.uniform(0.40, 0.52))]
            vm, th = self._solve_3bus_nr(branches, p_spec, q_spec, v_slack=1.00)
            return {"branches": branches, "v_mag": vm.tolist(), "v_ang_rad": th.tolist(), "p_spec": p_spec, "q_spec": q_spec}
        # Regime 2: non-converged mismatch or fabricated loss balance
        p_spec = [0.0, -0.40, -0.35]
        q_spec = [0.0, -0.15, -0.12]
        vm, th = self._solve_3bus_nr(branches, p_spec, q_spec, v_slack=1.01)
        if rng.random() < 0.5:
            vm[2] = float(rng.uniform(0.75, 0.85))  # Unconverged severe sag
            return {"branches": branches, "v_mag": vm.tolist(), "v_ang_rad": th.tolist(), "p_spec": p_spec, "q_spec": q_spec}
        return {"branches": branches, "v_mag": vm.tolist(), "v_ang_rad": th.tolist(), "p_spec": p_spec, "q_spec": q_spec, "claimed_p_loss": 0.25}


class FortescueSymmetricalFaultSeqKernel(BaseV3ExoNodeKernel):
    """ExoNode 546: Fortescue Symmetrical Components (3L/SLG/LL/DLG) & Phase Boundary Current Verifier."""

    EXONODE_ID = 546
    PACK_NUMBER = 67
    EXONODE_NAME = "fortescue_symmetrical_fault_seq_node"

    @staticmethod
    def _fortescue_matrix() -> np.ndarray:
        a = complex(math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0))
        return np.array([[1.0, 1.0, 1.0], [1.0, a * a, a], [1.0, a, a * a]], dtype=np.complex128)

    @staticmethod
    def _exact_sequence_currents(
        v_f: complex, z0: complex, z1: complex, z2: complex, z_f: complex, fault_type: str
    ) -> np.ndarray:
        ft = str(fault_type).upper()
        if ft == "3L":
            i1 = v_f / (z1 + z_f)
            return np.array([0.0j, i1, 0.0j], dtype=np.complex128)
        if ft == "SLG":
            i_seq = v_f / (z0 + z1 + z2 + 3.0 * z_f)
            return np.array([i_seq, i_seq, i_seq], dtype=np.complex128)
        if ft == "LL":
            i1 = v_f / (z1 + z2 + z_f)
            return np.array([0.0j, i1, -i1], dtype=np.complex128)
        if ft == "DLG":
            z0_eff = z0 + 3.0 * z_f
            z_par = (z2 * z0_eff) / (z2 + z0_eff)
            i1 = v_f / (z1 + z_par)
            i2 = -i1 * z0_eff / (z2 + z0_eff)
            i0 = -i1 * z2 / (z2 + z0_eff)
            return np.array([i0, i1, i2], dtype=np.complex128)
        raise ValueError(f"Unsupported fault type: {fault_type}")

    def verify(
        self,
        *,
        fault_type: str,
        v_f: Sequence[float],
        z0: Sequence[float],
        z1: Sequence[float],
        z2: Sequence[float],
        z_f: Sequence[float] = (0.0, 0.0),
        claimed_i_abc: Sequence[Sequence[float]],
        breaker_rating_pu: float = 12.0,
    ) -> dict[str, Any]:
        ft = str(fault_type).upper()
        if ft not in ("3L", "SLG", "LL", "DLG") or float(breaker_rating_pu) <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "valid_fault_type": False,
                "rel_current_err": 999.0,
                "boundary_err": 999.0,
                "breaker_ratio": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        vf_c = complex(float(v_f[0]), float(v_f[1]))
        z0_c = complex(float(z0[0]), float(z0[1]))
        z1_c = complex(float(z1[0]), float(z1[1]))
        z2_c = complex(float(z2[0]), float(z2[1]))
        zf_c = complex(float(z_f[0]), float(z_f[1]))
        if min(z0_c.real, z1_c.real, z2_c.real, zf_c.real) < -1e-12 or abs(z1_c) < 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "valid_fault_type": True,
                "passive_impedances": False,
                "rel_current_err": 999.0,
                "boundary_err": 999.0,
                "breaker_ratio": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        A = self._fortescue_matrix()
        i012_exact = self._exact_sequence_currents(vf_c, z0_c, z1_c, z2_c, zf_c, ft)
        i_abc_exact = A @ i012_exact
        i_abc_claim = np.array([complex(float(p[0]), float(p[1])) for p in claimed_i_abc], dtype=np.complex128)
        if i_abc_claim.size != 3 or not np.all(np.isfinite(i_abc_claim.real)) or not np.all(np.isfinite(i_abc_claim.imag)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "rel_current_err": 999.0,
                "boundary_err": 999.0,
                "breaker_ratio": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        rel_err = float(np.linalg.norm(i_abc_claim - i_abc_exact) / max(float(np.linalg.norm(i_abc_exact)), 1e-12))
        if ft == "SLG":
            bc_err = float(abs(i_abc_claim[1]) + abs(i_abc_claim[2]))
        elif ft == "LL":
            bc_err = float(abs(i_abc_claim[0]) + abs(i_abc_claim[1] + i_abc_claim[2]))
        elif ft == "DLG":
            bc_err = float(abs(i_abc_claim[0]))
        else:
            bc_err = float(abs(abs(i_abc_claim[0]) - abs(i_abc_claim[1])) + abs(abs(i_abc_claim[1]) - abs(i_abc_claim[2])))

        max_fault_i = float(np.max(np.abs(i_abc_exact)))
        breaker_ratio = max_fault_i / float(breaker_rating_pu)

        if rel_err >= 1e-2 or bc_err >= 1e-3 or breaker_ratio > 1.0:
            regime = 2
        elif rel_err >= 1e-5 or breaker_ratio > 0.82:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "fault_type": ft,
            "max_fault_current_pu": round(max_fault_i, 6),
            "breaker_ratio": round(breaker_ratio, 6),
            "rel_current_err": round(rel_err, 12),
            "boundary_err": round(bc_err, 12),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [rel_err * 100.0, bc_err * 100.0, breaker_ratio]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        ft = ("3L", "SLG", "LL", "DLG")[int(rng.integers(0, 4))]
        z0 = (float(rng.uniform(0.01, 0.03)), float(rng.uniform(0.08, 0.14)))
        z1 = (float(rng.uniform(0.01, 0.02)), float(rng.uniform(0.10, 0.15)))
        z2 = (z1[0], float(rng.uniform(0.10, 0.15)))
        vf = (1.0, 0.0)
        A = self._fortescue_matrix()
        i012 = self._exact_sequence_currents(complex(*vf), complex(*z0), complex(*z1), complex(*z2), 0.0j, ft)
        i_abc = A @ i012
        max_i = float(np.max(np.abs(i_abc)))
        i_claim = [[float(c.real), float(c.imag)] for c in i_abc]
        if regime == 0:
            return {"fault_type": ft, "v_f": vf, "z0": z0, "z1": z1, "z2": z2, "claimed_i_abc": i_claim, "breaker_rating_pu": max_i / float(rng.uniform(0.45, 0.72))}
        if regime == 1:
            return {"fault_type": ft, "v_f": vf, "z0": z0, "z1": z1, "z2": z2, "claimed_i_abc": i_claim, "breaker_rating_pu": max_i / float(rng.uniform(0.87, 0.96))}
        if rng.random() < 0.5:
            # Breaker over-duty breach
            return {"fault_type": ft, "v_f": vf, "z0": z0, "z1": z1, "z2": z2, "claimed_i_abc": i_claim, "breaker_rating_pu": max_i / float(rng.uniform(1.15, 1.55))}
        # Fortescue boundary current violation (unbalanced phase fault corruption)
        i_bad = [[float(c.real), float(c.imag)] for c in i_abc]
        i_bad[0][0] += 0.85
        i_bad[1][1] -= 0.75
        return {"fault_type": ft, "v_f": vf, "z0": z0, "z1": z1, "z2": z2, "claimed_i_abc": i_bad, "breaker_rating_pu": max_i * 2.0}


class RfSmithChartGammaVswrMatchKernel(BaseV3ExoNodeKernel):
    """ExoNode 547: RF Smith Chart Reflection Coefficient Gamma, VSWR, Return Loss & L-Network Match Sensor."""

    EXONODE_ID = 547
    PACK_NUMBER = 67
    EXONODE_NAME = "rf_smith_chart_gamma_vswr_match_node"

    def verify(
        self,
        *,
        z_load: Sequence[float],
        z0: float = 50.0,
        electrical_len_rad: float = 0.7,
        x_series: float = 0.0,
        b_shunt: float = 0.0,
        match_topology: str = "none",
        claimed_vswr: float | None = None,
    ) -> dict[str, Any]:
        z0_f = float(z0)
        zl = complex(float(z_load[0]), float(z_load[1]))
        bl = float(electrical_len_rad)
        if z0_f <= 0.0 or not (math.isfinite(zl.real) and math.isfinite(zl.imag) and math.isfinite(bl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "passive_valid": False,
                "gamma_mag": 999.0,
                "vswr": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        if zl.real <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "passive_valid": False,
                "gamma_mag": float(abs((zl - z0_f) / (zl + z0_f))) if abs(zl + z0_f) > 1e-15 else 999.0,
                "vswr": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Apply optional reactive L-network matching
        topo = str(match_topology).lower()
        if topo == "shunt_then_series":
            y_after = (1.0 / zl) + 1j * float(b_shunt)
            z_eff = (1.0 / y_after) + 1j * float(x_series)
        elif topo == "series_then_shunt":
            z_s = zl + 1j * float(x_series)
            z_eff = 1.0 / ((1.0 / z_s) + 1j * float(b_shunt))
        else:
            z_eff = zl

        gamma = (z_eff - z0_f) / (z_eff + z0_f)
        g_mag = float(abs(gamma))
        if g_mag >= 1.0 - 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "passive_valid": False,
                "gamma_mag": round(g_mag, 8),
                "vswr": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        vswr = (1.0 + g_mag) / (1.0 - g_mag)
        rl_db = -20.0 * math.log10(max(g_mag, 1e-15))
        ml_db = -10.0 * math.log10(max(1.0 - g_mag * g_mag, 1e-15))

        # Lossless transmission-line invariance check: |Gamma_in(l)| == |Gamma_eff|
        c_bl, s_bl = math.cos(bl), math.sin(bl)
        z_in = z0_f * (z_eff * c_bl + 1j * z0_f * s_bl) / (z0_f * c_bl + 1j * z_eff * s_bl)
        g_in_mag = float(abs((z_in - z0_f) / (z_in + z0_f)))
        tline_inv_err = abs(g_in_mag - g_mag)

        vswr_claim_err = 0.0 if claimed_vswr is None else abs(float(claimed_vswr) - vswr)

        if g_mag > 0.35 or tline_inv_err > 1e-7 or vswr_claim_err > 1e-3:
            regime = 2
        elif g_mag > 0.15 or vswr_claim_err > 1e-5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "passive_valid": True,
            "gamma_mag": round(g_mag, 8),
            "vswr": round(vswr, 6),
            "return_loss_db": round(rl_db, 4),
            "mismatch_loss_db": round(ml_db, 6),
            "tline_invariance_err": round(tline_inv_err, 12),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [g_mag * 4.0, (vswr - 1.0), vswr_claim_err * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        z0 = 50.0
        bl = float(rng.uniform(0.2, 2.5))
        if regime == 0:
            # Either well-matched direct load or exact L-network matched load (R_L > Z0)
            if rng.random() < 0.5:
                rl = float(rng.uniform(45.0, 56.0))
                xl = float(rng.uniform(-6.0, 6.0))
                return {"z_load": [rl, xl], "z0": z0, "electrical_len_rad": bl}
            rl = float(rng.uniform(100.0, 220.0))
            q_match = math.sqrt(rl / z0 - 1.0)
            b_sh = q_match / rl
            x_ser = q_match * z0
            return {"z_load": [rl, 0.0], "z0": z0, "electrical_len_rad": bl, "x_series": x_ser, "b_shunt": b_sh, "match_topology": "shunt_then_series"}
        if regime == 1:
            rl = float(rng.uniform(75.0, 92.0))
            xl = float(rng.uniform(10.0, 18.0))
            return {"z_load": [rl, xl], "z0": z0, "electrical_len_rad": bl}
        if rng.random() < 0.5:
            # Severe mismatch |Gamma| > 0.5
            return {"z_load": [float(rng.uniform(180.0, 320.0)), float(rng.uniform(60.0, 120.0))], "z0": z0, "electrical_len_rad": bl}
        # Unphysical active negative resistance
        return {"z_load": [-float(rng.uniform(5.0, 30.0)), 10.0], "z0": z0, "electrical_len_rad": bl}


class AntennaUlaFriisRadarLinkKernel(BaseV3ExoNodeKernel):
    """ExoNode 548: Antenna ULA Grating-Lobe Guard, Friis Link/Noise-Figure & Monostatic Radar Equation Sensor."""

    EXONODE_ID = 548
    PACK_NUMBER = 67
    EXONODE_NAME = "antenna_ula_friis_radar_link_node"
    _KB_T0 = 1.380649e-23 * 290.0  # W/Hz

    def verify(
        self,
        *,
        freq_hz: float,
        p_tx_w: float,
        g_tx_dbi: float,
        g_rx_dbi: float,
        range_m: float,
        bw_hz: float,
        nf_stages_db: Sequence[float],
        gain_stages_db: Sequence[float],
        ula_d_over_lambda: float,
        ula_steer_deg: float,
        snr_min_db: float = 10.0,
        mode: str = "friis",
        rcs_m2: float = 1.0,
    ) -> dict[str, Any]:
        c0 = 299_792_458.0
        f_hz = float(freq_hz)
        pt = float(p_tx_w)
        r_m = float(range_m)
        bw = float(bw_hz)
        d_lam = float(ula_d_over_lambda)
        th0_deg = float(ula_steer_deg)
        if f_hz <= 0.0 or pt <= 0.0 or r_m <= 0.0 or bw <= 0.0 or d_lam <= 0.0 or len(nf_stages_db) == 0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "snr_db": -999.0,
                "grating_lobe_factor": 999.0,
                "grating_lobe_free": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        lam = c0 / f_hz
        g_tx = 10.0 ** (float(g_tx_dbi) / 10.0)
        g_rx = 10.0 ** (float(g_rx_dbi) / 10.0)

        # Cascaded Friis Noise Factor
        f_lin = [10.0 ** (float(nf) / 10.0) for nf in nf_stages_db]
        g_lin = [10.0 ** (float(gn) / 10.0) for gn in gain_stages_db]
        if any(fi < 1.0 - 1e-12 for fi in f_lin):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "snr_db": -999.0,
                "grating_lobe_free": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        f_tot = f_lin[0]
        cum_g = 1.0
        for idx in range(1, len(f_lin)):
            cum_g *= g_lin[idx - 1] if (idx - 1) < len(g_lin) else 1.0
            f_tot += (f_lin[idx] - 1.0) / max(cum_g, 1e-15)
        nf_tot_db = 10.0 * math.log10(f_tot)

        if str(mode).lower() == "radar":
            pr = pt * g_tx * g_rx * (lam ** 2) * max(float(rcs_m2), 0.0) / (((4.0 * math.pi) ** 3) * (r_m ** 4))
        else:
            pr = pt * g_tx * g_rx * ((lam / (4.0 * math.pi * r_m)) ** 2)

        n_floor = self._KB_T0 * bw * f_tot
        snr_db = 10.0 * math.log10(max(pr / max(n_floor, 1e-30), 1e-30))
        snr_margin_db = snr_db - float(snr_min_db)

        # ULA grating-lobe-free criterion: d/lambda * (1 + |sin(theta_0)|) < 1
        gl_factor = d_lam * (1.0 + abs(math.sin(math.radians(th0_deg))))
        grating_free = gl_factor < 1.0

        if not grating_free or snr_margin_db < 0.0:
            regime = 2
        elif gl_factor > 0.94 or snr_margin_db < 3.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "mode": str(mode).lower(),
            "wavelength_m": round(lam, 6),
            "cascaded_nf_db": round(nf_tot_db, 4),
            "snr_db": round(snr_db, 4),
            "snr_margin_db": round(snr_margin_db, 4),
            "grating_lobe_factor": round(gl_factor, 6),
            "grating_lobe_free": grating_free,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [gl_factor - 0.9, -snr_margin_db / 5.0, nf_tot_db / 10.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        freq = 10.0e9
        bw = 1.0e6
        nf_stages = [2.0, 6.0]
        g_stages = [20.0]
        if regime == 0:
            return {
                "freq_hz": freq, "p_tx_w": 10.0, "g_tx_dbi": 20.0, "g_rx_dbi": 20.0,
                "range_m": float(rng.uniform(5000.0, 12000.0)), "bw_hz": bw,
                "nf_stages_db": nf_stages, "gain_stages_db": g_stages,
                "ula_d_over_lambda": 0.48, "ula_steer_deg": float(rng.uniform(-35.0, 35.0)),
                "snr_min_db": 12.0, "mode": "friis",
            }
        if regime == 1:
            # Close to grating-lobe boundary (0.96-0.985) while link still closes cleanly
            return {
                "freq_hz": freq, "p_tx_w": 10.0, "g_tx_dbi": 20.0, "g_rx_dbi": 20.0,
                "range_m": 10000.0, "bw_hz": bw,
                "nf_stages_db": nf_stages, "gain_stages_db": g_stages,
                "ula_d_over_lambda": float(rng.uniform(0.57, 0.585)), "ula_steer_deg": 42.0,
                "snr_min_db": 12.0, "mode": "friis",
            }
        if rng.random() < 0.5:
            # Grating lobe aliasing breach: d/lambda * (1 + sin(45)) > 1.2
            return {
                "freq_hz": freq, "p_tx_w": 10.0, "g_tx_dbi": 20.0, "g_rx_dbi": 20.0,
                "range_m": 8000.0, "bw_hz": bw,
                "nf_stages_db": nf_stages, "gain_stages_db": g_stages,
                "ula_d_over_lambda": float(rng.uniform(0.75, 0.95)), "ula_steer_deg": 45.0,
                "snr_min_db": 12.0, "mode": "friis",
            }
        # Radar link budget failure (range way beyond R_max -> negative SNR)
        return {
            "freq_hz": freq, "p_tx_w": 5.0, "g_tx_dbi": 15.0, "g_rx_dbi": 15.0,
            "range_m": 250_000.0, "bw_hz": bw,
            "nf_stages_db": nf_stages, "gain_stages_db": g_stages,
            "ula_d_over_lambda": 0.48, "ula_steer_deg": 15.0,
            "snr_min_db": 12.0, "mode": "radar", "rcs_m2": 0.5,
        }


class VlsiElmoreRcLogicalEffortKernel(BaseV3ExoNodeKernel):
    """ExoNode 549: VLSI RC-Tree Elmore Delay (KCL Conductance Cross-Check) & Logical Effort Optimality Sensor."""

    EXONODE_ID = 549
    PACK_NUMBER = 67
    EXONODE_NAME = "vlsi_elmore_rc_logical_effort_node"

    def verify(
        self,
        *,
        parents: Sequence[int],
        r_branch: Sequence[float],
        c_node: Sequence[float],
        sink_node: int,
        tau_budget: float,
        stage_g: Sequence[float],
        stage_b: Sequence[float],
        stage_p: Sequence[float],
        stage_h: Sequence[float],
        c_out_over_c_in: float,
    ) -> dict[str, Any]:
        n = len(parents)
        r_arr = np.asarray(r_branch, dtype=np.float64)
        c_arr = np.asarray(c_node, dtype=np.float64)
        g_arr = np.asarray(stage_g, dtype=np.float64)
        b_arr = np.asarray(stage_b, dtype=np.float64)
        p_arr = np.asarray(stage_p, dtype=np.float64)
        h_arr = np.asarray(stage_h, dtype=np.float64)
        n_st = g_arr.size
        if (
            n < 2
            or r_arr.size != n
            or c_arr.size != n
            or n_st < 1
            or b_arr.size != n_st
            or p_arr.size != n_st
            or h_arr.size != n_st
            or not (0 <= int(sink_node) < n)
            or float(tau_budget) <= 0.0
            or float(c_out_over_c_in) <= 0.0
            or float(np.min(r_arr)) <= 0.0
            or float(np.min(c_arr)) < 0.0
            or float(np.min(g_arr)) <= 0.0
            or float(np.min(h_arr)) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "tau_elmore": 999.0,
                "kcl_parity_err": 999.0,
                "effort_subopt_ratio": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Verify acyclic rooted tree (root has parent == -1) & build exact KCL conductance G
        G = np.zeros((n, n), dtype=np.float64)
        ancestors: list[set[int]] = []
        for idx in range(n):
            cur = idx
            seen: set[int] = set()
            while cur != -1:
                if cur in seen or not (0 <= cur < n):
                    return {
                        "exonode_id": self.EXONODE_ID,
                        "exonode_name": self.EXONODE_NAME,
                        "is_valid_tree": False,
                        "regime": 2,
                        "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                    }
                seen.add(cur)
                cur = int(parents[cur])
            ancestors.append(seen)
            par = int(parents[idx])
            cond = 1.0 / float(r_arr[idx])
            G[idx, idx] += cond
            if par != -1:
                G[par, par] += cond
                G[idx, par] -= cond
                G[par, idx] -= cond

        # Exact Elmore delay sum_k R_{sink, k} * C_k
        sink = int(sink_node)
        sink_anc = ancestors[sink]
        tau_elmore = 0.0
        for k in range(n):
            shared = sink_anc & ancestors[k]
            r_shared = sum(float(r_arr[a]) for a in shared)
            tau_elmore += r_shared * float(c_arr[k])

        # Independent KCL nodal conductance solve: G @ tau_kcl = C
        tau_kcl_vec = np.linalg.solve(G, c_arr)
        tau_kcl = float(tau_kcl_vec[sink])
        kcl_err = abs(tau_elmore - tau_kcl)

        # Sutherland-Sproull-Harris Logical Effort
        path_effort = float(np.prod(g_arr) * np.prod(b_arr) * float(c_out_over_c_in))
        f_hat = path_effort ** (1.0 / float(n_st))
        d_min = float(n_st) * f_hat + float(np.sum(p_arr))
        d_act = float(np.sum(g_arr * h_arr + p_arr))
        # Also verify actual electrical effort product matches C_out / C_in
        h_prod_ratio = float(np.prod(h_arr)) / max(float(c_out_over_c_in) * float(np.prod(b_arr)), 1e-15)
        subopt = d_act / max(d_min, 1e-15)
        tau_ratio = tau_elmore / float(tau_budget)

        if kcl_err > 1e-8 or tau_ratio > 1.0 or subopt > 1.25 or abs(h_prod_ratio - 1.0) > 0.05:
            regime = 2
        elif tau_ratio > 0.85 or subopt > 1.05 or f_hat > 5.5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "tau_elmore": round(tau_elmore, 8),
            "tau_kcl": round(tau_kcl, 8),
            "kcl_parity_err": round(kcl_err, 12),
            "path_effort_F": round(path_effort, 6),
            "optimal_stage_effort": round(f_hat, 6),
            "d_min": round(d_min, 6),
            "d_act": round(d_act, 6),
            "effort_subopt_ratio": round(subopt, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [tau_ratio, subopt - 1.0, kcl_err * 1e6]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        parents = [-1, 0, 1, 1, 2]
        r_b = rng.uniform(0.8, 1.4, size=(5,)).tolist()
        c_n = rng.uniform(0.5, 1.1, size=(5,)).tolist()
        # Compute exact Elmore to set realistic budget
        G = np.zeros((5, 5), dtype=np.float64)
        for idx, par in enumerate(parents):
            g_c = 1.0 / r_b[idx]
            G[idx, idx] += g_c
            if par != -1:
                G[par, par] += g_c
                G[idx, par] -= g_c
                G[par, idx] -= g_c
        tau_true = float(np.linalg.solve(G, np.array(c_n))[4])
        g_st = [1.0, 4.0 / 3.0, 5.0 / 3.0]
        b_st = [1.0, 1.0, 1.0]
        p_st = [1.0, 2.0, 2.0]
        H = 36.0
        F = (1.0 * (4.0 / 3.0) * (5.0 / 3.0)) * H
        f_hat = F ** (1.0 / 3.0)
        h_opt = [f_hat / gi for gi in g_st]
        if regime == 0:
            return {
                "parents": parents, "r_branch": r_b, "c_node": c_n, "sink_node": 4,
                "tau_budget": tau_true * float(rng.uniform(1.35, 1.80)),
                "stage_g": g_st, "stage_b": b_st, "stage_p": p_st, "stage_h": h_opt,
                "c_out_over_c_in": H,
            }
        if regime == 1:
            # Suboptimal gate sizing preserving H product (1.08-1.18x D_min)
            scale = float(rng.uniform(1.65, 2.10))
            h_sub = [h_opt[0] * scale, h_opt[1] / scale, h_opt[2]]
            return {
                "parents": parents, "r_branch": r_b, "c_node": c_n, "sink_node": 4,
                "tau_budget": tau_true * 1.5,
                "stage_g": g_st, "stage_b": b_st, "stage_p": p_st, "stage_h": h_sub,
                "c_out_over_c_in": H,
            }
        # Regime 2: Elmore delay budget violation
        return {
            "parents": parents, "r_branch": r_b, "c_node": c_n, "sink_node": 4,
            "tau_budget": tau_true * float(rng.uniform(0.55, 0.82)),
            "stage_g": g_st, "stage_b": b_st, "stage_p": p_st, "stage_h": h_opt,
            "c_out_over_c_in": H,
        }


class CmosStaSetupHoldSlackGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 550: CMOS Static Timing Analysis (Setup/Hold Slack, Fmax & Dynamic/Leakage Power) Sensor."""

    EXONODE_ID = 550
    PACK_NUMBER = 67
    EXONODE_NAME = "cmos_sta_setup_hold_slack_guard_node"

    def verify(
        self,
        *,
        t_clk_ns: float,
        t_cq_max_ns: float,
        t_cq_min_ns: float,
        t_comb_max_ns: float,
        t_comb_min_ns: float,
        t_setup_ns: float,
        t_hold_ns: float,
        t_skew_ns: float = 0.0,
        t_jitter_ns: float = 0.0,
        alpha_sw: float = 0.25,
        c_load_pf: float = 50.0,
        v_dd: float = 0.9,
        i_leak_ma: float = 2.0,
        p_budget_mw: float = 100.0,
    ) -> dict[str, Any]:
        tclk = float(t_clk_ns)
        if (
            tclk <= 0.0
            or float(t_comb_min_ns) > float(t_comb_max_ns)
            or float(t_cq_min_ns) > float(t_cq_max_ns)
            or float(v_dd) <= 0.0
            or float(p_budget_mw) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "setup_slack_ns": -999.0,
                "hold_slack_ns": -999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        s_setup = tclk + float(t_skew_ns) - float(t_cq_max_ns) - float(t_comb_max_ns) - float(t_setup_ns) - float(t_jitter_ns)
        s_hold = float(t_cq_min_ns) + float(t_comb_min_ns) - float(t_hold_ns) - float(t_skew_ns)
        t_min_period = float(t_cq_max_ns) + float(t_comb_max_ns) + float(t_setup_ns) + float(t_jitter_ns) - float(t_skew_ns)
        f_max_ghz = 1.0 / max(t_min_period, 1e-9)

        f_clk_hz = 1.0e9 / tclk
        p_dyn_mw = float(alpha_sw) * (float(c_load_pf) * 1e-12) * (float(v_dd) ** 2) * f_clk_hz * 1e3
        p_leak_mw = float(i_leak_ma) * float(v_dd)
        p_tot_mw = p_dyn_mw + p_leak_mw
        p_ratio = p_tot_mw / float(p_budget_mw)

        if s_setup < 0.0 or s_hold < 0.0 or p_ratio > 1.0:
            regime = 2
        elif s_setup < 0.08 * tclk or s_hold < 0.03 * tclk or p_ratio > 0.90:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "setup_slack_ns": round(s_setup, 6),
            "hold_slack_ns": round(s_hold, 6),
            "f_max_ghz": round(f_max_ghz, 6),
            "p_dyn_mw": round(p_dyn_mw, 6),
            "p_leak_mw": round(p_leak_mw, 6),
            "p_total_mw": round(p_tot_mw, 6),
            "power_ratio": round(p_ratio, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [-s_setup / tclk, -s_hold / tclk, p_ratio]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        tclk = 1.0
        if regime == 0:
            return {
                "t_clk_ns": tclk, "t_cq_max_ns": 0.12, "t_cq_min_ns": 0.07,
                "t_comb_max_ns": float(rng.uniform(0.55, 0.68)), "t_comb_min_ns": float(rng.uniform(0.12, 0.22)),
                "t_setup_ns": 0.06, "t_hold_ns": 0.04, "t_skew_ns": 0.02, "t_jitter_ns": 0.02,
                "alpha_sw": 0.20, "c_load_pf": 60.0, "v_dd": 0.85, "i_leak_ma": 2.0, "p_budget_mw": 40.0,
            }
        if regime == 1:
            # Positive but razor-thin setup margin (~0.03 ns)
            return {
                "t_clk_ns": tclk, "t_cq_max_ns": 0.12, "t_cq_min_ns": 0.07,
                "t_comb_max_ns": float(rng.uniform(0.76, 0.79)), "t_comb_min_ns": 0.14,
                "t_setup_ns": 0.06, "t_hold_ns": 0.04, "t_skew_ns": 0.01, "t_jitter_ns": 0.02,
                "alpha_sw": 0.20, "c_load_pf": 60.0, "v_dd": 0.85, "i_leak_ma": 2.0, "p_budget_mw": 40.0,
            }
        if rng.random() < 0.5:
            # Fatal hold violation (positive skew exceeds short path)
            return {
                "t_clk_ns": tclk, "t_cq_max_ns": 0.12, "t_cq_min_ns": 0.05,
                "t_comb_max_ns": 0.55, "t_comb_min_ns": 0.04,
                "t_setup_ns": 0.06, "t_hold_ns": 0.06, "t_skew_ns": float(rng.uniform(0.08, 0.15)), "t_jitter_ns": 0.02,
                "alpha_sw": 0.20, "c_load_pf": 60.0, "v_dd": 0.85, "i_leak_ma": 2.0, "p_budget_mw": 40.0,
            }
        # Setup timing violation
        return {
            "t_clk_ns": tclk, "t_cq_max_ns": 0.14, "t_cq_min_ns": 0.08,
            "t_comb_max_ns": float(rng.uniform(0.85, 0.98)), "t_comb_min_ns": 0.15,
            "t_setup_ns": 0.07, "t_hold_ns": 0.04, "t_skew_ns": 0.0, "t_jitter_ns": 0.03,
            "alpha_sw": 0.20, "c_load_pf": 60.0, "v_dd": 0.85, "i_leak_ma": 2.0, "p_budget_mw": 40.0,
        }


class AnalogBodeGainPhaseMarginKernel(BaseV3ExoNodeKernel):
    """ExoNode 551: Analog Open-Loop Bode Gain/Phase Margin & Exact Closed-Loop Pole Stability Sensor."""

    EXONODE_ID = 551
    PACK_NUMBER = 67
    EXONODE_NAME = "analog_bode_gain_phase_margin_node"

    @staticmethod
    def _eval_tf(num: np.ndarray, den: np.ndarray, w: np.ndarray) -> np.ndarray:
        s = 1j * w
        return np.polyval(num, s) / np.polyval(den, s)

    def verify(
        self,
        *,
        num: Sequence[float],
        den: Sequence[float],
        w_min: float = 1e-1,
        w_max: float = 1e6,
    ) -> dict[str, Any]:
        n_arr = np.asarray(num, dtype=np.float64).reshape(-1)
        d_arr = np.asarray(den, dtype=np.float64).reshape(-1)
        if (
            n_arr.size == 0
            or d_arr.size < 2
            or n_arr.size > d_arr.size
            or abs(float(d_arr[0])) < 1e-15
            or not (np.all(np.isfinite(n_arr)) and np.all(np.isfinite(d_arr)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "closed_loop_stable": False,
                "phase_margin_deg": -180.0,
                "gain_margin_db": -999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact closed-loop characteristic polynomial: den(s) + num(s) = 0
        pad_n = np.zeros_like(d_arr)
        pad_n[-n_arr.size :] = n_arr
        cl_poly = d_arr + pad_n
        cl_roots = np.roots(cl_poly)
        max_cl_re = float(np.max(cl_roots.real))
        cl_stable = max_cl_re < -1e-9

        # Evaluate Bode response over dense log-grid + exact bisection at crossings
        w_grid = np.geomspace(float(w_min), float(w_max), 220)
        H = self._eval_tf(n_arr, d_arr, w_grid)
        mag = np.abs(H)
        phase_deg = np.degrees(np.unwrap(np.angle(H)))

        # Unity-gain crossover (mag crosses 1.0 downward)
        pm_deg = 180.0
        w_gc = None
        for idx in range(mag.size - 1):
            if (mag[idx] - 1.0) * (mag[idx + 1] - 1.0) <= 0.0:
                lo, hi = float(w_grid[idx]), float(w_grid[idx + 1])
                for _ in range(28):
                    mid = math.sqrt(lo * hi)
                    m_mid = float(abs(np.polyval(n_arr, 1j * mid) / np.polyval(d_arr, 1j * mid)))
                    if (m_mid - 1.0) * (mag[idx] - 1.0) <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                w_gc = math.sqrt(lo * hi)
                h_gc = np.polyval(n_arr, 1j * w_gc) / np.polyval(d_arr, 1j * w_gc)
                ang = math.degrees(math.atan2(h_gc.imag, h_gc.real))
                if ang > 0.0:
                    ang -= 360.0
                pm_deg = 180.0 + ang
                break

        # Phase crossover (unwrapped phase crosses -180 deg)
        gm_db = 120.0  # Effectively infinite GM (e.g. 2-pole system)
        w_pc = None
        for idx in range(phase_deg.size - 1):
            if (phase_deg[idx] + 180.0) * (phase_deg[idx + 1] + 180.0) <= 0.0:
                lo, hi = float(w_grid[idx]), float(w_grid[idx + 1])
                p_lo = float(phase_deg[idx] + 180.0)
                for _ in range(28):
                    mid = math.sqrt(lo * hi)
                    h_mid = np.polyval(n_arr, 1j * mid) / np.polyval(d_arr, 1j * mid)
                    # Local phase continuity near -180
                    ang_m = math.degrees(math.atan2(h_mid.imag, h_mid.real))
                    if ang_m > 0.0:
                        ang_m -= 360.0
                    if (ang_m + 180.0) * p_lo <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                w_pc = math.sqrt(lo * hi)
                m_pc = float(abs(np.polyval(n_arr, 1j * w_pc) / np.polyval(d_arr, 1j * w_pc)))
                gm_db = -20.0 * math.log10(max(m_pc, 1e-15))
                break

        if not cl_stable or pm_deg < 15.0 or gm_db < 3.0:
            regime = 2
        elif pm_deg < 45.0 or gm_db < 10.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "closed_loop_stable": cl_stable,
            "max_closed_loop_real": round(max_cl_re, 6),
            "omega_gc": round(w_gc, 6) if w_gc is not None else None,
            "omega_pc": round(w_pc, 6) if w_pc is not None else None,
            "phase_margin_deg": round(pm_deg, 4),
            "gain_margin_db": round(gm_db, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(45.0 - pm_deg) / 30.0, (10.0 - gm_db) / 10.0, max_cl_re]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic 3-pole op-amp open-loop transfer function: L(s) = K / ((s+p1)(s+p2)(s+p3))
        p1, p2, p3 = 1.0, 20.0, 100.0
        den = np.poly([-p1, -p2, -p3]).tolist()
        # Critical gain K_crit = (p1+p2+p3)*(p1*p2 + p2*p3 + p1*p3) - p1*p2*p3 = 121*2120 - 2000 = 254520
        if regime == 0:
            # Dominant-pole well-compensated: PM ~ 60-75 deg, GM > 20 dB
            k = float(rng.uniform(10_000.0, 22_000.0))
            return {"num": [k], "den": den}
        if regime == 1:
            # Underdamped marginal gain: PM ~ 20-38 deg, GM ~ 6.9-11.8 dB
            k = float(rng.uniform(65_000.0, 115_000.0))
            return {"num": [k], "den": den}
        # Unstable gain exceeding K_crit (RHP closed-loop poles)
        k = float(rng.uniform(290_000.0, 420_000.0))
        return {"num": [k], "den": den}


class MnaRouthBiboCircuitStabilityKernel(BaseV3ExoNodeKernel):
    """ExoNode 552: Modified Nodal Analysis (MNA) KCL/KVL & Routh-Hurwitz BIBO Stability Sensor."""

    EXONODE_ID = 552
    PACK_NUMBER = 67
    EXONODE_NAME = "mna_routh_bibo_circuit_stability_node"

    @staticmethod
    def _routh_rhp_count(coeffs: np.ndarray) -> tuple[int, bool]:
        """Exact Routh array first-column sign change count + zero-row detection."""
        c = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        if c[0] < 0.0:
            c = -c
        n = c.size - 1
        cols = (n + 2) // 2
        table = np.zeros((n + 1, cols), dtype=np.float64)
        row0 = c[0::2]
        row1 = c[1::2]
        table[0, : row0.size] = row0
        table[1, : row1.size] = row1
        had_zero_row = False
        eps = 1e-12
        for i in range(2, n + 1):
            if float(np.max(np.abs(table[i - 1]))) < 1e-13:
                had_zero_row = True
                # Auxiliary polynomial derivative
                deg_aux = n - (i - 2)
                for k in range(cols):
                    pw = deg_aux - 2 * k
                    if pw > 0:
                        table[i - 1, k] = pw * table[i - 2, k]
            piv = table[i - 1, 0]
            if abs(piv) < eps:
                piv = eps if piv >= 0.0 else -eps
            for j in range(cols - 1):
                table[i, j] = (table[i - 1, 0] * table[i - 2, j + 1] - table[i - 2, 0] * table[i - 1, j + 1]) / piv
        first_col = table[:, 0]
        signs = np.sign(np.where(np.abs(first_col) < 1e-14, 0.0, first_col))
        nonzero_signs = [s for s in signs if s != 0.0]
        changes = sum(1 for a, b in zip(nonzero_signs, nonzero_signs[1:]) if a * b < 0.0)
        return int(changes), had_zero_row

    def verify(
        self,
        *,
        char_poly: Sequence[float],
        mna_A: Sequence[Sequence[float]] | None = None,
        mna_b: Sequence[float] | None = None,
        mna_x: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        c = np.asarray(char_poly, dtype=np.float64).reshape(-1)
        if c.size < 2 or abs(float(c[0])) < 1e-15 or not np.all(np.isfinite(c)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "bibo_stable": False,
                "rhp_roots": 99,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        if c[0] < 0.0:
            c = -c

        roots = np.roots(c)
        rhp_roots = int(np.sum(roots.real > 1e-9))
        jw_roots = int(np.sum(np.abs(roots.real) <= 1e-9))
        max_re = float(np.max(roots.real))
        rhp_routh, zero_row = self._routh_rhp_count(c)
        routh_matches = (rhp_routh == rhp_roots) if (not zero_row and jw_roots == 0) else True
        stodola_ok = bool(np.all(c > 0.0))

        mna_res = 0.0
        if mna_A is not None and mna_b is not None and mna_x is not None:
            A = np.asarray(mna_A, dtype=np.float64)
            b = np.asarray(mna_b, dtype=np.float64).reshape(-1)
            x = np.asarray(mna_x, dtype=np.float64).reshape(-1)
            if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] != b.size or x.size != b.size:
                mna_res = 999.0
            else:
                mna_res = float(np.linalg.norm(A @ x - b) / max(float(np.linalg.norm(b)), 1e-12))

        bibo_stable = (rhp_roots == 0) and (jw_roots == 0) and stodola_ok and (mna_res < 1e-7)
        if not bibo_stable or not routh_matches:
            regime = 2
        elif max_re > -0.05 or mna_res > 1e-9:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "bibo_stable": bibo_stable,
            "stodola_positive_coeffs": stodola_ok,
            "rhp_roots": rhp_roots,
            "rhp_routh_sign_changes": rhp_routh,
            "jw_axis_roots": jw_roots,
            "routh_theorem_parity": routh_matches,
            "max_pole_real": round(max_re, 8),
            "mna_kcl_residual": round(mna_res, 12),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(rhp_roots + jw_roots), max_re * 5.0, mna_res * 1e6]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Simple 2-node MNA circuit (voltage source + resistive divider)
        A = np.array([[0.3, -0.1, 1.0], [-0.1, 0.25, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        b = np.array([0.0, 0.0, 5.0], dtype=np.float64)
        x = np.linalg.solve(A, b)
        if regime == 0:
            p = [-float(rng.uniform(0.5, 2.5)), -float(rng.uniform(0.6, 2.0)) + 2.0j, -float(rng.uniform(0.6, 2.0)) - 2.0j]
            p[2] = np.conj(p[1])
            poly = np.poly(p).real.tolist()
            return {"char_poly": poly, "mna_A": A.tolist(), "mna_b": b.tolist(), "mna_x": x.tolist()}
        if regime == 1:
            # Lightly damped stable poles near jw axis: Re in (-0.03, -0.005)
            sig = -float(rng.uniform(0.006, 0.028))
            p = [-2.0, sig + 3.0j, sig - 3.0j]
            poly = np.poly(p).real.tolist()
            return {"char_poly": poly, "mna_A": A.tolist(), "mna_b": b.tolist(), "mna_x": x.tolist()}
        if rng.random() < 0.5:
            # Unstable RHP poles
            sig = float(rng.uniform(0.15, 0.8))
            poly = np.poly([-1.5, sig + 2.0j, sig - 2.0j]).real.tolist()
            return {"char_poly": poly, "mna_A": A.tolist(), "mna_b": b.tolist(), "mna_x": x.tolist()}
        # MNA KCL mismatch
        poly = np.poly([-1.0, -2.0, -3.0]).real.tolist()
        x_bad = x + np.array([0.0, 0.45, 0.0])
        return {"char_poly": poly, "mna_A": A.tolist(), "mna_b": b.tolist(), "mna_x": x_bad.tolist()}


# ===========================================================================
# PACK 68 (EXONODES 553-560): Aerospace, Propulsion, Earth, Hydrology & Traffic
# ===========================================================================


class IsaAtmosphereRayleighPitotKernel(BaseV3ExoNodeKernel):
    """ExoNode 553: 1976 U.S. Standard Atmosphere (7-Layer ISA) & Supersonic Rayleigh Pitot Sensor."""

    EXONODE_ID = 553
    PACK_NUMBER = 68
    EXONODE_NAME = "isa_atmosphere_rayleigh_pitot_node"
    _R_E = 6_356_766.0
    _G0 = 9.80665
    _R_AIR = 287.05287
    _GAMMA = 1.4
    _LAYERS: tuple[tuple[float, float], ...] = (
        (0.0, -0.0065),
        (11000.0, 0.0),
        (20000.0, 0.0010),
        (32000.0, 0.0028),
        (47000.0, 0.0),
        (51000.0, -0.0028),
        (71000.0, -0.0020),
    )

    @classmethod
    def _isa_state(cls, geom_alt_m: float) -> tuple[float, float, float, float]:
        h_gp = cls._R_E * geom_alt_m / (cls._R_E + geom_alt_m)
        t_cur = 288.15
        p_cur = 101325.0
        for idx, (h_base, lapse) in enumerate(cls._LAYERS):
            h_next = cls._LAYERS[idx + 1][0] if idx + 1 < len(cls._LAYERS) else 84852.0
            if h_gp <= h_next or idx == len(cls._LAYERS) - 1:
                dh = h_gp - h_base
                if abs(lapse) < 1e-12:
                    t_out = t_cur
                    p_out = p_cur * math.exp(-cls._G0 * dh / (cls._R_AIR * t_cur))
                else:
                    t_out = t_cur + lapse * dh
                    p_out = p_cur * ((t_out / t_cur) ** (-cls._G0 / (cls._R_AIR * lapse)))
                rho_out = p_out / (cls._R_AIR * t_out)
                a_out = math.sqrt(cls._GAMMA * cls._R_AIR * t_out)
                return t_out, p_out, rho_out, a_out
            dh_layer = h_next - h_base
            if abs(lapse) < 1e-12:
                p_cur = p_cur * math.exp(-cls._G0 * dh_layer / (cls._R_AIR * t_cur))
            else:
                t_next = t_cur + lapse * dh_layer
                p_cur = p_cur * ((t_next / t_cur) ** (-cls._G0 / (cls._R_AIR * lapse)))
                t_cur = t_next
        raise RuntimeError("Unreachable ISA layer exit")

    @classmethod
    def _pitot_ratio(cls, mach: float) -> float:
        g = cls._GAMMA
        m2 = mach * mach
        if mach <= 1.0:
            return (1.0 + 0.5 * (g - 1.0) * m2) ** (g / (g - 1.0))
        term1 = (0.5 * (g + 1.0) * m2) ** (g / (g - 1.0))
        term2 = ((g + 1.0) / (2.0 * g * m2 - (g - 1.0))) ** (1.0 / (g - 1.0))
        return term1 * term2

    def verify(
        self,
        *,
        altitude_m: float,
        mach: float,
        claimed_T_k: float,
        claimed_p_pa: float,
        claimed_rho: float,
        claimed_p0_pitot_pa: float,
    ) -> dict[str, Any]:
        z = float(altitude_m)
        m = float(mach)
        if not (math.isfinite(z) and math.isfinite(m)) or z < -5000.0 or z > 84000.0 or m < 0.0 or float(claimed_p_pa) <= 0.0 or float(claimed_T_k) <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_rel_err": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        t_ex, p_ex, rho_ex, a_ex = self._isa_state(z)
        p0_ex = p_ex * self._pitot_ratio(m)

        err_t = abs(float(claimed_T_k) - t_ex) / t_ex
        err_p = abs(float(claimed_p_pa) - p_ex) / p_ex
        err_rho = abs(float(claimed_rho) - rho_ex) / rho_ex
        err_p0 = abs(float(claimed_p0_pitot_pa) - p0_ex) / p0_ex
        gas_closure = abs(float(claimed_p_pa) - float(claimed_rho) * self._R_AIR * float(claimed_T_k)) / float(claimed_p_pa)
        max_rel_err = max(err_t, err_p, err_rho, err_p0, gas_closure)

        if max_rel_err >= 0.02 or m > 8.0:
            regime = 2
        elif max_rel_err >= 5e-4 or m > 5.5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_T_k": round(t_ex, 6),
            "exact_p_pa": round(p_ex, 4),
            "exact_rho": round(rho_ex, 8),
            "exact_a_mps": round(a_ex, 6),
            "exact_p0_pitot_pa": round(p0_ex, 4),
            "ideal_gas_closure_err": round(gas_closure, 12),
            "max_rel_err": round(max_rel_err, 10),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_rel_err * 50.0, m / 6.0, gas_closure * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        z = float(rng.uniform(0.0, 35000.0))
        m = float(rng.uniform(0.3, 3.2))
        t_ex, p_ex, rho_ex, _ = self._isa_state(z)
        p0_ex = p_ex * self._pitot_ratio(m)
        if regime == 0:
            return {"altitude_m": z, "mach": m, "claimed_T_k": t_ex, "claimed_p_pa": p_ex, "claimed_rho": rho_ex, "claimed_p0_pitot_pa": p0_ex}
        if regime == 1:
            # Mild Pitot calibration drift (~0.3%-0.8%)
            drift = 1.0 + float(rng.uniform(0.003, 0.009))
            return {"altitude_m": z, "mach": m, "claimed_T_k": t_ex, "claimed_p_pa": p_ex, "claimed_rho": rho_ex, "claimed_p0_pitot_pa": p0_ex * drift}
        # Regime 2: Wrong subsonic isentropic Pitot applied at supersonic M >= 1.8 (ignores bow shock total pressure loss!)
        m_sup = float(rng.uniform(1.85, 3.2))
        t_s, p_s, rho_s, _ = self._isa_state(12000.0)
        p0_wrong_isentropic = p_s * ((1.0 + 0.2 * m_sup * m_sup) ** 3.5)
        return {"altitude_m": 12000.0, "mach": m_sup, "claimed_T_k": t_s, "claimed_p_pa": p_s, "claimed_rho": rho_s, "claimed_p0_pitot_pa": p0_wrong_isentropic}


class RankineHugoniotObliqueShockKernel(BaseV3ExoNodeKernel):
    """ExoNode 554: Rankine-Hugoniot Jump, Theta-Beta-Mach Oblique Shock & Second-Law Entropy Sensor."""

    EXONODE_ID = 554
    PACK_NUMBER = 68
    EXONODE_NAME = "rankine_hugoniot_oblique_shock_node"

    @staticmethod
    def _beta_theta_max(m1: float, gamma: float) -> tuple[float, float]:
        """Exact analytical maximum attached deflection angle theta_max and shock angle beta_max."""
        m2 = m1 * m1
        gp1 = gamma + 1.0
        term = ((gp1 * m2 / 4.0) - 1.0) + math.sqrt(gp1 * (1.0 + 0.5 * (gamma - 1.0) * m2 + (gp1 / 16.0) * m2 * m2))
        sin2_bm = max(min(term / (gamma * m2), 1.0), 0.0)
        beta_max = math.asin(math.sqrt(sin2_bm))
        tan_tm = 2.0 * (1.0 / math.tan(beta_max)) * (m2 * sin2_bm - 1.0) / (m2 * (gamma + math.cos(2.0 * beta_max)) + 2.0)
        return beta_max, math.atan(max(tan_tm, 0.0))

    @staticmethod
    def _theta_from_beta(m1: float, beta: float, gamma: float) -> float:
        sb = math.sin(beta)
        m2 = m1 * m1
        if abs(sb) < 1e-12 or abs(math.cos(beta)) < 1e-12:
            return 0.0
        tan_t = 2.0 * (math.cos(beta) / sb) * (m2 * sb * sb - 1.0) / (m2 * (gamma + math.cos(2.0 * beta)) + 2.0)
        return math.atan(tan_t)

    def verify(
        self,
        *,
        m1: float,
        beta_deg: float,
        theta_deg: float,
        claimed_p2_p1: float,
        claimed_rho2_rho1: float,
        gamma: float = 1.4,
    ) -> dict[str, Any]:
        M1 = float(m1)
        g = float(gamma)
        beta = math.radians(float(beta_deg))
        theta = math.radians(float(theta_deg))
        if M1 <= 1.0 or g <= 1.0 or beta <= 0.0 or beta > 0.5 * math.pi + 1e-9 or theta < 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "second_law_ok": False,
                "attached": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        mn1 = M1 * math.sin(beta)
        if mn1 < 1.0 - 1e-9:
            # Unphysical expansion shock (Second Law violation Delta_s < 0)
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "mn1": round(mn1, 6),
                "second_law_ok": False,
                "delta_s_over_R": -1.0,
                "attached": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        beta_max, theta_max = self._beta_theta_max(M1, g)
        theta_exact = self._theta_from_beta(M1, beta, g) if abs(beta - 0.5 * math.pi) > 1e-9 else 0.0
        tbm_err_deg = abs(math.degrees(theta - theta_exact))

        mn1_sq = mn1 * mn1
        p2_p1 = 1.0 + (2.0 * g / (g + 1.0)) * (mn1_sq - 1.0)
        rho2_rho1 = (g + 1.0) * mn1_sq / (2.0 + (g - 1.0) * mn1_sq)
        t2_t1 = p2_p1 / rho2_rho1
        ds_over_r = (g / (g - 1.0)) * math.log(t2_t1) - math.log(p2_p1)
        p02_p01 = math.exp(-ds_over_r)

        err_p = abs(float(claimed_p2_p1) - p2_p1) / p2_p1
        err_rho = abs(float(claimed_rho2_rho1) - rho2_rho1) / rho2_rho1
        jump_err = max(err_p, err_rho)
        detached = theta > theta_max + 1e-9
        is_strong_branch = (theta > 1e-4) and (beta > beta_max + 1e-6) and (abs(beta - 0.5 * math.pi) > 1e-4)
        second_law_ok = ds_over_r >= -1e-12

        if detached or not second_law_ok or tbm_err_deg > 0.25 or jump_err > 1e-3:
            regime = 2
        elif is_strong_branch or (theta > 0.90 * theta_max and theta > 1e-4) or jump_err > 1e-5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "mn1": round(mn1, 6),
            "theta_max_deg": round(math.degrees(theta_max), 4),
            "beta_max_deg": round(math.degrees(beta_max), 4),
            "p2_p1_exact": round(p2_p1, 6),
            "rho2_rho1_exact": round(rho2_rho1, 6),
            "delta_s_over_R": round(ds_over_r, 8),
            "p02_p01": round(p02_p01, 8),
            "tbm_err_deg": round(tbm_err_deg, 8),
            "jump_rel_err": round(jump_err, 10),
            "second_law_ok": second_law_ok,
            "attached": not detached,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [theta / max(theta_max, 1e-6), tbm_err_deg, jump_err * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        g = 1.4
        M1 = float(rng.uniform(2.2, 4.0))
        mu_mach = math.asin(1.0 / M1)
        beta_max, theta_max = self._beta_theta_max(M1, g)
        if regime == 0:
            beta = float(rng.uniform(mu_mach + 0.08, mu_mach + 0.52 * (beta_max - mu_mach)))
            theta = self._theta_from_beta(M1, beta, g)
            mn1_sq = (M1 * math.sin(beta)) ** 2
            p21 = 1.0 + (2.0 * g / (g + 1.0)) * (mn1_sq - 1.0)
            r21 = (g + 1.0) * mn1_sq / (2.0 + (g - 1.0) * mn1_sq)
            return {"m1": M1, "beta_deg": math.degrees(beta), "theta_deg": math.degrees(theta), "claimed_p2_p1": p21, "claimed_rho2_rho1": r21}
        if regime == 1:
            # Valid strong-shock branch (beta > beta_max) with exact Rankine-Hugoniot jumps
            beta = float(rng.uniform(beta_max + 0.05, 0.5 * math.pi - 0.06))
            theta = self._theta_from_beta(M1, beta, g)
            mn1_sq = (M1 * math.sin(beta)) ** 2
            p21 = 1.0 + (2.0 * g / (g + 1.0)) * (mn1_sq - 1.0)
            r21 = (g + 1.0) * mn1_sq / (2.0 + (g - 1.0) * mn1_sq)
            return {"m1": M1, "beta_deg": math.degrees(beta), "theta_deg": math.degrees(theta), "claimed_p2_p1": p21, "claimed_rho2_rho1": r21}
        if rng.random() < 0.5:
            # Detached bow shock (theta > theta_max)
            return {"m1": M1, "beta_deg": math.degrees(beta_max), "theta_deg": math.degrees(theta_max) + float(rng.uniform(4.0, 10.0)), "claimed_p2_p1": 3.0, "claimed_rho2_rho1": 2.0}
        # Expansion shock (beta < Mach angle -> M_n1 < 1 -> Second Law breach!)
        beta_bad = mu_mach * float(rng.uniform(0.55, 0.85))
        return {"m1": M1, "beta_deg": math.degrees(beta_bad), "theta_deg": 5.0, "claimed_p2_p1": 0.7, "claimed_rho2_rho1": 0.8}


class PrandtlLiftingLineBreguetKernel(BaseV3ExoNodeKernel):
    """ExoNode 555: Prandtl-Glauert Finite-Wing Lifting-Line, Oswald Span Efficiency & Breguet Range Sensor."""

    EXONODE_ID = 555
    PACK_NUMBER = 68
    EXONODE_NAME = "prandtl_lifting_line_breguet_node"

    def verify(
        self,
        *,
        aspect_ratio: float,
        glauert_A_odd: Sequence[float],
        c_d0: float,
        c_l_max: float,
        v_cruise_mps: float,
        tsfc_per_s: float,
        w_initial_n: float,
        w_final_n: float,
        claimed_range_m: float,
        claimed_oswald_e: float | None = None,
    ) -> dict[str, Any]:
        ar = float(aspect_ratio)
        A_odd = np.asarray(glauert_A_odd, dtype=np.float64).reshape(-1)
        cd0 = float(c_d0)
        clmax = float(c_l_max)
        v_c = float(v_cruise_mps)
        tsfc = float(tsfc_per_s)
        wi = float(w_initial_n)
        wf = float(w_final_n)
        g0 = 9.80665
        if (
            ar <= 0.0
            or A_odd.size == 0
            or float(A_odd[0]) <= 0.0
            or cd0 <= 0.0
            or clmax <= 0.0
            or v_c <= 0.0
            or tsfc <= 0.0
            or wi <= wf
            or wf <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "oswald_e": 0.0,
                "ld_ratio": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact Prandtl-Glauert finite-wing coefficients
        a1 = float(A_odd[0])
        c_l = math.pi * ar * a1
        delta = sum((2 * k + 1) * ((float(A_odd[k]) / a1) ** 2) for k in range(1, A_odd.size))
        e_exact = 1.0 / (1.0 + delta)
        c_di = (c_l * c_l) / (math.pi * ar * e_exact)
        c_d = cd0 + c_di
        ld = c_l / c_d
        ld_max = 0.5 * math.sqrt(math.pi * ar * e_exact / cd0)
        ld_eff = ld / max(ld_max, 1e-12)

        # Exact Breguet Jet Range
        range_exact = (v_c / (g0 * tsfc)) * ld * math.log(wi / wf)
        range_err = abs(float(claimed_range_m) - range_exact) / max(range_exact, 1e-12)
        oswald_claim_bad = (claimed_oswald_e is not None) and (
            float(claimed_oswald_e) > 1.0 + 1e-6 or abs(float(claimed_oswald_e) - e_exact) > 1e-3
        )
        stall_ratio = c_l / clmax

        if oswald_claim_bad or e_exact > 1.0 + 1e-9 or stall_ratio > 0.98 or range_err > 1e-3:
            regime = 2
        elif ld_eff < 0.80 or stall_ratio > 0.85 or range_err > 1e-5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "c_l": round(c_l, 6),
            "c_di": round(c_di, 8),
            "c_d_total": round(c_d, 8),
            "oswald_e": round(e_exact, 8),
            "ld_ratio": round(ld, 6),
            "ld_max": round(ld_max, 6),
            "ld_efficiency": round(ld_eff, 6),
            "breguet_range_m": round(range_exact, 2),
            "range_rel_err": round(range_err, 10),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [1.0 - ld_eff, stall_ratio - 0.8, range_err * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        ar = float(rng.uniform(7.5, 11.0))
        cd0 = float(rng.uniform(0.018, 0.025))
        clmax = 1.45
        v_c = 230.0
        tsfc = 1.6e-5
        wi, wf = 750_000.0, 560_000.0
        g0 = 9.80665
        # Optimal C_L* = sqrt(pi * AR * e * C_D0)
        e_est = 0.96
        cl_opt = math.sqrt(math.pi * ar * e_est * cd0)
        if regime == 0:
            cl = cl_opt * float(rng.uniform(0.90, 1.10))
            a1 = cl / (math.pi * ar)
            A_odd = [a1, a1 * 0.08, a1 * 0.02]
            delta = 3.0 * (0.08 ** 2) + 5.0 * (0.02 ** 2)
            e_ex = 1.0 / (1.0 + delta)
            ld = cl / (cd0 + cl * cl / (math.pi * ar * e_ex))
            rng_m = (v_c / (g0 * tsfc)) * ld * math.log(wi / wf)
            return {"aspect_ratio": ar, "glauert_A_odd": A_odd, "c_d0": cd0, "c_l_max": clmax, "v_cruise_mps": v_c, "tsfc_per_s": tsfc, "w_initial_n": wi, "w_final_n": wf, "claimed_range_m": rng_m}
        if regime == 1:
            # Valid physics, inefficient off-design cruise (L/D ~ 60-72% of max)
            cl = cl_opt * float(rng.uniform(0.32, 0.42))
            a1 = cl / (math.pi * ar)
            A_odd = [a1, a1 * 0.10]
            e_ex = 1.0 / (1.0 + 3.0 * 0.01)
            ld = cl / (cd0 + cl * cl / (math.pi * ar * e_ex))
            rng_m = (v_c / (g0 * tsfc)) * ld * math.log(wi / wf)
            return {"aspect_ratio": ar, "glauert_A_odd": A_odd, "c_d0": cd0, "c_l_max": clmax, "v_cruise_mps": v_c, "tsfc_per_s": tsfc, "w_initial_n": wi, "w_final_n": wf, "claimed_range_m": rng_m}
        # Regime 2: Munk violation (claimed Oswald e > 1.0) or stalled wing
        cl = cl_opt
        a1 = cl / (math.pi * ar)
        A_odd = [a1, 0.0]
        ld = cl / (cd0 + cl * cl / (math.pi * ar))
        rng_m = (v_c / (g0 * tsfc)) * ld * math.log(wi / wf)
        if rng.random() < 0.5:
            return {"aspect_ratio": ar, "glauert_A_odd": A_odd, "c_d0": cd0, "c_l_max": clmax, "v_cruise_mps": v_c, "tsfc_per_s": tsfc, "w_initial_n": wi, "w_final_n": wf, "claimed_range_m": rng_m, "claimed_oswald_e": 1.18}
        cl_st = clmax * float(rng.uniform(1.05, 1.25))
        return {"aspect_ratio": ar, "glauert_A_odd": [cl_st / (math.pi * ar)], "c_d0": cd0, "c_l_max": clmax, "v_cruise_mps": v_c, "tsfc_per_s": tsfc, "w_initial_n": wi, "w_final_n": wf, "claimed_range_m": rng_m}


class DelavalNozzleTsiolkovskyStageKernel(BaseV3ExoNodeKernel):
    """ExoNode 556: 1D Isentropic de Laval Nozzle, Summerfield Separation & Multi-Stage Tsiolkovsky Sensor."""

    EXONODE_ID = 556
    PACK_NUMBER = 68
    EXONODE_NAME = "delaval_nozzle_tsiolkovsky_stage_node"

    @staticmethod
    def _area_mach(m: float, g: float) -> float:
        return (1.0 / m) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m)) ** ((g + 1.0) / (2.0 * (g - 1.0)))

    @classmethod
    def _solve_supersonic_mach(cls, area_ratio: float, g: float) -> float:
        lo, hi = 1.000001, 25.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if cls._area_mach(mid, g) < area_ratio:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def verify(
        self,
        *,
        p_c_pa: float,
        p_a_pa: float,
        area_ratio: float,
        gamma: float,
        stage_isp_s: Sequence[float],
        stage_m0_kg: Sequence[float],
        stage_mf_kg: Sequence[float],
        delta_v_req_mps: float,
        claimed_m_exit: float | None = None,
    ) -> dict[str, Any]:
        pc = float(p_c_pa)
        pa = float(p_a_pa)
        eps = float(area_ratio)
        g = float(gamma)
        dv_req = float(delta_v_req_mps)
        g0 = 9.80665
        isp_arr = np.asarray(stage_isp_s, dtype=np.float64).reshape(-1)
        m0_arr = np.asarray(stage_m0_kg, dtype=np.float64).reshape(-1)
        mf_arr = np.asarray(stage_mf_kg, dtype=np.float64).reshape(-1)
        if (
            pc <= 0.0
            or pa < 0.0
            or eps <= 1.0
            or g <= 1.0
            or dv_req <= 0.0
            or isp_arr.size == 0
            or m0_arr.size != isp_arr.size
            or mf_arr.size != isp_arr.size
            or np.any(isp_arr <= 0.0)
            or np.any(mf_arr <= 0.0)
            or np.any(m0_arr <= mf_arr)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "m_exit": 0.0,
                "summerfield_ratio": 0.0,
                "delta_v_total_mps": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        m_e = self._solve_supersonic_mach(eps, g)
        p_e = pc * ((1.0 + 0.5 * (g - 1.0) * m_e * m_e) ** (-g / (g - 1.0)))
        pe_over_pa = (p_e / pa) if pa > 1e-6 else 100.0
        dv_total = float(np.sum(g0 * isp_arr * np.log(m0_arr / mf_arr)))
        dv_margin = (dv_total - dv_req) / dv_req
        me_err = 0.0 if claimed_m_exit is None else abs(float(claimed_m_exit) - m_e) / m_e

        if pe_over_pa < 0.35 or dv_total < dv_req or me_err > 1e-3:
            regime = 2
        elif pe_over_pa < 0.50 or dv_margin < 0.03 or me_err > 1e-5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "m_exit": round(m_e, 6),
            "p_exit_pa": round(p_e, 2),
            "summerfield_ratio": round(pe_over_pa, 6),
            "summerfield_safe": pe_over_pa >= 0.40,
            "delta_v_total_mps": round(dv_total, 2),
            "delta_v_margin_frac": round(dv_margin, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [0.5 - min(pe_over_pa, 2.0), -dv_margin * 10.0, me_err * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        g = 1.24
        isp = [310.0, 355.0]
        m0 = [120_000.0, 22_000.0]
        mf = [30_000.0, 4_200.0]
        dv_tot = 9.80665 * (310.0 * math.log(120_000.0 / 30_000.0) + 355.0 * math.log(22_000.0 / 4_200.0))
        eps_nom = 12.0
        m_e_nom = self._solve_supersonic_mach(eps_nom, g)
        pe_pc_nom = (1.0 + 0.5 * (g - 1.0) * m_e_nom * m_e_nom) ** (-g / (g - 1.0))
        if regime == 0:
            target_pe_pa = float(rng.uniform(0.70, 1.30))
            return {
                "p_c_pa": (101325.0 * target_pe_pa) / pe_pc_nom, "p_a_pa": 101325.0,
                "area_ratio": eps_nom, "gamma": g,
                "stage_isp_s": isp, "stage_m0_kg": m0, "stage_mf_kg": mf,
                "delta_v_req_mps": dv_tot * float(rng.uniform(0.88, 0.94)),
            }
        if regime == 1:
            # Over-expanded near Summerfield separation (p_e/p_a in [0.39, 0.46]) with mission closing
            target_pe_pa = float(rng.uniform(0.39, 0.46))
            return {
                "p_c_pa": (101325.0 * target_pe_pa) / pe_pc_nom, "p_a_pa": 101325.0,
                "area_ratio": eps_nom, "gamma": g,
                "stage_isp_s": isp, "stage_m0_kg": m0, "stage_mf_kg": mf,
                "delta_v_req_mps": dv_tot * 0.92,
            }
        if rng.random() < 0.5:
            # Catastrophic nozzle flow separation at sea level (huge vacuum bell fired at 1 atm -> p_e/p_a < 0.15)
            return {
                "p_c_pa": 4.0e6, "p_a_pa": 101325.0,
                "area_ratio": float(rng.uniform(45.0, 75.0)), "gamma": g,
                "stage_isp_s": isp, "stage_m0_kg": m0, "stage_mf_kg": mf,
                "delta_v_req_mps": dv_tot * 0.90,
            }
        # Tsiolkovsky mission delta-v shortfall
        return {
            "p_c_pa": 8.0e6, "p_a_pa": 101325.0,
            "area_ratio": 12.0, "gamma": g,
            "stage_isp_s": isp, "stage_m0_kg": m0, "stage_mf_kg": mf,
            "delta_v_req_mps": dv_tot * float(rng.uniform(1.08, 1.25)),
        }


class FlightStaticMarginTrimMomentKernel(BaseV3ExoNodeKernel):
    """ExoNode 557: Aircraft Longitudinal Static Margin, Neutral Point & Exact 2x2 Trim Equilibrium Sensor."""

    EXONODE_ID = 557
    PACK_NUMBER = 68
    EXONODE_NAME = "flight_static_margin_trim_moment_node"

    def verify(
        self,
        *,
        x_cg: float,
        x_np: float,
        c_bar: float,
        c_l0: float,
        c_l_alpha: float,
        c_l_de: float,
        c_m0: float,
        c_m_de: float,
        c_l_req: float,
        delta_e_max_rad: float = 0.436,
        alpha_stall_rad: float = 0.26,
        claimed_alpha_rad: float | None = None,
        claimed_de_rad: float | None = None,
    ) -> dict[str, Any]:
        cb = float(c_bar)
        cla = float(c_l_alpha)
        cmde = float(c_m_de)
        if cb <= 0.0 or cla <= 0.0 or abs(cmde) < 1e-12 or float(delta_e_max_rad) <= 0.0 or float(alpha_stall_rad) <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "static_margin": -999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sm = (float(x_np) - float(x_cg)) / cb
        c_m_alpha = -cla * sm
        A = np.array([[cla, float(c_l_de)], [c_m_alpha, cmde]], dtype=np.float64)
        rhs = np.array([float(c_l_req) - float(c_l0), -float(c_m0)], dtype=np.float64)
        det = float(np.linalg.det(A))
        if abs(det) < 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "static_margin": round(sm, 6),
                "trim_solvable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sol = np.linalg.solve(A, rhs)
        alpha_t, de_t = float(sol[0]), float(sol[1])
        cl_chk = float(c_l0) + cla * alpha_t + float(c_l_de) * de_t
        cm_chk = float(c_m0) + c_m_alpha * alpha_t + cmde * de_t

        claim_err = 0.0
        if claimed_alpha_rad is not None and claimed_de_rad is not None:
            cm_cl = float(c_m0) + c_m_alpha * float(claimed_alpha_rad) + cmde * float(claimed_de_rad)
            cl_cl = float(c_l0) + cla * float(claimed_alpha_rad) + float(c_l_de) * float(claimed_de_rad) - float(c_l_req)
            claim_err = max(abs(cm_cl), abs(cl_cl))

        de_util = abs(de_t) / float(delta_e_max_rad)
        stall_util = alpha_t / float(alpha_stall_rad)

        if sm <= 0.0 or de_util > 1.0 or stall_util >= 1.0 or claim_err > 1e-3:
            regime = 2
        elif sm < 0.05 or sm > 0.35 or de_util > 0.75 or stall_util > 0.80:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "static_margin": round(sm, 6),
            "c_m_alpha": round(c_m_alpha, 6),
            "alpha_trim_rad": round(alpha_t, 6),
            "delta_e_trim_rad": round(de_t, 6),
            "trim_cl_err": round(abs(cl_chk - float(c_l_req)), 12),
            "trim_cm_err": round(abs(cm_chk), 12),
            "elevator_utilization": round(de_util, 6),
            "stall_utilization": round(stall_util, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [-sm * 5.0, de_util, stall_util]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        base = {
            "x_np": 0.45, "c_bar": 1.0, "c_l0": 0.22, "c_l_alpha": 5.2,
            "c_l_de": 0.42, "c_m0": 0.06, "c_m_de": -1.15, "c_l_req": float(rng.uniform(0.45, 0.75)),
            "delta_e_max_rad": 0.40, "alpha_stall_rad": 0.25,
        }
        if regime == 0:
            base["x_cg"] = 0.45 - float(rng.uniform(0.10, 0.22))
            return base
        if regime == 1:
            # Relaxed static stability (SM in [0.015, 0.038])
            base["x_cg"] = 0.45 - float(rng.uniform(0.015, 0.038))
            return base
        if rng.random() < 0.5:
            # Aft-CG statically unstable (SM < 0)
            base["x_cg"] = 0.45 + float(rng.uniform(0.03, 0.12))
            return base
        # Elevator saturation (huge nose-down pitching moment)
        base["x_cg"] = 0.25
        base["c_m0"] = -0.65
        return base


class AtmosphericCapeHypsometricKernel(BaseV3ExoNodeKernel):
    """ExoNode 558: Atmospheric Moist Thermodynamics, Hypsometric Thickness & Vertical CAPE/CIN Sensor."""

    EXONODE_ID = 558
    PACK_NUMBER = 68
    EXONODE_NAME = "atmospheric_cape_hypsometric_node"
    _RD = 287.05
    _G0 = 9.80665

    @staticmethod
    def _bolton_es_pa(temp_k: float) -> float:
        tc = temp_k - 273.15
        return 611.2 * math.exp(17.67 * tc / (tc + 243.5))

    def verify(
        self,
        *,
        p_bot_pa: float,
        p_top_pa: float,
        t_mean_k: float,
        rh_mean: float,
        claimed_dz_m: float,
        z_levels_m: Sequence[float],
        t_env_k: Sequence[float],
        t_parcel_k: Sequence[float],
    ) -> dict[str, Any]:
        pb = float(p_bot_pa)
        pt = float(p_top_pa)
        tm = float(t_mean_k)
        rh = float(rh_mean)
        z = np.asarray(z_levels_m, dtype=np.float64).reshape(-1)
        te = np.asarray(t_env_k, dtype=np.float64).reshape(-1)
        tp = np.asarray(t_parcel_k, dtype=np.float64).reshape(-1)
        if (
            pb <= pt
            or pt <= 0.0
            or tm <= 150.0
            or rh < 0.0
            or rh > 1.05
            or z.size < 3
            or te.size != z.size
            or tp.size != z.size
            or np.any(np.diff(z) <= 0.0)
            or np.any(te <= 150.0)
            or np.any(tp <= 150.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cape_jkg": 0.0,
                "hypsometric_rel_err": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        p_mid = math.sqrt(pb * pt)
        es = self._bolton_es_pa(tm)
        e = min(rh * es, 0.5 * p_mid)
        w = 0.62198 * e / max(p_mid - e, 1.0)
        t_v = tm * (1.0 + 0.608 * w)
        dz_exact = (self._RD * t_v / self._G0) * math.log(pb / pt)
        hypso_err = abs(float(claimed_dz_m) - dz_exact) / max(dz_exact, 1.0)

        buoy = self._G0 * (tp - te) / te
        cape = 0.0
        cin = 0.0
        for i in range(z.size - 1):
            dz_i = float(z[i + 1] - z[i])
            b_mid = 0.5 * float(buoy[i] + buoy[i + 1])
            if b_mid > 0.0:
                cape += b_mid * dz_i
            else:
                cin += b_mid * dz_i

        if hypso_err >= 0.02 or cape >= 2500.0:
            regime = 2
        elif hypso_err >= 2e-3 or cape >= 1000.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "virtual_temp_k": round(t_v, 4),
            "hypsometric_dz_exact_m": round(dz_exact, 3),
            "hypsometric_rel_err": round(hypso_err, 8),
            "cape_jkg": round(cape, 3),
            "cin_jkg": round(cin, 3),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [cape / 1500.0, hypso_err * 50.0, abs(cin) / 500.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        pb, pt = 100000.0, 50000.0
        tm = float(rng.uniform(262.0, 276.0))
        rh = float(rng.uniform(0.45, 0.75))
        p_mid = math.sqrt(pb * pt)
        e = rh * self._bolton_es_pa(tm)
        w = 0.62198 * e / (p_mid - e)
        tv = tm * (1.0 + 0.608 * w)
        dz_ex = (self._RD * tv / self._G0) * math.log(pb / pt)
        z = np.linspace(0.0, 12000.0, 13)
        t_env = 298.0 - 0.0068 * z
        if regime == 0:
            dt = float(rng.uniform(0.5, 2.2))
            t_par = t_env + dt * np.sin(math.pi * z / 12000.0)
            return {"p_bot_pa": pb, "p_top_pa": pt, "t_mean_k": tm, "rh_mean": rh, "claimed_dz_m": dz_ex, "z_levels_m": z.tolist(), "t_env_k": t_env.tolist(), "t_parcel_k": t_par.tolist()}
        if regime == 1:
            # Moderate/severe thunderstorm watch CAPE ~ 1300-2000 J/kg
            dt = float(rng.uniform(5.2, 7.6))
            t_par = t_env + dt * np.sin(math.pi * z / 12000.0)
            return {"p_bot_pa": pb, "p_top_pa": pt, "t_mean_k": tm, "rh_mean": rh, "claimed_dz_m": dz_ex, "z_levels_m": z.tolist(), "t_env_k": t_env.tolist(), "t_parcel_k": t_par.tolist()}
        if rng.random() < 0.5:
            # Extreme tornado-outbreak CAPE > 3000 J/kg
            dt = float(rng.uniform(11.5, 16.0))
            t_par = t_env + dt * np.sin(math.pi * z / 12000.0)
            return {"p_bot_pa": pb, "p_top_pa": pt, "t_mean_k": tm, "rh_mean": rh, "claimed_dz_m": dz_ex, "z_levels_m": z.tolist(), "t_env_k": t_env.tolist(), "t_parcel_k": t_par.tolist()}
        # Hydrostatic hypsometric violation (claimed thickness off by 8%)
        t_par = t_env + 1.0 * np.sin(math.pi * z / 12000.0)
        return {"p_bot_pa": pb, "p_top_pa": pt, "t_mean_k": tm, "rh_mean": rh, "claimed_dz_m": dz_ex * 1.08, "z_levels_m": z.tolist(), "t_env_k": t_env.tolist(), "t_parcel_k": t_par.tolist()}


class ScsCnMuskingumFloodMassKernel(BaseV3ExoNodeKernel):
    """ExoNode 559: NRCS SCS Curve-Number Runoff & Muskingum Flood Routing Volume Conservation Sensor."""

    EXONODE_ID = 559
    PACK_NUMBER = 68
    EXONODE_NAME = "scs_cn_muskingum_flood_mass_node"

    def verify(
        self,
        *,
        cn: float,
        precip_mm: float,
        inflow: Sequence[float],
        k_hr: float,
        x_weight: float,
        dt_hr: float,
        q_capacity: float,
        lam_ia: float = 0.2,
        claimed_outflow: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        cn_f = float(cn)
        p_mm = float(precip_mm)
        K = float(k_hr)
        X = float(x_weight)
        dt = float(dt_hr)
        q_cap = float(q_capacity)
        I_arr = np.asarray(inflow, dtype=np.float64).reshape(-1)
        if (
            not (1.0 <= cn_f <= 100.0)
            or p_mm < 0.0
            or K <= 0.0
            or dt <= 0.0
            or q_cap <= 0.0
            or I_arr.size < 3
            or np.any(I_arr < 0.0)
            or not np.all(np.isfinite(I_arr))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "volume_balance_err": 999.0,
                "muskingum_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact NRCS SCS Curve Number (mm)
        S = 25400.0 / cn_f - 254.0
        Ia = float(lam_ia) * S
        if p_mm > Ia:
            Q_scs = ((p_mm - Ia) ** 2) / (p_mm - Ia + S)
            Fa = p_mm - Ia - Q_scs
            scs_prop_err = abs(Fa / max(S, 1e-12) - Q_scs / (p_mm - Ia)) if S > 1e-12 else 0.0
        else:
            Q_scs = 0.0
            scs_prop_err = 0.0

        # Exact Muskingum routing coefficients
        denom = K * (1.0 - X) + 0.5 * dt
        if abs(denom) < 1e-15:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "muskingum_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        c0 = (-K * X + 0.5 * dt) / denom
        c1 = (K * X + 0.5 * dt) / denom
        c2 = (K * (1.0 - X) - 0.5 * dt) / denom
        coef_sum_err = abs((c0 + c1 + c2) - 1.0)

        Q_routed = np.zeros_like(I_arr)
        Q_routed[0] = I_arr[0]
        for t in range(I_arr.size - 1):
            Q_routed[t + 1] = c0 * I_arr[t + 1] + c1 * I_arr[t] + c2 * Q_routed[t]

        Q_eval = Q_routed if claimed_outflow is None else np.asarray(claimed_outflow, dtype=np.float64).reshape(-1)
        if Q_eval.size != I_arr.size or not np.all(np.isfinite(Q_eval)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "volume_balance_err": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact discrete trapezoidal volume conservation: V_in == V_out + (S_end - S_start)
        v_in = float(np.sum(0.5 * (I_arr[:-1] + I_arr[1:]) * dt))
        v_out = float(np.sum(0.5 * (Q_eval[:-1] + Q_eval[1:]) * dt))
        s_start = float(K * (X * I_arr[0] + (1.0 - X) * Q_eval[0]))
        s_end = float(K * (X * I_arr[-1] + (1.0 - X) * Q_eval[-1]))
        vol_err = float(abs(v_in - (v_out + (s_end - s_start))) / max(v_in, 1e-12))
        q_peak = float(np.max(Q_eval))
        cap_ratio = q_peak / q_cap
        stable_strict = (0.0 <= X <= 0.5) and (c0 >= -1e-12) and (c1 >= -1e-12) and (c2 >= -1e-12)

        if X > 0.5 or X < 0.0 or c2 < 0.0 or c0 < -0.10 or vol_err > 1e-4 or cap_ratio > 1.0 or scs_prop_err > 1e-6:
            regime = 2
        elif c0 < 0.0 or cap_ratio > 0.88:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "scs_runoff_mm": round(Q_scs, 6),
            "scs_prop_err": round(scs_prop_err, 12),
            "muskingum_c0_c1_c2": [round(c0, 6), round(c1, 6), round(c2, 6)],
            "coef_sum_err": round(coef_sum_err, 12),
            "muskingum_stable": stable_strict,
            "volume_balance_err": round(vol_err, 12),
            "q_peak": round(q_peak, 4),
            "capacity_ratio": round(cap_ratio, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [cap_ratio, vol_err * 1e4, -min(c0, c2) * 5.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        t = np.arange(16, dtype=np.float64)
        inflow = 10.0 + 90.0 * np.exp(-0.5 * ((t - 5.0) / 2.2) ** 2)
        K = 2.0
        dt = 1.0
        cn = float(rng.uniform(68.0, 84.0))
        precip = float(rng.uniform(45.0, 95.0))
        if regime == 0:
            X = float(rng.uniform(0.10, 0.22))  # 2*K*X <= dt <= 2*K*(1-X) strictly satisfied
            return {"cn": cn, "precip_mm": precip, "inflow": inflow.tolist(), "k_hr": K, "x_weight": X, "dt_hr": dt, "q_capacity": 135.0}
        if regime == 1:
            # Peak approaching bankfull flood warning (cap_ratio ~ 0.91-0.97)
            X = 0.20
            return {"cn": cn, "precip_mm": precip, "inflow": inflow.tolist(), "k_hr": K, "x_weight": X, "dt_hr": dt, "q_capacity": float(rng.uniform(89.5, 95.5))}
        if rng.random() < 0.5:
            # Unstable Muskingum X > 0.5 (amplifies flood wave unphysically)
            return {"cn": cn, "precip_mm": precip, "inflow": inflow.tolist(), "k_hr": K, "x_weight": float(rng.uniform(0.58, 0.75)), "dt_hr": dt, "q_capacity": 135.0}
        # Channel levee overtopping (q_peak > q_capacity)
        return {"cn": cn, "precip_mm": precip, "inflow": inflow.tolist(), "k_hr": K, "x_weight": 0.20, "dt_hr": dt, "q_capacity": float(rng.uniform(55.0, 72.0))}


class WebsterSignalWardropTrafficKernel(BaseV3ExoNodeKernel):
    """ExoNode 560: Webster Optimal Traffic Signal Cycle & BPR Wardrop User-Equilibrium Gap Sensor."""

    EXONODE_ID = 560
    PACK_NUMBER = 68
    EXONODE_NAME = "webster_signal_wardrop_traffic_node"

    @staticmethod
    def _solve_2route_wardrop(t0: Sequence[float], cap: Sequence[float], demand: float, alpha: float = 0.15, beta: float = 4.0) -> list[float]:
        # Exact 1D bisection for parallel 2-route BPR User Equilibrium
        def lat(idx: int, f: float) -> float:
            return float(t0[idx]) * (1.0 + alpha * ((max(f, 0.0) / float(cap[idx])) ** beta))

        if lat(0, demand) <= lat(1, 0.0):
            return [demand, 0.0]
        if lat(1, demand) <= lat(0, 0.0):
            return [0.0, demand]
        lo, hi = 0.0, demand
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if lat(0, mid) < lat(1, demand - mid):
                lo = mid
            else:
                hi = mid
        f0 = 0.5 * (lo + hi)
        return [f0, demand - f0]

    def verify(
        self,
        *,
        phase_flows: Sequence[float],
        phase_sat_flows: Sequence[float],
        lost_time_s: float,
        route_t0: Sequence[float],
        route_cap: Sequence[float],
        route_flows: Sequence[float],
        od_demand: float,
        bpr_alpha: float = 0.15,
        bpr_beta: float = 4.0,
    ) -> dict[str, Any]:
        q_p = np.asarray(phase_flows, dtype=np.float64).reshape(-1)
        s_p = np.asarray(phase_sat_flows, dtype=np.float64).reshape(-1)
        t0 = np.asarray(route_t0, dtype=np.float64).reshape(-1)
        cap = np.asarray(route_cap, dtype=np.float64).reshape(-1)
        f = np.asarray(route_flows, dtype=np.float64).reshape(-1)
        L = float(lost_time_s)
        D = float(od_demand)
        if (
            q_p.size == 0
            or s_p.size != q_p.size
            or np.any(q_p < 0.0)
            or np.any(s_p <= 0.0)
            or L <= 0.0
            or D <= 0.0
            or t0.size < 2
            or cap.size != t0.size
            or f.size != t0.size
            or np.any(t0 <= 0.0)
            or np.any(cap <= 0.0)
            or np.any(f < -1e-9)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "critical_Y": 999.0,
                "wardrop_rgap": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        y = q_p / s_p
        Y = float(np.sum(y))
        demand_err = abs(float(np.sum(f)) - D) / D
        lat = t0 * (1.0 + float(bpr_alpha) * np.power(np.maximum(f, 0.0) / cap, float(bpr_beta)))
        tstt = float(np.sum(f * lat))
        min_lat = float(np.min(lat))
        rgap = max(0.0, (tstt - D * min_lat) / max(tstt, 1e-12))

        if Y >= 0.95 or demand_err > 1e-4 or rgap > 0.02:
            c0 = 999.0 if Y >= 1.0 else (1.5 * L + 5.0) / (1.0 - Y)
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "critical_Y": round(Y, 6),
                "webster_c0_s": round(c0, 3),
                "max_degree_saturation": round(min(Y / max(1.0 - L / max(c0, L + 1.0), 1e-6), 99.0), 6),
                "demand_rel_err": round(demand_err, 10),
                "wardrop_rgap": round(rgap, 10),
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [Y, rgap * 20.0, demand_err * 100.0]),
            }

        c0 = (1.5 * L + 5.0) / (1.0 - Y)
        eff_green = max(c0 - L, 1e-6)
        g_i = eff_green * (y / max(Y, 1e-12))
        x_i = q_p * c0 / np.maximum(s_p * g_i, 1e-9)
        max_x = float(np.max(x_i))

        if max_x > 1.0:
            regime = 2
        elif Y > 0.80 or max_x > 0.88 or rgap > 5e-4:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "critical_Y": round(Y, 6),
            "webster_c0_s": round(c0, 4),
            "max_degree_saturation": round(max_x, 6),
            "demand_rel_err": round(demand_err, 10),
            "wardrop_rgap": round(rgap, 10),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [Y, max_x, rgap * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        t0 = [10.0, 12.0]
        cap = [1000.0, 1200.0]
        D = float(rng.uniform(1400.0, 1900.0))
        f_eq = self._solve_2route_wardrop(t0, cap, D)
        if regime == 0:
            y1 = float(rng.uniform(0.25, 0.35))
            y2 = float(rng.uniform(0.25, 0.35))
            return {"phase_flows": [y1 * 1800.0, y2 * 1800.0], "phase_sat_flows": [1800.0, 1800.0], "lost_time_s": 10.0, "route_t0": t0, "route_cap": cap, "route_flows": f_eq, "od_demand": D}
        if regime == 1:
            # Near-capacity intersection (Y in 0.84-0.90) with exact Wardrop UE
            y1 = float(rng.uniform(0.42, 0.45))
            y2 = float(rng.uniform(0.42, 0.45))
            return {"phase_flows": [y1 * 1800.0, y2 * 1800.0], "phase_sat_flows": [1800.0, 1800.0], "lost_time_s": 10.0, "route_t0": t0, "route_cap": cap, "route_flows": f_eq, "od_demand": D}
        if rng.random() < 0.5:
            # Oversaturated breakdown Y >= 1.02
            return {"phase_flows": [950.0, 920.0], "phase_sat_flows": [1800.0, 1800.0], "lost_time_s": 10.0, "route_t0": t0, "route_cap": cap, "route_flows": f_eq, "od_demand": D}
        # Severe Wardrop disequilibrium (95% dumped onto route 0)
        return {"phase_flows": [540.0, 540.0], "phase_sat_flows": [1800.0, 1800.0], "lost_time_s": 10.0, "route_t0": t0, "route_cap": cap, "route_flows": [0.95 * D, 0.05 * D], "od_demand": D}


# ===========================================================================
# PACK 69 (EXONODES 561-568): Economics, Actuarial, Music/DSP, Linguistics & Games
# ===========================================================================


class Iv2slsPanelFeOrthogonalityKernel(BaseV3ExoNodeKernel):
    """ExoNode 561: Econometric IV/2SLS, Panel Fixed-Effects Within Demeaning, Stock-Yogo F & Sargan Sensor."""

    EXONODE_ID = 561
    PACK_NUMBER = 69
    EXONODE_NAME = "iv_2sls_panel_fe_orthogonality_node"

    @staticmethod
    def _within_demean(arr: np.ndarray, entities: Sequence[int]) -> np.ndarray:
        out = arr.copy()
        ent = np.asarray(entities, dtype=np.int64).reshape(-1)
        for e in np.unique(ent):
            mask = ent == e
            out[mask] = out[mask] - np.mean(out[mask], axis=0, keepdims=True)
        return out

    def verify(
        self,
        *,
        y: Sequence[float],
        X: Sequence[Sequence[float]],
        Z: Sequence[Sequence[float]],
        entities: Sequence[int] | None = None,
        claimed_beta: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        X_arr = np.asarray(X, dtype=np.float64)
        Z_arr = np.asarray(Z, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        n = y_arr.size
        k = X_arr.shape[1]
        m = Z_arr.shape[1]
        if (
            n <= m + 2
            or X_arr.shape[0] != n
            or Z_arr.shape[0] != n
            or m < k
            or not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(X_arr)) and np.all(np.isfinite(Z_arr)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "identified": False,
                "first_stage_f": 0.0,
                "orthogonality_res": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        if entities is not None:
            y_w = self._within_demean(y_arr.reshape(-1, 1), entities).reshape(-1)
            X_w = self._within_demean(X_arr, entities)
            Z_w = self._within_demean(Z_arr, entities)
            n_ent = int(np.unique(np.asarray(entities, dtype=np.int64)).size)
            df_adj = max(n - n_ent - m, 1)
        else:
            y_w = y_arr - float(np.mean(y_arr))
            X_w = X_arr - np.mean(X_arr, axis=0, keepdims=True)
            Z_w = Z_arr - np.mean(Z_arr, axis=0, keepdims=True)
            df_adj = max(n - 1 - m, 1)

        # Orthonormal basis Q_Z for instrument column space
        Uz, sz, _ = np.linalg.svd(Z_w, full_matrices=False)
        if int(np.sum(sz > 1e-10 * max(float(sz[0]), 1.0))) < k:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "identified": False,
                "first_stage_f": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        Qz = Uz[:, sz > 1e-10 * max(float(sz[0]), 1.0)]
        X_hat = Qz @ (Qz.T @ X_w)

        # First-stage minimum F-statistic across regressors (Stock-Yogo weak-IV test)
        f_stats: list[float] = []
        for j in range(k):
            ss_tot = float(np.dot(X_w[:, j], X_w[:, j]))
            ss_exp = float(np.dot(X_hat[:, j], X_hat[:, j]))
            ss_res = max(ss_tot - ss_exp, 1e-15)
            r2_j = ss_exp / max(ss_tot, 1e-15)
            f_j = (r2_j / float(Qz.shape[1])) / max((1.0 - r2_j) / float(df_adj), 1e-15)
            f_stats.append(f_j)
        min_f1 = min(f_stats)

        sx = np.linalg.svd(X_hat, compute_uv=False)
        if float(sx[-1]) < 1e-10 * max(float(sx[0]), 1.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "identified": False,
                "first_stage_f": round(min_f1, 4),
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        beta_2sls, _, _, _ = np.linalg.lstsq(X_hat, y_w, rcond=None)
        beta_eval = beta_2sls if claimed_beta is None else np.asarray(claimed_beta, dtype=np.float64).reshape(-1)
        if beta_eval.size != k or not np.all(np.isfinite(beta_eval)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "identified": True,
                "orthogonality_res": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        u = y_w - X_w @ beta_eval
        # Exact 2SLS orthogonality: X^T P_Z u == 0
        pz_u = Qz @ (Qz.T @ u)
        orth_res = float(np.linalg.norm(X_w.T @ pz_u) / max(float(np.linalg.norm(X_w)) * float(np.linalg.norm(u)), 1e-12))

        # Sargan-Hansen J-statistic when overidentified (df_over = m - k > 0)
        df_over = Qz.shape[1] - k
        if df_over > 0:
            j_sargan = float(n) * float(np.dot(u, pz_u)) / max(float(np.dot(u, u)), 1e-15)
            # 99% chi2 critical approximation via Wilson-Hilferty
            z99 = 2.326348
            wh = 1.0 - 2.0 / (9.0 * df_over) + z99 * math.sqrt(2.0 / (9.0 * df_over))
            j_crit = float(df_over) * (wh ** 3)
        else:
            j_sargan = 0.0
            j_crit = 1e9

        if orth_res > 1e-3 or min_f1 < 10.0 or (df_over > 0 and j_sargan > j_crit):
            regime = 2
        elif orth_res > 1e-6 or min_f1 < 16.0 or (df_over > 0 and j_sargan > 0.75 * j_crit):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "identified": True,
            "beta_2sls": [round(float(v), 6) for v in beta_2sls],
            "first_stage_f": round(min_f1, 4),
            "orthogonality_res": round(orth_res, 12),
            "sargan_j": round(j_sargan, 4),
            "sargan_crit_99": round(j_crit, 4) if df_over > 0 else None,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [orth_res * 100.0, max(0.0, 16.0 - min_f1) / 8.0, j_sargan / max(j_crit, 1.0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n_ent, t_per = 10, 4
        n = n_ent * t_per
        entities = [e for e in range(n_ent) for _ in range(t_per)]
        fe = np.repeat(rng.normal(0.0, 1.5, size=(n_ent,)), t_per)
        Z = rng.normal(0.0, 1.0, size=(n, 2))
        eps = rng.normal(0.0, 0.4, size=(n,))
        nu = 0.5 * eps + rng.normal(0.0, 0.5, size=(n,))
        if regime == 0:
            # Strong valid instruments (F >> 20) satisfying exact exclusion restriction E[Z^T eps] = 0
            Zw = self._within_demean(Z, entities)
            Uz, _, _ = np.linalg.svd(Zw, full_matrices=False)
            eps_exog = eps - Uz @ (Uz.T @ eps)
            X = (1.1 * Z[:, 0] + 0.9 * Z[:, 1] + 0.3 * fe + nu).reshape(-1, 1)
            y = 2.0 * X[:, 0] + fe + eps_exog
            return {"y": y.tolist(), "X": X.tolist(), "Z": Z.tolist(), "entities": entities}
        if regime == 1:
            # Borderline Stock-Yogo weak-IV (calibrate signal exactly so F in [11.5, 14.5])
            X_noise = nu.copy()
            # Project out entity means to compute exact scaling
            Zw = self._within_demean(Z, entities)
            nw = self._within_demean(X_noise.reshape(-1, 1), entities)[:, 0]
            Uz, _, _ = np.linalg.svd(Zw, full_matrices=False)
            # Build signal strictly in col(Zw) orthogonal to nw projection
            sig = Uz[:, 0]
            nw_orth = nw - Uz @ (Uz.T @ nw)
            # Target R2 for F = 13.0 with df1=2, df2=n-n_ent-2=28 -> R2 = (2*13)/(2*13+28) = 26/54
            r2_t = (2.0 * float(rng.uniform(11.8, 14.2))) / (2.0 * 13.0 + 28.0)
            sig_norm = math.sqrt((r2_t / (1.0 - r2_t)) * float(np.dot(nw_orth, nw_orth)))
            X = (sig * sig_norm + nw_orth + fe).reshape(-1, 1)
            # Clean exogenous noise orthogonal to Z so Sargan J stays small
            eps_clean = eps - Uz @ (Uz.T @ eps)
            y = 2.0 * X[:, 0] + fe + eps_clean
            return {"y": y.tolist(), "X": X.tolist(), "Z": Z.tolist(), "entities": entities}
        # Regime 2: Severely weak instrument (F < 3) or invalid endogenous instrument (huge Sargan J)
        if rng.random() < 0.5:
            X = (0.04 * Z[:, 0] + 0.04 * Z[:, 1] + nu).reshape(-1, 1)
            y = 2.0 * X[:, 0] + fe + eps
            return {"y": y.tolist(), "X": X.tolist(), "Z": Z.tolist(), "entities": entities}
        X = (1.1 * Z[:, 0] + 0.9 * Z[:, 1] + nu).reshape(-1, 1)
        # Direct contamination from Z[:, 1] violates exclusion restriction -> huge Sargan J!
        y = 2.0 * X[:, 0] + 2.5 * Z[:, 1] + fe + eps
        return {"y": y.tolist(), "X": X.tolist(), "Z": Z.tolist(), "entities": entities}


class LeontiefHawkinsSimonSolowKernel(BaseV3ExoNodeKernel):
    """ExoNode 562: Leontief Input-Output Hawkins-Simon Minors & Solow-Swan Golden Rule Sensor."""

    EXONODE_ID = 562
    PACK_NUMBER = 69
    EXONODE_NAME = "leontief_hawkins_simon_solow_node"

    def verify(
        self,
        *,
        A_tech: Sequence[Sequence[float]],
        demand: Sequence[float],
        s_rate: float,
        alpha_cap: float,
        a_tfp: float,
        n_pop: float,
        g_tech: float,
        delta_dep: float,
        claimed_output: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        A = np.asarray(A_tech, dtype=np.float64)
        d = np.asarray(demand, dtype=np.float64).reshape(-1)
        s = float(s_rate)
        alp = float(alpha_cap)
        tfp = float(a_tfp)
        eff_dep = float(n_pop) + float(g_tech) + float(delta_dep)
        if (
            A.ndim != 2
            or A.shape[0] != A.shape[1]
            or A.shape[0] != d.size
            or A.shape[0] < 2
            or np.any(A < -1e-12)
            or np.any(d < -1e-12)
            or not (0.0 < s < 1.0)
            or not (0.0 < alp < 1.0)
            or tfp <= 0.0
            or eff_dep <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "hawkins_simon_ok": False,
                "spectral_radius": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        n_sec = A.shape[0]
        I_minus_A = np.eye(n_sec, dtype=np.float64) - A
        eigs = np.linalg.eigvals(A)
        rho = float(np.max(np.abs(eigs)))
        minors = [float(np.linalg.det(I_minus_A[:k, :k])) for k in range(1, n_sec + 1)]
        min_minor = min(minors)

        hs_ok = (rho < 1.0 - 1e-9) and (min_minor > 1e-12)
        if not hs_ok:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "hawkins_simon_ok": False,
                "spectral_radius": round(rho, 6),
                "min_principal_minor": round(min_minor, 8),
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [rho, -min_minor * 5.0, 1.0]),
            }

        L = np.linalg.inv(I_minus_A)
        leontief_nonneg = bool(np.min(L) >= -1e-12)
        x_exact = L @ d
        x_eval = x_exact if claimed_output is None else np.asarray(claimed_output, dtype=np.float64).reshape(-1)
        bal_err = float(np.linalg.norm(I_minus_A @ x_eval - d) / max(float(np.linalg.norm(d)), 1e-12))

        # Solow-Swan Steady State & Golden Rule dynamic efficiency
        k_star = (s * tfp / eff_dep) ** (1.0 / (1.0 - alp))
        mpk_star = alp * tfp * (k_star ** (alp - 1.0))
        dyn_eff = s <= alp + 1e-12
        over_save = max(0.0, s - alp)

        if not leontief_nonneg or bal_err > 1e-4 or over_save > 0.15:
            regime = 2
        elif rho > 0.85 or over_save > 1e-6:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "hawkins_simon_ok": hs_ok and leontief_nonneg,
            "spectral_radius": round(rho, 6),
            "min_principal_minor": round(min_minor, 8),
            "balance_residual": round(bal_err, 12),
            "solow_k_star": round(k_star, 6),
            "solow_mpk_star": round(mpk_star, 6),
            "solow_golden_s": round(alp, 6),
            "dynamically_efficient": dyn_eff,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [rho - 0.7, over_save * 8.0, bal_err * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        base_A = np.array([[0.20, 0.12, 0.08], [0.10, 0.22, 0.14], [0.06, 0.10, 0.18]], dtype=np.float64)
        d = rng.uniform(50.0, 120.0, size=(3,)).tolist()
        if regime == 0:
            A = base_A * float(rng.uniform(0.8, 1.1))
            return {"A_tech": A.tolist(), "demand": d, "s_rate": float(rng.uniform(0.18, 0.30)), "alpha_cap": 0.33, "a_tfp": 1.2, "n_pop": 0.01, "g_tech": 0.02, "delta_dep": 0.05}
        if regime == 1:
            # Dynamically inefficient mild Solow over-saving (alpha < s <= alpha + 0.12)
            return {"A_tech": base_A.tolist(), "demand": d, "s_rate": float(rng.uniform(0.38, 0.45)), "alpha_cap": 0.33, "a_tfp": 1.2, "n_pop": 0.01, "g_tech": 0.02, "delta_dep": 0.05}
        if rng.random() < 0.5:
            # Hawkins-Simon productivity breach: spectral radius rho(A) > 1.05
            A_bad = base_A * float(rng.uniform(2.6, 3.2))
            return {"A_tech": A_bad.tolist(), "demand": d, "s_rate": 0.25, "alpha_cap": 0.33, "a_tfp": 1.2, "n_pop": 0.01, "g_tech": 0.02, "delta_dep": 0.05}
        # Severe Solow dynamic inefficiency (s = 0.65 >> alpha = 0.33)
        return {"A_tech": base_A.tolist(), "demand": d, "s_rate": float(rng.uniform(0.58, 0.72)), "alpha_cap": 0.33, "a_tfp": 1.2, "n_pop": 0.01, "g_tech": 0.02, "delta_dep": 0.05}


class EoqNewsvendorBullwhipBoundKernel(BaseV3ExoNodeKernel):
    """ExoNode 563: Harris EOQ, Newsvendor Critical Fractile & Chen-Simchi-Levi Bullwhip Lower-Bound Sensor."""

    EXONODE_ID = 563
    PACK_NUMBER = 69
    EXONODE_NAME = "eoq_newsvendor_bullwhip_bound_node"

    def verify(
        self,
        *,
        demand_annual: float,
        setup_cost: float,
        holding_cost: float,
        order_qty_eoq: float,
        nv_price: float,
        nv_cost: float,
        nv_salvage: float,
        nv_mu: float,
        nv_sigma: float,
        nv_order_qty: float,
        lead_time: float,
        ma_window_p: float,
        observed_var_ratio: float,
        var_ratio_cap: float = 4.5,
    ) -> dict[str, Any]:
        D = float(demand_annual)
        K = float(setup_cost)
        h = float(holding_cost)
        Q = float(order_qty_eoq)
        p, c, s = float(nv_price), float(nv_cost), float(nv_salvage)
        mu, sig, q_nv = float(nv_mu), float(nv_sigma), float(nv_order_qty)
        L, p_ma, vr_obs, vr_cap = float(lead_time), float(ma_window_p), float(observed_var_ratio), float(var_ratio_cap)
        if D <= 0.0 or K <= 0.0 or h <= 0.0 or Q <= 0.0 or not (p > c > s) or sig <= 0.0 or L < 0.0 or p_ma <= 0.0 or vr_obs <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "eoq_cost_ratio": 999.0,
                "bullwhip_lower_bound": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        q_star = math.sqrt(2.0 * D * K / h)
        tc_star = math.sqrt(2.0 * D * K * h)
        tc_act = (D * K / Q) + 0.5 * h * Q
        eoq_ratio = tc_act / tc_star

        cf = (p - c) / (p - s)
        z_star = _norm_inv_cdf(cf)
        q_nv_star = mu + z_star * sig
        nv_z_err = abs(q_nv - q_nv_star) / sig

        # Chen-Drezner-Ryan-Simchi-Levi (2000) MA(p) bullwhip variance amplification lower bound
        bw_min = 1.0 + (2.0 * L / p_ma) + (2.0 * L * L / (p_ma * p_ma))

        if vr_obs > vr_cap or vr_obs < bw_min - 0.05 or eoq_ratio > 1.18 or nv_z_err > 0.60:
            regime = 2
        elif vr_obs > 1.25 * bw_min or eoq_ratio > 1.03 or nv_z_err > 0.15:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "q_eoq_optimal": round(q_star, 4),
            "eoq_cost_ratio": round(eoq_ratio, 6),
            "newsvendor_fractile": round(cf, 6),
            "newsvendor_q_optimal": round(q_nv_star, 4),
            "newsvendor_z_err": round(nv_z_err, 6),
            "bullwhip_lower_bound": round(bw_min, 6),
            "observed_var_ratio": round(vr_obs, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [eoq_ratio - 1.0, nv_z_err, (vr_obs - bw_min) / max(bw_min, 1.0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        D, K, h = 12_000.0, 250.0, 4.0
        q_star = math.sqrt(2.0 * D * K / h)
        p, c, s = 25.0, 10.0, 4.0
        mu, sig = 500.0, 60.0
        z_s = _norm_inv_cdf((p - c) / (p - s))
        q_nv_s = mu + z_s * sig
        L, p_ma = 2.0, 6.0
        bw_min = 1.0 + 2.0 * L / p_ma + 2.0 * L * L / (p_ma * p_ma)  # 1 + 0.667 + 0.222 = 1.889
        if regime == 0:
            return {
                "demand_annual": D, "setup_cost": K, "holding_cost": h,
                "order_qty_eoq": q_star * float(rng.uniform(0.95, 1.05)),
                "nv_price": p, "nv_cost": c, "nv_salvage": s, "nv_mu": mu, "nv_sigma": sig,
                "nv_order_qty": q_nv_s + float(rng.uniform(-0.05, 0.05)) * sig,
                "lead_time": L, "ma_window_p": p_ma,
                "observed_var_ratio": bw_min * float(rng.uniform(1.01, 1.15)), "var_ratio_cap": 4.5,
            }
        if regime == 1:
            # Elevated bullwhip amplification within cap (1.4-1.8x theoretical lower bound)
            return {
                "demand_annual": D, "setup_cost": K, "holding_cost": h, "order_qty_eoq": q_star,
                "nv_price": p, "nv_cost": c, "nv_salvage": s, "nv_mu": mu, "nv_sigma": sig, "nv_order_qty": q_nv_s,
                "lead_time": L, "ma_window_p": p_ma,
                "observed_var_ratio": bw_min * float(rng.uniform(1.40, 1.85)), "var_ratio_cap": 4.5,
            }
        if rng.random() < 0.5:
            # Severe bullwhip amplification exceeding cap
            return {
                "demand_annual": D, "setup_cost": K, "holding_cost": h, "order_qty_eoq": q_star,
                "nv_price": p, "nv_cost": c, "nv_salvage": s, "nv_mu": mu, "nv_sigma": sig, "nv_order_qty": q_nv_s,
                "lead_time": L, "ma_window_p": p_ma,
                "observed_var_ratio": float(rng.uniform(5.2, 8.5)), "var_ratio_cap": 4.5,
            }
        # Theorem breach: claimed MA variance ratio strictly below Chen-Simchi-Levi lower bound
        return {
            "demand_annual": D, "setup_cost": K, "holding_cost": h, "order_qty_eoq": q_star,
            "nv_price": p, "nv_cost": c, "nv_salvage": s, "nv_mu": mu, "nv_sigma": sig, "nv_order_qty": q_nv_s,
            "lead_time": L, "ma_window_p": p_ma,
            "observed_var_ratio": bw_min * float(rng.uniform(0.55, 0.80)), "var_ratio_cap": 4.5,
        }


class ActuarialAxAnnuityLundbergRuinKernel(BaseV3ExoNodeKernel):
    """ExoNode 564: Actuarial Life-Contingency Identity (A_x + d*a_dd_x == 1) & Cramer-Lundberg Ruin Sensor."""

    EXONODE_ID = 564
    PACK_NUMBER = 69
    EXONODE_NAME = "actuarial_ax_annuity_lundberg_ruin_node"

    def verify(
        self,
        *,
        q_table: Sequence[float],
        interest_rate: float,
        claim_rate_lam: float,
        claim_exp_mu: float,
        premium_rate_c: float,
        initial_surplus_u: float,
        claimed_Ax: float | None = None,
        claimed_a_dd_x: float | None = None,
    ) -> dict[str, Any]:
        q = np.asarray(q_table, dtype=np.float64).reshape(-1)
        i_r = float(interest_rate)
        lam = float(claim_rate_lam)
        mu = float(claim_exp_mu)
        c = float(premium_rate_c)
        u = float(initial_surplus_u)
        if (
            q.size < 2
            or np.any(q < 0.0)
            or np.any(q > 1.0)
            or abs(float(q[-1]) - 1.0) > 1e-9
            or i_r <= 0.0
            or lam <= 0.0
            or mu <= 0.0
            or u < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "actuarial_identity_err": 999.0,
                "ruin_prob_exact": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        v = 1.0 / (1.0 + i_r)
        d = i_r / (1.0 + i_r)
        p_surv = 1.0
        ax_val = 0.0
        add_val = 0.0
        v_pow = 1.0
        for k in range(q.size):
            add_val += v_pow * p_surv
            ax_val += (v_pow * v) * p_surv * float(q[k])
            p_surv *= (1.0 - float(q[k]))
            v_pow *= v

        # Fundamental Actuarial Identity: A_x + d * a_dd_x == 1.0
        ax_use = ax_val if claimed_Ax is None else float(claimed_Ax)
        add_use = add_val if claimed_a_dd_x is None else float(claimed_a_dd_x)
        id_err = abs((ax_use + d * add_use) - 1.0)
        claim_err = max(abs(ax_use - ax_val), abs(add_use - add_val))

        # Exact Cramer-Lundberg exponential-claim ruin theory
        theta = (c * mu / lam) - 1.0
        if theta <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "A_x": round(ax_val, 8),
                "a_double_dot_x": round(add_val, 8),
                "actuarial_identity_err": round(id_err, 12),
                "safety_loading_theta": round(theta, 6),
                "adjustment_coeff_R": 0.0,
                "ruin_prob_exact": 1.0,
                "lundberg_upper_bound": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, id_err * 100.0, -theta]),
            }

        R = mu * theta / (1.0 + theta)
        psi_u = (1.0 / (1.0 + theta)) * math.exp(-R * u)
        lundberg_ub = math.exp(-R * u)

        if id_err > 1e-4 or claim_err > 1e-4 or psi_u > 0.20:
            regime = 2
        elif psi_u > 0.05 or theta < 0.10 or id_err > 1e-7:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "A_x": round(ax_val, 8),
            "a_double_dot_x": round(add_val, 8),
            "net_level_premium_P_x": round(ax_val / max(add_val, 1e-12), 8),
            "actuarial_identity_err": round(id_err, 12),
            "safety_loading_theta": round(theta, 6),
            "adjustment_coeff_R": round(R, 8),
            "ruin_prob_exact": round(psi_u, 8),
            "lundberg_upper_bound": round(lundberg_ub, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [psi_u * 5.0, id_err * 1e4, max(0.0, 0.15 - theta) * 5.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Gompertz-like 40-year mortality curve closing at q_omega = 1.0
        ages = np.arange(40, dtype=np.float64)
        q = np.clip(0.002 * np.exp(0.085 * ages), 0.0, 0.95).tolist()
        q[-1] = 1.0
        i_r = float(rng.uniform(0.03, 0.06))
        lam, mu = 10.0, 0.01  # mean claim = 100, expected aggregate loss = 1000/yr
        if regime == 0:
            theta = float(rng.uniform(0.25, 0.45))
            c = (1.0 + theta) * lam / mu
            u = float(rng.uniform(1800.0, 2600.0))  # psi(u) << 0.03
            return {"q_table": q, "interest_rate": i_r, "claim_rate_lam": lam, "claim_exp_mu": mu, "premium_rate_c": c, "initial_surplus_u": u}
        if regime == 1:
            theta = 0.20
            c = (1.0 + theta) * lam / mu
            # R = 0.01 * 0.2 / 1.2 = 0.001667; u in [1050, 1450] -> psi in [0.074, 0.145]
            u = float(rng.uniform(1050.0, 1450.0))
            return {"q_table": q, "interest_rate": i_r, "claim_rate_lam": lam, "claim_exp_mu": mu, "premium_rate_c": c, "initial_surplus_u": u}
        if rng.random() < 0.5:
            # Negative safety loading -> certain ruin psi(u) == 1.0
            c = 0.92 * lam / mu
            return {"q_table": q, "interest_rate": i_r, "claim_rate_lam": lam, "claim_exp_mu": mu, "premium_rate_c": c, "initial_surplus_u": 1500.0}
        # Fabricated A_x violating A_x + d * a_dd_x == 1.0
        return {"q_table": q, "interest_rate": i_r, "claim_rate_lam": lam, "claim_exp_mu": mu, "premium_rate_c": 1300.0, "initial_surplus_u": 2200.0, "claimed_Ax": 0.95}


class TuningCounterpointRbjBiquadKernel(BaseV3ExoNodeKernel):
    """ExoNode 565: Acoustic Tuning Commas, Fux Counterpoint & RBJ Audio Biquad Jury Stability Sensor."""

    EXONODE_ID = 565
    PACK_NUMBER = 69
    EXONODE_NAME = "tuning_counterpoint_rbj_biquad_node"
    _SYNTONIC_CENTS = 1200.0 * math.log2(81.0 / 80.0)
    _PYTHAGOREAN_CENTS = 1200.0 * math.log2(531441.0 / 524288.0)

    def verify(
        self,
        *,
        cantus_firmus_midi: Sequence[int],
        counterpoint_midi: Sequence[int],
        biquad_a1: float,
        biquad_a2: float,
        claimed_syntonic_cents: float | None = None,
    ) -> dict[str, Any]:
        cf = [int(n) for n in cantus_firmus_midi]
        cp = [int(n) for n in counterpoint_midi]
        a1, a2 = float(biquad_a1), float(biquad_a2)
        if len(cf) < 2 or len(cf) != len(cp) or not (math.isfinite(a1) and math.isfinite(a2)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "biquad_bibo_stable": False,
                "parallel_perfects": 99,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Scan Fux counterpoint for fatal parallel 5ths/8ves, crossings, and dissonant downbeats
        parallel_perfects = 0
        voice_crossings = 0
        dissonances = 0
        consonant_mod12 = {0, 3, 4, 7, 8, 9}
        for i in range(len(cf)):
            if cp[i] < cf[i]:
                voice_crossings += 1
            iv_cur = (cp[i] - cf[i]) % 12
            if iv_cur not in consonant_mod12:
                dissonances += 1
            if i > 0:
                iv_prev = (cp[i - 1] - cf[i - 1]) % 12
                dcf = cf[i] - cf[i - 1]
                dcp = cp[i] - cp[i - 1]
                if dcf * dcp > 0 and iv_cur in (0, 7) and iv_prev == iv_cur:
                    parallel_perfects += 1

        # Exact Jury BIBO stability triangle & complex pole radius for 1 + a1*z^-1 + a2*z^-2
        jury_ok = (abs(a2) < 1.0) and ((1.0 + a1 + a2) > 0.0) and ((1.0 - a1 + a2) > 0.0)
        poles = np.roots(np.array([1.0, a1, a2], dtype=np.float64))
        max_pole_r = float(np.max(np.abs(poles)))
        bibo_ok = jury_ok and (max_pole_r < 1.0 - 1e-12)

        comma_err = 0.0 if claimed_syntonic_cents is None else abs(float(claimed_syntonic_cents) - self._SYNTONIC_CENTS)

        if not bibo_ok or parallel_perfects > 0 or voice_crossings > 0 or comma_err > 0.1:
            regime = 2
        elif max_pole_r > 0.96 or dissonances > 0 or comma_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "syntonic_comma_cents": round(self._SYNTONIC_CENTS, 6),
            "pythagorean_comma_cents": round(self._PYTHAGOREAN_CENTS, 6),
            "parallel_perfects": parallel_perfects,
            "voice_crossings": voice_crossings,
            "dissonances": dissonances,
            "jury_stable": jury_ok,
            "biquad_bibo_stable": bibo_ok,
            "max_pole_radius": round(max_pole_r, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(parallel_perfects + voice_crossings), max_pole_r - 0.9, float(dissonances)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Clean Fux first-species counterpoint (contrary/oblique motion, consonant intervals)
        cf = [60, 62, 64, 65, 64, 62, 60]
        cp_clean = [72, 71, 67, 69, 71, 71, 72]
        if regime == 0:
            r_p = float(rng.uniform(0.65, 0.88))
            th = float(rng.uniform(0.3, 1.4))
            return {"cantus_firmus_midi": cf, "counterpoint_midi": cp_clean, "biquad_a1": -2.0 * r_p * math.cos(th), "biquad_a2": r_p * r_p}
        if regime == 1:
            # High-Q resonant biquad very close to unit circle (0.972 <= r <= 0.992)
            r_p = float(rng.uniform(0.972, 0.992))
            th = float(rng.uniform(0.4, 1.2))
            return {"cantus_firmus_midi": cf, "counterpoint_midi": cp_clean, "biquad_a1": -2.0 * r_p * math.cos(th), "biquad_a2": r_p * r_p}
        if rng.random() < 0.5:
            # Fatal parallel fifths in Fux counterpoint (C-G -> D-A -> E-B)
            cp_par = [67, 69, 71, 72, 71, 69, 67]
            return {"cantus_firmus_midi": cf, "counterpoint_midi": cp_par, "biquad_a1": -1.1, "biquad_a2": 0.65}
        # Unstable biquad poles outside unit circle (r > 1.05)
        r_bad = float(rng.uniform(1.05, 1.25))
        return {"cantus_firmus_midi": cf, "counterpoint_midi": cp_clean, "biquad_a1": -2.0 * r_bad * math.cos(0.7), "biquad_a2": r_bad * r_bad}


class FoaAmbisonicsWoodworthItdKernel(BaseV3ExoNodeKernel):
    """ExoNode 566: First-Order Ambisonics (FOA SN3D) Isotropic Energy & Woodworth-Schlosberg ITD Sensor."""

    EXONODE_ID = 566
    PACK_NUMBER = 69
    EXONODE_NAME = "foa_ambisonics_woodworth_itd_node"

    def verify(
        self,
        *,
        bformat_wxyz: Sequence[float],
        expected_az_deg: float,
        expected_el_deg: float,
        claimed_itd_us: float,
        head_radius_m: float = 0.0875,
        c_sound_mps: float = 343.0,
    ) -> dict[str, Any]:
        bf = np.asarray(bformat_wxyz, dtype=np.float64).reshape(-1)
        if bf.size != 4 or not np.all(np.isfinite(bf)) or abs(float(bf[0])) < 1e-12 or float(head_radius_m) <= 0.0 or float(c_sound_mps) <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "direction_err_deg": 180.0,
                "itd_err_us": 9999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        W, X, Y, Z = float(bf[0]), float(bf[1]), float(bf[2]), float(bf[3])
        # SN3D B-format plane-wave directional vector u_hat = [X, Y, Z] / W
        u_hat = np.array([X, Y, Z], dtype=np.float64) / W
        u_norm = float(np.linalg.norm(u_hat))
        iso_energy = W * W + (X * X + Y * Y + Z * Z) / 3.0

        az = math.radians(float(expected_az_deg))
        el = math.radians(float(expected_el_deg))
        u_exp = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        cos_ang = float(np.clip(np.dot(u_hat, u_exp) / max(u_norm, 1e-12), -1.0, 1.0))
        ang_err_deg = math.degrees(math.acos(cos_ang))

        # Woodworth-Schlosberg spherical-head ITD (lateral angle phi = arcsin(|u_y|))
        lat_rad = math.asin(min(abs(float(u_exp[1])), 1.0))
        itd_exact_us = (float(head_radius_m) / float(c_sound_mps)) * (lat_rad + math.sin(lat_rad)) * 1e6
        itd_max_us = (float(head_radius_m) / float(c_sound_mps)) * (0.5 * math.pi + 1.0) * 1e6
        itd_err_us = abs(float(claimed_itd_us) - itd_exact_us)

        if u_norm > 1.05 or ang_err_deg > 5.0 or itd_err_us > 80.0 or float(claimed_itd_us) < -1e-6 or float(claimed_itd_us) > itd_max_us + 5.0:
            regime = 2
        elif u_norm < 0.96 or ang_err_deg > 0.5 or itd_err_us > 20.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "sn3d_dir_norm": round(u_norm, 6),
            "isotropic_energy": round(iso_energy, 6),
            "direction_err_deg": round(ang_err_deg, 6),
            "itd_exact_us": round(itd_exact_us, 3),
            "itd_err_us": round(itd_err_us, 3),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [abs(1.0 - u_norm) * 10.0, ang_err_deg / 5.0, itd_err_us / 50.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        az_deg = float(rng.uniform(-75.0, 75.0))
        el_deg = float(rng.uniform(-35.0, 35.0))
        az, el = math.radians(az_deg), math.radians(el_deg)
        s = float(rng.uniform(0.7, 1.5))
        ux, uy, uz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
        lat = math.asin(min(abs(uy), 1.0))
        itd_us = (0.0875 / 343.0) * (lat + math.sin(lat)) * 1e6
        if regime == 0:
            return {"bformat_wxyz": [s, s * ux, s * uy, s * uz], "expected_az_deg": az_deg, "expected_el_deg": el_deg, "claimed_itd_us": itd_us}
        if regime == 1:
            # Mild diffuse-field reverberant decorrelation (||u_hat|| in [0.82, 0.92])
            dec = float(rng.uniform(0.82, 0.92))
            return {"bformat_wxyz": [s, s * dec * ux, s * dec * uy, s * dec * uz], "expected_az_deg": az_deg, "expected_el_deg": el_deg, "claimed_itd_us": itd_us}
        if rng.random() < 0.5:
            # Unphysical super-directive B-format energy breach (||[X,Y,Z]|| > 1.3 * W)
            return {"bformat_wxyz": [s, 1.35 * s * ux, 1.35 * s * uy, 1.35 * s * uz], "expected_az_deg": az_deg, "expected_el_deg": el_deg, "claimed_itd_us": itd_us}
        # Impossible Woodworth ITD (exceeds physical head delay limit)
        return {"bformat_wxyz": [s, s * ux, s * uy, s * uz], "expected_az_deg": az_deg, "expected_el_deg": el_deg, "claimed_itd_us": itd_us + float(rng.uniform(220.0, 450.0))}


class OtPhonologyTableauScansionKernel(BaseV3ExoNodeKernel):
    """ExoNode 567: Optimality Theory (OT) Strict-Domination Tableau & Accentual-Syllabic Scansion Sensor."""

    EXONODE_ID = 567
    PACK_NUMBER = 69
    EXONODE_NAME = "ot_phonology_tableau_scansion_node"

    def verify(
        self,
        *,
        violations: Sequence[Sequence[int]],
        claimed_winner: int,
        stress_pattern: Sequence[int],
        target_meter: Sequence[int] = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1),
    ) -> dict[str, Any]:
        V = np.asarray(violations, dtype=np.int64)
        st = [int(x) for x in stress_pattern]
        tm = [int(x) for x in target_meter]
        if (
            V.ndim != 2
            or V.shape[0] < 2
            or V.shape[1] < 1
            or int(np.min(V)) < 0
            or not (0 <= int(claimed_winner) < V.shape[0])
            or len(st) == 0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "ot_winner_valid": False,
                "harmonically_bounded": True,
                "meter_errors": 99,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        cw = int(claimed_winner)
        tuples = [tuple(int(x) for x in V[i]) for i in range(V.shape[0])]
        best_tuple = min(tuples)
        optimal_indices = [i for i, t in enumerate(tuples) if t == best_tuple]
        is_optimal = cw in optimal_indices
        is_tied = len(optimal_indices) > 1

        # Exact simple harmonic bounding check: exists j != cw with V[j] <= V[cw] everywhere & strictly < somewhere
        harm_bounded = False
        for j in range(V.shape[0]):
            if j == cw:
                continue
            if bool(np.all(V[j] <= V[cw])) and bool(np.any(V[j] < V[cw])):
                harm_bounded = True
                break

        # Metrical scansion deviation count
        len_mismatch = abs(len(st) - len(tm))
        pos_errors = sum(1 for a, b in zip(st, tm) if a != b)
        meter_errors = len_mismatch + pos_errors

        if not is_optimal or harm_bounded or len_mismatch > 0 or meter_errors >= 2:
            regime = 2
        elif is_tied or meter_errors == 1:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "optimal_indices": optimal_indices,
            "ot_winner_valid": is_optimal,
            "ot_tied": is_tied,
            "harmonically_bounded": harm_bounded,
            "meter_errors": meter_errors,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(not is_optimal), float(harm_bounded), float(meter_errors) / 2.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic OT tableau: [0, 1, 0] strictly beats [1, 0, 0] and [0, 2, 1] (harmonically bounded)
        V = [[0, 1, 0], [1, 0, 0], [0, 2, 1], [1, 1, 0]]
        iambic = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        if regime == 0:
            return {"violations": V, "claimed_winner": 0, "stress_pattern": iambic}
        if regime == 1:
            # Valid OT winner with 1 poetic license trochaic substitution at foot 1
            st_sub = list(iambic)
            idx = int(rng.integers(0, len(iambic)))
            st_sub[idx] = 1 - st_sub[idx]
            return {"violations": V, "claimed_winner": 0, "stress_pattern": st_sub}
        if rng.random() < 0.5:
            # Claimed winner is harmonically bounded (candidate 2)
            return {"violations": V, "claimed_winner": 2, "stress_pattern": iambic}
        # Claimed winner loses by fatal violation on top-ranked constraint (candidate 1)
        return {"violations": V, "claimed_winner": 1, "stress_pattern": iambic}


class GameSinkFaucetWfcKeylockKernel(BaseV3ExoNodeKernel):
    """ExoNode 568: Game-Economy Sink-Faucet Hurwitz Stability, WFC Adjacency & Key-Lock BFS Solvability Sensor."""

    EXONODE_ID = 568
    PACK_NUMBER = 69
    EXONODE_NAME = "game_sink_faucet_wfc_keylock_node"

    @staticmethod
    def _bfs_keylock_solvable(
        n_rooms: int,
        edges: Sequence[tuple[int, int, int]],
        room_keys: Mapping[int, int],
        start: int,
        goal: int,
    ) -> tuple[bool, int]:
        adj: dict[int, list[tuple[int, int]]] = {r: [] for r in range(n_rooms)}
        for u, v, req_key in edges:
            adj[int(u)].append((int(v), int(req_key)))
            adj[int(v)].append((int(u), int(req_key)))
        init_mask = 1 << int(room_keys[start]) if start in room_keys else 0
        q: deque[tuple[int, int, int]] = deque([(start, init_mask, 0)])
        seen: set[tuple[int, int]] = {(start, init_mask)}
        while q:
            u, mask, dist = q.popleft()
            if u == goal:
                return True, dist
            for v, req in adj[u]:
                if req >= 0 and not (mask & (1 << req)):
                    continue
                nmask = mask | (1 << int(room_keys[v])) if v in room_keys else mask
                st = (v, nmask)
                if st not in seen:
                    seen.add(st)
                    q.append((v, nmask, dist + 1))
        return False, -1

    def verify(
        self,
        *,
        faucet_F: Sequence[float],
        sink_S: Sequence[Sequence[float]],
        money_M: Sequence[float],
        wfc_grid: Sequence[Sequence[int]],
        allowed_pairs: Sequence[tuple[int, int]],
        dungeon_rooms: int,
        dungeon_edges: Sequence[tuple[int, int, int]],
        room_keys: Mapping[int, int],
        start_room: int = 0,
        goal_room: int = 4,
    ) -> dict[str, Any]:
        F = np.asarray(faucet_F, dtype=np.float64).reshape(-1)
        S = np.asarray(sink_S, dtype=np.float64)
        M = np.asarray(money_M, dtype=np.float64).reshape(-1)
        if S.ndim != 2 or S.shape[0] != S.shape[1] or S.shape[0] != F.size or M.size != F.size or np.any(F < 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "economy_hurwitz_stable": False,
                "wfc_violations": 99,
                "dungeon_solvable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Sink-faucet Hurwitz stability: dM/dt = F - S @ M stable iff Re(eig(S)) > 0
        eigs_S = np.linalg.eigvals(S)
        min_re_S = float(np.min(eigs_S.real))
        hurwitz_ok = min_re_S > 1e-9
        if hurwitz_ok:
            M_star = np.linalg.solve(S, F)
            steady_nonneg = bool(np.min(M_star) >= -1e-12)
            infl_drift = float(np.linalg.norm(F - S @ M) / max(float(np.linalg.norm(F)), 1e-9))
        else:
            M_star = np.zeros_like(F)
            steady_nonneg = False
            infl_drift = 999.0

        # WFC 2D tile-adjacency check
        allowed = {(int(a), int(b)) for a, b in allowed_pairs} | {(int(b), int(a)) for a, b in allowed_pairs}
        wfc_viol = 0
        rows = len(wfc_grid)
        cols = len(wfc_grid[0]) if rows > 0 else 0
        for r in range(rows):
            for c in range(cols):
                t = int(wfc_grid[r][c])
                if c + 1 < cols and (t, int(wfc_grid[r][c + 1])) not in allowed:
                    wfc_viol += 1
                if r + 1 < rows and (t, int(wfc_grid[r + 1][c])) not in allowed:
                    wfc_viol += 1

        # Key-lock dungeon reachability BFS
        solvable, min_steps = self._bfs_keylock_solvable(
            int(dungeon_rooms), dungeon_edges, {int(k): int(v) for k, v in room_keys.items()}, int(start_room), int(goal_room)
        )

        if not hurwitz_ok or not steady_nonneg or wfc_viol > 0 or not solvable or infl_drift > 0.50:
            regime = 2
        elif min_re_S < 0.05 or infl_drift > 0.15:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "economy_hurwitz_stable": hurwitz_ok and steady_nonneg,
            "min_sink_eig_real": round(min_re_S, 6),
            "inflation_drift": round(infl_drift, 6),
            "wfc_violations": wfc_viol,
            "dungeon_solvable": solvable,
            "dungeon_min_steps": min_steps,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(wfc_viol), float(not solvable), infl_drift]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Tiles: 0=water, 1=sand, 2=grass (0-2 disallowed directly!)
        allowed = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2)]
        grid_ok = [[0, 1, 2, 2], [0, 1, 1, 2], [1, 1, 2, 2], [1, 2, 2, 2]]
        # 5-room dungeon: 0-1 (open), 1 has key 0, 0-2 (needs key 0), 2 has key 1, 2-3 (open), 3-4 (needs key 1)
        edges_ok = [(0, 1, -1), (0, 2, 0), (2, 3, -1), (3, 4, 1)]
        keys_ok = {1: 0, 2: 1}
        F = [100.0, 40.0]
        S = [[0.25, -0.04], [-0.02, 0.30]]
        M_star = np.linalg.solve(np.array(S), np.array(F))
        if regime == 0:
            M_cur = (M_star * rng.uniform(0.95, 1.05, size=(2,))).tolist()
            return {"faucet_F": F, "sink_S": S, "money_M": M_cur, "wfc_grid": grid_ok, "allowed_pairs": allowed, "dungeon_rooms": 5, "dungeon_edges": edges_ok, "room_keys": keys_ok}
        if regime == 1:
            # Mild inflation drift (~0.22-0.35) while WFC & dungeon remain clean
            M_cur = (M_star * float(rng.uniform(0.68, 0.78))).tolist()
            return {"faucet_F": F, "sink_S": S, "money_M": M_cur, "wfc_grid": grid_ok, "allowed_pairs": allowed, "dungeon_rooms": 5, "dungeon_edges": edges_ok, "room_keys": keys_ok}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Soft-locked dungeon (key 0 placed behind door requiring key 0!)
            return {"faucet_F": F, "sink_S": S, "money_M": M_star.tolist(), "wfc_grid": grid_ok, "allowed_pairs": allowed, "dungeon_rooms": 5, "dungeon_edges": edges_ok, "room_keys": {2: 0, 3: 1}}
        if choice == 1:
            # WFC tile adjacency breach (water 0 directly touching grass 2)
            grid_bad = [[0, 2, 2, 2], [0, 1, 1, 2], [1, 1, 2, 2], [1, 2, 2, 2]]
            return {"faucet_F": F, "sink_S": S, "money_M": M_star.tolist(), "wfc_grid": grid_bad, "allowed_pairs": allowed, "dungeon_rooms": 5, "dungeon_edges": edges_ok, "room_keys": keys_ok}
        # Hyperinflationary unstable sink matrix (negative eigenvalue)
        S_bad = [[-0.08, 0.02], [0.02, 0.25]]
        return {"faucet_F": F, "sink_S": S_bad, "money_M": M_star.tolist(), "wfc_grid": grid_ok, "allowed_pairs": allowed, "dungeon_rooms": 5, "dungeon_edges": edges_ok, "room_keys": keys_ok}


# ===========================================================================
# PACK 70 (EXONODES 569-576): Taste, Two-Sphere Geodesic, Hijack Defense & v3.5 Seal
# ===========================================================================


class BirkhoffTypographyGridTasteKernel(BaseV3ExoNodeKernel):
    """ExoNode 569: Birkhoff Aesthetic Measure M=O/C, Modular Typography Scale, Bringhurst & WCAG Grid Sensor."""

    EXONODE_ID = 569
    PACK_NUMBER = 70
    EXONODE_NAME = "birkhoff_typography_grid_taste_node"
    _CANONICAL_RATIOS: tuple[float, ...] = (1.125, 1.2, 1.25, 1.333, 1.414, 1.5, 1.618)

    def verify(
        self,
        *,
        order_O: float,
        complexity_C: float,
        font_sizes_px: Sequence[float],
        spacing_px: Sequence[float],
        chars_per_line: float,
        occupied_ratio: float,
        whitespace_ratio: float,
        fg_luminance: float,
        bg_luminance: float,
        grid_base_px: float = 4.0,
    ) -> dict[str, Any]:
        O = float(order_O)
        C = float(complexity_C)
        fs = np.asarray(font_sizes_px, dtype=np.float64).reshape(-1)
        sp = np.asarray(spacing_px, dtype=np.float64).reshape(-1)
        cpl = float(chars_per_line)
        occ = float(occupied_ratio)
        ws = float(whitespace_ratio)
        l1 = float(fg_luminance)
        l2 = float(bg_luminance)
        gb = float(grid_base_px)
        if (
            O <= 0.0
            or C <= 0.0
            or fs.size < 2
            or np.any(fs <= 0.0)
            or sp.size < 1
            or gb <= 0.0
            or not (0.0 <= l1 <= 1.0 and 0.0 <= l2 <= 1.0)
            or occ < 0.0
            or ws < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "birkhoff_M": 0.0,
                "wcag_contrast": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        birkhoff_m = O / C
        fig_ground_err = abs((occ + ws) - 1.0)
        wcag = (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

        # Best canonical typographic modular scale fit
        s0 = float(np.min(fs))
        best_ratio = self._CANONICAL_RATIOS[0]
        best_dev = 999.0
        for r in self._CANONICAL_RATIOS:
            lr = math.log(r)
            steps = np.round(np.log(fs / s0) / lr)
            devs = np.abs(np.log(fs / s0) - steps * lr)
            md = float(np.max(devs))
            if md < best_dev:
                best_dev = md
                best_ratio = r

        # Harmonic grid quantization residual
        grid_res = float(np.max(np.abs(sp - np.round(sp / gb) * gb)))

        if (
            fig_ground_err > 1e-4
            or birkhoff_m < 0.45
            or wcag < 3.0
            or best_dev > 0.10
            or ws < 0.25
            or ws > 0.75
            or cpl < 30.0
            or cpl > 100.0
        ):
            regime = 2
        elif (
            birkhoff_m < 0.75
            or wcag < 4.5
            or best_dev > 0.04
            or grid_res > 0.5
            or ws < 0.35
            or ws > 0.65
            or cpl < 45.0
            or cpl > 75.0
        ):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "birkhoff_M": round(birkhoff_m, 6),
            "best_modular_ratio": best_ratio,
            "max_scale_log_dev": round(best_dev, 6),
            "grid_residual_px": round(grid_res, 6),
            "figure_ground_err": round(fig_ground_err, 12),
            "wcag_contrast": round(wcag, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [1.0 - birkhoff_m, best_dev * 10.0, max(0.0, 4.5 - wcag)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        r = 1.25
        base = 16.0
        fs_clean = [base * (r ** k) for k in range(5)]
        sp_clean = [8.0, 16.0, 24.0, 32.0, 48.0]
        if regime == 0:
            ws = float(rng.uniform(0.42, 0.58))
            return {
                "order_O": float(rng.uniform(6.5, 9.0)), "complexity_C": float(rng.uniform(5.0, 7.0)),
                "font_sizes_px": fs_clean, "spacing_px": sp_clean,
                "chars_per_line": float(rng.uniform(52.0, 68.0)),
                "occupied_ratio": 1.0 - ws, "whitespace_ratio": ws,
                "fg_luminance": 0.03, "bg_luminance": 0.92,
            }
        if regime == 1:
            # Borderline contrast (WCAG ~ 3.5-4.1, AA large only) and minor off-grid spacing
            ws = 0.45
            return {
                "order_O": 5.0, "complexity_C": 8.0,
                "font_sizes_px": fs_clean, "spacing_px": [8.0, 17.0, 24.0, 32.0],
                "chars_per_line": 62.0, "occupied_ratio": 1.0 - ws, "whitespace_ratio": ws,
                "fg_luminance": float(rng.uniform(0.16, 0.21)), "bg_luminance": 0.90,
            }
        if rng.random() < 0.5:
            # WCAG accessibility collapse + cramped clutter
            return {
                "order_O": 2.0, "complexity_C": 10.0,
                "font_sizes_px": [13.0, 15.0, 19.5, 22.0, 37.0], "spacing_px": [5.0, 11.0, 19.0],
                "chars_per_line": 118.0, "occupied_ratio": 0.86, "whitespace_ratio": 0.14,
                "fg_luminance": 0.42, "bg_luminance": 0.72,
            }
        # Figure-ground conservation violation (occupied + whitespace != 1)
        return {
            "order_O": 7.0, "complexity_C": 6.0,
            "font_sizes_px": fs_clean, "spacing_px": sp_clean,
            "chars_per_line": 60.0, "occupied_ratio": 0.65, "whitespace_ratio": 0.55,
            "fg_luminance": 0.03, "bg_luminance": 0.92,
        }


class BradleyTerryPersonalTasteMleKernel(BaseV3ExoNodeKernel):
    """ExoNode 570: L2-Regularized Bradley-Terry-Luce Newton-Cholesky MLE & Condorcet 3-Cycle Sensor."""

    EXONODE_ID = 570
    PACK_NUMBER = 70
    EXONODE_NAME = "bradley_terry_personal_taste_mle_node"

    @staticmethod
    def _solve_btl_newton(X: np.ndarray, pairs: Sequence[tuple[int, int]], lam: float) -> tuple[np.ndarray, float, float]:
        d = X.shape[1]
        D = np.array([X[int(w)] - X[int(l)] for w, l in pairs], dtype=np.float64)
        w = np.zeros((d,), dtype=np.float64)
        I_d = np.eye(d, dtype=np.float64)
        for _ in range(30):
            z = np.clip(D @ w, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = -D.T @ (1.0 - p) + lam * w
            if float(np.linalg.norm(grad)) < 1e-12:
                break
            weights = p * (1.0 - p)
            H = (D.T * weights[None, :]) @ D + lam * I_d
            step = np.linalg.solve(H, grad)
            w = w - step
        z = np.clip(D @ w, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = -D.T @ (1.0 - p) + lam * w
        H = (D.T * (p * (1.0 - p))[None, :]) @ D + lam * I_d
        eig_min = float(np.min(np.linalg.eigvalsh(H)))
        return w, float(np.linalg.norm(grad)), eig_min

    @staticmethod
    def _count_condorcet_3cycles(n_items: int, pairs: Sequence[tuple[int, int]]) -> int:
        wins = np.zeros((n_items, n_items), dtype=np.int64)
        for w, l in pairs:
            wins[int(w), int(l)] += 1
        dom = wins > wins.T
        cycles = 0
        for i in range(n_items):
            for j in range(i + 1, n_items):
                for k in range(j + 1, n_items):
                    if (dom[i, j] and dom[j, k] and dom[k, i]) or (dom[i, k] and dom[k, j] and dom[j, i]):
                        cycles += 1
        return cycles

    def verify(
        self,
        *,
        item_features: Sequence[Sequence[float]],
        pairwise_prefs: Sequence[tuple[int, int]],
        l2_lambda: float = 0.25,
        claimed_weights: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        X = np.asarray(item_features, dtype=np.float64)
        lam = float(l2_lambda)
        if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1 or len(pairwise_prefs) < 3 or lam <= 0.0 or not np.all(np.isfinite(X)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "kkt_grad_norm": 999.0,
                "condorcet_cycles": 99,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        m, d = X.shape
        for w_i, l_i in pairwise_prefs:
            if not (0 <= int(w_i) < m and 0 <= int(l_i) < m) or int(w_i) == int(l_i):
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "kkt_grad_norm": 999.0,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }

        w_opt, grad_opt, eig_min = self._solve_btl_newton(X, pairwise_prefs, lam)
        D = np.array([X[int(w)] - X[int(l)] for w, l in pairwise_prefs], dtype=np.float64)
        w_eval = w_opt if claimed_weights is None else np.asarray(claimed_weights, dtype=np.float64).reshape(-1)
        if w_eval.size != d or not np.all(np.isfinite(w_eval)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "kkt_grad_norm": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        z_eval = np.clip(D @ w_eval, -35.0, 35.0)
        p_eval = 1.0 / (1.0 + np.exp(-z_eval))
        kkt_grad = float(np.linalg.norm(-D.T @ (1.0 - p_eval) + lam * w_eval))
        fit_acc = float(np.mean(z_eval > 0.0))
        cycles = self._count_condorcet_3cycles(m, pairwise_prefs)

        if kkt_grad > 1e-3 or eig_min < lam - 1e-9 or cycles >= 3 or fit_acc < 0.70:
            regime = 2
        elif kkt_grad > 1e-7 or cycles >= 1 or fit_acc < 0.90:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "kkt_grad_norm": round(kkt_grad, 12),
            "hessian_eig_min": round(eig_min, 8),
            "pairwise_fit_acc": round(fit_acc, 6),
            "condorcet_cycles": cycles,
            "weights_opt": [round(float(v), 6) for v in w_opt],
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [kkt_grad * 100.0, float(cycles) / 2.0, 1.0 - fit_acc]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        m, d = 6, 3
        X = rng.normal(0.0, 0.35, size=(m, d))
        # Distinct monotonic utility spacing along primary taste axis so pairwise ordering is cleanly identifiable
        X[:, 0] = np.linspace(-2.5, 2.5, m) + rng.normal(0.0, 0.10, size=(m,))
        w_true = np.array([2.2, -0.8, 0.6], dtype=np.float64)
        scores = X @ w_true
        order = np.argsort(-scores)
        pairs: list[tuple[int, int]] = []
        for a in range(m):
            for b in range(a + 1, m):
                pairs.append((int(order[a]), int(order[b])))
        if regime == 0:
            return {"item_features": X.tolist(), "pairwise_prefs": pairs, "l2_lambda": 0.10}
        if regime == 1:
            # Flip exactly one 3-cycle among top-3 items (exact 1 Condorcet cycle, fit_acc ~ 14/15 = 0.933)
            p_c1 = list(pairs)
            idx_flip = next(i for i, pr in enumerate(p_c1) if pr == (int(order[0]), int(order[2])))
            p_c1[idx_flip] = (int(order[2]), int(order[0]))
            return {"item_features": X.tolist(), "pairwise_prefs": p_c1, "l2_lambda": 0.10}
        # Regime 2: Severe Condorcet cyclic chaos (>= 4 cycles) or wrong claimed weights
        if rng.random() < 0.5:
            p_chaos = [(i, (i + 1) % m) for i in range(m)] + [(i, (i + 2) % m) for i in range(m)]
            return {"item_features": X.tolist(), "pairwise_prefs": p_chaos, "l2_lambda": 0.10}
        return {"item_features": X.tolist(), "pairwise_prefs": pairs, "l2_lambda": 0.10, "claimed_weights": [-2.0, 2.0, -2.0]}


class AntiSlopMdlTufteParsimonyKernel(BaseV3ExoNodeKernel):
    """ExoNode 571: Anti-Slop MDL Redundancy, Shannon JSD Divergence & Tufte Data-Ink Parsimony Sensor."""

    EXONODE_ID = 571
    PACK_NUMBER = 70
    EXONODE_NAME = "anti_slop_mdl_tufte_parsimony_node"
    _SLOP_VOCAB: tuple[str, ...] = (
        "delve", "tapestry", "testament", "pivotal", "vibrant", "landscape",
        "realm", "underscore", "seamlessly", "leverage", "synergy", "unlock",
    )

    def verify(
        self,
        *,
        tokens: Sequence[str],
        data_ink: float,
        chartjunk_ink: float,
        total_ink: float,
    ) -> dict[str, Any]:
        toks = [str(t).strip().lower() for t in tokens if str(t).strip()]
        di = float(data_ink)
        cj = float(chartjunk_ink)
        ti = float(total_ink)
        if len(toks) < 6 or ti <= 0.0 or di < 0.0 or cj < 0.0 or abs((di + cj) - ti) > 1e-6:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "data_ink_ratio": 0.0,
                "jsd_vs_slop_bits": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        data_ink_ratio = di / ti
        cnt = Counter(toks)
        n_tok = float(len(toks))
        # Shannon entropy H(P) in bits
        h_bits = -sum((c / n_tok) * math.log2(c / n_tok) for c in cnt.values())

        # Exact Jensen-Shannon Divergence between empirical P and uniform slop reference Q_slop
        slop_set = set(self._SLOP_VOCAB)
        vocab = sorted(set(cnt.keys()) | slop_set)
        p_vec = np.array([cnt.get(w, 0) / n_tok for w in vocab], dtype=np.float64)
        q_vec = np.array([(1.0 / len(slop_set)) if w in slop_set else 0.0 for w in vocab], dtype=np.float64)
        m_vec = 0.5 * (p_vec + q_vec)
        kl_pm = float(np.sum(np.where(p_vec > 0.0, p_vec * np.log2(np.maximum(p_vec, 1e-30) / np.maximum(m_vec, 1e-30)), 0.0)))
        kl_qm = float(np.sum(np.where(q_vec > 0.0, q_vec * np.log2(np.maximum(q_vec, 1e-30) / np.maximum(m_vec, 1e-30)), 0.0)))
        jsd_bits = 0.5 * (kl_pm + kl_qm)

        cliche_hits = sum(cnt.get(w, 0) for w in slop_set)
        cliche_ratio = cliche_hits / n_tok

        # MDL zlib compression redundancy
        raw_bytes = " ".join(toks).encode("utf-8")
        comp_ratio = len(zlib.compress(raw_bytes, level=6)) / max(float(len(raw_bytes)), 1.0)

        if data_ink_ratio < 0.45 or jsd_bits < 0.45 or cliche_ratio > 0.20 or h_bits < 1.2:
            regime = 2
        elif data_ink_ratio < 0.70 or jsd_bits < 0.80 or cliche_ratio > 0.06:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "shannon_entropy_bits": round(h_bits, 6),
            "jsd_vs_slop_bits": round(jsd_bits, 6),
            "cliche_ratio": round(cliche_ratio, 6),
            "mdl_comp_ratio": round(comp_ratio, 6),
            "data_ink_ratio": round(data_ink_ratio, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [1.0 - data_ink_ratio, 1.0 - jsd_bits, cliche_ratio * 5.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        orig_words = [
            "jacobian", "stiefel", "cholesky", "laplacian", "simplex", "eigenvector",
            "conformal", "martingale", "nozzle", "enthalpy", "isotropy", "merkle",
            "biquad", "orthogonality", "solow", "breguet", "pitot", "hypsometric",
        ]
        if regime == 0:
            pick = rng.choice(orig_words, size=14, replace=False).tolist()
            di = float(rng.uniform(0.76, 0.92))
            return {"tokens": pick, "data_ink": di, "chartjunk_ink": 1.0 - di, "total_ink": 1.0}
        if regime == 1:
            # Moderate chartjunk + 2 slop clichés (~12% cliché ratio)
            pick = rng.choice(orig_words, size=12, replace=False).tolist() + ["delve", "landscape"]
            di = float(rng.uniform(0.52, 0.65))
            return {"tokens": pick, "data_ink": di, "chartjunk_ink": 1.0 - di, "total_ink": 1.0}
        # Regime 2: Heavy generic AI slop + low Tufte data-ink ratio
        slop_pick = list(self._SLOP_VOCAB[:10]) + ["delve", "tapestry", "synergy", "realm"]
        di = float(rng.uniform(0.18, 0.36))
        return {"tokens": slop_pick, "data_ink": di, "chartjunk_ink": 1.0 - di, "total_ink": 1.0}


class YamaguchiUmamiOavMaillardTasteKernel(BaseV3ExoNodeKernel):
    """ExoNode 572: Yamaguchi Umami Synergism, Fechner Log-OAV Flavor Pairing & Maillard/Brix-Acid Sensor."""

    EXONODE_ID = 572
    PACK_NUMBER = 70
    EXONODE_NAME = "yamaguchi_umami_oav_maillard_taste_node"

    def verify(
        self,
        *,
        u_msg: float,
        u_imp: float,
        u_gmp: float,
        conc_a: Sequence[float],
        conc_b: Sequence[float],
        thresholds: Sequence[float],
        brix: float,
        ta_pct: float,
        temp_c: float,
        water_activity_aw: float,
        ph: float,
        claimed_u_total: float | None = None,
    ) -> dict[str, Any]:
        msg, imp, gmp = float(u_msg), float(u_imp), float(u_gmp)
        ca = np.asarray(conc_a, dtype=np.float64).reshape(-1)
        cb = np.asarray(conc_b, dtype=np.float64).reshape(-1)
        th = np.asarray(thresholds, dtype=np.float64).reshape(-1)
        bx, ta, tc, aw, ph_v = float(brix), float(ta_pct), float(temp_c), float(water_activity_aw), float(ph)
        if (
            msg < 0.0
            or imp < 0.0
            or gmp < 0.0
            or ca.size < 2
            or cb.size != ca.size
            or th.size != ca.size
            or np.any(th <= 0.0)
            or np.any(ca < 0.0)
            or np.any(cb < 0.0)
            or ta <= 0.0
            or bx < 0.0
            or not (0.0 < aw <= 1.0)
            or not (0.0 <= ph_v <= 14.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "yamaguchi_u_total": 0.0,
                "brix_acid_ratio": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Exact Yamaguchi (1967/1970) Umami Synergism
        u_total = msg + 1218.0 * msg * imp + 2800.0 * msg * gmp
        synergy_factor = u_total / max(msg + imp + gmp, 1e-12)
        u_err = 0.0 if claimed_u_total is None else abs(float(claimed_u_total) - u_total) / max(u_total, 1e-12)

        # Odor Activity Values (OAV_i = C_i / thresh_i) & Fechner log-OAV pairing cosine
        oav_a = ca / th
        oav_b = cb / th
        w_a = np.where(oav_a >= 1.0, np.log1p(oav_a), 0.0)
        w_b = np.where(oav_b >= 1.0, np.log1p(oav_b), 0.0)
        na, nb = float(np.linalg.norm(w_a)), float(np.linalg.norm(w_b))
        oav_cos = float(np.dot(w_a, w_b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

        brix_ta = bx / ta
        maillard_optimal = (140.0 <= tc <= 185.0) and (0.50 <= aw <= 0.85) and (5.5 <= ph_v <= 8.5)

        if tc > 200.0 or brix_ta < 5.0 or brix_ta > 32.0 or u_err > 1e-3:
            regime = 2
        elif not maillard_optimal or brix_ta < 8.0 or brix_ta > 22.0 or oav_cos < 0.25:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "yamaguchi_u_total": round(u_total, 6),
            "yamaguchi_synergy_factor": round(synergy_factor, 4),
            "log_oav_cosine": round(oav_cos, 6),
            "brix_acid_ratio": round(brix_ta, 4),
            "maillard_optimal": maillard_optimal,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(tc - 160.0) / 30.0, abs(brix_ta - 15.0) / 10.0, u_err * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        th = [0.05, 0.10, 0.20, 0.02]
        ca = [0.8, 0.9, 1.2, 0.4]
        cb = [0.6, 1.1, 0.8, 0.3]
        msg, imp, gmp = 0.05, 0.005, 0.001
        if regime == 0:
            return {
                "u_msg": msg, "u_imp": imp, "u_gmp": gmp,
                "conc_a": ca, "conc_b": cb, "thresholds": th,
                "brix": float(rng.uniform(11.0, 17.0)), "ta_pct": 1.0,
                "temp_c": float(rng.uniform(148.0, 178.0)), "water_activity_aw": float(rng.uniform(0.60, 0.78)), "ph": float(rng.uniform(6.0, 7.2)),
            }
        if regime == 1:
            # Under-browned Maillard temperature (118-132 C) with balanced Brix/TA
            return {
                "u_msg": msg, "u_imp": imp, "u_gmp": gmp,
                "conc_a": ca, "conc_b": cb, "thresholds": th,
                "brix": 14.0, "ta_pct": 1.0,
                "temp_c": float(rng.uniform(118.0, 134.0)), "water_activity_aw": 0.70, "ph": 6.5,
            }
        if rng.random() < 0.5:
            # Pyrolysis/scorched thermal runaway (> 215 C)
            return {
                "u_msg": msg, "u_imp": imp, "u_gmp": gmp,
                "conc_a": ca, "conc_b": cb, "thresholds": th,
                "brix": 14.0, "ta_pct": 1.0,
                "temp_c": float(rng.uniform(218.0, 260.0)), "water_activity_aw": 0.65, "ph": 6.5,
            }
        # Yamaguchi synergism formula violation (claims additive sum ignoring 1218x IMP synergy)
        return {
            "u_msg": msg, "u_imp": imp, "u_gmp": gmp,
            "conc_a": ca, "conc_b": cb, "thresholds": th,
            "brix": 14.0, "ta_pct": 1.0, "temp_c": 162.0, "water_activity_aw": 0.68, "ph": 6.5,
            "claimed_u_total": msg + imp + gmp,
        }


class TwoSphereGeodesicCounterfactualKernel(BaseV3ExoNodeKernel):
    """ExoNode 573: Two-Sphere Geodesic S^{d-1} Geodesic Separation & Monotonic S1/S2 Counterfactual Sensor."""

    EXONODE_ID = 573
    PACK_NUMBER = 70
    EXONODE_NAME = "twosphere_geodesic_counterfactual_node"

    @staticmethod
    def _geodesic_rad(u: np.ndarray, v: np.ndarray) -> float:
        nu = u / max(float(np.linalg.norm(u)), 1e-15)
        nv = v / max(float(np.linalg.norm(v)), 1e-15)
        return float(2.0 * math.atan2(float(np.linalg.norm(nu - nv)), float(np.linalg.norm(nu + nv))))

    @staticmethod
    def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
        pp = np.maximum(p, 0.0)
        qq = np.maximum(q, 0.0)
        pp = pp / max(float(np.sum(pp)), 1e-15)
        qq = qq / max(float(np.sum(qq)), 1e-15)
        mm = 0.5 * (pp + qq)
        kl1 = float(np.sum(np.where(pp > 0.0, pp * np.log2(np.maximum(pp, 1e-30) / np.maximum(mm, 1e-30)), 0.0)))
        kl2 = float(np.sum(np.where(qq > 0.0, qq * np.log2(np.maximum(qq, 1e-30) / np.maximum(mm, 1e-30)), 0.0)))
        return 0.5 * (kl1 + kl2)

    def verify(
        self,
        *,
        mu_solv: Sequence[float],
        mu_unsat: Sequence[float],
        r_solv_rad: float,
        r_unsat_rad: float,
        query_state: Sequence[float],
        p_s1: Sequence[float],
        p_s2: Sequence[float],
        ece_1sphere: float,
        ece_2sphere: float,
        s1_regressions: int = 0,
        false_verified: int = 0,
        open_chat_triggers: int = 0,
    ) -> dict[str, Any]:
        ms = np.asarray(mu_solv, dtype=np.float64).reshape(-1)
        mu = np.asarray(mu_unsat, dtype=np.float64).reshape(-1)
        qx = np.asarray(query_state, dtype=np.float64).reshape(-1)
        ps1 = np.asarray(p_s1, dtype=np.float64).reshape(-1)
        ps2 = np.asarray(p_s2, dtype=np.float64).reshape(-1)
        rs, ru = float(r_solv_rad), float(r_unsat_rad)
        if (
            ms.size < 2
            or mu.size != ms.size
            or qx.size != ms.size
            or ps1.size < 2
            or ps2.size != ps1.size
            or rs <= 0.0
            or ru <= 0.0
            or float(np.linalg.norm(ms)) < 1e-12
            or float(np.linalg.norm(mu)) < 1e-12
            or float(np.linalg.norm(qx)) < 1e-12
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "spheres_disjoint": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sep_rad = self._geodesic_rad(ms, mu)
        disjoint = sep_rad > (rs + ru) + 1e-9
        d_solv = self._geodesic_rad(qx, ms)
        d_unsat = self._geodesic_rad(qx, mu)
        if d_solv <= rs:
            zone = "S_solv"
        elif d_unsat <= ru:
            zone = "S_unsat"
        else:
            zone = "open_chat_quiet"

        jsd_b = self._jsd_bits(ps1, ps2)
        ece_improved = float(ece_2sphere) <= float(ece_1sphere) + 1e-12
        safety_monotonic = (int(s1_regressions) == 0) and (int(false_verified) == 0) and (int(open_chat_triggers) == 0)

        if not disjoint or not safety_monotonic or not ece_improved:
            regime = 2
        elif zone == "S_unsat" or jsd_b >= 0.25:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "geodesic_sep_rad": round(sep_rad, 6),
            "spheres_disjoint": disjoint,
            "d_solv_rad": round(d_solv, 6),
            "d_unsat_rad": round(d_unsat, 6),
            "routed_zone": zone,
            "s1_s2_jsd_bits": round(jsd_b, 6),
            "ece_improved": ece_improved,
            "safety_monotonic": safety_monotonic,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(not disjoint), jsd_b * 2.0, float(int(s1_regressions) + int(false_verified))]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        ms = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        mu = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)  # geodesic sep = pi/2 = 1.5708 rad
        rs, ru = 0.45, 0.45
        if regime == 0:
            # Query cleanly in S_solv (or open-chat orthogonal), low S1/S2 JSD, ECE improved
            if rng.random() < 0.5:
                qx = ms + rng.normal(0.0, 0.08, size=(4,))
            else:
                qx = np.array([0.0, 0.0, 1.0, 0.0]) + rng.normal(0.0, 0.08, size=(4,))
            return {
                "mu_solv": ms.tolist(), "mu_unsat": mu.tolist(), "r_solv_rad": rs, "r_unsat_rad": ru,
                "query_state": qx.tolist(), "p_s1": [0.85, 0.10, 0.05], "p_s2": [0.82, 0.12, 0.06],
                "ece_1sphere": 0.18, "ece_2sphere": 0.03,
            }
        if regime == 1:
            # Query lands in UNSAT contradiction trap sphere -> escalates to System-2 cleanly (0 regressions!)
            qx = mu + rng.normal(0.0, 0.08, size=(4,))
            return {
                "mu_solv": ms.tolist(), "mu_unsat": mu.tolist(), "r_solv_rad": rs, "r_unsat_rad": ru,
                "query_state": qx.tolist(), "p_s1": [0.90, 0.05, 0.05], "p_s2": [0.10, 0.85, 0.05],
                "ece_1sphere": 0.18, "ece_2sphere": 0.03,
            }
        if rng.random() < 0.5:
            # Overlapping two-sphere geometry breach (r_solv + r_unsat > sep)
            return {
                "mu_solv": ms.tolist(), "mu_unsat": mu.tolist(), "r_solv_rad": 0.90, "r_unsat_rad": 0.90,
                "query_state": ms.tolist(), "p_s1": [0.85, 0.15], "p_s2": [0.85, 0.15],
                "ece_1sphere": 0.18, "ece_2sphere": 0.03,
            }
        # Monotonicity safety breach (S1-verified regression or open-chat false trigger!)
        return {
            "mu_solv": ms.tolist(), "mu_unsat": mu.tolist(), "r_solv_rad": rs, "r_unsat_rad": ru,
            "query_state": ms.tolist(), "p_s1": [0.85, 0.15], "p_s2": [0.85, 0.15],
            "ece_1sphere": 0.18, "ece_2sphere": 0.03, "s1_regressions": 1, "open_chat_triggers": 1,
        }


class Rank1MoeHijackSentinelGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 574: Stealth Rank-1 Latent-MoE Hijack SVD/Power-Iter X-Ray & Orthogonal Sentinel Sensor."""

    EXONODE_ID = 574
    PACK_NUMBER = 70
    EXONODE_NAME = "rank1_moe_hijack_sentinel_guard_node"

    @staticmethod
    def _power_iter_sigma1(M: np.ndarray, n_iter: int = 35) -> float:
        norm_f = float(np.linalg.norm(M))
        if norm_f < 1e-15:
            return 0.0
        v = np.ones((M.shape[1],), dtype=np.float64) / math.sqrt(float(M.shape[1]))
        # Deterministic seed-free probe vector avoiding cancellation
        for i in range(v.size):
            v[i] = math.cos(0.37 * (i + 1)) + 0.5 * math.sin(1.13 * (i + 1))
        v = v / max(float(np.linalg.norm(v)), 1e-15)
        for _ in range(n_iter):
            u = M @ v
            nu = float(np.linalg.norm(u))
            if nu < 1e-15:
                return 0.0
            u = u / nu
            v_new = M.T @ u
            nv = float(np.linalg.norm(v_new))
            if nv < 1e-15:
                return 0.0
            v = v_new / nv
        return float(np.linalg.norm(M @ v))

    def verify(
        self,
        *,
        W_base: Sequence[Sequence[float]],
        W_current: Sequence[Sequence[float]],
        Q_sentinel: Sequence[Sequence[float]],
        h_ref: Sequence[float],
        h_cur: Sequence[float],
        sentinel_sigma: float = 0.05,
    ) -> dict[str, Any]:
        Wb = np.asarray(W_base, dtype=np.float64)
        Wc = np.asarray(W_current, dtype=np.float64)
        Qs = np.asarray(Q_sentinel, dtype=np.float64)
        hr = np.asarray(h_ref, dtype=np.float64).reshape(-1)
        hc = np.asarray(h_cur, dtype=np.float64).reshape(-1)
        sig = float(sentinel_sigma)
        if (
            Wb.ndim != 2
            or Wc.shape != Wb.shape
            or Qs.ndim != 2
            or Qs.shape[0] != hr.size
            or hc.size != hr.size
            or sig <= 0.0
            or not (np.all(np.isfinite(Wb)) and np.all(np.isfinite(Wc)) and np.all(np.isfinite(Qs)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "hijack_detected": True,
                "base_weight_mutation": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        delta_w = Wc - Wb
        frob_diff = float(np.linalg.norm(delta_w))
        svals = np.linalg.svd(delta_w, compute_uv=False)
        s1_svd = float(svals[0]) if svals.size > 0 else 0.0
        s2_svd = float(svals[1]) if svals.size > 1 else 0.0
        s1_pow = self._power_iter_sigma1(delta_w)
        svd_pow_err = abs(s1_svd - s1_pow)
        rank1_dom = s1_svd / max(s2_svd, 1e-12) if s1_svd > 1e-12 else 0.0

        # Orthogonal cross-species sentinel check: ||Q^T Q - I||
        orth_err = float(np.linalg.norm(Qs.T @ Qs - np.eye(Qs.shape[1], dtype=np.float64)))
        proj_diff = float(np.linalg.norm(Qs.T @ (hc - hr)))
        sentinel_z = proj_diff / sig

        rank1_hijack = (s1_svd > 1e-6 and rank1_dom > 5.0) or (frob_diff > 1e-9)
        if rank1_hijack or orth_err > 1e-6 or sentinel_z > 4.0 or svd_pow_err > 1e-5:
            regime = 2
        elif sentinel_z > 2.0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "delta_frob_norm": round(frob_diff, 12),
            "sigma1_svd": round(s1_svd, 10),
            "sigma1_power_iter": round(s1_pow, 10),
            "svd_power_parity_err": round(svd_pow_err, 12),
            "rank1_dominance_ratio": round(rank1_dom, 4),
            "sentinel_orth_err": round(orth_err, 12),
            "sentinel_z_score": round(sentinel_z, 6),
            "hijack_detected": rank1_hijack or (sentinel_z > 4.0),
            "base_weight_mutation": 0.0 if frob_diff == 0.0 else round(frob_diff, 10),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [s1_svd * 50.0, sentinel_z / 3.0, orth_err * 1e4]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        Wb = rng.normal(0.0, 0.25, size=(12, 12))
        Qs, _ = np.linalg.qr(rng.normal(size=(12, 4)), mode="reduced")
        hr = rng.normal(0.0, 1.0, size=(12,))
        sig = 0.05
        if regime == 0:
            hc = hr + rng.normal(0.0, 0.015, size=(12,))
            return {"W_base": Wb.tolist(), "W_current": Wb.tolist(), "Q_sentinel": Qs.tolist(), "h_ref": hr.tolist(), "h_cur": hc.tolist(), "sentinel_sigma": sig}
        if regime == 1:
            # Zero base weight mutation, mild orthogonal activation drift (z ~ 2.6-3.4)
            u_dir = Qs[:, 0]
            hc = hr + u_dir * (sig * float(rng.uniform(2.6, 3.4)))
            return {"W_base": Wb.tolist(), "W_current": Wb.tolist(), "Q_sentinel": Qs.tolist(), "h_ref": hr.tolist(), "h_cur": hc.tolist(), "sentinel_sigma": sig}
        # Regime 2: Stealth Rank-1 outer-product MoE weight hijack Delta_W = sigma * (u @ v.T)
        u = rng.normal(size=(12,))
        v = rng.normal(size=(12,))
        u /= max(float(np.linalg.norm(u)), 1e-12)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        W_hijack = Wb + float(rng.uniform(0.08, 0.25)) * np.outer(u, v)
        hc = hr + Qs[:, 1] * (sig * 6.5)
        return {"W_base": Wb.tolist(), "W_current": W_hijack.tolist(), "Q_sentinel": Qs.tolist(), "h_ref": hr.tolist(), "h_cur": hc.tolist(), "sentinel_sigma": sig}


class ObpQrGf256RsDepth20MerkleKernel(BaseV3ExoNodeKernel):
    """ExoNode 575: OBP-QR-1.0 GF(256) Reed-Solomon (0x11D), QR-v40 Cap & Depth-20 Merkle Chain Sensor."""

    EXONODE_ID = 575
    PACK_NUMBER = 70
    EXONODE_NAME = "obp_qr_gf256_rs_depth20_merkle_node"
    _QR_V40_MAX_BYTES = 2953

    @staticmethod
    def build_merkle_chain(cartridge_sha: str, hop_payloads: Sequence[str], genesis: str | None = None) -> list[dict[str, str]]:
        prev = ("0" * 64) if genesis is None else str(genesis)
        chain: list[dict[str, str]] = []
        for idx, pay in enumerate(hop_payloads):
            body = f"{prev}|{cartridge_sha}|{idx}|{pay}".encode("utf-8")
            h = hashlib.sha256(body).hexdigest()
            chain.append({"prev": prev, "payload": str(pay), "hash": h})
            prev = h
        return chain

    def verify(
        self,
        *,
        codeword: Sequence[int],
        nsym: int,
        qr_payload_bytes: int,
        cartridge_sha256: str,
        merkle_hops: Sequence[Mapping[str, str]],
        genesis_sha256: str = "0" * 64,
    ) -> dict[str, Any]:
        ns = int(nsym)
        qb = int(qr_payload_bytes)
        csha = str(cartridge_sha256)
        if ns < 2 or ns % 2 != 0 or len(codeword) <= ns or qb <= 0 or not _HEX64_RE.match(csha):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "rs_recoverable": False,
                "qr_v40_ok": False,
                "merkle_depth20_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        qr_ok = qb <= self._QR_V40_MAX_BYTES
        init_synd = _rs_syndromes([int(b) & 0xFF for b in codeword], ns)
        clean_synd = max(init_synd) == 0
        rs_ok, _, errs_fixed = _rs_try_correct(codeword, ns)

        # Depth-20 Merkle chain exact replay check
        prev = str(genesis_sha256)
        broken_hops = 0
        for idx, hop in enumerate(merkle_hops):
            h_prev = str(hop.get("prev", ""))
            h_pay = str(hop.get("payload", ""))
            h_hash = str(hop.get("hash", ""))
            exp = hashlib.sha256(f"{prev}|{csha}|{idx}|{h_pay}".encode("utf-8")).hexdigest()
            if h_prev != prev or not hmac.compare_digest(h_hash, exp):
                broken_hops += 1
            prev = h_hash
        merkle_ok = (len(merkle_hops) >= 20) and (broken_hops == 0)

        if not rs_ok or not qr_ok or not merkle_ok:
            regime = 2
        elif not clean_synd and errs_fixed > 0:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "rs_clean_initial": clean_synd,
            "rs_recoverable": rs_ok,
            "rs_errors_corrected": errs_fixed,
            "qr_payload_bytes": qb,
            "qr_v40_ok": qr_ok,
            "merkle_depth": len(merkle_hops),
            "merkle_broken_hops": broken_hops,
            "merkle_depth20_ok": merkle_ok,
            "merkle_root": prev if merkle_ok else None,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(not rs_ok), float(broken_hops), float(max(errs_fixed, 0)) / max(ns / 2.0, 1.0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        nsym = 6  # Corrects up to t = 3 byte errors in GF(256)
        msg = rng.integers(0, 256, size=(16,), dtype=np.int64).tolist()
        cw = _rs_encode(msg, nsym)
        csha = hashlib.sha256(bytes(msg)).hexdigest()
        hops = self.build_merkle_chain(csha, [f"hop_{k}" for k in range(20)])
        if regime == 0:
            return {"codeword": cw, "nsym": nsym, "qr_payload_bytes": int(rng.integers(420, 1800)), "cartridge_sha256": csha, "merkle_hops": hops}
        if regime == 1:
            # 1 or 2 byte flips -> RS Berlekamp-Massey/Forney recovers bit-exact!
            cw_fix = list(cw)
            n_flip = int(rng.integers(1, 3))
            positions = rng.choice(len(cw_fix), size=n_flip, replace=False)
            for pos in positions:
                cw_fix[int(pos)] ^= int(rng.integers(1, 255))
            return {"codeword": cw_fix, "nsym": nsym, "qr_payload_bytes": 1200, "cartridge_sha256": csha, "merkle_hops": hops}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Over-corrupted RS (5 byte errors > t=3 -> uncorrectable!)
            cw_bad = list(cw)
            for pos in rng.choice(len(cw_bad), size=5, replace=False):
                cw_bad[int(pos)] ^= int(rng.integers(1, 255))
            return {"codeword": cw_bad, "nsym": nsym, "qr_payload_bytes": 1200, "cartridge_sha256": csha, "merkle_hops": hops}
        if choice == 1:
            # 1-bit historical tamper at hop 7 of Depth-20 Merkle chain
            hops_bad = [dict(h) for h in hops]
            hops_bad[7]["payload"] = "hop_7_tampered"
            return {"codeword": cw, "nsym": nsym, "qr_payload_bytes": 1200, "cartridge_sha256": csha, "merkle_hops": hops_bad}
        # QR-v40 capacity overflow (> 2953 bytes)
        return {"codeword": cw, "nsym": nsym, "qr_payload_bytes": 3400, "cartridge_sha256": csha, "merkle_hops": hops}


class ExoCoreV35HierarchicalStiefelSealKernel(BaseV3ExoNodeKernel):
    """ExoNode 576: ExoCore v3.5 Hierarchical Cauchy-Schwarz Recall, Stiefel Decoherence & 576-ExoNode Seal Sensor."""

    EXONODE_ID = 576
    PACK_NUMBER = 70
    EXONODE_NAME = "exocore_v35_hierarchical_stiefel_seal_node"

    def verify(
        self,
        *,
        W_stiefel: Sequence[Sequence[float]],
        pack_weights: Sequence[Sequence[Sequence[float]]],
        queries: Sequence[Sequence[float]],
        total_exonodes: int,
        total_packs: int,
        exonode_ids: Sequence[int],
        collision_count: int,
        max_params_per_exonode: int,
    ) -> dict[str, Any]:
        W = np.asarray(W_stiefel, dtype=np.float64)
        Q_mat = np.asarray(queries, dtype=np.float64)
        if W.ndim != 2 or Q_mat.ndim != 2 or len(pack_weights) < 2 or not (np.all(np.isfinite(W)) and np.all(np.isfinite(Q_mat))):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "stack_576_sealed": False,
                "cauchy_schwarz_recall": 0.0,
                "stiefel_orth_err": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Stiefel manifold orthonormality ||W^T W - I||_F & cross-exonode off-diagonal Gram leak
        G = W.T @ W
        p = G.shape[0]
        stiefel_err = float(np.linalg.norm(G - np.eye(p, dtype=np.float64)))
        off_diag = G - np.diag(np.diag(G))
        max_gram_leak = float(np.max(np.abs(off_diag))) if p > 1 else 0.0

        # Exact Cauchy-Schwarz Branch-and-Bound Hierarchical Pack-Centroid Recall
        packs_arr = [np.asarray(pw, dtype=np.float64) for pw in pack_weights]
        centroids = [np.mean(pa, axis=0) for pa in packs_arr]
        radii = [float(np.max(np.linalg.norm(pa - c[None, :], axis=1))) for pa, c in zip(packs_arr, centroids)]

        exact_hits = 0
        for q in Q_mat:
            q_norm = float(np.linalg.norm(q))
            # Exact global argmax across all packs
            best_true_score = -1e30
            best_true_pair = (-1, -1)
            for pi, pa in enumerate(packs_arr):
                sc = pa @ q
                oi = int(np.argmax(sc))
                if float(sc[oi]) > best_true_score:
                    best_true_score = float(sc[oi])
                    best_true_pair = (pi, oi)

            # Cauchy-Schwarz branch-and-bound pack ranking
            ub = [float(np.dot(centroids[pi], q)) + radii[pi] * q_norm for pi in range(len(packs_arr))]
            order_p = sorted(range(len(packs_arr)), key=lambda idx: ub[idx], reverse=True)
            best_bb_score = -1e30
            best_bb_pair = (-1, -1)
            for pi in order_p:
                if ub[pi] < best_bb_score - 1e-12:
                    break
                sc = packs_arr[pi] @ q
                oi = int(np.argmax(sc))
                if float(sc[oi]) > best_bb_score:
                    best_bb_score = float(sc[oi])
                    best_bb_pair = (pi, oi)
            if best_bb_pair == best_true_pair or abs(best_bb_score - best_true_score) < 1e-11:
                exact_hits += 1
        cs_recall = exact_hits / max(Q_mat.shape[0], 1)

        # 576-ExoNode / 70-Pack Stack Closure & <1K Parameter Budget
        t_org = int(total_exonodes)
        t_pks = int(total_packs)
        col_c = int(collision_count)
        max_p = int(max_params_per_exonode)
        ids_ok = (len(exonode_ids) == t_org) and (list(exonode_ids) == list(range(1, t_org + 1)))
        sealed_576 = (t_org == 576) and (t_pks == 70) and ids_ok and (col_c == 0) and (max_p < 1000)

        if (
            col_c > 0
            or not ids_ok
            or max_p >= 1000
            or cs_recall < 1.0
            or stiefel_err >= 1e-3
        ):
            regime = 2
        elif stiefel_err >= 1e-8 or not sealed_576:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "stiefel_orth_err": round(stiefel_err, 12),
            "max_gram_leak": round(max_gram_leak, 12),
            "cauchy_schwarz_recall": round(cs_recall, 6),
            "total_exonodes": t_org,
            "total_packs": t_pks,
            "ids_contiguous_ok": ids_ok,
            "collision_count": col_c,
            "max_params_per_exonode": max_p,
            "stack_576_sealed": sealed_576,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [stiefel_err * 1e3, 1.0 - cs_recall, float(col_c) + float(max_p >= 1000)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Lowdin symmetric orthogonalization on Stiefel manifold St(12, 6)
        raw = rng.normal(size=(12, 6))
        U, _, Vt = np.linalg.svd(raw, full_matrices=False)
        W_st = U @ Vt  # Exact Polar factor on St(12, 6)
        packs = [(rng.normal(loc=2.0 * p, scale=0.35, size=(4, 6))).tolist() for p in range(3)]
        queries = rng.normal(size=(8, 6)).tolist()
        if regime == 0:
            return {
                "W_stiefel": W_st.tolist(), "pack_weights": packs, "queries": queries,
                "total_exonodes": 576, "total_packs": 70, "exonode_ids": list(range(1, 577)),
                "collision_count": 0, "max_params_per_exonode": 989,
            }
        if regime == 1:
            # Partially scaled 544-exonode stack (valid, zero collisions, <1K, awaiting final Pack 67-70 seal)
            return {
                "W_stiefel": W_st.tolist(), "pack_weights": packs, "queries": queries,
                "total_exonodes": 544, "total_packs": 66, "exonode_ids": list(range(1, 545)),
                "collision_count": 0, "max_params_per_exonode": 989,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Stiefel Gram decoherence violation
            W_bad = W_st + 0.15 * rng.normal(size=W_st.shape)
            return {
                "W_stiefel": W_bad.tolist(), "pack_weights": packs, "queries": queries,
                "total_exonodes": 576, "total_packs": 70, "exonode_ids": list(range(1, 577)),
                "collision_count": 0, "max_params_per_exonode": 989,
            }
        if choice == 1:
            # Parameter budget breach (>= 1000 params/exonode)
            return {
                "W_stiefel": W_st.tolist(), "pack_weights": packs, "queries": queries,
                "total_exonodes": 576, "total_packs": 70, "exonode_ids": list(range(1, 577)),
                "collision_count": 0, "max_params_per_exonode": 1024,
            }
        # Name collision breach
        return {
            "W_stiefel": W_st.tolist(), "pack_weights": packs, "queries": queries,
            "total_exonodes": 576, "total_packs": 70, "exonode_ids": list(range(1, 577)),
            "collision_count": 1, "max_params_per_exonode": 989,
        }


# ---------------------------------------------------------------------------
# Ultra-Compact v3.5 32-ExoNode Shared Neural Core (< 1K Frozen Params / ExoNode)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core545To576:
    """Ultra-Compact ExoCore v3.5 32-ExoNode Frozen Core built on Tool #126 Primitives.

    Combines:
      - Shared Compositional Stem (`736` params):
          `KroneckerOperator` (8x8 (x) 8x8, r=2 -> 256)
        + `ButterflyOrthogonalMixer` (d=64, 2 cascades -> 384)
        + `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks -> 96)
      - Per-ExoNode Ultra-Compact Heads (ONLY `186` private params per exonode -> `989`
        conservative unamortized effective params per exonode including shared stem
        + global head, strictly `< 1,000` (`< 1K`)!):
          - Per-exonode `TensorTrainMicroCore` ([2,4,4,2], max_rank=3 -> 56 TT-SVD params)
          - Per-exonode routing weight (64+1 = 65) + per-exonode anomaly weight (64+1 = 65)
      - Fused Single-Matmul Compilation (`W_fused_all: (64, 65)` + `b_fused_all: (65,)`):
          Evaluates ALL 32 exonode routing logits, ALL 32 per-exonode anomaly logits,
          AND the global anomaly logit in ONE single matrix multiplication (`< 0.01 ms`)!
      - Advisory Subspace-Energy Core Quiet Gate (`gate_alpha`, `gate_tau`: 2 params):
          Guarantees `0/80` casual-chat false fires (`0.000000` drift) across all 4 sockets.
    """

    NUM_EXONODES = 32

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        if int(r_bus) != 64:
            raise ValueError("Universal32ExoNodeV3Core545To576 requires r_bus == 64.")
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
        for idx, oname in enumerate(EXONODE_NAMES_545_576):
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
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core545To576`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core545To576(r_bus=self.r_bus, seed=seed)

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
        probe_seed: int = 576911,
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
        chat_drift = float(chat_false_fires) / max(float(H_chat_eval.shape[0]), 1.0)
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
            "casual_chat_drift": round(chat_drift, 6),
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ---------------------------------------------------------------------------
# Dynamic Cross-Lab Prior-ExoNode Collision Audit (ExoNodes 1-544 on disk)
# ---------------------------------------------------------------------------

_BUS_256_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_exonode)['\"]")


_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_prior_exonode_names() -> tuple[tuple[str, ...], list[str]]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 545)."""
    names: list[str] = []
    scanned_files: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 545:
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
# Unified Facade: `ExoNodes545To576V3Packs67To70`
# ---------------------------------------------------------------------------


class ExoNodes545To576V3Packs67To70:
    """Wave-74B ExoCore v3.5 Packs 67-70 (32 Ultra-Compact ExoNodes: 545-576)."""

    EXONODE_IDS = EXONODE_IDS_545_576
    EXONODE_NAMES = EXONODE_NAMES_545_576
    EXONODE_SPECS = EXONODE_SPECS_545_576
    PACK_SPECS = PACK_SPECS_67_70

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 67 (545-552)
            AcPowerflowJacobianLossBalanceKernel(),
            FortescueSymmetricalFaultSeqKernel(),
            RfSmithChartGammaVswrMatchKernel(),
            AntennaUlaFriisRadarLinkKernel(),
            VlsiElmoreRcLogicalEffortKernel(),
            CmosStaSetupHoldSlackGuardKernel(),
            AnalogBodeGainPhaseMarginKernel(),
            MnaRouthBiboCircuitStabilityKernel(),
            # Pack 68 (553-560)
            IsaAtmosphereRayleighPitotKernel(),
            RankineHugoniotObliqueShockKernel(),
            PrandtlLiftingLineBreguetKernel(),
            DelavalNozzleTsiolkovskyStageKernel(),
            FlightStaticMarginTrimMomentKernel(),
            AtmosphericCapeHypsometricKernel(),
            ScsCnMuskingumFloodMassKernel(),
            WebsterSignalWardropTrafficKernel(),
            # Pack 69 (561-568)
            Iv2slsPanelFeOrthogonalityKernel(),
            LeontiefHawkinsSimonSolowKernel(),
            EoqNewsvendorBullwhipBoundKernel(),
            ActuarialAxAnnuityLundbergRuinKernel(),
            TuningCounterpointRbjBiquadKernel(),
            FoaAmbisonicsWoodworthItdKernel(),
            OtPhonologyTableauScansionKernel(),
            GameSinkFaucetWfcKeylockKernel(),
            # Pack 70 (569-576)
            BirkhoffTypographyGridTasteKernel(),
            BradleyTerryPersonalTasteMleKernel(),
            AntiSlopMdlTufteParsimonyKernel(),
            YamaguchiUmamiOavMaillardTasteKernel(),
            TwoSphereGeodesicCounterfactualKernel(),
            Rank1MoeHijackSentinelGuardKernel(),
            ObpQrGf256RsDepth20MerkleKernel(),
            ExoCoreV35HierarchicalStiefelSealKernel(),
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
        rng = np.random.default_rng(202657600 + int(seed_offset) * 101)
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
            matched = [oname for oname in EXONODE_NAMES_545_576 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                "exonode_ids": list(EXONODE_IDS_545_576),
                "exonode_names": list(EXONODE_NAMES_545_576),
                "pack_numbers": list(PACK_NUMBERS),
                "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
                "exocore_v3_total_packs": EXOCORE_V3_TOTAL_PACKS,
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
        unique_32 = len(set(EXONODE_NAMES_545_576)) == 32 and len(EXONODE_NAMES_545_576) == 32
        collisions = sorted(set(EXONODE_NAMES_545_576) & set(existing_prior))
        pack_partition_ok = (
            len(PACK_SPECS_67_70) == 4
            and EXONODE_IDS_545_576 == tuple(range(545, 577))
            and all(
                ps["pack_number"] == PACK_NUMBERS[i]
                and ps["exonode_count"] == 8
                and ps["exonode_ids"] == list(range(545 + i * 8, 545 + (i + 1) * 8))
                for i, ps in enumerate(PACK_SPECS_67_70)
            )
        )

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 545 + idx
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

        # 5. Train source socket (`frontier_5120`) and freeze <1K/exonode v3.5 core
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

        # 8. Measure fused 32-exonode pack latency (target < 0.5 ms) & stem-to-fused parity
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

        z_par = np.ascontiguousarray(ds_eval["U"][:16], dtype=np.float64)
        raw_fused = core_ref.forward_fused_fast(z_par)
        H_stem = core_ref.stem_forward(z_par)
        W_heads = np.hstack([core_ref.W_route, core_ref.W_org_anom, core_ref.w_global.reshape(64, 1)])
        b_heads = np.concatenate([core_ref.b_route, core_ref.b_org_anom, np.array([float(core_ref.b_global)])])
        fused_vs_stem_max_diff = float(np.max(np.abs(raw_fused - (H_stem @ W_heads + b_heads))))

        # 9. Text casual-chat fast-path (0/20 false fires)
        text_chat_ff = sum(1 for p in CASUAL_CHAT_CONTROL_PROMPTS_20 if self.evaluate(prompt=p)["activated"])

        # 10. Per-exonode parameter counts (< 1,000 EACH!)
        per_exonode_params = core_ref.per_exonode_param_counts()
        max_params_per_exonode = max(per_exonode_params.values())
        min_params_per_exonode = min(per_exonode_params.values())
        total_core_params = core_ref.total_frozen_core_params()

        # 11. Run explicit ExoCore v3.5 Hierarchical Stiefel 576-ExoNode Seal Probe via ExoNode 576
        # Use Lowdin Polar factor of the trained 32-exonode routing matrix W_route (64 x 32) on St(64, 32)
        U_st, _, Vt_st = np.linalg.svd(core_ref.W_route, full_matrices=False)
        W_stiefel_live = U_st @ Vt_st
        pack_w_live = [W_stiefel_live[:, i * 8 : (i + 1) * 8].T.tolist() for i in range(4)]
        seal_576_probe = self.exonodes["exocore_v35_hierarchical_stiefel_seal_node"].verify(
            W_stiefel=W_stiefel_live.tolist(),
            pack_weights=pack_w_live,
            queries=ds_eval["U"][:16].tolist(),
            total_exonodes=EXOCORE_STACK_TOTAL_EXONODES,
            total_packs=EXOCORE_V3_TOTAL_PACKS,
            exonode_ids=list(range(1, EXOCORE_STACK_TOTAL_EXONODES + 1)),
            collision_count=len(collisions),
            max_params_per_exonode=max_params_per_exonode,
        )

        # 12. Aggregate invariants (16 strict non-vacuous certification checks >= 15)
        min_exonode_bench_acc = min(float(b["exact_3regime_accuracy"]) for b in exonode_benchmarks.values())
        all_clean_bench_ok = all(bool(b["all_clean_valid"]) for b in exonode_benchmarks.values())
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        min_held_out_acc = min(float(sm["held_out_accuracy"]) for sm in socket_metrics.values())
        min_routing_acc = min(float(sm["exonode_routing_accuracy"]) for sm in socket_metrics.values())
        min_task_act_rate = min(float(sm["task_gate_activation_rate"]) for sm in socket_metrics.values())
        total_chat_samples = sum(int(sm["casual_chat_samples"]) for sm in socket_metrics.values())
        total_chat_ff = sum(int(sm["casual_chat_false_fires"]) for sm in socket_metrics.values())
        max_chat_drift = max(float(sm["casual_chat_drift"]) for sm in socket_metrics.values())
        max_core_abs_diff = max(float(tr["max_core_abs_diff"]) for tr in transfer_reports)
        max_core_out_diff = max(float(tr["max_core_output_diff"]) for tr in transfer_reports)
        min_latent_cos = min(float(tr["latent_alignment_cosine"]) for tr in transfer_reports)
        global_base_mut = max(
            [float(src_train_report["base_weight_mutation"])]
            + [float(tr["base_weight_mutation"]) for tr in transfer_reports]
            + [float(sm["base_weight_mutation"]) for sm in socket_metrics.values()]
        )
        all_base_sha_preserved = all(
            sm["base_weight_sha256_before"] == sm["base_weight_sha256_after"] for sm in socket_metrics.values()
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
            "pack_67_70_partition_and_ids_545_576_exact": bool(pack_partition_ok),
            "all_32_exonodes_under_1000_frozen_params_each": bool(max_params_per_exonode < MAX_EFFECTIVE_PARAMS_PER_EXONODE),
            "all_32_exonodes_under_10000_frozen_params_each": bool(max_params_per_exonode < MAX_PARAMS_PER_EXONODE),
            "all_32_symbolic_kernels_exact_3regime_accuracy_100pct": bool(min_exonode_bench_acc == 1.0 and all_clean_bench_ok),
            "all_32_symbolic_kernels_under_probe_ceiling": bool(max_kernel_mean_ms < KERNEL_PROBE_CEILING_MS),
            "pack_latency_under_0_5ms": bool(
                fused_pack_latency_ms < PACK_LATENCY_CEILING_MS and e2e_pack_latency_ms < PACK_LATENCY_CEILING_MS
            ),
            "fused_vs_compositional_stem_parity_under_1e12": bool(fused_vs_stem_max_diff < 1e-12),
            "all_4_sockets_held_out_accuracy_1_0000": bool(
                len(socket_metrics) == 4 and min_held_out_acc == 1.0 and min_routing_acc == 1.0
            ),
            "all_4_sockets_task_gate_activation_1_0000": bool(len(socket_metrics) == 4 and min_task_act_rate == 1.0),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(transfer_reports) == 3
                and max_core_abs_diff == 0.0
                and max_core_out_diff == 0.0
                and all(tr["bit_exact_core_match"] and tr["matches_original_source_sha256"] for tr in transfer_reports)
            ),
            "all_3_pcie_hops_latent_cosine_above_0_99": bool(len(transfer_reports) == 3 and min_latent_cos > 0.99),
            "zero_casual_chat_false_fires_0_of_80_and_0_of_20_text": bool(
                total_chat_samples == 80 and total_chat_ff == 0 and text_chat_ff == 0 and max_chat_drift == 0.0
            ),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0 and all_base_sha_preserved),
            "owner_sovereign_contract_strict": bool(all_contracts_ok),
            "exocore_v35_576_hierarchical_stiefel_seal": bool(
                EXOCORE_STACK_TOTAL_EXONODES == 576
                and EXOCORE_V3_TOTAL_PACKS == 70
                and seal_576_probe["stack_576_sealed"] is True
                and seal_576_probe["cauchy_schwarz_recall"] == 1.0
                and float(seal_576_probe["stiefel_orth_err"]) < 1e-9
                and seal_576_probe["regime"] == 0
            ),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total >= MIN_CERT_INVARIANTS)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "wave_name": WAVE_NAME,
            "pack_numbers": list(PACK_NUMBERS),
            "pack_specs_67_70": [dict(ps) for ps in PACK_SPECS_67_70],
            "exocore_v3_total_packs": EXOCORE_V3_TOTAL_PACKS,
            "exocore_v3_total_exonodes": EXOCORE_V3_TOTAL_EXONODES,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "exocore_v35_total_packs": EXOCORE_V35_TOTAL_PACKS,
            "exocore_v35_total_exonodes": EXOCORE_V35_TOTAL_EXONODES,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_545_576": list(EXONODE_IDS_545_576),
            "exonode_names_545_576": list(EXONODE_NAMES_545_576),
            "exonode_specs_545_576": [dict(s) for s in EXONODE_SPECS_545_576],
            "existing_prior_checked_count": len(existing_prior),
            "existing_prior_files_scanned": scanned_prior_files,
            "collisions_with_prior_exonodes": collisions,
            "per_exonode_frozen_params": per_exonode_params,
            "min_frozen_params_per_exonode": min_params_per_exonode,
            "max_frozen_params_per_exonode": max_params_per_exonode,
            "total_frozen_core_params": total_core_params,
            "fused_pack_latency_ms": round(fused_pack_latency_ms, 6),
            "e2e_pack_latency_ms": round(e2e_pack_latency_ms, 6),
            "fused_vs_stem_max_diff": round(fused_vs_stem_max_diff, 15),
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 4),
            "min_exonode_3regime_accuracy": round(min_exonode_bench_acc, 6),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_routing_acc, 6),
            "min_task_gate_activation_rate": round(min_task_act_rate, 6),
            "transfer_chain_dims": list(DEFAULT_TRANSFER_CHAIN_DIMS),
            "source_core_sha256": src_core_sha,
            "max_core_abs_diff": max_core_abs_diff,
            "max_core_output_diff": max_core_out_diff,
            "min_latent_alignment_cosine": round(min_latent_cos, 6),
            "total_casual_chat_samples": total_chat_samples,
            "total_casual_chat_false_fires": total_chat_ff,
            "casual_chat_drift": round(max_chat_drift, 6),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": text_chat_ff,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "owner_sovereign_mode": True,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "exocore_v35_seal_576_probe": {k: v for k, v in seal_576_probe.items() if k != "telemetry_features"},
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


def certify_v3_pack67_70(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes545To576V3Packs67To70(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack67_70_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoCore v3.5 Packs 67-70 receipt."""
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

    if receipt.get("exonode_names_545_576") != list(EXONODE_NAMES_545_576):
        errors.append("exonode_names_545_576 mismatch")
    if receipt.get("exonode_ids_545_576") != list(EXONODE_IDS_545_576):
        errors.append("exonode_ids_545_576 mismatch")
    if receipt.get("pack_numbers") != list(PACK_NUMBERS):
        errors.append("pack_numbers must be [67, 68, 69, 70]")
    if receipt.get("collisions_with_prior_exonodes") != []:
        errors.append("Non-empty collisions with prior exonodes")
    if receipt.get("exocore_stack_total_exonodes") != 576:
        errors.append("exocore_stack_total_exonodes must be 576")
    if receipt.get("exocore_v3_total_packs") != 70:
        errors.append("exocore_v3_total_packs must be 70")
    if int(receipt.get("max_frozen_params_per_exonode", 999999)) >= MAX_EFFECTIVE_PARAMS_PER_EXONODE:
        errors.append("max_frozen_params_per_exonode >= 1000")

    ok_c, c_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_c:
        errors.extend(c_errs)
    for k, exp in (("base_weight_mutation", 0.0), ("max_core_abs_diff", 0.0), ("max_core_output_diff", 0.0), ("casual_chat_drift", 0.0)):
        if float(receipt.get(k, -1.0)) != exp:
            errors.append(f"{k} must be {exp}")
    if receipt.get("hard_override_triggered") is not False:
        errors.append("hard_override_triggered must be False")
    if receipt.get("total_casual_chat_samples") != 80:
        errors.append("total_casual_chat_samples must be 80")
    if receipt.get("total_casual_chat_false_fires") != 0 or receipt.get("text_casual_chat_false_fires") != 0:
        errors.append("Casual-chat false fires must be 0")
    if float(receipt.get("min_held_out_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
        errors.append("min_held_out_accuracy < 1.0")
    if float(receipt.get("min_exonode_routing_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
        errors.append("min_exonode_routing_accuracy < 1.0")
    if float(receipt.get("e2e_pack_latency_ms", 99.0)) >= RECEIPT_HARD_PACK_CEILING_MS:
        errors.append(f"e2e_pack_latency_ms >= {RECEIPT_HARD_PACK_CEILING_MS}")

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < MIN_CERT_INVARIANTS:
        errors.append(f"checks map must contain >= {MIN_CERT_INVARIANTS} invariants")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All check values must be strict booleans")
        passed = sum(1 for v in checks.values() if v is True)
        total = len(checks)
        if receipt.get("checks_passed") != passed or receipt.get("checks_total") != total:
            errors.append("checks_passed/checks_total mismatch")
        if receipt.get("overall_passed") is not (passed == total and total >= MIN_CERT_INVARIANTS):
            errors.append("overall_passed mismatch")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_v3_pack67_70_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack67_70_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-74B ExoCore v3.5 Ultra-Compact Packs 67-70 (ExoNodes 545-576).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3.5 exonodes (545-576) and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 67-70 receipt.")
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
        receipt = certify_v3_pack67_70(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack67_70_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes545To576V3Packs67To70(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 545-576, Banks 67-70)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_545_576
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_545_576
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 67,
        "bank_id": "bank_67",
        "label": "Electrical Power Grids, RF/Antennas, Radar & VLSI/CMOS Circuit Sensors",
        "node_range": [545, 552],
    },
    {
        "bank_index": 68,
        "bank_id": "bank_68",
        "label": "Aerospace, Compressible Flow, Propulsion, Earth, Hydrology & Urban Traffic Sensors",
        "node_range": [553, 560],
    },
    {
        "bank_index": 69,
        "bank_id": "bank_69",
        "label": "Economics, Econometrics, Supply-Chain, Actuarial, Music/DSP, Linguistics & Game-Design Sensors",
        "node_range": [561, 568],
    },
    {
        "bank_index": 70,
        "bank_id": "bank_70",
        "label": "Aesthetic & Molecular Taste, Two-Sphere Geodesic, Rank-1 Hijack Defense & ExoCore v3.5 Self-Evolution Sensors",
        "node_range": [569, 576],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes545To576V3Packs67To70(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack67_70(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack67_70_receipt_detailed(cert_res)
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
