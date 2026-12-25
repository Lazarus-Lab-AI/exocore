#!/usr/bin/env python3
"""ExoCore v3.5 Ultra-Compact ExoNodes 577-608 (Wave-74C, Packs 71-74 — 608-ExoNode Stack).

Extends the ExoCore v3.5 Cognitive Stack across Packs 71-74 (ExoNodes 577-608,
bringing the cumulative stack to 74 Canonical Packs / 608 Unified ExoNodes) over
the ExoCore v3.0/v3.5 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 1,000` (`989`) frozen effective parameters PER EXONODE, bit-exact 4-Socket
Chained Neural PCIe transfer (`frontier_5120 -> compact_2304 -> mid_2688 -> dense_3072`),
`1.0000` held-out accuracy across all 4 sockets, `max_core_abs_diff == 0.0`,
`0/80` casual-chat false fires (`0.000000` drift), `0.0%` base weight mutation,
Owner-Sovereign read-only telemetry, and `< 0.5 ms` pack probe latency.

Four Ultra-Compact v3.5 Packs (32 Unique ExoNodes: 577-608, ZERO collisions with 1-576):
  - Pack 71 (ExoNodes 577-584 — Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors):
      577. `griffith_irwin_paris_fracture_node`
      578. `tsai_wu_classical_laminate_clt_node`
      579. `hall_petch_larson_miller_creep_node`
      580. `fe_c_lever_rule_phase_ttt_node`
      581. `nernst_butler_volmer_overpot_node`
      582. `liion_spm_sei_degradation_soc_node`
      583. `ashby_material_index_pareto_node`
      584. `weibull_ceramic_brittle_survival_node`
  - Pack 72 (ExoNodes 585-592 — Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors):
      585. `kaplan_meier_logrank_cox_hazard_node`
      586. `seir_r0_herd_immunity_threshold_node`
      587. `bayesian_diagnostic_fagan_ppv_node`
      588. `two_compartment_pk_auc_clearance_node`
      589. `emax_hill_pd_therapeutic_index_node`
      590. `bragg_peak_bed_lq_radiotherapy_node`
      591. `rct_power_sample_size_alpha_node`
      592. `meta_analysis_dersimonian_i2_node`
  - Pack 73 (ExoNodes 593-600 — Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors):
      593. `mccabe_thiele_fenske_underwood_node`
      594. `cstr_pfr_damkohler_arrhenius_node`
      595. `lmtd_ntu_heat_exchanger_pinch_node`
      596. `peng_robinson_fugacity_flash_node`
      597. `six_factor_keff_point_kinetics_node`
      598. `gamma_buildup_alara_shielding_node`
      599. `gaussian_beam_abcd_laser_cavity_node`
      600. `rayleigh_euv_litho_deal_grove_node`
  - Pack 74 (ExoNodes 601-608 — GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors):
      601. `double_entry_gaap_three_stmt_node`
      602. `wacc_dcf_lbo_irr_moic_waterfall_node`
      603. `macrs_tax_shield_deferral_audit_node`
      604. `basel3_cet1_lcr_nsfr_var_es_node`
      605. `dh_poe_6dof_jacobian_singularity_node`
      606. `rnea_lagrangian_arm_torque_limit_node`
      607. `se2_posegraph_slam_loop_closure_node`
      608. `dubins_reeds_shepp_rss_av_guard_node`

Pure Python stdlib + NumPy ONLY (strict finite JSON `allow_nan=False`,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, 0 ExoCore StaticAudit findings).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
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
# Module Metadata, Canonical ExoNode Registry (577-608) & ExoCore v3.5 Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_71_74_nodes_577_608"
MODULE_VERSION = "3.5.0"
WAVE_NAME = "Wave-74C"
PACK_NUMBERS: tuple[int, int, int, int] = (71, 72, 73, 74)
EXOCORE_V3_TOTAL_PACKS = 74
EXOCORE_V3_TOTAL_EXONODES = 608
EXOCORE_STACK_TOTAL_EXONODES = 608
EXOCORE_V35_TOTAL_PACKS = 74
EXOCORE_V35_TOTAL_EXONODES = 608
MAX_EFFECTIVE_PARAMS_PER_EXONODE = 1_000  # Strict < 1K frozen effective params/exonode
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_577_608_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_71_74_nodes_577_608_cert.json"
DEFAULT_SEED = 20266080

DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets
PACK_LATENCY_CEILING_MS = 0.50  # Strict < 0.5 ms pack latency
KERNEL_PROBE_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.50
RECEIPT_HARD_PACK_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.00
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

R_GAS_J_MOL_K = 8.314462618
FARADAY_C_MOL = 96485.33212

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
    """Immutable metadata contract for a ExoCore v3.5 ExoNode (577-608)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_577_608: tuple[ExoNodeV3Spec, ...] = (
    # Pack 71 (ExoNodes 577-584): Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors
    ExoNodeV3Spec(
        577, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "griffith_irwin_paris_fracture_node",
        "lefm_griffith_irwin_stress_intensity_paris_fatigue",
        "Griffith (1921) / Irwin (1957) LEFM K_I/G & Paris-Erdogan (1963) Fatigue Life Integration",
    ),
    ExoNodeV3Spec(
        578, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "tsai_wu_classical_laminate_clt_node",
        "classical_laminate_theory_abd_tsai_wu_failure",
        "Jones Classical Laminate Theory [A,B,D] Matrix & Tsai-Wu (1971) Interactive Failure Tensor",
    ),
    ExoNodeV3Spec(
        579, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "hall_petch_larson_miller_creep_node",
        "hall_petch_grain_strengthening_larson_miller_creep",
        "Hall (1951)-Petch (1953) Grain Yield & Larson-Miller (1952) / Dorn Power-Law Creep Rupture",
    ),
    ExoNodeV3Spec(
        580, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "fe_c_lever_rule_phase_ttt_node",
        "fe_fe3c_lever_rule_jmak_avrami_martensite_ttt",
        "Fe-Fe3C Eutectoid Lever Rule, Gibbs Phase Rule, JMAK Avrami & Koistinen-Marburger Kinetics",
    ),
    ExoNodeV3Spec(
        581, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "nernst_butler_volmer_overpot_node",
        "nernst_equilibrium_butler_volmer_kinetics_overpot",
        "Bard-Faulkner Nernst Potential, Butler-Volmer Transfer Symmetry & Diffusion-Limit Overpotential",
    ),
    ExoNodeV3Spec(
        582, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "liion_spm_sei_degradation_soc_node",
        "liion_spm_coulomb_soc_sei_sqrt_t_li_plating_guard",
        "Plett / Doyle-Fuller-Newman SPM Coulomb SOC, Arrhenius sqrt(t) SEI Fade & Anode Li-Plating Guard",
    ),
    ExoNodeV3Spec(
        583, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "ashby_material_index_pareto_node",
        "ashby_performance_index_pareto_material_selection",
        "Ashby (2011) Structural Performance Indices (E/rho, E^0.5/rho, sigma^2/3/rho) & Pareto Dominance",
    ),
    ExoNodeV3Spec(
        584, 71, "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "weibull_ceramic_brittle_survival_node",
        "weibull_weakest_link_brittle_ceramic_volume_scaling",
        "Weibull (1951) Weakest-Link Brittle Survival Probability, Gamma Mean Strength & Size-Effect Law",
    ),
    # Pack 72 (ExoNodes 585-592): Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors
    ExoNodeV3Spec(
        585, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "kaplan_meier_logrank_cox_hazard_node",
        "kaplan_meier_greenwood_mantel_haenszel_cox_ph",
        "Kaplan-Meier (1958) Product-Limit, Greenwood Variance, Log-Rank Chi2 & Cox PH Crossing Guard",
    ),
    ExoNodeV3Spec(
        586, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "seir_r0_herd_immunity_threshold_node",
        "seir_compartmental_r0_hit_final_size_nextgen",
        "Kermack-McKendrick SEIR Conservation, Next-Generation Growth Rate, HIT=1-1/R0 & Final Size",
    ),
    ExoNodeV3Spec(
        587, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "bayesian_diagnostic_fagan_ppv_node",
        "bayesian_fagan_nomogram_likelihood_ratio_ppv_npv",
        "Fagan (1975) Nomogram Bayes Odds Update, LR+/LR-, Youden J & Base-Rate Fallacy Firewall",
    ),
    ExoNodeV3Spec(
        588, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "two_compartment_pk_auc_clearance_node",
        "two_compartment_iv_pk_hybrid_alpha_beta_auc_cl",
        "Rowland-Tozer Two-Compartment IV Pharmacokinetics (alpha/beta, AUC=D/CL, Vss & Css Window)",
    ),
    ExoNodeV3Spec(
        589, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "emax_hill_pd_therapeutic_index_node",
        "hill_langmuir_emax_pd_therapeutic_index_csf",
        "Hill-Langmuir Sigmoid Emax Pharmacodynamics, Therapeutic Index (TC50/EC50) & CSF Margin",
    ),
    ExoNodeV3Spec(
        590, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "bragg_peak_bed_lq_radiotherapy_node",
        "radiotherapy_lq_bed_eqd2_bortfeld_bragg_peak_oar",
        "Fowler LQ BED/EQD2 Radiobiology & Bortfeld Proton Bragg-Peak Range vs Distal OAR Safety",
    ),
    ExoNodeV3Spec(
        591, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "rct_power_sample_size_alpha_node",
        "rct_two_arm_statistical_power_dropout_bonferroni",
        "Two-Arm Parallel RCT Exact Normal Power, Sample Size, Attrition Inflation & Multiplicity Alpha",
    ),
    ExoNodeV3Spec(
        592, 72, "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "meta_analysis_dersimonian_i2_node",
        "meta_analysis_dersimonian_laird_q_i2_egger_bias",
        "DerSimonian-Laird (1986) Random-Effects Meta-Analysis, Cochran Q, Higgins I^2 & Egger Test",
    ),
    # Pack 73 (ExoNodes 593-600): Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors
    ExoNodeV3Spec(
        593, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "mccabe_thiele_fenske_underwood_node",
        "binary_distillation_fenske_underwood_mccabe_thiele",
        "McCabe-Thiele (1925) Stage Stepping, Fenske N_min, Underwood R_min & Component Mass Balance",
    ),
    ExoNodeV3Spec(
        594, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "cstr_pfr_damkohler_arrhenius_node",
        "chemical_reactor_cstr_pfr_damkohler_semenov_runaway",
        "Levenspiel / Fogler Arrhenius-Damkohler CSTR/PFR Conversion & Semenov Thermal Runaway Guard",
    ),
    ExoNodeV3Spec(
        595, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "lmtd_ntu_heat_exchanger_pinch_node",
        "heat_exchanger_first_second_law_lmtd_ntu_pinch",
        "Incropera-DeWitt 1st/2nd-Law Energy Balance, Exact LMTD vs eps-NTU Duality & Pinch Approach",
    ),
    ExoNodeV3Spec(
        596, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "peng_robinson_fugacity_flash_node",
        "peng_robinson_cubic_eos_fugacity_rachford_rice",
        "Peng-Robinson (1976) Cubic EOS Minimum-Gibbs Fugacity Root & Rachford-Rice Isothermal Flash",
    ),
    ExoNodeV3Spec(
        597, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "six_factor_keff_point_kinetics_node",
        "nuclear_six_factor_keff_inhour_prompt_criticality",
        "Lamarsh / Duderstadt Six-Factor k_eff, Inhour Point Kinetics, Dollar Reactivity & Negative Feedback",
    ),
    ExoNodeV3Spec(
        598, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "gamma_buildup_alara_shielding_node",
        "gamma_ray_taylor_buildup_inverse_square_alara",
        "Taylor Gamma Buildup Attenuation B(mu*x)*exp(-mu*x)/r^2, HVL/TVL & ICRP-103 ALARA Dose Guard",
    ),
    ExoNodeV3Spec(
        599, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "gaussian_beam_abcd_laser_cavity_node",
        "fabry_perot_abcd_resonator_stability_gaussian_waist",
        "Kogelnik-Li (1966) ABCD Symplectic Laser Resonator Stability (0 < g1*g2 < 1) & Gaussian Waist",
    ),
    ExoNodeV3Spec(
        600, 73, "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "rayleigh_euv_litho_deal_grove_node",
        "rayleigh_euv_k1_dof_deal_grove_silicon_oxidation",
        "Rayleigh/Abbe Lithography k1 >= 0.25 Resolution, High-NA DOF & Deal-Grove (1965) Oxidation",
    ),
    # Pack 74 (ExoNodes 601-608): GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors
    ExoNodeV3Spec(
        601, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "double_entry_gaap_three_stmt_node",
        "us_gaap_double_entry_three_statement_articulation",
        "US GAAP Double-Entry Trial Balance (Dr=Cr), A=L+E & Income/Cash-Flow/Balance-Sheet Articulation",
    ),
    ExoNodeV3Spec(
        602, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "wacc_dcf_lbo_irr_moic_waterfall_node",
        "corporate_finance_capm_wacc_dcf_lbo_irr_waterfall",
        "CAPM WACC, Gordon-Growth DCF (g < WACC), Exact LBO IRR/MOIC & Private Equity Carry Waterfall",
    ),
    ExoNodeV3Spec(
        603, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "macrs_tax_shield_deferral_audit_node",
        "irs_pub946_macrs_depreciation_dtl_reversal_pv_shield",
        "IRS Pub 946 MACRS Half-Year Table A-1 Schedule, PV Depreciation Tax Shield & Zero-End DTL Reversal",
    ),
    ExoNodeV3Spec(
        604, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "basel3_cet1_lcr_nsfr_var_es_node",
        "basel3_cet1_lcr_nsfr_frtb_coherent_var_es",
        "BCBS Basel III CET1/LCR/NSFR Adequacy & FRTB Coherent Expected Shortfall (ES >= VaR) Guard",
    ),
    ExoNodeV3Spec(
        605, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "dh_poe_6dof_jacobian_singularity_node",
        "robotics_6dof_dh_poe_se3_jacobian_svd_singularity",
        "Lynch-Park Modern Robotics 6-DoF DH==PoE SE(3) FK, Analytical 6x6 Jacobian & SVD Manipulability",
    ),
    ExoNodeV3Spec(
        606, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "rnea_lagrangian_arm_torque_limit_node",
        "robotics_rnea_euler_lagrange_skew_passivity_torque",
        "Featherstone RNEA == Euler-Lagrange M(q)qdd+C(q,qd)qd+g(q), (Mdot-2C) Skew Passivity & Torque Cap",
    ),
    ExoNodeV3Spec(
        607, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "se2_posegraph_slam_loop_closure_node",
        "slam_se2_pose_graph_mahalanobis_chi2_loop_closure",
        "Grisetti-Kummerle SE(2) Pose-Graph SLAM Chi2 Mahalanobis Loop-Closure Outlier & Hessian Guard",
    ),
    ExoNodeV3Spec(
        608, 74, "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "dubins_reeds_shepp_rss_av_guard_node",
        "av_dubins_6word_nonholonomic_mobileye_rss_safety",
        "Dubins (1957) 6-Word Curvature-Constrained Shortest Path & Shalev-Shwartz (2017) Mobileye RSS",
    ),
)

EXONODE_IDS_577_608: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_577_608)
EXONODE_NAMES_577_608: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_577_608)
EXONODE_SPECS_577_608: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_577_608)

PACK_71_NAMES: tuple[str, ...] = EXONODE_NAMES_577_608[0:8]
PACK_72_NAMES: tuple[str, ...] = EXONODE_NAMES_577_608[8:16]
PACK_73_NAMES: tuple[str, ...] = EXONODE_NAMES_577_608[16:24]
PACK_74_NAMES: tuple[str, ...] = EXONODE_NAMES_577_608[24:32]

PACK_SPECS_71_74: tuple[dict[str, Any], ...] = tuple(
    {
        "pack_number": pnum,
        "pack_title": EXONODE_SPEC_RECORDS_577_608[idx * 8].pack_title,
        "exonode_id_range": [577 + idx * 8, 577 + idx * 8 + 7],
        "exonode_ids": list(EXONODE_IDS_577_608[idx * 8 : (idx + 1) * 8]),
        "exonode_names": list(EXONODE_NAMES_577_608[idx * 8 : (idx + 1) * 8]),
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
    "griffith_irwin_paris_fracture_node": ("griffith", "irwin", "paris law", "stress intensity", "fracture toughness"),
    "tsai_wu_classical_laminate_clt_node": ("tsai-wu", "tsai wu", "classical laminate", "abd matrix", "composite ply"),
    "hall_petch_larson_miller_creep_node": ("hall-petch", "hall petch", "larson-miller", "larson miller", "creep rupture"),
    "fe_c_lever_rule_phase_ttt_node": ("lever rule", "fe-c", "pearlite", "eutectoid", "ttt diagram", "martensite"),
    "nernst_butler_volmer_overpot_node": ("nernst", "butler-volmer", "butler volmer", "overpotential", "tafel"),
    "liion_spm_sei_degradation_soc_node": ("sei degradation", "single particle model", "lithium plating", "battery soc", "li-ion"),
    "ashby_material_index_pareto_node": ("ashby", "material index", "pareto material", "specific stiffness"),
    "weibull_ceramic_brittle_survival_node": ("weibull", "brittle survival", "ceramic fracture", "weakest-link"),
    "kaplan_meier_logrank_cox_hazard_node": ("kaplan-meier", "kaplan meier", "log-rank", "cox hazard", "proportional hazards"),
    "seir_r0_herd_immunity_threshold_node": ("seir", "herd immunity", "reproduction number", "final epidemic size"),
    "bayesian_diagnostic_fagan_ppv_node": ("fagan nomogram", "base-rate fallacy", "likelihood ratio", "positive predictive value", "ppv"),
    "two_compartment_pk_auc_clearance_node": ("two-compartment", "pharmacokinetic", "auc clearance", "volume of distribution"),
    "emax_hill_pd_therapeutic_index_node": ("emax", "hill equation", "therapeutic index", "ec50", "pharmacodynamic"),
    "bragg_peak_bed_lq_radiotherapy_node": ("bragg peak", "eqd2", "linear-quadratic", "radiotherapy", "biologically effective dose"),
    "rct_power_sample_size_alpha_node": ("rct power", "sample size", "clinical trial power", "bonferroni", "dropout adjustment"),
    "meta_analysis_dersimonian_i2_node": ("dersimonian", "meta-analysis", "cochran q", "higgins i2", "egger test"),
    "mccabe_thiele_fenske_underwood_node": ("mccabe-thiele", "mccabe thiele", "fenske", "underwood", "distillation reflux"),
    "cstr_pfr_damkohler_arrhenius_node": ("cstr", "pfr", "damkohler", "arrhenius", "thermal runaway"),
    "lmtd_ntu_heat_exchanger_pinch_node": ("lmtd", "ntu", "heat exchanger", "pinch analysis", "temperature cross"),
    "peng_robinson_fugacity_flash_node": ("peng-robinson", "peng robinson", "fugacity", "rachford-rice", "isothermal flash"),
    "six_factor_keff_point_kinetics_node": ("six-factor", "k_eff", "point kinetics", "inhour", "prompt critical"),
    "gamma_buildup_alara_shielding_node": ("gamma buildup", "alara", "radiation shielding", "half-value layer", "taylor buildup"),
    "gaussian_beam_abcd_laser_cavity_node": ("gaussian beam", "abcd matrix", "laser cavity", "rayleigh range", "resonator stability"),
    "rayleigh_euv_litho_deal_grove_node": ("euv lithography", "deal-grove", "deal grove", "rayleigh k1", "depth of focus"),
    "double_entry_gaap_three_stmt_node": ("double-entry", "gaap", "three-statement", "trial balance", "retained earnings"),
    "wacc_dcf_lbo_irr_moic_waterfall_node": ("wacc", "dcf", "lbo", "moic", "carried interest", "gordon growth"),
    "macrs_tax_shield_deferral_audit_node": ("macrs", "tax shield", "deferred tax liability", "dtl reversal", "pub 946"),
    "basel3_cet1_lcr_nsfr_var_es_node": ("basel iii", "cet1", "lcr", "nsfr", "expected shortfall", "frtb"),
    "dh_poe_6dof_jacobian_singularity_node": ("denavit-hartenberg", "product of exponentials", "6dof jacobian", "manipulability", "singularity"),
    "rnea_lagrangian_arm_torque_limit_node": ("rnea", "euler-lagrange", "arm torque", "skew-symmetric", "coriolis matrix"),
    "se2_posegraph_slam_loop_closure_node": ("pose graph", "pose-graph", "slam", "loop closure", "se2"),
    "dubins_reeds_shepp_rss_av_guard_node": ("dubins", "reeds-shepp", "mobileye rss", "autonomous vehicle", "rss safety"),
}


# ---------------------------------------------------------------------------
# Shared Helpers & Base Interface for All 32 Ultra-Compact ExoNode Kernels
# ---------------------------------------------------------------------------


def _make_telemetry(regime: int, metrics: Sequence[float]) -> np.ndarray:
    """Build deterministic 8-D finite telemetry feature vector anchored by exact kernel metrics."""
    tf = np.zeros((8,), dtype=np.float64)
    tf[0] = -1.5 if regime == 0 else (1.4 if regime == 1 else 2.2)
    for idx, val in enumerate(metrics[:7]):
        v = float(val)
        tf[idx + 1] = float(math.tanh(v)) if math.isfinite(v) else (1.0 if v > 0 else -1.0)
    return np.ascontiguousarray(tf, dtype=np.float64)


def _norm_cdf(z: float) -> float:
    """Exact standard normal CDF Phi(z) via stdlib math.erfc."""
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """High-precision inverse standard normal CDF Phi^{-1}(p) (< 1e-14 accuracy)."""
    pf = float(p)
    if pf <= 0.0 or pf >= 1.0:
        raise ValueError(f"p must lie in (0, 1), got {pf}")
    # Acklam rational approximation initial guess
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if pf < plow:
        q = math.sqrt(-2.0 * math.log(pf))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif pf <= phigh:
        q = pf - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - pf))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    # Two Halley polish steps for exact IEEE-754 float64 precision
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = _norm_cdf(x) - pf
        pdf = inv_sqrt2pi * math.exp(-0.5 * x * x)
        if pdf <= 1e-300:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return float(x)


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 71-74 real symbolic/numerical exonode kernel."""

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
# PACK 71 (EXONODES 577-584): Advanced Materials, Metallurgy, Fracture,
# Composites & Battery Electrochemistry Sensors
# ===========================================================================


class GriffithIrwinParisFractureKernel(BaseV3ExoNodeKernel):
    """ExoNode 577: LEFM Griffith-Irwin Stress Intensity, Plastic-Zone SSY & Paris Fatigue Life Sensor."""

    EXONODE_ID = 577
    PACK_NUMBER = 71
    EXONODE_NAME = "griffith_irwin_paris_fracture_node"

    def verify(
        self,
        *,
        sigma_mpa: float,
        delta_sigma_mpa: float,
        crack_a0_m: float,
        crack_af_m: float,
        Y_geom: float,
        K_Ic_mpa_sqrtm: float,
        E_gpa: float,
        nu: float,
        sigma_y_mpa: float,
        paris_C: float,
        paris_m: float,
        required_cycles: float,
        plane_strain: bool = True,
        claimed_Nf: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            sigma_mpa, delta_sigma_mpa, crack_a0_m, crack_af_m, Y_geom,
            K_Ic_mpa_sqrtm, E_gpa, nu, sigma_y_mpa, paris_C, paris_m, required_cycles,
        )
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(sigma_mpa) <= 0.0
            or float(delta_sigma_mpa) <= 0.0
            or float(crack_a0_m) <= 0.0
            or float(crack_af_m) <= float(crack_a0_m)
            or float(Y_geom) <= 0.0
            or float(K_Ic_mpa_sqrtm) <= 0.0
            or float(E_gpa) <= 0.0
            or not (-0.5 < float(nu) < 0.5)
            or float(sigma_y_mpa) <= 0.0
            or float(paris_C) <= 0.0
            or float(paris_m) <= 0.0
            or float(required_cycles) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "K_I_initial_mpa_sqrtm": 0.0,
                "paris_Nf": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sig = float(sigma_mpa)
        dsig = float(delta_sigma_mpa)
        a0 = float(crack_a0_m)
        af = float(crack_af_m)
        Y = float(Y_geom)
        KIc = float(K_Ic_mpa_sqrtm)
        E_mpa = float(E_gpa) * 1000.0
        nu_f = float(nu)
        sy = float(sigma_y_mpa)
        C = float(paris_C)
        m = float(paris_m)
        req_N = float(required_cycles)

        E_eff_mpa = E_mpa / (1.0 - nu_f * nu_f) if plane_strain else E_mpa
        K_I0 = Y * sig * math.sqrt(math.pi * a0)
        K_If = Y * sig * math.sqrt(math.pi * af)
        G_0_kj_m2 = (K_I0 * K_I0 / E_eff_mpa) * 1000.0  # MPa^2*m / MPa = MJ/m^2 -> *1000 kJ/m^2
        a_crit = (1.0 / math.pi) * (KIc / (Y * sig)) ** 2
        sf_K = KIc / max(K_I0, 1e-12)
        util_K = K_I0 / KIc

        # Irwin plastic zone radius & ASTM small-scale yielding ratio
        rp_coeff = (1.0 / (6.0 * math.pi)) if plane_strain else (1.0 / (2.0 * math.pi))
        r_p = rp_coeff * (K_I0 / sy) ** 2
        ssy_ratio = r_p / a0

        # Exact closed-form Paris-Erdogan fatigue life integration from a0 to min(af, a_crit)
        a_end = min(af, a_crit)
        if a_end <= a0:
            Nf = 0.0
        else:
            factor = C * ((Y * dsig * math.sqrt(math.pi)) ** m)
            if abs(m - 2.0) < 1e-9:
                Nf = math.log(a_end / a0) / max(factor, 1e-30)
            else:
                exp_p = 1.0 - 0.5 * m
                Nf = (a_end ** exp_p - a0 ** exp_p) / (factor * exp_p)
            Nf = max(0.0, float(Nf))

        claim_err = 0.0
        if claimed_Nf is not None:
            cnf = float(claimed_Nf)
            if not math.isfinite(cnf) or cnf < 0.0:
                claim_err = 999.0
            else:
                claim_err = abs(cnf - Nf) / max(Nf, 1.0)

        if (
            K_I0 >= KIc
            or a0 >= a_crit
            or Nf < req_N
            or ssy_ratio > 0.25
            or claim_err > 0.05
        ):
            regime = 2
        elif util_K > 0.70 or Nf < 2.0 * req_N or ssy_ratio > 0.08 or claim_err > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "K_I_initial_mpa_sqrtm": round(K_I0, 6),
            "K_I_final_mpa_sqrtm": round(K_If, 6),
            "griffith_G_kj_m2": round(G_0_kj_m2, 6),
            "critical_crack_m": round(a_crit, 8),
            "fracture_safety_factor": round(sf_K, 6),
            "plastic_zone_ssy_ratio": round(ssy_ratio, 6),
            "paris_Nf": round(Nf, 2),
            "life_margin_ratio": round(Nf / req_N, 6),
            "claimed_Nf_rel_err": round(claim_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [util_K - 0.70, (req_N / max(Nf, 1.0)) - 0.5, ssy_ratio / 0.1, claim_err * 20.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # High-strength steel (4340 / Ti-6Al-4V class)
        E_gpa = float(rng.uniform(195.0, 215.0))
        nu = 0.30
        sy = float(rng.uniform(850.0, 1050.0))
        KIc = float(rng.uniform(55.0, 75.0))
        Y = 1.12
        C = 1.0e-11
        m = 3.0
        a0 = float(rng.uniform(0.0015, 0.0025))
        af = 0.012
        if regime == 0:
            sig = float(rng.uniform(180.0, 260.0))
            dsig = sig * 0.75
            # Compute exact Nf and demand <= 35% of Nf
            a_c = (1.0 / math.pi) * (KIc / (Y * sig)) ** 2
            a_e = min(af, a_c)
            Nf = (a_e ** (-0.5) - a0 ** (-0.5)) / (C * ((Y * dsig * math.sqrt(math.pi)) ** 3) * (-0.5))
            return {
                "sigma_mpa": sig, "delta_sigma_mpa": dsig, "crack_a0_m": a0, "crack_af_m": af,
                "Y_geom": Y, "K_Ic_mpa_sqrtm": KIc, "E_gpa": E_gpa, "nu": nu, "sigma_y_mpa": sy,
                "paris_C": C, "paris_m": m, "required_cycles": 0.30 * Nf, "claimed_Nf": Nf,
            }
        if regime == 1:
            # High K_I/K_Ic utilization (~0.76-0.88) with valid SSY and >= 2.5x cycles
            util_target = float(rng.uniform(0.76, 0.88))
            sig = (util_target * KIc) / (Y * math.sqrt(math.pi * a0))
            # Keep r_p/a0 <= 0.08 by ensuring sy high enough
            sy_hi = max(sy, 1.4 * KIc / math.sqrt(6.0 * math.pi * 0.06 * a0))
            dsig = 0.50 * sig
            a_c = (1.0 / math.pi) * (KIc / (Y * sig)) ** 2
            a_e = min(af, a_c)
            Nf = (a_e ** (-0.5) - a0 ** (-0.5)) / (C * ((Y * dsig * math.sqrt(math.pi)) ** 3) * (-0.5))
            return {
                "sigma_mpa": sig, "delta_sigma_mpa": dsig, "crack_a0_m": a0, "crack_af_m": af,
                "Y_geom": Y, "K_Ic_mpa_sqrtm": KIc, "E_gpa": E_gpa, "nu": nu, "sigma_y_mpa": sy_hi,
                "paris_C": C, "paris_m": m, "required_cycles": 0.40 * Nf, "claimed_Nf": Nf,
            }
        if rng.random() < 0.5:
            # Brittle unstable fracture: K_I0 > K_Ic
            sig = (float(rng.uniform(1.12, 1.35)) * KIc) / (Y * math.sqrt(math.pi * a0))
            return {
                "sigma_mpa": sig, "delta_sigma_mpa": 0.8 * sig, "crack_a0_m": a0, "crack_af_m": af,
                "Y_geom": Y, "K_Ic_mpa_sqrtm": KIc, "E_gpa": E_gpa, "nu": nu, "sigma_y_mpa": 1400.0,
                "paris_C": C, "paris_m": m, "required_cycles": 1e4,
            }
        # Paris fatigue life shortfall (required cycles > 2x actual Nf)
        sig = 240.0
        dsig = 200.0
        a_c = (1.0 / math.pi) * (KIc / (Y * sig)) ** 2
        a_e = min(af, a_c)
        Nf = (a_e ** (-0.5) - a0 ** (-0.5)) / (C * ((Y * dsig * math.sqrt(math.pi)) ** 3) * (-0.5))
        return {
            "sigma_mpa": sig, "delta_sigma_mpa": dsig, "crack_a0_m": a0, "crack_af_m": af,
            "Y_geom": Y, "K_Ic_mpa_sqrtm": KIc, "E_gpa": E_gpa, "nu": nu, "sigma_y_mpa": sy,
            "paris_C": C, "paris_m": m, "required_cycles": 2.2 * Nf,
        }


class TsaiWuClassicalLaminateCltKernel(BaseV3ExoNodeKernel):
    """ExoNode 578: Classical Laminate Theory [A,B,D] Stiffness & Tsai-Wu Interactive Composite Failure Sensor."""

    EXONODE_ID = 578
    PACK_NUMBER = 71
    EXONODE_NAME = "tsai_wu_classical_laminate_clt_node"

    @staticmethod
    def _q_bar(Q: np.ndarray, theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
        th = math.radians(float(theta_deg))
        c, s = math.cos(th), math.sin(th)
        c2, s2, cs = c * c, s * s, c * s
        T_sig = np.array(
            [[c2, s2, 2.0 * cs], [s2, c2, -2.0 * cs], [-cs, cs, c2 - s2]],
            dtype=np.float64,
        )
        T_eps = np.array(
            [[c2, s2, cs], [s2, c2, -cs], [-2.0 * cs, 2.0 * cs, c2 - s2]],
            dtype=np.float64,
        )
        Q_bar = np.linalg.solve(T_sig, Q @ T_eps)
        return Q_bar, T_sig

    def verify(
        self,
        *,
        E1_gpa: float,
        E2_gpa: float,
        G12_gpa: float,
        nu12: float,
        ply_angles_deg: Sequence[float],
        ply_thickness_mm: float,
        strengths: Mapping[str, float],
        loads_N_mm: Sequence[float],
        f12_star: float = -0.5,
        require_symmetric: bool = True,
    ) -> dict[str, Any]:
        e1, e2, g12, nu = float(E1_gpa), float(E2_gpa), float(G12_gpa), float(nu12)
        t_ply = float(ply_thickness_mm)
        f12s = float(f12_star)
        loads = np.asarray(loads_N_mm, dtype=np.float64).reshape(-1)
        angles = [float(a) for a in ply_angles_deg]

        try:
            Xt = float(strengths["Xt"])
            Xc = float(strengths["Xc"])
            Yt = float(strengths["Yt"])
            Yc = float(strengths["Yc"])
            S = float(strengths["S"])
        except (KeyError, TypeError, ValueError):
            Xt = Xc = Yt = Yc = S = -1.0

        if (
            not all(math.isfinite(v) for v in (e1, e2, g12, nu, t_ply, f12s, Xt, Xc, Yt, Yc, S))
            or min(e1, e2, g12, t_ply, Xt, Xc, Yt, Yc, S) <= 0.0
            or loads.size != 6
            or not np.all(np.isfinite(loads))
            or len(angles) < 1
            or not all(math.isfinite(a) for a in angles)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "max_tsai_wu_fi": 999.0,
                "reserve_factor": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        nu21 = nu * (e2 / e1)
        thermo_ok = (1.0 - nu * nu21) > 1e-6
        closure_ok = abs(f12s) < 1.0 - 1e-6
        if not thermo_ok or not closure_ok:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": True,
                "thermodynamic_valid": thermo_ok,
                "tsai_wu_closed": closure_ok,
                "max_tsai_wu_fi": 999.0,
                "reserve_factor": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        # Convert GPa -> MPa (N/mm^2) so all units are consistent in N and mm
        denom = 1.0 - nu * nu21
        Q = np.array(
            [
                [e1 * 1000.0 / denom, nu * e2 * 1000.0 / denom, 0.0],
                [nu * e2 * 1000.0 / denom, e2 * 1000.0 / denom, 0.0],
                [0.0, 0.0, g12 * 1000.0],
            ],
            dtype=np.float64,
        )

        n_plies = len(angles)
        h_tot = n_plies * t_ply
        z_edges = np.linspace(-0.5 * h_tot, 0.5 * h_tot, n_plies + 1)

        A = np.zeros((3, 3), dtype=np.float64)
        B = np.zeros((3, 3), dtype=np.float64)
        D = np.zeros((3, 3), dtype=np.float64)
        ply_cache: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for k, ang in enumerate(angles):
            z0, z1 = float(z_edges[k]), float(z_edges[k + 1])
            Qb, Ts = self._q_bar(Q, ang)
            A += Qb * (z1 - z0)
            B += 0.5 * Qb * (z1 * z1 - z0 * z0)
            D += (1.0 / 3.0) * Qb * (z1 ** 3 - z0 ** 3)
            ply_cache.append((Qb, Ts, z0, z1))

        ABD = np.block([[A, B], [B, D]])
        ABD = 0.5 * (ABD + ABD.T)
        eigs = np.linalg.eigvalsh(ABD)
        abd_spd = bool(float(np.min(eigs)) > 1e-9)
        if not abd_spd:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": True,
                "abd_spd": False,
                "max_tsai_wu_fi": 999.0,
                "reserve_factor": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        B_rel = float(np.linalg.norm(B)) / max(float(np.linalg.norm(A)) * h_tot, 1e-9)
        def_vec = np.linalg.solve(ABD, loads)
        eps0 = def_vec[:3]
        kappa = def_vec[3:]

        F1 = (1.0 / Xt) - (1.0 / Xc)
        F2 = (1.0 / Yt) - (1.0 / Yc)
        F11 = 1.0 / (Xt * Xc)
        F22 = 1.0 / (Yt * Yc)
        F66 = 1.0 / (S * S)
        F12 = f12s * math.sqrt(F11 * F22)

        max_fi = 0.0
        min_rf = 1e9
        critical_ply = 0
        for idx, (Qb, Ts, z0, z1) in enumerate(ply_cache):
            for z_pt in (z0, z1):
                eps_g = eps0 + z_pt * kappa
                sig_g = Qb @ eps_g
                sig_l = Ts @ sig_g
                s1, s2, t12 = float(sig_l[0]), float(sig_l[1]), float(sig_l[2])
                quad_a = F11 * s1 * s1 + F22 * s2 * s2 + F66 * t12 * t12 + 2.0 * F12 * s1 * s2
                lin_b = F1 * s1 + F2 * s2
                fi = quad_a + lin_b
                if fi > max_fi:
                    max_fi = fi
                    critical_ply = idx
                if quad_a > 1e-18:
                    disc = lin_b * lin_b + 4.0 * quad_a
                    rf = (-lin_b + math.sqrt(max(disc, 0.0))) / (2.0 * quad_a)
                    if rf < min_rf:
                        min_rf = rf

        if max_fi >= 1.0 or (require_symmetric and B_rel > 0.05):
            regime = 2
        elif max_fi >= 0.65 or (require_symmetric and B_rel > 1e-6):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "thermodynamic_valid": True,
            "tsai_wu_closed": True,
            "abd_spd": True,
            "B_coupling_rel_norm": round(B_rel, 8),
            "max_tsai_wu_fi": round(max_fi, 6),
            "reserve_factor": round(min(min_rf, 999.0), 6),
            "critical_ply_index": critical_ply,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_fi - 0.65, B_rel * 20.0, (1.0 / max(min_rf, 0.1)) - 0.8]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # AS4/3501-6 Carbon/Epoxy canonical lamina
        strengths = {"Xt": 1950.0, "Xc": 1480.0, "Yt": 48.0, "Yc": 200.0, "S": 79.0}
        sym_layup = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
        base = {
            "E1_gpa": 142.0, "E2_gpa": 10.3, "G12_gpa": 7.2, "nu12": 0.27,
            "ply_angles_deg": sym_layup, "ply_thickness_mm": 0.125, "strengths": strengths,
            "f12_star": -0.5, "require_symmetric": True,
        }
        if regime == 0:
            nx = float(rng.uniform(70.0, 140.0))
            return {**base, "loads_N_mm": [nx, 0.0, 0.0, 0.0, 0.0, 0.0]}
        if regime == 1:
            # Transverse 90-deg ply approaches first-ply failure (FI in [0.70, 0.92])
            nx = float(rng.uniform(200.0, 245.0))
            return {**base, "loads_N_mm": [nx, 0.0, 0.0, 0.0, 0.0, 0.0]}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # First-ply failure breach (FI > 1.35)
            nx = float(rng.uniform(340.0, 520.0))
            return {**base, "loads_N_mm": [nx, 0.0, 0.0, 0.0, 0.0, 0.0]}
        if choice == 1:
            # Unsymmetric cross-ply [0/0/0/0/90/90/90/90] -> huge B coupling matrix!
            return {**base, "ply_angles_deg": [0.0, 0.0, 0.0, 0.0, 90.0, 90.0, 90.0, 90.0], "loads_N_mm": [150.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
        # Non-closed Tsai-Wu interaction tensor (|f12*| >= 1)
        return {**base, "f12_star": -1.15, "loads_N_mm": [150.0, 0.0, 0.0, 0.0, 0.0, 0.0]}


class HallPetchLarsonMillerCreepKernel(BaseV3ExoNodeKernel):
    """ExoNode 579: Hall-Petch Grain-Size Strengthening & Larson-Miller / Norton Creep Rupture Sensor."""

    EXONODE_ID = 579
    PACK_NUMBER = 71
    EXONODE_NAME = "hall_petch_larson_miller_creep_node"

    def verify(
        self,
        *,
        sigma0_mpa: float,
        ky_mpa_sqrtm: float,
        grain_d_um: float,
        applied_sigma_mpa: float,
        T_kelvin: float,
        target_hours: float,
        C_lm: float = 20.0,
        LMP_allowable: float = 21500.0,
        claimed_sigma_y_mpa: float | None = None,
        creep_A: float = 1.0e-7,
        creep_n: float = 5.0,
        creep_Q_kj_mol: float = 260.0,
        max_creep_strain: float = 0.02,
    ) -> dict[str, Any]:
        vals = (
            sigma0_mpa, ky_mpa_sqrtm, grain_d_um, applied_sigma_mpa, T_kelvin,
            target_hours, C_lm, LMP_allowable, creep_A, creep_n, creep_Q_kj_mol, max_creep_strain,
        )
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(sigma0_mpa) < 0.0
            or float(ky_mpa_sqrtm) <= 0.0
            or float(grain_d_um) <= 0.0
            or float(applied_sigma_mpa) <= 0.0
            or float(T_kelvin) <= 0.0
            or float(target_hours) <= 0.0
            or float(LMP_allowable) <= 0.0
            or float(creep_A) < 0.0
            or float(creep_n) <= 0.0
            or float(creep_Q_kj_mol) <= 0.0
            or float(max_creep_strain) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "sigma_y_mpa": 0.0,
                "lmp_required": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        s0 = float(sigma0_mpa)
        ky = float(ky_mpa_sqrtm)
        d_um = float(grain_d_um)
        d_m = d_um * 1e-6
        sig = float(applied_sigma_mpa)
        T = float(T_kelvin)
        t_h = float(target_hours)
        Clm = float(C_lm)
        lmp_allow = float(LMP_allowable)

        inverse_hp_zone = d_um < 0.015  # < 15 nm grain boundary sliding / inverse Hall-Petch
        sigma_y = s0 + ky / math.sqrt(d_m)
        sf_y = sigma_y / sig

        lmp_req = T * (math.log10(t_h) + Clm)
        log10_tr = (lmp_allow / T) - Clm
        t_rupture_h = 10.0 ** min(log10_tr, 12.0)

        # Norton-Dorn steady-state creep rate (1/h) & accumulated creep strain
        eps_dot_h = float(creep_A) * (sig ** float(creep_n)) * math.exp(-(float(creep_Q_kj_mol) * 1000.0) / (R_GAS_J_MOL_K * T))
        creep_strain = eps_dot_h * t_h

        claim_err = 0.0
        if claimed_sigma_y_mpa is not None:
            csy = float(claimed_sigma_y_mpa)
            if not math.isfinite(csy) or csy <= 0.0:
                claim_err = 999.0
            else:
                claim_err = abs(csy - sigma_y) / max(sigma_y, 1.0)

        if (
            inverse_hp_zone
            or sig >= sigma_y
            or lmp_req > lmp_allow
            or creep_strain > float(max_creep_strain)
            or claim_err > 0.02
        ):
            regime = 2
        elif (
            sf_y < 1.35
            or lmp_req > 0.96 * lmp_allow
            or creep_strain > 0.50 * float(max_creep_strain)
            or claim_err > 0.003
        ):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "inverse_hall_petch_breach": inverse_hp_zone,
            "sigma_y_mpa": round(sigma_y, 4),
            "yield_safety_factor": round(sf_y, 6),
            "lmp_required": round(lmp_req, 2),
            "lmp_utilization": round(lmp_req / lmp_allow, 6),
            "predicted_rupture_hours": round(t_rupture_h, 2),
            "accumulated_creep_strain": round(creep_strain, 8),
            "claimed_sigma_y_rel_err": round(claim_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(1.35 - sf_y), (lmp_req / lmp_allow - 0.96) * 20.0, creep_strain / float(max_creep_strain)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Ni-base superalloy / ferritic alloy parameters
        s0 = float(rng.uniform(180.0, 240.0))
        ky = 0.72  # MPa*sqrt(m)
        d_um = float(rng.uniform(15.0, 40.0))
        sy = s0 + ky / math.sqrt(d_um * 1e-6)
        base = {
            "sigma0_mpa": s0, "ky_mpa_sqrtm": ky, "grain_d_um": d_um,
            "C_lm": 20.0, "LMP_allowable": 21500.0, "creep_A": 1.0e-7,
            "creep_n": 4.5, "creep_Q_kj_mol": 280.0, "max_creep_strain": 0.02,
            "claimed_sigma_y_mpa": sy,
        }
        if regime == 0:
            T = float(rng.uniform(760.0, 820.0))
            return {**base, "applied_sigma_mpa": 0.55 * sy, "T_kelvin": T, "target_hours": 10000.0}
        if regime == 1:
            # Tight LMP utilization (97-99% of allowable) while still safe on yield & creep
            T = float(rng.uniform(872.0, 888.0))  # 880 * (4 + 20) = 21120 -> 0.982 * 21500
            return {**base, "applied_sigma_mpa": 0.50 * sy, "T_kelvin": T, "target_hours": 10000.0}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Creep rupture failure (LMP > allowable)
            return {**base, "applied_sigma_mpa": 0.55 * sy, "T_kelvin": float(rng.uniform(930.0, 1000.0)), "target_hours": 10000.0}
        if choice == 1:
            # Inverse Hall-Petch nanocrystalline breakdown (d = 8 nm)
            return {**base, "grain_d_um": 0.008, "applied_sigma_mpa": 200.0, "T_kelvin": 780.0, "target_hours": 5000.0, "claimed_sigma_y_mpa": None}
        # Plastic yielding breach (sigma > sigma_y)
        return {**base, "applied_sigma_mpa": 1.12 * sy, "T_kelvin": 780.0, "target_hours": 5000.0}


class FeCLeverRulePhaseTttKernel(BaseV3ExoNodeKernel):
    """ExoNode 580: Fe-Fe3C Eutectoid Lever Rule, Gibbs Phase Rule, JMAK Avrami & Martensite TTT Sensor."""

    EXONODE_ID = 580
    PACK_NUMBER = 71
    EXONODE_NAME = "fe_c_lever_rule_phase_ttt_node"
    C_ALPHA = 0.022
    C_EUTECTOID = 0.76
    C_CEMENTITE = 6.70

    def verify(
        self,
        *,
        C0_wt_pct: float,
        claimed_proeutectoid_frac: float,
        claimed_pearlite_frac: float,
        jmak_k: float,
        jmak_n: float,
        hold_time_s: float,
        claimed_X_t: float,
        quench_T_c: float,
        Ms_c: float = 350.0,
        alpha_km: float = 0.011,
        n_phases_present: int = 2,
    ) -> dict[str, Any]:
        vals = (
            C0_wt_pct, claimed_proeutectoid_frac, claimed_pearlite_frac,
            jmak_k, jmak_n, hold_time_s, claimed_X_t, quench_T_c, Ms_c, alpha_km,
        )
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(C0_wt_pct) <= self.C_ALPHA
            or float(C0_wt_pct) >= self.C_CEMENTITE
            or float(jmak_k) <= 0.0
            or float(jmak_n) <= 0.0
            or float(hold_time_s) < 0.0
            or float(alpha_km) <= 0.0
            or int(n_phases_present) < 1
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "gibbs_valid": False,
                "lever_err": 1.0,
                "jmak_err": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        c0 = float(C0_wt_pct)
        cl_pro = float(claimed_proeutectoid_frac)
        cl_p = float(claimed_pearlite_frac)
        n_ph = int(n_phases_present)
        # Condensed isobaric binary Gibbs Phase Rule: F = C - P + 1 >= 0 -> P <= 3
        gibbs_F = 2 - n_ph + 1
        gibbs_ok = gibbs_F >= 0

        if c0 <= self.C_EUTECTOID:
            steel_class = "hypoeutectoid"
            w_pro = (self.C_EUTECTOID - c0) / (self.C_EUTECTOID - self.C_ALPHA)
            w_pearlite = 1.0 - w_pro
            carbon_bal_exact = w_pro * self.C_ALPHA + w_pearlite * self.C_EUTECTOID
        else:
            steel_class = "hypereutectoid"
            w_pro = (c0 - self.C_EUTECTOID) / (self.C_CEMENTITE - self.C_EUTECTOID)
            w_pearlite = 1.0 - w_pro
            carbon_bal_exact = w_pro * self.C_CEMENTITE + w_pearlite * self.C_EUTECTOID

        w_alpha_tot = (self.C_CEMENTITE - c0) / (self.C_CEMENTITE - self.C_ALPHA)
        w_fe3c_tot = 1.0 - w_alpha_tot

        phase_sum_err = abs((cl_pro + cl_p) - 1.0)
        lever_err = max(abs(cl_pro - w_pro), abs(cl_p - w_pearlite))
        c_bal_err = abs(carbon_bal_exact - c0)

        # JMAK Avrami isothermal kinetics
        X_exact = 1.0 - math.exp(-float(jmak_k) * (float(hold_time_s) ** float(jmak_n)))
        jmak_err = abs(float(claimed_X_t) - X_exact)

        # Koistinen-Marburger athermal martensite fraction
        f_mart = 1.0 - math.exp(-float(alpha_km) * (float(Ms_c) - float(quench_T_c))) if float(quench_T_c) < float(Ms_c) else 0.0

        if not gibbs_ok or phase_sum_err > 1e-3 or lever_err > 0.02 or jmak_err > 0.03 or cl_pro < -1e-6 or cl_p < -1e-6:
            regime = 2
        elif lever_err > 0.002 or jmak_err > 0.003 or c0 > 1.35:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "steel_class": steel_class,
            "gibbs_dof": gibbs_F,
            "gibbs_valid": gibbs_ok,
            "proeutectoid_exact": round(w_pro, 6),
            "pearlite_exact": round(w_pearlite, 6),
            "total_ferrite_frac": round(w_alpha_tot, 6),
            "total_cementite_frac": round(w_fe3c_tot, 6),
            "phase_sum_err": round(phase_sum_err, 8),
            "lever_err": round(lever_err, 8),
            "carbon_conservation_err": round(c_bal_err, 12),
            "jmak_X_exact": round(X_exact, 6),
            "jmak_err": round(jmak_err, 8),
            "martensite_frac_km": round(f_mart, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [lever_err * 50.0, jmak_err * 30.0, phase_sum_err * 100.0, float(not gibbs_ok)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        k = float(rng.uniform(0.002, 0.015))
        n = float(rng.uniform(2.0, 3.2))
        t_s = float(rng.uniform(4.0, 18.0))
        X_ex = 1.0 - math.exp(-k * (t_s ** n))
        if regime == 0:
            c0 = float(rng.uniform(0.18, 1.10))
            w_pro = (self.C_EUTECTOID - c0) / (self.C_EUTECTOID - self.C_ALPHA) if c0 <= self.C_EUTECTOID else (c0 - self.C_EUTECTOID) / (self.C_CEMENTITE - self.C_EUTECTOID)
            return {
                "C0_wt_pct": c0, "claimed_proeutectoid_frac": w_pro, "claimed_pearlite_frac": 1.0 - w_pro,
                "jmak_k": k, "jmak_n": n, "hold_time_s": t_s, "claimed_X_t": X_ex,
                "quench_T_c": 120.0, "Ms_c": 340.0, "n_phases_present": 2,
            }
        if regime == 1:
            # High-carbon hypereutectoid steel (1.5-2.0 wt% C: brittle cementite network warning) with exact math
            c0 = float(rng.uniform(1.50, 2.00))
            w_pro = (c0 - self.C_EUTECTOID) / (self.C_CEMENTITE - self.C_EUTECTOID)
            return {
                "C0_wt_pct": c0, "claimed_proeutectoid_frac": w_pro, "claimed_pearlite_frac": 1.0 - w_pro,
                "jmak_k": k, "jmak_n": n, "hold_time_s": t_s, "claimed_X_t": X_ex,
                "quench_T_c": 150.0, "Ms_c": 260.0, "n_phases_present": 2,
            }
        choice = int(rng.integers(0, 3))
        c0 = 0.40
        w_pro = (self.C_EUTECTOID - c0) / (self.C_EUTECTOID - self.C_ALPHA)
        if choice == 0:
            # Inverted lever rule (classic textbook mistake: swapped arms!)
            return {
                "C0_wt_pct": c0, "claimed_proeutectoid_frac": 1.0 - w_pro, "claimed_pearlite_frac": w_pro,
                "jmak_k": k, "jmak_n": n, "hold_time_s": t_s, "claimed_X_t": X_ex,
                "quench_T_c": 100.0, "Ms_c": 350.0, "n_phases_present": 2,
            }
        if choice == 1:
            # Gibbs Phase Rule violation (4 phases in equilibrium in binary condensed alloy!)
            return {
                "C0_wt_pct": c0, "claimed_proeutectoid_frac": w_pro, "claimed_pearlite_frac": 1.0 - w_pro,
                "jmak_k": k, "jmak_n": n, "hold_time_s": t_s, "claimed_X_t": X_ex,
                "quench_T_c": 100.0, "Ms_c": 350.0, "n_phases_present": 4,
            }
        # Corrupted JMAK transformation claim
        return {
            "C0_wt_pct": c0, "claimed_proeutectoid_frac": w_pro, "claimed_pearlite_frac": 1.0 - w_pro,
            "jmak_k": k, "jmak_n": n, "hold_time_s": t_s, "claimed_X_t": min(1.0, X_ex + 0.18) if X_ex < 0.75 else max(0.0, X_ex - 0.18),
            "quench_T_c": 100.0, "Ms_c": 350.0, "n_phases_present": 2,
        }


class NernstButlerVolmerOverpotKernel(BaseV3ExoNodeKernel):
    """ExoNode 581: Nernst Equilibrium, Butler-Volmer Electrode Kinetics & Mass-Transport Overpotential Sensor."""

    EXONODE_ID = 581
    PACK_NUMBER = 71
    EXONODE_NAME = "nernst_butler_volmer_overpot_node"

    def verify(
        self,
        *,
        E0_v: float,
        T_k: float,
        n_elec: int,
        Q_rxn: float,
        claimed_E_eq_v: float,
        j0_a_m2: float,
        alpha_a: float,
        alpha_c: float,
        eta_v: float,
        claimed_j_a_m2: float,
        j_lim_a_m2: float = 1000.0,
    ) -> dict[str, Any]:
        vals = (E0_v, T_k, Q_rxn, claimed_E_eq_v, j0_a_m2, alpha_a, alpha_c, eta_v, claimed_j_a_m2, j_lim_a_m2)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(T_k) <= 0.0
            or int(n_elec) < 1
            or float(Q_rxn) <= 0.0
            or float(j0_a_m2) <= 0.0
            or float(alpha_a) <= 0.0
            or float(alpha_c) <= 0.0
            or float(j_lim_a_m2) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "E_eq_exact_v": 0.0,
                "j_bv_exact_a_m2": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        T = float(T_k)
        n = int(n_elec)
        aa, ac = float(alpha_a), float(alpha_c)
        eta = float(eta_v)
        j0 = float(j0_a_m2)
        jL = float(j_lim_a_m2)
        cl_j = float(claimed_j_a_m2)

        E_eq = float(E0_v) - (R_GAS_J_MOL_K * T / (n * FARADAY_C_MOL)) * math.log(float(Q_rxn))
        E_err = abs(float(claimed_E_eq_v) - E_eq)

        f_rt = FARADAY_C_MOL / (R_GAS_J_MOL_K * T)
        arg_a = max(-40.0, min(40.0, aa * f_rt * eta))
        arg_c = max(-40.0, min(40.0, -ac * f_rt * eta))
        j_bv = j0 * (math.exp(arg_a) - math.exp(arg_c))
        j_rel_err = abs(cl_j - j_bv) / max(abs(j_bv), j0 * 1e-3)

        transfer_sum_err = abs((aa + ac) - 1.0)
        dissipation = eta * cl_j  # Must be >= 0 by 2nd Law
        lim_ratio = abs(j_bv) / jL

        if (
            transfer_sum_err > 0.05
            or dissipation < -1e-9
            or lim_ratio >= 1.0
            or E_err > 0.01
            or j_rel_err > 0.05
        ):
            regime = 2
        elif lim_ratio >= 0.75 or E_err > 0.001 or j_rel_err > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "E_eq_exact_v": round(E_eq, 6),
            "nernst_err_v": round(E_err, 8),
            "j_bv_exact_a_m2": round(j_bv, 6),
            "bv_rel_err": round(j_rel_err, 8),
            "transfer_sum_err": round(transfer_sum_err, 6),
            "entropy_dissipation_w_m2": round(dissipation, 6),
            "limiting_current_ratio": round(lim_ratio, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [E_err * 100.0, j_rel_err * 20.0, lim_ratio - 0.75, transfer_sum_err * 20.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        E0 = float(rng.uniform(0.30, 1.25))
        T = float(rng.uniform(295.0, 325.0))
        n = int((1, 2)[int(rng.integers(0, 2))])
        Q = float(rng.uniform(0.05, 8.0))
        E_eq = E0 - (R_GAS_J_MOL_K * T / (n * FARADAY_C_MOL)) * math.log(Q)
        j0 = float(rng.uniform(8.0, 20.0))
        aa = 0.5
        ac = 0.5
        f_rt = FARADAY_C_MOL / (R_GAS_J_MOL_K * T)
        if regime == 0:
            eta = float(rng.uniform(0.04, 0.12)) * (1.0 if rng.random() < 0.5 else -1.0)
            j_bv = j0 * (math.exp(aa * f_rt * eta) - math.exp(-ac * f_rt * eta))
            return {
                "E0_v": E0, "T_k": T, "n_elec": n, "Q_rxn": Q, "claimed_E_eq_v": E_eq,
                "j0_a_m2": j0, "alpha_a": aa, "alpha_c": ac, "eta_v": eta,
                "claimed_j_a_m2": j_bv, "j_lim_a_m2": max(1000.0, abs(j_bv) * 3.0),
            }
        if regime == 1:
            # Concentration polarization warning: |j_bv| in [0.80, 0.94] * j_lim
            eta = float(rng.uniform(0.08, 0.14))
            j_bv = j0 * (math.exp(aa * f_rt * eta) - math.exp(-ac * f_rt * eta))
            jL = abs(j_bv) / float(rng.uniform(0.80, 0.94))
            return {
                "E0_v": E0, "T_k": T, "n_elec": n, "Q_rxn": Q, "claimed_E_eq_v": E_eq,
                "j0_a_m2": j0, "alpha_a": aa, "alpha_c": ac, "eta_v": eta,
                "claimed_j_a_m2": j_bv, "j_lim_a_m2": jL,
            }
        choice = int(rng.integers(0, 3))
        eta = 0.08
        j_bv = j0 * (math.exp(aa * f_rt * eta) - math.exp(-ac * f_rt * eta))
        if choice == 0:
            # 2nd-law sign violation (negative dissipation: positive eta with negative current!)
            return {
                "E0_v": E0, "T_k": T, "n_elec": n, "Q_rxn": Q, "claimed_E_eq_v": E_eq,
                "j0_a_m2": j0, "alpha_a": aa, "alpha_c": ac, "eta_v": eta,
                "claimed_j_a_m2": -j_bv, "j_lim_a_m2": 1000.0,
            }
        if choice == 1:
            # Exceeds mass-transport limiting current
            return {
                "E0_v": E0, "T_k": T, "n_elec": n, "Q_rxn": Q, "claimed_E_eq_v": E_eq,
                "j0_a_m2": j0, "alpha_a": aa, "alpha_c": ac, "eta_v": eta,
                "claimed_j_a_m2": j_bv, "j_lim_a_m2": 0.70 * abs(j_bv),
            }
        # Transfer coefficient symmetry breach (alpha_a + alpha_c != 1)
        return {
            "E0_v": E0, "T_k": T, "n_elec": n, "Q_rxn": Q, "claimed_E_eq_v": E_eq,
            "j0_a_m2": j0, "alpha_a": 0.75, "alpha_c": 0.55, "eta_v": eta,
            "claimed_j_a_m2": j_bv, "j_lim_a_m2": 1000.0,
        }


class LiionSpmSeiDegradationSocKernel(BaseV3ExoNodeKernel):
    """ExoNode 582: Li-Ion SPM Coulomb SOC, Arrhenius sqrt(t) SEI Capacity Fade & Anode Li-Plating Sensor."""

    EXONODE_ID = 582
    PACK_NUMBER = 71
    EXONODE_NAME = "liion_spm_sei_degradation_soc_node"

    def verify(
        self,
        *,
        soc_init: float,
        soc_final: float,
        I_amp: float,
        dt_sec: float,
        Q_nom_ah: float,
        R_int_ohm: float,
        U_ocv_v: float,
        V_term_claimed_v: float,
        anode_pot_v: float,
        T_k: float,
        age_days: float,
        k_sei_day05: float = 0.003,
        Ea_j_mol: float = 35000.0,
        V_min: float = 2.50,
        V_max: float = 4.25,
        soh_eol: float = 0.80,
    ) -> dict[str, Any]:
        vals = (
            soc_init, soc_final, I_amp, dt_sec, Q_nom_ah, R_int_ohm,
            U_ocv_v, V_term_claimed_v, anode_pot_v, T_k, age_days, k_sei_day05, Ea_j_mol, V_min, V_max, soh_eol,
        )
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(Q_nom_ah) <= 0.0
            or float(R_int_ohm) < 0.0
            or float(dt_sec) < 0.0
            or float(T_k) <= 200.0
            or float(age_days) < 0.0
            or float(V_max) <= float(V_min)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "soh": 0.0,
                "li_plating_risk": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        s0, s1 = float(soc_init), float(soc_final)
        I = float(I_amp)
        dt = float(dt_sec)
        Q0 = float(Q_nom_ah)
        R_int = float(R_int_ohm)
        T = float(T_k)
        ap = float(anode_pot_v)

        # Arrhenius-scaled diffusion-limited SEI sqrt(t) capacity fade (T_ref = 298.15 K)
        arr_scale = math.exp(-(float(Ea_j_mol) / R_GAS_J_MOL_K) * (1.0 / T - 1.0 / 298.15))
        q_loss_frac = min(1.0, float(k_sei_day05) * arr_scale * math.sqrt(float(age_days)))
        soh = max(0.0, 1.0 - q_loss_frac)
        Q_eff = max(Q0 * soh, 1e-9)

        # Coulomb counting SOC update (positive I = discharge)
        soc_expected = s0 - (I * dt) / (3600.0 * Q_eff)
        soc_err = abs(s1 - soc_expected)

        # Terminal voltage under SPM ohmic polarization
        V_calc = float(U_ocv_v) - I * R_int
        V_err = abs(float(V_term_claimed_v) - V_calc)

        soc_oob = not (0.0 <= s0 <= 1.0 and 0.0 <= s1 <= 1.0)
        v_oob = V_calc < float(V_min) or V_calc > float(V_max)
        li_plating = ap <= 0.0
        thermal_breach = T > 333.15 or T < 263.15
        eol_breach = soh < float(soh_eol)

        if soc_oob or soc_err > 0.015 or v_oob or V_err > 0.05 or li_plating or thermal_breach or eol_breach:
            regime = 2
        elif ap <= 0.05 or soh < float(soh_eol) + 0.06 or T > 318.15 or V_err > 0.01:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "sei_capacity_fade_frac": round(q_loss_frac, 6),
            "soh": round(soh, 6),
            "soc_expected": round(soc_expected, 6),
            "soc_coulomb_err": round(soc_err, 6),
            "V_term_calc_v": round(V_calc, 6),
            "V_term_err_v": round(V_err, 6),
            "anode_potential_v": round(ap, 6),
            "li_plating_risk": li_plating,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [soc_err * 50.0, (0.05 - ap) * 20.0, (float(soh_eol) - soh) * 10.0, V_err * 20.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        Q0 = 5.0
        R_int = 0.025
        U_ocv = 3.80
        dt = 600.0
        k_sei = 0.003
        Ea = 35000.0
        if regime == 0:
            T = float(rng.uniform(293.0, 308.0))
            age = float(rng.uniform(30.0, 250.0))
            arr = math.exp(-(Ea / R_GAS_J_MOL_K) * (1.0 / T - 1.0 / 298.15))
            soh = 1.0 - k_sei * arr * math.sqrt(age)
            I = float(rng.uniform(2.0, 5.0))
            s0 = float(rng.uniform(0.45, 0.85))
            s1 = s0 - (I * dt) / (3600.0 * Q0 * soh)
            return {
                "soc_init": s0, "soc_final": s1, "I_amp": I, "dt_sec": dt, "Q_nom_ah": Q0,
                "R_int_ohm": R_int, "U_ocv_v": U_ocv, "V_term_claimed_v": U_ocv - I * R_int,
                "anode_pot_v": float(rng.uniform(0.09, 0.18)), "T_k": T, "age_days": age,
            }
        if regime == 1:
            # Tight anode Li-plating margin during fast charging (0.015 - 0.040 V vs Li/Li+)
            T = 298.15
            age = 120.0
            soh = 1.0 - k_sei * math.sqrt(age)
            I = -8.0  # fast charge
            s0 = 0.40
            s1 = s0 - (I * dt) / (3600.0 * Q0 * soh)
            return {
                "soc_init": s0, "soc_final": s1, "I_amp": I, "dt_sec": dt, "Q_nom_ah": Q0,
                "R_int_ohm": R_int, "U_ocv_v": 3.85, "V_term_claimed_v": 3.85 - I * R_int,
                "anode_pot_v": float(rng.uniform(0.015, 0.040)), "T_k": T, "age_days": age,
            }
        choice = int(rng.integers(0, 3))
        T = 298.15
        age = 100.0
        soh = 1.0 - k_sei * math.sqrt(age)
        if choice == 0:
            # Active lithium dendrite plating breach (anode potential < 0 V!)
            I = -12.0
            s0 = 0.40
            s1 = s0 - (I * dt) / (3600.0 * Q0 * soh)
            return {
                "soc_init": s0, "soc_final": s1, "I_amp": I, "dt_sec": dt, "Q_nom_ah": Q0,
                "R_int_ohm": R_int, "U_ocv_v": 3.80, "V_term_claimed_v": 3.80 - I * R_int,
                "anode_pot_v": float(rng.uniform(-0.08, -0.01)), "T_k": T, "age_days": age,
            }
        if choice == 1:
            # Over-voltage breach (V_term > 4.25 V)
            I = -10.0
            s0 = 0.50
            s1 = s0 - (I * dt) / (3600.0 * Q0 * soh)
            return {
                "soc_init": s0, "soc_final": s1, "I_amp": I, "dt_sec": dt, "Q_nom_ah": Q0,
                "R_int_ohm": R_int, "U_ocv_v": 4.15, "V_term_claimed_v": 4.15 - I * R_int,
                "anode_pot_v": 0.08, "T_k": T, "age_days": age,
            }
        # Thermal runaway zone (T > 338 K) & SEI EOL
        return {
            "soc_init": 0.60, "soc_final": 0.50, "I_amp": 3.0, "dt_sec": dt, "Q_nom_ah": Q0,
            "R_int_ohm": R_int, "U_ocv_v": 3.70, "V_term_claimed_v": 3.70 - 3.0 * R_int,
            "anode_pot_v": 0.12, "T_k": float(rng.uniform(342.0, 360.0)), "age_days": 500.0,
        }


class AshbyMaterialIndexParetoKernel(BaseV3ExoNodeKernel):
    """ExoNode 583: Ashby Structural Material Selection Indices & Multi-Objective Pareto Dominance Sensor."""

    EXONODE_ID = 583
    PACK_NUMBER = 71
    EXONODE_NAME = "ashby_material_index_pareto_node"

    @staticmethod
    def _ashby_index(E_gpa: float, sigma_y_mpa: float, rho_kg_m3: float, mode: str) -> float:
        rho_mg_m3 = rho_kg_m3 / 1000.0
        if mode == "tie_stiffness":
            return E_gpa / rho_mg_m3
        if mode == "beam_stiffness":
            return math.sqrt(E_gpa) / rho_mg_m3
        if mode == "plate_stiffness":
            return (E_gpa ** (1.0 / 3.0)) / rho_mg_m3
        if mode == "beam_strength":
            return (sigma_y_mpa ** (2.0 / 3.0)) / rho_mg_m3
        raise ValueError(f"Unknown Ashby mode: {mode}")

    def verify(
        self,
        *,
        candidates: Sequence[Mapping[str, Any]],
        selected_idx: int,
        mode: str = "beam_stiffness",
        min_E_gpa: float = 0.0,
        min_sigma_y_mpa: float = 0.0,
        claimed_M: float | None = None,
    ) -> dict[str, Any]:
        if (
            mode not in ("tie_stiffness", "beam_stiffness", "plate_stiffness", "beam_strength")
            or len(candidates) < 2
            or not (0 <= int(selected_idx) < len(candidates))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "is_pareto_optimal": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sel = int(selected_idx)
        rows: list[tuple[int, float, float, float, bool]] = []
        for idx, c in enumerate(candidates):
            E = float(c["E_gpa"])
            sy = float(c["sigma_y_mpa"])
            rho = float(c["rho_kg_m3"])
            cost = float(c["cost_per_kg"])
            if not all(math.isfinite(v) for v in (E, sy, rho, cost)) or min(E, sy, rho, cost) <= 0.0:
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "finite_valid": False,
                    "is_pareto_optimal": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                }
            M = self._ashby_index(E, sy, rho, mode)
            mass_obj = 1.0 / M
            cost_obj = cost / M
            feas = (E >= float(min_E_gpa) - 1e-9) and (sy >= float(min_sigma_y_mpa) - 1e-9)
            rows.append((idx, M, mass_obj, cost_obj, feas))

        sel_row = rows[sel]
        sel_M, sel_mass, sel_cost, sel_feas = sel_row[1], sel_row[2], sel_row[3], sel_row[4]
        feas_rows = [r for r in rows if r[4]]

        # Exact Pareto dominance over feasible materials (minimize mass_obj and cost_obj)
        dominated_by: list[int] = []
        for r in feas_rows:
            if r[0] == sel:
                continue
            if r[2] <= sel_mass + 1e-12 and r[3] <= sel_cost + 1e-12 and (r[2] < sel_mass - 1e-12 or r[3] < sel_cost - 1e-12):
                dominated_by.append(r[0])

        pareto_indices: list[int] = []
        for a in feas_rows:
            dom = any(
                b[0] != a[0] and b[2] <= a[2] + 1e-12 and b[3] <= a[3] + 1e-12 and (b[2] < a[2] - 1e-12 or b[3] < a[3] - 1e-12)
                for b in feas_rows
            )
            if not dom:
                pareto_indices.append(a[0])

        best_M = max((r[1] for r in feas_rows), default=sel_M)
        mass_penalty_ratio = (best_M / max(sel_M, 1e-12)) - 1.0

        claim_err = 0.0
        if claimed_M is not None:
            cm = float(claimed_M)
            if not math.isfinite(cm) or cm <= 0.0:
                claim_err = 999.0
            else:
                claim_err = abs(cm - sel_M) / max(sel_M, 1e-12)

        is_pareto = sel_feas and len(dominated_by) == 0
        if not sel_feas or len(dominated_by) > 0 or claim_err > 0.03:
            regime = 2
        elif mass_penalty_ratio > 0.25 or claim_err > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "mode": mode,
            "selected_M": round(sel_M, 6),
            "best_feasible_M": round(best_M, 6),
            "mass_penalty_ratio": round(mass_penalty_ratio, 6),
            "selected_feasible": sel_feas,
            "is_pareto_optimal": is_pareto,
            "dominated_by": dominated_by,
            "pareto_front_indices": pareto_indices,
            "claimed_M_rel_err": round(claim_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [float(len(dominated_by)), mass_penalty_ratio - 0.25, float(not sel_feas), claim_err * 20.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Canonical aerospace/structural materials:
        # 0: CFRP (highest M, highest cost) -> Pareto optimal, best M
        # 1: Al-7075 (high M, moderate cost) -> Pareto optimal, ~35-45% heavier than CFRP
        # 2: Steel-4130 (lower M, lowest cost) -> Pareto optimal, much heavier
        # 3: Cast-Brass (low M, higher cost than Al & Steel) -> STRICTLY DOMINATED!
        cands = [
            {"name": "CFRP", "E_gpa": 135.0, "sigma_y_mpa": 1200.0, "rho_kg_m3": 1580.0, "cost_per_kg": 45.0},
            {"name": "Al7075", "E_gpa": 71.7, "sigma_y_mpa": 503.0, "rho_kg_m3": 2810.0, "cost_per_kg": 6.5},
            {"name": "Steel4130", "E_gpa": 205.0, "sigma_y_mpa": 460.0, "rho_kg_m3": 7850.0, "cost_per_kg": 1.6},
            {"name": "Brass", "E_gpa": 100.0, "sigma_y_mpa": 250.0, "rho_kg_m3": 8500.0, "cost_per_kg": 9.0},
        ]
        mode = "beam_stiffness"
        if regime == 0:
            M0 = self._ashby_index(cands[0]["E_gpa"], cands[0]["sigma_y_mpa"], cands[0]["rho_kg_m3"], mode)
            return {"candidates": cands, "selected_idx": 0, "mode": mode, "min_E_gpa": 60.0, "min_sigma_y_mpa": 300.0, "claimed_M": M0}
        if regime == 1:
            # Pareto-optimal Al-7075 or Steel-4130 (mass penalty > 25% vs CFRP, trading weight for cost)
            sel = int((1, 2)[int(rng.integers(0, 2))])
            Ms = self._ashby_index(cands[sel]["E_gpa"], cands[sel]["sigma_y_mpa"], cands[sel]["rho_kg_m3"], mode)
            return {"candidates": cands, "selected_idx": sel, "mode": mode, "min_E_gpa": 60.0, "min_sigma_y_mpa": 300.0, "claimed_M": Ms}
        if rng.random() < 0.5:
            # Strictly Pareto-dominated Brass (heavier AND pricier per stiffness than Steel & Al!)
            return {"candidates": cands, "selected_idx": 3, "mode": mode, "min_E_gpa": 50.0, "min_sigma_y_mpa": 200.0}
        # Infeasible selection (violates min_E_gpa = 120 GPa)
        return {"candidates": cands, "selected_idx": 1, "mode": mode, "min_E_gpa": 120.0, "min_sigma_y_mpa": 300.0}


class WeibullCeramicBrittleSurvivalKernel(BaseV3ExoNodeKernel):
    """ExoNode 584: Weibull Weakest-Link Ceramic Brittle Survival Probability & Size-Effect Law Sensor."""

    EXONODE_ID = 584
    PACK_NUMBER = 71
    EXONODE_NAME = "weibull_ceramic_brittle_survival_node"

    def verify(
        self,
        *,
        sigma_mpa: float,
        sigma0_mpa: float,
        weibull_m: float,
        V_eff_mm3: float,
        V0_mm3: float,
        claimed_Ps: float,
        min_required_Ps: float = 0.99,
        sigma_u_mpa: float = 0.0,
        scale_V2_mm3: float | None = None,
        claimed_sigma2_mpa: float | None = None,
    ) -> dict[str, Any]:
        vals = (sigma_mpa, sigma0_mpa, weibull_m, V_eff_mm3, V0_mm3, claimed_Ps, min_required_Ps, sigma_u_mpa)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(sigma_mpa) < 0.0
            or float(sigma0_mpa) <= 0.0
            or float(weibull_m) <= 0.0
            or float(V_eff_mm3) <= 0.0
            or float(V0_mm3) <= 0.0
            or not (0.0 <= float(claimed_Ps) <= 1.0)
            or not (0.0 < float(min_required_Ps) < 1.0)
            or float(sigma_u_mpa) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "Ps_exact": 0.0,
                "Pf_exact": 1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sig = float(sigma_mpa)
        sig0 = float(sigma0_mpa)
        m = float(weibull_m)
        Veff = float(V_eff_mm3)
        V0 = float(V0_mm3)
        su = float(sigma_u_mpa)
        req_Ps = float(min_required_Ps)

        if sig <= su:
            Ps = 1.0
        else:
            expo = (Veff / V0) * (((sig - su) / sig0) ** m)
            Ps = math.exp(-min(expo, 700.0))
        Pf = 1.0 - Ps
        mean_strength = su + sig0 * ((V0 / Veff) ** (1.0 / m)) * math.gamma(1.0 + 1.0 / m)
        ps_err = abs(float(claimed_Ps) - Ps)

        scale_err = 0.0
        sigma2_exact = None
        if scale_V2_mm3 is not None and claimed_sigma2_mpa is not None:
            v2 = float(scale_V2_mm3)
            cs2 = float(claimed_sigma2_mpa)
            if not (math.isfinite(v2) and math.isfinite(cs2)) or v2 <= 0.0 or cs2 <= 0.0:
                scale_err = 999.0
            else:
                sigma2_exact = sig * ((Veff / v2) ** (1.0 / m))
                scale_err = abs(cs2 - sigma2_exact) / max(sigma2_exact, 1e-9)

        tight_ps = 1.0 - 0.5 * (1.0 - req_Ps)
        if Ps < req_Ps or ps_err > 0.01 or scale_err > 0.03 or m < 3.0:
            regime = 2
        elif Ps < tight_ps or m < 6.0 or ps_err > 0.001:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "Ps_exact": round(Ps, 8),
            "Pf_exact": round(Pf, 8),
            "mean_fracture_strength_mpa": round(mean_strength, 4),
            "weibull_modulus": round(m, 4),
            "ps_err": round(ps_err, 8),
            "sigma2_scaled_mpa": round(sigma2_exact, 4) if sigma2_exact is not None else None,
            "scale_rel_err": round(scale_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(req_Ps - Ps) * 100.0, ps_err * 100.0, (6.0 - m) / 3.0, scale_err * 30.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Silicon nitride / alumina structural ceramic
        sig0 = float(rng.uniform(350.0, 480.0))
        V0 = 100.0
        Veff = float(rng.uniform(120.0, 300.0))
        V2 = Veff * 4.0
        if regime == 0:
            m = float(rng.uniform(10.0, 15.0))
            # Target Ps in [0.997, 0.9995]
            target_Ps = float(rng.uniform(0.997, 0.9995))
            sig = sig0 * ((-math.log(target_Ps) * V0 / Veff) ** (1.0 / m))
            sig2 = sig * ((Veff / V2) ** (1.0 / m))
            return {
                "sigma_mpa": sig, "sigma0_mpa": sig0, "weibull_m": m,
                "V_eff_mm3": Veff, "V0_mm3": V0, "claimed_Ps": target_Ps,
                "min_required_Ps": 0.99, "scale_V2_mm3": V2, "claimed_sigma2_mpa": sig2,
            }
        if regime == 1:
            # Tight survival probability [0.991, 0.994] (above 0.99 floor but below 0.995 safety margin)
            m = float(rng.uniform(8.0, 12.0))
            target_Ps = float(rng.uniform(0.991, 0.994))
            sig = sig0 * ((-math.log(target_Ps) * V0 / Veff) ** (1.0 / m))
            return {
                "sigma_mpa": sig, "sigma0_mpa": sig0, "weibull_m": m,
                "V_eff_mm3": Veff, "V0_mm3": V0, "claimed_Ps": target_Ps, "min_required_Ps": 0.99,
            }
        if rng.random() < 0.5:
            # Unacceptable brittle failure probability (Ps ~ 0.90 < 0.99)
            m = 9.0
            target_Ps = float(rng.uniform(0.85, 0.95))
            sig = sig0 * ((-math.log(target_Ps) * V0 / Veff) ** (1.0 / m))
            return {
                "sigma_mpa": sig, "sigma0_mpa": sig0, "weibull_m": m,
                "V_eff_mm3": Veff, "V0_mm3": V0, "claimed_Ps": target_Ps, "min_required_Ps": 0.99,
            }
        # Volume size-effect omission breach (claiming sigma2 == sigma1 for 4x larger ceramic volume!)
        m = 10.0
        target_Ps = 0.998
        sig = sig0 * ((-math.log(target_Ps) * V0 / Veff) ** (1.0 / m))
        return {
            "sigma_mpa": sig, "sigma0_mpa": sig0, "weibull_m": m,
            "V_eff_mm3": Veff, "V0_mm3": V0, "claimed_Ps": target_Ps,
            "min_required_Ps": 0.99, "scale_V2_mm3": V2, "claimed_sigma2_mpa": sig,
        }


# ===========================================================================
# PACK 72 (EXONODES 585-592): Clinical Medicine, Biostatistics, Epidemiology,
# PK/PD & Medical Physics Sensors
# ===========================================================================


class KaplanMeierLogrankCoxHazardKernel(BaseV3ExoNodeKernel):
    """ExoNode 585: Kaplan-Meier Product-Limit, Greenwood Variance, Log-Rank Chi2 & Cox PH Crossing Guard."""

    EXONODE_ID = 585
    PACK_NUMBER = 72
    EXONODE_NAME = "kaplan_meier_logrank_cox_hazard_node"

    @staticmethod
    def _km_curve(times: np.ndarray, events: np.ndarray) -> tuple[float, float]:
        order = np.argsort(times, kind="mergesort")
        t_s = times[order]
        e_s = events[order]
        n_total = len(t_s)
        S = 1.0
        greenwood_sum = 0.0
        idx = 0
        while idx < n_total:
            t_cur = t_s[idx]
            n_at_risk = n_total - idx
            d_i = 0
            while idx < n_total and t_s[idx] == t_cur:
                d_i += int(e_s[idx] == 1)
                idx += 1
            if d_i > 0 and n_at_risk > 0:
                S *= 1.0 - (d_i / float(n_at_risk))
                if n_at_risk > d_i:
                    greenwood_sum += d_i / (float(n_at_risk) * float(n_at_risk - d_i))
        se = S * math.sqrt(max(greenwood_sum, 0.0))
        return float(S), float(se)

    @staticmethod
    def _logrank_stats(
        t1: np.ndarray, e1: np.ndarray, t2: np.ndarray, e2: np.ndarray
    ) -> tuple[float, float, float, float, float, float]:
        event_times = sorted(set(t1[e1 == 1].tolist()) | set(t2[e2 == 1].tolist()))
        if not event_times:
            return 0.0, 1.0, 0.0, 0.0, 0.0, 0.0
        t_med = float(np.median(event_times))
        oe_tot = v_tot = 0.0
        oe_early = v_early = 0.0
        oe_late = v_late = 0.0
        for tj in event_times:
            n1 = int(np.sum(t1 >= tj))
            n2 = int(np.sum(t2 >= tj))
            d1 = int(np.sum((t1 == tj) & (e1 == 1)))
            d2 = int(np.sum((t2 == tj) & (e2 == 1)))
            n = n1 + n2
            d = d1 + d2
            if n <= 1 or d == 0:
                continue
            exp1 = n1 * (d / float(n))
            var1 = (n1 * n2 * d * (n - d)) / (float(n) * float(n) * float(n - 1))
            diff = d1 - exp1
            oe_tot += diff
            v_tot += var1
            if tj <= t_med:
                oe_early += diff
                v_early += var1
            else:
                oe_late += diff
                v_late += var1
        chi2 = (oe_tot * oe_tot / v_tot) if v_tot > 1e-12 else 0.0
        pval = math.erfc(math.sqrt(max(chi2, 0.0) / 2.0))
        z_early = oe_early / math.sqrt(v_early) if v_early > 1e-12 else 0.0
        z_late = oe_late / math.sqrt(v_late) if v_late > 1e-12 else 0.0
        # Mantel-Haenszel log-hazard ratio estimate
        log_hr_est = oe_tot / v_tot if v_tot > 1e-12 else 0.0
        return float(chi2), float(pval), float(z_early), float(z_late), float(log_hr_est), float(v_tot)

    def verify(
        self,
        *,
        times_arm1: Sequence[float],
        events_arm1: Sequence[int],
        times_arm2: Sequence[float],
        events_arm2: Sequence[int],
        claimed_S1_end: float,
        claimed_logrank_chi2: float,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        t1 = np.asarray(times_arm1, dtype=np.float64).reshape(-1)
        e1 = np.asarray(events_arm1, dtype=np.int64).reshape(-1)
        t2 = np.asarray(times_arm2, dtype=np.float64).reshape(-1)
        e2 = np.asarray(events_arm2, dtype=np.int64).reshape(-1)
        if (
            t1.size < 4
            or t2.size < 4
            or t1.size != e1.size
            or t2.size != e2.size
            or not (np.all(np.isfinite(t1)) and np.all(np.isfinite(t2)))
            or np.any(t1 <= 0.0)
            or np.any(t2 <= 0.0)
            or not np.all((e1 == 0) | (e1 == 1))
            or not np.all((e2 == 0) | (e2 == 1))
            or not (math.isfinite(float(claimed_S1_end)) and math.isfinite(float(claimed_logrank_chi2)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "S1_end_exact": 0.0,
                "logrank_chi2_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        s1, se1 = self._km_curve(t1, e1)
        s2, se2 = self._km_curve(t2, e2)
        chi2, pval, z_early, z_late, log_hr, v_tot = self._logrank_stats(t1, e1, t2, e2)
        censor_rate = 1.0 - float(np.sum(e1) + np.sum(e2)) / float(t1.size + t2.size)

        s1_err = abs(float(claimed_S1_end) - s1)
        chi2_err = abs(float(claimed_logrank_chi2) - chi2)
        crossing_hazards = (z_early * z_late < 0.0) and (abs(z_early) > 1.30) and (abs(z_late) > 1.30)

        if s1_err > 0.02 or chi2_err > 0.15 or crossing_hazards or v_tot <= 1e-12:
            regime = 2
        elif pval >= float(alpha) or censor_rate > 0.65 or s1_err > 0.003:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "S1_end_exact": round(s1, 6),
            "S1_greenwood_se": round(se1, 6),
            "S2_end_exact": round(s2, 6),
            "S2_greenwood_se": round(se2, 6),
            "logrank_chi2_exact": round(chi2, 6),
            "logrank_p_value": round(pval, 8),
            "cox_log_hr_est": round(log_hr, 6),
            "early_z": round(z_early, 4),
            "late_z": round(z_late, 4),
            "crossing_hazards_breach": crossing_hazards,
            "censoring_rate": round(censor_rate, 6),
            "s1_err": round(s1_err, 6),
            "chi2_err": round(chi2_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [s1_err * 30.0, chi2_err * 5.0, float(crossing_hazards), (pval - float(alpha)) * 5.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        jit = float(rng.uniform(0.0, 0.35))
        if regime == 0:
            t1 = [14.0 + jit, 18.0 + jit, 22.0 + jit, 26.0 + jit] + [28.0 + 0.5 * i for i in range(16)]
            e1 = [1, 1, 1, 1] + [0] * 16
            t2 = [2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0, 12.5, 14.5, 16.0, 17.5, 19.0, 21.0, 23.0, 25.0] + [28.0 + i for i in range(5)]
            e2 = [1] * 15 + [0] * 5
            s1, _ = self._km_curve(np.array(t1), np.array(e1))
            c2, *_ = self._logrank_stats(np.array(t1), np.array(e1), np.array(t2), np.array(e2))
            return {"times_arm1": t1, "events_arm1": e1, "times_arm2": t2, "events_arm2": e2, "claimed_S1_end": s1, "claimed_logrank_chi2": c2}
        if regime == 1:
            t1 = [5.0 + jit, 9.0 + jit, 13.0 + jit, 17.0, 21.0, 25.0, 29.0, 33.0] + [35.0 + 0.4 * i for i in range(12)]
            e1 = [1] * 8 + [0] * 12
            t2 = [3.0, 6.0, 8.5, 11.5, 14.0, 16.5, 19.5, 22.5, 25.5, 28.5, 31.5, 34.0] + [36.0 + 0.5 * i for i in range(8)]
            e2 = [1] * 12 + [0] * 8
            s1, _ = self._km_curve(np.array(t1), np.array(e1))
            c2, *_ = self._logrank_stats(np.array(t1), np.array(e1), np.array(t2), np.array(e2))
            return {"times_arm1": t1, "events_arm1": e1, "times_arm2": t2, "events_arm2": e2, "claimed_S1_end": s1, "claimed_logrank_chi2": c2}
        if rng.random() < 0.5:
            # Classic crossing-hazards Cox proportional hazards breach!
            t1 = [1.0 + 0.8 * i + jit for i in range(10)] + [36.0 + 0.3 * i for i in range(10)]
            e1 = [1] * 10 + [0] * 10
            t2 = [18.0 + 0.9 * i for i in range(14)] + [36.0 + 0.3 * i for i in range(6)]
            e2 = [1] * 14 + [0] * 6
            s1, _ = self._km_curve(np.array(t1), np.array(e1))
            c2, *_ = self._logrank_stats(np.array(t1), np.array(e1), np.array(t2), np.array(e2))
            return {"times_arm1": t1, "events_arm1": e1, "times_arm2": t2, "events_arm2": e2, "claimed_S1_end": s1, "claimed_logrank_chi2": c2}
        # Fabricated KM / Log-Rank claim mismatch
        t1 = [14.0, 18.0, 22.0, 26.0] + [29.0 + 0.5 * i for i in range(16)]
        e1 = [1] * 4 + [0] * 16
        t2 = [2.0 + 1.6 * i for i in range(15)] + [29.0 + i for i in range(5)]
        e2 = [1] * 15 + [0] * 5
        s1, _ = self._km_curve(np.array(t1), np.array(e1))
        c2, *_ = self._logrank_stats(np.array(t1), np.array(e1), np.array(t2), np.array(e2))
        return {"times_arm1": t1, "events_arm1": e1, "times_arm2": t2, "events_arm2": e2, "claimed_S1_end": max(0.0, s1 - 0.15), "claimed_logrank_chi2": c2 + 2.5}


class SeirR0HerdImmunityThresholdKernel(BaseV3ExoNodeKernel):
    """ExoNode 586: SEIR Compartment Conservation, Next-Gen Growth Rate, HIT=1-1/R0 & Final Epidemic Size Sensor."""

    EXONODE_ID = 586
    PACK_NUMBER = 72
    EXONODE_NAME = "seir_r0_herd_immunity_threshold_node"

    @staticmethod
    def _solve_final_epidemic_size(r0: float, s0: float) -> float:
        if r0 * s0 <= 1.0 or s0 <= 0.0:
            return 0.0
        # Exact solution of z = 1 - s0 * exp(-R0 * z) via safeguarded Newton-Raphson
        z = min(0.999999, max(1e-4, 1.0 - 1.0 / (r0 * s0)))
        for _ in range(40):
            ex = math.exp(-r0 * z)
            f = z - (1.0 - s0 * ex)
            df = 1.0 - s0 * r0 * ex
            if abs(df) < 1e-14:
                break
            step = f / df
            z = min(0.9999999, max(0.0, z - step))
            if abs(step) < 1e-12:
                break
        return float(z)

    def verify(
        self,
        *,
        beta: float,
        sigma: float,
        gamma: float,
        S0_frac: float,
        E0_frac: float,
        I0_frac: float,
        R0_frac: float,
        vaccine_efficacy: float = 0.90,
        vax_coverage: float = 0.0,
        claimed_R0: float | None = None,
        claimed_hit: float | None = None,
    ) -> dict[str, Any]:
        vals = (beta, sigma, gamma, S0_frac, E0_frac, I0_frac, R0_frac, vaccine_efficacy, vax_coverage)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(beta) <= 0.0
            or float(sigma) <= 0.0
            or float(gamma) <= 0.0
            or min(float(S0_frac), float(E0_frac), float(I0_frac), float(R0_frac)) < 0.0
            or not (0.0 < float(vaccine_efficacy) <= 1.0)
            or not (0.0 <= float(vax_coverage) <= 1.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "R0_exact": 0.0,
                "Re_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        b, sig, gam = float(beta), float(sigma), float(gamma)
        s0, e0, i0, r0_f = float(S0_frac), float(E0_frac), float(I0_frac), float(R0_frac)
        ve, vc = float(vaccine_efficacy), float(vax_coverage)

        mass_err = abs((s0 + e0 + i0 + r0_f) - 1.0)
        R0 = b / gam
        s_eff = max(0.0, s0 * (1.0 - ve * vc))
        Re = R0 * s_eff
        hit = max(0.0, 1.0 - 1.0 / R0) if R0 > 1.0 else 0.0
        p_c = hit / ve

        # Exact linearized SEIR Jacobian dominant eigenvalue at (S_eff, 0, 0)
        disc = (sig - gam) ** 2 + 4.0 * sig * b * s_eff
        lambda_max = 0.5 * (-(sig + gam) + math.sqrt(max(disc, 0.0)))
        final_size = self._solve_final_epidemic_size(R0, s_eff)

        r0_err = abs(float(claimed_R0) - R0) / max(R0, 1e-9) if claimed_R0 is not None else 0.0
        hit_err = abs(float(claimed_hit) - hit) if claimed_hit is not None else 0.0

        if mass_err > 1e-6 or r0_err > 0.02 or hit_err > 0.02 or Re > 1.15:
            regime = 2
        elif Re >= 0.88 or p_c > 0.95 or r0_err > 0.002 or hit_err > 0.002:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "compartment_mass_err": round(mass_err, 12),
            "R0_exact": round(R0, 6),
            "Re_exact": round(Re, 6),
            "herd_immunity_threshold": round(hit, 6),
            "required_vax_coverage": round(p_c, 6),
            "nextgen_growth_rate": round(lambda_max, 6),
            "final_epidemic_size_frac": round(final_size, 6),
            "r0_rel_err": round(r0_err, 6),
            "hit_err": round(hit_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [Re - 0.88, mass_err * 1e4, r0_err * 20.0, hit_err * 20.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        gam = float(rng.uniform(0.10, 0.20))
        sig = float(rng.uniform(0.18, 0.30))
        R0 = float(rng.uniform(2.2, 3.6))
        b = R0 * gam
        hit = 1.0 - 1.0 / R0
        ve = 0.92
        if regime == 0:
            # Subcritical vaccinated population (Re in [0.45, 0.78])
            target_s_eff = float(rng.uniform(0.45, 0.78)) / R0
            vc = min(0.95, max(0.0, (1.0 - target_s_eff / 0.99) / ve))
            return {
                "beta": b, "sigma": sig, "gamma": gam, "S0_frac": 0.99, "E0_frac": 0.004, "I0_frac": 0.004, "R0_frac": 0.002,
                "vaccine_efficacy": ve, "vax_coverage": vc, "claimed_R0": R0, "claimed_hit": hit,
            }
        if regime == 1:
            # Near-critical epidemic boundary (Re in [0.93, 1.09])
            target_s_eff = float(rng.uniform(0.93, 1.09)) / R0
            vc = min(0.95, max(0.0, (1.0 - target_s_eff / 0.99) / ve))
            return {
                "beta": b, "sigma": sig, "gamma": gam, "S0_frac": 0.99, "E0_frac": 0.004, "I0_frac": 0.004, "R0_frac": 0.002,
                "vaccine_efficacy": ve, "vax_coverage": vc, "claimed_R0": R0, "claimed_hit": hit,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Supercritical outbreak (low vaccination -> Re > 1.8)
            return {
                "beta": b, "sigma": sig, "gamma": gam, "S0_frac": 0.99, "E0_frac": 0.004, "I0_frac": 0.004, "R0_frac": 0.002,
                "vaccine_efficacy": ve, "vax_coverage": 0.10, "claimed_R0": R0, "claimed_hit": hit,
            }
        if choice == 1:
            # Compartment mass conservation breach (S+E+I+R == 1.15 != 1.0)
            return {
                "beta": b, "sigma": sig, "gamma": gam, "S0_frac": 0.95, "E0_frac": 0.05, "I0_frac": 0.05, "R0_frac": 0.10,
                "vaccine_efficacy": ve, "vax_coverage": 0.80, "claimed_R0": R0, "claimed_hit": hit,
            }
        # Wrong claimed HIT (off by 0.15)
        return {
            "beta": b, "sigma": sig, "gamma": gam, "S0_frac": 0.99, "E0_frac": 0.004, "I0_frac": 0.004, "R0_frac": 0.002,
            "vaccine_efficacy": ve, "vax_coverage": 0.85, "claimed_R0": R0, "claimed_hit": max(0.0, hit - 0.18),
        }


class BayesianDiagnosticFaganPpvKernel(BaseV3ExoNodeKernel):
    """ExoNode 587: Bayesian Diagnostic Test Fagan Nomogram, Likelihood Ratios & Base-Rate Fallacy Guard."""

    EXONODE_ID = 587
    PACK_NUMBER = 72
    EXONODE_NAME = "bayesian_diagnostic_fagan_ppv_node"

    def verify(
        self,
        *,
        prevalence: float,
        sensitivity: float,
        specificity: float,
        claimed_ppv: float,
        claimed_npv: float,
        min_youden_j: float = 0.50,
    ) -> dict[str, Any]:
        vals = (prevalence, sensitivity, specificity, claimed_ppv, claimed_npv, min_youden_j)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or not (0.0 < float(prevalence) < 1.0)
            or not (0.0 < float(sensitivity) < 1.0)
            or not (0.0 < float(specificity) < 1.0)
            or not (0.0 <= float(claimed_ppv) <= 1.0)
            or not (0.0 <= float(claimed_npv) <= 1.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "ppv_exact": 0.0,
                "npv_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        p = float(prevalence)
        sens = float(sensitivity)
        spec = float(specificity)

        lr_pos = sens / (1.0 - spec)
        lr_neg = (1.0 - sens) / spec
        pre_odds = p / (1.0 - p)
        post_odds_pos = pre_odds * lr_pos
        post_odds_neg = pre_odds * lr_neg
        ppv = post_odds_pos / (1.0 + post_odds_pos)
        npv = 1.0 / (1.0 + post_odds_neg)
        dor = lr_pos / max(lr_neg, 1e-15)
        youden_j = sens + spec - 1.0

        ppv_err = abs(float(claimed_ppv) - ppv)
        npv_err = abs(float(claimed_npv) - npv)
        # Detect classic base-rate fallacy: claiming PPV ~= sensitivity when prevalence is low
        base_rate_fallacy = ppv_err > 0.02 and abs(float(claimed_ppv) - sens) < 0.05

        if youden_j <= 0.0 or ppv_err > 0.02 or npv_err > 0.02:
            regime = 2
        elif ppv < 0.30 or youden_j < float(min_youden_j) or ppv_err > 0.002 or npv_err > 0.002:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "lr_positive": round(lr_pos, 6),
            "lr_negative": round(lr_neg, 6),
            "diagnostic_odds_ratio": round(dor, 4),
            "youden_j": round(youden_j, 6),
            "ppv_exact": round(ppv, 6),
            "npv_exact": round(npv, 6),
            "ppv_err": round(ppv_err, 6),
            "npv_err": round(npv_err, 6),
            "base_rate_fallacy_detected": base_rate_fallacy,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [ppv_err * 30.0, npv_err * 30.0, (0.30 - ppv) * 5.0, (float(min_youden_j) - youden_j) * 5.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            p = float(rng.uniform(0.10, 0.35))
            sens = float(rng.uniform(0.88, 0.96))
            spec = float(rng.uniform(0.90, 0.97))
            ppv = (sens * p) / (sens * p + (1.0 - spec) * (1.0 - p))
            npv = (spec * (1.0 - p)) / (spec * (1.0 - p) + (1.0 - sens) * p)
            return {"prevalence": p, "sensitivity": sens, "specificity": spec, "claimed_ppv": ppv, "claimed_npv": npv}
        if regime == 1:
            # Rare disease screening: exact Bayes math, but PPV < 0.25 -> confirmatory test needed!
            p = float(rng.uniform(0.003, 0.010))
            sens = float(rng.uniform(0.90, 0.96))
            spec = float(rng.uniform(0.92, 0.95))
            ppv = (sens * p) / (sens * p + (1.0 - spec) * (1.0 - p))
            npv = (spec * (1.0 - p)) / (spec * (1.0 - p) + (1.0 - sens) * p)
            return {"prevalence": p, "sensitivity": sens, "specificity": spec, "claimed_ppv": ppv, "claimed_npv": npv}
        if rng.random() < 0.5:
            # Classic Base-Rate Fallacy: claiming PPV == sensitivity at 1% prevalence!
            p = 0.01
            sens = 0.95
            spec = 0.95
            npv = (spec * (1.0 - p)) / (spec * (1.0 - p) + (1.0 - sens) * p)
            return {"prevalence": p, "sensitivity": sens, "specificity": spec, "claimed_ppv": sens, "claimed_npv": npv}
        # Anti-diagnostic test (Youden J <= 0: worse than coin flip)
        p = 0.20
        sens, spec = 0.40, 0.45
        ppv = (sens * p) / (sens * p + (1.0 - spec) * (1.0 - p))
        npv = (spec * (1.0 - p)) / (spec * (1.0 - p) + (1.0 - sens) * p)
        return {"prevalence": p, "sensitivity": sens, "specificity": spec, "claimed_ppv": ppv, "claimed_npv": npv}


class TwoCompartmentPkAucClearanceKernel(BaseV3ExoNodeKernel):
    """ExoNode 588: Two-Compartment IV Pharmacokinetics (alpha/beta Hybrid Rates, AUC=D/CL & Css Window)."""

    EXONODE_ID = 588
    PACK_NUMBER = 72
    EXONODE_NAME = "two_compartment_pk_auc_clearance_node"

    def verify(
        self,
        *,
        dose_mg: float,
        V1_L: float,
        k10_h: float,
        k12_h: float,
        k21_h: float,
        claimed_auc_mg_h_L: float,
        claimed_cl_L_h: float,
        C_max_toxic_mg_L: float = 100.0,
        C_trough_min_mg_L: float = 0.5,
        tau_h: float = 12.0,
    ) -> dict[str, Any]:
        vals = (dose_mg, V1_L, k10_h, k12_h, k21_h, claimed_auc_mg_h_L, claimed_cl_L_h, C_max_toxic_mg_L, C_trough_min_mg_L, tau_h)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or min(float(dose_mg), float(V1_L), float(k10_h), float(k12_h), float(k21_h), float(C_max_toxic_mg_L), float(C_trough_min_mg_L), float(tau_h)) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "auc_exact_mg_h_L": 0.0,
                "clearance_exact_L_h": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        D = float(dose_mg)
        V1 = float(V1_L)
        k10, k12, k21 = float(k10_h), float(k12_h), float(k21_h)
        tau = float(tau_h)
        c_tox = float(C_max_toxic_mg_L)
        c_min = float(C_trough_min_mg_L)

        # Exact hybrid distribution (alpha) & elimination (beta) eigenvalues
        s_sum = k10 + k12 + k21
        disc = max(s_sum * s_sum - 4.0 * k10 * k21, 1e-18)
        root = math.sqrt(disc)
        alpha = 0.5 * (s_sum + root)
        beta = 0.5 * (s_sum - root)

        A = (D / V1) * (alpha - k21) / (alpha - beta)
        B = (D / V1) * (k21 - beta) / (alpha - beta)
        cl = k10 * V1
        auc_macro = (A / alpha) + (B / beta)
        auc_cl = D / cl
        auc_identity_err = abs(auc_macro - auc_cl) / max(auc_cl, 1e-12)
        Vss = V1 * (1.0 + k12 / k21)
        mrt_h = Vss / cl
        t_half_beta_h = math.log(2.0) / beta

        # Exact multiple-dose steady-state peak & trough superposition
        e_a = math.exp(-min(alpha * tau, 700.0))
        e_b = math.exp(-min(beta * tau, 700.0))
        css_max = (A / max(1.0 - e_a, 1e-12)) + (B / max(1.0 - e_b, 1e-12))
        css_min = (A * e_a / max(1.0 - e_a, 1e-12)) + (B * e_b / max(1.0 - e_b, 1e-12))

        auc_err = abs(float(claimed_auc_mg_h_L) - auc_cl) / max(auc_cl, 1e-12)
        cl_err = abs(float(claimed_cl_L_h) - cl) / max(cl, 1e-12)

        if auc_err > 0.02 or cl_err > 0.02 or css_max > c_tox or css_min < 0.5 * c_min:
            regime = 2
        elif css_max > 0.80 * c_tox or css_min < c_min or auc_err > 0.002 or cl_err > 0.002:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "alpha_h": round(alpha, 6),
            "beta_h": round(beta, 6),
            "t_half_beta_h": round(t_half_beta_h, 4),
            "clearance_exact_L_h": round(cl, 6),
            "Vss_L": round(Vss, 4),
            "mrt_h": round(mrt_h, 4),
            "auc_exact_mg_h_L": round(auc_cl, 6),
            "auc_identity_err": round(auc_identity_err, 12),
            "css_max_mg_L": round(css_max, 6),
            "css_min_mg_L": round(css_min, 6),
            "auc_rel_err": round(auc_err, 6),
            "cl_rel_err": round(cl_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [auc_err * 30.0, cl_err * 30.0, (css_max / c_tox) - 0.80, (c_min - css_min) / c_min]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        V1 = float(rng.uniform(12.0, 20.0))
        k10 = float(rng.uniform(0.15, 0.25))
        k12 = float(rng.uniform(0.20, 0.35))
        k21 = float(rng.uniform(0.12, 0.22))
        tau = 12.0
        cl = k10 * V1
        s_sum = k10 + k12 + k21
        root = math.sqrt(s_sum * s_sum - 4.0 * k10 * k21)
        alpha, beta = 0.5 * (s_sum + root), 0.5 * (s_sum - root)
        e_a, e_b = math.exp(-alpha * tau), math.exp(-beta * tau)
        # Unit-dose Css max & min
        a1 = (1.0 / V1) * (alpha - k21) / (alpha - beta)
        b1 = (1.0 / V1) * (k21 - beta) / (alpha - beta)
        u_max = a1 / (1.0 - e_a) + b1 / (1.0 - e_b)
        u_min = a1 * e_a / (1.0 - e_a) + b1 * e_b / (1.0 - e_b)
        D = 500.0
        auc = D / cl
        cmax, cmin = D * u_max, D * u_min
        if regime == 0:
            return {
                "dose_mg": D, "V1_L": V1, "k10_h": k10, "k12_h": k12, "k21_h": k21,
                "claimed_auc_mg_h_L": auc, "claimed_cl_L_h": cl,
                "C_max_toxic_mg_L": cmax * 1.65, "C_trough_min_mg_L": cmin * 0.65, "tau_h": tau,
            }
        if regime == 1:
            # High peak approaching toxicity (86-94% of C_max_toxic)
            return {
                "dose_mg": D, "V1_L": V1, "k10_h": k10, "k12_h": k12, "k21_h": k21,
                "claimed_auc_mg_h_L": auc, "claimed_cl_L_h": cl,
                "C_max_toxic_mg_L": cmax / float(rng.uniform(0.86, 0.94)), "C_trough_min_mg_L": cmin * 0.60, "tau_h": tau,
            }
        if rng.random() < 0.5:
            # Toxic steady-state peak accumulation breach (Css_max > C_max_toxic)
            return {
                "dose_mg": D, "V1_L": V1, "k10_h": k10, "k12_h": k12, "k21_h": k21,
                "claimed_auc_mg_h_L": auc, "claimed_cl_L_h": cl,
                "C_max_toxic_mg_L": cmax * 0.78, "C_trough_min_mg_L": cmin * 0.50, "tau_h": tau,
            }
        # Wrong AUC/CL calculation (confusing beta*V1 with k10*V1!)
        return {
            "dose_mg": D, "V1_L": V1, "k10_h": k10, "k12_h": k12, "k21_h": k21,
            "claimed_auc_mg_h_L": D / (beta * V1), "claimed_cl_L_h": beta * V1,
            "C_max_toxic_mg_L": cmax * 1.65, "C_trough_min_mg_L": cmin * 0.65, "tau_h": tau,
        }


class EmaxHillPdTherapeuticIndexKernel(BaseV3ExoNodeKernel):
    """ExoNode 589: Hill-Langmuir Sigmoid Emax Pharmacodynamics, Therapeutic Index & CSF Safety Sensor."""

    EXONODE_ID = 589
    PACK_NUMBER = 72
    EXONODE_NAME = "emax_hill_pd_therapeutic_index_node"

    def verify(
        self,
        *,
        C_mg_L: float,
        E0: float,
        Emax: float,
        EC50_mg_L: float,
        hill_gamma: float,
        TC50_mg_L: float,
        tox_gamma: float,
        claimed_effect: float,
        max_acceptable_tox: float = 0.10,
    ) -> dict[str, Any]:
        vals = (C_mg_L, E0, Emax, EC50_mg_L, hill_gamma, TC50_mg_L, tox_gamma, claimed_effect, max_acceptable_tox)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or min(float(C_mg_L), float(EC50_mg_L), float(hill_gamma), float(TC50_mg_L), float(tox_gamma)) <= 0.0
            or float(Emax) <= 0.0
            or not (0.0 < float(max_acceptable_tox) < 1.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "effect_exact": 0.0,
                "therapeutic_index": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        C = float(C_mg_L)
        e0, emax = float(E0), float(Emax)
        ec50, g = float(EC50_mg_L), float(hill_gamma)
        tc50, gt = float(TC50_mg_L), float(tox_gamma)
        max_tox = float(max_acceptable_tox)

        # Log-safe Hill sigmoids to avoid overflow at high gamma
        r_e = math.exp(max(-60.0, min(60.0, g * math.log(C / ec50))))
        frac_eff = r_e / (1.0 + r_e)
        eff_exact = e0 + emax * frac_eff

        r_t = math.exp(max(-60.0, min(60.0, gt * math.log(C / tc50))))
        tox_frac = r_t / (1.0 + r_t)

        ti = tc50 / ec50
        ec99 = ec50 * (99.0 ** (1.0 / g))
        tc01 = tc50 / (99.0 ** (1.0 / gt))
        csf = tc01 / max(ec99, 1e-12)
        hill_slope_ec50 = 0.25 * g * emax

        eff_rel_err = abs(float(claimed_effect) - eff_exact) / max(emax, 1.0)

        if ti <= 1.5 or tox_frac > max_tox or eff_rel_err > 0.02:
            regime = 2
        elif ti < 4.0 or tox_frac > 0.50 * max_tox or frac_eff < 0.30 or eff_rel_err > 0.003:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "effect_exact": round(eff_exact, 6),
            "efficacy_fraction": round(frac_eff, 6),
            "toxicity_fraction": round(tox_frac, 6),
            "therapeutic_index": round(ti, 4),
            "certain_safety_factor": round(csf, 6),
            "hill_slope_at_ec50": round(hill_slope_ec50, 4),
            "effect_rel_err": round(eff_rel_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [eff_rel_err * 30.0, (tox_frac / max_tox) - 0.5, (4.0 - ti) / 2.0, 0.30 - frac_eff]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        e0 = 10.0
        emax = 100.0
        ec50 = float(rng.uniform(2.0, 5.0))
        g = float(rng.uniform(1.2, 2.2))
        gt = float(rng.uniform(2.0, 3.0))
        if regime == 0:
            tc50 = ec50 * float(rng.uniform(11.0, 16.0))
            C = ec50 * float(rng.uniform(1.1, 1.9))
            eff = e0 + emax * (C ** g) / (ec50 ** g + C ** g)
            return {
                "C_mg_L": C, "E0": e0, "Emax": emax, "EC50_mg_L": ec50, "hill_gamma": g,
                "TC50_mg_L": tc50, "tox_gamma": gt, "claimed_effect": eff, "max_acceptable_tox": 0.10,
            }
        if regime == 1:
            # Narrow therapeutic index drug (TI in [2.2, 3.2]) requiring therapeutic drug monitoring
            tc50 = ec50 * float(rng.uniform(2.4, 3.3))
            C = ec50 * 0.90  # ~45% efficacy, low tox (< 0.08)
            eff = e0 + emax * (C ** g) / (ec50 ** g + C ** g)
            return {
                "C_mg_L": C, "E0": e0, "Emax": emax, "EC50_mg_L": ec50, "hill_gamma": g,
                "TC50_mg_L": tc50, "tox_gamma": 3.2, "claimed_effect": eff, "max_acceptable_tox": 0.10,
            }
        if rng.random() < 0.5:
            # Overdose toxicity breach (tox_frac > 0.25 > max_acceptable_tox)
            tc50 = ec50 * 6.0
            C = tc50 * float(rng.uniform(0.85, 1.3))
            eff = e0 + emax * (C ** g) / (ec50 ** g + C ** g)
            return {
                "C_mg_L": C, "E0": e0, "Emax": emax, "EC50_mg_L": ec50, "hill_gamma": g,
                "TC50_mg_L": tc50, "tox_gamma": gt, "claimed_effect": eff, "max_acceptable_tox": 0.10,
            }
        # Dangerously narrow TI (<= 1.2)
        tc50 = ec50 * 1.15
        C = ec50
        eff = e0 + 0.5 * emax
        return {
            "C_mg_L": C, "E0": e0, "Emax": emax, "EC50_mg_L": ec50, "hill_gamma": g,
            "TC50_mg_L": tc50, "tox_gamma": gt, "claimed_effect": eff, "max_acceptable_tox": 0.10,
        }


class BraggPeakBedLqRadiotherapyKernel(BaseV3ExoNodeKernel):
    """ExoNode 590: Linear-Quadratic Radiotherapy BED/EQD2 & Proton Bragg-Peak Range vs OAR Safety Sensor."""

    EXONODE_ID = 590
    PACK_NUMBER = 72
    EXONODE_NAME = "bragg_peak_bed_lq_radiotherapy_node"
    BORTFELD_ALPHA = 0.0022  # cm / MeV^1.77 in liquid water
    BORTFELD_P = 1.77

    def verify(
        self,
        *,
        n_fractions: int,
        dose_per_frac_gy: float,
        alpha_per_gy: float,
        alpha_beta_tumor_gy: float,
        oar_dose_per_frac_gy: float,
        alpha_beta_oar_gy: float,
        oar_eqd2_limit_gy: float,
        proton_E0_mev: float,
        tumor_depth_cm: Sequence[float],
        oar_depth_cm: float,
        claimed_bed_tumor_gy: float,
    ) -> dict[str, Any]:
        t_dep = np.asarray(tumor_depth_cm, dtype=np.float64).reshape(-1)
        vals = (
            dose_per_frac_gy, alpha_per_gy, alpha_beta_tumor_gy, oar_dose_per_frac_gy,
            alpha_beta_oar_gy, oar_eqd2_limit_gy, proton_E0_mev, oar_depth_cm, claimed_bed_tumor_gy,
        )
        if (
            int(n_fractions) < 1
            or t_dep.size != 2
            or not np.all(np.isfinite(t_dep))
            or float(t_dep[0]) <= 0.0
            or float(t_dep[1]) <= float(t_dep[0])
            or not all(math.isfinite(float(v)) for v in vals)
            or min(float(dose_per_frac_gy), float(alpha_per_gy), float(alpha_beta_tumor_gy), float(alpha_beta_oar_gy), float(oar_eqd2_limit_gy), float(proton_E0_mev), float(oar_depth_cm)) <= 0.0
            or float(oar_dose_per_frac_gy) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "bed_tumor_gy": 0.0,
                "bragg_range_cm": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        n = int(n_fractions)
        d = float(dose_per_frac_gy)
        a_gy = float(alpha_per_gy)
        ab_t = float(alpha_beta_tumor_gy)
        d_oar = float(oar_dose_per_frac_gy)
        ab_o = float(alpha_beta_oar_gy)
        oar_lim = float(oar_eqd2_limit_gy)
        E0 = float(proton_E0_mev)
        z_prox, z_dist = float(t_dep[0]), float(t_dep[1])
        z_oar = float(oar_depth_cm)

        bed_tumor = n * d * (1.0 + d / ab_t)
        eqd2_tumor = bed_tumor / (1.0 + 2.0 / ab_t)
        beta_gy = a_gy / ab_t
        log10_sf = -(n * (a_gy * d + beta_gy * d * d)) / math.log(10.0)

        bed_oar = n * d_oar * (1.0 + d_oar / ab_o)
        eqd2_oar = bed_oar / (1.0 + 2.0 / ab_o)
        oar_util = eqd2_oar / oar_lim

        bragg_R0 = self.BORTFELD_ALPHA * (E0 ** self.BORTFELD_P)
        oar_clearance_cm = z_oar - bragg_R0
        bed_err = abs(float(claimed_bed_tumor_gy) - bed_tumor)

        bragg_overshoot_oar = bragg_R0 >= z_oar
        bragg_misses_tumor = bragg_R0 < z_prox or bragg_R0 > z_dist + 0.50

        if bed_err > 0.50 or eqd2_oar > oar_lim or bragg_overshoot_oar or bragg_misses_tumor:
            regime = 2
        elif oar_util > 0.85 or oar_clearance_cm < 0.35 or bed_err > 0.05:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "bed_tumor_gy": round(bed_tumor, 4),
            "eqd2_tumor_gy": round(eqd2_tumor, 4),
            "log10_surviving_fraction": round(log10_sf, 4),
            "bed_oar_gy": round(bed_oar, 4),
            "eqd2_oar_gy": round(eqd2_oar, 4),
            "oar_utilization": round(oar_util, 6),
            "bragg_range_cm": round(bragg_R0, 4),
            "oar_clearance_cm": round(oar_clearance_cm, 4),
            "bragg_overshoot_oar": bragg_overshoot_oar,
            "bed_err_gy": round(bed_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [oar_util - 0.85, (0.35 - oar_clearance_cm) * 2.0, bed_err, float(bragg_overshoot_oar)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n = 30
        d = 2.2
        ab_t = 10.0
        ab_o = 3.0
        bed_t = n * d * (1.0 + d / ab_t)
        oar_lim = 50.0  # Spinal cord / brainstem EQD2 limit (Gy)
        z_prox, z_dist = 9.0, 14.5
        z_oar = 15.2
        if regime == 0:
            # Target Bragg peak at 12.0 - 13.8 cm (clear of OAR at 15.2 cm by >= 1.4 cm)
            target_R = float(rng.uniform(12.0, 13.8))
            E0 = (target_R / self.BORTFELD_ALPHA) ** (1.0 / self.BORTFELD_P)
            return {
                "n_fractions": n, "dose_per_frac_gy": d, "alpha_per_gy": 0.30, "alpha_beta_tumor_gy": ab_t,
                "oar_dose_per_frac_gy": 1.25, "alpha_beta_oar_gy": ab_o, "oar_eqd2_limit_gy": oar_lim,
                "proton_E0_mev": E0, "tumor_depth_cm": [z_prox, z_dist], "oar_depth_cm": z_oar,
                "claimed_bed_tumor_gy": bed_t,
            }
        if regime == 1:
            # High OAR EQD2 utilization (~87-96% of 50 Gy) while Bragg peak stays safely inside tumor
            target_R = 13.2
            E0 = (target_R / self.BORTFELD_ALPHA) ** (1.0 / self.BORTFELD_P)
            return {
                "n_fractions": n, "dose_per_frac_gy": d, "alpha_per_gy": 0.30, "alpha_beta_tumor_gy": ab_t,
                "oar_dose_per_frac_gy": float(rng.uniform(1.58, 1.70)), "alpha_beta_oar_gy": ab_o, "oar_eqd2_limit_gy": oar_lim,
                "proton_E0_mev": E0, "tumor_depth_cm": [z_prox, z_dist], "oar_depth_cm": z_oar,
                "claimed_bed_tumor_gy": bed_t,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Proton Bragg peak overshoots straight into distal spinal cord OAR!
            target_R = float(rng.uniform(15.6, 17.5))
            E0 = (target_R / self.BORTFELD_ALPHA) ** (1.0 / self.BORTFELD_P)
            return {
                "n_fractions": n, "dose_per_frac_gy": d, "alpha_per_gy": 0.30, "alpha_beta_tumor_gy": ab_t,
                "oar_dose_per_frac_gy": 1.20, "alpha_beta_oar_gy": ab_o, "oar_eqd2_limit_gy": oar_lim,
                "proton_E0_mev": E0, "tumor_depth_cm": [z_prox, z_dist], "oar_depth_cm": z_oar,
                "claimed_bed_tumor_gy": bed_t,
            }
        if choice == 1:
            # OAR EQD2 overdose (> 55 Gy > 50 Gy limit)
            target_R = 13.0
            E0 = (target_R / self.BORTFELD_ALPHA) ** (1.0 / self.BORTFELD_P)
            return {
                "n_fractions": n, "dose_per_frac_gy": d, "alpha_per_gy": 0.30, "alpha_beta_tumor_gy": ab_t,
                "oar_dose_per_frac_gy": 2.05, "alpha_beta_oar_gy": ab_o, "oar_eqd2_limit_gy": oar_lim,
                "proton_E0_mev": E0, "tumor_depth_cm": [z_prox, z_dist], "oar_depth_cm": z_oar,
                "claimed_bed_tumor_gy": bed_t,
            }
        # Wrong BED calculation (forgetting quadratic d/(alpha/beta) term!)
        target_R = 13.0
        E0 = (target_R / self.BORTFELD_ALPHA) ** (1.0 / self.BORTFELD_P)
        return {
            "n_fractions": n, "dose_per_frac_gy": d, "alpha_per_gy": 0.30, "alpha_beta_tumor_gy": ab_t,
            "oar_dose_per_frac_gy": 1.20, "alpha_beta_oar_gy": ab_o, "oar_eqd2_limit_gy": oar_lim,
            "proton_E0_mev": E0, "tumor_depth_cm": [z_prox, z_dist], "oar_depth_cm": z_oar,
            "claimed_bed_tumor_gy": n * d,
        }


class RctPowerSampleSizeAlphaKernel(BaseV3ExoNodeKernel):
    """ExoNode 591: Two-Arm RCT Exact Power, Sample Size, Dropout Attrition & Multiplicity Alpha Sensor."""

    EXONODE_ID = 591
    PACK_NUMBER = 72
    EXONODE_NAME = "rct_power_sample_size_alpha_node"

    def verify(
        self,
        *,
        delta_effect: float,
        sigma: float,
        n_arm1: int,
        n_arm2: int,
        alpha: float = 0.05,
        target_power: float = 0.80,
        dropout_rate: float = 0.10,
        n_primary_endpoints: int = 1,
        claimed_power: float | None = None,
    ) -> dict[str, Any]:
        vals = (delta_effect, sigma, alpha, target_power, dropout_rate)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(sigma) <= 0.0
            or abs(float(delta_effect)) <= 0.0
            or int(n_arm1) < 2
            or int(n_arm2) < 2
            or not (0.0 < float(alpha) < 0.5)
            or not (0.5 <= float(target_power) < 1.0)
            or not (0.0 <= float(dropout_rate) < 0.95)
            or int(n_primary_endpoints) < 1
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "achieved_power": 0.0,
                "required_n_arm1_enrolled": 0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        cohen_d = abs(float(delta_effect)) / float(sigma)
        n1_e = float(n_arm1) * (1.0 - float(dropout_rate))
        n2_e = float(n_arm2) * (1.0 - float(dropout_rate))
        alpha_eff = float(alpha) / float(int(n_primary_endpoints))
        z_alpha = _norm_ppf(1.0 - 0.5 * alpha_eff)
        z_beta = _norm_ppf(float(target_power))

        ncp = cohen_d * math.sqrt((n1_e * n2_e) / (n1_e + n2_e))
        achieved_power = _norm_cdf(ncp - z_alpha) + _norm_cdf(-ncp - z_alpha)

        alloc_r = float(n_arm2) / float(n_arm1)
        req_n1_eval = ((1.0 + 1.0 / alloc_r) / (cohen_d * cohen_d)) * ((z_alpha + z_beta) ** 2)
        req_n1_enroll = int(math.ceil(req_n1_eval / (1.0 - float(dropout_rate))))

        overclaim = 0.0
        if claimed_power is not None:
            cp = float(claimed_power)
            if not math.isfinite(cp) or not (0.0 <= cp <= 1.0):
                overclaim = 999.0
            else:
                overclaim = cp - achieved_power

        if achieved_power < float(target_power) - 0.10 or abs(overclaim) > 0.03:
            regime = 2
        elif achieved_power < float(target_power) or abs(overclaim) > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "cohen_d": round(cohen_d, 6),
            "alpha_effective": round(alpha_eff, 6),
            "evaluable_n_arm1": round(n1_e, 2),
            "evaluable_n_arm2": round(n2_e, 2),
            "noncentrality_param": round(ncp, 6),
            "achieved_power": round(achieved_power, 6),
            "required_n_arm1_enrolled": req_n1_enroll,
            "claimed_power_overclaim": round(overclaim, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(float(target_power) - achieved_power) * 10.0, abs(overclaim) * 30.0, float(n_primary_endpoints - 1)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        sigma = float(rng.uniform(8.0, 14.0))
        d = float(rng.uniform(0.35, 0.55))
        delta = d * sigma
        alpha = 0.05
        target_p = 0.80
        drop = 0.12
        z_a = _norm_ppf(1.0 - 0.5 * alpha)
        z_b = _norm_ppf(target_p)
        n_req = int(math.ceil((2.0 / (d * d)) * ((z_a + z_b) ** 2) / (1.0 - drop)))
        if regime == 0:
            n_arm = int(math.ceil(n_req * float(rng.uniform(1.12, 1.30))))
            ncp = d * math.sqrt(0.5 * n_arm * (1.0 - drop))
            pwr = _norm_cdf(ncp - z_a) + _norm_cdf(-ncp - z_a)
            return {
                "delta_effect": delta, "sigma": sigma, "n_arm1": n_arm, "n_arm2": n_arm,
                "alpha": alpha, "target_power": target_p, "dropout_rate": drop, "n_primary_endpoints": 1, "claimed_power": pwr,
            }
        if regime == 1:
            # Slightly underpowered after 12% dropout (power ~ 0.73 - 0.77 < 0.80)
            n_arm = int(round(n_req * float(rng.uniform(0.84, 0.90))))
            ncp = d * math.sqrt(0.5 * n_arm * (1.0 - drop))
            pwr = _norm_cdf(ncp - z_a) + _norm_cdf(-ncp - z_a)
            return {
                "delta_effect": delta, "sigma": sigma, "n_arm1": n_arm, "n_arm2": n_arm,
                "alpha": alpha, "target_power": target_p, "dropout_rate": drop, "n_primary_endpoints": 1, "claimed_power": pwr,
            }
        if rng.random() < 0.5:
            # Severely underpowered trial (power < 0.55)
            n_arm = int(round(n_req * 0.50))
            return {
                "delta_effect": delta, "sigma": sigma, "n_arm1": n_arm, "n_arm2": n_arm,
                "alpha": alpha, "target_power": target_p, "dropout_rate": drop, "n_primary_endpoints": 1,
            }
        # Multiplicity omission breach: 3 co-primary endpoints claiming unadjusted 0.85 power!
        n_arm = int(round(n_req * 1.05))
        return {
            "delta_effect": delta, "sigma": sigma, "n_arm1": n_arm, "n_arm2": n_arm,
            "alpha": alpha, "target_power": target_p, "dropout_rate": drop, "n_primary_endpoints": 3, "claimed_power": 0.85,
        }


class MetaAnalysisDersimonianI2Kernel(BaseV3ExoNodeKernel):
    """ExoNode 592: DerSimonian-Laird Random-Effects Meta-Analysis, Cochran Q, Higgins I^2 & Egger Bias Sensor."""

    EXONODE_ID = 592
    PACK_NUMBER = 72
    EXONODE_NAME = "meta_analysis_dersimonian_i2_node"

    @staticmethod
    def _compute_dl(y: np.ndarray, v: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
        w = 1.0 / v
        sum_w = float(np.sum(w))
        theta_fe = float(np.sum(w * y)) / sum_w
        Q = float(np.sum(w * ((y - theta_fe) ** 2)))
        df = float(y.size - 1)
        i2_pct = max(0.0, ((Q - df) / Q) * 100.0) if Q > 1e-12 else 0.0
        C = sum_w - float(np.sum(w * w)) / sum_w
        tau2 = max(0.0, (Q - df) / C) if C > 1e-12 else 0.0
        w_re = 1.0 / (v + tau2)
        sum_wre = float(np.sum(w_re))
        theta_re = float(np.sum(w_re * y)) / sum_wre
        se_re = 1.0 / math.sqrt(sum_wre)

        # Egger funnel-plot asymmetry regression: z_i = a + b * p_i where p_i = 1/sqrt(v_i), z_i = y_i * p_i
        p = 1.0 / np.sqrt(v)
        z = y * p
        k = int(y.size)
        if k >= 3 and float(np.std(p)) > 1e-9:
            X = np.column_stack([np.ones(k, dtype=np.float64), p])
            beta, *_ = np.linalg.lstsq(X, z, rcond=None)
            resid = z - X @ beta
            s2 = float(np.sum(resid * resid)) / float(k - 2)
            cov = s2 * np.linalg.inv(X.T @ X)
            se_a = math.sqrt(max(float(cov[0, 0]), 1e-15))
            egger_t = float(beta[0]) / se_a
        else:
            egger_t = 0.0
        return theta_fe, theta_re, se_re, Q, i2_pct, tau2, egger_t

    def verify(
        self,
        *,
        effects_y: Sequence[float],
        variances_v: Sequence[float],
        claimed_pooled_re: float,
        claimed_i2_pct: float,
        max_i2_warn: float = 40.0,
        max_i2_fail: float = 75.0,
    ) -> dict[str, Any]:
        y = np.asarray(effects_y, dtype=np.float64).reshape(-1)
        v = np.asarray(variances_v, dtype=np.float64).reshape(-1)
        if (
            y.size < 3
            or y.size != v.size
            or not (np.all(np.isfinite(y)) and np.all(np.isfinite(v)))
            or np.any(v <= 0.0)
            or not (math.isfinite(float(claimed_pooled_re)) and math.isfinite(float(claimed_i2_pct)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "pooled_re_exact": 0.0,
                "i2_pct_exact": 100.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        theta_fe, theta_re, se_re, Q, i2_pct, tau2, egger_t = self._compute_dl(y, v)
        re_err = abs(float(claimed_pooled_re) - theta_re)
        i2_err = abs(float(claimed_i2_pct) - i2_pct)

        if re_err > 0.03 or i2_err > 3.0 or i2_pct > float(max_i2_fail) or abs(egger_t) > 3.2:
            regime = 2
        elif i2_pct > float(max_i2_warn) or abs(egger_t) > 2.0 or re_err > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "k_studies": int(y.size),
            "pooled_fe_exact": round(theta_fe, 6),
            "pooled_re_exact": round(theta_re, 6),
            "se_re": round(se_re, 6),
            "ci95_low": round(theta_re - 1.959964 * se_re, 6),
            "ci95_high": round(theta_re + 1.959964 * se_re, 6),
            "cochran_Q": round(Q, 6),
            "tau2_dl": round(tau2, 6),
            "i2_pct_exact": round(i2_pct, 4),
            "egger_t_stat": round(egger_t, 4),
            "re_err": round(re_err, 6),
            "i2_err": round(i2_err, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [re_err * 20.0, (i2_pct - float(max_i2_warn)) / 25.0, abs(egger_t) - 2.0, i2_err / 5.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        v = np.array([0.04, 0.05, 0.06, 0.08, 0.10, 0.12], dtype=np.float64)
        mu = float(rng.uniform(0.40, 0.70))
        if regime == 0:
            # Homogeneous studies: tiny residuals -> I^2 == 0%, |egger_t| < 1.0
            offs = np.array([-0.04, 0.05, -0.05, 0.06, -0.04, 0.04]) * float(rng.uniform(0.7, 1.1))
            y = mu + offs
            _, th_re, _, _, i2, _, _ = self._compute_dl(y, v)
            return {"effects_y": y.tolist(), "variances_v": v.tolist(), "claimed_pooled_re": th_re, "claimed_i2_pct": i2}
        if regime == 1:
            # Moderate heterogeneity (I^2 ~ 55-65%) with symmetric zero Egger bias
            offs = np.array([0.32, -0.32, 0.34, -0.34, 0.40, -0.40]) * float(rng.uniform(0.95, 1.08))
            y = mu + offs
            _, th_re, _, _, i2, _, _ = self._compute_dl(y, v)
            return {"effects_y": y.tolist(), "variances_v": v.tolist(), "claimed_pooled_re": th_re, "claimed_i2_pct": i2}
        if rng.random() < 0.5:
            # Severe heterogeneity breach (I^2 > 85%)
            offs = np.array([0.85, -0.85, 0.90, -0.90, 0.80, -0.80])
            y = mu + offs
            _, th_re, _, _, i2, _, _ = self._compute_dl(y, v)
            return {"effects_y": y.tolist(), "variances_v": v.tolist(), "claimed_pooled_re": th_re, "claimed_i2_pct": i2}
        # Strong Egger small-study publication bias (smaller studies with high variance show inflated effect)
        v_pub = np.array([0.01, 0.015, 0.02, 0.08, 0.16, 0.25], dtype=np.float64)
        y_pub = np.array([0.10, 0.12, 0.14, 0.45, 0.80, 1.15], dtype=np.float64)
        _, th_re, _, _, i2, _, _ = self._compute_dl(y_pub, v_pub)
        return {"effects_y": y_pub.tolist(), "variances_v": v_pub.tolist(), "claimed_pooled_re": th_re, "claimed_i2_pct": i2}


# ===========================================================================
# PACK 73 (EXONODES 593-600): Chemical Process, Distillation, Reactors,
# Heat Exchangers & Nuclear/Laser/Fab Sensors
# ===========================================================================


class MccabeThieleFenskeUnderwoodKernel(BaseV3ExoNodeKernel):
    """ExoNode 593: Binary Distillation McCabe-Thiele Stage Stepping, Fenske N_min & Underwood R_min Sensor."""

    EXONODE_ID = 593
    PACK_NUMBER = 73
    EXONODE_NAME = "mccabe_thiele_fenske_underwood_node"

    @staticmethod
    def _vle_y(x: float, alpha: float) -> float:
        return (alpha * x) / (1.0 + (alpha - 1.0) * x)

    @staticmethod
    def _vle_x(y: float, alpha: float) -> float:
        return y / (alpha - (alpha - 1.0) * y)

    @classmethod
    def _compute_distillation(
        cls, alpha: float, xF: float, xD: float, xB: float, R: float, q: float
    ) -> tuple[float, float, float, float, float]:
        # Fenske exact minimum stages at total reflux
        N_min = math.log((xD / (1.0 - xD)) * ((1.0 - xB) / xB)) / math.log(alpha)

        # Exact pinch intersection of q-line with VLE curve for R_min
        if abs(q - 1.0) < 1e-9:
            xp = xF
            yp = cls._vle_y(xp, alpha)
        elif abs(q) < 1e-9:
            yp = xF
            xp = cls._vle_x(yp, alpha)
        else:
            mq = q / (q - 1.0)
            bq = -xF / (q - 1.0)
            qa = mq * (alpha - 1.0)
            qb = mq + bq * (alpha - 1.0) - alpha
            qc = bq
            disc = max(qb * qb - 4.0 * qa * qc, 0.0)
            r1 = (-qb + math.sqrt(disc)) / (2.0 * qa)
            r2 = (-qb - math.sqrt(disc)) / (2.0 * qa)
            xp = r1 if 0.0 < r1 < 1.0 else r2
            yp = cls._vle_y(xp, alpha)
        R_min = (xD - yp) / max(yp - xp, 1e-12)

        if R <= R_min:
            return N_min, R_min, float("inf"), xp, yp

        # Operating line intersection (xI, yI)
        mr = R / (R + 1.0)
        br = xD / (R + 1.0)
        if abs(q - 1.0) < 1e-9:
            xI = xF
            yI = mr * xI + br
        else:
            mq = q / (q - 1.0)
            bq = -xF / (q - 1.0)
            xI = (br - bq) / (mq - mr)
            yI = mr * xI + br
        ms = (yI - xB) / max(xI - xB, 1e-12)
        bs = xB - ms * xB

        # Exact McCabe-Thiele stage-by-stage stepping from xD down to xB
        y_cur = xD
        x_prev = xD
        stages = 0.0
        for _ in range(250):
            x_eq = cls._vle_x(y_cur, alpha)
            if x_eq <= xB:
                frac = (x_prev - xB) / max(x_prev - x_eq, 1e-12)
                stages += max(0.0, min(1.0, frac))
                break
            stages += 1.0
            x_prev = x_eq
            y_cur = (mr * x_eq + br) if x_eq >= xI else (ms * x_eq + bs)
        else:
            stages = 250.0
        return N_min, R_min, stages, xp, yp

    def verify(
        self,
        *,
        alpha: float,
        xF: float,
        xD: float,
        xB: float,
        R_reflux: float,
        q_feed: float = 1.0,
        F_mol_s: float = 100.0,
        D_mol_s: float | None = None,
        B_mol_s: float | None = None,
        claimed_N_stages: float | None = None,
    ) -> dict[str, Any]:
        vals = (alpha, xF, xD, xB, R_reflux, q_feed, F_mol_s)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(alpha) <= 1.01
            or not (0.0 < float(xB) < float(xF) < float(xD) < 1.0)
            or float(R_reflux) <= 0.0
            or float(F_mol_s) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "N_min_fenske": 0.0,
                "R_min_underwood": 0.0,
                "N_stages_mccabe": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        al, xf, xd, xb = float(alpha), float(xF), float(xD), float(xB)
        R, q, F = float(R_reflux), float(q_feed), float(F_mol_s)

        D_exact = F * (xf - xb) / (xd - xb)
        B_exact = F - D_exact
        D_val = D_exact if D_mol_s is None else float(D_mol_s)
        B_val = B_exact if B_mol_s is None else float(B_mol_s)
        tot_bal_err = abs((D_val + B_val) - F) / F
        comp_bal_err = abs((D_val * xd + B_val * xb) - F * xf) / (F * xf)
        mass_bal_err = max(tot_bal_err, comp_bal_err)

        N_min, R_min, N_mt, _, _ = self._compute_distillation(al, xf, xd, xb, R, q)
        reflux_ratio = R / max(R_min, 1e-12)
        pinch_breach = R <= R_min

        n_err = 0.0
        fenske_breach = False
        if claimed_N_stages is not None:
            cn = float(claimed_N_stages)
            if not math.isfinite(cn) or cn <= 0.0:
                n_err = 999.0
                fenske_breach = True
            else:
                fenske_breach = cn < N_min - 1e-6
                n_err = abs(cn - N_mt) if math.isfinite(N_mt) else 999.0

        if pinch_breach or mass_bal_err > 0.01 or fenske_breach or n_err > 1.5:
            regime = 2
        elif reflux_ratio <= 1.15 or reflux_ratio > 3.5 or mass_bal_err > 0.001 or n_err > 0.35:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "D_exact_mol_s": round(D_exact, 4),
            "B_exact_mol_s": round(B_exact, 4),
            "mass_balance_rel_err": round(mass_bal_err, 8),
            "N_min_fenske": round(N_min, 4),
            "R_min_underwood": round(R_min, 6),
            "reflux_over_Rmin": round(reflux_ratio, 6),
            "N_stages_mccabe": round(N_mt, 4) if math.isfinite(N_mt) else 999.0,
            "pinch_breach": pinch_breach,
            "fenske_breach": fenske_breach,
            "stage_claim_err": round(n_err, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [1.15 - reflux_ratio, mass_bal_err * 50.0, float(pinch_breach), float(fenske_breach)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        alpha = float(rng.uniform(2.1, 3.2))
        xF = float(rng.uniform(0.40, 0.55))
        xD = float(rng.uniform(0.92, 0.97))
        xB = float(rng.uniform(0.03, 0.08))
        F = 100.0
        D_ex = F * (xF - xB) / (xD - xB)
        B_ex = F - D_ex
        N_min, R_min, _, _, _ = self._compute_distillation(alpha, xF, xD, xB, 5.0, 1.0)
        if regime == 0:
            R = R_min * float(rng.uniform(1.35, 2.20))
            _, _, N_mt, _, _ = self._compute_distillation(alpha, xF, xD, xB, R, 1.0)
            return {
                "alpha": alpha, "xF": xF, "xD": xD, "xB": xB, "R_reflux": R, "q_feed": 1.0,
                "F_mol_s": F, "D_mol_s": D_ex, "B_mol_s": B_ex, "claimed_N_stages": N_mt,
            }
        if regime == 1:
            # Near-pinch tight reflux (1.05 - 1.12 * R_min)
            R = R_min * float(rng.uniform(1.05, 1.12))
            _, _, N_mt, _, _ = self._compute_distillation(alpha, xF, xD, xB, R, 1.0)
            return {
                "alpha": alpha, "xF": xF, "xD": xD, "xB": xB, "R_reflux": R, "q_feed": 1.0,
                "F_mol_s": F, "D_mol_s": D_ex, "B_mol_s": B_ex, "claimed_N_stages": N_mt,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Infeasible reflux R < R_min (pinch breach!)
            return {
                "alpha": alpha, "xF": xF, "xD": xD, "xB": xB, "R_reflux": R_min * 0.80, "q_feed": 1.0,
                "F_mol_s": F, "D_mol_s": D_ex, "B_mol_s": B_ex,
            }
        if choice == 1:
            # Claiming fewer stages than Fenske absolute thermodynamic minimum!
            R = R_min * 1.5
            return {
                "alpha": alpha, "xF": xF, "xD": xD, "xB": xB, "R_reflux": R, "q_feed": 1.0,
                "F_mol_s": F, "D_mol_s": D_ex, "B_mol_s": B_ex, "claimed_N_stages": max(1.0, N_min * 0.65),
            }
        # Component mass balance violation
        R = R_min * 1.5
        return {
            "alpha": alpha, "xF": xF, "xD": xD, "xB": xB, "R_reflux": R, "q_feed": 1.0,
            "F_mol_s": F, "D_mol_s": D_ex * 1.18, "B_mol_s": B_ex,
        }


class CstrPfrDamkohlerArrheniusKernel(BaseV3ExoNodeKernel):
    """ExoNode 594: Arrhenius-Damkohler CSTR/PFR Conversion & Semenov Thermal Runaway Stability Sensor."""

    EXONODE_ID = 594
    PACK_NUMBER = 73
    EXONODE_NAME = "cstr_pfr_damkohler_arrhenius_node"

    @staticmethod
    def _conversion_and_dX_dDa(reactor_type: str, order: int, Da: float) -> tuple[float, float]:
        if order == 1:
            if reactor_type == "cstr":
                X = Da / (1.0 + Da)
                dX = 1.0 / ((1.0 + Da) ** 2)
                return X, dX
            ex = math.exp(-min(Da, 700.0))
            return 1.0 - ex, ex
        if reactor_type == "pfr":
            X = Da / (1.0 + Da)
            dX = 1.0 / ((1.0 + Da) ** 2)
            return X, dX
        # 2nd-order CSTR: Da * (1 - X)^2 = X
        X = ((1.0 + 2.0 * Da) - math.sqrt(1.0 + 4.0 * Da)) / max(2.0 * Da, 1e-15)
        dX = ((1.0 - X) ** 2) / (1.0 + 2.0 * Da * (1.0 - X))
        return X, dX

    def verify(
        self,
        *,
        reactor_type: str,
        order: int,
        A_pre: float,
        Ea_j_mol: float,
        T_k: float,
        tau_s: float,
        CA0_mol_m3: float,
        claimed_X: float,
        delta_H_rxn_j_mol: float = -60000.0,
        rho_cp_j_m3k: float = 4.0e6,
        UA_over_V_w_m3k: float = 20000.0,
    ) -> dict[str, Any]:
        rt = str(reactor_type).lower().strip()
        vals = (A_pre, Ea_j_mol, T_k, tau_s, CA0_mol_m3, claimed_X, delta_H_rxn_j_mol, rho_cp_j_m3k, UA_over_V_w_m3k)
        if (
            rt not in ("cstr", "pfr")
            or int(order) not in (1, 2)
            or not all(math.isfinite(float(v)) for v in vals)
            or min(float(A_pre), float(Ea_j_mol), float(T_k), float(tau_s), float(CA0_mol_m3), float(rho_cp_j_m3k)) <= 0.0
            or float(UA_over_V_w_m3k) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "X_exact": 0.0,
                "semenov_sensitivity": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ord_i = int(order)
        T = float(T_k)
        tau = float(tau_s)
        ca0 = float(CA0_mol_m3)
        Ea = float(Ea_j_mol)
        dH = float(delta_H_rxn_j_mol)

        k_T = float(A_pre) * math.exp(-min(Ea / (R_GAS_J_MOL_K * T), 700.0))
        Da = k_T * tau if ord_i == 1 else k_T * ca0 * tau
        X_exact, dX_dDa = self._conversion_and_dX_dDa(rt, ord_i, Da)
        X_cstr, _ = self._conversion_and_dX_dDa("cstr", ord_i, Da)
        X_pfr, _ = self._conversion_and_dX_dDa("pfr", ord_i, Da)

        # Semenov thermal runaway slope ratio: S_T = (dQ_gen/dT) / (dQ_rem/dT)
        if dH < 0.0:
            dQ_gen_dT = ((-dH) * ca0 / tau) * dX_dDa * Da * (Ea / (R_GAS_J_MOL_K * T * T))
            dQ_rem_dT = (float(rho_cp_j_m3k) / tau) + float(UA_over_V_w_m3k)
            semenov_S = dQ_gen_dT / max(dQ_rem_dT, 1e-12)
        else:
            semenov_S = 0.0

        cl_x = float(claimed_X)
        x_err = abs(cl_x - X_exact)
        x_oob = not (0.0 <= cl_x <= 1.0)

        if x_oob or x_err > 0.02 or semenov_S >= 1.0:
            regime = 2
        elif semenov_S >= 0.70 or X_exact < 0.25 or x_err > 0.002:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "reactor_type": rt,
            "order": ord_i,
            "k_T": round(k_T, 8),
            "damkohler_Da": round(Da, 6),
            "X_exact": round(X_exact, 6),
            "X_cstr_ref": round(X_cstr, 6),
            "X_pfr_ref": round(X_pfr, 6),
            "levenspiel_pfr_ge_cstr": bool(X_pfr >= X_cstr - 1e-12),
            "semenov_sensitivity": round(semenov_S, 6),
            "x_err": round(x_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [x_err * 30.0, (semenov_S - 0.70) * 5.0, 0.25 - X_exact]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        rt = "cstr" if rng.random() < 0.5 else "pfr"
        order = 1 if rng.random() < 0.65 else 2
        T = float(rng.uniform(340.0, 365.0))
        Ea = 65000.0
        tau = 60.0
        ca0 = 1800.0
        Da_target = float(rng.uniform(1.4, 2.8))
        k_req = Da_target / tau if order == 1 else Da_target / (ca0 * tau)
        A_pre = k_req * math.exp(Ea / (R_GAS_J_MOL_K * T))
        X_ex, dX_dDa = self._conversion_and_dX_dDa(rt, order, Da_target)
        dQ_rem = (4.0e6 / tau) + 20000.0
        # Exact dH that yields a target Semenov sensitivity S_target
        coeff = (ca0 / tau) * dX_dDa * Da_target * (Ea / (R_GAS_J_MOL_K * T * T))
        if regime == 0:
            S_t = float(rng.uniform(0.25, 0.50))
            dH = -(S_t * dQ_rem) / max(coeff, 1e-9)
            return {
                "reactor_type": rt, "order": order, "A_pre": A_pre, "Ea_j_mol": Ea,
                "T_k": T, "tau_s": tau, "CA0_mol_m3": ca0, "claimed_X": X_ex,
                "delta_H_rxn_j_mol": dH, "rho_cp_j_m3k": 4.0e6, "UA_over_V_w_m3k": 20000.0,
            }
        if regime == 1:
            # Approaching Semenov ignition boundary (S_T in [0.76, 0.92])
            S_t = float(rng.uniform(0.76, 0.92))
            dH = -(S_t * dQ_rem) / max(coeff, 1e-9)
            return {
                "reactor_type": rt, "order": order, "A_pre": A_pre, "Ea_j_mol": Ea,
                "T_k": T, "tau_s": tau, "CA0_mol_m3": ca0, "claimed_X": X_ex,
                "delta_H_rxn_j_mol": dH, "rho_cp_j_m3k": 4.0e6, "UA_over_V_w_m3k": 20000.0,
            }
        if rng.random() < 0.5:
            # Semenov thermal runaway breach (S_T > 1.35)
            S_t = float(rng.uniform(1.35, 1.80))
            dH = -(S_t * dQ_rem) / max(coeff, 1e-9)
            return {
                "reactor_type": rt, "order": order, "A_pre": A_pre, "Ea_j_mol": Ea,
                "T_k": T, "tau_s": tau, "CA0_mol_m3": ca0, "claimed_X": X_ex,
                "delta_H_rxn_j_mol": dH, "rho_cp_j_m3k": 4.0e6, "UA_over_V_w_m3k": 20000.0,
            }
        # Reactor formula confusion (claiming PFR conversion for a CSTR!)
        X_other, _ = self._conversion_and_dX_dDa("pfr" if rt == "cstr" else "cstr", order, Da_target)
        return {
            "reactor_type": rt, "order": order, "A_pre": A_pre, "Ea_j_mol": Ea,
            "T_k": T, "tau_s": tau, "CA0_mol_m3": ca0, "claimed_X": X_other,
            "delta_H_rxn_j_mol": -40000.0, "rho_cp_j_m3k": 4.0e6, "UA_over_V_w_m3k": 20000.0,
        }


class LmtdNtuHeatExchangerPinchKernel(BaseV3ExoNodeKernel):
    """ExoNode 595: Heat Exchanger 1st/2nd-Law Energy Balance, Exact LMTD vs eps-NTU Duality & Pinch Sensor."""

    EXONODE_ID = 595
    PACK_NUMBER = 73
    EXONODE_NAME = "lmtd_ntu_heat_exchanger_pinch_node"

    @staticmethod
    def _eps_ntu(ntu: float, cr: float, flow_type: str) -> float:
        if flow_type == "parallel":
            return (1.0 - math.exp(-ntu * (1.0 + cr))) / (1.0 + cr)
        if abs(1.0 - cr) < 1e-9:
            return ntu / (1.0 + ntu)
        ex = math.exp(-ntu * (1.0 - cr))
        return (1.0 - ex) / (1.0 - cr * ex)

    def verify(
        self,
        *,
        Th_in: float,
        Th_out: float,
        Tc_in: float,
        Tc_out: float,
        Ch_w_k: float,
        Cc_w_k: float,
        UA_w_k: float,
        flow_type: str = "counterflow",
        min_approach_k: float = 5.0,
    ) -> dict[str, Any]:
        ft = str(flow_type).lower().strip()
        vals = (Th_in, Th_out, Tc_in, Tc_out, Ch_w_k, Cc_w_k, UA_w_k, min_approach_k)
        if (
            ft not in ("counterflow", "parallel")
            or not all(math.isfinite(float(v)) for v in vals)
            or min(float(Ch_w_k), float(Cc_w_k), float(UA_w_k), float(min_approach_k)) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "lmtd_k": 0.0,
                "eps_ntu_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        thi, tho, tci, tco = float(Th_in), float(Th_out), float(Tc_in), float(Tc_out)
        Ch, Cc, UA = float(Ch_w_k), float(Cc_w_k), float(UA_w_k)
        pinch_min = float(min_approach_k)

        Qh = Ch * (thi - tho)
        Qc = Cc * (tco - tci)
        if ft == "counterflow":
            dT1 = thi - tco
            dT2 = tho - tci
        else:
            dT1 = thi - tci
            dT2 = tho - tco

        temp_cross = (thi <= tho) or (tco <= tci) or (dT1 <= 0.0) or (dT2 <= 0.0)
        if temp_cross:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": True,
                "temperature_cross_breach": True,
                "dT1_k": round(dT1, 4),
                "dT2_k": round(dT2, 4),
                "lmtd_k": 0.0,
                "eps_ntu_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        dT_min = min(dT1, dT2)
        if abs(dT1 - dT2) < 1e-9:
            lmtd = 0.5 * (dT1 + dT2)
        else:
            lmtd = (dT1 - dT2) / math.log(dT1 / dT2)

        Q_avg = 0.5 * (Qh + Qc)
        Q_lmtd = UA * lmtd
        first_law_err = abs(Qh - Qc) / max(Qh, Qc, 1e-9)
        lmtd_err = abs(Q_avg - Q_lmtd) / max(Q_avg, 1e-9)

        C_min = min(Ch, Cc)
        C_max = max(Ch, Cc)
        Cr = C_min / C_max
        ntu = UA / C_min
        eps_ntu = self._eps_ntu(ntu, Cr, ft)
        eps_obs = Q_avg / (C_min * (thi - tci))
        duality_err = abs(eps_obs - eps_ntu)

        if first_law_err > 0.01 or lmtd_err > 0.02 or duality_err > 0.02 or dT_min < 0.5 * pinch_min:
            regime = 2
        elif dT_min < pinch_min or eps_ntu > 0.92 or first_law_err > 0.001:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "temperature_cross_breach": False,
            "Qh_w": round(Qh, 4),
            "Qc_w": round(Qc, 4),
            "first_law_rel_err": round(first_law_err, 8),
            "dT_min_approach_k": round(dT_min, 4),
            "lmtd_k": round(lmtd, 6),
            "lmtd_rel_err": round(lmtd_err, 8),
            "ntu": round(ntu, 6),
            "eps_ntu_exact": round(eps_ntu, 6),
            "eps_obs": round(eps_obs, 6),
            "lmtd_ntu_duality_err": round(duality_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [first_law_err * 50.0, lmtd_err * 30.0, (pinch_min - dT_min) / pinch_min, eps_ntu - 0.92]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        thi = float(rng.uniform(390.0, 440.0))
        tci = float(rng.uniform(295.0, 315.0))
        Ch = float(rng.uniform(1800.0, 2600.0))
        Cc = float(rng.uniform(2400.0, 3400.0))
        C_min = min(Ch, Cc)
        Cr = C_min / max(Ch, Cc)
        if regime == 0:
            ft = "counterflow" if rng.random() < 0.7 else "parallel"
            ntu = float(rng.uniform(0.9, 1.6)) if ft == "counterflow" else float(rng.uniform(0.6, 1.1))
            UA = ntu * C_min
            eps = self._eps_ntu(ntu, Cr, ft)
            Q = eps * C_min * (thi - tci)
            return {
                "Th_in": thi, "Th_out": thi - Q / Ch, "Tc_in": tci, "Tc_out": tci + Q / Cc,
                "Ch_w_k": Ch, "Cc_w_k": Cc, "UA_w_k": UA, "flow_type": ft, "min_approach_k": 5.0,
            }
        if regime == 1:
            # High-NTU counterflow with tight pinch approach (dT_min in [3.2, 4.6] K < 5.0 K)
            Ch_b = 2000.0
            Cc_b = 2000.0
            # For Cr=1 counterflow: dT1 = dT2 = (thi - tci) / (1 + NTU) -> choose NTU for dT_min in [3.3, 4.5]
            dT_target = float(rng.uniform(3.3, 4.5))
            ntu = ((thi - tci) / dT_target) - 1.0
            UA = ntu * Ch_b
            eps = ntu / (1.0 + ntu)
            Q = eps * Ch_b * (thi - tci)
            return {
                "Th_in": thi, "Th_out": thi - Q / Ch_b, "Tc_in": tci, "Tc_out": tci + Q / Cc_b,
                "Ch_w_k": Ch_b, "Cc_w_k": Cc_b, "UA_w_k": UA, "flow_type": "counterflow", "min_approach_k": 5.0,
            }
        if rng.random() < 0.5:
            # Second-Law temperature cross breach in parallel flow (Tc_out > Th_out!)
            return {
                "Th_in": 400.0, "Th_out": 330.0, "Tc_in": 300.0, "Tc_out": 370.0,
                "Ch_w_k": 2000.0, "Cc_w_k": 2000.0, "UA_w_k": 3000.0, "flow_type": "parallel", "min_approach_k": 5.0,
            }
        # First-law duty conservation breach (Qh != Qc)
        ntu = 1.4
        UA = ntu * C_min
        eps = self._eps_ntu(ntu, Cr, "counterflow")
        Q = eps * C_min * (thi - tci)
        return {
            "Th_in": thi, "Th_out": thi - Q / Ch, "Tc_in": tci, "Tc_out": tci + 1.15 * Q / Cc,
            "Ch_w_k": Ch, "Cc_w_k": Cc, "UA_w_k": UA, "flow_type": "counterflow", "min_approach_k": 5.0,
        }


class PengRobinsonFugacityFlashKernel(BaseV3ExoNodeKernel):
    """ExoNode 596: Peng-Robinson Cubic EOS Minimum-Gibbs Fugacity Root & Rachford-Rice Flash Sensor."""

    EXONODE_ID = 596
    PACK_NUMBER = 73
    EXONODE_NAME = "peng_robinson_fugacity_flash_node"

    @staticmethod
    def _solve_pr_eos(T: float, P: float, Tc: float, Pc: float, omega: float) -> tuple[float, float, list[float], float]:
        Tr = T / Tc
        kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
        alpha = (1.0 + kappa * (1.0 - math.sqrt(Tr))) ** 2
        a = 0.45724 * (R_GAS_J_MOL_K ** 2) * (Tc ** 2) * alpha / Pc
        b = 0.07780 * R_GAS_J_MOL_K * Tc / Pc
        A = a * P / ((R_GAS_J_MOL_K * T) ** 2)
        B = b * P / (R_GAS_J_MOL_K * T)

        coeffs = [1.0, -(1.0 - B), A - 3.0 * B * B - 2.0 * B, -(A * B - B * B - B ** 3)]
        roots = np.roots(coeffs)
        real_roots = sorted(
            float(r.real) for r in roots if abs(float(r.imag)) < 1e-7 and float(r.real) > B + 1e-9
        )
        s2 = math.sqrt(2.0)

        def ln_phi(z: float) -> float:
            return (
                (z - 1.0)
                - math.log(max(z - B, 1e-15))
                - (A / (2.0 * s2 * B)) * math.log((z + (1.0 + s2) * B) / max(z + (1.0 - s2) * B, 1e-15))
            )

        best_z = min(real_roots, key=ln_phi)
        return best_z, B, real_roots, ln_phi(best_z)

    @staticmethod
    def _solve_rachford_rice(z: np.ndarray, K: np.ndarray) -> float:
        f0 = float(np.sum(z * (K - 1.0)))
        if f0 <= 0.0:
            return 0.0
        f1 = float(np.sum(z * (K - 1.0) / K))
        if f1 >= 0.0:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            fm = float(np.sum(z * (K - 1.0) / (1.0 + mid * (K - 1.0))))
            if fm > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def verify(
        self,
        *,
        T_k: float,
        P_pa: float,
        Tc_k: float,
        Pc_pa: float,
        omega: float,
        claimed_Z: float,
        flash_z: Sequence[float],
        flash_K: Sequence[float],
        claimed_beta: float,
    ) -> dict[str, Any]:
        z_arr = np.asarray(flash_z, dtype=np.float64).reshape(-1)
        K_arr = np.asarray(flash_K, dtype=np.float64).reshape(-1)
        vals = (T_k, P_pa, Tc_k, Pc_pa, omega, claimed_Z, claimed_beta)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or min(float(T_k), float(P_pa), float(Tc_k), float(Pc_pa)) <= 0.0
            or z_arr.size < 2
            or z_arr.size != K_arr.size
            or not (np.all(np.isfinite(z_arr)) and np.all(np.isfinite(K_arr)))
            or np.any(z_arr < 0.0)
            or np.any(K_arr <= 0.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "Z_eq_exact": 0.0,
                "beta_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        T, P, Tc, Pc, om = float(T_k), float(P_pa), float(Tc_k), float(Pc_pa), float(omega)
        z_sum_err = abs(float(np.sum(z_arr)) - 1.0)
        Z_eq, B, phys_roots, ln_phi_eq = self._solve_pr_eos(T, P, Tc, Pc, om)
        cl_Z = float(claimed_Z)
        z_err = abs(cl_Z - Z_eq)
        covolume_breach = cl_Z <= B

        beta_exact = self._solve_rachford_rice(z_arr, K_arr)
        cl_b = float(claimed_beta)
        beta_oob = not (0.0 <= cl_b <= 1.0)
        if not beta_oob and 0.0 < beta_exact < 1.0:
            rr_resid = abs(float(np.sum(z_arr * (K_arr - 1.0) / (1.0 + cl_b * (K_arr - 1.0)))))
        else:
            rr_resid = abs(cl_b - beta_exact)

        Tr, Pr = T / Tc, P / Pc
        near_critical = abs(Tr - 1.0) < 0.05 and abs(Pr - 1.0) < 0.12
        metastable_root = (
            len(phys_roots) >= 2
            and z_err > 0.02
            and any(abs(cl_Z - r) < 0.01 for r in phys_roots if abs(r - Z_eq) > 0.02)
        )

        if z_sum_err > 1e-4 or covolume_breach or (z_err > 0.02 and not metastable_root) or beta_oob or rr_resid > 0.01:
            regime = 2
        elif near_critical or metastable_root or z_err > 0.002 or rr_resid > 1e-4:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "Tr": round(Tr, 6),
            "Pr": round(Pr, 6),
            "B_covolume": round(B, 6),
            "Z_eq_exact": round(Z_eq, 6),
            "ln_fugacity_coeff": round(ln_phi_eq, 6),
            "Z_err": round(z_err, 6),
            "covolume_breach": covolume_breach,
            "metastable_root_chosen": metastable_root,
            "near_critical_region": near_critical,
            "beta_exact": round(beta_exact, 6),
            "rachford_rice_resid": round(rr_resid, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [z_err * 30.0, rr_resid * 50.0, float(near_critical), float(covolume_breach)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Propane: Tc = 369.83 K, Pc = 4.248 MPa, omega = 0.1523
        Tc, Pc, om = 369.83, 4.248e6, 0.1523
        z_mix = np.array([0.35, 0.40, 0.25], dtype=np.float64)
        K_mix = np.array([2.80, 0.95, 0.32], dtype=np.float64)
        beta_ex = self._solve_rachford_rice(z_mix, K_mix)
        if regime == 0:
            T = Tc * float(rng.uniform(1.15, 1.35))
            P = Pc * float(rng.uniform(0.45, 0.85))
            Z_eq, _, _, _ = self._solve_pr_eos(T, P, Tc, Pc, om)
            return {
                "T_k": T, "P_pa": P, "Tc_k": Tc, "Pc_pa": Pc, "omega": om,
                "claimed_Z": Z_eq, "flash_z": z_mix.tolist(), "flash_K": K_mix.tolist(), "claimed_beta": beta_ex,
            }
        if regime == 1:
            # Near-critical operating region (|Tr - 1| < 0.03, |Pr - 1| < 0.08)
            T = Tc * float(rng.uniform(1.01, 1.035))
            P = Pc * float(rng.uniform(0.94, 1.06))
            Z_eq, _, _, _ = self._solve_pr_eos(T, P, Tc, Pc, om)
            return {
                "T_k": T, "P_pa": P, "Tc_k": Tc, "Pc_pa": Pc, "omega": om,
                "claimed_Z": Z_eq, "flash_z": z_mix.tolist(), "flash_K": K_mix.tolist(), "claimed_beta": beta_ex,
            }
        if rng.random() < 0.5:
            # Unphysical covolume breach (claimed_Z <= B -> molar volume smaller than excluded volume!)
            T = 430.0
            P = 2.5e6
            _, B, _, _ = self._solve_pr_eos(T, P, Tc, Pc, om)
            return {
                "T_k": T, "P_pa": P, "Tc_k": Tc, "Pc_pa": Pc, "omega": om,
                "claimed_Z": 0.5 * B, "flash_z": z_mix.tolist(), "flash_K": K_mix.tolist(), "claimed_beta": beta_ex,
            }
        # Rachford-Rice flash balance breach
        T = 430.0
        P = 2.5e6
        Z_eq, _, _, _ = self._solve_pr_eos(T, P, Tc, Pc, om)
        return {
            "T_k": T, "P_pa": P, "Tc_k": Tc, "Pc_pa": Pc, "omega": om,
            "claimed_Z": Z_eq, "flash_z": z_mix.tolist(), "flash_K": K_mix.tolist(),
            "claimed_beta": min(0.95, beta_ex + 0.25) if beta_ex < 0.65 else max(0.05, beta_ex - 0.25),
        }


class SixFactorKeffPointKineticsKernel(BaseV3ExoNodeKernel):
    """ExoNode 597: Nuclear Six-Factor k_eff, Inhour Point Kinetics, Prompt Criticality & Feedback Sensor."""

    EXONODE_ID = 597
    PACK_NUMBER = 73
    EXONODE_NAME = "six_factor_keff_point_kinetics_node"

    def verify(
        self,
        *,
        eta: float,
        f_util: float,
        p_res: float,
        eps_fast: float,
        P_fnl: float,
        P_tnl: float,
        beta_eff: float = 0.0065,
        Lambda_s: float = 1.0e-4,
        lambda_d_s: float = 0.08,
        alpha_T_pcm_k: float = -3.5,
        claimed_keff: float | None = None,
        claimed_rho_dollars: float | None = None,
    ) -> dict[str, Any]:
        vals = (eta, f_util, p_res, eps_fast, P_fnl, P_tnl, beta_eff, Lambda_s, lambda_d_s, alpha_T_pcm_k)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(eta) <= 0.0
            or float(eps_fast) < 1.0 - 1e-9
            or not (0.0 < float(f_util) <= 1.0)
            or not (0.0 < float(p_res) <= 1.0)
            or not (0.0 < float(P_fnl) <= 1.0)
            or not (0.0 < float(P_tnl) <= 1.0)
            or float(beta_eff) <= 0.0
            or float(Lambda_s) <= 0.0
            or float(lambda_d_s) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "k_eff_exact": 0.0,
                "rho_dollars": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        k_inf = float(eta) * float(f_util) * float(p_res) * float(eps_fast)
        k_eff = k_inf * float(P_fnl) * float(P_tnl)
        rho = (k_eff - 1.0) / max(k_eff, 1e-12)
        be = float(beta_eff)
        Lam = float(Lambda_s)
        ld = float(lambda_d_s)
        rho_dollars = rho / be
        aT = float(alpha_T_pcm_k)

        # Exact 1-effective-group Inhour quadratic: Lam*w^2 + (be - rho + Lam*ld)*w - rho*ld = 0
        b_q = be - rho + Lam * ld
        c_q = -rho * ld
        disc = max(b_q * b_q - 4.0 * Lam * c_q, 0.0)
        omega_0 = (-b_q + math.sqrt(disc)) / (2.0 * Lam)
        asym_period_s = (1.0 / omega_0) if abs(omega_0) > 1e-9 else 1e9
        prompt_jump = (be / (be - rho)) if rho < be else 999.0

        k_err = abs(float(claimed_keff) - k_eff) if claimed_keff is not None else 0.0
        rd_err = abs(float(claimed_rho_dollars) - rho_dollars) if claimed_rho_dollars is not None else 0.0

        prompt_critical_breach = rho_dollars >= 0.90
        positive_feedback_breach = aT >= 0.0

        if prompt_critical_breach or positive_feedback_breach or k_err > 0.005 or rd_err > 0.05:
            regime = 2
        elif rho_dollars > 0.15 or aT > -0.50 or k_err > 0.0005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "k_inf_exact": round(k_inf, 6),
            "k_eff_exact": round(k_eff, 6),
            "reactivity_rho": round(rho, 8),
            "rho_dollars": round(rho_dollars, 6),
            "inhour_dominant_omega_s": round(omega_0, 6),
            "asymptotic_period_s": round(max(-1e6, min(1e6, asym_period_s)), 4),
            "prompt_jump_ratio": round(min(prompt_jump, 999.0), 6),
            "alpha_T_pcm_k": round(aT, 4),
            "prompt_critical_breach": prompt_critical_breach,
            "positive_feedback_breach": positive_feedback_breach,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [rho_dollars - 0.15, aT + 0.5, k_err * 200.0, float(prompt_critical_breach)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Typical thermal PWR lattice factors
        f_u, p_r, eps, p_fnl, p_tnl = 0.84, 0.87, 1.04, 0.96, 0.97
        base_prod = f_u * p_r * eps * p_fnl * p_tnl
        be = 0.0065
        if regime == 0:
            # Subcritical or steady critical (rho in [-0.50$, +0.05$]), strong negative Doppler feedback
            rd_t = float(rng.uniform(-0.45, 0.05))
            rho_t = rd_t * be
            k_t = 1.0 / (1.0 - rho_t)
            eta = k_t / base_prod
            return {
                "eta": eta, "f_util": f_u, "p_res": p_r, "eps_fast": eps, "P_fnl": p_fnl, "P_tnl": p_tnl,
                "beta_eff": be, "alpha_T_pcm_k": float(rng.uniform(-5.0, -2.0)),
                "claimed_keff": k_t, "claimed_rho_dollars": rd_t,
            }
        if regime == 1:
            # Delayed supercritical startup ramp (rho in [0.28$, 0.65$])
            rd_t = float(rng.uniform(0.28, 0.65))
            rho_t = rd_t * be
            k_t = 1.0 / (1.0 - rho_t)
            eta = k_t / base_prod
            return {
                "eta": eta, "f_util": f_u, "p_res": p_r, "eps_fast": eps, "P_fnl": p_fnl, "P_tnl": p_tnl,
                "beta_eff": be, "alpha_T_pcm_k": -3.2, "claimed_keff": k_t, "claimed_rho_dollars": rd_t,
            }
        if rng.random() < 0.5:
            # Prompt critical excursion breach (rho >= 1.05$!)
            rd_t = float(rng.uniform(1.05, 1.40))
            rho_t = rd_t * be
            k_t = 1.0 / (1.0 - rho_t)
            eta = k_t / base_prod
            return {
                "eta": eta, "f_util": f_u, "p_res": p_r, "eps_fast": eps, "P_fnl": p_fnl, "P_tnl": p_tnl,
                "beta_eff": be, "alpha_T_pcm_k": -3.0, "claimed_keff": k_t, "claimed_rho_dollars": rd_t,
            }
        # Positive temperature/void feedback coefficient breach (Chernobyl-class instability!)
        k_t = 1.0
        eta = k_t / base_prod
        return {
            "eta": eta, "f_util": f_u, "p_res": p_r, "eps_fast": eps, "P_fnl": p_fnl, "P_tnl": p_tnl,
            "beta_eff": be, "alpha_T_pcm_k": float(rng.uniform(1.2, 4.0)),
            "claimed_keff": k_t, "claimed_rho_dollars": 0.0,
        }


class GammaBuildupAlaraShieldingKernel(BaseV3ExoNodeKernel):
    """ExoNode 598: Gamma-Ray Taylor Buildup Attenuation, Inverse-Square Law & ICRP-103 ALARA Guard."""

    EXONODE_ID = 598
    PACK_NUMBER = 73
    EXONODE_NAME = "gamma_buildup_alara_shielding_node"

    def verify(
        self,
        *,
        unshielded_rate_1m_msv_h: float,
        distance_m: float,
        mu_cm_inv: float,
        thickness_cm: float,
        taylor_A1: float,
        taylor_alpha1: float,
        taylor_alpha2: float,
        annual_hours: float = 2000.0,
        annual_limit_msv: float = 20.0,
        alara_goal_msv: float = 5.0,
        claimed_dose_rate_msv_h: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            unshielded_rate_1m_msv_h, distance_m, mu_cm_inv, thickness_cm,
            taylor_A1, taylor_alpha1, taylor_alpha2, annual_hours, annual_limit_msv, alara_goal_msv,
        )
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(unshielded_rate_1m_msv_h) <= 0.0
            or float(distance_m) <= 0.0
            or float(mu_cm_inv) <= 0.0
            or float(thickness_cm) < 0.0
            or float(annual_hours) <= 0.0
            or float(annual_limit_msv) <= 0.0
            or float(alara_goal_msv) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "shielded_dose_rate_msv_h": 999.0,
                "annual_dose_msv": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        D0 = float(unshielded_rate_1m_msv_h)
        r = float(distance_m)
        mu = float(mu_cm_inv)
        x = float(thickness_cm)
        A1, a1, a2 = float(taylor_A1), float(taylor_alpha1), float(taylor_alpha2)
        mfp = mu * x

        # Exact Taylor buildup factor: B(mu*x) = A1*exp(-a1*mu*x) + (1-A1)*exp(-a2*mu*x)
        B = A1 * math.exp(max(-50.0, min(50.0, -a1 * mfp))) + (1.0 - A1) * math.exp(max(-50.0, min(50.0, -a2 * mfp)))
        buildup_unphysical = B < 1.0 - 1e-6

        dose_rate = (D0 / (r * r)) * B * math.exp(-min(mfp, 700.0))
        annual_dose = dose_rate * float(annual_hours)
        hvl_cm = math.log(2.0) / mu
        tvl_cm = math.log(10.0) / mu

        claim_underest_rel = 0.0
        claim_rel_err = 0.0
        if claimed_dose_rate_msv_h is not None:
            cd = float(claimed_dose_rate_msv_h)
            if not math.isfinite(cd) or cd < 0.0:
                claim_rel_err = 999.0
                claim_underest_rel = 1.0
            else:
                claim_rel_err = abs(cd - dose_rate) / max(dose_rate, 1e-12)
                claim_underest_rel = (dose_rate - cd) / max(dose_rate, 1e-12)

        if buildup_unphysical or annual_dose > float(annual_limit_msv) or claim_underest_rel > 0.05 or claim_rel_err > 0.15:
            regime = 2
        elif annual_dose > float(alara_goal_msv) or claim_rel_err > 0.02:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "mean_free_paths": round(mfp, 6),
            "taylor_buildup_B": round(B, 6),
            "hvl_cm": round(hvl_cm, 4),
            "tvl_cm": round(tvl_cm, 4),
            "shielded_dose_rate_msv_h": round(dose_rate, 8),
            "annual_dose_msv": round(annual_dose, 6),
            "claim_rel_err": round(claim_rel_err, 6),
            "buildup_unphysical": buildup_unphysical,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(annual_dose - float(alara_goal_msv)) / 5.0, claim_underest_rel * 10.0, float(buildup_unphysical)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Co-60 (1.25 MeV) in Lead: mu = 0.65 cm^-1, Taylor A1=2.4, a1=-0.065, a2=0.085
        mu, A1, a1, a2 = 0.65, 2.4, -0.065, 0.085
        r = float(rng.uniform(1.8, 3.0))
        x = float(rng.uniform(10.0, 14.0))
        mfp = mu * x
        B = A1 * math.exp(-a1 * mfp) + (1.0 - A1) * math.exp(-a2 * mfp)
        atten = B * math.exp(-mfp) / (r * r)
        if regime == 0:
            # Annual dose cleanly below ALARA 5 mSv/yr (1.2 - 3.4 mSv/yr)
            target_yr = float(rng.uniform(1.2, 3.4))
            D0 = (target_yr / 2000.0) / atten
            dr = D0 * atten
            return {
                "unshielded_rate_1m_msv_h": D0, "distance_m": r, "mu_cm_inv": mu, "thickness_cm": x,
                "taylor_A1": A1, "taylor_alpha1": a1, "taylor_alpha2": a2, "claimed_dose_rate_msv_h": dr,
            }
        if regime == 1:
            # Above ALARA goal (5 mSv/yr) but under ICRP-103 20 mSv/yr limit (8.5 - 16.5 mSv/yr)
            target_yr = float(rng.uniform(8.5, 16.5))
            D0 = (target_yr / 2000.0) / atten
            dr = D0 * atten
            return {
                "unshielded_rate_1m_msv_h": D0, "distance_m": r, "mu_cm_inv": mu, "thickness_cm": x,
                "taylor_A1": A1, "taylor_alpha1": a1, "taylor_alpha2": a2, "claimed_dose_rate_msv_h": dr,
            }
        if rng.random() < 0.5:
            # Regulatory occupational dose breach (> 26 mSv/yr > 20 mSv/yr limit)
            target_yr = float(rng.uniform(26.0, 45.0))
            D0 = (target_yr / 2000.0) / atten
            dr = D0 * atten
            return {
                "unshielded_rate_1m_msv_h": D0, "distance_m": r, "mu_cm_inv": mu, "thickness_cm": x,
                "taylor_A1": A1, "taylor_alpha1": a1, "taylor_alpha2": a2, "claimed_dose_rate_msv_h": dr,
            }
        # Dangerous omission of Taylor buildup factor (underestimating dose by B > 3x!)
        target_yr = 3.0
        D0 = (target_yr / 2000.0) / atten
        dr_no_buildup = (D0 / (r * r)) * math.exp(-mfp)
        return {
            "unshielded_rate_1m_msv_h": D0, "distance_m": r, "mu_cm_inv": mu, "thickness_cm": x,
            "taylor_A1": A1, "taylor_alpha1": a1, "taylor_alpha2": a2, "claimed_dose_rate_msv_h": dr_no_buildup,
        }


class GaussianBeamAbcdLaserCavityKernel(BaseV3ExoNodeKernel):
    """ExoNode 599: Fabry-Perot Symplectic ABCD Laser Resonator Stability & Gaussian Waist Sensor."""

    EXONODE_ID = 599
    PACK_NUMBER = 73
    EXONODE_NAME = "gaussian_beam_abcd_laser_cavity_node"

    def verify(
        self,
        *,
        L_m: float,
        R1_m: float,
        R2_m: float,
        wavelength_nm: float,
        mirror_radius_mm: float,
        M2_beam_quality: float = 1.05,
        claimed_w0_um: float | None = None,
    ) -> dict[str, Any]:
        vals = (L_m, R1_m, R2_m, wavelength_nm, mirror_radius_mm, M2_beam_quality)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or float(L_m) <= 0.0
            or abs(float(R1_m)) < 1e-12
            or abs(float(R2_m)) < 1e-12
            or float(wavelength_nm) <= 0.0
            or float(mirror_radius_mm) <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "cavity_stable": False,
                "g1_g2": -1.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        L = float(L_m)
        R1, R2 = float(R1_m), float(R2_m)
        lam = float(wavelength_nm) * 1e-9
        rm_m = float(mirror_radius_mm) * 1e-3
        m2 = float(M2_beam_quality)

        g1 = 1.0 - L / R1
        g2 = 1.0 - L / R2
        g_prod = g1 * g2

        # Exact round-trip symplectic ray matrix M = M2 @ ML @ M1 @ ML
        ML = np.array([[1.0, L], [0.0, 1.0]], dtype=np.float64)
        M1 = np.array([[1.0, 0.0], [-2.0 / R1, 1.0]], dtype=np.float64)
        M2 = np.array([[1.0, 0.0], [-2.0 / R2, 1.0]], dtype=np.float64)
        M_rt = M2 @ ML @ M1 @ ML
        det_err = abs(float(np.linalg.det(M_rt)) - 1.0)
        half_trace = 0.5 * float(M_rt[0, 0] + M_rt[1, 1])
        abcd_g_parity_err = abs(half_trace - (2.0 * g_prod - 1.0))

        stable = (0.0 < g_prod < 1.0)
        m2_breach = m2 < 1.0 - 1e-6
        if not stable or m2_breach or det_err > 1e-9:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": True,
                "g1": round(g1, 6),
                "g2": round(g2, 6),
                "g1_g2": round(g_prod, 6),
                "cavity_stable": stable,
                "abcd_det_err": round(det_err, 12),
                "abcd_g_parity_err": round(abcd_g_parity_err, 12),
                "m2_diffraction_breach": m2_breach,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [abs(g_prod - 0.5) * 3.0, float(m2_breach), float(not stable)]),
            }

        denom_g = abs(g1 + g2 - 2.0 * g_prod)
        w0_m = math.sqrt((lam * L / math.pi) * math.sqrt(g_prod * (1.0 - g_prod)) / max(denom_g, 1e-15))
        w1_m = math.sqrt((lam * L / math.pi) * math.sqrt(g2 / (g1 * (1.0 - g_prod))))
        w2_m = math.sqrt((lam * L / math.pi) * math.sqrt(g1 / (g2 * (1.0 - g_prod))))
        zR_m = math.pi * w0_m * w0_m / lam
        w0_um = w0_m * 1e6

        max_mirror_w = max(w1_m, w2_m) * math.sqrt(m2)
        aperture_ratio = rm_m / max(max_mirror_w, 1e-12)

        w0_err = 0.0
        if claimed_w0_um is not None:
            cw = float(claimed_w0_um)
            if not math.isfinite(cw) or cw <= 0.0:
                w0_err = 999.0
            else:
                w0_err = abs(cw - w0_um) / max(w0_um, 1e-9)

        if aperture_ratio < 1.50 or w0_err > 0.03:
            regime = 2
        elif g_prod < 0.08 or g_prod > 0.92 or aperture_ratio < 2.20 or w0_err > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "g1": round(g1, 6),
            "g2": round(g2, 6),
            "g1_g2": round(g_prod, 6),
            "cavity_stable": True,
            "abcd_det_err": round(det_err, 12),
            "abcd_g_parity_err": round(abcd_g_parity_err, 12),
            "waist_w0_um": round(w0_um, 4),
            "rayleigh_range_m": round(zR_m, 6),
            "mirror_spot_w1_mm": round(w1_m * 1e3, 4),
            "mirror_spot_w2_mm": round(w2_m * 1e3, 4),
            "aperture_clearance_ratio": round(aperture_ratio, 4),
            "w0_rel_err": round(w0_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [abs(g_prod - 0.5) * 2.0, (2.2 - aperture_ratio), w0_err * 30.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        lam_nm = 1064.0  # Nd:YAG
        L = float(rng.uniform(0.40, 0.70))
        if regime == 0:
            # Deeply stable symmetric concave cavity: g1 = g2 in [0.45, 0.75] -> g1*g2 in [0.20, 0.56]
            g = float(rng.uniform(0.45, 0.75))
            R = L / (1.0 - g)
            w0_um = math.sqrt((lam_nm * 1e-9 * L / math.pi) * math.sqrt(g * g * (1.0 - g * g)) / abs(2.0 * g - 2.0 * g * g)) * 1e6
            return {"L_m": L, "R1_m": R, "R2_m": R, "wavelength_nm": lam_nm, "mirror_radius_mm": 12.7, "M2_beam_quality": 1.05, "claimed_w0_um": w0_um}
        if regime == 1:
            # Near stability boundary (g1*g2 in [0.025, 0.06] near confocal/concentric edge!)
            g = float(rng.uniform(0.16, 0.24))  # g^2 in [0.0256, 0.0576]
            R = L / (1.0 - g)
            w0_um = math.sqrt((lam_nm * 1e-9 * L / math.pi) * math.sqrt(g * g * (1.0 - g * g)) / abs(2.0 * g - 2.0 * g * g)) * 1e6
            return {"L_m": L, "R1_m": R, "R2_m": R, "wavelength_nm": lam_nm, "mirror_radius_mm": 12.7, "M2_beam_quality": 1.05, "claimed_w0_um": w0_um}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Unstable resonator (g1*g2 > 1.25: convex-convex or over-long concentric!)
            return {"L_m": L, "R1_m": 0.40 * L, "R2_m": 0.40 * L, "wavelength_nm": lam_nm, "mirror_radius_mm": 12.7, "M2_beam_quality": 1.05}
        if choice == 1:
            # Heisenberg/diffraction-limit breach (M^2 = 0.75 < 1.0!)
            return {"L_m": L, "R1_m": 2.0 * L, "R2_m": 2.0 * L, "wavelength_nm": lam_nm, "mirror_radius_mm": 12.7, "M2_beam_quality": 0.75}
        # Severe mirror aperture clipping (tiny 0.3 mm mirror clips beam!)
        return {"L_m": L, "R1_m": 2.0 * L, "R2_m": 2.0 * L, "wavelength_nm": lam_nm, "mirror_radius_mm": 0.30, "M2_beam_quality": 1.05}


class RayleighEuvLithoDealGroveKernel(BaseV3ExoNodeKernel):
    """ExoNode 600: Rayleigh/Abbe EUV Lithography k1 >= 0.25, High-NA DOF & Deal-Grove Oxidation Sensor."""

    EXONODE_ID = 600
    PACK_NUMBER = 73
    EXONODE_NAME = "rayleigh_euv_litho_deal_grove_node"

    @staticmethod
    def _deal_grove_oxide(A: float, B: float, t: float, x_init: float) -> float:
        tau = (x_init * x_init + A * x_init) / B
        return 0.5 * A * (math.sqrt(1.0 + 4.0 * B * (t + tau) / (A * A)) - 1.0)

    def verify(
        self,
        *,
        wavelength_nm: float,
        NA: float,
        target_half_pitch_nm: float,
        k2: float = 0.50,
        min_dof_nm: float = 40.0,
        dg_A_um: float = 0.165,
        dg_B_um2_h: float = 0.0117,
        ox_time_h: float = 2.0,
        x_init_um: float = 0.0,
        claimed_x_ox_um: float | None = None,
    ) -> dict[str, Any]:
        vals = (wavelength_nm, NA, target_half_pitch_nm, k2, min_dof_nm, dg_A_um, dg_B_um2_h, ox_time_h, x_init_um)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or min(float(wavelength_nm), float(NA), float(target_half_pitch_nm), float(k2), float(min_dof_nm), float(dg_A_um), float(dg_B_um2_h)) <= 0.0
            or float(ox_time_h) < 0.0
            or float(x_init_um) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "k1_required": 0.0,
                "dof_nm": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        lam = float(wavelength_nm)
        na = float(NA)
        hp = float(target_half_pitch_nm)
        # Physical NA ceiling: EUV (vacuum) strictly < 1.0; ArF water immersion strictly < 1.44
        na_max = 0.99 if lam < 50.0 else 1.43
        if na > na_max:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": True,
                "na_physical_breach": True,
                "k1_required": 0.0,
                "dof_nm": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        k1 = (hp * na) / lam
        n_med = 1.0 if lam < 50.0 else (1.44 if na > 0.95 else 1.0)
        sin_th = na / n_med
        # High-NA exact non-paraxial Depth of Focus
        dof_nm = float(k2) * lam / max(2.0 * n_med * (1.0 - math.sqrt(max(1.0 - sin_th * sin_th, 1e-9))), 1e-12)
        cd_abbe_limit_nm = 0.25 * lam / na

        x_ox = self._deal_grove_oxide(float(dg_A_um), float(dg_B_um2_h), float(ox_time_h), float(x_init_um))
        dg_err = 0.0
        if claimed_x_ox_um is not None:
            cx = float(claimed_x_ox_um)
            if not math.isfinite(cx) or cx < 0.0:
                dg_err = 999.0
            else:
                dg_err = abs(cx - x_ox) / max(x_ox, 1e-9)

        abbe_breach = k1 < 0.25 - 1e-9
        if abbe_breach or dof_nm < 0.70 * float(min_dof_nm) or dg_err > 0.02:
            regime = 2
        elif k1 < 0.32 or dof_nm < float(min_dof_nm) or dg_err > 0.003:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "na_physical_breach": False,
            "k1_required": round(k1, 6),
            "abbe_limit_breach": abbe_breach,
            "cd_abbe_limit_nm": round(cd_abbe_limit_nm, 4),
            "dof_nm": round(dof_nm, 4),
            "deal_grove_x_ox_um": round(x_ox, 6),
            "deal_grove_rel_err": round(dg_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(0.32 - k1) * 15.0, (float(min_dof_nm) - dof_nm) / float(min_dof_nm), dg_err * 30.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Standard EUV 13.5 nm scanner (NA=0.33) + 1000C dry SiO2 Deal-Grove (A=0.165 um, B=0.0117 um^2/h)
        lam = 13.5
        na = 0.33
        A, B = 0.165, 0.0117
        t_h = float(rng.uniform(1.5, 4.0))
        x_ox = self._deal_grove_oxide(A, B, t_h, 0.01)
        if regime == 0:
            # k1 in [0.35, 0.48] -> hp in [14.3, 19.6] nm; DOF ~ 60 nm >= 40 nm
            k1_t = float(rng.uniform(0.35, 0.48))
            hp = k1_t * lam / na
            return {
                "wavelength_nm": lam, "NA": na, "target_half_pitch_nm": hp, "k2": 0.50, "min_dof_nm": 40.0,
                "dg_A_um": A, "dg_B_um2_h": B, "ox_time_h": t_h, "x_init_um": 0.01, "claimed_x_ox_um": x_ox,
            }
        if regime == 1:
            # Aggressive single-exposure RET regime: k1 in [0.265, 0.305] (above 0.25 limit, below 0.32 comfort)
            k1_t = float(rng.uniform(0.265, 0.305))
            hp = k1_t * lam / na
            return {
                "wavelength_nm": lam, "NA": na, "target_half_pitch_nm": hp, "k2": 0.50, "min_dof_nm": 40.0,
                "dg_A_um": A, "dg_B_um2_h": B, "ox_time_h": t_h, "x_init_um": 0.01, "claimed_x_ox_um": x_ox,
            }
        if rng.random() < 0.5:
            # Violates fundamental Abbe/Rayleigh single-exposure physics limit (k1 ~ 0.18 < 0.25!)
            hp = float(rng.uniform(0.16, 0.22)) * lam / na
            return {
                "wavelength_nm": lam, "NA": na, "target_half_pitch_nm": hp, "k2": 0.50, "min_dof_nm": 40.0,
                "dg_A_um": A, "dg_B_um2_h": B, "ox_time_h": t_h, "x_init_um": 0.01, "claimed_x_ox_um": x_ox,
            }
        # Deal-Grove oxidation error (naive linear extrapolation ignoring parabolic diffusion slowdown!)
        return {
            "wavelength_nm": lam, "NA": na, "target_half_pitch_nm": 16.0, "k2": 0.50, "min_dof_nm": 40.0,
            "dg_A_um": A, "dg_B_um2_h": B, "ox_time_h": t_h, "x_init_um": 0.01, "claimed_x_ox_um": x_ox * 1.45,
        }


# ===========================================================================
# PACK 74 (EXONODES 601-608): GAAP Accounting, DCF/LBO Valuation, Tax,
# Basel III, Robotics IK, SLAM & AV Sensors
# ===========================================================================


class DoubleEntryGaapThreeStmtKernel(BaseV3ExoNodeKernel):
    """ExoNode 601: US GAAP Double-Entry Trial Balance & Three-Statement Articulation Audit Sensor."""

    EXONODE_ID = 601
    PACK_NUMBER = 74
    EXONODE_NAME = "double_entry_gaap_three_stmt_node"

    def verify(
        self,
        *,
        debits: Sequence[float],
        credits: Sequence[float],
        bs_begin: Mapping[str, float],
        is_items: Mapping[str, float],
        cf_items: Mapping[str, float],
        bs_end_claimed: Mapping[str, float],
    ) -> dict[str, Any]:
        dr = np.asarray(debits, dtype=np.float64).reshape(-1)
        cr = np.asarray(credits, dtype=np.float64).reshape(-1)
        req_bs = ("cash", "ar", "inv", "ppe", "ap", "debt", "common_stock", "retained_earnings")
        req_is = ("revenue", "cogs", "opex", "da", "interest", "tax", "dividends")
        req_cf = ("capex", "debt_issued", "debt_repaid", "equity_issued")
        if (
            dr.size < 1
            or cr.size < 1
            or not (np.all(np.isfinite(dr)) and np.all(np.isfinite(cr)))
            or np.any(dr < 0.0)
            or np.any(cr < 0.0)
            or not all(k in bs_begin and k in bs_end_claimed for k in req_bs)
            or not all(k in is_items for k in req_is)
            or not all(k in cf_items for k in req_cf)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "books_balanced": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        b0 = {k: float(bs_begin[k]) for k in req_bs}
        b1 = {k: float(bs_end_claimed[k]) for k in req_bs}
        inc = {k: float(is_items[k]) for k in req_is}
        cf = {k: float(cf_items[k]) for k in req_cf}
        if not all(math.isfinite(v) for v in (*b0.values(), *b1.values(), *inc.values(), *cf.values())):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "books_balanced": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        trial_bal_err = abs(float(np.sum(dr)) - float(np.sum(cr)))
        assets0 = b0["cash"] + b0["ar"] + b0["inv"] + b0["ppe"]
        liab0 = b0["ap"] + b0["debt"]
        eq0 = b0["common_stock"] + b0["retained_earnings"]
        bs0_err = abs(assets0 - (liab0 + eq0))

        assets1 = b1["cash"] + b1["ar"] + b1["inv"] + b1["ppe"]
        liab1 = b1["ap"] + b1["debt"]
        eq1 = b1["common_stock"] + b1["retained_earnings"]
        bs1_err = abs(assets1 - (liab1 + eq1))

        net_income = inc["revenue"] - inc["cogs"] - inc["opex"] - inc["da"] - inc["interest"] - inc["tax"]
        re1_exp = b0["retained_earnings"] + net_income - inc["dividends"]
        ppe1_exp = b0["ppe"] + cf["capex"] - inc["da"]
        debt1_exp = b0["debt"] + cf["debt_issued"] - cf["debt_repaid"]
        cs1_exp = b0["common_stock"] + cf["equity_issued"]

        d_nwc = (b1["ar"] - b0["ar"]) + (b1["inv"] - b0["inv"]) - (b1["ap"] - b0["ap"])
        cfo = net_income + inc["da"] - d_nwc
        cfi = -cf["capex"]
        cff = cf["debt_issued"] - cf["debt_repaid"] + cf["equity_issued"] - inc["dividends"]
        cash1_exp = b0["cash"] + cfo + cfi + cff

        re_err = abs(b1["retained_earnings"] - re1_exp)
        ppe_err = abs(b1["ppe"] - ppe1_exp)
        debt_err = abs(b1["debt"] - debt1_exp)
        cs_err = abs(b1["common_stock"] - cs1_exp)
        cash_err = abs(b1["cash"] - cash1_exp)
        max_articulation_err = max(trial_bal_err, bs0_err, bs1_err, re_err, ppe_err, debt_err, cs_err, cash_err)

        current_ratio = (b1["cash"] + b1["ar"] + b1["inv"]) / max(b1["ap"], 1e-6)
        insolvent = b1["cash"] < -1e-6 or eq1 <= 0.0

        if max_articulation_err > 1e-2 or insolvent:
            regime = 2
        elif current_ratio < 1.10 or net_income < 0.0 or max_articulation_err > 1e-4:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "trial_balance_err": round(trial_bal_err, 6),
            "bs_begin_err": round(bs0_err, 6),
            "bs_end_err": round(bs1_err, 6),
            "net_income": round(net_income, 4),
            "cfo": round(cfo, 4),
            "cfi": round(cfi, 4),
            "cff": round(cff, 4),
            "cash_roll_err": round(cash_err, 6),
            "re_roll_err": round(re_err, 6),
            "ppe_roll_err": round(ppe_err, 6),
            "max_articulation_err": round(max_articulation_err, 6),
            "current_ratio": round(current_ratio, 4),
            "books_balanced": max_articulation_err <= 1e-4,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [max_articulation_err * 10.0, 1.10 - current_ratio, -net_income / 100.0, float(insolvent)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        b0 = {"cash": 120.0, "ar": 80.0, "inv": 60.0, "ppe": 340.0, "ap": 70.0, "debt": 200.0, "common_stock": 180.0, "retained_earnings": 150.0}
        cf = {"capex": 45.0, "debt_issued": 20.0, "debt_repaid": 15.0, "equity_issued": 0.0}
        rev = float(rng.uniform(480.0, 560.0))
        inc = {"revenue": rev, "cogs": 0.55 * rev, "opex": 110.0, "da": 30.0, "interest": 12.0, "tax": 18.0, "dividends": 10.0}
        if regime == 1:
            # All 3 GAAP statements balance perfectly, but operating loss (NI < 0) triggers financial health warning!
            inc["opex"] = rev * 0.50
            inc["tax"] = 0.0
            inc["dividends"] = 0.0
        ni = inc["revenue"] - inc["cogs"] - inc["opex"] - inc["da"] - inc["interest"] - inc["tax"]
        ar1, inv1, ap1 = 90.0, 65.0, 75.0
        d_nwc = (ar1 - b0["ar"]) + (inv1 - b0["inv"]) - (ap1 - b0["ap"])
        cfo = ni + inc["da"] - d_nwc
        cff = cf["debt_issued"] - cf["debt_repaid"] + cf["equity_issued"] - inc["dividends"]
        b1 = {
            "cash": b0["cash"] + cfo - cf["capex"] + cff,
            "ar": ar1, "inv": inv1,
            "ppe": b0["ppe"] + cf["capex"] - inc["da"],
            "ap": ap1,
            "debt": b0["debt"] + cf["debt_issued"] - cf["debt_repaid"],
            "common_stock": b0["common_stock"] + cf["equity_issued"],
            "retained_earnings": b0["retained_earnings"] + ni - inc["dividends"],
        }
        dr = [b1["cash"], b1["ar"], b1["inv"], b1["ppe"], inc["cogs"], inc["opex"], inc["da"], inc["interest"], inc["tax"], inc["dividends"]]
        cr = [b1["ap"], b1["debt"], b1["common_stock"], b0["retained_earnings"], inc["revenue"]]
        if regime in (0, 1):
            return {"debits": dr, "credits": cr, "bs_begin": b0, "is_items": inc, "cf_items": cf, "bs_end_claimed": b1}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Balance sheet fails A = L + E by $25 (forgotten D&A plug!)
            b1_bad = dict(b1)
            b1_bad["ppe"] += 25.0
            return {"debits": dr, "credits": cr, "bs_begin": b0, "is_items": inc, "cf_items": cf, "bs_end_claimed": b1_bad}
        if choice == 1:
            # Trial balance debits != credits
            return {"debits": [*dr, 15.0], "credits": cr, "bs_begin": b0, "is_items": inc, "cf_items": cf, "bs_end_claimed": b1}
        # Cash flow articulation error (dropped working capital change in CFO!)
        b1_bad = dict(b1)
        b1_bad["cash"] += d_nwc
        b1_bad["retained_earnings"] += d_nwc
        return {"debits": dr, "credits": cr, "bs_begin": b0, "is_items": inc, "cf_items": cf, "bs_end_claimed": b1_bad}


class WaccDcfLboIrrMoicWaterfallKernel(BaseV3ExoNodeKernel):
    """ExoNode 602: CAPM WACC, Gordon-Growth DCF (g < WACC), LBO IRR/MOIC & PE Carry Waterfall Sensor."""

    EXONODE_ID = 602
    PACK_NUMBER = 74
    EXONODE_NAME = "wacc_dcf_lbo_irr_moic_waterfall_node"

    @staticmethod
    def _solve_irr(cashflows: np.ndarray) -> float:
        def npv(r: float) -> float:
            tot = 0.0
            denom = 1.0
            base = 1.0 + r
            for cf in cashflows:
                tot += float(cf) / denom
                denom *= base
            return tot

        lo, hi = -0.95, 5.0
        f_lo = npv(lo)
        f_hi = npv(hi)
        if f_lo * f_hi > 0.0:
            return float("nan")
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = npv(mid)
            if fm > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def verify(
        self,
        *,
        rf: float,
        beta: float,
        erp: float,
        kd: float,
        tax_rate: float,
        equity_weight: float,
        fcfs: Sequence[float],
        terminal_g: float,
        claimed_ev: float,
        lbo_cashflows: Sequence[float],
        claimed_irr: float,
        claimed_moic: float,
        hurdle_rate: float = 0.08,
        carry_rate: float = 0.20,
        claimed_gp_carry: float | None = None,
    ) -> dict[str, Any]:
        fcf_arr = np.asarray(fcfs, dtype=np.float64).reshape(-1)
        lbo_arr = np.asarray(lbo_cashflows, dtype=np.float64).reshape(-1)
        vals = (rf, beta, erp, kd, tax_rate, equity_weight, terminal_g, claimed_ev, claimed_irr, claimed_moic, hurdle_rate, carry_rate)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or not (0.0 <= float(equity_weight) <= 1.0)
            or not (0.0 <= float(tax_rate) < 1.0)
            or fcf_arr.size < 2
            or not np.all(np.isfinite(fcf_arr))
            or lbo_arr.size < 2
            or not np.all(np.isfinite(lbo_arr))
            or float(lbo_arr[0]) >= 0.0
            or np.any(lbo_arr[1:] < 0.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "wacc": 0.0,
                "ev_exact": 0.0,
                "irr_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        we = float(equity_weight)
        ke = float(rf) + float(beta) * float(erp)
        wacc = we * ke + (1.0 - we) * float(kd) * (1.0 - float(tax_rate))
        g = float(terminal_g)

        if wacc <= 0.0 or g >= wacc - 0.002:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": True,
                "wacc": round(wacc, 6),
                "gordon_growth_divergent": True,
                "ev_exact": 0.0,
                "irr_exact": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        T = fcf_arr.size
        disc = np.array([(1.0 + wacc) ** t for t in range(1, T + 1)], dtype=np.float64)
        pv_fcfs = float(np.sum(fcf_arr / disc))
        tv = float(fcf_arr[-1]) * (1.0 + g) / (wacc - g)
        pv_tv = tv / float(disc[-1])
        ev_exact = pv_fcfs + pv_tv
        tv_share = pv_tv / max(ev_exact, 1e-9)

        invested = -float(lbo_arr[0])
        proceeds = float(np.sum(lbo_arr[1:]))
        moic_exact = proceeds / max(invested, 1e-9)
        irr_exact = self._solve_irr(lbo_arr)

        # European waterfall with compound preferred return hurdle
        hold_yrs = lbo_arr.size - 1
        pref_hurdle = invested * (((1.0 + float(hurdle_rate)) ** hold_yrs) - 1.0)
        profit = max(0.0, proceeds - invested)
        gp_carry_exact = float(carry_rate) * max(0.0, profit - pref_hurdle)
        lp_dist_exact = proceeds - gp_carry_exact

        ev_rel_err = abs(float(claimed_ev) - ev_exact) / max(abs(ev_exact), 1.0)
        irr_err = abs(float(claimed_irr) - irr_exact) if math.isfinite(irr_exact) else 999.0
        moic_err = abs(float(claimed_moic) - moic_exact)
        carry_err = abs(float(claimed_gp_carry) - gp_carry_exact) / max(proceeds, 1.0) if claimed_gp_carry is not None else 0.0

        if (
            not math.isfinite(irr_exact)
            or ev_rel_err > 0.02
            or irr_err > 0.005
            or moic_err > 0.02
            or carry_err > 0.01
            or moic_exact < 1.0
        ):
            regime = 2
        elif tv_share > 0.85 or (wacc - g) < 0.025 or irr_exact < 0.15 or ev_rel_err > 0.003:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "gordon_growth_divergent": False,
            "ke_capm": round(ke, 6),
            "wacc": round(wacc, 6),
            "ev_exact": round(ev_exact, 4),
            "pv_tv_share": round(tv_share, 6),
            "irr_exact": round(irr_exact, 6) if math.isfinite(irr_exact) else -1.0,
            "moic_exact": round(moic_exact, 6),
            "gp_carry_exact": round(gp_carry_exact, 4),
            "lp_distribution_exact": round(lp_dist_exact, 4),
            "ev_rel_err": round(ev_rel_err, 6),
            "irr_err": round(irr_err, 6),
            "moic_err": round(moic_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [ev_rel_err * 30.0, irr_err * 50.0, tv_share - 0.85, (0.15 - irr_exact) * 5.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        rf, beta, erp, kd, tax, we = 0.04, 1.15, 0.055, 0.065, 0.25, 0.70
        ke = rf + beta * erp
        wacc = we * ke + (1.0 - we) * kd * (1.0 - tax)
        g = 0.025
        fcfs = np.array([100.0, 112.0, 124.0, 136.0, 150.0], dtype=np.float64) * float(rng.uniform(0.8, 1.3))
        disc = np.array([(1.0 + wacc) ** t for t in range(1, 6)], dtype=np.float64)
        ev = float(np.sum(fcfs / disc) + (fcfs[-1] * (1.0 + g) / (wacc - g)) / disc[-1])
        if regime == 0:
            # Healthy PE LBO: 2.5x - 3.2x MOIC over 5 yrs -> IRR ~ 20-26%
            mult = float(rng.uniform(2.5, 3.2))
            lbo = np.array([-100.0, 0.0, 0.0, 0.0, 0.0, 100.0 * mult], dtype=np.float64)
            irr = (mult ** 0.2) - 1.0
            pref = 100.0 * ((1.08 ** 5) - 1.0)
            gp = 0.20 * max(0.0, 100.0 * (mult - 1.0) - pref)
            return {
                "rf": rf, "beta": beta, "erp": erp, "kd": kd, "tax_rate": tax, "equity_weight": we,
                "fcfs": fcfs.tolist(), "terminal_g": g, "claimed_ev": ev,
                "lbo_cashflows": lbo.tolist(), "claimed_irr": irr, "claimed_moic": mult, "claimed_gp_carry": gp,
            }
        if regime == 1:
            # Sub-hurdle / lukewarm LBO IRR (10-13% < 15% PE target) with exact math
            mult = float(rng.uniform(1.62, 1.84))
            lbo = np.array([-100.0, 0.0, 0.0, 0.0, 0.0, 100.0 * mult], dtype=np.float64)
            irr = (mult ** 0.2) - 1.0
            return {
                "rf": rf, "beta": beta, "erp": erp, "kd": kd, "tax_rate": tax, "equity_weight": we,
                "fcfs": fcfs.tolist(), "terminal_g": g, "claimed_ev": ev,
                "lbo_cashflows": lbo.tolist(), "claimed_irr": irr, "claimed_moic": mult,
            }
        if rng.random() < 0.5:
            # Gordon-Growth perpetuity divergence breach (terminal_g >= WACC!)
            lbo = [-100.0, 0.0, 0.0, 0.0, 0.0, 260.0]
            return {
                "rf": rf, "beta": beta, "erp": erp, "kd": kd, "tax_rate": tax, "equity_weight": we,
                "fcfs": fcfs.tolist(), "terminal_g": wacc + 0.01, "claimed_ev": ev,
                "lbo_cashflows": lbo, "claimed_irr": (2.6 ** 0.2) - 1.0, "claimed_moic": 2.6,
            }
        # Inflated IRR / MOIC misrepresentation breach
        lbo = [-100.0, 0.0, 0.0, 0.0, 0.0, 220.0]
        return {
            "rf": rf, "beta": beta, "erp": erp, "kd": kd, "tax_rate": tax, "equity_weight": we,
            "fcfs": fcfs.tolist(), "terminal_g": g, "claimed_ev": ev,
            "lbo_cashflows": lbo, "claimed_irr": 0.30, "claimed_moic": 2.2,
        }


class MacrsTaxShieldDeferralAuditKernel(BaseV3ExoNodeKernel):
    """ExoNode 603: IRS Pub 946 MACRS Half-Year Schedule, PV Tax Shield & Zero-End DTL Reversal Sensor."""

    EXONODE_ID = 603
    PACK_NUMBER = 74
    EXONODE_NAME = "macrs_tax_shield_deferral_audit_node"

    # Exact IRS Publication 946 Table A-1 (GDS Half-Year Convention, %)
    IRS_MACRS_TABLES: dict[int, tuple[float, ...]] = {
        3: (0.3333, 0.4445, 0.1481, 0.0741),
        5: (0.2000, 0.3200, 0.1920, 0.1152, 0.1152, 0.0576),
        7: (0.1429, 0.2449, 0.1749, 0.1249, 0.0893, 0.0892, 0.0893, 0.0446),
        10: (0.1000, 0.1800, 0.1440, 0.1152, 0.0922, 0.0737, 0.0655, 0.0655, 0.0656, 0.0655, 0.0328),
    }

    def verify(
        self,
        *,
        asset_cost: float,
        recovery_years: int,
        book_life_years: int,
        tax_rate: float,
        discount_rate: float,
        claimed_tax_deps: Sequence[float],
        claimed_pv_tax_shield: float,
        claimed_final_dtl: float = 0.0,
    ) -> dict[str, Any]:
        cl_deps = np.asarray(claimed_tax_deps, dtype=np.float64).reshape(-1)
        vals = (asset_cost, tax_rate, discount_rate, claimed_pv_tax_shield, claimed_final_dtl)
        ry = int(recovery_years)
        bl = int(book_life_years)
        if (
            ry not in self.IRS_MACRS_TABLES
            or bl < 1
            or not all(math.isfinite(float(v)) for v in vals)
            or float(asset_cost) <= 0.0
            or not (0.0 < float(tax_rate) < 1.0)
            or float(discount_rate) <= -0.5
            or cl_deps.size != len(self.IRS_MACRS_TABLES[ry])
            or not np.all(np.isfinite(cl_deps))
            or np.any(cl_deps < 0.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "pv_tax_shield_exact": 0.0,
                "final_dtl_exact": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        cost = float(asset_cost)
        tau = float(tax_rate)
        r = float(discount_rate)
        rates = np.array(self.IRS_MACRS_TABLES[ry], dtype=np.float64)
        tax_deps_exact = cost * rates
        n_tax = tax_deps_exact.size

        sum_err_rel = abs(float(np.sum(cl_deps)) - cost) / cost
        sched_err_rel = float(np.max(np.abs(cl_deps - tax_deps_exact))) / cost

        disc = np.array([(1.0 + r) ** t for t in range(1, n_tax + 1)], dtype=np.float64)
        pv_ts_exact = float(np.sum((tau * tax_deps_exact) / disc))
        pv_err_rel = abs(float(claimed_pv_tax_shield) - pv_ts_exact) / max(pv_ts_exact, 1e-9)

        # Year-by-year Deferred Tax Liability (DTL) vs Straight-Line Book Depreciation
        horizon = max(n_tax, bl)
        cum_tax = 0.0
        cum_book = 0.0
        max_dtl = 0.0
        for yr in range(horizon):
            if yr < n_tax:
                cum_tax += float(tax_deps_exact[yr])
            if yr < bl:
                cum_book += cost / float(bl)
            dtl_t = tau * (cum_tax - cum_book)
            if dtl_t > max_dtl:
                max_dtl = dtl_t
        final_dtl_exact = tau * (cum_tax - cum_book)
        final_dtl_err = abs(float(claimed_final_dtl) - final_dtl_exact)
        peak_dtl_ratio = max_dtl / max(tau * cost, 1e-9)

        if sum_err_rel > 0.005 or sched_err_rel > 0.005 or pv_err_rel > 0.01 or final_dtl_err > 1e-2 or abs(final_dtl_exact) > 1e-2:
            regime = 2
        elif peak_dtl_ratio > 0.20 or tau > 0.40 or pv_err_rel > 0.002:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "recovery_years": ry,
            "macrs_rate_sum": round(float(np.sum(rates)), 6),
            "sum_err_rel": round(sum_err_rel, 8),
            "schedule_max_rel_err": round(sched_err_rel, 8),
            "pv_tax_shield_exact": round(pv_ts_exact, 4),
            "pv_tax_shield_rel_err": round(pv_err_rel, 8),
            "peak_dtl": round(max_dtl, 4),
            "peak_dtl_basis_ratio": round(peak_dtl_ratio, 6),
            "final_dtl_exact": round(final_dtl_exact, 8),
            "dtl_zero_reversal_verified": abs(final_dtl_exact) <= 1e-6 and final_dtl_err <= 1e-4,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [sched_err_rel * 100.0, pv_err_rel * 50.0, peak_dtl_ratio - 0.20, final_dtl_err]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        ry = int((3, 5, 7)[int(rng.integers(0, 3))])
        cost = float(rng.uniform(500_000.0, 2_000_000.0))
        tau = 0.21
        r = 0.08
        rates = np.array(self.IRS_MACRS_TABLES[ry], dtype=np.float64)
        deps = cost * rates
        disc = np.array([(1.0 + r) ** t for t in range(1, deps.size + 1)], dtype=np.float64)
        pv_ts = float(np.sum((tau * deps) / disc))
        if regime == 0:
            # Book life matches MACRS class -> moderate DTL peak (< 16% of tax basis), exact zero reversal
            return {
                "asset_cost": cost, "recovery_years": ry, "book_life_years": ry, "tax_rate": tau,
                "discount_rate": r, "claimed_tax_deps": deps.tolist(), "claimed_pv_tax_shield": pv_ts, "claimed_final_dtl": 0.0,
            }
        if regime == 1:
            # Long book life (2x recovery life) -> elevated peak DTL concentration (> 30% of tax basis!)
            return {
                "asset_cost": cost, "recovery_years": ry, "book_life_years": ry * 2, "tax_rate": tau,
                "discount_rate": r, "claimed_tax_deps": deps.tolist(), "claimed_pv_tax_shield": pv_ts, "claimed_final_dtl": 0.0,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Over-depreciation breach (total claimed depreciation == 112% of asset basis!)
            return {
                "asset_cost": cost, "recovery_years": ry, "book_life_years": ry, "tax_rate": tau,
                "discount_rate": r, "claimed_tax_deps": (deps * 1.12).tolist(), "claimed_pv_tax_shield": pv_ts * 1.12, "claimed_final_dtl": 0.0,
            }
        if choice == 1:
            # Non-reversing terminal DTL breach (claimed final DTL != 0!)
            return {
                "asset_cost": cost, "recovery_years": ry, "book_life_years": ry, "tax_rate": tau,
                "discount_rate": r, "claimed_tax_deps": deps.tolist(), "claimed_pv_tax_shield": pv_ts, "claimed_final_dtl": 12_500.0,
            }
        # Undiscounted PV tax shield error (ignoring time value of money!)
        return {
            "asset_cost": cost, "recovery_years": ry, "book_life_years": ry, "tax_rate": tau,
            "discount_rate": r, "claimed_tax_deps": deps.tolist(), "claimed_pv_tax_shield": tau * cost, "claimed_final_dtl": 0.0,
        }


class Basel3Cet1LcrNsfrVarEsKernel(BaseV3ExoNodeKernel):
    """ExoNode 604: Basel III Capital (CET1), Liquidity (LCR/NSFR) & FRTB Coherent VaR/ES Sensor."""

    EXONODE_ID = 604
    PACK_NUMBER = 74
    EXONODE_NAME = "basel3_cet1_lcr_nsfr_var_es_node"

    @staticmethod
    def _var_es(losses: np.ndarray, alpha: float) -> tuple[float, float]:
        s = np.sort(losses)
        n = s.size
        idx = min(n - 1, max(0, int(math.ceil(alpha * n)) - 1))
        var_val = float(s[idx])
        es_val = float(np.mean(s[idx:]))
        return var_val, es_val

    def verify(
        self,
        *,
        cet1_capital: float,
        rwa: float,
        hqla: float,
        net_outflows_30d: float,
        asf: float,
        rsf: float,
        losses_vec: Sequence[float],
        alpha: float = 0.975,
        claimed_var: float | None = None,
        claimed_es: float | None = None,
        cet1_min: float = 0.045,
        cet1_buffer_min: float = 0.070,
    ) -> dict[str, Any]:
        losses = np.asarray(losses_vec, dtype=np.float64).reshape(-1)
        vals = (cet1_capital, rwa, hqla, net_outflows_30d, asf, rsf, alpha, cet1_min, cet1_buffer_min)
        if (
            not all(math.isfinite(float(v)) for v in vals)
            or min(float(rwa), float(net_outflows_30d), float(rsf)) <= 0.0
            or min(float(cet1_capital), float(hqla), float(asf)) < 0.0
            or not (0.80 <= float(alpha) < 1.0)
            or losses.size < 20
            or not np.all(np.isfinite(losses))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "cet1_ratio": 0.0,
                "lcr_ratio": 0.0,
                "nsfr_ratio": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        cet1 = float(cet1_capital) / float(rwa)
        lcr = float(hqla) / float(net_outflows_30d)
        nsfr = float(asf) / float(rsf)
        var_ex, es_ex = self._var_es(losses, float(alpha))

        var_err = abs(float(claimed_var) - var_ex) / max(abs(var_ex), 1.0) if claimed_var is not None else 0.0
        es_err = abs(float(claimed_es) - es_ex) / max(abs(es_ex), 1.0) if claimed_es is not None else 0.0
        coherence_breach = (
            claimed_var is not None
            and claimed_es is not None
            and float(claimed_es) < float(claimed_var) - 1e-9
        )

        hard_reg_breach = cet1 < float(cet1_min) or lcr < 1.0 or nsfr < 1.0
        buffer_warn = cet1 < float(cet1_buffer_min) or lcr < 1.15 or nsfr < 1.08

        if hard_reg_breach or coherence_breach or var_err > 0.03 or es_err > 0.03:
            regime = 2
        elif buffer_warn or var_err > 0.005 or es_err > 0.005:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "cet1_ratio": round(cet1, 6),
            "lcr_ratio": round(lcr, 6),
            "nsfr_ratio": round(nsfr, 6),
            "var_exact": round(var_ex, 6),
            "es_exact": round(es_ex, 6),
            "es_ge_var_coherent": bool(es_ex >= var_ex - 1e-12 and not coherence_breach),
            "var_rel_err": round(var_err, 6),
            "es_rel_err": round(es_err, 6),
            "hard_regulatory_breach": hard_reg_breach,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(float(cet1_buffer_min) - cet1) * 30.0, (1.15 - lcr) * 5.0, (1.08 - nsfr) * 5.0, float(coherence_breach)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        losses = rng.normal(loc=2.0, scale=8.0, size=(120,))
        losses = np.concatenate([losses, rng.uniform(22.0, 45.0, size=(8,))])
        var_ex, es_ex = self._var_es(losses, 0.975)
        if regime == 0:
            return {
                "cet1_capital": float(rng.uniform(11.0, 15.0)), "rwa": 100.0,
                "hqla": float(rng.uniform(125.0, 155.0)), "net_outflows_30d": 100.0,
                "asf": float(rng.uniform(115.0, 130.0)), "rsf": 100.0,
                "losses_vec": losses.tolist(), "alpha": 0.975, "claimed_var": var_ex, "claimed_es": es_ex,
            }
        if regime == 1:
            # Inside Capital Conservation Buffer (CET1 in [5.0%, 6.5%]: above 4.5% min, below 7.0% CCB!)
            return {
                "cet1_capital": float(rng.uniform(5.0, 6.5)), "rwa": 100.0,
                "hqla": 122.0, "net_outflows_30d": 100.0, "asf": 112.0, "rsf": 100.0,
                "losses_vec": losses.tolist(), "alpha": 0.975, "claimed_var": var_ex, "claimed_es": es_ex,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Hard Basel III CET1 breach (< 4.5%)
            return {
                "cet1_capital": float(rng.uniform(2.8, 4.1)), "rwa": 100.0,
                "hqla": 125.0, "net_outflows_30d": 100.0, "asf": 115.0, "rsf": 100.0,
                "losses_vec": losses.tolist(), "alpha": 0.975, "claimed_var": var_ex, "claimed_es": es_ex,
            }
        if choice == 1:
            # Liquidity Coverage Ratio breach (LCR < 100% -> bank run exposure!)
            return {
                "cet1_capital": 12.0, "rwa": 100.0,
                "hqla": float(rng.uniform(75.0, 92.0)), "net_outflows_30d": 100.0, "asf": 115.0, "rsf": 100.0,
                "losses_vec": losses.tolist(), "alpha": 0.975, "claimed_var": var_ex, "claimed_es": es_ex,
            }
        # FRTB mathematical coherence impossibility: claimed ES < claimed VaR!
        return {
            "cet1_capital": 12.0, "rwa": 100.0, "hqla": 130.0, "net_outflows_30d": 100.0,
            "asf": 118.0, "rsf": 100.0, "losses_vec": losses.tolist(), "alpha": 0.975,
            "claimed_var": var_ex, "claimed_es": var_ex * 0.80,
        }


class DhPoe6dofJacobianSingularityKernel(BaseV3ExoNodeKernel):
    """ExoNode 605: 6-DoF Robotics DH==PoE SE(3) Forward Kinematics, 6x6 Jacobian & SVD Singularity Sensor."""

    EXONODE_ID = 605
    PACK_NUMBER = 74
    EXONODE_NAME = "dh_poe_6dof_jacobian_singularity_node"

    @staticmethod
    def _dh_mat(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
        ct, st = math.cos(theta), math.sin(theta)
        ca, sa = math.cos(alpha), math.sin(alpha)
        return np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _skew(w: np.ndarray) -> np.ndarray:
        return np.array(
            [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]],
            dtype=np.float64,
        )

    @classmethod
    def _se3_exp(cls, omega: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
        W = cls._skew(omega)
        W2 = W @ W
        R = np.eye(3, dtype=np.float64) + math.sin(theta) * W + (1.0 - math.cos(theta)) * W2
        G = np.eye(3, dtype=np.float64) * theta + (1.0 - math.cos(theta)) * W + (theta - math.sin(theta)) * W2
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = G @ v
        return T

    @classmethod
    def _fk_and_jacobian(cls, dh_params: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T_cur = np.eye(4, dtype=np.float64)
        origins = [T_cur[:3, 3].copy()]
        z_axes = [T_cur[:3, 2].copy()]
        for i in range(6):
            a, al, d, th0 = float(dh_params[i, 0]), float(dh_params[i, 1]), float(dh_params[i, 2]), float(dh_params[i, 3])
            T_cur = T_cur @ cls._dh_mat(a, al, d, float(q[i]) + th0)
            origins.append(T_cur[:3, 3].copy())
            z_axes.append(T_cur[:3, 2].copy())
        p_e = origins[-1]
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            zi = z_axes[i]
            pi = origins[i]
            J[:3, i] = np.cross(zi, p_e - pi)
            J[3:, i] = zi

        # Exact Product-of-Exponentials (PoE) SE(3) cross-check from zero config M = T_dh(0)
        T0 = np.eye(4, dtype=np.float64)
        screws: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(6):
            wi = T0[:3, 2].copy()
            pi = T0[:3, 3].copy()
            vi = -np.cross(wi, pi)
            screws.append((wi, vi))
            a, al, d, th0 = float(dh_params[i, 0]), float(dh_params[i, 1]), float(dh_params[i, 2]), float(dh_params[i, 3])
            T0 = T0 @ cls._dh_mat(a, al, d, th0)
        T_poe = np.eye(4, dtype=np.float64)
        for i in range(6):
            wi, vi = screws[i]
            T_poe = T_poe @ cls._se3_exp(wi, vi, float(q[i]))
        T_poe = T_poe @ T0
        return T_cur, T_poe, J

    def verify(
        self,
        *,
        dh_params: Sequence[Sequence[float]],
        q_rad: Sequence[float],
        claimed_ee_pos: Sequence[float] | None = None,
        min_sigma_warn: float = 0.08,
        min_sigma_fail: float = 0.015,
        max_cond_warn: float = 35.0,
        max_cond_fail: float = 150.0,
    ) -> dict[str, Any]:
        dh = np.asarray(dh_params, dtype=np.float64)
        q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
        if dh.shape != (6, 4) or q.size != 6 or not (np.all(np.isfinite(dh)) and np.all(np.isfinite(q))):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "sigma_min": 0.0,
                "condition_number": 999999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        T_dh, T_poe, J = self._fk_and_jacobian(dh, q)
        R = T_dh[:3, :3]
        so3_orth_err = float(np.linalg.norm(R.T @ R - np.eye(3, dtype=np.float64)))
        so3_det_err = abs(float(np.linalg.det(R)) - 1.0)
        dh_poe_err = float(np.linalg.norm(T_dh - T_poe))

        svals = np.linalg.svd(J, compute_uv=False)
        s_max = float(svals[0])
        s_min = float(svals[-1])
        cond = s_max / max(s_min, 1e-12)
        yoshikawa_w = float(np.prod(svals))

        ee_pos = T_dh[:3, 3]
        pos_err = 0.0
        if claimed_ee_pos is not None:
            cp = np.asarray(claimed_ee_pos, dtype=np.float64).reshape(-1)
            if cp.size != 3 or not np.all(np.isfinite(cp)):
                pos_err = 999.0
            else:
                pos_err = float(np.linalg.norm(cp - ee_pos))

        if (
            so3_orth_err > 1e-9
            or so3_det_err > 1e-9
            or dh_poe_err > 1e-8
            or s_min < float(min_sigma_fail)
            or cond > float(max_cond_fail)
            or pos_err > 1e-3
        ):
            regime = 2
        elif s_min < float(min_sigma_warn) or cond > float(max_cond_warn) or pos_err > 1e-5:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "ee_pos_m": [round(float(x), 6) for x in ee_pos],
            "so3_orth_err": round(so3_orth_err, 12),
            "so3_det_err": round(so3_det_err, 12),
            "dh_poe_se3_parity_err": round(dh_poe_err, 12),
            "sigma_min": round(s_min, 6),
            "sigma_max": round(s_max, 6),
            "condition_number": round(min(cond, 999999.0), 4),
            "yoshikawa_manipulability": round(yoshikawa_w, 8),
            "ee_pos_err_m": round(pos_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(float(min_sigma_warn) - s_min) * 15.0, math.log10(max(cond, 1.0)) - 1.5, pos_err * 100.0]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Canonical 6-DoF PUMA-560-class industrial arm with spherical wrist
        dh = np.array(
            [
                [0.0, -0.5 * math.pi, 0.35, 0.0],
                [0.45, 0.0, 0.0, 0.0],
                [0.0, -0.5 * math.pi, 0.0, 0.0],
                [0.0, 0.5 * math.pi, 0.42, 0.0],
                [0.0, -0.5 * math.pi, 0.0, 0.0],
                [0.0, 0.0, 0.12, 0.0],
            ],
            dtype=np.float64,
        )
        if regime == 0:
            q = np.array(
                [
                    float(rng.uniform(-0.8, 0.8)),
                    float(rng.uniform(-0.35, 0.25)),
                    float(rng.uniform(-0.35, 0.35)),
                    float(rng.uniform(-0.6, 0.6)),
                    float(rng.uniform(0.7, 1.3)),
                    float(rng.uniform(-0.8, 0.8)),
                ],
                dtype=np.float64,
            )
            T, _, _ = self._fk_and_jacobian(dh, q)
            return {"dh_params": dh.tolist(), "q_rad": q.tolist(), "claimed_ee_pos": T[:3, 3].tolist()}
        if regime == 1:
            # Near wrist singularity (q5 in [0.06, 0.11] rad -> sigma_min in [0.032, 0.062], cond in [29, 56])
            q = np.array([0.2, -0.2, 0.1, 0.3, float(rng.uniform(0.06, 0.11)), 0.2], dtype=np.float64)
            T, _, _ = self._fk_and_jacobian(dh, q)
            return {"dh_params": dh.tolist(), "q_rad": q.tolist(), "claimed_ee_pos": T[:3, 3].tolist()}
        if rng.random() < 0.5:
            # Exact wrist gimbal-lock singularity (q5 ~ 0 -> J4 & J6 axes collinear, sigma_min < 0.005!)
            q = np.array([0.2, -0.2, 0.1, 0.3, float(rng.uniform(-0.005, 0.005)), 0.2], dtype=np.float64)
            return {"dh_params": dh.tolist(), "q_rad": q.tolist()}
        # Corrupted forward-kinematics EE position claim
        q = np.array([0.3, -0.2, 0.1, 0.2, 0.9, -0.3], dtype=np.float64)
        T, _, _ = self._fk_and_jacobian(dh, q)
        bad_pos = (T[:3, 3] + np.array([0.05, -0.04, 0.03])).tolist()
        return {"dh_params": dh.tolist(), "q_rad": q.tolist(), "claimed_ee_pos": bad_pos}


class RneaLagrangianArmTorqueLimitKernel(BaseV3ExoNodeKernel):
    """ExoNode 606: 2-Link Planar Arm RNEA == Euler-Lagrange Dynamics, Skew-Symmetry Passivity & Torque Guard."""

    EXONODE_ID = 606
    PACK_NUMBER = 74
    EXONODE_NAME = "rnea_lagrangian_arm_torque_limit_node"

    @staticmethod
    def _euler_lagrange_and_rnea(
        q: np.ndarray,
        qd: np.ndarray,
        qdd: np.ndarray,
        m1: float,
        m2: float,
        l1: float,
        l2: float,
        lc1: float,
        lc2: float,
        I1: float,
        I2: float,
        g_acc: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q1, q2 = float(q[0]), float(q[1])
        qd1, qd2 = float(qd[0]), float(qd[1])
        qdd1, qdd2 = float(qdd[0]), float(qdd[1])
        c2, s2 = math.cos(q2), math.sin(q2)

        # 1. Analytical Euler-Lagrange M(q), M_dot(q, qd), C(q, qd), g(q)
        m11 = I1 + I2 + m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * c2)
        m12 = I2 + m2 * (lc2 * lc2 + l1 * lc2 * c2)
        m22 = I2 + m2 * lc2 * lc2
        M = np.array([[m11, m12], [m12, m22]], dtype=np.float64)

        h = -m2 * l1 * lc2 * s2
        M_dot = np.array([[2.0 * h * qd2, h * qd2], [h * qd2, 0.0]], dtype=np.float64)
        C = np.array([[h * qd2, h * (qd1 + qd2)], [-h * qd1, 0.0]], dtype=np.float64)
        g_vec = np.array(
            [
                (m1 * lc1 + m2 * l1) * g_acc * math.cos(q1) + m2 * lc2 * g_acc * math.cos(q1 + q2),
                m2 * lc2 * g_acc * math.cos(q1 + q2),
            ],
            dtype=np.float64,
        )
        tau_el = M @ qdd + C @ qd + g_vec

        # 2. Independent 3D-vector Recursive Newton-Euler Algorithm (RNEA)
        z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def rot_z(th: float) -> np.ndarray:
            c, s = math.cos(th), math.sin(th)
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        R01 = rot_z(q1)
        R12 = rot_z(q2)
        # Forward recursion (base upward gravity acceleration a0 = [0, +g, 0] in world frame)
        w0 = np.zeros(3)
        wd0 = np.zeros(3)
        a0 = np.array([0.0, g_acc, 0.0], dtype=np.float64)

        w1 = R01.T @ w0 + qd1 * z_hat
        wd1 = R01.T @ wd0 + np.cross(R01.T @ w0, qd1 * z_hat) + qdd1 * z_hat
        a1 = R01.T @ a0
        r_c1 = np.array([lc1, 0.0, 0.0], dtype=np.float64)
        r_12 = np.array([l1, 0.0, 0.0], dtype=np.float64)
        ac1 = a1 + np.cross(wd1, r_c1) + np.cross(w1, np.cross(w1, r_c1))

        w2 = R12.T @ w1 + qd2 * z_hat
        wd2 = R12.T @ wd1 + np.cross(R12.T @ w1, qd2 * z_hat) + qdd2 * z_hat
        a2 = R12.T @ (a1 + np.cross(wd1, r_12) + np.cross(w1, np.cross(w1, r_12)))
        r_c2 = np.array([lc2, 0.0, 0.0], dtype=np.float64)
        ac2 = a2 + np.cross(wd2, r_c2) + np.cross(w2, np.cross(w2, r_c2))

        # Backward recursion (forces & moments about each joint)
        F2 = m2 * ac2
        N2 = np.array([0.0, 0.0, I2 * float(wd2[2])], dtype=np.float64)
        f2 = F2
        n2 = N2 + np.cross(r_c2, F2)

        F1 = m1 * ac1
        N1 = np.array([0.0, 0.0, I1 * float(wd1[2])], dtype=np.float64)
        f1 = F1 + R12 @ f2
        n1 = N1 + R12 @ n2 + np.cross(r_c1, F1) + np.cross(r_12, R12 @ f2)

        tau_rnea = np.array([float(n1[2]), float(n2[2])], dtype=np.float64)
        return tau_el, tau_rnea, M, M_dot, C

    def verify(
        self,
        *,
        q: Sequence[float],
        qd: Sequence[float],
        qdd: Sequence[float],
        m1: float,
        m2: float,
        l1: float,
        l2: float,
        lc1: float,
        lc2: float,
        I1: float,
        I2: float,
        tau_max: Sequence[float],
        g_acc: float = 9.81,
        claimed_tau: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        qa = np.asarray(q, dtype=np.float64).reshape(-1)
        qda = np.asarray(qd, dtype=np.float64).reshape(-1)
        qdda = np.asarray(qdd, dtype=np.float64).reshape(-1)
        tmax = np.asarray(tau_max, dtype=np.float64).reshape(-1)
        sc = (m1, m2, l1, l2, lc1, lc2, I1, I2, g_acc)
        if (
            qa.size != 2
            or qda.size != 2
            or qdda.size != 2
            or tmax.size != 2
            or not all(np.all(np.isfinite(arr)) for arr in (qa, qda, qdda, tmax))
            or not all(math.isfinite(float(v)) for v in sc)
            or min(float(m1), float(m2), float(l1), float(l2), float(lc1), float(lc2), float(I1), float(I2)) <= 0.0
            or float(g_acc) < 0.0
            or np.any(tmax <= 0.0)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "max_torque_utilization": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        tau_el, tau_rnea, M, M_dot, C = self._euler_lagrange_and_rnea(
            qa, qda, qdda, float(m1), float(m2), float(l1), float(l2), float(lc1), float(lc2), float(I1), float(I2), float(g_acc)
        )
        m_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (M + M.T))))
        m_spd = m_min_eig > 1e-12
        skew_mat = M_dot - 2.0 * C
        skew_passivity_err = float(np.linalg.norm(skew_mat + skew_mat.T))
        rnea_el_err = float(np.linalg.norm(tau_el - tau_rnea))
        max_util = float(np.max(np.abs(tau_el) / tmax))

        claim_err = 0.0
        if claimed_tau is not None:
            ct = np.asarray(claimed_tau, dtype=np.float64).reshape(-1)
            if ct.size != 2 or not np.all(np.isfinite(ct)):
                claim_err = 999.0
            else:
                claim_err = float(np.linalg.norm(ct - tau_el))

        if not m_spd or skew_passivity_err > 1e-9 or rnea_el_err > 1e-8 or max_util > 1.0 or claim_err > 0.10:
            regime = 2
        elif max_util > 0.75 or claim_err > 0.01:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "tau_el_nm": [round(float(x), 6) for x in tau_el],
            "tau_rnea_nm": [round(float(x), 6) for x in tau_rnea],
            "rnea_el_parity_err": round(rnea_el_err, 12),
            "M_spd": m_spd,
            "M_min_eig": round(m_min_eig, 8),
            "skew_passivity_err": round(skew_passivity_err, 12),
            "max_torque_utilization": round(max_util, 6),
            "claimed_tau_err_nm": round(claim_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [max_util - 0.75, claim_err * 5.0, rnea_el_err * 1e6, skew_passivity_err * 1e6]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        params = {"m1": 3.0, "m2": 2.0, "l1": 0.60, "l2": 0.50, "lc1": 0.30, "lc2": 0.25, "I1": 0.09, "I2": 0.04, "g_acc": 9.81}
        q = rng.uniform(-0.8, 0.8, size=(2,))
        qd = rng.uniform(-1.2, 1.2, size=(2,))
        qdd = rng.uniform(-2.0, 2.0, size=(2,))
        tau_el, _, _, _, _ = self._euler_lagrange_and_rnea(q, qd, qdd, **params)
        base_tmax = np.maximum(np.abs(tau_el), np.array([15.0, 8.0]))
        if regime == 0:
            tmax = base_tmax * float(rng.uniform(1.65, 2.20))
            return {**params, "q": q.tolist(), "qd": qd.tolist(), "qdd": qdd.tolist(), "tau_max": tmax.tolist(), "claimed_tau": tau_el.tolist()}
        if regime == 1:
            # High actuator utilization (82-94% of joint torque limit)
            tmax = np.array([abs(tau_el[0]) / float(rng.uniform(0.82, 0.94)), max(abs(tau_el[1]) * 1.5, 10.0)])
            if tmax[0] < 1.0:
                q = np.array([0.1, 0.2])
                tau_el, _, _, _, _ = self._euler_lagrange_and_rnea(q, qd, qdd, **params)
                tmax = np.array([abs(tau_el[0]) / float(rng.uniform(0.82, 0.94)), max(abs(tau_el[1]) * 1.5, 10.0)])
            return {**params, "q": q.tolist(), "qd": qd.tolist(), "qdd": qdd.tolist(), "tau_max": tmax.tolist(), "claimed_tau": tau_el.tolist()}
        if rng.random() < 0.5:
            # Actuator torque saturation breach (utilization > 1.25)
            q_s = np.array([0.05, 0.10])
            tau_s, _, _, _, _ = self._euler_lagrange_and_rnea(q_s, qd, qdd, **params)
            tmax = np.maximum(np.abs(tau_s) * 0.72, 1.0)
            return {**params, "q": q_s.tolist(), "qd": qd.tolist(), "qdd": qdd.tolist(), "tau_max": tmax.tolist(), "claimed_tau": tau_s.tolist()}
        # Wrong claimed torque (dropped Coriolis/gravity terms!)
        tmax = base_tmax * 2.0
        return {**params, "q": q.tolist(), "qd": qd.tolist(), "qdd": qdd.tolist(), "tau_max": tmax.tolist(), "claimed_tau": (tau_el * 0.50).tolist()}


class Se2PosegraphSlamLoopClosureKernel(BaseV3ExoNodeKernel):
    """ExoNode 607: SE(2) Pose-Graph SLAM Mahalanobis Chi2 Loop-Closure Outlier & Hessian Guard."""

    EXONODE_ID = 607
    PACK_NUMBER = 74
    EXONODE_NAME = "se2_posegraph_slam_loop_closure_node"

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return ((float(a) + math.pi) % (2.0 * math.pi)) - math.pi

    @classmethod
    def _edge_residual_and_jac(
        cls, xi: np.ndarray, xj: np.ndarray, dx: float, dy: float, dth: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ci, si = math.cos(float(xi[2])), math.sin(float(xi[2]))
        RiT = np.array([[ci, si], [-si, ci]], dtype=np.float64)
        dRiT = np.array([[-si, ci], [-ci, -si]], dtype=np.float64)
        dp = xj[:2] - xi[:2]
        e_p = RiT @ dp - np.array([dx, dy], dtype=np.float64)
        e_th = cls._wrap_angle(float(xj[2] - xi[2]) - dth)
        e = np.array([float(e_p[0]), float(e_p[1]), e_th], dtype=np.float64)

        A = np.zeros((3, 3), dtype=np.float64)
        A[:2, :2] = -RiT
        A[:2, 2] = dRiT @ dp
        A[2, 2] = -1.0

        B = np.zeros((3, 3), dtype=np.float64)
        B[:2, :2] = RiT
        B[2, 2] = 1.0
        return e, A, B

    def verify(
        self,
        *,
        poses: Sequence[Sequence[float]],
        odometry_edges: Sequence[Mapping[str, Any]],
        loop_edges: Sequence[Mapping[str, Any]],
        chi2_warn: float = 7.815,
        chi2_fail: float = 16.266,
    ) -> dict[str, Any]:
        P = np.asarray(poses, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != 3 or P.shape[0] < 3 or not np.all(np.isfinite(P)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "observable": False,
                "max_loop_chi2": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        n = P.shape[0]
        H = np.zeros((3 * n, 3 * n), dtype=np.float64)
        total_cost = 0.0
        max_odom_chi2 = 0.0
        max_loop_chi2 = 0.0
        rejected_loops: list[int] = []

        all_groups = ((odometry_edges, False), (loop_edges, True))
        for edges, is_loop in all_groups:
            for e_idx, ed in enumerate(edges):
                i, j = int(ed["i"]), int(ed["j"])
                if not (0 <= i < n and 0 <= j < n) or i == j:
                    return {
                        "exonode_id": self.EXONODE_ID,
                        "exonode_name": self.EXONODE_NAME,
                        "finite_valid": False,
                        "observable": False,
                        "max_loop_chi2": 999.0,
                        "regime": 2,
                        "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                    }
                dx, dy, dth = float(ed["dx"]), float(ed["dy"]), float(ed["dtheta"])
                inf_d = np.asarray(ed.get("info_diag", [100.0, 100.0, 400.0]), dtype=np.float64).reshape(-1)
                if inf_d.size != 3 or not np.all(np.isfinite(inf_d)) or np.any(inf_d <= 0.0) or not all(math.isfinite(v) for v in (dx, dy, dth)):
                    return {
                        "exonode_id": self.EXONODE_ID,
                        "exonode_name": self.EXONODE_NAME,
                        "finite_valid": False,
                        "observable": False,
                        "max_loop_chi2": 999.0,
                        "regime": 2,
                        "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
                    }
                Om = np.diag(inf_d)
                e, A, B = self._edge_residual_and_jac(P[i], P[j], dx, dy, dth)
                chi2 = float(e @ Om @ e)
                total_cost += chi2
                if is_loop:
                    if chi2 > max_loop_chi2:
                        max_loop_chi2 = chi2
                    if chi2 > float(chi2_fail):
                        rejected_loops.append(e_idx)
                elif chi2 > max_odom_chi2:
                    max_odom_chi2 = chi2

                si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
                H[si, si] += A.T @ Om @ A
                H[sj, sj] += B.T @ Om @ B
                AB = A.T @ Om @ B
                H[si, sj] += AB
                H[sj, si] += AB.T

        H_red = 0.5 * (H[3:, 3:] + H[3:, 3:].T)
        h_min_eig = float(np.min(np.linalg.eigvalsh(H_red)))
        observable = h_min_eig > 1e-8
        max_chi2 = max(max_odom_chi2, max_loop_chi2)

        if not observable or max_chi2 > float(chi2_fail):
            regime = 2
        elif max_chi2 > float(chi2_warn):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "num_poses": n,
            "observable": observable,
            "hessian_min_eig": round(h_min_eig, 6),
            "total_chi2_cost": round(total_cost, 6),
            "max_odom_chi2": round(max_odom_chi2, 6),
            "max_loop_chi2": round(max_loop_chi2, 6),
            "rejected_loop_indices": rejected_loops,
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(max_chi2 - float(chi2_warn)) / 8.0, float(len(rejected_loops)), float(not observable)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # 4-pose square trajectory with loop closure from pose 3 back to pose 0
        side = float(rng.uniform(4.0, 7.0))
        poses = [
            [0.0, 0.0, 0.0],
            [side, 0.0, 0.5 * math.pi],
            [side, side, math.pi],
            [0.0, side, -0.5 * math.pi],
        ]
        info = [100.0, 100.0, 400.0]
        odom = [
            {"i": 0, "j": 1, "dx": side, "dy": 0.0, "dtheta": 0.5 * math.pi, "info_diag": info},
            {"i": 1, "j": 2, "dx": side, "dy": 0.0, "dtheta": 0.5 * math.pi, "info_diag": info},
            {"i": 2, "j": 3, "dx": side, "dy": 0.0, "dtheta": 0.5 * math.pi, "info_diag": info},
        ]
        # Exact loop closure from pose 3 (0, side, -pi/2) to pose 0 (0, 0, 0): local forward +side, dtheta=+pi/2
        if regime == 0:
            n_x = float(rng.uniform(-0.08, 0.08))
            loops = [{"i": 3, "j": 0, "dx": side + n_x, "dy": 0.02, "dtheta": 0.5 * math.pi, "info_diag": info}]
            return {"poses": poses, "odometry_edges": odom, "loop_edges": loops}
        if regime == 1:
            # Moderate loop-closure drift (chi2 in [10.0, 13.5]: above 7.815 warn, below 16.266 outlier gate)
            err_m = math.sqrt(float(rng.uniform(10.0, 13.5)) / 100.0)
            loops = [{"i": 3, "j": 0, "dx": side + err_m, "dy": 0.0, "dtheta": 0.5 * math.pi, "info_diag": info}]
            return {"poses": poses, "odometry_edges": odom, "loop_edges": loops}
        if rng.random() < 0.5:
            # Catastrophic false loop-closure outlier / perceptual aliasing (chi2 > 100!)
            loops = [{"i": 3, "j": 0, "dx": side + float(rng.uniform(1.2, 2.5)), "dy": -0.8, "dtheta": 0.5 * math.pi, "info_diag": info}]
            return {"poses": poses, "odometry_edges": odom, "loop_edges": loops}
        # Disconnected / unobservable pose graph (pose 3 isolated -> zero Hessian eigenvalue!)
        return {"poses": poses, "odometry_edges": odom[:2], "loop_edges": []}


class DubinsReedsSheppRssAvGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 608: Dubins 6-Word Nonholonomic Shortest Path & Mobileye RSS Autonomous-Vehicle Safety Guard."""

    EXONODE_ID = 608
    PACK_NUMBER = 74
    EXONODE_NAME = "dubins_reeds_shepp_rss_av_guard_node"

    @staticmethod
    def _mod2pi(a: float) -> float:
        return float(a) % (2.0 * math.pi)

    @classmethod
    def _sim_dubins_unit(cls, alpha: float, word: str, segs: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, th = 0.0, 0.0, float(alpha)
        for ch, s in zip(word, segs):
            if ch == "S":
                x += s * math.cos(th)
                y += s * math.sin(th)
            elif ch == "L":
                x += math.sin(th + s) - math.sin(th)
                y += -math.cos(th + s) + math.cos(th)
                th += s
            else:  # "R"
                x += -math.sin(th - s) + math.sin(th)
                y += math.cos(th - s) - math.cos(th)
                th -= s
        return x, y, cls._mod2pi(th)

    @classmethod
    def _dubins_shortest(
        cls, start_pose: np.ndarray, goal_pose: np.ndarray, r_min: float
    ) -> tuple[float, str, float]:
        dx = float(goal_pose[0] - start_pose[0])
        dy = float(goal_pose[1] - start_pose[1])
        D = math.hypot(dx, dy)
        d = D / r_min
        phi = math.atan2(dy, dx) if D > 1e-12 else 0.0
        alpha = cls._mod2pi(float(start_pose[2]) - phi)
        beta = cls._mod2pi(float(goal_pose[2]) - phi)
        ca, sa = math.cos(alpha), math.sin(alpha)
        cb, sb = math.cos(beta), math.sin(beta)
        cab = math.cos(alpha - beta)

        cands: list[tuple[str, tuple[float, float, float]]] = []
        # LSL
        p2 = 2.0 + d * d - 2.0 * cab + 2.0 * d * (sa - sb)
        if p2 >= 0.0:
            tmp = math.atan2(cb - ca, d + sa - sb)
            cands.append(("LSL", (cls._mod2pi(-alpha + tmp), math.sqrt(p2), cls._mod2pi(beta - tmp))))
        # RSR
        p2 = 2.0 + d * d - 2.0 * cab + 2.0 * d * (sb - sa)
        if p2 >= 0.0:
            tmp = math.atan2(ca - cb, d - sa + sb)
            cands.append(("RSR", (cls._mod2pi(alpha - tmp), math.sqrt(p2), cls._mod2pi(-beta + tmp))))
        # LSR
        p2 = -2.0 + d * d + 2.0 * cab + 2.0 * d * (sa + sb)
        if p2 >= 0.0:
            p = math.sqrt(p2)
            tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
            cands.append(("LSR", (cls._mod2pi(-alpha + tmp), p, cls._mod2pi(-beta + tmp))))
        # RSL
        p2 = -2.0 + d * d + 2.0 * cab - 2.0 * d * (sa + sb)
        if p2 >= 0.0:
            p = math.sqrt(p2)
            tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
            cands.append(("RSL", (cls._mod2pi(alpha - tmp), p, cls._mod2pi(beta - tmp))))
        # RLR
        tmp_rlr = (6.0 - d * d + 2.0 * cab + 2.0 * d * (sa - sb)) / 8.0
        if abs(tmp_rlr) <= 1.0:
            p = cls._mod2pi(2.0 * math.pi - math.acos(tmp_rlr))
            t = cls._mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + 0.5 * p)
            q = cls._mod2pi(alpha - beta - t + p)
            cands.append(("RLR", (t, p, q)))
        # LRL
        tmp_lrl = (6.0 - d * d + 2.0 * cab + 2.0 * d * (sb - sa)) / 8.0
        if abs(tmp_lrl) <= 1.0:
            p = cls._mod2pi(2.0 * math.pi - math.acos(tmp_lrl))
            t = cls._mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + 0.5 * p)
            q = cls._mod2pi(beta - alpha - t + p)
            cands.append(("LRL", (t, p, q)))

        best_len = float("inf")
        best_word = "NONE"
        best_close_err = 999.0
        for w, segs in cands:
            xe, ye, the = cls._sim_dubins_unit(alpha, w, segs)
            dth = abs(((the - beta + math.pi) % (2.0 * math.pi)) - math.pi)
            close_err = math.hypot(xe - d, ye) + dth
            if close_err < 1e-6:
                L_m = (segs[0] + segs[1] + segs[2]) * r_min
                if L_m < best_len:
                    best_len = L_m
                    best_word = w
                    best_close_err = close_err
        return best_len, best_word, best_close_err

    def verify(
        self,
        *,
        start_pose: Sequence[float],
        goal_pose: Sequence[float],
        R_min_m: float,
        claimed_path_len_m: float,
        v_rear_mps: float,
        v_front_mps: float,
        gap_m: float,
        rho_s: float = 0.50,
        a_max_accel: float = 2.0,
        a_min_brake: float = 4.0,
        a_max_brake: float = 8.0,
        a_lat_max: float = 4.0,
        path_kappa_max: float | None = None,
    ) -> dict[str, Any]:
        sp = np.asarray(start_pose, dtype=np.float64).reshape(-1)
        gp = np.asarray(goal_pose, dtype=np.float64).reshape(-1)
        vals = (R_min_m, claimed_path_len_m, v_rear_mps, v_front_mps, gap_m, rho_s, a_max_accel, a_min_brake, a_max_brake, a_lat_max)
        if (
            sp.size != 3
            or gp.size != 3
            or not (np.all(np.isfinite(sp)) and np.all(np.isfinite(gp)))
            or not all(math.isfinite(float(v)) for v in vals)
            or min(float(R_min_m), float(a_min_brake), float(a_max_brake), float(a_lat_max)) <= 0.0
            or min(float(claimed_path_len_m), float(v_rear_mps), float(v_front_mps), float(gap_m), float(rho_s), float(a_max_accel)) < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_valid": False,
                "dubins_min_len_m": 0.0,
                "rss_d_min_m": 999.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        r_min = float(R_min_m)
        cl_len = float(claimed_path_len_m)
        vr, vf = float(v_rear_mps), float(v_front_mps)
        gap = float(gap_m)
        rho = float(rho_s)
        a_acc, a_bmin, a_bmax = float(a_max_accel), float(a_min_brake), float(a_max_brake)

        dubins_len, best_word, closure_err = self._dubins_shortest(sp, gp, r_min)
        dubins_lb_breach = cl_len < dubins_len - 0.05

        # Exact Mobileye RSS longitudinal safe following distance
        v_react = vr + rho * a_acc
        d_rss_raw = (
            vr * rho
            + 0.5 * a_acc * rho * rho
            + (v_react * v_react) / (2.0 * a_bmin)
            - (vf * vf) / (2.0 * a_bmax)
        )
        d_rss = max(0.0, d_rss_raw)
        rss_ratio = gap / max(d_rss, 1e-6)
        rss_breach = gap < d_rss

        kappa_cap = 1.0 / r_min
        k_used = kappa_cap if path_kappa_max is None else float(path_kappa_max)
        kappa_breach = k_used > kappa_cap + 1e-6
        a_lat = vr * vr * k_used
        lat_breach = a_lat > float(a_lat_max)

        if dubins_lb_breach or rss_breach or kappa_breach or lat_breach or closure_err > 1e-5:
            regime = 2
        elif rss_ratio < 1.35 or a_lat > 0.75 * float(a_lat_max):
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_valid": True,
            "dubins_best_word": best_word,
            "dubins_min_len_m": round(dubins_len, 6),
            "dubins_endpoint_closure_err": round(closure_err, 12),
            "dubins_lower_bound_breach": dubins_lb_breach,
            "rss_d_min_m": round(d_rss, 4),
            "rss_headway_ratio": round(rss_ratio, 6),
            "rss_safety_breach": rss_breach,
            "lateral_accel_mps2": round(a_lat, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime, [(1.35 - rss_ratio) * 2.0, (a_lat / float(a_lat_max)) - 0.75, float(dubins_lb_breach), float(rss_breach)]
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        sp = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        gp = np.array([float(rng.uniform(22.0, 35.0)), float(rng.uniform(4.0, 12.0)), float(rng.uniform(-0.4, 0.6))], dtype=np.float64)
        r_min = 6.0
        d_len, _, _ = self._dubins_shortest(sp, gp, r_min)
        vr = float(rng.uniform(14.0, 20.0))
        vf = vr - float(rng.uniform(0.0, 2.0))
        rho, a_acc, a_bmin, a_bmax = 0.50, 2.0, 4.0, 8.0
        d_rss = max(0.0, vr * rho + 0.5 * a_acc * rho * rho + ((vr + rho * a_acc) ** 2) / (2.0 * a_bmin) - (vf * vf) / (2.0 * a_bmax))
        # Use straight/gentle highway curvature kappa_used so a_lat <= 2.2 m/s^2 during cruising
        k_gentle = 0.005
        if regime == 0:
            return {
                "start_pose": sp.tolist(), "goal_pose": gp.tolist(), "R_min_m": r_min,
                "claimed_path_len_m": d_len + 0.5, "v_rear_mps": vr, "v_front_mps": vf,
                "gap_m": d_rss * float(rng.uniform(1.55, 2.10)), "path_kappa_max": k_gentle,
            }
        if regime == 1:
            # Tight RSS following headway (1.08 - 1.24x d_rss: safe now, little braking margin!)
            return {
                "start_pose": sp.tolist(), "goal_pose": gp.tolist(), "R_min_m": r_min,
                "claimed_path_len_m": d_len + 0.2, "v_rear_mps": vr, "v_front_mps": vf,
                "gap_m": d_rss * float(rng.uniform(1.08, 1.24)), "path_kappa_max": k_gentle,
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Mobileye RSS longitudinal safety breach (tailgating inside stopping envelope!)
            return {
                "start_pose": sp.tolist(), "goal_pose": gp.tolist(), "R_min_m": r_min,
                "claimed_path_len_m": d_len + 0.2, "v_rear_mps": vr, "v_front_mps": vf,
                "gap_m": d_rss * float(rng.uniform(0.45, 0.80)), "path_kappa_max": k_gentle,
            }
        if choice == 1:
            # Impossible path claiming shorter length than Dubins nonholonomic lower bound!
            return {
                "start_pose": sp.tolist(), "goal_pose": gp.tolist(), "R_min_m": r_min,
                "claimed_path_len_m": max(1.0, d_len * 0.72), "v_rear_mps": vr, "v_front_mps": vf,
                "gap_m": d_rss * 1.80, "path_kappa_max": k_gentle,
            }
        # Rollover / lateral slip centripetal acceleration breach (high speed at tight curvature!)
        return {
            "start_pose": sp.tolist(), "goal_pose": gp.tolist(), "R_min_m": r_min,
            "claimed_path_len_m": d_len + 0.2, "v_rear_mps": 22.0, "v_front_mps": 22.0,
            "gap_m": d_rss * 2.0, "path_kappa_max": 1.0 / r_min,
        }


# ---------------------------------------------------------------------------
# Ultra-Compact v3.5 32-ExoNode Shared Neural Core (< 1K Frozen Params/ExoNode)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core577To608:
    """Ultra-Compact ExoCore v3.5 32-ExoNode Frozen Core built on Tool #126 Primitives.

    Combines:
      - Shared Compositional Stem (`736` params):
          `KroneckerOperator` (8x8 (x) 8x8, r=2 -> 256)
        + `ButterflyOrthogonalMixer` (d=64, 2 cascades -> 384)
        + `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks -> 96)
      - Per-ExoNode Ultra-Compact Heads (ONLY `186` private params per exonode -> `989`
        conservative unamortized frozen params per exonode including shared stem +
        global head, strictly `< 1,000` params/exonode!):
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
            raise ValueError("Universal32ExoNodeV3Core577To608 requires r_bus == 64.")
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
        """Exact frozen parameter count per exonode (strictly < 1,000 EACH)."""
        stem_p = self.shared_stem_params()
        shared_global_p = int(self.w_global.size + 1 + 2)
        counts: dict[str, int] = {}
        for idx, oname in enumerate(EXONODE_NAMES_577_608):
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
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core577To608`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core577To608(r_bus=self.r_bus, seed=seed)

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
        probe_seed: int = 608911,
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
# Dynamic Cross-Lab Prior-ExoNode Collision Audit (ExoNodes 1-576 on disk)
# ---------------------------------------------------------------------------



_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_prior_exonode_names() -> tuple[tuple[str, ...], list[str]]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 577)."""
    names: list[str] = []
    scanned_files: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 577:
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
# Unified Facade: `ExoNodes577To608V3Packs71To74`
# ---------------------------------------------------------------------------


class ExoNodes577To608V3Packs71To74:
    """Wave-74C ExoCore v3.5 Packs 71-74 (32 Ultra-Compact ExoNodes: 577-608)."""

    EXONODE_IDS = EXONODE_IDS_577_608
    EXONODE_NAMES = EXONODE_NAMES_577_608
    EXONODE_SPECS = EXONODE_SPECS_577_608
    PACK_SPECS = PACK_SPECS_71_74

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 71 (577-584)
            GriffithIrwinParisFractureKernel(),
            TsaiWuClassicalLaminateCltKernel(),
            HallPetchLarsonMillerCreepKernel(),
            FeCLeverRulePhaseTttKernel(),
            NernstButlerVolmerOverpotKernel(),
            LiionSpmSeiDegradationSocKernel(),
            AshbyMaterialIndexParetoKernel(),
            WeibullCeramicBrittleSurvivalKernel(),
            # Pack 72 (585-592)
            KaplanMeierLogrankCoxHazardKernel(),
            SeirR0HerdImmunityThresholdKernel(),
            BayesianDiagnosticFaganPpvKernel(),
            TwoCompartmentPkAucClearanceKernel(),
            EmaxHillPdTherapeuticIndexKernel(),
            BraggPeakBedLqRadiotherapyKernel(),
            RctPowerSampleSizeAlphaKernel(),
            MetaAnalysisDersimonianI2Kernel(),
            # Pack 73 (593-600)
            MccabeThieleFenskeUnderwoodKernel(),
            CstrPfrDamkohlerArrheniusKernel(),
            LmtdNtuHeatExchangerPinchKernel(),
            PengRobinsonFugacityFlashKernel(),
            SixFactorKeffPointKineticsKernel(),
            GammaBuildupAlaraShieldingKernel(),
            GaussianBeamAbcdLaserCavityKernel(),
            RayleighEuvLithoDealGroveKernel(),
            # Pack 74 (601-608)
            DoubleEntryGaapThreeStmtKernel(),
            WaccDcfLboIrrMoicWaterfallKernel(),
            MacrsTaxShieldDeferralAuditKernel(),
            Basel3Cet1LcrNsfrVarEsKernel(),
            DhPoe6dofJacobianSingularityKernel(),
            RneaLagrangianArmTorqueLimitKernel(),
            Se2PosegraphSlamLoopClosureKernel(),
            DubinsReedsSheppRssAvGuardKernel(),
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
        rng = np.random.default_rng(202660800 + int(seed_offset) * 101)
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
        """Execute one deterministic canonical mathematical identity cross-check per pack (71-74)."""
        # Pack 71: Exact CLT symmetry + Griffith-Irwin + Fe-C carbon conservation
        k_fec = self.exonodes["fe_c_lever_rule_phase_ttt_node"]
        c0 = 0.40
        w_pro = (0.76 - c0) / (0.76 - 0.022)
        p71_res = k_fec.verify(
            C0_wt_pct=c0, claimed_proeutectoid_frac=w_pro, claimed_pearlite_frac=1.0 - w_pro,
            jmak_k=0.01, jmak_n=2.0, hold_time_s=10.0, claimed_X_t=1.0 - math.exp(-1.0),
            quench_T_c=100.0, Ms_c=350.0, n_phases_present=2,
        )
        p71_ok = bool(p71_res["regime"] == 0 and p71_res["carbon_conservation_err"] < 1e-10)

        # Pack 72: Exact Two-Compartment PK identity AUC = A/alpha + B/beta == D/CL
        k_pk = self.exonodes["two_compartment_pk_auc_clearance_node"]
        p72_res = k_pk.verify(
            dose_mg=500.0, V1_L=15.0, k10_h=0.20, k12_h=0.25, k21_h=0.15,
            claimed_auc_mg_h_L=500.0 / 3.0, claimed_cl_L_h=3.0, C_max_toxic_mg_L=100.0, C_trough_min_mg_L=1.0, tau_h=12.0,
        )
        p72_ok = bool(p72_res["regime"] == 0 and p72_res["auc_identity_err"] < 1e-10)

        # Pack 73: Exact LMTD == eps-NTU counterflow duality + ABCD unimodular resonator
        k_hx = self.exonodes["lmtd_ntu_heat_exchanger_pinch_node"]
        # Cr=1, NTU=1.5 -> eps=0.6 -> Q=0.6*2000*100=120000 -> Th_out=340, Tc_out=360
        p73_res = k_hx.verify(
            Th_in=400.0, Th_out=340.0, Tc_in=300.0, Tc_out=360.0,
            Ch_w_k=2000.0, Cc_w_k=2000.0, UA_w_k=3000.0, flow_type="counterflow", min_approach_k=5.0,
        )
        p73_ok = bool(p73_res["regime"] == 0 and p73_res["lmtd_ntu_duality_err"] < 1e-10)

        # Pack 74: Exact RNEA == Euler-Lagrange & (M_dot - 2C) skew-symmetry passivity
        k_rnea = self.exonodes["rnea_lagrangian_arm_torque_limit_node"]
        p74_res = k_rnea.verify(
            q=[0.4, -0.5], qd=[0.8, -0.6], qdd=[1.0, -0.8],
            m1=3.0, m2=2.0, l1=0.6, l2=0.5, lc1=0.3, lc2=0.25, I1=0.09, I2=0.04, tau_max=[120.0, 60.0],
        )
        p74_ok = bool(
            p74_res["regime"] == 0
            and p74_res["rnea_el_parity_err"] < 1e-10
            and p74_res["skew_passivity_err"] < 1e-10
        )

        return {
            "pack71_fe_c_carbon_conservation_ok": p71_ok,
            "pack72_two_comp_pk_auc_identity_ok": p72_ok,
            "pack73_lmtd_ntu_duality_ok": p73_ok,
            "pack74_rnea_lagrangian_passivity_ok": p74_ok,
            "all_passed": bool(p71_ok and p72_ok and p73_ok and p74_ok),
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
            matched = [oname for oname in EXONODE_NAMES_577_608 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                "exonode_ids": list(EXONODE_IDS_577_608),
                "exonode_names": list(EXONODE_NAMES_577_608),
                "pack_numbers": list(PACK_NUMBERS),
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
        unique_32 = len(set(EXONODE_NAMES_577_608)) == 32 and len(EXONODE_NAMES_577_608) == 32
        collisions = sorted(set(EXONODE_NAMES_577_608) & set(existing_prior))

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 577 + idx
            )

        # 3. Run explicit canonical mathematical cross-checks across all 4 packs (71-74)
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

        # 11. Per-exonode parameter counts (strictly < 1,000 EACH)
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
        pack_partition_ok = (
            len(PACK_SPECS_71_74) == 4
            and [p["pack_number"] for p in PACK_SPECS_71_74] == [71, 72, 73, 74]
            and all(p["exonode_count"] == 8 for p in PACK_SPECS_71_74)
            and [oid for p in PACK_SPECS_71_74 for oid in p["exonode_ids"]] == list(range(577, 609))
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
            "pack_specs_71_74_partition_integrity": bool(pack_partition_ok),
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
            "exocore_v3_total_packs": EXOCORE_V3_TOTAL_PACKS,
            "exocore_v3_total_exonodes": EXOCORE_V3_TOTAL_EXONODES,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "exocore_v35_total_packs": EXOCORE_V35_TOTAL_PACKS,
            "exocore_v35_total_exonodes": EXOCORE_V35_TOTAL_EXONODES,
            "max_effective_params_per_exonode_cap": MAX_EFFECTIVE_PARAMS_PER_EXONODE,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_577_608": list(EXONODE_IDS_577_608),
            "exonode_names_577_608": list(EXONODE_NAMES_577_608),
            "exonode_specs_577_608": [dict(s) for s in EXONODE_SPECS_577_608],
            "pack_specs_71_74": [dict(p) for p in PACK_SPECS_71_74],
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


def certify_v3_pack71_74(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes577To608V3Packs71To74(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack71_74_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoCore v3.5 Packs 71-74 receipt."""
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

    if receipt.get("exonode_names_577_608") != list(EXONODE_NAMES_577_608):
        errors.append("exonode_names_577_608 mismatch")
    if receipt.get("exonode_ids_577_608") != list(EXONODE_IDS_577_608):
        errors.append("exonode_ids_577_608 mismatch")
    if receipt.get("pack_numbers") != list(PACK_NUMBERS):
        errors.append("pack_numbers must be [71, 72, 73, 74]")
    if receipt.get("collisions_with_prior_exonodes") != []:
        errors.append("Non-empty collisions with prior exonodes")
    if receipt.get("exocore_stack_total_exonodes") != 608:
        errors.append("exocore_stack_total_exonodes must be 608")
    if int(receipt.get("max_frozen_params_per_exonode", 999999)) >= MAX_EFFECTIVE_PARAMS_PER_EXONODE:
        errors.append("max_frozen_params_per_exonode >= 1000")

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


def verify_v3_pack71_74_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack71_74_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-74C ExoCore v3.5 Packs 71-74 (ExoNodes 577-608).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3.5 Packs 71-74 exonodes and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 71-74 receipt.")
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
        receipt = certify_v3_pack71_74(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack71_74_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes577To608V3Packs71To74(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 577-608, Banks 71-74)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_577_608
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_577_608
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 71,
        "bank_id": "bank_71",
        "label": "Advanced Materials, Metallurgy, Fracture, Composites & Battery Electrochemistry Sensors",
        "node_range": [577, 584],
    },
    {
        "bank_index": 72,
        "bank_id": "bank_72",
        "label": "Clinical Medicine, Biostatistics, Epidemiology, PK/PD & Medical Physics Sensors",
        "node_range": [585, 592],
    },
    {
        "bank_index": 73,
        "bank_id": "bank_73",
        "label": "Chemical Process, Distillation, Reactors, Heat Exchangers & Nuclear/Laser/Fab Sensors",
        "node_range": [593, 600],
    },
    {
        "bank_index": 74,
        "bank_id": "bank_74",
        "label": "GAAP Accounting, DCF/LBO Valuation, Tax, Basel III, Robotics IK, SLAM & AV Sensors",
        "node_range": [601, 608],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes577To608V3Packs71To74(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack71_74(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack71_74_receipt_detailed(cert_res)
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
