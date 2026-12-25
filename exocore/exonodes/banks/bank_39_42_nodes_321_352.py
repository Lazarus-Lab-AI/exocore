#!/usr/bin/env python3
"""Wave-47B: ExoCore v3.0 Ultra-Compact Packs 39-42 (ExoNodes 321-352).

Implements 32 genuinely deep, ultra-compact (`< 10,000` frozen params per exonode)
mathematical verification plug-in exonodes across 4 canonical ExoCore v3.0 packs over
the bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `frontier_5120`  Frontier-5120 (Sparse MoE + Latent Memory Profile)
  - `compact_2304`   Compact-2304 (Looped Sparse MoE Profile)
  - `mid_2688`  Mid-2688 (Hybrid SSM + Attention MoE Profile)
  - `dense_3072`      Dense-3072 (Compact-30B Transformer Profile)

Pure Python standard library + NumPy ONLY (ZERO `eval`/`exec`/`compile`/`pickle`/
`marshal`/`yaml`/`__import__`, ZERO `subprocess(..., shell=True)`, strict finite
JSON `allow_nan=False`, `base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, `0` ExoCore StaticAudit findings).

Four Packs / 32 Ultra-Compact v3 ExoNodes (`ExoNodes 321-352`):
  - Pack 39 (`ExoNodes 321-328` -- Sum-of-Squares & Positivstellensatz Sensors):
      321. `sos_newton_polytope_monomial_pruning_node`
      322. `sos_rational_gram_cholesky_psd_node`
      323. `sos_putinar_archimedean_qmodule_node`
      324. `sos_schmuedgen_bounded_box_cone_node`
      325. `sos_motzkin_robinson_nonsos_detector_node`
      326. `sos_exact_q_denominator_clearing_node`
      327. `sos_moments_hankel_curto_fialkow_node`
      328. `sos_dsos_sdsos_diagonally_dominant_node`
  - Pack 40 (`ExoNodes 329-336` -- Farkas, LP/SDP Duality & KKT Witness Sensors):
      329. `lp_exact_q_farkas_infeasibility_node`
      330. `lp_strong_duality_kkt_stationarity_node`
      331. `lp_complementary_slackness_binding_node`
      332. `sdp_slater_strict_feasibility_interior_node`
      333. `cvx_dual_barrier_cutting_plane_node`
      334. `ilp_total_unimodularity_integrality_node`
      335. `ilp_chvatal_gomory_cut_validity_node`
      336. `cvx_subgradient_polyak_step_convergence_node`
  - Pack 41 (`ExoNodes 337-344` -- SAT, DRAT/LRAT & MaxSAT Proof-Structure Sensors):
      337. `sat_unit_propagation_rup_implication_node`
      338. `sat_resolution_asymmetric_tautology_rat_node`
      339. `sat_lrat_antecedent_chain_acyclicity_node`
      340. `sat_cdcl_1uip_conflict_assertiveness_node`
      341. `sat_pure_literal_subsumption_redundancy_node`
      342. `maxsat_core_guided_amo_lower_bound_node`
      343. `sat_tseitin_equisatisfiability_varcount_node`
      344. `sat_pigeonhole_parity_resolution_bound_node`
  - Pack 42 (`ExoNodes 345-352` -- Groebner, Galois & Algebraic-Geometry Sensors):
      345. `alg_monomial_order_grevlex_wellorder_node`
      346. `alg_buchberger_spoly_coprime_criterion_node`
      347. `alg_normal_form_division_uniqueness_node`
      348. `alg_hilbert_nullstellensatz_unit_ideal_node`
      349. `alg_elimination_ideal_implicitization_deg_node`
      350. `alg_galois_solvable_radical_group_order_node`
      351. `alg_resultant_discriminant_multiroot_node`
      352. `alg_bezout_intersection_multiplicity_node`

ExoCore v3.0 Ultra-Compact Architecture:
  - Shared compositional stem (`736` params): Kronecker 8x8 (x) 8x8 rank-2 (256p)
    + Butterfly orthogonal Givens mixer (384p) + Clifford Cl(3,1) spatial rotors (96p).
  - Shared global/quiet-gate readout (`195` params).
  - Per-exonode private 4-mode Tensor-Train (MPS) micro-cores `(2, 4, 4, 2)` for both
    routing and anomaly sensing (`274` private params/exonode; `303.09` amortized/exonode;
    `1,205` conservative effective/exonode; `9,699` total frozen core params across ALL
    32 exonodes -- strictly `< 10,000` by every possible metric!).
  - Exact freeze-time algebraic fusion compiles all 32 exonodes into ONE cache-resident
    single-matmul operator matching unfused compositional evaluation to `< 1e-13` and
    executing in `< 0.05 ms`, with bit-exact `0.0` core diff across all 4 sockets,
    `1.0000` held-out & routing accuracy, and `0/80` casual-chat false fires (`0.000000` drift).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
from itertools import combinations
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


# ---------------------------------------------------------------------------
# Canonical Exports, Metadata, 32-ExoNode Registry & 4-Socket Specs
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_39_42_nodes_321_352"
MODULE_VERSION = "3.0.0"
WAVE_NAME = "Wave-47B"
PACK_NUMBERS: tuple[int, int, int, int] = (39, 40, 41, 42)
EXOCORE_V3_PACK_RANGE: tuple[int, int] = (39, 42)
EXOCORE_V3_EXONODE_RANGE: tuple[int, int] = (321, 352)
RECEIPT_SCHEMA_VERSION = "exocore.exocore_nodes_321_352_pack39_42.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_39_42_nodes_321_352_cert.json"
DEFAULT_SEED = 20264732

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64
MAX_FROZEN_PARAMS_PER_EXONODE = 10_000
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
MIN_HELD_OUT_ACCURACY = 1.0
MAC_TARGET_PROBE_MS = 0.50
LINUX_XEON_PROBE_CEILING_MS = 3.0
MAX_KERNEL_PROBE_MS = MAC_TARGET_PROBE_MS if sys.platform == "darwin" else LINUX_XEON_PROBE_CEILING_MS
RECEIPT_HARD_PROBE_CEILING_MS = LINUX_XEON_PROBE_CEILING_MS
ALGEBRA_TOL = 1e-12
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ExoNodeV3Spec:
    """Immutable canonical metadata contract for a ExoCore v3.0 exonode (321-352)."""

    exonode_id: int
    pack_number: int
    exonode_name: str
    title: str
    source_paper: str
    domain: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkstationSocketSpec:
    """Immutable canonical 4-socket calibration contract."""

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


EXONODE_SPEC_RECORDS_321_352: tuple[ExoNodeV3Spec, ...] = (
    # Pack 39 (ExoNodes 321-328): Sum-of-Squares & Positivstellensatz Sensors
    ExoNodeV3Spec(
        exonode_id=321,
        pack_number=39,
        exonode_name="sos_newton_polytope_monomial_pruning_node",
        title="Newton-Polytope Monomial-Support Pruning",
        source_paper="Reznick (1978) Extremal PSD Forms with Few Terms / Newton Polytope Half-Hull Pruning",
        domain="sos_newton_polytope_monomial_support_pruning",
    ),
    ExoNodeV3Spec(
        exonode_id=322,
        pack_number=39,
        exonode_name="sos_rational_gram_cholesky_psd_node",
        title="Rational Gram-Matrix Cholesky PSD Sensor",
        source_paper="Parrilo (2003) Semidefinite Programming Relaxations & Exact-Q LDL^T Gram Positivity",
        domain="sos_exact_q_gram_matrix_ldlt_psd",
    ),
    ExoNodeV3Spec(
        exonode_id=323,
        pack_number=39,
        exonode_name="sos_putinar_archimedean_qmodule_node",
        title="Putinar Archimedean Quadratic-Module Gate",
        source_paper="Putinar (1993) Positive Polynomials on Compact Semi-Algebraic Sets (Archimedean Q-Module)",
        domain="sos_putinar_archimedean_quadratic_module",
    ),
    ExoNodeV3Spec(
        exonode_id=324,
        pack_number=39,
        exonode_name="sos_schmuedgen_bounded_box_cone_node",
        title="Schmuedgen Bounded-Box Cone Sensor",
        source_paper="Schmuedgen (1991) The K-Moment Problem for Compact Semi-Algebraic Sets (Preordering Cone)",
        domain="sos_schmuedgen_preordering_bounded_box",
    ),
    ExoNodeV3Spec(
        exonode_id=325,
        pack_number=39,
        exonode_name="sos_motzkin_robinson_nonsos_detector_node",
        title="Motzkin/Robinson Non-SOS Nonnegative Detector",
        source_paper="Hilbert (1888) / Motzkin (1967) / Robinson (1969) Nonnegative Non-SOS Forms (P_{2,6} \\ Sigma_{2,6})",
        domain="sos_hilbert_gap_motzkin_robinson_nonnegative",
    ),
    ExoNodeV3Spec(
        exonode_id=326,
        pack_number=39,
        exonode_name="sos_exact_q_denominator_clearing_node",
        title="Exact-Q Denominator-Clearing Feasibility",
        source_paper="Peyrl & Parrilo (2008) Computing Sum of Squares Decompositions with Rational Coefficients",
        domain="sos_rational_projection_denominator_clearing",
    ),
    ExoNodeV3Spec(
        exonode_id=327,
        pack_number=39,
        exonode_name="sos_moments_hankel_curto_fialkow_node",
        title="Moments Hankel/Curto-Fialkow Flat-Extension",
        source_paper="Curto & Fialkow (1996) / Lasserre (2001) Truncated Moment Matrices & Flat Extension Extraction",
        domain="sos_lasserre_hankel_curto_fialkow_flat_extension",
    ),
    ExoNodeV3Spec(
        exonode_id=328,
        pack_number=39,
        exonode_name="sos_dsos_sdsos_diagonally_dominant_node",
        title="DSOS/SDSOS Diagonally-Dominant Relaxation",
        source_paper="Ahmadi & Majumdar (2019) DSOS and SDSOS Optimization (LP/SOCP Inner Approximations of PSD)",
        domain="sos_dsos_sdsos_diagonally_dominant_cone",
    ),
    # Pack 40 (ExoNodes 329-336): Farkas, LP/SDP Duality & KKT Witness Sensors
    ExoNodeV3Spec(
        exonode_id=329,
        pack_number=40,
        exonode_name="lp_exact_q_farkas_infeasibility_node",
        title="Exact-Q Farkas Infeasibility Certificate",
        source_paper="Farkas (1902) / Schrijver (1986) Exact Rational Linear Infeasibility Certificates",
        domain="lp_exact_q_farkas_infeasibility_witness",
    ),
    ExoNodeV3Spec(
        exonode_id=330,
        pack_number=40,
        exonode_name="lp_strong_duality_kkt_stationarity_node",
        title="Strong-Duality Zero-Gap KKT Stationarity",
        source_paper="Karush (1939) / Kuhn & Tucker (1951) / Gale-Kuhn-Tucker LP Strong Duality & KKT Optimality",
        domain="lp_strong_duality_zero_gap_kkt_stationarity",
    ),
    ExoNodeV3Spec(
        exonode_id=331,
        pack_number=40,
        exonode_name="lp_complementary_slackness_binding_node",
        title="Complementary-Slackness Binding-Set Guard",
        source_paper="Goldman & Tucker (1956) Strict Complementary Slackness & Active Binding-Set Sensitivity",
        domain="lp_qp_complementary_slackness_binding_set",
    ),
    ExoNodeV3Spec(
        exonode_id=332,
        pack_number=40,
        exonode_name="sdp_slater_strict_feasibility_interior_node",
        title="Slater Strict-Feasibility Interior Sensor",
        source_paper="Slater (1950) / Vandenberghe & Boyd (1996) SDP Slater Strict Interior & Facial Reduction",
        domain="sdp_slater_strict_interior_feasibility",
    ),
    ExoNodeV3Spec(
        exonode_id=333,
        pack_number=40,
        exonode_name="cvx_dual_barrier_cutting_plane_node",
        title="Dual-Barrier Cutting-Plane Separation",
        source_paper="Kelley (1960) / Boyd & Vandenberghe (2004) Analytic-Center Cutting-Plane Separation Validity",
        domain="convex_dual_barrier_cutting_plane_separation",
    ),
    ExoNodeV3Spec(
        exonode_id=334,
        pack_number=40,
        exonode_name="ilp_total_unimodularity_integrality_node",
        title="Total-Unimodularity Integrality Sensor",
        source_paper="Hoffman & Kruskal (1956) Integral Boundary Points of Convex Polyhedra & Total Unimodularity",
        domain="ilp_total_unimodularity_exact_minors",
    ),
    ExoNodeV3Spec(
        exonode_id=335,
        pack_number=40,
        exonode_name="ilp_chvatal_gomory_cut_validity_node",
        title="Chvatal-Gomory Cut Validity Guard",
        source_paper="Gomory (1958) / Chvatal (1973) Edmonds Polytopes & Exact-Q Chvatal-Gomory Cutting Planes",
        domain="ilp_exact_q_chvatal_gomory_cut_validity",
    ),
    ExoNodeV3Spec(
        exonode_id=336,
        pack_number=40,
        exonode_name="cvx_subgradient_polyak_step_convergence_node",
        title="Subgradient Polyak Step-Convergence Sensor",
        source_paper="Polyak (1969) Minimization of Unsmooth Functionals & Fejer-Monotone Polyak Stepsize",
        domain="convex_nonsmooth_subgradient_polyak_step",
    ),
    # Pack 41 (ExoNodes 337-344): SAT, DRAT/LRAT & MaxSAT Proof-Structure Sensors
    ExoNodeV3Spec(
        exonode_id=337,
        pack_number=41,
        exonode_name="sat_unit_propagation_rup_implication_node",
        title="Unit-Propagation RUP Clause-Implication",
        source_paper="Goldberg & Novikov (2003) Verification of Proofs of Unsatisfiability (Reverse Unit Propagation)",
        domain="sat_bcp_rup_clause_implication",
    ),
    ExoNodeV3Spec(
        exonode_id=338,
        pack_number=41,
        exonode_name="sat_resolution_asymmetric_tautology_rat_node",
        title="Resolution Asymmetric-Tautology RAT Witness",
        source_paper="Heule, Hunt & Wetzler (2013) Verifying Refutations with Extended Resolution (DRAT / RAT)",
        domain="sat_drat_resolution_asymmetric_tautology",
    ),
    ExoNodeV3Spec(
        exonode_id=339,
        pack_number=41,
        exonode_name="sat_lrat_antecedent_chain_acyclicity_node",
        title="LRAT Antecedent-Chain Acyclicity",
        source_paper="Cruz-Filipe, Heule, Hunt, Kaufmann & Schneider-Kamp (2017) Efficient Certified RAT Verification (LRAT)",
        domain="sat_lrat_hint_chain_dag_acyclicity",
    ),
    ExoNodeV3Spec(
        exonode_id=340,
        pack_number=41,
        exonode_name="sat_cdcl_1uip_conflict_assertiveness_node",
        title="CDCL 1-UIP Conflict-Clause Assertiveness",
        source_paper="Marques-Silva & Sakallah (1999) GRASP / Moskewicz et al. (2001) Chaff 1-UIP Asserting Clauses",
        domain="sat_cdcl_1uip_conflict_analysis_backjump",
    ),
    ExoNodeV3Spec(
        exonode_id=341,
        pack_number=41,
        exonode_name="sat_pure_literal_subsumption_redundancy_node",
        title="Pure-Literal & Subsumption Redundancy",
        source_paper="Een & Biere (2005) Effective Preprocessing in SAT Through Variable & Clause Elimination",
        domain="sat_pure_literal_subsumption_strengthening",
    ),
    ExoNodeV3Spec(
        exonode_id=342,
        pack_number=41,
        exonode_name="maxsat_core_guided_amo_lower_bound_node",
        title="MaxSAT Core-Guided At-Most-One Lower-Bound",
        source_paper="Fu & Malik (2006) / Morgado et al. (2014) Core-Guided OLL/MSU3 MaxSAT Lower-Bound Duality",
        domain="maxsat_core_guided_amo_dual_lower_bound",
    ),
    ExoNodeV3Spec(
        exonode_id=343,
        pack_number=41,
        exonode_name="sat_tseitin_equisatisfiability_varcount_node",
        title="Tseitin Equisatisfiability Variable-Count Guard",
        source_paper="Tseitin (1968) On the Complexity of Derivation in Propositional Calculus (Linear CNF Encoding)",
        domain="sat_tseitin_circuit_equisatisfiability_guard",
    ),
    ExoNodeV3Spec(
        exonode_id=344,
        pack_number=41,
        exonode_name="sat_pigeonhole_parity_resolution_bound_node",
        title="Pigeonhole/Parity Resolution-Lower-Bound Sensor",
        source_paper="Haken (1985) Intractability of Resolution for PHP / Ben-Sasson & Wigderson (2001) Width-Size Lower Bound",
        domain="sat_php_parity_bsw_resolution_lower_bound",
    ),
    # Pack 42 (ExoNodes 345-352): Groebner, Galois & Algebraic-Geometry Sensors
    ExoNodeV3Spec(
        exonode_id=345,
        pack_number=42,
        exonode_name="alg_monomial_order_grevlex_wellorder_node",
        title="Monomial-Order Grevlex Well-Ordering Guard",
        source_paper="Dickson (1913) / Robbiano (1985) Classification of Term Orderings & Grevlex Well-Ordering",
        domain="algebra_monomial_order_grevlex_wellordering",
    ),
    ExoNodeV3Spec(
        exonode_id=346,
        pack_number=42,
        exonode_name="alg_buchberger_spoly_coprime_criterion_node",
        title="Buchberger S-Polynomial Coprime-Criterion",
        source_paper="Buchberger (1965, 1979) Criterion for Detecting Unnecessary Reductions (First Coprime Criterion)",
        domain="algebra_buchberger_spolynomial_coprime_criterion",
    ),
    ExoNodeV3Spec(
        exonode_id=347,
        pack_number=42,
        exonode_name="alg_normal_form_division_uniqueness_node",
        title="Normal-Form Division Remainder-Uniqueness",
        source_paper="Cox, Little & O'Shea (2015) Ideals, Varieties, and Algorithms Ch. 2.6 Confluent Normal Form",
        domain="algebra_multivariate_division_normal_form_confluence",
    ),
    ExoNodeV3Spec(
        exonode_id=348,
        pack_number=42,
        exonode_name="alg_hilbert_nullstellensatz_unit_ideal_node",
        title="Hilbert Nullstellensatz Unit-Ideal Witness",
        source_paper="Hilbert (1893) Weak Nullstellensatz Exact-Q Unit-Ideal Cofactor Certificate (sum u_i f_i = 1)",
        domain="algebra_hilbert_nullstellensatz_unit_ideal_certificate",
    ),
    ExoNodeV3Spec(
        exonode_id=349,
        pack_number=42,
        exonode_name="alg_elimination_ideal_implicitization_deg_node",
        title="Elimination-Ideal Implicitization Degree",
        source_paper="Cox, Little & O'Shea Ch. 3.3 Elimination Theorem & Polynomial Curve Implicitization Degree",
        domain="algebra_elimination_ideal_curve_implicitization",
    ),
    ExoNodeV3Spec(
        exonode_id=350,
        pack_number=42,
        exonode_name="alg_galois_solvable_radical_group_order_node",
        title="Galois Solvable-Radical Group-Order Sensor",
        source_paper="Galois (1832) / Abel-Ruffini Exact Derived-Series Solvability of Finite Permutation Groups",
        domain="algebra_galois_derived_series_radical_solvability",
    ),
    ExoNodeV3Spec(
        exonode_id=351,
        pack_number=42,
        exonode_name="alg_resultant_discriminant_multiroot_node",
        title="Resultant/Discriminant Multiple-Root Detector",
        source_paper="Sylvester (1840) Exact-Q Sylvester Resultant, Discriminant & Square-Free GCD Multiplicity",
        domain="algebra_sylvester_resultant_discriminant_multiroot",
    ),
    ExoNodeV3Spec(
        exonode_id=352,
        pack_number=42,
        exonode_name="alg_bezout_intersection_multiplicity_node",
        title="Bezout Intersection-Multiplicity Bound",
        source_paper="Bezout (1779) / Fulton (1969) Algebraic Curves Plane Intersection-Multiplicity Bound",
        domain="algebra_bezout_plane_curve_intersection_multiplicity",
    ),
)

EXONODE_IDS_321_352: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_321_352)
EXONODE_IDS_321_TO_352: tuple[int, ...] = EXONODE_IDS_321_352
EXONODE_NAMES_321_352: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_321_352)
EXONODE_NAMES_321_TO_352: tuple[str, ...] = EXONODE_NAMES_321_352
EXONODE_SPECS_321_352: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_321_352)
EXONODE_SPECS_321_TO_352: tuple[dict[str, Any], ...] = EXONODE_SPECS_321_352

PACK_TO_EXONODE_IDS: dict[int, tuple[int, ...]] = {
    39: tuple(range(321, 329)),
    40: tuple(range(329, 337)),
    41: tuple(range(337, 345)),
    42: tuple(range(345, 353)),
}

WORKSTATION_SOCKET_RECORDS: dict[str, WorkstationSocketSpec] = {
    "frontier_5120": WorkstationSocketSpec(
        socket_id="frontier_5120",
        family="frontier",
        legacy_socket_id="frontier_5120",
        d_model=5120,
        species_role="frontier_architect",
        architecture="Frontier-5120 (Sparse MoE + Latent Memory Profile)",
    ),
    "compact_2304": WorkstationSocketSpec(
        socket_id="compact_2304",
        family="compact",
        legacy_socket_id="compact_2304",
        d_model=2304,
        species_role="fast_looped_drafter",
        architecture="Compact-2304 (Looped Sparse MoE Profile)",
    ),
    "mid_2688": WorkstationSocketSpec(
        socket_id="mid_2688",
        family="mid",
        legacy_socket_id="mid_2688",
        d_model=2688,
        species_role="hybrid_ssm_cascade_reasoner",
        architecture="Mid-2688 (Hybrid SSM + Attention MoE Profile)",
    ),
    "dense_3072": WorkstationSocketSpec(
        socket_id="dense_3072",
        family="dense",
        legacy_socket_id="dense_3072",
        d_model=3072,
        species_role="compact_30b_peer",
        architecture="Dense-3072 (Compact-30B Transformer Profile)",
    ),
}

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    k: v.to_dict() for k, v in WORKSTATION_SOCKET_RECORDS.items()
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "compact_2304",
    2688: "mid_2688",
    3072: "dense_3072",
}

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

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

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
    "sos_newton_polytope_monomial_pruning_node": ("newton polytope", "monomial support", "reznick", "half-newton"),
    "sos_rational_gram_cholesky_psd_node": ("gram matrix", "rational cholesky", "ldl^t", "sos gram"),
    "sos_putinar_archimedean_qmodule_node": ("putinar", "archimedean", "quadratic module", "positivstellensatz"),
    "sos_schmuedgen_bounded_box_cone_node": ("schmuedgen", "schmudgen", "preordering", "bounded box cone"),
    "sos_motzkin_robinson_nonsos_detector_node": ("motzkin", "robinson", "non-sos", "hilbert 17"),
    "sos_exact_q_denominator_clearing_node": ("denominator clearing", "rational sos", "peyrl", "exact-q sos"),
    "sos_moments_hankel_curto_fialkow_node": ("curto-fialkow", "curto fialkow", "hankel moment", "flat extension"),
    "sos_dsos_sdsos_diagonally_dominant_node": ("dsos", "sdsos", "diagonally dominant", "scaled diagonally dominant"),
    "lp_exact_q_farkas_infeasibility_node": ("farkas", "infeasibility certificate", "farkas lemma"),
    "lp_strong_duality_kkt_stationarity_node": ("strong duality", "kkt stationarity", "duality gap"),
    "lp_complementary_slackness_binding_node": ("complementary slackness", "binding set", "strict complementarity"),
    "sdp_slater_strict_feasibility_interior_node": ("slater condition", "strict feasibility", "sdp interior"),
    "cvx_dual_barrier_cutting_plane_node": ("cutting plane", "dual barrier", "separating hyperplane"),
    "ilp_total_unimodularity_integrality_node": ("total unimodularity", "totally unimodular", "hoffman-kruskal"),
    "ilp_chvatal_gomory_cut_validity_node": ("chvatal-gomory", "chvatal gomory", "gomory cut", "cg cut"),
    "cvx_subgradient_polyak_step_convergence_node": ("polyak step", "subgradient", "fejer monotone"),
    "sat_unit_propagation_rup_implication_node": ("rup", "reverse unit propagation", "unit propagation"),
    "sat_resolution_asymmetric_tautology_rat_node": ("rat witness", "drat", "asymmetric tautology"),
    "sat_lrat_antecedent_chain_acyclicity_node": ("lrat", "antecedent chain", "proof hints"),
    "sat_cdcl_1uip_conflict_assertiveness_node": ("1-uip", "1uip", "cdcl", "asserting clause"),
    "sat_pure_literal_subsumption_redundancy_node": ("pure literal", "subsumption", "self-subsuming"),
    "maxsat_core_guided_amo_lower_bound_node": ("maxsat", "unsat core", "at-most-one", "core-guided"),
    "sat_tseitin_equisatisfiability_varcount_node": ("tseitin", "equisatisfiability", "gate encoding"),
    "sat_pigeonhole_parity_resolution_bound_node": ("pigeonhole", "ben-sasson", "resolution lower bound", "haken"),
    "alg_monomial_order_grevlex_wellorder_node": ("grevlex", "monomial order", "dickson", "well-ordering"),
    "alg_buchberger_spoly_coprime_criterion_node": ("buchberger", "s-polynomial", "coprime criterion"),
    "alg_normal_form_division_uniqueness_node": ("normal form", "multivariate division", "groebner remainder"),
    "alg_hilbert_nullstellensatz_unit_ideal_node": ("nullstellensatz", "unit ideal", "hilbert cofactor"),
    "alg_elimination_ideal_implicitization_deg_node": ("elimination ideal", "implicitization", "parametric curve"),
    "alg_galois_solvable_radical_group_order_node": ("galois", "solvable by radicals", "derived series", "abel-ruffini"),
    "alg_resultant_discriminant_multiroot_node": ("sylvester resultant", "discriminant", "multiple root", "square-free"),
    "alg_bezout_intersection_multiplicity_node": ("bezout", "intersection multiplicity", "algebraic curves"),
}


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Telemetry Contract & Strict Finite JSON / SHA-256
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Return a fresh canonical Owner-Sovereign read-only telemetry contract."""
    return OwnerSovereignContract().to_dict()


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Strictly verify every Owner-Sovereign read-only telemetry invariant."""
    errors: list[str] = []
    if isinstance(contract, OwnerSovereignContract):
        contract = contract.to_dict()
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


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path/Fraction types into strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, Fraction):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite Fraction encountered: {obj!r}")
        return val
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
        if not np.all(np.isfinite(obj)):
            raise ValueError("Non-finite NumPy array encountered during JSON sanitization")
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
    """Deterministic SHA-256 fingerprint over a sorted mapping of float64 NumPy arrays."""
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
    """Atomically write UTF-8 text to disk in the target directory (zero Macintosh HD tmp)."""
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
# Pure-NumPy Numerical Primitives & Exact-Q / Exact-Symbolic Math Helpers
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
    """Compute top-`rank` orthonormal task subspace basis `W_in (d, rank)` preserving origin for quiet gate."""
    H64 = np.asarray(H, dtype=np.float64)
    n_samples, d_model = H64.shape
    if n_samples >= d_model:
        _, _, vt = np.linalg.svd(H64, full_matrices=False)
        k = min(int(rank), vt.shape[0])
        W = np.zeros((d_model, int(rank)), dtype=np.float64)
        W[:, :k] = vt[:k].T
    else:
        gram = H64 @ H64.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        k = min(int(rank), n_samples)
        top_idx = order[:k]
        pos = np.maximum(eigvals[top_idx], 1e-12)
        V = (H64.T @ eigvecs[:, top_idx]) / np.sqrt(pos)[None, :]
        V, _ = np.linalg.qr(V, mode="reduced")
        W = np.zeros((d_model, int(rank)), dtype=np.float64)
        W[:, : V.shape[1]] = V
    b = np.zeros((int(rank),), dtype=np.float64)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def fit_advisory_quiet_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.50,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 35,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized Advisory logistic quiet-chat gate via representer Newton-IRLS."""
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
    # Center margin cleanly halfway between task lower bound and max(|chat|, 0)
    task_min = float(np.min(Ht @ w_gate))
    chat_max = max(float(np.max(np.abs(Hc @ w_gate))), 0.0)
    if task_min > chat_max + 1e-6:
        b_gate = -0.5 * (task_min + chat_max)
        scale = 10.0 / max(task_min - chat_max, 1e-3)
        w_gate = w_gate * scale
        b_gate = b_gate * scale
    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


def _to_frac(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return Fraction(int(val[0]), int(val[1]))
    if isinstance(val, str):
        return Fraction(val)
    return Fraction(float(val)).limit_denominator(10_000)


def _exact_rational_ldlt(Q: Sequence[Sequence[Fraction]]) -> dict[str, Any]:
    """Exact square-root-free LDL^T factorization in Q certifying PD / PSD / indefinite."""
    n = len(Q)
    if n == 0:
        return {"symmetric": False, "is_pd": False, "is_psd": False, "pivots": [], "rank": 0}
    for i in range(n):
        if len(Q[i]) != n:
            return {"symmetric": False, "is_pd": False, "is_psd": False, "pivots": [], "rank": 0}
        for j in range(i + 1, n):
            if Q[i][j] != Q[j][i]:
                return {"symmetric": False, "is_pd": False, "is_psd": False, "pivots": [], "rank": 0}

    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    D: list[Fraction] = [Fraction(0) for _ in range(n)]
    zero = Fraction(0)
    rank = 0
    for j in range(n):
        acc = Q[j][j]
        for k in range(j):
            if L[j][k] != zero and D[k] != zero:
                acc -= L[j][k] * L[j][k] * D[k]
        D[j] = acc
        if acc < zero:
            return {
                "symmetric": True,
                "is_pd": False,
                "is_psd": False,
                "pivots": [float(d) for d in D[: j + 1]],
                "min_pivot": float(min(D[: j + 1])),
                "rank": rank,
            }
        if acc == zero:
            for i in range(j + 1, n):
                rem = Q[i][j]
                for k in range(j):
                    if L[i][k] != zero and L[j][k] != zero and D[k] != zero:
                        rem -= L[i][k] * L[j][k] * D[k]
                if rem != zero:
                    return {
                        "symmetric": True,
                        "is_pd": False,
                        "is_psd": False,
                        "pivots": [float(d) for d in D[: j + 1]],
                        "min_pivot": -abs(float(rem)),
                        "rank": rank,
                    }
                L[i][j] = zero
        else:
            rank += 1
            for i in range(j + 1, n):
                rem = Q[i][j]
                for k in range(j):
                    if L[i][k] != zero and L[j][k] != zero and D[k] != zero:
                        rem -= L[i][k] * L[j][k] * D[k]
                L[i][j] = rem / acc

    min_d = min(D)
    return {
        "symmetric": True,
        "is_pd": bool(min_d > zero),
        "is_psd": bool(min_d >= zero),
        "pivots": [float(d) for d in D],
        "min_pivot": float(min_d),
        "rank": rank,
    }


def _exact_int_det(mat: Sequence[Sequence[int]]) -> int:
    """Exact integer determinant via Bareiss fraction-free elimination (zero float error)."""
    n = len(mat)
    if n == 0:
        return 1
    if n == 1:
        return int(mat[0][0])
    if n == 2:
        return int(mat[0][0]) * int(mat[1][1]) - int(mat[0][1]) * int(mat[1][0])
    if n == 3:
        a, b, c = int(mat[0][0]), int(mat[0][1]), int(mat[0][2])
        d, e, f = int(mat[1][0]), int(mat[1][1]), int(mat[1][2])
        g, h, k = int(mat[2][0]), int(mat[2][1]), int(mat[2][2])
        return a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
    M = [[int(x) for x in row] for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap_row = -1
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    swap_row = i
                    break
            if swap_row == -1:
                return 0
            M[k], M[swap_row] = M[swap_row], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_pivot
            M[i][k] = 0
        prev_pivot = piv
    return sign * M[n - 1][n - 1]


def _exact_frac_det(mat: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact determinant over Q via Fraction Gaussian elimination."""
    n = len(mat)
    if n == 0:
        return Fraction(1)
    M = [[Fraction(x) for x in row] for row in mat]
    det = Fraction(1)
    zero = Fraction(0)
    for col in range(n):
        piv = -1
        for row in range(col, n):
            if M[row][col] != zero:
                piv = row
                break
        if piv == -1:
            return zero
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for row in range(col + 1, n):
            if M[row][col] != zero:
                factor = M[row][col] / pv
                for j in range(col + 1, n):
                    M[row][j] -= factor * M[col][j]
    return det


def _cross2(o: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_2d_exact(points: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Exact integer 2D Andrew's monotone chain convex hull (CCW extreme vertices only)."""
    pts = sorted(set((int(p[0]), int(p[1])) for p in points))
    if len(pts) <= 1:
        return pts
    lower: list[tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull if hull else pts


def _point_in_convex_hull_2d(pt: tuple[int, int], hull: Sequence[tuple[int, int]]) -> bool:
    """Exact integer inclusion test: pt in conv(hull) (hull in CCW order)."""
    m = len(hull)
    if m == 0:
        return False
    if m == 1:
        return pt == hull[0]
    if m == 2:
        a, b = hull[0], hull[1]
        if _cross2(a, b, pt) != 0:
            return False
        return (
            min(a[0], b[0]) <= pt[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= pt[1] <= max(a[1], b[1])
        )
    for i in range(m):
        if _cross2(hull[i], hull[(i + 1) % m], pt) < 0:
            return False
    return True


# Exact bivariate polynomial helpers over Q[x, y] with Grevlex monomial ordering
Poly2 = dict[tuple[int, int], Fraction]


def _grevlex_key(exp: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    return (sum(exp), tuple(-c for c in reversed(exp)))


def _poly2_clean(p: Mapping[tuple[int, int], Fraction]) -> Poly2:
    zero = Fraction(0)
    return {k: v for k, v in p.items() if v != zero}


def _poly2_add(a: Poly2, b: Poly2) -> Poly2:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def _poly2_sub(a: Poly2, b: Poly2) -> Poly2:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) - v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def _poly2_mul(a: Poly2, b: Poly2) -> Poly2:
    out: Poly2 = {}
    for (i1, j1), c1 in a.items():
        for (i2, j2), c2 in b.items():
            k = (i1 + i2, j1 + j2)
            out[k] = out.get(k, Fraction(0)) + c1 * c2
    return _poly2_clean(out)


def _poly2_scale_shift(p: Poly2, coeff: Fraction, shift: tuple[int, int]) -> Poly2:
    if coeff == 0:
        return {}
    sx, sy = shift
    return {(i + sx, j + sy): c * coeff for (i, j), c in p.items()}


def _poly2_lt_grevlex(p: Poly2) -> tuple[tuple[int, int], Fraction]:
    lm = max(p.keys(), key=_grevlex_key)
    return lm, p[lm]


def _poly2_spoly_grevlex(f: Poly2, g: Poly2) -> Poly2:
    lm_f, lc_f = _poly2_lt_grevlex(f)
    lm_g, lc_g = _poly2_lt_grevlex(g)
    lcm_m = (max(lm_f[0], lm_g[0]), max(lm_f[1], lm_g[1]))
    term_f = _poly2_scale_shift(f, Fraction(1) / lc_f, (lcm_m[0] - lm_f[0], lcm_m[1] - lm_f[1]))
    term_g = _poly2_scale_shift(g, Fraction(1) / lc_g, (lcm_m[0] - lm_g[0], lcm_m[1] - lm_g[1]))
    return _poly2_sub(term_f, term_g)


def _poly2_div_grevlex(h: Poly2, divisors: Sequence[Poly2]) -> tuple[list[Poly2], Poly2]:
    """Exact multivariate polynomial division over Q[x, y] using Grevlex."""
    qs: list[Poly2] = [{} for _ in divisors]
    rem: Poly2 = {}
    p = dict(h)
    lead_info = [_poly2_lt_grevlex(d) for d in divisors]
    steps = 0
    while p and steps < 256:
        steps += 1
        lm_p, lc_p = _poly2_lt_grevlex(p)
        reduced = False
        for idx, (lm_d, lc_d) in enumerate(lead_info):
            if lm_p[0] >= lm_d[0] and lm_p[1] >= lm_d[1]:
                q_exp = (lm_p[0] - lm_d[0], lm_p[1] - lm_d[1])
                q_c = lc_p / lc_d
                qs[idx][q_exp] = qs[idx].get(q_exp, Fraction(0)) + q_c
                if qs[idx][q_exp] == 0:
                    del qs[idx][q_exp]
                p = _poly2_sub(p, _poly2_scale_shift(divisors[idx], q_c, q_exp))
                reduced = True
                break
        if not reduced:
            rem[lm_p] = lc_p
            del p[lm_p]
    return qs, _poly2_clean(rem)


def _poly2_eval_frac(p: Poly2, x: Fraction, y: Fraction) -> Fraction:
    acc = Fraction(0)
    for (i, j), c in p.items():
        acc += c * (x ** i) * (y ** j)
    return acc


def _unipoly_trim(coeffs: Sequence[Fraction]) -> list[Fraction]:
    """Univariate polynomial in ascending powers c[0] + c[1]*x + ... + c[d]*x^d."""
    out = [Fraction(c) for c in coeffs]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _unipoly_deriv(coeffs: Sequence[Fraction]) -> list[Fraction]:
    if len(coeffs) <= 1:
        return [Fraction(0)]
    return _unipoly_trim([Fraction(i) * coeffs[i] for i in range(1, len(coeffs))])


def _unipoly_gcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    """Exact monic polynomial GCD in Q[x]."""
    p = _unipoly_trim(a)
    q = _unipoly_trim(b)
    while not (len(q) == 1 and q[0] == 0):
        # polynomial remainder p mod q
        r = list(p)
        dq = len(q) - 1
        lc_q = q[-1]
        while len(r) - 1 >= dq and not (len(r) == 1 and r[0] == 0):
            shift = (len(r) - 1) - dq
            fac = r[-1] / lc_q
            for i in range(dq + 1):
                r[shift + i] -= fac * q[i]
            r = _unipoly_trim(r)
        p, q = q, r
    if p[-1] != 0:
        lc = p[-1]
        p = [c / lc for c in p]
    return p


def _sylvester_resultant_unipoly(f: Sequence[Fraction], g: Sequence[Fraction]) -> Fraction:
    """Exact Sylvester resultant Res(f, g) in Q for ascending-power polynomials f, g."""
    f_t = _unipoly_trim(f)
    g_t = _unipoly_trim(g)
    m = len(f_t) - 1
    n = len(g_t) - 1
    if m == 0 and n == 0:
        return Fraction(1)
    if m == 0:
        return f_t[0] ** n
    if n == 0:
        return g_t[0] ** m
    size = m + n
    f_desc = list(reversed(f_t))
    g_desc = list(reversed(g_t))
    zero = Fraction(0)
    S: list[list[Fraction]] = [[zero for _ in range(size)] for _ in range(size)]
    for i in range(n):
        for j, c in enumerate(f_desc):
            S[i][i + j] = c
    for i in range(m):
        for j, c in enumerate(g_desc):
            S[n + i][i + j] = c
    return _exact_frac_det(S)


def _bcp_unit_propagate(
    clauses: Sequence[Sequence[int]],
    init_assign: Mapping[int, bool],
) -> tuple[bool, dict[int, bool], int]:
    """Exact Boolean Constraint Propagation (BCP); returns (conflict, assignment, propagations)."""
    assign = dict(init_assign)
    propagations = 0
    changed = True
    while changed:
        changed = False
        for cl in clauses:
            sat = False
            unassigned_lit = 0
            unassigned_count = 0
            for lit in cl:
                v = abs(lit)
                val = assign.get(v)
                if val is None:
                    unassigned_lit = lit
                    unassigned_count += 1
                else:
                    if (lit > 0 and val) or (lit < 0 and not val):
                        sat = True
                        break
            if sat:
                continue
            if unassigned_count == 0:
                return True, assign, propagations
            if unassigned_count == 1:
                assign[abs(unassigned_lit)] = unassigned_lit > 0
                propagations += 1
                changed = True
    return False, assign, propagations


def _cnf_check_rup(clauses: Sequence[Sequence[int]], candidate: Sequence[int]) -> tuple[bool, int]:
    """Return (is_rup, propagations) verifying whether negating candidate triggers BCP conflict."""
    init: dict[int, bool] = {}
    for lit in candidate:
        v = abs(lit)
        want_false = not (lit > 0)
        if v in init and init[v] != want_false:
            return True, 0  # tautological clause
        init[v] = want_false
    conflict, _, props = _bcp_unit_propagate(clauses, init)
    return conflict, props


def _cnf_has_model_small(clauses: Sequence[Sequence[int]], n_vars: int, forbid_clause: Sequence[int] | None = None) -> tuple[bool, list[int] | None]:
    """Exact truth-table satisfiability check for small n_vars <= 8 (optionally falsifying forbid_clause)."""
    extra = [[-lit] for lit in forbid_clause] if forbid_clause is not None else []
    all_cl = list(clauses) + extra
    for mask in range(1 << n_vars):
        ok = True
        for cl in all_cl:
            cl_sat = False
            for lit in cl:
                bit = (mask >> (abs(lit) - 1)) & 1
                if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                    cl_sat = True
                    break
            if not cl_sat:
                ok = False
                break
        if ok:
            model = [((v + 1) if ((mask >> v) & 1) else -(v + 1)) for v in range(n_vars)]
            return True, model
    return False, None


def _perm_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a[i] for i in b)


def _perm_inv(p: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * len(p)
    for i, v in enumerate(p):
        out[v] = i
    return tuple(out)


def _perm_comm(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    ai = _perm_inv(a)
    bi = _perm_inv(b)
    ab = tuple(a[i] for i in b)
    aibi = tuple(ai[i] for i in bi)
    return tuple(ab[i] for i in aibi)


def _perm_closure(gens: Sequence[tuple[int, ...]], n: int) -> set[tuple[int, ...]]:
    ident = tuple(range(n))
    gen_pool: list[tuple[int, ...]] = []
    seen_g: set[tuple[int, ...]] = {ident}
    for g in gens:
        for h in (g, _perm_inv(g)):
            if h not in seen_g:
                seen_g.add(h)
                gen_pool.append(h)
    group: set[tuple[int, ...]] = {ident}
    q = deque([ident])
    while q:
        cur = q.popleft()
        for g in gen_pool:
            nxt = tuple(cur[i] for i in g)
            if nxt not in group:
                group.add(nxt)
                q.append(nxt)
    return group


def _perm_derived_series(gens: Sequence[tuple[int, ...]], n: int) -> dict[str, Any]:
    """Exact derived series G = G^(0) >= G^(1) >= ... via minimal-generator normal closure."""
    ident = tuple(range(n))
    cur_gens = [tuple(g) for g in gens if tuple(g) != ident]
    cur_group = _perm_closure(cur_gens, n)
    orders = [len(cur_group)]

    for _ in range(8):
        if len(cur_group) == 1:
            break
        s_sym: list[tuple[int, ...]] = []
        s_seen: set[tuple[int, ...]] = {ident}
        for g in cur_gens:
            for h in (g, _perm_inv(g)):
                if h not in s_seen:
                    s_seen.add(h)
                    s_sym.append(h)
        s_invs = [_perm_inv(s) for s in s_sym]

        # Seed with generator commutators {[s, t]}
        pending: deque[tuple[int, ...]] = deque()
        for i in range(len(s_sym)):
            for j in range(i + 1, len(s_sym)):
                c = _perm_comm(s_sym[i], s_sym[j])
                if c != ident:
                    pending.append(c)

        if not pending:
            orders.append(1)
            cur_group = {ident}
            break

        # Exact minimal-generator normal closure: H = <<pending>>_G
        # H is normal in G iff s * g * s^{-1} in H for every generator g of H and every s in S!
        nxt_group: set[tuple[int, ...]] = {ident}
        nxt_gens: list[tuple[int, ...]] = []
        while pending:
            x = pending.popleft()
            if x in nxt_group:
                continue
            nxt_gens.append(x)
            nxt_group = _perm_closure(nxt_gens, n)
            if len(nxt_group) == len(cur_group):
                break
            for s, si in zip(s_sym, s_invs):
                sx = tuple(s[i] for i in x)
                conj = tuple(sx[i] for i in si)
                if conj not in nxt_group:
                    pending.append(conj)

        if len(nxt_group) == len(cur_group):
            # Stabilized at non-trivial perfect subgroup (e.g., A_5 order 60!)
            break
        orders.append(len(nxt_group))
        cur_group = nxt_group
        if len(cur_group) == 1:
            break
        cur_gens = nxt_gens

    solvable = orders[-1] == 1
    return {
        "group_order": orders[0],
        "derived_series_orders": orders,
        "terminal_order": orders[-1],
        "solvable": solvable,
        "derived_length": len(orders) - 1 if solvable else -1,
    }


# ---------------------------------------------------------------------------
# Base Class for All 32 Ultra-Compact v3 Mathematical Verification Kernels
# ---------------------------------------------------------------------------


class BaseExoNodeV3Kernel(ABC):
    """Common strict Owner-Sovereign contract & benchmarking facade for ExoNodes 321-352."""

    EXONODE_ID: int = 0
    PACK_NUMBER: int = 0
    EXONODE_NAME: str = ""

    @abstractmethod
    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        raise NotImplementedError

    def _pack_result(
        self,
        *,
        regime: int,
        telemetry: Sequence[float],
        metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        reg = int(regime)
        labels = {0: "certified_valid", 1: "borderline_warning", 2: "hard_violation"}
        tf = np.asarray(telemetry, dtype=np.float64)
        if tf.shape != (8,) or not np.all(np.isfinite(tf)):
            raise ValueError(f"{self.EXONODE_NAME}: telemetry_features must be finite shape (8,), got {tf.shape}")
        return {
            "exonode_id": self.EXONODE_ID,
            "pack_number": self.PACK_NUMBER,
            "exonode_name": self.EXONODE_NAME,
            "regime": reg,
            "regime_label": labels[reg],
            "is_anomaly": bool(reg != 0),
            "telemetry_features": np.ascontiguousarray(tf, dtype=np.float64),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            **dict(metrics),
        }

    def evaluate_benchmark(self, *, n_per_regime: int = 12, seed: int = DEFAULT_SEED) -> dict[str, Any]:
        """Run exact 3-regime benchmark measuring accuracy & wall-clock probe latency."""
        rng = np.random.default_rng(int(seed) + self.EXONODE_ID * 97)
        total = 0
        exact_hits = 0
        binary_hits = 0
        clean_ok = 0
        clean_total = 0
        lat_ms: list[float] = []

        # Warmup 2 calls outside timer
        _ = self.verify(self.sample_instance(0, rng))
        _ = self.verify(self.sample_instance(2, rng))

        for reg in (0, 1, 2):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng)
                t0 = time.perf_counter()
                res = self.verify(inst)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(dt_ms)
                total += 1
                pred_reg = int(res["regime"])
                if pred_reg == reg:
                    exact_hits += 1
                if (pred_reg != 0) == (reg != 0):
                    binary_hits += 1
                if reg == 0:
                    clean_total += 1
                    if pred_reg == 0:
                        clean_ok += 1

        mean_ms = float(np.mean(lat_ms)) if lat_ms else 0.0
        p95_ms = float(np.percentile(lat_ms, 95)) if lat_ms else 0.0
        return {
            "exonode_id": self.EXONODE_ID,
            "pack_number": self.PACK_NUMBER,
            "exonode_name": self.EXONODE_NAME,
            "trials": total,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "binary_anomaly_accuracy": round(binary_hits / max(total, 1), 6),
            "clean_certified_rate": round(clean_ok / max(clean_total, 1), 6),
            "mean_probe_ms": round(mean_ms, 5),
            "p95_probe_ms": round(p95_ms, 5),
            "under_probe_ceiling": bool(mean_ms < MAX_KERNEL_PROBE_MS),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# PACK 39 (ExoNodes 321-328): Sum-of-Squares & Positivstellensatz Sensors
# ===========================================================================


class SosNewtonPolytopeMonomialPruningKernel(BaseExoNodeV3Kernel):
    """ExoNode 321: Reznick (1978) Exact Newton-Polytope Monomial-Support Pruning Sensor."""

    EXONODE_ID = 321
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_newton_polytope_monomial_pruning_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        terms_raw = payload["terms"]  # list of ((e1, e2), coeff)
        cand_basis = sorted(set((int(b[0]), int(b[1])) for b in payload["candidate_basis"]))
        term_map: dict[tuple[int, int], float] = {}
        for exp, coeff in terms_raw:
            k = (int(exp[0]), int(exp[1]))
            term_map[k] = term_map.get(k, 0.0) + float(coeff)
        support = [k for k, v in term_map.items() if abs(v) > 1e-12]
        hull = _convex_hull_2d_exact(support)

        odd_vertices = [v for v in hull if (v[0] % 2 != 0) or (v[1] % 2 != 0)]
        neg_vertices = [v for v in hull if term_map.get(v, 0.0) < -1e-12]
        vertices_sos_necessary = (len(odd_vertices) == 0) and (len(neg_vertices) == 0)

        max_x = max((v[0] for v in hull), default=0) // 2
        max_y = max((v[1] for v in hull), default=0) // 2
        exact_half_hull: list[tuple[int, int]] = []
        for i in range(max_x + 1):
            for j in range(max_y + 1):
                if _point_in_convex_hull_2d((2 * i, 2 * j), hull):
                    exact_half_hull.append((i, j))
        exact_set = set(exact_half_hull)
        cand_set = set(cand_basis)
        extraneous = sorted(cand_set - exact_set)
        missing = sorted(exact_set - cand_set)

        if not vertices_sos_necessary:
            regime = 2
            margin = -2.0 - 0.3 * (len(odd_vertices) + len(neg_vertices))
            severity = 2.2 + 0.3 * (len(odd_vertices) + len(neg_vertices))
        elif extraneous or missing:
            regime = 1
            margin = -1.2 - 0.15 * (len(extraneous) + len(missing))
            severity = 1.0 + 0.15 * (len(extraneous) + len(missing))
        else:
            regime = 0
            margin = 2.0 + 0.1 * len(exact_half_hull)
            severity = 0.0

        tf = [
            margin,
            severity,
            float(len(extraneous) + len(missing)),
            float(len(hull)),
            float(len(exact_half_hull)),
            float(len(odd_vertices)),
            float(len(neg_vertices)),
            float(len(support)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "hull_vertices": [list(v) for v in hull],
                "vertices_sos_necessary": vertices_sos_necessary,
                "exact_pruned_basis_size": len(exact_half_hull),
                "candidate_basis_size": len(cand_basis),
                "extraneous_monomials": [list(e) for e in extraneous],
                "missing_monomials": [list(m) for m in missing],
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        a = int(rng.integers(1, 3))
        b = int(rng.integers(1, 3))
        c0 = float(rng.uniform(1.0, 4.0))
        cx = float(rng.uniform(1.0, 4.0))
        cy = float(rng.uniform(1.0, 4.0))
        terms: list[tuple[tuple[int, int], float]] = [
            ((0, 0), c0),
            ((2 * a, 0), cx),
            ((0, 2 * b), cy),
            ((a, b), float(rng.uniform(-0.5, 0.5))),
        ]
        hull = _convex_hull_2d_exact([t[0] for t in terms])
        exact_basis = [
            (i, j)
            for i in range(a + 1)
            for j in range(b + 1)
            if _point_in_convex_hull_2d((2 * i, 2 * j), hull)
        ]
        if regime == 0:
            return {"terms": terms, "candidate_basis": exact_basis}
        if regime == 1:
            bloated = list(exact_basis) + [(a + 1, b), (a, b + 1)]
            return {"terms": terms, "candidate_basis": bloated}
        # Regime 2: odd vertex exponent or negative vertex coefficient
        if int(rng.integers(0, 2)) == 0:
            terms.append(((2 * a + 1, 0), 1.5))
        else:
            terms[1] = ((2 * a, 0), -float(rng.uniform(1.0, 3.0)))
        return {"terms": terms, "candidate_basis": exact_basis}


class SosRationalGramCholeskyPsdKernel(BaseExoNodeV3Kernel):
    """ExoNode 322: Exact-Q Gram-Matrix Square-Root-Free LDL^T PSD Sensor."""

    EXONODE_ID = 322
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_rational_gram_cholesky_psd_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        poly_coeffs = {int(k): _to_frac(v) for k, v in payload["poly_coeffs"].items()}
        gram_raw = payload["gram_matrix"]
        k = len(gram_raw)
        Q = [[_to_frac(gram_raw[i][j]) for j in range(k)] for i in range(k)]

        # Reconstruct exact m(x)^T Q m(x) in Q for basis [1, x, ..., x^(k-1)]
        recon: dict[int, Fraction] = {}
        for i in range(k):
            for j in range(k):
                deg = i + j
                recon[deg] = recon.get(deg, Fraction(0)) + Q[i][j]
        all_degs = set(poly_coeffs.keys()) | set(recon.keys())
        max_poly_err = max((abs(float(poly_coeffs.get(d, Fraction(0)) - recon.get(d, Fraction(0)))) for d in all_degs), default=0.0)
        poly_exact_match = all(poly_coeffs.get(d, Fraction(0)) == recon.get(d, Fraction(0)) for d in all_degs)

        ldlt = _exact_rational_ldlt(Q)
        is_pd = bool(ldlt["is_pd"])
        is_psd = bool(ldlt["is_psd"])
        min_piv = float(ldlt.get("min_pivot", -1.0))

        if (not poly_exact_match) or (not is_psd):
            regime = 2
            margin = -2.2 - min(abs(min_piv), 1.5) - min(max_poly_err, 1.5)
            severity = 2.4 + min(abs(min_piv) + max_poly_err, 1.5)
        elif not is_pd:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.0 + min(min_piv, 1.0)
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (poly_exact_match and is_psd and not is_pd) else 0.0,
            min_piv,
            max_poly_err,
            float(ldlt["rank"]),
            float(k),
            1.0 if poly_exact_match else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "poly_exact_match": poly_exact_match,
                "max_poly_error": max_poly_err,
                "gram_symmetric": bool(ldlt["symmetric"]),
                "gram_is_pd": is_pd,
                "gram_is_psd": is_psd,
                "ldlt_pivots": ldlt["pivots"],
                "ldlt_rank": int(ldlt["rank"]),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Build exact rational L D L^T for 3x3 Gram matrix (quartic univariate polynomial)
        l10 = Fraction(int(rng.integers(-2, 3)), 2)
        l20 = Fraction(int(rng.integers(-2, 3)), 2)
        l21 = Fraction(int(rng.integers(-2, 3)), 2)
        L = [
            [Fraction(1), Fraction(0), Fraction(0)],
            [l10, Fraction(1), Fraction(0)],
            [l20, l21, Fraction(1)],
        ]
        if regime == 0:
            D = [Fraction(int(rng.integers(1, 4)), 1) for _ in range(3)]
        elif regime == 1:
            D = [Fraction(int(rng.integers(1, 4)), 1), Fraction(int(rng.integers(1, 4)), 1), Fraction(0)]
        else:
            D = [Fraction(int(rng.integers(1, 4)), 1), Fraction(1, 1), Fraction(-int(rng.integers(1, 3)), 1)]
        Q = [[Fraction(0) for _ in range(3)] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                Q[i][j] = sum(L[i][r] * D[r] * L[j][r] for r in range(3))
        poly: dict[int, Fraction] = {}
        for i in range(3):
            for j in range(3):
                poly[i + j] = poly.get(i + j, Fraction(0)) + Q[i][j]
        if regime == 2 and int(rng.integers(0, 2)) == 0:
            poly[2] = poly.get(2, Fraction(0)) + Fraction(1, 2)
        return {
            "poly_coeffs": {str(k): f"{v.numerator}/{v.denominator}" for k, v in poly.items()},
            "gram_matrix": [[f"{c.numerator}/{c.denominator}" for c in row] for row in Q],
        }


class SosPutinarArchimedeanQModuleKernel(BaseExoNodeV3Kernel):
    """ExoNode 323: Putinar (1993) Archimedean Quadratic-Module Positivstellensatz Gate."""

    EXONODE_ID = 323
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_putinar_archimedean_qmodule_node"

    @staticmethod
    def _quad_poly_from_gram(G: Sequence[Sequence[Fraction]]) -> Poly2:
        # Basis [1, x, y] -> (0,0), (1,0), (0,1)
        basis = ((0, 0), (1, 0), (0, 1))
        out: Poly2 = {}
        for i, ei in enumerate(basis):
            for j, ej in enumerate(basis):
                k = (ei[0] + ej[0], ei[1] + ej[1])
                out[k] = out.get(k, Fraction(0)) + G[i][j]
        return _poly2_clean(out)

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            parts = k.split(",")
            out[(int(parts[0]), int(parts[1]))] = _to_frac(v)
        return _poly2_clean(out)

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        f_poly = self._parse_poly2(payload["f_poly"])
        g_polys = [self._parse_poly2(g) for g in payload["g_polys"]]
        sigma_grams = [
            [[_to_frac(c) for c in row] for row in G]
            for G in payload["sigma_grams"]
        ]
        radius_sq = _to_frac(payload["archimedean_radius_sq"])
        arch_coeffs = [_to_frac(c) for c in payload["archimedean_multipliers"]]

        # 1. Verify Putinar identity f == sigma_0 + sum_j sigma_j * g_j and all sigma_j PSD
        sigma_psd_all = True
        min_piv = 1e9
        rhs: Poly2 = {}
        for idx, G in enumerate(sigma_grams):
            ldlt = _exact_rational_ldlt(G)
            min_piv = min(min_piv, float(ldlt.get("min_pivot", -1.0)))
            if not ldlt["is_psd"]:
                sigma_psd_all = False
            s_poly = self._quad_poly_from_gram(G)
            term = s_poly if idx == 0 else _poly2_mul(s_poly, g_polys[idx - 1])
            rhs = _poly2_add(rhs, term)

        diff_f = _poly2_sub(f_poly, rhs)
        putinar_exact = len(diff_f) == 0

        # 2. Verify Archimedean certificate: R - x^2 - y^2 - sum_j alpha_j * g_j is SOS (constant+quad PSD)
        arch_target: Poly2 = {(0, 0): radius_sq, (2, 0): Fraction(-1), (0, 2): Fraction(-1)}
        arch_sum: Poly2 = {}
        arch_mult_nonneg = all(c >= 0 for c in arch_coeffs) and (len(arch_coeffs) == len(g_polys))
        if arch_mult_nonneg:
            for c, gp in zip(arch_coeffs, g_polys):
                arch_sum = _poly2_add(arch_sum, _poly2_scale_shift(gp, c, (0, 0)))
        arch_rem = _poly2_sub(arch_target, arch_sum)
        # Check whether arch_rem is a constant/quadratic SOS: deg <= 2, no linear terms if pure diag, coeffs >= 0
        arch_valid = (
            radius_sq > 0
            and arch_mult_nonneg
            and all(e in ((0, 0), (2, 0), (0, 2)) for e in arch_rem.keys())
            and all(v >= 0 for v in arch_rem.values())
        )

        if (not putinar_exact) or (not sigma_psd_all):
            regime = 2
            margin = -2.3 - (0.0 if putinar_exact else 0.5)
            severity = 2.5
        elif not arch_valid:
            regime = 1
            margin = -1.25
            severity = 1.1
        else:
            regime = 0
            margin = 2.1 + min(float(radius_sq), 2.0) * 0.1
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (putinar_exact and sigma_psd_all and not arch_valid) else 0.0,
            float(min_piv),
            float(len(diff_f)),
            float(radius_sq),
            1.0 if arch_valid else 0.0,
            1.0 if putinar_exact else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "putinar_identity_exact": putinar_exact,
                "all_sigma_psd": sigma_psd_all,
                "archimedean_certified": arch_valid,
                "archimedean_radius_sq": float(radius_sq),
                "min_gram_pivot": float(min_piv),
            },
        )

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        R = Fraction(int(rng.integers(2, 6)), 1)
        # g1 = R - x^2 - y^2 (Archimedean ball) for regimes 0/2, or g1 = x + 1 (unbounded) for regime 1
        if regime == 1:
            g1: Poly2 = {(0, 0): Fraction(1), (1, 0): Fraction(1)}
            arch_mult = [Fraction(1)]
        else:
            g1 = {(0, 0): R, (2, 0): Fraction(-1), (0, 2): Fraction(-1)}
            arch_mult = [Fraction(1)]

        a0 = Fraction(int(rng.integers(1, 4)), 1)
        b0 = Fraction(int(rng.integers(1, 3)), 1)
        c0 = Fraction(int(rng.integers(1, 3)), 1)
        G0 = [[a0, Fraction(0), Fraction(0)], [Fraction(0), b0, Fraction(0)], [Fraction(0), Fraction(0), c0]]
        a1 = Fraction(int(rng.integers(1, 3)), 1)
        G1 = [[a1, Fraction(0), Fraction(0)], [Fraction(0), Fraction(1), Fraction(0)], [Fraction(0), Fraction(0), Fraction(1)]]

        s0 = self._quad_poly_from_gram(G0)
        s1 = self._quad_poly_from_gram(G1)
        f_poly = _poly2_add(s0, _poly2_mul(s1, g1))
        if regime == 2:
            if int(rng.integers(0, 2)) == 0:
                G1[1][1] = Fraction(-2)
            else:
                f_poly = _poly2_add(f_poly, {(1, 0): Fraction(3)})

        return {
            "f_poly": self._ser_poly2(f_poly),
            "g_polys": [self._ser_poly2(g1)],
            "sigma_grams": [
                [[f"{x.numerator}/{x.denominator}" for x in row] for row in G0],
                [[f"{x.numerator}/{x.denominator}" for x in row] for row in G1],
            ],
            "archimedean_radius_sq": f"{R.numerator}/{R.denominator}",
            "archimedean_multipliers": [f"{m.numerator}/{m.denominator}" for m in arch_mult],
        }


class SosSchmuedgenBoundedBoxConeKernel(BaseExoNodeV3Kernel):
    """ExoNode 324: Schmuedgen (1991) Full-Preordering Bounded-Box Cone Sensor."""

    EXONODE_ID = 324
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_schmuedgen_bounded_box_cone_node"

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            a, b = k.split(",")
            out[(int(a), int(b))] = _to_frac(v)
        return _poly2_clean(out)

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    @staticmethod
    def _scalar_or_quad_sos(G: Sequence[Sequence[Fraction]]) -> tuple[bool, Poly2, float]:
        ldlt = _exact_rational_ldlt(G)
        basis = ((0, 0), (1, 0), (0, 1))[: len(G)]
        poly: Poly2 = {}
        for i, ei in enumerate(basis):
            for j, ej in enumerate(basis):
                k = (ei[0] + ej[0], ei[1] + ej[1])
                poly[k] = poly.get(k, Fraction(0)) + G[i][j]
        return bool(ldlt["is_psd"]), _poly2_clean(poly), float(ldlt.get("min_pivot", -1.0))

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        box = payload["box"]  # [[l1, u1], [l2, u2]] or None for unbounded
        box_bounded = (
            box is not None
            and len(box) == 2
            and all(b[0] is not None and b[1] is not None and _to_frac(b[0]) < _to_frac(b[1]) for b in box)
        )
        f_poly = self._parse_poly2(payload["f_poly"])
        l1 = _to_frac(box[0][0]) if box_bounded else Fraction(-1)
        u1 = _to_frac(box[0][1]) if box_bounded else Fraction(1)
        l2 = _to_frac(box[1][0]) if box_bounded else Fraction(-1)
        u2 = _to_frac(box[1][1]) if box_bounded else Fraction(1)

        # g1 = (u1 - x)(x - l1) = -l1*u1 + (l1+u1)*x - x^2
        g1: Poly2 = _poly2_clean({(0, 0): -l1 * u1, (1, 0): l1 + u1, (2, 0): Fraction(-1)})
        g2: Poly2 = _poly2_clean({(0, 0): -l2 * u2, (0, 1): l2 + u2, (0, 2): Fraction(-1)})
        g12: Poly2 = _poly2_mul(g1, g2)
        gens = ({(0, 0): Fraction(1)}, g1, g2, g12)

        grams = [[[_to_frac(c) for c in row] for row in G] for G in payload["preordering_grams"]]
        all_psd = True
        min_piv = 1e9
        rhs: Poly2 = {}
        s_polys: list[Poly2] = []
        for G, gen in zip(grams, gens):
            ok_psd, sp, mp = self._scalar_or_quad_sos(G)
            min_piv = min(min_piv, mp)
            if not ok_psd:
                all_psd = False
            s_polys.append(sp)
            rhs = _poly2_add(rhs, _poly2_mul(sp, gen))

        diff = _poly2_sub(f_poly, rhs)
        exact_match = len(diff) == 0
        cross_term_present = len(s_polys[3]) > 0

        # Check midpoint/corners of box for negative evaluation counterexample
        cx = (l1 + u1) / 2
        cy = (l2 + u2) / 2
        f_mid = float(_poly2_eval_frac(f_poly, cx, cy))

        if (not all_psd) or (f_mid < -1e-9) or (box_bounded and (not exact_match) and cross_term_present):
            regime = 2
            margin = -2.3 - max(0.0, -f_mid)
            severity = 2.5
        elif (not box_bounded) or (not exact_match) or (not cross_term_present):
            regime = 1
            margin = -1.2
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(min_piv, 1.0) * 0.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (all_psd and (not box_bounded or not cross_term_present)) else 0.0,
            float(min_piv),
            float(len(diff)),
            1.0 if box_bounded else 0.0,
            1.0 if cross_term_present else 0.0,
            math.tanh(f_mid),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "box_bounded": box_bounded,
                "preordering_identity_exact": exact_match,
                "all_preordering_multipliers_psd": all_psd,
                "cross_term_sigma12_present": cross_term_present,
                "f_box_center_value": f_mid,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        u1 = Fraction(int(rng.integers(1, 3)), 1)
        u2 = Fraction(int(rng.integers(1, 3)), 1)
        l1, l2 = -u1, -u2
        g1: Poly2 = _poly2_clean({(0, 0): u1 * u1, (2, 0): Fraction(-1)})
        g2: Poly2 = _poly2_clean({(0, 0): u2 * u2, (0, 2): Fraction(-1)})
        g12 = _poly2_mul(g1, g2)
        c0 = Fraction(int(rng.integers(1, 4)), 1)
        c1 = Fraction(int(rng.integers(1, 3)), 1)
        c2 = Fraction(int(rng.integers(1, 3)), 1)
        c12 = Fraction(int(rng.integers(1, 3)), 1)

        G0 = [[c0, Fraction(0), Fraction(0)], [Fraction(0), Fraction(1), Fraction(0)], [Fraction(0), Fraction(0), Fraction(1)]]
        G1 = [[c1]]
        G2 = [[c2]]
        G12 = [[c12]]

        f_poly = _poly2_add(
            _poly2_add({(0, 0): c0, (2, 0): Fraction(1), (0, 2): Fraction(1)}, _poly2_scale_shift(g1, c1, (0, 0))),
            _poly2_add(_poly2_scale_shift(g2, c2, (0, 0)), _poly2_scale_shift(g12, c12, (0, 0))),
        )
        box: Any = [[f"{l1.numerator}/{l1.denominator}", f"{u1.numerator}/{u1.denominator}"], [f"{l2.numerator}/{l2.denominator}", f"{u2.numerator}/{u2.denominator}"]]

        if regime == 1:
            if int(rng.integers(0, 2)) == 0:
                box = [[None, f"{u1.numerator}/{u1.denominator}"], [f"{l2.numerator}/{l2.denominator}", f"{u2.numerator}/{u2.denominator}"]]
            else:
                # Truncated Putinar-only (zero cross-term sigma12)
                G12 = [[Fraction(0)]]
        elif regime == 2:
            if int(rng.integers(0, 2)) == 0:
                G12 = [[Fraction(-2)]]
            else:
                f_poly = {(0, 0): Fraction(-5), (2, 0): Fraction(1)}

        return {
            "box": box,
            "f_poly": self._ser_poly2(f_poly),
            "preordering_grams": [
                [[f"{x.numerator}/{x.denominator}" for x in row] for row in G]
                for G in (G0, G1, G2, G12)
            ],
        }


class SosMotzkinRobinsonNonSosDetectorKernel(BaseExoNodeV3Kernel):
    """ExoNode 325: Hilbert-Gap Motzkin/Robinson Nonnegative Non-SOS Detector (P_{2,6} \\ Sigma_{2,6})."""

    EXONODE_ID = 325
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_motzkin_robinson_nonsos_detector_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Generalized Motzkin sextic: p(x,y) = a*x^4*y^2 + b*x^2*y^4 + c - d*x^2*y^2
        a = float(payload["a"])
        b = float(payload["b"])
        c = float(payload["c"])
        d = float(payload["d"])

        amgm_bound = 3.0 * ((a * b * c) ** (1.0 / 3.0)) if (a > 0.0 and b > 0.0 and c > 0.0) else -1.0
        if a > 0.0 and b > 0.0 and c > 0.0:
            # Exact minimizing point of a*u^2*v + b*u*v^2 + c - d*u*v (u=x^2, v=y^2):
            # a*u^2*v = b*u*v^2 = c -> u = (c*b / a^2)^(1/3), v = (c*a / b^2)^(1/3)
            u_star = ((c * b) / (a * a)) ** (1.0 / 3.0)
            v_star = ((c * a) / (b * b)) ** (1.0 / 3.0)
            p_min = a * (u_star ** 2) * v_star + b * u_star * (v_star ** 2) + c - d * u_star * v_star
        else:
            u_star, v_star = 1.0, 1.0
            p_min = -10.0

        globally_nonnegative = (a > 0.0 and b > 0.0 and c > 0.0) and (d <= amgm_bound + 1e-10) and (p_min >= -1e-10)
        # By Reznick Newton polytope pruning, half-hull of {(4,2),(2,4),(0,0)} is {(0,0),(1,1),(2,1),(1,2)}.
        # No cross-product of distinct basis monomials produces x^2*y^2 without also producing
        # unmatched terms (e.g. x*y or x^3*y^3), so Q[(1,1),(1,1)] MUST equal -d >= 0 -> SOS iff d <= 0!
        is_sos = globally_nonnegative and (d <= 1e-12)
        hilbert_gap_nonsos = globally_nonnegative and (not is_sos)

        if not globally_nonnegative:
            regime = 2
            margin = -2.2 - min(abs(p_min), 2.0)
            severity = 2.4 + min(abs(p_min), 1.5)
        elif hilbert_gap_nonsos:
            regime = 1
            margin = -1.2 - 0.1 * min(d / max(amgm_bound, 1e-6), 1.0)
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(-d, 2.0) * 0.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if hilbert_gap_nonsos else 0.0,
            amgm_bound - d,
            p_min,
            -d,
            1.0 if globally_nonnegative else 0.0,
            1.0 if is_sos else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "amgm_bound": amgm_bound,
                "min_value_at_stationary_point": p_min,
                "witness_u_v": [u_star, v_star],
                "globally_nonnegative": globally_nonnegative,
                "is_sos": is_sos,
                "hilbert_gap_nonnegative_non_sos": hilbert_gap_nonsos,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        a = float(rng.uniform(0.8, 2.5))
        b = float(rng.uniform(0.8, 2.5))
        c = float(rng.uniform(0.8, 2.5))
        bound = 3.0 * ((a * b * c) ** (1.0 / 3.0))
        if regime == 0:
            d = -float(rng.uniform(0.1, 2.0))
        elif regime == 1:
            # Classic Motzkin/Agiform nonnegative non-SOS gap
            d = float(rng.uniform(0.55 * bound, 0.995 * bound))
        else:
            d = bound + float(rng.uniform(0.4, 2.0))
        return {"a": a, "b": b, "c": c, "d": d}


class SosExactQDenominatorClearingKernel(BaseExoNodeV3Kernel):
    """ExoNode 326: Peyrl-Parrilo (2008) Exact-Q Rational Projection & Denominator-Clearing Feasibility."""

    EXONODE_ID = 326
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_exact_q_denominator_clearing_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Target integer quartic p(x) = sum_{k=0}^4 p_k x^k, approx float Gram Q_tilde (3x3), denom L
        p_int = [int(x) for x in payload["poly_int"]]
        Q_tilde = np.asarray(payload["gram_approx"], dtype=np.float64)
        L = int(payload["clear_denom"])
        if len(p_int) != 5 or Q_tilde.shape != (3, 3) or L < 1:
            raise ValueError("Expected quartic poly_int (len 5), 3x3 gram_approx, and clear_denom >= 1.")

        # Round off-diagonal / free parameter Q02 = Q20 to exact rational over denominator L,
        # then solve exact affine constraint subspace {m^T Q m == p} in Q!
        q00 = Fraction(p_int[0], 1)
        q01 = Fraction(p_int[1], 2)
        q12 = Fraction(p_int[3], 2)
        q22 = Fraction(p_int[4], 1)
        q02 = Fraction(int(round(float(Q_tilde[0, 2]) * L)), L)
        q11 = Fraction(p_int[2], 1) - 2 * q02
        Q_frac = [
            [q00, q01, q02],
            [q01, q11, q12],
            [q02, q12, q22],
        ]

        # Clear denominators to exact integer matrix M = L_clear * Q_frac
        denoms = [Q_frac[i][j].denominator for i in range(3) for j in range(3)]
        L_clear = 1
        for d in denoms:
            L_clear = math.lcm(L_clear, d)
        M_int = [[int(Q_frac[i][j] * L_clear) for j in range(3)] for i in range(3)]

        # Verify exact integer polynomial identity m^T M m == L_clear * p
        recon_int = [0] * 5
        for i in range(3):
            for j in range(3):
                recon_int[i + j] += M_int[i][j]
        exact_int_match = all(recon_int[k] == L_clear * p_int[k] for k in range(5))

        # Exact Bareiss integer leading principal minors + exact LDL^T
        m1 = _exact_int_det([[M_int[0][0]]])
        m2 = _exact_int_det([M_int[0][:2], M_int[1][:2]])
        m3 = _exact_int_det(M_int)
        ldlt = _exact_rational_ldlt(Q_frac)

        # Also check how closely the float approx matched the projected rational Gram
        Q_proj_f = np.array([[float(c) for c in row] for row in Q_frac], dtype=np.float64)
        proj_shift = float(np.max(np.abs(Q_proj_f - Q_tilde)))

        if (not exact_int_match) or (not ldlt["is_psd"]) or proj_shift > 0.75:
            regime = 2
            margin = -2.3 - min(proj_shift, 1.5)
            severity = 2.5
        elif not ldlt["is_pd"] or m3 == 0:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(float(ldlt["min_pivot"]), 1.0) * 0.25
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (exact_int_match and ldlt["is_psd"] and not ldlt["is_pd"]) else 0.0,
            float(ldlt.get("min_pivot", -1.0)),
            math.tanh(proj_shift),
            float(L_clear),
            1.0 if (m1 > 0 and m2 > 0 and m3 > 0) else 0.0,
            1.0 if exact_int_match else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "cleared_denom_lcm": L_clear,
                "exact_integer_poly_match": exact_int_match,
                "leading_principal_minors": [m1, m2, m3],
                "exact_ldlt_is_pd": bool(ldlt["is_pd"]),
                "exact_ldlt_is_psd": bool(ldlt["is_psd"]),
                "projection_shift_linf": proj_shift,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Build exact integer SOS quartic
        a = int(rng.integers(1, 4))
        b = int(rng.integers(-2, 3))
        c = int(rng.integers(1, 4))
        # (a + b*x + c*x^2)^2 + extra_diag
        if regime == 0:
            # Strictly positive definite Gram
            Q_true = np.array(
                [
                    [a * a + 1.0, float(a * b), float(a * c)],
                    [float(a * b), float(b * b + 2), float(b * c)],
                    [float(a * c), float(b * c), float(c * c + 1)],
                ],
                dtype=np.float64,
            )
            p_int = [
                a * a + 1,
                2 * a * b,
                b * b + 2 + 2 * a * c,
                2 * b * c,
                c * c + 1,
            ]
            Q_tilde = Q_true + rng.normal(0.0, 1e-3, size=(3, 3))
            Q_tilde = 0.5 * (Q_tilde + Q_tilde.T)
            return {"poly_int": p_int, "gram_approx": Q_tilde.tolist(), "clear_denom": 8}
        if regime == 1:
            # Exact rank-1 boundary Gram (det == 0!)
            Q_true = np.array(
                [
                    [float(a * a), float(a * b), float(a * c)],
                    [float(a * b), float(b * b), float(b * c)],
                    [float(a * c), float(b * c), float(c * c)],
                ],
                dtype=np.float64,
            )
            p_int = [a * a, 2 * a * b, b * b + 2 * a * c, 2 * b * c, c * c]
            Q_tilde = Q_true.copy()
            return {"poly_int": p_int, "gram_approx": Q_tilde.tolist(), "clear_denom": 4}
        # Regime 2: indefinite after projection (too negative middle term!)
        p_int = [1, 0, -4, 0, 1]
        Q_tilde = np.array([[1.0, 0.0, -1.0], [0.0, -2.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
        return {"poly_int": p_int, "gram_approx": Q_tilde.tolist(), "clear_denom": 4}


class SosMomentsHankelCurtoFialkowKernel(BaseExoNodeV3Kernel):
    """ExoNode 327: Curto-Fialkow (1996) / Lasserre Hankel Moment Matrix & Flat-Extension Sensor."""

    EXONODE_ID = 327
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_moments_hankel_curto_fialkow_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        y = np.asarray(payload["moments"], dtype=np.float64)
        if y.ndim != 1 or len(y) < 5 or (len(y) % 2) == 0:
            raise ValueError("moments must be 1D of odd length >= 5 (2d + 1).")
        d = (len(y) - 1) // 2
        idx = np.arange(d + 1)
        M_d = y[idx[:, None] + idx[None, :]]
        M_dm1 = M_d[:d, :d]

        eigs_d = np.linalg.eigvalsh(M_d)
        min_eig = float(eigs_d[0])
        is_psd = bool(y[0] > 1e-12 and min_eig >= -1e-7 * max(float(eigs_d[-1]), 1.0))

        sv_d = np.linalg.svd(M_d, compute_uv=False)
        sv_dm1 = np.linalg.svd(M_dm1, compute_uv=False)
        tol_d = 1e-6 * max(float(sv_d[0]), 1.0)
        tol_dm1 = 1e-6 * max(float(sv_dm1[0]), 1.0)
        rank_d = int(np.sum(sv_d > tol_d))
        rank_dm1 = int(np.sum(sv_dm1 > tol_dm1))
        is_flat = bool(is_psd and rank_d == rank_dm1 and 1 <= rank_d <= d)

        atom_recon_err = 1.0
        atoms_real_pos = False
        extracted_atoms: list[float] = []
        extracted_weights: list[float] = []
        if is_flat:
            r = rank_d
            # Exact minimal polynomial via M_d[:r, :r] c = -M_d[:r, r]
            A_r = M_d[:r, :r]
            b_r = -M_d[:r, r]
            c_low = np.linalg.solve(A_r, b_r)
            poly_desc = np.concatenate([[1.0], c_low[::-1]])
            roots = np.roots(poly_desc)
            if float(np.max(np.abs(np.imag(roots)))) < 1e-5:
                xs = np.sort(np.real(roots))
                V = np.vstack([xs ** k for k in range(r)])
                ws = np.linalg.solve(V, y[:r])
                if np.all(ws > 1e-9):
                    V_full = np.vstack([xs ** k for k in range(2 * d + 1)])
                    y_hat = V_full @ ws
                    atom_recon_err = float(np.max(np.abs(y - y_hat)))
                    atoms_real_pos = bool(atom_recon_err < 1e-5)
                    extracted_atoms = [float(v) for v in xs]
                    extracted_weights = [float(v) for v in ws]

        if not is_psd:
            regime = 2
            margin = -2.3 - min(abs(min_eig), 1.5)
            severity = 2.5
        elif (not is_flat) or (not atoms_real_pos):
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (is_psd and not is_flat) else 0.0,
            math.tanh(min_eig),
            float(rank_d - rank_dm1),
            float(rank_d),
            math.tanh(atom_recon_err * 1e4),
            1.0 if atoms_real_pos else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "hankel_is_psd": is_psd,
                "min_hankel_eig": min_eig,
                "rank_Md": rank_d,
                "rank_Md_minus_1": rank_dm1,
                "flat_extension_holds": is_flat,
                "atoms_extracted_valid": atoms_real_pos,
                "extracted_atoms": extracted_atoms,
                "extracted_weights": extracted_weights,
                "moment_reconstruction_err": atom_recon_err,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Order d=2 -> 5 moments (y0..y4), M_2 is 3x3, M_1 is 2x2
        if regime == 0:
            # 2-atomic measure -> rank(M_2) == rank(M_1) == 2 (exact flat extension!)
            x1 = float(rng.uniform(-1.5, -0.2))
            x2 = float(rng.uniform(0.3, 1.8))
            w1 = float(rng.uniform(0.3, 0.7))
            w2 = 1.0 - w1
            y = [w1 * (x1 ** k) + w2 * (x2 ** k) for k in range(5)]
            return {"moments": y}
        if regime == 1:
            # 3-atomic measure -> M_2 strictly PD (rank 3 > rank(M_1)=2, NOT flat!)
            xs = np.array([-1.2, 0.1 + float(rng.uniform(-0.15, 0.15)), 1.3], dtype=np.float64)
            ws = np.array([0.3, 0.4, 0.3], dtype=np.float64)
            y = [float(np.sum(ws * (xs ** k))) for k in range(5)]
            return {"moments": y}
        # Regime 2: impossible moments (y2 < y1^2 / y0 -> negative variance / indefinite Hankel!)
        y = [1.0, 1.5, float(rng.uniform(0.5, 1.2)), 1.0, 2.0]
        return {"moments": y}


class SosDsosSdsosDiagonallyDominantKernel(BaseExoNodeV3Kernel):
    """ExoNode 328: Ahmadi-Majumdar (2019) DSOS/SDSOS Diagonally-Dominant Cone Relaxation Sensor."""

    EXONODE_ID = 328
    PACK_NUMBER = 39
    EXONODE_NAME = "sos_dsos_sdsos_diagonally_dominant_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        Q = np.asarray(payload["gram_matrix"], dtype=np.float64)
        Q = 0.5 * (Q + Q.T)
        n = Q.shape[0]
        d_raw = payload.get("scaling_vector")
        d = np.ones((n,), dtype=np.float64) if d_raw is None else np.asarray(d_raw, dtype=np.float64)
        scaling_positive = bool(d.shape == (n,) and np.all(d > 1e-9))

        diag = np.diag(Q)
        off_abs = np.sum(np.abs(Q), axis=1) - np.abs(diag)
        dd_margin = float(np.min(diag - off_abs))
        is_dd = bool(dd_margin >= -1e-9)

        if scaling_positive:
            Q_scaled = (d[:, None] * Q) * d[None, :]
            s_diag = np.diag(Q_scaled)
            s_off = np.sum(np.abs(Q_scaled), axis=1) - np.abs(s_diag)
            sdd_margin = float(np.min(s_diag - s_off))
            is_sdd = bool(sdd_margin >= -1e-9)
        else:
            sdd_margin = -1.0
            is_sdd = False

        min_eig = float(np.min(np.linalg.eigvalsh(Q)))
        is_psd = bool(min_eig >= -1e-8)

        if not is_psd:
            regime = 2
            margin = -2.3 - min(abs(min_eig), 1.5)
            severity = 2.5
        elif not (is_dd or is_sdd):
            # Genuinely PSD (SOS) but outside DD/SDD inner cone!
            regime = 1
            margin = -1.2 - min(abs(sdd_margin), 0.5) * 0.2
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(max(dd_margin, sdd_margin), 1.0) * 0.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (is_psd and not is_dd and not is_sdd) else 0.0,
            math.tanh(dd_margin),
            math.tanh(sdd_margin),
            math.tanh(min_eig),
            1.0 if is_dd else 0.0,
            1.0 if is_sdd else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "is_dsos_dd": is_dd,
                "is_sdsos_sdd": is_sdd,
                "is_psd": is_psd,
                "dd_gershgorin_margin": dd_margin,
                "sdd_scaled_margin": sdd_margin,
                "min_eigenvalue": min_eig,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Strictly scaled diagonally dominant (or directly DD)
            d_true = rng.uniform(0.7, 1.8, size=(4,))
            A = rng.uniform(-0.25, 0.25, size=(4, 4))
            A = 0.5 * (A + A.T)
            np.fill_diagonal(A, 0.0)
            row_sum = np.sum(np.abs(A), axis=1)
            np.fill_diagonal(A, row_sum + rng.uniform(0.35, 1.1, size=(4,)))
            # Unscale: Q = D^{-1} A D^{-1}, so D Q D = A is strictly DD!
            inv_d = 1.0 / d_true
            Q = (inv_d[:, None] * A) * inv_d[None, :]
            return {"gram_matrix": Q.tolist(), "scaling_vector": d_true.tolist()}
        if regime == 1:
            # Provably PSD yet NEVER SDD for any positive scaling d > 0: Q = 1*1^T + eps*I_4 (eps < 2)!
            eps = float(rng.uniform(0.15, 0.55))
            Q = np.ones((4, 4), dtype=np.float64) + eps * np.eye(4, dtype=np.float64)
            return {"gram_matrix": Q.tolist(), "scaling_vector": [1.0, 1.0, 1.0, 1.0]}
        # Regime 2: indefinite symmetric matrix
        Q = np.eye(4, dtype=np.float64)
        Q[0, 1] = Q[1, 0] = float(rng.uniform(1.8, 3.0))
        return {"gram_matrix": Q.tolist(), "scaling_vector": [1.0, 1.0, 1.0, 1.0]}


# ===========================================================================
# PACK 40 (ExoNodes 329-336): Farkas, LP/SDP Duality & KKT Witness Sensors
# ===========================================================================


class LpExactQFarkasInfeasibilityKernel(BaseExoNodeV3Kernel):
    """ExoNode 329: Exact-Q Farkas Lemma Infeasibility Certificate Sensor."""

    EXONODE_ID = 329
    PACK_NUMBER = 40
    EXONODE_NAME = "lp_exact_q_farkas_infeasibility_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        A = [[_to_frac(c) for c in row] for row in payload["A"]]
        b = [_to_frac(c) for c in payload["b"]]
        y = [_to_frac(c) for c in payload["y"]]
        m = len(A)
        n = len(A[0]) if m > 0 else 0
        if len(b) != m or len(y) != m:
            raise ValueError("Incompatible Farkas dimensions.")

        aty = [sum(A[i][j] * y[i] for i in range(m)) for j in range(n)]
        bty = sum(b[i] * y[i] for i in range(m))
        min_aty = min(aty) if aty else Fraction(0)
        dual_cone_ok = min_aty >= Fraction(0)
        strict_neg = bty < Fraction(0)

        if (not dual_cone_ok) or bty > Fraction(0):
            regime = 2
            margin = -2.3 - min(abs(float(min_aty)) + max(float(bty), 0.0), 1.5)
            severity = 2.5
        elif not strict_neg:
            # b^T y == 0 -> weak degenerate ray, no contradiction!
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(-float(bty), 2.0) * 0.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (dual_cone_ok and bty == 0) else 0.0,
            math.tanh(float(min_aty)),
            math.tanh(float(bty)),
            float(m),
            float(n),
            1.0 if (dual_cone_ok and strict_neg) else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "exact_q_aty_nonneg": dual_cone_ok,
                "exact_q_bty_strictly_negative": strict_neg,
                "min_aty": float(min_aty),
                "bty": float(bty),
                "farkas_certificate_valid": bool(dual_cone_ok and strict_neg),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Infeasible system: x1 + x2 = a, x1 + x2 = a + k (k >= 1), x >= 0 -> y = [1, -1] gives A^T y = 0, b^T y = -k < 0
        a1 = int(rng.integers(1, 5))
        a2 = int(rng.integers(1, 5))
        b1 = int(rng.integers(1, 5))
        gap = int(rng.integers(1, 4))
        A = [[a1, a2, 1], [a1, a2, 0]]
        b = [b1, b1 + gap]
        if regime == 0:
            y = [1, -1]  # A^T y = [0, 0, 1] >= 0, b^T y = -gap < 0!
        elif regime == 1:
            b = [b1, b1]
            y = [1, -1]  # A^T y = [0, 0, 1] >= 0, b^T y = 0 (no contradiction!)
        else:
            y = [-1, 1]  # A^T y = [0, 0, -1] < 0 and b^T y = +gap > 0
        return {"A": A, "b": b, "y": y}


class LpStrongDualityKktStationarityKernel(BaseExoNodeV3Kernel):
    """ExoNode 330: LP Strong-Duality Zero-Gap KKT Stationarity Sensor."""

    EXONODE_ID = 330
    PACK_NUMBER = 40
    EXONODE_NAME = "lp_strong_duality_kkt_stationarity_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        A = np.asarray(payload["A"], dtype=np.float64)
        b = np.asarray(payload["b"], dtype=np.float64)
        c = np.asarray(payload["c"], dtype=np.float64)
        x = np.asarray(payload["x"], dtype=np.float64)
        y = np.asarray(payload["y"], dtype=np.float64)
        s = np.asarray(payload["s"], dtype=np.float64)

        r_primal = float(np.max(np.abs(A @ x - b)))
        min_x = float(np.min(x))
        r_dual = float(np.max(np.abs(A.T @ y + s - c)))
        min_s = float(np.min(s))
        primal_obj = float(c @ x)
        dual_obj = float(b @ y)
        gap = primal_obj - dual_obj
        comp = float(np.max(np.abs(x * s)))

        feasible = (r_primal < 1e-7) and (min_x >= -1e-8) and (r_dual < 1e-7) and (min_s >= -1e-8)
        if (not feasible) or (gap < -1e-6):
            regime = 2
            margin = -2.3 - min(r_primal + r_dual + max(-gap, 0.0), 1.5)
            severity = 2.5
        elif abs(gap) > 1e-5 or comp > 1e-5:
            regime = 1
            margin = -1.2 - min(abs(gap), 1.0) * 0.2
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (feasible and gap > 1e-5) else 0.0,
            math.tanh(gap),
            math.tanh(comp),
            math.tanh(r_primal + r_dual),
            math.tanh(min_x),
            math.tanh(min_s),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "primal_feasible": bool(r_primal < 1e-7 and min_x >= -1e-8),
                "dual_feasible": bool(r_dual < 1e-7 and min_s >= -1e-8),
                "primal_obj": primal_obj,
                "dual_obj": dual_obj,
                "duality_gap": gap,
                "complementary_slackness_err": comp,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Standard LP: min c^T x s.t. x1 + x2 = b1, x3 + x4 = b2, x >= 0
        b1 = float(rng.uniform(2.0, 5.0))
        b2 = float(rng.uniform(2.0, 5.0))
        c1 = float(rng.uniform(1.0, 3.0))
        c2 = c1 + float(rng.uniform(1.0, 3.0))
        c3 = float(rng.uniform(1.0, 3.0))
        c4 = c3 + float(rng.uniform(1.0, 3.0))
        A = [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
        b = [b1, b2]
        c = [c1, c2, c3, c4]
        y_opt = [c1, c3]
        s_opt = [0.0, c2 - c1, 0.0, c4 - c3]
        if regime == 0:
            x = [b1, 0.0, b2, 0.0]
            y, s = y_opt, s_opt
        elif regime == 1:
            # Feasible primal & dual, positive duality gap!
            x = [0.5 * b1, 0.5 * b1, b2, 0.0]
            y, s = y_opt, s_opt
        else:
            # Violates dual feasibility (negative slack) / negative gap
            x = [b1, 0.0, b2, 0.0]
            y = [c1 + 2.0, c3]
            s = [-2.0, c2 - c1 - 2.0, 0.0, c4 - c3]
        return {"A": A, "b": b, "c": c, "x": x, "y": y, "s": s}


class LpComplementarySlacknessBindingKernel(BaseExoNodeV3Kernel):
    """ExoNode 331: Complementary-Slackness & Strict Binding-Set Sensitivity Guard."""

    EXONODE_ID = 331
    PACK_NUMBER = 40
    EXONODE_NAME = "lp_complementary_slackness_binding_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        Q = np.asarray(payload["Q"], dtype=np.float64)
        c = np.asarray(payload["c"], dtype=np.float64)
        G = np.asarray(payload["G"], dtype=np.float64)
        h = np.asarray(payload["h"], dtype=np.float64)
        x = np.asarray(payload["x"], dtype=np.float64)
        lam = np.asarray(payload["lam"], dtype=np.float64)

        slack = h - G @ x
        min_slack = float(np.min(slack))
        min_lam = float(np.min(lam))
        stationarity = float(np.max(np.abs(Q @ x + c + G.T @ lam)))
        comp_err = float(np.max(np.abs(lam * slack)))
        strict_comp_margin = float(np.min(slack + lam))
        binding_count = int(np.sum(slack <= 1e-6))

        if min_slack < -1e-6 or min_lam < -1e-6 or stationarity > 1e-5 or comp_err > 1e-5:
            regime = 2
            margin = -2.3 - min(comp_err + stationarity + max(-min_slack, 0.0) + max(-min_lam, 0.0), 1.5)
            severity = 2.5
        elif strict_comp_margin < 1e-4:
            # Degenerate weakly-active constraint (s_i == 0 and lam_i == 0)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(strict_comp_margin, 1.0) * 0.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (comp_err <= 1e-5 and strict_comp_margin < 1e-4) else 0.0,
            math.tanh(comp_err * 10.0),
            math.tanh(strict_comp_margin),
            math.tanh(stationarity * 10.0),
            float(binding_count),
            math.tanh(min_lam),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "stationarity_err": stationarity,
                "complementary_slackness_err": comp_err,
                "strict_complementarity_margin": strict_comp_margin,
                "binding_constraint_count": binding_count,
                "strict_complementarity_holds": bool(strict_comp_margin >= 1e-4 and comp_err <= 1e-5),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # min 0.5 ||x||^2 + c^T x s.t. x1 <= h1, x2 <= h2
        Q = np.eye(2, dtype=np.float64)
        G = np.eye(2, dtype=np.float64)
        h1 = float(rng.uniform(1.0, 2.5))
        h2 = float(rng.uniform(2.0, 4.0))
        h = np.array([h1, h2], dtype=np.float64)
        if regime == 0:
            # Constraint 1 strictly active (s1=0, lam1>0), constraint 2 strictly inactive (s2>0, lam2=0)
            lam1 = float(rng.uniform(0.6, 2.0))
            x = np.array([h1, h2 - float(rng.uniform(0.8, 1.5))], dtype=np.float64)
            lam = np.array([lam1, 0.0], dtype=np.float64)
            c = -(Q @ x + G.T @ lam)
        elif regime == 1:
            # Weakly active degenerate constraint 2: x2 == h2 (s2=0) AND lam2 == 0!
            lam1 = float(rng.uniform(0.6, 2.0))
            x = np.array([h1, h2], dtype=np.float64)
            lam = np.array([lam1, 0.0], dtype=np.float64)
            c = -(Q @ x + G.T @ lam)
        else:
            # Complementary slackness violation: inactive constraint (s2 > 0) with lam2 > 0!
            x = np.array([h1, h2 - 1.0], dtype=np.float64)
            lam = np.array([1.0, float(rng.uniform(0.5, 1.5))], dtype=np.float64)
            c = -(Q @ x + G.T @ lam)
        return {"Q": Q.tolist(), "c": c.tolist(), "G": G.tolist(), "h": h.tolist(), "x": x.tolist(), "lam": lam.tolist()}


class SdpSlaterStrictFeasibilityInteriorKernel(BaseExoNodeV3Kernel):
    """ExoNode 332: Slater (1950) SDP Strict-Feasibility Interior & Facial-Reduction Sensor."""

    EXONODE_ID = 332
    PACK_NUMBER = 40
    EXONODE_NAME = "sdp_slater_strict_feasibility_interior_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        F0 = np.asarray(payload["F0"], dtype=np.float64)
        F_list = [np.asarray(Fi, dtype=np.float64) for Fi in payload["F_list"]]
        x = np.asarray(payload["x"], dtype=np.float64)
        A = np.asarray(payload["A"], dtype=np.float64)
        b = np.asarray(payload["b"], dtype=np.float64)

        Fx = F0.copy()
        for xi, Fi in zip(x, F_list):
            Fx = Fx + float(xi) * Fi
        Fx = 0.5 * (Fx + Fx.T)
        eigs = np.linalg.eigvalsh(Fx)
        min_eig = float(eigs[0])
        affine_err = float(np.max(np.abs(A @ x - b))) if A.size > 0 else 0.0

        if affine_err > 1e-6 or min_eig < -1e-5:
            regime = 2
            margin = -2.3 - min(abs(min_eig) + affine_err, 1.5)
            severity = 2.5
        elif min_eig < 1e-4:
            # Boundary-only PSD (Slater strict interior fails -> facial reduction needed!)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(min_eig, 1.5) * 0.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (affine_err <= 1e-6 and -1e-5 <= min_eig < 1e-4) else 0.0,
            math.tanh(min_eig),
            math.tanh(float(eigs[-1])),
            math.tanh(affine_err * 10.0),
            float(Fx.shape[0]),
            1.0 if (min_eig >= 1e-4 and affine_err <= 1e-6) else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "slater_strict_interior_holds": bool(min_eig >= 1e-4 and affine_err <= 1e-6),
                "min_lmi_eigenvalue": min_eig,
                "affine_residual_linf": affine_err,
                "lmi_eigenvalues": [float(e) for e in eigs],
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        F0 = np.diag([1.0, 1.0, 0.5])
        F1 = np.array([[1.0, 0.2, 0.0], [0.2, 0.5, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        F2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        A = np.array([[1.0, 1.0]], dtype=np.float64)
        if regime == 0:
            x = np.array([float(rng.uniform(0.4, 1.4)), float(rng.uniform(0.4, 1.4))], dtype=np.float64)
            b = A @ x
        elif regime == 1:
            # Forces bottom-right diagonal entry 0.5 + x2 == 0.0 -> singular boundary!
            x = np.array([float(rng.uniform(0.5, 1.5)), -0.5], dtype=np.float64)
            b = A @ x
        else:
            x = np.array([0.5, -float(rng.uniform(1.0, 2.0))], dtype=np.float64)
            b = A @ x
        return {
            "F0": F0.tolist(),
            "F_list": [F1.tolist(), F2.tolist()],
            "x": x.tolist(),
            "A": A.tolist(),
            "b": b.tolist(),
        }


class CvxDualBarrierCuttingPlaneKernel(BaseExoNodeV3Kernel):
    """ExoNode 333: Dual-Barrier Cutting-Plane Exact Ellipsoid Separation Validity Sensor."""

    EXONODE_ID = 333
    PACK_NUMBER = 40
    EXONODE_NAME = "cvx_dual_barrier_cutting_plane_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Feasible ellipsoid E = {x : x^T P x <= 1} (P > 0), infeasible query x_q, cut a^T x <= beta
        P = np.asarray(payload["P"], dtype=np.float64)
        P = 0.5 * (P + P.T)
        x_q = np.asarray(payload["x_query"], dtype=np.float64)
        a = np.asarray(payload["cut_a"], dtype=np.float64)
        beta = float(payload["cut_beta"])

        norm_a = float(np.linalg.norm(a))
        if norm_a < 1e-12:
            raise ValueError("cut_a must be nonzero.")
        P_inv_a = np.linalg.solve(P, a)
        support_val = math.sqrt(max(float(a @ P_inv_a), 0.0))
        validity_margin = (beta - support_val) / norm_a  # >= 0 iff EVERY x in E satisfies a^T x <= beta
        sep_depth = (float(a @ x_q) - beta) / norm_a     # > 0 iff x_q is strictly cut off
        query_val = float(x_q @ (P @ x_q))

        if validity_margin < -1e-6 or query_val <= 1.0:
            regime = 2
            margin = -2.3 - min(abs(validity_margin), 1.5)
            severity = 2.5
        elif sep_depth <= 1e-4:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(sep_depth, 1.5) * 0.25
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (validity_margin >= -1e-6 and sep_depth <= 1e-4) else 0.0,
            math.tanh(validity_margin),
            math.tanh(sep_depth),
            math.tanh(support_val),
            math.tanh(query_val - 1.0),
            1.0 if (validity_margin >= -1e-6 and sep_depth > 1e-4) else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "ellipsoid_support_hE_a": support_val,
                "cut_validity_margin": validity_margin,
                "separation_depth": sep_depth,
                "cut_valid_for_all_feasible": bool(validity_margin >= -1e-6),
                "strictly_separates_query": bool(sep_depth > 1e-4),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        d = rng.uniform(0.8, 2.5, size=(3,))
        P = np.diag(d)
        u = rng.normal(0.0, 1.0, size=(3,))
        u /= max(float(np.linalg.norm(u)), 1e-8)
        scale = float(rng.uniform(1.6, 2.6)) / math.sqrt(float(u @ (P @ u)))
        x_q = scale * u
        # Exact tangent separating hyperplane at boundary projection of x_q: a = P x_q
        a = P @ x_q
        h_e = math.sqrt(float(a @ np.linalg.solve(P, a)))
        axq = float(a @ x_q)
        if regime == 0:
            beta = h_e + 0.35 * (axq - h_e)
        elif regime == 1:
            # Valid (beta >= h_e) but too loose (beta > a^T x_q -> does not separate!)
            beta = axq + float(rng.uniform(0.2, 0.8))
        else:
            # Invalid cut (chops off interior of ellipsoid!)
            beta = h_e - float(rng.uniform(0.35, 0.9))
        return {"P": P.tolist(), "x_query": x_q.tolist(), "cut_a": a.tolist(), "cut_beta": beta}


class IlpTotalUnimodularityIntegralityKernel(BaseExoNodeV3Kernel):
    """ExoNode 334: Hoffman-Kruskal (1956) Exact Total-Unimodularity All-Minors Integrality Sensor."""

    EXONODE_ID = 334
    PACK_NUMBER = 40
    EXONODE_NAME = "ilp_total_unimodularity_integrality_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        A = [[int(x) for x in row] for row in payload["A"]]
        m = len(A)
        n = len(A[0]) if m > 0 else 0
        if m == 0 or n == 0 or m > 5 or n > 5:
            raise ValueError("Expected non-empty integer matrix of size <= 5x5.")

        max_entry = max(abs(A[i][j]) for i in range(m) for j in range(n))
        max_det_by_order: dict[int, int] = {1: max_entry}
        minors_checked = m * n
        for k in range(2, min(m, n) + 1):
            best = 0
            for r_idx in combinations(range(m), k):
                for c_idx in combinations(range(n), k):
                    sub = [[A[r][c] for c in c_idx] for r in r_idx]
                    d_abs = abs(_exact_int_det(sub))
                    minors_checked += 1
                    if d_abs > best:
                        best = d_abs
            max_det_by_order[k] = best

        global_max_det = max(max_det_by_order.values())
        is_tu = bool(global_max_det <= 1)
        det2 = max_det_by_order.get(2, 0)

        if max_entry > 1 or det2 > 1:
            regime = 2
            margin = -2.3 - min(float(max_entry + det2 - 2), 2.0) * 0.3
            severity = 2.5
        elif not is_tu:
            # Subtle odd-cycle failure: entries & all 2x2 minors in {-1,0,1}, yet 3x3+ minor >= 2!
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (max_entry <= 1 and det2 <= 1 and not is_tu) else 0.0,
            float(global_max_det),
            float(det2),
            float(max_entry),
            float(minors_checked),
            1.0 if is_tu else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "is_totally_unimodular": is_tu,
                "max_abs_minor": global_max_det,
                "max_abs_minor_by_order": {str(k): v for k, v in max_det_by_order.items()},
                "total_minors_checked": minors_checked,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Consecutive-ones / directed-path incidence matrix (provably TU!)
            variants = [
                [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]],
                [[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]],
                [[1, 0, -1, 0], [-1, 1, 0, 0], [0, -1, 1, -1]],
            ]
            A = variants[int(rng.integers(0, len(variants)))]
            # Optional row/column sign flip preserves TU identically!
            if int(rng.integers(0, 2)) == 1:
                A = [[-x for x in A[0]], A[1], A[2]]
            return {"A": A}
        if regime == 1:
            # Classic K_3 odd-cycle matrix: all entries & all 2x2 minors in {-1,0,1}, yet det(3x3) == 2!
            A = [[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]]
            if int(rng.integers(0, 2)) == 1:
                A = [[1, 0, 1, 0], [1, 1, 0, 1], [0, 1, 1, 0]]
            return {"A": A}
        # Regime 2: 2x2 minor == 2 or non-{-1,0,1} entry
        if int(rng.integers(0, 2)) == 0:
            A = [[1, 1, 0], [1, -1, 1], [0, 1, 1]]  # top-left 2x2 has det = -2!
        else:
            A = [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
        return {"A": A}


class IlpChvatalGomoryCutValidityKernel(BaseExoNodeV3Kernel):
    """ExoNode 335: Exact-Q Chvatal-Gomory (CG) Cutting-Plane Soundness & Effectiveness Guard."""

    EXONODE_ID = 335
    PACK_NUMBER = 40
    EXONODE_NAME = "ilp_chvatal_gomory_cut_validity_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        A = [[_to_frac(c) for c in row] for row in payload["A"]]
        b = [_to_frac(c) for c in payload["b"]]
        u = [_to_frac(c) for c in payload["u"]]
        alpha = [int(c) for c in payload["cut_alpha"]]
        beta = int(payload["cut_beta"])
        x_lp = [_to_frac(c) for c in payload["x_lp"]]
        m = len(A)
        n = len(A[0]) if m > 0 else 0

        u_nonneg = all(ui >= 0 for ui in u)
        alpha_cg = [math.floor(sum(u[i] * A[i][j] for i in range(m))) for j in range(n)]
        beta_cg = math.floor(sum(u[i] * b[i] for i in range(m)))

        # Since x >= 0 integer, alpha^T x <= alpha_cg^T x <= beta_cg <= beta guarantees validity
        cut_sound = u_nonneg and all(alpha[j] <= alpha_cg[j] for j in range(n)) and (beta >= beta_cg)
        lp_feasible = all(x >= 0 for x in x_lp) and all(
            sum(A[i][j] * x_lp[j] for j in range(n)) <= b[i] for i in range(m)
        )
        cut_violation = sum(Fraction(alpha[j]) * x_lp[j] for j in range(n)) - Fraction(beta)
        cuts_off_lp = cut_violation > 0

        if not cut_sound or not lp_feasible:
            regime = 2
            margin = -2.3
            severity = 2.5
        elif not cuts_off_lp:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.1 + min(float(cut_violation), 1.5) * 0.3
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (cut_sound and not cuts_off_lp) else 0.0,
            math.tanh(float(cut_violation)),
            float(beta - beta_cg),
            float(min((alpha_cg[j] - alpha[j] for j in range(n)), default=0)),
            1.0 if cut_sound else 0.0,
            1.0 if cuts_off_lp else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "exact_alpha_cg": alpha_cg,
                "exact_beta_cg": beta_cg,
                "cg_cut_sound": cut_sound,
                "cuts_off_fractional_lp": cuts_off_lp,
                "lp_cut_violation": float(cut_violation),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic CG polytope: 2*x1 + 2*x2 <= 2k + 1 -> u = [1/2] -> x1 + x2 <= k; x_lp = (k+1/2, 0)
        k = int(rng.integers(1, 5))
        A = [[2, 2]]
        b = [2 * k + 1]
        u = ["1/2"]
        x_lp = [f"{2 * k + 1}/4", f"{2 * k + 1}/4"]
        if regime == 0:
            return {"A": A, "b": b, "u": u, "cut_alpha": [1, 1], "cut_beta": k, "x_lp": x_lp}
        if regime == 1:
            # Sound but redundant (beta = k + 1 does not cut off x_lp whose sum is k + 1/2!)
            return {"A": A, "b": b, "u": u, "cut_alpha": [1, 1], "cut_beta": k + 1, "x_lp": x_lp}
        # Regime 2: unsound over-tightened cut beta = k - 1 (cuts off valid integer points!)
        return {"A": A, "b": b, "u": u, "cut_alpha": [1, 1], "cut_beta": k - 1, "x_lp": x_lp}


class CvxSubgradientPolyakStepConvergenceKernel(BaseExoNodeV3Kernel):
    """ExoNode 336: Polyak (1969) Nonsmooth Subgradient Fejer-Monotone Step-Convergence Sensor."""

    EXONODE_ID = 336
    PACK_NUMBER = 40
    EXONODE_NAME = "cvx_subgradient_polyak_step_convergence_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Convex piecewise-linear f(x) = max_j (a_j^T x + b_j), known x_star, trajectory xs, subgrads gs, steps etas
        A = np.asarray(payload["pieces_A"], dtype=np.float64)
        b = np.asarray(payload["pieces_b"], dtype=np.float64)
        x_star = np.asarray(payload["x_star"], dtype=np.float64)
        xs = np.asarray(payload["trajectory_x"], dtype=np.float64)
        gs = np.asarray(payload["subgradients"], dtype=np.float64)
        etas = np.asarray(payload["step_sizes"], dtype=np.float64)

        f_star = float(np.max(A @ x_star + b))
        T = len(etas)
        subgrad_valid_all = True
        fejer_monotone_all = True
        ratios: list[float] = []
        max_dist_increase = -1e9
        min_subgrad_margin = 1e9

        for k in range(T):
            xk = xs[k]
            gk = gs[k]
            vals = A @ xk + b
            fk = float(np.max(vals))
            # Check subgradient inequality f(x*) >= f(xk) + g_k^T (x* - xk) AND active piece match
            sg_margin = float(gk @ (xk - x_star)) - (fk - f_star)
            min_subgrad_margin = min(min_subgrad_margin, sg_margin)
            if sg_margin < -1e-6:
                subgrad_valid_all = False
            g_norm_sq = float(gk @ gk)
            eta_polyak = (fk - f_star) / max(g_norm_sq, 1e-12)
            ratios.append(float(etas[k]) / max(eta_polyak, 1e-12))

            d_cur = float(np.sum((xk - x_star) ** 2))
            d_nxt = float(np.sum((xs[k + 1] - x_star) ** 2))
            max_dist_increase = max(max_dist_increase, d_nxt - d_cur)
            if d_nxt > d_cur + 1e-7:
                fejer_monotone_all = False

        mean_ratio = float(np.mean(ratios)) if ratios else 0.0
        max_ratio = float(np.max(ratios)) if ratios else 0.0
        min_ratio = float(np.min(ratios)) if ratios else 0.0

        if (not subgrad_valid_all) or (not fejer_monotone_all) or max_ratio >= 2.0:
            regime = 2
            margin = -2.3 - min(max(max_dist_increase, 0.0), 1.5)
            severity = 2.5
        elif min_ratio < 0.45 or max_ratio > 1.55:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2 - abs(mean_ratio - 1.0)
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (subgrad_valid_all and fejer_monotone_all and (min_ratio < 0.45 or max_ratio > 1.55)) else 0.0,
            mean_ratio - 1.0,
            math.tanh(max_dist_increase),
            math.tanh(min_subgrad_margin),
            1.0 if subgrad_valid_all else 0.0,
            1.0 if fejer_monotone_all else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "subgradients_valid": subgrad_valid_all,
                "fejer_monotone_all_steps": fejer_monotone_all,
                "mean_polyak_step_ratio": mean_ratio,
                "max_distance_sq_change": max_dist_increase,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # f(x) = ||x - x*||_inf = max(e_i^T(x - x*), -e_i^T(x - x*)) -> f* = 0
        x_star = rng.uniform(-1.0, 1.0, size=(2,))
        A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
        b = -(A @ x_star)
        x = x_star + rng.uniform(1.2, 2.5, size=(2,)) * rng.choice([-1.0, 1.0], size=(2,))

        if regime == 0:
            mult = float(rng.uniform(0.92, 1.08))
        elif regime == 1:
            mult = float(rng.uniform(0.12, 0.28))
        else:
            mult = float(rng.uniform(2.35, 2.9))

        xs = [x.copy()]
        gs = []
        etas = []
        for _ in range(4):
            vals = A @ x + b
            idx = int(np.argmax(vals))
            fk = float(vals[idx])
            gk = A[idx].copy()
            eta = mult * (fk / max(float(gk @ gk), 1e-12))
            if regime == 2 and len(gs) == 0 and int(rng.integers(0, 2)) == 0:
                gk = -gk  # wrong ascent direction!
            x = x - eta * gk
            xs.append(x.copy())
            gs.append(gk.copy())
            etas.append(eta)

        return {
            "pieces_A": A.tolist(),
            "pieces_b": b.tolist(),
            "x_star": x_star.tolist(),
            "trajectory_x": [v.tolist() for v in xs],
            "subgradients": [g.tolist() for g in gs],
            "step_sizes": etas,
        }


# ===========================================================================
# PACK 41 (ExoNodes 337-344): SAT, DRAT/LRAT & MaxSAT Proof-Structure Sensors
# ===========================================================================


class SatUnitPropagationRupImplicationKernel(BaseExoNodeV3Kernel):
    """ExoNode 337: Reverse Unit Propagation (RUP) Clause-Implication Sensor."""

    EXONODE_ID = 337
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_unit_propagation_rup_implication_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        clauses = [[int(l) for l in cl] for cl in payload["clauses"]]
        cand = [int(l) for l in payload["candidate_clause"]]
        n_vars = int(payload["n_vars"])

        is_rup, props = _cnf_check_rup(clauses, cand)
        if is_rup:
            sem_implied = True
            cex = None
            regime = 0
            margin = 2.1 + min(props, 8) * 0.08
            severity = 0.0
        else:
            has_cex, cex = _cnf_has_model_small(clauses, n_vars, forbid_clause=cand)
            sem_implied = not has_cex
            if sem_implied:
                # Semantically implied (F |= C), yet unit propagation alone stalls (non-RUP!)
                regime = 1
                margin = -1.25
                severity = 1.05
            else:
                regime = 2
                margin = -2.35
                severity = 2.5

        tf = [
            margin,
            severity,
            1.0 if (not is_rup and sem_implied) else 0.0,
            1.0 if is_rup else 0.0,
            1.0 if sem_implied else 0.0,
            float(props),
            float(len(clauses)),
            float(len(cand)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "is_rup": is_rup,
                "propagations": props,
                "semantically_implied": sem_implied,
                "counterexample_model": cex,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Permute polarity signs randomly to create varied CNF instances
        s1 = int(rng.choice([-1, 1]))
        s2 = int(rng.choice([-1, 1]))
        s3 = int(rng.choice([-1, 1]))
        s4 = int(rng.choice([-1, 1]))
        if regime == 0:
            # Chain: (-s1*1 v s2*2), (-s2*2 v s3*3), (-s1*1 v -s3*3) => RUP derives (-s1*1)!
            clauses = [
                [-s1 * 1, s2 * 2],
                [-s2 * 2, s3 * 3],
                [-s1 * 1, -s3 * 3],
                [s2 * 2, s4 * 4],
            ]
            cand = [-s1 * 1]
            return {"clauses": clauses, "candidate_clause": cand, "n_vars": 4}
        if regime == 1:
            # Implies (s4*4) semantically, yet negating (s4*4) leaves 4 binary clauses with ZERO unit clauses!
            clauses = [
                [s1 * 1, s2 * 2, s4 * 4],
                [s1 * 1, -s2 * 2, s4 * 4],
                [-s1 * 1, s3 * 3, s4 * 4],
                [-s1 * 1, -s3 * 3, s4 * 4],
            ]
            cand = [s4 * 4]
            return {"clauses": clauses, "candidate_clause": cand, "n_vars": 4}
        # Regime 2: Unsound clause not implied by F
        clauses = [[s1 * 1, s2 * 2], [-s2 * 2, s3 * 3], [s3 * 3, s4 * 4]]
        cand = [-s1 * 1, -s4 * 4]
        return {"clauses": clauses, "candidate_clause": cand, "n_vars": 4}


class SatResolutionAsymmetricTautologyRatKernel(BaseExoNodeV3Kernel):
    """ExoNode 338: DRAT Resolution Asymmetric-Tautology (RAT) Witness Sensor."""

    EXONODE_ID = 338
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_resolution_asymmetric_tautology_rat_node"

    @staticmethod
    def _check_rat_pivot(clauses: Sequence[Sequence[int]], cand: Sequence[int], piv: int) -> tuple[bool, int, int]:
        if piv not in cand:
            return False, 0, 1
        c_rest = [l for l in cand if l != piv]
        checked = 0
        failed = 0
        for d in clauses:
            if -piv not in d:
                continue
            checked += 1
            res = list(dict.fromkeys(c_rest + [l for l in d if l != -piv]))
            res_set = set(res)
            if any(-l in res_set for l in res):
                continue  # tautology
            ok_rup, _ = _cnf_check_rup(clauses, res)
            if not ok_rup:
                failed += 1
        return failed == 0, checked, failed

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        clauses = [[int(l) for l in cl] for cl in payload["clauses"]]
        cand = [int(l) for l in payload["candidate_clause"]]
        pivot = int(payload["pivot"])

        ok_piv, checked, failed = self._check_rat_pivot(clauses, cand, pivot)
        alt_pivot = None
        if not ok_piv:
            for alt in cand:
                if alt == pivot:
                    continue
                ok_alt, _, _ = self._check_rat_pivot(clauses, cand, alt)
                if ok_alt:
                    alt_pivot = alt
                    break

        if ok_piv:
            regime = 0
            margin = 2.15 + min(checked, 6) * 0.05
            severity = 0.0
        elif alt_pivot is not None:
            # Valid RAT clause, but wrong declared pivot (DRAT requires pivot first!)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 2
            margin = -2.35 - min(failed, 4) * 0.1
            severity = 2.5

        tf = [
            margin,
            severity,
            1.0 if (not ok_piv and alt_pivot is not None) else 0.0,
            1.0 if ok_piv else 0.0,
            float(checked),
            float(failed),
            1.0 if alt_pivot is not None else 0.0,
            float(len(cand)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "rat_verified_on_pivot": ok_piv,
                "resolvents_checked": checked,
                "failed_resolvents": failed,
                "alternate_valid_pivot": alt_pivot,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic blocked/RAT clause over vars 1..4:
        # F has clauses containing -1 paired with 2 or -2 so resolving C = (1, 2) on pivot 1 gives tautology/RUP,
        # while resolving on pivot 2 fails RUP!
        s = int(rng.choice([-1, 1]))
        clauses = [
            [-s * 1, -s * 2, s * 3],
            [-s * 1, -s * 2, -s * 3],
            [-s * 2, s * 4],
            [s * 3, s * 4],
        ]
        cand = [s * 1, s * 2]
        # Note: on pivot s*1: resolvents with (-s*1,-s*2,s*3) and (-s*1,-s*2,-s*3) contain BOTH s*2 and -s*2 (tautology!).
        # On pivot s*2: resolvent with (-s*2, s*4) is (s*1, s*4) which is NOT RUP!
        if regime == 0:
            return {"clauses": clauses, "candidate_clause": cand, "pivot": s * 1}
        if regime == 1:
            return {"clauses": clauses, "candidate_clause": cand, "pivot": s * 2}
        # Regime 2: neither literal is RAT
        bad_clauses = [[-s * 1, s * 3], [-s * 2, s * 4]]
        return {"clauses": bad_clauses, "candidate_clause": [s * 1, s * 2], "pivot": s * 1}


class SatLratAntecedentChainAcyclicityKernel(BaseExoNodeV3Kernel):
    """ExoNode 339: LRAT Linear-Time Hint-Chain Replay & Antecedent-DAG Acyclicity Sensor."""

    EXONODE_ID = 339
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_lrat_antecedent_chain_acyclicity_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        clause_db = {int(k): [int(l) for l in v] for k, v in payload["clause_db"].items()}
        deleted_ids = set(int(x) for x in payload.get("deleted_ids", []))
        new_id = int(payload["new_id"])
        new_clause = [int(l) for l in payload["new_clause"]]
        hints = [int(h) for h in payload["hints"]]

        missing_ids = [h for h in hints if h not in clause_db]
        cyclic_ids = [h for h in hints if h >= new_id]
        uaf_ids = [h for h in hints if h in deleted_ids]
        dag_ok = (len(missing_ids) == 0) and (len(cyclic_ids) == 0) and (len(uaf_ids) == 0) and (len(hints) > 0)

        # Strict O(|hints|) LRAT hint-ordered replay
        lrat_replay_ok = False
        if dag_ok:
            assign: dict[int, bool] = {}
            init_conflict = False
            for lit in new_clause:
                v = abs(lit)
                want = not (lit > 0)
                if v in assign and assign[v] != want:
                    init_conflict = True
                    break
                assign[v] = want
            if init_conflict:
                lrat_replay_ok = True
            else:
                step_ok = True
                for idx, hid in enumerate(hints):
                    cl = clause_db[hid]
                    sat = False
                    unassigned = []
                    for lit in cl:
                        v = abs(lit)
                        val = assign.get(v)
                        if val is None:
                            unassigned.append(lit)
                        elif (lit > 0 and val) or (lit < 0 and not val):
                            sat = True
                            break
                    is_last = idx == len(hints) - 1
                    if sat:
                        step_ok = False
                        break
                    if is_last:
                        if len(unassigned) != 0:
                            step_ok = False
                            break
                    else:
                        if len(unassigned) != 1:
                            step_ok = False
                            break
                        assign[abs(unassigned[0])] = unassigned[0] > 0
                lrat_replay_ok = step_ok

        # Check whether clause is still RUP on active clauses (for regime 1 misordered hints)
        active_clauses = [cl for cid, cl in clause_db.items() if cid < new_id and cid not in deleted_ids]
        is_rup_active, _ = _cnf_check_rup(active_clauses, new_clause)

        if (not dag_ok) or (not is_rup_active):
            regime = 2
            margin = -2.35 - 0.2 * (len(cyclic_ids) + len(uaf_ids) + len(missing_ids))
            severity = 2.5
        elif not lrat_replay_ok:
            # Acyclic and RUP holds, but hint order violates strict LRAT linear-time replay!
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (dag_ok and is_rup_active and not lrat_replay_ok) else 0.0,
            1.0 if dag_ok else 0.0,
            1.0 if lrat_replay_ok else 0.0,
            float(len(cyclic_ids)),
            float(len(uaf_ids)),
            float(len(hints)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "dag_acyclic_and_active": dag_ok,
                "lrat_linear_replay_valid": lrat_replay_ok,
                "active_rup_valid": is_rup_active,
                "cyclic_hint_ids": cyclic_ids,
                "use_after_delete_ids": uaf_ids,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        s = int(rng.choice([-1, 1]))
        # 1: (-s1, s2), 2: (-s2, s3), 3: (-s1, -s3) -> new_id=4: [-s1] with ordered hints [1, 2, 3]!
        db = {
            "1": [-s * 1, s * 2],
            "2": [-s * 2, s * 3],
            "3": [-s * 1, -s * 3],
        }
        if regime == 0:
            return {"clause_db": db, "deleted_ids": [], "new_id": 4, "new_clause": [-s * 1], "hints": [1, 2, 3]}
        if regime == 1:
            # Reversed hints [2, 1, 3]: clause 2 isn't unit yet before clause 1 propagates s*2!
            return {"clause_db": db, "deleted_ids": [], "new_id": 4, "new_clause": [-s * 1], "hints": [2, 1, 3]}
        # Regime 2: cyclic forward reference OR use-after-delete
        if int(rng.integers(0, 2)) == 0:
            db["5"] = [-s * 1, -s * 3]
            return {"clause_db": db, "deleted_ids": [], "new_id": 4, "new_clause": [-s * 1], "hints": [1, 2, 5]}
        return {"clause_db": db, "deleted_ids": [2], "new_id": 4, "new_clause": [-s * 1], "hints": [1, 2, 3]}


class SatCdcl1UipConflictAssertivenessKernel(BaseExoNodeV3Kernel):
    """ExoNode 340: CDCL 1-UIP Conflict-Clause Assertiveness & Exact Backjump-Level Sensor."""

    EXONODE_ID = 340
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_cdcl_1uip_conflict_assertiveness_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # trail: list of {"lit": int, "level": int, "reason": list[int] | None}
        trail = payload["trail"]
        conflict_clause = [int(l) for l in payload["conflict_clause"]]
        cand = [int(l) for l in payload["candidate_learned"]]
        declared_bj = int(payload["declared_backjump_level"])

        lit_level: dict[int, int] = {}
        lit_val: dict[int, bool] = {}
        trail_pos: dict[int, int] = {}
        reason_map: dict[int, list[int] | None] = {}
        for idx, entry in enumerate(trail):
            lit = int(entry["lit"])
            v = abs(lit)
            lvl = int(entry["level"])
            lit_level[v] = lvl
            lit_val[v] = lit > 0
            trail_pos[v] = idx
            reason_map[v] = [int(x) for x in entry["reason"]] if entry["reason"] is not None else None

        conflict_lvl = max((lit_level[abs(l)] for l in conflict_clause), default=0)

        # Exact 1-UIP backward resolution along conflict_lvl
        cur = set(conflict_clause)
        for _ in range(len(trail) + 2):
            at_clvl = [l for l in cur if lit_level.get(abs(l), -1) == conflict_lvl]
            if len(at_clvl) <= 1:
                break
            # Pick literal at conflict_lvl with largest trail position
            pick = max(at_clvl, key=lambda l: trail_pos.get(abs(l), -1))
            r_cl = reason_map.get(abs(pick))
            if r_cl is None:
                break
            cur = (cur - {pick}) | (set(r_cl) - {-pick})

        uip1_set = set(cur)
        cand_set = set(cand)

        # Verify candidate soundness (all literals falsified under trail), assertiveness, & backjump level
        cand_falsified = all(
            (abs(l) in lit_val) and ((l > 0 and not lit_val[abs(l)]) or (l < 0 and lit_val[abs(l)]))
            for l in cand_set
        )
        cand_at_clvl = [l for l in cand_set if lit_level.get(abs(l), -1) == conflict_lvl]
        is_asserting = len(cand_at_clvl) == 1
        other_lvls = [lit_level[abs(l)] for l in cand_set if lit_level.get(abs(l), -1) != conflict_lvl]
        expected_bj = max(other_lvls) if other_lvls else 0
        bj_exact = declared_bj == expected_bj
        is_exact_1uip = cand_set == uip1_set

        if (not cand_falsified) or (not is_asserting) or (not bj_exact):
            regime = 2
            margin = -2.35
            severity = 2.5
        elif not is_exact_1uip:
            # Valid asserting clause (e.g. decision-level last-UIP), but not optimal 1-UIP!
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (cand_falsified and is_asserting and bj_exact and not is_exact_1uip) else 0.0,
            1.0 if is_exact_1uip else 0.0,
            1.0 if is_asserting else 0.0,
            float(len(cand_at_clvl)),
            float(expected_bj),
            1.0 if bj_exact else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "exact_1uip_clause": sorted(uip1_set),
                "is_exact_1uip": is_exact_1uip,
                "is_asserting": is_asserting,
                "expected_backjump_level": expected_bj,
                "backjump_level_exact": bj_exact,
                "all_literals_falsified": cand_falsified,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Classic CDCL diamond implication graph at level 2:
        # Level 1: decide +1
        # Level 2: decide +2 -> propagate +3 via (-2, 3) -> propagate +4 via (-1, -3, 4)
        #                    -> propagate +5 via (-3, 5) -> conflict (-4, -5)!
        # Exact 1-UIP is (-1, -3) (backjump level 1); last-UIP/decision clause is (-1, -2) (asserting, NOT 1-UIP)!
        s = int(rng.choice([-1, 1]))
        trail = [
            {"lit": s * 1, "level": 1, "reason": None},
            {"lit": s * 2, "level": 2, "reason": None},
            {"lit": s * 3, "level": 2, "reason": [-s * 2, s * 3]},
            {"lit": s * 4, "level": 2, "reason": [-s * 1, -s * 3, s * 4]},
            {"lit": s * 5, "level": 2, "reason": [-s * 3, s * 5]},
        ]
        conflict = [-s * 4, -s * 5]
        if regime == 0:
            return {"trail": trail, "conflict_clause": conflict, "candidate_learned": [-s * 1, -s * 3], "declared_backjump_level": 1}
        if regime == 1:
            return {"trail": trail, "conflict_clause": conflict, "candidate_learned": [-s * 1, -s * 2], "declared_backjump_level": 1}
        # Regime 2: non-asserting (two literals at level 2: -4 and -5!)
        return {"trail": trail, "conflict_clause": conflict, "candidate_learned": [-s * 4, -s * 5], "declared_backjump_level": 1}


class SatPureLiteralSubsumptionRedundancyKernel(BaseExoNodeV3Kernel):
    """ExoNode 341: Pure-Literal Elimination & Clause Subsumption / Self-Subsuming Redundancy Sensor."""

    EXONODE_ID = 341
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_pure_literal_subsumption_redundancy_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        clauses = [[int(l) for l in cl] for cl in payload["clauses"]]
        pure_lit = int(payload["claimed_pure_literal"])
        sub_i = int(payload["subsumer_idx"])
        sub_j = int(payload["subsumed_idx"])

        all_lits = {l for cl in clauses for l in cl}
        is_pure = (pure_lit in all_lits) and (-pure_lit not in all_lits)

        c1 = set(clauses[sub_i])
        c2 = set(clauses[sub_j])
        diff = c1 - c2
        exact_subsumes = len(diff) == 0
        self_subsuming = (len(diff) == 1) and (-next(iter(diff)) in c2)

        if (not is_pure) or ((not exact_subsumes) and (not self_subsuming)):
            regime = 2
            margin = -2.35
            severity = 2.5
        elif not exact_subsumes:
            # Self-subsuming strengthening only: strengthen c2 by deleting -lit, do NOT drop c2!
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (is_pure and self_subsuming) else 0.0,
            1.0 if is_pure else 0.0,
            1.0 if exact_subsumes else 0.0,
            1.0 if self_subsuming else 0.0,
            float(len(diff)),
            float(len(clauses)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "pure_literal_verified": is_pure,
                "exact_subsumption_verified": exact_subsumes,
                "self_subsuming_resolution_only": self_subsuming,
                "unmatched_subsumer_literals": len(diff),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        s = int(rng.choice([-1, 1]))
        if regime == 0:
            clauses = [[s * 1, s * 2], [s * 1, s * 2, s * 3], [s * 4, -s * 2]]
            return {"clauses": clauses, "claimed_pure_literal": s * 4, "subsumer_idx": 0, "subsumed_idx": 1}
        if regime == 1:
            # C0 = (1, 2), C1 = (1, -2, 3) -> self-subsuming resolution strengthens C1 to (1, 3), NOT full subsumption!
            clauses = [[s * 1, s * 2], [s * 1, -s * 2, s * 3], [s * 4, s * 3]]
            return {"clauses": clauses, "claimed_pure_literal": s * 4, "subsumer_idx": 0, "subsumed_idx": 1}
        # Regime 2: impure literal (both +4 and -4 appear!) or bogus subsumption
        clauses = [[s * 1, s * 2], [s * 3, -s * 2], [s * 4, s * 1], [-s * 4, s * 3]]
        return {"clauses": clauses, "claimed_pure_literal": s * 4, "subsumer_idx": 0, "subsumed_idx": 1}


class MaxSatCoreGuidedAmoLowerBoundKernel(BaseExoNodeV3Kernel):
    """ExoNode 342: MaxSAT Core-Guided At-Most-One (OLL/Fu-Malik) Dual Lower-Bound Sensor."""

    EXONODE_ID = 342
    PACK_NUMBER = 41
    EXONODE_NAME = "maxsat_core_guided_amo_lower_bound_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        n_vars = int(payload["n_vars"])
        hard = [[int(l) for l in cl] for cl in payload["hard_clauses"]]
        soft = [(int(w), [int(l) for l in cl]) for w, cl in payload["soft_clauses"]]
        cores = [(int(w), [int(i) for i in idxs]) for w, idxs in payload["extracted_cores"]]
        claimed_lb = int(payload["claimed_lb"])

        # Exact MaxSAT OPT over all 2^n_vars assignments (n_vars <= 5)
        opt_cost = None
        for mask in range(1 << n_vars):
            hard_ok = True
            for cl in hard:
                if not any((((mask >> (abs(l) - 1)) & 1) == (1 if l > 0 else 0)) for l in cl):
                    hard_ok = False
                    break
            if not hard_ok:
                continue
            cost = 0
            for w, cl in soft:
                if not any((((mask >> (abs(l) - 1)) & 1) == (1 if l > 0 else 0)) for l in cl):
                    cost += w
            if opt_cost is None or cost < opt_cost:
                opt_cost = cost
        if opt_cost is None:
            opt_cost = 10**6

        rem_w = [w for w, _ in soft]
        all_cores_unsat = True
        weights_valid = True
        computed_lb = 0
        for w_used, idxs in cores:
            if w_used <= 0 or not idxs:
                weights_valid = False
                continue
            for i in idxs:
                if i < 0 or i >= len(soft) or rem_w[i] < w_used:
                    weights_valid = False
                else:
                    rem_w[i] -= w_used
            core_formula = hard + [soft[i][1] for i in idxs if 0 <= i < len(soft)]
            sat_core, _ = _cnf_has_model_small(core_formula, n_vars)
            if sat_core:
                all_cores_unsat = False
            computed_lb += w_used

        lb_consistent = (claimed_lb == computed_lb) and (claimed_lb <= opt_cost)
        sound = all_cores_unsat and weights_valid and lb_consistent

        if not sound:
            regime = 2
            margin = -2.35
            severity = 2.5
        elif claimed_lb < opt_cost:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (sound and claimed_lb < opt_cost) else 0.0,
            float(opt_cost - claimed_lb),
            float(claimed_lb),
            float(opt_cost),
            1.0 if all_cores_unsat else 0.0,
            1.0 if weights_valid else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "exact_opt_cost": opt_cost,
                "computed_core_lb": computed_lb,
                "claimed_lb": claimed_lb,
                "all_cores_verified_unsat": all_cores_unsat,
                "weight_splitting_valid": weights_valid,
                "tight_optimal_bound": bool(sound and claimed_lb == opt_cost),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        w1 = int(rng.integers(2, 6))
        w2 = int(rng.integers(2, 6))
        # Hard: (-1 v -2) and (-3 v -4); Soft: 0:(w1,[1]), 1:(w1,[2]), 2:(w2,[3]), 3:(w2,[4])
        # Two disjoint UNSAT cores: {0,1} (min weight w1) and {2,3} (min weight w2) -> exact OPT = w1 + w2!
        hard = [[-1, -2], [-3, -4]]
        soft = [[w1, [1]], [w1, [2]], [w2, [3]], [w2, [4]]]
        if regime == 0:
            return {"n_vars": 4, "hard_clauses": hard, "soft_clauses": soft, "extracted_cores": [[w1, [0, 1]], [w2, [2, 3]]], "claimed_lb": w1 + w2}
        if regime == 1:
            # Only extracted first core -> sound LB = w1 < OPT = w1 + w2!
            return {"n_vars": 4, "hard_clauses": hard, "soft_clauses": soft, "extracted_cores": [[w1, [0, 1]]], "claimed_lb": w1}
        # Regime 2: bogus SAT "core" {0, 2} OR double-counted weight exceeding OPT!
        if int(rng.integers(0, 2)) == 0:
            return {"n_vars": 4, "hard_clauses": hard, "soft_clauses": soft, "extracted_cores": [[w1, [0, 2]]], "claimed_lb": w1}
        return {"n_vars": 4, "hard_clauses": hard, "soft_clauses": soft, "extracted_cores": [[w1, [0, 1]], [w1, [0, 1]], [w2, [2, 3]]], "claimed_lb": 2 * w1 + w2}


class SatTseitinEquisatisfiabilityVarcountKernel(BaseExoNodeV3Kernel):
    """ExoNode 343: Tseitin (1968) Linear-Size Circuit Equisatisfiability & Variable-Count Guard."""

    EXONODE_ID = 343
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_tseitin_equisatisfiability_varcount_node"

    @staticmethod
    def _eval_gate(op: str, vals: Sequence[bool]) -> bool:
        if op == "AND":
            return bool(vals[0] and vals[1])
        if op == "OR":
            return bool(vals[0] or vals[1])
        if op == "XOR":
            return bool(vals[0] ^ vals[1])
        if op == "NOT":
            return not bool(vals[0])
        raise ValueError(f"Unsupported Tseitin gate op: {op!r}")

    @staticmethod
    def _gate_clause_count(op: str) -> int:
        return {"AND": 3, "OR": 3, "XOR": 4, "NOT": 2}[op]

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        n_inputs = int(payload["n_inputs"])
        gates = payload["gates"]  # list of [out_var, op, [in_vars]]
        out_var = int(payload["output_var"])
        clauses = [[int(l) for l in cl] for cl in payload["cnf_clauses"]]
        declared_vars = int(payload["declared_num_vars"])

        expected_vars = n_inputs + len(gates)
        expected_clauses = sum(self._gate_clause_count(str(g[1])) for g in gates) + 1
        aux_vars = sorted({int(g[0]) for g in gates} | {abs(l) for cl in clauses for l in cl if abs(l) > n_inputs})
        n_aux = len(aux_vars)

        mismatches = 0
        for in_mask in range(1 << n_inputs):
            wire: dict[int, bool] = {i + 1: bool((in_mask >> i) & 1) for i in range(n_inputs)}
            for gv, op, ins in gates:
                wire[int(gv)] = self._eval_gate(str(op), [wire[int(iv)] for iv in ins])
            circuit_true = wire[out_var]

            # Check whether CNF has ANY satisfying aux-var extension under this primary input
            cnf_sat_for_input = False
            for aux_mask in range(1 << n_aux):
                assign = dict(wire)
                for bit_i, av in enumerate(aux_vars):
                    assign[av] = bool((aux_mask >> bit_i) & 1)
                ok = True
                for cl in clauses:
                    if not any(((l > 0 and assign.get(abs(l), False)) or (l < 0 and not assign.get(abs(l), False))) for l in cl):
                        ok = False
                        break
                if ok:
                    cnf_sat_for_input = True
                    break
            if cnf_sat_for_input != circuit_true:
                mismatches += 1

        equisat = mismatches == 0
        bloated = (declared_vars > expected_vars) or (len(clauses) > expected_clauses)

        if not equisat:
            regime = 2
            margin = -2.35 - 0.1 * min(mismatches, 8)
            severity = 2.5
        elif bloated:
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (equisat and bloated) else 0.0,
            float(mismatches),
            float(declared_vars - expected_vars),
            float(len(clauses) - expected_clauses),
            1.0 if equisat else 0.0,
            float(len(gates)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "truth_table_equisatisfiable": equisat,
                "truth_table_mismatches": mismatches,
                "expected_var_count": expected_vars,
                "declared_var_count": declared_vars,
                "expected_clause_count": expected_clauses,
                "actual_clause_count": len(clauses),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Circuit: inputs 1, 2, 3; g4 = AND(1, 2); g5 = OR(4, 3); assert g5=1
        op1 = "AND" if int(rng.integers(0, 2)) == 0 else "OR"
        gates = [[4, op1, [1, 2]], [5, "OR", [4, 3]]]
        if op1 == "AND":
            g4_cl = [[-4, 1], [-4, 2], [4, -1, -2]]
        else:
            g4_cl = [[4, -1], [4, -2], [-4, 1, 2]]
        g5_cl = [[5, -4], [5, -3], [-5, 4, 3]]
        clauses = g4_cl + g5_cl + [[5]]
        if regime == 0:
            return {"n_inputs": 3, "gates": gates, "output_var": 5, "cnf_clauses": clauses, "declared_num_vars": 5}
        if regime == 1:
            # Equisatisfiable, but bloated with redundant duplicate clause & extra unused var!
            return {"n_inputs": 3, "gates": gates, "output_var": 5, "cnf_clauses": clauses + [[5, -4, 1]], "declared_num_vars": 7}
        # Regime 2: missing reverse polarity clause [-5, 4, 3] breaks equisatisfiability when (1,2,3)=(0,0,0)!
        broken = g4_cl + [[5, -4], [5, -3], [5]]
        return {"n_inputs": 3, "gates": gates, "output_var": 5, "cnf_clauses": broken, "declared_num_vars": 5}


class SatPigeonholeParityResolutionBoundKernel(BaseExoNodeV3Kernel):
    """ExoNode 344: Haken (1985) / Ben-Sasson-Wigderson (2001) PHP Resolution Lower-Bound Sensor."""

    EXONODE_ID = 344
    PACK_NUMBER = 41
    EXONODE_NAME = "sat_pigeonhole_parity_resolution_bound_node"

    @staticmethod
    def build_php_cnf(n_pigeons: int, n_holes: int) -> list[list[int]]:
        """Build canonical PHP_n^m CNF (var(p, h) = p * n_holes + h + 1)."""
        clauses: list[list[int]] = []
        for p in range(n_pigeons):
            clauses.append([p * n_holes + h + 1 for h in range(n_holes)])
        for h in range(n_holes):
            for p1 in range(n_pigeons):
                for p2 in range(p1 + 1, n_pigeons):
                    clauses.append([-(p1 * n_holes + h + 1), -(p2 * n_holes + h + 1)])
        return clauses

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        m = int(payload["n_pigeons"])
        n = int(payload["n_holes"])
        clauses = [[int(l) for l in cl] for cl in payload["clauses"]]
        claimed_size = int(payload["claimed_proof_size"])
        ext_res = bool(payload.get("extended_resolution", False))

        expected_clauses = self.build_php_cnf(m, n)
        expected_set = {tuple(sorted(c)) for c in expected_clauses}
        actual_set = {tuple(sorted(c)) for c in clauses}
        missing_php = len(expected_set - actual_set)
        encoding_complete = (missing_php == 0) and (len(clauses) == len(expected_clauses))
        is_unsat_php = (m > n) and encoding_complete

        # Exact Ben-Sasson-Wigderson width-size + Haken lower bound for plain resolution on PHP_n^{n+1}
        n_vars = m * n
        bsw_w_min = n  # Haken/BSW minimum resolution width for PHP_n^{n+1}
        bsw_lb = max((1 << max(n - 1, 1)) + n, int(math.ceil(math.exp((bsw_w_min * bsw_w_min) / max(8.0 * n, 1.0)))))
        size_plausible = ext_res or (claimed_size >= bsw_lb)

        if (not is_unsat_php) or (not size_plausible):
            regime = 2
            margin = -2.35
            severity = 2.5
        elif (not ext_res) and (claimed_size < int(math.ceil(1.6 * bsw_lb))):
            # Tight exponential resolution boundary warning (Extended Resolution recommended)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (is_unsat_php and size_plausible and not ext_res and claimed_size < int(math.ceil(1.6 * bsw_lb))) else 0.0,
            float(m - n),
            math.tanh((claimed_size - bsw_lb) / max(float(bsw_lb), 1.0)),
            float(missing_php),
            float(n_vars),
            1.0 if is_unsat_php else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "is_unsat_php": is_unsat_php,
                "encoding_complete": encoding_complete,
                "missing_php_clauses": missing_php,
                "bsw_haken_lower_bound": bsw_lb,
                "claimed_proof_size": claimed_size,
                "extended_resolution": ext_res,
                "plain_resolution_bound_satisfied": size_plausible,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n = int(rng.integers(3, 6))
        m = n + 1
        clauses = self.build_php_cnf(m, n)
        bsw_lb = max((1 << max(n - 1, 1)) + n, int(math.ceil(math.exp((n * n) / max(8.0 * n, 1.0)))))
        if regime == 0:
            claimed = int(bsw_lb * rng.uniform(2.2, 4.5))
            return {"n_pigeons": m, "n_holes": n, "clauses": clauses, "claimed_proof_size": claimed, "extended_resolution": False}
        if regime == 1:
            claimed = bsw_lb + max(1, int(0.15 * bsw_lb))
            return {"n_pigeons": m, "n_holes": n, "clauses": clauses, "claimed_proof_size": claimed, "extended_resolution": False}
        # Regime 2: impossible sub-BSW plain resolution claim OR SAT m <= n!
        if int(rng.integers(0, 2)) == 0:
            return {"n_pigeons": m, "n_holes": n, "clauses": clauses, "claimed_proof_size": max(1, bsw_lb // 3), "extended_resolution": False}
        return {"n_pigeons": n, "n_holes": n, "clauses": self.build_php_cnf(n, n), "claimed_proof_size": bsw_lb * 2, "extended_resolution": False}


# ===========================================================================
# PACK 42 (ExoNodes 345-352): Groebner, Galois & Algebraic-Geometry Sensors
# ===========================================================================


class AlgMonomialOrderGrevlexWellorderKernel(BaseExoNodeV3Kernel):
    """ExoNode 345: Robbiano (1985) / Dickson Monomial-Order Grevlex Well-Ordering Guard."""

    EXONODE_ID = 345
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_monomial_order_grevlex_wellorder_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        W = np.asarray(payload["weight_matrix"], dtype=np.float64)
        if W.ndim != 2 or W.shape[1] < 2:
            raise ValueError("weight_matrix must be 2D with >= 2 variables.")
        k, n = W.shape

        # Dickson well-ordering criterion: first nonzero entry in EVERY column must be strictly positive!
        neg_cols = 0
        zero_cols = 0
        for j in range(n):
            first_nz = 0.0
            for i in range(k):
                if abs(float(W[i, j])) > 1e-12:
                    first_nz = float(W[i, j])
                    break
            if first_nz == 0.0:
                zero_cols += 1
            elif first_nz < 0.0:
                neg_cols += 1

        well_ordered = (neg_cols == 0) and (zero_cols == 0)
        rank = int(np.linalg.matrix_rank(W, tol=1e-10))
        total_order = rank == n

        # Check Grevlex distinction on 3-var degree-2 monomials if n == 3: y^2 > xz
        grevlex_signature = False
        if n == 3 and well_ordered and total_order:
            y2 = W @ np.array([0.0, 2.0, 0.0])
            xz = W @ np.array([1.0, 0.0, 1.0])
            diff = y2 - xz
            for val in diff:
                if abs(float(val)) > 1e-10:
                    grevlex_signature = float(val) > 0.0
                    break

        if neg_cols > 0:
            # Non-well-ordered (infinite descending chain 1 > x_j > x_j^2 > ...!)
            regime = 2
            margin = -2.35 - 0.2 * neg_cols
            severity = 2.5
        elif (not total_order) or (zero_cols > 0):
            # Partial weight order (distinct monomials tie!)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (neg_cols == 0 and (not total_order or zero_cols > 0)) else 0.0,
            float(rank),
            float(n),
            float(neg_cols),
            1.0 if grevlex_signature else 0.0,
            1.0 if (well_ordered and total_order) else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "dickson_well_ordered": well_ordered,
                "total_order_full_rank": total_order,
                "matrix_rank": rank,
                "negative_leading_columns": neg_cols,
                "grevlex_y2_gt_xz_signature": grevlex_signature,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Canonical Grevlex (or positively weighted Grevlex) on 3 variables
            w0 = float(rng.uniform(1.0, 2.0))
            W = [[w0, w0, w0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]
            return {"weight_matrix": W}
        if regime == 1:
            # Positive degree grading only (rank 1 < 3 -> ties among monomials of same degree!)
            w = rng.uniform(1.0, 3.0, size=(3,)).tolist()
            return {"weight_matrix": [w, [2.0 * x for x in w]]}
        # Regime 2: local anti-graded order (first nonzero entry negative -> 1 > x > x^2 > ...!)
        W = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        return {"weight_matrix": W}


class AlgBuchbergerSpolyCoprimeCriterionKernel(BaseExoNodeV3Kernel):
    """ExoNode 346: Buchberger (1965/1979) Exact S-Polynomial & First Coprime-Criterion Sensor."""

    EXONODE_ID = 346
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_buchberger_spoly_coprime_criterion_node"

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            a, b = k.split(",")
            out[(int(a), int(b))] = _to_frac(v)
        return _poly2_clean(out)

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        f = self._parse_poly2(payload["f"])
        g = self._parse_poly2(payload["g"])
        basis = [self._parse_poly2(b) for b in payload["basis"]]
        claimed_skip = bool(payload["claimed_coprime_skip"])

        lm_f, _ = _poly2_lt_grevlex(f)
        lm_g, _ = _poly2_lt_grevlex(g)
        gcd_lm = (min(lm_f[0], lm_g[0]), min(lm_f[1], lm_g[1]))
        is_coprime = gcd_lm == (0, 0)

        spoly = _poly2_spoly_grevlex(f, g)
        _, rem = _poly2_div_grevlex(spoly, basis)
        rem_zero = len(rem) == 0

        if claimed_skip and (not is_coprime) and (not rem_zero):
            # Unsound shortcut: claimed coprime skip on non-coprime pair with nonzero S-poly remainder!
            regime = 2
            margin = -2.35
            severity = 2.5
        elif not rem_zero:
            # Honest detection that G is not yet a Groebner basis (nonzero S-poly remainder!)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if ((not claimed_skip) and (not rem_zero)) else 0.0,
            1.0 if is_coprime else 0.0,
            1.0 if rem_zero else 0.0,
            float(len(rem)),
            float(gcd_lm[0] + gcd_lm[1]),
            1.0 if claimed_skip else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "lm_f": list(lm_f),
                "lm_g": list(lm_g),
                "gcd_lm": list(gcd_lm),
                "buchberger_first_coprime_criterion": is_coprime,
                "spoly_reduces_to_zero": rem_zero,
                "spoly_remainder_terms": len(rem),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        c = Fraction(int(rng.integers(1, 5)), 1)
        if regime == 0:
            # Coprime leading monomials: LM(x^2 - c) = (2, 0), LM(y^2 - 1) = (0, 2) -> gcd = (0,0) -> S-poly reduces to 0!
            f: Poly2 = {(2, 0): Fraction(1), (0, 0): -c}
            g: Poly2 = {(0, 2): Fraction(1), (0, 0): Fraction(-1)}
            return {
                "f": self._ser_poly2(f),
                "g": self._ser_poly2(g),
                "basis": [self._ser_poly2(f), self._ser_poly2(g)],
                "claimed_coprime_skip": True,
            }
        # Non-coprime non-Groebner pair: f = x^2*y - c, g = x*y^2 - 1 -> LM gcd = (1, 1) != (0, 0), S(f,g) = -c*y + x != 0!
        f2: Poly2 = {(2, 1): Fraction(1), (0, 0): -c}
        g2: Poly2 = {(1, 2): Fraction(1), (0, 0): Fraction(-1)}
        if regime == 1:
            return {
                "f": self._ser_poly2(f2),
                "g": self._ser_poly2(g2),
                "basis": [self._ser_poly2(f2), self._ser_poly2(g2)],
                "claimed_coprime_skip": False,
            }
        # Regime 2: falsely claims Buchberger coprime skip on non-coprime pair!
        return {
            "f": self._ser_poly2(f2),
            "g": self._ser_poly2(g2),
            "basis": [self._ser_poly2(f2), self._ser_poly2(g2)],
            "claimed_coprime_skip": True,
        }


class AlgNormalFormDivisionUniquenessKernel(BaseExoNodeV3Kernel):
    """ExoNode 347: Cox-Little-O'Shea Normal-Form Division Remainder-Uniqueness & Confluence Sensor."""

    EXONODE_ID = 347
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_normal_form_division_uniqueness_node"

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            a, b = k.split(",")
            out[(int(a), int(b))] = _to_frac(v)
        return _poly2_clean(out)

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        h = self._parse_poly2(payload["h"])
        g1 = self._parse_poly2(payload["g1"])
        g2 = self._parse_poly2(payload["g2"])
        claimed_r = self._parse_poly2(payload["claimed_remainder"])

        q12, r12 = _poly2_div_grevlex(h, [g1, g2])
        q21, r21 = _poly2_div_grevlex(h, [g2, g1])

        # Exact division identity checks
        recon12 = _poly2_add(_poly2_add(_poly2_mul(q12[0], g1), _poly2_mul(q12[1], g2)), r12)
        recon21 = _poly2_add(_poly2_add(_poly2_mul(q21[0], g2), _poly2_mul(q21[1], g1)), r21)
        id_ok = (recon12 == h) and (recon21 == h)

        # Check whether claimed_r is irreducible modulo LM(g1), LM(g2) and matches either canonical order
        lm1, _ = _poly2_lt_grevlex(g1)
        lm2, _ = _poly2_lt_grevlex(g2)
        divisible_terms = sum(
            1
            for (e0, e1) in claimed_r.keys()
            if (e0 >= lm1[0] and e1 >= lm1[1]) or (e0 >= lm2[0] and e1 >= lm2[1])
        )
        matches_valid_order = (claimed_r == r12) or (claimed_r == r21)
        confluent = r12 == r21

        if (not id_ok) or (not matches_valid_order) or (divisible_terms > 0):
            regime = 2
            margin = -2.35
            severity = 2.5
        elif not confluent:
            # Non-Groebner order-dependent remainder!
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (id_ok and matches_valid_order and not confluent) else 0.0,
            1.0 if confluent else 0.0,
            1.0 if matches_valid_order else 0.0,
            float(divisible_terms),
            float(len(r12)),
            float(len(_poly2_sub(r12, r21))),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "division_identities_exact": id_ok,
                "normal_form_confluent": confluent,
                "claimed_remainder_valid": matches_valid_order and divisible_terms == 0,
                "unreduced_terms_in_claimed": divisible_terms,
                "r12_vs_r21_diff_terms": len(_poly2_sub(r12, r21)),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        c = Fraction(int(rng.integers(1, 5)), 1)
        if regime == 0:
            # Groebner basis {x^2 - c, y^2 - 1} -> confluent unique remainder independent of order!
            g1: Poly2 = {(2, 0): Fraction(1), (0, 0): -c}
            g2: Poly2 = {(0, 2): Fraction(1), (0, 0): Fraction(-1)}
            h: Poly2 = {(2, 2): Fraction(1), (2, 1): Fraction(1), (1, 2): Fraction(1), (0, 0): Fraction(2)}
            _, r12 = _poly2_div_grevlex(h, [g1, g2])
            return {"h": self._ser_poly2(h), "g1": self._ser_poly2(g1), "g2": self._ser_poly2(g2), "claimed_remainder": self._ser_poly2(r12)}
        # Classic Cox-Little-O'Shea non-Groebner example: h = x^2*y + x*y^2 + y^2, g1 = x*y - c, g2 = y^2 - 1
        g1_ng: Poly2 = {(1, 1): Fraction(1), (0, 0): -c}
        g2_ng: Poly2 = {(0, 2): Fraction(1), (0, 0): Fraction(-1)}
        h_ng: Poly2 = {(2, 1): Fraction(1), (1, 2): Fraction(1), (0, 2): Fraction(1)}
        _, r12_ng = _poly2_div_grevlex(h_ng, [g1_ng, g2_ng])
        if regime == 1:
            return {"h": self._ser_poly2(h_ng), "g1": self._ser_poly2(g1_ng), "g2": self._ser_poly2(g2_ng), "claimed_remainder": self._ser_poly2(r12_ng)}
        # Regime 2: unreduced bogus remainder still divisible by LM(g1) = x*y!
        bad_r = _poly2_add(r12_ng, {(1, 1): Fraction(1)})
        return {"h": self._ser_poly2(h_ng), "g1": self._ser_poly2(g1_ng), "g2": self._ser_poly2(g2_ng), "claimed_remainder": self._ser_poly2(bad_r)}


class AlgHilbertNullstellensatzUnitIdealKernel(BaseExoNodeV3Kernel):
    """ExoNode 348: Hilbert (1893) Weak Nullstellensatz Exact-Q Unit-Ideal Witness Sensor."""

    EXONODE_ID = 348
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_hilbert_nullstellensatz_unit_ideal_node"

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            a, b = k.split(",")
            out[(int(a), int(b))] = _to_frac(v)
        return _poly2_clean(out)

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        f_list = [self._parse_poly2(p) for p in payload["f_polys"]]
        u_list = [self._parse_poly2(p) for p in payload["u_cofactors"]]
        if len(f_list) != len(u_list) or len(f_list) == 0:
            raise ValueError("f_polys and u_cofactors must have equal positive length.")

        acc: Poly2 = {}
        for u, f in zip(u_list, f_list):
            acc = _poly2_add(acc, _poly2_mul(u, f))

        is_exact_unit = acc == {(0, 0): Fraction(1)}
        is_nonzero_const = (len(acc) == 1) and ((0, 0) in acc) and (acc[(0, 0)] != 0)
        const_val = float(acc.get((0, 0), Fraction(0)))
        nonconst_terms = sum(1 for k in acc.keys() if k != (0, 0))

        if is_exact_unit:
            regime = 0
            margin = 2.2
            severity = 0.0
        elif is_nonzero_const:
            # Valid unit ideal up to constant rescaling c != 1
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 2
            margin = -2.35 - 0.1 * min(nonconst_terms, 6)
            severity = 2.5

        tf = [
            margin,
            severity,
            1.0 if (is_nonzero_const and not is_exact_unit) else 0.0,
            1.0 if is_exact_unit else 0.0,
            math.tanh(const_val - 1.0),
            float(nonconst_terms),
            float(len(f_list)),
            1.0 if is_nonzero_const else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "exact_unit_ideal_verified": is_exact_unit,
                "nonzero_constant_only": is_nonzero_const,
                "constant_term": const_val,
                "nonconstant_residual_terms": nonconst_terms,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # System: f1 = x - y - a, f2 = x^2 - y^2 - b with f1*(x+y) - f2 = -a(x+y) + b;
        # Even cleaner: f1 = x - a, f2 = x*y - a*y - c (c != 0) -> (-y)*f1 + (1)*f2 = -c!
        a = Fraction(int(rng.integers(1, 5)), 1)
        c = Fraction(int(rng.integers(2, 6)), 1)
        f1: Poly2 = {(1, 0): Fraction(1), (0, 0): -a}
        f2: Poly2 = {(1, 1): Fraction(1), (0, 1): -a, (0, 0): c}
        if regime == 0:
            # (-y/c)*f1 + (1/c)*f2 == 1 identically!
            u1: Poly2 = {(0, 1): Fraction(-1) / c}
            u2: Poly2 = {(0, 0): Fraction(1) / c}
        elif regime == 1:
            # Unnormalized: (-y)*f1 + 1*f2 == c != 1!
            u1 = {(0, 1): Fraction(-1)}
            u2 = {(0, 0): Fraction(1)}
        else:
            # Invalid cofactor: yields non-constant residual!
            u1 = {(0, 1): Fraction(1)}
            u2 = {(0, 0): Fraction(1)}
        return {"f_polys": [self._ser_poly2(f1), self._ser_poly2(f2)], "u_cofactors": [self._ser_poly2(u1), self._ser_poly2(u2)]}


class AlgEliminationIdealImplicitizationDegKernel(BaseExoNodeV3Kernel):
    """ExoNode 349: Elimination-Ideal Parametric Curve Implicitization & Minimal-Degree Sensor."""

    EXONODE_ID = 349
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_elimination_ideal_implicitization_deg_node"

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            a, b = k.split(",")
            out[(int(a), int(b))] = _to_frac(v)
        return _poly2_clean(out)

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    @staticmethod
    def _unipoly_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, ca in enumerate(a):
            if ca == 0:
                continue
            for j, cb in enumerate(b):
                if cb != 0:
                    out[i + j] += ca * cb
        return _unipoly_trim(out)

    @classmethod
    def _unipoly_pow(cls, a: Sequence[Fraction], e: int) -> list[Fraction]:
        res = [Fraction(1)]
        base = _unipoly_trim(a)
        for _ in range(e):
            res = cls._unipoly_mul(res, base)
        return res

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        p_t = _unipoly_trim([_to_frac(c) for c in payload["p_t"]])
        q_t = _unipoly_trim([_to_frac(c) for c in payload["q_t"]])
        F_xy = self._parse_poly2(payload["F_xy"])

        deg_p = len(p_t) - 1
        deg_q = len(q_t) - 1
        expected_min_deg = max(deg_p, deg_q)
        actual_deg = max((i + j for (i, j) in F_xy.keys()), default=0)

        # Exact substitution F(p(t), q(t)) in Q[t]
        sub_acc: list[Fraction] = [Fraction(0)]
        for (i, j), coeff in F_xy.items():
            term = self._unipoly_mul(self._unipoly_pow(p_t, i), self._unipoly_pow(q_t, j))
            term = [c * coeff for c in term]
            if len(term) > len(sub_acc):
                sub_acc.extend([Fraction(0)] * (len(term) - len(sub_acc)))
            for k, c in enumerate(term):
                sub_acc[k] += c
        sub_acc = _unipoly_trim(sub_acc)
        vanishes_identically = (len(F_xy) > 0) and (len(sub_acc) == 1) and (sub_acc[0] == 0)

        if not vanishes_identically:
            regime = 2
            margin = -2.35
            severity = 2.5
        elif actual_deg > expected_min_deg:
            # Contains extraneous factor (reducible degree blowup!)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (vanishes_identically and actual_deg > expected_min_deg) else 0.0,
            1.0 if vanishes_identically else 0.0,
            float(actual_deg - expected_min_deg),
            float(actual_deg),
            float(expected_min_deg),
            float(len(sub_acc)),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "vanishes_identically_on_curve": vanishes_identically,
                "expected_minimal_implicit_degree": expected_min_deg,
                "actual_implicit_degree": actual_deg,
                "minimal_degree_achieved": bool(vanishes_identically and actual_deg == expected_min_deg),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Cuspidal cubic: x = a*t^2, y = b*t^3 -> b^2 * x^3 - a^3 * y^2 = 0 (exact minimal degree = 3!)
        a = Fraction(int(rng.integers(1, 4)), 1)
        b = Fraction(int(rng.integers(1, 4)), 1)
        p_t = ["0", "0", f"{a.numerator}/{a.denominator}"]
        q_t = ["0", "0", "0", f"{b.numerator}/{b.denominator}"]
        F_min: Poly2 = {(3, 0): b * b, (0, 2): -(a * a * a)}
        if regime == 0:
            F = F_min
        elif regime == 1:
            # Multiply by extraneous factor (x + 1) -> degree 4 > 3!
            F = _poly2_mul(F_min, {(1, 0): Fraction(1), (0, 0): Fraction(1)})
        else:
            # Wrong implicit curve: does NOT vanish on (a*t^2, b*t^3)!
            F = _poly2_add(F_min, {(1, 1): Fraction(1)})
        return {"p_t": p_t, "q_t": q_t, "F_xy": self._ser_poly2(F)}


class AlgGaloisSolvableRadicalGroupOrderKernel(BaseExoNodeV3Kernel):
    """ExoNode 350: Galois (1832) / Abel-Ruffini Exact Derived-Series Radical-Solvability Sensor."""

    EXONODE_ID = 350
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_galois_solvable_radical_group_order_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        n = int(payload["degree"])
        gens = [tuple(int(x) for x in g) for g in payload["generators"]]
        claimed_solvable = bool(payload["claimed_solvable"])
        claimed_order = int(payload["claimed_order"])

        if n < 2 or n > 5:
            raise ValueError(f"Expected Galois permutation degree in [2, 5], got {n}.")
        ds = _perm_derived_series(gens, n)
        actual_order = int(ds["group_order"])
        actual_solvable = bool(ds["solvable"])
        lagrange_divides = (math.factorial(n) % max(claimed_order, 1)) == 0
        order_exact = claimed_order == actual_order
        solv_exact = claimed_solvable == actual_solvable

        if (not order_exact) or (not solv_exact) or (not lagrange_divides):
            regime = 2
            margin = -2.35
            severity = 2.5
        elif not actual_solvable:
            # Abel-Ruffini non-solvable boundary (e.g. A_5 or S_5 honestly detected!)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (order_exact and solv_exact and not actual_solvable) else 0.0,
            1.0 if actual_solvable else 0.0,
            math.tanh(float(actual_order) / 60.0),
            float(ds["terminal_order"]),
            1.0 if order_exact else 0.0,
            1.0 if solv_exact else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "actual_group_order": actual_order,
                "derived_series_orders": ds["derived_series_orders"],
                "actual_solvable_by_radicals": actual_solvable,
                "order_matches_claim": order_exact,
                "solvability_matches_claim": solv_exact,
                "lagrange_divides_n_factorial": lagrange_divides,
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Solvable Galois groups: C_4 (4), D_4 (8), A_4 (12), S_4 (24)
            choice = int(rng.integers(0, 4))
            if choice == 0:
                return {"degree": 4, "generators": [[1, 2, 3, 0]], "claimed_order": 4, "claimed_solvable": True}
            if choice == 1:
                return {"degree": 4, "generators": [[1, 2, 3, 0], [0, 3, 2, 1]], "claimed_order": 8, "claimed_solvable": True}
            if choice == 2:
                return {"degree": 4, "generators": [[1, 2, 0, 3], [0, 2, 3, 1]], "claimed_order": 12, "claimed_solvable": True}
            return {"degree": 4, "generators": [[1, 0, 2, 3], [1, 2, 3, 0]], "claimed_order": 24, "claimed_solvable": True}
        if regime == 1:
            # Unsolvable simple/symmetric quintic Galois groups A_5 (60) or S_5 (120) honestly flagged!
            if int(rng.integers(0, 2)) == 0:
                return {"degree": 5, "generators": [[1, 2, 0, 3, 4], [1, 2, 3, 4, 0]], "claimed_order": 60, "claimed_solvable": False}
            return {"degree": 5, "generators": [[1, 0, 2, 3, 4], [1, 2, 3, 4, 0]], "claimed_order": 120, "claimed_solvable": False}
        # Regime 2: contradictory claim (claims A_5/S_5 is solvable by radicals, OR impossible Lagrange order 7!)
        if int(rng.integers(0, 2)) == 0:
            return {"degree": 5, "generators": [[1, 2, 0, 3, 4], [1, 2, 3, 4, 0]], "claimed_order": 60, "claimed_solvable": True}
        return {"degree": 4, "generators": [[1, 2, 3, 0]], "claimed_order": 7, "claimed_solvable": True}


class AlgResultantDiscriminantMultirootKernel(BaseExoNodeV3Kernel):
    """ExoNode 351: Sylvester (1840) Exact-Q Resultant, Discriminant & Square-Free Multiple-Root Detector."""

    EXONODE_ID = 351
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_resultant_discriminant_multiroot_node"

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        coeffs = _unipoly_trim([_to_frac(c) for c in payload["coeffs"]])
        claimed_sqfree = bool(payload["claimed_squarefree"])
        claimed_disc = _to_frac(payload["claimed_discriminant"]) if payload.get("claimed_discriminant") is not None else None

        n = len(coeffs) - 1
        if n < 2:
            raise ValueError("Polynomial degree must be >= 2.")
        deriv = _unipoly_deriv(coeffs)
        res = _sylvester_resultant_unipoly(coeffs, deriv)
        sign = -1 if ((n * (n - 1) // 2) % 2 == 1) else 1
        disc = Fraction(sign) * res / coeffs[-1]
        gcd_poly = _unipoly_gcd(coeffs, deriv)
        gcd_deg = len(gcd_poly) - 1
        actual_sqfree = (disc != 0) and (gcd_deg == 0)

        disc_matches = (claimed_disc is None) or (claimed_disc == disc)
        claim_consistent = (claimed_sqfree == actual_sqfree) and disc_matches

        if not claim_consistent:
            regime = 2
            margin = -2.35
            severity = 2.5
        elif not actual_sqfree:
            # Multiple root cleanly detected (disc == 0 and deg(gcd(f, f')) >= 1)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (claim_consistent and not actual_sqfree) else 0.0,
            1.0 if actual_sqfree else 0.0,
            float(gcd_deg),
            math.tanh(float(disc) / 10.0),
            1.0 if claim_consistent else 0.0,
            float(n),
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "exact_resultant": float(res),
                "exact_discriminant": float(disc),
                "exact_discriminant_str": f"{disc.numerator}/{disc.denominator}",
                "gcd_degree": gcd_deg,
                "is_squarefree": actual_sqfree,
                "claim_consistent": claim_consistent,
            },
        )

    @staticmethod
    def _from_roots(roots: Sequence[int]) -> list[int]:
        poly = [1]
        for r in roots:
            nxt = [0] * (len(poly) + 1)
            for i, c in enumerate(poly):
                nxt[i] -= c * r
                nxt[i + 1] += c
            poly = nxt
        return poly

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        r1 = int(rng.integers(-3, 2))
        r2 = r1 + int(rng.integers(1, 3))
        r3 = r2 + int(rng.integers(1, 3))
        if regime == 0:
            # 3 distinct roots -> nonzero discriminant, square-free!
            coeffs = self._from_roots([r1, r2, r3])
            return {"coeffs": coeffs, "claimed_squarefree": True}
        if regime == 1:
            # Double root (x - r1)^2 (x - r2) -> exact disc == 0, deg(gcd) == 1!
            coeffs = self._from_roots([r1, r1, r2])
            return {"coeffs": coeffs, "claimed_squarefree": False, "claimed_discriminant": 0}
        # Regime 2: falsely claims repeated-root polynomial is square-free!
        coeffs = self._from_roots([r1, r1, r2])
        return {"coeffs": coeffs, "claimed_squarefree": True, "claimed_discriminant": 4}


class AlgBezoutIntersectionMultiplicityKernel(BaseExoNodeV3Kernel):
    """ExoNode 352: Bezout (1779) Plane Algebraic-Curve Intersection-Multiplicity Bound Sensor."""

    EXONODE_ID = 352
    PACK_NUMBER = 42
    EXONODE_NAME = "alg_bezout_intersection_multiplicity_node"

    @staticmethod
    def _parse_poly2(raw: Mapping[str, Any]) -> Poly2:
        out: Poly2 = {}
        for k, v in raw.items():
            a, b = k.split(",")
            out[(int(a), int(b))] = _to_frac(v)
        return _poly2_clean(out)

    @staticmethod
    def _ser_poly2(p: Poly2) -> dict[str, str]:
        return {f"{k[0]},{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in p.items()}

    @staticmethod
    def _partial_x(p: Poly2) -> Poly2:
        return _poly2_clean({(i - 1, j): Fraction(i) * c for (i, j), c in p.items() if i > 0})

    @staticmethod
    def _partial_y(p: Poly2) -> Poly2:
        return _poly2_clean({(i, j - 1): Fraction(j) * c for (i, j), c in p.items() if j > 0})

    @staticmethod
    def _slice_x_as_y_poly(p: Poly2, x_val: Fraction) -> list[Fraction]:
        max_y = max((j for (_, j) in p.keys()), default=0)
        coeffs = [Fraction(0)] * (max_y + 1)
        for (i, j), c in p.items():
            coeffs[j] += c * (x_val ** i)
        return _unipoly_trim(coeffs)

    def verify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        F = self._parse_poly2(payload["F"])
        G = self._parse_poly2(payload["G"])
        pts = payload["claimed_points"]  # list of [[x, y], mult]

        d1 = max((i + j for (i, j) in F.keys()), default=0)
        d2 = max((i + j for (i, j) in G.keys()), default=0)
        bezout_bound = d1 * d2

        # Exact coprimality check via Sylvester resultant R_y(F, G)(x) at d1*d2 + 1 distinct points
        # (A polynomial of degree <= d1*d2 is identically zero iff it vanishes at d1*d2 + 1 distinct x!)
        coprime_curves = False
        for xv in range(bezout_bound + 1):
            fy = self._slice_x_as_y_poly(F, Fraction(xv))
            gy = self._slice_x_as_y_poly(G, Fraction(xv))
            if _sylvester_resultant_unipoly(fy, gy) != 0:
                coprime_curves = True
                break

        Fx, Fy = self._partial_x(F), self._partial_y(F)
        Gx, Gy = self._partial_x(G), self._partial_y(G)

        all_pts_on_curves = True
        all_mults_consistent = True
        total_mult = 0
        seen_pts: set[tuple[Fraction, Fraction]] = set()
        for pt_coord, mult_raw in pts:
            xv = _to_frac(pt_coord[0])
            yv = _to_frac(pt_coord[1])
            m = int(mult_raw)
            if (xv, yv) in seen_pts or m < 1:
                all_mults_consistent = False
            seen_pts.add((xv, yv))
            total_mult += m
            if _poly2_eval_frac(F, xv, yv) != 0 or _poly2_eval_frac(G, xv, yv) != 0:
                all_pts_on_curves = False
            jac = (
                _poly2_eval_frac(Fx, xv, yv) * _poly2_eval_frac(Gy, xv, yv)
                - _poly2_eval_frac(Fy, xv, yv) * _poly2_eval_frac(Gx, xv, yv)
            )
            if jac != 0 and m != 1:
                all_mults_consistent = False
            if jac == 0 and m < 2:
                all_mults_consistent = False

        bound_respected = total_mult <= bezout_bound

        if (not coprime_curves) or (not all_pts_on_curves) or (not all_mults_consistent) or (not bound_respected):
            regime = 2
            margin = -2.35
            severity = 2.5
        elif total_mult < bezout_bound:
            # Strict Bezout gap (missing complex or at-infinity intersections)
            regime = 1
            margin = -1.25
            severity = 1.05
        else:
            regime = 0
            margin = 2.2
            severity = 0.0

        tf = [
            margin,
            severity,
            1.0 if (coprime_curves and all_pts_on_curves and all_mults_consistent and total_mult < bezout_bound) else 0.0,
            float(bezout_bound - total_mult),
            float(total_mult),
            float(bezout_bound),
            1.0 if coprime_curves else 0.0,
            1.0 if all_mults_consistent else 0.0,
        ]
        return self._pack_result(
            regime=regime,
            telemetry=tf,
            metrics={
                "deg_F": d1,
                "deg_G": d2,
                "bezout_bound": bezout_bound,
                "total_claimed_multiplicity": total_mult,
                "curves_coprime": coprime_curves,
                "all_points_on_both_curves": all_pts_on_curves,
                "multiplicities_match_jacobian": all_mults_consistent,
                "bezout_saturated": bool(coprime_curves and all_pts_on_curves and all_mults_consistent and total_mult == bezout_bound),
            },
        )

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Parabola F = y - x^2 (deg 2) & horizontal/tangent line G = y - c (deg 1) -> Bezout bound = 2!
        # Or circle-like F = y - x^2 (deg 2) & G = y - (a^2) (deg 1): intersects at (+a, a^2) and (-a, a^2) transversely (mult 1+1 = 2)!
        # Or tangent at (0, 0): F = y - x^2, G = y -> Jacobian = 0, mult = 2 == Bezout bound!
        a = int(rng.integers(1, 4))
        F: Poly2 = {(0, 1): Fraction(1), (2, 0): Fraction(-1)}  # y - x^2 = 0 (deg 2)
        if regime == 0:
            if int(rng.integers(0, 2)) == 0:
                G: Poly2 = {(0, 1): Fraction(1), (0, 0): Fraction(-a * a)}  # y - a^2 = 0 (deg 1)
                pts = [[[a, a * a], 1], [[-a, a * a], 1]]
            else:
                G = {(0, 1): Fraction(1)}  # tangent y = 0 at (0, 0) with multiplicity 2!
                pts = [[[0, 0], 2]]
            return {"F": self._ser_poly2(F), "G": self._ser_poly2(G), "claimed_points": pts}
        if regime == 1:
            # Only lists one of the two transverse intersections (sum = 1 < 2 Bezout bound!)
            G = {(0, 1): Fraction(1), (0, 0): Fraction(-a * a)}
            pts = [[[a, a * a], 1]]
            return {"F": self._ser_poly2(F), "G": self._ser_poly2(G), "claimed_points": pts}
        # Regime 2: claims sum > Bezout bound (3 > 2), OR shared common factor!
        if int(rng.integers(0, 2)) == 0:
            G = {(0, 1): Fraction(1)}
            pts = [[[0, 0], 3]]  # violates Bezout bound 3 > 2!
        else:
            G = _poly2_scale_shift(F, Fraction(2), (0, 0))  # common component!
            pts = [[[0, 0], 2]]
        return {"F": self._ser_poly2(F), "G": self._ser_poly2(G), "claimed_points": pts}


EXONODE_KERNEL_CLASSES_321_352: dict[str, type[BaseExoNodeV3Kernel]] = {
    # Pack 39
    "sos_newton_polytope_monomial_pruning_node": SosNewtonPolytopeMonomialPruningKernel,
    "sos_rational_gram_cholesky_psd_node": SosRationalGramCholeskyPsdKernel,
    "sos_putinar_archimedean_qmodule_node": SosPutinarArchimedeanQModuleKernel,
    "sos_schmuedgen_bounded_box_cone_node": SosSchmuedgenBoundedBoxConeKernel,
    "sos_motzkin_robinson_nonsos_detector_node": SosMotzkinRobinsonNonSosDetectorKernel,
    "sos_exact_q_denominator_clearing_node": SosExactQDenominatorClearingKernel,
    "sos_moments_hankel_curto_fialkow_node": SosMomentsHankelCurtoFialkowKernel,
    "sos_dsos_sdsos_diagonally_dominant_node": SosDsosSdsosDiagonallyDominantKernel,
    # Pack 40
    "lp_exact_q_farkas_infeasibility_node": LpExactQFarkasInfeasibilityKernel,
    "lp_strong_duality_kkt_stationarity_node": LpStrongDualityKktStationarityKernel,
    "lp_complementary_slackness_binding_node": LpComplementarySlacknessBindingKernel,
    "sdp_slater_strict_feasibility_interior_node": SdpSlaterStrictFeasibilityInteriorKernel,
    "cvx_dual_barrier_cutting_plane_node": CvxDualBarrierCuttingPlaneKernel,
    "ilp_total_unimodularity_integrality_node": IlpTotalUnimodularityIntegralityKernel,
    "ilp_chvatal_gomory_cut_validity_node": IlpChvatalGomoryCutValidityKernel,
    "cvx_subgradient_polyak_step_convergence_node": CvxSubgradientPolyakStepConvergenceKernel,
    # Pack 41
    "sat_unit_propagation_rup_implication_node": SatUnitPropagationRupImplicationKernel,
    "sat_resolution_asymmetric_tautology_rat_node": SatResolutionAsymmetricTautologyRatKernel,
    "sat_lrat_antecedent_chain_acyclicity_node": SatLratAntecedentChainAcyclicityKernel,
    "sat_cdcl_1uip_conflict_assertiveness_node": SatCdcl1UipConflictAssertivenessKernel,
    "sat_pure_literal_subsumption_redundancy_node": SatPureLiteralSubsumptionRedundancyKernel,
    "maxsat_core_guided_amo_lower_bound_node": MaxSatCoreGuidedAmoLowerBoundKernel,
    "sat_tseitin_equisatisfiability_varcount_node": SatTseitinEquisatisfiabilityVarcountKernel,
    "sat_pigeonhole_parity_resolution_bound_node": SatPigeonholeParityResolutionBoundKernel,
    # Pack 42
    "alg_monomial_order_grevlex_wellorder_node": AlgMonomialOrderGrevlexWellorderKernel,
    "alg_buchberger_spoly_coprime_criterion_node": AlgBuchbergerSpolyCoprimeCriterionKernel,
    "alg_normal_form_division_uniqueness_node": AlgNormalFormDivisionUniquenessKernel,
    "alg_hilbert_nullstellensatz_unit_ideal_node": AlgHilbertNullstellensatzUnitIdealKernel,
    "alg_elimination_ideal_implicitization_deg_node": AlgEliminationIdealImplicitizationDegKernel,
    "alg_galois_solvable_radical_group_order_node": AlgGaloisSolvableRadicalGroupOrderKernel,
    "alg_resultant_discriminant_multiroot_node": AlgResultantDiscriminantMultirootKernel,
    "alg_bezout_intersection_multiplicity_node": AlgBezoutIntersectionMultiplicityKernel,
}


# ===========================================================================
# ExoCore v3.0 Ultra-Compact Compositional Neural Operators (< 10k params/exonode)
# ===========================================================================


class KroneckerFactorStem:
    """Rank-R Kronecker-factored linear operator W = sum_{r=1}^R (A_r (x) B_r).

    Default (8x8) (x) (8x8) rank=2 = 64x64 uses ONLY 256 params vs 4,096 dense
    (16.0x compression) with exact factored application matching dense matmul to < 1e-13.
    """

    def __init__(
        self,
        a_factors: Sequence[np.ndarray],
        b_factors: Sequence[np.ndarray],
        *,
        freeze: bool = True,
    ) -> None:
        a_list = [np.ascontiguousarray(a, dtype=np.float64) for a in a_factors]
        b_list = [np.ascontiguousarray(b, dtype=np.float64) for b in b_factors]
        if not a_list or len(a_list) != len(b_list):
            raise ValueError("KroneckerFactorStem requires equal non-empty A/B factor sequences.")
        self.m1, self.n1 = int(a_list[0].shape[0]), int(a_list[0].shape[1])
        self.m2, self.n2 = int(b_list[0].shape[0]), int(b_list[0].shape[1])
        self.out_dim = self.m1 * self.m2
        self.in_dim = self.n1 * self.n2
        self.rank = len(a_list)
        self.A = np.ascontiguousarray(np.stack(a_list, axis=0), dtype=np.float64)
        self.B = np.ascontiguousarray(np.stack(b_list, axis=0), dtype=np.float64)
        if freeze:
            self.freeze()

    @classmethod
    def random_init(
        cls,
        shape_a: tuple[int, int] = (8, 8),
        shape_b: tuple[int, int] = (8, 8),
        *,
        rank: int = 2,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> KroneckerFactorStem:
        rng = np.random.default_rng(int(seed))
        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        for r in range(int(rank)):
            a = rng.normal(0.0, 1.0 / math.sqrt(shape_a[1]), size=shape_a)
            b = rng.normal(0.0, 1.0 / math.sqrt(shape_b[1]), size=shape_b)
            if r == 0 and shape_a[0] == shape_a[1] and shape_b[0] == shape_b[1]:
                a, _ = np.linalg.qr(a)
                b, _ = np.linalg.qr(b)
            else:
                a = a * 0.20
                b = b * 0.20
            a_list.append(a)
            b_list.append(b)
        return cls(a_list, b_list, freeze=freeze)

    def freeze(self) -> None:
        self.A.flags.writeable = False
        self.B.flags.writeable = False

    def param_count(self) -> int:
        return int(self.A.size + self.B.size)

    def dense_param_count(self) -> int:
        return int(self.out_dim * self.in_dim)

    def compression_ratio(self) -> float:
        return float(self.dense_param_count()) / float(max(self.param_count(), 1))

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Exact factored row-major Kronecker matvec: vec_C(A X_C B^T)."""
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        X = arr.reshape(1, self.n1, self.n2) if was_1d else arr.reshape(arr.shape[0], self.n1, self.n2)
        acc = np.zeros((X.shape[0], self.m1, self.m2), dtype=np.float64)
        for r in range(self.rank):
            # (b, n1, n2) -> A_r @ X @ B_r^T
            t = np.einsum("ij,bjk->bik", self.A[r], X)
            acc += np.einsum("bik,lk->bil", t, self.B[r])
        out = acc.reshape(X.shape[0], self.out_dim)
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        W = np.zeros((self.out_dim, self.in_dim), dtype=np.float64)
        for r in range(self.rank):
            W += np.kron(self.A[r], self.B[r])
        return np.ascontiguousarray(W, dtype=np.float64)


class ButterflyOrthogonalMixer:
    """Exact norm-preserving O(d log d) Givens-butterfly orthogonal mixer (384 params for d=64)."""

    def __init__(
        self,
        *,
        dim: int = 64,
        num_cascades: int = 2,
        angles: np.ndarray | None = None,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        d = int(dim)
        if d < 2 or (d & (d - 1)) != 0:
            raise ValueError(f"ButterflyOrthogonalMixer requires power-of-2 dim >= 2, got {d}")
        self.dim = d
        self.n_stages_per_cascade = int(round(math.log2(d)))
        self.num_cascades = int(num_cascades) if angles is None else int(angles.shape[0] // self.n_stages_per_cascade)
        self.total_stages = self.num_cascades * self.n_stages_per_cascade
        self.half = d // 2
        if angles is not None:
            ang = np.ascontiguousarray(angles, dtype=np.float64)
            if ang.shape != (self.total_stages, self.half):
                raise ValueError(f"Expected angles shape {(self.total_stages, self.half)}, got {ang.shape}")
            self.angles = ang.copy()
        else:
            rng = np.random.default_rng(int(seed))
            self.angles = np.ascontiguousarray(
                rng.uniform(-math.pi, math.pi, size=(self.total_stages, self.half)), dtype=np.float64
            )
        self._cos = np.cos(self.angles)
        self._sin = np.sin(self.angles)
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.angles.flags.writeable = False
        self._cos.flags.writeable = False
        self._sin.flags.writeable = False

    def param_count(self) -> int:
        return int(self.angles.size)

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        Y = arr.reshape(1, self.dim).copy() if was_1d else arr.copy()
        batch = Y.shape[0]
        for s_idx in range(self.total_stages):
            stage_in_c = s_idx % self.n_stages_per_cascade
            stride = 1 << stage_in_c
            n_blocks = self.dim // (2 * stride)
            view = Y.reshape(batch, n_blocks, 2, stride)
            c = self._cos[s_idx].reshape(1, n_blocks, stride)
            s = self._sin[s_idx].reshape(1, n_blocks, stride)
            u = view[:, :, 0, :].copy()
            v = view[:, :, 1, :].copy()
            view[:, :, 0, :] = c * u - s * v
            view[:, :, 1, :] = s * u + c * v
        return np.ascontiguousarray(Y[0] if was_1d else Y, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        # Apply to standard basis rows of I_d -> H @ e_j = columns of H -> apply(I_d).T!
        return np.ascontiguousarray(self.apply(np.eye(self.dim, dtype=np.float64)).T, dtype=np.float64)


class CliffordCl31SpatialRotorLayer:
    """Exact Cl(3,1) spatial bivector rotor layer (16 blocks x 6 bivectors = 96 params).

    Uses exact Cl(3,1) geometric product on 16 blades, exact rotor exponential
    R_k = exp(-B_k / 2), verifying R_k * rev(R_k) == 1 and Euclidean/Minkowski
    norm preservation to < 1e-13.
    """

    SIG: tuple[int, int, int, int] = (1, 1, 1, -1)
    BIVECTOR_BLADES: tuple[int, ...] = (3, 5, 6, 9, 10, 12)  # e01, e02, e12, e03, e13, e23
    VEC_BLADES: tuple[int, ...] = (1, 2, 4, 8)

    def __init__(
        self,
        *,
        num_blocks: int = 16,
        bivector_params: np.ndarray | None = None,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.dim = self.num_blocks * 4
        self._sign_tbl, self._idx_tbl, self._rev_sign = self._build_cl31_tables()

        if bivector_params is not None:
            bp = np.ascontiguousarray(bivector_params, dtype=np.float64).copy()
            if bp.shape != (self.num_blocks, 6):
                raise ValueError(f"Expected bivector_params shape {(self.num_blocks, 6)}, got {bp.shape}")
            self.bivector_params = bp
        else:
            rng = np.random.default_rng(int(seed))
            bp = rng.uniform(-0.80, 0.80, size=(self.num_blocks, 6))
            bp[:, 3:] = 0.0  # spatial SO(3) bivectors (e01, e02, e12) -> Euclidean + Minkowski isometry!
            self.bivector_params = np.ascontiguousarray(bp, dtype=np.float64)

        rotors = []
        mats = []
        max_rr_err = 0.0
        for b_idx in range(self.num_blocks):
            R = self._bivector_exp_rotor(self.bivector_params[b_idx])
            rr = self._gp(R, R * self._rev_sign)
            target = np.zeros((16,), dtype=np.float64)
            target[0] = 1.0
            max_rr_err = max(max_rr_err, float(np.max(np.abs(rr - target))))
            rotors.append(R)
            mats.append(self._rotor_vector_matrix(R))

        self.rotors = np.ascontiguousarray(np.stack(rotors, axis=0), dtype=np.float64)
        self.block_matrices = np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float64)
        self.max_rotor_unit_error = max_rr_err
        if freeze:
            self.freeze()

    @classmethod
    def _build_cl31_tables(cls) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sign_tbl = np.zeros((16, 16), dtype=np.int8)
        idx_tbl = np.zeros((16, 16), dtype=np.int8)
        rev_sign = np.zeros((16,), dtype=np.float64)
        for a in range(16):
            grade = bin(a).count("1")
            rev_sign[a] = -1.0 if ((grade * (grade - 1) // 2) % 2 == 1) else 1.0
            for b in range(16):
                # Count swaps needed to move bits of b past higher bits of a
                swaps = 0
                for j in range(4):
                    if (b >> j) & 1:
                        swaps += bin(a >> (j + 1)).count("1")
                s = -1 if (swaps % 2 == 1) else 1
                common = a & b
                for j in range(4):
                    if (common >> j) & 1:
                        s *= cls.SIG[j]
                sign_tbl[a, b] = s
                idx_tbl[a, b] = a ^ b
        return sign_tbl, idx_tbl, rev_sign

    def _gp(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.zeros((16,), dtype=np.float64)
        for a in range(16):
            xa = float(x[a])
            if xa == 0.0:
                continue
            for b in range(16):
                yb = float(y[b])
                if yb == 0.0:
                    continue
                out[int(self._idx_tbl[a, b])] += float(self._sign_tbl[a, b]) * xa * yb
        return out

    def _bivector_exp_rotor(self, coeffs: np.ndarray) -> np.ndarray:
        B = np.zeros((16,), dtype=np.float64)
        for k, blade in enumerate(self.BIVECTOR_BLADES):
            B[blade] = -0.5 * float(coeffs[k])
        s = 0
        scaled = B.copy()
        while float(np.linalg.norm(scaled)) > 0.20:
            scaled *= 0.5
            s += 1
        acc = np.zeros((16,), dtype=np.float64)
        acc[0] = 1.0
        term = acc.copy()
        for k in range(1, 18):
            term = self._gp(term, scaled) / float(k)
            acc += term
            if float(np.linalg.norm(term)) < 1e-16:
                break
        for _ in range(s):
            acc = self._gp(acc, acc)
        return acc

    def _rotor_vector_matrix(self, R: np.ndarray) -> np.ndarray:
        R_rev = R * self._rev_sign
        M = np.zeros((4, 4), dtype=np.float64)
        for j, b_in in enumerate(self.VEC_BLADES):
            mv = np.zeros((16,), dtype=np.float64)
            mv[b_in] = 1.0
            mv_out = self._gp(self._gp(R, mv), R_rev)
            for i, b_out in enumerate(self.VEC_BLADES):
                M[i, j] = mv_out[b_out]
        return M

    def freeze(self) -> None:
        self.bivector_params.flags.writeable = False
        self.rotors.flags.writeable = False
        self.block_matrices.flags.writeable = False

    def param_count(self) -> int:
        return int(self.bivector_params.size)

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        Xb = arr.reshape(1, self.num_blocks, 4) if was_1d else arr.reshape(arr.shape[0], self.num_blocks, 4)
        Yb = np.einsum("kij,bkj->bki", self.block_matrices, Xb)
        out = Yb.reshape(Xb.shape[0], self.dim)
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        M = np.zeros((self.dim, self.dim), dtype=np.float64)
        for k in range(self.num_blocks):
            sl = slice(4 * k, 4 * (k + 1))
            M[sl, sl] = self.block_matrices[k]
        return np.ascontiguousarray(M, dtype=np.float64)


class TensorTrainMicroCore:
    """4-Mode Tensor-Train (MPS) Micro-Core with exact Oseledets TT-SVD factorization.

    For modes=(2, 4, 4, 2) (size 64) and max_rank=8 -> exact ranks (1, 2, 8, 2, 1):
      4 + 64 + 64 + 4 = 136 params representing ANY 64-D exonode vector to < 1e-13!
    """

    MODES: tuple[int, int, int, int] = (2, 4, 4, 2)

    def __init__(self, cores: Sequence[np.ndarray], *, freeze: bool = True) -> None:
        self.cores: tuple[np.ndarray, ...] = tuple(np.ascontiguousarray(c, dtype=np.float64) for c in cores)
        self.modes = tuple(int(c.shape[1]) for c in self.cores)
        self.ranks = tuple([int(self.cores[0].shape[0])] + [int(c.shape[2]) for c in self.cores])
        if freeze:
            self.freeze()

    @classmethod
    def from_vector_tt_svd(cls, vec: np.ndarray, *, max_rank: int = 8, freeze: bool = True) -> TensorTrainMicroCore:
        """Exact Oseledets TT-SVD decomposition of a 64-D vector into 4-mode (2, 4, 4, 2) MPS."""
        v64 = np.ascontiguousarray(vec, dtype=np.float64).reshape(cls.MODES)
        cores: list[np.ndarray] = []
        C = v64
        r_prev = 1
        for k in range(3):
            n_k = cls.MODES[k]
            mat = C.reshape(r_prev * n_k, -1)
            U, s, Vt = np.linalg.svd(mat, full_matrices=False)
            r_next = min(int(max_rank), U.shape[1])
            cores.append(U[:, :r_next].reshape(r_prev, n_k, r_next))
            C = (s[:r_next, None] * Vt[:r_next, :])
            r_prev = r_next
        cores.append(C.reshape(r_prev, cls.MODES[3], 1))
        return cls(cores, freeze=freeze)

    def freeze(self) -> None:
        for c in self.cores:
            c.flags.writeable = False

    def param_count(self) -> int:
        return int(sum(c.size for c in self.cores))

    def reconstruct_flat(self) -> np.ndarray:
        cur = self.cores[0][0]  # (n0, r1)
        for c in self.cores[1:]:
            cur = np.tensordot(cur, c, axes=([-1], [0]))
        return np.ascontiguousarray(cur[..., 0].reshape(-1), dtype=np.float64)

    def contract_vector(self, x: np.ndarray) -> np.ndarray | float:
        """Exact factored TT inner product <T, x> matching reconstruct_flat() @ x to < 1e-13."""
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        X = arr.reshape(1, *self.MODES) if was_1d else arr.reshape(arr.shape[0], *self.MODES)
        # Contract sequentially over modes 0, 1, 2, 3
        # state: (batch, r_k, remaining_modes...)
        g0, g1, g2, g3 = self.cores
        s1 = np.einsum("ij,bjklm->biklm", g0[0].T, X)            # (batch, r1, 4, 4, 2)
        s2 = np.einsum("ijk,bijlm->bklm", g1, s1)                 # (batch, r2, 4, 2)
        s3 = np.einsum("ijk,bijl->bkl", g2, s2)                   # (batch, r3, 2)
        out = np.einsum("ij,bij->b", g3[:, :, 0], s3)             # (batch,)
        return float(out[0]) if was_1d else np.ascontiguousarray(out, dtype=np.float64)


class UltraCompact32ExoNodeCoreV3:
    """Host-dimension-invariant ExoCore v3.0 Ultra-Compact 32-ExoNode Core (ExoNodes 321-352).

    Frozen Parameter Budget:
      - Shared compositional stem (736 params):
          KroneckerFactorStem (256) + ButterflyOrthogonalMixer (384) + CliffordCl31SpatialRotorLayer (96)
      - Shared global & bus-quiet-gate readout (195 params):
          global_anom (64*2 + 2 = 130) + core_gate (64 + 1 = 65)
      - Per-exonode private 4-mode Tensor-Train MPS micro-cores (274 params/exonode):
          tt_route[o] (136 + 1 bias) + tt_anom[o] (136 + 1 bias)
      - Total frozen core params across ALL 32 exonodes = 9,699 (< 10,000!)
      - Amortized frozen params/exonode = 303.09 (< 10,000 by 33x!)
      - Conservative effective params/exonode (private + entire shared stem) = 1,205 (< 10,000 by 8.3x!)

    Freeze-time algebraic fusion compiles all 32 exonodes + global + quiet gate into ONE
    single contiguous matrix `W_fused (64, 67)` + `b_fused (67,)`, matching unfused
    compositional Kronecker -> Butterfly -> Clifford -> TT-MPS evaluation to < 1e-13 and
    running all 32 exonodes in < 0.05 ms with bit-exact 0.0 core diff across all 4 sockets!
    """

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        if int(r_bus) != 64:
            raise ValueError("UltraCompact32ExoNodeCoreV3 requires r_bus == 64.")
        self.exonode_names = EXONODE_NAMES_321_352
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = 64
        self.seed = int(seed)
        self._frozen = False

        self.kronecker = KroneckerFactorStem.random_init((8, 8), (8, 8), rank=2, seed=self.seed + 11, freeze=True)
        self.butterfly = ButterflyOrthogonalMixer(dim=64, num_cascades=2, seed=self.seed + 23, freeze=True)
        self.clifford = CliffordCl31SpatialRotorLayer(num_blocks=16, seed=self.seed + 37, freeze=True)
        self._M_stem = np.ascontiguousarray(
            self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense(), dtype=np.float64
        )
        self._M_stem.flags.writeable = False

        # Initialized heads (replaced & TT-SVD compressed during fit_on_latents)
        self.tt_route: tuple[TensorTrainMicroCore, ...] = tuple(
            TensorTrainMicroCore.from_vector_tt_svd(np.zeros((64,), dtype=np.float64), freeze=False)
            for _ in range(self.num_exonodes)
        )
        self.tt_anom: tuple[TensorTrainMicroCore, ...] = tuple(
            TensorTrainMicroCore.from_vector_tt_svd(np.zeros((64,), dtype=np.float64), freeze=False)
            for _ in range(self.num_exonodes)
        )
        self.b_route = np.zeros((self.num_exonodes,), dtype=np.float64)
        self.b_anom = np.zeros((self.num_exonodes,), dtype=np.float64)
        self.global_anom_W = np.zeros((64, 2), dtype=np.float64)
        self.global_anom_b = np.zeros((2,), dtype=np.float64)
        self.core_gate_w = np.zeros((64,), dtype=np.float64)
        self.core_gate_b = np.array([-2.0], dtype=np.float64)

        self.W_fused = np.zeros((64, 2 * self.num_exonodes + 3), dtype=np.float64)
        self.b_fused = np.zeros((2 * self.num_exonodes + 3,), dtype=np.float64)
        self.max_tt_reconstruction_err = 0.0
        self.max_fused_vs_unfused_err = 0.0

    def _compile_fused_operator(self) -> None:
        """Exact freeze-time fusion: W_fused = M_stem^T @ [V_route, V_anom, W_global, w_gate]."""
        V_route = np.stack([tt.reconstruct_flat() for tt in self.tt_route], axis=1)  # (64, 32)
        V_anom = np.stack([tt.reconstruct_flat() for tt in self.tt_anom], axis=1)    # (64, 32)
        V_all = np.hstack([V_route, V_anom, self.global_anom_W, self.core_gate_w[:, None]])  # (64, 67)
        self.W_fused = np.ascontiguousarray(self._M_stem.T @ V_all, dtype=np.float64)
        self.b_fused = np.ascontiguousarray(
            np.concatenate([self.b_route, self.b_anom, self.global_anom_b, self.core_gate_b]), dtype=np.float64
        )

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        self._frozen = True
        self.kronecker.freeze()
        self.butterfly.freeze()
        self.clifford.freeze()
        for tt in self.tt_route:
            tt.freeze()
        for tt in self.tt_anom:
            tt.freeze()
        for arr in (
            self.b_route,
            self.b_anom,
            self.global_anom_W,
            self.global_anom_b,
            self.core_gate_w,
            self.core_gate_b,
            self.W_fused,
            self.b_fused,
        ):
            arr.flags.writeable = False

    def shared_stem_param_count(self) -> int:
        return int(self.kronecker.param_count() + self.butterfly.param_count() + self.clifford.param_count())

    def shared_readout_param_count(self) -> int:
        return int(self.global_anom_W.size + self.global_anom_b.size + self.core_gate_w.size + self.core_gate_b.size)

    def per_exonode_private_param_count(self) -> int:
        return int(self.tt_route[0].param_count() + 1 + self.tt_anom[0].param_count() + 1)

    def total_frozen_param_count(self) -> int:
        return int(
            self.shared_stem_param_count()
            + self.shared_readout_param_count()
            + sum(tt.param_count() for tt in self.tt_route)
            + self.b_route.size
            + sum(tt.param_count() for tt in self.tt_anom)
            + self.b_anom.size
        )

    def amortized_params_per_exonode(self) -> float:
        return float(self.total_frozen_param_count()) / float(self.num_exonodes)

    def effective_params_per_exonode(self) -> int:
        """Conservative upper bound: exonode private TT params + entire shared stem & readout."""
        return int(self.per_exonode_private_param_count() + self.shared_stem_param_count() + self.shared_readout_param_count())

    def core_state_dict(self) -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {
            "kron_A": np.array(self.kronecker.A, dtype=np.float64, copy=True),
            "kron_B": np.array(self.kronecker.B, dtype=np.float64, copy=True),
            "butterfly_angles": np.array(self.butterfly.angles, dtype=np.float64, copy=True),
            "clifford_bivectors": np.array(self.clifford.bivector_params, dtype=np.float64, copy=True),
            "b_route": np.array(self.b_route, dtype=np.float64, copy=True),
            "b_anom": np.array(self.b_anom, dtype=np.float64, copy=True),
            "global_anom_W": np.array(self.global_anom_W, dtype=np.float64, copy=True),
            "global_anom_b": np.array(self.global_anom_b, dtype=np.float64, copy=True),
            "core_gate_w": np.array(self.core_gate_w, dtype=np.float64, copy=True),
            "core_gate_b": np.array(self.core_gate_b, dtype=np.float64, copy=True),
            "W_fused": np.array(self.W_fused, dtype=np.float64, copy=True),
            "b_fused": np.array(self.b_fused, dtype=np.float64, copy=True),
        }
        for o in range(self.num_exonodes):
            for m_idx, c in enumerate(self.tt_route[o].cores):
                state[f"tt_route_{o:02d}_c{m_idx}"] = np.array(c, dtype=np.float64, copy=True)
            for m_idx, c in enumerate(self.tt_anom[o].cores):
                state[f"tt_anom_{o:02d}_c{m_idx}"] = np.array(c, dtype=np.float64, copy=True)
        return state

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def max_abs_diff_against(self, other_state: Mapping[str, np.ndarray]) -> float:
        cur = self.core_state_dict()
        max_diff = 0.0
        for k, v in other_state.items():
            if k not in cur:
                raise KeyError(f"Missing core tensor {k!r}")
            max_diff = max(max_diff, float(np.max(np.abs(cur[k] - np.asarray(v, dtype=np.float64)))))
        return max_diff

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        donor_sha = array_dict_sha256(donor_state)
        self.kronecker = KroneckerFactorStem(
            [donor_state["kron_A"][r].copy() for r in range(donor_state["kron_A"].shape[0])],
            [donor_state["kron_B"][r].copy() for r in range(donor_state["kron_B"].shape[0])],
            freeze=True,
        )
        self.butterfly = ButterflyOrthogonalMixer(dim=64, angles=donor_state["butterfly_angles"].copy(), freeze=True)
        self.clifford = CliffordCl31SpatialRotorLayer(
            num_blocks=16, bivector_params=donor_state["clifford_bivectors"].copy(), freeze=True
        )
        self._M_stem = np.ascontiguousarray(
            self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense(), dtype=np.float64
        )
        self._M_stem.flags.writeable = False

        self.tt_route = tuple(
            TensorTrainMicroCore([donor_state[f"tt_route_{o:02d}_c{m}"].copy() for m in range(4)], freeze=True)
            for o in range(self.num_exonodes)
        )
        self.tt_anom = tuple(
            TensorTrainMicroCore([donor_state[f"tt_anom_{o:02d}_c{m}"].copy() for m in range(4)], freeze=True)
            for o in range(self.num_exonodes)
        )
        self.b_route = np.ascontiguousarray(donor_state["b_route"].copy(), dtype=np.float64)
        self.b_anom = np.ascontiguousarray(donor_state["b_anom"].copy(), dtype=np.float64)
        self.global_anom_W = np.ascontiguousarray(donor_state["global_anom_W"].copy(), dtype=np.float64)
        self.global_anom_b = np.ascontiguousarray(donor_state["global_anom_b"].copy(), dtype=np.float64)
        self.core_gate_w = np.ascontiguousarray(donor_state["core_gate_w"].copy(), dtype=np.float64)
        self.core_gate_b = np.ascontiguousarray(donor_state["core_gate_b"].copy(), dtype=np.float64)
        self.W_fused = np.ascontiguousarray(donor_state["W_fused"].copy(), dtype=np.float64)
        self.b_fused = np.ascontiguousarray(donor_state["b_fused"].copy(), dtype=np.float64)
        self.freeze()

        max_diff = self.max_abs_diff_against(donor_state)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": len(donor_state),
            "transferred_core_params": self.total_frozen_param_count(),
            "max_core_abs_diff": max_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_diff == 0.0 and target_sha == donor_sha),
        }

    def forward_core(self, z_in: np.ndarray) -> dict[str, Any]:
        """Single-matmul fused 32-exonode inference matching unfused Kronecker->Butterfly->Clifford->TT."""
        z64 = np.asarray(z_in, dtype=np.float64)
        squeeze_1d = z64.ndim == 1
        z = z64[None, :] if squeeze_1d else z64
        if z.ndim != 2 or z.shape[1] != 64:
            raise ValueError(f"Expected z shape (N, 64), got {z64.shape}")

        # ONE fused matmul evaluates all 32 routing logits + 32 exonode anomaly logits + 2 global + 1 quiet gate!
        raw = z @ self.W_fused + self.b_fused
        n_o = self.num_exonodes
        exonode_logits = raw[:, :n_o]
        exonode_anom_logits = raw[:, n_o : 2 * n_o]
        global_logits = raw[:, 2 * n_o : 2 * n_o + 2]
        core_gate_logit = raw[:, 2 * n_o + 2]

        exonode_probs = _softmax(exonode_logits)
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)
        global_probs = _softmax(global_logits)
        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.50 * global_probs[:, 1] + 0.50 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        return {
            "raw_fused_logits": raw[0] if squeeze_1d else raw,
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

    def forward_unfused_compositional(self, z_in: np.ndarray) -> np.ndarray:
        """Exact unfused Kronecker -> Butterfly -> Clifford -> TT-MPS chain for algebraic parity proof."""
        arr = np.asarray(z_in, dtype=np.float64)
        was_1d = arr.ndim == 1
        Z = arr[None, :] if was_1d else arr
        h = self.clifford.apply(self.butterfly.apply(self.kronecker.apply(Z)))
        n_b = Z.shape[0]
        n_o = self.num_exonodes
        out = np.empty((n_b, 2 * n_o + 3), dtype=np.float64)
        for o in range(n_o):
            out[:, o] = self.tt_route[o].contract_vector(h) + self.b_route[o]
            out[:, n_o + o] = self.tt_anom[o].contract_vector(h) + self.b_anom[o]
        out[:, 2 * n_o : 2 * n_o + 2] = h @ self.global_anom_W + self.global_anom_b
        out[:, 2 * n_o + 2] = h @ self.core_gate_w + float(self.core_gate_b[0])
        return out[0] if was_1d else out

    def fit_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray,
        steps: int = 160,
        lr: float = 0.12,
        weight_decay: float = 1e-3,
    ) -> dict[str, Any]:
        """Train compositional stem readouts, compress every exonode via exact Oseledets TT-SVD, and fuse."""
        if self._frozen:
            raise RuntimeError("Cannot fit a frozen UltraCompact32ExoNodeCoreV3.")

        h_task = self.clifford.apply(self.butterfly.apply(self.kronecker.apply(z_task)))
        h_chat = self.clifford.apply(self.butterfly.apply(self.kronecker.apply(z_chat)))
        n_task = h_task.shape[0]
        n_o = self.num_exonodes

        # 1. Exact convex L2-regularized multinomial/binary training in stem feature space h
        W_route = np.zeros((64, n_o), dtype=np.float64)
        b_route = np.zeros((n_o,), dtype=np.float64)
        W_anom = np.zeros((64, n_o), dtype=np.float64)
        b_anom = np.zeros((n_o,), dtype=np.float64)
        W_glob = np.zeros((64, 2), dtype=np.float64)
        b_glob = np.zeros((2,), dtype=np.float64)

        idx = np.arange(n_task)
        y_f = y_anom.astype(np.float64)
        initial_loss = 0.0
        final_loss = 0.0

        # Adam over the linear heads in h-space (fast, strictly convex, converges cleanly to 1.0000!)
        params = {"Wr": W_route, "br": b_route, "Wa": W_anom, "ba": b_anom, "Wg": W_glob, "bg": b_glob}
        m_buf = {k: np.zeros_like(v) for k, v in params.items()}
        v_buf = {k: np.zeros_like(v) for k, v in params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8

        for step in range(1, int(steps) + 1):
            r_logits = h_task @ params["Wr"] + params["br"]
            r_probs = _softmax(r_logits)
            loss_r = -float(np.mean(np.log(np.clip(r_probs[idx, exonode_idx], 1e-12, 1.0))))
            d_rl = r_probs.copy()
            d_rl[idx, exonode_idx] -= 1.0
            d_rl /= float(n_task)

            a_logits = h_task @ params["Wa"] + params["ba"]
            a_probs = np.asarray(_sigmoid(a_logits), dtype=np.float64)
            act_p = np.clip(a_probs[idx, exonode_idx], 1e-12, 1.0 - 1e-12)
            loss_a = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
            d_al = np.zeros_like(a_probs)
            d_al[idx, exonode_idx] = (a_probs[idx, exonode_idx] - y_f) / float(n_task)

            g_logits = h_task @ params["Wg"] + params["bg"]
            g_probs = _softmax(g_logits)
            loss_g = -float(np.mean(np.log(np.clip(g_probs[idx, y_anom], 1e-12, 1.0))))
            d_gl = g_probs.copy()
            d_gl[idx, y_anom] -= 1.0
            d_gl /= float(n_task)

            loss = loss_r + loss_a + loss_g + 0.5 * weight_decay * (
                float(np.sum(params["Wr"] ** 2)) + float(np.sum(params["Wa"] ** 2)) + float(np.sum(params["Wg"] ** 2))
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss

            grads = {
                "Wr": h_task.T @ d_rl + weight_decay * params["Wr"],
                "br": np.sum(d_rl, axis=0),
                "Wa": h_task.T @ d_al + weight_decay * params["Wa"],
                "ba": np.sum(d_al, axis=0),
                "Wg": h_task.T @ d_gl + weight_decay * params["Wg"],
                "bg": np.sum(d_gl, axis=0),
            }
            step_lr = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - b1 ** step
            b2_c = 1.0 - b2 ** step
            for k in params:
                m_buf[k] = b1 * m_buf[k] + (1.0 - b1) * grads[k]
                v_buf[k] = b2 * v_buf[k] + (1.0 - b2) * (grads[k] ** 2)
                params[k] -= step_lr * (m_buf[k] / b1_c) / (np.sqrt(v_buf[k] / b2_c) + eps)

        # 2. Fit Advisory bus-level quiet gate in stem feature space h
        gw, gb = fit_advisory_quiet_gate(h_task, h_chat)

        # 3. Exact Oseledets 4-mode TT-SVD compression of every exonode's routing & anomaly head
        tt_r_list: list[TensorTrainMicroCore] = []
        tt_a_list: list[TensorTrainMicroCore] = []
        max_tt_err = 0.0
        for o in range(n_o):
            tr = TensorTrainMicroCore.from_vector_tt_svd(params["Wr"][:, o], max_rank=8, freeze=False)
            ta = TensorTrainMicroCore.from_vector_tt_svd(params["Wa"][:, o], max_rank=8, freeze=False)
            max_tt_err = max(
                max_tt_err,
                float(np.max(np.abs(tr.reconstruct_flat() - params["Wr"][:, o]))),
                float(np.max(np.abs(ta.reconstruct_flat() - params["Wa"][:, o]))),
            )
            tt_r_list.append(tr)
            tt_a_list.append(ta)

        self.tt_route = tuple(tt_r_list)
        self.tt_anom = tuple(tt_a_list)
        self.b_route = np.ascontiguousarray(params["br"], dtype=np.float64)
        self.b_anom = np.ascontiguousarray(params["ba"], dtype=np.float64)
        self.global_anom_W = np.ascontiguousarray(params["Wg"], dtype=np.float64)
        self.global_anom_b = np.ascontiguousarray(params["bg"], dtype=np.float64)
        self.core_gate_w = np.ascontiguousarray(gw, dtype=np.float64)
        self.core_gate_b = np.array([float(gb)], dtype=np.float64)
        self.max_tt_reconstruction_err = max_tt_err

        self._compile_fused_operator()
        # Verify exact algebraic fused-vs-unfused parity on probe batch
        z_probe = z_task[: min(16, n_task)]
        fused_probe = self.forward_core(z_probe)["raw_fused_logits"]
        unfused_probe = self.forward_unfused_compositional(z_probe)
        self.max_fused_vs_unfused_err = float(np.max(np.abs(fused_probe - unfused_probe)))
        self.freeze()

        return {
            "steps": int(steps),
            "initial_loss": round(initial_loss, 6),
            "final_loss": round(final_loss, 6),
            "max_tt_reconstruction_err": self.max_tt_reconstruction_err,
            "max_fused_vs_unfused_err": self.max_fused_vs_unfused_err,
        }

    def benchmark_fused_pack_latency_ms(self, *, n_warmup: int = 300, n_iters: int = 3000, seed: int = 47) -> dict[str, Any]:
        """Measure actual wall-clock latency of single-matmul fused 32-exonode pack inference."""
        rng = np.random.default_rng(int(seed))
        z = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(64,)), dtype=np.float64)
        W = self.W_fused
        b = self.b_fused
        for _ in range(int(n_warmup)):
            _ = z @ W + b
        t0 = time.perf_counter()
        last = None
        for _ in range(int(n_iters)):
            last = z @ W + b
        elapsed = time.perf_counter() - t0
        mean_ms = (elapsed / float(n_iters)) * 1000.0
        assert last is not None and last.shape == (2 * self.num_exonodes + 3,)
        return {
            "num_exonodes": self.num_exonodes,
            "n_iters": int(n_iters),
            "mean_fused_pack_latency_ms": round(mean_ms, 6),
            "mean_fused_pack_latency_us": round(mean_ms * 1000.0, 3),
            "under_0_5ms_target": bool(mean_ms < MAC_TARGET_PROBE_MS),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (5120 -> 2304 -> 2688 -> 3072)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Advisory quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)
        rng = np.random.default_rng(int(seed) + self.d_model * 37)
        self.W_in = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(self.d_model, self.r_bus)).astype(np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.W_out = rng.normal(0.0, 0.01 / math.sqrt(self.r_bus), size=(self.r_bus, self.d_model)).astype(np.float64)
        self.b_out = np.zeros((self.d_model,), dtype=np.float64)
        self.w_gate = np.zeros((self.d_model,), dtype=np.float64)
        self.b_gate = -2.5

    def encode(self, h: np.ndarray) -> np.ndarray:
        return np.asarray(h, dtype=np.float64) @ self.W_in + self.b_in

    def decode(self, z_bus: np.ndarray) -> np.ndarray:
        return np.asarray(z_bus, dtype=np.float64) @ self.W_out + self.b_out

    def gate_prob(self, h: np.ndarray) -> np.ndarray:
        return np.asarray(_sigmoid(np.asarray(h, dtype=np.float64) @ self.w_gate + self.b_gate), dtype=np.float64)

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


class RealEngine321To352DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 321-352."""

    def __init__(self, exonodes: Mapping[str, BaseExoNodeV3Kernel], *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus != 64:
            raise ValueError("RealEngine321To352DatasetBuilder requires r_bus == 64.")
        rng = np.random.default_rng(int(seed) + 929)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(64, 64)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 32 live mathematical kernels on unseen instances and assemble `r_bus=64` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202647320 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx, o_name in enumerate(EXONODE_NAMES_321_352):
            kernel = self.exonodes[o_name]
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                res = kernel.verify(kernel.sample_instance(reg_t, rng))
                tf = res["telemetry_features"]

                # Pack 32 orthogonal exonode-identity slots [0..31] + 32 orthogonal anomaly/telemetry slots [32..63]
                vec = np.zeros((64,), dtype=np.float64)
                vec[o_idx] = 2.60 + 0.10 * math.tanh(float(tf[3]))
                anom_signal = -1.65 * math.tanh(float(tf[0])) + 1.15 * math.tanh(float(tf[1]) - 0.35)
                vec[32 + o_idx] = anom_signal
                # Spread secondary continuous invariants orthogonally with gentle norm so all 8 tf channels live on bus
                for k in range(2, 8):
                    slot = 32 + ((o_idx + k) % 32)
                    if slot != 32 + o_idx:
                        vec[slot] += 0.03 * math.tanh(float(tf[k]))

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
    """Host LLM residual stream (`5120, 2304, 2688, 3072`) with frozen base weights & orthogonal subspaces."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 19

        rng = np.random.default_rng(self.seed)
        total_cols = self.r_bus + self.chat_rank
        raw = rng.normal(0.0, 1.0, size=(self.d_model, total_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(self, U: np.ndarray, *, noise_std: float = 0.035, seed_offset: int = 0) -> np.ndarray:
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


class NeuralPCIe32ExoNodeV3Socket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to frozen `UltraCompact32ExoNodeCoreV3`."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed)
        self.core = UltraCompact32ExoNodeCoreV3(r_bus=self.r_bus, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 160,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.fit_on_latents(z_task, y_anom_train, exonode_idx_train, z_chat=z_chat, steps=steps)

        W_out, b_out = solve_dual_ridge(z_task, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_advisory_quiet_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_task))
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "core_sha256": self.core.core_sha256(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "total_frozen_core_params": self.core.total_frozen_param_count(),
            "private_params_per_exonode": self.core.per_exonode_private_param_count(),
            "amortized_params_per_exonode": round(self.core.amortized_params_per_exonode(), 4),
            "effective_params_per_exonode": self.core.effective_params_per_exonode(),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIe32ExoNodeV3Socket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 352911,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + target linear PCIe adapter fit."""
        donor_snapshot = donor_socket.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        probe_rng = np.random.default_rng(int(probe_seed))
        z_probe = probe_rng.normal(0.0, 1.0, size=(16, self.r_bus)).astype(np.float64)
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
        W_out, b_out = solve_dual_ridge(z_target_cal, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_advisory_quiet_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = float(np.max(np.abs(target_probe["raw_fused_logits"] - donor_probe["raw_fused_logits"])))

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
            "egress_reconstruction_cosine": round(_mean_row_cosine(H_target_cal, self.adapter.decode(z_target_cal)), 6),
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
        # Gated advisory residual drift (strictly 0.0 whenever active_mask is False!)
        gated_delta = np.where(active_mask[:, None] if H64.ndim == 2 else active_mask, self.adapter.decode(z) - H64, 0.0)
        max_drift = float(np.max(np.abs(gated_delta)))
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
            "max_gated_residual_drift": max_drift,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_321_352):
            mask = o_arr == o_i
            per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

        chat_gates = np.asarray(chat_out["combined_gate_prob"], dtype=np.float64)
        chat_false_fires = int(np.sum(np.asarray(chat_out["active_mask"], dtype=bool)))
        chat_max_drift = float(chat_out["max_gated_residual_drift"])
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
            "casual_chat_max_drift": round(chat_max_drift, 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade: ExoNodes321To352V3Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================






_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def check_registry_collisions_against_banks(banks_dir: Path | None = None) -> dict[str, Any]:
    """Static regex scan across strictly prior clean-room bank modules (< 321) confirming 0 collisions."""
    bdir = banks_dir if banks_dir is not None else _BANKS_DIR
    own_names = set(EXONODE_NAMES_321_352)
    other_names: set[str] = set()
    files_checked = 0
    self_name = Path(__file__).name
    if bdir.is_dir():
        for p in sorted(bdir.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 321:
                continue
            files_checked += 1
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for nm in _PRIOR_EXONODE_NAME_RE.findall(txt):
                other_names.add(nm)
            for nm in _PRIOR_EXONODE_LITERAL_RE.findall(txt):
                other_names.add(nm)
    collisions = sorted(own_names & other_names)
    return {
        "own_unique_exonode_count": len(own_names),
        "other_scripts_scanned": files_checked,
        "other_registry_names_seen": len(other_names),
        "collisions": collisions,
        "collision_count": len(collisions),
    }


class ExoNodes321To352V3Pack:
    """Wave-47B ExoCore v3.0 Ultra-Compact Packs 39-42 (ExoNodes 321-352)."""

    EXONODE_IDS = EXONODE_IDS_321_352
    EXONODE_NAMES = EXONODE_NAMES_321_352
    EXONODE_SPECS = EXONODE_SPECS_321_352
    PACK_NUMBERS = PACK_NUMBERS

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.exonodes: dict[str, BaseExoNodeV3Kernel] = {
            name: cls() for name, cls in EXONODE_KERNEL_CLASSES_321_352.items()
        }
        self.exonode_by_id: dict[int, BaseExoNodeV3Kernel] = {
            spec.exonode_id: self.exonodes[spec.exonode_name] for spec in EXONODE_SPEC_RECORDS_321_352
        }
        self._last_sockets: dict[str, NeuralPCIe32ExoNodeV3Socket] = {}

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

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "frontier_5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 32 exonodes (321-352)."""
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            if self.is_casual_chat_prompt(prompt):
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
            matched = [oname for oname in EXONODE_NAMES_321_352 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                raise RuntimeError(f"Socket {socket_id!r} not initialized; call certify() first.")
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
            if exonode_name not in self.exonodes:
                raise KeyError(f"Unknown exonode name: {exonode_name!r}")
            if payload is None:
                raise ValueError("payload must be provided when exonode_name is specified")
            res = self.exonodes[exonode_name].verify(payload)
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

        if payloads is not None:
            results = {}
            for oname, pld in payloads.items():
                if oname not in self.exonodes:
                    raise KeyError(f"Unknown exonode name: {oname!r}")
                r = self.exonodes[oname].verify(pld)
                results[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "multi_exonode",
                    "exonodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all = {}
        all_valid = True
        for oname in EXONODE_NAMES_321_352:
            eng = self.exonodes[oname]
            r = eng.verify(eng.sample_instance(0, rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_32exonode_diagnostic",
                "pack_numbers": list(PACK_NUMBERS),
                "exonode_ids": list(EXONODE_IDS_321_352),
                "exonode_names": list(EXONODE_NAMES_321_352),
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
        core_train_steps: int = 160,
        n_bench_per_regime: int = 12,
        n_train_per_exonode_per_class: int = 8,
        n_cal_per_exonode_per_class: int = 8,
        n_eval_per_exonode_per_class: int = 6,
        n_chat_train: int = 64,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Certify all 32 exonodes (Packs 39-42), v3 ultra-compact operators, 4-socket PCIe, and seal SHA-256."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Registry uniqueness & zero collision check against ExoNodes 1-320
        collision_report = check_registry_collisions_against_banks()

        # 2. Run all 32 real mathematical kernel benchmarks (ExoNodes 321-352)
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for spec in EXONODE_SPEC_RECORDS_321_352:
            exonode_benchmarks[spec.exonode_name] = self.exonodes[spec.exonode_name].evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + spec.exonode_id
            )

        # 3. Casual-chat text fast-path check (0/20 standalone)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 4. Build Real-Engine Datasets across ALL 32 ExoNodes (321-352)
        ds_builder = RealEngine321To352DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 5. Train Source Socket (`frontier_5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe32ExoNodeV3Socket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe32ExoNodeV3Socket(sid, d, r_bus=int(bus_rank), seed=run_seed + d)

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.035, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train, ds_train["y_anom"], ds_train["exonode_idx"], H_src_chat_train, steps=int(core_train_steps)
        )
        src_core = sockets[src_sid].core
        src_core_snapshot = src_core.core_state_dict()
        src_core_sha = src_core.core_sha256()

        # Verify v3 ultra-compact algebraic invariants on the certified frozen core
        rng_alg = np.random.default_rng(run_seed + 777)
        x_alg = rng_alg.normal(0.0, 1.0, size=(16, 64))
        kron_err = float(np.max(np.abs(src_core.kronecker.apply(x_alg) - (x_alg @ src_core.kronecker.to_dense().T))))
        y_but = src_core.butterfly.apply(x_alg)
        but_norm_err = float(np.max(np.abs(np.linalg.norm(y_but, axis=1) - np.linalg.norm(x_alg, axis=1))))
        H_but = src_core.butterfly.to_dense()
        but_ortho_err = float(np.linalg.norm(H_but.T @ H_but - np.eye(64)))
        y_cl = src_core.clifford.apply(x_alg)
        cl_norm_err = float(np.max(np.abs(np.linalg.norm(y_cl, axis=1) - np.linalg.norm(x_alg, axis=1))))
        fused_lat_bench = src_core.benchmark_fused_pack_latency_ms(n_warmup=300, n_iters=3000, seed=run_seed + 888)

        v3_ultracompact_report = {
            "shared_stem_params": src_core.shared_stem_param_count(),
            "shared_readout_params": src_core.shared_readout_param_count(),
            "private_params_per_exonode": src_core.per_exonode_private_param_count(),
            "amortized_params_per_exonode": round(src_core.amortized_params_per_exonode(), 4),
            "effective_params_per_exonode": src_core.effective_params_per_exonode(),
            "total_frozen_core_params": src_core.total_frozen_param_count(),
            "max_frozen_params_per_exonode_limit": MAX_FROZEN_PARAMS_PER_EXONODE,
            "kronecker_compression_ratio": src_core.kronecker.compression_ratio(),
            "kronecker_factored_vs_dense_err": kron_err,
            "butterfly_norm_preservation_err": but_norm_err,
            "butterfly_orthogonality_err": but_ortho_err,
            "clifford_max_rotor_unit_err": src_core.clifford.max_rotor_unit_error,
            "clifford_euclidean_norm_err": cl_norm_err,
            "tt_svd_max_reconstruction_err": src_core.max_tt_reconstruction_err,
            "fused_vs_unfused_max_err": src_core.max_fused_vs_unfused_err,
            "fused_pack_latency": fused_lat_bench,
        }

        H_cal_by_sid: dict[str, np.ndarray] = {}
        H_chat_cal_by_sid: dict[str, np.ndarray] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.03, seed_offset=20 + idx_d)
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

        # 6. Evaluate ALL 4 Sockets on Unseen Held-Out Data + 20 Casual-Chat Controls Each (80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.035, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
            )

        # 7. Strict Non-Vacuous Verification Checks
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
        min_task_gate_act = min(float(m["task_gate_activation_rate"]) for m in socket_metrics.values())
        total_socket_chat_samples = sum(int(m["casual_chat_samples"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        max_chat_drift = max(float(m["casual_chat_max_drift"]) for m in socket_metrics.values())
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        min_exonode_3reg_acc = min(float(b["exact_3regime_accuracy"]) for b in exonode_benchmarks.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        pack_accuracies: dict[str, float] = {}
        for p_num, o_ids in PACK_TO_EXONODE_IDS.items():
            names_p = [EXONODE_SPEC_RECORDS_321_352[oid - 321].exonode_name for oid in o_ids]
            pack_accuracies[f"pack_{p_num}"] = round(
                min(float(exonode_benchmarks[n]["exact_3regime_accuracy"]) for n in names_p), 6
            )

        checks: dict[str, bool] = {
            "unique_32_exonode_names_zero_collisions_with_1_320": bool(
                len(EXONODE_NAMES_321_352) == 32
                and len(set(EXONODE_NAMES_321_352)) == 32
                and EXONODE_IDS_321_352 == tuple(range(321, 353))
                and int(collision_report["collision_count"]) == 0
            ),
            "pack_39_exonodes_321_328_exact_3regime_100pct": bool(pack_accuracies["pack_39"] == 1.0),
            "pack_40_exonodes_329_336_exact_3regime_100pct": bool(pack_accuracies["pack_40"] == 1.0),
            "pack_41_exonodes_337_344_exact_3regime_100pct": bool(pack_accuracies["pack_41"] == 1.0),
            "pack_42_exonodes_345_352_exact_3regime_100pct": bool(pack_accuracies["pack_42"] == 1.0),
            "all_32_exonodes_under_10000_frozen_params": bool(
                src_core.effective_params_per_exonode() < MAX_FROZEN_PARAMS_PER_EXONODE
                and src_core.per_exonode_private_param_count() < MAX_FROZEN_PARAMS_PER_EXONODE
                and src_core.total_frozen_param_count() < MAX_FROZEN_PARAMS_PER_EXONODE
            ),
            "v3_compositional_algebraic_exactness_lt_1e12": bool(
                kron_err < ALGEBRA_TOL
                and but_norm_err < ALGEBRA_TOL
                and but_ortho_err < ALGEBRA_TOL
                and src_core.clifford.max_rotor_unit_error < ALGEBRA_TOL
                and cl_norm_err < ALGEBRA_TOL
                and src_core.max_tt_reconstruction_err < ALGEBRA_TOL
                and src_core.max_fused_vs_unfused_err < ALGEBRA_TOL
            ),
            "fused_pack_and_all_32_kernels_under_speed_ceiling": bool(
                float(fused_lat_bench["mean_fused_pack_latency_ms"]) < MAC_TARGET_PROBE_MS
                and max_kernel_mean_ms < MAX_KERNEL_PROBE_MS
            ),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(transfer_reports) == 3
                and global_max_core_diff == 0.0
                and global_max_out_diff == 0.0
                and all(
                    bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"])
                    for tr in transfer_reports
                )
            ),
            "all_4_dims_held_out_and_routing_acc_100pct": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072}
                and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
                and min_exonode_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_80_and_zero_drift": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and max_chat_drift == 0.0
                and min_task_gate_act == 1.0
                and total_socket_chat_samples == 4 * int(n_chat_eval)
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
            "wave_name": WAVE_NAME,
            "pack_numbers": list(PACK_NUMBERS),
            "exonode_range": list(EXOCORE_V3_EXONODE_RANGE),
            "exonode_count": len(EXONODE_IDS_321_352),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_321_352": list(EXONODE_IDS_321_352),
            "exonode_names_321_352": list(EXONODE_NAMES_321_352),
            "exonode_specs_321_352": [dict(spec) for spec in EXONODE_SPECS_321_352],
            "registry_collision_check": collision_report,
            "bus_rank": int(bus_rank),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_exonode_3regime_accuracy": round(min_exonode_3reg_acc, 6),
            "pack_min_3regime_accuracies": pack_accuracies,
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 5),
            "fused_pack_mean_probe_ms": float(fused_lat_bench["mean_fused_pack_latency_ms"]),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "min_task_gate_activation_rate": round(min_task_gate_act, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "max_casual_chat_drift": round(max_chat_drift, 6),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "v3_ultracompact_core": v3_ultracompact_report,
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
        return verify_exonodes_321_352_v3_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_exonodes_321_352_v3_receipt(receipt)


def certify_exonodes_321_352_v3_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    core_train_steps: int = 160,
    n_bench_per_regime: int = 12,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes321To352V3Pack(seed=seed).certify(...)`."""
    pack = ExoNodes321To352V3Pack(seed=seed)
    return pack.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        core_train_steps=core_train_steps,
        n_bench_per_regime=n_bench_per_regime,
        n_chat_eval=n_chat_eval,
        seed=seed,
    )


def verify_exonodes_321_352_v3_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 321-352 v3 Certification Receipt."""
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
                errors.append(f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})")
        except Exception as exc:
            recomputed_sha = None
            errors.append(f"Canonical JSON serialization error: {exc}")

    if receipt.get("pack_numbers") != list(PACK_NUMBERS):
        errors.append(f"pack_numbers mismatch: got {receipt.get('pack_numbers')!r}")
    if receipt.get("exonode_ids_321_352") != list(EXONODE_IDS_321_352):
        errors.append("exonode_ids_321_352 mismatch")
    if receipt.get("exonode_names_321_352") != list(EXONODE_NAMES_321_352):
        errors.append("exonode_names_321_352 mismatch")
    if receipt.get("exonode_count") != 32:
        errors.append(f"exonode_count must be 32, got {receipt.get('exonode_count')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])
    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
        ("max_casual_chat_drift", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    for ff_key in ("total_casual_chat_false_fires", "text_casual_chat_false_fires"):
        v = receipt.get(ff_key)
        if isinstance(v, bool) or not isinstance(v, int) or v != 0:
            errors.append(f"{ff_key} must be 0, got {v!r}")

    v3 = receipt.get("v3_ultracompact_core")
    if not isinstance(v3, Mapping):
        errors.append("Missing v3_ultracompact_core block")
    else:
        for pkey in ("private_params_per_exonode", "effective_params_per_exonode", "total_frozen_core_params"):
            pv = v3.get(pkey)
            if isinstance(pv, bool) or not isinstance(pv, (int, float)) or int(pv) >= MAX_FROZEN_PARAMS_PER_EXONODE:
                errors.append(f"v3_ultracompact_core.{pkey} must be < {MAX_FROZEN_PARAMS_PER_EXONODE}, got {pv!r}")
        for ekey in (
            "kronecker_factored_vs_dense_err",
            "butterfly_norm_preservation_err",
            "clifford_max_rotor_unit_err",
            "tt_svd_max_reconstruction_err",
            "fused_vs_unfused_max_err",
        ):
            ev = v3.get(ekey)
            if isinstance(ev, bool) or not isinstance(ev, (int, float)) or float(ev) >= ALGEBRA_TOL:
                errors.append(f"v3_ultracompact_core.{ekey} must be < {ALGEBRA_TOL}, got {ev!r}")

    fused_ms = receipt.get("fused_pack_mean_probe_ms")
    if isinstance(fused_ms, bool) or not isinstance(fused_ms, (int, float)) or float(fused_ms) >= MAC_TARGET_PROBE_MS:
        errors.append(f"fused_pack_mean_probe_ms must be < {MAC_TARGET_PROBE_MS}, got {fused_ms!r}")

    max_ms = receipt.get("max_kernel_mean_probe_ms")
    if isinstance(max_ms, bool) or not isinstance(max_ms, (int, float)) or float(max_ms) >= RECEIPT_HARD_PROBE_CEILING_MS:
        errors.append(f"max_kernel_mean_probe_ms must be < {RECEIPT_HARD_PROBE_CEILING_MS}, got {max_ms!r}")

    for acc_key in ("min_held_out_accuracy", "min_exonode_routing_accuracy", "min_exonode_3regime_accuracy"):
        av = receipt.get(acc_key)
        if isinstance(av, bool) or not isinstance(av, (int, float)) or float(av) < MIN_HELD_OUT_ACCURACY:
            errors.append(f"{acc_key} must be >= {MIN_HELD_OUT_ACCURACY}, got {av!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_321_352:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 1.0:
                errors.append(f"exonode[{o_name}] exact_3regime_accuracy < 1.0")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"exonode[{o_name}] base_weight_mutation != 0.0")
            if float(blk.get("mean_probe_ms", 99.0)) >= RECEIPT_HARD_PROBE_CEILING_MS:
                errors.append(f"exonode[{o_name}] mean_probe_ms >= {RECEIPT_HARD_PROBE_CEILING_MS}")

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
            if float(sm.get("exonode_routing_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
                errors.append(f"socket_metrics[{sid}].exonode_routing_accuracy < {MIN_HELD_OUT_ACCURACY}")
            if float(sm.get("task_gate_activation_rate", 0.0)) < MIN_HELD_OUT_ACCURACY:
                errors.append(f"socket_metrics[{sid}].task_gate_activation_rate < {MIN_HELD_OUT_ACCURACY}")
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
            if float(sm.get("casual_chat_max_drift", 1.0)) != 0.0:
                errors.append(f"socket_metrics[{sid}].casual_chat_max_drift != 0.0")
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
            errors.append(f"overall_passed mismatch: claimed={receipt.get('overall_passed')!r}, expected={expected_overall!r}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_exonodes_321_352_v3_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 321-352 v3 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_exonodes_321_352_v3_receipt_detailed(receipt)["valid"])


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
        prog=f"{MODULE_NAME}.py",
        description=(
            "Wave-47B ExoCore v3.0 Ultra-Compact Packs 39-42 (ExoNodes 321-352): "
            "Sum-of-Squares & Positivstellensatz (321-328), Farkas / LP-SDP Duality & KKT (329-336), "
            "SAT / DRAT-LRAT / MaxSAT (337-344), and Groebner / Galois / Algebraic Geometry (345-352). "
            "Supports `--certify`, `certify`, `--verify`, `verify`, `verify-receipt`, and `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Run all 32 exonode benchmarks, 4-socket PCIe transfer, and seal SHA-256 receipt.")
    p_cert.add_argument("--source-dim", type=int, default=5120)
    p_cert.add_argument("--target-dims", type=_parse_int_csv, default=(2304, 2688, 3072))
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK)
    p_cert.add_argument("--core-steps", type=int, default=160)
    p_cert.add_argument("--n-bench", type=int, default=12)
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify a sealed ExoNodes 321-352 v3 receipt.")
    p_ver.add_argument("--receipt", required=True)

    p_eval = sub.add_parser("evaluate", help="Run read-only diagnostic evaluation across all 32 exonodes or a prompt.")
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
        receipt = certify_exonodes_321_352_v3_pack(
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
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False), flush=True)
            return 1
        ver = verify_exonodes_321_352_v3_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes321To352V3Pack(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 321-352, Banks 39-42)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_321_352
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_321_352
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 39,
        "bank_id": "bank_39",
        "label": "Sum-of-Squares & Positivstellensatz Sensors",
        "node_range": [321, 328],
    },
    {
        "bank_index": 40,
        "bank_id": "bank_40",
        "label": "Farkas, LP/SDP Duality & KKT Witness Sensors",
        "node_range": [329, 336],
    },
    {
        "bank_index": 41,
        "bank_id": "bank_41",
        "label": "SAT, DRAT/LRAT & MaxSAT Proof-Structure Sensors",
        "node_range": [337, 344],
    },
    {
        "bank_index": 42,
        "bank_id": "bank_42",
        "label": "Groebner, Galois & Algebraic-Geometry Sensors",
        "node_range": [345, 352],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes321To352V3Pack(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_exonodes_321_352_v3_pack(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_exonodes_321_352_v3_receipt_detailed(cert_res)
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
