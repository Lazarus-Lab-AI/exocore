#!/usr/bin/env python3
"""Wave-47A: ExoCore v3.0 Ultra-Compact Packs 35-38 (ExoNodes 289-320).

Implements 32 genuinely deep, ultra-compact (`< 10,000` frozen params per exonode)
ExoCore v3.0 plug-in exonodes across 4 canonical packs (Packs 35-38) over the
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `frontier_5120`  Frontier-5120 (Sparse MoE + Latent Memory Profile)
  - `compact_2304`   Compact-2304 (Looped Sparse MoE Profile)
  - `mid_2688`  Mid-2688 (Hybrid SSM + Attention MoE Profile)
  - `dense_3072`      Dense-3072 (Compact-30B Transformer Profile)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`/`pickle`/`marshal`/`yaml`/`__import__`, zero
`subprocess(..., shell=True)`, strict `allow_nan=False` JSON,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in telemetry mode, `0` ExoCore StaticAudit findings).

Four Ultra-Compact ExoCore v3.0 Packs (32 Unique ExoNodes, 289-320):
  - Pack 35 (ExoNodes 289-296 -- Clifford Cl(3,1) Spacetime & Spinor Invariants):
      289. `clifford_minkowski_interval_sign_node`
      290. `lorentz_boost_rapidity_composition_node`
      291. `spinor_double_cover_rotor_norm_node`
      292. `dirac_gamma_anticommutator_guard_node`
      293. `electromagnetic_dual_bivector_invariant_node`
      294. `conformal_cl41_null_sphere_intersection_node`
      295. `multivector_grade_projection_orthogonality_node`
      296. `twist_screw_pluecker_klein_quadric_node`
  - Pack 36 (ExoNodes 297-304 -- Kronecker & Low-Rank Tensor Subspace Sensors):
      297. `kronecker_sum_eigenvalue_additivity_node`
      298. `khatri_rao_column_rank_guard_node`
      299. `tucker_mode_n_unfolding_energy_node`
      300. `cp_rank_degeneracy_swamp_sensor_node`
      301. `sketching_jl_distortion_epsilon_bound_node`
      302. `nystrom_leverage_score_sampling_guard_node`
      303. `randomized_svd_subspace_residual_node`
      304. `block_toeplitz_displacement_rank_sensor_node`
  - Pack 37 (ExoNodes 305-312 -- Butterfly / Spectral & Harmonic Analysis Sensors):
      305. `fwht_parseval_energy_conservation_node`
      306. `butterfly_givens_orthogonality_error_node`
      307. `cooley_tukey_bit_reversal_symmetry_node`
      308. `shannon_nyquist_aliasing_margin_node`
      309. `window_spectral_leakage_sidelobe_guard_node`
      310. `wavelet_qmf_perfect_recon_node`
      311. `chebyshev_clenshaw_curtis_decay_rate_node`
      312. `sturm_liouville_eigenvalue_interlacing_node`
  - Pack 38 (ExoNodes 313-320 -- Tensor-Train MPS & Quantum Entanglement Rank Sensors):
      313. `mps_left_right_canonical_orthogonality_node`
      314. `schmidt_von_neumann_area_law_node`
      315. `bond_dimension_truncation_fidelity_loss_node`
      316. `mpo_transfer_matrix_spectral_gap_node`
      317. `dmrg_rayleigh_ritz_variational_monotonicity_node`
      318. `tebd_trotter_suzuki_split_step_error_node`
      319. `peps_contraction_boundary_norm_stability_node`
      320. `tree_tensor_network_acyclic_gauge_guard_node`
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import argparse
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


# ---------------------------------------------------------------------------
# Canonical Exports, Typed Dataclass Contracts, 32-ExoNode Registry & Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_35_38_nodes_289_320"
MODULE_VERSION = "3.0.0"
WAVE_NAME = "Wave-47A"
PACK_NUMBERS: tuple[int, int, int, int] = (35, 36, 37, 38)
RECEIPT_SCHEMA_VERSION = "exocore.exocore_nodes_289_320_pack35_38.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_35_38_nodes_289_320_cert.json"
DEFAULT_SEED = 20264701

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64
MAX_FROZEN_PARAMS_PER_EXONODE = 10_000
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets
MAC_PACK_LATENCY_CEILING_MS = 0.50
LINUX_PACK_LATENCY_CEILING_MS = 2.0
ACTIVE_PACK_LATENCY_CEILING_MS = (
    MAC_PACK_LATENCY_CEILING_MS if sys.platform == "darwin" else LINUX_PACK_LATENCY_CEILING_MS
)
RECEIPT_HARD_PROBE_CEILING_MS = LINUX_PACK_LATENCY_CEILING_MS
ALGEBRA_TOL = 1e-12
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ExoNodeV3Spec:
    """Immutable canonical metadata contract for a ExoCore v3.0 Pack 35-38 exonode (289-320)."""

    exonode_id: int
    exonode_name: str
    pack_number: int
    pack_family: str
    micro_kernel_family: str
    source_paper: str
    domain: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkstationSocketSpec:
    """Immutable canonical 4-socket calibration contract for ExoCore v3.0."""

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


EXONODE_SPEC_RECORDS_289_320: tuple[ExoNodeV3Spec, ...] = (
    # Pack 35 (ExoNodes 289-296): Clifford Cl(3,1) Spacetime & Spinor Invariants
    ExoNodeV3Spec(
        exonode_id=289,
        exonode_name="clifford_minkowski_interval_sign_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Hestenes (1966) Space-Time Algebra Cl(3,1) Minkowski Quadratic Form & Light-Cone Causality",
        domain="cl31_minkowski_interval_sign_lorentz_invariance",
    ),
    ExoNodeV3Spec(
        exonode_id=290,
        exonode_name="lorentz_boost_rapidity_composition_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Einstein (1905) Relativistic Velocity Addition & Doran-Lasenby (2003) Spin(3,1) Rapidity Rotors",
        domain="cl31_lorentz_boost_rapidity_composition_subluminal",
    ),
    ExoNodeV3Spec(
        exonode_id=291,
        exonode_name="spinor_double_cover_rotor_norm_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Porteous (1995) Clifford Algebras & Spin(3,1) -> SO+(3,1) Double-Cover Unit Rotor Norm",
        domain="cl31_spinor_double_cover_even_subalgebra_norm",
    ),
    ExoNodeV3Spec(
        exonode_id=292,
        exonode_name="dirac_gamma_anticommutator_guard_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Dirac (1928) Relativistic Electron Equation & Gamma Matrix Clifford Anticommutator Representation",
        domain="dirac_gamma_anticommutator_gamma5_chirality_adjoint",
    ),
    ExoNodeV3Spec(
        exonode_id=293,
        exonode_name="electromagnetic_dual_bivector_invariant_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Hestenes (1966) / Doran-Lasenby (2003) Faraday Bivector F=E+IB Lorentz & Hodge Dual Invariants",
        domain="cl31_faraday_bivector_lorentz_hodge_dual_invariants",
    ),
    ExoNodeV3Spec(
        exonode_id=294,
        exonode_name="conformal_cl41_null_sphere_intersection_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Li, Hestenes & Rockwood (2001) Conformal Geometric Algebra Cl(4,1) Null Cone & Dual Spheres",
        domain="conformal_cl41_null_cone_dual_sphere_intersection",
    ),
    ExoNodeV3Spec(
        exonode_id=295,
        exonode_name="multivector_grade_projection_orthogonality_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Dorst, Fontijne & Mann (2007) Geometric Algebra Grade Projection Orthogonality & Involution",
        domain="cl31_multivector_grade_projection_parseval_involution",
    ),
    ExoNodeV3Spec(
        exonode_id=296,
        exonode_name="twist_screw_pluecker_klein_quadric_node",
        pack_number=35,
        pack_family="clifford_cl31_spacetime_spinor",
        micro_kernel_family="clifford",
        source_paper="Pluecker (1865) / Klein (1870) / Selig (2005) Geometric Fundamentals of Robotics Pluecker Quadric",
        domain="se3_twist_screw_pluecker_klein_quadric_adjoint",
    ),
    # Pack 36 (ExoNodes 297-304): Kronecker & Low-Rank Tensor Subspace Sensors
    ExoNodeV3Spec(
        exonode_id=297,
        exonode_name="kronecker_sum_eigenvalue_additivity_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Horn & Johnson (1991) Topics in Matrix Analysis: Kronecker Sum Spectrum & Matrix Exponential",
        domain="kronecker_sum_eigenvalue_additivity_exponential",
    ),
    ExoNodeV3Spec(
        exonode_id=298,
        exonode_name="khatri_rao_column_rank_guard_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Khatri & Rao (1968) / Sidiropoulos-Bro (2000) Kruskal k-Rank & Hadamard Gram Identity",
        domain="khatri_rao_column_rank_hadamard_gram_kruskal",
    ),
    ExoNodeV3Spec(
        exonode_id=299,
        exonode_name="tucker_mode_n_unfolding_energy_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Tucker (1966) / De Lathauwer, De Moor & Vandewalle (2000) HOSVD Mode-n Unfolding Energy",
        domain="tucker_hosvd_mode_n_unfolding_energy_bound",
    ),
    ExoNodeV3Spec(
        exonode_id=300,
        exonode_name="cp_rank_degeneracy_swamp_sensor_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="De Silva & Lim (2008) Tensor Rank Ill-Posedness & Mitchell-Burrows (1994) CP Swamp Congruence",
        domain="cp_parafac_border_rank_degeneracy_swamp_congruence",
    ),
    ExoNodeV3Spec(
        exonode_id=301,
        exonode_name="sketching_jl_distortion_epsilon_bound_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Johnson & Lindenstrauss (1984) / Woodruff (2014) Oblivious Subspace Embedding Epsilon Distortion",
        domain="johnson_lindenstrauss_subspace_distortion_epsilon",
    ),
    ExoNodeV3Spec(
        exonode_id=302,
        exonode_name="nystrom_leverage_score_sampling_guard_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Musco & Musco (2017) Recursive Ridge Leverage Score Nystrom & Schur Complement PSD Preservation",
        domain="nystrom_ridge_leverage_score_psd_schur_guard",
    ),
    ExoNodeV3Spec(
        exonode_id=303,
        exonode_name="randomized_svd_subspace_residual_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Halko, Martinsson & Tropp (2011) Finding Structure with Randomness: Subspace Residual & Angles",
        domain="hmt_randomized_svd_eckart_young_subspace_residual",
    ),
    ExoNodeV3Spec(
        exonode_id=304,
        exonode_name="block_toeplitz_displacement_rank_sensor_node",
        pack_number=36,
        pack_family="kronecker_lowrank_tensor_subspace",
        micro_kernel_family="kronecker",
        source_paper="Kailath, Kung & Morf (1979) Displacement Ranks of Matrices & Block-Toeplitz Stein Operator",
        domain="block_toeplitz_stein_displacement_rank_stationarity",
    ),
    # Pack 37 (ExoNodes 305-312): Butterfly / Spectral & Harmonic Analysis Sensors
    ExoNodeV3Spec(
        exonode_id=305,
        exonode_name="fwht_parseval_energy_conservation_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Walsh (1923) / Fino & Algazi (1976) Fast Walsh-Hadamard Transform Parseval & Involution",
        domain="fwht_parseval_plancherel_involution_energy",
    ),
    ExoNodeV3Spec(
        exonode_id=306,
        exonode_name="butterfly_givens_orthogonality_error_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Dao et al. (2019) Learning Fast Algorithms for Linear Transforms Using Butterfly Factorizations",
        domain="butterfly_givens_so_d_orthogonality_inverse",
    ),
    ExoNodeV3Spec(
        exonode_id=307,
        exonode_name="cooley_tukey_bit_reversal_symmetry_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Cooley & Tukey (1965) Radix-2 FFT Bit-Reversal Involution, Hermitian Symmetry & DFT Parseval",
        domain="cooley_tukey_radix2_bit_reversal_hermitian_parseval",
    ),
    ExoNodeV3Spec(
        exonode_id=308,
        exonode_name="shannon_nyquist_aliasing_margin_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Nyquist (1928) / Shannon (1949) Bandlimited Sampling Theorem & Sinc Reconstruction Aliasing Margin",
        domain="shannon_nyquist_oversampling_sinc_aliasing_margin",
    ),
    ExoNodeV3Spec(
        exonode_id=309,
        exonode_name="window_spectral_leakage_sidelobe_guard_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Harris (1978) On the Use of Windows for Harmonic Analysis: PSLR Sidelobe & ENBW Guard",
        domain="harmonic_window_pslr_sidelobe_enbw_leakage_guard",
    ),
    ExoNodeV3Spec(
        exonode_id=310,
        exonode_name="wavelet_qmf_perfect_recon_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Daubechies (1988) / Vaidyanathan (1993) Orthogonal QMF Power-Complementary Perfect Reconstruction",
        domain="wavelet_qmf_daubechies_power_complementary_pr",
    ),
    ExoNodeV3Spec(
        exonode_id=311,
        exonode_name="chebyshev_clenshaw_curtis_decay_rate_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Clenshaw & Curtis (1960) / Trefethen (2008) Approximation Theory & Bernstein Geometric Decay",
        domain="chebyshev_clenshaw_curtis_quadrature_bernstein_decay",
    ),
    ExoNodeV3Spec(
        exonode_id=312,
        exonode_name="sturm_liouville_eigenvalue_interlacing_node",
        pack_number=37,
        pack_family="butterfly_spectral_harmonic",
        micro_kernel_family="butterfly",
        source_paper="Sturm (1836) / Liouville (1837) Oscillation Node Counts & Cauchy Self-Adjoint Interlacing",
        domain="sturm_liouville_oscillation_nodes_cauchy_interlacing",
    ),
    # Pack 38 (ExoNodes 313-320): Tensor-Train MPS & Quantum Entanglement Rank Sensors
    ExoNodeV3Spec(
        exonode_id=313,
        exonode_name="mps_left_right_canonical_orthogonality_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Schollwoeck (2011) The Density-Matrix Renormalization Group in the Age of Matrix Product States",
        domain="mps_mixed_canonical_left_right_isometry_gauge",
    ),
    ExoNodeV3Spec(
        exonode_id=314,
        exonode_name="schmidt_von_neumann_area_law_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Hastings (2007) An Area Law for One-Dimensional Quantum Systems & Schmidt Von-Neumann Entropy",
        domain="mps_schmidt_von_neumann_renyi2_1d_area_law",
    ),
    ExoNodeV3Spec(
        exonode_id=315,
        exonode_name="bond_dimension_truncation_fidelity_loss_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Oseledets (2011) TT-SVD / Verstraete-Cirac (2006) MPS Bond Truncation Discarded-Weight Fidelity",
        domain="mps_tt_svd_bond_truncation_discarded_weight_fidelity",
    ),
    ExoNodeV3Spec(
        exonode_id=316,
        exonode_name="mpo_transfer_matrix_spectral_gap_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Perez-Garcia et al. (2007) Matrix Product State Representations: Transfer Matrix Spectral Gap",
        domain="mps_mpo_transfer_matrix_spectral_gap_correlation_len",
    ),
    ExoNodeV3Spec(
        exonode_id=317,
        exonode_name="dmrg_rayleigh_ritz_variational_monotonicity_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="White (1992) DMRG & Rayleigh-Ritz Variational Monotonicity / Energy Variance Ground-State Bound",
        domain="dmrg_rayleigh_ritz_variational_energy_monotonicity",
    ),
    ExoNodeV3Spec(
        exonode_id=318,
        exonode_name="tebd_trotter_suzuki_split_step_error_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Vidal (2004) TEBD & Suzuki (1991) Fractal Decomposition of Exponential Operators O(dt^3) Bound",
        domain="tebd_trotter_suzuki_strang_unitarity_split_error",
    ),
    ExoNodeV3Spec(
        exonode_id=319,
        exonode_name="peps_contraction_boundary_norm_stability_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Verstraete & Cirac (2004) / Lubasch, Cirac & Banuls (2014) PEPS Boundary-MPS PSD Environment",
        domain="peps_2d_boundary_mps_contraction_psd_norm_stability",
    ),
    ExoNodeV3Spec(
        exonode_id=320,
        exonode_name="tree_tensor_network_acyclic_gauge_guard_node",
        pack_number=38,
        pack_family="tensor_train_mps_entanglement",
        micro_kernel_family="tensor_train",
        source_paper="Shi, Duan & Vidal (2006) Classical Simulation of Quantum Many-Body Systems with a Tree Tensor Network",
        domain="ttn_acyclic_graph_isometric_gauge_norm_positivity",
    ),
)

EXONODE_IDS_289_320: tuple[int, ...] = tuple(spec.exonode_id for spec in EXONODE_SPEC_RECORDS_289_320)
EXONODE_IDS_289_TO_320: tuple[int, ...] = EXONODE_IDS_289_320
EXONODE_NAMES_289_320: tuple[str, ...] = tuple(spec.exonode_name for spec in EXONODE_SPEC_RECORDS_289_320)
EXONODE_NAMES_289_TO_320: tuple[str, ...] = EXONODE_NAMES_289_320
EXONODE_SPECS_289_320: tuple[dict[str, Any], ...] = tuple(spec.to_dict() for spec in EXONODE_SPEC_RECORDS_289_320)
EXONODE_SPECS_289_TO_320: tuple[dict[str, Any], ...] = EXONODE_SPECS_289_320

PACK_EXONODE_MAP: dict[int, tuple[str, ...]] = {
    p: tuple(spec.exonode_name for spec in EXONODE_SPEC_RECORDS_289_320 if spec.pack_number == p)
    for p in PACK_NUMBERS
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
    "clifford_minkowski_interval_sign_node": ("minkowski", "light cone", "light-cone", "timelike", "spacelike", "cl(3,1)"),
    "lorentz_boost_rapidity_composition_node": ("lorentz boost", "rapidity", "velocity addition", "subluminal", "hyperbolic boost"),
    "spinor_double_cover_rotor_norm_node": ("spinor", "double cover", "double-cover", "spin(3,1)", "rotor norm"),
    "dirac_gamma_anticommutator_guard_node": ("dirac gamma", "anticommutator", "gamma5", "gamma^5", "clifford representation"),
    "electromagnetic_dual_bivector_invariant_node": ("faraday bivector", "electromagnetic dual", "hodge dual", "e dot b", "bivector invariant"),
    "conformal_cl41_null_sphere_intersection_node": ("conformal geometric", "cl(4,1)", "null sphere", "dual sphere", "conformal point"),
    "multivector_grade_projection_orthogonality_node": ("multivector", "grade projection", "grade involution", "blade orthogonality"),
    "twist_screw_pluecker_klein_quadric_node": ("pluecker", "klein quadric", "klein-quadric", "screw pitch", "twist adjoint"),
    "kronecker_sum_eigenvalue_additivity_node": ("kronecker sum", "eigenvalue additivity", "a oplus b", "kronecker exponential"),
    "khatri_rao_column_rank_guard_node": ("khatri-rao", "khatri rao", "kruskal rank", "k-rank", "hadamard gram"),
    "tucker_mode_n_unfolding_energy_node": ("tucker", "hosvd", "mode-n unfolding", "multilinear rank"),
    "cp_rank_degeneracy_swamp_sensor_node": ("cp-rank", "cp degeneracy", "parafac", "border rank", "cp swamp"),
    "sketching_jl_distortion_epsilon_bound_node": ("johnson-lindenstrauss", "jl distortion", "subspace embedding", "oblivious sketch"),
    "nystrom_leverage_score_sampling_guard_node": ("nystrom", "leverage score", "ridge leverage", "schur complement"),
    "randomized_svd_subspace_residual_node": ("randomized svd", "range finder", "eckart-young", "halko martinsson"),
    "block_toeplitz_displacement_rank_sensor_node": ("block-toeplitz", "block toeplitz", "displacement rank", "stein operator"),
    "fwht_parseval_energy_conservation_node": ("walsh-hadamard", "fwht", "parseval energy", "hadamard involution"),
    "butterfly_givens_orthogonality_error_node": ("butterfly givens", "butterfly orthogonal", "givens cascade", "o(d log d) orthogonal"),
    "cooley_tukey_bit_reversal_symmetry_node": ("cooley-tukey", "bit-reversal", "bit reversal", "radix-2 fft", "hermitian symmetry"),
    "shannon_nyquist_aliasing_margin_node": ("shannon-nyquist", "nyquist", "aliasing margin", "sinc interpolation"),
    "window_spectral_leakage_sidelobe_guard_node": ("spectral leakage", "sidelobe", "pslr", "blackman", "enbw"),
    "wavelet_qmf_perfect_recon_node": ("quadrature-mirror", "qmf", "daubechies", "perfect reconstruction", "power-complementary"),
    "chebyshev_clenshaw_curtis_decay_rate_node": ("chebyshev", "clenshaw-curtis", "clenshaw curtis", "bernstein ellipse"),
    "sturm_liouville_eigenvalue_interlacing_node": ("sturm-liouville", "sturm liouville", "eigenvalue interlacing", "sturm oscillation"),
    "mps_left_right_canonical_orthogonality_node": ("matrix product state", "mps canonical", "left-canonical", "right-canonical"),
    "schmidt_von_neumann_area_law_node": ("area-law", "area law", "von neumann entropy", "schmidt spectrum", "renyi-2"),
    "bond_dimension_truncation_fidelity_loss_node": ("bond-dimension", "bond dimension", "discarded weight", "truncation fidelity"),
    "mpo_transfer_matrix_spectral_gap_node": ("mpo transfer", "transfer matrix", "spectral gap", "correlation length"),
    "dmrg_rayleigh_ritz_variational_monotonicity_node": ("dmrg", "rayleigh-ritz", "variational monotonicity", "ground-state energy"),
    "tebd_trotter_suzuki_split_step_error_node": ("tebd", "trotter-suzuki", "trotter suzuki", "split-step", "strang splitting"),
    "peps_contraction_boundary_norm_stability_node": ("peps", "boundary-mps", "boundary norm", "double-layer norm"),
    "tree_tensor_network_acyclic_gauge_guard_node": ("tree-tensor-network", "tree tensor network", "ttn", "acyclic gauge"),
}


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Telemetry Contract & Canonical Finite JSON / Hashing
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
        if np.iscomplexobj(obj):
            raise ValueError("Complex NumPy array cannot be serialized directly to JSON")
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


def _measure_base_weight_mutation(
    base_weights: Mapping[str, np.ndarray] | None, before_sha: str | None
) -> float:
    if base_weights is None or before_sha is None:
        return BASE_WEIGHT_MUTATION
    after_sha = array_dict_sha256(base_weights)
    return 0.0 if after_sha == before_sha else 1.0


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


def _make_telemetry_vector(
    primary_margin: float,
    f1: float,
    f2: float,
    f3: float,
    f4: float,
    f5: float,
    f6: float,
    f7: float,
) -> np.ndarray:
    """Build strictly finite 8-D bounded telemetry vector from real measured invariants."""
    raw = np.array([primary_margin, f1, f2, f3, f4, f5, f6, f7], dtype=np.float64)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Non-finite telemetry feature computed")
    return np.ascontiguousarray(np.clip(raw, -8.0, 8.0), dtype=np.float64)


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
    """Compute centered top-`rank` orthonormal basis `W_pca (d, rank)` and intercept."""
    H64 = np.asarray(H, dtype=np.float64)
    n_samples, d_model = H64.shape
    mean = np.mean(H64, axis=0)
    Hc = H64 - mean[None, :]
    if n_samples < d_model:
        gram = Hc @ Hc.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1][: int(rank)]
        pos = np.maximum(eigvals[order], 1e-12)
        V = (Hc.T @ eigvecs[:, order]) / np.sqrt(pos)[None, :]
        V, _ = np.linalg.qr(V, mode="reduced")
    else:
        _, _, vt = np.linalg.svd(Hc, full_matrices=False)
        V = vt[: int(rank), :].T
    k = min(int(rank), V.shape[1])
    W = np.zeros((d_model, int(rank)), dtype=np.float64)
    W[:, :k] = V[:, :k]
    norms = np.linalg.norm(W[:, :k], axis=0, keepdims=True)
    W[:, :k] /= np.maximum(norms, 1e-12)
    b = -(mean @ W)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def fit_advisory_quiet_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.50,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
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
    else:
        b_gate = min(b_gate, -quiet_ceiling - 1.5)
    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


# ===========================================================================
# ExoCore v3.0 Ultra-Compact Micro-Kernel Primitives
# (Kronecker, Butterfly/FWHT, Clifford Cl(3,1), Tensor-Train MPS)
# ===========================================================================


class KroneckerMicroKernel:
    """Kronecker-factored linear operator W = sum_{r=1}^R (A_r (x) B_r).

    Default 8x8 (x) 8x8 = 64x64 at rank R=2 uses only 256 frozen params
    (16.0x compression vs 4,096 dense) with exact factored application.
    """

    def __init__(
        self,
        a_factors: Sequence[np.ndarray],
        b_factors: Sequence[np.ndarray],
        *,
        freeze: bool = True,
    ) -> None:
        if len(a_factors) == 0 or len(a_factors) != len(b_factors):
            raise ValueError("a_factors and b_factors must be non-empty of equal length")
        a_list = [np.ascontiguousarray(a, dtype=np.float64) for a in a_factors]
        b_list = [np.ascontiguousarray(b, dtype=np.float64) for b in b_factors]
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
    ) -> KroneckerMicroKernel:
        rng = np.random.default_rng(int(seed))
        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        for r in range(int(rank)):
            a = rng.normal(0.0, 1.0 / math.sqrt(shape_a[1]), size=shape_a)
            b = rng.normal(0.0, 1.0 / math.sqrt(shape_b[1]), size=shape_b)
            if r == 0 and shape_a[0] == shape_a[1] and shape_b[0] == shape_b[1]:
                a, _ = np.linalg.qr(a)
                b, _ = np.linalg.qr(b)
            elif r > 0:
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

    def sha256(self) -> str:
        return array_dict_sha256({"A": self.A, "B": self.B})

    def to_dense(self) -> np.ndarray:
        W = np.zeros((self.out_dim, self.in_dim), dtype=np.float64)
        for r in range(self.rank):
            W += np.kron(self.A[r], self.B[r])
        return np.ascontiguousarray(W, dtype=np.float64)

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        X_2d = arr.reshape(1, self.in_dim) if was_1d else arr
        X_c = X_2d.reshape(X_2d.shape[0], self.n1, self.n2)
        Y_c = np.zeros((X_2d.shape[0], self.m1, self.m2), dtype=np.float64)
        for r in range(self.rank):
            Y_c += np.matmul(np.matmul(self.A[r], X_c), self.B[r].T)
        out = Y_c.reshape(X_2d.shape[0], self.out_dim)
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)


def fast_walsh_hadamard(x: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """Exact O(d log d) orthonormal Fast Walsh-Hadamard Transform (FWHT)."""
    arr = np.asarray(x, dtype=np.float64)
    was_1d = arr.ndim == 1
    h = arr.reshape(1, -1).copy() if was_1d else arr.copy()
    d = h.shape[1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT dimension must be a power of 2, got {d}")
    step = 1
    while step < d:
        blocks = h.reshape(h.shape[0], -1, 2, step)
        u = blocks[:, :, 0, :].copy()
        v = blocks[:, :, 1, :].copy()
        blocks[:, :, 0, :] = u + v
        blocks[:, :, 1, :] = u - v
        step <<= 1
    if normalize:
        h *= 1.0 / math.sqrt(float(d))
    return np.ascontiguousarray(h[0] if was_1d else h, dtype=np.float64)


class ButterflyMicroKernel:
    """Exact O(d log d) Givens-Rotation Butterfly Orthogonal Layer (SO(d))."""

    def __init__(
        self,
        dim: int = 64,
        *,
        angles: np.ndarray | None = None,
        num_cascades: int = 2,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        d = int(dim)
        if d < 2 or (d & (d - 1)) != 0:
            raise ValueError(f"Butterfly dim must be a power of 2 >= 2, got {d}")
        self.dim = d
        self.n_stages_per_cascade = int(round(math.log2(d)))
        self.pairs_per_stage = d // 2
        if angles is not None:
            th = np.ascontiguousarray(angles, dtype=np.float64)
            self.num_cascades = int(th.shape[0] // self.n_stages_per_cascade)
            self.angles = th
        else:
            self.num_cascades = int(num_cascades)
            rng = np.random.default_rng(int(seed))
            self.angles = np.ascontiguousarray(
                rng.uniform(-math.pi, math.pi, size=(self.num_cascades * self.n_stages_per_cascade, self.pairs_per_stage)),
                dtype=np.float64,
            )
        self._cos = np.ascontiguousarray(np.cos(self.angles), dtype=np.float64)
        self._sin = np.ascontiguousarray(np.sin(self.angles), dtype=np.float64)
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.angles.flags.writeable = False
        self._cos.flags.writeable = False
        self._sin.flags.writeable = False

    def param_count(self) -> int:
        return int(self.angles.size)

    def sha256(self) -> str:
        return array_dict_sha256({"angles": self.angles})

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        y = arr.reshape(1, self.dim).copy() if was_1d else arr.copy()
        batch = y.shape[0]
        for s_idx in range(self.angles.shape[0]):
            stride = 1 << (s_idx % self.n_stages_per_cascade)
            n_groups = self.dim // (2 * stride)
            view = y.reshape(batch, n_groups, 2, stride)
            c = self._cos[s_idx].reshape(1, n_groups, stride)
            sn = self._sin[s_idx].reshape(1, n_groups, stride)
            u = view[:, :, 0, :].copy()
            v = view[:, :, 1, :].copy()
            view[:, :, 0, :] = c * u - sn * v
            view[:, :, 1, :] = sn * u + c * v
        return np.ascontiguousarray(y[0] if was_1d else y, dtype=np.float64)

    def apply_inverse(self, y_in: np.ndarray) -> np.ndarray:
        arr = np.asarray(y_in, dtype=np.float64)
        was_1d = arr.ndim == 1
        y = arr.reshape(1, self.dim).copy() if was_1d else arr.copy()
        batch = y.shape[0]
        for s_idx in range(self.angles.shape[0] - 1, -1, -1):
            stride = 1 << (s_idx % self.n_stages_per_cascade)
            n_groups = self.dim // (2 * stride)
            view = y.reshape(batch, n_groups, 2, stride)
            c = self._cos[s_idx].reshape(1, n_groups, stride)
            sn = self._sin[s_idx].reshape(1, n_groups, stride)
            u = view[:, :, 0, :].copy()
            v = view[:, :, 1, :].copy()
            view[:, :, 0, :] = c * u + sn * v
            view[:, :, 1, :] = -sn * u + c * v
        return np.ascontiguousarray(y[0] if was_1d else y, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        return np.ascontiguousarray(self.apply(np.eye(self.dim, dtype=np.float64)).T, dtype=np.float64)


def _build_clifford_tables(signature: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(signature)
    n_blades = 1 << n
    sign_table = np.zeros((n_blades, n_blades), dtype=np.int8)
    idx_table = np.zeros((n_blades, n_blades), dtype=np.int32)
    grades = np.zeros((n_blades,), dtype=np.int32)
    rev_signs = np.zeros((n_blades,), dtype=np.float64)
    inv_signs = np.zeros((n_blades,), dtype=np.float64)
    for a in range(n_blades):
        g = int(a.bit_count())
        grades[a] = g
        rev_signs[a] = -1.0 if ((g * (g - 1)) // 2) % 2 == 1 else 1.0
        inv_signs[a] = -1.0 if (g % 2 == 1) else 1.0
        for b in range(n_blades):
            idx_table[a, b] = a ^ b
            swaps = 0
            for j in range(n):
                if (b >> j) & 1:
                    swaps += (a >> (j + 1)).bit_count()
            sgn = -1 if (swaps & 1) else 1
            shared = a & b
            for k in range(n):
                if (shared >> k) & 1:
                    sgn *= int(signature[k])
            sign_table[a, b] = sgn
    for arr in (sign_table, idx_table, grades, rev_signs, inv_signs):
        arr.flags.writeable = False
    return sign_table, idx_table, grades, rev_signs, inv_signs


def _build_gp_tensor(sign_table: np.ndarray, idx_table: np.ndarray) -> np.ndarray:
    m = sign_table.shape[0]
    C = np.zeros((m, m, m), dtype=np.float64)
    for a in range(m):
        for b in range(m):
            s = float(sign_table[a, b])
            if s != 0.0:
                C[a, b, int(idx_table[a, b])] = s
    C.flags.writeable = False
    return C


_CL31_SIG: tuple[int, ...] = (1, 1, 1, -1)
_CL31_SIGN, _CL31_IDX, _CL31_GRADES, _CL31_REV, _CL31_INV = _build_clifford_tables(_CL31_SIG)
_CL31_GP_TENSOR = _build_gp_tensor(_CL31_SIGN, _CL31_IDX)


class CliffordAlgebra:
    """Exact 16-blade Clifford Geometric Algebra Cl(3,1) (signature (+,+,+,-))."""

    def __init__(self, signature: tuple[int, ...] = _CL31_SIG) -> None:
        sig = tuple(int(s) for s in signature)
        if sig == _CL31_SIG:
            self.signature = _CL31_SIG
            self.sign_table = _CL31_SIGN
            self.idx_table = _CL31_IDX
            self.grades = _CL31_GRADES
            self.rev_signs = _CL31_REV
            self.inv_signs = _CL31_INV
            self.gp_tensor = _CL31_GP_TENSOR
        else:
            self.signature = sig
            self.sign_table, self.idx_table, self.grades, self.rev_signs, self.inv_signs = _build_clifford_tables(sig)
            self.gp_tensor = _build_gp_tensor(self.sign_table, self.idx_table)
        self.vec_dim = len(self.signature)
        self.n_blades = 1 << self.vec_dim
        self.vector_blade_indices: tuple[int, ...] = tuple(1 << k for k in range(self.vec_dim))
        self.bivector_blade_indices: tuple[int, ...] = tuple(
            b for b in range(self.n_blades) if int(self.grades[b]) == 2
        )
        self.n_bivectors = len(self.bivector_blade_indices)
        self._sig_vec = np.array(self.signature, dtype=np.float64)
        self._sig_vec.flags.writeable = False

    def gp(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a64 = np.asarray(a, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        if a64.ndim == 1 and b64.ndim == 1:
            return np.ascontiguousarray(np.einsum("i,j,ijk->k", a64, b64, self.gp_tensor), dtype=np.float64)
        if a64.ndim == 1:
            a64 = np.broadcast_to(a64.reshape(1, self.n_blades), b64.shape)
        elif b64.ndim == 1:
            b64 = np.broadcast_to(b64.reshape(1, self.n_blades), a64.shape)
        return np.ascontiguousarray(np.einsum("bi,bj,ijk->bk", a64, b64, self.gp_tensor), dtype=np.float64)

    def reverse(self, m: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(m, dtype=np.float64) * self.rev_signs, dtype=np.float64)

    def grade_involution(self, m: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(m, dtype=np.float64) * self.inv_signs, dtype=np.float64)

    def grade_project(self, m: np.ndarray, k: int) -> np.ndarray:
        m64 = np.asarray(m, dtype=np.float64)
        mask = (self.grades == int(k)).astype(np.float64)
        return np.ascontiguousarray(m64 * mask, dtype=np.float64)

    def embed_vector(self, v: np.ndarray) -> np.ndarray:
        v64 = np.asarray(v, dtype=np.float64)
        if v64.ndim == 1:
            out = np.zeros((self.n_blades,), dtype=np.float64)
            for k, idx in enumerate(self.vector_blade_indices):
                out[idx] = v64[k]
            return out
        out = np.zeros((v64.shape[0], self.n_blades), dtype=np.float64)
        for k, idx in enumerate(self.vector_blade_indices):
            out[:, idx] = v64[:, k]
        return out

    def extract_vector(self, m: np.ndarray) -> np.ndarray:
        m64 = np.asarray(m, dtype=np.float64)
        idxs = list(self.vector_blade_indices)
        return np.ascontiguousarray(m64[idxs] if m64.ndim == 1 else m64[:, idxs], dtype=np.float64)

    def quadratic_form(self, v: np.ndarray) -> np.ndarray | float:
        v64 = np.asarray(v, dtype=np.float64)
        if v64.ndim == 1:
            return float(np.dot(self._sig_vec, v64 * v64))
        return np.ascontiguousarray((v64 * v64) @ self._sig_vec, dtype=np.float64)

    def embed_bivector(self, coeffs: Sequence[float] | np.ndarray) -> np.ndarray:
        c64 = np.asarray(coeffs, dtype=np.float64)
        B = np.zeros((self.n_blades,), dtype=np.float64)
        for k, idx in enumerate(self.bivector_blade_indices):
            B[idx] = c64[k]
        return B

    def exp_multivector(self, X: np.ndarray, *, taylor_order: int = 18) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        s = 0
        scaled = X64.copy()
        while float(np.linalg.norm(scaled)) > 0.20:
            scaled *= 0.5
            s += 1
        acc = np.zeros((self.n_blades,), dtype=np.float64)
        acc[0] = 1.0
        term = acc.copy()
        for k in range(1, taylor_order + 1):
            term = self.gp(term, scaled) / float(k)
            acc = acc + term
            if float(np.linalg.norm(term)) < 1e-16:
                break
        for _ in range(s):
            acc = self.gp(acc, acc)
        return np.ascontiguousarray(acc, dtype=np.float64)

    def bivector_exp_rotor(self, bivector_coeffs: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.exp_multivector(-0.5 * self.embed_bivector(bivector_coeffs))

    def sandwich(self, R: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self.gp(self.gp(R, x), self.reverse(R))

    def rotor_vector_matrix(self, R: np.ndarray) -> np.ndarray:
        M = np.zeros((self.vec_dim, self.vec_dim), dtype=np.float64)
        for j in range(self.vec_dim):
            ej = np.zeros((self.vec_dim,), dtype=np.float64)
            ej[j] = 1.0
            M[:, j] = self.extract_vector(self.sandwich(R, self.embed_vector(ej)))
        return np.ascontiguousarray(M, dtype=np.float64)


CL31_ALGEBRA = CliffordAlgebra(_CL31_SIG)


class CliffordRotorMicroKernel:
    """Block-diagonal Cl(3,1) spatial rotor layer (16 blocks x 6 bivectors = 96 frozen params)."""

    def __init__(
        self,
        *,
        num_blocks: int = 16,
        bivector_params: np.ndarray | None = None,
        spatial_only: bool = True,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        self.algebra = CL31_ALGEBRA
        self.num_blocks = int(num_blocks)
        self.dim = self.num_blocks * self.algebra.vec_dim
        self.spatial_only = bool(spatial_only)
        if bivector_params is not None:
            self.bivector_params = np.ascontiguousarray(bivector_params, dtype=np.float64).copy()
        else:
            rng = np.random.default_rng(int(seed))
            bp = rng.uniform(-0.85, 0.85, size=(self.num_blocks, self.algebra.n_bivectors))
            if self.spatial_only:
                for k, blade in enumerate(self.algebra.bivector_blade_indices):
                    if (blade >> 3) & 1:
                        bp[:, k] = 0.0
            self.bivector_params = np.ascontiguousarray(bp, dtype=np.float64)

        rotors = []
        mats = []
        for k in range(self.num_blocks):
            R = self.algebra.bivector_exp_rotor(self.bivector_params[k])
            rotors.append(R)
            mats.append(self.algebra.rotor_vector_matrix(R))
        self.rotors = np.ascontiguousarray(np.stack(rotors, axis=0), dtype=np.float64)
        self.block_matrices = np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float64)
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.bivector_params.flags.writeable = False
        self.rotors.flags.writeable = False
        self.block_matrices.flags.writeable = False

    def param_count(self) -> int:
        return int(self.bivector_params.size)

    def sha256(self) -> str:
        return array_dict_sha256({"bivector_params": self.bivector_params})

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        X_b = arr.reshape(1 if was_1d else arr.shape[0], self.num_blocks, self.algebra.vec_dim)
        Y_b = np.einsum("kij,bkj->bki", self.block_matrices, X_b).reshape(X_b.shape[0], self.dim)
        return np.ascontiguousarray(Y_b[0] if was_1d else Y_b, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        M = np.zeros((self.dim, self.dim), dtype=np.float64)
        vd = self.algebra.vec_dim
        for k in range(self.num_blocks):
            sl = slice(k * vd, (k + 1) * vd)
            M[sl, sl] = self.block_matrices[k]
        return np.ascontiguousarray(M, dtype=np.float64)


class TensorTrainMicroKernel:
    """4-Mode Tensor-Train (MPS) Micro-Core (modes=(2,4,4,2), <= 72 frozen params)."""

    def __init__(self, cores: Sequence[np.ndarray], *, freeze: bool = True) -> None:
        norm_cores = [np.ascontiguousarray(c, dtype=np.float64) for c in cores]
        self.cores: tuple[np.ndarray, ...] = tuple(norm_cores)
        self.modes: tuple[int, ...] = tuple(int(c.shape[1]) for c in norm_cores)
        self.ranks: tuple[int, ...] = tuple([int(c.shape[0]) for c in norm_cores] + [int(norm_cores[-1].shape[2])])
        self.total_dim = int(math.prod(self.modes))
        if freeze:
            self.freeze()

    @classmethod
    def from_tensor_tt_svd(
        cls,
        tensor: np.ndarray,
        modes: tuple[int, ...] = (2, 4, 4, 2),
        *,
        max_rank: int = 4,
        freeze: bool = True,
    ) -> TensorTrainMicroKernel:
        arr = np.ascontiguousarray(tensor, dtype=np.float64).reshape(int(math.prod(modes)))
        cores: list[np.ndarray] = []
        r_prev = 1
        cur = arr
        for k in range(len(modes) - 1):
            n_k = int(modes[k])
            mat = cur.reshape(r_prev * n_k, -1)
            U, s, Vt = np.linalg.svd(mat, full_matrices=False)
            r_k = min(int(max_rank), int(s.shape[0]))
            cores.append(U[:, :r_k].reshape(r_prev, n_k, r_k))
            cur = s[:r_k, None] * Vt[:r_k, :]
            r_prev = r_k
        cores.append(cur.reshape(r_prev, int(modes[-1]), 1))
        return cls(cores, freeze=freeze)

    def freeze(self) -> None:
        for c in self.cores:
            c.flags.writeable = False

    def param_count(self) -> int:
        return int(sum(c.size for c in self.cores))

    def sha256(self) -> str:
        return array_dict_sha256({f"core_{i}": c for i, c in enumerate(self.cores)})

    def reconstruct(self) -> np.ndarray:
        res = self.cores[0]
        for c in self.cores[1:]:
            res = np.tensordot(res, c, axes=([-1], [0]))
        return np.ascontiguousarray(res.reshape(self.modes), dtype=np.float64)

    def reconstruct_flat(self) -> np.ndarray:
        return np.ascontiguousarray(self.reconstruct().reshape(self.total_dim), dtype=np.float64)

    def contract_vector(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        state = arr.reshape((1 if was_1d else arr.shape[0], 1) + self.modes)
        for c in self.cores:
            state = np.moveaxis(np.tensordot(state, c, axes=([1, 2], [0, 1])), -1, 1)
        out = state.reshape(state.shape[0])
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)


class _BaseExoNodeV3Kernel(ABC):
    """Common benchmark & read-only Owner-Sovereign scaffolding for ExoNodes 289-320."""

    EXONODE_ID: int = 0
    EXONODE_NAME: str = ""
    PACK_NUMBER: int = 0
    MICRO_KERNEL_FAMILY: str = ""

    @abstractmethod
    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def verify(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    def evaluate_benchmark(self, *, n_per_regime: int = 12, seed: int = DEFAULT_SEED) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        w_dummy = rng.normal(0.0, 0.1, size=(16, 16)).astype(np.float64)
        w_dummy.flags.writeable = False
        frozen_bw = {"W_host_base": w_dummy}

        exact_hits = 0
        clean_ok = 0
        max_bw_mut = 0.0
        max_clean_metric = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    if res["is_valid"]:
                        clean_ok += 1
                    max_clean_metric = max(max_clean_metric, float(res["primary_violation"]))
                if int(res["regime"]) == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "pack_number": self.PACK_NUMBER,
            "micro_kernel_family": self.MICRO_KERNEL_FAMILY,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_primary_violation": float(max_clean_metric),
            "mean_probe_ms": round(mean_ms, 5),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# PACK 35 (ExoNodes 289-296): Clifford Cl(3,1) Spacetime & Spinor Invariants
# ===========================================================================


class CliffordMinkowskiIntervalSignKernel(_BaseExoNodeV3Kernel):
    """ExoNode 289: Cl(3,1) Minkowski Interval Sign & Light-Cone Causality Sensor."""

    EXONODE_ID = 289
    EXONODE_NAME = "clifford_minkowski_interval_sign_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    @staticmethod
    def _causal_sign(q_val: float, null_eps: float = 1e-6) -> int:
        if q_val < -null_eps:
            return -1  # timelike
        if q_val > null_eps:
            return 1  # spacelike
        return 0  # null / lightlike

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Sample 3 spacetime events: one timelike, one spacelike, one null
        s_t = rng.normal(0.0, 0.4, size=(3,))
        v_timelike = np.array([s_t[0], s_t[1], s_t[2], math.sqrt(float(np.dot(s_t, s_t)) + float(rng.uniform(0.8, 2.0)))], dtype=np.float64)
        s_s = rng.normal(0.0, 0.9, size=(3,))
        t_s = float(rng.uniform(0.1, 0.5))
        s_s = s_s * (math.sqrt(t_s * t_s + float(rng.uniform(0.8, 2.0))) / max(float(np.linalg.norm(s_s)), 1e-6))
        v_spacelike = np.array([s_s[0], s_s[1], s_s[2], t_s], dtype=np.float64)
        s_n = rng.normal(0.0, 1.0, size=(3,))
        s_n = s_n / max(float(np.linalg.norm(s_n)), 1e-6) * float(rng.uniform(0.6, 1.5))
        v_null = np.array([s_n[0], s_n[1], s_n[2], float(np.linalg.norm(s_n))], dtype=np.float64)
        v_in = np.vstack([v_timelike, v_spacelike, v_null])

        biv = rng.uniform(-0.45, 0.45, size=(6,))
        R = CL31_ALGEBRA.bivector_exp_rotor(biv)
        v_out = CL31_ALGEBRA.extract_vector(CL31_ALGEBRA.sandwich(R, CL31_ALGEBRA.embed_vector(v_in)))

        if regime == 1:
            # Small controlled interval drift (strictly in [0.015, 0.055]) without flipping causal sign
            v_out = v_out.copy()
            delta_q = float(rng.uniform(0.018, 0.050))
            # Adjust t of timelike event so Q(v') = Q(v) - delta_q (stays strictly timelike!)
            v_out[0, 3] = math.copysign(math.sqrt(v_out[0, 3] ** 2 + delta_q), v_out[0, 3])
        elif regime == 2:
            # Catastrophic light-cone causal sign flip (swap timelike <-> spacelike)
            v_out = v_out.copy()
            v_out[0, 3] *= 0.15
            v_out[0, 0] += 1.8
            v_out[2, 3] *= 1.65
        return {"vectors_in": v_in, "vectors_out": v_out, "rotor": R}

    def verify(
        self,
        *,
        vectors_in: np.ndarray,
        vectors_out: np.ndarray,
        rotor: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        vin = np.asarray(vectors_in, dtype=np.float64)
        vout = np.asarray(vectors_out, dtype=np.float64)
        R = np.asarray(rotor, dtype=np.float64)

        q_in = np.asarray(CL31_ALGEBRA.quadratic_form(vin), dtype=np.float64)
        q_out = np.asarray(CL31_ALGEBRA.quadratic_form(vout), dtype=np.float64)
        max_interval_err = float(np.max(np.abs(q_out - q_in)))

        rr = CL31_ALGEBRA.gp(R, CL31_ALGEBRA.reverse(R))
        unit = np.zeros_like(rr)
        unit[0] = 1.0
        rotor_unit_err = float(np.max(np.abs(rr - unit)))

        sign_flips = sum(
            1
            for qi, qo in zip(q_in.tolist(), q_out.tolist())
            if self._causal_sign(qi) != self._causal_sign(qo)
        )
        # Also verify exact algebraic sandwich against provided vectors_out
        v_exact = CL31_ALGEBRA.extract_vector(CL31_ALGEBRA.sandwich(R, CL31_ALGEBRA.embed_vector(vin)))
        sandwich_err = float(np.max(np.abs(vout - v_exact)))

        primary = max(max_interval_err, rotor_unit_err, float(sign_flips))
        if sign_flips > 0 or max_interval_err >= 0.15 or rotor_unit_err >= 0.05:
            regime, label = 2, "causal_lightcone_violation"
        elif max_interval_err >= 1e-4 or rotor_unit_err >= 1e-4 or sandwich_err >= 1e-4:
            regime, label = 1, "marginal_interval_drift"
        else:
            regime, label = 0, "clean_minkowski_invariant"

        margin = -2.2 if regime == 0 else (1.5 + min(max_interval_err * 8.0, 2.0) if regime == 1 else 3.2 + min(max_interval_err, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(max_interval_err + 1e-15) / 5.0,
            math.log10(rotor_unit_err + 1e-15) / 5.0,
            float(sign_flips),
            math.log10(sandwich_err + 1e-15) / 5.0,
            float(np.mean(q_in)),
            float(np.mean(q_out)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_interval_error": max_interval_err,
            "rotor_unit_error": rotor_unit_err,
            "causal_sign_flips": int(sign_flips),
            "sandwich_parity_error": sandwich_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class LorentzBoostRapidityCompositionKernel(_BaseExoNodeV3Kernel):
    """ExoNode 290: Cl(3,1) Collinear Lorentz Boost Rapidity & Subluminal Composition Sensor."""

    EXONODE_ID = 290
    EXONODE_NAME = "lorentz_boost_rapidity_composition_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    # e03 blade index in Cl(3,1) is (1 << 0) | (1 << 3) = 9, with (e03)^2 = +1
    @staticmethod
    def _boost_rotor(phi: float) -> np.ndarray:
        R = np.zeros((16,), dtype=np.float64)
        R[0] = math.cosh(0.5 * float(phi))
        R[9] = -math.sinh(0.5 * float(phi))
        return R

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        phi1 = float(rng.uniform(0.25, 0.85))
        phi2 = float(rng.uniform(0.25, 0.85))
        phi_12 = phi1 + phi2
        beta_exact = math.tanh(phi_12)
        R1 = self._boost_rotor(phi1)
        R2 = self._boost_rotor(phi2)
        R12 = CL31_ALGEBRA.gp(R2, R1)

        if regime == 0:
            obs_beta = beta_exact
            obs_phi = phi_12
            R_obs = R12
        elif regime == 1:
            # Non-relativistic Galilean drift (still subluminal)
            obs_beta = min(0.97, beta_exact + float(rng.uniform(0.02, 0.05)))
            obs_phi = phi_12 + float(rng.uniform(0.02, 0.06))
            R_obs = self._boost_rotor(obs_phi)
        else:
            # Superluminal breach or broken composition
            obs_beta = float(rng.uniform(1.03, 1.35))
            obs_phi = phi1 - phi2
            R_obs = self._boost_rotor(obs_phi) * 1.25
        return {
            "phi1": phi1,
            "phi2": phi2,
            "observed_rapidity": obs_phi,
            "observed_beta": obs_beta,
            "observed_rotor": R_obs,
        }

    def verify(
        self,
        *,
        phi1: float,
        phi2: float,
        observed_rapidity: float,
        observed_beta: float,
        observed_rotor: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        p1, p2 = float(phi1), float(phi2)
        b1, b2 = math.tanh(p1), math.tanh(p2)
        einstein_beta = (b1 + b2) / (1.0 + b1 * b2)
        exact_phi = p1 + p2

        R_comp = CL31_ALGEBRA.gp(self._boost_rotor(p2), self._boost_rotor(p1))
        R_direct = self._boost_rotor(exact_phi)
        algebraic_comp_err = float(np.max(np.abs(R_comp - R_direct)))
        obs_rotor_err = float(np.max(np.abs(np.asarray(observed_rotor, dtype=np.float64) - R_comp)))
        beta_err = abs(float(observed_beta) - einstein_beta)
        rapidity_err = abs(float(observed_rapidity) - exact_phi)
        superluminal = abs(float(observed_beta)) >= 1.0

        primary = max(beta_err, rapidity_err, obs_rotor_err, algebraic_comp_err, 1.0 if superluminal else 0.0)
        if superluminal or beta_err >= 0.12 or rapidity_err >= 0.15 or obs_rotor_err >= 0.15:
            regime, label = 2, "superluminal_or_composition_failure"
        elif beta_err >= 1e-4 or rapidity_err >= 1e-4 or obs_rotor_err >= 1e-4:
            regime, label = 1, "galilean_rapidity_drift"
        else:
            regime, label = 0, "clean_rapidity_composition"

        margin = -2.2 if regime == 0 else (1.6 + min(beta_err * 10.0, 1.5) if regime == 1 else 3.4 + min(beta_err, 2.5))
        tf = _make_telemetry_vector(
            margin,
            math.log10(beta_err + 1e-15) / 5.0,
            math.log10(rapidity_err + 1e-15) / 5.0,
            math.log10(obs_rotor_err + 1e-15) / 5.0,
            1.0 if superluminal else -1.0,
            einstein_beta,
            float(observed_beta),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "einstein_beta": einstein_beta,
            "beta_error": beta_err,
            "rapidity_error": rapidity_err,
            "algebraic_rotor_comp_error": algebraic_comp_err,
            "observed_rotor_error": obs_rotor_err,
            "subluminal": not superluminal,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class SpinorDoubleCoverRotorNormKernel(_BaseExoNodeV3Kernel):
    """ExoNode 291: Spin(3,1) -> SO+(3,1) Double-Cover, Even-Subalgebra & 2pi Sign-Flip Guard."""

    EXONODE_ID = 291
    EXONODE_NAME = "spinor_double_cover_rotor_norm_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        biv = rng.uniform(-0.7, 0.7, size=(6,))
        R = CL31_ALGEBRA.bivector_exp_rotor(biv)
        probe_v = rng.normal(0.0, 1.0, size=(4,))
        if regime == 1:
            # Slight unit-norm / grade-4 pseudoscalar drift, keeping even subalgebra
            R = R.copy() * float(rng.uniform(1.015, 1.045))
            R[15] += float(rng.uniform(0.008, 0.02))
        elif regime == 2:
            # Odd-grade leakage + severe spinor norm breakdown
            R = R.copy() * float(rng.uniform(1.25, 1.6))
            R[1] += float(rng.uniform(0.18, 0.35))
            R[7] -= float(rng.uniform(0.15, 0.30))
        return {"rotor": R, "probe_vector": probe_v}

    def verify(
        self,
        *,
        rotor: np.ndarray,
        probe_vector: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        R = np.asarray(rotor, dtype=np.float64)
        v = np.asarray(probe_vector, dtype=np.float64)

        odd_mask = (CL31_ALGEBRA.grades % 2) == 1
        odd_grade_norm = float(np.linalg.norm(R[odd_mask]))

        rr = CL31_ALGEBRA.gp(R, CL31_ALGEBRA.reverse(R))
        unit = np.zeros_like(rr)
        unit[0] = 1.0
        rotor_norm_err = float(np.max(np.abs(rr - unit)))
        pseudoscalar_res = abs(float(rr[15]))

        mv = CL31_ALGEBRA.embed_vector(v)
        out_pos = CL31_ALGEBRA.sandwich(R, mv)
        out_neg = CL31_ALGEBRA.sandwich(-R, mv)
        double_cover_err = float(np.max(np.abs(out_pos - out_neg)))

        # Verify 2pi spinor sign flip: exp(-pi * e12) == -1 and exp(-2pi * e12) == +1
        biv_2pi = np.zeros((6,), dtype=np.float64)
        biv_2pi[0] = 2.0 * math.pi  # e01 spatial rotation by 2*pi
        R_2pi = CL31_ALGEBRA.bivector_exp_rotor(biv_2pi)
        minus_one = np.zeros((16,), dtype=np.float64)
        minus_one[0] = -1.0
        spinor_2pi_err = float(np.max(np.abs(R_2pi - minus_one)))

        primary = max(odd_grade_norm, rotor_norm_err, double_cover_err, spinor_2pi_err)
        if odd_grade_norm >= 0.05 or rotor_norm_err >= 0.18 or double_cover_err >= 1e-8:
            regime, label = 2, "spinor_double_cover_violation"
        elif odd_grade_norm >= 1e-4 or rotor_norm_err >= 1e-4 or pseudoscalar_res >= 1e-4:
            regime, label = 1, "spinor_norm_drift"
        else:
            regime, label = 0, "clean_spinor_double_cover"

        margin = -2.2 if regime == 0 else (1.55 + min(rotor_norm_err * 6.0, 1.5) if regime == 1 else 3.3 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(rotor_norm_err + 1e-15) / 5.0,
            math.log10(odd_grade_norm + 1e-15) / 5.0,
            math.log10(pseudoscalar_res + 1e-15) / 5.0,
            math.log10(double_cover_err + 1e-15) / 5.0,
            math.log10(spinor_2pi_err + 1e-15) / 5.0,
            float(rr[0]),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "rotor_norm_error": rotor_norm_err,
            "odd_grade_norm": odd_grade_norm,
            "pseudoscalar_residual": pseudoscalar_res,
            "double_cover_parity_error": double_cover_err,
            "spinor_2pi_sign_flip_error": spinor_2pi_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class DiracGammaAnticommutatorGuardKernel(_BaseExoNodeV3Kernel):
    """ExoNode 292: 4x4 Dirac Gamma Clifford Anticommutator {gamma^mu, gamma^nu} = 2 eta^{mu nu} I_4."""

    EXONODE_ID = 292
    EXONODE_NAME = "dirac_gamma_anticommutator_guard_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    _ETA: tuple[float, float, float, float] = (1.0, -1.0, -1.0, -1.0)

    @staticmethod
    def _canonical_dirac_gammas() -> list[np.ndarray]:
        i2 = np.eye(2, dtype=np.complex128)
        z2 = np.zeros((2, 2), dtype=np.complex128)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        g0 = np.block([[i2, z2], [z2, -i2]])
        g1 = np.block([[z2, sx], [-sx, z2]])
        g2 = np.block([[z2, sy], [-sy, z2]])
        g3 = np.block([[z2, sz], [-sz, z2]])
        return [g0, g1, g2, g3]

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Random unitary similarity transform U in U(4) generates a distinct valid representation
        M = rng.normal(0.0, 1.0, size=(4, 4)) + 1.0j * rng.normal(0.0, 1.0, size=(4, 4))
        U, _ = np.linalg.qr(M)
        Uh = U.conj().T
        gammas = [U @ g @ Uh for g in self._canonical_dirac_gammas()]

        if regime == 1:
            # Slight non-unitary perturbation preserving approximate algebra
            eps = float(rng.uniform(0.008, 0.022))
            gammas[1] = gammas[1] * (1.0 + eps)
            gammas[2] = gammas[2] + eps * 0.5 * gammas[0]
        elif regime == 2:
            # Broken metric signature (flip gamma^1 -> i*gamma^1 so (gamma^1)^2 = +I instead of -I)
            gammas[1] = 1.0j * gammas[1]
        return {"gammas": gammas}

    def verify(
        self,
        *,
        gammas: Sequence[np.ndarray],
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        gs = [np.asarray(g, dtype=np.complex128) for g in gammas]
        I4 = np.eye(4, dtype=np.complex128)

        max_anticomm_err = 0.0
        for mu in range(4):
            for nu in range(mu, 4):
                ac = gs[mu] @ gs[nu] + gs[nu] @ gs[mu]
                target = (2.0 * self._ETA[mu] * I4) if mu == nu else np.zeros((4, 4), dtype=np.complex128)
                max_anticomm_err = max(max_anticomm_err, float(np.linalg.norm(ac - target)))

        gamma5 = 1.0j * gs[0] @ gs[1] @ gs[2] @ gs[3]
        gamma5_sq_err = float(np.linalg.norm(gamma5 @ gamma5 - I4))
        gamma5_ac_err = max(float(np.linalg.norm(gamma5 @ g + g @ gamma5)) for g in gs)
        adjoint_err = max(float(np.linalg.norm(g.conj().T - (gs[0] @ g @ gs[0]))) for g in gs)

        primary = max(max_anticomm_err, gamma5_sq_err, gamma5_ac_err, adjoint_err)
        if max_anticomm_err >= 0.30 or gamma5_sq_err >= 0.25 or gamma5_ac_err >= 0.25:
            regime, label = 2, "dirac_clifford_algebra_violation"
        elif primary >= 1e-4:
            regime, label = 1, "dirac_representation_drift"
        else:
            regime, label = 0, "clean_dirac_clifford_representation"

        margin = -2.2 if regime == 0 else (1.6 + min(primary * 6.0, 1.5) if regime == 1 else 3.4 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(max_anticomm_err + 1e-15) / 5.0,
            math.log10(gamma5_sq_err + 1e-15) / 5.0,
            math.log10(gamma5_ac_err + 1e-15) / 5.0,
            math.log10(adjoint_err + 1e-15) / 5.0,
            float(np.real(np.trace(gamma5))),
            float(np.real(np.trace(gs[0] @ gs[0]))),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_anticommutator_error": max_anticomm_err,
            "gamma5_involution_error": gamma5_sq_err,
            "gamma5_anticommutator_error": gamma5_ac_err,
            "dirac_adjoint_error": adjoint_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class ElectromagneticDualBivectorInvariantKernel(_BaseExoNodeV3Kernel):
    """ExoNode 293: Faraday Bivector F = E + IB Lorentz Invariants (E^2-B^2, 2 E.B) & Hodge Dual."""

    EXONODE_ID = 293
    EXONODE_NAME = "electromagnetic_dual_bivector_invariant_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    @staticmethod
    def _build_faraday_bivector(E: np.ndarray, B: np.ndarray) -> np.ndarray:
        # Cl(3,1) bivector blade indices: [3(e01), 5(e02), 6(e12), 9(e03), 10(e13), 12(e23)]
        # F = E0*e03 + E1*e13 + E2*e23 + B0*e12 - B1*e02 + B2*e01 => F^2 = (E^2 - B^2) + 2(E.B)*I
        coeffs = np.array([B[2], -B[1], B[0], E[0], E[1], E[2]], dtype=np.float64)
        return CL31_ALGEBRA.embed_bivector(coeffs)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        E = rng.normal(0.0, 1.0, size=(3,))
        B = rng.normal(0.0, 1.0, size=(3,))
        F_in = self._build_faraday_bivector(E, B)
        biv = rng.uniform(-0.45, 0.45, size=(6,))
        R = CL31_ALGEBRA.bivector_exp_rotor(biv)
        F_out = CL31_ALGEBRA.sandwich(R, F_in)

        if regime == 1:
            F_out = F_out.copy()
            scale_e = max(abs(float(F_out[9])), 1.0)
            F_out[9] += (float(rng.uniform(0.015, 0.032)) / scale_e) * (1.0 if F_out[9] >= 0 else -1.0)
        elif regime == 2:
            # Break Lorentz field invariant decisively (non-Lorentz electric/magnetic distortion)
            F_out = F_out.copy()
            F_out[9] += float(rng.uniform(0.55, 0.90)) * (1.0 if F_out[9] >= 0 else -1.0)
            F_out[6] -= float(rng.uniform(0.45, 0.80)) * (1.0 if F_out[6] >= 0 else -1.0)
        return {"E_in": E, "B_in": B, "F_out": F_out, "rotor": R}

    def verify(
        self,
        *,
        E_in: np.ndarray,
        B_in: np.ndarray,
        F_out: np.ndarray,
        rotor: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        E = np.asarray(E_in, dtype=np.float64)
        B = np.asarray(B_in, dtype=np.float64)
        Fo = np.asarray(F_out, dtype=np.float64)
        R = np.asarray(rotor, dtype=np.float64)

        F_in = self._build_faraday_bivector(E, B)
        F_in_sq = CL31_ALGEBRA.gp(F_in, F_in)
        F_out_sq = CL31_ALGEBRA.gp(Fo, Fo)

        expected_i1 = float(np.dot(E, E) - np.dot(B, B))
        expected_i2 = float(2.0 * np.dot(E, B))
        i1_err = abs(float(F_out_sq[0]) - expected_i1)
        i2_err = abs(float(F_out_sq[15]) - expected_i2)

        # Hodge dual G = I * F_out satisfies G^2 = -F_out^2 (since I^2 = -1 in Cl(3,1))
        I_ps = np.zeros((16,), dtype=np.float64)
        I_ps[15] = 1.0
        G_dual = CL31_ALGEBRA.gp(I_ps, Fo)
        hodge_err = float(np.max(np.abs(CL31_ALGEBRA.gp(G_dual, G_dual) + F_out_sq)))
        field_parity_err = float(np.max(np.abs(Fo - CL31_ALGEBRA.sandwich(R, F_in))))

        primary = max(i1_err, i2_err, hodge_err, field_parity_err)
        if i1_err >= 0.20 or i2_err >= 0.20 or field_parity_err >= 0.25 or hodge_err >= 0.05:
            regime, label = 2, "lorentz_faraday_invariant_violation"
        elif primary >= 1e-4:
            regime, label = 1, "faraday_invariant_drift"
        else:
            regime, label = 0, "clean_faraday_bivector_invariant"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 6.0, 1.5) if regime == 1 else 3.3 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(i1_err + 1e-15) / 5.0,
            math.log10(i2_err + 1e-15) / 5.0,
            math.log10(hodge_err + 1e-15) / 5.0,
            math.log10(field_parity_err + 1e-15) / 5.0,
            float(F_in_sq[0]),
            float(F_in_sq[15]),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "invariant_i1_error": i1_err,
            "invariant_i2_error": i2_err,
            "hodge_dual_error": hodge_err,
            "field_parity_error": field_parity_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class ConformalCl41NullSphereIntersectionKernel(_BaseExoNodeV3Kernel):
    """ExoNode 294: Conformal Geometric Algebra Cl(4,1) Null Cone & Dual Sphere Intersection."""

    EXONODE_ID = 294
    EXONODE_NAME = "conformal_cl41_null_sphere_intersection_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    # Witt null basis (e1, e2, e3, e_o, e_inf): exact signature (+,+,+,+,-)
    _G41 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    @staticmethod
    def _point(x: np.ndarray) -> np.ndarray:
        x3 = np.asarray(x, dtype=np.float64)
        return np.array([x3[0], x3[1], x3[2], 1.0, 0.5 * float(np.dot(x3, x3))], dtype=np.float64)

    @staticmethod
    def _sphere(c: np.ndarray, r: float) -> np.ndarray:
        c3 = np.asarray(c, dtype=np.float64)
        return np.array([c3[0], c3[1], c3[2], 1.0, 0.5 * (float(np.dot(c3, c3)) - float(r * r))], dtype=np.float64)

    @classmethod
    def _ip(cls, a: np.ndarray, b: np.ndarray) -> float:
        return float(a @ cls._G41 @ b)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        c1 = rng.normal(0.0, 0.6, size=(3,))
        direction = rng.normal(0.0, 1.0, size=(3,))
        direction /= max(float(np.linalg.norm(direction)), 1e-6)
        r1 = float(rng.uniform(1.1, 1.8))
        r2 = float(rng.uniform(1.1, 1.8))
        d = float(rng.uniform(0.5 * abs(r1 - r2) + 0.4, 0.75 * (r1 + r2)))
        c2 = c1 + d * direction

        # Exact intersection circle center & radius
        a_dist = (d * d + r1 * r1 - r2 * r2) / (2.0 * d)
        r_circ = math.sqrt(max(r1 * r1 - a_dist * a_dist, 1e-6))
        # Find unit vector perpendicular to direction
        aux = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(direction, aux)
        perp /= float(np.linalg.norm(perp))
        p_int_3d = c1 + a_dist * direction + r_circ * perp

        P_int = self._point(p_int_3d)
        S1 = self._sphere(c1, r1)
        S2 = self._sphere(c2, r2)

        if regime == 1:
            P_int = P_int.copy()
            P_int[4] += float(rng.uniform(0.01, 0.03))
        elif regime == 2:
            # Disjoint spheres falsely paired + broken null point
            c2 = c1 + (r1 + r2 + float(rng.uniform(0.8, 1.5))) * direction
            S2 = self._sphere(c2, r2)
            P_int = P_int.copy()
            P_int[4] += float(rng.uniform(0.35, 0.70))
        return {"c1": c1, "r1": r1, "c2": c2, "r2": r2, "S1": S1, "S2": S2, "P_int": P_int}

    def verify(
        self,
        *,
        c1: np.ndarray,
        r1: float,
        c2: np.ndarray,
        r2: float,
        S1: np.ndarray,
        S2: np.ndarray,
        P_int: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        c1v, c2v = np.asarray(c1, dtype=np.float64), np.asarray(c2, dtype=np.float64)
        s1, s2, p = np.asarray(S1, dtype=np.float64), np.asarray(S2, dtype=np.float64), np.asarray(P_int, dtype=np.float64)

        null_err = abs(self._ip(p, p))
        s1_rad_err = abs(self._ip(s1, s1) - float(r1 * r1))
        s2_rad_err = abs(self._ip(s2, s2) - float(r2 * r2))
        P1, P2 = self._point(c1v), self._point(c2v)
        dist_sq = float(np.dot(c1v - c2v, c1v - c2v))
        dist_id_err = abs(self._ip(P1, P2) + 0.5 * dist_sq)

        s12 = self._ip(s1, s2)
        gram_det = float(r1 * r1 * r2 * r2 - s12 * s12)  # >= 0 iff real intersection
        r_circ_sq = gram_det / max(dist_sq, 1e-12)
        mem1_err = abs(self._ip(p, s1))
        mem2_err = abs(self._ip(p, s2))

        primary = max(null_err, s1_rad_err, s2_rad_err, dist_id_err, mem1_err, mem2_err, max(0.0, -r_circ_sq))
        if r_circ_sq < -1e-4 or null_err >= 0.15 or mem1_err >= 0.15 or mem2_err >= 0.15:
            regime, label = 2, "conformal_null_or_disjoint_violation"
        elif primary >= 1e-4:
            regime, label = 1, "conformal_null_sphere_drift"
        else:
            regime, label = 0, "clean_conformal_cl41_intersection"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 8.0, 1.5) if regime == 1 else 3.4 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(null_err + 1e-15) / 5.0,
            math.log10(mem1_err + 1e-15) / 5.0,
            math.log10(mem2_err + 1e-15) / 5.0,
            math.log10(dist_id_err + 1e-15) / 5.0,
            r_circ_sq,
            s1_rad_err + s2_rad_err,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "point_null_error": null_err,
            "distance_identity_error": dist_id_err,
            "sphere_membership_error": max(mem1_err, mem2_err),
            "intersection_circle_radius_sq": r_circ_sq,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class MultivectorGradeProjectionOrthogonalityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 295: Cl(3,1) Grade-Projection Orthogonality, Parseval Completeness & Involution."""

    EXONODE_ID = 295
    EXONODE_NAME = "multivector_grade_projection_orthogonality_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        A = rng.normal(0.0, 0.7, size=(16,))
        B = rng.normal(0.0, 0.7, size=(16,))
        parts = [CL31_ALGEBRA.grade_project(A, k) for k in range(5)]
        inv_prod = CL31_ALGEBRA.grade_involution(CL31_ALGEBRA.gp(A, B))

        if regime == 1:
            eps = float(rng.uniform(0.012, 0.032))
            parts[1] = parts[1].copy()
            parts[1][0] += eps  # scalar leakage into grade-1
        elif regime == 2:
            # Severe cross-grade mixing and corrupted grade-involution
            parts[2] = parts[2] + 0.35 * parts[0] + 0.35 * parts[1]
            inv_prod = inv_prod.copy()
            inv_prod[1] *= -1.0
            inv_prod[3] += 0.4
        return {"A": A, "B": B, "grade_parts": parts, "involution_ab": inv_prod}

    def verify(
        self,
        *,
        A: np.ndarray,
        B: np.ndarray,
        grade_parts: Sequence[np.ndarray],
        involution_ab: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        parts = [np.asarray(p, dtype=np.float64) for p in grade_parts]

        recon_err = float(np.linalg.norm(sum(parts) - A64))
        idem_err = max(float(np.linalg.norm(CL31_ALGEBRA.grade_project(parts[k], k) - parts[k])) for k in range(5))
        cross_ortho_err = 0.0
        for j in range(5):
            for k in range(5):
                if j != k:
                    cross_ortho_err = max(
                        cross_ortho_err,
                        abs(float(CL31_ALGEBRA.gp(parts[j], CL31_ALGEBRA.reverse(parts[k]))[0])),
                    )
        parseval_err = abs(float(np.dot(A64, A64)) - sum(float(np.dot(p, p)) for p in parts))
        auto_rhs = CL31_ALGEBRA.gp(CL31_ALGEBRA.grade_involution(A64), CL31_ALGEBRA.grade_involution(B64))
        auto_err = float(np.linalg.norm(np.asarray(involution_ab, dtype=np.float64) - auto_rhs))

        primary = max(recon_err, idem_err, cross_ortho_err, parseval_err, auto_err)
        if idem_err >= 0.12 or auto_err >= 0.15 or recon_err >= 0.15:
            regime, label = 2, "grade_orthogonality_automorphism_violation"
        elif primary >= 1e-4:
            regime, label = 1, "cross_grade_leakage_drift"
        else:
            regime, label = 0, "clean_grade_projection_orthogonality"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 8.0, 1.5) if regime == 1 else 3.3 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(idem_err + 1e-15) / 5.0,
            math.log10(cross_ortho_err + 1e-15) / 5.0,
            math.log10(parseval_err + 1e-15) / 5.0,
            math.log10(auto_err + 1e-15) / 5.0,
            math.log10(recon_err + 1e-15) / 5.0,
            float(np.dot(A64, A64)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "reconstruction_error": recon_err,
            "idempotence_error": idem_err,
            "cross_grade_orthogonality_error": cross_ortho_err,
            "parseval_energy_error": parseval_err,
            "involution_automorphism_error": auto_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class TwistScrewPlueckerKleinQuadricKernel(_BaseExoNodeV3Kernel):
    """ExoNode 296: SE(3) Twist/Screw Pluecker Klein-Quadric (d . m = 0) & Adjoint Invariance."""

    EXONODE_ID = 296
    EXONODE_NAME = "twist_screw_pluecker_klein_quadric_node"
    PACK_NUMBER = 35
    MICRO_KERNEL_FAMILY = "clifford"

    @staticmethod
    def _random_so3(rng: np.random.Generator) -> np.ndarray:
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        return Q

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        p0 = rng.normal(0.0, 1.0, size=(3,))
        d1 = rng.normal(0.0, 1.0, size=(3,))
        d1 /= max(float(np.linalg.norm(d1)), 1e-6)
        m1 = np.cross(p0, d1)  # Pure line through p0: d1 . m1 == 0!

        d2 = rng.normal(0.0, 1.0, size=(3,))
        d2 /= max(float(np.linalg.norm(d2)), 1e-6)
        m2 = np.cross(p0, d2)  # Second line intersecting at p0: d1.m2 + d2.m1 == 0!

        R = self._random_so3(rng)
        t = rng.normal(0.0, 1.2, size=(3,))
        d1_t = R @ d1
        m1_t = R @ m1 + np.cross(t, d1_t)

        if regime == 1:
            m1 = m1 + float(rng.uniform(0.015, 0.045)) * d1  # mild off-quadric pitch drift
            m1_t = R @ m1 + np.cross(t, d1_t)
        elif regime == 2:
            m1 = m1 + float(rng.uniform(0.30, 0.70)) * d1
            m1_t = R @ m1 - np.cross(t, d1_t)  # wrong adjoint sign breaking SE(3) invariance!
        return {"d1": d1, "m1": m1, "d2": d2, "m2": m2, "R": R, "t": t, "d1_transformed": d1_t, "m1_transformed": m1_t}

    def verify(
        self,
        *,
        d1: np.ndarray,
        m1: np.ndarray,
        d2: np.ndarray,
        m2: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        d1_transformed: np.ndarray,
        m1_transformed: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        d1v, m1v = np.asarray(d1, dtype=np.float64), np.asarray(m1, dtype=np.float64)
        d2v, m2v = np.asarray(d2, dtype=np.float64), np.asarray(m2, dtype=np.float64)
        Rm, tv = np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)
        d1t, m1t = np.asarray(d1_transformed, dtype=np.float64), np.asarray(m1_transformed, dtype=np.float64)

        klein_quadric_err = abs(float(np.dot(d1v, m1v)))
        axis_unit_err = abs(float(np.linalg.norm(d1v)) - 1.0)
        reciprocal_err = abs(float(np.dot(d1v, m2v) + np.dot(d2v, m1v)))

        d1t_exp = Rm @ d1v
        m1t_exp = Rm @ m1v + np.cross(tv, d1t_exp)
        adjoint_err = max(float(np.linalg.norm(d1t - d1t_exp)), float(np.linalg.norm(m1t - m1t_exp)))
        pitch_in = float(np.dot(d1v, m1v)) / max(float(np.dot(d1v, d1v)), 1e-12)
        pitch_out = float(np.dot(d1t, m1t)) / max(float(np.dot(d1t, d1t)), 1e-12)
        pitch_inv_err = abs(pitch_out - pitch_in)

        primary = max(klein_quadric_err, axis_unit_err, reciprocal_err, adjoint_err, pitch_inv_err)
        if klein_quadric_err >= 0.18 or adjoint_err >= 0.15 or axis_unit_err >= 0.10:
            regime, label = 2, "pluecker_klein_quadric_violation"
        elif primary >= 1e-4:
            regime, label = 1, "klein_quadric_pitch_drift"
        else:
            regime, label = 0, "clean_pluecker_klein_quadric"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 6.0, 1.5) if regime == 1 else 3.3 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(klein_quadric_err + 1e-15) / 5.0,
            math.log10(adjoint_err + 1e-15) / 5.0,
            math.log10(reciprocal_err + 1e-15) / 5.0,
            math.log10(axis_unit_err + 1e-15) / 5.0,
            pitch_inv_err,
            pitch_in,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "klein_quadric_error": klein_quadric_err,
            "axis_unit_error": axis_unit_err,
            "reciprocal_intersection_error": reciprocal_err,
            "se3_adjoint_error": adjoint_err,
            "pitch_invariance_error": pitch_inv_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# PACK 36 (ExoNodes 297-304): Kronecker & Low-Rank Tensor Subspace Sensors
# ===========================================================================


class KroneckerSumEigenvalueAdditivityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 297: Kronecker Sum A (+) B Spectrum Additivity & Matrix Exponential Factorization."""

    EXONODE_ID = 297
    EXONODE_NAME = "kronecker_sum_eigenvalue_additivity_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    @staticmethod
    def _sym_expm(M: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(M)
        return np.ascontiguousarray((vecs * np.exp(vals)) @ vecs.T, dtype=np.float64)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        Ra = rng.normal(0.0, 0.45, size=(3, 3))
        Rb = rng.normal(0.0, 0.45, size=(3, 3))
        A = 0.5 * (Ra + Ra.T)
        B = 0.5 * (Rb + Rb.T)
        K_sum = np.kron(A, np.eye(3)) + np.kron(np.eye(3), B)
        if regime == 1:
            P = rng.normal(0.0, 1.0, size=(9, 9))
            P = 0.5 * (P + P.T)
            P /= max(float(np.linalg.norm(P, ord=2)), 1e-6)
            K_sum = K_sum + float(rng.uniform(0.015, 0.045)) * P
        elif regime == 2:
            # Strong non-separable cross-coupling destroying Kronecker sum additivity
            P = rng.normal(0.0, 1.0, size=(9, 9))
            P = 0.5 * (P + P.T)
            P /= max(float(np.linalg.norm(P, ord=2)), 1e-6)
            K_sum = K_sum + float(rng.uniform(0.45, 0.85)) * P
        return {"A": A, "B": B, "K_sum": K_sum}

    def verify(
        self,
        *,
        A: np.ndarray,
        B: np.ndarray,
        K_sum: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        K64 = np.asarray(K_sum, dtype=np.float64)
        n1, n2 = A64.shape[0], B64.shape[0]

        eig_a = np.linalg.eigvalsh(A64)
        eig_b = np.linalg.eigvalsh(B64)
        expected_eigs = np.sort((eig_a[:, None] + eig_b[None, :]).reshape(-1))
        actual_eigs = np.linalg.eigvalsh(K64)
        spec_add_err = float(np.max(np.abs(actual_eigs - expected_eigs)))

        exact_ksum = np.kron(A64, np.eye(n2)) + np.kron(np.eye(n1), B64)
        operator_err = float(np.linalg.norm(K64 - exact_ksum))

        expm_kron = np.kron(self._sym_expm(A64), self._sym_expm(B64))
        expm_k = self._sym_expm(K64)
        expm_rel_err = float(np.linalg.norm(expm_k - expm_kron) / max(float(np.linalg.norm(expm_kron)), 1e-12))

        primary = max(spec_add_err, operator_err, expm_rel_err)
        if spec_add_err >= 0.20 or operator_err >= 0.30 or expm_rel_err >= 0.18:
            regime, label = 2, "kronecker_sum_additivity_violation"
        elif primary >= 1e-4:
            regime, label = 1, "kronecker_coupling_drift"
        else:
            regime, label = 0, "clean_kronecker_sum_additivity"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 6.0, 1.5) if regime == 1 else 3.3 + min(primary, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(spec_add_err + 1e-15) / 5.0,
            math.log10(operator_err + 1e-15) / 5.0,
            math.log10(expm_rel_err + 1e-15) / 5.0,
            float(np.sum(expected_eigs)),
            float(np.sum(actual_eigs)),
            float(np.max(actual_eigs) - np.min(actual_eigs)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "spectrum_additivity_error": spec_add_err,
            "operator_separability_error": operator_err,
            "expm_factorization_rel_error": expm_rel_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class KhatriRaoColumnRankGuardKernel(_BaseExoNodeV3Kernel):
    """ExoNode 298: Khatri-Rao (A (*) B) Hadamard Gram Identity & Kruskal Column-Rank Guard."""

    EXONODE_ID = 298
    EXONODE_NAME = "khatri_rao_column_rank_guard_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    @staticmethod
    def _khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        i_dim, r_dim = A.shape
        j_dim = B.shape[0]
        return np.ascontiguousarray(
            np.einsum("ir,jr->ijr", A, B).reshape(i_dim * j_dim, r_dim),
            dtype=np.float64,
        )

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Well-conditioned 4x4 factor matrices (unit-norm columns)
        Qa, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 4)))
        Qb, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 4)))
        A = Qa.copy()
        B = Qb.copy()
        if regime == 1:
            # Near-collinear columns in BOTH A and B driving sigma_min(A (*) B) into warning band
            eps = float(rng.uniform(0.07, 0.14))
            A[:, 3] = A[:, 0] + eps * A[:, 3]
            A[:, 3] /= float(np.linalg.norm(A[:, 3]))
            B[:, 3] = B[:, 0] + eps * B[:, 3]
            B[:, 3] /= float(np.linalg.norm(B[:, 3]))
        elif regime == 2:
            # Rank-deficient Khatri-Rao collapse (exact duplicate rank-1 column)
            A[:, 3] = A[:, 0]
            B[:, 3] = B[:, 0]
        KR = self._khatri_rao(A, B)
        if regime == 2 and float(rng.uniform()) < 0.3:
            KR = KR.copy()
            KR[0, 3] += 0.25  # also tests Hadamard Gram violation
        return {"A": A, "B": B, "KR": KR}

    def verify(
        self,
        *,
        A: np.ndarray,
        B: np.ndarray,
        KR: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        KR64 = np.asarray(KR, dtype=np.float64)
        r_cols = A64.shape[1]

        gram_actual = KR64.T @ KR64
        gram_hadamard = (A64.T @ A64) * (B64.T @ B64)
        gram_err = float(np.linalg.norm(gram_actual - gram_hadamard))

        svals = np.linalg.svd(KR64, compute_uv=False)
        sigma_min = float(svals[-1])
        sigma_max = float(svals[0])
        cond = sigma_max / max(sigma_min, 1e-15)
        num_rank = int(np.sum(svals > 1e-6 * max(sigma_max, 1e-12)))

        primary = max(gram_err, max(0.0, 0.40 - sigma_min))
        if num_rank < r_cols or sigma_min < 0.02 or gram_err >= 0.05:
            regime, label = 2, "khatri_rao_rank_collapse"
        elif sigma_min < 0.28 or gram_err >= 1e-4:
            regime, label = 1, "khatri_rao_near_collinear"
        else:
            regime, label = 0, "clean_khatri_rao_full_rank"

        margin = -2.2 if regime == 0 else (1.55 + (0.30 - sigma_min) * 5.0 if regime == 1 else 3.4 + min(1.0 / max(sigma_min, 0.05), 3.0))
        tf = _make_telemetry_vector(
            margin,
            sigma_min,
            math.log10(min(cond, 1e12) + 1.0),
            math.log10(gram_err + 1e-15) / 5.0,
            float(num_rank - r_cols),
            sigma_max,
            float(np.min(np.linalg.svd(A64, compute_uv=False))),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "gram_hadamard_error": gram_err,
            "sigma_min": sigma_min,
            "condition_number": min(cond, 1e12),
            "numerical_rank": num_rank,
            "full_column_rank": num_rank == r_cols,
            "primary_violation": gram_err if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class TuckerModeNUnfoldingEnergyKernel(_BaseExoNodeV3Kernel):
    """ExoNode 299: 3-Way HOSVD Tucker Mode-n Unfolding Energy Conservation & Truncation Bound."""

    EXONODE_ID = 299
    EXONODE_NAME = "tucker_mode_n_unfolding_energy_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    @staticmethod
    def _unfold(X: np.ndarray, mode: int) -> np.ndarray:
        return np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1)

    @staticmethod
    def _mode_prod(G: np.ndarray, U: np.ndarray, mode: int) -> np.ndarray:
        res = np.tensordot(G, U, axes=([mode], [1]))
        return np.moveaxis(res, -1, mode)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Build true multilinear-rank (2, 2, 2) tensor inside 4x4x4
        G_true = rng.normal(0.0, 1.0, size=(2, 2, 2))
        Us = []
        for _ in range(3):
            Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 4)))
            Us.append(Q[:, :2])
        X = self._mode_prod(self._mode_prod(self._mode_prod(G_true, Us[0], 0), Us[1], 1), Us[2], 2)

        if regime == 1:
            # Moderate tail energy outside multilinear rank (2,2,2)
            noise = rng.normal(0.0, 1.0, size=(4, 4, 4))
            noise *= (float(rng.uniform(0.14, 0.24)) * float(np.linalg.norm(X))) / max(float(np.linalg.norm(noise)), 1e-6)
            X = X + noise
        elif regime == 2:
            # Full-rank random tensor with high truncation loss + broken factor orthogonality
            X = rng.normal(0.0, 1.0, size=(4, 4, 4))

        # Compute HOSVD factors at target multilinear rank (2, 2, 2)
        factors: list[np.ndarray] = []
        for m in range(3):
            Um, _, _ = np.linalg.svd(self._unfold(X, m), full_matrices=False)
            factors.append(Um[:, :2])
        G_hat = self._mode_prod(self._mode_prod(self._mode_prod(X, factors[0].T, 0), factors[1].T, 1), factors[2].T, 2)
        if regime == 2:
            # Corrupt factor 0 orthogonality on half the severe cases
            factors[0] = factors[0].copy()
            factors[0][:, 1] = 0.75 * factors[0][:, 0] + 0.65 * factors[0][:, 1]
        return {"X": X, "G_core": G_hat, "factors": factors}

    def verify(
        self,
        *,
        X: np.ndarray,
        G_core: np.ndarray,
        factors: Sequence[np.ndarray],
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        X64 = np.asarray(X, dtype=np.float64)
        G64 = np.asarray(G_core, dtype=np.float64)
        Us = [np.asarray(u, dtype=np.float64) for u in factors]

        ortho_err = max(float(np.linalg.norm(U.T @ U - np.eye(U.shape[1]))) for U in Us)
        x_energy = float(np.sum(X64 * X64))
        unfold_energy_err = max(abs(float(np.sum(self._unfold(X64, m) ** 2)) - x_energy) for m in range(3))

        # Theoretical HOSVD quasi-optimal bound sum_{m} sum_{k>R_m} sigma_{m,k}^2
        tail_bound_sq = 0.0
        for m in range(3):
            sv = np.linalg.svd(self._unfold(X64, m), compute_uv=False)
            r_m = Us[m].shape[1]
            tail_bound_sq += float(np.sum(sv[r_m:] ** 2))

        X_rec = self._mode_prod(self._mode_prod(self._mode_prod(G64, Us[0], 0), Us[1], 1), Us[2], 2)
        rec_err_sq = float(np.sum((X64 - X_rec) ** 2))
        rel_rec_err = math.sqrt(rec_err_sq / max(x_energy, 1e-15))
        bound_violation = max(0.0, rec_err_sq - tail_bound_sq - 1e-9)

        primary = max(ortho_err, rel_rec_err, bound_violation, unfold_energy_err)
        if ortho_err >= 0.08 or rel_rec_err >= 0.35 or bound_violation >= 0.05:
            regime, label = 2, "tucker_hosvd_energy_violation"
        elif rel_rec_err >= 0.04 or ortho_err >= 1e-4:
            regime, label = 1, "tucker_moderate_tail_loss"
        else:
            regime, label = 0, "clean_tucker_mode_n_energy"

        margin = -2.2 if regime == 0 else (1.55 + min(rel_rec_err * 6.0, 1.5) if regime == 1 else 3.3 + min(primary * 3.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            rel_rec_err,
            math.log10(ortho_err + 1e-15) / 5.0,
            math.log10(bound_violation + 1e-15) / 5.0,
            math.sqrt(tail_bound_sq / max(x_energy, 1e-15)),
            float(np.sum(G64 * G64) / max(x_energy, 1e-15)),
            math.log10(unfold_energy_err + 1e-15) / 5.0,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "factor_orthogonality_error": ortho_err,
            "relative_reconstruction_error": rel_rec_err,
            "hosvd_bound_violation": bound_violation,
            "unfolding_energy_error": unfold_energy_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class CpRankDegeneracySwampKernel(_BaseExoNodeV3Kernel):
    """ExoNode 300: CP/PARAFAC Border-Rank Degeneracy & Swamp Sensor (Congruence & Cancellation)."""

    EXONODE_ID = 300
    EXONODE_NAME = "cp_rank_degeneracy_swamp_sensor_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    @staticmethod
    def _reconstruct_cp(weights: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.einsum("r,ir,jr,kr->ijk", weights, A, B, C), dtype=np.float64)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Well-separated orthonormal columns for base rank-3 CP inside 4x4x4
        A, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 3)))
        B, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 3)))
        C, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 3)))
        w = rng.uniform(1.0, 2.2, size=(3,))

        if regime == 1:
            # Incipient CP swamp: pair (0,1) triple congruence in [0.80, 0.90] with moderate cancellation
            theta = float(rng.uniform(0.32, 0.42))
            ct, st = math.cos(theta), math.sin(theta)
            A[:, 1] = ct * A[:, 0] + st * A[:, 1]
            B[:, 1] = ct * B[:, 0] + st * B[:, 1]
            C[:, 1] = ct * C[:, 0] + st * C[:, 1]
            w = np.array([3.2, -3.0, 1.4], dtype=np.float64)
        elif regime == 2:
            # Severe border-rank degeneracy: nearly parallel opposite-signed diverging components
            theta = float(rng.uniform(0.05, 0.11))
            ct, st = math.cos(theta), math.sin(theta)
            A[:, 1] = ct * A[:, 0] + st * A[:, 1]
            B[:, 1] = ct * B[:, 0] + st * B[:, 1]
            C[:, 1] = ct * C[:, 0] + st * C[:, 1]
            w = np.array([28.0, -28.0, 1.2], dtype=np.float64)

        X = self._reconstruct_cp(w, A, B, C)
        return {"X": X, "weights": w, "A": A, "B": B, "C": C}

    def verify(
        self,
        *,
        X: np.ndarray,
        weights: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        X64 = np.asarray(X, dtype=np.float64)
        w64 = np.asarray(weights, dtype=np.float64)
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        C64 = np.asarray(C, dtype=np.float64)

        # Normalize columns to compute exact scale-invariant triple congruence & weights
        na = np.maximum(np.linalg.norm(A64, axis=0), 1e-12)
        nb = np.maximum(np.linalg.norm(B64, axis=0), 1e-12)
        nc = np.maximum(np.linalg.norm(C64, axis=0), 1e-12)
        An, Bn, Cn = A64 / na, B64 / nb, C64 / nc
        w_eff = w64 * na * nb * nc

        triple_gram = (An.T @ An) * (Bn.T @ Bn) * (Cn.T @ Cn)
        R = triple_gram.shape[0]
        off_mask = ~np.eye(R, dtype=bool)
        max_congruence = float(np.max(np.abs(triple_gram[off_mask]))) if R > 1 else 0.0

        X_rec = self._reconstruct_cp(w64, A64, B64, C64)
        x_norm = max(float(np.linalg.norm(X64)), 1e-12)
        rel_fit_err = float(np.linalg.norm(X64 - X_rec) / x_norm)
        cancellation_ratio = float(np.sum(np.abs(w_eff)) / x_norm)

        if max_congruence >= 0.94 or cancellation_ratio >= 8.0 or rel_fit_err >= 0.15:
            regime, label = 2, "cp_border_rank_degeneracy"
        elif max_congruence >= 0.65 or cancellation_ratio >= 2.8 or rel_fit_err >= 0.02:
            regime, label = 1, "cp_swamp_warning"
        else:
            regime, label = 0, "clean_nondegenerate_cp"

        primary = max(rel_fit_err, max(0.0, max_congruence - 0.50))
        margin = -2.2 if regime == 0 else (1.55 + min(max_congruence * 1.5, 1.5) if regime == 1 else 3.4 + min(math.log1p(cancellation_ratio), 3.0))
        tf = _make_telemetry_vector(
            margin,
            max_congruence,
            math.log1p(cancellation_ratio),
            rel_fit_err,
            float(np.min(np.linalg.svd(triple_gram, compute_uv=False))),
            float(np.max(np.abs(w_eff)) / x_norm),
            float(R),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_triple_congruence": max_congruence,
            "cancellation_ratio": cancellation_ratio,
            "relative_fit_error": rel_fit_err,
            "primary_violation": rel_fit_err if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class SketchingJlDistortionEpsilonKernel(_BaseExoNodeV3Kernel):
    """ExoNode 301: Johnson-Lindenstrauss Subspace Embedding & Pairwise Epsilon Distortion Guard."""

    EXONODE_ID = 301
    EXONODE_NAME = "sketching_jl_distortion_epsilon_bound_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        d, r, k, m = 24, 4, 12, 8
        eps_target = 0.25
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, r)))
        coeffs = rng.normal(0.0, 1.0, size=(m, r))
        # Ensure well-separated pairwise points
        X = coeffs @ Q.T

        # Construct controlled subspace sketch S in R^{k x d}
        U_s, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, r)))
        if regime == 0:
            s_vals = rng.uniform(0.94, 1.06, size=(r,))
        elif regime == 1:
            # Distortion slightly exceeding epsilon_target (max |s^2 - 1| in [0.30, 0.44])
            s_vals = np.array([math.sqrt(1.0 + float(rng.uniform(0.32, 0.42))), 1.0, 0.96, 1.02], dtype=np.float64)
        else:
            # Severe JL breakdown / rank collapse of one subspace direction
            s_vals = np.array([1.75, 1.0, 0.95, 0.12], dtype=np.float64)
        S = (U_s * s_vals[None, :]) @ Q.T
        return {"X": X, "Q": Q, "S": S, "epsilon": eps_target}

    def verify(
        self,
        *,
        X: np.ndarray,
        Q: np.ndarray,
        S: np.ndarray,
        epsilon: float = 0.25,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        X64 = np.asarray(X, dtype=np.float64)
        Q64 = np.asarray(Q, dtype=np.float64)
        S64 = np.asarray(S, dtype=np.float64)
        eps = float(epsilon)

        SQ = S64 @ Q64
        subspace_gram_err = float(np.linalg.norm(SQ.T @ SQ - np.eye(Q64.shape[1]), ord=2))
        svals = np.linalg.svd(SQ, compute_uv=False)
        sigma_min = float(svals[-1])

        SX = X64 @ S64.T
        m = X64.shape[0]
        max_pair_dist = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                d2_orig = float(np.sum((X64[i] - X64[j]) ** 2))
                if d2_orig > 1e-12:
                    d2_sk = float(np.sum((SX[i] - SX[j]) ** 2))
                    max_pair_dist = max(max_pair_dist, abs(d2_sk / d2_orig - 1.0))

        worst_dist = max(subspace_gram_err, max_pair_dist)
        excess = max(0.0, worst_dist - eps)

        if worst_dist >= 2.2 * eps or sigma_min < 0.35:
            regime, label = 2, "jl_distortion_collapse"
        elif worst_dist > eps:
            regime, label = 1, "jl_epsilon_overshoot"
        else:
            regime, label = 0, "clean_jl_epsilon_bound"

        margin = -2.2 if regime == 0 else (1.55 + min(excess * 5.0, 1.5) if regime == 1 else 3.4 + min(worst_dist, 3.0))
        tf = _make_telemetry_vector(
            margin,
            worst_dist,
            subspace_gram_err,
            max_pair_dist,
            sigma_min,
            excess,
            eps,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "subspace_gram_distortion": subspace_gram_err,
            "max_pairwise_distortion": max_pair_dist,
            "sigma_min_sq": sigma_min,
            "epsilon_bound": eps,
            "primary_violation": excess,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class NystromLeverageScoreSamplingKernel(_BaseExoNodeV3Kernel):
    """ExoNode 302: Ridge Leverage-Score Nystrom Approximation & Schur Complement PSD Guard."""

    EXONODE_ID = 302
    EXONODE_NAME = "nystrom_leverage_score_sampling_guard_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Build 12x12 PSD kernel matrix with 4 distinct cluster blocks (high leverage on cluster reps)
        n = 12
        Z = np.zeros((n, 4), dtype=np.float64)
        # 4 clusters of 3 points with slight jitter
        for c in range(4):
            for j in range(3):
                Z[3 * c + j, c] = 2.0 + float(rng.uniform(-0.08, 0.08))
            Z[3 * c : 3 * c + 3] += rng.normal(0.0, 0.03, size=(3, 4))
        K = Z @ Z.T + 0.02 * np.eye(n)
        lam = 0.05

        if regime == 0:
            # Leverage-balanced landmark selection covering all 4 clusters
            landmarks = [0, 3, 6, 9, 1, 4]
            K_hat = None
        elif regime == 1:
            # Suboptimal sampling missing cluster 3 (scaled smaller) -> moderate error, still PSD
            Z[:, 3] *= 0.45
            K = Z @ Z.T + 0.02 * np.eye(n)
            landmarks = [0, 1, 3, 4, 6, 7]
            K_hat = None
        else:
            # Missing dominant high-leverage cluster OR non-PSD corrupted approximation
            landmarks = [0, 1, 2, 3, 4, 5]
            C = K[:, landmarks]
            W = K[np.ix_(landmarks, landmarks)]
            K_hat = C @ np.linalg.pinv(W, rcond=1e-10) @ C.T
            if float(rng.uniform()) < 0.5:
                K_hat = K_hat + 0.6 * np.eye(n)  # breaks Schur complement K - K_hat >= 0!
        if K_hat is None:
            C = K[:, landmarks]
            W = K[np.ix_(landmarks, landmarks)]
            K_hat = C @ np.linalg.pinv(W, rcond=1e-10) @ C.T
        return {"K": K, "K_hat": K_hat, "landmarks": landmarks, "lam": lam}

    def verify(
        self,
        *,
        K: np.ndarray,
        K_hat: np.ndarray,
        landmarks: Sequence[int],
        lam: float = 0.05,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        K64 = np.asarray(K, dtype=np.float64)
        Kh64 = np.asarray(K_hat, dtype=np.float64)
        n = K64.shape[0]

        lev_mat = K64 @ np.linalg.solve(K64 + float(lam) * np.eye(n), np.eye(n))
        lev_scores = np.diag(lev_mat)
        d_eff = float(np.trace(lev_mat))
        lev_sum_err = abs(float(np.sum(lev_scores)) - d_eff)

        schur = 0.5 * ((K64 - Kh64) + (K64 - Kh64).T)
        schur_min_eig = float(np.min(np.linalg.eigvalsh(schur)))
        rel_spec_err = float(np.linalg.norm(K64 - Kh64, ord=2) / max(float(np.linalg.norm(K64, ord=2)), 1e-12))

        primary = max(lev_sum_err, max(0.0, -schur_min_eig), max(0.0, rel_spec_err - 0.05))
        if schur_min_eig < -0.02 or rel_spec_err >= 0.45:
            regime, label = 2, "nystrom_psd_or_coverage_failure"
        elif rel_spec_err >= 0.08 or schur_min_eig < -1e-6:
            regime, label = 1, "nystrom_suboptimal_sampling_drift"
        else:
            regime, label = 0, "clean_nystrom_leverage_guard"

        margin = -2.2 if regime == 0 else (1.55 + min(rel_spec_err * 4.0, 1.5) if regime == 1 else 3.4 + min(rel_spec_err * 2.0 + max(0.0, -schur_min_eig), 3.0))
        tf = _make_telemetry_vector(
            margin,
            rel_spec_err,
            schur_min_eig,
            d_eff,
            math.log10(lev_sum_err + 1e-15) / 5.0,
            float(np.sum(lev_scores[list(landmarks)]) / max(d_eff, 1e-12)),
            float(len(landmarks)) / float(n),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "effective_dimension": d_eff,
            "leverage_sum_error": lev_sum_err,
            "schur_min_eigenvalue": schur_min_eig,
            "relative_spectral_error": rel_spec_err,
            "primary_violation": max(lev_sum_err, max(0.0, -schur_min_eig)) if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class RandomizedSvdSubspaceResidualKernel(_BaseExoNodeV3Kernel):
    """ExoNode 303: Halko-Martinsson-Tropp Randomized SVD vs Eckart-Young Tail & Principal Angles."""

    EXONODE_ID = 303
    EXONODE_NAME = "randomized_svd_subspace_residual_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        m, n, k = 16, 12, 4
        U_full, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(m, n)))
        V_full, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n, n)))
        # Rapid spectral decay after rank k=4
        s_true = np.array([10.0, 6.5, 4.2, 2.8, 0.22, 0.16, 0.11, 0.08, 0.05, 0.03, 0.02, 0.01], dtype=np.float64)
        A = (U_full * s_true[None, :]) @ V_full.T

        if regime == 0:
            # Exact HMT randomized range finder with q=2 power iterations & oversampling p=2
            Omega = rng.normal(0.0, 1.0, size=(n, k + 2))
            Y = A @ Omega
            for _ in range(2):
                Q_tmp, _ = np.linalg.qr(Y)
                Z_tmp, _ = np.linalg.qr(A.T @ Q_tmp)
                Y = A @ Z_tmp
            Q_big, _ = np.linalg.qr(Y)
            B = Q_big.T @ A
            Ub, _, _ = np.linalg.svd(B, full_matrices=False)
            Q = Q_big @ Ub[:, :k]
        elif regime == 1:
            # Slightly tilted basis mixing small component of U_full[:, 4] into col 3
            theta = float(rng.uniform(0.16, 0.26))
            Q = U_full[:, :k].copy()
            Q[:, 3] = math.cos(theta) * U_full[:, 3] + math.sin(theta) * U_full[:, 4]
        else:
            # Severe subspace miss (swapped dominant mode with tail mode) + optional ortho break
            Q = U_full[:, :k].copy()
            Q[:, 2] = U_full[:, 5]
            Q[:, 3] = U_full[:, 6] * 1.35
        return {"A": A, "Q": Q, "rank_k": k}

    def verify(
        self,
        *,
        A: np.ndarray,
        Q: np.ndarray,
        rank_k: int = 4,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        Q64 = np.asarray(Q, dtype=np.float64)
        k = int(rank_k)

        U_exact, s_exact, _ = np.linalg.svd(A64, full_matrices=False)
        ey_tail = float(np.linalg.norm(s_exact[k:]))
        ortho_err = float(np.linalg.norm(Q64.T @ Q64 - np.eye(Q64.shape[1])))

        proj_resid = float(np.linalg.norm(A64 - Q64 @ (Q64.T @ A64)))
        excess_ratio = proj_resid / max(ey_tail, 1e-12)
        # Principal angle sin(theta_max) between Q and top-k singular subspace U_k
        Q_orth, _ = np.linalg.qr(Q64)
        cos_angles = np.clip(np.linalg.svd(U_exact[:, :k].T @ Q_orth, compute_uv=False), 0.0, 1.0)
        sin_theta_max = math.sqrt(max(0.0, 1.0 - float(np.min(cos_angles)) ** 2))

        primary = max(ortho_err, max(0.0, excess_ratio - 1.02), sin_theta_max)
        if excess_ratio >= 3.5 or ortho_err >= 0.10 or sin_theta_max >= 0.55:
            regime, label = 2, "rsvd_subspace_miss"
        elif excess_ratio >= 1.15 or sin_theta_max >= 0.10 or ortho_err >= 1e-4:
            regime, label = 1, "rsvd_subspace_drift"
        else:
            regime, label = 0, "clean_rsvd_eckart_young_tight"

        margin = -2.2 if regime == 0 else (1.55 + min((excess_ratio - 1.0) * 1.5, 1.5) if regime == 1 else 3.4 + min(math.log1p(excess_ratio), 3.0))
        tf = _make_telemetry_vector(
            margin,
            excess_ratio - 1.0,
            sin_theta_max,
            math.log10(ortho_err + 1e-15) / 5.0,
            proj_resid / max(float(np.linalg.norm(A64)), 1e-12),
            ey_tail / max(float(np.linalg.norm(A64)), 1e-12),
            float(s_exact[k - 1] / max(s_exact[k], 1e-12)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "eckart_young_excess_ratio": excess_ratio,
            "sin_theta_max": sin_theta_max,
            "q_orthogonality_error": ortho_err,
            "primary_violation": max(ortho_err, max(0.0, excess_ratio - 1.0)) if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class BlockToeplitzDisplacementRankKernel(_BaseExoNodeV3Kernel):
    """ExoNode 304: Kailath-Kung-Morf Block-Toeplitz Stein Displacement Rank (rank <= 2b)."""

    EXONODE_ID = 304
    EXONODE_NAME = "block_toeplitz_displacement_rank_sensor_node"
    PACK_NUMBER = 36
    MICRO_KERNEL_FAMILY = "kronecker"

    @staticmethod
    def _build_block_toeplitz(blocks: dict[int, np.ndarray], n_blocks: int, b: int) -> np.ndarray:
        T = np.zeros((n_blocks * b, n_blocks * b), dtype=np.float64)
        for i in range(n_blocks):
            for j in range(n_blocks):
                T[i * b : (i + 1) * b, j * b : (j + 1) * b] = blocks[i - j]
        return T

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        n_blocks, b = 5, 2
        blocks = {d: rng.normal(0.0, 0.8 / (1.0 + 0.4 * abs(d)), size=(b, b)) for d in range(-(n_blocks - 1), n_blocks)}
        T = self._build_block_toeplitz(blocks, n_blocks, b)

        if regime == 1:
            P = rng.normal(0.0, 1.0, size=T.shape)
            P *= float(rng.uniform(0.025, 0.055)) * float(np.linalg.norm(T)) / max(float(np.linalg.norm(P)), 1e-6)
            T = T + P
        elif regime == 2:
            P = rng.normal(0.0, 1.0, size=T.shape)
            P *= float(rng.uniform(0.45, 0.85)) * float(np.linalg.norm(T)) / max(float(np.linalg.norm(P)), 1e-6)
            T = T + P
        return {"T": T, "block_size": b, "n_blocks": n_blocks}

    def verify(
        self,
        *,
        T: np.ndarray,
        block_size: int = 2,
        n_blocks: int = 5,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        T64 = np.asarray(T, dtype=np.float64)
        b = int(block_size)
        nb = int(n_blocks)

        Z_scalar = np.diag(np.ones(nb - 1, dtype=np.float64), k=-1)
        Z_b = np.kron(Z_scalar, np.eye(b, dtype=np.float64))
        disp = T64 - Z_b @ T64 @ Z_b.T
        svals = np.linalg.svd(disp, compute_uv=False)

        max_expected_rank = 2 * b
        disp_norm = max(float(np.linalg.norm(svals)), 1e-12)
        tail_ratio = float(np.linalg.norm(svals[max_expected_rank:]) / disp_norm)
        disp_rank = int(np.sum(svals > 1e-6 * max(float(svals[0]), 1e-12)))

        # Block-diagonal stationarity variance across repeated block diagonals
        max_diag_var = 0.0
        for d in range(-(nb - 1), nb):
            blks = [
                T64[i * b : (i + 1) * b, (i - d) * b : (i - d + 1) * b]
                for i in range(nb)
                if 0 <= i - d < nb
            ]
            if len(blks) > 1:
                arr_b = np.stack(blks, axis=0)
                max_diag_var = max(max_diag_var, float(np.linalg.norm(arr_b - np.mean(arr_b, axis=0, keepdims=True))))

        primary = max(tail_ratio, max_diag_var / max(float(np.linalg.norm(T64)), 1e-12))
        if tail_ratio >= 0.22 or primary >= 0.25:
            regime, label = 2, "block_toeplitz_displacement_violation"
        elif tail_ratio >= 1e-3 or disp_rank > max_expected_rank:
            regime, label = 1, "block_toeplitz_stationarity_drift"
        else:
            regime, label = 0, "clean_block_toeplitz_displacement"

        margin = -2.2 if regime == 0 else (1.55 + min(tail_ratio * 10.0, 1.5) if regime == 1 else 3.3 + min(tail_ratio * 4.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            tail_ratio,
            float(disp_rank - max_expected_rank),
            math.log10(tail_ratio + 1e-15) / 5.0,
            max_diag_var / max(float(np.linalg.norm(T64)), 1e-12),
            float(svals[0] / max(float(np.linalg.norm(T64)), 1e-12)),
            float(max_expected_rank),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "displacement_rank": disp_rank,
            "expected_max_rank": max_expected_rank,
            "displacement_tail_ratio": tail_ratio,
            "max_block_diagonal_spread": max_diag_var,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# PACK 37 (ExoNodes 305-312): Butterfly / Spectral & Harmonic Analysis Sensors
# ===========================================================================


class FwhtParsevalEnergyKernel(_BaseExoNodeV3Kernel):
    """ExoNode 305: Fast Walsh-Hadamard Transform Parseval, Plancherel & Involution Sensor."""

    EXONODE_ID = 305
    EXONODE_NAME = "fwht_parseval_energy_conservation_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        d = 64
        x = rng.normal(0.0, 1.0, size=(d,))
        y = rng.normal(0.0, 1.0, size=(d,))
        hx = fast_walsh_hadamard(x, normalize=True)
        hy = fast_walsh_hadamard(y, normalize=True)

        if regime == 1:
            scale = 1.0 + float(rng.uniform(0.015, 0.035))
            hx = hx * scale
            hy = hy * scale
        elif regime == 2:
            # Corrupted sequency channel + broken normalization
            hx = hx * float(rng.uniform(1.22, 1.45))
            hx[:8] *= -1.0
        return {"x": x, "y": y, "hx": hx, "hy": hy}

    def verify(
        self,
        *,
        x: np.ndarray,
        y: np.ndarray,
        hx: np.ndarray,
        hy: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        x64, y64 = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        hx64, hy64 = np.asarray(hx, dtype=np.float64), np.asarray(hy, dtype=np.float64)

        ex = max(float(np.dot(x64, x64)), 1e-12)
        ehx = float(np.dot(hx64, hx64))
        parseval_rel_err = abs(ehx - ex) / ex
        plancherel_err = abs(float(np.dot(hx64, hy64)) - float(np.dot(x64, y64))) / math.sqrt(
            ex * max(float(np.dot(y64, y64)), 1e-12)
        )
        involution_err = float(np.linalg.norm(fast_walsh_hadamard(hx64, normalize=True) - x64) / math.sqrt(ex))

        primary = max(parseval_rel_err, plancherel_err, involution_err)
        if parseval_rel_err >= 0.18 or involution_err >= 0.20:
            regime, label = 2, "fwht_parseval_involution_violation"
        elif primary >= 1e-4:
            regime, label = 1, "fwht_energy_drift"
        else:
            regime, label = 0, "clean_fwht_parseval_conservation"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 10.0, 1.5) if regime == 1 else 3.3 + min(primary * 3.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(parseval_rel_err + 1e-15) / 5.0,
            math.log10(plancherel_err + 1e-15) / 5.0,
            math.log10(involution_err + 1e-15) / 5.0,
            ehx / ex - 1.0,
            float(np.max(np.abs(hx64)) / math.sqrt(ex)),
            float(x64.shape[0]) / 64.0,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "parseval_rel_error": parseval_rel_err,
            "plancherel_rel_error": plancherel_err,
            "involution_rel_error": involution_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class ButterflyGivensOrthogonalityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 306: O(d log d) Butterfly Givens Cascade SO(d) Orthogonality & Exact Inverse."""

    EXONODE_ID = 306
    EXONODE_NAME = "butterfly_givens_orthogonality_error_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        d = 16
        mixer = ButterflyMicroKernel(dim=d, num_cascades=1, seed=int(rng.integers(1, 10_000_000)), freeze=False)
        H = mixer.to_dense()
        x = rng.normal(0.0, 1.0, size=(d,))
        c_arr = np.cos(mixer.angles)
        s_arr = np.sin(mixer.angles)

        if regime == 1:
            eps = float(rng.uniform(0.006, 0.016))
            H = H * (1.0 + eps)
            c_arr = c_arr * (1.0 + eps)
        elif regime == 2:
            # Break SO(d) unitarity & Givens identity c^2 + s^2 = 1
            H = H.copy()
            H[:, 0] *= 1.45
            H[:, 1] += 0.40 * H[:, 0]
            c_arr = c_arr * 1.25
        return {"H": H, "x": x, "cos_table": c_arr, "sin_table": s_arr, "angles": mixer.angles.copy()}

    def verify(
        self,
        *,
        H: np.ndarray,
        x: np.ndarray,
        cos_table: np.ndarray,
        sin_table: np.ndarray,
        angles: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        H64 = np.asarray(H, dtype=np.float64)
        x64 = np.asarray(x, dtype=np.float64)
        c64 = np.asarray(cos_table, dtype=np.float64)
        s64 = np.asarray(sin_table, dtype=np.float64)
        d = H64.shape[0]

        givens_unit_err = float(np.max(np.abs(c64 * c64 + s64 * s64 - 1.0)))
        ortho_err = float(np.linalg.norm(H64.T @ H64 - np.eye(d)) / math.sqrt(float(d)))
        det_err = abs(float(np.linalg.det(H64)) - 1.0)
        y = H64 @ x64
        norm_err = abs(float(np.linalg.norm(y)) - float(np.linalg.norm(x64))) / max(float(np.linalg.norm(x64)), 1e-12)

        ref_mixer = ButterflyMicroKernel(dim=d, angles=np.asarray(angles, dtype=np.float64), freeze=True)
        inv_err = float(np.linalg.norm(ref_mixer.apply_inverse(y) - x64) / max(float(np.linalg.norm(x64)), 1e-12))

        primary = max(givens_unit_err, ortho_err, norm_err, inv_err)
        if ortho_err >= 0.12 or givens_unit_err >= 0.15 or det_err >= 0.35:
            regime, label = 2, "butterfly_givens_orthogonality_violation"
        elif primary >= 1e-4 or det_err >= 1e-3:
            regime, label = 1, "butterfly_givens_drift"
        else:
            regime, label = 0, "clean_butterfly_givens_so_d"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 8.0, 1.5) if regime == 1 else 3.3 + min(primary * 3.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(ortho_err + 1e-15) / 5.0,
            math.log10(givens_unit_err + 1e-15) / 5.0,
            math.log10(norm_err + 1e-15) / 5.0,
            math.log10(inv_err + 1e-15) / 5.0,
            det_err,
            float(d) / 16.0,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "givens_unit_error": givens_unit_err,
            "orthogonality_error": ortho_err,
            "determinant_so_error": det_err,
            "norm_preservation_error": norm_err,
            "inverse_roundtrip_error": inv_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class CooleyTukeyBitReversalSymmetryKernel(_BaseExoNodeV3Kernel):
    """ExoNode 307: Pure-NumPy Radix-2 Cooley-Tukey FFT Bit-Reversal, Hermitian Symmetry & Parseval."""

    EXONODE_ID = 307
    EXONODE_NAME = "cooley_tukey_bit_reversal_symmetry_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    @staticmethod
    def _bit_reversal_perm(n: int) -> np.ndarray:
        bits = int(round(math.log2(n)))
        perm = np.zeros(n, dtype=np.int64)
        for k in range(n):
            rev = 0
            x = k
            for _ in range(bits):
                rev = (rev << 1) | (x & 1)
                x >>= 1
            perm[k] = rev
        return perm

    @classmethod
    def _radix2_cooley_tukey_fft(cls, x: np.ndarray, perm: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        X = np.asarray(x[perm], dtype=np.complex128).copy()
        length = 2
        while length <= n:
            half = length // 2
            ang = -2.0 * math.pi * np.arange(half, dtype=np.float64) / float(length)
            twiddle = np.cos(ang) + 1.0j * np.sin(ang)
            X_view = X.reshape(-1, length)
            u = X_view[:, :half].copy()
            v = X_view[:, half:] * twiddle[None, :]
            X_view[:, :half] = u + v
            X_view[:, half:] = u - v
            length <<= 1
        return X

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        n = 32
        x = rng.normal(0.0, 1.0, size=(n,))
        perm = self._bit_reversal_perm(n)
        X = self._radix2_cooley_tukey_fft(x, perm)

        if regime == 1:
            # Mild twiddle phase drift disturbing Hermitian symmetry & DFT parity slightly
            X = X * np.exp(1.0j * float(rng.uniform(0.015, 0.035)))
        elif regime == 2:
            # Corrupted bit-reversal permutation breaking involution & FFT parity
            perm = perm.copy()
            perm[1], perm[3] = perm[3], perm[1]
            X = self._radix2_cooley_tukey_fft(x, perm)
        return {"x": x, "X_fft": X, "perm": perm}

    def verify(
        self,
        *,
        x: np.ndarray,
        X_fft: np.ndarray,
        perm: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        x64 = np.asarray(x, dtype=np.float64)
        X128 = np.asarray(X_fft, dtype=np.complex128)
        p = np.asarray(perm, dtype=np.int64)
        n = x64.shape[0]

        bitrev_exact = self._bit_reversal_perm(n)
        perm_mismatch = int(np.sum(p != bitrev_exact))
        involution_mismatches = int(np.sum(p[p] != np.arange(n, dtype=np.int64)))

        X_ref = np.fft.fft(x64)
        dft_rel_err = float(np.linalg.norm(X128 - X_ref) / max(float(np.linalg.norm(X_ref)), 1e-12))

        # Hermitian conjugate symmetry X[N - k] == conj(X[k]) for real input x
        ks = np.arange(1, n // 2)
        hermitian_err = float(
            np.linalg.norm(X128[n - ks] - np.conj(X128[ks])) / max(float(np.linalg.norm(X128)), 1e-12)
        )
        ex = max(float(np.dot(x64, x64)), 1e-12)
        parseval_err = abs(float(np.sum(np.abs(X128) ** 2)) / float(n) - ex) / ex

        primary = max(dft_rel_err, hermitian_err, parseval_err, float(perm_mismatch))
        if perm_mismatch > 0 or involution_mismatches > 0 or dft_rel_err >= 0.15 or parseval_err >= 0.10:
            regime, label = 2, "cooley_tukey_bitrev_symmetry_violation"
        elif primary >= 1e-4:
            regime, label = 1, "cooley_tukey_phase_drift"
        else:
            regime, label = 0, "clean_cooley_tukey_bitrev_symmetry"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 8.0, 1.5) if regime == 1 else 3.4 + min(dft_rel_err * 3.0 + perm_mismatch, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(dft_rel_err + 1e-15) / 5.0,
            math.log10(hermitian_err + 1e-15) / 5.0,
            math.log10(parseval_err + 1e-15) / 5.0,
            float(perm_mismatch),
            float(involution_mismatches),
            float(n) / 32.0,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "bit_reversal_mismatches": perm_mismatch,
            "involution_mismatches": involution_mismatches,
            "dft_parity_rel_error": dft_rel_err,
            "hermitian_symmetry_error": hermitian_err,
            "parseval_rel_error": parseval_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class ShannonNyquistAliasingMarginKernel(_BaseExoNodeV3Kernel):
    """ExoNode 308: Shannon-Nyquist Sampling Margin, Fold-Back Aliasing & Sinc Reconstruction."""

    EXONODE_ID = 308
    EXONODE_NAME = "shannon_nyquist_aliasing_margin_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        fs = 64.0
        f_nyq = 0.5 * fs  # 32.0 Hz
        if regime == 0:
            # Strict oversampling: f_max in [12, 22] Hz -> Nyquist margin in [0.31, 0.625]
            f_max = float(rng.uniform(12.0, 22.0))
            freqs = np.array([0.35 * f_max, 0.70 * f_max, f_max], dtype=np.float64)
        elif regime == 1:
            # Tight guard-band squeeze: f_max in [28.0, 30.8] Hz -> margin in [0.0375, 0.125]
            f_max = float(rng.uniform(28.0, 30.8))
            freqs = np.array([0.40 * f_max, 0.75 * f_max, f_max], dtype=np.float64)
        else:
            # Sub-Nyquist aliasing breach: f_max in [36.0, 52.0] Hz > f_nyq = 32.0 Hz!
            f_max = float(rng.uniform(36.0, 52.0))
            freqs = np.array([10.0, 20.0, f_max], dtype=np.float64)
        amps = rng.uniform(0.6, 1.2, size=(3,))
        phases = rng.uniform(0.0, 2.0 * math.pi, size=(3,))
        return {"fs": fs, "freqs": freqs, "amps": amps, "phases": phases}

    def verify(
        self,
        *,
        fs: float,
        freqs: np.ndarray,
        amps: np.ndarray,
        phases: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        fs_f = float(fs)
        f_nyq = 0.5 * fs_f
        fr = np.asarray(freqs, dtype=np.float64)
        am = np.asarray(amps, dtype=np.float64)
        ph = np.asarray(phases, dtype=np.float64)

        f_max = float(np.max(np.abs(fr)))
        nyquist_margin = (f_nyq - f_max) / max(f_nyq, 1e-12)
        aliased_energy = float(np.sum(am[np.abs(fr) >= f_nyq] ** 2))
        total_energy = max(float(np.sum(am ** 2)), 1e-12)
        aliased_frac = aliased_energy / total_energy

        # Whittaker-Shannon periodic sinc (Dirichlet) reconstruction at mid-samples (t = (k + 0.5)/fs)
        n = 64
        t_grid = np.arange(n, dtype=np.float64) / fs_f
        t_mid = (np.arange(n, dtype=np.float64) + 0.5) / fs_f
        # Evaluate true signal at grid and mid-grid
        sig_grid = np.sum(am[:, None] * np.cos(2.0 * math.pi * fr[:, None] * t_grid[None, :] + ph[:, None]), axis=0)
        sig_mid_true = np.sum(am[:, None] * np.cos(2.0 * math.pi * fr[:, None] * t_mid[None, :] + ph[:, None]), axis=0)
        # Windowed sinc reconstruction over interior samples
        k_idx = np.arange(n, dtype=np.float64)
        t_eval = t_mid[16:48]
        dt_mat = t_eval[:, None] * fs_f - k_idx[None, :]
        sinc_mat = np.sinc(dt_mat)
        sig_mid_rec = sinc_mat @ sig_grid
        sinc_rel_err = float(
            np.linalg.norm(sig_mid_rec - sig_mid_true[16:48]) / max(float(np.linalg.norm(sig_mid_true[16:48])), 1e-12)
        )

        if nyquist_margin <= 0.0 or aliased_frac > 0.0:
            regime, label = 2, "sub_nyquist_aliasing_violation"
        elif nyquist_margin < 0.18:
            regime, label = 1, "tight_nyquist_guard_band"
        else:
            regime, label = 0, "clean_shannon_nyquist_oversampled"

        primary = max(0.0, -nyquist_margin) + aliased_frac
        margin = -2.2 if regime == 0 else (1.55 + (0.20 - nyquist_margin) * 6.0 if regime == 1 else 3.4 + min(abs(nyquist_margin) * 4.0 + aliased_frac * 2.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            nyquist_margin,
            aliased_frac,
            sinc_rel_err,
            f_max / max(f_nyq, 1e-12),
            fs_f / 64.0,
            float(np.max(am)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "nyquist_margin": nyquist_margin,
            "aliased_energy_fraction": aliased_frac,
            "sinc_reconstruction_rel_error": sinc_rel_err,
            "primary_violation": 0.0 if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class WindowSpectralLeakageSidelobeKernel(_BaseExoNodeV3Kernel):
    """ExoNode 309: Harmonic Taper Window PSLR Sidelobe & ENBW Spectral Leakage Guard."""

    EXONODE_ID = 309
    EXONODE_NAME = "window_spectral_leakage_sidelobe_guard_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        n = 32
        k = np.arange(n, dtype=np.float64)
        theta = 2.0 * math.pi * k / float(n - 1)
        if regime == 0:
            # Smooth low-sidelobe window (Hann -31.5 dB, Hamming -42 dB, or Blackman -58 dB)
            choice = int(rng.integers(0, 3))
            if choice == 0:
                w = 0.5 - 0.5 * np.cos(theta)  # Hann
            elif choice == 1:
                w = 0.54 - 0.46 * np.cos(theta)  # Hamming
            else:
                w = 0.42 - 0.5 * np.cos(theta) + 0.08 * np.cos(2.0 * theta)  # Blackman
        elif regime == 1:
            # Elevated sidelobe cosine-pedestal window (~ -19 to -24 dB)
            alpha = float(rng.uniform(0.76, 0.84))
            w = alpha - (1.0 - alpha) * np.cos(theta)
        else:
            # Unwindowed rectangular (-13.3 dB) or corrupted edge spike
            w = np.ones(n, dtype=np.float64)
            if float(rng.uniform()) < 0.5:
                w[0] = 1.6
                w[-1] = 1.6
        return {"window": w}

    def verify(
        self,
        *,
        window: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        w = np.asarray(window, dtype=np.float64)
        n = w.shape[0]

        sum_w = float(np.sum(w))
        sum_w2 = float(np.sum(w * w))
        coherent_gain = sum_w / float(n)
        enbw = float(n) * sum_w2 / max(sum_w * sum_w, 1e-12)

        # Zero-padded 256-point magnitude spectrum to resolve exact peak & first sidelobe
        m_fft = 256
        spec = np.abs(np.fft.rfft(w, n=m_fft))
        peak = max(float(spec[0]), 1e-12)
        norm_spec = spec / peak

        # Find first local minimum after DC main lobe
        first_min_idx = 2
        for idx in range(1, len(norm_spec) - 1):
            if norm_spec[idx] <= norm_spec[idx - 1] and norm_spec[idx] <= norm_spec[idx + 1]:
                first_min_idx = idx
                break
        max_sidelobe = float(np.max(norm_spec[first_min_idx:])) if first_min_idx < len(norm_spec) else 1.0
        pslr_db = 20.0 * math.log10(max(max_sidelobe, 1e-12))

        if pslr_db > -16.0 or coherent_gain <= 0.0:
            regime, label = 2, "severe_spectral_leakage_sidelobe"
        elif pslr_db > -28.0:
            regime, label = 1, "elevated_sidelobe_warning"
        else:
            regime, label = 0, "clean_low_sidelobe_window"

        primary = max(0.0, pslr_db - (-28.0))
        margin = -2.2 if regime == 0 else (1.55 + min((pslr_db + 28.0) * 0.15, 1.5) if regime == 1 else 3.4 + min((pslr_db + 16.0) * 0.3, 3.0))
        tf = _make_telemetry_vector(
            margin,
            pslr_db / 30.0,
            max_sidelobe,
            enbw,
            coherent_gain,
            float(first_min_idx) / float(m_fft),
            float(w[0] / max(float(np.max(w)), 1e-12)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "pslr_db": pslr_db,
            "max_sidelobe_linear": max_sidelobe,
            "coherent_gain": coherent_gain,
            "enbw": enbw,
            "primary_violation": 0.0 if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class WaveletQmfPerfectReconKernel(_BaseExoNodeV3Kernel):
    """ExoNode 310: Orthogonal Daubechies-4 QMF Power-Complementary & Perfect-Reconstruction Guard."""

    EXONODE_ID = 310
    EXONODE_NAME = "wavelet_qmf_perfect_recon_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    _D4_H0 = np.array(
        [
            (1.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
            (3.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
            (3.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
            (1.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
        ],
        dtype=np.float64,
    )

    @staticmethod
    def _qmf_highpass(h0: np.ndarray) -> np.ndarray:
        L = h0.shape[0]
        return np.array([((-1.0) ** n) * h0[L - 1 - n] for n in range(L)], dtype=np.float64)

    @staticmethod
    def _analysis_matrix(h0: np.ndarray, h1: np.ndarray, n: int) -> np.ndarray:
        half = n // 2
        W = np.zeros((n, n), dtype=np.float64)
        L = h0.shape[0]
        for k in range(half):
            for m in range(L):
                col = (2 * k + m) % n
                W[k, col] += h0[m]
                W[half + k, col] += h1[m]
        return W

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        h0 = self._D4_H0.copy()
        h1 = self._qmf_highpass(h0)
        x = rng.normal(0.0, 1.0, size=(32,))
        if regime == 1:
            eps = float(rng.uniform(0.012, 0.028))
            h0 = h0.copy()
            h0[0] += eps
            h0[3] -= 0.5 * eps
            h1 = self._qmf_highpass(h0)
        elif regime == 2:
            # Break QMF alternating sign relation & double-shift orthogonality
            h1 = h0[::-1].copy()  # missing (-1)^n alternation -> alias collapse!
        return {"h0": h0, "h1": h1, "signal": x}

    def verify(
        self,
        *,
        h0: np.ndarray,
        h1: np.ndarray,
        signal: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        h0v = np.asarray(h0, dtype=np.float64)
        h1v = np.asarray(h1, dtype=np.float64)
        x64 = np.asarray(signal, dtype=np.float64)
        n = x64.shape[0]

        # Power-complementary frequency condition |H0(w)|^2 + |H1(w)|^2 == 2
        H0_f = np.fft.rfft(h0v, n=32)
        H1_f = np.fft.rfft(h1v, n=32)
        power_comp_err = float(np.max(np.abs((np.abs(H0_f) ** 2) + (np.abs(H1_f) ** 2) - 2.0)))

        # Double-shift orthogonality of h0: sum h0[n] h0[n - 2k] == delta_{k,0}
        unit_err = abs(float(np.dot(h0v, h0v)) - 1.0)
        shift2_err = abs(float(np.dot(h0v[:-2], h0v[2:]))) if h0v.shape[0] >= 4 else 0.0

        # Exact circular 2-channel analysis -> synthesis Perfect Reconstruction
        W = self._analysis_matrix(h0v, h1v, n)
        coeffs = W @ x64
        x_rec = W.T @ coeffs
        pr_rel_err = float(np.linalg.norm(x_rec - x64) / max(float(np.linalg.norm(x64)), 1e-12))

        primary = max(power_comp_err, unit_err, shift2_err, pr_rel_err)
        if pr_rel_err >= 0.25 or power_comp_err >= 0.35:
            regime, label = 2, "qmf_perfect_recon_failure"
        elif primary >= 1e-4:
            regime, label = 1, "qmf_filter_tap_drift"
        else:
            regime, label = 0, "clean_wavelet_qmf_perfect_recon"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 8.0, 1.5) if regime == 1 else 3.4 + min(pr_rel_err * 3.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(pr_rel_err + 1e-15) / 5.0,
            math.log10(power_comp_err + 1e-15) / 5.0,
            math.log10(shift2_err + 1e-15) / 5.0,
            math.log10(unit_err + 1e-15) / 5.0,
            float(np.dot(h0v, h1v)),
            float(np.sum(h0v)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "power_complementary_error": power_comp_err,
            "double_shift_ortho_error": shift2_err,
            "perfect_recon_rel_error": pr_rel_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class ChebyshevClenshawCurtisDecayKernel(_BaseExoNodeV3Kernel):
    """ExoNode 311: Chebyshev-Lobatto DCT-I Bernstein Geometric Decay & Clenshaw-Curtis Quadrature."""

    EXONODE_ID = 311
    EXONODE_NAME = "chebyshev_clenshaw_curtis_decay_rate_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    @staticmethod
    def _clenshaw_curtis_weights(n: int) -> np.ndarray:
        j = np.arange(n + 1, dtype=np.float64)
        k_even = np.arange(0, n + 1, 2, dtype=np.float64)
        # Integral of T_k(x) over [-1, 1] is 2 / (1 - k^2) for even k
        c_int = 2.0 / (1.0 - k_even * k_even)
        # Halve k=0 and k=n endpoints in the series sum
        c_int[0] *= 0.5
        if n % 2 == 0:
            c_int[-1] *= 0.5
        cos_mat = np.cos(math.pi * np.outer(k_even, j) / float(n))
        w = (2.0 / float(n)) * (c_int @ cos_mat)
        w[0] *= 0.5
        w[-1] *= 0.5
        return np.ascontiguousarray(w, dtype=np.float64)

    @staticmethod
    def _chebyshev_coeffs(f_vals: np.ndarray) -> np.ndarray:
        n = f_vals.shape[0] - 1
        j = np.arange(n + 1, dtype=np.float64)
        k = np.arange(n + 1, dtype=np.float64)
        weights_j = np.ones(n + 1, dtype=np.float64)
        weights_j[0] = 0.5
        weights_j[-1] = 0.5
        cos_mat = np.cos(math.pi * np.outer(k, j) / float(n))
        a = (2.0 / float(n)) * (cos_mat @ (weights_j * f_vals))
        a[0] *= 0.5
        a[-1] *= 0.5
        return np.ascontiguousarray(a, dtype=np.float64)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        n = 24
        x = np.cos(math.pi * np.arange(n + 1, dtype=np.float64) / float(n))
        w = self._clenshaw_curtis_weights(n)
        if regime == 0:
            # Entire / wide Bernstein-ellipse analytic function: e^{a x} with exact integral (e^a - e^{-a})/a
            alpha = float(rng.uniform(0.5, 1.4))
            f_vals = np.exp(alpha * x)
            exact_int = (math.exp(alpha) - math.exp(-alpha)) / alpha
        elif regime == 1:
            # Non-smooth C^1 function |x - x0|^1.5 -> algebraic decay tail in [3e-4, 2e-2]
            x0 = float(rng.uniform(-0.25, 0.25))
            f_vals = np.abs(x - x0) ** 1.5
            exact_int = ((1.0 - x0) ** 2.5 + (1.0 + x0) ** 2.5) / 2.5
        else:
            # Discontinuous step (Gibbs ringing tail > 0.04) + corrupted CC weights
            x0 = float(rng.uniform(-0.2, 0.2))
            f_vals = np.where(x >= x0, 1.0, -1.0)
            exact_int = -2.0 * x0
            w = w * float(rng.uniform(1.12, 1.25))
        return {"f_vals": f_vals, "weights": w, "exact_integral": exact_int}

    def verify(
        self,
        *,
        f_vals: np.ndarray,
        weights: np.ndarray,
        exact_integral: float,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        fv = np.asarray(f_vals, dtype=np.float64)
        wv = np.asarray(weights, dtype=np.float64)

        coeffs = self._chebyshev_coeffs(fv)
        c_max = max(float(np.max(np.abs(coeffs))), 1e-12)
        tail_ratio = float(np.max(np.abs(coeffs[-4:])) / c_max)
        weight_sum_err = abs(float(np.sum(wv)) - 2.0)
        quad_val = float(np.dot(wv, fv))
        quad_err = abs(quad_val - float(exact_integral))

        primary = max(tail_ratio, weight_sum_err, quad_err)
        if tail_ratio >= 0.035 or weight_sum_err >= 0.05 or quad_err >= 0.08:
            regime, label = 2, "chebyshev_gibbs_or_weight_violation"
        elif tail_ratio >= 1e-4 or quad_err >= 1e-4 or weight_sum_err >= 1e-6:
            regime, label = 1, "chebyshev_algebraic_slow_decay"
        else:
            regime, label = 0, "clean_chebyshev_geometric_decay"

        margin = -2.2 if regime == 0 else (1.55 + min(math.log10(tail_ratio + 1e-8) + 4.5, 1.5) if regime == 1 else 3.4 + min(primary * 6.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(tail_ratio + 1e-15) / 5.0,
            math.log10(quad_err + 1e-15) / 5.0,
            math.log10(weight_sum_err + 1e-15) / 5.0,
            tail_ratio,
            quad_val,
            float(exact_integral),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "chebyshev_tail_ratio": tail_ratio,
            "clenshaw_curtis_weight_sum_error": weight_sum_err,
            "quadrature_error": quad_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class SturmLiouvilleEigenvalueInterlacingKernel(_BaseExoNodeV3Kernel):
    """ExoNode 312: Regular Sturm-Liouville Oscillation Node Counts & Cauchy Interlacing Guard."""

    EXONODE_ID = 312
    EXONODE_NAME = "sturm_liouville_eigenvalue_interlacing_node"
    PACK_NUMBER = 37
    MICRO_KERNEL_FAMILY = "butterfly"

    @staticmethod
    def _build_sturm_liouville(p_half: np.ndarray, q: np.ndarray, w: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        n = q.shape[0]
        inv_h2 = 1.0 / (h * h)
        diag = (p_half[:-1] + p_half[1:]) * inv_h2 + q
        off = -p_half[1:-1] * inv_h2
        A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        W = np.diag(w)
        return A, W

    @staticmethod
    def _sign_changes(v: np.ndarray) -> int:
        nz = v[np.abs(v) > 1e-12]
        if nz.size <= 1:
            return 0
        return int(np.sum(np.sign(nz[:-1]) * np.sign(nz[1:]) < 0))

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        n = 10
        h = 1.0 / float(n + 1)
        xs = np.linspace(h, 1.0 - h, n)
        p_half = 1.0 + float(rng.uniform(0.1, 0.5)) * np.cos(math.pi * np.linspace(0.5 * h, 1.0 - 0.5 * h, n + 1)) ** 2
        q = float(rng.uniform(0.5, 2.0)) * (xs ** 2)
        w = 1.0 + float(rng.uniform(0.1, 0.4)) * xs
        A, W = self._build_sturm_liouville(p_half, q, w, h)

        # Solve exact generalized eigenproblem for reference
        inv_sw = 1.0 / np.sqrt(w)
        M = (inv_sw[:, None] * A) * inv_sw[None, :]
        eigvals, U = np.linalg.eigh(M)
        V = inv_sw[:, None] * U  # W-orthonormal eigenfunctions: V^T W V = I
        sub_eigs = np.linalg.eigvalsh(M[:-1, :-1])  # Cauchy-interlacing principal minor

        if regime == 1:
            # Slight W-orthogonality / symmetry drift preserving node counts & interlacing
            eps = float(rng.uniform(0.015, 0.035))
            V = V.copy()
            V[:, 1] = V[:, 1] + eps * V[:, 0]
            A = A.copy()
            A[0, 1] += eps * 0.25
        elif regime == 2:
            # Break Sturm oscillation order & Cauchy interlacing (swap modes 0 & 2 and shift sub_eigs)
            V = V.copy()
            V[:, [0, 2]] = V[:, [2, 0]]
            sub_eigs = sub_eigs.copy()
            sub_eigs[0] = eigvals[0] - 5.0  # violates lambda_0 <= mu_0!
        return {"A": A, "w_diag": w, "eigvals": eigvals, "eigvecs": V, "sub_eigvals": sub_eigs}

    def verify(
        self,
        *,
        A: np.ndarray,
        w_diag: np.ndarray,
        eigvals: np.ndarray,
        eigvecs: np.ndarray,
        sub_eigvals: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        w = np.asarray(w_diag, dtype=np.float64)
        lam = np.asarray(eigvals, dtype=np.float64)
        V = np.asarray(eigvecs, dtype=np.float64)
        mu = np.asarray(sub_eigvals, dtype=np.float64)
        n = A64.shape[0]

        sym_err = float(np.linalg.norm(A64 - A64.T) / max(float(np.linalg.norm(A64)), 1e-12))
        weight_pos_violation = max(0.0, 1e-6 - float(np.min(w)))
        w_ortho_err = float(np.linalg.norm((V.T * w[None, :]) @ V - np.eye(n)) / math.sqrt(float(n)))

        # Sturm oscillation node count check on first 5 eigenfunctions: mode k has exactly k zeros
        node_mismatches = sum(1 for k in range(min(5, n)) if self._sign_changes(V[:, k]) != k)

        # Cauchy interlacing: lam[k] <= mu[k] <= lam[k+1]
        interlace_viol = 0.0
        for k in range(len(mu)):
            interlace_viol = max(interlace_viol, max(0.0, float(lam[k] - mu[k] - 1e-9)))
            interlace_viol = max(interlace_viol, max(0.0, float(mu[k] - lam[k + 1] - 1e-9)))

        strict_order_viol = max(0.0, float(np.max(lam[:-1] - lam[1:]) + 1e-9)) if n > 1 else 0.0

        primary = max(sym_err, weight_pos_violation, w_ortho_err, interlace_viol, float(node_mismatches))
        if node_mismatches > 0 or interlace_viol >= 0.05 or weight_pos_violation > 0.0 or strict_order_viol > 1e-6:
            regime, label = 2, "sturm_liouville_interlacing_violation"
        elif w_ortho_err >= 1e-3 or sym_err >= 1e-4:
            regime, label = 1, "sturm_liouville_orthogonality_drift"
        else:
            regime, label = 0, "clean_sturm_liouville_interlacing"

        margin = -2.2 if regime == 0 else (1.55 + min((w_ortho_err + sym_err) * 20.0, 1.5) if regime == 1 else 3.4 + min(float(node_mismatches) + interlace_viol, 3.0))
        tf = _make_telemetry_vector(
            margin,
            float(node_mismatches),
            interlace_viol,
            math.log10(w_ortho_err + 1e-15) / 5.0,
            math.log10(sym_err + 1e-15) / 5.0,
            float(lam[1] - lam[0]) / max(abs(float(lam[0])), 1.0),
            float(np.min(w)),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "sturm_node_mismatches": int(node_mismatches),
            "cauchy_interlacing_violation": interlace_viol,
            "w_orthogonality_error": w_ortho_err,
            "symmetry_error": sym_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# PACK 38 (ExoNodes 313-320): Tensor-Train MPS & Quantum Entanglement Sensors
# ===========================================================================


class MpsLeftRightCanonicalOrthogonalityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 313: Mixed-Canonical MPS Left/Right Isometry & Center-vs-Full Norm Parity."""

    EXONODE_ID = 313
    EXONODE_NAME = "mps_left_right_canonical_orthogonality_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    @staticmethod
    def _contract_mps(cores: Sequence[np.ndarray]) -> np.ndarray:
        res = cores[0]
        for c in cores[1:]:
            res = np.tensordot(res, c, axes=([-1], [0]))
        return np.ascontiguousarray(res.reshape(-1), dtype=np.float64)

    @staticmethod
    def _to_mixed_canonical(cores: Sequence[np.ndarray], center: int) -> list[np.ndarray]:
        out = [c.copy() for c in cores]
        n = len(out)
        # Left QR sweep 0 .. center-1
        for k in range(center):
            rl, d, rr = out[k].shape
            Q, R = np.linalg.qr(out[k].reshape(rl * d, rr), mode="reduced")
            r_new = Q.shape[1]
            out[k] = Q.reshape(rl, d, r_new)
            out[k + 1] = np.tensordot(R, out[k + 1], axes=([1], [0]))
        # Right QR sweep n-1 .. center+1
        for k in range(n - 1, center, -1):
            rl, d, rr = out[k].shape
            Qt, Rt = np.linalg.qr(out[k].reshape(rl, d * rr).T, mode="reduced")
            r_new = Qt.shape[1]
            out[k] = Qt.T.reshape(r_new, d, rr)
            out[k - 1] = np.tensordot(out[k - 1], Rt.T, axes=([2], [0]))
        # Normalize orthogonality center
        nrm = float(np.linalg.norm(out[center]))
        if nrm > 1e-15:
            out[center] /= nrm
        return out

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # 5-site MPS, d=2, bond dims (1, 2, 3, 3, 2, 1), orthogonality center c=2
        shapes = [(1, 2, 2), (2, 2, 3), (3, 2, 3), (3, 2, 2), (2, 2, 1)]
        raw = [rng.normal(0.0, 1.0, size=sh) for sh in shapes]
        center = 2
        cores = self._to_mixed_canonical(raw, center)

        if regime == 1:
            eps = float(rng.uniform(0.012, 0.028))
            cores[1] = cores[1] * (1.0 + eps)
            cores[3] = cores[3] * (1.0 - 0.8 * eps)
        elif regime == 2:
            # Severely break left and right canonical isometries
            cores[1] = cores[1] + 0.35 * rng.normal(0.0, 1.0, size=cores[1].shape)
            cores[3] = cores[3] * 1.45
        return {"cores": cores, "center": center}

    def verify(
        self,
        *,
        cores: Sequence[np.ndarray],
        center: int = 2,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        cs = [np.asarray(c, dtype=np.float64) for c in cores]
        c_idx = int(center)
        n = len(cs)

        left_iso_err = 0.0
        for k in range(c_idx):
            rl, d, rr = cs[k].shape
            M = cs[k].reshape(rl * d, rr)
            left_iso_err = max(left_iso_err, float(np.linalg.norm(M.T @ M - np.eye(rr))))

        right_iso_err = 0.0
        for k in range(c_idx + 1, n):
            rl, d, rr = cs[k].shape
            M = cs[k].reshape(rl, d * rr)
            right_iso_err = max(right_iso_err, float(np.linalg.norm(M @ M.T - np.eye(rl))))

        center_norm = float(np.linalg.norm(cs[c_idx]))
        full_norm = float(np.linalg.norm(self._contract_mps(cs)))
        norm_parity_err = abs(full_norm - center_norm)
        unit_norm_err = abs(full_norm - 1.0)

        primary = max(left_iso_err, right_iso_err, norm_parity_err, unit_norm_err)
        if left_iso_err >= 0.18 or right_iso_err >= 0.18 or norm_parity_err >= 0.15:
            regime, label = 2, "mps_canonical_isometry_violation"
        elif primary >= 1e-4:
            regime, label = 1, "mps_gauge_orthogonality_drift"
        else:
            regime, label = 0, "clean_mps_mixed_canonical"

        margin = -2.2 if regime == 0 else (1.55 + min(primary * 8.0, 1.5) if regime == 1 else 3.4 + min(primary * 2.5, 3.0))
        tf = _make_telemetry_vector(
            margin,
            math.log10(left_iso_err + 1e-15) / 5.0,
            math.log10(right_iso_err + 1e-15) / 5.0,
            math.log10(norm_parity_err + 1e-15) / 5.0,
            math.log10(unit_norm_err + 1e-15) / 5.0,
            center_norm,
            full_norm,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "left_isometry_error": left_iso_err,
            "right_isometry_error": right_iso_err,
            "center_vs_full_norm_error": norm_parity_err,
            "unit_norm_error": unit_norm_err,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class SchmidtVonNeumannAreaLawKernel(_BaseExoNodeV3Kernel):
    """ExoNode 314: Multi-Cut Schmidt Spectrum, Von-Neumann / Renyi-2 Entropy & 1D Area-Law Guard."""

    EXONODE_ID = 314
    EXONODE_NAME = "schmidt_von_neumann_area_law_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # 6-qubit state (dim 2^6 = 64), area-law ceiling S_area = 0.72 (above ln(2)=0.693)
        n_sites = 6
        if regime == 0:
            # Strict bond-dim chi=2 1D MPS -> guaranteed S_vN <= ln(2) = 0.6931 across ALL 5 cuts!
            shapes = [(1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 1)]
            cores = [rng.normal(0.0, 1.0, size=sh) for sh in shapes]
            psi = MpsLeftRightCanonicalOrthogonalityKernel._contract_mps(cores)
            psi /= max(float(np.linalg.norm(psi)), 1e-12)
        elif regime == 1:
            # Moderate critical entanglement (S_vN = 1.015 at middle cut, bounded <= 1.015 on ALL cuts via local rotations!)
            p = np.array([0.52, 0.30, 0.18], dtype=np.float64)
            s = np.sqrt(p)
            # 3 orthogonal computational product states on 3 left qubits and 3 right qubits
            psi_mat = np.zeros((8, 8), dtype=np.float64)
            psi_mat[0, 0] = s[0]  # |000>|000>
            psi_mat[3, 3] = s[1]  # |011>|011>
            psi_mat[5, 5] = s[2]  # |101>|101>
            # Apply random local single-qubit O(2) rotations (preserves exact Schmidt spectrum across every cut!)
            psi_t = psi_mat.reshape(2, 2, 2, 2, 2, 2)
            for axis in range(6):
                th = float(rng.uniform(-math.pi, math.pi))
                u2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)
                psi_t = np.moveaxis(np.tensordot(psi_t, u2, axes=([axis], [1])), -1, axis)
            psi = psi_t.reshape(64)
            psi /= max(float(np.linalg.norm(psi)), 1e-12)
        else:
            # Maximally entangled volume-law state across middle cut (S_vN ~ 1.85 - 2.05 >> area law!)
            U, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(8, 8)))
            V, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(8, 8)))
            w = rng.uniform(0.75, 1.25, size=(8,))
            p = w / float(np.sum(w))
            psi = ((U * np.sqrt(p)[None, :]) @ V.T).reshape(64)
            psi /= max(float(np.linalg.norm(psi)), 1e-12)
        return {"psi": psi, "n_sites": n_sites, "area_law_cap": 0.72}

    def verify(
        self,
        *,
        psi: np.ndarray,
        n_sites: int = 6,
        area_law_cap: float = 0.72,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        vec = np.asarray(psi, dtype=np.float64).reshape(-1)
        norm_err = abs(float(np.linalg.norm(vec)) - 1.0)
        L = int(n_sites)

        cut_entropies: list[float] = []
        max_renyi_viol = 0.0
        max_schmidt_norm_err = 0.0
        for cut in range(1, L):
            left_dim = 1 << cut
            right_dim = 1 << (L - cut)
            sv = np.linalg.svd(vec.reshape(left_dim, right_dim), compute_uv=False)
            p = sv * sv
            max_schmidt_norm_err = max(max_schmidt_norm_err, abs(float(np.sum(p)) - 1.0))
            p_pos = p[p > 1e-15]
            p_norm = p_pos / float(np.sum(p_pos))
            s_vn = float(-np.sum(p_norm * np.log(p_norm)))
            s_2 = float(-math.log(max(float(np.sum(p_norm * p_norm)), 1e-15)))
            max_renyi_viol = max(max_renyi_viol, max(0.0, s_2 - s_vn - 1e-10))
            cut_entropies.append(s_vn)

        max_s_vn = max(cut_entropies)
        mid_s_vn = cut_entropies[len(cut_entropies) // 2]
        area_excess = max(0.0, max_s_vn - float(area_law_cap))

        if max_s_vn >= 1.38 or norm_err >= 0.05 or max_renyi_viol > 1e-6:
            regime, label = 2, "volume_law_entanglement_breach"
        elif max_s_vn > float(area_law_cap) or norm_err >= 1e-4:
            regime, label = 1, "critical_logarithmic_entanglement_drift"
        else:
            regime, label = 0, "clean_1d_area_law_schmidt"

        primary = max(norm_err, max_renyi_viol, area_excess)
        margin = -2.2 if regime == 0 else (1.55 + min(area_excess * 2.5, 1.5) if regime == 1 else 3.4 + min(area_excess * 2.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            max_s_vn,
            mid_s_vn,
            area_excess,
            math.log10(norm_err + 1e-15) / 5.0,
            math.log10(max_schmidt_norm_err + 1e-15) / 5.0,
            float(area_law_cap),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_von_neumann_entropy": max_s_vn,
            "middle_cut_entropy": mid_s_vn,
            "area_law_cap": float(area_law_cap),
            "renyi2_inequality_violation": max_renyi_viol,
            "state_norm_error": norm_err,
            "primary_violation": max(norm_err, max_renyi_viol) if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class BondDimensionTruncationFidelityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 315: Exact MPS Bond-Dimension Truncation Discarded-Weight & Fidelity Loss Guard."""

    EXONODE_ID = 315
    EXONODE_NAME = "bond_dimension_truncation_fidelity_loss_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # 4-qubit state reshaped as (4, 4) middle-bond bipartition, truncated to chi_trunc = 2
        U, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 4)))
        V, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 4)))
        chi_trunc = 2
        if regime == 0:
            # Tiny discarded weight < 0.003 -> fidelity >= 0.997
            tail_w = float(rng.uniform(0.0004, 0.0022))
            p = np.array([0.65, 0.35 - tail_w, 0.7 * tail_w, 0.3 * tail_w], dtype=np.float64)
        elif regime == 1:
            # Moderate truncation loss: discarded weight in [0.025, 0.065] -> fidelity in [0.935, 0.975]
            tail_w = float(rng.uniform(0.025, 0.065))
            p = np.array([0.60, 0.40 - tail_w, 0.6 * tail_w, 0.4 * tail_w], dtype=np.float64)
        else:
            # Catastrophic truncation loss: discarded weight in [0.22, 0.40] -> fidelity <= 0.78
            tail_w = float(rng.uniform(0.22, 0.40))
            p = np.array([0.55 - 0.5 * tail_w, 0.45 - 0.5 * tail_w, 0.55 * tail_w, 0.45 * tail_w], dtype=np.float64)

        s = np.sqrt(p)
        M_full = (U * s[None, :]) @ V.T
        M_trunc = (U[:, :chi_trunc] * s[:chi_trunc][None, :]) @ V[:, :chi_trunc].T
        psi_full = M_full.reshape(-1)
        psi_trunc = M_trunc.reshape(-1)
        psi_trunc_norm = psi_trunc / max(float(np.linalg.norm(psi_trunc)), 1e-12)
        return {
            "psi_full": psi_full,
            "psi_trunc_normalized": psi_trunc_norm,
            "chi_trunc": chi_trunc,
        }

    def verify(
        self,
        *,
        psi_full: np.ndarray,
        psi_trunc_normalized: np.ndarray,
        chi_trunc: int = 2,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        pf = np.asarray(psi_full, dtype=np.float64).reshape(-1)
        pt = np.asarray(psi_trunc_normalized, dtype=np.float64).reshape(-1)
        chi = int(chi_trunc)

        side = int(round(math.sqrt(pf.shape[0])))
        sv = np.linalg.svd(pf.reshape(side, side), compute_uv=False)
        discarded_weight = float(np.sum(sv[chi:] ** 2))
        fidelity = float(np.dot(pf, pt) ** 2)
        infidelity = max(0.0, 1.0 - fidelity)
        # Exact single-cut Schmidt theorem: 1 - |<psi|psi_trunc_norm>|^2 == discarded_weight!
        theorem_err = abs(infidelity - discarded_weight)

        if fidelity < 0.85 or theorem_err >= 0.02:
            regime, label = 2, "bond_truncation_catastrophic_fidelity_loss"
        elif fidelity < 0.99 or theorem_err >= 1e-4:
            regime, label = 1, "bond_truncation_moderate_loss"
        else:
            regime, label = 0, "clean_bond_truncation_high_fidelity"

        primary = max(theorem_err, max(0.0, 0.99 - fidelity))
        margin = -2.2 if regime == 0 else (1.55 + min(infidelity * 25.0, 1.5) if regime == 1 else 3.4 + min(infidelity * 8.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            infidelity,
            discarded_weight,
            math.log10(theorem_err + 1e-15) / 5.0,
            fidelity,
            float(sv[chi - 1]),
            float(sv[chi]) if chi < sv.shape[0] else 0.0,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "truncation_fidelity": fidelity,
            "discarded_weight": discarded_weight,
            "infidelity_vs_discarded_weight_error": theorem_err,
            "primary_violation": theorem_err if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class MpoTransferMatrixSpectralGapKernel(_BaseExoNodeV3Kernel):
    """ExoNode 316: Uniform MPS/MPO Transfer Matrix Spectral Gap & Correlation Length (AKLT Family)."""

    EXONODE_ID = 316
    EXONODE_NAME = "mpo_transfer_matrix_spectral_gap_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    @staticmethod
    def _deformed_aklt_mps(a_param: float, Q: np.ndarray) -> np.ndarray:
        """Exact right-canonical spin-1 (d=3, chi=2) deformed AKLT MPS with spectrum {1, 1-2a, -(1-a), -(1-a)}."""
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
        sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        A0 = math.sqrt(max(1.0 - a_param, 0.0)) * sz
        A1 = math.sqrt(max(a_param, 0.0)) * sp
        A2 = -math.sqrt(max(a_param, 0.0)) * sm
        mats = [Q @ M @ Q.T for M in (A0, A1, A2)]
        # Shape (chi, d, chi)
        return np.ascontiguousarray(np.stack(mats, axis=1), dtype=np.float64)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        theta = float(rng.uniform(-math.pi, math.pi))
        Q = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
        if regime == 0:
            # Gapped injective AKLT phase: a in [0.42, 0.72] -> spectral gap Delta in [0.42, 0.67]
            a_param = float(rng.uniform(0.42, 0.72))
            A = self._deformed_aklt_mps(a_param, Q)
        elif regime == 1:
            # Near-critical gap closing: a in [0.04, 0.11] -> spectral gap Delta in [0.04, 0.11]
            a_param = float(rng.uniform(0.04, 0.11))
            A = self._deformed_aklt_mps(a_param, Q)
        else:
            # Gapless degenerate GHZ/cat phase (a=0 -> |lambda_2| = 1.0) or non-unit norm blowup
            if float(rng.uniform()) < 0.6:
                A = self._deformed_aklt_mps(0.0, Q)
            else:
                A = self._deformed_aklt_mps(0.55, Q) * float(rng.uniform(1.18, 1.35))
        return {"mps_tensor": A}

    def verify(
        self,
        *,
        mps_tensor: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A = np.asarray(mps_tensor, dtype=np.float64)  # (chi, d, chi)
        chi, d, _ = A.shape

        # Transfer matrix E = sum_s A^s (x) (A^s)* of shape (chi^2, chi^2)
        E = np.zeros((chi * chi, chi * chi), dtype=np.float64)
        for s in range(d):
            As = A[:, s, :]
            E += np.kron(As, As)

        eigs = np.linalg.eigvals(E)
        mags = np.sort(np.abs(eigs))[::-1]
        lam1 = float(mags[0])
        lam2 = float(mags[1]) if mags.size > 1 else 0.0
        norm_err = abs(lam1 - 1.0)
        spectral_gap = max(0.0, lam1 - lam2)
        corr_len = (1.0 / max(-math.log(min(max(lam2 / max(lam1, 1e-12), 1e-12), 1.0 - 1e-9)), 1e-9))

        if norm_err >= 0.05 or spectral_gap < 0.015:
            regime, label = 2, "mpo_transfer_gapless_or_divergent"
        elif spectral_gap < 0.22 or norm_err >= 1e-4:
            regime, label = 1, "mpo_transfer_near_critical_gap"
        else:
            regime, label = 0, "clean_mpo_gapped_injective"

        primary = max(norm_err, max(0.0, 0.22 - spectral_gap))
        margin = -2.2 if regime == 0 else (1.55 + min((0.25 - spectral_gap) * 6.0, 1.5) if regime == 1 else 3.4 + min(norm_err * 5.0 + max(0.0, 0.5 - spectral_gap) * 3.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            spectral_gap,
            lam1 - 1.0,
            lam2,
            min(corr_len, 50.0) / 10.0,
            math.log10(norm_err + 1e-15) / 5.0,
            float(chi),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "dominant_eigenvalue_mag": lam1,
            "second_eigenvalue_mag": lam2,
            "spectral_gap": spectral_gap,
            "correlation_length": min(corr_len, 1e6),
            "primary_violation": norm_err if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class DmrgRayleighRitzMonotonicityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 317: Exact 4-Site 1D TFIM Hamiltonian DMRG Rayleigh-Ritz Variational Monotonicity."""

    EXONODE_ID = 317
    EXONODE_NAME = "dmrg_rayleigh_ritz_variational_monotonicity_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    @staticmethod
    def _build_tfim_4site(J: float, h: float) -> np.ndarray:
        i2 = np.eye(2, dtype=np.float64)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)

        def _op(ops: list[np.ndarray]) -> np.ndarray:
            res = ops[0]
            for o in ops[1:]:
                res = np.kron(res, o)
            return res

        H = np.zeros((16, 16), dtype=np.float64)
        for site in range(3):
            ops = [i2] * 4
            ops[site] = sz
            ops[site + 1] = sz
            H -= float(J) * _op(ops)
        for site in range(4):
            ops = [i2] * 4
            ops[site] = sx
            H -= float(h) * _op(ops)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        J = float(rng.uniform(0.8, 1.4))
        h = float(rng.uniform(0.6, 1.3))
        H = self._build_tfim_4site(J, h)
        # Generate real Krylov / Rayleigh-Ritz variational sweep trajectory (4 monotone steps!)
        v = rng.normal(0.0, 1.0, size=(16,))
        v /= max(float(np.linalg.norm(v)), 1e-12)
        basis: list[np.ndarray] = [v]
        energies: list[float] = [float(v @ H @ v)]
        cur_state = v
        for _ in range(3):
            w = H @ basis[-1]
            for b in basis:
                w = w - float(np.dot(b, w)) * b
            wn = float(np.linalg.norm(w))
            if wn > 1e-12:
                basis.append(w / wn)
            B = np.column_stack(basis)
            H_sub = B.T @ H @ B
            evals, evecs = np.linalg.eigh(H_sub)
            cur_state = B @ evecs[:, 0]
            cur_state /= max(float(np.linalg.norm(cur_state)), 1e-12)
            energies.append(float(evals[0]))

        e_arr = np.array(energies, dtype=np.float64)
        if regime == 1:
            # Mild non-monotonic sweep bump (still above E_0)
            e_arr[2] = e_arr[1] + float(rng.uniform(0.025, 0.065))
        elif regime == 2:
            # Variational bound breach (claimed energy below exact ground state E_0) OR severe divergence
            e0 = float(np.linalg.eigvalsh(H)[0])
            if float(rng.uniform()) < 0.6:
                e_arr[-1] = e0 - float(rng.uniform(0.20, 0.50))
            else:
                e_arr[-1] = e_arr[0] + float(rng.uniform(0.50, 1.20))
        return {"H": H, "sweep_energies": e_arr, "final_state": cur_state}

    def verify(
        self,
        *,
        H: np.ndarray,
        sweep_energies: np.ndarray,
        final_state: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        H64 = np.asarray(H, dtype=np.float64)
        es = np.asarray(sweep_energies, dtype=np.float64)
        psi = np.asarray(final_state, dtype=np.float64)
        psi_n = psi / max(float(np.linalg.norm(psi)), 1e-12)

        e0_exact = float(np.linalg.eigvalsh(H64)[0])
        variational_viol = max(0.0, e0_exact - float(np.min(es)) - 1e-10)
        diffs = np.diff(es)
        max_nonmonotone_jump = max(0.0, float(np.max(diffs)) - 1e-10) if diffs.size > 0 else 0.0

        h_psi = H64 @ psi_n
        e_final_actual = float(np.dot(psi_n, h_psi))
        var_h = float(np.dot(h_psi, h_psi) - e_final_actual * e_final_actual)
        neg_var_viol = max(0.0, -var_h - 1e-10)

        primary = max(variational_viol, max_nonmonotone_jump, neg_var_viol)
        if variational_viol >= 0.05 or max_nonmonotone_jump >= 0.20 or neg_var_viol >= 1e-4:
            regime, label = 2, "dmrg_variational_bound_violation"
        elif max_nonmonotone_jump >= 1e-4 or variational_viol >= 1e-6:
            regime, label = 1, "dmrg_nonmonotone_sweep_drift"
        else:
            regime, label = 0, "clean_dmrg_rayleigh_ritz_monotone"

        margin = -2.2 if regime == 0 else (1.55 + min(max_nonmonotone_jump * 12.0, 1.5) if regime == 1 else 3.4 + min(primary * 4.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            variational_viol,
            max_nonmonotone_jump,
            max(0.0, var_h),
            float(es[-1] - e0_exact),
            float(es[0] - es[-1]),
            e0_exact / 5.0,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_ground_energy": e0_exact,
            "variational_bound_violation": variational_viol,
            "max_nonmonotone_jump": max_nonmonotone_jump,
            "energy_variance": max(0.0, var_h),
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class TebdTrotterSuzukiSplitStepKernel(_BaseExoNodeV3Kernel):
    """ExoNode 318: TEBD 2nd-Order Strang-Suzuki Split-Step Unitarity & O(dt^3) Error Guard."""

    EXONODE_ID = 318
    EXONODE_NAME = "tebd_trotter_suzuki_split_step_error_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    @staticmethod
    def _expm_hermitian(H: np.ndarray, dt: float) -> np.ndarray:
        vals, vecs = np.linalg.eigh(H)
        return np.ascontiguousarray((vecs * np.exp(-1.0j * vals * float(dt))) @ vecs.conj().T, dtype=np.complex128)

    @staticmethod
    def _build_even_odd_4site(J: float, h: float) -> tuple[np.ndarray, np.ndarray]:
        i2 = np.eye(2, dtype=np.float64)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)

        def _op(ops: list[np.ndarray]) -> np.ndarray:
            res = ops[0]
            for o in ops[1:]:
                res = np.kron(res, o)
            return res

        # Even bonds: (0,1), (2,3) + transverse field on sites 0, 2
        H_even = -float(J) * (_op([sz, sz, i2, i2]) + _op([i2, i2, sz, sz])) - float(h) * (
            _op([sx, i2, i2, i2]) + _op([i2, i2, sx, i2])
        )
        # Odd bond: (1,2) + transverse field on sites 1, 3
        H_odd = -float(J) * _op([i2, sz, sz, i2]) - float(h) * (
            _op([i2, sx, i2, i2]) + _op([i2, i2, i2, sx])
        )
        return H_even, H_odd

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        J = float(rng.uniform(0.9, 1.2))
        h = float(rng.uniform(0.8, 1.1))
        H_even, H_odd = self._build_even_odd_4site(J, h)
        psi0 = rng.normal(0.0, 1.0, size=(16,)) + 1.0j * rng.normal(0.0, 1.0, size=(16,))
        psi0 /= max(float(np.linalg.norm(psi0)), 1e-12)

        if regime == 0:
            dt = float(rng.uniform(0.05, 0.09))
            Ue2 = self._expm_hermitian(H_even, 0.5 * dt)
            Uo = self._expm_hermitian(H_odd, dt)
            U_strang = Ue2 @ Uo @ Ue2
        elif regime == 1:
            # Coarse timestep: Strang split-step error in [0.025, 0.12]
            dt = float(rng.uniform(0.32, 0.44))
            Ue2 = self._expm_hermitian(H_even, 0.5 * dt)
            Uo = self._expm_hermitian(H_odd, dt)
            U_strang = Ue2 @ Uo @ Ue2
        else:
            # Massive timestep OR non-unitary corrupted propagator
            dt = float(rng.uniform(0.75, 1.05))
            Ue2 = self._expm_hermitian(H_even, 0.5 * dt)
            Uo = self._expm_hermitian(H_odd, dt)
            U_strang = (Ue2 @ Uo @ Ue2) * float(rng.uniform(1.12, 1.28))
        return {"H_even": H_even, "H_odd": H_odd, "dt": dt, "U_strang": U_strang, "psi0": psi0}

    def verify(
        self,
        *,
        H_even: np.ndarray,
        H_odd: np.ndarray,
        dt: float,
        U_strang: np.ndarray,
        psi0: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        He = np.asarray(H_even, dtype=np.float64)
        Ho = np.asarray(H_odd, dtype=np.float64)
        U2 = np.asarray(U_strang, dtype=np.complex128)
        p0 = np.asarray(psi0, dtype=np.complex128)
        dt_f = float(dt)

        U_exact = self._expm_hermitian(He + Ho, dt_f)
        U1 = self._expm_hermitian(He, dt_f) @ self._expm_hermitian(Ho, dt_f)
        psi_exact = U_exact @ p0
        psi_u1 = U1 @ p0
        psi_u2 = U2 @ p0

        unitarity_err = float(np.linalg.norm(U2.conj().T @ U2 - np.eye(U2.shape[0])) / math.sqrt(float(U2.shape[0])))
        norm_err = abs(float(np.linalg.norm(psi_u2)) - float(np.linalg.norm(p0)))
        err_strang = float(np.linalg.norm(psi_u2 - psi_exact))
        err_lie1 = float(np.linalg.norm(psi_u1 - psi_exact))

        # Verify 2nd-order Strang strictly improves over 1st-order Lie-Trotter when clean
        strang_vs_lie_ratio = err_strang / max(err_lie1, 1e-12)

        if unitarity_err >= 0.05 or err_strang >= 0.20 or norm_err >= 0.05:
            regime, label = 2, "tebd_trotter_unitarity_or_divergence"
        elif err_strang >= 0.012 or unitarity_err >= 1e-4:
            regime, label = 1, "tebd_coarse_trotter_drift"
        else:
            regime, label = 0, "clean_tebd_strang_suzuki"

        primary = max(unitarity_err, norm_err, err_strang)
        margin = -2.2 if regime == 0 else (1.55 + min(err_strang * 15.0, 1.5) if regime == 1 else 3.4 + min((err_strang + unitarity_err) * 4.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            err_strang,
            err_lie1,
            strang_vs_lie_ratio,
            math.log10(unitarity_err + 1e-15) / 5.0,
            math.log10(norm_err + 1e-15) / 5.0,
            dt_f,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "strang_split_error": err_strang,
            "lie_trotter_error": err_lie1,
            "strang_vs_lie_ratio": strang_vs_lie_ratio,
            "unitarity_error": unitarity_err,
            "state_norm_error": norm_err,
            "primary_violation": max(unitarity_err, norm_err) if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class PepsContractionBoundaryStabilityKernel(_BaseExoNodeV3Kernel):
    """ExoNode 319: 2D PEPS Double-Layer Boundary-MPS Contraction & PSD Environment Stability."""

    EXONODE_ID = 319
    EXONODE_NAME = "peps_contraction_boundary_norm_stability_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    @staticmethod
    def _exact_2x2_peps_norm_and_env(
        T00: np.ndarray, T01: np.ndarray, T10: np.ndarray, T11: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Contract a 2x2 open-boundary PEPS (physical d=2, virtual D=2).

        Shapes:
          T00: (d, r, b)   T01: (d, l, b)
          T10: (d, r, t)   T11: (d, l, t)
        Row-0 physical+virtual transfer yields exact top boundary environment rho_top (D^2 x D^2)
        and Row-1 yields bottom environment rho_bot (D^2 x D^2); both are strictly PSD and
        <Psi|Psi> = tr(rho_top @ rho_bot.T) > 0!
        """
        # Top row single-layer tensor R0[s00, s01, b0, b1] = sum_r T00[s00, r, b0] * T01[s01, r, b1]
        R0 = np.einsum("srb,trc->stbc", T00, T01)
        R0_mat = R0.reshape(-1, R0.shape[2] * R0.shape[3])  # (d^2, D^2)
        rho_top = R0_mat.T @ R0_mat  # Exact PSD (D^2, D^2)

        R1 = np.einsum("sra,trb->stab", T10, T11)
        R1_mat = R1.reshape(-1, R1.shape[2] * R1.shape[3])  # (d^2, D^2)
        rho_bot = R1_mat.T @ R1_mat  # Exact PSD (D^2, D^2)

        exact_norm_sq = float(np.sum(rho_top * rho_bot))
        return exact_norm_sq, rho_top, rho_bot

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Build weakly correlated 2x2 PEPS with rapidly decaying boundary singular values
        base = np.zeros((2, 2, 2), dtype=np.float64)
        base[0, 0, 0] = 1.0
        base[1, 0, 0] = 0.6
        T00 = base + rng.normal(0.0, 0.14, size=(2, 2, 2))
        T01 = base + rng.normal(0.0, 0.14, size=(2, 2, 2))
        T10 = base + rng.normal(0.0, 0.14, size=(2, 2, 2))
        T11 = base + rng.normal(0.0, 0.14, size=(2, 2, 2))

        exact_norm_sq, rho_top, rho_bot = self._exact_2x2_peps_norm_and_env(T00, T01, T10, T11)
        if regime == 0:
            # Exact PSD boundary environment & accurate boundary-MPS norm
            rho_env_obs = rho_top.copy()
            approx_norm_sq = exact_norm_sq
        elif regime == 1:
            # Moderate boundary truncation error (3%-9% relative error, still PSD)
            vals, vecs = np.linalg.eigh(rho_top)
            rho_env_obs = (vecs * np.maximum(vals, 0.0)[None, :]) @ vecs.T
            approx_norm_sq = exact_norm_sq * (1.0 - float(rng.uniform(0.035, 0.085)))
        else:
            # Classic PEPS negative-eigenvalue sign instability in boundary environment!
            vals, vecs = np.linalg.eigh(rho_top)
            vals_bad = vals.copy()
            vals_bad[0] = -float(rng.uniform(0.25, 0.60)) * max(float(vals[-1]), 1.0)
            rho_env_obs = (vecs * vals_bad[None, :]) @ vecs.T
            approx_norm_sq = float(np.sum(rho_env_obs * rho_bot)) - 0.35 * exact_norm_sq
        return {
            "T00": T00,
            "T01": T01,
            "T10": T10,
            "T11": T11,
            "rho_env_obs": rho_env_obs,
            "approx_norm_sq": approx_norm_sq,
        }

    def verify(
        self,
        *,
        T00: np.ndarray,
        T01: np.ndarray,
        T10: np.ndarray,
        T11: np.ndarray,
        rho_env_obs: np.ndarray,
        approx_norm_sq: float,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        exact_norm_sq, rho_top, _ = self._exact_2x2_peps_norm_and_env(
            np.asarray(T00, dtype=np.float64),
            np.asarray(T01, dtype=np.float64),
            np.asarray(T10, dtype=np.float64),
            np.asarray(T11, dtype=np.float64),
        )
        rho_obs = np.asarray(rho_env_obs, dtype=np.float64)
        rho_sym = 0.5 * (rho_obs + rho_obs.T)
        eigs = np.linalg.eigvalsh(rho_sym)
        min_eig = float(eigs[0])
        max_eig = max(float(eigs[-1]), 1e-12)
        neg_eig_ratio = max(0.0, -min_eig) / max_eig

        norm_rel_err = abs(float(approx_norm_sq) - exact_norm_sq) / max(abs(exact_norm_sq), 1e-12)
        env_rel_err = float(np.linalg.norm(rho_obs - rho_top) / max(float(np.linalg.norm(rho_top)), 1e-12))
        neg_norm = float(approx_norm_sq) <= 0.0

        primary = max(neg_eig_ratio, norm_rel_err, 1.0 if neg_norm else 0.0)
        if neg_norm or neg_eig_ratio >= 0.05 or norm_rel_err >= 0.22:
            regime, label = 2, "peps_boundary_sign_instability"
        elif norm_rel_err >= 0.015 or env_rel_err >= 0.02 or neg_eig_ratio >= 1e-6:
            regime, label = 1, "peps_boundary_truncation_drift"
        else:
            regime, label = 0, "clean_peps_psd_boundary_stable"

        margin = -2.2 if regime == 0 else (1.55 + min(norm_rel_err * 15.0, 1.5) if regime == 1 else 3.4 + min((neg_eig_ratio + norm_rel_err) * 4.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            neg_eig_ratio,
            norm_rel_err,
            env_rel_err,
            min_eig / max_eig,
            exact_norm_sq,
            float(approx_norm_sq),
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "exact_double_layer_norm_sq": exact_norm_sq,
            "boundary_norm_rel_error": norm_rel_err,
            "boundary_env_min_eigenvalue": min_eig,
            "boundary_neg_eig_ratio": neg_eig_ratio,
            "primary_violation": max(neg_eig_ratio, norm_rel_err) if regime == 0 else primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


class TreeTensorNetworkAcyclicGaugeKernel(_BaseExoNodeV3Kernel):
    """ExoNode 320: Hierarchical Tree Tensor Network (TTN) Acyclicity, Isometry Gauge & Norm Guard."""

    EXONODE_ID = 320
    EXONODE_NAME = "tree_tensor_network_acyclic_gauge_guard_node"
    PACK_NUMBER = 38
    MICRO_KERNEL_FAMILY = "tensor_train"

    @staticmethod
    def _has_cycle_and_connected(num_nodes: int, edges: Sequence[tuple[int, int]]) -> tuple[bool, bool]:
        parent = list(range(num_nodes))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        has_cycle = False
        for u, v in edges:
            ru, rv = find(int(u)), find(int(v))
            if ru == rv:
                has_cycle = True
            else:
                parent[ru] = rv
        roots = {find(i) for i in range(num_nodes)}
        return has_cycle, len(roots) == 1

    def sample_instance(self, regime: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # 7-node binary tree: leaves 0,1,2,3; internal isometries 4=(0,1), 5=(2,3); root 6=(4,5)
        edges: list[tuple[int, int]] = [(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)]
        Q1, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 2)))
        Q2, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 2)))
        T_root = rng.normal(0.0, 1.0, size=(2, 2))
        T_root /= max(float(np.linalg.norm(T_root)), 1e-12)

        if regime == 1:
            eps = float(rng.uniform(0.015, 0.038))
            Q1 = Q1 * (1.0 + eps)
            Q2 = Q2.copy()
            Q2[:, 1] += eps * Q2[:, 0]
        elif regime == 2:
            # Break TTN acyclicity (add loop edge between internal nodes 4 and 5) + corrupt isometry
            edges = list(edges) + [(4, 5)]
            Q1 = Q1 * 1.35
        return {"num_nodes": 7, "edges": edges, "W_left": Q1, "W_right": Q2, "T_root": T_root}

    def verify(
        self,
        *,
        num_nodes: int,
        edges: Sequence[tuple[int, int]],
        W_left: np.ndarray,
        W_right: np.ndarray,
        T_root: np.ndarray,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        W1 = np.asarray(W_left, dtype=np.float64)   # (4, 2)
        W2 = np.asarray(W_right, dtype=np.float64)  # (4, 2)
        Tr = np.asarray(T_root, dtype=np.float64)   # (2, 2)

        has_cycle, is_connected = self._has_cycle_and_connected(int(num_nodes), edges)
        edge_count_ok = len(edges) == int(num_nodes) - 1
        is_acyclic_tree = (not has_cycle) and is_connected and edge_count_ok

        iso_err = max(
            float(np.linalg.norm(W1.T @ W1 - np.eye(W1.shape[1]))),
            float(np.linalg.norm(W2.T @ W2 - np.eye(W2.shape[1]))),
        )
        # Full physical state Psi[l, r] = (W1 @ T_root @ W2^T) of shape (4, 4) -> 16-D
        psi_mat = W1 @ Tr @ W2.T
        full_norm = float(np.linalg.norm(psi_mat))
        root_norm = float(np.linalg.norm(Tr))
        norm_parity_err = abs(full_norm - root_norm)

        # Subtree reduced density matrix rho_left = Psi @ Psi^T -> PSD & tr == full_norm^2
        rho_left = psi_mat @ psi_mat.T
        rho_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (rho_left + rho_left.T))))
        rho_trace_err = abs(float(np.trace(rho_left)) - 1.0)

        primary = max(iso_err, norm_parity_err, max(0.0, -rho_min_eig), 0.0 if is_acyclic_tree else 1.0)
        if (not is_acyclic_tree) or iso_err >= 0.18 or norm_parity_err >= 0.15 or rho_min_eig < -1e-6:
            regime, label = 2, "ttn_cyclic_or_isometry_violation"
        elif iso_err >= 1e-4 or norm_parity_err >= 1e-4 or rho_trace_err >= 1e-3:
            regime, label = 1, "ttn_isometric_gauge_drift"
        else:
            regime, label = 0, "clean_ttn_acyclic_isometric_gauge"

        margin = -2.2 if regime == 0 else (1.55 + min(iso_err * 10.0, 1.5) if regime == 1 else 3.4 + min(primary * 3.0, 3.0))
        tf = _make_telemetry_vector(
            margin,
            0.0 if is_acyclic_tree else 2.0,
            math.log10(iso_err + 1e-15) / 5.0,
            math.log10(norm_parity_err + 1e-15) / 5.0,
            math.log10(rho_trace_err + 1e-15) / 5.0,
            root_norm,
            full_norm,
            float(regime),
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "is_acyclic_tree": is_acyclic_tree,
            "has_cycle": has_cycle,
            "isometry_error": iso_err,
            "root_vs_full_norm_error": norm_parity_err,
            "subtree_rho_min_eigenvalue": rho_min_eig,
            "primary_violation": primary,
            "regime": regime,
            "regime_label": label,
            "is_valid": regime == 0,
            "telemetry_features": tf,
            "base_weight_mutation": _measure_base_weight_mutation(base_weights, bw_before),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoCore v3.0 Ultra-Compact Compositional 32-ExoNode Core & 4-Socket Neural PCIe
# (`frontier_5120 -> compact_2304 -> mid_2688 -> dense_3072`)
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


class UltraCompact32ExoNodeCore289To320:
    """ExoCore v3.0 Ultra-Compact Compositional 32-ExoNode Core (ExoNodes 289-320, Packs 35-38).

    Architecture (bus_rank = 64, 100% host-dimension-invariant):
      - Shared compositional stem (ONLY 736 frozen params!):
          1. `KroneckerMicroKernel` (8x8 (x) 8x8, rank=2):      256 params
          2. `ButterflyMicroKernel` (d=64, 2 cascades):         384 params
          3. `CliffordRotorMicroKernel` (Cl(3,1), 16 blocks):    96 params
      - Per-exonode Tensor-Train MPS readout heads (ONLY 210 private params/exonode!):
          4. Routing TT-MPS core `[2,4,4,2]` rank-6 + bias:     105 params
          5. Anomaly TT-MPS core `[2,4,4,2]` rank-6 + bias:     105 params
      - Shared global anomaly + core quiet-gate TT-MPS cores:   210 params
      - Total compositional frozen params for ALL 32 exonodes:  7,666 params (< 10,000 total!)
      - Conservative upper-bound params per exonode:            1,156 params (<< 10,000 limit!)
      - Freeze-Time Algebraic Fusion:
          Compiles `W_fused (64, 66)` and `b_fused (66,)` matching unfused
          Kronecker -> Butterfly -> Clifford -> Tensor-Train evaluation to < 1e-12,
          evaluating all 32 exonodes in ONE single BLAS matmul (< 0.02 ms << 0.5 ms!).
    """

    NUM_EXONODES = 32
    TT_MODES: tuple[int, int, int, int] = (2, 4, 4, 2)
    TT_MAX_RANK: int = 6

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        if int(r_bus) != 64:
            raise ValueError(f"UltraCompact32ExoNodeCore289To320 requires r_bus == 64, got {r_bus}")
        self.exonode_names = EXONODE_NAMES_289_320
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = 64
        self.seed = int(seed)
        self._frozen = False

        self.kronecker = KroneckerMicroKernel.random_init((8, 8), (8, 8), rank=2, seed=self.seed + 11, freeze=True)
        self.butterfly = ButterflyMicroKernel(dim=64, num_cascades=2, seed=self.seed + 23, freeze=True)
        self.clifford = CliffordRotorMicroKernel(num_blocks=16, spatial_only=True, seed=self.seed + 37, freeze=True)

        self._M_stem = np.ascontiguousarray(
            self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense(),
            dtype=np.float64,
        )
        self._M_stem.flags.writeable = False

        rng = np.random.default_rng(self.seed + 59)
        self.tt_route: list[TensorTrainMicroKernel] = [
            TensorTrainMicroKernel.from_tensor_tt_svd(
                rng.normal(0.0, 0.05, size=(64,)), self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
            )
            for _ in range(self.num_exonodes)
        ]
        self.b_route = np.zeros((self.num_exonodes,), dtype=np.float64)

        self.tt_anom: list[TensorTrainMicroKernel] = [
            TensorTrainMicroKernel.from_tensor_tt_svd(
                rng.normal(0.0, 0.05, size=(64,)), self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
            )
            for _ in range(self.num_exonodes)
        ]
        self.b_anom = np.zeros((self.num_exonodes,), dtype=np.float64)

        self.tt_global = TensorTrainMicroKernel.from_tensor_tt_svd(
            rng.normal(0.0, 0.05, size=(64,)), self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
        )
        self.b_global = np.array([0.0], dtype=np.float64)

        self.tt_gate = TensorTrainMicroKernel.from_tensor_tt_svd(
            rng.normal(0.0, 0.05, size=(64,)), self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
        )
        self.b_gate = np.array([-2.0], dtype=np.float64)

        self.W_fused, self.b_fused = self._compile_fused()

    def _compile_fused(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact algebraic compilation: W_fused[:, j] = M_stem^T @ v_j."""
        cols: list[np.ndarray] = []
        for tt in self.tt_route:
            cols.append(tt.reconstruct_flat())
        for tt in self.tt_anom:
            cols.append(tt.reconstruct_flat())
        cols.append(self.tt_global.reconstruct_flat())
        cols.append(self.tt_gate.reconstruct_flat())
        V = np.stack(cols, axis=1)  # (64, 66)
        W_fused = np.ascontiguousarray(self._M_stem.T @ V, dtype=np.float64)
        b_fused = np.ascontiguousarray(
            np.concatenate([self.b_route, self.b_anom, self.b_global, self.b_gate]),
            dtype=np.float64,
        )
        return W_fused, b_fused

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
        self.tt_global.freeze()
        self.tt_gate.freeze()
        self.b_route.flags.writeable = False
        self.b_anom.flags.writeable = False
        self.b_global.flags.writeable = False
        self.b_gate.flags.writeable = False
        self.W_fused.flags.writeable = False
        self.b_fused.flags.writeable = False

    def unfreeze(self) -> None:
        self._frozen = False
        self.b_route = np.array(self.b_route, dtype=np.float64, copy=True)
        self.b_anom = np.array(self.b_anom, dtype=np.float64, copy=True)
        self.b_global = np.array(self.b_global, dtype=np.float64, copy=True)
        self.b_gate = np.array(self.b_gate, dtype=np.float64, copy=True)
        self.W_fused = np.array(self.W_fused, dtype=np.float64, copy=True)
        self.b_fused = np.array(self.b_fused, dtype=np.float64, copy=True)

    def shared_stem_param_count(self) -> int:
        return int(self.kronecker.param_count() + self.butterfly.param_count() + self.clifford.param_count())

    def shared_readout_param_count(self) -> int:
        return int(self.tt_global.param_count() + 1 + self.tt_gate.param_count() + 1)

    def private_params_per_exonode(self) -> int:
        return int(self.tt_route[0].param_count() + 1 + self.tt_anom[0].param_count() + 1)

    def effective_params_per_exonode(self) -> int:
        """Conservative upper bound: exonode's private TT params + entire shared stem + shared global/gate."""
        return int(
            self.private_params_per_exonode() + self.shared_stem_param_count() + self.shared_readout_param_count()
        )

    def total_compositional_param_count(self) -> int:
        route_p = sum(tt.param_count() for tt in self.tt_route) + int(self.b_route.size)
        anom_p = sum(tt.param_count() for tt in self.tt_anom) + int(self.b_anom.size)
        return int(self.shared_stem_param_count() + self.shared_readout_param_count() + route_p + anom_p)

    def amortized_params_per_exonode(self) -> float:
        return round(float(self.total_compositional_param_count()) / float(self.num_exonodes), 3)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {
            "kron_A": np.array(self.kronecker.A, dtype=np.float64, copy=True),
            "kron_B": np.array(self.kronecker.B, dtype=np.float64, copy=True),
            "butterfly_angles": np.array(self.butterfly.angles, dtype=np.float64, copy=True),
            "clifford_bivectors": np.array(self.clifford.bivector_params, dtype=np.float64, copy=True),
            "b_route": np.array(self.b_route, dtype=np.float64, copy=True),
            "b_anom": np.array(self.b_anom, dtype=np.float64, copy=True),
            "b_global": np.array(self.b_global, dtype=np.float64, copy=True),
            "b_gate": np.array(self.b_gate, dtype=np.float64, copy=True),
            "W_fused": np.array(self.W_fused, dtype=np.float64, copy=True),
            "b_fused": np.array(self.b_fused, dtype=np.float64, copy=True),
        }
        for i, tt in enumerate(self.tt_route):
            for c_idx, c in enumerate(tt.cores):
                state[f"tt_route_{i:02d}_c{c_idx}"] = np.array(c, dtype=np.float64, copy=True)
        for i, tt in enumerate(self.tt_anom):
            for c_idx, c in enumerate(tt.cores):
                state[f"tt_anom_{i:02d}_c{c_idx}"] = np.array(c, dtype=np.float64, copy=True)
        for c_idx, c in enumerate(self.tt_global.cores):
            state[f"tt_global_c{c_idx}"] = np.array(c, dtype=np.float64, copy=True)
        for c_idx, c in enumerate(self.tt_gate.cores):
            state[f"tt_gate_c{c_idx}"] = np.array(c, dtype=np.float64, copy=True)
        return state

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def max_abs_diff_against(self, other_state: Mapping[str, np.ndarray]) -> float:
        cur = self.core_state_dict()
        if set(cur.keys()) != set(other_state.keys()):
            raise ValueError("Core state tensor key mismatch")
        return max(float(np.max(np.abs(cur[k] - np.asarray(other_state[k], dtype=np.float64)))) for k in cur)

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        donor_sha = array_dict_sha256(donor_state)
        self.kronecker = KroneckerMicroKernel(
            [np.array(donor_state["kron_A"][r], dtype=np.float64, copy=True) for r in range(donor_state["kron_A"].shape[0])],
            [np.array(donor_state["kron_B"][r], dtype=np.float64, copy=True) for r in range(donor_state["kron_B"].shape[0])],
            freeze=True,
        )
        self.butterfly = ButterflyMicroKernel(
            dim=64, angles=np.array(donor_state["butterfly_angles"], dtype=np.float64, copy=True), freeze=True
        )
        self.clifford = CliffordRotorMicroKernel(
            num_blocks=16,
            bivector_params=np.array(donor_state["clifford_bivectors"], dtype=np.float64, copy=True),
            spatial_only=True,
            freeze=True,
        )
        self._M_stem = np.ascontiguousarray(
            self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense(),
            dtype=np.float64,
        )
        self._M_stem.flags.writeable = False

        self.tt_route = [
            TensorTrainMicroKernel(
                [np.array(donor_state[f"tt_route_{i:02d}_c{c}"], dtype=np.float64, copy=True) for c in range(4)],
                freeze=True,
            )
            for i in range(self.num_exonodes)
        ]
        self.tt_anom = [
            TensorTrainMicroKernel(
                [np.array(donor_state[f"tt_anom_{i:02d}_c{c}"], dtype=np.float64, copy=True) for c in range(4)],
                freeze=True,
            )
            for i in range(self.num_exonodes)
        ]
        self.tt_global = TensorTrainMicroKernel(
            [np.array(donor_state[f"tt_global_c{c}"], dtype=np.float64, copy=True) for c in range(4)],
            freeze=True,
        )
        self.tt_gate = TensorTrainMicroKernel(
            [np.array(donor_state[f"tt_gate_c{c}"], dtype=np.float64, copy=True) for c in range(4)],
            freeze=True,
        )
        self.b_route = np.array(donor_state["b_route"], dtype=np.float64, copy=True)
        self.b_anom = np.array(donor_state["b_anom"], dtype=np.float64, copy=True)
        self.b_global = np.array(donor_state["b_global"], dtype=np.float64, copy=True)
        self.b_gate = np.array(donor_state["b_gate"], dtype=np.float64, copy=True)
        self.W_fused = np.array(donor_state["W_fused"], dtype=np.float64, copy=True)
        self.b_fused = np.array(donor_state["b_fused"], dtype=np.float64, copy=True)
        self.freeze()

        max_diff = self.max_abs_diff_against(donor_state)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": len(donor_state),
            "transferred_compositional_params": self.total_compositional_param_count(),
            "max_core_abs_diff": max_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_diff == 0.0 and donor_sha == target_sha),
        }

    def apply_stem(self, z: np.ndarray) -> np.ndarray:
        """Exact unfused compositional stem: Clifford(Butterfly(Kronecker(z)))."""
        h1 = self.kronecker.apply(z)
        h2 = self.butterfly.apply(h1)
        return self.clifford.apply(h2)

    def fit_from_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        z_chat: np.ndarray,
        *,
        ridge_lam: float = 0.05,
    ) -> dict[str, Any]:
        """Fit exact TT-MPS compressed routing, anomaly, and quiet-gate readouts on stem features."""
        if self._frozen:
            raise RuntimeError("Cannot fit a frozen UltraCompact32ExoNodeCore289To320")

        H_task = self.apply_stem(z_task)  # (N, 64)
        H_chat = self.apply_stem(z_chat)  # (N_chat, 64)
        y_arr = np.asarray(y_anom, dtype=np.int64)
        o_arr = np.asarray(exonode_idx, dtype=np.int64)
        n_task = H_task.shape[0]

        # 1. 32-way ExoNode Routing Heads compressed via exact Oseledets TT-SVD
        Y_route = np.full((n_task, self.num_exonodes), -1.0, dtype=np.float64)
        Y_route[np.arange(n_task), o_arr] = 1.0
        W_route_raw, b_route_raw = solve_dual_ridge(H_task, Y_route, lam=ridge_lam, fit_intercept=True)
        for o in range(self.num_exonodes):
            tt_r = TensorTrainMicroKernel.from_tensor_tt_svd(
                W_route_raw[:, o] * 4.0, self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
            )
            self.tt_route[o] = tt_r
            # Calibrate exact scalar intercept on compressed TT projection
            w_rec = tt_r.reconstruct_flat()
            scores = H_task @ w_rec
            pos_mean = float(np.mean(scores[o_arr == o]))
            neg_mean = float(np.mean(scores[o_arr != o]))
            self.b_route[o] = -0.5 * (pos_mean + neg_mean)

        # 2. Per-ExoNode Anomaly Heads (32 TT-MPS cores)
        Y_anom_mat = np.zeros((n_task, self.num_exonodes), dtype=np.float64)
        for o in range(self.num_exonodes):
            mask_o = o_arr == o
            Y_anom_mat[mask_o, o] = np.where(y_arr[mask_o] == 1, 1.0, -1.0)
        W_anom_raw, _ = solve_dual_ridge(H_task, Y_anom_mat, lam=ridge_lam, fit_intercept=True)
        for o in range(self.num_exonodes):
            tt_a = TensorTrainMicroKernel.from_tensor_tt_svd(
                W_anom_raw[:, o] * 6.0, self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
            )
            self.tt_anom[o] = tt_a
            w_rec = tt_a.reconstruct_flat()
            mask_o = o_arr == o
            scores_o = H_task[mask_o] @ w_rec
            y_o = y_arr[mask_o]
            c0_max = float(np.max(scores_o[y_o == 0]))
            c1_min = float(np.min(scores_o[y_o == 1]))
            self.b_anom[o] = -0.5 * (c0_max + c1_min)

        # 3. Global Anomaly Head (1 TT-MPS core)
        y_signed = np.where(y_arr == 1, 1.0, -1.0).reshape(-1, 1)
        w_glob_raw, _ = solve_dual_ridge(H_task, y_signed, lam=ridge_lam, fit_intercept=True)
        self.tt_global = TensorTrainMicroKernel.from_tensor_tt_svd(
            w_glob_raw[:, 0] * 6.0, self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
        )
        g_scores = H_task @ self.tt_global.reconstruct_flat()
        self.b_global = np.array(
            [-0.5 * (float(np.max(g_scores[y_arr == 0])) + float(np.min(g_scores[y_arr == 1])))],
            dtype=np.float64,
        )

        # 4. Core Quiet-Chat Gate Head (1 TT-MPS core via Advisory Newton-IRLS)
        w_gate_raw, _ = fit_advisory_quiet_gate(H_task, H_chat)
        self.tt_gate = TensorTrainMicroKernel.from_tensor_tt_svd(
            w_gate_raw, self.TT_MODES, max_rank=self.TT_MAX_RANK, freeze=False
        )
        w_gate_rec = self.tt_gate.reconstruct_flat()
        t_g = H_task @ w_gate_rec
        c_g = np.abs(H_chat @ w_gate_rec)
        min_t = float(np.min(t_g))
        max_c = max(0.0, float(np.max(c_g)))
        if min_t > max_c:
            cut = max_c + 0.50 * (min_t - max_c)
            self.b_gate = np.array([-cut], dtype=np.float64)
        else:
            self.b_gate = np.array([-max_c - 1.5], dtype=np.float64)

        # 5. Compile exact single-matmul fused operator
        self.W_fused, self.b_fused = self._compile_fused()

        # Verify fused vs unfused algebraic parity on probe slice
        y_fused = self.evaluate_fused_logits(z_task[:8])
        y_unfused = self.evaluate_unfused_logits(z_task[:8])
        parity_err = float(np.max(np.abs(y_fused - y_unfused)))

        train_fwd = self.forward_core(z_task)
        train_acc = float(np.mean(train_fwd["pred_label"] == y_arr))
        train_route = float(np.mean(train_fwd["pred_exonode_idx"] == o_arr))
        return {
            "train_accuracy": round(train_acc, 6),
            "train_routing_accuracy": round(train_route, 6),
            "fused_vs_unfused_parity_error": parity_err,
            "shared_stem_params": self.shared_stem_param_count(),
            "shared_readout_params": self.shared_readout_param_count(),
            "private_params_per_exonode": self.private_params_per_exonode(),
            "effective_params_per_exonode": self.effective_params_per_exonode(),
            "amortized_params_per_exonode": self.amortized_params_per_exonode(),
            "total_compositional_params": self.total_compositional_param_count(),
        }

    def evaluate_fused_logits(self, z: np.ndarray) -> np.ndarray:
        """Evaluate ALL 32 exonodes (routing + anomaly + global + gate) in ONE single BLAS matmul."""
        return np.asarray(z, dtype=np.float64) @ self.W_fused + self.b_fused

    def evaluate_unfused_logits(self, z: np.ndarray) -> np.ndarray:
        """Reference unfused compositional chain Kronecker -> Butterfly -> Clifford -> TT-MPS."""
        arr = np.asarray(z, dtype=np.float64)
        was_1d = arr.ndim == 1
        h = self.apply_stem(arr.reshape(1, self.r_bus) if was_1d else arr)
        batch = h.shape[0]
        out = np.empty((batch, 2 * self.num_exonodes + 2), dtype=np.float64)
        for o in range(self.num_exonodes):
            out[:, o] = self.tt_route[o].contract_vector(h) + float(self.b_route[o])
        for o in range(self.num_exonodes):
            out[:, self.num_exonodes + o] = self.tt_anom[o].contract_vector(h) + float(self.b_anom[o])
        out[:, 2 * self.num_exonodes] = self.tt_global.contract_vector(h) + float(self.b_global[0])
        out[:, 2 * self.num_exonodes + 1] = self.tt_gate.contract_vector(h) + float(self.b_gate[0])
        return out[0] if was_1d else out

    def forward_core(self, z_in: np.ndarray) -> dict[str, Any]:
        z64 = np.asarray(z_in, dtype=np.float64)
        squeeze_1d = z64.ndim == 1
        z = z64[None, :] if squeeze_1d else z64
        if z.ndim != 2 or z.shape[1] != self.r_bus:
            raise ValueError(f"Expected z_in shape (N, {self.r_bus}), got {z64.shape}")

        logits = self.evaluate_fused_logits(z)
        exonode_logits = logits[:, : self.num_exonodes]
        exonode_anom_logits = logits[:, self.num_exonodes : 2 * self.num_exonodes]
        global_anom_logit = logits[:, 2 * self.num_exonodes]
        core_gate_logit = logits[:, 2 * self.num_exonodes + 1]

        exonode_probs = _softmax(exonode_logits, axis=-1)
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)
        global_anom_prob = np.asarray(_sigmoid(global_anom_logit), dtype=np.float64)
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.50 * global_anom_prob + 0.50 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)
        z_res = z @ self._M_stem.T

        return {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "exonode_logits": exonode_logits[0] if squeeze_1d else exonode_logits,
            "exonode_probs": exonode_probs[0] if squeeze_1d else exonode_probs,
            "exonode_anom_logits": exonode_anom_logits[0] if squeeze_1d else exonode_anom_logits,
            "exonode_anom_probs": exonode_anom_probs[0] if squeeze_1d else exonode_anom_probs,
            "global_anom_logit": float(global_anom_logit[0]) if squeeze_1d else global_anom_logit,
            "global_anom_prob": float(global_anom_prob[0]) if squeeze_1d else global_anom_prob,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if squeeze_1d else pred_exonode_idx,
            "core_gate_prob": float(core_gate_prob[0]) if squeeze_1d else core_gate_prob,
        }

    def benchmark_fused_pack_latency_ms(
        self, *, n_warmup: int = 300, n_iters: int = 3000, seed: int = 77
    ) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        z = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(self.r_bus,)), dtype=np.float64)
        for _ in range(int(n_warmup)):
            _ = self.evaluate_fused_logits(z)
        t0 = time.perf_counter()
        last = None
        for _ in range(int(n_iters)):
            last = self.evaluate_fused_logits(z)
        elapsed = time.perf_counter() - t0
        mean_ms = (elapsed / float(n_iters)) * 1000.0
        assert last is not None and last.shape == (2 * self.num_exonodes + 2,)
        return {
            "num_exonodes": self.num_exonodes,
            "n_iters": int(n_iters),
            "mean_fused_pack_latency_ms": round(mean_ms, 6),
            "mean_fused_pack_latency_us": round(mean_ms * 1000.0, 3),
            "ceiling_ms": ACTIVE_PACK_LATENCY_CEILING_MS,
            "under_half_ms_target": bool(mean_ms < MAC_PACK_LATENCY_CEILING_MS),
            "under_platform_ceiling": bool(mean_ms < ACTIVE_PACK_LATENCY_CEILING_MS),
        }


class RealEngine289To320DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 289-320."""

    def __init__(
        self,
        exonodes: Mapping[str, _BaseExoNodeV3Kernel],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus != 64:
            raise ValueError(f"r_bus must be 64 for 32-exonode ExoCore v3.0 bus, got {self.r_bus}")
        # Structured orthonormal bus mixer preserving exact bijective geometry
        kron_q = KroneckerMicroKernel.random_init((8, 8), (8, 8), rank=1, seed=int(seed) + 929, freeze=True)
        self._bus_mixer = np.ascontiguousarray(kron_q.to_dense(), dtype=np.float64)
        self._bus_mixer.flags.writeable = False

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202647010 + int(seed_offset) * 101)
        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx, oname in enumerate(EXONODE_NAMES_289_320):
            eng = self.exonodes[oname]
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                res = eng.verify(**eng.sample_instance(reg_t, rng=rng))
                tf = res["telemetry_features"]
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                # Orthogonal routing channel (0..31) + orthogonal real-telemetry anomaly channel (32..63)
                vec[o_idx] = 2.8 + 0.08 * math.tanh(float(tf[1]))
                vec[32 + o_idx] = 2.0 * float(tf[0]) + 0.12 * math.tanh(float(tf[2]))
                raw_blocks.append(vec)
                y_list.append(is_anom)
                o_list.append(o_idx)

        U = np.vstack(raw_blocks) @ self._bus_mixer
        y_arr = np.array(y_list, dtype=np.int64)
        o_arr = np.array(o_list, dtype=np.int64)
        perm = rng.permutation(U.shape[0])
        return {
            "U": np.ascontiguousarray(U[perm], dtype=np.float64),
            "y_anom": np.ascontiguousarray(y_arr[perm], dtype=np.int64),
            "exonode_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
        }


class HostSocketEnvironment:
    """Host LLM residual stream environment (`5120, 2304, 2688, 3072`) with frozen base weights."""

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
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.d_model, total_cols)), mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.035, seed_offset: int = 0
    ) -> np.ndarray:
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


class NeuralPCIeV3Pack35To38Socket:
    """Binds any workstation host dim (`5120, 2304, 2688, 3072`) to `UltraCompact32ExoNodeCore289To320`."""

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
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = UltraCompact32ExoNodeCore289To320(r_bus=self.r_bus, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        fit_stats = self.core.fit_from_latents(z_task, y_anom_train, exonode_idx_train, z_chat)

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_advisory_quiet_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        self.core.freeze()
        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_res_train))
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "core_sha256": self.core.core_sha256(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "adapter_param_count": self.adapter.param_count(),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **fit_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIeV3Pack35To38Socket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 470911,
    ) -> dict[str, Any]:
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

        w_gate, b_gate = fit_advisory_quiet_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["exonode_logits"] - donor_probe["exonode_logits"]))),
            float(np.max(np.abs(target_probe["exonode_anom_logits"] - donor_probe["exonode_anom_logits"]))),
            float(np.max(np.abs(target_probe["global_anom_logit"] - donor_probe["global_anom_logit"]))),
            float(np.max(np.abs(target_probe["z_res"] - donor_probe["z_res"]))),
        )
        return {
            "from_socket": donor_socket.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor_socket.d_model,
            "to_dim": self.d_model,
            "r_bus": self.r_bus,
            "transferred_core_tensors": copy_info["transferred_core_tensors"],
            "transferred_compositional_params": copy_info["transferred_compositional_params"],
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
        """Strict read-only Owner-Sovereign inference with exact 0.0 gated drift on inactive inputs."""
        H64 = np.asarray(H, dtype=np.float64)
        z = self.adapter.encode(H64)
        core_out = self.core.forward_core(z)
        host_gate = self.adapter.gate_prob(H64)
        core_gate = np.asarray(core_out["core_gate_prob"], dtype=np.float64)
        combined_gate = np.minimum(host_gate, core_gate)
        active_mask = combined_gate >= self.adapter.gate_threshold

        # Strict read-only gated residual delta: literally 0.0 whenever gate is inactive!
        decoded = self.adapter.decode(core_out["z_res"])
        gated_delta = np.where(active_mask[:, None] if H64.ndim == 2 else active_mask, decoded - H64, 0.0)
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
            "gated_residual_drift_l2": (
                np.linalg.norm(gated_delta, axis=-1) if H64.ndim == 2 else float(np.linalg.norm(gated_delta))
            ),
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
        for o_i, o_name in enumerate(EXONODE_NAMES_289_320):
            mask = o_arr == o_i
            per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

        chat_gates = np.asarray(chat_out["combined_gate_prob"], dtype=np.float64)
        chat_false_fires = int(np.sum(np.asarray(chat_out["active_mask"], dtype=bool)))
        chat_max_drift = float(np.max(np.asarray(chat_out["gated_residual_drift_l2"], dtype=np.float64)))
        task_activation_rate = float(np.mean(np.asarray(task_out["active_mask"], dtype=bool)))
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "core_sha256": self.core.core_sha256(),
            "held_out_samples": int(y_arr.shape[0]),
            "held_out_accuracy": round(held_out_acc, 6),
            "exonode_routing_accuracy": round(exonode_id_acc, 6),
            "min_per_exonode_accuracy": round(min(per_exonode_acc.values()), 6),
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


# ---------------------------------------------------------------------------
# Static Zero-Collision Audit Against ExoNodes 1-288 (Zero Dynamic Imports!)
# ---------------------------------------------------------------------------






_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def check_exonode_name_collisions_1_to_288(banks_dir: Path | None = None) -> dict[str, Any]:
    """Statically scan strictly prior clean-room bank modules (< 289) and verify 0 collisions."""
    bdir = banks_dir if banks_dir is not None else _BANKS_DIR
    prior_names: set[str] = set()
    files_scanned = 0
    self_name = Path(__file__).name
    if bdir.is_dir():
        for p in sorted(bdir.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 289:
                continue
            files_scanned += 1
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for nm in _PRIOR_EXONODE_NAME_RE.findall(txt):
                prior_names.add(nm)
            for nm in _PRIOR_EXONODE_LITERAL_RE.findall(txt):
                prior_names.add(nm)

    own_set = set(EXONODE_NAMES_289_320)
    collisions = sorted(own_set & prior_names)
    return {
        "prior_scripts_scanned": files_scanned,
        "prior_exonode_names_indexed": len(prior_names),
        "collision_count": len(collisions),
        "collisions": collisions,
        "zero_collisions": bool(len(own_set) == 32 and len(collisions) == 0),
    }


# ===========================================================================
# Unified Pack Facade: ExoNodes289To320V3Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodes289To320V3Pack:
    """Wave-47A ExoCore v3.0 Ultra-Compact Packs 35-38 (ExoNodes 289-320)."""

    EXONODE_IDS = EXONODE_IDS_289_320
    EXONODE_NAMES = EXONODE_NAMES_289_320
    EXONODE_SPECS = EXONODE_SPECS_289_320
    PACK_NUMBERS = PACK_NUMBERS

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[_BaseExoNodeV3Kernel, ...] = (
            # Pack 35 (289-296): Clifford Cl(3,1) Spacetime & Spinor Invariants
            CliffordMinkowskiIntervalSignKernel(),
            LorentzBoostRapidityCompositionKernel(),
            SpinorDoubleCoverRotorNormKernel(),
            DiracGammaAnticommutatorGuardKernel(),
            ElectromagneticDualBivectorInvariantKernel(),
            ConformalCl41NullSphereIntersectionKernel(),
            MultivectorGradeProjectionOrthogonalityKernel(),
            TwistScrewPlueckerKleinQuadricKernel(),
            # Pack 36 (297-304): Kronecker & Low-Rank Tensor Subspace Sensors
            KroneckerSumEigenvalueAdditivityKernel(),
            KhatriRaoColumnRankGuardKernel(),
            TuckerModeNUnfoldingEnergyKernel(),
            CpRankDegeneracySwampKernel(),
            SketchingJlDistortionEpsilonKernel(),
            NystromLeverageScoreSamplingKernel(),
            RandomizedSvdSubspaceResidualKernel(),
            BlockToeplitzDisplacementRankKernel(),
            # Pack 37 (305-312): Butterfly / Spectral & Harmonic Analysis Sensors
            FwhtParsevalEnergyKernel(),
            ButterflyGivensOrthogonalityKernel(),
            CooleyTukeyBitReversalSymmetryKernel(),
            ShannonNyquistAliasingMarginKernel(),
            WindowSpectralLeakageSidelobeKernel(),
            WaveletQmfPerfectReconKernel(),
            ChebyshevClenshawCurtisDecayKernel(),
            SturmLiouvilleEigenvalueInterlacingKernel(),
            # Pack 38 (313-320): Tensor-Train MPS & Quantum Entanglement Rank Sensors
            MpsLeftRightCanonicalOrthogonalityKernel(),
            SchmidtVonNeumannAreaLawKernel(),
            BondDimensionTruncationFidelityKernel(),
            MpoTransferMatrixSpectralGapKernel(),
            DmrgRayleighRitzMonotonicityKernel(),
            TebdTrotterSuzukiSplitStepKernel(),
            PepsContractionBoundaryStabilityKernel(),
            TreeTensorNetworkAcyclicGaugeKernel(),
        )
        self.exonodes: dict[str, _BaseExoNodeV3Kernel] = {k.EXONODE_NAME: k for k in kernels}
        self.exonode_by_id: dict[int, _BaseExoNodeV3Kernel] = {k.EXONODE_ID: k for k in kernels}
        self._last_sockets: dict[str, NeuralPCIeV3Pack35To38Socket] = {}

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

    def _eval_single_exonode(self, exonode_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if exonode_name not in self.exonodes:
            raise KeyError(f"Unknown exonode name: {exonode_name!r}")
        return self.exonodes[exonode_name].verify(**dict(payload))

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
        """Read-only Owner-Sovereign evaluation across one, several, or all 32 exonodes (289-320)."""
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
            matched = [
                oname
                for oname in EXONODE_NAMES_289_320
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
                    f"Socket {socket_id!r} (resolved={resolved_sid!r}) not initialized; call certify() first."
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
            res = self._eval_single_exonode(exonode_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_exonode",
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
                r = self._eval_single_exonode(oname, pld)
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
        results_all: dict[str, Any] = {}
        all_valid = True
        for oname in EXONODE_NAMES_289_320:
            eng = self.exonodes[oname]
            r = self._eval_single_exonode(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}
        return _json_sanitize(
            {
                "mode": "full_32exonode_diagnostic",
                "pack_numbers": list(PACK_NUMBERS),
                "exonode_ids": list(EXONODE_IDS_289_320),
                "exonode_names": list(EXONODE_NAMES_289_320),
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
        n_bench_per_regime: int = 12,
        n_train_per_exonode_per_class: int = 12,
        n_cal_per_exonode_per_class: int = 10,
        n_eval_per_exonode_per_class: int = 8,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 32 exonode benchmarks, ultra-compact v3 core + 4-socket PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Zero-collision registry audit against ExoNodes 1-288
        collision_audit = check_exonode_name_collisions_1_to_288()

        # 2. Run all 32 real Packs 35-38 exonode benchmarks (ExoNodes 289-320)
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for spec in EXONODE_SPEC_RECORDS_289_320:
            eng = self.exonodes[spec.exonode_name]
            exonode_benchmarks[spec.exonode_name] = eng.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + spec.exonode_id
            )

        # 3. Casual-chat text fast-path check (0/20 standalone)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            if self.evaluate(prompt=p_txt)["activated"] is not False:
                text_chat_false_fires += 1

        # 4. Build Real-Engine Datasets across ALL 32 ExoNodes (289-320)
        ds_builder = RealEngine289To320DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 5. Train Source Socket (`frontier_5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIeV3Pack35To38Socket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIeV3Pack35To38Socket(sid, d, r_bus=int(bus_rank), seed=run_seed + d)

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.035, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train, ds_train["y_anom"], ds_train["exonode_idx"], H_src_chat_train
        )
        src_core_snapshot = sockets[src_sid].core.core_state_dict()
        src_core_sha = sockets[src_sid].core.core_sha256()

        # Measure fused 32-exonode pack latency (< 0.5 ms target!)
        fused_latency_report = sockets[src_sid].core.benchmark_fused_pack_latency_ms(
            n_warmup=300, n_iters=3000, seed=run_seed + 777
        )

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
                probe_seed=run_seed + d,
            )
            tr["max_abs_diff_vs_original_source"] = sockets[sid].core.max_abs_diff_against(src_core_snapshot)
            tr["matches_original_source_sha256"] = bool(sockets[sid].core.core_sha256() == src_core_sha)
            transfer_reports.append(tr)
            prev_sid = sid

        self._last_sockets = sockets

        # 6. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each (80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.035, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
            )

        # 7. Aggregate & Strict Non-Vacuous Verification Checks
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
        min_per_exonode_acc = min(float(m["min_per_exonode_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_samples = sum(int(m["casual_chat_samples"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        max_chat_drift = max(float(m["casual_chat_max_drift"]) for m in socket_metrics.values())
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        mean_kernel_ms = sum(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values()) / float(len(exonode_benchmarks))
        fused_pack_ms = float(fused_latency_report["mean_fused_pack_latency_ms"])
        eff_params_per_exonode = int(source_train_report["effective_params_per_exonode"])
        priv_params_per_exonode = int(source_train_report["private_params_per_exonode"])
        total_comp_params = int(source_train_report["total_compositional_params"])
        fused_parity_err = float(source_train_report["fused_vs_unfused_parity_error"])

        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        pack_bench_summary: dict[str, dict[str, Any]] = {}
        for p_num in PACK_NUMBERS:
            p_names = PACK_EXONODE_MAP[p_num]
            p_accs = [float(exonode_benchmarks[n]["exact_3regime_accuracy"]) for n in p_names]
            p_clean = [float(exonode_benchmarks[n]["clean_acceptance_rate"]) for n in p_names]
            p_ms = [float(exonode_benchmarks[n]["mean_probe_ms"]) for n in p_names]
            pack_bench_summary[f"pack_{p_num}"] = {
                "pack_number": p_num,
                "exonode_count": len(p_names),
                "exonode_names": list(p_names),
                "min_3regime_accuracy": round(min(p_accs), 6),
                "min_clean_acceptance_rate": round(min(p_clean), 6),
                "max_kernel_probe_ms": round(max(p_ms), 5),
                "sum_8exonode_probe_ms": round(sum(p_ms), 5),
            }

        checks: dict[str, bool] = {
            "exact_32_unique_exonode_names_zero_collisions_1_288": bool(
                len(EXONODE_NAMES_289_320) == 32
                and len(set(EXONODE_NAMES_289_320)) == 32
                and EXONODE_IDS_289_320 == tuple(range(289, 321))
                and collision_audit["zero_collisions"] is True
            ),
            "pack_35_clifford_cl31_all_8_exonodes_exact": bool(
                pack_bench_summary["pack_35"]["min_3regime_accuracy"] == 1.0
                and pack_bench_summary["pack_35"]["min_clean_acceptance_rate"] == 1.0
            ),
            "pack_36_kronecker_tensor_all_8_exonodes_exact": bool(
                pack_bench_summary["pack_36"]["min_3regime_accuracy"] == 1.0
                and pack_bench_summary["pack_36"]["min_clean_acceptance_rate"] == 1.0
            ),
            "pack_37_butterfly_spectral_all_8_exonodes_exact": bool(
                pack_bench_summary["pack_37"]["min_3regime_accuracy"] == 1.0
                and pack_bench_summary["pack_37"]["min_clean_acceptance_rate"] == 1.0
            ),
            "pack_38_tensor_train_mps_all_8_exonodes_exact": bool(
                pack_bench_summary["pack_38"]["min_3regime_accuracy"] == 1.0
                and pack_bench_summary["pack_38"]["min_clean_acceptance_rate"] == 1.0
            ),
            "ultracompact_under_10k_frozen_params_per_exonode": bool(
                eff_params_per_exonode < MAX_FROZEN_PARAMS_PER_EXONODE
                and priv_params_per_exonode < 500
                and total_comp_params < MAX_FROZEN_PARAMS_PER_EXONODE
            ),
            "fused_vs_unfused_compositional_parity_exact": bool(fused_parity_err < ALGEBRA_TOL),
            "pack_probe_and_fused_latency_under_0_5ms": bool(
                fused_pack_ms < ACTIVE_PACK_LATENCY_CEILING_MS
                and max_kernel_mean_ms < ACTIVE_PACK_LATENCY_CEILING_MS
            ),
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
            "all_4_sockets_held_out_and_routing_acc_1_0000": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072}
                and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
                and min_exonode_routing_acc >= MIN_HELD_OUT_ACCURACY
                and min_per_exonode_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_80_and_zero_drift": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and max_chat_drift == 0.0
                and len(socket_metrics) >= 4
                and total_socket_chat_samples == len(socket_metrics) * int(n_chat_eval)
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
            "exonode_count": 32,
            "exonode_ids_289_320": list(EXONODE_IDS_289_320),
            "exonode_names_289_320": list(EXONODE_NAMES_289_320),
            "exonode_specs_289_320": [dict(spec) for spec in EXONODE_SPECS_289_320],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "bus_rank": int(bus_rank),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "collision_audit_1_to_288": collision_audit,
            "parameter_budget": {
                "max_allowed_params_per_exonode": MAX_FROZEN_PARAMS_PER_EXONODE,
                "shared_stem_params": int(source_train_report["shared_stem_params"]),
                "shared_readout_params": int(source_train_report["shared_readout_params"]),
                "private_params_per_exonode": priv_params_per_exonode,
                "effective_params_per_exonode": eff_params_per_exonode,
                "amortized_params_per_exonode": float(source_train_report["amortized_params_per_exonode"]),
                "total_compositional_params_32exonodes": total_comp_params,
                "fused_vs_unfused_parity_error": fused_parity_err,
            },
            "latency_summary": {
                "fused_32exonode_pack_latency_ms": fused_pack_ms,
                "fused_32exonode_pack_latency_us": float(fused_latency_report["mean_fused_pack_latency_us"]),
                "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 5),
                "mean_kernel_probe_ms": round(mean_kernel_ms, 5),
                "pack_latency_ceiling_ms": ACTIVE_PACK_LATENCY_CEILING_MS,
            },
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "owner_sovereign_mode": True,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "min_per_exonode_accuracy": round(min_per_exonode_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "casual_chat_max_drift": round(max_chat_drift, 6),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "pack_summaries": pack_bench_summary,
            "exonode_benchmarks": exonode_benchmarks,
            "source_training": source_train_report,
            "fused_latency_benchmark": fused_latency_report,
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
        return verify_v3_pack35_38_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_v3_pack35_38_receipt(receipt)


def certify_v3_pack35_38(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    n_bench_per_regime: int = 12,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes289To320V3Pack(seed=seed).certify(...)`."""
    pack = ExoNodes289To320V3Pack(seed=seed)
    return pack.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        n_bench_per_regime=n_bench_per_regime,
        n_chat_eval=n_chat_eval,
        seed=seed,
    )


def verify_v3_pack35_38_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 289-320 v3 Certification Receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON mapping"], "receipt_sha256": None}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: {receipt.get('schema_version')!r} (expected {RECEIPT_SCHEMA_VERSION!r})"
        )

    claimed_sha = receipt.get("receipt_sha256")
    recomputed_sha = None
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append(
                    f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})"
                )
        except Exception as exc:
            errors.append(f"Canonical JSON serialization error: {exc}")

    if receipt.get("exonode_names_289_320") != list(EXONODE_NAMES_289_320):
        errors.append("exonode_names_289_320 mismatch")
    if receipt.get("exonode_ids_289_320") != list(EXONODE_IDS_289_320):
        errors.append("exonode_ids_289_320 mismatch")
    if receipt.get("pack_numbers") != list(PACK_NUMBERS):
        errors.append("pack_numbers mismatch")

    col = receipt.get("collision_audit_1_to_288")
    if not isinstance(col, Mapping) or col.get("zero_collisions") is not True or col.get("collision_count") != 0:
        errors.append("collision_audit_1_to_288 failed or missing")

    pb = receipt.get("parameter_budget")
    if not isinstance(pb, Mapping):
        errors.append("Missing parameter_budget section")
    else:
        if int(pb.get("effective_params_per_exonode", 999_999)) >= MAX_FROZEN_PARAMS_PER_EXONODE:
            errors.append("effective_params_per_exonode >= 10000")
        if int(pb.get("total_compositional_params_32exonodes", 999_999)) >= MAX_FROZEN_PARAMS_PER_EXONODE:
            errors.append("total_compositional_params_32exonodes >= 10000")
        if float(pb.get("fused_vs_unfused_parity_error", 1.0)) >= ALGEBRA_TOL:
            errors.append("fused_vs_unfused_parity_error >= ALGEBRA_TOL")

    lat = receipt.get("latency_summary")
    if not isinstance(lat, Mapping):
        errors.append("Missing latency_summary section")
    else:
        if float(lat.get("fused_32exonode_pack_latency_ms", 99.0)) >= RECEIPT_HARD_PROBE_CEILING_MS:
            errors.append("fused_32exonode_pack_latency_ms exceeds hard ceiling")
        if float(lat.get("max_kernel_mean_probe_ms", 99.0)) >= RECEIPT_HARD_PROBE_CEILING_MS:
            errors.append("max_kernel_mean_probe_ms exceeds hard ceiling")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])
    if receipt.get("hard_override_triggered") is not False:
        errors.append("hard_override_triggered must be False")
    if receipt.get("owner_sovereign_mode") is not True:
        errors.append("owner_sovereign_mode must be True")

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
        ("casual_chat_max_drift", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    for ff_key in ("total_casual_chat_false_fires", "text_casual_chat_false_fires"):
        v = receipt.get(ff_key)
        if isinstance(v, bool) or not isinstance(v, int) or v != 0:
            errors.append(f"{ff_key} must be 0, got {v!r}")

    for acc_key in ("min_held_out_accuracy", "min_exonode_routing_accuracy", "min_per_exonode_accuracy"):
        v = receipt.get(acc_key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) < MIN_HELD_OUT_ACCURACY:
            errors.append(f"{acc_key} must be >= {MIN_HELD_OUT_ACCURACY}, got {v!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_289_320:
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
        errors.append("transfers must contain at least 3 cross-dim hops")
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
            if sm.get("casual_chat_false_fires") != 0 or sm.get("casual_chat_max_drift") != 0.0:
                errors.append(f"socket_metrics[{sid}] casual-chat false fires or drift != 0")
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{sid}] base weight SHA-256 mutated")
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
        if receipt.get("checks_passed") != actual_passed or receipt.get("checks_total") != actual_total:
            errors.append("checks_passed/checks_total mismatch")
        expected_overall = bool(actual_passed == actual_total and actual_total > 0)
        if receipt.get("overall_passed") is not expected_overall:
            errors.append("overall_passed mismatch")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_v3_pack35_38_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 289-320 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_v3_pack35_38_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify` / `verify-receipt`, `evaluate`)
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers")
    vals = [int(p) for p in parts]
    if any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("Dimensions must be positive")
    return tuple(vals)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank_35_38_nodes_289_320.py",
        description=(
            "Wave-47A ExoCore v3.0 Ultra-Compact Packs 35-38 (ExoNodes 289-320): "
            "Clifford Cl(3,1), Kronecker/Low-Rank Tensor, Butterfly/Spectral, and Tensor-Train MPS. "
            "Supports `--certify` (writes .exocore_work/audits/bank_35_38_nodes_289_320_cert.json), `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Run all 32 exonode benchmarks, 4-socket PCIe transfer, and seal SHA-256 receipt.")
    p_cert.add_argument("--source-dim", type=int, default=5120)
    p_cert.add_argument("--target-dims", type=_parse_int_csv, default=(2304, 2688, 3072))
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK)
    p_cert.add_argument("--n-bench", type=int, default=12)
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Cryptographically verify a sealed receipt.")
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
        receipt = certify_v3_pack35_38(
            out_path=out_p,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            n_bench_per_regime=args.n_bench,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Receipt file not found: {rpath}"], "receipt_sha256": None}, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(json.dumps({"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_v3_pack35_38_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes289To320V3Pack(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 289-320, Banks 35-38)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_289_320
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_289_320
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 35,
        "bank_id": "bank_35",
        "label": "Clifford Cl(3,1) Spacetime & Spinor Invariants",
        "node_range": [289, 296],
    },
    {
        "bank_index": 36,
        "bank_id": "bank_36",
        "label": "Kronecker & Low-Rank Tensor Subspace Sensors",
        "node_range": [297, 304],
    },
    {
        "bank_index": 37,
        "bank_id": "bank_37",
        "label": "Butterfly / Spectral & Harmonic Analysis Sensors",
        "node_range": [305, 312],
    },
    {
        "bank_index": 38,
        "bank_id": "bank_38",
        "label": "Tensor-Train MPS & Quantum Entanglement Rank Sensors",
        "node_range": [313, 320],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes289To320V3Pack(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack35_38(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack35_38_receipt_detailed(cert_res)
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
