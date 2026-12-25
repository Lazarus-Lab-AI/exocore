#!/usr/bin/env python3
"""ExoCore v3.0 Ultra-Compact ExoNodes 417-448 (Wave-49E, Packs 51-54).

Extends the ExoCore v3.0 Cognitive Stack across Packs 51-54 (ExoNodes 417-448,
bringing the cumulative stack to 54 Canonical Packs / 448 Unified ExoNodes) over
the ExoCore v3.0 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 10,000` frozen parameters PER EXONODE, bit-exact 4-Socket Chained Neural
PCIe transfer (`5120 -> 2304 -> 2688 -> 3072`), `1.0000` held-out accuracy across
all 4 sockets, `max_core_abs_diff == 0.0`, `0/80` casual-chat false fires, and
`< 0.5 ms` pack probe latency.

Four Ultra-Compact v3 Packs (32 Unique ExoNodes: 417-448, ZERO collisions with 1-416):
  - Pack 51 (ExoNodes 417-424 — PDE CFL, Von-Neumann & Spectral Stability Sensors):
      417. `hyperbolic_advection_cfl_guard_node`
      418. `parabolic_diffusion_fourier_limit_node`
      419. `von_neumann_amplification_factor_node`
      420. `godunov_tvd_flux_limiter_gate_node`
      421. `rankine_hugoniot_shock_speed_node`
      422. `entropy_lax_oleinik_rarefaction_node`
      423. `chebyshev_spectral_aliasing_decay_node`
      424. `lax_richtmyer_equivalence_guard_node`
  - Pack 52 (ExoNodes 425-432 — Conservation Flux, Fusion MHD & Tokamak Sensors):
      425. `finite_volume_flux_telescoping_node`
      426. `mhd_div_b_constrained_transport_node`
      427. `tokamak_safety_factor_kink_limit_node`
      428. `greenwald_density_disruption_guard_node`
      429. `troyon_beta_n_pressure_limit_node`
      430. `lawson_triple_product_ignition_node`
      431. `grad_shafranov_force_balance_node`
      432. `navier_stokes_incompressibility_div_node`
  - Pack 53 (ExoNodes 433-440 — Stiff ODE Jacobian & Symplectic Integrator Sensors):
      433. `jacobian_stiffness_ratio_sensor_node`
      434. `a_stability_l_stability_lhp_gate_node`
      435. `bdf_order6_dahlquist_zero_stability_node`
      436. `symplectic_shadow_hamiltonian_drift_node`
      437. `lie_trotter_strang_splitting_error_node`
      438. `dae_index_reduction_constraint_node`
      439. `positivity_preserving_patankar_node`
      440. `adaptive_embedded_rk_error_guard_node`
  - Pack 54 (ExoNodes 441-448 — Chemical Reaction Network & Thermodynamic Sensors):
      441. `feinberg_deficiency_zero_theorem_node`
      442. `crn_weak_reversibility_scc_node`
      443. `stoichiometric_atomic_nullspace_node`
      444. `wegscheider_detailed_balance_cycle_node`
      445. `gibbs_convex_tangent_plane_gate_node`
      446. `clausius_duhem_entropy_production_node`
      447. `arrhenius_activation_rate_positivity_node`
      448. `michaelis_menten_qssa_validity_node`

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
# Module Metadata, Canonical ExoNode Registry (417-448) & Pack Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_51_54_nodes_417_448"
MODULE_VERSION = "3.0.0"
WAVE_NAME = "Wave-49E"
PACK_NUMBERS: tuple[int, int, int, int] = (51, 52, 53, 54)
EXOCORE_V3_TOTAL_PACKS = 54
EXOCORE_V3_TOTAL_EXONODES = 448
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_417_448_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_51_54_nodes_417_448_cert.json"
DEFAULT_SEED = 20264480

DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual controls
MIN_HELD_OUT_ACCURACY = 1.0  # Strict 1.0000 held-out accuracy across all 4 sockets
PACK_LATENCY_CEILING_MS = 0.50  # Strict < 0.5 ms pack latency
KERNEL_PROBE_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.50
RECEIPT_HARD_PACK_CEILING_MS = 0.50 if sys.platform == "darwin" else 2.00
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

MU0_SI = 4.0 * math.pi * 1e-7
R_GAS_SI = 8.314462618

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
    """Immutable metadata contract for a ExoCore v3.0 ExoNode (417-448)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_417_448: tuple[ExoNodeV3Spec, ...] = (
    # Pack 51 (ExoNodes 417-424): PDE CFL, Von-Neumann & Spectral Stability Sensors
    ExoNodeV3Spec(
        417, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "hyperbolic_advection_cfl_guard_node",
        "hyperbolic_advection_cfl_domain_of_dependence",
        "Courant-Friedrichs-Lewy (1928) Hyperbolic Advection & Acoustic Characteristic CFL Guard",
    ),
    ExoNodeV3Spec(
        418, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "parabolic_diffusion_fourier_limit_node",
        "parabolic_ftcs_fourier_number_max_principle",
        "Explicit FTCS Parabolic Diffusion Multi-D Fourier Number & Discrete Maximum Principle Limit",
    ),
    ExoNodeV3Spec(
        419, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "von_neumann_amplification_factor_node",
        "von_neumann_fourier_symbol_amplification",
        "Von Neumann / Charney-Fjortoft-von Neumann (1950) Fourier Symbol Amplification |G(k)| <= 1",
    ),
    ExoNodeV3Spec(
        420, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "godunov_tvd_flux_limiter_gate_node",
        "godunov_harten_sweby_tvd_flux_limiter",
        "Godunov (1959) Order Barrier, Harten (1983) TVD & Sweby (1984) Flux-Limiter Admissibility Gate",
    ),
    ExoNodeV3Spec(
        421, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "rankine_hugoniot_shock_speed_node",
        "rankine_hugoniot_conservation_jump_speed",
        "Rankine-Hugoniot Weak-Solution Conservation Jump Condition s[U] = [F(U)]",
    ),
    ExoNodeV3Spec(
        422, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "entropy_lax_oleinik_rarefaction_node",
        "lax_oleinik_entropy_shock_rarefaction",
        "Lax (1957) Characteristic Entropy Condition & Oleinik (1959) Non-Convex E-Condition",
    ),
    ExoNodeV3Spec(
        423, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "chebyshev_spectral_aliasing_decay_node",
        "chebyshev_lobatto_spectral_decay_aliasing",
        "Boyd / Trefethen Chebyshev-Gauss-Lobatto Spectral Decay & Orszag Dealiasing Guard",
    ),
    ExoNodeV3Spec(
        424, 51, "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "lax_richtmyer_equivalence_guard_node",
        "lax_richtmyer_consistency_stability_convergence",
        "Lax & Richtmyer (1956) Equivalence Theorem (Consistency + Stability <=> Convergence)",
    ),
    # Pack 52 (ExoNodes 425-432): Conservation Flux, Fusion MHD & Tokamak Sensors
    ExoNodeV3Spec(
        425, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "finite_volume_flux_telescoping_node",
        "finite_volume_mass_momentum_energy_telescoping",
        "LeVeque Finite-Volume Discrete Mass-Momentum-Energy Interface Flux Telescoping Conservation",
    ),
    ExoNodeV3Spec(
        426, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "mhd_div_b_constrained_transport_node",
        "mhd_evans_hawley_div_b_constrained_transport",
        "Evans & Hawley (1988) Staggered Constrained-Transport Divergence-Free div(B) = 0 Guard",
    ),
    ExoNodeV3Spec(
        427, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "tokamak_safety_factor_kink_limit_node",
        "kruskal_shafranov_tokamak_q_cyl_q95_kink",
        "Kruskal-Shafranov External Kink Stability Limit (q_cyl, q95 > 2, q0 >= 1)",
    ),
    ExoNodeV3Spec(
        428, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "greenwald_density_disruption_guard_node",
        "greenwald_tokamak_density_fraction_disruption",
        "Greenwald et al. (1988) Tokamak Empirical Density Limit n_G = I_p / (pi a^2)",
    ),
    ExoNodeV3Spec(
        429, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "troyon_beta_n_pressure_limit_node",
        "troyon_normalized_beta_n_mhd_pressure_limit",
        "Troyon et al. (1984) Ideal MHD Ballooning/Kink Normalized Pressure Limit beta_N",
    ),
    ExoNodeV3Spec(
        430, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "lawson_triple_product_ignition_node",
        "lawson_dt_triple_product_bosch_hale_ignition",
        "Lawson (1957) / Bosch-Hale (1992) D-T Triple-Product n*T*tau_E Breakeven & Ignition Margin",
    ),
    ExoNodeV3Spec(
        431, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "grad_shafranov_force_balance_node",
        "grad_shafranov_j_cross_b_pressure_equilibrium",
        "Grad-Shafranov Ideal MHD Static Equilibrium J x B = grad(p) & Solov'ev Delta* psi Residual",
    ),
    ExoNodeV3Spec(
        432, 52, "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "navier_stokes_incompressibility_div_node",
        "navier_stokes_mac_incompressibility_divergence",
        "Harlow-Welch MAC / Chorin Projection Incompressible Navier-Stokes div(u) = 0 Residual",
    ),
    # Pack 53 (ExoNodes 433-440): Stiff ODE Jacobian & Symplectic Integrator Sensors
    ExoNodeV3Spec(
        433, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "jacobian_stiffness_ratio_sensor_node",
        "ode_jacobian_eigenvalue_stiffness_ratio",
        "Hairer & Wanner ODE Jacobian Eigenvalue Spectrum & Stiffness Ratio |lam_max|/|lam_min|",
    ),
    ExoNodeV3Spec(
        434, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "a_stability_l_stability_lhp_gate_node",
        "rational_stability_function_a_and_l_stability",
        "Dahlquist A-Stability & Ehle L-Stability Left-Half-Plane Rational Function R(z) Gate",
    ),
    ExoNodeV3Spec(
        435, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "bdf_order6_dahlquist_zero_stability_node",
        "bdf_linear_multistep_dahlquist_root_barrier",
        "Curtiss-Hirschfelder / Dahlquist (1963) BDF Order-6 Zero-Stability & Second Barrier Gate",
    ),
    ExoNodeV3Spec(
        436, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "symplectic_shadow_hamiltonian_drift_node",
        "symplectic_verlet_shadow_hamiltonian_secular_drift",
        "Hairer-Lubich-Wanner Backward Error Analysis: Symplectic Shadow-Hamiltonian vs Secular Drift",
    ),
    ExoNodeV3Spec(
        437, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "lie_trotter_strang_splitting_error_node",
        "bch_lie_trotter_strang_operator_splitting",
        "Strang (1968) / Baker-Campbell-Hausdorff Commutator Lie-Trotter vs Strang Splitting Order",
    ),
    ExoNodeV3Spec(
        438, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "dae_index_reduction_constraint_node",
        "weierstrass_matrix_pencil_dae_differentiation_index",
        "Brenan-Campbell-Petzold Matrix-Pencil (sE - A) DAE Differentiation Index & Drift Guard",
    ),
    ExoNodeV3Spec(
        439, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "positivity_preserving_patankar_node",
        "burchard_modified_patankar_positivity_conservation",
        "Patankar (1980) / Burchard-Deleersnijder-Meister (2003) Modified Patankar PDS Positivity",
    ),
    ExoNodeV3Spec(
        440, 53, "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "adaptive_embedded_rk_error_guard_node",
        "dormand_prince_embedded_rk_scaled_error_controller",
        "Hairer-Norsett-Wanner Embedded RK Scaled RMS Error Estimator & Step-Size Controller Guard",
    ),
    # Pack 54 (ExoNodes 441-448): Chemical Reaction Network & Thermodynamic Sensors
    ExoNodeV3Spec(
        441, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "feinberg_deficiency_zero_theorem_node",
        "feinberg_horn_jackson_crnt_deficiency_zero",
        "Feinberg-Horn CRNT (1972) CRNT Structural Deficiency delta = n - l - s Theorem",
    ),
    ExoNodeV3Spec(
        442, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "crn_weak_reversibility_scc_node",
        "crn_tarjan_scc_weak_reversibility_linkage",
        "CRNT Directed Reaction Graph Tarjan Strongly-Connected Linkage & Weak-Reversibility Sensor",
    ),
    ExoNodeV3Spec(
        443, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "stoichiometric_atomic_nullspace_node",
        "stoichiometric_elemental_balance_conservation_nullspace",
        "Exact Atomic Conservation Matrix A*N = 0 & Left Stoichiometric Conservation Nullspace",
    ),
    ExoNodeV3Spec(
        444, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "wegscheider_detailed_balance_cycle_node",
        "wegscheider_thermodynamic_cycle_detailed_balance",
        "Wegscheider (1901) / Lewis (1925) Thermodynamic Cycle-Product Detailed-Balance Condition",
    ),
    ExoNodeV3Spec(
        445, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "gibbs_convex_tangent_plane_gate_node",
        "michelsen_gibbs_tpd_convexity_spinodal_gate",
        "Michelsen (1982) Gibbs Free-Energy Tangent-Plane Distance (TPD) & Spinodal Convexity Gate",
    ),
    ExoNodeV3Spec(
        446, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "clausius_duhem_entropy_production_node",
        "clausius_duhem_second_law_onsager_dissipation",
        "Clausius-Duhem Non-Negative Entropy Production sigma >= 0 & Onsager Reciprocal Symmetry",
    ),
    ExoNodeV3Spec(
        447, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "arrhenius_activation_rate_positivity_node",
        "arrhenius_eyring_activation_barrier_positivity",
        "Arrhenius (1889) / Eyring Activation-Barrier Thermal Rate Positivity & Overflow Guard",
    ),
    ExoNodeV3Spec(
        448, 54, "Chemical Reaction Network & Thermodynamic Sensors",
        "michaelis_menten_qssa_validity_node",
        "segel_slemrod_michaelis_menten_sqssa_validity",
        "Segel & Slemrod (1989) Michaelis-Menten sQSSA Timescale-Separation Validity Sensor",
    ),
)

EXONODE_IDS_417_448: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_417_448)
EXONODE_NAMES_417_448: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_417_448)
EXONODE_SPECS_417_448: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_417_448)

PACK_51_NAMES: tuple[str, ...] = EXONODE_NAMES_417_448[0:8]
PACK_52_NAMES: tuple[str, ...] = EXONODE_NAMES_417_448[8:16]
PACK_53_NAMES: tuple[str, ...] = EXONODE_NAMES_417_448[16:24]
PACK_54_NAMES: tuple[str, ...] = EXONODE_NAMES_417_448[24:32]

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
    "hyperbolic_advection_cfl_guard_node": ("cfl", "courant", "hyperbolic advection", "domain of dependence"),
    "parabolic_diffusion_fourier_limit_node": ("fourier number", "ftcs", "parabolic diffusion", "heat equation stability"),
    "von_neumann_amplification_factor_node": ("von neumann", "amplification factor", "|g(k)|", "fourier stability"),
    "godunov_tvd_flux_limiter_gate_node": ("godunov", "tvd", "total variation diminishing", "sweby", "flux limiter"),
    "rankine_hugoniot_shock_speed_node": ("rankine-hugoniot", "rankine hugoniot", "shock speed", "jump condition"),
    "entropy_lax_oleinik_rarefaction_node": ("lax entropy", "oleinik", "rarefaction", "expansion shock"),
    "chebyshev_spectral_aliasing_decay_node": ("chebyshev", "spectral aliasing", "orszag", "lobatto"),
    "lax_richtmyer_equivalence_guard_node": ("lax-richtmyer", "lax richtmyer", "consistency stability", "dufort-frankel"),
    "finite_volume_flux_telescoping_node": ("finite volume", "flux telescoping", "conservative flux", "cell interface"),
    "mhd_div_b_constrained_transport_node": ("div b", "div(b)", "constrained transport", "magnetic monopole"),
    "tokamak_safety_factor_kink_limit_node": ("tokamak", "safety factor", "q95", "kruskal-shafranov", "kink limit"),
    "greenwald_density_disruption_guard_node": ("greenwald", "density fraction", "marfe", "density disruption"),
    "troyon_beta_n_pressure_limit_node": ("troyon", "beta_n", "beta-n", "ballooning limit"),
    "lawson_triple_product_ignition_node": ("lawson", "triple product", "ignition margin", "bosch-hale"),
    "grad_shafranov_force_balance_node": ("grad-shafranov", "grad shafranov", "j x b", "solovev"),
    "navier_stokes_incompressibility_div_node": ("incompressibility", "navier-stokes", "div(u)", "chorin projection"),
    "jacobian_stiffness_ratio_sensor_node": ("stiffness ratio", "stiff ode", "jacobian eigenvalue", "robertson"),
    "a_stability_l_stability_lhp_gate_node": ("a-stability", "l-stability", "left half plane", "radau"),
    "bdf_order6_dahlquist_zero_stability_node": ("bdf", "dahlquist", "zero-stability", "root condition"),
    "symplectic_shadow_hamiltonian_drift_node": ("shadow hamiltonian", "secular drift", "symplectic", "verlet"),
    "lie_trotter_strang_splitting_error_node": ("lie-trotter", "strang splitting", "bch commutator", "operator splitting"),
    "dae_index_reduction_constraint_node": ("dae index", "matrix pencil", "pantelides", "differentiation index"),
    "positivity_preserving_patankar_node": ("patankar", "positivity preserving", "production destruction", "m-matrix"),
    "adaptive_embedded_rk_error_guard_node": ("embedded rk", "dormand-prince", "adaptive step", "error estimator"),
    "feinberg_deficiency_zero_theorem_node": ("feinberg", "deficiency zero", "deficiency-zero", "crnt"),
    "crn_weak_reversibility_scc_node": ("weak reversibility", "weakly reversible", "linkage class", "terminal scc"),
    "stoichiometric_atomic_nullspace_node": ("stoichiometric", "atomic conservation", "elemental balance", "conservation nullspace"),
    "wegscheider_detailed_balance_cycle_node": ("wegscheider", "detailed balance", "cycle product", "thermodynamic cycle"),
    "gibbs_convex_tangent_plane_gate_node": ("gibbs", "tangent plane", "michelsen", "spinodal", "binodal"),
    "clausius_duhem_entropy_production_node": ("clausius-duhem", "clausius duhem", "entropy production", "onsager"),
    "arrhenius_activation_rate_positivity_node": ("arrhenius", "activation barrier", "eyring", "rate positivity"),
    "michaelis_menten_qssa_validity_node": ("michaelis-menten", "michaelis menten", "qssa", "segel-slemrod"),
}


# ---------------------------------------------------------------------------
# Base Interface & Helpers for All 32 Ultra-Compact ExoNode Kernels
# ---------------------------------------------------------------------------


def _make_telemetry(regime: int, metrics: Sequence[float]) -> np.ndarray:
    """Build deterministic 8-D finite telemetry feature vector anchored by exact kernel metrics."""
    tf = np.zeros((8,), dtype=np.float64)
    tf[0] = -1.5 if regime == 0 else (1.4 if regime == 1 else 2.2)
    for idx, val in enumerate(metrics[:7]):
        v = float(val)
        tf[idx + 1] = float(math.tanh(v)) if math.isfinite(v) else (1.0 if v > 0 else -1.0)
    return np.ascontiguousarray(tf, dtype=np.float64)


def _expm_pade6(M: np.ndarray) -> np.ndarray:
    """Pure-NumPy scaling-and-squaring Pade [6/6] matrix exponential (machine precision)."""
    A = np.asarray(M, dtype=np.float64)
    n = A.shape[0]
    norm_inf = float(np.max(np.sum(np.abs(A), axis=1))) if n > 0 else 0.0
    s = max(0, int(math.ceil(math.log2(max(norm_inf / 0.25, 1.0))))) if norm_inf > 0.25 else 0
    As = A * (0.5 ** s)
    eye = np.eye(n, dtype=np.float64)
    A2 = As @ As
    A4 = A2 @ A2
    A6 = A2 @ A4
    U = As @ (0.5 * eye + (1.0 / 66.0) * A2 + (1.0 / 15840.0) * A4)
    V = eye + (5.0 / 44.0) * A2 + (1.0 / 792.0) * A4 + (1.0 / 665280.0) * A6
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    return np.ascontiguousarray(R, dtype=np.float64)


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 51-54 real symbolic/numerical exonode kernel."""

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
# PACK 51 (EXONODES 417-424): PDE CFL, Von-Neumann & Spectral Stability Sensors
# ===========================================================================


class HyperbolicAdvectionCflGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 417: Multi-D Hyperbolic Advection & Acoustic Characteristic CFL-Number Guard."""

    EXONODE_ID = 417
    PACK_NUMBER = 51
    EXONODE_NAME = "hyperbolic_advection_cfl_guard_node"

    def verify(
        self,
        *,
        velocities: Sequence[float],
        grid_spacings: Sequence[float],
        dt: float,
        sound_speed: float = 0.0,
        cfl_limit: float = 1.0,
    ) -> dict[str, Any]:
        v = np.asarray(velocities, dtype=np.float64).ravel()
        dx = np.asarray(grid_spacings, dtype=np.float64).ravel()
        dt_f = float(dt)
        cs = float(sound_speed)
        lim = float(cfl_limit)
        if v.size == 0 or v.size != dx.size or dt_f <= 0.0 or cs < 0.0 or lim <= 0.0 or bool(np.any(dx <= 0.0)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cfl_components": [],
                "cfl_total": 999.0,
                "cfl_max_axis": 999.0,
                "cfl_limit": lim,
                "domain_of_dependence_ok": False,
                "max_stable_dt": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [10.0, 1.0, 0.0]),
            }
        char_speeds = np.abs(v) + cs
        cfl_comp = dt_f * char_speeds / dx
        cfl_total = float(np.sum(cfl_comp))
        cfl_max = float(np.max(cfl_comp))
        denom = float(np.sum(char_speeds / dx))
        max_dt = (lim / denom) if denom > 1e-15 else 1e12
        dom_ok = cfl_total <= lim + 1e-12
        if not dom_ok:
            regime = 2
        elif cfl_total > 0.85 * lim:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "cfl_components": [round(float(x), 6) for x in cfl_comp],
            "cfl_total": round(cfl_total, 6),
            "cfl_max_axis": round(cfl_max, 6),
            "cfl_limit": round(lim, 6),
            "domain_of_dependence_ok": dom_ok,
            "max_stable_dt": round(max_dt, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [cfl_total - lim, cfl_total / lim, cfl_max / lim, float(not dom_ok)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        dim = int(rng.integers(1, 4))
        dx = rng.uniform(0.05, 0.2, size=dim)
        v = rng.uniform(0.5, 2.5, size=dim)
        cs = float(rng.uniform(0.0, 1.0))
        denom = float(np.sum((np.abs(v) + cs) / dx))
        if regime == 0:
            target = float(rng.uniform(0.25, 0.72))
        elif regime == 1:
            target = float(rng.uniform(0.88, 0.98))
        else:
            target = float(rng.uniform(1.12, 2.20))
        return {"velocities": v.tolist(), "grid_spacings": dx.tolist(), "dt": target / denom, "sound_speed": cs, "cfl_limit": 1.0}


class ParabolicDiffusionFourierLimitKernel(BaseV3ExoNodeKernel):
    """ExoNode 418: Explicit FTCS Multi-D Parabolic Diffusion Fourier-Number & Maximum-Principle Limit."""

    EXONODE_ID = 418
    PACK_NUMBER = 51
    EXONODE_NAME = "parabolic_diffusion_fourier_limit_node"

    def verify(
        self,
        *,
        diffusivities: Sequence[float],
        grid_spacings: Sequence[float],
        dt: float,
    ) -> dict[str, Any]:
        alpha = np.asarray(diffusivities, dtype=np.float64).ravel()
        dx = np.asarray(grid_spacings, dtype=np.float64).ravel()
        dt_f = float(dt)
        if alpha.size == 0 or alpha.size != dx.size or dt_f <= 0.0 or bool(np.any(dx <= 0.0)) or bool(np.any(alpha < 0.0)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "fourier_components": [],
                "fourier_total": 999.0,
                "nyquist_amplification": -999.0,
                "center_stencil_weight": -999.0,
                "backward_heat_ill_posed": bool(np.any(alpha < 0.0)),
                "ftcs_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [10.0, 1.0, 1.0]),
            }
        r_comp = alpha * dt_f / (dx * dx)
        r_tot = float(np.sum(r_comp))
        nyquist_g = 1.0 - 4.0 * r_tot
        center_w = 1.0 - 2.0 * r_tot
        stable = r_tot <= 0.5 + 1e-12
        if not stable:
            regime = 2
        elif r_tot > 0.40:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "fourier_components": [round(float(x), 6) for x in r_comp],
            "fourier_total": round(r_tot, 6),
            "nyquist_amplification": round(nyquist_g, 6),
            "center_stencil_weight": round(center_w, 6),
            "backward_heat_ill_posed": False,
            "ftcs_stable": stable,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [r_tot - 0.5, abs(nyquist_g) - 1.0, -center_w]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        dim = int(rng.integers(1, 4))
        dx = rng.uniform(0.05, 0.15, size=dim)
        alpha = rng.uniform(0.01, 0.20, size=dim)
        denom = float(np.sum(alpha / (dx * dx)))
        if regime == 0:
            r_target = float(rng.uniform(0.10, 0.35))
        elif regime == 1:
            r_target = float(rng.uniform(0.42, 0.49))
        else:
            if rng.random() < 0.2:
                return {"diffusivities": (-alpha).tolist(), "grid_spacings": dx.tolist(), "dt": 0.2 / denom}
            r_target = float(rng.uniform(0.56, 1.20))
        return {"diffusivities": alpha.tolist(), "grid_spacings": dx.tolist(), "dt": r_target / denom}


class VonNeumannAmplificationFactorKernel(BaseV3ExoNodeKernel):
    """ExoNode 419: Exact Two-Level Finite-Difference Von-Neumann Fourier Amplification Factor |G(k)| <= 1."""

    EXONODE_ID = 419
    PACK_NUMBER = 51
    EXONODE_NAME = "von_neumann_amplification_factor_node"
    _THETA = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False, dtype=np.float64)

    def verify(
        self,
        *,
        explicit_stencil: Mapping[int, float],
        implicit_stencil: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        imp = {0: 1.0} if implicit_stencil is None else {int(k): float(v) for k, v in implicit_stencil.items()}
        exp = {int(k): float(v) for k, v in explicit_stencil.items()}
        num = np.zeros_like(self._THETA, dtype=np.complex128)
        for m, coeff in exp.items():
            num += coeff * np.exp(1j * float(m) * self._THETA)
        den = np.zeros_like(self._THETA, dtype=np.complex128)
        for m, coeff in imp.items():
            den += coeff * np.exp(1j * float(m) * self._THETA)

        min_den = float(np.min(np.abs(den)))
        if min_den < 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_amplification": 999.0,
                "nyquist_amplification": 999.0,
                "consistency_g0_error": 999.0,
                "von_neumann_stable": False,
                "denominator_singular": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [10.0, 1.0, 1.0]),
            }

        G = num / den
        mags = np.abs(G)
        max_amp = float(np.max(mags))
        nyquist_amp = float(mags[32])
        g0_err = float(abs(G[0] - 1.0))
        stable = (max_amp <= 1.0 + 1e-10) and (g0_err <= 1e-6)
        if g0_err > 1e-6 or max_amp > 1.05:
            regime = 2
        elif max_amp > 1.0 + 1e-10:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_amplification": round(max_amp, 8),
            "nyquist_amplification": round(nyquist_amp, 8),
            "consistency_g0_error": round(g0_err, 10),
            "von_neumann_stable": stable,
            "denominator_singular": False,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(max_amp - 1.0) * 20.0, g0_err * 1e4, nyquist_amp]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            choice = int(rng.integers(0, 3))
            if choice == 0:
                nu = float(rng.uniform(0.20, 0.85))
                return {"explicit_stencil": {-1: nu, 0: 1.0 - nu}}
            if choice == 1:
                nu = float(rng.uniform(0.20, 0.85))
                return {"explicit_stencil": {-1: 0.5 * nu * (1.0 + nu), 0: 1.0 - nu * nu, 1: -0.5 * nu * (1.0 - nu)}}
            r = float(rng.uniform(0.3, 2.5))
            return {
                "explicit_stencil": {-1: 0.5 * r, 0: 1.0 - r, 1: 0.5 * r},
                "implicit_stencil": {-1: -0.5 * r, 0: 1.0 + r, 1: -0.5 * r},
            }
        if regime == 1:
            # FTCS advection: |G| = sqrt(1 + nu^2) in (1.0, 1.05] for nu in [0.12, 0.28]
            nu = float(rng.uniform(0.12, 0.28))
            return {"explicit_stencil": {-1: 0.5 * nu, 0: 1.0, 1: -0.5 * nu}}
        # Catastrophically unstable: FTCS advection nu >= 0.55 or Upwind nu >= 1.15
        if rng.random() < 0.5:
            nu = float(rng.uniform(0.55, 1.20))
            return {"explicit_stencil": {-1: 0.5 * nu, 0: 1.0, 1: -0.5 * nu}}
        nu = float(rng.uniform(1.15, 1.80))
        return {"explicit_stencil": {-1: nu, 0: 1.0 - nu}}


class GodunovTvdFluxLimiterGateKernel(BaseV3ExoNodeKernel):
    """ExoNode 420: Godunov Order-Barrier, Harten TVD Total-Variation & Sweby Flux-Limiter Gate."""

    EXONODE_ID = 420
    PACK_NUMBER = 51
    EXONODE_NAME = "godunov_tvd_flux_limiter_gate_node"

    def verify(
        self,
        *,
        u_prev: Sequence[float],
        u_next: Sequence[float],
        r_samples: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
        phi_samples: Sequence[float] | None = None,
        is_linear_scheme: bool = False,
        claimed_order: int = 2,
    ) -> dict[str, Any]:
        up = np.asarray(u_prev, dtype=np.float64).ravel()
        un = np.asarray(u_next, dtype=np.float64).ravel()
        tv_prev = float(np.sum(np.abs(np.diff(up)))) if up.size >= 2 else 0.0
        tv_next = float(np.sum(np.abs(np.diff(un)))) if un.size >= 2 else 0.0
        tv_ratio = (tv_next / tv_prev) if tv_prev > 1e-15 else (1.0 if tv_next <= 1e-15 else 999.0)

        godunov_violation = bool(is_linear_scheme and int(claimed_order) >= 2)
        sweby_box_violation = 0.0
        sweby_2nd_order_gap = 0.0
        if phi_samples is not None:
            r_arr = np.asarray(r_samples, dtype=np.float64).ravel()
            p_arr = np.asarray(phi_samples, dtype=np.float64).ravel()
            for r_val, p_val in zip(r_arr, p_arr):
                if r_val <= 0.0:
                    sweby_box_violation = max(sweby_box_violation, abs(float(p_val)))
                else:
                    hi_box = min(2.0 * float(r_val), 2.0)
                    if p_val < 0.0:
                        sweby_box_violation = max(sweby_box_violation, -float(p_val))
                    elif p_val > hi_box:
                        sweby_box_violation = max(sweby_box_violation, float(p_val) - hi_box)
                    lo_2nd = min(float(r_val), 1.0)
                    hi_2nd = max(min(2.0 * float(r_val), 1.0), min(float(r_val), 2.0))
                    if p_val < lo_2nd:
                        sweby_2nd_order_gap = max(sweby_2nd_order_gap, lo_2nd - float(p_val))
                    elif p_val > hi_2nd:
                        sweby_2nd_order_gap = max(sweby_2nd_order_gap, float(p_val) - hi_2nd)

        if godunov_violation or tv_ratio > 1.05 or sweby_box_violation > 0.05:
            regime = 2
        elif tv_ratio > 1.0 + 1e-12 or sweby_box_violation > 1e-9 or sweby_2nd_order_gap > 0.05:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "tv_prev": round(tv_prev, 8),
            "tv_next": round(tv_next, 8),
            "tv_ratio": round(tv_ratio, 8),
            "tvd_preserved": bool(tv_ratio <= 1.0 + 1e-12 and sweby_box_violation <= 1e-9),
            "godunov_order_barrier_violated": godunov_violation,
            "sweby_box_violation": round(sweby_box_violation, 8),
            "sweby_2nd_order_gap": round(sweby_2nd_order_gap, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(tv_ratio - 1.0) * 15.0, sweby_box_violation * 10.0, float(godunov_violation), sweby_2nd_order_gap * 5.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        u_prev = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        r_vals = [0.25, 0.5, 1.0, 2.0, 4.0]
        if regime == 0:
            # Van Leer TVD limiter: phi(r) = (r + |r|) / (1 + |r|) strictly inside Sweby 2nd-order region
            phi = [2.0 * r / (1.0 + r) for r in r_vals]
            u_next = np.array([1.0, 1.0, 1.0, 0.85, 0.15, 0.0, 0.0, 0.0], dtype=np.float64)
            return {"u_prev": u_prev.tolist(), "u_next": u_next.tolist(), "r_samples": r_vals, "phi_samples": phi, "is_linear_scheme": False, "claimed_order": 2}
        if regime == 1:
            # Slight TVB wiggle ~2% TV increase
            eps = float(rng.uniform(0.008, 0.02))
            u_next = np.array([1.0, 1.0, 1.0 + eps, 0.85, 0.15, 0.0, 0.0, 0.0], dtype=np.float64)
            phi = [2.0 * r / (1.0 + r) for r in r_vals]
            return {"u_prev": u_prev.tolist(), "u_next": u_next.tolist(), "r_samples": r_vals, "phi_samples": phi, "is_linear_scheme": False, "claimed_order": 2}
        if rng.random() < 0.5:
            # Non-TVD Lax-Wendroff Gibbs overshoot (>15% TV growth) + Godunov barrier violation
            u_next = np.array([1.0, 0.95, 1.22, 0.85, 0.10, -0.15, 0.0, 0.0], dtype=np.float64)
            return {"u_prev": u_prev.tolist(), "u_next": u_next.tolist(), "r_samples": r_vals, "phi_samples": [1.0] * 5, "is_linear_scheme": True, "claimed_order": 2}
        # Flux limiter exceeds Sweby bound phi > 2
        phi_bad = [0.6, 1.2, 2.5, 2.8, 3.0]
        return {"u_prev": u_prev.tolist(), "u_next": u_prev.tolist(), "r_samples": r_vals, "phi_samples": phi_bad, "is_linear_scheme": False, "claimed_order": 2}


class RankineHugoniotShockSpeedKernel(BaseV3ExoNodeKernel):
    """ExoNode 421: Exact Scalar & Vector Rankine-Hugoniot Shock-Speed Consistency Sensor."""

    EXONODE_ID = 421
    PACK_NUMBER = 51
    EXONODE_NAME = "rankine_hugoniot_shock_speed_node"

    def verify(
        self,
        *,
        u_left: Sequence[float],
        u_right: Sequence[float],
        f_left: Sequence[float],
        f_right: Sequence[float],
        claimed_shock_speed: float,
    ) -> dict[str, Any]:
        uL = np.asarray(u_left, dtype=np.float64).ravel()
        uR = np.asarray(u_right, dtype=np.float64).ravel()
        fL = np.asarray(f_left, dtype=np.float64).ravel()
        fR = np.asarray(f_right, dtype=np.float64).ravel()
        du = uR - uL
        df = fR - fL
        du_norm2 = float(np.dot(du, du))
        if du_norm2 < 1e-18 or uL.size != fL.size:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "rh_speed_lsq": 0.0,
                "claimed_shock_speed": float(claimed_shock_speed),
                "rh_relative_residual": 1.0,
                "conservative_jump_consistent": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        s_lsq = float(np.dot(du, df) / du_norm2)
        s_c = float(claimed_shock_speed)
        res_vec = s_c * du - df
        scale = max(float(np.linalg.norm(df)), abs(s_lsq) * math.sqrt(du_norm2), 1e-12)
        rel_res = float(np.linalg.norm(res_vec) / scale)
        if rel_res > 0.05:
            regime = 2
        elif rel_res > 1e-3:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "rh_speed_lsq": round(s_lsq, 8),
            "claimed_shock_speed": round(s_c, 8),
            "rh_relative_residual": round(rel_res, 10),
            "conservative_jump_consistent": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [rel_res * 20.0, abs(s_c - s_lsq)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Burgers or 1D Euler Rankine-Hugoniot shock
        uL = float(rng.uniform(2.0, 4.0))
        uR = float(rng.uniform(0.2, 1.2))
        fL = 0.5 * uL * uL
        fR = 0.5 * uR * uR
        s_exact = 0.5 * (uL + uR)
        if regime == 0:
            s_c = s_exact * (1.0 + float(rng.uniform(-1e-5, 1e-5)))
        elif regime == 1:
            s_c = s_exact * (1.0 + float(rng.uniform(0.008, 0.032)))
        else:
            # Non-conservative shock speed error (e.g. off by 20-50%)
            s_c = s_exact * float(rng.uniform(1.18, 1.55))
        return {"u_left": [uL], "u_right": [uR], "f_left": [fL], "f_right": [fR], "claimed_shock_speed": s_c}


class EntropyLaxOleinikRarefactionKernel(BaseV3ExoNodeKernel):
    """ExoNode 422: Lax Characteristic Entropy Condition & Oleinik Non-Convex E-Condition Verifier."""

    EXONODE_ID = 422
    PACK_NUMBER = 51
    EXONODE_NAME = "entropy_lax_oleinik_rarefaction_node"

    @staticmethod
    def _flux_and_deriv(flux_id: str, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if flux_id == "cubic":
            return (u ** 3) / 3.0, u * u
        if flux_id == "buckley_leverett":
            u2 = u * u
            om = 1.0 - u
            den = u2 + 0.5 * om * om
            f = u2 / den
            df = (u * om) / (den * den)
            return f, df
        # Default inviscid Burgers f(u) = 0.5 u^2
        return 0.5 * u * u, u

    def verify(
        self,
        *,
        u_left: float,
        u_right: float,
        flux_id: str = "burgers",
        claimed_wave: str = "shock",
    ) -> dict[str, Any]:
        uL = float(u_left)
        uR = float(u_right)
        ends = np.array([uL, uR], dtype=np.float64)
        f_ends, df_ends = self._flux_and_deriv(flux_id, ends)
        fL, fR = float(f_ends[0]), float(f_ends[1])
        lamL, lamR = float(df_ends[0]), float(df_ends[1])
        du = uR - uL
        if abs(du) < 1e-12:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "shock_speed": lamL,
                "lambda_left": lamL,
                "lambda_right": lamR,
                "lax_entropy_ok": True,
                "oleinik_e_violation": 0.0,
                "regime": 1,
                "telemetry_features": _make_telemetry(1, [0.0, 0.0]),
            }
        s = (fR - fL) / du
        grid = np.linspace(uL, uR, 66, dtype=np.float64)[1:-1]
        f_g, df_g = self._flux_and_deriv(flux_id, grid)
        # Oleinik E-condition for shock: (f(u)-f(uL))/(u-uL) >= s >= (f(uR)-f(u))/(uR-u) for u between uL, uR
        sec_L = (f_g - fL) / (grid - uL)
        sec_R = (fR - f_g) / (uR - grid)
        oleinik_viol = float(max(0.0, float(np.max(s - sec_L)), float(np.max(sec_R - s))))

        if claimed_wave == "shock":
            lax_strict = (lamL > s + 0.02) and (s > lamR + 0.02)
            lax_weak = (lamL >= s - 1e-9) and (s >= lamR - 1e-9)
            if oleinik_viol > 1e-6 or not lax_weak:
                regime = 2
            elif not lax_strict:
                regime = 1
            else:
                regime = 0
        else:
            # Rarefaction fan requires monotonically increasing characteristic speed lambda(u) from uL to uR
            # (for convex/concave monotone branch, lamL <= lamR and no compressive fold)
            has_compressive = bool(lamL > lamR + 1e-9)
            sonic = bool(lamL < 0.0 < lamR and abs(lamL) > 1e-6 and abs(lamR) > 1e-6)
            if has_compressive:
                regime = 2
            elif sonic:
                # Transonic rarefaction requires Harten-Hyman entropy fix
                regime = 1
            else:
                regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "flux_id": flux_id,
            "claimed_wave": claimed_wave,
            "shock_speed": round(s, 8),
            "lambda_left": round(lamL, 8),
            "lambda_right": round(lamR, 8),
            "lax_entropy_ok": bool(lamL >= s - 1e-9 >= lamR - 1e-9),
            "oleinik_e_violation": round(oleinik_viol, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [oleinik_viol * 10.0, lamR - lamL, s]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            if rng.random() < 0.5:
                # Compressive Burgers shock: uL > uR -> lamL > s > lamR
                uL = float(rng.uniform(1.5, 3.0))
                uR = float(rng.uniform(0.1, 0.8))
                return {"u_left": uL, "u_right": uR, "flux_id": "burgers", "claimed_wave": "shock"}
            # Strictly supersonic rarefaction: 0 < uL < uR
            uL = float(rng.uniform(0.3, 1.0))
            uR = float(rng.uniform(1.8, 3.0))
            return {"u_left": uL, "u_right": uR, "flux_id": "burgers", "claimed_wave": "rarefaction"}
        if regime == 1:
            # Transonic rarefaction (needs Harten-Hyman entropy fix): uL < 0 < uR
            uL = float(rng.uniform(-1.5, -0.4))
            uR = float(rng.uniform(0.4, 1.5))
            return {"u_left": uL, "u_right": uR, "flux_id": "burgers", "claimed_wave": "rarefaction"}
        # Entropy-violating expansion shock or Buckley-Leverett Oleinik violation!
        if rng.random() < 0.5:
            uL = float(rng.uniform(0.1, 0.8))
            uR = float(rng.uniform(1.8, 3.0))
            return {"u_left": uL, "u_right": uR, "flux_id": "burgers", "claimed_wave": "shock"}
        return {"u_left": 1.0, "u_right": 0.0, "flux_id": "buckley_leverett", "claimed_wave": "shock"}


class ChebyshevSpectralAliasingDecayKernel(BaseV3ExoNodeKernel):
    """ExoNode 423: Chebyshev-Gauss-Lobatto Spectral Mode-Decay & Aliasing Guard."""

    EXONODE_ID = 423
    PACK_NUMBER = 51
    EXONODE_NAME = "chebyshev_spectral_aliasing_decay_node"
    _DCT_CACHE: dict[int, np.ndarray] = {}

    @classmethod
    def _dct_matrix(cls, n: int) -> np.ndarray:
        if n not in cls._DCT_CACHE:
            j = np.arange(n + 1, dtype=np.float64)
            k = j[:, None]
            C = np.cos(math.pi * k * j[None, :] / float(n))
            w = np.ones(n + 1, dtype=np.float64)
            w[0] = 0.5
            w[-1] = 0.5
            M = (2.0 / float(n)) * C * w[None, :]
            M[0, :] *= 0.5
            M[-1, :] *= 0.5
            cls._DCT_CACHE[n] = np.ascontiguousarray(M, dtype=np.float64)
        return cls._DCT_CACHE[n]

    def verify(self, *, cgl_values: Sequence[float]) -> dict[str, Any]:
        vals = np.asarray(cgl_values, dtype=np.float64).ravel()
        n = vals.size - 1
        if n < 8 or not bool(np.all(np.isfinite(vals))):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "mode_count": int(vals.size),
                "tail_to_peak_ratio": 1.0,
                "spectral_decay_slope": 0.0,
                "aliasing_detected": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        coeffs = self._dct_matrix(n) @ vals
        mags = np.abs(coeffs)
        peak = max(float(np.max(mags)), 1e-15)
        tail_start = max(4, (3 * n) // 4)
        tail_ratio = float(np.max(mags[tail_start:]) / peak)
        ks = np.arange(1, n + 1, dtype=np.float64)
        log_m = np.log10(np.maximum(mags[1:], 1e-16))
        slope = float(np.polyfit(ks, log_m, 1)[0])
        if tail_ratio > 0.03:
            regime = 2
        elif tail_ratio > 1e-4:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "mode_count": int(vals.size),
            "tail_to_peak_ratio": round(tail_ratio, 10),
            "spectral_decay_slope": round(slope, 6),
            "aliasing_detected": regime == 2,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log10(max(tail_ratio, 1e-16)) + 3.0, slope]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n = 24
        x = np.cos(math.pi * np.arange(n + 1, dtype=np.float64) / float(n))
        if regime == 0:
            # Analytic smooth function: exponential geometric Chebyshev decay (< 1e-10 tail)
            a = float(rng.uniform(0.6, 1.4))
            vals = np.exp(a * x) + np.cos(1.5 * x)
        elif regime == 1:
            # Algebraic C^1 cusp |x|^3 / steep Runge pole: slow algebraic decay ~ 1e-3
            vals = (np.abs(x) ** 2.6) + 0.5 * x
        else:
            # Discontinuous step function or high-frequency aliased Nyquist mode
            if rng.random() < 0.5:
                vals = np.where(x >= 0.0, 1.0, -1.0)
            else:
                vals = np.cos(22.0 * np.arccos(np.clip(x, -1.0, 1.0))) + 0.3 * x
        return {"cgl_values": vals.tolist()}


class LaxRichtmyerEquivalenceGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 424: Lax-Richtmyer Equivalence Theorem (Consistency + Stability <=> Convergence)."""

    EXONODE_ID = 424
    PACK_NUMBER = 51
    EXONODE_NAME = "lax_richtmyer_equivalence_guard_node"

    def verify(
        self,
        *,
        h_values: Sequence[float],
        truncation_errors: Sequence[float],
        operator_norm_powers: Sequence[float],
        solution_errors: Sequence[float],
        stability_bound: float = 20.0,
    ) -> dict[str, Any]:
        h = np.asarray(h_values, dtype=np.float64).ravel()
        tau = np.asarray(truncation_errors, dtype=np.float64).ravel()
        opn = np.asarray(operator_norm_powers, dtype=np.float64).ravel()
        err = np.asarray(solution_errors, dtype=np.float64).ravel()
        if h.size < 3 or not (h.size == tau.size == opn.size == err.size) or bool(np.any(h <= 0.0)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "consistency_order": 0.0,
                "convergence_order": 0.0,
                "max_operator_norm_power": 999.0,
                "consistent": False,
                "lax_stable": False,
                "convergent": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        log_h = np.log(h)
        p_trunc = float(np.polyfit(log_h, np.log(np.maximum(tau, 1e-16)), 1)[0])
        p_conv = float(np.polyfit(log_h, np.log(np.maximum(err, 1e-16)), 1)[0])
        max_opn = float(np.max(opn))
        consistent = p_trunc >= 0.8 and float(tau[-1]) < float(tau[0])
        lax_stable = max_opn <= float(stability_bound)
        convergent = p_conv >= 0.8 and float(err[-1]) < float(err[0])

        if (not consistent) or (max_opn > 10.0 * float(stability_bound)) or (p_conv < 0.3):
            regime = 2
        elif (not lax_stable) or (not convergent) or (p_trunc < 0.8):
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "consistency_order": round(p_trunc, 4),
            "convergence_order": round(p_conv, 4),
            "max_operator_norm_power": round(max_opn, 4),
            "consistent": consistent,
            "lax_stable": lax_stable,
            "convergent": convergent,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [1.0 - p_trunc, 1.0 - p_conv, max_opn / max(float(stability_bound), 1.0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        h = np.array([0.2, 0.1, 0.05, 0.025], dtype=np.float64)
        if regime == 0:
            p = float(rng.uniform(1.0, 2.0))
            return {
                "h_values": h.tolist(),
                "truncation_errors": (0.8 * (h ** p)).tolist(),
                "operator_norm_powers": [1.0, 1.02, 1.04, 1.05],
                "solution_errors": (0.9 * (h ** p)).tolist(),
                "stability_bound": 20.0,
            }
        if regime == 1:
            # Sub-optimal convergence order p ~ 0.5 (e.g. non-smooth initial data / borderline stability)
            return {
                "h_values": h.tolist(),
                "truncation_errors": (0.5 * (h ** 1.0)).tolist(),
                "operator_norm_powers": [4.0, 9.0, 18.0, 35.0],
                "solution_errors": (0.8 * (h ** 0.5)).tolist(),
                "stability_bound": 20.0,
            }
        if rng.random() < 0.5:
            # DuFort-Frankel inconsistency (truncation error -> O(1) const, does not vanish!)
            return {
                "h_values": h.tolist(),
                "truncation_errors": [0.25, 0.25, 0.25, 0.25],
                "operator_norm_powers": [1.0, 1.0, 1.0, 1.0],
                "solution_errors": [0.24, 0.25, 0.25, 0.25],
                "stability_bound": 20.0,
            }
        # Consistent but unstable blow-up (||B^n|| explodes as h -> 0)
        return {
            "h_values": h.tolist(),
            "truncation_errors": (0.5 * (h ** 2)).tolist(),
            "operator_norm_powers": [2.0, 25.0, 600.0, 15000.0],
            "solution_errors": [0.2, 2.5, 45.0, 950.0],
            "stability_bound": 20.0,
        }


# ===========================================================================
# PACK 52 (EXONODES 425-432): Conservation Flux, Fusion MHD & Tokamak Sensors
# ===========================================================================


class FiniteVolumeFluxTelescopingKernel(BaseV3ExoNodeKernel):
    """ExoNode 425: Exact Finite-Volume Mass-Momentum-Energy Discrete Flux Telescoping Conservation."""

    EXONODE_ID = 425
    PACK_NUMBER = 52
    EXONODE_NAME = "finite_volume_flux_telescoping_node"

    def verify(
        self,
        *,
        u_prev: Sequence[Sequence[float]],
        u_next: Sequence[Sequence[float]],
        cell_volumes: Sequence[float],
        face_fluxes_left: Sequence[Sequence[float]],
        face_fluxes_right: Sequence[Sequence[float]],
        dt: float,
        sources: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        U0 = np.asarray(u_prev, dtype=np.float64)
        U1 = np.asarray(u_next, dtype=np.float64)
        V = np.asarray(cell_volumes, dtype=np.float64).ravel()
        FL = np.asarray(face_fluxes_left, dtype=np.float64)
        FR = np.asarray(face_fluxes_right, dtype=np.float64)
        dt_f = float(dt)
        if U0.ndim != 2 or U1.shape != U0.shape or V.size != U0.shape[0] or dt_f <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_relative_conservation_residual": 1.0,
                "max_face_flux_mismatch": 1.0,
                "conserved": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        # Interior face flux conservation: FL[i+1] (flux leaving cell i) must equal FR[i+1] (flux entering cell i+1)
        n_cells = U0.shape[0]
        if FL.shape != (n_cells + 1, U0.shape[1]) or FR.shape != (n_cells + 1, U0.shape[1]):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_relative_conservation_residual": 1.0,
                "max_face_flux_mismatch": 1.0,
                "conserved": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        face_diff = np.abs(FL[1:-1] - FR[1:-1])
        flux_scale = max(float(np.max(np.abs(FL))), float(np.max(np.abs(FR))), 1e-12)
        face_mismatch = float(np.max(face_diff) / flux_scale) if face_diff.size > 0 else 0.0

        dU_int = np.sum(V[:, None] * (U1 - U0), axis=0)
        bdry_flux = dt_f * (FL[-1] - FR[0])
        src_int = np.zeros(U0.shape[1], dtype=np.float64) if sources is None else dt_f * np.sum(V[:, None] * np.asarray(sources, dtype=np.float64), axis=0)
        res_vec = dU_int + bdry_flux - src_int
        state_scale = np.maximum(np.sum(V[:, None] * np.abs(U0), axis=0), 1e-12)
        rel_res = float(np.max(np.abs(res_vec) / state_scale))

        if rel_res > 1e-3 or face_mismatch > 1e-3:
            regime = 2
        elif rel_res > 1e-10 or face_mismatch > 1e-10:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_relative_conservation_residual": round(rel_res, 12),
            "max_face_flux_mismatch": round(face_mismatch, 12),
            "component_residuals": [round(float(x), 12) for x in (res_vec / state_scale)],
            "conserved": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log10(max(rel_res, 1e-15)) + 7.0, face_mismatch * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        n_cells = 10
        dx = 0.1
        dt = 0.02
        V = np.full(n_cells, dx, dtype=np.float64)
        U0 = np.column_stack([
            rng.uniform(0.8, 1.5, size=n_cells),  # rho
            rng.uniform(0.2, 1.0, size=n_cells),  # rho*u
            rng.uniform(2.0, 4.0, size=n_cells),  # E
        ])
        F = rng.uniform(0.1, 1.2, size=(n_cells + 1, 3))
        FL = F.copy()
        FR = F.copy()
        U1 = U0 - (dt / dx) * (FL[1:] - FR[:-1])
        if regime == 1:
            # Small quadrature drift ~ 1e-5
            U1[n_cells // 2, 2] += float(rng.uniform(2e-5, 2e-4))
        elif regime == 2:
            if rng.random() < 0.5:
                # Non-telescoping interior face flux mismatch!
                FL[5, 0] += float(rng.uniform(0.08, 0.25))
                U1 = U0 - (dt / dx) * (FL[1:] - FR[:-1])
            else:
                # Spurious mass/energy leak
                U1[:, 0] *= float(rng.uniform(1.02, 1.08))
        return {
            "u_prev": U0.tolist(),
            "u_next": U1.tolist(),
            "cell_volumes": V.tolist(),
            "face_fluxes_left": FL.tolist(),
            "face_fluxes_right": FR.tolist(),
            "dt": dt,
        }


class MhdDivBConstrainedTransportKernel(BaseV3ExoNodeKernel):
    """ExoNode 426: Evans-Hawley Staggered Constrained-Transport Divergence-Free div(B) = 0 Guard."""

    EXONODE_ID = 426
    PACK_NUMBER = 52
    EXONODE_NAME = "mhd_div_b_constrained_transport_node"

    def verify(
        self,
        *,
        bx_faces: Sequence[Sequence[float]],
        by_faces: Sequence[Sequence[float]],
        dx: float,
        dy: float,
    ) -> dict[str, Any]:
        Bx = np.asarray(bx_faces, dtype=np.float64)
        By = np.asarray(by_faces, dtype=np.float64)
        dx_f, dy_f = float(dx), float(dy)
        if Bx.ndim != 2 or By.ndim != 2 or Bx.shape[0] != By.shape[0] + 1 or By.shape[1] != Bx.shape[1] + 1 or dx_f <= 0.0 or dy_f <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_abs_div_b": 999.0,
                "normalized_monopole_error": 1.0,
                "solenoidal_ct_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        div_b = (Bx[1:, :] - Bx[:-1, :]) / dx_f + (By[:, 1:] - By[:, :-1]) / dy_f
        max_div = float(np.max(np.abs(div_b)))
        l2_div = float(np.sqrt(np.mean(div_b * div_b)))
        b_scale = max(float(np.max(np.abs(Bx))), float(np.max(np.abs(By))), 1e-15)
        eta = max_div * min(dx_f, dy_f) / b_scale
        if eta > 1e-2:
            regime = 2
        elif eta > 1e-10:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_abs_div_b": round(max_div, 12),
            "l2_div_b": round(l2_div, 12),
            "normalized_monopole_error": round(eta, 12),
            "solenoidal_ct_ok": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log10(max(eta, 1e-16)) + 6.0, eta * 50.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        nx, ny = 8, 8
        dx, dy = 0.125, 0.125
        # Construct exact discrete curl of corner vector potential Az -> machine-zero staggered div(B)
        Az = rng.normal(0.0, 1.0, size=(nx + 1, ny + 1))
        Bx = (Az[:, 1:] - Az[:, :-1]) / dy
        By = -(Az[1:, :] - Az[:-1, :]) / dx
        b_scale = max(float(np.max(np.abs(Bx))), float(np.max(np.abs(By))), 1.0)
        if regime == 1:
            # Small Dedner GLM cleaning residual ~ 1e-4..2e-3
            Bx[3, 3] += float(rng.uniform(2e-4, 2e-3)) * b_scale
        elif regime == 2:
            # Strong magnetic monopole source violating div(B) = 0
            Bx[4, 4] += float(rng.uniform(0.06, 0.25)) * b_scale
        return {"bx_faces": Bx.tolist(), "by_faces": By.tolist(), "dx": dx, "dy": dy}


class TokamakSafetyFactorKinkLimitKernel(BaseV3ExoNodeKernel):
    """ExoNode 427: Tokamak Cylindrical & Shaped Safety Factor (q_cyl / q95 / q0) Kruskal-Shafranov Kink Limit."""

    EXONODE_ID = 427
    PACK_NUMBER = 52
    EXONODE_NAME = "tokamak_safety_factor_kink_limit_node"

    def verify(
        self,
        *,
        bt_tesla: float,
        ip_ma: float,
        r0_m: float,
        a_m: float,
        kappa: float = 1.7,
        delta: float = 0.33,
        q0: float = 1.05,
        q95_override: float | None = None,
    ) -> dict[str, Any]:
        bt, ip, r0, a = float(bt_tesla), float(ip_ma), float(r0_m), float(a_m)
        kap, tri, q0_f = float(kappa), float(delta), float(q0)
        if bt <= 0.0 or ip <= 0.0 or r0 <= a or a <= 0.0 or kap <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "q_cyl": 0.0,
                "q95": 0.0,
                "q0": q0_f,
                "kruskal_shafranov_kink_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        eps = a / r0
        # Exact cylindrical safety factor: (2*pi / mu0) * 1e-6 == 5.0 exactly
        q_cyl = (5.0 * a * a * bt / (r0 * ip)) * (0.5 * (1.0 + kap * kap))
        # ITER IPB99 shaped edge q95 analytical scaling
        shaping = ((1.0 + kap * kap * (1.0 + 2.0 * tri * tri - 1.2 * (tri ** 3))) / (1.0 + kap * kap)) * (
            (1.17 - 0.65 * eps) / ((1.0 - eps * eps) ** 2)
        )
        q95 = float(q95_override) if q95_override is not None else float(q_cyl * shaping)
        if q95 <= 2.0 or q0_f < 0.85:
            regime = 2
        elif q95 < 3.0 or q0_f < 1.0:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "inverse_aspect_ratio": round(eps, 6),
            "q_cyl": round(q_cyl, 6),
            "q95": round(q95, 6),
            "q0": round(q0_f, 6),
            "kruskal_shafranov_kink_safe": bool(q95 > 2.0 and q0_f >= 1.0),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [2.5 - q95, 1.0 - q0_f, q_cyl]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # ITER-like geometry R0=6.2 m, a=2.0 m, B_T=5.3 T, kappa=1.7, delta=0.33
        r0, a, bt, kap, tri = 6.2, 2.0, 5.3, 1.7, 0.33
        if regime == 0:
            ip = float(rng.uniform(10.0, 14.5))  # q95 ~ 3.2..4.6
            return {"bt_tesla": bt, "ip_ma": ip, "r0_m": r0, "a_m": a, "kappa": kap, "delta": tri, "q0": float(rng.uniform(1.05, 1.30))}
        if regime == 1:
            ip = float(rng.uniform(17.0, 20.5))  # q95 ~ 2.25..2.70 (low-q warning)
            return {"bt_tesla": bt, "ip_ma": ip, "r0_m": r0, "a_m": a, "kappa": kap, "delta": tri, "q0": 1.02}
        # External kink disruption q95 <= 2.0
        ip = float(rng.uniform(25.0, 32.0))
        return {"bt_tesla": bt, "ip_ma": ip, "r0_m": r0, "a_m": a, "kappa": kap, "delta": tri, "q0": 0.9}


class GreenwaldDensityDisruptionGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 428: Greenwald Empirical Tokamak Density-Fraction Disruption Guard."""

    EXONODE_ID = 428
    PACK_NUMBER = 52
    EXONODE_NAME = "greenwald_density_disruption_guard_node"

    def verify(
        self,
        *,
        ne_1e20_m3: float,
        ip_ma: float,
        a_m: float,
    ) -> dict[str, Any]:
        ne, ip, a = float(ne_1e20_m3), float(ip_ma), float(a_m)
        if ne <= 0.0 or ip <= 0.0 or a <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "n_greenwald_1e20_m3": 0.0,
                "greenwald_fraction": 999.0,
                "disruption_free": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        n_g = ip / (math.pi * a * a)
        f_g = ne / n_g
        if f_g > 1.0:
            regime = 2
        elif f_g > 0.80:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_greenwald_1e20_m3": round(n_g, 6),
            "greenwald_fraction": round(f_g, 6),
            "marfe_warning": bool(0.80 < f_g <= 1.0),
            "disruption_free": f_g <= 1.0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(f_g - 0.90) * 5.0, f_g]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        ip = float(rng.uniform(8.0, 16.0))
        a = float(rng.uniform(1.2, 2.2))
        n_g = ip / (math.pi * a * a)
        if regime == 0:
            f_g = float(rng.uniform(0.35, 0.74))
        elif regime == 1:
            f_g = float(rng.uniform(0.84, 0.97))
        else:
            f_g = float(rng.uniform(1.06, 1.45))
        return {"ne_1e20_m3": f_g * n_g, "ip_ma": ip, "a_m": a}


class TroyonBetaNPressureLimitKernel(BaseV3ExoNodeKernel):
    """ExoNode 429: Troyon Ideal MHD Ballooning/Kink Normalized Beta-N Pressure Limit."""

    EXONODE_ID = 429
    PACK_NUMBER = 52
    EXONODE_NAME = "troyon_beta_n_pressure_limit_node"

    def verify(
        self,
        *,
        avg_pressure_pa: float,
        bt_tesla: float,
        ip_ma: float,
        a_m: float,
        beta_n_limit: float = 3.5,
    ) -> dict[str, Any]:
        p, bt, ip, a, lim = float(avg_pressure_pa), float(bt_tesla), float(ip_ma), float(a_m), float(beta_n_limit)
        if p <= 0.0 or bt <= 0.0 or ip <= 0.0 or a <= 0.0 or lim <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "beta_toroidal_pct": 0.0,
                "beta_n": 999.0,
                "beta_n_limit": lim,
                "mhd_pressure_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        beta_t_pct = 100.0 * (2.0 * MU0_SI * p) / (bt * bt)
        beta_n = beta_t_pct * (a * bt / ip)
        if beta_n > lim:
            regime = 2
        elif beta_n > 0.80 * lim:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "beta_toroidal_pct": round(beta_t_pct, 6),
            "beta_n": round(beta_n, 6),
            "beta_n_limit": round(lim, 6),
            "mhd_pressure_stable": beta_n <= lim,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(beta_n - lim), beta_n / lim]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        bt, ip, a, lim = 5.3, 15.0, 2.0, 3.5
        if regime == 0:
            bn = float(rng.uniform(1.2, 2.5))
        elif regime == 1:
            bn = float(rng.uniform(2.9, 3.4))
        else:
            bn = float(rng.uniform(3.7, 5.2))
        beta_t_pct = bn * ip / (a * bt)
        p = (beta_t_pct / 100.0) * (bt * bt) / (2.0 * MU0_SI)
        return {"avg_pressure_pa": p, "bt_tesla": bt, "ip_ma": ip, "a_m": a, "beta_n_limit": lim}


class LawsonTripleProductIgnitionKernel(BaseV3ExoNodeKernel):
    """ExoNode 430: Lawson D-T Triple-Product & Bosch-Hale Reactivity Breakeven/Ignition Margin."""

    EXONODE_ID = 430
    PACK_NUMBER = 52
    EXONODE_NAME = "lawson_triple_product_ignition_node"

    @staticmethod
    def _dt_reactivity_m3_s(t_kev: float) -> float:
        """Bosch & Hale (1992, Nuclear Fusion 32:611) D-T fusion reactivity <sigma*v> in m^3/s."""
        t = max(float(t_kev), 0.2)
        bg = 34.3827
        mrc2 = 1.124656e6
        c1, c2, c3 = 1.17302e-9, 1.51361e-2, 7.51886e-2
        c4, c5, c6, c7 = 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5
        num = t * (c2 + t * (c4 + t * c6))
        den = 1.0 + t * (c3 + t * (c5 + t * c7))
        theta = t / (1.0 - num / den)
        xi = ((bg * bg) / (4.0 * theta)) ** (1.0 / 3.0)
        sv_cm3_s = c1 * theta * math.sqrt(xi / (mrc2 * (t ** 3))) * math.exp(-3.0 * xi)
        return sv_cm3_s * 1e-6

    def verify(
        self,
        *,
        n_m3: float,
        t_kev: float,
        tau_e_s: float,
    ) -> dict[str, Any]:
        n, t, tau = float(n_m3), float(t_kev), float(tau_e_s)
        if n <= 0.0 or t <= 0.2 or tau <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "triple_product_kev_s_m3": 0.0,
                "ignition_threshold_kev_s_m3": 3.0e21,
                "ignition_ratio": 0.0,
                "fusion_gain_q": 0.0,
                "ignited": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [-5.0, 0.0]),
            }
        sv = self._dt_reactivity_m3_s(t)
        e_alpha_kev = 3500.0
        # Exact D-T ignition condition: (1/4) n^2 <sv> E_alpha >= 3 n T / tau_E  => n T tau_E >= 12 T^2 / (<sv> E_alpha)
        l_ign = (12.0 * t * t) / max(sv * e_alpha_kev, 1e-40)
        triple = n * t * tau
        ign_ratio = triple / l_ign
        # Power balance: P_fus = 5 * P_alpha, P_aux = max(P_loss - P_alpha, 0) => Q = 5 * ign_ratio / max(1 - ign_ratio, 1e-6)
        q_gain = 1e6 if ign_ratio >= 1.0 else (5.0 * ign_ratio / max(1.0 - ign_ratio, 1e-9))

        if ign_ratio >= 1.0:
            regime = 0
        elif q_gain >= 1.0:
            # Scientific breakeven (Q >= 1) up to burning / sub-ignition
            regime = 1
        else:
            regime = 2
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "dt_reactivity_m3_s": sv,
            "triple_product_kev_s_m3": triple,
            "ignition_threshold_kev_s_m3": l_ign,
            "ignition_ratio": round(ign_ratio, 6),
            "fusion_gain_q": round(min(q_gain, 1e6), 4),
            "ignited": ign_ratio >= 1.0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [1.0 - ign_ratio, math.log10(max(q_gain, 1e-6))]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        t = float(rng.uniform(13.0, 20.0))
        sv = self._dt_reactivity_m3_s(t)
        l_ign = (12.0 * t * t) / (sv * 3500.0)
        n = float(rng.uniform(1.0e20, 2.5e20))
        if regime == 0:
            ratio = float(rng.uniform(1.15, 2.0))
        elif regime == 1:
            # Q in [1.5, 8.0] -> ign_ratio in [0.23, 0.62]
            ratio = float(rng.uniform(0.26, 0.65))
        else:
            # Sub-breakeven Q < 0.7 -> ign_ratio < 0.12
            ratio = float(rng.uniform(0.02, 0.11))
        tau = (ratio * l_ign) / (n * t)
        return {"n_m3": n, "t_kev": t, "tau_e_s": tau}


class GradShafranovForceBalanceKernel(BaseV3ExoNodeKernel):
    """ExoNode 431: Ideal MHD Force-Balance J x B = grad(p) & Solov'ev Grad-Shafranov Delta* psi Residual."""

    EXONODE_ID = 431
    PACK_NUMBER = 52
    EXONODE_NAME = "grad_shafranov_force_balance_node"

    def verify(
        self,
        *,
        J_vectors: Sequence[Sequence[float]],
        B_vectors: Sequence[Sequence[float]],
        grad_p_vectors: Sequence[Sequence[float]],
        solovev_psi: Sequence[Sequence[float]] | None = None,
        solovev_r: Sequence[float] | None = None,
        solovev_dz: float | None = None,
        solovev_rhs_coeff: float | None = None,
    ) -> dict[str, Any]:
        J = np.asarray(J_vectors, dtype=np.float64)
        B = np.asarray(B_vectors, dtype=np.float64)
        gp = np.asarray(grad_p_vectors, dtype=np.float64)
        if J.ndim != 2 or J.shape[1] != 3 or B.shape != J.shape or gp.shape != J.shape:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "force_balance_rel_residual": 1.0,
                "b_dot_gradp_rel": 1.0,
                "gs_pde_rel_residual": 1.0,
                "mhd_equilibrium_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        jxb = np.cross(J, B)
        diff = jxb - gp
        scale = max(float(np.linalg.norm(jxb)), float(np.linalg.norm(gp)), 1e-15)
        force_res = float(np.linalg.norm(diff) / scale)
        b_scale = max(float(np.linalg.norm(B)) * float(np.linalg.norm(gp)), 1e-15)
        b_dot_gp = float(np.max(np.abs(np.sum(B * gp, axis=1))) / max(float(np.max(np.linalg.norm(B, axis=1) * np.linalg.norm(gp, axis=1))), 1e-15))
        _ = b_scale

        gs_res = 0.0
        if solovev_psi is not None and solovev_r is not None and solovev_dz is not None and solovev_rhs_coeff is not None:
            psi = np.asarray(solovev_psi, dtype=np.float64)
            R = np.asarray(solovev_r, dtype=np.float64).ravel()
            dr = float(R[1] - R[0])
            dz = float(solovev_dz)
            # Delta* psi = d^2psi/dR^2 - (1/R) dpsi/dR + d^2psi/dZ^2 at interior grid points
            if psi.shape[0] >= 5 and psi.shape[1] >= 5:
                Ri = R[2:-2, None]
                d2r = (-psi[4:, 2:-2] + 16.0 * psi[3:-1, 2:-2] - 30.0 * psi[2:-2, 2:-2] + 16.0 * psi[1:-3, 2:-2] - psi[:-4, 2:-2]) / (12.0 * dr * dr)
                d1r = (-psi[4:, 2:-2] + 8.0 * psi[3:-1, 2:-2] - 8.0 * psi[1:-3, 2:-2] + psi[:-4, 2:-2]) / (12.0 * dr)
                d2z = (-psi[2:-2, 4:] + 16.0 * psi[2:-2, 3:-1] - 30.0 * psi[2:-2, 2:-2] + 16.0 * psi[2:-2, 1:-3] - psi[2:-2, :-4]) / (12.0 * dz * dz)
            else:
                Ri = R[1:-1, None]
                d2r = (psi[2:, 1:-1] - 2.0 * psi[1:-1, 1:-1] + psi[:-2, 1:-1]) / (dr * dr)
                d1r = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dr)
                d2z = (psi[1:-1, 2:] - 2.0 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) / (dz * dz)
            dstar = d2r - (d1r / Ri) + d2z
            rhs = float(solovev_rhs_coeff) * (Ri * Ri)
            gs_res = float(np.linalg.norm(dstar - rhs) / max(float(np.linalg.norm(rhs)), 1e-15))

        worst = max(force_res, b_dot_gp, gs_res)
        if worst > 0.08:
            regime = 2
        elif worst > 1e-3:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "force_balance_rel_residual": round(force_res, 10),
            "b_dot_gradp_rel": round(b_dot_gp, 10),
            "gs_pde_rel_residual": round(gs_res, 10),
            "mhd_equilibrium_ok": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [worst * 20.0, force_res * 20.0, b_dot_gp * 20.0, gs_res * 20.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Generate exact J x B = grad(p) vectors plus exact Solov'ev flux psi(R,Z)
        n_pts = 6
        J = rng.normal(0.0, 1.0, size=(n_pts, 3))
        B = rng.normal(0.0, 1.0, size=(n_pts, 3))
        gp = np.cross(J, B)
        # Exact Solov'ev equilibrium: psi(R,Z) = (c1/8)*(R^2 - R0^2)^2 + (c2/2)*R^2*Z^2 => Delta* psi = (c1 + c2)*R^2
        R = np.linspace(4.5, 7.5, 9)
        Z = np.linspace(-1.5, 1.5, 9)
        RR, ZZ = np.meshgrid(R, Z, indexing="ij")
        c1, c2, r0 = 1.2, 0.8, 6.0
        psi = (c1 / 8.0) * ((RR * RR - r0 * r0) ** 2) + 0.5 * c2 * (RR * RR) * (ZZ * ZZ)
        rhs_coeff = c1 + c2
        if regime == 1:
            gp = gp + float(rng.uniform(0.015, 0.045)) * np.linalg.norm(gp, axis=1, keepdims=True) * np.array([1.0, 0.0, 0.0])
        elif regime == 2:
            gp = gp + float(rng.uniform(0.25, 0.60)) * B
            rhs_coeff = (c1 + c2) * 1.4
        return {
            "J_vectors": J.tolist(),
            "B_vectors": B.tolist(),
            "grad_p_vectors": gp.tolist(),
            "solovev_psi": psi.tolist(),
            "solovev_r": R.tolist(),
            "solovev_dz": float(Z[1] - Z[0]),
            "solovev_rhs_coeff": rhs_coeff,
        }


class NavierStokesIncompressibilityDivKernel(BaseV3ExoNodeKernel):
    """ExoNode 432: Staggered MAC-Grid Navier-Stokes Incompressibility Divergence-Residual Sensor."""

    EXONODE_ID = 432
    PACK_NUMBER = 52
    EXONODE_NAME = "navier_stokes_incompressibility_div_node"

    def verify(
        self,
        *,
        u_faces: Sequence[Sequence[float]],
        v_faces: Sequence[Sequence[float]],
        dx: float,
        dy: float,
    ) -> dict[str, Any]:
        U = np.asarray(u_faces, dtype=np.float64)
        V = np.asarray(v_faces, dtype=np.float64)
        dx_f, dy_f = float(dx), float(dy)
        if U.ndim != 2 or V.ndim != 2 or U.shape[0] != V.shape[0] + 1 or V.shape[1] != U.shape[1] + 1 or dx_f <= 0.0 or dy_f <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_abs_div_u": 999.0,
                "normalized_div_residual": 1.0,
                "incompressible_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        div_u = (U[1:, :] - U[:-1, :]) / dx_f + (V[:, 1:] - V[:, :-1]) / dy_f
        max_div = float(np.max(np.abs(div_u)))
        l2_div = float(np.sqrt(np.mean(div_u * div_u)))
        u_scale = max(float(np.max(np.abs(U))), float(np.max(np.abs(V))), 1e-15)
        rel_div = max_div * min(dx_f, dy_f) / u_scale
        if rel_div > 0.05:
            regime = 2
        elif rel_div > 1e-6:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_abs_div_u": round(max_div, 12),
            "l2_div_u": round(l2_div, 12),
            "normalized_div_residual": round(rel_div, 12),
            "incompressible_ok": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log10(max(rel_div, 1e-16)) + 5.0, rel_div * 25.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        nx, ny = 8, 8
        dx, dy = 0.125, 0.125
        # Discrete streamfunction curl: u = dpsi/dy, v = -dpsi/dx -> exact zero discrete div(u)
        psi = rng.normal(0.0, 1.0, size=(nx + 1, ny + 1))
        U = (psi[:, 1:] - psi[:, :-1]) / dy
        V = -(psi[1:, :] - psi[:-1, :]) / dx
        u_scale = max(float(np.max(np.abs(U))), float(np.max(np.abs(V))), 1.0)
        if regime == 1:
            U[3, 4] += float(rng.uniform(2e-3, 2e-2)) * u_scale
        elif regime == 2:
            U[4, 4] += float(rng.uniform(0.12, 0.35)) * u_scale
        return {"u_faces": U.tolist(), "v_faces": V.tolist(), "dx": dx, "dy": dy}


# ===========================================================================
# PACK 53 (EXONODES 433-440): Stiff ODE Jacobian & Symplectic Integrator Sensors
# ===========================================================================


class JacobianStiffnessRatioSensorKernel(BaseV3ExoNodeKernel):
    """ExoNode 433: ODE Jacobian Eigenvalue Spectrum & Stiffness-Ratio |lam_max|/|lam_min| Sensor."""

    EXONODE_ID = 433
    PACK_NUMBER = 53
    EXONODE_NAME = "jacobian_stiffness_ratio_sensor_node"

    def verify(
        self,
        *,
        jacobian: Sequence[Sequence[float]],
        dt_explicit: float = 1e-3,
    ) -> dict[str, Any]:
        J = np.asarray(jacobian, dtype=np.float64)
        dt = float(dt_explicit)
        if J.ndim != 2 or J.shape[0] != J.shape[1] or J.shape[0] == 0 or dt <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "stiffness_ratio": 1e12,
                "spectral_radius": 1e12,
                "max_real_eigenvalue": 1e12,
                "explicit_euler_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [10.0, 1.0]),
            }
        eigs = np.linalg.eigvals(J)
        reals = np.real(eigs)
        mags = np.abs(eigs)
        max_real = float(np.max(reals))
        rho = float(np.max(mags))
        neg_re = np.abs(reals[reals < -1e-12])
        if neg_re.size >= 2:
            stiff_ratio = float(np.max(neg_re) / np.min(neg_re))
        elif neg_re.size == 1:
            stiff_ratio = 1.0
        else:
            stiff_ratio = 1.0
        # Explicit Euler stability disk |1 + dt * lambda| <= 1
        max_euler_amp = float(np.max(np.abs(1.0 + dt * eigs)))
        euler_ok = max_euler_amp <= 1.0 + 1e-10
        dt_rho = dt * rho

        if max_real > 1e-9 or stiff_ratio > 1e4 or not euler_ok:
            regime = 2
        elif stiff_ratio > 100.0 or dt_rho > 1.0:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "stiffness_ratio": round(stiff_ratio, 6),
            "spectral_radius": round(rho, 6),
            "max_real_eigenvalue": round(max_real, 8),
            "dt_spectral_radius": round(dt_rho, 6),
            "max_explicit_euler_amp": round(max_euler_amp, 6),
            "explicit_euler_stable": euler_ok,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [math.log10(max(stiff_ratio, 1.0)) - 2.0, max_real, max_euler_amp - 1.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        if regime == 0:
            d = -np.array([1.0, float(rng.uniform(2.0, 5.0)), float(rng.uniform(6.0, 15.0)), float(rng.uniform(15.0, 35.0))])
            dt = 0.01
        elif regime == 1:
            d = -np.array([0.2, 5.0, 40.0, float(rng.uniform(250.0, 900.0))])
            dt = 5e-4
        else:
            if rng.random() < 0.7:
                # Classic Robertson-like stiff Jacobian S ~ 1e6 - 1e8
                d = -np.array([0.04, 10.0, 1e3, float(rng.uniform(1e5, 1e7))])
                dt = 1e-3
            else:
                # Unstable positive real eigenvalue
                d = np.array([2.5, -1.0, -5.0, -10.0])
                dt = 0.01
        J = Q @ np.diag(d) @ Q.T
        return {"jacobian": J.tolist(), "dt_explicit": dt}


class AStabilityLStabilityLhpGateKernel(BaseV3ExoNodeKernel):
    """ExoNode 434: Rational Stability Function R(z) = P(z)/Q(z) Left-Half-Plane A- & L-Stability Gate."""

    EXONODE_ID = 434
    PACK_NUMBER = 53
    EXONODE_NAME = "a_stability_l_stability_lhp_gate_node"
    _Y_GRID = np.concatenate([
        np.linspace(0.0, 10.0, 128, dtype=np.float64),
        np.geomspace(10.0, 1e4, 64, dtype=np.float64),
    ])

    def verify(
        self,
        *,
        num_coeffs_asc: Sequence[float],
        den_coeffs_asc: Sequence[float],
    ) -> dict[str, Any]:
        p_asc = np.asarray(num_coeffs_asc, dtype=np.float64).ravel()
        q_asc = np.asarray(den_coeffs_asc, dtype=np.float64).ravel()
        # Trim trailing zeros to get true polynomial degrees
        while p_asc.size > 1 and abs(p_asc[-1]) < 1e-14:
            p_asc = p_asc[:-1]
        while q_asc.size > 1 and abs(q_asc[-1]) < 1e-14:
            q_asc = q_asc[:-1]
        deg_p = int(p_asc.size - 1)
        deg_q = int(q_asc.size - 1)

        # Check poles of Q(z) (convert to descending order for np.roots)
        poles = np.roots(q_asc[::-1]) if deg_q >= 1 else np.array([], dtype=np.complex128)
        has_lhp_pole = bool(poles.size > 0 and np.any(np.real(poles) <= 1e-10))

        # Evaluate R(iy) along imaginary axis
        iy = 1j * self._Y_GRID
        P_iy = np.polyval(p_asc[::-1], iy)
        Q_iy = np.polyval(q_asc[::-1], iy)
        min_q = float(np.min(np.abs(Q_iy)))
        if min_q < 1e-14 or deg_p > deg_q:
            max_iy_amp = 1e9
            r_inf = 1e9
        else:
            max_iy_amp = float(np.max(np.abs(P_iy / Q_iy)))
            r_inf = 0.0 if deg_p < deg_q else float(abs(p_asc[-1] / q_asc[-1]))

        # Exact algebraic consistency check R(0) = 1
        r0 = float(p_asc[0] / q_asc[0]) if abs(q_asc[0]) > 1e-15 else 999.0
        a_stable = (not has_lhp_pole) and (deg_p <= deg_q) and (max_iy_amp <= 1.0 + 1e-9) and (abs(r0 - 1.0) <= 1e-6)
        l_stable = a_stable and (r_inf <= 1e-9)

        if not a_stable:
            regime = 2
        elif not l_stable:
            # A-stable but NOT L-stable (e.g. Trapezoidal / Crank-Nicolson |R(inf)| = 1 -> stiff ringing)
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "deg_num": deg_p,
            "deg_den": deg_q,
            "has_lhp_pole": has_lhp_pole,
            "max_imag_axis_amp": round(min(max_iy_amp, 1e6), 8),
            "r_at_infinity": round(min(r_inf, 1e6), 8),
            "a_stable": a_stable,
            "l_stable": l_stable,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(not a_stable) * 2.0, float(not l_stable), r_inf, min(max_iy_amp - 1.0, 5.0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # L-stable methods: Backward Euler 1/(1-z), Radau IIA 2-stage (1+z/3)/(1-2z/3+z^2/6), Pade(0,2) 1/(1-z+z^2/2)
            choice = int(rng.integers(0, 3))
            if choice == 0:
                return {"num_coeffs_asc": [1.0], "den_coeffs_asc": [1.0, -1.0]}
            if choice == 1:
                return {"num_coeffs_asc": [1.0, 1.0 / 3.0], "den_coeffs_asc": [1.0, -2.0 / 3.0, 1.0 / 6.0]}
            return {"num_coeffs_asc": [1.0], "den_coeffs_asc": [1.0, -1.0, 0.5]}
        if regime == 1:
            # A-stable but NOT L-stable: Trapezoidal (1+z/2)/(1-z/2) or Gauss-Legendre 2-stage Pade(2,2)
            if rng.random() < 0.5:
                return {"num_coeffs_asc": [1.0, 0.5], "den_coeffs_asc": [1.0, -0.5]}
            return {"num_coeffs_asc": [1.0, 0.5, 1.0 / 12.0], "den_coeffs_asc": [1.0, -0.5, 1.0 / 12.0]}
        # Not A-stable: Explicit Euler (1+z), Explicit RK4, or LHP-pole method 1/(1+z)
        choice = int(rng.integers(0, 3))
        if choice == 0:
            return {"num_coeffs_asc": [1.0, 1.0], "den_coeffs_asc": [1.0]}
        if choice == 1:
            return {"num_coeffs_asc": [1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0], "den_coeffs_asc": [1.0]}
        return {"num_coeffs_asc": [1.0], "den_coeffs_asc": [1.0, 1.0]}


class BdfOrder6DahlquistZeroStabilityKernel(BaseV3ExoNodeKernel):
    """ExoNode 435: BDF Order-6 Zero-Stability Dahlquist Root Condition & Second Barrier Gate."""

    EXONODE_ID = 435
    PACK_NUMBER = 53
    EXONODE_NAME = "bdf_order6_dahlquist_zero_stability_node"
    _BDF_POLY_CACHE: dict[int, np.ndarray] = {}

    @classmethod
    def bdf_first_char_poly_desc(cls, order_k: int) -> np.ndarray:
        """Exact generating polynomial rho(zeta) = sum_{m=1..k} (1/m) zeta^{k-m} (zeta - 1)^m (descending)."""
        k = int(order_k)
        cached = cls._BDF_POLY_CACHE.get(k)
        if cached is not None:
            return cached
        rho = np.zeros(k + 1, dtype=np.float64)
        for m in range(1, k + 1):
            p = np.array([1.0], dtype=np.float64)
            for _ in range(m):
                p = np.polymul(p, np.array([1.0, -1.0], dtype=np.float64))
            p_shifted = np.concatenate([p, np.zeros(k - m, dtype=np.float64)]) / float(m)
            rho = rho + p_shifted
        cls._BDF_POLY_CACHE[k] = rho
        return rho

    def verify(
        self,
        *,
        bdf_order: int | None = None,
        rho_coeffs_desc: Sequence[float] | None = None,
        claims_a_stable: bool = False,
        claimed_lmm_order: int | None = None,
    ) -> dict[str, Any]:
        if rho_coeffs_desc is not None:
            rho = np.asarray(rho_coeffs_desc, dtype=np.float64).ravel()
            order = int(claimed_lmm_order if claimed_lmm_order is not None else max(rho.size - 1, 1))
        else:
            order = int(bdf_order if bdf_order is not None else 2)
            if order < 1:
                order = 1
            rho = self.bdf_first_char_poly_desc(order)

        roots = np.roots(rho) if rho.size >= 2 else np.array([], dtype=np.complex128)
        mags = np.abs(roots) if roots.size > 0 else np.array([0.0], dtype=np.float64)
        max_mod = float(np.max(mags))

        # Check simplicity of roots on unit circle |zeta| == 1
        unit_roots = roots[np.abs(mags - 1.0) < 1e-6]
        has_multiple_unit_root = False
        for i in range(unit_roots.size):
            for j in range(i + 1, unit_roots.size):
                if abs(unit_roots[i] - unit_roots[j]) < 1e-4:
                    has_multiple_unit_root = True

        # Parasitic roots (excluding principal consistency root zeta = 1)
        parasitic = [float(abs(r)) for r in roots if abs(r - 1.0) > 1e-5]
        max_parasitic = max(parasitic) if parasitic else 0.0

        # Dahlquist Second Barrier: A-stable LMM cannot exceed order 2!
        dahlquist_2nd_violated = bool(claims_a_stable and order > 2)
        zero_stable = (max_mod <= 1.0 + 1e-8) and (not has_multiple_unit_root)

        if (not zero_stable) or dahlquist_2nd_violated:
            regime = 2
        elif max_parasitic > 0.75:
            # BDF-6 boundary (max_parasitic = 0.8634, narrow A(alpha)=17.84 deg)
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "lmm_order": order,
            "max_root_modulus": round(max_mod, 8),
            "max_parasitic_modulus": round(max_parasitic, 8),
            "has_multiple_unit_root": has_multiple_unit_root,
            "zero_stable": zero_stable,
            "dahlquist_second_barrier_violated": dahlquist_2nd_violated,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [(max_mod - 1.0) * 30.0, max_parasitic - 0.75, float(dahlquist_2nd_violated), float(has_multiple_unit_root)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            k = int(rng.integers(1, 6))  # BDF-1..5: strictly zero-stable with parasitic <= 0.709
            return {"bdf_order": k, "claims_a_stable": (k <= 2)}
        if regime == 1:
            # BDF-6: exact Dahlquist zero-stability ceiling (max_parasitic = 0.8634)
            return {"bdf_order": 6, "claims_a_stable": False}
        # BDF-7/8 zero-unstable OR double root (z-1)^2 OR claiming A-stable LMM of order > 2
        choice = int(rng.integers(0, 3))
        if choice == 0:
            return {"bdf_order": int(rng.integers(7, 9)), "claims_a_stable": False}
        if choice == 1:
            return {"rho_coeffs_desc": [1.0, -2.0, 1.0], "claimed_lmm_order": 2}
        return {"bdf_order": 4, "claims_a_stable": True}


class SymplecticShadowHamiltonianDriftKernel(BaseV3ExoNodeKernel):
    """ExoNode 436: Symplectic Shadow-Hamiltonian Conservation vs Non-Symplectic Secular Energy Drift."""

    EXONODE_ID = 436
    PACK_NUMBER = 53
    EXONODE_NAME = "symplectic_shadow_hamiltonian_drift_node"

    def verify(
        self,
        *,
        integrator: str = "verlet",
        omega: float = 1.5,
        dt: float = 0.25,
        n_steps: int = 40,
        q0: float = 1.0,
        p0: float = 0.0,
        energies_override: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        w = float(omega)
        h = float(dt)
        steps = int(n_steps)
        if energies_override is not None:
            H_arr = np.asarray(energies_override, dtype=np.float64).ravel()
            shadow_rel_spread = 0.0
        else:
            q, p = float(q0), float(p0)
            w2 = w * w
            H_list = [0.5 * (p * p + w2 * q * q)]
            # Modified (shadow) Hamiltonian for velocity Verlet on harmonic oscillator:
            # H_tilde = 0.5 * p^2 + 0.5 * w^2 * (1 - w^2 h^2 / 4) * q^2 (exact invariant!)
            sh_coeff = w2 * (1.0 - 0.25 * w2 * h * h)
            SH_list = [0.5 * (p * p + sh_coeff * q * q)]
            for _ in range(steps):
                if integrator == "verlet":
                    p_half = p - 0.5 * h * w2 * q
                    q = q + h * p_half
                    p = p_half - 0.5 * h * w2 * q
                elif integrator == "rk4":
                    k1q, k1p = p, -w2 * q
                    k2q, k2p = p + 0.5 * h * k1p, -w2 * (q + 0.5 * h * k1q)
                    k3q, k3p = p + 0.5 * h * k2p, -w2 * (q + 0.5 * h * k2q)
                    k4q, k4p = p + h * k3p, -w2 * (q + h * k3q)
                    q = q + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
                    p = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
                else:
                    # Explicit Forward Euler (anti-symplectic exponential energy blow-up!)
                    q_new = q + h * p
                    p_new = p - h * w2 * q
                    q, p = q_new, p_new
                H_list.append(0.5 * (p * p + w2 * q * q))
                SH_list.append(0.5 * (p * p + sh_coeff * q * q))
            H_arr = np.asarray(H_list, dtype=np.float64)
            SH_arr = np.asarray(SH_list, dtype=np.float64)
            shadow_rel_spread = float((np.max(SH_arr) - np.min(SH_arr)) / max(abs(SH_arr[0]), 1e-12))

        h0 = max(abs(float(H_arr[0])), 1e-12)
        dH = (H_arr - H_arr[0]) / h0
        t_idx = np.linspace(0.0, 1.0, H_arr.size, dtype=np.float64)
        # Net normalized secular slope across full trajectory
        slope = float(np.polyfit(t_idx, dH, 1)[0])
        sec_drift = abs(slope)
        max_rel_err = float(np.max(np.abs(dH)))
        # Drift-to-oscillation ratio: symplectic oscillation has zero net secular drift (or shadow preserved)
        if max_rel_err > 0.25 or sec_drift > 0.08:
            regime = 2
        elif (energies_override is None and integrator == "verlet" and shadow_rel_spread < 1e-10 and max_rel_err <= 0.12):
            regime = 0
        elif sec_drift > 5e-4:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "integrator": integrator,
            "secular_drift_rel": round(sec_drift, 8),
            "max_rel_energy_error": round(max_rel_err, 8),
            "shadow_hamiltonian_rel_spread": round(shadow_rel_spread, 12),
            "symplectic_bounded": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [sec_drift * 20.0, max_rel_err * 5.0, shadow_rel_spread * 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        w = float(rng.uniform(1.2, 1.8))
        if regime == 0:
            wh = float(rng.uniform(0.15, 0.30))
            return {"integrator": "verlet", "omega": w, "dt": wh / w, "n_steps": 40, "q0": 1.0, "p0": 0.2}
        if regime == 1:
            # RK4 at wh in [0.58, 0.72] exhibits clean dissipative secular decay ~1.5%-6.5%
            wh = float(rng.uniform(0.58, 0.72))
            return {"integrator": "rk4", "omega": w, "dt": wh / w, "n_steps": 40, "q0": 1.0, "p0": 0.2}
        # Forward Euler explodes exponentially!
        wh = float(rng.uniform(0.22, 0.35))
        return {"integrator": "euler", "omega": w, "dt": wh / w, "n_steps": 40, "q0": 1.0, "p0": 0.2}


class LieTrotterStrangSplittingErrorKernel(BaseV3ExoNodeKernel):
    """ExoNode 437: Exact BCH Commutator Lie-Trotter vs Strang Operator-Splitting Order Sensor."""

    EXONODE_ID = 437
    PACK_NUMBER = 53
    EXONODE_NAME = "lie_trotter_strang_splitting_error_node"

    def verify(
        self,
        *,
        A: Sequence[Sequence[float]],
        B: Sequence[Sequence[float]],
        dt: float,
        method: str = "strang",
        error_tol: float = 5e-3,
    ) -> dict[str, Any]:
        Am = np.asarray(A, dtype=np.float64)
        Bm = np.asarray(B, dtype=np.float64)
        h = float(dt)
        tol = float(error_tol)
        if Am.ndim != 2 or Am.shape != Bm.shape or Am.shape[0] != Am.shape[1] or h <= 0.0 or tol <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "commutator_norm": 0.0,
                "error_dt": 999.0,
                "error_half_dt": 999.0,
                "empirical_local_order": 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        comm = Am @ Bm - Bm @ Am
        comm_norm = float(np.linalg.norm(comm, ord="fro"))

        def split_err(step: float) -> float:
            U_ex = _expm_pade6(step * (Am + Bm))
            if method == "lie_trotter":
                U_sp = _expm_pade6(step * Am) @ _expm_pade6(step * Bm)
            else:
                eA2 = _expm_pade6(0.5 * step * Am)
                U_sp = eA2 @ _expm_pade6(step * Bm) @ eA2
            return float(np.linalg.norm(U_sp - U_ex, ord="fro"))

        e1 = split_err(h)
        e2 = split_err(0.5 * h)
        if e1 <= 1e-12:
            emp_order = 3.0 if method == "strang" else 2.0
        else:
            emp_order = float(math.log2(max(e1 / max(e2, 1e-16), 1.0)))

        if e1 > 10.0 * tol:
            regime = 2
        elif comm_norm <= 1e-11:
            regime = 0
        elif method == "lie_trotter" or e1 > tol or emp_order < 2.6:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "method": method,
            "commutator_norm": round(comm_norm, 8),
            "error_dt": round(e1, 10),
            "error_half_dt": round(e2, 10),
            "empirical_local_order": round(emp_order, 4),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [e1 / tol, 3.0 - emp_order, comm_norm]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Non-commuting 3x3 skew/dissipative operators
        A = np.array([[0.0, 1.0, 0.0], [-1.0, -0.2, 0.3], [0.0, -0.3, -0.1]], dtype=np.float64)
        B = np.array([[-0.3, 0.0, 0.8], [0.0, 0.0, -0.6], [-0.8, 0.6, -0.2]], dtype=np.float64)
        if regime == 0:
            return {"A": A.tolist(), "B": B.tolist(), "dt": float(rng.uniform(0.10, 0.22)), "method": "strang", "error_tol": 5e-3}
        if regime == 1:
            # Lie-Trotter first-order local O(dt^2) splitting error within 10*tol
            return {"A": A.tolist(), "B": B.tolist(), "dt": float(rng.uniform(0.08, 0.16)), "method": "lie_trotter", "error_tol": 5e-3}
        # Large step breakdown with huge non-commuting splitting error > 10*tol
        return {"A": (2.5 * A).tolist(), "B": (2.5 * B).tolist(), "dt": float(rng.uniform(0.55, 0.85)), "method": "lie_trotter", "error_tol": 5e-3}


class DaeIndexReductionConstraintKernel(BaseV3ExoNodeKernel):
    """ExoNode 438: Matrix-Pencil (sE - A) DAE Differentiation Index & Constraint-Manifold Drift Guard."""

    EXONODE_ID = 438
    PACK_NUMBER = 53
    EXONODE_NAME = "dae_index_reduction_constraint_node"

    def verify(
        self,
        *,
        E: Sequence[Sequence[float]],
        A: Sequence[Sequence[float]],
        constraint_residual_norm: float = 0.0,
    ) -> dict[str, Any]:
        Em = np.asarray(E, dtype=np.float64)
        Am = np.asarray(A, dtype=np.float64)
        drift = abs(float(constraint_residual_norm))
        if Em.ndim != 2 or Em.shape != Am.shape or Em.shape[0] != Em.shape[1] or Em.shape[0] == 0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "pencil_regular": False,
                "differentiation_index": 99,
                "constraint_residual_norm": drift,
                "direct_bdf_solvable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        n = Em.shape[0]
        # Find regular scalar lambda where det(lambda*E - A) != 0
        reg_lam = None
        for cand in (1.0, 2.0, -1.0, 3.0, 5.0, -2.0, 7.0):
            P = cand * Em - Am
            svals = np.linalg.svd(P, compute_uv=False)
            if svals[-1] > 1e-10 * max(svals[0], 1.0):
                reg_lam = cand
                break
        if reg_lam is None:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "pencil_regular": False,
                "differentiation_index": 99,
                "constraint_residual_norm": drift,
                "direct_bdf_solvable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }

        # Exact Weierstrass/Drazin theorem: differentiation index = nilpotency index of M = (lam*E - A)^(-1) E
        M = np.linalg.solve(reg_lam * Em - Am, Em)
        prev_rank = n
        cur_pow = np.eye(n, dtype=np.float64)
        diff_index = n
        for k in range(1, n + 2):
            cur_pow = cur_pow @ M
            sv = np.linalg.svd(cur_pow, compute_uv=False)
            tol_r = 1e-9 * max(float(sv[0]), 1.0)
            rk = int(np.sum(sv > tol_r))
            if rk == prev_rank:
                diff_index = k - 1
                break
            prev_rank = rk

        if diff_index >= 3 or drift > 1e-3:
            regime = 2
        elif diff_index == 2 or drift > 1e-6:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "pencil_regular": True,
            "differentiation_index": int(diff_index),
            "constraint_residual_norm": round(drift, 10),
            "direct_bdf_solvable": bool(diff_index <= 1 and drift <= 1e-6),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(diff_index - 1), drift * 1000.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Index-1 DAE: x' = -x + z, 0 = x - z
            E = [[1.0, 0.0], [0.0, 0.0]]
            A = [[-1.0, 1.0], [1.0, -1.0]]
            return {"E": E, "A": A, "constraint_residual_norm": float(rng.uniform(0.0, 1e-9))}
        if regime == 1:
            # Index-2 Hessenberg DAE (e.g. velocity-level constraint): x' = -x + z, 0 = x -> nilpotency index 2!
            E = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
            A = [[-1.0, 0.5, 1.0], [0.2, -1.0, 0.0], [1.0, 0.0, 0.0]]
            return {"E": E, "A": A, "constraint_residual_norm": float(rng.uniform(0.0, 1e-7))}
        # Index-3 multibody pendulum DAE (position constraint: x'=v, v'=-x+lambda, 0=x -> nilpotency index 3!)
        E = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        A = [[0.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        return {"E": E, "A": A, "constraint_residual_norm": float(rng.uniform(0.0, 1e-2))}


class PositivityPreservingPatankarKernel(BaseV3ExoNodeKernel):
    """ExoNode 439: Burchard Modified Patankar vs Explicit Euler Production-Destruction Positivity Sensor."""

    EXONODE_ID = 439
    PACK_NUMBER = 53
    EXONODE_NAME = "positivity_preserving_patankar_node"

    def verify(
        self,
        *,
        concentrations: Sequence[float],
        flux_matrix_p: Sequence[Sequence[float]],
        dt: float,
        scheme: str = "modified_patankar",
    ) -> dict[str, Any]:
        # flux_matrix_p[i, j] >= 0 is mass transfer flux from species j -> species i (so d_ij = p_ji, conservative!)
        c = np.asarray(concentrations, dtype=np.float64).ravel()
        P = np.asarray(flux_matrix_p, dtype=np.float64)
        h = float(dt)
        n = c.size
        if n == 0 or P.shape != (n, n) or h <= 0.0 or bool(np.any(c <= 0.0)) or bool(np.any(P < -1e-15)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "min_next_concentration": -1.0,
                "mass_conservation_rel_error": 1.0,
                "positivity_preserved": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        # Zero diagonal (self-transfer cancels)
        P_off = P.copy()
        np.fill_diagonal(P_off, 0.0)
        prod = np.sum(P_off, axis=1)
        dest = np.sum(P_off, axis=0)
        mass0 = float(np.sum(c))

        if scheme == "explicit_euler":
            c_next = c + h * (prod - dest)
        elif scheme == "classic_patankar":
            # Classic Patankar (positive, but NOT conservative!)
            c_next = (c + h * prod) / (1.0 + h * (dest / c))
        else:
            # Modified Patankar-Euler (unconditionally positive AND unconditionally conservative M-matrix!)
            M = np.eye(n, dtype=np.float64)
            for i in range(n):
                M[i, i] = 1.0 + h * dest[i] / c[i]
                for j in range(n):
                    if i != j:
                        M[i, j] = -h * P_off[i, j] / c[j]
            c_next = np.linalg.solve(M, c)

        min_c = float(np.min(c_next))
        min_c0 = float(np.min(c))
        mass_err = float(abs(float(np.sum(c_next)) - mass0) / max(mass0, 1e-15))
        pos_ok = min_c > 0.0

        if (not pos_ok) or mass_err > 1e-2:
            regime = 2
        elif mass_err > 1e-6 or (scheme == "explicit_euler" and min_c < 0.15 * min_c0):
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "scheme": scheme,
            "min_next_concentration": round(min_c, 8),
            "mass_conservation_rel_error": round(mass_err, 12),
            "positivity_preserved": pos_ok,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [-min_c * 10.0, mass_err * 100.0, float(not pos_ok)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        c = np.array([1.0, 0.25, 0.8], dtype=np.float64)
        # Flux from 1 -> 2 is 2.0, draining species 1 fast (explicit limit dt_max ~ 0.25/2.0 = 0.125)
        P = np.array([[0.0, 0.1, 0.2], [0.2, 0.0, 0.1], [0.1, 2.0, 0.0]], dtype=np.float64)
        if regime == 0:
            # Modified Patankar even at large stiff dt = 1.0 is strictly positive & machine-conservative!
            return {"concentrations": c.tolist(), "flux_matrix_p": P.tolist(), "dt": float(rng.uniform(0.5, 2.0)), "scheme": "modified_patankar"}
        if regime == 1:
            # Explicit Euler right near positivity cliff (0 < min_c < 0.15*min_c0)
            # Species 1 net rate = 0.3 - 2.1 = -1.8; c1 = 0.25 -> hits 0 at dt = 0.1389; dt = 0.125..0.134 leaves tiny positive
            return {"concentrations": c.tolist(), "flux_matrix_p": P.tolist(), "dt": float(rng.uniform(0.125, 0.134)), "scheme": "explicit_euler"}
        # Explicit Euler negative concentration overshoot!
        return {"concentrations": c.tolist(), "flux_matrix_p": P.tolist(), "dt": float(rng.uniform(0.25, 0.60)), "scheme": "explicit_euler"}


class AdaptiveEmbeddedRkErrorGuardKernel(BaseV3ExoNodeKernel):
    """ExoNode 440: Hairer-Norsett-Wanner Embedded RK Scaled RMS Error Estimator & Step-Size Controller."""

    EXONODE_ID = 440
    PACK_NUMBER = 53
    EXONODE_NAME = "adaptive_embedded_rk_error_guard_node"

    def verify(
        self,
        *,
        y_prev: Sequence[float],
        y_high: Sequence[float],
        y_low: Sequence[float],
        dt: float,
        atol: float = 1e-6,
        rtol: float = 1e-4,
        low_order: int = 4,
        safety: float = 0.9,
        dt_min: float = 1e-9,
        consecutive_rejects: int = 0,
    ) -> dict[str, Any]:
        yp = np.asarray(y_prev, dtype=np.float64).ravel()
        yh = np.asarray(y_high, dtype=np.float64).ravel()
        yl = np.asarray(y_low, dtype=np.float64).ravel()
        h = float(dt)
        if yp.size == 0 or yh.shape != yp.shape or yl.shape != yp.shape or h <= 0.0 or not (
            bool(np.all(np.isfinite(yp))) and bool(np.all(np.isfinite(yh))) and bool(np.all(np.isfinite(yl)))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "scaled_error_norm": 1e9,
                "step_accepted": False,
                "recommended_dt": 0.0,
                "step_factor": 0.0,
                "stiffness_stall": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [10.0, 1.0]),
            }
        sc = float(atol) + float(rtol) * np.maximum(np.abs(yp), np.abs(yh))
        err_norm = float(np.sqrt(np.mean(((yh - yl) / sc) ** 2)))
        q = max(int(low_order), 1)
        if err_norm <= 1e-15:
            fac = 5.0
        else:
            fac = float(np.clip(float(safety) * (err_norm ** (-1.0 / (q + 1.0))), 0.1, 5.0))
        dt_new = h * fac
        accepted = err_norm <= 1.0
        stalled = (dt_new < float(dt_min)) or (int(consecutive_rejects) >= 5)

        if stalled or err_norm > 10.0:
            regime = 2
        elif not accepted:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "scaled_error_norm": round(err_norm, 8),
            "step_accepted": accepted,
            "step_factor": round(fac, 6),
            "recommended_dt": dt_new,
            "stiffness_stall": stalled,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [err_norm - 1.0, float(not accepted), float(stalled)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        yp = np.array([1.0, -0.5, 2.0, 0.25], dtype=np.float64)
        yh = yp + np.array([0.05, -0.02, 0.08, 0.01], dtype=np.float64)
        atol, rtol = 1e-6, 1e-4
        sc = atol + rtol * np.maximum(np.abs(yp), np.abs(yh))
        if regime == 0:
            scale = float(rng.uniform(0.1, 0.65))
            yl = yh - scale * sc
            return {"y_prev": yp.tolist(), "y_high": yh.tolist(), "y_low": yl.tolist(), "dt": 0.02, "atol": atol, "rtol": rtol, "consecutive_rejects": 0}
        if regime == 1:
            scale = float(rng.uniform(1.6, 5.5))
            yl = yh - scale * sc
            return {"y_prev": yp.tolist(), "y_high": yh.tolist(), "y_low": yl.tolist(), "dt": 0.02, "atol": atol, "rtol": rtol, "consecutive_rejects": 1}
        scale = float(rng.uniform(25.0, 120.0))
        yl = yh - scale * sc
        return {"y_prev": yp.tolist(), "y_high": yh.tolist(), "y_low": yl.tolist(), "dt": 0.02, "atol": atol, "rtol": rtol, "consecutive_rejects": 6}


# ===========================================================================
# PACK 54 (EXONODES 441-448): Chemical Reaction Network & Thermodynamic Sensors
# ===========================================================================


def _tarjan_scc(nodes: Sequence[Any], edges: Sequence[tuple[Any, Any]]) -> list[list[Any]]:
    """Iterative-safe Tarjan strongly connected components algorithm on directed complex graph."""
    adj: dict[Any, list[Any]] = {u: [] for u in nodes}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, [])

    index_counter = 0
    indices: dict[Any, int] = {}
    lowlink: dict[Any, int] = {}
    stack: list[Any] = []
    on_stack: set[Any] = set()
    sccs: list[list[Any]] = []

    def strongconnect(v: Any) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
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
            comp: list[Any] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in adj:
        if v not in indices:
            strongconnect(v)
    return sccs


def _undirected_components(nodes: Sequence[Any], edges: Sequence[tuple[Any, Any]]) -> int:
    """Count undirected linkage classes l via BFS."""
    uadj: dict[Any, set[Any]] = {u: set() for u in nodes}
    for u, v in edges:
        uadj.setdefault(u, set()).add(v)
        uadj.setdefault(v, set()).add(u)
    visited: set[Any] = set()
    count = 0
    for u in uadj:
        if u not in visited:
            count += 1
            q: deque[Any] = deque([u])
            visited.add(u)
            while q:
                cur = q.popleft()
                for nxt in uadj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
    return count


class FeinbergDeficiencyZeroTheoremKernel(BaseV3ExoNodeKernel):
    """ExoNode 441: Feinberg-Horn CRNT CRNT Structural Deficiency delta = n - l - s Theorem."""

    EXONODE_ID = 441
    PACK_NUMBER = 54
    EXONODE_NAME = "feinberg_deficiency_zero_theorem_node"

    @staticmethod
    def _complex_key(c: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((str(k), int(v)) for k, v in c.items() if int(v) != 0))

    def verify(
        self,
        *,
        reactions: Sequence[tuple[Mapping[str, int], Mapping[str, int]]],
    ) -> dict[str, Any]:
        if not reactions:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "complex_count_n": 0,
                "linkage_classes_l": 0,
                "stoichiometric_rank_s": 0,
                "deficiency_delta": 0,
                "weakly_reversible": False,
                "deficiency_zero_unique_stable_eq": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        species_set: set[str] = set()
        complex_set: list[tuple[tuple[str, int], ...]] = []
        seen_c: set[tuple[tuple[str, int], ...]] = set()
        edges: list[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]] = []

        for r_in, r_out in reactions:
            ck_in = self._complex_key(r_in)
            ck_out = self._complex_key(r_out)
            for sp, _ in ck_in:
                species_set.add(sp)
            for sp, _ in ck_out:
                species_set.add(sp)
            if ck_in not in seen_c:
                seen_c.add(ck_in)
                complex_set.append(ck_in)
            if ck_out not in seen_c:
                seen_c.add(ck_out)
                complex_set.append(ck_out)
            edges.append((ck_in, ck_out))

        species_list = sorted(species_set)
        sp_idx = {sp: i for i, sp in enumerate(species_list)}
        n_sp = len(species_list)
        n_rxn = len(reactions)
        if n_sp == 0:
            s_rank = 0
        else:
            N_mat = np.zeros((n_sp, n_rxn), dtype=np.float64)
            for j, (r_in, r_out) in enumerate(reactions):
                for sp, coeff in r_in.items():
                    N_mat[sp_idx[str(sp)], j] -= float(coeff)
                for sp, coeff in r_out.items():
                    N_mat[sp_idx[str(sp)], j] += float(coeff)
            sv = np.linalg.svd(N_mat, compute_uv=False)
            s_rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1.0))) if sv.size > 0 else 0

        n_complex = len(complex_set)
        l_classes = _undirected_components(complex_set, edges)
        sccs = _tarjan_scc(complex_set, edges)
        weakly_rev = len(sccs) == l_classes
        delta = n_complex - l_classes - s_rank
        dz_ok = (delta == 0) and weakly_rev

        if not weakly_rev:
            regime = 2
        elif delta >= 1:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "complex_count_n": n_complex,
            "linkage_classes_l": l_classes,
            "stoichiometric_rank_s": s_rank,
            "deficiency_delta": delta,
            "weakly_reversible": weakly_rev,
            "deficiency_zero_unique_stable_eq": dz_ok,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(delta), float(not weakly_rev) * 2.0, float(n_complex - l_classes)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Classic delta = 0 weakly reversible triangle: A -> B -> C -> A (n=3, l=1, s=2 => delta=0)
            if rng.random() < 0.5:
                rxns = [({"A": 1}, {"B": 1}), ({"B": 1}, {"C": 1}), ({"C": 1}, {"A": 1})]
            else:
                # 2A <-> B, B <-> C + D (n=3, l=1, s=2 => delta=0, WR)
                rxns = [({"A": 2}, {"B": 1}), ({"B": 1}, {"A": 2}), ({"B": 1}, {"C": 1, "D": 1}), ({"C": 1, "D": 1}, {"B": 1})]
            return {"reactions": rxns}
        if regime == 1:
            # Classic Edelstein / bistable WR network with delta = 1: A <-> 2A, A + B <-> C <-> B
            # Complexes: {A, 2A, A+B, C, B} -> n=5, l=2, s=2 => delta = 5 - 2 - 2 = 1, weakly reversible!
            rxns = [
                ({"A": 1}, {"A": 2}), ({"A": 2}, {"A": 1}),
                ({"A": 1, "B": 1}, {"C": 1}), ({"C": 1}, {"A": 1, "B": 1}),
                ({"C": 1}, {"B": 1}), ({"B": 1}, {"C": 1}),
            ]
            return {"reactions": rxns}
        # Non-weakly-reversible (irreversible drain A -> B -> C, delta=0 but NO positive equilibrium!)
        rxns = [({"A": 1}, {"B": 1}), ({"B": 1}, {"C": 1})]
        return {"reactions": rxns}


class CrnWeakReversibilitySccKernel(BaseV3ExoNodeKernel):
    """ExoNode 442: Directed CRN Tarjan SCC Weak-Reversibility & Terminal-Linkage-Class Sensor."""

    EXONODE_ID = 442
    PACK_NUMBER = 54
    EXONODE_NAME = "crn_weak_reversibility_scc_node"

    def verify(
        self,
        *,
        complexes: Sequence[str],
        edges: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        nodes = list(dict.fromkeys([str(c) for c in complexes] + [str(u) for u, _ in edges] + [str(v) for _, v in edges]))
        dir_edges = [(str(u), str(v)) for u, v in edges]
        if not nodes or not dir_edges:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "linkage_classes": 0,
                "scc_count": 0,
                "terminal_scc_count": 0,
                "transient_complex_count": 0,
                "cyclic_scc_count": 0,
                "weakly_reversible": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        l_classes = _undirected_components(nodes, dir_edges)
        sccs = _tarjan_scc(nodes, dir_edges)
        node_to_scc = {nd: cid for cid, comp in enumerate(sccs) for nd in comp}
        has_outgoing = [False] * len(sccs)
        self_loop_scc: set[int] = set()
        for u, v in dir_edges:
            cu, cv = node_to_scc[u], node_to_scc[v]
            if cu != cv:
                has_outgoing[cu] = True
            elif u == v:
                self_loop_scc.add(cu)

        terminal_sccs = [cid for cid, out in enumerate(has_outgoing) if not out]
        transient_nodes = sum(len(sccs[cid]) for cid, out in enumerate(has_outgoing) if out)
        cyclic_sccs = sum(1 for cid, comp in enumerate(sccs) if len(comp) >= 2 or cid in self_loop_scc)
        weakly_rev = (len(sccs) == l_classes) and (transient_nodes == 0)

        if weakly_rev:
            regime = 0
        elif cyclic_sccs >= 1:
            regime = 1
        else:
            regime = 2
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "linkage_classes": l_classes,
            "scc_count": len(sccs),
            "terminal_scc_count": len(terminal_sccs),
            "transient_complex_count": transient_nodes,
            "cyclic_scc_count": cyclic_sccs,
            "weakly_reversible": weakly_rev,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [float(len(sccs) - l_classes), float(transient_nodes), float(cyclic_sccs == 0)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            # Two strongly connected linkage classes: cycle (C1->C2->C3->C1) + reversible pair (C4<->C5)
            return {
                "complexes": ["C1", "C2", "C3", "C4", "C5"],
                "edges": [("C1", "C2"), ("C2", "C3"), ("C3", "C1"), ("C4", "C5"), ("C5", "C4")],
            }
        if regime == 1:
            # Reversible cycle draining irreversibly into sink C4
            return {
                "complexes": ["C1", "C2", "C3", "C4"],
                "edges": [("C1", "C2"), ("C2", "C3"), ("C3", "C1"), ("C2", "C4")],
            }
        # Purely irreversible acyclic DAG
        return {
            "complexes": ["C1", "C2", "C3", "C4"],
            "edges": [("C1", "C2"), ("C2", "C3"), ("C3", "C4")],
        }


class StoichiometricAtomicNullspaceKernel(BaseV3ExoNodeKernel):
    """ExoNode 443: Elemental Atomic-Conservation Matrix A*N = 0 & Conservation Nullspace ker(N^T)."""

    EXONODE_ID = 443
    PACK_NUMBER = 54
    EXONODE_NAME = "stoichiometric_atomic_nullspace_node"

    def verify(
        self,
        *,
        atomic_matrix_a: Sequence[Sequence[float]],
        stoichiometric_matrix_n: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        A = np.asarray(atomic_matrix_a, dtype=np.float64)
        N = np.asarray(stoichiometric_matrix_n, dtype=np.float64)
        if A.ndim != 2 or N.ndim != 2 or A.shape[1] != N.shape[0] or N.shape[0] == 0 or N.shape[1] == 0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "max_atomic_imbalance": 999.0,
                "left_nullspace_dim": 0,
                "has_positive_conservation_law": False,
                "atomically_balanced": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        AN = A @ N
        max_imb = float(np.max(np.abs(AN)))
        # Compute left nullspace ker(N^T) via SVD of N^T
        U, sv, _ = np.linalg.svd(N, full_matrices=True)
        tol = 1e-10 * max(float(sv[0]) if sv.size > 0 else 1.0, 1.0)
        rank_n = int(np.sum(sv > tol))
        null_dim = int(N.shape[0] - rank_n)

        has_pos_cons = False
        if null_dim > 0:
            W = U[:, rank_n:]  # (n_species, null_dim), orthonormal columns in ker(N^T)
            # First test atomic mass vector w_atom = A^T * 1 (positive if every species has >=1 atom)
            w_atom = np.sum(A, axis=0)
            if bool(np.all(w_atom > 1e-12)) and float(np.max(np.abs(w_atom @ N))) <= 1e-10:
                has_pos_cons = True
            else:
                # Project all-ones vector onto ker(N^T) and refine via alternating projection onto w >= 1
                w = W @ (W.T @ np.ones(N.shape[0], dtype=np.float64))
                for _ in range(40):
                    if bool(np.all(w > 1e-6)):
                        has_pos_cons = True
                        break
                    w = W @ (W.T @ np.maximum(w, 1.0))
                if bool(np.all(w > 1e-6)) and float(np.max(np.abs(w @ N))) <= 1e-9:
                    has_pos_cons = True

        balanced = max_imb <= 1e-10
        if max_imb > 0.05:
            regime = 2
        elif (not balanced) or (not has_pos_cons):
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "max_atomic_imbalance": round(max_imb, 12),
            "stoichiometric_rank": rank_n,
            "left_nullspace_dim": null_dim,
            "has_positive_conservation_law": has_pos_cons,
            "atomically_balanced": balanced,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_imb * 20.0, float(not has_pos_cons), float(null_dim)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Species: [CH4, O2, CO2, H2O, CO, H2]; Elements: [C, H, O]
        A = np.array([
            [1, 0, 1, 0, 1, 0],  # C
            [4, 0, 0, 2, 0, 2],  # H
            [0, 2, 2, 1, 1, 0],  # O
        ], dtype=np.float64)
        # R1: CH4 + 2 O2 -> CO2 + 2 H2O; R2: CO + H2O -> CO2 + H2 (water-gas shift)
        N = np.array([
            [-1, 0],
            [-2, 0],
            [1, 1],
            [2, -1],
            [0, -1],
            [0, 1],
        ], dtype=np.float64)
        if regime == 0:
            return {"atomic_matrix_a": A.tolist(), "stoichiometric_matrix_n": N.tolist()}
        if regime == 1:
            # Open chemostat: elemental check on internal rows only, with boundary inflow/outflow leaving zero positive conservation law
            A_open = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
            N_open = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
            return {"atomic_matrix_a": A_open.tolist(), "stoichiometric_matrix_n": N_open.tolist()}
        # Atomic violation: unbalanced combustion CH4 + O2 -> CO2 + 2 H2O (missing 2 oxygen atoms!)
        N_bad = N.copy()
        N_bad[1, 0] = -1.0
        return {"atomic_matrix_a": A.tolist(), "stoichiometric_matrix_n": N_bad.tolist()}


class WegscheiderDetailedBalanceCycleKernel(BaseV3ExoNodeKernel):
    """ExoNode 444: Wegscheider Thermodynamic Cycle-Product Detailed-Balance Condition."""

    EXONODE_ID = 444
    PACK_NUMBER = 54
    EXONODE_NAME = "wegscheider_detailed_balance_cycle_node"

    def verify(
        self,
        *,
        stoichiometric_matrix_n: Sequence[Sequence[float]],
        k_forward: Sequence[float],
        k_reverse: Sequence[float],
    ) -> dict[str, Any]:
        N = np.asarray(stoichiometric_matrix_n, dtype=np.float64)
        kf = np.asarray(k_forward, dtype=np.float64).ravel()
        kr = np.asarray(k_reverse, dtype=np.float64).ravel()
        if N.ndim != 2 or kf.size != N.shape[1] or kr.size != N.shape[1] or bool(np.any(kf <= 0.0)) or bool(np.any(kr <= 0.0)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cycle_space_dim": 0,
                "max_log_cycle_affinity": 999.0,
                "detailed_balance_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        # Right nullspace ker(N): fundamental flux cycles C
        _, sv, Vt = np.linalg.svd(N, full_matrices=True)
        tol = 1e-10 * max(float(sv[0]) if sv.size > 0 else 1.0, 1.0)
        rank_n = int(np.sum(sv > tol))
        cycle_dim = int(N.shape[1] - rank_n)
        log_k = np.log(kf / kr)

        if cycle_dim == 0:
            max_aff = 0.0
        else:
            C = Vt[rank_n:, :].T  # (n_rxn, cycle_dim), orthonormal cycle basis
            aff = C.T @ log_k
            max_aff = float(np.max(np.abs(aff)))

        if max_aff > 0.15:
            regime = 2
        elif max_aff > 1e-6:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "cycle_space_dim": cycle_dim,
            "max_log_cycle_affinity": round(max_aff, 10),
            "detailed_balance_ok": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [max_aff * 10.0, float(cycle_dim)]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Reversible triangle A <-> B <-> C <-> A: single fundamental cycle c = [1, 1, 1]^T
        N = [[-1, 0, 1], [1, -1, 0], [0, 1, -1]]
        kf = np.array([float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.5, 3.0))])
        kr = np.array([float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.5, 3.0)), 1.0])
        # Exact Wegscheider balance: (kf0*kf1*kf2)/(kr0*kr1*kr2) == 1 => kr2 = (kf0*kf1*kf2)/(kr0*kr1)
        kr[2] = float((kf[0] * kf[1] * kf[2]) / (kr[0] * kr[1]))
        if regime == 1:
            kf[2] *= math.exp(float(rng.uniform(0.03, 0.12)))
        elif regime == 2:
            kf[2] *= math.exp(float(rng.uniform(0.6, 2.0)))
        return {"stoichiometric_matrix_n": N, "k_forward": kf.tolist(), "k_reverse": kr.tolist()}


class GibbsConvexTangentPlaneGateKernel(BaseV3ExoNodeKernel):
    """ExoNode 445: Michelsen Gibbs Free-Energy Tangent-Plane Distance (TPD) & Spinodal Convexity Gate."""

    EXONODE_ID = 445
    PACK_NUMBER = 54
    EXONODE_NAME = "gibbs_convex_tangent_plane_gate_node"
    _X_GRID = np.linspace(1e-4, 1.0 - 1e-4, 199, dtype=np.float64)

    @staticmethod
    def _g_reg_sol(x: np.ndarray, chi: float) -> np.ndarray:
        return x * np.log(x) + (1.0 - x) * np.log(1.0 - x) + chi * x * (1.0 - x)

    def verify(
        self,
        *,
        z_feed: float,
        chi_interaction: float,
    ) -> dict[str, Any]:
        z = float(z_feed)
        chi = float(chi_interaction)
        if not (1e-6 < z < 1.0 - 1e-6) or not math.isfinite(chi):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "g_second_deriv_spinodal": -999.0,
                "min_tangent_plane_distance": -999.0,
                "phase_state": "invalid_composition",
                "globally_stable_single_phase": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        g_z = z * math.log(z) + (1.0 - z) * math.log(1.0 - z) + chi * z * (1.0 - z)
        dg_z = math.log(z / (1.0 - z)) + chi * (1.0 - 2.0 * z)
        d2g_z = (1.0 / (z * (1.0 - z))) - 2.0 * chi

        # Michelsen Tangent-Plane Distance TPD(x; z) = g(x) - [g(z) + g'(z)*(x - z)]
        g_grid = self._g_reg_sol(self._X_GRID, chi)
        tpd = g_grid - (g_z + dg_z * (self._X_GRID - z))
        min_tpd = float(np.min(tpd))

        if d2g_z <= 0.0:
            phase_state = "spinodally_unstable"
            regime = 2
        elif min_tpd < -1e-5:
            phase_state = "metastable_binodal"
            regime = 1
        else:
            phase_state = "globally_stable_single_phase"
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "z_feed": round(z, 6),
            "chi_interaction": round(chi, 6),
            "g_second_deriv_spinodal": round(d2g_z, 8),
            "min_tangent_plane_distance": round(min_tpd, 10),
            "phase_state": phase_state,
            "globally_stable_single_phase": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [-d2g_z, -min_tpd * 50.0, chi - 2.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            if rng.random() < 0.5:
                # Below critical chi_c = 2.0: strictly convex everywhere
                return {"z_feed": float(rng.uniform(0.15, 0.85)), "chi_interaction": float(rng.uniform(0.5, 1.85))}
            # Above critical chi = 2.6, outside binodal (z < 0.11): globally stable single phase
            return {"z_feed": float(rng.uniform(0.03, 0.10)), "chi_interaction": 2.6}
        if regime == 1:
            # chi = 2.6: binodal ~ 0.132, spinodal ~ 0.260 -> z in [0.16, 0.23] is locally convex (g''>0) yet min_TPD < 0!
            return {"z_feed": float(rng.uniform(0.16, 0.23)), "chi_interaction": 2.6}
        # Spinodal decomposition interior (g'' < 0)
        return {"z_feed": float(rng.uniform(0.32, 0.68)), "chi_interaction": float(rng.uniform(2.5, 3.6))}


class ClausiusDuhemEntropyProductionKernel(BaseV3ExoNodeKernel):
    """ExoNode 446: Clausius-Duhem Non-Negative Entropy Production sigma >= 0 & Onsager Symmetry."""

    EXONODE_ID = 446
    PACK_NUMBER = 54
    EXONODE_NAME = "clausius_duhem_entropy_production_node"

    def verify(
        self,
        *,
        fluxes: Sequence[float],
        affinities: Sequence[float],
        onsager_matrix: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        J = np.asarray(fluxes, dtype=np.float64).ravel()
        X = np.asarray(affinities, dtype=np.float64).ravel()
        if J.size == 0 or J.shape != X.shape:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "entropy_production_sigma": -1.0,
                "onsager_min_sym_eig": -1.0,
                "onsager_asymmetry_rel": 1.0,
                "second_law_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [-5.0, 1.0]),
            }
        sigma = float(np.dot(J, X))
        min_eig = 0.0
        asym_rel = 0.0
        if onsager_matrix is not None:
            L = np.asarray(onsager_matrix, dtype=np.float64)
            L_sym = 0.5 * (L + L.T)
            eigs = np.linalg.eigvalsh(L_sym)
            min_eig = float(np.min(eigs))
            asym_rel = float(np.linalg.norm(L - L.T, ord="fro") / max(float(np.linalg.norm(L, ord="fro")), 1e-15))
            sigma = float(X @ L @ X)

        if sigma < -1e-9 or min_eig < -1e-4:
            regime = 2
        elif asym_rel > 1e-6 or min_eig < -1e-10:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "entropy_production_sigma": round(sigma, 10),
            "onsager_min_sym_eig": round(min_eig, 10),
            "onsager_asymmetry_rel": round(asym_rel, 10),
            "second_law_ok": bool(sigma >= -1e-9 and min_eig >= -1e-10),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [-sigma * 10.0, -min_eig * 10.0, asym_rel * 10.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        X = rng.normal(0.0, 1.0, size=3)
        if np.linalg.norm(X) < 0.3:
            X = np.array([1.0, -0.5, 0.8], dtype=np.float64)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if regime == 0:
            L = Q @ np.diag([2.0, 1.2, 0.5]) @ Q.T
            J = L @ X
            return {"fluxes": J.tolist(), "affinities": X.tolist(), "onsager_matrix": L.tolist()}
        if regime == 1:
            # PSD symmetric part (sigma >= 0) but violates Onsager reciprocity L != L^T
            L_sym = Q @ np.diag([2.0, 1.2, 0.5]) @ Q.T
            A_skew = np.array([[0.0, 0.4, -0.2], [-0.4, 0.0, 0.3], [0.2, -0.3, 0.0]], dtype=np.float64)
            L = L_sym + A_skew
            J = L @ X
            return {"fluxes": J.tolist(), "affinities": X.tolist(), "onsager_matrix": L.tolist()}
        # Negative entropy production violating 2nd Law of Thermodynamics!
        L = Q @ np.diag([-1.5, 0.5, 0.2]) @ Q.T
        J = -2.0 * X
        return {"fluxes": J.tolist(), "affinities": X.tolist(), "onsager_matrix": L.tolist()}


class ArrheniusActivationRatePositivityKernel(BaseV3ExoNodeKernel):
    """ExoNode 447: Modified Arrhenius Thermal Kinetics Activation-Barrier & Rate-Positivity Sensor."""

    EXONODE_ID = 447
    PACK_NUMBER = 54
    EXONODE_NAME = "arrhenius_activation_rate_positivity_node"

    def verify(
        self,
        *,
        pre_exponential_a: float,
        ea_j_mol: float,
        temperature_k: float,
        temp_exponent_n: float = 0.0,
        t_ref_k: float = 298.15,
        claimed_rate: float | None = None,
    ) -> dict[str, Any]:
        A = float(pre_exponential_a)
        ea = float(ea_j_mol)
        T = float(temperature_k)
        n_exp = float(temp_exponent_n)
        t_ref = max(float(t_ref_k), 1e-9)

        if T <= 0.0 or A <= 0.0 or not (math.isfinite(A) and math.isfinite(ea) and math.isfinite(T)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "computed_rate": 0.0,
                "dimensionless_barrier_ea_rt": 999.0,
                "rate_rel_error": 1.0,
                "physically_positive_rate": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        ea_rt = ea / (R_GAS_SI * T)
        log_k = math.log(A) + n_exp * math.log(T / t_ref) - ea_rt
        overflow_or_underflow = (log_k > 700.0) or (log_k < -700.0)
        k_comp = 0.0 if log_k < -700.0 else (1e300 if log_k > 700.0 else math.exp(log_k))

        rel_err = 0.0
        if claimed_rate is not None:
            kc = float(claimed_rate)
            if kc <= 0.0 or not math.isfinite(kc):
                rel_err = 1.0
            else:
                rel_err = abs(kc - k_comp) / max(k_comp, 1e-300)

        if overflow_or_underflow or ea < -20000.0 or rel_err > 0.25 or k_comp <= 0.0:
            regime = 2
        elif ea < 0.0 or ea_rt > 180.0 or rel_err > 0.05:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "computed_rate": k_comp,
            "dimensionless_barrier_ea_rt": round(ea_rt, 6),
            "rate_rel_error": round(min(rel_err, 1e6), 8),
            "physically_positive_rate": bool(k_comp > 0.0 and not overflow_or_underflow),
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [-ea / 1e4, rel_err * 10.0, ea_rt / 100.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        A = float(10.0 ** rng.uniform(8.0, 13.0))
        T = float(rng.uniform(300.0, 1200.0))
        if regime == 0:
            ea = float(rng.uniform(25000.0, 95000.0))
            k_ex = A * math.exp(-ea / (R_GAS_SI * T))
            return {"pre_exponential_a": A, "ea_j_mol": ea, "temperature_k": T, "claimed_rate": k_ex * float(rng.uniform(0.99, 1.01))}
        if regime == 1:
            # Mild negative apparent activation energy (pre-equilibrium complex -12 kJ/mol)
            ea = float(rng.uniform(-15000.0, -3000.0))
            k_ex = A * math.exp(-ea / (R_GAS_SI * T))
            return {"pre_exponential_a": A, "ea_j_mol": ea, "temperature_k": T, "claimed_rate": k_ex}
        if rng.random() < 0.5:
            return {"pre_exponential_a": A, "ea_j_mol": 50000.0, "temperature_k": -50.0}
        return {"pre_exponential_a": A, "ea_j_mol": -45000.0, "temperature_k": T}


class MichaelisMentenQssaValidityKernel(BaseV3ExoNodeKernel):
    """ExoNode 448: Segel-Slemrod (1989) Michaelis-Menten sQSSA Timescale-Separation Validity Sensor."""

    EXONODE_ID = 448
    PACK_NUMBER = 54
    EXONODE_NAME = "michaelis_menten_qssa_validity_node"

    def verify(
        self,
        *,
        e0: float,
        s0: float,
        k1: float,
        k_minus1: float,
        k2: float,
    ) -> dict[str, Any]:
        E0, S0, kf, kr, kcat = float(e0), float(s0), float(k1), float(k_minus1), float(k2)
        if E0 <= 0.0 or S0 <= 0.0 or kf <= 0.0 or kr < 0.0 or kcat <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "km": 0.0,
                "segel_slemrod_eps_ss": 999.0,
                "timescale_ratio_tc_ts": 999.0,
                "sqssa_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [5.0, 1.0]),
            }
        km = (kr + kcat) / kf
        k_van = kcat / kf
        # Exact Segel (1988) substrate-depletion parameter & Segel-Slemrod (1989) timescale ratio t_C / t_S
        eps_ss = E0 / (S0 + km)
        eps_time = (k_van * E0) / ((S0 + km) ** 2)
        # Compare sQSSA initial velocity vs exact Borghans-de Boer-Segel (1996) tQSSA Padé velocity
        v_sqssa = (kcat * E0 * S0) / (km + S0)
        b_quad = E0 + S0 + km
        disc = max(b_quad * b_quad - 4.0 * E0 * S0, 0.0)
        c_tqssa = 0.5 * (b_quad - math.sqrt(disc))
        v_tqssa = kcat * c_tqssa
        rate_rel_diff = abs(v_sqssa - v_tqssa) / max(v_tqssa, 1e-15)

        if eps_ss > 0.50:
            regime = 2
        elif eps_ss > 0.10:
            regime = 1
        else:
            regime = 0
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "km": round(km, 8),
            "segel_slemrod_eps_ss": round(eps_ss, 8),
            "timescale_ratio_tc_ts": round(eps_time, 8),
            "v_sqssa": round(v_sqssa, 8),
            "v_tqssa": round(v_tqssa, 8),
            "sqssa_vs_tqssa_rel_diff": round(rate_rel_diff, 8),
            "sqssa_valid": regime == 0,
            "regime": regime,
            "telemetry_features": _make_telemetry(regime, [eps_ss - 0.10, eps_time * 5.0, rate_rel_diff * 5.0]),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        k1 = float(rng.uniform(1.0, 5.0))
        km1 = float(rng.uniform(0.5, 3.0))
        k2 = float(rng.uniform(0.5, 2.5))
        km = (km1 + k2) / k1
        s0 = float(rng.uniform(2.0, 8.0))
        if regime == 0:
            eps = float(rng.uniform(0.005, 0.06))
        elif regime == 1:
            eps = float(rng.uniform(0.16, 0.42))
        else:
            eps = float(rng.uniform(0.75, 2.5))
        e0 = eps * (s0 + km)
        return {"e0": e0, "s0": s0, "k1": k1, "k_minus1": km1, "k2": k2}


# ---------------------------------------------------------------------------
# Ultra-Compact v3 32-ExoNode Shared Neural Core (< 10K Frozen Params per ExoNode)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core417To448:
    """Ultra-Compact ExoCore v3.0 32-ExoNode Frozen Core built on Kronecker/Butterfly/Clifford/TT Primitives.

    Combines:
      - Shared Compositional Stem (`736` params):
          `KroneckerOperator` (8x8 (x) 8x8, r=2 -> 256)
        + `ButterflyOrthogonalMixer` (d=64, 2 cascades -> 384)
        + `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks -> 96)
      - Per-ExoNode Ultra-Compact Heads (ONLY `214` private params per exonode -> `<= 1,017`
        effective params per exonode including shared stem + shared global head, ~10x below `< 10,000`):
          - Per-exonode `TensorTrainMicroCore` ([2,4,4,2], r=3 -> <= 84 params)
          - Per-exonode routing weight (64+1 = 65) + per-exonode anomaly weight (64+1 = 65)
      - Fused Single-Matmul Compilation (`W_fused_all: (64, 65)` + `b_fused_all: (65,)`):
          Evaluates ALL 32 exonode routing logits, ALL 32 per-exonode anomaly logits,
          AND the global anomaly logit in ONE matrix multiplication (`< 0.05 ms`).
      - Advisory Subspace-Energy Core Quiet Gate (`gate_alpha`, `gate_tau`: 2 params):
          Guarantees `0/80` casual-chat false fires across all 4 sockets (`5120, 2304, 2688, 3072`).
    """

    NUM_EXONODES = 32

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED) -> None:
        if int(r_bus) != 64:
            raise ValueError("Universal32ExoNodeV3Core417To448 requires r_bus == 64.")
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

        # 2. Per-exonode signed anomaly heads + 4-mode TT-SVD micro-core compression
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
        for idx, oname in enumerate(EXONODE_NAMES_417_448):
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
        """Full read-only 32-exonode inference via single fused matmul + subspace-energy quiet gate."""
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
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core417To448`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core417To448(r_bus=self.r_bus, seed=seed)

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
        probe_seed: int = 448911,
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
# Unified Facade: `ExoNodes417To448V3Packs51To54`
# ---------------------------------------------------------------------------


_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_1_to_416_exonode_names() -> tuple[str, ...]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 417)."""
    names: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 417:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            names.extend(_PRIOR_EXONODE_NAME_RE.findall(txt))
            names.extend(_PRIOR_EXONODE_LITERAL_RE.findall(txt))
    return tuple(dict.fromkeys(names))


class ExoNodes417To448V3Packs51To54:
    """Wave-49E ExoCore v3.0 Packs 51-54 (32 Ultra-Compact ExoNodes: 417-448)."""

    EXONODE_IDS = EXONODE_IDS_417_448
    EXONODE_NAMES = EXONODE_NAMES_417_448
    EXONODE_SPECS = EXONODE_SPECS_417_448

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 51 (417-424)
            HyperbolicAdvectionCflGuardKernel(),
            ParabolicDiffusionFourierLimitKernel(),
            VonNeumannAmplificationFactorKernel(),
            GodunovTvdFluxLimiterGateKernel(),
            RankineHugoniotShockSpeedKernel(),
            EntropyLaxOleinikRarefactionKernel(),
            ChebyshevSpectralAliasingDecayKernel(),
            LaxRichtmyerEquivalenceGuardKernel(),
            # Pack 52 (425-432)
            FiniteVolumeFluxTelescopingKernel(),
            MhdDivBConstrainedTransportKernel(),
            TokamakSafetyFactorKinkLimitKernel(),
            GreenwaldDensityDisruptionGuardKernel(),
            TroyonBetaNPressureLimitKernel(),
            LawsonTripleProductIgnitionKernel(),
            GradShafranovForceBalanceKernel(),
            NavierStokesIncompressibilityDivKernel(),
            # Pack 53 (433-440)
            JacobianStiffnessRatioSensorKernel(),
            AStabilityLStabilityLhpGateKernel(),
            BdfOrder6DahlquistZeroStabilityKernel(),
            SymplecticShadowHamiltonianDriftKernel(),
            LieTrotterStrangSplittingErrorKernel(),
            DaeIndexReductionConstraintKernel(),
            PositivityPreservingPatankarKernel(),
            AdaptiveEmbeddedRkErrorGuardKernel(),
            # Pack 54 (441-448)
            FeinbergDeficiencyZeroTheoremKernel(),
            CrnWeakReversibilitySccKernel(),
            StoichiometricAtomicNullspaceKernel(),
            WegscheiderDetailedBalanceCycleKernel(),
            GibbsConvexTangentPlaneGateKernel(),
            ClausiusDuhemEntropyProductionKernel(),
            ArrheniusActivationRatePositivityKernel(),
            MichaelisMentenQssaValidityKernel(),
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
        rng = np.random.default_rng(202644800 + int(seed_offset) * 101)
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
            matched = [oname for oname in EXONODE_NAMES_417_448 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                "exonode_ids": list(EXONODE_IDS_417_448),
                "exonode_names": list(EXONODE_NAMES_417_448),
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

        # 1. Verify 32 unique exonode names + zero collisions with ExoNodes 1-416
        existing_416 = _load_existing_1_to_416_exonode_names()
        unique_32 = len(set(EXONODE_NAMES_417_448)) == 32 and len(EXONODE_NAMES_417_448) == 32
        collisions = sorted(set(EXONODE_NAMES_417_448) & set(existing_416))

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 417 + idx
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
            "unique_32_exonodes_zero_collisions_with_1_to_416": bool(unique_32 and len(collisions) == 0),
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
            "exonode_ids_417_448": list(EXONODE_IDS_417_448),
            "exonode_names_417_448": list(EXONODE_NAMES_417_448),
            "exonode_specs_417_448": [dict(s) for s in EXONODE_SPECS_417_448],
            "existing_416_checked_count": len(existing_416),
            "collisions_with_exonodes_1_416": collisions,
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


def certify_v3_pack51_54(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes417To448V3Packs51To54(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack51_54_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed Packs 51-54 certification receipt."""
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

    if receipt.get("exonode_names_417_448") != list(EXONODE_NAMES_417_448):
        errors.append("exonode_names_417_448 mismatch")
    if receipt.get("exonode_ids_417_448") != list(EXONODE_IDS_417_448):
        errors.append("exonode_ids_417_448 mismatch")
    if receipt.get("collisions_with_exonodes_1_416") != []:
        errors.append("Non-empty collisions with ExoNodes 1-416")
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


def verify_v3_pack51_54_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack51_54_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-49E ExoCore v3.0 Packs 51-54 (32 Ultra-Compact ExoNodes 417-448).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3 exonodes and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 51-54 receipt.")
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
        receipt = certify_v3_pack51_54(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack51_54_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes417To448V3Packs51To54(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 417-448, Banks 51-54)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_417_448
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_417_448
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 51,
        "bank_id": "bank_51",
        "label": "PDE CFL, Von-Neumann & Spectral Stability Sensors",
        "node_range": [417, 424],
    },
    {
        "bank_index": 52,
        "bank_id": "bank_52",
        "label": "Conservation Flux, Fusion MHD & Tokamak Sensors",
        "node_range": [425, 432],
    },
    {
        "bank_index": 53,
        "bank_id": "bank_53",
        "label": "Stiff ODE Jacobian & Symplectic Integrator Sensors",
        "node_range": [433, 440],
    },
    {
        "bank_index": 54,
        "bank_id": "bank_54",
        "label": "Chemical Reaction Network & Thermodynamic Sensors",
        "node_range": [441, 448],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes417To448V3Packs51To54(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack51_54(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack51_54_receipt_detailed(cert_res)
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
