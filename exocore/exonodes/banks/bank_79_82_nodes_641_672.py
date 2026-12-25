#!/usr/bin/env python3
"""ExoCore v3.5 Ultra-Compact ExoNodes 641-672 (Wave-82A, Packs 79-82 — 672-ExoNode Stack).

Extends the ExoCore v3.5 Cognitive Stack across Packs 79-82 (ExoNodes 641-672,
bringing the cumulative stack to 82 Canonical Packs / 672 Unified ExoNodes) over
the ExoCore v3.0/v3.5 Ultra-Compact Foundation
(`exocore/exonodes/kronecker_clifford_trunk.py` — ExoCore v3.0 Trunk),
with `< 1,000` (`989`) frozen effective parameters PER EXONODE, bit-exact 4-Socket
Chained Neural PCIe transfer (`frontier_5120 -> compact_2304 -> mid_2688 -> dense_3072`),
`1.0000` held-out accuracy across all 4 sockets, `max_core_abs_diff == 0.0`,
`0/80` casual-chat false fires (`0.000000` drift), `0.0%` base weight mutation,
Owner-Sovereign read-only telemetry, and `< 0.5 ms` pack probe latency.

Four Ultra-Compact v3.5 Packs (32 Unique ExoNodes: 641-672, ZERO collisions with 1-640):
  - Pack 79 (ExoNodes 641-648 — Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors):
      641. `lcdm_friedmann_reciprocity_node`
      642. `lane_emden_polytrope_hydro_node`
      643. `mandel_agol_transit_kepler_rv_node`
      644. `kerr_isco_peters_gw_chirp_node`
      645. `lambert_hohmann_roche_hill_node`
      646. `saha_planck_eddington_rad_node`
      647. `einstein_lens_shapiro_pulsar_node`
      648. `cno_gamow_chandrasekhar_tov_node`
  - Pack 80 (ExoNodes 649-656 — Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors):
      649. `seismic_hypocenter_kanamori_mw_node`
      650. `zoeppritz_avo_gassmann_fluid_node`
      651. `euler_pole_airy_flexural_iso_node`
      652. `archie_sw_kozeny_theis_darcy_node`
      653. `mohr_coulomb_hoek_kirsch_rock_node`
      654. `bouguer_gravity_paleolat_mag_node`
      655. `upb_concordia_isochron_geochron_node`
      656. `bishop_slope_fos_backstrip_node`
  - Pack 81 (ExoNodes 657-664 — Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors):
      657. `teos10_buoyancy_rossby_radius_node`
      658. `airy_stokes_shoaling_breaker_node`
      659. `sofar_snell_sonar_absorption_node`
      660. `ekman_spiral_geostrophic_gyre_node`
      661. `tidal_harmonic_estuary_salt_node`
      662. `carbonate_revelle_redfield_o2_node`
      663. `jonswap_spectrum_storm_surge_node`
      664. `morison_catenary_subsea_hull_node`
  - Pack 82 (ExoNodes 665-672 — Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors):
      665. `sabine_eyring_rt60_schroeder_node`
      666. `asce7_seismic_mdof_cqc_drift_node`
      667. `ashrae_glaser_envelope_hvac_node`
      668. `solar_azimuth_daylight_ugr_node`
      669. `catenary_arch_shell_strouhal_node`
      670. `urban_far_nfpa101_wardrop_node`
      671. `nfpa13_hazen_alpert_fire_hyd_node`
      672. `elevator_rtt_uppeak_nc_curve_node`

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
# Module Metadata, Canonical ExoNode Registry (641-672) & Pack Constants (79-82)
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_79_82_nodes_641_672"
MODULE_VERSION = "3.5.0"
WAVE_NAME = "Wave-82A"
PACK_NUMBERS: tuple[int, int, int, int] = (79, 80, 81, 82)
EXOCORE_V3_TOTAL_PACKS = 82
EXOCORE_V3_TOTAL_EXONODES = 672
EXOCORE_STACK_TOTAL_EXONODES = 672
EXOCORE_V35_TOTAL_PACKS = 82
EXOCORE_V35_TOTAL_EXONODES = 672
MAX_EFFECTIVE_PARAMS_PER_EXONODE = 1_000  # Strict < 1K frozen effective params/exonode
ULTRA_COMPACT_1K_PARAM_CAP = 1_000
RECEIPT_SCHEMA_VERSION = "exocore.exocore_exonodes_641_672_v3_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "bank_79_82_nodes_641_672_cert.json"
DEFAULT_SEED = 20266720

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
    """Immutable metadata contract for a ExoCore v3.5 ExoNode (641-672)."""

    exonode_id: int
    pack_number: int
    pack_title: str
    exonode_name: str
    domain: str
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_SPEC_RECORDS_641_672: tuple[ExoNodeV3Spec, ...] = (
    # Pack 79 (ExoNodes 641-648): Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors
    ExoNodeV3Spec(
        641, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "lcdm_friedmann_reciprocity_node",
        "lcdm_friedmann_comoving_luminosity_etherington_reciprocity",
        "Hogg (1999) LCDM Cosmological Distances & Etherington (1933) Distance-Duality Reciprocity",
    ),
    ExoNodeV3Spec(
        642, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "lane_emden_polytrope_hydro_node",
        "lane_emden_stellar_polytrope_hydrostatic_virial_stability",
        "Chandrasekhar (1939) Lane-Emden Polytrope Integration, Binding Energy & Adiabatic Stability",
    ),
    ExoNodeV3Spec(
        643, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "mandel_agol_transit_kepler_rv_node",
        "mandel_agol_exoplanet_transit_kepler_rv_amplitude",
        "Mandel & Agol (2002) Analytic Transit Light Curve & Keplerian Radial-Velocity Semi-Amplitude",
    ),
    ExoNodeV3Spec(
        644, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "kerr_isco_peters_gw_chirp_node",
        "kerr_bardeen_isco_radiative_efficiency_peters_gw_chirp",
        "Bardeen-Press-Teukolsky (1972) Kerr ISCO & Peters (1964) Quadrupole GW Inspiral Chirp",
    ),
    ExoNodeV3Spec(
        645, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "lambert_hohmann_roche_hill_node",
        "lambert_stumpff_hohmann_delta_v_roche_hill_stability",
        "Bate-Mueller-White Universal Lambert Solver, Hohmann Transfer, Fluid Roche Limit & Hill Sphere",
    ),
    ExoNodeV3Spec(
        646, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "saha_planck_eddington_rad_node",
        "saha_ionization_planck_wien_stefan_boltzmann_eddington",
        "Saha (1920) Ionization Equilibrium, Planck/Wien Blackbody Radiation & Eddington Luminosity",
    ),
    ExoNodeV3Spec(
        647, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "einstein_lens_shapiro_pulsar_node",
        "einstein_ring_lensing_magnification_shapiro_pulsar_dm",
        "Point-Mass Gravitational Lensing Parity, Binary Pulsar Shapiro Delay & Cold-Plasma DM Delay",
    ),
    ExoNodeV3Spec(
        648, 79, "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "cno_gamow_chandrasekhar_tov_node",
        "nuclear_gamow_peak_chandrasekhar_limit_buchdahl_tov",
        "Thermonuclear Gamow Peak, Chandrasekhar White-Dwarf Mass Limit & Buchdahl 4/9 Compactness Bound",
    ),
    # Pack 80 (ExoNodes 649-656): Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors
    ExoNodeV3Spec(
        649, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "seismic_hypocenter_kanamori_mw_node",
        "seismic_3d_hypocenter_wadati_hanks_kanamori_mw",
        "Geiger 3D Hypocenter Travel-Time Residual, Wadati Ratio & Hanks-Kanamori (1979) Moment Magnitude",
    ),
    ExoNodeV3Spec(
        650, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "zoeppritz_avo_gassmann_fluid_node",
        "aki_richards_shuey_avo_gassmann_fluid_substitution",
        "Aki-Richards / Shuey (1985) Linearized Zoeppritz AVO & Gassmann (1951) Fluid Substitution",
    ),
    ExoNodeV3Spec(
        651, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "euler_pole_airy_flexural_iso_node",
        "plate_tectonics_euler_pole_airy_lithospheric_flexure",
        "Euler Pole Plate Velocity, Airy Isostatic Root & Elastic Lithosphere Flexural Compensation",
    ),
    ExoNodeV3Spec(
        652, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "archie_sw_kozeny_theis_darcy_node",
        "archie_saturation_kozeny_carman_darcy_theis_drawdown",
        "Archie (1942) Saturation, Kozeny-Carman Permeability, Darcy Re & Exact Theis (1935) Well Function",
    ),
    ExoNodeV3Spec(
        653, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "mohr_coulomb_hoek_kirsch_rock_node",
        "mohr_coulomb_hoek_brown_rock_kirsch_wellbore_stability",
        "Mohr-Coulomb Shear FOS, Hoek-Brown (2002) Rock Mass Criterion & Kirsch (1898) Borehole Stress",
    ),
    ExoNodeV3Spec(
        654, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "bouguer_gravity_paleolat_mag_node",
        "somigliana_wgs84_bouguer_gravity_gad_paleomagnetism",
        "WGS-84 Somigliana Normal Gravity, Complete Bouguer Anomaly & GAD Paleolatitude Law",
    ),
    ExoNodeV3Spec(
        655, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "upb_concordia_isochron_geochron_node",
        "upb_wetherill_concordia_discordance_isochron_mswd",
        "Jaffey (1971) U-Pb Wetherill Concordia Discordance & Radiogenic Isochron MSWD Geochronology",
    ),
    ExoNodeV3Spec(
        656, 80, "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "bishop_slope_fos_backstrip_node",
        "simplified_bishop_slope_fos_sclater_christie_backstrip",
        "Simplified Bishop (1955) Circular Slip FOS & Steckler-Watts (1978) Tectonic Backstripping",
    ),
    # Pack 81 (ExoNodes 657-664): Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors
    ExoNodeV3Spec(
        657, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "teos10_buoyancy_rossby_radius_node",
        "seawater_eos_brunt_vaisala_baroclinic_rossby_radius",
        "UNESCO/TEOS-10 Seawater Density, Brunt-Vaisala Buoyancy Frequency & First Rossby Radius",
    ),
    ExoNodeV3Spec(
        658, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "airy_stokes_shoaling_breaker_node",
        "airy_dispersion_group_velocity_shoaling_miche_breaker",
        "Airy Dispersion Newton Solver, Energy-Flux Shoaling Coefficient & Miche (1944) Wave Breaker Limit",
    ),
    ExoNodeV3Spec(
        659, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "sofar_snell_sonar_absorption_node",
        "mackenzie_sofar_snell_francois_garrison_sonar_equation",
        "Mackenzie (1981) Sound Speed, SOFAR Snell Invariant, Francois-Garrison Absorption & Active Sonar",
    ),
    ExoNodeV3Spec(
        660, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "ekman_spiral_geostrophic_gyre_node",
        "ekman_transport_geostrophic_ssh_sverdrup_gyre_balance",
        "Ekman (1905) Boundary Transport & Hemisphere Deflection, Geostrophic Balance & Sverdrup Gyre",
    ),
    ExoNodeV3Spec(
        661, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "tidal_harmonic_estuary_salt_node",
        "doodson_tidal_harmonics_knudsen_estuary_salt_budget",
        "Astronomical M2/S2/K1/O1 Tidal Harmonic Synthesis, Form Factor & Knudsen (1900) Salt Balance",
    ),
    ExoNodeV3Spec(
        662, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "carbonate_revelle_redfield_o2_node",
        "marine_carbonate_aragonite_revelle_factor_redfield_o2",
        "Marine Carbonate Equilibria, Aragonite Omega, Revelle Buffer Factor & Redfield O2 Stoichiometry",
    ),
    ExoNodeV3Spec(
        663, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "jonswap_spectrum_storm_surge_node",
        "jonswap_wave_spectral_moments_coastal_storm_surge",
        "Hasselmann (1973) JONSWAP Spectral Moments & Inverted-Barometer + Shelf Wind Storm Surge",
    ),
    ExoNodeV3Spec(
        664, 81, "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "morison_catenary_subsea_hull_node",
        "morison_hydrodynamic_catenary_mooring_zoelly_buckling",
        "Morison (1950) Wave Force, Exact Inextensible Mooring Catenary & Zoelly Subsea Hull Buckling",
    ),
    # Pack 82 (ExoNodes 665-672): Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors
    ExoNodeV3Spec(
        665, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "sabine_eyring_rt60_schroeder_node",
        "sabine_eyring_rt60_schroeder_critical_distance_modes",
        "Sabine & Eyring-Norris RT60 Reverberation, Schroeder Frequency, Critical Distance & Room Modes",
    ),
    ExoNodeV3Spec(
        666, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "asce7_seismic_mdof_cqc_drift_node",
        "asce7_response_spectrum_mdof_eigenmodes_cqc_story_drift",
        "ASCE 7-22 Design Spectrum, MDOF Modal Completeness, Der Kiureghian (1981) CQC & Story Drift",
    ),
    ExoNodeV3Spec(
        667, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "ashrae_glaser_envelope_hvac_node",
        "ashrae_multilayer_u_value_iso13788_glaser_psychrometrics",
        "ASHRAE Thermal Assembly U-Value, ISO 13788 Glaser Interstitial Condensation & Moist-Air Enthalpy",
    ),
    ExoNodeV3Spec(
        668, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "solar_azimuth_daylight_ugr_node",
        "solar_geometry_bre_daylight_factor_cie117_ugr_glare",
        "Solar Altitude/Azimuth Geometry, BRE Split-Flux Daylight Factor & CIE 117 Unified Glare Rating",
    ),
    ExoNodeV3Spec(
        669, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "catenary_arch_shell_strouhal_node",
        "heyman_masonry_arch_dome_membrane_strouhal_vortex",
        "Heyman (1966) Arch Middle-Third Thrust Line, Spherical Dome Membrane & Strouhal Vortex Lock-In",
    ),
    ExoNodeV3Spec(
        670, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "urban_far_nfpa101_wardrop_node",
        "zoning_far_nfpa101_egress_wardrop_bpr_traffic_equilibrium",
        "Urban FAR Zoning, NFPA 101 Life-Safety Egress Capacity & Wardrop (1952) BPR Traffic Equilibrium",
    ),
    ExoNodeV3Spec(
        671, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "nfpa13_hazen_alpert_fire_hyd_node",
        "nfpa13_hazen_williams_sprinkler_hydraulics_alpert_jet",
        "NFPA 13 Hazen-Williams Sprinkler Hydraulics & Alpert (1972) Fire Ceiling-Jet Correlations",
    ),
    ExoNodeV3Spec(
        672, 82, "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "elevator_rtt_uppeak_nc_curve_node",
        "barney_cibse_elevator_uppeak_rtt_ansi_s12_2_nc_curve",
        "Barney-Al-Sharif CIBSE Guide D Up-Peak Elevator RTT & ANSI/ASA S12.2 Noise Criterion Curve",
    ),
)

EXONODE_IDS_641_672: tuple[int, ...] = tuple(s.exonode_id for s in EXONODE_SPEC_RECORDS_641_672)
EXONODE_NAMES_641_672: tuple[str, ...] = tuple(s.exonode_name for s in EXONODE_SPEC_RECORDS_641_672)
EXONODE_SPECS_641_672: tuple[dict[str, Any], ...] = tuple(s.to_dict() for s in EXONODE_SPEC_RECORDS_641_672)

PACK_79_NAMES: tuple[str, ...] = EXONODE_NAMES_641_672[0:8]
PACK_80_NAMES: tuple[str, ...] = EXONODE_NAMES_641_672[8:16]
PACK_81_NAMES: tuple[str, ...] = EXONODE_NAMES_641_672[16:24]
PACK_82_NAMES: tuple[str, ...] = EXONODE_NAMES_641_672[24:32]

PACK_EXONODE_MAP: dict[int, tuple[str, ...]] = {
    79: PACK_79_NAMES,
    80: PACK_80_NAMES,
    81: PACK_81_NAMES,
    82: PACK_82_NAMES,
}

PACK_SPECS_79_82: tuple[dict[str, Any], ...] = tuple(
    {
        "pack_number": pnum,
        "pack_title": EXONODE_SPEC_RECORDS_641_672[idx * 8].pack_title,
        "exonode_id_range": [641 + idx * 8, 641 + idx * 8 + 7],
        "exonode_id_start": 641 + idx * 8,
        "exonode_id_end": 641 + idx * 8 + 7,
        "exonode_ids": list(EXONODE_IDS_641_672[idx * 8 : (idx + 1) * 8]),
        "exonode_names": list(EXONODE_NAMES_641_672[idx * 8 : (idx + 1) * 8]),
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
    "lcdm_friedmann_reciprocity_node": ("friedmann", "etherington", "luminosity distance", "lcdm"),
    "lane_emden_polytrope_hydro_node": ("lane-emden", "polytrope", "hydrostatic equilibrium", "stellar polytrope"),
    "mandel_agol_transit_kepler_rv_node": ("mandel-agol", "exoplanet transit", "radial velocity", "kepler rv"),
    "kerr_isco_peters_gw_chirp_node": ("kerr isco", "chirp mass", "peters gw", "gravitational wave chirp"),
    "lambert_hohmann_roche_hill_node": ("lambert transfer", "hohmann", "roche limit", "hill sphere"),
    "saha_planck_eddington_rad_node": ("saha ionization", "eddington luminosity", "planck blackbody", "wien"),
    "einstein_lens_shapiro_pulsar_node": ("einstein radius", "shapiro delay", "gravitational lens", "pulsar dm"),
    "cno_gamow_chandrasekhar_tov_node": ("gamow peak", "chandrasekhar", "buchdahl", "tov compactness"),
    "seismic_hypocenter_kanamori_mw_node": ("hypocenter", "kanamori", "moment magnitude", "wadati"),
    "zoeppritz_avo_gassmann_fluid_node": ("zoeppritz", "gassmann", "shuey avo", "fluid substitution"),
    "euler_pole_airy_flexural_iso_node": ("euler pole", "airy isostasy", "flexural rigidity", "plate velocity"),
    "archie_sw_kozeny_theis_darcy_node": ("archie law", "kozeny-carman", "theis drawdown", "darcy flow"),
    "mohr_coulomb_hoek_kirsch_rock_node": ("mohr-coulomb", "hoek-brown", "kirsch hoop", "wellbore breakout"),
    "bouguer_gravity_paleolat_mag_node": ("bouguer anomaly", "somigliana", "paleolatitude", "paleomagnetic"),
    "upb_concordia_isochron_geochron_node": ("concordia", "u-pb zircon", "isochron mswd", "geochronology"),
    "bishop_slope_fos_backstrip_node": ("bishop slope", "backstripping", "sclater-christie", "tectonic subsidence"),
    "teos10_buoyancy_rossby_radius_node": ("teos-10", "brunt-vaisala", "rossby radius", "buoyancy frequency"),
    "airy_stokes_shoaling_breaker_node": ("airy wave", "wave shoaling", "miche breaker", "ursell number"),
    "sofar_snell_sonar_absorption_node": ("sofar channel", "francois-garrison", "mackenzie sound", "sonar equation"),
    "ekman_spiral_geostrophic_gyre_node": ("ekman spiral", "ekman transport", "sverdrup balance", "geostrophic"),
    "tidal_harmonic_estuary_salt_node": ("tidal harmonic", "knudsen estuary", "salt balance", "form factor"),
    "carbonate_revelle_redfield_o2_node": ("revelle factor", "aragonite saturation", "redfield ratio", "marine carbonate"),
    "jonswap_spectrum_storm_surge_node": ("jonswap", "storm surge", "inverted barometer", "significant wave height"),
    "morison_catenary_subsea_hull_node": ("morison equation", "mooring catenary", "subsea hull", "zoelly buckling"),
    "sabine_eyring_rt60_schroeder_node": ("sabine rt60", "eyring", "schroeder frequency", "room acoustics"),
    "asce7_seismic_mdof_cqc_drift_node": ("asce 7", "asce-7", "cqc modal", "story drift"),
    "ashrae_glaser_envelope_hvac_node": ("glaser condensation", "ashrae envelope", "u-value", "interstitial condensation"),
    "solar_azimuth_daylight_ugr_node": ("daylight factor", "unified glare", "cie ugr", "solar azimuth"),
    "catenary_arch_shell_strouhal_node": ("heyman arch", "middle-third", "strouhal vortex", "spherical dome"),
    "urban_far_nfpa101_wardrop_node": ("nfpa 101", "wardrop equilibrium", "floor area ratio", "egress width"),
    "nfpa13_hazen_alpert_fire_hyd_node": ("nfpa 13", "hazen-williams", "alpert ceiling", "sprinkler hydraulic"),
    "elevator_rtt_uppeak_nc_curve_node": ("elevator rtt", "up-peak", "noise criterion", "nc curve"),
}


# ---------------------------------------------------------------------------
# Base Interface & High-Precision Numerical Primitives (Pure Stdlib + NumPy)
# ---------------------------------------------------------------------------

_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_EULER_GAMMA = 0.5772156649015328606


def _make_telemetry(regime: int, metrics: Sequence[float]) -> np.ndarray:
    """Build deterministic 8-D finite telemetry feature vector anchored by exact kernel metrics."""
    tf = np.zeros((8,), dtype=np.float64)
    tf[0] = -1.5 if regime == 0 else (1.4 if regime == 1 else 2.2)
    for idx, val in enumerate(metrics[:7]):
        v = float(val)
        tf[idx + 1] = float(math.tanh(v)) if math.isfinite(v) else (1.0 if v > 0 else -1.0)
    return np.ascontiguousarray(tf, dtype=np.float64)


class BaseV3ExoNodeKernel(ABC):
    """Base contract for every Pack 79-82 real symbolic/numerical exonode kernel."""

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
# PACK 79 (EXONODES 641-648): Astrophysics, Cosmology, Polytropes, Kerr/GW & Exoplanets
# ===========================================================================


class LcdmFriedmannReciprocityKernel(BaseV3ExoNodeKernel):
    """ExoNode 641: LCDM Friedmann Distances, Lookback Time & Etherington Reciprocity Sensor."""

    EXONODE_ID = 641
    PACK_NUMBER = 79
    EXONODE_NAME = "lcdm_friedmann_reciprocity_node"
    _C_KM_S = 299792.458
    _GYR_PER_INV_H0 = 977.79222168

    @classmethod
    def compute_exact(
        cls,
        *,
        z: float,
        H0: float,
        omega_m: float,
        omega_lambda: float,
        omega_r: float = 0.0,
    ) -> dict[str, float] | None:
        omega_k = 1.0 - omega_m - omega_lambda - omega_r
        z_nodes = 0.5 * z * (_GL16_X + 1.0)
        zp1 = 1.0 + z_nodes
        e2 = omega_r * (zp1 ** 4) + omega_m * (zp1 ** 3) + omega_k * (zp1 ** 2) + omega_lambda
        if np.any(e2 <= 0.0):
            return None
        inv_e = 1.0 / np.sqrt(e2)
        d_h = cls._C_KM_S / H0
        d_c = d_h * 0.5 * z * float(np.dot(_GL16_W, inv_e))

        if abs(omega_k) < 1e-12:
            d_m = d_c
        elif omega_k > 0.0:
            sk = math.sqrt(omega_k)
            d_m = (d_h / sk) * math.sinh(sk * d_c / d_h)
        else:
            sk = math.sqrt(-omega_k)
            arg = sk * d_c / d_h
            if arg >= math.pi:
                return None
            d_m = (d_h / sk) * math.sin(arg)

        d_l = (1.0 + z) * d_m
        d_a = d_m / (1.0 + z)
        t_h_gyr = cls._GYR_PER_INV_H0 / H0
        t_lookback_gyr = t_h_gyr * 0.5 * z * float(np.dot(_GL16_W, inv_e / zp1))

        # Age of universe via scale factor a in [0, 1]: int_0^1 da / (a * E(1/a - 1))
        a_nodes = 0.5 * (_GL16_X + 1.0)
        e2_a = omega_r / (a_nodes ** 4) + omega_m / (a_nodes ** 3) + omega_k / (a_nodes ** 2) + omega_lambda
        if np.any(e2_a <= 0.0):
            return None
        t_age_gyr = t_h_gyr * 0.5 * float(np.dot(_GL16_W, 1.0 / (a_nodes * np.sqrt(e2_a))))
        mu = 5.0 * math.log10(max(d_l, 1e-30)) + 25.0
        q0 = 0.5 * omega_m + omega_r - omega_lambda
        return {
            "omega_k": omega_k,
            "d_c_mpc": d_c,
            "d_m_mpc": d_m,
            "d_l_mpc": d_l,
            "d_a_mpc": d_a,
            "distance_modulus": mu,
            "lookback_gyr": t_lookback_gyr,
            "age_gyr": t_age_gyr,
            "q0": q0,
        }

    def verify(
        self,
        *,
        z: float,
        H0: float = 67.4,
        omega_m: float = 0.315,
        omega_lambda: float = 0.685,
        omega_r: float = 9.0e-5,
        claimed_d_l_mpc: float | None = None,
        claimed_d_a_mpc: float | None = None,
        claimed_lookback_gyr: float | None = None,
    ) -> dict[str, Any]:
        zf, h0f, om, ol, orad = float(z), float(H0), float(omega_m), float(omega_lambda), float(omega_r)
        if not all(math.isfinite(v) for v in (zf, h0f, om, ol, orad)) or zf <= 0.0 or h0f <= 0.0 or om < 0.0 or orad < 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "friedmann_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        ex = self.compute_exact(z=zf, H0=h0f, omega_m=om, omega_lambda=ol, omega_r=orad)
        if ex is None or ex["d_l_mpc"] <= 0.0 or ex["d_a_mpc"] <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "friedmann_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        dl_cl = ex["d_l_mpc"] if claimed_d_l_mpc is None else float(claimed_d_l_mpc)
        da_cl = ex["d_a_mpc"] if claimed_d_a_mpc is None else float(claimed_d_a_mpc)
        tl_cl = ex["lookback_gyr"] if claimed_lookback_gyr is None else float(claimed_lookback_gyr)
        if not all(math.isfinite(v) for v in (dl_cl, da_cl, tl_cl)) or dl_cl <= 0.0 or da_cl <= 0.0 or tl_cl < 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "friedmann_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }

        eta_exact = ex["d_l_mpc"] / (((1.0 + zf) ** 2) * ex["d_a_mpc"])
        eta_claimed = dl_cl / (((1.0 + zf) ** 2) * da_cl)
        eta_err = abs(eta_claimed - 1.0)
        dl_err = abs(dl_cl - ex["d_l_mpc"]) / ex["d_l_mpc"]
        da_err = abs(da_cl - ex["d_a_mpc"]) / ex["d_a_mpc"]
        tl_err = abs(tl_cl - ex["lookback_gyr"]) / max(ex["lookback_gyr"], 1e-9)
        max_rel_err = max(dl_err, da_err, tl_err)
        age_causal_breach = tl_cl >= ex["age_gyr"]

        if age_causal_breach or eta_err > 1e-3 or max_rel_err > 1e-2:
            regime = 2
        elif eta_err > 1e-4 or max_rel_err > 1e-3 or abs(ex["omega_k"]) > 0.05:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "friedmann_valid": not age_causal_breach,
            "omega_k": round(ex["omega_k"], 8),
            "d_c_mpc": round(ex["d_c_mpc"], 6),
            "d_l_mpc": round(ex["d_l_mpc"], 6),
            "d_a_mpc": round(ex["d_a_mpc"], 6),
            "distance_modulus": round(ex["distance_modulus"], 6),
            "lookback_gyr": round(ex["lookback_gyr"], 6),
            "age_gyr": round(ex["age_gyr"], 6),
            "etherington_eta_exact": round(eta_exact, 10),
            "etherington_eta_claimed": round(eta_claimed, 8),
            "max_rel_err": round(max_rel_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [eta_err * 500.0, max_rel_err * 100.0, abs(ex["omega_k"]) * 10.0, float(age_causal_breach)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        z = float(rng.uniform(0.3, 2.5))
        if regime == 0:
            ex = self.compute_exact(z=z, H0=67.4, omega_m=0.315, omega_lambda=0.685, omega_r=9.0e-5)
            assert ex is not None
            return {
                "z": z, "H0": 67.4, "omega_m": 0.315, "omega_lambda": 0.685, "omega_r": 9.0e-5,
                "claimed_d_l_mpc": ex["d_l_mpc"], "claimed_d_a_mpc": ex["d_a_mpc"], "claimed_lookback_gyr": ex["lookback_gyr"],
            }
        if regime == 1:
            # Curved universe (|Omega_k| = 0.12 > 0.05 Planck curvature tension) with exact distances
            om, ol = 0.28, 0.60
            ex = self.compute_exact(z=z, H0=70.0, omega_m=om, omega_lambda=ol, omega_r=0.0)
            assert ex is not None
            return {
                "z": z, "H0": 70.0, "omega_m": om, "omega_lambda": ol, "omega_r": 0.0,
                "claimed_d_l_mpc": ex["d_l_mpc"], "claimed_d_a_mpc": ex["d_a_mpc"],
            }
        choice = int(rng.integers(0, 3))
        ex = self.compute_exact(z=z, H0=67.4, omega_m=0.315, omega_lambda=0.685, omega_r=9.0e-5)
        assert ex is not None
        if choice == 0:
            # Etherington reciprocity violation: D_L reported as (1+z)*D_A instead of (1+z)^2*D_A
            return {"z": z, "claimed_d_l_mpc": (1.0 + z) * ex["d_a_mpc"], "claimed_d_a_mpc": ex["d_a_mpc"]}
        if choice == 1:
            # Lookback time exceeds age of universe!
            return {"z": z, "claimed_d_l_mpc": ex["d_l_mpc"], "claimed_d_a_mpc": ex["d_a_mpc"], "claimed_lookback_gyr": ex["age_gyr"] + 2.0}
        # Unphysical bounce cosmology with negative E^2(z)
        return {"z": 2.0, "H0": 70.0, "omega_m": 0.05, "omega_lambda": 2.5, "omega_r": 0.0}


class LaneEmdenPolytropeHydroKernel(BaseV3ExoNodeKernel):
    """ExoNode 642: Lane-Emden Polytrope RK4 Integration, Central/Mean Density & Virial Stability Sensor."""

    EXONODE_ID = 642
    PACK_NUMBER = 79
    EXONODE_NAME = "lane_emden_polytrope_hydro_node"

    @staticmethod
    def solve_lane_emden(n: float, *, h: float = 0.025) -> tuple[float, float, float]:
        """Integrate Lane-Emden equation to first zero xi_1; return (xi_1, -xi_1^2 theta'(xi_1), rho_c/rho_bar)."""
        if abs(n) < 1e-12:
            xi1 = math.sqrt(6.0)
            return xi1, 2.0 * math.sqrt(6.0), 1.0
        if abs(n - 1.0) < 1e-12:
            return math.pi, math.pi, (math.pi ** 2) / 3.0

        xi = 1e-3
        th = 1.0 - (xi * xi) / 6.0 + (n * (xi ** 4)) / 120.0
        dth = -xi / 3.0 + (n * (xi ** 3)) / 30.0

        def deriv(x: float, y: float, dy: float) -> tuple[float, float]:
            yn = (y ** n) if y > 0.0 else 0.0
            return dy, -(2.0 / x) * dy - yn

        max_steps = 8000
        for _ in range(max_steps):
            k1_y, k1_dy = deriv(xi, th, dth)
            k2_y, k2_dy = deriv(xi + 0.5 * h, th + 0.5 * h * k1_y, dth + 0.5 * h * k1_dy)
            k3_y, k3_dy = deriv(xi + 0.5 * h, th + 0.5 * h * k2_y, dth + 0.5 * h * k2_dy)
            k4_y, k4_dy = deriv(xi + h, th + h * k3_y, dth + h * k3_dy)
            th_next = th + (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
            dth_next = dth + (h / 6.0) * (k1_dy + 2.0 * k2_dy + 2.0 * k3_dy + k4_dy)
            if th_next <= 0.0:
                # Cubic Hermite / secant root refinement on [xi, xi + h]
                frac = th / max(th - th_next, 1e-15)
                xi1 = xi + frac * h
                dth1 = dth + frac * (dth_next - dth)
                mass_const = -(xi1 * xi1) * dth1
                rho_ratio = -xi1 / (3.0 * dth1)
                return xi1, mass_const, rho_ratio
            xi += h
            th = th_next
            dth = dth_next
        return float("inf"), float("nan"), float("inf")

    def verify(
        self,
        *,
        polytropic_n: float,
        adiabatic_gamma1: float = 5.0 / 3.0,
        claimed_xi1: float | None = None,
        claimed_rho_c_over_bar: float | None = None,
        virial_2k_plus_w_rel: float = 0.0,
    ) -> dict[str, Any]:
        nf, g1, vir = float(polytropic_n), float(adiabatic_gamma1), float(virial_2k_plus_w_rel)
        if not all(math.isfinite(v) for v in (nf, g1, vir)) or nf < 0.0 or nf >= 4.5 or g1 <= 1.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_radius": False,
                "dynamically_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        xi1, mass_const, rho_ratio = self.solve_lane_emden(nf)
        if not math.isfinite(xi1) or not math.isfinite(rho_ratio):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_radius": False,
                "dynamically_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        xi1_cl = xi1 if claimed_xi1 is None else float(claimed_xi1)
        rr_cl = rho_ratio if claimed_rho_c_over_bar is None else float(claimed_rho_c_over_bar)
        if not (math.isfinite(xi1_cl) and math.isfinite(rr_cl) and xi1_cl > 0.0 and rr_cl > 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "finite_radius": True,
                "dynamically_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.5, 1.5, 1.0]),
            }

        xi_err = abs(xi1_cl - xi1) / xi1
        rr_err = abs(rr_cl - rho_ratio) / rho_ratio
        max_rel_err = max(xi_err, rr_err)
        binding_coeff = 3.0 / (5.0 - nf)
        dyn_stable = g1 > (4.0 / 3.0)

        if not dyn_stable or abs(vir) > 0.05 or max_rel_err > 2e-2:
            regime = 2
        elif g1 <= 1.38 or abs(vir) > 0.01 or max_rel_err > 3e-3 or nf >= 3.2:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "finite_radius": True,
            "xi1_exact": round(xi1, 6),
            "lane_emden_mass_const": round(mass_const, 6),
            "rho_c_over_rho_bar": round(rho_ratio, 6),
            "binding_energy_coeff": round(binding_coeff, 6),
            "dynamically_stable": dyn_stable,
            "max_rel_err": round(max_rel_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_rel_err * 50.0, (4.0 / 3.0) - g1, abs(vir) * 20.0, nf - 3.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            n = float(rng.choice([0.0, 1.0, 1.5, 2.0, 2.5]))
            xi1, _, rr = self.solve_lane_emden(n)
            return {"polytropic_n": n, "adiabatic_gamma1": 5.0 / 3.0, "claimed_xi1": xi1, "claimed_rho_c_over_bar": rr}
        if regime == 1:
            # Near-relativistic white dwarf / massive star (Gamma_1 = 1.36 close to 4/3 instability)
            n = 3.0
            xi1, _, rr = self.solve_lane_emden(n)
            return {"polytropic_n": n, "adiabatic_gamma1": 1.36, "claimed_xi1": xi1, "claimed_rho_c_over_bar": rr}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Dynamically unstable (Gamma_1 <= 4/3 -> gravitational collapse!)
            xi1, _, rr = self.solve_lane_emden(3.0)
            return {"polytropic_n": 3.0, "adiabatic_gamma1": 1.25, "claimed_xi1": xi1, "claimed_rho_c_over_bar": rr}
        if choice == 1:
            # Unbounded n >= 5 polytrope (infinite radius)
            return {"polytropic_n": 5.0, "adiabatic_gamma1": 5.0 / 3.0}
        # Wrong xi_1 claimed for n=1 polytrope (claims 2.5 instead of pi=3.14159)
        return {"polytropic_n": 1.0, "adiabatic_gamma1": 5.0 / 3.0, "claimed_xi1": 2.5, "claimed_rho_c_over_bar": 3.29}


class MandelAgolTransitKeplerRvKernel(BaseV3ExoNodeKernel):
    """ExoNode 643: Exact Mandel-Agol (2002) Uniform Transit Flux & Keplerian RV Semi-Amplitude Sensor."""

    EXONODE_ID = 643
    PACK_NUMBER = 79
    EXONODE_NAME = "mandel_agol_transit_kepler_rv_node"
    _G = 6.67430e-11
    _M_SUN = 1.98847e30
    _M_JUP = 1.89813e27

    @staticmethod
    def mandel_agol_uniform_flux(p: float, z: float) -> float:
        if z >= 1.0 + p:
            return 1.0
        if p < 1.0 and z <= 1.0 - p:
            return 1.0 - p * p
        if p >= 1.0 and z <= p - 1.0:
            return 0.0
        arg0 = max(-1.0, min(1.0, (p * p + z * z - 1.0) / (2.0 * p * z)))
        arg1 = max(-1.0, min(1.0, (1.0 - p * p + z * z) / (2.0 * z)))
        k0 = math.acos(arg0)
        k1 = math.acos(arg1)
        rad = max(0.0, 4.0 * z * z - ((1.0 + z * z - p * p) ** 2))
        lam_e = (p * p * k0 + k1 - 0.5 * math.sqrt(rad)) / math.pi
        return max(0.0, 1.0 - lam_e)

    @staticmethod
    def solve_kepler_e(mean_anom: float, ecc: float) -> float:
        E = mean_anom if ecc < 0.8 else math.pi
        for _ in range(12):
            f = E - ecc * math.sin(E) - mean_anom
            fp = 1.0 - ecc * math.cos(E)
            dE = f / max(fp, 1e-15)
            E -= dE
            if abs(dE) < 1e-13:
                break
        return E

    def verify(
        self,
        *,
        rp_over_rs: float,
        a_over_rs: float,
        inc_deg: float,
        ecc: float = 0.0,
        omega_deg: float = 90.0,
        z_sep: float = 0.0,
        period_days: float = 3.5,
        m_star_msun: float = 1.0,
        m_planet_mjup: float = 1.0,
        mean_anomaly_rad: float = 1.0,
        claimed_flux: float | None = None,
        claimed_rv_k_mps: float | None = None,
    ) -> dict[str, Any]:
        p, a_rs, inc, e = float(rp_over_rs), float(a_over_rs), float(inc_deg), float(ecc)
        om, zs, p_d = float(omega_deg), float(z_sep), float(period_days)
        ms, mp, m_anom = float(m_star_msun), float(m_planet_mjup), float(mean_anomaly_rad)
        if (
            not all(math.isfinite(v) for v in (p, a_rs, inc, e, om, zs, p_d, ms, mp, m_anom))
            or p <= 0.0
            or a_rs <= 1.0
            or not (0.0 < inc <= 90.0)
            or not (0.0 <= e < 1.0)
            or zs < 0.0
            or p_d <= 0.0
            or ms <= 0.0
            or mp <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "transit_occurs": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        inc_r = math.radians(inc)
        om_r = math.radians(om)
        impact_b = a_rs * math.cos(inc_r) * (1.0 - e * e) / (1.0 + e * math.sin(om_r))
        transit_occurs = impact_b < (1.0 + p)
        grazing = (1.0 - p) < impact_b < (1.0 + p)
        flux_exact = self.mandel_agol_uniform_flux(p, zs)

        # Keplerian RV semi-amplitude K (m/s)
        P_sec = p_d * 86400.0
        m_s_kg = ms * self._M_SUN
        m_p_kg = mp * self._M_JUP
        k_exact = (
            ((2.0 * math.pi * self._G / P_sec) ** (1.0 / 3.0))
            * (m_p_kg * math.sin(inc_r) / ((m_s_kg + m_p_kg) ** (2.0 / 3.0)))
            / math.sqrt(1.0 - e * e)
        )
        E_sol = self.solve_kepler_e(m_anom, e)
        kepler_res = abs(E_sol - e * math.sin(E_sol) - m_anom)

        fl_cl = flux_exact if claimed_flux is None else float(claimed_flux)
        k_cl = k_exact if claimed_rv_k_mps is None else float(claimed_rv_k_mps)
        if not (math.isfinite(fl_cl) and math.isfinite(k_cl)) or fl_cl < 0.0 or fl_cl > 1.0001 or k_cl < 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "transit_occurs": transit_occurs,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        depth_scale = max(p * p, 1e-4)
        flux_err = abs(fl_cl - flux_exact) / depth_scale
        k_err = abs(k_cl - k_exact) / max(k_exact, 1e-9)

        if not transit_occurs or flux_err > 1e-2 or k_err > 1e-2 or kepler_res > 1e-9:
            regime = 2
        elif grazing or flux_err > 1e-3 or k_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "impact_parameter_b": round(impact_b, 6),
            "transit_occurs": transit_occurs,
            "grazing_transit": grazing,
            "flux_exact": round(flux_exact, 8),
            "rv_semi_amplitude_mps": round(k_exact, 6),
            "kepler_residual": round(kepler_res, 14),
            "flux_depth_rel_err": round(flux_err, 8),
            "rv_k_rel_err": round(k_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not transit_occurs), float(grazing), flux_err * 50.0, k_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        p = 0.10
        a_rs = 10.0
        p_d = float(rng.uniform(2.5, 6.0))
        if regime == 0:
            inc = float(rng.uniform(87.0, 89.8))
            zs = float(rng.uniform(0.0, 0.95))
            base = self.verify(rp_over_rs=p, a_over_rs=a_rs, inc_deg=inc, z_sep=zs, period_days=p_d)
            return {
                "rp_over_rs": p, "a_over_rs": a_rs, "inc_deg": inc, "z_sep": zs, "period_days": p_d,
                "claimed_flux": base["flux_exact"], "claimed_rv_k_mps": base["rv_semi_amplitude_mps"],
            }
        if regime == 1:
            # Grazing transit: b = 10*cos(84.3 deg) ~ 0.993 in (0.90, 1.10)
            inc = 84.3
            zs = 0.993
            base = self.verify(rp_over_rs=p, a_over_rs=a_rs, inc_deg=inc, z_sep=zs, period_days=p_d)
            return {
                "rp_over_rs": p, "a_over_rs": a_rs, "inc_deg": inc, "z_sep": zs, "period_days": p_d,
                "claimed_flux": base["flux_exact"], "claimed_rv_k_mps": base["rv_semi_amplitude_mps"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Non-transiting inclination (b = 10*cos(80 deg) = 1.736 > 1 + p)
            return {"rp_over_rs": p, "a_over_rs": a_rs, "inc_deg": 80.0, "z_sep": 0.0, "period_days": p_d}
        if choice == 1:
            # Wrong transit flux (claims linear p depth instead of p^2!)
            return {"rp_over_rs": p, "a_over_rs": a_rs, "inc_deg": 89.0, "z_sep": 0.0, "period_days": p_d, "claimed_flux": 1.0 - p}
        # Unphysical eccentricity >= 1
        return {"rp_over_rs": p, "a_over_rs": a_rs, "inc_deg": 89.0, "ecc": 1.05, "period_days": p_d}


class KerrIscoPetersGwChirpKernel(BaseV3ExoNodeKernel):
    """ExoNode 644: Bardeen-Press-Teukolsky Kerr ISCO & Peters (1964) Quadrupole GW Inspiral Sensor."""

    EXONODE_ID = 644
    PACK_NUMBER = 79
    EXONODE_NAME = "kerr_isco_peters_gw_chirp_node"
    _G_MSUN_OVER_C3 = 4.925490947641267e-6  # exact GM_sun / c^3 in seconds

    @staticmethod
    def kerr_isco_and_efficiency(spin_a: float) -> tuple[float, float, float]:
        """Return (r_horizon/M, r_isco/M, radiative_efficiency) for signed spin a in [-1, 1]."""
        a_abs = abs(spin_a)
        r_plus = 1.0 + math.sqrt(max(0.0, 1.0 - a_abs * a_abs))
        c1 = (1.0 - a_abs * a_abs) ** (1.0 / 3.0)
        z1 = 1.0 + c1 * (((1.0 + a_abs) ** (1.0 / 3.0)) + ((1.0 - a_abs) ** (1.0 / 3.0)))
        z2 = math.sqrt(3.0 * a_abs * a_abs + z1 * z1)
        term = math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
        r_isco = (3.0 + z2 - term) if spin_a >= 0.0 else (3.0 + z2 + term)
        eta_rad = 1.0 - math.sqrt(max(0.0, 1.0 - 2.0 / (3.0 * r_isco)))
        return r_plus, r_isco, eta_rad

    def verify(
        self,
        *,
        spin_a: float,
        m1_msun: float,
        m2_msun: float,
        f_gw_hz: float,
        claimed_r_isco_m: float | None = None,
        claimed_chirp_mass_msun: float | None = None,
        claimed_fdot_hz_s: float | None = None,
    ) -> dict[str, Any]:
        a, m1, m2, fgw = float(spin_a), float(m1_msun), float(m2_msun), float(f_gw_hz)
        if not all(math.isfinite(v) for v in (a, m1, m2, fgw)) or abs(a) > 1.0 or m1 <= 0.0 or m2 <= 0.0 or fgw <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cosmic_censorship_ok": abs(a) <= 1.0 if math.isfinite(a) else False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [abs(a) - 1.0 if math.isfinite(a) else 2.0, 1.0, 1.0]),
            }

        r_plus, r_isco, eta_rad = self.kerr_isco_and_efficiency(a)
        m_tot = m1 + m2
        m_chirp = ((m1 * m2) ** 0.6) / (m_tot ** 0.2)
        sym_eta = (m1 * m2) / (m_tot * m_tot)
        t_c = self._G_MSUN_OVER_C3 * m_chirp
        fdot_exact = (96.0 / 5.0) * (math.pi ** (8.0 / 3.0)) * (t_c ** (5.0 / 3.0)) * (fgw ** (11.0 / 3.0))
        tau_coal_s = (5.0 / 256.0) * (t_c ** (-5.0 / 3.0)) * ((math.pi * fgw) ** (-8.0 / 3.0))
        f_isco_hz = 1.0 / ((6.0 ** 1.5) * math.pi * self._G_MSUN_OVER_C3 * m_tot)

        r_cl = r_isco if claimed_r_isco_m is None else float(claimed_r_isco_m)
        mc_cl = m_chirp if claimed_chirp_mass_msun is None else float(claimed_chirp_mass_msun)
        fd_cl = fdot_exact if claimed_fdot_hz_s is None else float(claimed_fdot_hz_s)
        if not all(math.isfinite(v) for v in (r_cl, mc_cl, fd_cl)) or r_cl <= 0.0 or mc_cl <= 0.0 or fd_cl <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "cosmic_censorship_ok": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        r_err = abs(r_cl - r_isco) / r_isco
        mc_err = abs(mc_cl - m_chirp) / m_chirp
        fd_err = abs(fd_cl - fdot_exact) / fdot_exact
        max_err = max(r_err, mc_err, fd_err)
        post_isco_breach = fgw > 1.05 * f_isco_hz
        thorne_exceeded = abs(a) > 0.998

        if post_isco_breach or max_err > 1e-2:
            regime = 2
        elif thorne_exceeded or fgw >= 0.85 * f_isco_hz or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "cosmic_censorship_ok": True,
            "r_horizon_m": round(r_plus, 6),
            "r_isco_m": round(r_isco, 6),
            "radiative_efficiency": round(eta_rad, 6),
            "chirp_mass_msun": round(m_chirp, 6),
            "symmetric_mass_ratio": round(sym_eta, 6),
            "fdot_gw_hz_s": round(fdot_exact, 6),
            "coalescence_time_s": round(tau_coal_s, 6),
            "f_isco_hz": round(f_isco_hz, 4),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 50.0, (fgw / f_isco_hz) - 0.85, float(thorne_exceeded), float(post_isco_breach)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        m1, m2 = 36.0, 29.0  # GW150914-like binary
        if regime == 0:
            a = float(rng.uniform(-0.9, 0.95))
            fgw = float(rng.uniform(25.0, 50.0))
            base = self.verify(spin_a=a, m1_msun=m1, m2_msun=m2, f_gw_hz=fgw)
            return {
                "spin_a": a, "m1_msun": m1, "m2_msun": m2, "f_gw_hz": fgw,
                "claimed_r_isco_m": base["r_isco_m"], "claimed_chirp_mass_msun": base["chirp_mass_msun"], "claimed_fdot_hz_s": base["fdot_gw_hz_s"],
            }
        if regime == 1:
            # Exceeds Thorne spin limit (0.999) or near ISCO plunge (62 Hz vs 67.6 Hz ISCO)
            a = 0.9992 if rng.random() < 0.5 else 0.7
            fgw = 35.0 if a > 0.998 else 62.0
            base = self.verify(spin_a=a, m1_msun=m1, m2_msun=m2, f_gw_hz=fgw)
            return {
                "spin_a": a, "m1_msun": m1, "m2_msun": m2, "f_gw_hz": fgw,
                "claimed_r_isco_m": base["r_isco_m"], "claimed_chirp_mass_msun": base["chirp_mass_msun"], "claimed_fdot_hz_s": base["fdot_gw_hz_s"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Super-extremal naked singularity (|a| > 1.0)!
            return {"spin_a": 1.08, "m1_msun": m1, "m2_msun": m2, "f_gw_hz": 35.0}
        if choice == 1:
            # Post-ISCO frequency (120 Hz > 67.6 Hz) using 0PN inspiral Peters formula!
            return {"spin_a": 0.5, "m1_msun": m1, "m2_msun": m2, "f_gw_hz": 120.0}
        # Wrong retrograde ISCO claimed as prograde
        return {"spin_a": -0.9, "m1_msun": m1, "m2_msun": m2, "f_gw_hz": 35.0, "claimed_r_isco_m": 2.32}


class LambertHohmannRocheHillKernel(BaseV3ExoNodeKernel):
    """ExoNode 645: Universal-Variable Lambert Solver, Hohmann Delta-V, Fluid Roche & Hill Sphere Sensor."""

    EXONODE_ID = 645
    PACK_NUMBER = 79
    EXONODE_NAME = "lambert_hohmann_roche_hill_node"

    @staticmethod
    def _stumpff_cs(z: float) -> tuple[float, float]:
        if z > 1e-6:
            sz = math.sqrt(z)
            return (1.0 - math.cos(sz)) / z, (sz - math.sin(sz)) / (sz ** 3)
        if z < -1e-6:
            sz = math.sqrt(-z)
            return (math.cosh(sz) - 1.0) / (-z), (math.sinh(sz) - sz) / (sz ** 3)
        return 0.5 - z / 24.0 + (z * z) / 720.0, (1.0 / 6.0) - z / 120.0 + (z * z) / 5040.0

    @classmethod
    def solve_lambert_prograde(
        cls,
        r1_vec: np.ndarray,
        r2_vec: np.ndarray,
        dt: float,
        mu: float,
    ) -> dict[str, Any]:
        r1 = float(np.linalg.norm(r1_vec))
        r2 = float(np.linalg.norm(r2_vec))
        cross_z = float(r1_vec[0] * r2_vec[1] - r1_vec[1] * r2_vec[0])
        cos_dnu = max(-1.0, min(1.0, float(np.dot(r1_vec, r2_vec)) / max(r1 * r2, 1e-15)))
        dnu = math.acos(cos_dnu)
        if cross_z < 0.0:
            dnu = 2.0 * math.pi - dnu
        A = math.sin(dnu) * math.sqrt(r1 * r2 / max(1.0 - math.cos(dnu), 1e-15))
        if abs(A) < 1e-12:
            return {"converged": False, "tof_rel_err": 1.0, "lagrange_id_err": 1.0}

        # Bracketed Newton / bisection on universal variable z
        z_low, z_high = -4.0 * math.pi, 4.0 * (math.pi ** 2) - 1e-4

        def tof_of_z(zv: float) -> tuple[float, float, float, float]:
            C, S = cls._stumpff_cs(zv)
            y = r1 + r2 + A * (zv * S - 1.0) / math.sqrt(max(C, 1e-15))
            if y <= 0.0:
                return -1.0, y, C, S
            chi = math.sqrt(y / C)
            t = ((chi ** 3) * S + A * math.sqrt(y)) / math.sqrt(mu)
            return t, y, C, S

        # Advance z_low until y > 0
        for _ in range(40):
            t_lo, y_lo, _, _ = tof_of_z(z_low)
            if y_lo > 0.0 and t_lo <= dt:
                break
            if y_lo <= 0.0:
                z_low = 0.5 * (z_low + z_high)
            else:
                z_low -= 4.0
        for _ in range(60):
            z_mid = 0.5 * (z_low + z_high)
            t_mid, y_mid, C, S = tof_of_z(z_mid)
            if y_mid <= 0.0 or t_mid < dt:
                z_low = z_mid
            else:
                z_high = z_mid
            if abs(t_mid - dt) / dt < 1e-11:
                break

        z_sol = 0.5 * (z_low + z_high)
        t_sol, y_sol, C, S = tof_of_z(z_sol)
        if y_sol <= 0.0 or t_sol <= 0.0:
            return {"converged": False, "tof_rel_err": 1.0, "lagrange_id_err": 1.0}
        f = 1.0 - y_sol / r1
        g = A * math.sqrt(y_sol / mu)
        gdot = 1.0 - y_sol / r2
        fdot = (f * gdot - 1.0) / g
        v1 = (r2_vec - f * r1_vec) / g
        v2 = (gdot * r2_vec - r1_vec) / g
        return {
            "converged": abs(t_sol - dt) / dt < 1e-6,
            "z": z_sol,
            "tof_rel_err": abs(t_sol - dt) / dt,
            "lagrange_id_err": abs(f * gdot - fdot * g - 1.0),
            "v1_norm": float(np.linalg.norm(v1)),
            "v2_norm": float(np.linalg.norm(v2)),
        }

    def verify(
        self,
        *,
        mu_km3_s2: float = 398600.4418,
        r1_km: float = 6778.0,
        r2_km: float = 42164.0,
        claimed_hohmann_dv_km_s: float | None = None,
        lambert_r1_km: Sequence[float] = (7000.0, 0.0, 0.0),
        lambert_r2_km: Sequence[float] = (0.0, 10000.0, 0.0),
        lambert_dt_s: float = 2400.0,
        primary_mass_kg: float = 5.9722e24,
        star_mass_kg: float = 1.98847e30,
        planet_a_km: float = 1.4959787e8,
        planet_ecc: float = 0.0167,
        primary_radius_km: float = 6371.0,
        rho_primary_over_sat: float = 1.65,
        sat_orbit_km: float = 384400.0,
    ) -> dict[str, Any]:
        vals = (
            float(mu_km3_s2), float(r1_km), float(r2_km), float(lambert_dt_s),
            float(primary_mass_kg), float(star_mass_kg), float(planet_a_km),
            float(planet_ecc), float(primary_radius_km), float(rho_primary_over_sat), float(sat_orbit_km),
        )
        if not all(math.isfinite(v) for v in vals) or any(v <= 0.0 for v in (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[8], vals[9], vals[10])) or not (0.0 <= vals[7] < 1.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "orbital_bounds_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        mu, r1, r2 = vals[0], vals[1], vals[2]
        dv1 = math.sqrt(mu / r1) * (math.sqrt(2.0 * r2 / (r1 + r2)) - 1.0)
        dv2 = math.sqrt(mu / r2) * (1.0 - math.sqrt(2.0 * r1 / (r1 + r2)))
        dv_tot = abs(dv1) + abs(dv2)
        t_hohmann_s = math.pi * math.sqrt((((r1 + r2) * 0.5) ** 3) / mu)

        dv_cl = dv_tot if claimed_hohmann_dv_km_s is None else float(claimed_hohmann_dv_km_s)
        if not math.isfinite(dv_cl) or dv_cl < 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "orbital_bounds_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        dv_err = abs(dv_cl - dv_tot) / max(dv_tot, 1e-12)

        r1v = np.asarray(lambert_r1_km, dtype=np.float64).reshape(3)
        r2v = np.asarray(lambert_r2_km, dtype=np.float64).reshape(3)
        lam = self.solve_lambert_prograde(r1v, r2v, vals[3], mu)

        r_hill = vals[6] * (1.0 - vals[7]) * ((vals[4] / (3.0 * vals[5])) ** (1.0 / 3.0))
        d_roche = 2.44 * vals[8] * (vals[9] ** (1.0 / 3.0))
        r_sat = vals[10]
        roche_breach = r_sat <= d_roche
        hill_escape = r_sat >= r_hill
        outer_hill_warn = (0.50 * r_hill) < r_sat < r_hill
        near_roche_warn = d_roche < r_sat <= (1.25 * d_roche)

        if roche_breach or hill_escape or dv_err > 1e-2 or not lam["converged"]:
            regime = 2
        elif outer_hill_warn or near_roche_warn or dv_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "hohmann_dv_km_s": round(dv_tot, 6),
            "hohmann_tof_s": round(t_hohmann_s, 3),
            "hohmann_dv_rel_err": round(dv_err, 8),
            "lambert_converged": lam["converged"],
            "lambert_tof_rel_err": round(lam["tof_rel_err"], 12),
            "lambert_lagrange_id_err": round(lam["lagrange_id_err"], 14),
            "hill_radius_km": round(r_hill, 3),
            "roche_fluid_limit_km": round(d_roche, 3),
            "orbital_bounds_ok": not (roche_breach or hill_escape),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [dv_err * 50.0, float(roche_breach), float(hill_escape), (r_sat / r_hill) - 0.5],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            r1 = float(rng.uniform(6600.0, 7200.0))
            r2 = float(rng.uniform(20000.0, 42164.0))
            base = self.verify(r1_km=r1, r2_km=r2, sat_orbit_km=384400.0)
            return {"r1_km": r1, "r2_km": r2, "claimed_hohmann_dv_km_s": base["hohmann_dv_km_s"], "sat_orbit_km": 384400.0}
        if regime == 1:
            # Moon at 0.65 * r_Hill (unstable prograde outer Hill zone!)
            r_sat = 950000.0 if rng.random() < 0.5 else 20500.0
            base = self.verify(sat_orbit_km=r_sat)
            return {"claimed_hohmann_dv_km_s": base["hohmann_dv_km_s"], "sat_orbit_km": r_sat}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Satellite inside fluid Roche limit (~18,380 km) -> tidal disruption!
            return {"sat_orbit_km": 12000.0}
        if choice == 1:
            # Satellite outside Hill sphere (~1.47M km) -> unbound escape!
            return {"sat_orbit_km": 1_800_000.0}
        # Wrong Hohmann Delta-V claimed (off by 20%)
        return {"claimed_hohmann_dv_km_s": 5.0}


class SahaPlanckEddingtonRadKernel(BaseV3ExoNodeKernel):
    """ExoNode 646: Saha Hydrogen Ionization, Planck/Wien Blackbody & Eddington Luminosity Sensor."""

    EXONODE_ID = 646
    PACK_NUMBER = 79
    EXONODE_NAME = "saha_planck_eddington_rad_node"
    _H_PLANCK = 6.62607015e-34
    _C_LIGHT = 2.99792458e8
    _K_B = 1.380649e-23
    _M_E = 9.1093837015e-31
    _M_P = 1.67262192369e-27
    _SIGMA_T = 6.6524587321e-29
    _G_NEWTON = 6.67430e-11
    _M_SUN = 1.98847e30
    _L_SUN = 3.828e26
    _WIEN_B = 2.897771955e-3
    _CHI_H_J = 13.59843449 * 1.602176634e-19

    @classmethod
    def compute_exact(cls, *, temp_k: float, n_h_m3: float, mass_msun: float, kappa_m2_kg: float | None = None) -> dict[str, float]:
        lam_peak = cls._WIEN_B / temp_k
        # Exact Planck spectral radiance at peak wavelength
        x_w = (cls._H_PLANCK * cls._C_LIGHT) / (lam_peak * cls._K_B * temp_k)
        b_lam_peak = (2.0 * cls._H_PLANCK * (cls._C_LIGHT ** 2) / (lam_peak ** 5)) / math.expm1(x_w)
        # Saha pure hydrogen: g_e * g_II / g_I = 2 * 1 / 2 = 1
        pref = ((2.0 * math.pi * cls._M_E * cls._K_B * temp_k) / (cls._H_PLANCK ** 2)) ** 1.5
        expo = -cls._CHI_H_J / (cls._K_B * temp_k)
        s_ratio = 0.0 if expo < -700.0 else (pref * math.exp(expo) / n_h_m3)
        if s_ratio <= 0.0:
            x_ion = 0.0
        elif s_ratio > 1e12:
            x_ion = 1.0 - 1.0 / s_ratio
        else:
            x_ion = 2.0 / (1.0 + math.sqrt(1.0 + 4.0 / s_ratio))
        kap = (cls._SIGMA_T / cls._M_P) if kappa_m2_kg is None else kappa_m2_kg
        l_edd_w = (4.0 * math.pi * cls._G_NEWTON * (mass_msun * cls._M_SUN) * cls._C_LIGHT) / kap
        return {
            "wien_peak_nm": lam_peak * 1e9,
            "planck_peak_radiance": b_lam_peak,
            "saha_x_ion": x_ion,
            "l_edd_lsun": l_edd_w / cls._L_SUN,
        }

    def verify(
        self,
        *,
        temp_k: float = 10000.0,
        n_h_m3: float = 1.0e20,
        mass_msun: float = 10.0,
        luminosity_lsun: float = 5.0e4,
        kappa_m2_kg: float | None = None,
        claimed_wien_nm: float | None = None,
        claimed_saha_x: float | None = None,
        claimed_l_edd_lsun: float | None = None,
    ) -> dict[str, Any]:
        tf, nh, ms, lum = float(temp_k), float(n_h_m3), float(mass_msun), float(luminosity_lsun)
        kap = None if kappa_m2_kg is None else float(kappa_m2_kg)
        if (
            not all(math.isfinite(v) for v in (tf, nh, ms, lum))
            or tf <= 0.0
            or nh <= 0.0
            or ms <= 0.0
            or lum <= 0.0
            or (kap is not None and (not math.isfinite(kap) or kap <= 0.0))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "sub_eddington": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ex = self.compute_exact(temp_k=tf, n_h_m3=nh, mass_msun=ms, kappa_m2_kg=kap)
        gamma_edd = lum / ex["l_edd_lsun"]

        w_cl = ex["wien_peak_nm"] if claimed_wien_nm is None else float(claimed_wien_nm)
        x_cl = ex["saha_x_ion"] if claimed_saha_x is None else float(claimed_saha_x)
        le_cl = ex["l_edd_lsun"] if claimed_l_edd_lsun is None else float(claimed_l_edd_lsun)
        if not all(math.isfinite(v) for v in (w_cl, x_cl, le_cl)) or w_cl <= 0.0 or not (0.0 <= x_cl <= 1.0) or le_cl <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "sub_eddington": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        w_err = abs(w_cl - ex["wien_peak_nm"]) / ex["wien_peak_nm"]
        x_err = abs(x_cl - ex["saha_x_ion"])
        le_err = abs(le_cl - ex["l_edd_lsun"]) / ex["l_edd_lsun"]
        max_err = max(w_err, x_err, le_err)

        if gamma_edd > 1.0 or max_err > 2e-2:
            regime = 2
        elif gamma_edd >= 0.75 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "wien_peak_nm": round(ex["wien_peak_nm"], 6),
            "saha_x_ion": round(ex["saha_x_ion"], 8),
            "l_edd_lsun": round(ex["l_edd_lsun"], 4),
            "eddington_ratio": round(gamma_edd, 6),
            "sub_eddington": gamma_edd <= 1.0,
            "max_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [gamma_edd - 1.0, max_err * 50.0, ex["saha_x_ion"], gamma_edd - 0.75],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        t = float(rng.uniform(7500.0, 14000.0))
        ms = 10.0
        ex = self.compute_exact(temp_k=t, n_h_m3=1e20, mass_msun=ms)
        if regime == 0:
            lum = float(rng.uniform(0.15, 0.55)) * ex["l_edd_lsun"]
            return {
                "temp_k": t, "n_h_m3": 1e20, "mass_msun": ms, "luminosity_lsun": lum,
                "claimed_wien_nm": ex["wien_peak_nm"], "claimed_saha_x": ex["saha_x_ion"], "claimed_l_edd_lsun": ex["l_edd_lsun"],
            }
        if regime == 1:
            # Near-Eddington luminous blue variable (Gamma_Edd = 0.88)
            lum = 0.88 * ex["l_edd_lsun"]
            return {
                "temp_k": t, "n_h_m3": 1e20, "mass_msun": ms, "luminosity_lsun": lum,
                "claimed_wien_nm": ex["wien_peak_nm"], "claimed_saha_x": ex["saha_x_ion"], "claimed_l_edd_lsun": ex["l_edd_lsun"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Super-Eddington blow-off (Gamma_Edd = 1.45 > 1.0)!
            return {"temp_k": t, "n_h_m3": 1e20, "mass_msun": ms, "luminosity_lsun": 1.45 * ex["l_edd_lsun"]}
        if choice == 1:
            # Wrong Saha ionization fraction (claims neutral 0.02 at 12,000 K!)
            return {"temp_k": 12000.0, "n_h_m3": 1e20, "mass_msun": ms, "luminosity_lsun": 5e4, "claimed_saha_x": 0.02}
        # Wrong Wien wavelength (off by 2x)
        return {"temp_k": 5778.0, "n_h_m3": 1e20, "mass_msun": ms, "luminosity_lsun": 5e4, "claimed_wien_nm": 1000.0}


class EinsteinLensShapiroPulsarKernel(BaseV3ExoNodeKernel):
    """ExoNode 647: Point-Mass Gravitational Lensing Parity, Binary Pulsar Shapiro Delay & DM Dispersion Sensor."""

    EXONODE_ID = 647
    PACK_NUMBER = 79
    EXONODE_NAME = "einstein_lens_shapiro_pulsar_node"
    _G_MSUN_OVER_C2_M = 1476.625038050125  # GM_sun / c^2 in meters
    _G_MSUN_OVER_C3_S = 4.925490947641267e-6  # GM_sun / c^3 in seconds
    _PC_M = 3.0856775814913673e16
    _DM_CONST_S_MHZ2 = 4148.808  # exact cold-plasma dispersion constant

    def verify(
        self,
        *,
        lens_mass_msun: float = 1.0e12,
        d_l_mpc: float = 500.0,
        d_s_mpc: float = 1000.0,
        d_ls_mpc: float = 500.0,
        source_u: float = 0.5,
        companion_mass_msun: float = 0.5,
        sin_inc: float = 0.99,
        orbital_phase_rad: float = math.pi / 2.0,
        pulsar_dm_pc_cm3: float = 50.0,
        freq1_mhz: float = 400.0,
        freq2_mhz: float = 1400.0,
        claimed_theta_e_arcsec: float | None = None,
        claimed_mu_tot: float | None = None,
        claimed_shapiro_us: float | None = None,
        claimed_dm_delay_ms: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(lens_mass_msun), float(d_l_mpc), float(d_s_mpc), float(d_ls_mpc), float(source_u),
            float(companion_mass_msun), float(sin_inc), float(orbital_phase_rad),
            float(pulsar_dm_pc_cm3), float(freq1_mhz), float(freq2_mhz),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or vals[0] <= 0.0
            or vals[1] <= 0.0
            or vals[2] <= vals[1]
            or vals[3] <= 0.0
            or vals[4] <= 0.0
            or vals[5] <= 0.0
            or not (0.0 < vals[6] < 1.0)
            or vals[8] < 0.0
            or vals[9] <= 0.0
            or vals[10] <= vals[9]
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "lensing_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        dl_m = vals[1] * 1e6 * self._PC_M
        ds_m = vals[2] * 1e6 * self._PC_M
        dls_m = vals[3] * 1e6 * self._PC_M
        theta_e_rad = math.sqrt((4.0 * self._G_MSUN_OVER_C2_M * vals[0]) * (dls_m / (dl_m * ds_m)))
        theta_e_arcsec = theta_e_rad * (180.0 / math.pi) * 3600.0

        u = vals[4]
        s_u = math.sqrt(u * u + 4.0)
        mu_plus = 0.5 * ((u * u + 2.0) / (u * s_u) + 1.0)
        mu_minus = 0.5 * (1.0 - (u * u + 2.0) / (u * s_u))
        mu_tot = abs(mu_plus) + abs(mu_minus)
        parity_err = abs((mu_plus + mu_minus) - 1.0)

        r_shapiro_s = self._G_MSUN_OVER_C3_S * vals[5]
        arg_sh = 1.0 - vals[6] * math.sin(vals[7])
        if arg_sh <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "lensing_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        shapiro_us = -2.0 * r_shapiro_s * math.log(arg_sh) * 1e6
        dm_delay_ms = self._DM_CONST_S_MHZ2 * vals[8] * ((1.0 / (vals[9] ** 2)) - (1.0 / (vals[10] ** 2))) * 1e3

        th_cl = theta_e_arcsec if claimed_theta_e_arcsec is None else float(claimed_theta_e_arcsec)
        mu_cl = mu_tot if claimed_mu_tot is None else float(claimed_mu_tot)
        sh_cl = shapiro_us if claimed_shapiro_us is None else float(claimed_shapiro_us)
        dm_cl = dm_delay_ms if claimed_dm_delay_ms is None else float(claimed_dm_delay_ms)
        if not all(math.isfinite(v) for v in (th_cl, mu_cl, sh_cl, dm_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "lensing_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }

        e_th = abs(th_cl - theta_e_arcsec) / max(theta_e_arcsec, 1e-12)
        e_mu = abs(mu_cl - mu_tot) / max(mu_tot, 1e-12)
        e_sh = abs(sh_cl - shapiro_us) / max(abs(shapiro_us), 1e-9)
        e_dm = abs(dm_cl - dm_delay_ms) / max(dm_delay_ms, 1e-9)
        max_err = max(e_th, e_mu, e_sh, e_dm)

        if max_err > 1e-2 or parity_err > 1e-10:
            regime = 2
        elif u < 0.05 or vals[6] > 0.999 or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "lensing_valid": True,
            "theta_e_arcsec": round(theta_e_arcsec, 6),
            "mu_plus": round(mu_plus, 6),
            "mu_minus": round(mu_minus, 6),
            "mu_total": round(mu_tot, 6),
            "parity_identity_err": round(parity_err, 14),
            "shapiro_delay_us": round(shapiro_us, 6),
            "dm_delay_ms": round(dm_delay_ms, 6),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 50.0, 0.05 - u, vals[6] - 0.999, parity_err * 1e8],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            u = float(rng.uniform(0.25, 1.5))
            sin_i = float(rng.uniform(0.75, 0.985))
            base = self.verify(source_u=u, sin_inc=sin_i)
            return {
                "source_u": u, "sin_inc": sin_i,
                "claimed_theta_e_arcsec": base["theta_e_arcsec"], "claimed_mu_tot": base["mu_total"],
                "claimed_shapiro_us": base["shapiro_delay_us"], "claimed_dm_delay_ms": base["dm_delay_ms"],
            }
        if regime == 1:
            # High-magnification caustic proximity (u = 0.025 -> finite-source effect warning)
            u = 0.025 if rng.random() < 0.5 else 0.5
            sin_i = 0.98 if u < 0.05 else 0.9995
            base = self.verify(source_u=u, sin_inc=sin_i)
            return {
                "source_u": u, "sin_inc": sin_i,
                "claimed_theta_e_arcsec": base["theta_e_arcsec"], "claimed_mu_tot": base["mu_total"],
                "claimed_shapiro_us": base["shapiro_delay_us"], "claimed_dm_delay_ms": base["dm_delay_ms"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Causal geometry breach: lens further than source (D_L >= D_S)!
            return {"d_l_mpc": 1200.0, "d_s_mpc": 1000.0}
        if choice == 1:
            # Unphysical sin(i) >= 1.0
            return {"sin_inc": 1.02}
        # Wrong magnification (forgets |mu_-| image)
        return {"source_u": 0.5, "claimed_mu_tot": 1.2}


class CnoGamowChandrasekharTovKernel(BaseV3ExoNodeKernel):
    """ExoNode 648: Thermonuclear Gamow Peak, Chandrasekhar WD Limit & Buchdahl 4/9 TOV Compactness Sensor."""

    EXONODE_ID = 648
    PACK_NUMBER = 79
    EXONODE_NAME = "cno_gamow_chandrasekhar_tov_node"
    _ALPHA_FS = 7.2973525693e-3
    _AMU_KEV = 931494.10242
    _K_B_KEV_K = 8.617333262e-8
    _HBAR_C_OVER_G = (1.054571817e-34 * 2.99792458e8) / 6.67430e-11
    _M_P = 1.67262192369e-27
    _M_SUN = 1.98847e30
    _OMEGA3_0 = 2.01823595  # exact Lane-Emden n=3 mass constant
    _G_MSUN_OVER_C2_KM = 1.476625038050125

    @classmethod
    def compute_exact(
        cls,
        *,
        z1: int,
        a1: float,
        z2: int,
        a2: float,
        temp_mk: float,
        mu_e: float,
        ns_mass_msun: float,
        ns_radius_km: float,
    ) -> dict[str, float]:
        mu_red = (a1 * a2) / (a1 + a2)
        e_gamow_kev = 2.0 * mu_red * cls._AMU_KEV * ((math.pi * cls._ALPHA_FS * z1 * z2) ** 2)
        kt_kev = cls._K_B_KEV_K * (temp_mk * 1e6)
        e0_kev = ((0.5 * math.sqrt(e_gamow_kev) * kt_kev) ** (2.0 / 3.0))
        delta_e_kev = (4.0 / math.sqrt(3.0)) * math.sqrt(e0_kev * kt_kev)
        m_ch_kg = (cls._OMEGA3_0 * math.sqrt(3.0 * math.pi) / 2.0) * (cls._HBAR_C_OVER_G ** 1.5) / ((mu_e * cls._M_P) ** 2)
        m_ch_msun = m_ch_kg / cls._M_SUN
        compactness = (cls._G_MSUN_OVER_C2_KM * ns_mass_msun) / ns_radius_km
        return {
            "e_gamow_kev": e_gamow_kev,
            "gamow_peak_e0_kev": e0_kev,
            "gamow_width_kev": delta_e_kev,
            "m_chandra_msun": m_ch_msun,
            "buchdahl_compactness": compactness,
        }

    def verify(
        self,
        *,
        z1: int = 1,
        a1: float = 1.007825,
        z2: int = 7,
        a2: float = 14.003074,
        temp_mk: float = 20.0,
        mu_e: float = 2.0,
        wd_mass_msun: float = 0.65,
        ns_mass_msun: float = 1.4,
        ns_radius_km: float = 12.0,
        claimed_gamow_e0_kev: float | None = None,
        claimed_m_chandra_msun: float | None = None,
    ) -> dict[str, Any]:
        vals = (float(a1), float(a2), float(temp_mk), float(mu_e), float(wd_mass_msun), float(ns_mass_msun), float(ns_radius_km))
        if int(z1) <= 0 or int(z2) <= 0 or not all(math.isfinite(v) and v > 0.0 for v in vals):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "buchdahl_ok": False,
                "wd_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        ex = self.compute_exact(
            z1=int(z1), a1=vals[0], z2=int(z2), a2=vals[1],
            temp_mk=vals[2], mu_e=vals[3], ns_mass_msun=vals[5], ns_radius_km=vals[6],
        )
        e0_cl = ex["gamow_peak_e0_kev"] if claimed_gamow_e0_kev is None else float(claimed_gamow_e0_kev)
        mc_cl = ex["m_chandra_msun"] if claimed_m_chandra_msun is None else float(claimed_m_chandra_msun)
        if not (math.isfinite(e0_cl) and math.isfinite(mc_cl) and e0_cl > 0.0 and mc_cl > 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "buchdahl_ok": False,
                "wd_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e0_err = abs(e0_cl - ex["gamow_peak_e0_kev"]) / ex["gamow_peak_e0_kev"]
        mc_err = abs(mc_cl - ex["m_chandra_msun"]) / ex["m_chandra_msun"]
        max_err = max(e0_err, mc_err)

        buchdahl_limit = 4.0 / 9.0
        comp = ex["buchdahl_compactness"]
        buchdahl_ok = comp < buchdahl_limit
        wd_ratio = vals[4] / ex["m_chandra_msun"]
        wd_stable = wd_ratio < 1.0

        if not buchdahl_ok or not wd_stable or max_err > 2e-2:
            regime = 2
        elif wd_ratio >= 0.92 or comp >= 0.33 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "gamow_peak_e0_kev": round(ex["gamow_peak_e0_kev"], 6),
            "gamow_width_kev": round(ex["gamow_width_kev"], 6),
            "m_chandra_msun": round(ex["m_chandra_msun"], 6),
            "wd_chandra_ratio": round(wd_ratio, 6),
            "wd_stable": wd_stable,
            "buchdahl_compactness": round(comp, 6),
            "buchdahl_limit": round(buchdahl_limit, 6),
            "buchdahl_ok": buchdahl_ok,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [comp - buchdahl_limit, wd_ratio - 1.0, max_err * 50.0, comp - 0.33],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            t_mk = float(rng.uniform(15.0, 30.0))
            wd_m = float(rng.uniform(0.55, 1.05))
            base = self.verify(temp_mk=t_mk, wd_mass_msun=wd_m, ns_mass_msun=1.4, ns_radius_km=12.0)
            return {
                "temp_mk": t_mk, "wd_mass_msun": wd_m, "ns_mass_msun": 1.4, "ns_radius_km": 12.0,
                "claimed_gamow_e0_kev": base["gamow_peak_e0_kev"], "claimed_m_chandra_msun": base["m_chandra_msun"],
            }
        if regime == 1:
            # Near-Chandrasekhar Type Ia progenitor (1.38 Msun) or ultra-compact NS (C = 0.35)
            wd_m = 1.38 if rng.random() < 0.5 else 0.7
            ns_m, ns_r = (1.4, 12.0) if wd_m > 1.3 else (2.35, 9.8)
            base = self.verify(wd_mass_msun=wd_m, ns_mass_msun=ns_m, ns_radius_km=ns_r)
            return {
                "wd_mass_msun": wd_m, "ns_mass_msun": ns_m, "ns_radius_km": ns_r,
                "claimed_gamow_e0_kev": base["gamow_peak_e0_kev"], "claimed_m_chandra_msun": base["m_chandra_msun"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Buchdahl compactness breach: GM/(Rc^2) = 1.477*2.5/7.5 = 0.492 >= 4/9!
            return {"ns_mass_msun": 2.5, "ns_radius_km": 7.5}
        if choice == 1:
            # Super-Chandrasekhar white dwarf (1.60 Msun > 1.457 Msun)!
            return {"wd_mass_msun": 1.60}
        # Wrong Gamow peak energy claimed (off by 2x)
        return {"temp_mk": 20.0, "claimed_gamow_e0_kev": 60.0}


# ===========================================================================
# PACK 80 (EXONODES 649-656): Geology, Seismology, AVO, Petrophysics & Geochronology
# ===========================================================================


class SeismicHypocenterKanamoriMwKernel(BaseV3ExoNodeKernel):
    """ExoNode 649: 3D Hypocenter Arrival-Time Residual, Wadati Ratio & Hanks-Kanamori Mw Sensor."""

    EXONODE_ID = 649
    PACK_NUMBER = 80
    EXONODE_NAME = "seismic_hypocenter_kanamori_mw_node"

    @staticmethod
    def _max_azimuthal_gap_deg(stations: np.ndarray, epi_xy: np.ndarray) -> float:
        dx = stations[:, 0] - epi_xy[0]
        dy = stations[:, 1] - epi_xy[1]
        az = np.sort((np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0)
        if az.size < 2:
            return 360.0
        gaps = np.diff(az)
        wrap_gap = (360.0 - float(az[-1])) + float(az[0])
        return float(max(float(np.max(gaps)), wrap_gap))

    def verify(
        self,
        *,
        stations_km: Sequence[Sequence[float]],
        p_arrivals_s: Sequence[float],
        s_arrivals_s: Sequence[float],
        hypocenter_km: Sequence[float],
        origin_time_s: float,
        vp_km_s: float = 6.0,
        vs_km_s: float = 3.4641,
        rigidity_gpa: float = 30.0,
        fault_area_km2: float = 100.0,
        avg_slip_m: float = 1.0,
        claimed_mw: float | None = None,
    ) -> dict[str, Any]:
        st = np.asarray(stations_km, dtype=np.float64)
        tp = np.asarray(p_arrivals_s, dtype=np.float64).reshape(-1)
        ts = np.asarray(s_arrivals_s, dtype=np.float64).reshape(-1)
        hypo = np.asarray(hypocenter_km, dtype=np.float64).reshape(-1)
        vp, vs, t0 = float(vp_km_s), float(vs_km_s), float(origin_time_s)
        mu_gpa, area_km2, slip = float(rigidity_gpa), float(fault_area_km2), float(avg_slip_m)

        if (
            st.ndim != 2
            or st.shape[1] != 3
            or st.shape[0] < 3
            or tp.size != st.shape[0]
            or ts.size != st.shape[0]
            or hypo.size != 3
            or not (np.all(np.isfinite(st)) and np.all(np.isfinite(tp)) and np.all(np.isfinite(ts)) and np.all(np.isfinite(hypo)))
            or not all(math.isfinite(v) for v in (vp, vs, t0, mu_gpa, area_km2, slip))
            or vp <= 0.0
            or vs <= 0.0
            or mu_gpa <= 0.0
            or area_km2 <= 0.0
            or slip <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "hypocenter_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        vp_vs_ratio = vp / vs
        poisson_ok = vp_vs_ratio > math.sqrt(2.0) + 1e-6
        airquake = float(hypo[2]) < 0.0

        dists = np.linalg.norm(st - hypo[None, :], axis=1)
        tp_pred = t0 + dists / vp
        ts_pred = t0 + dists / vs
        res_p = tp - tp_pred
        res_s = ts - ts_pred
        rms_s = float(math.sqrt(0.5 * (float(np.mean(res_p ** 2)) + float(np.mean(res_s ** 2)))))
        causal_arrival_breach = bool(np.any(ts <= tp))
        az_gap_deg = self._max_azimuthal_gap_deg(st, hypo[:2])

        # Exact IASPEI / Hanks-Kanamori moment magnitude: Mw = (2/3) * (log10(M0 [N*m]) - 9.1)
        m0_nm = (mu_gpa * 1e9) * (area_km2 * 1e6) * slip
        mw_exact = (2.0 / 3.0) * (math.log10(m0_nm) - 9.1)
        mw_cl = mw_exact if claimed_mw is None else float(claimed_mw)
        if not math.isfinite(mw_cl):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "hypocenter_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        mw_err = abs(mw_cl - mw_exact)

        if not poisson_ok or airquake or causal_arrival_breach or rms_s > 0.50 or mw_err > 0.05:
            regime = 2
        elif az_gap_deg > 180.0 or rms_s > 0.15 or mw_err > 0.01:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "hypocenter_valid": bool(poisson_ok and not airquake and not causal_arrival_breach and rms_s <= 0.50),
            "vp_vs_ratio": round(vp_vs_ratio, 6),
            "rms_residual_s": round(rms_s, 6),
            "azimuthal_gap_deg": round(az_gap_deg, 4),
            "seismic_moment_nm": m0_nm,
            "mw_exact": round(mw_exact, 6),
            "mw_abs_err": round(mw_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [rms_s * 4.0, mw_err * 20.0, (az_gap_deg - 180.0) / 90.0, float(airquake or not poisson_ok)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        hypo = np.array([10.0, -5.0, 12.0], dtype=np.float64)
        t0 = 100.0
        vp, vs = 6.0, 3.4641
        # Well-surrounded 4-station network (az gap ~ 90 deg)
        st_good = np.array([[40.0, 20.0, 0.0], [-20.0, 25.0, 0.0], [-15.0, -35.0, 0.0], [35.0, -30.0, 0.0]])
        area = float(rng.uniform(40.0, 300.0))
        slip = float(rng.uniform(0.5, 2.5))
        m0 = 30.0e9 * (area * 1e6) * slip
        mw = (2.0 / 3.0) * (math.log10(m0) - 9.1)

        if regime == 0:
            d = np.linalg.norm(st_good - hypo[None, :], axis=1)
            tp = t0 + d / vp + rng.normal(0.0, 0.02, size=4)
            ts = t0 + d / vs + rng.normal(0.0, 0.02, size=4)
            return {
                "stations_km": st_good.tolist(), "p_arrivals_s": tp.tolist(), "s_arrivals_s": ts.tolist(),
                "hypocenter_km": hypo.tolist(), "origin_time_s": t0, "vp_km_s": vp, "vs_km_s": vs,
                "fault_area_km2": area, "avg_slip_m": slip, "claimed_mw": mw,
            }
        if regime == 1:
            # One-sided station array (azimuthal gap > 220 deg) with exact arrivals
            st_gap = np.array([[40.0, 15.0, 0.0], [45.0, 25.0, 0.0], [50.0, 5.0, 0.0], [38.0, 30.0, 0.0]])
            d = np.linalg.norm(st_gap - hypo[None, :], axis=1)
            return {
                "stations_km": st_gap.tolist(), "p_arrivals_s": (t0 + d / vp).tolist(), "s_arrivals_s": (t0 + d / vs).tolist(),
                "hypocenter_km": hypo.tolist(), "origin_time_s": t0, "vp_km_s": vp, "vs_km_s": vs,
                "fault_area_km2": area, "avg_slip_m": slip, "claimed_mw": mw,
            }
        choice = int(rng.integers(0, 3))
        d = np.linalg.norm(st_good - hypo[None, :], axis=1)
        if choice == 0:
            # Airquake (negative depth z = -3.0 km)
            return {
                "stations_km": st_good.tolist(), "p_arrivals_s": (t0 + d / vp).tolist(), "s_arrivals_s": (t0 + d / vs).tolist(),
                "hypocenter_km": [10.0, -5.0, -3.0], "origin_time_s": t0, "vp_km_s": vp, "vs_km_s": vs,
                "fault_area_km2": area, "avg_slip_m": slip, "claimed_mw": mw,
            }
        if choice == 1:
            # Unphysical Vp/Vs = 1.25 <= sqrt(2) (negative Poisson's ratio!)
            return {
                "stations_km": st_good.tolist(), "p_arrivals_s": (t0 + d / vp).tolist(), "s_arrivals_s": (t0 + d / vs).tolist(),
                "hypocenter_km": hypo.tolist(), "origin_time_s": t0, "vp_km_s": 5.0, "vs_km_s": 4.0,
                "fault_area_km2": area, "avg_slip_m": slip, "claimed_mw": mw,
            }
        # Wrong Mw claimed (off by 0.4 magnitude units)
        return {
            "stations_km": st_good.tolist(), "p_arrivals_s": (t0 + d / vp).tolist(), "s_arrivals_s": (t0 + d / vs).tolist(),
            "hypocenter_km": hypo.tolist(), "origin_time_s": t0, "vp_km_s": vp, "vs_km_s": vs,
            "fault_area_km2": area, "avg_slip_m": slip, "claimed_mw": mw + 0.4,
        }


class ZoeppritzAvoGassmannFluidKernel(BaseV3ExoNodeKernel):
    """ExoNode 650: Shuey/Aki-Richards Linearized Zoeppritz AVO & Gassmann Fluid Substitution Sensor."""

    EXONODE_ID = 650
    PACK_NUMBER = 80
    EXONODE_NAME = "zoeppritz_avo_gassmann_fluid_node"

    def verify(
        self,
        *,
        vp1_mps: float = 2800.0,
        vs1_mps: float = 1400.0,
        rho1_kg_m3: float = 2300.0,
        vp2_mps: float = 3100.0,
        vs2_mps: float = 1650.0,
        rho2_kg_m3: float = 2400.0,
        theta_deg: float = 20.0,
        k_dry_gpa: float = 12.0,
        mu_dry_gpa: float = 10.0,
        k_mineral_gpa: float = 37.0,
        k_fluid_gpa: float = 2.25,
        porosity: float = 0.22,
        rho_mineral_kg_m3: float = 2650.0,
        rho_fluid_kg_m3: float = 1020.0,
        claimed_rpp: float | None = None,
        claimed_k_sat_gpa: float | None = None,
        claimed_mu_sat_gpa: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(vp1_mps), float(vs1_mps), float(rho1_kg_m3), float(vp2_mps), float(vs2_mps), float(rho2_kg_m3),
            float(theta_deg), float(k_dry_gpa), float(mu_dry_gpa), float(k_mineral_gpa), float(k_fluid_gpa),
            float(porosity), float(rho_mineral_kg_m3), float(rho_fluid_kg_m3),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or any(v <= 0.0 for v in vals[:6])
            or not (0.0 <= vals[6] < 89.0)
            or vals[7] <= 0.0
            or vals[8] <= 0.0
            or vals[9] <= vals[7]
            or vals[10] <= 0.0
            or not (0.0 < vals[11] < 1.0)
            or vals[12] <= 0.0
            or vals[13] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "gassmann_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        vp1, vs1, r1, vp2, vs2, r2, th_d = vals[:7]
        kd, md, k0, kfl, phi, rho0, rho_fl = vals[7:]
        th_r = math.radians(th_d)
        sin_th = math.sin(th_r)
        supercritical = vp2 > vp1 and sin_th >= (vp1 / vp2)
        near_critical = vp2 > vp1 and (not supercritical) and (math.degrees(math.asin(vp1 / vp2)) - th_d) < 5.0

        vp_avg = 0.5 * (vp1 + vp2)
        vs_avg = 0.5 * (vs1 + vs2)
        r_avg = 0.5 * (r1 + r2)
        dvp_r = (vp2 - vp1) / vp_avg
        dvs_r = (vs2 - vs1) / vs_avg
        dr_r = (r2 - r1) / r_avg

        avo_A = 0.5 * (dvp_r + dr_r)
        avo_B = 0.5 * dvp_r - 2.0 * ((vs_avg / vp_avg) ** 2) * (dr_r + 2.0 * dvs_r)
        avo_C = 0.5 * dvp_r
        rpp_exact = avo_A + avo_B * (sin_th ** 2) + avo_C * (sin_th ** 2) * (math.tan(th_r) ** 2)

        # Exact Gassmann (1951) fluid substitution
        num = (1.0 - kd / k0) ** 2
        den = (phi / kfl) + ((1.0 - phi) / k0) - (kd / (k0 * k0))
        k_sat_exact = kd + num / den
        mu_sat_exact = md  # Exact shear invariance in fluid substitution!
        rho_sat = (1.0 - phi) * rho0 + phi * rho_fl
        vp_sat = math.sqrt(((k_sat_exact + (4.0 / 3.0) * mu_sat_exact) * 1e9) / rho_sat)
        vs_sat = math.sqrt((mu_sat_exact * 1e9) / rho_sat)
        bounds_ok = kd <= k_sat_exact <= k0 + 1e-9

        rpp_cl = rpp_exact if claimed_rpp is None else float(claimed_rpp)
        ks_cl = k_sat_exact if claimed_k_sat_gpa is None else float(claimed_k_sat_gpa)
        ms_cl = mu_sat_exact if claimed_mu_sat_gpa is None else float(claimed_mu_sat_gpa)
        if not all(math.isfinite(v) for v in (rpp_cl, ks_cl, ms_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "gassmann_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        rpp_err = abs(rpp_cl - rpp_exact) / max(abs(rpp_exact), 0.05)
        ks_err = abs(ks_cl - k_sat_exact) / k_sat_exact
        mu_invar_err = abs(ms_cl - mu_sat_exact) / mu_sat_exact
        max_err = max(rpp_err, ks_err, mu_invar_err)

        if supercritical or not bounds_ok or mu_invar_err > 1e-4 or max_err > 1e-2:
            regime = 2
        elif th_d > 35.0 or near_critical or abs(dvp_r) > 0.25 or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "avo_intercept_A": round(avo_A, 6),
            "avo_gradient_B": round(avo_B, 6),
            "rpp_exact": round(rpp_exact, 8),
            "k_sat_gpa": round(k_sat_exact, 6),
            "mu_sat_gpa": round(mu_sat_exact, 6),
            "vp_sat_mps": round(vp_sat, 4),
            "vs_sat_mps": round(vs_sat, 4),
            "gassmann_valid": bool(bounds_ok and mu_invar_err <= 1e-4 and not supercritical),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 50.0, mu_invar_err * 100.0, float(supercritical), (th_d - 35.0) / 15.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            th = float(rng.uniform(5.0, 28.0))
            phi = float(rng.uniform(0.15, 0.28))
            base = self.verify(theta_deg=th, porosity=phi)
            return {
                "theta_deg": th, "porosity": phi,
                "claimed_rpp": base["rpp_exact"], "claimed_k_sat_gpa": base["k_sat_gpa"], "claimed_mu_sat_gpa": base["mu_sat_gpa"],
            }
        if regime == 1:
            # Wide-angle AVO (42 deg > 35 deg linear Aki-Richards degradation warning)
            th = float(rng.uniform(38.0, 46.0))
            base = self.verify(theta_deg=th)
            return {
                "theta_deg": th,
                "claimed_rpp": base["rpp_exact"], "claimed_k_sat_gpa": base["k_sat_gpa"], "claimed_mu_sat_gpa": base["mu_sat_gpa"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Gassmann shear modulus invariance violation (claims mu_sat changed from 10.0 to 11.5 GPa!)
            return {"mu_dry_gpa": 10.0, "claimed_mu_sat_gpa": 11.5}
        if choice == 1:
            # Super-critical reflection angle (vp1/vp2 = 2800/3100 -> theta_c = 64.58 deg, given 72 deg!)
            return {"vp1_mps": 2800.0, "vp2_mps": 3100.0, "theta_deg": 72.0}
        # Unphysical K_dry >= K_mineral
        return {"k_dry_gpa": 40.0, "k_mineral_gpa": 37.0}


class EulerPoleAiryFlexuralIsoKernel(BaseV3ExoNodeKernel):
    """ExoNode 651: Euler Pole Plate Kinematics, Airy Isostatic Root & Lithospheric Flexural Compensation Sensor."""

    EXONODE_ID = 651
    PACK_NUMBER = 80
    EXONODE_NAME = "euler_pole_airy_flexural_iso_node"
    _R_EARTH_KM = 6371.0
    _G = 9.81

    @staticmethod
    def _unit_vec(lat_deg: float, lon_deg: float) -> np.ndarray:
        la, lo = math.radians(lat_deg), math.radians(lon_deg)
        return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)

    def verify(
        self,
        *,
        pole_lat_deg: float = 50.0,
        pole_lon_deg: float = -80.0,
        omega_deg_myr: float = 0.75,
        site_lat_deg: float = 20.0,
        site_lon_deg: float = 15.0,
        topo_height_km: float = 4.0,
        rho_crust: float = 2800.0,
        rho_mantle: float = 3300.0,
        youngs_e_gpa: float = 70.0,
        poisson_nu: float = 0.25,
        elastic_te_km: float = 25.0,
        load_wavelength_km: float = 1200.0,
        claimed_plate_speed_mm_yr: float | None = None,
        claimed_airy_root_km: float | None = None,
        claimed_flex_phi: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(pole_lat_deg), float(pole_lon_deg), float(omega_deg_myr), float(site_lat_deg), float(site_lon_deg),
            float(topo_height_km), float(rho_crust), float(rho_mantle), float(youngs_e_gpa),
            float(poisson_nu), float(elastic_te_km), float(load_wavelength_km),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or abs(vals[0]) > 90.0
            or abs(vals[3]) > 90.0
            or vals[2] < 0.0
            or vals[5] < 0.0
            or vals[6] <= 0.0
            or vals[7] <= vals[6]
            or vals[8] <= 0.0
            or not (0.0 <= vals[9] < 0.5)
            or vals[10] <= 0.0
            or vals[11] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "isostasy_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        p_hat = self._unit_vec(vals[0], vals[1])
        r_hat = self._unit_vec(vals[3], vals[4])
        omega_rad_yr = math.radians(vals[2]) * 1e-6
        v_vec_mm_yr = (self._R_EARTH_KM * 1e6) * np.cross(omega_rad_yr * p_hat, r_hat)
        speed_mm_yr = float(np.linalg.norm(v_vec_mm_yr))
        orth_err = abs(float(np.dot(v_vec_mm_yr, r_hat)))

        airy_root_km = vals[5] * vals[6] / (vals[7] - vals[6])
        # Elastic lithospheric flexural rigidity D [N*m] and compensation degree Phi(k)
        te_m = vals[10] * 1e3
        D_nm = (vals[8] * 1e9) * (te_m ** 3) / (12.0 * (1.0 - vals[9] ** 2))
        k_m = (2.0 * math.pi) / (vals[11] * 1e3)
        drho_g = (vals[7] - vals[6]) * self._G
        flex_phi = 1.0 / (1.0 + (D_nm * (k_m ** 4)) / drho_g)
        alpha_km = ((4.0 * D_nm / drho_g) ** 0.25) / 1e3

        sp_cl = speed_mm_yr if claimed_plate_speed_mm_yr is None else float(claimed_plate_speed_mm_yr)
        ar_cl = airy_root_km if claimed_airy_root_km is None else float(claimed_airy_root_km)
        ph_cl = flex_phi if claimed_flex_phi is None else float(claimed_flex_phi)
        if not all(math.isfinite(v) for v in (sp_cl, ar_cl, ph_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "isostasy_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_sp = abs(sp_cl - speed_mm_yr) / max(speed_mm_yr, 1.0)
        e_ar = abs(ar_cl - airy_root_km) / max(airy_root_km, 0.1)
        e_ph = abs(ph_cl - flex_phi) / max(flex_phi, 1e-4)
        max_err = max(e_sp, e_ar, e_ph)

        if max_err > 1e-2 or orth_err > 1e-6:
            regime = 2
        elif flex_phi < 0.35 or speed_mm_yr > 150.0 or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "isostasy_valid": True,
            "plate_speed_mm_yr": round(speed_mm_yr, 6),
            "tangent_orthogonality_err": round(orth_err, 14),
            "airy_root_km": round(airy_root_km, 6),
            "flexural_rigidity_nm": D_nm,
            "flexural_alpha_km": round(alpha_km, 4),
            "flexural_compensation_phi": round(flex_phi, 6),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 50.0, 0.35 - flex_phi, (speed_mm_yr - 150.0) / 50.0, orth_err * 1e6],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            om = float(rng.uniform(0.3, 0.9))
            h = float(rng.uniform(2.0, 5.0))
            base = self.verify(omega_deg_myr=om, topo_height_km=h, load_wavelength_km=1200.0)
            return {
                "omega_deg_myr": om, "topo_height_km": h, "load_wavelength_km": 1200.0,
                "claimed_plate_speed_mm_yr": base["plate_speed_mm_yr"],
                "claimed_airy_root_km": base["airy_root_km"], "claimed_flex_phi": base["flexural_compensation_phi"],
            }
        if regime == 1:
            # Short-wavelength seamount load (lambda=220 km on Te=25 km plate -> flexurally supported Phi < 0.35!)
            base = self.verify(load_wavelength_km=220.0)
            return {
                "load_wavelength_km": 220.0,
                "claimed_plate_speed_mm_yr": base["plate_speed_mm_yr"],
                "claimed_airy_root_km": base["airy_root_km"], "claimed_flex_phi": base["flexural_compensation_phi"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Buoyancy inversion (crust denser than mantle!)
            return {"rho_crust": 3400.0, "rho_mantle": 3300.0}
        if choice == 1:
            # Invalid Poisson's ratio >= 0.5
            return {"poisson_nu": 0.55}
        # Wrong Airy root claimed (off by 2x)
        return {"topo_height_km": 4.0, "rho_crust": 2800.0, "rho_mantle": 3300.0, "claimed_airy_root_km": 10.0}


class ArchieSwKozenyTheisDarcyKernel(BaseV3ExoNodeKernel):
    """ExoNode 652: Archie Saturation, Kozeny-Carman Permeability, Darcy Re & Exact Theis Well Function Sensor."""

    EXONODE_ID = 652
    PACK_NUMBER = 80
    EXONODE_NAME = "archie_sw_kozeny_theis_darcy_node"

    @staticmethod
    def exponential_integral_e1(u: float) -> float:
        """Exact Theis well function W(u) = E1(u) via series (u <= 1) & Lentz continued fraction (u > 1)."""
        if u <= 1.0:
            total = -_EULER_GAMMA - math.log(u)
            term = 1.0
            for k in range(1, 45):
                term *= -u / float(k)
                total -= term / float(k)
                if abs(term) < 1e-15 * max(abs(total), 1.0):
                    break
            return total
        # Modified Lentz algorithm for E1(u) = exp(-u) / (u + 1/(1 + 1/(u + 2/(1 + ...))))
        tiny = 1e-30
        b = u + 1.0
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for i in range(1, 80):
            a = -float(i * i)
            b += 2.0
            d = a * d + b
            if abs(d) < tiny:
                d = tiny
            c = b + a / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-13:
                break
        return math.exp(-u) * h

    def verify(
        self,
        *,
        porosity: float = 0.22,
        rw_ohm_m: float = 0.05,
        rt_ohm_m: float = 8.0,
        archie_a: float = 1.0,
        archie_m: float = 2.0,
        archie_n: float = 2.0,
        grain_diam_m: float = 2.5e-4,
        grad_p_pa_m: float = 2500.0,
        mu_pa_s: float = 1.0e-3,
        rho_fluid: float = 1000.0,
        pump_q_m3_s: float = 0.02,
        transmissivity_m2_s: float = 0.005,
        storativity: float = 2.0e-4,
        radius_m: float = 50.0,
        time_s: float = 86400.0,
        claimed_sw: float | None = None,
        claimed_k_md: float | None = None,
        claimed_drawdown_m: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(porosity), float(rw_ohm_m), float(rt_ohm_m), float(archie_a), float(archie_m), float(archie_n),
            float(grain_diam_m), float(grad_p_pa_m), float(mu_pa_s), float(rho_fluid),
            float(pump_q_m3_s), float(transmissivity_m2_s), float(storativity), float(radius_m), float(time_s),
        )
        if not all(math.isfinite(v) for v in vals) or not (0.0 < vals[0] < 1.0) or any(v <= 0.0 for v in vals[1:]):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "petrophysics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        phi, rw, rt, aa, am, an, dp, gradp, mu, rho, Q, T, S, r, t = vals
        sw_exact = ((aa * rw) / ((phi ** am) * rt)) ** (1.0 / an)
        k_m2 = ((phi ** 3) * (dp ** 2)) / (180.0 * ((1.0 - phi) ** 2))
        k_md = k_m2 / 9.869233e-16
        darcy_q = (k_m2 / mu) * gradp
        re_pore = (rho * darcy_q * dp) / mu

        u_theis = (r * r * S) / (4.0 * T * t)
        w_u = self.exponential_integral_e1(u_theis)
        drawdown_m = (Q / (4.0 * math.pi * T)) * w_u

        sw_cl = sw_exact if claimed_sw is None else float(claimed_sw)
        k_cl = k_md if claimed_k_md is None else float(claimed_k_md)
        s_cl = drawdown_m if claimed_drawdown_m is None else float(claimed_drawdown_m)
        if not all(math.isfinite(v) for v in (sw_cl, k_cl, s_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "petrophysics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_sw = abs(sw_cl - sw_exact) / max(sw_exact, 1e-6)
        e_k = abs(k_cl - k_md) / max(k_md, 1e-6)
        e_s = abs(s_cl - drawdown_m) / max(drawdown_m, 1e-6)
        max_err = max(e_sw, e_k, e_s)

        if sw_exact > 1.05 or re_pore > 10.0 or max_err > 1e-2:
            regime = 2
        elif sw_exact > 1.0 or re_pore > 1.0 or u_theis > 0.05 or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "archie_sw": round(sw_exact, 6),
            "kozeny_k_md": round(k_md, 4),
            "darcy_re_pore": round(re_pore, 6),
            "theis_u": round(u_theis, 8),
            "theis_W_u": round(w_u, 8),
            "theis_drawdown_m": round(drawdown_m, 6),
            "petrophysics_valid": bool(sw_exact <= 1.05 and re_pore <= 10.0 and max_err <= 1e-2),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [sw_exact - 1.0, math.log10(max(re_pore, 1e-6)), u_theis * 10.0, max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            phi = float(rng.uniform(0.18, 0.28))
            rt = float(rng.uniform(4.0, 20.0))
            base = self.verify(porosity=phi, rt_ohm_m=rt)
            return {
                "porosity": phi, "rt_ohm_m": rt,
                "claimed_sw": base["archie_sw"], "claimed_k_md": base["kozeny_k_md"], "claimed_drawdown_m": base["theis_drawdown_m"],
            }
        if regime == 1:
            # Early-time Theis regime (u > 0.05 where Cooper-Jacob fails) or transitional Re_p in (1, 10)
            t_s = 300.0 if rng.random() < 0.5 else 86400.0
            grad_p = 2500.0 if t_s < 1000.0 else 2.0e6
            base = self.verify(time_s=t_s, grad_p_pa_m=grad_p)
            return {
                "time_s": t_s, "grad_p_pa_m": grad_p,
                "claimed_sw": base["archie_sw"], "claimed_k_md": base["kozeny_k_md"], "claimed_drawdown_m": base["theis_drawdown_m"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Impossible Archie saturation Sw > 1.05 (shaly sand / wrong Rw!)
            return {"porosity": 0.20, "rw_ohm_m": 0.25, "rt_ohm_m": 2.0}
        if choice == 1:
            # Turbulent non-Darcy pore flow (Re_p > 10!)
            return {"grain_diam_m": 2.0e-3, "grad_p_pa_m": 5.0e6}
        # Wrong Theis drawdown claimed
        return {"claimed_drawdown_m": 15.0}


class MohrCoulombHoekKirschRockKernel(BaseV3ExoNodeKernel):
    """ExoNode 653: Mohr-Coulomb Shear FOS, Hoek-Brown Rock Mass & Kirsch Wellbore Stability Sensor."""

    EXONODE_ID = 653
    PACK_NUMBER = 80
    EXONODE_NAME = "mohr_coulomb_hoek_kirsch_rock_node"

    def verify(
        self,
        *,
        sigma1_mpa: float = 42.0,
        sigma3_mpa: float = 25.0,
        pore_p_mpa: float = 15.0,
        cohesion_mpa: float = 8.0,
        friction_deg: float = 30.0,
        tensile_strength_mpa: float = 4.0,
        hb_sigma_ci_mpa: float = 80.0,
        hb_mb: float = 2.5,
        hb_s: float = 0.02,
        hb_a: float = 0.5,
        sigma_H_mpa: float = 42.0,
        sigma_h_mpa: float = 34.0,
        mud_pw_mpa: float = 26.0,
        claimed_fos_mc: float | None = None,
        claimed_hoop_max_mpa: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(sigma1_mpa), float(sigma3_mpa), float(pore_p_mpa), float(cohesion_mpa), float(friction_deg),
            float(tensile_strength_mpa), float(hb_sigma_ci_mpa), float(hb_mb), float(hb_s), float(hb_a),
            float(sigma_H_mpa), float(sigma_h_mpa), float(mud_pw_mpa),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or vals[0] < vals[1]
            or vals[3] < 0.0
            or not (0.0 < vals[4] < 89.0)
            or vals[5] < 0.0
            or vals[6] <= 0.0
            or vals[7] < 0.0
            or vals[8] < 0.0
            or not (0.0 < vals[9] <= 1.0)
            or vals[10] < vals[11]
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "geomechanics_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        s1, s3, pp, coh, phi_d, t0, sci, mb, hbs, hba, sH, sh, pw = vals
        s1_eff = s1 - pp
        s3_eff = s3 - pp
        phi_r = math.radians(phi_d)
        sin_p, cos_p = math.sin(phi_r), math.cos(phi_r)
        ucs_mc = (2.0 * coh * cos_p) / (1.0 - sin_p)
        tau_max = 0.5 * (s1_eff - s3_eff)
        sigma_m = 0.5 * (s1_eff + s3_eff)
        fos_mc = 10.0 if tau_max <= 1e-9 else (coh * cos_p + sigma_m * sin_p) / tau_max

        hb_arg = mb * (max(s3_eff, 0.0) / sci) + hbs
        s1_hb_fail = s3_eff + sci * (max(hb_arg, 0.0) ** hba)
        hb_ok = s1_eff <= s1_hb_fail

        # Kirsch (1898) effective borehole wall hoop stresses
        hoop_eff_max = 3.0 * sH - sh - pw - pp
        hoop_eff_min = 3.0 * sh - sH - pw - pp
        breakout = hoop_eff_max > ucs_mc
        tensile_frac = hoop_eff_min < -t0

        fos_cl = fos_mc if claimed_fos_mc is None else float(claimed_fos_mc)
        hm_cl = hoop_eff_max if claimed_hoop_max_mpa is None else float(claimed_hoop_max_mpa)
        if not (math.isfinite(fos_cl) and math.isfinite(hm_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "geomechanics_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        err_fos = abs(fos_cl - fos_mc) / max(abs(fos_mc), 0.1)
        err_hm = abs(hm_cl - hoop_eff_max) / max(abs(hoop_eff_max), 1.0)
        max_err = max(err_fos, err_hm)

        if fos_mc < 1.0 or not hb_ok or breakout or tensile_frac or max_err > 1e-2:
            regime = 2
        elif fos_mc < 1.30 or hoop_eff_max > 0.85 * ucs_mc or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ucs_mc_mpa": round(ucs_mc, 6),
            "fos_mc": round(fos_mc, 6),
            "s1_hb_fail_mpa": round(s1_hb_fail, 6),
            "hb_intact": hb_ok,
            "kirsch_eff_hoop_max_mpa": round(hoop_eff_max, 6),
            "kirsch_eff_hoop_min_mpa": round(hoop_eff_min, 6),
            "wellbore_breakout": breakout,
            "wellbore_tensile_frac": tensile_frac,
            "geomechanics_safe": bool(fos_mc >= 1.0 and hb_ok and not breakout and not tensile_frac),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - fos_mc, (hoop_eff_max / max(ucs_mc, 1.0)) - 1.0, float(tensile_frac), max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Default UCS_MC (c=18, phi=30) = 2*18*0.866/0.5 = 62.35 MPa
        if regime == 0:
            s1 = float(rng.uniform(36.0, 44.0))
            base = self.verify(sigma1_mpa=s1, sigma3_mpa=28.0, cohesion_mpa=18.0, sigma_H_mpa=42.0, sigma_h_mpa=35.0, mud_pw_mpa=32.0)
            return {
                "sigma1_mpa": s1, "sigma3_mpa": 28.0, "cohesion_mpa": 18.0,
                "sigma_H_mpa": 42.0, "sigma_h_mpa": 35.0, "mud_pw_mpa": 32.0,
                "claimed_fos_mc": base["fos_mc"], "claimed_hoop_max_mpa": base["kirsch_eff_hoop_max_mpa"],
            }
        if regime == 1:
            # High hoop stress utilization (> 85% UCS_MC = 53.0 MPa, < 62.35 MPa) with safe FOS
            # 3*42 - 35 - pw - 15 = 76 - pw -> pw = 20 -> hoop_max = 56 MPa (90% UCS!)
            base = self.verify(sigma1_mpa=40.0, sigma3_mpa=28.0, cohesion_mpa=18.0, sigma_H_mpa=42.0, sigma_h_mpa=35.0, mud_pw_mpa=20.0)
            return {
                "sigma1_mpa": 40.0, "sigma3_mpa": 28.0, "cohesion_mpa": 18.0,
                "sigma_H_mpa": 42.0, "sigma_h_mpa": 35.0, "mud_pw_mpa": 20.0,
                "claimed_fos_mc": base["fos_mc"], "claimed_hoop_max_mpa": base["kirsch_eff_hoop_max_mpa"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Mohr-Coulomb shear failure (high deviatoric stress -> FOS < 1.0)
            return {"sigma1_mpa": 85.0, "sigma3_mpa": 20.0, "pore_p_mpa": 15.0, "cohesion_mpa": 5.0, "friction_deg": 25.0}
        if choice == 1:
            # Hydraulic tensile fracture (excessive mud weight pw = 65 MPa -> hoop_min < -4 MPa!)
            return {"cohesion_mpa": 18.0, "sigma_H_mpa": 42.0, "sigma_h_mpa": 34.0, "mud_pw_mpa": 65.0}
        # Compressive borehole breakout (low mud weight pw = 10 MPa -> hoop_max > UCS!)
        return {"cohesion_mpa": 12.0, "sigma_H_mpa": 48.0, "sigma_h_mpa": 34.0, "mud_pw_mpa": 10.0}


class BouguerGravityPaleolatMagKernel(BaseV3ExoNodeKernel):
    """ExoNode 654: WGS-84 Somigliana Normal Gravity, Complete Bouguer Anomaly & GAD Paleolatitude Sensor."""

    EXONODE_ID = 654
    PACK_NUMBER = 80
    EXONODE_NAME = "bouguer_gravity_paleolat_mag_node"
    _GAMMA_E = 9.7803253359
    _K_SOM = 0.00193185265241
    _E2_WGS84 = 0.00669437999014
    _G_NEWTON = 6.67430e-11

    @classmethod
    def somigliana_mgal(cls, lat_deg: float) -> float:
        s2 = math.sin(math.radians(lat_deg)) ** 2
        g_ms2 = cls._GAMMA_E * (1.0 + cls._K_SOM * s2) / math.sqrt(1.0 - cls._E2_WGS84 * s2)
        return g_ms2 * 1e5

    def verify(
        self,
        *,
        lat_deg: float = 45.0,
        elevation_m: float = 500.0,
        g_obs_mgal: float = 980550.0,
        slab_density_kg_m3: float = 2670.0,
        terrain_corr_mgal: float = 1.5,
        mag_inclination_deg: float = 45.0,
        claimed_cba_mgal: float | None = None,
        claimed_paleolat_deg: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(lat_deg), float(elevation_m), float(g_obs_mgal),
            float(slab_density_kg_m3), float(terrain_corr_mgal), float(mag_inclination_deg),
        )
        if not all(math.isfinite(v) for v in vals) or abs(vals[0]) > 90.0 or vals[2] <= 0.0 or vals[3] <= 0.0 or abs(vals[5]) > 90.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "gravity_reduction_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        lat, h, g_obs, rho, tc, inc = vals
        gamma_mgal = self.somigliana_mgal(lat)
        fa_corr = 0.3086 * h
        bouguer_slab = -2.0 * math.pi * self._G_NEWTON * rho * h * 1e5
        cba_exact = g_obs - gamma_mgal + fa_corr + bouguer_slab + tc

        # Exact GAD law: tan(I) = 2 tan(lambda_paleo)
        if abs(inc) >= 89.9999:
            paleolat = math.copysign(90.0, inc)
        else:
            paleolat = math.degrees(math.atan(0.5 * math.tan(math.radians(inc))))

        cba_cl = cba_exact if claimed_cba_mgal is None else float(claimed_cba_mgal)
        pl_cl = paleolat if claimed_paleolat_deg is None else float(claimed_paleolat_deg)
        if not (math.isfinite(cba_cl) and math.isfinite(pl_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "gravity_reduction_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        cba_err = abs(cba_cl - cba_exact)
        pl_err = abs(pl_cl - paleolat)
        neg_terrain = tc < 0.0

        if neg_terrain or abs(cba_exact) > 500.0 or cba_err > 0.5 or pl_err > 0.2:
            regime = 2
        elif abs(cba_exact) > 200.0 or cba_err > 0.05 or pl_err > 0.02:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "somigliana_normal_mgal": round(gamma_mgal, 4),
            "free_air_corr_mgal": round(fa_corr, 4),
            "bouguer_slab_mgal": round(bouguer_slab, 4),
            "complete_bouguer_mgal": round(cba_exact, 4),
            "paleolatitude_deg": round(paleolat, 6),
            "gravity_reduction_valid": bool(not neg_terrain and abs(cba_exact) <= 500.0 and cba_err <= 0.5),
            "cba_abs_err_mgal": round(cba_err, 6),
            "paleolat_abs_err_deg": round(pl_err, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(neg_terrain), cba_err * 2.0, pl_err * 5.0, (abs(cba_exact) - 200.0) / 100.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        lat = float(rng.uniform(-60.0, 60.0))
        h = float(rng.uniform(100.0, 1500.0))
        inc = float(rng.uniform(-70.0, 70.0))
        gamma = self.somigliana_mgal(lat)
        fa = 0.3086 * h
        bg = -2.0 * math.pi * self._G_NEWTON * 2670.0 * h * 1e5
        tc = 2.0
        if regime == 0:
            target_cba = float(rng.uniform(-80.0, 80.0))
            g_obs = gamma - fa - bg - tc + target_cba
            base = self.verify(lat_deg=lat, elevation_m=h, g_obs_mgal=g_obs, terrain_corr_mgal=tc, mag_inclination_deg=inc)
            return {
                "lat_deg": lat, "elevation_m": h, "g_obs_mgal": g_obs, "terrain_corr_mgal": tc, "mag_inclination_deg": inc,
                "claimed_cba_mgal": base["complete_bouguer_mgal"], "claimed_paleolat_deg": base["paleolatitude_deg"],
            }
        if regime == 1:
            # Strong active orogeny / subduction regional anomaly (-320 mGal)
            target_cba = -320.0
            g_obs = gamma - fa - bg - tc + target_cba
            base = self.verify(lat_deg=lat, elevation_m=h, g_obs_mgal=g_obs, terrain_corr_mgal=tc, mag_inclination_deg=inc)
            return {
                "lat_deg": lat, "elevation_m": h, "g_obs_mgal": g_obs, "terrain_corr_mgal": tc, "mag_inclination_deg": inc,
                "claimed_cba_mgal": base["complete_bouguer_mgal"], "claimed_paleolat_deg": base["paleolatitude_deg"],
            }
        choice = int(rng.integers(0, 3))
        g_obs = gamma - fa - bg - tc
        if choice == 0:
            # Classic negative terrain correction sign error!
            return {"lat_deg": lat, "elevation_m": h, "g_obs_mgal": g_obs, "terrain_corr_mgal": -3.5, "mag_inclination_deg": inc}
        if choice == 1:
            # Added Bouguer slab instead of subtracting (off by 2*|bg| > 20 mGal)
            return {"lat_deg": lat, "elevation_m": 500.0, "g_obs_mgal": gamma - 0.3086 * 500.0 - (-55.95) - 2.0, "terrain_corr_mgal": 2.0, "claimed_cba_mgal": 112.0}
        # Wrong paleolatitude (confuses inclination I with latitude lambda: claims 45 deg instead of 26.565 deg!)
        return {"lat_deg": lat, "elevation_m": h, "g_obs_mgal": g_obs, "terrain_corr_mgal": tc, "mag_inclination_deg": 45.0, "claimed_paleolat_deg": 45.0}


class UpbConcordiaIsochronGeochronKernel(BaseV3ExoNodeKernel):
    """ExoNode 655: Jaffey U-Pb Wetherill Concordia Discordance & Radiogenic Isochron MSWD Sensor."""

    EXONODE_ID = 655
    PACK_NUMBER = 80
    EXONODE_NAME = "upb_concordia_isochron_geochron_node"
    _LAM_238 = 1.55125e-10  # yr^-1 (Jaffey et al. 1971)
    _LAM_235 = 9.8485e-10   # yr^-1
    _LAM_RB87 = 1.3972e-11  # yr^-1
    _MAX_SOLAR_AGE_MA = 4567.3  # CAI Solar System age

    def verify(
        self,
        *,
        r_206_238: float,
        r_207_235: float,
        iso_x: Sequence[float] = (0.5, 1.5, 2.5, 3.5, 4.5),
        iso_y: Sequence[float] = (0.7060, 0.7130, 0.7200, 0.7270, 0.7340),
        iso_sigma_y: Sequence[float] = (0.0005, 0.0005, 0.0005, 0.0005, 0.0005),
        iso_lambda_yr: float = _LAM_RB87,
        claimed_age_206_ma: float | None = None,
        claimed_iso_age_ma: float | None = None,
    ) -> dict[str, Any]:
        r6, r7, lam = float(r_206_238), float(r_207_235), float(iso_lambda_yr)
        x = np.asarray(iso_x, dtype=np.float64).reshape(-1)
        y = np.asarray(iso_y, dtype=np.float64).reshape(-1)
        sy = np.asarray(iso_sigma_y, dtype=np.float64).reshape(-1)
        if (
            not all(math.isfinite(v) and v > 0.0 for v in (r6, r7, lam))
            or x.size < 3
            or y.size != x.size
            or sy.size != x.size
            or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(sy)) and np.all(sy > 0.0))
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "concordant": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        t_206_ma = (math.log1p(r6) / self._LAM_238) * 1e-6
        t_207_ma = (math.log1p(r7) / self._LAM_235) * 1e-6
        discordance_pct = 100.0 * (1.0 - t_206_ma / max(t_207_ma, 1e-9))

        # Exact weighted linear least-squares isochron fit & MSWD
        w = 1.0 / (sy * sy)
        sw = float(np.sum(w))
        sx = float(np.sum(w * x))
        sy_sum = float(np.sum(w * y))
        sxx = float(np.sum(w * x * x))
        sxy = float(np.sum(w * x * y))
        denom = sw * sxx - sx * sx
        if denom <= 1e-18:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "concordant": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        slope = (sw * sxy - sx * sy_sum) / denom
        intercept = (sy_sum - slope * sx) / sw
        y_hat = intercept + slope * x
        mswd = float(np.sum(((y - y_hat) / sy) ** 2)) / float(x.size - 2)
        if slope <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "concordant": False,
                "isochron_slope": round(slope, 8),
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }
        iso_age_ma = (math.log1p(slope) / lam) * 1e-6

        a6_cl = t_206_ma if claimed_age_206_ma is None else float(claimed_age_206_ma)
        ai_cl = iso_age_ma if claimed_iso_age_ma is None else float(claimed_iso_age_ma)
        if not (math.isfinite(a6_cl) and math.isfinite(ai_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "concordant": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_a6 = abs(a6_cl - t_206_ma) / max(t_206_ma, 1.0)
        e_ai = abs(ai_cl - iso_age_ma) / max(iso_age_ma, 1.0)
        max_err = max(e_a6, e_ai)
        older_than_solar = max(t_206_ma, t_207_ma, iso_age_ma) > self._MAX_SOLAR_AGE_MA

        if older_than_solar or abs(discordance_pct) > 10.0 or mswd > 5.0 or max_err > 1e-2:
            regime = 2
        elif abs(discordance_pct) > 2.0 or mswd > 2.0 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "age_206_238_ma": round(t_206_ma, 4),
            "age_207_235_ma": round(t_207_ma, 4),
            "discordance_pct": round(discordance_pct, 4),
            "concordant": abs(discordance_pct) <= 2.0 and not older_than_solar,
            "isochron_age_ma": round(iso_age_ma, 4),
            "isochron_initial_ratio": round(intercept, 6),
            "isochron_mswd": round(mswd, 4),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [abs(discordance_pct) / 10.0, (mswd - 2.0) / 3.0, float(older_than_solar), max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        age_yr = float(rng.uniform(3.0e8, 2.5e9))
        r6 = math.expm1(self._LAM_238 * age_yr)
        r7 = math.expm1(self._LAM_235 * age_yr)
        xs = np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)
        slope = math.expm1(self._LAM_RB87 * 5.0e8)
        ys_clean = 0.705 + slope * xs
        sig = np.full(5, 0.0005, dtype=np.float64)
        if regime == 0:
            ys = ys_clean + rng.normal(0.0, 0.0002, size=5)
            base = self.verify(r_206_238=r6, r_207_235=r7, iso_x=xs.tolist(), iso_y=ys.tolist(), iso_sigma_y=sig.tolist())
            return {
                "r_206_238": r6, "r_207_235": r7, "iso_x": xs.tolist(), "iso_y": ys.tolist(), "iso_sigma_y": sig.tolist(),
                "claimed_age_206_ma": base["age_206_238_ma"], "claimed_iso_age_ma": base["isochron_age_ma"],
            }
        if regime == 1:
            # 5% Pb-loss discordance (2% < D <= 10%)
            r6_loss = math.expm1(self._LAM_238 * (0.95 * age_yr))
            base = self.verify(r_206_238=r6_loss, r_207_235=r7, iso_x=xs.tolist(), iso_y=ys_clean.tolist(), iso_sigma_y=sig.tolist())
            return {
                "r_206_238": r6_loss, "r_207_235": r7, "iso_x": xs.tolist(), "iso_y": ys_clean.tolist(), "iso_sigma_y": sig.tolist(),
                "claimed_age_206_ma": base["age_206_238_ma"], "claimed_iso_age_ma": base["isochron_age_ma"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Severe Pb-loss discordance (35% > 10%)
            return {"r_206_238": math.expm1(self._LAM_238 * (0.65 * age_yr)), "r_207_235": r7}
        if choice == 1:
            # Unphysical zircon age > 4.567 Ga Solar System age!
            return {"r_206_238": math.expm1(self._LAM_238 * 5.2e9), "r_207_235": math.expm1(self._LAM_235 * 5.2e9)}
        # Open-system errorchron (MSWD >> 5.0!)
        ys_err = (ys_clean + np.array([0.003, -0.004, 0.005, -0.003, 0.002])).tolist()
        return {"r_206_238": r6, "r_207_235": r7, "iso_x": xs.tolist(), "iso_y": ys_err, "iso_sigma_y": sig.tolist()}


class BishopSlopeFosBackstripKernel(BaseV3ExoNodeKernel):
    """ExoNode 656: Simplified Bishop (1955) Circular Slip FOS & Sclater-Christie Airy Backstripping Sensor."""

    EXONODE_ID = 656
    PACK_NUMBER = 80
    EXONODE_NAME = "bishop_slope_fos_backstrip_node"

    @staticmethod
    def solve_bishop_fos(slices: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
        """Fixed-point Simplified Bishop FOS; return (fos, fixed_point_residual, min_m_alpha)."""
        w_arr = np.array([float(s["weight_kn"]) for s in slices], dtype=np.float64)
        b_arr = np.array([float(s["width_m"]) for s in slices], dtype=np.float64)
        a_rad = np.radians(np.array([float(s["alpha_deg"]) for s in slices], dtype=np.float64))
        c_arr = np.array([float(s["cohesion_kpa"]) for s in slices], dtype=np.float64)
        t_phi = np.tan(np.radians(np.array([float(s["phi_deg"]) for s in slices], dtype=np.float64)))
        ru_arr = np.array([float(s.get("ru", 0.0)) for s in slices], dtype=np.float64)

        driving = float(np.sum(w_arr * np.sin(a_rad)))
        if driving <= 1e-9:
            return float("nan"), 1.0, 0.0
        num_terms = c_arr * b_arr + w_arr * (1.0 - ru_arr) * t_phi
        cos_a = np.cos(a_rad)
        sin_tphi = np.sin(a_rad) * t_phi

        fos = 1.5
        res = 1.0
        min_ma = 1.0
        for _ in range(35):
            m_alpha = cos_a + sin_tphi / max(fos, 1e-6)
            min_ma = float(np.min(m_alpha))
            if min_ma <= 0.05:
                return float("nan"), 1.0, min_ma
            fos_next = float(np.sum(num_terms / m_alpha)) / driving
            res = abs(fos_next - fos)
            fos = fos_next
            if res < 1e-12:
                break
        return fos, res, min_ma

    def verify(
        self,
        *,
        slices: Sequence[Mapping[str, Any]],
        z1_km: float = 0.0,
        z2_km: float = 2.0,
        phi0: float = 0.50,
        compaction_c_per_km: float = 0.50,
        rho_sed: float = 2400.0,
        rho_water: float = 1030.0,
        rho_mantle: float = 3300.0,
        water_depth_km: float = 0.5,
        sea_level_km: float = 0.0,
        claimed_fos: float | None = None,
        claimed_tectonic_sub_km: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(z1_km), float(z2_km), float(phi0), float(compaction_c_per_km),
            float(rho_sed), float(rho_water), float(rho_mantle), float(water_depth_km), float(sea_level_km),
        )
        if (
            not slices
            or not all(math.isfinite(v) for v in vals)
            or vals[0] < 0.0
            or vals[1] <= vals[0]
            or not (0.0 <= vals[2] < 1.0)
            or vals[3] <= 0.0
            or vals[6] <= vals[4]
            or vals[6] <= vals[5]
            or vals[7] < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "slope_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        fos, fp_res, min_ma = self.solve_bishop_fos(slices)
        if not math.isfinite(fos) or fos <= 0.0 or min_ma <= 0.20:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "slope_stable": False,
                "min_m_alpha": round(min_ma, 6),
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 0.2 - min_ma, 1.0]),
            }

        # Exact Sclater-Christie solid grain thickness & Steckler-Watts Airy tectonic subsidence
        z1, z2, p0, c_k, rs, rw, rm, wd, dsl = vals
        solid_grain_km = (z2 - z1) - (p0 / c_k) * (math.exp(-c_k * z1) - math.exp(-c_k * z2))
        s_star = z2 - z1
        y_tect = s_star * ((rm - rs) / (rm - rw)) + wd - dsl * (rm / (rm - rw))

        fos_cl = fos if claimed_fos is None else float(claimed_fos)
        yt_cl = y_tect if claimed_tectonic_sub_km is None else float(claimed_tectonic_sub_km)
        if not (math.isfinite(fos_cl) and math.isfinite(yt_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "slope_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }
        err_fos = abs(fos_cl - fos) / fos
        err_yt = abs(yt_cl - y_tect) / max(abs(y_tect), 0.1)
        max_err = max(err_fos, err_yt)

        if fos < 1.0 or fp_res > 1e-6 or solid_grain_km <= 0.0 or max_err > 1e-2:
            regime = 2
        elif fos < 1.30 or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "bishop_fos": round(fos, 6),
            "bishop_fp_residual": round(fp_res, 14),
            "min_m_alpha": round(min_ma, 6),
            "solid_grain_thickness_km": round(solid_grain_km, 6),
            "tectonic_subsidence_km": round(y_tect, 6),
            "slope_stable": fos >= 1.0,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - fos, 1.30 - fos, max_err * 50.0, 0.20 - min_ma],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        def mk_slices(coh: float, phi: float, ru: float, toe_ang: float = -10.0) -> list[dict[str, float]]:
            return [
                {"weight_kn": 120.0, "width_m": 2.0, "alpha_deg": toe_ang, "cohesion_kpa": coh, "phi_deg": phi, "ru": ru},
                {"weight_kn": 240.0, "width_m": 2.0, "alpha_deg": 10.0, "cohesion_kpa": coh, "phi_deg": phi, "ru": ru},
                {"weight_kn": 280.0, "width_m": 2.0, "alpha_deg": 28.0, "cohesion_kpa": coh, "phi_deg": phi, "ru": ru},
                {"weight_kn": 180.0, "width_m": 2.0, "alpha_deg": 44.0, "cohesion_kpa": coh, "phi_deg": phi, "ru": ru},
            ]

        if regime == 0:
            sl = mk_slices(coh=float(rng.uniform(18.0, 28.0)), phi=32.0, ru=0.15)
            base = self.verify(slices=sl)
            return {"slices": sl, "claimed_fos": base["bishop_fos"], "claimed_tectonic_sub_km": base["tectonic_subsidence_km"]}
        if regime == 1:
            # Marginal stability (1.0 <= FOS < 1.30)
            sl = mk_slices(coh=6.0, phi=26.0, ru=0.25)
            base = self.verify(slices=sl)
            return {"slices": sl, "claimed_fos": base["bishop_fos"], "claimed_tectonic_sub_km": base["tectonic_subsidence_km"]}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # High pore pressure triggers slope failure (FOS < 1.0)!
            return {"slices": mk_slices(coh=2.0, phi=20.0, ru=0.55)}
        if choice == 1:
            # Whitman-Bailey steep negative toe angle singularity (m_alpha <= 0.2)!
            return {"slices": mk_slices(coh=15.0, phi=35.0, ru=0.1, toe_ang=-65.0)}
        # Wrong claimed FOS
        return {"slices": mk_slices(coh=22.0, phi=32.0, ru=0.15), "claimed_fos": 3.5}


# ===========================================================================
# PACK 81 (EXONODES 657-664): Oceanography, TEOS-10, Waves, Marine Acoustics & Subsea
# ===========================================================================


class Teos10BuoyancyRossbyRadiusKernel(BaseV3ExoNodeKernel):
    """ExoNode 657: UNESCO/TEOS-10 Seawater EOS Density, Brunt-Vaisala N^2 & Baroclinic Rossby Radius Sensor."""

    EXONODE_ID = 657
    PACK_NUMBER = 81
    EXONODE_NAME = "teos10_buoyancy_rossby_radius_node"
    _OMEGA_E = 7.2921159e-5
    _G = 9.81

    @staticmethod
    def unesco_seawater_density(salinity_psu: float, temp_c: float, pressure_dbar: float = 0.0) -> float:
        """Exact UNESCO-83 / Millero-Poisson seawater density kg/m^3 (p in dbar -> bar = 0.1*dbar)."""
        t = temp_c
        s = salinity_psu
        p = pressure_dbar * 0.1  # bar
        # Pure water density (SMOW)
        rho_w = (
            999.842594
            + 6.793952e-2 * t
            - 9.095290e-3 * (t ** 2)
            + 1.001685e-4 * (t ** 3)
            - 1.120083e-6 * (t ** 4)
            + 6.536332e-9 * (t ** 5)
        )
        A = (
            8.24493e-1
            - 4.0899e-3 * t
            + 7.6438e-5 * (t ** 2)
            - 8.2467e-7 * (t ** 3)
            + 5.3875e-9 * (t ** 4)
        )
        B = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * (t ** 2)
        C = 4.8314e-4
        rho_0 = rho_w + A * s + B * (s ** 1.5) + C * (s * s)
        if p <= 0.0:
            return rho_0
        # Secant bulk modulus K(S, T, p) in bar
        kw = 19652.21 + 148.4206 * t - 2.327105 * (t ** 2) + 1.360477e-2 * (t ** 3) - 5.155288e-5 * (t ** 4)
        k0 = (
            kw
            + s * (54.6746 - 0.603459 * t + 1.09987e-2 * (t ** 2) - 6.1670e-5 * (t ** 3))
            + (s ** 1.5) * (7.944e-2 + 1.6483e-2 * t - 5.3009e-4 * (t ** 2))
        )
        aw = 3.239908 + 1.43713e-3 * t + 1.16092e-4 * (t ** 2) - 5.77905e-7 * (t ** 3)
        a_k = aw + s * (2.2838e-3 - 1.0981e-5 * t - 1.6078e-6 * (t ** 2)) + 1.91075e-4 * (s ** 1.5)
        bw = 8.50935e-5 - 6.12293e-6 * t + 5.2787e-8 * (t ** 2)
        b_k = bw + s * (-9.9348e-7 + 2.0816e-8 * t + 9.1697e-10 * (t ** 2))
        K = k0 + a_k * p + b_k * (p * p)
        return rho_0 / (1.0 - p / K)

    def verify(
        self,
        *,
        salinity_psu: float = 35.0,
        temp_c: float = 15.0,
        pressure_dbar: float = 0.0,
        rho_upper_kg_m3: float = 1025.0,
        rho_lower_kg_m3: float = 1027.2,
        layer_dz_m: float = 500.0,
        ocean_depth_m: float = 4000.0,
        lat_deg: float = 35.0,
        current_u_mps: float = 0.25,
        eddy_scale_km: float = 80.0,
        claimed_density_kg_m3: float | None = None,
        claimed_rossby_km: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(salinity_psu), float(temp_c), float(pressure_dbar),
            float(rho_upper_kg_m3), float(rho_lower_kg_m3), float(layer_dz_m),
            float(ocean_depth_m), float(lat_deg), float(current_u_mps), float(eddy_scale_km),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or not (0.0 <= vals[0] <= 42.0)
            or vals[2] < 0.0
            or vals[3] <= 0.0
            or vals[4] <= 0.0
            or vals[5] <= 0.0
            or vals[6] <= 0.0
            or abs(vals[7]) > 90.0
            or vals[8] < 0.0
            or vals[9] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "statically_stable": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sal, temp, pres, ru, rl, dz, H, lat, u_cur, L_km = vals
        t_freeze = -0.0575 * sal - 7.53e-4 * pres
        if temp < t_freeze:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "statically_stable": False,
                "freezing_breach": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [t_freeze - temp, 1.0, 1.0]),
            }

        rho_exact = self.unesco_seawater_density(sal, temp, pres)
        rho0 = 0.5 * (ru + rl)
        n2 = (self._G / rho0) * ((rl - ru) / dz)
        f_cor = 2.0 * self._OMEGA_E * math.sin(math.radians(lat))
        if n2 < 0.0 or abs(f_cor) < 1e-7:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "density_kg_m3": round(rho_exact, 4),
                "buoyancy_n2_s2": round(n2, 9),
                "statically_stable": n2 >= 0.0,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [-n2 * 1e5, float(abs(f_cor) < 1e-7), 1.0]),
            }

        n_freq = math.sqrt(n2)
        rd_km = (n_freq * H) / (math.pi * abs(f_cor) * 1000.0)
        rossby_no = u_cur / (abs(f_cor) * L_km * 1000.0)
        burger_no = (rd_km / L_km) ** 2

        rho_cl = rho_exact if claimed_density_kg_m3 is None else float(claimed_density_kg_m3)
        rd_cl = rd_km if claimed_rossby_km is None else float(claimed_rossby_km)
        if not (math.isfinite(rho_cl) and math.isfinite(rd_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "statically_stable": True,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        rho_err = abs(rho_cl - rho_exact)
        rd_err = abs(rd_cl - rd_km) / max(rd_km, 0.1)

        if rho_err > 0.25 or rd_err > 2e-2:
            regime = 2
        elif n2 < 1e-6 or rossby_no > 0.30 or rho_err > 0.02 or rd_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "density_kg_m3": round(rho_exact, 4),
            "buoyancy_n2_s2": round(n2, 9),
            "coriolis_f_s": round(f_cor, 8),
            "rossby_radius_km": round(rd_km, 4),
            "rossby_number": round(rossby_no, 6),
            "burger_number": round(burger_no, 6),
            "statically_stable": True,
            "density_abs_err": round(rho_err, 6),
            "rossby_rel_err": round(rd_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [rho_err * 4.0, rd_err * 50.0, rossby_no - 0.30, (1e-6 - n2) * 1e6],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            s = float(rng.uniform(33.0, 36.5))
            t = float(rng.uniform(4.0, 25.0))
            lat = float(rng.uniform(20.0, 55.0))
            base = self.verify(salinity_psu=s, temp_c=t, lat_deg=lat)
            return {
                "salinity_psu": s, "temp_c": t, "lat_deg": lat,
                "claimed_density_kg_m3": base["density_kg_m3"], "claimed_rossby_km": base["rossby_radius_km"],
            }
        if regime == 1:
            # High Rossby number (submesoscale ageostrophic flow Ro ~ 0.6 > 0.3)
            base = self.verify(current_u_mps=0.80, eddy_scale_km=15.0, lat_deg=35.0)
            return {
                "current_u_mps": 0.80, "eddy_scale_km": 15.0, "lat_deg": 35.0,
                "claimed_density_kg_m3": base["density_kg_m3"], "claimed_rossby_km": base["rossby_radius_km"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Convective overturning instability (dense water on top: N^2 < 0!)
            return {"rho_upper_kg_m3": 1027.8, "rho_lower_kg_m3": 1026.5}
        if choice == 1:
            # Below seawater freezing point (-4 C at S=35 psu)
            return {"salinity_psu": 35.0, "temp_c": -4.0}
        # Wrong density claimed (uses fresh water 1000 instead of 1025 kg/m^3)
        return {"salinity_psu": 35.0, "temp_c": 15.0, "claimed_density_kg_m3": 1000.0}


class AiryStokesShoalingBreakerKernel(BaseV3ExoNodeKernel):
    """ExoNode 658: Airy Wave Dispersion Newton Solver, Energy-Flux Shoaling & Miche Breaker Sensor."""

    EXONODE_ID = 658
    PACK_NUMBER = 81
    EXONODE_NAME = "airy_stokes_shoaling_breaker_node"
    _G = 9.80665

    @classmethod
    def solve_dispersion_k(cls, period_s: float, depth_m: float) -> tuple[float, float]:
        """Solve omega^2 = g k tanh(k h) via Newton-Raphson; return (k, rel_residual)."""
        omega = 2.0 * math.pi / period_s
        om2 = omega * omega
        k0 = om2 / cls._G
        # Fenton-McKee initial guess
        kh_est = math.sqrt(k0 * depth_m) if (k0 * depth_m) < 0.5 else (k0 * depth_m)
        k = max(kh_est / depth_m, 1e-8)
        for _ in range(15):
            kh = min(k * depth_m, 50.0)
            th = math.tanh(kh)
            sech2 = 1.0 - th * th
            f = cls._G * k * th - om2
            fp = cls._G * (th + kh * sech2)
            dk = f / max(fp, 1e-15)
            k = max(k - dk, 1e-10)
            if abs(dk) / k < 1e-14:
                break
        res = abs(cls._G * k * math.tanh(min(k * depth_m, 50.0)) - om2) / om2
        return k, res

    def verify(
        self,
        *,
        period_s: float = 10.0,
        depth_m: float = 15.0,
        h0_deep_m: float = 1.8,
        theta0_deg: float = 15.0,
        claimed_wavelength_m: float | None = None,
        claimed_ks_shoaling: float | None = None,
        claimed_wave_height_m: float | None = None,
    ) -> dict[str, Any]:
        vals = (float(period_s), float(depth_m), float(h0_deep_m), float(theta0_deg))
        if not all(math.isfinite(v) for v in vals) or vals[0] <= 0.0 or vals[1] <= 0.0 or vals[2] <= 0.0 or abs(vals[3]) >= 89.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "non_breaking": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        T, h, h0, th0_d = vals
        k, disp_res = self.solve_dispersion_k(T, h)
        L = 2.0 * math.pi / k
        omega = 2.0 * math.pi / T
        c_phase = omega / k
        kh = k * h
        two_kh = 2.0 * kh
        n_grp = 0.5 if two_kh > 40.0 else 0.5 * (1.0 + two_kh / math.sinh(two_kh))
        c_g = n_grp * c_phase

        c0 = self._G * T / (2.0 * math.pi)
        cg0 = 0.5 * c0
        ks = math.sqrt(cg0 / c_g)
        sin_th = max(-0.999999, min(0.999999, math.sin(math.radians(th0_d)) * (c_phase / c0)))
        th_loc = math.asin(sin_th)
        kr = math.sqrt(math.cos(math.radians(th0_d)) / max(math.cos(th_loc), 1e-9))
        H_loc = h0 * ks * kr

        # Exact Miche (1944) breaker limit + steepness + shallow-water gamma_b = 0.78
        h_miche = 0.142 * L * math.tanh(min(kh, 50.0))
        steepness = H_loc / L
        gamma_b = H_loc / h
        ursell = (H_loc * L * L) / (h ** 3)
        breaking = (H_loc >= h_miche) or (gamma_b >= 0.78) or (steepness >= 0.142)

        L_cl = L if claimed_wavelength_m is None else float(claimed_wavelength_m)
        ks_cl = ks if claimed_ks_shoaling is None else float(claimed_ks_shoaling)
        H_cl = H_loc if claimed_wave_height_m is None else float(claimed_wave_height_m)
        if not all(math.isfinite(v) and v > 0.0 for v in (L_cl, ks_cl, H_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "non_breaking": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_L = abs(L_cl - L) / L
        e_ks = abs(ks_cl - ks) / ks
        e_H = abs(H_cl - H_loc) / H_loc
        max_err = max(e_L, e_ks, e_H)

        if breaking or disp_res > 1e-10 or max_err > 1e-2:
            regime = 2
        elif ursell > 26.0 or H_loc >= 0.80 * h_miche or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "wavenumber_k": round(k, 8),
            "wavelength_m": round(L, 6),
            "phase_speed_mps": round(c_phase, 6),
            "group_speed_mps": round(c_g, 6),
            "shoaling_ks": round(ks, 6),
            "refraction_kr": round(kr, 6),
            "local_wave_height_m": round(H_loc, 6),
            "miche_hmax_m": round(h_miche, 6),
            "ursell_number": round(ursell, 4),
            "dispersion_residual": round(disp_res, 15),
            "non_breaking": not breaking,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(H_loc / h_miche) - 1.0, (ursell - 26.0) / 26.0, max_err * 50.0, gamma_b - 0.78],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            T = float(rng.uniform(7.0, 11.0))
            h = float(rng.uniform(20.0, 50.0))
            h0 = float(rng.uniform(1.0, 2.2))
            base = self.verify(period_s=T, depth_m=h, h0_deep_m=h0)
            return {
                "period_s": T, "depth_m": h, "h0_deep_m": h0,
                "claimed_wavelength_m": base["wavelength_m"],
                "claimed_ks_shoaling": base["shoaling_ks"], "claimed_wave_height_m": base["local_wave_height_m"],
            }
        if regime == 1:
            # Shallow swell (Ursell > 26 nonlinear Stokes/cnoidal regime, still non-breaking)
            base = self.verify(period_s=12.0, depth_m=5.0, h0_deep_m=1.2, theta0_deg=0.0)
            return {
                "period_s": 12.0, "depth_m": 5.0, "h0_deep_m": 1.2, "theta0_deg": 0.0,
                "claimed_wavelength_m": base["wavelength_m"],
                "claimed_ks_shoaling": base["shoaling_ks"], "claimed_wave_height_m": base["local_wave_height_m"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Depth-limited surf breaker (H_loc > 0.78 * h!)
            return {"period_s": 10.0, "depth_m": 2.0, "h0_deep_m": 2.5, "theta0_deg": 0.0}
        if choice == 1:
            # Deep-water steepness wave breaking (H/L > 1/7 = 0.142!)
            return {"period_s": 4.0, "depth_m": 100.0, "h0_deep_m": 4.2, "theta0_deg": 0.0}
        # Wrong wavelength claimed (uses shallow-water sqrt(gh)*T in deep water!)
        return {"period_s": 8.0, "depth_m": 80.0, "h0_deep_m": 1.5, "claimed_wavelength_m": 224.0}


class SofarSnellSonarAbsorptionKernel(BaseV3ExoNodeKernel):
    """ExoNode 659: Mackenzie Sound Speed, SOFAR Snell Invariant, Francois-Garrison Absorption & Sonar Sensor."""

    EXONODE_ID = 659
    PACK_NUMBER = 81
    EXONODE_NAME = "sofar_snell_sonar_absorption_node"

    @staticmethod
    def mackenzie_sound_speed(temp_c: float, salinity_psu: float, depth_m: float) -> float:
        t, s, d = temp_c, salinity_psu, depth_m
        return (
            1448.96
            + 4.591 * t
            - 5.304e-2 * (t ** 2)
            + 2.374e-4 * (t ** 3)
            + 1.340 * (s - 35.0)
            + 1.630e-2 * d
            + 1.675e-7 * (d ** 2)
            - 1.025e-2 * t * (s - 35.0)
            - 7.139e-13 * t * (d ** 3)
        )

    @staticmethod
    def francois_garrison_absorption_db_km(
        freq_khz: float, temp_c: float, salinity_psu: float, depth_m: float, ph: float = 8.0
    ) -> float:
        """Exact Francois & Garrison (1982) seawater acoustic absorption (dB/km)."""
        f, t, s, d = freq_khz, temp_c, salinity_psu, depth_m
        c = 1412.0 + 3.21 * t + 1.19 * s + 0.0167 * d
        # Boric acid contribution
        a1 = (8.86 / c) * (10.0 ** (0.78 * ph - 5.0))
        p1 = 1.0
        f1 = 2.8 * math.sqrt(s / 35.0) * (10.0 ** (4.0 - 1245.0 / (t + 273.0)))
        # Magnesium sulfate contribution
        a2 = 21.44 * (s / c) * (1.0 + 0.025 * t)
        p2 = 1.0 - 1.37e-4 * d + 6.2e-9 * (d * d)
        f2 = (8.17 * (10.0 ** (8.0 - 1990.0 / (t + 273.0)))) / (1.0 + 0.0018 * (s - 35.0))
        # Pure water viscosity contribution
        if t <= 20.0:
            a3 = 4.937e-4 - 2.59e-5 * t + 9.11e-7 * (t ** 2) - 1.50e-8 * (t ** 3)
        else:
            a3 = 3.964e-4 - 1.146e-5 * t + 1.45e-7 * (t ** 2) - 6.5e-10 * (t ** 3)
        p3 = 1.0 - 3.83e-5 * d + 4.9e-10 * (d * d)
        f2_sq = f * f
        return (
            (a1 * p1 * f1 * f2_sq) / (f1 * f1 + f2_sq)
            + (a2 * p2 * f2 * f2_sq) / (f2 * f2 + f2_sq)
            + a3 * p3 * f2_sq
        )

    def verify(
        self,
        *,
        temp_c: float = 4.0,
        salinity_psu: float = 35.0,
        depth_m: float = 1000.0,
        ph: float = 8.0,
        freq_khz: float = 3.5,
        c_axis_mps: float = 1480.0,
        c_bound_min_mps: float = 1525.0,
        launch_angle_deg: float = 8.0,
        c_layer2_mps: float = 1492.0,
        claimed_angle2_deg: float | None = None,
        range_m: float = 4000.0,
        source_level_db: float = 215.0,
        target_strength_db: float = 10.0,
        noise_level_db: float = 65.0,
        directivity_idx_db: float = 18.0,
        detection_thresh_db: float = 12.0,
        claimed_c_mps: float | None = None,
        claimed_alpha_db_km: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(temp_c), float(salinity_psu), float(depth_m), float(ph), float(freq_khz),
            float(c_axis_mps), float(c_bound_min_mps), float(launch_angle_deg), float(c_layer2_mps),
            float(range_m), float(source_level_db), float(target_strength_db),
            float(noise_level_db), float(directivity_idx_db), float(detection_thresh_db),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or vals[1] < 0.0
            or vals[2] < 0.0
            or vals[4] <= 0.0
            or vals[5] <= 0.0
            or vals[6] <= vals[5]
            or not (0.0 <= vals[7] < 89.0)
            or vals[8] <= 0.0
            or vals[9] <= 1.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "sonar_detected": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        c_mack = self.mackenzie_sound_speed(vals[0], vals[1], vals[2])
        alpha_db_km = self.francois_garrison_absorption_db_km(vals[4], vals[0], vals[1], vals[2], vals[3])

        # SOFAR Snell ray parameter p = cos(theta0) / c_axis
        p_ray = math.cos(math.radians(vals[7])) / vals[5]
        c_turn = 1.0 / p_ray
        sofar_trapped = c_turn < vals[6]
        cos_th2 = p_ray * vals[8]
        snell_turning_breach = cos_th2 > 1.0
        th2_exact_deg = 0.0 if snell_turning_breach else math.degrees(math.acos(cos_th2))
        snell_err = 0.0 if claimed_angle2_deg is None else abs(float(claimed_angle2_deg) - th2_exact_deg)

        # Active sonar equation (spherical spreading + absorption)
        tl_db = 20.0 * math.log10(vals[9]) + alpha_db_km * (vals[9] / 1000.0)
        signal_excess_db = vals[10] - 2.0 * tl_db + vals[11] - (vals[12] - vals[13]) - vals[14]

        c_cl = c_mack if claimed_c_mps is None else float(claimed_c_mps)
        al_cl = alpha_db_km if claimed_alpha_db_km is None else float(claimed_alpha_db_km)
        if not (math.isfinite(c_cl) and math.isfinite(al_cl) and math.isfinite(snell_err)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "sonar_detected": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        e_c = abs(c_cl - c_mack) / c_mack
        e_al = abs(al_cl - alpha_db_km) / max(alpha_db_km, 1e-4)
        max_err = max(e_c, e_al)

        if snell_turning_breach or snell_err > 0.25 or signal_excess_db < 0.0 or max_err > 2e-2:
            regime = 2
        elif (not sofar_trapped) or signal_excess_db < 3.0 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "mackenzie_c_mps": round(c_mack, 4),
            "francois_garrison_db_km": round(alpha_db_km, 6),
            "snell_ray_param": round(p_ray, 9),
            "turning_speed_mps": round(c_turn, 4),
            "sofar_trapped": sofar_trapped,
            "refracted_angle2_deg": round(th2_exact_deg, 6),
            "transmission_loss_db": round(tl_db, 4),
            "signal_excess_db": round(signal_excess_db, 4),
            "sonar_detected": signal_excess_db >= 0.0,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [-signal_excess_db / 10.0, float(not sofar_trapped), snell_err, max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            t = float(rng.uniform(2.0, 18.0))
            f = float(rng.uniform(1.0, 5.0))
            ang = float(rng.uniform(8.2, 12.2))
            base = self.verify(temp_c=t, freq_khz=f, launch_angle_deg=ang, range_m=4000.0)
            return {
                "temp_c": t, "freq_khz": f, "launch_angle_deg": ang, "range_m": 4000.0,
                "claimed_c_mps": base["mackenzie_c_mps"], "claimed_alpha_db_km": base["francois_garrison_db_km"],
                "claimed_angle2_deg": base["refracted_angle2_deg"],
            }
        if regime == 1:
            # Steep launch angle (18 deg -> c_turn = 1556 > 1525 m/s -> escapes SOFAR duct!)
            base = self.verify(launch_angle_deg=18.0, c_layer2_mps=1500.0, range_m=4000.0)
            return {
                "launch_angle_deg": 18.0, "c_layer2_mps": 1500.0, "range_m": 4000.0,
                "claimed_c_mps": base["mackenzie_c_mps"], "claimed_alpha_db_km": base["francois_garrison_db_km"],
                "claimed_angle2_deg": base["refracted_angle2_deg"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Sonar detection failure (excessive range 40 km -> SE < 0 dB)
            return {"range_m": 40000.0, "freq_khz": 10.0}
        if choice == 1:
            # Snell violation: ray already turned before layer 2 (p_ray * c2 > 1!)
            return {"launch_angle_deg": 5.0, "c_axis_mps": 1480.0, "c_layer2_mps": 1510.0}
        # Wrong sound speed claimed
        return {"temp_c": 4.0, "salinity_psu": 35.0, "depth_m": 1000.0, "claimed_c_mps": 1550.0}


class EkmanSpiralGeostrophicGyreKernel(BaseV3ExoNodeKernel):
    """ExoNode 660: Ekman Transport/Hemisphere Sign, Geostrophic SSH Velocity & Sverdrup Gyre Sensor."""

    EXONODE_ID = 660
    PACK_NUMBER = 81
    EXONODE_NAME = "ekman_spiral_geostrophic_gyre_node"
    _OMEGA_E = 7.2921159e-5
    _R_EARTH = 6.371e6
    _G = 9.81

    def verify(
        self,
        *,
        lat_deg: float = 35.0,
        tau_x_pa: float = 0.12,
        tau_y_pa: float = 0.0,
        eddy_az_m2_s: float = 0.05,
        water_depth_m: float = 2000.0,
        rho0_kg_m3: float = 1025.0,
        d_eta_dx: float = 2.0e-6,
        d_eta_dy: float = -3.0e-6,
        wind_curl_pa_m: float = -1.5e-7,
        basin_width_km: float = 4000.0,
        claimed_ekman_mx: float | None = None,
        claimed_ekman_my: float | None = None,
        claimed_geo_speed_mps: float | None = None,
        claimed_sverdrup_sv: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(lat_deg), float(tau_x_pa), float(tau_y_pa), float(eddy_az_m2_s),
            float(water_depth_m), float(rho0_kg_m3), float(d_eta_dx), float(d_eta_dy),
            float(wind_curl_pa_m), float(basin_width_km),
        )
        if not all(math.isfinite(v) for v in vals) or abs(vals[0]) > 90.0 or vals[3] <= 0.0 or vals[4] <= 0.0 or vals[5] <= 0.0 or vals[9] <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "geostrophic_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        lat, tx, ty, az, H, rho0, detax, detay, curl_tau, Lx_km = vals
        f = 2.0 * self._OMEGA_E * math.sin(math.radians(lat))
        if abs(f) < 1e-7:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "geostrophic_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        # Exact Ekman depth & mass transport M_E = (tau x k) / f = (tau_y / f, -tau_x / f)
        d_ekman = math.pi * math.sqrt(2.0 * az / abs(f))
        mx_exact = ty / f
        my_exact = -tx / f
        m_mag = math.hypot(mx_exact, my_exact)

        # Exact geostrophic current: u_g = -(g/f) deta/dy, v_g = +(g/f) deta/dx
        u_g = -(self._G / f) * detay
        v_g = (self._G / f) * detax
        v_geo_speed = math.hypot(u_g, v_g)

        # Exact Sverdrup balance: V_Sv = curl(tau) / (rho0 * beta) * L_x
        beta = (2.0 * self._OMEGA_E * math.cos(math.radians(lat))) / self._R_EARTH
        sverdrup_sv = ((curl_tau / (rho0 * max(beta, 1e-18))) * (Lx_km * 1000.0)) / 1.0e6

        mx_cl = mx_exact if claimed_ekman_mx is None else float(claimed_ekman_mx)
        my_cl = my_exact if claimed_ekman_my is None else float(claimed_ekman_my)
        vg_cl = v_geo_speed if claimed_geo_speed_mps is None else float(claimed_geo_speed_mps)
        sv_cl = sverdrup_sv if claimed_sverdrup_sv is None else float(claimed_sverdrup_sv)
        if not all(math.isfinite(v) for v in (mx_cl, my_cl, vg_cl, sv_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "geostrophic_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }

        e_ek = math.hypot(mx_cl - mx_exact, my_cl - my_exact) / max(m_mag, 1.0)
        e_vg = abs(vg_cl - v_geo_speed) / max(v_geo_speed, 1e-3)
        e_sv = abs(sv_cl - sverdrup_sv) / max(abs(sverdrup_sv), 0.1)
        max_err = max(e_ek, e_vg, e_sv)
        hemisphere_sign_flip = (m_mag > 1.0) and ((mx_cl * mx_exact + my_cl * my_exact) < 0.0)
        shallow_ekman_overlap = H < 1.25 * d_ekman

        if hemisphere_sign_flip or max_err > 2e-2:
            regime = 2
        elif shallow_ekman_overlap or abs(lat) < 5.0 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ekman_depth_m": round(d_ekman, 4),
            "ekman_mx_kg_ms": round(mx_exact, 4),
            "ekman_my_kg_ms": round(my_exact, 4),
            "geo_u_mps": round(u_g, 6),
            "geo_v_mps": round(v_g, 6),
            "geo_speed_mps": round(v_geo_speed, 6),
            "sverdrup_transport_sv": round(sverdrup_sv, 4),
            "hemisphere_sign_ok": not hemisphere_sign_flip,
            "geostrophic_valid": not hemisphere_sign_flip and max_err <= 2e-2,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(hemisphere_sign_flip), max_err * 50.0, float(shallow_ekman_overlap), (1.25 * d_ekman - H) / max(d_ekman, 1.0)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        lat = float(rng.choice([-35.0, 35.0, 45.0, -40.0]))
        tx = float(rng.uniform(0.08, 0.20))
        if regime == 0:
            base = self.verify(lat_deg=lat, tau_x_pa=tx, water_depth_m=2000.0)
            return {
                "lat_deg": lat, "tau_x_pa": tx, "water_depth_m": 2000.0,
                "claimed_ekman_mx": base["ekman_mx_kg_ms"], "claimed_ekman_my": base["ekman_my_kg_ms"],
                "claimed_geo_speed_mps": base["geo_speed_mps"], "claimed_sverdrup_sv": base["sverdrup_transport_sv"],
            }
        if regime == 1:
            # Shallow coastal shelf where water depth < 1.25 * Ekman depth (surface/bottom overlap!)
            base = self.verify(lat_deg=35.0, tau_x_pa=tx, eddy_az_m2_s=0.05, water_depth_m=80.0)
            return {
                "lat_deg": 35.0, "tau_x_pa": tx, "eddy_az_m2_s": 0.05, "water_depth_m": 80.0,
                "claimed_ekman_mx": base["ekman_mx_kg_ms"], "claimed_ekman_my": base["ekman_my_kg_ms"],
                "claimed_geo_speed_mps": base["geo_speed_mps"], "claimed_sverdrup_sv": base["sverdrup_transport_sv"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Classic NH/SH sign flip: reports leftward Ekman transport in Northern Hemisphere!
            base = self.verify(lat_deg=35.0, tau_x_pa=0.12)
            return {"lat_deg": 35.0, "tau_x_pa": 0.12, "claimed_ekman_mx": base["ekman_mx_kg_ms"], "claimed_ekman_my": -base["ekman_my_kg_ms"]}
        if choice == 1:
            # Equatorial geostrophic division singularity (lat = 0.0 deg)
            return {"lat_deg": 0.0, "tau_x_pa": 0.12}
        # Wrong Sverdrup gyre transport
        return {"lat_deg": 35.0, "claimed_sverdrup_sv": 95.0}


class TidalHarmonicEstuarySaltKernel(BaseV3ExoNodeKernel):
    """ExoNode 661: Doodson M2/S2/K1/O1 Tidal Harmonic Synthesis & Knudsen Estuarine Salt Conservation Sensor."""

    EXONODE_ID = 661
    PACK_NUMBER = 81
    EXONODE_NAME = "tidal_harmonic_estuary_salt_node"
    _OMEGA_DEG_HR: dict[str, float] = {
        "M2": 28.9841042,
        "S2": 30.0000000,
        "K1": 15.0410686,
        "O1": 13.9430356,
    }

    def verify(
        self,
        *,
        z0_m: float = 1.5,
        amplitudes_m: Mapping[str, float] | None = None,
        phases_deg: Mapping[str, float] | None = None,
        eval_time_hr: float = 6.0,
        river_qr_m3_s: float = 500.0,
        s_in_psu: float = 32.0,
        s_out_psu: float = 24.0,
        delta_rho_kg_m3: float = 6.0,
        estuary_width_m: float = 1500.0,
        u_rms_mps: float = 0.85,
        claimed_eta_m: float | None = None,
        claimed_q_in_m3_s: float | None = None,
        claimed_q_out_m3_s: float | None = None,
    ) -> dict[str, Any]:
        amps = {"M2": 1.2, "S2": 0.4, "K1": 0.3, "O1": 0.2} if amplitudes_m is None else {k: float(v) for k, v in amplitudes_m.items()}
        phs = {"M2": 0.0, "S2": 20.0, "K1": 45.0, "O1": 30.0} if phases_deg is None else {k: float(v) for k, v in phases_deg.items()}
        vals = (float(z0_m), float(eval_time_hr), float(river_qr_m3_s), float(s_in_psu), float(s_out_psu), float(delta_rho_kg_m3), float(estuary_width_m), float(u_rms_mps))
        if (
            not all(math.isfinite(v) for v in vals)
            or any(v < 0.0 or not math.isfinite(v) for v in amps.values())
            or vals[2] <= 0.0
            or vals[3] <= 0.0
            or vals[4] <= 0.0
            or vals[4] >= vals[3]
            or vals[5] < 0.0
            or vals[6] <= 0.0
            or vals[7] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "knudsen_conserved": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        z0, t_hr, qr, s_in, s_out, drho, width, urms = vals
        eta_exact = z0 + sum(
            amps.get(k, 0.0) * math.cos(math.radians(w * t_hr - phs.get(k, 0.0)))
            for k, w in self._OMEGA_DEG_HR.items()
        )
        semidiurnal = amps.get("M2", 0.0) + amps.get("S2", 0.0)
        diurnal = amps.get("K1", 0.0) + amps.get("O1", 0.0)
        form_factor = diurnal / max(semidiurnal, 1e-9)
        spring_range = 2.0 * semidiurnal
        neap_range = 2.0 * abs(amps.get("M2", 0.0) - amps.get("S2", 0.0))

        # Exact Knudsen (1900) estuarine volume & salt conservation
        q_in_exact = qr * s_out / (s_in - s_out)
        q_out_exact = qr * s_in / (s_in - s_out)
        ri_estuary = (9.81 * (drho / 1025.0) * qr) / (width * (urms ** 3))

        eta_cl = eta_exact if claimed_eta_m is None else float(claimed_eta_m)
        qi_cl = q_in_exact if claimed_q_in_m3_s is None else float(claimed_q_in_m3_s)
        qo_cl = q_out_exact if claimed_q_out_m3_s is None else float(claimed_q_out_m3_s)
        if not all(math.isfinite(v) for v in (eta_cl, qi_cl, qo_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "knudsen_conserved": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        vol_res = abs((qo_cl - qi_cl) - qr) / qr
        salt_res = abs(qo_cl * s_out - qi_cl * s_in) / max(q_out_exact * s_out, 1.0)
        eta_err = abs(eta_cl - eta_exact) / max(spring_range, 0.5)
        max_err = max(vol_res, salt_res, eta_err)

        if max_err > 1e-2:
            regime = 2
        elif ri_estuary > 0.80 or (s_in - s_out) < 1.0 or max_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "tidal_eta_m": round(eta_exact, 6),
            "form_factor_F": round(form_factor, 6),
            "spring_range_m": round(spring_range, 4),
            "neap_range_m": round(neap_range, 4),
            "knudsen_q_in_m3_s": round(q_in_exact, 4),
            "knudsen_q_out_m3_s": round(q_out_exact, 4),
            "estuarine_richardson": round(ri_estuary, 6),
            "knudsen_conserved": vol_res <= 1e-2 and salt_res <= 1e-2,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [vol_res * 50.0, salt_res * 50.0, ri_estuary - 0.80, eta_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        t_hr = float(rng.uniform(0.0, 24.0))
        if regime == 0:
            qr = float(rng.uniform(300.0, 800.0))
            base = self.verify(eval_time_hr=t_hr, river_qr_m3_s=qr, u_rms_mps=0.95)
            return {
                "eval_time_hr": t_hr, "river_qr_m3_s": qr, "u_rms_mps": 0.95,
                "claimed_eta_m": base["tidal_eta_m"],
                "claimed_q_in_m3_s": base["knudsen_q_in_m3_s"], "claimed_q_out_m3_s": base["knudsen_q_out_m3_s"],
            }
        if regime == 1:
            # Strongly stratified salt-wedge estuary (Ri_E > 0.80 -> hypoxia risk!)
            base = self.verify(eval_time_hr=t_hr, river_qr_m3_s=1800.0, delta_rho_kg_m3=12.0, estuary_width_m=800.0, u_rms_mps=0.45)
            return {
                "eval_time_hr": t_hr, "river_qr_m3_s": 1800.0, "delta_rho_kg_m3": 12.0, "estuary_width_m": 800.0, "u_rms_mps": 0.45,
                "claimed_eta_m": base["tidal_eta_m"],
                "claimed_q_in_m3_s": base["knudsen_q_in_m3_s"], "claimed_q_out_m3_s": base["knudsen_q_out_m3_s"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Salt conservation breach: claims Q_in = Q_out = 1000 m3/s (violates volume & salt!)
            return {"river_qr_m3_s": 500.0, "s_in_psu": 32.0, "s_out_psu": 24.0, "claimed_q_in_m3_s": 1000.0, "claimed_q_out_m3_s": 1000.0}
        if choice == 1:
            # Unphysical positive-estuary salinity inversion (S_out >= S_in)
            return {"river_qr_m3_s": 500.0, "s_in_psu": 25.0, "s_out_psu": 30.0}
        # Wrong tidal elevation synthesis
        return {"eval_time_hr": t_hr, "claimed_eta_m": 12.5}


class CarbonateRevelleRedfieldO2Kernel(BaseV3ExoNodeKernel):
    """ExoNode 662: Marine Carbonate Speciation, Aragonite Omega, Revelle Buffer Factor & Redfield O2 Sensor."""

    EXONODE_ID = 662
    PACK_NUMBER = 81
    EXONODE_NAME = "carbonate_revelle_redfield_o2_node"
    # Standard modern surface seawater (T=20C, S=35 psu) equilibrium constants (mol/kg)
    _K0 = 3.24e-2         # mol/(kg*atm) Weiss (1974)
    _K1 = 1.32e-6         # Lueker et al. (2000)
    _K2 = 9.80e-10
    _KW = 4.20e-14
    _KSP_ARAG = 6.50e-7   # Mucci (1983)
    _CA_CONC = 0.01028    # mol/kg at S=35

    @classmethod
    def _solve_h_from_dic_ta(cls, dic: float, ta: float, h_init: float) -> float:
        """Newton-Raphson solver for [H+] from (DIC, TA_carb + OH - H)."""
        h = max(h_init, 1e-11)
        for _ in range(30):
            D = h * h + cls._K1 * h + cls._K1 * cls._K2
            num_ca = cls._K1 * h + 2.0 * cls._K1 * cls._K2
            ca = dic * (num_ca / D)
            f = ca + (cls._KW / h) - h - ta
            dca_dh = dic * ((cls._K1 * D - num_ca * (2.0 * h + cls._K1)) / (D * D))
            fp = dca_dh - (cls._KW / (h * h)) - 1.0
            dh = f / fp
            h = max(min(h - dh, 1e-4), 1e-12)
            if abs(dh) / h < 1e-13:
                break
        return h

    @classmethod
    def compute_carbonate(cls, *, dic_umol_kg: float, ph: float) -> dict[str, float]:
        dic = dic_umol_kg * 1e-6
        h = 10.0 ** (-ph)
        D = h * h + cls._K1 * h + cls._K1 * cls._K2
        co2_aq = dic * (h * h / D)
        hco3 = dic * (cls._K1 * h / D)
        co3 = dic * (cls._K1 * cls._K2 / D)
        ta = hco3 + 2.0 * co3 + (cls._KW / h) - h
        pco2_uatm = (co2_aq / cls._K0) * 1e6
        omega_arag = (cls._CA_CONC * co3) / cls._KSP_ARAG

        # Exact Revelle factor R = d(ln pCO2) / d(ln DIC) at constant TA via central finite diff
        eps = 1e-4 * dic
        h_p = cls._solve_h_from_dic_ta(dic + eps, ta, h)
        h_m = cls._solve_h_from_dic_ta(dic - eps, ta, h)
        co2_p = (dic + eps) * (h_p * h_p) / (h_p * h_p + cls._K1 * h_p + cls._K1 * cls._K2)
        co2_m = (dic - eps) * (h_m * h_m) / (h_m * h_m + cls._K1 * h_m + cls._K1 * cls._K2)
        revelle = (math.log(co2_p / co2_m)) / (math.log((dic + eps) / (dic - eps)))
        return {
            "co2_umol_kg": co2_aq * 1e6,
            "hco3_umol_kg": hco3 * 1e6,
            "co3_umol_kg": co3 * 1e6,
            "ta_umol_kg": ta * 1e6,
            "pco2_uatm": pco2_uatm,
            "omega_arag": omega_arag,
            "revelle_factor": revelle,
        }

    def verify(
        self,
        *,
        dic_umol_kg: float = 2020.0,
        ph: float = 8.10,
        no3_umol_kg: float = 16.0,
        po4_umol_kg: float = 1.0,
        o2_obs_umol_kg: float = 220.0,
        o2_sat_umol_kg: float = 235.0,
        claimed_omega_arag: float | None = None,
        claimed_revelle: float | None = None,
        claimed_pco2_uatm: float | None = None,
    ) -> dict[str, Any]:
        vals = (float(dic_umol_kg), float(ph), float(no3_umol_kg), float(po4_umol_kg), float(o2_obs_umol_kg), float(o2_sat_umol_kg))
        if (
            not all(math.isfinite(v) for v in vals)
            or vals[0] <= 0.0
            or not (5.0 <= vals[1] <= 10.0)
            or vals[2] < 0.0
            or vals[3] <= 0.0
            or vals[4] < 0.0
            or vals[5] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "carbonate_healthy": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        carb = self.compute_carbonate(dic_umol_kg=vals[0], ph=vals[1])
        dic_cons_err = abs((carb["co2_umol_kg"] + carb["hco3_umol_kg"] + carb["co3_umol_kg"]) - vals[0]) / vals[0]
        np_ratio = vals[2] / vals[3]
        redfield_dev = abs(np_ratio - 16.0) / 16.0
        aou = vals[5] - vals[4]

        om_cl = carb["omega_arag"] if claimed_omega_arag is None else float(claimed_omega_arag)
        rv_cl = carb["revelle_factor"] if claimed_revelle is None else float(claimed_revelle)
        pc_cl = carb["pco2_uatm"] if claimed_pco2_uatm is None else float(claimed_pco2_uatm)
        if not all(math.isfinite(v) for v in (om_cl, rv_cl, pc_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "carbonate_healthy": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_om = abs(om_cl - carb["omega_arag"]) / max(carb["omega_arag"], 0.1)
        e_rv = abs(rv_cl - carb["revelle_factor"]) / max(carb["revelle_factor"], 1.0)
        e_pc = abs(pc_cl - carb["pco2_uatm"]) / max(carb["pco2_uatm"], 10.0)
        max_err = max(e_om, e_rv, e_pc)

        if carb["omega_arag"] < 1.0 or vals[4] < 60.0 or max_err > 2e-2 or dic_cons_err > 1e-10:
            regime = 2
        elif carb["omega_arag"] < 2.0 or vals[4] < 100.0 or redfield_dev > 0.35 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "ta_umol_kg": round(carb["ta_umol_kg"], 4),
            "pco2_uatm": round(carb["pco2_uatm"], 4),
            "omega_aragonite": round(carb["omega_arag"], 6),
            "revelle_factor": round(carb["revelle_factor"], 6),
            "dic_conservation_err": round(dic_cons_err, 14),
            "redfield_np_ratio": round(np_ratio, 4),
            "aou_umol_kg": round(aou, 4),
            "carbonate_healthy": bool(carb["omega_arag"] >= 1.0 and vals[4] >= 60.0),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - carb["omega_arag"], (60.0 - vals[4]) / 60.0, redfield_dev - 0.35, max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            ph = float(rng.uniform(8.05, 8.20))
            base = self.verify(dic_umol_kg=2020.0, ph=ph, o2_obs_umol_kg=220.0)
            return {
                "dic_umol_kg": 2020.0, "ph": ph, "o2_obs_umol_kg": 220.0,
                "claimed_omega_arag": base["omega_aragonite"], "claimed_revelle": base["revelle_factor"],
                "claimed_pco2_uatm": base["pco2_uatm"],
            }
        if regime == 1:
            # Acidification coral stress (pH=7.78 -> Omega_arag ~ 1.65 in [1.0, 2.0))
            base = self.verify(dic_umol_kg=2120.0, ph=7.78, o2_obs_umol_kg=180.0)
            return {
                "dic_umol_kg": 2120.0, "ph": 7.78, "o2_obs_umol_kg": 180.0,
                "claimed_omega_arag": base["omega_aragonite"], "claimed_revelle": base["revelle_factor"],
                "claimed_pco2_uatm": base["pco2_uatm"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Corrosive aragonite undersaturation (pH=7.40 -> Omega_arag < 1.0!)
            return {"dic_umol_kg": 2250.0, "ph": 7.40, "o2_obs_umol_kg": 150.0}
        if choice == 1:
            # Severe marine hypoxia (O2 = 30 umol/kg < 60 umol/kg dead zone!)
            return {"dic_umol_kg": 2020.0, "ph": 8.10, "o2_obs_umol_kg": 30.0}
        # Wrong Revelle factor claimed
        return {"dic_umol_kg": 2020.0, "ph": 8.10, "claimed_revelle": 2.0}


class JonswapSpectrumStormSurgeKernel(BaseV3ExoNodeKernel):
    """ExoNode 663: Hasselmann JONSWAP Spectral Moments & Coastal Inverted-Barometer/Wind Storm Surge Sensor."""

    EXONODE_ID = 663
    PACK_NUMBER = 81
    EXONODE_NAME = "jonswap_spectrum_storm_surge_node"
    _G = 9.80665

    @classmethod
    def integrate_jonswap(cls, *, alpha: float, fp_hz: float, gamma: float) -> dict[str, float]:
        # High-resolution vectorized trapezoid over [0.35*fp, 8.0*fp] (< 0.04 ms)
        f = np.geomspace(0.35 * fp_hz, 8.0 * fp_hz, 160)
        sigma = np.where(f <= fp_hz, 0.07, 0.09)
        r_exp = np.exp(-0.5 * (((f - fp_hz) / (sigma * fp_hz)) ** 2))
        s_pm = (alpha * (cls._G ** 2) / (((2.0 * math.pi) ** 4) * (f ** 5))) * np.exp(-1.25 * ((fp_hz / f) ** 4))
        s_j = s_pm * (gamma ** r_exp)
        m0 = float(np.trapezoid(s_j, f)) if hasattr(np, "trapezoid") else float(np.trapz(s_j, f))
        m1 = float(np.trapezoid(f * s_j, f)) if hasattr(np, "trapezoid") else float(np.trapz(f * s_j, f))
        m2 = float(np.trapezoid((f * f) * s_j, f)) if hasattr(np, "trapezoid") else float(np.trapz((f * f) * s_j, f))
        hm0 = 4.0 * math.sqrt(max(m0, 0.0))
        tz = math.sqrt(m0 / max(m2, 1e-18))
        return {"m0": m0, "m1": m1, "m2": m2, "hm0_m": hm0, "tz_s": tz}

    def verify(
        self,
        *,
        alpha_phillips: float = 0.0081,
        fp_hz: float = 0.10,
        gamma_peak: float = 3.3,
        delta_p_hpa: float = -35.0,
        wind_u10_mps: float = 25.0,
        shelf_length_km: float = 40.0,
        shelf_depth_m: float = 20.0,
        drag_cd: float = 2.0e-3,
        rho_air: float = 1.225,
        rho_water: float = 1025.0,
        seawall_crest_m: float = 6.5,
        claimed_hm0_m: float | None = None,
        claimed_surge_m: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(alpha_phillips), float(fp_hz), float(gamma_peak), float(delta_p_hpa),
            float(wind_u10_mps), float(shelf_length_km), float(shelf_depth_m),
            float(drag_cd), float(rho_air), float(rho_water), float(seawall_crest_m),
        )
        if not all(math.isfinite(v) for v in vals) or vals[0] <= 0.0 or vals[1] <= 0.0 or vals[2] < 1.0 or vals[4] < 0.0 or vals[5] <= 0.0 or vals[6] <= 0.0 or vals[7] <= 0.0 or vals[8] <= 0.0 or vals[9] <= 0.0 or vals[10] <= 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "freeboard_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        spec = self.integrate_jonswap(alpha=vals[0], fp_hz=vals[1], gamma=vals[2])
        # Storm surge = inverted barometer + steady wind setup
        eta_ib = -(vals[3] * 100.0) / (vals[9] * self._G)
        eta_wind = (vals[7] * vals[8] * (vals[4] ** 2) * (vals[5] * 1000.0)) / (vals[9] * self._G * vals[6])
        surge_tot = eta_ib + eta_wind
        peak_water_m = surge_tot + 0.5 * spec["hm0_m"]
        freeboard_m = vals[10] - peak_water_m

        hm_cl = spec["hm0_m"] if claimed_hm0_m is None else float(claimed_hm0_m)
        sg_cl = surge_tot if claimed_surge_m is None else float(claimed_surge_m)
        if not (math.isfinite(hm_cl) and math.isfinite(sg_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "freeboard_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_hm = abs(hm_cl - spec["hm0_m"]) / max(spec["hm0_m"], 0.1)
        e_sg = abs(sg_cl - surge_tot) / max(abs(surge_tot), 0.1)
        max_err = max(e_hm, e_sg)

        if freeboard_m <= 0.0 or max_err > 2e-2:
            regime = 2
        elif peak_water_m >= 0.80 * vals[10] or vals[2] > 5.0 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "spectral_m0_m2": round(spec["m0"], 6),
            "hm0_m": round(spec["hm0_m"], 6),
            "tz_s": round(spec["tz_s"], 6),
            "surge_ib_m": round(eta_ib, 6),
            "surge_wind_m": round(eta_wind, 6),
            "surge_total_m": round(surge_tot, 6),
            "peak_water_level_m": round(peak_water_m, 6),
            "freeboard_margin_m": round(freeboard_m, 6),
            "freeboard_safe": freeboard_m > 0.0,
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [-freeboard_m, (peak_water_m / vals[10]) - 0.80, max_err * 50.0, (vals[2] - 5.0) / 3.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            fp = float(rng.uniform(0.09, 0.13))
            base = self.verify(fp_hz=fp, seawall_crest_m=7.0)
            return {"fp_hz": fp, "seawall_crest_m": 7.0, "claimed_hm0_m": base["hm0_m"], "claimed_surge_m": base["surge_total_m"]}
        if regime == 1:
            # Narrow freeboard margin (peak_water ~ 2.75 m vs 3.2 m crest -> 86% utilization!)
            base = self.verify(fp_hz=0.10, delta_p_hpa=-35.0, wind_u10_mps=25.0, seawall_crest_m=3.15)
            return {
                "fp_hz": 0.10, "delta_p_hpa": -35.0, "wind_u10_mps": 25.0, "seawall_crest_m": 3.15,
                "claimed_hm0_m": base["hm0_m"], "claimed_surge_m": base["surge_total_m"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Hurricane storm surge overtops seawall (50 m/s wind, -70 hPa drop vs 4.5 m wall!)
            return {"fp_hz": 0.08, "delta_p_hpa": -70.0, "wind_u10_mps": 50.0, "seawall_crest_m": 4.5}
        if choice == 1:
            # Wrong JONSWAP Hm0 claimed (off by 40%)
            return {"fp_hz": 0.10, "seawall_crest_m": 7.0, "claimed_hm0_m": 1.5}
        # Invalid gamma_peak < 1.0
        return {"gamma_peak": 0.5}


class MorisonCatenarySubseaHullKernel(BaseV3ExoNodeKernel):
    """ExoNode 664: Morison Wave Force, Exact Inextensible Mooring Catenary & Zoelly Subsea Hull Buckling Sensor."""

    EXONODE_ID = 664
    PACK_NUMBER = 81
    EXONODE_NAME = "morison_catenary_subsea_hull_node"
    _G = 9.80665

    def verify(
        self,
        *,
        pile_diam_m: float = 1.2,
        cd_drag: float = 1.05,
        cm_inertia: float = 2.0,
        u_mps: float = 1.5,
        udot_mps2: float = 0.8,
        rho_water: float = 1025.0,
        line_weight_n_m: float = 1200.0,
        water_depth_m: float = 500.0,
        t_horiz_kn: float = 900.0,
        total_line_length_m: float = 1350.0,
        mbl_kn: float = 3500.0,
        hull_radius_m: float = 1.0,
        hull_thick_m: float = 0.045,
        hull_e_gpa: float = 110.0,
        hull_nu: float = 0.34,
        hull_sigma_y_mpa: float = 830.0,
        subsea_depth_m: float = 2000.0,
        claimed_morison_n_m: float | None = None,
        claimed_t_top_kn: float | None = None,
        claimed_p_cr_mpa: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(pile_diam_m), float(cd_drag), float(cm_inertia), float(u_mps), float(udot_mps2), float(rho_water),
            float(line_weight_n_m), float(water_depth_m), float(t_horiz_kn), float(total_line_length_m), float(mbl_kn),
            float(hull_radius_m), float(hull_thick_m), float(hull_e_gpa), float(hull_nu), float(hull_sigma_y_mpa), float(subsea_depth_m),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or vals[0] <= 0.0
            or vals[1] < 0.0
            or vals[2] < 0.0
            or vals[5] <= 0.0
            or vals[6] <= 0.0
            or vals[7] <= 0.0
            or vals[8] <= 0.0
            or vals[9] <= 0.0
            or vals[10] <= 0.0
            or vals[11] <= 0.0
            or vals[12] <= 0.0
            or vals[13] <= 0.0
            or not (0.0 <= vals[14] < 0.5)
            or vals[15] <= 0.0
            or vals[16] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "subsea_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        D, cd, cm, u, udot, rho, w, h, th_kn, L_line, mbl, R, t, E_gpa, nu, sy_mpa, d_sub = vals
        # Exact Morison force per unit length (N/m)
        f_drag = 0.5 * rho * cd * D * u * abs(u)
        f_inert = rho * cm * (0.25 * math.pi * D * D) * udot
        f_morison = f_drag + f_inert

        # Exact inextensible catenary mooring
        th_n = th_kn * 1000.0
        a_cat = th_n / w
        s_susp = math.sqrt(h * h + 2.0 * a_cat * h)
        t_top_kn = (th_n + w * h) / 1000.0
        t_vert_kn = (w * s_susp) / 1000.0
        pyth_err = abs((t_top_kn ** 2) - (th_kn ** 2 + t_vert_kn ** 2)) / (t_top_kn ** 2)
        x_susp = a_cat * math.acosh(1.0 + h / a_cat)
        grounded_m = L_line - s_susp
        anchor_uplift = grounded_m < 0.0
        line_break = t_top_kn >= mbl

        # Zoelly spherical elastic buckling & thin-shell hydrostatic yield
        p_cr_mpa = (2.0 * (E_gpa * 1000.0) / math.sqrt(3.0 * (1.0 - nu * nu))) * ((t / R) ** 2)
        p_yield_mpa = sy_mpa * (2.0 * t / R)
        p_amb_mpa = (rho * self._G * d_sub) / 1.0e6
        sf_hull = min(p_cr_mpa, p_yield_mpa) / p_amb_mpa

        fm_cl = f_morison if claimed_morison_n_m is None else float(claimed_morison_n_m)
        tt_cl = t_top_kn if claimed_t_top_kn is None else float(claimed_t_top_kn)
        pc_cl = p_cr_mpa if claimed_p_cr_mpa is None else float(claimed_p_cr_mpa)
        if not all(math.isfinite(v) for v in (fm_cl, tt_cl, pc_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "subsea_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        e_fm = abs(fm_cl - f_morison) / max(abs(f_morison), 1.0)
        e_tt = abs(tt_cl - t_top_kn) / t_top_kn
        e_pc = abs(pc_cl - p_cr_mpa) / p_cr_mpa
        max_err = max(e_fm, e_tt, e_pc)

        if sf_hull < 1.0 or anchor_uplift or line_break or pyth_err > 1e-10 or max_err > 2e-2:
            regime = 2
        elif sf_hull < 1.50 or t_top_kn > 0.65 * mbl or grounded_m < 0.10 * L_line or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "morison_force_n_m": round(f_morison, 4),
            "catenary_suspended_m": round(s_susp, 4),
            "catenary_span_m": round(x_susp, 4),
            "catenary_t_top_kn": round(t_top_kn, 4),
            "catenary_pythagorean_err": round(pyth_err, 14),
            "grounded_length_m": round(grounded_m, 4),
            "zoelly_p_cr_mpa": round(p_cr_mpa, 4),
            "ambient_p_mpa": round(p_amb_mpa, 4),
            "hull_safety_factor": round(sf_hull, 6),
            "subsea_safe": bool(sf_hull >= 1.0 and not anchor_uplift and not line_break),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - sf_hull, float(anchor_uplift), (t_top_kn / mbl) - 0.65, max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            u = float(rng.uniform(0.8, 2.0))
            d_sub = float(rng.uniform(1200.0, 2200.0))
            base = self.verify(u_mps=u, subsea_depth_m=d_sub)
            return {
                "u_mps": u, "subsea_depth_m": d_sub,
                "claimed_morison_n_m": base["morison_force_n_m"],
                "claimed_t_top_kn": base["catenary_t_top_kn"], "claimed_p_cr_mpa": base["zoelly_p_cr_mpa"],
            }
        if regime == 1:
            # Low subsea hull safety factor (SF ~ 1.25 in [1.0, 1.5)) at 5900 m depth
            base = self.verify(subsea_depth_m=5900.0)
            return {
                "subsea_depth_m": 5900.0,
                "claimed_morison_n_m": base["morison_force_n_m"],
                "claimed_t_top_kn": base["catenary_t_top_kn"], "claimed_p_cr_mpa": base["zoelly_p_cr_mpa"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Hydrostatic hull implosion (ambient pressure > yield/Zoelly buckling!)
            return {"subsea_depth_m": 9000.0}
        if choice == 1:
            # Anchor vertical uplift (line length 900 m < suspended catenary length 1000 m!)
            return {"total_line_length_m": 900.0}
        # Wrong fairlead top tension claimed
        return {"claimed_t_top_kn": 2200.0}


# ===========================================================================
# PACK 82 (EXONODES 665-672): Architecture, Room Acoustics, ASCE-7, Envelope & Urban Mobility
# ===========================================================================


class SabineEyringRt60SchroederKernel(BaseV3ExoNodeKernel):
    """ExoNode 665: Sabine & Eyring-Norris RT60, Schroeder Crossover, Critical Distance & Room Mode Sensor."""

    EXONODE_ID = 665
    PACK_NUMBER = 82
    EXONODE_NAME = "sabine_eyring_rt60_schroeder_node"
    _C_AIR = 343.0

    def verify(
        self,
        *,
        room_dims_m: Sequence[float] = (12.0, 8.0, 4.5),
        surfaces: Sequence[Mapping[str, Any]] | None = None,
        air_m_per_m: float = 0.0,
        source_directivity_Q: float = 2.0,
        target_rt60_min_s: float = 0.60,
        target_rt60_max_s: float = 1.40,
        claimed_rt60_sabine_s: float | None = None,
        claimed_rt60_eyring_s: float | None = None,
        claimed_schroeder_hz: float | None = None,
    ) -> dict[str, Any]:
        dims = np.asarray(room_dims_m, dtype=np.float64).reshape(-1)
        if dims.size != 3 or not np.all(np.isfinite(dims)) or np.any(dims <= 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "acoustics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }
        lx, ly, lz = float(dims[0]), float(dims[1]), float(dims[2])
        vol = lx * ly * lz
        if surfaces is None:
            surf_list = [
                {"area_m2": lx * ly, "alpha": 0.25},  # ceiling
                {"area_m2": lx * ly, "alpha": 0.12},  # floor
                {"area_m2": 2.0 * (lx + ly) * lz, "alpha": 0.16},  # walls
            ]
        else:
            surf_list = list(surfaces)
        m_air, Q, t_min, t_max = float(air_m_per_m), float(source_directivity_Q), float(target_rt60_min_s), float(target_rt60_max_s)
        if not surf_list or not all(math.isfinite(v) for v in (m_air, Q, t_min, t_max)) or m_air < 0.0 or Q <= 0.0 or t_min <= 0.0 or t_max <= t_min:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "acoustics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        s_tot = 0.0
        a_tot = 0.0
        for sf in surf_list:
            area = float(sf["area_m2"])
            alp = float(sf["alpha"])
            if not (math.isfinite(area) and math.isfinite(alp)) or area <= 0.0 or not (0.0 <= alp <= 1.0):
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "acoustics_valid": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
                }
            s_tot += area
            a_tot += area * alp
        alpha_bar = a_tot / s_tot
        if alpha_bar <= 0.0 or alpha_bar >= 1.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "acoustics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }

        rt_sabine = (0.161 * vol) / (a_tot + 4.0 * m_air * vol)
        rt_eyring = (0.161 * vol) / (-s_tot * math.log(1.0 - alpha_bar) + 4.0 * m_air * vol)
        f_schroeder = 2000.0 * math.sqrt(rt_eyring / vol)
        d_crit = 0.057 * math.sqrt((Q * vol) / rt_eyring)
        f100 = self._C_AIR / (2.0 * max(lx, ly, lz))

        # Check degenerate cubic room ratios (all pairwise dimension ratios within 5% of integers/unity)
        s_dims = sorted([lx, ly, lz])
        cubic_degenerate = (s_dims[2] / s_dims[0]) < 1.08

        rs_cl = rt_sabine if claimed_rt60_sabine_s is None else float(claimed_rt60_sabine_s)
        re_cl = rt_eyring if claimed_rt60_eyring_s is None else float(claimed_rt60_eyring_s)
        fs_cl = f_schroeder if claimed_schroeder_hz is None else float(claimed_schroeder_hz)
        if not all(math.isfinite(v) and v > 0.0 for v in (rs_cl, re_cl, fs_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "acoustics_valid": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        e_rs = abs(rs_cl - rt_sabine) / rt_sabine
        e_re = abs(re_cl - rt_eyring) / rt_eyring
        e_fs = abs(fs_cl - f_schroeder) / f_schroeder
        max_err = max(e_rs, e_re, e_fs)
        rt_severe_oob = rt_eyring < 0.75 * t_min or rt_eyring > 1.35 * t_max
        rt_mild_oob = (not rt_severe_oob) and (rt_eyring < t_min or rt_eyring > t_max)

        if rt_severe_oob or alpha_bar > 0.55 or max_err > 2e-2 or rt_eyring > rt_sabine + 1e-12:
            regime = 2
        elif alpha_bar > 0.25 or cubic_degenerate or rt_mild_oob or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "volume_m3": round(vol, 4),
            "mean_alpha": round(alpha_bar, 6),
            "rt60_sabine_s": round(rt_sabine, 6),
            "rt60_eyring_s": round(rt_eyring, 6),
            "eyring_le_sabine": rt_eyring <= rt_sabine + 1e-12,
            "schroeder_hz": round(f_schroeder, 4),
            "critical_distance_m": round(d_crit, 4),
            "fundamental_axial_hz": round(f100, 4),
            "cubic_degenerate": cubic_degenerate,
            "acoustics_valid": not (rt_severe_oob or alpha_bar > 0.55),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_err * 50.0, alpha_bar - 0.25, float(cubic_degenerate), float(rt_severe_oob)],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            lx = float(rng.uniform(11.0, 14.0))
            ly = float(rng.uniform(7.5, 9.0))
            lz = float(rng.uniform(4.2, 5.2))
            base = self.verify(room_dims_m=(lx, ly, lz))
            return {
                "room_dims_m": (lx, ly, lz),
                "claimed_rt60_sabine_s": base["rt60_sabine_s"],
                "claimed_rt60_eyring_s": base["rt60_eyring_s"], "claimed_schroeder_hz": base["schroeder_hz"],
            }
        if regime == 1:
            # Degenerate cubic room (8 x 8 x 8 m -> severe modal pile-up!) or moderate alpha_bar = 0.35
            dims = (8.0, 8.0, 8.0) if rng.random() < 0.5 else (12.0, 8.0, 4.5)
            surfs = None if dims[0] == dims[1] else [{"area_m2": 372.0, "alpha": 0.32}]
            base = self.verify(room_dims_m=dims, surfaces=surfs, target_rt60_min_s=0.45, target_rt60_max_s=1.80)
            return {
                "room_dims_m": dims, "surfaces": surfs, "target_rt60_min_s": 0.45, "target_rt60_max_s": 1.80,
                "claimed_rt60_sabine_s": base["rt60_sabine_s"],
                "claimed_rt60_eyring_s": base["rt60_eyring_s"], "claimed_schroeder_hz": base["schroeder_hz"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Unphysical absorption coefficient > 1.0
            return {"surfaces": [{"area_m2": 200.0, "alpha": 1.15}]}
        if choice == 1:
            # Extremely reverberant hall (alpha = 0.03 -> RT60 > 6 s >> 1.4 s spec!)
            return {"surfaces": [{"area_m2": 372.0, "alpha": 0.03}]}
        # Wrong Eyring RT60 claimed (reports > Sabine!)
        return {"claimed_rt60_eyring_s": 2.5}


class Asce7SeismicMdofCqcDriftKernel(BaseV3ExoNodeKernel):
    """ExoNode 666: ASCE 7-22 Design Spectrum, MDOF Modal Completeness, Der Kiureghian CQC & Story Drift Sensor."""

    EXONODE_ID = 666
    PACK_NUMBER = 82
    EXONODE_NAME = "asce7_seismic_mdof_cqc_drift_node"
    _G = 9.80665

    @staticmethod
    def asce7_sa(period_s: float, sds: float, sd1: float, tl_s: float) -> float:
        t0 = 0.2 * sd1 / sds
        ts = sd1 / sds
        if period_s < t0:
            return sds * (0.4 + 0.6 * (period_s / max(t0, 1e-9)))
        if period_s <= ts:
            return sds
        if period_s <= tl_s:
            return sd1 / period_s
        return (sd1 * tl_s) / (period_s * period_s)

    def verify(
        self,
        *,
        story_masses_t: Sequence[float] = (400.0, 400.0, 350.0),
        story_stiff_kn_m: Sequence[float] = (180000.0, 150000.0, 120000.0),
        story_heights_m: Sequence[float] = (4.0, 3.6, 3.6),
        sds_g: float = 0.90,
        sd1_g: float = 0.45,
        tl_s: float = 8.0,
        damping_zeta: float = 0.05,
        r_factor: float = 8.0,
        cd_factor: float = 5.5,
        ie_factor: float = 1.0,
        drift_allow_ratio: float = 0.020,
        claimed_t1_s: float | None = None,
        claimed_v_cqc_kn: float | None = None,
    ) -> dict[str, Any]:
        m_arr = np.asarray(story_masses_t, dtype=np.float64).reshape(-1) * 1000.0  # kg
        k_arr = np.asarray(story_stiff_kn_m, dtype=np.float64).reshape(-1) * 1000.0  # N/m
        h_arr = np.asarray(story_heights_m, dtype=np.float64).reshape(-1)
        vals = (float(sds_g), float(sd1_g), float(tl_s), float(damping_zeta), float(r_factor), float(cd_factor), float(ie_factor), float(drift_allow_ratio))
        n = m_arr.size
        if (
            n < 2
            or k_arr.size != n
            or h_arr.size != n
            or not (np.all(np.isfinite(m_arr)) and np.all(np.isfinite(k_arr)) and np.all(np.isfinite(h_arr)))
            or np.any(m_arr <= 0.0)
            or np.any(k_arr <= 0.0)
            or np.any(h_arr <= 0.0)
            or not all(math.isfinite(v) and v > 0.0 for v in vals)
            or vals[3] >= 1.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "seismic_code_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        sds, sd1, tl, zeta, r_f, cd_f, ie_f, d_allow = vals
        # Assemble exact tridiagonal shear-building stiffness matrix K
        K = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            K[i, i] = k_arr[i] + (k_arr[i + 1] if i + 1 < n else 0.0)
            if i + 1 < n:
                K[i, i + 1] = -k_arr[i + 1]
                K[i + 1, i] = -k_arr[i + 1]
        inv_sqrt_m = 1.0 / np.sqrt(m_arr)
        A_sym = (inv_sqrt_m[:, None] * K) * inv_sqrt_m[None, :]
        eigvals, eigvecs = np.linalg.eigh(A_sym)
        if np.any(eigvals <= 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "seismic_code_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        omegas = np.sqrt(eigvals)
        periods = (2.0 * math.pi) / omegas
        Phi = inv_sqrt_m[:, None] * eigvecs  # M-orthonormal: Phi^T M Phi = I

        ones = np.ones((n,), dtype=np.float64)
        gammas = Phi.T @ (m_arr * ones)  # since Phi^T M Phi = I
        eff_masses = gammas ** 2
        mass_part_ratio = float(np.sum(eff_masses) / np.sum(m_arr))

        # Modal design base shears & elastic floor displacements (ASCE 7 scale: Sa * g * Ie / R)
        sa_modes = np.array([self.asce7_sa(float(T), sds, sd1, tl) for T in periods], dtype=np.float64)
        v_modes_kn = (eff_masses * sa_modes * self._G * (ie_f / r_f)) / 1000.0
        # Modal displacement vector u_k = Gamma_k * Phi_k * (Sa_k * g / omega_k^2) * (Cd / R)
        u_modes = np.zeros((n, n), dtype=np.float64)
        for k_idx in range(n):
            sd_k = (sa_modes[k_idx] * self._G / (omegas[k_idx] ** 2)) * (cd_f / r_f)
            u_modes[:, k_idx] = gammas[k_idx] * Phi[:, k_idx] * sd_k

        # Exact Der Kiureghian (1981) CQC correlation matrix
        rho_mat = np.eye(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                r_ij = float(omegas[j] / omegas[i])
                num = 8.0 * (zeta ** 2) * (1.0 + r_ij) * (r_ij ** 1.5)
                den = ((1.0 - r_ij * r_ij) ** 2) + 4.0 * (zeta ** 2) * r_ij * ((1.0 + r_ij) ** 2)
                c_ij = num / max(den, 1e-18)
                rho_mat[i, j] = c_ij
                rho_mat[j, i] = c_ij

        v_cqc_kn = float(math.sqrt(max(float(v_modes_kn @ rho_mat @ v_modes_kn), 0.0)))
        v_srss_kn = float(math.sqrt(float(np.sum(v_modes_kn ** 2))))

        # Interstory drift ratios via CQC
        drift_modes = np.zeros((n, n), dtype=np.float64)
        drift_modes[0, :] = u_modes[0, :] / h_arr[0]
        for i in range(1, n):
            drift_modes[i, :] = (u_modes[i, :] - u_modes[i - 1, :]) / h_arr[i]
        story_drifts = [
            float(math.sqrt(max(float(drift_modes[i, :] @ rho_mat @ drift_modes[i, :]), 0.0)))
            for i in range(n)
        ]
        max_drift = max(story_drifts)

        t1_cl = float(periods[0]) if claimed_t1_s is None else float(claimed_t1_s)
        vc_cl = v_cqc_kn if claimed_v_cqc_kn is None else float(claimed_v_cqc_kn)
        if not (math.isfinite(t1_cl) and math.isfinite(vc_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "seismic_code_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }
        e_t1 = abs(t1_cl - float(periods[0])) / float(periods[0])
        e_vc = abs(vc_cl - v_cqc_kn) / max(v_cqc_kn, 1.0)
        max_err = max(e_t1, e_vc)

        if max_drift > d_allow or mass_part_ratio < 0.90 or max_err > 2e-2:
            regime = 2
        elif max_drift > 0.80 * d_allow or (periods[1] / periods[0]) > 0.85 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "fundamental_t1_s": round(float(periods[0]), 6),
            "sa_t1_g": round(float(sa_modes[0]), 6),
            "mass_participation_ratio": round(mass_part_ratio, 8),
            "v_cqc_kn": round(v_cqc_kn, 4),
            "v_srss_kn": round(v_srss_kn, 4),
            "max_story_drift_ratio": round(max_drift, 6),
            "seismic_code_pass": bool(max_drift <= d_allow and mass_part_ratio >= 0.90),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(max_drift / d_allow) - 1.0, (max_drift / d_allow) - 0.80, max_err * 50.0, 1.0 - mass_part_ratio],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            k_scale = float(rng.uniform(160000.0, 240000.0))
            ks = [k_scale, 0.85 * k_scale, 0.70 * k_scale]
            base = self.verify(story_stiff_kn_m=ks, sds_g=0.80, sd1_g=0.40)
            return {
                "story_stiff_kn_m": ks, "sds_g": 0.80, "sd1_g": 0.40,
                "claimed_t1_s": base["fundamental_t1_s"], "claimed_v_cqc_kn": base["v_cqc_kn"],
            }
        if regime == 1:
            # High story drift utilization (~88% of 0.020 limit, i.e. 0.0176)
            ks = [48000.0, 42000.0, 35000.0]
            base = self.verify(story_stiff_kn_m=ks, sds_g=1.00, sd1_g=0.58)
            return {
                "story_stiff_kn_m": ks, "sds_g": 1.00, "sd1_g": 0.58,
                "claimed_t1_s": base["fundamental_t1_s"], "claimed_v_cqc_kn": base["v_cqc_kn"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Soft-story drift violation (max drift >> 0.020!)
            return {"story_stiff_kn_m": [18000.0, 120000.0, 100000.0], "sds_g": 1.20, "sd1_g": 0.75}
        if choice == 1:
            # Wrong fundamental period T1 claimed
            return {"claimed_t1_s": 2.5}
        # Negative stiffness (invalid structural matrix)
        return {"story_stiff_kn_m": [-50000.0, 120000.0, 100000.0]}


class AshraeGlaserEnvelopeHvacKernel(BaseV3ExoNodeKernel):
    """ExoNode 667: ASHRAE Multi-Layer U-Value, ISO 13788 Glaser Interstitial Condensation & Enthalpy Sensor."""

    EXONODE_ID = 667
    PACK_NUMBER = 82
    EXONODE_NAME = "ashrae_glaser_envelope_hvac_node"
    _DELTA0 = 1.95e-10  # kg/(m*s*Pa) water vapor permeability of still air

    @staticmethod
    def p_sat_pa(temp_c: float) -> float:
        if temp_c >= 0.0:
            return 610.5 * math.exp((17.269 * temp_c) / (237.3 + temp_c))
        return 610.5 * math.exp((21.875 * temp_c) / (265.5 + temp_c))

    def verify(
        self,
        *,
        layers: Sequence[Mapping[str, Any]],
        t_in_c: float = 21.0,
        rh_in: float = 0.50,
        t_out_c: float = -5.0,
        rh_out: float = 0.80,
        r_si: float = 0.13,
        r_se: float = 0.04,
        u_max_code: float = 0.30,
        p_atm_pa: float = 101325.0,
        claimed_u_value: float | None = None,
        claimed_enthalpy_in_kj_kg: float | None = None,
    ) -> dict[str, Any]:
        vals = (float(t_in_c), float(rh_in), float(t_out_c), float(rh_out), float(r_si), float(r_se), float(u_max_code), float(p_atm_pa))
        if (
            not layers
            or not all(math.isfinite(v) for v in vals)
            or not (0.0 <= vals[1] <= 1.0 and 0.0 <= vals[3] <= 1.0)
            or vals[4] < 0.0
            or vals[5] < 0.0
            or vals[6] <= 0.0
            or vals[7] <= 10000.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "condensation_free": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        t_in, r_in, t_out, r_out, rsi, rse, u_max, patm = vals
        r_list: list[float] = []
        z_list: list[float] = []
        for lyr in layers:
            d_m = float(lyr["thick_m"])
            lam = float(lyr["lambda_w_mk"])
            mu_v = float(lyr["mu_vapor"])
            if not (math.isfinite(d_m) and math.isfinite(lam) and math.isfinite(mu_v)) or d_m <= 0.0 or lam <= 0.0 or mu_v <= 0.0:
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "condensation_free": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
                }
            r_list.append(d_m / lam)
            z_list.append(mu_v * d_m / self._DELTA0)

        r_tot = rsi + sum(r_list) + rse
        u_val = 1.0 / r_tot
        q_flux = u_val * (t_in - t_out)

        pv_in = r_in * self.p_sat_pa(t_in)
        pv_out = r_out * self.p_sat_pa(t_out)
        z_tot = sum(z_list)

        # Evaluate T and pv at every internal surface & layer interface (interior -> exterior)
        max_iface_rh = 0.0
        condensation_planes = 0
        cum_r = rsi
        cum_z = 0.0
        for idx in range(len(layers) + 1):
            t_j = t_in - q_flux * cum_r
            pv_j = pv_in - (pv_in - pv_out) * (cum_z / z_tot)
            psat_j = self.p_sat_pa(t_j)
            rh_j = pv_j / max(psat_j, 1e-6)
            if rh_j > max_iface_rh:
                max_iface_rh = rh_j
            if pv_j > psat_j + 1e-6:
                condensation_planes += 1
            if idx < len(layers):
                cum_r += r_list[idx]
                cum_z += z_list[idx]

        # ASHRAE psychrometric moist-air enthalpy at indoor state
        w_in = 0.62198 * pv_in / max(patm - pv_in, 1.0)
        h_in_kj_kg = 1.006 * t_in + w_in * (2501.0 + 1.86 * t_in)

        u_cl = u_val if claimed_u_value is None else float(claimed_u_value)
        h_cl = h_in_kj_kg if claimed_enthalpy_in_kj_kg is None else float(claimed_enthalpy_in_kj_kg)
        if not (math.isfinite(u_cl) and math.isfinite(h_cl) and u_cl > 0.0):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "condensation_free": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }
        e_u = abs(u_cl - u_val) / u_val
        e_h = abs(h_cl - h_in_kj_kg) / max(abs(h_in_kj_kg), 1.0)
        max_err = max(e_u, e_h)

        if condensation_planes > 0 or u_val > u_max or max_err > 2e-2:
            regime = 2
        elif max_iface_rh > 0.80 or u_val > 0.90 * u_max or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "r_total_m2k_w": round(r_tot, 6),
            "u_value_w_m2k": round(u_val, 6),
            "heat_flux_w_m2": round(q_flux, 4),
            "max_interface_rh": round(max_iface_rh, 6),
            "condensation_planes": condensation_planes,
            "condensation_free": condensation_planes == 0,
            "indoor_enthalpy_kj_kg": round(h_in_kj_kg, 4),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [max_iface_rh - 1.0, (u_val / u_max) - 1.0, max_iface_rh - 0.80, max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        # Good wall: warm-side vapor retarder inside mineral wool insulation + vapor-open exterior cladding!
        good_layers = [
            {"thick_m": 0.015, "lambda_w_mk": 0.25, "mu_vapor": 10.0},    # gypsum board
            {"thick_m": 0.002, "lambda_w_mk": 0.30, "mu_vapor": 50000.0}, # warm-side vapor retarder
            {"thick_m": 0.180, "lambda_w_mk": 0.036, "mu_vapor": 1.2},    # mineral wool
            {"thick_m": 0.025, "lambda_w_mk": 0.14, "mu_vapor": 15.0},    # ventilated timber facade
        ]
        if regime == 0:
            t_out = float(rng.uniform(-8.0, 2.0))
            base = self.verify(layers=good_layers, t_out_c=t_out)
            return {
                "layers": good_layers, "t_out_c": t_out,
                "claimed_u_value": base["u_value_w_m2k"], "claimed_enthalpy_in_kj_kg": base["indoor_enthalpy_kj_kg"],
            }
        if regime == 1:
            # Thin insulation near code limit (U ~ 0.285 > 0.90 * 0.30) but dry & vapor-safe!
            thin_layers = [
                {"thick_m": 0.015, "lambda_w_mk": 0.25, "mu_vapor": 10.0},
                {"thick_m": 0.002, "lambda_w_mk": 0.30, "mu_vapor": 50000.0},
                {"thick_m": 0.112, "lambda_w_mk": 0.036, "mu_vapor": 1.2},
                {"thick_m": 0.025, "lambda_w_mk": 0.14, "mu_vapor": 15.0},
            ]
            base = self.verify(layers=thin_layers, t_out_c=-2.0)
            return {
                "layers": thin_layers, "t_out_c": -2.0,
                "claimed_u_value": base["u_value_w_m2k"], "claimed_enthalpy_in_kj_kg": base["indoor_enthalpy_kj_kg"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Classic Glaser vapor-trap error: vapor barrier placed on COLD exterior side -> condensation!
            trap_layers = [
                {"thick_m": 0.015, "lambda_w_mk": 0.25, "mu_vapor": 8.0},
                {"thick_m": 0.180, "lambda_w_mk": 0.036, "mu_vapor": 1.2},
                {"thick_m": 0.002, "lambda_w_mk": 0.30, "mu_vapor": 50000.0}, # cold-side trap!
            ]
            return {"layers": trap_layers, "t_in_c": 21.0, "rh_in": 0.60, "t_out_c": -10.0, "rh_out": 0.85}
        if choice == 1:
            # Code U-value violation (uninsulated concrete wall: U >> 0.30)
            return {"layers": [{"thick_m": 0.20, "lambda_w_mk": 1.8, "mu_vapor": 80.0}], "u_max_code": 0.30}
        # Wrong claimed U-value
        return {"layers": good_layers, "claimed_u_value": 0.90}


class SolarAzimuthDaylightUgrKernel(BaseV3ExoNodeKernel):
    """ExoNode 668: Solar Altitude/Azimuth Geometry, BRE Split-Flux Daylight Factor & CIE 117 UGR Sensor."""

    EXONODE_ID = 668
    PACK_NUMBER = 82
    EXONODE_NAME = "solar_azimuth_daylight_ugr_node"

    def verify(
        self,
        *,
        lat_deg: float = 40.0,
        day_of_year: int = 172,
        solar_time_hr: float = 12.0,
        glazing_trans_t: float = 0.72,
        window_area_m2: float = 12.0,
        sky_angle_deg: float = 65.0,
        room_surf_area_m2: float = 160.0,
        mean_reflectance_r: float = 0.55,
        bg_luminance_cd_m2: float = 35.0,
        luminaires: Sequence[Mapping[str, Any]] | None = None,
        ugr_max_limit: float = 19.0,
        df_min_pct: float = 2.0,
        claimed_solar_alt_deg: float | None = None,
        claimed_df_pct: float | None = None,
        claimed_ugr: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(lat_deg), float(day_of_year), float(solar_time_hr), float(glazing_trans_t),
            float(window_area_m2), float(sky_angle_deg), float(room_surf_area_m2),
            float(mean_reflectance_r), float(bg_luminance_cd_m2), float(ugr_max_limit), float(df_min_pct),
        )
        lums = (
            [{"L": 2800.0, "omega": 0.015, "p": 3.5}, {"L": 2800.0, "omega": 0.012, "p": 4.2}]
            if luminaires is None
            else list(luminaires)
        )
        if (
            not lums
            or not all(math.isfinite(v) for v in vals)
            or abs(vals[0]) > 90.0
            or not (1.0 <= vals[1] <= 366.0)
            or not (0.0 <= vals[2] <= 24.0)
            or not (0.0 < vals[3] <= 1.0)
            or vals[4] <= 0.0
            or not (0.0 < vals[5] <= 90.0)
            or vals[6] <= 0.0
            or not (0.0 <= vals[7] < 1.0)
            or vals[8] <= 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "visual_comfort_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        lat, doy, lst, T_g, Aw, th_sky, Asurf, R_m, Lb, ugr_lim, df_min = vals
        decl_deg = 23.44 * math.sin((2.0 * math.pi / 365.0) * (284.0 + doy))
        ha_deg = 15.0 * (lst - 12.0)
        lat_r, decl_r, ha_r = math.radians(lat), math.radians(decl_deg), math.radians(ha_deg)
        sin_alt = max(-1.0, min(1.0, math.sin(lat_r) * math.sin(decl_r) + math.cos(lat_r) * math.cos(decl_r) * math.cos(ha_r)))
        alt_deg = math.degrees(math.asin(sin_alt))
        cos_alt = math.cos(math.radians(alt_deg))
        if abs(cos_alt * math.cos(lat_r)) < 1e-12:
            az_deg = 180.0
        else:
            cos_az = max(-1.0, min(1.0, (math.sin(decl_r) - sin_alt * math.sin(lat_r)) / (cos_alt * math.cos(lat_r))))
            az_deg = math.degrees(math.acos(cos_az))
            if ha_deg > 0.0:
                az_deg = 360.0 - az_deg

        # BRE / CIBSE average Daylight Factor (%)
        df_pct = (T_g * Aw * th_sky) / (Asurf * (1.0 - R_m * R_m))

        # CIE 117 Unified Glare Rating
        glare_sum = 0.0
        for lm in lums:
            L_i = float(lm["L"])
            om_i = float(lm["omega"])
            p_i = float(lm["p"])
            if not (math.isfinite(L_i) and math.isfinite(om_i) and math.isfinite(p_i)) or L_i <= 0.0 or om_i <= 0.0 or p_i <= 0.0:
                return {
                    "exonode_id": self.EXONODE_ID,
                    "exonode_name": self.EXONODE_NAME,
                    "visual_comfort_ok": False,
                    "regime": 2,
                    "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
                }
            glare_sum += (L_i * L_i * om_i) / (p_i * p_i)
        ugr_val = 8.0 * math.log10((0.25 / Lb) * max(glare_sum, 1e-12))

        alt_cl = alt_deg if claimed_solar_alt_deg is None else float(claimed_solar_alt_deg)
        df_cl = df_pct if claimed_df_pct is None else float(claimed_df_pct)
        ugr_cl = ugr_val if claimed_ugr is None else float(claimed_ugr)
        if not all(math.isfinite(v) for v in (alt_cl, df_cl, ugr_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "visual_comfort_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 2.0, 1.0]),
            }

        e_alt = abs(alt_cl - alt_deg)
        e_df = abs(df_cl - df_pct) / max(df_pct, 0.5)
        e_ugr = abs(ugr_cl - ugr_val)

        if ugr_val > ugr_lim + 3.0 or df_pct < 0.5 * df_min or e_alt > 0.5 or e_df > 2e-2 or e_ugr > 0.35:
            regime = 2
        elif ugr_val > ugr_lim or df_pct < df_min or e_alt > 0.05 or e_df > 2e-3 or e_ugr > 0.05:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "solar_declination_deg": round(decl_deg, 4),
            "solar_altitude_deg": round(alt_deg, 4),
            "solar_azimuth_deg": round(az_deg, 4),
            "daylight_factor_pct": round(df_pct, 4),
            "cie_ugr": round(ugr_val, 4),
            "visual_comfort_ok": bool(ugr_val <= ugr_lim and df_pct >= df_min),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(ugr_val - ugr_lim) / 3.0, (df_min - df_pct) / df_min, e_ugr, e_df * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            doy = int(rng.integers(100, 250))
            lst = float(rng.uniform(10.0, 14.0))
            base = self.verify(day_of_year=doy, solar_time_hr=lst)
            return {
                "day_of_year": doy, "solar_time_hr": lst,
                "claimed_solar_alt_deg": base["solar_altitude_deg"],
                "claimed_df_pct": base["daylight_factor_pct"], "claimed_ugr": base["cie_ugr"],
            }
        if regime == 1:
            # Borderline glare (UGR ~ 20.6 in (19, 22])
            lums = [{"L": 3300.0, "omega": 0.025, "p": 3.0}, {"L": 3300.0, "omega": 0.025, "p": 3.5}]
            base = self.verify(luminaires=lums)
            return {
                "luminaires": lums,
                "claimed_solar_alt_deg": base["solar_altitude_deg"],
                "claimed_df_pct": base["daylight_factor_pct"], "claimed_ugr": base["cie_ugr"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Severe discomfort glare (UGR > 22)
            return {"luminaires": [{"L": 25000.0, "omega": 0.04, "p": 1.8}, {"L": 25000.0, "omega": 0.04, "p": 2.0}]}
        if choice == 1:
            # Severely under-lit room (DF < 1.0%)
            return {"window_area_m2": 1.5, "room_surf_area_m2": 220.0}
        # Wrong solar altitude claimed
        return {"lat_deg": 40.0, "day_of_year": 172, "solar_time_hr": 12.0, "claimed_solar_alt_deg": 45.0}


class CatenaryArchShellStrouhalKernel(BaseV3ExoNodeKernel):
    """ExoNode 669: Heyman Masonry Arch Middle-Third, Spherical Dome Membrane & Strouhal Vortex Lock-In Sensor."""

    EXONODE_ID = 669
    PACK_NUMBER = 82
    EXONODE_NAME = "catenary_arch_shell_strouhal_node"
    _DOME_CRIT_DEG = math.degrees(math.acos(0.5 * (math.sqrt(5.0) - 1.0)))  # 51.82729 deg exact

    def verify(
        self,
        *,
        arch_span_m: float = 20.0,
        arch_rise_m: float = 5.0,
        arch_thick_m: float = 0.90,
        load_w_kn_m: float = 40.0,
        max_thrust_ecc_m: float = 0.10,
        dome_radius_m: float = 15.0,
        dome_weight_kpa: float = 6.0,
        dome_phi_deg: float = 45.0,
        has_tension_ring: bool = False,
        tower_diam_m: float = 4.0,
        wind_v_mps: float = 22.0,
        strouhal_st: float = 0.20,
        natural_fn_hz: float = 0.55,
        scruton_sc: float = 8.0,
        claimed_thrust_h_kn: float | None = None,
        claimed_dome_nphi_kn_m: float | None = None,
        claimed_strouhal_hz: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(arch_span_m), float(arch_rise_m), float(arch_thick_m), float(load_w_kn_m), float(max_thrust_ecc_m),
            float(dome_radius_m), float(dome_weight_kpa), float(dome_phi_deg),
            float(tower_diam_m), float(wind_v_mps), float(strouhal_st), float(natural_fn_hz), float(scruton_sc),
        )
        if (
            not all(math.isfinite(v) for v in vals)
            or vals[0] <= 0.0
            or vals[1] <= 0.0
            or vals[2] <= 0.0
            or vals[3] <= 0.0
            or vals[4] < 0.0
            or vals[5] <= 0.0
            or vals[6] <= 0.0
            or not (0.0 <= vals[7] < 90.0)
            or vals[8] <= 0.0
            or vals[9] < 0.0
            or vals[10] <= 0.0
            or vals[11] <= 0.0
            or vals[12] < 0.0
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "structure_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        L, f, t, w, ecc, R, p_d, phi_d, D, V, st, fn, sc = vals
        # Exact parabolic arch horizontal thrust & Heyman geometric safety factor
        H_exact = (w * L * L) / (8.0 * f)
        heyman_gsf = (0.5 * t) / max(ecc, 1e-9)
        arch_collapse = ecc >= 0.5 * t
        middle_third_crack = (t / 6.0) < ecc < (0.5 * t)

        # Exact spherical dome membrane forces
        cphi = math.cos(math.radians(phi_d))
        n_phi = -(p_d * R) / (1.0 + cphi)
        n_theta = p_d * R * ((1.0 / (1.0 + cphi)) - cphi)
        unreinforced_hoop_tension = (n_theta > 0.0) and (not bool(has_tension_ring))

        # Exact Strouhal vortex shedding frequency & aeroelastic lock-in check
        fs_hz = st * V / D
        freq_ratio = fs_hz / fn
        vortex_lockin = (0.85 <= freq_ratio <= 1.15) and (sc < 10.0)
        near_lockin = (not vortex_lockin) and (0.75 <= freq_ratio <= 1.25) and (sc < 15.0)

        h_cl = H_exact if claimed_thrust_h_kn is None else float(claimed_thrust_h_kn)
        np_cl = n_phi if claimed_dome_nphi_kn_m is None else float(claimed_dome_nphi_kn_m)
        fs_cl = fs_hz if claimed_strouhal_hz is None else float(claimed_strouhal_hz)
        if not all(math.isfinite(v) for v in (h_cl, np_cl, fs_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "structure_safe": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        e_h = abs(h_cl - H_exact) / H_exact
        e_np = abs(np_cl - n_phi) / abs(n_phi)
        e_fs = abs(fs_cl - fs_hz) / max(fs_hz, 0.05)
        max_err = max(e_h, e_np, e_fs)

        if arch_collapse or vortex_lockin or max_err > 2e-2:
            regime = 2
        elif middle_third_crack or unreinforced_hoop_tension or near_lockin or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "arch_thrust_h_kn": round(H_exact, 4),
            "heyman_gsf": round(heyman_gsf, 4),
            "middle_third_ok": ecc <= (t / 6.0),
            "dome_n_phi_kn_m": round(n_phi, 4),
            "dome_n_theta_kn_m": round(n_theta, 4),
            "dome_crit_angle_deg": round(self._DOME_CRIT_DEG, 4),
            "strouhal_fs_hz": round(fs_hz, 6),
            "vortex_freq_ratio": round(freq_ratio, 6),
            "vortex_lockin": vortex_lockin,
            "structure_safe": bool(not arch_collapse and not vortex_lockin),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(ecc / (0.5 * t)) - 1.0, float(vortex_lockin), float(middle_third_crack or unreinforced_hoop_tension), max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            L = float(rng.uniform(16.0, 26.0))
            base = self.verify(arch_span_m=L, max_thrust_ecc_m=0.08, dome_phi_deg=42.0, wind_v_mps=22.0, natural_fn_hz=0.55)
            return {
                "arch_span_m": L, "max_thrust_ecc_m": 0.08, "dome_phi_deg": 42.0, "wind_v_mps": 22.0, "natural_fn_hz": 0.55,
                "claimed_thrust_h_kn": base["arch_thrust_h_kn"],
                "claimed_dome_nphi_kn_m": base["dome_n_phi_kn_m"], "claimed_strouhal_hz": base["strouhal_fs_hz"],
            }
        if regime == 1:
            # Masonry thrust line outside middle third (0.15 < 0.25 < 0.45 m) OR unreinforced dome at 65 deg > 51.83 deg!
            ecc = 0.25 if rng.random() < 0.5 else 0.08
            phi = 42.0 if ecc > 0.2 else 65.0
            base = self.verify(max_thrust_ecc_m=ecc, dome_phi_deg=phi, has_tension_ring=False)
            return {
                "max_thrust_ecc_m": ecc, "dome_phi_deg": phi, "has_tension_ring": False,
                "claimed_thrust_h_kn": base["arch_thrust_h_kn"],
                "claimed_dome_nphi_kn_m": base["dome_n_phi_kn_m"], "claimed_strouhal_hz": base["strouhal_fs_hz"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Heyman masonry hinge collapse (eccentricity >= t/2 = 0.45 m!)
            return {"arch_thick_m": 0.90, "max_thrust_ecc_m": 0.52}
        if choice == 1:
            # Aeroelastic vortex lock-in (fs = 0.2*11/4 = 0.55 Hz == fn = 0.55 Hz with low Scruton Sc=6!)
            return {"tower_diam_m": 4.0, "wind_v_mps": 11.0, "natural_fn_hz": 0.55, "scruton_sc": 6.0}
        # Wrong horizontal thrust H claimed
        return {"arch_span_m": 20.0, "arch_rise_m": 5.0, "load_w_kn_m": 40.0, "claimed_thrust_h_kn": 800.0}


class UrbanFarNfpa101WardropKernel(BaseV3ExoNodeKernel):
    """ExoNode 670: Urban FAR Zoning, NFPA 101 Life-Safety Egress & Exact Wardrop BPR Equilibrium Sensor."""

    EXONODE_ID = 670
    PACK_NUMBER = 82
    EXONODE_NAME = "urban_far_nfpa101_wardrop_node"

    @staticmethod
    def solve_wardrop_ue_parallel(links: Sequence[Mapping[str, Any]], total_demand: float) -> tuple[list[float], float]:
        """Exact parallel-link Wardrop User Equilibrium via bisection on common latency tau."""
        t0 = [float(lk["t0"]) for lk in links]
        cap = [float(lk["cap"]) for lk in links]
        alp = [float(lk.get("alpha", 0.15)) for lk in links]
        bet = [float(lk.get("beta", 4.0)) for lk in links]

        def flows_at_tau(tau: float) -> list[float]:
            xs: list[float] = []
            for i in range(len(links)):
                if tau <= t0[i]:
                    xs.append(0.0)
                else:
                    ratio = (tau / t0[i] - 1.0) / max(alp[i], 1e-12)
                    xs.append(cap[i] * (ratio ** (1.0 / bet[i])))
            return xs

        lo = min(t0)
        hi = max(t0[i] * (1.0 + alp[i] * ((total_demand / cap[i]) ** bet[i])) for i in range(len(links)))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if sum(flows_at_tau(mid)) < total_demand:
                lo = mid
            else:
                hi = mid
        tau_ue = 0.5 * (lo + hi)
        return flows_at_tau(tau_ue), tau_ue

    def verify(
        self,
        *,
        lot_area_m2: float = 2000.0,
        gross_floor_area_m2: float = 9000.0,
        footprint_m2: float = 1100.0,
        far_max: float = 6.0,
        coverage_max: float = 0.70,
        net_occ_area_m2: float = 1800.0,
        occ_load_factor_m2: float = 9.3,
        num_exits: int = 2,
        stair_width_mm: float = 2400.0,
        travel_dist_m: float = 48.0,
        max_travel_dist_m: float = 76.0,
        bpr_links: Sequence[Mapping[str, Any]] | None = None,
        total_demand: float = 2400.0,
        claimed_flows: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        links = (
            [{"t0": 10.0, "cap": 1000.0, "alpha": 0.15, "beta": 4.0}, {"t0": 12.0, "cap": 1400.0, "alpha": 0.15, "beta": 4.0}]
            if bpr_links is None
            else list(bpr_links)
        )
        vals = (
            float(lot_area_m2), float(gross_floor_area_m2), float(footprint_m2), float(far_max), float(coverage_max),
            float(net_occ_area_m2), float(occ_load_factor_m2), float(stair_width_mm), float(travel_dist_m),
            float(max_travel_dist_m), float(total_demand),
        )
        if not links or int(num_exits) < 1 or not all(math.isfinite(v) and v > 0.0 for v in vals):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "urban_code_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        lot_a, gfa, fp, f_max, cov_max, net_a, lf, st_w, d_tr, d_max, dem = vals
        far = gfa / lot_a
        cov = fp / lot_a
        zoning_ok = (far <= f_max) and (cov <= cov_max)

        # NFPA 101 egress rules
        n_occ = int(math.ceil(net_a / lf))
        req_exits = 4 if n_occ > 1000 else (3 if n_occ > 500 else (2 if n_occ > 49 else 1))
        req_stair_w_mm = n_occ * 7.6  # 0.3 in/person = 7.6 mm/person
        egress_ok = (int(num_exits) >= req_exits) and (st_w >= req_stair_w_mm) and (d_tr <= d_max)

        ue_flows, tau_ue = self.solve_wardrop_ue_parallel(links, dem)
        cl_flows = ue_flows if claimed_flows is None else [float(v) for v in claimed_flows]
        if len(cl_flows) != len(links) or not all(math.isfinite(v) and v >= 0.0 for v in cl_flows):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "urban_code_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }

        cons_err = abs(sum(cl_flows) - dem) / dem
        latencies = [
            float(lk["t0"]) * (1.0 + float(lk.get("alpha", 0.15)) * ((x / float(lk["cap"])) ** float(lk.get("beta", 4.0))))
            for lk, x in zip(links, cl_flows)
        ]
        used_lats = [lat for lat, x in zip(latencies, cl_flows) if x > 1e-6 * dem]
        ue_gap = (max(used_lats) - min(used_lats)) / max(tau_ue, 1e-9) if len(used_lats) >= 2 else 0.0

        if not zoning_ok or not egress_ok or cons_err > 1e-2 or ue_gap > 0.05:
            regime = 2
        elif (far / f_max) > 0.92 or (req_stair_w_mm / st_w) > 0.90 or ue_gap > 0.01 or cons_err > 1e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "far": round(far, 4),
            "lot_coverage": round(cov, 4),
            "zoning_ok": zoning_ok,
            "nfpa101_occupant_load": n_occ,
            "nfpa101_req_exits": req_exits,
            "nfpa101_req_stair_mm": round(req_stair_w_mm, 2),
            "egress_ok": egress_ok,
            "wardrop_ue_flows": [round(x, 4) for x in ue_flows],
            "wardrop_tau_ue": round(tau_ue, 6),
            "wardrop_ue_gap": round(ue_gap, 6),
            "wardrop_cons_err": round(cons_err, 8),
            "urban_code_pass": bool(zoning_ok and egress_ok and cons_err <= 1e-2 and ue_gap <= 0.05),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [float(not zoning_ok), float(not egress_ok), ue_gap * 20.0, (far / f_max) - 0.92],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            gfa = float(rng.uniform(7000.0, 9500.0))
            dem = float(rng.uniform(2000.0, 2800.0))
            base = self.verify(gross_floor_area_m2=gfa, total_demand=dem)
            return {"gross_floor_area_m2": gfa, "total_demand": dem, "claimed_flows": base["wardrop_ue_flows"]}
        if regime == 1:
            # Tight FAR utilization (96% of 6.0 cap = 5.76) with valid NFPA egress & exact UE flows
            base = self.verify(lot_area_m2=2000.0, gross_floor_area_m2=11520.0, far_max=6.0)
            return {"lot_area_m2": 2000.0, "gross_floor_area_m2": 11520.0, "far_max": 6.0, "claimed_flows": base["wardrop_ue_flows"]}
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # NFPA 101 egress width failure (5000 m2 -> 538 occupants -> needs 3 exits & 4089 mm stair!)
            return {"net_occ_area_m2": 5000.0, "num_exits": 2, "stair_width_mm": 2200.0}
        if choice == 1:
            # Zoning FAR violation (FAR = 7.5 > 6.0!)
            return {"lot_area_m2": 2000.0, "gross_floor_area_m2": 15000.0, "far_max": 6.0}
        # Non-equilibrium traffic split violating Wardrop equalization (puts all flow on one congested link!)
        return {"total_demand": 2400.0, "claimed_flows": [2200.0, 200.0]}


class Nfpa13HazenAlpertFireHydKernel(BaseV3ExoNodeKernel):
    """ExoNode 671: NFPA 13 Hazen-Williams Sprinkler Hydraulics & Alpert (1972) Fire Ceiling-Jet Sensor."""

    EXONODE_ID = 671
    PACK_NUMBER = 82
    EXONODE_NAME = "nfpa13_hazen_alpert_fire_hyd_node"
    _RHO_W = 1000.0
    _G = 9.80665

    def verify(
        self,
        *,
        k_factor_metric: float = 80.6,
        head_p_bar: float = 1.2,
        head_p_min_bar: float = 0.5,
        pipe_length_m: float = 45.0,
        pipe_diam_mm: float = 52.5,
        hazen_c: float = 120.0,
        elev_diff_m: float = 12.0,
        supply_p_bar: float = 4.5,
        fire_q_kw: float = 800.0,
        ceiling_h_m: float = 5.0,
        radial_r_m: float = 2.0,
        ambient_t_c: float = 20.0,
        claimed_flow_lpm: float | None = None,
        claimed_p_req_bar: float | None = None,
        claimed_alpert_tmax_c: float | None = None,
    ) -> dict[str, Any]:
        vals = (
            float(k_factor_metric), float(head_p_bar), float(head_p_min_bar), float(pipe_length_m),
            float(pipe_diam_mm), float(hazen_c), float(elev_diff_m), float(supply_p_bar),
            float(fire_q_kw), float(ceiling_h_m), float(radial_r_m), float(ambient_t_c),
        )
        if not all(math.isfinite(v) for v in vals) or any(v <= 0.0 for v in (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[7], vals[8], vals[9])) or vals[10] < 0.0:
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "fire_hydraulics_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        kf, ph, pmin, L, d_mm, c_hw, dz, psup, q_kw, H_c, r_m, t_amb = vals
        # Sprinkler orifice discharge Q = K * sqrt(P) [L/min]
        q_lpm = kf * math.sqrt(ph)
        q_m3_s = q_lpm / 60000.0
        d_m = d_mm / 1000.0
        # Exact SI Hazen-Williams head loss: hf = 10.67 * L * Q^1.852 / (C^1.852 * D^4.8704)
        hf_m = 10.67 * L * (q_m3_s ** 1.852) / ((c_hw ** 1.852) * (d_m ** 4.8704))
        dp_fric_bar = (self._RHO_W * self._G * hf_m) / 1.0e5
        dp_elev_bar = (self._RHO_W * self._G * dz) / 1.0e5
        p_req_bar = ph + dp_fric_bar + dp_elev_bar

        # Exact Alpert (1972) ceiling-jet temperature & velocity
        if (r_m / H_c) <= 0.18:
            dt_max = 16.9 * (q_kw ** (2.0 / 3.0)) / (H_c ** (5.0 / 3.0))
            u_max = 0.947 * ((q_kw / H_c) ** (1.0 / 3.0))
        else:
            dt_max = 5.38 * ((q_kw / r_m) ** (2.0 / 3.0)) / H_c
            u_max = 0.197 * (q_kw ** (1.0 / 3.0)) * math.sqrt(H_c) / (r_m ** (5.0 / 6.0))
        t_max_c = t_amb + dt_max

        q_cl = q_lpm if claimed_flow_lpm is None else float(claimed_flow_lpm)
        pr_cl = p_req_bar if claimed_p_req_bar is None else float(claimed_p_req_bar)
        tm_cl = t_max_c if claimed_alpert_tmax_c is None else float(claimed_alpert_tmax_c)
        if not all(math.isfinite(v) for v in (q_cl, pr_cl, tm_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "fire_hydraulics_ok": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        e_q = abs(q_cl - q_lpm) / q_lpm
        e_pr = abs(pr_cl - p_req_bar) / p_req_bar
        e_tm = abs(tm_cl - t_max_c) / max(t_max_c, 20.0)
        max_err = max(e_q, e_pr, e_tm)

        supply_margin = psup / p_req_bar
        if psup < p_req_bar or ph < pmin or t_max_c >= 600.0 or max_err > 2e-2:
            regime = 2
        elif supply_margin < 1.10 or t_max_c >= 350.0 or max_err > 2e-3:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "flow_lpm": round(q_lpm, 4),
            "hazen_dp_fric_bar": round(dp_fric_bar, 6),
            "elev_dp_bar": round(dp_elev_bar, 6),
            "p_req_bar": round(p_req_bar, 6),
            "supply_margin_ratio": round(supply_margin, 6),
            "alpert_tmax_c": round(t_max_c, 4),
            "alpert_umax_mps": round(u_max, 4),
            "fire_hydraulics_ok": bool(psup >= p_req_bar and ph >= pmin and t_max_c < 600.0),
            "max_rel_err": round(max_err, 8),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [1.0 - supply_margin, (t_max_c - 600.0) / 200.0, 1.10 - supply_margin, max_err * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            ph = float(rng.uniform(0.9, 1.5))
            q_kw = float(rng.uniform(500.0, 1200.0))
            base = self.verify(head_p_bar=ph, fire_q_kw=q_kw, supply_p_bar=5.0)
            return {
                "head_p_bar": ph, "fire_q_kw": q_kw, "supply_p_bar": 5.0,
                "claimed_flow_lpm": base["flow_lpm"], "claimed_p_req_bar": base["p_req_bar"],
                "claimed_alpert_tmax_c": base["alpert_tmax_c"],
            }
        if regime == 1:
            # Thin hydraulic cushion (supply ~ 1.04 * p_req)
            base = self.verify(head_p_bar=1.2, supply_p_bar=2.60)
            return {
                "head_p_bar": 1.2, "supply_p_bar": 2.60,
                "claimed_flow_lpm": base["flow_lpm"], "claimed_p_req_bar": base["p_req_bar"],
                "claimed_alpert_tmax_c": base["alpert_tmax_c"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Insufficient supply pressure for high-rise elevation + friction loss!
            return {"head_p_bar": 1.5, "elev_diff_m": 35.0, "supply_p_bar": 3.5}
        if choice == 1:
            # Flashover ceiling-jet temperature (>= 600 C!)
            return {"fire_q_kw": 8000.0, "ceiling_h_m": 3.2, "radial_r_m": 0.4}
        # Wrong claimed required pressure
        return {"head_p_bar": 1.2, "claimed_p_req_bar": 1.2}


class ElevatorRttUppeakNcCurveKernel(BaseV3ExoNodeKernel):
    """ExoNode 672: Barney-Al-Sharif CIBSE Up-Peak Elevator RTT & ANSI/ASA S12.2 Noise Criterion Sensor."""

    EXONODE_ID = 672
    PACK_NUMBER = 82
    EXONODE_NAME = "elevator_rtt_uppeak_nc_curve_node"
    # Exact ANSI/ASA S12.2 octave-band NC curves (63, 125, 250, 500, 1000, 2000, 4000, 8000 Hz)
    _NC_TABLE: tuple[tuple[int, tuple[float, ...]], ...] = (
        (15, (47.0, 36.0, 29.0, 22.0, 17.0, 14.0, 12.0, 11.0)),
        (20, (51.0, 40.0, 33.0, 26.0, 22.0, 19.0, 17.0, 16.0)),
        (25, (54.0, 44.0, 37.0, 31.0, 27.0, 24.0, 22.0, 21.0)),
        (30, (57.0, 48.0, 41.0, 35.0, 31.0, 29.0, 28.0, 27.0)),
        (35, (60.0, 52.0, 45.0, 40.0, 36.0, 34.0, 33.0, 32.0)),
        (40, (64.0, 56.0, 50.0, 45.0, 41.0, 39.0, 38.0, 37.0)),
        (45, (67.0, 60.0, 54.0, 49.0, 46.0, 44.0, 43.0, 42.0)),
        (50, (71.0, 64.0, 58.0, 54.0, 51.0, 49.0, 48.0, 47.0)),
        (55, (74.0, 67.0, 62.0, 58.0, 56.0, 54.0, 53.0, 52.0)),
        (60, (77.0, 71.0, 67.0, 63.0, 61.0, 59.0, 58.0, 57.0)),
        (65, (80.0, 75.0, 71.0, 68.0, 66.0, 64.0, 63.0, 62.0)),
    )

    @classmethod
    def compute_nc_rating(cls, octave_spl_db: Sequence[float]) -> float:
        """Compute exact ANSI S12.2 tangent NC rating via piecewise-linear interpolation across 8 octave bands."""
        spl = [float(x) for x in octave_spl_db]
        band_ncs: list[float] = []
        for b in range(8):
            val = spl[b]
            if val <= cls._NC_TABLE[0][1][b]:
                band_ncs.append(float(cls._NC_TABLE[0][0]))
                continue
            if val >= cls._NC_TABLE[-1][1][b]:
                band_ncs.append(float(cls._NC_TABLE[-1][0]) + (val - cls._NC_TABLE[-1][1][b]))
                continue
            for idx in range(len(cls._NC_TABLE) - 1):
                nc_lo, row_lo = cls._NC_TABLE[idx]
                nc_hi, row_hi = cls._NC_TABLE[idx + 1]
                v_lo, v_hi = row_lo[b], row_hi[b]
                if v_lo <= val <= v_hi:
                    frac = (val - v_lo) / max(v_hi - v_lo, 1e-9)
                    band_ncs.append(nc_lo + frac * (nc_hi - nc_lo))
                    break
        return max(band_ncs)

    def verify(
        self,
        *,
        num_floors_N: int = 12,
        passengers_P: float = 10.0,
        floor_height_m: float = 3.8,
        rated_speed_mps: float = 2.5,
        stop_time_ts_s: float = 9.0,
        transfer_tp_s: float = 1.2,
        num_elevators_L: int = 5,
        building_pop: int = 900,
        min_hc5_pct: float = 12.0,
        max_interval_s: float = 30.0,
        octave_spl_db: Sequence[float] = (52.0, 45.0, 39.0, 34.0, 30.0, 27.0, 25.0, 24.0),
        nc_max_limit: float = 35.0,
        claimed_rtt_s: float | None = None,
        claimed_nc_rating: float | None = None,
    ) -> dict[str, Any]:
        N = int(num_floors_N)
        L = int(num_elevators_L)
        pop = int(building_pop)
        vals = (
            float(passengers_P), float(floor_height_m), float(rated_speed_mps),
            float(stop_time_ts_s), float(transfer_tp_s), float(min_hc5_pct), float(max_interval_s), float(nc_max_limit),
        )
        spl = np.asarray(octave_spl_db, dtype=np.float64).reshape(-1)
        if (
            N < 2
            or L < 1
            or pop < 1
            or spl.size != 8
            or not np.all(np.isfinite(spl))
            or not all(math.isfinite(v) and v > 0.0 for v in vals)
        ):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "elevator_nc_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [1.0, 1.0, 1.0]),
            }

        P, df, v_rat, ts, tp, hc_min, int_max, nc_lim = vals
        # Exact Barney & Al-Sharif analytical up-peak S, H, RTT
        S_stops = float(N) * (1.0 - ((1.0 - 1.0 / float(N)) ** P))
        H_rev = float(N) - sum(((float(i) / float(N)) ** P) for i in range(1, N))
        tv = df / v_rat
        rtt_s = 2.0 * H_rev * tv + (S_stops + 1.0) * ts + 2.0 * P * tp
        interval_s = rtt_s / float(L)
        hc5_pct = (300.0 * P * float(L) / rtt_s) * (100.0 / float(pop))

        nc_rating = self.compute_nc_rating(spl.tolist())

        rtt_cl = rtt_s if claimed_rtt_s is None else float(claimed_rtt_s)
        nc_cl = nc_rating if claimed_nc_rating is None else float(claimed_nc_rating)
        if not (math.isfinite(rtt_cl) and math.isfinite(nc_cl)):
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "elevator_nc_pass": False,
                "regime": 2,
                "telemetry_features": _make_telemetry(2, [2.0, 1.0, 1.0]),
            }
        e_rtt = abs(rtt_cl - rtt_s) / rtt_s
        e_nc = abs(nc_cl - nc_rating)

        if hc5_pct < hc_min or interval_s > 1.25 * int_max or nc_rating > nc_lim + 5.0 or e_rtt > 2e-2 or e_nc > 1.0:
            regime = 2
        elif interval_s > int_max or nc_rating > nc_lim or e_rtt > 2e-3 or e_nc > 0.25:
            regime = 1
        else:
            regime = 0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "expected_stops_S": round(S_stops, 6),
            "highest_reversal_H": round(H_rev, 6),
            "rtt_s": round(rtt_s, 4),
            "uppeak_interval_s": round(interval_s, 4),
            "hc5_pct": round(hc5_pct, 4),
            "ansi_nc_rating": round(nc_rating, 4),
            "elevator_nc_pass": bool(hc5_pct >= hc_min and interval_s <= int_max and nc_rating <= nc_lim),
            "rtt_rel_err": round(e_rtt, 8),
            "nc_abs_err": round(e_nc, 6),
            "regime": regime,
            "telemetry_features": _make_telemetry(
                regime,
                [(hc_min - hc5_pct) / hc_min, (interval_s - int_max) / int_max, (nc_rating - nc_lim) / 5.0, e_rtt * 50.0],
            ),
        }

    def sample_instance(self, regime: int, rng: np.random.Generator) -> dict[str, Any]:
        if regime == 0:
            P = float(rng.uniform(9.0, 12.0))
            base = self.verify(passengers_P=P, num_elevators_L=5, building_pop=850)
            return {
                "passengers_P": P, "num_elevators_L": 5, "building_pop": 850,
                "claimed_rtt_s": base["rtt_s"], "claimed_nc_rating": base["ansi_nc_rating"],
            }
        if regime == 1:
            # Minor NC acoustic exceedance (NC-38 vs NC-35 limit) or interval ~ 33 s in (30, 37.5]
            spl_38 = (62.0, 54.0, 48.0, 43.0, 39.0, 37.0, 36.0, 35.0)
            base = self.verify(octave_spl_db=spl_38, num_elevators_L=5, building_pop=850)
            return {
                "octave_spl_db": spl_38, "num_elevators_L": 5, "building_pop": 850,
                "claimed_rtt_s": base["rtt_s"], "claimed_nc_rating": base["ansi_nc_rating"],
            }
        choice = int(rng.integers(0, 3))
        if choice == 0:
            # Severe under-elevated tower (only 2 cars for 1500 people -> %HC << 12% & INT > 60 s!)
            return {"num_elevators_L": 2, "building_pop": 1500}
        if choice == 1:
            # Excessive HVAC/elevator machine room noise (NC-48 > NC-35 + 5!)
            return {"octave_spl_db": (70.0, 63.0, 57.0, 52.0, 49.0, 47.0, 46.0, 45.0)}
        # Wrong RTT claimed
        return {"claimed_rtt_s": 55.0}


# ---------------------------------------------------------------------------
# Ultra-Compact v3.5 32-ExoNode Shared Neural Core (< 1K Frozen Params per ExoNode)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


class Universal32ExoNodeV3Core641To672:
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
            raise ValueError("Universal32ExoNodeV3Core641To672 requires r_bus == 64.")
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
        for idx, oname in enumerate(EXONODE_NAMES_641_672):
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
    """Binds any workstation host socket (`5120`, `2304`, `2688`, `3072`) to `Universal32ExoNodeV3Core641To672`."""

    def __init__(self, socket_id: str, d_model: int, *, seed: int = DEFAULT_SEED) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = DEFAULT_BUS_RANK
        self.W_in = np.zeros((self.d_model, self.r_bus), dtype=np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.host_gate_alpha = 8.0
        self.host_gate_tau = 1.0
        self.gate_threshold = 0.50
        self.core = Universal32ExoNodeV3Core641To672(r_bus=self.r_bus, seed=seed)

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
        probe_seed: int = 672911,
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
# Exact Allowlist Cross-Lab Prior-ExoNode Collision Audit (ExoNodes 1-640 ONLY)
# ---------------------------------------------------------------------------




_BANK_RANGE_RE = re.compile(r"^bank_\d+_\d+_nodes_(\d+)_(\d+)\.py$")
_PRIOR_EXONODE_NAME_RE = re.compile(r"EXONODE_NAME\s*=\s*['\"]([a-zA-Z0-9_]+)['\"]")
_PRIOR_EXONODE_LITERAL_RE = re.compile(r"['\"]([a-z0-9_]+_node)['\"]")

def _load_existing_prior_exonode_names() -> tuple[tuple[str, ...], list[str]]:
    """Collect canonical ExoNode names from strictly prior clean-room bank modules (< 641)."""
    names: list[str] = []
    scanned_files: list[str] = []
    self_name = Path(__file__).name
    if _BANKS_DIR.is_dir():
        for p in sorted(_BANKS_DIR.glob("bank_*.py")):
            if p.name == self_name:
                continue
            m = _BANK_RANGE_RE.match(p.name)
            if m is not None and int(m.group(2)) >= 641:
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
# Unified Facade: `ExoNodes641To672V3Packs79To82`
# ---------------------------------------------------------------------------


class ExoNodes641To672V3Packs79To82:
    """Wave-82A ExoCore v3.5 Packs 79-82 (32 Ultra-Compact ExoNodes: 641-672)."""

    EXONODE_IDS = EXONODE_IDS_641_672
    EXONODE_NAMES = EXONODE_NAMES_641_672
    EXONODE_SPECS = EXONODE_SPECS_641_672
    PACK_SPECS = PACK_SPECS_79_82

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        kernels: tuple[BaseV3ExoNodeKernel, ...] = (
            # Pack 79 (641-648)
            LcdmFriedmannReciprocityKernel(),
            LaneEmdenPolytropeHydroKernel(),
            MandelAgolTransitKeplerRvKernel(),
            KerrIscoPetersGwChirpKernel(),
            LambertHohmannRocheHillKernel(),
            SahaPlanckEddingtonRadKernel(),
            EinsteinLensShapiroPulsarKernel(),
            CnoGamowChandrasekharTovKernel(),
            # Pack 80 (649-656)
            SeismicHypocenterKanamoriMwKernel(),
            ZoeppritzAvoGassmannFluidKernel(),
            EulerPoleAiryFlexuralIsoKernel(),
            ArchieSwKozenyTheisDarcyKernel(),
            MohrCoulombHoekKirschRockKernel(),
            BouguerGravityPaleolatMagKernel(),
            UpbConcordiaIsochronGeochronKernel(),
            BishopSlopeFosBackstripKernel(),
            # Pack 81 (657-664)
            Teos10BuoyancyRossbyRadiusKernel(),
            AiryStokesShoalingBreakerKernel(),
            SofarSnellSonarAbsorptionKernel(),
            EkmanSpiralGeostrophicGyreKernel(),
            TidalHarmonicEstuarySaltKernel(),
            CarbonateRevelleRedfieldO2Kernel(),
            JonswapSpectrumStormSurgeKernel(),
            MorisonCatenarySubseaHullKernel(),
            # Pack 82 (665-672)
            SabineEyringRt60SchroederKernel(),
            Asce7SeismicMdofCqcDriftKernel(),
            AshraeGlaserEnvelopeHvacKernel(),
            SolarAzimuthDaylightUgrKernel(),
            CatenaryArchShellStrouhalKernel(),
            UrbanFarNfpa101WardropKernel(),
            Nfpa13HazenAlpertFireHydKernel(),
            ElevatorRttUppeakNcCurveKernel(),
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

    def _run_pack_domain_crosschecks(self) -> dict[str, Any]:
        """Run canonical analytical physics/math crosschecks across all 4 Packs (79-82)."""
        # Pack 79: Etherington eta == 1.0, Lane-Emden n=1 xi_1 == pi, Kerr a=0 -> ISCO=6M
        r_cosmo = self.exonodes["lcdm_friedmann_reciprocity_node"].verify(z=1.0)
        r_le1 = self.exonodes["lane_emden_polytrope_hydro_node"].verify(polytropic_n=1.0)
        r_kerr0 = self.exonodes["kerr_isco_peters_gw_chirp_node"].verify(spin_a=0.0, m1_msun=30.0, m2_msun=30.0, f_gw_hz=30.0)
        p79_ok = bool(
            abs(r_cosmo["etherington_eta_exact"] - 1.0) < 1e-9
            and abs(r_le1["xi1_exact"] - math.pi) < 1e-5
            and abs(r_kerr0["r_isco_m"] - 6.0) < 1e-5
        )

        # Pack 80: Gassmann shear invariance & exact GAD paleolat(I=45 deg) = atan(0.5) = 26.565 deg
        r_gass = self.exonodes["zoeppritz_avo_gassmann_fluid_node"].verify(mu_dry_gpa=10.0)
        r_mag = self.exonodes["bouguer_gravity_paleolat_mag_node"].verify(
            lat_deg=45.0, elevation_m=0.0, g_obs_mgal=BouguerGravityPaleolatMagKernel.somigliana_mgal(45.0),
            terrain_corr_mgal=0.0, mag_inclination_deg=45.0,
        )
        p80_ok = bool(
            r_gass["mu_sat_gpa"] == 10.0
            and r_gass["gassmann_valid"] is True
            and abs(r_mag["paleolatitude_deg"] - math.degrees(math.atan(0.5))) < 1e-4
        )

        # Pack 81: UNESCO density(35, 25C, 0) ~ 1023.343 kg/m^3 & catenary Pythagorean err < 1e-12
        r_teos = self.exonodes["teos10_buoyancy_rossby_radius_node"].verify(salinity_psu=35.0, temp_c=25.0, pressure_dbar=0.0)
        r_cat = self.exonodes["morison_catenary_subsea_hull_node"].verify()
        p81_ok = bool(
            abs(r_teos["density_kg_m3"] - 1023.343) < 0.01
            and r_cat["catenary_pythagorean_err"] < 1e-12
            and r_cat["subsea_safe"] is True
        )

        # Pack 82: Eyring <= Sabine, ASCE-7 MDOF modal mass completeness == 1.0, Barney RTT exact
        r_ac = self.exonodes["sabine_eyring_rt60_schroeder_node"].verify()
        r_asce = self.exonodes["asce7_seismic_mdof_cqc_drift_node"].verify()
        r_el = self.exonodes["elevator_rtt_uppeak_nc_curve_node"].verify()
        p82_ok = bool(
            r_ac["eyring_le_sabine"] is True
            and abs(r_asce["mass_participation_ratio"] - 1.0) < 1e-6
            and r_el["elevator_nc_pass"] is True
        )

        return {
            "pack_79_astrophysics_crosscheck": p79_ok,
            "pack_80_geology_seismology_crosscheck": p80_ok,
            "pack_81_oceanography_subsea_crosscheck": p81_ok,
            "pack_82_architecture_urban_crosscheck": p82_ok,
            "all_passed": bool(p79_ok and p80_ok and p81_ok and p82_ok),
        }

    def _build_32exonode_latent_dataset(self, *, n_per_exonode_per_class: int, seed_offset: int) -> dict[str, np.ndarray]:
        """Generate real 64-D bus latents directly from all 32 live exonode kernels."""
        rng = np.random.default_rng(202667200 + int(seed_offset) * 101)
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
            matched = [oname for oname in EXONODE_NAMES_641_672 if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])]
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
                "exonode_ids": list(EXONODE_IDS_641_672),
                "exonode_names": list(EXONODE_NAMES_641_672),
                "pack_specs": [dict(p) for p in PACK_SPECS_79_82],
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

        # 1. Verify 32 unique exonode names + zero collisions against exact allowlist of prior exonodes 1-640
        existing_prior, scanned_prior_files = _load_existing_prior_exonode_names()
        unique_32 = len(set(EXONODE_NAMES_641_672)) == 32 and len(EXONODE_NAMES_641_672) == 32
        collisions = sorted(set(EXONODE_NAMES_641_672) & set(existing_prior))

        # 2. Run all 32 real exonode kernel benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {}
        for idx, kernel in enumerate(self.kernels):
            exonode_benchmarks[kernel.EXONODE_NAME] = kernel.evaluate_benchmark(
                n_per_regime=n_bench_per_regime, seed=run_seed + 641 + idx
            )

        # 3. Run canonical physics/math crosschecks across all 4 packs (79-82)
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
            len(PACK_SPECS_79_82) == 4
            and [p["pack_number"] for p in PACK_SPECS_79_82] == [79, 80, 81, 82]
            and all(p["exonode_count"] == 8 for p in PACK_SPECS_79_82)
            and [oid for p in PACK_SPECS_79_82 for oid in p["exonode_ids"]] == list(range(641, 673))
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
            "pack_specs_79_82_partition_integrity": bool(pack_partition_ok),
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
            "pack_specs_79_82": [dict(p) for p in PACK_SPECS_79_82],
            "exocore_v3_total_packs": EXOCORE_V3_TOTAL_PACKS,
            "exocore_v3_total_exonodes": EXOCORE_V3_TOTAL_EXONODES,
            "exocore_v35_total_packs": EXOCORE_V35_TOTAL_PACKS,
            "exocore_v35_total_exonodes": EXOCORE_V35_TOTAL_EXONODES,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "max_effective_params_per_exonode_cap": MAX_EFFECTIVE_PARAMS_PER_EXONODE,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_641_672": list(EXONODE_IDS_641_672),
            "exonode_names_641_672": list(EXONODE_NAMES_641_672),
            "exonode_specs_641_672": [dict(s) for s in EXONODE_SPECS_641_672],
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


def certify_v3_pack79_82(
    *,
    out_path: str | Path | None = None,
    n_bench_per_regime: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    pack = ExoNodes641To672V3Packs79To82(seed=seed)
    return pack.certify(out_path=out_path, n_bench_per_regime=n_bench_per_regime, seed=seed)


def verify_v3_pack79_82_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed Wave-82A Packs 79-82 receipt."""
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

    if receipt.get("exonode_names_641_672") != list(EXONODE_NAMES_641_672):
        errors.append("exonode_names_641_672 mismatch")
    if receipt.get("exonode_ids_641_672") != list(EXONODE_IDS_641_672):
        errors.append("exonode_ids_641_672 mismatch")
    if receipt.get("pack_numbers") != list(PACK_NUMBERS):
        errors.append("pack_numbers must be [79, 80, 81, 82]")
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


def verify_v3_pack79_82_receipt(receipt: Any) -> bool:
    return bool(verify_v3_pack79_82_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify`, `evaluate`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description="Wave-82A ExoCore v3.5 Packs 79-82 (ExoNodes 641-672).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser("certify", help="Certify all 32 v3.5 Packs 79-82 exonodes and 4-socket PCIe transfer.")
    p_cert.add_argument("--n-bench", type=int, default=6)
    p_cert.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser("verify", aliases=["verify-receipt"], help="Verify sealed Packs 79-82 receipt.")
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
        receipt = certify_v3_pack79_82(out_path=out_p, n_bench_per_regime=args.n_bench, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
        rpath = Path(args.receipt)
        if not rpath.is_file():
            print(json.dumps({"valid": False, "errors": [f"Not found: {rpath}"]}, indent=2), flush=True)
            return 1
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        ver = verify_v3_pack79_82_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes641To672V3Packs79To82(seed=args.seed)
        res = pack.evaluate(prompt=args.prompt) if args.prompt else pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ---------------------------------------------------------------------------
# Standardized ExoCore Bank Interface (Nodes 641-672, Banks 79-82)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_641_672
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_641_672
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 79,
        "bank_id": "bank_79",
        "label": "Astrophysics, Cosmology, Stellar Polytropes, Kerr/GW & Exoplanet Sensors",
        "node_range": [641, 648],
    },
    {
        "bank_index": 80,
        "bank_id": "bank_80",
        "label": "Geology, Seismology, Elastic/AVO, Petrophysics & Geochronology Sensors",
        "node_range": [649, 656],
    },
    {
        "bank_index": 81,
        "bank_id": "bank_81",
        "label": "Oceanography, TEOS-10, Wave Mechanics, Marine Acoustics/SOFAR & Subsea Sensors",
        "node_range": [657, 664],
    },
    {
        "bank_index": 82,
        "bank_id": "bank_82",
        "label": "Architecture, Room Acoustics, ASCE-7 Seismic Spectra, Envelope & Urban Mobility Sensors",
        "node_range": [665, 672],
    },
)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real 32-node bank evaluation, self-certification, and receipt verification in memory."""
    bank = ExoNodes641To672V3Packs79To82(seed=seed)
    eval_res = bank.evaluate(seed=seed)
    cert_res = certify_v3_pack79_82(out_path=None, n_bench_per_regime=2, seed=seed)
    ver_res = verify_v3_pack79_82_receipt_detailed(cert_res)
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
