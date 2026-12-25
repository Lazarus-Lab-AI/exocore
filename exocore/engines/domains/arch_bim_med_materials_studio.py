"""ExoCore Multi-Domain Architecture/BIM/MEP, Materials Science & Biomedical Engineering Studio.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

Pure Python 3.13+ stdlib + NumPy clean-room deterministic engineering studio extending the
visual, physics-verified, priced-BOM studio workflow across three integrated disciplines:
  1. ``design_arch_bim_and_mep``: parametric multi-story architectural floorplan & BIM evaluator
     computing envelope UA transmittance, ASHRAE-style heating/cooling peak loads, EUI, BRE
     daylight factor, IBC egress & ADA clearance audits, ASCE-7 Equivalent Lateral Force seismic
     base shear & gravity beam/column sizing (L/360 deflection), HVAC/electrical/plumbing MEP
     sizing, multi-system embodied carbon comparison, and 9-division CSI MasterFormat priced BOM.
  2. ``run_ashby_materials_selection``: Mike Ashby performance-index materials selector and
     multi-objective Pareto frontier optimizer across 32 verified handbook metals, polymers,
     composites, ceramics, and construction materials with collision-free standalone 2x SVG chart.
  3. ``analyze_biomedical_device_and_pkpd``: quantitative orthopedic/dental/stent mechanics
     (von Mises stress, Peterson Kt, Basquin/Goodman fatigue life, cortical-bone stress shielding,
     ISO-10993 biocompatibility, ASTM F2503 MRI safety, galvanic corrosion, medical BOM) and pure-
     NumPy RK4 1- and 2-compartment PK/PD dosing simulation with Hill Emax effect and 2x SVG plot.
  4. ``swap_arch_or_med_material_diff``: unified before/after what-if swap evaluator for
     architectural structural/envelope upgrades or biomedical implant material substitutions.
  5. ``export_multidomain_interactive_studio``: 100% offline, zero-CDN, XSS-escaped HTML5 3D
     Architecture/BIM + Materials/Biomedical interactive studio viewer plus R12 2D DXF floorplan.
  6. ``self_cert``: non-vacuous deterministic physics, monotonicity, XML/SVG, and XSS certification.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import html
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote_plus

import numpy as np

# ---------------------------------------------------------------------------
# Constants, Bounds & Security Patterns
# ---------------------------------------------------------------------------

_ACTIONS: tuple[str, ...] = (
    "design_arch_bim_and_mep",
    "run_ashby_materials_selection",
    "analyze_biomedical_device_and_pkpd",
    "swap_arch_or_med_material_diff",
    "export_multidomain_interactive_studio",
    "self_cert",
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_UNSAFE_HANDLER_RE = re.compile(
    r"(?:\b(?:onload|onerror|onclick|onmouseover|onfocus|onblur|onsubmit|onchange|oninput|"
    r"onkeydown|onkeyup|onmouseenter|onmouseleave|onpointerdown|onanimationstart)\s*=|"
    r"\b(?:javascript|vbscript)\s*:|data\s*:\s*text/html)",
    re.IGNORECASE,
)

_MAX_JSON_DEPTH = 20
_MAX_ROOMS = 64
_MAX_EDITS = 128
_MAX_CUSTOM_MATERIALS = 32
_CORTICAL_BONE_MODULUS_GPA = 18.0
_SQM_TO_SQFT = 10.7639104167
_KW_TO_RT = 1.0 / 3.5168525
_R_IP_TO_SI = 0.1761101838
_GRAVITY_M_S2 = 9.80665

_STRUCTURAL_SYSTEMS: frozenset[str] = frozenset({
    "steel_frame",
    "wood_frame",
    "clt_mass_timber",
    "rc_concrete",
})

_SEISMIC_SDCS: frozenset[str] = frozenset({"A", "B", "C", "D", "E"})

_OCCUPANCY_TYPES: dict[str, dict[str, float]] = {
    "office": {
        "area_per_person_m2": 13.9,
        "live_load_kpa": 2.40,
        "lighting_w_m2": 8.5,
        "plug_w_m2": 10.8,
        "vent_cfm_per_person": 5.0,
        "vent_cfm_per_sqft": 0.06,
        "wsfu_per_100m2": 2.4,
    },
    "lab": {
        "area_per_person_m2": 9.3,
        "live_load_kpa": 4.79,
        "lighting_w_m2": 13.5,
        "plug_w_m2": 26.0,
        "vent_cfm_per_person": 10.0,
        "vent_cfm_per_sqft": 0.18,
        "wsfu_per_100m2": 5.5,
    },
    "classroom": {
        "area_per_person_m2": 1.9,
        "live_load_kpa": 1.92,
        "lighting_w_m2": 10.0,
        "plug_w_m2": 8.0,
        "vent_cfm_per_person": 10.0,
        "vent_cfm_per_sqft": 0.12,
        "wsfu_per_100m2": 3.0,
    },
    "residential": {
        "area_per_person_m2": 18.6,
        "live_load_kpa": 1.92,
        "lighting_w_m2": 5.5,
        "plug_w_m2": 6.5,
        "vent_cfm_per_person": 5.0,
        "vent_cfm_per_sqft": 0.06,
        "wsfu_per_100m2": 4.2,
    },
    "retail": {
        "area_per_person_m2": 5.6,
        "live_load_kpa": 4.79,
        "lighting_w_m2": 12.0,
        "plug_w_m2": 7.5,
        "vent_cfm_per_person": 7.5,
        "vent_cfm_per_sqft": 0.12,
        "wsfu_per_100m2": 2.0,
    },
    "assembly": {
        "area_per_person_m2": 1.4,
        "live_load_kpa": 4.79,
        "lighting_w_m2": 11.0,
        "plug_w_m2": 5.0,
        "vent_cfm_per_person": 7.5,
        "vent_cfm_per_sqft": 0.06,
        "wsfu_per_100m2": 3.5,
    },
    "corridor": {
        "area_per_person_m2": 27.9,
        "live_load_kpa": 3.83,
        "lighting_w_m2": 6.0,
        "plug_w_m2": 2.0,
        "vent_cfm_per_person": 0.0,
        "vent_cfm_per_sqft": 0.06,
        "wsfu_per_100m2": 0.5,
    },
    "storage": {
        "area_per_person_m2": 27.9,
        "live_load_kpa": 6.00,
        "lighting_w_m2": 5.0,
        "plug_w_m2": 2.0,
        "vent_cfm_per_person": 0.0,
        "vent_cfm_per_sqft": 0.12,
        "wsfu_per_100m2": 0.4,
    },
    "medical_clinic": {
        "area_per_person_m2": 9.3,
        "live_load_kpa": 2.87,
        "lighting_w_m2": 12.0,
        "plug_w_m2": 16.0,
        "vent_cfm_per_person": 10.0,
        "vent_cfm_per_sqft": 0.18,
        "wsfu_per_100m2": 5.0,
    },
}

_CLIMATE_ZONES: dict[int, dict[str, float | str]] = {
    1: {"label": "Very Hot (IECC 1)", "dt_heat_k": 10.0, "dt_cool_k": 16.0, "solar_w_m2": 540.0, "hdd65": 450.0, "cdd65": 4200.0},
    2: {"label": "Hot (IECC 2)", "dt_heat_k": 16.0, "dt_cool_k": 15.0, "solar_w_m2": 510.0, "hdd65": 1500.0, "cdd65": 3100.0},
    3: {"label": "Warm (IECC 3)", "dt_heat_k": 21.0, "dt_cool_k": 13.5, "solar_w_m2": 480.0, "hdd65": 2800.0, "cdd65": 2100.0},
    4: {"label": "Mixed (IECC 4)", "dt_heat_k": 27.0, "dt_cool_k": 12.0, "solar_w_m2": 450.0, "hdd65": 4600.0, "cdd65": 1300.0},
    5: {"label": "Cool (IECC 5)", "dt_heat_k": 33.0, "dt_cool_k": 10.5, "solar_w_m2": 420.0, "hdd65": 6100.0, "cdd65": 850.0},
    6: {"label": "Cold (IECC 6)", "dt_heat_k": 39.0, "dt_cool_k": 9.5, "solar_w_m2": 400.0, "hdd65": 7600.0, "cdd65": 550.0},
    7: {"label": "Very Cold (IECC 7)", "dt_heat_k": 45.0, "dt_cool_k": 8.5, "solar_w_m2": 380.0, "hdd65": 9400.0, "cdd65": 300.0},
    8: {"label": "Subarctic (IECC 8)", "dt_heat_k": 54.0, "dt_cool_k": 7.0, "solar_w_m2": 340.0, "hdd65": 12800.0, "cdd65": 120.0},
}

_SEISMIC_SDC_PARAMS: dict[str, dict[str, float]] = {
    "A": {"sds": 0.15, "sd1": 0.06, "importance_ie": 1.0},
    "B": {"sds": 0.30, "sd1": 0.12, "importance_ie": 1.0},
    "C": {"sds": 0.50, "sd1": 0.22, "importance_ie": 1.0},
    "D": {"sds": 0.90, "sd1": 0.45, "importance_ie": 1.0},
    "E": {"sds": 1.35, "sd1": 0.72, "importance_ie": 1.25},
}

_STRUCTURAL_SYSTEM_SPECS: dict[str, dict[str, Any]] = {
    "steel_frame": {
        "display_name": "ASTM A992 Structural Steel Moment Frame",
        "primary_material": "a992_structural_steel",
        "r_factor": 8.0,
        "omega_0": 3.0,
        "cd_factor": 5.5,
        "ct_period": 0.0724,
        "x_period": 0.80,
        "dead_load_kpa": 3.60,
        "primary_mass_kg_m2": 58.0,
        "deck_concrete_kg_m2": 165.0,
        "connector_steel_kg_m2": 4.0,
        "foundation_factor": 1.10,
        "phi_bending": 0.90,
        "beam_depth_ratio": 18.0,
        "color_hex": "#4B6584",
    },
    "wood_frame": {
        "display_name": "Light-Frame Douglas Fir Wood Shear Wall",
        "primary_material": "douglas_fir_glulam",
        "r_factor": 6.5,
        "omega_0": 3.0,
        "cd_factor": 4.0,
        "ct_period": 0.0488,
        "x_period": 0.75,
        "dead_load_kpa": 2.05,
        "primary_mass_kg_m2": 48.0,
        "deck_concrete_kg_m2": 0.0,
        "connector_steel_kg_m2": 3.2,
        "foundation_factor": 0.72,
        "phi_bending": 0.85,
        "beam_depth_ratio": 14.0,
        "color_hex": "#C58940",
    },
    "clt_mass_timber": {
        "display_name": "5-Ply Cross-Laminated Timber (CLT) & Glulam",
        "primary_material": "clt_spruce_5ply",
        "r_factor": 4.5,
        "omega_0": 2.5,
        "cd_factor": 4.0,
        "ct_period": 0.0488,
        "x_period": 0.75,
        "dead_load_kpa": 2.40,
        "primary_mass_kg_m2": 115.0,
        "deck_concrete_kg_m2": 0.0,
        "connector_steel_kg_m2": 6.5,
        "foundation_factor": 0.80,
        "phi_bending": 0.85,
        "beam_depth_ratio": 15.0,
        "color_hex": "#D4A373",
    },
    "rc_concrete": {
        "display_name": "Cast-in-Place Reinforced Concrete Frame (4,000 psi)",
        "primary_material": "concrete_4000psi",
        "r_factor": 8.0,
        "omega_0": 3.0,
        "cd_factor": 5.5,
        "ct_period": 0.0466,
        "x_period": 0.90,
        "dead_load_kpa": 5.80,
        "primary_mass_kg_m2": 490.0,
        "deck_concrete_kg_m2": 0.0,
        "connector_steel_kg_m2": 40.0,
        "foundation_factor": 1.45,
        "phi_bending": 0.90,
        "beam_depth_ratio": 13.0,
        "color_hex": "#8D99AE",
    },
}

_REGIONAL_COST_MULTIPLIERS: dict[str, float] = {
    "us_national": 1.00,
    "us_northeast": 1.24,
    "us_west_coast": 1.28,
    "us_midwest": 0.96,
    "us_south": 0.89,
    "eu_central": 1.18,
    "uk_london": 1.32,
}

_SUPPLIER_URL_TEMPLATES: dict[str, str] = {
    "Home Depot Pro": "https://www.homedepot.com/s/{query}",
    "Lowes Pro": "https://www.lowes.com/search?searchTerm={query}",
    "Ferguson": "https://www.ferguson.com/search?Ntt={query}",
    "Grainger": "https://www.grainger.com/search?searchQuery={query}",
    "Nucor": "https://nucor.com/products/?search={query}",
    "Vulcan Materials": "https://www.vulcanmaterials.com/search?q={query}",
    "OnlineMetals": "https://www.onlinemetals.com/en/search?q={query}",
    "McMaster-Carr": "https://www.mcmaster.com/products/{query}/",
    "Xometry": "https://www.xometry.com/capabilities/cnc-machining-service/?material={query}",
    "Fort Wayne Metals": "https://www.fwmetals.com/search/?q={query}",
    "Invibio": "https://invibio.com/en/search?q={query}",
    "Carpenter Tech": "https://www.carpentertechnology.com/search?q={query}",
    "CoorsTek": "https://www.coorstek.com/en/search/?q={query}",
    "SmartLam": "https://www.smartlam.com/?s={query}",
}

# ---------------------------------------------------------------------------
# 1. Built-In 32-Material Cross-Domain Engineering & Biomedical Library
# ---------------------------------------------------------------------------

EXTENDED_MATERIALS_DB: dict[str, dict[str, Any]] = {
    # --- Metals & Aerospace Alloys (12) ---
    "6061_t6_al": {
        "display_name": "Aluminum 6061-T6",
        "category": "metal",
        "density_kg_m3": 2700.0,
        "youngs_modulus_gpa": 68.9,
        "yield_or_fracture_mpa": 276.0,
        "ultimate_strength_mpa": 310.0,
        "fatigue_endurance_mpa": 96.5,
        "fracture_toughness_mpa_sqrtm": 29.0,
        "thermal_conductivity_w_mk": 167.0,
        "cte_um_mk": 23.6,
        "max_service_temp_c": 150.0,
        "cost_usd_per_kg": 8.50,
        "embodied_co2_kg_per_kg": 8.20,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "good",
        "galvanic_potential_v": -0.76,
        "color_hex": "#94A3B8",
        "supplier_channels": ["OnlineMetals", "McMaster-Carr", "Xometry"],
    },
    "7075_t6_al": {
        "display_name": "Aluminum 7075-T6",
        "category": "metal",
        "density_kg_m3": 2810.0,
        "youngs_modulus_gpa": 71.7,
        "yield_or_fracture_mpa": 503.0,
        "ultimate_strength_mpa": 572.0,
        "fatigue_endurance_mpa": 159.0,
        "fracture_toughness_mpa_sqrtm": 24.0,
        "thermal_conductivity_w_mk": 130.0,
        "cte_um_mk": 23.4,
        "max_service_temp_c": 120.0,
        "cost_usd_per_kg": 16.50,
        "embodied_co2_kg_per_kg": 9.60,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "moderate",
        "galvanic_potential_v": -0.81,
        "color_hex": "#64748B",
        "supplier_channels": ["OnlineMetals", "McMaster-Carr", "Xometry"],
    },
    "304_ss": {
        "display_name": "Stainless Steel 304",
        "category": "metal",
        "density_kg_m3": 8000.0,
        "youngs_modulus_gpa": 193.0,
        "yield_or_fracture_mpa": 215.0,
        "ultimate_strength_mpa": 505.0,
        "fatigue_endurance_mpa": 240.0,
        "fracture_toughness_mpa_sqrtm": 120.0,
        "thermal_conductivity_w_mk": 16.2,
        "cte_um_mk": 17.3,
        "max_service_temp_c": 870.0,
        "cost_usd_per_kg": 12.80,
        "embodied_co2_kg_per_kg": 6.15,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Unsafe",
        "corrosion_grade": "good",
        "galvanic_potential_v": -0.08,
        "color_hex": "#78909C",
        "supplier_channels": ["OnlineMetals", "McMaster-Carr", "Grainger"],
    },
    "316lvm_implant_ss": {
        "display_name": "Implant Stainless Steel 316LVM (ASTM F138)",
        "category": "metal",
        "density_kg_m3": 8000.0,
        "youngs_modulus_gpa": 193.0,
        "yield_or_fracture_mpa": 690.0,
        "ultimate_strength_mpa": 860.0,
        "fatigue_endurance_mpa": 310.0,
        "fracture_toughness_mpa_sqrtm": 110.0,
        "thermal_conductivity_w_mk": 16.3,
        "cte_um_mk": 16.0,
        "max_service_temp_c": 400.0,
        "cost_usd_per_kg": 42.00,
        "embodied_co2_kg_per_kg": 6.80,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "excellent",
        "galvanic_potential_v": -0.08,
        "color_hex": "#607D8B",
        "supplier_channels": ["Carpenter Tech", "Fort Wayne Metals", "OnlineMetals"],
    },
    "ti_6al_4v_eli": {
        "display_name": "Titanium Ti-6Al-4V ELI Grade 23 (ASTM F136)",
        "category": "metal",
        "density_kg_m3": 4430.0,
        "youngs_modulus_gpa": 110.0,
        "yield_or_fracture_mpa": 795.0,
        "ultimate_strength_mpa": 860.0,
        "fatigue_endurance_mpa": 450.0,
        "fracture_toughness_mpa_sqrtm": 75.0,
        "thermal_conductivity_w_mk": 6.7,
        "cte_um_mk": 8.6,
        "max_service_temp_c": 400.0,
        "cost_usd_per_kg": 135.00,
        "embodied_co2_kg_per_kg": 36.00,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": -0.05,
        "color_hex": "#38BDF8",
        "supplier_channels": ["Carpenter Tech", "Fort Wayne Metals", "Xometry"],
    },
    "cocrmo_f75": {
        "display_name": "Cobalt-Chromium-Molybdenum (ASTM F75)",
        "category": "metal",
        "density_kg_m3": 8300.0,
        "youngs_modulus_gpa": 210.0,
        "yield_or_fracture_mpa": 515.0,
        "ultimate_strength_mpa": 725.0,
        "fatigue_endurance_mpa": 330.0,
        "fracture_toughness_mpa_sqrtm": 65.0,
        "thermal_conductivity_w_mk": 13.0,
        "cte_um_mk": 14.0,
        "max_service_temp_c": 650.0,
        "cost_usd_per_kg": 165.00,
        "embodied_co2_kg_per_kg": 28.00,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": -0.02,
        "color_hex": "#475569",
        "supplier_channels": ["Carpenter Tech", "Fort Wayne Metals", "Xometry"],
    },
    "nitinol_superelastic": {
        "display_name": "Nitinol NiTi Superelastic (ASTM F2063)",
        "category": "metal",
        "density_kg_m3": 6450.0,
        "youngs_modulus_gpa": 45.0,
        "yield_or_fracture_mpa": 560.0,
        "ultimate_strength_mpa": 1050.0,
        "fatigue_endurance_mpa": 350.0,
        "fracture_toughness_mpa_sqrtm": 40.0,
        "thermal_conductivity_w_mk": 18.0,
        "cte_um_mk": 11.0,
        "max_service_temp_c": 100.0,
        "cost_usd_per_kg": 480.00,
        "embodied_co2_kg_per_kg": 42.00,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "excellent",
        "galvanic_potential_v": -0.10,
        "color_hex": "#0EA5E9",
        "supplier_channels": ["Fort Wayne Metals", "Xometry"],
    },
    "inconel_718": {
        "display_name": "Inconel 718 Nickel Superalloy",
        "category": "metal",
        "density_kg_m3": 8190.0,
        "youngs_modulus_gpa": 205.0,
        "yield_or_fracture_mpa": 1035.0,
        "ultimate_strength_mpa": 1240.0,
        "fatigue_endurance_mpa": 550.0,
        "fracture_toughness_mpa_sqrtm": 95.0,
        "thermal_conductivity_w_mk": 11.4,
        "cte_um_mk": 13.0,
        "max_service_temp_c": 700.0,
        "cost_usd_per_kg": 95.00,
        "embodied_co2_kg_per_kg": 24.00,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": -0.04,
        "color_hex": "#6366F1",
        "supplier_channels": ["OnlineMetals", "Carpenter Tech", "Xometry"],
    },
    "a992_structural_steel": {
        "display_name": "Structural Steel ASTM A992",
        "category": "metal",
        "density_kg_m3": 7850.0,
        "youngs_modulus_gpa": 200.0,
        "yield_or_fracture_mpa": 345.0,
        "ultimate_strength_mpa": 450.0,
        "fatigue_endurance_mpa": 225.0,
        "fracture_toughness_mpa_sqrtm": 60.0,
        "thermal_conductivity_w_mk": 50.0,
        "cte_um_mk": 11.7,
        "max_service_temp_c": 400.0,
        "cost_usd_per_kg": 1.65,
        "embodied_co2_kg_per_kg": 1.55,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Unsafe",
        "corrosion_grade": "fair",
        "galvanic_potential_v": -0.60,
        "color_hex": "#475569",
        "supplier_channels": ["Nucor", "OnlineMetals", "Grainger"],
    },
    "c110_copper": {
        "display_name": "ETP Copper C11000",
        "category": "metal",
        "density_kg_m3": 8940.0,
        "youngs_modulus_gpa": 117.0,
        "yield_or_fracture_mpa": 220.0,
        "ultimate_strength_mpa": 275.0,
        "fatigue_endurance_mpa": 95.0,
        "fracture_toughness_mpa_sqrtm": 80.0,
        "thermal_conductivity_w_mk": 391.0,
        "cte_um_mk": 17.0,
        "max_service_temp_c": 200.0,
        "cost_usd_per_kg": 24.00,
        "embodied_co2_kg_per_kg": 4.10,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "good",
        "galvanic_potential_v": -0.36,
        "color_hex": "#D97706",
        "supplier_channels": ["OnlineMetals", "McMaster-Carr", "Ferguson"],
    },
    "az31b_magnesium": {
        "display_name": "Magnesium Alloy AZ31B",
        "category": "metal",
        "density_kg_m3": 1770.0,
        "youngs_modulus_gpa": 45.0,
        "yield_or_fracture_mpa": 200.0,
        "ultimate_strength_mpa": 260.0,
        "fatigue_endurance_mpa": 90.0,
        "fracture_toughness_mpa_sqrtm": 18.0,
        "thermal_conductivity_w_mk": 96.0,
        "cte_um_mk": 26.0,
        "max_service_temp_c": 150.0,
        "cost_usd_per_kg": 19.00,
        "embodied_co2_kg_per_kg": 14.50,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Conditional",
        "corrosion_grade": "poor",
        "galvanic_potential_v": -1.60,
        "color_hex": "#CBD5E1",
        "supplier_channels": ["OnlineMetals", "McMaster-Carr"],
    },
    "tungsten_alloy": {
        "display_name": "Heavy Tungsten Alloy W-Ni-Fe",
        "category": "metal",
        "density_kg_m3": 18000.0,
        "youngs_modulus_gpa": 350.0,
        "yield_or_fracture_mpa": 650.0,
        "ultimate_strength_mpa": 900.0,
        "fatigue_endurance_mpa": 320.0,
        "fracture_toughness_mpa_sqrtm": 12.0,
        "thermal_conductivity_w_mk": 110.0,
        "cte_um_mk": 5.2,
        "max_service_temp_c": 1000.0,
        "cost_usd_per_kg": 120.00,
        "embodied_co2_kg_per_kg": 38.00,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Unsafe",
        "corrosion_grade": "good",
        "galvanic_potential_v": -0.18,
        "color_hex": "#334155",
        "supplier_channels": ["McMaster-Carr", "OnlineMetals"],
    },
    # --- Polymers, Elastomers & Bio-Polymers (9) ---
    "peek_optima": {
        "display_name": "PEEK-OPTIMA Implantable Polymer (ASTM F2026)",
        "category": "polymer",
        "density_kg_m3": 1320.0,
        "youngs_modulus_gpa": 3.8,
        "yield_or_fracture_mpa": 100.0,
        "ultimate_strength_mpa": 105.0,
        "fatigue_endurance_mpa": 52.0,
        "fracture_toughness_mpa_sqrtm": 4.8,
        "thermal_conductivity_w_mk": 0.25,
        "cte_um_mk": 47.0,
        "max_service_temp_c": 250.0,
        "cost_usd_per_kg": 620.00,
        "embodied_co2_kg_per_kg": 12.50,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#22C55E",
        "supplier_channels": ["Invibio", "Xometry", "McMaster-Carr"],
    },
    "uhmwpe_medical": {
        "display_name": "Medical UHMWPE (ASTM F648)",
        "category": "polymer",
        "density_kg_m3": 935.0,
        "youngs_modulus_gpa": 0.85,
        "yield_or_fracture_mpa": 24.0,
        "ultimate_strength_mpa": 42.0,
        "fatigue_endurance_mpa": 15.0,
        "fracture_toughness_mpa_sqrtm": 3.5,
        "thermal_conductivity_w_mk": 0.44,
        "cte_um_mk": 150.0,
        "max_service_temp_c": 80.0,
        "cost_usd_per_kg": 85.00,
        "embodied_co2_kg_per_kg": 3.40,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#4ADE80",
        "supplier_channels": ["McMaster-Carr", "Xometry"],
    },
    "ptfe_medical": {
        "display_name": "Medical PTFE (ASTM F754)",
        "category": "polymer",
        "density_kg_m3": 2160.0,
        "youngs_modulus_gpa": 0.50,
        "yield_or_fracture_mpa": 23.0,
        "ultimate_strength_mpa": 30.0,
        "fatigue_endurance_mpa": 11.0,
        "fracture_toughness_mpa_sqrtm": 2.5,
        "thermal_conductivity_w_mk": 0.25,
        "cte_um_mk": 125.0,
        "max_service_temp_c": 260.0,
        "cost_usd_per_kg": 95.00,
        "embodied_co2_kg_per_kg": 9.80,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#86EFAC",
        "supplier_channels": ["McMaster-Carr", "Grainger"],
    },
    "medical_silicone_shore50a": {
        "display_name": "Medical Silicone Elastomer (Shore 50A)",
        "category": "polymer",
        "density_kg_m3": 1140.0,
        "youngs_modulus_gpa": 0.004,
        "yield_or_fracture_mpa": 8.5,
        "ultimate_strength_mpa": 9.2,
        "fatigue_endurance_mpa": 3.5,
        "fracture_toughness_mpa_sqrtm": 0.8,
        "thermal_conductivity_w_mk": 0.20,
        "cte_um_mk": 300.0,
        "max_service_temp_c": 200.0,
        "cost_usd_per_kg": 110.00,
        "embodied_co2_kg_per_kg": 7.20,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#A7F3D0",
        "supplier_channels": ["McMaster-Carr", "Xometry"],
    },
    "plla_bioresorbable": {
        "display_name": "Poly-L-Lactic Acid PLLA (Bioresorbable)",
        "category": "polymer",
        "density_kg_m3": 1250.0,
        "youngs_modulus_gpa": 3.5,
        "yield_or_fracture_mpa": 65.0,
        "ultimate_strength_mpa": 70.0,
        "fatigue_endurance_mpa": 24.0,
        "fracture_toughness_mpa_sqrtm": 2.2,
        "thermal_conductivity_w_mk": 0.13,
        "cte_um_mk": 70.0,
        "max_service_temp_c": 55.0,
        "cost_usd_per_kg": 450.00,
        "embodied_co2_kg_per_kg": 2.80,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "bioresorbable",
        "galvanic_potential_v": None,
        "color_hex": "#34D399",
        "supplier_channels": ["Invibio", "Xometry"],
    },
    "pa12_cf": {
        "display_name": "Carbon-Fiber Nylon PA12-CF",
        "category": "polymer",
        "density_kg_m3": 1180.0,
        "youngs_modulus_gpa": 8.5,
        "yield_or_fracture_mpa": 85.0,
        "ultimate_strength_mpa": 92.0,
        "fatigue_endurance_mpa": 38.0,
        "fracture_toughness_mpa_sqrtm": 4.2,
        "thermal_conductivity_w_mk": 0.45,
        "cte_um_mk": 35.0,
        "max_service_temp_c": 140.0,
        "cost_usd_per_kg": 78.00,
        "embodied_co2_kg_per_kg": 11.00,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "excellent",
        "galvanic_potential_v": None,
        "color_hex": "#10B981",
        "supplier_channels": ["Xometry", "McMaster-Carr"],
    },
    "polycarbonate": {
        "display_name": "Engineering Polycarbonate (PC)",
        "category": "polymer",
        "density_kg_m3": 1200.0,
        "youngs_modulus_gpa": 2.4,
        "yield_or_fracture_mpa": 63.0,
        "ultimate_strength_mpa": 68.0,
        "fatigue_endurance_mpa": 22.0,
        "fracture_toughness_mpa_sqrtm": 2.6,
        "thermal_conductivity_w_mk": 0.20,
        "cte_um_mk": 68.0,
        "max_service_temp_c": 125.0,
        "cost_usd_per_kg": 8.50,
        "embodied_co2_kg_per_kg": 6.00,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "good",
        "galvanic_potential_v": None,
        "color_hex": "#6EE7B7",
        "supplier_channels": ["McMaster-Carr", "OnlineMetals", "Grainger"],
    },
    "delrin_pom": {
        "display_name": "Acetal Homopolymer Delrin (POM)",
        "category": "polymer",
        "density_kg_m3": 1410.0,
        "youngs_modulus_gpa": 3.1,
        "yield_or_fracture_mpa": 69.0,
        "ultimate_strength_mpa": 72.0,
        "fatigue_endurance_mpa": 30.0,
        "fracture_toughness_mpa_sqrtm": 3.0,
        "thermal_conductivity_w_mk": 0.31,
        "cte_um_mk": 110.0,
        "max_service_temp_c": 85.0,
        "cost_usd_per_kg": 9.50,
        "embodied_co2_kg_per_kg": 4.20,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "good",
        "galvanic_potential_v": None,
        "color_hex": "#059669",
        "supplier_channels": ["McMaster-Carr", "OnlineMetals", "Xometry"],
    },
    "hdpe": {
        "display_name": "High-Density Polyethylene (HDPE)",
        "category": "polymer",
        "density_kg_m3": 955.0,
        "youngs_modulus_gpa": 1.05,
        "yield_or_fracture_mpa": 26.0,
        "ultimate_strength_mpa": 31.0,
        "fatigue_endurance_mpa": 11.0,
        "fracture_toughness_mpa_sqrtm": 1.8,
        "thermal_conductivity_w_mk": 0.48,
        "cte_um_mk": 120.0,
        "max_service_temp_c": 80.0,
        "cost_usd_per_kg": 2.80,
        "embodied_co2_kg_per_kg": 1.90,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "excellent",
        "galvanic_potential_v": None,
        "color_hex": "#16A34A",
        "supplier_channels": ["McMaster-Carr", "Grainger", "Home Depot Pro"],
    },
    # --- Composites & Ceramics (6) ---
    "cfrp_quasi_iso": {
        "display_name": "Quasi-Isotropic Carbon Fiber Epoxy (CFRP)",
        "category": "composite",
        "density_kg_m3": 1550.0,
        "youngs_modulus_gpa": 70.0,
        "yield_or_fracture_mpa": 600.0,
        "ultimate_strength_mpa": 650.0,
        "fatigue_endurance_mpa": 320.0,
        "fracture_toughness_mpa_sqrtm": 35.0,
        "thermal_conductivity_w_mk": 7.0,
        "cte_um_mk": 2.1,
        "max_service_temp_c": 160.0,
        "cost_usd_per_kg": 115.00,
        "embodied_co2_kg_per_kg": 28.50,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "excellent",
        "galvanic_potential_v": None,
        "color_hex": "#F59E0B",
        "supplier_channels": ["McMaster-Carr", "Xometry"],
    },
    "gfrp_e_glass": {
        "display_name": "E-Glass Epoxy Composite (GFRP)",
        "category": "composite",
        "density_kg_m3": 1900.0,
        "youngs_modulus_gpa": 26.0,
        "yield_or_fracture_mpa": 350.0,
        "ultimate_strength_mpa": 380.0,
        "fatigue_endurance_mpa": 120.0,
        "fracture_toughness_mpa_sqrtm": 22.0,
        "thermal_conductivity_w_mk": 0.40,
        "cte_um_mk": 14.0,
        "max_service_temp_c": 140.0,
        "cost_usd_per_kg": 18.00,
        "embodied_co2_kg_per_kg": 8.50,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "excellent",
        "galvanic_potential_v": None,
        "color_hex": "#FBBF24",
        "supplier_channels": ["McMaster-Carr", "Grainger"],
    },
    "alumina_995_bioceramic": {
        "display_name": "99.5% Alumina Bioceramic (ISO 6474-1)",
        "category": "ceramic",
        "density_kg_m3": 3960.0,
        "youngs_modulus_gpa": 380.0,
        "yield_or_fracture_mpa": 350.0,
        "ultimate_strength_mpa": 380.0,
        "fatigue_endurance_mpa": 190.0,
        "fracture_toughness_mpa_sqrtm": 4.2,
        "thermal_conductivity_w_mk": 30.0,
        "cte_um_mk": 8.1,
        "max_service_temp_c": 1500.0,
        "cost_usd_per_kg": 180.00,
        "embodied_co2_kg_per_kg": 11.20,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#EC4899",
        "supplier_channels": ["CoorsTek", "McMaster-Carr"],
    },
    "zirconia_ytzp_dental": {
        "display_name": "Y-TZP Zirconia Bioceramic (ISO 13356)",
        "category": "ceramic",
        "density_kg_m3": 6050.0,
        "youngs_modulus_gpa": 210.0,
        "yield_or_fracture_mpa": 950.0,
        "ultimate_strength_mpa": 1000.0,
        "fatigue_endurance_mpa": 520.0,
        "fracture_toughness_mpa_sqrtm": 9.0,
        "thermal_conductivity_w_mk": 2.2,
        "cte_um_mk": 10.5,
        "max_service_temp_c": 1000.0,
        "cost_usd_per_kg": 320.00,
        "embodied_co2_kg_per_kg": 16.00,
        "biocompatible_iso10993": True,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#F472B6",
        "supplier_channels": ["CoorsTek", "Xometry"],
    },
    "silicon_carbide": {
        "display_name": "Sintered Silicon Carbide (SiC)",
        "category": "ceramic",
        "density_kg_m3": 3100.0,
        "youngs_modulus_gpa": 410.0,
        "yield_or_fracture_mpa": 400.0,
        "ultimate_strength_mpa": 420.0,
        "fatigue_endurance_mpa": 250.0,
        "fracture_toughness_mpa_sqrtm": 4.6,
        "thermal_conductivity_w_mk": 120.0,
        "cte_um_mk": 4.0,
        "max_service_temp_c": 1600.0,
        "cost_usd_per_kg": 140.00,
        "embodied_co2_kg_per_kg": 18.00,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#DB2777",
        "supplier_channels": ["CoorsTek", "McMaster-Carr"],
    },
    "borosilicate_glass": {
        "display_name": "Borosilicate Glass 3.3",
        "category": "ceramic",
        "density_kg_m3": 2230.0,
        "youngs_modulus_gpa": 64.0,
        "yield_or_fracture_mpa": 70.0,
        "ultimate_strength_mpa": 70.0,
        "fatigue_endurance_mpa": 32.0,
        "fracture_toughness_mpa_sqrtm": 0.75,
        "thermal_conductivity_w_mk": 1.14,
        "cte_um_mk": 3.3,
        "max_service_temp_c": 450.0,
        "cost_usd_per_kg": 14.00,
        "embodied_co2_kg_per_kg": 1.40,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#F9A8D4",
        "supplier_channels": ["McMaster-Carr", "Grainger"],
    },
    # --- Architectural / Civil Construction Materials (5) ---
    "concrete_4000psi": {
        "display_name": "Normal-Weight Concrete 4,000 psi",
        "category": "architectural",
        "density_kg_m3": 2400.0,
        "youngs_modulus_gpa": 24.8,
        "yield_or_fracture_mpa": 27.6,
        "ultimate_strength_mpa": 27.6,
        "fatigue_endurance_mpa": 13.8,
        "fracture_toughness_mpa_sqrtm": 0.80,
        "thermal_conductivity_w_mk": 1.40,
        "cte_um_mk": 10.0,
        "max_service_temp_c": 300.0,
        "cost_usd_per_kg": 0.085,
        "embodied_co2_kg_per_kg": 0.145,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "good",
        "galvanic_potential_v": None,
        "color_hex": "#A8A29E",
        "supplier_channels": ["Vulcan Materials", "Home Depot Pro"],
    },
    "concrete_6000psi": {
        "display_name": "High-Strength Concrete 6,000 psi",
        "category": "architectural",
        "density_kg_m3": 2440.0,
        "youngs_modulus_gpa": 30.4,
        "yield_or_fracture_mpa": 41.4,
        "ultimate_strength_mpa": 41.4,
        "fatigue_endurance_mpa": 20.7,
        "fracture_toughness_mpa_sqrtm": 1.00,
        "thermal_conductivity_w_mk": 1.50,
        "cte_um_mk": 10.0,
        "max_service_temp_c": 300.0,
        "cost_usd_per_kg": 0.105,
        "embodied_co2_kg_per_kg": 0.175,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "good",
        "galvanic_potential_v": None,
        "color_hex": "#78716C",
        "supplier_channels": ["Vulcan Materials", "Home Depot Pro"],
    },
    "douglas_fir_glulam": {
        "display_name": "Douglas Fir Structural Glulam (24F-V4)",
        "category": "architectural",
        "density_kg_m3": 560.0,
        "youngs_modulus_gpa": 12.4,
        "yield_or_fracture_mpa": 35.0,
        "ultimate_strength_mpa": 42.0,
        "fatigue_endurance_mpa": 18.0,
        "fracture_toughness_mpa_sqrtm": 1.80,
        "thermal_conductivity_w_mk": 0.13,
        "cte_um_mk": 4.5,
        "max_service_temp_c": 100.0,
        "cost_usd_per_kg": 2.40,
        "embodied_co2_kg_per_kg": 0.35,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "moderate",
        "galvanic_potential_v": None,
        "color_hex": "#D97706",
        "supplier_channels": ["Home Depot Pro", "Lowes Pro", "SmartLam"],
    },
    "clt_spruce_5ply": {
        "display_name": "5-Ply Cross-Laminated Timber (CLT Spruce)",
        "category": "architectural",
        "density_kg_m3": 490.0,
        "youngs_modulus_gpa": 10.5,
        "yield_or_fracture_mpa": 24.0,
        "ultimate_strength_mpa": 32.0,
        "fatigue_endurance_mpa": 13.0,
        "fracture_toughness_mpa_sqrtm": 1.60,
        "thermal_conductivity_w_mk": 0.12,
        "cte_um_mk": 5.0,
        "max_service_temp_c": 100.0,
        "cost_usd_per_kg": 2.15,
        "embodied_co2_kg_per_kg": 0.28,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "moderate",
        "galvanic_potential_v": None,
        "color_hex": "#B45309",
        "supplier_channels": ["SmartLam", "Home Depot Pro", "Lowes Pro"],
    },
    "low_e_double_glazing": {
        "display_name": "Low-E Argon Double-Pane Architectural Glazing",
        "category": "architectural",
        "density_kg_m3": 2500.0,
        "youngs_modulus_gpa": 70.0,
        "yield_or_fracture_mpa": 55.0,
        "ultimate_strength_mpa": 55.0,
        "fatigue_endurance_mpa": 25.0,
        "fracture_toughness_mpa_sqrtm": 0.75,
        "thermal_conductivity_w_mk": 0.80,
        "cte_um_mk": 8.5,
        "max_service_temp_c": 200.0,
        "cost_usd_per_kg": 6.20,
        "embodied_co2_kg_per_kg": 1.35,
        "biocompatible_iso10993": False,
        "mri_safe_class": "MR_Safe",
        "corrosion_grade": "outstanding",
        "galvanic_potential_v": None,
        "color_hex": "#7DD3FC",
        "supplier_channels": ["Lowes Pro", "Home Depot Pro", "Grainger"],
    },
}

# ---------------------------------------------------------------------------
# 2. CSI MasterFormat Construction & MEP Reference Cost Catalog (9 Divisions)
# ---------------------------------------------------------------------------

CSI_CONSTRUCTION_CATALOG: dict[str, dict[str, Any]] = {
    "03": {
        "division": "03",
        "title": "03 Concrete",
        "unit": "yd3",
        "material_usd_per_unit": 168.0,
        "installed_usd_per_unit": 295.0,
        "price_band_usd": [245.0, 360.0],
        "suppliers": ["Vulcan Materials", "Home Depot Pro"],
        "query": "4000 psi ready mix structural concrete",
        "pricing_mode": "offline_reference_catalog",
    },
    "05": {
        "division": "05",
        "title": "05 Structural Steel",
        "unit": "lb",
        "material_usd_per_unit": 1.75,
        "installed_usd_per_unit": 2.95,
        "price_band_usd": [2.40, 3.65],
        "suppliers": ["Nucor", "OnlineMetals", "Grainger"],
        "query": "ASTM A992 wide flange structural steel beam",
        "pricing_mode": "offline_reference_catalog",
    },
    "06": {
        "division": "06",
        "title": "06 Wood / Glulam / CLT",
        "unit": "bf",
        "material_usd_per_unit": 1.85,
        "installed_usd_per_unit": 3.15,
        "price_band_usd": [2.50, 4.10],
        "suppliers": ["SmartLam", "Home Depot Pro", "Lowes Pro"],
        "query": "structural glulam CLT cross laminated timber",
        "pricing_mode": "offline_reference_catalog",
    },
    "07": {
        "division": "07",
        "title": "07 Thermal & Moisture Protection",
        "unit": "sf",
        "material_usd_per_unit": 3.40,
        "installed_usd_per_unit": 7.20,
        "price_band_usd": [5.80, 9.80],
        "suppliers": ["Home Depot Pro", "Lowes Pro", "Grainger"],
        "query": "continuous polyiso mineral wool insulation roof membrane",
        "pricing_mode": "offline_reference_catalog",
    },
    "08": {
        "division": "08",
        "title": "08 Openings & Glazing",
        "unit": "sf",
        "material_usd_per_unit": 44.0,
        "installed_usd_per_unit": 72.0,
        "price_band_usd": [58.0, 96.0],
        "suppliers": ["Lowes Pro", "Home Depot Pro", "Grainger"],
        "query": "low-E argon double glazing commercial storefront window",
        "pricing_mode": "offline_reference_catalog",
    },
    "09": {
        "division": "09",
        "title": "09 Finishes & Drywall",
        "unit": "sf",
        "material_usd_per_unit": 5.80,
        "installed_usd_per_unit": 14.50,
        "price_band_usd": [11.50, 19.00],
        "suppliers": ["Home Depot Pro", "Lowes Pro"],
        "query": "type X gypsum drywall acoustic ceiling commercial flooring",
        "pricing_mode": "offline_reference_catalog",
    },
    "22": {
        "division": "22",
        "title": "22 Plumbing",
        "unit": "sf",
        "material_usd_per_unit": 4.20,
        "installed_usd_per_unit": 10.80,
        "price_band_usd": [8.50, 15.00],
        "suppliers": ["Ferguson", "Grainger", "Home Depot Pro"],
        "query": "commercial copper PEX plumbing fixtures DWV piping",
        "pricing_mode": "offline_reference_catalog",
    },
    "23": {
        "division": "23",
        "title": "23 HVAC & Ductwork",
        "unit": "ton",
        "material_usd_per_unit": 2450.0,
        "installed_usd_per_unit": 4250.0,
        "price_band_usd": [3500.0, 5400.0],
        "suppliers": ["Ferguson", "Grainger"],
        "query": "commercial VRF heat pump HVAC galvanized ductwork",
        "pricing_mode": "offline_reference_catalog",
    },
    "26": {
        "division": "26",
        "title": "26 Electrical",
        "unit": "sf",
        "material_usd_per_unit": 7.10,
        "installed_usd_per_unit": 17.50,
        "price_band_usd": [14.00, 23.50],
        "suppliers": ["Grainger", "Ferguson", "Home Depot Pro"],
        "query": "240V commercial electrical panelboard EMT conduit LED lighting",
        "pricing_mode": "offline_reference_catalog",
    },
}

# ---------------------------------------------------------------------------
# 3. Validation, Sanitization & Canonical Serialization Helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, depth: int = 0) -> None:
    if depth > _MAX_JSON_DEPTH:
        raise ValueError("Input JSON nesting depth exceeds safety limit")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > 131072:
            raise ValueError("String field exceeds safety length limit")
        if _UNSAFE_HANDLER_RE.search(value):
            raise ValueError("Unsafe script handler or executable URI scheme rejected fail-closed")
        return
    if isinstance(value, int):
        if abs(value) > 10**18:
            raise ValueError("Integer magnitude exceeds finite safety limit")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite floating-point value (NaN or Inf) is not allowed")
        return
    if isinstance(value, list):
        if len(value) > 5000:
            raise ValueError("List length exceeds safety limit")
        for item in value:
            _validate_finite_json(item, depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 1000:
            raise ValueError("Object key count exceeds safety limit")
        for k, v in value.items():
            if not isinstance(k, str) or not k or len(k) > 128:
                raise ValueError("JSON object keys must be non-empty strings <= 128 chars")
            _validate_finite_json(v, depth + 1)
        return
    raise ValueError(f"Unsupported non-JSON value type: {type(value).__name__}")


def _req_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return fv


def _req_int(value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return value


def _req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _req_str(value: Any, name: str, *, max_len: int = 160, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    s = value.strip()
    if not allow_empty and not s:
        raise ValueError(f"{name} must be a non-empty string")
    if len(s) > max_len:
        raise ValueError(f"{name} exceeds maximum length {max_len}")
    if _UNSAFE_HANDLER_RE.search(s):
        raise ValueError(f"{name} contains disallowed script/handler injection pattern")
    return s


def _req_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"{name} must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}$")
    return value


def _make_supplier_url(supplier_name: str, query: str) -> str:
    tpl = _SUPPLIER_URL_TEMPLATES.get(supplier_name, "https://www.grainger.com/search?searchQuery={query}")
    url = tpl.format(query=quote_plus(query))
    if not url.startswith("https://"):
        raise ValueError("Supplier reference URL must use https://")
    return url


def _safe_json_for_script_tag(obj: Any) -> str:
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _format_csv(headers: list[str], rows: list[list[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def _format_markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def _esc(cell: Any) -> str:
        return str(cell).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(_esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_esc(c) for c in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Action 1: Architecture / BIM / Structural / Seismic / MEP / CSI BOM
# ---------------------------------------------------------------------------


def _default_arch_rooms() -> list[dict[str, Any]]:
    return [
        {
            "id": "office_open",
            "name": "Open Engineering Studio",
            "story": 1,
            "x_m": 0.0,
            "y_m": 0.0,
            "width_m": 10.0,
            "depth_m": 8.0,
            "height_m": 3.4,
            "occupancy": "office",
            "window_wall_ratio": 0.38,
            "door_width_m": 0.965,
        },
        {
            "id": "wet_lab",
            "name": "Prototyping & Bio Lab",
            "story": 1,
            "x_m": 10.0,
            "y_m": 0.0,
            "width_m": 8.0,
            "depth_m": 8.0,
            "height_m": 3.4,
            "occupancy": "lab",
            "window_wall_ratio": 0.30,
            "door_width_m": 1.067,
        },
        {
            "id": "corridor_main",
            "name": "Central Egress Corridor",
            "story": 1,
            "x_m": 0.0,
            "y_m": 8.0,
            "width_m": 18.0,
            "depth_m": 2.4,
            "height_m": 3.4,
            "occupancy": "corridor",
            "window_wall_ratio": 0.15,
            "door_width_m": 1.118,
        },
        {
            "id": "conf_suite",
            "name": "Design Review & Clinic Room",
            "story": 1,
            "x_m": 0.0,
            "y_m": 10.4,
            "width_m": 9.0,
            "depth_m": 5.6,
            "height_m": 3.4,
            "occupancy": "classroom",
            "window_wall_ratio": 0.35,
            "door_width_m": 0.965,
        },
        {
            "id": "mech_storage",
            "name": "MEP & Archive Room",
            "story": 1,
            "x_m": 9.0,
            "y_m": 10.4,
            "width_m": 9.0,
            "depth_m": 5.6,
            "height_m": 3.4,
            "occupancy": "storage",
            "window_wall_ratio": 0.12,
            "door_width_m": 0.965,
        },
    ]


def _normalize_room(raw: Any, stories: int, default_wall_r: float, default_roof_r: float) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Each room entry must be a JSON object")
    rid = _req_id(raw.get("id"), "room.id")
    rname = _req_str(raw.get("name", rid), "room.name", max_len=120)
    story = _req_int(raw.get("story", 1), f"room[{rid}].story", min_val=1, max_val=stories)
    x_m = _req_float(raw.get("x_m", 0.0), f"room[{rid}].x_m", min_val=-500.0, max_val=500.0)
    y_m = _req_float(raw.get("y_m", 0.0), f"room[{rid}].y_m", min_val=-500.0, max_val=500.0)
    w_m = _req_float(raw.get("width_m", 6.0), f"room[{rid}].width_m", min_val=1.2, max_val=120.0)
    d_m = _req_float(raw.get("depth_m", 5.0), f"room[{rid}].depth_m", min_val=1.2, max_val=120.0)
    h_m = _req_float(raw.get("height_m", 3.2), f"room[{rid}].height_m", min_val=2.2, max_val=14.0)
    occ = raw.get("occupancy", "office")
    if not isinstance(occ, str) or occ not in _OCCUPANCY_TYPES:
        raise ValueError(f"room[{rid}].occupancy {occ!r} invalid. Valid: {sorted(_OCCUPANCY_TYPES)}")
    wwr = _req_float(raw.get("window_wall_ratio", 0.30), f"room[{rid}].window_wall_ratio", min_val=0.0, max_val=0.85)
    wall_r = _req_float(raw.get("wall_r_value", default_wall_r), f"room[{rid}].wall_r_value", min_val=4.0, max_val=80.0)
    roof_r = _req_float(raw.get("roof_r_value", default_roof_r), f"room[{rid}].roof_r_value", min_val=8.0, max_val=120.0)
    door_w = _req_float(raw.get("door_width_m", 0.965), f"room[{rid}].door_width_m", min_val=0.50, max_val=4.0)
    return {
        "id": rid,
        "name": rname,
        "story": story,
        "x_m": round(x_m, 4),
        "y_m": round(y_m, 4),
        "width_m": round(w_m, 4),
        "depth_m": round(d_m, 4),
        "height_m": round(h_m, 4),
        "occupancy": occ,
        "window_wall_ratio": round(wwr, 4),
        "wall_r_value": round(wall_r, 3),
        "roof_r_value": round(roof_r, 3),
        "door_width_m": round(door_w, 4),
    }


def _apply_arch_edits(
    state: dict[str, Any],
    edits: list[Any],
) -> list[dict[str, Any]]:
    if len(edits) > _MAX_EDITS:
        raise ValueError(f"Too many edits ({len(edits)} > {_MAX_EDITS})")
    history: list[dict[str, Any]] = list(state.get("edit_history", []))
    rooms: list[dict[str, Any]] = state["rooms"]
    stories = state["stories"]
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(f"edits[{idx}] must be a JSON object")
        op = edit.get("op")
        if op == "add_room":
            if len(rooms) >= _MAX_ROOMS:
                raise ValueError(f"Room count exceeds maximum {_MAX_ROOMS}")
            new_room = _normalize_room(edit.get("room"), stories, state["wall_r_value"], state["roof_r_value"])
            if any(r["id"] == new_room["id"] for r in rooms):
                raise ValueError(f"Duplicate room id {new_room['id']!r} in add_room")
            rooms.append(new_room)
            history.append({"op": "add_room", "room_id": new_room["id"]})
        elif op == "resize_room":
            rid = _req_id(edit.get("room_id"), f"edits[{idx}].room_id")
            target = next((r for r in rooms if r["id"] == rid), None)
            if target is None:
                raise ValueError(f"resize_room target {rid!r} not found")
            if "width_m" in edit:
                target["width_m"] = round(_req_float(edit["width_m"], "width_m", min_val=1.2, max_val=120.0), 4)
            if "depth_m" in edit:
                target["depth_m"] = round(_req_float(edit["depth_m"], "depth_m", min_val=1.2, max_val=120.0), 4)
            if "height_m" in edit:
                target["height_m"] = round(_req_float(edit["height_m"], "height_m", min_val=2.2, max_val=14.0), 4)
            if "window_wall_ratio" in edit:
                target["window_wall_ratio"] = round(
                    _req_float(edit["window_wall_ratio"], "window_wall_ratio", min_val=0.0, max_val=0.85), 4
                )
            history.append({"op": "resize_room", "room_id": rid})
        elif op == "move_room":
            rid = _req_id(edit.get("room_id"), f"edits[{idx}].room_id")
            target = next((r for r in rooms if r["id"] == rid), None)
            if target is None:
                raise ValueError(f"move_room target {rid!r} not found")
            if "x_m" in edit:
                target["x_m"] = round(_req_float(edit["x_m"], "x_m", min_val=-500.0, max_val=500.0), 4)
            if "y_m" in edit:
                target["y_m"] = round(_req_float(edit["y_m"], "y_m", min_val=-500.0, max_val=500.0), 4)
            if "story" in edit:
                target["story"] = _req_int(edit["story"], "story", min_val=1, max_val=stories)
            history.append({"op": "move_room", "room_id": rid})
        elif op == "remove_room":
            rid = _req_id(edit.get("room_id"), f"edits[{idx}].room_id")
            before_n = len(rooms)
            rooms[:] = [r for r in rooms if r["id"] != rid]
            if len(rooms) == before_n:
                raise ValueError(f"remove_room target {rid!r} not found")
            if not rooms:
                raise ValueError("Building must retain at least one room")
            history.append({"op": "remove_room", "room_id": rid})
        elif op == "change_structural_system":
            sys_new = edit.get("structural_system")
            if not isinstance(sys_new, str) or sys_new not in _STRUCTURAL_SYSTEMS:
                raise ValueError(f"Invalid structural_system {sys_new!r}. Valid: {sorted(_STRUCTURAL_SYSTEMS)}")
            state["structural_system"] = sys_new
            history.append({"op": "change_structural_system", "structural_system": sys_new})
        elif op == "update_envelope":
            if "wall_r_value" in edit:
                wr = _req_float(edit["wall_r_value"], "wall_r_value", min_val=4.0, max_val=80.0)
                state["wall_r_value"] = wr
                for r in rooms:
                    r["wall_r_value"] = wr
            if "roof_r_value" in edit:
                rr = _req_float(edit["roof_r_value"], "roof_r_value", min_val=8.0, max_val=120.0)
                state["roof_r_value"] = rr
                for r in rooms:
                    r["roof_r_value"] = rr
            if "window_u_value_si" in edit:
                state["window_u_value_si"] = _req_float(
                    edit["window_u_value_si"], "window_u_value_si", min_val=0.5, max_val=6.5
                )
            history.append({"op": "update_envelope"})
        else:
            raise ValueError(
                f"Unknown edit op {op!r}. Valid: add_room, resize_room, move_room, "
                "remove_room, change_structural_system, update_envelope"
            )
    return history


def _compute_system_embodied_carbon(
    system_key: str,
    gross_area_m2: float,
    footprint_area_m2: float,
    wall_opaque_m2: float,
    window_area_m2: float,
    roof_area_m2: float,
) -> dict[str, float]:
    spec = _STRUCTURAL_SYSTEM_SPECS[system_key]
    mat = EXTENDED_MATERIALS_DB[spec["primary_material"]]
    steel_co2 = EXTENDED_MATERIALS_DB["a992_structural_steel"]["embodied_co2_kg_per_kg"]
    conc_co2 = EXTENDED_MATERIALS_DB["concrete_4000psi"]["embodied_co2_kg_per_kg"]
    glass_co2 = EXTENDED_MATERIALS_DB["low_e_double_glazing"]["embodied_co2_kg_per_kg"]

    primary_mass_kg = spec["primary_mass_kg_m2"] * gross_area_m2
    deck_conc_kg = spec["deck_concrete_kg_m2"] * gross_area_m2
    conn_steel_kg = spec["connector_steel_kg_m2"] * gross_area_m2

    # Foundation concrete + rebar scaled by footprint and structural dead-load factor
    slab_thickness_m = 0.16 * spec["foundation_factor"]
    foundation_conc_kg = footprint_area_m2 * slab_thickness_m * 2400.0
    foundation_rebar_kg = footprint_area_m2 * 14.0 * spec["foundation_factor"]

    structural_co2_kg = (
        primary_mass_kg * mat["embodied_co2_kg_per_kg"]
        + deck_conc_kg * conc_co2
        + conn_steel_kg * steel_co2
        + foundation_conc_kg * conc_co2
        + foundation_rebar_kg * steel_co2
    )
    # Envelope: glazing (28 kg/m2 glass) + opaque wall cladding/insulation (22 kgCO2/m2) + roof (24 kgCO2/m2)
    envelope_co2_kg = (
        window_area_m2 * 28.0 * glass_co2
        + wall_opaque_m2 * 22.0
        + roof_area_m2 * 24.0
    )
    total_co2_kg = structural_co2_kg + envelope_co2_kg
    return {
        "structural_co2_kg": round(structural_co2_kg, 2),
        "envelope_co2_kg": round(envelope_co2_kg, 2),
        "total_co2_kg": round(total_co2_kg, 2),
        "co2_intensity_kg_m2": round(total_co2_kg / max(gross_area_m2, 1.0), 2),
        "primary_structural_mass_kg": round(primary_mass_kg + deck_conc_kg + conn_steel_kg, 2),
    }


def _compute_exterior_exposed_length(room: dict[str, Any], story_rooms: list[dict[str, Any]]) -> float:
    """Compute exposed exterior perimeter length (m) for a room on its story by subtracting shared walls."""
    x0, y0 = room["x_m"], room["y_m"]
    x1, y1 = x0 + room["width_m"], y0 + room["depth_m"]
    shared = 0.0
    tol = 0.05
    for other in story_rooms:
        if other["id"] == room["id"]:
            continue
        ox0, oy0 = other["x_m"], other["y_m"]
        ox1, oy1 = ox0 + other["width_m"], oy0 + other["depth_m"]
        # Vertical shared edge
        if abs(x1 - ox0) <= tol or abs(x0 - ox1) <= tol:
            overlap_y = max(0.0, min(y1, oy1) - max(y0, oy0))
            shared += overlap_y
        # Horizontal shared edge
        if abs(y1 - oy0) <= tol or abs(y0 - oy1) <= tol:
            overlap_x = max(0.0, min(x1, ox1) - max(x0, ox0))
            shared += overlap_x
    perim = 2.0 * (room["width_m"] + room["depth_m"])
    return max(0.0, perim - shared)


def _select_standard_panel_amps(required_amps: float) -> int:
    for size in (100, 150, 200, 400, 600, 800, 1200, 1600, 2000, 2500, 3000, 4000):
        if size >= required_amps:
            return size
    return int(math.ceil(required_amps / 500.0) * 500)


def _action_design_arch_bim_and_mep(params: dict[str, Any]) -> dict[str, Any]:
    base_proj = params.get("project")
    if base_proj is not None:
        if not isinstance(base_proj, dict) or "project_spec" not in base_proj:
            raise ValueError("project must be a previously returned architecture project dict containing project_spec")
        spec_in = copy.deepcopy(base_proj["project_spec"])
        history_prev = list(base_proj.get("edit_history", []))
    else:
        spec_in = {}
        history_prev = []

    project_name = _req_str(
        params.get("project_name", spec_in.get("project_name", "ExoCore_MixedUse_BIM_Studio")),
        "project_name",
        max_len=140,
    )
    stories = _req_int(params.get("stories", spec_in.get("stories", 2)), "stories", min_val=1, max_val=20)
    wall_r_value = _req_float(
        params.get("wall_r_value", spec_in.get("wall_r_value", 21.0)), "wall_r_value", min_val=4.0, max_val=80.0
    )
    roof_r_value = _req_float(
        params.get("roof_r_value", spec_in.get("roof_r_value", 38.0)), "roof_r_value", min_val=8.0, max_val=120.0
    )
    window_u_value_si = _req_float(
        params.get("window_u_value_si", spec_in.get("window_u_value_si", 1.70)),
        "window_u_value_si",
        min_val=0.50,
        max_val=6.50,
    )
    structural_system = params.get("structural_system", spec_in.get("structural_system", "steel_frame"))
    if not isinstance(structural_system, str) or structural_system not in _STRUCTURAL_SYSTEMS:
        raise ValueError(f"Unknown structural_system {structural_system!r}. Valid: {sorted(_STRUCTURAL_SYSTEMS)}")
    seismic_sdc = params.get("seismic_sdc", spec_in.get("seismic_sdc", "C"))
    if not isinstance(seismic_sdc, str) or seismic_sdc not in _SEISMIC_SDCS:
        raise ValueError(f"Unknown seismic_sdc {seismic_sdc!r}. Valid: {sorted(_SEISMIC_SDCS)}")
    climate_zone = _req_int(
        params.get("climate_zone", spec_in.get("climate_zone", 4)), "climate_zone", min_val=1, max_val=8
    )
    region = params.get("region", spec_in.get("region", "us_national"))
    if not isinstance(region, str) or region not in _REGIONAL_COST_MULTIPLIERS:
        raise ValueError(f"Unknown region {region!r}. Valid: {sorted(_REGIONAL_COST_MULTIPLIERS)}")
    sprinklered = _req_bool(params.get("sprinklered", spec_in.get("sprinklered", True)), "sprinklered")

    raw_rooms = params.get("rooms", spec_in.get("rooms"))
    if raw_rooms is None:
        raw_rooms = _default_arch_rooms()
    if not isinstance(raw_rooms, list) or not raw_rooms:
        raise ValueError("rooms must be a non-empty list of room objects")
    if len(raw_rooms) > _MAX_ROOMS:
        raise ValueError(f"rooms count exceeds maximum {_MAX_ROOMS}")

    norm_rooms: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in raw_rooms:
        nr = _normalize_room(r, stories, wall_r_value, roof_r_value)
        if nr["id"] in seen_ids:
            raise ValueError(f"Duplicate room id {nr['id']!r}")
        seen_ids.add(nr["id"])
        norm_rooms.append(nr)

    state: dict[str, Any] = {
        "project_name": project_name,
        "stories": stories,
        "wall_r_value": wall_r_value,
        "roof_r_value": roof_r_value,
        "window_u_value_si": window_u_value_si,
        "structural_system": structural_system,
        "seismic_sdc": seismic_sdc,
        "climate_zone": climate_zone,
        "region": region,
        "sprinklered": sprinklered,
        "rooms": norm_rooms,
        "edit_history": history_prev,
    }

    edits = params.get("edits")
    if edits is not None:
        if not isinstance(edits, list):
            raise ValueError("edits must be a list of edit objects")
        history_out = _apply_arch_edits(state, edits)
    else:
        history_out = history_prev

    # Re-read possibly edited state values
    rooms_base = state["rooms"]
    structural_system = state["structural_system"]
    wall_r_value = state["wall_r_value"]
    roof_r_value = state["roof_r_value"]
    window_u_value_si = state["window_u_value_si"]

    # If multi-story building only defines story 1 rooms, replicate typical floorplate across stories 2..N
    explicit_stories = {r["story"] for r in rooms_base}
    expanded_rooms: list[dict[str, Any]] = []
    if stories > 1 and explicit_stories == {1}:
        for s in range(1, stories + 1):
            for r in rooms_base:
                rc = dict(r)
                rc["story"] = s
                rc["instance_id"] = r["id"] if s == 1 else f"{r['id']}_s{s}"
                expanded_rooms.append(rc)
    else:
        for r in rooms_base:
            rc = dict(r)
            rc["instance_id"] = r["id"]
            expanded_rooms.append(rc)

    # Group by story and check pairwise room overlaps on each story
    rooms_by_story: dict[int, list[dict[str, Any]]] = {s: [] for s in range(1, stories + 1)}
    for r in expanded_rooms:
        rooms_by_story[r["story"]].append(r)

    overlaps: list[dict[str, Any]] = []
    for s, srooms in rooms_by_story.items():
        for i in range(len(srooms)):
            for j in range(i + 1, len(srooms)):
                a, b = srooms[i], srooms[j]
                ox = min(a["x_m"] + a["width_m"], b["x_m"] + b["width_m"]) - max(a["x_m"], b["x_m"])
                oy = min(a["y_m"] + a["depth_m"], b["y_m"] + b["depth_m"]) - max(a["y_m"], b["y_m"])
                if ox > 0.01 and oy > 0.01:
                    overlaps.append({
                        "story": s,
                        "room_a": a["instance_id"],
                        "room_b": b["instance_id"],
                        "overlap_area_m2": round(ox * oy, 3),
                    })

    cz = _CLIMATE_ZONES[climate_zone]
    dt_heat_k = float(cz["dt_heat_k"])
    dt_cool_k = float(cz["dt_cool_k"])
    solar_w_m2 = float(cz["solar_w_m2"])
    shgc = 0.36  # Low-E double-pane architectural SHGC

    # Geometry, envelope, daylight, occupancy, HVAC CFM per room
    gross_area_m2 = 0.0
    total_volume_m3 = 0.0
    total_ext_wall_gross_m2 = 0.0
    total_window_m2 = 0.0
    total_opaque_wall_m2 = 0.0
    total_ua_w_k = 0.0
    total_internal_gains_w = 0.0
    total_solar_gains_w = 0.0
    total_vent_cfm = 0.0
    total_supply_cfm = 0.0
    total_wsfu = 0.0
    total_lighting_va = 0.0
    total_plug_va = 0.0
    max_span_m = 0.0
    weighted_live_load_kpa_num = 0.0

    story_heights: dict[int, float] = {}
    story_areas: dict[int, float] = {}
    story_occupants: dict[int, int] = {}
    story_max_travel_m: dict[int, float] = {}
    room_reports: list[dict[str, Any]] = []
    ada_violations: list[dict[str, Any]] = []

    for s in range(1, stories + 1):
        srooms = rooms_by_story[s]
        if not srooms:
            story_heights[s] = 3.2
            story_areas[s] = 0.0
            story_occupants[s] = 0
            story_max_travel_m[s] = 0.0
            continue
        story_heights[s] = max(r["height_m"] for r in srooms)
        min_x = min(r["x_m"] for r in srooms)
        max_x = max(r["x_m"] + r["width_m"] for r in srooms)
        min_y = min(r["y_m"] for r in srooms)
        max_y = max(r["y_m"] + r["depth_m"] for r in srooms)
        # Assume two perimeter exits at opposite X ends of the floorplate
        exit_pts = [(min_x, 0.5 * (min_y + max_y)), (max_x, 0.5 * (min_y + max_y))]

        s_area = 0.0
        s_occ = 0
        s_max_travel = 0.0
        for r in srooms:
            area = r["width_m"] * r["depth_m"]
            area_sqft = area * _SQM_TO_SQFT
            vol = area * r["height_m"]
            s_area += area
            gross_area_m2 += area
            total_volume_m3 += vol
            max_span_m = max(max_span_m, min(r["width_m"], r["depth_m"]) if r["occupancy"] == "corridor" else max(r["width_m"], r["depth_m"]))

            occ_spec = _OCCUPANCY_TYPES[r["occupancy"]]
            weighted_live_load_kpa_num += occ_spec["live_load_kpa"] * area
            occ_count = max(1, int(math.ceil(area / occ_spec["area_per_person_m2"])))
            s_occ += occ_count

            # Exterior exposed wall & window area
            ext_len = _compute_exterior_exposed_length(r, srooms)
            ext_wall_gross = ext_len * r["height_m"]
            win_area = ext_wall_gross * r["window_wall_ratio"]
            opaque_wall = ext_wall_gross - win_area
            total_ext_wall_gross_m2 += ext_wall_gross
            total_window_m2 += win_area
            total_opaque_wall_m2 += opaque_wall

            u_wall = 1.0 / (r["wall_r_value"] * _R_IP_TO_SI)
            u_roof = 1.0 / (r["roof_r_value"] * _R_IP_TO_SI)
            room_roof_area = area if s == stories else 0.0
            room_slab_ua = (area * 0.45) if s == 1 else 0.0
            room_ua = opaque_wall * u_wall + win_area * window_u_value_si + room_roof_area * u_roof + room_slab_ua
            total_ua_w_k += room_ua

            # Internal + solar heat gains
            lit_w = area * occ_spec["lighting_w_m2"]
            plug_w = area * occ_spec["plug_w_m2"]
            people_sens_w = occ_count * 75.0
            solar_w = win_area * shgc * solar_w_m2 * 0.65  # diversity factor across orientations
            room_internal_w = lit_w + plug_w + people_sens_w
            total_internal_gains_w += room_internal_w
            total_solar_gains_w += solar_w
            total_lighting_va += lit_w * 1.10
            total_plug_va += plug_w * 1.15

            # BRE split-flux daylight factor (%)
            room_surf_area = 2.0 * (area + (r["width_m"] + r["depth_m"]) * r["height_m"])
            avg_reflectance = 0.50
            sky_angle_deg = 65.0
            vis_trans = 0.68
            df_pct = (
                (0.85 * vis_trans * win_area * sky_angle_deg) / max(room_surf_area * (1.0 - avg_reflectance**2), 1e-6)
            )
            df_pct = min(df_pct, 18.0)

            # Room HVAC cooling & supply CFM (ASHRAE 62.1 + sensible cooling)
            room_cool_sens_w = room_ua * dt_cool_k + solar_w + room_internal_w
            room_cool_btuh = room_cool_sens_w * 3.4121416
            cfm_cooling = room_cool_btuh / (1.08 * 20.0)
            cfm_vent = occ_count * occ_spec["vent_cfm_per_person"] + area_sqft * occ_spec["vent_cfm_per_sqft"]
            room_cfm = max(cfm_cooling, cfm_vent, 25.0)
            total_vent_cfm += cfm_vent
            total_supply_cfm += room_cfm

            # Plumbing fixture units
            total_wsfu += (area / 100.0) * occ_spec["wsfu_per_100m2"]

            # Egress travel distance (farthest corner of room to nearest exit via orthogonal Manhattan path)
            corners = [
                (r["x_m"], r["y_m"]),
                (r["x_m"] + r["width_m"], r["y_m"]),
                (r["x_m"], r["y_m"] + r["depth_m"]),
                (r["x_m"] + r["width_m"], r["y_m"] + r["depth_m"]),
            ]
            room_max_travel = max(
                min(abs(cx - ex) + abs(cy - ey) for ex, ey in exit_pts)
                for cx, cy in corners
            )
            s_max_travel = max(s_max_travel, room_max_travel)

            # ADA door clearance (>= 36 in = 0.914 m) & 60 in (1.524 m) wheelchair turning circle
            door_ok = r["door_width_m"] >= 0.914
            corridor_ok = (r["occupancy"] != "corridor") or (min(r["width_m"], r["depth_m"]) >= 1.118)
            turning_ok = min(r["width_m"], r["depth_m"]) >= 1.524
            if not door_ok:
                ada_violations.append({
                    "room_id": r["instance_id"],
                    "issue": f"Door width {r['door_width_m']:.3f} m < ADA minimum 0.914 m (36 in)",
                })
            if not corridor_ok:
                ada_violations.append({
                    "room_id": r["instance_id"],
                    "issue": f"Corridor clear width {min(r['width_m'], r['depth_m']):.3f} m < IBC minimum 1.118 m (44 in)",
                })
            if not turning_ok:
                ada_violations.append({
                    "room_id": r["instance_id"],
                    "issue": f"Minimum room width {min(r['width_m'], r['depth_m']):.3f} m < ADA 1.524 m (60 in) turning circle",
                })

            room_reports.append({
                "id": r["instance_id"],
                "base_id": r["id"],
                "name": r["name"],
                "story": s,
                "x_m": r["x_m"],
                "y_m": r["y_m"],
                "width_m": r["width_m"],
                "depth_m": r["depth_m"],
                "height_m": r["height_m"],
                "area_m2": round(area, 2),
                "area_sqft": round(area_sqft, 1),
                "occupancy": r["occupancy"],
                "occupant_load": occ_count,
                "window_wall_ratio": r["window_wall_ratio"],
                "window_area_m2": round(win_area, 2),
                "daylight_factor_pct": round(df_pct, 2),
                "daylight_grade": "excellent" if df_pct >= 3.0 else ("adequate" if df_pct >= 1.5 else "low"),
                "supply_cfm": round(room_cfm, 1),
                "ventilation_cfm": round(cfm_vent, 1),
                "door_width_m": r["door_width_m"],
                "max_egress_travel_m": round(room_max_travel, 2),
                "ada_compliant": door_ok and corridor_ok and turning_ok,
            })

        story_areas[s] = s_area
        story_occupants[s] = s_occ
        story_max_travel_m[s] = s_max_travel

    footprint_area_m2 = max(story_areas.get(1, 0.0), max(story_areas.values()))
    roof_area_m2 = max(story_areas.get(stories, 0.0), footprint_area_m2)
    net_area_m2 = gross_area_m2 * 0.92
    total_building_height_m = sum(story_heights.values())
    total_occupants = sum(story_occupants.values())

    # Thermal & ASHRAE-style heating/cooling peak loads + annual EUI
    infiltration_ach = 0.35
    infiltration_ua_w_k = (infiltration_ach * total_volume_m3 / 3600.0) * 1.2 * 1005.0
    vent_m3_s = total_vent_cfm * 0.00047194745
    vent_ua_w_k = vent_m3_s * 1.2 * 1005.0 * 0.45  # 55% ERV heat recovery

    peak_heating_w = (total_ua_w_k + infiltration_ua_w_k + vent_ua_w_k) * dt_heat_k
    peak_heating_kw = peak_heating_w / 1000.0
    latent_cooling_w = (total_occupants * 55.0) + (vent_m3_s * 1.2 * 2500.0 * 0.004 * 1000.0)
    peak_cooling_w = (
        (total_ua_w_k + infiltration_ua_w_k + vent_ua_w_k) * dt_cool_k
        + total_solar_gains_w
        + total_internal_gains_w
        + latent_cooling_w
    )
    peak_cooling_kw = peak_cooling_w / 1000.0
    peak_cooling_tons = peak_cooling_kw * _KW_TO_RT

    # Annual EUI (kWh/m2/yr): heating (COP 2.8 heat pump), cooling (COP 3.4), lighting + plug (~2,800 hr/yr)
    hdd_c = float(cz["hdd65"]) * (5.0 / 9.0)
    cdd_c = float(cz["cdd65"]) * (5.0 / 9.0)
    annual_heat_kwh = ((total_ua_w_k + infiltration_ua_w_k + vent_ua_w_k) * hdd_c * 24.0 / 1000.0) / 2.8
    annual_cool_kwh = (
        ((total_ua_w_k + infiltration_ua_w_k + vent_ua_w_k) * cdd_c * 24.0 / 1000.0)
        + (total_solar_gains_w + total_internal_gains_w) * 1400.0 / 1000.0
    ) / 3.4
    annual_equip_lit_kwh = (total_internal_gains_w * 0.72) * 2600.0 / 1000.0
    total_annual_kwh = annual_heat_kwh + annual_cool_kwh + annual_equip_lit_kwh
    eui_kwh_m2_yr = total_annual_kwh / max(gross_area_m2, 1.0)

    # IBC Egress compliance
    travel_limit_m = 76.2 if sprinklered else 61.0  # 250 ft sprinklered / 200 ft unsprinklered
    egress_by_story: list[dict[str, Any]] = []
    all_egress_ok = True
    for s in range(1, stories + 1):
        occ_s = story_occupants[s]
        req_exits = 1 if occ_s <= 49 and story_max_travel_m[s] <= 23.0 else (2 if occ_s <= 500 else (3 if occ_s <= 1000 else 4))
        provided_exits = max(2, req_exits) if story_areas[s] > 0 else 0
        travel_ok = story_max_travel_m[s] <= travel_limit_m
        if not travel_ok:
            all_egress_ok = False
        egress_by_story.append({
            "story": s,
            "occupant_load": occ_s,
            "required_exits": req_exits,
            "provided_exits": provided_exits,
            "max_travel_distance_m": round(story_max_travel_m[s], 2),
            "ibc_travel_limit_m": travel_limit_m,
            "travel_pass": travel_ok,
        })

    # ASCE-7 Equivalent Lateral Force (ELF) Seismic & Gravity Beam/Column Sizing
    sys_spec = _STRUCTURAL_SYSTEM_SPECS[structural_system]
    mat_struct = EXTENDED_MATERIALS_DB[sys_spec["primary_material"]]
    sdc_p = _SEISMIC_SDC_PARAMS[seismic_sdc]
    ie = sdc_p["importance_ie"]
    r_val = sys_spec["r_factor"]
    ta_sec = sys_spec["ct_period"] * (total_building_height_m ** sys_spec["x_period"])
    cs_raw = sdc_p["sds"] / (r_val / ie)
    cs_max = sdc_p["sd1"] / max(ta_sec * (r_val / ie), 1e-6)
    cs_min = max(0.044 * sdc_p["sds"] * ie, 0.01)
    cs = max(min(cs_raw, cs_max), cs_min)

    dead_load_kpa = sys_spec["dead_load_kpa"]
    avg_live_load_kpa = weighted_live_load_kpa_num / max(gross_area_m2, 1.0)
    seismic_weight_kn = dead_load_kpa * gross_area_m2  # kPa * m2 = kN
    seismic_base_shear_kn = cs * seismic_weight_kn
    # Vertical force distribution per ASCE-7 Section 12.8.3
    k_exp = 1.0 if ta_sec <= 0.5 else (2.0 if ta_sec >= 2.5 else 1.0 + 0.5 * (ta_sec - 0.5))
    cum_h = 0.0
    story_whk: list[tuple[int, float, float]] = []
    for s in range(1, stories + 1):
        cum_h += story_heights[s]
        wx = dead_load_kpa * story_areas[s]
        story_whk.append((s, wx, wx * (cum_h ** k_exp)))
    sum_whk = sum(x[2] for x in story_whk)
    story_shears: list[dict[str, Any]] = []
    for s, wx, whk in story_whk:
        fx = seismic_base_shear_kn * (whk / max(sum_whk, 1e-9))
        story_shears.append({"story": s, "weight_kn": round(wx, 2), "lateral_force_kn": round(fx, 2)})

    # Gravity beam sizing (governing span L, tributary width b_trib = 4.5 m)
    span_m = max(min(max_span_m, 16.0), 3.0)
    trib_width_m = 4.5
    w_dead_kn_m = dead_load_kpa * trib_width_m
    w_live_kn_m = avg_live_load_kpa * trib_width_m
    w_u_kn_m = 1.2 * w_dead_kn_m + 1.6 * w_live_kn_m  # ASCE-7 LRFD
    moment_u_knm = w_u_kn_m * (span_m**2) / 8.0
    shear_u_kn = w_u_kn_m * span_m / 2.0

    # Auto-size rectangular equivalent / wide-flange section satisfying both strength (FoS >= 1.5) & L/360 deflection
    e_mpa = mat_struct["youngs_modulus_gpa"] * 1000.0
    fy_mpa = mat_struct["yield_or_fracture_mpa"]
    phi_b = sys_spec["phi_bending"]
    # Required section modulus S_req (m^3) with target reserve factor 1.55
    s_req_m3 = (moment_u_knm * 1e3) / max(phi_b * fy_mpa * 1e6, 1.0) * 1.55
    # Required moment of inertia I_req (m^4) for live load deflection <= L/360
    # delta = 5 * w_L * L^4 / (384 * E * I) <= L / 360 => I >= 5 * 360 * w_L * L^3 / (384 * E)
    i_req_m4 = (5.0 * 360.0 * (w_live_kn_m * 1e3) * (span_m**3)) / (384.0 * e_mpa * 1e6) * 1.15
    beam_depth_m = max(span_m / sys_spec["beam_depth_ratio"], 0.25)
    # Match I and S cleanly (use larger governing section)
    i_from_s = s_req_m3 * (0.5 * beam_depth_m)
    i_prov_m4 = max(i_req_m4, i_from_s)
    s_prov_m3 = max(s_req_m3, i_prov_m4 / (0.5 * beam_depth_m))
    phi_mn_knm = phi_b * fy_mpa * 1e6 * s_prov_m3 / 1e3
    beam_strength_fos = (fy_mpa * 1e6 * s_prov_m3 / 1e3) / max(moment_u_knm, 1e-6)
    deflection_live_mm = (5.0 * (w_live_kn_m * 1e3) * (span_m**4)) / (384.0 * e_mpa * 1e6 * i_prov_m4) * 1000.0
    deflection_limit_mm = (span_m * 1000.0) / 360.0
    deflection_pass = deflection_live_mm <= deflection_limit_mm

    # Column axial demand (tributary bay 4.5m x span_m across all stories)
    col_axial_u_kn = (1.2 * dead_load_kpa + 1.6 * avg_live_load_kpa) * (trib_width_m * span_m * 0.5) * stories

    # MEP Sizing: HVAC main trunk duct (<= 4.5 m/s), Electrical 240V NEC, Plumbing
    total_supply_m3_s = total_supply_cfm * 0.00047194745
    target_vel_m_s = 4.2  # safely below 4.5 m/s limit
    req_duct_area_m2 = total_supply_m3_s / target_vel_m_s
    # Aspect ratio 1.6:1 rectangular duct rounded up to nearest 50 mm
    duct_h_mm = max(200, int(math.ceil(math.sqrt(req_duct_area_m2 / 1.6) * 1000.0 / 50.0) * 50))
    duct_w_mm = max(300, int(math.ceil((req_duct_area_m2 / (duct_h_mm / 1000.0)) * 1000.0 / 50.0) * 50))
    actual_duct_area_m2 = (duct_w_mm / 1000.0) * (duct_h_mm / 1000.0)
    duct_velocity_m_s = total_supply_m3_s / max(actual_duct_area_m2, 1e-6)

    # Electrical 240V NEC demand-factor calculation
    hvac_va = max(peak_cooling_kw / 3.2, peak_heating_kw / 2.6) * 1000.0 * 1.25
    plug_demand_va = min(total_plug_va, 10000.0) + max(0.0, total_plug_va - 10000.0) * 0.50
    total_demand_va = total_lighting_va + plug_demand_va + hvac_va
    demand_amps_240v = total_demand_va / 240.0
    service_panel_amps = _select_standard_panel_amps(demand_amps_240v * 1.25)

    # Plumbing sizing
    total_wsfu_r = max(4.0, round(total_wsfu, 1))
    total_dfu_r = round(total_wsfu_r * 1.35, 1)
    peak_gpm = 1.6 * (total_wsfu_r ** 0.58)
    main_pipe_mm = 25 if peak_gpm <= 20 else (32 if peak_gpm <= 40 else (40 if peak_gpm <= 70 else (50 if peak_gpm <= 120 else 65)))

    # Embodied Carbon (selected system + 4-system comparison)
    carbon_comparison: dict[str, dict[str, float]] = {}
    for sys_k in ("clt_mass_timber", "wood_frame", "steel_frame", "rc_concrete"):
        carbon_comparison[sys_k] = _compute_system_embodied_carbon(
            sys_k, gross_area_m2, footprint_area_m2, total_opaque_wall_m2, total_window_m2, roof_area_m2
        )
    selected_carbon = carbon_comparison[structural_system]

    # CSI MasterFormat Priced Construction BOM (all 9 divisions)
    reg_mult = _REGIONAL_COST_MULTIPLIERS[region]
    gross_sqft = gross_area_m2 * _SQM_TO_SQFT
    wall_opaque_sqft = total_opaque_wall_m2 * _SQM_TO_SQFT
    window_sqft = total_window_m2 * _SQM_TO_SQFT
    roof_sqft = roof_area_m2 * _SQM_TO_SQFT

    # Quantities by CSI division grounded in structural & architectural takeoff
    conc_vol_m3 = (footprint_area_m2 * 0.16 * sys_spec["foundation_factor"]) + (
        (sys_spec["primary_mass_kg_m2"] * gross_area_m2 / 2400.0) if structural_system == "rc_concrete" else
        (sys_spec["deck_concrete_kg_m2"] * gross_area_m2 / 2400.0)
    )
    conc_yd3 = conc_vol_m3 * 1.30795

    steel_kg = (
        (sys_spec["primary_mass_kg_m2"] * gross_area_m2 if structural_system == "steel_frame" else 0.0)
        + sys_spec["connector_steel_kg_m2"] * gross_area_m2
        + footprint_area_m2 * 14.0 * sys_spec["foundation_factor"]
    )
    steel_lb = steel_kg * 2.20462

    wood_bf = (
        (sys_spec["primary_mass_kg_m2"] * gross_area_m2 / 1.35)
        if structural_system in ("wood_frame", "clt_mass_timber")
        else (gross_sqft * 0.65)  # rough blocking/millwork
    )

    r_factor_cost = 1.0 + max(0.0, (wall_r_value - 21.0) * 0.015 + (roof_r_value - 38.0) * 0.008)
    glaze_u_factor = 1.0 + max(0.0, (1.70 - window_u_value_si) * 0.25)

    csi_quantities: list[tuple[str, float, float]] = [
        ("03", conc_yd3, 1.0),
        ("05", steel_lb, 1.0),
        ("06", wood_bf, 1.15 if structural_system == "clt_mass_timber" else 1.0),
        ("07", wall_opaque_sqft + roof_sqft, r_factor_cost),
        ("08", max(window_sqft, gross_sqft * 0.05), glaze_u_factor),
        ("09", gross_sqft, 1.0),
        ("22", gross_sqft, 1.0 + (0.20 if any(r["occupancy"] == "lab" for r in expanded_rooms) else 0.0)),
        ("23", max(peak_cooling_tons, 1.5), 1.0),
        ("26", gross_sqft, 1.0 + (0.15 if service_panel_amps >= 400 else 0.0)),
    ]

    bom_items: list[dict[str, Any]] = []
    bom_total_usd = 0.0
    csv_rows: list[list[Any]] = []
    for div_code, qty, spec_mult in csi_quantities:
        cat = CSI_CONSTRUCTION_CATALOG[div_code]
        unit_usd = round(cat["installed_usd_per_unit"] * reg_mult * spec_mult, 2)
        ext_usd = round(qty * unit_usd, 2)
        bom_total_usd += ext_usd
        primary_sup = cat["suppliers"][0]
        sup_url = _make_supplier_url(primary_sup, cat["query"])
        bom_items.append({
            "csi_division": div_code,
            "title": cat["title"],
            "quantity": round(qty, 2),
            "unit": cat["unit"],
            "unit_usd": unit_usd,
            "extended_usd": ext_usd,
            "price_band_usd": [round(cat["price_band_usd"][0] * reg_mult, 2), round(cat["price_band_usd"][1] * reg_mult, 2)],
            "primary_supplier": primary_sup,
            "supplier_channels": list(cat["suppliers"]),
            "supplier_reference_url": sup_url,
            "pricing_mode": "offline_reference_catalog",
        })
        csv_rows.append([
            div_code, cat["title"], round(qty, 2), cat["unit"], f"{unit_usd:.2f}", f"{ext_usd:.2f}", primary_sup, sup_url
        ])

    bom_total_usd = round(bom_total_usd, 2)
    cost_per_sqft = round(bom_total_usd / max(gross_sqft, 1.0), 2)
    cost_per_sqm = round(bom_total_usd / max(gross_area_m2, 1.0), 2)
    bom_headers = ["CSI_Div", "Scope", "Qty", "Unit", "Unit_USD", "Extended_USD", "Supplier", "Reference_URL"]

    avg_df = float(np.mean([r["daylight_factor_pct"] for r in room_reports])) if room_reports else 0.0

    return {
        "project_name": project_name,
        "project_spec": {
            "project_name": project_name,
            "stories": stories,
            "wall_r_value": wall_r_value,
            "roof_r_value": roof_r_value,
            "window_u_value_si": window_u_value_si,
            "structural_system": structural_system,
            "seismic_sdc": seismic_sdc,
            "climate_zone": climate_zone,
            "region": region,
            "sprinklered": sprinklered,
            "rooms": rooms_base,
        },
        "edit_history": history_out,
        "geometry_summary": {
            "stories": stories,
            "room_instances_count": len(expanded_rooms),
            "total_building_height_m": round(total_building_height_m, 2),
            "footprint_area_m2": round(footprint_area_m2, 2),
            "gross_floor_area_m2": round(gross_area_m2, 2),
            "gross_floor_area_sqft": round(gross_sqft, 1),
            "net_floor_area_m2": round(net_area_m2, 2),
            "net_floor_area_sqft": round(net_area_m2 * _SQM_TO_SQFT, 1),
            "total_volume_m3": round(total_volume_m3, 2),
            "exterior_wall_gross_m2": round(total_ext_wall_gross_m2, 2),
            "opaque_wall_area_m2": round(total_opaque_wall_m2, 2),
            "window_area_m2": round(total_window_m2, 2),
            "roof_area_m2": round(roof_area_m2, 2),
            "room_overlaps": overlaps,
            "overlap_free": len(overlaps) == 0,
        },
        "thermal_and_energy": {
            "climate_zone": climate_zone,
            "climate_label": str(cz["label"]),
            "envelope_ua_w_k": round(total_ua_w_k, 2),
            "peak_heating_kw": round(peak_heating_kw, 2),
            "peak_heating_btuh": round(peak_heating_w * 3.4121416, 1),
            "peak_cooling_kw": round(peak_cooling_kw, 2),
            "peak_cooling_tons": round(peak_cooling_tons, 2),
            "annual_energy_kwh": round(total_annual_kwh, 1),
            "eui_kwh_m2_yr": round(eui_kwh_m2_yr, 2),
            "average_daylight_factor_pct": round(avg_df, 2),
        },
        "code_compliance_ibc_ada": {
            "total_occupants": total_occupants,
            "sprinklered": sprinklered,
            "ibc_travel_limit_m": travel_limit_m,
            "egress_by_story": egress_by_story,
            "ibc_egress_pass": all_egress_ok,
            "ada_violations": ada_violations,
            "ada_compliant": len(ada_violations) == 0,
            "overall_code_pass": all_egress_ok and len(ada_violations) == 0,
        },
        "structural_and_seismic": {
            "structural_system": structural_system,
            "system_display_name": sys_spec["display_name"],
            "seismic_sdc": seismic_sdc,
            "sds_g": sdc_p["sds"],
            "fundamental_period_s": round(ta_sec, 4),
            "response_modification_r": r_val,
            "seismic_cs": round(cs, 5),
            "seismic_weight_kn": round(seismic_weight_kn, 2),
            "seismic_weight_kg": round(seismic_weight_kn * 1000.0 / _GRAVITY_M_S2, 1),
            "seismic_base_shear_kn": round(seismic_base_shear_kn, 2),
            "story_lateral_forces": story_shears,
            "governing_span_m": round(span_m, 2),
            "factored_load_wu_kn_m": round(w_u_kn_m, 2),
            "beam_moment_mu_knm": round(moment_u_knm, 2),
            "beam_shear_vu_kn": round(shear_u_kn, 2),
            "beam_capacity_phi_mn_knm": round(phi_mn_knm, 2),
            "beam_strength_fos": round(beam_strength_fos, 3),
            "beam_depth_m": round(beam_depth_m, 3),
            "beam_inertia_cm4": round(i_prov_m4 * 1e8, 1),
            "live_deflection_mm": round(deflection_live_mm, 3),
            "deflection_limit_l360_mm": round(deflection_limit_mm, 3),
            "deflection_l360_pass": deflection_pass,
            "column_axial_demand_kn": round(col_axial_u_kn, 2),
        },
        "mep_sizing": {
            "hvac_total_supply_cfm": round(total_supply_cfm, 1),
            "hvac_ventilation_cfm": round(total_vent_cfm, 1),
            "hvac_cooling_tons": round(peak_cooling_tons, 2),
            "trunk_duct_width_mm": duct_w_mm,
            "trunk_duct_height_mm": duct_h_mm,
            "trunk_duct_velocity_m_s": round(duct_velocity_m_s, 3),
            "trunk_duct_velocity_pass": duct_velocity_m_s <= 4.5,
            "electrical_demand_kva": round(total_demand_va / 1000.0, 2),
            "electrical_demand_amps_240v": round(demand_amps_240v, 1),
            "recommended_service_amps_240v": service_panel_amps,
            "plumbing_wsfu": total_wsfu_r,
            "plumbing_dfu": total_dfu_r,
            "plumbing_peak_gpm": round(peak_gpm, 1),
            "plumbing_main_pipe_mm": main_pipe_mm,
        },
        "embodied_carbon": {
            "selected_system": structural_system,
            **selected_carbon,
            "system_comparison_kgco2e": {k: v["total_co2_kg"] for k, v in carbon_comparison.items()},
            "system_comparison_detail": carbon_comparison,
        },
        "rooms": room_reports,
        "csi_bom": {
            "pricing_mode": "offline_reference_catalog",
            "external_network_calls_made": 0,
            "region": region,
            "regional_multiplier": reg_mult,
            "line_items": bom_items,
            "total_usd": bom_total_usd,
            "cost_per_sqft": cost_per_sqft,
            "cost_per_sqm": cost_per_sqm,
            "bom_csv": _format_csv(bom_headers, csv_rows),
            "bom_markdown": _format_markdown_table(bom_headers[:-1], [r[:-1] for r in csv_rows]),
        },
    }


# ---------------------------------------------------------------------------
# 5. Action 2: Ashby Performance-Index Materials Selection & Pareto SVG
# ---------------------------------------------------------------------------

_ASHBY_INDICES: dict[str, dict[str, Any]] = {
    "stiff_light_tie": {
        "formula": "E / rho",
        "units": "GPa / (Mg/m^3)",
        "default_x": "density_kg_m3",
        "default_y": "youngs_modulus_gpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 1.0,
    },
    "stiff_light_beam": {
        "formula": "E^(1/2) / rho",
        "units": "GPa^(1/2) / (Mg/m^3)",
        "default_x": "density_kg_m3",
        "default_y": "youngs_modulus_gpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 2.0,
    },
    "stiff_light_plate": {
        "formula": "E^(1/3) / rho",
        "units": "GPa^(1/3) / (Mg/m^3)",
        "default_x": "density_kg_m3",
        "default_y": "youngs_modulus_gpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 3.0,
    },
    "strong_light_beam": {
        "formula": "sigma_y^(2/3) / rho",
        "units": "MPa^(2/3) / (Mg/m^3)",
        "default_x": "density_kg_m3",
        "default_y": "yield_or_fracture_mpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 1.5,
    },
    "stiff_cheap_beam": {
        "formula": "E^(1/2) / (C_m * rho)",
        "units": "GPa^(1/2) / (USD/m^3 * 1e-3)",
        "default_x": "cost_usd_per_kg",
        "default_y": "youngs_modulus_gpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 2.0,
    },
    "thermal_shock": {
        "formula": "sigma_y * k / (E * alpha)",
        "units": "W/m",
        "default_x": "cte_um_mk",
        "default_y": "thermal_conductivity_w_mk",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 1.0,
    },
    "fracture_safe_light": {
        "formula": "K_Ic / rho",
        "units": "MPa*sqrt(m) / (Mg/m^3)",
        "default_x": "density_kg_m3",
        "default_y": "fracture_toughness_mpa_sqrtm",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 1.0,
    },
    "low_carbon_stiff_beam": {
        "formula": "E^(1/2) / (CO2 * rho)",
        "units": "GPa^(1/2) / (kgCO2/m^3 * 1e-3)",
        "default_x": "embodied_co2_kg_per_kg",
        "default_y": "youngs_modulus_gpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 2.0,
    },
    "bio_implant_modulus_match": {
        "formula": "sigma_y^(1/2) / (1 + |E - 18 GPa| / 18 GPa)",
        "units": "MPa^(1/2) (cortical bone E=18 GPa match)",
        "default_x": "youngs_modulus_gpa",
        "default_y": "yield_or_fracture_mpa",
        "default_x_goal": "min",
        "default_y_goal": "max",
        "slope_log": 0.0,
    },
}

_METRIC_METADATA: dict[str, tuple[str, str]] = {
    "density_kg_m3": ("Density (kg/m3)", "min"),
    "youngs_modulus_gpa": ("Young's Modulus E (GPa)", "max"),
    "yield_or_fracture_mpa": ("Yield / Fracture Strength (MPa)", "max"),
    "fracture_toughness_mpa_sqrtm": ("Fracture Toughness K_Ic (MPa*m^0.5)", "max"),
    "thermal_conductivity_w_mk": ("Thermal Conductivity k (W/m*K)", "max"),
    "cte_um_mk": ("CTE (um/m*K)", "min"),
    "max_service_temp_c": ("Max Service Temp (C)", "max"),
    "cost_usd_per_kg": ("Material Cost (USD/kg)", "min"),
    "embodied_co2_kg_per_kg": ("Embodied CO2 (kgCO2e/kg)", "min"),
    "modulus_gap_gpa": ("|E - 18 GPa| Bone Mismatch (GPa)", "min"),
}

_CATEGORY_COLORS: dict[str, str] = {
    "metal": "#38BDF8",
    "polymer": "#22C55E",
    "composite": "#F59E0B",
    "ceramic": "#EC4899",
    "architectural": "#A78BFA",
    "custom": "#14B8A6",
}


def _eval_ashby_index(index_name: str, mat: dict[str, Any]) -> float:
    rho_mg = mat["density_kg_m3"] / 1000.0  # Mg/m^3
    e_gpa = mat["youngs_modulus_gpa"]
    sy = mat["yield_or_fracture_mpa"]
    kic = mat["fracture_toughness_mpa_sqrtm"]
    k_th = mat["thermal_conductivity_w_mk"]
    cte = mat["cte_um_mk"]
    cost = mat["cost_usd_per_kg"]
    co2 = mat["embodied_co2_kg_per_kg"]

    if index_name == "stiff_light_tie":
        return e_gpa / rho_mg
    if index_name == "stiff_light_beam":
        return math.sqrt(e_gpa) / rho_mg
    if index_name == "stiff_light_plate":
        return (e_gpa ** (1.0 / 3.0)) / rho_mg
    if index_name == "strong_light_beam":
        return (sy ** (2.0 / 3.0)) / rho_mg
    if index_name == "stiff_cheap_beam":
        return math.sqrt(e_gpa) / max(cost * rho_mg, 1e-9)
    if index_name == "thermal_shock":
        # sigma_y (MPa=1e6 Pa) * k (W/mK) / (E (GPa=1e9 Pa) * alpha (1e-6/K)) = 1e3 * sy * k / (E * alpha)
        return 1000.0 * sy * k_th / max(e_gpa * cte, 1e-9)
    if index_name == "fracture_safe_light":
        return kic / rho_mg
    if index_name == "low_carbon_stiff_beam":
        return math.sqrt(e_gpa) / max(co2 * rho_mg, 1e-9)
    if index_name == "bio_implant_modulus_match":
        gap_ratio = abs(e_gpa - _CORTICAL_BONE_MODULUS_GPA) / _CORTICAL_BONE_MODULUS_GPA
        return math.sqrt(sy) / (1.0 + gap_ratio)
    raise ValueError(f"Unsupported Ashby performance index {index_name!r}")


def _metric_val(mat: dict[str, Any], metric_key: str) -> float:
    if metric_key == "modulus_gap_gpa":
        return abs(float(mat["youngs_modulus_gpa"]) - _CORTICAL_BONE_MODULUS_GPA)
    return float(mat[metric_key])


def _compute_pareto_ids(
    items: list[dict[str, Any]],
    x_goal: str,
    y_goal: str,
) -> set[str]:
    pareto: set[str] = set()
    for a in items:
        ax, ay = a["x_value"], a["y_value"]
        dominated = False
        for b in items:
            if b["material_id"] == a["material_id"]:
                continue
            bx, by = b["x_value"], b["y_value"]
            bx_ge = (bx <= ax) if x_goal == "min" else (bx >= ax)
            by_ge = (by <= ay) if y_goal == "min" else (by >= ay)
            bx_gt = (bx < ax - 1e-12) if x_goal == "min" else (bx > ax + 1e-12)
            by_gt = (by < ay - 1e-12) if y_goal == "min" else (by > ay + 1e-12)
            if bx_ge and by_ge and (bx_gt or by_gt):
                dominated = True
                break
        if not dominated:
            pareto.add(a["material_id"])
    return pareto


def _render_ashby_svg(
    ranked: list[dict[str, Any]],
    index_name: str,
    x_metric: str,
    y_metric: str,
    x_goal: str,
    y_goal: str,
    title: str,
) -> str:
    w, h = 960, 600
    ml, mr, mt, mb = 88, 190, 64, 72
    pw, ph = w - ml - mr, h - mt - mb

    xs = [r["x_value"] for r in ranked]
    ys = [r["y_value"] for r in ranked]
    use_log_x = bool(xs) and min(xs) > 0.0 and (max(xs) / max(min(xs), 1e-12)) > 8.0
    use_log_y = bool(ys) and min(ys) > 0.0 and (max(ys) / max(min(ys), 1e-12)) > 8.0

    def _tx(v: float) -> float:
        return math.log10(max(v, 1e-9)) if use_log_x else v

    def _ty(v: float) -> float:
        return math.log10(max(v, 1e-9)) if use_log_y else v

    txs = [_tx(v) for v in xs] if xs else [0.0, 1.0]
    tys = [_ty(v) for v in ys] if ys else [0.0, 1.0]
    xmin, xmax = min(txs), max(txs)
    ymin, ymax = min(tys), max(tys)
    xpad = max(0.08 * (xmax - xmin), 0.15)
    ypad = max(0.10 * (ymax - ymin), 0.15)
    xmin -= xpad
    xmax += xpad
    ymin -= ypad
    ymax += ypad

    def _sx(v: float) -> float:
        return ml + ((_tx(v) - xmin) / max(xmax - xmin, 1e-9)) * pw

    def _sy(v: float) -> float:
        return mt + ph - ((_ty(v) - ymin) / max(ymax - ymin, 1e-9)) * ph

    def _fmt_tick(tval: float, is_log: bool) -> str:
        val = (10.0 ** tval) if is_log else tval
        if val >= 1000.0 or (0.0 < abs(val) < 0.05):
            return f"{val:.1e}"
        if abs(val) >= 10.0:
            return f"{val:.0f}"
        return f"{val:.2f}"

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{html.escape(title, quote=True)}">',
        '<rect x="0" y="0" width="960" height="600" fill="#0B1120" rx="10"/>',
        f'<text x="{ml}" y="30" fill="#E2E8F0" font-family="system-ui,sans-serif" font-size="17" font-weight="700">'
        f'{html.escape(title, quote=True)}</text>',
        f'<text x="{ml}" y="49" fill="#94A3B8" font-family="system-ui,sans-serif" font-size="11.5">'
        f'Index: {html.escape(index_name, quote=True)} ({html.escape(_ASHBY_INDICES[index_name]["formula"], quote=True)}) | '
        f'Pareto Goals: X={x_goal}, Y={y_goal} | Candidates: {len(ranked)}</text>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#111827" stroke="#334155" stroke-width="1"/>',
    ]

    # Gridlines & ticks
    for i in range(6):
        frac = i / 5.0
        gx = ml + frac * pw
        gy = mt + ph - frac * ph
        xv = xmin + frac * (xmax - xmin)
        yv = ymin + frac * (ymax - ymin)
        elems.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt + ph}" stroke="#1E293B" stroke-width="1"/>')
        elems.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml + pw}" y2="{gy:.1f}" stroke="#1E293B" stroke-width="1"/>')
        elems.append(
            f'<text x="{gx:.1f}" y="{mt + ph + 18}" fill="#94A3B8" font-family="system-ui,sans-serif" '
            f'font-size="10.5" text-anchor="middle">{html.escape(_fmt_tick(xv, use_log_x), quote=True)}</text>'
        )
        elems.append(
            f'<text x="{ml - 8}" y="{gy + 3.5:.1f}" fill="#94A3B8" font-family="system-ui,sans-serif" '
            f'font-size="10.5" text-anchor="end">{html.escape(_fmt_tick(yv, use_log_y), quote=True)}</text>'
        )

    # Axis labels
    x_lbl = _METRIC_METADATA.get(x_metric, (x_metric, "min"))[0]
    y_lbl = _METRIC_METADATA.get(y_metric, (y_metric, "max"))[0]
    elems.append(
        f'<text x="{ml + pw * 0.5:.1f}" y="{h - 18}" fill="#CBD5E1" font-family="system-ui,sans-serif" '
        f'font-size="12" font-weight="600" text-anchor="middle">{html.escape(x_lbl, quote=True)}'
        f'{" (log scale)" if use_log_x else ""}</text>'
    )
    elems.append(
        f'<text x="22" y="{mt + ph * 0.5:.1f}" fill="#CBD5E1" font-family="system-ui,sans-serif" '
        f'font-size="12" font-weight="600" text-anchor="middle" '
        f'transform="rotate(-90 22 {mt + ph * 0.5:.1f})">{html.escape(y_lbl, quote=True)}'
        f'{" (log scale)" if use_log_y else ""}</text>'
    )

    # Cortical bone reference line if modulus is on X-axis
    if x_metric == "youngs_modulus_gpa":
        bx = _sx(_CORTICAL_BONE_MODULUS_GPA)
        if ml <= bx <= ml + pw:
            elems.append(
                f'<line x1="{bx:.1f}" y1="{mt}" x2="{bx:.1f}" y2="{mt + ph}" '
                f'stroke="#FBBF24" stroke-width="1.4" stroke-dasharray="5,4"/>'
            )
            elems.append(
                f'<text x="{bx + 4:.1f}" y="{mt + 15}" fill="#FBBF24" font-family="system-ui,sans-serif" '
                f'font-size="10">Cortical Bone (18 GPa)</text>'
            )

    # Pareto frontier polyline
    pareto_pts = sorted([r for r in ranked if r["pareto_optimal"]], key=lambda item: _sx(item["x_value"]))
    if len(pareto_pts) >= 2:
        pts_str = " ".join(f"{_sx(p['x_value']):.1f},{_sy(p['y_value']):.1f}" for p in pareto_pts)
        elems.append(
            f'<polyline points="{pts_str}" fill="none" stroke="#FBBF24" stroke-width="2.0" '
            f'stroke-dasharray="6,4" opacity="0.9"/>'
        )

    # Compute screen coords & bubbles
    plotted: list[dict[str, Any]] = []
    for item in ranked:
        px = _sx(item["x_value"])
        py = _sy(item["y_value"])
        cat = item["category"]
        col = _CATEGORY_COLORS.get(cat, "#38BDF8")
        radius = 8.5 if item["pareto_optimal"] else 6.0
        if item["pareto_optimal"]:
            elems.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius + 3.5:.1f}" '
                f'fill="none" stroke="#FBBF24" stroke-width="1.8"/>'
            )
        elems.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius:.1f}" fill="{col}" '
            f'fill-opacity="0.86" stroke="#0F172A" stroke-width="1.2"/>'
        )
        plotted.append({"item": item, "px": px, "py": py, "r": radius})

    # Collision-free label placement for top ranked & Pareto candidates (up to 14 labels)
    to_label = [p for p in plotted if p["item"]["pareto_optimal"] or p["item"]["rank"] <= 8][:14]
    placed_boxes: list[tuple[float, float, float, float]] = []
    for p in to_label:
        lbl = p["item"]["material_id"]
        lw = len(lbl) * 6.0 + 6.0
        lh = 13.0
        candidates_pos = [
            (p["px"] + 11.0, p["py"] - 4.0),
            (p["px"] + 11.0, p["py"] + 12.0),
            (p["px"] - lw - 10.0, p["py"] - 4.0),
            (p["px"] + 11.0, p["py"] - 18.0),
            (p["px"] + 11.0, p["py"] + 26.0),
            (p["px"] - lw - 10.0, p["py"] + 12.0),
            (p["px"] - lw - 10.0, p["py"] - 18.0),
        ]
        chosen_x, chosen_y = candidates_pos[0]
        for cx, cy in candidates_pos:
            cx_c = min(max(cx, ml + 4.0), ml + pw - lw - 4.0)
            cy_c = min(max(cy, mt + lh + 2.0), mt + ph - 4.0)
            box = (cx_c, cy_c - lh, cx_c + lw, cy_c)
            if not any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in placed_boxes
            ):
                chosen_x, chosen_y = cx_c, cy_c
                placed_boxes.append(box)
                break
        else:
            # Deterministic vertical nudge to guarantee zero overlap
            cx_c = min(max(p["px"] + 11.0, ml + 4.0), ml + pw - lw - 4.0)
            cy_c = mt + lh + 6.0
            for step in range(40):
                cand_y = mt + lh + 6.0 + step * (lh + 2.0)
                if cand_y > mt + ph - 4.0:
                    break
                box = (cx_c, cand_y - lh, cx_c + lw, cand_y)
                if not any(
                    not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                    for b in placed_boxes
                ):
                    cy_c = cand_y
                    placed_boxes.append(box)
                    break
            chosen_x, chosen_y = cx_c, cy_c

        elems.append(
            f'<line x1="{p["px"]:.1f}" y1="{p["py"]:.1f}" x2="{chosen_x:.1f}" y2="{chosen_y - 4.0:.1f}" '
            f'stroke="#475569" stroke-width="0.8" opacity="0.7"/>'
        )
        elems.append(
            f'<text x="{chosen_x:.1f}" y="{chosen_y:.1f}" fill="#E2E8F0" font-family="ui-monospace,monospace" '
            f'font-size="9.5">{html.escape(lbl, quote=True)}</text>'
        )

    # Legend sidebar
    lx = ml + pw + 18
    elems.append(
        f'<rect x="{lx}" y="{mt}" width="{mr - 28}" height="240" fill="#111827" stroke="#334155" rx="6"/>'
    )
    elems.append(
        f'<text x="{lx + 12}" y="{mt + 22}" fill="#E2E8F0" font-family="system-ui,sans-serif" '
        f'font-size="11.5" font-weight="700">Material Families</text>'
    )
    for idx_c, (cat_k, col) in enumerate(_CATEGORY_COLORS.items()):
        cy_l = mt + 44 + idx_c * 24
        elems.append(f'<circle cx="{lx + 18}" cy="{cy_l - 4}" r="5.5" fill="{col}"/>')
        elems.append(
            f'<text x="{lx + 30}" y="{cy_l}" fill="#CBD5E1" font-family="system-ui,sans-serif" '
            f'font-size="10.5">{html.escape(cat_k.title(), quote=True)}</text>'
        )
    elems.append(f'<circle cx="{lx + 18}" cy="{mt + 196}" r="6" fill="none" stroke="#FBBF24" stroke-width="1.8"/>')
    elems.append(
        f'<text x="{lx + 30}" y="{mt + 200}" fill="#FBBF24" font-family="system-ui,sans-serif" '
        f'font-size="10.5">Pareto Optimal</text>'
    )

    # Top-5 table in right panel
    ty_box = mt + 256
    elems.append(
        f'<rect x="{lx}" y="{ty_box}" width="{mr - 28}" height="208" fill="#111827" stroke="#334155" rx="6"/>'
    )
    elems.append(
        f'<text x="{lx + 12}" y="{ty_box + 22}" fill="#38BDF8" font-family="system-ui,sans-serif" '
        f'font-size="11.5" font-weight="700">Top Ranked Candidates</text>'
    )
    for i, item in enumerate(ranked[:5]):
        ry = ty_box + 46 + i * 31
        elems.append(
            f'<text x="{lx + 12}" y="{ry}" fill="#E2E8F0" font-family="ui-monospace,monospace" '
            f'font-size="9.5">#{item["rank"]} {html.escape(item["material_id"][:17], quote=True)}</text>'
        )
        elems.append(
            f'<text x="{lx + 12}" y="{ry + 12}" fill="#94A3B8" font-family="system-ui,sans-serif" '
            f'font-size="9">Score {item["normalized_score_0_100"]:.1f} | M={item["performance_index_value"]:.3g}</text>'
        )

    elems.append("</svg>")
    svg_str = "\n".join(elems)
    # Verify strictly well-formed XML
    ET.fromstring(svg_str)
    return svg_str


def _validate_custom_material(raw: Any, idx: int) -> tuple[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ValueError(f"custom_materials[{idx}] must be a JSON object")
    mid = _req_id(raw.get("id"), f"custom_materials[{idx}].id")
    return mid, {
        "display_name": _req_str(raw.get("display_name", mid), f"custom_materials[{idx}].display_name"),
        "category": _req_str(raw.get("category", "custom"), f"custom_materials[{idx}].category", max_len=32),
        "density_kg_m3": _req_float(raw.get("density_kg_m3"), f"{mid}.density_kg_m3", strictly_positive=True, max_val=30000.0),
        "youngs_modulus_gpa": _req_float(raw.get("youngs_modulus_gpa"), f"{mid}.youngs_modulus_gpa", strictly_positive=True, max_val=1500.0),
        "yield_or_fracture_mpa": _req_float(raw.get("yield_or_fracture_mpa"), f"{mid}.yield_or_fracture_mpa", strictly_positive=True, max_val=10000.0),
        "ultimate_strength_mpa": _req_float(raw.get("ultimate_strength_mpa", raw.get("yield_or_fracture_mpa")), f"{mid}.ultimate_strength_mpa", strictly_positive=True, max_val=12000.0),
        "fatigue_endurance_mpa": _req_float(raw.get("fatigue_endurance_mpa", float(raw.get("yield_or_fracture_mpa", 100.0)) * 0.45), f"{mid}.fatigue_endurance_mpa", strictly_positive=True, max_val=6000.0),
        "fracture_toughness_mpa_sqrtm": _req_float(raw.get("fracture_toughness_mpa_sqrtm", 10.0), f"{mid}.fracture_toughness_mpa_sqrtm", strictly_positive=True, max_val=500.0),
        "thermal_conductivity_w_mk": _req_float(raw.get("thermal_conductivity_w_mk", 15.0), f"{mid}.thermal_conductivity_w_mk", strictly_positive=True, max_val=3000.0),
        "cte_um_mk": _req_float(raw.get("cte_um_mk", 12.0), f"{mid}.cte_um_mk", strictly_positive=True, max_val=500.0),
        "max_service_temp_c": _req_float(raw.get("max_service_temp_c", 200.0), f"{mid}.max_service_temp_c", min_val=-200.0, max_val=3500.0),
        "cost_usd_per_kg": _req_float(raw.get("cost_usd_per_kg", 25.0), f"{mid}.cost_usd_per_kg", strictly_positive=True, max_val=1e6),
        "embodied_co2_kg_per_kg": _req_float(raw.get("embodied_co2_kg_per_kg", 10.0), f"{mid}.embodied_co2_kg_per_kg", strictly_positive=True, max_val=5000.0),
        "biocompatible_iso10993": _req_bool(raw.get("biocompatible_iso10993", False), f"{mid}.biocompatible_iso10993"),
        "mri_safe_class": raw.get("mri_safe_class", "MR_Conditional") if raw.get("mri_safe_class", "MR_Conditional") in ("MR_Safe", "MR_Conditional", "MR_Unsafe") else "MR_Unsafe",
        "corrosion_grade": _req_str(raw.get("corrosion_grade", "good"), f"{mid}.corrosion_grade", max_len=32),
        "galvanic_potential_v": None,
        "color_hex": "#14B8A6",
        "supplier_channels": ["OnlineMetals", "McMaster-Carr"],
    }


def _action_run_ashby_materials_selection(params: dict[str, Any]) -> dict[str, Any]:
    index_name = params.get("performance_index", "stiff_light_beam")
    if not isinstance(index_name, str) or index_name not in _ASHBY_INDICES:
        raise ValueError(f"Unknown performance_index {index_name!r}. Valid: {sorted(_ASHBY_INDICES)}")
    idx_spec = _ASHBY_INDICES[index_name]

    # Constraints can be passed nested under "constraints" or flat at top-level
    c_raw = params.get("constraints", {})
    if not isinstance(c_raw, dict):
        raise ValueError("constraints must be a JSON object")

    def _cget(key: str, default: Any = None) -> Any:
        return c_raw[key] if key in c_raw else params.get(key, default)

    min_yield = _cget("min_yield_mpa")
    min_yield_f = None if min_yield is None else _req_float(min_yield, "min_yield_mpa", min_val=0.0, max_val=20000.0)
    min_temp = _cget("min_temp_c")
    min_temp_f = None if min_temp is None else _req_float(min_temp, "min_temp_c", min_val=-273.0, max_val=4000.0)
    max_cost = _cget("max_cost_usd_kg")
    max_cost_f = None if max_cost is None else _req_float(max_cost, "max_cost_usd_kg", strictly_positive=True, max_val=1e7)
    max_density = _cget("max_density_kg_m3")
    max_density_f = None if max_density is None else _req_float(max_density, "max_density_kg_m3", strictly_positive=True, max_val=30000.0)
    min_kic = _cget("min_fracture_toughness_mpa_sqrtm")
    min_kic_f = None if min_kic is None else _req_float(min_kic, "min_fracture_toughness_mpa_sqrtm", min_val=0.0, max_val=1000.0)
    req_bio = _req_bool(_cget("require_biocompatible", False), "require_biocompatible")
    req_mri = _cget("require_mri_safe", False)
    if not isinstance(req_mri, (bool, str)) or (isinstance(req_mri, str) and req_mri not in ("MR_Safe", "MR_Conditional")):
        raise ValueError("require_mri_safe must be bool, 'MR_Safe', or 'MR_Conditional'")

    categories_filter = _cget("categories")
    if categories_filter is not None:
        if not isinstance(categories_filter, list) or not all(isinstance(x, str) for x in categories_filter):
            raise ValueError("categories filter must be a list of strings")
        cat_set: set[str] | None = set(categories_filter)
    else:
        cat_set = None

    x_metric = params.get("x_metric", idx_spec["default_x"])
    y_metric = params.get("y_metric", idx_spec["default_y"])
    if not isinstance(x_metric, str) or x_metric not in _METRIC_METADATA:
        raise ValueError(f"Unknown x_metric {x_metric!r}. Valid: {sorted(_METRIC_METADATA)}")
    if not isinstance(y_metric, str) or y_metric not in _METRIC_METADATA:
        raise ValueError(f"Unknown y_metric {y_metric!r}. Valid: {sorted(_METRIC_METADATA)}")

    x_goal = params.get("x_goal", idx_spec["default_x_goal"] if x_metric == idx_spec["default_x"] else _METRIC_METADATA[x_metric][1])
    y_goal = params.get("y_goal", idx_spec["default_y_goal"] if y_metric == idx_spec["default_y"] else _METRIC_METADATA[y_metric][1])
    if x_goal not in ("min", "max") or y_goal not in ("min", "max"):
        raise ValueError("x_goal and y_goal must be 'min' or 'max'")

    top_k = _req_int(params.get("top_k", 12), "top_k", min_val=1, max_val=64)
    chart_title = _req_str(
        params.get("chart_title", f"ExoCore Ashby Selection — {index_name}"),
        "chart_title",
        max_len=140,
    )

    pool: dict[str, dict[str, Any]] = dict(EXTENDED_MATERIALS_DB)
    custom_raw = params.get("custom_materials")
    if custom_raw is not None:
        if not isinstance(custom_raw, list) or len(custom_raw) > _MAX_CUSTOM_MATERIALS:
            raise ValueError(f"custom_materials must be a list of <= {_MAX_CUSTOM_MATERIALS} objects")
        for i, cm in enumerate(custom_raw):
            cm_id, cm_val = _validate_custom_material(cm, i)
            pool[cm_id] = cm_val

    feasible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for mid, mat in sorted(pool.items()):
        reasons: list[str] = []
        if cat_set is not None and mat["category"] not in cat_set:
            reasons.append(f"category={mat['category']}")
        if min_yield_f is not None and mat["yield_or_fracture_mpa"] < min_yield_f:
            reasons.append(f"yield {mat['yield_or_fracture_mpa']} < {min_yield_f} MPa")
        if min_temp_f is not None and mat["max_service_temp_c"] < min_temp_f:
            reasons.append(f"max_temp {mat['max_service_temp_c']} < {min_temp_f} C")
        if max_cost_f is not None and mat["cost_usd_per_kg"] > max_cost_f:
            reasons.append(f"cost {mat['cost_usd_per_kg']} > {max_cost_f} USD/kg")
        if max_density_f is not None and mat["density_kg_m3"] > max_density_f:
            reasons.append(f"density {mat['density_kg_m3']} > {max_density_f} kg/m3")
        if min_kic_f is not None and mat["fracture_toughness_mpa_sqrtm"] < min_kic_f:
            reasons.append(f"K_Ic {mat['fracture_toughness_mpa_sqrtm']} < {min_kic_f}")
        if req_bio and not mat["biocompatible_iso10993"]:
            reasons.append("not ISO-10993 biocompatible")
        if req_mri is True or req_mri == "MR_Safe":
            if mat["mri_safe_class"] != "MR_Safe":
                reasons.append(f"MRI class {mat['mri_safe_class']} != MR_Safe")
        elif req_mri == "MR_Conditional":
            if mat["mri_safe_class"] not in ("MR_Safe", "MR_Conditional"):
                reasons.append(f"MRI class {mat['mri_safe_class']} is MR_Unsafe")

        if reasons:
            excluded.append({"material_id": mid, "display_name": mat["display_name"], "reasons": reasons})
            continue

        idx_val = _eval_ashby_index(index_name, mat)
        feasible.append({
            "material_id": mid,
            "display_name": mat["display_name"],
            "category": mat["category"],
            "performance_index_value": round(idx_val, 6),
            "x_value": round(_metric_val(mat, x_metric), 6),
            "y_value": round(_metric_val(mat, y_metric), 6),
            "density_kg_m3": mat["density_kg_m3"],
            "youngs_modulus_gpa": mat["youngs_modulus_gpa"],
            "yield_or_fracture_mpa": mat["yield_or_fracture_mpa"],
            "fracture_toughness_mpa_sqrtm": mat["fracture_toughness_mpa_sqrtm"],
            "cost_usd_per_kg": mat["cost_usd_per_kg"],
            "embodied_co2_kg_per_kg": mat["embodied_co2_kg_per_kg"],
            "biocompatible_iso10993": mat["biocompatible_iso10993"],
            "mri_safe_class": mat["mri_safe_class"],
            "corrosion_grade": mat["corrosion_grade"],
            "modulus_gap_gpa": round(abs(mat["youngs_modulus_gpa"] - _CORTICAL_BONE_MODULUS_GPA), 3),
            "stress_shielding_ratio": round(mat["youngs_modulus_gpa"] / _CORTICAL_BONE_MODULUS_GPA, 4),
            "supplier_channels": list(mat["supplier_channels"]),
        })

    feasible.sort(key=lambda item: (-item["performance_index_value"], item["material_id"]))
    max_val = max((item["performance_index_value"] for item in feasible), default=1.0)
    pareto_ids = _compute_pareto_ids(feasible, x_goal, y_goal)
    for rank_i, item in enumerate(feasible, start=1):
        item["rank"] = rank_i
        item["normalized_score_0_100"] = round(100.0 * item["performance_index_value"] / max(max_val, 1e-12), 2)
        item["pareto_optimal"] = item["material_id"] in pareto_ids

    svg_chart = _render_ashby_svg(feasible, index_name, x_metric, y_metric, x_goal, y_goal, chart_title)

    return {
        "performance_index": index_name,
        "formula": idx_spec["formula"],
        "units": idx_spec["units"],
        "x_metric": x_metric,
        "y_metric": y_metric,
        "x_goal": x_goal,
        "y_goal": y_goal,
        "total_materials_evaluated": len(pool),
        "feasible_count": len(feasible),
        "excluded_count": len(excluded),
        "pareto_frontier_ids": [item["material_id"] for item in feasible if item["pareto_optimal"]],
        "top_candidates": feasible[:top_k],
        "all_ranked_candidates": feasible,
        "excluded_materials": excluded,
        "ashby_svg": svg_chart,
        "svg_valid_xml": True,
    }


# ---------------------------------------------------------------------------
# 6. Action 3: Biomedical Device Mechanics & Multi-Compartment PK/PD Solver
# ---------------------------------------------------------------------------

_IMPLANT_GEOMETRIES: frozenset[str] = frozenset({
    "bone_plate",
    "femoral_stem",
    "spinal_cage",
    "stent_strut",
})


def _compute_implant_mechanics(params: dict[str, Any]) -> dict[str, Any]:
    geometry = params.get("geometry", "bone_plate")
    if not isinstance(geometry, str) or geometry not in _IMPLANT_GEOMETRIES:
        raise ValueError(f"Unknown implant geometry {geometry!r}. Valid: {sorted(_IMPLANT_GEOMETRIES)}")

    mat_id = params.get("material", "ti_6al_4v_eli")
    if not isinstance(mat_id, str) or mat_id not in EXTENDED_MATERIALS_DB:
        raise ValueError(f"Unknown material {mat_id!r}. Valid materials: {sorted(EXTENDED_MATERIALS_DB)}")
    mat = EXTENDED_MATERIALS_DB[mat_id]

    sec_mat_id = params.get("secondary_material")
    sec_mat = None
    if sec_mat_id is not None:
        if not isinstance(sec_mat_id, str) or sec_mat_id not in EXTENDED_MATERIALS_DB:
            raise ValueError(f"Unknown secondary_material {sec_mat_id!r}")
        sec_mat = EXTENDED_MATERIALS_DB[sec_mat_id]

    dims = params.get("dimensions_mm", {})
    if not isinstance(dims, dict):
        raise ValueError("dimensions_mm must be a JSON object")

    cycles_target = _req_float(params.get("cycles_target", 1e7), "cycles_target", min_val=1e3, max_val=1e10)
    stress_ratio_r = _req_float(params.get("stress_ratio_r", 0.1), "stress_ratio_r", min_val=-1.0, max_val=0.9)
    quantity = _req_int(params.get("quantity", 1), "quantity", min_val=1, max_val=100000)

    # Geometry-specific section properties, volume (mm^3), Peterson Kt, and cortical bone area (mm^2)
    if geometry == "bone_plate":
        length_mm = _req_float(dims.get("length_mm", 120.0), "length_mm", min_val=20.0, max_val=400.0)
        width_mm = _req_float(dims.get("width_mm", 14.0), "width_mm", min_val=4.0, max_val=40.0)
        thick_mm = _req_float(dims.get("thickness_mm", 4.2), "thickness_mm", min_val=1.0, max_val=15.0)
        hole_d_mm = _req_float(dims.get("hole_diameter_mm", 3.5), "hole_diameter_mm", min_val=0.0, max_val=width_mm * 0.75)
        axial_n = _req_float(params.get("axial_load_n", 800.0), "axial_load_n", min_val=0.0, max_val=50000.0)
        moment_nm = _req_float(params.get("bending_moment_nm", 3.5), "bending_moment_nm", min_val=0.0, max_val=500.0)
        torsion_nm = _req_float(params.get("torsion_nm", 0.5), "torsion_nm", min_val=0.0, max_val=200.0)

        net_w = max(width_mm - hole_d_mm, 0.5)
        area_mm2 = net_w * thick_mm
        sec_mod_mm3 = (net_w * (thick_mm**2)) / 6.0
        polar_mod_mm3 = (net_w * (thick_mm**2)) / (3.0 + 1.8 * (thick_mm / max(net_w, 0.5)))
        dw = hole_d_mm / width_mm
        # Peterson stress concentration factor for finite-width tension/bending strip with central hole
        kt = max(1.0, 3.00 - 3.13 * dw + 3.66 * (dw**2) - 1.53 * (dw**3)) if hole_d_mm > 0.0 else 1.0
        n_holes = max(4, int(length_mm // 16.0))
        volume_mm3 = max(10.0, length_mm * width_mm * thick_mm - n_holes * (math.pi * (hole_d_mm**2) / 4.0) * thick_mm)
        bone_area_mm2 = 320.0  # typical adult femur/tibia cortical cross-section
        geom_dims = {"length_mm": length_mm, "width_mm": width_mm, "thickness_mm": thick_mm, "hole_diameter_mm": hole_d_mm}
        machining_base_usd = 185.0
    elif geometry == "femoral_stem":
        neck_d_mm = _req_float(dims.get("neck_diameter_mm", 12.5), "neck_diameter_mm", min_val=6.0, max_val=25.0)
        stem_len_mm = _req_float(dims.get("stem_length_mm", 135.0), "stem_length_mm", min_val=60.0, max_val=260.0)
        offset_mm = _req_float(dims.get("offset_mm", 42.0), "offset_mm", min_val=20.0, max_val=75.0)
        axial_n = _req_float(params.get("axial_load_n", 2300.0), "axial_load_n", min_val=0.0, max_val=50000.0)
        # If bending moment not explicitly supplied, compute ISO 7206-4 offset moment F * offset * sin(50 deg)
        default_m = axial_n * (offset_mm / 1000.0) * 0.45
        moment_nm = _req_float(params.get("bending_moment_nm", default_m), "bending_moment_nm", min_val=0.0, max_val=1000.0)
        torsion_nm = _req_float(params.get("torsion_nm", 4.0), "torsion_nm", min_val=0.0, max_val=300.0)

        area_mm2 = math.pi * (neck_d_mm**2) / 4.0
        sec_mod_mm3 = math.pi * (neck_d_mm**3) / 32.0
        polar_mod_mm3 = math.pi * (neck_d_mm**3) / 16.0
        kt = 1.35  # neck-shoulder fillet stress concentration
        volume_mm3 = stem_len_mm * (math.pi * ((neck_d_mm * 1.15) ** 2) / 4.0) * 0.72
        bone_area_mm2 = 380.0
        geom_dims = {"neck_diameter_mm": neck_d_mm, "stem_length_mm": stem_len_mm, "offset_mm": offset_mm}
        machining_base_usd = 340.0
    elif geometry == "spinal_cage":
        ow_mm = _req_float(dims.get("outer_width_mm", 26.0), "outer_width_mm", min_val=10.0, max_val=60.0)
        od_mm = _req_float(dims.get("outer_depth_mm", 14.0), "outer_depth_mm", min_val=8.0, max_val=40.0)
        h_mm = _req_float(dims.get("height_mm", 11.0), "height_mm", min_val=4.0, max_val=30.0)
        wt_mm = _req_float(dims.get("wall_thickness_mm", 2.5), "wall_thickness_mm", min_val=0.8, max_val=min(ow_mm, od_mm) * 0.45)
        axial_n = _req_float(params.get("axial_load_n", 1800.0), "axial_load_n", min_val=0.0, max_val=30000.0)
        moment_nm = _req_float(params.get("bending_moment_nm", 3.0), "bending_moment_nm", min_val=0.0, max_val=200.0)
        torsion_nm = _req_float(params.get("torsion_nm", 1.0), "torsion_nm", min_val=0.0, max_val=100.0)

        iw = max(ow_mm - 2.0 * wt_mm, 0.5)
        id_ = max(od_mm - 2.0 * wt_mm, 0.5)
        area_mm2 = ow_mm * od_mm - iw * id_
        ix_mm4 = (ow_mm * (od_mm**3) - iw * (id_**3)) / 12.0
        sec_mod_mm3 = ix_mm4 / (0.5 * od_mm)
        polar_mod_mm3 = sec_mod_mm3 * 1.4
        kt = 1.25  # graft window fillet
        volume_mm3 = area_mm2 * h_mm
        bone_area_mm2 = 420.0  # vertebral endplate cortical rim
        geom_dims = {"outer_width_mm": ow_mm, "outer_depth_mm": od_mm, "height_mm": h_mm, "wall_thickness_mm": wt_mm}
        machining_base_usd = 240.0
    else:  # stent_strut
        sw_mm = _req_float(dims.get("strut_width_mm", 0.11), "strut_width_mm", min_val=0.03, max_val=1.0)
        st_mm = _req_float(dims.get("strut_thickness_mm", 0.09), "strut_thickness_mm", min_val=0.03, max_val=1.0)
        stent_d_mm = _req_float(dims.get("stent_diameter_mm", 3.0), "stent_diameter_mm", min_val=1.5, max_val=35.0)
        stent_l_mm = _req_float(dims.get("stent_length_mm", 18.0), "stent_length_mm", min_val=5.0, max_val=150.0)
        axial_n = _req_float(params.get("axial_load_n", 0.45), "axial_load_n", min_val=0.0, max_val=500.0)
        moment_nm = _req_float(params.get("bending_moment_nm", 0.00004), "bending_moment_nm", min_val=0.0, max_val=10.0)
        torsion_nm = _req_float(params.get("torsion_nm", 0.0), "torsion_nm", min_val=0.0, max_val=10.0)

        area_mm2 = sw_mm * st_mm
        sec_mod_mm3 = (sw_mm * (st_mm**2)) / 6.0
        polar_mod_mm3 = (sw_mm * (st_mm**2)) / 4.2
        kt = 1.45  # crown apex curvature
        # Metal-to-artery ratio ~15%
        volume_mm3 = math.pi * stent_d_mm * stent_l_mm * st_mm * 0.15
        bone_area_mm2 = 25.0
        geom_dims = {"strut_width_mm": sw_mm, "strut_thickness_mm": st_mm, "stent_diameter_mm": stent_d_mm, "stent_length_mm": stent_l_mm}
        machining_base_usd = 420.0

    # Stress calculations (N/mm^2 = MPa; N*m = 1000 N*mm)
    sigma_axial = axial_n / max(area_mm2, 1e-9)
    sigma_bend = (moment_nm * 1000.0) / max(sec_mod_mm3, 1e-9)
    tau_torsion = (torsion_nm * 1000.0) / max(polar_mod_mm3, 1e-9)
    sigma_nom_vm = math.sqrt((sigma_axial + sigma_bend) ** 2 + 3.0 * (tau_torsion**2))
    sigma_peak_vm = kt * sigma_nom_vm

    sy = mat["yield_or_fracture_mpa"]
    su = mat["ultimate_strength_mpa"]
    se_air = mat["fatigue_endurance_mpa"]
    # Saline physiological environment Marin knockdown factor (0.85)
    k_env = 0.85 if mat["category"] == "metal" else 0.90
    se_eff = se_air * k_env
    s_1e3 = 0.90 * su

    # Basquin S-N curve between N=1e3 and N=1e7
    if cycles_target >= 1e7:
        sf_n = se_eff
    else:
        b_exp = math.log10(max(se_eff / max(s_1e3, 1e-6), 1e-6)) / 4.0  # over 4 decades (1e3..1e7)
        a_coef = s_1e3 / (1e3 ** b_exp)
        sf_n = min(s_1e3, max(se_eff, a_coef * (cycles_target ** b_exp)))

    # Modified Goodman fatigue safety factor
    sigma_max = sigma_peak_vm
    sigma_min = stress_ratio_r * sigma_max
    sigma_alt = 0.5 * (sigma_max - sigma_min)
    sigma_mean = 0.5 * (sigma_max + sigma_min)
    if sigma_peak_vm <= 1e-12:
        static_fos = 999.0
        fatigue_fos = 999.0
    else:
        static_fos = sy / sigma_peak_vm
        goodman_inv = (sigma_alt / max(sf_n, 1e-9)) + (max(sigma_mean, 0.0) / max(su, 1e-9))
        fatigue_fos = 1.0 / max(goodman_inv, 1e-9)

    # Cortical bone stress-shielding index (E_bone = 18 GPa)
    e_implant = mat["youngs_modulus_gpa"]
    shielding_ratio = e_implant / _CORTICAL_BONE_MODULUS_GPA
    bone_load_share = (_CORTICAL_BONE_MODULUS_GPA * bone_area_mm2) / (
        _CORTICAL_BONE_MODULUS_GPA * bone_area_mm2 + e_implant * area_mm2
    )
    stress_shielding_pct = (1.0 - bone_load_share) * 100.0
    shielding_risk = "low" if shielding_ratio <= 1.5 else ("moderate" if shielding_ratio <= 7.0 else "high")

    # Galvanic corrosion assessment
    if sec_mat is not None:
        v1 = mat["galvanic_potential_v"]
        v2 = sec_mat["galvanic_potential_v"]
        if v1 is None or v2 is None:
            galvanic = {
                "paired_material": sec_mat_id,
                "potential_diff_v": 0.0,
                "risk": "negligible",
                "note": "At least one material is electrically non-conductive; no galvanic cell forms.",
            }
        else:
            dv = abs(v1 - v2)
            risk = "high" if dv > 0.15 else ("moderate" if dv >= 0.05 else "low")
            galvanic = {
                "paired_material": sec_mat_id,
                "potential_diff_v": round(dv, 3),
                "risk": risk,
                "note": "Evaluated via physiological saline galvanic series potential delta.",
            }
    else:
        galvanic = {
            "paired_material": None,
            "potential_diff_v": 0.0,
            "risk": "not_applicable_monometallic",
            "note": "Single-material construct; no dissimilar metal contact.",
        }

    # Mass, embodied CO2 & priced medical-grade BOM
    mass_g = (volume_mm3 * 1e-9) * mat["density_kg_m3"] * 1000.0
    embodied_co2_g = mass_g * mat["embodied_co2_kg_per_kg"]
    buy_to_fly = 4.2 if geometry in ("femoral_stem", "stent_strut") else 2.8
    raw_stock_usd = (mass_g / 1000.0) * buy_to_fly * mat["cost_usd_per_kg"]
    qty_discount = 1.0 if quantity < 10 else (0.78 if quantity < 100 else (0.58 if quantity < 1000 else 0.44))
    cleanroom_steril_usd = 48.0 * qty_discount
    fab_usd = machining_base_usd * qty_discount * (1.25 if mat["category"] == "ceramic" else 1.0)
    unit_usd = round(raw_stock_usd + fab_usd + cleanroom_steril_usd, 2)
    extended_usd = round(unit_usd * quantity, 2)
    primary_sup = mat["supplier_channels"][0]
    sup_url = _make_supplier_url(primary_sup, f"{mat['display_name']} medical implant stock")

    mri_notes = {
        "MR_Safe": "Non-conducting, non-metallic, non-magnetic under ASTM F2503; zero RF heating or torque.",
        "MR_Conditional": "Non-ferromagnetic conductive alloy; requires field/SAR/spatial-gradient conditions per ASTM F2503.",
        "MR_Unsafe": "Ferromagnetic attraction hazard in static MRI field; contraindicated for MRI.",
    }

    return {
        "mode": "implant_mechanics",
        "educational_engineering_simulation_not_medical_advice": True,
        "geometry": geometry,
        "dimensions_mm": geom_dims,
        "material_id": mat_id,
        "material_display_name": mat["display_name"],
        "mass_g": round(mass_g, 4),
        "volume_mm3": round(volume_mm3, 3),
        "embodied_co2_g": round(embodied_co2_g, 3),
        "mechanics": {
            "net_area_mm2": round(area_mm2, 4),
            "section_modulus_mm3": round(sec_mod_mm3, 4),
            "stress_concentration_kt": round(kt, 4),
            "axial_stress_mpa": round(sigma_axial, 3),
            "bending_stress_mpa": round(sigma_bend, 3),
            "torsional_shear_mpa": round(tau_torsion, 3),
            "peak_von_mises_mpa": round(sigma_peak_vm, 3),
            "static_safety_factor": round(min(static_fos, 999.0), 3),
            "cycles_target": cycles_target,
            "stress_ratio_r": stress_ratio_r,
            "basquin_strength_sf_mpa": round(sf_n, 3),
            "goodman_fatigue_safety_factor": round(min(fatigue_fos, 999.0), 3),
            "fatigue_pass_fos_1_5": fatigue_fos >= 1.5,
        },
        "stress_shielding": {
            "cortical_bone_modulus_gpa": _CORTICAL_BONE_MODULUS_GPA,
            "implant_modulus_gpa": e_implant,
            "stress_shielding_ratio": round(shielding_ratio, 4),
            "bone_load_share_pct": round(bone_load_share * 100.0, 2),
            "stress_shielding_pct": round(stress_shielding_pct, 2),
            "risk_tier": shielding_risk,
        },
        "regulatory_and_safety_audit": {
            "biocompatible_iso10993": mat["biocompatible_iso10993"],
            "mri_safe_class": mat["mri_safe_class"],
            "mri_guidance": mri_notes[mat["mri_safe_class"]],
            "corrosion_grade": mat["corrosion_grade"],
            "galvanic_corrosion": galvanic,
            "clinical_material_pass": mat["biocompatible_iso10993"] and mat["mri_safe_class"] != "MR_Unsafe",
        },
        "medical_bom": {
            "pricing_mode": "offline_reference_catalog",
            "external_network_calls_made": 0,
            "quantity": quantity,
            "raw_stock_usd": round(raw_stock_usd, 2),
            "precision_fabrication_usd": round(fab_usd, 2),
            "iso13485_cleanroom_sterilization_usd": round(cleanroom_steril_usd, 2),
            "unit_usd": unit_usd,
            "extended_usd": extended_usd,
            "primary_supplier": primary_sup,
            "supplier_channels": list(mat["supplier_channels"]),
            "supplier_reference_url": sup_url,
        },
    }


def _render_pkpd_svg(
    times: np.ndarray,
    conc: np.ndarray,
    effect: np.ndarray,
    mec: float,
    mtc: float,
    emax: float,
    dose_times: list[float],
    drug_name: str,
    summary_line: str,
) -> str:
    w, h = 960, 560
    ml, mr = 78, 72
    pw = w - ml - mr

    # Top panel: Concentration C(t) [mt1..mb1]; Bottom panel: PD Effect E(t) [mt2..mb2]
    mt1, ph1 = 64, 225
    mt2, ph2 = 342, 162

    t_max = max(float(times[-1]), 1.0)
    c_max_plot = max(float(np.max(conc)) * 1.15, mtc * 1.20, 1.0)
    e_max_plot = max(emax * 1.08, float(np.max(effect)) * 1.10, 10.0)

    def _sx(t: float) -> float:
        return ml + (t / t_max) * pw

    def _sy_c(c: float) -> float:
        return mt1 + ph1 - (c / c_max_plot) * ph1

    def _sy_e(e: float) -> float:
        return mt2 + ph2 - (e / e_max_plot) * ph2

    # Downsample to <= 260 points for crisp, compact SVG polylines
    step = max(1, len(times) // 240)
    idx_arr = list(range(0, len(times), step))
    if idx_arr[-1] != len(times) - 1:
        idx_arr.append(len(times) - 1)

    c_pts = " ".join(f"{_sx(float(times[i])):.1f},{_sy_c(float(conc[i])):.1f}" for i in idx_arr)
    e_pts = " ".join(f"{_sx(float(times[i])):.1f},{_sy_e(float(effect[i])):.1f}" for i in idx_arr)

    y_mtc = _sy_c(mtc)
    y_mec = _sy_c(mec)
    band_h = max(0.0, y_mec - y_mtc)

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="PK/PD Dosing Curve for {html.escape(drug_name, quote=True)}">',
        '<rect x="0" y="0" width="960" height="560" fill="#0B1120" rx="10"/>',
        f'<text x="{ml}" y="28" fill="#E2E8F0" font-family="system-ui,sans-serif" font-size="16" font-weight="700">'
        f'PK/PD Simulation — {html.escape(drug_name, quote=True)} (Educational Simulation Only)</text>',
        f'<text x="{ml}" y="47" fill="#94A3B8" font-family="system-ui,sans-serif" font-size="11">'
        f'{html.escape(summary_line, quote=True)}</text>',
        # Top panel frame + therapeutic window band
        f'<rect x="{ml}" y="{mt1}" width="{pw}" height="{ph1}" fill="#111827" stroke="#334155"/>',
        f'<rect x="{ml}" y="{y_mtc:.1f}" width="{pw}" height="{band_h:.1f}" fill="#22C55E" fill-opacity="0.14"/>',
        # Bottom panel frame
        f'<rect x="{ml}" y="{mt2}" width="{pw}" height="{ph2}" fill="#111827" stroke="#334155"/>',
    ]

    # Time gridlines & ticks
    for k in range(7):
        frac = k / 6.0
        tx = ml + frac * pw
        tv = frac * t_max
        elems.append(f'<line x1="{tx:.1f}" y1="{mt1}" x2="{tx:.1f}" y2="{mt1 + ph1}" stroke="#1E293B"/>')
        elems.append(f'<line x1="{tx:.1f}" y1="{mt2}" x2="{tx:.1f}" y2="{mt2 + ph2}" stroke="#1E293B"/>')
        elems.append(
            f'<text x="{tx:.1f}" y="{mt2 + ph2 + 18}" fill="#94A3B8" font-family="system-ui,sans-serif" '
            f'font-size="10.5" text-anchor="middle">{tv:.1f} h</text>'
        )

    # Concentration Y ticks
    for k in range(5):
        frac = k / 4.0
        yv = frac * c_max_plot
        py = _sy_c(yv)
        elems.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#1E293B"/>')
        elems.append(
            f'<text x="{ml - 8}" y="{py + 3.5:.1f}" fill="#94A3B8" font-family="system-ui,sans-serif" '
            f'font-size="10" text-anchor="end">{yv:.1f}</text>'
        )

    # Effect Y ticks
    for k in range(5):
        frac = k / 4.0
        yv = frac * e_max_plot
        py = _sy_e(yv)
        elems.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#1E293B"/>')
        elems.append(
            f'<text x="{ml - 8}" y="{py + 3.5:.1f}" fill="#94A3B8" font-family="system-ui,sans-serif" '
            f'font-size="10" text-anchor="end">{yv:.0f}</text>'
        )

    # MEC & MTC threshold lines
    elems.append(
        f'<line x1="{ml}" y1="{y_mtc:.1f}" x2="{ml + pw}" y2="{y_mtc:.1f}" '
        f'stroke="#EF4444" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )
    elems.append(
        f'<text x="{ml + pw + 6}" y="{y_mtc + 3.5:.1f}" fill="#EF4444" font-family="system-ui,sans-serif" '
        f'font-size="10">MTC {mtc:.1f}</text>'
    )
    elems.append(
        f'<line x1="{ml}" y1="{y_mec:.1f}" x2="{ml + pw}" y2="{y_mec:.1f}" '
        f'stroke="#F59E0B" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )
    elems.append(
        f'<text x="{ml + pw + 6}" y="{y_mec + 3.5:.1f}" fill="#F59E0B" font-family="system-ui,sans-serif" '
        f'font-size="10">MEC {mec:.1f}</text>'
    )

    # Dosing markers
    for dt_mark in dose_times[:30]:
        dx = _sx(dt_mark)
        elems.append(
            f'<line x1="{dx:.1f}" y1="{mt1 + ph1 - 6}" x2="{dx:.1f}" y2="{mt1 + ph1}" stroke="#38BDF8" stroke-width="1.5"/>'
        )

    # Curves
    elems.append(f'<polyline points="{c_pts}" fill="none" stroke="#38BDF8" stroke-width="2.4"/>')
    elems.append(f'<polyline points="{e_pts}" fill="none" stroke="#F472B6" stroke-width="2.4"/>')

    # Axis titles
    elems.append(
        f'<text x="20" y="{mt1 + ph1 * 0.5:.1f}" fill="#38BDF8" font-family="system-ui,sans-serif" font-size="11.5" '
        f'font-weight="600" text-anchor="middle" transform="rotate(-90 20 {mt1 + ph1 * 0.5:.1f})">Plasma C(t) (mg/L)</text>'
    )
    elems.append(
        f'<text x="20" y="{mt2 + ph2 * 0.5:.1f}" fill="#F472B6" font-family="system-ui,sans-serif" font-size="11.5" '
        f'font-weight="600" text-anchor="middle" transform="rotate(-90 20 {mt2 + ph2 * 0.5:.1f})">Hill PD Effect E(t)</text>'
    )
    elems.append(
        f'<text x="{ml + pw * 0.5:.1f}" y="{h - 14}" fill="#CBD5E1" font-family="system-ui,sans-serif" '
        f'font-size="12" font-weight="600" text-anchor="middle">Elapsed Time (hours)</text>'
    )
    elems.append(
        f'<text x="{ml + 10}" y="{mt1 + 18}" fill="#22C55E" font-family="system-ui,sans-serif" '
        f'font-size="10.5">Shaded Band: Therapeutic Window [MEC, MTC]</text>'
    )
    elems.append(
        f'<text x="{ml + 10}" y="{mt2 + 18}" fill="#F472B6" font-family="system-ui,sans-serif" '
        f'font-size="10.5">Hill Emax Pharmacodynamic Response</text>'
    )
    elems.append("</svg>")
    svg_str = "\n".join(elems)
    ET.fromstring(svg_str)
    return svg_str


def _compute_pkpd_dosing(params: dict[str, Any]) -> dict[str, Any]:
    drug_name = _req_str(params.get("drug_name", "Reference_Small_Molecule"), "drug_name", max_len=120)
    compartments = _req_int(params.get("compartments", 2), "compartments", min_val=1, max_val=2)
    route = params.get("route", "oral")
    if route not in ("oral", "iv_bolus"):
        raise ValueError(f"route must be 'oral' or 'iv_bolus', got {route!r}")

    dose_mg = _req_float(params.get("dose_mg", 500.0), "dose_mg", strictly_positive=True, max_val=1e5)
    interval_hr = _req_float(params.get("interval_hr", 12.0), "interval_hr", min_val=0.5, max_val=336.0)
    n_doses = _req_int(params.get("n_doses", 10), "n_doses", min_val=1, max_val=60)
    ka = _req_float(params.get("ka_1_hr", 1.2), "ka_1_hr", strictly_positive=True, max_val=30.0)
    ke = _req_float(params.get("ke_1_hr", math.log(2.0) / 6.0), "ke_1_hr", strictly_positive=True, max_val=10.0)
    vd_l = _req_float(params.get("vd_l", 40.0), "vd_l", strictly_positive=True, max_val=5000.0)
    bioavail = _req_float(
        params.get("bioavailability", 0.85 if route == "oral" else 1.0),
        "bioavailability",
        strictly_positive=True,
        max_val=1.0,
    )
    if route == "iv_bolus":
        bioavail = 1.0
    k12 = _req_float(params.get("k12_1_hr", 0.15 if compartments == 2 else 0.0), "k12_1_hr", min_val=0.0, max_val=20.0)
    k21 = _req_float(params.get("k21_1_hr", 0.08 if compartments == 2 else 0.0), "k21_1_hr", min_val=0.0, max_val=20.0)
    if compartments == 1:
        k12 = 0.0
        k21 = 0.0

    emax = _req_float(params.get("emax", 100.0), "emax", strictly_positive=True, max_val=1000.0)
    ec50 = _req_float(params.get("ec50_mg_l", 6.0), "ec50_mg_l", strictly_positive=True, max_val=1e5)
    hill_n = _req_float(params.get("hill_n", 1.5), "hill_n", min_val=0.2, max_val=10.0)
    mec = _req_float(params.get("mec_mg_l", 4.0), "mec_mg_l", min_val=0.0, max_val=1e5)
    mtc = _req_float(params.get("mtc_mg_l", 18.0), "mtc_mg_l", strictly_positive=True, max_val=1e6)
    if mtc <= mec:
        raise ValueError("mtc_mg_l must be strictly greater than mec_mg_l")

    dt_req = _req_float(params.get("dt_hr", 0.05), "dt_hr", min_val=0.005, max_val=0.25)
    steps_per_interval = max(20, int(round(interval_hr / dt_req)))
    dt = interval_hr / steps_per_interval

    # Pure-NumPy RK4 ODE integrator: state = [A_gut, A_central, A_peripheral, A_eliminated]
    def _deriv(st: np.ndarray) -> np.ndarray:
        ag, a1, a2 = float(st[0]), float(st[1]), float(st[2])
        d_ag = -ka * ag
        d_a1 = ka * ag - (ke + k12) * a1 + k21 * a2
        d_a2 = k12 * a1 - k21 * a2
        d_elim = ke * a1
        return np.array([d_ag, d_a1, d_a2, d_elim], dtype=np.float64)

    # Track each dosing interval cleanly on [d*tau^+, (d+1)*tau^-] to preserve exact IV bolus discontinuities
    interval_times: list[np.ndarray] = []
    interval_concs: list[np.ndarray] = []
    y = np.zeros(4, dtype=np.float64)
    dose_times: list[float] = []
    administered_total_mg = 0.0

    for d_idx in range(n_doses):
        t0 = d_idx * interval_hr
        dose_times.append(round(t0, 4))
        effective_dose = bioavail * dose_mg
        administered_total_mg += effective_dose
        if route == "oral":
            y[0] += effective_dose
        else:
            y[1] += effective_dose

        t_seg = np.empty(steps_per_interval + 1, dtype=np.float64)
        c_seg = np.empty(steps_per_interval + 1, dtype=np.float64)
        t_seg[0] = t0
        c_seg[0] = y[1] / vd_l

        for s_i in range(steps_per_interval):
            k1 = _deriv(y)
            k2 = _deriv(y + 0.5 * dt * k1)
            k3 = _deriv(y + 0.5 * dt * k2)
            k4 = _deriv(y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y = np.maximum(y, 0.0)
            t_seg[s_i + 1] = t0 + (s_i + 1) * dt
            c_seg[s_i + 1] = y[1] / vd_l

        interval_times.append(t_seg)
        interval_concs.append(c_seg)

    times = np.concatenate(interval_times)
    conc = np.concatenate(interval_concs)

    # Hill Emax pharmacodynamic response
    c_pow = np.power(np.maximum(conc, 0.0), hill_n)
    effect = emax * c_pow / (ec50**hill_n + c_pow)

    # First-dose vs steady-state (final interval) metrics on exact disjoint [t_start^+, t_end^-]
    t_first, c_first = interval_times[0], interval_concs[0]
    t_ss, c_ss = interval_times[-1], interval_concs[-1]
    c_ss_pow = np.power(np.maximum(c_ss, 0.0), hill_n)
    e_ss = emax * c_ss_pow / (ec50**hill_n + c_ss_pow)

    cmax_1 = float(np.max(c_first))
    cmin_1 = float(c_first[-1])
    auc_1 = float(np.trapezoid(c_first, t_first)) if hasattr(np, "trapezoid") else float(np.trapz(c_first, t_first))

    cmax_ss = float(np.max(c_ss))
    cmin_ss = float(np.min(c_ss))
    auc_ss = float(np.trapezoid(c_ss, t_ss)) if hasattr(np, "trapezoid") else float(np.trapz(c_ss, t_ss))
    cavg_ss = auc_ss / interval_hr
    r_acc = cmax_ss / max(cmax_1, 1e-12)

    # Exact half-lives
    t_half_elim = math.log(2.0) / ke
    if compartments == 2 and k12 > 0.0 and k21 > 0.0:
        s_sum = ke + k12 + k21
        disc = math.sqrt(max(s_sum * s_sum - 4.0 * ke * k21, 0.0))
        alpha_rate = 0.5 * (s_sum + disc)
        beta_rate = 0.5 * (s_sum - disc)
        t_half_alpha = math.log(2.0) / max(alpha_rate, 1e-12)
        t_half_beta = math.log(2.0) / max(beta_rate, 1e-12)
    else:
        t_half_alpha = t_half_elim
        t_half_beta = t_half_elim

    # Mass balance conservation check
    accounted_mg = float(np.sum(y))
    mass_balance_rel_err = abs(accounted_mg - administered_total_mg) / max(administered_total_mg, 1e-12)

    # Therapeutic window analysis over steady-state interval
    n_ss = len(c_ss)
    in_win = int(np.sum((c_ss >= mec) & (c_ss <= mtc)))
    sub_cnt = int(np.sum(c_ss < mec))
    pct_in = round(100.0 * in_win / n_ss, 2)
    pct_sub = round(100.0 * sub_cnt / n_ss, 2)
    pct_supra = max(0.0, round(100.0 - pct_in - pct_sub, 2))

    alerts: list[str] = []
    if cmax_ss > mtc:
        alerts.append("toxicity_risk_cmax_exceeds_mtc")
    if cmin_ss < mec:
        alerts.append("subtherapeutic_trough_below_mec")
    if not alerts:
        alerts.append("within_therapeutic_window")

    summary_line = (
        f"{compartments}-Comp {route} | {dose_mg:.0f} mg q{interval_hr:.1f}h x{n_doses} | "
        f"t1/2={t_half_elim:.2f}h | Css=[{cmin_ss:.2f}, {cmax_ss:.2f}] mg/L | In-Window={pct_in:.1f}%"
    )
    pkpd_svg = _render_pkpd_svg(times, conc, effect, mec, mtc, emax, dose_times, drug_name, summary_line)

    # Compact sampled trajectory for JSON consumers
    sample_step = max(1, len(times) // 60)
    sampled = [
        {
            "t_hr": round(float(times[i]), 3),
            "c_mg_l": round(float(conc[i]), 4),
            "effect": round(float(effect[i]), 3),
        }
        for i in range(0, len(times), sample_step)
    ]

    return {
        "mode": "pkpd_dosing",
        "educational_engineering_simulation_not_medical_advice": True,
        "drug_name": drug_name,
        "regimen": {
            "compartments": compartments,
            "route": route,
            "dose_mg": dose_mg,
            "interval_hr": interval_hr,
            "n_doses": n_doses,
            "ka_1_hr": ka,
            "ke_1_hr": round(ke, 8),
            "vd_l": vd_l,
            "bioavailability": bioavail,
            "k12_1_hr": k12,
            "k21_1_hr": k21,
            "dt_hr": round(dt, 5),
        },
        "pk_metrics": {
            "half_life_elim_hr": round(t_half_elim, 6),
            "half_life_alpha_hr": round(t_half_alpha, 6),
            "half_life_beta_terminal_hr": round(t_half_beta, 6),
            "clearance_l_hr": round(ke * vd_l, 4),
            "first_dose_cmax_mg_l": round(cmax_1, 4),
            "first_dose_cmin_mg_l": round(cmin_1, 4),
            "first_dose_auc_mg_hr_l": round(auc_1, 4),
            "steady_state_cmax_mg_l": round(cmax_ss, 4),
            "steady_state_cmin_mg_l": round(cmin_ss, 4),
            "steady_state_cavg_mg_l": round(cavg_ss, 4),
            "steady_state_auc_tau_mg_hr_l": round(auc_ss, 4),
            "accumulation_ratio_r_acc": round(r_acc, 4),
            "mass_balance_rel_error": round(mass_balance_rel_err, 9),
        },
        "pd_and_therapeutic_window": {
            "emax": emax,
            "ec50_mg_l": ec50,
            "hill_n": hill_n,
            "mec_mg_l": mec,
            "mtc_mg_l": mtc,
            "steady_state_peak_effect": round(float(np.max(e_ss)), 3),
            "steady_state_trough_effect": round(float(np.min(e_ss)), 3),
            "time_in_window_pct": pct_in,
            "time_subtherapeutic_pct": pct_sub,
            "time_supratherapeutic_pct": pct_supra,
            "alerts": alerts,
        },
        "sampled_profile": sampled,
        "pkpd_svg": pkpd_svg,
        "svg_valid_xml": True,
    }


def _action_analyze_biomedical_device_and_pkpd(params: dict[str, Any]) -> dict[str, Any]:
    mode = params.get("mode", "implant_mechanics")
    if mode == "implant_mechanics":
        return _compute_implant_mechanics(params)
    if mode == "pkpd_dosing":
        return _compute_pkpd_dosing(params)
    if mode == "combined":
        imp_p = params.get("implant_params", {})
        pk_p = params.get("pkpd_params", {})
        if not isinstance(imp_p, dict) or not isinstance(pk_p, dict):
            raise ValueError("combined mode requires implant_params and pkpd_params objects")
        return {
            "mode": "combined",
            "educational_engineering_simulation_not_medical_advice": True,
            "implant_mechanics": _compute_implant_mechanics(imp_p),
            "pkpd_dosing": _compute_pkpd_dosing(pk_p),
        }
    raise ValueError(f"Unknown biomedical mode {mode!r}. Valid: implant_mechanics, pkpd_dosing, combined")


# ---------------------------------------------------------------------------
# 7. Action 4: Unified What-If Material / System Swap Diff
# ---------------------------------------------------------------------------


def _delta_block(before: float, after: float, digits: int = 3) -> dict[str, float]:
    delta = after - before
    pct = (100.0 * delta / abs(before)) if abs(before) > 1e-12 else 0.0
    return {
        "before": round(before, digits),
        "after": round(after, digits),
        "delta": round(delta, digits),
        "pct_change": round(pct, 2),
    }


def _action_swap_arch_or_med_material_diff(params: dict[str, Any]) -> dict[str, Any]:
    domain = params.get("domain", "architecture")
    if domain == "architecture":
        changes = params.get("changes", {})
        if not isinstance(changes, dict):
            raise ValueError("changes must be a JSON object for architecture swap")
        # Support top-level shortcut keys like new_structural_system / new_wall_r_value
        merged_changes = dict(changes)
        for src_k, dst_k in (
            ("new_structural_system", "structural_system"),
            ("new_wall_r_value", "wall_r_value"),
            ("new_roof_r_value", "roof_r_value"),
            ("new_window_u_value_si", "window_u_value_si"),
            ("new_seismic_sdc", "seismic_sdc"),
            ("new_climate_zone", "climate_zone"),
            ("new_region", "region"),
        ):
            if src_k in params and dst_k not in merged_changes:
                merged_changes[dst_k] = params[src_k]
        if not merged_changes:
            raise ValueError("Provide at least one architectural change (e.g. changes={'structural_system': 'clt_mass_timber'})")

        base_in = params.get("project")
        if isinstance(base_in, dict) and "project_spec" in base_in:
            before_res = base_in
        else:
            base_params = params.get("baseline", {})
            if not isinstance(base_params, dict):
                raise ValueError("baseline must be a JSON object")
            before_res = _action_design_arch_bim_and_mep(base_params)

        after_params = copy.deepcopy(before_res["project_spec"])
        for k, v in merged_changes.items():
            if k == "edits":
                after_params["edits"] = v
            else:
                after_params[k] = v
        after_res = _action_design_arch_bim_and_mep(after_params)

        co2_b = before_res["embodied_carbon"]["total_co2_kg"]
        co2_a = after_res["embodied_carbon"]["total_co2_kg"]
        mass_b = before_res["structural_and_seismic"]["seismic_weight_kg"]
        mass_a = after_res["structural_and_seismic"]["seismic_weight_kg"]
        fos_b = before_res["structural_and_seismic"]["beam_strength_fos"]
        fos_a = after_res["structural_and_seismic"]["beam_strength_fos"]
        v_b = before_res["structural_and_seismic"]["seismic_base_shear_kn"]
        v_a = after_res["structural_and_seismic"]["seismic_base_shear_kn"]
        heat_b = before_res["thermal_and_energy"]["peak_heating_kw"]
        heat_a = after_res["thermal_and_energy"]["peak_heating_kw"]
        cool_b = before_res["thermal_and_energy"]["peak_cooling_kw"]
        cool_a = after_res["thermal_and_energy"]["peak_cooling_kw"]
        eui_b = before_res["thermal_and_energy"]["eui_kwh_m2_yr"]
        eui_a = after_res["thermal_and_energy"]["eui_kwh_m2_yr"]
        usd_b = before_res["csi_bom"]["total_usd"]
        usd_a = after_res["csi_bom"]["total_usd"]

        return {
            "domain": "architecture",
            "project_name": after_res["project_name"],
            "swap_description": f"{before_res['project_spec']['structural_system']} -> {after_res['project_spec']['structural_system']}",
            "applied_changes": merged_changes,
            "structural_fos_diff": _delta_block(fos_b, fos_a, 3),
            "building_mass_kg_diff": _delta_block(mass_b, mass_a, 1),
            "seismic_base_shear_kn_diff": _delta_block(v_b, v_a, 2),
            "embodied_co2_kg_diff": _delta_block(co2_b, co2_a, 2),
            "thermal_load_diff": {
                "peak_heating_kw": _delta_block(heat_b, heat_a, 2),
                "peak_cooling_kw": _delta_block(cool_b, cool_a, 2),
                "eui_kwh_m2_yr": _delta_block(eui_b, eui_a, 2),
            },
            "bom_cost_usd_diff": {
                **_delta_block(usd_b, usd_a, 2),
                "cost_per_sqft_before": before_res["csi_bom"]["cost_per_sqft"],
                "cost_per_sqft_after": after_res["csi_bom"]["cost_per_sqft"],
            },
            "compliance_diff": {
                "before_code_pass": before_res["code_compliance_ibc_ada"]["overall_code_pass"],
                "after_code_pass": after_res["code_compliance_ibc_ada"]["overall_code_pass"],
                "before_deflection_pass": before_res["structural_and_seismic"]["deflection_l360_pass"],
                "after_deflection_pass": after_res["structural_and_seismic"]["deflection_l360_pass"],
            },
            "carbon_reduced": co2_a < co2_b,
            "before_summary": {
                "structural_system": before_res["project_spec"]["structural_system"],
                "total_co2_kg": co2_b,
                "bom_total_usd": usd_b,
            },
            "after_summary": {
                "structural_system": after_res["project_spec"]["structural_system"],
                "total_co2_kg": co2_a,
                "bom_total_usd": usd_a,
            },
        }

    if domain in ("biomedical", "materials"):
        new_mat = params.get("new_material")
        if not isinstance(new_mat, str) or new_mat not in EXTENDED_MATERIALS_DB:
            raise ValueError(f"new_material {new_mat!r} invalid. Valid: {sorted(EXTENDED_MATERIALS_DB)}")
        base_imp = params.get("baseline", {})
        if not isinstance(base_imp, dict):
            raise ValueError("baseline must be a JSON object")
        before_params = dict(base_imp)
        for k in ("geometry", "material", "secondary_material", "dimensions_mm", "axial_load_n", "bending_moment_nm", "torsion_nm", "cycles_target", "stress_ratio_r", "quantity"):
            if k in params and k not in before_params:
                before_params[k] = params[k]
        before_res = _compute_implant_mechanics(before_params)

        after_params = copy.deepcopy(before_params)
        after_params["material"] = new_mat
        if "new_secondary_material" in params:
            after_params["secondary_material"] = params["new_secondary_material"]
        after_res = _compute_implant_mechanics(after_params)

        return {
            "domain": "biomedical",
            "educational_engineering_simulation_not_medical_advice": True,
            "geometry": before_res["geometry"],
            "swap_description": f"{before_res['material_id']} -> {after_res['material_id']}",
            "static_fos_diff": _delta_block(
                before_res["mechanics"]["static_safety_factor"],
                after_res["mechanics"]["static_safety_factor"],
                3,
            ),
            "fatigue_fos_diff": _delta_block(
                before_res["mechanics"]["goodman_fatigue_safety_factor"],
                after_res["mechanics"]["goodman_fatigue_safety_factor"],
                3,
            ),
            "mass_g_diff": _delta_block(before_res["mass_g"], after_res["mass_g"], 4),
            "embodied_co2_g_diff": _delta_block(before_res["embodied_co2_g"], after_res["embodied_co2_g"], 3),
            "stress_shielding_ratio_diff": {
                **_delta_block(
                    before_res["stress_shielding"]["stress_shielding_ratio"],
                    after_res["stress_shielding"]["stress_shielding_ratio"],
                    4,
                ),
                "improved_bone_match": (
                    abs(after_res["stress_shielding"]["implant_modulus_gpa"] - _CORTICAL_BONE_MODULUS_GPA)
                    < abs(before_res["stress_shielding"]["implant_modulus_gpa"] - _CORTICAL_BONE_MODULUS_GPA)
                ),
            },
            "mri_safety_diff": {
                "before": before_res["regulatory_and_safety_audit"]["mri_safe_class"],
                "after": after_res["regulatory_and_safety_audit"]["mri_safe_class"],
            },
            "biocompatibility_diff": {
                "before": before_res["regulatory_and_safety_audit"]["biocompatible_iso10993"],
                "after": after_res["regulatory_and_safety_audit"]["biocompatible_iso10993"],
            },
            "bom_cost_usd_diff": _delta_block(
                before_res["medical_bom"]["extended_usd"],
                after_res["medical_bom"]["extended_usd"],
                2,
            ),
        }

    raise ValueError(f"Unknown swap domain {domain!r}. Valid: architecture, biomedical, materials")


# ---------------------------------------------------------------------------
# 8. Action 5: 2D DXF Floorplan & Zero-CDN Interactive Offline HTML5 Studio
# ---------------------------------------------------------------------------


def _export_arch_dxf(arch_res: dict[str, Any]) -> str:
    """Export clean R12/AC1009 2D DXF architectural floorplans separated by story layer."""
    lines = [
        "0", "SECTION", "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    for r in arch_res["rooms"]:
        s = int(r["story"])
        layer_wall = f"WALLS_S{s}"
        layer_txt = f"ROOMS_S{s}"
        x0, y0 = float(r["x_m"]), float(r["y_m"])
        x1, y1 = x0 + float(r["width_m"]), y0 + float(r["depth_m"])
        segs = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
        for (ax, ay), (bx, by) in segs:
            lines.extend([
                "0", "LINE", "8", layer_wall,
                "10", f"{ax:.4f}", "20", f"{ay:.4f}", "30", "0.0",
                "11", f"{bx:.4f}", "21", f"{by:.4f}", "31", "0.0",
            ])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        safe_lbl = re.sub(r"[^A-Za-z0-9 _.-]", "", str(r["id"]))[:48]
        lines.extend([
            "0", "TEXT", "8", layer_txt,
            "10", f"{cx:.4f}", "20", f"{cy:.4f}", "30", "0.0",
            "40", "0.35", "1", safe_lbl,
        ])
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines) + "\n"


def _render_arch_html_studio(arch_res: dict[str, Any]) -> str:
    title_esc = html.escape(str(arch_res["project_name"]), quote=True)
    sys_esc = html.escape(str(arch_res["structural_and_seismic"]["system_display_name"]), quote=True)

    # Pre-render XSS-escaped CSI BOM table rows
    bom_rows: list[str] = []
    for item in arch_res["csi_bom"]["line_items"]:
        div_e = html.escape(str(item["csi_division"]), quote=True)
        ttl_e = html.escape(str(item["title"]), quote=True)
        unit_e = html.escape(str(item["unit"]), quote=True)
        sup_e = html.escape(str(item["primary_supplier"]), quote=True)
        url_e = html.escape(str(item["supplier_reference_url"]), quote=True)
        bom_rows.append(
            f"<tr><td>{div_e}</td><td>{ttl_e}</td><td>{item['quantity']:.1f} {unit_e}</td>"
            f"<td>${item['unit_usd']:,.2f}</td><td>${item['extended_usd']:,.2f}</td>"
            f'<td><a href="{url_e}" target="_blank" rel="noopener noreferrer">{sup_e}</a></td></tr>'
        )
    bom_tbody = "\n".join(bom_rows)

    # Pre-render embodied carbon bars
    carb_map = arch_res["embodied_carbon"]["system_comparison_kgco2e"]
    max_carb = max(max(carb_map.values()), 1.0)
    carb_bars: list[str] = []
    for sk, val in carb_map.items():
        pct = min(100.0, 100.0 * val / max_carb)
        is_sel = sk == arch_res["embodied_carbon"]["selected_system"]
        bar_col = "#22C55E" if sk in ("clt_mass_timber", "wood_frame") else "#F59E0B"
        sk_e = html.escape(sk, quote=True)
        carb_bars.append(
            f'<div class="cbar-row"><div class="cbar-lbl">{"* " if is_sel else ""}{sk_e}'
            f'<span>{val:,.0f} kgCO2e</span></div>'
            f'<div class="cbar-bg"><div class="cbar-fill" style="width:{pct:.1f}%;background:{bar_col};"></div></div></div>'
        )
    carb_html = "\n".join(carb_bars)

    studio_data = {
        "project_name": arch_res["project_name"],
        "stories": arch_res["geometry_summary"]["stories"],
        "structural_system": arch_res["project_spec"]["structural_system"],
        "seismic_forces": arch_res["structural_and_seismic"]["story_lateral_forces"],
        "rooms": arch_res["rooms"],
        "bom_csv": arch_res["csi_bom"]["bom_csv"],
    }
    safe_json = _safe_json_for_script_tag(studio_data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ExoCore Architecture &amp; BIM Studio — {title_esc}</title>
<style>
  :root {{ --bg:#0b1120; --panel:#111827; --card:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; overflow:hidden; display:grid; grid-template-columns:1fr 430px; }}
  #vp {{ display:flex; flex-direction:column; height:100vh; position:relative; }}
  #bar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:10px 14px; background:var(--panel); border-bottom:1px solid var(--border); font-size:12.5px; }}
  #bar strong {{ color:var(--accent); }}
  .ctrl {{ display:flex; align-items:center; gap:6px; background:var(--card); border:1px solid var(--border); padding:4px 8px; border-radius:6px; }}
  button, select {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:5px; padding:4px 8px; cursor:pointer; font-size:12px; }}
  button:hover, select:hover {{ border-color:var(--accent); }}
  #canvas3d {{ flex:1; width:100%; display:block; cursor:grab; background:radial-gradient(circle at 50% 45%,#172540 0%,#090e1a 100%); }}
  #canvas3d:active {{ cursor:grabbing; }}
  #hud {{ position:absolute; left:14px; bottom:14px; background:rgba(17,24,39,0.9); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:12px; pointer-events:none; }}
  #side {{ background:var(--panel); border-left:1px solid var(--border); overflow-y:auto; padding:12px; display:flex; flex-direction:column; gap:10px; font-size:12px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .card h3 {{ margin:0 0 8px 0; font-size:13px; color:var(--accent); display:flex; justify-content:space-between; align-items:center; }}
  .kpis {{ display:grid; grid-template-columns:repeat(2,1fr); gap:6px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:6px; padding:6px 8px; }}
  .kpi .l {{ font-size:10.5px; color:var(--muted); }}
  .kpi .v {{ font-size:14px; font-weight:700; margin-top:2px; }}
  .cbar-row {{ margin-bottom:6px; }}
  .cbar-lbl {{ display:flex; justify-content:space-between; font-size:11px; margin-bottom:2px; }}
  .cbar-bg {{ height:8px; background:#0f172a; border-radius:4px; overflow:hidden; }}
  .cbar-fill {{ height:100%; border-radius:4px; }}
  .rlist {{ max-height:140px; overflow-y:auto; display:flex; flex-direction:column; gap:4px; margin-top:6px; }}
  .rbtn {{ text-align:left; display:flex; justify-content:space-between; padding:5px 8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:11px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:4px; text-align:left; }}
  th {{ color:var(--muted); }}
  a {{ color:var(--accent); text-decoration:none; }}
  .badge-ok {{ color:var(--ok); font-weight:700; }}
  .badge-bad {{ color:var(--warn); font-weight:700; }}
</style>
</head>
<body>
<div id="vp">
  <div id="bar">
    <strong>EXOCORE BIM STUDIO</strong>
    <span>{title_esc}</span>
    <div class="ctrl">
      <label for="overlay-mode">Overlay</label>
      <select id="overlay-mode">
        <option value="arch">Architectural Occupancy</option>
        <option value="thermal">Thermal / Daylight Heatmap</option>
        <option value="seismic">Seismic Story Shear</option>
        <option value="wire">X-Ray Wireframe</option>
      </select>
    </div>
    <div class="ctrl">
      <label for="explode-slider">Story/Roof Explode</label>
      <input id="explode-slider" type="range" min="0" max="100" value="0">
      <span id="explode-val">0%</span>
    </div>
    <button id="btn-iso" type="button">Iso</button>
    <button id="btn-top" type="button">Plan</button>
    <button id="btn-front" type="button">Elev</button>
    <button id="btn-reset" type="button">Reset</button>
  </div>
  <canvas id="canvas3d"></canvas>
  <div id="hud">Drag: Orbit 3D | Wheel: Zoom | Click Room: Inspect | System: {sys_esc}</div>
</div>
<aside id="side">
  <div class="card">
    <h3>Building &amp; Code KPIs <span class="{'badge-ok' if arch_res['code_compliance_ibc_ada']['overall_code_pass'] else 'badge-bad'}">{'IBC/ADA PASS' if arch_res['code_compliance_ibc_ada']['overall_code_pass'] else 'REVIEW'}</span></h3>
    <div class="kpis">
      <div class="kpi"><div class="l">Gross Floor Area</div><div class="v">{arch_res['geometry_summary']['gross_floor_area_m2']:.0f} m&sup2; ({arch_res['geometry_summary']['gross_floor_area_sqft']:,.0f} sf)</div></div>
      <div class="kpi"><div class="l">HVAC Peak Cool / Heat</div><div class="v">{arch_res['thermal_and_energy']['peak_cooling_tons']:.1f} RT / {arch_res['thermal_and_energy']['peak_heating_kw']:.1f} kW</div></div>
      <div class="kpi"><div class="l">ASCE-7 Base Shear V</div><div class="v">{arch_res['structural_and_seismic']['seismic_base_shear_kn']:.1f} kN (FoS {arch_res['structural_and_seismic']['beam_strength_fos']:.2f}x)</div></div>
      <div class="kpi"><div class="l">Est. CSI BOM Total</div><div class="v">${arch_res['csi_bom']['total_usd']:,.0f} (${arch_res['csi_bom']['cost_per_sqft']:.0f}/sf)</div></div>
    </div>
  </div>
  <div class="card">
    <h3>Room Inspector (Click 3D or List)</h3>
    <div id="room-inspector" style="color:var(--muted);">Select a room to inspect area, Daylight Factor (DF%), HVAC CFM, and IBC/ADA egress.</div>
    <div class="rlist" id="room-list"></div>
  </div>
  <div class="card">
    <h3>Embodied Carbon Comparison</h3>
    {carb_html}
  </div>
  <div class="card">
    <h3>CSI MasterFormat Priced BOM <button id="btn-copy-csv" type="button">Copy CSV</button></h3>
    <div style="overflow-x:auto; max-height:240px;">
      <table>
        <thead><tr><th>Div</th><th>Scope</th><th>Qty</th><th>Unit</th><th>Total</th><th>Supplier</th></tr></thead>
        <tbody>{bom_tbody}</tbody>
      </table>
    </div>
  </div>
</aside>
<script>
(() => {{
  const data = {safe_json};
  const canvas = document.getElementById("canvas3d");
  const ctx = canvas.getContext("2d");
  let yaw = 0.68, pitch = 0.52, zoom = 1.0, explode = 0.0, mode = "arch", selectedId = null;
  let dragging = false, lx = 0, ly = 0, hitPolys = [];

  const occColors = {{
    office:"#38bdf8", lab:"#a855f7", classroom:"#22c55e", residential:"#f59e0b",
    retail:"#ec4899", assembly:"#14b8a6", corridor:"#64748b", storage:"#94a3b8", medical_clinic:"#06b6d4"
  }};

  const shearByStory = {{}};
  let maxShear = 1.0;
  for (const sf of data.seismic_forces) {{
    shearByStory[sf.story] = sf.lateral_force_kn;
    if (sf.lateral_force_kn > maxShear) maxShear = sf.lateral_force_kn;
  }}

  function escHtml(s) {{
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }}

  function selectRoom(rid) {{
    selectedId = rid;
    const r = data.rooms.find(x => x.id === rid);
    const el = document.getElementById("room-inspector");
    if (!r) return;
    el.innerHTML =
      "<strong>" + escHtml(r.name) + "</strong> (<code>" + escHtml(r.id) + "</code>, Story " + r.story + ")<br>" +
      "Area: <b>" + r.area_m2 + " m&sup2;</b> (" + r.width_m + "x" + r.depth_m + "x" + r.height_m + " m) | Occ: " + escHtml(r.occupancy) + " (" + r.occupant_load + " ppl)<br>" +
      "Daylight Factor: <b>" + r.daylight_factor_pct + "%</b> (" + escHtml(r.daylight_grade) + ") | HVAC Supply: <b>" + r.supply_cfm + " CFM</b><br>" +
      "Egress Travel: " + r.max_egress_travel_m + " m | Door: " + r.door_width_m + " m | ADA: <b style='color:" + (r.ada_compliant ? "#22c55e" : "#ef4444") + "'>" + (r.ada_compliant ? "PASS" : "FAIL") + "</b>";
    render();
  }}

  const rlist = document.getElementById("room-list");
  for (const r of data.rooms) {{
    const btn = document.createElement("button");
    btn.className = "rbtn";
    btn.type = "button";
    btn.innerHTML = "<span>S" + r.story + ": " + escHtml(r.name) + "</span><span>DF " + r.daylight_factor_pct + "% | " + r.supply_cfm + " CFM</span>";
    btn.addEventListener("click", () => selectRoom(r.id));
    rlist.appendChild(btn);
  }}

  function heatColor(t) {{
    const v = Math.max(0, Math.min(1, t));
    const r = Math.round(35 + 210 * v);
    const g = Math.round(180 - 120 * Math.abs(v - 0.45));
    const b = Math.round(235 - 195 * v);
    return "rgb(" + r + "," + g + "," + b + ")";
  }}

  // Compute scene centroid
  let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9, maxZ=0;
  for (const r of data.rooms) {{
    minX = Math.min(minX, r.x_m); maxX = Math.max(maxX, r.x_m + r.width_m);
    minY = Math.min(minY, r.y_m); maxY = Math.max(maxY, r.y_m + r.depth_m);
    maxZ = Math.max(maxZ, r.story * r.height_m);
  }}
  const cx = 0.5*(minX+maxX), cy = 0.5*(minY+maxY), cz = 0.5*maxZ;
  const span = Math.max(maxX-minX, maxY-minY, maxZ, 10.0);

  function proj(x, y, z, cw, ch) {{
    const px = x - cx, py = y - cy, pz = z - cz;
    const cyw = Math.cos(yaw), syw = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const rx = px*cyw - py*syw;
    const ry = px*syw + py*cyw;
    const ry2 = ry*cp - pz*sp;
    const rz2 = ry*sp + pz*cp;
    const scale = (Math.min(cw, ch) * 0.62 / span) * zoom;
    return [cw*0.5 + rx*scale, ch*0.52 - rz2*scale, ry2];
  }}

  function render() {{
    const dpr = window.devicePixelRatio || 1;
    const cw = canvas.clientWidth || 800, ch = canvas.clientHeight || 600;
    canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const faces = [];
    for (const r of data.rooms) {{
      const z0 = (r.story - 1) * r.height_m + (r.story - 1) * explode * 3.5;
      const z1 = z0 + r.height_m;
      const x0 = r.x_m, x1 = r.x_m + r.width_m, y0 = r.y_m, y1 = r.y_m + r.depth_m;
      let fill = occColors[r.occupancy] || "#38bdf8";
      if (mode === "thermal") fill = heatColor(r.supply_cfm / 1800.0);
      else if (mode === "seismic") fill = heatColor((shearByStory[r.story] || 0) / maxShear);
      if (selectedId === r.id) fill = "#facc15";

      const pts3 = [
        [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
        [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]
      ];
      const p2 = pts3.map(p => proj(p[0],p[1],p[2],cw,ch));
      const quads = [
        [[4,5,6,7], 1.0], [[0,1,5,4], 0.78], [[1,2,6,5], 0.68],
        [[2,3,7,6], 0.72], [[3,0,4,7], 0.85], [[0,3,2,1], 0.55]
      ];
      for (const [q, shade] of quads) {{
        const depth = q.reduce((a,i)=>a+p2[i][2],0)/4.0;
        faces.push({{ rid: r.id, pts: q.map(i=>p2[i]), depth, fill, shade }});
      }}
    }}
    // Floating translucent roof cap lifted further by explode slider
    const roofZ = data.stories * 3.4 + data.stories * explode * 3.5 + explode * 3.0;
    const rp = [
      proj(minX-0.3, minY-0.3, roofZ, cw, ch),
      proj(maxX+0.3, minY-0.3, roofZ, cw, ch),
      proj(maxX+0.3, maxY+0.3, roofZ, cw, ch),
      proj(minX-0.3, maxY+0.3, roofZ, cw, ch)
    ];
    faces.push({{ rid: null, pts: rp, depth: rp.reduce((a,p)=>a+p[2],0)/4.0 - 0.1, fill: "#1e293b", shade: 0.9, isRoof: true }});

    faces.sort((a,b) => a.depth - b.depth);
    hitPolys = [];
    for (const f of faces) {{
      ctx.beginPath();
      ctx.moveTo(f.pts[0][0], f.pts[0][1]);
      for (let i=1; i<f.pts.length; i++) ctx.lineTo(f.pts[i][0], f.pts[i][1]);
      ctx.closePath();
      if (mode === "wire") {{
        ctx.strokeStyle = f.rid === selectedId ? "#facc15" : "#38bdf8";
        ctx.lineWidth = f.rid === selectedId ? 2.0 : 1.0;
        ctx.stroke();
      }} else {{
        ctx.globalAlpha = f.isRoof ? 0.42 : (0.65 + 0.25 * f.shade);
        ctx.fillStyle = f.fill;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = f.rid === selectedId ? "#ffffff" : "#0f172a";
        ctx.lineWidth = f.rid === selectedId ? 2.0 : 1.0;
        ctx.stroke();
      }}
      if (f.rid) hitPolys.push(f);
    }}
  }}

  function pointInPoly(px, py, pts) {{
    let inside = false;
    for (let i=0, j=pts.length-1; i<pts.length; j=i++) {{
      const xi=pts[i][0], yi=pts[i][1], xj=pts[j][0], yj=pts[j][1];
      if (((yi>py)!==(yj>py)) && (px < (xj-xi)*(py-yi)/((yj-yi)||1e-9)+xi)) inside = !inside;
    }}
    return inside;
  }}

  canvas.addEventListener("mousedown", e => {{ dragging=true; lx=e.clientX; ly=e.clientY; }});
  window.addEventListener("mouseup", () => {{ dragging=false; }});
  window.addEventListener("mousemove", e => {{
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.01;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.01));
    lx = e.clientX; ly = e.clientY;
    render();
  }});
  canvas.addEventListener("wheel", e => {{ e.preventDefault(); zoom = Math.max(0.35, Math.min(3.5, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); render(); }}, {{passive:false}});
  canvas.addEventListener("click", e => {{
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    for (let i = hitPolys.length - 1; i >= 0; i--) {{
      if (pointInPoly(mx, my, hitPolys[i].pts)) {{ selectRoom(hitPolys[i].rid); break; }}
    }}
  }});

  document.getElementById("overlay-mode").addEventListener("change", e => {{ mode = e.target.value; render(); }});
  document.getElementById("explode-slider").addEventListener("input", e => {{
    explode = Number(e.target.value)/100.0;
    document.getElementById("explode-val").textContent = e.target.value + "%";
    render();
  }});
  document.getElementById("btn-iso").addEventListener("click", () => {{ yaw=0.68; pitch=0.52; render(); }});
  document.getElementById("btn-top").addEventListener("click", () => {{ yaw=0.0; pitch=1.45; render(); }});
  document.getElementById("btn-front").addEventListener("click", () => {{ yaw=0.0; pitch=0.05; render(); }});
  document.getElementById("btn-reset").addEventListener("click", () => {{
    yaw=0.68; pitch=0.52; zoom=1.0; explode=0.0;
    document.getElementById("explode-slider").value="0";
    document.getElementById("explode-val").textContent="0%";
    render();
  }});
  document.getElementById("btn-copy-csv").addEventListener("click", e => {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(data.bom_csv).then(() => {{ e.target.textContent="Copied!"; setTimeout(()=>{{e.target.textContent="Copy CSV";}},1500); }});
    }}
  }});
  window.addEventListener("resize", render);
  render();
}})();
</script>
</body>
</html>
"""


def _render_materials_bio_html_studio(
    title: str,
    ashby_res: dict[str, Any],
    implant_res: dict[str, Any],
    pkpd_res: dict[str, Any],
) -> str:
    title_esc = html.escape(title, quote=True)
    mri_colors = {"MR_Safe": "#22c55e", "MR_Conditional": "#f59e0b", "MR_Unsafe": "#ef4444"}

    mat_rows: list[str] = []
    for item in ashby_res["all_ranked_candidates"][:20]:
        mid_e = html.escape(item["material_id"], quote=True)
        name_e = html.escape(item["display_name"], quote=True)
        mri_c = item["mri_safe_class"]
        mri_badge = f'<span class="badge" style="background:{mri_colors.get(mri_c, "#64748b")};">{html.escape(mri_c, quote=True)}</span>'
        bio_badge = (
            '<span class="badge" style="background:#16a34a;">ISO-10993</span>'
            if item["biocompatible_iso10993"]
            else '<span class="badge" style="background:#475569;">Industrial</span>'
        )
        mat_rows.append(
            f'<tr data-bio="{"1" if item["biocompatible_iso10993"] else "0"}" data-mri="{html.escape(mri_c, quote=True)}">'
            f"<td>#{item['rank']}</td><td><code>{mid_e}</code><br><small>{name_e}</small></td>"
            f"<td>{item['density_kg_m3']:.0f}</td><td>{item['youngs_modulus_gpa']:.2f}</td>"
            f"<td>{item['yield_or_fracture_mpa']:.1f}</td><td>${item['cost_usd_per_kg']:.2f}</td>"
            f"<td>{bio_badge} {mri_badge}</td><td>{'Pareto' if item['pareto_optimal'] else '-'}</td></tr>"
        )
    mat_tbody = "\n".join(mat_rows)

    imp_bom = implant_res["medical_bom"]
    sup_url_e = html.escape(str(imp_bom["supplier_reference_url"]), quote=True)
    sup_name_e = html.escape(str(imp_bom["primary_supplier"]), quote=True)
    imp_mat_e = html.escape(str(implant_res["material_display_name"]), quote=True)
    imp_geom_e = html.escape(str(implant_res["geometry"]), quote=True)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ExoCore Materials &amp; Biomedical Studio — {title_esc}</title>
<style>
  :root {{ --bg:#0b1120; --panel:#111827; --card:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:16px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }}
  .notice {{ background:#451a03; border:1px solid #f59e0b; color:#fde68a; border-radius:8px; padding:8px 12px; font-size:12px; margin-bottom:14px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; margin-bottom:14px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .card h2 {{ margin:0 0 10px 0; font-size:14px; color:var(--accent); }}
  .svg-wrap svg {{ width:100%; height:auto; display:block; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:8px; margin-bottom:10px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:6px; padding:8px; }}
  .kpi .l {{ font-size:11px; color:var(--muted); }}
  .kpi .v {{ font-size:15px; font-weight:700; margin-top:2px; }}
  .filters {{ display:flex; gap:10px; align-items:center; margin-bottom:8px; font-size:12px; }}
  select, input {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:5px; padding:4px 8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:6px 5px; text-align:left; }}
  th {{ color:var(--muted); }}
  .badge {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:10px; font-weight:700; color:#0b1120; }}
  a {{ color:var(--accent); text-decoration:none; }}
</style>
</head>
<body>
<header>
  <div><strong style="color:var(--accent);font-size:16px;">EXOCORE MATERIALS &amp; BIOMEDICAL STUDIO</strong> — {title_esc}</div>
  <div style="font-size:12px;color:var(--muted);">100% Offline Zero-CDN Interactive Report</div>
</header>
<div class="notice"><strong>Educational Engineering Simulation — Not Medical Advice.</strong> All implant mechanics and PK/PD outputs are deterministic educational engineering models.</div>
<div class="grid2">
  <div class="card">
    <h2>Ashby Performance-Index &amp; Pareto Frontier</h2>
    <div class="svg-wrap">{ashby_res['ashby_svg']}</div>
  </div>
  <div class="card">
    <h2>Multi-Compartment PK/PD Concentration &amp; Hill Emax Curve</h2>
    <div class="svg-wrap">{pkpd_res['pkpd_svg']}</div>
  </div>
</div>
<div class="grid2">
  <div class="card">
    <h2>Biomedical Implant Mechanics &amp; BOM ({imp_geom_e} — {imp_mat_e})</h2>
    <div class="kpis">
      <div class="kpi"><div class="l">Peak von Mises</div><div class="v">{implant_res['mechanics']['peak_von_mises_mpa']:.1f} MPa</div></div>
      <div class="kpi"><div class="l">Goodman Fatigue FoS</div><div class="v">{implant_res['mechanics']['goodman_fatigue_safety_factor']:.2f}x</div></div>
      <div class="kpi"><div class="l">Stress Shielding E/E_bone</div><div class="v">{implant_res['stress_shielding']['stress_shielding_ratio']:.2f}x ({html.escape(implant_res['stress_shielding']['risk_tier'], quote=True)})</div></div>
      <div class="kpi"><div class="l">MRI / ISO-10993</div><div class="v">{html.escape(implant_res['regulatory_and_safety_audit']['mri_safe_class'], quote=True)}</div></div>
    </div>
    <table>
      <thead><tr><th>Cost Element</th><th>USD</th><th>Pricing Mode</th><th>Reference Supplier</th></tr></thead>
      <tbody>
        <tr><td>Implant-Grade Raw Stock</td><td>${imp_bom['raw_stock_usd']:,.2f}</td><td>offline_reference_catalog</td><td><a href="{sup_url_e}" target="_blank" rel="noopener noreferrer">{sup_name_e}</a></td></tr>
        <tr><td>Precision CNC / Finishing</td><td>${imp_bom['precision_fabrication_usd']:,.2f}</td><td>offline_reference_catalog</td><td>ISO-13485 Job Shop</td></tr>
        <tr><td>Cleanroom Packaging &amp; Sterilization</td><td>${imp_bom['iso13485_cleanroom_sterilization_usd']:,.2f}</td><td>offline_reference_catalog</td><td>EtO / Gamma Validation</td></tr>
        <tr><td><strong>Unit / Extended Total (Qty {imp_bom['quantity']})</strong></td><td><strong>${imp_bom['unit_usd']:,.2f} / ${imp_bom['extended_usd']:,.2f}</strong></td><td>offline_reference_catalog</td><td>0 Network Calls</td></tr>
      </tbody>
    </table>
  </div>
  <div class="card">
    <h2>Ranked Materials Matrix (ISO-10993 &amp; ASTM F2503 MRI Badges)</h2>
    <div class="filters">
      <label><input type="checkbox" id="flt-bio"> ISO-10993 Biocompatible Only</label>
      <label>MRI Class:
        <select id="flt-mri">
          <option value="all">All</option>
          <option value="MR_Safe">MR_Safe</option>
          <option value="MR_Conditional">MR_Conditional</option>
          <option value="MR_Unsafe">MR_Unsafe</option>
        </select>
      </label>
    </div>
    <div style="overflow-x:auto; max-height:320px;">
      <table>
        <thead><tr><th>Rank</th><th>Material</th><th>kg/m&sup3;</th><th>E (GPa)</th><th>Yield (MPa)</th><th>USD/kg</th><th>Badges</th><th>Pareto</th></tr></thead>
        <tbody id="mat-tbody">{mat_tbody}</tbody>
      </table>
    </div>
  </div>
</div>
<script>
(() => {{
  const cbBio = document.getElementById("flt-bio");
  const selMri = document.getElementById("flt-mri");
  const rows = Array.from(document.querySelectorAll("#mat-tbody tr"));
  function applyFilters() {{
    const onlyBio = cbBio.checked;
    const mri = selMri.value;
    for (const tr of rows) {{
      const okBio = !onlyBio || tr.dataset.bio === "1";
      const okMri = mri === "all" || tr.dataset.mri === mri;
      tr.style.display = (okBio && okMri) ? "" : "none";
    }}
  }}
  cbBio.addEventListener("change", applyFilters);
  selMri.addEventListener("change", applyFilters);
}})();
</script>
</body>
</html>
"""


def _verify_html_zero_cdn(html_str: str) -> bool:
    return (
        re.search(r"<script[^>]+src\s*=", html_str, re.IGNORECASE) is None
        and re.search(r"<link[^>]+href\s*=", html_str, re.IGNORECASE) is None
        and "@import" not in html_str
    )


def _action_export_multidomain_interactive_studio(params: dict[str, Any]) -> dict[str, Any]:
    studio_mode = params.get("studio_mode", "architecture")
    if studio_mode not in ("architecture", "materials_biomedical", "unified"):
        raise ValueError(f"Unknown studio_mode {studio_mode!r}. Valid: architecture, materials_biomedical, unified")

    include_dxf = _req_bool(params.get("include_dxf", True), "include_dxf")
    exports: dict[str, str] = {}

    if studio_mode in ("architecture", "unified"):
        arch_in = params.get("architecture_result")
        if isinstance(arch_in, dict) and "rooms" in arch_in and "csi_bom" in arch_in:
            arch_res = arch_in
        else:
            arch_params = params.get("architecture_params", {})
            if not isinstance(arch_params, dict):
                raise ValueError("architecture_params must be a JSON object")
            if "project_name" in params and "project_name" not in arch_params:
                arch_params = {**arch_params, "project_name": params["project_name"]}
            arch_res = _action_design_arch_bim_and_mep(arch_params)
        arch_html = _render_arch_html_studio(arch_res)
        if not _verify_html_zero_cdn(arch_html):
            raise ValueError("Generated architecture HTML failed zero-CDN audit")
        exports["architecture_html"] = arch_html
        if include_dxf:
            exports["floorplan_dxf"] = _export_arch_dxf(arch_res)

    if studio_mode in ("materials_biomedical", "unified"):
        title = _req_str(params.get("title", "Ashby + Biomedical Device & PK/PD Studio"), "title", max_len=140)
        ashby_in = params.get("ashby_result")
        if isinstance(ashby_in, dict) and "ashby_svg" in ashby_in and "all_ranked_candidates" in ashby_in:
            ashby_res = ashby_in
        else:
            ashby_params = params.get("ashby_params", {"performance_index": "bio_implant_modulus_match", "require_biocompatible": True})
            if not isinstance(ashby_params, dict):
                raise ValueError("ashby_params must be a JSON object")
            ashby_res = _action_run_ashby_materials_selection(ashby_params)

        imp_in = params.get("implant_result")
        if isinstance(imp_in, dict) and "mechanics" in imp_in and "medical_bom" in imp_in:
            imp_res = imp_in
        else:
            imp_params = params.get("implant_params", {"geometry": "bone_plate", "material": "ti_6al_4v_eli"})
            if not isinstance(imp_params, dict):
                raise ValueError("implant_params must be a JSON object")
            imp_res = _compute_implant_mechanics(imp_params)

        pk_in = params.get("pkpd_result")
        if isinstance(pk_in, dict) and "pkpd_svg" in pk_in:
            pk_res = pk_in
        else:
            pk_params = params.get("pkpd_params", {"compartments": 2, "route": "oral"})
            if not isinstance(pk_params, dict):
                raise ValueError("pkpd_params must be a JSON object")
            pk_res = _compute_pkpd_dosing(pk_params)

        bio_html = _render_materials_bio_html_studio(title, ashby_res, imp_res, pk_res)
        if not _verify_html_zero_cdn(bio_html):
            raise ValueError("Generated materials/biomedical HTML failed zero-CDN audit")
        exports["materials_biomedical_html"] = bio_html

    byte_sizes = {k: len(v.encode("utf-8")) for k, v in exports.items()}
    return {
        "studio_mode": studio_mode,
        "formats_exported": sorted(exports.keys()),
        "security_audit": {
            "zero_external_cdn": True,
            "xss_escaped": True,
            "external_network_calls_made": 0,
        },
        "byte_sizes": byte_sizes,
        "exports": exports,
    }


# ---------------------------------------------------------------------------
# 9. Action 6: Non-Vacuous Self-Certification Suite
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    """Certify Architecture/BIM/MEP, Ashby selection, Biomedical/PKPD, swaps, DXF & zero-CDN HTML."""
    # 1. Architecture/BIM/MEP: 2-story mixed-use office/lab building + edits + steel -> CLT carbon swap
    arch_steel = _action_design_arch_bim_and_mep({
        "project_name": "ExoCore_MixedUse_Lab_HQ",
        "stories": 2,
        "structural_system": "steel_frame",
        "seismic_sdc": "D",
        "climate_zone": 5,
        "wall_r_value": 24.0,
        "roof_r_value": 42.0,
        "edits": [
            {"op": "resize_room", "room_id": "office_open", "width_m": 10.0, "depth_m": 8.0},
            {"op": "move_room", "room_id": "wet_lab", "x_m": 10.0, "y_m": 0.0},
        ],
    })
    swap_clt = _action_swap_arch_or_med_material_diff({
        "domain": "architecture",
        "project": arch_steel,
        "changes": {"structural_system": "clt_mass_timber"},
    })
    co2_steel = swap_clt["embodied_co2_kg_diff"]["before"]
    co2_clt = swap_clt["embodied_co2_kg_diff"]["after"]
    arch_ok = (
        arch_steel["geometry_summary"]["stories"] == 2
        and arch_steel["geometry_summary"]["gross_floor_area_m2"] > 400.0
        and arch_steel["geometry_summary"]["overlap_free"] is True
        and arch_steel["thermal_and_energy"]["envelope_ua_w_k"] > 0.0
        and arch_steel["thermal_and_energy"]["peak_cooling_tons"] > 0.0
        and arch_steel["thermal_and_energy"]["average_daylight_factor_pct"] > 0.5
        and arch_steel["code_compliance_ibc_ada"]["overall_code_pass"] is True
        and arch_steel["structural_and_seismic"]["seismic_base_shear_kn"] > 0.0
        and arch_steel["structural_and_seismic"]["deflection_l360_pass"] is True
        and arch_steel["mep_sizing"]["trunk_duct_velocity_pass"] is True
        and arch_steel["mep_sizing"]["trunk_duct_velocity_m_s"] <= 4.5
        and arch_steel["csi_bom"]["pricing_mode"] == "offline_reference_catalog"
        and len(arch_steel["csi_bom"]["line_items"]) == 9
        and co2_clt < co2_steel
        and swap_clt["building_mass_kg_diff"]["after"] < swap_clt["building_mass_kg_diff"]["before"]
    )

    # 2. Ashby Materials Selection: stiff_light_beam + bio_implant_modulus_match
    ashby_beam = _action_run_ashby_materials_selection({
        "performance_index": "stiff_light_beam",
        "min_yield_mpa": 150.0,
    })
    rank_map_beam = {c["material_id"]: c["rank"] for c in ashby_beam["all_ranked_candidates"]}
    ET.fromstring(ashby_beam["ashby_svg"])
    ashby_beam_ok = (
        rank_map_beam["cfrp_quasi_iso"] < rank_map_beam["a992_structural_steel"]
        and rank_map_beam["6061_t6_al"] < rank_map_beam["a992_structural_steel"]
        and rank_map_beam["ti_6al_4v_eli"] < rank_map_beam["a992_structural_steel"]
        and rank_map_beam["ti_6al_4v_eli"] < rank_map_beam["304_ss"]
        and len(ashby_beam["pareto_frontier_ids"]) >= 2
    )

    ashby_bio = _action_run_ashby_materials_selection({
        "performance_index": "bio_implant_modulus_match",
        "require_biocompatible": True,
        "min_yield_mpa": 75.0,
    })
    rank_map_bio = {c["material_id"]: c["rank"] for c in ashby_bio["all_ranked_candidates"]}
    ET.fromstring(ashby_bio["ashby_svg"])
    ashby_bio_ok = (
        all(c["biocompatible_iso10993"] is True for c in ashby_bio["all_ranked_candidates"])
        and "a992_structural_steel" not in rank_map_bio
        and "6061_t6_al" not in rank_map_bio
        and rank_map_bio["peek_optima"] <= 3
        and rank_map_bio["ti_6al_4v_eli"] <= 3
        and rank_map_bio["peek_optima"] < rank_map_bio["316lvm_implant_ss"]
        and rank_map_bio["ti_6al_4v_eli"] < rank_map_bio["316lvm_implant_ss"]
    )

    # 3. Biomedical Implant Mechanics & Swap (PEEK vs Ti-6Al-4V ELI vs 316LVM)
    imp_peek = _action_analyze_biomedical_device_and_pkpd({
        "mode": "implant_mechanics",
        "geometry": "bone_plate",
        "material": "peek_optima",
        "axial_load_n": 600.0,
        "bending_moment_nm": 2.5,
        "cycles_target": 1e7,
    })
    imp_ti = _action_analyze_biomedical_device_and_pkpd({
        "mode": "implant_mechanics",
        "geometry": "bone_plate",
        "material": "ti_6al_4v_eli",
        "axial_load_n": 600.0,
        "bending_moment_nm": 2.5,
        "cycles_target": 1e7,
    })
    imp_ss = _action_analyze_biomedical_device_and_pkpd({
        "mode": "implant_mechanics",
        "geometry": "bone_plate",
        "material": "316lvm_implant_ss",
        "axial_load_n": 600.0,
        "bending_moment_nm": 2.5,
        "cycles_target": 1e7,
    })
    swap_bio = _action_swap_arch_or_med_material_diff({
        "domain": "biomedical",
        "geometry": "bone_plate",
        "material": "316lvm_implant_ss",
        "new_material": "ti_6al_4v_eli",
        "axial_load_n": 600.0,
        "bending_moment_nm": 2.5,
    })
    ss_peek = imp_peek["stress_shielding"]["stress_shielding_ratio"]
    ss_ti = imp_ti["stress_shielding"]["stress_shielding_ratio"]
    ss_316 = imp_ss["stress_shielding"]["stress_shielding_ratio"]
    implant_ok = (
        imp_ti["educational_engineering_simulation_not_medical_advice"] is True
        and ss_peek < ss_ti < ss_316
        and imp_peek["regulatory_and_safety_audit"]["mri_safe_class"] == "MR_Safe"
        and imp_ti["regulatory_and_safety_audit"]["mri_safe_class"] == "MR_Conditional"
        and imp_ti["mechanics"]["goodman_fatigue_safety_factor"] > 1.0
        and swap_bio["stress_shielding_ratio_diff"]["improved_bone_match"] is True
        and swap_bio["mass_g_diff"]["after"] < swap_bio["mass_g_diff"]["before"]
    )

    # 4. 2-Compartment PK/PD Simulation
    ke_test = math.log(2.0) / 8.0  # exact t1/2 = 8.0 hours
    pkpd = _action_analyze_biomedical_device_and_pkpd({
        "mode": "pkpd_dosing",
        "drug_name": "Cert_Oral_Compound",
        "compartments": 2,
        "route": "oral",
        "dose_mg": 500.0,
        "interval_hr": 8.0,
        "n_doses": 12,
        "ka_1_hr": 1.4,
        "ke_1_hr": ke_test,
        "vd_l": 45.0,
        "bioavailability": 0.85,
        "k12_1_hr": 0.12,
        "k21_1_hr": 0.08,
        "mec_mg_l": 4.0,
        "mtc_mg_l": 24.0,
    })
    ET.fromstring(pkpd["pkpd_svg"])
    t_half_err = abs(pkpd["pk_metrics"]["half_life_elim_hr"] - 8.0)
    win_sum = (
        pkpd["pd_and_therapeutic_window"]["time_in_window_pct"]
        + pkpd["pd_and_therapeutic_window"]["time_subtherapeutic_pct"]
        + pkpd["pd_and_therapeutic_window"]["time_supratherapeutic_pct"]
    )
    pkpd_ok = (
        pkpd["educational_engineering_simulation_not_medical_advice"] is True
        and t_half_err < 1e-5
        and pkpd["pk_metrics"]["accumulation_ratio_r_acc"] > 1.1
        and pkpd["pk_metrics"]["steady_state_cmax_mg_l"] > pkpd["pk_metrics"]["first_dose_cmax_mg_l"]
        and pkpd["pk_metrics"]["mass_balance_rel_error"] < 1e-4
        and abs(win_sum - 100.0) < 0.05
    )

    # 5. Interactive Zero-CDN HTML5 Architecture Studio + DXF + Materials/Bio Studio + XSS Escaping
    xss_probe_name = 'MedLab <script>alert("xss")</script> Tower'
    arch_xss = _action_design_arch_bim_and_mep({
        "project_name": xss_probe_name,
        "stories": 2,
        "structural_system": "clt_mass_timber",
    })
    exp_unified = _action_export_multidomain_interactive_studio({
        "studio_mode": "unified",
        "title": xss_probe_name,
        "architecture_result": arch_xss,
        "ashby_result": ashby_bio,
        "implant_result": imp_ti,
        "pkpd_result": pkpd,
        "include_dxf": True,
    })
    arch_html = exp_unified["exports"]["architecture_html"]
    bio_html = exp_unified["exports"]["materials_biomedical_html"]
    dxf_txt = exp_unified["exports"]["floorplan_dxf"]
    export_ok = (
        _verify_html_zero_cdn(arch_html)
        and _verify_html_zero_cdn(bio_html)
        and "<script>alert" not in arch_html
        and "<script>alert" not in bio_html
        and "&lt;script&gt;alert" in arch_html
        and "&lt;script&gt;alert" in bio_html
        and 'id="explode-slider"' in arch_html
        and 'id="canvas3d"' in arch_html
        and "ISO-10993" in bio_html
        and "MR_Conditional" in bio_html
        and dxf_txt.startswith("0\nSECTION\n")
        and dxf_txt.rstrip().endswith("EOF")
    )

    checks = {
        "materials_db_32_complete": len(EXTENDED_MATERIALS_DB) == 32,
        "csi_catalog_9_divisions": len(CSI_CONSTRUCTION_CATALOG) == 9,
        "arch_bim_mep_and_clt_carbon_drop": arch_ok,
        "ashby_stiff_light_beam_and_svg": ashby_beam_ok,
        "ashby_bio_implant_filter_and_svg": ashby_bio_ok,
        "biomedical_implant_shielding_monotonic": implant_ok,
        "pkpd_2comp_rk4_exact_t_half_and_svg": pkpd_ok,
        "interactive_zero_cdn_html_dxf_and_xss_escaped": export_ok,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "materials_count": len(EXTENDED_MATERIALS_DB),
            "csi_divisions_count": len(CSI_CONSTRUCTION_CATALOG),
            "arch_steel_vs_clt_co2_kg": [co2_steel, co2_clt],
            "arch_steel_bom_usd": arch_steel["csi_bom"]["total_usd"],
            "ashby_beam_top3": [c["material_id"] for c in ashby_beam["top_candidates"][:3]],
            "ashby_bio_top3": [c["material_id"] for c in ashby_bio["top_candidates"][:3]],
            "implant_shielding_peek_ti_316": [ss_peek, ss_ti, ss_316],
            "pkpd_t_half_hr": pkpd["pk_metrics"]["half_life_elim_hr"],
            "pkpd_accumulation_ratio": pkpd["pk_metrics"]["accumulation_ratio_r_acc"],
            "export_byte_sizes": exp_unified["byte_sizes"],
        },
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Unified Fail-Closed Dispatch
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "arch_bim_med_materials_studio",
        "description": (
            "ExoCore Multi-Domain Visual & Engineering Studio for Architecture/BIM/MEP "
            "(ASHRAE thermal/EUI, daylight, IBC egress/ADA, ASCE-7 seismic, CSI MasterFormat BOM), "
            "Ashby Materials Selection & Pareto Frontier (32 materials + 2x SVG), Biomedical Device "
            "Mechanics & 1/2-Compartment PK/PD Dosing (ISO-10993, MRI safety, fatigue, Hill Emax + 2x SVG), "
            "what-if material/system swap diffs, and offline zero-CDN HTML5 3D + DXF export."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(_ACTIONS),
                },
                "params": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "project_name": {"type": "string"},
                        "stories": {"type": "integer"},
                        "rooms": {"type": "array", "items": {"type": "object"}},
                        "structural_system": {
                            "type": "string",
                            "enum": sorted(_STRUCTURAL_SYSTEMS),
                        },
                        "seismic_sdc": {"type": "string", "enum": sorted(_SEISMIC_SDCS)},
                        "climate_zone": {"type": "integer"},
                        "performance_index": {"type": "string", "enum": sorted(_ASHBY_INDICES)},
                        "mode": {"type": "string", "enum": ["implant_mechanics", "pkpd_dosing", "combined"]},
                        "geometry": {"type": "string", "enum": sorted(_IMPLANT_GEOMETRIES)},
                        "material": {"type": "string"},
                        "domain": {"type": "string", "enum": ["architecture", "biomedical", "materials"]},
                        "studio_mode": {
                            "type": "string",
                            "enum": ["architecture", "materials_biomedical", "unified"],
                        },
                    },
                },
            },
        },
    },
}


def _execute(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    _validate_finite_json(params)
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    if action == "design_arch_bim_and_mep":
        return _action_design_arch_bim_and_mep(params)
    if action == "run_ashby_materials_selection":
        return _action_run_ashby_materials_selection(params)
    if action == "analyze_biomedical_device_and_pkpd":
        return _action_analyze_biomedical_device_and_pkpd(params)
    if action == "swap_arch_or_med_material_diff":
        return _action_swap_arch_or_med_material_diff(params)
    if action == "export_multidomain_interactive_studio":
        return _action_export_multidomain_interactive_studio(params)
    raise ValueError(f"Unhandled action {action!r}")


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed dispatch matching ExoCore engine contract."""
    try:
        if payload is None and extra_payload is None:
            action: Any = "self_cert"
            params: Any = {}
        elif isinstance(payload, dict) and extra_payload is None:
            action = payload["action"] if "action" in payload else "self_cert"
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = payload
            params = {} if extra_payload is None else extra_payload

        if type(action) is not str or not isinstance(params, dict):
            raise ValueError("Expected an action string and JSON object params")

        result = _execute(action, params)
        digest = _sha256_json(result)
        return {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
        }
    except (
        ValueError,
        TypeError,
        KeyError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
        ET.ParseError,
        np.linalg.LinAlgError,
    ) as error:
        return {"ok": False, "error": str(error)}
