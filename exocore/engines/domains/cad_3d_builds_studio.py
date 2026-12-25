"""ExoCore 3D Studio — Clean-Room Parametric CAD, FEA, CFD/Thermal, Priced BOM & Interactive 3D Viewer.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

Pure Python 3.13+ stdlib + NumPy deterministic engineering studio providing an end-to-end
parametric mechanical assembly workflow:
  1. ``create_or_edit_assembly``: parametric solid primitives, exact closed triangle meshes,
     Euler-Poincare watertightness audit, exact volume/mass/CG/inertia tensor, pairwise AABB
     clearance/interference detection, explode vectors, and full feature history tree.
  2. ``swap_material_and_reanalyze``: instant what-if material swap with before/after diff on
     mass, center of gravity, FEA Factor of Safety, CFD/thermal performance, and BOM cost.
  3. ``run_fea_stress_analysis``: component-level and full-assembly FEA combining Euler-Bernoulli
     stiffness matrix ``[K]{u}={F}``, axial/bending/torsion/shear/thermal von Mises stress,
     Euler/Johnson column buckling, and bolted joint shear/bearing/edge-tearout checks.
  4. ``run_cfd_and_thermal_analysis``: external aerodynamics (Re, Blasius/Prandtl-Schlichting,
     bluff-body drag, 2D potential-flow field), internal channel flow (Colebrook-White Darcy
     friction, Darcy-Weisbach pressure drop, fan-curve intersection), and conjugate thermal
     network ``[G]{T}={Q}`` with Churchill-Chu/Dittus-Boelter HTC and heatsink fin efficiency.
  5. ``generate_bom_and_sourcing``: itemized priced Bill of Materials with quantity breaks,
     process fabrication cost models, real distributor search/product URLs, CSV & Markdown export.
  6. ``export_cad_and_interactive_viewer``: ASCII STL, Wavefront OBJ, STEP AP214, glTF 2.0,
     parametric OpenSCAD, 2D DXF, and a self-contained zero-CDN offline HTML5 3D Studio Viewer.
  7. ``self_cert``: deterministic physics, geometry, monotonicity, and export certification.
"""
from __future__ import annotations

import base64
import copy
import csv
import hashlib
import html
import io
import json
import math
import re
from typing import Any
from urllib.parse import quote_plus

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Input Bounds
# ---------------------------------------------------------------------------

_ACTIONS: tuple[str, ...] = (
    "create_or_edit_assembly",
    "swap_material_and_reanalyze",
    "run_fea_stress_analysis",
    "run_cfd_and_thermal_analysis",
    "generate_bom_and_sourcing",
    "export_cad_and_interactive_viewer",
    "self_cert",
)

_PRIMITIVE_TYPES: frozenset[str] = frozenset({
    "box",
    "plate",
    "cylinder",
    "tube",
    "shaft",
    "l_bracket",
    "flange",
    "heatsink",
    "enclosure",
    "duct",
    "gear",
    "fastener",
    "bearing",
    "extrusion_2020",
})

_EXPORT_FORMATS: frozenset[str] = frozenset({
    "stl",
    "obj",
    "step_ap214",
    "gltf",
    "openscad",
    "dxf",
    "html_viewer",
})

_VALID_FACES: frozenset[str] = frozenset({"+x", "-x", "+y", "-y", "+z", "-z"})
_VALID_EDITS: frozenset[str] = frozenset({
    "add",
    "move",
    "rotate",
    "resize",
    "set_material",
    "swap_component",
    "remove",
    "mate_to_face",
})
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MAX_COMPONENTS = 128
_MAX_EDITS = 256
_MAX_JSON_DEPTH = 20

# ---------------------------------------------------------------------------
# 1. Built-In Engineering Material Library (18 Real Handbook Materials)
# ---------------------------------------------------------------------------

MATERIAL_LIBRARY: dict[str, dict[str, Any]] = {
    "6061_t6_al": {
        "display_name": "Aluminum 6061-T6",
        "density_kg_m3": 2700.0,
        "youngs_modulus_gpa": 68.9,
        "poissons_ratio": 0.33,
        "yield_strength_mpa": 276.0,
        "ultimate_strength_mpa": 310.0,
        "thermal_conductivity_w_mk": 167.0,
        "specific_heat_j_kgk": 896.0,
        "cte_um_mk": 23.6,
        "max_service_temp_c": 150.0,
        "raw_stock_usd_per_kg": 8.50,
        "process_family": "cnc_machined",
        "color_hex": "#B8C2CC",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "Xometry", "SendCutSend"],
        "machinability_factor": 1.00,
    },
    "7075_t6_al": {
        "display_name": "Aluminum 7075-T6",
        "density_kg_m3": 2810.0,
        "youngs_modulus_gpa": 71.7,
        "poissons_ratio": 0.33,
        "yield_strength_mpa": 503.0,
        "ultimate_strength_mpa": 572.0,
        "thermal_conductivity_w_mk": 130.0,
        "specific_heat_j_kgk": 960.0,
        "cte_um_mk": 23.4,
        "max_service_temp_c": 120.0,
        "raw_stock_usd_per_kg": 16.50,
        "process_family": "cnc_machined",
        "color_hex": "#A6B4C4",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "Xometry"],
        "machinability_factor": 1.15,
    },
    "304_ss": {
        "display_name": "Stainless Steel 304",
        "density_kg_m3": 8000.0,
        "youngs_modulus_gpa": 193.0,
        "poissons_ratio": 0.29,
        "yield_strength_mpa": 215.0,
        "ultimate_strength_mpa": 505.0,
        "thermal_conductivity_w_mk": 16.2,
        "specific_heat_j_kgk": 500.0,
        "cte_um_mk": 17.3,
        "max_service_temp_c": 870.0,
        "raw_stock_usd_per_kg": 12.80,
        "process_family": "cnc_machined",
        "color_hex": "#9AA3AD",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "SendCutSend", "Fastenal"],
        "machinability_factor": 1.85,
    },
    "316_ss": {
        "display_name": "Stainless Steel 316L",
        "density_kg_m3": 8000.0,
        "youngs_modulus_gpa": 193.0,
        "poissons_ratio": 0.30,
        "yield_strength_mpa": 205.0,
        "ultimate_strength_mpa": 515.0,
        "thermal_conductivity_w_mk": 16.3,
        "specific_heat_j_kgk": 500.0,
        "cte_um_mk": 16.0,
        "max_service_temp_c": 870.0,
        "raw_stock_usd_per_kg": 16.20,
        "process_family": "cnc_machined",
        "color_hex": "#8E99A4",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "SendCutSend", "Grainger"],
        "machinability_factor": 1.95,
    },
    "4140_alloy_steel": {
        "display_name": "Alloy Steel 4140 Q&T",
        "density_kg_m3": 7850.0,
        "youngs_modulus_gpa": 205.0,
        "poissons_ratio": 0.29,
        "yield_strength_mpa": 655.0,
        "ultimate_strength_mpa": 850.0,
        "thermal_conductivity_w_mk": 42.6,
        "specific_heat_j_kgk": 473.0,
        "cte_um_mk": 12.3,
        "max_service_temp_c": 425.0,
        "raw_stock_usd_per_kg": 9.40,
        "process_family": "cnc_machined",
        "color_hex": "#6E7780",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "Xometry", "Fastenal"],
        "machinability_factor": 1.55,
    },
    "a36_mild_steel": {
        "display_name": "Structural Steel ASTM A36",
        "density_kg_m3": 7850.0,
        "youngs_modulus_gpa": 200.0,
        "poissons_ratio": 0.26,
        "yield_strength_mpa": 250.0,
        "ultimate_strength_mpa": 400.0,
        "thermal_conductivity_w_mk": 51.9,
        "specific_heat_j_kgk": 486.0,
        "cte_um_mk": 11.7,
        "max_service_temp_c": 400.0,
        "raw_stock_usd_per_kg": 3.60,
        "process_family": "sheet_metal",
        "color_hex": "#5C646D",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "SendCutSend", "Grainger"],
        "machinability_factor": 1.25,
    },
    "ti_6al_4v": {
        "display_name": "Titanium Grade 5 (Ti-6Al-4V)",
        "density_kg_m3": 4430.0,
        "youngs_modulus_gpa": 113.8,
        "poissons_ratio": 0.342,
        "yield_strength_mpa": 880.0,
        "ultimate_strength_mpa": 950.0,
        "thermal_conductivity_w_mk": 6.7,
        "specific_heat_j_kgk": 526.0,
        "cte_um_mk": 8.6,
        "max_service_temp_c": 400.0,
        "raw_stock_usd_per_kg": 88.00,
        "process_family": "cnc_machined",
        "color_hex": "#8B8F96",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "Xometry"],
        "machinability_factor": 2.80,
    },
    "c360_brass": {
        "display_name": "Free-Machining Brass C36000",
        "density_kg_m3": 8500.0,
        "youngs_modulus_gpa": 97.0,
        "poissons_ratio": 0.31,
        "yield_strength_mpa": 310.0,
        "ultimate_strength_mpa": 400.0,
        "thermal_conductivity_w_mk": 115.0,
        "specific_heat_j_kgk": 380.0,
        "cte_um_mk": 20.5,
        "max_service_temp_c": 200.0,
        "raw_stock_usd_per_kg": 21.50,
        "process_family": "cnc_machined",
        "color_hex": "#D4AF37",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "Xometry"],
        "machinability_factor": 0.85,
    },
    "c110_copper": {
        "display_name": "ETP Copper C11000",
        "density_kg_m3": 8940.0,
        "youngs_modulus_gpa": 117.0,
        "poissons_ratio": 0.34,
        "yield_strength_mpa": 220.0,
        "ultimate_strength_mpa": 275.0,
        "thermal_conductivity_w_mk": 391.0,
        "specific_heat_j_kgk": 385.0,
        "cte_um_mk": 17.0,
        "max_service_temp_c": 200.0,
        "raw_stock_usd_per_kg": 24.00,
        "process_family": "cnc_machined",
        "color_hex": "#C87533",
        "primary_suppliers": ["OnlineMetals", "McMaster-Carr", "SendCutSend"],
        "machinability_factor": 1.35,
    },
    "pla": {
        "display_name": "PLA Thermoplastic (FDM)",
        "density_kg_m3": 1240.0,
        "youngs_modulus_gpa": 3.5,
        "poissons_ratio": 0.36,
        "yield_strength_mpa": 50.0,
        "ultimate_strength_mpa": 60.0,
        "thermal_conductivity_w_mk": 0.13,
        "specific_heat_j_kgk": 1800.0,
        "cte_um_mk": 68.0,
        "max_service_temp_c": 55.0,
        "raw_stock_usd_per_kg": 22.00,
        "process_family": "3d_printed",
        "color_hex": "#3B82F6",
        "primary_suppliers": ["McMaster-Carr", "Xometry", "DigiKey"],
        "machinability_factor": 0.45,
    },
    "petg": {
        "display_name": "PETG Thermoplastic (FDM)",
        "density_kg_m3": 1270.0,
        "youngs_modulus_gpa": 2.1,
        "poissons_ratio": 0.38,
        "yield_strength_mpa": 45.0,
        "ultimate_strength_mpa": 53.0,
        "thermal_conductivity_w_mk": 0.20,
        "specific_heat_j_kgk": 1200.0,
        "cte_um_mk": 60.0,
        "max_service_temp_c": 75.0,
        "raw_stock_usd_per_kg": 26.00,
        "process_family": "3d_printed",
        "color_hex": "#10B981",
        "primary_suppliers": ["McMaster-Carr", "Xometry"],
        "machinability_factor": 0.50,
    },
    "abs": {
        "display_name": "ABS Thermoplastic",
        "density_kg_m3": 1040.0,
        "youngs_modulus_gpa": 2.3,
        "poissons_ratio": 0.35,
        "yield_strength_mpa": 40.0,
        "ultimate_strength_mpa": 44.0,
        "thermal_conductivity_w_mk": 0.17,
        "specific_heat_j_kgk": 1420.0,
        "cte_um_mk": 90.0,
        "max_service_temp_c": 95.0,
        "raw_stock_usd_per_kg": 28.00,
        "process_family": "3d_printed",
        "color_hex": "#F59E0B",
        "primary_suppliers": ["McMaster-Carr", "Xometry", "OnlineMetals"],
        "machinability_factor": 0.50,
    },
    "asa": {
        "display_name": "ASA UV-Resistant Polymer",
        "density_kg_m3": 1070.0,
        "youngs_modulus_gpa": 2.2,
        "poissons_ratio": 0.36,
        "yield_strength_mpa": 42.0,
        "ultimate_strength_mpa": 47.0,
        "thermal_conductivity_w_mk": 0.18,
        "specific_heat_j_kgk": 1380.0,
        "cte_um_mk": 95.0,
        "max_service_temp_c": 100.0,
        "raw_stock_usd_per_kg": 34.00,
        "process_family": "3d_printed",
        "color_hex": "#EF4444",
        "primary_suppliers": ["McMaster-Carr", "Xometry"],
        "machinability_factor": 0.55,
    },
    "pa12_cf": {
        "display_name": "Carbon-Filled Nylon PA12-CF",
        "density_kg_m3": 1180.0,
        "youngs_modulus_gpa": 7.6,
        "poissons_ratio": 0.34,
        "yield_strength_mpa": 72.0,
        "ultimate_strength_mpa": 85.0,
        "thermal_conductivity_w_mk": 0.38,
        "specific_heat_j_kgk": 1650.0,
        "cte_um_mk": 35.0,
        "max_service_temp_c": 145.0,
        "raw_stock_usd_per_kg": 78.00,
        "process_family": "3d_printed",
        "color_hex": "#3F3F46",
        "primary_suppliers": ["Xometry", "McMaster-Carr"],
        "machinability_factor": 0.70,
    },
    "delrin_pom": {
        "display_name": "Delrin Acetal Homopolymer (POM)",
        "density_kg_m3": 1410.0,
        "youngs_modulus_gpa": 3.1,
        "poissons_ratio": 0.35,
        "yield_strength_mpa": 68.0,
        "ultimate_strength_mpa": 70.0,
        "thermal_conductivity_w_mk": 0.31,
        "specific_heat_j_kgk": 1460.0,
        "cte_um_mk": 110.0,
        "max_service_temp_c": 90.0,
        "raw_stock_usd_per_kg": 29.00,
        "process_family": "cnc_machined",
        "color_hex": "#E2E8F0",
        "primary_suppliers": ["McMaster-Carr", "OnlineMetals", "SendCutSend", "Xometry"],
        "machinability_factor": 0.75,
    },
    "fr4_g10": {
        "display_name": "FR-4 / G-10 Epoxy Fiberglass",
        "density_kg_m3": 1850.0,
        "youngs_modulus_gpa": 22.0,
        "poissons_ratio": 0.15,
        "yield_strength_mpa": 260.0,
        "ultimate_strength_mpa": 310.0,
        "thermal_conductivity_w_mk": 0.30,
        "specific_heat_j_kgk": 1150.0,
        "cte_um_mk": 14.0,
        "max_service_temp_c": 130.0,
        "raw_stock_usd_per_kg": 36.00,
        "process_family": "composite",
        "color_hex": "#4D7C5D",
        "primary_suppliers": ["McMaster-Carr", "SendCutSend", "OnlineMetals"],
        "machinability_factor": 1.30,
    },
    "birch_plywood": {
        "display_name": "Baltic Birch Structural Plywood",
        "density_kg_m3": 680.0,
        "youngs_modulus_gpa": 11.5,
        "poissons_ratio": 0.30,
        "yield_strength_mpa": 42.0,
        "ultimate_strength_mpa": 65.0,
        "thermal_conductivity_w_mk": 0.14,
        "specific_heat_j_kgk": 1700.0,
        "cte_um_mk": 5.0,
        "max_service_temp_c": 85.0,
        "raw_stock_usd_per_kg": 5.80,
        "process_family": "woodworking",
        "color_hex": "#D2B48C",
        "primary_suppliers": ["McMaster-Carr", "Grainger", "SendCutSend"],
        "machinability_factor": 0.55,
    },
    "carbon_fiber_ud": {
        "display_name": "Carbon Fiber UD / Epoxy Laminate",
        "density_kg_m3": 1580.0,
        "youngs_modulus_gpa": 135.0,
        "poissons_ratio": 0.28,
        "yield_strength_mpa": 1200.0,
        "ultimate_strength_mpa": 1500.0,
        "thermal_conductivity_w_mk": 7.0,
        "specific_heat_j_kgk": 1050.0,
        "cte_um_mk": 0.5,
        "max_service_temp_c": 150.0,
        "raw_stock_usd_per_kg": 145.00,
        "process_family": "composite",
        "color_hex": "#27272A",
        "primary_suppliers": ["SendCutSend", "McMaster-Carr", "Xometry"],
        "machinability_factor": 1.90,
    },
}

# ---------------------------------------------------------------------------
# 2. Distributor Templates & COTS Hardware Sourcing Catalog
# ---------------------------------------------------------------------------

DISTRIBUTOR_URL_TEMPLATES: dict[str, dict[str, Any]] = {
    "McMaster-Carr": {
        "url_template": "https://www.mcmaster.com/products/{query}/",
        "default_lead_days": 2,
        "region": "US/North America",
    },
    "DigiKey": {
        "url_template": "https://www.digikey.com/en/products/result?keywords={query}",
        "default_lead_days": 2,
        "region": "Global",
    },
    "Mouser": {
        "url_template": "https://www.mouser.com/c/?q={query}",
        "default_lead_days": 3,
        "region": "Global",
    },
    "Misumi": {
        "url_template": "https://us.misumi-ec.com/vona2/result/?Keyword={query}",
        "default_lead_days": 4,
        "region": "Global",
    },
    "Fastenal": {
        "url_template": "https://www.fastenal.com/product?query={query}",
        "default_lead_days": 3,
        "region": "US/North America",
    },
    "Grainger": {
        "url_template": "https://www.grainger.com/search?searchQuery={query}",
        "default_lead_days": 2,
        "region": "US/North America",
    },
    "OnlineMetals": {
        "url_template": "https://www.onlinemetals.com/en/search/?text={query}",
        "default_lead_days": 3,
        "region": "US/North America",
    },
    "SendCutSend": {
        "url_template": "https://sendcutsend.com/materials/?q={query}",
        "default_lead_days": 4,
        "region": "US/North America",
    },
    "Xometry": {
        "url_template": "https://www.xometry.com/capabilities/cnc-machining-service/?material={query}",
        "default_lead_days": 7,
        "region": "Global",
    },
}

LIVE_PRICING_HOOK_DESCRIPTOR: dict[str, Any] = {
    "pricing_mode": "offline_reference_catalog",
    "offline_only_default": True,
    "external_network_calls_made": 0,
    "note": (
        "ExoCore operates 100% offline with zero cloud telemetry. Unit prices reflect deterministic "
        "handbook reference catalog tiers. Callers wishing live distributor inventory/pricing can "
        "attach an external adapter outside ExoCore using the connector templates below."
    ),
    "supported_external_connectors": [
        {
            "provider": "DigiKey Product Information v4",
            "endpoint": "https://api.digikey.com/products/v4/search/keyword",
            "auth_scheme": "OAuth2 Client Credentials via caller environment",
            "credential_env_vars": ["DIGIKEY_CLIENT_ID", "DIGIKEY_CLIENT_SECRET_ENV"],
        },
        {
            "provider": "Mouser Search API v2",
            "endpoint": "https://api.mouser.com/api/v2/search/keyword",
            "auth_scheme": "Header key via caller environment",
            "credential_env_vars": ["MOUSER_SEARCH_ENV_CREDENTIAL"],
        },
        {
            "provider": "Nexar / Octopart Supply GraphQL",
            "endpoint": "https://api.nexar.com/graphql",
            "auth_scheme": "OAuth2 Bearer via caller environment",
            "credential_env_vars": ["NEXAR_CLIENT_ID", "NEXAR_CLIENT_SECRET_ENV"],
        },
    ],
}

SUPPLIER_CATALOG: dict[str, dict[str, Any]] = {
    # ISO 4762 Socket Head Cap Screws (18-8 Stainless Steel)
    "shcs_m3": {
        "name": "M3x0.5 Socket Head Cap Screw (18-8 SS, ISO 4762)",
        "category": "fastener",
        "thread_mm": 3.0,
        "pitch_mm": 0.5,
        "tensile_area_mm2": 5.03,
        "price_tiers_usd": {1: 0.14, 10: 0.11, 100: 0.06, 1000: 0.035},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91292A113", "query": "M3 socket head cap screw stainless"},
            {"name": "Fastenal", "sku": "ISO4762-M3-A2", "query": "M3 socket head cap screw"},
            {"name": "Misumi", "sku": "CBS3-12", "query": "M3 socket head cap screw"},
        ],
    },
    "shcs_m4": {
        "name": "M4x0.7 Socket Head Cap Screw (18-8 SS, ISO 4762)",
        "category": "fastener",
        "thread_mm": 4.0,
        "pitch_mm": 0.7,
        "tensile_area_mm2": 8.78,
        "price_tiers_usd": {1: 0.18, 10: 0.14, 100: 0.08, 1000: 0.048},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91292A120", "query": "M4 socket head cap screw stainless"},
            {"name": "Fastenal", "sku": "ISO4762-M4-A2", "query": "M4 socket head cap screw"},
            {"name": "Misumi", "sku": "CBS4-16", "query": "M4 socket head cap screw"},
        ],
    },
    "shcs_m5": {
        "name": "M5x0.8 Socket Head Cap Screw (18-8 SS, ISO 4762)",
        "category": "fastener",
        "thread_mm": 5.0,
        "pitch_mm": 0.8,
        "tensile_area_mm2": 14.2,
        "price_tiers_usd": {1: 0.24, 10: 0.19, 100: 0.11, 1000: 0.065},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91292A128", "query": "M5 socket head cap screw stainless"},
            {"name": "Fastenal", "sku": "ISO4762-M5-A2", "query": "M5 socket head cap screw"},
            {"name": "Grainger", "sku": "M5-SHCS-SS", "query": "M5 socket head cap screw"},
        ],
    },
    "shcs_m6": {
        "name": "M6x1.0 Socket Head Cap Screw (18-8 SS, ISO 4762)",
        "category": "fastener",
        "thread_mm": 6.0,
        "pitch_mm": 1.0,
        "tensile_area_mm2": 20.1,
        "price_tiers_usd": {1: 0.34, 10: 0.27, 100: 0.16, 1000: 0.095},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91292A138", "query": "M6 socket head cap screw stainless"},
            {"name": "Fastenal", "sku": "ISO4762-M6-A2", "query": "M6 socket head cap screw"},
            {"name": "Misumi", "sku": "CBS6-20", "query": "M6 socket head cap screw"},
        ],
    },
    "shcs_m8": {
        "name": "M8x1.25 Socket Head Cap Screw (18-8 SS, ISO 4762)",
        "category": "fastener",
        "thread_mm": 8.0,
        "pitch_mm": 1.25,
        "tensile_area_mm2": 36.6,
        "price_tiers_usd": {1: 0.58, 10: 0.46, 100: 0.28, 1000: 0.17},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91292A149", "query": "M8 socket head cap screw stainless"},
            {"name": "Fastenal", "sku": "ISO4762-M8-A2", "query": "M8 socket head cap screw"},
            {"name": "Grainger", "sku": "M8-SHCS-SS", "query": "M8 socket head cap screw"},
        ],
    },
    "shcs_m10": {
        "name": "M10x1.5 Socket Head Cap Screw (18-8 SS, ISO 4762)",
        "category": "fastener",
        "thread_mm": 10.0,
        "pitch_mm": 1.5,
        "tensile_area_mm2": 58.0,
        "price_tiers_usd": {1: 0.95, 10: 0.78, 100: 0.49, 1000: 0.31},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91292A164", "query": "M10 socket head cap screw stainless"},
            {"name": "Fastenal", "sku": "ISO4762-M10-A2", "query": "M10 socket head cap screw"},
            {"name": "Grainger", "sku": "M10-SHCS-SS", "query": "M10 socket head cap screw"},
        ],
    },
    # Hex Nuts, Washers & Heat-Set Inserts
    "hex_nut_m3": {
        "name": "M3x0.5 Hex Nut (18-8 SS, ISO 4032)",
        "category": "fastener",
        "price_tiers_usd": {1: 0.06, 10: 0.045, 100: 0.025, 1000: 0.014},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91828A211", "query": "M3 stainless hex nut"},
            {"name": "Fastenal", "sku": "ISO4032-M3", "query": "M3 hex nut stainless"},
        ],
    },
    "hex_nut_m4": {
        "name": "M4x0.7 Hex Nut (18-8 SS, ISO 4032)",
        "category": "fastener",
        "price_tiers_usd": {1: 0.08, 10: 0.06, 100: 0.032, 1000: 0.018},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91828A231", "query": "M4 stainless hex nut"},
            {"name": "Fastenal", "sku": "ISO4032-M4", "query": "M4 hex nut stainless"},
        ],
    },
    "hex_nut_m5": {
        "name": "M5x0.8 Hex Nut (18-8 SS, ISO 4032)",
        "category": "fastener",
        "price_tiers_usd": {1: 0.10, 10: 0.08, 100: 0.045, 1000: 0.024},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91828A241", "query": "M5 stainless hex nut"},
            {"name": "Fastenal", "sku": "ISO4032-M5", "query": "M5 hex nut stainless"},
        ],
    },
    "hex_nut_m6": {
        "name": "M6x1.0 Hex Nut (18-8 SS, ISO 4032)",
        "category": "fastener",
        "price_tiers_usd": {1: 0.14, 10: 0.11, 100: 0.065, 1000: 0.038},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "91828A251", "query": "M6 stainless hex nut"},
            {"name": "Fastenal", "sku": "ISO4032-M6", "query": "M6 hex nut stainless"},
        ],
    },
    "washer_m4": {
        "name": "M4 Flat Washer (18-8 SS, ISO 7089)",
        "category": "fastener",
        "price_tiers_usd": {1: 0.05, 10: 0.035, 100: 0.018, 1000: 0.010},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "92141A005", "query": "M4 stainless flat washer"},
            {"name": "Fastenal", "sku": "ISO7089-M4", "query": "M4 flat washer stainless"},
        ],
    },
    "insert_m3": {
        "name": "M3x0.5 Brass Heat-Set Threaded Insert",
        "category": "fastener",
        "price_tiers_usd": {1: 0.18, 10: 0.14, 100: 0.085, 1000: 0.052},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "94180A331", "query": "M3 heat set insert brass"},
            {"name": "DigiKey", "sku": "M3-HEATSET-BRASS", "query": "M3 threaded insert brass"},
        ],
    },
    "insert_m4": {
        "name": "M4x0.7 Brass Heat-Set Threaded Insert",
        "category": "fastener",
        "price_tiers_usd": {1: 0.22, 10: 0.17, 100: 0.105, 1000: 0.064},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "94180A351", "query": "M4 heat set insert brass"},
            {"name": "DigiKey", "sku": "M4-HEATSET-BRASS", "query": "M4 threaded insert brass"},
        ],
    },
    # Deep-Groove Ball Bearings
    "bearing_608_2rs": {
        "name": "608-2RS Deep-Groove Ball Bearing (8x22x7 mm, Sealed)",
        "category": "bearing",
        "dims_mm": {"outer_diameter_mm": 22.0, "inner_diameter_mm": 8.0, "width_mm": 7.0},
        "dynamic_load_n": 3300.0,
        "price_tiers_usd": {1: 4.85, 10: 3.60, 100: 2.15, 1000: 1.35},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "60355K501", "query": "608-2RS ball bearing 8x22x7"},
            {"name": "Misumi", "sku": "608DDU", "query": "608-2RS deep groove ball bearing"},
            {"name": "Grainger", "sku": "608-2RS", "query": "608-2RS ball bearing"},
        ],
    },
    "bearing_6001_2rs": {
        "name": "6001-2RS Deep-Groove Ball Bearing (12x28x8 mm, Sealed)",
        "category": "bearing",
        "dims_mm": {"outer_diameter_mm": 28.0, "inner_diameter_mm": 12.0, "width_mm": 8.0},
        "dynamic_load_n": 5100.0,
        "price_tiers_usd": {1: 6.40, 10: 4.90, 100: 3.10, 1000: 1.95},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "5972K313", "query": "6001-2RS ball bearing 12x28x8"},
            {"name": "Misumi", "sku": "6001DDU", "query": "6001-2RS deep groove ball bearing"},
            {"name": "Grainger", "sku": "6001-2RS", "query": "6001-2RS ball bearing"},
        ],
    },
    "bearing_6202_2rs": {
        "name": "6202-2RS Deep-Groove Ball Bearing (15x35x11 mm, Sealed)",
        "category": "bearing",
        "dims_mm": {"outer_diameter_mm": 35.0, "inner_diameter_mm": 15.0, "width_mm": 11.0},
        "dynamic_load_n": 7650.0,
        "price_tiers_usd": {1: 7.90, 10: 6.10, 100: 3.95, 1000: 2.55},
        "suppliers": [
            {"name": "McMaster-Carr", "sku": "5972K225", "query": "6202-2RS ball bearing 15x35x11"},
            {"name": "Misumi", "sku": "6202DDU", "query": "6202-2RS ball bearing"},
            {"name": "Grainger", "sku": "6202-2RS", "query": "6202-2RS ball bearing"},
        ],
    },
    # Linear Motion & Aluminum Extrusions
    "linear_rail_mgn12h": {
        "name": "MGN12H Linear Guide Rail + Carriage Block (300 mm)",
        "category": "linear_motion",
        "price_tiers_usd": {1: 34.50, 10: 28.00, 100: 21.50, 1000: 16.20},
        "suppliers": [
            {"name": "Misumi", "sku": "MGN12H-300", "query": "MGN12H linear rail carriage"},
            {"name": "McMaster-Carr", "sku": "6725K23", "query": "12mm miniature linear guide rail"},
        ],
    },
    "extrusion_2020": {
        "name": "2020 T-Slot Aluminum Extrusion (6063-T5, per 300 mm unit)",
        "category": "extrusion",
        "price_per_meter_usd": 11.50,
        "price_tiers_usd": {1: 5.75, 10: 4.80, 100: 3.65, 1000: 2.70},
        "suppliers": [
            {"name": "Misumi", "sku": "HFS5-2020", "query": "HFS5-2020 aluminum extrusion"},
            {"name": "McMaster-Carr", "sku": "5537T101", "query": "20mm T-slot aluminum extrusion"},
            {"name": "Grainger", "sku": "2020-TSLOT", "query": "20mm T-slot aluminum framing"},
        ],
    },
    "extrusion_2040": {
        "name": "2040 T-Slot Aluminum Extrusion (6063-T5, per 300 mm unit)",
        "category": "extrusion",
        "price_per_meter_usd": 18.40,
        "price_tiers_usd": {1: 8.90, 10: 7.40, 100: 5.60, 1000: 4.20},
        "suppliers": [
            {"name": "Misumi", "sku": "HFS5-2040", "query": "HFS5-2040 aluminum extrusion"},
            {"name": "McMaster-Carr", "sku": "5537T102", "query": "20x40mm T-slot aluminum extrusion"},
        ],
    },
    "extrusion_4040": {
        "name": "4040 T-Slot Aluminum Extrusion (6063-T5, per 300 mm unit)",
        "category": "extrusion",
        "price_per_meter_usd": 29.00,
        "price_tiers_usd": {1: 13.50, 10: 11.20, 100: 8.60, 1000: 6.40},
        "suppliers": [
            {"name": "Misumi", "sku": "HFS8-4040", "query": "HFS8-4040 aluminum extrusion"},
            {"name": "McMaster-Carr", "sku": "5537T104", "query": "40x40mm T-slot aluminum extrusion"},
        ],
    },
    # Fans, Heatsinks & Steppers
    "fan_40mm": {
        "name": "40x40x10 mm 12V Brushless Axial Cooling Fan (7.2 CFM, 28 Pa)",
        "category": "thermal",
        "max_cfm": 7.2,
        "max_static_pa": 28.0,
        "price_tiers_usd": {1: 7.80, 10: 6.40, 100: 4.50, 1000: 3.10},
        "suppliers": [
            {"name": "DigiKey", "sku": "OD4010-12HB", "query": "40mm 12V brushless axial fan"},
            {"name": "Mouser", "sku": "KDE1204PFB1", "query": "40x40x10 12V DC fan"},
            {"name": "McMaster-Carr", "sku": "1976K11", "query": "40mm 12V DC cooling fan"},
        ],
    },
    "fan_80mm": {
        "name": "80x80x25 mm 12V Brushless Axial Cooling Fan (38 CFM, 52 Pa)",
        "category": "thermal",
        "max_cfm": 38.0,
        "max_static_pa": 52.0,
        "price_tiers_usd": {1: 11.90, 10: 9.80, 100: 7.10, 1000: 4.95},
        "suppliers": [
            {"name": "DigiKey", "sku": "OD8025-12HB", "query": "80mm 12V brushless axial fan"},
            {"name": "Mouser", "sku": "ME80251V1", "query": "80x80x25 12V DC fan"},
            {"name": "McMaster-Carr", "sku": "1976K24", "query": "80mm 12V DC cooling fan"},
        ],
    },
    "fan_120mm": {
        "name": "120x120x25 mm 12V Brushless Axial Cooling Fan (78 CFM, 68 Pa)",
        "category": "thermal",
        "max_cfm": 78.0,
        "max_static_pa": 68.0,
        "price_tiers_usd": {1: 15.50, 10: 12.80, 100: 9.40, 1000: 6.75},
        "suppliers": [
            {"name": "DigiKey", "sku": "OD1225-12HB", "query": "120mm 12V brushless axial fan"},
            {"name": "Mouser", "sku": "EEC0251B1", "query": "120x120x25 12V DC fan"},
            {"name": "Grainger", "sku": "120MM-12V-FAN", "query": "120mm 12V DC axial fan"},
        ],
    },
    "heatsink_80x60": {
        "name": "80x60x28 mm Extruded Aluminum Finned Heatsink (6063/6061)",
        "category": "thermal",
        "price_tiers_usd": {1: 14.20, 10: 11.40, 100: 7.80, 1000: 5.10},
        "suppliers": [
            {"name": "DigiKey", "sku": "ATS-EXL8060", "query": "extruded aluminum heatsink 80mm 60mm"},
            {"name": "Mouser", "sku": "HS-AL-8060", "query": "extruded aluminum finned heatsink"},
            {"name": "McMaster-Carr", "sku": "3170N12", "query": "aluminum finned heat sink"},
        ],
    },
    "stepper_nema17": {
        "name": "NEMA-17 Bipolar Stepper Motor (42x42x40 mm, 0.45 N-m)",
        "category": "actuator",
        "price_tiers_usd": {1: 18.50, 10: 15.20, 100: 11.40, 1000: 8.20},
        "suppliers": [
            {"name": "DigiKey", "sku": "17HS15-1504S", "query": "NEMA 17 bipolar stepper motor"},
            {"name": "Mouser", "sku": "NEMA17-42MM", "query": "NEMA 17 stepper motor 1.8 deg"},
            {"name": "McMaster-Carr", "sku": "6627T41", "query": "NEMA 17 stepper motor"},
        ],
    },
    "stepper_nema23": {
        "name": "NEMA-23 Bipolar Stepper Motor (57x57x56 mm, 1.26 N-m)",
        "category": "actuator",
        "price_tiers_usd": {1: 36.00, 10: 29.80, 100: 22.50, 1000: 16.80},
        "suppliers": [
            {"name": "DigiKey", "sku": "23HS22-2804S", "query": "NEMA 23 bipolar stepper motor"},
            {"name": "McMaster-Carr", "sku": "6627T51", "query": "NEMA 23 stepper motor"},
            {"name": "Misumi", "sku": "MSTP56", "query": "NEMA 23 stepper motor"},
        ],
    },
}

# ---------------------------------------------------------------------------
# 3. Strict Finite JSON & Validation Utilities
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, depth: int = 0) -> None:
    if depth > _MAX_JSON_DEPTH:
        raise ValueError("Input JSON nesting depth exceeds limit")
    if value is None or isinstance(value, (bool, str)):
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
        if len(value) > 10000:
            raise ValueError("List length exceeds safety limit")
        for item in value:
            _validate_finite_json(item, depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 2000:
            raise ValueError("Object key count exceeds safety limit")
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("JSON object keys must be strings")
            _validate_finite_json(v, depth + 1)
        return
    raise ValueError(f"Unsupported non-JSON type: {type(value).__name__}")


def _req_float(value: Any, name: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite")
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return fval


def _req_int(value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return value


def _req_vec3(value: Any, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element numeric list [x, y, z]")
    return [_req_float(v, f"{name}[{i}]", min_val=-1e6, max_val=1e6) for i, v in enumerate(value)]


def _req_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"{name} must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}$")
    return value


def _req_material(mat: Any) -> str:
    if not isinstance(mat, str) or mat not in MATERIAL_LIBRARY:
        valid = ", ".join(sorted(MATERIAL_LIBRARY))
        raise ValueError(f"Unknown material {mat!r}. Valid materials: {valid}")
    return mat


def _round_list(arr: Any, digits: int = 4) -> list[float]:
    return [round(float(x), digits) for x in arr]


def _make_supplier_url(supplier_name: str, query: str) -> str:
    tpl_info = DISTRIBUTOR_URL_TEMPLATES.get(supplier_name)
    if tpl_info is None:
        return f"https://www.mcmaster.com/products/{quote_plus(query)}/"
    return str(tpl_info["url_template"]).format(query=quote_plus(query))


def _tier_price(price_tiers: dict[int, float], qty: int) -> float:
    chosen = price_tiers[min(price_tiers)]
    for threshold in sorted(price_tiers):
        if qty >= threshold:
            chosen = price_tiers[threshold]
    return float(chosen)


# ---------------------------------------------------------------------------
# 4. Exact Pure-NumPy Watertight 3D Mesh Engine & Topology Verifier
# ---------------------------------------------------------------------------


def _polygon_signed_area(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    area2 = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * area2


def _point_in_triangle_2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    px, py = p
    ax, ay = a
    bx, by = b
    cx, cy = c
    v0x, v0y = cx - ax, cy - ay
    v1x, v1y = bx - ax, by - ay
    v2x, v2y = px - ax, py - ay
    dot00 = v0x * v0x + v0y * v0y
    dot01 = v0x * v1x + v0y * v1y
    dot02 = v0x * v2x + v0y * v2y
    dot11 = v1x * v1x + v1y * v1y
    dot12 = v1x * v2x + v1y * v2y
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-18:
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return u >= -1e-10 and v >= -1e-10 and (u + v) <= 1.0 + 1e-10


def _ear_clip_polygon(poly_2d: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Deterministic ear-clipping triangulator for any simple CCW 2D polygon."""
    n = len(poly_2d)
    if n < 3:
        raise ValueError("Polygon needs at least 3 vertices")
    indices = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_steps = n * n + 16
    while len(indices) > 3 and guard < max_steps:
        guard += 1
        ear_found = False
        m = len(indices)
        for k in range(m):
            ia = indices[(k - 1) % m]
            ib = indices[k]
            ic = indices[(k + 1) % m]
            a, b, c = poly_2d[ia], poly_2d[ib], poly_2d[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-11:
                continue
            contains_any = False
            for j in range(m):
                ip = indices[j]
                if ip in (ia, ib, ic):
                    continue
                if _point_in_triangle_2d(poly_2d[ip], a, b, c):
                    contains_any = True
                    break
            if not contains_any:
                tris.append((ia, ib, ic))
                indices.pop(k)
                ear_found = True
                break
        if not ear_found:
            # Fallback for collinear micro-corners: relax cross threshold slightly
            for k in range(m):
                ia = indices[(k - 1) % m]
                ib = indices[k]
                ic = indices[(k + 1) % m]
                a, b, c = poly_2d[ia], poly_2d[ib], poly_2d[ic]
                cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if cross >= -1e-12:
                    tris.append((ia, ib, ic))
                    indices.pop(k)
                    ear_found = True
                    break
            if not ear_found:
                raise ValueError("Degenerate polygon could not be triangulated cleanly")
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris


def _mesh_extruded_polygon(
    poly_2d: list[tuple[float, float]],
    z0: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude a simple 2D polygon along Z into a watertight genus-0 triangle mesh."""
    pts = list(poly_2d)
    if _polygon_signed_area(pts) < 0.0:
        pts.reverse()
    n = len(pts)
    cap_tris = _ear_clip_polygon(pts)
    verts = np.zeros((2 * n, 3), dtype=np.float64)
    for i, (x, y) in enumerate(pts):
        verts[i] = (x, y, z0)
        verts[n + i] = (x, y, z1)

    faces: list[tuple[int, int, int]] = []
    # Bottom cap (-Z normal)
    for a, b, c in cap_tris:
        faces.append((a, c, b))
    # Top cap (+Z normal)
    for a, b, c in cap_tris:
        faces.append((n + a, n + b, n + c))
    # Side walls (outward normal)
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    return verts, np.asarray(faces, dtype=np.int32)


def _mesh_extruded_annulus(
    outer_2d: list[tuple[float, float]],
    inner_2d: list[tuple[float, float]],
    z0: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude matching CCW outer and inner rings into a watertight genus-1 tube mesh."""
    out_pts = list(outer_2d)
    in_pts = list(inner_2d)
    if _polygon_signed_area(out_pts) < 0.0:
        out_pts.reverse()
    if _polygon_signed_area(in_pts) < 0.0:
        in_pts.reverse()
    n = len(out_pts)
    if len(in_pts) != n or n < 3:
        raise ValueError("Annulus requires matching outer and inner rings of length >= 3")

    verts = np.zeros((4 * n, 3), dtype=np.float64)
    for i in range(n):
        ox, oy = out_pts[i]
        ix, iy = in_pts[i]
        verts[i] = (ox, oy, z0)
        verts[n + i] = (ox, oy, z1)
        verts[2 * n + i] = (ix, iy, z0)
        verts[3 * n + i] = (ix, iy, z1)

    faces: list[tuple[int, int, int]] = []
    for i in range(n):
        j = (i + 1) % n
        # Outer wall (outward)
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
        # Inner bore wall (inward toward hole)
        faces.append((2 * n + i, 3 * n + j, 2 * n + j))
        faces.append((2 * n + i, 3 * n + i, 3 * n + j))
        # Top annular face (+Z)
        faces.append((n + i, n + j, 3 * n + j))
        faces.append((n + i, 3 * n + j, 3 * n + i))
        # Bottom annular face (-Z)
        faces.append((i, 2 * n + j, j))
        faces.append((i, 2 * n + i, 2 * n + j))
    return verts, np.asarray(faces, dtype=np.int32)


def _mesh_revolved_closed(
    profile_rz: list[tuple[float, float]],
    segments: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Revolve an open (r>0, z) profile capped at axis poles into a watertight genus-0 mesh."""
    m = len(profile_rz)
    n = segments
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = np.zeros((m * n + 2, 3), dtype=np.float64)
    for k, (r, z) in enumerate(profile_rz):
        for i in range(n):
            verts[k * n + i] = (r * cos_a[i], r * sin_a[i], z)
    bot_pole = m * n
    top_pole = m * n + 1
    verts[bot_pole] = (0.0, 0.0, profile_rz[0][1])
    verts[top_pole] = (0.0, 0.0, profile_rz[-1][1])

    faces: list[tuple[int, int, int]] = []
    # Bottom cap (-Z)
    for i in range(n):
        j = (i + 1) % n
        faces.append((bot_pole, j, i))
    # Side bands
    for k in range(m - 1):
        b0 = k * n
        b1 = (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    # Top cap (+Z)
    top_base = (m - 1) * n
    for i in range(n):
        j = (i + 1) % n
        faces.append((top_pole, top_base + i, top_base + j))
    return verts, np.asarray(faces, dtype=np.int32)


def _mesh_revolved_torus_profile(
    loop_rz: list[tuple[float, float]],
    segments: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a closed CCW (r>0, z) loop around Z into a watertight genus-1 flange/collar mesh."""
    pts = list(loop_rz)
    if _polygon_signed_area(pts) < 0.0:
        pts.reverse()
    m = len(pts)
    n = segments
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = np.zeros((m * n, 3), dtype=np.float64)
    for k, (r, z) in enumerate(pts):
        for i in range(n):
            verts[k * n + i] = (r * cos_a[i], r * sin_a[i], z)

    faces: list[tuple[int, int, int]] = []
    for k in range(m):
        kn = (k + 1) % m
        b0 = k * n
        b1 = kn * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    return verts, np.asarray(faces, dtype=np.int32)


def _mesh_hollow_enclosure(lx: float, ly: float, lz: float, wall: float) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight 5-walled open-top enclosure with exact wall thickness (V=16, F=28, g=0)."""
    hx, hy = 0.5 * lx, 0.5 * ly
    t = min(wall, hx - 0.5, hy - 0.5, lz - 0.5)
    t = max(t, 0.4)
    ix, iy = hx - t, hy - t
    z0, z1, zf = -0.5 * lz, 0.5 * lz, -0.5 * lz + t

    ring0 = [(-hx, -hy, z0), (hx, -hy, z0), (hx, hy, z0), (-hx, hy, z0)]
    ring1 = [(-hx, -hy, z1), (hx, -hy, z1), (hx, hy, z1), (-hx, hy, z1)]
    ring2 = [(-ix, -iy, z1), (ix, -iy, z1), (ix, iy, z1), (-ix, iy, z1)]
    ring3 = [(-ix, -iy, zf), (ix, -iy, zf), (ix, iy, zf), (-ix, iy, zf)]
    verts = np.asarray(ring0 + ring1 + ring2 + ring3, dtype=np.float64)

    faces: list[tuple[int, int, int]] = [
        # Bottom outer face (-Z)
        (0, 2, 1),
        (0, 3, 2),
        # Inner cavity floor (+Z)
        (12, 13, 14),
        (12, 14, 15),
    ]
    for i in range(4):
        j = (i + 1) % 4
        # Outer walls
        faces.append((i, j, 4 + j))
        faces.append((i, 4 + j, 4 + i))
        # Top rim
        faces.append((4 + i, 4 + j, 8 + j))
        faces.append((4 + i, 8 + j, 8 + i))
        # Inner cavity walls
        faces.append((8 + i, 8 + j, 12 + j))
        faces.append((8 + i, 12 + j, 12 + i))
    return verts, np.asarray(faces, dtype=np.int32)


def _regular_polygon(radius: float, segments: int) -> list[tuple[float, float]]:
    return [
        (radius * math.cos(2.0 * math.pi * i / segments), radius * math.sin(2.0 * math.pi * i / segments))
        for i in range(segments)
    ]


def _extrusion_2020_profile(size_x: float, size_y: float) -> list[tuple[float, float]]:
    """Build a single-perimeter T-slot cross-section polygon (CCW, 36 vertices)."""
    hx = 0.5 * size_x
    hy = 0.5 * size_y
    slot_w = min(size_x, size_y) * 0.28
    slot_d = min(size_x, size_y) * 0.24
    sw = 0.5 * slot_w
    pts: list[tuple[float, float]] = [
        # Bottom edge (-hy) with T-slot recess going upward
        (-hx, -hy),
        (-sw, -hy),
        (-sw, -hy + slot_d),
        (sw, -hy + slot_d),
        (sw, -hy),
        (hx, -hy),
        # Right edge (+hx) with T-slot recess going left
        (hx, -sw),
        (hx - slot_d, -sw),
        (hx - slot_d, sw),
        (hx, sw),
        (hx, hy),
        # Top edge (+hy) with T-slot recess going downward
        (sw, hy),
        (sw, hy - slot_d),
        (-sw, hy - slot_d),
        (-sw, hy),
        (-hx, hy),
        # Left edge (-hx) with T-slot recess going right
        (-hx, sw),
        (-hx + slot_d, sw),
        (-hx + slot_d, -sw),
        (-hx, -sw),
    ]
    return pts


def _rotation_matrix_xyz(rot_deg: list[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(a) for a in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _normalize_component_spec(raw: dict[str, Any], index: int) -> dict[str, Any]:
    """Validate and fill clean defaults for any of the 14 parametric primitives."""
    if not isinstance(raw, dict):
        raise ValueError(f"Component #{index} must be a JSON object")
    cid = _req_id(raw.get("id", f"part_{index + 1}"), f"component[{index}].id")
    ptype = raw.get("type", "box")
    if not isinstance(ptype, str) or ptype not in _PRIMITIVE_TYPES:
        raise ValueError(f"Unsupported primitive type {ptype!r} on {cid!r}. Valid: {sorted(_PRIMITIVE_TYPES)}")
    name = str(raw.get("name", cid)).strip()[:120] or cid
    default_mat = "304_ss" if ptype in ("fastener", "bearing") else "6061_t6_al"
    material = _req_material(raw.get("material", default_mat))
    pos = _req_vec3(raw.get("position_mm", [0.0, 0.0, 0.0]), f"{cid}.position_mm")
    rot = _req_vec3(raw.get("rotation_deg", [0.0, 0.0, 0.0]), f"{cid}.rotation_deg")
    raw_dims = raw.get("dimensions_mm", {})
    if not isinstance(raw_dims, dict):
        raise ValueError(f"{cid}.dimensions_mm must be an object")

    dims: dict[str, float | int | str] = {}
    if ptype == "box":
        dims["length_mm"] = _req_float(raw_dims.get("length_mm", 50.0), f"{cid}.length_mm", min_val=1.0, max_val=5000.0)
        dims["width_mm"] = _req_float(raw_dims.get("width_mm", 40.0), f"{cid}.width_mm", min_val=1.0, max_val=5000.0)
        dims["height_mm"] = _req_float(raw_dims.get("height_mm", 20.0), f"{cid}.height_mm", min_val=1.0, max_val=5000.0)
    elif ptype == "plate":
        dims["length_mm"] = _req_float(raw_dims.get("length_mm", 100.0), f"{cid}.length_mm", min_val=2.0, max_val=5000.0)
        dims["width_mm"] = _req_float(raw_dims.get("width_mm", 80.0), f"{cid}.width_mm", min_val=2.0, max_val=5000.0)
        t_val = raw_dims.get("thickness_mm", raw_dims.get("height_mm", 6.0))
        dims["thickness_mm"] = _req_float(t_val, f"{cid}.thickness_mm", min_val=0.5, max_val=500.0)
    elif ptype in ("cylinder", "shaft"):
        d_val = raw_dims.get("diameter_mm", 2.0 * _req_float(raw_dims["radius_mm"], f"{cid}.radius_mm", min_val=0.5, max_val=2000.0) if "radius_mm" in raw_dims else (12.0 if ptype == "shaft" else 30.0))
        dims["diameter_mm"] = _req_float(d_val, f"{cid}.diameter_mm", min_val=1.0, max_val=4000.0)
        l_val = raw_dims.get("length_mm", raw_dims.get("height_mm", 80.0 if ptype == "shaft" else 40.0))
        dims["length_mm"] = _req_float(l_val, f"{cid}.length_mm", min_val=1.0, max_val=5000.0)
    elif ptype == "tube":
        od = _req_float(raw_dims.get("outer_diameter_mm", 32.0), f"{cid}.outer_diameter_mm", min_val=2.0, max_val=4000.0)
        if "inner_diameter_mm" in raw_dims:
            id_mm = _req_float(raw_dims["inner_diameter_mm"], f"{cid}.inner_diameter_mm", min_val=0.5, max_val=od - 0.5)
        else:
            wt = _req_float(raw_dims.get("wall_thickness_mm", 3.0), f"{cid}.wall_thickness_mm", min_val=0.25, max_val=0.45 * od)
            id_mm = od - 2.0 * wt
        dims["outer_diameter_mm"] = od
        dims["inner_diameter_mm"] = id_mm
        dims["length_mm"] = _req_float(raw_dims.get("length_mm", 80.0), f"{cid}.length_mm", min_val=1.0, max_val=5000.0)
    elif ptype == "l_bracket":
        lx = _req_float(raw_dims.get("length_mm", 45.0), f"{cid}.length_mm", min_val=5.0, max_val=3000.0)
        ly = _req_float(raw_dims.get("width_mm", 40.0), f"{cid}.width_mm", min_val=2.0, max_val=3000.0)
        lz = _req_float(raw_dims.get("height_mm", 45.0), f"{cid}.height_mm", min_val=5.0, max_val=3000.0)
        t_max = min(lx, lz) * 0.45
        t = _req_float(raw_dims.get("thickness_mm", min(6.0, t_max)), f"{cid}.thickness_mm", min_val=0.8, max_val=t_max)
        dims.update({"length_mm": lx, "width_mm": ly, "height_mm": lz, "thickness_mm": t})
    elif ptype == "flange":
        od = _req_float(raw_dims.get("outer_diameter_mm", 60.0), f"{cid}.outer_diameter_mm", min_val=8.0, max_val=3000.0)
        bore = _req_float(raw_dims.get("bore_diameter_mm", od * 0.35), f"{cid}.bore_diameter_mm", min_val=2.0, max_val=od * 0.7)
        collar = _req_float(raw_dims.get("collar_diameter_mm", 0.5 * (od + bore)), f"{cid}.collar_diameter_mm", min_val=bore + 1.0, max_val=od - 1.0)
        h = _req_float(raw_dims.get("height_mm", 24.0), f"{cid}.height_mm", min_val=4.0, max_val=2000.0)
        ft = _req_float(raw_dims.get("flange_thickness_mm", h * 0.35), f"{cid}.flange_thickness_mm", min_val=1.0, max_val=h - 1.0)
        dims.update({
            "outer_diameter_mm": od,
            "collar_diameter_mm": collar,
            "bore_diameter_mm": bore,
            "height_mm": h,
            "flange_thickness_mm": ft,
        })
    elif ptype == "heatsink":
        lx = _req_float(raw_dims.get("length_mm", 80.0), f"{cid}.length_mm", min_val=10.0, max_val=2000.0)
        ly = _req_float(raw_dims.get("width_mm", 60.0), f"{cid}.width_mm", min_val=10.0, max_val=2000.0)
        lz = _req_float(raw_dims.get("height_mm", 28.0), f"{cid}.height_mm", min_val=6.0, max_val=500.0)
        bt = _req_float(raw_dims.get("base_thickness_mm", min(6.0, lz * 0.35)), f"{cid}.base_thickness_mm", min_val=1.5, max_val=lz - 2.0)
        fc = _req_int(raw_dims.get("fin_count", 8), f"{cid}.fin_count", min_val=2, max_val=32)
        max_ft = (lx / fc) * 0.65
        ft = _req_float(raw_dims.get("fin_thickness_mm", min(2.2, max_ft)), f"{cid}.fin_thickness_mm", min_val=0.5, max_val=max_ft)
        dims.update({
            "length_mm": lx,
            "width_mm": ly,
            "height_mm": lz,
            "base_thickness_mm": bt,
            "fin_count": fc,
            "fin_thickness_mm": ft,
        })
    elif ptype == "enclosure":
        lx = _req_float(raw_dims.get("length_mm", 120.0), f"{cid}.length_mm", min_val=10.0, max_val=3000.0)
        ly = _req_float(raw_dims.get("width_mm", 80.0), f"{cid}.width_mm", min_val=10.0, max_val=3000.0)
        lz = _req_float(raw_dims.get("height_mm", 45.0), f"{cid}.height_mm", min_val=8.0, max_val=3000.0)
        t_max = min(lx * 0.35, ly * 0.35, lz * 0.5)
        wt = _req_float(raw_dims.get("wall_thickness_mm", min(3.0, t_max)), f"{cid}.wall_thickness_mm", min_val=0.8, max_val=t_max)
        dims.update({"length_mm": lx, "width_mm": ly, "height_mm": lz, "wall_thickness_mm": wt})
    elif ptype == "duct":
        w = _req_float(raw_dims.get("width_mm", 64.0), f"{cid}.width_mm", min_val=8.0, max_val=3000.0)
        h = _req_float(raw_dims.get("height_mm", 44.0), f"{cid}.height_mm", min_val=8.0, max_val=3000.0)
        ln = _req_float(raw_dims.get("length_mm", 70.0), f"{cid}.length_mm", min_val=5.0, max_val=5000.0)
        t_max = min(w, h) * 0.35
        wt = _req_float(raw_dims.get("wall_thickness_mm", min(3.0, t_max)), f"{cid}.wall_thickness_mm", min_val=0.8, max_val=t_max)
        shape = str(raw_dims.get("shape", "rectangular"))
        if shape not in ("rectangular", "circular"):
            raise ValueError(f"{cid}.dimensions_mm.shape must be 'rectangular' or 'circular'")
        dims.update({"width_mm": w, "height_mm": h, "length_mm": ln, "wall_thickness_mm": wt, "shape": shape})
    elif ptype == "gear":
        teeth = _req_int(raw_dims.get("teeth", 18), f"{cid}.teeth", min_val=6, max_val=72)
        mod = _req_float(raw_dims.get("module_mm", 2.0), f"{cid}.module_mm", min_val=0.5, max_val=25.0)
        fw = _req_float(raw_dims.get("face_width_mm", raw_dims.get("thickness_mm", 10.0)), f"{cid}.face_width_mm", min_val=1.0, max_val=500.0)
        root_r = max(1.0, 0.5 * mod * teeth - 1.25 * mod)
        bore = _req_float(raw_dims.get("bore_diameter_mm", min(8.0, root_r)), f"{cid}.bore_diameter_mm", min_val=0.0, max_val=root_r * 1.5)
        dims.update({"teeth": teeth, "module_mm": mod, "face_width_mm": fw, "bore_diameter_mm": bore})
    elif ptype == "fastener":
        td = _req_float(raw_dims.get("thread_diameter_mm", 4.0), f"{cid}.thread_diameter_mm", min_val=1.6, max_val=36.0)
        ln = _req_float(raw_dims.get("length_mm", 16.0), f"{cid}.length_mm", min_val=3.0, max_val=300.0)
        hd = _req_float(raw_dims.get("head_diameter_mm", round(td * 1.75, 2)), f"{cid}.head_diameter_mm", min_val=td + 0.5, max_val=td * 3.0)
        hh = _req_float(raw_dims.get("head_height_mm", td), f"{cid}.head_height_mm", min_val=1.0, max_val=td * 2.0)
        dims.update({"thread_diameter_mm": td, "length_mm": ln, "head_diameter_mm": hd, "head_height_mm": hh})
    elif ptype == "bearing":
        od = _req_float(raw_dims.get("outer_diameter_mm", 22.0), f"{cid}.outer_diameter_mm", min_val=5.0, max_val=500.0)
        id_mm = _req_float(raw_dims.get("inner_diameter_mm", min(8.0, od * 0.5)), f"{cid}.inner_diameter_mm", min_val=1.5, max_val=od - 2.0)
        w = _req_float(raw_dims.get("width_mm", 7.0), f"{cid}.width_mm", min_val=2.0, max_val=200.0)
        dims.update({"outer_diameter_mm": od, "inner_diameter_mm": id_mm, "width_mm": w})
    elif ptype == "extrusion_2020":
        ln = _req_float(raw_dims.get("length_mm", 200.0), f"{cid}.length_mm", min_val=10.0, max_val=5000.0)
        sx = _req_float(raw_dims.get("width_mm", raw_dims.get("profile_size_mm", 20.0)), f"{cid}.width_mm", min_val=10.0, max_val=120.0)
        sy = _req_float(raw_dims.get("height_mm", raw_dims.get("profile_size_mm", 20.0)), f"{cid}.height_mm", min_val=10.0, max_val=120.0)
        dims.update({"length_mm": ln, "width_mm": sx, "height_mm": sy})

    catalog_sku = raw.get("catalog_sku")
    if catalog_sku is not None:
        if not isinstance(catalog_sku, str) or catalog_sku not in SUPPLIER_CATALOG:
            raise ValueError(f"Unknown catalog_sku {catalog_sku!r} on {cid!r}")
    else:
        # Auto-assign matching COTS SKU for fasteners, bearings, and extrusions
        if ptype == "fastener":
            td = float(dims["thread_diameter_mm"])
            nearest = min((3, 4, 5, 6, 8, 10), key=lambda m: abs(m - td))
            catalog_sku = f"shcs_m{nearest}"
        elif ptype == "bearing":
            od = float(dims["outer_diameter_mm"])
            if od <= 24.0:
                catalog_sku = "bearing_608_2rs"
            elif od <= 31.0:
                catalog_sku = "bearing_6001_2rs"
            else:
                catalog_sku = "bearing_6202_2rs"
        elif ptype == "extrusion_2020":
            sx, sy = float(dims["width_mm"]), float(dims["height_mm"])
            if max(sx, sy) >= 35.0 and min(sx, sy) >= 35.0:
                catalog_sku = "extrusion_4040"
            elif max(sx, sy) >= 35.0:
                catalog_sku = "extrusion_2040"
            else:
                catalog_sku = "extrusion_2020"

    mate_axis = raw.get("mate_axis")
    if mate_axis is not None:
        mate_axis = _req_vec3(mate_axis, f"{cid}.mate_axis")

    return {
        "id": cid,
        "name": name,
        "type": ptype,
        "material": material,
        "dimensions_mm": dims,
        "position_mm": pos,
        "rotation_deg": rot,
        "catalog_sku": catalog_sku,
        "grounded": bool(raw.get("grounded", False)),
        "mate_axis": mate_axis,
    }


def _build_local_mesh(comp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build exact closed oriented triangle mesh (verts_mm, faces) centered at local origin."""
    ptype = comp["type"]
    d = comp["dimensions_mm"]

    if ptype == "box":
        hx, hy, hz = 0.5 * float(d["length_mm"]), 0.5 * float(d["width_mm"]), 0.5 * float(d["height_mm"])
        verts, faces = _mesh_extruded_polygon([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], -hz, hz)
    elif ptype == "plate":
        hx, hy, hz = 0.5 * float(d["length_mm"]), 0.5 * float(d["width_mm"]), 0.5 * float(d["thickness_mm"])
        verts, faces = _mesh_extruded_polygon([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], -hz, hz)
    elif ptype in ("cylinder", "shaft"):
        r = 0.5 * float(d["diameter_mm"])
        hl = 0.5 * float(d["length_mm"])
        verts, faces = _mesh_extruded_polygon(_regular_polygon(r, 24), -hl, hl)
    elif ptype == "tube":
        ro = 0.5 * float(d["outer_diameter_mm"])
        ri = 0.5 * float(d["inner_diameter_mm"])
        hl = 0.5 * float(d["length_mm"])
        verts, faces = _mesh_extruded_annulus(_regular_polygon(ro, 24), _regular_polygon(ri, 24), -hl, hl)
    elif ptype == "l_bracket":
        lx, ly, lz, t = float(d["length_mm"]), float(d["width_mm"]), float(d["height_mm"]), float(d["thickness_mm"])
        # L-profile in XZ plane, extruded along Y, then rotated into standard X/Y/Z orientation
        poly_xz = [(0.0, 0.0), (lx, 0.0), (lx, t), (t, t), (t, lz), (0.0, lz)]
        verts_raw, faces = _mesh_extruded_polygon(poly_xz, -0.5 * ly, 0.5 * ly)
        # Map (x_poly, y_poly, z_extrude) -> (x_poly, -z_extrude, y_poly) (det = +1 preserves winding!)
        verts = np.column_stack([verts_raw[:, 0], -verts_raw[:, 2], verts_raw[:, 1]])
    elif ptype == "flange":
        ro = 0.5 * float(d["outer_diameter_mm"])
        rc = 0.5 * float(d["collar_diameter_mm"])
        rb = 0.5 * float(d["bore_diameter_mm"])
        h = float(d["height_mm"])
        ft = float(d["flange_thickness_mm"])
        loop_rz = [(rb, 0.0), (ro, 0.0), (ro, ft), (rc, ft), (rc, h), (rb, h)]
        verts, faces = _mesh_revolved_torus_profile(loop_rz, segments=24)
    elif ptype == "heatsink":
        lx, ly, lz = float(d["length_mm"]), float(d["width_mm"]), float(d["height_mm"])
        bt = float(d["base_thickness_mm"])
        fc = int(d["fin_count"])
        ft = float(d["fin_thickness_mm"])
        # Comb profile in XZ plane extruded along Y
        gap = (lx - fc * ft) / max(fc - 1, 1)
        poly_xz: list[tuple[float, float]] = [(0.0, 0.0), (lx, 0.0), (lx, lz)]
        for k in range(fc - 1, -1, -1):
            x_left = k * (ft + gap)
            x_right = min(lx, x_left + ft)
            if k < fc - 1:
                poly_xz.append((x_right, bt))
                poly_xz.append((x_right, lz))
            poly_xz.append((x_left, lz))
            if k > 0:
                poly_xz.append((x_left, bt))
        verts_raw, faces = _mesh_extruded_polygon(poly_xz, -0.5 * ly, 0.5 * ly)
        verts = np.column_stack([verts_raw[:, 0], -verts_raw[:, 2], verts_raw[:, 1]])
    elif ptype == "enclosure":
        verts, faces = _mesh_hollow_enclosure(
            float(d["length_mm"]), float(d["width_mm"]), float(d["height_mm"]), float(d["wall_thickness_mm"])
        )
    elif ptype == "duct":
        w, h, ln, wt = float(d["width_mm"]), float(d["height_mm"]), float(d["length_mm"]), float(d["wall_thickness_mm"])
        shape = str(d.get("shape", "rectangular"))
        if shape == "circular":
            ro = 0.5 * min(w, h)
            ri = max(0.5, ro - wt)
            outer_yz = _regular_polygon(ro, 24)
            inner_yz = _regular_polygon(ri, 24)
        else:
            hw, hh = 0.5 * w, 0.5 * h
            iw, ih = max(0.5, hw - wt), max(0.5, hh - wt)
            outer_yz = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            inner_yz = [(-iw, -ih), (iw, -ih), (iw, ih), (-iw, ih)]
        # Extrude duct flow channel along X (standard airflow axis): map (u, v, z_ex) -> (z_ex, u, v), det = +1!
        verts_raw, faces = _mesh_extruded_annulus(outer_yz, inner_yz, -0.5 * ln, 0.5 * ln)
        verts = np.column_stack([verts_raw[:, 2], verts_raw[:, 0], verts_raw[:, 1]])
    elif ptype == "gear":
        teeth = int(d["teeth"])
        mod = float(d["module_mm"])
        fw = float(d["face_width_mm"])
        bore = float(d["bore_diameter_mm"])
        rp = 0.5 * mod * teeth
        ra = rp + mod
        rf = max(1.0, rp - 1.25 * mod)
        outer_2d: list[tuple[float, float]] = []
        d_theta = 2.0 * math.pi / teeth
        for k in range(teeth):
            a0 = k * d_theta
            angles_radii = (
                (a0 + 0.00 * d_theta, rf),
                (a0 + 0.18 * d_theta, ra),
                (a0 + 0.42 * d_theta, ra),
                (a0 + 0.60 * d_theta, rf),
            )
            for ang, rad in angles_radii:
                outer_2d.append((rad * math.cos(ang), rad * math.sin(ang)))
        if bore > 0.5:
            rb = 0.5 * bore
            inner_2d = _regular_polygon(rb, len(outer_2d))
            verts, faces = _mesh_extruded_annulus(outer_2d, inner_2d, -0.5 * fw, 0.5 * fw)
        else:
            verts, faces = _mesh_extruded_polygon(outer_2d, -0.5 * fw, 0.5 * fw)
    elif ptype == "fastener":
        rs = 0.5 * float(d["thread_diameter_mm"])
        ln = float(d["length_mm"])
        rh = 0.5 * float(d["head_diameter_mm"])
        hh = float(d["head_height_mm"])
        profile = [(rs, 0.0), (rs, ln), (rh, ln), (rh, ln + hh)]
        verts, faces = _mesh_revolved_closed(profile, segments=16)
    elif ptype == "bearing":
        ro = 0.5 * float(d["outer_diameter_mm"])
        ri = 0.5 * float(d["inner_diameter_mm"])
        hw = 0.5 * float(d["width_mm"])
        verts, faces = _mesh_extruded_annulus(_regular_polygon(ro, 24), _regular_polygon(ri, 24), -hw, hw)
    elif ptype == "extrusion_2020":
        poly = _extrusion_2020_profile(float(d["width_mm"]), float(d["height_mm"]))
        hl = 0.5 * float(d["length_mm"])
        verts, faces = _mesh_extruded_polygon(poly, -hl, hl)
    else:
        raise ValueError(f"Unhandled primitive type: {ptype}")

    # Center local mesh cleanly on its bounding-box midpoint
    bb_mid = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    verts = verts - bb_mid
    return verts, faces


def _build_world_mesh(comp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    local_v, faces = _build_local_mesh(comp)
    rot = _rotation_matrix_xyz(comp["rotation_deg"])
    pos = np.asarray(comp["position_mm"], dtype=np.float64)
    world_v = (local_v @ rot.T) + pos
    return world_v, faces


def _analyze_mesh_and_inertia(
    verts: np.ndarray,
    faces: np.ndarray,
    density_kg_m3: float,
) -> dict[str, Any]:
    """Exact Euler-Poincare watertightness audit + exact tetrahedral volume, CG, and inertia tensor."""
    v_count = int(verts.shape[0])
    f_count = int(faces.shape[0])

    edge_counts: dict[tuple[int, int], int] = {}
    half_edges: set[tuple[int, int]] = set()
    duplicate_half_edge = False
    parent = list(range(v_count))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            if (u, v) in half_edges:
                duplicate_half_edge = True
            half_edges.add((u, v))
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            _union(u, v)

    e_count = len(edge_counts)
    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)
    consistent_orient = (not duplicate_half_edge) and all(
        (u, v) in half_edges and (v, u) in half_edges for (u, v), c in edge_counts.items() if c == 2
    )
    components = len({_find(i) for i in range(v_count)})
    chi = v_count - e_count + f_count
    genus = (2 * components - chi) // 2 if (2 * components - chi) % 2 == 0 else -1

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross_12 = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross_12, axis=1)
    surface_area_mm2 = float(np.sum(tri_areas))

    # Signed tetrahedral volume & centroid (shift to mean vertex for numerical precision)
    origin = verts.mean(axis=0)
    a = v0 - origin
    b = v1 - origin
    c = v2 - origin
    tet_vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    tet_vols = tet_vol6 / 6.0
    volume_mm3 = float(np.sum(tet_vols))
    if volume_mm3 <= 1e-9:
        centroid = origin
    else:
        tet_centroids = 0.25 * (a + b + c)
        centroid = origin + (tet_vols[:, None] * tet_centroids).sum(axis=0) / volume_mm3

    # Exact tetrahedral inertia tensor about centroid (in g*mm^2; density_g_mm3 = density_kg_m3 * 1e-6)
    rho_g_mm3 = density_kg_m3 * 1e-6
    ac = v0 - centroid
    bc = v1 - centroid
    cc = v2 - centroid
    dv = np.einsum("ij,ij->i", ac, np.cross(bc, cc)) / 6.0

    def _second_moment(p_idx: int, q_idx: int) -> float:
        ap, bp, cp = ac[:, p_idx], bc[:, p_idx], cc[:, p_idx]
        aq, bq, cq = ac[:, q_idx], bc[:, q_idx], cc[:, q_idx]
        if p_idx == q_idx:
            term = ap * ap + bp * bp + cp * cp + (ap + bp + cp) ** 2
        else:
            term = (
                2.0 * (ap * aq + bp * bq + cp * cq)
                + (ap * bq + bp * aq)
                + (bp * cq + cp * bq)
                + (cp * aq + ap * cq)
            ) * 0.5
        return float(np.sum((dv / 20.0) * term))

    ix2 = _second_moment(0, 0)
    iy2 = _second_moment(1, 1)
    iz2 = _second_moment(2, 2)
    ixy = _second_moment(0, 1)
    ixz = _second_moment(0, 2)
    iyz = _second_moment(1, 2)

    inertia_mat = rho_g_mm3 * np.array(
        [
            [iy2 + iz2, -ixy, -ixz],
            [-ixy, ix2 + iz2, -iyz],
            [-ixz, -iyz, ix2 + iy2],
        ],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvalsh(inertia_mat)
    eigvals = np.maximum(eigvals, 0.0)

    volume_cm3 = volume_mm3 * 1e-3
    mass_g = volume_mm3 * rho_g_mm3
    bb_min = verts.min(axis=0)
    bb_max = verts.max(axis=0)
    size_mm = bb_max - bb_min

    watertight = bool(
        boundary_edges == 0 and non_manifold_edges == 0 and consistent_orient and volume_mm3 > 1e-6
    )

    return {
        "bbox_min_mm": _round_list(bb_min, 4),
        "bbox_max_mm": _round_list(bb_max, 4),
        "size_mm": _round_list(size_mm, 4),
        "centroid_mm": _round_list(centroid, 4),
        "volume_cm3": round(volume_cm3, 5),
        "surface_area_cm2": round(surface_area_mm2 * 1e-2, 4),
        "mass_g": round(mass_g, 4),
        "inertia_g_mm2": {
            "Ixx": round(float(inertia_mat[0, 0]), 3),
            "Iyy": round(float(inertia_mat[1, 1]), 3),
            "Izz": round(float(inertia_mat[2, 2]), 3),
            "principal": _round_list(eigvals, 3),
        },
        "mesh_stats": {
            "vertices": v_count,
            "edges": e_count,
            "faces": f_count,
            "connected_components": components,
            "euler_characteristic": chi,
            "genus": genus,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
            "consistent_orientation": consistent_orient,
            "watertight": watertight,
        },
        "_inertia_matrix_g_mm2": inertia_mat,
    }


def _evaluate_assembly(
    assembly_name: str,
    comp_specs: list[dict[str, Any]],
    feature_history: list[dict[str, Any]],
    revision: int,
    *,
    include_mesh: bool = False,
) -> dict[str, Any]:
    """Compute full geometry, inertia, clearance audit, and explode vectors for an assembly."""
    if not comp_specs:
        raise ValueError("Assembly must contain at least 1 component")
    if len(comp_specs) > _MAX_COMPONENTS:
        raise ValueError(f"Assembly exceeds maximum component count ({_MAX_COMPONENTS})")

    seen_ids: set[str] = set()
    evaluated_comps: list[dict[str, Any]] = []
    inertia_mats: list[np.ndarray] = []
    masses: list[float] = []
    centroids: list[np.ndarray] = []
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    for idx, raw_spec in enumerate(comp_specs):
        spec = _normalize_component_spec(raw_spec, idx)
        if spec["id"] in seen_ids:
            raise ValueError(f"Duplicate component id {spec['id']!r}")
        seen_ids.add(spec["id"])
        mat = MATERIAL_LIBRARY[spec["material"]]
        verts, faces = _build_world_mesh(spec)
        metrics = _analyze_mesh_and_inertia(verts, faces, mat["density_kg_m3"])
        imat = metrics.pop("_inertia_matrix_g_mm2")

        inertia_mats.append(imat)
        masses.append(float(metrics["mass_g"]))
        centroids.append(np.asarray(metrics["centroid_mm"], dtype=np.float64))
        all_mins.append(np.asarray(metrics["bbox_min_mm"], dtype=np.float64))
        all_maxs.append(np.asarray(metrics["bbox_max_mm"], dtype=np.float64))

        comp_out = dict(spec)
        comp_out["geometry_metrics"] = metrics
        if include_mesh:
            comp_out["mesh"] = {
                "vertices_mm": [[round(float(x), 4) for x in row] for row in verts],
                "faces": [[int(a), int(b), int(c)] for a, b, c in faces],
            }
        evaluated_comps.append(comp_out)

    total_mass_g = float(sum(masses))
    total_vol_cm3 = float(sum(c["geometry_metrics"]["volume_cm3"] for c in evaluated_comps))
    asm_min = np.min(np.vstack(all_mins), axis=0)
    asm_max = np.max(np.vstack(all_maxs), axis=0)
    asm_size = asm_max - asm_min
    asm_diag = float(np.linalg.norm(asm_size))

    if total_mass_g > 1e-12:
        cg = sum(m * c for m, c in zip(masses, centroids)) / total_mass_g
    else:
        cg = 0.5 * (asm_min + asm_max)

    # Parallel Axis Theorem for full-assembly inertia tensor about assembly CG
    asm_inertia = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for m, c, imat in zip(masses, centroids, inertia_mats):
        r = c - cg
        asm_inertia += imat + m * (float(np.dot(r, r)) * eye3 - np.outer(r, r))
    asm_eig = np.maximum(np.linalg.eigvalsh(asm_inertia), 0.0)

    # Deterministic explode vectors radiating outward from assembly centroid / mating axes
    geom_center = 0.5 * (asm_min + asm_max)
    anchor_idx = max(
        range(len(evaluated_comps)),
        key=lambda i: (1 if evaluated_comps[i]["grounded"] else 0, masses[i]),
    )
    explode_scale = max(20.0, 0.42 * asm_diag)
    for i, comp in enumerate(evaluated_comps):
        if i == anchor_idx and len(evaluated_comps) > 1:
            evec = np.zeros(3, dtype=np.float64)
        else:
            dvec = centroids[i] - geom_center
            mate_ax = comp.get("mate_axis")
            if mate_ax is not None and np.linalg.norm(mate_ax) > 1e-6:
                dir_vec = np.asarray(mate_ax, dtype=np.float64)
                dir_vec = dir_vec / np.linalg.norm(dir_vec)
                if np.linalg.norm(dvec) > 1e-3:
                    radial = dvec / np.linalg.norm(dvec)
                    dir_vec = 0.72 * dir_vec + 0.28 * radial
                    dir_vec = dir_vec / max(np.linalg.norm(dir_vec), 1e-9)
            elif np.linalg.norm(dvec) > 1e-3:
                dir_vec = dvec / np.linalg.norm(dvec)
            else:
                # Deterministic tie-break along +Z for concentric stacked parts
                dir_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            dist_factor = 0.55 + 0.65 * (float(np.linalg.norm(dvec)) / max(asm_diag, 1.0))
            if comp["type"] == "fastener":
                dist_factor *= 1.45
            evec = dir_vec * explode_scale * dist_factor
        comp["geometry_metrics"]["explode_vec_mm"] = _round_list(evec, 3)

    # Pairwise AABB clearance / contact / interference audit
    collisions: list[dict[str, Any]] = []
    fastener_engagements: list[dict[str, Any]] = []
    contacts: list[dict[str, Any]] = []
    min_clearance = float("inf")
    n_c = len(evaluated_comps)
    for i in range(n_c):
        for j in range(i + 1, n_c):
            ov = np.minimum(all_maxs[i], all_maxs[j]) - np.maximum(all_mins[i], all_mins[j])
            cid_i, cid_j = evaluated_comps[i]["id"], evaluated_comps[j]["id"]
            if float(ov[0]) > 1e-3 and float(ov[1]) > 1e-3 and float(ov[2]) > 1e-3:
                overlap_vol = float(ov[0] * ov[1] * ov[2])
                min_pen = float(np.min(ov))
                is_fastener = evaluated_comps[i]["type"] == "fastener" or evaluated_comps[j]["type"] == "fastener"
                entry = {
                    "pair": [cid_i, cid_j],
                    "min_penetration_mm": round(min_pen, 4),
                    "aabb_overlap_mm3": round(overlap_vol, 3),
                    "status": "fastener_engagement" if is_fastener else "collision",
                }
                if is_fastener:
                    fastener_engagements.append(entry)
                else:
                    collisions.append(entry)
                    min_clearance = min(min_clearance, -min_pen)
            else:
                gaps = np.maximum(0.0, -ov)
                gap_mm = float(np.linalg.norm(gaps))
                min_clearance = min(min_clearance, gap_mm)
                if gap_mm <= 0.15:
                    contacts.append({
                        "pair": [cid_i, cid_j],
                        "gap_mm": round(gap_mm, 4),
                        "status": "contact_mate",
                    })
    if not math.isfinite(min_clearance):
        min_clearance = 0.0

    all_watertight = all(c["geometry_metrics"]["mesh_stats"]["watertight"] for c in evaluated_comps)

    return {
        "assembly_name": assembly_name,
        "revision": revision,
        "feature_history": feature_history,
        "components": evaluated_comps,
        "assembly_metrics": {
            "component_count": n_c,
            "total_volume_cm3": round(total_vol_cm3, 5),
            "total_mass_g": round(total_mass_g, 4),
            "total_mass_kg": round(total_mass_g * 1e-3, 6),
            "center_of_gravity_mm": _round_list(cg, 4),
            "bbox_min_mm": _round_list(asm_min, 4),
            "bbox_max_mm": _round_list(asm_max, 4),
            "overall_size_mm": _round_list(asm_size, 4),
            "inertia_tensor_g_mm2": {
                "Ixx": round(float(asm_inertia[0, 0]), 3),
                "Iyy": round(float(asm_inertia[1, 1]), 3),
                "Izz": round(float(asm_inertia[2, 2]), 3),
            },
            "principal_inertia_g_mm2": _round_list(asm_eig, 3),
            "all_watertight": all_watertight,
        },
        "clearance_audit": {
            "collision_count": len(collisions),
            "collision_free": len(collisions) == 0,
            "collisions": collisions,
            "fastener_engagements": fastener_engagements,
            "contacts": contacts,
            "min_clearance_mm": round(min_clearance, 4),
        },
    }


def _extract_assembly_components(assembly: Any) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], int]:
    if not isinstance(assembly, dict) or not isinstance(assembly.get("components"), list):
        raise ValueError("Expected a valid assembly object containing a 'components' list")
    name = str(assembly.get("assembly_name", "exocore_assembly")).strip()[:100] or "exocore_assembly"
    raw_hist = assembly.get("feature_history", [])
    if not isinstance(raw_hist, list):
        raise ValueError("assembly.feature_history must be a list")
    rev = _req_int(assembly.get("revision", 1), "assembly.revision", min_val=1, max_val=100000)
    comps = [_normalize_component_spec(c, i) for i, c in enumerate(assembly["components"])]
    return name, comps, copy.deepcopy(raw_hist), rev


# ---------------------------------------------------------------------------
# 5. Action 1: create_or_edit_assembly
# ---------------------------------------------------------------------------


def _apply_edit(comps: list[dict[str, Any]], edit: dict[str, Any], step_no: int) -> dict[str, Any]:
    if not isinstance(edit, dict):
        raise ValueError(f"Edit #{step_no} must be a JSON object")
    op = edit.get("op")
    if not isinstance(op, str) or op not in _VALID_EDITS:
        raise ValueError(f"Unsupported edit op {op!r}. Valid: {sorted(_VALID_EDITS)}")

    def _find_idx(cid: Any) -> int:
        target_id = _req_id(cid, "edit.component_id")
        for idx, c in enumerate(comps):
            if c["id"] == target_id:
                return idx
        raise ValueError(f"Component {target_id!r} not found in assembly")

    if op == "add":
        comp_raw = edit.get("component")
        if not isinstance(comp_raw, dict):
            raise ValueError("add edit requires a 'component' object")
        spec = _normalize_component_spec(comp_raw, len(comps))
        if any(c["id"] == spec["id"] for c in comps):
            raise ValueError(f"Cannot add duplicate component id {spec['id']!r}")
        comps.append(spec)
        return {"step": step_no, "op": "add", "component_id": spec["id"], "type": spec["type"], "material": spec["material"]}

    if op == "remove":
        idx = _find_idx(edit.get("component_id"))
        removed = comps.pop(idx)
        return {"step": step_no, "op": "remove", "component_id": removed["id"]}

    idx = _find_idx(edit.get("component_id"))
    comp = comps[idx]

    if op == "move":
        if "delta_mm" in edit:
            delta = _req_vec3(edit["delta_mm"], "edit.delta_mm")
            comp["position_mm"] = [round(comp["position_mm"][k] + delta[k], 6) for k in range(3)]
            return {"step": step_no, "op": "move", "component_id": comp["id"], "delta_mm": delta, "new_position_mm": comp["position_mm"]}
        if "position_mm" in edit:
            pos = _req_vec3(edit["position_mm"], "edit.position_mm")
            comp["position_mm"] = pos
            return {"step": step_no, "op": "move", "component_id": comp["id"], "new_position_mm": pos}
        raise ValueError("move edit requires 'delta_mm' or 'position_mm'")

    if op == "rotate":
        if "delta_deg" in edit:
            delta = _req_vec3(edit["delta_deg"], "edit.delta_deg")
            comp["rotation_deg"] = [round(comp["rotation_deg"][k] + delta[k], 6) for k in range(3)]
            return {"step": step_no, "op": "rotate", "component_id": comp["id"], "delta_deg": delta, "new_rotation_deg": comp["rotation_deg"]}
        if "rotation_deg" in edit:
            rot = _req_vec3(edit["rotation_deg"], "edit.rotation_deg")
            comp["rotation_deg"] = rot
            return {"step": step_no, "op": "rotate", "component_id": comp["id"], "new_rotation_deg": rot}
        raise ValueError("rotate edit requires 'delta_deg' or 'rotation_deg'")

    if op == "resize":
        new_dims = edit.get("dimensions_mm")
        if not isinstance(new_dims, dict) or not new_dims:
            raise ValueError("resize edit requires non-empty 'dimensions_mm' object")
        merged = dict(comp)
        merged["dimensions_mm"] = {**comp["dimensions_mm"], **new_dims}
        comps[idx] = _normalize_component_spec(merged, idx)
        return {"step": step_no, "op": "resize", "component_id": comp["id"], "updated_dimensions_mm": comps[idx]["dimensions_mm"]}

    if op == "set_material":
        new_mat = _req_material(edit.get("material"))
        old_mat = comp["material"]
        comp["material"] = new_mat
        return {"step": step_no, "op": "set_material", "component_id": comp["id"], "old_material": old_mat, "new_material": new_mat}

    if op == "swap_component":
        replacement = edit.get("replacement")
        if not isinstance(replacement, dict):
            raise ValueError("swap_component edit requires 'replacement' object")
        merged = {
            **comp,
            **replacement,
            "id": comp["id"],
            "position_mm": replacement.get("position_mm", comp["position_mm"]),
            "rotation_deg": replacement.get("rotation_deg", comp["rotation_deg"]),
        }
        comps[idx] = _normalize_component_spec(merged, idx)
        return {"step": step_no, "op": "swap_component", "component_id": comp["id"], "new_type": comps[idx]["type"], "new_material": comps[idx]["material"]}

    if op == "mate_to_face":
        t_idx = _find_idx(edit.get("target_id"))
        if t_idx == idx:
            raise ValueError("Cannot mate a component to itself")
        face = edit.get("face", "+z")
        if not isinstance(face, str) or face not in _VALID_FACES:
            raise ValueError(f"mate_to_face.face must be one of {sorted(_VALID_FACES)}")
        offset = _req_float(edit.get("offset_mm", 0.0), "edit.offset_mm", min_val=-1000.0, max_val=1000.0)
        align_axes = bool(edit.get("align_centroid", False))

        src_v, _ = _build_world_mesh(comp)
        tgt_v, _ = _build_world_mesh(comps[t_idx])
        src_min, src_max = src_v.min(axis=0), src_v.max(axis=0)
        tgt_min, tgt_max = tgt_v.min(axis=0), tgt_v.max(axis=0)
        src_mid = 0.5 * (src_min + src_max)
        tgt_mid = 0.5 * (tgt_min + tgt_max)

        axis_map = {"x": 0, "y": 1, "z": 2}
        sign = 1.0 if face[0] == "+" else -1.0
        ax = axis_map[face[1]]
        delta = np.zeros(3, dtype=np.float64)
        if sign > 0:
            delta[ax] = (tgt_max[ax] + offset) - src_min[ax]
        else:
            delta[ax] = (tgt_min[ax] - offset) - src_max[ax]
        if align_axes:
            for k in range(3):
                if k != ax:
                    delta[k] = tgt_mid[k] - src_mid[k]
        comp["position_mm"] = [round(comp["position_mm"][k] + float(delta[k]), 4) for k in range(3)]
        mate_vec = [0.0, 0.0, 0.0]
        mate_vec[ax] = sign
        comp["mate_axis"] = mate_vec
        return {
            "step": step_no,
            "op": "mate_to_face",
            "component_id": comp["id"],
            "target_id": comps[t_idx]["id"],
            "face": face,
            "offset_mm": offset,
            "new_position_mm": comp["position_mm"],
        }

    raise ValueError(f"Unhandled edit op {op!r}")


def _action_create_or_edit_assembly(params: dict[str, Any]) -> dict[str, Any]:
    include_mesh = bool(params.get("include_mesh", False))
    if "assembly" in params and params["assembly"] is not None:
        asm_name, comps, history, rev = _extract_assembly_components(params["assembly"])
        if "assembly_name" in params:
            asm_name = str(params["assembly_name"]).strip()[:100] or asm_name
    else:
        asm_name = str(params.get("assembly_name", "exocore_assembly")).strip()[:100] or "exocore_assembly"
        raw_comps = params.get("components")
        if not isinstance(raw_comps, list) or not raw_comps:
            raise ValueError("Provide either 'assembly' to edit or a non-empty 'components' list to create")
        if len(raw_comps) > _MAX_COMPONENTS:
            raise ValueError(f"Too many components (max {_MAX_COMPONENTS})")
        comps = [_normalize_component_spec(c, i) for i, c in enumerate(raw_comps)]
        history = [
            {
                "step": 1,
                "op": "create_assembly",
                "assembly_name": asm_name,
                "component_ids": [c["id"] for c in comps],
            }
        ]
        rev = 1

    edits = params.get("edits", [])
    if edits is not None:
        if not isinstance(edits, list) or len(edits) > _MAX_EDITS:
            raise ValueError(f"edits must be a list of at most {_MAX_EDITS} operations")
        for edit in edits:
            step_no = len(history) + 1
            rec = _apply_edit(comps, edit, step_no)
            history.append(rec)
            rev += 1

    return _evaluate_assembly(asm_name, comps, history, rev, include_mesh=include_mesh)


# ---------------------------------------------------------------------------
# 6. Action 3: run_fea_stress_analysis (Component + Full Assembly Stiffness)
# ---------------------------------------------------------------------------


def _section_properties_mm(comp: dict[str, Any]) -> dict[str, float]:
    """Compute realistic cross-section area, second moment I, torsion constant J, and span L (mm)."""
    ptype = comp["type"]
    d = comp["dimensions_mm"]
    size = comp["geometry_metrics"]["size_mm"]
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    span = max(sx, sy, sz, 1.0)

    if ptype == "box":
        b, h, ln = float(d["width_mm"]), float(d["height_mm"]), float(d["length_mm"])
        area = b * h
        inertia = b * (h ** 3) / 12.0
        a_l, b_s = max(b, h), min(b, h)
        beta = (1.0 / 3.0) * (1.0 - 0.63 * (b_s / a_l) * (1.0 - (b_s / a_l) ** 4 / 12.0))
        j_tor = max(beta * a_l * (b_s ** 3), 1e-3)
        c_dist = 0.5 * h
        k_shear = 1.5
        span = ln
    elif ptype == "plate":
        b, h, ln = float(d["width_mm"]), float(d["thickness_mm"]), float(d["length_mm"])
        area = b * h
        inertia = b * (h ** 3) / 12.0
        j_tor = max((1.0 / 3.0) * b * (h ** 3), 1e-3)
        c_dist = 0.5 * h
        k_shear = 1.5
        span = ln
    elif ptype in ("cylinder", "shaft"):
        r = 0.5 * float(d["diameter_mm"])
        area = math.pi * r * r
        inertia = 0.25 * math.pi * (r ** 4)
        j_tor = 0.5 * math.pi * (r ** 4)
        c_dist = r
        k_shear = 4.0 / 3.0
        span = float(d["length_mm"])
    elif ptype in ("tube", "bearing"):
        ro = 0.5 * float(d["outer_diameter_mm"])
        ri = 0.5 * float(d["inner_diameter_mm"])
        area = math.pi * (ro ** 2 - ri ** 2)
        inertia = 0.25 * math.pi * (ro ** 4 - ri ** 4)
        j_tor = 0.5 * math.pi * (ro ** 4 - ri ** 4)
        c_dist = ro
        k_shear = 2.0
        span = float(d.get("length_mm", d.get("width_mm", ro * 2.0)))
    elif ptype == "l_bracket":
        lx, b, lz, t = float(d["length_mm"]), float(d["width_mm"]), float(d["height_mm"]), float(d["thickness_mm"])
        # Critical bending section at the corner leg root (width b x thickness t)
        area = b * t
        inertia = b * (t ** 3) / 12.0
        j_tor = max((1.0 / 3.0) * b * (t ** 3), 1e-3)
        c_dist = 0.5 * t
        k_shear = 1.5
        span = max(lx, lz) - 0.5 * t
    elif ptype == "flange":
        ro = 0.5 * float(d["collar_diameter_mm"])
        ri = 0.5 * float(d["bore_diameter_mm"])
        area = math.pi * (ro ** 2 - ri ** 2)
        inertia = 0.25 * math.pi * (ro ** 4 - ri ** 4)
        j_tor = 0.5 * math.pi * (ro ** 4 - ri ** 4)
        c_dist = ro
        k_shear = 2.0
        span = float(d["height_mm"])
    elif ptype == "heatsink":
        lx, ly, lz = float(d["length_mm"]), float(d["width_mm"]), float(d["height_mm"])
        bt, fc, ft = float(d["base_thickness_mm"]), int(d["fin_count"]), float(d["fin_thickness_mm"])
        fh = lz - bt
        a_base = lx * bt
        a_fins = fc * ft * fh
        area = a_base + a_fins
        y_bar = (a_base * (0.5 * bt) + a_fins * (bt + 0.5 * fh)) / max(area, 1e-6)
        i_base = lx * (bt ** 3) / 12.0 + a_base * ((y_bar - 0.5 * bt) ** 2)
        i_fins = fc * (ft * (fh ** 3) / 12.0) + a_fins * ((bt + 0.5 * fh - y_bar) ** 2)
        inertia = i_base + i_fins
        j_tor = max((1.0 / 3.0) * lx * (bt ** 3) + fc * (1.0 / 3.0) * fh * (ft ** 3), 1e-3)
        c_dist = max(y_bar, lz - y_bar)
        k_shear = 1.5
        span = ly
    elif ptype in ("enclosure", "duct"):
        w = float(d["width_mm"])
        h = float(d["height_mm"])
        t = float(d["wall_thickness_mm"])
        wi, hi = max(1.0, w - 2.0 * t), max(1.0, h - 2.0 * t)
        area = w * h - wi * hi
        inertia = (w * (h ** 3) - wi * (hi ** 3)) / 12.0
        # Bredt thin-wall closed-section torsion
        am = max(1.0, (w - t) * (h - t))
        perim = max(1.0, 2.0 * ((w - t) + (h - t)))
        j_tor = 4.0 * (am ** 2) * t / perim
        c_dist = 0.5 * h
        k_shear = 2.0
        span = float(d["length_mm"])
    elif ptype == "gear":
        rp = 0.5 * float(d["module_mm"]) * int(d["teeth"])
        rb = 0.5 * float(d["bore_diameter_mm"])
        fw = float(d["face_width_mm"])
        area = math.pi * max(1.0, rp ** 2 - rb ** 2)
        inertia = 0.25 * math.pi * max(1.0, rp ** 4 - rb ** 4)
        j_tor = 0.5 * math.pi * max(1.0, rp ** 4 - rb ** 4)
        c_dist = rp
        k_shear = 4.0 / 3.0
        span = fw
    elif ptype == "fastener":
        td = float(d["thread_diameter_mm"])
        pitch = 0.7 if td <= 4.5 else (1.0 if td <= 6.5 else 1.25)
        d_eff = max(0.5, td - 0.9382 * pitch)
        r_eff = 0.5 * d_eff
        area = math.pi * r_eff * r_eff
        inertia = 0.25 * math.pi * (r_eff ** 4)
        j_tor = 0.5 * math.pi * (r_eff ** 4)
        c_dist = r_eff
        k_shear = 4.0 / 3.0
        span = float(d["length_mm"])
    elif ptype == "extrusion_2020":
        w, h, ln = float(d["width_mm"]), float(d["height_mm"]), float(d["length_mm"])
        scale_x, scale_y = w / 20.0, h / 20.0
        area = 162.0 * scale_x * scale_y
        inertia = 7000.0 * scale_x * (scale_y ** 3)
        j_tor = 9500.0 * scale_x * (scale_y ** 3)
        c_dist = 0.5 * h
        k_shear = 1.8
        span = ln
    else:
        area = max(sx * sy, 1.0)
        inertia = max(sx * (sy ** 3) / 12.0, 1.0)
        j_tor = inertia
        c_dist = 0.5 * sy
        k_shear = 1.5

    area = max(area, 0.25)
    inertia = max(inertia, 0.05)
    r_gyr = math.sqrt(inertia / area)
    return {
        "area_mm2": area,
        "inertia_mm4": inertia,
        "torsion_j_mm4": max(j_tor, 0.05),
        "c_outer_mm": max(c_dist, 0.25),
        "r_gyr_mm": max(r_gyr, 0.1),
        "k_shear": k_shear,
        "span_mm": max(span, 2.0),
    }


def _solve_beam_fem_1d(
    e_mpa: float,
    area_mm2: float,
    inertia_mm4: float,
    span_mm: float,
    f_axial_n: float,
    f_transverse_n: float,
    m_ext_nmm: float,
    support_type: str,
    n_elem: int = 8,
) -> dict[str, float]:
    """Assemble and solve a multi-element 3-DOF/node (u, w, theta) Euler-Bernoulli beam FEM."""
    n_nodes = n_elem + 1
    n_dof = 3 * n_nodes
    le = span_mm / n_elem
    k_global = np.zeros((n_dof, n_dof), dtype=np.float64)
    f_global = np.zeros(n_dof, dtype=np.float64)

    ea_l = e_mpa * area_mm2 / le
    ei = e_mpa * inertia_mm4
    c1 = 12.0 * ei / (le ** 3)
    c2 = 6.0 * ei / (le ** 2)
    c3 = 4.0 * ei / le
    c4 = 2.0 * ei / le

    ke = np.array(
        [
            [ea_l, 0.0, 0.0, -ea_l, 0.0, 0.0],
            [0.0, c1, c2, 0.0, -c1, c2],
            [0.0, c2, c3, 0.0, -c2, c4],
            [-ea_l, 0.0, 0.0, ea_l, 0.0, 0.0],
            [0.0, -c1, -c2, 0.0, c1, -c2],
            [0.0, c2, c4, 0.0, -c2, c3],
        ],
        dtype=np.float64,
    )

    for e in range(n_elem):
        dofs = [3 * e, 3 * e + 1, 3 * e + 2, 3 * (e + 1), 3 * (e + 1) + 1, 3 * (e + 1) + 2]
        k_global[np.ix_(dofs, dofs)] += ke

    if support_type == "simply_supported":
        mid = n_nodes // 2
        f_global[3 * mid + 1] += f_transverse_n
        f_global[3 * mid + 2] += m_ext_nmm
        f_global[3 * (n_nodes - 1)] += f_axial_n
        fixed_dofs = [0, 1, 3 * (n_nodes - 1) + 1]
    elif support_type == "fixed_fixed":
        mid = n_nodes // 2
        f_global[3 * mid + 1] += f_transverse_n
        f_global[3 * mid + 2] += m_ext_nmm
        f_global[3 * mid] += f_axial_n
        fixed_dofs = [0, 1, 2, 3 * (n_nodes - 1), 3 * (n_nodes - 1) + 1, 3 * (n_nodes - 1) + 2]
    else:
        # Cantilever or axial_column: fixed at node 0, loaded at tip node N
        tip = n_nodes - 1
        f_global[3 * tip] += f_axial_n
        f_global[3 * tip + 1] += f_transverse_n
        f_global[3 * tip + 2] += m_ext_nmm
        fixed_dofs = [0, 1, 2]

    free_dofs = [i for i in range(n_dof) if i not in fixed_dofs]
    k_ff = k_global[np.ix_(free_dofs, free_dofs)]
    f_f = f_global[free_dofs]
    u = np.zeros(n_dof, dtype=np.float64)
    u[free_dofs] = np.linalg.solve(k_ff, f_f)

    # Reactions and equilibrium check
    reactions = k_global @ u - f_global
    rx_sum = float(np.sum(reactions[0::3]) + np.sum(f_global[0::3]))
    ry_sum = float(np.sum(reactions[1::3]) + np.sum(f_global[1::3]))
    eq_residual = math.hypot(rx_sum, ry_sum)

    # Compute exact element end bending moments and shear forces
    max_moment = abs(m_ext_nmm)
    max_shear = 0.0
    max_axial = abs(f_axial_n)
    for e in range(n_elem):
        dofs = [3 * e, 3 * e + 1, 3 * e + 2, 3 * (e + 1), 3 * (e + 1) + 1, 3 * (e + 1) + 2]
        fe_local = ke @ u[dofs]
        max_axial = max(max_axial, abs(float(fe_local[0])), abs(float(fe_local[3])))
        max_shear = max(max_shear, abs(float(fe_local[1])), abs(float(fe_local[4])))
        max_moment = max(max_moment, abs(float(fe_local[2])), abs(float(fe_local[5])))

    max_deflection_mm = float(np.max(np.abs(u[1::3])))
    max_axial_disp_mm = float(np.max(np.abs(u[0::3])))
    return {
        "max_deflection_mm": max_deflection_mm,
        "max_axial_disp_mm": max_axial_disp_mm,
        "max_moment_nmm": max_moment,
        "max_shear_n": max_shear,
        "max_axial_n": max_axial,
        "reaction_shear_n": float(np.sum(np.abs(reactions[1::3]))),
        "equilibrium_residual_n": eq_residual,
    }


def _solve_assembly_load_path_fem(
    comps: list[dict[str, Any]],
    comp_loads: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Build and solve a multi-node structural assembly stiffness system [K]{u}={F} across components."""
    n = len(comps)
    if n == 0:
        return {"nodes": 0, "max_nodal_deflection_mm": 0.0, "equilibrium_residual_n": 0.0, "node_displacements_mm": {}}

    # Anchor grounded or heaviest structural component
    anchor_idx = max(
        range(n),
        key=lambda i: (1 if comps[i]["grounded"] else 0, comps[i]["geometry_metrics"]["mass_g"]),
    )
    centroids = [np.asarray(c["geometry_metrics"]["centroid_mm"], dtype=np.float64) for c in comps]

    # Build spanning structural load-path graph connecting every component to nearest grounded/parent node
    n_dof = 2 * n  # transverse deflection w_i and rotation theta_i along primary load path
    k_mat = np.zeros((n_dof, n_dof), dtype=np.float64)
    f_vec = np.zeros(n_dof, dtype=np.float64)

    edges_added: set[tuple[int, int]] = set()
    # Connect pairs in contact/near contact first, then ensure connectivity to anchor
    for i in range(n):
        min_i = np.asarray(comps[i]["geometry_metrics"]["bbox_min_mm"])
        max_i = np.asarray(comps[i]["geometry_metrics"]["bbox_max_mm"])
        for j in range(i + 1, n):
            min_j = np.asarray(comps[j]["geometry_metrics"]["bbox_min_mm"])
            max_j = np.asarray(comps[j]["geometry_metrics"]["bbox_max_mm"])
            gap = float(np.linalg.norm(np.maximum(0.0, np.maximum(min_i - max_j, min_j - max_i))))
            if gap <= 5.0:
                edges_added.add((i, j))

    # Ensure every component connects to anchor via nearest neighbor chain if disconnected
    visited = {anchor_idx}
    changed = True
    while changed:
        changed = False
        for i, j in list(edges_added):
            if i in visited and j not in visited:
                visited.add(j)
                changed = True
            elif j in visited and i not in visited:
                visited.add(i)
                changed = True
    for i in range(n):
        if i not in visited:
            nearest = min(visited, key=lambda v: float(np.linalg.norm(centroids[i] - centroids[v])))
            a, b = (i, nearest) if i < nearest else (nearest, i)
            edges_added.add((a, b))
            visited.add(i)

    for i, j in sorted(edges_added):
        sec_i = _section_properties_mm(comps[i])
        sec_j = _section_properties_mm(comps[j])
        e_i = MATERIAL_LIBRARY[comps[i]["material"]]["youngs_modulus_gpa"] * 1e3
        e_j = MATERIAL_LIBRARY[comps[j]["material"]]["youngs_modulus_gpa"] * 1e3
        ei_eff = 2.0 * (e_i * sec_i["inertia_mm4"]) * (e_j * sec_j["inertia_mm4"]) / max(
            e_i * sec_i["inertia_mm4"] + e_j * sec_j["inertia_mm4"], 1e-6
        )
        le = max(float(np.linalg.norm(centroids[j] - centroids[i])), 5.0)
        c1 = 12.0 * ei_eff / (le ** 3)
        c2 = 6.0 * ei_eff / (le ** 2)
        c3 = 4.0 * ei_eff / le
        c4 = 2.0 * ei_eff / le
        ke = np.array(
            [
                [c1, c2, -c1, c2],
                [c2, c3, -c2, c4],
                [-c1, -c2, c1, -c2],
                [c2, c4, -c2, c3],
            ],
            dtype=np.float64,
        )
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        k_mat[np.ix_(dofs, dofs)] += ke

    for i, c in enumerate(comps):
        ld = comp_loads[c["id"]]
        f_vec[2 * i] += ld["f_transverse_n"]
        f_vec[2 * i + 1] += ld["m_ext_nmm"]

    fixed = [2 * anchor_idx, 2 * anchor_idx + 1]
    free = [d for d in range(n_dof) if d not in fixed]
    u = np.zeros(n_dof, dtype=np.float64)
    if free:
        k_ff = k_mat[np.ix_(free, free)]
        # Regularize tiny rotational singularities if any
        diag_scale = max(float(np.max(np.diag(k_ff))), 1.0)
        u[free] = np.linalg.solve(k_ff + np.eye(len(free)) * (1e-12 * diag_scale), f_vec[free])
    reactions = k_mat @ u - f_vec
    eq_res = abs(float(np.sum(reactions[0::2]) + np.sum(f_vec[0::2])))
    node_disp = {comps[i]["id"]: round(abs(float(u[2 * i])), 6) for i in range(n)}
    return {
        "anchor_component_id": comps[anchor_idx]["id"],
        "nodes": n,
        "load_path_links": len(edges_added),
        "max_nodal_deflection_mm": round(float(np.max(np.abs(u[0::2]))), 6),
        "equilibrium_residual_n": round(eq_res, 9),
        "node_displacements_mm": node_disp,
    }


def _parse_load_cases(raw_loads: Any, comps: list[dict[str, Any]], scope: str, comp_id: str | None) -> dict[str, dict[str, float]]:
    """Aggregate normalized load vectors per component."""
    comp_map = {c["id"]: c for c in comps}
    default_target = comp_id if (scope == "component" and comp_id) else next(
        (c["id"] for c in comps if not c["grounded"] and c["type"] != "fastener"),
        comps[0]["id"],
    )

    if raw_loads is None:
        cases = [{"component_id": default_target, "force_n": [0.0, 0.0, -50.0], "support_type": "cantilever"}]
    elif isinstance(raw_loads, dict):
        cases = [raw_loads]
    elif isinstance(raw_loads, list):
        if not raw_loads:
            raise ValueError("load_cases list cannot be empty")
        cases = raw_loads
    else:
        raise ValueError("load_cases must be an object or list of objects")

    agg: dict[str, dict[str, float]] = {}
    for c in comps:
        # Include 1g self-weight baseline
        mass_kg = float(c["geometry_metrics"]["mass_g"]) * 1e-3
        agg[c["id"]] = {
            "f_axial_n": 0.0,
            "f_transverse_n": mass_kg * 9.80665,
            "f_shear_total_n": mass_kg * 9.80665,
            "torque_nmm": 0.0,
            "m_ext_nmm": 0.0,
            "delta_temp_c": 0.0,
            "constrained_thermal": 0.0,
            "support_type_code": 0.0,  # 0=cantilever, 1=simply_supported, 2=fixed_fixed, 3=axial_column
        }

    support_codes = {"cantilever": 0.0, "simply_supported": 1.0, "fixed_fixed": 2.0, "axial_column": 3.0}
    for idx, lc in enumerate(cases):
        if not isinstance(lc, dict):
            raise ValueError(f"load_cases[{idx}] must be an object")
        tid = lc.get("component_id", default_target)
        if tid not in comp_map:
            raise ValueError(f"load_cases[{idx}].component_id {tid!r} not in scope")
        support = str(lc.get("support_type", "cantilever"))
        if support not in support_codes:
            raise ValueError(f"Unsupported support_type {support!r}. Valid: {sorted(support_codes)}")

        raw_f = lc.get("force_n", [0.0, 0.0, -50.0])
        if isinstance(raw_f, (int, float)) and not isinstance(raw_f, bool):
            fx, fy, fz = 0.0, 0.0, _req_float(raw_f, "force_n", min_val=-1e7, max_val=1e7)
        else:
            fx, fy, fz = _req_vec3(raw_f, f"load_cases[{idx}].force_n")

        raw_t = lc.get("torque_nm", 0.0)
        if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool):
            torque_nmm = abs(_req_float(raw_t, "torque_nm", min_val=-1e6, max_val=1e6)) * 1e3
        else:
            tv = _req_vec3(raw_t, f"load_cases[{idx}].torque_nm")
            torque_nmm = math.sqrt(tv[0] ** 2 + tv[1] ** 2 + tv[2] ** 2) * 1e3

        raw_m = lc.get("moment_nm", 0.0)
        if isinstance(raw_m, (int, float)) and not isinstance(raw_m, bool):
            m_ext_nmm = abs(_req_float(raw_m, "moment_nm", min_val=-1e6, max_val=1e6)) * 1e3
        else:
            mv = _req_vec3(raw_m, f"load_cases[{idx}].moment_nm")
            m_ext_nmm = math.sqrt(mv[0] ** 2 + mv[1] ** 2 + mv[2] ** 2) * 1e3

        dt_c = _req_float(lc.get("delta_temp_c", 0.0), f"load_cases[{idx}].delta_temp_c", min_val=-200.0, max_val=1000.0)
        grav_g = _req_float(lc.get("gravity_g", 1.0), f"load_cases[{idx}].gravity_g", min_val=0.0, max_val=100.0)

        entry = agg[tid]
        # Replace default 1g if custom gravity specified
        mass_kg = float(comp_map[tid]["geometry_metrics"]["mass_g"]) * 1e-3
        entry["f_transverse_n"] += (grav_g - 1.0) * mass_kg * 9.80665
        if support == "axial_column":
            entry["f_axial_n"] += math.sqrt(fx * fx + fy * fy + fz * fz)
        else:
            entry["f_axial_n"] += abs(fx)
            f_trans = math.hypot(fy, fz)
            entry["f_transverse_n"] += f_trans
        entry["f_shear_total_n"] += math.sqrt(fx * fx + fy * fy + fz * fz)
        entry["torque_nmm"] += torque_nmm
        entry["m_ext_nmm"] += m_ext_nmm
        entry["delta_temp_c"] = max(entry["delta_temp_c"], abs(dt_c))
        entry["constrained_thermal"] = 1.0 if lc.get("constrained_thermal", False) else entry["constrained_thermal"]
        entry["support_type_code"] = support_codes[support]

    # Propagate load path reaction share across supporting assembly components in assembly scope
    if scope == "assembly" and len(comps) > 1:
        total_ext_trans = sum(agg[c["id"]]["f_transverse_n"] for c in comps)
        total_ext_axial = sum(agg[c["id"]]["f_axial_n"] for c in comps)
        for c in comps:
            if c["grounded"] or c["type"] in ("plate", "l_bracket", "extrusion_2020"):
                agg[c["id"]]["f_transverse_n"] = max(agg[c["id"]]["f_transverse_n"], 0.65 * total_ext_trans)
                agg[c["id"]]["f_axial_n"] = max(agg[c["id"]]["f_axial_n"], 0.65 * total_ext_axial)
                agg[c["id"]]["f_shear_total_n"] = max(agg[c["id"]]["f_shear_total_n"], 0.65 * (total_ext_trans + total_ext_axial))
    return agg


def _action_run_fea_stress_analysis(params: dict[str, Any]) -> dict[str, Any]:
    asm_name, raw_comps, hist, rev = _extract_assembly_components(params.get("assembly"))
    evaluated = _evaluate_assembly(asm_name, raw_comps, hist, rev)
    scope = str(params.get("scope", "assembly"))
    if scope not in ("assembly", "component"):
        raise ValueError("scope must be 'assembly' or 'component'")
    target_fos = _req_float(params.get("target_fos", 2.0), "target_fos", min_val=1.0, max_val=100.0)

    comp_id = params.get("component_id")
    if scope == "component":
        cid = _req_id(comp_id, "component_id")
        target_comps = [c for c in evaluated["components"] if c["id"] == cid]
        if not target_comps:
            raise ValueError(f"Component {cid!r} not found in assembly")
    else:
        cid = None
        target_comps = list(evaluated["components"])

    comp_loads = _parse_load_cases(params.get("load_cases"), target_comps, scope, cid)
    code_to_support = {0.0: "cantilever", 1.0: "simply_supported", 2.0: "fixed_fixed", 3.0: "axial_column"}
    k_eff_map = {"cantilever": 2.0, "simply_supported": 1.0, "fixed_fixed": 0.5, "axial_column": 1.0}

    component_results: list[dict[str, Any]] = []
    stress_heatmap: dict[str, float] = {}

    for c in target_comps:
        mat = MATERIAL_LIBRARY[c["material"]]
        e_mpa = mat["youngs_modulus_gpa"] * 1e3
        sy_mpa = mat["yield_strength_mpa"]
        cte_per_k = mat["cte_um_mk"] * 1e-6
        sec = _section_properties_mm(c)
        ld = comp_loads[c["id"]]
        sup = code_to_support[ld["support_type_code"]]

        fem = _solve_beam_fem_1d(
            e_mpa=e_mpa,
            area_mm2=sec["area_mm2"],
            inertia_mm4=sec["inertia_mm4"],
            span_mm=sec["span_mm"],
            f_axial_n=ld["f_axial_n"],
            f_transverse_n=ld["f_transverse_n"],
            m_ext_nmm=ld["m_ext_nmm"],
            support_type=sup,
            n_elem=8,
        )

        sigma_axial = fem["max_axial_n"] / sec["area_mm2"]
        sigma_bending = fem["max_moment_nmm"] * sec["c_outer_mm"] / sec["inertia_mm4"]
        restraint = 1.0 if ld["constrained_thermal"] > 0.5 else 0.0
        sigma_thermal = restraint * e_mpa * cte_per_k * ld["delta_temp_c"]
        tau_transverse = sec["k_shear"] * fem["max_shear_n"] / sec["area_mm2"]
        tau_torsion = ld["torque_nmm"] * sec["c_outer_mm"] / sec["torsion_j_mm4"]

        sigma_x = sigma_axial + sigma_bending + sigma_thermal
        sigma_y = 0.0
        tau_xy = tau_transverse + tau_torsion
        sigma_vm = math.sqrt(sigma_x * sigma_x - sigma_x * sigma_y + sigma_y * sigma_y + 3.0 * tau_xy * tau_xy)

        fos = min(999.0, sy_mpa / max(sigma_vm, 1e-9))

        # Euler & Johnson column buckling
        k_eff = k_eff_map[sup]
        slenderness = (k_eff * sec["span_mm"]) / sec["r_gyr_mm"]
        c_crit = math.sqrt(2.0 * (math.pi ** 2) * e_mpa / sy_mpa)
        if slenderness >= c_crit:
            buckling_regime = "euler_slender"
            p_cr_n = (math.pi ** 2) * e_mpa * sec["inertia_mm4"] / ((k_eff * sec["span_mm"]) ** 2)
        else:
            buckling_regime = "johnson_intermediate"
            p_cr_n = sec["area_mm2"] * sy_mpa * (1.0 - (sy_mpa * (slenderness ** 2)) / (4.0 * (math.pi ** 2) * e_mpa))
        p_cr_n = max(p_cr_n, 1.0)
        f_comp = max(ld["f_axial_n"], 1e-9)
        buckling_fos = min(999.0, p_cr_n / f_comp)

        utilization = min(1.0, sigma_vm / max(sy_mpa / target_fos, 1e-6))
        heatmap_val = round(min(1.0, max(0.0, sigma_vm / max(sy_mpa, 1e-6))), 4)
        stress_heatmap[c["id"]] = heatmap_val

        component_results.append({
            "component_id": c["id"],
            "name": c["name"],
            "type": c["type"],
            "material": c["material"],
            "yield_strength_mpa": sy_mpa,
            "support_type": sup,
            "section_properties": {
                "area_mm2": round(sec["area_mm2"], 3),
                "inertia_mm4": round(sec["inertia_mm4"], 3),
                "torsion_j_mm4": round(sec["torsion_j_mm4"], 3),
                "span_mm": round(sec["span_mm"], 3),
            },
            "stresses_mpa": {
                "axial": round(sigma_axial, 4),
                "bending": round(sigma_bending, 4),
                "thermal": round(sigma_thermal, 4),
                "transverse_shear": round(tau_transverse, 4),
                "torsional_shear": round(tau_torsion, 4),
                "von_mises": round(sigma_vm, 4),
            },
            "deflection_mm": round(fem["max_deflection_mm"], 6),
            "axial_displacement_mm": round(fem["max_axial_disp_mm"], 6),
            "equilibrium_residual_n": round(fem["equilibrium_residual_n"], 9),
            "buckling": {
                "regime": buckling_regime,
                "slenderness_ratio": round(slenderness, 3),
                "critical_load_n": round(p_cr_n, 2),
                "buckling_fos": round(buckling_fos, 3),
            },
            "factor_of_safety": round(fos, 4),
            "utilization_vs_allowable": round(utilization, 4),
            "heatmap_value": heatmap_val,
            "passed": bool(fos >= target_fos and buckling_fos >= target_fos),
        })

    # Bolted joint shear, bearing, and edge-tearout analysis when fasteners exist
    fasteners = [c for c in target_comps if c["type"] == "fastener"]
    non_fasteners = [c for c in target_comps if c["type"] != "fastener"]
    bolted_joint_audit: dict[str, Any] = {"present": False}
    if fasteners:
        n_bolts = len(fasteners)
        total_joint_shear = max(
            sum(comp_loads[c["id"]]["f_shear_total_n"] for c in non_fasteners) if non_fasteners else sum(comp_loads[f["id"]]["f_shear_total_n"] for f in fasteners),
            10.0,
        )
        bolt_d = float(fasteners[0]["dimensions_mm"]["thread_diameter_mm"])
        bolt_sec = _section_properties_mm(fasteners[0])
        bolt_sy = MATERIAL_LIBRARY[fasteners[0]["material"]]["yield_strength_mpa"]
        plate_ref = next((c for c in non_fasteners if c["type"] in ("plate", "l_bracket", "box")), non_fasteners[0] if non_fasteners else fasteners[0])
        plate_sy = MATERIAL_LIBRARY[plate_ref["material"]]["yield_strength_mpa"]
        plate_t = float(plate_ref["dimensions_mm"].get("thickness_mm", min(plate_ref["geometry_metrics"]["size_mm"])))
        edge_dist = max(1.5 * bolt_d, 6.0)

        f_per_bolt = total_joint_shear / n_bolts
        tau_bolt = f_per_bolt / bolt_sec["area_mm2"]
        allow_bolt_shear = 0.577 * bolt_sy
        fos_bolt_shear = min(999.0, allow_bolt_shear / max(tau_bolt, 1e-9))

        sigma_bearing = f_per_bolt / max(bolt_d * plate_t, 0.5)
        allow_bearing = 1.5 * plate_sy
        fos_bearing = min(999.0, allow_bearing / max(sigma_bearing, 1e-9))

        tau_tearout = f_per_bolt / max(2.0 * edge_dist * plate_t, 0.5)
        allow_tearout = 0.577 * plate_sy
        fos_tearout = min(999.0, allow_tearout / max(tau_tearout, 1e-9))

        min_joint_fos = min(fos_bolt_shear, fos_bearing, fos_tearout)
        bolted_joint_audit = {
            "present": True,
            "bolt_count": n_bolts,
            "bolt_diameter_mm": bolt_d,
            "mating_plate_id": plate_ref["id"],
            "mating_plate_thickness_mm": round(plate_t, 3),
            "joint_shear_load_n": round(total_joint_shear, 3),
            "bolt_shear_stress_mpa": round(tau_bolt, 4),
            "bearing_stress_mpa": round(sigma_bearing, 4),
            "edge_tearout_stress_mpa": round(tau_tearout, 4),
            "fos_bolt_shear": round(fos_bolt_shear, 4),
            "fos_bearing": round(fos_bearing, 4),
            "fos_edge_tearout": round(fos_tearout, 4),
            "min_joint_fos": round(min_joint_fos, 4),
            "passed": bool(min_joint_fos >= target_fos),
        }

    assembly_fem = _solve_assembly_load_path_fem(target_comps, comp_loads) if scope == "assembly" else None

    weakest = min(component_results, key=lambda r: r["factor_of_safety"])
    max_vm = max(r["stresses_mpa"]["von_mises"] for r in component_results)
    max_defl = max(r["deflection_mm"] for r in component_results)
    min_fos = weakest["factor_of_safety"]
    if bolted_joint_audit["present"]:
        min_fos = min(min_fos, bolted_joint_audit["min_joint_fos"])
    overall_passed = bool(
        all(r["passed"] for r in component_results)
        and (bolted_joint_audit["passed"] if bolted_joint_audit["present"] else True)
    )

    return {
        "scope": scope,
        "target_fos": target_fos,
        "summary": {
            "overall_passed": overall_passed,
            "min_factor_of_safety": round(min_fos, 4),
            "max_von_mises_mpa": round(max_vm, 4),
            "max_deflection_mm": round(max_defl, 6),
            "weakest_component_id": weakest["component_id"],
            "weakest_component_fos": weakest["factor_of_safety"],
        },
        "assembly_stiffness_fem": assembly_fem,
        "bolted_joint_audit": bolted_joint_audit,
        "component_results": component_results,
        "stress_heatmap": stress_heatmap,
    }


# ---------------------------------------------------------------------------
# 7. Action 4: run_cfd_and_thermal_analysis
# ---------------------------------------------------------------------------


def _fluid_properties(fluid: str, temp_c: float) -> dict[str, float]:
    tk = max(220.0, min(600.0, temp_c + 273.15))
    if fluid == "air":
        # Ideal gas air at 1 atm + Sutherland viscosity
        rho = 101325.0 / (287.05 * tk)
        mu = 1.716e-5 * ((tk / 273.15) ** 1.5) * (273.15 + 110.4) / (tk + 110.4)
        k_f = 0.0241 * ((tk / 273.15) ** 0.85)
        cp = 1006.0
        beta = 1.0 / tk
    elif fluid == "water":
        rho = 998.0 - 0.28 * max(0.0, temp_c - 20.0)
        mu = 1.002e-3 * math.exp(-0.024 * (temp_c - 20.0))
        k_f = 0.598 + 0.0016 * (temp_c - 20.0)
        cp = 4182.0
        beta = 2.1e-4
    else:
        raise ValueError(f"Unsupported fluid {fluid!r}. Valid fluids: 'air', 'water'")
    nu = mu / rho
    alpha = k_f / (rho * cp)
    pr = cp * mu / k_f
    return {"rho": rho, "mu": mu, "k": k_f, "cp": cp, "nu": nu, "alpha": alpha, "pr": pr, "beta": beta}


def _solve_colebrook_white(re_d: float, rel_roughness: float) -> tuple[float, float]:
    """Solve Colebrook-White Darcy friction factor to residual < 1e-10."""
    if re_d < 2300.0:
        f = 64.0 / max(re_d, 1.0)
        return f, 0.0
    # Haaland explicit initial guess
    inv_sqrt_f = -1.8 * math.log10((rel_roughness / 3.7) ** 1.11 + 6.9 / re_d)
    f = 1.0 / max(inv_sqrt_f * inv_sqrt_f, 1e-6)
    res = 1.0
    for _ in range(40):
        s = math.sqrt(f)
        rhs = -2.0 * math.log10(rel_roughness / 3.7 + 2.51 / (re_d * s))
        res = abs(1.0 / s - rhs)
        f = 1.0 / (rhs * rhs)
        if res < 1e-12:
            break
    return f, res


def _potential_flow_grid(v_inf: float, radius_m: float, grid_n: int = 9) -> dict[str, Any]:
    """Sample 2D incompressible potential flow around equivalent cylinder radius a."""
    a = max(radius_m, 0.005)
    xs = np.linspace(-2.5 * a, 2.5 * a, grid_n)
    ys = np.linspace(-2.5 * a, 2.5 * a, grid_n)
    u_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    v_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    cp_grid = np.zeros((grid_n, grid_n), dtype=np.float64)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            r2 = x * x + y * y
            if r2 <= a * a * 1.0001:
                u_grid[iy, ix] = 0.0
                v_grid[iy, ix] = 0.0
                cp_grid[iy, ix] = 1.0
            else:
                r4 = r2 * r2
                a2 = a * a
                u = v_inf * (1.0 - a2 * (x * x - y * y) / r4)
                v = -v_inf * (2.0 * a2 * x * y / r4)
                speed2 = u * u + v * v
                cp = 1.0 - (speed2 / max(v_inf * v_inf, 1e-12)) if v_inf > 1e-9 else 0.0
                u_grid[iy, ix] = u
                v_grid[iy, ix] = v
                cp_grid[iy, ix] = cp

    return {
        "grid_size": grid_n,
        "equivalent_radius_mm": round(a * 1e3, 3),
        "max_speed_m_s": round(float(np.max(np.hypot(u_grid, v_grid))), 4),
        "min_cp": round(float(np.min(cp_grid)), 4),
        "stagnation_cp": round(float(np.max(cp_grid)), 4),
        "cp_field_sample": [[round(float(val), 3) for val in row] for row in cp_grid],
    }


def _action_run_cfd_and_thermal_analysis(params: dict[str, Any]) -> dict[str, Any]:
    asm_name, raw_comps, hist, rev = _extract_assembly_components(params.get("assembly"))
    evaluated = _evaluate_assembly(asm_name, raw_comps, hist, rev)
    scope = str(params.get("scope", "assembly"))
    if scope not in ("assembly", "component"):
        raise ValueError("scope must be 'assembly' or 'component'")
    if scope == "component":
        cid = _req_id(params.get("component_id"), "component_id")
        target_comps = [c for c in evaluated["components"] if c["id"] == cid]
        if not target_comps:
            raise ValueError(f"Component {cid!r} not found in assembly")
    else:
        target_comps = list(evaluated["components"])

    fluid = str(params.get("fluid", "air"))
    ambient_c = _req_float(params.get("ambient_temp_c", 25.0), "ambient_temp_c", min_val=-60.0, max_val=200.0)
    vel = _req_float(params.get("flow_velocity_m_s", 2.5), "flow_velocity_m_s", min_val=0.0, max_val=250.0)
    flow_axis = str(params.get("flow_axis", "+x"))
    if flow_axis not in _VALID_FACES:
        raise ValueError(f"flow_axis must be one of {sorted(_VALID_FACES)}")
    rough_mm = _req_float(params.get("surface_roughness_mm", 0.015), "surface_roughness_mm", min_val=0.0001, max_val=5.0)

    fp = _fluid_properties(fluid, ambient_c)

    # Bounding dimensions of target scope
    mins = np.min(np.vstack([c["geometry_metrics"]["bbox_min_mm"] for c in target_comps]), axis=0)
    maxs = np.max(np.vstack([c["geometry_metrics"]["bbox_max_mm"] for c in target_comps]), axis=0)
    dims_m = np.maximum((maxs - mins) * 1e-3, 1e-3)
    axis_idx = {"x": 0, "y": 1, "z": 2}[flow_axis[1]]
    other_idx = [k for k in range(3) if k != axis_idx]

    l_char = float(dims_m[axis_idx])
    a_frontal = float(dims_m[other_idx[0]] * dims_m[other_idx[1]])
    a_wetted = sum(float(c["geometry_metrics"]["surface_area_cm2"]) * 1e-4 for c in target_comps)
    d_eq = math.sqrt(4.0 * a_frontal / math.pi)

    # 1. External Aerodynamics
    re_ext = fp["rho"] * vel * l_char / fp["mu"]
    if vel < 1e-4:
        regime = "stagnant_natural_convection"
        cf = 0.0
    elif re_ext < 5e5:
        regime = "laminar"
        cf = 1.328 / math.sqrt(max(re_ext, 1.0))
    elif re_ext < 1e6:
        regime = "transitional"
        cf = max(0.002, 0.074 / (re_ext ** 0.2) - 1742.0 / re_ext)
    else:
        regime = "turbulent"
        cf = 0.074 / (re_ext ** 0.2)

    fineness = l_char / max(d_eq, 1e-4)
    # Hoerner bluff-body form drag correlation by fineness ratio
    cd_form = max(0.72, 1.18 - 0.14 * min(fineness, 3.0))
    cd_total = cd_form + cf * (a_wetted / max(a_frontal, 1e-6))
    q_dyn = 0.5 * fp["rho"] * vel * vel
    drag_n = q_dyn * cd_total * a_frontal
    aero_power_w = drag_n * vel
    pot_flow = _potential_flow_grid(vel, 0.5 * d_eq, grid_n=9)

    # 2. Internal Channel / Duct Flow (Colebrook-White + Darcy-Weisbach + Fan Curve)
    channel_comp = next((c for c in target_comps if c["type"] in ("duct", "tube", "enclosure")), None)
    internal_cfd: dict[str, Any] = {"present": False}
    if channel_comp is not None:
        cd = channel_comp["dimensions_mm"]
        if channel_comp["type"] == "tube":
            d_h_m = float(cd["inner_diameter_mm"]) * 1e-3
            a_flow_m2 = 0.25 * math.pi * d_h_m * d_h_m
            l_ch_m = float(cd["length_mm"]) * 1e-3
        elif channel_comp["type"] == "duct" and cd.get("shape") == "circular":
            ro = 0.5 * min(float(cd["width_mm"]), float(cd["height_mm"]))
            di = max(1.0, 2.0 * (ro - float(cd["wall_thickness_mm"])))
            d_h_m = di * 1e-3
            a_flow_m2 = 0.25 * math.pi * d_h_m * d_h_m
            l_ch_m = float(cd["length_mm"]) * 1e-3
        else:
            t = float(cd["wall_thickness_mm"])
            wi = max(2.0, float(cd["width_mm"]) - 2.0 * t) * 1e-3
            hi = max(2.0, float(cd["height_mm"]) - 2.0 * t) * 1e-3
            a_flow_m2 = wi * hi
            perim_m = 2.0 * (wi + hi)
            d_h_m = 4.0 * a_flow_m2 / perim_m
            l_ch_m = float(cd["length_mm"]) * 1e-3

        re_d = fp["rho"] * vel * d_h_m / fp["mu"]
        rel_eps = (rough_mm * 1e-3) / max(d_h_m, 1e-5)
        f_darcy, cb_res = _solve_colebrook_white(re_d, rel_eps)
        k_minor = 1.5  # entrance (0.5) + exit (1.0)
        dp_friction = f_darcy * (l_ch_m / max(d_h_m, 1e-5)) * q_dyn
        dp_minor = k_minor * q_dyn
        dp_total = dp_friction + dp_minor
        q_m3_s = a_flow_m2 * vel
        q_cfm = q_m3_s * 2118.88

        # Fan-curve operating check
        raw_fan = params.get("fan_curve")
        if isinstance(raw_fan, dict):
            fan_max_cfm = _req_float(raw_fan.get("max_cfm", 38.0), "fan_curve.max_cfm", min_val=0.5, max_val=5000.0)
            fan_max_pa = _req_float(raw_fan.get("max_static_pa", 52.0), "fan_curve.max_static_pa", min_val=1.0, max_val=5000.0)
        else:
            fan_ref = SUPPLIER_CATALOG["fan_80mm"] if d_h_m >= 0.05 else SUPPLIER_CATALOG["fan_40mm"]
            fan_max_cfm = float(fan_ref["max_cfm"])
            fan_max_pa = float(fan_ref["max_static_pa"])

        # Solve system curve R_sys * Q^2 = fan_max_pa * (1 - (Q/Q_max)^1.5) via bisection
        q_max_m3 = fan_max_cfm / 2118.88
        r_sys = dp_total / max(q_m3_s * q_m3_s, 1e-9) if vel > 1e-4 else 1e5
        lo, hi = 0.0, q_max_m3
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            p_fan = fan_max_pa * (1.0 - (mid / max(q_max_m3, 1e-9)) ** 1.5)
            p_sys = r_sys * mid * mid
            if p_fan > p_sys:
                lo = mid
            else:
                hi = mid
        q_op_m3 = 0.5 * (lo + hi)
        dp_op_pa = r_sys * q_op_m3 * q_op_m3

        internal_cfd = {
            "present": True,
            "channel_component_id": channel_comp["id"],
            "hydraulic_diameter_mm": round(d_h_m * 1e3, 3),
            "flow_area_cm2": round(a_flow_m2 * 1e4, 4),
            "reynolds_number": round(re_d, 2),
            "regime": "laminar" if re_d < 2300.0 else "turbulent",
            "darcy_friction_factor": round(f_darcy, 6),
            "colebrook_residual": round(cb_res, 12),
            "pressure_drop_friction_pa": round(dp_friction, 4),
            "pressure_drop_total_pa": round(dp_total, 4),
            "volumetric_flow_m3_s": round(q_m3_s, 6),
            "volumetric_flow_cfm": round(q_cfm, 3),
            "fan_operating_point": {
                "fan_max_cfm": fan_max_cfm,
                "fan_max_static_pa": fan_max_pa,
                "operating_cfm": round(q_op_m3 * 2118.88, 3),
                "operating_pressure_pa": round(dp_op_pa, 4),
                "fan_sufficient_for_target_flow": bool(q_op_m3 * 2118.88 >= q_cfm * 0.95),
            },
        }

    # 3. Conjugate Thermal & Heatsink Conductance Network [G]{dT} = {Q}
    raw_heat = params.get("heat_loads_w")
    heat_loads: dict[str, float] = {c["id"]: 0.0 for c in target_comps}
    if raw_heat is None:
        # Default 25 W heat load on primary heatsink or largest metallic part
        hs = next((c for c in target_comps if c["type"] == "heatsink"), target_comps[0])
        heat_loads[hs["id"]] = 25.0
    elif isinstance(raw_heat, dict):
        for k, v in raw_heat.items():
            if k not in heat_loads:
                raise ValueError(f"heat_loads_w component {k!r} not in scope")
            heat_loads[k] = _req_float(v, f"heat_loads_w[{k}]", min_val=0.0, max_val=1e6)
    else:
        raise ValueError("heat_loads_w must be a mapping of component_id -> watts")

    n_c = len(target_comps)
    g_mat = np.zeros((n_c, n_c), dtype=np.float64)
    q_vec = np.array([heat_loads[c["id"]] for c in target_comps], dtype=np.float64)
    comp_htc: list[float] = []
    comp_fin_eff: list[float | None] = []
    comp_r_internal: list[float] = []

    for i, c in enumerate(target_comps):
        mat = MATERIAL_LIBRARY[c["material"]]
        k_mat = mat["thermal_conductivity_w_mk"]
        sz = np.asarray(c["geometry_metrics"]["size_mm"], dtype=np.float64) * 1e-3
        l_part = max(float(sz[axis_idx]), 0.005)
        a_surf = max(float(c["geometry_metrics"]["surface_area_cm2"]) * 1e-4, 1e-5)

        if vel < 0.05:
            # Natural convection Churchill-Chu correlation (assume representative dT=30K)
            ra = 9.80665 * fp["beta"] * 30.0 * (l_part ** 3) / max(fp["nu"] * fp["alpha"], 1e-18)
            nu_num = (0.825 + (0.387 * (ra ** (1.0 / 6.0))) / ((1.0 + (0.492 / fp["pr"]) ** (9.0 / 16.0)) ** (8.0 / 27.0))) ** 2
        else:
            re_p = fp["rho"] * vel * l_part / fp["mu"]
            # Blended laminar/turbulent forced convection (monotonic in velocity)
            nu_lam = 0.664 * (re_p ** 0.5) * (fp["pr"] ** (1.0 / 3.0))
            nu_turb = 0.037 * (re_p ** 0.8) * (fp["pr"] ** (1.0 / 3.0))
            nu_num = max(nu_lam, nu_turb, 2.0)

        h_conv = nu_num * fp["k"] / l_part
        comp_htc.append(h_conv)

        # Effective convective conductance (incorporating exact fin efficiency for heatsinks)
        if c["type"] == "heatsink":
            d = c["dimensions_mm"]
            lx_m = float(d["length_mm"]) * 1e-3
            ly_m = float(d["width_mm"]) * 1e-3
            bt_m = float(d["base_thickness_mm"]) * 1e-3
            fh_m = (float(d["height_mm"]) - float(d["base_thickness_mm"])) * 1e-3
            ft_m = float(d["fin_thickness_mm"]) * 1e-3
            fc = int(d["fin_count"])
            m_fin = math.sqrt(max(2.0 * h_conv / max(k_mat * ft_m, 1e-9), 1e-12))
            ml = m_fin * fh_m
            eta_f = math.tanh(ml) / ml if ml > 1e-6 else 1.0
            a_fins = fc * (2.0 * ly_m * fh_m + ly_m * ft_m + 2.0 * ft_m * fh_m)
            a_base_exposed = max(0.0, lx_m * ly_m - fc * ft_m * ly_m) + 2.0 * (lx_m + ly_m) * bt_m
            a_eff = a_base_exposed + eta_f * a_fins
            # Internal conduction through heatsink base (heat source on bottom -> fin root)
            r_cond_int = bt_m / max(k_mat * lx_m * ly_m, 1e-9)
            g_conv = 1.0 / (r_cond_int + 1.0 / max(h_conv * a_eff, 1e-9))
            comp_fin_eff.append(eta_f)
            comp_r_internal.append(r_cond_int)
        else:
            # Internal spreading/conduction resistance through half-thickness
            t_char = float(np.min(sz))
            a_face = max(a_surf / 4.0, 1e-5)
            r_cond_int = (0.5 * t_char) / max(k_mat * a_face, 1e-9)
            g_conv = 1.0 / (r_cond_int + 1.0 / max(h_conv * a_surf, 1e-9))
            comp_fin_eff.append(None)
            comp_r_internal.append(r_cond_int)

        g_mat[i, i] += g_conv

    # Pairwise inter-component conduction conductance across mating contacts
    contact_links = 0
    for i in range(n_c):
        min_i = np.asarray(target_comps[i]["geometry_metrics"]["bbox_min_mm"])
        max_i = np.asarray(target_comps[i]["geometry_metrics"]["bbox_max_mm"])
        k_i = MATERIAL_LIBRARY[target_comps[i]["material"]]["thermal_conductivity_w_mk"]
        for j in range(i + 1, n_c):
            min_j = np.asarray(target_comps[j]["geometry_metrics"]["bbox_min_mm"])
            max_j = np.asarray(target_comps[j]["geometry_metrics"]["bbox_max_mm"])
            ov = np.minimum(max_i, max_j) - np.maximum(min_i, min_j)
            gap = float(np.linalg.norm(np.maximum(0.0, -ov)))
            if gap <= 1.5:
                # Contact area from two largest positive overlap dimensions
                pos_ov = sorted([max(0.0, float(x)) for x in ov], reverse=True)
                a_contact_m2 = max(pos_ov[0] * pos_ov[1] * 1e-6, 1e-5)
                li_m = max(float(np.min(max_i - min_i)) * 0.5e-3, 1e-3)
                lj_m = max(float(np.min(max_j - min_j)) * 0.5e-3, 1e-3)
                k_j = MATERIAL_LIBRARY[target_comps[j]["material"]]["thermal_conductivity_w_mk"]
                r_tim = 1.5e-4 / a_contact_m2  # thermal interface resistance (K/W)
                r_ij = li_m / (k_i * a_contact_m2) + r_tim + lj_m / (k_j * a_contact_m2)
                g_ij = 1.0 / max(r_ij, 1e-9)
                g_mat[i, i] += g_ij
                g_mat[j, j] += g_ij
                g_mat[i, j] -= g_ij
                g_mat[j, i] -= g_ij
                contact_links += 1

    dt_vec = np.linalg.solve(g_mat, q_vec)
    thermal_residual_w = float(np.linalg.norm(g_mat @ dt_vec - q_vec))
    temps_c = ambient_c + dt_vec
    t_max = float(np.max(temps_c))
    q_total = float(np.sum(q_vec))

    thermal_results: list[dict[str, Any]] = []
    thermal_heatmap: dict[str, float] = {}
    t_span = max(t_max - ambient_c, 1.0)

    for i, c in enumerate(target_comps):
        mat = MATERIAL_LIBRARY[c["material"]]
        t_c = float(temps_c[i])
        max_srv = mat["max_service_temp_c"]
        margin = max_srv - t_c
        hmap = round(min(1.0, max(0.0, (t_c - ambient_c) / max(t_span, max_srv - ambient_c, 1.0))), 4)
        # Boost relative contrast so hottest node shows near 1.0 if significant heat exists
        if q_total > 1e-6:
            rel_hmap = (t_c - ambient_c) / t_span
            limit_hmap = (t_c - ambient_c) / max(max_srv - ambient_c, 1.0)
            hmap = round(min(1.0, max(0.0, 0.5 * rel_hmap + 0.5 * limit_hmap)), 4)
        thermal_heatmap[c["id"]] = hmap
        thermal_results.append({
            "component_id": c["id"],
            "name": c["name"],
            "material": c["material"],
            "heat_load_w": round(float(q_vec[i]), 3),
            "convective_htc_w_m2k": round(comp_htc[i], 3),
            "fin_efficiency": round(comp_fin_eff[i], 4) if comp_fin_eff[i] is not None else None,
            "internal_conduction_r_c_w": round(comp_r_internal[i], 5),
            "temperature_c": round(t_c, 3),
            "max_service_temp_c": max_srv,
            "thermal_margin_c": round(margin, 3),
            "heatmap_value": hmap,
            "passed": bool(margin >= 0.0),
        })

    hottest = max(thermal_results, key=lambda r: r["temperature_c"])
    r_th_overall = (t_max - ambient_c) / max(q_total, 1e-9)

    return {
        "scope": scope,
        "fluid": fluid,
        "ambient_temp_c": ambient_c,
        "flow_velocity_m_s": vel,
        "flow_axis": flow_axis,
        "external_aerodynamics": {
            "characteristic_length_mm": round(l_char * 1e3, 3),
            "frontal_area_cm2": round(a_frontal * 1e4, 4),
            "wetted_area_cm2": round(a_wetted * 1e4, 4),
            "reynolds_number": round(re_ext, 2),
            "regime": regime,
            "skin_friction_cf": round(cf, 6),
            "form_drag_cd": round(cd_form, 4),
            "total_drag_cd": round(cd_total, 4),
            "stagnation_pressure_pa": round(q_dyn, 4),
            "drag_force_n": round(drag_n, 5),
            "aero_power_loss_w": round(aero_power_w, 5),
            "potential_flow_2d": pot_flow,
        },
        "internal_channel_flow": internal_cfd,
        "conjugate_thermal": {
            "total_heat_load_w": round(q_total, 3),
            "thermal_contact_links": contact_links,
            "network_residual_w": round(thermal_residual_w, 12),
            "max_temperature_c": round(t_max, 3),
            "hottest_component_id": hottest["component_id"],
            "effective_thermal_resistance_c_per_w": round(r_th_overall, 4),
            "all_within_service_temp": all(r["passed"] for r in thermal_results),
            "component_temperatures": thermal_results,
        },
        "thermal_heatmap": thermal_heatmap,
    }


# ---------------------------------------------------------------------------
# 8. Action 5: generate_bom_and_sourcing
# ---------------------------------------------------------------------------


def _estimate_custom_fab_cost(comp: dict[str, Any], total_qty: int) -> tuple[float, float]:
    """Deterministic raw material + fabrication unit cost model (USD) with quantity scaling."""
    mat = MATERIAL_LIBRARY[comp["material"]]
    gm = comp["geometry_metrics"]
    sz = gm["size_mm"]
    vol_cm3 = float(gm["volume_cm3"])
    bbox_cm3 = (float(sz[0]) * float(sz[1]) * float(sz[2])) * 1e-3
    area_cm2 = float(gm["surface_area_cm2"])
    proc = mat["process_family"]
    mach_fac = float(mat["machinability_factor"])

    qty_stock_disc = max(0.68, 1.0 - 0.055 * math.log10(max(total_qty, 1)))
    if proc == "cnc_machined":
        buy_to_fly = max(1.15, min(2.2, bbox_cm3 / max(vol_cm3, 0.1)))
        stock_kg = (vol_cm3 * buy_to_fly * 1e-6) * mat["density_kg_m3"]
        raw_usd = max(0.35, stock_kg * mat["raw_stock_usd_per_kg"] * qty_stock_disc)
        removed_cm3 = max(0.0, bbox_cm3 - vol_cm3)
        setup_per_unit = 42.0 / (total_qty ** 0.62)
        run_usd = (0.14 * removed_cm3 + 0.055 * area_cm2 + 3.5) * mach_fac * max(0.55, 1.0 - 0.08 * math.log10(max(total_qty, 1)))
        fab_usd = setup_per_unit + run_usd
    elif proc == "sheet_metal":
        stock_kg = (vol_cm3 * 1.18 * 1e-6) * mat["density_kg_m3"]
        raw_usd = max(0.25, stock_kg * mat["raw_stock_usd_per_kg"] * qty_stock_disc)
        setup_per_unit = 18.0 / (total_qty ** 0.60)
        run_usd = (0.032 * area_cm2 + 2.1) * mach_fac * max(0.55, 1.0 - 0.08 * math.log10(max(total_qty, 1)))
        fab_usd = setup_per_unit + run_usd
    elif proc == "3d_printed":
        stock_kg = (vol_cm3 * 1.08 * 1e-6) * mat["density_kg_m3"]
        raw_usd = max(0.15, stock_kg * mat["raw_stock_usd_per_kg"] * qty_stock_disc)
        print_hours = max(0.25, vol_cm3 / 15.0)
        setup_per_unit = 5.50 / (total_qty ** 0.70)
        run_usd = print_hours * 3.20 * max(0.60, 1.0 - 0.06 * math.log10(max(total_qty, 1)))
        fab_usd = setup_per_unit + run_usd
    elif proc == "composite":
        stock_kg = (vol_cm3 * 1.25 * 1e-6) * mat["density_kg_m3"]
        raw_usd = max(0.50, stock_kg * mat["raw_stock_usd_per_kg"] * qty_stock_disc)
        setup_per_unit = 26.0 / (total_qty ** 0.62)
        run_usd = (0.048 * area_cm2 + 4.0) * mach_fac * max(0.55, 1.0 - 0.07 * math.log10(max(total_qty, 1)))
        fab_usd = setup_per_unit + run_usd
    else:  # woodworking
        stock_kg = (vol_cm3 * 1.20 * 1e-6) * mat["density_kg_m3"]
        raw_usd = max(0.20, stock_kg * mat["raw_stock_usd_per_kg"] * qty_stock_disc)
        setup_per_unit = 12.0 / (total_qty ** 0.65)
        run_usd = (0.025 * area_cm2 + 1.8) * mach_fac
        fab_usd = setup_per_unit + run_usd
    return round(raw_usd, 2), round(fab_usd, 2)


def _action_generate_bom_and_sourcing(params: dict[str, Any]) -> dict[str, Any]:
    asm_name, raw_comps, hist, rev = _extract_assembly_components(params.get("assembly"))
    evaluated = _evaluate_assembly(asm_name, raw_comps, hist, rev)
    quantity = _req_int(params.get("quantity", 1), "quantity", min_val=1, max_val=1_000_000)

    comp_filter = params.get("component_id")
    if comp_filter is not None:
        cid = _req_id(comp_filter, "component_id")
        target_comps = [c for c in evaluated["components"] if c["id"] == cid]
        if not target_comps:
            raise ValueError(f"Component {cid!r} not found in assembly")
        scope = "component"
    else:
        target_comps = list(evaluated["components"])
        scope = "assembly"

    # Group identical parts (same type, material, dimensions, catalog_sku) into clean BOM lines
    groups: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []
    for c in target_comps:
        sig = _canonical_json({
            "type": c["type"],
            "material": c["material"],
            "dimensions_mm": c["dimensions_mm"],
            "catalog_sku": c["catalog_sku"],
        })
        if sig not in groups:
            groups[sig] = []
            group_order.append(sig)
        groups[sig].append(c)

    line_items: list[dict[str, Any]] = []
    cots_subtotal = 0.0
    custom_fab_subtotal = 0.0
    raw_mat_subtotal = 0.0
    total_mass_per_asm = 0.0

    for line_idx, sig in enumerate(group_order, start=1):
        members = groups[sig]
        rep = members[0]
        mat = MATERIAL_LIBRARY[rep["material"]]
        gm = rep["geometry_metrics"]
        sz = gm["size_mm"]
        dims_str = f"{sz[0]:.1f} x {sz[1]:.1f} x {sz[2]:.1f}"
        qty_per_asm = len(members)
        total_qty = qty_per_asm * quantity
        sku = rep["catalog_sku"]
        unit_mass_g = float(gm["mass_g"])
        total_mass_per_asm += unit_mass_g * qty_per_asm

        suppliers_out: list[dict[str, Any]] = []
        if sku is not None and sku in SUPPLIER_CATALOG:
            cat_item = SUPPLIER_CATALOG[sku]
            category = "cots_hardware"
            process_family = "cots"
            cots_unit = _tier_price(cat_item["price_tiers_usd"], total_qty)
            if rep["type"] == "extrusion_2020":
                length_scale = max(0.25, float(rep["dimensions_mm"]["length_mm"]) / 300.0)
                cots_unit = round(cots_unit * length_scale, 2)
            raw_usd = 0.0
            fab_usd = 0.0
            unit_usd = round(cots_unit, 3)
            ext_usd = round(unit_usd * total_qty, 2)
            cots_subtotal += ext_usd
            for s in cat_item["suppliers"]:
                sname = s["name"]
                lead = DISTRIBUTOR_URL_TEMPLATES.get(sname, {}).get("default_lead_days", 3)
                suppliers_out.append({
                    "supplier_name": sname,
                    "sku_or_spec": s["sku"],
                    "buy_url": _make_supplier_url(sname, s["query"]),
                    "lead_time_days": lead,
                    "pricing_source": "offline_reference_catalog",
                })
        else:
            category = "custom_fab"
            process_family = mat["process_family"]
            raw_usd, fab_usd = _estimate_custom_fab_cost(rep, total_qty)
            cots_unit = 0.0
            unit_usd = round(raw_usd + fab_usd, 2)
            ext_usd = round(unit_usd * total_qty, 2)
            raw_mat_subtotal += round(raw_usd * total_qty, 2)
            custom_fab_subtotal += round(fab_usd * total_qty, 2)
            query = f"{mat['display_name']} {rep['type']} {dims_str} mm"
            for sname in mat["primary_suppliers"]:
                lead = DISTRIBUTOR_URL_TEMPLATES.get(sname, {}).get("default_lead_days", 5)
                suppliers_out.append({
                    "supplier_name": sname,
                    "sku_or_spec": f"CUSTOM-{rep['material'].upper()}-{rep['type'].upper()}",
                    "buy_url": _make_supplier_url(sname, query),
                    "lead_time_days": lead,
                    "pricing_source": "offline_reference_catalog",
                })

        line_items.append({
            "line_no": line_idx,
            "part_id": rep["id"],
            "component_ids": [m["id"] for m in members],
            "name": rep["name"],
            "category": category,
            "process_family": process_family,
            "material": rep["material"],
            "material_display_name": mat["display_name"],
            "dimensions_mm": dims_str,
            "unit_mass_g": round(unit_mass_g, 3),
            "qty_per_assembly": qty_per_asm,
            "total_qty": total_qty,
            "raw_material_usd": raw_usd,
            "fabrication_usd": fab_usd,
            "cots_unit_usd": cots_unit,
            "unit_usd": unit_usd,
            "extended_usd": ext_usd,
            "primary_supplier": suppliers_out[0],
            "suppliers": suppliers_out,
        })

    total_ext = round(sum(item["extended_usd"] for item in line_items), 2)
    unit_asm_cost = round(total_ext / quantity, 2)

    # RFC-4180 CSV export
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow([
        "Line", "Part ID", "Name", "Category", "Material", "Dimensions (mm)",
        "Unit Mass (g)", "Qty/Asm", "Total Qty", "Raw USD", "Fab USD", "COTS USD",
        "Unit USD", "Extended USD", "Primary Supplier", "SKU/Spec", "Buy URL",
    ])
    for item in line_items:
        ps = item["primary_supplier"]
        writer.writerow([
            item["line_no"], item["part_id"], item["name"], item["category"],
            item["material_display_name"], item["dimensions_mm"], item["unit_mass_g"],
            item["qty_per_assembly"], item["total_qty"], item["raw_material_usd"],
            item["fabrication_usd"], item["cots_unit_usd"], item["unit_usd"],
            item["extended_usd"], ps["supplier_name"], ps["sku_or_spec"], ps["buy_url"],
        ])
    bom_csv = csv_buf.getvalue()

    # Markdown table export
    md_lines = [
        f"### Bill of Materials — {asm_name} (Qty: {quantity}, Scope: {scope})",
        "",
        "| # | Part ID | Name | Category | Material | Size (mm) | Qty | Unit (USD) | Ext (USD) | Where to Buy |",
        "|---:|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for item in line_items:
        ps = item["primary_supplier"]
        safe_name = item["name"].replace("|", "/")
        md_lines.append(
            f"| {item['line_no']} | `{item['part_id']}` | {safe_name} | {item['category']} | "
            f"{item['material_display_name']} | {item['dimensions_mm']} | {item['total_qty']} | "
            f"${item['unit_usd']:.2f} | ${item['extended_usd']:.2f} | "
            f"[{ps['supplier_name']} ({ps['sku_or_spec']})]({ps['buy_url']}) |"
        )
    md_lines.append(
        f"\n**Per-Assembly Cost:** ${unit_asm_cost:.2f} USD | **Total ({quantity}x):** ${total_ext:.2f} USD | "
        f"**Pricing Mode:** `offline_reference_catalog`"
    )
    bom_markdown = "\n".join(md_lines)

    return {
        "assembly_name": asm_name,
        "scope": scope,
        "quantity": quantity,
        "currency": "USD",
        "pricing_mode": "offline_reference_catalog",
        "live_pricing_connector_spec": LIVE_PRICING_HOOK_DESCRIPTOR,
        "summary": {
            "line_count": len(line_items),
            "total_part_instances": sum(item["total_qty"] for item in line_items),
            "assembly_mass_g": round(total_mass_per_asm, 3),
            "cost_per_assembly_usd": unit_asm_cost,
            "total_extended_usd": total_ext,
            "cots_subtotal_usd": round(cots_subtotal, 2),
            "raw_material_subtotal_usd": round(raw_mat_subtotal, 2),
            "custom_fab_subtotal_usd": round(custom_fab_subtotal, 2),
        },
        "line_items": line_items,
        "bom_csv": bom_csv,
        "bom_markdown": bom_markdown,
    }


# ---------------------------------------------------------------------------
# 9. Action 2: swap_material_and_reanalyze
# ---------------------------------------------------------------------------


def _action_swap_material_and_reanalyze(params: dict[str, Any]) -> dict[str, Any]:
    asm_name, raw_comps, hist, rev = _extract_assembly_components(params.get("assembly"))
    swaps = params.get("swaps")
    if not isinstance(swaps, dict) or not swaps:
        raise ValueError("swaps must be a non-empty mapping of component_id -> new_material_id")

    comp_ids = {c["id"] for c in raw_comps}
    validated_swaps: dict[str, str] = {}
    for cid, new_mat in swaps.items():
        _req_id(cid, "swaps key")
        if cid not in comp_ids:
            raise ValueError(f"Component {cid!r} in swaps not found in assembly")
        validated_swaps[cid] = _req_material(new_mat)

    qty = _req_int(params.get("quantity", 1), "quantity", min_val=1, max_val=1_000_000)
    target_fos = _req_float(params.get("target_fos", 2.0), "target_fos", min_val=1.0, max_val=100.0)
    load_cases = params.get("load_cases")
    cfd_case = params.get("cfd_case") if isinstance(params.get("cfd_case"), dict) else {}

    before_asm = _evaluate_assembly(asm_name, raw_comps, hist, rev)
    before_fea = _action_run_fea_stress_analysis({
        "assembly": before_asm, "scope": "assembly", "load_cases": load_cases, "target_fos": target_fos,
    })
    before_cfd = _action_run_cfd_and_thermal_analysis({"assembly": before_asm, "scope": "assembly", **cfd_case})
    before_bom = _action_generate_bom_and_sourcing({"assembly": before_asm, "quantity": qty})

    after_comps = copy.deepcopy(raw_comps)
    after_hist = copy.deepcopy(hist)
    swaps_applied: list[dict[str, str]] = []
    for c in after_comps:
        if c["id"] in validated_swaps:
            old_m = c["material"]
            new_m = validated_swaps[c["id"]]
            c["material"] = new_m
            swaps_applied.append({"component_id": c["id"], "from_material": old_m, "to_material": new_m})
            after_hist.append({
                "step": len(after_hist) + 1,
                "op": "set_material",
                "component_id": c["id"],
                "old_material": old_m,
                "new_material": new_m,
            })

    after_asm = _evaluate_assembly(asm_name, after_comps, after_hist, rev + len(swaps_applied))
    after_fea = _action_run_fea_stress_analysis({
        "assembly": after_asm, "scope": "assembly", "load_cases": load_cases, "target_fos": target_fos,
    })
    after_cfd = _action_run_cfd_and_thermal_analysis({"assembly": after_asm, "scope": "assembly", **cfd_case})
    after_bom = _action_generate_bom_and_sourcing({"assembly": after_asm, "quantity": qty})

    bm = float(before_asm["assembly_metrics"]["total_mass_g"])
    am = float(after_asm["assembly_metrics"]["total_mass_g"])
    bcg = np.asarray(before_asm["assembly_metrics"]["center_of_gravity_mm"], dtype=np.float64)
    acg = np.asarray(after_asm["assembly_metrics"]["center_of_gravity_mm"], dtype=np.float64)
    cg_delta = acg - bcg

    before_comp_mass = {c["id"]: float(c["geometry_metrics"]["mass_g"]) for c in before_asm["components"]}
    per_comp_mass_diff = {
        c["id"]: {
            "before_g": round(before_comp_mass[c["id"]], 4),
            "after_g": round(float(c["geometry_metrics"]["mass_g"]), 4),
            "delta_g": round(float(c["geometry_metrics"]["mass_g"]) - before_comp_mass[c["id"]], 4),
        }
        for c in after_asm["components"]
        if c["id"] in validated_swaps
    }

    b_usd = float(before_bom["summary"]["total_extended_usd"])
    a_usd = float(after_bom["summary"]["total_extended_usd"])
    updated_links = [
        {
            "component_ids": item["component_ids"],
            "material": item["material"],
            "unit_usd": item["unit_usd"],
            "supplier": item["primary_supplier"],
        }
        for item in after_bom["line_items"]
        if any(cid in validated_swaps for cid in item["component_ids"])
    ]

    return {
        "swaps_applied": swaps_applied,
        "mass_diff": {
            "before_g": round(bm, 4),
            "after_g": round(am, 4),
            "delta_g": round(am - bm, 4),
            "delta_pct": round(((am - bm) / max(bm, 1e-9)) * 100.0, 2),
            "per_component": per_comp_mass_diff,
        },
        "cg_shift_mm": {
            "before": _round_list(bcg, 4),
            "after": _round_list(acg, 4),
            "delta": _round_list(cg_delta, 4),
            "magnitude_mm": round(float(np.linalg.norm(cg_delta)), 4),
        },
        "fea_diff": {
            "before_min_fos": before_fea["summary"]["min_factor_of_safety"],
            "after_min_fos": after_fea["summary"]["min_factor_of_safety"],
            "delta_fos": round(after_fea["summary"]["min_factor_of_safety"] - before_fea["summary"]["min_factor_of_safety"], 4),
            "before_max_vm_mpa": before_fea["summary"]["max_von_mises_mpa"],
            "after_max_vm_mpa": after_fea["summary"]["max_von_mises_mpa"],
            "before_pass": before_fea["summary"]["overall_passed"],
            "after_pass": after_fea["summary"]["overall_passed"],
            "weakest_component_before": before_fea["summary"]["weakest_component_id"],
            "weakest_component_after": after_fea["summary"]["weakest_component_id"],
        },
        "cfd_thermal_diff": {
            "before_max_temp_c": before_cfd["conjugate_thermal"]["max_temperature_c"],
            "after_max_temp_c": after_cfd["conjugate_thermal"]["max_temperature_c"],
            "delta_max_temp_c": round(
                after_cfd["conjugate_thermal"]["max_temperature_c"] - before_cfd["conjugate_thermal"]["max_temperature_c"], 3
            ),
            "before_thermal_r_c_per_w": before_cfd["conjugate_thermal"]["effective_thermal_resistance_c_per_w"],
            "after_thermal_r_c_per_w": after_cfd["conjugate_thermal"]["effective_thermal_resistance_c_per_w"],
            "before_drag_n": before_cfd["external_aerodynamics"]["drag_force_n"],
            "after_drag_n": after_cfd["external_aerodynamics"]["drag_force_n"],
            "before_thermal_pass": before_cfd["conjugate_thermal"]["all_within_service_temp"],
            "after_thermal_pass": after_cfd["conjugate_thermal"]["all_within_service_temp"],
        },
        "bom_cost_diff": {
            "quantity": qty,
            "before_total_usd": b_usd,
            "after_total_usd": a_usd,
            "delta_usd": round(a_usd - b_usd, 2),
            "delta_pct": round(((a_usd - b_usd) / max(b_usd, 1e-9)) * 100.0, 2),
            "updated_supplier_links": updated_links,
        },
        "updated_assembly": after_asm,
    }


# ---------------------------------------------------------------------------
# 10. Action 6: export_cad_and_interactive_viewer
# ---------------------------------------------------------------------------


def _hex_to_rgb01(hex_str: str) -> list[float]:
    h = hex_str.lstrip("#")
    if len(h) != 6:
        return [0.7, 0.75, 0.8]
    return [round(int(h[0:2], 16) / 255.0, 4), round(int(h[2:4], 16) / 255.0, 4), round(int(h[4:6], 16) / 255.0, 4)]


def _export_stl(asm_name: str, meshes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]]) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", asm_name)
    lines = [f"solid {safe_name}"]
    for _, verts, faces in meshes:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        norms = np.cross(v1 - v0, v2 - v0)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = np.where(lens > 1e-12, norms / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
        for idx in range(faces.shape[0]):
            nx, ny, nz = norms[idx]
            a, b, c = v0[idx], v1[idx], v2[idx]
            lines.append(f"  facet normal {nx:.6f} {ny:.6f} {nz:.6f}")
            lines.append("    outer loop")
            lines.append(f"      vertex {a[0]:.5f} {a[1]:.5f} {a[2]:.5f}")
            lines.append(f"      vertex {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}")
            lines.append(f"      vertex {c[0]:.5f} {c[1]:.5f} {c[2]:.5f}")
            lines.append("    endloop")
            lines.append("  endfacet")
    lines.append(f"endsolid {safe_name}")
    return "\n".join(lines) + "\n"


def _export_obj(asm_name: str, meshes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]]) -> str:
    lines = [f"# ExoCore 3D Studio Wavefront OBJ", f"o {asm_name}"]
    v_offset = 1
    for comp, verts, faces in meshes:
        lines.append(f"g {comp['id']}")
        lines.append(f"usemtl {comp['material']}")
        for vx, vy, vz in verts:
            lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")
        for i0, i1, i2 in faces:
            lines.append(f"f {int(i0) + v_offset} {int(i1) + v_offset} {int(i2) + v_offset}")
        v_offset += verts.shape[0]
    return "\n".join(lines) + "\n"


def _export_step_ap214(asm_name: str, meshes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]], history: list[dict[str, Any]]) -> str:
    safe_name = asm_name.replace("'", "")
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(('ExoCore 3D Studio Parametric Solid Export - {safe_name}'),'2;1');",
        f"FILE_NAME('{safe_name}.step','2026-01-01T00:00:00',('ExoCore 3D Studio'),('Lazarus Lab AI'),'ExoCore CAD Kernel','ExoCore 3D Studio','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));",
        "ENDSEC;",
        "DATA;",
        "#1=APPLICATION_CONTEXT('automotive design');",
        "#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);",
        "#3=PRODUCT_CONTEXT('',#1,'mechanical');",
        f"#4=PRODUCT('{safe_name}','{safe_name}','ExoCore Parametric Assembly',(#3));",
        "#5=PRODUCT_DEFINITION_FORMATION('1','',#4);",
        "#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');",
        "#7=PRODUCT_DEFINITION('design','',#5,#6);",
        "#8=DIRECTION('z_axis',(0.0,0.0,1.0));",
        "#9=DIRECTION('x_axis',(1.0,0.0,0.0));",
    ]
    eid = 10
    for comp, verts, faces in meshes:
        cid = comp["id"].replace("'", "")
        px, py, pz = comp["position_mm"]
        pt_id = eid
        ax_id = eid + 1
        shell_id = eid + 2
        solid_id = eid + 3
        eid += 4
        lines.append(f"/* PARAMETRIC_FEATURE id={cid} type={comp['type']} material={comp['material']} dims={_canonical_json(comp['dimensions_mm'])} */")
        lines.append(f"#{pt_id}=CARTESIAN_POINT('{cid}_origin',({px:.5f},{py:.5f},{pz:.5f}));")
        lines.append(f"#{ax_id}=AXIS2_PLACEMENT_3D('{cid}_frame',#{pt_id},#8,#9);")
        # Export faceted shell vertex/face summary bounded cleanly for STEP compactness
        face_refs: list[str] = []
        max_step_faces = min(int(faces.shape[0]), 64)
        for fi in range(max_step_faces):
            tri = faces[fi]
            p_ids: list[int] = []
            for vi in tri:
                vx, vy, vz = verts[int(vi)]
                lines.append(f"#{eid}=CARTESIAN_POINT('',({vx:.4f},{vy:.4f},{vz:.4f}));")
                p_ids.append(eid)
                eid += 1
            loop_id = eid
            bound_id = eid + 1
            face_id = eid + 2
            eid += 3
            lines.append(f"#{loop_id}=POLY_LOOP('',(#{p_ids[0]},#{p_ids[1]},#{p_ids[2]}));")
            lines.append(f"#{bound_id}=FACE_OUTER_BOUND('',#{loop_id},.T.);")
            lines.append(f"#{face_id}=FACE_SURFACE('',(#{bound_id}),#{ax_id},.T.);")
            face_refs.append(f"#{face_id}")
        lines.append(f"#{shell_id}=CLOSED_SHELL('{cid}_shell',({','.join(face_refs)}));")
        lines.append(f"#{solid_id}=MANIFOLD_SOLID_BREP('{cid}',#{shell_id});")
    lines.append(f"/* FEATURE_HISTORY_STEPS count={len(history)} */")
    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;")
    return "\n".join(lines) + "\n"


def _export_gltf(asm_name: str, meshes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]]) -> str:
    """Export standards-compliant glTF 2.0 JSON with embedded base64 binary buffer & PBR materials."""
    bin_chunks = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials_list: list[dict[str, Any]] = []
    mat_idx_map: dict[str, int] = {}
    gltf_meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def _pad4() -> None:
        rem = len(bin_chunks) % 4
        if rem:
            bin_chunks.extend(b"\x00" * (4 - rem))

    for comp, verts, faces in meshes:
        mat_id = comp["material"]
        if mat_id not in mat_idx_map:
            mat = MATERIAL_LIBRARY[mat_id]
            rgb = _hex_to_rgb01(mat["color_hex"])
            is_metal = mat["process_family"] in ("cnc_machined", "sheet_metal") and mat_id != "delrin_pom"
            mat_idx_map[mat_id] = len(materials_list)
            materials_list.append({
                "name": mat["display_name"],
                "pbrMetallicRoughness": {
                    "baseColorFactor": [rgb[0], rgb[1], rgb[2], 1.0],
                    "metallicFactor": 0.82 if is_metal else 0.05,
                    "roughnessFactor": 0.30 if is_metal else 0.55,
                },
            })

        # Unroll per-triangle vertices for crisp flat normals in glTF viewers
        f_count = int(faces.shape[0])
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        norms = np.cross(v1 - v0, v2 - v0)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = np.where(lens > 1e-12, norms / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))

        pos_flat = np.empty((f_count * 3, 3), dtype=np.float32)
        nrm_flat = np.empty((f_count * 3, 3), dtype=np.float32)
        pos_flat[0::3] = v0.astype(np.float32)
        pos_flat[1::3] = v1.astype(np.float32)
        pos_flat[2::3] = v2.astype(np.float32)
        nrm_flat[0::3] = norms.astype(np.float32)
        nrm_flat[1::3] = norms.astype(np.float32)
        nrm_flat[2::3] = norms.astype(np.float32)
        idx_flat = np.arange(f_count * 3, dtype=np.uint32)

        # Positions bufferView + accessor
        _pad4()
        pos_off = len(bin_chunks)
        pos_bytes = pos_flat.tobytes()
        bin_chunks.extend(pos_bytes)
        pos_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes), "target": 34962})
        pos_acc = len(accessors)
        accessors.append({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": int(pos_flat.shape[0]),
            "type": "VEC3",
            "min": [round(float(x), 5) for x in pos_flat.min(axis=0)],
            "max": [round(float(x), 5) for x in pos_flat.max(axis=0)],
        })

        # Normals bufferView + accessor
        _pad4()
        nrm_off = len(bin_chunks)
        nrm_bytes = nrm_flat.tobytes()
        bin_chunks.extend(nrm_bytes)
        nrm_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes), "target": 34962})
        nrm_acc = len(accessors)
        accessors.append({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": int(nrm_flat.shape[0]),
            "type": "VEC3",
        })

        # Indices bufferView + accessor
        _pad4()
        idx_off = len(bin_chunks)
        idx_bytes = idx_flat.tobytes()
        bin_chunks.extend(idx_bytes)
        idx_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes), "target": 34963})
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": int(idx_flat.shape[0]),
            "type": "SCALAR",
        })

        mesh_idx = len(gltf_meshes)
        gltf_meshes.append({
            "name": comp["id"],
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "indices": idx_acc,
                "material": mat_idx_map[mat_id],
            }],
        })
        nodes.append({
            "name": comp["id"],
            "mesh": mesh_idx,
            "extras": {
                "material": mat_id,
                "type": comp["type"],
                "explode_vec_mm": comp["geometry_metrics"]["explode_vec_mm"],
            },
        })

    b64 = base64.b64encode(bytes(bin_chunks)).decode("ascii")
    gltf_doc = {
        "asset": {"version": "2.0", "generator": "ExoCore 3D Studio"},
        "scene": 0,
        "scenes": [{"name": asm_name, "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": materials_list,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"uri": f"data:application/octet-stream;base64,{b64}", "byteLength": len(bin_chunks)}],
    }
    return json.dumps(gltf_doc, indent=2, allow_nan=False)


def _export_openscad(asm_name: str, comps: list[dict[str, Any]]) -> str:
    """Export clean editable parametric OpenSCAD script with explode slider."""
    lines = [
        f"// ExoCore 3D Studio — Parametric OpenSCAD Export ({asm_name})",
        "$fn = 48;",
        "explode = 0.0; // [0.0:0.01:1.0]",
        "",
    ]
    for c in comps:
        cid = re.sub(r"[^A-Za-z0-9_]", "_", c["id"])
        d = c["dimensions_mm"]
        for k, v in sorted(d.items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lines.append(f"{cid}_{k} = {v};")
    lines.append("")

    for c in comps:
        cid = re.sub(r"[^A-Za-z0-9_]", "_", c["id"])
        mat = MATERIAL_LIBRARY[c["material"]]
        rgb = _hex_to_rgb01(mat["color_hex"])
        px, py, pz = c["position_mm"]
        rx, ry, rz = c["rotation_deg"]
        ex, ey, ez = c["geometry_metrics"]["explode_vec_mm"]
        pt = c["type"]
        lines.append(f"module part_{cid}() {{")
        lines.append(f"  color([{rgb[0]}, {rgb[1]}, {rgb[2]}])")
        lines.append(f"  translate([{px:.3f} + explode*{ex:.3f}, {py:.3f} + explode*{ey:.3f}, {pz:.3f} + explode*{ez:.3f}])")
        lines.append(f"  rotate([{rx:.3f}, {ry:.3f}, {rz:.3f}]) {{")
        if pt == "box":
            lines.append(f"    cube([{cid}_length_mm, {cid}_width_mm, {cid}_height_mm], center=true);")
        elif pt == "plate":
            lines.append(f"    cube([{cid}_length_mm, {cid}_width_mm, {cid}_thickness_mm], center=true);")
        elif pt in ("cylinder", "shaft"):
            lines.append(f"    cylinder(d={cid}_diameter_mm, h={cid}_length_mm, center=true);")
        elif pt in ("tube", "bearing"):
            h_var = f"{cid}_length_mm" if pt == "tube" else f"{cid}_width_mm"
            lines.append(f"    difference() {{ cylinder(d={cid}_outer_diameter_mm, h={h_var}, center=true); cylinder(d={cid}_inner_diameter_mm, h={h_var}+1, center=true); }}")
        elif pt == "l_bracket":
            lines.append(f"    translate([-{cid}_length_mm/2, 0, -{cid}_height_mm/2]) rotate([90,0,0]) linear_extrude({cid}_width_mm, center=true)")
            lines.append(f"      polygon([[0,0],[{cid}_length_mm,0],[{cid}_length_mm,{cid}_thickness_mm],[{cid}_thickness_mm,{cid}_thickness_mm],[{cid}_thickness_mm,{cid}_height_mm],[0,{cid}_height_mm]]);")
        elif pt == "heatsink":
            lines.append(f"    union() {{")
            lines.append(f"      translate([0,0,-({cid}_height_mm-{cid}_base_thickness_mm)/2]) cube([{cid}_length_mm, {cid}_width_mm, {cid}_base_thickness_mm], center=true);")
            lines.append(f"      for (i=[0:{cid}_fin_count-1]) translate([-({cid}_length_mm-{cid}_fin_thickness_mm)/2 + i*({cid}_length_mm-{cid}_fin_thickness_mm)/max({cid}_fin_count-1,1), 0, {cid}_base_thickness_mm/2])")
            lines.append(f"        cube([{cid}_fin_thickness_mm, {cid}_width_mm, {cid}_height_mm-{cid}_base_thickness_mm], center=true);")
            lines.append(f"    }}")
        elif pt == "enclosure":
            lines.append(f"    difference() {{")
            lines.append(f"      cube([{cid}_length_mm, {cid}_width_mm, {cid}_height_mm], center=true);")
            lines.append(f"      translate([0,0,{cid}_wall_thickness_mm/2+0.5]) cube([{cid}_length_mm-2*{cid}_wall_thickness_mm, {cid}_width_mm-2*{cid}_wall_thickness_mm, {cid}_height_mm-{cid}_wall_thickness_mm+1], center=true);")
            lines.append(f"    }}")
        elif pt == "duct":
            lines.append(f"    difference() {{")
            lines.append(f"      cube([{cid}_length_mm, {cid}_width_mm, {cid}_height_mm], center=true);")
            lines.append(f"      cube([{cid}_length_mm+2, {cid}_width_mm-2*{cid}_wall_thickness_mm, {cid}_height_mm-2*{cid}_wall_thickness_mm], center=true);")
            lines.append(f"    }}")
        elif pt == "flange":
            lines.append(f"    difference() {{ union() {{ translate([0,0,-({cid}_height_mm-{cid}_flange_thickness_mm)/2]) cylinder(d={cid}_outer_diameter_mm, h={cid}_flange_thickness_mm, center=true); cylinder(d={cid}_collar_diameter_mm, h={cid}_height_mm, center=true); }} cylinder(d={cid}_bore_diameter_mm, h={cid}_height_mm+2, center=true); }}")
        elif pt == "fastener":
            lines.append(f"    union() {{ translate([0,0,-{cid}_head_height_mm/2]) cylinder(d={cid}_thread_diameter_mm, h={cid}_length_mm, center=true); translate([0,0,{cid}_length_mm/2]) cylinder(d={cid}_head_diameter_mm, h={cid}_head_height_mm, center=true); }}")
        elif pt == "gear":
            lines.append(f"    difference() {{ cylinder(d={cid}_module_mm*{cid}_teeth + 2*{cid}_module_mm, h={cid}_face_width_mm, center=true); if ({cid}_bore_diameter_mm > 0) cylinder(d={cid}_bore_diameter_mm, h={cid}_face_width_mm+2, center=true); }}")
        else:  # extrusion_2020
            lines.append(f"    cube([{cid}_width_mm, {cid}_height_mm, {cid}_length_mm], center=true);")
        lines.append("  }")
        lines.append("}")
        lines.append(f"part_{cid}();")
        lines.append("")
    return "\n".join(lines)


def _export_dxf(comps: list[dict[str, Any]]) -> str:
    """Export clean 2D orthographic top-view DXF (R12/AC1009) bounding profiles."""
    lines = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for c in comps:
        bmin = c["geometry_metrics"]["bbox_min_mm"]
        bmax = c["geometry_metrics"]["bbox_max_mm"]
        x0, y0 = float(bmin[0]), float(bmin[1])
        x1, y1 = float(bmax[0]), float(bmax[1])
        layer = re.sub(r"[^A-Za-z0-9_]", "_", c["id"])[:31]
        segs = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
        for (ax, ay), (bx, by) in segs:
            lines.extend([
                "0", "LINE", "8", layer,
                "10", f"{ax:.4f}", "20", f"{ay:.4f}", "30", "0.0",
                "11", f"{bx:.4f}", "21", f"{by:.4f}", "31", "0.0",
            ])
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines) + "\n"


def _safe_json_for_script_tag(obj: Any) -> str:
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _export_html_viewer(
    asm: dict[str, Any],
    meshes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    fea_data: dict[str, Any],
    cfd_data: dict[str, Any],
    bom_data: dict[str, Any],
) -> str:
    """Generate a 100% self-contained zero-CDN offline HTML5 interactive 3D studio viewer."""
    fea_by_id = {r["component_id"]: r for r in fea_data.get("component_results", [])}
    cfd_by_id = {r["component_id"]: r for r in cfd_data.get("conjugate_thermal", {}).get("component_temperatures", [])}

    parts_payload: list[dict[str, Any]] = []
    for comp, verts, faces in meshes:
        cid = comp["id"]
        mat = MATERIAL_LIBRARY[comp["material"]]
        gm = comp["geometry_metrics"]
        fr = fea_by_id.get(cid, {})
        cr = cfd_by_id.get(cid, {})
        parts_payload.append({
            "id": cid,
            "name": comp["name"],
            "type": comp["type"],
            "material": comp["material"],
            "material_name": mat["display_name"],
            "color_hex": mat["color_hex"],
            "mass_g": gm["mass_g"],
            "volume_cm3": gm["volume_cm3"],
            "size_mm": gm["size_mm"],
            "watertight": gm["mesh_stats"]["watertight"],
            "explode_vec": gm["explode_vec_mm"],
            "fea_vm_mpa": fr.get("stresses_mpa", {}).get("von_mises", 0.0),
            "fea_fos": fr.get("factor_of_safety", 999.0),
            "fea_heat": fr.get("heatmap_value", 0.0),
            "cfd_temp_c": cr.get("temperature_c", cfd_data.get("ambient_temp_c", 25.0)),
            "cfd_heat": cr.get("heatmap_value", 0.0),
            "v": [[round(float(x), 3) for x in row] for row in verts],
            "f": [[int(a), int(b), int(c)] for a, b, c in faces],
        })

    studio_payload = {
        "assembly_name": asm["assembly_name"],
        "revision": asm["revision"],
        "total_mass_g": asm["assembly_metrics"]["total_mass_g"],
        "min_fos": fea_data.get("summary", {}).get("min_factor_of_safety", 0.0),
        "max_temp_c": cfd_data.get("conjugate_thermal", {}).get("max_temperature_c", 25.0),
        "drag_n": cfd_data.get("external_aerodynamics", {}).get("drag_force_n", 0.0),
        "bom_total_usd": bom_data["summary"]["total_extended_usd"],
        "bom_csv": bom_data["bom_csv"],
        "parts": parts_payload,
    }
    safe_json = _safe_json_for_script_tag(studio_payload)
    title_esc = html.escape(asm["assembly_name"], quote=True)

    # Pre-render escaped BOM rows for the sidebar table
    bom_rows_html: list[str] = []
    for item in bom_data["line_items"]:
        ps = item["primary_supplier"]
        pid_e = html.escape(str(item["part_id"]), quote=True)
        name_e = html.escape(str(item["name"]), quote=True)
        mat_e = html.escape(str(item["material_display_name"]), quote=True)
        sup_e = html.escape(str(ps["supplier_name"]), quote=True)
        sku_e = html.escape(str(ps["sku_or_spec"]), quote=True)
        url_e = html.escape(str(ps["buy_url"]), quote=True)
        bom_rows_html.append(
            f'<tr data-part-id="{pid_e}">'
            f"<td>{item['line_no']}</td>"
            f"<td><code>{pid_e}</code><br><small>{name_e}</small></td>"
            f"<td>{mat_e}</td>"
            f"<td>{item['total_qty']}</td>"
            f"<td>${item['unit_usd']:.2f}</td>"
            f"<td>${item['extended_usd']:.2f}</td>"
            f'<td><a href="{url_e}" target="_blank" rel="noopener noreferrer">{sup_e} ({sku_e})</a></td>'
            f"</tr>"
        )
    bom_tbody = "\n".join(bom_rows_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ExoCore 3D Studio — {title_esc}</title>
<style>
  :root {{
    --bg: #0b0f17; --panel: #121826; --card: #1a2234; --border: #28354d;
    --text: #e6edf7; --muted: #93a4be; --accent: #38bdf8; --gold: #f59e0b;
    --ok: #22c55e; --warn: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); height: 100vh; overflow: hidden; display: grid; grid-template-columns: 1fr 410px; }}
  #viewport-wrap {{ position: relative; display: flex; flex-direction: column; height: 100vh; }}
  #toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--border); font-size: 13px; }}
  #toolbar strong {{ color: var(--accent); letter-spacing: 0.4px; }}
  .ctrl {{ display: flex; align-items: center; gap: 6px; background: var(--card); padding: 4px 9px; border-radius: 6px; border: 1px solid var(--border); }}
  button, select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 4px 8px; cursor: pointer; font-size: 12px; }}
  button:hover, select:hover {{ border-color: var(--accent); }}
  button.active {{ background: #1d4ed8; border-color: var(--accent); }}
  #canvas3d {{ flex: 1; width: 100%; display: block; cursor: grab; background: radial-gradient(circle at 50% 45%, #162033 0%, #090d14 100%); }}
  #canvas3d:active {{ cursor: grabbing; }}
  #legend {{ position: absolute; left: 14px; bottom: 14px; background: rgba(18,24,38,0.88); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 12px; pointer-events: none; }}
  .grad-bar {{ width: 180px; height: 10px; border-radius: 4px; margin: 4px 0; background: linear-gradient(90deg, #1d4ed8, #06b6d4, #22c55e, #eab308, #ef4444); }}
  #sidebar {{ background: var(--panel); border-left: 1px solid var(--border); display: flex; flex-direction: column; height: 100vh; overflow-y: auto; padding: 12px; gap: 12px; font-size: 12.5px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }}
  .card h3 {{ margin: 0 0 8px 0; font-size: 13px; color: var(--accent); display: flex; justify-content: space-between; align-items: center; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); }}
  .kpi .val {{ font-size: 14px; font-weight: 700; margin-top: 2px; }}
  .part-list {{ max-height: 150px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }}
  .part-btn {{ text-align: left; display: flex; justify-content: space-between; align-items: center; padding: 5px 8px; }}
  .swatch {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 6px; border: 1px solid rgba(255,255,255,0.3); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 5px 4px; text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); position: sticky; top: 0; background: var(--card); }}
  tr[data-part-id]:hover {{ background: rgba(56,189,248,0.12); cursor: pointer; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<div id="viewport-wrap">
  <div id="toolbar">
    <strong>EXOCORE 3D STUDIO</strong>
    <div class="ctrl">
      <label for="view-mode">Mode</label>
      <select id="view-mode">
        <option value="shaded">Shaded Materials</option>
        <option value="fea">FEA Stress Heatmap</option>
        <option value="cfd">CFD / Thermal Heatmap</option>
        <option value="wireframe">X-Ray Wireframe</option>
      </select>
    </div>
    <div class="ctrl">
      <label for="explode-slider">Explode</label>
      <input id="explode-slider" type="range" min="0" max="100" value="0">
      <span id="explode-val">0%</span>
      <button id="btn-anim-explode" type="button">Animate</button>
    </div>
    <div class="ctrl">
      <label for="section-slider">Section Z-Cut</label>
      <input id="section-slider" type="range" min="0" max="100" value="100">
      <span id="section-val">100%</span>
    </div>
    <button id="btn-iso" type="button">Iso</button>
    <button id="btn-top" type="button">Top</button>
    <button id="btn-front" type="button">Front</button>
    <button id="btn-reset" type="button">Reset</button>
  </div>
  <canvas id="canvas3d"></canvas>
  <div id="legend">
    <div id="legend-title">Shaded Materials (Drag: Orbit | Wheel: Zoom | Click: Select)</div>
    <div id="legend-bar-wrap" style="display:none;">
      <div class="grad-bar"></div>
      <div style="display:flex;justify-content:space-between;color:#93a4be;"><span>Low (0.0)</span><span>Mid (0.5)</span><span>High (1.0)</span></div>
    </div>
  </div>
</div>

<aside id="sidebar">
  <div class="card">
    <h3>Assembly Overview <span>Rev {asm['revision']}</span></h3>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Total Mass</div><div class="val">{asm['assembly_metrics']['total_mass_g']:.1f} g</div></div>
      <div class="kpi"><div class="lbl">Min FEA FoS</div><div class="val">{fea_data.get('summary', {}).get('min_factor_of_safety', 0.0):.2f}x</div></div>
      <div class="kpi"><div class="lbl">Max Temp (CFD)</div><div class="val">{cfd_data.get('conjugate_thermal', {}).get('max_temperature_c', 25.0):.1f} &deg;C</div></div>
      <div class="kpi"><div class="lbl">Est. BOM Total</div><div class="val">${bom_data['summary']['total_extended_usd']:.2f}</div></div>
    </div>
  </div>

  <div class="card">
    <h3>Component Inspector <button id="btn-isolate" type="button">Isolate Selected</button></h3>
    <div id="inspector-body" style="color:var(--muted);">Click any part in 3D or below to inspect stress, thermal, and mass data.</div>
    <div class="part-list" id="part-list" style="margin-top:8px;"></div>
  </div>

  <div class="card">
    <h3>Priced BOM &amp; Where to Buy <button id="btn-copy-csv" type="button">Copy CSV</button></h3>
    <div style="overflow-x:auto; max-height:320px;">
      <table>
        <thead><tr><th>#</th><th>Part</th><th>Material</th><th>Qty</th><th>Unit</th><th>Ext</th><th>Where to Buy</th></tr></thead>
        <tbody id="bom-tbody">{bom_tbody}</tbody>
      </table>
    </div>
  </div>
</aside>

<script id="studio-data" type="application/json">{safe_json}</script>
<script>
(function() {{
  "use strict";
  const data = JSON.parse(document.getElementById("studio-data").textContent);
  const canvas = document.getElementById("canvas3d");
  const ctx = canvas.getContext("2d");

  let yaw = 0.65, pitch = 0.45, zoom = 1.0, panX = 0, panY = 0;
  let explode = 0.0, zCutFrac = 1.0, mode = "shaded";
  let selectedId = null, isolateSelected = false, animatingExplode = false, animDir = 1;
  let lastProjectedTris = [];

  // Compute global center and bounding radius
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const p of data.parts) {{
    for (const v of p.v) {{
      if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0];
      if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1];
      if (v[2] < minZ) minZ = v[2]; if (v[2] > maxZ) maxZ = v[2];
    }}
  }}
  const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY), cz = 0.5 * (minZ + maxZ);
  const diag = Math.max(10, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ));

  function hexToRgb(hex) {{
    const h = hex.replace("#", "");
    return [parseInt(h.slice(0,2),16)||180, parseInt(h.slice(2,4),16)||190, parseInt(h.slice(4,6),16)||200];
  }}

  function heatColor(t) {{
    const c = Math.max(0, Math.min(1, t));
    const stops = [[29,78,216],[6,182,212],[34,197,94],[234,179,8],[239,68,68]];
    const scaled = c * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(scaled));
    const frac = scaled - idx;
    const a = stops[idx], b = stops[idx + 1];
    return [
      Math.round(a[0] + (b[0] - a[0]) * frac),
      Math.round(a[1] + (b[1] - a[1]) * frac),
      Math.round(a[2] + (b[2] - a[2]) * frac)
    ];
  }}

  function project(x, y, z, w, h) {{
    const dx = x - cx, dy = y - cy, dz = z - cz;
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = dx * cyaw - dy * syaw;
    const y1 = dx * syaw + dy * cyaw;
    const y2 = y1 * cp - dz * sp;
    const z2 = y1 * sp + dz * cp;
    const fov = Math.min(w, h) * 0.88 * zoom;
    const dist = diag * 2.1 + y2;
    const s = fov / Math.max(dist, 5.0);
    return [w * 0.5 + panX + x1 * s, h * 0.5 + panY - z2 * s, dist];
  }}

  function render() {{
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {{
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }}
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    ctx.clearRect(0, 0, w, h);

    // Ground grid
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    const gridR = Math.ceil(diag * 0.65 / 20) * 20;
    for (let g = -gridR; g <= gridR; g += 20) {{
      const a = project(cx + g, cy - gridR, minZ - 2, w, h);
      const b = project(cx + g, cy + gridR, minZ - 2, w, h);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      const c = project(cx - gridR, cy + g, minZ - 2, w, h);
      const d = project(cx + gridR, cy + g, minZ - 2, w, h);
      ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
    }}

    const zSpan = Math.max(1, (maxZ - minZ) * (1 + explode));
    const zLimit = minZ - 5 + zCutFrac * (zSpan + 20);
    const light = [0.45, -0.55, 0.70];
    const tris = [];

    for (const p of data.parts) {{
      if (isolateSelected && selectedId && p.id !== selectedId) continue;
      const ex = p.explode_vec[0] * explode;
      const ey = p.explode_vec[1] * explode;
      const ez = p.explode_vec[2] * explode;
      const baseRgb = mode === "fea" ? heatColor(p.fea_heat) : (mode === "cfd" ? heatColor(p.cfd_heat) : hexToRgb(p.color_hex));
      const isSel = p.id === selectedId;

      for (const f of p.f) {{
        const va = p.v[f[0]], vb = p.v[f[1]], vc = p.v[f[2]];
        const ax = va[0] + ex, ay = va[1] + ey, az = va[2] + ez;
        const bx = vb[0] + ex, by = vb[1] + ey, bz = vb[2] + ez;
        const cx3 = vc[0] + ex, cy3 = vc[1] + ey, cz3 = vc[2] + ez;
        if (zCutFrac < 0.999 && (az + bz + cz3) / 3.0 > zLimit) continue;

        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx3 - ax, vy = cy3 - ay, vz = cz3 - az;
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;

        const pa = project(ax, ay, az, w, h);
        const pb = project(bx, by, bz, w, h);
        const pc = project(cx3, cy3, cz3, w, h);
        const depth = (pa[2] + pb[2] + pc[2]) / 3.0;
        const shade = Math.max(0.24, Math.min(1.0, 0.36 + 0.64 * Math.abs(nx * light[0] + ny * light[1] + nz * light[2])));
        tris.push({{ partId: p.id, pa, pb, pc, depth, rgb: baseRgb, shade, isSel }});
      }}
    }}

    tris.sort((a, b) => b.depth - a.depth);
    lastProjectedTris = tris;

    for (const t of tris) {{
      ctx.beginPath();
      ctx.moveTo(t.pa[0], t.pa[1]);
      ctx.lineTo(t.pb[0], t.pb[1]);
      ctx.lineTo(t.pc[0], t.pc[1]);
      ctx.closePath();
      const r = Math.min(255, Math.round(t.rgb[0] * t.shade + (t.isSel ? 45 : 0)));
      const g = Math.min(255, Math.round(t.rgb[1] * t.shade + (t.isSel ? 30 : 0)));
      const b = Math.min(255, Math.round(t.rgb[2] * t.shade));
      if (mode === "wireframe") {{
        ctx.fillStyle = `rgba(${{r}},${{g}},${{b}},0.16)`;
        ctx.fill();
        ctx.strokeStyle = t.isSel ? "#f59e0b" : "rgba(56,189,248,0.58)";
        ctx.lineWidth = t.isSel ? 1.4 : 0.7;
        ctx.stroke();
      }} else {{
        ctx.fillStyle = `rgb(${{r}},${{g}},${{b}})`;
        ctx.fill();
        ctx.strokeStyle = t.isSel ? "rgba(245,158,11,0.75)" : "rgba(15,23,42,0.22)";
        ctx.lineWidth = t.isSel ? 1.1 : 0.45;
        ctx.stroke();
      }}
    }}
  }}

  function selectPart(pid) {{
    selectedId = pid;
    const p = data.parts.find(x => x.id === pid);
    const box = document.getElementById("inspector-body");
    box.textContent = "";
    if (!p) {{
      box.textContent = "Click any part in 3D or below to inspect stress, thermal, and mass data.";
    }} else {{
      const rows = [
        ["Part ID", p.id],
        ["Name / Type", p.name + " (" + p.type + ")"],
        ["Material", p.material_name],
        ["Size (mm)", p.size_mm.map(v => v.toFixed(1)).join(" x ")],
        ["Mass / Vol", p.mass_g.toFixed(2) + " g / " + p.volume_cm3.toFixed(2) + " cm3"],
        ["Watertight", p.watertight ? "YES (Closed Manifold)" : "CHECK"],
        ["FEA Stress / FoS", p.fea_vm_mpa.toFixed(2) + " MPa | FoS " + p.fea_fos.toFixed(2) + "x"],
        ["CFD Temp", p.cfd_temp_c.toFixed(1) + " C"]
      ];
      for (const [k, v] of rows) {{
        const line = document.createElement("div");
        line.style.display = "flex"; line.style.justifyContent = "space-between"; line.style.padding = "2px 0";
        const kl = document.createElement("span"); kl.style.color = "#93a4be"; kl.textContent = k;
        const vl = document.createElement("strong"); vl.textContent = v;
        line.appendChild(kl); line.appendChild(vl);
        box.appendChild(line);
      }}
    }}
    for (const btn of document.querySelectorAll(".part-btn")) {{
      btn.classList.toggle("active", btn.dataset.partId === pid);
    }}
    render();
  }}

  // Build component list buttons safely
  const plist = document.getElementById("part-list");
  for (const p of data.parts) {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "part-btn";
    btn.dataset.partId = p.id;
    const left = document.createElement("span");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = p.color_hex;
    left.appendChild(sw);
    left.appendChild(document.createTextNode(p.id + " (" + p.material + ")"));
    const right = document.createElement("span");
    right.style.color = "#93a4be";
    right.textContent = p.mass_g.toFixed(1) + "g";
    btn.appendChild(left); btn.appendChild(right);
    btn.addEventListener("click", () => selectPart(p.id));
    plist.appendChild(btn);
  }}

  for (const row of document.querySelectorAll("#bom-tbody tr[data-part-id]")) {{
    row.addEventListener("click", (ev) => {{
      if (ev.target.tagName === "A") return;
      selectPart(row.dataset.partId);
    }});
  }}

  // Mouse orbit / pan / zoom / click-to-select
  let dragging = false, moved = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", (e) => {{ dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY; }});
  window.addEventListener("mouseup", () => {{ dragging = false; }});
  window.addEventListener("mousemove", (e) => {{
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.hypot(dx, dy) > 2) moved = true;
    lastX = e.clientX; lastY = e.clientY;
    if (e.shiftKey) {{ panX += dx; panY += dy; }}
    else {{ yaw += dx * 0.01; pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.01)); }}
    render();
  }});
  canvas.addEventListener("wheel", (e) => {{
    e.preventDefault();
    zoom = Math.max(0.25, Math.min(5.0, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
    render();
  }}, {{ passive: false }});

  function ptInTri(px, py, a, b, c) {{
    const d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
    const d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
    const d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
    const hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0);
    const hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0);
    return !(hasNeg && hasPos);
  }}

  canvas.addEventListener("click", (e) => {{
    if (moved) return;
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    for (let i = lastProjectedTris.length - 1; i >= 0; i--) {{
      const t = lastProjectedTris[i];
      if (ptInTri(mx, my, t.pa, t.pb, t.pc)) {{ selectPart(t.partId); return; }}
    }}
    selectPart(null);
  }});

  document.getElementById("view-mode").addEventListener("change", (e) => {{
    mode = e.target.value;
    const barWrap = document.getElementById("legend-bar-wrap");
    const ltitle = document.getElementById("legend-title");
    if (mode === "fea") {{ barWrap.style.display = "block"; ltitle.textContent = "FEA von Mises Stress Heatmap (Min FoS: " + data.min_fos.toFixed(2) + "x)"; }}
    else if (mode === "cfd") {{ barWrap.style.display = "block"; ltitle.textContent = "CFD / Thermal Heatmap (Max Temp: " + data.max_temp_c.toFixed(1) + " C)"; }}
    else if (mode === "wireframe") {{ barWrap.style.display = "none"; ltitle.textContent = "X-Ray Wireframe Inspection"; }}
    else {{ barWrap.style.display = "none"; ltitle.textContent = "Shaded Materials (Drag: Orbit | Wheel: Zoom | Click: Select)"; }}
    render();
  }});

  const expSlider = document.getElementById("explode-slider");
  const expVal = document.getElementById("explode-val");
  expSlider.addEventListener("input", () => {{
    explode = Number(expSlider.value) / 100.0;
    expVal.textContent = expSlider.value + "%";
    render();
  }});

  document.getElementById("btn-anim-explode").addEventListener("click", (e) => {{
    animatingExplode = !animatingExplode;
    e.target.classList.toggle("active", animatingExplode);
    function step() {{
      if (!animatingExplode) return;
      let v = Number(expSlider.value) + animDir * 2;
      if (v >= 100) {{ v = 100; animDir = -1; }}
      else if (v <= 0) {{ v = 0; animDir = 1; }}
      expSlider.value = String(v);
      expVal.textContent = v + "%";
      explode = v / 100.0;
      render();
      requestAnimationFrame(step);
    }}
    if (animatingExplode) requestAnimationFrame(step);
  }});

  const secSlider = document.getElementById("section-slider");
  const secVal = document.getElementById("section-val");
  secSlider.addEventListener("input", () => {{
    zCutFrac = Number(secSlider.value) / 100.0;
    secVal.textContent = secSlider.value + "%";
    render();
  }});

  document.getElementById("btn-iso").addEventListener("click", () => {{ yaw = 0.65; pitch = 0.45; render(); }});
  document.getElementById("btn-top").addEventListener("click", () => {{ yaw = 0.0; pitch = 1.45; render(); }});
  document.getElementById("btn-front").addEventListener("click", () => {{ yaw = 0.0; pitch = 0.0; render(); }});
  document.getElementById("btn-reset").addEventListener("click", () => {{
    yaw = 0.65; pitch = 0.45; zoom = 1.0; panX = 0; panY = 0;
    explode = 0; expSlider.value = "0"; expVal.textContent = "0%";
    zCutFrac = 1.0; secSlider.value = "100"; secVal.textContent = "100%";
    isolateSelected = false; document.getElementById("btn-isolate").classList.remove("active");
    render();
  }});

  document.getElementById("btn-isolate").addEventListener("click", (e) => {{
    if (!selectedId && data.parts.length > 0) selectPart(data.parts[0].id);
    isolateSelected = !isolateSelected;
    e.target.classList.toggle("active", isolateSelected);
    render();
  }});

  document.getElementById("btn-copy-csv").addEventListener("click", (e) => {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(data.bom_csv).then(() => {{
        e.target.textContent = "Copied!";
        setTimeout(() => {{ e.target.textContent = "Copy CSV"; }}, 1500);
      }});
    }}
  }});

  window.addEventListener("resize", render);
  render();
}})();
</script>
</body>
</html>
"""


def _action_export_cad_and_interactive_viewer(params: dict[str, Any]) -> dict[str, Any]:
    asm_name, raw_comps, hist, rev = _extract_assembly_components(params.get("assembly"))
    evaluated = _evaluate_assembly(asm_name, raw_comps, hist, rev)

    comp_filter = params.get("component_id")
    if comp_filter is not None:
        cid = _req_id(comp_filter, "component_id")
        target_comps = [c for c in evaluated["components"] if c["id"] == cid]
        if not target_comps:
            raise ValueError(f"Component {cid!r} not found in assembly")
        scope = "component"
    else:
        target_comps = list(evaluated["components"])
        scope = "assembly"

    raw_formats = params.get("formats", ["stl", "obj", "step_ap214", "gltf", "openscad", "html_viewer"])
    if not isinstance(raw_formats, list) or not raw_formats:
        raise ValueError("formats must be a non-empty list of format names")
    formats: list[str] = []
    for fmt in raw_formats:
        if not isinstance(fmt, str) or fmt not in _EXPORT_FORMATS:
            raise ValueError(f"Unsupported export format {fmt!r}. Valid: {sorted(_EXPORT_FORMATS)}")
        if fmt not in formats:
            formats.append(fmt)

    meshes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    for c in target_comps:
        v, f = _build_world_mesh(c)
        meshes.append((c, v, f))

    exports: dict[str, str] = {}
    byte_sizes: dict[str, int] = {}

    if "stl" in formats:
        exports["stl"] = _export_stl(asm_name, meshes)
    if "obj" in formats:
        exports["obj"] = _export_obj(asm_name, meshes)
    if "step_ap214" in formats:
        exports["step_ap214"] = _export_step_ap214(asm_name, meshes, hist)
    if "gltf" in formats:
        exports["gltf"] = _export_gltf(asm_name, meshes)
    if "openscad" in formats:
        exports["openscad"] = _export_openscad(asm_name, target_comps)
    if "dxf" in formats:
        exports["dxf"] = _export_dxf(target_comps)
    if "html_viewer" in formats:
        fea_data = params.get("fea_result")
        if not isinstance(fea_data, dict) or "component_results" not in fea_data:
            fea_data = _action_run_fea_stress_analysis({"assembly": evaluated, "scope": "assembly"})
        cfd_data = params.get("cfd_result")
        if not isinstance(cfd_data, dict) or "conjugate_thermal" not in cfd_data:
            cfd_data = _action_run_cfd_and_thermal_analysis({"assembly": evaluated, "scope": "assembly"})
        bom_data = params.get("bom_result")
        if not isinstance(bom_data, dict) or "line_items" not in bom_data:
            bom_params: dict[str, Any] = {"assembly": evaluated, "quantity": 1}
            if comp_filter is not None:
                bom_params["component_id"] = comp_filter
            bom_data = _action_generate_bom_and_sourcing(bom_params)
        exports["html_viewer"] = _export_html_viewer(evaluated, meshes, fea_data, cfd_data, bom_data)

    for k, content in exports.items():
        byte_sizes[k] = len(content.encode("utf-8"))

    return {
        "assembly_name": asm_name,
        "scope": scope,
        "exported_component_ids": [c["id"] for c in target_comps],
        "formats_exported": formats,
        "total_triangles": int(sum(f.shape[0] for _, _, f in meshes)),
        "total_vertices": int(sum(v.shape[0] for _, v, _ in meshes)),
        "byte_sizes": byte_sizes,
        "exports": exports,
    }


# ---------------------------------------------------------------------------
# 11. Action 7: run_self_cert() — Deep Non-Vacuous Physical Certification
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    """Certify geometry watertightness, FEA stiffness, CFD/thermal monotonicity, swaps, BOM & exports."""
    # 1. Build realistic multi-part CNC electronics cooling bracket assembly
    base_components = [
        {
            "id": "base_plate",
            "name": "CNC Mounting Base Plate",
            "type": "plate",
            "material": "6061_t6_al",
            "dimensions_mm": {"length_mm": 120.0, "width_mm": 80.0, "thickness_mm": 8.0},
            "position_mm": [0.0, 0.0, 0.0],
            "grounded": True,
        },
        {
            "id": "main_heatsink",
            "name": "Finned Power Electronics Heatsink",
            "type": "heatsink",
            "material": "6061_t6_al",
            "dimensions_mm": {
                "length_mm": 80.0, "width_mm": 60.0, "height_mm": 28.0,
                "base_thickness_mm": 6.0, "fin_count": 8, "fin_thickness_mm": 2.4,
            },
            "position_mm": [-10.0, 0.0, 30.0],
        },
        {
            "id": "support_bracket",
            "name": "Cantilever Load Support L-Bracket",
            "type": "l_bracket",
            "material": "6061_t6_al",
            "dimensions_mm": {"length_mm": 48.0, "width_mm": 40.0, "height_mm": 48.0, "thickness_mm": 6.0},
            "position_mm": [48.0, 0.0, 28.0],
        },
        {
            "id": "cooling_duct",
            "name": "Airflow Shroud Duct",
            "type": "duct",
            "material": "abs",
            "dimensions_mm": {"width_mm": 66.0, "height_mm": 36.0, "length_mm": 75.0, "wall_thickness_mm": 3.0, "shape": "rectangular"},
            "position_mm": [-10.0, 0.0, 22.0],
        },
        {
            "id": "pivot_bearing",
            "name": "608-2RS Sealed Ball Bearing",
            "type": "bearing",
            "material": "304_ss",
            "dimensions_mm": {"outer_diameter_mm": 22.0, "inner_diameter_mm": 8.0, "width_mm": 7.0},
            "position_mm": [48.0, 26.0, 28.0],
            "catalog_sku": "bearing_608_2rs",
        },
        {
            "id": "bolt_m4_1",
            "name": "M4x16 Socket Head Cap Screw",
            "type": "fastener",
            "material": "304_ss",
            "dimensions_mm": {"thread_diameter_mm": 4.0, "length_mm": 16.0},
            "position_mm": [-45.0, -28.0, 4.0],
            "catalog_sku": "shcs_m4",
        },
        {
            "id": "bolt_m4_2",
            "name": "M4x16 Socket Head Cap Screw",
            "type": "fastener",
            "material": "304_ss",
            "dimensions_mm": {"thread_diameter_mm": 4.0, "length_mm": 16.0},
            "position_mm": [-45.0, 28.0, 4.0],
            "catalog_sku": "shcs_m4",
        },
    ]

    asm_init = _action_create_or_edit_assembly({
        "assembly_name": "exocore_cooling_bracket_v1",
        "components": base_components,
    })

    # 2. Parametric edits: mate heatsink flush on +Z of base_plate, move duct clear, resize bracket, add+remove probe
    asm = _action_create_or_edit_assembly({
        "assembly": asm_init,
        "edits": [
            {"op": "mate_to_face", "component_id": "main_heatsink", "target_id": "base_plate", "face": "+z", "offset_mm": 0.0},
            {"op": "mate_to_face", "component_id": "support_bracket", "target_id": "base_plate", "face": "+z", "offset_mm": 0.0},
            {"op": "move", "component_id": "cooling_duct", "position_mm": [-10.0, 0.0, 56.0]},
            {"op": "resize", "component_id": "support_bracket", "dimensions_mm": {"thickness_mm": 5.5}},
            {
                "op": "add",
                "component": {
                    "id": "temp_spacer",
                    "type": "enclosure",
                    "material": "petg",
                    "dimensions_mm": {"length_mm": 30.0, "width_mm": 30.0, "height_mm": 20.0, "wall_thickness_mm": 2.5},
                    "position_mm": [100.0, 0.0, 0.0],
                },
            },
            {"op": "remove", "component_id": "temp_spacer"},
        ],
    })

    # Verify Euler-Poincare watertightness on EVERY primitive family
    stats_by_id = {c["id"]: c["geometry_metrics"]["mesh_stats"] for c in asm["components"]}
    euler_genus0_ok = all(
        stats_by_id[k]["watertight"] and stats_by_id[k]["euler_characteristic"] == 2 and stats_by_id[k]["boundary_edges"] == 0
        for k in ("base_plate", "main_heatsink", "support_bracket", "bolt_m4_1", "bolt_m4_2")
    )
    euler_genus1_ok = all(
        stats_by_id[k]["watertight"] and stats_by_id[k]["euler_characteristic"] == 0 and stats_by_id[k]["boundary_edges"] == 0
        for k in ("cooling_duct", "pivot_bearing")
    )
    history_preserved = asm["revision"] == 7 and len(asm["feature_history"]) == 7

    # Also spot-check remaining primitives (box, cylinder, tube, shaft, flange, enclosure, gear, extrusion_2020)
    extra_prims = _action_create_or_edit_assembly({
        "assembly_name": "primitive_manifold_check",
        "components": [
            {"id": "p_box", "type": "box", "position_mm": [0.0, 0.0, 0.0]},
            {"id": "p_cyl", "type": "cylinder", "position_mm": [80.0, 0.0, 0.0]},
            {"id": "p_tube", "type": "tube", "position_mm": [160.0, 0.0, 0.0]},
            {"id": "p_flange", "type": "flange", "position_mm": [240.0, 0.0, 0.0]},
            {"id": "p_encl", "type": "enclosure", "position_mm": [360.0, 0.0, 0.0]},
            {"id": "p_gear", "type": "gear", "position_mm": [480.0, 0.0, 0.0]},
            {"id": "p_2020", "type": "extrusion_2020", "position_mm": [560.0, 0.0, 0.0]},
        ],
    })
    all_14_primitives_watertight = asm["assembly_metrics"]["all_watertight"] and extra_prims["assembly_metrics"]["all_watertight"]

    # 3. Component-level & Full-Assembly FEA stress analysis
    fea_comp_low = _action_run_fea_stress_analysis({
        "assembly": asm,
        "scope": "component",
        "component_id": "support_bracket",
        "load_cases": {"component_id": "support_bracket", "force_n": [0.0, 0.0, -80.0], "support_type": "cantilever"},
        "target_fos": 2.0,
    })
    fea_comp_high = _action_run_fea_stress_analysis({
        "assembly": asm,
        "scope": "component",
        "component_id": "support_bracket",
        "load_cases": {"component_id": "support_bracket", "force_n": [0.0, 0.0, -2500.0], "support_type": "cantilever"},
        "target_fos": 2.0,
    })
    fea_asm = _action_run_fea_stress_analysis({
        "assembly": asm,
        "scope": "assembly",
        "load_cases": [
            {"component_id": "support_bracket", "force_n": [25.0, 0.0, -120.0], "torque_nm": 1.5, "support_type": "cantilever"},
        ],
        "target_fos": 2.0,
    })

    fea_ok = (
        fea_comp_low["summary"]["overall_passed"] is True
        and fea_comp_high["summary"]["overall_passed"] is False
        and fea_comp_high["summary"]["min_factor_of_safety"] < fea_comp_low["summary"]["min_factor_of_safety"]
        and fea_asm["assembly_stiffness_fem"]["equilibrium_residual_n"] < 1e-6
        and fea_asm["bolted_joint_audit"]["present"] is True
        and all(0.0 <= v <= 1.0 for v in fea_asm["stress_heatmap"].values())
    )

    # 4. CFD & Thermal Analysis (low airflow vs high airflow monotonicity)
    cfd_low_v = _action_run_cfd_and_thermal_analysis({
        "assembly": asm,
        "scope": "assembly",
        "fluid": "air",
        "ambient_temp_c": 25.0,
        "flow_velocity_m_s": 1.0,
        "heat_loads_w": {"main_heatsink": 35.0},
    })
    cfd_high_v = _action_run_cfd_and_thermal_analysis({
        "assembly": asm,
        "scope": "assembly",
        "fluid": "air",
        "ambient_temp_c": 25.0,
        "flow_velocity_m_s": 8.0,
        "heat_loads_w": {"main_heatsink": 35.0},
    })
    cfd_ok = (
        cfd_high_v["conjugate_thermal"]["max_temperature_c"] < cfd_low_v["conjugate_thermal"]["max_temperature_c"]
        and cfd_high_v["internal_channel_flow"]["pressure_drop_total_pa"] > cfd_low_v["internal_channel_flow"]["pressure_drop_total_pa"]
        and cfd_high_v["external_aerodynamics"]["drag_force_n"] > cfd_low_v["external_aerodynamics"]["drag_force_n"]
        and cfd_high_v["internal_channel_flow"]["colebrook_residual"] < 1e-9
        and cfd_high_v["conjugate_thermal"]["network_residual_w"] < 1e-6
    )

    # 5. Material Swap What-If Analysis: 6061_t6_al -> 304_ss AND 6061_t6_al -> pla
    swap_loads = [{"component_id": "support_bracket", "force_n": [0.0, 0.0, -180.0], "support_type": "cantilever"}]
    swap_cfd = {"flow_velocity_m_s": 2.5, "heat_loads_w": {"main_heatsink": 35.0}}
    swap_ss = _action_swap_material_and_reanalyze({
        "assembly": asm,
        "swaps": {"base_plate": "304_ss", "main_heatsink": "304_ss", "support_bracket": "304_ss"},
        "load_cases": swap_loads,
        "cfd_case": swap_cfd,
        "quantity": 1,
    })
    swap_pla = _action_swap_material_and_reanalyze({
        "assembly": asm,
        "swaps": {"base_plate": "pla", "main_heatsink": "pla", "support_bracket": "pla"},
        "load_cases": swap_loads,
        "cfd_case": swap_cfd,
        "quantity": 1,
    })
    mass_al = swap_ss["mass_diff"]["before_g"]
    mass_ss = swap_ss["mass_diff"]["after_g"]
    mass_pla = swap_pla["mass_diff"]["after_g"]
    fos_al = swap_ss["fea_diff"]["before_min_fos"]
    fos_ss = swap_ss["fea_diff"]["after_min_fos"]
    fos_pla = swap_pla["fea_diff"]["after_min_fos"]
    t_al = swap_ss["cfd_thermal_diff"]["before_max_temp_c"]
    t_ss = swap_ss["cfd_thermal_diff"]["after_max_temp_c"]
    t_pla = swap_pla["cfd_thermal_diff"]["after_max_temp_c"]
    usd_al = swap_ss["bom_cost_diff"]["before_total_usd"]
    usd_ss = swap_ss["bom_cost_diff"]["after_total_usd"]
    usd_pla = swap_pla["bom_cost_diff"]["after_total_usd"]

    swap_monotonic_ok = (
        mass_pla < mass_al < mass_ss
        and fos_pla < fos_ss < fos_al
        and t_al < t_ss < t_pla
        and usd_pla < usd_al < usd_ss
    )

    # 6. BOM & Sourcing (Full Assembly Qty 1 & Qty 100 + Single Isolated Component)
    bom_1 = _action_generate_bom_and_sourcing({"assembly": asm, "quantity": 1})
    bom_100 = _action_generate_bom_and_sourcing({"assembly": asm, "quantity": 100})
    bom_single = _action_generate_bom_and_sourcing({"assembly": asm, "quantity": 1, "component_id": "main_heatsink"})
    bom_ok = (
        bom_1["pricing_mode"] == "offline_reference_catalog"
        and bom_100["summary"]["cost_per_assembly_usd"] < bom_1["summary"]["cost_per_assembly_usd"]
        and bom_single["summary"]["line_count"] == 1
        and "https://" in bom_1["bom_csv"]
        and "|" in bom_1["bom_markdown"]
        and all(item["primary_supplier"]["buy_url"].startswith("https://") for item in bom_1["line_items"])
    )

    # 7. Multi-Format CAD Export + Interactive Offline Zero-CDN HTML5 3D Viewer
    exported = _action_export_cad_and_interactive_viewer({
        "assembly": asm,
        "formats": ["stl", "obj", "step_ap214", "gltf", "openscad", "dxf", "html_viewer"],
        "fea_result": fea_asm,
        "cfd_result": cfd_low_v,
        "bom_result": bom_1,
    })
    ex = exported["exports"]
    gltf_parsed = json.loads(ex["gltf"])
    gltf_uri = gltf_parsed["buffers"][0]["uri"]
    gltf_bin = base64.b64decode(gltf_uri.split(",", 1)[1])
    html_str = ex["html_viewer"]
    no_external_cdn = (
        re.search(r"<script[^>]+src\s*=", html_str, re.IGNORECASE) is None
        and re.search(r"<link[^>]+href\s*=", html_str, re.IGNORECASE) is None
        and "@import" not in html_str
    )
    viewer_features_ok = (
        'id="explode-slider"' in html_str
        and 'id="section-slider"' in html_str
        and "FEA Stress Heatmap" in html_str
        and "CFD / Thermal Heatmap" in html_str
        and "Priced BOM" in html_str
        and "X-Ray Wireframe" in html_str
    )
    exports_ok = (
        ex["stl"].startswith("solid ") and "endsolid " in ex["stl"] and "facet normal" in ex["stl"]
        and "g main_heatsink" in ex["obj"]
        and ex["step_ap214"].startswith("ISO-10303-21;") and "AUTOMOTIVE_DESIGN" in ex["step_ap214"]
        and gltf_parsed["asset"]["version"] == "2.0" and len(gltf_bin) == gltf_parsed["buffers"][0]["byteLength"]
        and "explode = 0.0;" in ex["openscad"]
        and "EOF" in ex["dxf"]
        and no_external_cdn
        and viewer_features_ok
    )

    checks = {
        "material_library_18_complete": len(MATERIAL_LIBRARY) == 18,
        "euler_poincare_genus0_watertight": euler_genus0_ok,
        "euler_poincare_genus1_watertight": euler_genus1_ok,
        "all_14_primitives_watertight": all_14_primitives_watertight,
        "feature_history_preserved": history_preserved,
        "fea_component_and_assembly_verified": fea_ok,
        "cfd_thermal_physics_monotonic": cfd_ok,
        "material_swap_4way_monotonic": swap_monotonic_ok,
        "bom_sourcing_and_volume_breaks": bom_ok,
        "cad_exports_and_zero_cdn_html5_viewer": exports_ok,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "metrics": {
            "materials_count": len(MATERIAL_LIBRARY),
            "catalog_skus_count": len(SUPPLIER_CATALOG),
            "assembly_mass_g": asm["assembly_metrics"]["total_mass_g"],
            "fea_assembly_min_fos": fea_asm["summary"]["min_factor_of_safety"],
            "cfd_temp_1ms_c": cfd_low_v["conjugate_thermal"]["max_temperature_c"],
            "cfd_temp_8ms_c": cfd_high_v["conjugate_thermal"]["max_temperature_c"],
            "swap_mass_pla_al_ss_g": [mass_pla, mass_al, mass_ss],
            "swap_fos_pla_al_ss": [fos_pla, fos_al, fos_ss],
            "swap_temp_al_ss_pla_c": [t_al, t_ss, t_pla],
            "swap_cost_pla_al_ss_usd": [usd_pla, usd_al, usd_ss],
            "bom_qty1_vs_qty100_unit_usd": [
                bom_1["summary"]["cost_per_assembly_usd"],
                bom_100["summary"]["cost_per_assembly_usd"],
            ],
            "export_byte_sizes": exported["byte_sizes"],
        },
    }


# ---------------------------------------------------------------------------
# 12. OpenAI Tool Schema & Unified Fail-Closed Dispatch
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "cad_3d_builds_studio",
        "description": (
            "ExoCore 3D Studio: clean-room parametric CAD assembly editor with feature history, "
            "watertight meshes, component/assembly FEA stress & buckling, CFD airflow & conjugate "
            "thermal solver, what-if material swaps, itemized priced BOM with distributor buy links, "
            "and STEP/STL/OBJ/glTF/OpenSCAD/DXF + offline interactive HTML5 3D viewer export."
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
                        "assembly_name": {"type": "string"},
                        "assembly": {"type": "object"},
                        "components": {"type": "array", "items": {"type": "object"}},
                        "edits": {"type": "array", "items": {"type": "object"}},
                        "swaps": {"type": "object"},
                        "scope": {"type": "string", "enum": ["assembly", "component"]},
                        "component_id": {"type": "string"},
                        "load_cases": {},
                        "cfd_case": {"type": "object"},
                        "fluid": {"type": "string", "enum": ["air", "water"]},
                        "ambient_temp_c": {"type": "number"},
                        "flow_velocity_m_s": {"type": "number"},
                        "flow_axis": {"type": "string", "enum": ["+x", "-x", "+y", "-y", "+z", "-z"]},
                        "heat_loads_w": {"type": "object"},
                        "target_fos": {"type": "number"},
                        "quantity": {"type": "integer"},
                        "formats": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["stl", "obj", "step_ap214", "gltf", "openscad", "dxf", "html_viewer"],
                            },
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
    if action == "create_or_edit_assembly":
        return _action_create_or_edit_assembly(params)
    if action == "swap_material_and_reanalyze":
        return _action_swap_material_and_reanalyze(params)
    if action == "run_fea_stress_analysis":
        return _action_run_fea_stress_analysis(params)
    if action == "run_cfd_and_thermal_analysis":
        return _action_run_cfd_and_thermal_analysis(params)
    if action == "generate_bom_and_sourcing":
        return _action_generate_bom_and_sourcing(params)
    if action == "export_cad_and_interactive_viewer":
        return _action_export_cad_and_interactive_viewer(params)
    raise ValueError(f"Unhandled action {action!r}")


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed dispatch matching ExoCore engine contract."""
    try:
        if isinstance(payload, dict) and extra_payload is None:
            action = payload.get("action", "self_cert")
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = "self_cert" if payload is None else payload
            params = {} if extra_payload is None else extra_payload

        if not isinstance(action, str) or not isinstance(params, dict):
            raise ValueError("Expected an action string and JSON object params")

        result = _execute(action, params)
        # Enforce strict RFC-8259 finite JSON serialization before returning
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
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError, RecursionError, np.linalg.LinAlgError) as error:
        return {"ok": False, "error": str(error)}
