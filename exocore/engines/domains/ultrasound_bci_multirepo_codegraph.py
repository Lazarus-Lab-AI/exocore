"""ExoCore Transcranial Ultrasound BCI Phased-Array Simulator & Local Multi-Repo CodeGraph Engine.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

Pure Python 3.13+ stdlib + NumPy clean-room deterministic engineering engine (Pack 16)
implementing four unified actions:
  1. ``simulate_transcranial_ultrasound_bci``: 3D transcranial functional ultrasound (fUS)
     BCI headset and phased-array beamforming simulator over an anatomical multilayer
     acoustic stack (coupling gel, scalp, outer compact skull table, trabecular diploe,
     inner compact skull table, cerebrospinal fluid, and brain parenchyma) with exact
     normal/oblique Rayleigh interface transmission, frequency power-law attenuation,
     skull thickness phase aberration vs time-reversal phase correction, vectorized
     Rayleigh-Sommerfeld coherent field synthesis, -6 dB FWHM spot sizing, sidelobe
     measurement, and FDA acoustic/thermal safety audit (MI, I_SPTA, Pennes bioheat dT).
  2. ``render_ultrasound_bci_studio_html``: 100% offline, zero-CDN, XSS-escaped HTML5
     Canvas interactive studio displaying the 2D acoustic pressure field heatmap with
     uncompensated vs time-reversal comparison toggles, interactive colormaps, anatomical
     skull stack schematic, axial/lateral beam profiles, and FDA safety gauges.
  3. ``sync_multirepo_local_codegraph``: 100% local zero-cloud multi-repo shared
     CodeGraph powered by stdlib SQLite WAL mode, Python AST analysis, and multi-language
     regex extraction with SHA-256 incremental delta sync, strict workspace-root path
     confinement, cross-repo call chains, blast-radius analysis, and coding-agent token
     savings accounting.
  4. ``self_cert``: non-vacuous deterministic physics, FDA safety, zero-CDN/XSS HTML,
     SQLite WAL incremental delta sync, blast-radius, and fail-closed adversarial
     certification suite.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Engine Metadata, Action Registry & Hard Safety Bounds
# ---------------------------------------------------------------------------

ENGINE_ID = "ultrasound_bci_multirepo_codegraph"
ENGINE_VERSION = "1.0.0"
PACK_ID = "pack_16_wave_109"
REQUIRES_SCIPY = False

_ACTIONS: tuple[str, ...] = (
    "simulate_transcranial_ultrasound_bci",
    "render_ultrasound_bci_studio_html",
    "sync_multirepo_local_codegraph",
    "self_cert",
)

_ARRAY_TYPES: frozenset[str] = frozenset({
    "planar_2d",
    "linear_1d",
    "hemispherical_cap",
})

_APODIZATION_MODES: frozenset[str] = frozenset({
    "uniform",
    "hann",
    "hamming",
})

_COLORMAPS: frozenset[str] = frozenset({
    "inferno",
    "viridis",
    "cyan_amber",
    "grayscale",
})

_VIEW_MODES: frozenset[str] = frozenset({
    "phase_corrected",
    "uncompensated",
    "split_compare",
    "gain_delta_db",
})

_MAX_JSON_DEPTH = 24
_MAX_LIST_ITEMS = 2048
_MAX_DICT_KEYS = 512
_MAX_STRING_LEN = 262_144

# Acoustic simulation DoS caps
_MAX_ELEMENTS_AXIS = 16
_MAX_ELEMENTS_TOTAL = 256
_MAX_GRID_Z = 64
_MAX_GRID_X = 64
_MIN_GRID_DIM = 12

# CodeGraph DoS caps
_MAX_REPOS = 16
_MAX_FILES_PER_REPO = 200
_MAX_TOTAL_FILES = 500
_MAX_FILE_BYTES = 131_072
_MAX_BLAST_DEPTH = 12

# FDA Diagnostic Ultrasound & Thermal Ceilings
_FDA_MI_LIMIT = 1.9
_FDA_ISPTA_MW_CM2_LIMIT = 720.0
_BRAIN_DELTA_T_LIMIT_C = 1.5
_SKULL_DELTA_T_LIMIT_C = 2.0

# Blood thermal properties for Pennes Bioheat Equation (IT'IS Foundation)
_BLOOD_DENSITY_KG_M3 = 1050.0
_BLOOD_CP_J_KG_K = 3617.0

# Conversion factor: 1 Np = 8.685889638065035 dB
_NP_TO_DB = 20.0 / math.log(10.0)

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SYMBOL_QUERY_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,160}$")

_SUPPORTED_CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".java": "java",
}

_SKIP_DIR_NAMES: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
})

_FORBIDDEN_WORKSPACE_ROOTS: frozenset[str] = frozenset({
    "/",
    "/etc",
    "/private/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library",
    "/proc",
    "/sys",
    "/dev",
    "/root",
})

# ---------------------------------------------------------------------------
# Anatomical Multilayer Acoustic & Bioheat Stack (Published Literature Values)
# References: Duck (1990), Fry & Barger (1978), Pinton et al. (2012), IT'IS DB
# ---------------------------------------------------------------------------

_DEFAULT_ANATOMICAL_STACK: tuple[dict[str, Any], ...] = (
    {
        "layer_id": "coupling_gel",
        "label": "Acoustic Coupling Gel",
        "thickness_mm": 2.0,
        "density_kg_m3": 1000.0,
        "sound_speed_m_s": 1500.0,
        "alpha0_np_m_mhz_y": 0.025,
        "power_law_y": 2.0,
        "specific_heat_j_kg_k": 4180.0,
        "thermal_conductivity_w_mk": 0.60,
        "perfusion_rate_1_s": 0.0,
        "absorption_fraction": 1.0,
        "is_skull": False,
        "color_hex": "#38bdf8",
    },
    {
        "layer_id": "scalp",
        "label": "Scalp Soft Tissue",
        "thickness_mm": 5.0,
        "density_kg_m3": 1090.0,
        "sound_speed_m_s": 1610.0,
        "alpha0_np_m_mhz_y": 18.4,
        "power_law_y": 1.10,
        "specific_heat_j_kg_k": 3391.0,
        "thermal_conductivity_w_mk": 0.37,
        "perfusion_rate_1_s": 0.0018,
        "absorption_fraction": 0.90,
        "is_skull": False,
        "color_hex": "#f59e0b",
    },
    {
        "layer_id": "outer_skull_table",
        "label": "Outer Compact Skull Table",
        "thickness_mm": 1.8,
        "density_kg_m3": 1908.0,
        "sound_speed_m_s": 2850.0,
        "alpha0_np_m_mhz_y": 155.4,
        "power_law_y": 1.25,
        "specific_heat_j_kg_k": 1313.0,
        "thermal_conductivity_w_mk": 0.32,
        "perfusion_rate_1_s": 0.0002,
        "absorption_fraction": 0.72,
        "is_skull": True,
        "color_hex": "#e2e8f0",
    },
    {
        "layer_id": "trabecular_diploe",
        "label": "Trabecular Diploe Bone",
        "thickness_mm": 3.4,
        "density_kg_m3": 1480.0,
        "sound_speed_m_s": 2250.0,
        "alpha0_np_m_mhz_y": 241.8,
        "power_law_y": 1.35,
        "specific_heat_j_kg_k": 2274.0,
        "thermal_conductivity_w_mk": 0.31,
        "perfusion_rate_1_s": 0.0005,
        "absorption_fraction": 0.65,
        "is_skull": True,
        "color_hex": "#94a3b8",
    },
    {
        "layer_id": "inner_skull_table",
        "label": "Inner Compact Skull Table",
        "thickness_mm": 1.6,
        "density_kg_m3": 1908.0,
        "sound_speed_m_s": 2850.0,
        "alpha0_np_m_mhz_y": 155.4,
        "power_law_y": 1.25,
        "specific_heat_j_kg_k": 1313.0,
        "thermal_conductivity_w_mk": 0.32,
        "perfusion_rate_1_s": 0.0002,
        "absorption_fraction": 0.72,
        "is_skull": True,
        "color_hex": "#cbd5e1",
    },
    {
        "layer_id": "csf",
        "label": "Cerebrospinal Fluid (CSF)",
        "thickness_mm": 2.5,
        "density_kg_m3": 1007.0,
        "sound_speed_m_s": 1505.0,
        "alpha0_np_m_mhz_y": 0.23,
        "power_law_y": 1.80,
        "specific_heat_j_kg_k": 4096.0,
        "thermal_conductivity_w_mk": 0.57,
        "perfusion_rate_1_s": 0.0,
        "absorption_fraction": 1.00,
        "is_skull": False,
        "color_hex": "#0ea5e9",
    },
    {
        "layer_id": "brain_parenchyma",
        "label": "Brain Parenchyma",
        "thickness_mm": 63.7,
        "density_kg_m3": 1046.0,
        "sound_speed_m_s": 1550.0,
        "alpha0_np_m_mhz_y": 6.91,
        "power_law_y": 1.15,
        "specific_heat_j_kg_k": 3630.0,
        "thermal_conductivity_w_mk": 0.51,
        "perfusion_rate_1_s": 0.0095,
        "absorption_fraction": 0.90,
        "is_skull": False,
        "color_hex": "#ec4899",
    },
)

# ---------------------------------------------------------------------------
# Strict Fail-Closed Input Validation & Canonical JSON Helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, depth: int = 0) -> None:
    if depth > _MAX_JSON_DEPTH:
        raise ValueError("Input JSON nesting depth exceeds safety limit")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > _MAX_STRING_LEN:
            raise ValueError(f"String length exceeds maximum safety limit ({_MAX_STRING_LEN})")
        if "\x00" in value:
            raise ValueError("NUL byte in string input is rejected fail-closed")
        return
    if isinstance(value, int):
        if abs(value) > 10**18:
            raise ValueError("Integer magnitude exceeds finite safety limit")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite floating-point value (NaN or Inf) rejected fail-closed")
        return
    if isinstance(value, list):
        if len(value) > _MAX_LIST_ITEMS:
            raise ValueError(f"List length exceeds maximum safety limit ({_MAX_LIST_ITEMS})")
        for item in value:
            _validate_finite_json(item, depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > _MAX_DICT_KEYS:
            raise ValueError(f"JSON object key count exceeds safety limit ({_MAX_DICT_KEYS})")
        for k, v in value.items():
            if not isinstance(k, str) or not k or len(k) > 256 or "\x00" in k:
                raise ValueError("JSON object keys must be non-empty NUL-free strings <= 256 chars")
            _validate_finite_json(v, depth + 1)
        return
    raise ValueError(f"Unsupported non-JSON value type: {type(value).__name__}")


def _sanitize_output(value: Any) -> Any:
    """Convert NumPy scalars/arrays to native JSON types and verify strict finiteness."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if abs(iv) > 10**18:
            raise OverflowError("Output integer exceeds finite RFC-8259 range")
        return iv
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError("Non-finite floating-point value detected in engine output")
        return 0.0 if fv == 0.0 else fv
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        return [_sanitize_output(x) for x in value.tolist()]
    if isinstance(value, list):
        return [_sanitize_output(x) for x in value]
    if isinstance(value, tuple):
        return [_sanitize_output(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_output(v) for k, v in value.items()}
    raise TypeError(f"Non-serializable output type: {type(value).__name__}")


def _req_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (booleans rejected)")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be strictly > 0")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return fv


def _req_int(
    value: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (booleans rejected)")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return value


def _req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _req_str(value: Any, name: str, *, max_len: int = 200, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL bytes")
    s = value.strip()
    if not allow_empty and not s:
        raise ValueError(f"{name} must be a non-empty string")
    if len(s) > max_len:
        raise ValueError(f"{name} exceeds maximum length {max_len}")
    return s


def _req_enum(value: Any, name: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}")
    return value


def _safe_json_for_script_tag(obj: Any) -> str:
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


# ---------------------------------------------------------------------------
# Action 1: 3D Transcranial Ultrasound BCI Phased-Array Beamforming Simulator
# ---------------------------------------------------------------------------


def _build_anatomical_stack(
    *,
    frequency_mhz: float,
    coupling_gel_mm: float,
    scalp_thickness_mm: float,
    skull_thickness_mm: float,
    csf_thickness_mm: float,
    max_depth_mm: float,
    incidence_angle_deg: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Construct the multilayer acoustic stack and compute exact boundary transmission & attenuation."""
    default_skull_total = 1.8 + 3.4 + 1.6  # 6.8 mm
    skull_scale = skull_thickness_mm / default_skull_total

    pre_brain_thickness = coupling_gel_mm + scalp_thickness_mm + skull_thickness_mm + csf_thickness_mm
    if pre_brain_thickness >= max_depth_mm - 5.0:
        raise ValueError(
            f"Combined pre-brain layers ({pre_brain_thickness:.2f} mm) leave insufficient depth "
            f"inside max_depth_mm ({max_depth_mm:.2f} mm)"
        )

    layers: list[dict[str, Any]] = []
    z_cursor_mm = 0.0
    theta_rad = math.radians(incidence_angle_deg)
    sin_theta_0 = math.sin(theta_rad)
    c0 = _DEFAULT_ANATOMICAL_STACK[0]["sound_speed_m_s"]
    snell_invariant = sin_theta_0 / c0
    total_internal_reflection = False

    for base in _DEFAULT_ANATOMICAL_STACK:
        lid = base["layer_id"]
        if lid == "coupling_gel":
            thick_mm = coupling_gel_mm
        elif lid == "scalp":
            thick_mm = scalp_thickness_mm
        elif lid == "outer_skull_table":
            thick_mm = 1.8 * skull_scale
        elif lid == "trabecular_diploe":
            thick_mm = 3.4 * skull_scale
        elif lid == "inner_skull_table":
            thick_mm = 1.6 * skull_scale
        elif lid == "csf":
            thick_mm = csf_thickness_mm
        else:
            thick_mm = max_depth_mm - z_cursor_mm

        rho = float(base["density_kg_m3"])
        c = float(base["sound_speed_m_s"])
        z_si = rho * c
        z_mrayl = z_si * 1e-6
        alpha_np_m = float(base["alpha0_np_m_mhz_y"]) * (frequency_mhz ** float(base["power_law_y"]))
        alpha_db_cm = alpha_np_m * _NP_TO_DB / 100.0

        sin_theta_l = snell_invariant * c
        if sin_theta_l >= 1.0:
            total_internal_reflection = True
            cos_theta_l = 0.0
            angle_deg_l = 90.0
        else:
            cos_theta_l = math.sqrt(max(0.0, 1.0 - sin_theta_l * sin_theta_l))
            angle_deg_l = math.degrees(math.asin(sin_theta_l))

        path_m = (thick_mm * 1e-3) / max(cos_theta_l, 0.05) if not total_internal_reflection else (thick_mm * 1e-3)
        attenuation_np = alpha_np_m * path_m
        attenuation_db = attenuation_np * _NP_TO_DB

        layers.append({
            "layer_id": lid,
            "label": base["label"],
            "is_skull": bool(base["is_skull"]),
            "color_hex": base["color_hex"],
            "z_start_mm": round(z_cursor_mm, 4),
            "z_end_mm": round(z_cursor_mm + thick_mm, 4),
            "thickness_mm": round(thick_mm, 4),
            "density_kg_m3": rho,
            "sound_speed_m_s": c,
            "impedance_mrayl": round(z_mrayl, 5),
            "alpha0_np_m_mhz_y": float(base["alpha0_np_m_mhz_y"]),
            "power_law_y": float(base["power_law_y"]),
            "alpha_np_m": round(alpha_np_m, 5),
            "alpha_db_cm": round(alpha_db_cm, 5),
            "refracted_angle_deg": round(angle_deg_l, 4),
            "cos_theta": round(cos_theta_l, 6),
            "one_way_attenuation_np": round(attenuation_np, 6),
            "one_way_attenuation_db": round(attenuation_db, 4),
            "specific_heat_j_kg_k": float(base["specific_heat_j_kg_k"]),
            "thermal_conductivity_w_mk": float(base["thermal_conductivity_w_mk"]),
            "perfusion_rate_1_s": float(base["perfusion_rate_1_s"]),
            "absorption_fraction": float(base["absorption_fraction"]),
        })
        z_cursor_mm += thick_mm

    # Exact normal/oblique interface intensity transmission T_ij across every adjacent boundary
    interfaces: list[dict[str, Any]] = []
    cumulative_intensity_transmission = 1.0
    skull_interface_transmission = 1.0

    for idx in range(len(layers) - 1):
        la = layers[idx]
        lb = layers[idx + 1]
        za = la["density_kg_m3"] * la["sound_speed_m_s"]
        zb = lb["density_kg_m3"] * lb["sound_speed_m_s"]
        ca = la["cos_theta"]
        cb = lb["cos_theta"]
        if ca <= 0.0 or cb <= 0.0 or total_internal_reflection:
            t_intensity = 0.0
            r_intensity = 1.0
        else:
            # Exact oblique acoustic boundary transmission:
            # Z_eff = Z / cos(theta) => T = 4 Z_a Z_b cos(a) cos(b) / (Z_b cos(a) + Z_a cos(b))^2
            denom = (zb * ca + za * cb) ** 2
            t_intensity = (4.0 * za * zb * ca * cb) / max(denom, 1e-18)
            t_intensity = min(1.0, max(0.0, t_intensity))
            r_intensity = 1.0 - t_intensity

        loss_db = -10.0 * math.log10(max(t_intensity, 1e-15))
        cumulative_intensity_transmission *= t_intensity
        if la["is_skull"] or lb["is_skull"]:
            skull_interface_transmission *= t_intensity

        interfaces.append({
            "boundary_name": f"{la['layer_id']} -> {lb['layer_id']}",
            "z_mm": la["z_end_mm"],
            "z_i_mrayl": la["impedance_mrayl"],
            "z_j_mrayl": lb["impedance_mrayl"],
            "intensity_transmission_coeff": round(t_intensity, 6),
            "intensity_reflection_coeff": round(r_intensity, 6),
            "amplitude_transmission_coeff": round(math.sqrt(t_intensity), 6),
            "interface_loss_db": round(loss_db, 4),
            "critical_angle_exceeded": bool(ca <= 0.0 or cb <= 0.0),
        })

    # Skull-only and pre-brain transmission metrics
    skull_layers = [ly for ly in layers if ly["is_skull"]]
    skull_atten_np = sum(ly["one_way_attenuation_np"] for ly in skull_layers)
    skull_atten_db = sum(ly["one_way_attenuation_db"] for ly in skull_layers)
    skull_iface_loss_db = -10.0 * math.log10(max(skull_interface_transmission, 1e-15))
    skull_one_way_insertion_loss_db = skull_atten_db + skull_iface_loss_db
    skull_two_way_insertion_loss_db = 2.0 * skull_one_way_insertion_loss_db

    pre_brain_atten_db = sum(
        ly["one_way_attenuation_db"] for ly in layers if ly["layer_id"] != "brain_parenchyma"
    )
    all_iface_loss_db = -10.0 * math.log10(max(cumulative_intensity_transmission, 1e-15))
    pre_brain_one_way_loss_db = pre_brain_atten_db + all_iface_loss_db
    pre_brain_two_way_loss_db = 2.0 * pre_brain_one_way_loss_db

    # Effective skull harmonic sound speed and effective attenuation for aberration calculations
    skull_thick_m = sum(ly["thickness_mm"] for ly in skull_layers) * 1e-3
    skull_transit_s = sum((ly["thickness_mm"] * 1e-3) / ly["sound_speed_m_s"] for ly in skull_layers)
    c_skull_eff = skull_thick_m / max(skull_transit_s, 1e-12)
    alpha_skull_eff_np_m = skull_atten_np / max(skull_thick_m, 1e-12)

    stack_summary = {
        "total_pre_brain_thickness_mm": round(pre_brain_thickness, 4),
        "skull_total_thickness_mm": round(skull_thickness_mm, 4),
        "effective_skull_sound_speed_m_s": round(c_skull_eff, 3),
        "effective_skull_alpha_np_m": round(alpha_skull_eff_np_m, 4),
        "total_internal_reflection": total_internal_reflection,
        "cumulative_interface_intensity_transmission": round(cumulative_intensity_transmission, 6),
        "cumulative_interface_loss_db": round(all_iface_loss_db, 4),
        "skull_one_way_attenuation_db": round(skull_atten_db, 4),
        "skull_one_way_interface_loss_db": round(skull_iface_loss_db, 4),
        "skull_one_way_insertion_loss_db": round(skull_one_way_insertion_loss_db, 4),
        "skull_two_way_insertion_loss_db": round(skull_two_way_insertion_loss_db, 4),
        "pre_brain_one_way_insertion_loss_db": round(pre_brain_one_way_loss_db, 4),
        "pre_brain_two_way_insertion_loss_db": round(pre_brain_two_way_loss_db, 4),
    }
    return layers, interfaces, stack_summary


def _generate_array_elements(
    *,
    array_type: str,
    n_elements_x: int,
    n_elements_y: int,
    pitch_mm: float,
    apodization: str,
    head_radius_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build 3D phased-array element coordinates (m) and normalized apodization weights."""
    ny = 1 if array_type == "linear_1d" else n_elements_y
    nx = n_elements_x
    total_n = nx * ny
    if total_n > _MAX_ELEMENTS_TOTAL:
        raise ValueError(
            f"Total phased-array elements ({total_n}) exceeds safety limit ({_MAX_ELEMENTS_TOTAL})"
        )

    xs_mm = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * pitch_mm
    ys_mm = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * pitch_mm
    xx_mm, yy_mm = np.meshgrid(xs_mm, ys_mm, indexing="xy")
    ex_mm = xx_mm.ravel()
    ey_mm = yy_mm.ravel()

    if array_type == "hemispherical_cap":
        r2 = ex_mm * ex_mm + ey_mm * ey_mm
        max_r = float(np.max(np.sqrt(r2))) if total_n > 0 else 0.0
        eff_head_r = max(head_radius_mm, max_r * 1.15 + 1.0)
        ez_mm = eff_head_r - np.sqrt(np.maximum(eff_head_r * eff_head_r - r2, 1.0))
    else:
        ez_mm = np.zeros_like(ex_mm)

    if apodization == "uniform":
        wx = np.ones(nx, dtype=np.float64)
        wy = np.ones(ny, dtype=np.float64)
    elif apodization == "hann":
        wx = 0.5 - 0.5 * np.cos(2.0 * math.pi * (np.arange(nx) + 0.5) / nx) if nx > 1 else np.ones(1)
        wy = 0.5 - 0.5 * np.cos(2.0 * math.pi * (np.arange(ny) + 0.5) / ny) if ny > 1 else np.ones(1)
    else:  # hamming
        wx = 0.54 - 0.46 * np.cos(2.0 * math.pi * (np.arange(nx) + 0.5) / nx) if nx > 1 else np.ones(1)
        wy = 0.54 - 0.46 * np.cos(2.0 * math.pi * (np.arange(ny) + 0.5) / ny) if ny > 1 else np.ones(1)

    w2d = np.outer(wy, wx).ravel()
    # Preserve mean element weight = 1.0 so source surface pressure calibration remains physical
    w2d = w2d / max(float(np.mean(w2d)), 1e-12)

    aperture_x_mm = max(pitch_mm, (nx - 1) * pitch_mm + 0.85 * pitch_mm)
    aperture_y_mm = max(pitch_mm, (ny - 1) * pitch_mm + 0.85 * pitch_mm)
    elem_width_m = 0.85 * pitch_mm * 1e-3
    elem_area_m2 = elem_width_m * elem_width_m
    total_active_area_cm2 = (total_n * elem_area_m2) * 1e4

    meta = {
        "array_type": array_type,
        "n_elements_x": nx,
        "n_elements_y": ny,
        "n_elements_total": total_n,
        "pitch_mm": round(pitch_mm, 4),
        "element_width_mm": round(elem_width_m * 1e3, 4),
        "aperture_x_mm": round(aperture_x_mm, 4),
        "aperture_y_mm": round(aperture_y_mm, 4),
        "total_active_area_cm2": round(total_active_area_cm2, 5),
        "apodization": apodization,
        "element_area_m2": elem_area_m2,
    }
    return ex_mm * 1e-3, ey_mm * 1e-3, ez_mm * 1e-3, w2d, meta


def _compute_fwhm_1d(coords_mm: np.ndarray, profile: np.ndarray, peak_idx: int) -> tuple[float, bool]:
    """Compute exact -6 dB (0.5x amplitude) FWHM with sub-grid linear interpolation."""
    n = int(profile.shape[0])
    if n < 2:
        return 0.0, True
    peak_val = float(profile[peak_idx])
    if peak_val <= 1e-18:
        return 0.0, True
    half = 0.5 * peak_val

    clipped = False
    # Left crossing
    left_coord = float(coords_mm[0])
    found_left = False
    for i in range(peak_idx, 0, -1):
        if profile[i - 1] <= half <= profile[i]:
            dv = float(profile[i] - profile[i - 1])
            frac = (half - float(profile[i - 1])) / max(dv, 1e-18)
            left_coord = float(coords_mm[i - 1]) + frac * float(coords_mm[i] - coords_mm[i - 1])
            found_left = True
            break
    if not found_left:
        clipped = True

    # Right crossing
    right_coord = float(coords_mm[-1])
    found_right = False
    for i in range(peak_idx, n - 1):
        if profile[i + 1] <= half <= profile[i]:
            dv = float(profile[i] - profile[i + 1])
            frac = (float(profile[i]) - half) / max(dv, 1e-18)
            right_coord = float(coords_mm[i]) + frac * float(coords_mm[i + 1] - coords_mm[i])
            found_right = True
            break
    if not found_right:
        clipped = True

    return max(0.0, right_coord - left_coord), clipped


def _compute_sidelobe_ratio_db(lateral_profile: np.ndarray, peak_idx: int) -> float:
    """Measure peak sidelobe outside the first mainlobe nulls relative to mainlobe peak (dB)."""
    n = int(lateral_profile.shape[0])
    peak_val = float(lateral_profile[peak_idx])
    if n < 5 or peak_val <= 1e-18:
        return -60.0

    # Walk left from mainlobe peak until profile rises again (first null)
    left_null = peak_idx
    while left_null > 0 and lateral_profile[left_null - 1] <= lateral_profile[left_null]:
        left_null -= 1
    # Walk right from mainlobe peak until profile rises again (first null)
    right_null = peak_idx
    while right_null < n - 1 and lateral_profile[right_null + 1] <= lateral_profile[right_null]:
        right_null += 1

    candidates: list[float] = []
    if left_null > 0:
        candidates.append(float(np.max(lateral_profile[:left_null])))
    if right_null < n - 1:
        candidates.append(float(np.max(lateral_profile[right_null + 1:])))

    if not candidates:
        # No secondary local lobe inside field of view: compare against edge dropoff
        edge_max = max(float(lateral_profile[0]), float(lateral_profile[-1]))
        ratio = min(edge_max / peak_val, 0.999)
    else:
        ratio = min(max(candidates) / peak_val, 1.0)

    return round(20.0 * math.log10(max(ratio, 1e-6)), 3)


def _compute_pennes_delta_t(
    *,
    alpha_abs_np_m: float,
    ispta_w_m2: float,
    rho_kg_m3: float,
    cp_j_kg_k: float,
    k_t_w_mk: float,
    perfusion_1_s: float,
    beam_radius_m: float,
    duration_s: float,
) -> dict[str, float]:
    """Analytical transient + steady-state Pennes bioheat temperature rise."""
    q_vol_w_m3 = 2.0 * alpha_abs_np_m * ispta_w_m2
    perf_term = (_BLOOD_DENSITY_KG_M3 * _BLOOD_CP_J_KG_K * perfusion_1_s) / (rho_kg_m3 * cp_j_kg_k)
    cond_term = (4.0 * k_t_w_mk) / (rho_kg_m3 * cp_j_kg_k * max(beam_radius_m * beam_radius_m, 1e-8))
    inv_tau = max(perf_term + cond_term, 1e-6)
    tau_s = 1.0 / inv_tau
    dt_steady = (q_vol_w_m3 * tau_s) / (rho_kg_m3 * cp_j_kg_k)
    dt_transient = dt_steady * (1.0 - math.exp(-duration_s / tau_s))
    return {
        "q_vol_w_m3": round(q_vol_w_m3, 3),
        "thermal_time_constant_s": round(tau_s, 3),
        "steady_state_delta_t_c": round(dt_steady, 5),
        "delta_t_c": round(dt_transient, 5),
    }


def _action_simulate_transcranial_ultrasound_bci(params: dict[str, Any]) -> dict[str, Any]:
    frequency_mhz = _req_float(params.get("frequency_mhz", 1.0), "frequency_mhz", min_val=0.2, max_val=10.0)
    array_type = _req_enum(params.get("array_type", "planar_2d"), "array_type", _ARRAY_TYPES)
    apodization = _req_enum(params.get("apodization", "hamming"), "apodization", _APODIZATION_MODES)
    n_elements_x = _req_int(params.get("n_elements_x", 10), "n_elements_x", min_val=2, max_val=_MAX_ELEMENTS_AXIS)
    n_elements_y = _req_int(
        params.get("n_elements_y", 1 if array_type == "linear_1d" else 10),
        "n_elements_y",
        min_val=1,
        max_val=_MAX_ELEMENTS_AXIS,
    )
    pitch_mm = _req_float(params.get("pitch_mm", 2.8), "pitch_mm", min_val=0.3, max_val=10.0)
    head_radius_mm = _req_float(params.get("head_radius_mm", 85.0), "head_radius_mm", min_val=40.0, max_val=160.0)

    coupling_gel_mm = _req_float(params.get("coupling_gel_mm", 2.0), "coupling_gel_mm", min_val=0.5, max_val=15.0)
    scalp_thickness_mm = _req_float(
        params.get("scalp_thickness_mm", 5.0), "scalp_thickness_mm", min_val=1.0, max_val=15.0
    )
    skull_thickness_mm = _req_float(
        params.get("skull_thickness_mm", 6.8), "skull_thickness_mm", min_val=1.5, max_val=16.0
    )
    csf_thickness_mm = _req_float(params.get("csf_thickness_mm", 2.5), "csf_thickness_mm", min_val=0.5, max_val=12.0)
    skull_aberration_mm = _req_float(
        params.get("skull_aberration_mm", 1.4), "skull_aberration_mm", min_val=0.0, max_val=5.0
    )
    phase_correction_residual_rad = _req_float(
        params.get("phase_correction_residual_rad", 0.0),
        "phase_correction_residual_rad",
        min_val=0.0,
        max_val=1.0,
    )
    incidence_angle_deg = _req_float(
        params.get("incidence_angle_deg", 0.0), "incidence_angle_deg", min_val=0.0, max_val=30.0
    )

    max_depth_mm = _req_float(params.get("max_depth_mm", 80.0), "max_depth_mm", min_val=30.0, max_val=140.0)
    lateral_span_mm = _req_float(
        params.get("lateral_span_mm", 44.0), "lateral_span_mm", min_val=12.0, max_val=120.0
    )
    focus_x_mm = _req_float(
        params.get("focus_x_mm", 0.0),
        "focus_x_mm",
        min_val=-0.45 * lateral_span_mm,
        max_val=0.45 * lateral_span_mm,
    )
    focus_y_mm = _req_float(params.get("focus_y_mm", 0.0), "focus_y_mm", min_val=-40.0, max_val=40.0)
    min_brain_z = coupling_gel_mm + scalp_thickness_mm + skull_thickness_mm + csf_thickness_mm + 2.0
    default_focus_z = min(max(42.0, min_brain_z + 10.0), max_depth_mm - 8.0)
    focus_z_mm = _req_float(
        params.get("focus_z_mm", default_focus_z),
        "focus_z_mm",
        min_val=min_brain_z,
        max_val=max_depth_mm - 2.0,
    )

    source_surface_pressure_mpa = _req_float(
        params.get("source_surface_pressure_mpa", 0.25),
        "source_surface_pressure_mpa",
        min_val=0.01,
        max_val=25.0,
    )
    duty_cycle = _req_float(params.get("duty_cycle", 0.01), "duty_cycle", min_val=0.001, max_val=1.0)
    sonication_duration_s = _req_float(
        params.get("sonication_duration_s", 10.0), "sonication_duration_s", min_val=0.01, max_val=600.0
    )
    grid_z = _req_int(params.get("grid_z", 48), "grid_z", min_val=_MIN_GRID_DIM, max_val=_MAX_GRID_Z)
    grid_x = _req_int(params.get("grid_x", 48), "grid_x", min_val=_MIN_GRID_DIM, max_val=_MAX_GRID_X)

    # 1. Multilayer anatomical acoustic stack & exact interface transmission
    layers, interfaces, stack_summary = _build_anatomical_stack(
        frequency_mhz=frequency_mhz,
        coupling_gel_mm=coupling_gel_mm,
        scalp_thickness_mm=scalp_thickness_mm,
        skull_thickness_mm=skull_thickness_mm,
        csf_thickness_mm=csf_thickness_mm,
        max_depth_mm=max_depth_mm,
        incidence_angle_deg=incidence_angle_deg,
    )

    # 2. 3D phased-array geometry
    ex_m, ey_m, ez_m, weights, array_meta = _generate_array_elements(
        array_type=array_type,
        n_elements_x=n_elements_x,
        n_elements_y=n_elements_y,
        pitch_mm=pitch_mm,
        apodization=apodization,
        head_radius_mm=head_radius_mm,
    )
    n_elem = int(ex_m.shape[0])

    # Acoustic wave constants in brain parenchyma
    brain_layer = layers[-1]
    c_brain = brain_layer["sound_speed_m_s"]
    rho_brain = brain_layer["density_kg_m3"]
    freq_hz = frequency_mhz * 1e6
    wavelength_m = c_brain / freq_hz
    k_brain = (2.0 * math.pi) / wavelength_m

    # 3. Deterministic spatially heterogeneous skull thickness aberration per element
    c_skull_eff = stack_summary["effective_skull_sound_speed_m_s"]
    alpha_skull_eff = stack_summary["effective_skull_alpha_np_m"]
    ap_scale_m = max(array_meta["aperture_x_mm"], array_meta["aperture_y_mm"], 1.0) * 1e-3

    raw_pattern = (
        0.65 * np.sin((2.0 * math.pi * ex_m) / ap_scale_m + 0.45)
        + 0.35 * np.cos((2.7 * math.pi * ey_m) / ap_scale_m - 0.30)
        + 0.25 * np.cos((3.1 * math.pi * (ex_m - ey_m)) / ap_scale_m + 0.15)
    )
    raw_pattern = raw_pattern - float(np.mean(raw_pattern))
    rms_pat = float(np.sqrt(np.mean(raw_pattern * raw_pattern)))
    if rms_pat > 1e-12 and skull_aberration_mm > 0.0:
        delta_h_m = (raw_pattern / rms_pat) * (skull_aberration_mm * 1e-3)
    else:
        delta_h_m = np.zeros(n_elem, dtype=np.float64)

    # Phase distortion induced by skull thickness variation relative to brain background
    delta_tau_s = delta_h_m * ((1.0 / c_skull_eff) - (1.0 / c_brain))
    aberration_phase_rad = 2.0 * math.pi * freq_hz * delta_tau_s
    # Local skull amplitude perturbation from element-wise skull thickness variation
    local_skull_atten_factor = np.exp(-alpha_skull_eff * delta_h_m)

    # Geometric steering phase to target focus (r_focus)
    fx_m = focus_x_mm * 1e-3
    fy_m = focus_y_mm * 1e-3
    fz_m = focus_z_mm * 1e-3
    r_focus_m = np.sqrt((fx_m - ex_m) ** 2 + (fy_m - ey_m) ** 2 + (fz_m - ez_m) ** 2)
    phi_geometric = k_brain * r_focus_m

    # Deterministic small residual calibration error if requested
    if phase_correction_residual_rad > 0.0:
        res_pat = np.sin(np.arange(n_elem, dtype=np.float64) * 1.61803398875 + 0.5)
        res_rms = max(float(np.sqrt(np.mean(res_pat * res_pat))), 1e-12)
        residual_phase = (res_pat / res_rms) * phase_correction_residual_rad
    else:
        residual_phase = np.zeros(n_elem, dtype=np.float64)

    # Time-reversal conjugate phase correction cancels skull aberration
    phi_corrected = phi_geometric + aberration_phase_rad - residual_phase

    # 4. Build axial-lateral 2D evaluation slice (y = focus_y_mm)
    x_coords_mm = np.linspace(-0.5 * lateral_span_mm, 0.5 * lateral_span_mm, grid_x, dtype=np.float64)
    z_min_mm = max(2.0, coupling_gel_mm)
    z_coords_mm = np.linspace(z_min_mm, max_depth_mm, grid_z, dtype=np.float64)
    xx_mm, zz_mm = np.meshgrid(x_coords_mm, z_coords_mm, indexing="xy")

    px_m = xx_mm.ravel()[:, None] * 1e-3
    pz_m = zz_mm.ravel()[:, None] * 1e-3
    py_m = np.full_like(px_m, fy_m)

    # Cumulative axial attenuation integral & interface transmission as a function of depth z
    z_knots_mm = [0.0]
    cum_alpha_np = [0.0]
    cum_t_amp_at_layer = []
    running_np = 0.0
    running_t_int = 1.0
    for idx, ly in enumerate(layers):
        z_knots_mm.append(float(ly["z_end_mm"]))
        running_np += float(ly["alpha_np_m"]) * (float(ly["thickness_mm"]) * 1e-3)
        cum_alpha_np.append(running_np)
        cum_t_amp_at_layer.append(math.sqrt(max(running_t_int, 0.0)))
        if idx < len(interfaces):
            running_t_int *= float(interfaces[idx]["intensity_transmission_coeff"])

    z_knots_arr = np.array(z_knots_mm, dtype=np.float64)
    cum_alpha_arr = np.array(cum_alpha_np, dtype=np.float64)

    z_flat_mm = zz_mm.ravel()
    cum_alpha_z = np.interp(z_flat_mm, z_knots_arr, cum_alpha_arr)

    # Layer-wise cumulative amplitude transmission sqrt(T_stack(z)) at each depth
    t_amp_z = np.ones_like(z_flat_mm)
    for idx, ly in enumerate(layers):
        mask = (z_flat_mm >= ly["z_start_mm"]) & (z_flat_mm <= ly["z_end_mm"] + 1e-9)
        t_amp_z[mask] = cum_t_amp_at_layer[idx]

    # Skull aberration only applies once wave enters/exits skull
    skull_start_mm = next(ly["z_start_mm"] for ly in layers if ly["is_skull"])
    skull_end_mm = max(ly["z_end_mm"] for ly in layers if ly["is_skull"])
    skull_progress = np.clip(
        (z_flat_mm - skull_start_mm) / max(skull_end_mm - skull_start_mm, 1e-6),
        0.0,
        1.0,
    )[:, None]

    # Vectorized Rayleigh-Sommerfeld distance matrix: shape (n_pts, n_elem)
    dx = px_m - ex_m[None, :]
    dy = py_m - ey_m[None, :]
    dz = pz_m - ez_m[None, :]
    r_mat = np.sqrt(dx * dx + dy * dy + dz * dz)
    r_safe = np.maximum(r_mat, max(0.25 * wavelength_m, 1e-4))
    cos_dir = np.clip(dz / r_safe, 0.0, 1.0)
    sin_dir = np.sqrt(np.maximum(0.0, 1.0 - cos_dir * cos_dir))

    # Baffled sub-element directivity D(theta) = sinc(w_e * sin(theta) / lambda) * cos(theta)
    w_e_m = array_meta["element_width_mm"] * 1e-3
    directivity = np.sinc((w_e_m * sin_dir) / wavelength_m) * cos_dir

    # Path obliquity factor multiplies depth-integrated attenuation along each ray
    obliquity = np.clip(r_safe / np.maximum(dz, 1e-4), 1.0, 2.5)
    atten_mat = np.exp(-cum_alpha_z[:, None] * obliquity)
    local_atten_mat = np.exp(-skull_progress * (alpha_skull_eff * delta_h_m[None, :]))

    # Exact Rayleigh-Sommerfeld diffraction scaling: p_n = (S_e / (lambda * R_n)) * p_0 * ...
    prefactor = (array_meta["element_area_m2"] / wavelength_m) * source_surface_pressure_mpa
    amp_kernel = (
        prefactor
        * (weights[None, :] * directivity * t_amp_z[:, None] * atten_mat * local_atten_mat)
        / r_safe
    )

    # Complex acoustic pressure fields: uncompensated vs time-reversal phase-corrected
    propagated_phase = k_brain * r_mat + skull_progress * aberration_phase_rad[None, :]
    p_uncomp_complex = np.sum(
        amp_kernel * np.exp(1j * (propagated_phase - phi_geometric[None, :])),
        axis=1,
    )
    p_corr_complex = np.sum(
        amp_kernel * np.exp(1j * (propagated_phase - phi_corrected[None, :])),
        axis=1,
    )

    p_uncomp_map = np.abs(p_uncomp_complex).reshape(grid_z, grid_x)
    p_corr_map = np.abs(p_corr_complex).reshape(grid_z, grid_x)

    # Exact evaluation directly at the intended 3D focal point (not quantized to grid spacing)
    r_f = np.maximum(r_focus_m, max(0.25 * wavelength_m, 1e-4))
    dz_f = np.maximum(fz_m - ez_m, 1e-4)
    cos_f = np.clip(dz_f / r_f, 0.0, 1.0)
    sin_f = np.sqrt(np.maximum(0.0, 1.0 - cos_f * cos_f))
    dir_f = np.sinc((w_e_m * sin_f) / wavelength_m) * cos_f
    cum_alpha_focus = float(np.interp(focus_z_mm, z_knots_arr, cum_alpha_arr))
    t_amp_focus = cum_t_amp_at_layer[-1]
    obliq_f = np.clip(r_f / dz_f, 1.0, 2.5)
    amp_f = (
        prefactor
        * weights
        * dir_f
        * t_amp_focus
        * np.exp(-cum_alpha_focus * obliq_f)
        * local_skull_atten_factor
        / r_f
    )
    prop_f = k_brain * r_focus_m + aberration_phase_rad
    focal_pnp_uncomp_mpa = float(np.abs(np.sum(amp_f * np.exp(1j * (prop_f - phi_geometric)))))
    focal_pnp_corr_mpa = float(np.abs(np.sum(amp_f * np.exp(1j * (prop_f - phi_corrected)))))

    aberration_restoration_gain_db = 20.0 * math.log10(
        max(focal_pnp_corr_mpa, 1e-12) / max(focal_pnp_uncomp_mpa, 1e-12)
    )

    # 5. Extract intracranial peak, focal shift, -6 dB FWHM, and sidelobe ratio inside brain parenchyma
    brain_start_mm = float(brain_layer["z_start_mm"])
    brain_z_mask = z_coords_mm >= brain_start_mm
    if not np.any(brain_z_mask):
        brain_z_mask[-1] = True
    brain_z_indices = np.where(brain_z_mask)[0]

    def _summarize_field(field_2d: np.ndarray, exact_focal_pnp: float) -> dict[str, Any]:
        brain_sub = field_2d[brain_z_indices, :]
        flat_best = int(np.argmax(brain_sub))
        iz_rel, ix_best = divmod(flat_best, grid_x)
        iz_best = int(brain_z_indices[iz_rel])

        peak_val = float(field_2d[iz_best, ix_best])
        peak_x_mm = float(x_coords_mm[ix_best])
        peak_z_mm = float(z_coords_mm[iz_best])
        focal_shift_mm = math.hypot(peak_x_mm - focus_x_mm, peak_z_mm - focus_z_mm)

        lat_prof = field_2d[iz_best, :]
        ax_prof = field_2d[brain_z_indices, ix_best]
        ax_coords = z_coords_mm[brain_z_indices]

        fwhm_lat_mm, lat_clipped = _compute_fwhm_1d(x_coords_mm, lat_prof, ix_best)
        fwhm_ax_mm, ax_clipped = _compute_fwhm_1d(ax_coords, ax_prof, iz_rel)
        sidelobe_db = _compute_sidelobe_ratio_db(lat_prof, ix_best)

        # Intensities at intracranial peak
        p_pa = max(exact_focal_pnp, peak_val) * 1e6
        isppa_w_m2 = (p_pa * p_pa) / (2.0 * rho_brain * c_brain)
        isppa_w_cm2 = isppa_w_m2 * 1e-4
        ispta_mw_cm2 = isppa_w_cm2 * duty_cycle * 1000.0

        return {
            "focal_pnp_mpa": round(exact_focal_pnp, 6),
            "intracranial_peak_pnp_mpa": round(peak_val, 6),
            "peak_x_mm": round(peak_x_mm, 3),
            "peak_z_mm": round(peak_z_mm, 3),
            "focal_shift_mm": round(focal_shift_mm, 3),
            "fwhm_lateral_mm": round(fwhm_lat_mm, 3),
            "fwhm_axial_mm": round(fwhm_ax_mm, 3),
            "fwhm_lateral_clipped": lat_clipped,
            "fwhm_axial_clipped": ax_clipped,
            "sidelobe_to_mainlobe_db": sidelobe_db,
            "focal_isppa_w_cm2": round(isppa_w_cm2, 5),
            "focal_ispta_mw_cm2": round(ispta_mw_cm2, 4),
            "lateral_profile_mpa": [round(float(v), 6) for v in lat_prof],
            "axial_profile_mpa": [round(float(v), 6) for v in field_2d[:, ix_best]],
        }

    uncomp_metrics = _summarize_field(p_uncomp_map, focal_pnp_uncomp_mpa)
    corr_metrics = _summarize_field(p_corr_map, focal_pnp_corr_mpa)

    # 6. FDA Acoustic & Pennes Bioheat Thermal Safety Audit (evaluated on phase-corrected worst-case peak)
    peak_brain_pnp_mpa = max(corr_metrics["focal_pnp_mpa"], corr_metrics["intracranial_peak_pnp_mpa"])
    mechanical_index = peak_brain_pnp_mpa / math.sqrt(frequency_mhz)
    isppa_brain_w_m2 = ((peak_brain_pnp_mpa * 1e6) ** 2) / (2.0 * rho_brain * c_brain)
    ispta_brain_w_m2 = isppa_brain_w_m2 * duty_cycle
    ispta_brain_mw_cm2 = ispta_brain_w_m2 * 0.1  # 1 W/m2 = 0.1 mW/cm2

    # Estimate acoustic intensity entering the outer skull table (after gel + scalp)
    scalp_layer = layers[1]
    outer_skull_layer = layers[2]
    t_to_skull = (
        interfaces[0]["intensity_transmission_coeff"] * interfaces[1]["intensity_transmission_coeff"]
    )
    atten_to_skull = math.exp(
        -2.0 * (layers[0]["one_way_attenuation_np"] + scalp_layer["one_way_attenuation_np"])
    )
    # Beam convergence factor between transducer aperture and skull outer surface
    z_skull_mid_mm = 0.5 * (skull_start_mm + skull_end_mm)
    ap_radius_m = 0.5 * math.sqrt(array_meta["aperture_x_mm"] * array_meta["aperture_y_mm"]) * 1e-3
    focus_ratio = max(0.25, 1.0 - (z_skull_mid_mm / max(focus_z_mm, 1.0)))
    skull_beam_radius_m = max(0.0025, ap_radius_m * focus_ratio)
    # Transducer face acoustic intensity and total radiated acoustic power
    c_gel = layers[0]["sound_speed_m_s"]
    rho_gel = layers[0]["density_kg_m3"]
    p0_pa = source_surface_pressure_mpa * 1e6
    i_face_sppa_w_m2 = (p0_pa * p0_pa) / (2.0 * rho_gel * c_gel)
    radiated_power_ta_w = i_face_sppa_w_m2 * duty_cycle * (n_elem * array_meta["element_area_m2"])
    skull_beam_area_m2 = math.pi * skull_beam_radius_m * skull_beam_radius_m
    ispta_skull_w_m2 = (radiated_power_ta_w * t_to_skull * atten_to_skull) / max(skull_beam_area_m2, 1e-6)
    ispta_skull_mw_cm2 = ispta_skull_w_m2 * 0.1

    # Pennes bioheat temperature rise in brain focal zone vs skull bone
    brain_radius_m = max(0.5 * corr_metrics["fwhm_lateral_mm"] * 1e-3, 0.001)
    brain_thermal = _compute_pennes_delta_t(
        alpha_abs_np_m=brain_layer["alpha_np_m"] * brain_layer["absorption_fraction"],
        ispta_w_m2=ispta_brain_w_m2,
        rho_kg_m3=rho_brain,
        cp_j_kg_k=brain_layer["specific_heat_j_kg_k"],
        k_t_w_mk=brain_layer["thermal_conductivity_w_mk"],
        perfusion_1_s=brain_layer["perfusion_rate_1_s"],
        beam_radius_m=brain_radius_m,
        duration_s=sonication_duration_s,
    )
    # Weighted mean skull absorption across outer table + diploe + inner table
    skull_abs_alpha = sum(
        ly["alpha_np_m"] * ly["absorption_fraction"] * ly["thickness_mm"]
        for ly in layers
        if ly["is_skull"]
    ) / max(skull_thickness_mm, 1e-6)
    skull_thermal = _compute_pennes_delta_t(
        alpha_abs_np_m=skull_abs_alpha,
        ispta_w_m2=ispta_skull_w_m2,
        rho_kg_m3=outer_skull_layer["density_kg_m3"],
        cp_j_kg_k=outer_skull_layer["specific_heat_j_kg_k"],
        k_t_w_mk=outer_skull_layer["thermal_conductivity_w_mk"],
        perfusion_1_s=outer_skull_layer["perfusion_rate_1_s"],
        beam_radius_m=skull_beam_radius_m,
        duration_s=sonication_duration_s,
    )

    # Cranial Bone Thermal Index (TIC = W0_mW / (40 * D_eq_cm))
    d_eq_cm = 2.0 * ap_radius_m * 100.0
    tic_index = (radiated_power_ta_w * 1000.0) / max(40.0 * d_eq_cm, 1e-6)

    mi_pass = mechanical_index <= _FDA_MI_LIMIT
    ispta_pass = ispta_brain_mw_cm2 <= _FDA_ISPTA_MW_CM2_LIMIT
    brain_dt_pass = brain_thermal["delta_t_c"] <= _BRAIN_DELTA_T_LIMIT_C
    skull_dt_pass = skull_thermal["delta_t_c"] <= _SKULL_DELTA_T_LIMIT_C
    overall_fda_safe = bool(mi_pass and ispta_pass and brain_dt_pass and skull_dt_pass)

    safety_violations: list[str] = []
    if not mi_pass:
        safety_violations.append(
            f"Mechanical Index ({mechanical_index:.3f}) exceeds FDA ceiling ({_FDA_MI_LIMIT})"
        )
    if not ispta_pass:
        safety_violations.append(
            f"Brain I_SPTA ({ispta_brain_mw_cm2:.2f} mW/cm^2) exceeds FDA ceiling ({_FDA_ISPTA_MW_CM2_LIMIT} mW/cm^2)"
        )
    if not brain_dt_pass:
        safety_violations.append(
            f"Brain temperature rise ({brain_thermal['delta_t_c']:.3f} C) exceeds {_BRAIN_DELTA_T_LIMIT_C} C limit"
        )
    if not skull_dt_pass:
        safety_violations.append(
            f"Skull temperature rise ({skull_thermal['delta_t_c']:.3f} C) exceeds {_SKULL_DELTA_T_LIMIT_C} C limit"
        )

    return {
        "educational_engineering_simulation_not_medical_advice": True,
        "simulation_config": {
            "frequency_mhz": round(frequency_mhz, 4),
            "wavelength_brain_mm": round(wavelength_m * 1e3, 4),
            "incidence_angle_deg": round(incidence_angle_deg, 3),
            "skull_aberration_rms_mm": round(skull_aberration_mm, 4),
            "aberration_phase_rms_rad": round(
                float(np.sqrt(np.mean(aberration_phase_rad * aberration_phase_rad))), 4
            ),
            "phase_correction_residual_rad": round(phase_correction_residual_rad, 4),
            "focus_mm": {
                "x": round(focus_x_mm, 3),
                "y": round(focus_y_mm, 3),
                "z": round(focus_z_mm, 3),
            },
            "source_surface_pressure_mpa": round(source_surface_pressure_mpa, 4),
            "duty_cycle": round(duty_cycle, 5),
            "sonication_duration_s": round(sonication_duration_s, 3),
            "grid_shape": [grid_z, grid_x],
            "lateral_span_mm": round(lateral_span_mm, 3),
            "max_depth_mm": round(max_depth_mm, 3),
        },
        "array_geometry": {
            k: v for k, v in array_meta.items() if k != "element_area_m2"
        },
        "anatomical_stack": layers,
        "boundary_interfaces": interfaces,
        "transmission_summary": stack_summary,
        "beamforming_comparison": {
            "uncompensated": uncomp_metrics,
            "phase_corrected": corr_metrics,
            "aberration_restoration_gain_db": round(aberration_restoration_gain_db, 4),
            "focal_pnp_ratio_corrected_to_uncomp": round(
                focal_pnp_corr_mpa / max(focal_pnp_uncomp_mpa, 1e-12), 4
            ),
            "focal_shift_reduction_mm": round(
                uncomp_metrics["focal_shift_mm"] - corr_metrics["focal_shift_mm"], 3
            ),
        },
        "fda_safety_audit": {
            "overall_fda_safe": overall_fda_safe,
            "mechanical_index": round(mechanical_index, 4),
            "mechanical_index_limit": _FDA_MI_LIMIT,
            "mechanical_index_pass": mi_pass,
            "ispta_brain_mw_cm2": round(ispta_brain_mw_cm2, 4),
            "ispta_skull_mw_cm2": round(ispta_skull_mw_cm2, 4),
            "ispta_limit_mw_cm2": _FDA_ISPTA_MW_CM2_LIMIT,
            "ispta_pass": ispta_pass,
            "radiated_acoustic_power_mw": round(radiated_power_ta_w * 1000.0, 4),
            "cranial_thermal_index_tic": round(tic_index, 4),
            "brain_delta_t_c": brain_thermal["delta_t_c"],
            "brain_delta_t_limit_c": _BRAIN_DELTA_T_LIMIT_C,
            "brain_delta_t_pass": brain_dt_pass,
            "brain_bioheat": brain_thermal,
            "skull_delta_t_c": skull_thermal["delta_t_c"],
            "skull_delta_t_limit_c": _SKULL_DELTA_T_LIMIT_C,
            "skull_delta_t_pass": skull_dt_pass,
            "skull_bioheat": skull_thermal,
            "violations": safety_violations,
        },
        "field_slice": {
            "x_coords_mm": [round(float(v), 3) for v in x_coords_mm],
            "z_coords_mm": [round(float(v), 3) for v in z_coords_mm],
            "p_uncompensated_mpa": [
                [round(float(v), 6) for v in row] for row in p_uncomp_map
            ],
            "p_phase_corrected_mpa": [
                [round(float(v), 6) for v in row] for row in p_corr_map
            ],
            "element_x_mm": [round(float(v * 1e3), 3) for v in ex_m],
            "element_z_mm": [round(float(v * 1e3), 3) for v in ez_m],
        },
    }


# ---------------------------------------------------------------------------
# Action 2: Zero-CDN, XSS-Escaped Offline HTML5 Canvas Studio Renderer
# ---------------------------------------------------------------------------

_EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_EXTERNAL_TAG_RE = re.compile(
    r"<script[^>]+src\s*=|<link[^>]+href\s*=|@import\b|\b(?:javascript|vbscript)\s*:|data\s*:\s*text/html",
    re.IGNORECASE,
)
_INLINE_EVENT_ATTR_RE = re.compile(r"<[a-zA-Z][^>]*\bon[a-z]+\s*=", re.IGNORECASE)


def _audit_html_offline_and_safe(html_doc: str) -> dict[str, Any]:
    ext_urls = _EXTERNAL_URL_RE.findall(html_doc)
    has_external_tag = _EXTERNAL_TAG_RE.search(html_doc) is not None
    # Strip legitimate single inline <script>...</script> block before scanning HTML markup tags
    markup_only = re.sub(r"<script\b[^>]*>.*?</script>", "", html_doc, flags=re.IGNORECASE | re.DOTALL)
    has_inline_handler = _INLINE_EVENT_ATTR_RE.search(markup_only) is not None
    has_unclosed_script_injection = "<script" in markup_only.lower()
    safe = (
        len(ext_urls) == 0
        and not has_external_tag
        and not has_inline_handler
        and not has_unclosed_script_injection
    )
    return {
        "offline_self_contained": len(ext_urls) == 0 and not has_external_tag,
        "external_url_count": len(ext_urls),
        "xss_safe_verified": safe,
    }


def _render_bci_studio_html_document(
    *,
    title: str,
    subtitle: str,
    sim: dict[str, Any],
    default_colormap: str,
    default_mode: str,
) -> str:
    esc_title = html.escape(title, quote=True)
    esc_subtitle = html.escape(subtitle, quote=True)

    cfg = sim["simulation_config"]
    arr = sim["array_geometry"]
    tx = sim["transmission_summary"]
    bf = sim["beamforming_comparison"]
    corr = bf["phase_corrected"]
    uncomp = bf["uncompensated"]
    fda = sim["fda_safety_audit"]

    def _badge_class(ok: bool) -> str:
        return "badge-pass" if ok else "badge-fail"

    def _badge_label(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    violations_html = ""
    if fda["violations"]:
        items = "".join(
            f"<li>{html.escape(str(v), quote=True)}</li>" for v in fda["violations"]
        )
        violations_html = f'<div class="alert-box"><strong>FDA Audit Flags:</strong><ul>{items}</ul></div>'

    layer_rows_html = "".join(
        (
            "<tr>"
            f"<td><span class=\"swatch\" style=\"background:{html.escape(ly['color_hex'], quote=True)}\"></span>"
            f"{html.escape(ly['label'], quote=True)}</td>"
            f"<td>{ly['thickness_mm']:.2f}</td>"
            f"<td>{ly['density_kg_m3']:.0f}</td>"
            f"<td>{ly['sound_speed_m_s']:.0f}</td>"
            f"<td>{ly['impedance_mrayl']:.3f}</td>"
            f"<td>{ly['alpha_db_cm']:.2f}</td>"
            f"<td>{ly['one_way_attenuation_db']:.2f}</td>"
            "</tr>"
        )
        for ly in sim["anatomical_stack"]
    )

    payload_for_js = {
        "default_colormap": default_colormap,
        "default_mode": default_mode,
        "config": cfg,
        "array": arr,
        "layers": [
            {
                "layer_id": ly["layer_id"],
                "label": ly["label"],
                "z_start_mm": ly["z_start_mm"],
                "z_end_mm": ly["z_end_mm"],
                "thickness_mm": ly["thickness_mm"],
                "impedance_mrayl": ly["impedance_mrayl"],
                "sound_speed_m_s": ly["sound_speed_m_s"],
                "is_skull": ly["is_skull"],
                "color_hex": ly["color_hex"],
            }
            for ly in sim["anatomical_stack"]
        ],
        "interfaces": sim["boundary_interfaces"],
        "field": sim["field_slice"],
        "beamforming": {
            "uncompensated": {
                "focal_pnp_mpa": uncomp["focal_pnp_mpa"],
                "fwhm_lateral_mm": uncomp["fwhm_lateral_mm"],
                "fwhm_axial_mm": uncomp["fwhm_axial_mm"],
                "sidelobe_to_mainlobe_db": uncomp["sidelobe_to_mainlobe_db"],
                "lateral_profile_mpa": uncomp["lateral_profile_mpa"],
                "axial_profile_mpa": uncomp["axial_profile_mpa"],
            },
            "phase_corrected": {
                "focal_pnp_mpa": corr["focal_pnp_mpa"],
                "fwhm_lateral_mm": corr["fwhm_lateral_mm"],
                "fwhm_axial_mm": corr["fwhm_axial_mm"],
                "sidelobe_to_mainlobe_db": corr["sidelobe_to_mainlobe_db"],
                "lateral_profile_mpa": corr["lateral_profile_mpa"],
                "axial_profile_mpa": corr["axial_profile_mpa"],
            },
            "aberration_restoration_gain_db": bf["aberration_restoration_gain_db"],
        },
    }
    safe_js_data = _safe_json_for_script_tag(payload_for_js)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc_title}</title>
<style>
:root {{
  --bg: #0b1120;
  --panel: #111827;
  --panel2: #1e293b;
  --border: #334155;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --ok: #22c55e;
  --fail: #ef4444;
  --warn: #f59e0b;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 20px;
  background: var(--bg);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.45;
}}
.header {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 16px 20px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  margin-bottom: 16px;
}}
.header h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.2px; }}
.header p {{ margin: 4px 0 0; color: var(--muted); font-size: 13px; }}
.disclaimer {{
  background: #172554;
  border: 1px solid #1d4ed8;
  color: #bfdbfe;
  padding: 8px 12px;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 600;
}}
.grid-main {{
  display: grid;
  grid-template-columns: minmax(340px, 1.45fr) minmax(300px, 1fr);
  gap: 16px;
}}
@media (max-width: 960px) {{
  .grid-main {{ grid-template-columns: 1fr; }}
}}
.card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
}}
.card h2 {{
  margin: 0 0 12px;
  font-size: 15px;
  color: var(--accent);
  text-transform: uppercase;
  letter-spacing: 0.6px;
}}
.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 12px;
  align-items: center;
}}
.controls label {{
  font-size: 12px;
  color: var(--muted);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}}
select, input[type="checkbox"] {{
  background: var(--panel2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 8px;
  font-size: 12px;
}}
canvas {{
  display: block;
  width: 100%;
  border-radius: 8px;
  background: #020617;
  border: 1px solid var(--border);
}}
.readout {{
  margin-top: 8px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 12px;
  color: #cbd5e1;
  background: #020617;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 7px 10px;
}}
.gauges {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}}
.gauge {{
  background: var(--panel2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
}}
.gauge-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12px;
  color: var(--muted);
}}
.gauge-val {{
  font-size: 20px;
  font-weight: 700;
  margin: 4px 0 2px;
}}
.gauge-sub {{
  font-size: 11px;
  color: var(--muted);
}}
.badge-pass, .badge-fail {{
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
}}
.badge-pass {{ background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.45); }}
.badge-fail {{ background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45); }}
.alert-box {{
  background: rgba(239,68,68,0.14);
  border: 1px solid rgba(239,68,68,0.45);
  border-radius: 8px;
  padding: 10px 12px;
  margin-bottom: 12px;
  font-size: 12px;
}}
.alert-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
.kpi-row {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-top: 12px;
}}
.kpi {{
  background: var(--panel2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
}}
.kpi .lbl {{ font-size: 11px; color: var(--muted); }}
.kpi .val {{ font-size: 15px; font-weight: 700; margin-top: 2px; }}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  margin-top: 8px;
}}
th, td {{
  text-align: left;
  padding: 6px 8px;
  border-bottom: 1px solid var(--border);
}}
th {{ color: var(--muted); font-weight: 600; }}
.swatch {{
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-right: 6px;
  vertical-align: middle;
}}
.section-gap {{ margin-top: 16px; }}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>{esc_title}</h1>
    <p>{esc_subtitle}</p>
  </div>
  <div class="disclaimer">
    Educational Engineering Simulation &mdash; Not Medical Advice &bull; 100% Offline Zero-CDN Studio
  </div>
</div>

<div class="grid-main">
  <div class="card">
    <h2>Transcranial Acoustic Pressure Field (Axial-Lateral Slice)</h2>
    <div class="controls">
      <label>Mode
        <select id="mode-select">
          <option value="phase_corrected">Time-Reversal Phase-Corrected</option>
          <option value="uncompensated">Uncompensated (Skull Aberrated)</option>
          <option value="split_compare">Side-by-Side (Uncomp | Corrected)</option>
          <option value="gain_delta_db">Restoration Gain Delta (dB)</option>
        </select>
      </label>
      <label>Colormap
        <select id="cmap-select">
          <option value="inferno">Inferno</option>
          <option value="viridis">Viridis</option>
          <option value="cyan_amber">Cyan-Amber</option>
          <option value="grayscale">Grayscale</option>
        </select>
      </label>
      <label>Scale
        <select id="scale-select">
          <option value="linear">Linear (MPa)</option>
          <option value="db">Log (-30..0 dB)</option>
        </select>
      </label>
      <label><input type="checkbox" id="toggle-layers" checked> Skull Layers</label>
      <label><input type="checkbox" id="toggle-focus" checked> Focus Target</label>
    </div>
    <canvas id="pressure-canvas" width="680" height="460"></canvas>
    <div id="hover-readout" class="readout">Hover over the acoustic field to inspect (x, z), anatomical layer, and uncompensated vs phase-corrected pressure.</div>
    <div class="kpi-row">
      <div class="kpi"><div class="lbl">Phase-Corrected Focal PNP</div><div class="val">{corr['focal_pnp_mpa']:.4f} MPa</div></div>
      <div class="kpi"><div class="lbl">Uncompensated Focal PNP</div><div class="val">{uncomp['focal_pnp_mpa']:.4f} MPa</div></div>
      <div class="kpi"><div class="lbl">Restoration Gain</div><div class="val">+{bf['aberration_restoration_gain_db']:.2f} dB</div></div>
      <div class="kpi"><div class="lbl">Focal FWHM (Lat &times; Ax)</div><div class="val">{corr['fwhm_lateral_mm']:.2f} &times; {corr['fwhm_axial_mm']:.2f} mm</div></div>
      <div class="kpi"><div class="lbl">Sidelobe Ratio</div><div class="val">{corr['sidelobe_to_mainlobe_db']:.2f} dB</div></div>
      <div class="kpi"><div class="lbl">Skull Two-Way Loss</div><div class="val">{tx['skull_two_way_insertion_loss_db']:.2f} dB</div></div>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>FDA Acoustic &amp; Bioheat Safety Audit</h2>
      {violations_html}
      <div class="gauges">
        <div class="gauge">
          <div class="gauge-head"><span>Mechanical Index (MI)</span><span class="{_badge_class(fda['mechanical_index_pass'])}">{_badge_label(fda['mechanical_index_pass'])}</span></div>
          <div class="gauge-val">{fda['mechanical_index']:.3f}</div>
          <div class="gauge-sub">FDA Ceiling: &le; {fda['mechanical_index_limit']:.1f}</div>
        </div>
        <div class="gauge">
          <div class="gauge-head"><span>Brain I_SPTA</span><span class="{_badge_class(fda['ispta_pass'])}">{_badge_label(fda['ispta_pass'])}</span></div>
          <div class="gauge-val">{fda['ispta_brain_mw_cm2']:.1f} mW/cm&sup2;</div>
          <div class="gauge-sub">FDA Ceiling: &le; {fda['ispta_limit_mw_cm2']:.0f} mW/cm&sup2;</div>
        </div>
        <div class="gauge">
          <div class="gauge-head"><span>Brain Pennes &Delta;T</span><span class="{_badge_class(fda['brain_delta_t_pass'])}">{_badge_label(fda['brain_delta_t_pass'])}</span></div>
          <div class="gauge-val">{fda['brain_delta_t_c']:.4f} &deg;C</div>
          <div class="gauge-sub">Limit: &le; {fda['brain_delta_t_limit_c']:.1f} &deg;C ({cfg['sonication_duration_s']:.1f} s)</div>
        </div>
        <div class="gauge">
          <div class="gauge-head"><span>Skull Pennes &Delta;T</span><span class="{_badge_class(fda['skull_delta_t_pass'])}">{_badge_label(fda['skull_delta_t_pass'])}</span></div>
          <div class="gauge-val">{fda['skull_delta_t_c']:.4f} &deg;C</div>
          <div class="gauge-sub">Limit: &le; {fda['skull_delta_t_limit_c']:.1f} &deg;C (TIC: {fda['cranial_thermal_index_tic']:.3f})</div>
        </div>
      </div>

      <h2>Anatomical Skull Layer Stack Schematic</h2>
      <canvas id="stack-canvas" width="460" height="210"></canvas>
    </div>

    <div class="card section-gap">
      <h2>Lateral &amp; Axial 1D Beam Profiles (Uncomp vs Corrected)</h2>
      <canvas id="profile-canvas" width="460" height="190"></canvas>
    </div>
  </div>
</div>

<div class="card section-gap">
  <h2>Phased-Array &amp; Multilayer Acoustic Parameters</h2>
  <p style="font-size:12px;color:var(--muted);margin:0 0 8px;">
    Frequency: <strong>{cfg['frequency_mhz']:.2f} MHz</strong> (&lambda; = {cfg['wavelength_brain_mm']:.2f} mm) &bull;
    Array: <strong>{html.escape(arr['array_type'], quote=True)}</strong> ({arr['n_elements_x']}&times;{arr['n_elements_y']} = {arr['n_elements_total']} elems, pitch {arr['pitch_mm']:.2f} mm, aperture {arr['aperture_x_mm']:.1f}&times;{arr['aperture_y_mm']:.1f} mm) &bull;
    Focus: <strong>({cfg['focus_mm']['x']:.1f}, {cfg['focus_mm']['y']:.1f}, {cfg['focus_mm']['z']:.1f}) mm</strong> &bull;
    Skull Aberration RMS: <strong>{cfg['skull_aberration_rms_mm']:.2f} mm</strong> ({cfg['aberration_phase_rms_rad']:.2f} rad)
  </p>
  <table>
    <thead>
      <tr>
        <th>Layer</th>
        <th>Thick (mm)</th>
        <th>&rho; (kg/m&sup3;)</th>
        <th>c (m/s)</th>
        <th>Z (MRayl)</th>
        <th>&alpha; (dB/cm)</th>
        <th>1-Way Atten (dB)</th>
      </tr>
    </thead>
    <tbody>
      {layer_rows_html}
    </tbody>
  </table>
</div>

<script>
(function() {{
  "use strict";
  const DATA = {safe_js_data};
  const modeSel = document.getElementById("mode-select");
  const cmapSel = document.getElementById("cmap-select");
  const scaleSel = document.getElementById("scale-select");
  const chkLayers = document.getElementById("toggle-layers");
  const chkFocus = document.getElementById("toggle-focus");
  const readout = document.getElementById("hover-readout");
  const pCanvas = document.getElementById("pressure-canvas");
  const sCanvas = document.getElementById("stack-canvas");
  const profCanvas = document.getElementById("profile-canvas");

  modeSel.value = DATA.default_mode;
  cmapSel.value = DATA.default_colormap;

  const CMAPS = {{
    inferno: [[0,0,4],[66,10,104],[147,38,103],[221,81,58],[252,165,10],[252,255,164]],
    viridis: [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],
    cyan_amber: [[4,12,28],[12,74,110],[14,165,233],[250,204,21],[249,115,22],[255,247,237]],
    grayscale: [[8,10,14],[68,74,84],[142,150,162],[214,220,228],[255,255,255]]
  }};

  function sampleCmap(name, t) {{
    const stops = CMAPS[name] || CMAPS.inferno;
    const cl = Math.max(0, Math.min(1, t));
    const pos = cl * (stops.length - 1);
    const i0 = Math.floor(pos);
    const i1 = Math.min(stops.length - 1, i0 + 1);
    const f = pos - i0;
    return [
      Math.round(stops[i0][0] + (stops[i1][0] - stops[i0][0]) * f),
      Math.round(stops[i0][1] + (stops[i1][1] - stops[i0][1]) * f),
      Math.round(stops[i0][2] + (stops[i1][2] - stops[i0][2]) * f)
    ];
  }}

  function bilinear(grid, gz, gx, fz, fx) {{
    const z0 = Math.max(0, Math.min(gz - 1, Math.floor(fz)));
    const z1 = Math.min(gz - 1, z0 + 1);
    const x0 = Math.max(0, Math.min(gx - 1, Math.floor(fx)));
    const x1 = Math.min(gx - 1, x0 + 1);
    const tz = fz - z0;
    const tx = fx - x0;
    const v00 = grid[z0][x0];
    const v01 = grid[z0][x1];
    const v10 = grid[z1][x0];
    const v11 = grid[z1][x1];
    return (v00 * (1 - tx) + v01 * tx) * (1 - tz) + (v10 * (1 - tx) + v11 * tx) * tz;
  }}

  const xCoords = DATA.field.x_coords_mm;
  const zCoords = DATA.field.z_coords_mm;
  const gz = zCoords.length;
  const gx = xCoords.length;
  const pCorr = DATA.field.p_phase_corrected_mpa;
  const pUncomp = DATA.field.p_uncompensated_mpa;
  let maxBrainP = 1e-6;
  const brainStart = DATA.layers[DATA.layers.length - 1].z_start_mm;
  for (let r = 0; r < gz; r++) {{
    if (zCoords[r] < brainStart) continue;
    for (let c = 0; c < gx; c++) {{
      if (pCorr[r][c] > maxBrainP) maxBrainP = pCorr[r][c];
      if (pUncomp[r][c] > maxBrainP) maxBrainP = pUncomp[r][c];
    }}
  }}

  const pad = {{ l: 54, r: 22, t: 26, b: 36 }};

  function renderHeatmap() {{
    const ctx = pCanvas.getContext("2d");
    const W = pCanvas.width;
    const H = pCanvas.height;
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, W, H);

    const img = ctx.createImageData(plotW, plotH);
    const buf = img.data;
    const mode = modeSel.value;
    const cmap = cmapSel.value;
    const scale = scaleSel.value;

    for (let py = 0; py < plotH; py++) {{
      const fz = (py / Math.max(1, plotH - 1)) * (gz - 1);
      for (let px = 0; px < plotW; px++) {{
        const fx = (px / Math.max(1, plotW - 1)) * (gx - 1);
        let valNorm = 0;
        if (mode === "gain_delta_db") {{
          const vc = Math.max(1e-9, bilinear(pCorr, gz, gx, fz, fx));
          const vu = Math.max(1e-9, bilinear(pUncomp, gz, gx, fz, fx));
          const db = 20 * Math.log10(vc / vu);
          valNorm = (db + 12) / 24;
        }} else {{
          let v = 0;
          if (mode === "phase_corrected") {{
            v = bilinear(pCorr, gz, gx, fz, fx);
          }} else if (mode === "uncompensated") {{
            v = bilinear(pUncomp, gz, gx, fz, fx);
          }} else {{
            v = px < plotW / 2 ? bilinear(pUncomp, gz, gx, fz, fx) : bilinear(pCorr, gz, gx, fz, fx);
          }}
          if (scale === "db") {{
            const db = 20 * Math.log10(Math.max(1e-6, v / maxBrainP));
            valNorm = (db + 30) / 30;
          }} else {{
            valNorm = Math.min(1.0, v / (maxBrainP * 1.15));
          }}
        }}
        const rgb = sampleCmap(cmap, valNorm);
        const idx = (py * plotW + px) * 4;
        buf[idx] = rgb[0];
        buf[idx + 1] = rgb[1];
        buf[idx + 2] = rgb[2];
        buf[idx + 3] = 255;
      }}
    }}
    ctx.putImageData(img, pad.l, pad.t);

    const xMin = xCoords[0], xMax = xCoords[gx - 1];
    const zMin = zCoords[0], zMax = zCoords[gz - 1];
    const mapX = (x) => pad.l + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * plotW;
    const mapZ = (z) => pad.t + ((z - zMin) / Math.max(1e-6, zMax - zMin)) * plotH;

    if (chkLayers.checked) {{
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      for (let i = 0; i < DATA.layers.length - 1; i++) {{
        const ly = DATA.layers[i];
        const yPos = mapZ(ly.z_end_mm);
        if (yPos >= pad.t && yPos <= pad.t + plotH) {{
          ctx.strokeStyle = ly.is_skull ? "rgba(226,232,240,0.75)" : "rgba(56,189,248,0.5)";
          ctx.beginPath();
          ctx.moveTo(pad.l, yPos);
          ctx.lineTo(pad.l + plotW, yPos);
          ctx.stroke();
        }}
      }}
      ctx.restore();
    }}

    if (mode === "split_compare") {{
      const midX = pad.l + plotW / 2;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(midX, pad.t);
      ctx.lineTo(midX, pad.t + plotH);
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText("UNCOMPENSATED", pad.l + 8, pad.t + 16);
      ctx.fillText("PHASE-CORRECTED", midX + 8, pad.t + 16);
    }}

    if (chkFocus.checked) {{
      const fx = mapX(DATA.config.focus_mm.x);
      const fz = mapZ(DATA.config.focus_mm.z);
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(fx, fz, 8, 0, Math.PI * 2);
      ctx.moveTo(fx - 13, fz); ctx.lineTo(fx + 13, fz);
      ctx.moveTo(fx, fz - 13); ctx.lineTo(fx, fz + 13);
      ctx.stroke();
    }}

    // Axes labels
    ctx.strokeStyle = "#475569";
    ctx.strokeRect(pad.l, pad.t, plotW, plotH);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText("Lateral x (mm)", pad.l + plotW / 2 - 42, H - 10);
    ctx.save();
    ctx.translate(15, pad.t + plotH / 2 + 38);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Axial Depth z (mm)", 0, 0);
    ctx.restore();
    ctx.fillText(xMin.toFixed(0), pad.l, H - 18);
    ctx.fillText("0", mapX(0) - 4, H - 18);
    ctx.fillText(xMax.toFixed(0), pad.l + plotW - 18, H - 18);
    ctx.fillText(zMin.toFixed(0), 26, pad.t + 8);
    ctx.fillText(zMax.toFixed(0), 26, pad.t + plotH);
  }}

  function renderStackSchematic() {{
    const ctx = sCanvas.getContext("2d");
    const W = sCanvas.width, H = sCanvas.height;
    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, W, H);
    const totalZ = DATA.config.max_depth_mm;
    const x0 = 16, barW = 148, y0 = 14, barH = H - 28;
    let curY = y0;
    for (let i = 0; i < DATA.layers.length; i++) {{
      const ly = DATA.layers[i];
      const frac = Math.max(0.06, ly.thickness_mm / totalZ);
      const h = i === DATA.layers.length - 1 ? Math.max(20, y0 + barH - curY) : Math.max(18, frac * barH * 1.6);
      const drawH = Math.min(h, y0 + barH - curY);
      ctx.fillStyle = ly.color_hex;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x0, curY, barW, Math.max(10, drawH - 1));
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(
        ly.label + " | " + ly.thickness_mm.toFixed(1) + "mm | Z=" + ly.impedance_mrayl.toFixed(2),
        x0 + barW + 10,
        curY + Math.min(13, Math.max(10, drawH * 0.65))
      );
      curY += Math.max(16, drawH);
      if (curY >= y0 + barH - 8) break;
    }}
  }}

  function renderProfiles() {{
    const ctx = profCanvas.getContext("2d");
    const W = profCanvas.width, H = profCanvas.height;
    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, W, H);
    const m = {{ l: 42, r: 16, t: 22, b: 26 }};
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const corrProf = DATA.beamforming.phase_corrected.lateral_profile_mpa;
    const unProf = DATA.beamforming.uncompensated.lateral_profile_mpa;
    const maxV = Math.max(1e-6, ...corrProf, ...unProf);

    ctx.strokeStyle = "#334155";
    ctx.strokeRect(m.l, m.t, pw, ph);

    // -6 dB reference line
    const yHalf = m.t + ph * (1 - 0.5 * (Math.max(...corrProf) / maxV));
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(148,163,184,0.45)";
    ctx.beginPath();
    ctx.moveTo(m.l, yHalf);
    ctx.lineTo(m.l + pw, yHalf);
    ctx.stroke();
    ctx.restore();

    function drawLine(arr, color, dashed) {{
      ctx.save();
      if (dashed) ctx.setLineDash([5, 3]);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {{
        const x = m.l + (i / Math.max(1, arr.length - 1)) * pw;
        const y = m.t + ph * (1 - arr[i] / maxV);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }}
      ctx.stroke();
      ctx.restore();
    }}

    drawLine(unProf, "#f59e0b", true);
    drawLine(corrProf, "#38bdf8", false);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText("Corrected (solid)", m.l + 6, m.t + 14);
    ctx.fillStyle = "#f59e0b";
    ctx.fillText("Uncompensated (dashed)", m.l + 140, m.t + 14);
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Lateral Profile at Focus (MPa)", m.l + pw / 2 - 90, H - 7);
  }}

  pCanvas.addEventListener("mousemove", function(ev) {{
    const rect = pCanvas.getBoundingClientRect();
    const sx = (ev.clientX - rect.left) * (pCanvas.width / rect.width);
    const sy = (ev.clientY - rect.top) * (pCanvas.height / rect.height);
    const plotW = pCanvas.width - pad.l - pad.r;
    const plotH = pCanvas.height - pad.t - pad.b;
    if (sx < pad.l || sx > pad.l + plotW || sy < pad.t || sy > pad.t + plotH) return;
    const fx = ((sx - pad.l) / plotW) * (gx - 1);
    const fz = ((sy - pad.t) / plotH) * (gz - 1);
    const ix = Math.round(fx), iz = Math.round(fz);
    const xMm = xCoords[ix], zMm = zCoords[iz];
    const vc = pCorr[iz][ix], vu = pUncomp[iz][ix];
    const gainDb = 20 * Math.log10(Math.max(1e-9, vc) / Math.max(1e-9, vu));
    let layerName = "Brain Parenchyma";
    for (let i = 0; i < DATA.layers.length; i++) {{
      if (zMm >= DATA.layers[i].z_start_mm && zMm <= DATA.layers[i].z_end_mm) {{
        layerName = DATA.layers[i].label;
        break;
      }}
    }}
    readout.textContent =
      "x=" + xMm.toFixed(1) + " mm, z=" + zMm.toFixed(1) + " mm [" + layerName + "] | " +
      "Corrected=" + vc.toFixed(4) + " MPa | Uncomp=" + vu.toFixed(4) + " MPa | Delta=" +
      (gainDb >= 0 ? "+" : "") + gainDb.toFixed(2) + " dB";
  }});

  modeSel.addEventListener("change", renderHeatmap);
  cmapSel.addEventListener("change", renderHeatmap);
  scaleSel.addEventListener("change", renderHeatmap);
  chkLayers.addEventListener("change", renderHeatmap);
  chkFocus.addEventListener("change", renderHeatmap);

  renderHeatmap();
  renderStackSchematic();
  renderProfiles();
}})();
</script>
</body>
</html>
"""


def _action_render_ultrasound_bci_studio_html(params: dict[str, Any]) -> dict[str, Any]:
    title = _req_str(
        params.get("title", "ExoCore Transcranial Ultrasound BCI Phased-Array Studio"),
        "title",
        max_len=160,
    )
    subtitle = _req_str(
        params.get(
            "subtitle",
            "Multilayer Cranial Acoustics, Time-Reversal Phase Correction & FDA Bioheat Safety",
        ),
        "subtitle",
        max_len=240,
    )
    default_colormap = _req_enum(params.get("default_colormap", "inferno"), "default_colormap", _COLORMAPS)
    default_mode = _req_enum(params.get("default_mode", "phase_corrected"), "default_mode", _VIEW_MODES)

    sim_in = params.get("simulation_result")
    if sim_in is not None:
        if not isinstance(sim_in, dict):
            raise ValueError("simulation_result must be a JSON object")
        required_keys = (
            "simulation_config",
            "array_geometry",
            "anatomical_stack",
            "boundary_interfaces",
            "transmission_summary",
            "beamforming_comparison",
            "fda_safety_audit",
            "field_slice",
        )
        missing = [k for k in required_keys if k not in sim_in]
        if missing:
            raise ValueError(f"simulation_result missing required keys: {missing}")
        sim = sim_in
    else:
        sim_params = params.get("simulation_params")
        if sim_params is not None:
            if not isinstance(sim_params, dict):
                raise ValueError("simulation_params must be a JSON object")
            sim = _action_simulate_transcranial_ultrasound_bci(sim_params)
        else:
            # Allow convenient top-level acoustic overrides alongside title/colormap
            pass_keys = {
                k: v
                for k, v in params.items()
                if k not in ("title", "subtitle", "default_colormap", "default_mode", "simulation_result", "simulation_params")
            }
            sim = _action_simulate_transcranial_ultrasound_bci(pass_keys)

    html_doc = _render_bci_studio_html_document(
        title=title,
        subtitle=subtitle,
        sim=sim,
        default_colormap=default_colormap,
        default_mode=default_mode,
    )
    audit = _audit_html_offline_and_safe(html_doc)
    if not audit["offline_self_contained"] or not audit["xss_safe_verified"]:
        raise ValueError("Generated HTML failed zero-CDN or XSS safety self-audit")

    bf = sim["beamforming_comparison"]
    fda = sim["fda_safety_audit"]
    return {
        "educational_engineering_simulation_not_medical_advice": True,
        "offline_self_contained": True,
        "external_url_count": audit["external_url_count"],
        "xss_safe_verified": audit["xss_safe_verified"],
        "html_byte_length": len(html_doc.encode("utf-8")),
        "html_sha256": _sha256_text(html_doc),
        "interactive_controls": [
            "mode-select",
            "cmap-select",
            "scale-select",
            "toggle-layers",
            "toggle-focus",
            "pressure-canvas",
            "stack-canvas",
            "profile-canvas",
        ],
        "simulation_summary": {
            "frequency_mhz": sim["simulation_config"]["frequency_mhz"],
            "phase_corrected_focal_pnp_mpa": bf["phase_corrected"]["focal_pnp_mpa"],
            "uncompensated_focal_pnp_mpa": bf["uncompensated"]["focal_pnp_mpa"],
            "aberration_restoration_gain_db": bf["aberration_restoration_gain_db"],
            "overall_fda_safe": fda["overall_fda_safe"],
            "mechanical_index": fda["mechanical_index"],
            "ispta_brain_mw_cm2": fda["ispta_brain_mw_cm2"],
        },
        "html": html_doc,
    }


# ---------------------------------------------------------------------------
# Action 3: 100% Local Zero-Cloud Multi-Repo Shared CodeGraph (SQLite WAL)
# ---------------------------------------------------------------------------

_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\s]")

_JS_TS_IMPORT_NAMED_RE = re.compile(
    r"import\s*\{([^}]+)\}\s*from\s*['\"]([^'\"]+)['\"]"
)
_JS_TS_IMPORT_DEFAULT_RE = re.compile(
    r"import\s+([A-Za-z_$][A-Za-z0-9_$]*)\s+from\s*['\"]([^'\"]+)['\"]"
)
_JS_TS_DEF_RE = re.compile(
    r"^(?P<exp>export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+(?P<fn>[A-Za-z_$][A-Za-z0-9_$]*)|"
    r"class\s+(?P<cls>[A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:const|let|var)\s+(?P<arrow>[A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*(?::[^=]+)?=>)",
    re.MULTILINE,
)
_GO_DEF_RE = re.compile(
    r"^func\s+(?:\([^)]+\)\s+)?(?P<fn>[A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)
_RUST_DEF_RE = re.compile(
    r"^(?P<exp>pub\s+)?(?:async\s+)?(?:fn\s+(?P<fn>[A-Za-z_][A-Za-z0-9_]*)|struct\s+(?P<cls>[A-Za-z_][A-Za-z0-9_]*))",
    re.MULTILINE,
)
_C_JAVA_DEF_RE = re.compile(
    r"^(?:public\s+|private\s+|protected\s+|static\s+|final\s+)*(?:class\s+(?P<cls>[A-Za-z_][A-Za-z0-9_]*)|"
    r"[A-Za-z_][A-Za-z0-9_<>*&\s]{1,40}\s+(?P<fn>[A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{)",
    re.MULTILINE,
)
_CALL_SITE_RE = re.compile(r"(?:[A-Za-z_$][A-Za-z0-9_$]*\.)?(?P<callee>[A-Za-z_$][A-Za-z0-9_$]*)\s*\(")

_CALL_KEYWORDS: frozenset[str] = frozenset({
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "function",
    "class",
    "typeof",
    "sizeof",
    "match",
    "async",
    "await",
    "new",
    "def",
    "elif",
    "except",
    "with",
    "print",
    "len",
    "range",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "set",
    "tuple",
    "min",
    "max",
    "sum",
    "abs",
    "round",
    "sorted",
    "enumerate",
    "zip",
    "isinstance",
    "super",
    "Math",
    "JSON",
    "Object",
    "Array",
    "Number",
    "String",
    "Boolean",
    "Promise",
    "console",
    "log",
    "push",
    "map",
    "filter",
    "reduce",
    "forEach",
    "append",
    "extend",
    "items",
    "keys",
    "values",
    "get",
    "format",
    "join",
    "split",
    "strip",
})


def _estimate_code_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_CODE_TOKEN_RE.findall(text))


def _detect_language(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    return _SUPPORTED_CODE_EXTENSIONS.get(ext, "generic")


def _module_name_from_path(file_path: str) -> str:
    p = file_path.replace("\\", "/").lstrip("/")
    if "." in p:
        p = p.rsplit(".", 1)[0]
    return p.replace("/", ".")


def _validate_relative_virtual_path(raw_path: Any) -> str:
    s = _req_str(raw_path, "file_path", max_len=240)
    if s.startswith("/") or s.startswith("\\"):
        raise ValueError(f"Virtual file path must be relative (got {s!r})")
    norm = s.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Path traversal or dot segment rejected in virtual file path: {s!r}")
    return "/".join(parts)


def _validate_workspace_root(raw_root: Any) -> str:
    root_str = _req_str(raw_root, "workspace_root", max_len=512)
    if ".." in Path(root_str).parts:
        raise ValueError("workspace_root must not contain '..' traversal segments")
    resolved = os.path.realpath(root_str)
    if resolved in _FORBIDDEN_WORKSPACE_ROOTS:
        raise ValueError(f"Forbidden system directory as workspace_root: {resolved!r}")
    if not os.path.isdir(resolved):
        raise ValueError(f"workspace_root does not exist or is not a directory: {root_str!r}")
    return resolved


def _resolve_confined_path(root_real: str, raw_path: Any, *, name: str, must_exist: bool) -> str:
    path_str = _req_str(raw_path, name, max_len=512)
    p = Path(path_str)
    if ".." in p.parts:
        raise ValueError(f"{name} contains forbidden '..' traversal segment")
    candidate = path_str if os.path.isabs(path_str) else os.path.join(root_real, path_str)
    # Check both parent resolution (for new DB files) and target resolution (for symlink escapes)
    if must_exist:
        if not os.path.exists(candidate):
            raise ValueError(f"{name} does not exist: {path_str!r}")
        resolved = os.path.realpath(candidate)
    else:
        parent_real = os.path.realpath(os.path.dirname(candidate) or root_real)
        if os.path.commonpath([root_real, parent_real]) != root_real:
            raise ValueError(f"{name} parent directory escapes authorized workspace_root")
        if os.path.islink(candidate):
            resolved = os.path.realpath(candidate)
        else:
            resolved = os.path.join(parent_real, os.path.basename(candidate))
    if os.path.commonpath([root_real, resolved]) != root_real:
        raise ValueError(f"{name} resolves outside authorized workspace_root (symlink/path escape blocked)")
    return resolved


def _extract_python_symbols_and_edges(
    repo_id: str,
    file_path: str,
    source: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Extract Python symbols, imports, inheritance, and call edges using stdlib ast."""
    lines = source.splitlines()
    mod_name = _module_name_from_path(file_path)
    mod_uid = f"{repo_id}::{file_path}::<module>"
    warnings: list[str] = []

    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        warnings.append(f"{repo_id}/{file_path}: Python SyntaxError ({exc.msg}); fallback regex applied")
        return _extract_regex_symbols_and_edges(repo_id, file_path, source, "python")

    symbols: list[dict[str, Any]] = [
        {
            "symbol_uid": mod_uid,
            "repo_id": repo_id,
            "file_path": file_path,
            "name": mod_name.split(".")[-1],
            "qualified_name": mod_name,
            "kind": "module",
            "line_start": 1,
            "line_end": max(1, len(lines)),
            "token_estimate": _estimate_code_tokens(source),
            "is_exported": 1,
        }
    ]
    raw_edges: list[dict[str, Any]] = []
    alias_map: dict[str, tuple[str, str]] = {}  # local_name -> (orig_name, module_hint)

    # First pass: collect file-level imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                alias_map[local] = (alias.name.split(".")[-1], alias.name)
                raw_edges.append({
                    "src_symbol_uid": mod_uid,
                    "src_repo_id": repo_id,
                    "src_file_path": file_path,
                    "dst_name": alias.name.split(".")[-1],
                    "dst_hint": alias.name,
                    "edge_kind": "imports",
                })
        elif isinstance(node, ast.ImportFrom):
            mod_hint = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                alias_map[local] = (alias.name, mod_hint)
                raw_edges.append({
                    "src_symbol_uid": mod_uid,
                    "src_repo_id": repo_id,
                    "src_file_path": file_path,
                    "dst_name": alias.name,
                    "dst_hint": mod_hint,
                    "edge_kind": "imports",
                })

    def _collect_calls(body_nodes: list[ast.stmt], owner_uid: str) -> None:
        seen_calls: set[tuple[str, str]] = set()
        for stmt in body_nodes:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    callee_name = ""
                    callee_hint = ""
                    if isinstance(sub.func, ast.Name):
                        raw_n = sub.func.id
                        if raw_n in alias_map:
                            callee_name, callee_hint = alias_map[raw_n]
                        else:
                            callee_name = raw_n
                    elif isinstance(sub.func, ast.Attribute):
                        callee_name = sub.func.attr
                        if isinstance(sub.func.value, ast.Name) and sub.func.value.id in alias_map:
                            _, callee_hint = alias_map[sub.func.value.id]
                    if callee_name and callee_name not in _CALL_KEYWORDS:
                        key = (callee_name, callee_hint)
                        if key not in seen_calls:
                            seen_calls.add(key)
                            raw_edges.append({
                                "src_symbol_uid": owner_uid,
                                "src_repo_id": repo_id,
                                "src_file_path": file_path,
                                "dst_name": callee_name,
                                "dst_hint": callee_hint,
                                "edge_kind": "calls",
                            })

    def _slice_tokens(node: ast.AST) -> tuple[int, int, int]:
        l0 = int(getattr(node, "lineno", 1) or 1)
        l1 = int(getattr(node, "end_lineno", l0) or l0)
        snippet = "\n".join(lines[max(0, l0 - 1):min(len(lines), l1)])
        return l0, l1, max(1, _estimate_code_tokens(snippet))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            l0, l1, tok = _slice_tokens(node)
            uid = f"{repo_id}::{file_path}::{node.name}"
            symbols.append({
                "symbol_uid": uid,
                "repo_id": repo_id,
                "file_path": file_path,
                "name": node.name,
                "qualified_name": f"{mod_name}.{node.name}",
                "kind": "function",
                "line_start": l0,
                "line_end": l1,
                "token_estimate": tok,
                "is_exported": 0 if node.name.startswith("_") else 1,
            })
            _collect_calls(node.body, uid)
        elif isinstance(node, ast.ClassDef):
            l0, l1, tok = _slice_tokens(node)
            cls_uid = f"{repo_id}::{file_path}::{node.name}"
            symbols.append({
                "symbol_uid": cls_uid,
                "repo_id": repo_id,
                "file_path": file_path,
                "name": node.name,
                "qualified_name": f"{mod_name}.{node.name}",
                "kind": "class",
                "line_start": l0,
                "line_end": l1,
                "token_estimate": tok,
                "is_exported": 0 if node.name.startswith("_") else 1,
            })
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bname, bhint = alias_map.get(base.id, (base.id, ""))
                    raw_edges.append({
                        "src_symbol_uid": cls_uid,
                        "src_repo_id": repo_id,
                        "src_file_path": file_path,
                        "dst_name": bname,
                        "dst_hint": bhint,
                        "edge_kind": "inherits",
                    })
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    ml0, ml1, mtok = _slice_tokens(item)
                    m_uid = f"{repo_id}::{file_path}::{node.name}.{item.name}"
                    symbols.append({
                        "symbol_uid": m_uid,
                        "repo_id": repo_id,
                        "file_path": file_path,
                        "name": item.name,
                        "qualified_name": f"{mod_name}.{node.name}.{item.name}",
                        "kind": "method",
                        "line_start": ml0,
                        "line_end": ml1,
                        "token_estimate": mtok,
                        "is_exported": 0 if item.name.startswith("_") else 1,
                    })
                    _collect_calls(item.body, m_uid)

    # Also capture top-level module calls outside functions/classes
    top_stmts = [
        n for n in tree.body
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    _collect_calls(top_stmts, mod_uid)
    return symbols, raw_edges, warnings


def _extract_regex_symbols_and_edges(
    repo_id: str,
    file_path: str,
    source: str,
    language: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Multi-language regex extractor for TS/JS, Go, Rust, C/C++, Java."""
    lines = source.splitlines()
    mod_name = _module_name_from_path(file_path)
    mod_uid = f"{repo_id}::{file_path}::<module>"

    symbols: list[dict[str, Any]] = [
        {
            "symbol_uid": mod_uid,
            "repo_id": repo_id,
            "file_path": file_path,
            "name": mod_name.split(".")[-1],
            "qualified_name": mod_name,
            "kind": "module",
            "line_start": 1,
            "line_end": max(1, len(lines)),
            "token_estimate": _estimate_code_tokens(source),
            "is_exported": 1,
        }
    ]
    raw_edges: list[dict[str, Any]] = []
    alias_map: dict[str, tuple[str, str]] = {}

    # Imports (TS/JS)
    if language in ("typescript", "javascript"):
        for m in _JS_TS_IMPORT_NAMED_RE.finditer(source):
            names_raw, mod_hint = m.group(1), m.group(2)
            for item in names_raw.split(","):
                item = item.strip()
                if not item:
                    continue
                if " as " in item:
                    orig, local = [p.strip() for p in item.split(" as ", 1)]
                else:
                    orig, local = item, item
                alias_map[local] = (orig, mod_hint)
                raw_edges.append({
                    "src_symbol_uid": mod_uid,
                    "src_repo_id": repo_id,
                    "src_file_path": file_path,
                    "dst_name": orig,
                    "dst_hint": mod_hint,
                    "edge_kind": "imports",
                })
        for m in _JS_TS_IMPORT_DEFAULT_RE.finditer(source):
            local, mod_hint = m.group(1), m.group(2)
            alias_map[local] = (local, mod_hint)
            raw_edges.append({
                "src_symbol_uid": mod_uid,
                "src_repo_id": repo_id,
                "src_file_path": file_path,
                "dst_name": local,
                "dst_hint": mod_hint,
                "edge_kind": "imports",
            })

    if language in ("typescript", "javascript"):
        def_re = _JS_TS_DEF_RE
    elif language == "go":
        def_re = _GO_DEF_RE
    elif language == "rust":
        def_re = _RUST_DEF_RE
    else:
        def_re = _C_JAVA_DEF_RE

    def_matches: list[tuple[int, str, str, int]] = []
    for m in def_re.finditer(source):
        gd = m.groupdict()
        name = gd.get("fn") or gd.get("arrow") or gd.get("cls")
        if not name or name in _CALL_KEYWORDS:
            continue
        kind = "class" if gd.get("cls") else "function"
        is_exp = 1
        if language == "go":
            is_exp = 1 if name[0].isupper() else 0
        elif language == "rust":
            is_exp = 1 if gd.get("exp") else 0
        elif language in ("typescript", "javascript"):
            is_exp = 1 if (gd.get("exp") or not name.startswith("_")) else 0
        def_matches.append((m.start(), name, kind, is_exp))

    def_matches.sort(key=lambda t: t[0])

    # Extract each symbol's body slice and outgoing call edges
    seen_uids: set[str] = {mod_uid}
    for idx, (start_pos, name, kind, is_exp) in enumerate(def_matches):
        end_pos = def_matches[idx + 1][0] if idx + 1 < len(def_matches) else len(source)
        l0 = source.count("\n", 0, start_pos) + 1
        l1 = max(l0, source.count("\n", 0, end_pos))
        snippet = source[start_pos:end_pos]
        uid = f"{repo_id}::{file_path}::{name}"
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        symbols.append({
            "symbol_uid": uid,
            "repo_id": repo_id,
            "file_path": file_path,
            "name": name,
            "qualified_name": f"{mod_name}.{name}",
            "kind": kind,
            "line_start": l0,
            "line_end": l1,
            "token_estimate": max(1, _estimate_code_tokens(snippet)),
            "is_exported": is_exp,
        })
        seen_callees: set[tuple[str, str]] = set()
        for cm in _CALL_SITE_RE.finditer(snippet):
            raw_callee = cm.group("callee")
            if raw_callee == name or raw_callee in _CALL_KEYWORDS:
                continue
            dst_name, dst_hint = alias_map.get(raw_callee, (raw_callee, ""))
            key = (dst_name, dst_hint)
            if key not in seen_callees:
                seen_callees.add(key)
                raw_edges.append({
                    "src_symbol_uid": uid,
                    "src_repo_id": repo_id,
                    "src_file_path": file_path,
                    "dst_name": dst_name,
                    "dst_hint": dst_hint,
                    "edge_kind": "calls",
                })

    return symbols, raw_edges, []


def _init_codegraph_schema(conn: sqlite3.Connection, want_wal: bool) -> str:
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON;")
    if want_wal:
        row = cur.execute("PRAGMA journal_mode = WAL;").fetchone()
        cur.execute("PRAGMA synchronous = NORMAL;")
        journal_mode = str(row[0]).lower() if row else "unknown"
    else:
        row = cur.execute("PRAGMA journal_mode;").fetchone()
        journal_mode = str(row[0]).lower() if row else "memory"

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS sync_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS repos (
            repo_id TEXT PRIMARY KEY,
            file_count INTEGER NOT NULL,
            symbol_count INTEGER NOT NULL,
            last_synced_seq INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS files (
            repo_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            language TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            line_count INTEGER NOT NULL,
            token_estimate INTEGER NOT NULL,
            last_synced_seq INTEGER NOT NULL,
            PRIMARY KEY (repo_id, file_path)
        );
        CREATE TABLE IF NOT EXISTS symbols (
            symbol_uid TEXT PRIMARY KEY,
            repo_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            name TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            kind TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            token_estimate INTEGER NOT NULL,
            is_exported INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS edges (
            edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
            src_symbol_uid TEXT NOT NULL,
            src_repo_id TEXT NOT NULL,
            src_file_path TEXT NOT NULL,
            dst_symbol_uid TEXT,
            dst_repo_id TEXT,
            dst_name TEXT NOT NULL,
            dst_hint TEXT NOT NULL,
            edge_kind TEXT NOT NULL,
            is_cross_repo INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
        CREATE INDEX IF NOT EXISTS idx_symbols_repo_file ON symbols(repo_id, file_path);
        CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_symbol_uid);
        CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_symbol_uid);
        CREATE INDEX IF NOT EXISTS idx_edges_cross ON edges(is_cross_repo);
        """
    )
    conn.commit()
    return journal_mode


def _seed_previous_state(conn: sqlite3.Connection, prev: dict[str, Any]) -> None:
    """Hydrate an in-memory SQLite CodeGraph from a previously exported incremental snapshot."""
    if not isinstance(prev, dict):
        raise ValueError("previous_index_state must be a JSON object")
    files_list = prev.get("files", [])
    symbols_list = prev.get("symbols", [])
    edges_list = prev.get("edges", [])
    sync_seq = _req_int(prev.get("sync_seq", 1), "previous_index_state.sync_seq", min_val=0, max_val=10**9)
    if not (isinstance(files_list, list) and isinstance(symbols_list, list) and isinstance(edges_list, list)):
        raise ValueError("previous_index_state must contain lists for files, symbols, and edges")
    if len(files_list) > _MAX_TOTAL_FILES or len(symbols_list) > 5000 or len(edges_list) > 10000:
        raise ValueError("previous_index_state exceeds safety limits")

    cur = conn.cursor()
    cur.execute("INSERT OR REPLACE INTO sync_meta(key, value) VALUES ('sync_seq', ?)", (str(sync_seq),))
    for f in files_list:
        cur.execute(
            """
            INSERT OR REPLACE INTO files
            (repo_id, file_path, language, sha256, byte_size, line_count, token_estimate, last_synced_seq)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _req_str(f.get("repo_id"), "prev.file.repo_id", max_len=64),
                _validate_relative_virtual_path(f.get("file_path")),
                _req_str(f.get("language"), "prev.file.language", max_len=32),
                _req_str(f.get("sha256"), "prev.file.sha256", max_len=64),
                _req_int(f.get("byte_size", 0), "prev.file.byte_size", min_val=0, max_val=_MAX_FILE_BYTES),
                _req_int(f.get("line_count", 0), "prev.file.line_count", min_val=0, max_val=50000),
                _req_int(f.get("token_estimate", 0), "prev.file.token_estimate", min_val=0, max_val=200000),
                sync_seq,
            ),
        )
    for s in symbols_list:
        cur.execute(
            """
            INSERT OR REPLACE INTO symbols
            (symbol_uid, repo_id, file_path, name, qualified_name, kind, line_start, line_end, token_estimate, is_exported)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _req_str(s.get("symbol_uid"), "prev.symbol.symbol_uid", max_len=320),
                _req_str(s.get("repo_id"), "prev.symbol.repo_id", max_len=64),
                _validate_relative_virtual_path(s.get("file_path")),
                _req_str(s.get("name"), "prev.symbol.name", max_len=160),
                _req_str(s.get("qualified_name"), "prev.symbol.qualified_name", max_len=240),
                _req_str(s.get("kind"), "prev.symbol.kind", max_len=32),
                _req_int(s.get("line_start", 1), "prev.symbol.line_start", min_val=1, max_val=50000),
                _req_int(s.get("line_end", 1), "prev.symbol.line_end", min_val=1, max_val=50000),
                _req_int(s.get("token_estimate", 1), "prev.symbol.token_estimate", min_val=0, max_val=200000),
                _req_int(s.get("is_exported", 1), "prev.symbol.is_exported", min_val=0, max_val=1),
            ),
        )
    for e in edges_list:
        cur.execute(
            """
            INSERT INTO edges
            (src_symbol_uid, src_repo_id, src_file_path, dst_symbol_uid, dst_repo_id, dst_name, dst_hint, edge_kind, is_cross_repo)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _req_str(e.get("src_symbol_uid"), "prev.edge.src_symbol_uid", max_len=320),
                _req_str(e.get("src_repo_id"), "prev.edge.src_repo_id", max_len=64),
                _validate_relative_virtual_path(e.get("src_file_path")),
                e.get("dst_symbol_uid") if isinstance(e.get("dst_symbol_uid"), str) else None,
                e.get("dst_repo_id") if isinstance(e.get("dst_repo_id"), str) else None,
                _req_str(e.get("dst_name"), "prev.edge.dst_name", max_len=160),
                _req_str(e.get("dst_hint", ""), "prev.edge.dst_hint", max_len=200, allow_empty=True),
                _req_str(e.get("edge_kind"), "prev.edge.edge_kind", max_len=32),
                _req_int(e.get("is_cross_repo", 0), "prev.edge.is_cross_repo", min_val=0, max_val=1),
            ),
        )
    conn.commit()


def _resolve_edges_in_sqlite(conn: sqlite3.Connection) -> None:
    """Resolve raw symbol call/import/inherit edges across all indexed repositories."""
    cur = conn.cursor()
    symbols_by_name: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in cur.execute(
        "SELECT symbol_uid, repo_id, file_path, name, qualified_name, kind, is_exported FROM symbols"
    ):
        entry = {
            "symbol_uid": row[0],
            "repo_id": row[1],
            "file_path": row[2],
            "name": row[3],
            "qualified_name": row[4],
            "kind": row[5],
            "is_exported": int(row[6]),
        }
        symbols_by_name[entry["name"]].append(entry)

    # Sort deterministically for repeatable resolution
    for lst in symbols_by_name.values():
        lst.sort(key=lambda d: (0 if d["kind"] != "module" else 1, -d["is_exported"], d["repo_id"], d["symbol_uid"]))

    updates: list[tuple[str | None, str | None, int, int]] = []
    edge_rows = list(
        cur.execute(
            "SELECT edge_id, src_symbol_uid, src_repo_id, src_file_path, dst_name, dst_hint, edge_kind FROM edges"
        )
    )
    for edge_id, src_uid, src_repo, src_file, dst_name, dst_hint, edge_kind in edge_rows:
        candidates = symbols_by_name.get(dst_name, [])
        # Prefer non-module definitions for calls/inherits, allow module for imports
        if edge_kind != "imports":
            non_mod = [c for c in candidates if c["kind"] != "module"]
            if non_mod:
                candidates = non_mod
        # Avoid self-edge on the exact same symbol unless no other match exists
        filtered = [c for c in candidates if c["symbol_uid"] != src_uid]
        if filtered:
            candidates = filtered

        best: dict[str, Any] | None = None
        if candidates:
            hint_norm = dst_hint.replace("@", "").replace("-", "_").replace("/", ".").strip(".").lower()
            # 1. Explicit module/repo hint match
            if hint_norm:
                hint_parts = [p for p in hint_norm.split(".") if p]
                scored: list[tuple[int, dict[str, Any]]] = []
                for c in candidates:
                    q_norm = (c["repo_id"] + "." + c["qualified_name"]).replace("-", "_").lower()
                    score = 0
                    if hint_norm in q_norm:
                        score += 10
                    for hp in hint_parts:
                        if hp in q_norm:
                            score += 2
                    if c["repo_id"] != src_repo:
                        score += 1  # Cross-repo import hint preference
                    if score > 0:
                        scored.append((score, c))
                if scored:
                    scored.sort(key=lambda t: (-t[0], t[1]["symbol_uid"]))
                    best = scored[0][1]

            # 2. Same-file symbol (for unhinted local calls)
            if best is None:
                same_file = [c for c in candidates if c["repo_id"] == src_repo and c["file_path"] == src_file]
                if same_file:
                    best = same_file[0]

            # 3. Same-repo exported symbol
            if best is None:
                same_repo = [c for c in candidates if c["repo_id"] == src_repo and c["is_exported"] == 1]
                if same_repo:
                    best = same_repo[0]

            # 4. Cross-repo exported symbol
            if best is None:
                cross_repo = [c for c in candidates if c["repo_id"] != src_repo and c["is_exported"] == 1]
                if cross_repo:
                    best = cross_repo[0]

            # 5. Fallback to first available candidate
            if best is None:
                best = candidates[0]

        if best is not None:
            is_cross = 1 if best["repo_id"] != src_repo else 0
            updates.append((best["symbol_uid"], best["repo_id"], is_cross, int(edge_id)))
        else:
            updates.append((None, None, 0, int(edge_id)))

    cur.executemany(
        "UPDATE edges SET dst_symbol_uid = ?, dst_repo_id = ?, is_cross_repo = ? WHERE edge_id = ?",
        updates,
    )
    conn.commit()


def _load_disk_repos(
    workspace_root_raw: Any,
    repo_paths_raw: Any,
) -> dict[str, dict[str, str]]:
    """Load source files from authorized local repositories strictly confined to workspace_root."""
    root_real = _validate_workspace_root(workspace_root_raw)
    if not isinstance(repo_paths_raw, list) or not repo_paths_raw:
        raise ValueError("repo_paths must be a non-empty list")
    if len(repo_paths_raw) > _MAX_REPOS:
        raise ValueError(f"repo_paths length exceeds maximum {_MAX_REPOS}")

    repos_map: dict[str, dict[str, str]] = {}
    total_files = 0
    for idx, entry in enumerate(repo_paths_raw):
        if isinstance(entry, str):
            raw_p = entry
            resolved_repo = _resolve_confined_path(root_real, raw_p, name=f"repo_paths[{idx}]", must_exist=True)
            repo_id = os.path.basename(resolved_repo)
        elif isinstance(entry, dict):
            raw_p = entry.get("path")
            resolved_repo = _resolve_confined_path(root_real, raw_p, name=f"repo_paths[{idx}].path", must_exist=True)
            repo_id = _req_str(entry.get("repo_id", os.path.basename(resolved_repo)), f"repo_paths[{idx}].repo_id", max_len=64)
        else:
            raise ValueError(f"repo_paths[{idx}] must be a path string or {{repo_id, path}} object")

        if not _REPO_ID_RE.match(repo_id):
            raise ValueError(f"Invalid repo_id {repo_id!r}")
        if not os.path.isdir(resolved_repo):
            raise ValueError(f"Repository path is not a directory: {raw_p!r}")
        if repo_id in repos_map:
            raise ValueError(f"Duplicate repo_id {repo_id!r}")

        repo_files: dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(resolved_repo, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES and not d.startswith("."))
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() not in _SUPPORTED_CODE_EXTENSIONS:
                    continue
                full_path = os.path.join(dirpath, fname)
                if os.path.islink(full_path):
                    link_target = os.path.realpath(full_path)
                    if os.path.commonpath([root_real, link_target]) != root_real:
                        raise ValueError(f"Symlink escape outside workspace_root rejected: {fname!r}")
                    continue
                if len(repo_files) >= _MAX_FILES_PER_REPO or total_files >= _MAX_TOTAL_FILES:
                    raise ValueError(
                        f"Indexed file count exceeds safety cap (max {_MAX_FILES_PER_REPO}/repo, {_MAX_TOTAL_FILES} total)"
                    )
                fsize = os.path.getsize(full_path)
                if fsize > _MAX_FILE_BYTES:
                    continue
                with open(full_path, "r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
                if "\x00" in content:
                    continue
                rel = os.path.relpath(full_path, resolved_repo).replace("\\", "/")
                repo_files[rel] = content
                total_files += 1
        repos_map[repo_id] = repo_files
    return repos_map


def _load_virtual_repos(repos_raw: Any) -> dict[str, dict[str, str]]:
    if not isinstance(repos_raw, list) or not repos_raw:
        raise ValueError("repos must be a non-empty list of {repo_id, files} objects")
    if len(repos_raw) > _MAX_REPOS:
        raise ValueError(f"repos count exceeds maximum {_MAX_REPOS}")

    repos_map: dict[str, dict[str, str]] = {}
    total_files = 0
    for idx, entry in enumerate(repos_raw):
        if not isinstance(entry, dict):
            raise ValueError(f"repos[{idx}] must be a JSON object")
        repo_id = _req_str(entry.get("repo_id"), f"repos[{idx}].repo_id", max_len=64)
        if not _REPO_ID_RE.match(repo_id):
            raise ValueError(f"Invalid repo_id {repo_id!r}; expected ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}$")
        if repo_id in repos_map:
            raise ValueError(f"Duplicate repo_id {repo_id!r}")
        files_obj = entry.get("files")
        if not isinstance(files_obj, dict) or not files_obj:
            raise ValueError(f"repos[{idx}].files must be a non-empty map of path -> source code")
        if len(files_obj) > _MAX_FILES_PER_REPO:
            raise ValueError(f"repos[{idx}].files count exceeds maximum {_MAX_FILES_PER_REPO}")

        norm_files: dict[str, str] = {}
        for raw_path, content in files_obj.items():
            rel_path = _validate_relative_virtual_path(raw_path)
            if not isinstance(content, str):
                raise ValueError(f"File content for {repo_id}/{rel_path} must be a string")
            if len(content.encode("utf-8")) > _MAX_FILE_BYTES:
                raise ValueError(f"File {repo_id}/{rel_path} exceeds maximum size {_MAX_FILE_BYTES} bytes")
            if "\x00" in content:
                raise ValueError(f"File {repo_id}/{rel_path} contains NUL byte")
            total_files += 1
            if total_files > _MAX_TOTAL_FILES:
                raise ValueError(f"Total file count exceeds maximum {_MAX_TOTAL_FILES}")
            norm_files[rel_path] = content
        repos_map[repo_id] = norm_files
    return repos_map


def _compute_blast_radius(
    conn: sqlite3.Connection,
    target_symbol_query: str | None,
    max_depth: int,
) -> dict[str, Any]:
    """Compute cross-repo call chains, blast radius, and coding-agent token savings."""
    cur = conn.cursor()
    sym_rows = list(
        cur.execute(
            "SELECT symbol_uid, repo_id, file_path, name, qualified_name, kind, line_start, line_end, token_estimate, is_exported FROM symbols"
        )
    )
    sym_by_uid: dict[str, dict[str, Any]] = {}
    for r in sym_rows:
        sym_by_uid[r[0]] = {
            "symbol_uid": r[0],
            "repo_id": r[1],
            "file_path": r[2],
            "name": r[3],
            "qualified_name": r[4],
            "kind": r[5],
            "line_start": int(r[6]),
            "line_end": int(r[7]),
            "token_estimate": int(r[8]),
            "is_exported": int(r[9]),
        }

    # Build reverse adjacency map: dst_symbol_uid -> list of (src_symbol_uid, edge_kind, is_cross_repo)
    rev_adj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    cross_in_degree: dict[str, int] = collections.Counter()
    resolved_edges = list(
        cur.execute(
            """
            SELECT src_symbol_uid, src_repo_id, dst_symbol_uid, dst_repo_id, edge_kind, is_cross_repo
            FROM edges
            WHERE dst_symbol_uid IS NOT NULL
            ORDER BY edge_id ASC
            """
        )
    )
    for src_uid, src_repo, dst_uid, dst_repo, kind, is_cross in resolved_edges:
        if src_uid == dst_uid:
            continue
        rev_adj[dst_uid].append({
            "src_symbol_uid": src_uid,
            "src_repo_id": src_repo,
            "edge_kind": kind,
            "is_cross_repo": bool(is_cross),
        })
        if is_cross:
            cross_in_degree[dst_uid] += 1

    # Select target symbol(s)
    target_sym: dict[str, Any] | None = None
    if target_symbol_query is not None:
        if not _SYMBOL_QUERY_RE.match(target_symbol_query):
            raise ValueError(f"Invalid target_symbol syntax: {target_symbol_query!r}")
        if "::" in target_symbol_query:
            target_sym = sym_by_uid.get(target_symbol_query)
        elif ":" in target_symbol_query:
            q_repo, q_name = target_symbol_query.split(":", 1)
            matches = [
                s for s in sym_by_uid.values()
                if s["repo_id"] == q_repo and s["name"] == q_name and s["kind"] != "module"
            ]
            if matches:
                target_sym = sorted(matches, key=lambda d: d["symbol_uid"])[0]
        else:
            matches = [
                s for s in sym_by_uid.values()
                if (s["name"] == target_symbol_query or s["qualified_name"] == target_symbol_query)
                and s["kind"] != "module"
            ]
            if not matches:
                matches = [s for s in sym_by_uid.values() if s["name"] == target_symbol_query]
            if matches:
                matches.sort(key=lambda d: (-cross_in_degree.get(d["symbol_uid"], 0), d["symbol_uid"]))
                target_sym = matches[0]
    else:
        # Auto-select the highest cross-repo fan-in non-module symbol
        non_mod = [s for s in sym_by_uid.values() if s["kind"] != "module"]
        if non_mod:
            non_mod.sort(
                key=lambda d: (
                    -cross_in_degree.get(d["symbol_uid"], 0),
                    -len(rev_adj.get(d["symbol_uid"], [])),
                    d["symbol_uid"],
                )
            )
            target_sym = non_mod[0]

    total_naive_tokens = int(
        cur.execute("SELECT COALESCE(SUM(token_estimate), 0) FROM files").fetchone()[0]
    )

    if target_sym is None:
        return {
            "target_symbol": None,
            "direct_callers": [],
            "transitive_impacted_symbols": [],
            "impacted_repos": [],
            "cross_repo_call_chains": [],
            "blast_radius_files": [],
            "token_economics": {
                "naive_full_repo_read_tokens": total_naive_tokens,
                "codegraph_targeted_tokens": 0,
                "token_savings_tokens": total_naive_tokens,
                "token_savings_pct": 0.0,
            },
        }

    root_uid = target_sym["symbol_uid"]
    visited: set[str] = {root_uid}
    queue: collections.deque[tuple[str, int, list[str]]] = collections.deque([(root_uid, 0, [root_uid])])
    impacted_uids: list[str] = []
    chains: list[list[str]] = []
    direct_callers: list[dict[str, Any]] = []
    traversed_edges = 0

    while queue:
        curr_uid, depth, path = queue.popleft()
        if depth >= max_depth:
            if len(path) > 1:
                chains.append(path)
            continue
        callers = rev_adj.get(curr_uid, [])
        extended = False
        seen_parent_in_step: set[str] = set()
        for edge in callers:
            parent_uid = edge["src_symbol_uid"]
            if parent_uid in seen_parent_in_step:
                continue
            seen_parent_in_step.add(parent_uid)
            parent_sym = sym_by_uid.get(parent_uid)
            if parent_sym is None:
                continue
            if depth == 0:
                direct_callers.append({
                    "symbol_uid": parent_uid,
                    "repo_id": parent_sym["repo_id"],
                    "file_path": parent_sym["file_path"],
                    "name": parent_sym["name"],
                    "edge_kind": edge["edge_kind"],
                    "is_cross_repo": edge["is_cross_repo"],
                })
            if parent_uid not in visited:
                visited.add(parent_uid)
                impacted_uids.append(parent_uid)
                traversed_edges += 1
                queue.append((parent_uid, depth + 1, path + [parent_uid]))
                extended = True
        if not extended and len(path) > 1:
            chains.append(path)

    # Deduplicate and format readable cross-repo call chains
    cross_repo_chains: list[dict[str, Any]] = []
    seen_chain_keys: set[tuple[str, ...]] = set()
    for chain in chains:
        key = tuple(chain)
        if key in seen_chain_keys:
            continue
        seen_chain_keys.add(key)
        chain_repos: list[str] = []
        readable_nodes: list[str] = []
        for uid in chain:
            s = sym_by_uid[uid]
            if not chain_repos or chain_repos[-1] != s["repo_id"]:
                chain_repos.append(s["repo_id"])
            readable_nodes.append(f"{s['repo_id']}:{s['name']}")
        if len(set(chain_repos)) >= 2:
            cross_repo_chains.append({
                "repos_traversed": chain_repos,
                "hops": len(chain) - 1,
                "chain": readable_nodes,
                "symbol_uids": chain,
            })

    cross_repo_chains.sort(key=lambda c: (-len(set(c["repos_traversed"])), -c["hops"], c["chain"]))

    impacted_symbols_detail = [sym_by_uid[uid] for uid in impacted_uids]
    impacted_repos = sorted({target_sym["repo_id"]} | {s["repo_id"] for s in impacted_symbols_detail})
    blast_files = sorted(
        {f"{target_sym['repo_id']}/{target_sym['file_path']}"}
        | {f"{s['repo_id']}/{s['file_path']}" for s in impacted_symbols_detail}
    )

    # Exact coding-agent token savings: targeted symbol slices + compact graph index header vs full files
    # Avoid double-counting module tokens when a function/method slice inside that module is already selected
    selected_syms = [target_sym] + impacted_symbols_detail
    targeted_symbol_tokens = sum(
        s["token_estimate"] for s in selected_syms if s["kind"] != "module"
    )
    if targeted_symbol_tokens == 0:
        targeted_symbol_tokens = sum(s["token_estimate"] for s in selected_syms)
    graph_header_tokens = 12 * max(1, traversed_edges + len(selected_syms))
    codegraph_targeted_tokens = min(total_naive_tokens, targeted_symbol_tokens + graph_header_tokens)
    token_savings_tokens = max(0, total_naive_tokens - codegraph_targeted_tokens)
    token_savings_pct = (
        round((100.0 * token_savings_tokens) / total_naive_tokens, 2)
        if total_naive_tokens > 0
        else 0.0
    )

    return {
        "target_symbol": {
            "symbol_uid": root_uid,
            "repo_id": target_sym["repo_id"],
            "file_path": target_sym["file_path"],
            "name": target_sym["name"],
            "qualified_name": target_sym["qualified_name"],
            "kind": target_sym["kind"],
            "line_start": target_sym["line_start"],
            "line_end": target_sym["line_end"],
        },
        "direct_callers": direct_callers,
        "transitive_impacted_symbols": [
            {
                "symbol_uid": s["symbol_uid"],
                "repo_id": s["repo_id"],
                "file_path": s["file_path"],
                "name": s["name"],
                "kind": s["kind"],
                "line_start": s["line_start"],
                "line_end": s["line_end"],
            }
            for s in impacted_symbols_detail
        ],
        "impacted_repos": impacted_repos,
        "cross_repo_call_chains": cross_repo_chains[:25],
        "blast_radius_files": blast_files,
        "token_economics": {
            "naive_full_repo_read_tokens": total_naive_tokens,
            "codegraph_targeted_tokens": codegraph_targeted_tokens,
            "token_savings_tokens": token_savings_tokens,
            "token_savings_pct": token_savings_pct,
        },
    }


def _export_incremental_state(conn: sqlite3.Connection, sync_seq: int) -> dict[str, Any]:
    cur = conn.cursor()
    files = [
        {
            "repo_id": r[0],
            "file_path": r[1],
            "language": r[2],
            "sha256": r[3],
            "byte_size": int(r[4]),
            "line_count": int(r[5]),
            "token_estimate": int(r[6]),
        }
        for r in cur.execute(
            "SELECT repo_id, file_path, language, sha256, byte_size, line_count, token_estimate FROM files ORDER BY repo_id, file_path"
        )
    ]
    symbols = [
        {
            "symbol_uid": r[0],
            "repo_id": r[1],
            "file_path": r[2],
            "name": r[3],
            "qualified_name": r[4],
            "kind": r[5],
            "line_start": int(r[6]),
            "line_end": int(r[7]),
            "token_estimate": int(r[8]),
            "is_exported": int(r[9]),
        }
        for r in cur.execute(
            "SELECT symbol_uid, repo_id, file_path, name, qualified_name, kind, line_start, line_end, token_estimate, is_exported FROM symbols ORDER BY symbol_uid"
        )
    ]
    edges = [
        {
            "src_symbol_uid": r[0],
            "src_repo_id": r[1],
            "src_file_path": r[2],
            "dst_symbol_uid": r[3],
            "dst_repo_id": r[4],
            "dst_name": r[5],
            "dst_hint": r[6],
            "edge_kind": r[7],
            "is_cross_repo": int(r[8]),
        }
        for r in cur.execute(
            "SELECT src_symbol_uid, src_repo_id, src_file_path, dst_symbol_uid, dst_repo_id, dst_name, dst_hint, edge_kind, is_cross_repo FROM edges ORDER BY edge_id"
        )
    ]
    return {
        "sync_seq": sync_seq,
        "files": files,
        "symbols": symbols,
        "edges": edges,
    }


def _action_sync_multirepo_local_codegraph(params: dict[str, Any]) -> dict[str, Any]:
    has_virtual = "repos" in params and params["repos"] is not None
    has_disk = "repo_paths" in params and params["repo_paths"] is not None
    if has_virtual and has_disk:
        raise ValueError("Specify either inline 'repos' OR local disk 'repo_paths', not both")
    if not has_virtual and not has_disk:
        raise ValueError("Must provide either inline 'repos' or local disk 'repo_paths' (with 'workspace_root')")

    workspace_root_raw = params.get("workspace_root")
    db_path_raw = params.get("db_path")
    target_symbol_raw = params.get("target_symbol")
    target_symbol = (
        _req_str(target_symbol_raw, "target_symbol", max_len=160)
        if target_symbol_raw is not None
        else None
    )
    max_blast_depth = _req_int(
        params.get("max_blast_depth", 6), "max_blast_depth", min_val=1, max_val=_MAX_BLAST_DEPTH
    )
    include_incremental_state = _req_bool(
        params.get("include_incremental_state", False), "include_incremental_state"
    )
    previous_state = params.get("previous_index_state")

    # Enforce strict workspace_root confinement for disk repos or disk SQLite DB
    root_real: str | None = None
    if has_disk:
        if workspace_root_raw is None:
            raise ValueError("workspace_root is mandatory when indexing local disk repo_paths")
        repos_map = _load_disk_repos(workspace_root_raw, params["repo_paths"])
        root_real = _validate_workspace_root(workspace_root_raw)
    else:
        repos_map = _load_virtual_repos(params["repos"])
        if workspace_root_raw is not None:
            root_real = _validate_workspace_root(workspace_root_raw)

    resolved_db_path: str | None = None
    if db_path_raw is not None:
        if root_real is None:
            raise ValueError("workspace_root is mandatory when using a persistent file-backed db_path")
        resolved_db_path = _resolve_confined_path(root_real, db_path_raw, name="db_path", must_exist=False)
        os.makedirs(os.path.dirname(resolved_db_path), exist_ok=True)

    conn = sqlite3.connect(resolved_db_path if resolved_db_path is not None else ":memory:")
    try:
        journal_mode = _init_codegraph_schema(conn, want_wal=(resolved_db_path is not None))
        if previous_state is not None and resolved_db_path is None:
            _seed_previous_state(conn, previous_state)

        cur = conn.cursor()
        seq_row = cur.execute("SELECT value FROM sync_meta WHERE key = 'sync_seq'").fetchone()
        sync_seq = (int(seq_row[0]) + 1) if seq_row else 1
        cur.execute("INSERT OR REPLACE INTO sync_meta(key, value) VALUES ('sync_seq', ?)", (str(sync_seq),))

        # Existing file SHA-256 index
        existing_hashes: dict[tuple[str, str], str] = {
            (r[0], r[1]): r[2] for r in cur.execute("SELECT repo_id, file_path, sha256 FROM files")
        }

        files_indexed = 0
        files_added = 0
        files_updated = 0
        files_skipped_unchanged = 0
        files_deleted = 0
        parse_warnings: list[str] = []
        active_file_keys: set[tuple[str, str]] = set()

        for repo_id in sorted(repos_map.keys()):
            repo_files = repos_map[repo_id]
            for rel_path in sorted(repo_files.keys()):
                content = repo_files[rel_path]
                file_key = (repo_id, rel_path)
                active_file_keys.add(file_key)
                digest = _sha256_text(content)

                if existing_hashes.get(file_key) == digest:
                    files_skipped_unchanged += 1
                    cur.execute(
                        "UPDATE files SET last_synced_seq = ? WHERE repo_id = ? AND file_path = ?",
                        (sync_seq, repo_id, rel_path),
                    )
                    continue

                if file_key in existing_hashes:
                    files_updated += 1
                else:
                    files_added += 1
                files_indexed += 1

                # Clear stale symbols and outgoing edges for this file
                cur.execute("DELETE FROM symbols WHERE repo_id = ? AND file_path = ?", (repo_id, rel_path))
                cur.execute("DELETE FROM edges WHERE src_repo_id = ? AND src_file_path = ?", (repo_id, rel_path))

                lang = _detect_language(rel_path)
                if lang == "python":
                    syms, raw_edges, warns = _extract_python_symbols_and_edges(repo_id, rel_path, content)
                else:
                    syms, raw_edges, warns = _extract_regex_symbols_and_edges(repo_id, rel_path, content, lang)
                parse_warnings.extend(warns)

                cur.execute(
                    """
                    INSERT OR REPLACE INTO files
                    (repo_id, file_path, language, sha256, byte_size, line_count, token_estimate, last_synced_seq)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        repo_id,
                        rel_path,
                        lang,
                        digest,
                        len(content.encode("utf-8")),
                        max(1, len(content.splitlines())),
                        _estimate_code_tokens(content),
                        sync_seq,
                    ),
                )
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO symbols
                    (symbol_uid, repo_id, file_path, name, qualified_name, kind, line_start, line_end, token_estimate, is_exported)
                    VALUES (:symbol_uid, :repo_id, :file_path, :name, :qualified_name, :kind, :line_start, :line_end, :token_estimate, :is_exported)
                    """,
                    syms,
                )
                cur.executemany(
                    """
                    INSERT INTO edges
                    (src_symbol_uid, src_repo_id, src_file_path, dst_symbol_uid, dst_repo_id, dst_name, dst_hint, edge_kind, is_cross_repo)
                    VALUES (:src_symbol_uid, :src_repo_id, :src_file_path, NULL, NULL, :dst_name, :dst_hint, :edge_kind, 0)
                    """,
                    raw_edges,
                )

        # Remove files that were deleted from synced repos
        synced_repo_ids = set(repos_map.keys())
        for old_repo, old_path in list(existing_hashes.keys()):
            if old_repo in synced_repo_ids and (old_repo, old_path) not in active_file_keys:
                cur.execute("DELETE FROM files WHERE repo_id = ? AND file_path = ?", (old_repo, old_path))
                cur.execute("DELETE FROM symbols WHERE repo_id = ? AND file_path = ?", (old_repo, old_path))
                cur.execute("DELETE FROM edges WHERE src_repo_id = ? AND src_file_path = ?", (old_repo, old_path))
                files_deleted += 1

        # Update repo summary rows
        for repo_id in sorted(repos_map.keys()):
            f_cnt = int(cur.execute("SELECT COUNT(*) FROM files WHERE repo_id = ?", (repo_id,)).fetchone()[0])
            s_cnt = int(cur.execute("SELECT COUNT(*) FROM symbols WHERE repo_id = ?", (repo_id,)).fetchone()[0])
            cur.execute(
                "INSERT OR REPLACE INTO repos (repo_id, file_count, symbol_count, last_synced_seq) VALUES (?, ?, ?, ?)",
                (repo_id, f_cnt, s_cnt, sync_seq),
            )
        conn.commit()

        # Re-resolve cross-repo edges whenever graph mutated or first sync
        if files_indexed > 0 or files_deleted > 0 or sync_seq == 1:
            _resolve_edges_in_sqlite(conn)

        # Aggregate graph statistics
        total_repos = int(cur.execute("SELECT COUNT(*) FROM repos").fetchone()[0])
        total_files = int(cur.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        total_symbols = int(cur.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
        total_edges = int(cur.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
        resolved_edges_count = int(
            cur.execute("SELECT COUNT(*) FROM edges WHERE dst_symbol_uid IS NOT NULL").fetchone()[0]
        )
        cross_repo_edges_rows = list(
            cur.execute(
                """
                SELECT src_repo_id, src_symbol_uid, dst_repo_id, dst_symbol_uid, dst_name, edge_kind
                FROM edges
                WHERE is_cross_repo = 1
                ORDER BY src_repo_id, src_symbol_uid, dst_repo_id, dst_symbol_uid
                """
            )
        )
        cross_repo_edges = [
            {
                "src_repo_id": r[0],
                "src_symbol_uid": r[1],
                "dst_repo_id": r[2],
                "dst_symbol_uid": r[3],
                "dst_name": r[4],
                "edge_kind": r[5],
            }
            for r in cross_repo_edges_rows
        ]

        repo_summaries = [
            {
                "repo_id": r[0],
                "file_count": int(r[1]),
                "symbol_count": int(r[2]),
                "last_synced_seq": int(r[3]),
            }
            for r in cur.execute("SELECT repo_id, file_count, symbol_count, last_synced_seq FROM repos ORDER BY repo_id")
        ]

        blast = _compute_blast_radius(conn, target_symbol, max_blast_depth)

        response: dict[str, Any] = {
            "local_zero_cloud": True,
            "storage_mode": "sqlite_file_wal" if resolved_db_path is not None else "sqlite_in_memory",
            "sqlite_journal_mode": journal_mode,
            "sync_seq": sync_seq,
            "delta_sync_summary": {
                "files_indexed": files_indexed,
                "files_added": files_added,
                "files_updated": files_updated,
                "files_skipped_unchanged": files_skipped_unchanged,
                "files_deleted": files_deleted,
            },
            "graph_stats": {
                "repos_count": total_repos,
                "files_count": total_files,
                "symbols_count": total_symbols,
                "edges_count": total_edges,
                "resolved_edges_count": resolved_edges_count,
                "cross_repo_edges_count": len(cross_repo_edges),
            },
            "repos": repo_summaries,
            "cross_repo_edges": cross_repo_edges[:100],
            "blast_radius": blast,
            "token_economics": blast["token_economics"],
            "parse_warnings": parse_warnings,
        }
        if include_incremental_state:
            response["incremental_state"] = _export_incremental_state(conn, sync_seq)
        return response
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Action 4: Non-Vacuous Deterministic Self-Certification Suite
# ---------------------------------------------------------------------------


def _sample_multirepo_fixture(*, modified_web_app: bool = False) -> list[dict[str, Any]]:
    web_banner = (
        "return { status: 'updated-v2', intent };"
        if modified_web_app
        else "return { status: 'live-v1', intent };"
    )
    return [
        {
            "repo_id": "lib-core",
            "files": {
                "dsp/bandpower.py": (
                    "def compute_neural_bandpower(samples, fs_hz):\n"
                    "    energy = sum(v * v for v in samples)\n"
                    "    return energy / max(1.0, float(fs_hz))\n\n"
                    "def normalize_channel(samples):\n"
                    "    peak = max((abs(v) for v in samples), default=1.0)\n"
                    "    return [v / peak for v in samples]\n"
                ),
                "dsp/filters.py": (
                    "def apply_notch_filter(signal, notch_hz=60.0, q_factor=30.0):\n"
                    "    scale = q_factor / (q_factor + notch_hz * 0.01)\n"
                    "    return [x * scale for x in signal]\n\n"
                    "def apply_bandpass_window(signal, low_hz=8.0, high_hz=30.0):\n"
                    "    gain = (high_hz - low_hz) / max(1.0, high_hz)\n"
                    "    out = []\n"
                    "    for idx, val in enumerate(signal):\n"
                    "        weight = 1.0 if idx % 2 == 0 else 0.98\n"
                    "        out.append(val * gain * weight)\n"
                    "    return out\n\n"
                    "def compute_spectral_entropy(spectrum):\n"
                    "    total = sum(abs(x) for x in spectrum) or 1.0\n"
                    "    probs = [abs(x) / total for x in spectrum]\n"
                    "    return sum(-p * (p - 1.0) for p in probs)\n"
                ),
                "dsp/calibration.py": (
                    "def fit_impedance_baseline(channels, reference_kohm=5.0):\n"
                    "    offsets = {}\n"
                    "    for ch_id, kohm in channels.items():\n"
                    "        offsets[ch_id] = round(kohm - reference_kohm, 4)\n"
                    "    return offsets\n\n"
                    "def verify_electrode_contact(offsets, max_drift_kohm=10.0):\n"
                    "    failing = [k for k, v in offsets.items() if abs(v) > max_drift_kohm]\n"
                    "    return {'ok': len(failing) == 0, 'failing': failing}\n"
                ),
            },
        },
        {
            "repo_id": "service-api",
            "files": {
                "pipelines/decoder.py": (
                    "from dsp.bandpower import compute_neural_bandpower\n\n"
                    "def decode_motor_intent(frame, fs_hz=250.0):\n"
                    "    bp = compute_neural_bandpower(frame, fs_hz)\n"
                    "    return {'intent': 'grasp' if bp > 0.5 else 'rest', 'power': bp}\n"
                ),
                "routes/telemetry.py": (
                    "def format_device_heartbeat(device_id, battery_pct, temp_c):\n"
                    "    healthy = battery_pct >= 15.0 and temp_c <= 41.0\n"
                    "    return {'id': device_id, 'battery': battery_pct, 'temp_c': temp_c, 'healthy': healthy}\n\n"
                    "def aggregate_session_metrics(packets):\n"
                    "    latencies = [p.get('latency_ms', 0.0) for p in packets]\n"
                    "    avg = sum(latencies) / max(1, len(latencies))\n"
                    "    dropped = sum(1 for p in packets if p.get('dropped'))\n"
                    "    return {'count': len(packets), 'avg_latency_ms': avg, 'dropped': dropped}\n\n"
                    "def export_audit_log_lines(events):\n"
                    "    rows = []\n"
                    "    for ev in events:\n"
                    "        rows.append(f\"{ev.get('ts', 0)}|{ev.get('kind', 'info')}|{ev.get('msg', '')}\")\n"
                    "    return rows\n"
                ),
                "routes/auth_policy.py": (
                    "def check_session_quota(actor_id, active_streams, max_streams=4):\n"
                    "    allowed = active_streams < max_streams\n"
                    "    return {'actor': actor_id, 'allowed': allowed, 'remaining': max(0, max_streams - active_streams)}\n\n"
                    "def redact_subject_metadata(record):\n"
                    "    safe = {k: v for k, v in record.items() if k not in ('email', 'phone', 'ssn')}\n"
                    "    safe['redacted'] = True\n"
                    "    return safe\n"
                ),
            },
        },
        {
            "repo_id": "web-app",
            "files": {
                "src/bciDashboard.ts": (
                    "import { decode_motor_intent } from '@service-api/pipelines/decoder';\n\n"
                    "export function renderBciDashboard(frame: number[]) {\n"
                    "  const intent = decode_motor_intent(frame, 250.0);\n"
                    f"  {web_banner}\n"
                    "}\n"
                ),
                "src/themePalette.ts": (
                    "export function resolveThemeTokens(mode: string) {\n"
                    "  const dark = mode === 'dark';\n"
                    "  return {\n"
                    "    bg: dark ? '#0b1120' : '#f8fafc',\n"
                    "    fg: dark ? '#e2e8f0' : '#0f172a',\n"
                    "    accent: dark ? '#38bdf8' : '#0284c7',\n"
                    "    border: dark ? '#334155' : '#cbd5e1',\n"
                    "  };\n"
                    "}\n\n"
                    "export function formatLatencyBadge(ms: number) {\n"
                    "  const tone = ms < 20 ? 'ok' : ms < 50 ? 'warn' : 'crit';\n"
                    "  return { label: `${ms.toFixed(1)} ms`, tone };\n"
                    "}\n"
                ),
                "src/exportCsv.ts": (
                    "export function serializeTableRows(headers: string[], rows: string[][]) {\n"
                    "  const lines = [headers.join(',')];\n"
                    "  for (const row of rows) {\n"
                    "    lines.push(row.map((cell) => cell.replace(/,/g, ';')).join(','));\n"
                    "  }\n"
                    "  return lines.join('\\n');\n"
                    "}\n"
                ),
            },
        },
    ]


def run_self_cert() -> dict[str, Any]:
    """Run non-vacuous deterministic physics, HTML/XSS, SQLite WAL, and fail-closed certification."""
    # 1. Transcranial phased-array beamforming: phase correction vs aberrated skull
    sim_nominal = _action_simulate_transcranial_ultrasound_bci({
        "frequency_mhz": 1.0,
        "array_type": "planar_2d",
        "apodization": "hamming",
        "n_elements_x": 10,
        "n_elements_y": 10,
        "pitch_mm": 2.8,
        "skull_thickness_mm": 6.8,
        "skull_aberration_mm": 1.4,
        "focus_z_mm": 42.0,
        "source_surface_pressure_mpa": 0.25,
        "duty_cycle": 0.01,
        "sonication_duration_s": 10.0,
        "grid_z": 40,
        "grid_x": 40,
    })
    bf_nom = sim_nominal["beamforming_comparison"]
    pnp_corr = bf_nom["phase_corrected"]["focal_pnp_mpa"]
    pnp_uncomp = bf_nom["uncompensated"]["focal_pnp_mpa"]
    gain_db = bf_nom["aberration_restoration_gain_db"]
    bci_phase_ok = (
        sim_nominal["educational_engineering_simulation_not_medical_advice"] is True
        and pnp_corr > pnp_uncomp > 0.0
        and gain_db > 1.5
        and bf_nom["phase_corrected"]["fwhm_lateral_mm"] > 0.0
        and bf_nom["phase_corrected"]["fwhm_axial_mm"] > 0.0
        and bf_nom["phase_corrected"]["fwhm_lateral_clipped"] is False
        and bf_nom["phase_corrected"]["focal_shift_mm"] < 8.0
        and bf_nom["phase_corrected"]["sidelobe_to_mainlobe_db"] < 0.0
        and sim_nominal["fda_safety_audit"]["overall_fda_safe"] is True
    )

    # 2. Frequency attenuation monotonicity: 5.0 MHz skull loss strictly exceeds 0.5 MHz
    sim_05 = _action_simulate_transcranial_ultrasound_bci({
        "frequency_mhz": 0.5,
        "skull_thickness_mm": 6.8,
        "skull_aberration_mm": 1.0,
        "focus_z_mm": 45.0,
        "source_surface_pressure_mpa": 0.40,
        "grid_z": 24,
        "grid_x": 24,
    })
    sim_50 = _action_simulate_transcranial_ultrasound_bci({
        "frequency_mhz": 5.0,
        "skull_thickness_mm": 6.8,
        "skull_aberration_mm": 1.0,
        "focus_z_mm": 45.0,
        "source_surface_pressure_mpa": 0.40,
        "grid_z": 24,
        "grid_x": 24,
    })
    loss_05_db = sim_05["transmission_summary"]["skull_one_way_insertion_loss_db"]
    loss_50_db = sim_50["transmission_summary"]["skull_one_way_insertion_loss_db"]
    pnp_05 = sim_05["beamforming_comparison"]["phase_corrected"]["focal_pnp_mpa"]
    pnp_50 = sim_50["beamforming_comparison"]["phase_corrected"]["focal_pnp_mpa"]
    bci_freq_ok = (
        loss_50_db > loss_05_db + 40.0
        and sim_50["transmission_summary"]["skull_two_way_insertion_loss_db"]
        > sim_05["transmission_summary"]["skull_two_way_insertion_loss_db"] + 80.0
        and pnp_05 > pnp_50
    )

    # 3. FDA safety flags unsafe high-pressure / high-duty sonication
    sim_unsafe = _action_simulate_transcranial_ultrasound_bci({
        "frequency_mhz": 0.5,
        "skull_thickness_mm": 6.8,
        "focus_z_mm": 45.0,
        "source_surface_pressure_mpa": 8.0,
        "duty_cycle": 0.50,
        "sonication_duration_s": 30.0,
        "grid_z": 24,
        "grid_x": 24,
    })
    fda_unsafe = sim_unsafe["fda_safety_audit"]
    bci_fda_unsafe_ok = (
        fda_unsafe["mechanical_index"] > _FDA_MI_LIMIT
        and fda_unsafe["mechanical_index_pass"] is False
        and fda_unsafe["ispta_brain_mw_cm2"] > _FDA_ISPTA_MW_CM2_LIMIT
        and fda_unsafe["ispta_pass"] is False
        and fda_unsafe["overall_fda_safe"] is False
        and fda_unsafe["skull_delta_t_c"] > fda_unsafe["brain_delta_t_c"] > 0.0
        and len(fda_unsafe["violations"]) >= 2
    )

    # 4. Zero-CDN offline HTML5 studio + XSS escaping audit
    xss_title = 'fUS Studio <script>alert("xss")</script> & <img src=x onerror=alert(1)>'
    html_res = _action_render_ultrasound_bci_studio_html({
        "title": xss_title,
        "simulation_result": sim_nominal,
    })
    html_doc = html_res["html"]
    html_audit = _audit_html_offline_and_safe(html_doc)
    html_ok = (
        html_res["offline_self_contained"] is True
        and html_res["external_url_count"] == 0
        and html_res["xss_safe_verified"] is True
        and html_audit["offline_self_contained"] is True
        and html_audit["external_url_count"] == 0
        and html_audit["xss_safe_verified"] is True
        and "<script>alert" not in html_doc
        and "<img src=x" not in html_doc
        and "&lt;script&gt;alert" in html_doc
        and 'id="pressure-canvas"' in html_doc
        and 'id="stack-canvas"' in html_doc
        and 'id="mode-select"' in html_doc
        and html_res["educational_engineering_simulation_not_medical_advice"] is True
    )

    # 5 & 6. Local SQLite WAL Multi-Repo CodeGraph: cross-repo blast radius + 2nd incremental delta sync
    with tempfile.TemporaryDirectory(prefix="exocore_codegraph_cert_") as tmpdir:
        db_rel = "graph/codegraph_wal.sqlite3"
        cg_pass1 = _action_sync_multirepo_local_codegraph({
            "workspace_root": tmpdir,
            "db_path": db_rel,
            "repos": _sample_multirepo_fixture(modified_web_app=False),
            "target_symbol": "compute_neural_bandpower",
        })
        cg_pass2 = _action_sync_multirepo_local_codegraph({
            "workspace_root": tmpdir,
            "db_path": db_rel,
            "repos": _sample_multirepo_fixture(modified_web_app=True),
            "target_symbol": "compute_neural_bandpower",
        })

    blast1 = cg_pass1["blast_radius"]
    impacted_repos_1 = blast1["impacted_repos"]
    chains_1 = blast1["cross_repo_call_chains"]
    has_3repo_chain = any(
        len(set(c["repos_traversed"])) == 3 for c in chains_1
    )
    tok_savings_pct = cg_pass1["token_economics"]["token_savings_pct"]

    codegraph_wal_blast_ok = (
        cg_pass1["local_zero_cloud"] is True
        and cg_pass1["sqlite_journal_mode"] == "wal"
        and cg_pass1["delta_sync_summary"]["files_indexed"] == 9
        and cg_pass1["delta_sync_summary"]["files_skipped_unchanged"] == 0
        and cg_pass1["graph_stats"]["cross_repo_edges_count"] >= 2
        and impacted_repos_1 == ["lib-core", "service-api", "web-app"]
        and has_3repo_chain
        and tok_savings_pct >= 40.0
    )

    codegraph_incremental_ok = (
        cg_pass2["sqlite_journal_mode"] == "wal"
        and cg_pass2["sync_seq"] == 2
        and cg_pass2["delta_sync_summary"]["files_indexed"] == 1
        and cg_pass2["delta_sync_summary"]["files_updated"] == 1
        and cg_pass2["delta_sync_summary"]["files_skipped_unchanged"] == 8
        and cg_pass2["blast_radius"]["impacted_repos"] == ["lib-core", "service-api", "web-app"]
    )

    # 7. Fail-closed adversarial input guards
    adv_payloads: list[Any] = [
        {"action": "simulate_transcranial_ultrasound_bci", "params": {"frequency_mhz": float("nan")}},
        {"action": "simulate_transcranial_ultrasound_bci", "params": {"skull_thickness_mm": float("inf")}},
        {"action": "simulate_transcranial_ultrasound_bci", "params": {"frequency_mhz": True}},
        {"action": "simulate_transcranial_ultrasound_bci", "params": {"n_elements_x": True}},
        {"action": "simulate_transcranial_ultrasound_bci", "params": {"n_elements_x": 1_000_000}},
        {"action": "simulate_transcranial_ultrasound_bci", "params": {"grid_z": 10_000}},
        {
            "action": "sync_multirepo_local_codegraph",
            "params": {"repo_paths": ["../../etc/passwd"]},
        },
        {
            "action": "sync_multirepo_local_codegraph",
            "params": {"workspace_root": "/etc", "repo_paths": ["passwd"]},
        },
        {
            "action": "sync_multirepo_local_codegraph",
            "params": {"repos": [{"repo_id": "r1", "files": {"../escape.py": "x = 1"}}]},
        },
        {"action": "unknown_action_xyz", "params": {}},
        {"action": 123, "params": {}},
    ]
    adv_all_rejected = all(dispatch(p).get("ok") is False for p in adv_payloads)

    checks = {
        "bci_phase_correction_improves_focus": bci_phase_ok,
        "bci_frequency_attenuation_monotonic": bci_freq_ok,
        "bci_fda_safety_flags_unsafe_pressure": bci_fda_unsafe_ok,
        "bci_offline_html_zero_cdn_and_xss_escaped": html_ok,
        "codegraph_sqlite_wal_multirepo_blast_radius": codegraph_wal_blast_ok,
        "codegraph_incremental_sha256_delta_sync": codegraph_incremental_ok,
        "fail_closed_adversarial_guards": adv_all_rejected,
    }
    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_passed = checks_passed == checks_total

    cert_body = {
        "engine_id": ENGINE_ID,
        "engine_version": ENGINE_VERSION,
        "pack_id": PACK_ID,
        "requires_scipy": REQUIRES_SCIPY,
        "passed": all_passed,
        "all_passed": all_passed,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "metrics": {
            "nominal_focal_pnp_uncomp_mpa": pnp_uncomp,
            "nominal_focal_pnp_corrected_mpa": pnp_corr,
            "aberration_restoration_gain_db": gain_db,
            "skull_one_way_loss_0_5mhz_db": loss_05_db,
            "skull_one_way_loss_5_0mhz_db": loss_50_db,
            "unsafe_probe_mi": fda_unsafe["mechanical_index"],
            "unsafe_probe_ispta_mw_cm2": fda_unsafe["ispta_brain_mw_cm2"],
            "unsafe_probe_skull_vs_brain_dt_c": [
                fda_unsafe["skull_delta_t_c"],
                fda_unsafe["brain_delta_t_c"],
            ],
            "html_byte_length": html_res["html_byte_length"],
            "html_external_url_count": html_res["external_url_count"],
            "codegraph_journal_mode": cg_pass1["sqlite_journal_mode"],
            "codegraph_cross_repo_edges": cg_pass1["graph_stats"]["cross_repo_edges_count"],
            "codegraph_impacted_repos": impacted_repos_1,
            "codegraph_pass2_indexed_vs_skipped": [
                cg_pass2["delta_sync_summary"]["files_indexed"],
                cg_pass2["delta_sync_summary"]["files_skipped_unchanged"],
            ],
            "codegraph_token_savings_pct": tok_savings_pct,
            "adversarial_cases_rejected": len(adv_payloads),
        },
    }
    cert_body["receipt_sha256"] = _sha256_json(cert_body)
    return cert_body


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatch
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "ExoCore Pack-16 engine combining (1) 3D Transcranial Functional Ultrasound (fUS) BCI "
            "Phased-Array Beamforming Simulator over a multilayer scalp/skull/diploe/CSF/brain "
            "acoustic stack with time-reversal aberration correction and FDA acoustic/Pennes bioheat "
            "safety audit, (2) zero-CDN XSS-escaped offline HTML5 Canvas Studio renderer, and "
            "(3) 100% local zero-cloud SQLite WAL Multi-Repo Shared CodeGraph with SHA-256 "
            "incremental delta sync, cross-repo blast radius, and coding-agent token savings."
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
                        "frequency_mhz": {"type": "number"},
                        "array_type": {"type": "string", "enum": sorted(_ARRAY_TYPES)},
                        "apodization": {"type": "string", "enum": sorted(_APODIZATION_MODES)},
                        "n_elements_x": {"type": "integer"},
                        "n_elements_y": {"type": "integer"},
                        "pitch_mm": {"type": "number"},
                        "skull_thickness_mm": {"type": "number"},
                        "skull_aberration_mm": {"type": "number"},
                        "incidence_angle_deg": {"type": "number"},
                        "focus_x_mm": {"type": "number"},
                        "focus_y_mm": {"type": "number"},
                        "focus_z_mm": {"type": "number"},
                        "source_surface_pressure_mpa": {"type": "number"},
                        "duty_cycle": {"type": "number"},
                        "sonication_duration_s": {"type": "number"},
                        "grid_z": {"type": "integer"},
                        "grid_x": {"type": "integer"},
                        "title": {"type": "string"},
                        "subtitle": {"type": "string"},
                        "default_colormap": {"type": "string", "enum": sorted(_COLORMAPS)},
                        "default_mode": {"type": "string", "enum": sorted(_VIEW_MODES)},
                        "simulation_result": {"type": "object"},
                        "simulation_params": {"type": "object"},
                        "repos": {"type": "array", "items": {"type": "object"}},
                        "repo_paths": {
                            "type": "array",
                            "items": {
                                "anyOf": [
                                    {"type": "string"},
                                    {
                                        "type": "object",
                                        "properties": {
                                            "repo_id": {"type": "string"},
                                            "path": {"type": "string"},
                                        },
                                        "required": ["path"],
                                    },
                                ]
                            },
                        },
                        "workspace_root": {"type": "string"},
                        "db_path": {"type": "string"},
                        "target_symbol": {"type": "string"},
                        "max_blast_depth": {"type": "integer"},
                        "include_incremental_state": {"type": "boolean"},
                        "previous_index_state": {"type": "object"},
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
    if action == "simulate_transcranial_ultrasound_bci":
        return _action_simulate_transcranial_ultrasound_bci(params)
    if action == "render_ultrasound_bci_studio_html":
        return _action_render_ultrasound_bci_studio_html(params)
    if action == "sync_multirepo_local_codegraph":
        return _action_sync_multirepo_local_codegraph(params)
    raise ValueError(f"Unhandled action {action!r}")


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore domain-engine dispatcher."""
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

        raw_result = _execute(action, params)
        result = _sanitize_output(raw_result)
        digest = _sha256_json(result)
        envelope = {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "owner_sovereign": True,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
            "receipt_sha256": digest,
        }
        # Final strict RFC-8259 finite-JSON gate
        json.dumps(envelope, allow_nan=False)
        return envelope
    except (
        ValueError,
        TypeError,
        KeyError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
        OSError,
        sqlite3.Error,
        np.linalg.LinAlgError,
    ) as error:
        return {
            "ok": False,
            "error": str(error),
            "owner_sovereign": True,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
        }


__all__ = [
    "ENGINE_ID",
    "ENGINE_VERSION",
    "PACK_ID",
    "REQUIRES_SCIPY",
    "OPENAI_TOOL_SCHEMA",
    "run_self_cert",
    "dispatch",
]
