"""ExoCore Wave-108 Pack 10: UI Design Taste, Motion Engineering & Modern Web Guidance Engine.

Clean-room pure Python 3.13+ stdlib + NumPy deterministic engine unifying four
frontend engineering pillars:
  1. `audit_llm_ui_smells_and_polish`: Real `html.parser.HTMLParser` DOM tree builder
     + deterministic CSS/copy analyzer detecting 36 cataloged LLM UI Smells across
     5 categories (Visual Cliches, Structural/Layout, Typography & WCAG 2.1 Color
     Hygiene, Copy Cliches, Motion & Performance), scoring 0..100, and optionally
     emitting a deterministic polished HTML/CSS patch with verified before/after delta.
  2. `synthesize_motion_and_spring_physics`: Exact continuous-time analytical + RK4
     damped harmonic oscillator solver (m*x'' + c*x' + k*(x-1) = 0), damping ratio
     zeta, overshoot %, 2% settling time, RDP-simplified CSS `linear(...)` easing,
     pure-NumPy Nelder-Mead `cubic-bezier(x1, y1, x2, y2)` fit, and 60fps GPU
     compositor CSS purity audit.
  3. `compile_design_md_and_tokens`: Compiles machine-readable `DESIGN.md`, CSS
     custom properties (`tokens.css`), and W3C Design Tokens JSON (`tokens.json`)
     across 6 clean-room art-direction presets using exact sRGB <-> Linear RGB <->
     CIE XYZ <-> OKLab <-> OKLCH color math, gamut-mapped 11-step ramps, WCAG 2.1
     AA/AAA contrast verification, fluid `clamp()` type scale, and DO / DO NOT
     agent guardrails.
  4. `scan_modern_web_guidance`: Deterministic scanner for 20 outdated legacy HTML,
     CSS, and JS patterns mapped to Baseline modern browser native replacements with
     code snippets and estimated byte savings.
  5. `render_taste_specimen_canvas`: Offline zero-CDN, XSS-escaped interactive HTML5
     Design & Motion Specimen Canvas with live OKLCH swatch inspector + WCAG badges,
     fluid typography specimen, interactive HTML5 Canvas spring playground, multi-
     viewport previewer (375px / 768px / 1280px), and before/after smell score card.
  6. `self_cert`: Non-vacuous deterministic certification across all 5 actions.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import math
import re
from html.parser import HTMLParser
from typing import Any

import numpy as np

ENGINE_ID = "ui_design_taste_motion_modernweb"
_ACTIONS: tuple[str, ...] = (
    "audit_llm_ui_smells_and_polish",
    "synthesize_motion_and_spring_physics",
    "compile_design_md_and_tokens",
    "scan_modern_web_guidance",
    "render_taste_specimen_canvas",
    "self_cert",
)

_MAX_JSON_DEPTH = 24
_MAX_JSON_NODES = 25000
_MAX_INPUT_CHARS = 500_000

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_HEX_INLINE_RE = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_RGB_FUNC_RE = re.compile(
    r"rgba?\(\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})(?:\s*[,/]\s*([0-9.]+%?))?\s*\)",
    re.IGNORECASE,
)
_EXTERNAL_URL_RE = re.compile(
    r"(?:https?://|//cdn\.|unpkg\.com|fonts\.googleapis\.com|cdnjs\.cloudflare\.com"
    r"|jsdelivr\.net|<script\s+[^>]*src\s*=|<link\s+[^>]*href\s*=)",
    re.IGNORECASE,
)
_UNSAFE_HTML_INJECTION_RE = re.compile(
    r"(?:<\s*/?\s*script\b|javascript\s*:|vbscript\s*:|data\s*:\s*text/html"
    r"|<\s*(?:iframe|object|embed|applet)\b|\bsrcdoc\s*="
    r"|\bon(?:click|dblclick|load|error|mouseover|mouseout|mouseenter|mouseleave"
    r"|focus|blur|input|change|submit|keydown|keyup|keypress|animationstart)\s*=)",
    re.IGNORECASE,
)
_UNSAFE_CSS_RE = re.compile(
    r"(?:@import\b|url\(\s*['\"]?\s*(?:https?:|//|javascript:|data:text/html)"
    r"|expression\s*\(|-moz-binding\s*:|behavior\s*:|<\s*/?\s*(?:style|script)\b)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Strict JSON Validation, Canonical Digest & Sanitization
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any) -> None:
    """Bounded iterative validator rejecting NaN/Inf, cycles, oversized trees, and non-JSON types."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    remaining = _MAX_JSON_NODES
    total_chars = _MAX_INPUT_CHARS * 2
    while stack:
        item, depth = stack.pop()
        remaining -= 1
        if remaining < 0 or depth > _MAX_JSON_DEPTH:
            raise ValueError("Payload exceeds maximum structural depth or node count")
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, int):
            if abs(item) > (1 << 100):
                raise ValueError("Integer magnitude exceeds safe JSON limit")
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN or Inf) is not permitted")
            continue
        if isinstance(item, str):
            if len(item) > _MAX_INPUT_CHARS:
                raise ValueError("String input exceeds maximum length limit")
            total_chars -= len(item)
            if total_chars < 0:
                raise ValueError("Total payload text exceeds maximum budget")
            continue
        if isinstance(item, list):
            if len(item) > remaining:
                raise ValueError("List exceeds node budget")
            for elem in item:
                stack.append((elem, depth + 1))
            continue
        if isinstance(item, dict):
            if len(item) > remaining:
                raise ValueError("Object exceeds node budget")
            for k, v in item.items():
                if not isinstance(k, str):
                    raise ValueError("JSON object keys must be strings")
                total_chars -= len(k)
                if total_chars < 0:
                    raise ValueError("Total payload text exceeds maximum budget")
                stack.append((v, depth + 1))
            continue
        raise ValueError(f"Unsupported non-JSON value type: {type(item).__name__}")


def _sanitize_json(value: Any) -> Any:
    """Convert NumPy scalars/arrays to strict finite native JSON primitives."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Computed non-finite float cannot be serialized")
        return fval
    if isinstance(value, np.ndarray):
        return [_sanitize_json(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    raise TypeError(f"Cannot sanitize value of type {type(value).__name__}")


def _require_number(
    params: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in params:
        val = default
    else:
        raw = params[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Parameter '{key}' must be a finite number")
        val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Parameter '{key}' must be finite")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"Parameter '{key}' must be strictly positive")
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter '{key}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter '{key}' must be <= {max_val}")
    return val


def _require_int(
    params: dict[str, Any],
    key: str,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if key not in params:
        val = default
    else:
        raw = params[key]
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"Parameter '{key}' must be an integer")
        val = raw
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter '{key}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter '{key}' must be <= {max_val}")
    return val


def _require_bool(params: dict[str, Any], key: str, default: bool) -> bool:
    if key not in params:
        return default
    raw = params[key]
    if not isinstance(raw, bool):
        raise ValueError(f"Parameter '{key}' must be a boolean")
    return raw


def _require_str(
    params: dict[str, Any],
    key: str,
    default: str = "",
    *,
    required: bool = False,
    allow_empty: bool = True,
) -> str:
    if key not in params:
        if required:
            raise ValueError(f"Missing required string parameter '{key}'")
        return default
    raw = params[key]
    if not isinstance(raw, str):
        raise ValueError(f"Parameter '{key}' must be a string")
    if not allow_empty and not raw.strip():
        raise ValueError(f"Parameter '{key}' must be a non-empty string")
    return raw


# ---------------------------------------------------------------------------
# Color Science Engine: sRGB <-> Linear RGB <-> CIE XYZ <-> OKLab <-> OKLCH
# & WCAG 2.1 Relative Luminance / Contrast Ratio Solver (Pure NumPy)
# ---------------------------------------------------------------------------

_NAMED_CSS_COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
    "gray": "#808080",
    "grey": "#808080",
    "darkgray": "#a9a9a9",
    "darkgrey": "#a9a9a9",
    "lightgray": "#d3d3d3",
    "lightgrey": "#d3d3d3",
    "silver": "#c0c0c0",
    "red": "#ff0000",
    "blue": "#0000ff",
    "green": "#008000",
    "purple": "#800080",
    "indigo": "#4b0082",
    "violet": "#ee82ee",
    "magenta": "#ff00ff",
    "cyan": "#00ffff",
    "yellow": "#ffff00",
    "orange": "#ffa500",
    "pink": "#ffc0cb",
    "navy": "#000080",
    "teal": "#008080",
    "slate": "#64748b",
}

# IEC 61966-2-1 sRGB (D65) <-> CIE XYZ matrices
_M_LINRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_M_XYZ_TO_LINRGB = np.linalg.inv(_M_LINRGB_TO_XYZ)

# Canonical OKLab D65 cone response (LMS) and cube-root LMS -> OKLab matrices
_M_LINRGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M_XYZ_TO_LMS = _M_LINRGB_TO_LMS @ _M_XYZ_TO_LINRGB
_M_LMS_TO_XYZ = np.linalg.inv(_M_XYZ_TO_LMS)

_M_LMSP_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_M_OKLAB_TO_LMSP = np.linalg.inv(_M_LMSP_TO_OKLAB)


def _normalize_hex(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned in _NAMED_CSS_COLORS:
        return _NAMED_CSS_COLORS[cleaned]
    if not _HEX_COLOR_RE.match(cleaned):
        raise ValueError(f"Invalid hex color: {raw!r}")
    if len(cleaned) == 4:
        return "#" + "".join(ch * 2 for ch in cleaned[1:])
    return cleaned


def _parse_css_color_to_hex(raw: str) -> str | None:
    if not raw:
        return None
    s = raw.strip().lower().rstrip("!important").strip()
    if s in _NAMED_CSS_COLORS:
        return _NAMED_CSS_COLORS[s]
    if _HEX_COLOR_RE.match(s):
        return _normalize_hex(s)
    m = _RGB_FUNC_RE.match(s)
    if m:
        r = min(255, max(0, int(m.group(1))))
        g = min(255, max(0, int(m.group(2))))
        b = min(255, max(0, int(m.group(3))))
        return f"#{r:02x}{g:02x}{b:02x}"
    return None


def _hex_to_srgb(hex_color: str) -> np.ndarray:
    h = _normalize_hex(hex_color)
    return np.array(
        [int(h[1:3], 16) / 255.0, int(h[3:5], 16) / 255.0, int(h[5:7], 16) / 255.0],
        dtype=np.float64,
    )


def _srgb_to_hex(srgb: np.ndarray) -> str:
    clipped = np.clip(srgb, 0.0, 1.0)
    r, g, b = (int(round(float(c) * 255.0)) for c in clipped)
    return f"#{r:02x}{g:02x}{b:02x}"


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    clipped = np.clip(lin, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    )


def _srgb_to_xyz(srgb: np.ndarray) -> np.ndarray:
    return _M_LINRGB_TO_XYZ @ _srgb_to_linear(srgb)


def _xyz_to_srgb(xyz: np.ndarray) -> np.ndarray:
    return _linear_to_srgb(_M_XYZ_TO_LINRGB @ xyz)


def _srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    xyz = _srgb_to_xyz(srgb)
    lms = _M_XYZ_TO_LMS @ xyz
    lms_c = np.cbrt(lms)
    return _M_LMSP_TO_OKLAB @ lms_c


def _oklab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    lms_c = _M_OKLAB_TO_LMSP @ lab
    lms = lms_c * lms_c * lms_c
    xyz = _M_LMS_TO_XYZ @ lms
    return _M_XYZ_TO_LINRGB @ xyz


def _oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    return _linear_to_srgb(_oklab_to_linear_srgb(lab))


def _srgb_to_oklch(srgb: np.ndarray) -> tuple[float, float, float]:
    lab = _srgb_to_oklab(srgb)
    l_val, a_val, b_val = float(lab[0]), float(lab[1]), float(lab[2])
    c_val = math.hypot(a_val, b_val)
    h_deg = 0.0 if c_val < 1e-12 else (math.degrees(math.atan2(b_val, a_val)) % 360.0)
    return (l_val, c_val, h_deg)


def _oklch_to_oklab(l_val: float, c_val: float, h_deg: float) -> np.ndarray:
    rad = math.radians(h_deg)
    return np.array([l_val, c_val * math.cos(rad), c_val * math.sin(rad)], dtype=np.float64)


def _oklch_to_linear_srgb(l_val: float, c_val: float, h_deg: float) -> np.ndarray:
    return _oklab_to_linear_srgb(_oklch_to_oklab(l_val, c_val, h_deg))


def _oklch_in_srgb_gamut(l_val: float, c_val: float, h_deg: float, eps: float = 1e-6) -> bool:
    lin = _oklch_to_linear_srgb(l_val, c_val, h_deg)
    return bool(np.all(lin >= -eps) and np.all(lin <= 1.0 + eps))


def _oklch_gamut_map_srgb(l_val: float, c_val: float, h_deg: float) -> tuple[np.ndarray, float]:
    """Preserve perceptual lightness L and hue h while bisecting chroma C into exact sRGB gamut."""
    l_clamped = min(1.0, max(0.0, l_val))
    c_target = max(0.0, c_val)
    if l_clamped <= 0.0 or l_clamped >= 1.0 or c_target <= 1e-9:
        lab = _oklch_to_oklab(l_clamped, 0.0, h_deg)
        return _oklab_to_srgb(lab), 0.0
    if _oklch_in_srgb_gamut(l_clamped, c_target, h_deg):
        return _oklab_to_srgb(_oklch_to_oklab(l_clamped, c_target, h_deg)), c_target
    lo, hi = 0.0, c_target
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if _oklch_in_srgb_gamut(l_clamped, mid, h_deg):
            lo = mid
        else:
            hi = mid
    return _oklab_to_srgb(_oklch_to_oklab(l_clamped, lo, h_deg)), lo


def _oklch_css_str(l_val: float, c_val: float, h_deg: float) -> str:
    return f"oklch({l_val * 100.0:.2f}% {c_val:.4f} {h_deg:.1f})"


def _relative_luminance(hex_color: str) -> float:
    lin = _srgb_to_linear(_hex_to_srgb(hex_color))
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def _wcag_contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _wcag_grade(ratio: float) -> str:
    if ratio >= 7.0:
        return "AAA"
    if ratio >= 4.5:
        return "AA"
    if ratio >= 3.0:
        return "AA-Large"
    return "FAIL"


def _solve_wcag_foreground(
    seed_l: float,
    seed_c: float,
    seed_h: float,
    bg_hex: str,
    min_ratio: float,
) -> tuple[str, tuple[float, float, float], float]:
    """Bisect OKLCH lightness away from bg_hex luminance until WCAG contrast >= min_ratio."""
    srgb_init, c_init = _oklch_gamut_map_srgb(seed_l, seed_c, seed_h)
    hex_init = _srgb_to_hex(srgb_init)
    ratio_init = _wcag_contrast_ratio(hex_init, bg_hex)
    if ratio_init >= min_ratio:
        l_f, c_f, h_f = _srgb_to_oklch(_hex_to_srgb(hex_init))
        return hex_init, (l_f, c_f, h_f), ratio_init

    bg_lum = _relative_luminance(bg_hex)
    dark_ratio = _wcag_contrast_ratio("#000000", bg_hex)
    light_ratio = _wcag_contrast_ratio("#ffffff", bg_hex)
    go_darker = dark_ratio >= light_ratio if bg_lum > 0.179 else False
    if go_darker and dark_ratio < min_ratio and light_ratio >= min_ratio:
        go_darker = False
    if not go_darker and light_ratio < min_ratio and dark_ratio >= min_ratio:
        go_darker = True

    lo_l, hi_l = (0.0, seed_l) if go_darker else (seed_l, 1.0)
    best_hex = "#000000" if go_darker else "#ffffff"
    best_ratio = _wcag_contrast_ratio(best_hex, bg_hex)

    for _ in range(28):
        mid_l = 0.5 * (lo_l + hi_l)
        cand_srgb, _ = _oklch_gamut_map_srgb(mid_l, seed_c, seed_h)
        cand_hex = _srgb_to_hex(cand_srgb)
        cand_ratio = _wcag_contrast_ratio(cand_hex, bg_hex)
        if cand_ratio >= min_ratio:
            best_hex = cand_hex
            best_ratio = cand_ratio
            if go_darker:
                lo_l = mid_l  # stay as close to seed_l as possible while passing
            else:
                hi_l = mid_l
        else:
            if go_darker:
                hi_l = mid_l
            else:
                lo_l = mid_l

    l_f, c_f, h_f = _srgb_to_oklch(_hex_to_srgb(best_hex))
    return best_hex, (l_f, c_f, h_f), best_ratio


# ---------------------------------------------------------------------------
# Action 1: `audit_llm_ui_smells_and_polish` (Real HTMLParser DOM + 36 Smells)
# ---------------------------------------------------------------------------

_VOID_TAGS: frozenset[str] = frozenset(
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
)

_CARD_CLASS_RE = re.compile(
    r"(?:^|[\s_-])(?:card|bento|feature-box|metric-box|pricing-tier|tile|panel)(?:$|[\s_-])",
    re.IGNORECASE,
)

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u27BF"
    "]+"
)

_SPARKLE_ROCKET_RE = re.compile(
    r"(?:✨|🚀|⚡|🪄|🔥|💎|lucide-sparkles|icon-sparkle|sparkle-icon|rocket-icon)",
    re.IGNORECASE,
)

_PURPLE_HEX_RE = re.compile(
    r"#(?:6366f1|8b5cf6|a855f7|7c3aed|9333ea|4f46e5|c084fc|818cf8|6d28d9|5b21b6)\b",
    re.IGNORECASE,
)
_PURPLE_TW_RE = re.compile(
    r"\b(?:from|via|to)-(?:indigo|purple|violet|fuchsia)-\d{2,3}\b",
    re.IGNORECASE,
)

_NUMBERED_EYEBROW_RE = re.compile(
    r"(?:^|\s)(?:0[1-9]\s*(?://|—|--|/|·|\.)|\[0[1-9]\]|STEP\s+0[1-9]\s*//)",
    re.IGNORECASE,
)

_BUZZWORD_SUPERCHARGE_RE = re.compile(
    r"\b(?:supercharge|unleash|elevate|revolutionize|skyrocket|turbocharge|empower(?:ing)?)\b",
    re.IGNORECASE,
)
_BUZZWORD_SEAMLESS_RE = re.compile(
    r"\b(?:seamless(?:ly)?|game-chang(?:ing|er)|next-gen(?:eration)?|cutting-edge"
    r"|world-class|frictionless|blazing-fast|holistic)\b",
    re.IGNORECASE,
)
_BUZZWORD_AI_SPAM_RE = re.compile(
    r"\b(?:ai-powered|powered by ai|unlock the power|harness the power"
    r"|reimagine the future|built for the future)\b",
    re.IGNORECASE,
)
_BUZZWORD_CRAFTED_RE = re.compile(
    r"\b(?:crafted with precision|delightful experience|everything you need"
    r"|to the next level|transform the way you|all-in-one platform)\b",
    re.IGNORECASE,
)
_VAGUE_CTA_RE = re.compile(
    r"^\s*(?:learn more|get started(?: today| now)?|click here|read more|explore now|discover more)[!.\s]*$",
    re.IGNORECASE,
)

_LAYOUT_THRASH_PROPS: frozenset[str] = frozenset(
    {
        "width", "height", "top", "left", "right", "bottom",
        "margin", "margin-top", "margin-right", "margin-bottom", "margin-left",
        "padding", "padding-top", "padding-right", "padding-bottom", "padding-left",
        "font-size", "border-width", "line-height", "gap", "flex-basis", "all",
    }
)
_PAINT_PROPS: frozenset[str] = frozenset(
    {
        "background", "background-color", "color", "border-color",
        "box-shadow", "border-radius", "outline-color", "fill", "stroke",
    }
)
_COMPOSITOR_SAFE_PROPS: frozenset[str] = frozenset(
    {"transform", "opacity", "clip-path", "filter", "translate", "scale", "rotate"}
)

_SEVERITY_PENALTY: dict[str, float] = {
    "CRITICAL": 12.0,
    "HIGH": 8.0,
    "MEDIUM": 5.0,
    "LOW": 3.0,
}

# Canonical 36-item LLM UI Smell Catalog (10 + 8 + 8 + 6 + 4 = 36)
_SMELL_CATALOG_36: tuple[dict[str, str], ...] = (
    # Visual Cliches (10)
    {"id": "VISUAL_01_BLINKING_STATUS_DOT", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Blinking/pulsing decorative status dot",
     "remediation": "Replace animated pulsing dots with static semantic status labels or subtle solid indicators."},
    {"id": "VISUAL_02_GLOWING_RADIAL_ORBS", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Glowing radial background orbs or ambient blobs",
     "remediation": "Remove blurred decorative radial blobs and establish hierarchy via clean surface tonal steps."},
    {"id": "VISUAL_03_PURPLE_INDIGO_GRADIENT", "category": "visual_cliches", "severity": "HIGH",
     "title": "Default purple/indigo/violet AI gradient cliche",
     "remediation": "Replace generic indigo-purple gradients with a calibrated OKLCH brand accent on quiet neutral surfaces."},
    {"id": "VISUAL_04_GRADIENT_CLIPPED_HEADLINE", "category": "visual_cliches", "severity": "HIGH",
     "title": "Gradient-clipped headline text",
     "remediation": "Render display headlines in solid high-contrast primary ink (>= 7:1 WCAG AAA) for crisp legibility."},
    {"id": "VISUAL_05_FROSTED_GLASS_OVERUSE", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Excessive frosted-glass backdrop-filter blur overuse",
     "remediation": "Limit backdrop-filter to sticky overlays/modals and use opaque stepped surfaces for content cards."},
    {"id": "VISUAL_06_GRATUITOUS_GLOW_CARDS", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Gratuitous colored drop-shadow or neon glow cards",
     "remediation": "Use subtle 1px hairline borders and restrained low-opacity elevation shadows."},
    {"id": "VISUAL_07_NEON_RAINBOW_BORDER", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Rainbow or neon glowing border decoration",
     "remediation": "Use 1px neutral structural borders with a single purposeful focus/active accent."},
    {"id": "VISUAL_08_HARSH_PURE_BLACK_WHITE", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Harsh pure #000000 background with pure #ffffff text and no surface steps",
     "remediation": "Use deep stepped dark neutrals (e.g. L=14% canvas, L=19% surface) with soft off-white ink (L=95%)."},
    {"id": "VISUAL_09_EMOJI_STUFFED_HEADINGS_NAV", "category": "visual_cliches", "severity": "MEDIUM",
     "title": "Emoji-stuffed headings or navigation links",
     "remediation": "Strip decorative emojis from headings and navigation; use clean typography or minimal 16px SVG glyphs."},
    {"id": "VISUAL_10_DECORATIVE_SPARKLE_ROCKET", "category": "visual_cliches", "severity": "LOW",
     "title": "Decorative sparkle/rocket/magic AI icon tropes",
     "remediation": "Remove sparkle/rocket clichés and communicate capability with concrete labels and data."},
    # Structural / Layout Smells (8)
    {"id": "STRUCT_01_NESTED_CARDS", "category": "structural_layout", "severity": "HIGH",
     "title": "Cards nested inside cards in DOM hierarchy",
     "remediation": "Flatten card hierarchy: use whitespace, hairline dividers, or subtle surface fills inside a parent card."},
    {"id": "STRUCT_02_SYMMETRICAL_3COL_BENTO", "category": "structural_layout", "severity": "LOW",
     "title": "Generic symmetrical 3-column feature-card repetition",
     "remediation": "Break symmetrical 3-card monotony with asymmetric editorial proportions or focused primary content."},
    {"id": "STRUCT_03_PILL_BADGE_SPAM", "category": "structural_layout", "severity": "MEDIUM",
     "title": "Excessive rounded pill-badge spam",
     "remediation": "Restrict status pills to <= 2 purposeful state tags per view; present metadata as quiet inline text."},
    {"id": "STRUCT_04_MONOSPACE_NUMBERED_EYEBROWS", "category": "structural_layout", "severity": "LOW",
     "title": "Monospace numbered eyebrow prefixes (01 //, 02 --)",
     "remediation": "Drop decorative '01 //' prefixes and let clear section headings establish order."},
    {"id": "STRUCT_05_DEAD_CENTER_HERO_FORMULA", "category": "structural_layout", "severity": "LOW",
     "title": "Generic dead-center hero + subtext + twin-button formula",
     "remediation": "Left-align editorial hierarchy or anchor hero with real product visuals and one primary CTA."},
    {"id": "STRUCT_06_MISSING_SEMANTIC_LANDMARKS", "category": "structural_layout", "severity": "HIGH",
     "title": "Missing semantic HTML5 landmarks (<main>, <header>, <nav>)",
     "remediation": "Wrap primary content in <main> and use semantic <header>, <nav>, <section>, and <footer> landmarks."},
    {"id": "STRUCT_07_DIV_SOUP_INTERACTIVE", "category": "structural_layout", "severity": "CRITICAL",
     "title": "Non-semantic clickable <div> or <span> interactive controls",
     "remediation": "Replace clickable <div>/<span> elements with native <button type='button'> or <a href> controls."},
    {"id": "STRUCT_08_MISSING_VIEWPORT_OR_OVERFLOW", "category": "structural_layout", "severity": "HIGH",
     "title": "Missing responsive viewport meta or fixed horizontal-overflow width",
     "remediation": "Include <meta name='viewport' content='width=device-width, initial-scale=1'> and fluid max-width layouts."},
    # Typography & Color Hygiene (8)
    {"id": "TYPO_01_DEFAULT_UNCUSTOMIZED_FONT", "category": "typography_color", "severity": "LOW",
     "title": "Uncustomized default Inter/Roboto everywhere without pairing or tracking",
     "remediation": "Define intentional display/body/mono font roles with tight display letter-spacing (-0.02em)."},
    {"id": "TYPO_02_BROKEN_HEADING_HIERARCHY", "category": "typography_color", "severity": "HIGH",
     "title": "Broken heading hierarchy (missing h1, multiple h1s, or skipped levels)",
     "remediation": "Use exactly one <h1> per page and strictly sequential heading levels (h1 -> h2 -> h3)."},
    {"id": "TYPO_03_WCAG_CONTRAST_FAILURE", "category": "typography_color", "severity": "CRITICAL",
     "title": "WCAG 2.1 contrast ratio failure (< 4.5:1 normal or < 3.0:1 large)",
     "remediation": "Adjust ink lightness in OKLCH until contrast meets >= 4.5:1 (AA) or >= 7.0:1 (AAA)."},
    {"id": "TYPO_04_TINY_BODY_TEXT", "category": "typography_color", "severity": "MEDIUM",
     "title": "Undersized body copy (< 14px)",
     "remediation": "Set base readable body copy to at least 16px (1rem) with 1.5 line-height."},
    {"id": "TYPO_05_OVERWIDE_MEASURE", "category": "typography_color", "severity": "MEDIUM",
     "title": "Over-wide prose measure (> 75ch or unbounded paragraph container)",
     "remediation": "Constrain reading prose containers to 55ch..68ch via max-width: 65ch."},
    {"id": "TYPO_06_FONT_WEIGHT_SIZE_CHAOS", "category": "typography_color", "severity": "MEDIUM",
     "title": "Excessive raw font-weight or font-size variation without modular scale",
     "remediation": "Consolidate typography to <= 3 weights and a modular CSS custom-property type scale."},
    {"id": "TYPO_07_MISSING_FOCUS_VISIBLE", "category": "typography_color", "severity": "HIGH",
     "title": "Missing :focus-visible keyboard focus indicator (or stripped outline)",
     "remediation": "Never suppress outline without providing a high-contrast :focus-visible focus ring."},
    {"id": "TYPO_08_PURE_GRAY_ON_COLORED_SURFACE", "category": "typography_color", "severity": "LOW",
     "title": "Pure un-tinted gray text placed on chromatic colored surface",
     "remediation": "Tint neutral text slightly toward the surface hue in OKLCH or use crisp dark/light ink."},
    # Copy Cliches (6)
    {"id": "COPY_01_BUZZWORD_SUPERCHARGE_UNLEASH", "category": "copy_cliches", "severity": "MEDIUM",
     "title": "Hype verb buzzword fluff (supercharge, unleash, elevate, revolutionize)",
     "remediation": "Replace hype verbs with concrete mechanical actions describing what the tool actually computes."},
    {"id": "COPY_02_SEAMLESS_GAMECHANGING_FLUFF", "category": "copy_cliches", "severity": "MEDIUM",
     "title": "Empty superlative filler (seamless, game-changing, next-generation)",
     "remediation": "Replace vague adjectives with verifiable metrics, latency numbers, or capabilities."},
    {"id": "COPY_03_AI_POWERED_SPAM", "category": "copy_cliches", "severity": "MEDIUM",
     "title": "Generic 'AI-powered' or 'unlock the power' marketing boilerplate",
     "remediation": "State the specific workflow outcome instead of 'AI-powered' boilerplate."},
    {"id": "COPY_04_CRAFTED_WITH_PRECISION_CLICHE", "category": "copy_cliches", "severity": "LOW",
     "title": "Stock 'crafted with precision' / 'next level' copy cliche",
     "remediation": "Use direct, plain editorial copy specific to the user's domain."},
    {"id": "COPY_05_EXCLAMATION_OVERUSE", "category": "copy_cliches", "severity": "LOW",
     "title": "Exclamation-mark overuse in headings or UI copy",
     "remediation": "Use calm declarative punctuation; reserve exclamation marks for rare celebratory states."},
    {"id": "COPY_06_VAGUE_CTA_LABELS", "category": "copy_cliches", "severity": "MEDIUM",
     "title": "Vague non-action button/link labels (Learn More, Get Started, Click Here)",
     "remediation": "Use specific verb+object CTA labels (e.g., 'Inspect tokens', 'Run audit', 'Download spec')."},
    # Motion & Performance Smells (4)
    {"id": "MOTION_01_LAYOUT_THRASHING_ANIMATION", "category": "motion_performance", "severity": "HIGH",
     "title": "Animating layout-thrashing CSS properties (width/height/top/left/margin/padding/all)",
     "remediation": "Animate only GPU-composited properties: transform, opacity, and clip-path."},
    {"id": "MOTION_02_MISSING_REDUCED_MOTION", "category": "motion_performance", "severity": "HIGH",
     "title": "Missing @media (prefers-reduced-motion: reduce) guard for animations",
     "remediation": "Add @media (prefers-reduced-motion: reduce) to disable/shorten animations for motion-sensitive users."},
    {"id": "MOTION_03_SLUGGISH_TRANSITIONS", "category": "motion_performance", "severity": "MEDIUM",
     "title": "Sluggish UI transition duration (> 400ms)",
     "remediation": "Keep UI micro-interactions <= 180ms, enters <= 300ms, and exits <= 220ms."},
    {"id": "MOTION_04_EASE_IN_ON_ENTER", "category": "motion_performance", "severity": "MEDIUM",
     "title": "Using ease-in timing curve on entering or interactive UI transitions",
     "remediation": "Use responsive ease-out (cubic-bezier(0.16, 1, 0.3, 1)) or damped spring curves for enters."},
)
_SMELL_META_BY_ID: dict[str, dict[str, str]] = {item["id"]: item for item in _SMELL_CATALOG_36}


class _DOMNode:
    """Lightweight deterministic DOM node constructed by HTMLParser."""

    __slots__ = (
        "tag", "attrs", "classes", "style_map", "inline_handlers",
        "text_chunks", "children", "parent", "depth", "line",
    )

    def __init__(
        self,
        tag: str,
        attrs: dict[str, str],
        parent: _DOMNode | None,
        depth: int,
        line: int,
    ) -> None:
        self.tag = tag
        self.attrs = attrs
        self.classes = [c for c in attrs.get("class", "").split() if c]
        self.style_map = _parse_inline_style(attrs.get("style", ""))
        self.inline_handlers = [k for k in attrs if k.startswith("on")]
        self.text_chunks: list[str] = []
        self.children: list[_DOMNode] = []
        self.parent = parent
        self.depth = depth
        self.line = line

    def own_text(self) -> str:
        return " ".join(" ".join(self.text_chunks).split())

    def full_text(self) -> str:
        parts: list[str] = []
        stack: list[_DOMNode] = [self]
        while stack:
            cur = stack.pop()
            if cur.tag not in ("style", "script"):
                t = cur.own_text()
                if t:
                    parts.append(t)
                for ch in reversed(cur.children):
                    stack.append(ch)
        return " ".join(parts)

    def css_path(self) -> str:
        cls_suffix = ("." + self.classes[0]) if self.classes else ""
        id_suffix = ("#" + self.attrs["id"]) if self.attrs.get("id") else ""
        return f"{self.tag}{id_suffix}{cls_suffix}@L{self.line}"


def _parse_inline_style(style_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_text:
        return out
    for decl in style_text.split(";"):
        if ":" not in decl:
            continue
        prop, val = decl.split(":", 1)
        p = prop.strip().lower()
        v = val.strip()
        if p and v:
            out[p] = v
    return out


class _DOMTreeBuilder(HTMLParser):
    """Real HTMLParser-backed DOM tree builder capturing tags, styles, text, and line numbers."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _DOMNode("document", {}, None, 0, 1)
        self._stack: list[_DOMNode] = [self.root]
        self.all_nodes: list[_DOMNode] = []
        self.style_blocks: list[str] = []
        self._in_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low_tag = tag.lower()
        line, _ = self.getpos()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        parent = self._stack[-1]
        node = _DOMNode(low_tag, attr_map, parent, len(self._stack), line)
        parent.children.append(node)
        self.all_nodes.append(node)
        if low_tag not in _VOID_TAGS:
            self._stack.append(node)
            if low_tag == "style":
                self._in_style = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low_tag = tag.lower()
        line, _ = self.getpos()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        parent = self._stack[-1]
        node = _DOMNode(low_tag, attr_map, parent, len(self._stack), line)
        parent.children.append(node)
        self.all_nodes.append(node)

    def handle_endtag(self, tag: str) -> None:
        low_tag = tag.lower()
        if low_tag == "style":
            self._in_style = False
        for idx in range(len(self._stack) - 1, 0, -1):
            if self._stack[idx].tag == low_tag:
                del self._stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_style:
            self.style_blocks.append(data)
        else:
            self._stack[-1].text_chunks.append(data)


def _strip_css_comments(css_text: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css_text, flags=re.DOTALL)


def _parse_css_rules(css_text: str) -> list[tuple[str, dict[str, str], str]]:
    """Parse CSS into (selector, declarations_dict, at_context) tuples."""
    cleaned = _strip_css_comments(css_text)
    rules: list[tuple[str, dict[str, str], str]] = []
    # Extract @media / @keyframes blocks iteratively with brace matching
    pos = 0
    n = len(cleaned)
    while pos < n:
        brace = cleaned.find("{", pos)
        if brace == -1:
            break
        header = cleaned[pos:brace].strip()
        # Find matching closing brace
        depth = 1
        i = brace + 1
        while i < n and depth > 0:
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
            i += 1
        body = cleaned[brace + 1 : i - 1].strip()
        pos = i
        if not header:
            continue
        if header.lower().startswith("@media"):
            inner_rules = _parse_css_rules(body)
            for sel, decls, _ in inner_rules:
                rules.append((sel, decls, header.lower()))
        elif header.lower().startswith("@keyframes"):
            inner_rules = _parse_css_rules(body)
            for sel, decls, _ in inner_rules:
                rules.append((f"{header}::{sel}", decls, "@keyframes"))
        else:
            decls = _parse_inline_style(body)
            if decls:
                rules.append((header, decls, ""))
    return rules


def _parse_px_size(val: str) -> float | None:
    s = val.strip().lower()
    m_px = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*px\b", s)
    if m_px:
        return float(m_px.group(1))
    m_rem = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*rem\b", s)
    if m_rem:
        return float(m_rem.group(1)) * 16.0
    m_em = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*em\b", s)
    if m_em:
        return float(m_em.group(1)) * 16.0
    return None


def _parse_duration_ms(val: str) -> list[float]:
    durations: list[float] = []
    for m in re.finditer(r"([0-9]*\.?[0-9]+)\s*(ms|s)\b", val, re.IGNORECASE):
        num = float(m.group(1))
        unit = m.group(2).lower()
        durations.append(num if unit == "ms" else num * 1000.0)
    return durations


def _is_card_node(node: _DOMNode) -> bool:
    if node.tag in ("html", "head", "body", "main", "header", "footer", "nav", "style", "script"):
        return False
    cls_str = " ".join(node.classes)
    id_str = node.attrs.get("id", "")
    if _CARD_CLASS_RE.search(cls_str) or _CARD_CLASS_RE.search(id_str):
        return True
    if node.tag == "article" and ("border" in node.style_map or "box-shadow" in node.style_map):
        return True
    if (
        node.tag in ("div", "section")
        and "border-radius" in node.style_map
        and ("border" in node.style_map or "box-shadow" in node.style_map)
        and "padding" in node.style_map
    ):
        return True
    return False


def _audit_html_css_core(
    html_text: str,
    css_text: str,
    extra_color_pairs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    parser = _DOMTreeBuilder()
    parser.feed(html_text)
    parser.close()

    combined_css = "\n".join(parser.style_blocks + ([css_text] if css_text else []))
    css_rules = _parse_css_rules(combined_css)
    nodes = parser.all_nodes

    findings_map: dict[str, dict[str, Any]] = {}

    def record(smell_id: str, evidence: str) -> None:
        meta = _SMELL_META_BY_ID[smell_id]
        if smell_id not in findings_map:
            findings_map[smell_id] = {
                "id": smell_id,
                "category": meta["category"],
                "severity": meta["severity"],
                "title": meta["title"],
                "remediation": meta["remediation"],
                "evidence": [evidence],
            }
        elif len(findings_map[smell_id]["evidence"]) < 5 and evidence not in findings_map[smell_id]["evidence"]:
            findings_map[smell_id]["evidence"].append(evidence)

    all_classes: list[str] = [c for n in nodes for c in n.classes]
    all_class_blob = " ".join(all_classes)
    combined_source = html_text + "\n" + combined_css

    # --- Category 1: Visual Cliches (10) ---
    # 1. Blinking status dot
    for n in nodes:
        cls_blob = " ".join(n.classes).lower()
        anim_val = n.style_map.get("animation", "").lower()
        is_dot_like = (
            any(k in cls_blob for k in ("dot", "status", "live", "rounded-full", "indicator"))
            or (n.tag == "span" and ("border-radius" in n.style_map and "50%" in n.style_map["border-radius"]))
        )
        if any(k in cls_blob for k in ("animate-ping", "animate-pulse", "animate-bounce")) and (
            is_dot_like or n.tag == "span"
        ):
            record("VISUAL_01_BLINKING_STATUS_DOT", f"Animated dot class on {n.css_path()}")
        elif is_dot_like and any(k in anim_val for k in ("pulse", "ping", "blink", "flash")):
            record("VISUAL_01_BLINKING_STATUS_DOT", f"Pulsing inline animation on {n.css_path()}")
    for sel, decls, _ in css_rules:
        if re.search(r"(?:dot|live|status|pulse)", sel, re.IGNORECASE):
            if any(k in decls.get("animation", "").lower() for k in ("pulse", "ping", "blink")):
                record("VISUAL_01_BLINKING_STATUS_DOT", f"CSS pulsing dot selector `{sel}`")

    # 2. Glowing radial background orbs
    if re.search(r"\bblur-(?:2xl|3xl)\b", all_class_blob, re.IGNORECASE) or re.search(
        r"\b(?:glow-orb|bg-orb|ambient-orb|hero-blob|radial-orb)\b", all_class_blob, re.IGNORECASE
    ):
        record("VISUAL_02_GLOWING_RADIAL_ORBS", "Utility class radial glow orb / heavy blur blob detected")
    for sel, decls, _ in css_rules:
        bg_v = decls.get("background", "") + " " + decls.get("background-image", "")
        flt_v = decls.get("filter", "")
        if "radial-gradient" in bg_v.lower() and ("blur(" in flt_v.lower() or "orb" in sel.lower() or "blob" in sel.lower()):
            record("VISUAL_02_GLOWING_RADIAL_ORBS", f"CSS radial-gradient orb `{sel}`")
    for n in nodes:
        bg_v = n.style_map.get("background", "") + " " + n.style_map.get("background-image", "")
        flt_v = n.style_map.get("filter", "")
        if "radial-gradient" in bg_v.lower() and "blur(" in flt_v.lower():
            record("VISUAL_02_GLOWING_RADIAL_ORBS", f"Inline radial blur orb on {n.css_path()}")

    # 3. Purple/indigo/violet AI gradients
    if _PURPLE_TW_RE.search(all_class_blob):
        record("VISUAL_03_PURPLE_INDIGO_GRADIENT", "Indigo/purple/violet Tailwind gradient utilities found")
    for sel, decls, _ in css_rules:
        grad_text = decls.get("background", "") + " " + decls.get("background-image", "")
        if "gradient(" in grad_text.lower() and (
            _PURPLE_HEX_RE.search(grad_text)
            or re.search(r"\b(?:purple|indigo|violet|magenta|fuchsia)\b", grad_text, re.IGNORECASE)
        ):
            record("VISUAL_03_PURPLE_INDIGO_GRADIENT", f"Purple/indigo gradient in CSS `{sel}`")
    for n in nodes:
        grad_text = n.style_map.get("background", "") + " " + n.style_map.get("background-image", "")
        if "gradient(" in grad_text.lower() and (
            _PURPLE_HEX_RE.search(grad_text)
            or re.search(r"\b(?:purple|indigo|violet|magenta|fuchsia)\b", grad_text, re.IGNORECASE)
        ):
            record("VISUAL_03_PURPLE_INDIGO_GRADIENT", f"Purple/indigo gradient inline on {n.css_path()}")

    # 4. Gradient-clipped headline text
    if re.search(r"(?:-webkit-)?background-clip\s*:\s*text", combined_source, re.IGNORECASE) or (
        "bg-clip-text" in all_classes and "text-transparent" in all_classes
    ):
        record("VISUAL_04_GRADIENT_CLIPPED_HEADLINE", "background-clip: text / bg-clip-text detected")

    # 5. Excessive frosted-glass blur overuse
    blur_hits = len(re.findall(r"(?:-webkit-)?backdrop-filter\s*:\s*blur\(", combined_source, re.IGNORECASE))
    blur_hits += sum(1 for c in all_classes if c.startswith("backdrop-blur"))
    if blur_hits >= 2:
        record("VISUAL_05_FROSTED_GLASS_OVERUSE", f"Frosted-glass backdrop blur used {blur_hits} times")

    # 6. Gratuitous drop-shadow / glow cards
    glow_shadow_re = re.compile(
        r"box-shadow\s*:[^;]*(?:0\s+0\s+(?:[2-9]\d|\d{3})px|rgba\(\s*(?:99|139|168|124|0|236)\s*,)",
        re.IGNORECASE,
    )
    if glow_shadow_re.search(combined_source) or re.search(
        r"\bshadow-(?:purple|indigo|violet|cyan|pink|fuchsia)-\d{2,3}\b", all_class_blob, re.IGNORECASE
    ):
        record("VISUAL_06_GRATUITOUS_GLOW_CARDS", "High-spread colored neon/glow box-shadow detected")

    # 7. Rainbow / neon border glow
    if re.search(
        r"(?:neon-border|rainbow-border|conic-gradient\([^)]*(?:#ff00ff|#00ffff|magenta|cyan|purple)|border-image\s*:\s*linear-gradient)",
        combined_source,
        re.IGNORECASE,
    ):
        record("VISUAL_07_NEON_RAINBOW_BORDER", "Neon or rainbow gradient border decoration detected")

    # 8. Harsh pure #000000 + #ffffff without surface elevation steps
    bg_hexes: set[str] = set()
    fg_hexes: set[str] = set()
    for _, decls, _ in css_rules:
        bg_c = _parse_css_color_to_hex(decls.get("background-color", "") or decls.get("background", ""))
        fg_c = _parse_css_color_to_hex(decls.get("color", ""))
        if bg_c:
            bg_hexes.add(bg_c)
        if fg_c:
            fg_hexes.add(fg_c)
    for n in nodes:
        bg_c = _parse_css_color_to_hex(n.style_map.get("background-color", "") or n.style_map.get("background", ""))
        fg_c = _parse_css_color_to_hex(n.style_map.get("color", ""))
        if bg_c:
            bg_hexes.add(bg_c)
        if fg_c:
            fg_hexes.add(fg_c)
    if "bg-black" in all_classes:
        bg_hexes.add("#000000")
    if "text-white" in all_classes:
        fg_hexes.add("#ffffff")
    stepped_dark_bgs = [h for h in bg_hexes if h != "#000000" and _relative_luminance(h) < 0.08]
    if "#000000" in bg_hexes and "#ffffff" in fg_hexes and not stepped_dark_bgs:
        record("VISUAL_08_HARSH_PURE_BLACK_WHITE", "Pure #000000 background + #ffffff ink with zero dark surface steps")

    # 9. Emoji-stuffed headings / nav items
    heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
    for n in nodes:
        if n.tag in heading_tags or n.tag == "nav":
            txt = n.full_text() if n.tag in heading_tags else n.own_text()
            if _EMOJI_RE.search(txt):
                record("VISUAL_09_EMOJI_STUFFED_HEADINGS_NAV", f"Emoji in <{n.tag}> at line {n.line}")
        elif n.tag in ("a", "li") and n.parent and n.parent.tag in ("nav", "ul"):
            anc = n.parent
            in_nav = False
            while anc is not None:
                if anc.tag == "nav":
                    in_nav = True
                    break
                anc = anc.parent
            if in_nav and _EMOJI_RE.search(n.full_text()):
                record("VISUAL_09_EMOJI_STUFFED_HEADINGS_NAV", f"Emoji in nav item <{n.tag}> at line {n.line}")

    # 10. Decorative sparkle/rocket icons
    if _SPARKLE_ROCKET_RE.search(html_text):
        record("VISUAL_10_DECORATIVE_SPARKLE_ROCKET", "Sparkle/rocket decorative glyph or icon class detected")

    # --- Category 2: Structural / Layout Smells (8) ---
    # 11. Cards nested inside cards (real DOM ancestor-descendant check!)
    nested_card_pairs: list[str] = []
    for n in nodes:
        if not _is_card_node(n):
            continue
        anc = n.parent
        while anc is not None:
            if _is_card_node(anc):
                pair = f"{anc.css_path()} -> {n.css_path()}"
                nested_card_pairs.append(pair)
                record("STRUCT_01_NESTED_CARDS", f"Nested card DOM path: {pair}")
                break
            anc = anc.parent

    # 12. Symmetrical 3-column generic bento/feature-card repetition
    has_3col_grid = bool(
        re.search(r"(?:grid-cols-3|repeat\(\s*3\s*,\s*(?:1fr|minmax))", combined_source, re.IGNORECASE)
    )
    if has_3col_grid:
        record("STRUCT_02_SYMMETRICAL_3COL_BENTO", "Symmetrical 3-column grid template detected")
    else:
        for n in nodes:
            card_children = [c for c in n.children if _is_card_node(c)]
            if len(card_children) in (3, 6):
                sigs = {tuple(sorted(c.classes)) for c in card_children}
                if len(sigs) == 1:
                    record("STRUCT_02_SYMMETRICAL_3COL_BENTO", f"{len(card_children)} identical sibling cards under {n.css_path()}")
                    break

    # 13. Pill-badge spam
    pill_count = sum(
        1
        for n in nodes
        if any(c in ("rounded-full", "pill", "badge", "chip") for c in n.classes)
        or any(r in n.style_map.get("border-radius", "") for r in ("9999px", "999px", "99px"))
    )
    pill_count += len(re.findall(r"border-radius\s*:\s*9999?px", combined_css, re.IGNORECASE))
    if pill_count >= 4:
        record("STRUCT_03_PILL_BADGE_SPAM", f"Detected {pill_count} pill/badge occurrences")

    # 14. Monospace numbered eyebrows (01 //, 02 --, 03.)
    for n in nodes:
        txt = n.own_text()
        if txt and len(txt) <= 80 and _NUMBERED_EYEBROW_RE.search(txt):
            record("STRUCT_04_MONOSPACE_NUMBERED_EYEBROWS", f"Numbered eyebrow `{txt[:40]}` on {n.css_path()}")

    # 15. Dead-center everything hero + subtext + 2-button formula
    centered_sections = 0
    for n in nodes:
        is_centered = (
            "text-center" in n.classes
            or n.style_map.get("text-align", "").lower() == "center"
        )
        if not is_centered:
            continue
        if n.tag in ("section", "header", "div"):
            desc: list[_DOMNode] = []
            stk = list(n.children)
            while stk:
                cur = stk.pop()
                desc.append(cur)
                stk.extend(cur.children)
            has_h = any(d.tag in ("h1", "h2") for d in desc)
            has_p = any(d.tag == "p" for d in desc)
            cta_count = sum(1 for d in desc if d.tag in ("button", "a"))
            if has_h and has_p and cta_count == 2:
                record("STRUCT_05_DEAD_CENTER_HERO_FORMULA", f"Centered hero + subtext + 2-CTA formula on {n.css_path()}")
            if n.tag == "section":
                centered_sections += 1
    if centered_sections >= 3:
        record("STRUCT_05_DEAD_CENTER_HERO_FORMULA", f"{centered_sections} consecutive dead-centered sections")

    # 16. Missing semantic landmarks
    tags_present = {n.tag for n in nodes}
    if len(nodes) >= 3 and "main" not in tags_present:
        record("STRUCT_06_MISSING_SEMANTIC_LANDMARKS", "Document lacks a <main> semantic landmark")
    elif len(nodes) >= 6 and not ({"header", "nav"} & tags_present):
        record("STRUCT_06_MISSING_SEMANTIC_LANDMARKS", "Multi-element page lacks <header> and <nav> landmarks")

    # 17. Div-soup interactive controls
    for n in nodes:
        if n.tag in ("div", "span", "p", "li"):
            if n.inline_handlers:
                record("STRUCT_07_DIV_SOUP_INTERACTIVE", f"Inline handler {n.inline_handlers} on non-semantic {n.css_path()}")
            elif n.attrs.get("role", "").lower() == "button" and "tabindex" not in n.attrs:
                record("STRUCT_07_DIV_SOUP_INTERACTIVE", f"role='button' without tabindex on {n.css_path()}")
            elif n.style_map.get("cursor", "").lower() == "pointer" and n.tag in ("div", "span"):
                record("STRUCT_07_DIV_SOUP_INTERACTIVE", f"cursor:pointer interactive div/span on {n.css_path()}")

    # 18. Missing viewport meta or fixed horizontal-overflow widths
    has_viewport = any(
        n.tag == "meta" and n.attrs.get("name", "").lower() == "viewport"
        for n in nodes
    )
    if ("html" in tags_present or "head" in tags_present or len(nodes) >= 5) and not has_viewport:
        record("STRUCT_08_MISSING_VIEWPORT_OR_OVERFLOW", "Missing <meta name='viewport' content='width=device-width, initial-scale=1'>")
    for sel, decls, _ in css_rules:
        for prop in ("width", "min-width"):
            px = _parse_px_size(decls.get(prop, ""))
            if px is not None and px >= 960.0:
                record("STRUCT_08_MISSING_VIEWPORT_OR_OVERFLOW", f"Fixed wide {prop}:{px:.0f}px on `{sel}` causes mobile overflow")
    for n in nodes:
        for prop in ("width", "min-width"):
            px = _parse_px_size(n.style_map.get(prop, ""))
            if px is not None and px >= 960.0:
                record("STRUCT_08_MISSING_VIEWPORT_OR_OVERFLOW", f"Fixed wide inline {prop}:{px:.0f}px on {n.css_path()}")

    # --- Category 3: Typography & Color Hygiene (8) ---
    # 19. Default uncustomized Inter/Roboto everywhere without pairing or tracking
    font_families = [decls["font-family"] for _, decls, _ in css_rules if "font-family" in decls]
    font_families.extend(n.style_map["font-family"] for n in nodes if "font-family" in n.style_map)
    has_letter_spacing = any("letter-spacing" in decls for _, decls, _ in css_rules) or any(
        "letter-spacing" in n.style_map for n in nodes
    )
    if font_families:
        primary_blob = " ".join(font_families).lower()
        uses_default_generic = bool(re.search(r"\b(?:inter|roboto|poppins)\b", primary_blob))
        distinct_families = {f.split(",")[0].strip(" '\"`").lower() for f in font_families if f.strip()}
        if uses_default_generic and len(distinct_families) <= 1 and not has_letter_spacing:
            record("TYPO_01_DEFAULT_UNCUSTOMIZED_FONT", f"Single uncustomized default font {sorted(distinct_families)} without tracking rules")

    # 20. Broken heading hierarchy
    headings = [n for n in nodes if n.tag in heading_tags]
    h1_count = sum(1 for h in headings if h.tag == "h1")
    if len(nodes) >= 4 and headings and h1_count == 0:
        record("TYPO_02_BROKEN_HEADING_HIERARCHY", "Headings present but no <h1> found")
    if h1_count > 1:
        record("TYPO_02_BROKEN_HEADING_HIERARCHY", f"Multiple <h1> elements ({h1_count}) detected")
    prev_lvl = 0
    for h in headings:
        lvl = int(h.tag[1])
        if prev_lvl > 0 and lvl > prev_lvl + 1:
            record("TYPO_02_BROKEN_HEADING_HIERARCHY", f"Skipped heading level h{prev_lvl} -> h{lvl} at line {h.line}")
        prev_lvl = lvl

    # 21. Exact WCAG 2.1 contrast ratio check
    page_bg = "#ffffff"
    for sel, decls, _ in css_rules:
        if sel.strip().lower() in ("body", "html", ":root"):
            cand_bg = _parse_css_color_to_hex(decls.get("background-color", "") or decls.get("background", ""))
            if cand_bg:
                page_bg = cand_bg
    for n in nodes:
        if n.tag == "body":
            cand_bg = _parse_css_color_to_hex(n.style_map.get("background-color", "") or n.style_map.get("background", ""))
            if cand_bg:
                page_bg = cand_bg

    contrast_checks: list[dict[str, Any]] = []

    def check_contrast_pair(fg_h: str, bg_h: str, large_text: bool, loc: str) -> None:
        ratio = _wcag_contrast_ratio(fg_h, bg_h)
        min_req = 3.0 if large_text else 4.5
        passed = ratio >= min_req
        contrast_checks.append(
            {
                "location": loc,
                "foreground": fg_h,
                "background": bg_h,
                "contrast_ratio": round(ratio, 3),
                "required_ratio": min_req,
                "grade": _wcag_grade(ratio),
                "passed": passed,
            }
        )
        if not passed:
            record(
                "TYPO_03_WCAG_CONTRAST_FAILURE",
                f"{loc}: {fg_h} on {bg_h} has contrast {ratio:.2f}:1 (< {min_req:.1f}:1)",
            )

    def resolved_bg(node: _DOMNode) -> str:
        cur: _DOMNode | None = node
        while cur is not None:
            c = _parse_css_color_to_hex(cur.style_map.get("background-color", "") or cur.style_map.get("background", ""))
            if c:
                return c
            cur = cur.parent
        return page_bg

    for n in nodes:
        fg_c = _parse_css_color_to_hex(n.style_map.get("color", ""))
        if fg_c:
            bg_c = resolved_bg(n)
            fsize = _parse_px_size(n.style_map.get("font-size", ""))
            is_large = bool(n.tag in ("h1", "h2") or (fsize is not None and fsize >= 24.0))
            check_contrast_pair(fg_c, bg_c, is_large, n.css_path())
    for sel, decls, _ in css_rules:
        fg_c = _parse_css_color_to_hex(decls.get("color", ""))
        if fg_c:
            bg_c = _parse_css_color_to_hex(decls.get("background-color", "") or decls.get("background", "")) or page_bg
            fsize = _parse_px_size(decls.get("font-size", ""))
            is_large = bool(re.search(r"\bh[12]\b", sel, re.IGNORECASE) or (fsize is not None and fsize >= 24.0))
            check_contrast_pair(fg_c, bg_c, is_large, f"css:{sel}")
    if extra_color_pairs:
        for idx, pair in enumerate(extra_color_pairs):
            if not isinstance(pair, dict):
                raise ValueError("Each item in color_pairs must be an object")
            fg_raw = _require_str(pair, "fg", required=True, allow_empty=False)
            bg_raw = _require_str(pair, "bg", required=True, allow_empty=False)
            large = _require_bool(pair, "large_text", False)
            check_contrast_pair(_normalize_hex(fg_raw), _normalize_hex(bg_raw), large, f"color_pairs[{idx}]")

    # 22. Tiny body text (< 14px)
    for sel, decls, _ in css_rules:
        if re.search(r"\b(?:body|p|li|article)\b", sel, re.IGNORECASE) and "font-size" in decls:
            px = _parse_px_size(decls["font-size"])
            if px is not None and px < 14.0:
                record("TYPO_04_TINY_BODY_TEXT", f"Body/prose selector `{sel}` uses {px:.1f}px (< 14px)")
    for n in nodes:
        if n.tag in ("body", "p", "li") and "font-size" in n.style_map:
            px = _parse_px_size(n.style_map["font-size"])
            if px is not None and px < 14.0:
                record("TYPO_04_TINY_BODY_TEXT", f"Inline {px:.1f}px text on {n.css_path()}")

    # 23. Over-wide measure (> 75ch or unbounded long prose)
    has_prose_measure_rule = any(
        re.search(r"\b(?:p|prose|article|main|content)\b", sel, re.IGNORECASE) and "max-width" in decls
        for sel, decls, _ in css_rules
    )
    for sel, decls, _ in css_rules:
        mw = decls.get("max-width", "")
        m_ch = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*ch\b", mw, re.IGNORECASE)
        if m_ch and float(m_ch.group(1)) > 75.0:
            record("TYPO_05_OVERWIDE_MEASURE", f"Prose max-width {m_ch.group(1)}ch (> 75ch) on `{sel}`")
        px = _parse_px_size(mw)
        if px is not None and px > 900.0 and re.search(r"\b(?:p|prose|article)\b", sel, re.IGNORECASE):
            record("TYPO_05_OVERWIDE_MEASURE", f"Prose max-width {px:.0f}px (> 900px) on `{sel}`")
    for n in nodes:
        if n.tag == "p" and len(n.full_text()) >= 140 and "max-width" not in n.style_map and not has_prose_measure_rule:
            record("TYPO_05_OVERWIDE_MEASURE", f"Unbounded long paragraph ({len(n.full_text())} chars) on {n.css_path()}")

    # 24. Excessive font-weight / size chaos
    raw_weights: set[str] = set()
    raw_sizes: set[str] = set()
    for _, decls, _ in css_rules:
        if "font-weight" in decls and "var(" not in decls["font-weight"]:
            raw_weights.add(decls["font-weight"].strip())
        if "font-size" in decls and "var(" not in decls["font-size"] and "clamp(" not in decls["font-size"]:
            raw_sizes.add(decls["font-size"].strip())
    for n in nodes:
        if "font-weight" in n.style_map and "var(" not in n.style_map["font-weight"]:
            raw_weights.add(n.style_map["font-weight"].strip())
        if "font-size" in n.style_map and "var(" not in n.style_map["font-size"]:
            raw_sizes.add(n.style_map["font-size"].strip())
    if len(raw_weights) >= 5 or len(raw_sizes) >= 7:
        record(
            "TYPO_06_FONT_WEIGHT_SIZE_CHAOS",
            f"{len(raw_weights)} raw weights and {len(raw_sizes)} raw sizes without modular tokens",
        )

    # 25. Missing :focus-visible outlines
    has_interactive = any(n.tag in ("button", "a", "input", "select", "textarea") for n in nodes)
    has_focus_visible = bool(re.search(r":focus-visible\b", combined_css, re.IGNORECASE))
    strips_outline = bool(re.search(r"outline\s*:\s*(?:none|0)\b", combined_source, re.IGNORECASE))
    if (has_interactive or strips_outline) and not has_focus_visible:
        record(
            "TYPO_07_MISSING_FOCUS_VISIBLE",
            "Outline stripped without :focus-visible" if strips_outline else "Interactive elements lack :focus-visible rule",
        )

    # 26. Pure neutral gray text on chromatic colored surface
    for chk in contrast_checks:
        _, fg_c, _ = _srgb_to_oklch(_hex_to_srgb(chk["foreground"]))
        fg_l, _, _ = _srgb_to_oklch(_hex_to_srgb(chk["foreground"]))
        _, bg_c, _ = _srgb_to_oklch(_hex_to_srgb(chk["background"]))
        if fg_c < 0.005 and 0.25 <= fg_l <= 0.80 and bg_c >= 0.04:
            record(
                "TYPO_08_PURE_GRAY_ON_COLORED_SURFACE",
                f"Pure gray {chk['foreground']} on chromatic surface {chk['background']} at {chk['location']}",
            )

    # --- Category 4: Copy Cliches (6) ---
    visible_copy = parser.root.full_text()
    if _BUZZWORD_SUPERCHARGE_RE.search(visible_copy):
        hits = sorted({m.group(0).lower() for m in _BUZZWORD_SUPERCHARGE_RE.finditer(visible_copy)})
        record("COPY_01_BUZZWORD_SUPERCHARGE_UNLEASH", f"Buzzwords: {', '.join(hits[:5])}")
    if _BUZZWORD_SEAMLESS_RE.search(visible_copy):
        hits = sorted({m.group(0).lower() for m in _BUZZWORD_SEAMLESS_RE.finditer(visible_copy)})
        record("COPY_02_SEAMLESS_GAMECHANGING_FLUFF", f"Filler fluff: {', '.join(hits[:5])}")
    if _BUZZWORD_AI_SPAM_RE.search(visible_copy):
        hits = sorted({m.group(0).lower() for m in _BUZZWORD_AI_SPAM_RE.finditer(visible_copy)})
        record("COPY_03_AI_POWERED_SPAM", f"AI boilerplate: {', '.join(hits[:5])}")
    if _BUZZWORD_CRAFTED_RE.search(visible_copy):
        hits = sorted({m.group(0).lower() for m in _BUZZWORD_CRAFTED_RE.finditer(visible_copy)})
        record("COPY_04_CRAFTED_WITH_PRECISION_CLICHE", f"Stock cliche: {', '.join(hits[:5])}")
    excl_total = visible_copy.count("!")
    heading_excl = sum(h.full_text().count("!") for h in headings)
    if heading_excl >= 2 or excl_total >= 3 or "!!" in visible_copy:
        record("COPY_05_EXCLAMATION_OVERUSE", f"{excl_total} exclamation marks ({heading_excl} in headings)")
    for n in nodes:
        if n.tag in ("button", "a") or (n.tag in ("div", "span") and n.inline_handlers):
            lbl = n.full_text()
            if lbl and _VAGUE_CTA_RE.match(lbl):
                record("COPY_06_VAGUE_CTA_LABELS", f"Vague CTA label `{lbl}` on {n.css_path()}")

    # --- Category 5: Motion & Performance Smells (4) ---
    has_motion = bool(
        re.search(r"\b(?:transition|animation)\s*:|@keyframes\b", combined_source, re.IGNORECASE)
        or any(c.startswith("animate-") for c in all_classes)
    )
    has_reduced_motion = bool(re.search(r"prefers-reduced-motion\s*:\s*reduce", combined_css, re.IGNORECASE))

    all_decl_sources: list[tuple[str, dict[str, str]]] = [
        (sel, decls) for sel, decls, ctx in css_rules if "prefers-reduced-motion" not in ctx
    ] + [(n.css_path(), n.style_map) for n in nodes if n.style_map]

    for loc, decls in all_decl_sources:
        tr_val = decls.get("transition", "")
        tr_prop = decls.get("transition-property", "")
        if tr_val or tr_prop:
            prop_blob = (tr_val + " " + tr_prop).lower()
            for lp in _LAYOUT_THRASH_PROPS:
                if re.search(rf"(?:^|[\s,]){re.escape(lp)}(?:$|[\s,])", prop_blob):
                    record("MOTION_01_LAYOUT_THRASHING_ANIMATION", f"Layout property `{lp}` animated at {loc}")
            for ms in _parse_duration_ms(tr_val + " " + decls.get("transition-duration", "")):
                if ms > 400.0:
                    record("MOTION_03_SLUGGISH_TRANSITIONS", f"Transition duration {ms:.0f}ms (> 400ms) at {loc}")
            timing_blob = (tr_val + " " + decls.get("transition-timing-function", "")).lower()
            if re.search(r"\bease-in\b(?!-out)", timing_blob):
                record("MOTION_04_EASE_IN_ON_ENTER", f"ease-in timing function at {loc}")
        if loc.startswith("@keyframes"):
            for lp in _LAYOUT_THRASH_PROPS:
                if lp != "all" and lp in decls:
                    record("MOTION_01_LAYOUT_THRASHING_ANIMATION", f"Keyframe animates layout property `{lp}` at {loc}")

    if has_motion and not has_reduced_motion:
        record("MOTION_02_MISSING_REDUCED_MOTION", "Animations/transitions present without prefers-reduced-motion query")

    # Compute Taste Craft Score
    findings = [findings_map[item["id"]] for item in _SMELL_CATALOG_36 if item["id"] in findings_map]
    total_penalty = sum(_SEVERITY_PENALTY[f["severity"]] for f in findings)
    score = round(max(0.0, min(100.0, 100.0 - total_penalty)), 2)

    severity_breakdown = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    category_breakdown = {
        "visual_cliches": 0,
        "structural_layout": 0,
        "typography_color": 0,
        "copy_cliches": 0,
        "motion_performance": 0,
    }
    for f in findings:
        severity_breakdown[f["severity"]] += 1
        category_breakdown[f["category"]] += 1

    return {
        "taste_craft_score": score,
        "catalog_size": len(_SMELL_CATALOG_36),
        "smell_count": len(findings),
        "smell_ids": [f["id"] for f in findings],
        "severity_breakdown": severity_breakdown,
        "category_breakdown": category_breakdown,
        "findings": findings,
        "contrast_checks": contrast_checks,
        "dom_telemetry": {
            "total_nodes": len(nodes),
            "heading_count": len(headings),
            "h1_count": h1_count,
            "nested_card_pairs": len(nested_card_pairs),
            "has_main_landmark": "main" in tags_present,
            "has_viewport_meta": has_viewport,
            "has_focus_visible": has_focus_visible,
            "has_reduced_motion": has_reduced_motion,
            "pill_occurrences": pill_count,
        },
    }


def _polish_html_and_css(html_text: str, css_text: str) -> tuple[str, str, list[str]]:
    """Deterministic HTML/CSS patcher that resolves detected LLM UI smells."""
    patched_html = html_text
    patched_css = css_text
    ops: list[str] = []

    # 1. Strip pulsing/blinking/glowing orb utility classes
    new_html = re.sub(
        r"\b(?:animate-ping|animate-pulse|animate-bounce|blur-3xl|blur-2xl|bg-clip-text|text-transparent"
        r"|(?:from|via|to)-(?:indigo|purple|violet|fuchsia)-\d{2,3}"
        r"|shadow-(?:purple|indigo|violet|cyan|pink|fuchsia)-\d{2,3})\b",
        "",
        patched_html,
        flags=re.IGNORECASE,
    )
    if new_html != patched_html:
        patched_html = new_html
        ops.append("Stripped blinking dot, blur-orb, gradient-clip, and neon-glow utility classes")

    # 2. Replace purple/indigo gradients and background-clip:text in HTML/CSS
    def _clean_css_block(text: str) -> str:
        t = re.sub(r"(?:-webkit-)?background-clip\s*:\s*text\s*;?", "", text, flags=re.IGNORECASE)
        t = re.sub(
            r"background(?:-image)?\s*:\s*(?:linear|radial|conic)-gradient\([^;{}]*(?:#6366f1|#8b5cf6|#a855f7|#7c3aed|purple|indigo|violet|magenta)[^;{}]*\)\s*;?",
            "background-color: #f8fafc;",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(r"(?:-webkit-)?backdrop-filter\s*:\s*blur\([^)]*\)\s*;?", "", t, flags=re.IGNORECASE)
        t = re.sub(
            r"animation\s*:\s*[^;{}]*(?:pulse|ping|blink)[^;{}]*;?",
            "animation: none;",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(
            r"box-shadow\s*:\s*0\s+0\s+(?:[2-9]\d|\d{3})px[^;{}]*;?",
            "box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(
            r"border-radius\s*:\s*9999?px\s*;?",
            "border-radius: 6px;",
            t,
            flags=re.IGNORECASE,
        )
        # Fix layout-thrashing & sluggish & ease-in transitions
        t = re.sub(
            r"transition\s*:\s*(?:width|height|top|left|right|bottom|margin|padding|all)[^;{}]*;?",
            "transition: transform 200ms cubic-bezier(0.16, 1, 0.3, 1), opacity 200ms cubic-bezier(0.16, 1, 0.3, 1);",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(r"\bease-in\b(?!-out)", "cubic-bezier(0.16, 1, 0.3, 1)", t, flags=re.IGNORECASE)
        t = re.sub(r"outline\s*:\s*(?:none|0)\s*;?", "", t, flags=re.IGNORECASE)
        return t

    patched_html_c = _clean_css_block(patched_html)
    patched_css_c = _clean_css_block(patched_css)
    if patched_html_c != patched_html or patched_css_c != patched_css:
        patched_html, patched_css = patched_html_c, patched_css_c
        ops.append("Normalized purple gradients, backdrop blur, glow shadows, and layout-thrashing transitions")

    # 3. Strip sparkle/rocket emojis and heading emojis
    stripped_sparkle = _SPARKLE_ROCKET_RE.sub("", patched_html)
    if stripped_sparkle != patched_html:
        patched_html = stripped_sparkle
        ops.append("Removed decorative sparkle/rocket glyphs")

    def _strip_heading_emoji(m: re.Match[str]) -> str:
        return m.group(1) + _EMOJI_RE.sub("", m.group(2)) + m.group(3)

    patched_html = re.sub(
        r"(<h[1-6]\b[^>]*>)(.*?)(</h[1-6]>)",
        _strip_heading_emoji,
        patched_html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # 4. Replace copy cliches and numbered eyebrows
    copy_replacements: tuple[tuple[str, str], ...] = (
        (r"\bsupercharge\b", "accelerate"),
        (r"\bunleash\b", "run"),
        (r"\belevate\b", "refine"),
        (r"\brevolutionize\b", "modernize"),
        (r"\bseamless(?:ly)?\b", "direct"),
        (r"\bgame-chang(?:ing|er)\b", "measurable"),
        (r"\bnext-gen(?:eration)?\b", "current"),
        (r"\bcutting-edge\b", "verified"),
        (r"\bunlock the power of\b", "use"),
        (r"\bunlock the power\b", "use"),
        (r"\bharness the power\b", "use"),
        (r"\bai-powered\b", "automated"),
        (r"\bpowered by ai\b", "automated"),
        (r"\bcrafted with precision\b", "built for clarity"),
        (r"\bdelightful experience\b", "clear workflow"),
        (r"\bLearn More!*", "Read documentation"),
        (r"\bGet Started Today!*", "Open workspace"),
        (r"\bGet Started!*", "Start workspace"),
        (r"\bClick Here!*", "Inspect details"),
    )
    copy_changed = False
    for pat, repl in copy_replacements:
        updated = re.sub(pat, repl, patched_html, flags=re.IGNORECASE)
        if updated != patched_html:
            patched_html = updated
            copy_changed = True
    eyebrow_cleaned = re.sub(r"(?<=>)\s*0[1-9]\s*(?://|—|--|·)\s*", "", patched_html)
    if eyebrow_cleaned != patched_html:
        patched_html = eyebrow_cleaned
        ops.append("Removed decorative '01 //' monospace numbered eyebrows")
    if copy_changed:
        ops.append("Replaced AI hype buzzwords and vague CTAs with concrete action labels")
    # Calm down excess exclamation marks inside tags' text nodes
    if patched_html.count("!") >= 2:
        patched_html = re.sub(r"!+", ".", patched_html)
        ops.append("Normalized excessive exclamation marks to calm declarative punctuation")

    # 5. Replace div/span onclick with semantic <button type="button">
    def _div_onclick_to_button(m: re.Match[str]) -> str:
        inner = m.group(2)
        return f'<button type="button" class="action-btn">{inner}</button>'

    btn_fixed = re.sub(
        r"<(div|span)\b[^>]*\bonclick\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)[^>]*>(.*?)</\1>",
        _div_onclick_to_button,
        patched_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if btn_fixed != patched_html:
        patched_html = btn_fixed
        ops.append("Converted clickable div/span controls to semantic <button type='button'>")

    # 6. Flatten nested card class (second nested card -> card-item)
    # Identify nested card lines via real DOM parse
    tmp_parser = _DOMTreeBuilder()
    tmp_parser.feed(patched_html)
    tmp_parser.close()
    nested_lines: set[int] = set()
    for n in tmp_parser.all_nodes:
        if not _is_card_node(n):
            continue
        anc = n.parent
        while anc is not None:
            if _is_card_node(anc):
                nested_lines.add(n.line)
                break
            anc = anc.parent
    if nested_lines:
        lines = patched_html.splitlines()
        for ln_no in nested_lines:
            if 1 <= ln_no <= len(lines):
                lines[ln_no - 1] = re.sub(r"\bcard\b", "item-row", lines[ln_no - 1])
        patched_html = "\n".join(lines)
        ops.append("Flattened nested card-inside-card DOM elements into .item-row")

    # 7. Fix low-contrast inline color attributes against light background
    def _fix_inline_color(m: re.Match[str]) -> str:
        hex_c = _normalize_hex(m.group(1))
        if _wcag_contrast_ratio(hex_c, "#ffffff") < 4.5:
            l_val, c_val, h_val = _srgb_to_oklch(_hex_to_srgb(hex_c))
            fixed_hex, _, _ = _solve_wcag_foreground(l_val, min(c_val, 0.04), h_val, "#ffffff", 4.6)
            return f"color: {fixed_hex}"
        return m.group(0)

    contrast_fixed = re.sub(
        r"(?<![a-z-])color\s*:\s*(#[0-9a-fA-F]{3,6})\b",
        _fix_inline_color,
        patched_html,
        flags=re.IGNORECASE,
    )
    if contrast_fixed != patched_html:
        patched_html = contrast_fixed
        ops.append("Adjusted low-contrast inline text colors to WCAG 2.1 AA (>= 4.5:1) via OKLCH solver")
    patched_css = re.sub(
        r"(?<![a-z-])color\s*:\s*(#[0-9a-fA-F]{3,6})\b",
        _fix_inline_color,
        patched_css,
        flags=re.IGNORECASE,
    )

    # 7b. Fix tiny body/paragraph font sizes (< 14px)
    tiny_fixed = re.sub(
        r"font-size\s*:\s*(?:[89]|1[0-3])(?:\.[0-9]+)?px\b",
        "font-size: 16px",
        patched_html,
        flags=re.IGNORECASE,
    )
    if tiny_fixed != patched_html:
        patched_html = tiny_fixed
        ops.append("Raised undersized inline body font-size (< 14px) to readable 16px")

    # 8. Replace pill rounded-full spam if >= 4
    if patched_html.count("rounded-full") >= 4:
        patched_html = patched_html.replace("rounded-full", "rounded-md")
        ops.append("Reduced excessive pill-badge spam by replacing rounded-full with rounded-md")

    # 9. Ensure <meta name="viewport"> and <main> landmark
    if not re.search(r'<meta[^>]+name\s*=\s*["\']viewport["\']', patched_html, re.IGNORECASE):
        vp_tag = '<meta name="viewport" content="width=device-width, initial-scale=1">'
        if re.search(r"<head\b[^>]*>", patched_html, re.IGNORECASE):
            patched_html = re.sub(r"(<head\b[^>]*>)", r"\1\n  " + vp_tag, patched_html, count=1, flags=re.IGNORECASE)
        else:
            patched_html = vp_tag + "\n" + patched_html
        ops.append("Injected responsive viewport meta tag")

    if not re.search(r"<main\b", patched_html, re.IGNORECASE):
        if re.search(r"<body\b[^>]*>", patched_html, re.IGNORECASE) and re.search(r"</body>", patched_html, re.IGNORECASE):
            patched_html = re.sub(r"(<body\b[^>]*>)", r"\1\n<main>", patched_html, count=1, flags=re.IGNORECASE)
            patched_html = re.sub(r"(</body>)", r"</main>\n\1", patched_html, count=1, flags=re.IGNORECASE)
        else:
            patched_html = f"<main>\n{patched_html}\n</main>"
        ops.append("Wrapped document content in semantic <main> landmark")

    # 10. Inject baseline typography measure, :focus-visible, and prefers-reduced-motion CSS guardrails
    guardrail_css = (
        "\n/* ExoCore Deterministic Polish Guardrails */\n"
        "body { font-size: 16px; line-height: 1.55; color: #18181b; background-color: #fafaf9; }\n"
        "p { max-width: 65ch; }\n"
        ":focus-visible { outline: 2px solid #1d4ed8; outline-offset: 2px; }\n"
        "@media (prefers-reduced-motion: reduce) {\n"
        "  *, *::before, *::after {\n"
        "    animation-duration: 0.01ms !important;\n"
        "    transition-duration: 0.01ms !important;\n"
        "  }\n"
        "}\n"
    )
    patched_css = (patched_css + guardrail_css).strip()
    ops.append("Injected base readable typography, 65ch prose measure, :focus-visible, and prefers-reduced-motion CSS")
    return patched_html, patched_css, ops


def _audit_llm_ui_smells_and_polish(params: dict[str, Any]) -> dict[str, Any]:
    html_text = _require_str(params, "html", "")
    css_text = _require_str(params, "css", "")
    if not html_text.strip() and not css_text.strip():
        raise ValueError("Provide non-empty 'html' and/or 'css' to audit")
    auto_polish = _require_bool(params, "auto_polish", False)
    color_pairs = params.get("color_pairs")
    if color_pairs is not None and not isinstance(color_pairs, list):
        raise ValueError("Parameter 'color_pairs' must be a list of {fg, bg, large_text?} objects")

    before = _audit_html_css_core(html_text, css_text, extra_color_pairs=color_pairs)
    result: dict[str, Any] = {
        **before,
        "auto_polish_applied": auto_polish,
    }
    if auto_polish:
        polished_html, polished_css, ops = _polish_html_and_css(html_text, css_text)
        after = _audit_html_css_core(polished_html, polished_css)
        before_ids = set(before["smell_ids"])
        after_ids = set(after["smell_ids"])
        result.update(
            {
                "before_score": before["taste_craft_score"],
                "after_score": after["taste_craft_score"],
                "score_delta": round(after["taste_craft_score"] - before["taste_craft_score"], 2),
                "resolved_smell_ids": sorted(before_ids - after_ids),
                "remaining_smell_ids": sorted(after_ids),
                "patch_operations": ops,
                "polished_html": polished_html,
                "polished_css": polished_css,
            }
        )
    return result


# ---------------------------------------------------------------------------
# Action 2: `synthesize_motion_and_spring_physics`
# ---------------------------------------------------------------------------

_SPRING_PRESETS: dict[str, dict[str, Any]] = {
    "snappy_ui": {
        "stiffness_k": 380.0,
        "damping_c": 30.0,
        "mass_m": 1.0,
        "description": "Responsive interactive UI spring with subtle controlled settle",
    },
    "gentle_sheet": {
        "stiffness_k": 180.0,
        "damping_c": 26.83281573,
        "mass_m": 1.0,
        "description": "Critically damped modal/bottom-sheet motion with zero bounce",
    },
    "tactile_button": {
        "stiffness_k": 520.0,
        "damping_c": 28.0,
        "mass_m": 1.0,
        "description": "Crisp underdamped tactile press/release spring",
    },
    "popover_enter": {
        "stiffness_k": 420.0,
        "damping_c": 34.0,
        "mass_m": 1.0,
        "description": "Fast anchored popover entry with tight overshoot discipline",
    },
    "drawer_slide": {
        "stiffness_k": 240.0,
        "damping_c": 31.0,
        "mass_m": 1.0,
        "description": "Smooth critically-to-slightly-overdamped navigation drawer",
    },
    "crisp_exit": {
        "stiffness_k": 460.0,
        "damping_c": 44.0,
        "mass_m": 1.0,
        "description": "Zero-bounce overdamped element exit",
    },
}


def _eval_spring_analytical(
    t: np.ndarray,
    k: float,
    c: float,
    m: float,
    v0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float, str]:
    """Exact analytical solution to m*x'' + c*x' + k*(x - 1) = 0 with x(0)=0, x'(0)=v0."""
    omega0 = math.sqrt(k / m)
    zeta = c / (2.0 * math.sqrt(k * m))
    a0 = -1.0  # y(0) = x(0) - 1

    if zeta < 1.0 - 1e-6:
        regime = "underdamped"
        omega_d = omega0 * math.sqrt(1.0 - zeta * zeta)
        b0 = (v0 + zeta * omega0 * a0) / omega_d
        env = np.exp(-zeta * omega0 * t)
        cos_t = np.cos(omega_d * t)
        sin_t = np.sin(omega_d * t)
        y = env * (a0 * cos_t + b0 * sin_t)
        dy = env * (
            (-zeta * omega0 * a0 + omega_d * b0) * cos_t
            + (-zeta * omega0 * b0 - omega_d * a0) * sin_t
        )
    elif abs(zeta - 1.0) <= 1e-6:
        regime = "critically_damped"
        b0 = v0 + omega0 * a0
        env = np.exp(-omega0 * t)
        y = (a0 + b0 * t) * env
        dy = (b0 - omega0 * (a0 + b0 * t)) * env
    else:
        regime = "overdamped"
        gamma = omega0 * math.sqrt(zeta * zeta - 1.0)
        r1 = -zeta * omega0 + gamma
        r2 = -zeta * omega0 - gamma
        c1 = (v0 - r2 * a0) / (r1 - r2)
        c2 = a0 - c1
        e1 = np.exp(r1 * t)
        e2 = np.exp(r2 * t)
        y = c1 * e1 + c2 * e2
        dy = c1 * r1 * e1 + c2 * r2 * e2

    return 1.0 + y, dy, omega0, zeta, regime


def _rk4_verify_spring(
    t_grid: np.ndarray,
    k: float,
    c: float,
    m: float,
    v0: float = 0.0,
) -> np.ndarray:
    """Independent 4th-order Runge-Kutta numerical solver to verify analytical spring."""
    n = len(t_grid)
    x_arr = np.empty(n, dtype=np.float64)
    x = 0.0
    v = v0
    x_arr[0] = x
    inv_m = 1.0 / m
    for i in range(n - 1):
        h = float(t_grid[i + 1] - t_grid[i])

        def acc(pos: float, vel: float) -> float:
            return (-c * vel - k * (pos - 1.0)) * inv_m

        k1x = v
        k1v = acc(x, v)
        k2x = v + 0.5 * h * k1v
        k2v = acc(x + 0.5 * h * k1x, v + 0.5 * h * k1v)
        k3x = v + 0.5 * h * k2v
        k3v = acc(x + 0.5 * h * k2x, v + 0.5 * h * k2v)
        k4x = v + h * k3v
        k4v = acc(x + h * k3x, v + h * k3v)
        x += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        x_arr[i + 1] = x
    return x_arr


def _eval_cubic_bezier(u: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Vectorized evaluation of CSS cubic-bezier(x1, y1, x2, y2) at normalized time u in [0, 1]."""
    cx = 3.0 * x1
    bx = 3.0 * (x2 - x1) - cx
    ax = 1.0 - cx - bx

    cy = 3.0 * y1
    by = 3.0 * (y2 - y1) - cy
    ay = 1.0 - cy - by

    s = u.copy()
    for _ in range(8):
        fx = ((ax * s + bx) * s + cx) * s - u
        dfx = (3.0 * ax * s + 2.0 * bx) * s + cx
        safe_dfx = np.where(np.abs(dfx) < 1e-7, 1e-7, dfx)
        step = np.where(np.abs(dfx) >= 1e-7, fx / safe_dfx, 0.0)
        s = np.clip(s - step, 0.0, 1.0)
    return ((ay * s + by) * s + cy) * s


def _fit_cubic_bezier_nelder_mead(u_grid: np.ndarray, y_target: np.ndarray) -> tuple[list[float], float]:
    """Pure-NumPy Nelder-Mead simplex optimizer fitting CSS cubic-bezier(x1, y1, x2, y2) to spring curve."""

    def objective(vec: np.ndarray) -> float:
        x1 = float(np.clip(vec[0], 0.0, 1.0))
        y1 = float(np.clip(vec[1], -0.5, 1.8))
        x2 = float(np.clip(vec[2], 0.0, 1.0))
        y2 = float(np.clip(vec[3], -0.5, 1.8))
        pred = _eval_cubic_bezier(u_grid, x1, y1, x2, y2)
        pen = (
            (vec[0] - x1) ** 2
            + (vec[1] - y1) ** 2
            + (vec[2] - x2) ** 2
            + (vec[3] - y2) ** 2
        ) * 10.0
        return float(np.mean((pred - y_target) ** 2)) + pen

    starts = (
        np.array([0.22, 1.0, 0.36, 1.0], dtype=np.float64),
        np.array([0.16, 1.25, 0.32, 1.0], dtype=np.float64),
        np.array([0.34, 1.45, 0.64, 1.0], dtype=np.float64),
    )

    best_params = starts[0].copy()
    best_loss = objective(best_params)

    for start in starts:
        simplex = np.tile(start, (5, 1))
        step_scales = np.array([0.12, 0.20, 0.12, 0.15], dtype=np.float64)
        for i in range(4):
            simplex[i + 1, i] += step_scales[i]
        vals = np.array([objective(pt) for pt in simplex], dtype=np.float64)

        for _ in range(110):
            order = np.argsort(vals)
            simplex = simplex[order]
            vals = vals[order]
            if vals[-1] - vals[0] < 1e-10:
                break
            centroid = np.mean(simplex[:-1], axis=0)
            xr = centroid + (centroid - simplex[-1])
            vr = objective(xr)
            if vals[0] <= vr < vals[-2]:
                simplex[-1], vals[-1] = xr, vr
            elif vr < vals[0]:
                xe = centroid + 2.0 * (xr - centroid)
                ve = objective(xe)
                if ve < vr:
                    simplex[-1], vals[-1] = xe, ve
                else:
                    simplex[-1], vals[-1] = xr, vr
            else:
                xc = centroid + 0.5 * (simplex[-1] - centroid)
                vc = objective(xc)
                if vc < vals[-1]:
                    simplex[-1], vals[-1] = xc, vc
                else:
                    simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                    vals[1:] = [objective(pt) for pt in simplex[1:]]

        if vals[0] < best_loss:
            best_loss = float(vals[0])
            best_params = simplex[0].copy()

    clamped = [
        round(float(np.clip(best_params[0], 0.0, 1.0)), 4),
        round(float(np.clip(best_params[1], -0.5, 1.8)), 4),
        round(float(np.clip(best_params[2], 0.0, 1.0)), 4),
        round(float(np.clip(best_params[3], -0.5, 1.8)), 4),
    ]
    pred_final = _eval_cubic_bezier(u_grid, clamped[0], clamped[1], clamped[2], clamped[3])
    rmse = float(np.sqrt(np.mean((pred_final - y_target) ** 2)))
    return clamped, rmse


def _rdp_simplify_curve(u_vals: np.ndarray, y_vals: np.ndarray, epsilon: float = 0.004) -> list[int]:
    """Iterative Ramer-Douglas-Peucker simplification returning sorted knot indices."""
    keep: set[int] = {0, len(u_vals) - 1}
    stack: list[tuple[int, int]] = [(0, len(u_vals) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        x0, y0 = float(u_vals[lo]), float(y_vals[lo])
        x1, y1 = float(u_vals[hi]), float(y_vals[hi])
        dx = x1 - x0
        dy = y1 - y0
        denom = math.hypot(dx, dy)
        max_dist = -1.0
        best_idx = -1
        for idx in range(lo + 1, hi):
            if denom < 1e-12:
                dist = math.hypot(float(u_vals[idx]) - x0, float(y_vals[idx]) - y0)
            else:
                dist = abs(dy * float(u_vals[idx]) - dx * float(y_vals[idx]) + x1 * y0 - y1 * x0) / denom
            if dist > max_dist:
                max_dist = dist
                best_idx = idx
        if max_dist > epsilon and best_idx != -1:
            keep.add(best_idx)
            stack.append((lo, best_idx))
            stack.append((best_idx, hi))
    return sorted(keep)


def _audit_motion_compositor_css(css_text: str, motion_role: str = "auto") -> dict[str, Any]:
    """Audit CSS transitions/keyframes for 60fps GPU-compositor purity and duration discipline."""
    if not css_text.strip():
        return {
            "audited": False,
            "compositor_pure": True,
            "compositor_score": 100.0,
            "findings": [],
            "safe_properties": [],
            "paint_properties": [],
            "layout_properties": [],
            "has_reduced_motion_fallback": True,
        }

    rules = _parse_css_rules(css_text)
    has_reduced = bool(re.search(r"prefers-reduced-motion\s*:\s*reduce", css_text, re.IGNORECASE))
    budget_map = {
        "enter": 350.0,
        "exit": 250.0,
        "micro_interaction": 180.0,
        "auto": 350.0,
    }
    max_ms = budget_map[motion_role]

    findings: list[dict[str, str]] = []
    safe_props: set[str] = set()
    paint_props: set[str] = set()
    layout_props: set[str] = set()
    found_motion = False

    for sel, decls, ctx in rules:
        if "prefers-reduced-motion" in ctx:
            continue
        if ctx == "@keyframes":
            found_motion = True
            for prop in decls:
                if prop in _LAYOUT_THRASH_PROPS and prop != "all":
                    layout_props.add(prop)
                    findings.append(
                        {
                            "code": "LAYOUT_THRASHING_PROPERTY",
                            "severity": "CRITICAL",
                            "selector": sel,
                            "detail": f"Keyframe animates layout-thrashing property `{prop}`.",
                        }
                    )
                elif prop in _COMPOSITOR_SAFE_PROPS:
                    safe_props.add(prop)
                elif prop in _PAINT_PROPS:
                    paint_props.add(prop)
            continue

        tr = decls.get("transition", "")
        tr_prop = decls.get("transition-property", "")
        tr_dur = decls.get("transition-duration", "")
        tr_ease = decls.get("transition-timing-function", "")
        anim = decls.get("animation", "")
        if not any((tr, tr_prop, anim)):
            continue
        found_motion = True

        # Split comma-separated transition segments
        segments = [s.strip() for s in tr.split(",") if s.strip()] if tr else []
        if tr_prop:
            segments.extend(p.strip() for p in tr_prop.split(",") if p.strip())

        for seg in segments:
            tokens_seg = seg.lower().split()
            prop_name = tokens_seg[0] if tokens_seg else ""
            if prop_name in _LAYOUT_THRASH_PROPS:
                layout_props.add(prop_name)
                findings.append(
                    {
                        "code": "LAYOUT_THRASHING_PROPERTY",
                        "severity": "CRITICAL",
                        "selector": sel,
                        "detail": f"Transition animates layout-thrashing property `{prop_name}` (triggers Reflow/Layout).",
                    }
                )
            elif prop_name in _COMPOSITOR_SAFE_PROPS:
                safe_props.add(prop_name)
            elif prop_name in _PAINT_PROPS:
                paint_props.add(prop_name)
                findings.append(
                    {
                        "code": "PAINT_TRIGGERING_PROPERTY",
                        "severity": "MEDIUM",
                        "selector": sel,
                        "detail": f"Transition animates paint property `{prop_name}`; prefer transform/opacity when possible.",
                    }
                )

        # Durations
        durs = _parse_duration_ms(" ".join((tr, tr_dur, anim)))
        for d_ms in durs:
            if d_ms > max_ms:
                findings.append(
                    {
                        "code": "DURATION_EXCEEDS_BUDGET",
                        "severity": "HIGH",
                        "selector": sel,
                        "detail": f"Duration {d_ms:.0f}ms exceeds {motion_role} budget ({max_ms:.0f}ms).",
                    }
                )

        # Timing curves
        timing_str = " ".join((tr, tr_ease, anim)).lower()
        if motion_role in ("enter", "auto", "micro_interaction") and re.search(r"\bease-in\b(?!-out)", timing_str):
            findings.append(
                {
                    "code": "EASE_IN_ON_ENTER",
                    "severity": "HIGH",
                    "selector": sel,
                    "detail": "Using ease-in on enter/interactive motion creates sluggish deceleration.",
                }
            )

    if found_motion and not has_reduced:
        findings.append(
            {
                "code": "MISSING_REDUCED_MOTION_FALLBACK",
                "severity": "HIGH",
                "selector": "@media",
                "detail": "Missing @media (prefers-reduced-motion: reduce) accessibility fallback.",
            }
        )

    pen = sum(
        25.0 if f["severity"] == "CRITICAL" else (15.0 if f["severity"] == "HIGH" else 6.0)
        for f in findings
    )
    critical_or_high = [f for f in findings if f["severity"] in ("CRITICAL", "HIGH")]
    return {
        "audited": True,
        "motion_role": motion_role,
        "budget_ms": max_ms,
        "compositor_pure": len(critical_or_high) == 0,
        "compositor_score": round(max(0.0, 100.0 - pen), 2),
        "finding_count": len(findings),
        "finding_codes": sorted({f["code"] for f in findings}),
        "findings": findings,
        "safe_properties": sorted(safe_props),
        "paint_properties": sorted(paint_props),
        "layout_properties": sorted(layout_props),
        "has_reduced_motion_fallback": has_reduced,
    }


def _synthesize_motion_and_spring_physics(params: dict[str, Any]) -> dict[str, Any]:
    preset_name = _require_str(params, "preset", "snappy_ui", allow_empty=False)
    if preset_name not in _SPRING_PRESETS:
        raise ValueError(f"Unknown spring preset {preset_name!r}. Valid presets: {sorted(_SPRING_PRESETS)}")
    preset_cfg = _SPRING_PRESETS[preset_name]

    k = _require_number(params, "stiffness_k", preset_cfg["stiffness_k"], strictly_positive=True, max_val=20_000.0)
    c = _require_number(params, "damping_c", preset_cfg["damping_c"], strictly_positive=True, max_val=5_000.0)
    m = _require_number(params, "mass_m", preset_cfg["mass_m"], strictly_positive=True, max_val=100.0)
    v0 = _require_number(params, "initial_velocity", 0.0, min_val=-200.0, max_val=200.0)
    tol = _require_number(params, "settling_tolerance", 0.02, min_val=0.001, max_val=0.1)
    sample_count = _require_int(params, "sample_count", 32, min_val=8, max_val=128)
    motion_role = _require_str(params, "motion_role", "auto", allow_empty=False)
    if motion_role not in ("auto", "enter", "exit", "micro_interaction"):
        raise ValueError("Parameter 'motion_role' must be one of: auto, enter, exit, micro_interaction")
    css_snippet = _require_str(params, "css", "")

    omega0 = math.sqrt(k / m)
    zeta = c / (2.0 * math.sqrt(k * m))

    # Choose generous horizon covering settling even for lightly damped or overdamped springs
    decay_rate = max(0.05, zeta * omega0 if zeta <= 1.0 else (zeta - math.sqrt(zeta * zeta - 1.0)) * omega0)
    t_horizon = min(8.0, max(0.4, (math.log(1.0 / tol) + 3.5) / decay_rate))
    dense_n = max(1200, int(t_horizon * 4000))
    t_dense = np.linspace(0.0, t_horizon, dense_n, dtype=np.float64)
    x_dense, v_dense, omega0, zeta, regime = _eval_spring_analytical(t_dense, k, c, m, v0=v0)

    # Cross-verify analytical trajectory against independent RK4 integrator
    rk4_n = 400
    t_rk4 = np.linspace(0.0, min(t_horizon, 1.5), rk4_n, dtype=np.float64)
    x_an_rk4, _, _, _, _ = _eval_spring_analytical(t_rk4, k, c, m, v0=v0)
    x_num_rk4 = _rk4_verify_spring(t_rk4, k, c, m, v0=v0)
    rk4_max_err = float(np.max(np.abs(x_an_rk4 - x_num_rk4)))

    # Peak overshoot & peak time
    peak_idx = int(np.argmax(x_dense))
    peak_val = float(x_dense[peak_idx])
    peak_overshoot_pct = max(0.0, (peak_val - 1.0) * 100.0)
    peak_time_ms = float(t_dense[peak_idx]) * 1000.0
    analytical_overshoot_pct = (
        100.0 * math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta * zeta))
        if (regime == "underdamped" and abs(v0) < 1e-12)
        else peak_overshoot_pct
    )

    # 2% settling time: last index where |x(t) - 1| > tol
    outside = np.where(np.abs(x_dense - 1.0) > tol)[0]
    if len(outside) == 0:
        settling_s = float(t_dense[1])
    else:
        last_idx = int(outside[-1])
        settling_s = float(t_dense[min(last_idx + 1, dense_n - 1)])
    settling_ms = max(20.0, settling_s * 1000.0)

    # Sample trajectory over [0, settling_s]
    t_samp = np.linspace(0.0, settling_s, sample_count, dtype=np.float64)
    x_samp, v_samp, _, _, _ = _eval_spring_analytical(t_samp, k, c, m, v0=v0)
    trajectory = [
        {
            "t_ms": round(float(t_samp[i]) * 1000.0, 2),
            "progress": round(float(x_samp[i]), 5),
            "velocity": round(float(v_samp[i]), 4),
        }
        for i in range(sample_count)
    ]

    # Normalized curve for CSS easing fits
    u_fit = np.linspace(0.0, 1.0, 81, dtype=np.float64)
    x_fit, _, _, _, _ = _eval_spring_analytical(u_fit * settling_s, k, c, m, v0=v0)
    x_fit[0] = 0.0
    x_fit[-1] = 1.0

    # RDP-simplified CSS linear(...) easing
    knot_idxs = _rdp_simplify_curve(u_fit, x_fit, epsilon=0.004)
    if len(knot_idxs) > 24:
        knot_idxs = _rdp_simplify_curve(u_fit, x_fit, epsilon=0.008)
    knot_u = u_fit[knot_idxs]
    knot_y = x_fit[knot_idxs]
    linear_interp = np.interp(u_fit, knot_u, knot_y)
    linear_rmse = float(np.sqrt(np.mean((linear_interp - x_fit) ** 2)))

    stops: list[str] = []
    for idx_pos, ki in enumerate(knot_idxs):
        val = float(x_fit[ki])
        pct = float(u_fit[ki]) * 100.0
        if idx_pos == 0:
            stops.append("0")
        elif idx_pos == len(knot_idxs) - 1:
            stops.append("1")
        else:
            stops.append(f"{val:.4f} {pct:.1f}%")
    css_linear = f"linear({', '.join(stops)})"

    # Best-fit cubic-bezier via Nelder-Mead
    cb_params, cb_rmse = _fit_cubic_bezier_nelder_mead(u_fit, x_fit)
    css_cubic_bezier = f"cubic-bezier({cb_params[0]}, {cb_params[1]}, {cb_params[2]}, {cb_params[3]})"

    # GPU compositor CSS audit
    compositor_audit = _audit_motion_compositor_css(css_snippet, motion_role=motion_role)

    rec_dur_ms = round(settling_ms, 1)
    safe_css_snippet = (
        f".motion-surface {{\n"
        f"  transition: transform {rec_dur_ms:.0f}ms {css_cubic_bezier},\n"
        f"              opacity {min(220.0, rec_dur_ms):.0f}ms cubic-bezier(0.16, 1, 0.3, 1);\n"
        f"  will-change: transform, opacity;\n"
        f"}}\n"
        f"@media (prefers-reduced-motion: reduce) {{\n"
        f"  .motion-surface {{ transition-duration: 0.01ms !important; }}\n"
        f"}}"
    )

    return {
        "preset": preset_name,
        "parameters": {
            "stiffness_k": round(k, 4),
            "damping_c": round(c, 4),
            "mass_m": round(m, 4),
            "initial_velocity": round(v0, 4),
        },
        "physics": {
            "natural_frequency_rad_s": round(omega0, 6),
            "damping_ratio_zeta": round(zeta, 6),
            "regime": regime,
            "peak_value": round(peak_val, 6),
            "peak_overshoot_pct": round(peak_overshoot_pct, 4),
            "analytical_overshoot_pct": round(analytical_overshoot_pct, 4),
            "peak_time_ms": round(peak_time_ms, 2),
            "settling_time_2pct_ms": round(settling_ms, 2),
            "analytical_rk4_max_error": round(rk4_max_err, 8),
        },
        "easing": {
            "css_linear": css_linear,
            "linear_stop_count": len(knot_idxs),
            "linear_easing_rmse": round(linear_rmse, 6),
            "cubic_bezier_params": cb_params,
            "css_cubic_bezier": css_cubic_bezier,
            "cubic_bezier_rmse": round(cb_rmse, 6),
            "recommended_duration_ms": rec_dur_ms,
        },
        "trajectory": trajectory,
        "compositor_audit": compositor_audit,
        "safe_css_snippet": safe_css_snippet,
    }


# ---------------------------------------------------------------------------
# Action 3: `compile_design_md_and_tokens` (6 Clean-Room Presets + OKLCH)
# ---------------------------------------------------------------------------

_DESIGN_PRESETS: dict[str, dict[str, Any]] = {
    "precision_minimal": {
        "label": "Precision Minimal",
        "ethos": "Architectural restraint, hairline 1px structure, generous negative space, and calibrated cobalt signals.",
        "default_mode": "light",
        "default_density": "balanced",
        "accent_hex": "#1d4ed8",
        "neutral_hue": 245.0,
        "neutral_chroma": 0.008,
        "type_ratio": 1.25,
        "font_display": '"SF Pro Display", "Segoe UI", system-ui, -apple-system, sans-serif',
        "font_body": '"SF Pro Text", "Segoe UI", system-ui, -apple-system, sans-serif',
        "font_mono": '"SF Mono", ui-monospace, "Cascadia Code", Menlo, monospace',
        "radius_sm": 4,
        "radius_md": 6,
        "radius_lg": 10,
        "spring_preset": "snappy_ui",
    },
    "swiss_editorial": {
        "label": "Swiss Editorial",
        "ethos": "Asymmetric modular grid discipline, stark ink-on-paper contrast, crisp 2px corners, and vermilion accents.",
        "default_mode": "light",
        "default_density": "airy",
        "accent_hex": "#c8231a",
        "neutral_hue": 80.0,
        "neutral_chroma": 0.005,
        "type_ratio": 1.333,
        "font_display": '"Helvetica Neue", "Neue Haas Grotesk", Arial, system-ui, sans-serif',
        "font_body": 'Georgia, "Iowan Old Style", "Times New Roman", serif',
        "font_mono": 'ui-monospace, "SF Mono", Menlo, monospace',
        "radius_sm": 0,
        "radius_md": 2,
        "radius_lg": 4,
        "spring_preset": "gentle_sheet",
    },
    "technical_instrument": {
        "label": "Technical Instrument",
        "ethos": "Precision telemetry workstation, deep calibrated slate surfaces, tabular numerals, and teal-signal focus.",
        "default_mode": "dark",
        "default_density": "compact",
        "accent_hex": "#0d9488",
        "neutral_hue": 230.0,
        "neutral_chroma": 0.012,
        "type_ratio": 1.20,
        "font_display": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "font_body": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "font_mono": 'ui-monospace, "SF Mono", "Cascadia Mono", Menlo, monospace',
        "radius_sm": 2,
        "radius_md": 4,
        "radius_lg": 6,
        "spring_preset": "tactile_button",
    },
    "warm_print": {
        "label": "Warm Print",
        "ethos": "Archival warm stone paper, tactile serif display rhythm, terracotta ink accents, and calm reading cadence.",
        "default_mode": "light",
        "default_density": "airy",
        "accent_hex": "#9a3412",
        "neutral_hue": 72.0,
        "neutral_chroma": 0.013,
        "type_ratio": 1.25,
        "font_display": '"Iowan Old Style", "Palatino Linotype", Georgia, serif',
        "font_body": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "font_mono": 'ui-monospace, "SF Mono", Menlo, monospace',
        "radius_sm": 4,
        "radius_md": 8,
        "radius_lg": 12,
        "spring_preset": "gentle_sheet",
    },
    "high_density_dashboard": {
        "label": "High-Density Dashboard",
        "ethos": "Information-dense operational console prioritizing scan speed, 4px rhythm, tabular metrics, and zero chrome bloat.",
        "default_mode": "dark",
        "default_density": "compact",
        "accent_hex": "#0284c7",
        "neutral_hue": 240.0,
        "neutral_chroma": 0.010,
        "type_ratio": 1.15,
        "font_display": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "font_body": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "font_mono": 'ui-monospace, "SF Mono", Menlo, monospace',
        "radius_sm": 2,
        "radius_md": 4,
        "radius_lg": 6,
        "spring_preset": "popover_enter",
    },
    "hardware_studio": {
        "label": "Hardware Studio",
        "ethos": "Machined anodized aluminum surfaces, subtle tactile hairline highlights, precision grids, and cobalt focus.",
        "default_mode": "light",
        "default_density": "balanced",
        "accent_hex": "#2563eb",
        "neutral_hue": 250.0,
        "neutral_chroma": 0.007,
        "type_ratio": 1.25,
        "font_display": '"SF Pro Display", system-ui, -apple-system, sans-serif',
        "font_body": '"SF Pro Text", system-ui, -apple-system, sans-serif',
        "font_mono": '"SF Mono", ui-monospace, Menlo, monospace',
        "radius_sm": 4,
        "radius_md": 8,
        "radius_lg": 14,
        "spring_preset": "drawer_slide",
    },
}

_RAMP_STOPS: tuple[tuple[str, float, float], ...] = (
    ("50", 0.985, 0.14),
    ("100", 0.955, 0.24),
    ("200", 0.900, 0.42),
    ("300", 0.820, 0.64),
    ("400", 0.710, 0.86),
    ("500", 0.590, 1.00),
    ("600", 0.490, 0.96),
    ("700", 0.400, 0.84),
    ("800", 0.310, 0.68),
    ("900", 0.230, 0.50),
    ("950", 0.155, 0.36),
)


def _generate_oklch_ramp(hue_deg: float, peak_chroma: float, *, is_neutral: bool = False) -> dict[str, dict[str, Any]]:
    ramp: dict[str, dict[str, Any]] = {}
    for stop, l_target, c_weight in _RAMP_STOPS:
        c_desired = (peak_chroma * (0.55 + 0.45 * c_weight)) if is_neutral else (peak_chroma * c_weight)
        srgb, c_actual = _oklch_gamut_map_srgb(l_target, c_desired, hue_deg)
        hex_val = _srgb_to_hex(srgb)
        l_f, c_f, h_f = _srgb_to_oklch(_hex_to_srgb(hex_val))
        ramp[stop] = {
            "hex": hex_val,
            "oklch": _oklch_css_str(l_f, c_f, h_f),
            "L": round(l_f, 4),
            "C": round(c_f, 4),
            "h": round(h_f, 2),
        }
    return ramp


def _build_fluid_type_scale(type_ratio: float, density: str) -> dict[str, dict[str, Any]]:
    base_px = {"compact": 14.5, "balanced": 16.0, "airy": 16.5}[density]
    steps: tuple[tuple[str, int, float, str], ...] = (
        ("xs", -2, 1.45, "0.02em"),
        ("sm", -1, 1.45, "0.005em"),
        ("base", 0, 1.55, "0em"),
        ("lg", 1, 1.45, "-0.008em"),
        ("xl", 2, 1.32, "-0.015em"),
        ("2xl", 3, 1.22, "-0.020em"),
        ("3xl", 4, 1.15, "-0.025em"),
        ("4xl", 5, 1.08, "-0.030em"),
    )
    vw_min, vw_max = 375.0, 1280.0
    scale: dict[str, dict[str, Any]] = {}
    for name, exp, lh, tracking in steps:
        max_px = max(12.0, base_px * (type_ratio ** exp))
        mobile_ratio = 1.0 + (type_ratio - 1.0) * 0.72 if exp > 1 else type_ratio
        min_px = max(12.0, min(max_px, base_px * (mobile_ratio ** exp)))
        if name == "base":
            min_px = max(14.0, min_px)
            max_px = max(14.5, max_px)
        min_rem = min_px / 16.0
        max_rem = max_px / 16.0
        if abs(max_px - min_px) < 0.25:
            clamp_expr = f"{max_rem:.3f}rem"
        else:
            slope_vw = ((max_px - min_px) / (vw_max - vw_min)) * 100.0
            intercept_rem = (min_px - (slope_vw / 100.0) * vw_min) / 16.0
            sign = "+" if slope_vw >= 0 else "-"
            clamp_expr = f"clamp({min_rem:.3f}rem, {intercept_rem:.3f}rem {sign} {abs(slope_vw):.3f}vw, {max_rem:.3f}rem)"
        scale[name] = {
            "min_px": round(min_px, 2),
            "max_px": round(max_px, 2),
            "clamp": clamp_expr,
            "line_height": lh,
            "letter_spacing": tracking,
        }
    return scale


def _build_spacing_scale(density: str) -> dict[str, str]:
    mult = {"compact": 0.75, "balanced": 1.0, "airy": 1.25}[density]
    base_units = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
    out: dict[str, str] = {}
    for u in base_units:
        raw_px = u * 4.0 * mult
        snapped = max(4, int(round(raw_px / 4.0)) * 4)
        out[f"space-{u}"] = f"{snapped}px"
    return out


def _compile_design_md_and_tokens(params: dict[str, Any]) -> dict[str, Any]:
    preset_name = _require_str(params, "preset", "precision_minimal", allow_empty=False)
    if preset_name not in _DESIGN_PRESETS:
        raise ValueError(f"Unknown design preset {preset_name!r}. Valid presets: {sorted(_DESIGN_PRESETS)}")
    cfg = _DESIGN_PRESETS[preset_name]

    brand_name = _require_str(params, "brand_name", f"{cfg['label']} System", allow_empty=False).strip()
    if len(brand_name) > 120:
        raise ValueError("Parameter 'brand_name' must be <= 120 characters")
    accent_hex = _normalize_hex(_require_str(params, "accent_hex", cfg["accent_hex"], allow_empty=False))
    mode = _require_str(params, "mode", cfg["default_mode"], allow_empty=False).lower()
    if mode not in ("light", "dark"):
        raise ValueError("Parameter 'mode' must be 'light' or 'dark'")
    density = _require_str(params, "density", cfg["default_density"], allow_empty=False).lower()
    if density not in ("airy", "balanced", "compact"):
        raise ValueError("Parameter 'density' must be 'airy', 'balanced', or 'compact'")
    type_ratio = _require_number(params, "type_ratio", cfg["type_ratio"], min_val=1.08, max_val=1.618)

    # Exact sRGB -> Linear RGB -> CIE XYZ -> OKLab -> OKLCH round-trip verification
    seed_srgb = _hex_to_srgb(accent_hex)
    seed_l, seed_c, seed_h = _srgb_to_oklch(seed_srgb)
    recovered_srgb = _oklab_to_srgb(_oklch_to_oklab(seed_l, seed_c, seed_h))
    roundtrip_err = float(np.max(np.abs(seed_srgb - recovered_srgb)))

    neutral_ramp = _generate_oklch_ramp(cfg["neutral_hue"], cfg["neutral_chroma"], is_neutral=True)
    accent_ramp = _generate_oklch_ramp(seed_h, max(0.08, min(0.24, seed_c)), is_neutral=False)
    status_ramps = {
        "success": _generate_oklch_ramp(148.0, 0.14, is_neutral=False),
        "warning": _generate_oklch_ramp(75.0, 0.15, is_neutral=False),
        "danger": _generate_oklch_ramp(25.0, 0.18, is_neutral=False),
    }

    # Build semantic surfaces & WCAG-guaranteed ink pairings
    if mode == "light":
        bg_canvas = neutral_ramp["50"]["hex"]
        bg_surface = "#ffffff"
        bg_elevated = neutral_ramp["100"]["hex"]
        bg_subtle = neutral_ramp["200"]["hex"]
        bg_accent = accent_ramp["600"]["hex"]
        bg_accent_soft = accent_ramp["100"]["hex"]
        border_subtle = neutral_ramp["200"]["hex"]
        border_strong = neutral_ramp["300"]["hex"]
        ink_primary_seed = (0.18, cfg["neutral_chroma"], cfg["neutral_hue"])
        ink_secondary_seed = (0.38, cfg["neutral_chroma"], cfg["neutral_hue"])
        ink_muted_seed = (0.48, cfg["neutral_chroma"], cfg["neutral_hue"])
        accent_text_seed = (0.44, max(0.11, seed_c * 0.85), seed_h)
        on_accent_seed = (0.985, 0.004, seed_h)
    else:
        bg_canvas = neutral_ramp["950"]["hex"]
        bg_surface = neutral_ramp["900"]["hex"]
        bg_elevated = neutral_ramp["800"]["hex"]
        bg_subtle = neutral_ramp["700"]["hex"]
        bg_accent = accent_ramp["500"]["hex"]
        bg_accent_soft = accent_ramp["900"]["hex"]
        border_subtle = neutral_ramp["800"]["hex"]
        border_strong = neutral_ramp["700"]["hex"]
        ink_primary_seed = (0.955, cfg["neutral_chroma"], cfg["neutral_hue"])
        ink_secondary_seed = (0.80, cfg["neutral_chroma"], cfg["neutral_hue"])
        ink_muted_seed = (0.70, cfg["neutral_chroma"], cfg["neutral_hue"])
        accent_text_seed = (0.74, max(0.10, seed_c * 0.85), seed_h)
        on_accent_seed = (0.14, 0.01, seed_h)

    # Guarantee AAA (>= 7.0) for primary text against canvas/surface/elevated,
    # and AA (>= 4.5) for secondary, muted, accent_text, and text_on_accent!
    ref_surface = bg_elevated if mode == "dark" else bg_elevated
    text_primary, _, _ = _solve_wcag_foreground(*ink_primary_seed, ref_surface, 7.2)
    # Also ensure primary meets AAA on bg_canvas and bg_surface
    for bg_ref in (bg_canvas, bg_surface, bg_elevated):
        if _wcag_contrast_ratio(text_primary, bg_ref) < 7.0:
            l_p, c_p, h_p = _srgb_to_oklch(_hex_to_srgb(text_primary))
            text_primary, _, _ = _solve_wcag_foreground(l_p, c_p, h_p, bg_ref, 7.2)

    text_secondary, _, _ = _solve_wcag_foreground(*ink_secondary_seed, ref_surface, 4.8)
    for bg_ref in (bg_canvas, bg_surface, bg_elevated):
        if _wcag_contrast_ratio(text_secondary, bg_ref) < 4.5:
            l_s, c_s, h_s = _srgb_to_oklch(_hex_to_srgb(text_secondary))
            text_secondary, _, _ = _solve_wcag_foreground(l_s, c_s, h_s, bg_ref, 4.8)

    text_muted, _, _ = _solve_wcag_foreground(*ink_muted_seed, bg_surface, 4.6)
    for bg_ref in (bg_canvas, bg_surface):
        if _wcag_contrast_ratio(text_muted, bg_ref) < 4.5:
            l_m, c_m, h_m = _srgb_to_oklch(_hex_to_srgb(text_muted))
            text_muted, _, _ = _solve_wcag_foreground(l_m, c_m, h_m, bg_ref, 4.6)

    accent_text, _, _ = _solve_wcag_foreground(*accent_text_seed, bg_surface, 4.7)
    for bg_ref in (bg_canvas, bg_surface):
        if _wcag_contrast_ratio(accent_text, bg_ref) < 4.5:
            l_a, c_a, h_a = _srgb_to_oklch(_hex_to_srgb(accent_text))
            accent_text, _, _ = _solve_wcag_foreground(l_a, c_a, h_a, bg_ref, 4.7)

    text_on_accent, _, _ = _solve_wcag_foreground(*on_accent_seed, bg_accent, 4.7)
    focus_ring = accent_text

    semantic_colors = {
        "bg_canvas": bg_canvas,
        "bg_surface": bg_surface,
        "bg_elevated": bg_elevated,
        "bg_subtle": bg_subtle,
        "bg_accent": bg_accent,
        "bg_accent_soft": bg_accent_soft,
        "text_primary": text_primary,
        "text_secondary": text_secondary,
        "text_muted": text_muted,
        "text_on_accent": text_on_accent,
        "accent_text": accent_text,
        "border_subtle": border_subtle,
        "border_strong": border_strong,
        "focus_ring": focus_ring,
    }

    # Verify every semantic foreground/background pair programmatically
    verified_pairs_spec: tuple[tuple[str, str, str, float], ...] = (
        ("text_primary_on_canvas", text_primary, bg_canvas, 7.0),
        ("text_primary_on_surface", text_primary, bg_surface, 7.0),
        ("text_primary_on_elevated", text_primary, bg_elevated, 7.0),
        ("text_secondary_on_canvas", text_secondary, bg_canvas, 4.5),
        ("text_secondary_on_surface", text_secondary, bg_surface, 4.5),
        ("text_secondary_on_elevated", text_secondary, bg_elevated, 4.5),
        ("text_muted_on_canvas", text_muted, bg_canvas, 4.5),
        ("text_muted_on_surface", text_muted, bg_surface, 4.5),
        ("accent_text_on_canvas", accent_text, bg_canvas, 4.5),
        ("accent_text_on_surface", accent_text, bg_surface, 4.5),
        ("text_on_accent", text_on_accent, bg_accent, 4.5),
    )
    pair_results: list[dict[str, Any]] = []
    for pair_name, fg_h, bg_h, target in verified_pairs_spec:
        cr = _wcag_contrast_ratio(fg_h, bg_h)
        pair_results.append(
            {
                "pair": pair_name,
                "fg": fg_h,
                "bg": bg_h,
                "contrast_ratio": round(cr, 3),
                "target_ratio": target,
                "grade": _wcag_grade(cr),
                "aa_pass": cr >= 4.5,
                "aaa_pass": cr >= 7.0,
                "target_pass": cr >= target,
            }
        )

    wcag_audit = {
        "pairs_checked": len(pair_results),
        "all_aa_passed": all(p["aa_pass"] for p in pair_results),
        "primary_aaa_passed": all(p["aaa_pass"] for p in pair_results if p["target_ratio"] >= 7.0),
        "all_targets_passed": all(p["target_pass"] for p in pair_results),
        "min_contrast_ratio": round(min(p["contrast_ratio"] for p in pair_results), 3),
        "pairs": pair_results,
    }

    type_scale = _build_fluid_type_scale(type_ratio, density)
    spacing_scale = _build_spacing_scale(density)
    spring_spec = _synthesize_motion_and_spring_physics({"preset": cfg["spring_preset"]})

    shadow_alpha = "0.28" if mode == "dark" else "0.06"
    shadow_alpha_lg = "0.42" if mode == "dark" else "0.10"
    elevation = {
        "elevation-0": "none",
        "elevation-1": f"0 1px 2px rgba(0, 0, 0, {shadow_alpha})",
        "elevation-2": f"0 4px 12px rgba(0, 0, 0, {shadow_alpha}), 0 1px 2px rgba(0, 0, 0, {shadow_alpha})",
        "elevation-3": f"0 12px 28px rgba(0, 0, 0, {shadow_alpha_lg}), 0 2px 6px rgba(0, 0, 0, {shadow_alpha})",
    }
    radii = {
        "radius-sm": f"{cfg['radius_sm']}px",
        "radius-md": f"{cfg['radius_md']}px",
        "radius-lg": f"{cfg['radius_lg']}px",
    }
    motion_vars = {
        "duration-micro": "140ms",
        "duration-fast": "200ms",
        "duration-base": f"{spring_spec['easing']['recommended_duration_ms']:.0f}ms",
        "duration-slow": "320ms",
        "ease-out-expo": "cubic-bezier(0.16, 1, 0.3, 1)",
        "ease-spring": spring_spec["easing"]["css_cubic_bezier"],
    }

    # Build tokens.css (zero external URLs, strictly safe for inline <style> embedding)
    safe_css_brand = re.sub(r"[<>/*\r\n]+", " ", brand_name).strip() or "Design System"
    css_lines: list[str] = [
        f"/* {safe_css_brand} Design System Custom Properties ({preset_name} / {mode} / {density}) */",
        ":root {",
        "  /* Neutral OKLCH Ramp (50..950) */",
    ]
    for stop, info in neutral_ramp.items():
        css_lines.append(f"  --neutral-{stop}: {info['hex']}; /* {info['oklch']} */")
    css_lines.append("  /* Accent OKLCH Ramp (50..950) */")
    for stop, info in accent_ramp.items():
        css_lines.append(f"  --accent-{stop}: {info['hex']}; /* {info['oklch']} */")
    css_lines.append("  /* Semantic Surface, Ink & Border Roles (WCAG 2.1 Verified) */")
    for role_key, hex_v in semantic_colors.items():
        css_name = role_key.replace("_", "-")
        l_v, c_v, h_v = _srgb_to_oklch(_hex_to_srgb(hex_v))
        css_lines.append(f"  --color-{css_name}: {hex_v}; /* {_oklch_css_str(l_v, c_v, h_v)} */")
    css_lines.append("  /* Typography */")
    css_lines.append(f"  --font-display: {cfg['font_display']};")
    css_lines.append(f"  --font-body: {cfg['font_body']};")
    css_lines.append(f"  --font-mono: {cfg['font_mono']};")
    for size_key, t_info in type_scale.items():
        css_lines.append(f"  --text-{size_key}: {t_info['clamp']};")
    css_lines.append("  /* 4px/8px Spacing Rhythm */")
    for sp_key, sp_val in spacing_scale.items():
        css_lines.append(f"  --{sp_key}: {sp_val};")
    css_lines.append("  /* Radii & Elevation */")
    for r_key, r_val in radii.items():
        css_lines.append(f"  --{r_key}: {r_val};")
    for el_key, el_val in elevation.items():
        css_lines.append(f"  --{el_key}: {el_val};")
    css_lines.append("  /* Motion Timing */")
    for m_key, m_val in motion_vars.items():
        css_lines.append(f"  --motion-{m_key}: {m_val};")
    css_lines.append("}")
    css_lines.append("")
    css_lines.append("@media (prefers-reduced-motion: reduce) {")
    css_lines.append("  :root { --motion-duration-micro: 0.01ms; --motion-duration-fast: 0.01ms; --motion-duration-base: 0.01ms; --motion-duration-slow: 0.01ms; }")
    css_lines.append("}")
    tokens_css = "\n".join(css_lines)

    # Build W3C Design Tokens JSON structure
    tokens_json: dict[str, Any] = {
        "$schema": "w3c-design-tokens-format-draft",
        "meta": {
            "brand": brand_name,
            "preset": preset_name,
            "mode": mode,
            "density": density,
            "type_ratio": round(type_ratio, 4),
        },
        "color": {
            "neutral": {
                stop: {"$type": "color", "$value": info["hex"], "$description": info["oklch"]}
                for stop, info in neutral_ramp.items()
            },
            "accent": {
                stop: {"$type": "color", "$value": info["hex"], "$description": info["oklch"]}
                for stop, info in accent_ramp.items()
            },
            "semantic": {
                role_key: {"$type": "color", "$value": hex_v}
                for role_key, hex_v in semantic_colors.items()
            },
        },
        "typography": {
            "family": {
                "display": {"$type": "fontFamily", "$value": cfg["font_display"]},
                "body": {"$type": "fontFamily", "$value": cfg["font_body"]},
                "mono": {"$type": "fontFamily", "$value": cfg["font_mono"]},
            },
            "scale": {
                k: {"$type": "dimension", "$value": v["clamp"], "$description": f"lh={v['line_height']} track={v['letter_spacing']}"}
                for k, v in type_scale.items()
            },
        },
        "spacing": {k: {"$type": "dimension", "$value": v} for k, v in spacing_scale.items()},
        "radius": {k: {"$type": "dimension", "$value": v} for k, v in radii.items()},
        "elevation": {k: {"$type": "shadow", "$value": v} for k, v in elevation.items()},
        "motion": {k: {"$type": "cubicBezier" if "ease" in k else "duration", "$value": v} for k, v in motion_vars.items()},
    }

    # Build DESIGN.md specification
    wcag_rows = "\n".join(
        f"| `{p['pair']}` | `{p['fg']}` | `{p['bg']}` | **{p['contrast_ratio']:.2f}:1** | {p['grade']} |"
        for p in pair_results
    )
    type_rows = "\n".join(
        f"| `--text-{k}` | `{v['clamp']}` | {v['min_px']}px -> {v['max_px']}px | {v['line_height']} | `{v['letter_spacing']}` |"
        for k, v in type_scale.items()
    )
    design_md = f"""# DESIGN.md — {brand_name}

> Preset: `{preset_name}` ({cfg['label']}) | Mode: `{mode}` | Density: `{density}` | Type Ratio: `{type_ratio:.3f}`

## 1. Visual Ethos
{cfg['ethos']}

## 2. Calibrated OKLCH Color System & WCAG 2.1 Contract
Seed accent `{accent_hex}` (`{_oklch_css_str(seed_l, seed_c, seed_h)}`) expanded into perceptually uniform, gamut-mapped 11-step neutral and accent ramps (`50..950`).

| Semantic Pair | Foreground | Background | Contrast Ratio | WCAG Grade |
| :--- | :--- | :--- | ---: | :--- |
{wcag_rows}

## 3. Fluid Modular Typography (`clamp()`)
- Display: `{cfg['font_display']}`
- Body: `{cfg['font_body']}`
- Mono: `{cfg['font_mono']}` (enable `font-variant-numeric: tabular-nums` on telemetry and tables)

| Step | CSS Value | Viewport Range (375px -> 1280px) | Line Height | Tracking |
| :--- | :--- | :--- | ---: | :--- |
{type_rows}

## 4. Spacing, Radii & Hairline Elevation
- Spacing rhythm: `{spacing_scale['space-1']}`, `{spacing_scale['space-2']}`, `{spacing_scale['space-4']}`, `{spacing_scale['space-6']}`, `{spacing_scale['space-8']}`, `{spacing_scale['space-12']}`, `{spacing_scale['space-16']}`
- Corner radii: sm `{radii['radius-sm']}`, md `{radii['radius-md']}`, lg `{radii['radius-lg']}`
- Elevation: hairline `1px solid var(--color-border-subtle)` + subtle stepped shadows (`--elevation-1`..`--elevation-3`).

## 5. Motion Discipline (60fps GPU-Compositor Only)
- Primary spring (`{cfg['spring_preset']}`): `{motion_vars['ease-spring']}` over `{motion_vars['duration-base']}`
- Enter curve: `{motion_vars['ease-out-expo']}` (`<= 300ms`); Exit curve: `<= 220ms`; Micro-interactions: `<= 160ms`.
- Always honor `@media (prefers-reduced-motion: reduce)`.

## 6. Agent Implementation Guardrails (DO / DO NOT)

### DO
- DO bind every color, font size, radius, and spacing value to CSS custom properties from `tokens.css`.
- DO maintain exact WCAG 2.1 contrast (`>= 7.0:1` primary text, `>= 4.5:1` secondary/muted/accent ink).
- DO use native semantic HTML5 landmarks (`<header>`, `<nav>`, `<main>`, `<footer>`) and `<button>` / `<dialog>` / `<details>`.
- DO constrain prose blocks to `55ch..68ch` and provide a visible `:focus-visible` ring on every control.
- DO animate strictly `transform`, `opacity`, and `clip-path`.

### DO NOT
- DO NOT nest cards inside cards; flatten inner hierarchy with spacing or 1px hairline dividers.
- DO NOT use purple/indigo gradient cliches, gradient-clipped headlines, glowing radial orbs, or blinking status dots.
- DO NOT stuff headings or navigation links with decorative emojis, sparkles, or `01 //` numbered eyebrows.
- DO NOT animate layout-thrashing properties (`width`, `height`, `top`, `left`, `margin`, `padding`, `all`) or use `ease-in` on enters.
- DO NOT write hype buzzwords ("supercharge", "unleash", "seamless", "game-changing", "AI-powered") or vague CTAs ("Learn More").
"""

    return {
        "brand_name": brand_name,
        "preset": preset_name,
        "mode": mode,
        "density": density,
        "type_ratio": round(type_ratio, 4),
        "seed_accent": {
            "hex": accent_hex,
            "oklch": _oklch_css_str(seed_l, seed_c, seed_h),
            "L": round(seed_l, 5),
            "C": round(seed_c, 5),
            "h": round(seed_h, 2),
        },
        "oklch_roundtrip_max_error": round(roundtrip_err, 12),
        "color_ramps": {
            "neutral": neutral_ramp,
            "accent": accent_ramp,
            "status": status_ramps,
        },
        "semantic_colors": semantic_colors,
        "wcag_audit": wcag_audit,
        "type_scale": type_scale,
        "spacing_scale": spacing_scale,
        "radii": radii,
        "elevation": elevation,
        "motion_vars": motion_vars,
        "design_md": design_md,
        "tokens_css": tokens_css,
        "tokens_json": tokens_json,
    }


# ---------------------------------------------------------------------------
# Action 4: `scan_modern_web_guidance` (20 Legacy Patterns -> Baseline Native)
# ---------------------------------------------------------------------------

_LEGACY_PATTERNS_20: tuple[dict[str, Any], ...] = (
    {
        "id": "LEGACY_01_JS_ACCORDION_TOGGLE",
        "category": "html_controls",
        "severity": "MEDIUM",
        "title": "JavaScript accordion / disclosure height-toggle state",
        "target": "html_js",
        "regex": re.compile(
            r"(?:accordion|collapsible|toggleAccordion|aria-expanded[^;\n]{0,40}classList\.toggle|style\.maxHeight\s*=)",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Widely Available (details/summary) + Exclusive name",
        "replacement_api": "Native <details name='group'><summary>...</summary>...</details> + ::details-content",
        "modern_snippet": "<details name=\"faq\"><summary>Specifications</summary><p>Zero-JS disclosure.</p></details>",
        "estimated_bytes_saved": 1400,
    },
    {
        "id": "LEGACY_02_CUSTOM_MODAL_BACKDROP",
        "category": "html_controls",
        "severity": "HIGH",
        "title": "Custom z-index modal overlay / backdrop div",
        "target": "html_css",
        "regex": re.compile(
            r"(?:modal-backdrop|modal-overlay|class\s*=\s*['\"][^'\"]*\bmodal\b|z-index\s*:\s*(?:999|9999|10000))",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Widely Available (2022)",
        "replacement_api": "Native <dialog> with showModal(), close(), and ::backdrop",
        "modern_snippet": "<dialog id=\"dlg\"><form method=\"dialog\"><button>Close</button></form></dialog>",
        "estimated_bytes_saved": 2200,
    },
    {
        "id": "LEGACY_03_CUSTOM_POPOVER_TOOLTIP",
        "category": "html_controls",
        "severity": "MEDIUM",
        "title": "Manual click-outside JS dropdown or popover positioning",
        "target": "html_js",
        "regex": re.compile(
            r"(?:dropdown-menu|popover-content|tooltip-popup|document\.addEventListener\(\s*['\"]click['\"])",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Newly Available (2024)",
        "replacement_api": "HTML Popover API (popover, popovertarget, :popover-open)",
        "modern_snippet": "<button popovertarget=\"menu\">Options</button><div id=\"menu\" popover>Menu items</div>",
        "estimated_bytes_saved": 1600,
    },
    {
        "id": "LEGACY_04_JS_RESIZE_COMPONENT_QUERY",
        "category": "css_layout",
        "severity": "MEDIUM",
        "title": "JS window resize / ResizeObserver breakpoint class swapping",
        "target": "js_css",
        "regex": re.compile(
            r"(?:window\.addEventListener\(\s*['\"]resize['\"]|onresize\s*=|new\s+ResizeObserver\b)",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Widely Available (2023)",
        "replacement_api": "CSS Container Queries (@container (min-width: 28rem))",
        "modern_snippet": ".card-wrap { container-type: inline-size; } @container (min-width: 28rem) { .card { display: grid; } }",
        "estimated_bytes_saved": 1200,
    },
    {
        "id": "LEGACY_05_JS_PARENT_CLASS_TOGGLE",
        "category": "css_selectors",
        "severity": "LOW",
        "title": "JS parentElement / closest() class toggling from child state",
        "target": "js",
        "regex": re.compile(
            r"(?:parentElement\.classList|parentNode\.classList|\.closest\([^)]+\)\.classList)",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Newly Available (2023)",
        "replacement_api": "CSS :has() relational pseudo-class",
        "modern_snippet": ".field:has(input:invalid) { border-color: var(--color-danger); }",
        "estimated_bytes_saved": 800,
    },
    {
        "id": "LEGACY_06_PADDING_ASPECT_RATIO_HACK",
        "category": "css_layout",
        "severity": "MEDIUM",
        "title": "Padding-bottom percentage aspect-ratio wrapper hack",
        "target": "css_html",
        "regex": re.compile(
            r"padding-(?:bottom|top)\s*:\s*(?:56\.25|75|66\.6[67]|100)%",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Widely Available (2021)",
        "replacement_api": "Native CSS aspect-ratio property",
        "modern_snippet": ".media-frame { aspect-ratio: 16 / 9; width: 100%; }",
        "estimated_bytes_saved": 320,
    },
    {
        "id": "LEGACY_07_FLOAT_CLEARFIX_TABLE_LAYOUT",
        "category": "css_layout",
        "severity": "HIGH",
        "title": "Float / clearfix / display:table-cell layout hack",
        "target": "css_html",
        "regex": re.compile(
            r"(?:\bfloat\s*:\s*(?:left|right)|\bclearfix\b|\bclear\s*:\s*both\b|display\s*:\s*table-cell\b)",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Widely Available (CSS Grid / Subgrid / Flexbox gap)",
        "replacement_api": "CSS Grid (display: grid; grid-template-columns: subgrid) & Flexbox gap",
        "modern_snippet": ".layout { display: grid; grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr)); gap: 1.5rem; }",
        "estimated_bytes_saved": 900,
    },
    {
        "id": "LEGACY_08_LEGACY_COLOR_PREPROCESSOR_RGBA",
        "category": "css_color",
        "severity": "LOW",
        "title": "Legacy Sass darken()/lighten() or hardcoded rgba() tint stacks",
        "target": "css",
        "regex": re.compile(
            r"(?:\b(?:darken|lighten|fade-in|fade-out)\s*\(|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0?\.\d+\s*\))",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Newly Available (2023)",
        "replacement_api": "CSS oklch() + color-mix(in oklch, var(--accent) 85%, black)",
        "modern_snippet": ".btn:hover { background: color-mix(in oklch, var(--accent-600) 88%, black); }",
        "estimated_bytes_saved": 480,
    },
    {
        "id": "LEGACY_09_MANUAL_FOCUS_TRAP",
        "category": "accessibility",
        "severity": "HIGH",
        "title": "Manual Tab-key focus-trapping loop in JavaScript",
        "target": "js",
        "regex": re.compile(
            r"(?:focusTrap|trapFocus|focusableElements|key\s*===?\s*['\"]Tab['\"])",
            re.IGNORECASE,
        ),
        "baseline_status": "Baseline Widely Available (2023)",
        "replacement_api": "Native HTML `inert` attribute + <dialog>.showModal()",
        "modern_snippet": "mainEl.inert = true; dialogEl.showModal();",
        "estimated_bytes_saved": 1800,
    },
    {
        "id": "LEGACY_10_XMLHTTPREQUEST",
        "category": "javascript_web_api",
        "severity": "HIGH",
        "title": "Legacy XMLHttpRequest networking API",
        "target": "js",
        "regex": re.compile(r"\bXMLHttpRequest\b"),
        "baseline_status": "Baseline Widely Available",
        "replacement_api": "Native fetch() with AbortController",
        "modern_snippet": "const res = await fetch('/api/data', { signal: AbortSignal.timeout(5000) });",
        "estimated_bytes_saved": 650,
    },
    {
        "id": "LEGACY_11_VAR_DECLARATIONS",
        "category": "javascript_web_api",
        "severity": "LOW",
        "title": "Function-scoped `var` variable declarations",
        "target": "js",
        "regex": re.compile(r"\bvar\s+[a-zA-Z_$][a-zA-Z0-9_$]*\s*[=;]"),
        "baseline_status": "Baseline Widely Available (ES2015)",
        "replacement_api": "Block-scoped `const` and `let`",
        "modern_snippet": "const count = items.length;",
        "estimated_bytes_saved": 120,
    },
    {
        "id": "LEGACY_12_MOMENT_JS",
        "category": "javascript_web_api",
        "severity": "HIGH",
        "title": "Heavyweight deprecated Moment.js date formatting dependency",
        "target": "js_html",
        "regex": re.compile(r"(?:\bmoment\s*\(|from\s+['\"]moment['\"]|require\(\s*['\"]moment['\"]\s*\)|moment(?:\.min)?\.js)", re.IGNORECASE),
        "baseline_status": "Baseline Widely Available (Intl.DateTimeFormat)",
        "replacement_api": "Native Intl.DateTimeFormat / Intl.RelativeTimeFormat",
        "modern_snippet": "new Intl.DateTimeFormat('en-US', { dateStyle: 'medium' }).format(new Date());",
        "estimated_bytes_saved": 68000,
    },
    {
        "id": "LEGACY_13_JQUERY_USAGE",
        "category": "javascript_web_api",
        "severity": "HIGH",
        "title": "Legacy jQuery DOM/AJAX library dependency",
        "target": "js_html",
        "regex": re.compile(r"(?:\bjQuery\b|\$\.\s*ajax\b|\$\(\s*['\"][.#a-zA-Z])"),
        "baseline_status": "Baseline Widely Available",
        "replacement_api": "Native document.querySelector(), element.classList, and fetch()",
        "modern_snippet": "document.querySelector('.panel')?.classList.toggle('is-open');",
        "estimated_bytes_saved": 30000,
    },
    {
        "id": "LEGACY_14_JSON_DEEP_CLONE_HACK",
        "category": "javascript_web_api",
        "severity": "MEDIUM",
        "title": "JSON.parse(JSON.stringify(...)) lossy deep-clone hack",
        "target": "js",
        "regex": re.compile(r"JSON\.parse\(\s*JSON\.stringify\("),
        "baseline_status": "Baseline Widely Available (2022)",
        "replacement_api": "Native structuredClone(value)",
        "modern_snippet": "const copy = structuredClone(state);",
        "estimated_bytes_saved": 180,
    },
    {
        "id": "LEGACY_15_UNBOUNDED_FETCH_NO_ABORT",
        "category": "javascript_web_api",
        "severity": "LOW",
        "title": "fetch() call without AbortController / AbortSignal timeout guard",
        "target": "js",
        "regex": None,  # Handled structurally in scanner
        "baseline_status": "Baseline Newly Available (2024)",
        "replacement_api": "fetch(url, { signal: AbortSignal.timeout(8000) }) or AbortController",
        "modern_snippet": "const ctrl = new AbortController(); await fetch(url, { signal: ctrl.signal });",
        "estimated_bytes_saved": 250,
    },
    {
        "id": "LEGACY_16_MISSING_IMAGE_LAZY_DECODING",
        "category": "performance",
        "severity": "MEDIUM",
        "title": "<img> tag missing loading='lazy' or decoding='async'",
        "target": "html",
        "regex": None,
        "baseline_status": "Baseline Widely Available",
        "replacement_api": "<img loading='lazy' decoding='async' width='...' height='...' alt='...'>",
        "modern_snippet": "<img src=\"chart.svg\" alt=\"Latency curve\" width=\"640\" height=\"360\" loading=\"lazy\" decoding=\"async\">",
        "estimated_bytes_saved": 400,
    },
    {
        "id": "LEGACY_17_MISSING_CONTENT_VISIBILITY",
        "category": "performance",
        "severity": "LOW",
        "title": "Long offscreen sections/lists missing CSS content-visibility: auto",
        "target": "html_css",
        "regex": None,
        "baseline_status": "Baseline Newly Available (2024)",
        "replacement_api": "CSS content-visibility: auto; contain-intrinsic-size: auto 400px;",
        "modern_snippet": ".feed-section { content-visibility: auto; contain-intrinsic-size: auto 400px; }",
        "estimated_bytes_saved": 500,
    },
    {
        "id": "LEGACY_18_MISSING_TEXT_WRAP_BALANCE",
        "category": "typography_css",
        "severity": "LOW",
        "title": "Display headings missing CSS text-wrap: balance",
        "target": "html_css",
        "regex": None,
        "baseline_status": "Baseline Newly Available (2024)",
        "replacement_api": "CSS text-wrap: balance on h1/h2/h3 and text-wrap: pretty on paragraphs",
        "modern_snippet": "h1, h2, h3 { text-wrap: balance; } p { text-wrap: pretty; }",
        "estimated_bytes_saved": 350,
    },
    {
        "id": "LEGACY_19_MISSING_SCROLLBAR_GUTTER",
        "category": "css_layout",
        "severity": "LOW",
        "title": "Scroll container missing scrollbar-gutter: stable layout-shift prevention",
        "target": "css",
        "regex": None,
        "baseline_status": "Baseline Newly Available (2024)",
        "replacement_api": "CSS scrollbar-gutter: stable",
        "modern_snippet": ".scroll-pane { overflow-y: auto; scrollbar-gutter: stable; }",
        "estimated_bytes_saved": 300,
    },
    {
        "id": "LEGACY_20_ARIA_LANDMARK_HYGIENE",
        "category": "accessibility",
        "severity": "HIGH",
        "title": "Missing semantic landmarks, img alt text, or native button semantics",
        "target": "html",
        "regex": None,
        "baseline_status": "Baseline HTML5 / WCAG 2.1",
        "replacement_api": "Use <main>, <nav>, <button>, and descriptive alt attributes on every <img>",
        "modern_snippet": "<main><nav aria-label=\"Primary\">...</nav><button type=\"button\">Apply</button></main>",
        "estimated_bytes_saved": 200,
    },
)


def _scan_modern_web_guidance(params: dict[str, Any]) -> dict[str, Any]:
    html_text = _require_str(params, "html", "")
    css_text = _require_str(params, "css", "")
    js_text = _require_str(params, "js", "")
    if not any((html_text.strip(), css_text.strip(), js_text.strip())):
        raise ValueError("Provide at least one non-empty 'html', 'css', or 'js' source string")

    parser = _DOMTreeBuilder()
    if html_text.strip():
        parser.feed(html_text)
        parser.close()
    nodes = parser.all_nodes
    combined_css = "\n".join(parser.style_blocks + ([css_text] if css_text else []))

    corpus_by_target = {
        "html": html_text,
        "css": combined_css,
        "js": js_text,
        "html_css": html_text + "\n" + combined_css,
        "css_html": combined_css + "\n" + html_text,
        "html_js": html_text + "\n" + js_text,
        "js_html": js_text + "\n" + html_text,
        "js_css": js_text + "\n" + combined_css,
    }

    findings: list[dict[str, Any]] = []
    meta_by_id = {p["id"]: p for p in _LEGACY_PATTERNS_20}

    def add_finding(rule_id: str, evidence: str) -> None:
        spec = meta_by_id[rule_id]
        findings.append(
            {
                "id": rule_id,
                "category": spec["category"],
                "severity": spec["severity"],
                "title": spec["title"],
                "evidence": evidence,
                "baseline_status": spec["baseline_status"],
                "replacement_api": spec["replacement_api"],
                "modern_snippet": spec["modern_snippet"],
                "estimated_bytes_saved": spec["estimated_bytes_saved"],
            }
        )

    # Rules 01..14 via targeted regex scanning
    for spec in _LEGACY_PATTERNS_20:
        pat = spec["regex"]
        if pat is None:
            continue
        blob = corpus_by_target[spec["target"]]
        if not blob.strip():
            continue
        m = pat.search(blob)
        if m is not None:
            add_finding(spec["id"], f"Matched `{m.group(0)[:60]}`")

    # Rule 15: fetch without AbortController / AbortSignal
    if js_text.strip() and re.search(r"\bfetch\s*\(", js_text) and not re.search(
        r"(?:AbortController|AbortSignal|\bsignal\s*:)", js_text
    ):
        add_finding("LEGACY_15_UNBOUNDED_FETCH_NO_ABORT", "fetch() invoked without AbortController or AbortSignal")

    # Rule 16: <img> missing loading="lazy" or decoding="async"
    img_nodes = [n for n in nodes if n.tag == "img"]
    unoptimized_imgs = [
        n for n in img_nodes
        if n.attrs.get("loading", "").lower() != "lazy" or n.attrs.get("decoding", "").lower() != "async"
    ]
    if unoptimized_imgs:
        add_finding(
            "LEGACY_16_MISSING_IMAGE_LAZY_DECODING",
            f"{len(unoptimized_imgs)}/{len(img_nodes)} <img> tag(s) missing loading='lazy' or decoding='async'",
        )

    # Rule 17: long lists/sections missing content-visibility: auto
    section_count = sum(1 for n in nodes if n.tag in ("section", "article", "tr"))
    if section_count >= 4 and "content-visibility" not in combined_css.lower():
        add_finding(
            "LEGACY_17_MISSING_CONTENT_VISIBILITY",
            f"{section_count} repeated sections/rows with no CSS content-visibility: auto",
        )

    # Rule 18: headings missing text-wrap: balance
    has_display_heading = any(n.tag in ("h1", "h2", "h3") for n in nodes)
    if has_display_heading and "text-wrap" not in combined_css.lower():
        add_finding(
            "LEGACY_18_MISSING_TEXT_WRAP_BALANCE",
            "Headings present without CSS text-wrap: balance",
        )

    # Rule 19: overflow scroll without scrollbar-gutter: stable
    if re.search(r"overflow(?:-y)?\s*:\s*(?:scroll|auto)", combined_css, re.IGNORECASE) and (
        "scrollbar-gutter" not in combined_css.lower()
    ):
        add_finding(
            "LEGACY_19_MISSING_SCROLLBAR_GUTTER",
            "Scrollable CSS container lacks scrollbar-gutter: stable",
        )

    # Rule 20: ARIA & landmark hygiene
    aria_issues: list[str] = []
    if len(nodes) >= 4 and not any(n.tag == "main" for n in nodes):
        aria_issues.append("missing <main>")
    missing_alt = sum(1 for n in img_nodes if "alt" not in n.attrs)
    if missing_alt:
        aria_issues.append(f"{missing_alt} <img> missing alt")
    role_btns = sum(1 for n in nodes if n.tag in ("div", "span") and n.attrs.get("role", "").lower() == "button")
    if role_btns:
        aria_issues.append(f"{role_btns} div/span role='button'")
    if aria_issues:
        add_finding("LEGACY_20_ARIA_LANDMARK_HYGIENE", "; ".join(aria_issues))

    total_bytes = sum(int(f["estimated_bytes_saved"]) for f in findings)
    pen = sum(12.0 if f["severity"] == "HIGH" else (7.0 if f["severity"] == "MEDIUM" else 4.0) for f in findings)
    modernity_score = round(max(0.0, min(100.0, 100.0 - pen)), 2)

    by_category: dict[str, int] = {}
    for f in findings:
        cat = f["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    return {
        "modernity_score": modernity_score,
        "catalog_size": len(_LEGACY_PATTERNS_20),
        "finding_count": len(findings),
        "finding_ids": [f["id"] for f in findings],
        "total_estimated_bytes_saved": total_bytes,
        "summary_by_category": by_category,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Action 5: `render_taste_specimen_canvas` (Offline Zero-CDN HTML5 Studio)
# ---------------------------------------------------------------------------


def _safe_json_for_script(obj: Any) -> str:
    """Serialize strict finite JSON safe for inline <script> embedding (escapes </script> breakout)."""
    raw = _canonical_json(obj)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _default_before_slop_sample() -> tuple[str, str]:
    sample_html = (
        "<html><head><title>Demo</title></head><body>"
        "<div class='hero text-center'>"
        "<span class='animate-ping rounded-full'></span>"
        "<span class='eyebrow'>01 // PLATFORM</span>"
        "<h1 class='bg-clip-text text-transparent from-indigo-500 to-purple-500'>✨ Supercharge Your AI-Powered Workflow!</h1>"
        "<p style='color:#9ca3af'>Unleash seamless next-generation productivity crafted with precision!</p>"
        "<div onclick='launch()'>Learn More!</div>"
        "<div class='card'><div class='card'>Nested metric card</div></div>"
        "</div></body></html>"
    )
    sample_css = (
        "body { background-color: #ffffff; font-family: Inter, sans-serif; }\n"
        ".card { transition: width 600ms ease-in; backdrop-filter: blur(12px); }\n"
        ".panel { backdrop-filter: blur(16px); }"
    )
    return sample_html, sample_css


def _render_taste_specimen_canvas(params: dict[str, Any]) -> dict[str, Any]:
    strict_reject = _require_bool(params, "strict_reject_unsafe", False)
    brand_raw = _require_str(params, "brand_name", "Precision Studio", allow_empty=False)
    tagline_raw = _require_str(
        params,
        "tagline",
        "Deterministic OKLCH color calibration, damped spring kinematics, and zero-slop UI craft.",
    )
    custom_css = _require_str(params, "custom_css", "")

    # Always fail closed on CSS injection / external URLs in custom CSS
    if custom_css and (_UNSAFE_CSS_RE.search(custom_css) or _EXTERNAL_URL_RE.search(custom_css)):
        raise ValueError("Rejected unsafe or external-URL custom_css injection")
    # Fail closed on javascript:/vbscript:/data:text/html URIs in any text field
    for field_name, field_val in (("brand_name", brand_raw), ("tagline", tagline_raw)):
        if re.search(r"(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)", field_val, re.IGNORECASE):
            raise ValueError(f"Rejected unsafe URI scheme in '{field_name}'")
        if strict_reject and _UNSAFE_HTML_INJECTION_RE.search(field_val):
            raise ValueError(f"Rejected unsafe HTML/script injection in '{field_name}'")

    # Compile design system
    design_params: dict[str, Any] = {
        "brand_name": brand_raw[:120],
        "preset": _require_str(params, "preset", "precision_minimal", allow_empty=False),
    }
    for opt in ("accent_hex", "mode", "density", "type_ratio"):
        if opt in params:
            design_params[opt] = params[opt]
    compiled = _compile_design_md_and_tokens(design_params)

    # Synthesize spring physics
    spring_params: dict[str, Any] = {
        "preset": _require_str(params, "spring_preset", _DESIGN_PRESETS[compiled["preset"]]["spring_preset"]),
    }
    for opt in ("stiffness_k", "damping_c", "mass_m"):
        if opt in params:
            spring_params[opt] = params[opt]
    motion = _synthesize_motion_and_spring_physics(spring_params)

    # Run before/after smell audit (custom or built-in reference comparison)
    before_html = _require_str(params, "before_html", "")
    before_css = _require_str(params, "before_css", "")
    if not before_html.strip() and not before_css.strip():
        before_html, before_css = _default_before_slop_sample()
    smell_audit = _audit_llm_ui_smells_and_polish(
        {"html": before_html, "css": before_css, "auto_polish": True}
    )

    # Strict HTML escaping of all untrusted display text
    brand_esc = html_lib.escape(brand_raw, quote=True)
    tagline_esc = html_lib.escape(tagline_raw, quote=True)
    design_md_esc = html_lib.escape(compiled["design_md"], quote=True)
    tokens_css_esc = html_lib.escape(compiled["tokens_css"], quote=True)

    sem = compiled["semantic_colors"]
    neutral_ramp = compiled["color_ramps"]["neutral"]
    accent_ramp = compiled["color_ramps"]["accent"]

    # Build interactive swatch cards with exact computed WCAG contrast badges against bg_surface & white/black
    def _swatch_cards(ramp_name: str, ramp: dict[str, dict[str, Any]]) -> str:
        items: list[str] = []
        for stop, info in ramp.items():
            hx = info["hex"]
            cr_dark = _wcag_contrast_ratio("#0b0f19", hx)
            cr_light = _wcag_contrast_ratio("#ffffff", hx)
            label_ink = "#0b0f19" if cr_dark >= cr_light else "#ffffff"
            best_cr = max(cr_dark, cr_light)
            grade = _wcag_grade(best_cr)
            oklch_s = html_lib.escape(info["oklch"], quote=True)
            items.append(
                f'<button type="button" class="swatch-card" '
                f'data-ramp="{html_lib.escape(ramp_name, quote=True)}" '
                f'data-stop="{html_lib.escape(stop, quote=True)}" '
                f'data-hex="{hx}" data-oklch="{oklch_s}" '
                f'data-cr="{best_cr:.2f}" data-grade="{grade}" '
                f'style="background:{hx};color:{label_ink};">'
                f'<span class="sw-stop">{html_lib.escape(stop, quote=True)}</span>'
                f'<span class="sw-hex">{hx}</span>'
                f'<span class="sw-badge">{grade} {best_cr:.1f}:1</span>'
                f"</button>"
            )
        return "".join(items)

    neutral_swatches_html = _swatch_cards("neutral", neutral_ramp)
    accent_swatches_html = _swatch_cards("accent", accent_ramp)

    # Semantic WCAG pairing badges
    wcag_badges_html = "".join(
        f'<div class="wcag-row">'
        f'<span class="wcag-chip" style="background:{p["bg"]};color:{p["fg"]};">Aa</span>'
        f'<div class="wcag-meta"><strong>{html_lib.escape(p["pair"], quote=True)}</strong>'
        f'<span>{p["fg"]} on {p["bg"]}</span></div>'
        f'<span class="grade-pill">{p["grade"]} · {p["contrast_ratio"]:.2f}:1</span>'
        f"</div>"
        for p in compiled["wcag_audit"]["pairs"][:8]
    )

    # Typography specimen rows
    typo_rows_html = "".join(
        f'<div class="typo-row">'
        f'<div class="typo-meta"><code>--text-{step}</code><span>{info["min_px"]}px → {info["max_px"]}px · lh {info["line_height"]}</span></div>'
        f'<div class="typo-sample" style="font-size:{info["clamp"]};line-height:{info["line_height"]};letter-spacing:{info["letter_spacing"]};">'
        f"{brand_esc} — Calibrated Precision Hierarchy</div>"
        f"</div>"
        for step, info in reversed(list(compiled["type_scale"].items()))
    )

    resolved_tags_html = "".join(
        f'<li class="resolved-item">{html_lib.escape(sid, quote=True)}</li>'
        for sid in smell_audit.get("resolved_smell_ids", [])[:12]
    )

    spring_payload_json = _safe_json_for_script(
        {
            "k": motion["parameters"]["stiffness_k"],
            "c": motion["parameters"]["damping_c"],
            "m": motion["parameters"]["mass_m"],
            "cb": motion["easing"]["cubic_bezier_params"],
            "settling_ms": motion["physics"]["settling_time_2pct_ms"],
            "accent": sem["bg_accent"],
            "ink": sem["text_primary"],
            "muted": sem["text_muted"],
            "border": sem["border_subtle"],
        }
    )

    before_score = float(smell_audit.get("before_score", smell_audit["taste_craft_score"]))
    after_score = float(smell_audit.get("after_score", smell_audit["taste_craft_score"]))
    delta_score = round(after_score - before_score, 2)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{brand_esc} — Taste &amp; Motion Specimen Canvas</title>
<style>
{compiled["tokens_css"]}
*, *::before, *::after {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: var(--font-body);
  font-size: var(--text-base);
  line-height: 1.55;
  color: var(--color-text-primary);
  background: var(--color-bg-canvas);
}}
:focus-visible {{
  outline: 2px solid var(--color-focus-ring);
  outline-offset: 2px;
}}
.studio-bar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 14px 24px;
  background: var(--color-bg-surface);
  border-bottom: 1px solid var(--color-border-subtle);
}}
.studio-title {{
  font-family: var(--font-display);
  font-weight: 600;
  letter-spacing: -0.02em;
}}
.vp-controls {{
  display: flex;
  gap: 6px;
  align-items: center;
}}
.vp-btn, .ctrl-btn {{
  padding: 6px 12px;
  font-family: var(--font-mono);
  font-size: 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--color-border-strong);
  background: var(--color-bg-surface);
  color: var(--color-text-primary);
  cursor: pointer;
  transition: transform 150ms var(--motion-ease-out-expo), opacity 150ms var(--motion-ease-out-expo);
}}
.vp-btn[aria-pressed="true"], .ctrl-btn.primary {{
  background: var(--color-bg-accent);
  color: var(--color-text-on-accent);
  border-color: var(--color-bg-accent);
}}
.vp-stage {{
  padding: 24px 16px 48px;
  display: flex;
  justify-content: center;
}}
.vp-frame {{
  width: 100%;
  max-width: 1280px;
  background: var(--color-bg-surface);
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-lg);
  padding: 28px;
  box-shadow: var(--elevation-1);
  transition: max-width 220ms var(--motion-ease-out-expo);
}}
header.hero {{
  border-bottom: 1px solid var(--color-border-subtle);
  padding-bottom: 20px;
  margin-bottom: 24px;
}}
header.hero h1 {{
  margin: 0 0 8px;
  font-family: var(--font-display);
  font-size: var(--text-3xl);
  letter-spacing: -0.025em;
  line-height: 1.15;
  text-wrap: balance;
}}
header.hero p {{
  margin: 0;
  max-width: 65ch;
  color: var(--color-text-secondary);
}}
section.panel-section {{
  padding: 22px 0;
  border-bottom: 1px solid var(--color-border-subtle);
}}
section.panel-section:last-child {{ border-bottom: none; }}
section.panel-section h2 {{
  margin: 0 0 14px;
  font-family: var(--font-display);
  font-size: var(--text-xl);
  letter-spacing: -0.015em;
}}
.swatch-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
  gap: 8px;
  margin-bottom: 14px;
}}
.swatch-card {{
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 3px;
  padding: 10px 8px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--color-border-subtle);
  font-family: var(--font-mono);
  font-size: 11px;
  cursor: pointer;
  text-align: left;
}}
.sw-stop {{ font-weight: 700; }}
.sw-badge {{ font-size: 10px; opacity: 0.92; }}
.inspector-bar {{
  padding: 10px 14px;
  background: var(--color-bg-elevated);
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-md);
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--color-text-primary);
  margin-bottom: 14px;
}}
.wcag-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 8px;
}}
.wcag-row {{
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-sm);
}}
.wcag-chip {{
  width: 34px;
  height: 34px;
  display: grid;
  place-items: center;
  border-radius: var(--radius-sm);
  border: 1px solid var(--color-border-subtle);
  font-weight: 700;
  flex-shrink: 0;
}}
.wcag-meta {{ display: flex; flex-direction: column; font-size: 12px; flex: 1; }}
.wcag-meta span {{ font-family: var(--font-mono); color: var(--color-text-muted); font-size: 11px; }}
.grade-pill {{
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  color: var(--color-accent-text);
}}
.typo-row {{ padding: 10px 0; border-bottom: 1px solid var(--color-border-subtle); }}
.typo-meta {{
  display: flex;
  gap: 12px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--color-text-muted);
  margin-bottom: 4px;
}}
.motion-grid {{
  display: grid;
  grid-template-columns: minmax(260px, 1.4fr) minmax(220px, 1fr);
  gap: 18px;
  align-items: start;
}}
@media (max-width: 720px) {{
  .motion-grid {{ grid-template-columns: 1fr; }}
}}
canvas#spring-canvas {{
  width: 100%;
  height: 220px;
  display: block;
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-md);
  background: var(--color-bg-canvas);
}}
.slider-group {{ display: flex; flex-direction: column; gap: 10px; font-family: var(--font-mono); font-size: 12px; }}
.slider-group label {{ display: flex; justify-content: space-between; gap: 8px; }}
.track-demo {{
  margin-top: 10px;
  height: 36px;
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-sm);
  position: relative;
  overflow: hidden;
  background: var(--color-bg-canvas);
}}
.puck {{
  position: absolute;
  top: 6px;
  left: 6px;
  width: 24px;
  height: 24px;
  border-radius: var(--radius-sm);
  background: var(--color-bg-accent);
}}
.score-compare {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 12px;
  margin-bottom: 12px;
}}
.score-box {{
  padding: 14px;
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-md);
  background: var(--color-bg-elevated);
}}
.score-num {{
  font-family: var(--font-mono);
  font-size: 28px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}}
ul.resolved-list {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  list-style: none;
  padding: 0;
  margin: 0;
}}
.resolved-item {{
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 3px 8px;
  border: 1px solid var(--color-border-subtle);
  border-radius: var(--radius-sm);
  background: var(--color-bg-canvas);
}}
pre.code-block {{
  max-height: 240px;
  overflow: auto;
  padding: 14px;
  border-radius: var(--radius-md);
  border: 1px solid var(--color-border-subtle);
  background: var(--color-bg-canvas);
  font-family: var(--font-mono);
  font-size: 12px;
  line-height: 1.45;
  scrollbar-gutter: stable;
}}
{custom_css}
</style>
</head>
<body>
<nav class="studio-bar" aria-label="Viewport and specimen controls">
  <span class="studio-title">{brand_esc} · Specimen Studio ({html_lib.escape(compiled["preset"], quote=True)})</span>
  <div class="vp-controls" role="group" aria-label="Responsive viewport switcher">
    <button type="button" class="vp-btn" data-viewport="375" aria-pressed="false">375px Mobile</button>
    <button type="button" class="vp-btn" data-viewport="768" aria-pressed="false">768px Tablet</button>
    <button type="button" class="vp-btn" data-viewport="1280" aria-pressed="true">1280px Desktop</button>
  </div>
</nav>
<main class="vp-stage">
  <div id="vp-frame" class="vp-frame">
    <header class="hero">
      <h1>{brand_esc}</h1>
      <p>{tagline_esc}</p>
    </header>

    <section class="panel-section" aria-labelledby="sec-color">
      <h2 id="sec-color">OKLCH Color System &amp; WCAG 2.1 Contrast Inspector</h2>
      <div id="swatch-inspector" class="inspector-bar">Click any swatch to inspect OKLCH coordinates and WCAG contrast ratio.</div>
      <div class="swatch-grid" aria-label="Neutral OKLCH ramp">{neutral_swatches_html}</div>
      <div class="swatch-grid" aria-label="Accent OKLCH ramp">{accent_swatches_html}</div>
      <div class="wcag-grid">{wcag_badges_html}</div>
    </section>

    <section class="panel-section" aria-labelledby="sec-typo">
      <h2 id="sec-typo">Fluid Modular Typography Specimen</h2>
      {typo_rows_html}
    </section>

    <section class="panel-section" aria-labelledby="sec-motion">
      <h2 id="sec-motion">Spring Physics &amp; Easing Motion Playground</h2>
      <div class="motion-grid">
        <div>
          <canvas id="spring-canvas" width="560" height="220" aria-label="Spring response curve canvas"></canvas>
          <div class="track-demo" aria-label="Live spring puck preview"><div id="spring-puck" class="puck"></div></div>
        </div>
        <div class="slider-group">
          <label><span>Stiffness k</span><span id="lbl-k">{motion["parameters"]["stiffness_k"]:.0f}</span></label>
          <input id="rng-k" type="range" min="80" max="900" step="10" value="{motion["parameters"]["stiffness_k"]:.0f}">
          <label><span>Damping c</span><span id="lbl-c">{motion["parameters"]["damping_c"]:.1f}</span></label>
          <input id="rng-c" type="range" min="8" max="80" step="1" value="{motion["parameters"]["damping_c"]:.0f}">
          <label><span>Mass m</span><span id="lbl-m">{motion["parameters"]["mass_m"]:.1f}</span></label>
          <input id="rng-m" type="range" min="0.5" max="3.0" step="0.1" value="{motion["parameters"]["mass_m"]:.1f}">
          <div id="spring-telemetry">zeta={motion["physics"]["damping_ratio_zeta"]:.3f} · overshoot={motion["physics"]["peak_overshoot_pct"]:.1f}% · settle={motion["physics"]["settling_time_2pct_ms"]:.0f}ms</div>
          <button type="button" id="btn-replay" class="ctrl-btn primary">Replay Spring Motion</button>
        </div>
      </div>
    </section>

    <section class="panel-section" aria-labelledby="sec-audit">
      <h2 id="sec-audit">Before / After LLM UI Smell Score Card</h2>
      <div class="score-compare">
        <div class="score-box"><div>Before Polish</div><div class="score-num">{before_score:.1f} / 100</div></div>
        <div class="score-box"><div>After Polish</div><div class="score-num">{after_score:.1f} / 100</div></div>
        <div class="score-box"><div>Craft Improvement</div><div class="score-num">+{delta_score:.1f}</div></div>
      </div>
      <ul class="resolved-list">{resolved_tags_html}</ul>
    </section>

    <section class="panel-section" aria-labelledby="sec-export">
      <h2 id="sec-export">Exportable DESIGN.md &amp; tokens.css</h2>
      <p><button type="button" class="ctrl-btn" data-copy="code-design-md">Copy DESIGN.md</button>
         <button type="button" class="ctrl-btn" data-copy="code-tokens-css">Copy tokens.css</button></p>
      <pre id="code-design-md" class="code-block">{design_md_esc}</pre>
      <pre id="code-tokens-css" class="code-block">{tokens_css_esc}</pre>
    </section>
  </div>
</main>
<script>
(function() {{
  const CFG = {spring_payload_json};
  const frame = document.getElementById("vp-frame");
  document.querySelectorAll(".vp-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      const w = btn.getAttribute("data-viewport");
      frame.style.maxWidth = w + "px";
      document.querySelectorAll(".vp-btn").forEach(function(b) {{
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }});
    }});
  }});

  const inspector = document.getElementById("swatch-inspector");
  document.querySelectorAll(".swatch-card").forEach(function(sw) {{
    sw.addEventListener("click", function() {{
      inspector.textContent =
        sw.getAttribute("data-ramp") + "-" + sw.getAttribute("data-stop") +
        " | " + sw.getAttribute("data-hex") +
        " | " + sw.getAttribute("data-oklch") +
        " | Best WCAG: " + sw.getAttribute("data-grade") + " (" + sw.getAttribute("data-cr") + ":1)";
    }});
  }});

  document.querySelectorAll("[data-copy]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      const el = document.getElementById(btn.getAttribute("data-copy"));
      if (el && navigator.clipboard) {{
        navigator.clipboard.writeText(el.textContent || "");
      }}
    }});
  }});

  const canvas = document.getElementById("spring-canvas");
  const ctx = canvas.getContext("2d");
  const puck = document.getElementById("spring-puck");
  const rk = document.getElementById("rng-k");
  const rc = document.getElementById("rng-c");
  const rm = document.getElementById("rng-m");
  const lk = document.getElementById("lbl-k");
  const lc = document.getElementById("lbl-c");
  const lm = document.getElementById("lbl-m");
  const tel = document.getElementById("spring-telemetry");
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function springEval(t, k, c, m) {{
    const w0 = Math.sqrt(k / m);
    const z = c / (2 * Math.sqrt(k * m));
    if (z < 0.9999) {{
      const wd = w0 * Math.sqrt(1 - z * z);
      return 1 - Math.exp(-z * w0 * t) * (Math.cos(wd * t) + (z * w0 / wd) * Math.sin(wd * t));
    }}
    if (Math.abs(z - 1) <= 0.0001) {{
      return 1 - (1 + w0 * t) * Math.exp(-w0 * t);
    }}
    const g = w0 * Math.sqrt(z * z - 1);
    const r1 = -z * w0 + g;
    const r2 = -z * w0 - g;
    const c1 = r2 / (r1 - r2);
    const c2 = -1 - c1;
    return 1 + c1 * Math.exp(r1 * t) + c2 * Math.exp(r2 * t);
  }}

  function drawCurve() {{
    const k = parseFloat(rk.value);
    const c = parseFloat(rc.value);
    const m = parseFloat(rm.value);
    lk.textContent = k.toFixed(0);
    lc.textContent = c.toFixed(1);
    lm.textContent = m.toFixed(1);
    const w0 = Math.sqrt(k / m);
    const z = c / (2 * Math.sqrt(k * m));
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = CFG.border;
    ctx.lineWidth = 1;
    const yTarget = H * 0.30;
    ctx.beginPath();
    ctx.moveTo(24, yTarget);
    ctx.lineTo(W - 20, yTarget);
    ctx.stroke();

    ctx.strokeStyle = CFG.accent;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let peak = 0;
    const horizon = 1.2;
    for (let i = 0; i <= 180; i++) {{
      const u = i / 180;
      const val = springEval(u * horizon, k, c, m);
      if (val > peak) peak = val;
      const px = 24 + u * (W - 44);
      const py = H - 24 - val * (H - 24 - yTarget);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();
    const ov = Math.max(0, (peak - 1) * 100);
    tel.textContent = "omega0=" + w0.toFixed(1) + " rad/s · zeta=" + z.toFixed(3) + " · overshoot=" + ov.toFixed(1) + "%";
  }}

  function replayPuck() {{
    const k = parseFloat(rk.value);
    const c = parseFloat(rc.value);
    const m = parseFloat(rm.value);
    const trackW = Math.max(40, puck.parentElement.clientWidth - 36);
    if (reducedMotion) {{
      puck.style.transform = "translateX(" + trackW + "px)";
      return;
    }}
    const t0 = performance.now();
    function step(now) {{
      const dt = (now - t0) / 1000;
      const x = springEval(dt, k, c, m);
      puck.style.transform = "translateX(" + (x * trackW).toFixed(2) + "px)";
      if (dt < 1.2) requestAnimationFrame(step);
    }}
    requestAnimationFrame(step);
  }}

  [rk, rc, rm].forEach(function(inp) {{
    inp.addEventListener("input", drawCurve);
  }});
  document.getElementById("btn-replay").addEventListener("click", replayPuck);
  drawCurve();
}})();
</script>
</body>
</html>"""

    ext_matches = _EXTERNAL_URL_RE.findall(html_doc)
    if ext_matches:
        raise ValueError(f"Generated specimen HTML failed zero-CDN guarantee: {len(ext_matches)} external URLs found")

    return {
        "brand_name": brand_raw,
        "preset": compiled["preset"],
        "mode": compiled["mode"],
        "offline_self_contained": True,
        "external_url_count": 0,
        "html_bytes": len(html_doc.encode("utf-8")),
        "wcag_all_aa_passed": compiled["wcag_audit"]["all_aa_passed"],
        "smell_before_score": before_score,
        "smell_after_score": after_score,
        "smell_score_delta": delta_score,
        "spring_zeta": motion["physics"]["damping_ratio_zeta"],
        "spring_cubic_bezier": motion["easing"]["css_cubic_bezier"],
        "html_document": html_doc,
    }


# ---------------------------------------------------------------------------
# Action 6: `run_self_cert` (Non-Vacuous End-to-End Verification)
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    """Run non-vacuous deterministic invariants across all 5 actions."""
    # 1. Audit LLM UI Smells & Auto-Polish
    slop_html = (
        "<html><head><title>Slop</title></head><body>"
        "<div class='hero text-center'>"
        "<span class='animate-ping rounded-full'></span>"
        "<div class='bg-orb blur-3xl'></div>"
        "<span class='eyebrow'>01 // OVERVIEW</span>"
        "<h1 class='bg-clip-text text-transparent from-indigo-500 via-purple-500 to-pink-500'>"
        "✨ Supercharge &amp; Unleash Your AI-Powered App!</h1>"
        "<p style='color:#9ca3af;font-size:12px'>Seamless game-changing tools crafted with precision!</p>"
        "<div onclick='go()'>Learn More!</div>"
        "<div class='card'><div class='card'>Nested card content</div></div>"
        "<span class='rounded-full'>A</span><span class='rounded-full'>B</span>"
        "<span class='rounded-full'>C</span><span class='rounded-full'>D</span>"
        "</div></body></html>"
    )
    slop_css = (
        "body { background-color: #ffffff; font-family: Inter, sans-serif; }\n"
        ".card { transition: width 600ms ease-in; backdrop-filter: blur(12px); }\n"
        ".panel { backdrop-filter: blur(14px); }"
    )
    clean_html = (
        "<!DOCTYPE html><html lang='en'><head>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Telemetry</title></head><body>"
        "<header><nav><a href='#metrics'>Metrics</a></nav></header>"
        "<main><h1>Calibrated Telemetry Specification</h1>"
        "<h2>Latency Envelope</h2>"
        "<p>Deterministic processing maintains sub-millisecond routing stability.</p>"
        "<button type='button'>Inspect trace</button></main></body></html>"
    )
    clean_css = (
        "body { background-color: #fafaf9; color: #18181b; font-size: 16px; "
        "font-family: system-ui, sans-serif; letter-spacing: 0em; }\n"
        "h1 { font-family: Georgia, serif; letter-spacing: -0.025em; }\n"
        "p { max-width: 65ch; }\n"
        "button { transition: transform 180ms cubic-bezier(0.16, 1, 0.3, 1); }\n"
        ":focus-visible { outline: 2px solid #1d4ed8; outline-offset: 2px; }\n"
        "@media (prefers-reduced-motion: reduce) { * { transition-duration: 0.01ms !important; } }"
    )
    res_slop = _audit_llm_ui_smells_and_polish({"html": slop_html, "css": slop_css, "auto_polish": True})
    res_clean = _audit_llm_ui_smells_and_polish({"html": clean_html, "css": clean_css, "auto_polish": False})

    expected_slop_ids = {
        "VISUAL_01_BLINKING_STATUS_DOT",
        "VISUAL_03_PURPLE_INDIGO_GRADIENT",
        "VISUAL_04_GRADIENT_CLIPPED_HEADLINE",
        "STRUCT_01_NESTED_CARDS",
        "STRUCT_04_MONOSPACE_NUMBERED_EYEBROWS",
        "STRUCT_07_DIV_SOUP_INTERACTIVE",
        "TYPO_03_WCAG_CONTRAST_FAILURE",
        "COPY_01_BUZZWORD_SUPERCHARGE_UNLEASH",
        "MOTION_01_LAYOUT_THRASHING_ANIMATION",
        "MOTION_02_MISSING_REDUCED_MOTION",
    }
    check_smells = (
        res_slop["catalog_size"] == 36
        and res_slop["taste_craft_score"] < 40.0
        and res_clean["taste_craft_score"] >= 90.0
        and expected_slop_ids.issubset(set(res_slop["smell_ids"]))
        and res_slop["after_score"] > res_slop["before_score"]
        and res_slop["score_delta"] >= 20.0
    )

    # 2. Motion & Spring Physics + 60fps Compositor Audit
    bad_motion_css = ".drawer { transition: width 600ms ease-in; }"
    good_motion_css = (
        ".drawer { transition: transform 220ms cubic-bezier(0.16, 1, 0.3, 1); }\n"
        "@media (prefers-reduced-motion: reduce) { .drawer { transition-duration: 0.01ms; } }"
    )
    res_under = _synthesize_motion_and_spring_physics(
        {"stiffness_k": 400.0, "damping_c": 20.0, "mass_m": 1.0, "css": bad_motion_css, "motion_role": "enter"}
    )
    res_crit = _synthesize_motion_and_spring_physics(
        {"stiffness_k": 400.0, "damping_c": 40.0, "mass_m": 1.0, "css": good_motion_css, "motion_role": "enter"}
    )
    check_motion = (
        abs(res_under["physics"]["damping_ratio_zeta"] - 0.5) < 1e-6
        and res_under["physics"]["regime"] == "underdamped"
        and res_under["physics"]["peak_overshoot_pct"] > 15.0
        and res_under["physics"]["analytical_rk4_max_error"] < 1e-4
        and res_under["easing"]["linear_easing_rmse"] < 0.02
        and res_under["compositor_audit"]["compositor_pure"] is False
        and {
            "LAYOUT_THRASHING_PROPERTY",
            "EASE_IN_ON_ENTER",
            "DURATION_EXCEEDS_BUDGET",
            "MISSING_REDUCED_MOTION_FALLBACK",
        }.issubset(set(res_under["compositor_audit"]["finding_codes"]))
        and abs(res_crit["physics"]["damping_ratio_zeta"] - 1.0) < 1e-6
        and res_crit["physics"]["regime"] == "critically_damped"
        and res_crit["physics"]["peak_overshoot_pct"] < 0.1
        and res_crit["compositor_audit"]["compositor_pure"] is True
    )

    # 3. Compile DESIGN.md & Tokens across all 6 presets
    preset_ok: list[bool] = []
    max_roundtrip = 0.0
    for pname in _DESIGN_PRESETS:
        tok = _compile_design_md_and_tokens({"preset": pname, "brand_name": f"Cert {pname}"})
        max_roundtrip = max(max_roundtrip, float(tok["oklch_roundtrip_max_error"]))
        ok_p = (
            tok["oklch_roundtrip_max_error"] < 1e-4
            and tok["wcag_audit"]["all_aa_passed"] is True
            and tok["wcag_audit"]["primary_aaa_passed"] is True
            and "### DO" in tok["design_md"]
            and "### DO NOT" in tok["design_md"]
            and ":root {" in tok["tokens_css"]
            and "clamp(" in tok["tokens_css"]
            and "oklch(" in tok["tokens_css"]
            and _EXTERNAL_URL_RE.search(tok["tokens_css"]) is None
            and tok["tokens_json"]["$schema"] == "w3c-design-tokens-format-draft"
        )
        preset_ok.append(ok_p)
    check_design_tokens = len(preset_ok) == 6 and all(preset_ok)

    # 4. Scan Modern Web Guidance
    legacy_html = (
        "<div class='accordion'><button aria-expanded='false'>FAQ</button></div>"
        "<div class='modal-backdrop'><div class='modal'>Dialog</div></div>"
        "<img src='hero.png'>"
        "<h1>Headline</h1>"
    )
    legacy_css = (
        ".video-box { padding-bottom: 56.25%; }\n"
        ".col { float: left; } .clearfix { clear: both; }\n"
        ".list { overflow-y: scroll; }"
    )
    legacy_js = (
        "var xhr = new XMLHttpRequest();\n"
        "var d = moment().format('YYYY');\n"
        "var copy = JSON.parse(JSON.stringify(obj));\n"
        "window.addEventListener('resize', onResize);\n"
        "el.parentElement.classList.toggle('active');"
    )
    res_modern = _scan_modern_web_guidance({"html": legacy_html, "css": legacy_css, "js": legacy_js})
    caught_legacy = set(res_modern["finding_ids"])
    check_modern = (
        res_modern["catalog_size"] == 20
        and {
            "LEGACY_01_JS_ACCORDION_TOGGLE",
            "LEGACY_02_CUSTOM_MODAL_BACKDROP",
            "LEGACY_04_JS_RESIZE_COMPONENT_QUERY",
            "LEGACY_05_JS_PARENT_CLASS_TOGGLE",
            "LEGACY_06_PADDING_ASPECT_RATIO_HACK",
            "LEGACY_07_FLOAT_CLEARFIX_TABLE_LAYOUT",
            "LEGACY_10_XMLHTTPREQUEST",
            "LEGACY_11_VAR_DECLARATIONS",
            "LEGACY_12_MOMENT_JS",
            "LEGACY_14_JSON_DEEP_CLONE_HACK",
            "LEGACY_16_MISSING_IMAGE_LAZY_DECODING",
        }.issubset(caught_legacy)
        and res_modern["total_estimated_bytes_saved"] > 50_000
    )

    # 5. Render Taste Specimen Canvas (XSS escape + zero CDN + interactive features + injection reject)
    xss_payload = "<script>alert(1)</script> Studio"
    res_canvas = _render_taste_specimen_canvas({"brand_name": xss_payload, "preset": "technical_instrument"})
    doc = res_canvas["html_document"]
    css_injection_rejected = False
    try:
        _render_taste_specimen_canvas({"custom_css": "@import url('https://evil.invalid/x.css');"})
    except ValueError:
        css_injection_rejected = True
    strict_script_rejected = False
    try:
        _render_taste_specimen_canvas({"brand_name": xss_payload, "strict_reject_unsafe": True})
    except ValueError:
        strict_script_rejected = True

    check_canvas = (
        res_canvas["offline_self_contained"] is True
        and res_canvas["external_url_count"] == 0
        and "<script>alert(1)</script>" not in doc
        and "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
        and '<canvas id="spring-canvas"' in doc
        and 'data-viewport="375"' in doc
        and 'data-viewport="768"' in doc
        and 'data-viewport="1280"' in doc
        and "AAA" in doc
        and css_injection_rejected
        and strict_script_rejected
    )

    checks = {
        "audit_llm_ui_smells_and_auto_polish": check_smells,
        "synthesize_motion_and_spring_physics": check_motion,
        "compile_design_md_and_tokens_6_presets": check_design_tokens,
        "scan_modern_web_guidance": check_modern,
        "render_taste_specimen_canvas": check_canvas,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "evidence": {
            "smell_catalog_size": res_slop["catalog_size"],
            "slop_before_score": res_slop["before_score"],
            "slop_after_score": res_slop["after_score"],
            "slop_score_delta": res_slop["score_delta"],
            "clean_score": res_clean["taste_craft_score"],
            "underdamped_zeta": res_under["physics"]["damping_ratio_zeta"],
            "underdamped_overshoot_pct": res_under["physics"]["peak_overshoot_pct"],
            "critically_damped_overshoot_pct": res_crit["physics"]["peak_overshoot_pct"],
            "rk4_max_error": res_under["physics"]["analytical_rk4_max_error"],
            "presets_verified": len(_DESIGN_PRESETS),
            "oklch_max_roundtrip_error": round(max_roundtrip, 12),
            "modern_web_findings_caught": res_modern["finding_count"],
            "modern_web_bytes_saved": res_modern["total_estimated_bytes_saved"],
            "specimen_canvas_bytes": res_canvas["html_bytes"],
            "specimen_external_urls": res_canvas["external_url_count"],
        },
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "UI design taste, 36-smell LLM UI auditor/polisher, exact damped harmonic "
            "spring physics & 60fps GPU compositor auditor, OKLCH WCAG 2.1 DESIGN.md/token "
            "compiler, 20-pattern Baseline modern web scanner, and offline HTML5 specimen studio."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter object (empty {} for self_cert).",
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
    if action == "audit_llm_ui_smells_and_polish":
        return _audit_llm_ui_smells_and_polish(params)
    if action == "synthesize_motion_and_spring_physics":
        return _synthesize_motion_and_spring_physics(params)
    if action == "compile_design_md_and_tokens":
        return _compile_design_md_and_tokens(params)
    if action == "scan_modern_web_guidance":
        return _scan_modern_web_guidance(params)
    return _render_taste_specimen_canvas(params)


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher supporting single payload dict or (action, params)."""
    try:
        if payload is None and extra_payload is None:
            action: Any = "self_cert"
            params: Any = {}
        elif payload is None and extra_payload is not None:
            raise ValueError("Action string is required when extra_payload is provided")
        elif isinstance(payload, dict) and extra_payload is None:
            if "action" in payload:
                action = payload["action"]
            elif not payload:
                action = "self_cert"
            else:
                raise ValueError("Missing required 'action' field in payload")
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = payload
            params = {} if extra_payload is None else extra_payload

        if not isinstance(action, str) or not action or not isinstance(params, dict):
            raise ValueError("Expected a non-empty action string and JSON object params")

        raw_result = _execute(action, params)
        result = _sanitize_json(raw_result)
        digest = _digest(result)
        return {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as error:
        return {"ok": False, "error": str(error)}
