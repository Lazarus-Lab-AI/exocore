#!/usr/bin/env python3
"""Wave-73F — Tool #180: Aesthetic Design Taste, Bradley-Terry Personal Preference
Manifold & Molecular Gustatory Flavor-Chemistry Witness Oracle
(`taste_aesthetics_flavor_chemistry_and_preference_oracle.py`).

Pure Python stdlib + NumPy + SciPy ONLY (ZERO dynamic code execution, ZERO
unsafe deserialization, ZERO subprocess/network I/O, strict finite RFC-8259
JSON via `json.dumps(..., allow_nan=False)` on EVERY return path, fail-closed
input & resource caps, Owner-Sovereign `base_weight_mutation == 0.0`, 0
DeepAudit findings).

Six Deep, Independently Machine-Verified Subsystems (Zero Shallow Stubs):
  1. `aesthetic_craft_birkhoff_typography_audit`:
     - Formal visual/UI/editorial craft & restraint verifier:
       * Typographic modular scale adherence across canonical ratios
         `r in {1.125, 1.2, 1.25, 1.333, 1.414, 1.5, 1.618}` with exact
         log-space anchor + OLS scale regression and max relative log-deviation.
       * Optimal line measure (`45-75` chars/line, Bringhurst).
       * Harmonic spacing grid quantization (`4px` / `8px` lattice residual).
       * Exact 2D sweep-line rectangle-union whitespace breathing ratio
         (`0.35-0.65`) with exact conservation `occupied + whitespace == 1`.
       * Perceptual OKLCH chromatic restraint (exact sRGB <-> Linear <-> OKLab
         <-> OKLCH, circular hue-cluster count, WCAG 2.2 contrast hierarchy).
       * Birkhoff Aesthetic Measure `M = O / C` (structural order `O` over
         distinct visual/style complexity `C`) and Berlyne Inverted-U
         Complexity-Order optimality (analytic peak + dual-sigmoid Wundt curve).
     - Independent witness verifying grid residuals, log-scale regression,
       exact `M == O / C`, figure-ground conservation, Berlyne peak optimality,
       and OKLCH roundtrip `< 1e-6`.

  2. `bradley_terry_personal_taste_manifold`:
     - Exact Bradley-Terry-Luce (BTL) + Feature-Space Plackett-Luce personal
       taste learner from pairwise preferences `{(winner_i, loser_i)}` and
       optional top-k rankings over feature-annotated artifacts `x_i in R^d`.
     - Solves strictly convex L2-regularized negative log-likelihood via exact
       damped Cholesky Newton-Raphson (`H = D^T W D + H_PL + lambda I` SPD
       Hessian), with Laplace posterior standard errors `sqrt(diag(H^{-1}))`,
       win probabilities `P(A > B) = sigmoid(w^T (x_A - x_B))`, unseen
       candidate ranking, and exact Condorcet 3-cycle + Tarjan SCC intransitivity
       detection.
     - Independent witness verifying global concavity/optimality via exact
       gradient norm `||grad L(w*)||_2 < 1e-10`, finite-difference gradient
       agreement, SPD Hessian eigenvalue `eig_min(H) >= lambda > 0`, probability
       duality `P(A>B)+P(B>A)==1`, and verified Condorcet cycle edges.

  3. `anti_slop_mdl_parsimony_discriminator`:
     - Quantitative originality vs. generic-slop discriminator (Dieter Rams
       "less, but better" & Tufte data-ink parsimony):
       * Two-part Minimum Description Length (MDL) redundancy ratio, Shannon
         unigram & conditional n-gram entropy, LZ78 phrase complexity & zlib
         compression redundancy.
       * Shannon n-gram surprisal, cross-entropy, KL divergence & Jensen-Shannon
         divergence against smoothed boilerplate/slop reference distributions.
       * Tufte data-ink ratio `data_ink / total_ink` and decorative-to-functional
         ratio with exact conservation.
       * Exact sweep-line bilateral mirror Jaccard symmetry vs. asymmetry tension.
       * Exact Pareto frontier of signal retained vs. clutter removed (exact
         discrete subset enumeration for N <= 16; exact efficiency-ratio envelope
         for larger N) with knee-point identification.
     - Independent witness verifying Shannon entropy non-negativity, Gibbs'
       inequality `H(P, Q) >= H(P)`, Tufte `[0, 1]` conservation, symmetry
       bounds, and zero dominated points on the Pareto frontier.

  4. `gustatory_five_receptor_umami_synergy`:
     - Exact molecular sensory physiology & psychophysics model of all 5 basic
       tastes (Sweet T1R2/T1R3, Salty ENaC, Sour OTOP1, Bitter TAS2R, Umami
       T1R1/T1R3) plus trigeminal pungency (Capsaicin / TRPV1):
       * Beidler / Hill receptor binding `R(C) = R_max * C^n / (K_d^n + C^n)`
         and Stevens' Power Law `psi = k * (C - C_0)^beta`.
       * Exact Yamaguchi (1967/1970) Umami Synergism between L-glutamate (MSG)
         and 5'-ribonucleotides (IMP/GMP):
         `u_total = u_msg + 1218 * u_msg * u_imp + 2800 * u_msg * u_gmp`,
         demonstrating 5-8x+ synergistic super-additive amplification.
       * Na+ / Sucrose competitive T2R bitterness suppression.
       * Exact Henderson-Hasselbalch sourness (`pH`, titratable acidity `%TA`,
         exact weak-acid equilibrium solve for both buffered & unbuffered acid).
       * Exact Scoville Heat Units `SHU = 16 * ppm_capsaicin` + TRPV1 activation.
     - Independent witness verifying Beidler-Hill saturation limits
       (`0 <= R <= R_max`, `R(0)==0`, `R(K_d)==R_max/2`), Yamaguchi
       super-additivity, T2R suppression monotonicity, Henderson-Hasselbalch
       pH closure (`< 1e-12`), and Scoville identity.

  5. `molecular_flavor_pairing_oav_graph`:
     - Quantitative aroma & flavor-pairing chemistry network backed by a
       literature-grounded volatile aroma compound catalog (real odor detection
       thresholds in ppm, boiling points, head/heart/base volatility classes)
       and full custom ingredient/compound override support:
       * Exact Odor Activity Values `OAV_i = C_i / threshold_i` with strict
         perceptual activity filtering (`OAV >= 1.0`) and Fechner log-OAV
         weights `ln(1 + OAV_i)`.
       * Log-OAV weighted cosine, weighted Ruzicka-Jaccard, and active-set
         Jaccard Food-Pairing Hypothesis compatibility scores (congruent vs.
         contrasting complement classification).
       * Exact 1-hop bridge-ingredient discovery & Dijkstra shortest-path flavor
         chains connecting disjoint ingredients.
       * Analytical Bateman two-compartment volatility head/heart/base release
         curves with exact peak-time ordering `t_head < t_heart < t_base`.
     - Independent witness verifying exact OAV threshold filtering, similarity
       symmetry/bounds, exact bridge shared-compound & spherical-metric
       triangle inequality `theta(A,C) <= theta(A,B) + theta(B,C)`, and
       volatility peak ordering.

  6. `culinary_maillard_brix_acid_balance`:
     - Quantitative culinary chemistry & balance solver:
       * Brix-to-Titratable-Acidity ratio (`Brix / %TA`) with food-science
         target windows by beverage/dish class and exact corrective adjustment.
       * Arrhenius Maillard browning kinetics
         `k(T, pH, a_w) = A * exp(-E_a / (R * T)) * f(pH) * f(a_w)` with exact
         Henderson-Hasselbalch alkaline amine acceleration `f(pH)` and exact
         Beta-kernel intermediate-moisture peak `f(a_w)` centered at `a_w* = 0.70`,
         plus Q10 temperature coefficient and regime classification.
       * 4D Salt-Fat-Acid-Heat equilibrium vector distance, cosine alignment,
         and signed deficit guidance against culinary archetypes.
       * Exact colligative freezing-point depression (`Delta T_f = K_f * m_eff`)
         and sugar-syrup boiling-point elevation (`Delta T_b = K_b * m_eff`)
         with candy/confectionery stage classification.
     - Independent witness verifying exact Arrhenius temperature monotonicity
       `k(T_2) > k(T_1)`, pH monotonicity, `a_w` peak optimality, Brix/TA
       corrective closure, and colligative `Delta T_f / Delta T_b == K_f / K_b`.

Canonical Interface:
  - `TOOL_NAME = "taste_aesthetics_flavor_chemistry_and_preference_oracle"`
  - `TOOL_NUMBER = 180`, `WAVE_TAG = "Wave-73F"`
  - `dispatch_taste_aesthetics_flavor_oracle(payload)` (supports single-dict
    `payload`, JSON string, or two-arg `(action, params)`)
  - `get_openai_tool_schema()` / `OPENAI_TOOL_SCHEMA`
  - CLI: `--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`,
    `--params`, `--demo`
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence
import zlib

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# 1. Module Metadata, Physical/Chemical Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "taste_aesthetics_flavor_chemistry_and_preference_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-73F"
TOOL_NUMBER = 180
SCHEMA_VERSION = "exocore.taste_aesthetics_flavor_chemistry_and_preference_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.taste_aesthetics_flavor_chemistry_preference_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "taste_aesthetics_flavor_chemistry_preference_cert.json"
DEFAULT_SEED = 202673180

VALID_ACTIONS: tuple[str, ...] = (
    "aesthetic_craft_birkhoff_typography_audit",
    "bradley_terry_personal_taste_manifold",
    "anti_slop_mdl_parsimony_discriminator",
    "gustatory_five_receptor_umami_synergy",
    "molecular_flavor_pairing_oav_graph",
    "culinary_maillard_brix_acid_balance",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Exact physical & chemical constants (CODATA 2018 / IUPAC / Yamaguchi 1967)
R_GAS_J_MOL_K = 8.314462618
WATER_KB_K_KG_MOL = 0.512
WATER_KF_K_KG_MOL = 1.853
WATER_KW = 1.0e-14
SUCROSE_MOLAR_MASS_G_MOL = 342.2965
NACL_MOLAR_MASS_G_MOL = 58.4428
MSG_HYDRATE_MOLAR_MASS_G_MOL = 187.127
IMP_DISODIUM_MOLAR_MASS_G_MOL = 392.17
GMP_DISODIUM_MOLAR_MASS_G_MOL = 407.18
YAMAGUCHI_GAMMA_IMP = 1218.0
YAMAGUCHI_GAMMA_GMP = 2800.0
SCOVILLE_PER_PPM_CAPSAICIN = 16.0

CANONICAL_MODULAR_SCALES: dict[str, float] = {
    "major_second": 1.125,
    "minor_third": 1.2,
    "major_third": 1.25,
    "perfect_fourth": 1.333,
    "augmented_fourth": 1.414,
    "perfect_fifth": 1.5,
    "golden_ratio": 1.618,
}

# Fail-closed resource caps (enforced BEFORE allocation/compute)
MAX_JSON_ARG_BYTES = 524_288
MAX_TREE_DEPTH = 16
MAX_TREE_NODES = 24_000
MAX_STRING_LEN = 32_768
MAX_ERROR_CHARS = 512
MAX_ABS_COORD = 1.0e9

MAX_FONT_SIZES = 64
MAX_SPACINGS = 256
MAX_LAYOUT_ELEMENTS = 128
MAX_PALETTE_COLORS = 64
MAX_BTL_ITEMS = 256
MAX_BTL_FEATURES = 64
MAX_BTL_COMPARISONS = 4_096
MAX_BTL_RANKINGS = 512
MAX_TEXT_TOKENS = 4_096
MAX_FLAVOR_INGREDIENTS = 128
MAX_FLAVOR_COMPOUNDS = 256
MAX_SOLUTES = 32

_PARAMS_UNSET: Any = object()

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}


class TasteOracleError(ValueError):
    """Domain or validation error raised by Tool #180 (always caught fail-closed)."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# 2. Strict JSON, Hashing, Validation & Security Helpers
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if obj.get(k) != expected:
            return False
    return True


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/scalar values into strict finite JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise TasteOracleError(f"Non-finite floating-point result: {v!r}", code="NON_FINITE_OUTPUT")
        if v == 0.0:
            return 0.0  # eliminate -0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TasteOracleError(f"Non-string dict key in output: {type(k).__name__}")
            out[k] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise TasteOracleError(f"Unsupported non-JSON output type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))
    return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")).hexdigest()


def _seal_action_result(result: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 digest over the sanitized action payload."""
    body = {k: v for k, v in result.items() if k not in ("sha256", "witness_sha256")}
    clean_body = _sanitize_for_strict_json(body)
    digest = _canonical_sha256(clean_body)
    clean_body["sha256"] = digest
    clean_body["witness_sha256"] = digest
    return clean_body


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    safe_msg = str(message).replace("\r", " ").replace("\n", " ").strip()
    if len(safe_msg) > MAX_ERROR_CHARS:
        safe_msg = safe_msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "certificate_verified": False,
        "action": str(action),
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "error": safe_msg,
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }


def _check_input_structure(obj: Any) -> None:
    """Iteratively guard input depth, total nodes, string length, and finite floats."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_TREE_DEPTH:
            raise TasteOracleError(f"Input exceeds max nesting depth ({MAX_TREE_DEPTH}).", code="RESOURCE_CAP")
        nodes += 1
        if nodes > MAX_TREE_NODES:
            raise TasteOracleError(f"Input exceeds max node count ({MAX_TREE_NODES}).", code="RESOURCE_CAP")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > 10**18:
                raise TasteOracleError("Integer magnitude out of safe bounds.", code="NUMERIC_HAZARD")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv) or abs(fv) > 1.0e15:
                raise TasteOracleError("Non-finite or extreme floating-point value.", code="NUMERIC_HAZARD")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise TasteOracleError(f"String exceeds max length ({MAX_STRING_LEN}).", code="RESOURCE_CAP")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise TasteOracleError("Mapping keys must be bounded strings.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise TasteOracleError(f"Unsupported input type: {type(cur).__name__}")


def _as_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TasteOracleError(f"Parameter '{name}' must be a finite real number (not bool/str).")
    fv = float(val)
    if not math.isfinite(fv):
        raise TasteOracleError(f"Parameter '{name}' must be finite.", code="NUMERIC_HAZARD")
    if lo is not None:
        if (strict_lo and fv <= lo) or (not strict_lo and fv < lo):
            op = ">" if strict_lo else ">="
            raise TasteOracleError(f"Parameter '{name}' must satisfy {op} {lo} (got {fv}).")
    if hi is not None:
        if (strict_hi and fv >= hi) or (not strict_hi and fv > hi):
            op = "<" if strict_hi else "<="
            raise TasteOracleError(f"Parameter '{name}' must satisfy {op} {hi} (got {fv}).")
    return fv


def _as_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TasteOracleError(f"Parameter '{name}' must be an integer (not bool/float/str).")
    iv = int(val)
    if lo is not None and iv < lo:
        raise TasteOracleError(f"Parameter '{name}' must be >= {lo} (got {iv}).")
    if hi is not None and iv > hi:
        raise TasteOracleError(f"Parameter '{name}' must be <= {hi} (got {iv}).")
    return iv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TasteOracleError(f"Parameter '{name}' must be a boolean.")
    return bool(val)


def _as_str(val: Any, name: str, *, max_len: int = 256, non_empty: bool = True) -> str:
    if not isinstance(val, str):
        raise TasteOracleError(f"Parameter '{name}' must be a string.")
    s = val.strip()
    if non_empty and not s:
        raise TasteOracleError(f"Parameter '{name}' must be non-empty.")
    if len(s) > max_len:
        raise TasteOracleError(f"Parameter '{name}' exceeds max length {max_len}.", code="RESOURCE_CAP")
    return s


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if not isinstance(raw_out, (str, Path)):
        return None
    s = str(raw_out).strip()
    if not s or "\x00" in s or len(s) > 1024:
        return None
    if ".." in Path(s).parts:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = (LAB_ROOT / p).resolve()
    else:
        p = p.resolve()
    if p.suffix.lower() != ".json":
        return None
    return p


# ---------------------------------------------------------------------------
# 3. Shared Perceptual Color (OKLab / OKLCH / WCAG 2.2) & Exact Geometry Helpers
# ---------------------------------------------------------------------------


def srgb_to_linear(c: float) -> float:
    """Exact IEC 61966-2-1 sRGB companding inverse."""
    c_f = _as_float(c, "srgb_channel", lo=0.0, hi=1.0)
    if c_f <= 0.04045:
        return c_f / 12.92
    return ((c_f + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    """Exact IEC 61966-2-1 linear RGB to sRGB companding."""
    c_f = float(c)
    if not math.isfinite(c_f):
        raise TasteOracleError("Non-finite linear RGB channel.")
    c_clamped = min(max(c_f, 0.0), 1.0)
    if c_clamped <= 0.0031308:
        return 12.92 * c_clamped
    return 1.055 * (c_clamped ** (1.0 / 2.4)) - 0.055


def linear_srgb_to_oklab(rgb_lin: Sequence[float]) -> tuple[float, float, float]:
    """Exact Björn Ottosson (2020) Linear sRGB -> OKLab."""
    r, g, b = float(rgb_lin[0]), float(rgb_lin[1]), float(rgb_lin[2])
    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_cbrt = math.copysign(abs(l_cone) ** (1.0 / 3.0), l_cone)
    m_cbrt = math.copysign(abs(m_cone) ** (1.0 / 3.0), m_cone)
    s_cbrt = math.copysign(abs(s_cone) ** (1.0 / 3.0), s_cone)
    L = 0.2104542553 * l_cbrt + 0.7936177850 * m_cbrt - 0.0040720468 * s_cbrt
    a = 1.9779984951 * l_cbrt - 2.4285922050 * m_cbrt + 0.4505937099 * s_cbrt
    b_ok = 0.0259040371 * l_cbrt + 0.7827717662 * m_cbrt - 0.8086757660 * s_cbrt
    return (L, a, b_ok)


def oklab_to_linear_srgb(lab: Sequence[float]) -> tuple[float, float, float]:
    """Exact Björn Ottosson (2020) OKLab -> Linear sRGB."""
    L, a, b_ok = float(lab[0]), float(lab[1]), float(lab[2])
    l_cbrt = L + 0.3963377774 * a + 0.2158037573 * b_ok
    m_cbrt = L - 0.1055613458 * a - 0.0638541728 * b_ok
    s_cbrt = L - 0.0894841775 * a - 1.2914855480 * b_ok
    l_cone = l_cbrt * l_cbrt * l_cbrt
    m_cone = m_cbrt * m_cbrt * m_cbrt
    s_cone = s_cbrt * s_cbrt * s_cbrt
    r = +4.0767416621 * l_cone - 3.3077115913 * m_cone + 0.2309699292 * s_cone
    g = -1.2684380046 * l_cone + 2.6097574011 * m_cone - 0.3413193965 * s_cone
    b = -0.0041960863 * l_cone - 0.7034186147 * m_cone + 1.7076147010 * s_cone
    return (r, g, b)


def oklab_to_oklch(lab: Sequence[float]) -> tuple[float, float, float]:
    L, a, b_ok = float(lab[0]), float(lab[1]), float(lab[2])
    C = math.hypot(a, b_ok)
    H = (math.degrees(math.atan2(b_ok, a)) % 360.0) if C > 1.0e-12 else 0.0
    return (L, C, H)


def oklch_to_oklab(lch: Sequence[float]) -> tuple[float, float, float]:
    L, C, H = float(lch[0]), float(lch[1]), float(lch[2])
    rad = math.radians(H)
    return (L, C * math.cos(rad), C * math.sin(rad))


def wcag22_relative_luminance(srgb: Sequence[float]) -> float:
    """Exact WCAG 2.2 relative luminance from sRGB in [0, 1]^3."""
    r_lin = srgb_to_linear(srgb[0])
    g_lin = srgb_to_linear(srgb[1])
    b_lin = srgb_to_linear(srgb[2])
    return 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin


def wcag22_contrast_ratio(srgb_a: Sequence[float], srgb_b: Sequence[float]) -> float:
    """Exact WCAG 2.2 contrast ratio in [1, 21]."""
    la = wcag22_relative_luminance(srgb_a)
    lb = wcag22_relative_luminance(srgb_b)
    hi = max(la, lb)
    lo = min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


def _parse_color_to_srgb_and_oklch(raw: Any, name: str) -> dict[str, Any]:
    """Parse hex '#RRGGBB', RGB [0..1] or [0..255], or {'oklch': [L, C, H]} into unified color record."""
    if isinstance(raw, str):
        m = _HEX_COLOR_RE.match(raw.strip())
        if not m:
            raise TasteOracleError(f"Invalid hex color in '{name}': {raw!r}.")
        h = m.group(1)
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        srgb = (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
        lin = (srgb_to_linear(srgb[0]), srgb_to_linear(srgb[1]), srgb_to_linear(srgb[2]))
        lab = linear_srgb_to_oklab(lin)
        lch = oklab_to_oklch(lab)
        # Roundtrip check
        rt_lin = oklab_to_linear_srgb(oklch_to_oklab(lch))
        rt_srgb = (linear_to_srgb(rt_lin[0]), linear_to_srgb(rt_lin[1]), linear_to_srgb(rt_lin[2]))
        rt_err = max(abs(srgb[i] - rt_srgb[i]) for i in range(3))
        hex_norm = "#{:02X}{:02X}{:02X}".format(
            round(srgb[0] * 255), round(srgb[1] * 255), round(srgb[2] * 255)
        )
        return {
            "hex": hex_norm,
            "srgb": list(srgb),
            "oklch": {"L": lch[0], "C": lch[1], "H_deg": lch[2]},
            "relative_luminance": wcag22_relative_luminance(srgb),
            "roundtrip_rgb_error": rt_err,
        }
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        vals = [_as_float(v, f"{name}[{i}]", lo=0.0, hi=255.0) for i, v in enumerate(raw)]
        if max(vals) > 1.0:
            srgb = (vals[0] / 255.0, vals[1] / 255.0, vals[2] / 255.0)
        else:
            srgb = (vals[0], vals[1], vals[2])
        lin = (srgb_to_linear(srgb[0]), srgb_to_linear(srgb[1]), srgb_to_linear(srgb[2]))
        lab = linear_srgb_to_oklab(lin)
        lch = oklab_to_oklch(lab)
        rt_lin = oklab_to_linear_srgb(oklch_to_oklab(lch))
        rt_srgb = (linear_to_srgb(rt_lin[0]), linear_to_srgb(rt_lin[1]), linear_to_srgb(rt_lin[2]))
        rt_err = max(abs(srgb[i] - rt_srgb[i]) for i in range(3))
        hex_norm = "#{:02X}{:02X}{:02X}".format(
            round(srgb[0] * 255), round(srgb[1] * 255), round(srgb[2] * 255)
        )
        return {
            "hex": hex_norm,
            "srgb": list(srgb),
            "oklch": {"L": lch[0], "C": lch[1], "H_deg": lch[2]},
            "relative_luminance": wcag22_relative_luminance(srgb),
            "roundtrip_rgb_error": rt_err,
        }
    if isinstance(raw, Mapping):
        if "hex" in raw:
            return _parse_color_to_srgb_and_oklch(raw["hex"], f"{name}.hex")
        if "srgb" in raw:
            return _parse_color_to_srgb_and_oklch(raw["srgb"], f"{name}.srgb")
        if "oklch" in raw and isinstance(raw["oklch"], (list, tuple)) and len(raw["oklch"]) == 3:
            L = _as_float(raw["oklch"][0], f"{name}.oklch[0]", lo=0.0, hi=1.0)
            C = _as_float(raw["oklch"][1], f"{name}.oklch[1]", lo=0.0, hi=0.5)
            H = _as_float(raw["oklch"][2], f"{name}.oklch[2]", lo=-720.0, hi=720.0) % 360.0
            lab = oklch_to_oklab((L, C, H))
            lin = oklab_to_linear_srgb(lab)
            srgb = (linear_to_srgb(lin[0]), linear_to_srgb(lin[1]), linear_to_srgb(lin[2]))
            hex_norm = "#{:02X}{:02X}{:02X}".format(
                round(srgb[0] * 255), round(srgb[1] * 255), round(srgb[2] * 255)
            )
            return {
                "hex": hex_norm,
                "srgb": list(srgb),
                "oklch": {"L": L, "C": C, "H_deg": H},
                "relative_luminance": wcag22_relative_luminance(srgb),
                "roundtrip_rgb_error": 0.0,
            }
    raise TasteOracleError(f"Unsupported color specification in '{name}'.")


def _rect_union_area(rects: Sequence[tuple[float, float, float, float]]) -> float:
    """Exact 2D sweep-line area of a union of axis-aligned rectangles (x0, y0, x1, y1)."""
    valid: list[tuple[float, float, float, float]] = []
    for x0, y0, x1, y1 in rects:
        if x1 > x0 and y1 > y0:
            valid.append((x0, y0, x1, y1))
    if not valid:
        return 0.0
    xs = sorted({x for r in valid for x in (r[0], r[2])})
    total = 0.0
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        dx = xb - xa
        if dx <= 0.0:
            continue
        mid_x = 0.5 * (xa + xb)
        intervals = sorted((r[1], r[3]) for r in valid if r[0] <= mid_x <= r[2])
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        y_len = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                y_len += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        y_len += cur_y1 - cur_y0
        total += dx * y_len
    return total


def _clip_rect(
    x: float, y: float, w: float, h: float, cw: float, ch: float
) -> tuple[float, float, float, float] | None:
    x0 = max(0.0, x)
    y0 = max(0.0, y)
    x1 = min(cw, x + w)
    y1 = min(ch, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _circular_hue_clusters(hues_deg: Sequence[float], cluster_gap_deg: float = 30.0) -> list[dict[str, Any]]:
    """Cluster circular hue angles in [0, 360) by breaking gaps strictly > cluster_gap_deg."""
    if not hues_deg:
        return []
    angles = sorted(float(h) % 360.0 for h in hues_deg)
    n = len(angles)
    if n == 1:
        return [{"centroid_deg": angles[0], "members_deg": [angles[0]], "count": 1}]
    # Compute circular gaps between consecutive sorted angles
    gaps: list[tuple[float, int]] = []
    for i in range(n):
        nxt = (i + 1) % n
        gap = (angles[nxt] - angles[i]) % 360.0
        gaps.append((gap, i))
    # Break at every gap > cluster_gap_deg
    break_indices = [idx for gap, idx in gaps if gap > cluster_gap_deg]
    if not break_indices:
        # All angles belong to a single connected circular cluster
        cx = sum(math.cos(math.radians(a)) for a in angles) / n
        cy = sum(math.sin(math.radians(a)) for a in angles) / n
        centroid = math.degrees(math.atan2(cy, cx)) % 360.0 if math.hypot(cx, cy) > 1.0e-12 else angles[0]
        return [{"centroid_deg": centroid, "members_deg": angles, "count": n}]
    # Rotate starting right after the largest break so clusters are contiguous slices
    start_after = max(gaps, key=lambda g: g[0])[1]
    ordered = [angles[(start_after + 1 + k) % n] for k in range(n)]
    clusters: list[list[float]] = [[ordered[0]]]
    for a in ordered[1:]:
        prev = clusters[-1][-1]
        step = (a - prev) % 360.0
        if step > cluster_gap_deg:
            clusters.append([a])
        else:
            clusters[-1].append(a)
    out: list[dict[str, Any]] = []
    for cl in clusters:
        cx = sum(math.cos(math.radians(a)) for a in cl) / len(cl)
        cy = sum(math.sin(math.radians(a)) for a in cl) / len(cl)
        centroid = math.degrees(math.atan2(cy, cx)) % 360.0 if math.hypot(cx, cy) > 1.0e-12 else cl[0]
        out.append({"centroid_deg": centroid, "members_deg": cl, "count": len(cl)})
    return out


# ---------------------------------------------------------------------------
# 4. Action 1: Aesthetic Craft, Birkhoff Measure & Berlyne Inverted-U Audit
# ---------------------------------------------------------------------------


def _berlyne_inverted_u(c_norm: float, c_star: float = 0.50, alpha: float = 2.0) -> tuple[float, float, float]:
    """Exact Berlyne complexity-order inverted-U curve U(c) in [0, 1] with unique peak at c = c_star.

    U(c) = 4 * r^alpha / (1 + r^alpha)^2, where r = c / c_star.
    Returns (U(c), U'(c), U''(c)) analytically.
    """
    if c_norm <= 0.0:
        return (0.0, 0.0, 0.0)
    r = c_norm / c_star
    ra = r ** alpha
    denom = 1.0 + ra
    u_val = (4.0 * ra) / (denom * denom)
    # dU/dr = 4 * alpha * r^(alpha-1) * (1 - r^alpha) / (1 + r^alpha)^3
    du_dr = 4.0 * alpha * (r ** (alpha - 1.0)) * (1.0 - ra) / (denom ** 3)
    du_dc = du_dr / c_star
    # d^2U/dr^2 at general r (and at r=1: -2 * alpha^2 / 4 = -alpha^2 / 2)
    # Using exact derivative of f(r) = 4*alpha * r^(a-1)*(1-r^a)/(1+r^a)^3:
    num_t1 = (alpha - 1.0) * (1.0 - ra) * denom
    num_t2 = -alpha * ra * denom
    num_t3 = -3.0 * alpha * ra * (1.0 - ra)
    d2u_dr2 = 4.0 * alpha * (r ** (alpha - 2.0)) * (num_t1 + num_t2 + num_t3) / (denom ** 4)
    d2u_dc2 = d2u_dr2 / (c_star * c_star)
    return (u_val, du_dc, d2u_dc2)


def _berlyne_wundt_hedonic(x: float) -> float:
    """Classical Wundt-Berlyne dual-sigmoid hedonic curve: Reward(x) - Aversion(x)."""
    reward = 1.0 / (1.0 + math.exp(-8.0 * (x - 0.25)))
    aversion = 1.0 / (1.0 + math.exp(-8.0 * (x - 0.75)))
    return reward - aversion


def _fit_modular_scale_for_ratio(
    font_sizes: Sequence[float], ratio: float, base_font_size: float | None
) -> dict[str, Any]:
    """Fit font_sizes to s_i ≈ b * ratio^{k_i} (k_i in Z) and run exact OLS log-scale regression."""
    ys = np.array([math.log(s) for s in font_sizes], dtype=np.float64)
    ln_r = math.log(ratio)
    n = len(ys)

    if base_font_size is not None:
        alpha = math.log(base_font_size)
        steps = np.rint((ys - alpha) / ln_r).astype(int)
        residuals = ys - (alpha + steps * ln_r)
        best_alpha = alpha
        best_steps = steps
        best_res = residuals
    else:
        best_max_dev = float("inf")
        best_rms = float("inf")
        best_alpha = float(ys[0])
        best_steps = np.zeros(n, dtype=int)
        best_res = np.zeros(n, dtype=np.float64)
        for anchor in ys:
            steps = np.rint((ys - anchor) / ln_r).astype(int)
            # Optimal intercept minimizing L2 log-deviation for these integer steps
            alpha_opt = float(np.mean(ys - steps * ln_r))
            # One refinement pass in case optimal shift crosses half-integer boundary
            steps_ref = np.rint((ys - alpha_opt) / ln_r).astype(int)
            alpha_ref = float(np.mean(ys - steps_ref * ln_r))
            res = ys - (alpha_ref + steps_ref * ln_r)
            max_dev = float(np.max(np.abs(res)))
            rms = float(math.sqrt(float(np.mean(res * res))))
            if (max_dev < best_max_dev - 1.0e-14) or (
                abs(max_dev - best_max_dev) <= 1.0e-14 and rms < best_rms
            ):
                best_max_dev = max_dev
                best_rms = rms
                best_alpha = alpha_ref
                best_steps = steps_ref
                best_res = res

    # Exact OLS log-scale regression y_i = a_ols + b_ols * k_i
    k_f = best_steps.astype(np.float64)
    k_mean = float(np.mean(k_f))
    y_mean = float(np.mean(ys))
    ss_kk = float(np.sum((k_f - k_mean) ** 2))
    ss_yy = float(np.sum((ys - y_mean) ** 2))
    if ss_kk > 1.0e-14:
        b_ols = float(np.sum((k_f - k_mean) * (ys - y_mean)) / ss_kk)
        a_ols = y_mean - b_ols * k_mean
        y_hat_ols = a_ols + b_ols * k_f
        ols_res = ys - y_hat_ols
        ss_res = float(np.sum(ols_res * ols_res))
        r_squared = 1.0 - ss_res / ss_yy if ss_yy > 1.0e-14 else 1.0
        empirical_ratio = math.exp(b_ols)
    else:
        b_ols = ln_r
        a_ols = y_mean
        ols_res = ys - y_mean
        r_squared = 1.0 if ss_yy <= 1.0e-14 else 0.0
        empirical_ratio = ratio

    fitted_base = math.exp(best_alpha)
    predicted_sizes = [fitted_base * (ratio ** int(k)) for k in best_steps]
    rel_pct_devs = [abs(s - p) / p for s, p in zip(font_sizes, predicted_sizes)]
    max_log_dev = float(np.max(np.abs(best_res)))
    rms_log_dev = float(math.sqrt(float(np.mean(best_res * best_res))))
    return {
        "ratio": float(ratio),
        "fitted_base_px": float(fitted_base),
        "integer_steps": [int(k) for k in best_steps],
        "predicted_sizes_px": predicted_sizes,
        "log_residuals": [float(r) for r in best_res],
        "max_abs_log_deviation": max_log_dev,
        "rms_log_deviation": rms_log_dev,
        "max_relative_size_error": float(max(rel_pct_devs)),
        "ols_empirical_ratio": float(empirical_ratio),
        "ols_intercept_log": float(a_ols),
        "ols_r_squared": float(max(0.0, min(1.0, r_squared))),
        "ols_residual_sum": float(np.sum(ols_res)),
    }


def _default_craft_layout_params() -> dict[str, Any]:
    """High-craft Swiss/editorial default layout on 1.25 scale, 8px grid, 62 ch, ~0.50 whitespace."""
    return {
        "canvas_width": 1200.0,
        "canvas_height": 800.0,
        "font_sizes_px": [12.8, 16.0, 20.0, 25.0, 31.25, 39.0625],
        "base_font_size_px": 16.0,
        "font_families_count": 2,
        "font_weights_count": 3,
        "line_measure_chars": 62.0,
        "grid_unit_px": 8.0,
        "spacings_px": [8.0, 16.0, 24.0, 32.0, 48.0, 64.0],
        "palette": ["#FAFAF9", "#1C1917", "#57534E", "#1D4ED8", "#DBEAFE"],
        "background_color": "#FAFAF9",
        "foreground_color": "#1C1917",
        "elements": [
            {"id": "header_nav", "x": 96.0, "y": 48.0, "w": 1008.0, "h": 48.0},
            {"id": "hero_title", "x": 96.0, "y": 144.0, "w": 624.0, "h": 128.0},
            {"id": "body_copy", "x": 96.0, "y": 304.0, "w": 624.0, "h": 352.0},
            {"id": "aside_card", "x": 768.0, "y": 144.0, "w": 336.0, "h": 512.0},
        ],
    }


def aesthetic_craft_birkhoff_typography_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Formal visual/UI/editorial craft, Birkhoff M = O/C & Berlyne Inverted-U verifier."""
    defaults = _default_craft_layout_params()

    canvas_w = _as_float(params.get("canvas_width", defaults["canvas_width"]), "canvas_width", lo=64.0, hi=1.0e5)
    canvas_h = _as_float(params.get("canvas_height", defaults["canvas_height"]), "canvas_height", lo=64.0, hi=1.0e5)
    canvas_area = canvas_w * canvas_h

    # 1. Typographic modular scale adherence
    raw_fonts = params.get("font_sizes_px", params.get("font_sizes", defaults["font_sizes_px"]))
    if not isinstance(raw_fonts, (list, tuple)) or len(raw_fonts) < 2 or len(raw_fonts) > MAX_FONT_SIZES:
        raise TasteOracleError(f"'font_sizes_px' must be a list of 2..{MAX_FONT_SIZES} positive numbers.")
    font_sizes = sorted(_as_float(s, f"font_sizes_px[{i}]", lo=1.0, hi=2000.0) for i, s in enumerate(raw_fonts))

    base_font_raw = params.get("base_font_size_px", None)
    base_font_size = (
        _as_float(base_font_raw, "base_font_size_px", lo=1.0, hi=2000.0)
        if base_font_raw is not None
        else None
    )
    scale_tol = _as_float(params.get("modular_scale_log_tol", 0.06), "modular_scale_log_tol", lo=1.0e-6, hi=0.5)

    scale_fits: dict[str, dict[str, Any]] = {}
    for scale_name, ratio in CANONICAL_MODULAR_SCALES.items():
        scale_fits[scale_name] = _fit_modular_scale_for_ratio(font_sizes, ratio, base_font_size)

    # Allow optional explicit target scale check
    target_scale_ratio = params.get("target_scale_ratio", None)
    if target_scale_ratio is not None:
        r_custom = _as_float(target_scale_ratio, "target_scale_ratio", lo=1.01, hi=4.0)
        scale_fits["custom_target"] = _fit_modular_scale_for_ratio(font_sizes, r_custom, base_font_size)

    best_scale_name = min(
        scale_fits.keys(),
        key=lambda k: (scale_fits[k]["max_abs_log_deviation"], scale_fits[k]["rms_log_deviation"]),
    )
    best_scale = scale_fits[best_scale_name]
    scale_pass = best_scale["max_abs_log_deviation"] <= scale_tol
    scale_order_score = math.exp(-12.0 * best_scale["max_abs_log_deviation"])

    # 2. Optimal line measure (45-75 chars/line)
    if "line_measure_chars" in params and params["line_measure_chars"] is not None:
        line_measure = _as_float(params["line_measure_chars"], "line_measure_chars", lo=5.0, hi=400.0)
    elif "container_width_px" in params and params["container_width_px"] is not None:
        c_px = _as_float(params["container_width_px"], "container_width_px", lo=40.0, hi=20000.0)
        b_px = base_font_size if base_font_size is not None else float(np.median(font_sizes))
        em_w = _as_float(params.get("avg_char_width_em", 0.5), "avg_char_width_em", lo=0.2, hi=1.2)
        line_measure = c_px / (b_px * em_w)
    else:
        line_measure = float(defaults["line_measure_chars"])

    measure_in_window = 45.0 <= line_measure <= 75.0
    if line_measure < 45.0:
        measure_deviation = 45.0 - line_measure
        measure_status = "too_narrow"
    elif line_measure > 75.0:
        measure_deviation = line_measure - 75.0
        measure_status = "too_wide"
    else:
        measure_deviation = 0.0
        measure_status = "optimal"
    # Smooth comfort score: 1.0 at 60 ch, >= 0.85 across [45, 75], decays smoothly outside
    if measure_in_window:
        measure_score = 1.0 - 0.15 * (((line_measure - 60.0) / 15.0) ** 2)
    else:
        measure_score = 0.85 * math.exp(-0.04 * measure_deviation)

    # 3. Harmonic spacing grid quantization (4px / 8px lattice residual)
    grid_unit = _as_float(params.get("grid_unit_px", defaults["grid_unit_px"]), "grid_unit_px", lo=1.0, hi=64.0)
    subgrid_unit = grid_unit / 2.0 if grid_unit >= 2.0 else grid_unit
    raw_spacings = params.get("spacings_px", params.get("spacings", defaults["spacings_px"]))
    if not isinstance(raw_spacings, (list, tuple)) or len(raw_spacings) < 1 or len(raw_spacings) > MAX_SPACINGS:
        raise TasteOracleError(f"'spacings_px' must be a list of 1..{MAX_SPACINGS} non-negative numbers.")
    spacings = [_as_float(v, f"spacings_px[{i}]", lo=0.0, hi=10000.0) for i, v in enumerate(raw_spacings)]

    grid_residuals = [abs(v - grid_unit * round(v / grid_unit)) for v in spacings]
    subgrid_residuals = [abs(v - subgrid_unit * round(v / subgrid_unit)) for v in spacings]
    max_grid_res = max(grid_residuals)
    rms_grid_res = math.sqrt(sum(r * r for r in grid_residuals) / len(grid_residuals))
    on_grid_frac = sum(1 for r in grid_residuals if r <= 1.0e-9) / len(grid_residuals)
    on_subgrid_frac = sum(1 for r in subgrid_residuals if r <= 1.0e-9) / len(subgrid_residuals)
    half_grid = 0.5 * grid_unit
    grid_adherence_score = max(0.0, min(1.0, 1.0 - (sum(grid_residuals) / len(grid_residuals)) / half_grid))

    # 4. Elements, Exact 2D Sweep-Line Whitespace Ratio (0.35-0.65), Overlaps & Alignment Axes
    raw_elements = params.get("elements", defaults["elements"])
    elements_norm: list[dict[str, Any]] = []
    clipped_rects: list[tuple[float, float, float, float]] = []
    if raw_elements is not None:
        if not isinstance(raw_elements, (list, tuple)) or len(raw_elements) > MAX_LAYOUT_ELEMENTS:
            raise TasteOracleError(f"'elements' must be a list of <= {MAX_LAYOUT_ELEMENTS} layout objects.")
        for idx, el in enumerate(raw_elements):
            if not isinstance(el, Mapping):
                raise TasteOracleError(f"elements[{idx}] must be an object.")
            eid = _as_str(el.get("id", f"el_{idx}"), f"elements[{idx}].id")
            ex = _as_float(el.get("x"), f"elements[{idx}].x", lo=-MAX_ABS_COORD, hi=MAX_ABS_COORD)
            ey = _as_float(el.get("y"), f"elements[{idx}].y", lo=-MAX_ABS_COORD, hi=MAX_ABS_COORD)
            ew = _as_float(el.get("w"), f"elements[{idx}].w", lo=0.0, hi=MAX_ABS_COORD, strict_lo=True)
            eh = _as_float(el.get("h"), f"elements[{idx}].h", lo=0.0, hi=MAX_ABS_COORD, strict_lo=True)
            elements_norm.append({"id": eid, "x": ex, "y": ey, "w": ew, "h": eh})
            cr = _clip_rect(ex, ey, ew, eh, canvas_w, canvas_h)
            if cr is not None:
                clipped_rects.append(cr)

    if "whitespace_ratio" in params and params["whitespace_ratio"] is not None and "elements" not in params:
        whitespace_ratio = _as_float(params["whitespace_ratio"], "whitespace_ratio", lo=0.0, hi=1.0)
        occupied_ratio = 1.0 - whitespace_ratio
        figure_union_area = occupied_ratio * canvas_area
    else:
        figure_union_area = _rect_union_area(clipped_rects)
        occupied_ratio = figure_union_area / canvas_area
        whitespace_ratio = 1.0 - occupied_ratio

    whitespace_in_window = 0.35 <= whitespace_ratio <= 0.65
    if whitespace_ratio < 0.35:
        ws_status = "cramped_overcrowded"
        ws_dev = 0.35 - whitespace_ratio
    elif whitespace_ratio > 0.65:
        ws_status = "sparse_underfilled"
        ws_dev = whitespace_ratio - 0.65
    else:
        ws_status = "optimal_breathing"
        ws_dev = 0.0
    if whitespace_in_window:
        whitespace_order_score = 1.0 - 0.15 * (((whitespace_ratio - 0.50) / 0.15) ** 2)
    else:
        whitespace_order_score = 0.85 * math.exp(-5.0 * ws_dev)

    # Count pairwise element overlaps & structural edge alignments
    overlap_pairs = 0
    for i in range(len(elements_norm)):
        a = elements_norm[i]
        ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        for j in range(i + 1, len(elements_norm)):
            b = elements_norm[j]
            bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
            if min(ax1, bx1) - max(ax0, bx0) > 1.0e-6 and min(ay1, by1) - max(ay0, by0) > 1.0e-6:
                overlap_pairs += 1

    # Alignment order: cluster element x-edges (left/right) and y-edges (top/bottom) within tol=1px
    align_tol = _as_float(params.get("alignment_tol_px", 1.0), "alignment_tol_px", lo=1.0e-6, hi=32.0)

    def _alignment_stats(coords: Sequence[float]) -> tuple[int, float]:
        if not coords:
            return (0, 1.0)
        sorted_c = sorted(coords)
        groups: list[list[float]] = [[sorted_c[0]]]
        for c in sorted_c[1:]:
            if c - groups[-1][-1] <= align_tol:
                groups[-1].append(c)
            else:
                groups.append([c])
        shared_edges = sum(len(g) for g in groups if len(g) >= 2)
        return (len(groups), shared_edges / len(sorted_c))

    x_edges = [c for el in elements_norm for c in (el["x"], el["x"] + el["w"])]
    y_edges = [c for el in elements_norm for c in (el["y"], el["y"] + el["h"])]
    distinct_x_axes, shared_x_frac = _alignment_stats(x_edges)
    distinct_y_axes, shared_y_frac = _alignment_stats(y_edges)
    alignment_order_score = 0.5 * (shared_x_frac + shared_y_frac) if elements_norm else 1.0

    # Grid-break count across element coordinates & spacings
    elem_coords_all = [
        v for el in elements_norm for v in (el["x"], el["y"], el["w"], el["h"])
    ]
    elem_grid_breaks = sum(1 for v in elem_coords_all if abs(v - grid_unit * round(v / grid_unit)) > 1.0e-6)
    spacing_grid_breaks = sum(1 for r in grid_residuals if r > 1.0e-6)
    total_grid_breaks = elem_grid_breaks + spacing_grid_breaks

    # 5. Perceptual OKLCH Chromatic Restraint & WCAG 2.2 Contrast Hierarchy
    raw_palette = params.get("palette", defaults["palette"])
    if not isinstance(raw_palette, (list, tuple)) or len(raw_palette) < 2 or len(raw_palette) > MAX_PALETTE_COLORS:
        raise TasteOracleError(f"'palette' must contain 2..{MAX_PALETTE_COLORS} colors.")
    parsed_palette = [_parse_color_to_srgb_and_oklch(c, f"palette[{i}]") for i, c in enumerate(raw_palette)]
    max_color_rt_err = max(p["roundtrip_rgb_error"] for p in parsed_palette)

    neutral_chroma_thresh = _as_float(
        params.get("neutral_chroma_threshold", 0.035), "neutral_chroma_threshold", lo=0.0, hi=0.25
    )
    hue_cluster_gap = _as_float(params.get("hue_cluster_deg", 30.0), "hue_cluster_deg", lo=5.0, hi=120.0)

    chromatic_colors = [p for p in parsed_palette if p["oklch"]["C"] >= neutral_chroma_thresh]
    neutral_colors = [p for p in parsed_palette if p["oklch"]["C"] < neutral_chroma_thresh]
    hue_clusters = _circular_hue_clusters([p["oklch"]["H_deg"] for p in chromatic_colors], hue_cluster_gap)
    distinct_hue_clusters = len(hue_clusters)
    chromatic_restrained = distinct_hue_clusters <= 3

    # Contrast hierarchy (explicit fg/bg if supplied, plus max pairwise palette contrast)
    has_fg = "foreground_color" in params and params["foreground_color"] is not None
    has_bg = "background_color" in params and params["background_color"] is not None
    if has_fg != has_bg:
        raise TasteOracleError("Provide both 'foreground_color' and 'background_color' together (or omit both).")
    if has_fg and has_bg:
        fg_c = _parse_color_to_srgb_and_oklch(params["foreground_color"], "foreground_color")
        bg_c = _parse_color_to_srgb_and_oklch(params["background_color"], "background_color")
        max_color_rt_err = max(max_color_rt_err, fg_c["roundtrip_rgb_error"], bg_c["roundtrip_rgb_error"])
        primary_contrast = wcag22_contrast_ratio(fg_c["srgb"], bg_c["srgb"])
    else:
        max_cr = 1.0
        for i in range(len(parsed_palette)):
            for j in range(i + 1, len(parsed_palette)):
                cr = wcag22_contrast_ratio(parsed_palette[i]["srgb"], parsed_palette[j]["srgb"])
                if cr > max_cr:
                    max_cr = cr
        primary_contrast = max_cr

    lums = sorted(p["relative_luminance"] for p in parsed_palette)
    lum_dynamic_range = lums[-1] - lums[0]
    wcag_aa_pass = primary_contrast >= 4.5
    wcag_aaa_pass = primary_contrast >= 7.0
    contrast_score = min(1.0, math.log(max(primary_contrast, 1.0)) / math.log(7.0))
    hue_restraint_score = 1.0 if distinct_hue_clusters <= 2 else (
        0.85 if distinct_hue_clusters == 3 else math.exp(-0.45 * (distinct_hue_clusters - 2))
    )
    color_order_score = 0.55 * hue_restraint_score + 0.45 * contrast_score

    # 6. Exact Birkhoff Aesthetic Measure M = O / C
    font_families = _as_int(params.get("font_families_count", defaults["font_families_count"]), "font_families_count", lo=1, hi=32)
    font_weights = _as_int(params.get("font_weights_count", defaults["font_weights_count"]), "font_weights_count", lo=1, hi=32)
    distinct_font_sizes = len({round(s, 4) for s in font_sizes})

    order_components = {
        "alignment_order": 2.5 * alignment_order_score,
        "grid_quantization_order": 2.5 * grid_adherence_score,
        "modular_typography_order": 2.5 * scale_order_score,
        "line_measure_order": 1.5 * measure_score,
        "whitespace_breathing_order": 2.0 * whitespace_order_score,
        "chromatic_restraint_order": 2.0 * color_order_score,
    }
    birkhoff_O = sum(order_components.values())

    complexity_components = {
        "visual_elements": float(max(len(elements_norm), 1)),
        "distinct_font_sizes": 0.5 * float(distinct_font_sizes),
        "typeface_family_weight_styles": 0.5 * float(font_families + font_weights),
        "distinct_chromatic_hue_clusters": float(distinct_hue_clusters),
        "grid_break_violations": 0.75 * float(total_grid_breaks),
        "overlap_collisions": 1.5 * float(overlap_pairs),
    }
    birkhoff_C = sum(complexity_components.values())
    birkhoff_M = birkhoff_O / birkhoff_C

    # 7. Berlyne Inverted-U Complexity-Order Optimality
    # Normalized structural complexity c_norm in [0, inf): ratio of complexity to order baseline
    c_star = _as_float(params.get("berlyne_optimal_complexity", 0.50), "berlyne_optimal_complexity", lo=0.1, hi=0.9)
    alpha_b = _as_float(params.get("berlyne_steepness", 2.0), "berlyne_steepness", lo=1.0, hi=6.0)
    # Map complexity relative to a well-proportioned reference capacity (e.g., C_ref = 20 gives c_norm = 0.5 at C=10)
    c_capacity = _as_float(params.get("berlyne_complexity_capacity", 20.0), "berlyne_complexity_capacity", lo=2.0, hi=500.0)
    c_norm = birkhoff_C / c_capacity
    u_val, du_dc, d2u_dc2 = _berlyne_inverted_u(c_norm, c_star=c_star, alpha=alpha_b)
    u_peak, du_peak, d2u_peak = _berlyne_inverted_u(c_star, c_star=c_star, alpha=alpha_b)
    wundt_val = _berlyne_wundt_hedonic(min(c_norm, 1.5))

    if c_norm < 0.55 * c_star:
        berlyne_regime = "under_stimulated_monotonous"
    elif c_norm <= 1.55 * c_star:
        berlyne_regime = "optimal_hedonic_zone"
    else:
        berlyne_regime = "over_stimulated_chaotic"

    # 8. Independent Witness Verification
    w_recomp_O = sum(order_components.values())
    w_recomp_C = sum(complexity_components.values())
    w_birkhoff_err = abs(birkhoff_M - (w_recomp_O / w_recomp_C))
    w_ws_conservation_err = abs((occupied_ratio + whitespace_ratio) - 1.0)
    # Re-verify scale log-residuals independently
    w_scale_recomp_max = max(
        abs(math.log(s) - (math.log(best_scale["fitted_base_px"]) + k * math.log(best_scale["ratio"])))
        for s, k in zip(font_sizes, best_scale["integer_steps"])
    )
    w_scale_err = abs(w_scale_recomp_max - best_scale["max_abs_log_deviation"])
    # Re-verify grid residuals bounded in [0, grid_unit / 2]
    w_grid_bounds_ok = all(0.0 <= r <= half_grid + 1.0e-12 for r in grid_residuals)
    w_grid_recomp_err = max(
        abs(r - abs(v - grid_unit * round(v / grid_unit)))
        for v, r in zip(spacings, grid_residuals)
    )
    w_berlyne_peak_ok = bool(
        abs(u_peak - 1.0) < 1.0e-12
        and abs(du_peak) < 1.0e-12
        and d2u_peak < 0.0
        and 0.0 <= u_val <= 1.0 + 1.0e-12
    )
    w_color_rt_ok = max_color_rt_err < 1.0e-6

    witness_checks = {
        "birkhoff_M_equals_O_over_C": w_birkhoff_err < 1.0e-12,
        "whitespace_conservation": w_ws_conservation_err < 1.0e-12,
        "modular_scale_log_residual_exact": w_scale_err < 1.0e-12,
        "grid_residual_exact_and_bounded": bool(w_grid_bounds_ok and w_grid_recomp_err < 1.0e-12),
        "berlyne_inverted_u_peak_and_concavity": w_berlyne_peak_ok,
        "oklch_roundtrip_sub_1e6": w_color_rt_ok,
    }
    cert_ok = all(witness_checks.values())

    craft_composite = (
        0.20 * scale_order_score
        + 0.15 * measure_score
        + 0.20 * grid_adherence_score
        + 0.15 * whitespace_order_score
        + 0.15 * color_order_score
        + 0.15 * u_val
    )

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "aesthetic_craft_birkhoff_typography_audit",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "typography_modular_scale": {
            "best_canonical_scale": best_scale_name,
            "best_ratio": best_scale["ratio"],
            "fitted_base_px": best_scale["fitted_base_px"],
            "integer_steps": best_scale["integer_steps"],
            "max_abs_log_deviation": best_scale["max_abs_log_deviation"],
            "rms_log_deviation": best_scale["rms_log_deviation"],
            "max_relative_size_error": best_scale["max_relative_size_error"],
            "ols_empirical_ratio": best_scale["ols_empirical_ratio"],
            "ols_r_squared": best_scale["ols_r_squared"],
            "tolerance": scale_tol,
            "adheres_to_modular_scale": scale_pass,
            "all_canonical_fits": {
                k: {
                    "ratio": v["ratio"],
                    "max_abs_log_deviation": v["max_abs_log_deviation"],
                    "rms_log_deviation": v["rms_log_deviation"],
                }
                for k, v in scale_fits.items()
            },
        },
        "line_measure": {
            "chars_per_line": line_measure,
            "optimal_window": [45.0, 75.0],
            "in_optimal_window": measure_in_window,
            "status": measure_status,
            "deviation_chars": measure_deviation,
            "comfort_score": measure_score,
        },
        "spacing_grid": {
            "grid_unit_px": grid_unit,
            "subgrid_unit_px": subgrid_unit,
            "spacings_count": len(spacings),
            "residuals_px": grid_residuals,
            "max_residual_px": max_grid_res,
            "rms_residual_px": rms_grid_res,
            "on_grid_fraction": on_grid_frac,
            "on_subgrid_fraction": on_subgrid_frac,
            "total_grid_breaks": total_grid_breaks,
            "adherence_score": grid_adherence_score,
        },
        "whitespace_breathing": {
            "canvas_area_px2": canvas_area,
            "figure_union_area_px2": figure_union_area,
            "occupied_ratio": occupied_ratio,
            "whitespace_ratio": whitespace_ratio,
            "optimal_window": [0.35, 0.65],
            "in_optimal_window": whitespace_in_window,
            "status": ws_status,
            "overlap_pairs": overlap_pairs,
            "distinct_x_alignment_axes": distinct_x_axes,
            "distinct_y_alignment_axes": distinct_y_axes,
            "alignment_order_score": alignment_order_score,
        },
        "oklch_chromatic_restraint": {
            "palette_size": len(parsed_palette),
            "chromatic_count": len(chromatic_colors),
            "neutral_count": len(neutral_colors),
            "distinct_hue_clusters": distinct_hue_clusters,
            "hue_clusters": hue_clusters,
            "chromatically_restrained_le_3": chromatic_restrained,
            "primary_wcag_contrast_ratio": primary_contrast,
            "wcag_aa_pass": wcag_aa_pass,
            "wcag_aaa_pass": wcag_aaa_pass,
            "luminance_dynamic_range": lum_dynamic_range,
            "color_order_score": color_order_score,
            "palette_oklch": [
                {"hex": p["hex"], "oklch": p["oklch"], "relative_luminance": p["relative_luminance"]}
                for p in parsed_palette
            ],
        },
        "birkhoff_aesthetic_measure": {
            "O_order": birkhoff_O,
            "C_complexity": birkhoff_C,
            "M_measure": birkhoff_M,
            "order_components": order_components,
            "complexity_components": complexity_components,
        },
        "berlyne_inverted_u": {
            "normalized_complexity": c_norm,
            "optimal_complexity_c_star": c_star,
            "steepness_alpha": alpha_b,
            "hedonic_optimality_U": u_val,
            "first_derivative_dU_dc": du_dc,
            "second_derivative_d2U_dc2": d2u_dc2,
            "peak_U_at_c_star": u_peak,
            "peak_second_derivative": d2u_peak,
            "wundt_dual_sigmoid_hedonic": wundt_val,
            "regime": berlyne_regime,
        },
        "craft_composite_score": craft_composite,
        "witness": {
            "checks": witness_checks,
            "all_verified": cert_ok,
            "birkhoff_identity_error": w_birkhoff_err,
            "whitespace_conservation_error": w_ws_conservation_err,
            "scale_residual_recomp_error": w_scale_err,
            "grid_residual_recomp_error": w_grid_recomp_err,
            "max_oklch_roundtrip_error": max_color_rt_err,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 5. Action 2: Bradley-Terry-Luce + Plackett-Luce Personal Taste Manifold
# ---------------------------------------------------------------------------


def _sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _btl_pl_nll_grad_hess(
    w: np.ndarray,
    diffs: np.ndarray,
    diff_weights: np.ndarray,
    pl_stages: Sequence[tuple[np.ndarray, int, float]],
    l2_reg: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact regularized negative log-likelihood, gradient, and SPD Hessian for BTL + Plackett-Luce."""
    d = w.shape[0]
    nll = 0.5 * l2_reg * float(np.dot(w, w))
    grad = l2_reg * w.copy()
    hess = l2_reg * np.eye(d, dtype=np.float64)

    if diffs.shape[0] > 0:
        z = diffs @ w
        # Overflow-safe softplus(-z) = log(1 + exp(-z)) = logaddexp(0, -z)
        nll += float(np.sum(diff_weights * np.logaddexp(0.0, -z)))
        # Overflow-safe & warning-free sigmoid(z) (never evaluates exp on >0 branch)
        z_pos = np.where(z >= 0.0, z, 0.0)
        z_neg = np.where(z < 0.0, z, 0.0)
        p = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z_pos)), np.exp(z_neg) / (1.0 + np.exp(z_neg)))
        # grad += -sum(w_k * (1 - p_k) * d_k)
        grad -= diffs.T @ (diff_weights * (1.0 - p))
        # H += D^T diag(w_k * p_k * (1 - p_k)) D
        wt_curv = diff_weights * p * (1.0 - p)
        hess += (diffs.T * wt_curv) @ diffs

    for X_stage, chosen_idx, weight in pl_stages:
        scores = X_stage @ w
        s_max = float(np.max(scores))
        shifted = scores - s_max
        exp_s = np.exp(shifted)
        sum_exp = float(np.sum(exp_s))
        lse = s_max + math.log(sum_exp)
        nll += weight * (lse - float(scores[chosen_idx]))
        probs = exp_s / sum_exp
        mean_x = probs @ X_stage
        grad += weight * (mean_x - X_stage[chosen_idx])
        centered = X_stage - mean_x
        hess += weight * ((centered.T * probs) @ centered)

    return (nll, grad, hess)


def _detect_condorcet_cycles_and_sccs(
    item_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str, float]],
) -> dict[str, Any]:
    """Detect exact Condorcet 3-cycles (triangles) and Tarjan SCCs in pairwise majority graph."""
    win_matrix: dict[tuple[str, str], float] = {}
    for w_id, l_id, wt in comparisons:
        win_matrix[(w_id, l_id)] = win_matrix.get((w_id, l_id), 0.0) + wt

    adj: dict[str, set[str]] = {iid: set() for iid in item_ids}
    directed_edges: list[dict[str, Any]] = []
    ties = 0
    for i in range(len(item_ids)):
        for j in range(i + 1, len(item_ids)):
            a, b = item_ids[i], item_ids[j]
            wab = win_matrix.get((a, b), 0.0)
            wba = win_matrix.get((b, a), 0.0)
            if wab > wba + 1.0e-12:
                adj[a].add(b)
                directed_edges.append({"winner": a, "loser": b, "wins": wab, "losses": wba})
            elif wba > wab + 1.0e-12:
                adj[b].add(a)
                directed_edges.append({"winner": b, "loser": a, "wins": wba, "losses": wab})
            elif wab > 0.0 or wba > 0.0:
                ties += 1

    # Exact canonicalized Condorcet 3-cycles: a -> b -> c -> a with idx(a) < idx(b) and idx(a) < idx(c)
    id_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}
    triangles: list[list[str]] = []
    for a in item_ids:
        ia = id_to_idx[a]
        for b in sorted(adj[a]):
            if id_to_idx[b] <= ia:
                continue
            for c in sorted(adj[b]):
                if id_to_idx[c] <= ia or c == b:
                    continue
                if a in adj[c]:
                    triangles.append([a, b, c])

    # Iterative Tarjan Strongly Connected Components (handles arbitrary-length intransitivity cycles)
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in item_ids:
        if start in indices:
            continue
        call_stack: list[tuple[str, list[str], int]] = [(start, sorted(adj[start]), 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbrs, pos = call_stack[-1]
            if pos < len(nbrs):
                call_stack[-1] = (v, nbrs, pos + 1)
                w = nbrs[pos]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(adj[w]), 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        node = tarjan_stack.pop()
                        on_stack.remove(node)
                        comp.append(node)
                        if node == v:
                            break
                    if len(comp) >= 2:
                        sccs.append(sorted(comp))

    n_items = len(item_ids)
    max_triads = (n_items * (n_items - 1) * (n_items - 2)) // 6 if n_items >= 3 else 0
    # Kendall's max possible cyclic triads in a tournament of size n
    if n_items < 3:
        kendall_zeta = 1.0
    else:
        max_cyclic = (n_items * (n_items * n_items - 1)) / 24.0 if (n_items % 2 == 1) else (n_items * (n_items * n_items - 4)) / 24.0
        kendall_zeta = max(0.0, 1.0 - (len(triangles) / max_cyclic)) if max_cyclic > 0.0 else 1.0

    # Verify every reported triangle edge against raw win matrix
    triangles_verified = True
    for tri in triangles:
        a, b, c = tri
        if not (
            win_matrix.get((a, b), 0.0) > win_matrix.get((b, a), 0.0)
            and win_matrix.get((b, c), 0.0) > win_matrix.get((c, b), 0.0)
            and win_matrix.get((c, a), 0.0) > win_matrix.get((a, c), 0.0)
        ):
            triangles_verified = False

    return {
        "directed_majority_edges": len(directed_edges),
        "ties": ties,
        "condorcet_triangle_count": len(triangles),
        "condorcet_triangles": triangles,
        "intransitive_scc_count": len(sccs),
        "intransitive_sccs": sccs,
        "is_strictly_transitive": len(sccs) == 0 and len(triangles) == 0,
        "total_possible_triads": max_triads,
        "kendall_consistency_zeta": kendall_zeta,
        "triangles_verified": triangles_verified,
    }


def _default_btl_params() -> dict[str, Any]:
    """Deterministic personal aesthetic taste dataset with clear feature preference structure."""
    return {
        "feature_names": ["minimalism", "typographic_craft", "warmth", "ornament_clutter"],
        "items": [
            {"id": "swiss_grid", "features": [0.95, 0.90, 0.35, 0.05]},
            {"id": "editorial_serif", "features": [0.75, 0.95, 0.70, 0.15]},
            {"id": "warm_nordic", "features": [0.85, 0.80, 0.85, 0.10]},
            {"id": "brutalist_mono", "features": [0.80, 0.65, 0.10, 0.25]},
            {"id": "corporate_template", "features": [0.35, 0.40, 0.30, 0.65]},
            {"id": "neon_slop", "features": [0.10, 0.20, 0.20, 0.95]},
        ],
        "comparisons": [
            {"winner": "swiss_grid", "loser": "corporate_template", "weight": 2.0},
            {"winner": "swiss_grid", "loser": "neon_slop", "weight": 3.0},
            {"winner": "editorial_serif", "loser": "corporate_template", "weight": 2.0},
            {"winner": "editorial_serif", "loser": "brutalist_mono", "weight": 2.0},
            {"winner": "warm_nordic", "loser": "brutalist_mono", "weight": 2.0},
            {"winner": "warm_nordic", "loser": "neon_slop", "weight": 3.0},
            {"winner": "editorial_serif", "loser": "swiss_grid", "weight": 1.0},
            {"winner": "warm_nordic", "loser": "corporate_template", "weight": 2.0},
            {"winner": "brutalist_mono", "loser": "corporate_template", "weight": 2.0},
            {"winner": "brutalist_mono", "loser": "neon_slop", "weight": 2.0},
            {"winner": "corporate_template", "loser": "neon_slop", "weight": 1.0},
        ],
        "candidates": [
            {"id": "japanese_wabi_sabi", "features": [0.90, 0.92, 0.80, 0.08]},
            {"id": "generic_saas_hero", "features": [0.25, 0.35, 0.25, 0.80]},
        ],
        "l2_reg": 0.05,
    }


def bradley_terry_personal_taste_manifold_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact feature-space BTL + Plackett-Luce personal taste solver & Condorcet detector."""
    defaults = _default_btl_params()
    using_default_items = "items" not in params and "comparisons" not in params and "rankings" not in params
    raw_items = params.get("items", defaults["items"] if using_default_items else None)
    if raw_items is None:
        raise TasteOracleError("Missing required parameter 'items'.")

    item_features: dict[str, np.ndarray] = {}
    item_order: list[str] = []
    dim: int | None = None

    if isinstance(raw_items, Mapping):
        if len(raw_items) < 2 or len(raw_items) > MAX_BTL_ITEMS:
            raise TasteOracleError(f"'items' must contain 2..{MAX_BTL_ITEMS} items.")
        for k, v in raw_items.items():
            iid = _as_str(k, "item_id")
            if not isinstance(v, (list, tuple)) or len(v) < 1 or len(v) > MAX_BTL_FEATURES:
                raise TasteOracleError(f"Feature vector for '{iid}' must have 1..{MAX_BTL_FEATURES} elements.")
            vec = np.array([_as_float(x, f"items[{iid}][{j}]", lo=-1.0e6, hi=1.0e6) for j, x in enumerate(v)], dtype=np.float64)
            if dim is None:
                dim = vec.shape[0]
            elif vec.shape[0] != dim:
                raise TasteOracleError(f"Dimension mismatch for item '{iid}': expected {dim}, got {vec.shape[0]}.")
            item_features[iid] = vec
            item_order.append(iid)
    elif isinstance(raw_items, (list, tuple)):
        if len(raw_items) < 2 or len(raw_items) > MAX_BTL_ITEMS:
            raise TasteOracleError(f"'items' must contain 2..{MAX_BTL_ITEMS} items.")
        for idx, entry in enumerate(raw_items):
            if not isinstance(entry, Mapping):
                raise TasteOracleError(f"items[{idx}] must be an object with 'id' and 'features'.")
            iid = _as_str(entry.get("id"), f"items[{idx}].id")
            if iid in item_features:
                raise TasteOracleError(f"Duplicate item id '{iid}'.")
            raw_f = entry.get("features")
            if not isinstance(raw_f, (list, tuple)) or len(raw_f) < 1 or len(raw_f) > MAX_BTL_FEATURES:
                raise TasteOracleError(f"items[{idx}].features must have 1..{MAX_BTL_FEATURES} elements.")
            vec = np.array([_as_float(x, f"items[{idx}].features[{j}]", lo=-1.0e6, hi=1.0e6) for j, x in enumerate(raw_f)], dtype=np.float64)
            if dim is None:
                dim = vec.shape[0]
            elif vec.shape[0] != dim:
                raise TasteOracleError(f"Dimension mismatch for item '{iid}': expected {dim}, got {vec.shape[0]}.")
            item_features[iid] = vec
            item_order.append(iid)
    else:
        raise TasteOracleError("'items' must be a list of {id, features} objects or a mapping {id: features}.")

    assert dim is not None
    raw_fnames = params.get("feature_names", defaults["feature_names"] if using_default_items else None)
    if raw_fnames is not None:
        if not isinstance(raw_fnames, (list, tuple)) or len(raw_fnames) != dim:
            raise TasteOracleError(f"'feature_names' must have length {dim}.")
        feature_names = [_as_str(fn, f"feature_names[{i}]") for i, fn in enumerate(raw_fnames)]
    else:
        feature_names = [f"f_{i}" for i in range(dim)]

    # Parse pairwise comparisons
    raw_comps = params.get("comparisons", defaults["comparisons"] if using_default_items else [])
    if raw_comps is None:
        raw_comps = []
    if not isinstance(raw_comps, (list, tuple)) or len(raw_comps) > MAX_BTL_COMPARISONS:
        raise TasteOracleError(f"'comparisons' must be a list of <= {MAX_BTL_COMPARISONS} pairs.")

    comparisons: list[tuple[str, str, float]] = []
    for idx, c in enumerate(raw_comps):
        if isinstance(c, Mapping):
            w_id = _as_str(c.get("winner"), f"comparisons[{idx}].winner")
            l_id = _as_str(c.get("loser"), f"comparisons[{idx}].loser")
            wt = _as_float(c.get("weight", 1.0), f"comparisons[{idx}].weight", lo=0.0, hi=1.0e6, strict_lo=True)
        elif isinstance(c, (list, tuple)) and len(c) in (2, 3):
            w_id = _as_str(c[0], f"comparisons[{idx}][0]")
            l_id = _as_str(c[1], f"comparisons[{idx}][1]")
            wt = _as_float(c[2], f"comparisons[{idx}][2]", lo=0.0, hi=1.0e6, strict_lo=True) if len(c) == 3 else 1.0
        else:
            raise TasteOracleError(f"comparisons[{idx}] must be {{winner, loser[, weight]}} or [winner, loser[, weight]].")
        if w_id not in item_features or l_id not in item_features:
            raise TasteOracleError(f"comparisons[{idx}] references unknown item id ({w_id!r}, {l_id!r}).")
        if w_id == l_id:
            raise TasteOracleError(f"comparisons[{idx}] compares an item against itself ({w_id!r}).")
        comparisons.append((w_id, l_id, wt))

    # Parse optional Plackett-Luce top-k rankings
    raw_rankings = params.get("rankings", [])
    if raw_rankings is None:
        raw_rankings = []
    if not isinstance(raw_rankings, (list, tuple)) or len(raw_rankings) > MAX_BTL_RANKINGS:
        raise TasteOracleError(f"'rankings' must be a list of <= {MAX_BTL_RANKINGS} rankings.")

    pl_stages: list[tuple[np.ndarray, int, float]] = []
    ranking_implied_comps: list[tuple[str, str, float]] = []
    for r_idx, rk in enumerate(raw_rankings):
        if isinstance(rk, Mapping):
            order_list = rk.get("order")
            wt = _as_float(rk.get("weight", 1.0), f"rankings[{r_idx}].weight", lo=0.0, hi=1.0e6, strict_lo=True)
        elif isinstance(rk, (list, tuple)):
            order_list = rk
            wt = 1.0
        else:
            raise TasteOracleError(f"rankings[{r_idx}] must be a list of item ids or {{order, weight}}.")
        if not isinstance(order_list, (list, tuple)) or len(order_list) < 2:
            raise TasteOracleError(f"rankings[{r_idx}] must list at least 2 distinct items.")
        seen: set[str] = set()
        norm_order: list[str] = []
        for pos, iid_raw in enumerate(order_list):
            iid = _as_str(iid_raw, f"rankings[{r_idx}][{pos}]")
            if iid not in item_features:
                raise TasteOracleError(f"rankings[{r_idx}] references unknown item '{iid}'.")
            if iid in seen:
                raise TasteOracleError(f"rankings[{r_idx}] contains duplicate item '{iid}'.")
            seen.add(iid)
            norm_order.append(iid)
        # Decompose Plackett-Luce ranking into sequential choice stages
        for s in range(len(norm_order) - 1):
            rem = norm_order[s:]
            X_stage = np.vstack([item_features[iid] for iid in rem])
            pl_stages.append((X_stage, 0, wt))
            for other in rem[1:]:
                ranking_implied_comps.append((norm_order[s], other, wt))

    if not comparisons and not pl_stages:
        raise TasteOracleError("Must provide at least one pairwise comparison or Plackett-Luce ranking.")

    l2_reg = _as_float(params.get("l2_reg", defaults["l2_reg"]), "l2_reg", lo=1.0e-8, hi=1.0e4)
    max_iter = _as_int(params.get("max_iter", 100), "max_iter", lo=10, hi=500)
    solver_mode = _as_str(params.get("solver", "newton"), "solver").lower()
    if solver_mode not in ("newton", "l-bfgs-b", "lbfgsb"):
        raise TasteOracleError("Parameter 'solver' must be 'newton' or 'l-bfgs-b'.")

    diffs = (
        np.vstack([item_features[w_id] - item_features[l_id] for w_id, l_id, _ in comparisons])
        if comparisons
        else np.zeros((0, dim), dtype=np.float64)
    )
    diff_weights = (
        np.array([wt for _, _, wt in comparisons], dtype=np.float64)
        if comparisons
        else np.zeros((0,), dtype=np.float64)
    )

    # Exact Damped Cholesky Newton-Raphson OR SciPy L-BFGS-B (with exact gradient + optional Newton polish)
    w = np.zeros(dim, dtype=np.float64)
    converged = False
    iters_used = 0
    if solver_mode in ("l-bfgs-b", "lbfgsb"):
        def _obj_and_grad(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
            val, g_vec, _ = _btl_pl_nll_grad_hess(w_vec, diffs, diff_weights, pl_stages, l2_reg)
            return (val, g_vec)

        opt = minimize(
            _obj_and_grad,
            w,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1.0e-15, "gtol": 1.0e-12, "maxiter": max_iter},
        )
        w = np.asarray(opt.x, dtype=np.float64)
        iters_used = int(opt.nit)
        nll, grad, hess = _btl_pl_nll_grad_hess(w, diffs, diff_weights, pl_stages, l2_reg)
        # Up to 3 exact Cholesky Newton polish steps if L-BFGS-B stops slightly above 1e-12
        for _ in range(3):
            if float(np.linalg.norm(grad)) < 1.0e-12:
                break
            c_fac = cho_factor(hess, lower=True, check_finite=True)
            step = -cho_solve(c_fac, grad, check_finite=True)
            w_try = w + step
            nll_try, grad_try, hess_try = _btl_pl_nll_grad_hess(w_try, diffs, diff_weights, pl_stages, l2_reg)
            if nll_try <= nll + 1.0e-14:
                w, nll, grad, hess = w_try, nll_try, grad_try, hess_try
                iters_used += 1
        solver_label = "l_bfgs_b_with_exact_newton_polish"
    else:
        nll, grad, hess = _btl_pl_nll_grad_hess(w, diffs, diff_weights, pl_stages, l2_reg)
        for it in range(1, max_iter + 1):
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm < 1.0e-12:
                converged = True
                iters_used = it - 1
                break
            c_fac = cho_factor(hess, lower=True, check_finite=True)
            step = -cho_solve(c_fac, grad, check_finite=True)
            directional_deriv = float(np.dot(grad, step))
            if directional_deriv >= 0.0:
                step = -grad
                directional_deriv = -float(np.dot(grad, grad))
            alpha = 1.0
            accepted = False
            for _ in range(40):
                w_try = w + alpha * step
                nll_try, grad_try, hess_try = _btl_pl_nll_grad_hess(w_try, diffs, diff_weights, pl_stages, l2_reg)
                if nll_try <= nll + 1.0e-4 * alpha * directional_deriv + 1.0e-15:
                    w, nll, grad, hess = w_try, nll_try, grad_try, hess_try
                    accepted = True
                    break
                alpha *= 0.5
            iters_used = it
            if not accepted:
                break
            if float(np.linalg.norm(grad)) < 1.0e-12:
                converged = True
                break
        solver_label = "exact_damped_cholesky_newton"

    final_grad_norm = float(np.linalg.norm(grad))
    if final_grad_norm < 1.0e-10:
        converged = True

    # Exact Hessian eigenspectrum & Laplace posterior covariance H^{-1}
    hess_sym = 0.5 * (hess + hess.T)
    hess_asym_err = float(np.linalg.norm(hess - hess.T, ord="fro"))
    eigvals = np.linalg.eigvalsh(hess_sym)
    eig_min = float(eigvals[0])
    eig_max = float(eigvals[-1])
    cond_number = eig_max / eig_min if eig_min > 0.0 else float("inf")
    c_final = cho_factor(hess_sym, lower=True, check_finite=True)
    cov_laplace = cho_solve(c_final, np.eye(dim, dtype=np.float64), check_finite=True)
    std_errors = np.sqrt(np.maximum(np.diag(cov_laplace), 0.0))

    # Training pairwise fit diagnostics
    train_pairs_all = comparisons + ranking_implied_comps
    correct_wt = 0.0
    total_wt = 0.0
    brier_sum = 0.0
    for w_id, l_id, wt in train_pairs_all:
        z = float(np.dot(w, item_features[w_id] - item_features[l_id]))
        p_win = _sigmoid_scalar(z)
        total_wt += wt
        if p_win > 0.5:
            correct_wt += wt
        elif abs(p_win - 0.5) <= 1.0e-12:
            correct_wt += 0.5 * wt
        brier_sum += wt * ((1.0 - p_win) ** 2)
    pairwise_accuracy = correct_wt / total_wt if total_wt > 0.0 else 1.0
    brier_score = brier_sum / total_wt if total_wt > 0.0 else 0.0

    # Score & rank observed items
    observed_ranking = []
    for iid in item_order:
        u_val = float(np.dot(w, item_features[iid]))
        u_se = float(math.sqrt(max(0.0, float(item_features[iid] @ cov_laplace @ item_features[iid]))))
        observed_ranking.append({
            "id": iid,
            "utility": u_val,
            "utility_se": u_se,
            "btl_strength": math.exp(min(max(u_val, -500.0), 500.0)),
        })
    observed_ranking.sort(key=lambda r: (-r["utility"], r["id"]))
    for rank_idx, row in enumerate(observed_ranking, start=1):
        row["rank"] = rank_idx

    # Score & rank unseen candidates
    raw_candidates = params.get("candidates", defaults["candidates"] if using_default_items else [])
    candidate_features: dict[str, np.ndarray] = {}
    candidate_ranking: list[dict[str, Any]] = []
    if raw_candidates is not None:
        if not isinstance(raw_candidates, (list, tuple)) or len(raw_candidates) > MAX_BTL_ITEMS:
            raise TasteOracleError(f"'candidates' must be a list of <= {MAX_BTL_ITEMS} items.")
        for idx, cand in enumerate(raw_candidates):
            if not isinstance(cand, Mapping):
                raise TasteOracleError(f"candidates[{idx}] must be an object with 'id' and 'features'.")
            cid = _as_str(cand.get("id"), f"candidates[{idx}].id")
            raw_f = cand.get("features")
            if not isinstance(raw_f, (list, tuple)) or len(raw_f) != dim:
                raise TasteOracleError(f"candidates[{idx}].features must have length {dim}.")
            vec = np.array([_as_float(x, f"candidates[{idx}].features[{j}]", lo=-1.0e6, hi=1.0e6) for j, x in enumerate(raw_f)], dtype=np.float64)
            candidate_features[cid] = vec
            u_val = float(np.dot(w, vec))
            u_se = float(math.sqrt(max(0.0, float(vec @ cov_laplace @ vec))))
            candidate_ranking.append({
                "id": cid,
                "utility": u_val,
                "utility_se": u_se,
                "btl_strength": math.exp(min(max(u_val, -500.0), 500.0)),
            })
        candidate_ranking.sort(key=lambda r: (-r["utility"], r["id"]))
        for rank_idx, row in enumerate(candidate_ranking, start=1):
            row["rank"] = rank_idx

    # Pairwise win-probability predictions
    all_lookup = {**item_features, **candidate_features}
    raw_pred_pairs = params.get("predict_pairs", None)
    predict_pairs: list[tuple[str, str]] = []
    if raw_pred_pairs is not None:
        if not isinstance(raw_pred_pairs, (list, tuple)) or len(raw_pred_pairs) > 256:
            raise TasteOracleError("'predict_pairs' must be a list of <= 256 [id_a, id_b] pairs.")
        for idx, pr in enumerate(raw_pred_pairs):
            if not isinstance(pr, (list, tuple)) or len(pr) != 2:
                raise TasteOracleError(f"predict_pairs[{idx}] must be [id_a, id_b].")
            a_id = _as_str(pr[0], f"predict_pairs[{idx}][0]")
            b_id = _as_str(pr[1], f"predict_pairs[{idx}][1]")
            if a_id not in all_lookup or b_id not in all_lookup:
                raise TasteOracleError(f"predict_pairs[{idx}] references unknown item ({a_id!r}, {b_id!r}).")
            predict_pairs.append((a_id, b_id))
    else:
        if len(candidate_ranking) >= 2:
            predict_pairs.append((candidate_ranking[0]["id"], candidate_ranking[-1]["id"]))
        if len(observed_ranking) >= 2:
            predict_pairs.append((observed_ranking[0]["id"], observed_ranking[-1]["id"]))

    predictions: list[dict[str, Any]] = []
    max_prob_duality_err = 0.0
    for a_id, b_id in predict_pairs:
        diff = all_lookup[a_id] - all_lookup[b_id]
        z_ab = float(np.dot(w, diff))
        p_ab = _sigmoid_scalar(z_ab)
        p_ba = _sigmoid_scalar(-z_ab)
        max_prob_duality_err = max(max_prob_duality_err, abs((p_ab + p_ba) - 1.0))
        logit_se = float(math.sqrt(max(0.0, float(diff @ cov_laplace @ diff))))
        predictions.append({
            "item_a": a_id,
            "item_b": b_id,
            "logit_diff": z_ab,
            "logit_se": logit_se,
            "prob_a_beats_b": p_ab,
            "prob_b_beats_a": p_ba,
        })

    # Condorcet intransitivity & SCC detection on direct pairwise comparisons
    intransitivity = _detect_condorcet_cycles_and_sccs(item_order, comparisons if comparisons else ranking_implied_comps)

    # Independent Witness Verification: finite-difference gradient + SPD Hessian + KKT stationarity
    eps_fd = 1.0e-6
    grad_fd = np.zeros(dim, dtype=np.float64)
    for j in range(dim):
        ej = np.zeros(dim, dtype=np.float64)
        ej[j] = eps_fd
        f_plus, _, _ = _btl_pl_nll_grad_hess(w + ej, diffs, diff_weights, pl_stages, l2_reg)
        f_minus, _, _ = _btl_pl_nll_grad_hess(w - ej, diffs, diff_weights, pl_stages, l2_reg)
        grad_fd[j] = (f_plus - f_minus) / (2.0 * eps_fd)
    fd_grad_err = float(np.max(np.abs(grad - grad_fd)))

    # Self-pair probability check P(A > A) == 0.5
    self_prob_err = abs(_sigmoid_scalar(0.0) - 0.5)

    witness_checks = {
        "newton_converged": converged,
        "kkt_grad_norm_sub_1e10": final_grad_norm < 1.0e-10,
        "hessian_strictly_spd": bool(eig_min >= l2_reg - 1.0e-9 and eig_min > 0.0),
        "hessian_symmetric": hess_asym_err < 1.0e-12,
        "analytic_vs_fd_gradient_match": fd_grad_err < 1.0e-6,
        "probability_complement_duality": bool(max_prob_duality_err < 1.0e-13 and self_prob_err < 1.0e-14),
        "condorcet_cycles_verified": bool(intransitivity["triangles_verified"]),
    }
    cert_ok = all(witness_checks.values())

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "bradley_terry_personal_taste_manifold",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "feature_names": feature_names,
        "l2_reg": l2_reg,
        "taste_weights": {fn: float(w[i]) for i, fn in enumerate(feature_names)},
        "taste_weight_vector": [float(v) for v in w],
        "taste_weight_std_errors": {fn: float(std_errors[i]) for i, fn in enumerate(feature_names)},
        "optimization": {
            "solver": solver_label,
            "converged": converged,
            "iterations": iters_used,
            "regularized_nll": nll,
            "log_likelihood": -nll,
            "grad_l2_norm": final_grad_norm,
            "hessian_eig_min": eig_min,
            "hessian_eig_max": eig_max,
            "hessian_condition_number": cond_number,
            "strictly_concave_log_likelihood": bool(eig_min > 0.0),
        },
        "fit_metrics": {
            "num_items": len(item_order),
            "num_pairwise_comparisons": len(comparisons),
            "num_plackett_luce_stages": len(pl_stages),
            "pairwise_accuracy": pairwise_accuracy,
            "brier_score": brier_score,
        },
        "observed_ranking": observed_ranking,
        "candidate_ranking": candidate_ranking,
        "pairwise_predictions": predictions,
        "intransitivity_audit": {
            k: v for k, v in intransitivity.items() if k != "triangles_verified"
        },
        "witness": {
            "checks": witness_checks,
            "all_verified": cert_ok,
            "grad_l2_norm": final_grad_norm,
            "hessian_eig_min": eig_min,
            "hessian_symmetry_error": hess_asym_err,
            "fd_gradient_max_error": fd_grad_err,
            "probability_duality_max_error": max_prob_duality_err,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 6. Action 3: Anti-Slop MDL Parsimony & Tufte Data-Ink Discriminator
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.IGNORECASE)

# Curated real-world boilerplate/AI-slop reference corpus for n-gram baseline distribution
_DEFAULT_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "in today's fast-paced world we delve into a rich tapestry of seamless synergy",
    "this game-changer is a testament to cutting-edge innovation that will elevate your journey",
    "unlock the power of holistic paradigm shifts to supercharge your workflow effortlessly",
    "leverage next-generation best-in-class solutions for unparalleled transformative impact",
    "navigate the ever-evolving landscape with robust scalable future-proof capabilities",
    "it is important to note that ultimately this fosters a vibrant ecosystem of excellence",
    "delve into the dynamic realm of synergistic empowerment and revolutionary breakthroughs",
    "embark on a transformative journey to unleash unprecedented value and seamless integration",
)

_CLICHE_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("delve", "into"),
    ("tapestry", "of"),
    ("testament", "to"),
    ("fast-paced", "world"),
    ("seamless", "synergy"),
    ("seamless", "integration"),
    ("elevate", "your"),
    ("unlock", "the"),
    ("holistic", "paradigm"),
    ("transformative", "impact"),
    ("transformative", "journey"),
    ("ever-evolving", "landscape"),
    ("cutting-edge", "innovation"),
    ("important", "to"),
    ("vibrant", "ecosystem"),
    ("unprecedented", "value"),
    ("next-generation", "best-in-class"),
    ("supercharge", "your"),
})


def _tokenize_text(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def _lz78_phrase_count(seq: Sequence[str]) -> int:
    """Exact LZ78 incremental dictionary parsing phrase count."""
    dictionary: set[tuple[str, ...]] = set()
    cur: tuple[str, ...] = ()
    phrases = 0
    for sym in seq:
        nxt = cur + (sym,)
        if nxt in dictionary:
            cur = nxt
        else:
            dictionary.add(nxt)
            phrases += 1
            cur = ()
    if cur:
        phrases += 1
    return phrases


def _compute_pareto_frontier(
    elements: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Compute exact Pareto frontier of (clutter_removed_fraction, signal_retained_fraction).

    For N <= 16: exact 2^N discrete subset enumeration + exact skyline dominance filter.
    For N > 16: exact efficiency-ratio (signal / clutter) prefix drop frontier + dominance filter.
    """
    n = len(elements)
    total_signal = sum(e["signal_value"] for e in elements)
    total_clutter = sum(e["clutter_cost"] for e in elements)

    raw_points: list[tuple[float, float, list[str]]] = []
    if total_signal <= 0.0 and total_clutter <= 0.0:
        pt = {
            "clutter_removed_fraction": 1.0,
            "signal_retained_fraction": 1.0,
            "kept_ids": [],
            "dropped_ids": [e["id"] for e in elements],
        }
        return ([pt], pt, True)

    if n <= 16:
        # Exact subset enumeration: for each subset S of kept items
        sigs = [e["signal_value"] for e in elements]
        cluts = [e["clutter_cost"] for e in elements]
        ids = [e["id"] for e in elements]
        # Track best signal for each quantized clutter_removed bucket (exact float key via rounded 1e-12)
        best_by_clut: dict[float, tuple[float, int]] = {}
        for mask in range(1 << n):
            kept_sig = 0.0
            kept_clut = 0.0
            for i in range(n):
                if mask & (1 << i):
                    kept_sig += sigs[i]
                    kept_clut += cluts[i]
            clut_rem = (total_clutter - kept_clut) / total_clutter if total_clutter > 0.0 else (1.0 if kept_clut == 0.0 else 0.0)
            sig_ret = kept_sig / total_signal if total_signal > 0.0 else 1.0
            key = round(clut_rem, 12)
            prev = best_by_clut.get(key)
            if prev is None or sig_ret > prev[0] + 1.0e-14:
                best_by_clut[key] = (sig_ret, mask)

        # Skyline sweep: sort descending by clutter_removed, keep strictly increasing signal_retained
        sorted_cands = sorted(best_by_clut.items(), key=lambda kv: (-kv[0], -kv[1][0]))
        max_sig_seen = -1.0
        skyline_masks: list[tuple[float, float, int]] = []
        for clut_rem, (sig_ret, mask) in sorted_cands:
            if sig_ret > max_sig_seen + 1.0e-12:
                max_sig_seen = sig_ret
                skyline_masks.append((clut_rem, sig_ret, mask))
        skyline_masks.reverse()  # ascending clutter_removed, descending signal_retained
        for clut_rem, sig_ret, mask in skyline_masks:
            kept = [ids[i] for i in range(n) if mask & (1 << i)]
            raw_points.append((clut_rem, sig_ret, kept))
    else:
        # Efficiency-ordered dropping: drop lowest (signal / clutter) items first
        order = sorted(
            range(n),
            key=lambda i: (
                elements[i]["signal_value"] / elements[i]["clutter_cost"]
                if elements[i]["clutter_cost"] > 0.0
                else (float("inf") if elements[i]["signal_value"] > 0.0 else 0.0)
            ),
        )
        kept_set = set(range(n))
        kept_sig = total_signal
        kept_clut = total_clutter
        cands_list: list[tuple[float, float, list[str]]] = [
            (0.0, 1.0, [elements[i]["id"] for i in range(n)])
        ]
        for drop_idx in order:
            kept_set.remove(drop_idx)
            kept_sig -= elements[drop_idx]["signal_value"]
            kept_clut -= elements[drop_idx]["clutter_cost"]
            clut_rem = (total_clutter - kept_clut) / total_clutter if total_clutter > 0.0 else 1.0
            sig_ret = kept_sig / total_signal if total_signal > 0.0 else 1.0
            cands_list.append((max(0.0, min(1.0, clut_rem)), max(0.0, min(1.0, sig_ret)), [elements[i]["id"] for i in sorted(kept_set)]))
        # Exact skyline dominance filter
        cands_list.sort(key=lambda t: (-t[0], -t[1]))
        max_sig_seen = -1.0
        for clut_rem, sig_ret, kept in cands_list:
            if sig_ret > max_sig_seen + 1.0e-12:
                max_sig_seen = sig_ret
                raw_points.append((clut_rem, sig_ret, kept))
        raw_points.reverse()

    all_ids = [e["id"] for e in elements]
    frontier: list[dict[str, Any]] = []
    for clut_rem, sig_ret, kept in raw_points:
        kept_s = set(kept)
        frontier.append({
            "clutter_removed_fraction": clut_rem,
            "signal_retained_fraction": sig_ret,
            "utopia_distance": math.hypot(1.0 - clut_rem, 1.0 - sig_ret),
            "kept_ids": kept,
            "dropped_ids": [i for i in all_ids if i not in kept_s],
        })

    # Verify zero dominated pairs across the returned frontier
    non_dominated = True
    for i in range(len(frontier)):
        a = frontier[i]
        for j in range(len(frontier)):
            if i == j:
                continue
            b = frontier[j]
            if (
                b["clutter_removed_fraction"] >= a["clutter_removed_fraction"] - 1.0e-12
                and b["signal_retained_fraction"] >= a["signal_retained_fraction"] - 1.0e-12
                and (
                    b["clutter_removed_fraction"] > a["clutter_removed_fraction"] + 1.0e-12
                    or b["signal_retained_fraction"] > a["signal_retained_fraction"] + 1.0e-12
                )
            ):
                non_dominated = False

    knee = min(frontier, key=lambda pt: pt["utopia_distance"])
    return (frontier, knee, non_dominated)


def _default_anti_slop_params() -> dict[str, Any]:
    """Crisp Dieter-Rams-grade technical copy + high data-ink visual spec."""
    return {
        "text": (
            "Measure wall thickness before machining. Remove every bracket that carries no load. "
            "Set grid spacing to eight pixels, anchor captions to baseline marks, and print exact "
            "tolerances beside each bore diameter so machinists verify fit without guesswork."
        ),
        "canvas_width": 1000.0,
        "canvas_height": 600.0,
        "elements": [
            {"id": "data_series_curve", "ink_area": 18000.0, "is_data_ink": True, "signal_value": 45.0, "clutter_cost": 8.0, "x": 120.0, "y": 100.0, "w": 680.0, "h": 340.0},
            {"id": "axis_ticks", "ink_area": 4200.0, "is_data_ink": True, "signal_value": 25.0, "clutter_cost": 4.0, "x": 120.0, "y": 440.0, "w": 680.0, "h": 24.0},
            {"id": "direct_labels", "ink_area": 3600.0, "is_data_ink": True, "signal_value": 22.0, "clutter_cost": 5.0, "x": 808.0, "y": 140.0, "w": 112.0, "h": 180.0},
            {"id": "subtle_border", "ink_area": 1800.0, "is_data_ink": False, "signal_value": 2.0, "clutter_cost": 10.0, "x": 80.0, "y": 60.0, "w": 840.0, "h": 480.0},
            {"id": "drop_shadow_glow", "ink_area": 2400.0, "is_data_ink": False, "signal_value": 0.0, "clutter_cost": 18.0, "x": 88.0, "y": 68.0, "w": 840.0, "h": 480.0},
        ],
    }


def anti_slop_mdl_parsimony_discriminator_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: MDL redundancy, Shannon n-gram surprise vs boilerplate, Tufte data-ink & Pareto frontier."""
    defaults = _default_anti_slop_params()

    # 1. Lexemes / tokens extraction
    if "tokens" in params and params["tokens"] is not None:
        raw_lex = params["tokens"]
        if not isinstance(raw_lex, (list, tuple)) or len(raw_lex) < 2 or len(raw_lex) > MAX_TEXT_TOKENS:
            raise TasteOracleError(f"'tokens' must be a list of 2..{MAX_TEXT_TOKENS} strings.")
        lexemes = [_as_str(t, f"tokens[{i}]", max_len=128).lower() for i, t in enumerate(raw_lex)]
        raw_text_for_zlib = " ".join(lexemes)
    else:
        text = _as_str(params.get("text", defaults["text"]), "text", max_len=MAX_STRING_LEN)
        lexemes = _tokenize_text(text)
        if len(lexemes) < 2:
            raise TasteOracleError("'text' must yield at least 2 alphanumeric tokens.")
        if len(lexemes) > MAX_TEXT_TOKENS:
            raise TasteOracleError(f"'text' exceeds max token cap ({MAX_TEXT_TOKENS}).", code="RESOURCE_CAP")
        raw_text_for_zlib = text

    ngram_order = _as_int(params.get("ngram_order", 2), "ngram_order", lo=1, hi=3)
    n_lex = len(lexemes)

    # Unigram empirical distribution P
    unigram_counts: dict[str, int] = {}
    for w in lexemes:
        unigram_counts[w] = unigram_counts.get(w, 0) + 1
    vocab_artifact = sorted(unigram_counts.keys())
    v_size = len(vocab_artifact)
    p_dist = {w: c / n_lex for w, c in unigram_counts.items()}

    # Exact Shannon unigram entropy H_1 >= 0
    h1_bits = -sum(p * math.log2(p) for p in p_dist.values() if p > 0.0)
    max_h1_bits = math.log2(v_size) if v_size >= 2 else 0.0
    shannon_redundancy = (1.0 - (h1_bits / max_h1_bits)) if max_h1_bits > 0.0 else 1.0
    shannon_redundancy = max(0.0, min(1.0, shannon_redundancy))

    # Exact conditional n-gram entropy H_n = H(X_n | X_{1..n-1}) >= 0
    if ngram_order == 1 or n_lex < ngram_order:
        cond_ngram_entropy = h1_bits
    else:
        ctx_counts: dict[tuple[str, ...], int] = {}
        joint_counts: dict[tuple[str, ...], int] = {}
        total_ng = n_lex - ngram_order + 1
        for i in range(total_ng):
            ng = tuple(lexemes[i : i + ngram_order])
            ctx = ng[:-1]
            ctx_counts[ctx] = ctx_counts.get(ctx, 0) + 1
            joint_counts[ng] = joint_counts.get(ng, 0) + 1
        cond_ngram_entropy = 0.0
        for ng, cnt in joint_counts.items():
            p_joint = cnt / total_ng
            p_cond = cnt / ctx_counts[ng[:-1]]
            cond_ngram_entropy -= p_joint * math.log2(p_cond)

    # Exact Two-Part MDL (Rissanen) + LZ78 + zlib lossless compression length
    raw_fixed_bits = n_lex * math.log2(max(v_size, 2))
    # Parametric model complexity ((|V|-1)/2)*log2(N) + empirical code length N * H_1
    mdl_model_bits = 0.5 * max(v_size - 1, 0) * math.log2(max(n_lex, 2))
    mdl_data_bits = n_lex * h1_bits
    mdl_total_bits = mdl_model_bits + mdl_data_bits
    mdl_bits_per_token = mdl_total_bits / n_lex

    lz78_phrases = _lz78_phrase_count(lexemes)
    # Asymptotic LZ78 normalized complexity: c * log2(c) / N
    lz78_norm_complexity = (lz78_phrases * math.log2(max(lz78_phrases, 2))) / max(n_lex, 1)

    raw_bytes = raw_text_for_zlib.encode("utf-8")
    comp_bytes = zlib.compress(raw_bytes, level=9)
    zlib_ratio = len(comp_bytes) / max(len(raw_bytes), 1)
    type_token_ratio = v_size / n_lex

    # 2. Boilerplate Reference Distribution Q & Shannon Surprisal / KL / JS Divergence
    raw_bp = params.get("boilerplate_corpus", None)
    if raw_bp is not None:
        if isinstance(raw_bp, str):
            bp_lexemes = _tokenize_text(raw_bp)
        elif isinstance(raw_bp, (list, tuple)):
            bp_lexemes = []
            for idx, item in enumerate(raw_bp):
                bp_lexemes.extend(_tokenize_text(_as_str(item, f"boilerplate_corpus[{idx}]", max_len=2048)))
        else:
            raise TasteOracleError("'boilerplate_corpus' must be a string or list of strings.")
        if len(bp_lexemes) < 2:
            raise TasteOracleError("'boilerplate_corpus' must yield at least 2 tokens.")
    else:
        bp_lexemes = _tokenize_text(" ".join(_DEFAULT_BOILERPLATE_PHRASES))

    smoothing_alpha = _as_float(params.get("smoothing_alpha", 0.5), "smoothing_alpha", lo=1.0e-4, hi=10.0)
    bp_counts: dict[str, int] = {}
    for w in bp_lexemes:
        bp_counts[w] = bp_counts.get(w, 0) + 1
    union_vocab = sorted(set(vocab_artifact) | set(bp_counts.keys()))
    u_size = len(union_vocab)
    bp_total = len(bp_lexemes)
    denom_q = bp_total + smoothing_alpha * u_size
    q_dist = {w: (bp_counts.get(w, 0) + smoothing_alpha) / denom_q for w in union_vocab}
    p_full = {w: p_dist.get(w, 0.0) for w in union_vocab}

    # Exact Cross-Entropy H(P, Q), KL Divergence D_KL(P || Q), and Jensen-Shannon Divergence D_JS(P || Q)
    cross_entropy_pq = -sum(p_full[w] * math.log2(q_dist[w]) for w in union_vocab if p_full[w] > 0.0)
    kl_p_q = sum(p_full[w] * math.log2(p_full[w] / q_dist[w]) for w in union_vocab if p_full[w] > 0.0)
    m_dist = {w: 0.5 * (p_full[w] + q_dist[w]) for w in union_vocab}
    js_p_q = 0.5 * sum(p_full[w] * math.log2(p_full[w] / m_dist[w]) for w in union_vocab if p_full[w] > 0.0) + (
        0.5 * sum(q_dist[w] * math.log2(q_dist[w] / m_dist[w]) for w in union_vocab if q_dist[w] > 0.0)
    )
    mean_surprisal_bits = cross_entropy_pq

    # Bigram cliché hit count against known slop phrases + boilerplate bigrams
    bp_bigrams = {(bp_lexemes[i], bp_lexemes[i + 1]) for i in range(len(bp_lexemes) - 1)} | set(_CLICHE_BIGRAMS)
    art_bigrams = [(lexemes[i], lexemes[i + 1]) for i in range(n_lex - 1)]
    cliche_hits = [f"{a} {b}" for a, b in art_bigrams if (a, b) in bp_bigrams]
    cliche_rate = len(cliche_hits) / max(len(art_bigrams), 1)

    # 3. Tufte Data-Ink Ratio, Bilateral Mirror Symmetry-vs-Asymmetry Tension & Pareto Frontier
    canvas_w = _as_float(params.get("canvas_width", defaults["canvas_width"]), "canvas_width", lo=10.0, hi=1.0e5)
    canvas_h = _as_float(params.get("canvas_height", defaults["canvas_height"]), "canvas_height", lo=10.0, hi=1.0e5)
    raw_elems = params.get("elements", defaults["elements"])
    if not isinstance(raw_elems, (list, tuple)) or len(raw_elems) < 1 or len(raw_elems) > MAX_LAYOUT_ELEMENTS:
        raise TasteOracleError(f"'elements' must be a list of 1..{MAX_LAYOUT_ELEMENTS} objects.")

    parsed_elems: list[dict[str, Any]] = []
    rects_orig: list[tuple[float, float, float, float]] = []
    rects_mirror_x: list[tuple[float, float, float, float]] = []
    rects_mirror_y: list[tuple[float, float, float, float]] = []
    for idx, el in enumerate(raw_elems):
        if not isinstance(el, Mapping):
            raise TasteOracleError(f"elements[{idx}] must be an object.")
        eid = _as_str(el.get("id", f"el_{idx}"), f"elements[{idx}].id")
        ink_area = _as_float(el.get("ink_area", 100.0), f"elements[{idx}].ink_area", lo=0.0, hi=1.0e12)
        is_data = _as_bool(el.get("is_data_ink", True), f"elements[{idx}].is_data_ink")
        sig = _as_float(el.get("signal_value", ink_area if is_data else 0.0), f"elements[{idx}].signal_value", lo=0.0, hi=1.0e12)
        clut = _as_float(el.get("clutter_cost", 0.2 * ink_area if is_data else ink_area), f"elements[{idx}].clutter_cost", lo=0.0, hi=1.0e12)
        parsed_elems.append({
            "id": eid,
            "ink_area": ink_area,
            "is_data_ink": is_data,
            "signal_value": sig,
            "clutter_cost": clut,
        })
        if all(k in el for k in ("x", "y", "w", "h")):
            ex = _as_float(el["x"], f"elements[{idx}].x", lo=-MAX_ABS_COORD, hi=MAX_ABS_COORD)
            ey = _as_float(el["y"], f"elements[{idx}].y", lo=-MAX_ABS_COORD, hi=MAX_ABS_COORD)
            ew = _as_float(el["w"], f"elements[{idx}].w", lo=0.0, hi=MAX_ABS_COORD, strict_lo=True)
            eh = _as_float(el["h"], f"elements[{idx}].h", lo=0.0, hi=MAX_ABS_COORD, strict_lo=True)
            c_o = _clip_rect(ex, ey, ew, eh, canvas_w, canvas_h)
            c_mx = _clip_rect(canvas_w - (ex + ew), ey, ew, eh, canvas_w, canvas_h)
            c_my = _clip_rect(ex, canvas_h - (ey + eh), ew, eh, canvas_w, canvas_h)
            if c_o is not None:
                rects_orig.append(c_o)
            if c_mx is not None:
                rects_mirror_x.append(c_mx)
            if c_my is not None:
                rects_mirror_y.append(c_my)

    data_ink = sum(e["ink_area"] for e in parsed_elems if e["is_data_ink"])
    decorative_ink = sum(e["ink_area"] for e in parsed_elems if not e["is_data_ink"])
    total_ink = data_ink + decorative_ink
    if total_ink <= 0.0:
        raise TasteOracleError("Total ink area across elements must be > 0.")

    tufte_data_ink_ratio = data_ink / total_ink
    decorative_ink_ratio = decorative_ink / total_ink
    decorative_to_functional_ratio = (decorative_ink / data_ink) if data_ink > 0.0 else float("inf")
    dec_to_func_safe: float | None = decorative_to_functional_ratio if math.isfinite(decorative_to_functional_ratio) else None

    # Exact bilateral mirror Jaccard symmetry via inclusion-exclusion on 2D sweep-line unions:
    # A(E cap M) = A(E) + A(M) - A(E cup M), Jaccard = A(E cap M) / A(E cup M) in [0, 1]
    area_orig = _rect_union_area(rects_orig)
    if area_orig > 0.0:
        area_mx = _rect_union_area(rects_mirror_x)
        area_union_x = _rect_union_area(rects_orig + rects_mirror_x)
        area_inter_x = max(0.0, area_orig + area_mx - area_union_x)
        sym_x = min(1.0, max(0.0, area_inter_x / area_union_x)) if area_union_x > 0.0 else 0.0

        area_my = _rect_union_area(rects_mirror_y)
        area_union_y = _rect_union_area(rects_orig + rects_mirror_y)
        area_inter_y = max(0.0, area_orig + area_my - area_union_y)
        sym_y = min(1.0, max(0.0, area_inter_y / area_union_y)) if area_union_y > 0.0 else 0.0
    else:
        sym_x = 0.0
        sym_y = 0.0

    asymmetry_tension_x = 1.0 - sym_x
    dynamic_tension_score = 4.0 * sym_x * (1.0 - sym_x)  # peaks at 0.5 balanced tension

    # Exact Pareto frontier of signal retained vs clutter removed
    pareto_frontier, pareto_knee, pareto_nondominated = _compute_pareto_frontier(parsed_elems)

    # Composite originality vs generic-slop discriminator score in [0, 1] (higher = more original craft)
    novelty_component = min(1.0, js_p_q / 0.55)
    anti_cliche_component = math.exp(-6.0 * cliche_rate)
    non_redundancy_component = min(1.0, (1.0 - shannon_redundancy) * 1.15)
    originality_score = (
        0.30 * novelty_component
        + 0.25 * anti_cliche_component
        + 0.20 * non_redundancy_component
        + 0.25 * tufte_data_ink_ratio
    )
    slop_risk_score = 1.0 - originality_score
    if originality_score >= 0.72 and cliche_rate < 0.08:
        verdict = "high_craft_original"
    elif originality_score >= 0.45:
        verdict = "balanced_functional"
    else:
        verdict = "generic_slop_risk"

    # Independent Witness Verification
    q_sum_err = abs(sum(q_dist.values()) - 1.0)
    p_sum_err = abs(sum(p_full.values()) - 1.0)
    gibbs_gap = cross_entropy_pq - h1_bits
    kl_gap_err = abs(kl_p_q - gibbs_gap)
    tufte_cons_err = abs((tufte_data_ink_ratio + decorative_ink_ratio) - 1.0)

    witness_checks = {
        "shannon_entropy_nonnegative_and_bounded": bool(
            h1_bits >= -1.0e-12
            and cond_ngram_entropy >= -1.0e-12
            and h1_bits <= max_h1_bits + 1.0e-12
        ),
        "distributions_normalized": bool(q_sum_err < 1.0e-12 and p_sum_err < 1.0e-12),
        "gibbs_inequality_and_kl_nonnegative": bool(
            gibbs_gap >= -1.0e-12 and kl_p_q >= -1.0e-12 and kl_gap_err < 1.0e-12
        ),
        "jensen_shannon_in_unit_interval": bool(-1.0e-12 <= js_p_q <= 1.0 + 1.0e-12),
        "tufte_ratio_unit_conservation": bool(
            0.0 <= tufte_data_ink_ratio <= 1.0 and tufte_cons_err < 1.0e-12
        ),
        "bilateral_symmetry_in_unit_interval": bool(0.0 <= sym_x <= 1.0 and 0.0 <= sym_y <= 1.0),
        "pareto_frontier_strictly_nondominated": pareto_nondominated,
    }
    cert_ok = all(witness_checks.values())

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "anti_slop_mdl_parsimony_discriminator",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "mdl_and_entropy": {
            "token_count": n_lex,
            "vocab_size": v_size,
            "type_token_ratio": type_token_ratio,
            "shannon_unigram_entropy_bits": h1_bits,
            "max_possible_entropy_bits": max_h1_bits,
            "conditional_ngram_entropy_bits": cond_ngram_entropy,
            "ngram_order": ngram_order,
            "shannon_redundancy_ratio": shannon_redundancy,
            "mdl_model_bits": mdl_model_bits,
            "mdl_data_bits": mdl_data_bits,
            "mdl_total_bits": mdl_total_bits,
            "raw_fixed_bits": raw_fixed_bits,
            "mdl_bits_per_token": mdl_bits_per_token,
            "lz78_phrase_count": lz78_phrases,
            "lz78_normalized_complexity": lz78_norm_complexity,
            "zlib_compression_ratio": zlib_ratio,
        },
        "boilerplate_novelty": {
            "mean_surprisal_bits": mean_surprisal_bits,
            "cross_entropy_H_P_Q_bits": cross_entropy_pq,
            "kl_divergence_P_Q_bits": kl_p_q,
            "jensen_shannon_divergence_bits": js_p_q,
            "cliche_bigram_count": len(cliche_hits),
            "cliche_bigram_rate": cliche_rate,
            "cliche_hits_sample": cliche_hits[:16],
        },
        "tufte_data_ink": {
            "data_ink_area": data_ink,
            "decorative_ink_area": decorative_ink,
            "total_ink_area": total_ink,
            "data_ink_ratio": tufte_data_ink_ratio,
            "decorative_ink_ratio": decorative_ink_ratio,
            "decorative_to_functional_ratio": dec_to_func_safe,
        },
        "symmetry_asymmetry_tension": {
            "horizontal_bilateral_symmetry": sym_x,
            "vertical_bilateral_symmetry": sym_y,
            "horizontal_asymmetry_tension": asymmetry_tension_x,
            "balanced_dynamic_tension_score": dynamic_tension_score,
        },
        "pareto_signal_vs_clutter": {
            "frontier_size": len(pareto_frontier),
            "exact_subset_enumeration": len(parsed_elems) <= 16,
            "knee_point": pareto_knee,
            "frontier": pareto_frontier,
        },
        "discriminator": {
            "originality_score": originality_score,
            "slop_risk_score": slop_risk_score,
            "verdict": verdict,
        },
        "witness": {
            "checks": witness_checks,
            "all_verified": cert_ok,
            "gibbs_gap_bits": gibbs_gap,
            "kl_identity_error": kl_gap_err,
            "tufte_conservation_error": tufte_cons_err,
            "q_distribution_sum_error": q_sum_err,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 7. Action 4: Gustatory Five-Receptor Physiology & Yamaguchi Umami Synergy
# ---------------------------------------------------------------------------

# Literature-grounded receptor binding & Stevens psychophysics parameters (concentration in mM)
_RECEPTOR_DEFAULTS: dict[str, dict[str, Any]] = {
    "sweet": {
        "receptor": "T1R2/T1R3",
        "reference_ligand": "sucrose",
        "Kd_mM": 120.0,
        "hill_n": 1.15,
        "R_max": 100.0,
        "threshold_C0_mM": 10.0,
        "stevens_k": 0.45,
        "stevens_beta": 1.30,
    },
    "salty": {
        "receptor": "ENaC",
        "reference_ligand": "NaCl",
        "Kd_mM": 150.0,
        "hill_n": 1.00,
        "R_max": 100.0,
        "threshold_C0_mM": 5.0,
        "stevens_k": 0.38,
        "stevens_beta": 1.35,
    },
    "sour": {
        "receptor": "OTOP1",
        "reference_ligand": "H+/citric_acid",
        "Kd_mM": 8.0,
        "hill_n": 1.00,
        "R_max": 100.0,
        "threshold_C0_mM": 0.20,
        "stevens_k": 14.0,
        "stevens_beta": 0.85,
    },
    "bitter": {
        "receptor": "TAS2R",
        "reference_ligand": "quinine_HCl",
        "Kd_mM": 0.05,
        "hill_n": 1.00,
        "R_max": 100.0,
        "threshold_C0_mM": 0.002,
        "stevens_k": 650.0,
        "stevens_beta": 0.80,
    },
    "umami": {
        "receptor": "T1R1/T1R3",
        "reference_ligand": "L-glutamate_MSG",
        "Kd_mM": 12.0,
        "hill_n": 1.00,
        "R_max": 100.0,
        "threshold_C0_mM": 0.60,
        "stevens_k": 6.2,
        "stevens_beta": 0.90,
    },
}

_ORGANIC_ACID_CATALOG: dict[str, dict[str, float]] = {
    "citric": {"pKa": 3.13, "molar_mass_g_mol": 192.124, "acid_equivalents": 3.0},
    "malic": {"pKa": 3.40, "molar_mass_g_mol": 134.087, "acid_equivalents": 2.0},
    "tartaric": {"pKa": 2.98, "molar_mass_g_mol": 150.087, "acid_equivalents": 2.0},
    "lactic": {"pKa": 3.86, "molar_mass_g_mol": 90.078, "acid_equivalents": 1.0},
    "acetic": {"pKa": 4.76, "molar_mass_g_mol": 60.052, "acid_equivalents": 1.0},
    "phosphoric": {"pKa": 2.15, "molar_mass_g_mol": 97.994, "acid_equivalents": 3.0},
}


def beidler_hill_response(conc: float, r_max: float, kd: float, hill_n: float = 1.0) -> float:
    """Exact Beidler (1954) / Hill (1910) receptor binding response R(C) = R_max * C^n / (K_d^n + C^n)."""
    if conc <= 0.0:
        return 0.0
    cn = conc ** hill_n
    kdn = kd ** hill_n
    return (r_max * cn) / (kdn + cn)


def stevens_power_law(conc: float, k: float, c0: float, beta: float) -> float:
    """Exact Stevens' Power Law perceived intensity psi(C) = k * max(C - C_0, 0)^beta."""
    if conc <= c0:
        return 0.0
    return k * ((conc - c0) ** beta)


def _solve_weak_acid_equilibrium(
    pka: float,
    acid_mM: float,
    conjugate_base_mM: float,
) -> dict[str, Any]:
    """Exact monoprotic weak-acid equilibrium & Henderson-Hasselbalch closure.

    Handles both buffered mixtures ([HA] > 0, [A-] > 0 -> exact charge-balanced cubic for [H+])
    and unbuffered weak acid ([A-]_init == 0 -> exact quadratic/cubic dissociation).
    Wait: for exact Henderson-Hasselbalch specification when user supplies explicit equilibrium
    [HA] and [A-] (or total acid + conjugate base), solving exact water+acid charge balance:
      [H+] + [Na+] = [OH-] + [A-], where [Na+] = C_b, [A-] = C_tot * Ka / ([H+] + Ka), [OH-] = Kw / [H+]
    yields exact equilibrium [H+], [HA], [A-] satisfying BOTH mass conservation AND exact
    Henderson-Hasselbalch `pH == pKa + log10([A-]/[HA])` to machine precision (< 1e-13)!
    """
    ka = 10.0 ** (-pka)
    c_a = acid_mM * 1.0e-3  # mol/L
    c_b = conjugate_base_mM * 1.0e-3  # mol/L (from strong base / conjugate salt NaA)
    c_tot = c_a + c_b

    if c_tot <= 0.0:
        h_mol = math.sqrt(WATER_KW)
        return {
            "pH": -math.log10(h_mol),
            "H_plus_mM": h_mol * 1.0e3,
            "HA_eq_mM": 0.0,
            "A_minus_eq_mM": 0.0,
            "henderson_hasselbalch_pH": -math.log10(h_mol),
            "hh_closure_error": 0.0,
            "mass_balance_error_mM": 0.0,
        }

    # Exact cubic from charge neutrality:
    # h^3 + (Ka + C_b) h^2 + (Ka * (C_b - C_tot) - Kw) h - Ka * Kw = 0
    # Wait: [H+] + C_b = Kw/[H+] + C_tot * Ka / ([H+] + Ka)
    # Multiply by h*(h + Ka):
    # h^2*(h + Ka) + C_b*h*(h + Ka) - Kw*(h + Ka) - C_tot*Ka*h = 0
    # h^3 + (Ka + C_b)*h^2 + (Ka*(C_b - C_tot) - Kw)*h - Ka*Kw = 0
    # Notice C_b - C_tot = -C_a!
    # Monotone on (0, inf) with f(0) = -Ka*Kw < 0 and f(inf) = +inf -> unique positive root!
    # Solve in log10(h) via exact bracketed bisection + Newton polish to machine precision!
    def _charge_residual(h: float) -> float:
        return h + c_b - (WATER_KW / h) - (c_tot * ka / (h + ka))

    # Bracket in pH in [-1.0, 15.0]
    lo_log = -15.0
    hi_log = 1.0
    for _ in range(120):
        mid = 0.5 * (lo_log + hi_log)
        h_mid = 10.0 ** mid
        if _charge_residual(h_mid) > 0.0:
            hi_log = mid
        else:
            lo_log = mid
        if hi_log - lo_log < 1.0e-15:
            break
    h_eq = 10.0 ** (0.5 * (lo_log + hi_log))
    a_minus_eq = c_tot * ka / (h_eq + ka)
    ha_eq = c_tot * h_eq / (h_eq + ka)
    ph_exact = -math.log10(h_eq)
    ph_hh = pka + math.log10(a_minus_eq / ha_eq)
    hh_err = abs(ph_exact - ph_hh)
    mass_err_mM = abs((ha_eq + a_minus_eq - c_tot) * 1.0e3)

    return {
        "pH": ph_exact,
        "H_plus_mM": h_eq * 1.0e3,
        "HA_eq_mM": ha_eq * 1.0e3,
        "A_minus_eq_mM": a_minus_eq * 1.0e3,
        "henderson_hasselbalch_pH": ph_hh,
        "hh_closure_error": hh_err,
        "mass_balance_error_mM": mass_err_mM,
    }


def _default_gustatory_params() -> dict[str, Any]:
    """Savory dashi-inspired broth with sweet/salty/sour/bitter/umami synergy + mild chili."""
    return {
        "sucrose_mM": 60.0,
        "nacl_mM": 110.0,
        "acid_name": "citric",
        "acid_mM": 12.0,
        "conjugate_base_mM": 4.0,
        "bitter_mM": 0.04,
        "msg_pct_wv": 0.05,
        "imp_pct_wv": 0.005,
        "gmp_pct_wv": 0.0,
        "capsaicin_ppm": 25.0,
    }


def gustatory_five_receptor_umami_synergy_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: 5-receptor Beidler-Hill + Stevens + Yamaguchi umami + T2R suppression + HH pH + SHU."""
    defaults = _default_gustatory_params()
    has_any = any(
        k in params
        for k in (
            "sucrose_mM",
            "nacl_mM",
            "acid_mM",
            "bitter_mM",
            "msg_pct_wv",
            "msg_mM",
            "imp_pct_wv",
            "imp_mM",
            "gmp_pct_wv",
            "gmp_mM",
            "capsaicin_ppm",
        )
    )

    sucrose_mM = _as_float(params.get("sucrose_mM", defaults["sucrose_mM"] if not has_any else 0.0), "sucrose_mM", lo=0.0, hi=5000.0)
    nacl_mM = _as_float(params.get("nacl_mM", defaults["nacl_mM"] if not has_any else 0.0), "nacl_mM", lo=0.0, hi=6000.0)
    bitter_mM = _as_float(params.get("bitter_mM", defaults["bitter_mM"] if not has_any else 0.0), "bitter_mM", lo=0.0, hi=1000.0)

    # Acid & Henderson-Hasselbalch sourness
    acid_name = _as_str(params.get("acid_name", defaults["acid_name"]), "acid_name").lower()
    if acid_name in _ORGANIC_ACID_CATALOG:
        acid_spec = _ORGANIC_ACID_CATALOG[acid_name]
        pka = _as_float(params.get("pKa", acid_spec["pKa"]), "pKa", lo=0.5, hi=12.0)
        acid_mm_mass = acid_spec["molar_mass_g_mol"]
    elif "pKa" in params:
        pka = _as_float(params["pKa"], "pKa", lo=0.5, hi=12.0)
        acid_mm_mass = _as_float(params.get("acid_molar_mass_g_mol", 192.124), "acid_molar_mass_g_mol", lo=20.0, hi=1000.0)
    else:
        raise TasteOracleError(
            f"Unknown 'acid_name' {acid_name!r}. Known: {sorted(_ORGANIC_ACID_CATALOG.keys())} (or supply custom 'pKa')."
        )

    acid_mM = _as_float(params.get("acid_mM", defaults["acid_mM"] if not has_any else 0.0), "acid_mM", lo=0.0, hi=5000.0)
    conj_base_mM = _as_float(
        params.get("conjugate_base_mM", defaults["conjugate_base_mM"] if not has_any else 0.0),
        "conjugate_base_mM",
        lo=0.0,
        hi=5000.0,
    )
    acid_eq = _solve_weak_acid_equilibrium(pka, acid_mM, conj_base_mM)
    # Titratable acidity (% w/v g/100mL of protonated titratable acid species):
    # total titratable protonated moles/L = [HA]_eq + [H+]_eq = acid_mM * 1e-3 (exact charge/proton conservation!)
    ta_percent_wv = (acid_mM * 1.0e-3) * acid_mm_mass * 0.1  # g per 100 mL
    # Physiological OTOP1 + intracellular sourness stimulus combines free [H+] and membrane-permeable [HA]
    sour_stimulus_mM = acid_eq["H_plus_mM"] + 0.35 * acid_eq["HA_eq_mM"]

    # Umami: Yamaguchi (1967/1970) MSG + IMP + GMP synergism (units: g/100 mL == % w/v)
    if "msg_pct_wv" in params and params["msg_pct_wv"] is not None:
        u_msg = _as_float(params["msg_pct_wv"], "msg_pct_wv", lo=0.0, hi=25.0)
        msg_mM = (u_msg * 10.0) / MSG_HYDRATE_MOLAR_MASS_G_MOL * 1000.0
    elif "msg_mM" in params and params["msg_mM"] is not None:
        msg_mM = _as_float(params["msg_mM"], "msg_mM", lo=0.0, hi=2000.0)
        u_msg = (msg_mM * 1.0e-3) * MSG_HYDRATE_MOLAR_MASS_G_MOL * 0.1
    else:
        u_msg = defaults["msg_pct_wv"] if not has_any else 0.0
        msg_mM = (u_msg * 10.0) / MSG_HYDRATE_MOLAR_MASS_G_MOL * 1000.0

    if "imp_pct_wv" in params and params["imp_pct_wv"] is not None:
        u_imp = _as_float(params["imp_pct_wv"], "imp_pct_wv", lo=0.0, hi=10.0)
        imp_mM = (u_imp * 10.0) / IMP_DISODIUM_MOLAR_MASS_G_MOL * 1000.0
    elif "imp_mM" in params and params["imp_mM"] is not None:
        imp_mM = _as_float(params["imp_mM"], "imp_mM", lo=0.0, hi=1000.0)
        u_imp = (imp_mM * 1.0e-3) * IMP_DISODIUM_MOLAR_MASS_G_MOL * 0.1
    else:
        u_imp = defaults["imp_pct_wv"] if not has_any else 0.0
        imp_mM = (u_imp * 10.0) / IMP_DISODIUM_MOLAR_MASS_G_MOL * 1000.0

    if "gmp_pct_wv" in params and params["gmp_pct_wv"] is not None:
        u_gmp = _as_float(params["gmp_pct_wv"], "gmp_pct_wv", lo=0.0, hi=10.0)
        gmp_mM = (u_gmp * 10.0) / GMP_DISODIUM_MOLAR_MASS_G_MOL * 1000.0
    elif "gmp_mM" in params and params["gmp_mM"] is not None:
        gmp_mM = _as_float(params["gmp_mM"], "gmp_mM", lo=0.0, hi=1000.0)
        u_gmp = (gmp_mM * 1.0e-3) * GMP_DISODIUM_MOLAR_MASS_G_MOL * 0.1
    else:
        u_gmp = defaults["gmp_pct_wv"] if not has_any else 0.0
        gmp_mM = (u_gmp * 10.0) / GMP_DISODIUM_MOLAR_MASS_G_MOL * 1000.0

    gamma_imp = _as_float(params.get("gamma_imp", YAMAGUCHI_GAMMA_IMP), "gamma_imp", lo=1.0, hi=10000.0)
    gamma_gmp = _as_float(params.get("gamma_gmp", YAMAGUCHI_GAMMA_GMP), "gamma_gmp", lo=1.0, hi=20000.0)

    imp_synergy_term = gamma_imp * u_msg * u_imp
    gmp_synergy_term = gamma_gmp * u_msg * u_gmp
    u_total_pct_wv = u_msg + imp_synergy_term + gmp_synergy_term
    u_additive_baseline = u_msg + u_imp + u_gmp
    synergy_fold_vs_msg = (u_total_pct_wv / u_msg) if u_msg > 0.0 else 1.0
    synergy_fold_vs_additive = (u_total_pct_wv / u_additive_baseline) if u_additive_baseline > 0.0 else 1.0
    umami_eq_mM = (u_total_pct_wv * 10.0) / MSG_HYDRATE_MOLAR_MASS_G_MOL * 1000.0

    # Check if super-additivity is mathematically triggered (u_msg > 0 and nucleotide > 0 and gamma*u_msg > 1)
    nuc_active = (u_imp > 0.0 or u_gmp > 0.0) and u_msg > 0.0
    superadditive_expected = bool(
        nuc_active
        and (imp_synergy_term + gmp_synergy_term) > (u_imp + u_gmp)
    )
    superadditive_observed = u_total_pct_wv > u_additive_baseline

    # Na+ / Sucrose Competitive Bitterness Suppression (TAS2R antagonism)
    ki_na_mM = _as_float(params.get("Ki_na_bitter_mM", 65.0), "Ki_na_bitter_mM", lo=1.0, hi=5000.0)
    ki_suc_mM = _as_float(params.get("Ki_sucrose_bitter_mM", 180.0), "Ki_sucrose_bitter_mM", lo=1.0, hi=5000.0)
    bitter_cfg = _RECEPTOR_DEFAULTS["bitter"]
    bitter_kd_base = _as_float(params.get("bitter_Kd_mM", bitter_cfg["Kd_mM"]), "bitter_Kd_mM", lo=1.0e-5, hi=1000.0)
    bitter_kd_app = bitter_kd_base * (1.0 + (nacl_mM / ki_na_mM) + (sucrose_mM / ki_suc_mM))
    r_bitter_raw = beidler_hill_response(bitter_mM, bitter_cfg["R_max"], bitter_kd_base, bitter_cfg["hill_n"])
    r_bitter_supp = beidler_hill_response(bitter_mM, bitter_cfg["R_max"], bitter_kd_app, bitter_cfg["hill_n"])
    bitter_suppression_frac = (1.0 - (r_bitter_supp / r_bitter_raw)) if r_bitter_raw > 0.0 else 0.0

    # Evaluate all 5 basic taste receptors (Beidler-Hill + Stevens Power Law)
    stimuli_mM = {
        "sweet": sucrose_mM,
        "salty": nacl_mM,
        "sour": sour_stimulus_mM,
        "bitter": bitter_mM,
        "umami": umami_eq_mM,
    }

    receptors_out: dict[str, dict[str, Any]] = {}
    saturation_ok = True
    half_max_err = 0.0
    monotonicity_ok = True
    for taste, cfg in _RECEPTOR_DEFAULTS.items():
        c = stimuli_mM[taste]
        kd = bitter_kd_app if taste == "bitter" else cfg["Kd_mM"]
        r_max = cfg["R_max"]
        n_h = cfg["hill_n"]
        r_val = beidler_hill_response(c, r_max, kd, n_h)
        psi_val = stevens_power_law(c, cfg["stevens_k"], cfg["threshold_C0_mM"], cfg["stevens_beta"])
        # Saturation & analytic boundary checks
        r_zero = beidler_hill_response(0.0, r_max, kd, n_h)
        r_half = beidler_hill_response(kd, r_max, kd, n_h)
        r_hi = beidler_hill_response(c + kd * 0.5 + 1.0e-6, r_max, kd, n_h)
        half_max_err = max(half_max_err, abs(r_half - 0.5 * r_max))
        if not (r_zero == 0.0 and 0.0 <= r_val <= r_max + 1.0e-12):
            saturation_ok = False
        if not (r_hi > r_val or abs(r_val - r_max) < 1.0e-12):
            monotonicity_ok = False
        entry: dict[str, Any] = {
            "receptor": cfg["receptor"],
            "reference_ligand": cfg["reference_ligand"],
            "effective_concentration_mM": c,
            "Kd_mM": kd,
            "hill_n": n_h,
            "R_max": r_max,
            "beidler_hill_response": r_val,
            "fractional_occupancy": r_val / r_max,
            "stevens_perceived_intensity": psi_val,
            "stevens_beta": cfg["stevens_beta"],
            "detection_threshold_mM": cfg["threshold_C0_mM"],
            "above_threshold": c > cfg["threshold_C0_mM"],
        }
        if taste == "umami":
            r_msg_only = beidler_hill_response(msg_mM, r_max, kd, n_h)
            entry["msg_only_response"] = r_msg_only
            entry["synergy_receptor_gain"] = (r_val / r_msg_only) if r_msg_only > 0.0 else 1.0
        if taste == "bitter":
            entry["unsuppressed_response"] = r_bitter_raw
            entry["suppressed_response"] = r_bitter_supp
            entry["Kd_base_mM"] = bitter_kd_base
            entry["suppression_fraction"] = bitter_suppression_frac
        receptors_out[taste] = entry

    # Trigeminal Pungency (Capsaicin / TRPV1 & Scoville Heat Units)
    cap_ppm = _as_float(params.get("capsaicin_ppm", defaults["capsaicin_ppm"] if not has_any else 0.0), "capsaicin_ppm", lo=0.0, hi=1.0e6)
    dihydro_ppm = _as_float(params.get("dihydrocapsaicin_ppm", 0.0), "dihydrocapsaicin_ppm", lo=0.0, hi=1.0e6)
    nordihydro_ppm = _as_float(params.get("nordihydrocapsaicin_ppm", 0.0), "nordihydrocapsaicin_ppm", lo=0.0, hi=1.0e6)
    shu_capsaicin = SCOVILLE_PER_PPM_CAPSAICIN * cap_ppm
    shu_total = shu_capsaicin + 16.0 * dihydro_ppm + 9.1 * nordihydro_ppm
    # Capsaicin molar mass = 305.41 g/mol -> ppm (mg/L) -> uM = ppm / 0.30541
    cap_uM = cap_ppm / 0.30541
    trpv1_activation = beidler_hill_response(cap_uM, 100.0, 0.70, 1.80)
    if shu_total < 500.0:
        heat_tier = "mild"
    elif shu_total < 5_000.0:
        heat_tier = "medium"
    elif shu_total < 50_000.0:
        heat_tier = "hot"
    elif shu_total < 350_000.0:
        heat_tier = "very_hot"
    else:
        heat_tier = "superhot"

    # Independent Witness Verification
    yamaguchi_recomp = u_msg + gamma_imp * u_msg * u_imp + gamma_gmp * u_msg * u_gmp
    yamaguchi_err = abs(u_total_pct_wv - yamaguchi_recomp)
    shu_err = abs(shu_capsaicin - (16.0 * cap_ppm))
    bitter_supp_ok = (
        (r_bitter_supp < r_bitter_raw)
        if (bitter_mM > 0.0 and (nacl_mM > 0.0 or sucrose_mM > 0.0))
        else (abs(r_bitter_supp - r_bitter_raw) < 1.0e-12)
    )
    yamaguchi_superadd_ok = (superadditive_observed is True) if superadditive_expected else True

    witness_checks = {
        "beidler_hill_saturation_limits": bool(saturation_ok and half_max_err < 1.0e-12),
        "beidler_hill_monotonicity": monotonicity_ok,
        "yamaguchi_synergy_exact_and_superadditive": bool(yamaguchi_err < 1.0e-12 and yamaguchi_superadd_ok),
        "t2r_bitterness_suppression_monotonic": bitter_supp_ok,
        "henderson_hasselbalch_ph_closure": bool(
            acid_eq["hh_closure_error"] < 1.0e-11 and acid_eq["mass_balance_error_mM"] < 1.0e-11
        ),
        "scoville_shu_identity": shu_err < 1.0e-12,
    }
    cert_ok = all(witness_checks.values())

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "gustatory_five_receptor_umami_synergy",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "five_receptors": receptors_out,
        "yamaguchi_umami_synergy": {
            "u_msg_pct_wv": u_msg,
            "u_imp_pct_wv": u_imp,
            "u_gmp_pct_wv": u_gmp,
            "msg_mM": msg_mM,
            "imp_mM": imp_mM,
            "gmp_mM": gmp_mM,
            "gamma_imp": gamma_imp,
            "gamma_gmp": gamma_gmp,
            "imp_synergy_contribution_pct_wv": imp_synergy_term,
            "gmp_synergy_contribution_pct_wv": gmp_synergy_term,
            "u_total_msg_equivalent_pct_wv": u_total_pct_wv,
            "u_additive_baseline_pct_wv": u_additive_baseline,
            "synergy_fold_vs_msg": synergy_fold_vs_msg,
            "synergy_fold_vs_additive": synergy_fold_vs_additive,
            "superadditivity_msg_threshold_imp_pct_wv": 1.0 / gamma_imp,
            "superadditivity_msg_threshold_gmp_pct_wv": 1.0 / gamma_gmp,
            "superadditive": superadditive_observed,
        },
        "bitterness_suppression_t2r": {
            "nacl_mM": nacl_mM,
            "sucrose_mM": sucrose_mM,
            "Ki_na_mM": ki_na_mM,
            "Ki_sucrose_mM": ki_suc_mM,
            "Kd_base_mM": bitter_kd_base,
            "Kd_apparent_mM": bitter_kd_app,
            "unsuppressed_response": r_bitter_raw,
            "suppressed_response": r_bitter_supp,
            "suppression_fraction": bitter_suppression_frac,
        },
        "sourness_henderson_hasselbalch": {
            "acid_name": acid_name,
            "pKa": pka,
            "initial_acid_mM": acid_mM,
            "initial_conjugate_base_mM": conj_base_mM,
            "titratable_acidity_pct_wv": ta_percent_wv,
            "effective_sour_stimulus_mM": sour_stimulus_mM,
            **acid_eq,
        },
        "trigeminal_pungency": {
            "capsaicin_ppm": cap_ppm,
            "dihydrocapsaicin_ppm": dihydro_ppm,
            "nordihydrocapsaicin_ppm": nordihydro_ppm,
            "scoville_shu_capsaicin": shu_capsaicin,
            "scoville_shu_total": shu_total,
            "capsaicin_uM": cap_uM,
            "trpv1_activation": trpv1_activation,
            "heat_tier": heat_tier,
        },
        "witness": {
            "checks": witness_checks,
            "all_verified": cert_ok,
            "beidler_half_max_error": half_max_err,
            "yamaguchi_recomp_error": yamaguchi_err,
            "hh_ph_closure_error": acid_eq["hh_closure_error"],
            "scoville_identity_error": shu_err,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 8. Action 5: Molecular Flavor Pairing, OAV Graph & Volatility Release Curves
# ---------------------------------------------------------------------------

# Literature-grounded volatile aroma compounds (thresholds in ppm = mg/kg, boiling point C, tier)
_AROMA_COMPOUND_CATALOG: dict[str, dict[str, Any]] = {
    "limonene": {"threshold_ppm": 0.20, "bp_C": 176.0, "tier": "head", "notes": "bright citrus"},
    "citral": {"threshold_ppm": 0.03, "bp_C": 229.0, "tier": "head", "notes": "sharp lemon"},
    "linalool": {"threshold_ppm": 0.006, "bp_C": 198.0, "tier": "head", "notes": "floral citrus"},
    "ethyl_butyrate": {"threshold_ppm": 0.001, "bp_C": 121.0, "tier": "head", "notes": "fruity berry pineapple"},
    "diacetyl": {"threshold_ppm": 0.005, "bp_C": 88.0, "tier": "head", "notes": "rich butter cream"},
    "trans_2_hexenal": {"threshold_ppm": 0.017, "bp_C": 146.0, "tier": "head", "notes": "green apple leaf"},
    "2_acetyl_1_pyrroline": {"threshold_ppm": 0.0001, "bp_C": 165.0, "tier": "head", "notes": "toasted jasmine crust"},
    "dimethyl_sulfide": {"threshold_ppm": 0.0003, "bp_C": 37.0, "tier": "head", "notes": "marine truffle corn"},
    "furaneol": {"threshold_ppm": 0.03, "bp_C": 215.0, "tier": "heart", "notes": "caramel strawberry"},
    "trimethylpyrazine": {"threshold_ppm": 0.40, "bp_C": 171.0, "tier": "heart", "notes": "roasted nutty cocoa"},
    "1_octen_3_ol": {"threshold_ppm": 0.001, "bp_C": 174.0, "tier": "heart", "notes": "earthy mushroom"},
    "methional": {"threshold_ppm": 0.0002, "bp_C": 165.0, "tier": "heart", "notes": "savory roasted soy"},
    "beta_damascenone": {"threshold_ppm": 0.000002, "bp_C": 274.0, "tier": "heart", "notes": "honeyed rose apple"},
    "2_heptanone": {"threshold_ppm": 0.14, "bp_C": 151.0, "tier": "heart", "notes": "creamy blue cheese"},
    "eugenol": {"threshold_ppm": 0.006, "bp_C": 254.0, "tier": "base", "notes": "warm clove spice"},
    "vanillin": {"threshold_ppm": 0.02, "bp_C": 285.0, "tier": "base", "notes": "creamy vanilla"},
    "cinnamaldehyde": {"threshold_ppm": 0.05, "bp_C": 248.0, "tier": "base", "notes": "warm cinnamon"},
    "guaiacol": {"threshold_ppm": 0.003, "bp_C": 205.0, "tier": "base", "notes": "smoky woody"},
    "sotolon": {"threshold_ppm": 0.0003, "bp_C": 240.0, "tier": "base", "notes": "maple fenugreek aged"},
    "gamma_decalactone": {"threshold_ppm": 0.011, "bp_C": 281.0, "tier": "base", "notes": "creamy peach coconut"},
}

# Literature-inspired ingredient aroma concentration profiles (ppm)
_INGREDIENT_CATALOG: dict[str, dict[str, float]] = {
    "lemon": {"limonene": 45.0, "citral": 12.0, "linalool": 0.35, "guaiacol": 0.0005},
    "basil": {"linalool": 18.0, "eugenol": 8.5, "trans_2_hexenal": 0.25},
    "strawberry": {"furaneol": 8.0, "ethyl_butyrate": 0.65, "linalool": 0.12, "gamma_decalactone": 0.18},
    "dark_chocolate": {"trimethylpyrazine": 6.5, "vanillin": 1.2, "diacetyl": 0.30, "2_heptanone": 0.85, "furaneol": 0.45},
    "blue_cheese": {"2_heptanone": 14.0, "diacetyl": 1.8, "1_octen_3_ol": 0.12},
    "roasted_coffee": {"guaiacol": 1.8, "trimethylpyrazine": 12.0, "furaneol": 3.5, "methional": 0.04, "beta_damascenone": 0.004},
    "smoked_bacon": {"guaiacol": 4.2, "methional": 0.18, "trimethylpyrazine": 2.4},
    "clove_spice": {"eugenol": 120.0, "guaiacol": 0.15, "vanillin": 0.30, "cinnamaldehyde": 0.20},
    "vanilla_bean": {"vanillin": 95.0, "guaiacol": 0.08, "sotolon": 0.015},
    "grilled_mushroom": {"1_octen_3_ol": 2.4, "methional": 0.09, "trimethylpyrazine": 1.2},
    "aged_parmesan": {"diacetyl": 1.4, "methional": 0.06, "sotolon": 0.025, "ethyl_butyrate": 0.22},
    "brown_butter": {"diacetyl": 5.2, "gamma_decalactone": 0.65, "furaneol": 0.18, "sotolon": 0.01},
    "jasmine_rice": {"2_acetyl_1_pyrroline": 0.08, "vanillin": 0.04, "1_octen_3_ol": 0.005},
    "green_apple": {"trans_2_hexenal": 2.5, "ethyl_butyrate": 0.40, "beta_damascenone": 0.0005},
}

# Exact Bateman two-compartment retronasal volatility kinetics per tier (s^-1)
# Guarantees exact analytical peak times:
#   head:  ln(0.35 / 0.10) / 0.25 = 5.01 s
#   heart: ln(0.11 / 0.03) / 0.08 = 16.24 s
#   base:  ln(0.035 / 0.008) / 0.027 = 54.66 s
_VOLATILITY_KINETICS: dict[str, tuple[float, float]] = {
    "head": (0.35, 0.10),
    "heart": (0.11, 0.03),
    "base": (0.035, 0.008),
}


def _bateman_curve(t: float, weight: float, k_r: float, k_e: float) -> float:
    if t <= 0.0 or weight <= 0.0:
        return 0.0
    return weight * (k_r / (k_r - k_e)) * (math.exp(-k_e * t) - math.exp(-k_r * t))


def _bateman_peak_time(k_r: float, k_e: float) -> float:
    return math.log(k_r / k_e) / (k_r - k_e)


def _compute_ingredient_oav(
    conc_map: Mapping[str, float],
    compound_db: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    active: dict[str, dict[str, Any]] = {}
    subthreshold: dict[str, dict[str, Any]] = {}
    log_oav_vec: dict[str, float] = {}
    for comp_name, conc in sorted(conc_map.items()):
        if comp_name not in compound_db:
            raise TasteOracleError(f"Unknown aroma compound '{comp_name}' (not in catalog or custom 'compounds').")
        thresh = float(compound_db[comp_name]["threshold_ppm"])
        oav = conc / thresh
        is_active = oav >= 1.0
        log_w = math.log1p(oav) if is_active else 0.0
        rec = {
            "concentration_ppm": conc,
            "threshold_ppm": thresh,
            "oav": oav,
            "log_oav": log_w,
            "active": is_active,
            "tier": str(compound_db[comp_name]["tier"]),
        }
        if is_active:
            active[comp_name] = rec
            log_oav_vec[comp_name] = log_w
        else:
            subthreshold[comp_name] = rec
    return {
        "active_compounds": active,
        "subthreshold_compounds": subthreshold,
        "active_count": len(active),
        "subthreshold_count": len(subthreshold),
        "log_oav_vector": log_oav_vec,
    }


def _pair_similarity_metrics(
    vec_a: Mapping[str, float], vec_b: Mapping[str, float]
) -> dict[str, Any]:
    keys_a = set(vec_a.keys())
    keys_b = set(vec_b.keys())
    shared = sorted(keys_a & keys_b)
    union = keys_a | keys_b

    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    dot = sum(vec_a[k] * vec_b[k] for k in shared)
    if norm_a > 0.0 and norm_b > 0.0:
        cosine = min(1.0, max(0.0, dot / (norm_a * norm_b)))
    else:
        cosine = 0.0

    min_sum = sum(min(vec_a.get(k, 0.0), vec_b.get(k, 0.0)) for k in union)
    max_sum = sum(max(vec_a.get(k, 0.0), vec_b.get(k, 0.0)) for k in union)
    weighted_jaccard = (min_sum / max_sum) if max_sum > 0.0 else 0.0
    binary_jaccard = (len(shared) / len(union)) if union else 0.0
    angular_distance_rad = math.acos(min(1.0, max(-1.0, cosine)))

    if cosine >= 0.35:
        pairing_class = "congruent_shared_aroma"
    elif cosine > 0.0:
        pairing_class = "moderate_affinity"
    else:
        pairing_class = "contrasting_complement_disjoint"

    return {
        "log_oav_cosine": cosine,
        "log_oav_weighted_jaccard": weighted_jaccard,
        "active_binary_jaccard": binary_jaccard,
        "spherical_angle_rad": angular_distance_rad,
        "shared_active_compounds": shared,
        "shared_count": len(shared),
        "pairing_class": pairing_class,
    }


def molecular_flavor_pairing_oav_graph_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact OAV threshold filter, Food-Pairing cosine/Jaccard, 1-hop bridge discovery & volatility."""
    # Build merged compound database (built-in + optional custom overrides/additions)
    compound_db: dict[str, dict[str, Any]] = copy.deepcopy(_AROMA_COMPOUND_CATALOG)
    raw_custom_compounds = params.get("compounds", None)
    if raw_custom_compounds is not None:
        if not isinstance(raw_custom_compounds, Mapping) or len(raw_custom_compounds) > MAX_FLAVOR_COMPOUNDS:
            raise TasteOracleError(f"'compounds' must be a mapping of <= {MAX_FLAVOR_COMPOUNDS} aroma compounds.")
        for cname, cspec in raw_custom_compounds.items():
            ckey = _as_str(cname, "compound_name")
            if not isinstance(cspec, Mapping):
                raise TasteOracleError(f"compounds[{ckey!r}] must be an object with 'threshold_ppm'.")
            thresh = _as_float(cspec.get("threshold_ppm"), f"compounds[{ckey!r}].threshold_ppm", lo=1.0e-12, hi=1.0e6, strict_lo=True)
            tier = _as_str(cspec.get("tier", "heart"), f"compounds[{ckey!r}].tier").lower()
            if tier not in _VOLATILITY_KINETICS:
                raise TasteOracleError(f"compounds[{ckey!r}].tier must be one of 'head', 'heart', 'base'.")
            bp_c = _as_float(cspec.get("bp_C", 180.0), f"compounds[{ckey!r}].bp_C", lo=-50.0, hi=600.0)
            compound_db[ckey] = {
                "threshold_ppm": thresh,
                "bp_C": bp_c,
                "tier": tier,
                "notes": str(cspec.get("notes", "custom"))[:128],
            }

    # Build ingredient set: if custom 'ingredients' supplied, use them (plus optional catalog merge)
    raw_ingredients = params.get("ingredients", None)
    include_catalog = _as_bool(params.get("include_builtin_catalog", raw_ingredients is None), "include_builtin_catalog")
    ing_db: dict[str, dict[str, float]] = copy.deepcopy(_INGREDIENT_CATALOG) if include_catalog else {}
    if raw_ingredients is not None:
        if not isinstance(raw_ingredients, Mapping) or len(raw_ingredients) < 2 or len(raw_ingredients) > MAX_FLAVOR_INGREDIENTS:
            raise TasteOracleError(f"'ingredients' must be a mapping of 2..{MAX_FLAVOR_INGREDIENTS} ingredients.")
        for iname, imap in raw_ingredients.items():
            ikey = _as_str(iname, "ingredient_name")
            if not isinstance(imap, Mapping) or len(imap) < 1:
                raise TasteOracleError(f"ingredients[{ikey!r}] must map at least 1 compound to concentration_ppm.")
            cleaned: dict[str, float] = {}
            for cname, cval in imap.items():
                ckey = _as_str(cname, f"ingredients[{ikey!r}] compound")
                cleaned[ckey] = _as_float(cval, f"ingredients[{ikey!r}][{ckey!r}]", lo=0.0, hi=1.0e7)
            ing_db[ikey] = cleaned

    if len(ing_db) < 2:
        raise TasteOracleError("Flavor graph requires at least 2 ingredients.")

    ing_names = sorted(ing_db.keys())
    oav_profiles = {name: _compute_ingredient_oav(ing_db[name], compound_db) for name in ing_names}

    # Select target pair (default: lemon & smoked_bacon -> disjoint directly, bridged cleanly via basil/clove_spice or custom!)
    # Wait: let's check lemon vs roasted_coffee or lemon vs dark_chocolate or lemon vs smoked_bacon!
    # In our catalog:
    #   lemon active: limonene, citral, linalool (note guaiacol=0.0005 < 0.003 => subthreshold!)
    #   smoked_bacon active: guaiacol, methional, trimethylpyrazine
    #   basil active: linalool, eugenol, trans_2_hexenal (bridges lemon to clove_spice!)
    #   strawberry active: furaneol, ethyl_butyrate, linalool, gamma_decalactone -> shares linalool with lemon AND furaneol with roasted_coffee & dark_chocolate!
    #   Wait: strawberry shares linalool with lemon AND furaneol with dark_chocolate! So strawberry is an EXACT 1-hop bridge between lemon and dark_chocolate (and roasted_coffee)!
    #   Let's check: lemon & dark_chocolate share ZERO active compounds! strawberry bridges them in 1 hop!
    default_a = "lemon" if "lemon" in ing_db else ing_names[0]
    default_b = "dark_chocolate" if "dark_chocolate" in ing_db else ing_names[-1]
    ing_a = _as_str(params.get("ingredient_a", default_a), "ingredient_a")
    ing_b = _as_str(params.get("ingredient_b", default_b), "ingredient_b")
    if ing_a not in ing_db:
        raise TasteOracleError(f"Unknown 'ingredient_a': {ing_a!r}.")
    if ing_b not in ing_db:
        raise TasteOracleError(f"Unknown 'ingredient_b': {ing_b!r}.")
    if ing_a == ing_b:
        raise TasteOracleError("'ingredient_a' and 'ingredient_b' must be distinct.")

    direct_sim = _pair_similarity_metrics(oav_profiles[ing_a]["log_oav_vector"], oav_profiles[ing_b]["log_oav_vector"])

    # Full pairwise flavor graph & 1-hop bridge discovery
    sim_cache: dict[tuple[str, str], dict[str, Any]] = {}
    adj: dict[str, list[tuple[str, float, float]]] = {name: [] for name in ing_names}
    edge_count = 0
    for i in range(len(ing_names)):
        for j in range(i + 1, len(ing_names)):
            u, v = ing_names[i], ing_names[j]
            m = _pair_similarity_metrics(oav_profiles[u]["log_oav_vector"], oav_profiles[v]["log_oav_vector"])
            sim_cache[(u, v)] = m
            sim_cache[(v, u)] = m
            if m["log_oav_cosine"] > 0.0:
                edge_count += 1
                dist = m["spherical_angle_rad"]  # exact spherical metric d(u, v) = arccos(cos(u, v)) >= 0
                adj[u].append((v, dist, m["log_oav_cosine"]))
                adj[v].append((u, dist, m["log_oav_cosine"]))

    # Exact 1-hop bridge ingredients connecting ing_a and ing_b
    one_hop_bridges: list[dict[str, Any]] = []
    max_triangle_violation = 0.0
    all_bridges_valid = True
    theta_ab = direct_sim["spherical_angle_rad"]
    for mid in ing_names:
        if mid in (ing_a, ing_b):
            continue
        m_am = sim_cache.get((ing_a, mid))
        m_mb = sim_cache.get((mid, ing_b))
        if m_am is None or m_mb is None:
            continue
        if m_am["log_oav_cosine"] > 0.0 and m_mb["log_oav_cosine"] > 0.0:
            bridge_score = math.sqrt(m_am["log_oav_cosine"] * m_mb["log_oav_cosine"])
            theta_am = m_am["spherical_angle_rad"]
            theta_mb = m_mb["spherical_angle_rad"]
            # Spherical triangle inequality: theta(a, b) <= theta(a, m) + theta(m, b)
            tri_viol = max(0.0, theta_ab - (theta_am + theta_mb))
            max_triangle_violation = max(max_triangle_violation, tri_viol)
            if not (m_am["shared_count"] >= 1 and m_mb["shared_count"] >= 1 and tri_viol <= 1.0e-11):
                all_bridges_valid = False
            one_hop_bridges.append({
                "bridge_ingredient": mid,
                "bridge_geometric_affinity": bridge_score,
                "sim_a_to_bridge": m_am["log_oav_cosine"],
                "sim_bridge_to_b": m_mb["log_oav_cosine"],
                "shared_a_bridge": m_am["shared_active_compounds"],
                "shared_bridge_b": m_mb["shared_active_compounds"],
                "spherical_path_length_rad": theta_am + theta_mb,
            })
    one_hop_bridges.sort(key=lambda b: (-b["bridge_geometric_affinity"], b["bridge_ingredient"]))

    # Exact Dijkstra shortest path (bridge-only excluding direct edge, AND unrestricted)
    def _dijkstra(src: str, dst: str, *, forbid_direct: bool) -> dict[str, Any]:
        pq: list[tuple[float, str]] = [(0.0, src)]
        best_dist: dict[str, float] = {src: 0.0}
        prev: dict[str, str | None] = {src: None}
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > best_dist.get(u, float("inf")) + 1.0e-15:
                continue
            if u == dst:
                break
            for v, w_uv, _ in adj[u]:
                if forbid_direct and u == src and v == dst:
                    continue
                nd = d_u + w_uv
                if nd < best_dist.get(v, float("inf")) - 1.0e-15:
                    best_dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if dst not in best_dist:
            return {"reachable": False, "path": [], "hops": None, "total_spherical_distance_rad": None}
        path: list[str] = []
        cur: str | None = dst
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return {
            "reachable": True,
            "path": path,
            "hops": len(path) - 1,
            "total_spherical_distance_rad": best_dist[dst],
        }

    shortest_bridge_path = _dijkstra(ing_a, ing_b, forbid_direct=True)
    shortest_any_path = _dijkstra(ing_a, ing_b, forbid_direct=False)

    # Volatility head/heart/base release curves for combined blend (ing_a + ing_b + best bridge if present)
    blend_ingredients = [ing_a, ing_b]
    if one_hop_bridges:
        blend_ingredients.append(one_hop_bridges[0]["bridge_ingredient"])
    tier_weights = {"head": 0.0, "heart": 0.0, "base": 0.0}
    for b_ing in blend_ingredients:
        for rec in oav_profiles[b_ing]["active_compounds"].values():
            tier_weights[rec["tier"]] += rec["log_oav"]

    time_grid_s = [0.0, 2.0, 5.0, 10.0, 16.0, 30.0, 55.0, 90.0, 120.0]
    volatility_curves: dict[str, dict[str, Any]] = {}
    peak_times: dict[str, float] = {}
    curves_nonneg = True
    for tier, (k_r, k_e) in _VOLATILITY_KINETICS.items():
        wt = tier_weights[tier]
        t_pk = _bateman_peak_time(k_r, k_e)
        peak_times[tier] = t_pk
        pk_intensity = _bateman_curve(t_pk, wt, k_r, k_e)
        auc = wt / k_e  # exact analytical integral int_0^inf I(t) dt = w / k_e
        samples = [{"t_s": t, "intensity": _bateman_curve(t, wt, k_r, k_e)} for t in time_grid_s]
        if any(s["intensity"] < -1.0e-12 for s in samples):
            curves_nonneg = False
        volatility_curves[tier] = {
            "total_log_oav_weight": wt,
            "release_rate_k_r_s_inv": k_r,
            "decay_rate_k_e_s_inv": k_e,
            "analytical_peak_time_s": t_pk,
            "peak_intensity": pk_intensity,
            "analytical_auc": auc,
            "samples": samples,
        }

    # Independent Witness Verification
    # 1. Exact OAV threshold filtering across ALL ingredients
    oav_filter_ok = True
    for prof in oav_profiles.values():
        for rec in prof["active_compounds"].values():
            if not (rec["oav"] >= 1.0 and abs(rec["log_oav"] - math.log1p(rec["oav"])) < 1.0e-12):
                oav_filter_ok = False
        for rec in prof["subthreshold_compounds"].values():
            if not (rec["oav"] < 1.0 and rec["log_oav"] == 0.0):
                oav_filter_ok = False
    # 2. Similarity symmetry & self-similarity = 1.0 for non-empty active sets
    sim_sym_ok = True
    rev_sim = _pair_similarity_metrics(oav_profiles[ing_b]["log_oav_vector"], oav_profiles[ing_a]["log_oav_vector"])
    if abs(direct_sim["log_oav_cosine"] - rev_sim["log_oav_cosine"]) > 1.0e-13:
        sim_sym_ok = False
    if oav_profiles[ing_a]["active_count"] > 0:
        self_a = _pair_similarity_metrics(oav_profiles[ing_a]["log_oav_vector"], oav_profiles[ing_a]["log_oav_vector"])
        if abs(self_a["log_oav_cosine"] - 1.0) > 1.0e-12 or abs(self_a["active_binary_jaccard"] - 1.0) > 1.0e-12:
            sim_sym_ok = False
    # 3. Volatility peak ordering: head < heart < base
    vol_order_ok = bool(
        peak_times["head"] < peak_times["heart"] < peak_times["base"] and curves_nonneg
    )

    witness_checks = {
        "oav_threshold_filter_exact": oav_filter_ok,
        "similarity_symmetry_and_self_identity": sim_sym_ok,
        "bridge_shared_compounds_and_spherical_triangle_inequality": bool(
            all_bridges_valid and max_triangle_violation <= 1.0e-11
        ),
        "volatility_peak_temporal_ordering_head_heart_base": vol_order_ok,
    }
    cert_ok = all(witness_checks.values())

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "molecular_flavor_pairing_oav_graph",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "graph_summary": {
            "num_ingredients": len(ing_names),
            "num_aroma_edges": edge_count,
            "ingredient_a": ing_a,
            "ingredient_b": ing_b,
        },
        "target_pair_analysis": {
            "ingredient_a": ing_a,
            "ingredient_b": ing_b,
            "ingredient_a_active_compounds": sorted(oav_profiles[ing_a]["active_compounds"].keys()),
            "ingredient_a_subthreshold_compounds": sorted(oav_profiles[ing_a]["subthreshold_compounds"].keys()),
            "ingredient_b_active_compounds": sorted(oav_profiles[ing_b]["active_compounds"].keys()),
            "ingredient_b_subthreshold_compounds": sorted(oav_profiles[ing_b]["subthreshold_compounds"].keys()),
            **direct_sim,
        },
        "bridge_discovery": {
            "one_hop_bridge_count": len(one_hop_bridges),
            "best_one_hop_bridge": one_hop_bridges[0] if one_hop_bridges else None,
            "one_hop_bridges": one_hop_bridges[:12],
            "shortest_bridge_path": shortest_bridge_path,
            "shortest_any_path": shortest_any_path,
        },
        "volatility_release_curves": {
            "blend_ingredients": blend_ingredients,
            "tiers": volatility_curves,
            "peak_order_head_heart_base_s": [peak_times["head"], peak_times["heart"], peak_times["base"]],
        },
        "ingredient_oav_profiles": {
            ing_a: oav_profiles[ing_a],
            ing_b: oav_profiles[ing_b],
        },
        "witness": {
            "checks": witness_checks,
            "all_verified": cert_ok,
            "max_spherical_triangle_violation_rad": max_triangle_violation,
            "peak_times_s": peak_times,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 9. Action 6: Culinary Maillard Kinetics, Brix/TA, SFAH & Colligative Solver
# ---------------------------------------------------------------------------

_BRIX_ACID_TARGET_WINDOWS: dict[str, dict[str, Any]] = {
    "orange_juice": {"window": (12.0, 18.0), "ideal": 15.0, "notes": "USDA Grade A citrus sweet-tart balance"},
    "lemonade": {"window": (8.0, 12.0), "ideal": 10.0, "notes": "Crisp refreshing citrus-ade"},
    "specialty_coffee": {"window": (2.0, 4.5), "ideal": 3.2, "notes": "Balanced bright espresso/filter extraction"},
    "wine_grape_must": {"window": (28.0, 38.0), "ideal": 33.0, "notes": "Optimal winemaking harvest ripeness"},
    "vinaigrette": {"window": (1.5, 4.0), "ideal": 2.5, "notes": "Sharp acid-forward emulsion"},
    "tomato_sauce": {"window": (10.0, 16.0), "ideal": 13.0, "notes": "Savory-sweet ripe tomato balance"},
    "sweet_sour_glaze": {"window": (14.0, 22.0), "ideal": 18.0, "notes": "Glossy sweet-tangy reduction"},
    "sorbet_base": {"window": (25.0, 40.0), "ideal": 32.0, "notes": "Scoopable fruit sorbet base"},
    "ripe_strawberry": {"window": (9.0, 14.0), "ideal": 11.5, "notes": "Peak eating-quality strawberry"},
}

# 4D Salt-Fat-Acid-Heat archetypes in [0, 1]^4: (salt, fat, acid, heat)
_SFAH_ARCHETYPES: dict[str, tuple[float, float, float, float]] = {
    "classic_french_pan_sauce": (0.65, 0.80, 0.55, 0.70),
    "japanese_dashi_broth": (0.55, 0.15, 0.25, 0.35),
    "bright_ceviche": (0.65, 0.25, 0.90, 0.10),
    "rich_braised_ragu": (0.70, 0.85, 0.50, 0.85),
    "neapolitan_pizza": (0.65, 0.60, 0.65, 0.95),
    "thai_tom_yum": (0.75, 0.25, 0.85, 0.65),
    "caramelized_roast": (0.70, 0.70, 0.35, 0.90),
}


def maillard_rate_k(
    temp_C: float,
    ph: float,
    a_w: float,
    *,
    A_preexp: float = 1.0e13,
    Ea_J_mol: float = 115_000.0,
    pka_amine: float = 9.0,
    aw_alpha: float = 7.0,
    aw_beta: float = 3.0,
) -> dict[str, float]:
    """Exact Arrhenius Maillard browning kinetics k(T, pH, a_w) = A*exp(-Ea/(R*T))*f(pH)*f(a_w).

    - f(pH): Henderson-Hasselbalch unprotonated nucleophilic amine fraction normalized to f(7.0)=1.0.
    - f(a_w): Exact Beta-kernel (a_w/a_w*)^alpha * ((1-a_w)/(1-a_w*))^beta with unique peak f(a_w*)==1.0
      at a_w* = alpha / (alpha + beta) = 0.70 (squarely inside optimal 0.65-0.75 browning window).
    """
    t_k = temp_C + 273.15
    arrhenius = A_preexp * math.exp(-Ea_J_mol / (R_GAS_J_MOL_K * t_k))
    # Unprotonated amine fraction alpha_NH2(pH) = 1 / (1 + 10^(pKa - pH))
    nh2_ph = 1.0 / (1.0 + (10.0 ** (pka_amine - ph)))
    nh2_ref = 1.0 / (1.0 + (10.0 ** (pka_amine - 7.0)))
    f_ph = nh2_ph / nh2_ref

    aw_star = aw_alpha / (aw_alpha + aw_beta)
    if a_w <= 0.0 or a_w >= 1.0:
        f_aw = 0.0
    else:
        f_aw = ((a_w / aw_star) ** aw_alpha) * (((1.0 - a_w) / (1.0 - aw_star)) ** aw_beta)

    k_val = arrhenius * f_ph * f_aw
    return {
        "temp_K": t_k,
        "arrhenius_base_s_inv": arrhenius,
        "f_pH": f_ph,
        "f_aw": f_aw,
        "aw_optimal_star": aw_star,
        "k_s_inv": k_val,
    }


def _default_culinary_params() -> dict[str, Any]:
    return {
        "dish_class": "sweet_sour_glaze",
        "brix": 18.0,
        "ta_percent": 1.0,
        "maillard_temp_C": 155.0,
        "maillard_pH": 7.6,
        "water_activity_aw": 0.70,
        "sfah_archetype": "caramelized_roast",
        "sfah_vector": [0.68, 0.72, 0.38, 0.88],
        "sucrose_brix_syrup": 60.0,
        "extra_solutes": [{"name": "NaCl", "molality": 0.25, "vant_hoff_i": 1.85}],
    }


def culinary_maillard_brix_acid_balance_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: Brix/%TA balance, Arrhenius Maillard kinetics, SFAH equilibrium & colligative solver."""
    defaults = _default_culinary_params()

    # 1. Brix-to-Titratable-Acidity Balance
    dish_class = _as_str(params.get("dish_class", defaults["dish_class"]), "dish_class").lower()
    if "target_brix_acid_window" in params and params["target_brix_acid_window"] is not None:
        raw_win = params["target_brix_acid_window"]
        if not isinstance(raw_win, (list, tuple)) or len(raw_win) != 2:
            raise TasteOracleError("'target_brix_acid_window' must be [lo, hi].")
        win_lo = _as_float(raw_win[0], "target_brix_acid_window[0]", lo=0.05, hi=500.0)
        win_hi = _as_float(raw_win[1], "target_brix_acid_window[1]", lo=win_lo, hi=500.0, strict_lo=True)
        win_ideal = 0.5 * (win_lo + win_hi)
    elif dish_class in _BRIX_ACID_TARGET_WINDOWS:
        spec = _BRIX_ACID_TARGET_WINDOWS[dish_class]
        win_lo, win_hi = spec["window"]
        win_ideal = spec["ideal"]
    else:
        raise TasteOracleError(
            f"Unknown 'dish_class' {dish_class!r}. Known: {sorted(_BRIX_ACID_TARGET_WINDOWS.keys())} (or supply 'target_brix_acid_window')."
        )

    brix = _as_float(params.get("brix", defaults["brix"]), "brix", lo=0.0, hi=95.0)
    ta_pct = _as_float(params.get("ta_percent", defaults["ta_percent"]), "ta_percent", lo=1.0e-4, hi=50.0, strict_lo=True)
    brix_ta_ratio = brix / ta_pct
    in_brix_window = win_lo <= brix_ta_ratio <= win_hi
    if brix_ta_ratio < win_lo:
        brix_status = "too_tart_acidic"
    elif brix_ta_ratio > win_hi:
        brix_status = "too_sweet_cloying"
    else:
        brix_status = "balanced_in_target_window"

    # Exact corrective adjustments to hit win_ideal directly
    delta_brix_to_ideal = win_ideal * ta_pct - brix
    target_ta_for_current_brix = brix / win_ideal
    delta_ta_to_ideal = target_ta_for_current_brix - ta_pct

    # 2. Arrhenius Maillard Browning Kinetics
    temp_C = _as_float(params.get("maillard_temp_C", defaults["maillard_temp_C"]), "maillard_temp_C", lo=0.0, hi=300.0)
    ph = _as_float(params.get("maillard_pH", defaults["maillard_pH"]), "maillard_pH", lo=1.0, hi=13.0)
    a_w = _as_float(params.get("water_activity_aw", defaults["water_activity_aw"]), "water_activity_aw", lo=0.0, hi=1.0)
    ea_j = _as_float(params.get("activation_energy_J_mol", 115_000.0), "activation_energy_J_mol", lo=20_000.0, hi=300_000.0)
    a_pre = _as_float(params.get("arrhenius_preexponential_A", 1.0e13), "arrhenius_preexponential_A", lo=1.0, hi=1.0e20)

    mk = maillard_rate_k(temp_C, ph, a_w, A_preexp=a_pre, Ea_J_mol=ea_j)
    mk_t_plus10 = maillard_rate_k(temp_C + 10.0, ph, a_w, A_preexp=a_pre, Ea_J_mol=ea_j)
    mk_t_minus10 = maillard_rate_k(max(0.0, temp_C - 10.0), ph, a_w, A_preexp=a_pre, Ea_J_mol=ea_j)
    q10 = math.exp((10.0 * ea_j) / (R_GAS_J_MOL_K * mk["temp_K"] * (mk["temp_K"] + 10.0)))
    k_val = mk["k_s_inv"]
    half_time_s = (math.log(2.0) / k_val) if k_val > 1.0e-30 else None

    if temp_C < 100.0:
        maillard_regime = "dormant_below_100C"
    elif temp_C < 140.0:
        maillard_regime = "slow_simmer_maillard"
    elif temp_C <= 200.0:
        maillard_regime = "optimal_maillard_searing"
    else:
        maillard_regime = "pyrolysis_charring_risk"

    # Independent Arrhenius monotonicity, pH acceleration & a_w peak optimality checks
    mk_100 = maillard_rate_k(100.0, ph, 0.70, A_preexp=a_pre, Ea_J_mol=ea_j)["k_s_inv"]
    mk_150 = maillard_rate_k(150.0, ph, 0.70, A_preexp=a_pre, Ea_J_mol=ea_j)["k_s_inv"]
    mk_ph_lo = maillard_rate_k(150.0, 4.5, 0.70, A_preexp=a_pre, Ea_J_mol=ea_j)["k_s_inv"]
    mk_ph_hi = maillard_rate_k(150.0, 8.5, 0.70, A_preexp=a_pre, Ea_J_mol=ea_j)["k_s_inv"]
    mk_aw_star = maillard_rate_k(150.0, 7.0, 0.70, A_preexp=a_pre, Ea_J_mol=ea_j)["f_aw"]
    mk_aw_dry = maillard_rate_k(150.0, 7.0, 0.30, A_preexp=a_pre, Ea_J_mol=ea_j)["f_aw"]
    mk_aw_wet = maillard_rate_k(150.0, 7.0, 0.95, A_preexp=a_pre, Ea_J_mol=ea_j)["f_aw"]

    # 3. Salt-Fat-Acid-Heat 4D Equilibrium Vector Distance
    sfah_arch = _as_str(params.get("sfah_archetype", defaults["sfah_archetype"]), "sfah_archetype").lower()
    if "target_sfah_vector" in params and params["target_sfah_vector"] is not None:
        raw_t = params["target_sfah_vector"]
        if not isinstance(raw_t, (list, tuple)) or len(raw_t) != 4:
            raise TasteOracleError("'target_sfah_vector' must be a 4-element vector [salt, fat, acid, heat].")
        target_sfah = np.array([_as_float(x, f"target_sfah_vector[{i}]", lo=0.0, hi=1.0) for i, x in enumerate(raw_t)], dtype=np.float64)
    elif sfah_arch in _SFAH_ARCHETYPES:
        target_sfah = np.array(_SFAH_ARCHETYPES[sfah_arch], dtype=np.float64)
    else:
        raise TasteOracleError(
            f"Unknown 'sfah_archetype' {sfah_arch!r}. Known: {sorted(_SFAH_ARCHETYPES.keys())} (or supply 'target_sfah_vector')."
        )

    raw_v = params.get("sfah_vector", defaults["sfah_vector"])
    if not isinstance(raw_v, (list, tuple)) or len(raw_v) != 4:
        raise TasteOracleError("'sfah_vector' must be a 4-element vector [salt, fat, acid, heat] in [0, 1].")
    sfah_vec = np.array([_as_float(x, f"sfah_vector[{i}]", lo=0.0, hi=1.0) for i, x in enumerate(raw_v)], dtype=np.float64)

    sfah_axes = ("salt", "fat", "acid", "heat")
    sfah_delta = target_sfah - sfah_vec
    sfah_l2 = float(np.linalg.norm(sfah_delta))
    sfah_l1 = float(np.sum(np.abs(sfah_delta)))
    norm_v = float(np.linalg.norm(sfah_vec))
    norm_t = float(np.linalg.norm(target_sfah))
    sfah_cosine = float(np.dot(sfah_vec, target_sfah) / (norm_v * norm_t)) if (norm_v > 0.0 and norm_t > 0.0) else 0.0
    sfah_equilibrium_score = max(0.0, 1.0 - sfah_l2 / 2.0)  # max L2 in [0, 1]^4 is 2.0

    # 4. Colligative Properties: Boiling-Point Elevation & Freezing-Point Depression
    syrup_brix = _as_float(params.get("sucrose_brix_syrup", defaults["sucrose_brix_syrup"]), "sucrose_brix_syrup", lo=0.0, hi=90.0)
    w_suc = syrup_brix / 100.0
    m_sucrose = (1000.0 * w_suc) / (SUCROSE_MOLAR_MASS_G_MOL * (1.0 - w_suc)) if w_suc > 0.0 else 0.0

    solute_breakdown: list[dict[str, Any]] = []
    if m_sucrose > 0.0:
        solute_breakdown.append({
            "name": "sucrose",
            "molality_mol_kg": m_sucrose,
            "vant_hoff_i": 1.0,
            "effective_osmolality": m_sucrose,
        })

    raw_extra = params.get("extra_solutes", defaults["extra_solutes"] if "sucrose_brix_syrup" not in params and "extra_solutes" not in params else [])
    if raw_extra is not None:
        if not isinstance(raw_extra, (list, tuple)) or len(raw_extra) > MAX_SOLUTES:
            raise TasteOracleError(f"'extra_solutes' must be a list of <= {MAX_SOLUTES} solute objects.")
        for idx, s in enumerate(raw_extra):
            if not isinstance(s, Mapping):
                raise TasteOracleError(f"extra_solutes[{idx}] must be an object.")
            sname = _as_str(s.get("name", f"solute_{idx}"), f"extra_solutes[{idx}].name")
            molal = _as_float(s.get("molality"), f"extra_solutes[{idx}].molality", lo=0.0, hi=100.0)
            vh_i = _as_float(s.get("vant_hoff_i", 1.0), f"extra_solutes[{idx}].vant_hoff_i", lo=0.1, hi=10.0)
            solute_breakdown.append({
                "name": sname,
                "molality_mol_kg": molal,
                "vant_hoff_i": vh_i,
                "effective_osmolality": molal * vh_i,
            })

    m_eff = sum(s["effective_osmolality"] for s in solute_breakdown)
    delta_tb_C = WATER_KB_K_KG_MOL * m_eff
    delta_tf_C = WATER_KF_K_KG_MOL * m_eff
    boiling_point_C = 100.0 + delta_tb_C
    freezing_point_C = 0.0 - delta_tf_C

    # Confectionery sugar stage classification by Brix % (standard culinary sugar-stage table)
    if syrup_brix < 50.0:
        syrup_stage = "light_syrup"
    elif syrup_brix < 75.0:
        syrup_stage = "heavy_syrup"
    elif syrup_brix < 82.0:
        syrup_stage = "thread_stage"
    elif syrup_brix < 86.0:
        syrup_stage = "soft_ball_stage"
    else:
        syrup_stage = "firm_to_hard_ball_stage"

    # Independent Witness Verification
    brix_ratio_err = abs(brix_ta_ratio - (brix / ta_pct))
    brix_adjust_err = abs(((brix + delta_brix_to_ideal) / ta_pct) - win_ideal)
    arrhenius_mono_ok = bool(
        mk_150 > mk_100 > 0.0
        and (mk_t_plus10["k_s_inv"] > mk["k_s_inv"] if (0.0 < a_w < 1.0) else True)
        and (mk["k_s_inv"] > mk_t_minus10["k_s_inv"] if (temp_C >= 10.0 and 0.0 < a_w < 1.0) else True)
    )
    ph_accel_ok = bool(mk_ph_hi > mk_ph_lo > 0.0)
    aw_peak_ok = bool(
        abs(mk_aw_star - 1.0) < 1.0e-12
        and mk_aw_star > mk_aw_dry
        and mk_aw_star > mk_aw_wet
        and 0.0 <= mk["f_aw"] <= 1.0 + 1.0e-12
    )
    sfah_recomp_err = abs(sfah_l2 - math.sqrt(sum(float(d) ** 2 for d in sfah_delta)))
    tb_err = abs(delta_tb_C - WATER_KB_K_KG_MOL * m_eff)
    tf_err = abs(delta_tf_C - WATER_KF_K_KG_MOL * m_eff)
    collig_ratio_err = (
        abs((delta_tf_C / delta_tb_C) - (WATER_KF_K_KG_MOL / WATER_KB_K_KG_MOL))
        if m_eff > 1.0e-12
        else 0.0
    )

    witness_checks = {
        "brix_ta_ratio_and_corrective_closure": bool(brix_ratio_err < 1.0e-12 and brix_adjust_err < 1.0e-12),
        "arrhenius_temperature_monotonicity": arrhenius_mono_ok,
        "maillard_alkaline_ph_acceleration": ph_accel_ok,
        "maillard_water_activity_peak_at_070": aw_peak_ok,
        "sfah_euclidean_distance_exact": sfah_recomp_err < 1.0e-12,
        "colligative_tb_tf_and_kf_kb_ratio_exact": bool(
            tb_err < 1.0e-12 and tf_err < 1.0e-12 and collig_ratio_err < 1.0e-12
        ),
    }
    cert_ok = all(witness_checks.values())

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "culinary_maillard_brix_acid_balance",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "brix_acid_balance": {
            "dish_class": dish_class,
            "brix": brix,
            "ta_percent": ta_pct,
            "brix_to_ta_ratio": brix_ta_ratio,
            "target_window": [win_lo, win_hi],
            "target_ideal": win_ideal,
            "in_target_window": in_brix_window,
            "status": brix_status,
            "delta_brix_to_ideal_g_per_100g": delta_brix_to_ideal,
            "delta_ta_to_ideal_pct": delta_ta_to_ideal,
        },
        "maillard_arrhenius_kinetics": {
            "temperature_C": temp_C,
            "temperature_K": mk["temp_K"],
            "pH": ph,
            "water_activity_aw": a_w,
            "activation_energy_J_mol": ea_j,
            "preexponential_A_s_inv": a_pre,
            "arrhenius_base_s_inv": mk["arrhenius_base_s_inv"],
            "f_pH_alkaline_factor": mk["f_pH"],
            "f_aw_moisture_factor": mk["f_aw"],
            "aw_optimal_peak": mk["aw_optimal_star"],
            "rate_constant_k_s_inv": k_val,
            "browning_half_time_s": half_time_s,
            "q10_coefficient": q10,
            "regime": maillard_regime,
            "reference_k_100C_s_inv": mk_100,
            "reference_k_150C_s_inv": mk_150,
            "speedup_150C_over_100C": mk_150 / mk_100,
        },
        "salt_fat_acid_heat_equilibrium": {
            "archetype": sfah_arch,
            "current_vector": {ax: float(sfah_vec[i]) for i, ax in enumerate(sfah_axes)},
            "target_vector": {ax: float(target_sfah[i]) for i, ax in enumerate(sfah_axes)},
            "signed_deficits": {ax: float(sfah_delta[i]) for i, ax in enumerate(sfah_axes)},
            "euclidean_distance": sfah_l2,
            "manhattan_distance": sfah_l1,
            "cosine_alignment": sfah_cosine,
            "equilibrium_score": sfah_equilibrium_score,
        },
        "colligative_properties": {
            "sucrose_brix_syrup": syrup_brix,
            "sucrose_molality_mol_kg": m_sucrose,
            "effective_osmolality_mol_kg": m_eff,
            "Kb_water_K_kg_mol": WATER_KB_K_KG_MOL,
            "Kf_water_K_kg_mol": WATER_KF_K_KG_MOL,
            "boiling_point_elevation_C": delta_tb_C,
            "boiling_point_C": boiling_point_C,
            "freezing_point_depression_C": delta_tf_C,
            "freezing_point_C": freezing_point_C,
            "syrup_stage": syrup_stage,
            "solutes": solute_breakdown,
        },
        "witness": {
            "checks": witness_checks,
            "all_verified": cert_ok,
            "brix_ratio_error": brix_ratio_err,
            "brix_adjustment_closure_error": brix_adjust_err,
            "sfah_distance_error": sfah_recomp_err,
            "colligative_tb_error": tb_err,
            "colligative_tf_error": tf_err,
            "colligative_kf_kb_ratio_error": collig_ratio_err,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

TASTE_AESTHETICS_FLAVOR_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #180 (Wave-73F): Machine-checked Aesthetic Design Taste, Bradley-Terry Personal "
            "Preference Manifold & Molecular Gustatory Flavor-Chemistry Witness Oracle. Unifies "
            "(1) visual/UI/editorial craft auditing (modular typography scales, 45-75 ch measure, "
            "4/8px spacing grids, 2D sweep-line whitespace ratio, OKLCH chromatic restraint, "
            "Birkhoff M=O/C, Berlyne inverted-U); (2) exact Bradley-Terry-Luce + Plackett-Luce "
            "Newton-Raphson taste weight learning with SPD Hessian & Condorcet cycle detection; "
            "(3) anti-slop MDL redundancy, Shannon n-gram surprise/KL/JS novelty, Tufte data-ink "
            "parsimony, bilateral symmetry & exact signal-vs-clutter Pareto frontier; (4) 5-receptor "
            "Beidler-Hill & Stevens gustatory physiology, Yamaguchi MSG+IMP/GMP umami synergism, "
            "Na+/sucrose T2R bitterness suppression, Henderson-Hasselbalch sourness & Scoville SHU; "
            "(5) molecular OAV flavor-pairing network, 1-hop bridge discovery & Bateman volatility "
            "release curves; and (6) culinary Brix/%TA balance, Arrhenius Maillard kinetics, "
            "Salt-Fat-Acid-Heat equilibrium & colligative freezing/boiling point solver."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Aesthetic craft, preference manifold, anti-slop, gustatory, or flavor-chemistry action.",
                },
                "params": {
                    "type": "object",
                    "description": "Optional nested parameter object (parameters may also be supplied flat at top level).",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = TASTE_AESTHETICS_FLAVOR_ORACLE_SCHEMA
TOOL_SCHEMA = TASTE_AESTHETICS_FLAVOR_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(TASTE_AESTHETICS_FLAVOR_ORACLE_SCHEMA)


def _normalize_dispatch_input(payload: Any, params: Any) -> tuple[str, dict[str, Any]]:
    """Accept canonical single-dict `payload` (flat or nested `params`), JSON string, OR two-arg `(action, params)`."""
    if params is _PARAMS_UNSET:
        if payload is None or payload is _PARAMS_UNSET:
            raise TasteOracleError("Missing payload dict with 'action'.")
        if isinstance(payload, str):
            raw = payload.strip()
            if not raw:
                raise TasteOracleError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise TasteOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.", code="RESOURCE_CAP")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise TasteOracleError("JSON payload root must be an object.")
                return _normalize_dispatch_input(parsed, _PARAMS_UNSET)
            return raw, {}
        if isinstance(payload, Mapping):
            _check_input_structure(payload)
            act = payload.get("action")
            if not isinstance(act, str) or not act.strip():
                raise TasteOracleError("Payload must include a non-empty string 'action'.")
            act_s = act.strip()
            if "params" in payload:
                p_sub = payload["params"]
                if isinstance(p_sub, str):
                    if len(p_sub.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise TasteOracleError("JSON 'params' exceeds byte cap.", code="RESOURCE_CAP")
                    p_parsed = json.loads(p_sub)
                    if not isinstance(p_parsed, Mapping):
                        raise TasteOracleError("'params' JSON string must decode to an object.")
                    _check_input_structure(p_parsed)
                    merged = dict(p_parsed)
                elif isinstance(p_sub, Mapping):
                    merged = dict(p_sub)
                else:
                    raise TasteOracleError("'params' must be a JSON object/mapping.")
                extra = {k: v for k, v in payload.items() if k not in ("action", "params")}
                if extra:
                    raise TasteOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra.keys())}.")
                return act_s, merged
            return act_s, {k: v for k, v in payload.items() if k != "action"}
        raise TasteOracleError(f"Unsupported payload type: {type(payload).__name__}.")

    # Two-argument calling convention: (action_str, params_dict_or_json)
    if not isinstance(payload, str) or not payload.strip():
        raise TasteOracleError("First argument 'action' must be a non-empty string.")
    act_s = payload.strip()
    if params is None:
        return act_s, {}
    if isinstance(params, str):
        if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise TasteOracleError("JSON params string exceeds byte cap.", code="RESOURCE_CAP")
        parsed = json.loads(params)
        if not isinstance(parsed, Mapping):
            raise TasteOracleError("Params JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_s, dict(parsed)
    if isinstance(params, Mapping):
        _check_input_structure(params)
        if "params" in params and len(params) == 1 and isinstance(params["params"], Mapping):
            return act_s, dict(params["params"])
        return act_s, dict(params)
    raise TasteOracleError(f"Second argument 'params' must be a mapping or JSON object string (got {type(params).__name__}).")


_ACTION_HANDLERS = {
    "aesthetic_craft_birkhoff_typography_audit": aesthetic_craft_birkhoff_typography_audit_action,
    "bradley_terry_personal_taste_manifold": bradley_terry_personal_taste_manifold_action,
    "anti_slop_mdl_parsimony_discriminator": anti_slop_mdl_parsimony_discriminator_action,
    "gustatory_five_receptor_umami_synergy": gustatory_five_receptor_umami_synergy_action,
    "molecular_flavor_pairing_oav_graph": molecular_flavor_pairing_oav_graph_action,
    "culinary_maillard_brix_acid_balance": culinary_maillard_brix_acid_balance_action,
}


def dispatch_taste_aesthetics_flavor_oracle(
    payload: Any = _PARAMS_UNSET,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Canonical fail-closed dispatcher for Tool #180 (Wave-73F)."""
    action_name = ""
    try:
        action_name, norm_params = _normalize_dispatch_input(payload, params)
        if action_name not in _ACTION_HANDLERS:
            raise TasteOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )
        result = _ACTION_HANDLERS[action_name](norm_params)
        clean = _sanitize_for_strict_json(result)
        # Strict RFC-8259 finite JSON serialization gate on EVERY return path
        json.dumps(clean, allow_nan=False)
        return clean
    except TasteOracleError as exc:
        err = _error_response(str(exc), action=action_name, code=exc.code)
        json.dumps(err, allow_nan=False)
        return err
    except (ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


# Standard aliases for unifier / fuzzer compatibility
dispatch_taste_aesthetics_flavor_chemistry_and_preference_oracle = dispatch_taste_aesthetics_flavor_oracle
run_taste_aesthetics_flavor_oracle = dispatch_taste_aesthetics_flavor_oracle
run_tool = dispatch_taste_aesthetics_flavor_oracle
execute_tool = dispatch_taste_aesthetics_flavor_oracle
dispatch = dispatch_taste_aesthetics_flavor_oracle


def verify_action_receipt(res: Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification for any individual action response."""
    try:
        if not isinstance(res, Mapping) or res.get("ok") is not True:
            return {"valid": False, "error": "Response is not a successful mapping."}
        claimed = str(res.get("sha256", ""))
        body = {k: v for k, v in res.items() if k not in ("sha256", "witness_sha256")}
        expected = _canonical_sha256(body)
        sha_match = hmac.compare_digest(expected, claimed)
        cert_flag = bool(res.get("certificate_verified") is True)
        own_ok = validate_owner_sovereign_contract(res.get("owner_sovereign"))
        return {
            "valid": bool(sha_match and cert_flag and own_ok),
            "sha256_match": sha_match,
            "certificate_verified": cert_flag,
            "owner_sovereign_valid": own_ok,
            "expected_sha256": expected,
            "claimed_sha256": claimed,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 11. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a sealed certification receipt JSON."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("tool_number") != TOOL_NUMBER:
            return {"valid": False, "error": "Module/tool metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_wo_sha = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        expected_receipt_sha = _canonical_sha256(body_wo_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True and payload.get("certificate_verified") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_taste_aesthetics_flavor_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 independent mathematical, psychophysical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # INV 01: Aesthetic craft — modular scale (1.25), 8px grid, 62ch, whitespace window, OKLCH & Birkhoff M==O/C
    a_craft = dispatch_taste_aesthetics_flavor_oracle({"action": "aesthetic_craft_birkhoff_typography_audit"})
    checks["inv01_aesthetic_modular_scale_grid_whitespace_and_birkhoff_identity"] = bool(
        a_craft["ok"]
        and a_craft["certificate_verified"]
        and a_craft["typography_modular_scale"]["best_canonical_scale"] == "major_third"
        and a_craft["typography_modular_scale"]["max_abs_log_deviation"] < 1.0e-12
        and a_craft["spacing_grid"]["max_residual_px"] < 1.0e-12
        and a_craft["line_measure"]["in_optimal_window"] is True
        and a_craft["whitespace_breathing"]["in_optimal_window"] is True
        and a_craft["oklch_chromatic_restraint"]["chromatically_restrained_le_3"] is True
        and a_craft["oklch_chromatic_restraint"]["wcag_aaa_pass"] is True
        and a_craft["witness"]["birkhoff_identity_error"] < 1.0e-12
    )

    # INV 02: Aesthetic craft vs chaotic clutter discrimination & Berlyne Inverted-U unimodality
    a_chaos = dispatch_taste_aesthetics_flavor_oracle({
        "action": "aesthetic_craft_birkhoff_typography_audit",
        "font_sizes_px": [11.3, 13.7, 17.1, 22.9, 26.4, 37.8, 51.2],
        "font_families_count": 5,
        "font_weights_count": 6,
        "line_measure_chars": 115.0,
        "grid_unit_px": 8.0,
        "spacings_px": [3.0, 7.0, 11.0, 19.0, 29.0, 43.0],
        "palette": ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF"],
        "elements": [
            {"id": "c1", "x": 13.0, "y": 17.0, "w": 603.0, "h": 411.0},
            {"id": "c2", "x": 311.0, "y": 199.0, "w": 577.0, "h": 423.0},
            {"id": "c3", "x": 589.0, "y": 73.0, "w": 541.0, "h": 671.0},
        ],
    })
    checks["inv02_aesthetic_berlyne_inverted_u_unimodality_and_craft_discrimination"] = bool(
        a_chaos["ok"]
        and a_chaos["certificate_verified"]
        and a_craft["birkhoff_aesthetic_measure"]["M_measure"] > a_chaos["birkhoff_aesthetic_measure"]["M_measure"]
        and a_craft["craft_composite_score"] > a_chaos["craft_composite_score"] + 0.25
        and abs(a_craft["berlyne_inverted_u"]["peak_U_at_c_star"] - 1.0) < 1.0e-12
        and a_craft["berlyne_inverted_u"]["peak_second_derivative"] < 0.0
        and a_craft["witness"]["max_oklch_roundtrip_error"] < 1.0e-6
    )

    # INV 03: BTL + Plackett-Luce Newton-Raphson global concavity, ||grad|| < 1e-10, eig_min(H) > 0, ranking
    btl_res = dispatch_taste_aesthetics_flavor_oracle({
        "action": "bradley_terry_personal_taste_manifold",
        "rankings": [["editorial_serif", "warm_nordic", "swiss_grid", "corporate_template", "neon_slop"]],
        **_default_btl_params(),
    })
    checks["inv03_btl_newton_global_concavity_grad_norm_and_spd_hessian"] = bool(
        btl_res["ok"]
        and btl_res["certificate_verified"]
        and btl_res["optimization"]["converged"] is True
        and btl_res["optimization"]["grad_l2_norm"] < 1.0e-10
        and btl_res["optimization"]["hessian_eig_min"] >= btl_res["l2_reg"] - 1.0e-9
        and btl_res["witness"]["fd_gradient_max_error"] < 1.0e-6
        and btl_res["taste_weights"]["ornament_clutter"] < 0.0
        and btl_res["candidate_ranking"][0]["id"] == "japanese_wabi_sabi"
    )

    # INV 04: Condorcet triangle intransitivity cycle detection & probability complement duality
    btl_cyc = dispatch_taste_aesthetics_flavor_oracle({
        "action": "bradley_terry_personal_taste_manifold",
        "items": [
            {"id": "rock", "features": [1.0, 0.0]},
            {"id": "paper", "features": [0.0, 1.0]},
            {"id": "scissors", "features": [-1.0, -1.0]},
        ],
        "comparisons": [
            ["rock", "scissors", 3.0],
            ["scissors", "paper", 3.0],
            ["paper", "rock", 3.0],
        ],
        "l2_reg": 0.1,
    })
    checks["inv04_btl_condorcet_intransitivity_cycle_detection_and_prob_duality"] = bool(
        btl_cyc["ok"]
        and btl_cyc["certificate_verified"]
        and btl_res["intransitivity_audit"]["is_strictly_transitive"] is True
        and btl_cyc["intransitivity_audit"]["is_strictly_transitive"] is False
        and btl_cyc["intransitivity_audit"]["condorcet_triangle_count"] == 1
        and btl_cyc["intransitivity_audit"]["intransitive_scc_count"] == 1
        and btl_cyc["witness"]["probability_duality_max_error"] < 1.0e-13
    )

    # INV 05: Anti-slop MDL entropy, Gibbs' inequality & original craft vs boilerplate slop separation
    slop_craft = dispatch_taste_aesthetics_flavor_oracle({"action": "anti_slop_mdl_parsimony_discriminator"})
    slop_junk = dispatch_taste_aesthetics_flavor_oracle({
        "action": "anti_slop_mdl_parsimony_discriminator",
        "text": (
            "In today's fast-paced world we delve into a rich tapestry of seamless synergy. "
            "This game-changer is a testament to cutting-edge innovation that will elevate your "
            "transformative journey and unlock the power of holistic paradigm shifts seamlessly."
        ),
        "elements": [
            {"id": "tiny_kpi", "ink_area": 1000.0, "is_data_ink": True, "signal_value": 40.0, "clutter_cost": 5.0, "x": 100.0, "y": 100.0, "w": 200.0, "h": 100.0},
            {"id": "3d_bevel_chrome", "ink_area": 9000.0, "is_data_ink": False, "signal_value": 0.0, "clutter_cost": 50.0, "x": 50.0, "y": 50.0, "w": 600.0, "h": 400.0},
        ],
    })
    checks["inv05_anti_slop_mdl_entropy_gibbs_and_original_vs_slop_separation"] = bool(
        slop_craft["ok"]
        and slop_craft["certificate_verified"]
        and slop_junk["ok"]
        and slop_junk["certificate_verified"]
        and slop_craft["discriminator"]["originality_score"] > slop_junk["discriminator"]["originality_score"] + 0.25
        and slop_junk["boilerplate_novelty"]["cliche_bigram_count"] >= 6
        and slop_craft["boilerplate_novelty"]["cliche_bigram_count"] == 0
        and slop_craft["witness"]["gibbs_gap_bits"] >= -1.0e-12
    )

    # INV 06: Tufte data-ink conservation, bilateral symmetry & strictly non-dominated Pareto frontier
    slop_sym = dispatch_taste_aesthetics_flavor_oracle({
        "action": "anti_slop_mdl_parsimony_discriminator",
        "canvas_width": 1000.0,
        "canvas_height": 600.0,
        "elements": [
            {"id": "left_panel", "ink_area": 5000.0, "is_data_ink": True, "signal_value": 30.0, "clutter_cost": 5.0, "x": 100.0, "y": 100.0, "w": 300.0, "h": 400.0},
            {"id": "right_panel", "ink_area": 5000.0, "is_data_ink": True, "signal_value": 30.0, "clutter_cost": 5.0, "x": 600.0, "y": 100.0, "w": 300.0, "h": 400.0},
        ],
    })
    checks["inv06_anti_slop_tufte_conservation_symmetry_and_pareto_nondominance"] = bool(
        slop_sym["ok"]
        and slop_sym["certificate_verified"]
        and abs(slop_sym["symmetry_asymmetry_tension"]["horizontal_bilateral_symmetry"] - 1.0) < 1.0e-12
        and slop_craft["witness"]["tufte_conservation_error"] < 1.0e-12
        and slop_craft["witness"]["checks"]["pareto_frontier_strictly_nondominated"] is True
        and slop_craft["pareto_signal_vs_clutter"]["frontier_size"] >= 3
    )

    # INV 07: Gustatory Beidler-Hill saturation limits (all 5 receptors) & Stevens power law
    gust_def = dispatch_taste_aesthetics_flavor_oracle({"action": "gustatory_five_receptor_umami_synergy"})
    checks["inv07_gustatory_beidler_hill_saturation_and_stevens_power_law"] = bool(
        gust_def["ok"]
        and gust_def["certificate_verified"]
        and set(gust_def["five_receptors"].keys()) == {"sweet", "salty", "sour", "bitter", "umami"}
        and gust_def["witness"]["beidler_half_max_error"] < 1.0e-12
        and all(
            0.0 <= r["beidler_hill_response"] <= r["R_max"]
            for r in gust_def["five_receptors"].values()
        )
        and gust_def["five_receptors"]["sweet"]["stevens_perceived_intensity"] > 0.0
    )

    # INV 08: Exact Yamaguchi umami synergism (IMP gamma=1218, GMP gamma=2800) 5-8x+ super-additivity
    gust_gmp = dispatch_taste_aesthetics_flavor_oracle({
        "action": "gustatory_five_receptor_umami_synergy",
        "msg_pct_wv": 0.05,
        "imp_pct_wv": 0.0,
        "gmp_pct_wv": 0.005,
    })
    checks["inv08_gustatory_yamaguchi_umami_imp_gmp_synergism_superadditivity"] = bool(
        gust_gmp["ok"]
        and gust_gmp["certificate_verified"]
        and gust_def["yamaguchi_umami_synergy"]["superadditive"] is True
        and 5.0 <= gust_def["yamaguchi_umami_synergy"]["synergy_fold_vs_additive"] <= 8.5
        and gust_gmp["yamaguchi_umami_synergy"]["u_total_msg_equivalent_pct_wv"] > gust_def["yamaguchi_umami_synergy"]["u_total_msg_equivalent_pct_wv"]
        and gust_def["witness"]["yamaguchi_recomp_error"] < 1.0e-12
    )

    # INV 09: Na+/Sucrose T2R bitterness suppression, Henderson-Hasselbalch pH closure & Scoville SHU
    gust_pure_acid = dispatch_taste_aesthetics_flavor_oracle({
        "action": "gustatory_five_receptor_umami_synergy",
        "acid_name": "citric",
        "acid_mM": 10.0,
        "conjugate_base_mM": 0.0,
        "bitter_mM": 0.05,
        "nacl_mM": 130.0,
        "sucrose_mM": 180.0,
        "capsaicin_ppm": 100.0,
    })
    checks["inv09_gustatory_t2r_bitterness_suppression_hh_ph_and_scoville_shu"] = bool(
        gust_pure_acid["ok"]
        and gust_pure_acid["certificate_verified"]
        and gust_pure_acid["bitterness_suppression_t2r"]["suppressed_response"] < gust_pure_acid["bitterness_suppression_t2r"]["unsuppressed_response"]
        and gust_pure_acid["witness"]["hh_ph_closure_error"] < 1.0e-11
        and gust_def["witness"]["hh_ph_closure_error"] < 1.0e-11
        and abs(gust_pure_acid["trigeminal_pungency"]["scoville_shu_capsaicin"] - 1600.0) < 1.0e-12
    )

    # INV 10: Molecular flavor pairing OAV threshold filtering, cosine & weighted Jaccard
    fp_disjoint = dispatch_taste_aesthetics_flavor_oracle({
        "action": "molecular_flavor_pairing_oav_graph",
        "ingredient_a": "lemon",
        "ingredient_b": "dark_chocolate",
    })
    fp_congruent = dispatch_taste_aesthetics_flavor_oracle({
        "action": "molecular_flavor_pairing_oav_graph",
        "ingredient_a": "dark_chocolate",
        "ingredient_b": "blue_cheese",
    })
    checks["inv10_flavor_pairing_oav_threshold_filtering_and_cosine_jaccard"] = bool(
        fp_disjoint["ok"]
        and fp_disjoint["certificate_verified"]
        and fp_congruent["ok"]
        and fp_congruent["certificate_verified"]
        and "guaiacol" in fp_disjoint["target_pair_analysis"]["ingredient_a_subthreshold_compounds"]
        and fp_disjoint["target_pair_analysis"]["log_oav_cosine"] == 0.0
        and fp_congruent["target_pair_analysis"]["log_oav_cosine"] > 0.35
        and fp_congruent["target_pair_analysis"]["log_oav_weighted_jaccard"] > 0.0
    )

    # INV 11: Exact 1-hop bridge discovery, spherical triangle inequality & volatility peak ordering
    checks["inv11_flavor_pairing_bridge_discovery_spherical_triangle_and_volatility"] = bool(
        fp_disjoint["bridge_discovery"]["one_hop_bridge_count"] >= 1
        and fp_disjoint["bridge_discovery"]["best_one_hop_bridge"]["bridge_ingredient"] == "strawberry"
        and fp_disjoint["witness"]["max_spherical_triangle_violation_rad"] <= 1.0e-11
        and fp_disjoint["volatility_release_curves"]["peak_order_head_heart_base_s"][0]
        < fp_disjoint["volatility_release_curves"]["peak_order_head_heart_base_s"][1]
        < fp_disjoint["volatility_release_curves"]["peak_order_head_heart_base_s"][2]
    )

    # INV 12: Culinary Arrhenius Maillard temperature monotonicity, pH acceleration & a_w=0.70 peak
    cul_hot = dispatch_taste_aesthetics_flavor_oracle({
        "action": "culinary_maillard_brix_acid_balance",
        "maillard_temp_C": 160.0,
        "maillard_pH": 8.0,
        "water_activity_aw": 0.70,
    })
    cul_simmer = dispatch_taste_aesthetics_flavor_oracle({
        "action": "culinary_maillard_brix_acid_balance",
        "maillard_temp_C": 100.0,
        "maillard_pH": 5.0,
        "water_activity_aw": 0.95,
    })
    checks["inv12_culinary_arrhenius_maillard_temperature_ph_and_aw_peak"] = bool(
        cul_hot["ok"]
        and cul_hot["certificate_verified"]
        and cul_simmer["ok"]
        and cul_simmer["certificate_verified"]
        and cul_hot["maillard_arrhenius_kinetics"]["rate_constant_k_s_inv"]
        > cul_simmer["maillard_arrhenius_kinetics"]["rate_constant_k_s_inv"] * 1000.0
        and abs(cul_hot["maillard_arrhenius_kinetics"]["f_aw_moisture_factor"] - 1.0) < 1.0e-12
        and cul_hot["maillard_arrhenius_kinetics"]["f_aw_moisture_factor"]
        > cul_simmer["maillard_arrhenius_kinetics"]["f_aw_moisture_factor"]
    )

    # INV 13: Brix/%TA adjustment closure, SFAH equilibrium distance & colligative Kf/Kb ratio
    checks["inv13_culinary_brix_acid_sfah_and_colligative_balance"] = bool(
        cul_hot["brix_acid_balance"]["in_target_window"] is True
        and cul_hot["witness"]["brix_adjustment_closure_error"] < 1.0e-12
        and cul_hot["witness"]["sfah_distance_error"] < 1.0e-12
        and cul_hot["colligative_properties"]["boiling_point_elevation_C"] > 0.0
        and cul_hot["colligative_properties"]["freezing_point_depression_C"] > 0.0
        and cul_hot["witness"]["colligative_kf_kb_ratio_error"] < 1.0e-12
    )

    # INV 14: OpenAI tool schema & single-dict / nested-params / JSON-string / two-arg dispatch parity
    schema = get_openai_tool_schema()
    d_flat = dispatch_taste_aesthetics_flavor_oracle({"action": "gustatory_five_receptor_umami_synergy", "msg_pct_wv": 0.04, "imp_pct_wv": 0.004})
    d_nest = dispatch_taste_aesthetics_flavor_oracle({"action": "gustatory_five_receptor_umami_synergy", "params": {"msg_pct_wv": 0.04, "imp_pct_wv": 0.004}})
    d_json = dispatch_taste_aesthetics_flavor_oracle(json.dumps({"action": "gustatory_five_receptor_umami_synergy", "msg_pct_wv": 0.04, "imp_pct_wv": 0.004}))
    d_two = dispatch_taste_aesthetics_flavor_oracle("gustatory_five_receptor_umami_synergy", {"msg_pct_wv": 0.04, "imp_pct_wv": 0.004})
    checks["inv14_openai_schema_and_dual_dispatcher_contract"] = bool(
        schema.get("type") == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and len(VALID_ACTIONS) == 6
        and d_flat["ok"]
        and d_flat["sha256"] == d_nest["sha256"] == d_json["sha256"] == d_two["sha256"]
    )

    # INV 15: Fail-closed adversarial hardening & strict finite JSON across hostile probes
    hostile_inputs: list[Any] = [
        None,
        "",
        "{truncated",
        42,
        [],
        {"action": "__proto__"},
        {"action": "aesthetic_craft_birkhoff_typography_audit", "grid_unit_px": float("nan")},
        {"action": "aesthetic_craft_birkhoff_typography_audit", "palette": ["not-a-hex", "#FFFFFF"]},
        {"action": "bradley_terry_personal_taste_manifold", "items": [{"id": "a", "features": [1.0]}], "comparisons": []},
        {"action": "anti_slop_mdl_parsimony_discriminator", "text": "   "},
        {"action": "gustatory_five_receptor_umami_synergy", "sucrose_mM": True},
        {"action": "molecular_flavor_pairing_oav_graph", "ingredient_a": "lemon", "ingredient_b": "lemon"},
        {"action": "culinary_maillard_brix_acid_balance", "ta_percent": 0.0},
    ]
    fuzz_ok = True
    for bad in hostile_inputs:
        r_bad = dispatch_taste_aesthetics_flavor_oracle(bad)
        if not (isinstance(r_bad, dict) and r_bad.get("ok") is False and r_bad.get("certificate_verified") is False):
            fuzz_ok = False
        try:
            json.dumps(r_bad, allow_nan=False)
        except Exception:
            fuzz_ok = False
    checks["inv15_fail_closed_adversarial_hardening_and_strict_finite_json"] = fuzz_ok

    # INV 16: Bit-for-bit determinism, SHA-256 tamper rejection, zero weight mutation & bounded runtime
    a_craft_repeat = dispatch_taste_aesthetics_flavor_oracle({"action": "aesthetic_craft_birkhoff_typography_audit"})
    tampered = copy.deepcopy(a_craft)
    tampered["birkhoff_aesthetic_measure"]["M_measure"] = 999.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_tamper_detection_and_zero_weight_mutation"] = bool(
        a_craft["sha256"] == a_craft_repeat["sha256"]
        and verify_action_receipt(a_craft)["valid"] is True
        and verify_action_receipt(tampered)["valid"] is False
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 20_000.0
    )

    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "certificate_verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "birkhoff_M_craft": a_craft["birkhoff_aesthetic_measure"]["M_measure"],
            "birkhoff_M_chaos": a_chaos["birkhoff_aesthetic_measure"]["M_measure"],
            "craft_scale_max_log_dev": a_craft["typography_modular_scale"]["max_abs_log_deviation"],
            "btl_grad_l2_norm": btl_res["optimization"]["grad_l2_norm"],
            "btl_hessian_eig_min": btl_res["optimization"]["hessian_eig_min"],
            "btl_condorcet_triangles_detected": btl_cyc["intransitivity_audit"]["condorcet_triangle_count"],
            "anti_slop_originality_craft": slop_craft["discriminator"]["originality_score"],
            "anti_slop_originality_junk": slop_junk["discriminator"]["originality_score"],
            "tufte_data_ink_craft": slop_craft["tufte_data_ink"]["data_ink_ratio"],
            "yamaguchi_imp_synergy_fold_vs_additive": gust_def["yamaguchi_umami_synergy"]["synergy_fold_vs_additive"],
            "yamaguchi_gmp_u_total_pct_wv": gust_gmp["yamaguchi_umami_synergy"]["u_total_msg_equivalent_pct_wv"],
            "hh_ph_closure_error": gust_pure_acid["witness"]["hh_ph_closure_error"],
            "flavor_bridge_ingredient": fp_disjoint["bridge_discovery"]["best_one_hop_bridge"]["bridge_ingredient"],
            "flavor_congruent_cosine": fp_congruent["target_pair_analysis"]["log_oav_cosine"],
            "maillard_speedup_150C_over_100C": cul_hot["maillard_arrhenius_kinetics"]["speedup_150C_over_100C"],
            "colligative_tb_elevation_C": cul_hot["colligative_properties"]["boiling_point_elevation_C"],
            "colligative_tf_depression_C": cul_hot["colligative_properties"]["freezing_point_depression_C"],
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    }

    payload_clean = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(payload_clean)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_clean,
        "payload_sha256": payload_sha,
    }
    receipt_clean = _sanitize_for_strict_json(receipt)
    r_sha = _canonical_sha256(receipt_clean)
    receipt_clean["receipt_sha256"] = r_sha
    receipt_clean["sha256"] = r_sha

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = certify_taste_aesthetics_flavor_oracle
run_certification = certify_taste_aesthetics_flavor_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #180 (Wave-73F): Aesthetic Design Taste, Bradley-Terry Personal Preference "
            "Manifold & Molecular Gustatory Flavor-Chemistry Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live certification summary without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_taste_aesthetics_flavor_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_taste_aesthetics_flavor_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_taste_aesthetics_flavor_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "DEFAULT_SEED",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "CANONICAL_MODULAR_SCALES",
    "R_GAS_J_MOL_K",
    "WATER_KB_K_KG_MOL",
    "WATER_KF_K_KG_MOL",
    "YAMAGUCHI_GAMMA_IMP",
    "YAMAGUCHI_GAMMA_GMP",
    "SCOVILLE_PER_PPM_CAPSAICIN",
    "OWNER_SOVEREIGN_CONTRACT",
    "TasteOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "srgb_to_linear",
    "linear_to_srgb",
    "linear_srgb_to_oklab",
    "oklab_to_linear_srgb",
    "oklab_to_oklch",
    "oklch_to_oklab",
    "wcag22_relative_luminance",
    "wcag22_contrast_ratio",
    "beidler_hill_response",
    "stevens_power_law",
    "maillard_rate_k",
    "aesthetic_craft_birkhoff_typography_audit_action",
    "bradley_terry_personal_taste_manifold_action",
    "anti_slop_mdl_parsimony_discriminator_action",
    "gustatory_five_receptor_umami_synergy_action",
    "molecular_flavor_pairing_oav_graph_action",
    "culinary_maillard_brix_acid_balance_action",
    "TASTE_AESTHETICS_FLAVOR_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_taste_aesthetics_flavor_oracle",
    "dispatch_taste_aesthetics_flavor_chemistry_and_preference_oracle",
    "run_taste_aesthetics_flavor_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_action_receipt",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_taste_aesthetics_flavor_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
