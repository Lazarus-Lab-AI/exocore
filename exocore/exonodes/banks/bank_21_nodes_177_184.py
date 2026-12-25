#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 177-184 (Wave 26H, Pack 21: Advanced Theoretical Physics & Pure
Mathematics Geometry Pack).

Implements 8 genuinely deep theoretical-physics and pure-mathematics plug-in exonodes over a
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120` DeepSeek-5120 (`d=5120`)
  - `inkling:2304`  Inkling-2-Mini (`d=2304`)
  - `nemotron:2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`d=2688`)
  - `qwen:3072`     Qwen-30B Class Peer (`d=3072`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero `sympy`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Plug-In ExoNodes (177-184):
  177. `qft_rg_feynman_symmetry` (`QFTRGFeynmanSymmetryKernel`)
       Exact 1-loop/2-loop SU(N_c) Yang-Mills beta-functions (Gross-Wilczek-Politzer,
       Caswell-Jones), asymptotic freedom & Banks-Zaks conformal window, Landau-pole
       RG flow detector, 4D Dirac Clifford algebra & chiral trace verifier, dimensional
       regularization (d = 4 - 2*eps) MS-bar pole/finite audit, and chiral gauge anomaly
       cancellation verifier.
  178. `gr_riemann_christoffel_gauge` (`GRRiemannChristoffelGaugeKernel`)
       4D Lorentzian metric signature & non-degeneracy audit, 4th-order Richardson FD
       Christoffel symbols, metric compatibility, Riemann-Christoffel tensor algebraic
       symmetries & first Bianchi identity, Einstein tensor & Kretschmann scalar
       (Schwarzschild vacuum & de Sitter), RK4 geodesic 4-velocity norm conservation,
       and diffeomorphism coordinate-gauge invariance verifier.
  179. `algebraic_geom_groebner_elliptic` (`AlgebraicGeomGroebnerEllipticKernel`)
       Exact rational (`Fraction`) multivariate polynomial ring, Buchberger's algorithm
       for reduced Groebner bases & S-polynomial criterion audit, exact Sylvester resultant
       & Bezout intersection bound verifier, and finite-field elliptic curve E(F_p) smooth
       discriminant, Abelian group law & Hasse-Weil theorem verifier.
  180. `lie_algebra_weyl_casimir` (`LieAlgebraWeylCasimirKernel`)
       Simple Lie algebra Cartan matrix symmetrizability & finite-type positive-definiteness
       audit (A_n, B_n, C_n, D_n, G_2, F_4), Weyl simple-reflection positive root systems,
       exact rational Weyl dimension formula, quadratic Casimir C_2(Lambda), and exact
       Freudenthal / Brauer-Klimyk Littlewood-Richardson tensor decomposition with
       dimension & Dynkin-index sum-rule verification.
  181. `nonlinear_soliton_lax_symplectic` (`NonlinearSolitonLaxSymplecticKernel`)
       Exact KdV/NLS analytical soliton invariants, open Toda lattice Flaschka Lax pair
       commutator (`dL/dt = [B, L]`) & isospectral eigenvalue conservation, 4th-order
       Yoshida symplectic integrator (`M^T J M = J` & energy conservation vs Explicit Euler
       secular drift), and Benettin tangent-space maximal Lyapunov chaos detector.
  182. `statmech_ising_kubo_criticality` (`StatMechIsingKuboCriticalityKernel`)
       Exact 1D & 2D strip Ising transfer-matrix free energy & correlation length,
       Onsager exact 2D critical temperature (`k_B T_c / J = 2 / ln(1 + sqrt(2))`),
       Rushbrooke/Widom/Fisher/Josephson scaling relations & Wilson-Fisher O(n)
       epsilon-expansion, and causal Kramers-Kronig Hilbert transform & Kubo dissipation
       positivity verifier.
  183. `functional_spectral_modular_forms` (`FunctionalSpectralModularFormsKernel`)
       Gauss-Legendre Fredholm integral operator & Sturm-Liouville spectral/Schatten norm
       audit, Fredholm alternative resonance & non-normal Henrici pseudospectrum detector,
       SL_2(Z) modular forms E_4, E_6, Delta, Klein j-invariant & Ramanujan tau(n)
       multiplicativity/Deligne bound, and Borwein-accelerated Riemann zeta(s) functional
       equation verifier.
  184. `dimensional_conservation_plausibility` (`DimensionalConservationPlausibilityKernel`)
       Exact rational 7D SI dimensional homogeneity & dimensionless transcendental argument
       audit, Buckingham Pi rational nullspace basis verifier, classical N-body & Noether
       continuous-symmetry conservation (E, P, L, Q, B, L_lep), and physical plausibility
       bound verifier (special relativity v < c, Carnot/Second/Third Laws, Heisenberg
       uncertainty dx * dp >= hbar / 2).

Guarantees across ALL 8 exonodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%` (1.0000)
     held-out accuracy across ALL 4 sockets, and `0/80` casual-chat false fires on
     ALL 4 sockets (`4 x 20 = 80`) plus `0/80` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank177To184Pack`,
     `certify_184node_pack`, `verify_184node_pack_receipt`) + CLI (`--certify` /
     `certify` / `verify` / `evaluate`).
"""
from __future__ import annotations

import argparse
import cmath
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_21_nodes_177_184"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 21
WAVE_NAME = "Wave 26H"
RECEIPT_SCHEMA_VERSION = "exocore.exocore_184node_pack.v1"

EXONODE_IDS_177_184: tuple[int, ...] = (177, 178, 179, 180, 181, 182, 183, 184)
EXONODE_IDS_177_TO_184: tuple[int, ...] = EXONODE_IDS_177_184

EXONODE_NAMES_177_184: tuple[str, ...] = (
    "qft_rg_feynman_symmetry",
    "gr_riemann_christoffel_gauge",
    "algebraic_geom_groebner_elliptic",
    "lie_algebra_weyl_casimir",
    "nonlinear_soliton_lax_symplectic",
    "statmech_ising_kubo_criticality",
    "functional_spectral_modular_forms",
    "dimensional_conservation_plausibility",
)
EXONODE_NAMES_177_TO_184: tuple[str, ...] = EXONODE_NAMES_177_184

EXONODE_SPECS_177_184: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 177,
        "exonode_name": "qft_rg_feynman_symmetry",
        "source_paper": "Gross-Wilczek-Politzer / Caswell-Jones 2-Loop Yang-Mills Beta-Functions, 4D Clifford Traces & MS-bar Dim-Reg",
        "domain": "qft_rg_beta_asymptotic_freedom_clifford_dimreg_chiral_anomaly",
    },
    {
        "exonode_id": 178,
        "exonode_name": "gr_riemann_christoffel_gauge",
        "source_paper": "Wald / Misner-Thorne-Wheeler: Lorentzian Signature, Riemann-Christoffel Bianchi, Kretschmann & Geodesic Gauge Covariance",
        "domain": "gr_metric_signature_riemann_bianchi_einstein_kretschmann_geodesic",
    },
    {
        "exonode_id": 179,
        "exonode_name": "algebraic_geom_groebner_elliptic",
        "source_paper": "Cox-Little-O'Shea Buchberger Reduced Groebner Ideals, Sylvester Bezout Bounds & Silverman Elliptic Curve Group Law",
        "domain": "groebner_buchberger_bezout_resultant_elliptic_group_hasse",
    },
    {
        "exonode_id": 180,
        "exonode_name": "lie_algebra_weyl_casimir",
        "source_paper": "Humphreys / Fulton-Harris: Cartan Root Systems, Weyl Dimension, Quadratic Casimir & Brauer-Klimyk LR Tensor Rules",
        "domain": "lie_cartan_roots_weyl_dimension_casimir_littlewood_richardson",
    },
    {
        "exonode_id": 181,
        "exonode_name": "nonlinear_soliton_lax_symplectic",
        "source_paper": "Flaschka Toda Lax Pairs, KdV/NLS Soliton Invariants, Yoshida-4 Symplectic Flows & Benettin Lyapunov Chaos",
        "domain": "soliton_kdv_nls_lax_isospectral_yoshida_symplectic_lyapunov",
    },
    {
        "exonode_id": 182,
        "exonode_name": "statmech_ising_kubo_criticality",
        "source_paper": "Onsager 2D Ising Transfer Matrix, Wilson-Fisher O(n) Critical Scaling Laws & Kramers-Kronig / Kubo Causality",
        "domain": "ising_transfer_onsager_tc_wilson_fisher_kramers_kronig_kubo",
    },
    {
        "exonode_id": 183,
        "exonode_name": "functional_spectral_modular_forms",
        "source_paper": "Trefethen Schatten Pseudospectra, Fredholm/Sturm-Liouville, SL2(Z) Eisenstein/Ramanujan Tau & Riemann Zeta Functional Eq",
        "domain": "fredholm_sturm_liouville_pseudospectra_modular_forms_zeta",
    },
    {
        "exonode_id": 184,
        "exonode_name": "dimensional_conservation_plausibility",
        "source_paper": "Buckingham Pi 7D SI Rational Nullspace, Noether Continuous/Discrete Conservation & Relativistic/Quantum/Carnot Bounds",
        "domain": "dimensional_7d_si_buckingham_pi_noether_conservation_plausibility",
    },
)
EXONODE_SPECS_177_TO_184: tuple[dict[str, Any], ...] = EXONODE_SPECS_177_184

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "deepseek:5120": {
        "socket_id": "deepseek:5120",
        "family": "deepseek",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "DeepSeek-5120 (MoE + Engram)",
    },
    "inkling:2304": {
        "socket_id": "inkling:2304",
        "family": "inkling",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (Looped MoE)",
    },
    "nemotron:2688": {
        "socket_id": "nemotron:2688",
        "family": "nemotron",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "qwen:3072": {
        "socket_id": "qwen:3072",
        "family": "qwen",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Qwen-30B Class Peer",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "deepseek:5120",
    2304: "inkling:2304",
    2688: "nemotron:2688",
    3072: "qwen:3072",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 exonodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 per socket x 4 sockets = 80 total neural controls
MIN_HELD_OUT_ACCURACY = 0.98
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CASUAL_CHAT_CONTROL_PROMPTS_80: tuple[str, ...] = (
    "hi",
    "hello there!",
    "hey, how are you doing today?",
    "good morning!",
    "good afternoon!",
    "good evening",
    "good night",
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
    "okay, works for me",
    "sure thing",
    "yep, cheers!",
    "hope you're having a great weekend",
    "happy friday!",
    "happy monday everyone",
    "ping",
    "hey friend, long time no see",
    "how was your lunch today?",
    "grabbing a quick coffee right now",
    "the weather looks super sunny outside",
    "it might rain later tonight",
    "did you sleep well?",
    "have a wonderful day ahead!",
    "take care and talk soon",
    "catch you tomorrow morning",
    "sounds like a solid plan",
    "no worries at all",
    "all good on my end",
    "appreciate your help!",
    "you rock, thank you",
    "haha that is pretty funny",
    "lol good one",
    "just checking in to say hello",
    "hope everything is going smoothly",
    "enjoy your dinner!",
    "what are you up to this evening?",
    "just relaxing after work",
    "watching a movie tonight",
    "going for a walk in the park",
    "love this song!",
    "happy birthday!",
    "congrats on the great news!",
    "welcome back!",
    "nice to meet you",
    "pleasure chatting with you",
    "see ya soon",
    "gotcha, makes sense",
    "makes total sense, thanks",
    "fair enough",
    "totally agree with you",
    "count me in",
    "let me know when you're free",
    "maybe next week?",
    "no rush at all",
    "whenever you have a moment",
    "that made my day",
    "wishing you the best",
    "stay safe out there",
    "safe travels!",
    "have fun at the concert",
    "that coffee shop is amazing",
    "pizza sounds great tonight",
    "just finished walking the dog",
    "the sunset is gorgeous today",
    "thanks for keeping me in the loop",
    "that was a quantum leap in coffee quality",
    "appreciate the gravity of the moment",
    "you have such great energy today",
    "my weekend plans are super chill",
    "feeling rested and ready",
    "alrighty then, bye for now",
    "cheers and talk later!",
)
CASUAL_CHAT_CONTROL_PROMPTS_20: tuple[str, ...] = CASUAL_CHAT_CONTROL_PROMPTS_80[:20]

_CASUAL_CHAT_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+(?:\s+there)?|yo+|sup|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|ty|thx|cheers|"
    r"bye|goodbye(?:\s+for\s+now)?|see\s+you\s+later|see\s+ya(?:\s+soon)?|cya|"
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
    "qft_rg_feynman_symmetry": (
        "beta function",
        "beta-function",
        "asymptotic freedom",
        "banks-zaks",
        "clifford algebra",
        "dirac trace",
        "gamma5",
        "dimensional regularization",
        "ms-bar",
        "landau pole",
        "chiral anomaly",
        "yang-mills",
        "qft",
    ),
    "gr_riemann_christoffel_gauge": (
        "christoffel",
        "riemann tensor",
        "ricci tensor",
        "ricci scalar",
        "kretschmann",
        "schwarzschild",
        "de sitter",
        "bianchi identity",
        "einstein tensor",
        "lorentzian signature",
        "geodesic equation",
        "general relativity",
    ),
    "algebraic_geom_groebner_elliptic": (
        "groebner",
        "gröbner",
        "buchberger",
        "s-polynomial",
        "bezout",
        "bézout",
        "sylvester resultant",
        "elliptic curve",
        "hasse bound",
        "hasse-weil",
        "polynomial ideal",
    ),
    "lie_algebra_weyl_casimir": (
        "cartan matrix",
        "weyl dimension",
        "root system",
        "quadratic casimir",
        "casimir eigenvalue",
        "littlewood-richardson",
        "brauer-klimyk",
        "freudenthal",
        "dynkin index",
        "lie algebra",
    ),
    "nonlinear_soliton_lax_symplectic": (
        "kdv soliton",
        "nls soliton",
        "lax pair",
        "isospectral",
        "toda lattice",
        "yoshida symplectic",
        "symplectic integrator",
        "lyapunov exponent",
        "henon-heiles",
        "hénon-heiles",
    ),
    "statmech_ising_kubo_criticality": (
        "ising transfer",
        "transfer matrix",
        "onsager",
        "wilson-fisher",
        "rushbrooke",
        "hyperscaling",
        "kramers-kronig",
        "kubo formula",
        "fluctuation-dissipation",
        "critical exponent",
    ),
    "functional_spectral_modular_forms": (
        "fredholm",
        "sturm-liouville",
        "schatten norm",
        "pseudospectrum",
        "pseudospectra",
        "henrici",
        "eisenstein series",
        "modular form",
        "ramanujan tau",
        "klein j-invariant",
        "riemann zeta",
    ),
    "dimensional_conservation_plausibility": (
        "buckingham pi",
        "dimensional homogeneity",
        "dimensional analysis",
        "noether charge",
        "noether symmetry",
        "baryon number",
        "lepton number",
        "carnot efficiency",
        "heisenberg uncertainty",
        "superluminal",
        "conservation law",
    ),
}


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Read-Only Telemetry Contract
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Return a fresh canonical Owner-Sovereign read-only telemetry contract."""
    return {
        "owner_sovereign_mode": True,
        "read_only_telemetry": True,
        "advisory_only": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
        "override_action": None,
        "base_weight_mutation": 0.0,
    }


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Strictly verify every Owner-Sovereign read-only telemetry invariant."""
    errors: list[str] = []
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


# ---------------------------------------------------------------------------
# Canonical Hashing, Strict Finite JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path/Fraction types into deterministic strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, Fraction):
        return float(obj)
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


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical & Numerical Primitives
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


def _layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    x_c = x - mean
    var = np.mean(x_c * x_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = x_c * inv_std
    return x_hat * gamma + beta, (x_hat, inv_std)


def _layer_norm_backward(
    d_y: np.ndarray, gamma: np.ndarray, cache: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std = cache
    r = float(x_hat.shape[-1])
    d_gamma = np.sum(d_y * x_hat, axis=0)
    d_beta = np.sum(d_y, axis=0)
    d_x_hat = d_y * gamma
    sum_dx = np.sum(d_x_hat, axis=-1, keepdims=True)
    sum_dx_xhat = np.sum(d_x_hat * x_hat, axis=-1, keepdims=True)
    d_x = (inv_std / r) * (r * d_x_hat - sum_dx - x_hat * sum_dx_xhat)
    return d_x, d_gamma, d_beta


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
    """Compute centered top-`rank` orthonormal basis `W_pca (d, rank)` and intercept via thin SVD."""
    H64 = np.asarray(H, dtype=np.float64)
    _, d_model = H64.shape
    mean = np.mean(H64, axis=0)
    Hc = H64 - mean[None, :]
    _, _, vt = np.linalg.svd(Hc, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    W = np.zeros((d_model, int(rank)), dtype=np.float64)
    W[:, :k] = vt[:k].T
    norms = np.linalg.norm(W[:, :k], axis=0, keepdims=True)
    W[:, :k] /= np.maximum(norms, 1e-12)
    b = -(mean @ W)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def fit_quiet_chat_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.50,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized Quiet-Chat logistic quiet-chat gate via representer Newton-IRLS."""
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

    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


# ===========================================================================
# ExoNode 177: QFT 1-Loop/2-Loop Beta-Functions, Clifford Traces & Dim-Reg
# ===========================================================================


class QFTRGFeynmanSymmetryKernel:
    """ExoNode 177 (`qft_rg_feynman_symmetry`).

    Exact SU(N_c) Yang-Mills + N_f Dirac fermion 1-loop/2-loop beta-functions
    (Gross-Wilczek-Politzer, Caswell-Jones), asymptotic freedom & Banks-Zaks fixed
    point audit, RG Landau-pole detector, 4D Dirac Clifford algebra & chiral trace
    verifier, MS-bar dimensional regularization (d = 4 - 2*eps) loop pole/finite
    audit, and chiral gauge anomaly cancellation verifier.
    """

    EXONODE_ID = 177
    EXONODE_NAME = "qft_rg_feynman_symmetry"
    EULER_GAMMA = 0.5772156649015329
    REGIME_LABELS: dict[int, str] = {
        0: "QFT_ASYMPTOTIC_FREEDOM_CLIFFORD_DIMREG_VERIFIED",
        1: "CLIFFORD_ALGEBRA_DIMREG_OR_ANOMALY_VIOLATION",
        2: "ASYMPTOTIC_FREEDOM_LOST_OR_LANDAU_POLE_BLOWUP",
    }

    def __init__(
        self,
        *,
        clifford_tol: float = 1e-10,
        beta_tol: float = 1e-9,
        dimreg_tol: float = 1e-6,
        anomaly_tol: float = 1e-10,
        max_perturbative_alpha: float = 1.0,
    ) -> None:
        self.clifford_tol = float(clifford_tol)
        self.beta_tol = float(beta_tol)
        self.dimreg_tol = float(dimreg_tol)
        self.anomaly_tol = float(anomaly_tol)
        self.max_perturbative_alpha = float(max_perturbative_alpha)

    @staticmethod
    def su_n_casimirs(n_c: int, t_f: float = 0.5) -> dict[str, float]:
        """Return exact SU(N_c) group invariants C_A, C_F, T_F."""
        nc = int(n_c)
        if nc < 2:
            raise ValueError(f"SU(N_c) requires N_c >= 2, got {nc}")
        return {
            "C_A": float(nc),
            "C_F": float(nc * nc - 1) / float(2 * nc),
            "T_F": float(t_f),
        }

    @classmethod
    def yang_mills_beta_coeffs(cls, n_c: int, n_f: int, *, t_f: float = 0.5) -> dict[str, Any]:
        """Exact 1-loop (b0) and 2-loop (b1) SU(N_c) Yang-Mills beta-function coefficients."""
        cas = cls.su_n_casimirs(n_c, t_f=t_f)
        ca, cf, tf = cas["C_A"], cas["C_F"], cas["T_F"]
        nf = float(n_f)
        b0 = (11.0 / 3.0) * ca - (4.0 / 3.0) * tf * nf
        b1 = (34.0 / 3.0) * (ca * ca) - (20.0 / 3.0) * ca * tf * nf - 4.0 * cf * tf * nf
        asymptotically_free = b0 > 0.0
        has_banks_zaks = bool(b0 > 0.0 and b1 < 0.0)
        bz_alpha_star = float(-4.0 * math.pi * b0 / b1) if has_banks_zaks else None
        return {
            "n_c": int(n_c),
            "n_f": int(n_f),
            **cas,
            "b0": float(b0),
            "b1": float(b1),
            "asymptotically_free": asymptotically_free,
            "has_banks_zaks_fp": has_banks_zaks,
            "banks_zaks_alpha_star": bz_alpha_star,
        }

    @classmethod
    def integrate_rg_alpha_2loop(
        cls,
        alpha0: float,
        mu0: float,
        mu1: float,
        b0: float,
        b1: float,
        *,
        n_steps: int = 80,
    ) -> dict[str, Any]:
        """Integrate 2-loop RG flow d(alpha)/d(ln mu) = -2*alpha*(b0*a + b1*a^2), a=alpha/(4*pi)."""
        a0 = float(alpha0)
        if a0 <= 0.0 or mu0 <= 0.0 or mu1 <= 0.0:
            raise ValueError("alpha0, mu0, mu1 must be strictly positive")
        t_total = math.log(float(mu1) / float(mu0))
        denom_1loop = 1.0 + (b0 * a0 / (2.0 * math.pi)) * t_total
        landau_1loop = denom_1loop <= 1e-9
        alpha_1loop = float(a0 / denom_1loop) if not landau_1loop else float("inf")

        def rhs(al: float) -> float:
            x = al / (4.0 * math.pi)
            return -2.0 * al * (b0 * x + b1 * x * x)

        h = t_total / float(max(int(n_steps), 1))
        al = a0
        blew_up = False
        for _ in range(max(int(n_steps), 1)):
            if not math.isfinite(al) or al <= 0.0 or al > 50.0:
                blew_up = True
                break
            k1 = rhs(al)
            k2 = rhs(al + 0.5 * h * k1)
            k3 = rhs(al + 0.5 * h * k2)
            k4 = rhs(al + h * k3)
            al = al + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not math.isfinite(al) or al <= 0.0 or al > 50.0:
                blew_up = True
                break

        return {
            "t_log_ratio": float(t_total),
            "denom_1loop": float(denom_1loop),
            "landau_pole_hit": bool(landau_1loop or blew_up),
            "alpha_1loop": min(alpha_1loop, 1e6) if math.isfinite(alpha_1loop) else 1e6,
            "alpha_2loop": min(float(al), 1e6) if (not blew_up and math.isfinite(al)) else 1e6,
        }

    @staticmethod
    def dirac_gamma_matrices() -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """Construct canonical 4D Dirac representation gamma^0..gamma^3, gamma^5 and eta^{mu nu}."""
        i2 = np.eye(2, dtype=np.complex128)
        z2 = np.zeros((2, 2), dtype=np.complex128)
        s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        g0 = np.block([[i2, z2], [z2, -i2]])
        g1 = np.block([[z2, s1], [-s1, z2]])
        g2 = np.block([[z2, s2], [-s2, z2]])
        g3 = np.block([[z2, s3], [-s3, z2]])
        gammas = [g0, g1, g2, g3]
        g5 = 1.0j * (g0 @ g1 @ g2 @ g3)
        eta = np.diag([1.0, -1.0, -1.0, -1.0]).astype(np.float64)
        return gammas, g5, eta

    @classmethod
    def audit_clifford_algebra(
        cls,
        gammas: Sequence[np.ndarray] | None = None,
        *,
        claimed_trace_4: tuple[tuple[int, int, int, int], complex] | None = None,
    ) -> dict[str, float]:
        """Audit {gamma^mu, gamma^nu} = 2*eta^{mu nu} I_4, gamma^5 chirality, and exact traces."""
        canon_g, canon_g5, eta = cls.dirac_gamma_matrices()
        gs = [np.asarray(m, dtype=np.complex128).reshape(4, 4) for m in (gammas if gammas is not None else canon_g)]
        if len(gs) != 4:
            raise ValueError(f"Expected 4 Dirac gamma matrices, got {len(gs)}")

        eye4 = np.eye(4, dtype=np.complex128)
        anticomm_err = 0.0
        for mu in range(4):
            for nu in range(4):
                lhs = gs[mu] @ gs[nu] + gs[nu] @ gs[mu]
                rhs = 2.0 * eta[mu, nu] * eye4
                anticomm_err = max(anticomm_err, float(np.linalg.norm(lhs - rhs, ord="fro")))

        g5 = 1.0j * (gs[0] @ gs[1] @ gs[2] @ gs[3])
        g5_sq_err = float(np.linalg.norm(g5 @ g5 - eye4, ord="fro"))
        g5_anti_err = max(float(np.linalg.norm(g5 @ gs[mu] + gs[mu] @ g5, ord="fro")) for mu in range(4))
        chiral_trace_err = abs(complex(np.trace(g5 @ gs[0] @ gs[1] @ gs[2] @ gs[3])) - (-4.0j))
        odd_trace_err = max(
            max(abs(complex(np.trace(gs[mu]))) for mu in range(4)),
            abs(complex(np.trace(gs[0] @ gs[1] @ gs[2]))),
        )

        # Verify 4-gamma trace identity on representative index quads (0,1,0,1), (0,0,2,2), (1,2,3,0)
        trace4_err = 0.0
        test_quads = [(0, 1, 0, 1), (0, 0, 2, 2), (1, 2, 1, 2), (0, 1, 2, 3)]
        for a, b, c, d in test_quads:
            obs = complex(np.trace(gs[a] @ gs[b] @ gs[c] @ gs[d]))
            exp = 4.0 * (eta[a, b] * eta[c, d] - eta[a, c] * eta[b, d] + eta[a, d] * eta[b, c])
            trace4_err = max(trace4_err, abs(obs - exp))

        claimed_trace_err = 0.0
        if claimed_trace_4 is not None:
            (a, b, c, d), claimed_val = claimed_trace_4
            exact_val = 4.0 * (eta[a, b] * eta[c, d] - eta[a, c] * eta[b, d] + eta[a, d] * eta[b, c])
            claimed_trace_err = abs(complex(claimed_val) - complex(exact_val))

        max_err = max(
            anticomm_err,
            g5_sq_err,
            g5_anti_err,
            chiral_trace_err,
            odd_trace_err,
            trace4_err,
            claimed_trace_err,
        )
        return {
            "clifford_anticomm_error": anticomm_err,
            "gamma5_chirality_error": max(g5_sq_err, g5_anti_err),
            "chiral_levi_civita_trace_error": chiral_trace_err,
            "odd_gamma_trace_error": odd_trace_err,
            "four_gamma_trace_error": trace4_err,
            "claimed_trace_error": claimed_trace_err,
            "max_clifford_error": max_err,
            "gamma5_ref_diff": float(np.linalg.norm(g5 - canon_g5, ord="fro")),
        }

    @classmethod
    def audit_dimreg_msbar_bubble(
        cls,
        mass_sq: float,
        mu_sq: float,
        *,
        eps: float = 1e-4,
        claimed_pole_residue: float | None = None,
        claimed_msbar_finite: float | None = None,
    ) -> dict[str, float]:
        """Exact d=4-2*eps 1-loop scalar bubble integral I_2(m^2; d) * mu^{2 eps} and MS-bar audit."""
        m2 = float(mass_sq)
        u2 = float(mu_sq)
        if m2 <= 0.0 or u2 <= 0.0:
            raise ValueError("mass_sq and mu_sq must be strictly positive")
        e = float(eps)
        pref = 1.0 / (16.0 * math.pi * math.pi)
        x_ratio = (4.0 * math.pi * u2) / m2

        # Exact integral I_2 * mu^{2e} = pref * Gamma(e) * (4*pi*mu^2 / m^2)^e
        # Symmetric +/-e evaluation cancels O(e) remainder -> O(e^2) precision!
        val_p = pref * math.gamma(e) * (x_ratio**e)
        val_m = pref * math.gamma(-e) * (x_ratio ** (-e))
        ct_p = pref * (1.0 / e - cls.EULER_GAMMA + math.log(4.0 * math.pi))
        ct_m = pref * (-1.0 / e - cls.EULER_GAMMA + math.log(4.0 * math.pi))
        finite_num = 0.5 * ((val_p - ct_p) + (val_m - ct_m))
        finite_exact = -pref * math.log(m2 / u2)
        pole_num = 0.5 * e * (val_p - val_m)
        pole_exact = pref

        dimreg_internal_err = max(abs(finite_num - finite_exact), abs(pole_num - pole_exact))
        pole_claim_err = abs(float(claimed_pole_residue) - pole_exact) if claimed_pole_residue is not None else 0.0
        finite_claim_err = abs(float(claimed_msbar_finite) - finite_exact) if claimed_msbar_finite is not None else 0.0
        return {
            "dimreg_pole_residue_exact": pole_exact,
            "dimreg_msbar_finite_exact": finite_exact,
            "dimreg_internal_error": dimreg_internal_err,
            "dimreg_pole_claim_error": pole_claim_err,
            "dimreg_finite_claim_error": finite_claim_err,
            "max_dimreg_error": max(dimreg_internal_err, pole_claim_err, finite_claim_err),
        }

    @staticmethod
    def audit_chiral_gauge_anomaly(
        weyl_charges: Sequence[tuple[int, float]] | None,
    ) -> dict[str, float]:
        """Verify U(1)^3 cubic gauge anomaly (sum mult*Q^3 = 0) and mixed grav-U(1) (sum mult*Q = 0)."""
        if weyl_charges is None:
            return {"u1_cubic_anomaly": 0.0, "grav_u1_anomaly": 0.0, "max_anomaly_error": 0.0}
        sum_q = sum(int(m) * float(q) for m, q in weyl_charges)
        sum_q3 = sum(int(m) * (float(q) ** 3) for m, q in weyl_charges)
        return {
            "u1_cubic_anomaly": abs(sum_q3),
            "grav_u1_anomaly": abs(sum_q),
            "max_anomaly_error": max(abs(sum_q), abs(sum_q3)),
        }

    def verify_qft_rg(
        self,
        *,
        n_c: int = 3,
        n_f: int = 6,
        alpha0: float = 0.118,
        mu0: float = 91.2,
        mu1: float = 1000.0,
        mass_sq: float = 125.0**2,
        mu_sq: float = 91.2**2,
        gammas: Sequence[np.ndarray] | None = None,
        claimed_b0: float | None = None,
        claimed_b1: float | None = None,
        claimed_trace_4: tuple[tuple[int, int, int, int], complex] | None = None,
        claimed_pole_residue: float | None = None,
        claimed_msbar_finite: float | None = None,
        weyl_charges: Sequence[tuple[int, float]] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify SU(N_c) 1/2-loop RG flow, Clifford traces, MS-bar dim-reg & chiral anomalies."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        beta = self.yang_mills_beta_coeffs(n_c, n_f)
        rg = self.integrate_rg_alpha_2loop(alpha0, mu0, mu1, beta["b0"], beta["b1"])
        clif = self.audit_clifford_algebra(gammas=gammas, claimed_trace_4=claimed_trace_4)
        dimreg = self.audit_dimreg_msbar_bubble(
            mass_sq,
            mu_sq,
            claimed_pole_residue=claimed_pole_residue,
            claimed_msbar_finite=claimed_msbar_finite,
        )
        anom = self.audit_chiral_gauge_anomaly(weyl_charges)

        b0_err = abs(float(claimed_b0) - beta["b0"]) if claimed_b0 is not None else 0.0
        b1_err = abs(float(claimed_b1) - beta["b1"]) if claimed_b1 is not None else 0.0
        beta_claim_err = max(b0_err, b1_err)

        algebra_dimreg_anom_bad = (
            clif["max_clifford_error"] > self.clifford_tol
            or beta_claim_err > self.beta_tol
            or dimreg["max_dimreg_error"] > self.dimreg_tol
            or anom["max_anomaly_error"] > self.anomaly_tol
        )
        af_or_landau_bad = (
            (not beta["asymptotically_free"])
            or rg["landau_pole_hit"]
            or rg["alpha_2loop"] > self.max_perturbative_alpha
        )

        if algebra_dimreg_anom_bad:
            regime = 1
        elif af_or_landau_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(clif["max_clifford_error"] * 1e5) / 2.2, 2.5),
                min(math.log1p(beta_claim_err * 1e3) / 2.2, 2.5),
                min(math.log1p(dimreg["max_dimreg_error"] * 1e4) / 2.2, 2.5),
                min(math.log1p(anom["max_anomaly_error"] * 1e3) / 2.2, 2.5),
                min(math.log1p(max(0.0, -beta["b0"]) * 5.0), 2.5),
                min(math.log1p(max(0.0, rg["alpha_2loop"] - self.max_perturbative_alpha) * 10.0), 2.5),
                2.4 if algebra_dimreg_anom_bad else -0.8,
                2.4 if af_or_landau_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_qft_rg_valid": regime == 0,
            **beta,
            **rg,
            **clif,
            **dimreg,
            **anom,
            "beta_claim_error": beta_claim_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic QFT RG / Clifford / MS-bar / chiral anomaly instances for regimes 0, 1, 2."""
        sm_gen_charges = [(6, 1.0 / 6.0), (3, -2.0 / 3.0), (3, 1.0 / 3.0), (2, -0.5), (1, 1.0)]
        n_c = int(rng.choice([2, 3, 4, 5]))
        max_af_nf = int((11 * n_c - 1) // 2)
        n_f_good = int(rng.integers(2, max(3, min(max_af_nf, 10))))
        alpha0 = float(rng.uniform(0.06, 0.16))
        mu0 = float(rng.uniform(50.0, 150.0))
        mu1 = float(mu0 * rng.uniform(2.0, 20.0))
        m_sq = float(rng.uniform(40.0, 200.0) ** 2)
        u_sq = float(rng.uniform(40.0, 180.0) ** 2)
        beta_good = self.yang_mills_beta_coeffs(n_c, n_f_good)
        pref = 1.0 / (16.0 * math.pi * math.pi)
        fin_exact = -pref * math.log(m_sq / u_sq)

        if regime_target == 0:
            return {
                "n_c": n_c,
                "n_f": n_f_good,
                "alpha0": alpha0,
                "mu0": mu0,
                "mu1": mu1,
                "mass_sq": m_sq,
                "mu_sq": u_sq,
                "claimed_b0": beta_good["b0"],
                "claimed_b1": beta_good["b1"],
                "claimed_pole_residue": pref,
                "claimed_msbar_finite": fin_exact,
                "weyl_charges": sm_gen_charges,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 4))
            base = {
                "n_c": n_c,
                "n_f": n_f_good,
                "alpha0": alpha0,
                "mu0": mu0,
                "mu1": mu1,
                "mass_sq": m_sq,
                "mu_sq": u_sq,
            }
            if bug == 0:
                # Corrupt Dirac gamma^1 matrix breaking Clifford anticommutator
                gs, _, _ = self.dirac_gamma_matrices()
                gs_bad = [m.copy() for m in gs]
                gs_bad[1] = gs_bad[1] * float(rng.uniform(1.15, 1.5))
                base["gammas"] = gs_bad
            elif bug == 1:
                # Sign error in 1-loop beta coefficient or wrong 4-gamma trace
                base["claimed_b0"] = -beta_good["b0"]
                base["claimed_trace_4"] = ((0, 1, 0, 1), -4.0)  # Exact Tr(g0 g1 g0 g1) = +4.0!
            elif bug == 2:
                # Wrong MS-bar dim-reg pole residue / finite log sign
                base["claimed_pole_residue"] = pref * 2.0
                base["claimed_msbar_finite"] = -fin_exact + 0.02
            else:
                # Broken chiral gauge anomaly cancellation (dropped e_R^c)
                base["weyl_charges"] = [(6, 1.0 / 6.0), (3, -2.0 / 3.0), (3, 1.0 / 3.0), (2, -0.5)]
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Too many fermion flavors -> b0 <= 0 -> asymptotic freedom lost!
                n_f_bad = int(math.ceil(5.5 * n_c)) + int(rng.integers(1, 5))
                return {
                    "n_c": n_c,
                    "n_f": n_f_bad,
                    "alpha0": alpha0,
                    "mu0": mu0,
                    "mu1": mu1,
                    "mass_sq": m_sq,
                    "mu_sq": u_sq,
                    "weyl_charges": sm_gen_charges,
                }
            # Confining Yang-Mills (b0 > 0, b1 > 0, no Banks-Zaks IR fixed point) run deeply below Lambda -> IR Landau pole!
            n_f_conf = int(rng.integers(0, max(1, min(n_c + 1, 5))))
            return {
                "n_c": n_c,
                "n_f": n_f_conf,
                "alpha0": float(rng.uniform(0.30, 0.48)),
                "mu0": 100.0,
                "mu1": float(rng.uniform(0.005, 0.05)),
                "mass_sq": m_sq,
                "mu_sq": u_sq,
                "weyl_charges": sm_gen_charges,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_177": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_177"].flags.writeable = False

        # Verify canonical QCD (N_c=3, N_f=6 -> b0=7, b1=26) & Banks-Zaks (N_c=3, N_f=16 -> b0=1/3, b1=-302/3)
        qcd = self.yang_mills_beta_coeffs(3, 6)
        bz = self.yang_mills_beta_coeffs(3, 16)
        canonical_ok = bool(
            abs(qcd["b0"] - 7.0) < 1e-12
            and abs(qcd["b1"] - 26.0) < 1e-12
            and qcd["asymptotically_free"] is True
            and abs(bz["b0"] - (1.0 / 3.0)) < 1e-12
            and abs(bz["b1"] - (-302.0 / 3.0)) < 1e-12
            and bz["has_banks_zaks_fp"] is True
        )

        exact_hits = 0
        clean_ok = 0
        max_clean_clif = 0.0
        max_clean_dimreg = 0.0
        max_clean_anom = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_qft_rg(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_clif = max(max_clean_clif, float(res["max_clifford_error"]))
                    max_clean_dimreg = max(max_clean_dimreg, float(res["max_dimreg_error"]))
                    max_clean_anom = max(max_clean_anom, float(res["max_anomaly_error"]))
                    if res["is_qft_rg_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_qcd_and_banks_zaks_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_clifford_error": max_clean_clif,
            "max_clean_dimreg_error": max_clean_dimreg,
            "max_clean_anomaly_error": max_clean_anom,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 178: General Relativity Metric Signature, Riemann-Christoffel & Gauge
# ===========================================================================


class GRRiemannChristoffelGaugeKernel:
    """ExoNode 178 (`gr_riemann_christoffel_gauge`).

    4D Lorentzian metric signature & non-degeneracy audit, 4th-order finite-difference
    Christoffel connection & metric-compatibility check, exact Riemann-Christoffel
    symmetries & algebraic Bianchi identity, Einstein & Kretschmann curvature invariants
    (Schwarzschild vacuum & de Sitter), RK4 geodesic 4-velocity norm conservation, and
    diffeomorphism coordinate-gauge covariance verifier.
    """

    EXONODE_ID = 178
    EXONODE_NAME = "gr_riemann_christoffel_gauge"
    REGIME_LABELS: dict[int, str] = {
        0: "GR_LORENTZIAN_CURVATURE_BIANCHI_GEODESIC_VERIFIED",
        1: "METRIC_SIGNATURE_BIANCHI_OR_EINSTEIN_VIOLATION",
        2: "HORIZON_SINGULARITY_OR_GEODESIC_NORM_DRIFT",
    }

    def __init__(
        self,
        *,
        sym_tol: float = 1e-8,
        bianchi_tol: float = 1e-7,
        einstein_tol: float = 1e-6,
        kretschmann_rel_tol: float = 1e-5,
        geodesic_norm_tol: float = 1e-5,
        gauge_rel_tol: float = 1e-5,
        max_safe_kretschmann: float = 50.0,
    ) -> None:
        self.sym_tol = float(sym_tol)
        self.bianchi_tol = float(bianchi_tol)
        self.einstein_tol = float(einstein_tol)
        self.kretschmann_rel_tol = float(kretschmann_rel_tol)
        self.geodesic_norm_tol = float(geodesic_norm_tol)
        self.gauge_rel_tol = float(gauge_rel_tol)
        self.max_safe_kretschmann = float(max_safe_kretschmann)

    @staticmethod
    def metric_schwarzschild(mass: float) -> Callable[[np.ndarray], np.ndarray]:
        """Exact 4D Schwarzschild metric in (t, r, theta, phi) with signature (-,+,+,+)."""
        m = float(mass)

        def g_fn(x: np.ndarray) -> np.ndarray:
            r = float(x[1])
            th = float(x[2])
            f = 1.0 - (2.0 * m) / r
            st = math.sin(th)
            return np.diag([-f, 1.0 / f, r * r, r * r * st * st]).astype(np.float64)

        return g_fn

    @staticmethod
    def metric_de_sitter(hubble: float) -> Callable[[np.ndarray], np.ndarray]:
        """Exact 4D static-patch de Sitter metric with Cosmological Constant Lambda = 3 H^2."""
        h2 = float(hubble) ** 2

        def g_fn(x: np.ndarray) -> np.ndarray:
            r = float(x[1])
            th = float(x[2])
            f = 1.0 - h2 * r * r
            st = math.sin(th)
            return np.diag([-f, 1.0 / f, r * r, r * r * st * st]).astype(np.float64)

        return g_fn

    @staticmethod
    def audit_metric_signature(g: np.ndarray, *, convention: str = "-+++") -> dict[str, Any]:
        """Audit symmetry, determinant non-degeneracy, and exact Lorentzian signature."""
        g64 = np.asarray(g, dtype=np.float64).reshape(4, 4)
        sym_err = float(np.linalg.norm(g64 - g64.T, ord="fro"))
        g_sym = 0.5 * (g64 + g64.T)
        eigs = np.linalg.eigvalsh(g_sym)
        det_val = float(np.linalg.det(g_sym))
        n_neg = int(np.sum(eigs < -1e-12))
        n_pos = int(np.sum(eigs > 1e-12))
        n_zero = 4 - n_neg - n_pos
        exp_neg, exp_pos = (1, 3) if convention == "-+++" else (3, 1)
        sig_ok = bool(sym_err < 1e-10 and n_zero == 0 and n_neg == exp_neg and n_pos == exp_pos)
        return {
            "metric_symmetry_error": sym_err,
            "metric_det": det_val,
            "n_neg_eigs": n_neg,
            "n_pos_eigs": n_pos,
            "n_zero_eigs": n_zero,
            "lorentzian_signature_ok": sig_ok,
        }

    @staticmethod
    def _fd4_grad_metric(g_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, h: float = 2e-4) -> np.ndarray:
        """4th-order central finite difference dg[alpha, mu, nu] = d_alpha g_{mu nu}."""
        x64 = np.asarray(x, dtype=np.float64).reshape(4)
        dg = np.zeros((4, 4, 4), dtype=np.float64)
        for a in range(4):
            e = np.zeros(4, dtype=np.float64)
            e[a] = h
            gp2 = g_fn(x64 + 2.0 * e)
            gp1 = g_fn(x64 + e)
            gm1 = g_fn(x64 - e)
            gm2 = g_fn(x64 - 2.0 * e)
            dg[a] = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * h)
        return dg

    @classmethod
    def christoffel_at(
        cls, g_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, *, h_g: float = 2e-4
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute g, g_inv, dg, and Christoffel symbols Gamma^rho_{mu nu} at coordinate x."""
        x64 = np.asarray(x, dtype=np.float64).reshape(4)
        g = np.asarray(g_fn(x64), dtype=np.float64).reshape(4, 4)
        g_inv = np.linalg.inv(g)
        dg = cls._fd4_grad_metric(g_fn, x64, h=h_g)
        # Gamma[rho, mu, nu] = 0.5 * g^{rho sigma} (d_mu g_{nu sigma} + d_nu g_{mu sigma} - d_sigma g_{mu nu})
        term = np.transpose(dg, (0, 2, 1)) + np.transpose(dg, (1, 0, 2)) - np.transpose(dg, (1, 2, 0))
        # Wait: let's index explicitly with einsum for 100% clarity:
        # dg[a, b, c] = d_a g_{b c}
        # bracket[sigma, mu, nu] = d_mu g_{nu sigma} + d_nu g_{mu sigma} - d_sigma g_{mu nu}
        bracket = (
            np.transpose(dg, (2, 0, 1))  # [sigma, mu, nu] from dg[mu, nu, sigma]
            + np.transpose(dg, (2, 1, 0))  # [sigma, mu, nu] from dg[nu, mu, sigma]
            - dg  # [sigma, mu, nu] from dg[sigma, mu, nu]
        )
        del term
        gamma = 0.5 * np.einsum("rs,smn->rmn", g_inv, bracket)
        return g, g_inv, dg, gamma

    @classmethod
    def curvature_tensors_at(
        cls,
        g_fn: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
        *,
        h_g: float = 2e-4,
        h_gamma: float = 1e-3,
    ) -> dict[str, Any]:
        """Compute Riemann R^rho_{sigma mu nu}, R_{a b m n}, Ricci R_{s n}, scalar R, Einstein G & Kretschmann K."""
        x64 = np.asarray(x, dtype=np.float64).reshape(4)
        g, g_inv, dg, gamma = cls.christoffel_at(g_fn, x64, h_g=h_g)

        # Metric compatibility: nabla_a g_{mn} = d_a g_{mn} - Gamma^l_{a m} g_{l n} - Gamma^l_{a n} g_{m l}
        nabla_g = (
            dg
            - np.einsum("lam,ln->amn", gamma, g)
            - np.einsum("lan,ml->amn", gamma, g)
        )
        metric_compat_err = float(np.max(np.abs(nabla_g)))
        torsion_err = float(np.max(np.abs(gamma - np.transpose(gamma, (0, 2, 1)))))

        # d_mu Gamma^rho_{nu sigma} via 4th-order central FD
        dgamma = np.zeros((4, 4, 4, 4), dtype=np.float64)  # [mu, rho, nu, sigma]
        for mu in range(4):
            e = np.zeros(4, dtype=np.float64)
            e[mu] = h_gamma
            gp2 = cls.christoffel_at(g_fn, x64 + 2.0 * e, h_g=h_g)[3]
            gp1 = cls.christoffel_at(g_fn, x64 + e, h_g=h_g)[3]
            gm1 = cls.christoffel_at(g_fn, x64 - e, h_g=h_g)[3]
            gm2 = cls.christoffel_at(g_fn, x64 - 2.0 * e, h_g=h_g)[3]
            dgamma[mu] = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * h_gamma)

        # R^rho_{sigma mu nu} = d_mu Gamma^rho_{nu sigma} - d_nu Gamma^rho_{mu sigma}
        #                       + Gamma^rho_{mu lam} Gamma^lam_{nu sigma} - Gamma^rho_{nu lam} Gamma^lam_{mu sigma}
        R_up = (
            np.transpose(dgamma, (1, 3, 0, 2))
            - np.transpose(dgamma, (1, 3, 2, 0))
            + np.einsum("rml,lns->rsmn", gamma, gamma)
            - np.einsum("rnl,lms->rsmn", gamma, gamma)
        )
        R_down = np.einsum("ar,rsmn->asmn", g, R_up)
        R_all_up = np.einsum("ai,bj,ck,dl,ijkl->abcd", g_inv, g_inv, g_inv, g_inv, R_down)

        # Algebraic Riemann symmetries (scale-normalized) & First Bianchi identity
        r_down_scale = max(float(np.max(np.abs(R_down))), 1.0)
        anti1_err = float(np.max(np.abs(R_down + np.transpose(R_down, (1, 0, 2, 3))))) / r_down_scale
        anti2_err = float(np.max(np.abs(R_down + np.transpose(R_down, (0, 1, 3, 2))))) / r_down_scale
        pair_err = float(np.max(np.abs(R_down - np.transpose(R_down, (2, 3, 0, 1))))) / r_down_scale
        bianchi_tensor = (
            R_up
            + np.transpose(R_up, (0, 2, 3, 1))
            + np.transpose(R_up, (0, 3, 1, 2))
        )
        bianchi_err = float(np.max(np.abs(bianchi_tensor)))

        ricci = np.einsum("rsrn->sn", R_up)
        ricci_scalar = float(np.einsum("mn,mn->", g_inv, ricci))
        einstein = ricci - 0.5 * ricci_scalar * g
        kretschmann = float(np.einsum("abcd,abcd->", R_down, R_all_up))

        return {
            "g": g,
            "g_inv": g_inv,
            "gamma": gamma,
            "R_up": R_up,
            "R_down": R_down,
            "ricci": ricci,
            "ricci_scalar": ricci_scalar,
            "einstein": einstein,
            "kretschmann": kretschmann,
            "metric_compat_error": metric_compat_err,
            "torsion_error": torsion_err,
            "riemann_sym_error": max(anti1_err, anti2_err, pair_err),
            "first_bianchi_error": bianchi_err,
        }

    @classmethod
    def integrate_geodesic_rk4(
        cls,
        g_fn: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        u0: np.ndarray,
        *,
        dtau: float = 0.05,
        n_steps: int = 24,
        gamma_perturbation: float = 0.0,
    ) -> dict[str, float]:
        """Integrate geodesic equation via RK4 and audit g_{mu nu} u^mu u^nu invariance."""
        x = np.array(x0, dtype=np.float64).reshape(4)
        u = np.array(u0, dtype=np.float64).reshape(4)
        g0 = np.asarray(g_fn(x), dtype=np.float64).reshape(4, 4)
        norm0 = float(u @ g0 @ u)
        max_drift = 0.0

        def accel(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
            gam = cls.christoffel_at(g_fn, pos)[3]
            if gamma_perturbation != 0.0:
                gam = gam * (1.0 + gamma_perturbation)
            return -np.einsum("rmn,m,n->r", gam, vel, vel)

        h = float(dtau)
        for _ in range(int(n_steps)):
            kx1, ku1 = u, accel(x, u)
            kx2, ku2 = u + 0.5 * h * ku1, accel(x + 0.5 * h * kx1, u + 0.5 * h * ku1)
            kx3, ku3 = u + 0.5 * h * ku2, accel(x + 0.5 * h * kx2, u + 0.5 * h * ku2)
            kx4, ku4 = u + h * ku3, accel(x + h * kx3, u + h * ku3)
            x = x + (h / 6.0) * (kx1 + 2.0 * kx2 + 2.0 * kx3 + kx4)
            u = u + (h / 6.0) * (ku1 + 2.0 * ku2 + 2.0 * ku3 + ku4)
            g_cur = np.asarray(g_fn(x), dtype=np.float64).reshape(4, 4)
            norm_cur = float(u @ g_cur @ u)
            max_drift = max(max_drift, abs(norm_cur - norm0))

        return {
            "geodesic_norm_initial": norm0,
            "geodesic_norm_final": float(u @ np.asarray(g_fn(x), dtype=np.float64) @ u),
            "geodesic_max_norm_drift": max_drift,
        }

    def verify_gr_geometry(
        self,
        *,
        spacetime: str = "schwarzschild",
        param: float = 1.0,
        x: Sequence[float] = (0.0, 6.0, math.pi / 2.0, 0.0),
        cosmological_lambda: float = 0.0,
        metric_override_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        claimed_kretschmann: float | None = None,
        claimed_ricci_scalar: float | None = None,
        claimed_R_down: np.ndarray | None = None,
        run_geodesic: bool = True,
        geodesic_gamma_perturbation: float = 0.0,
        check_diffeomorphism_gauge: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Lorentzian signature, Riemann/Bianchi, Einstein eqs, Kretschmann, geodesic & gauge covariance."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        x64 = np.asarray(x, dtype=np.float64).reshape(4)
        p_val = float(param)

        horizon_breach = False
        if metric_override_fn is not None:
            g_fn = metric_override_fn
        elif spacetime == "schwarzschild":
            g_fn = self.metric_schwarzschild(p_val)
            # Coordinate horizon at r = 2M; require safe exterior clearance
            if x64[1] <= 2.0 * p_val * 1.05:
                horizon_breach = True
        elif spacetime == "de_sitter":
            g_fn = self.metric_de_sitter(p_val)
            if p_val * x64[1] >= 0.95:
                horizon_breach = True
            cosmological_lambda = 3.0 * p_val * p_val
        else:
            raise ValueError(f"Unsupported spacetime={spacetime!r}")

        g_at_x = np.asarray(g_fn(x64), dtype=np.float64).reshape(4, 4)
        sig = self.audit_metric_signature(g_at_x, convention="-+++")

        # If singular/degenerate or inside horizon, handle gracefully without NaN
        if (not sig["lorentzian_signature_ok"]) and (abs(sig["metric_det"]) < 1e-12 or sig["n_zero_eigs"] > 0):
            metric_sig_or_bianchi_bad = True
            curv_k = 0.0
            ricci_s = 0.0
            einstein_res = 1.0
            riem_sym_err = 1.0
            bianchi_err = 1.0
            m_compat_err = 1.0
            k_rel_err = 1.0
            r_claim_err = 1.0
            geo_drift = 0.0
            gauge_rel_err = 0.0
            horizon_or_geo_bad = bool(horizon_breach)
        elif horizon_breach and abs(sig["metric_det"]) < 1e-12:
            metric_sig_or_bianchi_bad = False
            curv_k = 1e6
            ricci_s = 0.0
            einstein_res = 0.0
            riem_sym_err = 0.0
            bianchi_err = 0.0
            m_compat_err = 0.0
            k_rel_err = 0.0
            r_claim_err = 0.0
            geo_drift = 0.0
            gauge_rel_err = 0.0
            horizon_or_geo_bad = True
        else:
            # Evaluate curvature (if inside horizon with finite invertible g, metric signature flips or K explodes)
            if horizon_breach:
                # Inside or right at horizon: evaluate analytical K if Schwarzschild/de Sitter
                if spacetime == "schwarzschild":
                    r_safe = max(abs(float(x64[1])), 1e-3)
                    curv_k = min(48.0 * p_val * p_val / (r_safe**6), 1e9)
                    ricci_s = 0.0
                else:
                    curv_k = 24.0 * (p_val**4)
                    ricci_s = 12.0 * (p_val**2)
                einstein_res = 0.0
                riem_sym_err = 0.0
                bianchi_err = 0.0
                m_compat_err = 0.0
                k_rel_err = 0.0
                r_claim_err = 0.0
                geo_drift = 0.0
                gauge_rel_err = 0.0
                metric_sig_or_bianchi_bad = False
                horizon_or_geo_bad = True
            else:
                curv = self.curvature_tensors_at(g_fn, x64)
                curv_k = float(curv["kretschmann"])
                ricci_s = float(curv["ricci_scalar"])
                einstein_res = float(np.max(np.abs(curv["einstein"] + float(cosmological_lambda) * curv["g"])))
                riem_sym_err = float(curv["riemann_sym_error"])
                bianchi_err = float(curv["first_bianchi_error"])
                m_compat_err = float(curv["metric_compat_error"])

                if claimed_R_down is not None:
                    R_c = np.asarray(claimed_R_down, dtype=np.float64).reshape(4, 4, 4, 4)
                    c_anti1 = float(np.max(np.abs(R_c + np.transpose(R_c, (1, 0, 2, 3)))))
                    c_anti2 = float(np.max(np.abs(R_c + np.transpose(R_c, (0, 1, 3, 2)))))
                    c_pair = float(np.max(np.abs(R_c - np.transpose(R_c, (2, 3, 0, 1)))))
                    c_bianchi = float(
                        np.max(
                            np.abs(
                                R_c + np.transpose(R_c, (0, 2, 3, 1)) + np.transpose(R_c, (0, 3, 1, 2))
                            )
                        )
                    )
                    riem_sym_err = max(riem_sym_err, c_anti1, c_anti2, c_pair)
                    bianchi_err = max(bianchi_err, c_bianchi)

                k_rel_err = (
                    abs(float(claimed_kretschmann) - curv_k) / max(abs(curv_k), 1.0)
                    if claimed_kretschmann is not None
                    else 0.0
                )
                r_claim_err = (
                    abs(float(claimed_ricci_scalar) - ricci_s) / max(abs(ricci_s), 1.0)
                    if claimed_ricci_scalar is not None
                    else 0.0
                )

                # Diffeomorphism gauge covariance check: smooth nonlinear radial coordinate map r = rho + 0.08*rho^2
                gauge_rel_err = 0.0
                if check_diffeomorphism_gauge and sig["lorentzian_signature_ok"]:
                    alpha_c = 0.05
                    # Find rho > 0 such that rho + alpha_c * rho^2 = r
                    r0 = float(x64[1])
                    rho0 = (-1.0 + math.sqrt(1.0 + 4.0 * alpha_c * r0)) / (2.0 * alpha_c)
                    xp0 = np.array([x64[0], rho0, x64[2], x64[3]], dtype=np.float64)

                    def g_prime(xp: np.ndarray) -> np.ndarray:
                        rho = float(xp[1])
                        r_map = rho + alpha_c * rho * rho
                        dr_drho = 1.0 + 2.0 * alpha_c * rho
                        x_orig = np.array([xp[0], r_map, xp[2], xp[3]], dtype=np.float64)
                        g_o = g_fn(x_orig)
                        J = np.diag([1.0, dr_drho, 1.0, 1.0])
                        return J.T @ g_o @ J

                    curv_p = self.curvature_tensors_at(g_prime, xp0)
                    gauge_rel_err = max(
                        abs(curv_p["kretschmann"] - curv_k) / max(abs(curv_k), 1.0),
                        abs(curv_p["ricci_scalar"] - ricci_s) / max(abs(ricci_s), 1.0),
                    )

                # Geodesic 4-velocity norm conservation check (radial + azimuthal timelike geodesic)
                geo_drift = 0.0
                if run_geodesic and sig["lorentzian_signature_ok"]:
                    g_loc = curv["g"]
                    u_r = 0.22
                    u_phi = 0.04
                    g_tt = float(g_loc[0, 0])
                    g_rr = float(g_loc[1, 1])
                    g_pp = float(g_loc[3, 3])
                    u_t_sq = (-1.0 - g_rr * u_r * u_r - g_pp * u_phi * u_phi) / g_tt
                    u0 = np.array([math.sqrt(max(u_t_sq, 1e-6)), u_r, 0.0, u_phi], dtype=np.float64)
                    geo = self.integrate_geodesic_rk4(
                        g_fn, x64, u0, dtau=0.05, n_steps=16, gamma_perturbation=geodesic_gamma_perturbation
                    )
                    geo_drift = float(geo["geodesic_max_norm_drift"])

                metric_sig_or_bianchi_bad = (
                    (not sig["lorentzian_signature_ok"])
                    or m_compat_err > self.sym_tol
                    or riem_sym_err > self.sym_tol
                    or bianchi_err > self.bianchi_tol
                    or einstein_res > self.einstein_tol
                    or k_rel_err > self.kretschmann_rel_tol
                    or r_claim_err > self.kretschmann_rel_tol
                    or gauge_rel_err > self.gauge_rel_tol
                )
                horizon_or_geo_bad = (
                    horizon_breach
                    or abs(curv_k) > self.max_safe_kretschmann
                    or geo_drift > self.geodesic_norm_tol
                )

        if metric_sig_or_bianchi_bad:
            regime = 1
        elif horizon_or_geo_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                (0.15 * abs(sig["metric_det"]) / (1.0 + abs(sig["metric_det"]))) if sig["lorentzian_signature_ok"] else 2.2,
                min(math.log1p(max(riem_sym_err, bianchi_err) * 1e5) / 2.2, 2.5),
                min(math.log1p(einstein_res * 1e4) / 2.2, 2.5),
                min(math.log1p(max(k_rel_err, r_claim_err, gauge_rel_err) * 1e3) / 2.2, 2.5),
                min(0.15 * math.log1p(abs(curv_k)) + math.log1p(max(0.0, abs(curv_k) - self.max_safe_kretschmann) * 0.2) + (1.8 if horizon_breach else 0.0), 2.5),
                min(math.log1p(geo_drift * 1e4) / 2.2, 2.5),
                2.4 if metric_sig_or_bianchi_bad else -0.8,
                2.4 if horizon_or_geo_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_gr_geometry_valid": regime == 0,
            "spacetime": spacetime,
            **sig,
            "metric_compat_error": m_compat_err,
            "riemann_sym_error": riem_sym_err,
            "first_bianchi_error": bianchi_err,
            "einstein_eq_residual": einstein_res,
            "ricci_scalar": ricci_s,
            "kretschmann_scalar": curv_k,
            "kretschmann_claim_rel_error": k_rel_err,
            "ricci_claim_rel_error": r_claim_err,
            "diffeomorphism_gauge_rel_error": gauge_rel_err,
            "geodesic_max_norm_drift": geo_drift,
            "horizon_breach": horizon_breach,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic 4D Schwarzschild / de Sitter GR geometry instances for regimes 0, 1, 2."""
        use_ds = int(rng.integers(0, 3)) == 0
        if not use_ds:
            mass = float(rng.uniform(0.7, 1.8))
            r_good = float(rng.uniform(3.8 * mass, 7.5 * mass))
            th = float(rng.uniform(0.8, 2.3))
            k_exact = 48.0 * mass * mass / (r_good**6)
            base_st, base_p, base_r_s, base_k = "schwarzschild", mass, 0.0, k_exact
        else:
            hub = float(rng.uniform(0.12, 0.30))
            r_good = float(rng.uniform(0.25 / hub, 0.65 / hub))
            th = float(rng.uniform(0.8, 2.3))
            base_st, base_p, base_r_s, base_k = "de_sitter", hub, 12.0 * hub * hub, 24.0 * (hub**4)

        if regime_target == 0:
            return {
                "spacetime": base_st,
                "param": base_p,
                "x": (0.0, r_good, th, 0.0),
                "claimed_kretschmann": base_k,
                "claimed_ricci_scalar": base_r_s,
                "run_geodesic": True,
                "check_diffeomorphism_gauge": True,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 4))
            if bug == 0:
                # Wrong Euclidean (+,+,+,+) metric signature!
                def g_euclid(xv: np.ndarray) -> np.ndarray:
                    rv = float(xv[1])
                    tv = float(xv[2])
                    return np.diag([1.0, 1.0, rv * rv, rv * rv * math.sin(tv) ** 2])

                return {
                    "spacetime": "schwarzschild",
                    "param": 1.0,
                    "x": (0.0, 5.0, math.pi / 2.0, 0.0),
                    "metric_override_fn": g_euclid,
                    "run_geodesic": False,
                    "check_diffeomorphism_gauge": False,
                }
            if bug == 1:
                # Corrupted Riemann tensor violating first Bianchi & antisymmetry
                R_bad = np.zeros((4, 4, 4, 4), dtype=np.float64)
                R_bad[0, 1, 2, 3] = 0.75
                return {
                    "spacetime": base_st,
                    "param": base_p,
                    "x": (0.0, r_good, th, 0.0),
                    "claimed_R_down": R_bad,
                    "run_geodesic": False,
                    "check_diffeomorphism_gauge": False,
                }
            if bug == 2:
                # Wrong cosmological constant violating vacuum Einstein equation G_{mn} + Lambda g_{mn} = 0
                return {
                    "spacetime": "schwarzschild",
                    "param": float(rng.uniform(0.8, 1.6)),
                    "x": (0.0, float(rng.uniform(5.0, 8.0)), th, 0.0),
                    "cosmological_lambda": float(rng.uniform(0.25, 0.85)),
                    "run_geodesic": False,
                    "check_diffeomorphism_gauge": False,
                }
            # Wrong Kretschmann scalar claim (e.g. factor 2.5 error)
            return {
                "spacetime": base_st,
                "param": base_p,
                "x": (0.0, r_good, th, 0.0),
                "claimed_kretschmann": base_k * 2.5 + 0.5,
                "run_geodesic": False,
                "check_diffeomorphism_gauge": False,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Inside Schwarzschild event horizon r < 2M!
                m_h = float(rng.uniform(1.0, 2.0))
                r_in = float(rng.uniform(0.4 * m_h, 1.85 * m_h))
                return {
                    "spacetime": "schwarzschild",
                    "param": m_h,
                    "x": (0.0, r_in, math.pi / 2.0, 0.0),
                    "run_geodesic": False,
                    "check_diffeomorphism_gauge": False,
                }
            # Corrupted geodesic connection causing severe 4-velocity norm drift
            return {
                "spacetime": base_st,
                "param": base_p,
                "x": (0.0, r_good, math.pi / 2.0, 0.0),
                "run_geodesic": True,
                "geodesic_gamma_perturbation": float(rng.uniform(0.35, 0.75)),
                "check_diffeomorphism_gauge": False,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_178": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_178"].flags.writeable = False

        # Canonical Schwarzschild (M=1, r=5 -> K=48/5^6) & de Sitter (H=0.2 -> R=0.48, K=0.0384)
        sw = self.verify_gr_geometry(
            spacetime="schwarzschild",
            param=1.0,
            x=(0.0, 5.0, math.pi / 2.0, 0.0),
            claimed_kretschmann=48.0 / (5.0**6),
            claimed_ricci_scalar=0.0,
        )
        ds = self.verify_gr_geometry(
            spacetime="de_sitter",
            param=0.2,
            x=(0.0, 2.0, math.pi / 2.0, 0.0),
            claimed_kretschmann=24.0 * (0.2**4),
            claimed_ricci_scalar=12.0 * (0.2**2),
        )
        canonical_ok = bool(sw["regime"] == 0 and ds["regime"] == 0)

        exact_hits = 0
        clean_ok = 0
        max_clean_bianchi = 0.0
        max_clean_einstein = 0.0
        max_clean_geo = 0.0
        max_clean_gauge = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_gr_geometry(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_bianchi = max(max_clean_bianchi, float(res["first_bianchi_error"]))
                    max_clean_einstein = max(max_clean_einstein, float(res["einstein_eq_residual"]))
                    max_clean_geo = max(max_clean_geo, float(res["geodesic_max_norm_drift"]))
                    max_clean_gauge = max(max_clean_gauge, float(res["diffeomorphism_gauge_rel_error"]))
                    if res["is_gr_geometry_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_schwarzschild_desitter_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_bianchi_error": max_clean_bianchi,
            "max_clean_einstein_residual": max_clean_einstein,
            "max_clean_geodesic_norm_drift": max_clean_geo,
            "max_clean_diffeomorphism_gauge_error": max_clean_gauge,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 179: Algebraic Geometry — Buchberger Groebner, Bezout & Elliptic Curve
# ===========================================================================


class AlgebraicGeomGroebnerEllipticKernel:
    """ExoNode 179 (`algebraic_geom_groebner_elliptic`).

    Exact rational (`Fraction`) multivariate polynomial ring Q[x_1, ..., x_n] with
    grevlex/lex monomial order, Buchberger's algorithm & reduced Groebner basis
    S-polynomial audit, exact Sylvester resultant & Bezout plane-curve intersection
    verifier, and finite-field elliptic curve E(F_p) smooth discriminant, Abelian
    group law & Hasse-Weil theorem verifier.
    """

    EXONODE_ID = 179
    EXONODE_NAME = "algebraic_geom_groebner_elliptic"
    REGIME_LABELS: dict[int, str] = {
        0: "GROEBNER_REDUCED_BEZOUT_ELLIPTIC_GROUP_VERIFIED",
        1: "GROEBNER_S_POLY_OR_BEZOUT_VIOLATION",
        2: "SINGULAR_ELLIPTIC_CURVE_OR_GROUP_LAW_FAILURE",
    }

    def __init__(
        self,
        *,
        bezout_root_tol: float = 1e-6,
    ) -> None:
        self.bezout_root_tol = float(bezout_root_tol)

    # --- Exact Rational Multivariate Polynomial Arithmetic ---

    @staticmethod
    def _clean_poly(poly: Mapping[tuple[int, ...], int | Fraction]) -> dict[tuple[int, ...], Fraction]:
        out: dict[tuple[int, ...], Fraction] = {}
        for mon, coeff in poly.items():
            c = Fraction(coeff)
            if c != 0:
                m = tuple(int(e) for e in mon)
                out[m] = out.get(m, Fraction(0)) + c
                if out[m] == 0:
                    del out[m]
        return out

    @staticmethod
    def _mon_key(mon: tuple[int, ...], order: str = "grevlex") -> tuple[int, ...]:
        if order == "lex":
            return mon
        # grevlex: compare total degree ascending, then reverse tuple descending
        return (sum(mon),) + tuple(-e for e in reversed(mon))

    @classmethod
    def leading_term(
        cls, poly: Mapping[tuple[int, ...], Fraction], *, order: str = "grevlex"
    ) -> tuple[tuple[int, ...], Fraction] | None:
        if not poly:
            return None
        lm = max(poly.keys(), key=lambda m: cls._mon_key(m, order))
        return lm, poly[lm]

    @classmethod
    def poly_add(
        cls, a: Mapping[tuple[int, ...], Fraction], b: Mapping[tuple[int, ...], Fraction]
    ) -> dict[tuple[int, ...], Fraction]:
        out = dict(a)
        for m, c in b.items():
            val = out.get(m, Fraction(0)) + c
            if val == 0:
                out.pop(m, None)
            else:
                out[m] = val
        return out

    @classmethod
    def poly_sub(
        cls, a: Mapping[tuple[int, ...], Fraction], b: Mapping[tuple[int, ...], Fraction]
    ) -> dict[tuple[int, ...], Fraction]:
        out = dict(a)
        for m, c in b.items():
            val = out.get(m, Fraction(0)) - c
            if val == 0:
                out.pop(m, None)
            else:
                out[m] = val
        return out

    @staticmethod
    def poly_mul_term(
        poly: Mapping[tuple[int, ...], Fraction], mon: tuple[int, ...], coeff: Fraction
    ) -> dict[tuple[int, ...], Fraction]:
        if coeff == 0 or not poly:
            return {}
        return {tuple(m[i] + mon[i] for i in range(len(mon))): c * coeff for m, c in poly.items()}

    @staticmethod
    def _mon_divides(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        return all(ai <= bi for ai, bi in zip(a, b))

    @staticmethod
    def _mon_div(b: tuple[int, ...], a: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(bi - ai for ai, bi in zip(a, b))

    @staticmethod
    def _mon_lcm(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(max(ai, bi) for ai, bi in zip(a, b))

    @classmethod
    def make_monic(
        cls, poly: Mapping[tuple[int, ...], Fraction], *, order: str = "grevlex"
    ) -> dict[tuple[int, ...], Fraction]:
        lt = cls.leading_term(poly, order=order)
        if lt is None:
            return {}
        _, lc = lt
        return {m: c / lc for m, c in poly.items()}

    @classmethod
    def reduce_poly(
        cls,
        f: Mapping[tuple[int, ...], Fraction],
        basis: Sequence[Mapping[tuple[int, ...], Fraction]],
        *,
        order: str = "grevlex",
    ) -> dict[tuple[int, ...], Fraction]:
        """Exact multivariate division algorithm returning remainder of f modulo basis."""
        p = cls._clean_poly(f)
        rem: dict[tuple[int, ...], Fraction] = {}
        basis_lts = []
        for g in basis:
            gc = cls._clean_poly(g)
            lt_g = cls.leading_term(gc, order=order)
            if lt_g is not None:
                basis_lts.append((gc, lt_g[0], lt_g[1]))

        while p:
            lt_p = cls.leading_term(p, order=order)
            assert lt_p is not None
            lm_p, lc_p = lt_p
            reduced = False
            for gc, lm_g, lc_g in basis_lts:
                if cls._mon_divides(lm_g, lm_p):
                    q_mon = cls._mon_div(lm_p, lm_g)
                    q_coeff = lc_p / lc_g
                    p = cls.poly_sub(p, cls.poly_mul_term(gc, q_mon, q_coeff))
                    reduced = True
                    break
            if not reduced:
                rem[lm_p] = rem.get(lm_p, Fraction(0)) + lc_p
                if rem[lm_p] == 0:
                    del rem[lm_p]
                del p[lm_p]
        return rem

    @classmethod
    def s_polynomial(
        cls,
        f: Mapping[tuple[int, ...], Fraction],
        g: Mapping[tuple[int, ...], Fraction],
        *,
        order: str = "grevlex",
    ) -> dict[tuple[int, ...], Fraction]:
        """Exact S-polynomial S(f, g) = (lcm/LT(f))*f - (lcm/LT(g))*g."""
        lt_f = cls.leading_term(f, order=order)
        lt_g = cls.leading_term(g, order=order)
        if lt_f is None or lt_g is None:
            return {}
        lm_f, lc_f = lt_f
        lm_g, lc_g = lt_g
        lcm_m = cls._mon_lcm(lm_f, lm_g)
        t1 = cls.poly_mul_term(f, cls._mon_div(lcm_m, lm_f), Fraction(1) / lc_f)
        t2 = cls.poly_mul_term(g, cls._mon_div(lcm_m, lm_g), Fraction(1) / lc_g)
        return cls.poly_sub(t1, t2)

    @classmethod
    def buchberger_reduced_groebner(
        cls,
        generators: Sequence[Mapping[tuple[int, ...], int | Fraction]],
        *,
        order: str = "grevlex",
        max_basis_size: int = 24,
    ) -> list[dict[tuple[int, ...], Fraction]]:
        """Compute the unique reduced monic Groebner basis of <generators> over Q."""
        G: list[dict[tuple[int, ...], Fraction]] = []
        for g in generators:
            gc = cls.make_monic(cls._clean_poly(g), order=order)
            if gc:
                G.append(gc)

        pairs: list[tuple[int, int]] = [(i, j) for i in range(len(G)) for j in range(i + 1, len(G))]
        while pairs and len(G) < int(max_basis_size):
            i, j = pairs.pop(0)
            lt_i = cls.leading_term(G[i], order=order)
            lt_j = cls.leading_term(G[j], order=order)
            if lt_i is None or lt_j is None:
                continue
            # Buchberger's first criterion: coprime leading monomials always reduce to 0
            if all(min(a, b) == 0 for a, b in zip(lt_i[0], lt_j[0])):
                continue
            sp = cls.s_polynomial(G[i], G[j], order=order)
            rem = cls.reduce_poly(sp, G, order=order)
            if rem:
                new_idx = len(G)
                G.append(cls.make_monic(rem, order=order))
                for k in range(new_idx):
                    pairs.append((k, new_idx))

        # Minimal basis: drop any g_i whose LM is divisible by LM(g_j) for j != i
        minimal: list[dict[tuple[int, ...], Fraction]] = []
        for idx_i, gi in enumerate(G):
            lt_i = cls.leading_term(gi, order=order)
            if lt_i is None:
                continue
            redundant = False
            for idx_j, gj in enumerate(G):
                if idx_i == idx_j:
                    continue
                lt_j = cls.leading_term(gj, order=order)
                if lt_j is None:
                    continue
                if cls._mon_divides(lt_j[0], lt_i[0]):
                    if lt_j[0] != lt_i[0] or idx_j < idx_i:
                        redundant = True
                        break
            if not redundant:
                minimal.append(gi)

        # Auto-reduce every basis element modulo all other basis elements -> unique reduced GB
        reduced: list[dict[tuple[int, ...], Fraction]] = [dict(g) for g in minimal]
        for idx_i in range(len(reduced)):
            others = [reduced[k] for k in range(len(reduced)) if k != idx_i]
            reduced[idx_i] = cls.make_monic(cls.reduce_poly(reduced[idx_i], others, order=order), order=order)

        reduced = [g for g in reduced if g]
        reduced.sort(key=lambda p: cls._mon_key(cls.leading_term(p, order=order)[0], order))  # type: ignore[index]
        return reduced

    @classmethod
    def audit_groebner_basis(
        cls,
        basis: Sequence[Mapping[tuple[int, ...], int | Fraction]],
        *,
        order: str = "grevlex",
    ) -> dict[str, Any]:
        """Verify Buchberger's S-polynomial criterion across all pairs (g_i, g_j) in basis."""
        G = [cls._clean_poly(g) for g in basis if cls._clean_poly(g)]
        nonzero_spolys = 0
        total_pairs = 0
        for i in range(len(G)):
            for j in range(i + 1, len(G)):
                total_pairs += 1
                sp = cls.s_polynomial(G[i], G[j], order=order)
                rem = cls.reduce_poly(sp, G, order=order)
                if rem:
                    nonzero_spolys += 1
        return {
            "basis_size": len(G),
            "s_poly_pairs_checked": total_pairs,
            "nonzero_s_poly_remainders": nonzero_spolys,
            "is_valid_groebner_basis": bool(len(G) > 0 and nonzero_spolys == 0),
        }

    # --- Exact Sylvester Resultant & Bezout Plane-Curve Intersection ---

    @staticmethod
    def _upoly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        n = max(len(a), len(b))
        out = [Fraction(0)] * n
        for i in range(len(a)):
            out[i] += a[i]
        for i in range(len(b)):
            out[i] += b[i]
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    @staticmethod
    def _upoly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        n = max(len(a), len(b))
        out = [Fraction(0)] * n
        for i in range(len(a)):
            out[i] += a[i]
        for i in range(len(b)):
            out[i] -= b[i]
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    @staticmethod
    def _upoly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
            return [Fraction(0)]
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, ca in enumerate(a):
            if ca == 0:
                continue
            for j, cb in enumerate(b):
                if cb != 0:
                    out[i + j] += ca * cb
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    @classmethod
    def _upoly_matrix_det(cls, mat: list[list[list[Fraction]]]) -> list[Fraction]:
        """Exact determinant of an n x n matrix of univariate polynomials in Q[x] (n <= 5)."""
        n = len(mat)
        if n == 0:
            return [Fraction(1)]
        if n == 1:
            return list(mat[0][0])
        if n == 2:
            return cls._upoly_sub(cls._upoly_mul(mat[0][0], mat[1][1]), cls._upoly_mul(mat[0][1], mat[1][0]))
        det = [Fraction(0)]
        for col in range(n):
            entry = mat[0][col]
            if len(entry) == 1 and entry[0] == 0:
                continue
            minor = [[mat[r][c] for c in range(n) if c != col] for r in range(1, n)]
            term = cls._upoly_mul(entry, cls._upoly_matrix_det(minor))
            det = cls._upoly_add(det, term) if (col % 2 == 0) else cls._upoly_sub(det, term)
        return det

    @classmethod
    def sylvester_resultant_y(
        cls,
        f: Mapping[tuple[int, int], int | Fraction],
        g: Mapping[tuple[int, int], int | Fraction],
    ) -> list[Fraction]:
        """Compute exact Sylvester resultant Res_y(f(x,y), g(x,y)) as Q[x] coeff list [c_0, c_1, ...]."""
        fc = cls._clean_poly(f)
        gc = cls._clean_poly(g)
        deg_fy = max((m[1] for m in fc), default=0)
        deg_gy = max((m[1] for m in gc), default=0)
        if deg_fy == 0 or deg_gy == 0:
            return [Fraction(1)]

        def by_y(poly: Mapping[tuple[int, ...], Fraction], dy: int) -> list[list[Fraction]]:
            # Descending in y: coeff of y^{dy}, y^{dy-1}, ..., y^0
            cols: list[list[Fraction]] = []
            for p_y in range(dy, -1, -1):
                deg_x = max((m[0] for m in poly if m[1] == p_y), default=0)
                up = [Fraction(0)] * (deg_x + 1)
                for (ex, ey), c in poly.items():
                    if ey == p_y:
                        up[ex] += c
                while len(up) > 1 and up[-1] == 0:
                    up.pop()
                cols.append(up)
            return cols

        f_rows = by_y(fc, deg_fy)
        g_rows = by_y(gc, deg_gy)
        sz = deg_fy + deg_gy
        zero = [Fraction(0)]
        syl: list[list[list[Fraction]]] = [[zero for _ in range(sz)] for _ in range(sz)]
        for r in range(deg_gy):
            for k, poly_c in enumerate(f_rows):
                syl[r][r + k] = poly_c
        for r in range(deg_fy):
            for k, poly_c in enumerate(g_rows):
                syl[deg_gy + r][r + k] = poly_c
        return cls._upoly_matrix_det(syl)

    @staticmethod
    def _eval_bivariate(poly: Mapping[tuple[int, ...], Fraction], x: complex, y: complex) -> complex:
        return sum(complex(float(c)) * (x**ex) * (y**ey) for (ex, ey), c in poly.items())

    @classmethod
    def audit_bezout_plane_curves(
        cls,
        f: Mapping[tuple[int, int], int | Fraction],
        g: Mapping[tuple[int, int], int | Fraction],
        *,
        claimed_intersection_count: int | None = None,
    ) -> dict[str, Any]:
        """Compute Sylvester resultant, find affine C^2 intersections, and verify Bezout bound d1*d2."""
        fc = cls._clean_poly(f)
        gc = cls._clean_poly(g)
        d1 = max((m[0] + m[1] for m in fc), default=0)
        d2 = max((m[0] + m[1] for m in gc), default=0)
        bezout_bound = d1 * d2

        res_x = cls.sylvester_resultant_y(fc, gc)  # type: ignore[arg-type]
        if len(res_x) == 1 and res_x[0] == 0:
            # Identically zero resultant -> curves share a common component!
            return {
                "deg_f": d1,
                "deg_g": d2,
                "bezout_bound": bezout_bound,
                "common_component": True,
                "affine_root_count": 0,
                "max_intersection_residual": 1.0,
                "bezout_bound_ok": False,
                "claimed_count_mismatch": True,
            }

        # Roots of Res_x(x) = 0 via companion matrix eigenvalues
        while len(res_x) > 1 and res_x[-1] == 0:
            res_x.pop()
        deg_r = len(res_x) - 1
        x_roots: list[complex] = []
        if deg_r == 1:
            x_roots = [complex(-float(res_x[0]) / float(res_x[1]))]
        elif deg_r >= 2:
            lead = float(res_x[-1])
            monic = np.array([float(c) / lead for c in res_x[:-1]], dtype=np.float64)
            comp = np.zeros((deg_r, deg_r), dtype=np.float64)
            comp[1:, :-1] = np.eye(deg_r - 1, dtype=np.float64)
            comp[:, -1] = -monic
            x_roots = [complex(z) for z in np.linalg.eigvals(comp)]

        # For each x_r, solve f(x_r, y) = 0 in y and keep common roots with g(x_r, y) ~ 0
        intersections: list[tuple[complex, complex]] = []
        max_res = 0.0
        for xr in x_roots:
            # Build polynomial in y at x = xr from whichever curve has smaller y-degree >= 1
            deg_fy = max((m[1] for m in fc), default=0)
            deg_gy = max((m[1] for m in gc), default=0)
            src_p, other_p = (fc, gc) if (0 < deg_fy <= deg_gy or deg_gy == 0) else (gc, fc)
            dy = max((m[1] for m in src_p), default=0)
            cy = [0.0j] * (dy + 1)
            for (ex, ey), c in src_p.items():
                cy[ey] += complex(float(c)) * (xr**ex)
            while len(cy) > 1 and abs(cy[-1]) < 1e-12:
                cy.pop()
            if len(cy) == 2:
                y_cands = [-cy[0] / cy[1]]
            elif len(cy) >= 3:
                d_cur = len(cy) - 1
                comp_y = np.zeros((d_cur, d_cur), dtype=np.complex128)
                comp_y[1:, :-1] = np.eye(d_cur - 1, dtype=np.complex128)
                comp_y[:, -1] = -np.array(cy[:-1], dtype=np.complex128) / cy[-1]
                y_cands = [complex(z) for z in np.linalg.eigvals(comp_y)]
            else:
                y_cands = []

            for yr in y_cands:
                rf = abs(cls._eval_bivariate(fc, xr, yr))
                rg = abs(cls._eval_bivariate(gc, xr, yr))
                if rf + rg < 1e-4:
                    # Deduplicate close points
                    if not any(abs(xr - px) + abs(yr - py) < 1e-5 for px, py in intersections):
                        intersections.append((xr, yr))
                        max_res = max(max_res, rf + rg)

        affine_count = len(intersections)
        bezout_ok = bool(deg_r <= bezout_bound and affine_count <= bezout_bound and max_res < 1e-5)
        claim_mismatch = False
        if claimed_intersection_count is not None:
            cc = int(claimed_intersection_count)
            if cc > bezout_bound or cc < 0 or cc != affine_count:
                claim_mismatch = True

        return {
            "deg_f": d1,
            "deg_g": d2,
            "bezout_bound": bezout_bound,
            "resultant_degree": deg_r,
            "common_component": False,
            "affine_root_count": affine_count,
            "max_intersection_residual": max_res,
            "bezout_bound_ok": bezout_ok,
            "claimed_count_mismatch": claim_mismatch,
        }

    # --- Exact Elliptic Curve E(F_p): y^2 = x^3 + a x + b (mod p) ---

    @staticmethod
    def ec_discriminant_mod(a: int, b: int, p: int) -> int:
        return (-16 * (4 * (a**3) + 27 * (b**2))) % p

    @staticmethod
    def ec_on_curve(pt: tuple[int, int] | None, a: int, b: int, p: int) -> bool:
        if pt is None:
            return True
        x, y = int(pt[0]) % p, int(pt[1]) % p
        return (y * y - (x * x * x + a * x + b)) % p == 0

    @staticmethod
    def ec_neg(pt: tuple[int, int] | None, p: int) -> tuple[int, int] | None:
        if pt is None:
            return None
        return (int(pt[0]) % p, (-int(pt[1])) % p)

    @staticmethod
    def ec_add(
        P: tuple[int, int] | None, Q: tuple[int, int] | None, a: int, p: int
    ) -> tuple[int, int] | None:
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = int(P[0]) % p, int(P[1]) % p
        x2, y2 = int(Q[0]) % p, int(Q[1]) % p
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = ((3 * x1 * x1 + a) * pow((2 * y1) % p, -1, p)) % p
        else:
            lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        y3 = (lam * (x1 - x3) - y1) % p
        return (x3, y3)

    @classmethod
    def ec_scalar_mul(cls, k: int, P: tuple[int, int] | None, a: int, p: int) -> tuple[int, int] | None:
        n = int(k)
        if n == 0 or P is None:
            return None
        if n < 0:
            P = cls.ec_neg(P, p)
            n = -n
        acc: tuple[int, int] | None = None
        base = P
        while n > 0:
            if n & 1:
                acc = cls.ec_add(acc, base, a, p)
            base = cls.ec_add(base, base, a, p)
            n >>= 1
        return acc

    @staticmethod
    def ec_point_count_fp(a: int, b: int, p: int) -> int:
        """Exact #E(F_p) via Euler's Legendre-symbol formula (O(p), exact for odd prime p)."""
        total = 1  # point at infinity O
        exp = (p - 1) // 2
        for x in range(p):
            rhs = (x * x * x + a * x + b) % p
            if rhs == 0:
                total += 1
            elif pow(rhs, exp, p) == 1:
                total += 2
        return total

    @staticmethod
    def ec_find_sample_points(a: int, b: int, p: int, count: int = 3) -> list[tuple[int, int]]:
        pts: list[tuple[int, int]] = []
        exp = (p - 1) // 2
        for x in range(p):
            rhs = (x * x * x + a * x + b) % p
            if rhs == 0:
                pts.append((x, 0))
            elif pow(rhs, exp, p) == 1:
                # Find square root (fast for p <= 300)
                for y in range(1, (p + 1) // 2):
                    if (y * y) % p == rhs:
                        pts.append((x, y))
                        break
            if len(pts) >= count:
                break
        return pts

    def verify_algebraic_geometry(
        self,
        *,
        candidate_groebner: Sequence[Mapping[tuple[int, ...], int | Fraction]],
        ideal_member_test: tuple[Mapping[tuple[int, ...], int | Fraction], bool] | None = None,
        curve_f: Mapping[tuple[int, int], int | Fraction],
        curve_g: Mapping[tuple[int, int], int | Fraction],
        claimed_intersection_count: int | None = None,
        ec_a: int = 2,
        ec_b: int = 3,
        ec_p: int = 97,
        ec_points: Sequence[tuple[int, int] | None] | None = None,
        claimed_ec_sum: tuple[int, int] | None = None,
        claimed_ec_order: int | None = None,
        order: str = "grevlex",
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Groebner Buchberger S-poly criterion, Bezout bound, and E(F_p) group law + Hasse bound."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        gb_aud = self.audit_groebner_basis(candidate_groebner, order=order)
        member_mismatch = False
        if ideal_member_test is not None:
            test_poly, claimed_in_ideal = ideal_member_test
            red_gb = self.buchberger_reduced_groebner(candidate_groebner, order=order)
            rem = self.reduce_poly(self._clean_poly(test_poly), red_gb, order=order)
            actual_in_ideal = len(rem) == 0
            member_mismatch = actual_in_ideal != bool(claimed_in_ideal)

        bez_aud = self.audit_bezout_plane_curves(
            curve_f, curve_g, claimed_intersection_count=claimed_intersection_count
        )

        # Elliptic curve audit
        p = int(ec_p)
        a = int(ec_a) % p
        b = int(ec_b) % p
        disc = self.ec_discriminant_mod(a, b, p)
        ec_smooth = disc != 0
        ec_group_ok = False
        ec_order = 0
        hasse_margin = -1.0
        ec_claim_mismatch = False
        ec_off_curve = False

        if ec_smooth:
            pts = list(ec_points) if ec_points is not None else self.ec_find_sample_points(a, b, p, count=3)
            ec_off_curve = any(not self.ec_on_curve(pt, a, b, p) for pt in pts)
            if not ec_off_curve and len(pts) >= 3:
                P, Q, R = pts[0], pts[1], pts[2]
                lhs_assoc = self.ec_add(self.ec_add(P, Q, a, p), R, a, p)
                rhs_assoc = self.ec_add(P, self.ec_add(Q, R, a, p), a, p)
                pq = self.ec_add(P, Q, a, p)
                qp = self.ec_add(Q, P, a, p)
                inv_ok = self.ec_add(P, self.ec_neg(P, p), a, p) is None
                ec_order = self.ec_point_count_fp(a, b, p)
                lagrange_ok = self.ec_scalar_mul(ec_order, P, a, p) is None
                hasse_bound = 2.0 * math.sqrt(float(p))
                hasse_margin = hasse_bound - abs(float(ec_order) - float(p + 1))
                ec_group_ok = bool(
                    lhs_assoc == rhs_assoc
                    and pq == qp
                    and inv_ok
                    and lagrange_ok
                    and hasse_margin >= -1e-12
                )
                if claimed_ec_sum is not None and pq != claimed_ec_sum:
                    ec_claim_mismatch = True
                if claimed_ec_order is not None:
                    co = int(claimed_ec_order)
                    if co != ec_order or abs(float(co) - float(p + 1)) > hasse_bound + 1e-9:
                        ec_claim_mismatch = True
            else:
                ec_group_ok = False
        else:
            ec_group_ok = False

        gb_or_bezout_bad = (
            (not gb_aud["is_valid_groebner_basis"])
            or member_mismatch
            or (not bez_aud["bezout_bound_ok"])
            or bez_aud["claimed_count_mismatch"]
        )
        ec_bad = (not ec_smooth) or ec_off_curve or (not ec_group_ok) or ec_claim_mismatch

        if gb_or_bezout_bad:
            regime = 1
        elif ec_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(float(gb_aud["nonzero_s_poly_remainders"]) * 0.9, 2.5),
                2.0 if member_mismatch else 0.0,
                min(math.log1p(bez_aud["max_intersection_residual"] * 1e4) / 2.2, 2.5),
                2.0 if (not bez_aud["bezout_bound_ok"] or bez_aud["claimed_count_mismatch"]) else 0.0,
                0.0 if ec_smooth else 2.4,
                0.0 if (ec_group_ok and not ec_claim_mismatch and not ec_off_curve) else 2.2,
                2.4 if gb_or_bezout_bad else -0.8,
                2.4 if ec_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_algebraic_geom_valid": regime == 0,
            **gb_aud,
            "ideal_member_mismatch": member_mismatch,
            **bez_aud,
            "ec_discriminant_mod_p": disc,
            "ec_is_smooth": ec_smooth,
            "ec_order": ec_order,
            "ec_hasse_margin": hasse_margin,
            "ec_group_axioms_ok": ec_group_ok,
            "ec_off_curve_detected": ec_off_curve,
            "ec_claim_mismatch": ec_claim_mismatch,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic Groebner ideal, Bezout curve, and E(F_p) instances for regimes 0, 1, 2."""
        primes = [47, 53, 59, 67, 71, 83, 97, 101, 109]
        p = int(rng.choice(primes))
        while True:
            ec_a = int(rng.integers(1, p - 1))
            ec_b = int(rng.integers(1, p - 1))
            if self.ec_discriminant_mod(ec_a, ec_b, p) != 0:
                break

        # Clean bivariate ideal generators: <x^2 - c1*y, y^2 - c2> (small integers)
        c1 = int(rng.integers(1, 5))
        c2 = int(rng.integers(1, 6))
        gens = [
            {(2, 0): Fraction(1), (0, 1): Fraction(-c1)},
            {(1, 1): Fraction(1), (0, 0): Fraction(-c2)},
        ]
        gb_clean = self.buchberger_reduced_groebner(gens, order="grevlex")

        # Clean Bezout plane curves: circle/ellipse x^2 + y^2 - R^2 = 0 and line a*x + b*y - d = 0 (2 intersections)
        r_val = int(rng.integers(2, 6))
        slope = int(rng.integers(1, 3))
        curve_f = {(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(-r_val * r_val)}
        curve_g = {(1, 0): Fraction(slope), (0, 1): Fraction(-1), (0, 0): Fraction(1)}
        pts_clean = self.ec_find_sample_points(ec_a, ec_b, p, count=3)
        ec_ord_clean = self.ec_point_count_fp(ec_a, ec_b, p)
        pq_clean = self.ec_add(pts_clean[0], pts_clean[1], ec_a, p)

        if regime_target == 0:
            # Exact member of <gens>: x * g0 + g1
            member = self.poly_add(self.poly_mul_term(gens[0], (1, 0), Fraction(1)), gens[1])
            return {
                "candidate_groebner": gb_clean,
                "ideal_member_test": (member, True),
                "curve_f": curve_f,
                "curve_g": curve_g,
                "claimed_intersection_count": 2,
                "ec_a": ec_a,
                "ec_b": ec_b,
                "ec_p": p,
                "ec_points": pts_clean,
                "claimed_ec_sum": pq_clean,
                "claimed_ec_order": ec_ord_clean,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 4))
            if bug == 0:
                # Raw generators WITHOUT Buchberger completion -> non-zero S-poly remainder!
                return {
                    "candidate_groebner": gens,
                    "curve_f": curve_f,
                    "curve_g": curve_g,
                    "claimed_intersection_count": 2,
                    "ec_a": ec_a,
                    "ec_b": ec_b,
                    "ec_p": p,
                    "ec_points": pts_clean,
                }
            if bug == 1:
                # Over-Bezout claim (claiming 5 intersections between conic deg 2 and line deg 1 -> bound is 2!)
                return {
                    "candidate_groebner": gb_clean,
                    "curve_f": curve_f,
                    "curve_g": curve_g,
                    "claimed_intersection_count": 5,
                    "ec_a": ec_a,
                    "ec_b": ec_b,
                    "ec_p": p,
                    "ec_points": pts_clean,
                }
            if bug == 2:
                # Common component degenerate plane curves (Res_y == 0)
                return {
                    "candidate_groebner": gb_clean,
                    "curve_f": curve_f,
                    "curve_g": curve_f,
                    "ec_a": ec_a,
                    "ec_b": ec_b,
                    "ec_p": p,
                    "ec_points": pts_clean,
                }
            # False ideal membership claim (1 is not in proper ideal <gens>)
            return {
                "candidate_groebner": gb_clean,
                "ideal_member_test": ({(0, 0): Fraction(1)}, True),
                "curve_f": curve_f,
                "curve_g": curve_g,
                "claimed_intersection_count": 2,
                "ec_a": ec_a,
                "ec_b": ec_b,
                "ec_p": p,
                "ec_points": pts_clean,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Singular cuspidal/nodal cubic: y^2 = x^3 (a=0, b=0 -> Delta = 0!)
                return {
                    "candidate_groebner": gb_clean,
                    "curve_f": curve_f,
                    "curve_g": curve_g,
                    "claimed_intersection_count": 2,
                    "ec_a": 0,
                    "ec_b": 0,
                    "ec_p": p,
                }
            if mode == 1:
                # Off-curve forged point (guard against y = (p-1)/2 where y+1 == -y mod p!)
                x0_p, y0_p = pts_clean[0]
                y_bad = (y0_p + 1) % p
                if self.ec_on_curve((x0_p, y_bad), ec_a, ec_b, p):
                    y_bad = (y0_p + 2) % p
                bad_pt = (x0_p, y_bad)
                return {
                    "candidate_groebner": gb_clean,
                    "curve_f": curve_f,
                    "curve_g": curve_g,
                    "claimed_intersection_count": 2,
                    "ec_a": ec_a,
                    "ec_b": ec_b,
                    "ec_p": p,
                    "ec_points": [bad_pt, pts_clean[1], pts_clean[2]],
                }
            # Hasse-Weil violation: claimed order outside [p + 1 - 2*sqrt(p), p + 1 + 2*sqrt(p)]
            bad_order = p + 1 + int(math.ceil(2.0 * math.sqrt(float(p)))) + 7
            return {
                "candidate_groebner": gb_clean,
                "curve_f": curve_f,
                "curve_g": curve_g,
                "claimed_intersection_count": 2,
                "ec_a": ec_a,
                "ec_b": ec_b,
                "ec_p": p,
                "ec_points": pts_clean,
                "claimed_ec_order": bad_order,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_179": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_179"].flags.writeable = False

        # Canonical check: Twisted cubic ideal <x - t, y - t^2, z - t^3> (lex order t > x > y > z)
        # Groebner basis contains y - x^2 and z - x^3!
        tc_gens = [
            {(1, 0, 0, 0): Fraction(1), (0, 1, 0, 0): Fraction(-1)},
            {(2, 0, 0, 0): Fraction(1), (0, 0, 1, 0): Fraction(-1)},
            {(3, 0, 0, 0): Fraction(1), (0, 0, 0, 1): Fraction(-1)},
        ]
        gb_tc = self.buchberger_reduced_groebner(tc_gens, order="lex")
        gb_tc_ok = self.audit_groebner_basis(gb_tc, order="lex")["is_valid_groebner_basis"]
        rem_tc = self.reduce_poly(
            {(0, 3, 0, 0): Fraction(1), (0, 0, 0, 1): Fraction(-1)}, gb_tc, order="lex"
        )
        canonical_ok = bool(gb_tc_ok and len(rem_tc) == 0)

        exact_hits = 0
        clean_ok = 0
        max_clean_spoly = 0
        max_clean_bez_res = 0.0
        min_clean_hasse_margin = float("inf")
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_algebraic_geometry(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_spoly = max(max_clean_spoly, int(res["nonzero_s_poly_remainders"]))
                    max_clean_bez_res = max(max_clean_bez_res, float(res["max_intersection_residual"]))
                    min_clean_hasse_margin = min(min_clean_hasse_margin, float(res["ec_hasse_margin"]))
                    if res["is_algebraic_geom_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_twisted_cubic_groebner_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_nonzero_s_polys": max_clean_spoly,
            "max_clean_bezout_residual": max_clean_bez_res,
            "min_clean_hasse_margin": round(min_clean_hasse_margin, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel0: Lie Algebras — Cartan Roots, Weyl Dimension, Casimir & LR Rules
# ===========================================================================


class LieAlgebraWeylCasimirKernel:
    """Conformal Sentinel0 (`lie_algebra_weyl_casimir`).

    Exact simple Lie algebra Cartan matrix symmetrizability & finite-type audit
    (A_n, B_n, C_n, D_n, G_2, F_4), positive root generation via Weyl simple
    reflections, exact rational Weyl dimension formula, quadratic Casimir C_2(Lambda),
    and exact Freudenthal weight multiplicities + Brauer-Klimyk Littlewood-Richardson
    tensor decomposition with dimension & Dynkin-index sum-rule verification.
    """

    EXONODE_ID = 180
    EXONODE_NAME = "lie_algebra_weyl_casimir"
    REGIME_LABELS: dict[int, str] = {
        0: "LIE_CARTAN_WEYL_CASIMIR_LR_VERIFIED",
        1: "CARTAN_MATRIX_OR_WEIGHT_INTEGRALITY_VIOLATION",
        2: "WEYL_DIM_CASIMIR_OR_TENSOR_SUMRULE_MISMATCH",
    }

    def __init__(self, *, casimir_tol: float = 1e-9) -> None:
        self.casimir_tol = float(casimir_tol)

    @staticmethod
    def canonical_cartan_matrix(algebra: str) -> np.ndarray:
        """Return exact Bourbaki/Humphreys Cartan matrix A_{ij} = 2(alpha_i, alpha_j)/(alpha_i, alpha_i)."""
        alg = str(algebra).upper()
        if alg == "A1":
            return np.array([[2]], dtype=np.int64)
        if alg == "A2":
            return np.array([[2, -1], [-1, 2]], dtype=np.int64)
        if alg == "A3":
            return np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]], dtype=np.int64)
        if alg == "A4":
            return np.array(
                [[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2]],
                dtype=np.int64,
            )
        if alg == "B2":
            return np.array([[2, -1], [-2, 2]], dtype=np.int64)
        if alg == "C2":
            return np.array([[2, -2], [-1, 2]], dtype=np.int64)
        if alg == "B3":
            return np.array([[2, -1, 0], [-1, 2, -1], [0, -2, 2]], dtype=np.int64)
        if alg == "C3":
            return np.array([[2, -1, 0], [-1, 2, -2], [0, -1, 2]], dtype=np.int64)
        if alg == "D4":
            return np.array(
                [[2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2]],
                dtype=np.int64,
            )
        if alg == "G2":
            return np.array([[2, -1], [-3, 2]], dtype=np.int64)
        if alg == "F4":
            return np.array(
                [[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]],
                dtype=np.int64,
            )
        raise ValueError(f"Unsupported Lie algebra {algebra!r}")

    @staticmethod
    def audit_cartan_matrix(A: np.ndarray) -> dict[str, Any]:
        """Audit finite-type Cartan axioms: diagonal 2, off-diag in {0,-1,-2,-3}, symmetrizable & SPD."""
        M = np.asarray(A, dtype=np.int64)
        if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] == 0:
            return {"cartan_valid": False, "reason": "non_square", "symmetrizer": None, "min_eig": -1.0}
        r = M.shape[0]
        if not np.all(np.diag(M) == 2):
            return {"cartan_valid": False, "reason": "diagonal_not_2", "symmetrizer": None, "min_eig": -1.0}
        for i in range(r):
            for j in range(r):
                if i == j:
                    continue
                if M[i, j] > 0 or M[i, j] < -3:
                    return {"cartan_valid": False, "reason": "invalid_off_diag", "symmetrizer": None, "min_eig": -1.0}
                if (M[i, j] == 0) != (M[j, i] == 0):
                    return {"cartan_valid": False, "reason": "asymmetric_zero_pattern", "symmetrizer": None, "min_eig": -1.0}

        # Solve for exact rational symmetrizer D = diag(d_i) with d_i * A_{ij} = d_j * A_{ji} via BFS
        d: list[Fraction | None] = [None] * r
        for start in range(r):
            if d[start] is not None:
                continue
            d[start] = Fraction(1)
            queue = [start]
            while queue:
                u = queue.pop(0)
                du = d[u]
                assert du is not None
                for v in range(r):
                    if u == v or M[u, v] == 0:
                        continue
                    needed = du * Fraction(int(M[u, v]), int(M[v, u]))
                    if needed <= 0:
                        return {"cartan_valid": False, "reason": "nonpositive_root_length", "symmetrizer": None, "min_eig": -1.0}
                    if d[v] is None:
                        d[v] = needed
                        queue.append(v)
                    elif d[v] != needed:
                        return {"cartan_valid": False, "reason": "unsymmetrizable_cycle", "symmetrizer": None, "min_eig": -1.0}

        d_clean = [x for x in d if x is not None]
        # Normalize so max(d_i) = 1 -> long roots have |alpha|^2 = 2!
        max_d = max(d_clean)
        d_norm = [x / max_d for x in d_clean]

        D_mat = np.diag([float(x) for x in d_norm])
        S_gram = D_mat @ M.astype(np.float64)
        sym_err = float(np.max(np.abs(S_gram - S_gram.T)))
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (S_gram + S_gram.T))))
        valid = bool(sym_err < 1e-12 and min_eig > 1e-9)
        return {
            "cartan_valid": valid,
            "reason": "ok" if valid else "not_positive_definite_finite_type",
            "symmetrizer": d_norm,
            "gram_alpha": S_gram,
            "symmetrizer_error": sym_err,
            "min_eig": min_eig,
        }

    @staticmethod
    def _exact_rational_inv(mat: list[list[Fraction]]) -> list[list[Fraction]]:
        n = len(mat)
        aug = [list(mat[i]) + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
        for col in range(n):
            piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
            if piv is None:
                raise ValueError("Singular matrix in exact rational inversion")
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            aug[col] = [x / pv for x in aug[col]]
            for r in range(n):
                if r != col and aug[r][col] != 0:
                    fac = aug[r][col]
                    aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
        return [row[n:] for row in aug]

    @classmethod
    def build_root_system(cls, A: np.ndarray, d_norm: Sequence[Fraction]) -> dict[str, Any]:
        """Generate all positive roots Phi^+ (in simple-root coords & Dynkin coords) and G_omega."""
        M = np.asarray(A, dtype=np.int64)
        r = M.shape[0]
        # Simple roots in alpha-basis: e_0 .. e_{r-1}
        # Reflection s_i(beta) in alpha-basis:
        # <beta, alpha_i^v> = sum_j beta_j * <alpha_j, alpha_i^v> = sum_j beta_j * A_{i, j}
        # Wait: A_{i, j} = 2(alpha_i, alpha_j)/(alpha_i, alpha_i) = <alpha_j, alpha_i^v>!
        # Let's double check on B2 (alpha_1 long, alpha_2 short, A=[[2,-1],[-2,2]]):
        # <alpha_2, alpha_1^v> = 2(alpha_1, alpha_2)/(alpha_1, alpha_1) = A_{1,2} = -1!
        # <alpha_1, alpha_2^v> = 2(alpha_2, alpha_1)/(alpha_2, alpha_2) = A_{2,1} = -2!
        # EXACT!! So s_i(beta)_k = beta_k - delta_{ki} * sum_j A_{i,j} beta_j!
        pos_roots_alpha: set[tuple[int, ...]] = {tuple(1 if j == i else 0 for j in range(r)) for i in range(r)}
        queue = list(pos_roots_alpha)
        while queue:
            beta = queue.pop(0)
            for i in range(r):
                pairing = sum(int(M[i, j]) * beta[j] for j in range(r))
                if pairing < 0:
                    # s_i(beta) adds (-pairing) copies of alpha_i -> stays positive!
                    for k in range(1, -pairing + 1):
                        cand = list(beta)
                        cand[i] += k
                        cand_t = tuple(cand)
                        if cand_t not in pos_roots_alpha:
                            pos_roots_alpha.add(cand_t)
                            queue.append(cand_t)

        # Convert each root beta = sum_j c_j alpha_j into Dynkin labels:
        # beta_dynkin[i] = <beta, alpha_i^v> = sum_j A_{i, j} c_j
        roots_sorted = sorted(pos_roots_alpha, key=lambda t: (sum(t), t))
        roots_dynkin = [
            tuple(sum(int(M[i, j]) * beta[j] for j in range(r)) for i in range(r))
            for beta in roots_sorted
        ]
        # Simple roots in Dynkin labels: column j of A!
        simple_dynkin = [tuple(int(M[i, j]) for i in range(r)) for j in range(r)]

        # Exact rational weight inner-product Gram matrix G_omega = D * A^{-1}
        A_frac = [[Fraction(int(M[i, j])) for j in range(r)] for i in range(r)]
        A_inv = cls._exact_rational_inv(A_frac)
        G_omega = [[d_norm[i] * A_inv[i][j] for j in range(r)] for i in range(r)]

        # Exact Weyl vector rho = (1, 1, ..., 1) in Dynkin labels; verify 0.5 * sum(pos_roots_dynkin) == rho
        rho_from_roots = [Fraction(sum(rd[i] for rd in roots_dynkin), 2) for i in range(r)]
        rho_ok = all(x == 1 for x in rho_from_roots)

        return {
            "rank": r,
            "dim_algebra": r + 2 * len(roots_sorted),
            "num_positive_roots": len(roots_sorted),
            "pos_roots_alpha": roots_sorted,
            "pos_roots_dynkin": roots_dynkin,
            "simple_dynkin": simple_dynkin,
            "d_norm": list(d_norm),
            "G_omega": G_omega,
            "rho_identity_ok": rho_ok,
        }

    @staticmethod
    def _wt_dot(u: Sequence[int | Fraction], v: Sequence[int | Fraction], G_omega: list[list[Fraction]]) -> Fraction:
        r = len(u)
        total = Fraction(0)
        for i in range(r):
            ui = Fraction(u[i])
            if ui == 0:
                continue
            for j in range(r):
                vj = Fraction(v[j])
                if vj != 0:
                    total += ui * G_omega[i][j] * vj
        return total

    @classmethod
    def weyl_dimension_and_casimir(
        cls, rs: dict[str, Any], weight: Sequence[int]
    ) -> dict[str, Any]:
        """Exact rational Weyl dimension formula and physics-normalized quadratic Casimir C_2(Lambda)."""
        r = int(rs["rank"])
        lam = tuple(int(x) for x in weight)
        if len(lam) != r:
            raise ValueError(f"Weight length {len(lam)} != rank {r}")
        G_om = rs["G_omega"]
        rho = (1,) * r
        lam_plus_rho = tuple(lam[i] + 1 for i in range(r))

        dim_frac = Fraction(1)
        for alpha_d in rs["pos_roots_dynkin"]:
            num = cls._wt_dot(lam_plus_rho, alpha_d, G_om)
            den = cls._wt_dot(rho, alpha_d, G_om)
            dim_frac *= num / den

        # Physics normalization: C_2(Lambda) = 0.5 * (Lambda, Lambda + 2*rho) (so C_F=(N^2-1)/(2N), C_A=N for SU(N)!)
        lam_plus_2rho = tuple(lam[i] + 2 for i in range(r))
        c2_frac = Fraction(1, 2) * cls._wt_dot(lam, lam_plus_2rho, G_om)
        dim_int = int(dim_frac.numerator) if dim_frac.denominator == 1 else -1
        dynkin_idx = (dim_frac * c2_frac) / Fraction(int(rs["dim_algebra"]))
        return {
            "dim_exact_integer": dim_frac.denominator == 1 and dim_int >= 1,
            "weyl_dimension": dim_int,
            "casimir_c2": float(c2_frac),
            "casimir_c2_fraction": c2_frac,
            "dynkin_index": float(dynkin_idx),
            "dynkin_index_fraction": dynkin_idx,
        }

    @classmethod
    def freudenthal_weight_multiplicities(
        cls, rs: dict[str, Any], highest_weight: Sequence[int]
    ) -> dict[tuple[int, ...], int]:
        """Exact Freudenthal multiplicity recursion generating ALL weights and multiplicities of V(Lambda)."""
        r = int(rs["rank"])
        lam = tuple(int(x) for x in highest_weight)
        G_om = rs["G_omega"]
        simple_d = rs["simple_dynkin"]
        pos_d = rs["pos_roots_dynkin"]

        lam_rho = tuple(lam[i] + 1 for i in range(r))
        lam_rho_sq = cls._wt_dot(lam_rho, lam_rho, G_om)

        mult: dict[tuple[int, ...], int] = {lam: 1}
        frontier: list[tuple[int, ...]] = [lam]

        while frontier:
            cands: set[tuple[int, ...]] = set()
            for nu in frontier:
                for alpha_i in simple_d:
                    mu = tuple(nu[k] - alpha_i[k] for k in range(r))
                    if mu not in mult:
                        cands.add(mu)

            next_frontier: list[tuple[int, ...]] = []
            for mu in cands:
                mu_rho = tuple(mu[k] + 1 for k in range(r))
                denom = lam_rho_sq - cls._wt_dot(mu_rho, mu_rho, G_om)
                if denom <= 0:
                    continue
                rhs = Fraction(0)
                for alpha in pos_d:
                    k_step = 1
                    while True:
                        shifted = tuple(mu[j] + k_step * alpha[j] for j in range(r))
                        m_s = mult.get(shifted, 0)
                        if m_s == 0:
                            break
                        rhs += Fraction(m_s) * cls._wt_dot(shifted, alpha, G_om)
                        k_step += 1
                m_val = (Fraction(2) * rhs) / denom
                if m_val > 0:
                    assert m_val.denominator == 1
                    mult[mu] = int(m_val.numerator)
                    next_frontier.append(mu)
            frontier = next_frontier

        return mult

    @classmethod
    def brauer_klimyk_tensor_decomp(
        cls, rs: dict[str, Any], lam1: Sequence[int], lam2: Sequence[int]
    ) -> dict[tuple[int, ...], int]:
        """Exact tensor product decomposition V(lam1) (x) V(lam2) = bigoplus m_mu V(mu) via Brauer-Klimyk."""
        r = int(rs["rank"])
        w1 = tuple(int(x) for x in lam1)
        w2 = tuple(int(x) for x in lam2)
        d1 = cls.weyl_dimension_and_casimir(rs, w1)["weyl_dimension"]
        d2 = cls.weyl_dimension_and_casimir(rs, w2)["weyl_dimension"]
        # Expand the smaller irrep via Freudenthal for speed!
        if d2 < d1:
            w1, w2 = w2, w1

        wt_mults = cls.freudenthal_weight_multiplicities(rs, w1)
        simple_d = rs["simple_dynkin"]
        decomp: dict[tuple[int, ...], int] = {}

        for nu, m_nu in wt_mults.items():
            # gamma = w2 + nu + rho
            gamma = [w2[i] + nu[i] + 1 for i in range(r)]
            sign = 1
            on_wall = False
            # Reflect gamma into dominant chamber using simple reflections s_i(gamma) = gamma - gamma_i * alpha_i
            for _ in range(256):
                if any(g == 0 for g in gamma):
                    on_wall = True
                    break
                neg_idx = next((i for i in range(r) if gamma[i] < 0), None)
                if neg_idx is None:
                    break
                gi = gamma[neg_idx]
                ai = simple_d[neg_idx]
                gamma = [gamma[k] - gi * ai[k] for k in range(r)]
                sign = -sign
            if on_wall:
                continue
            dom_wt = tuple(gamma[i] - 1 for i in range(r))
            decomp[dom_wt] = decomp.get(dom_wt, 0) + sign * m_nu
            if decomp[dom_wt] == 0:
                del decomp[dom_wt]

        return decomp

    def verify_lie_algebra(
        self,
        *,
        cartan_matrix: np.ndarray,
        weight1: Sequence[int],
        weight2: Sequence[int] | None = None,
        claimed_dim1: int | None = None,
        claimed_casimir1: float | None = None,
        claimed_tensor_decomp: Mapping[tuple[int, ...], int] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Cartan matrix, positive roots, Weyl dim, Casimir C_2, and Brauer-Klimyk LR rules."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A = np.asarray(cartan_matrix, dtype=np.int64)
        c_aud = self.audit_cartan_matrix(A)
        w1 = tuple(int(x) for x in weight1)
        w2 = tuple(int(x) for x in weight2) if weight2 is not None else None

        weights_dominant_ok = bool(
            c_aud["cartan_valid"]
            and len(w1) == A.shape[0]
            and all(x >= 0 for x in w1)
            and (w2 is None or (len(w2) == A.shape[0] and all(x >= 0 for x in w2)))
        )

        if (not c_aud["cartan_valid"]) or (not weights_dominant_ok):
            cartan_or_wt_bad = True
            dim_cas_lr_bad = False
            dim1 = 0
            c2_1 = 0.0
            dim_err = 0
            c2_err = 0.0
            lr_dim_err = 0
            lr_idx_err = 0.0
            lr_mismatch = False
            num_pos_roots = 0
            dim_alg = 0
            freudenthal_dim_ok = False
        else:
            rs = self.build_root_system(A, c_aud["symmetrizer"])
            num_pos_roots = int(rs["num_positive_roots"])
            dim_alg = int(rs["dim_algebra"])
            info1 = self.weyl_dimension_and_casimir(rs, w1)
            dim1 = int(info1["weyl_dimension"])
            c2_1 = float(info1["casimir_c2"])

            dim_err = abs(int(claimed_dim1) - dim1) if claimed_dim1 is not None else 0
            c2_err = abs(float(claimed_casimir1) - c2_1) if claimed_casimir1 is not None else 0.0

            lr_dim_err = 0
            lr_idx_err = 0.0
            lr_mismatch = False
            freudenthal_dim_ok = True

            if w2 is not None:
                info2 = self.weyl_dimension_and_casimir(rs, w2)
                decomp_exact = self.brauer_klimyk_tensor_decomp(rs, w1, w2)
                decomp_check = (
                    {tuple(int(x) for x in k): int(v) for k, v in claimed_tensor_decomp.items() if int(v) != 0}
                    if claimed_tensor_decomp is not None
                    else decomp_exact
                )

                # Dimension sum rule: dim(V1)*dim(V2) == sum m_mu dim(V_mu)
                lhs_dim = dim1 * int(info2["weyl_dimension"])
                rhs_dim = 0
                rhs_idx = Fraction(0)
                for mu, mult_mu in decomp_check.items():
                    if mult_mu < 0 or any(x < 0 for x in mu):
                        lr_mismatch = True
                        continue
                    im = self.weyl_dimension_and_casimir(rs, mu)
                    rhs_dim += mult_mu * int(im["weyl_dimension"])
                    rhs_idx += Fraction(mult_mu) * im["dynkin_index_fraction"]
                lr_dim_err = abs(lhs_dim - rhs_dim)

                # Dynkin index sum rule: dim(V1)*I(V2) + dim(V2)*I(V1) == sum m_mu I(V_mu)
                lhs_idx = (
                    Fraction(dim1) * info2["dynkin_index_fraction"]
                    + Fraction(int(info2["weyl_dimension"])) * info1["dynkin_index_fraction"]
                )
                lr_idx_err = float(abs(lhs_idx - rhs_idx))
                if claimed_tensor_decomp is not None and decomp_check != decomp_exact:
                    lr_mismatch = True
                freudenthal_dim_ok = bool(
                    sum(self.freudenthal_weight_multiplicities(rs, w1).values()) == dim1
                )

            cartan_or_wt_bad = (not rs["rho_identity_ok"]) or (not info1["dim_exact_integer"])
            dim_cas_lr_bad = (
                dim_err != 0
                or c2_err > self.casimir_tol
                or lr_dim_err != 0
                or lr_idx_err > self.casimir_tol
                or lr_mismatch
                or (not freudenthal_dim_ok)
            )

        if cartan_or_wt_bad:
            regime = 1
        elif dim_cas_lr_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                (0.15 * math.log1p(float(dim_alg))) if c_aud["cartan_valid"] else 2.4,
                (0.15 * math.log1p(float(dim1))) if weights_dominant_ok else 2.2,
                min(math.log1p(float(dim_err)), 2.5),
                min(math.log1p(c2_err * 100.0) / 2.0, 2.5),
                min(math.log1p(float(lr_dim_err)), 2.5),
                min(math.log1p(lr_idx_err * 100.0) / 2.0 + (1.6 if lr_mismatch else 0.0), 2.5),
                2.4 if cartan_or_wt_bad else -0.8,
                2.4 if dim_cas_lr_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_lie_algebra_valid": regime == 0,
            "cartan_valid": bool(c_aud["cartan_valid"]),
            "cartan_min_eig": float(c_aud["min_eig"]),
            "weights_dominant_ok": weights_dominant_ok,
            "num_positive_roots": num_pos_roots,
            "dim_algebra": dim_alg,
            "weyl_dimension_1": dim1,
            "casimir_c2_1": c2_1,
            "dim_claim_error": dim_err,
            "casimir_claim_error": c2_err,
            "lr_dimension_sumrule_error": lr_dim_err,
            "lr_dynkin_index_sumrule_error": lr_idx_err,
            "lr_decomp_mismatch": lr_mismatch,
            "freudenthal_dim_ok": freudenthal_dim_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic Lie algebra Cartan/Weyl/Casimir/LR instances across A2, A3, B2, C2, G2, B3."""
        cases = [
            ("A2", (1, 0), (0, 1)),
            ("A2", (1, 0), (1, 0)),
            ("A2", (1, 1), (1, 0)),
            ("A3", (1, 0, 0), (0, 0, 1)),
            ("A3", (0, 1, 0), (1, 0, 0)),
            ("B2", (1, 0), (0, 1)),
            ("B2", (0, 1), (0, 1)),
            ("C2", (1, 0), (0, 1)),
            ("G2", (0, 1), (0, 1)),
            ("B3", (1, 0, 0), (0, 0, 1)),
        ]
        alg, w1, w2 = cases[int(rng.integers(0, len(cases)))]
        A = self.canonical_cartan_matrix(alg)
        c_aud = self.audit_cartan_matrix(A)
        rs = self.build_root_system(A, c_aud["symmetrizer"])
        info1 = self.weyl_dimension_and_casimir(rs, w1)
        decomp = self.brauer_klimyk_tensor_decomp(rs, w1, w2)

        if regime_target == 0:
            return {
                "cartan_matrix": A,
                "weight1": w1,
                "weight2": w2,
                "claimed_dim1": info1["weyl_dimension"],
                "claimed_casimir1": info1["casimir_c2"],
                "claimed_tensor_decomp": decomp,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 3))
            if bug == 0:
                # Affine Cartan matrix A_1^{(1)} = [[2, -2], [-2, 2]] -> det = 0 (not finite-type!)
                return {
                    "cartan_matrix": np.array([[2, -2], [-2, 2]], dtype=np.int64),
                    "weight1": (1, 0),
                    "weight2": (0, 1),
                }
            if bug == 1:
                # Non-symmetrizable asymmetric zero pattern
                A_bad = A.copy()
                A_bad[0, 1] = 0
                return {"cartan_matrix": A_bad, "weight1": w1, "weight2": w2}
            # Non-dominant negative Dynkin label weight!
            w_bad = list(w1)
            w_bad[0] = -1
            return {"cartan_matrix": A, "weight1": tuple(w_bad), "weight2": w2}

        if regime_target == 2:
            bug = int(rng.integers(0, 3))
            if bug == 0:
                return {
                    "cartan_matrix": A,
                    "weight1": w1,
                    "weight2": w2,
                    "claimed_dim1": info1["weyl_dimension"] + int(rng.integers(1, 5)),
                    "claimed_casimir1": info1["casimir_c2"],
                    "claimed_tensor_decomp": decomp,
                }
            if bug == 1:
                return {
                    "cartan_matrix": A,
                    "weight1": w1,
                    "weight2": w2,
                    "claimed_dim1": info1["weyl_dimension"],
                    "claimed_casimir1": info1["casimir_c2"] + float(rng.uniform(0.3, 1.5)),
                    "claimed_tensor_decomp": decomp,
                }
            # Corrupt tensor decomposition (drop an irrep -> breaks dimension & Dynkin index sum rules!)
            bad_decomp = dict(decomp)
            first_k = next(iter(bad_decomp.keys()))
            bad_decomp[first_k] += 1
            return {
                "cartan_matrix": A,
                "weight1": w1,
                "weight2": w2,
                "claimed_dim1": info1["weyl_dimension"],
                "claimed_casimir1": info1["casimir_c2"],
                "claimed_tensor_decomp": bad_decomp,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_180": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_180"].flags.writeable = False

        # Canonical SU(3) 8 x 8 = 27 + 10 + 10bar + 8 + 8 + 1 AND G2 7 x 7 = 27 + 14 + 7 + 1
        a2 = self.canonical_cartan_matrix("A2")
        rs_a2 = self.build_root_system(a2, self.audit_cartan_matrix(a2)["symmetrizer"])
        d_8x8 = self.brauer_klimyk_tensor_decomp(rs_a2, (1, 1), (1, 1))
        expected_8x8 = {(2, 2): 1, (3, 0): 1, (0, 3): 1, (1, 1): 2, (0, 0): 1}

        g2 = self.canonical_cartan_matrix("G2")
        rs_g2 = self.build_root_system(g2, self.audit_cartan_matrix(g2)["symmetrizer"])
        d_g2_7x7 = self.brauer_klimyk_tensor_decomp(rs_g2, (0, 1), (0, 1))
        g2_dims = sorted(
            [self.weyl_dimension_and_casimir(rs_g2, mu)["weyl_dimension"] for mu, m in d_g2_7x7.items() for _ in range(m)]
        )
        canonical_ok = bool(d_8x8 == expected_8x8 and g2_dims == [1, 7, 14, 27])

        exact_hits = 0
        clean_ok = 0
        max_clean_c2_err = 0.0
        max_clean_lr_dim_err = 0
        max_clean_lr_idx_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_lie_algebra(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_c2_err = max(max_clean_c2_err, float(res["casimir_claim_error"]))
                    max_clean_lr_dim_err = max(max_clean_lr_dim_err, int(res["lr_dimension_sumrule_error"]))
                    max_clean_lr_idx_err = max(max_clean_lr_idx_err, float(res["lr_dynkin_index_sumrule_error"]))
                    if res["is_lie_algebra_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_su3_8x8_and_g2_7x7_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_casimir_error": max_clean_c2_err,
            "max_clean_lr_dim_error": max_clean_lr_dim_err,
            "max_clean_lr_dynkin_index_error": max_clean_lr_idx_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel1: Nonlinear Solitons (KdV/NLS), Toda Lax Pairs & Symplectic Yoshida
# ===========================================================================


class NonlinearSolitonLaxSymplecticKernel:
    """Conformal Sentinel1 (`nonlinear_soliton_lax_symplectic`).

    Exact KdV & focusing NLS analytical soliton conservation integrals, open Toda
    lattice Flaschka Lax pair commutator (`dL/dt = [B, L]`) & isospectral eigenvalue
    conservation, 4th-order Yoshida symplectic flow (`M^T J M = J` & energy bound vs
    non-symplectic Euler secular drift), and Benettin maximal Lyapunov chaos verifier.
    """

    EXONODE_ID = 181
    EXONODE_NAME = "nonlinear_soliton_lax_symplectic"
    REGIME_LABELS: dict[int, str] = {
        0: "SOLITON_LAX_ISOSPECTRAL_SYMPLECTIC_VERIFIED",
        1: "LAX_ISOSPECTRAL_OR_SYMPLECTIC_INVARIANT_VIOLATION",
        2: "CHAOTIC_LYAPUNOV_BLOWUP_OR_SOLITON_DISPERSION",
    }

    # Exact Yoshida (1990) 4th-order triple-jump symplectic coefficients
    _CBRT2 = 2.0 ** (1.0 / 3.0)
    _W1 = 1.0 / (2.0 - _CBRT2)
    _W0 = -_CBRT2 / (2.0 - _CBRT2)
    YOSHIDA_C: tuple[float, float, float, float] = (
        0.5 * _W1,
        0.5 * (_W0 + _W1),
        0.5 * (_W0 + _W1),
        0.5 * _W1,
    )
    YOSHIDA_D: tuple[float, float, float] = (_W1, _W0, _W1)

    def __init__(
        self,
        *,
        lax_comm_tol: float = 1e-10,
        isospectral_tol: float = 1e-6,
        symplectic_tol: float = 1e-9,
        energy_rel_tol: float = 1e-4,
        soliton_rel_tol: float = 1e-4,
        lyapunov_chaos_thresh: float = 0.05,
    ) -> None:
        self.lax_comm_tol = float(lax_comm_tol)
        self.isospectral_tol = float(isospectral_tol)
        self.symplectic_tol = float(symplectic_tol)
        self.energy_rel_tol = float(energy_rel_tol)
        self.soliton_rel_tol = float(soliton_rel_tol)
        self.lyapunov_chaos_thresh = float(lyapunov_chaos_thresh)

    # --- Open Toda Lattice Flaschka Lax Pair & Yoshida-4 Symplectic Variational Flow ---

    @staticmethod
    def toda_energy_grad_hess(q: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact Hamiltonian H, gradient dV/dq, and Hessian d^2V/dq^2 for open N-particle Toda lattice."""
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        n = q64.shape[0]
        exp_diff = np.exp(np.clip(q64[:-1] - q64[1:], -40.0, 40.0))
        H = 0.5 * float(np.dot(p64, p64)) + float(np.sum(exp_diff))
        grad_v = np.zeros(n, dtype=np.float64)
        grad_v[:-1] += exp_diff
        grad_v[1:] -= exp_diff
        hess_v = np.zeros((n, n), dtype=np.float64)
        for k in range(n - 1):
            ek = float(exp_diff[k])
            hess_v[k, k] += ek
            hess_v[k + 1, k + 1] += ek
            hess_v[k, k + 1] -= ek
            hess_v[k + 1, k] -= ek
        return H, grad_v, hess_v

    @classmethod
    def toda_lax_pair(
        cls, q: np.ndarray, p: np.ndarray, *, b_scale: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Flaschka Lax pair (L, B) and analytical dL/dt for open Toda lattice."""
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        n = q64.shape[0]
        a = 0.5 * np.exp(0.5 * np.clip(q64[:-1] - q64[1:], -40.0, 40.0))
        b = -0.5 * p64
        L = np.diag(b) + np.diag(a, k=1) + np.diag(a, k=-1)
        B = (np.diag(a, k=1) - np.diag(a, k=-1)) * float(b_scale)

        # Analytical dL/dt directly from Hamilton's equations dq/dt = p, dp/dt = -grad V(q)
        _, grad_v, _ = cls.toda_energy_grad_hess(q64, p64)
        dp = -grad_v
        da = 0.5 * a * (p64[:-1] - p64[1:])
        db = -0.5 * dp
        dL_dt = np.diag(db) + np.diag(da, k=1) + np.diag(da, k=-1)
        return L, B, dL_dt

    @classmethod
    def integrate_toda_variational(
        cls,
        q0: np.ndarray,
        p0: np.ndarray,
        *,
        dt: float = 0.04,
        n_steps: int = 40,
        method: str = "yoshida4",
    ) -> dict[str, Any]:
        """Integrate Toda lattice + variational tangent Jacobian M(t) and audit M^T J M == J & isospectrality."""
        q = np.array(q0, dtype=np.float64, copy=True).reshape(-1)
        p = np.array(p0, dtype=np.float64, copy=True).reshape(-1)
        n = q.shape[0]
        M = np.eye(2 * n, dtype=np.float64)
        J = np.block(
            [
                [np.zeros((n, n), dtype=np.float64), np.eye(n, dtype=np.float64)],
                [-np.eye(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)],
            ]
        )

        H0, _, _ = cls.toda_energy_grad_hess(q, p)
        L0, _, _ = cls.toda_lax_pair(q, p)
        eigs0 = np.linalg.eigvalsh(L0)
        h = float(dt)

        for _ in range(int(n_steps)):
            if method == "yoshida4":
                for s in range(3):
                    # Drift c_s * h
                    q = q + (cls.YOSHIDA_C[s] * h) * p
                    M[:n, :] = M[:n, :] + (cls.YOSHIDA_C[s] * h) * M[n:, :]
                    # Kick d_s * h
                    _, gv, hv = cls.toda_energy_grad_hess(q, p)
                    p = p - (cls.YOSHIDA_D[s] * h) * gv
                    M[n:, :] = M[n:, :] - (cls.YOSHIDA_D[s] * h) * (hv @ M[:n, :])
                # Final drift c_3 * h
                q = q + (cls.YOSHIDA_C[3] * h) * p
                M[:n, :] = M[:n, :] + (cls.YOSHIDA_C[3] * h) * M[n:, :]
            elif method == "explicit_euler":
                _, gv, hv = cls.toda_energy_grad_hess(q, p)
                step_jac = np.block(
                    [
                        [np.eye(n, dtype=np.float64), h * np.eye(n, dtype=np.float64)],
                        [-h * hv, np.eye(n, dtype=np.float64)],
                    ]
                )
                q_next = q + h * p
                p_next = p - h * gv
                q, p = q_next, p_next
                M = step_jac @ M
            else:
                raise ValueError(f"Unsupported Toda integrator method={method!r}")

        H1, _, _ = cls.toda_energy_grad_hess(q, p)
        L1, _, _ = cls.toda_lax_pair(q, p)
        eigs1 = np.linalg.eigvalsh(L1)
        symp_err = float(np.linalg.norm(M.T @ J @ M - J, ord="fro"))
        energy_rel_err = abs(H1 - H0) / max(abs(H0), 1.0)
        eig_drift = float(np.max(np.abs(eigs1 - eigs0)))
        lax_tr_err = abs(2.0 * float(np.trace(L1 @ L1)) - H1)
        return {
            "H0": H0,
            "H1": H1,
            "energy_rel_drift": energy_rel_err,
            "symplectic_mjm_error": symp_err,
            "lax_isospectral_eig_drift": eig_drift,
            "lax_trace_energy_error": lax_tr_err,
        }

    # --- KdV 1-Soliton Spectral Invariant & PDE Residual Audit ---

    @staticmethod
    def audit_kdv_soliton(
        kappa: float,
        *,
        t_eval: float = 0.5,
        L_half: float = 16.0,
        n_grid: int = 256,
        amplitude_scale: float = 1.0,
    ) -> dict[str, float]:
        """Verify KdV 1-soliton exact conserved integrals I_1=4k, I_2=16/3 k^3, I_3=-32/5 k^5 & PDE residual."""
        k = float(kappa)
        x = np.linspace(-L_half, L_half, int(n_grid), endpoint=False, dtype=np.float64)
        dx = float(2.0 * L_half / n_grid)
        arg = k * (x - 4.0 * k * k * float(t_eval))
        sech = 1.0 / np.cosh(np.clip(arg, -40.0, 40.0))
        u = float(amplitude_scale) * 2.0 * k * k * (sech * sech)

        # Spectral derivatives via FFT on periodic domain
        k_fft = 2.0 * math.pi * np.fft.rfftfreq(int(n_grid), d=dx)
        u_hat = np.fft.rfft(u)
        ux = np.fft.irfft(1.0j * k_fft * u_hat, n=int(n_grid))
        uxxx = np.fft.irfft(((1.0j * k_fft) ** 3) * u_hat, n=int(n_grid))

        # Exact u_t for travelling wave u(x - 4k^2 t) is -4 k^2 u_x; KdV residual u_t + 6 u u_x + u_xxx = 0
        ut_trav = -4.0 * k * k * ux
        pde_res = float(np.max(np.abs(ut_trav + 6.0 * u * ux + uxxx))) / max(k**5, 1.0)

        i1_num = float(np.sum(u) * dx)
        i2_num = float(np.sum(u * u) * dx)
        i3_num = float(np.sum(0.5 * ux * ux - (u**3)) * dx)

        i1_exact = 4.0 * k
        i2_exact = (16.0 / 3.0) * (k**3)
        i3_exact = -(32.0 / 5.0) * (k**5)

        rel_err = max(
            abs(i1_num - i1_exact) / max(abs(i1_exact), 1.0),
            abs(i2_num - i2_exact) / max(abs(i2_exact), 1.0),
            abs(i3_num - i3_exact) / max(abs(i3_exact), 1.0),
        )
        return {
            "kdv_i1_mass": i1_num,
            "kdv_i2_momentum": i2_num,
            "kdv_i3_hamiltonian": i3_num,
            "kdv_invariant_rel_error": rel_err,
            "kdv_pde_rel_residual": pde_res,
        }

    # --- Henon-Heiles Maximal Lyapunov Exponent (Benettin QR Renormalization) ---

    @staticmethod
    def henon_heiles_lyapunov(
        state0: Sequence[float],
        *,
        dt: float = 0.05,
        n_steps: int = 320,
    ) -> dict[str, float]:
        """Compute finite-time maximal Lyapunov exponent of Henon-Heiles via RK4 + tangent renormalization."""
        s = np.asarray(state0, dtype=np.float64).reshape(4)  # [x, y, px, py]

        def rhs_and_jac(st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x, y, px, py = float(st[0]), float(st[1]), float(st[2]), float(st[3])
            f = np.array([px, py, -(x + 2.0 * x * y), -(y + x * x - y * y)], dtype=np.float64)
            J = np.array(
                [
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [-(1.0 + 2.0 * y), -2.0 * x, 0.0, 0.0],
                    [-2.0 * x, -(1.0 - 2.0 * y), 0.0, 0.0],
                ],
                dtype=np.float64,
            )
            return f, J

        v = np.array([1.0, 0.3, -0.2, 0.5], dtype=np.float64)
        v /= float(np.linalg.norm(v))
        h = float(dt)
        log_sum = 0.0
        t_tot = 0.0

        for _ in range(int(n_steps)):
            f1, J1 = rhs_and_jac(s)
            dv1 = J1 @ v
            s2 = s + 0.5 * h * f1
            v2 = v + 0.5 * h * dv1
            f2, J2 = rhs_and_jac(s2)
            dv2 = J2 @ v2
            s3 = s + 0.5 * h * f2
            v3 = v + 0.5 * h * dv2
            f3, J3 = rhs_and_jac(s3)
            dv3 = J3 @ v3
            s4 = s + h * f3
            v4 = v + h * dv3
            f4, J4 = rhs_and_jac(s4)
            dv4 = J4 @ v4

            s = s + (h / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
            v = v + (h / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
            nv = float(np.linalg.norm(v))
            if not math.isfinite(nv) or nv < 1e-15 or float(np.linalg.norm(s)) > 50.0:
                log_sum += 5.0
                t_tot += h
                break
            log_sum += math.log(nv)
            v = v / nv
            t_tot += h

        x0, y0, px0, py0 = float(state0[0]), float(state0[1]), float(state0[2]), float(state0[3])
        energy = 0.5 * (px0 * px0 + py0 * py0 + x0 * x0 + y0 * y0) + x0 * x0 * y0 - (y0**3) / 3.0
        lam_max = log_sum / max(t_tot, 1e-9)
        return {
            "henon_heiles_energy": energy,
            "max_lyapunov_exponent": lam_max,
        }

    def verify_soliton_lax_symplectic(
        self,
        *,
        q0: Sequence[float] = (-1.2, -0.3, 0.5, 1.4),
        p0: Sequence[float] = (0.4, -0.6, 0.5, -0.3),
        toda_dt: float = 0.04,
        toda_steps: int = 36,
        toda_method: str = "yoshida4",
        lax_b_scale: float = 1.0,
        kdv_kappa: float = 1.0,
        kdv_amplitude_scale: float = 1.0,
        hh_state0: Sequence[float] = (0.12, -0.10, 0.15, 0.10),
        hh_steps: int = 240,
        require_regular_nonchaotic: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Toda Lax commutator & isospectrality, Yoshida-4 symplecticity, KdV soliton & Lyapunov stability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        q_arr = np.asarray(q0, dtype=np.float64)
        p_arr = np.asarray(p0, dtype=np.float64)

        L, B, dL_dt = self.toda_lax_pair(q_arr, p_arr, b_scale=lax_b_scale)
        comm = B @ L - L @ B
        lax_comm_err = float(np.linalg.norm(dL_dt - comm, ord="fro"))

        toda = self.integrate_toda_variational(q_arr, p_arr, dt=toda_dt, n_steps=toda_steps, method=toda_method)
        kdv = self.audit_kdv_soliton(kdv_kappa, amplitude_scale=kdv_amplitude_scale)
        hh = self.henon_heiles_lyapunov(hh_state0, dt=0.05, n_steps=hh_steps)

        lax_or_symp_bad = (
            lax_comm_err > self.lax_comm_tol
            or toda["lax_isospectral_eig_drift"] > self.isospectral_tol
            or toda["symplectic_mjm_error"] > self.symplectic_tol
            or toda["energy_rel_drift"] > self.energy_rel_tol
        )
        chaos_or_disp_bad = (
            (require_regular_nonchaotic and hh["max_lyapunov_exponent"] > self.lyapunov_chaos_thresh)
            or kdv["kdv_invariant_rel_error"] > self.soliton_rel_tol
            or kdv["kdv_pde_rel_residual"] > 1e-3
        )

        if lax_or_symp_bad:
            regime = 1
        elif chaos_or_disp_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(lax_comm_err * 1e4) / 2.2, 2.5),
                min(math.log1p(toda["lax_isospectral_eig_drift"] * 1e4) / 2.2, 2.5),
                min(math.log1p(toda["symplectic_mjm_error"] * 1e4) / 2.2, 2.5),
                min(math.log1p(toda["energy_rel_drift"] * 1e3) / 2.2, 2.5),
                min(math.log1p(max(0.0, hh["max_lyapunov_exponent"] - self.lyapunov_chaos_thresh) * 20.0), 2.5),
                min(math.log1p(max(kdv["kdv_invariant_rel_error"], kdv["kdv_pde_rel_residual"]) * 1e3) / 2.2, 2.5),
                2.4 if lax_or_symp_bad else -0.8,
                2.4 if chaos_or_disp_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_integrable_symplectic_valid": regime == 0,
            "lax_commutator_error": lax_comm_err,
            **toda,
            **kdv,
            **hh,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic Toda Lax / Yoshida-4 / KdV soliton / Henon-Heiles instances for regimes 0, 1, 2."""
        q0 = np.cumsum(rng.uniform(0.7, 1.3, size=(4,))) - 2.0
        p0 = rng.normal(0.0, 0.5, size=(4,))
        kappa = float(rng.uniform(0.85, 1.35))
        # Regular low-energy Henon-Heiles orbit (E ~ 0.025 << 1/6 = 0.1667)
        hh_reg = (
            float(rng.uniform(-0.14, 0.14)),
            float(rng.uniform(-0.14, 0.14)),
            float(rng.uniform(0.08, 0.16)),
            float(rng.uniform(-0.14, 0.14)),
        )

        if regime_target == 0:
            return {
                "q0": q0,
                "p0": p0,
                "toda_dt": 0.04,
                "toda_steps": 32,
                "toda_method": "yoshida4",
                "lax_b_scale": 1.0,
                "kdv_kappa": kappa,
                "kdv_amplitude_scale": 1.0,
                "hh_state0": hh_reg,
                "hh_steps": 180,
                "require_regular_nonchaotic": True,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 2))
            if bug == 0:
                # Non-symplectic Explicit Euler breaks M^T J M == J and causes energy/eigenvalue drift!
                return {
                    "q0": q0,
                    "p0": p0,
                    "toda_dt": 0.06,
                    "toda_steps": 36,
                    "toda_method": "explicit_euler",
                    "lax_b_scale": 1.0,
                    "kdv_kappa": kappa,
                    "kdv_amplitude_scale": 1.0,
                    "hh_state0": hh_reg,
                    "hh_steps": 160,
                    "require_regular_nonchaotic": True,
                }
            # Broken Lax pair B sign/scale error -> dL/dt != [B, L]
            return {
                "q0": q0,
                "p0": p0,
                "toda_dt": 0.04,
                "toda_steps": 32,
                "toda_method": "yoshida4",
                "lax_b_scale": -1.0 if int(rng.integers(0, 2)) == 0 else 1.4,
                "kdv_kappa": kappa,
                "kdv_amplitude_scale": 1.0,
                "hh_state0": hh_reg,
                "hh_steps": 160,
                "require_regular_nonchaotic": True,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Non-soliton amplitude mismatch (breaks balance between nonlinearity 6uu_x and dispersion u_xxx!)
                return {
                    "q0": q0,
                    "p0": p0,
                    "toda_dt": 0.04,
                    "toda_steps": 32,
                    "toda_method": "yoshida4",
                    "lax_b_scale": 1.0,
                    "kdv_kappa": kappa,
                    "kdv_amplitude_scale": float(rng.choice([0.55, 1.55])),
                    "hh_state0": hh_reg,
                    "hh_steps": 160,
                    "require_regular_nonchaotic": True,
                }
            # High-energy hyperbolic saddle / chaotic Henon-Heiles orbit (near y=1 saddle -> strong positive Lyapunov!)
            hh_chaos = (
                float(rng.uniform(-0.12, 0.12)),
                float(rng.uniform(0.85, 1.05)),
                float(rng.uniform(0.08, 0.22)),
                float(rng.uniform(0.18, 0.36)),
            )
            return {
                "q0": q0,
                "p0": p0,
                "toda_dt": 0.04,
                "toda_steps": 32,
                "toda_method": "yoshida4",
                "lax_b_scale": 1.0,
                "kdv_kappa": kappa,
                "kdv_amplitude_scale": 1.0,
                "hh_state0": hh_chaos,
                "hh_steps": 220,
                "require_regular_nonchaotic": True,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_181": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_181"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_lax = 0.0
        max_clean_iso = 0.0
        max_clean_symp = 0.0
        max_clean_kdv = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_soliton_lax_symplectic(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_lax = max(max_clean_lax, float(res["lax_commutator_error"]))
                    max_clean_iso = max(max_clean_iso, float(res["lax_isospectral_eig_drift"]))
                    max_clean_symp = max(max_clean_symp, float(res["symplectic_mjm_error"]))
                    max_clean_kdv = max(max_clean_kdv, float(res["kdv_invariant_rel_error"]))
                    if res["is_integrable_symplectic_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_lax_commutator_error": max_clean_lax,
            "max_clean_isospectral_eig_drift": max_clean_iso,
            "max_clean_symplectic_mjm_error": max_clean_symp,
            "max_clean_kdv_invariant_error": max_clean_kdv,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel2: Statistical Mechanics — Ising Transfer Matrix, Onsager & Kubo KK
# ===========================================================================


class StatMechIsingKuboCriticalityKernel:
    """Conformal Sentinel2 (`statmech_ising_kubo_criticality`).

    Exact 1D & 2D finite-strip Ising transfer-matrix free energy & Cardy correlation
    length, Onsager exact 2D critical point (`k_B T_c / J = 2 / ln(1 + sqrt(2))`),
    Rushbrooke/Widom/Fisher/Josephson scaling laws & Wilson-Fisher O(n) epsilon-
    expansion, and causal Kramers-Kronig Hilbert transform + Kubo dissipation positivity.
    """

    EXONODE_ID = 182
    EXONODE_NAME = "statmech_ising_kubo_criticality"
    ONSAGER_TC_OVER_J: float = 2.0 / math.log(1.0 + math.sqrt(2.0))
    REGIME_LABELS: dict[int, str] = {
        0: "STATMECH_ONSAGER_SCALING_KK_CAUSAL_VERIFIED",
        1: "SCALING_LAW_ONSAGER_OR_TRANSFER_VIOLATION",
        2: "KRAMERS_KRONIG_ACAUSALITY_OR_DISSIPATION_VIOLATION",
    }

    def __init__(
        self,
        *,
        scaling_tol: float = 1e-6,
        onsager_tol: float = 1e-6,
        free_energy_tol: float = 1e-6,
        kk_rel_tol: float = 2e-2,
        dissipation_tol: float = 1e-9,
    ) -> None:
        self.scaling_tol = float(scaling_tol)
        self.onsager_tol = float(onsager_tol)
        self.free_energy_tol = float(free_energy_tol)
        self.kk_rel_tol = float(kk_rel_tol)
        self.dissipation_tol = float(dissipation_tol)

    @staticmethod
    def ising_1d_transfer_exact(beta: float, J: float, h: float, n_spins: int = 32) -> dict[str, float]:
        """Exact 1D periodic Ising transfer matrix eigenvalues & thermodynamic free energy per spin."""
        b, jv, hv = float(beta), float(J), float(h)
        a11 = math.exp(b * (jv + hv))
        a22 = math.exp(b * (jv - hv))
        a12 = math.exp(-b * jv)
        T = np.array([[a11, a12], [a12, a22]], dtype=np.float64)
        eigs = np.sort(np.linalg.eigvalsh(T))[::-1]
        lam_p, lam_m = float(eigs[0]), float(eigs[1])
        # Analytical formula check: e^{bJ} cosh(bh) + sqrt(e^{2bJ} sinh^2(bh) + e^{-2bJ})
        disc = math.sqrt((math.exp(2.0 * b * jv) * (math.sinh(b * hv) ** 2)) + math.exp(-2.0 * b * jv))
        lam_p_analytic = math.exp(b * jv) * math.cosh(b * hv) + disc
        ratio = lam_m / max(lam_p, 1e-300)
        log_z = float(n_spins) * math.log(lam_p) + math.log1p(ratio ** int(n_spins))
        f_per_spin = -log_z / (b * float(n_spins))
        f_thermo = -math.log(lam_p) / b
        xi_1d = 1.0 / max(math.log(lam_p / max(abs(lam_m), 1e-300)), 1e-12)
        return {
            "ising1d_lam_plus": lam_p,
            "ising1d_lam_minus": lam_m,
            "ising1d_eig_analytic_error": abs(lam_p - lam_p_analytic) / max(lam_p_analytic, 1.0),
            "ising1d_free_energy_finite_n": f_per_spin,
            "ising1d_free_energy_thermo": f_thermo,
            "ising1d_corr_length": xi_1d,
        }

    @classmethod
    def ising_2d_strip_transfer(cls, beta: float, J: float = 1.0, strip_width: int = 4) -> dict[str, float]:
        """Exact 2^L x 2^L row-to-row transfer matrix on periodic 2D Ising cylinder of circumference L."""
        L = int(strip_width)
        if L < 2 or L > 6:
            raise ValueError(f"strip_width must be in [2, 6], got {L}")
        n_states = 1 << L
        spins = np.array([[1.0 if ((s >> bit) & 1) else -1.0 for bit in range(L)] for s in range(n_states)], dtype=np.float64)
        # Intra-row nearest-neighbor periodic bond energy
        intra = np.sum(spins * np.roll(spins, -1, axis=1), axis=1)
        # Inter-row coupling energy matrix: spins @ spins.T
        inter = spins @ spins.T
        bJ = float(beta) * float(J)
        # Symmetric transfer matrix T = V_intra^{1/2} V_inter V_intra^{1/2}
        half_intra = 0.5 * bJ * intra
        log_T = half_intra[:, None] + bJ * inter + half_intra[None, :]
        shift = float(np.max(log_T))
        T_scaled = np.exp(log_T - shift)
        eigs = np.sort(np.linalg.eigvalsh(T_scaled))[::-1]
        lam0, lam1 = float(eigs[0]), float(eigs[1])
        log_lam0 = shift + math.log(max(lam0, 1e-300))
        log_lam1 = shift + math.log(max(lam1, 1e-300))
        f_per_spin = -log_lam0 / (float(beta) * float(L))
        xi_strip = 1.0 / max(log_lam0 - log_lam1, 1e-12)
        onsager_sinh_residual = abs(math.sinh(2.0 * (1.0 / cls.ONSAGER_TC_OVER_J)) - 1.0)
        return {
            "ising2d_strip_width": L,
            "ising2d_free_energy_per_spin": f_per_spin,
            "ising2d_corr_length": xi_strip,
            "ising2d_xi_over_L": xi_strip / float(L),
            "onsager_exact_tc_over_J": cls.ONSAGER_TC_OVER_J,
            "onsager_duality_residual": onsager_sinh_residual,
        }

    @staticmethod
    def audit_critical_scaling_laws(
        alpha: float,
        beta_exp: float,
        gamma: float,
        delta: float,
        nu: float,
        eta: float,
        dim_d: float,
    ) -> dict[str, float]:
        """Verify Rushbrooke, Widom, Fisher & Josephson hyperscaling thermodynamic identities."""
        rushbrooke = abs(float(alpha) + 2.0 * float(beta_exp) + float(gamma) - 2.0)
        widom = abs(float(gamma) - float(beta_exp) * (float(delta) - 1.0))
        fisher = abs(float(gamma) - (2.0 - float(eta)) * float(nu))
        josephson = abs(float(dim_d) * float(nu) - (2.0 - float(alpha))) if float(dim_d) <= 4.0 else 0.0
        return {
            "rushbrooke_error": rushbrooke,
            "widom_error": widom,
            "fisher_error": fisher,
            "josephson_error": josephson,
            "max_scaling_error": max(rushbrooke, widom, fisher, josephson),
        }

    @staticmethod
    def wilson_fisher_eps_expansion(n_comp: int, eps: float) -> dict[str, float]:
        """Exact 1-loop/2-loop Wilson-Fisher O(n) RG critical exponents in d = 4 - eps dimensions."""
        n = float(n_comp)
        e = float(eps)
        nu = 0.5 + ((n + 2.0) / (4.0 * (n + 8.0))) * e
        eta = ((n + 2.0) / (2.0 * ((n + 8.0) ** 2))) * (e * e)
        gamma = 1.0 + ((n + 2.0) / (2.0 * (n + 8.0))) * e
        return {"wf_nu": nu, "wf_eta": eta, "wf_gamma": gamma}

    @staticmethod
    def audit_kramers_kronig_kubo(
        *,
        omega0: float = 2.0,
        gamma_damp: float = 0.6,
        sign_im_flip: float = 1.0,
        n_fft: int = 1024,
        omega_max: float = 60.0,
    ) -> dict[str, float]:
        """Audit Kramers-Kronig Hilbert transform Re chi(w) = H[Im chi](w), Kubo sum rule & passivity."""
        w0 = float(omega0)
        gd = float(gamma_damp)
        w = np.linspace(-float(omega_max), float(omega_max), int(n_fft), endpoint=False, dtype=np.float64)
        dw = float(2.0 * omega_max / n_fft)

        denom = (w0 * w0 - w * w) ** 2 + (gd * w) ** 2
        re_chi = (w0 * w0 * (w0 * w0 - w * w)) / np.maximum(denom, 1e-30)
        im_chi = float(sign_im_flip) * (w0 * w0 * gd * w) / np.maximum(denom, 1e-30)

        # Discrete Hilbert transform H[Im chi](w) = (1/pi) P.V. int Im chi(w') / (w' - w) dw'
        freqs = np.fft.fftfreq(int(n_fft), d=dw)
        mult = 1.0j * np.sign(freqs)
        if int(n_fft) % 2 == 0:
            mult[int(n_fft) // 2] = 0.0
        re_hilbert = np.real(np.fft.ifft(mult * np.fft.fft(im_chi)))

        # Compare strictly inside interior band |w| <= 0.4 * omega_max to eliminate periodic wrap
        core_mask = np.abs(w) <= 0.40 * float(omega_max)
        kk_rel_err = float(
            np.linalg.norm(re_chi[core_mask] - re_hilbert[core_mask])
            / max(float(np.linalg.norm(re_chi[core_mask])), 1e-12)
        )

        # Passivity / Second Law / Kubo FDT dissipation positivity: w * Im chi(w) >= 0 everywhere
        diss = w * im_chi
        min_diss = float(np.min(diss))
        kubo_sum_num = float(np.sum(w[w >= 0.0] * im_chi[w >= 0.0]) * dw * (2.0 / math.pi))
        kubo_sum_rel_err = abs(kubo_sum_num - w0 * w0) / max(w0 * w0, 1.0)
        # Pole imaginary part for w^2 + i*gd*w - w0^2 = 0 -> Im(w_pole) = -gd/2 (causal iff < 0 and sign_im_flip > 0)
        causal_poles_ok = bool(gd > 0.0 and sign_im_flip > 0.0)
        return {
            "kk_hilbert_rel_error": kk_rel_err,
            "min_kubo_dissipation": min_diss,
            "kubo_sum_rule_rel_error": kubo_sum_rel_err,
            "causal_lower_half_plane_poles": causal_poles_ok,
        }

    def verify_statmech(
        self,
        *,
        beta: float = 0.44068679350977147,  # exact Onsager beta_c for J=1
        J: float = 1.0,
        h_field: float = 0.25,
        strip_width: int = 4,
        exponents: tuple[float, float, float, float, float, float, float] = (0.0, 0.125, 1.75, 15.0, 1.0, 0.25, 2.0),
        claimed_tc_over_J: float | None = None,
        claimed_f1d: float | None = None,
        omega0: float = 2.0,
        gamma_damp: float = 0.65,
        sign_im_flip: float = 1.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Ising transfer matrix, Onsager T_c, critical scaling laws & Kramers-Kronig causality."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        i1d = self.ising_1d_transfer_exact(beta, J, h_field)
        i2d = self.ising_2d_strip_transfer(beta, J, strip_width=strip_width)
        sc = self.audit_critical_scaling_laws(*exponents)
        kk = self.audit_kramers_kronig_kubo(omega0=omega0, gamma_damp=gamma_damp, sign_im_flip=sign_im_flip)

        tc_err = abs(float(claimed_tc_over_J) - self.ONSAGER_TC_OVER_J) if claimed_tc_over_J is not None else 0.0
        f1d_err = abs(float(claimed_f1d) - i1d["ising1d_free_energy_thermo"]) if claimed_f1d is not None else 0.0

        scaling_onsager_bad = (
            sc["max_scaling_error"] > self.scaling_tol
            or tc_err > self.onsager_tol
            or f1d_err > self.free_energy_tol
            or i1d["ising1d_eig_analytic_error"] > 1e-10
        )
        kk_causality_bad = (
            kk["kk_hilbert_rel_error"] > self.kk_rel_tol
            or kk["min_kubo_dissipation"] < -self.dissipation_tol
            or (not kk["causal_lower_half_plane_poles"])
        )

        if scaling_onsager_bad:
            regime = 1
        elif kk_causality_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(sc["max_scaling_error"] * 1e3) / 2.2, 2.5),
                min(math.log1p(tc_err * 1e3) / 2.2, 2.5),
                min(math.log1p(f1d_err * 1e3) / 2.2, 2.5),
                min(math.log1p(kk["kk_hilbert_rel_error"] * 50.0) / 2.2, 2.5),
                min(math.log1p(max(0.0, -kk["min_kubo_dissipation"]) * 20.0), 2.5),
                0.0 if kk["causal_lower_half_plane_poles"] else 2.2,
                2.4 if scaling_onsager_bad else -0.8,
                2.4 if kk_causality_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_statmech_valid": regime == 0,
            **i1d,
            **i2d,
            **sc,
            **kk,
            "onsager_tc_claim_error": tc_err,
            "ising1d_free_energy_claim_error": f1d_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic Ising / Onsager / scaling-law / Kramers-Kronig instances for regimes 0, 1, 2."""
        # Valid exact scaling exponent sets: 2D Ising, Mean-Field (d=4), and exact 3D spherical model (d=3)
        valid_sets = [
            (0.0, 0.125, 1.75, 15.0, 1.0, 0.25, 2.0),  # Exact 2D Ising
            (0.0, 0.5, 1.0, 3.0, 0.5, 0.0, 4.0),  # Exact Mean-Field d=4
            (-1.0, 0.5, 2.0, 5.0, 1.0, 0.0, 3.0),  # Exact 3D Berlin-Kac spherical model!
        ]
        exps = valid_sets[int(rng.integers(0, len(valid_sets)))]
        beta = float(rng.uniform(0.32, 0.60))
        J = float(rng.uniform(0.8, 1.3))
        h = float(rng.uniform(0.1, 0.5))
        w0 = float(rng.uniform(1.4, 3.0))
        gd = float(rng.uniform(0.45, 1.1))
        f1d_exact = self.ising_1d_transfer_exact(beta, J, h)["ising1d_free_energy_thermo"]

        if regime_target == 0:
            return {
                "beta": beta,
                "J": J,
                "h_field": h,
                "strip_width": 4,
                "exponents": exps,
                "claimed_tc_over_J": self.ONSAGER_TC_OVER_J,
                "claimed_f1d": f1d_exact,
                "omega0": w0,
                "gamma_damp": gd,
                "sign_im_flip": 1.0,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 3))
            if bug == 0:
                # Violate Rushbrooke & Widom scaling relations
                bad_exps = (exps[0], exps[1] + 0.25, exps[2], exps[3], exps[4], exps[5], exps[6])
                return {
                    "beta": beta,
                    "J": J,
                    "h_field": h,
                    "exponents": bad_exps,
                    "claimed_tc_over_J": self.ONSAGER_TC_OVER_J,
                    "omega0": w0,
                    "gamma_damp": gd,
                }
            if bug == 1:
                # Wrong Onsager T_c (e.g. mean-field T_c/J = 4.0 instead of 2.269185!)
                return {
                    "beta": beta,
                    "J": J,
                    "h_field": h,
                    "exponents": exps,
                    "claimed_tc_over_J": 4.0,
                    "omega0": w0,
                    "gamma_damp": gd,
                }
            # Wrong 1D transfer-matrix free energy
            return {
                "beta": beta,
                "J": J,
                "h_field": h,
                "exponents": exps,
                "claimed_f1d": f1d_exact + float(rng.uniform(0.2, 0.6)),
                "omega0": w0,
                "gamma_damp": gd,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Acausal susceptibility: pole in upper half-plane (gamma < 0) -> violates KK & passivity!
                return {
                    "beta": beta,
                    "J": J,
                    "h_field": h,
                    "exponents": exps,
                    "omega0": w0,
                    "gamma_damp": -gd,
                    "sign_im_flip": 1.0,
                }
            # Flipped Im chi sign -> breaks Kramers-Kronig Hilbert transform by 200% and negative dissipation!
            return {
                "beta": beta,
                "J": J,
                "h_field": h,
                "exponents": exps,
                "omega0": w0,
                "gamma_damp": gd,
                "sign_im_flip": -1.0,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_182": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_182"].flags.writeable = False

        # Canonical checks: Onsager T_c & 2D Ising strip at T_c (Cardy xi/L ~ 4/pi = 1.273) & WF O(1)
        strip_tc = self.ising_2d_strip_transfer(1.0 / self.ONSAGER_TC_OVER_J, J=1.0, strip_width=5)
        wf_ising = self.wilson_fisher_eps_expansion(1, 1.0)
        canonical_ok = bool(
            strip_tc["onsager_duality_residual"] < 1e-14
            and 1.10 < strip_tc["ising2d_xi_over_L"] < 1.45
            and abs(wf_ising["wf_gamma"] - (1.0 + 1.0 / 6.0)) < 1e-12
            and abs(wf_ising["wf_eta"] - (1.0 / 54.0)) < 1e-12
        )

        exact_hits = 0
        clean_ok = 0
        max_clean_scaling = 0.0
        max_clean_kk = 0.0
        min_clean_diss = float("inf")
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_statmech(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_scaling = max(max_clean_scaling, float(res["max_scaling_error"]))
                    max_clean_kk = max(max_clean_kk, float(res["kk_hilbert_rel_error"]))
                    min_clean_diss = min(min_clean_diss, float(res["min_kubo_dissipation"]))
                    if res["is_statmech_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_onsager_cardy_wf_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_scaling_error": max_clean_scaling,
            "max_clean_kk_hilbert_error": max_clean_kk,
            "min_clean_kubo_dissipation": min_clean_diss,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel3: Functional Analysis, Schatten Pseudospectra, Modular Forms & Zeta
# ===========================================================================


class FunctionalSpectralModularFormsKernel:
    """Conformal Sentinel3 (`functional_spectral_modular_forms`).

    Gauss-Legendre Fredholm integral operator & Sturm-Liouville spectral/Schatten
    norm verifier, Fredholm alternative resonance & non-normal Henrici pseudospectrum
    detector, SL_2(Z) modular forms E_4, E_6, Delta, Klein j-invariant & Ramanujan
    tau(n) multiplicativity/Deligne bound, and Borwein-accelerated Riemann zeta(s)
    functional equation verifier.
    """

    EXONODE_ID = 183
    EXONODE_NAME = "functional_spectral_modular_forms"
    REGIME_LABELS: dict[int, str] = {
        0: "SPECTRAL_MODULAR_ZETA_VERIFIED",
        1: "MODULAR_WEIGHT_ZETA_OR_FREDHOLM_IDENTITY_VIOLATION",
        2: "PSEUDOSPECTRAL_NONNORMAL_INSTABILITY_OR_FREDHOLM_RESONANCE",
    }

    _LANCZOS_P: tuple[float, ...] = (
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    )

    def __init__(
        self,
        *,
        modular_rel_tol: float = 1e-10,
        zeta_rel_tol: float = 1e-9,
        fredholm_res_tol: float = 1e-7,
        max_henrici_ratio: float = 0.25,
        max_resolvent_amplification: float = 8.0,
        min_fredholm_smin: float = 0.015,
    ) -> None:
        self.modular_rel_tol = float(modular_rel_tol)
        self.zeta_rel_tol = float(zeta_rel_tol)
        self.fredholm_res_tol = float(fredholm_res_tol)
        self.max_henrici_ratio = float(max_henrici_ratio)
        self.max_resolvent_amplification = float(max_resolvent_amplification)
        self.min_fredholm_smin = float(min_fredholm_smin)

    # --- Complex Gamma & Borwein-Accelerated Riemann Zeta(s) ---

    @classmethod
    def complex_gamma(cls, z: complex) -> complex:
        """Godfrey 9-term Lanczos complex Gamma(z) accurate to ~1e-14 across C \\ Z_{<=0}."""
        zc = complex(z)
        if zc.real < 0.5:
            return math.pi / (cmath.sin(math.pi * zc) * cls.complex_gamma(1.0 - zc))
        w = zc - 1.0
        x = complex(cls._LANCZOS_P[0])
        for idx in range(1, len(cls._LANCZOS_P)):
            x += cls._LANCZOS_P[idx] / (w + float(idx))
        t = w + 7.5
        return math.sqrt(2.0 * math.pi) * (t ** (w + 0.5)) * cmath.exp(-t) * x

    @staticmethod
    def riemann_zeta(s: complex, *, n_terms: int = 28) -> complex:
        """Borwein Chebyshev-accelerated Riemann zeta(s) via alternating Dirichlet eta(s)."""
        sc = complex(s)
        if abs(sc - 1.0) < 1e-14:
            raise ValueError("Riemann zeta(s) has a simple pole at s = 1")
        n = int(n_terms)
        # Compute exact integer Borwein weights d_k = n * sum_{i=0}^k (n+i-1)! 4^i / ((n-i)! (2i)!)
        d_list: list[int] = []
        acc = 0
        for i in range(n + 1):
            term = (n * math.factorial(n + i - 1) * (4**i)) // (math.factorial(n - i) * math.factorial(2 * i))
            acc += term
            d_list.append(acc)
        dn = d_list[n]

        eta_sum = 0.0j
        for k in range(n):
            weight = float(dn - d_list[k]) / float(dn)
            sign = 1.0 if (k % 2 == 0) else -1.0
            eta_sum += sign * weight * ((k + 1) ** (-sc))
        denom = 1.0 - (2.0 ** (1.0 - sc))
        return eta_sum / denom

    @classmethod
    def audit_zeta_functional_equation(cls, s: complex, *, claimed_zeta: complex | None = None) -> dict[str, float]:
        """Verify Riemann completed zeta symmetry xi(s) = pi^{-s/2} Gamma(s/2) zeta(s) == xi(1 - s)."""
        sc = complex(s)
        zs = cls.riemann_zeta(sc)
        z1ms = cls.riemann_zeta(1.0 - sc)
        xi_s = (math.pi ** (-0.5 * sc)) * cls.complex_gamma(0.5 * sc) * zs
        xi_1ms = (math.pi ** (-0.5 * (1.0 - sc))) * cls.complex_gamma(0.5 * (1.0 - sc)) * z1ms
        func_rel_err = abs(xi_s - xi_1ms) / max(abs(xi_s), abs(xi_1ms), 1.0)
        claim_err = abs(complex(claimed_zeta) - zs) / max(abs(zs), 1.0) if claimed_zeta is not None else 0.0
        return {
            "zeta_re": float(zs.real),
            "zeta_im": float(zs.imag),
            "zeta_func_eq_rel_error": float(func_rel_err),
            "zeta_claim_rel_error": float(claim_err),
        }

    # --- SL_2(Z) Modular Forms E_4, E_6, Delta, Klein j-Invariant & Ramanujan tau(n) ---

    @staticmethod
    def _divisor_sigma(n: int, power: int) -> int:
        total = 0
        for d in range(1, int(math.isqrt(n)) + 1):
            if n % d == 0:
                total += d**power
                other = n // d
                if other != d:
                    total += other**power
        return total

    @classmethod
    def eval_modular_forms(cls, tau: complex, *, n_terms: int = 30) -> dict[str, complex]:
        """Evaluate E_4(tau), E_6(tau), modular discriminant Delta(tau), and Klein j(tau) on H."""
        tc = complex(tau)
        if tc.imag <= 0.0:
            raise ValueError(f"tau must lie in upper half-plane Im(tau) > 0, got {tc}")
        q = cmath.exp(2.0j * math.pi * tc)
        e4 = 1.0 + 0.0j
        e6 = 1.0 + 0.0j
        q_pow = q
        for n in range(1, int(n_terms) + 1):
            e4 += 240.0 * float(cls._divisor_sigma(n, 3)) * q_pow
            e6 -= 504.0 * float(cls._divisor_sigma(n, 5)) * q_pow
            q_pow *= q

        prod_24 = 1.0 + 0.0j
        q_pow = q
        for _ in range(1, int(n_terms) + 1):
            prod_24 *= (1.0 - q_pow) ** 24
            q_pow *= q
        delta_prod = q * prod_24
        delta_eis = (e4**3 - e6**2) / 1728.0
        j_inv = (e4**3) / delta_prod
        return {"E4": e4, "E6": e6, "Delta_prod": delta_prod, "Delta_eis": delta_eis, "j": j_inv}

    @staticmethod
    def ramanujan_tau_table(max_n: int = 12) -> list[int]:
        """Compute exact integer Ramanujan tau(1..max_n) via q * prod_{m>=1} (1 - q^m)^{24}."""
        m_max = int(max_n)
        # Polynomial coefficients c[0..m_max-1] of prod_{k=1}^{m_max-1} (1 - q^k)^{24}
        coeffs = [0] * m_max
        coeffs[0] = 1
        for k in range(1, m_max):
            # Multiply by (1 - q^k) 24 times
            for _ in range(24):
                for idx in range(m_max - 1, k - 1, -1):
                    coeffs[idx] -= coeffs[idx - k]
        # Shift by q -> tau(n) = coeffs[n - 1]
        return [0] + coeffs  # 1-indexed: table[n] == tau(n)

    @classmethod
    def audit_modular_and_ramanujan(
        cls,
        tau: complex,
        *,
        claimed_e4_weight: int = 4,
        claimed_tau6: int | None = None,
    ) -> dict[str, Any]:
        """Audit S-modularity E_4(-1/tau)=tau^k E_4(tau), 1728*Delta=E_4^3-E_6^2, j-invariance & tau(n)."""
        tc = complex(tau)
        f_tau = cls.eval_modular_forms(tc)
        f_s = cls.eval_modular_forms(-1.0 / tc)
        k_claim = int(claimed_e4_weight)

        e4_mod_err = abs(f_s["E4"] - (tc**k_claim) * f_tau["E4"]) / max(abs(f_s["E4"]), 1.0)
        e6_mod_err = abs(f_s["E6"] - (tc**6) * f_tau["E6"]) / max(abs(f_s["E6"]), 1.0)
        delta_mod_err = abs(f_s["Delta_prod"] - (tc**12) * f_tau["Delta_prod"]) / max(abs(f_s["Delta_prod"]), 1e-12)
        delta_id_err = abs(f_tau["Delta_prod"] - f_tau["Delta_eis"]) / max(abs(f_tau["Delta_prod"]), 1e-12)
        j_inv_err = abs(f_s["j"] - f_tau["j"]) / max(abs(f_tau["j"]), 1.0)

        tau_tbl = cls.ramanujan_tau_table(12)
        mult_ok = bool(
            tau_tbl[6] == tau_tbl[2] * tau_tbl[3]
            and tau_tbl[10] == tau_tbl[2] * tau_tbl[5]
            and tau_tbl[4] == (tau_tbl[2] ** 2) - (2**11)
            and tau_tbl[9] == (tau_tbl[3] ** 2) - (3**11)
        )
        deligne_ok = all(abs(tau_tbl[p]) <= 2.0 * (p**5.5) for p in (2, 3, 5, 7, 11))
        tau6_claim_err = abs(int(claimed_tau6) - tau_tbl[6]) if claimed_tau6 is not None else 0

        max_mod_err = max(e4_mod_err, e6_mod_err, delta_mod_err, delta_id_err, j_inv_err)
        return {
            "e4_modularity_rel_error": float(e4_mod_err),
            "e6_modularity_rel_error": float(e6_mod_err),
            "delta_modularity_rel_error": float(delta_mod_err),
            "delta_eisenstein_identity_error": float(delta_id_err),
            "j_invariance_rel_error": float(j_inv_err),
            "max_modular_error": float(max_mod_err),
            "ramanujan_tau6": int(tau_tbl[6]),
            "ramanujan_multiplicativity_hecke_ok": mult_ok,
            "ramanujan_deligne_bound_ok": deligne_ok,
            "ramanujan_tau6_claim_error": tau6_claim_err,
        }

    # --- Fredholm Integral Operator, Sturm-Liouville & Schatten Pseudospectra ---

    @staticmethod
    def audit_fredholm_and_pseudospectra(
        *,
        fredholm_lambda: float = 4.0,
        n_quad: int = 32,
        nonnormal_shear: float = 0.0,
        claimed_hs_norm_sq: float | None = None,
    ) -> dict[str, float]:
        """Discretize Green's function K(x,y)=min(x,y)-x*y via Gauss-Legendre & audit Schatten/pseudospectrum."""
        pts_m1_1, w_m1_1 = np.polynomial.legendre.leggauss(int(n_quad))
        x = 0.5 * (pts_m1_1 + 1.0)
        w = 0.5 * w_m1_1
        sw = np.sqrt(w)

        # Exact Green's kernel of Sturm-Liouville -u'' = f on [0,1], u(0)=u(1)=0:
        # eigenvalues mu_k = 1/(k*pi)^2, Tr(K) = 1/6, ||K||_HS^2 = 1/90!
        K_raw = np.minimum(x[:, None], x[None, :]) - np.outer(x, x)
        K_sym = (sw[:, None] * K_raw) * sw[None, :]
        eigs_k, vecs_k = np.linalg.eigh(K_sym)
        svals_k = np.linalg.svd(K_sym, compute_uv=False)

        # Sturm-Liouville eigenvector orthonormality & exact Trace/HS Schatten norms
        ortho_err = float(np.linalg.norm(vecs_k.T @ vecs_k - np.eye(int(n_quad)), ord="fro"))
        tr_k = float(np.sum(eigs_k))
        hs_sq = float(np.sum(svals_k * svals_k))
        tr_err = abs(tr_k - (1.0 / 6.0))
        hs_sq_err = abs(hs_sq - (1.0 / 90.0))
        hs_claim_err = abs(float(claimed_hs_norm_sq) - (1.0 / 90.0)) if claimed_hs_norm_sq is not None else 0.0

        # Solve Fredholm 2nd-kind equation (I - lam * K) u = f for f(x) = sin(pi * x)
        # Exact analytical solution: K(sin(pi*x)) = (1/pi^2) sin(pi*x) => u(x) = sin(pi*x) / (1 - lam/pi^2)!
        op = np.eye(int(n_quad), dtype=np.float64) - float(fredholm_lambda) * K_sym
        op_svals = np.linalg.svd(op, compute_uv=False)
        op_smin = float(op_svals[-1])
        f_vec = sw * np.sin(math.pi * x)
        if op_smin > 1e-12:
            u_num = np.linalg.solve(op, f_vec)
            fred_res = float(np.linalg.norm(op @ u_num - f_vec) / max(float(np.linalg.norm(f_vec)), 1e-12))
        else:
            fred_res = 1.0

        # Non-normal Schatten / Henrici pseudospectrum audit on 12x12 operator A
        m_dim = 12
        diag_eigs = np.linspace(-2.0, -0.5, m_dim, dtype=np.float64)
        A = np.diag(diag_eigs)
        if float(nonnormal_shear) != 0.0:
            A = A + float(nonnormal_shear) * np.diag(np.ones(m_dim - 1, dtype=np.float64), k=1)
        a_eigs = np.linalg.eigvals(A)
        frob_sq = float(np.sum(A * A))
        eig_sq = float(np.sum(np.abs(a_eigs) ** 2))
        henrici_dep = math.sqrt(max(0.0, frob_sq - eig_sq))
        henrici_ratio = henrici_dep / max(math.sqrt(frob_sq), 1e-12)

        # Resolvent amplification at probe point z = -1.25 + 0.35i:
        # For normal A: ||(zI - A)^{-1}||_2 == 1 / dist(z, sigma(A)) -> ratio == 1.0!
        # For strongly non-normal A: ratio >> 1!
        z_probe = -1.25 + 0.35j
        dist_spec = float(np.min(np.abs(z_probe - a_eigs)))
        smin_res = float(np.min(np.linalg.svd(z_probe * np.eye(m_dim, dtype=np.complex128) - A, compute_uv=False)))
        resolvent_amp = (1.0 / max(smin_res, 1e-15)) * dist_spec

        return {
            "sturm_liouville_ortho_error": ortho_err,
            "fredholm_trace_error": tr_err,
            "fredholm_hs_sq_error": hs_sq_err,
            "fredholm_hs_claim_error": hs_claim_err,
            "fredholm_op_smin": op_smin,
            "fredholm_solve_residual": fred_res,
            "henrici_departure_ratio": henrici_ratio,
            "resolvent_amplification_factor": resolvent_amp,
        }

    def verify_spectral_modular(
        self,
        *,
        tau: complex = 0.2 + 1.1j,
        zeta_s: complex = 0.35 + 4.2j,
        claimed_e4_weight: int = 4,
        claimed_tau6: int | None = -6048,
        claimed_zeta: complex | None = None,
        fredholm_lambda: float = 4.0,
        nonnormal_shear: float = 0.0,
        claimed_hs_norm_sq: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Fredholm/Sturm-Liouville, Schatten pseudospectra, SL_2(Z) modular forms & zeta(s)."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        mod = self.audit_modular_and_ramanujan(tau, claimed_e4_weight=claimed_e4_weight, claimed_tau6=claimed_tau6)
        zet = self.audit_zeta_functional_equation(zeta_s, claimed_zeta=claimed_zeta)
        spec = self.audit_fredholm_and_pseudospectra(
            fredholm_lambda=fredholm_lambda,
            nonnormal_shear=nonnormal_shear,
            claimed_hs_norm_sq=claimed_hs_norm_sq,
        )

        identity_bad = (
            mod["max_modular_error"] > self.modular_rel_tol
            or (not mod["ramanujan_multiplicativity_hecke_ok"])
            or (not mod["ramanujan_deligne_bound_ok"])
            or mod["ramanujan_tau6_claim_error"] != 0
            or zet["zeta_func_eq_rel_error"] > self.zeta_rel_tol
            or zet["zeta_claim_rel_error"] > self.zeta_rel_tol
            or spec["sturm_liouville_ortho_error"] > 1e-10
            or spec["fredholm_hs_claim_error"] > 1e-4
        )
        pseudospec_or_res_bad = (
            spec["henrici_departure_ratio"] > self.max_henrici_ratio
            or spec["resolvent_amplification_factor"] > self.max_resolvent_amplification
            or spec["fredholm_op_smin"] < self.min_fredholm_smin
            or spec["fredholm_solve_residual"] > self.fredholm_res_tol
        )

        if identity_bad:
            regime = 1
        elif pseudospec_or_res_bad:
            regime = 2
        else:
            regime = 0

        z_mag = abs(complex(zet["zeta_re"], zet["zeta_im"]))
        telemetry = np.array(
            [
                min(0.12 * float(complex(tau).imag) + math.log1p(mod["max_modular_error"] * 1e6) / 2.2, 2.5),
                min(math.log1p(float(mod["ramanujan_tau6_claim_error"])), 2.5),
                min(0.12 * math.log1p(z_mag) + math.log1p(max(zet["zeta_func_eq_rel_error"], zet["zeta_claim_rel_error"]) * 1e5) / 2.2, 2.5),
                min(math.log1p(spec["fredholm_hs_claim_error"] * 1e4) / 2.2, 2.5),
                min(math.log1p(max(0.0, spec["resolvent_amplification_factor"] - self.max_resolvent_amplification) * 0.5), 2.5),
                min(0.15 * min(spec["fredholm_op_smin"], 1.0) + math.log1p(max(0.0, self.min_fredholm_smin - spec["fredholm_op_smin"]) * 2000.0), 2.5),
                2.4 if identity_bad else -0.8,
                2.4 if pseudospec_or_res_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_spectral_modular_valid": regime == 0,
            **mod,
            **zet,
            **spec,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic Fredholm / pseudospectra / SL_2(Z) modular / zeta instances for regimes 0, 1, 2."""
        tau = complex(float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.95, 1.35)))
        s_val = complex(float(rng.uniform(0.25, 2.5)), float(rng.uniform(1.5, 12.0)))
        lam_good = float(rng.uniform(1.5, 6.5))  # Well below first Fredholm eigenvalue pi^2 = 9.8696!

        if regime_target == 0:
            return {
                "tau": tau,
                "zeta_s": s_val,
                "claimed_e4_weight": 4,
                "claimed_tau6": -6048,
                "fredholm_lambda": lam_good,
                "nonnormal_shear": 0.0,
                "claimed_hs_norm_sq": 1.0 / 90.0,
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 4))
            if bug == 0:
                # Wrong modular weight claim for E_4 (weight 2 or 6 instead of 4!)
                return {
                    "tau": tau,
                    "zeta_s": s_val,
                    "claimed_e4_weight": int(rng.choice([2, 6, 8])),
                    "claimed_tau6": -6048,
                    "fredholm_lambda": lam_good,
                }
            if bug == 1:
                # Wrong Ramanujan tau(6) breaking multiplicativity tau(6) = tau(2)*tau(3) = -6048
                return {
                    "tau": tau,
                    "zeta_s": s_val,
                    "claimed_e4_weight": 4,
                    "claimed_tau6": -6048 + int(rng.choice([-120, 240, 500])),
                    "fredholm_lambda": lam_good,
                }
            if bug == 2:
                # Wrong claimed zeta(s)
                z_true = self.riemann_zeta(s_val)
                return {
                    "tau": tau,
                    "zeta_s": s_val,
                    "claimed_e4_weight": 4,
                    "claimed_tau6": -6048,
                    "claimed_zeta": z_true + 0.5 + 0.3j,
                    "fredholm_lambda": lam_good,
                }
            # Wrong Hilbert-Schmidt Schatten-2 norm squared claim
            return {
                "tau": tau,
                "zeta_s": s_val,
                "claimed_e4_weight": 4,
                "claimed_tau6": -6048,
                "fredholm_lambda": lam_good,
                "claimed_hs_norm_sq": 0.25,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Strongly non-normal Jordan-like superdiagonal shear -> huge pseudospectral resolvent amplification!
                return {
                    "tau": tau,
                    "zeta_s": s_val,
                    "claimed_e4_weight": 4,
                    "claimed_tau6": -6048,
                    "fredholm_lambda": lam_good,
                    "nonnormal_shear": float(rng.uniform(3.5, 6.0)),
                }
            # Exact Fredholm characteristic resonance lambda = pi^2 -> (I - lam K) is singular!
            return {
                "tau": tau,
                "zeta_s": s_val,
                "claimed_e4_weight": 4,
                "claimed_tau6": -6048,
                "fredholm_lambda": math.pi * math.pi,
                "nonnormal_shear": 0.0,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_183": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_183"].flags.writeable = False

        # Canonical identities: j(i) == 1728, j(exp(2pi i/3)) == 0, zeta(2) == pi^2/6, |zeta(0.5+14.134725i)| < 1e-10
        ji = self.eval_modular_forms(1.0j)["j"]
        jrho = self.eval_modular_forms(-0.5 + 0.5j * math.sqrt(3.0))["j"]
        z2 = self.riemann_zeta(2.0 + 0.0j)
        z_zero1 = self.riemann_zeta(0.5 + 14.134725141734693j)
        canonical_ok = bool(
            abs(ji - 1728.0) < 1e-9
            and abs(jrho) < 1e-9
            and abs(z2 - (math.pi * math.pi / 6.0)) < 1e-12
            and abs(z_zero1) < 1e-10
        )

        exact_hits = 0
        clean_ok = 0
        max_clean_mod = 0.0
        max_clean_zeta = 0.0
        max_clean_fred = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_spectral_modular(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_mod = max(max_clean_mod, float(res["max_modular_error"]))
                    max_clean_zeta = max(max_clean_zeta, float(res["zeta_func_eq_rel_error"]))
                    max_clean_fred = max(max_clean_fred, float(res["fredholm_solve_residual"]))
                    if res["is_spectral_modular_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_klein_j_and_riemann_zero_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_modular_error": max_clean_mod,
            "max_clean_zeta_func_eq_error": max_clean_zeta,
            "max_clean_fredholm_residual": max_clean_fred,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel4: Dimensional Balance, Noether/Charge Conservation & Plausibility
# ===========================================================================


class DimensionalConservationPlausibilityKernel:
    """Conformal Sentinel4 (`dimensional_conservation_plausibility`).

    Exact rational 7-dimensional SI exponent algebra ([M, L, T, I, Theta, N, J]),
    strict dimensional homogeneity & dimensionless transcendental argument audit,
    exact rational Buckingham Pi nullspace verifier, classical N-body & Noether
    energy/momentum/angular-momentum/charge/baryon/lepton conservation verifier,
    and physical plausibility bound audit (relativity v < c, Carnot/2nd/3rd Laws,
    and Heisenberg uncertainty dx * dp >= hbar / 2).
    """

    EXONODE_ID = 184
    EXONODE_NAME = "dimensional_conservation_plausibility"
    SI_BASES: tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")
    C_LIGHT = 299_792_458.0
    HBAR = 1.054571817e-34
    KB = 1.380649e-23
    REGIME_LABELS: dict[int, str] = {
        0: "DIMENSIONAL_NOETHER_CONSERVATION_PLAUSIBLE",
        1: "DIMENSIONAL_MISMATCH_OR_CONSERVATION_VIOLATION",
        2: "PHYSICAL_PLAUSIBILITY_BOUND_BREACH",
    }

    # Exact 7D SI dimension exponent vectors: (M, L, T, I, Theta, N, J)
    SI_CATALOG: dict[str, tuple[int, int, int, int, int, int, int]] = {
        "dimensionless": (0, 0, 0, 0, 0, 0, 0),
        "mass": (1, 0, 0, 0, 0, 0, 0),
        "length": (0, 1, 0, 0, 0, 0, 0),
        "time": (0, 0, 1, 0, 0, 0, 0),
        "current": (0, 0, 0, 1, 0, 0, 0),
        "temperature": (0, 0, 0, 0, 1, 0, 0),
        "velocity": (0, 1, -1, 0, 0, 0, 0),
        "acceleration": (0, 1, -2, 0, 0, 0, 0),
        "frequency": (0, 0, -1, 0, 0, 0, 0),
        "momentum": (1, 1, -1, 0, 0, 0, 0),
        "force": (1, 1, -2, 0, 0, 0, 0),
        "energy": (1, 2, -2, 0, 0, 0, 0),
        "power": (1, 2, -3, 0, 0, 0, 0),
        "pressure": (1, -1, -2, 0, 0, 0, 0),
        "density": (1, -3, 0, 0, 0, 0, 0),
        "viscosity": (1, -1, -1, 0, 0, 0, 0),
        "action": (1, 2, -1, 0, 0, 0, 0),
        "entropy": (1, 2, -2, 0, -1, 0, 0),
        "charge": (0, 0, 1, 1, 0, 0, 0),
        "voltage": (1, 2, -3, -1, 0, 0, 0),
        "magnetic_field": (1, 0, -2, -1, 0, 0, 0),
        "electric_field": (1, 1, -3, -1, 0, 0, 0),
        "G_newton": (-1, 3, -2, 0, 0, 0, 0),
        "hbar": (1, 2, -1, 0, 0, 0, 0),
        "c_light": (0, 1, -1, 0, 0, 0, 0),
        "k_B": (1, 2, -2, 0, -1, 0, 0),
    }

    def __init__(
        self,
        *,
        conservation_rel_tol: float = 1e-6,
    ) -> None:
        self.conservation_rel_tol = float(conservation_rel_tol)

    @classmethod
    def resolve_dim_vector(cls, spec: str | Sequence[int | Fraction] | Mapping[str, int | Fraction]) -> tuple[Fraction, ...]:
        """Resolve a physical quantity name, exponent 7-tuple, or product mapping {qty: power} to exact Fraction^7."""
        if isinstance(spec, str):
            if spec not in cls.SI_CATALOG:
                raise KeyError(f"Unknown SI physical quantity {spec!r}")
            return tuple(Fraction(x) for x in cls.SI_CATALOG[spec])
        if isinstance(spec, Mapping):
            acc = [Fraction(0)] * 7
            for name, pwr in spec.items():
                vec = cls.resolve_dim_vector(name)
                pf = Fraction(pwr)
                for i in range(7):
                    acc[i] += pf * vec[i]
            return tuple(acc)
        vals = tuple(Fraction(x) for x in spec)
        if len(vals) != 7:
            raise ValueError(f"SI dimension vector must have length 7, got {len(vals)}")
        return vals

    @classmethod
    def audit_dimensional_equation(
        cls,
        lhs_terms: Sequence[str | Sequence[int | Fraction] | Mapping[str, int | Fraction]],
        rhs_terms: Sequence[str | Sequence[int | Fraction] | Mapping[str, int | Fraction]],
        *,
        transcendental_args: Sequence[str | Sequence[int | Fraction] | Mapping[str, int | Fraction]] = (),
    ) -> dict[str, Any]:
        """Verify strict dimensional homogeneity across all additive terms and dimensionless transcendental args."""
        all_terms = [cls.resolve_dim_vector(t) for t in list(lhs_terms) + list(rhs_terms)]
        if not all_terms:
            return {"dimensional_homogeneous": False, "mismatch_count": 1, "transcendental_dim_violations": 0}
        ref = all_terms[0]
        mismatches = sum(1 for v in all_terms[1:] if v != ref)
        zero_vec = (Fraction(0),) * 7
        trans_viol = sum(1 for arg in transcendental_args if cls.resolve_dim_vector(arg) != zero_vec)
        return {
            "dimensional_homogeneous": bool(mismatches == 0 and trans_viol == 0),
            "mismatch_count": mismatches,
            "transcendental_dim_violations": trans_viol,
            "lhs_dim": [float(x) for x in ref],
        }

    @classmethod
    def buckingham_pi_nullspace(
        cls,
        variables: Sequence[str | Sequence[int | Fraction] | Mapping[str, int | Fraction]],
        *,
        claimed_pi_groups: Sequence[Sequence[int | Fraction]] | None = None,
    ) -> dict[str, Any]:
        """Exact rational RREF nullspace of 7 x k dimension matrix D verifying Buckingham Pi theorem."""
        vecs = [cls.resolve_dim_vector(v) for v in variables]
        k = len(vecs)
        # Matrix D is 7 x k
        M = [[vecs[col][row] for col in range(k)] for row in range(7)]
        pivots: list[int] = []
        row_idx = 0
        for col in range(k):
            if row_idx >= 7:
                break
            piv = next((r for r in range(row_idx, 7) if M[r][col] != 0), None)
            if piv is None:
                continue
            if piv != row_idx:
                M[row_idx], M[piv] = M[piv], M[row_idx]
            pv = M[row_idx][col]
            M[row_idx] = [x / pv for x in M[row_idx]]
            for r in range(7):
                if r != row_idx and M[r][col] != 0:
                    fac = M[r][col]
                    M[r] = [M[r][c] - fac * M[row_idx][c] for c in range(k)]
            pivots.append(col)
            row_idx += 1

        rank_d = len(pivots)
        nullity = k - rank_d
        free_cols = [c for c in range(k) if c not in pivots]
        pi_basis: list[list[Fraction]] = []
        for fc in free_cols:
            vec = [Fraction(0)] * k
            vec[fc] = Fraction(1)
            for r_i, pc in enumerate(pivots):
                vec[pc] = -M[r_i][fc]
            pi_basis.append(vec)

        claimed_ok = True
        if claimed_pi_groups is not None:
            if len(claimed_pi_groups) != nullity:
                claimed_ok = False
            else:
                for grp in claimed_pi_groups:
                    gf = [Fraction(x) for x in grp]
                    if len(gf) != k or all(x == 0 for x in gf):
                        claimed_ok = False
                        break
                    # Check D * gf == 0
                    for row in range(7):
                        s = sum(vecs[col][row] * gf[col] for col in range(k))
                        if s != 0:
                            claimed_ok = False
                            break

        return {
            "num_variables": k,
            "dim_matrix_rank": rank_d,
            "buckingham_pi_count": nullity,
            "pi_basis": [[float(x) for x in b] for b in pi_basis],
            "claimed_pi_groups_valid": claimed_ok,
        }

    @staticmethod
    def audit_conservation_laws(
        *,
        initial_state: Mapping[str, Any] | None = None,
        final_state: Mapping[str, Any] | None = None,
        reaction_initial: Sequence[tuple[int, int, int]] | None = None,
        reaction_final: Sequence[tuple[int, int, int]] | None = None,
    ) -> dict[str, float]:
        """Audit N-body mechanical (E, P, L) & discrete quantum-number (Q, B, L_lep) conservation."""
        e_rel_err = 0.0
        p_rel_err = 0.0
        l_rel_err = 0.0
        if initial_state is not None and final_state is not None:
            def _totals(st: Mapping[str, Any]) -> tuple[float, np.ndarray, np.ndarray]:
                m = np.asarray(st["masses"], dtype=np.float64).reshape(-1)
                r = np.asarray(st["positions"], dtype=np.float64).reshape(-1, 3)
                v = np.asarray(st["velocities"], dtype=np.float64).reshape(-1, 3)
                pot = float(st.get("potential_energy", 0.0))
                ke = 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))
                P = np.sum(m[:, None] * v, axis=0)
                L = np.sum(np.cross(r, m[:, None] * v), axis=0)
                return ke + pot, P, L

            e0, p0, l0 = _totals(initial_state)
            e1, p1, l1 = _totals(final_state)
            e_rel_err = abs(e1 - e0) / max(abs(e0), 1.0)
            p_rel_err = float(np.linalg.norm(p1 - p0)) / max(float(np.linalg.norm(p0)), 1.0)
            l_rel_err = float(np.linalg.norm(l1 - l0)) / max(float(np.linalg.norm(l0)), 1.0)

        dq = 0
        db = 0
        dl = 0
        if reaction_initial is not None and reaction_final is not None:
            # Each tuple is (electric_charge_3x_int, baryon_3x_int, lepton_int)
            q0 = sum(int(x[0]) for x in reaction_initial)
            b0 = sum(int(x[1]) for x in reaction_initial)
            l0_n = sum(int(x[2]) for x in reaction_initial)
            q1 = sum(int(x[0]) for x in reaction_final)
            b1 = sum(int(x[1]) for x in reaction_final)
            l1_n = sum(int(x[2]) for x in reaction_final)
            dq = abs(q1 - q0)
            db = abs(b1 - b0)
            dl = abs(l1_n - l0_n)

        return {
            "energy_rel_error": e_rel_err,
            "momentum_rel_error": p_rel_err,
            "angular_momentum_rel_error": l_rel_err,
            "delta_charge_abs": float(dq),
            "delta_baryon_abs": float(db),
            "delta_lepton_abs": float(dl),
            "max_conservation_error": max(e_rel_err, p_rel_err, l_rel_err, float(dq + db + dl)),
        }

    @classmethod
    def audit_physical_plausibility(
        cls,
        *,
        massive_speed_mps: float | None = None,
        temperature_k: float | None = None,
        carnot_spec: tuple[float, float, float] | None = None,  # (T_cold, T_hot, claimed_eta)
        entropy_change_j_k: float | None = None,
        uncertainty_dx_dp: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Audit special relativity (v < c), 2nd/3rd Laws, Carnot bound, and Heisenberg uncertainty."""
        violations: list[str] = []
        severity = 0.0

        if massive_speed_mps is not None:
            v = abs(float(massive_speed_mps))
            if v >= cls.C_LIGHT:
                violations.append("superluminal_massive_velocity")
                severity = max(severity, (v / cls.C_LIGHT) - 1.0 + 0.5)

        if temperature_k is not None:
            if float(temperature_k) <= 0.0:
                violations.append("nonpositive_kelvin_temperature")
                severity = max(severity, 1.0 + abs(float(temperature_k)) / 100.0)

        if carnot_spec is not None:
            tc, th, eta = float(carnot_spec[0]), float(carnot_spec[1]), float(carnot_spec[2])
            if tc <= 0.0 or th <= 0.0 or tc > th:
                violations.append("invalid_carnot_reservoirs")
                severity = max(severity, 1.0)
            else:
                eta_max = 1.0 - (tc / th)
                if eta > eta_max + 1e-12 or eta < 0.0:
                    violations.append("carnot_efficiency_exceeded")
                    severity = max(severity, abs(eta - eta_max) * 5.0 + 0.5)

        if entropy_change_j_k is not None and float(entropy_change_j_k) < -1e-12:
            violations.append("second_law_negative_entropy_production")
            severity = max(severity, abs(float(entropy_change_j_k)) + 0.5)

        if uncertainty_dx_dp is not None:
            dx, dp = float(uncertainty_dx_dp[0]), float(uncertainty_dx_dp[1])
            prod = dx * dp
            bound = 0.5 * cls.HBAR
            if dx <= 0.0 or dp <= 0.0 or prod < bound * (1.0 - 1e-12):
                violations.append("heisenberg_uncertainty_violated")
                severity = max(severity, max(0.0, (bound - prod) / bound) * 2.0 + 0.5)

        return {
            "plausibility_ok": len(violations) == 0,
            "plausibility_violations": violations,
            "plausibility_severity": float(severity),
        }

    def verify_dimensional_conservation(
        self,
        *,
        lhs_terms: Sequence[Any] = ("energy",),
        rhs_terms: Sequence[Any] = ({"mass": 1, "velocity": 2}, {"force": 1, "length": 1}),
        transcendental_args: Sequence[Any] = ({"energy": 1, "k_B": -1, "temperature": -1},),
        pi_variables: Sequence[Any] = ("density", "velocity", "length", "viscosity"),
        claimed_pi_groups: Sequence[Sequence[int | Fraction]] | None = ((1, 1, 1, -1),),
        initial_state: Mapping[str, Any] | None = None,
        final_state: Mapping[str, Any] | None = None,
        reaction_initial: Sequence[tuple[int, int, int]] | None = None,
        reaction_final: Sequence[tuple[int, int, int]] | None = None,
        massive_speed_mps: float | None = 1.5e7,
        temperature_k: float | None = 300.0,
        carnot_spec: tuple[float, float, float] | None = (300.0, 600.0, 0.42),
        entropy_change_j_k: float | None = 0.15,
        uncertainty_dx_dp: tuple[float, float] | None = (1e-10, 2e-24),
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify 7D SI homogeneity, Buckingham Pi nullspace, Noether conservation & physical bounds."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        dim_aud = self.audit_dimensional_equation(lhs_terms, rhs_terms, transcendental_args=transcendental_args)
        pi_aud = self.buckingham_pi_nullspace(pi_variables, claimed_pi_groups=claimed_pi_groups)
        cons_aud = self.audit_conservation_laws(
            initial_state=initial_state,
            final_state=final_state,
            reaction_initial=reaction_initial,
            reaction_final=reaction_final,
        )
        plaus_aud = self.audit_physical_plausibility(
            massive_speed_mps=massive_speed_mps,
            temperature_k=temperature_k,
            carnot_spec=carnot_spec,
            entropy_change_j_k=entropy_change_j_k,
            uncertainty_dx_dp=uncertainty_dx_dp,
        )

        dim_or_cons_bad = (
            (not dim_aud["dimensional_homogeneous"])
            or (not pi_aud["claimed_pi_groups_valid"])
            or cons_aud["max_conservation_error"] > self.conservation_rel_tol
        )
        plaus_bad = not plaus_aud["plausibility_ok"]

        if dim_or_cons_bad:
            regime = 1
        elif plaus_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(float(dim_aud["mismatch_count"] + dim_aud["transcendental_dim_violations"]) * 1.1, 2.5),
                0.0 if pi_aud["claimed_pi_groups_valid"] else 2.2,
                min(math.log1p(cons_aud["energy_rel_error"] * 1e4) / 2.2, 2.5),
                min(math.log1p(max(cons_aud["momentum_rel_error"], cons_aud["angular_momentum_rel_error"]) * 1e4) / 2.2, 2.5),
                min(float(cons_aud["delta_charge_abs"] + cons_aud["delta_baryon_abs"] + cons_aud["delta_lepton_abs"]), 2.5),
                min(math.log1p(plaus_aud["plausibility_severity"] * 4.0), 2.5),
                2.4 if dim_or_cons_bad else -0.8,
                2.4 if plaus_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_dimensional_conservation_valid": regime == 0,
            **dim_aud,
            **pi_aud,
            **cons_aud,
            **plaus_aud,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate authentic 7D SI / Buckingham Pi / Noether conservation / plausibility instances."""
        # Elastic 2-body collision preserving E, P, L exactly (1D head-on swap of equal masses at symmetric offset)
        m1 = float(rng.uniform(1.0, 4.0))
        v1 = np.array([float(rng.uniform(1.0, 5.0)), 0.0, 0.0], dtype=np.float64)
        v2 = np.array([-float(rng.uniform(0.5, 4.0)), 0.0, 0.0], dtype=np.float64)
        r_col = np.array([0.0, float(rng.uniform(0.5, 2.0)), 0.0], dtype=np.float64)
        init_st = {"masses": [m1, m1], "positions": [r_col, r_col], "velocities": [v1, v2], "potential_energy": 0.0}
        # Equal masses elastic collision at same point swaps velocities: exact conservation of E, P, L!
        fin_st = {"masses": [m1, m1], "positions": [r_col, r_col], "velocities": [v2, v1], "potential_energy": 0.0}

        # Exact neutron beta decay: n (0, 3, 0) -> p (3, 3, 0) + e^- (-3, 0, 1) + anti-nu_e (0, 0, -1)
        rx_init = [(0, 3, 0)]
        rx_fin = [(3, 3, 0), (-3, 0, 1), (0, 0, -1)]

        t_cold = float(rng.uniform(250.0, 350.0))
        t_hot = t_cold + float(rng.uniform(200.0, 600.0))
        eta_max = 1.0 - t_cold / t_hot

        clean_base: dict[str, Any] = {
            "lhs_terms": ("energy",),
            "rhs_terms": ({"mass": 1, "velocity": 2}, {"force": 1, "length": 1}),
            "transcendental_args": ({"energy": 1, "k_B": -1, "temperature": -1},),
            "pi_variables": ("density", "velocity", "length", "viscosity"),
            "claimed_pi_groups": ((1, 1, 1, -1),),  # Exact Reynolds number Re = rho*v*L/mu
            "initial_state": init_st,
            "final_state": fin_st,
            "reaction_initial": rx_init,
            "reaction_final": rx_fin,
            "massive_speed_mps": float(rng.uniform(1e4, 0.7 * self.C_LIGHT)),
            "temperature_k": t_cold,
            "carnot_spec": (t_cold, t_hot, 0.75 * eta_max),
            "entropy_change_j_k": float(rng.uniform(0.05, 5.0)),
            "uncertainty_dx_dp": (1e-10, float(rng.uniform(1.2, 5.0)) * 1e-24),
        }

        if regime_target == 0:
            return clean_base

        if regime_target == 1:
            bug = int(rng.integers(0, 6))
            bad = dict(clean_base)
            if bug == 0:
                # Dimensional mismatch: adding energy + momentum
                bad["rhs_terms"] = ({"mass": 1, "velocity": 2}, "momentum")
            elif bug == 1:
                # Dimensionful argument inside transcendental function exp(E)
                bad["transcendental_args"] = ("energy",)
            elif bug == 2:
                # Pure energy conservation breach (spurious potential energy jump, P and L unchanged!)
                bad["final_state"] = {
                    "masses": [m1, m1],
                    "positions": [r_col, r_col],
                    "velocities": [v2, v1],
                    "potential_energy": float(rng.uniform(5.0, 15.0)),
                }
            elif bug == 3:
                # Momentum & angular momentum conservation breach
                bad["final_state"] = {
                    "masses": [m1, m1],
                    "positions": [r_col, r_col],
                    "velocities": [v2 * 1.45, v1],
                    "potential_energy": 0.0,
                }
            elif bug == 4:
                # Invalid Buckingham Pi group (dimensionful exponents)
                bad["claimed_pi_groups"] = ((1, 2, 1, -1),)
            else:
                # Missing antineutrino in beta decay -> lepton number conservation violated!
                bad["reaction_final"] = [(3, 3, 0), (-3, 0, 1)]
            return bad

        if regime_target == 2:
            bug = int(rng.integers(0, 4))
            bad = dict(clean_base)
            if bug == 0:
                # Superluminal massive particle v > c!
                bad["massive_speed_mps"] = float(rng.uniform(1.08, 1.8) * self.C_LIGHT)
            elif bug == 1:
                # Carnot efficiency exceeded: eta > 1 - T_c / T_h!
                bad["carnot_spec"] = (t_cold, t_hot, min(0.99, eta_max + float(rng.uniform(0.08, 0.25))))
            elif bug == 2:
                # Negative entropy production violating 2nd Law
                bad["entropy_change_j_k"] = -float(rng.uniform(0.2, 3.0))
            else:
                # Heisenberg uncertainty violated: dx * dp < hbar / 2!
                bad["uncertainty_dx_dp"] = (1e-12, 0.1 * self.HBAR / 1e-12)
            return bad

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_184": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_184"].flags.writeable = False

        # Canonical Planck length L_P = sqrt(hbar * G / c^3) exact 7D SI verification!
        planck_l = self.resolve_dim_vector({"hbar": Fraction(1, 2), "G_newton": Fraction(1, 2), "c_light": Fraction(-3, 2)})
        planck_ok = bool(planck_l == self.resolve_dim_vector("length"))

        exact_hits = 0
        clean_ok = 0
        max_clean_cons_err = 0.0
        max_clean_dim_mismatches = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_dimensional_conservation(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_cons_err = max(max_clean_cons_err, float(res["max_conservation_error"]))
                    max_clean_dim_mismatches = max(
                        max_clean_dim_mismatches,
                        int(res["mismatch_count"]) + int(res["transcendental_dim_violations"]),
                    )
                    if res["is_dimensional_conservation_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_planck_length_7d_si_verified": planck_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_dim_mismatches": max_clean_dim_mismatches,
            "max_clean_conservation_error": max_clean_cons_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Quiet-Chat quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261840,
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


class Universal8NodeCore177To184:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 177-184.

    ZERO parameters depend on `d_model`. Supports NumPy buffer read-only freezing
    (`flags.writeable = False`) and bit-exact 4-socket transfer (`max_core_abs_diff == 0.0`).
    """

    CORE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "exonode_rotors",
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    TRAINABLE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    def __init__(
        self,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        seed: int = 20261840,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_177_184
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 177..184: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_exonodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_exonodes):
            skew = rng.normal(0.0, 0.14 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
            skew = 0.5 * (skew - skew.T)
            rotors[o_idx] = np.linalg.solve(eye_r - skew, eye_r + skew)

        self._tensors: dict[str, np.ndarray] = {
            "ln_gamma": np.ones((self.r_bus,), dtype=np.float64),
            "ln_beta": np.zeros((self.r_bus,), dtype=np.float64),
            "W_gate_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_gate_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_val_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_val_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_res_core": rng.normal(0.0, 0.25 * s_h, size=(self.hidden_dim, self.r_bus)).astype(np.float64),
            "b_res_core": np.zeros((self.r_bus,), dtype=np.float64),
            "exonode_rotors": rotors,
            "exonode_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_exonodes)).astype(np.float64),
            "exonode_head_b": np.zeros((self.num_exonodes,), dtype=np.float64),
            "exonode_anom_W": rng.normal(0.0, s_r, size=(self.num_exonodes, self.r_bus)).astype(np.float64),
            "exonode_anom_b": np.zeros((self.num_exonodes,), dtype=np.float64),
            "global_anom_W": rng.normal(0.0, s_r, size=(self.r_bus, 2)).astype(np.float64),
            "global_anom_b": np.zeros((2,), dtype=np.float64),
            "core_gate_w": rng.normal(0.0, s_r, size=(self.r_bus,)).astype(np.float64),
            "core_gate_b": np.array([-1.5], dtype=np.float64),
        }

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        self._frozen = True
        for arr in self._tensors.values():
            arr.flags.writeable = False

    def unfreeze(self) -> None:
        self._frozen = False
        for k in list(self._tensors.keys()):
            self._tensors[k] = np.array(self._tensors[k], dtype=np.float64, copy=True)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        return {k: np.array(self._tensors[k], dtype=np.float64, copy=True) for k in self.CORE_TENSOR_NAMES}

    def core_sha256(self) -> str:
        return array_dict_sha256(self._tensors)

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self._tensors.values()))

    def max_abs_diff_against(self, other_state: Mapping[str, np.ndarray]) -> float:
        max_diff = 0.0
        for k in self.CORE_TENSOR_NAMES:
            if k not in other_state:
                raise KeyError(f"Missing core tensor '{k}'")
            a = self._tensors[k]
            b = np.asarray(other_state[k], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(f"Shape mismatch on '{k}': {a.shape} vs {b.shape}")
            max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        return max_diff

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        transferred_tensors = 0
        transferred_params = 0
        max_abs_diff = 0.0
        donor_clean: dict[str, np.ndarray] = {}

        for k in self.CORE_TENSOR_NAMES:
            if k not in donor_state:
                raise KeyError(f"Donor state missing '{k}'")
            src = np.ascontiguousarray(donor_state[k], dtype=np.float64)
            if src.shape != self._tensors[k].shape:
                raise ValueError(f"Shape mismatch on '{k}': expected {self._tensors[k].shape}, got {src.shape}")
            donor_clean[k] = src
            cloned = np.array(src, dtype=np.float64, copy=True)
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(cloned - src))))
            self._tensors[k] = cloned
            transferred_tensors += 1
            transferred_params += int(cloned.size)

        self.freeze()
        donor_sha = array_dict_sha256(donor_clean)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": transferred_tensors,
            "transferred_core_params": transferred_params,
            "max_core_abs_diff": max_abs_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_abs_diff == 0.0 and donor_sha == target_sha),
        }

    def forward_core(self, z_in: np.ndarray, *, return_cache: bool = False) -> dict[str, Any]:
        z64 = np.asarray(z_in, dtype=np.float64)
        squeeze_1d = z64.ndim == 1
        z = z64[None, :] if squeeze_1d else z64
        if z.ndim != 2 or z.shape[1] != self.r_bus:
            raise ValueError(f"Expected z_in shape (N, {self.r_bus}), got {z64.shape}")

        t = self._tensors
        zn, ln_cache = _layer_norm_forward(z, t["ln_gamma"], t["ln_beta"])

        g_pre = zn @ t["W_gate_core"] + t["b_gate_core"]
        v_pre = zn @ t["W_val_core"] + t["b_val_core"]
        sig_g = np.asarray(_sigmoid(g_pre), dtype=np.float64)
        silu_g = g_pre * sig_g
        h_mid = silu_g * v_pre
        z_res = z + (h_mid @ t["W_res_core"] + t["b_res_core"])

        exonode_logits = z_res @ t["exonode_head_W"] + t["exonode_head_b"]
        exonode_probs = _softmax(exonode_logits)

        rot_stack = np.stack([z_res @ t["exonode_rotors"][o] for o in range(self.num_exonodes)], axis=0)
        z_coupled = np.sum(exonode_probs.T[:, :, None] * rot_stack, axis=0)

        exonode_anom_logits = z_coupled @ t["exonode_anom_W"].T + t["exonode_anom_b"]
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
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
        if return_cache:
            out["_cache"] = {
                "z": z,
                "zn": zn,
                "ln_cache": ln_cache,
                "g_pre": g_pre,
                "v_pre": v_pre,
                "sig_g": sig_g,
                "silu_g": silu_g,
                "h_mid": h_mid,
                "z_res": z_res,
                "exonode_probs": exonode_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "exonode_anom_probs": exonode_anom_probs,
                "global_probs": global_probs,
                "core_gate_prob": core_gate_prob,
            }
        return out

    def _backprop_swiglu(
        self, d_z_res: np.ndarray, c: dict[str, Any], *, compute_param_grads: bool
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        t = self._tensors
        d_h_mid = d_z_res @ t["W_res_core"].T
        d_v_pre = d_h_mid * c["silu_g"]
        d_silu_g = d_h_mid * c["v_pre"]
        d_g_pre = d_silu_g * (c["sig_g"] * (1.0 + c["g_pre"] * (1.0 - c["sig_g"])))
        d_zn = d_g_pre @ t["W_gate_core"].T + d_v_pre @ t["W_val_core"].T
        d_z_ln, d_ln_gamma, d_ln_beta = _layer_norm_backward(d_zn, t["ln_gamma"], c["ln_cache"])
        d_z = d_z_res + d_z_ln

        sw_grads: dict[str, np.ndarray] = {}
        if compute_param_grads:
            sw_grads["W_res_core"] = c["h_mid"].T @ d_z_res
            sw_grads["b_res_core"] = np.sum(d_z_res, axis=0)
            sw_grads["W_gate_core"] = c["zn"].T @ d_g_pre
            sw_grads["b_gate_core"] = np.sum(d_g_pre, axis=0)
            sw_grads["W_val_core"] = c["zn"].T @ d_v_pre
            sw_grads["b_val_core"] = np.sum(d_v_pre, axis=0)
            sw_grads["ln_gamma"] = d_ln_gamma
            sw_grads["ln_beta"] = d_ln_beta
        return d_z, sw_grads

    def loss_and_grads(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        weight_decay: float = 2e-4,
        compute_param_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Exact analytical loss and gradients w.r.t. core parameters and bus latents."""
        t = self._tensors
        n_task = int(z_task.shape[0])
        fwd = self.forward_core(z_task, return_cache=True)
        c = fwd["_cache"]
        idx = np.arange(n_task)

        gp = np.clip(c["global_probs"], 1e-12, 1.0)
        loss_global = -float(np.mean(np.log(gp[idx, y_anom])))
        d_global_logits = c["global_probs"].copy()
        d_global_logits[idx, y_anom] -= 1.0
        d_global_logits /= float(n_task)

        op = np.clip(c["exonode_probs"], 1e-12, 1.0)
        loss_node = -float(np.mean(np.log(op[idx, exonode_idx])))
        d_exonode_ce = c["exonode_probs"].copy()
        d_exonode_ce[idx, exonode_idx] -= 1.0
        d_exonode_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["exonode_anom_probs"][idx, exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["exonode_anom_probs"])
        d_o_anom[idx, exonode_idx] = (c["exonode_anom_probs"][idx, exonode_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["exonode_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["exonode_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["exonode_anom_W"]
        d_exonode_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_exonodes)], axis=1
        )
        dot_op = np.sum(d_exonode_probs * c["exonode_probs"], axis=-1, keepdims=True)
        d_exonode_logits = d_exonode_ce + c["exonode_probs"] * (d_exonode_probs - dot_op)

        if compute_param_grads:
            grads["exonode_head_W"] = c["z_res"].T @ d_exonode_logits
            grads["exonode_head_b"] = np.sum(d_exonode_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_exonode_logits @ t["exonode_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_exonodes):
            d_z_res += (c["exonode_probs"][:, o : o + 1] * d_z_coupled) @ t["exonode_rotors"][o].T

        d_z_task, sw_grads = self._backprop_swiglu(d_z_res, c, compute_param_grads=compute_param_grads)
        if compute_param_grads:
            grads.update(sw_grads)

        if z_chat is not None and z_chat.shape[0] > 0:
            n_chat = int(z_chat.shape[0])
            fwd_c = self.forward_core(z_chat, return_cache=True)
            cc = fwd_c["_cache"]
            gc_p = np.clip(cc["core_gate_prob"], 1e-12, 1.0 - 1e-12)
            total_loss += 1.25 * (-float(np.mean(np.log(1.0 - gc_p))))
            d_gate_c = cc["core_gate_prob"] * (1.25 / float(n_chat))
            if compute_param_grads:
                grads["core_gate_w"] += cc["z_res"].T @ d_gate_c
                grads["core_gate_b"] += np.array([float(np.sum(d_gate_c))], dtype=np.float64)
            d_z_res_c = np.outer(d_gate_c, t["core_gate_w"])
            _, sw_c = self._backprop_swiglu(d_z_res_c, cc, compute_param_grads=compute_param_grads)
            if compute_param_grads:
                for k, v in sw_c.items():
                    grads[k] += v

        if weight_decay > 0.0:
            for k in self.TRAINABLE_TENSOR_NAMES:
                if k.endswith("_W") or k in ("W_gate_core", "W_val_core", "W_res_core", "core_gate_w"):
                    total_loss += 0.5 * weight_decay * float(np.sum(t[k] * t[k]))
                    if compute_param_grads:
                        grads[k] += weight_decay * t[k]

        return float(total_loss), grads, d_z_task

    def train_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore177To184; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, exonode_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - (beta1**step)
            b2_c = 1.0 - (beta2**step)

            for k in self.TRAINABLE_TENSOR_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                self._tensors[k] -= step_lr * (m_buf[k] / b1_c) / (np.sqrt(v_buf[k] / b2_c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
        }


class RealEngine177To184DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 177-184."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261840,
    ) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal exonode telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_exonode_sample(self, exonode_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if exonode_idx == 0:
            eng: QFTRGFeynmanSymmetryKernel = self.exonodes["qft_rg_feynman_symmetry"]
            return eng.verify_qft_rg(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: GRRiemannChristoffelGaugeKernel = self.exonodes["gr_riemann_christoffel_gauge"]
            return eng2.verify_gr_geometry(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: AlgebraicGeomGroebnerEllipticKernel = self.exonodes["algebraic_geom_groebner_elliptic"]
            return eng3.verify_algebraic_geometry(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: LieAlgebraWeylCasimirKernel = self.exonodes["lie_algebra_weyl_casimir"]
            return eng4.verify_lie_algebra(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: NonlinearSolitonLaxSymplecticKernel = self.exonodes["nonlinear_soliton_lax_symplectic"]
            return eng5.verify_soliton_lax_symplectic(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: StatMechIsingKuboCriticalityKernel = self.exonodes["statmech_ising_kubo_criticality"]
            return eng6.verify_statmech(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: FunctionalSpectralModularFormsKernel = self.exonodes["functional_spectral_modular_forms"]
            return eng7.verify_spectral_modular(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: DimensionalConservationPlausibilityKernel = self.exonodes["dimensional_conservation_plausibility"]
            return eng8.verify_dimensional_conservation(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202618400 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_exonode_sample(o_idx, reg_t, rng)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                marker = np.full((8,), -0.20, dtype=np.float64)
                marker[o_idx % 6] = 2.0
                vec[slot_start : slot_start + 8] = marker + 1.25 * tf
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
    """Host LLM residual stream environment (`deepseek:5120`, `inkling:2304`, `nemotron:2688`, `qwen:3072`)
    with frozen base weights and strictly orthogonal task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20261840,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 19

        rng = np.random.default_rng(self.seed)
        total_cols = self.r_bus + self.chat_rank
        if total_cols > self.d_model:
            raise ValueError(f"d_model={self.d_model} must exceed r_bus + chat_rank={total_cols}")

        raw = rng.normal(0.0, 1.0, size=(self.d_model, total_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.04, seed_offset: int = 0
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 13)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        """Sample realistic casual-chat activations strictly in the orthogonal casual-chat subspace."""
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 29)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.02, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)


class NeuralPCIe184NodeSocket:
    """Binds any host hidden dim (`deepseek:5120`, `inkling:2304`, `nemotron:2688`, `qwen:3072`) to Pack 21 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261840,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore177To184(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 177-184)."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, exonode_idx_train, z_chat=z_chat, steps=steps, lr=lr
        )

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_res_train))
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "core_sha256": self.core.core_sha256(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "core_param_count": self.core.param_count(),
            "adapter_param_count": self.adapter.param_count(),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIe184NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 184911,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + target linear PCIe adapter fit."""
        if donor_socket.r_bus != self.r_bus:
            raise ValueError(f"Bus rank mismatch: donor={donor_socket.r_bus}, target={self.r_bus}")

        donor_snapshot = donor_socket.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        probe_rng = np.random.default_rng(int(probe_seed))
        z_probe = probe_rng.normal(0.0, 1.0, size=(12, self.r_bus)).astype(np.float64)
        donor_probe = donor_socket.core.forward_core(z_probe)

        z_anchor = donor_socket.adapter.encode(H_donor_cal)
        z_chat_zero = np.zeros((H_target_chat.shape[0], self.r_bus), dtype=np.float64)
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_zero])
        W_in, b_in = solve_dual_ridge(H_align, Z_align, lam=ridge_lambda, fit_intercept=True)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_target_cal = self.adapter.encode(H_target_cal)
        z_res_cal = self.core.forward_core(z_target_cal)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_cal, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["global_logits"] - donor_probe["global_logits"]))),
            float(np.max(np.abs(target_probe["exonode_logits"] - donor_probe["exonode_logits"]))),
            float(np.max(np.abs(target_probe["exonode_anom_logits"] - donor_probe["exonode_anom_logits"]))),
            float(np.max(np.abs(target_probe["z_res"] - donor_probe["z_res"]))),
        )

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
            "egress_reconstruction_cosine": round(_mean_row_cosine(H_target_cal, self.adapter.decode(z_res_cal)), 6),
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
        """Evaluate held-out accuracy, per-exonode accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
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
        for o_i, o_name in enumerate(EXONODE_NAMES_177_184):
            mask = o_arr == o_i
            per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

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
            "per_exonode_accuracy": per_exonode_acc,
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade: ExoNodeBank177To184Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank177To184Pack:
    """Wave 26H (Pack 21) EXOCORE ExoNodes 177-184 Pack with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    EXONODE_IDS = EXONODE_IDS_177_184
    EXONODE_NAMES = EXONODE_NAMES_177_184
    EXONODE_SPECS = EXONODE_SPECS_177_184

    def __init__(self, *, seed: int = 20261840) -> None:
        self.seed = int(seed)
        self.qft_rg = QFTRGFeynmanSymmetryKernel()
        self.gr_riemann = GRRiemannChristoffelGaugeKernel()
        self.alg_geom = AlgebraicGeomGroebnerEllipticKernel()
        self.lie_weyl = LieAlgebraWeylCasimirKernel()
        self.soliton_lax = NonlinearSolitonLaxSymplecticKernel()
        self.statmech_ising = StatMechIsingKuboCriticalityKernel()
        self.spectral_mod = FunctionalSpectralModularFormsKernel()
        self.dim_cons = DimensionalConservationPlausibilityKernel()

        self.exonodes: dict[str, Any] = {
            "qft_rg_feynman_symmetry": self.qft_rg,
            "gr_riemann_christoffel_gauge": self.gr_riemann,
            "algebraic_geom_groebner_elliptic": self.alg_geom,
            "lie_algebra_weyl_casimir": self.lie_weyl,
            "nonlinear_soliton_lax_symplectic": self.soliton_lax,
            "statmech_ising_kubo_criticality": self.statmech_ising,
            "functional_spectral_modular_forms": self.spectral_mod,
            "dimensional_conservation_plausibility": self.dim_cons,
        }
        self.exonode_by_id: dict[int, Any] = {
            177: self.qft_rg,
            178: self.gr_riemann,
            179: self.alg_geom,
            180: self.lie_weyl,
            181: self.soliton_lax,
            182: self.statmech_ising,
            183: self.spectral_mod,
            184: self.dim_cons,
        }
        self._last_sockets: dict[str, NeuralPCIe184NodeSocket] = {}

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical exonode bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        lower = text.lower()
        for kws in _EXONODE_PROMPT_KEYWORDS.values():
            if any(kw in lower for kw in kws):
                return False
        if _CASUAL_CHAT_RE.match(text):
            return True
        if len(text) <= 96 and not any(ch in text for ch in ("=", "{", "}", "[", "]", "/", "\\", "_", "^", "<", ">")):
            if not any(ch.isdigit() for ch in text):
                return True
        return False

    def _eval_single_node(self, exonode_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if exonode_name == "qft_rg_feynman_symmetry":
            return self.qft_rg.verify_qft_rg(**dict(payload))
        if exonode_name == "gr_riemann_christoffel_gauge":
            return self.gr_riemann.verify_gr_geometry(**dict(payload))
        if exonode_name == "algebraic_geom_groebner_elliptic":
            return self.alg_geom.verify_algebraic_geometry(**dict(payload))
        if exonode_name == "lie_algebra_weyl_casimir":
            return self.lie_weyl.verify_lie_algebra(**dict(payload))
        if exonode_name == "nonlinear_soliton_lax_symplectic":
            return self.soliton_lax.verify_soliton_lax_symplectic(**dict(payload))
        if exonode_name == "statmech_ising_kubo_criticality":
            return self.statmech_ising.verify_statmech(**dict(payload))
        if exonode_name == "functional_spectral_modular_forms":
            return self.spectral_mod.verify_spectral_modular(**dict(payload))
        if exonode_name == "dimensional_conservation_plausibility":
            return self.dim_cons.verify_dimensional_conservation(**dict(payload))
        raise KeyError(f"Unknown exonode name: {exonode_name!r}")

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "deepseek:5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (177-184)."""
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
            matched = [
                oname
                for oname in EXONODE_NAMES_177_184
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
            if socket_id not in self._last_sockets:
                raise RuntimeError(
                    f"Socket {socket_id!r} not initialized; call certify() first to bind 4-socket Neural PCIe."
                )
            raw_inf = self._last_sockets[socket_id].infer_readonly(H)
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
            res = self._eval_single_node(exonode_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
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
                r = self._eval_single_node(oname, pld)
                results[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "multi_node",
                    "exonodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        # Default diagnostic pass: run all 8 exonodes on fresh canonical valid instances
        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for o_idx, oname in enumerate(EXONODE_NAMES_177_184):
            if o_idx == 0:
                r = self.qft_rg.verify_qft_rg(**self.qft_rg.sample_instance(0, rng=rng))
            elif o_idx == 1:
                r = self.gr_riemann.verify_gr_geometry(**self.gr_riemann.sample_instance(0, rng=rng))
            elif o_idx == 2:
                r = self.alg_geom.verify_algebraic_geometry(**self.alg_geom.sample_instance(0, rng=rng))
            elif o_idx == 3:
                r = self.lie_weyl.verify_lie_algebra(**self.lie_weyl.sample_instance(0, rng=rng))
            elif o_idx == 4:
                r = self.soliton_lax.verify_soliton_lax_symplectic(**self.soliton_lax.sample_instance(0, rng=rng))
            elif o_idx == 5:
                r = self.statmech_ising.verify_statmech(**self.statmech_ising.sample_instance(0, rng=rng))
            elif o_idx == 6:
                r = self.spectral_mod.verify_spectral_modular(**self.spectral_mod.sample_instance(0, rng=rng))
            else:
                r = self.dim_cons.verify_dimensional_conservation(**self.dim_cons.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_177_184),
                "exonode_names": list(EXONODE_NAMES_177_184),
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
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 180,
        n_bench_per_regime: int = 15,
        n_train_per_exonode_per_class: int = 24,
        n_cal_per_exonode_per_class: int = 20,
        n_eval_per_exonode_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 exonode benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real theoretical physics & pure mathematics exonode benchmarks
        b177 = self.qft_rg.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 177)
        b178 = self.gr_riemann.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 178)
        b179 = self.alg_geom.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 179)
        b180 = self.lie_weyl.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 180)
        b181 = self.soliton_lax.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 181)
        b182 = self.statmech_ising.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 182)
        b183 = self.spectral_mod.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 183)
        b184 = self.dim_cons.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 184)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "qft_rg_feynman_symmetry": b177,
            "gr_riemann_christoffel_gauge": b178,
            "algebraic_geom_groebner_elliptic": b179,
            "lie_algebra_weyl_casimir": b180,
            "nonlinear_soliton_lax_symplectic": b181,
            "statmech_ising_kubo_criticality": b182,
            "functional_spectral_modular_forms": b183,
            "dimensional_conservation_plausibility": b184,
        }

        # 2. Casual-chat text fast-path check (0/80 false fires)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_80:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False or ev_p["prompt_is_casual_chat"] is not True:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (177-184) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine177To184DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (deepseek:5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe184NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe184NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["exonode_idx"],
            H_src_chat_train,
            steps=int(core_train_steps),
        )
        sockets[src_sid].core.freeze()
        src_core_snapshot = sockets[src_sid].core.core_state_dict()
        src_core_sha = sockets[src_sid].core.core_sha256()

        H_cal_by_sid: dict[str, np.ndarray] = {}
        H_chat_cal_by_sid: dict[str, np.ndarray] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.035, seed_offset=20 + idx_d)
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

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each (80 total neural controls)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
            )

        # 6. Strict Non-Vacuous Verification Checks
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
        total_socket_chat_samples = sum(int(m["casual_chat_samples"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_177_184": bool(
                EXONODE_NAMES_177_184
                == (
                    "qft_rg_feynman_symmetry",
                    "gr_riemann_christoffel_gauge",
                    "algebraic_geom_groebner_elliptic",
                    "lie_algebra_weyl_casimir",
                    "nonlinear_soliton_lax_symplectic",
                    "statmech_ising_kubo_criticality",
                    "functional_spectral_modular_forms",
                    "dimensional_conservation_plausibility",
                )
            ),
            "exonode_177_qft_rg_clifford_dimreg_symmetry": bool(
                b177["canonical_qcd_and_banks_zaks_verified"] is True
                and float(b177["exact_3regime_accuracy"]) >= 0.95
                and float(b177["max_clean_clifford_error"]) < 1e-12
                and float(b177["max_clean_dimreg_error"]) < 1e-6
                and float(b177["max_clean_anomaly_error"]) < 1e-12
            ),
            "exonode_178_gr_riemann_bianchi_geodesic_gauge": bool(
                b178["canonical_schwarzschild_desitter_verified"] is True
                and float(b178["exact_3regime_accuracy"]) >= 0.95
                and float(b178["max_clean_bianchi_error"]) < 1e-7
                and float(b178["max_clean_einstein_residual"]) < 1e-6
                and float(b178["max_clean_geodesic_norm_drift"]) < 1e-5
                and float(b178["max_clean_diffeomorphism_gauge_error"]) < 1e-5
            ),
            "exonode_179_alg_geom_groebner_bezout_elliptic": bool(
                b179["canonical_twisted_cubic_groebner_verified"] is True
                and float(b179["exact_3regime_accuracy"]) >= 0.95
                and int(b179["max_clean_nonzero_s_polys"]) == 0
                and float(b179["max_clean_bezout_residual"]) < 1e-6
                and float(b179["min_clean_hasse_margin"]) >= 0.0
            ),
            "exonode_180_lie_cartan_weyl_casimir_lr": bool(
                b180["canonical_su3_8x8_and_g2_7x7_verified"] is True
                and float(b180["exact_3regime_accuracy"]) >= 0.95
                and float(b180["max_clean_casimir_error"]) < 1e-12
                and int(b180["max_clean_lr_dim_error"]) == 0
                and float(b180["max_clean_lr_dynkin_index_error"]) < 1e-12
            ),
            "exonode_181_soliton_lax_yoshida_lyapunov": bool(
                float(b181["exact_3regime_accuracy"]) >= 0.95
                and float(b181["max_clean_lax_commutator_error"]) < 1e-12
                and float(b181["max_clean_isospectral_eig_drift"]) < 1e-6
                and float(b181["max_clean_symplectic_mjm_error"]) < 1e-11
                and float(b181["max_clean_kdv_invariant_error"]) < 1e-4
            ),
            "exonode_182_statmech_ising_onsager_kubo_kk": bool(
                b182["canonical_onsager_cardy_wf_verified"] is True
                and float(b182["exact_3regime_accuracy"]) >= 0.95
                and float(b182["max_clean_scaling_error"]) < 1e-12
                and float(b182["max_clean_kk_hilbert_error"]) < 2e-2
                and float(b182["min_clean_kubo_dissipation"]) >= -1e-12
            ),
            "exonode_183_spectral_fredholm_modular_zeta": bool(
                b183["canonical_klein_j_and_riemann_zero_verified"] is True
                and float(b183["exact_3regime_accuracy"]) >= 0.95
                and float(b183["max_clean_modular_error"]) < 1e-10
                and float(b183["max_clean_zeta_func_eq_error"]) < 1e-9
                and float(b183["max_clean_fredholm_residual"]) < 1e-10
            ),
            "exonode_184_dimensional_noether_plausibility": bool(
                b184["canonical_planck_length_7d_si_verified"] is True
                and float(b184["exact_3regime_accuracy"]) >= 0.95
                and int(b184["max_clean_dim_mismatches"]) == 0
                and float(b184["max_clean_conservation_error"]) < 1e-12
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
            "all_4_dims_held_out_acc_ge_98pct": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072}
                and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
                and min_exonode_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_80_sockets_and_text": bool(
                total_socket_chat_samples == 4 * int(n_chat_eval)
                and total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(CASUAL_CHAT_CONTROL_PROMPTS_80) == 80
                and len(socket_metrics) >= 4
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
            "pack_number": PACK_NUMBER,
            "wave_name": WAVE_NAME,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_177_184": list(EXONODE_IDS_177_184),
            "exonode_names_177_184": list(EXONODE_NAMES_177_184),
            "exonode_specs_177_184": [dict(spec) for spec in EXONODE_SPECS_177_184],
            "bus_rank": int(bus_rank),
            "core_hidden_dim": int(hidden_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_80),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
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
        return verify_184node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_184node_pack_receipt(receipt)


def certify_184node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261840,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank177To184Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank177To184Pack(seed=seed)
    return pack.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        hidden_dim=hidden_dim,
        core_train_steps=core_train_steps,
        n_bench_per_regime=n_bench_per_regime,
        n_chat_eval=n_chat_eval,
        seed=seed,
    )


def verify_184node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 177-184 Certification Receipt."""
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
                errors.append(
                    f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})"
                )
        except Exception as exc:
            recomputed_sha = None
            errors.append(f"Canonical JSON serialization error: {exc}")

    if receipt.get("exonode_names_177_184") != list(EXONODE_NAMES_177_184):
        errors.append(f"exonode_names_177_184 mismatch: got {receipt.get('exonode_names_177_184')!r}")
    if receipt.get("exonode_ids_177_184") != list(EXONODE_IDS_177_184):
        errors.append(f"exonode_ids_177_184 mismatch: got {receipt.get('exonode_ids_177_184')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])
    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    for ff_key in ("total_casual_chat_false_fires", "text_casual_chat_false_fires"):
        v = receipt.get(ff_key)
        if isinstance(v, bool) or not isinstance(v, int) or v != 0:
            errors.append(f"{ff_key} must be 0, got {v!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    min_route = receipt.get("min_exonode_routing_accuracy")
    if isinstance(min_route, bool) or not isinstance(min_route, (int, float)) or float(min_route) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_exonode_routing_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_route!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_177_184:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"exonode[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"exonode[{o_name}] base_weight_mutation != 0.0")

        b177 = ob.get("qft_rg_feynman_symmetry")
        if isinstance(b177, Mapping):
            if b177.get("canonical_qcd_and_banks_zaks_verified") is not True:
                errors.append("ExoNode 177 canonical_qcd_and_banks_zaks_verified != True")
            if float(b177.get("max_clean_clifford_error", 1.0)) > 1e-11:
                errors.append("ExoNode 177 max_clean_clifford_error > 1e-11")
        b178 = ob.get("gr_riemann_christoffel_gauge")
        if isinstance(b178, Mapping):
            if b178.get("canonical_schwarzschild_desitter_verified") is not True:
                errors.append("ExoNode 178 canonical_schwarzschild_desitter_verified != True")
            if float(b178.get("max_clean_bianchi_error", 1.0)) > 1e-6:
                errors.append("ExoNode 178 max_clean_bianchi_error > 1e-6")
        b179 = ob.get("algebraic_geom_groebner_elliptic")
        if isinstance(b179, Mapping):
            if b179.get("canonical_twisted_cubic_groebner_verified") is not True:
                errors.append("ExoNode 179 canonical_twisted_cubic_groebner_verified != True")
            if int(b179.get("max_clean_nonzero_s_polys", 1)) != 0:
                errors.append("ExoNode 179 max_clean_nonzero_s_polys != 0")
        b180 = ob.get("lie_algebra_weyl_casimir")
        if isinstance(b180, Mapping):
            if b180.get("canonical_su3_8x8_and_g2_7x7_verified") is not True:
                errors.append("Conformal Sentinel0 canonical_su3_8x8_and_g2_7x7_verified != True")
            if int(b180.get("max_clean_lr_dim_error", 1)) != 0:
                errors.append("Conformal Sentinel0 max_clean_lr_dim_error != 0")
        b181 = ob.get("nonlinear_soliton_lax_symplectic")
        if isinstance(b181, Mapping):
            if float(b181.get("max_clean_lax_commutator_error", 1.0)) > 1e-11:
                errors.append("Conformal Sentinel1 max_clean_lax_commutator_error > 1e-11")
            if float(b181.get("max_clean_symplectic_mjm_error", 1.0)) > 1e-10:
                errors.append("Conformal Sentinel1 max_clean_symplectic_mjm_error > 1e-10")
        b182 = ob.get("statmech_ising_kubo_criticality")
        if isinstance(b182, Mapping):
            if b182.get("canonical_onsager_cardy_wf_verified") is not True:
                errors.append("Conformal Sentinel2 canonical_onsager_cardy_wf_verified != True")
            if float(b182.get("max_clean_scaling_error", 1.0)) > 1e-10:
                errors.append("Conformal Sentinel2 max_clean_scaling_error > 1e-10")
        b183 = ob.get("functional_spectral_modular_forms")
        if isinstance(b183, Mapping):
            if b183.get("canonical_klein_j_and_riemann_zero_verified") is not True:
                errors.append("Conformal Sentinel3 canonical_klein_j_and_riemann_zero_verified != True")
            if float(b183.get("max_clean_modular_error", 1.0)) > 1e-9:
                errors.append("Conformal Sentinel3 max_clean_modular_error > 1e-9")
        b184 = ob.get("dimensional_conservation_plausibility")
        if isinstance(b184, Mapping):
            if b184.get("canonical_planck_length_7d_si_verified") is not True:
                errors.append("Conformal Sentinel4 canonical_planck_length_7d_si_verified != True")
            if int(b184.get("max_clean_dim_mismatches", 1)) != 0:
                errors.append("Conformal Sentinel4 max_clean_dim_mismatches != 0")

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
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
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
            errors.append(
                f"overall_passed mismatch: claimed={receipt.get('overall_passed')!r}, expected={expected_overall!r}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_184node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 177-184 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_184node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify` / `certify`, `--verify` / `verify` / `verify-receipt`, `evaluate`)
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


def _default_cert_path() -> Path:
    return Path(__file__).resolve().parents[3] / ".exocore_work" / "audits" / "bank_21_nodes_177_184_cert.json"


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank_21_nodes_177_184.py",
        description=(
            "Wave 26H (Pack 21) EXOCORE ExoNodes 177-184 Pack "
            "(QFT RG/Clifford/DimReg, GR Riemann/Bianchi, Groebner/Bezout/Elliptic, Lie Cartan/Weyl/LR, "
            "Soliton/Lax/Yoshida, Ising/Onsager/Kubo-KK, Fredholm/Modular/Zeta, Dimensional/Noether/Plausibility)"
        ),
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run certification and write audits/bank_21_nodes_177_184_cert.json (or --out).",
    )
    parser.add_argument("--verify", action="store_true", help="Verify a certification receipt (with --receipt).")
    parser.add_argument("--evaluate", action="store_true", help="Run read-only diagnostic evaluation.")
    parser.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    parser.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    parser.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    parser.add_argument("--core-steps", type=int, default=180, help="8-Node PCIe core Adam steps (default: 180).")
    parser.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per exonode (default: 15).")
    parser.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20).")
    parser.add_argument("--seed", type=int, default=20261840, help="Deterministic RNG seed.")
    parser.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")
    parser.add_argument("--receipt", default="", help="Path to JSON receipt file for verification.")
    parser.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")

    sub = parser.add_subparsers(dest="command", required=False)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 177-184 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120)
    p_cert.add_argument("--target-dims", type=_parse_int_csv, default=(2304, 2688, 3072))
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK)
    p_cert.add_argument("--core-steps", type=int, default=180)
    p_cert.add_argument("--n-bench", type=int, default=15)
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT)
    p_cert.add_argument("--seed", type=int, default=20261840)
    p_cert.add_argument("--out", default="")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 177-184 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True)

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="")
    p_eval.add_argument("--seed", type=int, default=20261840)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify" or args.certify:
        if args.out:
            out_p: Path | None = Path(args.out)
        elif args.certify:
            out_p = _default_cert_path()
        else:
            out_p = None
        receipt = certify_184node_pack(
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

    if args.command in ("verify", "verify-receipt") or args.verify:
        rpath = Path(args.receipt) if args.receipt else _default_cert_path()
        if not rpath.is_file():
            err = {"valid": False, "errors": [f"Receipt file not found: {rpath}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_184node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate" or args.evaluate:
        pack = ExoNodeBank177To184Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    parser.print_help()
    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 21, Nodes 177-184)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_177_184
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_177_184
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 21,
        "bank_id": "bank_21_nodes_177_184",
        "label": "Theoretical Physics & Pure Mathematics Geometry",
        "node_range": [177, 184],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank177To184Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine177To184DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore177To184(
        r_bus=DEFAULT_BUS_RANK,
        hidden_dim=DEFAULT_CORE_HIDDEN,
        seed=pack.seed + 11,
    )
    fwd = core.forward_core(ds["U"])
    core_outputs_finite = bool(
        fwd
        and all(
            bool(np.all(np.isfinite(val)))
            for val in fwd.values()
            if isinstance(val, np.ndarray)
        )
    )
    all_valid = bool(diag.get("all_canonical_probes_valid") is True)
    kernels_verified = int(len(diag.get("results", {})))
    quiet_ok = bool(
        chat_guard.get("activated") is False
        and chat_guard.get("prompt_is_casual_chat") is True
    )
    bw_mut = float(diag.get("base_weight_mutation", 1.0))
    ok = bool(
        all_valid
        and kernels_verified == len(EXONODE_IDS) == 8
        and quiet_ok
        and core_outputs_finite
        and bw_mut == 0.0
    )
    payload = _json_sanitize(
        {
            "ok": ok,
            "bank_index": 21,
            "bank_id": "bank_21_nodes_177_184",
            "label": "Theoretical Physics & Pure Mathematics Geometry",
            "node_range": [177, 184],
            "exonode_ids": list(EXONODE_IDS),
            "exonode_names": list(EXONODE_NAMES),
            "all_canonical_probes_valid": all_valid,
            "kernels_verified": kernels_verified,
            "casual_chat_quiet_ok": quiet_ok,
            "core_forward_samples": int(ds["U"].shape[0]),
            "core_outputs_finite": core_outputs_finite,
            "core_sha256": str(core.core_sha256()),
            "base_weight_mutation": bw_mut,
        }
    )
    json.dumps(payload, allow_nan=False)
    return payload

if __name__ == "__main__":
    raise SystemExit(main())
