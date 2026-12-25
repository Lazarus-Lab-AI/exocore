#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 193-200 (Wave 29C, Pack 23: Deep Math<->Physics Base Reality
& Mathematical Discovery Meta-Cognition -- Completing the Exact 200-Node EXOCORE Stack).

Implements 8 genuinely deep mathematical & physics plug-in exonodes over a bit-exact
4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH). Every individual
kernel probe is engineered for ultra-fast CPU execution (`< 3 ms` per probe).

Eight Deep Plug-In ExoNodes (193-200):
  193. `chern_weil_atiyah_singer_index` (`ChernWeilAtiyahSingerIndexKernel`)
       Fukui-Hatsugai-Suzuki gauge-invariant lattice Chern number on T^2, Chern-Weil
       character Newton-Girard identity (`ch_2 = (c_1^2 - 2 c_2)/2`), discrete
       Gauss-Bonnet angle-deficit curvature theorem, and McKean-Singer heat-kernel
       supertrace Atiyah-Singer chiral Dirac index verifier.
  194. `ricci_flow_perelman_entropy` (`RicciFlowPerelmanEntropyKernel`)
       Exact Bianchi IX / Berger S^3 Hamilton Ricci flow RK4 & Type-I blow-up scaling,
       Perelman F-functional & W-entropy monotonicity identity
       (`dW/dt = 2 tau |Ric - g/(2 tau)|^2 >= 0`), and exact graph Ollivier-Ricci
       curvature via primal-dual verified minimum-cost flow 1-Wasserstein distance.
  195. `hodge_dec_cohomology_harmonic` (`HodgeDECCohomologyHarmonicKernel`)
       Discrete Exterior Calculus simplicial cochain complex (`d_1 d_0 == 0`) on
       disk, annulus, sphere S^2 & 7-vertex minimal torus T^2, exact Hodge-star
       weighted Helmholtz-Hodge orthogonal decomposition, Betti numbers, Euler-Poincare
       identity, and harmonic cohomology obstruction detector.
  196. `lll_pslq_lattice_sphere_packing` (`LLLPSLQLatticeSpherePackingKernel`)
       Exact E_8 even unimodular root lattice & Viazovska pi^4/384 sphere-packing
       density, exact LLL basis reduction (size reduction, Lovasz condition, unimodular
       GL_n(Z) invariance), and exact Ferguson-Bailey PSLQ integer-relation discovery
       with lower-bound exclusion certificate.
  197. `additive_comb_gowers_harmonic` (`AdditiveCombGowersHarmonicKernel`)
       Discrete Fourier analysis on Z_N, exact Gowers U^2 (direct quadruple & Fourier
       l^4) and U^3 uniformity norms (detecting quadratic phase obstructions invisible
       to U^2), exact 3-AP density & generalized von Neumann / Roth bound, and exact
       Donoho-Stark + Tao Chebotarev uncertainty principles.
  198. `info_geom_amari_holography` (`InfoGeomAmariHolographyKernel`)
       Classical Fisher-Rao metric & Amari dualistically flat (e, m)-Pythagorean
       theorem via exact I-projection, Quantum Bures / Uhlmann fidelity & SLD Quantum
       Fisher Information (`F_Q <= 4 Var_rho(H)`), and exact Ryu-Takayanagi min-cut
       holographic entropy cone (SA, SSA & Monogamy of Mutual Information `-I_3 >= 0`).
  199. `knot_tqft_verlinde_fusion` (`KnotTQFTVerlindeFusionKernel`)
       Exact Temperley-Lieb TL_2/TL_3 braid representation computing integer Laurent
       Jones polynomials `V_K(t)` (trefoil chirality, figure-eight amphichirality,
       Reidemeister II / conjugation invariance), and exact SU(2)_k Chern-Simons
       modular S, T matrices (`(ST)^3 = I`) & Verlinde integer fusion rules.
  200. `math_discovery_duality_meta_planner` (`MathDiscoveryDualityMetaPlannerKernel`)
       Crown-jewel 200th exonode: exact Sum-of-Squares (SOS) PSD Gram-matrix positivity
       witnesses, exact Kronecker Lyapunov stability certification, companion-matrix
       critical-point counterexample refuter, held-out invariant conjecture mining,
       and acyclic cross-domain 7-node duality proof planner.

Guarantees across ALL 8 exonodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `1.0000` held-out
     accuracy across ALL 4 dims, and `0/80` casual-chat false fires across all 4 sockets
     (20 controls x 4 sockets) plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank193To200Pack`,
     `certify_200node_pack`, `verify_200node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_23_nodes_193_200"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 23
WAVE_NAME = "Wave 29C"
RECEIPT_SCHEMA_VERSION = "exocore.exocore_200node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_23_nodes_193_200_cert.json"

EXONODE_IDS_193_200: tuple[int, ...] = (193, 194, 195, 196, 197, 198, 199, 200)
EXONODE_IDS_193_TO_200: tuple[int, ...] = EXONODE_IDS_193_200

EXONODE_NAMES_193_200: tuple[str, ...] = (
    "chern_weil_atiyah_singer_index",
    "ricci_flow_perelman_entropy",
    "hodge_dec_cohomology_harmonic",
    "lll_pslq_lattice_sphere_packing",
    "additive_comb_gowers_harmonic",
    "info_geom_amari_holography",
    "knot_tqft_verlinde_fusion",
    "math_discovery_duality_meta_planner",
)
EXONODE_NAMES_193_TO_200: tuple[str, ...] = EXONODE_NAMES_193_200

EXONODE_SPECS_193_200: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 193,
        "exonode_name": "chern_weil_atiyah_singer_index",
        "source_paper": "Chern-Weil Characteristic Classes, Fukui-Hatsugai-Suzuki Lattice Chern Number, Gauss-Bonnet & McKean-Singer Atiyah-Singer Index",
        "domain": "chern_weil_fhs_gauss_bonnet_atiyah_singer_topological_index",
    },
    {
        "exonode_id": 194,
        "exonode_name": "ricci_flow_perelman_entropy",
        "source_paper": "Hamilton (1982) Ricci Flow, Perelman (2002) F/W-Entropy Monotonicity & Ollivier (2009) Coarse Ricci Curvature",
        "domain": "ricci_flow_bianchi_ix_perelman_fw_entropy_ollivier_ricci",
    },
    {
        "exonode_id": 195,
        "exonode_name": "hodge_dec_cohomology_harmonic",
        "source_paper": "Desbrun-Hirani Discrete Exterior Calculus (DEC), Hodge-Helmholtz Orthogonal Decomposition & Simplicial Cohomology Obstructions",
        "domain": "hodge_dec_d2_zero_orthogonal_decomposition_harmonic_cohomology",
    },
    {
        "exonode_id": 196,
        "exonode_name": "lll_pslq_lattice_sphere_packing",
        "source_paper": "Lenstra-Lenstra-Lovasz (1982) LLL, Ferguson-Bailey (1999) PSLQ & Viazovska (2016) E_8 Unimodular Sphere Packing",
        "domain": "e8_sphere_packing_lll_lovasz_pslq_integer_relation_discovery",
    },
    {
        "exonode_id": 197,
        "exonode_name": "additive_comb_gowers_harmonic",
        "source_paper": "Gowers (2001) U^2/U^3 Uniformity Norms, Roth 3-AP Fourier Bias & Donoho-Stark / Tao (2005) Uncertainty Principles",
        "domain": "additive_combinatorics_gowers_u2_u3_3ap_donoho_stark_tao",
    },
    {
        "exonode_id": 198,
        "exonode_name": "info_geom_amari_holography",
        "source_paper": "Amari Information Geometry (e/m-Pythagorean Duality), Uhlmann-Bures Quantum Fisher Metric & Ryu-Takayanagi Holographic Cone (SSA/MMI)",
        "domain": "fisher_rao_amari_pythagorean_bures_qfi_ryu_takayanagi_mmi",
    },
    {
        "exonode_id": 199,
        "exonode_name": "knot_tqft_verlinde_fusion",
        "source_paper": "Jones (1985) & Kauffman (1987) Temperley-Lieb Knot Chirality Invariants, Witten SU(2)_k Chern-Simons & Verlinde (1988) Fusion",
        "domain": "kauffman_jones_temperley_lieb_chirality_su2k_verlinde_tqft",
    },
    {
        "exonode_id": 200,
        "exonode_name": "math_discovery_duality_meta_planner",
        "source_paper": "Parrilo SOS Gram Positivity, Kronecker Lyapunov Witnesses, Companion-Matrix Counterexample Refutation & Cross-Domain Duality Planning",
        "domain": "conjecture_mining_sos_lyapunov_counterexample_duality_meta_planner",
    },
)
EXONODE_SPECS_193_TO_200: tuple[dict[str, Any], ...] = EXONODE_SPECS_193_200

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "deepseek:5120": {
        "socket_id": "deepseek:5120",
        "family": "deepseek",
        "legacy_socket_id": "deepseek_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "DeepSeek-5120 (MoE + Engram)",
    },
    "inkling:2304": {
        "socket_id": "inkling:2304",
        "family": "inkling",
        "legacy_socket_id": "inkling_2_mini",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (3x Looped MoE)",
    },
    "nemotron:2688": {
        "socket_id": "nemotron:2688",
        "family": "nemotron",
        "legacy_socket_id": "nemotron_cascade_3",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "qwen:3072": {
        "socket_id": "qwen:3072",
        "family": "qwen",
        "legacy_socket_id": "muse_30b",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Qwen / Compact-30B Class",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "deepseek:5120",
    2304: "inkling:2304",
    2688: "nemotron:2688",
    3072: "qwen:3072",
}

_SOCKET_ID_ALIASES: dict[str, str] = {
    "deepseek_5120": "deepseek:5120",
    "deepseek": "deepseek:5120",
    "inkling_2_mini": "inkling:2304",
    "inkling": "inkling:2304",
    "nemotron_cascade_3": "nemotron:2688",
    "nemotron": "nemotron:2688",
    "muse_30b": "qwen:3072",
    "qwen": "qwen:3072",
    "qwen_30b": "qwen:3072",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 exonodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
MIN_HELD_OUT_ACCURACY = 0.98
MAX_KERNEL_PROBE_MS = 3.0
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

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
    "chern_weil_atiyah_singer_index": (
        "chern-weil",
        "chern weil",
        "chern number",
        "atiyah-singer",
        "atiyah singer",
        "gauss-bonnet",
        "mckean-singer",
        "dirac index",
        "characteristic class",
    ),
    "ricci_flow_perelman_entropy": (
        "ricci flow",
        "perelman",
        "w-entropy",
        "f-functional",
        "ollivier-ricci",
        "ollivier ricci",
        "berger sphere",
        "bianchi ix",
        "neck pinch",
    ),
    "hodge_dec_cohomology_harmonic": (
        "hodge decomposition",
        "discrete exterior calculus",
        "cohomology",
        "betti number",
        "harmonic 1-form",
        "harmonic obstruction",
        "euler-poincare",
        "coboundary",
    ),
    "lll_pslq_lattice_sphere_packing": (
        "e8 lattice",
        "e_8",
        "sphere packing",
        "viazovska",
        "lll reduction",
        "lovasz",
        "pslq",
        "integer relation",
        "unimodular lattice",
    ),
    "additive_comb_gowers_harmonic": (
        "gowers",
        "u2 norm",
        "u3 norm",
        "3-ap",
        "arithmetic progression",
        "fourier bias",
        "donoho-stark",
        "tao uncertainty",
        "additive combinatorics",
    ),
    "info_geom_amari_holography": (
        "fisher-rao",
        "bures metric",
        "amari",
        "pythagorean duality",
        "ryu-takayanagi",
        "strong subadditivity",
        "monogamy of mutual information",
        "quantum fisher",
        "holographic",
    ),
    "knot_tqft_verlinde_fusion": (
        "kauffman",
        "jones polynomial",
        "temperley-lieb",
        "verlinde",
        "chern-simons",
        "su(2)_k",
        "knot chirality",
        "tqft",
        "modular s-matrix",
    ),
    "math_discovery_duality_meta_planner": (
        "conjecture mining",
        "counterexample",
        "sum-of-squares",
        "sos witness",
        "lyapunov witness",
        "duality proof",
        "meta-planner",
        "obstruction hunting",
    ),
}

DUALITY_DOMAINS_7: tuple[str, ...] = (
    "chern_weil_topology",
    "ricci_flow_geometry",
    "hodge_dec_cohomology",
    "lattice_pslq_number_theory",
    "gowers_harmonic_analysis",
    "amari_holographic_info_geom",
    "knot_tqft_modular_fusion",
)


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
# ExoNode 193: Chern-Weil Characteristic Classes, Gauss-Bonnet & Atiyah-Singer
# ===========================================================================


class ChernWeilAtiyahSingerIndexKernel:
    """ExoNode 193 (`chern_weil_atiyah_singer_index`).

    Exact topological index & characteristic-class telemetry:
      - Fukui-Hatsugai-Suzuki (FHS) gauge-invariant lattice Chern number `c_1` on T^2
        for Qi-Wu-Zhang Bloch bundles, with explicit local U(1) gauge-invariance proof.
      - Exact Chern-Weil elementary symmetric characteristic polynomials
        `det(I + (i / 2pi) Omega) = 1 + c_1 + c_2 + ...` and exact Newton-Girard
        Chern-character identity `ch_2 = (c_1^2 - 2 c_2) / 2`.
      - Exact discrete Gauss-Bonnet theorem: sum of polyhedral vertex angle deficits
        `sum_v delta_v = 2 pi chi = 2 pi (2 - 2g)` and `V - E + F = chi`.
      - Exact McKean-Singer heat-kernel supertrace Atiyah-Singer chiral Dirac index:
        `Str(exp(-t D^2)) = Tr(exp(-t D_+^H D_+)) - Tr(exp(-t D_+ D_+^H)) = ind(D_+)`
        verified invariant across heat times `t_1 != t_2`.
    """

    EXONODE_ID = 193
    EXONODE_NAME = "chern_weil_atiyah_singer_index"
    REGIME_LABELS: dict[int, str] = {
        0: "CHERN_WEIL_ATIYAH_SINGER_INDEX_EXACT",
        1: "TOPOLOGICAL_INDEX_OR_GAUSS_BONNET_IDENTITY_VIOLATION",
        2: "SPECTRAL_GAP_CLOSURE_OR_BUNDLE_SINGULARITY",
    }

    def __init__(
        self,
        *,
        identity_tol: float = 1e-7,
        min_spectral_gap: float = 0.20,
        max_plaquette_flux_frac: float = 0.92,
    ) -> None:
        self.identity_tol = float(identity_tol)
        self.min_spectral_gap = float(min_spectral_gap)
        self.max_plaquette_flux_frac = float(max_plaquette_flux_frac)

    @staticmethod
    def qwz_bloch_eigenvectors(mass: float, grid_n: int = 8) -> dict[str, Any]:
        """Compute exact lower-band eigenvectors of Qi-Wu-Zhang Chern insulator on T^2."""
        n = max(int(grid_n), 4)
        ks = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
        kx, ky = np.meshgrid(ks, ks, indexing="ij")
        dx = np.sin(kx)
        dy = np.sin(ky)
        dz = float(mass) + np.cos(kx) + np.cos(ky)
        energy = np.sqrt(dx * dx + dy * dy + dz * dz)
        min_gap = float(2.0 * np.min(energy))

        # Two pole-free gauge patches on S^2 so there is zero 0/0 division anywhere!
        safe_e = np.maximum(energy, 1e-12)
        pos_mask = dz >= 0.0
        denom_pos = np.sqrt(np.maximum(2.0 * safe_e * (safe_e + np.maximum(dz, 0.0)), 1e-24))
        denom_neg = np.sqrt(np.maximum(2.0 * safe_e * (safe_e - np.minimum(dz, 0.0)), 1e-24))

        u0_pos = (dx - 1j * dy) / denom_pos
        u1_pos = -(safe_e + np.maximum(dz, 0.0)) / denom_pos
        u0_neg = (safe_e - np.minimum(dz, 0.0)) / denom_neg
        u1_neg = -(dx + 1j * dy) / denom_neg

        u = np.empty((n, n, 2), dtype=np.complex128)
        u[..., 0] = np.where(pos_mask, u0_pos, u0_neg)
        u[..., 1] = np.where(pos_mask, u1_pos, u1_neg)
        norms = np.linalg.norm(u, axis=-1, keepdims=True)
        u = u / np.maximum(norms, 1e-15)
        return {"u_grid": u, "min_spectral_gap": min_gap, "grid_n": n, "mass": float(mass)}

    @staticmethod
    def fhs_lattice_chern_number(
        u_grid: np.ndarray, *, gauge_phases: np.ndarray | None = None
    ) -> dict[str, Any]:
        """Compute exact Fukui-Hatsugai-Suzuki plaquette Berry curvature & Chern number on T^2."""
        u = np.asarray(u_grid, dtype=np.complex128)
        if u.ndim != 3:
            raise ValueError(f"Expected u_grid shape (Nx, Ny, m), got {u.shape}")
        if gauge_phases is not None:
            ph = np.asarray(gauge_phases, dtype=np.float64)
            u = u * np.exp(1j * ph)[..., None]

        u_xp = np.roll(u, -1, axis=0)
        u_yp = np.roll(u, -1, axis=1)

        ov_x = np.sum(np.conj(u) * u_xp, axis=-1)
        ov_y = np.sum(np.conj(u) * u_yp, axis=-1)
        min_link_overlap = float(min(np.min(np.abs(ov_x)), np.min(np.abs(ov_y))))

        ux = ov_x / np.maximum(np.abs(ov_x), 1e-15)
        uy = ov_y / np.maximum(np.abs(ov_y), 1e-15)
        ux_yp = np.roll(ux, -1, axis=1)
        uy_xp = np.roll(uy, -1, axis=0)

        plaq = ux * uy_xp * np.conj(ux_yp) * np.conj(uy)
        flux = np.angle(plaq)
        chern_float = float(np.sum(flux) / (2.0 * math.pi))
        chern_int = int(round(chern_float))
        quantization_err = abs(chern_float - float(chern_int))
        max_abs_flux = float(np.max(np.abs(flux)))
        return {
            "chern_float": chern_float,
            "chern_int": chern_int,
            "quantization_error": quantization_err,
            "max_abs_plaquette_flux": max_abs_flux,
            "min_link_overlap": min_link_overlap,
        }

    @staticmethod
    def chern_weil_classes(omega_skew_herm: np.ndarray) -> dict[str, Any]:
        """Compute exact Chern-Weil polynomials c_1, c_2 and Chern character ch_1, ch_2."""
        om = np.asarray(omega_skew_herm, dtype=np.complex128)
        if om.ndim != 2 or om.shape[0] != om.shape[1]:
            raise ValueError(f"Expected square curvature matrix, got {om.shape}")
        skew_herm_err = float(np.linalg.norm(om + om.conj().T, ord="fro"))
        # Hermitian operator H_cw = (i / 2pi) Omega (real eigenvalues when Omega is skew-Hermitian)
        H_cw = (1j / (2.0 * math.pi)) * om
        H_sym = 0.5 * (H_cw + H_cw.conj().T)
        eigs = np.linalg.eigvalsh(H_sym)
        c1 = float(np.sum(eigs))
        # Elementary symmetric polynomial e_2 = sum_{i < j} lam_i lam_j = ((sum lam)^2 - sum lam^2)/2
        sum_sq = float(np.sum(eigs * eigs))
        c2 = 0.5 * (c1 * c1 - sum_sq)
        ch1 = c1
        ch2 = 0.5 * sum_sq
        # Exact Newton-Girard identity: ch_2 == (c_1^2 - 2 c_2) / 2
        newton_err = abs(ch2 - 0.5 * (c1 * c1 - 2.0 * c2))
        total_chern_det = float(np.prod(1.0 + eigs))
        return {
            "c1": c1,
            "c2": c2,
            "ch1": ch1,
            "ch2": ch2,
            "total_chern_det": total_chern_det,
            "skew_hermitian_error": skew_herm_err,
            "newton_girard_error": newton_err,
        }

    @staticmethod
    def mckean_singer_dirac_index(
        D_plus: np.ndarray, *, t1: float = 0.35, t2: float = 1.40, sv_tol: float = 1e-8
    ) -> dict[str, Any]:
        """Verify Atiyah-Singer chiral index via McKean-Singer heat-kernel supertrace invariance."""
        Dp = np.asarray(D_plus, dtype=np.complex128)
        if Dp.ndim != 2:
            raise ValueError(f"Expected 2D chiral Dirac block D_plus, got {Dp.shape}")
        n_minus, n_plus = Dp.shape
        # Exact singular values of D_plus: nonzero eigenvalues of D_+^H D_+ and D_+ D_+^H match!
        svals = np.linalg.svd(Dp, compute_uv=False)
        nonzero_sv = svals[svals > float(sv_tol)]
        rank = int(nonzero_sv.size)
        dim_ker_plus = int(n_plus - rank)
        dim_ker_minus = int(n_minus - rank)
        analytic_index = dim_ker_plus - dim_ker_minus

        # Exact matrix heat-kernel supertraces Str(exp(-t D^2)) = Tr(exp(-t D_+^H D_+)) - Tr(exp(-t D_+ D_+^H))
        H_plus = Dp.conj().T @ Dp
        H_minus = Dp @ Dp.conj().T
        e_plus = np.linalg.eigvalsh(0.5 * (H_plus + H_plus.conj().T))
        e_minus = np.linalg.eigvalsh(0.5 * (H_minus + H_minus.conj().T))

        str_t1 = float(np.sum(np.exp(-float(t1) * e_plus)) - np.sum(np.exp(-float(t1) * e_minus)))
        str_t2 = float(np.sum(np.exp(-float(t2) * e_plus)) - np.sum(np.exp(-float(t2) * e_minus)))
        heat_invariance_err = abs(str_t1 - str_t2)
        index_heat_err = max(abs(str_t1 - float(analytic_index)), abs(str_t2 - float(analytic_index)))
        min_nonzero_sv = float(np.min(nonzero_sv)) if nonzero_sv.size > 0 else 0.0
        return {
            "analytic_index": analytic_index,
            "dim_ker_plus": dim_ker_plus,
            "dim_ker_minus": dim_ker_minus,
            "supertrace_t1": str_t1,
            "supertrace_t2": str_t2,
            "heat_invariance_error": heat_invariance_err,
            "index_heat_error": index_heat_err,
            "min_nonzero_singular_value": min_nonzero_sv,
        }

    def verify_index_bundle(
        self,
        *,
        mass: float,
        grid_n: int,
        omega_skew_herm: np.ndarray,
        vertex_angle_deficits: np.ndarray,
        surface_vef: tuple[int, int, int],
        genus: int,
        D_plus: np.ndarray,
        gauge_phases: np.ndarray | None = None,
        claimed_chern_int: int | None = None,
        claimed_dirac_index: int | None = None,
        claimed_ch2: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Chern-Weil classes, FHS Chern number, Gauss-Bonnet & McKean-Singer Dirac index."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        qwz = self.qwz_bloch_eigenvectors(mass, grid_n=grid_n)
        fhs_raw = self.fhs_lattice_chern_number(qwz["u_grid"])
        if gauge_phases is None:
            ph = np.linspace(0.1, 2.7, qwz["grid_n"] * qwz["grid_n"]).reshape(qwz["grid_n"], qwz["grid_n"])
        else:
            ph = np.asarray(gauge_phases, dtype=np.float64)
        fhs_gauged = self.fhs_lattice_chern_number(qwz["u_grid"], gauge_phases=ph)
        gauge_invariance_err = abs(fhs_raw["chern_float"] - fhs_gauged["chern_float"])

        cw = self.chern_weil_classes(omega_skew_herm)
        ch2_claim_err = 0.0 if claimed_ch2 is None else abs(float(claimed_ch2) - cw["ch2"])

        deficits = np.asarray(vertex_angle_deficits, dtype=np.float64).reshape(-1)
        v_cnt, e_cnt, f_cnt = (int(surface_vef[0]), int(surface_vef[1]), int(surface_vef[2]))
        chi_comb = v_cnt - e_cnt + f_cnt
        chi_genus = 2 - 2 * int(genus)
        gb_sum = float(np.sum(deficits))
        gb_error = abs(gb_sum - 2.0 * math.pi * float(chi_genus))
        euler_comb_err = abs(chi_comb - chi_genus)

        ms = self.mckean_singer_dirac_index(D_plus)
        chern_claim_err = 0 if claimed_chern_int is None else abs(int(claimed_chern_int) - fhs_raw["chern_int"])
        dirac_claim_err = 0 if claimed_dirac_index is None else abs(int(claimed_dirac_index) - ms["analytic_index"])

        identity_violation = (
            cw["skew_hermitian_error"] > self.identity_tol
            or cw["newton_girard_error"] > self.identity_tol
            or ch2_claim_err > self.identity_tol
            or gauge_invariance_err > self.identity_tol
            or gb_error > 1e-6
            or euler_comb_err != 0
            or ms["heat_invariance_error"] > self.identity_tol
            or ms["index_heat_error"] > self.identity_tol
            or chern_claim_err != 0
            or dirac_claim_err != 0
        )

        gap_or_singularity = (
            qwz["min_spectral_gap"] < self.min_spectral_gap
            or fhs_raw["quantization_error"] > 1e-5
            or fhs_raw["max_abs_plaquette_flux"] > self.max_plaquette_flux_frac * math.pi
            or fhs_raw["min_link_overlap"] < 0.20
            or (ms["min_nonzero_singular_value"] > 0.0 and ms["min_nonzero_singular_value"] < 0.05)
        )

        if identity_violation:
            regime = 1
        elif gap_or_singularity:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log10(max(cw["skew_hermitian_error"] + ch2_claim_err + 1e-15, 1e-15)) + 9.0, -1.5, 2.5)),
                float(np.clip(gb_error * 4.0 + float(euler_comb_err) * 2.0, -0.8, 2.5)),
                float(np.clip(float(chern_claim_err + dirac_claim_err) * 2.0 + ms["heat_invariance_error"] * 1e6, -0.8, 2.5)),
                float(np.clip((self.min_spectral_gap - qwz["min_spectral_gap"]) * 8.0, -1.5, 2.5)),
                float(np.clip((fhs_raw["max_abs_plaquette_flux"] / math.pi - 0.80) * 10.0, -1.5, 2.5)),
                float(np.clip((0.35 - fhs_raw["min_link_overlap"]) * 6.0, -1.5, 2.5)),
                2.4 if identity_violation else -0.8,
                2.4 if gap_or_singularity else -0.8,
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
            "is_index_bundle_valid": regime == 0,
            "chern_int": fhs_raw["chern_int"],
            "chern_float": fhs_raw["chern_float"],
            "chern_quantization_error": fhs_raw["quantization_error"],
            "gauge_invariance_error": gauge_invariance_err,
            "min_spectral_gap": qwz["min_spectral_gap"],
            "max_abs_plaquette_flux": fhs_raw["max_abs_plaquette_flux"],
            "min_link_overlap": fhs_raw["min_link_overlap"],
            "c1": cw["c1"],
            "c2": cw["c2"],
            "ch2": cw["ch2"],
            "skew_hermitian_error": cw["skew_hermitian_error"],
            "newton_girard_error": cw["newton_girard_error"],
            "gauss_bonnet_error": gb_error,
            "euler_characteristic": chi_comb,
            "analytic_dirac_index": ms["analytic_index"],
            "heat_invariance_error": ms["heat_invariance_error"],
            "index_heat_error": ms["index_heat_error"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic topological bundle / index probes for Regimes 0, 1, 2."""
        # Clean QWZ mass strictly inside a gapped topological phase (-1.4..-0.6 or 0.6..1.4 or 2.6..3.2)
        phase_choice = int(rng.integers(0, 3))
        if phase_choice == 0:
            mass = float(rng.uniform(-1.35, -0.65))
        elif phase_choice == 1:
            mass = float(rng.uniform(0.65, 1.35))
        else:
            mass = float(rng.uniform(2.60, 3.20))

        # Skew-Hermitian curvature matrix Omega in u(4)
        A = rng.normal(0.0, 1.0, size=(4, 4)) + 1j * rng.normal(0.0, 1.0, size=(4, 4))
        omega = 0.5 * (A - A.conj().T)

        # Closed polyhedral surface: genus 0 (octahedron V=6,E=12,F=8) or genus 1 (torus V=7,E=21,F=14)
        genus = int(rng.integers(0, 2))
        if genus == 0:
            vef = (6, 12, 8)
            chi = 2
            n_v = 6
        else:
            vef = (7, 21, 14)
            chi = 0
            n_v = 7
        deficits = rng.normal(0.0, 0.25, size=(n_v,))
        deficits += (2.0 * math.pi * float(chi) - float(np.sum(deficits))) / float(n_v)

        # Chiral Dirac operator D_plus: (n_minus x n_plus) with well-conditioned nonzero singular values
        ind_target = int(rng.choice([-2, -1, 1, 2]))
        n_minus = 5
        n_plus = n_minus + ind_target
        r_min = min(n_minus, n_plus)
        u_d, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n_minus, n_minus)) + 1j * rng.normal(0.0, 1.0, size=(n_minus, n_minus)))
        v_d, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n_plus, n_plus)) + 1j * rng.normal(0.0, 1.0, size=(n_plus, n_plus)))
        s_d = rng.uniform(0.6, 1.8, size=(r_min,))
        D_plus = u_d[:, :r_min] @ np.diag(s_d) @ v_d[:, :r_min].conj().T

        gauge_phases = rng.uniform(-math.pi, math.pi, size=(8, 8))

        qwz_ref = self.qwz_bloch_eigenvectors(mass, grid_n=8)
        fhs_ref = self.fhs_lattice_chern_number(qwz_ref["u_grid"])
        cw_ref = self.chern_weil_classes(omega)

        if regime_target == 0:
            return {
                "mass": mass,
                "grid_n": 8,
                "omega_skew_herm": omega,
                "vertex_angle_deficits": deficits,
                "surface_vef": vef,
                "genus": genus,
                "D_plus": D_plus,
                "gauge_phases": gauge_phases,
                "claimed_chern_int": fhs_ref["chern_int"],
                "claimed_dirac_index": ind_target,
                "claimed_ch2": cw_ref["ch2"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Wrong claimed Dirac index or Chern number (Atiyah-Singer violation)
                return {
                    "mass": mass,
                    "grid_n": 8,
                    "omega_skew_herm": omega,
                    "vertex_angle_deficits": deficits,
                    "surface_vef": vef,
                    "genus": genus,
                    "D_plus": D_plus,
                    "gauge_phases": gauge_phases,
                    "claimed_chern_int": fhs_ref["chern_int"] + int(rng.choice([-1, 1])),
                    "claimed_dirac_index": ind_target + int(rng.choice([-2, 2])),
                    "claimed_ch2": cw_ref["ch2"],
                }
            if mode == 1:
                # Gauss-Bonnet deficit corruption
                bad_def = deficits.copy()
                bad_def[0] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.8, 2.0))
                return {
                    "mass": mass,
                    "grid_n": 8,
                    "omega_skew_herm": omega,
                    "vertex_angle_deficits": bad_def,
                    "surface_vef": vef,
                    "genus": genus,
                    "D_plus": D_plus,
                    "gauge_phases": gauge_phases,
                    "claimed_chern_int": fhs_ref["chern_int"],
                    "claimed_dirac_index": ind_target,
                    "claimed_ch2": cw_ref["ch2"],
                }
            # Non-skew-Hermitian curvature matrix & corrupted ch_2
            bad_om = omega + 0.6 * np.eye(4, dtype=np.complex128)
            return {
                "mass": mass,
                "grid_n": 8,
                "omega_skew_herm": bad_om,
                "vertex_angle_deficits": deficits,
                "surface_vef": vef,
                "genus": genus,
                "D_plus": D_plus,
                "gauge_phases": gauge_phases,
                "claimed_chern_int": fhs_ref["chern_int"],
                "claimed_dirac_index": ind_target,
                "claimed_ch2": cw_ref["ch2"] + 0.75,
            }

        if regime_target == 2:
            # Topological phase transition / spectral gap collapse near critical mass m in {-2, 0, +2}
            crit = float(rng.choice([-2.0, 0.0, 2.0]))
            m_crit = crit + float(rng.uniform(-0.025, 0.025))
            qwz_c = self.qwz_bloch_eigenvectors(m_crit, grid_n=8)
            fhs_c = self.fhs_lattice_chern_number(qwz_c["u_grid"])
            return {
                "mass": m_crit,
                "grid_n": 8,
                "omega_skew_herm": omega,
                "vertex_angle_deficits": deficits,
                "surface_vef": vef,
                "genus": genus,
                "D_plus": D_plus,
                "gauge_phases": gauge_phases,
                "claimed_chern_int": fhs_c["chern_int"],
                "claimed_dirac_index": ind_target,
                "claimed_ch2": cw_ref["ch2"],
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_193": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_193"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_gauge_err = 0.0
        max_clean_gb_err = 0.0
        max_clean_heat_err = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_index_bundle(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_gauge_err = max(max_clean_gauge_err, float(res["gauge_invariance_error"]))
                    max_clean_gb_err = max(max_clean_gb_err, float(res["gauss_bonnet_error"]))
                    max_clean_heat_err = max(max_clean_heat_err, float(res["index_heat_error"]))
                    if res["is_index_bundle_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_gauge_invariance_error": max_clean_gauge_err,
            "max_clean_gauss_bonnet_error": max_clean_gb_err,
            "max_clean_mckean_singer_error": max_clean_heat_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 194: Ricci Flow, Perelman F/W-Entropy & Ollivier-Ricci Curvature
# ===========================================================================


class RicciFlowPerelmanEntropyKernel:
    """ExoNode 194 (`ricci_flow_perelman_entropy`).

    Exact intrinsic & discrete geometric flow telemetry:
      - Exact Hamilton Ricci flow `dg/dt = -2 Ric` on Bianchi IX / Berger 3-spheres
        `g = A omega_1^2 + B omega_2^2 + C omega_3^2` integrated via RK4, verifying
        exact Type-I extinction scaling `R(t)(T_* - t) = 3/2` on round S^3.
      - Exact Perelman F-functional (`dF/dt = 2 |Ric|^2 >= 0`) and W-entropy
        (`dW/dt = 2 tau |Ric - g/(2 tau)|^2 >= 0`, vanishing iff shrinking soliton!).
      - Exact graph Ollivier-Ricci curvature `kappa_OR(u,v) = 1 - W_1(mu_u, mu_v)/d(u,v)`
        via exact minimum-cost flow 1-Wasserstein distance with primal-dual certificate.
    """

    EXONODE_ID = 194
    EXONODE_NAME = "ricci_flow_perelman_entropy"
    REGIME_LABELS: dict[int, str] = {
        0: "RICCI_FLOW_PERELMAN_MONOTONE_AND_CURVATURE_HEALTHY",
        1: "PERELMAN_ENTROPY_VIOLATION_OR_METRIC_NON_SPD",
        2: "NECK_PINCH_SINGULARITY_OR_HYPERBOLIC_BOTTLENECK",
    }

    def __init__(
        self,
        *,
        monotonicity_tol: float = 1e-6,
        dual_gap_tol: float = 1e-9,
        max_anisotropy_ratio: float = 4.0,
        min_ollivier_curvature: float = -0.15,
    ) -> None:
        self.monotonicity_tol = float(monotonicity_tol)
        self.dual_gap_tol = float(dual_gap_tol)
        self.max_anisotropy_ratio = float(max_anisotropy_ratio)
        self.min_ollivier_curvature = float(min_ollivier_curvature)

    @staticmethod
    def bianchi_ix_ricci_state(abc: np.ndarray, tau: float) -> dict[str, Any]:
        """Exact orthonormal Ricci eigenvalues, scalar curvature, Perelman F & W on Bianchi IX S^3."""
        a, b, c = float(abc[0]), float(abc[1]), float(abc[2])
        if a <= 0.0 or b <= 0.0 or c <= 0.0 or tau <= 0.0:
            raise ValueError(f"Metric (A,B,C) and tau must be strictly positive, got {(a, b, c)}, tau={tau}")
        prod = a * b * c
        l1 = 2.0 * (a * a - (b - c) ** 2) / prod
        l2 = 2.0 * (b * b - (c - a) ** 2) / prod
        l3 = 2.0 * (c * c - (a - b) ** 2) / prod
        R = l1 + l2 + l3
        ric_sq = l1 * l1 + l2 * l2 + l3 * l3
        vol = 2.0 * (math.pi ** 2) * math.sqrt(prod)
        # Constant f normalized by e^{-f} Vol = (4 pi tau)^{3/2}
        F_val = R
        dF_dt = 2.0 * ric_sq
        W_val = float(tau) * R + math.log(vol) - 1.5 * math.log(4.0 * math.pi * float(tau)) - 3.0
        shift = 0.5 / float(tau)
        dW_dt = 2.0 * float(tau) * ((l1 - shift) ** 2 + (l2 - shift) ** 2 + (l3 - shift) ** 2)
        dabc_dt = np.array([-2.0 * a * l1, -2.0 * b * l2, -2.0 * c * l3], dtype=np.float64)
        return {
            "ricci_eigs": np.array([l1, l2, l3], dtype=np.float64),
            "scalar_R": float(R),
            "vol": float(vol),
            "F_entropy": float(F_val),
            "dF_dt_exact": float(dF_dt),
            "W_entropy": float(W_val),
            "dW_dt_exact": float(dW_dt),
            "dabc_dt": dabc_dt,
        }

    def integrate_bianchi_ix_flow(
        self, abc0: np.ndarray, *, tau0: float, dt: float = 0.01, steps: int = 8
    ) -> dict[str, Any]:
        """Integrate Hamilton Ricci flow via RK4 and verify Perelman F & W monotonicity."""
        abc = np.asarray(abc0, dtype=np.float64).reshape(3).copy()
        if np.any(abc <= 0.0) or float(tau0) <= float(dt) * int(steps):
            return {
                "metric_spd_ok": False,
                "min_F_step_delta": -1.0,
                "min_W_step_delta": -1.0,
                "max_dW_identity_error": 1.0,
                "final_abc": abc,
                "final_anisotropy": 1e6 if np.any(abc <= 0.0) else float(np.max(abc) / np.min(abc)),
                "round_type1_product": 0.0,
                "F_trace": [0.0],
                "W_trace": [0.0],
            }

        def _rhs(state: np.ndarray) -> np.ndarray:
            a, b, c = float(state[0]), float(state[1]), float(state[2])
            return np.array(
                [
                    -4.0 * (a * a - (b - c) ** 2) / (b * c),
                    -4.0 * (b * b - (c - a) ** 2) / (c * a),
                    -4.0 * (c * c - (a - b) ** 2) / (a * b),
                ],
                dtype=np.float64,
            )

        tau = float(tau0)
        st0 = self.bianchi_ix_ricci_state(abc, tau)
        F_trace = [st0["F_entropy"]]
        W_trace = [st0["W_entropy"]]
        max_dW_id_err = 0.0
        min_F_delta = float("inf")
        min_W_delta = float("inf")
        metric_spd = True

        h = float(dt)
        for _ in range(int(steps)):
            k1 = _rhs(abc)
            s2 = abc + 0.5 * h * k1
            if np.any(s2 <= 1e-9):
                metric_spd = False
                break
            k2 = _rhs(s2)
            s3 = abc + 0.5 * h * k2
            if np.any(s3 <= 1e-9):
                metric_spd = False
                break
            k3 = _rhs(s3)
            s4 = abc + h * k3
            if np.any(s4 <= 1e-9):
                metric_spd = False
                break
            k4 = _rhs(s4)
            abc_next = abc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if np.any(abc_next <= 1e-9):
                metric_spd = False
                break

            tau_next = tau - h
            st_prev = self.bianchi_ix_ricci_state(abc, tau)
            # O(h^4) cubic Hermite RK4 midpoint for exact Perelman W-entropy Simpson quadrature
            abc_mid = 0.5 * (abc + abc_next) + (h / 8.0) * (k1 - k4)
            st_mid = self.bianchi_ix_ricci_state(abc_mid, 0.5 * (tau + tau_next))
            st_next = self.bianchi_ix_ricci_state(abc_next, tau_next)

            dF = st_next["F_entropy"] - st_prev["F_entropy"]
            dW = st_next["W_entropy"] - st_prev["W_entropy"]
            min_F_delta = min(min_F_delta, dF)
            min_W_delta = min(min_W_delta, dW)

            # Simpson check of exact Perelman W-entropy derivative integral
            w_int = (h / 6.0) * (st_prev["dW_dt_exact"] + 4.0 * st_mid["dW_dt_exact"] + st_next["dW_dt_exact"])
            max_dW_id_err = max(max_dW_id_err, abs(dW - w_int))

            abc = abc_next
            tau = tau_next
            F_trace.append(st_next["F_entropy"])
            W_trace.append(st_next["W_entropy"])

        final_aniso = float(np.max(abc) / np.min(abc)) if metric_spd else 1e6
        # Exact round-sphere Type-I scaling check: for round S^3 of radius^2 = r2, T_* = r2 / 4, R * T_* = 1.5
        r2_mean = float(np.mean(abc))
        st_fin = self.bianchi_ix_ricci_state(abc, tau) if metric_spd else {"scalar_R": 0.0}
        round_type1 = float(st_fin["scalar_R"] * (r2_mean / 4.0)) if metric_spd else 0.0

        return {
            "metric_spd_ok": metric_spd,
            "min_F_step_delta": float(min_F_delta if math.isfinite(min_F_delta) else -1.0),
            "min_W_step_delta": float(min_W_delta if math.isfinite(min_W_delta) else -1.0),
            "max_dW_identity_error": float(max_dW_id_err),
            "final_abc": abc,
            "final_anisotropy": final_aniso,
            "round_type1_product": round_type1,
            "F_trace": F_trace,
            "W_trace": W_trace,
        }

    @staticmethod
    def exact_wasserstein_1(p: np.ndarray, q: np.ndarray, dist_matrix: np.ndarray) -> tuple[float, float]:
        """Exact 1-Wasserstein distance via min-cost flow + Johnson-Bellman-Ford dual gap."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        D = np.asarray(dist_matrix, dtype=np.float64)
        diff = p64 - q64
        sup_idx = [i for i, v in enumerate(diff) if v > 1e-13]
        dem_idx = [j for j, v in enumerate(diff) if v < -1e-13]
        if not sup_idx or not dem_idx:
            return 0.0, 0.0

        ns, nd = len(sup_idx), len(dem_idx)
        src = 0
        snk = ns + nd + 1
        n_nodes = snk + 1
        # Adjacency list: [to, rev_idx, cap, cost]
        adj: list[list[list[Any]]] = [[] for _ in range(n_nodes)]

        def _add_edge(u: int, v: int, cap: float, cost: float) -> None:
            adj[u].append([v, len(adj[v]), float(cap), float(cost)])
            adj[v].append([u, len(adj[u]) - 1, 0.0, -float(cost)])

        total_supply = 0.0
        for i, si in enumerate(sup_idx):
            amt = float(diff[si])
            total_supply += amt
            _add_edge(src, 1 + i, amt, 0.0)
        for j, dj in enumerate(dem_idx):
            _add_edge(1 + ns + j, snk, float(-diff[dj]), 0.0)
        for i, si in enumerate(sup_idx):
            for j, dj in enumerate(dem_idx):
                _add_edge(1 + i, 1 + ns + j, total_supply + 1.0, float(D[si, dj]))

        flow = 0.0
        primal_cost = 0.0
        while flow < total_supply - 1e-13:
            dist = [math.inf] * n_nodes
            parent_v = [-1] * n_nodes
            parent_e = [-1] * n_nodes
            in_q = [False] * n_nodes
            dist[src] = 0.0
            q_bfs: deque[int] = deque([src])
            in_q[src] = True
            while q_bfs:
                u = q_bfs.popleft()
                in_q[u] = False
                du = dist[u]
                for ei, edge in enumerate(adj[u]):
                    v, _, cap, cost = edge
                    if cap > 1e-14 and du + cost < dist[v] - 1e-14:
                        dist[v] = du + cost
                        parent_v[v] = u
                        parent_e[v] = ei
                        if not in_q[v]:
                            q_bfs.append(v)
                            in_q[v] = True
            if not math.isfinite(dist[snk]):
                break
            aug = total_supply - flow
            cur = snk
            while cur != src:
                u = parent_v[cur]
                ei = parent_e[cur]
                aug = min(aug, float(adj[u][ei][2]))
                cur = u
            cur = snk
            while cur != src:
                u = parent_v[cur]
                ei = parent_e[cur]
                rev = int(adj[u][ei][1])
                adj[u][ei][2] -= aug
                adj[cur][rev][2] += aug
                cur = u
            flow += aug
            primal_cost += aug * dist[snk]

        # Recover exact Kantorovich dual potentials via Bellman-Ford on residual bipartite edges
        pot = [0.0] * (ns + nd)
        for _ in range(ns + nd):
            changed = False
            for i in range(ns):
                u = 1 + i
                for edge in adj[u]:
                    v, _, cap, cost = edge
                    if 1 + ns <= v < snk and cap > 1e-14:
                        j_idx = ns + (v - (1 + ns))
                        if pot[i] + cost < pot[j_idx] - 1e-14:
                            pot[j_idx] = pot[i] + cost
                            changed = True
            for j in range(nd):
                v = 1 + ns + j
                for edge in adj[v]:
                    u, _, cap, cost = edge
                    if 1 <= u <= ns and cap > 1e-14:
                        i_idx = u - 1
                        if pot[ns + j] + cost < pot[i_idx] - 1e-14:
                            pot[i_idx] = pot[ns + j] + cost
                            changed = True
            if not changed:
                break

        dual_cost = sum(float(-diff[dj]) * pot[ns + j] for j, dj in enumerate(dem_idx)) - sum(
            float(diff[si]) * pot[i] for i, si in enumerate(sup_idx)
        )
        return float(primal_cost), abs(float(primal_cost - dual_cost))

    def ollivier_ricci_graph(
        self, adj_matrix: np.ndarray, *, idleness: float = 0.0
    ) -> dict[str, Any]:
        """Compute exact Ollivier-Ricci curvature across all edges of a simple unweighted graph."""
        A = (np.asarray(adj_matrix, dtype=np.float64) > 0.5).astype(np.float64)
        n = int(A.shape[0])
        np.fill_diagonal(A, 0.0)
        A = np.maximum(A, A.T)

        # Exact all-pairs shortest paths (Floyd-Warshall, n <= 12 -> ~0.01 ms)
        D = np.where(A > 0.5, 1.0, float(n + 10))
        np.fill_diagonal(D, 0.0)
        for k in range(n):
            D = np.minimum(D, D[:, k : k + 1] + D[k : k + 1, :])

        deg = np.sum(A, axis=1)
        alpha = float(idleness)
        mu = np.zeros((n, n), dtype=np.float64)
        for u in range(n):
            mu[u, u] = alpha
            if deg[u] > 0.0:
                mu[u] += ((1.0 - alpha) / deg[u]) * A[u]
            else:
                mu[u, u] = 1.0

        curvatures: list[float] = []
        max_dual_gap = 0.0
        for u in range(n):
            for v in range(u + 1, n):
                if A[u, v] > 0.5:
                    w1, dgap = self.exact_wasserstein_1(mu[u], mu[v], D)
                    curvatures.append(1.0 - w1 / float(D[u, v]))
                    max_dual_gap = max(max_dual_gap, dgap)

        if not curvatures:
            return {"min_curvature": 0.0, "mean_curvature": 0.0, "max_dual_gap": 0.0, "num_edges": 0}
        return {
            "min_curvature": float(min(curvatures)),
            "mean_curvature": float(np.mean(curvatures)),
            "max_dual_gap": float(max_dual_gap),
            "num_edges": len(curvatures),
        }

    def verify_ricci_flow(
        self,
        *,
        abc0: np.ndarray,
        tau0: float,
        dt: float,
        steps: int,
        graph_adj: np.ndarray,
        idleness: float = 0.0,
        claimed_min_W_delta: float | None = None,
        claimed_min_ollivier: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Bianchi IX Ricci flow, Perelman F/W monotonicity & Ollivier-Ricci curvature."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        flow = self.integrate_bianchi_ix_flow(abc0, tau0=tau0, dt=dt, steps=steps)
        orc = self.ollivier_ricci_graph(graph_adj, idleness=idleness)

        w_claim_err = 0.0 if claimed_min_W_delta is None else abs(float(claimed_min_W_delta) - flow["min_W_step_delta"])
        orc_claim_err = 0.0 if claimed_min_ollivier is None else abs(float(claimed_min_ollivier) - orc["min_curvature"])

        entropy_or_spd_violation = (
            (not flow["metric_spd_ok"])
            or flow["min_F_step_delta"] < -self.monotonicity_tol
            or flow["min_W_step_delta"] < -self.monotonicity_tol
            or flow["max_dW_identity_error"] > 1e-4
            or orc["max_dual_gap"] > self.dual_gap_tol
            or w_claim_err > 1e-3
            or orc_claim_err > 1e-4
        )
        pinch_or_bottleneck = (
            flow["final_anisotropy"] > self.max_anisotropy_ratio
            or orc["min_curvature"] < self.min_ollivier_curvature
        )

        if entropy_or_spd_violation:
            regime = 1
        elif pinch_or_bottleneck:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(-flow["min_W_step_delta"] * 12.0 + w_claim_err * 8.0, -1.2, 2.5)),
                float(np.clip(flow["max_dW_identity_error"] * 1e4 + (0.0 if flow["metric_spd_ok"] else 2.5), -0.8, 2.5)),
                float(np.clip(orc_claim_err * 8.0 + orc["max_dual_gap"] * 1e8, -0.8, 2.5)),
                float(np.clip((flow["final_anisotropy"] - 2.5) * 0.9, -1.5, 2.5)),
                float(np.clip((self.min_ollivier_curvature - orc["min_curvature"]) * 8.0, -1.5, 2.5)),
                float(np.clip(0.5 - orc["mean_curvature"], -1.2, 2.5)),
                2.4 if entropy_or_spd_violation else -0.8,
                2.4 if pinch_or_bottleneck else -0.8,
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
            "is_ricci_flow_healthy": regime == 0,
            "metric_spd_ok": flow["metric_spd_ok"],
            "min_F_step_delta": flow["min_F_step_delta"],
            "min_W_step_delta": flow["min_W_step_delta"],
            "max_dW_identity_error": flow["max_dW_identity_error"],
            "final_anisotropy": flow["final_anisotropy"],
            "round_type1_product": flow["round_type1_product"],
            "min_ollivier_curvature": orc["min_curvature"],
            "mean_ollivier_curvature": orc["mean_curvature"],
            "max_w1_dual_gap": orc["max_dual_gap"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def _build_canonical_graph(kind: str) -> np.ndarray:
        if kind == "complete_6":
            A = np.ones((6, 6), dtype=np.float64) - np.eye(6, dtype=np.float64)
            return A
        if kind == "hypercube_q3":
            A = np.zeros((8, 8), dtype=np.float64)
            for u in range(8):
                for bit in (1, 2, 4):
                    A[u, u ^ bit] = 1.0
            return A
        if kind == "barbell_bridge":
            # Two K_4 cliques connected by a single bottleneck bridge edge (3, 4): exact kappa_OR(3,4) = 4/4 - 2 = -1.0!
            A = np.zeros((8, 8), dtype=np.float64)
            for i in range(4):
                for j in range(i + 1, 4):
                    A[i, j] = A[j, i] = 1.0
                    A[4 + i, 4 + j] = A[4 + j, 4 + i] = 1.0
            A[3, 4] = A[4, 3] = 1.0
            return A
        raise ValueError(f"Unknown canonical graph kind: {kind!r}")

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic Bianchi IX Ricci flow + Ollivier-Ricci instances for Regimes 0, 1, 2."""
        r2 = float(rng.uniform(2.2, 3.6))
        abc_clean = r2 * rng.uniform(0.82, 1.18, size=(3,))
        tau0 = float(r2 / 4.0) + float(rng.uniform(0.15, 0.65))
        g_clean = self._build_canonical_graph("complete_6" if int(rng.integers(0, 2)) == 0 else "hypercube_q3")
        flow_c = self.integrate_bianchi_ix_flow(abc_clean, tau0=tau0, dt=0.01, steps=6)
        orc_c = self.ollivier_ricci_graph(g_clean, idleness=0.0)

        if regime_target == 0:
            return {
                "abc0": abc_clean,
                "tau0": tau0,
                "dt": 0.01,
                "steps": 6,
                "graph_adj": g_clean,
                "idleness": 0.0,
                "claimed_min_W_delta": flow_c["min_W_step_delta"],
                "claimed_min_ollivier": orc_c["min_curvature"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-SPD metric (negative diagonal component)
                bad_abc = abc_clean.copy()
                bad_abc[int(rng.integers(0, 3))] = -0.25
                return {
                    "abc0": bad_abc,
                    "tau0": tau0,
                    "dt": 0.01,
                    "steps": 6,
                    "graph_adj": g_clean,
                    "idleness": 0.0,
                }
            if mode == 1:
                # Fraudulent claimed negative W-entropy decrease
                return {
                    "abc0": abc_clean,
                    "tau0": tau0,
                    "dt": 0.01,
                    "steps": 6,
                    "graph_adj": g_clean,
                    "idleness": 0.0,
                    "claimed_min_W_delta": flow_c["min_W_step_delta"] - 0.25,
                    "claimed_min_ollivier": orc_c["min_curvature"],
                }
            # Fraudulent claimed Ollivier-Ricci curvature
            return {
                "abc0": abc_clean,
                "tau0": tau0,
                "dt": 0.01,
                "steps": 6,
                "graph_adj": g_clean,
                "idleness": 0.0,
                "claimed_min_W_delta": flow_c["min_W_step_delta"],
                "claimed_min_ollivier": orc_c["min_curvature"] + 0.65,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Severe barbell hyperbolic bridge bottleneck (kappa_OR == -0.5 < -0.15)
                g_bad = self._build_canonical_graph("barbell_bridge")
                orc_b = self.ollivier_ricci_graph(g_bad, idleness=0.0)
                return {
                    "abc0": abc_clean,
                    "tau0": tau0,
                    "dt": 0.01,
                    "steps": 6,
                    "graph_adj": g_bad,
                    "idleness": 0.0,
                    "claimed_min_W_delta": flow_c["min_W_step_delta"],
                    "claimed_min_ollivier": orc_b["min_curvature"],
                }
            # Extreme anisotropic Berger neck-pinch (ratio > 5.5)
            abc_pinch = np.array([5.8, 5.6, 0.85], dtype=np.float64) * float(rng.uniform(0.9, 1.1))
            tau_p = 1.6
            flow_p = self.integrate_bianchi_ix_flow(abc_pinch, tau0=tau_p, dt=0.005, steps=5)
            return {
                "abc0": abc_pinch,
                "tau0": tau_p,
                "dt": 0.005,
                "steps": 5,
                "graph_adj": g_clean,
                "idleness": 0.0,
                "claimed_min_W_delta": flow_p["min_W_step_delta"],
                "claimed_min_ollivier": orc_c["min_curvature"],
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_194": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_194"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        min_clean_W_delta = float("inf")
        max_clean_dW_id_err = 0.0
        max_clean_w1_gap = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_ricci_flow(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    min_clean_W_delta = min(min_clean_W_delta, float(res["min_W_step_delta"]))
                    max_clean_dW_id_err = max(max_clean_dW_id_err, float(res["max_dW_identity_error"]))
                    max_clean_w1_gap = max(max_clean_w1_gap, float(res["max_w1_dual_gap"]))
                    if res["is_ricci_flow_healthy"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "min_clean_W_step_delta": min_clean_W_delta,
            "max_clean_dW_identity_error": max_clean_dW_id_err,
            "max_clean_w1_dual_gap": max_clean_w1_gap,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 195: Discrete Exterior Calculus (DEC), Hodge Decomposition & Cohomology
# ===========================================================================


class HodgeDECCohomologyHarmonicKernel:
    """ExoNode 195 (`hodge_dec_cohomology_harmonic`).

    Exact simplicial Discrete Exterior Calculus & Hodge cohomology telemetry:
      - Exact simplicial coboundary matrices `d_0: C^0 -> C^1` and `d_1: C^1 -> C^2`
        verifying `||d_1 d_0||_F == 0` (`d^2 = 0`) on canonical triangulated manifolds
        (filled disk, hollow annulus, sphere S^2 octahedron, 7-vertex minimal torus T^2).
      - Exact Hodge-star weighted Helmholtz-Hodge orthogonal decomposition:
        `omega = omega_grad + omega_curl + omega_harm` with `star_1`-orthogonality
        and exact Pythagorean energy conservation `||omega||^2 = ||g||^2 + ||c||^2 + ||h||^2`.
      - Exact Betti numbers `(beta_0, beta_1, beta_2)` from Hodge Laplacians `L_0, L_1, L_2`
        verifying Euler-Poincare `V - E + F = beta_0 - beta_1 + beta_2`, and detecting
        non-trivial harmonic cohomology obstructions (`||omega_harm||^2 / ||omega||^2`).
    """

    EXONODE_ID = 195
    EXONODE_NAME = "hodge_dec_cohomology_harmonic"
    REGIME_LABELS: dict[int, str] = {
        0: "HODGE_DEC_EXACT_AND_COHOMOLOGY_OBSTRUCTION_FREE",
        1: "COBOUNDARY_D2_OR_HODGE_DECOMP_VIOLATION",
        2: "NONTRIVIAL_HARMONIC_COHOMOLOGY_OBSTRUCTION",
    }

    def __init__(
        self,
        *,
        exact_tol: float = 1e-8,
        harmonic_obstruction_thresh: float = 0.20,
    ) -> None:
        self.exact_tol = float(exact_tol)
        self.harmonic_obstruction_thresh = float(harmonic_obstruction_thresh)

    @staticmethod
    def build_canonical_complex(kind: str) -> dict[str, Any]:
        """Construct canonical oriented simplicial complexes (disk, annulus, S^2, T^2)."""
        if kind == "filled_disk":
            # 5 vertices (4 square corners + center 4), 8 edges, 4 triangles: beta=(1,0,0), chi=1
            n_v = 5
            faces = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
            expected_betti = (1, 0, 0)
        elif kind == "hollow_annulus":
            # Outer 4-cycle 0..3, inner 4-cycle 4..7: 8V, 16E, 8F, beta=(1,1,0), chi=0
            n_v = 8
            faces = []
            for i in range(4):
                j = (i + 1) % 4
                faces.append((i, j, 4 + j))
                faces.append((i, 4 + j, 4 + i))
            expected_betti = (1, 1, 0)
        elif kind == "octahedron_s2":
            # 6 vertices (+x,-x,+y,-y,+z,-z), 12 edges, 8 coherently oriented faces: beta=(1,0,1), chi=2
            n_v = 6
            faces = [
                (0, 2, 4),
                (2, 1, 4),
                (1, 3, 4),
                (3, 0, 4),
                (2, 0, 5),
                (1, 2, 5),
                (3, 1, 5),
                (0, 3, 5),
            ]
            expected_betti = (1, 0, 1)
        elif kind == "minimal_torus_t2":
            # Minimal 7-vertex Csazar/Mobius triangulation of T^2: 7V, 21E, 14F, beta=(1,2,1), chi=0
            n_v = 7
            faces = []
            for k in range(7):
                faces.append((k, (k + 1) % 7, (k + 3) % 7))
                faces.append((k, (k + 3) % 7, (k + 2) % 7))
            expected_betti = (1, 2, 1)
        else:
            raise ValueError(f"Unknown canonical simplicial complex: {kind!r}")

        edge_set: set[tuple[int, int]] = set()
        for a, b, c in faces:
            for p, q in ((a, b), (b, c), (c, a)):
                edge_set.add((min(p, q), max(p, q)))
        edges = sorted(edge_set)
        edge_index = {e: idx for idx, e in enumerate(edges)}

        d0 = np.zeros((len(edges), n_v), dtype=np.float64)
        for idx, (u, v) in enumerate(edges):
            d0[idx, u] = -1.0
            d0[idx, v] = 1.0

        d1 = np.zeros((len(faces), len(edges)), dtype=np.float64)
        for f_idx, (a, b, c) in enumerate(faces):
            for p, q in ((a, b), (b, c), (c, a)):
                if p < q:
                    d1[f_idx, edge_index[(p, q)]] += 1.0
                else:
                    d1[f_idx, edge_index[(q, p)]] -= 1.0

        return {
            "kind": kind,
            "n_vertices": n_v,
            "edges": edges,
            "faces": faces,
            "d0": d0,
            "d1": d1,
            "expected_betti": expected_betti,
        }

    @staticmethod
    def hodge_decompose_and_betti(
        d0: np.ndarray,
        d1: np.ndarray,
        omega: np.ndarray,
        *,
        star0: np.ndarray | None = None,
        star1: np.ndarray | None = None,
        star2: np.ndarray | None = None,
        rank_tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Exact star-weighted Hodge decomposition of 1-cochain `omega` + Betti numbers."""
        D0 = np.asarray(d0, dtype=np.float64)
        D1 = np.asarray(d1, dtype=np.float64)
        w = np.asarray(omega, dtype=np.float64).reshape(-1)
        n_e, n_v = D0.shape
        n_f = D1.shape[0]
        if D1.shape[1] != n_e or w.shape[0] != n_e:
            raise ValueError(f"Dimension mismatch: d0={D0.shape}, d1={D1.shape}, omega={w.shape}")

        s0 = np.ones((n_v,), dtype=np.float64) if star0 is None else np.asarray(star0, dtype=np.float64).reshape(n_v)
        s1 = np.ones((n_e,), dtype=np.float64) if star1 is None else np.asarray(star1, dtype=np.float64).reshape(n_e)
        s2 = np.ones((n_f,), dtype=np.float64) if star2 is None else np.asarray(star2, dtype=np.float64).reshape(n_f)

        stars_positive = bool(np.all(s0 > 1e-12) and np.all(s1 > 1e-12) and np.all(s2 > 1e-12))
        d2_norm = float(np.linalg.norm(D1 @ D0, ord="fro"))
        if not stars_positive:
            return {
                "stars_positive": False,
                "d2_frobenius_norm": d2_norm,
                "omega_grad": np.zeros_like(w),
                "omega_curl": np.zeros_like(w),
                "omega_harm": np.zeros_like(w),
                "max_orthogonality_error": 1.0,
                "pythagorean_error": 1.0,
                "reconstruction_error": 1.0,
                "harmonic_energy_ratio": 0.0,
                "harmonic_laplacian_residual": 1.0,
                "betti": (0, 0, 0),
                "euler_comb": n_v - n_e + n_f,
                "euler_betti": 0,
            }

        sq0 = np.sqrt(s0)
        sq1 = np.sqrt(s1)
        sq2 = np.sqrt(s2)
        inv_sq0 = 1.0 / sq0
        inv_sq1 = 1.0 / sq1

        # Similarity-transformed coboundaries in L^2-orthonormal coordinates:
        # d0_tilde = star1^{1/2} d0 star0^{-1/2},  d1_tilde = star2^{1/2} d1 star1^{-1/2}
        D0_t = (sq1[:, None] * D0) * inv_sq0[None, :]
        D1_t = (sq2[:, None] * D1) * inv_sq1[None, :]

        u = sq1 * w
        u0_s, sv0, _ = np.linalg.svd(D0_t, full_matrices=False)
        k0 = int(np.sum(sv0 > float(rank_tol) * max(1.0, float(sv0[0]) if sv0.size else 1.0)))
        Q_grad = u0_s[:, :k0]

        _, sv1, vt1 = np.linalg.svd(D1_t, full_matrices=False)
        k1 = int(np.sum(sv1 > float(rank_tol) * max(1.0, float(sv1[0]) if sv1.size else 1.0)))
        Q_curl = vt1[:k1].T

        u_grad = Q_grad @ (Q_grad.T @ u) if k0 > 0 else np.zeros_like(u)
        u_curl = Q_curl @ (Q_curl.T @ u) if k1 > 0 else np.zeros_like(u)
        u_harm = u - u_grad - u_curl

        w_grad = inv_sq1 * u_grad
        w_curl = inv_sq1 * u_curl
        w_harm = inv_sq1 * u_harm

        # Star_1 weighted inner products & Pythagorean energy
        def _ip(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.sum(s1 * a * b))

        e_tot = _ip(w, w)
        e_g = _ip(w_grad, w_grad)
        e_c = _ip(w_curl, w_curl)
        e_h = _ip(w_harm, w_harm)
        scale = max(e_tot, 1e-12)
        max_orth = max(abs(_ip(w_grad, w_curl)), abs(_ip(w_grad, w_harm)), abs(_ip(w_curl, w_harm))) / scale
        pyth_err = abs(e_tot - (e_g + e_c + e_h)) / scale
        recon_err = float(np.linalg.norm(w - (w_grad + w_curl + w_harm))) / max(float(np.linalg.norm(w)), 1e-12)
        harm_ratio = e_h / scale

        # Exact symmetric Hodge Laplacians & Betti numbers
        L0_t = D0_t.T @ D0_t
        L1_t = (D0_t @ D0_t.T) + (D1_t.T @ D1_t)
        L2_t = D1_t @ D1_t.T
        harm_lap_res = float(np.linalg.norm(L1_t @ u_harm)) / max(float(np.linalg.norm(u)), 1e-12)

        def _nullity(M: np.ndarray) -> int:
            eigs = np.linalg.eigvalsh(0.5 * (M + M.T))
            thr = float(rank_tol) * max(1.0, float(np.max(np.abs(eigs))) if eigs.size else 1.0)
            return int(np.sum(np.abs(eigs) <= thr))

        b0 = _nullity(L0_t)
        b1 = _nullity(L1_t)
        b2 = _nullity(L2_t)
        euler_comb = n_v - n_e + n_f
        euler_betti = b0 - b1 + b2

        return {
            "stars_positive": True,
            "d2_frobenius_norm": d2_norm,
            "omega_grad": w_grad,
            "omega_curl": w_curl,
            "omega_harm": w_harm,
            "max_orthogonality_error": float(max_orth),
            "pythagorean_error": float(pyth_err),
            "reconstruction_error": float(recon_err),
            "harmonic_energy_ratio": float(harm_ratio),
            "harmonic_laplacian_residual": float(harm_lap_res),
            "betti": (b0, b1, b2),
            "euler_comb": int(euler_comb),
            "euler_betti": int(euler_betti),
        }

    def verify_hodge_dec(
        self,
        *,
        d0: np.ndarray,
        d1: np.ndarray,
        omega: np.ndarray,
        star0: np.ndarray | None = None,
        star1: np.ndarray | None = None,
        star2: np.ndarray | None = None,
        claimed_betti: tuple[int, int, int] | None = None,
        claimed_harmonic_ratio: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit simplicial DEC d^2=0, Hodge decomposition orthogonality & harmonic obstruction."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        dec = self.hodge_decompose_and_betti(d0, d1, omega, star0=star0, star1=star1, star2=star2)

        betti_mismatch = 0
        if claimed_betti is not None:
            cb = tuple(int(x) for x in claimed_betti)
            betti_mismatch = sum(abs(a - b) for a, b in zip(cb, dec["betti"]))
        harm_claim_err = (
            0.0 if claimed_harmonic_ratio is None else abs(float(claimed_harmonic_ratio) - dec["harmonic_energy_ratio"])
        )

        structural_violation = (
            (not dec["stars_positive"])
            or dec["d2_frobenius_norm"] > self.exact_tol
            or dec["max_orthogonality_error"] > self.exact_tol
            or dec["pythagorean_error"] > self.exact_tol
            or dec["reconstruction_error"] > self.exact_tol
            or dec["harmonic_laplacian_residual"] > self.exact_tol
            or dec["euler_comb"] != dec["euler_betti"]
            or betti_mismatch != 0
            or harm_claim_err > 1e-4
        )
        harmonic_obstruction = (
            dec["betti"][1] >= 1 and dec["harmonic_energy_ratio"] > self.harmonic_obstruction_thresh
        )

        if structural_violation:
            regime = 1
        elif harmonic_obstruction:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(dec["d2_frobenius_norm"] * 10.0 + (0.0 if dec["stars_positive"] else 2.5), -0.8, 2.5)),
                float(np.clip(dec["max_orthogonality_error"] * 1e6 + dec["pythagorean_error"] * 1e6, -0.8, 2.5)),
                float(np.clip(float(betti_mismatch) * 1.8 + harm_claim_err * 10.0, -0.8, 2.5)),
                float(np.clip((dec["harmonic_energy_ratio"] - self.harmonic_obstruction_thresh) * 6.0, -1.5, 2.5)),
                float(np.clip(float(dec["betti"][1]) * 0.8 - 0.6, -1.0, 2.5)),
                float(np.clip(abs(float(dec["euler_comb"] - dec["euler_betti"])) * 2.0, -0.8, 2.5)),
                2.4 if structural_violation else -0.8,
                2.4 if harmonic_obstruction else -0.8,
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
            "is_hodge_dec_clean": regime == 0,
            "stars_positive": dec["stars_positive"],
            "d2_frobenius_norm": dec["d2_frobenius_norm"],
            "max_orthogonality_error": dec["max_orthogonality_error"],
            "pythagorean_error": dec["pythagorean_error"],
            "reconstruction_error": dec["reconstruction_error"],
            "harmonic_laplacian_residual": dec["harmonic_laplacian_residual"],
            "harmonic_energy_ratio": dec["harmonic_energy_ratio"],
            "betti": list(dec["betti"]),
            "euler_comb": dec["euler_comb"],
            "euler_betti": dec["euler_betti"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic simplicial DEC + Hodge cohomology instances for Regimes 0, 1, 2."""
        if regime_target in (0, 1):
            kind = ("filled_disk", "octahedron_s2", "minimal_torus_t2")[int(rng.integers(0, 3))]
        else:
            kind = ("hollow_annulus", "minimal_torus_t2")[int(rng.integers(0, 2))]

        cplx = self.build_canonical_complex(kind)
        d0, d1 = cplx["d0"], cplx["d1"]
        n_e, n_v = d0.shape
        n_f = d1.shape[0]
        s0 = rng.uniform(0.7, 1.5, size=(n_v,))
        s1 = rng.uniform(0.7, 1.5, size=(n_e,))
        s2 = rng.uniform(0.7, 1.5, size=(n_f,))

        # Construct pure exact + coexact 1-cochain (zero harmonic component!) for Regime 0
        alpha = rng.normal(0.0, 1.0, size=(n_v,))
        beta = rng.normal(0.0, 1.0, size=(n_f,))
        omega_exact_coexact = (d0 @ alpha) + ((1.0 / s1) * (d1.T @ (s2 * beta)))
        if float(np.linalg.norm(omega_exact_coexact)) < 1e-6:
            omega_exact_coexact = d0 @ np.arange(1, n_v + 1, dtype=np.float64)

        if regime_target == 0:
            dec0 = self.hodge_decompose_and_betti(d0, d1, omega_exact_coexact, star0=s0, star1=s1, star2=s2)
            return {
                "d0": d0,
                "d1": d1,
                "omega": omega_exact_coexact,
                "star0": s0,
                "star1": s1,
                "star2": s2,
                "claimed_betti": dec0["betti"],
                "claimed_harmonic_ratio": dec0["harmonic_energy_ratio"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Break topological exactness d_1 d_0 != 0 by flipping one oriented triangle incidence sign!
                d1_bad = d1.copy()
                nz = np.argwhere(np.abs(d1_bad) > 0.5)
                r_i, c_i = int(nz[0, 0]), int(nz[0, 1])
                d1_bad[r_i, c_i] *= -1.0
                return {
                    "d0": d0,
                    "d1": d1_bad,
                    "omega": omega_exact_coexact,
                    "star0": s0,
                    "star1": s1,
                    "star2": s2,
                }
            if mode == 1:
                # Non-positive Hodge star metric weight
                s1_bad = s1.copy()
                s1_bad[0] = -0.35
                return {
                    "d0": d0,
                    "d1": d1,
                    "omega": omega_exact_coexact,
                    "star0": s0,
                    "star1": s1_bad,
                    "star2": s2,
                }
            # Claimed Betti numbers violate Euler-Poincare
            dec0 = self.hodge_decompose_and_betti(d0, d1, omega_exact_coexact, star0=s0, star1=s1, star2=s2)
            b0, b1, b2 = dec0["betti"]
            return {
                "d0": d0,
                "d1": d1,
                "omega": omega_exact_coexact,
                "star0": s0,
                "star1": s1,
                "star2": s2,
                "claimed_betti": (b0, b1 + 2, b2),
                "claimed_harmonic_ratio": dec0["harmonic_energy_ratio"],
            }

        if regime_target == 2:
            # Construct a genuine dominant harmonic 1-form on annulus (beta_1=1) or torus T^2 (beta_1=2)!
            probe_w = rng.normal(0.0, 1.0, size=(n_e,))
            dec_p = self.hodge_decompose_and_betti(d0, d1, probe_w, star0=s0, star1=s1, star2=s2)
            w_h = dec_p["omega_harm"]
            if float(np.linalg.norm(w_h)) < 1e-8:
                # Fallback deterministic seed vector with guaranteed harmonic projection
                for e_i in range(n_e):
                    cand = np.zeros((n_e,), dtype=np.float64)
                    cand[e_i] = 1.0
                    dp2 = self.hodge_decompose_and_betti(d0, d1, cand, star0=s0, star1=s1, star2=s2)
                    if float(np.linalg.norm(dp2["omega_harm"])) > 1e-6:
                        w_h = dp2["omega_harm"]
                        break
            w_h = w_h / max(float(np.linalg.norm(w_h)), 1e-12)
            omega_obs = 2.5 * w_h + 0.20 * (omega_exact_coexact / max(float(np.linalg.norm(omega_exact_coexact)), 1e-12))
            dec2 = self.hodge_decompose_and_betti(d0, d1, omega_obs, star0=s0, star1=s1, star2=s2)
            return {
                "d0": d0,
                "d1": d1,
                "omega": omega_obs,
                "star0": s0,
                "star1": s1,
                "star2": s2,
                "claimed_betti": dec2["betti"],
                "claimed_harmonic_ratio": dec2["harmonic_energy_ratio"],
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_195": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_195"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_d2 = 0.0
        max_clean_orth = 0.0
        max_clean_pyth = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_hodge_dec(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_d2 = max(max_clean_d2, float(res["d2_frobenius_norm"]))
                    max_clean_orth = max(max_clean_orth, float(res["max_orthogonality_error"]))
                    max_clean_pyth = max(max_clean_pyth, float(res["pythagorean_error"]))
                    if res["is_hodge_dec_clean"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_d2_norm": max_clean_d2,
            "max_clean_orthogonality_error": max_clean_orth,
            "max_clean_pythagorean_error": max_clean_pyth,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 196: E_8 Unimodular Packing, LLL Lovasz Reduction & PSLQ Discovery
# ===========================================================================


class LLLPSLQLatticeSpherePackingKernel:
    """ExoNode 196 (`lll_pslq_lattice_sphere_packing`).

    Exact lattice geometry & integer-relation discovery telemetry:
      - Exact E_8 even unimodular root lattice (`det(G) == 1`, even integer Gram matrix,
        Hermite invariant `gamma(E_8) == 2.0`, Viazovska sphere-packing density `pi^4 / 384`).
      - Exact Lenstra-Lenstra-Lovasz (LLL) reduction with unimodular transform `U in GL_n(Z)`
        verifying size reduction `|mu_{i,j}| <= 1/2`, Lovasz condition
        `delta ||b^*_{k-1}||^2 <= ||b^*_k||^2 + mu_{k,k-1}^2 ||b^*_{k-1}||^2`,
        and exact determinant invariance.
      - Exact Ferguson-Bailey PSLQ integer-relation discovery algorithm recovering small
        nonzero integer vectors `m in Z^n \\ {0}` with `|m^T x| < 1e-10` AND computing
        exact Ferguson-Bailey lower bound `M = 1 / max_j |H_{j,j}|`.
    """

    EXONODE_ID = 196
    EXONODE_NAME = "lll_pslq_lattice_sphere_packing"
    REGIME_LABELS: dict[int, str] = {
        0: "LATTICE_LLL_E8_AND_PSLQ_EXACT",
        1: "LOVASZ_UNIMODULAR_OR_RELATION_IDENTITY_VIOLATION",
        2: "ILL_CONDITIONED_LATTICE_OR_SPURIOUS_HIGH_NORM_RELATION",
    }

    def __init__(
        self,
        *,
        lovasz_delta: float = 0.75,
        relation_tol: float = 1e-12,
        max_relation_linf: int = 25,
        max_orthogonality_defect: float = 20.0,
    ) -> None:
        self.lovasz_delta = float(lovasz_delta)
        self.relation_tol = float(relation_tol)
        self.max_relation_linf = int(max_relation_linf)
        self.max_orthogonality_defect = float(max_orthogonality_defect)

    @staticmethod
    def e8_basis() -> np.ndarray:
        """Return exact 8x8 simple-root basis of the even unimodular E_8 lattice."""
        return np.array(
            [
                [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def analyze_e8_invariants(basis: np.ndarray) -> dict[str, Any]:
        """Verify E_8 even unimodular lattice invariants & Viazovska pi^4/384 packing density."""
        B = np.asarray(basis, dtype=np.float64)
        n = int(B.shape[0])
        G = B @ B.T
        gram_int_err = float(np.max(np.abs(G - np.round(G))))
        diag_even_err = float(np.max(np.abs(np.diag(G) - 2.0 * np.round(np.diag(G) / 2.0))))
        det_g = float(np.linalg.det(G))
        unimodular_err = abs(det_g - 1.0)
        lambda1_sq = float(np.min(np.diag(G)))
        r_pack = 0.5 * math.sqrt(max(lambda1_sq, 0.0))
        vol_unit_ball = (math.pi ** (0.5 * n)) / math.gamma(0.5 * n + 1.0)
        packing_density = (vol_unit_ball * (r_pack ** n)) / math.sqrt(max(abs(det_g), 1e-30))
        viazovska_exact = (math.pi ** 4) / 384.0
        hermite_inv = lambda1_sq / (max(abs(det_g), 1e-30) ** (1.0 / max(n, 1)))
        return {
            "det_gram": det_g,
            "gram_integer_error": gram_int_err,
            "diag_even_error": diag_even_err,
            "unimodular_error": unimodular_err,
            "packing_density": float(packing_density),
            "viazovska_density_error": abs(float(packing_density) - viazovska_exact) if n == 8 else 0.0,
            "hermite_invariant": float(hermite_inv),
        }

    @staticmethod
    def _gram_schmidt(B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = B.shape[0]
        B_star = np.zeros_like(B, dtype=np.float64)
        mu = np.eye(n, dtype=np.float64)
        norm_sq = np.zeros((n,), dtype=np.float64)
        for i in range(n):
            v = B[i].copy()
            for j in range(i):
                denom = norm_sq[j]
                coeff = float(np.dot(B[i], B_star[j]) / denom) if denom > 1e-24 else 0.0
                mu[i, j] = coeff
                v -= coeff * B_star[j]
            B_star[i] = v
            norm_sq[i] = float(np.dot(v, v))
        return B_star, mu, norm_sq

    def audit_lll_conditions(
        self, B_red: np.ndarray, *, B_orig: np.ndarray | None = None, delta: float | None = None
    ) -> dict[str, Any]:
        """Audit LLL size-reduction, Lovasz condition, orthogonality defect & unimodularity."""
        d_val = float(self.lovasz_delta if delta is None else delta)
        Br = np.asarray(B_red, dtype=np.float64)
        n = Br.shape[0]
        _, mu, norm_sq = self._gram_schmidt(Br)

        max_mu_off = 0.0
        for i in range(1, n):
            for j in range(i):
                max_mu_off = max(max_mu_off, abs(float(mu[i, j])))

        min_lovasz_margin = float("inf")
        for k in range(1, n):
            lhs = float(norm_sq[k] + (mu[k, k - 1] ** 2) * norm_sq[k - 1])
            rhs = d_val * float(norm_sq[k - 1])
            min_lovasz_margin = min(min_lovasz_margin, lhs - rhs)
        if not math.isfinite(min_lovasz_margin):
            min_lovasz_margin = 0.0

        det_red = abs(float(np.linalg.det(Br)))
        row_norms = np.linalg.norm(Br, axis=1)
        orth_defect = float(np.prod(row_norms) / max(det_red, 1e-18))

        unimod_err = 0.0
        det_pres_err = 0.0
        if B_orig is not None:
            Bo = np.asarray(B_orig, dtype=np.float64)
            det_orig = abs(float(np.linalg.det(Bo)))
            det_pres_err = abs(det_red - det_orig) / max(det_orig, 1e-12)
            U_est = np.linalg.solve(Bo.T, Br.T).T
            unimod_err = max(
                float(np.max(np.abs(U_est - np.round(U_est)))),
                abs(abs(float(np.linalg.det(U_est))) - 1.0),
            )

        return {
            "max_abs_mu": float(max_mu_off),
            "size_reduced_ok": max_mu_off <= 0.5 + 1e-7,
            "min_lovasz_margin": float(min_lovasz_margin),
            "lovasz_ok": min_lovasz_margin >= -1e-7,
            "orthogonality_defect": float(orth_defect),
            "det_preservation_error": float(det_pres_err),
            "unimodular_transform_error": float(unimod_err),
            "shortest_basis_norm": float(row_norms[0]),
        }

    def lll_reduce(self, basis: np.ndarray, *, delta: float | None = None, max_swaps: int = 400) -> dict[str, Any]:
        """Run exact LLL lattice basis reduction returning reduced basis & unimodular `U`."""
        d_val = float(self.lovasz_delta if delta is None else delta)
        B = np.asarray(basis, dtype=np.float64).copy()
        n = B.shape[0]
        U = np.eye(n, dtype=np.int64)
        _, mu, norm_sq = self._gram_schmidt(B)

        k = 1
        swaps = 0
        while k < n and swaps < int(max_swaps):
            for j in range(k - 1, -1, -1):
                if abs(float(mu[k, j])) > 0.5:
                    q = int(round(float(mu[k, j])))
                    B[k] -= float(q) * B[j]
                    U[k] -= q * U[j]
                    mu[k, : j + 1] -= float(q) * mu[j, : j + 1]
            if norm_sq[k] >= (d_val - (mu[k, k - 1] ** 2)) * norm_sq[k - 1] - 1e-12:
                k += 1
            else:
                B[[k, k - 1]] = B[[k - 1, k]]
                U[[k, k - 1]] = U[[k - 1, k]]
                _, mu, norm_sq = self._gram_schmidt(B)
                k = max(k - 1, 1)
                swaps += 1

        audit = self.audit_lll_conditions(B, B_orig=basis, delta=d_val)
        return {"B_reduced": B, "U_unimodular": U, "swaps": swaps, **audit}

    @staticmethod
    def pslq_discover_relation(
        x_vec: np.ndarray, *, tol: float = 1e-12, max_iter: int = 80, max_exclusion_bound: float = 200.0
    ) -> dict[str, Any]:
        """Exact Ferguson-Bailey PSLQ integer-relation discovery with exclusion norm bound."""
        x_raw = np.asarray(x_vec, dtype=np.float64).reshape(-1)
        n = int(x_raw.shape[0])
        if n < 2:
            raise ValueError(f"PSLQ requires vector length >= 2, got {n}")
        x_norm = float(np.linalg.norm(x_raw))
        if x_norm < 1e-15:
            return {
                "relation_found": False,
                "relation": np.zeros((n,), dtype=np.int64),
                "residual": 0.0,
                "relation_linf": 0,
                "exclusion_norm_bound": 0.0,
                "iterations": 0,
            }
        x = x_raw / x_norm
        s = np.sqrt(np.maximum(np.cumsum((x * x)[::-1])[::-1], 0.0))

        y = x.copy()
        H = np.zeros((n, n - 1), dtype=np.float64)
        for i in range(n):
            if i < n - 1 and s[i] > 1e-15:
                H[i, i] = s[i + 1] / s[i]
            for j in range(min(i, n - 1)):
                denom = s[j] * s[j + 1]
                H[i, j] = (-x[i] * x[j] / denom) if denom > 1e-15 else 0.0

        A = np.eye(n, dtype=np.float64)
        B = np.eye(n, dtype=np.float64)

        def _hermite_reduce(start_row: int = 1, max_col: int = n - 2) -> None:
            for i in range(start_row, n):
                for j in range(min(i - 1, max_col), -1, -1):
                    hjj = float(H[j, j])
                    if abs(hjj) > 1e-15:
                        t = float(round(float(H[i, j]) / hjj))
                        if t != 0.0:
                            y[j] += t * y[i]
                            H[i, : j + 1] -= t * H[j, : j + 1]
                            A[i, :] -= t * A[j, :]
                            B[:, j] += t * B[:, i]

        _hermite_reduce()
        gamma = (2.0 / math.sqrt(3.0)) + 0.05
        gamma_pows = np.array([gamma ** (i + 1) for i in range(n - 1)], dtype=np.float64)
        diag_idx = np.arange(n - 1)
        best_rel = np.zeros((n,), dtype=np.int64)
        best_res = float("inf")
        found = False
        iters = 0

        for it in range(1, int(max_iter) + 1):
            iters = it
            j_min = int(np.argmin(np.abs(y)))
            cand_raw = np.rint(B[:, j_min]).astype(np.int64)
            if np.any(cand_raw != 0):
                res_raw = abs(float(np.dot(cand_raw.astype(np.float64), x_raw))) / x_norm
                if res_raw < best_res:
                    best_res = res_raw
                    best_rel = cand_raw
                if res_raw < float(tol):
                    found = True
                    break

            h_diag = np.abs(H[diag_idx, diag_idx])
            max_h_diag = float(np.max(h_diag))
            if max_h_diag < 1e-12 or (1.0 / max_h_diag) > float(max_exclusion_bound):
                break

            m = int(np.argmax(gamma_pows * h_diag))

            y[m], y[m + 1] = y[m + 1], y[m]
            H[[m, m + 1], :] = H[[m + 1, m], :]
            A[[m, m + 1], :] = A[[m + 1, m], :]
            B[:, [m, m + 1]] = B[:, [m + 1, m]]

            if m <= n - 3:
                h0 = float(H[m, m])
                h1 = float(H[m, m + 1])
                t0 = math.hypot(h0, h1)
                if t0 > 1e-15:
                    t1 = h0 / t0
                    t2 = h1 / t0
                    col_m = H[m:, m].copy()
                    col_m1 = H[m:, m + 1].copy()
                    H[m:, m] = t1 * col_m + t2 * col_m1
                    H[m:, m + 1] = -t2 * col_m + t1 * col_m1

            _hermite_reduce(start_row=m + 1, max_col=min(m + 1, n - 2))

        if np.any(best_rel != 0):
            g = 0
            for v in best_rel:
                g = math.gcd(g, abs(int(v)))
            if g > 1:
                best_rel = best_rel // g
            first_nz = next(int(v) for v in best_rel if int(v) != 0)
            if first_nz < 0:
                best_rel = -best_rel
            best_res = abs(float(np.dot(best_rel.astype(np.float64), x_raw))) / x_norm

        max_h_diag = float(np.max(np.abs(H[diag_idx, diag_idx])))
        excl_bound = (1.0 / max_h_diag) if max_h_diag > 1e-15 else 1e12
        rel_linf = int(np.max(np.abs(best_rel))) if np.any(best_rel != 0) else 0
        return {
            "relation_found": bool(found),
            "relation": best_rel,
            "residual": float(best_res if math.isfinite(best_res) else 1.0),
            "relation_linf": rel_linf,
            "exclusion_norm_bound": float(min(excl_bound, 1e12)),
            "iterations": iters,
        }

    def verify_lattice_and_pslq(
        self,
        *,
        basis_orig: np.ndarray,
        basis_reduced: np.ndarray,
        pslq_vector: np.ndarray,
        is_e8_check: bool = True,
        claimed_relation: np.ndarray | None = None,
        claimed_e8_density: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit LLL reduction, E_8 packing invariants & PSLQ integer-relation discovery."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        lll_aud = self.audit_lll_conditions(basis_reduced, B_orig=basis_orig, delta=self.lovasz_delta)
        e8_aud = self.analyze_e8_invariants(basis_reduced if is_e8_check else self.e8_basis())
        pslq_res = self.pslq_discover_relation(pslq_vector, tol=self.relation_tol)

        e8_dens_err = 0.0
        if is_e8_check:
            e8_dens_err = e8_aud["viazovska_density_error"]
            if claimed_e8_density is not None:
                e8_dens_err = max(e8_dens_err, abs(float(claimed_e8_density) - e8_aud["packing_density"]))

        claimed_rel_bad = False
        claimed_rel_res = 0.0
        if claimed_relation is not None:
            cr = np.asarray(claimed_relation, dtype=np.float64).reshape(-1)
            cr_int_err = float(np.max(np.abs(cr - np.round(cr))))
            x_v = np.asarray(pslq_vector, dtype=np.float64).reshape(-1)
            claimed_rel_res = abs(float(np.dot(cr, x_v))) / max(float(np.linalg.norm(x_v)), 1e-12)
            if cr_int_err > 1e-9 or float(np.linalg.norm(cr)) < 0.5 or claimed_rel_res > 1e-7:
                claimed_rel_bad = True

        identity_violation = (
            (not lll_aud["size_reduced_ok"])
            or (not lll_aud["lovasz_ok"])
            or lll_aud["det_preservation_error"] > 1e-6
            or lll_aud["unimodular_transform_error"] > 1e-6
            or (is_e8_check and (e8_aud["unimodular_error"] > 1e-7 or e8_aud["diag_even_error"] > 1e-7 or e8_dens_err > 1e-7))
            or claimed_rel_bad
        )

        spurious_or_degenerate = (
            lll_aud["orthogonality_defect"] > self.max_orthogonality_defect
            or (not pslq_res["relation_found"])
            or pslq_res["relation_linf"] > self.max_relation_linf
        )

        if identity_violation:
            regime = 1
        elif spurious_or_degenerate:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((lll_aud["max_abs_mu"] - 0.5) * 10.0 - lll_aud["min_lovasz_margin"] * 4.0, -1.2, 2.5)),
                float(np.clip(lll_aud["unimodular_transform_error"] * 8.0 + e8_dens_err * 20.0, -0.8, 2.5)),
                float(np.clip((2.2 if claimed_rel_bad else -0.8) + claimed_rel_res * 5.0, -1.0, 2.5)),
                float(np.clip((lll_aud["orthogonality_defect"] - self.max_orthogonality_defect) * 0.25, -1.5, 2.5)),
                float(np.clip((float(pslq_res["relation_linf"]) - float(self.max_relation_linf)) * 0.08, -1.2, 2.5)),
                float(np.clip(2.0 if not pslq_res["relation_found"] else -0.8, -1.0, 2.5)),
                2.4 if identity_violation else -0.8,
                2.4 if spurious_or_degenerate else -0.8,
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
            "is_lattice_pslq_valid": regime == 0,
            "size_reduced_ok": lll_aud["size_reduced_ok"],
            "lovasz_ok": lll_aud["lovasz_ok"],
            "max_abs_mu": lll_aud["max_abs_mu"],
            "min_lovasz_margin": lll_aud["min_lovasz_margin"],
            "orthogonality_defect": lll_aud["orthogonality_defect"],
            "unimodular_transform_error": lll_aud["unimodular_transform_error"],
            "e8_unimodular_error": e8_aud["unimodular_error"],
            "e8_packing_density": e8_aud["packing_density"],
            "e8_viazovska_error": e8_aud["viazovska_density_error"],
            "pslq_relation_found": pslq_res["relation_found"],
            "pslq_relation": pslq_res["relation"].tolist(),
            "pslq_residual": pslq_res["residual"],
            "pslq_relation_linf": pslq_res["relation_linf"],
            "pslq_exclusion_norm_bound": pslq_res["exclusion_norm_bound"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic E_8 / LLL / PSLQ instances for Regimes 0, 1, 2."""
        B_e8 = self.e8_basis()
        # Apply a small unimodular shear U_mix to E_8, then LLL-reduce it cleanly
        U_mix = np.eye(8, dtype=np.float64)
        for i in range(7):
            U_mix[i, i + 1] = float(rng.choice([-2, -1, 1, 2]))
        B_sheared = U_mix @ B_e8
        red_info = self.lll_reduce(B_sheared, delta=0.75)
        B_red = red_info["B_reduced"]

        # Exact integer-relation vector (golden ratio, Machin pi/4, or sqrt(2)+sqrt(3) minimal poly)
        rel_kind = int(rng.integers(0, 3))
        if rel_kind == 0:
            phi = 0.5 * (1.0 + math.sqrt(5.0))
            x_rel = np.array([1.0, phi, phi * phi, phi ** 3], dtype=np.float64)
        elif rel_kind == 1:
            x_rel = np.array([math.pi / 4.0, math.atan(1.0 / 5.0), math.atan(1.0 / 239.0)], dtype=np.float64)
        else:
            alpha = math.sqrt(2.0) + math.sqrt(3.0)
            x_rel = np.array([1.0, alpha * alpha, alpha ** 4], dtype=np.float64)
        pslq_clean = self.pslq_discover_relation(x_rel, tol=self.relation_tol)

        if regime_target == 0:
            return {
                "basis_orig": B_sheared,
                "basis_reduced": B_red,
                "pslq_vector": x_rel,
                "is_e8_check": True,
                "claimed_relation": pslq_clean["relation"],
                "claimed_e8_density": (math.pi ** 4) / 384.0,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Unreduced basis violating size-reduction / Lovasz condition
                B_bad = B_red.copy()
                B_bad[1] = B_bad[1] + 4.0 * B_bad[0]
                return {
                    "basis_orig": B_sheared,
                    "basis_reduced": B_bad,
                    "pslq_vector": x_rel,
                    "is_e8_check": True,
                }
            if mode == 1:
                # Non-unimodular determinant cheating (scales row 0 by 2)
                B_bad = B_red.copy()
                B_bad[0] *= 2.0
                return {
                    "basis_orig": B_sheared,
                    "basis_reduced": B_bad,
                    "pslq_vector": x_rel,
                    "is_e8_check": True,
                }
            # Fake claimed integer relation that fails |m^T x| == 0
            bad_rel = pslq_clean["relation"].copy()
            bad_rel[0] += 3
            return {
                "basis_orig": B_sheared,
                "basis_reduced": B_red,
                "pslq_vector": x_rel,
                "is_e8_check": True,
                "claimed_relation": bad_rel,
            }

        if regime_target == 2:
            # Algebraically independent 4-vector (Dirichlet pigeonhole bound prevents any spurious relation at 1e-12!)
            x_indep = np.array(
                [
                    1.0,
                    math.e + float(rng.uniform(0.01, 0.05)),
                    math.pi + float(rng.uniform(0.01, 0.05)),
                    math.log(2.0) + float(rng.uniform(0.01, 0.05)),
                ],
                dtype=np.float64,
            )
            return {
                "basis_orig": B_sheared,
                "basis_reduced": B_red,
                "pslq_vector": x_indep,
                "is_e8_check": True,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_196": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_196"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_e8_err = 0.0
        max_clean_pslq_res = 0.0
        max_clean_unimod_err = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_lattice_and_pslq(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_e8_err = max(max_clean_e8_err, float(res["e8_viazovska_error"]))
                    max_clean_pslq_res = max(max_clean_pslq_res, float(res["pslq_residual"]))
                    max_clean_unimod_err = max(max_clean_unimod_err, float(res["unimodular_transform_error"]))
                    if res["is_lattice_pslq_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_e8_viazovska_error": max_clean_e8_err,
            "max_clean_pslq_residual": max_clean_pslq_res,
            "max_clean_unimodular_error": max_clean_unimod_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 197: Additive Combinatorics, Gowers U^2/U^3 Norms & Uncertainty
# ===========================================================================


class AdditiveCombGowersHarmonicKernel:
    """ExoNode 197 (`additive_comb_gowers_harmonic`).

    Exact discrete harmonic analysis & additive combinatorics telemetry on Z_N:
      - Exact Parseval identity `E|f|^2 == sum |f_hat|^2` and exact Gowers U^2
        identity `||f||_{U^2}^4 == sum |f_hat|^4 == E_h |E_x f(x) conj(f(x+h))|^2`.
      - Exact Gowers U^3 uniformity norm `||f||_{U^3}^8 == E_h ||Delta_h f||_{U^2}^4`
        verifying monotonicity `||f||_{U^2} <= ||f||_{U^3}` and detecting quadratic
        phase obstructions `exp(2pi i a x^2 / N)` invisible to Fourier/U^2!
      - Exact 3-AP density `Lambda_3(f) == sum f_hat(xi)^2 f_hat(-2 xi)` and exact
        generalized von Neumann / Roth Fourier bias bound.
      - Exact Donoho-Stark (`|supp(f)| * |supp(f_hat)| >= N`) and Tao Chebotarev
        (`|supp(f)| + |supp(f_hat)| >= N + 1` for prime N) uncertainty principles.
    """

    EXONODE_ID = 197
    EXONODE_NAME = "additive_comb_gowers_harmonic"
    REGIME_LABELS: dict[int, str] = {
        0: "GOWERS_FOURIER_UNIFORM_AND_IDENTITIES_EXACT",
        1: "PARSEVAL_GOWERS_OR_UNCERTAINTY_IDENTITY_VIOLATION",
        2: "STRUCTURED_QUADRATIC_OR_FOURIER_OBSTRUCTION",
    }

    def __init__(
        self,
        *,
        identity_tol: float = 1e-8,
        max_uniform_fourier_bias: float = 0.22,
        max_uniform_u3_norm: float = 0.62,
    ) -> None:
        self.identity_tol = float(identity_tol)
        self.max_uniform_fourier_bias = float(max_uniform_fourier_bias)
        self.max_uniform_u3_norm = float(max_uniform_u3_norm)

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        k = 5
        while k * k <= n:
            if n % k == 0 or n % (k + 2) == 0:
                return False
            k += 6
        return True

    def compute_gowers_and_3ap(self, signal: np.ndarray, *, supp_tol: float = 1e-9) -> dict[str, Any]:
        """Compute exact Parseval, Gowers U^2 & U^3, 3-AP density, Roth bound & uncertainty."""
        f = np.asarray(signal, dtype=np.complex128).reshape(-1)
        n = int(f.shape[0])
        if n < 3 or n % 2 == 0:
            raise ValueError(f"Expected odd cyclic group size N >= 3, got N={n}")

        f_hat = np.fft.fft(f) / float(n)
        l2_time = float(np.mean(np.abs(f) ** 2))
        l2_freq = float(np.sum(np.abs(f_hat) ** 2))
        parseval_err = abs(l2_time - l2_freq)

        # Direct autocorrelation U^2^4 vs Fourier l^4 exact check
        idx = np.arange(n)
        shifts = (idx[None, :] + idx[:, None]) % n  # shape (N, N): shifts[h, x] = (x + h) % N
        delta_mat = f[None, :] * np.conj(f[shifts])  # (Delta_h f)(x)
        autocorr = np.mean(delta_mat, axis=1)
        u2_4_direct = float(np.mean(np.abs(autocorr) ** 2))
        u2_4_fourier = float(np.sum(np.abs(f_hat) ** 4))
        u2_identity_err = abs(u2_4_direct - u2_4_fourier)
        u2_norm = u2_4_fourier ** 0.25

        # Exact Gowers U^3 via vectorized FFT of all N multiplicative derivatives Delta_h f
        delta_hat = np.fft.fft(delta_mat, axis=1) / float(n)
        u3_8 = float(np.mean(np.sum(np.abs(delta_hat) ** 4, axis=1)))
        u3_norm = u3_8 ** 0.125
        u2_le_u3_ok = bool(u2_norm <= u3_norm + 1e-10)

        # Centered uniformity (strip DC mean alpha = E[f])
        alpha = complex(f_hat[0])
        g = f - alpha
        g_hat = np.fft.fft(g) / float(n)
        fourier_bias = float(np.max(np.abs(g_hat[1:])))
        g_l2_sq = float(np.sum(np.abs(g_hat) ** 2))
        g_delta = g[None, :] * np.conj(g[shifts])
        g_u3 = float(np.mean(np.sum(np.abs(np.fft.fft(g_delta, axis=1) / float(n)) ** 4, axis=1))) ** 0.125

        # Exact 3-AP density (both direct & Fourier cubic identity)
        s1 = (idx[None, :] + idx[:, None]) % n
        s2 = (idx[None, :] + 2 * idx[:, None]) % n
        ap3_direct = complex(np.mean(f[None, :] * f[s1] * f[s2]))
        neg2_idx = (-2 * idx) % n
        ap3_fourier = complex(np.sum((f_hat ** 2) * f_hat[neg2_idx]))
        ap3_identity_err = abs(ap3_direct - ap3_fourier)

        # Exact Roth / Cauchy-Schwarz bound on |Lambda_3(f) - alpha^3|
        ap3_dev = abs(ap3_fourier - (alpha ** 3))
        roth_bound = fourier_bias * g_l2_sq
        roth_bound_ok = bool(ap3_dev <= roth_bound + 1e-11)

        # Exact Donoho-Stark & Tao Chebotarev uncertainty principles
        supp_time = int(np.sum(np.abs(f) > float(supp_tol)))
        supp_freq = int(np.sum(np.abs(f_hat) > float(supp_tol)))
        is_prime = self._is_prime(n)
        nonzero_sig = supp_time > 0
        donoho_stark_ok = (not nonzero_sig) or (supp_time * supp_freq >= n)
        tao_chebotarev_ok = (not nonzero_sig) or (not is_prime) or (supp_time + supp_freq >= n + 1)

        return {
            "N": n,
            "is_prime": is_prime,
            "parseval_error": float(parseval_err),
            "u2_norm": float(u2_norm),
            "u3_norm": float(u3_norm),
            "u2_identity_error": float(u2_identity_err),
            "u2_le_u3_ok": u2_le_u3_ok,
            "centered_fourier_bias": float(fourier_bias),
            "centered_u3_norm": float(g_u3),
            "ap3_density_real": float(ap3_fourier.real),
            "ap3_identity_error": float(ap3_identity_err),
            "ap3_deviation": float(ap3_dev),
            "roth_bound": float(roth_bound),
            "roth_bound_ok": roth_bound_ok,
            "supp_time": supp_time,
            "supp_freq": supp_freq,
            "donoho_stark_ok": donoho_stark_ok,
            "tao_chebotarev_ok": tao_chebotarev_ok,
        }

    def verify_harmonic_uniformity(
        self,
        *,
        signal: np.ndarray,
        claimed_u2: float | None = None,
        claimed_u3: float | None = None,
        claimed_ap3_real: float | None = None,
        claimed_supp_product: int | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Gowers U^2/U^3, 3-AP Fourier identity, Roth bound & Donoho-Stark uncertainty."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        h = self.compute_gowers_and_3ap(signal)

        u2_err = 0.0 if claimed_u2 is None else abs(float(claimed_u2) - h["u2_norm"])
        u3_err = 0.0 if claimed_u3 is None else abs(float(claimed_u3) - h["u3_norm"])
        ap3_err = 0.0 if claimed_ap3_real is None else abs(float(claimed_ap3_real) - h["ap3_density_real"])
        unc_claim_bad = (
            claimed_supp_product is not None
            and (int(claimed_supp_product) < h["N"] or int(claimed_supp_product) != h["supp_time"] * h["supp_freq"])
        )
        monotone_claim_bad = (
            claimed_u2 is not None and claimed_u3 is not None and float(claimed_u2) > float(claimed_u3) + 1e-8
        )

        identity_violation = (
            h["parseval_error"] > self.identity_tol
            or h["u2_identity_error"] > self.identity_tol
            or h["ap3_identity_error"] > self.identity_tol
            or (not h["u2_le_u3_ok"])
            or (not h["roth_bound_ok"])
            or (not h["donoho_stark_ok"])
            or (not h["tao_chebotarev_ok"])
            or u2_err > 1e-4
            or u3_err > 1e-4
            or ap3_err > 1e-4
            or unc_claim_bad
            or monotone_claim_bad
        )

        # Structured obstruction: either strong Fourier bias OR quadratic Gowers U^3 obstruction!
        quadratic_or_fourier_obstruction = (
            h["centered_fourier_bias"] > self.max_uniform_fourier_bias
            or h["centered_u3_norm"] > self.max_uniform_u3_norm
        )

        if identity_violation:
            regime = 1
        elif quadratic_or_fourier_obstruction:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((u2_err + u3_err + ap3_err) * 10.0, -0.8, 2.5)),
                float(np.clip((2.2 if (unc_claim_bad or monotone_claim_bad) else -0.8), -1.0, 2.5)),
                float(np.clip((h["parseval_error"] + h["u2_identity_error"] + h["ap3_identity_error"]) * 1e6, -0.8, 2.5)),
                float(np.clip((h["centered_fourier_bias"] - self.max_uniform_fourier_bias) * 10.0, -1.5, 2.5)),
                float(np.clip((h["centered_u3_norm"] - self.max_uniform_u3_norm) * 8.0, -1.5, 2.5)),
                float(np.clip((h["u3_norm"] - h["u2_norm"]) * 3.0 - 0.5, -1.0, 2.5)),
                2.4 if identity_violation else -0.8,
                2.4 if quadratic_or_fourier_obstruction else -0.8,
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
            "is_gowers_uniform_clean": regime == 0,
            "N": h["N"],
            "parseval_error": h["parseval_error"],
            "u2_norm": h["u2_norm"],
            "u3_norm": h["u3_norm"],
            "u2_identity_error": h["u2_identity_error"],
            "u2_le_u3_ok": h["u2_le_u3_ok"],
            "centered_fourier_bias": h["centered_fourier_bias"],
            "centered_u3_norm": h["centered_u3_norm"],
            "ap3_density_real": h["ap3_density_real"],
            "ap3_identity_error": h["ap3_identity_error"],
            "roth_bound_ok": h["roth_bound_ok"],
            "donoho_stark_ok": h["donoho_stark_ok"],
            "tao_chebotarev_ok": h["tao_chebotarev_ok"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic Z_31 Gowers U^2/U^3 + 3-AP + uncertainty instances for Regimes 0, 1, 2."""
        n = 31  # prime cyclic group
        # Pseudorandom balanced 0/1 indicator (uniform small Fourier bias & small centered U^3)
        for _ in range(16):
            sig_clean = rng.choice([0.0, 1.0], size=(n,), p=[0.5, 0.5]).astype(np.float64)
            h_try = self.compute_gowers_and_3ap(sig_clean)
            if h_try["centered_fourier_bias"] < 0.16 and h_try["centered_u3_norm"] < 0.52:
                break
        else:
            # Deterministic quadratic-residue Paley pseudorandom set mod 31 (optimal Weil character bound!)
            qr = {(k * k) % n for k in range(1, n)}
            sig_clean = np.array([1.0 if i in qr else 0.0 for i in range(n)], dtype=np.float64)
        h_c = self.compute_gowers_and_3ap(sig_clean)

        if regime_target == 0:
            return {
                "signal": sig_clean,
                "claimed_u2": h_c["u2_norm"],
                "claimed_u3": h_c["u3_norm"],
                "claimed_ap3_real": h_c["ap3_density_real"],
                "claimed_supp_product": h_c["supp_time"] * h_c["supp_freq"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Impossible Gowers monotonicity claim (U^2 > U^3!)
                return {
                    "signal": sig_clean,
                    "claimed_u2": h_c["u3_norm"] + 0.18,
                    "claimed_u3": h_c["u2_norm"] - 0.05,
                    "claimed_ap3_real": h_c["ap3_density_real"],
                }
            if mode == 1:
                # Impossible Donoho-Stark uncertainty claim (|supp(f)|*|supp(f_hat)| < N)
                return {
                    "signal": sig_clean,
                    "claimed_u2": h_c["u2_norm"],
                    "claimed_u3": h_c["u3_norm"],
                    "claimed_supp_product": n - 5,
                }
            # Corrupted 3-AP density claim
            return {
                "signal": sig_clean,
                "claimed_u2": h_c["u2_norm"],
                "claimed_u3": h_c["u3_norm"],
                "claimed_ap3_real": h_c["ap3_density_real"] + 0.25,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            x = np.arange(n, dtype=np.float64)
            if mode == 0:
                # Pure quadratic phase obstruction exp(2pi i a x^2 / N): U^2 = N^{-1/4} ~ 0.42, yet U^3 == 1.0!
                a = int(rng.integers(1, n))
                sig_quad = np.exp(2j * math.pi * float(a) * (x * x) / float(n))
                h_q = self.compute_gowers_and_3ap(sig_quad)
                return {
                    "signal": sig_quad,
                    "claimed_u2": h_q["u2_norm"],
                    "claimed_u3": h_q["u3_norm"],
                    "claimed_ap3_real": h_q["ap3_density_real"],
                }
            # Strong Bohr-interval Fourier bias obstruction (indicator of [0..14] in Z_31)
            sig_bohr = np.zeros((n,), dtype=np.float64)
            shift0 = int(rng.integers(0, n))
            for k in range(15):
                sig_bohr[(shift0 + k) % n] = 1.0
            h_b = self.compute_gowers_and_3ap(sig_bohr)
            return {
                "signal": sig_bohr,
                "claimed_u2": h_b["u2_norm"],
                "claimed_u3": h_b["u3_norm"],
                "claimed_ap3_real": h_b["ap3_density_real"],
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_197": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_197"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_parseval = 0.0
        max_clean_u2_id = 0.0
        max_clean_ap3_id = 0.0
        all_unc_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_harmonic_uniformity(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_parseval = max(max_clean_parseval, float(res["parseval_error"]))
                    max_clean_u2_id = max(max_clean_u2_id, float(res["u2_identity_error"]))
                    max_clean_ap3_id = max(max_clean_ap3_id, float(res["ap3_identity_error"]))
                    if not (res["donoho_stark_ok"] and res["tao_chebotarev_ok"] and res["roth_bound_ok"]):
                        all_unc_ok = False
                    if res["is_gowers_uniform_clean"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_parseval_error": max_clean_parseval,
            "max_clean_u2_identity_error": max_clean_u2_id,
            "max_clean_ap3_identity_error": max_clean_ap3_id,
            "all_clean_uncertainty_and_roth_ok": all_unc_ok,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 198: Information Geometry, Amari Duality & Holographic Entropy Cone
# ===========================================================================


class InfoGeomAmariHolographyKernel:
    """ExoNode 198 (`info_geom_amari_holography`).

    Exact classical/quantum information geometry & holographic duality telemetry:
      - Exact Fisher-Rao geodesic distance `d_FR(p,q) = 2 arccos(sum sqrt(p_k q_k))`
        and Amari dualistically flat (e, m)-Pythagorean theorem via exact Newton I-projection:
        `D_KL(p || r) == D_KL(p || q) + D_KL(q || r)` when `sum (p_k - q_k) ln(q_k / r_k) == 0`.
      - Exact Quantum Uhlmann fidelity `F(rho, sigma)`, Bures metric `d_B`, and SLD
        Quantum Fisher Information `F_Q(rho, H)` verifying `F_Q(rho, H) <= 4 Var_rho(H)`.
      - Exact discrete Ryu-Takayanagi (RT) bulk min-cut via Edmonds-Karp max-flow
        verifying Subadditivity (SA), Strong Subadditivity (SSA), and holographic
        Monogamy of Mutual Information (MMI: `-I_3(A:B:C) >= 0`), separating genuine
        holographic states from non-holographic GHZ states (`-I_3 < 0`).
    """

    EXONODE_ID = 198
    EXONODE_NAME = "info_geom_amari_holography"
    REGIME_LABELS: dict[int, str] = {
        0: "AMARI_BURES_HOLOGRAPHIC_CONE_EXACT",
        1: "PYTHAGOREAN_PSD_OR_SSA_AXIOM_VIOLATION",
        2: "NON_HOLOGRAPHIC_MMI_VIOLATION_OR_METRIC_DEGENERACY",
    }

    def __init__(
        self,
        *,
        identity_tol: float = 1e-7,
        mmi_tol: float = 1e-6,
        min_simplex_entry: float = 1e-4,
    ) -> None:
        self.identity_tol = float(identity_tol)
        self.mmi_tol = float(mmi_tol)
        self.min_simplex_entry = float(min_simplex_entry)

    @staticmethod
    def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        return float(np.sum(np.where(p64 > 0.0, p64 * np.log(np.maximum(p64, 1e-300) / np.maximum(q64, 1e-300)), 0.0)))

    @staticmethod
    def amari_i_projection(p: np.ndarray, r: np.ndarray, stat: np.ndarray) -> np.ndarray:
        """Compute exact exponential-family I-projection q_k ~ r_k exp(lam * stat_k) matching E_p[stat]."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        r64 = np.asarray(r, dtype=np.float64).reshape(-1)
        t64 = np.asarray(stat, dtype=np.float64).reshape(-1)
        target = float(np.dot(p64, t64))
        log_r = np.log(np.maximum(r64, 1e-300))

        lam = 0.0
        for _ in range(40):
            logits = log_r + lam * t64
            q = _softmax(logits)
            mean_t = float(np.dot(q, t64))
            diff = mean_t - target
            if abs(diff) < 1e-14:
                return q
            var_t = float(np.dot(q, (t64 - mean_t) ** 2))
            if var_t < 1e-15:
                break
            step = np.clip(diff / var_t, -5.0, 5.0)
            lam -= float(step)
        return _softmax(log_r + lam * t64)

    def analyze_amari_pythagorean(self, p: np.ndarray, q: np.ndarray, r: np.ndarray) -> dict[str, Any]:
        """Verify simplex validity, Fisher-Rao distance & Amari (e,m)-Pythagorean theorem."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        r64 = np.asarray(r, dtype=np.float64).reshape(-1)
        simplex_err = max(
            abs(float(np.sum(p64)) - 1.0),
            abs(float(np.sum(q64)) - 1.0),
            abs(float(np.sum(r64)) - 1.0),
            max(0.0, -float(np.min(p64))),
            max(0.0, -float(np.min(q64))),
            max(0.0, -float(np.min(r64))),
        )
        min_prob = float(min(np.min(p64), np.min(q64), np.min(r64)))
        if simplex_err > 1e-6 or min_prob <= 0.0:
            return {
                "simplex_error": float(simplex_err),
                "min_prob": min_prob,
                "fisher_rao_distance": 0.0,
                "kl_pr": 0.0,
                "kl_pq": 0.0,
                "kl_qr": 0.0,
                "em_inner_product": 1.0,
                "pythagorean_residual": 1.0,
            }
        bc = float(np.clip(np.sum(np.sqrt(p64 * q64)), -1.0, 1.0))
        d_fr = 2.0 * math.acos(bc)
        kl_pr = self.kl_divergence(p64, r64)
        kl_pq = self.kl_divergence(p64, q64)
        kl_qr = self.kl_divergence(q64, r64)
        em_ip = float(np.sum((p64 - q64) * np.log(q64 / r64)))
        pyth_res = abs(kl_pr - (kl_pq + kl_qr))
        return {
            "simplex_error": float(simplex_err),
            "min_prob": min_prob,
            "fisher_rao_distance": float(d_fr),
            "kl_pr": kl_pr,
            "kl_pq": kl_pq,
            "kl_qr": kl_qr,
            "em_inner_product": em_ip,
            "pythagorean_residual": pyth_res,
        }

    @staticmethod
    def analyze_quantum_bures_qfi(
        rho: np.ndarray, sigma: np.ndarray, hamiltonian: np.ndarray
    ) -> dict[str, Any]:
        """Compute exact Uhlmann fidelity, Bures distance & SLD Quantum Fisher Information."""
        R = np.asarray(rho, dtype=np.complex128)
        S = np.asarray(sigma, dtype=np.complex128)
        H = np.asarray(hamiltonian, dtype=np.complex128)

        herm_err = max(
            float(np.linalg.norm(R - R.conj().T, ord="fro")),
            float(np.linalg.norm(S - S.conj().T, ord="fro")),
            float(np.linalg.norm(H - H.conj().T, ord="fro")),
        )
        tr_err = max(abs(float(np.trace(R).real) - 1.0), abs(float(np.trace(S).real) - 1.0))
        Rs = 0.5 * (R + R.conj().T)
        Ss = 0.5 * (S + S.conj().T)
        Hs = 0.5 * (H + H.conj().T)

        evals_r, evecs_r = np.linalg.eigh(Rs)
        evals_s = np.linalg.eigvalsh(Ss)
        min_eig = float(min(np.min(evals_r), np.min(evals_s)))
        psd_ok = bool(herm_err <= 1e-8 and tr_err <= 1e-8 and min_eig >= -1e-9)

        evals_r_pos = np.maximum(evals_r, 0.0)
        sqrt_r = (evecs_r * np.sqrt(evals_r_pos)[None, :]) @ evecs_r.conj().T
        M = sqrt_r @ Ss @ sqrt_r
        M_sym = 0.5 * (M + M.conj().T)
        eigs_m = np.maximum(np.linalg.eigvalsh(M_sym), 0.0)
        root_f = float(np.clip(np.sum(np.sqrt(eigs_m)), 0.0, 1.0))
        fidelity = root_f * root_f
        bures_dist = math.sqrt(max(2.0 * (1.0 - root_f), 0.0))

        # Exact SLD Quantum Fisher Information F_Q(rho, H)
        H_eig = evecs_r.conj().T @ Hs @ evecs_r
        lam_sum = evals_r_pos[:, None] + evals_r_pos[None, :]
        lam_diff = evals_r_pos[:, None] - evals_r_pos[None, :]
        coeff = np.where(lam_sum > 1e-13, (lam_diff * lam_diff) / np.maximum(lam_sum, 1e-13), 0.0)
        qfi = float(2.0 * np.sum(coeff * (np.abs(H_eig) ** 2)))

        mean_h = float(np.trace(Rs @ Hs).real)
        mean_h2 = float(np.trace(Rs @ Hs @ Hs).real)
        var_h = max(mean_h2 - mean_h * mean_h, 0.0)
        qfi_bound_excess = max(0.0, qfi - 4.0 * var_h)
        return {
            "density_psd_ok": psd_ok,
            "min_density_eig": min_eig,
            "trace_error": tr_err,
            "uhlmann_fidelity": fidelity,
            "bures_distance": bures_dist,
            "quantum_fisher_info": qfi,
            "four_var_H": 4.0 * var_h,
            "qfi_bound_excess": qfi_bound_excess,
        }

    @staticmethod
    def _edmonds_karp_mincut(cap_matrix: np.ndarray, sources: Sequence[int], sinks: Sequence[int]) -> float:
        """Exact max-flow / min-cut capacity on a small weighted undirected graph."""
        W = np.asarray(cap_matrix, dtype=np.float64)
        n = int(W.shape[0])
        src = n
        snk = n + 1
        tot = n + 2
        res = np.zeros((tot, tot), dtype=np.float64)
        res[:n, :n] = W
        big = float(np.sum(W)) + 10.0
        for s in sources:
            res[src, int(s)] = big
        for t in sinks:
            res[int(t), snk] = big

        max_flow = 0.0
        while True:
            parent = [-1] * tot
            parent[src] = src
            q: deque[int] = deque([src])
            while q and parent[snk] == -1:
                u = q.popleft()
                for v in range(tot):
                    if parent[v] == -1 and res[u, v] > 1e-12:
                        parent[v] = u
                        q.append(v)
            if parent[snk] == -1:
                break
            aug = math.inf
            cur = snk
            while cur != src:
                u = parent[cur]
                aug = min(aug, float(res[u, cur]))
                cur = u
            cur = snk
            while cur != src:
                u = parent[cur]
                res[u, cur] -= aug
                res[cur, u] += aug
                cur = u
            max_flow += aug
        return float(max_flow)

    def ryu_takayanagi_entropies(
        self,
        bulk_weights: np.ndarray,
        region_nodes: Mapping[str, Sequence[int]],
    ) -> dict[str, float]:
        """Compute exact Ryu-Takayanagi min-cut entropies for all 7 non-empty subsets of {A,B,C}."""
        A = list(region_nodes["A"])
        B = list(region_nodes["B"])
        C = list(region_nodes["C"])
        O = list(region_nodes["O"])
        all_bdry = set(A) | set(B) | set(C) | set(O)

        subsets = {
            "A": set(A),
            "B": set(B),
            "C": set(C),
            "AB": set(A) | set(B),
            "BC": set(B) | set(C),
            "AC": set(A) | set(C),
            "ABC": set(A) | set(B) | set(C),
        }
        out: dict[str, float] = {}
        for key, sub in subsets.items():
            comp = sorted(all_bdry - sub)
            out[key] = self._edmonds_karp_mincut(bulk_weights, sorted(sub), comp)
        return out

    @staticmethod
    def audit_holographic_entropy_cone(ent: Mapping[str, float]) -> dict[str, Any]:
        """Audit Subadditivity (SA), Strong Subadditivity (SSA) & Holographic MMI (-I_3 >= 0)."""
        sA, sB, sC = float(ent["A"]), float(ent["B"]), float(ent["C"])
        sAB, sBC, sAC = float(ent["AB"]), float(ent["BC"]), float(ent["AC"])
        sABC = float(ent["ABC"])

        min_sa = min(sA + sB - sAB, sB + sC - sBC, sA + sC - sAC)
        min_ssa = min(
            sAB + sBC - sB - sABC,
            sAB + sAC - sA - sABC,
            sAC + sBC - sC - sABC,
        )
        neg_i3_mmi = sAB + sBC + sAC - sA - sB - sC - sABC
        return {
            "min_sa_margin": float(min_sa),
            "min_ssa_margin": float(min_ssa),
            "mmi_neg_i3": float(neg_i3_mmi),
        }

    def verify_info_geom_holography(
        self,
        *,
        p: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        rho: np.ndarray,
        sigma: np.ndarray,
        hamiltonian: np.ndarray,
        bulk_weights: np.ndarray,
        region_nodes: Mapping[str, Sequence[int]],
        entropies_override: Mapping[str, float] | None = None,
        claimed_qfi: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Amari (e,m)-Pythagorean duality, Bures/QFI & Ryu-Takayanagi holographic cone."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        amari = self.analyze_amari_pythagorean(p, q, r)
        qgeom = self.analyze_quantum_bures_qfi(rho, sigma, hamiltonian)
        rt_ent = self.ryu_takayanagi_entropies(bulk_weights, region_nodes)
        rt_cone = self.audit_holographic_entropy_cone(rt_ent)

        active_ent = rt_ent if entropies_override is None else dict(entropies_override)
        active_cone = self.audit_holographic_entropy_cone(active_ent)

        qfi_claim_bad = False
        if claimed_qfi is not None:
            if abs(float(claimed_qfi) - qgeom["quantum_fisher_info"]) > 1e-4 or float(claimed_qfi) > qgeom["four_var_H"] + 1e-6:
                qfi_claim_bad = True

        axiom_violation = (
            amari["simplex_error"] > self.identity_tol
            or amari["pythagorean_residual"] > 1e-5
            or (not qgeom["density_psd_ok"])
            or qgeom["qfi_bound_excess"] > 1e-6
            or qfi_claim_bad
            or rt_cone["min_ssa_margin"] < -1e-7
            or rt_cone["mmi_neg_i3"] < -1e-7
            or active_cone["min_sa_margin"] < -1e-7
            or active_cone["min_ssa_margin"] < -1e-7
        )

        # Regime 2: physically valid SSA quantum state & simplex, BUT violates holographic MMI (-I_3 < 0) or boundary degeneracy!
        non_holographic_or_degen = (
            active_cone["mmi_neg_i3"] < -self.mmi_tol
            or amari["min_prob"] < self.min_simplex_entry
        )

        if axiom_violation:
            regime = 1
        elif non_holographic_or_degen:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(amari["pythagorean_residual"] * 50.0 + amari["simplex_error"] * 20.0, -0.8, 2.5)),
                float(np.clip((0.0 if qgeom["density_psd_ok"] else 2.5) + (2.0 if qfi_claim_bad else -0.6), -1.0, 2.5)),
                float(np.clip(-active_cone["min_ssa_margin"] * 8.0, -1.0, 2.5)),
                float(np.clip(-active_cone["mmi_neg_i3"] * 5.0, -1.5, 2.5)),
                float(np.clip((self.min_simplex_entry - amari["min_prob"]) * 1e4, -1.0, 2.5)),
                float(np.clip(qgeom["bures_distance"] - 0.5, -1.2, 2.5)),
                2.4 if axiom_violation else -0.8,
                2.4 if non_holographic_or_degen else -0.8,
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
            "is_info_geom_holographic_valid": regime == 0,
            "fisher_rao_distance": amari["fisher_rao_distance"],
            "amari_pythagorean_residual": amari["pythagorean_residual"],
            "amari_em_inner_product": amari["em_inner_product"],
            "density_psd_ok": qgeom["density_psd_ok"],
            "uhlmann_fidelity": qgeom["uhlmann_fidelity"],
            "bures_distance": qgeom["bures_distance"],
            "quantum_fisher_info": qgeom["quantum_fisher_info"],
            "four_var_H": qgeom["four_var_H"],
            "rt_min_ssa_margin": rt_cone["min_ssa_margin"],
            "rt_mmi_neg_i3": rt_cone["mmi_neg_i3"],
            "active_min_ssa_margin": active_cone["min_ssa_margin"],
            "active_mmi_neg_i3": active_cone["mmi_neg_i3"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def _build_hyperbolic_bulk(rng: np.random.Generator) -> tuple[np.ndarray, dict[str, list[int]]]:
        """Build an 8-node hyperbolic bulk network: 4 boundary terminals (0..3) + 4 bulk nodes (4..7)."""
        W = np.zeros((8, 8), dtype=np.float64)
        edges = [
            (0, 4), (1, 5), (2, 6), (3, 7),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (4, 6), (5, 7),
        ]
        for u, v in edges:
            w = float(rng.uniform(0.8, 2.2))
            W[u, v] = W[v, u] = w
        regions = {"A": [0], "B": [1], "C": [2], "O": [3]}
        return W, regions

    @staticmethod
    def _sample_density_matrix(d: int, rng: np.random.Generator) -> np.ndarray:
        G = rng.normal(0.0, 1.0, size=(d, d)) + 1j * rng.normal(0.0, 1.0, size=(d, d))
        M = G @ G.conj().T + 0.15 * np.eye(d, dtype=np.complex128)
        return M / float(np.trace(M).real)

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic Amari + Bures/QFI + Ryu-Takayanagi instances for Regimes 0, 1, 2."""
        p = _softmax(rng.normal(0.0, 0.7, size=(6,)))
        r = _softmax(rng.normal(0.0, 0.7, size=(6,)))
        stat = np.linspace(-1.0, 1.0, 6, dtype=np.float64)
        q = self.amari_i_projection(p, r, stat)

        rho = self._sample_density_matrix(4, rng)
        sigma = self._sample_density_matrix(4, rng)
        H_raw = rng.normal(0.0, 1.0, size=(4, 4)) + 1j * rng.normal(0.0, 1.0, size=(4, 4))
        H = 0.5 * (H_raw + H_raw.conj().T)
        W_bulk, regions = self._build_hyperbolic_bulk(rng)

        if regime_target == 0:
            return {
                "p": p,
                "q": q,
                "r": r,
                "rho": rho,
                "sigma": sigma,
                "hamiltonian": H,
                "bulk_weights": W_bulk,
                "region_nodes": regions,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-orthogonal q breaking Amari Pythagorean identity!
                q_bad = _softmax(rng.normal(0.0, 1.4, size=(6,)))
                return {
                    "p": p,
                    "q": q_bad,
                    "r": r,
                    "rho": rho,
                    "sigma": sigma,
                    "hamiltonian": H,
                    "bulk_weights": W_bulk,
                    "region_nodes": regions,
                }
            if mode == 1:
                # Non-PSD density matrix (negative eigenvalue)
                rho_bad = rho.copy()
                evals, evecs = np.linalg.eigh(rho_bad)
                evals[0] = -0.20
                evals[-1] += 0.20
                rho_bad = (evecs * evals[None, :]) @ evecs.conj().T
                return {
                    "p": p,
                    "q": q,
                    "r": r,
                    "rho": rho_bad,
                    "sigma": sigma,
                    "hamiltonian": H,
                    "bulk_weights": W_bulk,
                    "region_nodes": regions,
                }
            # Claimed entropies violate Strong Subadditivity (SSA < 0)
            bad_ssa = {"A": 1.0, "B": 1.0, "C": 1.0, "AB": 1.1, "BC": 1.1, "AC": 1.5, "ABC": 1.8}
            return {
                "p": p,
                "q": q,
                "r": r,
                "rho": rho,
                "sigma": sigma,
                "hamiltonian": H,
                "bulk_weights": W_bulk,
                "region_nodes": regions,
                "entropies_override": bad_ssa,
            }

        if regime_target == 2:
            # 4-party GHZ state entropies: SA >= 0, SSA == 0, YET holographic MMI -I_3 = -ln(2) < 0!
            s_ghz = float(rng.uniform(0.55, 1.10))
            ghz_ent = {k: s_ghz for k in ("A", "B", "C", "AB", "BC", "AC", "ABC")}
            return {
                "p": p,
                "q": q,
                "r": r,
                "rho": rho,
                "sigma": sigma,
                "hamiltonian": H,
                "bulk_weights": W_bulk,
                "region_nodes": regions,
                "entropies_override": ghz_ent,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_198": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_198"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_pyth = 0.0
        min_clean_mmi = float("inf")
        min_clean_ssa = float("inf")
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_info_geom_holography(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_pyth = max(max_clean_pyth, float(res["amari_pythagorean_residual"]))
                    min_clean_mmi = min(min_clean_mmi, float(res["rt_mmi_neg_i3"]))
                    min_clean_ssa = min(min_clean_ssa, float(res["rt_min_ssa_margin"]))
                    if res["is_info_geom_holographic_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_amari_pythagorean_error": max_clean_pyth,
            "min_clean_rt_ssa_margin": round(min_clean_ssa, 6),
            "min_clean_rt_mmi_neg_i3": round(min_clean_mmi, 6),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 199: Kauffman/Jones Knot Chirality & SU(2)_k Verlinde TQFT Fusion
# ===========================================================================


class KnotTQFTVerlindeFusionKernel:
    """ExoNode 199 (`knot_tqft_verlinde_fusion`).

    Exact topological quantum field theory & knot chirality telemetry:
      - Exact Temperley-Lieb `TL_2 / TL_3` algebra braid representation computing exact
        integer Laurent Jones polynomials `V_K(t)` (distinguishing right- vs left-handed
        trefoils `3_1^+` vs `3_1^-`, certifying amphichiral figure-eight `4_1`, verifying
        Reidemeister II & braid conjugation invariance, and `V_K(1) = (-2)^(c-1)`).
      - Exact `SU(2)_k` Chern-Simons modular `S, T` matrices verifying `S^H S == I`,
        `S^2 == I`, `(ST)^3 == I`, and exact Verlinde fusion formula
        `N_{ab}^c = sum_m S_{am} S_{bm} S_{cm}^* / S_{0m}` matching truncated integer
        Clebsch-Gordan fusion rules to machine precision.
    """

    EXONODE_ID = 199
    EXONODE_NAME = "knot_tqft_verlinde_fusion"
    REGIME_LABELS: dict[int, str] = {
        0: "KNOT_JONES_CHIRALITY_AND_VERLINDE_TQFT_EXACT",
        1: "VERLINDE_INTEGRALITY_MODULAR_OR_JONES_IDENTITY_VIOLATION",
        2: "CHIRALITY_MIRROR_CONFLATION_OR_BRAID_UNLINK_DEGENERACY",
    }

    def __init__(self, *, modular_tol: float = 1e-9, verlinde_tol: float = 1e-8) -> None:
        self.modular_tol = float(modular_tol)
        self.verlinde_tol = float(verlinde_tol)

    @staticmethod
    def _poly_clean(p: Mapping[int, int]) -> dict[int, int]:
        return {int(k): int(v) for k, v in p.items() if int(v) != 0}

    @staticmethod
    def _poly_add(a: Mapping[int, int], b: Mapping[int, int]) -> dict[int, int]:
        out = dict(a)
        for k, v in b.items():
            nv = out.get(k, 0) + v
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
        return out

    @staticmethod
    def _poly_shift(a: Mapping[int, int], shift: int, sign: int = 1) -> dict[int, int]:
        return {k + shift: sign * v for k, v in a.items() if v != 0}

    @classmethod
    def _poly_mul_d(cls, a: Mapping[int, int]) -> dict[int, int]:
        """Multiply Laurent polynomial by loop value d = -A^2 - A^{-2}."""
        return cls._poly_add(cls._poly_shift(a, 2, -1), cls._poly_shift(a, -2, -1))

    @classmethod
    def jones_from_braid(cls, n_strands: int, braid_word: Sequence[int]) -> dict[str, Any]:
        """Exact Kauffman bracket & Jones polynomial V_K(t) via Temperley-Lieb TL_2 / TL_3."""
        ns = int(n_strands)
        if ns not in (2, 3):
            raise ValueError(f"Supported braid strand counts are 2 or 3, got {ns}")

        word = [int(g) for g in braid_word]
        if ns == 2:
            # TL_2 basis: [1, e1]
            vec: list[dict[int, int]] = [{0: 1}, {}]
            for g in word:
                if abs(g) != 1:
                    raise ValueError(f"Generator {g} invalid for 2-strand braid")
                s_id = 1 if g > 0 else -1
                s_e = -1 if g > 0 else 1
                c0, c1 = vec[0], vec[1]
                # (A^{s_id} 1 + A^{s_e} e1) * (c0*1 + c1*e1)
                n0 = cls._poly_shift(c0, s_id)
                n1 = cls._poly_add(
                    cls._poly_shift(c1, s_id),
                    cls._poly_add(cls._poly_shift(c0, s_e), cls._poly_shift(cls._poly_mul_d(c1), s_e)),
                )
                vec = [n0, n1]
            bracket = cls._poly_add(cls._poly_mul_d(vec[0]), vec[1])
        else:
            # TL_3 basis: [0: 1, 1: e1, 2: e2, 3: e1*e2, 4: e2*e1]
            vec = [{0: 1}, {}, {}, {}, {}]
            for g in word:
                if abs(g) not in (1, 2):
                    raise ValueError(f"Generator {g} invalid for 3-strand braid")
                s_id = 1 if g > 0 else -1
                s_e = -1 if g > 0 else 1
                c0, c1, c2, c3, c4 = vec
                # Identity part A^{s_id} * vec
                nv = [cls._poly_shift(c, s_id) for c in vec]
                if abs(g) == 1:
                    # e1 * [1, e1, e2, e1e2, e2e1] = [e1, d*e1, e1e2, d*e1e2, e1]
                    nv[1] = cls._poly_add(nv[1], cls._poly_shift(c0, s_e))
                    nv[1] = cls._poly_add(nv[1], cls._poly_shift(cls._poly_mul_d(c1), s_e))
                    nv[3] = cls._poly_add(nv[3], cls._poly_shift(c2, s_e))
                    nv[3] = cls._poly_add(nv[3], cls._poly_shift(cls._poly_mul_d(c3), s_e))
                    nv[1] = cls._poly_add(nv[1], cls._poly_shift(c4, s_e))
                else:
                    # e2 * [1, e1, e2, e1e2, e2e1] = [e2, e2e1, d*e2, e2, d*e2e1]
                    nv[2] = cls._poly_add(nv[2], cls._poly_shift(c0, s_e))
                    nv[4] = cls._poly_add(nv[4], cls._poly_shift(c1, s_e))
                    nv[2] = cls._poly_add(nv[2], cls._poly_shift(cls._poly_mul_d(c2), s_e))
                    nv[2] = cls._poly_add(nv[2], cls._poly_shift(c3, s_e))
                    nv[4] = cls._poly_add(nv[4], cls._poly_shift(cls._poly_mul_d(c4), s_e))
                vec = nv
            # Closure of TL_3 normalized so 1-component unknot -> 1:
            # 1 -> d^2, e1 -> d, e2 -> d, e1e2 -> 1, e2e1 -> 1
            t0 = cls._poly_mul_d(cls._poly_mul_d(vec[0]))
            t1 = cls._poly_mul_d(cls._poly_add(vec[1], vec[2]))
            t2 = cls._poly_add(vec[3], vec[4])
            bracket = cls._poly_add(cls._poly_add(t0, t1), t2)

        writhe = sum(1 if g > 0 else -1 for g in word)
        sign_w = -1 if (abs(writhe) % 2 == 1) else 1
        f_poly = cls._poly_clean(cls._poly_shift(bracket, -3 * writhe, sign_w))

        # Convert A -> t^{-1/4} => half-t exponent = -e // 2 (so t^m has key 2*m)
        jones_half_t: dict[int, int] = {}
        for exp_a, coeff in f_poly.items():
            if exp_a % 2 != 0:
                raise ValueError(f"Unexpected odd A-exponent {exp_a} in Kauffman polynomial")
            jones_half_t[-exp_a // 2] = coeff
        jones_half_t = cls._poly_clean(jones_half_t)
        mirror_half_t = cls._poly_clean({-k: v for k, v in jones_half_t.items()})

        # Count exact link components from braid permutation cycle decomposition
        perm = list(range(ns))
        for g in word:
            i = abs(g) - 1
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
        visited = [False] * ns
        n_components = 0
        for i in range(ns):
            if not visited[i]:
                n_components += 1
                cur = i
                while not visited[cur]:
                    visited[cur] = True
                    cur = perm[cur]

        v_at_1 = int(sum(jones_half_t.values()))
        expected_v_at_1 = (-2) ** (n_components - 1)
        is_chiral = jones_half_t != mirror_half_t
        is_unknot_poly = jones_half_t == {0: 1}
        return {
            "n_strands": ns,
            "writhe": writhe,
            "n_components": n_components,
            "jones_half_t": jones_half_t,
            "mirror_half_t": mirror_half_t,
            "v_at_1": v_at_1,
            "expected_v_at_1": expected_v_at_1,
            "is_chiral": is_chiral,
            "is_unknot_poly": is_unknot_poly,
        }

    @staticmethod
    def su2_k_modular_and_verlinde(
        level_k: int,
        *,
        S_override: np.ndarray | None = None,
        T_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute exact SU(2)_k Chern-Simons modular S, T matrices & Verlinde fusion rules."""
        k = int(level_k)
        if k < 1:
            raise ValueError(f"SU(2)_k level k must be >= 1, got {k}")
        m = k + 1
        idx = np.arange(m, dtype=np.float64)
        S_exact = math.sqrt(2.0 / float(k + 2)) * np.sin(
            math.pi * np.outer(idx + 1.0, idx + 1.0) / float(k + 2)
        )
        phases = np.exp(
            2j * math.pi * ((idx * (idx + 2.0)) / float(4 * (k + 2)) - float(k) / float(8 * (k + 2)))
        )
        T_exact = np.diag(phases)

        S = S_exact.astype(np.complex128) if S_override is None else np.asarray(S_override, dtype=np.complex128)
        T = T_exact.astype(np.complex128) if T_override is None else np.asarray(T_override, dtype=np.complex128)

        eye_m = np.eye(m, dtype=np.complex128)
        s_unitarity_err = float(np.linalg.norm(S.conj().T @ S - eye_m, ord="fro"))
        s_sq_err = float(np.linalg.norm(S @ S - eye_m, ord="fro"))
        st = S @ T
        st3_err = float(np.linalg.norm(st @ st @ st - eye_m, ord="fro"))

        # Exact Verlinde tensor N[a, b, c] = sum_l S[a,l] S[b,l] conj(S[c,l]) / S[0,l]
        s0 = S[0]
        safe_s0 = np.where(np.abs(s0) > 1e-12, s0, 1e-12)
        N_verlinde = np.einsum("al,bl,cl,l->abc", S, S, np.conj(S), 1.0 / safe_s0)

        # Exact SU(2)_k truncated Clebsch-Gordan fusion integer tensor
        N_exact = np.zeros((m, m, m), dtype=np.float64)
        for a in range(m):
            for b in range(m):
                lo = abs(a - b)
                hi = min(a + b, 2 * k - a - b)
                for c in range(lo, hi + 1, 2):
                    N_exact[a, b, c] = 1.0

        verlinde_imag_err = float(np.max(np.abs(N_verlinde.imag)))
        verlinde_int_err = float(np.max(np.abs(N_verlinde.real - np.round(N_verlinde.real))))
        verlinde_exact_err = float(np.max(np.abs(N_verlinde.real - N_exact)))
        min_verlinde_real = float(np.min(N_verlinde.real))
        q_dims = np.real(S[0] / safe_s0[0])
        total_qdim_sq = float(np.sum(q_dims * q_dims))
        s00_inv_sq = float(1.0 / max(abs(S[0, 0]) ** 2, 1e-15))
        qdim_err = abs(total_qdim_sq - s00_inv_sq)

        return {
            "level_k": k,
            "num_anyons": m,
            "s_unitarity_error": s_unitarity_err,
            "s_sq_error": s_sq_err,
            "st3_modular_error": st3_err,
            "verlinde_imag_error": verlinde_imag_err,
            "verlinde_integrality_error": verlinde_int_err,
            "verlinde_exact_error": verlinde_exact_err,
            "min_verlinde_entry": min_verlinde_real,
            "qdim_identity_error": qdim_err,
            "S_matrix": S,
            "T_matrix": T,
        }

    def verify_knot_tqft(
        self,
        *,
        n_strands: int,
        braid_word: Sequence[int],
        level_k: int,
        claimed_jones_half_t: Mapping[int, int] | None = None,
        claimed_is_chiral: bool | None = None,
        claimed_n_components: int | None = None,
        S_override: np.ndarray | None = None,
        T_override: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Kauffman/Jones chirality, Reidemeister II invariance & SU(2)_k Verlinde TQFT."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        k_info = self.jones_from_braid(n_strands, braid_word)
        # Explicit Reidemeister II + braid conjugation invariance check on the live braid!
        k_r2 = self.jones_from_braid(n_strands, [1, -1, *list(braid_word)])
        k_conj = self.jones_from_braid(n_strands, [1, *list(braid_word), -1])
        r2_conj_ok = bool(
            k_info["jones_half_t"] == k_r2["jones_half_t"]
            and k_info["jones_half_t"] == k_conj["jones_half_t"]
            and k_info["v_at_1"] == k_info["expected_v_at_1"]
        )

        jones_claim_mismatch = (
            claimed_jones_half_t is not None
            and self._poly_clean(claimed_jones_half_t) != k_info["jones_half_t"]
        )

        tqft = self.su2_k_modular_and_verlinde(level_k, S_override=S_override, T_override=T_override)

        tqft_or_jones_violation = (
            (not r2_conj_ok)
            or jones_claim_mismatch
            or tqft["s_unitarity_error"] > self.modular_tol
            or tqft["s_sq_error"] > self.modular_tol
            or tqft["st3_modular_error"] > self.modular_tol
            or tqft["verlinde_imag_error"] > self.verlinde_tol
            or tqft["verlinde_integrality_error"] > self.verlinde_tol
            or tqft["verlinde_exact_error"] > self.verlinde_tol
            or tqft["min_verlinde_entry"] < -1e-6
            or tqft["qdim_identity_error"] > self.verlinde_tol
        )

        chirality_or_link_conflation = (
            (claimed_is_chiral is not None and bool(claimed_is_chiral) != bool(k_info["is_chiral"]))
            or (claimed_n_components is not None and int(claimed_n_components) != int(k_info["n_components"]))
        )

        if tqft_or_jones_violation:
            regime = 1
        elif chirality_or_link_conflation:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((tqft["s_unitarity_error"] + tqft["st3_modular_error"]) * 12.0, -0.8, 2.5)),
                float(np.clip((tqft["verlinde_integrality_error"] + tqft["verlinde_exact_error"]) * 12.0, -0.8, 2.5)),
                float(np.clip(2.2 if (jones_claim_mismatch or not r2_conj_ok) else -0.8, -1.0, 2.5)),
                float(np.clip(2.2 if (claimed_is_chiral is not None and bool(claimed_is_chiral) != bool(k_info["is_chiral"])) else -0.8, -1.0, 2.5)),
                float(np.clip(2.2 if (claimed_n_components is not None and int(claimed_n_components) != int(k_info["n_components"])) else -0.8, -1.0, 2.5)),
                float(np.clip(float(k_info["n_components"]) - 1.5, -1.0, 2.5)),
                2.4 if tqft_or_jones_violation else -0.8,
                2.4 if chirality_or_link_conflation else -0.8,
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
            "is_knot_tqft_valid": regime == 0,
            "r2_and_conjugation_invariant": r2_conj_ok,
            "n_components": k_info["n_components"],
            "writhe": k_info["writhe"],
            "v_at_1": k_info["v_at_1"],
            "is_chiral": k_info["is_chiral"],
            "is_unknot_poly": k_info["is_unknot_poly"],
            "jones_half_t": {str(k): v for k, v in sorted(k_info["jones_half_t"].items())},
            "level_k": tqft["level_k"],
            "s_unitarity_error": tqft["s_unitarity_error"],
            "st3_modular_error": tqft["st3_modular_error"],
            "verlinde_integrality_error": tqft["verlinde_integrality_error"],
            "verlinde_exact_error": tqft["verlinde_exact_error"],
            "qdim_identity_error": tqft["qdim_identity_error"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic Kauffman/Jones + SU(2)_k Verlinde instances for Regimes 0, 1, 2."""
        knot_catalog = [
            (2, [1, 1, 1]),          # right-handed trefoil 3_1^+ (chiral, 1 comp)
            (2, [-1, -1, -1]),       # left-handed trefoil 3_1^- (chiral, 1 comp)
            (3, [1, -2, 1, -2]),     # figure-eight 4_1 (amphichiral, 1 comp)
            (2, [1, 1, 1, 1, 1]),    # (2,5) cinquefoil torus knot (chiral, 1 comp)
            (2, [1, 1]),             # Hopf link (2 components, chiral)
        ]
        n_strands, word = knot_catalog[int(rng.integers(0, len(knot_catalog)))]
        level_k = int(rng.integers(1, 6))
        k_ref = self.jones_from_braid(n_strands, word)
        tq_ref = self.su2_k_modular_and_verlinde(level_k)

        if regime_target == 0:
            return {
                "n_strands": n_strands,
                "braid_word": word,
                "level_k": level_k,
                "claimed_jones_half_t": k_ref["jones_half_t"],
                "claimed_is_chiral": k_ref["is_chiral"],
                "claimed_n_components": k_ref["n_components"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Corrupt modular S-matrix breaking unitarity & Verlinde integrality
                S_bad = tq_ref["S_matrix"].copy()
                S_bad[0, 0] += 0.35
                return {
                    "n_strands": n_strands,
                    "braid_word": word,
                    "level_k": level_k,
                    "S_override": S_bad,
                }
            if mode == 1:
                # Corrupt modular T-matrix breaking (ST)^3 == I
                T_bad = tq_ref["T_matrix"].copy()
                T_bad[0, 0] *= np.exp(1j * 0.75)
                return {
                    "n_strands": n_strands,
                    "braid_word": word,
                    "level_k": level_k,
                    "T_override": T_bad,
                }
            # Claimed Jones polynomial does not match exact Temperley-Lieb polynomial
            bad_j = dict(k_ref["jones_half_t"])
            bad_j[0] = bad_j.get(0, 0) + 2
            return {
                "n_strands": n_strands,
                "braid_word": word,
                "level_k": level_k,
                "claimed_jones_half_t": bad_j,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Chiral trefoil 3_1^+ falsely claimed amphichiral (mirror conflation!)
                w_tref = [1, 1, 1]
                k_t = self.jones_from_braid(2, w_tref)
                return {
                    "n_strands": 2,
                    "braid_word": w_tref,
                    "level_k": level_k,
                    "claimed_jones_half_t": k_t["jones_half_t"],
                    "claimed_is_chiral": False,
                    "claimed_n_components": 1,
                }
            # 2-component Hopf link falsely claimed to be a 1-component knot!
            w_hopf = [1, 1]
            k_h = self.jones_from_braid(2, w_hopf)
            return {
                "n_strands": 2,
                "braid_word": w_hopf,
                "level_k": level_k,
                "claimed_jones_half_t": k_h["jones_half_t"],
                "claimed_is_chiral": k_h["is_chiral"],
                "claimed_n_components": 1,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_199": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_199"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_st3 = 0.0
        max_clean_verlinde = 0.0
        all_r2_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_knot_tqft(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_st3 = max(max_clean_st3, float(res["st3_modular_error"]))
                    max_clean_verlinde = max(max_clean_verlinde, float(res["verlinde_exact_error"]))
                    if not res["r2_and_conjugation_invariant"]:
                        all_r2_ok = False
                    if res["is_knot_tqft_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_st3_modular_error": max_clean_st3,
            "max_clean_verlinde_error": max_clean_verlinde,
            "all_clean_r2_conjugation_ok": all_r2_ok,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 200: Mathematical Discovery, SOS/Lyapunov Witness & Duality Meta-Planner
# ===========================================================================


class MathDiscoveryDualityMetaPlannerKernel:
    """ExoNode 200 (`math_discovery_duality_meta_planner`) -- Crown-Jewel 200th EXOCORE ExoNode.

    Exact mathematical discovery & duality proof-planning telemetry:
      - Exact Sum-of-Squares (SOS) PSD Gram-matrix positivity certificate:
        `p(x) = v(x)^T Q v(x)` with `Q = Q^T >= 0` and exact monomial-coefficient matching.
      - Exact companion-matrix critical-point counterexample obstruction hunter:
        computes ALL real stationary points of `p'(x) == 0` via exact companion eigenvalues
        to construct explicit numerical refutation witnesses `x_*` with `p(x_*) < 0`.
      - Exact Kronecker continuous-time Lyapunov solver (`A^T P + P A = -Q`, `P > 0`, `Q > 0`)
        and spectral stability witness verification (`max Re(eig(A)) < 0`).
      - Exact invariant conjecture mining with train-vs-holdout generalization firewall
        (separating universal invariants from spurious finite-sample coincidences).
      - Exact 7-domain cross-domain duality proof planner over ExoNodes 193-199 verifying
        connectivity, verified lemma bridges, and strict acyclicity (zero circular proof loops).
    """

    EXONODE_ID = 200
    EXONODE_NAME = "math_discovery_duality_meta_planner"
    DOMAINS_7 = DUALITY_DOMAINS_7
    REGIME_LABELS: dict[int, str] = {
        0: "CONJECTURE_WITNESS_SOS_LYAPUNOV_AND_DUALITY_PLAN_SOUND",
        1: "FAKE_WITNESS_CIRCULAR_PROOF_OR_SOUNDNESS_VIOLATION",
        2: "REFUTED_CONJECTURE_COUNTEREXAMPLE_FOUND_OR_SPURIOUS_OVERFIT",
    }

    def __init__(
        self,
        *,
        witness_tol: float = 1e-7,
        counterexample_tol: float = 1e-5,
        holdout_residual_tol: float = 1e-4,
    ) -> None:
        self.witness_tol = float(witness_tol)
        self.counterexample_tol = float(counterexample_tol)
        self.holdout_residual_tol = float(holdout_residual_tol)

    @staticmethod
    def polynomial_from_gram(Q: np.ndarray) -> np.ndarray:
        """Expand univariate polynomial coefficients c_0..c_{2m} from Gram matrix Q of size (m+1)."""
        Qm = np.asarray(Q, dtype=np.float64)
        k = int(Qm.shape[0])
        coeffs = np.zeros((2 * k - 1,), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                coeffs[i + j] += float(Qm[i, j])
        return coeffs

    @staticmethod
    def eval_poly(coeffs: np.ndarray, x: np.ndarray | float) -> np.ndarray | float:
        """Evaluate polynomial sum_{d=0}^D c_d x^d via Horner's method."""
        c = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        x_arr = np.asarray(x, dtype=np.float64)
        acc = np.zeros_like(x_arr, dtype=np.float64)
        for coef in c[::-1]:
            acc = acc * x_arr + float(coef)
        return float(acc) if np.ndim(x) == 0 else acc

    @classmethod
    def hunt_polynomial_counterexample(cls, coeffs: np.ndarray) -> dict[str, Any]:
        """Find exact global minimum of even-degree polynomial via companion-matrix critical points."""
        c = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        deg = int(c.shape[0]) - 1
        if deg < 2 or deg % 2 != 0:
            raise ValueError(f"Expected even-degree polynomial >= 2, got degree {deg}")
        lead = float(c[-1])
        if lead <= 0.0:
            # Negative leading coefficient diverges to -inf as |x| -> inf!
            x_w = 10.0
            return {"global_min": float(cls.eval_poly(c, x_w)), "argmin_x": x_w, "counterexample_found": True}

        # Derivative p'(x) = sum_{d=1}^deg d * c_d * x^{d-1}
        dc = np.array([float(d) * float(c[d]) for d in range(1, deg + 1)], dtype=np.float64)
        # Companion matrix for monic p'(x) / dc[-1]
        m_deg = dc.shape[0] - 1
        cand_x = [0.0]
        if m_deg >= 1 and abs(dc[-1]) > 1e-15:
            monic = dc[:-1] / dc[-1]
            comp = np.zeros((m_deg, m_deg), dtype=np.float64)
            if m_deg > 1:
                comp[1:, :-1] = np.eye(m_deg - 1, dtype=np.float64)
            comp[:, -1] = -monic
            roots = np.linalg.eigvals(comp)
            for rt in roots:
                if abs(rt.imag) < 1e-6:
                    cand_x.append(float(rt.real))

        vals = [float(cls.eval_poly(c, x_val)) for x_val in cand_x]
        best_i = int(np.argmin(vals))
        g_min = float(vals[best_i])
        argmin_x = float(cand_x[best_i])
        return {
            "global_min": g_min,
            "argmin_x": argmin_x,
            "counterexample_found": bool(g_min < -1e-6),
        }

    @staticmethod
    def solve_continuous_lyapunov(A: np.ndarray, Q_rhs: np.ndarray | None = None) -> np.ndarray:
        """Solve exact continuous Lyapunov equation A^T P + P A = -Q_rhs via Kronecker linear solve."""
        Am = np.asarray(A, dtype=np.float64)
        n = int(Am.shape[0])
        Qm = np.eye(n, dtype=np.float64) if Q_rhs is None else np.asarray(Q_rhs, dtype=np.float64)
        eye_n = np.eye(n, dtype=np.float64)
        K = np.kron(eye_n, Am.T) + np.kron(Am.T, eye_n)
        p_vec = np.linalg.solve(K, -Qm.reshape(-1, order="F"))
        P = p_vec.reshape((n, n), order="F")
        return 0.5 * (P + P.T)

    def audit_sos_and_lyapunov(
        self,
        poly_coeffs: np.ndarray,
        sos_gram: np.ndarray | None,
        A_dyn: np.ndarray,
        P_lyap: np.ndarray | None,
    ) -> dict[str, Any]:
        """Verify SOS Gram witness, companion counterexample hunter & Lyapunov stability witness."""
        c = np.asarray(poly_coeffs, dtype=np.float64).reshape(-1)
        hunt = self.hunt_polynomial_counterexample(c)

        sos_claimed = sos_gram is not None
        sos_sym_err = 0.0
        sos_coeff_err = 0.0
        sos_min_eig = 0.0
        sos_valid = True
        if sos_gram is not None:
            Qm = np.asarray(sos_gram, dtype=np.float64)
            sos_sym_err = float(np.linalg.norm(Qm - Qm.T, ord="fro"))
            Q_sym = 0.5 * (Qm + Qm.T)
            sos_min_eig = float(np.min(np.linalg.eigvalsh(Q_sym)))
            c_rec = self.polynomial_from_gram(Q_sym)
            sos_coeff_err = float(np.max(np.abs(c_rec - c))) if c_rec.shape == c.shape else 10.0
            sos_valid = bool(
                sos_sym_err <= self.witness_tol
                and sos_coeff_err <= self.witness_tol
                and sos_min_eig >= -self.witness_tol
            )

        Am = np.asarray(A_dyn, dtype=np.float64)
        max_real_eig = float(np.max(np.real(np.linalg.eigvals(Am))))
        hurwitz_stable = max_real_eig < -1e-6

        lyap_claimed = P_lyap is not None
        lyap_min_eig_P = 0.0
        lyap_min_eig_Q = 0.0
        lyap_sym_err = 0.0
        lyap_valid = True
        if P_lyap is not None:
            Pm = np.asarray(P_lyap, dtype=np.float64)
            lyap_sym_err = float(np.linalg.norm(Pm - Pm.T, ord="fro"))
            P_sym = 0.5 * (Pm + Pm.T)
            lyap_min_eig_P = float(np.min(np.linalg.eigvalsh(P_sym)))
            Q_obs = -(Am.T @ P_sym + P_sym @ Am)
            Q_obs_sym = 0.5 * (Q_obs + Q_obs.T)
            lyap_min_eig_Q = float(np.min(np.linalg.eigvalsh(Q_obs_sym)))
            lyap_valid = bool(
                lyap_sym_err <= self.witness_tol
                and lyap_min_eig_P > 1e-8
                and lyap_min_eig_Q > 1e-8
            )

        return {
            "poly_global_min": hunt["global_min"],
            "poly_argmin_x": hunt["argmin_x"],
            "poly_counterexample_found": hunt["counterexample_found"],
            "sos_claimed": sos_claimed,
            "sos_valid": sos_valid,
            "sos_coeff_error": sos_coeff_err,
            "sos_min_eig": sos_min_eig,
            "max_real_eig_A": max_real_eig,
            "hurwitz_stable": hurwitz_stable,
            "lyap_claimed": lyap_claimed,
            "lyap_valid": lyap_valid,
            "lyap_min_eig_P": lyap_min_eig_P,
            "lyap_min_eig_Q": lyap_min_eig_Q,
        }

    @staticmethod
    def audit_conjecture_mining(
        X_train: np.ndarray, y_train: np.ndarray, X_holdout: np.ndarray, y_holdout: np.ndarray
    ) -> dict[str, Any]:
        """Mine minimum-norm exact linear invariant on train and audit held-out generalization."""
        Xtr = np.asarray(X_train, dtype=np.float64)
        ytr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        Xho = np.asarray(X_holdout, dtype=np.float64)
        yho = np.asarray(y_holdout, dtype=np.float64).reshape(-1)
        w, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
        train_max_err = float(np.max(np.abs(Xtr @ w - ytr)))
        holdout_max_err = float(np.max(np.abs(Xho @ w - yho)))
        return {
            "mined_weights": w,
            "train_max_residual": train_max_err,
            "holdout_max_residual": holdout_max_err,
        }

    def audit_duality_plan(
        self,
        source_domain: str,
        target_domain: str,
        steps: Sequence[tuple[str, str, bool]],
    ) -> dict[str, Any]:
        """Audit a cross-domain 7-node duality proof plan for acyclicity, continuity & soundness."""
        valid_set = set(self.DOMAINS_7)
        if not steps or source_domain not in valid_set or target_domain not in valid_set:
            return {
                "plan_acyclic": False,
                "plan_connected": False,
                "all_bridges_verified": False,
                "plan_sound": False,
                "num_steps": len(steps),
            }

        all_verified = True
        connected = str(steps[0][0]) == str(source_domain) and str(steps[-1][1]) == str(target_domain)
        adj: dict[str, list[str]] = {}
        nodes: set[str] = set()
        for idx, (u, v, ok) in enumerate(steps):
            su, sv = str(u), str(v)
            if su not in valid_set or sv not in valid_set:
                all_verified = False
            if not bool(ok):
                all_verified = False
            if idx > 0 and str(steps[idx - 1][1]) != su:
                connected = False
            adj.setdefault(su, []).append(sv)
            nodes.add(su)
            nodes.add(sv)

        # Exact Kahn topological-sort cycle detection
        indeg = {nd: 0 for nd in nodes}
        for u_nd, nbrs in adj.items():
            for v_nd in nbrs:
                indeg[v_nd] = indeg.get(v_nd, 0) + 1
        q = deque([nd for nd, deg in indeg.items() if deg == 0])
        visited_cnt = 0
        while q:
            cur = q.popleft()
            visited_cnt += 1
            for nxt in adj.get(cur, ()):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        acyclic = visited_cnt == len(nodes)
        sound = bool(acyclic and connected and all_verified)
        return {
            "plan_acyclic": acyclic,
            "plan_connected": connected,
            "all_bridges_verified": all_verified,
            "plan_sound": sound,
            "num_steps": len(steps),
        }

    def verify_discovery_plan(
        self,
        *,
        poly_coeffs: np.ndarray,
        sos_gram: np.ndarray | None,
        A_dyn: np.ndarray,
        P_lyap: np.ndarray | None,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_holdout: np.ndarray,
        y_holdout: np.ndarray,
        source_domain: str,
        target_domain: str,
        duality_steps: Sequence[tuple[str, str, bool]],
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit SOS positivity, Lyapunov witness, counterexample hunter, conjecture & duality plan."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        wl = self.audit_sos_and_lyapunov(poly_coeffs, sos_gram, A_dyn, P_lyap)
        conj = self.audit_conjecture_mining(X_train, y_train, X_holdout, y_holdout)
        plan = self.audit_duality_plan(source_domain, target_domain, duality_steps)

        soundness_violation = (
            (wl["sos_claimed"] and not wl["sos_valid"])
            or (wl["lyap_claimed"] and not wl["lyap_valid"])
            or (not plan["plan_sound"])
            or conj["train_max_residual"] > self.holdout_residual_tol
        )
        refuted_or_spurious = (
            wl["poly_counterexample_found"]
            or (not wl["hurwitz_stable"])
            or conj["holdout_max_residual"] > self.holdout_residual_tol
        )

        if soundness_violation:
            regime = 1
        elif refuted_or_spurious:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((0.0 if wl["sos_valid"] else 2.2) + wl["sos_coeff_error"] * 5.0, -0.8, 2.5)),
                float(np.clip((0.0 if wl["lyap_valid"] else 2.2) + max(0.0, -wl["lyap_min_eig_P"]) * 4.0, -0.8, 2.5)),
                float(np.clip(2.4 if not plan["plan_sound"] else -0.8, -1.0, 2.5)),
                float(np.clip(-wl["poly_global_min"] * 4.0, -1.2, 2.5)),
                float(np.clip(wl["max_real_eig_A"] * 4.0, -1.5, 2.5)),
                float(np.clip(conj["holdout_max_residual"] * 10.0 - 0.5, -1.0, 2.5)),
                2.4 if soundness_violation else -0.8,
                2.4 if refuted_or_spurious else -0.8,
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
            "is_discovery_plan_sound": regime == 0,
            "sos_valid": wl["sos_valid"],
            "sos_coeff_error": wl["sos_coeff_error"],
            "sos_min_eig": wl["sos_min_eig"],
            "poly_global_min": wl["poly_global_min"],
            "poly_argmin_x": wl["poly_argmin_x"],
            "poly_counterexample_found": wl["poly_counterexample_found"],
            "hurwitz_stable": wl["hurwitz_stable"],
            "max_real_eig_A": wl["max_real_eig_A"],
            "lyap_valid": wl["lyap_valid"],
            "lyap_min_eig_P": wl["lyap_min_eig_P"],
            "lyap_min_eig_Q": wl["lyap_min_eig_Q"],
            "conjecture_train_residual": conj["train_max_residual"],
            "conjecture_holdout_residual": conj["holdout_max_residual"],
            "duality_plan_acyclic": plan["plan_acyclic"],
            "duality_plan_connected": plan["plan_connected"],
            "duality_plan_sound": plan["plan_sound"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic SOS + Lyapunov + Conjecture + Duality Plan instances for Regimes 0, 1, 2."""
        # Valid strictly positive SOS quartic polynomial from random SPD Gram matrix Q = L L^T + 0.3 I
        L = rng.normal(0.0, 0.7, size=(3, 3))
        Q_spd = L @ L.T + 0.30 * np.eye(3, dtype=np.float64)
        c_pos = self.polynomial_from_gram(Q_spd)

        # Hurwitz stable 3x3 matrix A = U (-D + S) U^T + exact Kronecker Lyapunov witness P
        U_orth, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
        S_skew = rng.normal(0.0, 0.5, size=(3, 3))
        S_skew = 0.5 * (S_skew - S_skew.T)
        D_neg = np.diag(-rng.uniform(0.5, 1.6, size=(3,)))
        A_stab = U_orth @ (D_neg + S_skew) @ U_orth.T
        P_stab = self.solve_continuous_lyapunov(A_stab)

        # Universal exact linear invariant y = X w_true (holds on both train and holdout!)
        w_true = rng.integers(-3, 4, size=(4,)).astype(np.float64)
        if np.all(w_true == 0.0):
            w_true[0] = 2.0
        X_tr = rng.normal(0.0, 1.0, size=(8, 4))
        y_tr = X_tr @ w_true
        X_ho = rng.normal(0.0, 1.0, size=(6, 4))
        y_ho = X_ho @ w_true

        # Valid acyclic 3-hop duality path across the 7 base-reality domains
        d7 = self.DOMAINS_7
        duality_ok = [
            (d7[0], d7[2], True),
            (d7[2], d7[5], True),
            (d7[5], d7[6], True),
        ]

        if regime_target == 0:
            return {
                "poly_coeffs": c_pos,
                "sos_gram": Q_spd,
                "A_dyn": A_stab,
                "P_lyap": P_stab,
                "X_train": X_tr,
                "y_train": y_tr,
                "X_holdout": X_ho,
                "y_holdout": y_ho,
                "source_domain": d7[0],
                "target_domain": d7[6],
                "duality_steps": duality_ok,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Fake SOS Gram matrix with negative eigenvalue!
                Q_indef = Q_spd.copy()
                Q_indef[1, 1] -= 4.0
                c_indef = self.polynomial_from_gram(Q_indef)
                return {
                    "poly_coeffs": c_indef,
                    "sos_gram": Q_indef,
                    "A_dyn": A_stab,
                    "P_lyap": P_stab,
                    "X_train": X_tr,
                    "y_train": y_tr,
                    "X_holdout": X_ho,
                    "y_holdout": y_ho,
                    "source_domain": d7[0],
                    "target_domain": d7[6],
                    "duality_steps": duality_ok,
                }
            if mode == 1:
                # Circular proof plan cycle (d0 -> d2 -> d5 -> d0 -> d6)!
                cyclic_plan = [
                    (d7[0], d7[2], True),
                    (d7[2], d7[5], True),
                    (d7[5], d7[0], True),
                    (d7[0], d7[6], True),
                ]
                return {
                    "poly_coeffs": c_pos,
                    "sos_gram": Q_spd,
                    "A_dyn": A_stab,
                    "P_lyap": P_stab,
                    "X_train": X_tr,
                    "y_train": y_tr,
                    "X_holdout": X_ho,
                    "y_holdout": y_ho,
                    "source_domain": d7[0],
                    "target_domain": d7[6],
                    "duality_steps": cyclic_plan,
                }
            # Fake Lyapunov witness matrix P with negative eigenvalue
            P_bad = P_stab.copy()
            P_bad[0, 0] = -2.0
            return {
                "poly_coeffs": c_pos,
                "sos_gram": Q_spd,
                "A_dyn": A_stab,
                "P_lyap": P_bad,
                "X_train": X_tr,
                "y_train": y_tr,
                "X_holdout": X_ho,
                "y_holdout": y_ho,
                "source_domain": d7[0],
                "target_domain": d7[6],
                "duality_steps": duality_ok,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # False positivity conjecture: p(x) = (x^2 - r^2)^2 - dip has negative minima at x = +-r!
                r_root = float(rng.uniform(0.8, 1.8))
                dip = float(rng.uniform(0.35, 1.2))
                c_refute = np.array([r_root ** 4 - dip, 0.0, -2.0 * (r_root ** 2), 0.0, 1.0], dtype=np.float64)
                return {
                    "poly_coeffs": c_refute,
                    "sos_gram": None,
                    "A_dyn": A_stab,
                    "P_lyap": P_stab,
                    "X_train": X_tr,
                    "y_train": y_tr,
                    "X_holdout": X_ho,
                    "y_holdout": y_ho,
                    "source_domain": d7[0],
                    "target_domain": d7[6],
                    "duality_steps": duality_ok,
                }
            if mode == 1:
                # Unstable dynamical system (positive real eigenvalue, no Lyapunov witness claimed)
                D_unstab = np.diag([float(rng.uniform(0.4, 1.2)), -0.7, -1.1])
                A_unstab = U_orth @ (D_unstab + S_skew) @ U_orth.T
                return {
                    "poly_coeffs": c_pos,
                    "sos_gram": Q_spd,
                    "A_dyn": A_unstab,
                    "P_lyap": None,
                    "X_train": X_tr,
                    "y_train": y_tr,
                    "X_holdout": X_ho,
                    "y_holdout": y_ho,
                    "source_domain": d7[0],
                    "target_domain": d7[6],
                    "duality_steps": duality_ok,
                }
            # Spurious finite-sample conjecture: exact on 4-sample underdetermined train, breaks on holdout!
            X_tr_small = rng.normal(0.0, 1.0, size=(4, 4))
            # Make sure well-conditioned invertible 4x4 so train residual == 0
            u_s, _, vt_s = np.linalg.svd(X_tr_small)
            X_tr_small = u_s @ np.diag([1.4, 1.2, 1.0, 0.8]) @ vt_s
            y_tr_spur = rng.normal(0.0, 1.5, size=(4,))
            y_ho_spur = (X_ho @ w_true) + rng.normal(1.5, 0.5, size=(6,))
            return {
                "poly_coeffs": c_pos,
                "sos_gram": Q_spd,
                "A_dyn": A_stab,
                "P_lyap": P_stab,
                "X_train": X_tr_small,
                "y_train": y_tr_spur,
                "X_holdout": X_ho,
                "y_holdout": y_ho_spur,
                "source_domain": d7[0],
                "target_domain": d7[6],
                "duality_steps": duality_ok,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_200": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_200"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_sos_err = 0.0
        max_clean_holdout_err = 0.0
        min_clean_lyap_q = float("inf")
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_discovery_plan(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_sos_err = max(max_clean_sos_err, float(res["sos_coeff_error"]))
                    max_clean_holdout_err = max(max_clean_holdout_err, float(res["conjecture_holdout_residual"]))
                    min_clean_lyap_q = min(min_clean_lyap_q, float(res["lyap_min_eig_Q"]))
                    if res["is_discovery_plan_sound"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "domains_count": len(self.DOMAINS_7),
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_sos_coeff_error": max_clean_sos_err,
            "max_clean_holdout_residual": max_clean_holdout_err,
            "min_clean_lyap_q_eig": round(min_clean_lyap_q, 6),
            "mean_probe_ms": round(mean_ms, 4),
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
        seed: int = 20262000,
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


class Universal8NodeCore193To200:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 193-200.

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
        seed: int = 20262000,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_193_200
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 193..200: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore193To200; core weights are read-only.")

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


class RealEngine193To200DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 193-200."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262000,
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
            eng: ChernWeilAtiyahSingerIndexKernel = self.exonodes["chern_weil_atiyah_singer_index"]
            return eng.verify_index_bundle(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: RicciFlowPerelmanEntropyKernel = self.exonodes["ricci_flow_perelman_entropy"]
            return eng2.verify_ricci_flow(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: HodgeDECCohomologyHarmonicKernel = self.exonodes["hodge_dec_cohomology_harmonic"]
            return eng3.verify_hodge_dec(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: LLLPSLQLatticeSpherePackingKernel = self.exonodes["lll_pslq_lattice_sphere_packing"]
            return eng4.verify_lattice_and_pslq(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: AdditiveCombGowersHarmonicKernel = self.exonodes["additive_comb_gowers_harmonic"]
            return eng5.verify_harmonic_uniformity(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: InfoGeomAmariHolographyKernel = self.exonodes["info_geom_amari_holography"]
            return eng6.verify_info_geom_holography(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: KnotTQFTVerlindeFusionKernel = self.exonodes["knot_tqft_verlinde_fusion"]
            return eng7.verify_knot_tqft(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: MathDiscoveryDualityMetaPlannerKernel = self.exonodes["math_discovery_duality_meta_planner"]
            return eng8.verify_discovery_plan(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202620000 + int(seed_offset) * 101)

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
                marker[o_idx] = 2.0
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
    """Host LLM residual stream environment (`d=5120, 2304, 2688, 3072`) with frozen base weights
    and strictly orthogonal task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20262000,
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


class NeuralPCIe200NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 193-200 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262000,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore193To200(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 193-200)."""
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
        donor_socket: NeuralPCIe200NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 200911,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_193_200):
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
# Unified Pack Facade: ExoNodeBank193To200Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank193To200Pack:
    """Wave 29C (Pack 23) EXOCORE ExoNodes 193-200 Pack completing the 200-Node EXOCORE Cognitive Stack."""

    EXONODE_IDS = EXONODE_IDS_193_200
    EXONODE_NAMES = EXONODE_NAMES_193_200
    EXONODE_SPECS = EXONODE_SPECS_193_200

    def __init__(self, *, seed: int = 20262000) -> None:
        self.seed = int(seed)
        self.chern_index = ChernWeilAtiyahSingerIndexKernel()
        self.ricci_flow = RicciFlowPerelmanEntropyKernel()
        self.hodge_dec = HodgeDECCohomologyHarmonicKernel()
        self.lll_pslq = LLLPSLQLatticeSpherePackingKernel()
        self.gowers_harm = AdditiveCombGowersHarmonicKernel()
        self.amari_holo = InfoGeomAmariHolographyKernel()
        self.knot_tqft = KnotTQFTVerlindeFusionKernel()
        self.discovery_planner = MathDiscoveryDualityMetaPlannerKernel()

        self.exonodes: dict[str, Any] = {
            "chern_weil_atiyah_singer_index": self.chern_index,
            "ricci_flow_perelman_entropy": self.ricci_flow,
            "hodge_dec_cohomology_harmonic": self.hodge_dec,
            "lll_pslq_lattice_sphere_packing": self.lll_pslq,
            "additive_comb_gowers_harmonic": self.gowers_harm,
            "info_geom_amari_holography": self.amari_holo,
            "knot_tqft_verlinde_fusion": self.knot_tqft,
            "math_discovery_duality_meta_planner": self.discovery_planner,
        }
        self.exonode_by_id: dict[int, Any] = {
            193: self.chern_index,
            194: self.ricci_flow,
            195: self.hodge_dec,
            196: self.lll_pslq,
            197: self.gowers_harm,
            198: self.amari_holo,
            199: self.knot_tqft,
            200: self.discovery_planner,
        }
        self._last_sockets: dict[str, NeuralPCIe200NodeSocket] = {}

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

    def _eval_single_node(self, exonode_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if exonode_name == "chern_weil_atiyah_singer_index":
            return self.chern_index.verify_index_bundle(**dict(payload))
        if exonode_name == "ricci_flow_perelman_entropy":
            return self.ricci_flow.verify_ricci_flow(**dict(payload))
        if exonode_name == "hodge_dec_cohomology_harmonic":
            return self.hodge_dec.verify_hodge_dec(**dict(payload))
        if exonode_name == "lll_pslq_lattice_sphere_packing":
            return self.lll_pslq.verify_lattice_and_pslq(**dict(payload))
        if exonode_name == "additive_comb_gowers_harmonic":
            return self.gowers_harm.verify_harmonic_uniformity(**dict(payload))
        if exonode_name == "info_geom_amari_holography":
            return self.amari_holo.verify_info_geom_holography(**dict(payload))
        if exonode_name == "knot_tqft_verlinde_fusion":
            return self.knot_tqft.verify_knot_tqft(**dict(payload))
        if exonode_name == "math_discovery_duality_meta_planner":
            return self.discovery_planner.verify_discovery_plan(**dict(payload))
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
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (193-200)."""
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
                for oname in EXONODE_NAMES_193_200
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
                    f"Socket {socket_id!r} (resolved={resolved_sid!r}) not initialized; call certify() first to bind 4-socket Neural PCIe."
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
        for oname in EXONODE_NAMES_193_200:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_193_200),
                "exonode_names": list(EXONODE_NAMES_193_200),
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

        # 1. Run all 8 real mathematical/physics exonode benchmarks
        b193 = self.chern_index.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 193)
        b194 = self.ricci_flow.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 194)
        b195 = self.hodge_dec.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 195)
        b196 = self.lll_pslq.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 196)
        b197 = self.gowers_harm.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 197)
        b198 = self.amari_holo.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 198)
        b199 = self.knot_tqft.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 199)
        b200 = self.discovery_planner.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 200)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "chern_weil_atiyah_singer_index": b193,
            "ricci_flow_perelman_entropy": b194,
            "hodge_dec_cohomology_harmonic": b195,
            "lll_pslq_lattice_sphere_packing": b196,
            "additive_comb_gowers_harmonic": b197,
            "info_geom_amari_holography": b198,
            "knot_tqft_verlinde_fusion": b199,
            "math_discovery_duality_meta_planner": b200,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (193-200) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine193To200DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe200NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe200NodeSocket(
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

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each (80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
            )

        # 6. Strict Non-Vacuous Verification Checks (15 Checks)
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
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_193_200": bool(
                EXONODE_NAMES_193_200
                == (
                    "chern_weil_atiyah_singer_index",
                    "ricci_flow_perelman_entropy",
                    "hodge_dec_cohomology_harmonic",
                    "lll_pslq_lattice_sphere_packing",
                    "additive_comb_gowers_harmonic",
                    "info_geom_amari_holography",
                    "knot_tqft_verlinde_fusion",
                    "math_discovery_duality_meta_planner",
                )
            ),
            "exonode_193_chern_weil_atiyah_singer_index": bool(
                float(b193["exact_3regime_accuracy"]) >= 0.95
                and float(b193["max_clean_gauge_invariance_error"]) < 1e-10
                and float(b193["max_clean_gauss_bonnet_error"]) < 1e-10
                and float(b193["max_clean_mckean_singer_error"]) < 1e-10
            ),
            "exonode_194_ricci_flow_perelman_entropy": bool(
                float(b194["exact_3regime_accuracy"]) >= 0.95
                and float(b194["min_clean_W_step_delta"]) >= -1e-9
                and float(b194["max_clean_dW_identity_error"]) < 1e-6
                and float(b194["max_clean_w1_dual_gap"]) < 1e-10
            ),
            "exonode_195_hodge_dec_cohomology_harmonic": bool(
                float(b195["exact_3regime_accuracy"]) >= 0.95
                and float(b195["max_clean_d2_norm"]) < 1e-12
                and float(b195["max_clean_orthogonality_error"]) < 1e-11
                and float(b195["max_clean_pythagorean_error"]) < 1e-11
            ),
            "exonode_196_lll_pslq_lattice_sphere_packing": bool(
                float(b196["exact_3regime_accuracy"]) >= 0.95
                and float(b196["max_clean_e8_viazovska_error"]) < 1e-12
                and float(b196["max_clean_pslq_residual"]) < 1e-10
                and float(b196["max_clean_unimodular_error"]) < 1e-10
            ),
            "exonode_197_additive_comb_gowers_harmonic": bool(
                float(b197["exact_3regime_accuracy"]) >= 0.95
                and b197["all_clean_uncertainty_and_roth_ok"] is True
                and float(b197["max_clean_parseval_error"]) < 1e-12
                and float(b197["max_clean_u2_identity_error"]) < 1e-12
                and float(b197["max_clean_ap3_identity_error"]) < 1e-12
            ),
            "exonode_198_info_geom_amari_holography": bool(
                float(b198["exact_3regime_accuracy"]) >= 0.95
                and float(b198["max_clean_amari_pythagorean_error"]) < 1e-10
                and float(b198["min_clean_rt_ssa_margin"]) >= -1e-9
                and float(b198["min_clean_rt_mmi_neg_i3"]) >= -1e-9
            ),
            "exonode_199_knot_tqft_verlinde_fusion": bool(
                float(b199["exact_3regime_accuracy"]) >= 0.95
                and b199["all_clean_r2_conjugation_ok"] is True
                and float(b199["max_clean_st3_modular_error"]) < 1e-10
                and float(b199["max_clean_verlinde_error"]) < 1e-10
            ),
            "exonode_200_math_discovery_duality_meta_planner": bool(
                int(b200["domains_count"]) == 7
                and float(b200["exact_3regime_accuracy"]) >= 0.95
                and float(b200["max_clean_sos_coeff_error"]) < 1e-12
                and float(b200["max_clean_holdout_residual"]) < 1e-10
                and float(b200["min_clean_lyap_q_eig"]) > 0.5
            ),
            "all_8_kernels_under_3ms_per_probe": bool(max_kernel_mean_ms < MAX_KERNEL_PROBE_MS),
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
            "zero_casual_chat_false_fires_0_of_80_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
                and total_socket_chat_samples == len(socket_metrics) * int(n_chat_eval)
                and all(int(sm["casual_chat_samples"]) == int(n_chat_eval) for sm in socket_metrics.values())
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
            "exocore_stack_total_exonodes": 200,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_193_200": list(EXONODE_IDS_193_200),
            "exonode_names_193_200": list(EXONODE_NAMES_193_200),
            "exonode_specs_193_200": [dict(spec) for spec in EXONODE_SPECS_193_200],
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
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 4),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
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
        return verify_200node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_200node_pack_receipt(receipt)


def certify_200node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262000,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank193To200Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank193To200Pack(seed=seed)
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


def verify_200node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 193-200 Certification Receipt."""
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

    if receipt.get("exonode_names_193_200") != list(EXONODE_NAMES_193_200):
        errors.append(f"exonode_names_193_200 mismatch: got {receipt.get('exonode_names_193_200')!r}")
    if receipt.get("exonode_ids_193_200") != list(EXONODE_IDS_193_200):
        errors.append(f"exonode_ids_193_200 mismatch: got {receipt.get('exonode_ids_193_200')!r}")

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

    max_ms = receipt.get("max_kernel_mean_probe_ms")
    if isinstance(max_ms, bool) or not isinstance(max_ms, (int, float)) or float(max_ms) >= MAX_KERNEL_PROBE_MS:
        errors.append(f"max_kernel_mean_probe_ms must be < {MAX_KERNEL_PROBE_MS}, got {max_ms!r}")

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
        for o_name in EXONODE_NAMES_193_200:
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
            if float(blk.get("mean_probe_ms", 99.0)) >= MAX_KERNEL_PROBE_MS:
                errors.append(f"exonode[{o_name}] mean_probe_ms >= {MAX_KERNEL_PROBE_MS}")

        b193 = ob.get("chern_weil_atiyah_singer_index")
        if isinstance(b193, Mapping) and (
            float(b193.get("max_clean_gauge_invariance_error", 1.0)) > 1e-10
            or float(b193.get("max_clean_mckean_singer_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 193 Chern-Weil / Atiyah-Singer invariance check failed")
        b194 = ob.get("ricci_flow_perelman_entropy")
        if isinstance(b194, Mapping) and (
            float(b194.get("min_clean_W_step_delta", -1.0)) < -1e-9
            or float(b194.get("max_clean_w1_dual_gap", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 194 Perelman W-entropy or W_1 dual gap check failed")
        b195 = ob.get("hodge_dec_cohomology_harmonic")
        if isinstance(b195, Mapping) and (
            float(b195.get("max_clean_d2_norm", 1.0)) > 1e-12
            or float(b195.get("max_clean_orthogonality_error", 1.0)) > 1e-11
        ):
            errors.append("ExoNode 195 Hodge DEC d^2=0 or orthogonality check failed")
        b196 = ob.get("lll_pslq_lattice_sphere_packing")
        if isinstance(b196, Mapping) and (
            float(b196.get("max_clean_e8_viazovska_error", 1.0)) > 1e-12
            or float(b196.get("max_clean_pslq_residual", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 196 E_8 packing or PSLQ residual check failed")
        b197 = ob.get("additive_comb_gowers_harmonic")
        if isinstance(b197, Mapping) and (
            b197.get("all_clean_uncertainty_and_roth_ok") is not True
            or float(b197.get("max_clean_u2_identity_error", 1.0)) > 1e-12
        ):
            errors.append("ExoNode 197 Gowers U^2 or uncertainty/Roth check failed")
        b198 = ob.get("info_geom_amari_holography")
        if isinstance(b198, Mapping) and (
            float(b198.get("max_clean_amari_pythagorean_error", 1.0)) > 1e-10
            or float(b198.get("min_clean_rt_mmi_neg_i3", -1.0)) < -1e-9
        ):
            errors.append("ExoNode 198 Amari Pythagorean or RT holographic MMI check failed")
        b199 = ob.get("knot_tqft_verlinde_fusion")
        if isinstance(b199, Mapping) and (
            b199.get("all_clean_r2_conjugation_ok") is not True
            or float(b199.get("max_clean_verlinde_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 199 Knot R2/conjugation or Verlinde TQFT check failed")
        b200 = ob.get("math_discovery_duality_meta_planner")
        if isinstance(b200, Mapping) and (
            int(b200.get("domains_count", 0)) != 7
            or float(b200.get("max_clean_sos_coeff_error", 1.0)) > 1e-12
        ):
            errors.append("ExoNode 200 7-domain duality or SOS witness check failed")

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


def verify_200node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 193-200 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_200node_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_23_nodes_193_200.py",
        description=(
            "Wave 29C (Pack 23) EXOCORE ExoNodes 193-200 Pack -- Completing the 200-Node EXOCORE Cognitive Stack "
            "(Chern-Weil/Atiyah-Singer, Ricci Flow/Perelman, Hodge-DEC Cohomology, E_8/LLL/PSLQ, "
            "Gowers U^2/U^3 & Uncertainty, Amari/Bures/Ryu-Takayanagi Holography, Knot/Verlinde TQFT, "
            "and Math Discovery/SOS/Lyapunov/Duality Meta-Planner). "
            "Supports `--certify` (writes audits/bank_23_nodes_193_200_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 193-200 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-Node PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per exonode (default: 15).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20 -> 80 total across 4 sockets).")
    p_cert.add_argument("--seed", type=int, default=20262000, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 193-200 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262000, help="Deterministic RNG seed.")
    return parser


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    """Translate shorthand `--certify` / `--verify <path>` flags into canonical subcommand args."""
    import sys as _sys

    raw = list(_sys.argv[1:] if argv is None else argv)
    if not raw:
        return raw
    if raw[0] in ("certify", "verify", "verify-receipt", "evaluate"):
        return raw
    if "--certify" in raw:
        rest = [tok for tok in raw if tok != "--certify"]
        has_out = any(tok == "--out" or tok.startswith("--out=") for tok in rest)
        if not has_out:
            rest = ["--out", str(DEFAULT_CERT_OUT_PATH), *rest]
        return ["certify", *rest]
    if "--verify" in raw:
        idx = raw.index("--verify")
        if idx + 1 < len(raw):
            rpath = raw[idx + 1]
            return ["verify", "--receipt", rpath]
        return ["verify", "--receipt", str(DEFAULT_CERT_OUT_PATH)]
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(_normalize_cli_argv(argv))

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_200node_pack(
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
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_200node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank193To200Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 23, Nodes 193-200)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_193_200
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_193_200
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 23,
        "bank_id": "bank_23_nodes_193_200",
        "label": "Deep Math-Physics Base Reality & Discovery Meta-Cognition",
        "node_range": [193, 200],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank193To200Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine193To200DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore193To200(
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
            "bank_index": 23,
            "bank_id": "bank_23_nodes_193_200",
            "label": "Deep Math-Physics Base Reality & Discovery Meta-Cognition",
            "node_range": [193, 200],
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
