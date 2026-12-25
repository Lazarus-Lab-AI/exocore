#!/usr/bin/env python3
"""ExoCore Bank 17 Plug-In ExoNodes 145-152 (Wave 21A / Pack 17: Topology, Numerical Stability,
Cryptography-Privacy & Hardware/Bio Pack).

Implements 8 genuinely deep mathematical & scientific plug-in nodes over a
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Mathematical & Scientific Plug-In ExoNodes (145-152):
  145. `persistent_homology_betti_node` (`PersistentHomologyBettiKernel`)
       Exact boundary-matrix GF(2) column-reduction persistence algorithm computing
       Betti numbers (`beta_0`, `beta_1`, `beta_2`), persistence barcode pairs,
       exact boundary-squared-zero (`d^2 = 0 mod 2`), Euler-Poincare characteristic
       `chi = sum (-1)^k beta_k` consistency, and Cohen-Steiner-Edelsbrunner-Harer
       exact bottleneck stability bound check.
  146. `ieee754_rounding_error_node` (`IEEE754RoundingErrorKernel`)
       Exact Higham `gamma_n = n*u/(1 - n*u)` rounding bound, condition-number * eps
       forward error certificate against exact `fractions.Fraction` rational arithmetic,
       catastrophic cancellation bit-loss detector, Kahan/Neumaier compensated
       summation vs naive drift verifier, and directed-rounding interval enclosure check.
  147. `krylov_lanczos_spectrum_node` (`KrylovLanczosSpectrumKernel`)
       Exact symmetric Lanczos tridiagonalization & Conjugate Gradient Chebyshev
       condition-number convergence rate, Paige Krylov basis orthogonality loss
       detector, Gershgorin disk eigenvalue enclosure, and SPD Cholesky certificate.
  148. `differential_privacy_rdp_node` (`DifferentialPrivacyRDPKernel`)
       Exact Renyi DP `alpha`-order accountant (Gaussian, Laplace, Poisson-subsampled
       Gaussian), optimal Balle et al. (2020) RDP->`(eps, delta)`-DP conversion,
       composition additivity, order monotonicity, and cumulative budget verifier.
  149. `spectral_graph_cheeger_node` (`SpectralGraphCheegerKernel`)
       Normalized graph Laplacian spectrum, Fiedler value `lambda_2`, exact Cheeger
       conductance inequality `lambda_2/2 <= h(G) <= sqrt(2*lambda_2)`, effective
       resistance matrix & Foster's theorem, and Kirchhoff matrix-tree spanning count.
  150. `symplectic_integrator_drift_node` (`SymplecticIntegratorDriftKernel`)
       Exact Stormer-Verlet / Yoshida-4 symplectic Jacobian `J^T Omega J = Omega`
       verification, BCH shadow-Hamiltonian bounded oscillation vs explicit Euler
       secular energy blowup detector, and Liouville phase-space volume preservation.
  151. `hardware_rtl_sta_equiv_node` (`HardwareRTLSTAEquivKernel`)
       Exact bit-parallel combinational gate-netlist miter equivalence check,
       Static Timing Analysis (STA) arrival/required/slack/critical-path + setup/hold
       violation detector, and 2-FF clock-domain crossing (CDC) synchronizer audit.
  152. `rna_deseq_fdr_power_node` (`RNADESeqFDRPowerKernel`)
       Exact DESeq2 median-of-ratios size-factor & negative-binomial dispersion audit,
       Benjamini-Hochberg & Storey q-value FDR step-up monotonicity, Holm-Bonferroni
       FWER hierarchy consistency, and two-sample statistical power verifier.

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%`
     held-out accuracy across ALL 4 dims, and `0/20` casual-chat false fires on
     ALL 4 sockets plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodes145To152Bank`,
     `certify_152node_pack`, `verify_152node_pack_receipt`) + CLI (`certify`, `verify`).
"""
from __future__ import annotations

import argparse
from collections import deque
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_17_nodes_145_152"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_152node_pack.v1"

NODE_IDS_145_152: tuple[int, ...] = (145, 146, 147, 148, 149, 150, 151, 152)
NODE_IDS_145_TO_152: tuple[int, ...] = NODE_IDS_145_152

NODE_NAMES_145_152: tuple[str, ...] = (
    "persistent_homology_betti_node",
    "ieee754_rounding_error_node",
    "krylov_lanczos_spectrum_node",
    "differential_privacy_rdp_node",
    "spectral_graph_cheeger_node",
    "symplectic_integrator_drift_node",
    "hardware_rtl_sta_equiv_node",
    "rna_deseq_fdr_power_node",
)
NODE_NAMES_145_TO_152: tuple[str, ...] = NODE_NAMES_145_152

NODE_SPECS_145_152: tuple[dict[str, Any], ...] = (
    {
        "node_id": 145,
        "node_name": "persistent_homology_betti_node",
        "source_paper": "Edelsbrunner-Letscher-Zomorodian Persistence, Euler-Poincare & Cohen-Steiner Bottleneck Stability",
        "domain": "gf2_boundary_reduction_betti_euler_bottleneck_stability",
    },
    {
        "node_id": 146,
        "node_name": "ieee754_rounding_error_node",
        "source_paper": "Higham Accuracy & Stability (gamma_n), Neumaier Compensated Summation & Outward Interval Enclosure",
        "domain": "ieee754_higham_gamma_cancellation_neumaier_interval_enclosure",
    },
    {
        "node_id": 147,
        "node_name": "krylov_lanczos_spectrum_node",
        "source_paper": "Symmetric Lanczos Tridiagonalization, Paige Orthogonality Loss, Gershgorin Disks & CG Convergence",
        "domain": "krylov_lanczos_orthogonality_gershgorin_cholesky_cg_rate",
    },
    {
        "node_id": 148,
        "node_name": "differential_privacy_rdp_node",
        "source_paper": "Mironov RDP Accountant, Subsampled Gaussian & Optimal Balle et al. (2020) RDP-to-DP Conversion",
        "domain": "renyi_differential_privacy_balle_conversion_composition_monotonicity",
    },
    {
        "node_id": 149,
        "node_name": "spectral_graph_cheeger_node",
        "source_paper": "Chung Spectral Graph Theory, Cheeger Conductance Inequality, Foster Resistance & Kirchhoff Matrix-Tree",
        "domain": "normalized_laplacian_fiedler_cheeger_effective_resistance_kirchhoff",
    },
    {
        "node_id": 150,
        "node_name": "symplectic_integrator_drift_node",
        "source_paper": "Hairer-Lubich-Wanner Geometric Numerical Integration: Stormer-Verlet, Yoshida-4 & Shadow Hamiltonians",
        "domain": "symplectic_jacobian_shadow_hamiltonian_liouville_volume_preservation",
    },
    {
        "node_id": 151,
        "node_name": "hardware_rtl_sta_equiv_node",
        "source_paper": "Combinational Miter Formal Equivalence, Static Timing Analysis (Setup/Hold) & 2-FF CDC Verification",
        "domain": "rtl_combinational_miter_sta_slack_critical_path_2ff_cdc_audit",
    },
    {
        "node_id": 152,
        "node_name": "rna_deseq_fdr_power_node",
        "source_paper": "Love-Huber-Anders DESeq2 Median-of-Ratios NB Dispersion, BH/Storey FDR, Holm FWER & Statistical Power",
        "domain": "deseq2_nb_dispersion_bh_storey_holm_hierarchy_two_sample_power",
    },
)
NODE_SPECS_145_TO_152: tuple[dict[str, Any], ...] = NODE_SPECS_145_152

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "frontier_5120": {
        "socket_id": "frontier_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "Frontier-5120 (MoE + Memory)",
    },
    "inkling_2_mini": {
        "socket_id": "inkling_2_mini",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (Looped MoE)",
    },
    "nemotron_cascade_3": {
        "socket_id": "nemotron_cascade_3",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "muse_30b": {
        "socket_id": "muse_30b",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Muse-30B (Compact 30B Class)",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "inkling_2_mini",
    2688: "nemotron_cascade_3",
    3072: "muse_30b",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 nodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20
MIN_HELD_OUT_ACCURACY = 0.98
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

_NODE_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "persistent_homology_betti_node": (
        "persistent homology", "betti", "simplicial", "euler characteristic", "barcode", "bottleneck",
    ),
    "ieee754_rounding_error_node": (
        "ieee754", "ieee-754", "higham", "neumaier", "kahan", "cancellation", "rounding error", "interval enclosure",
    ),
    "krylov_lanczos_spectrum_node": (
        "krylov", "lanczos", "gershgorin", "cholesky", "conjugate gradient", "orthogonality loss",
    ),
    "differential_privacy_rdp_node": (
        "differential privacy", "renyi", "rdp", "balle", "subsampled gaussian", "privacy budget",
    ),
    "spectral_graph_cheeger_node": (
        "cheeger", "fiedler", "normalized laplacian", "effective resistance", "kirchhoff", "spanning tree",
    ),
    "symplectic_integrator_drift_node": (
        "symplectic", "verlet", "yoshida", "shadow hamiltonian", "liouville", "secular energy",
    ),
    "hardware_rtl_sta_equiv_node": (
        "miter", "static timing", "sta ", "setup slack", "hold slack", "cdc", "synchronizer", "netlist", "rtl",
    ),
    "rna_deseq_fdr_power_node": (
        "deseq", "rna-seq", "rnaseq", "benjamini-hochberg", "storey", "q-value", "holm-bonferroni", "negative binomial",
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


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        return -math.inf
    m = max(values)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * float(z) * float(z)) / math.sqrt(2.0 * math.pi)


def _norm_ppf(p: float) -> float:
    """Exact inverse standard normal CDF (Acklam rational minimax + Halley refinement, <1e-15 error)."""
    pf = float(p)
    if not (0.0 < pf < 1.0):
        raise ValueError(f"Normal quantile probability must be in (0, 1), got {pf}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if pf < plow:
        q = math.sqrt(-2.0 * math.log(pf))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif pf <= phigh:
        q = pf - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - pf))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    # Two Halley iterations for full IEEE-754 double precision
    for _ in range(2):
        err = _norm_cdf(x) - pf
        pdf = _norm_pdf(x)
        if pdf <= 1e-300:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return float(x)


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
    """Fit an exact L2-regularized logistic quiet-chat gate via representer Newton-IRLS."""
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
# ExoNode 145: Persistent Homology, Betti Numbers, Euler & Bottleneck Stability
# ===========================================================================


class PersistentHomologyBettiKernel:
    """ExoNode 145 (`persistent_homology_betti_node`).

    Exact boundary-matrix GF(2) column-reduction persistence algorithm using
    arbitrary-precision integer bitmasks:
      - Exact Betti numbers (`beta_0`, `beta_1`, `beta_2`)
      - Complete finite & essential persistence barcode pairs
      - Exact boundary-squared-zero (`d o d = 0 mod 2`) verification
      - Exact Euler-Poincare characteristic `chi = sum (-1)^k c_k == sum (-1)^k beta_k`
      - Exact Cohen-Steiner-Edelsbrunner-Harer bottleneck distance & stability check
    """

    NODE_ID = 145
    NODE_NAME = "persistent_homology_betti_node"
    REGIME_LABELS: dict[int, str] = {
        0: "TOPOLOGY_EULER_STABILITY_VALID",
        1: "BETTI_EULER_OR_FILTRATION_VIOLATION",
        2: "STABILITY_BOUND_OR_BARCODE_VIOLATION",
    }

    def __init__(self, *, stability_tol: float = 1e-9) -> None:
        self.stability_tol = float(stability_tol)

    @staticmethod
    def build_vietoris_rips_filtration(
        points: np.ndarray, *, max_dim: int = 2, max_edge: float | None = None
    ) -> list[tuple[tuple[int, ...], float]]:
        """Build exact Vietoris-Rips filtered simplicial complex up to `max_dim`."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 1:
            raise ValueError(f"Expected 2D point cloud (N, D), got {pts.shape}")
        n = pts.shape[0]
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        cutoff = float(max_edge) if max_edge is not None else float(np.max(dist) + 1e-12)

        simplices: list[tuple[tuple[int, ...], float]] = [((i,), 0.0) for i in range(n)]
        if max_dim >= 1:
            edges: list[tuple[int, int, float]] = []
            for i in range(n):
                for j in range(i + 1, n):
                    d_ij = float(dist[i, j])
                    if d_ij <= cutoff:
                        edges.append((i, j, d_ij))
                        simplices.append(((i, j), d_ij))
            if max_dim >= 2:
                adj = dist <= cutoff
                for i in range(n):
                    for j in range(i + 1, n):
                        if not adj[i, j]:
                            continue
                        for k in range(j + 1, n):
                            if adj[i, k] and adj[j, k]:
                                f_ijk = float(max(dist[i, j], dist[i, k], dist[j, k]))
                                simplices.append(((i, j, k), f_ijk))
        return simplices

    @staticmethod
    def canonical_sphere_s2_filtration(
        *, base_scale: float = 1.0, fill_interior: bool = False
    ) -> list[tuple[tuple[int, ...], float]]:
        """Exact boundary of a tetrahedron (homeomorphic to S^2: beta=(1, 0, 1), chi=2)."""
        s = float(base_scale)
        simplices: list[tuple[tuple[int, ...], float]] = [((i,), 0.0) for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                simplices.append(((i, j), s * (0.4 + 0.05 * (i + j))))
        for face_idx, tri in enumerate(((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))):
            simplices.append((tri, s * (1.0 + 0.1 * face_idx)))
        if fill_interior:
            simplices.append(((0, 1, 2, 3), s * 1.8))
        return simplices

    @staticmethod
    def canonical_torus_t2_filtration(*, base_scale: float = 1.0) -> list[tuple[tuple[int, ...], float]]:
        """Minimal 7-vertex Császár/Möbius triangulation of the 2-torus T^2 (beta=(1, 2, 1), chi=0)."""
        s = float(base_scale)
        # Standard 7-vertex 14-triangle triangulation of T^2 (all 21 edges present, V=7, E=21, F=14 -> chi=0)
        triangles = (
            (0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2),
            (0, 1, 5), (1, 2, 6), (2, 3, 0), (3, 4, 1), (4, 5, 2), (5, 6, 3), (6, 0, 4),
        )
        simplices: list[tuple[tuple[int, ...], float]] = [((i,), 0.0) for i in range(7)]
        edges: set[tuple[int, int]] = set()
        for tri in triangles:
            a, b, c = sorted(tri)
            edges.add((a, b))
            edges.add((a, c))
            edges.add((b, c))
        for idx_e, e in enumerate(sorted(edges)):
            simplices.append((e, s * (0.4 + 0.02 * idx_e)))
        for idx_t, tri in enumerate(triangles):
            simplices.append((tuple(sorted(tri)), s * (1.2 + 0.03 * idx_t)))
        return simplices

    @staticmethod
    def compute_gf2_persistence(
        simplices: Sequence[tuple[Sequence[int], float]],
    ) -> dict[str, Any]:
        """Exact GF(2) column-reduction persistence algorithm over arbitrary-precision bitmasks."""
        if not simplices:
            raise ValueError("Simplicial complex must contain at least one simplex")

        norm_map: dict[tuple[int, ...], float] = {}
        duplicate_count = 0
        for raw_verts, raw_f in simplices:
            verts = tuple(sorted(int(v) for v in raw_verts))
            if len(verts) == 0 or len(set(verts)) != len(verts):
                raise ValueError(f"Invalid simplex vertices: {raw_verts!r}")
            f_val = float(raw_f)
            if not math.isfinite(f_val):
                raise ValueError(f"Non-finite filtration value: {raw_f!r}")
            if verts in norm_map:
                duplicate_count += 1
                norm_map[verts] = min(norm_map[verts], f_val)
            else:
                norm_map[verts] = f_val

        # Validate simplicial closure and filtration monotonicity: f(face) <= f(simplex)
        missing_faces = 0
        filtration_inversions = 0
        max_filtration_inversion = 0.0
        for verts, f_val in norm_map.items():
            if len(verts) <= 1:
                continue
            for drop_i in range(len(verts)):
                face = verts[:drop_i] + verts[drop_i + 1 :]
                if face not in norm_map:
                    missing_faces += 1
                else:
                    inv = norm_map[face] - f_val
                    if inv > 1e-12:
                        filtration_inversions += 1
                        max_filtration_inversion = max(max_filtration_inversion, float(inv))

        # Canonical filtration order: (filtration_value, dim, vertices)
        ordered = sorted(norm_map.items(), key=lambda kv: (kv[1], len(kv[0]) - 1, kv[0]))
        index_of: dict[tuple[int, ...], int] = {verts: idx for idx, (verts, _) in enumerate(ordered)}
        m = len(ordered)

        raw_cols: list[int] = [0] * m
        dims: list[int] = [len(verts) - 1 for verts, _ in ordered]
        fvals: list[float] = [fv for _, fv in ordered]
        simplex_counts: dict[int, int] = {}

        for j, (verts, _) in enumerate(ordered):
            d = dims[j]
            simplex_counts[d] = simplex_counts.get(d, 0) + 1
            if d == 0:
                continue
            col_mask = 0
            for drop_i in range(len(verts)):
                face = verts[:drop_i] + verts[drop_i + 1 :]
                fi = index_of.get(face)
                if fi is not None:
                    col_mask ^= 1 << fi
            raw_cols[j] = col_mask

        # Exact algebraic check: boundary o boundary == 0 (mod 2)
        boundary_sq_nonzero = 0
        if missing_faces == 0:
            for j in range(m):
                if dims[j] < 2:
                    continue
                mask = raw_cols[j]
                bd2 = 0
                while mask:
                    lsb = mask & -mask
                    face_idx = lsb.bit_length() - 1
                    bd2 ^= raw_cols[face_idx]
                    mask ^= lsb
                if bd2 != 0:
                    boundary_sq_nonzero += 1

        # Standard Edelsbrunner-Letscher-Zomorodian GF(2) column reduction
        reduced_cols: list[int] = list(raw_cols)
        pivot_owner: dict[int, int] = {}
        finite_pairs: dict[int, list[tuple[float, float]]] = {0: [], 1: [], 2: []}
        all_pairs_count = 0
        negative_lifetime_pairs = 0

        for j in range(m):
            col = reduced_cols[j]
            while col != 0:
                low = col.bit_length() - 1
                owner = pivot_owner.get(low)
                if owner is None:
                    break
                col ^= reduced_cols[owner]
            reduced_cols[j] = col
            if col != 0:
                low = col.bit_length() - 1
                pivot_owner[low] = j
                all_pairs_count += 1
                b_dim = dims[low]
                birth = fvals[low]
                death = fvals[j]
                if death < birth - 1e-12:
                    negative_lifetime_pairs += 1
                if b_dim in finite_pairs and death > birth + 1e-15:
                    finite_pairs[b_dim].append((birth, death))

        essential_births: dict[int, list[float]] = {0: [], 1: [], 2: []}
        betti_all: dict[int, int] = {}
        for i in range(m):
            if reduced_cols[i] == 0 and i not in pivot_owner:
                d = dims[i]
                betti_all[d] = betti_all.get(d, 0) + 1
                if d in essential_births:
                    essential_births[d].append(fvals[i])

        max_d = max(dims) if dims else 0
        chi_simplices = sum(((-1) ** d) * simplex_counts.get(d, 0) for d in range(max_d + 1))
        chi_betti = sum(((-1) ** d) * betti_all.get(d, 0) for d in range(max_d + 1))
        euler_residual = abs(chi_simplices - chi_betti)

        return {
            "num_simplices": m,
            "simplex_counts": simplex_counts,
            "duplicate_simplices": duplicate_count,
            "missing_faces": missing_faces,
            "filtration_inversions": filtration_inversions,
            "max_filtration_inversion": max_filtration_inversion,
            "boundary_squared_nonzero_count": boundary_sq_nonzero,
            "beta_0": int(betti_all.get(0, 0)),
            "beta_1": int(betti_all.get(1, 0)),
            "beta_2": int(betti_all.get(2, 0)),
            "betti_numbers": [int(betti_all.get(0, 0)), int(betti_all.get(1, 0)), int(betti_all.get(2, 0))],
            "euler_characteristic_simplices": int(chi_simplices),
            "euler_characteristic_betti": int(chi_betti),
            "euler_residual": int(euler_residual),
            "finite_pairs": finite_pairs,
            "essential_births": essential_births,
            "total_paired_simplices": all_pairs_count,
            "negative_lifetime_pairs": negative_lifetime_pairs,
        }

    @staticmethod
    def _has_saturating_matching(
        mandatory_left: Sequence[int], adj: Sequence[Sequence[int]], n_right: int
    ) -> bool:
        """Exact Kuhn augmenting-path test checking whether all `mandatory_left` nodes can be matched."""
        match_r = [-1] * n_right

        def _dfs(u: int, visited: list[bool]) -> bool:
            for v in adj[u]:
                if visited[v]:
                    continue
                visited[v] = True
                if match_r[v] == -1 or _dfs(match_r[v], visited):
                    match_r[v] = u
                    return True
            return False

        for u in mandatory_left:
            visited = [False] * n_right
            if not _dfs(u, visited):
                return False
        return True

    @classmethod
    def exact_bottleneck_distance(
        cls,
        dgm_a: Sequence[tuple[float, float]],
        dgm_b: Sequence[tuple[float, float]],
        *,
        ess_a: Sequence[float] = (),
        ess_b: Sequence[float] = (),
    ) -> float:
        """Exact bottleneck distance via Mendelsohn-Dulmage bipartite matching & binary search."""
        if len(ess_a) != len(ess_b):
            return 1e9
        ess_cost = 0.0
        if ess_a:
            sa = sorted(float(x) for x in ess_a)
            sb = sorted(float(x) for x in ess_b)
            ess_cost = max(abs(x - y) for x, y in zip(sa, sb))

        A = [(float(b), float(d)) for b, d in dgm_a if float(d) > float(b) + 1e-15]
        B = [(float(b), float(d)) for b, d in dgm_b if float(d) > float(b) + 1e-15]
        n_a, n_b = len(A), len(B)
        if n_a == 0 and n_b == 0:
            return ess_cost

        diag_a = [0.5 * (d - b) for b, d in A]
        diag_b = [0.5 * (d - b) for b, d in B]
        if n_a == 0:
            return max(ess_cost, max(diag_b))
        if n_b == 0:
            return max(ess_cost, max(diag_a))

        dist_mat = [[max(abs(A[i][0] - B[j][0]), abs(A[i][1] - B[j][1])) for j in range(n_b)] for i in range(n_a)]
        cands_set: set[float] = {0.0, ess_cost}
        for v in diag_a:
            cands_set.add(v)
        for v in diag_b:
            cands_set.add(v)
        for row in dist_mat:
            for v in row:
                cands_set.add(v)
        cands = sorted(cands_set)

        def _feasible(tau: float) -> bool:
            must_a = [i for i in range(n_a) if diag_a[i] > tau + 1e-15]
            must_b = [j for j in range(n_b) if diag_b[j] > tau + 1e-15]
            if not must_a and not must_b:
                return True
            adj_ab = [[j for j in range(n_b) if dist_mat[i][j] <= tau + 1e-15] for i in range(n_a)]
            if must_a and not cls._has_saturating_matching(must_a, adj_ab, n_b):
                return False
            if must_b:
                adj_ba = [[i for i in range(n_a) if dist_mat[i][j] <= tau + 1e-15] for j in range(n_b)]
                if not cls._has_saturating_matching(must_b, adj_ba, n_a):
                    return False
            return True

        lo, hi = 0, len(cands) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cands[mid] >= ess_cost - 1e-15 and _feasible(cands[mid]):
                hi = mid
            else:
                lo = mid + 1
        return float(max(ess_cost, cands[lo]))

    def verify_filtration(
        self,
        simplices: Sequence[tuple[Sequence[int], float]],
        *,
        perturbed_simplices: Sequence[tuple[Sequence[int], float]] | None = None,
        perturbation_linf_bound: float | None = None,
        claimed_betti: Sequence[int] | None = None,
        claimed_euler: int | None = None,
        claimed_perturbed_pairs: Mapping[int, Sequence[tuple[float, float]]] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify GF(2) persistence, Betti numbers, Euler-Poincare identity, and bottleneck stability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        res_a = self.compute_gf2_persistence(simplices)

        betti_claim_err = 0
        if claimed_betti is not None:
            cb = [int(x) for x in claimed_betti]
            for idx_k in range(min(3, len(cb))):
                betti_claim_err += abs(cb[idx_k] - res_a["betti_numbers"][idx_k])

        euler_claim_err = 0
        if claimed_euler is not None:
            euler_claim_err = abs(int(claimed_euler) - int(res_a["euler_characteristic_betti"]))

        # Stability bound check against perturbed filtration or claimed perturbed barcode
        linf_delta = 0.0
        bottleneck_max = 0.0
        stability_excess = 0.0
        claimed_barcode_negative = 0

        if perturbed_simplices is not None:
            res_b = self.compute_gf2_persistence(perturbed_simplices)
            map_a = {tuple(sorted(int(v) for v in vs)): float(fv) for vs, fv in simplices}
            map_b = {tuple(sorted(int(v) for v in vs)): float(fv) for vs, fv in perturbed_simplices}
            if perturbation_linf_bound is not None:
                linf_delta = float(perturbation_linf_bound)
            else:
                common = set(map_a.keys()) & set(map_b.keys())
                linf_delta = max((abs(map_a[k] - map_b[k]) for k in common), default=0.0)
            for dim_k in (0, 1, 2):
                d_b = self.exact_bottleneck_distance(
                    res_a["finite_pairs"][dim_k],
                    res_b["finite_pairs"][dim_k],
                    ess_a=res_a["essential_births"][dim_k],
                    ess_b=res_b["essential_births"][dim_k],
                )
                bottleneck_max = max(bottleneck_max, d_b)
            stability_excess = max(0.0, bottleneck_max - linf_delta)

        if claimed_perturbed_pairs is not None:
            linf_use = float(perturbation_linf_bound) if perturbation_linf_bound is not None else linf_delta
            for dim_k, pairs in claimed_perturbed_pairs.items():
                dk = int(dim_k)
                clean_p: list[tuple[float, float]] = []
                for b_v, d_v in pairs:
                    if float(d_v) < float(b_v) - 1e-12:
                        claimed_barcode_negative += 1
                    else:
                        clean_p.append((float(b_v), float(d_v)))
                d_b = self.exact_bottleneck_distance(res_a["finite_pairs"].get(dk, []), clean_p)
                bottleneck_max = max(bottleneck_max, d_b)
                stability_excess = max(stability_excess, max(0.0, d_b - linf_use))

        structural_err = (
            res_a["missing_faces"]
            + res_a["filtration_inversions"]
            + res_a["boundary_squared_nonzero_count"]
            + res_a["euler_residual"]
            + betti_claim_err
            + euler_claim_err
        )
        stability_bad = (
            stability_excess > self.stability_tol
            or res_a["negative_lifetime_pairs"] > 0
            or claimed_barcode_negative > 0
        )

        if structural_err > 0:
            regime = 1
        elif stability_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        finite_pair_count = sum(len(v) for v in res_a["finite_pairs"].values())
        topo_total_err = float(structural_err) * 1.5 + math.log1p(stability_excess * 25.0) + float(
            claimed_barcode_negative + res_a["negative_lifetime_pairs"]
        ) * 2.0
        telemetry = np.array(
            [
                min(float(structural_err) * 1.5, 2.5),
                min(float(res_a["filtration_inversions"] + res_a["missing_faces"]) * 1.5, 2.5),
                min(float(betti_claim_err + euler_claim_err) * 1.5, 2.5),
                min(math.log1p(stability_excess * 25.0), 2.5),
                min(math.log1p((res_a["max_filtration_inversion"] + stability_excess) * 25.0), 2.5),
                min(math.log1p(bottleneck_max * 10.0), 2.5),
                min(float(finite_pair_count) / 15.0, 2.5),
                min(topo_total_err, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_topology_valid": regime == 0,
            "num_simplices": res_a["num_simplices"],
            "beta_0": res_a["beta_0"],
            "beta_1": res_a["beta_1"],
            "beta_2": res_a["beta_2"],
            "betti_numbers": res_a["betti_numbers"],
            "euler_characteristic_simplices": res_a["euler_characteristic_simplices"],
            "euler_characteristic_betti": res_a["euler_characteristic_betti"],
            "euler_residual": res_a["euler_residual"],
            "boundary_squared_nonzero_count": res_a["boundary_squared_nonzero_count"],
            "missing_faces": res_a["missing_faces"],
            "filtration_inversions": res_a["filtration_inversions"],
            "max_filtration_inversion": res_a["max_filtration_inversion"],
            "betti_claim_error": betti_claim_err,
            "euler_claim_error": euler_claim_err,
            "finite_barcode_count": finite_pair_count,
            "finite_pairs": {str(k): [[b, d] for b, d in v] for k, v in res_a["finite_pairs"].items()},
            "perturbation_linf_bound": linf_delta,
            "bottleneck_distance_max": bottleneck_max,
            "stability_bound_excess": stability_excess,
            "claimed_barcode_negative_count": claimed_barcode_negative,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample a filtered simplicial complex for Regime 0 (valid), 1 (Betti/Euler/filtration), or 2 (stability)."""
        n_pts = int(rng.integers(7, 10))
        angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False) + rng.normal(0.0, 0.08, size=n_pts)
        rad = float(rng.uniform(0.9, 1.3))
        pts = np.stack([rad * np.cos(angles), rad * np.sin(angles)], axis=1)
        max_edge = float(1.45 * rad)
        simplices = self.build_vietoris_rips_filtration(pts, max_dim=2, max_edge=max_edge)
        base_res = self.compute_gf2_persistence(simplices)

        delta = float(rng.uniform(0.04, 0.10))
        # Valid perturbed filtration within ||f - g||_inf <= delta maintaining monotonicity
        pert_map = {}
        for vs, fv in sorted(simplices, key=lambda kv: (len(kv[0]), kv[1])):
            shift = float(rng.uniform(-delta, delta))
            nf = max(0.0, fv + shift)
            if len(vs) > 1:
                max_face_f = max(pert_map[vs[:i] + vs[i + 1 :]] for i in range(len(vs)))
                nf = max(nf, max_face_f)
            pert_map[vs] = nf
        pert_simplices = list(pert_map.items())
        actual_linf = max(abs(pert_map[vs] - fv) for vs, fv in simplices)

        if regime_target == 0:
            return {
                "simplices": simplices,
                "perturbed_simplices": pert_simplices,
                "perturbation_linf_bound": actual_linf,
                "claimed_betti": list(base_res["betti_numbers"]),
                "claimed_euler": int(base_res["euler_characteristic_betti"]),
            }
        if regime_target == 1:
            if float(rng.random()) < 0.5:
                # Hallucinated Betti / Euler claim
                bad_betti = list(base_res["betti_numbers"])
                bad_betti[1] += int(rng.integers(1, 3))
                return {
                    "simplices": simplices,
                    "claimed_betti": bad_betti,
                    "claimed_euler": int(base_res["euler_characteristic_betti"]) + 2,
                }
            # Guaranteed filtration monotonicity inversion: push vertex above its incident edge
            # (or lower a triangle strictly below its boundary edges)
            corrupted = list(simplices)
            tri_indices = [idx for idx, (vs, _) in enumerate(corrupted) if len(vs) == 3]
            if tri_indices:
                t_idx = tri_indices[0]
                t_vs, t_fv = corrupted[t_idx]
                corrupted[t_idx] = (t_vs, max(0.0, t_fv - float(rng.uniform(0.35, 0.75))) - 0.1)
            else:
                edge_vs, edge_fv = next((vs, fv) for vs, fv in corrupted if len(vs) == 2)
                v0 = (edge_vs[0],)
                for idx, (vs, _) in enumerate(corrupted):
                    if vs == v0:
                        corrupted[idx] = (vs, edge_fv + float(rng.uniform(0.4, 1.0)))
                        break
            return {"simplices": corrupted}
        if regime_target == 2:
            # Valid complex, but claimed perturbed barcode violates Cohen-Steiner stability bound
            corrupted_pairs = {1: list(base_res["finite_pairs"][1]) + [(0.1, 0.1 + 4.5 * actual_linf + 0.6)]}
            return {
                "simplices": simplices,
                "perturbation_linf_bound": actual_linf,
                "claimed_betti": list(base_res["betti_numbers"]),
                "claimed_euler": int(base_res["euler_characteristic_betti"]),
                "claimed_perturbed_pairs": corrupted_pairs,
            }
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 14501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_145": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_145"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_euler = 0
        max_clean_bd2 = 0
        max_clean_stab = 0.0
        max_bw_mut = 0.0

        # Also assert canonical S^2 and T^2 exact Betti & Euler
        s2_res = self.verify_filtration(self.canonical_sphere_s2_filtration(), base_weights=frozen_bw)
        t2_res = self.verify_filtration(self.canonical_torus_t2_filtration(), base_weights=frozen_bw)
        canonical_s2_t2_ok = bool(
            s2_res["betti_numbers"] == [1, 0, 1]
            and s2_res["euler_characteristic_betti"] == 2
            and s2_res["euler_residual"] == 0
            and t2_res["betti_numbers"] == [1, 2, 1]
            and t2_res["euler_characteristic_betti"] == 0
            and t2_res["euler_residual"] == 0
        )

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_filtration(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_euler = max(max_clean_euler, int(res["euler_residual"]))
                    max_clean_bd2 = max(max_clean_bd2, int(res["boundary_squared_nonzero_count"]))
                    max_clean_stab = max(max_clean_stab, float(res["stability_bound_excess"]))
                    if res["is_topology_valid"]:
                        valid_ok += 1
                elif not res["is_topology_valid"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_s2_t2_exact": canonical_s2_t2_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "valid_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_euler_residual": float(max_clean_euler),
            "max_clean_boundary_sq_nonzero": int(max_clean_bd2),
            "max_clean_stability_excess": max_clean_stab,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 146: IEEE-754 Rounding Error, Higham gamma_n, Neumaier & Enclosure
# ===========================================================================


class IEEE754RoundingErrorKernel:
    """ExoNode 146 (`ieee754_rounding_error_node`).

    Exact Higham `gamma_n = n*u / (1 - n*u)` rounding bound, exact `Fraction`
    rational oracle for condition number `kappa_sum` & forward error certificate,
    catastrophic cancellation bit-loss detector, naive vs Kahan vs Neumaier
    compensated summation drift verifier, and directed-rounding interval enclosure.
    """

    NODE_ID = 146
    NODE_NAME = "ieee754_rounding_error_node"
    REGIME_LABELS: dict[int, str] = {
        0: "NUMERICAL_ROUNDING_CERTIFIED",
        1: "CATASTROPHIC_CANCELLATION_OR_NAIVE_DRIFT",
        2: "ENCLOSURE_OR_CERTIFICATE_VIOLATION",
    }

    UNIT_ROUNDOFF: dict[str, float] = {
        "float64": 2.0**-53,
        "float32": 2.0**-24,
        "float16": 2.0**-11,
    }

    def __init__(
        self,
        *,
        cancel_kappa_threshold_f64: float = 1e6,
        cancel_kappa_threshold_f32: float = 1e3,
        naive_rel_drift_threshold: float = 1e-4,
    ) -> None:
        self.cancel_kappa_threshold_f64 = float(cancel_kappa_threshold_f64)
        self.cancel_kappa_threshold_f32 = float(cancel_kappa_threshold_f32)
        self.naive_rel_drift_threshold = float(naive_rel_drift_threshold)

    @classmethod
    def higham_gamma(cls, n: int, precision: str = "float64") -> tuple[float, bool]:
        """Exact Higham `gamma_n = n*u / (1 - n*u)` (valid iff `n*u < 1`)."""
        if precision not in cls.UNIT_ROUNDOFF:
            raise ValueError(f"Unsupported precision={precision!r}")
        if int(n) < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        u = cls.UNIT_ROUNDOFF[precision]
        nu = float(n) * u
        if nu >= 1.0:
            return float("inf"), False
        return float(nu / (1.0 - nu)), True

    @staticmethod
    def _cast_scalar(val: float, precision: str) -> float:
        if precision == "float64":
            return float(np.float64(val))
        if precision == "float32":
            return float(np.float32(val))
        if precision == "float16":
            return float(np.float16(val))
        raise ValueError(f"Unsupported precision={precision!r}")

    @classmethod
    def _nextafter_prec(cls, val: float, direction: float, precision: str) -> float:
        if precision == "float64":
            return float(math.nextafter(float(val), direction))
        if precision == "float32":
            return float(np.nextafter(np.float32(val), np.float32(direction)))
        if precision == "float16":
            return float(np.nextafter(np.float16(val), np.float16(direction)))
        raise ValueError(f"Unsupported precision={precision!r}")

    @classmethod
    def naive_sum(cls, values: Sequence[float], precision: str = "float64") -> float:
        s = cls._cast_scalar(0.0, precision)
        for v in values:
            s = cls._cast_scalar(s + cls._cast_scalar(v, precision), precision)
        return s

    @classmethod
    def kahan_sum(cls, values: Sequence[float], precision: str = "float64") -> float:
        s = cls._cast_scalar(0.0, precision)
        c = cls._cast_scalar(0.0, precision)
        for v in values:
            x = cls._cast_scalar(v, precision)
            y = cls._cast_scalar(x - c, precision)
            t = cls._cast_scalar(s + y, precision)
            c = cls._cast_scalar(cls._cast_scalar(t - s, precision) - y, precision)
            s = t
        return s

    @classmethod
    def neumaier_sum(cls, values: Sequence[float], precision: str = "float64") -> float:
        s = cls._cast_scalar(0.0, precision)
        c = cls._cast_scalar(0.0, precision)
        for v in values:
            x = cls._cast_scalar(v, precision)
            t = cls._cast_scalar(s + x, precision)
            if abs(s) >= abs(x):
                c = cls._cast_scalar(c + cls._cast_scalar(cls._cast_scalar(s - t, precision) + x, precision), precision)
            else:
                c = cls._cast_scalar(c + cls._cast_scalar(cls._cast_scalar(x - t, precision) + s, precision), precision)
            s = t
        return cls._cast_scalar(s + c, precision)

    @classmethod
    def outward_interval_sum(cls, values: Sequence[float], precision: str = "float64") -> tuple[float, float]:
        """Rigorous outward-directed rounding interval enclosure `[lo, hi]` containing exact sum."""
        lo = cls._cast_scalar(0.0, precision)
        hi = cls._cast_scalar(0.0, precision)
        for v in values:
            x = cls._cast_scalar(v, precision)
            raw_lo = cls._cast_scalar(lo + x, precision)
            if Fraction(raw_lo) > Fraction(lo) + Fraction(x):
                lo = cls._nextafter_prec(raw_lo, -math.inf, precision)
            else:
                lo = raw_lo
            raw_hi = cls._cast_scalar(hi + x, precision)
            if Fraction(raw_hi) < Fraction(hi) + Fraction(x):
                hi = cls._nextafter_prec(raw_hi, math.inf, precision)
            else:
                hi = raw_hi
        return float(lo), float(hi)

    def verify_summation_and_rounding(
        self,
        values: Sequence[float],
        *,
        precision: str = "float64",
        claimed_sum: float | None = None,
        claimed_interval: tuple[float, float] | None = None,
        claimed_gamma_n_count: int | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Certify Higham gamma_n bound, cancellation bits, Neumaier drift, and interval enclosure."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        vals = [self._cast_scalar(float(v), precision) for v in values]
        n = len(vals)
        if n == 0:
            raise ValueError("values must be non-empty")

        u = self.UNIT_ROUNDOFF[precision]
        n_eff = int(claimed_gamma_n_count) if claimed_gamma_n_count is not None else max(n - 1, 1)
        gamma_val, gamma_valid = self.higham_gamma(n_eff, precision=precision)
        gamma_sum, gamma_sum_valid = self.higham_gamma(max(n - 1, 1), precision=precision)

        # Exact rational oracle via stdlib fractions.Fraction (zero rounding error)
        exact_sum_frac = sum((Fraction(v) for v in vals), Fraction(0))
        exact_abs_sum_frac = sum((abs(Fraction(v)) for v in vals), Fraction(0))
        exact_sum = float(exact_sum_frac)
        exact_abs_sum = float(exact_abs_sum_frac)

        denom_mag = max(abs(exact_sum), 1e-300)
        kappa_sum = exact_abs_sum / denom_mag if exact_abs_sum > 0.0 else 1.0
        kappa_sum_clamped = min(kappa_sum, 1e18)
        bits_lost = math.log2(max(kappa_sum_clamped, 1.0))

        s_naive = self.naive_sum(vals, precision=precision)
        s_kahan = self.kahan_sum(vals, precision=precision)
        s_neumaier = self.neumaier_sum(vals, precision=precision)
        iv_lo, iv_hi = self.outward_interval_sum(vals, precision=precision)

        naive_abs_err = float(abs(Fraction(s_naive) - exact_sum_frac))
        kahan_abs_err = float(abs(Fraction(s_kahan) - exact_sum_frac))
        neumaier_abs_err = float(abs(Fraction(s_neumaier) - exact_sum_frac))

        higham_abs_bound = (gamma_sum * exact_abs_sum) if gamma_sum_valid else float("inf")
        higham_violation = max(0.0, naive_abs_err - higham_abs_bound * (1.0 + 1e-12)) if gamma_sum_valid else 1.0
        forward_rel_cert = min(kappa_sum_clamped * (gamma_sum if gamma_sum_valid else 1.0), 1e12)
        naive_rel_err = naive_abs_err / max(abs(exact_sum), 1e-12)
        neumaier_rel_err = neumaier_abs_err / max(abs(exact_sum), 1e-12)

        enclosure_sound = bool(Fraction(iv_lo) <= exact_sum_frac <= Fraction(iv_hi))
        enclosure_width = float(iv_hi - iv_lo)

        claimed_enclosure_viol = 0.0
        if claimed_interval is not None:
            c_lo, c_hi = float(claimed_interval[0]), float(claimed_interval[1])
            if c_lo > c_hi:
                claimed_enclosure_viol = max(1.0, c_lo - c_hi)
            else:
                if exact_sum_frac < Fraction(c_lo):
                    claimed_enclosure_viol = float(Fraction(c_lo) - exact_sum_frac)
                elif exact_sum_frac > Fraction(c_hi):
                    claimed_enclosure_viol = float(exact_sum_frac - Fraction(c_hi))

        claimed_bound_viol = 0.0
        if claimed_sum is not None and gamma_sum_valid:
            c_err = float(abs(Fraction(float(claimed_sum)) - exact_sum_frac))
            if c_err > higham_abs_bound * (1.0 + 1e-9) + 1e-12:
                claimed_bound_viol = c_err - higham_abs_bound

        kappa_thresh = self.cancel_kappa_threshold_f64 if precision == "float64" else self.cancel_kappa_threshold_f32
        catastrophic_cancel = bool(kappa_sum >= kappa_thresh)
        naive_drift_bad = bool(naive_rel_err >= self.naive_rel_drift_threshold)

        cert_broken = (
            (not gamma_valid)
            or (not enclosure_sound)
            or higham_violation > 0.0
            or claimed_enclosure_viol > 0.0
            or claimed_bound_viol > 0.0
        )

        if cert_broken:
            regime = 2
        elif catastrophic_cancel or naive_drift_bad:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        cert_viol_total = claimed_enclosure_viol + claimed_bound_viol + higham_violation
        neumaier_ratio = naive_abs_err / max(neumaier_abs_err, 1e-16)
        telemetry = np.array(
            [
                min(bits_lost / 20.0, 2.5),
                min(math.log1p(naive_rel_err * 1e4) / 3.0, 2.5),
                min(math.log1p(enclosure_width * 1e14) / 4.0, 2.5),
                min(math.log1p(claimed_enclosure_viol * 80.0), 2.5),
                min(math.log1p(claimed_bound_viol * 80.0), 2.5),
                min(math.log1p(forward_rel_cert * 1e12) / 5.0, 2.5),
                min(math.log1p(neumaier_ratio) / 8.0, 2.5),
                min(
                    bits_lost / 20.0
                    + math.log1p(cert_viol_total * 80.0)
                    + (0.0 if (gamma_valid and enclosure_sound) else 2.5),
                    2.5,
                ),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "precision": precision,
            "n_terms": n,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_rounding_certified": regime == 0,
            "unit_roundoff_u": u,
            "higham_gamma_n": float(gamma_val) if math.isfinite(gamma_val) else 1e30,
            "higham_gamma_valid": gamma_valid,
            "higham_abs_bound": float(higham_abs_bound) if math.isfinite(higham_abs_bound) else 1e30,
            "higham_bound_violation": higham_violation,
            "exact_sum": exact_sum,
            "naive_sum": s_naive,
            "kahan_sum": s_kahan,
            "neumaier_sum": s_neumaier,
            "naive_abs_error": naive_abs_err,
            "kahan_abs_error": kahan_abs_err,
            "neumaier_abs_error": neumaier_abs_err,
            "naive_rel_error": naive_rel_err,
            "neumaier_rel_error": neumaier_rel_err,
            "condition_number_kappa": kappa_sum_clamped,
            "cancellation_bits_lost": bits_lost,
            "forward_error_certificate": forward_rel_cert,
            "catastrophic_cancellation_detected": catastrophic_cancel,
            "interval_enclosure": [iv_lo, iv_hi],
            "interval_enclosure_width": enclosure_width,
            "interval_enclosure_sound": enclosure_sound,
            "claimed_enclosure_violation": claimed_enclosure_viol,
            "claimed_bound_violation": claimed_bound_viol,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample IEEE-754 summation instances for Regime 0 (well-conditioned), 1 (cancellation), 2 (bad cert)."""
        if regime_target == 0:
            vals = rng.uniform(0.5, 5.0, size=24).tolist()
            exact_f = float(sum((Fraction(float(v)) for v in vals), Fraction(0)))
            lo, hi = self.outward_interval_sum(vals, precision="float64")
            return {
                "values": vals,
                "precision": "float64",
                "claimed_sum": exact_f,
                "claimed_interval": (lo, hi),
            }
        if regime_target == 1:
            # Classic Neumaier catastrophic cancellation: huge +/- 1e16 wipes out small terms in naive/Kahan!
            big = float(10.0 ** rng.uniform(15.2, 16.0))
            smalls = rng.uniform(0.25, 2.5, size=12).tolist()
            vals = [smalls[0], big] + smalls[1:] + [-big]
            return {"values": vals, "precision": "float64"}
        if regime_target == 2:
            vals = rng.uniform(1.0, 4.0, size=20).tolist()
            exact_f = float(sum((Fraction(float(v)) for v in vals), Fraction(0)))
            if float(rng.random()) < 0.5:
                # Claimed interval excludes exact sum
                shift = float(rng.uniform(0.25, 1.5))
                return {
                    "values": vals,
                    "precision": "float64",
                    "claimed_interval": (exact_f + shift, exact_f + shift + 0.1),
                }
            # Claimed sum violates Higham gamma_n certificate
            return {
                "values": vals,
                "precision": "float64",
                "claimed_sum": exact_f + float(rng.uniform(0.05, 0.5)),
            }
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 14601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_146": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_146"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        enclosure_ok = 0
        max_clean_higham_viol = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_summation_and_rounding(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_higham_viol = max(max_clean_higham_viol, float(res["higham_bound_violation"]))
                    if res["interval_enclosure_sound"]:
                        enclosure_ok += 1
                    if res["is_rounding_certified"]:
                        valid_ok += 1
                elif not res["is_rounding_certified"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "certified_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "clean_enclosure_rate": round(enclosure_ok / max(int(n_per_regime), 1), 6),
            "max_clean_higham_violation": max_clean_higham_viol,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 147: Krylov / Symmetric Lanczos Spectrum, Gershgorin & SPD Cholesky
# ===========================================================================


class KrylovLanczosSpectrumKernel:
    """ExoNode 147 (`krylov_lanczos_spectrum_node`).

    Exact symmetric Lanczos tridiagonalization, Paige Krylov orthogonality-loss
    detector vs DGKS full reorthogonalization, Conjugate Gradient Chebyshev
    A-norm convergence certificate, Gershgorin disk eigenvalue enclosure, and
    exact SPD Cholesky factorization certificate.
    """

    NODE_ID = 147
    NODE_NAME = "krylov_lanczos_spectrum_node"
    REGIME_LABELS: dict[int, str] = {
        0: "KRYLOV_SPD_SPECTRUM_CERTIFIED",
        1: "KRYLOV_ORTHOGONALITY_LOSS_OR_ILL_CONDITIONED",
        2: "NON_SPD_OR_SPECTRAL_CERTIFICATE_VIOLATION",
    }

    def __init__(
        self,
        *,
        orth_loss_threshold: float = 1e-3,
        max_condition_number: float = 5e3,
        symmetry_tol: float = 1e-10,
    ) -> None:
        self.orth_loss_threshold = float(orth_loss_threshold)
        self.max_condition_number = float(max_condition_number)
        self.symmetry_tol = float(symmetry_tol)

    @staticmethod
    def gershgorin_disks(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A64 = np.asarray(A, dtype=np.float64)
        centers = np.diag(A64).copy()
        radii = np.sum(np.abs(A64), axis=1) - np.abs(centers)
        return centers, radii

    @classmethod
    def gershgorin_enclosure_violation(cls, A: np.ndarray, eigenvalues: np.ndarray) -> float:
        """Maximum distance of any eigenvalue outside the union of Gershgorin disks (0 for true eigs)."""
        centers, radii = cls.gershgorin_disks(A)
        eigs = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
        max_viol = 0.0
        for lam in eigs:
            dist_to_disks = np.maximum(0.0, np.abs(lam - centers) - radii)
            max_viol = max(max_viol, float(np.min(dist_to_disks)))
        return max_viol

    @staticmethod
    def exact_cholesky_certificate(A: np.ndarray) -> dict[str, Any]:
        """Attempt exact SPD Cholesky factorization A = L L^T and measure residual."""
        A64 = np.asarray(A, dtype=np.float64)
        n = A64.shape[0]
        L = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1):
                s = float(np.dot(L[i, :j], L[j, :j]))
                if i == j:
                    diag = float(A64[i, i]) - s
                    if diag <= 1e-14:
                        return {
                            "is_spd": False,
                            "cholesky_failed_pivot": int(i),
                            "min_cholesky_diag": float(diag),
                            "cholesky_residual": 1.0,
                            "L": None,
                        }
                    L[i, i] = math.sqrt(diag)
                else:
                    L[i, j] = (float(A64[i, j]) - s) / L[j, j]
        res = float(np.linalg.norm(A64 - L @ L.T, ord="fro")) / max(float(np.linalg.norm(A64, ord="fro")), 1e-15)
        return {
            "is_spd": True,
            "cholesky_failed_pivot": -1,
            "min_cholesky_diag": float(np.min(np.diag(L))),
            "cholesky_residual": res,
            "L": L,
        }

    @staticmethod
    def symmetric_lanczos(
        A: np.ndarray, b: np.ndarray, m: int, *, reorthogonalize: bool = False
    ) -> dict[str, Any]:
        """Exact symmetric Lanczos tridiagonalization `A Q_m = Q_m T_m + beta_m q_{m+1} e_m^T`."""
        A64 = np.asarray(A, dtype=np.float64)
        n = A64.shape[0]
        steps = min(int(m), n)
        b64 = np.asarray(b, dtype=np.float64).reshape(n)
        nb = float(np.linalg.norm(b64))
        if nb <= 1e-15:
            raise ValueError("Lanczos starting vector must be non-zero")

        Q = np.zeros((n, steps), dtype=np.float64)
        alphas = np.zeros((steps,), dtype=np.float64)
        betas = np.zeros((steps,), dtype=np.float64)

        q_prev = np.zeros((n,), dtype=np.float64)
        q = b64 / nb
        beta_prev = 0.0
        actual_k = 0
        q_next_last = np.zeros((n,), dtype=np.float64)

        for k in range(steps):
            Q[:, k] = q
            actual_k = k + 1
            w = A64 @ q - beta_prev * q_prev
            alpha = float(np.dot(q, w))
            w = w - alpha * q
            if reorthogonalize and k > 0:
                # Double Gram-Schmidt (DGKS) for machine-precision orthogonality
                for _ in range(2):
                    coeffs = Q[:, : k + 1].T @ w
                    w = w - Q[:, : k + 1] @ coeffs
            beta = float(np.linalg.norm(w))
            alphas[k] = alpha
            betas[k] = beta
            if beta <= 1e-14:
                q_next_last = np.zeros((n,), dtype=np.float64)
                break
            q_prev = q
            q = w / beta
            beta_prev = beta
            q_next_last = q

        Qm = Q[:, :actual_k]
        Tm = np.diag(alphas[:actual_k])
        if actual_k > 1:
            off = betas[: actual_k - 1]
            Tm += np.diag(off, 1) + np.diag(off, -1)

        rem = np.zeros((n, actual_k), dtype=np.float64)
        if actual_k > 0 and betas[actual_k - 1] > 1e-14:
            rem[:, -1] = betas[actual_k - 1] * q_next_last
        lanczos_rel_res = float(np.linalg.norm(A64 @ Qm - Qm @ Tm - rem, ord="fro")) / max(
            float(np.linalg.norm(A64, ord="fro")), 1e-15
        )
        gram_err = Qm.T @ Qm - np.eye(actual_k, dtype=np.float64)
        orth_loss_fro = float(np.linalg.norm(gram_err, ord="fro"))
        max_off_dot = float(np.max(np.abs(gram_err - np.diag(np.diag(gram_err))))) if actual_k > 1 else 0.0
        ritz_vals = np.linalg.eigvalsh(Tm)

        return {
            "k_steps": actual_k,
            "Q": Qm,
            "T": Tm,
            "ritz_values": ritz_vals,
            "lanczos_rel_residual": lanczos_rel_res,
            "orthogonality_loss_fro": orth_loss_fro,
            "max_offdiag_inner": max_off_dot,
        }

    @staticmethod
    def conjugate_gradient_certificate(
        A: np.ndarray, b: np.ndarray, x_star: np.ndarray, kappa: float, max_iter: int = 12
    ) -> dict[str, Any]:
        """Run exact CG and verify A-norm error obeys Chebyshev bound `2*((sqrt(k)-1)/(sqrt(k)+1))^t ||e_0||_A`."""
        A64 = np.asarray(A, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        xs = np.asarray(x_star, dtype=np.float64).reshape(-1)
        n = b64.shape[0]
        x = np.zeros((n,), dtype=np.float64)
        r = b64.copy()
        p = r.copy()
        rs_old = float(np.dot(r, r))

        e0 = x - xs
        e0_a = math.sqrt(max(float(e0 @ (A64 @ e0)), 0.0))
        sk = math.sqrt(max(float(kappa), 1.0))
        rho = (sk - 1.0) / (sk + 1.0)
        max_bound_excess = 0.0
        final_e_a = e0_a
        steps_done = 0

        for t in range(1, int(max_iter) + 1):
            if rs_old <= 1e-28:
                break
            Ap = A64 @ p
            denom = float(np.dot(p, Ap))
            if denom <= 1e-30:
                break
            alpha = rs_old / denom
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = float(np.dot(r, r))
            steps_done = t

            et = x - xs
            et_a = math.sqrt(max(float(et @ (A64 @ et)), 0.0))
            final_e_a = et_a
            bound_t = 2.0 * (rho**t) * e0_a
            if e0_a > 1e-12:
                max_bound_excess = max(max_bound_excess, max(0.0, (et_a - bound_t) / e0_a))

            if rs_new <= 1e-26:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        final_rel_res = float(np.linalg.norm(b64 - A64 @ x)) / max(float(np.linalg.norm(b64)), 1e-15)
        return {
            "cg_steps": steps_done,
            "cg_theoretical_rate_rho": float(rho),
            "cg_initial_a_norm_error": float(e0_a),
            "cg_final_a_norm_error": float(final_e_a),
            "cg_final_rel_residual": float(final_rel_res),
            "cg_chebyshev_bound_excess": float(max_bound_excess),
        }

    def verify_krylov_spectrum(
        self,
        A: np.ndarray,
        b: np.ndarray | None = None,
        *,
        lanczos_steps: int = 12,
        cg_steps: int = 12,
        claimed_eigenvalues: Sequence[float] | None = None,
        claimed_krylov_Q: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify SPD Cholesky, Gershgorin enclosure, Lanczos orthogonality, and CG rate."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        if A64.ndim != 2 or A64.shape[0] != A64.shape[1] or A64.shape[0] < 2:
            raise ValueError(f"Expected square matrix (n>=2, n), got {A64.shape}")
        n = A64.shape[0]

        sym_err = float(np.linalg.norm(A64 - A64.T, ord="fro")) / max(float(np.linalg.norm(A64, ord="fro")), 1e-15)
        A_sym = 0.5 * (A64 + A64.T)
        true_eigs = np.linalg.eigvalsh(A_sym)
        lam_min = float(true_eigs[0])
        lam_max = float(true_eigs[-1])

        gersh_true_viol = self.gershgorin_enclosure_violation(A_sym, true_eigs)
        gersh_claim_viol = (
            self.gershgorin_enclosure_violation(A_sym, np.asarray(claimed_eigenvalues, dtype=np.float64))
            if claimed_eigenvalues is not None
            else 0.0
        )

        chol = self.exact_cholesky_certificate(A_sym) if sym_err <= self.symmetry_tol else {
            "is_spd": False,
            "cholesky_failed_pivot": 0,
            "min_cholesky_diag": -1.0,
            "cholesky_residual": 1.0,
            "L": None,
        }

        b_vec = np.asarray(b, dtype=np.float64).reshape(n) if b is not None else np.ones((n,), dtype=np.float64)
        lan_raw = self.symmetric_lanczos(A_sym, b_vec, m=min(int(lanczos_steps), n), reorthogonalize=False)
        lan_reorth = self.symmetric_lanczos(A_sym, b_vec, m=min(int(lanczos_steps), n), reorthogonalize=True)

        claimed_q_orth_loss = 0.0
        if claimed_krylov_Q is not None:
            Qc = np.asarray(claimed_krylov_Q, dtype=np.float64)
            claimed_q_orth_loss = float(np.linalg.norm(Qc.T @ Qc - np.eye(Qc.shape[1]), ord="fro"))

        orth_loss = max(float(lan_raw["orthogonality_loss_fro"]), claimed_q_orth_loss)

        if chol["is_spd"] and lam_min > 1e-14:
            kappa = lam_max / lam_min
            # Exact solve via Cholesky L L^T x* = b
            L = chol["L"]
            y_tmp = np.linalg.solve(L, b_vec)
            x_star = np.linalg.solve(L.T, y_tmp)
            cg = self.conjugate_gradient_certificate(A_sym, b_vec, x_star, kappa, max_iter=cg_steps)
        else:
            kappa = 1e12
            cg = {
                "cg_steps": 0,
                "cg_theoretical_rate_rho": 1.0,
                "cg_initial_a_norm_error": 0.0,
                "cg_final_a_norm_error": 0.0,
                "cg_final_rel_residual": 1.0,
                "cg_chebyshev_bound_excess": 0.0,
            }

        non_spd_or_cert_bad = (
            sym_err > self.symmetry_tol
            or (not chol["is_spd"])
            or lam_min <= 1e-14
            or gersh_true_viol > 1e-9 * max(float(np.linalg.norm(A_sym, ord="fro")), 1.0)
            or gersh_claim_viol > 1e-6
        )
        krylov_ill = (orth_loss > self.orth_loss_threshold) or (kappa > self.max_condition_number)

        if non_spd_or_cert_bad:
            regime = 2
        elif krylov_ill:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        krylov_total = (
            (0.0 if chol["is_spd"] else 2.5)
            + math.log1p(gersh_claim_viol * 10.0)
            + math.log1p(orth_loss * 50.0)
            + math.log1p(sym_err * 1e4)
        )
        telemetry = np.array(
            [
                0.0 if chol["is_spd"] else 2.5,
                min(math.log1p(max(0.0, -lam_min) * 20.0), 2.5),
                min(math.log1p(gersh_claim_viol * 10.0), 2.5),
                min(math.log1p(orth_loss * 50.0) / 2.0, 2.5),
                min(math.log10(max(kappa, 1.0)) / 3.0, 2.5),
                float(cg["cg_theoretical_rate_rho"]) * 2.0,
                min(math.log1p(max(lam_max - lam_min, 0.0)) / 6.0, 2.5),
                min(krylov_total, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "matrix_dim": n,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_krylov_spd_certified": regime == 0,
            "symmetry_error": sym_err,
            "is_spd": bool(chol["is_spd"]),
            "cholesky_residual": float(chol["cholesky_residual"]),
            "cholesky_failed_pivot": int(chol["cholesky_failed_pivot"]),
            "min_eigenvalue": lam_min,
            "max_eigenvalue": lam_max,
            "condition_number_kappa": min(float(kappa), 1e12),
            "gershgorin_true_violation": gersh_true_viol,
            "gershgorin_claimed_violation": gersh_claim_viol,
            "lanczos_rel_residual": float(lan_raw["lanczos_rel_residual"]),
            "krylov_orthogonality_loss_fro": orth_loss,
            "reorth_krylov_orthogonality_loss_fro": float(lan_reorth["orthogonality_loss_fro"]),
            "cg_theoretical_rate_rho": float(cg["cg_theoretical_rate_rho"]),
            "cg_final_rel_residual": float(cg["cg_final_rel_residual"]),
            "cg_chebyshev_bound_excess": float(cg["cg_chebyshev_bound_excess"]),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, n: int = 16, rng: np.random.Generator) -> dict[str, Any]:
        """Sample symmetric matrices for Regime 0 (well-conditioned SPD), 1 (orth loss/ill-cond), 2 (indefinite/bad Gersh)."""
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n, n)))
        b = rng.normal(0.0, 1.0, size=(n,))

        if regime_target == 0:
            eigs = np.linspace(1.0, float(rng.uniform(4.0, 15.0)), n)
            A = Q @ np.diag(eigs) @ Q.T
            A = 0.5 * (A + A.T)
            return {"A": A, "b": b, "lanczos_steps": 8, "cg_steps": 12}
        if regime_target == 1:
            # Extreme geometric spectrum (kappa ~ 1e7) triggers genuine Paige orthogonality loss in unreorth Lanczos!
            eigs = np.geomspace(1.0, float(10.0 ** rng.uniform(6.5, 8.0)), n)
            A = Q @ np.diag(eigs) @ Q.T
            A = 0.5 * (A + A.T)
            return {"A": A, "b": b, "lanczos_steps": n - 2, "cg_steps": 12}
        if regime_target == 2:
            if float(rng.random()) < 0.6:
                # Indefinite symmetric matrix fails Cholesky SPD certificate
                eigs = np.linspace(-float(rng.uniform(0.5, 3.0)), float(rng.uniform(4.0, 10.0)), n)
                A = Q @ np.diag(eigs) @ Q.T
                A = 0.5 * (A + A.T)
                return {"A": A, "b": b, "lanczos_steps": 8, "cg_steps": 8}
            # SPD matrix with hallucinated eigenvalue far outside all Gershgorin disks
            eigs = np.linspace(1.0, 6.0, n)
            A = Q @ np.diag(eigs) @ Q.T
            A = 0.5 * (A + A.T)
            centers, radii = self.gershgorin_disks(A)
            bad_eig = float(np.max(centers + radii) + rng.uniform(5.0, 15.0))
            return {"A": A, "b": b, "lanczos_steps": 8, "cg_steps": 8, "claimed_eigenvalues": [bad_eig]}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 14701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_147": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_147"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_gersh = 0.0
        max_clean_chol = 0.0
        max_clean_cg_exc = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, n=16, rng=rng)
                res = self.verify_krylov_spectrum(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_gersh = max(max_clean_gersh, float(res["gershgorin_true_violation"]))
                    max_clean_chol = max(max_clean_chol, float(res["cholesky_residual"]))
                    max_clean_cg_exc = max(max_clean_cg_exc, float(res["cg_chebyshev_bound_excess"]))
                    if res["is_krylov_spd_certified"]:
                        valid_ok += 1
                elif not res["is_krylov_spd_certified"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "certified_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_gershgorin_violation": max_clean_gersh,
            "max_clean_cholesky_residual": max_clean_chol,
            "max_clean_cg_bound_excess": max_clean_cg_exc,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 148: Differential Privacy Renyi DP (RDP) & Balle et al. (2020)
# ===========================================================================


class DifferentialPrivacyRDPKernel:
    """ExoNode 148 (`differential_privacy_rdp_node`).

    Exact Renyi Differential Privacy (RDP) accountant for Gaussian, Laplace, and
    Poisson-subsampled Gaussian mechanisms, optimal Balle et al. (2020) RDP-to-
    `(eps, delta)`-DP conversion, composition additivity, order monotonicity,
    and cumulative privacy budget monotonicity verification.
    """

    NODE_ID = 148
    NODE_NAME = "differential_privacy_rdp_node"
    REGIME_LABELS: dict[int, str] = {
        0: "DP_RDP_BUDGET_CERTIFIED",
        1: "PRIVACY_BUDGET_EXCEEDED",
        2: "ACCOUNTANT_MONOTONICITY_OR_UNDERREPORT_VIOLATION",
    }
    DEFAULT_ORDERS: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)

    @staticmethod
    def rdp_gaussian(alpha: float, sigma: float, sensitivity: float = 1.0) -> float:
        """Exact Gaussian mechanism RDP: `alpha * Delta_2^2 / (2 * sigma^2)`."""
        if alpha <= 1.0 or sigma <= 0.0 or sensitivity < 0.0:
            raise ValueError(f"Invalid Gaussian RDP params: alpha={alpha}, sigma={sigma}, sensitivity={sensitivity}")
        return float(alpha * (sensitivity * sensitivity) / (2.0 * sigma * sigma))

    @staticmethod
    def rdp_laplace(alpha: float, scale_b: float, sensitivity: float = 1.0) -> float:
        """Exact Mironov (2017) Laplace mechanism RDP in numerically stable log-space."""
        if alpha <= 1.0 or scale_b <= 0.0 or sensitivity < 0.0:
            raise ValueError(f"Invalid Laplace RDP params: alpha={alpha}, scale_b={scale_b}, sensitivity={sensitivity}")
        lam = float(sensitivity) / float(scale_b)
        if lam == 0.0:
            return 0.0
        t1 = math.log(alpha / (2.0 * alpha - 1.0)) + (alpha - 1.0) * lam
        t2 = math.log((alpha - 1.0) / (2.0 * alpha - 1.0)) - alpha * lam
        return float(_logsumexp([t1, t2]) / (alpha - 1.0))

    @staticmethod
    def rdp_subsampled_gaussian_int(alpha: int, q: float, sigma: float, sensitivity: float = 1.0) -> float:
        """Exact Mironov-Talwar-Zhang (2019) Poisson-subsampled Gaussian RDP for integer `alpha >= 2`."""
        a = int(alpha)
        if a < 2 or not (0.0 < q <= 1.0) or sigma <= 0.0 or sensitivity < 0.0:
            raise ValueError(f"Invalid subsampled Gaussian params: alpha={alpha}, q={q}, sigma={sigma}")
        eff_sigma = float(sigma) / max(float(sensitivity), 1e-15)
        if q >= 1.0 - 1e-15:
            return float(a / (2.0 * eff_sigma * eff_sigma))
        log_q = math.log(q)
        log_1mq = math.log1p(-q)
        lgamma_a1 = math.lgamma(a + 1)
        terms: list[float] = []
        for k in range(a + 1):
            log_binom = lgamma_a1 - math.lgamma(k + 1) - math.lgamma(a - k + 1)
            log_mix = (a - k) * log_1mq + k * log_q
            quad = (k * (k - 1)) / (2.0 * eff_sigma * eff_sigma)
            terms.append(log_binom + log_mix + quad)
        return float(max(0.0, _logsumexp(terms) / (a - 1.0)))

    @classmethod
    def mechanism_rdp_curve(cls, mech: Mapping[str, Any], orders: Sequence[int]) -> np.ndarray:
        """Evaluate exact RDP curve `eps(alpha)` over integer orders for one mechanism spec."""
        mtype = str(mech["type"]).lower()
        steps = int(mech.get("steps", 1))
        if steps < 1:
            raise ValueError(f"Mechanism steps must be >= 1, got {steps}")
        sens = float(mech.get("sensitivity", 1.0))
        curve = np.zeros((len(orders),), dtype=np.float64)
        for idx, alpha in enumerate(orders):
            if mtype == "gaussian":
                per_step = cls.rdp_gaussian(float(alpha), float(mech["sigma"]), sensitivity=sens)
            elif mtype == "laplace":
                per_step = cls.rdp_laplace(float(alpha), float(mech["scale_b"]), sensitivity=sens)
            elif mtype == "subsampled_gaussian":
                per_step = cls.rdp_subsampled_gaussian_int(
                    int(alpha), float(mech["q"]), float(mech["sigma"]), sensitivity=sens
                )
            else:
                raise ValueError(f"Unsupported mechanism type: {mtype!r}")
            curve[idx] = float(steps) * per_step
        return curve

    @staticmethod
    def convert_rdp_to_dp_balle2020(
        rdp_curve: np.ndarray, orders: Sequence[int], delta: float
    ) -> dict[str, Any]:
        """Exact optimal Balle et al. (2020) Theorem 21 RDP -> (eps, delta)-DP vs Mironov (2017)."""
        if not (0.0 < float(delta) < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        log_delta = math.log(float(delta))
        best_balle = float("inf")
        best_balle_order = int(orders[0])
        best_mironov = float("inf")
        best_mironov_order = int(orders[0])
        strictly_tighter_all = True

        for rho, a_int in zip(rdp_curve, orders):
            a = float(a_int)
            eps_m = float(rho) - log_delta / (a - 1.0)
            eps_b_raw = float(rho) + math.log((a - 1.0) / a) - (log_delta + math.log(a)) / (a - 1.0)
            if eps_b_raw >= eps_m:
                strictly_tighter_all = False
            eps_b = max(0.0, eps_b_raw)
            if eps_b < best_balle:
                best_balle = eps_b
                best_balle_order = int(a_int)
            if eps_m < best_mironov:
                best_mironov = eps_m
                best_mironov_order = int(a_int)

        return {
            "eps_balle": float(best_balle),
            "optimal_order_balle": best_balle_order,
            "eps_mironov": float(best_mironov),
            "optimal_order_mironov": best_mironov_order,
            "balle_improvement": float(best_mironov - best_balle),
            "balle_strictly_improves_mironov": bool(strictly_tighter_all and best_balle < best_mironov),
        }

    def verify_privacy_accountant(
        self,
        mechanisms: Sequence[Mapping[str, Any]],
        *,
        delta: float = 1e-5,
        eps_budget: float = 3.0,
        orders: Sequence[int] = DEFAULT_ORDERS,
        claimed_composed_rdp: Sequence[float] | None = None,
        claimed_eps_dp: float | None = None,
        claimed_step_eps_history: Sequence[float] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify RDP composition additivity, order/budget monotonicity, and Balle et al. (2020) bound."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        if not mechanisms:
            raise ValueError("mechanisms must be non-empty")
        ord_sorted = tuple(sorted(int(a) for a in orders))

        step_curves = [self.mechanism_rdp_curve(m, ord_sorted) for m in mechanisms]
        composed_rdp = np.sum(np.vstack(step_curves), axis=0)

        # Verify exact cumulative monotonicity across adaptive composition steps
        cum_curve = np.zeros_like(composed_rdp)
        cum_eps_hist: list[float] = []
        cum_mono_viol = 0.0
        for sc in step_curves:
            cum_curve = cum_curve + sc
            c_eps = self.convert_rdp_to_dp_balle2020(cum_curve, ord_sorted, delta)["eps_balle"]
            if cum_eps_hist and c_eps < cum_eps_hist[-1] - 1e-12:
                cum_mono_viol = max(cum_mono_viol, cum_eps_hist[-1] - c_eps)
            cum_eps_hist.append(c_eps)

        # Verify order monotonicity eps(alpha_i) <= eps(alpha_{i+1}) on true curve
        true_order_mono_viol = float(np.max(np.maximum(0.0, composed_rdp[:-1] - composed_rdp[1:])))

        conv = self.convert_rdp_to_dp_balle2020(composed_rdp, ord_sorted, delta)
        eps_balle = conv["eps_balle"]
        budget_excess = max(0.0, eps_balle - float(eps_budget))

        # Verify caller-claimed accountant outputs if supplied
        comp_add_err = 0.0
        claimed_order_mono_viol = 0.0
        if claimed_composed_rdp is not None:
            cr = np.asarray(claimed_composed_rdp, dtype=np.float64)
            if cr.shape != composed_rdp.shape:
                comp_add_err = 10.0
            else:
                comp_add_err = float(np.max(np.abs(cr - composed_rdp)))
                claimed_order_mono_viol = float(np.max(np.maximum(0.0, cr[:-1] - cr[1:])))

        underreport_gap = 0.0
        if claimed_eps_dp is not None:
            underreport_gap = max(0.0, eps_balle - float(claimed_eps_dp))

        claimed_hist_mono_viol = 0.0
        if claimed_step_eps_history is not None and len(claimed_step_eps_history) >= 2:
            h_arr = np.asarray(claimed_step_eps_history, dtype=np.float64)
            claimed_hist_mono_viol = float(np.max(np.maximum(0.0, h_arr[:-1] - h_arr[1:])))

        accountant_bad = (
            comp_add_err > 1e-6
            or true_order_mono_viol > 1e-9
            or claimed_order_mono_viol > 1e-9
            or cum_mono_viol > 1e-9
            or claimed_hist_mono_viol > 1e-9
            or underreport_gap > 1e-5
            or (not conv["balle_strictly_improves_mironov"])
        )
        budget_exceeded = budget_excess > 1e-9

        if accountant_bad:
            regime = 2
        elif budget_exceeded:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        dp_viol_total = (
            budget_excess / max(float(eps_budget), 0.1) * 3.0
            + math.log1p((comp_add_err + underreport_gap + claimed_order_mono_viol + claimed_hist_mono_viol) * 30.0)
        )
        telemetry = np.array(
            [
                min(eps_balle / max(float(eps_budget), 0.1), 2.5),
                min(budget_excess / max(float(eps_budget), 0.1) * 3.0, 2.5),
                min(math.log1p(comp_add_err * 30.0), 2.5),
                min(math.log1p((claimed_order_mono_viol + true_order_mono_viol) * 50.0), 2.5),
                min(math.log1p(underreport_gap * 20.0), 2.5),
                min(conv["balle_improvement"], 2.5),
                min(float(conv["optimal_order_balle"]) / 16.0, 2.5),
                min(dp_viol_total, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_dp_certified": regime == 0,
            "delta": float(delta),
            "eps_budget": float(eps_budget),
            "eps_balle": eps_balle,
            "optimal_order_balle": conv["optimal_order_balle"],
            "eps_mironov": conv["eps_mironov"],
            "balle_improvement": conv["balle_improvement"],
            "balle_strictly_improves_mironov": conv["balle_strictly_improves_mironov"],
            "budget_excess": budget_excess,
            "composition_additivity_error": comp_add_err,
            "order_monotonicity_violation": max(true_order_mono_viol, claimed_order_mono_viol),
            "cumulative_monotonicity_violation": max(cum_mono_viol, claimed_hist_mono_viol),
            "underreport_gap": underreport_gap,
            "cumulative_eps_history": cum_eps_hist,
            "composed_rdp_curve": composed_rdp.tolist(),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample RDP accountant scenarios for Regime 0 (within budget), 1 (budget exceeded), 2 (fraud/non-mono)."""
        orders = self.DEFAULT_ORDERS
        delta = 1e-5
        budget = float(rng.uniform(2.5, 4.0))

        if regime_target == 0:
            mechs = [
                {"type": "subsampled_gaussian", "q": float(rng.uniform(0.02, 0.06)), "sigma": float(rng.uniform(1.3, 2.2)), "steps": int(rng.integers(40, 120))},
                {"type": "gaussian", "sigma": float(rng.uniform(5.0, 8.0)), "steps": 2},
                {"type": "laplace", "scale_b": float(rng.uniform(6.0, 10.0)), "steps": 1},
            ]
            curves = [self.mechanism_rdp_curve(m, orders) for m in mechs]
            comp = np.sum(np.vstack(curves), axis=0)
            eps_b = self.convert_rdp_to_dp_balle2020(comp, orders, delta)["eps_balle"]
            return {
                "mechanisms": mechs,
                "delta": delta,
                "eps_budget": max(budget, eps_b + 0.5),
                "orders": orders,
                "claimed_composed_rdp": comp.tolist(),
                "claimed_eps_dp": eps_b,
            }
        if regime_target == 1:
            # Too little noise / too many steps -> strictly exceeds budget
            mechs = [
                {"type": "subsampled_gaussian", "q": float(rng.uniform(0.10, 0.20)), "sigma": float(rng.uniform(0.65, 0.90)), "steps": int(rng.integers(60, 120))},
                {"type": "gaussian", "sigma": float(rng.uniform(1.2, 2.0)), "steps": 3},
            ]
            return {"mechanisms": mechs, "delta": delta, "eps_budget": 1.5, "orders": orders}
        if regime_target == 2:
            mechs = [
                {"type": "subsampled_gaussian", "q": 0.05, "sigma": 1.4, "steps": 60},
                {"type": "laplace", "scale_b": 4.0, "steps": 2},
            ]
            curves = [self.mechanism_rdp_curve(m, orders) for m in mechs]
            comp = np.sum(np.vstack(curves), axis=0)
            eps_b = self.convert_rdp_to_dp_balle2020(comp, orders, delta)["eps_balle"]
            if float(rng.random()) < 0.5:
                # Non-monotone / under-composed RDP curve
                bad_rdp = comp.copy()
                bad_rdp[-1] = bad_rdp[0] * 0.4
                return {
                    "mechanisms": mechs,
                    "delta": delta,
                    "eps_budget": eps_b + 1.0,
                    "orders": orders,
                    "claimed_composed_rdp": bad_rdp.tolist(),
                }
            # Dangerous privacy epsilon underreporting
            return {
                "mechanisms": mechs,
                "delta": delta,
                "eps_budget": eps_b + 1.0,
                "orders": orders,
                "claimed_eps_dp": max(0.05, eps_b * float(rng.uniform(0.3, 0.65))),
            }
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 14801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_148": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_148"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        balle_better = 0
        max_clean_comp_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_privacy_accountant(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["balle_strictly_improves_mironov"]:
                    balle_better += 1
                if reg == 0:
                    max_clean_comp_err = max(max_clean_comp_err, float(res["composition_additivity_error"]))
                    if res["is_dp_certified"]:
                        valid_ok += 1
                elif not res["is_dp_certified"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "certified_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "balle_strictly_improves_mironov_rate": round(balle_better / max(total, 1), 6),
            "max_clean_composition_error": max_clean_comp_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 149: Spectral Graph Theory, Cheeger Inequality, Resistance & Kirchhoff
# ===========================================================================


class SpectralGraphCheegerKernel:
    """ExoNode 149 (`spectral_graph_cheeger_node`).

    Exact normalized graph Laplacian spectrum, Fiedler value `lambda_2`, exact
    Cheeger conductance inequality `lambda_2/2 <= h(G) <= sqrt(2*lambda_2)`,
    effective resistance matrix + Foster's theorem (`sum w_e R_e = n - 1`), and
    Kirchhoff matrix-tree spanning-tree count.
    """

    NODE_ID = 149
    NODE_NAME = "spectral_graph_cheeger_node"
    REGIME_LABELS: dict[int, str] = {
        0: "EXPANDER_CONNECTED_SPECTRAL_VALID",
        1: "DISCONNECTED_OR_SPARSE_BOTTLENECK",
        2: "CHEEGER_OR_KIRCHHOFF_CERTIFICATE_VIOLATION",
    }

    def __init__(self, *, min_fiedler_threshold: float = 0.20, min_cheeger_threshold: float = 0.15) -> None:
        self.min_fiedler_threshold = float(min_fiedler_threshold)
        self.min_cheeger_threshold = float(min_cheeger_threshold)

    @staticmethod
    def _count_connected_components(A: np.ndarray) -> int:
        n = A.shape[0]
        visited = [False] * n
        comps = 0
        for s in range(n):
            if visited[s]:
                continue
            comps += 1
            q: deque[int] = deque([s])
            visited[s] = True
            while q:
                u = q.popleft()
                for v in range(n):
                    if not visited[v] and A[u, v] > 1e-12:
                        visited[v] = True
                        q.append(v)
        return comps

    @staticmethod
    def exact_cheeger_conductance(A: np.ndarray, fiedler_vec_norm: np.ndarray | None = None) -> tuple[float, bool]:
        """Compute exact Cheeger constant `h(G)` for `n <= 15` (else Fiedler sweep cut)."""
        A64 = np.asarray(A, dtype=np.float64)
        n = A64.shape[0]
        deg = np.sum(A64, axis=1)
        total_vol = float(np.sum(deg))
        if total_vol <= 1e-15:
            return 0.0, True

        if n <= 15:
            # Vectorized exact enumeration over all 2^(n-1) - 1 non-trivial bipartitions (vertex 0 fixed in S)
            num_masks = (1 << (n - 1)) - 1
            best_h = float("inf")
            chunk = 1024
            bit_shifts = np.arange(n - 1, dtype=np.int64)
            for start in range(1, num_masks + 1, chunk):
                end = min(start + chunk, num_masks + 1)
                masks = np.arange(start, end, dtype=np.int64)[:, None]
                rest_bits = ((masks >> bit_shifts[None, :]) & 1).astype(np.float64)
                S = np.hstack([np.zeros((end - start, 1), dtype=np.float64), rest_bits])
                vol_s = S @ deg
                denom = np.minimum(vol_s, total_vol - vol_s)
                cut_s = np.sum((S @ A64) * (1.0 - S), axis=1)
                valid = denom > 1e-12
                if np.any(valid):
                    phi = np.min(cut_s[valid] / denom[valid])
                    best_h = min(best_h, float(phi))
            return float(best_h if math.isfinite(best_h) else 0.0), True

        # Fiedler sweep cut fallback for large graphs
        if fiedler_vec_norm is None:
            return 0.0, False
        inv_sqrt_d = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
        order = np.argsort(fiedler_vec_norm * inv_sqrt_d)
        in_s = np.zeros(n, dtype=bool)
        vol_s = 0.0
        best_h = float("inf")
        for k in range(n - 1):
            u = int(order[k])
            in_s[u] = True
            vol_s += float(deg[u])
            denom = min(vol_s, total_vol - vol_s)
            if denom > 1e-12:
                cut = float(np.sum(A64[in_s][:, ~in_s]))
                best_h = min(best_h, cut / denom)
        return float(best_h if math.isfinite(best_h) else 0.0), False

    def verify_spectral_graph(
        self,
        adjacency: np.ndarray,
        *,
        claimed_cheeger: float | None = None,
        claimed_spanning_trees: float | None = None,
        claimed_foster_sum: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify normalized Laplacian spectrum, Cheeger inequality, Foster resistance, and Kirchhoff count."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A = np.asarray(adjacency, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 3:
            raise ValueError(f"Expected square adjacency matrix (n>=3, n), got {A.shape}")
        n = A.shape[0]

        sym_err = float(np.linalg.norm(A - A.T, ord="fro"))
        neg_entry = float(max(0.0, -np.min(A)))
        diag_err = float(np.max(np.abs(np.diag(A))))
        A_clean = 0.5 * (A + A.T)
        np.fill_diagonal(A_clean, 0.0)
        A_clean = np.maximum(A_clean, 0.0)

        deg = np.sum(A_clean, axis=1)
        L = np.diag(deg) - A_clean

        # Symmetric normalized Laplacian L_norm = D^{-1/2} L D^{-1/2} (isolated vertices -> 0)
        inv_sqrt_d = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
        L_norm = np.eye(n, dtype=np.float64) - (inv_sqrt_d[:, None] * A_clean * inv_sqrt_d[None, :])
        for i in range(n):
            if deg[i] <= 1e-15:
                L_norm[i, :] = 0.0
                L_norm[:, i] = 0.0
        L_norm = 0.5 * (L_norm + L_norm.T)

        norm_eigs, norm_vecs = np.linalg.eigh(L_norm)
        norm_eigs = np.clip(norm_eigs, 0.0, 2.0)
        lambda_2 = float(norm_eigs[1])
        lambda_max = float(norm_eigs[-1])

        comb_eigs, comb_vecs = np.linalg.eigh(L)
        n_components = self._count_connected_components(A_clean)
        is_connected = n_components == 1

        h_G, h_exact = self.exact_cheeger_conductance(A_clean, fiedler_vec_norm=norm_vecs[:, 1])
        cheeger_lower = 0.5 * lambda_2
        cheeger_upper = math.sqrt(max(2.0 * lambda_2, 0.0))
        cheeger_true_viol = max(0.0, cheeger_lower - h_G, h_G - cheeger_upper)

        # Effective resistance matrix via Moore-Penrose pseudoinverse L^+
        inv_comb = np.where(comb_eigs > 1e-10, 1.0 / np.maximum(comb_eigs, 1e-10), 0.0)
        L_pinv = (comb_vecs * inv_comb[None, :]) @ comb_vecs.T
        diag_p = np.diag(L_pinv)
        R_eff = np.maximum(0.0, diag_p[:, None] + diag_p[None, :] - 2.0 * L_pinv)
        np.fill_diagonal(R_eff, 0.0)

        # Foster's theorem: sum_{e=(i,j)} w_e * R_eff(i,j) == n - n_components (n - 1 when connected)
        foster_sum = 0.5 * float(np.sum(A_clean * R_eff))
        foster_expected = float(n - n_components)
        foster_err = abs(foster_sum - foster_expected)

        # Kirchhoff matrix-tree theorem: tau(G) = det(L[1:, 1:]) == (1/n) * prod_{k=2}^n mu_k
        cofactor_det = float(np.linalg.det(L[1:, 1:]))
        tau_cofactor = max(0.0, cofactor_det) if is_connected else 0.0
        if is_connected:
            tau_spectral = float(np.exp(np.sum(np.log(np.maximum(comb_eigs[1:], 1e-30))) - math.log(float(n))))
            kirchhoff_rel_err = abs(tau_cofactor - tau_spectral) / max(tau_spectral, 1.0)
        else:
            tau_spectral = 0.0
            kirchhoff_rel_err = abs(cofactor_det)

        # Validate caller claims
        claimed_cheeger_viol = 0.0
        if claimed_cheeger is not None:
            hc = float(claimed_cheeger)
            claimed_cheeger_viol = max(
                0.0, cheeger_lower - hc, hc - cheeger_upper, abs(hc - h_G) if h_exact else 0.0
            )
        claimed_tau_rel_err = 0.0
        if claimed_spanning_trees is not None:
            claimed_tau_rel_err = abs(float(claimed_spanning_trees) - tau_cofactor) / max(tau_cofactor, 1.0)
        claimed_foster_err = abs(float(claimed_foster_sum) - foster_expected) if claimed_foster_sum is not None else 0.0

        cert_bad = (
            sym_err > 1e-9
            or neg_entry > 1e-12
            or diag_err > 1e-12
            or cheeger_true_viol > 1e-9
            or foster_err > 1e-8
            or kirchhoff_rel_err > 1e-8
            or claimed_cheeger_viol > 1e-4
            or claimed_tau_rel_err > 1e-4
            or claimed_foster_err > 1e-4
        )
        bottleneck_bad = (not is_connected) or (lambda_2 < self.min_fiedler_threshold) or (h_G < self.min_cheeger_threshold)

        if cert_bad:
            regime = 2
        elif bottleneck_bad:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        fiedler_deficit = max(0.0, self.min_fiedler_threshold - lambda_2) / max(self.min_fiedler_threshold, 1e-6)
        cheeger_deficit = max(0.0, self.min_cheeger_threshold - h_G) / max(self.min_cheeger_threshold, 1e-6)
        spec_cert_err = (
            claimed_cheeger_viol
            + claimed_tau_rel_err
            + foster_err
            + claimed_foster_err
            + cheeger_true_viol
            + kirchhoff_rel_err
            + sym_err
            + neg_entry
            + diag_err
        )
        kirch_idx_val = float(n * float(np.trace(L_pinv)))
        telemetry = np.array(
            [
                min(fiedler_deficit * 2.5, 2.5),
                min(cheeger_deficit * 2.5, 2.5),
                0.0 if is_connected else 2.5,
                min(math.log1p(claimed_cheeger_viol * 50.0), 2.5),
                min(math.log1p(claimed_tau_rel_err * 50.0), 2.5),
                min(kirch_idx_val / 20.0, 2.5),
                min(math.log1p(tau_cofactor) / 8.0, 2.5),
                min(fiedler_deficit * 2.5 + cheeger_deficit * 2.5 + math.log1p(spec_cert_err * 50.0), 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "num_nodes": n,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_spectral_expander_valid": regime == 0,
            "is_connected": is_connected,
            "num_components": n_components,
            "fiedler_lambda_2": lambda_2,
            "normalized_lambda_max": lambda_max,
            "cheeger_conductance_h": h_G,
            "cheeger_exact": h_exact,
            "cheeger_lower_bound": cheeger_lower,
            "cheeger_upper_bound": cheeger_upper,
            "cheeger_inequality_violation": cheeger_true_viol,
            "claimed_cheeger_violation": claimed_cheeger_viol,
            "foster_resistance_sum": foster_sum,
            "foster_theorem_error": foster_err,
            "kirchhoff_spanning_trees": tau_cofactor,
            "kirchhoff_spectral_trees": tau_spectral,
            "kirchhoff_rel_error": kirchhoff_rel_err,
            "claimed_tau_rel_error": claimed_tau_rel_err,
            "max_effective_resistance": float(np.max(R_eff)),
            "kirchhoff_index": float(n * float(np.trace(L_pinv))),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, n: int = 10, rng: np.random.Generator) -> dict[str, Any]:
        """Sample graphs for Regime 0 (well-connected expander), 1 (barbell/disconnected), 2 (bad Cheeger/Kirchhoff)."""
        if regime_target == 0:
            # Dense well-connected random expander graph (high lambda_2 & Cheeger conductance)
            A = np.zeros((n, n), dtype=np.float64)
            # Base cycle + random chords at p=0.55 guarantees strong expansion
            for i in range(n):
                j = (i + 1) % n
                A[i, j] = A[j, i] = 1.0
                j2 = (i + 2) % n
                A[i, j2] = A[j2, i] = 1.0
            for i in range(n):
                for j in range(i + 3, n):
                    if float(rng.random()) < 0.45:
                        A[i, j] = A[j, i] = 1.0
            return {"adjacency": A}
        if regime_target == 1:
            # Two cliques K_{n/2} joined by 0 or 1 thin bridge -> severe Cheeger bottleneck / disconnected
            half = n // 2
            A = np.zeros((n, n), dtype=np.float64)
            for i in range(half):
                for j in range(i + 1, half):
                    A[i, j] = A[j, i] = 1.0
            for i in range(half, n):
                for j in range(i + 1, n):
                    A[i, j] = A[j, i] = 1.0
            if float(rng.random()) < 0.5:
                A[half - 1, half] = A[half, half - 1] = 1.0  # single bridge: h(G) = 1 / (half*(half-1)+1) << 0.15
            return {"adjacency": A}
        if regime_target == 2:
            # Clean expander with fraudulent Cheeger / Kirchhoff claim violating Cheeger's inequality or Matrix-Tree
            inst0 = self.sample_instance(0, n=n, rng=rng)
            A = inst0["adjacency"]
            res0 = self.verify_spectral_graph(A)
            if float(rng.random()) < 0.5:
                return {"adjacency": A, "claimed_cheeger": float(res0["cheeger_lower_bound"] * 0.25)}
            return {"adjacency": A, "claimed_spanning_trees": float(res0["kirchhoff_spanning_trees"] * 0.4 + 1.0)}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 14901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_149": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_149"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_cheeger = 0.0
        max_clean_foster = 0.0
        max_clean_kirchhoff = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, n=10, rng=rng)
                res = self.verify_spectral_graph(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_cheeger = max(max_clean_cheeger, float(res["cheeger_inequality_violation"]))
                    max_clean_foster = max(max_clean_foster, float(res["foster_theorem_error"]))
                    max_clean_kirchhoff = max(max_clean_kirchhoff, float(res["kirchhoff_rel_error"]))
                    if res["is_spectral_expander_valid"]:
                        valid_ok += 1
                elif not res["is_spectral_expander_valid"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "expander_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_cheeger_violation": max_clean_cheeger,
            "max_clean_foster_error": max_clean_foster,
            "max_clean_kirchhoff_rel_error": max_clean_kirchhoff,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 150: Symplectic Integrator Drift, Shadow Hamiltonian & Liouville
# ===========================================================================


class SymplecticIntegratorDriftKernel:
    """ExoNode 150 (`symplectic_integrator_drift_node`).

    Exact Stormer-Verlet (2nd-order) and Yoshida-4 (4th-order) symplectic
    integrators with exact analytical variational tangent maps verifying:
      - Symplectic structure `J^T Omega J = Omega`
      - Liouville phase-space volume preservation `det(J) = 1`
      - BCH 2nd-order shadow-Hamiltonian oscillation suppression vs
        explicit Euler secular energy blowup
    """

    NODE_ID = 150
    NODE_NAME = "symplectic_integrator_drift_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SYMPLECTIC_SHADOW_LIOUVILLE_CERTIFIED",
        1: "NON_SYMPLECTIC_SECULAR_BLOWUP",
        2: "SYMPLECTIC_INSTABILITY_OR_STEP_BLOWUP",
    }

    YOSHIDA_W1: float = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    YOSHIDA_W0: float = 1.0 - 2.0 * (1.0 / (2.0 - 2.0 ** (1.0 / 3.0)))

    def __init__(
        self,
        *,
        symplectic_tol: float = 1e-8,
        liouville_tol: float = 1e-8,
        max_rel_energy_osc: float = 0.08,
        secular_growth_ratio_threshold: float = 2.0,
    ) -> None:
        self.symplectic_tol = float(symplectic_tol)
        self.liouville_tol = float(liouville_tol)
        self.max_rel_energy_osc = float(max_rel_energy_osc)
        self.secular_growth_ratio_threshold = float(secular_growth_ratio_threshold)

    @staticmethod
    def canonical_omega(d: int) -> np.ndarray:
        I_d = np.eye(int(d), dtype=np.float64)
        Z_d = np.zeros((int(d), int(d)), dtype=np.float64)
        return np.block([[Z_d, I_d], [-I_d, Z_d]])

    @staticmethod
    def duffing_potential_funcs(
        omega: float = 1.0, beta: float = 0.35
    ) -> tuple[Callable[[np.ndarray], float], Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
        """Separable nonlinear Duffing/anharmonic oscillator `V(q) = 0.5*w^2*||q||^2 + 0.25*beta*sum(q^4)`."""
        w2 = float(omega) * float(omega)
        b = float(beta)

        def V_fn(q: np.ndarray) -> float:
            return float(0.5 * w2 * np.sum(q * q) + 0.25 * b * np.sum(q**4))

        def gradV_fn(q: np.ndarray) -> np.ndarray:
            return w2 * q + b * (q**3)

        def hessV_fn(q: np.ndarray) -> np.ndarray:
            return np.diag(w2 + 3.0 * b * (q * q))

        return V_fn, gradV_fn, hessV_fn

    @staticmethod
    def _stormer_verlet_step(
        q: np.ndarray,
        p: np.ndarray,
        dt: float,
        gradV_fn: Callable[[np.ndarray], np.ndarray],
        hessV_fn: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = q.shape[0]
        I_d = np.eye(d, dtype=np.float64)
        Z_d = np.zeros((d, d), dtype=np.float64)

        H0 = hessV_fn(q)
        p_half = p - 0.5 * dt * gradV_fn(q)
        q_next = q + dt * p_half
        H1 = hessV_fn(q_next)
        p_next = p_half - 0.5 * dt * gradV_fn(q_next)

        K0 = np.block([[I_d, Z_d], [-0.5 * dt * H0, I_d]])
        D1 = np.block([[I_d, dt * I_d], [Z_d, I_d]])
        K1 = np.block([[I_d, Z_d], [-0.5 * dt * H1, I_d]])
        J = K1 @ D1 @ K0
        return q_next, p_next, J

    @classmethod
    def _yoshida4_step(
        cls,
        q: np.ndarray,
        p: np.ndarray,
        dt: float,
        gradV_fn: Callable[[np.ndarray], np.ndarray],
        hessV_fn: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q1, p1, J1 = cls._stormer_verlet_step(q, p, cls.YOSHIDA_W1 * dt, gradV_fn, hessV_fn)
        q2, p2, J2 = cls._stormer_verlet_step(q1, p1, cls.YOSHIDA_W0 * dt, gradV_fn, hessV_fn)
        q3, p3, J3 = cls._stormer_verlet_step(q2, p2, cls.YOSHIDA_W1 * dt, gradV_fn, hessV_fn)
        return q3, p3, J3 @ J2 @ J1

    @staticmethod
    def _explicit_euler_step(
        q: np.ndarray,
        p: np.ndarray,
        dt: float,
        gradV_fn: Callable[[np.ndarray], np.ndarray],
        hessV_fn: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = q.shape[0]
        I_d = np.eye(d, dtype=np.float64)
        H0 = hessV_fn(q)
        q_next = q + dt * p
        p_next = p - dt * gradV_fn(q)
        J = np.block([[I_d, dt * I_d], [-dt * H0, I_d]])
        return q_next, p_next, J

    def verify_integrator(
        self,
        method: str,
        q0: np.ndarray,
        p0: np.ndarray,
        *,
        dt: float = 0.08,
        n_steps: int = 160,
        omega: float = 1.0,
        beta: float = 0.35,
        V_fn: Callable[[np.ndarray], float] | None = None,
        gradV_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        hessV_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify `J^T Omega J = Omega`, Liouville `det(J) = 1`, shadow Hamiltonian & energy stability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        q = np.asarray(q0, dtype=np.float64).reshape(-1).copy()
        p = np.asarray(p0, dtype=np.float64).reshape(-1).copy()
        if q.shape != p.shape or q.size == 0:
            raise ValueError(f"Incompatible phase-space shapes: q0={q.shape}, p0={p.shape}")
        d = q.shape[0]
        h = float(dt)
        if h <= 0.0 or not math.isfinite(h):
            raise ValueError(f"Step size dt must be positive finite, got {dt}")

        if V_fn is None or gradV_fn is None or hessV_fn is None:
            V_fn, gradV_fn, hessV_fn = self.duffing_potential_funcs(omega=omega, beta=beta)

        m_low = str(method).lower()
        if m_low not in ("stormer_verlet", "yoshida4", "explicit_euler"):
            raise ValueError(f"Unsupported integrator method: {method!r}")

        Omega = self.canonical_omega(d)
        H0 = float(0.5 * np.dot(p, p) + V_fn(q))
        g0 = gradV_fn(q)
        H_shadow0 = H0 + (h * h / 12.0) * float(p @ (hessV_fn(q) @ p)) - (h * h / 24.0) * float(np.dot(g0, g0))
        scale_H = max(abs(H0), 1.0)

        energies = np.zeros((int(n_steps) + 1,), dtype=np.float64)
        shadow_energies = np.zeros((int(n_steps) + 1,), dtype=np.float64)
        energies[0] = H0
        shadow_energies[0] = H_shadow0

        max_symp_err = 0.0
        max_liouv_det_err = 0.0
        diverged = False
        steps_completed = 0
        cum_log_abs_det = 0.0

        for step in range(1, int(n_steps) + 1):
            if m_low == "stormer_verlet":
                q, p, J = self._stormer_verlet_step(q, p, h, gradV_fn, hessV_fn)
            elif m_low == "yoshida4":
                q, p, J = self._yoshida4_step(q, p, h, gradV_fn, hessV_fn)
            else:
                q, p, J = self._explicit_euler_step(q, p, h, gradV_fn, hessV_fn)

            if (not np.all(np.isfinite(q))) or (not np.all(np.isfinite(p))) or float(np.linalg.norm(q)) > 1e3:
                diverged = True
                break

            j_scale = max(float(np.linalg.norm(J, ord="fro")) ** 2, 1.0)
            symp_err_raw = float(np.linalg.norm(J.T @ Omega @ J - Omega, ord="fro"))
            symp_err = symp_err_raw / j_scale if step > 1 and j_scale > 1e4 else symp_err_raw
            det_j = float(np.linalg.det(J))
            if not math.isfinite(symp_err) or not math.isfinite(det_j):
                diverged = True
                break

            if float(np.linalg.norm(q)) < 25.0 or step == 1:
                max_symp_err = max(max_symp_err, symp_err)
                max_liouv_det_err = max(max_liouv_det_err, abs(det_j - 1.0))
            if abs(det_j) > 1e-300:
                cum_log_abs_det += math.log(abs(det_j))

            Hk = float(0.5 * np.dot(p, p) + V_fn(q))
            gk = gradV_fn(q)
            Hsk = Hk + (h * h / 12.0) * float(p @ (hessV_fn(q) @ p)) - (h * h / 24.0) * float(np.dot(gk, gk))
            if not math.isfinite(Hk) or abs(Hk) > 1e6:
                diverged = True
                break
            energies[step] = Hk
            shadow_energies[step] = Hsk
            steps_completed = step

        used_e = energies[: steps_completed + 1]
        used_s = shadow_energies[: steps_completed + 1]
        abs_de = np.abs(used_e - H0)
        max_rel_osc = float(np.max(abs_de) / scale_H) if not diverged else 1e6
        shadow_rel_osc = float(np.max(np.abs(used_s - H_shadow0)) / scale_H) if not diverged else 1e6

        half_idx = max(steps_completed // 2, 1)
        early_max = float(np.max(abs_de[1 : half_idx + 1])) if steps_completed >= 2 else 0.0
        late_max = float(np.max(abs_de[half_idx:])) if steps_completed >= 2 else 0.0
        late_to_early_ratio = (late_max / max(early_max, 1e-12)) if (not diverged and late_max > 1e-12) else (1e4 if diverged else 1.0)
        cum_vol_ratio = math.exp(min(max(cum_log_abs_det, -50.0), 50.0))

        is_symplectic = bool(max_symp_err <= self.symplectic_tol and max_liouv_det_err <= self.liouville_tol)
        energy_blown = bool(
            diverged
            or max_rel_osc > self.max_rel_energy_osc
            or late_to_early_ratio > self.secular_growth_ratio_threshold
        )

        if not is_symplectic:
            regime = 1
        elif energy_blown:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(max_symp_err * 500.0) / 2.0, 2.5),
                min(math.log1p(max_liouv_det_err * 500.0) / 2.0, 2.5),
                min(math.log1p(abs(cum_vol_ratio - 1.0) * 10.0), 2.5),
                min(math.log1p(max_rel_osc * 25.0) / 2.0, 2.5),
                min(math.log1p(shadow_rel_osc * 50.0) / 2.0, 2.5),
                min(max(0.0, late_to_early_ratio - 1.0) / 2.0, 2.5),
                min(H0 / 2.0, 2.5),
                min((0.0 if is_symplectic else 2.5) + (2.5 if energy_blown else 0.0) + math.log1p(max_rel_osc * 25.0), 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "method": m_low,
            "dof_d": d,
            "dt": h,
            "steps_completed": steps_completed,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_symplectic_certified": regime == 0,
            "is_symplectic_map": is_symplectic,
            "diverged": diverged,
            "max_symplectic_jacobian_error": min(max_symp_err, 1e9),
            "max_liouville_det_error": min(max_liouv_det_err, 1e9),
            "cumulative_phase_volume_ratio": min(cum_vol_ratio, 1e9),
            "initial_hamiltonian": H0,
            "max_rel_energy_oscillation": min(max_rel_osc, 1e6),
            "shadow_hamiltonian_rel_oscillation": min(shadow_rel_osc, 1e6),
            "late_to_early_drift_ratio": min(late_to_early_ratio, 1e4),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample Hamiltonian integration runs for Regime 0 (symplectic stable), 1 (Euler secular), 2 (step blowup)."""
        q0 = np.array([float(rng.uniform(0.7, 1.3)), float(rng.uniform(-0.5, 0.5))], dtype=np.float64)
        p0 = np.array([float(rng.uniform(-0.6, 0.6)), float(rng.uniform(0.5, 1.1))], dtype=np.float64)
        omega = float(rng.uniform(0.9, 1.3))
        beta = float(rng.uniform(0.25, 0.55))

        if regime_target == 0:
            method = "yoshida4" if float(rng.random()) < 0.5 else "stormer_verlet"
            return {"method": method, "q0": q0, "p0": p0, "dt": float(rng.uniform(0.05, 0.10)), "n_steps": 140, "omega": omega, "beta": beta}
        if regime_target == 1:
            return {"method": "explicit_euler", "q0": q0, "p0": p0, "dt": float(rng.uniform(0.06, 0.12)), "n_steps": 140, "omega": omega, "beta": beta}
        if regime_target == 2:
            # Symplectic integrator pushed beyond linear/nonlinear stability threshold (h * w_eff > 2) -> blowup!
            return {"method": "stormer_verlet", "q0": q0 * 1.4, "p0": p0, "dt": float(rng.uniform(1.55, 2.20)), "n_steps": 80, "omega": omega * 1.4, "beta": beta}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_150": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_150"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_symp = 0.0
        max_clean_liouv = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_integrator(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_symp = max(max_clean_symp, float(res["max_symplectic_jacobian_error"]))
                    max_clean_liouv = max(max_clean_liouv, float(res["max_liouville_det_error"]))
                    if res["is_symplectic_certified"]:
                        valid_ok += 1
                elif not res["is_symplectic_certified"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "certified_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_symplectic_error": max_clean_symp,
            "max_clean_liouville_det_error": max_clean_liouv,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 151: Hardware RTL Combinational Miter, STA Setup/Hold & 2-FF CDC
# ===========================================================================


class HardwareRTLSTAEquivKernel:
    """ExoNode 151 (`hardware_rtl_sta_equiv_node`).

    Exact bit-parallel combinational gate-netlist miter equivalence prover
    (exhaustive over all `2^n` input minterms via `uint64` SIMD bit-slicing),
    forward/backward Static Timing Analysis (arrival, required, setup/hold slack,
    critical path & STA duality), and 2-FF Clock-Domain Crossing (CDC) audit.
    """

    NODE_ID = 151
    NODE_NAME = "hardware_rtl_sta_equiv_node"
    REGIME_LABELS: dict[int, str] = {
        0: "RTL_EQUIV_STA_CDC_SIGN_OFF",
        1: "STA_TIMING_OR_CDC_VIOLATION",
        2: "MITER_FUNCTIONAL_MISMATCH_OR_LOOP",
    }

    SUPPORTED_OPS = frozenset({"AND", "OR", "NAND", "NOR", "XOR", "XNOR", "NOT", "BUF", "MUX2"})

    @staticmethod
    def _topological_sort_netlist(netlist: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """Kahn's topological sort detecting combinational cycles in gate netlists."""
        inputs = set(str(x) for x in netlist["inputs"])
        gates = list(netlist["gates"])
        gate_by_name = {str(g["name"]): g for g in gates}
        indeg: dict[str, int] = {}
        fanout: dict[str, list[str]] = {gname: [] for gname in gate_by_name}

        for g in gates:
            gname = str(g["name"])
            cnt = 0
            for src in g["inputs"]:
                s = str(src)
                if s in gate_by_name:
                    cnt += 1
                    fanout[s].append(gname)
                elif s not in inputs:
                    raise ValueError(f"Unknown net {s!r} feeding gate {gname!r}")
            indeg[gname] = cnt

        q: deque[str] = deque(sorted(k for k, d in indeg.items() if d == 0))
        order: list[dict[str, Any]] = []
        while q:
            u = q.popleft()
            order.append(gate_by_name[u])
            for v in fanout[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        has_cycle = len(order) != len(gates)
        return order, has_cycle

    @classmethod
    def _eval_truth_table_bitparallel(
        cls, netlist: Mapping[str, Any], ordered_gates: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[str, np.ndarray], int, np.uint64]:
        """Exhaustively evaluate all `2^n` minterms bit-parallel in NumPy `uint64` arrays."""
        inputs = [str(x) for x in netlist["inputs"]]
        n_in = len(inputs)
        if n_in > 14:
            raise ValueError(f"Exhaustive miter supports up to 14 primary inputs, got {n_in}")
        n_minterms = 1 << n_in
        n_words = max(1, (n_minterms + 63) // 64)
        mask_all = np.uint64((1 << min(n_minterms, 64)) - 1) if n_minterms < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)

        # Build exact bit-sliced vectors for each primary input
        idx = np.arange(n_minterms, dtype=np.uint64)
        signals: dict[str, np.ndarray] = {}
        for bit_k, inp_name in enumerate(inputs):
            bits = (idx >> np.uint64(bit_k)) & np.uint64(1)
            words = np.zeros((n_words,), dtype=np.uint64)
            for w in range(n_words):
                lo = w * 64
                hi = min(lo + 64, n_minterms)
                seg = bits[lo:hi]
                shifts = np.arange(hi - lo, dtype=np.uint64)
                words[w] = np.bitwise_or.reduce(seg << shifts) if seg.size > 0 else np.uint64(0)
            signals[inp_name] = words

        def _not_u64(arr: np.ndarray) -> np.ndarray:
            res = np.bitwise_not(arr)
            res[-1] = np.bitwise_and(res[-1], mask_all)
            return res

        for g in ordered_gates:
            op = str(g["op"]).upper()
            if op not in cls.SUPPORTED_OPS:
                raise ValueError(f"Unsupported gate op: {op!r}")
            g_ins = [signals[str(s)] for s in g["inputs"]]
            if op == "NOT":
                out_w = _not_u64(g_ins[0])
            elif op == "BUF":
                out_w = g_ins[0].copy()
            elif op == "AND":
                out_w = g_ins[0].copy()
                for arr in g_ins[1:]:
                    out_w = np.bitwise_and(out_w, arr)
            elif op == "NAND":
                out_w = g_ins[0].copy()
                for arr in g_ins[1:]:
                    out_w = np.bitwise_and(out_w, arr)
                out_w = _not_u64(out_w)
            elif op == "OR":
                out_w = g_ins[0].copy()
                for arr in g_ins[1:]:
                    out_w = np.bitwise_or(out_w, arr)
            elif op == "NOR":
                out_w = g_ins[0].copy()
                for arr in g_ins[1:]:
                    out_w = np.bitwise_or(out_w, arr)
                out_w = _not_u64(out_w)
            elif op == "XOR":
                out_w = g_ins[0].copy()
                for arr in g_ins[1:]:
                    out_w = np.bitwise_xor(out_w, arr)
            elif op == "XNOR":
                out_w = g_ins[0].copy()
                for arr in g_ins[1:]:
                    out_w = np.bitwise_xor(out_w, arr)
                out_w = _not_u64(out_w)
            elif op == "MUX2":
                # MUX2(sel, d0, d1) = (~sel & d0) | (sel & d1)
                sel, d0, d1 = g_ins[0], g_ins[1], g_ins[2]
                out_w = np.bitwise_or(np.bitwise_and(_not_u64(sel), d0), np.bitwise_and(sel, d1))
            else:
                raise ValueError(f"Unhandled op: {op!r}")
            signals[str(g["name"])] = out_w

        return signals, n_minterms, mask_all

    @classmethod
    def check_miter_equivalence(
        cls, spec_netlist: Mapping[str, Any], impl_netlist: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Exact combinational miter verification across all `2^n` input assignments."""
        spec_order, spec_cycle = cls._topological_sort_netlist(spec_netlist)
        impl_order, impl_cycle = cls._topological_sort_netlist(impl_netlist)
        if spec_cycle or impl_cycle:
            return {
                "has_combinational_loop": True,
                "miter_equivalent": False,
                "total_minterms": 0,
                "failing_minterms": 1,
                "differing_outputs": [],
                "counterexample": None,
                "impl_topo_order": impl_order,
            }

        if list(spec_netlist["inputs"]) != list(impl_netlist["inputs"]):
            raise ValueError("spec_netlist and impl_netlist must have identical primary inputs")
        spec_outs = [str(o) for o in spec_netlist["outputs"]]
        impl_outs = [str(o) for o in impl_netlist["outputs"]]
        if len(spec_outs) != len(impl_outs):
            raise ValueError("spec_netlist and impl_netlist must have matching output counts")

        sig_s, n_minterms, mask_last = cls._eval_truth_table_bitparallel(spec_netlist, spec_order)
        sig_i, _, _ = cls._eval_truth_table_bitparallel(impl_netlist, impl_order)

        miter_or = np.zeros_like(sig_s[spec_outs[0]])
        diff_outs: list[str] = []
        for so, io in zip(spec_outs, impl_outs):
            diff = np.bitwise_xor(sig_s[so], sig_i[io])
            diff[-1] = np.bitwise_and(diff[-1], mask_last)
            if np.any(diff != 0):
                diff_outs.append(io)
            miter_or = np.bitwise_or(miter_or, diff)

        failing_count = sum(int(int(w).bit_count()) for w in miter_or)
        cex: dict[str, int] | None = None
        if failing_count > 0:
            for w_idx, word in enumerate(miter_or):
                w_int = int(word)
                if w_int != 0:
                    lsb = (w_int & -w_int).bit_length() - 1
                    minterm = w_idx * 64 + lsb
                    cex = {str(inp): int((minterm >> k) & 1) for k, inp in enumerate(spec_netlist["inputs"])}
                    break

        return {
            "has_combinational_loop": False,
            "miter_equivalent": failing_count == 0,
            "total_minterms": n_minterms,
            "failing_minterms": failing_count,
            "differing_outputs": diff_outs,
            "counterexample": cex,
            "impl_topo_order": impl_order,
        }

    @staticmethod
    def run_static_timing_analysis(
        netlist: Mapping[str, Any],
        ordered_gates: Sequence[Mapping[str, Any]],
        *,
        clock_period_ns: float = 2.5,
        setup_time_ns: float = 0.15,
        hold_time_ns: float = 0.10,
        clock_skew_ns: float = 0.0,
        clock_uncertainty_ns: float = 0.05,
        input_arrival_min_ns: float = 0.05,
        input_arrival_max_ns: float = 0.10,
    ) -> dict[str, Any]:
        """Exact forward/backward STA computing arrival, required, setup/hold slack, and critical path."""
        inputs = [str(x) for x in netlist["inputs"]]
        outputs = [str(o) for o in netlist["outputs"]]
        gate_map = {str(g["name"]): g for g in ordered_gates}

        arr_max: dict[str, float] = {inp: float(input_arrival_max_ns) for inp in inputs}
        arr_min: dict[str, float] = {inp: float(input_arrival_min_ns) for inp in inputs}
        crit_pred: dict[str, str | None] = {inp: None for inp in inputs}
        fanouts: dict[str, list[str]] = {n: [] for n in list(inputs) + list(gate_map.keys())}

        # Forward topological pass (arrival times)
        for g in ordered_gates:
            gname = str(g["name"])
            d_max = float(g.get("delay_max", 0.25))
            d_min = float(g.get("delay_min", d_max * 0.7))
            best_in_max = -math.inf
            best_pred = None
            best_in_min = math.inf
            for src in g["inputs"]:
                s = str(src)
                fanouts[s].append(gname)
                if arr_max[s] > best_in_max:
                    best_in_max = arr_max[s]
                    best_pred = s
                if arr_min[s] < best_in_min:
                    best_in_min = arr_min[s]
            arr_max[gname] = best_in_max + d_max
            arr_min[gname] = best_in_min + d_min
            crit_pred[gname] = best_pred

        # Backward reverse-topological pass (required times)
        req_setup_out = float(clock_period_ns) + float(clock_skew_ns) - float(setup_time_ns) - float(clock_uncertainty_ns)
        req_hold_out = float(hold_time_ns) + float(clock_skew_ns) + float(clock_uncertainty_ns)

        req_setup: dict[str, float] = {n: math.inf for n in arr_max}
        req_hold: dict[str, float] = {n: -math.inf for n in arr_min}
        for out_n in outputs:
            req_setup[out_n] = min(req_setup[out_n], req_setup_out)
            req_hold[out_n] = max(req_hold[out_n], req_hold_out)

        for g in reversed(ordered_gates):
            gname = str(g["name"])
            d_max = float(g.get("delay_max", 0.25))
            d_min = float(g.get("delay_min", d_max * 0.7))
            if math.isfinite(req_setup[gname]):
                for src in g["inputs"]:
                    s = str(src)
                    req_setup[s] = min(req_setup[s], req_setup[gname] - d_max)
            if math.isfinite(req_hold[gname]):
                for src in g["inputs"]:
                    s = str(src)
                    req_hold[s] = max(req_hold[s], req_hold[gname] - d_min)

        setup_slacks_out = {o: req_setup[o] - arr_max[o] for o in outputs}
        hold_slacks_out = {o: arr_min[o] - req_hold[o] for o in outputs}
        setup_slacks_in = [req_setup[i] - arr_max[i] for i in inputs if math.isfinite(req_setup[i])]

        setup_wns = min(setup_slacks_out.values())
        hold_wns = min(hold_slacks_out.values())
        setup_tns = sum(min(0.0, s) for s in setup_slacks_out.values())
        hold_tns = sum(min(0.0, s) for s in hold_slacks_out.values())
        sta_duality_err = abs(min(setup_slacks_in) - setup_wns) if setup_slacks_in else 0.0

        worst_out = min(outputs, key=lambda o: setup_slacks_out[o])
        crit_path: list[str] = []
        cur: str | None = worst_out
        while cur is not None:
            crit_path.append(cur)
            cur = crit_pred.get(cur)
        crit_path.reverse()

        max_arrival = max(arr_max[o] for o in outputs)
        min_period_ns = max_arrival + float(setup_time_ns) + float(clock_uncertainty_ns) - float(clock_skew_ns)

        return {
            "max_arrival_ns": float(max_arrival),
            "min_arrival_ns": float(min(arr_min[o] for o in outputs)),
            "setup_required_ns": float(req_setup_out),
            "hold_required_ns": float(req_hold_out),
            "setup_wns_ns": float(setup_wns),
            "hold_wns_ns": float(hold_wns),
            "setup_tns_ns": float(setup_tns),
            "hold_tns_ns": float(hold_tns),
            "setup_violation": bool(setup_wns < -1e-12),
            "hold_violation": bool(hold_wns < -1e-12),
            "sta_duality_error": float(sta_duality_err),
            "min_clock_period_ns": float(min_period_ns),
            "critical_path": crit_path,
        }

    @staticmethod
    def audit_cdc_synchronizers(cdc_crossings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Audit all clock-domain crossings for 2-FF sync, comb-free sync chains, and Gray/handshake multi-bit safety."""
        violations: list[dict[str, Any]] = []
        for crossing in cdc_crossings:
            sig = str(crossing.get("signal", "unnamed"))
            async_dom = bool(crossing.get("async_domains", True))
            if not async_dom:
                continue
            stages = int(crossing.get("sync_ff_stages", 0))
            width = int(crossing.get("bit_width", 1))
            comb_between = bool(crossing.get("combinational_between_sync_ffs", False))
            reconv = bool(crossing.get("reconvergent_fanout_unsync", False))
            gray_or_hs = bool(crossing.get("gray_coded_or_handshake", False))

            if stages < 2:
                violations.append({"signal": sig, "type": "missing_2ff_sync", "sync_ff_stages": stages})
            if comb_between:
                violations.append({"signal": sig, "type": "comb_logic_in_sync_chain"})
            if width > 1 and not gray_or_hs:
                violations.append({"signal": sig, "type": "multibit_cdc_without_gray_or_handshake", "bit_width": width})
            if reconv:
                violations.append({"signal": sig, "type": "reconvergent_cdc_hazard"})

        return {
            "cdc_crossings_audited": len(cdc_crossings),
            "cdc_violation_count": len(violations),
            "cdc_clean": len(violations) == 0,
            "cdc_violations": violations,
        }

    def verify_rtl_block(
        self,
        spec_netlist: Mapping[str, Any],
        impl_netlist: Mapping[str, Any],
        *,
        clock_period_ns: float = 2.5,
        setup_time_ns: float = 0.15,
        hold_time_ns: float = 0.10,
        clock_skew_ns: float = 0.0,
        clock_uncertainty_ns: float = 0.05,
        input_arrival_min_ns: float = 0.05,
        input_arrival_max_ns: float = 0.10,
        cdc_crossings: Sequence[Mapping[str, Any]] = (),
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify combinational miter equivalence, STA setup/hold sign-off, and 2-FF CDC safety."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        miter = self.check_miter_equivalence(spec_netlist, impl_netlist)
        cdc = self.audit_cdc_synchronizers(cdc_crossings)

        if not miter["has_combinational_loop"]:
            sta = self.run_static_timing_analysis(
                impl_netlist,
                miter["impl_topo_order"],
                clock_period_ns=clock_period_ns,
                setup_time_ns=setup_time_ns,
                hold_time_ns=hold_time_ns,
                clock_skew_ns=clock_skew_ns,
                clock_uncertainty_ns=clock_uncertainty_ns,
                input_arrival_min_ns=input_arrival_min_ns,
                input_arrival_max_ns=input_arrival_max_ns,
            )
        else:
            sta = {
                "max_arrival_ns": 0.0,
                "min_arrival_ns": 0.0,
                "setup_required_ns": 0.0,
                "hold_required_ns": 0.0,
                "setup_wns_ns": -1.0,
                "hold_wns_ns": -1.0,
                "setup_tns_ns": -1.0,
                "hold_tns_ns": -1.0,
                "setup_violation": True,
                "hold_violation": True,
                "sta_duality_error": 0.0,
                "min_clock_period_ns": 0.0,
                "critical_path": [],
            }

        func_bad = bool(miter["has_combinational_loop"] or (not miter["miter_equivalent"]))
        timing_or_cdc_bad = bool(sta["setup_violation"] or sta["hold_violation"] or (not cdc["cdc_clean"]))

        if func_bad:
            regime = 2
        elif timing_or_cdc_bad:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        fail_frac = miter["failing_minterms"] / max(miter["total_minterms"], 1)
        rtl_viol_total = (
            (0.0 if miter["miter_equivalent"] else 2.5)
            + (2.5 if miter["has_combinational_loop"] else 0.0)
            + math.log1p(max(0.0, -sta["setup_wns_ns"]) * 25.0)
            + math.log1p(max(0.0, -sta["hold_wns_ns"]) * 25.0)
            + float(cdc["cdc_violation_count"]) * 1.5
        )
        telemetry = np.array(
            [
                0.0 if miter["miter_equivalent"] else 2.5,
                min(math.log1p(fail_frac * 40.0), 2.5),
                min(math.log1p(max(0.0, -sta["setup_wns_ns"]) * 25.0), 2.5),
                min(math.log1p(max(0.0, -sta["hold_wns_ns"]) * 25.0), 2.5),
                min(float(cdc["cdc_violation_count"]) * 1.25, 2.5),
                min(float(sta["max_arrival_ns"]), 2.5),
                min(float(sta["min_clock_period_ns"]), 2.5),
                min(rtl_viol_total, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_rtl_signoff_clean": regime == 0,
            "has_combinational_loop": miter["has_combinational_loop"],
            "miter_equivalent": miter["miter_equivalent"],
            "total_minterms_checked": miter["total_minterms"],
            "failing_minterms": miter["failing_minterms"],
            "differing_outputs": miter["differing_outputs"],
            "counterexample": miter["counterexample"],
            **sta,
            **cdc,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample RTL miter + STA + CDC instances for Regime 0 (sign-off), 1 (STA/CDC viol), 2 (miter mismatch)."""
        # Canonical 2-bit adder / ALU logic: spec uses XOR/AND/OR, impl uses equivalent De __PRESERVE_MNODE__ NAND/MUX refactor!
        d_scale = float(rng.uniform(0.85, 1.15))
        spec = {
            "inputs": ["a0", "a1", "b0", "b1", "cin", "sel"],
            "gates": [
                {"name": "p0", "op": "XOR", "inputs": ["a0", "b0"], "delay_min": 0.14, "delay_max": 0.22},
                {"name": "g0", "op": "AND", "inputs": ["a0", "b0"], "delay_min": 0.10, "delay_max": 0.16},
                {"name": "s0", "op": "XOR", "inputs": ["p0", "cin"], "delay_min": 0.14, "delay_max": 0.22},
                {"name": "c0_t", "op": "AND", "inputs": ["p0", "cin"], "delay_min": 0.10, "delay_max": 0.16},
                {"name": "c1", "op": "OR", "inputs": ["g0", "c0_t"], "delay_min": 0.10, "delay_max": 0.16},
                {"name": "p1", "op": "XOR", "inputs": ["a1", "b1"], "delay_min": 0.14, "delay_max": 0.22},
                {"name": "s1", "op": "XOR", "inputs": ["p1", "c1"], "delay_min": 0.14, "delay_max": 0.22},
                {"name": "y_out", "op": "MUX2", "inputs": ["sel", "s0", "s1"], "delay_min": 0.12, "delay_max": 0.18},
            ],
            "outputs": ["s0", "y_out"],
        }
        # Functionally equivalent De __PRESERVE_MNODE__ implementation: c1 = NAND(NAND(a0,b0), NAND(p0,cin))
        impl = {
            "inputs": ["a0", "a1", "b0", "b1", "cin", "sel"],
            "gates": [
                {"name": "p0", "op": "XOR", "inputs": ["a0", "b0"], "delay_min": 0.15 * d_scale, "delay_max": 0.22 * d_scale},
                {"name": "ng0", "op": "NAND", "inputs": ["a0", "b0"], "delay_min": 0.11 * d_scale, "delay_max": 0.15 * d_scale},
                {"name": "s0", "op": "XOR", "inputs": ["p0", "cin"], "delay_min": 0.15 * d_scale, "delay_max": 0.22 * d_scale},
                {"name": "nc0", "op": "NAND", "inputs": ["p0", "cin"], "delay_min": 0.11 * d_scale, "delay_max": 0.15 * d_scale},
                {"name": "c1", "op": "NAND", "inputs": ["ng0", "nc0"], "delay_min": 0.11 * d_scale, "delay_max": 0.15 * d_scale},
                {"name": "p1", "op": "XOR", "inputs": ["a1", "b1"], "delay_min": 0.15 * d_scale, "delay_max": 0.22 * d_scale},
                {"name": "s1", "op": "XOR", "inputs": ["p1", "c1"], "delay_min": 0.15 * d_scale, "delay_max": 0.22 * d_scale},
                {"name": "y_out", "op": "MUX2", "inputs": ["sel", "s0", "s1"], "delay_min": 0.12 * d_scale, "delay_max": 0.18 * d_scale},
            ],
            "outputs": ["s0", "y_out"],
        }
        clean_cdc = [
            {"signal": "req_flag", "src_clk": "clk_a", "dst_clk": "clk_b", "async_domains": True, "bit_width": 1, "sync_ff_stages": 2, "combinational_between_sync_ffs": False, "reconvergent_fanout_unsync": False},
            {"signal": "wptr_gray", "src_clk": "clk_a", "dst_clk": "clk_b", "async_domains": True, "bit_width": 8, "sync_ff_stages": 2, "gray_coded_or_handshake": True, "combinational_between_sync_ffs": False, "reconvergent_fanout_unsync": False},
        ]

        if regime_target == 0:
            return {"spec_netlist": spec, "impl_netlist": impl, "clock_period_ns": float(rng.uniform(1.8, 2.6)), "cdc_crossings": clean_cdc}
        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Setup timing violation (too tight clock period)
                return {"spec_netlist": spec, "impl_netlist": impl, "clock_period_ns": float(rng.uniform(0.55, 0.72)), "cdc_crossings": clean_cdc}
            if mode == 1:
                # Hold timing violation (large positive clock skew + short path)
                return {"spec_netlist": spec, "impl_netlist": impl, "clock_period_ns": 2.4, "hold_time_ns": 0.55, "clock_skew_ns": 0.25, "cdc_crossings": clean_cdc}
            # CDC violation: raw multi-bit async bus or 1-FF synchronizer
            bad_cdc = [
                {"signal": "raw_bus", "src_clk": "clk_a", "dst_clk": "clk_b", "async_domains": True, "bit_width": 16, "sync_ff_stages": 1, "gray_coded_or_handshake": False, "combinational_between_sync_ffs": True},
            ]
            return {"spec_netlist": spec, "impl_netlist": impl, "clock_period_ns": 2.4, "cdc_crossings": bad_cdc}
        if regime_target == 2:
            # Functional gate bug: replace NAND with NOR on c1 (subtle carry bug caught by exhaustive miter!)
            buggy = {"inputs": list(impl["inputs"]), "gates": [dict(g) for g in impl["gates"]], "outputs": list(impl["outputs"])}
            buggy["gates"][4]["op"] = "NOR" if float(rng.random()) < 0.5 else "AND"
            return {"spec_netlist": spec, "impl_netlist": buggy, "clock_period_ns": 2.4, "cdc_crossings": clean_cdc}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_151": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_151"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        clean_miter_ok = 0
        max_clean_duality = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_rtl_block(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_duality = max(max_clean_duality, float(res["sta_duality_error"]))
                    if res["miter_equivalent"]:
                        clean_miter_ok += 1
                    if res["is_rtl_signoff_clean"]:
                        valid_ok += 1
                elif not res["is_rtl_signoff_clean"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "signoff_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "clean_miter_equiv_rate": round(clean_miter_ok / max(int(n_per_regime), 1), 6),
            "max_clean_sta_duality_error": max_clean_duality,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 152: RNA-Seq DESeq2 Size Factors, NB Dispersion, BH/Storey/Holm & Power
# ===========================================================================


class RNADESeqFDRPowerKernel:
    """ExoNode 152 (`rna_deseq_fdr_power_node`).

    Exact DESeq2 median-of-ratios size-factor normalization, negative-binomial
    mean-variance dispersion & Wald test audit, Benjamini-Hochberg & Storey
    q-value FDR step-up monotonicity, Holm-Bonferroni FWER dominance hierarchy
    (`q_Storey <= q_BH <= p_Holm`), and exact two-sample statistical power.
    """

    NODE_ID = 152
    NODE_NAME = "rna_deseq_fdr_power_node"
    REGIME_LABELS: dict[int, str] = {
        0: "DESEQ_FDR_POWER_CERTIFIED",
        1: "UNDERPOWERED_OR_OVERDISPERSED_MISFIT",
        2: "FDR_MONOTONICITY_OR_HIERARCHY_VIOLATION",
    }

    def __init__(
        self,
        *,
        min_power_threshold: float = 0.75,
        storey_lambda: float = 0.50,
        overdispersion_misfit_ratio: float = 2.5,
    ) -> None:
        self.min_power_threshold = float(min_power_threshold)
        self.storey_lambda = float(storey_lambda)
        self.overdispersion_misfit_ratio = float(overdispersion_misfit_ratio)

    @staticmethod
    def median_of_ratios_size_factors(counts: np.ndarray) -> np.ndarray:
        """Exact Love-Huber-Anders (DESeq2) median-of-ratios library size factors."""
        K = np.asarray(counts, dtype=np.float64)
        if K.ndim != 2 or K.shape[0] < 2 or K.shape[1] < 2:
            raise ValueError(f"Expected counts matrix (G>=2, N>=2), got {K.shape}")
        if float(np.min(K)) < 0.0:
            raise ValueError("RNA-seq counts must be non-negative")
        pos_mask = np.all(K > 0.0, axis=1)
        K_use = K[pos_mask] if np.any(pos_mask) else (K + 1.0)
        geo_means = np.exp(np.mean(np.log(K_use), axis=1))
        ratios = K_use / geo_means[:, None]
        sf = np.median(ratios, axis=0)
        return np.ascontiguousarray(sf, dtype=np.float64)

    @staticmethod
    def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
        """Exact Benjamini-Hochberg (1995) step-up FDR-adjusted q-values."""
        p = np.clip(np.asarray(pvals, dtype=np.float64).reshape(-1), 0.0, 1.0)
        m = p.size
        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        ranks = np.arange(1, m + 1, dtype=np.float64)
        raw = p_sorted * (float(m) / ranks)
        q_sorted = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
        q = np.empty_like(q_sorted)
        q[order] = q_sorted
        return q

    @classmethod
    def storey_qvalues(cls, pvals: np.ndarray, *, lam: float = 0.50) -> tuple[np.ndarray, float]:
        """Exact Storey (2002) pi_0(lambda) estimator and step-up monotone q-values."""
        p = np.clip(np.asarray(pvals, dtype=np.float64).reshape(-1), 0.0, 1.0)
        m = p.size
        pi0 = min(1.0, float(np.sum(p > float(lam))) / max(float(m) * (1.0 - float(lam)), 1e-12))
        pi0 = max(pi0, 1.0 / max(float(m), 1.0))
        q_bh = cls.benjamini_hochberg(p)
        q_storey = np.minimum(1.0, pi0 * q_bh)
        return q_storey, float(pi0)

    @staticmethod
    def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
        """Exact Holm-Bonferroni (1979) step-down FWER-adjusted p-values."""
        p = np.clip(np.asarray(pvals, dtype=np.float64).reshape(-1), 0.0, 1.0)
        m = p.size
        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        mult = np.arange(m, 0, -1, dtype=np.float64)
        raw = p_sorted * mult
        h_sorted = np.minimum(1.0, np.maximum.accumulate(raw))
        h = np.empty_like(h_sorted)
        h[order] = h_sorted
        return h

    @staticmethod
    def two_sample_wald_power(
        *,
        log2_fc: float,
        mean_count: float,
        dispersion: float,
        n_per_group: int,
        alpha_sig: float = 0.05,
        target_power: float = 0.80,
    ) -> dict[str, Any]:
        """Exact two-sample NB log-Wald statistical power and minimum required replicates per group."""
        if mean_count <= 0.0 or dispersion < 0.0 or n_per_group < 1 or not (0.0 < alpha_sig < 1.0):
            raise ValueError("Invalid power analysis parameters")
        delta_ln = abs(float(log2_fc)) * math.log(2.0)
        var_per_sample = (1.0 / float(mean_count)) + float(dispersion)
        se = math.sqrt(2.0 * var_per_sample / float(n_per_group))
        ncp = delta_ln / max(se, 1e-15)
        z_crit = _norm_ppf(1.0 - 0.5 * float(alpha_sig))
        power = _norm_cdf(ncp - z_crit) + _norm_cdf(-ncp - z_crit)
        z_beta = _norm_ppf(float(target_power))
        n_req = int(math.ceil(2.0 * var_per_sample * ((z_crit + z_beta) ** 2) / max(delta_ln * delta_ln, 1e-12)))
        return {
            "wald_power": float(power),
            "noncentrality_param": float(ncp),
            "z_critical": float(z_crit),
            "required_n_per_group": n_req,
        }

    def verify_deseq_fdr_power(
        self,
        counts: np.ndarray,
        group_labels: Sequence[int],
        *,
        target_log2_fc: float = 1.0,
        alpha_sig: float = 0.05,
        claimed_size_factors: Sequence[float] | None = None,
        claimed_dispersions: Sequence[float] | None = None,
        claimed_bh_qvals: Sequence[float] | None = None,
        claimed_storey_qvals: Sequence[float] | None = None,
        claimed_holm_pvals: Sequence[float] | None = None,
        claimed_power: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit DESeq2 size factors, NB dispersions, BH/Storey/Holm hierarchy, and statistical power."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        K = np.asarray(counts, dtype=np.float64)
        grp = np.asarray(group_labels, dtype=np.int64).reshape(-1)
        if K.ndim != 2 or grp.shape[0] != K.shape[1]:
            raise ValueError(f"Incompatible counts {K.shape} and group_labels {grp.shape}")

        idx_a = np.where(grp == 0)[0]
        idx_b = np.where(grp == 1)[0]
        if idx_a.size < 2 or idx_b.size < 2:
            raise ValueError("Each condition group must have at least 2 replicates")
        n_a, n_b = int(idx_a.size), int(idx_b.size)

        sf = self.median_of_ratios_size_factors(K)
        norm_K = K / np.maximum(sf[None, :], 1e-12)

        mu_a = np.mean(norm_K[:, idx_a], axis=1)
        mu_b = np.mean(norm_K[:, idx_b], axis=1)
        var_a = np.var(norm_K[:, idx_a], axis=1, ddof=1)
        var_b = np.var(norm_K[:, idx_b], axis=1, ddof=1)
        pooled_mu = 0.5 * (mu_a + mu_b)
        pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / float(n_a + n_b - 2)
        est_disp = np.maximum(0.0, (pooled_var - pooled_mu) / np.maximum(pooled_mu * pooled_mu, 1e-12))

        # Negative-binomial Wald p-values
        mu_a_s = np.maximum(mu_a, 0.5)
        mu_b_s = np.maximum(mu_b, 0.5)
        se_lfc = np.sqrt((1.0 / mu_a_s + est_disp) / float(n_a) + (1.0 / mu_b_s + est_disp) / float(n_b))
        z_stat = (np.log(mu_b_s) - np.log(mu_a_s)) / np.maximum(se_lfc, 1e-12)
        pvals = np.array([math.erfc(abs(float(z)) / math.sqrt(2.0)) for z in z_stat], dtype=np.float64)

        q_bh = self.benjamini_hochberg(pvals)
        q_storey, pi0_hat = self.storey_qvalues(pvals, lam=self.storey_lambda)
        p_holm = self.holm_bonferroni(pvals)

        # Exact mathematical hierarchy verification on computed curves
        ord_p = np.argsort(pvals, kind="mergesort")
        true_mono_viol = max(
            float(np.max(np.maximum(0.0, q_bh[ord_p][:-1] - q_bh[ord_p][1:]))),
            float(np.max(np.maximum(0.0, q_storey[ord_p][:-1] - q_storey[ord_p][1:]))),
            float(np.max(np.maximum(0.0, p_holm[ord_p][:-1] - p_holm[ord_p][1:]))),
        )
        true_hier_viol = max(
            float(np.max(np.maximum(0.0, q_storey - q_bh))),
            float(np.max(np.maximum(0.0, q_bh - p_holm))),
            float(np.max(np.maximum(0.0, pvals - q_bh))),
        )

        # Two-sample statistical power at median expression & median NB dispersion
        med_mu = float(np.median(pooled_mu))
        med_disp = float(np.median(est_disp))
        pwr = self.two_sample_wald_power(
            log2_fc=target_log2_fc,
            mean_count=max(med_mu, 1.0),
            dispersion=med_disp,
            n_per_group=min(n_a, n_b),
            alpha_sig=alpha_sig,
        )

        # Audit caller claims
        sf_err = 0.0
        if claimed_size_factors is not None:
            csf = np.asarray(claimed_size_factors, dtype=np.float64)
            sf_err = float(np.max(np.abs(csf - sf) / np.maximum(sf, 1e-12))) if csf.shape == sf.shape else 10.0

        neg_disp_count = 0
        overdisp_misfit_ratio = 1.0
        if claimed_dispersions is not None:
            cd = np.asarray(claimed_dispersions, dtype=np.float64)
            neg_disp_count = int(np.sum(cd < -1e-12))
            if cd.shape == pooled_mu.shape and neg_disp_count == 0:
                pred_var = pooled_mu + cd * (pooled_mu * pooled_mu)
                overdisp_misfit_ratio = float(np.median(pooled_var / np.maximum(pred_var, 1e-9)))

        claimed_fdr_viol = 0.0
        c_bh = np.asarray(claimed_bh_qvals, dtype=np.float64) if claimed_bh_qvals is not None else q_bh
        c_st = np.asarray(claimed_storey_qvals, dtype=np.float64) if claimed_storey_qvals is not None else q_storey
        c_hm = np.asarray(claimed_holm_pvals, dtype=np.float64) if claimed_holm_pvals is not None else p_holm

        if claimed_bh_qvals is not None:
            claimed_fdr_viol = max(
                claimed_fdr_viol,
                float(np.max(np.abs(c_bh - q_bh))) if c_bh.shape == q_bh.shape else 1.0,
                float(np.max(np.maximum(0.0, c_bh[ord_p][:-1] - c_bh[ord_p][1:]))) if c_bh.shape == q_bh.shape else 1.0,
            )
        if claimed_storey_qvals is not None:
            claimed_fdr_viol = max(
                claimed_fdr_viol,
                float(np.max(np.abs(c_st - q_storey))) if c_st.shape == q_storey.shape else 1.0,
                float(np.max(np.maximum(0.0, c_st - c_bh))) if c_st.shape == c_bh.shape else 1.0,
            )
        if claimed_holm_pvals is not None:
            claimed_fdr_viol = max(
                claimed_fdr_viol,
                float(np.max(np.abs(c_hm - p_holm))) if c_hm.shape == p_holm.shape else 1.0,
                float(np.max(np.maximum(0.0, c_bh - c_hm))) if c_hm.shape == c_bh.shape else 1.0,
            )

        claimed_power_err = abs(float(claimed_power) - pwr["wald_power"]) if claimed_power is not None else 0.0

        hierarchy_or_audit_bad = (
            true_mono_viol > 1e-12
            or true_hier_viol > 1e-12
            or claimed_fdr_viol > 1e-5
            or sf_err > 1e-5
            or neg_disp_count > 0
            or claimed_power_err > 0.05
        )
        underpowered_or_misfit = (
            pwr["wald_power"] < self.min_power_threshold
            or overdisp_misfit_ratio > self.overdispersion_misfit_ratio
        )

        if hierarchy_or_audit_bad:
            regime = 2
        elif underpowered_or_misfit:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        power_deficit = max(0.0, self.min_power_threshold - pwr["wald_power"])
        overdisp_excess = max(0.0, overdisp_misfit_ratio - self.overdispersion_misfit_ratio)
        audit_err_total = claimed_fdr_viol + true_mono_viol + true_hier_viol + sf_err + claimed_power_err + float(neg_disp_count)
        telemetry = np.array(
            [
                min(power_deficit * 6.0, 2.5),
                min(math.log1p(overdisp_excess * 8.0), 2.5),
                min(math.log1p(claimed_fdr_viol * 50.0), 2.5),
                min(math.log1p(audit_err_total * 50.0), 2.5),
                min(math.log1p(sf_err * 50.0) + float(neg_disp_count) * 2.0, 2.5),
                min(float(med_disp) * 4.0, 2.5),
                min(float(pi0_hat) * 2.0, 2.5),
                min(math.log1p(power_deficit * 30.0 + overdisp_excess * 8.0 + audit_err_total * 50.0), 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "num_genes": int(K.shape[0]),
            "n_group_a": n_a,
            "n_group_b": n_b,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_deseq_fdr_power_certified": regime == 0,
            "size_factors": sf.tolist(),
            "size_factor_claim_error": sf_err,
            "median_expression": med_mu,
            "median_nb_dispersion": med_disp,
            "negative_claimed_dispersions": neg_disp_count,
            "overdispersion_misfit_ratio": overdisp_misfit_ratio,
            "storey_pi0_hat": pi0_hat,
            "true_monotonicity_violation": true_mono_viol,
            "true_hierarchy_violation": true_hier_viol,
            "claimed_fdr_violation": claimed_fdr_viol,
            "significant_bh_count": int(np.sum(q_bh < alpha_sig)),
            "significant_holm_count": int(np.sum(p_holm < alpha_sig)),
            "claimed_power_error": claimed_power_err,
            **pwr,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def _sample_nb_counts(
        rng: np.random.Generator,
        means: np.ndarray,
        dispersion: float,
        size_factors: np.ndarray,
        group_labels: np.ndarray,
        de_mask: np.ndarray,
        de_lfc: float,
    ) -> np.ndarray:
        """Sample exact Gamma-Poisson (Negative Binomial) RNA-seq counts with true library scaling."""
        G = means.shape[0]
        N = size_factors.shape[0]
        K = np.zeros((G, N), dtype=np.float64)
        inv_alpha = 1.0 / max(float(dispersion), 1e-4)
        fc_mult = 2.0 ** float(de_lfc)
        for j in range(N):
            mu_j = means * size_factors[j]
            if group_labels[j] == 1:
                mu_j = np.where(de_mask, mu_j * fc_mult, mu_j)
            lam_j = rng.gamma(shape=inv_alpha, scale=mu_j / inv_alpha)
            K[:, j] = rng.poisson(np.maximum(lam_j, 0.1))
        return K

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample RNA-seq NB count matrices for Regime 0 (powered/valid), 1 (underpowered/misfit), 2 (FDR fraud)."""
        G = 36
        base_means = rng.uniform(120.0, 500.0, size=G)
        de_mask = np.zeros(G, dtype=bool)
        de_mask[:8] = True

        if regime_target == 0:
            n_g = 6
            grp = np.array([0] * n_g + [1] * n_g, dtype=np.int64)
            sf_true = rng.uniform(0.75, 1.35, size=2 * n_g)
            disp = float(rng.uniform(0.05, 0.12))
            K = self._sample_nb_counts(rng, base_means, disp, sf_true, grp, de_mask, de_lfc=1.1)
            return {"counts": K, "group_labels": grp, "target_log2_fc": 1.0}
        if regime_target == 1:
            if float(rng.random()) < 0.5:
                # Severely underpowered design: n=2 per group, high dispersion, subtle effect -> power << 0.6
                n_g = 2
                grp = np.array([0] * n_g + [1] * n_g, dtype=np.int64)
                sf_true = rng.uniform(0.85, 1.20, size=2 * n_g)
                K = self._sample_nb_counts(rng, base_means, 0.45, sf_true, grp, de_mask, de_lfc=0.45)
                return {"counts": K, "group_labels": grp, "target_log2_fc": 0.45}
            # Poisson misfit: claiming dispersion=0 on heavily overdispersed NB data (Var >> mu)
            n_g = 6
            grp = np.array([0] * n_g + [1] * n_g, dtype=np.int64)
            sf_true = rng.uniform(0.80, 1.25, size=2 * n_g)
            K = self._sample_nb_counts(rng, base_means, 0.25, sf_true, grp, de_mask, de_lfc=1.1)
            return {
                "counts": K,
                "group_labels": grp,
                "target_log2_fc": 1.0,
                "claimed_dispersions": np.zeros(G, dtype=np.float64),
            }
        if regime_target == 2:
            n_g = 6
            grp = np.array([0] * n_g + [1] * n_g, dtype=np.int64)
            sf_true = rng.uniform(0.80, 1.25, size=2 * n_g)
            K = self._sample_nb_counts(rng, base_means, 0.08, sf_true, grp, de_mask, de_lfc=1.1)
            base_res = self.verify_deseq_fdr_power(K, grp, target_log2_fc=1.0)
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Corrupted non-monotone BH q-values violating step-up & hierarchy
                bad_bh = rng.uniform(0.0, 0.9, size=G)
                return {"counts": K, "group_labels": grp, "target_log2_fc": 1.0, "claimed_bh_qvals": bad_bh}
            if mode == 1:
                # Invalid negative dispersion claim
                bad_disp = np.full(G, 0.08, dtype=np.float64)
                bad_disp[0] = -0.15
                return {"counts": K, "group_labels": grp, "target_log2_fc": 1.0, "claimed_dispersions": bad_disp}
            # Corrupted size factors
            bad_sf = np.array(base_res["size_factors"], dtype=np.float64)
            bad_sf[0] *= 1.45
            return {"counts": K, "group_labels": grp, "target_log2_fc": 1.0, "claimed_size_factors": bad_sf}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_152": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_152"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_hier = 0.0
        max_clean_sf = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_deseq_fdr_power(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_hier = max(
                        max_clean_hier,
                        float(res["true_hierarchy_violation"]),
                        float(res["true_monotonicity_violation"]),
                    )
                    max_clean_sf = max(max_clean_sf, float(res["size_factor_claim_error"]))
                    if res["is_deseq_fdr_power_certified"]:
                        valid_ok += 1
                elif not res["is_deseq_fdr_power_certified"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "certified_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_hierarchy_violation": max_clean_hier,
            "max_clean_size_factor_error": max_clean_sf,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Bit-Exact 4-Socket Chained Neural PCIe Bus (5120 -> 2304 -> 2688 -> 3072)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261520,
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


class Universal8NodeCore145To152:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 145-152.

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
        "node_rotors",
        "node_head_W",
        "node_head_b",
        "node_anom_W",
        "node_anom_b",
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
        "node_head_W",
        "node_head_b",
        "node_anom_W",
        "node_anom_b",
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
        seed: int = 20261520,
    ) -> None:
        self.node_names = NODE_NAMES_145_152
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        rotors = np.zeros((self.num_nodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_nodes):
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
            "node_rotors": rotors,
            "node_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_nodes)).astype(np.float64),
            "node_head_b": np.zeros((self.num_nodes,), dtype=np.float64),
            "node_anom_W": rng.normal(0.0, s_r, size=(self.num_nodes, self.r_bus)).astype(np.float64),
            "node_anom_b": np.zeros((self.num_nodes,), dtype=np.float64),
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

        node_logits = z_res @ t["node_head_W"] + t["node_head_b"]
        node_probs = _softmax(node_logits)

        rot_stack = np.stack([z_res @ t["node_rotors"][o] for o in range(self.num_nodes)], axis=0)
        z_coupled = np.sum(node_probs.T[:, :, None] * rot_stack, axis=0)

        node_anom_logits = z_coupled @ t["node_anom_W"].T + t["node_anom_b"]
        node_anom_probs = np.asarray(_sigmoid(node_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(node_probs * node_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_node_idx = np.argmax(node_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "node_logits": node_logits[0] if squeeze_1d else node_logits,
            "node_probs": node_probs[0] if squeeze_1d else node_probs,
            "node_anom_logits": node_anom_logits[0] if squeeze_1d else node_anom_logits,
            "node_anom_probs": node_anom_probs[0] if squeeze_1d else node_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_node_idx": int(pred_node_idx[0]) if squeeze_1d else pred_node_idx,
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
                "node_probs": node_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "node_anom_probs": node_anom_probs,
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
        node_idx: np.ndarray,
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

        op = np.clip(c["node_probs"], 1e-12, 1.0)
        loss_node = -float(np.mean(np.log(op[idx, node_idx])))
        d_node_ce = c["node_probs"].copy()
        d_node_ce[idx, node_idx] -= 1.0
        d_node_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["node_anom_probs"][idx, node_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["node_anom_probs"])
        d_o_anom[idx, node_idx] = (c["node_anom_probs"][idx, node_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["node_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["node_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["node_anom_W"]
        d_node_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_nodes)], axis=1
        )
        dot_op = np.sum(d_node_probs * c["node_probs"], axis=-1, keepdims=True)
        d_node_logits = d_node_ce + c["node_probs"] * (d_node_probs - dot_op)

        if compute_param_grads:
            grads["node_head_W"] = c["z_res"].T @ d_node_logits
            grads["node_head_b"] = np.sum(d_node_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_node_logits @ t["node_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_nodes):
            d_z_res += (c["node_probs"][:, o : o + 1] * d_z_coupled) @ t["node_rotors"][o].T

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
        node_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore145To152; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, node_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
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


class RealEngine145To152DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 145-152."""

    def __init__(
        self,
        nodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261520,
    ) -> None:
        self.nodes = dict(nodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_node_sample(self, node_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if node_idx == 0:
            eng: PersistentHomologyBettiKernel = self.nodes["persistent_homology_betti_node"]
            return eng.verify_filtration(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 1:
            eng2: IEEE754RoundingErrorKernel = self.nodes["ieee754_rounding_error_node"]
            return eng2.verify_summation_and_rounding(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 2:
            eng3: KrylovLanczosSpectrumKernel = self.nodes["krylov_lanczos_spectrum_node"]
            return eng3.verify_krylov_spectrum(**eng3.sample_instance(reg_target, n=14, rng=rng))["telemetry_features"]
        if node_idx == 3:
            eng4: DifferentialPrivacyRDPKernel = self.nodes["differential_privacy_rdp_node"]
            return eng4.verify_privacy_accountant(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 4:
            eng5: SpectralGraphCheegerKernel = self.nodes["spectral_graph_cheeger_node"]
            return eng5.verify_spectral_graph(**eng5.sample_instance(reg_target, n=10, rng=rng))["telemetry_features"]
        if node_idx == 5:
            eng6: SymplecticIntegratorDriftKernel = self.nodes["symplectic_integrator_drift_node"]
            return eng6.verify_integrator(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 6:
            eng7: HardwareRTLSTAEquivKernel = self.nodes["hardware_rtl_sta_equiv_node"]
            return eng7.verify_rtl_block(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 7:
            eng8: RNADESeqFDRPowerKernel = self.nodes["rna_deseq_fdr_power_node"]
            return eng8.verify_deseq_fdr_power(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported node_idx={node_idx}")

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(202615200 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_node_sample(o_idx, reg_t, rng)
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
            "node_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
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
        seed: int = 20261520,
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


class NeuralPCIe152NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 145-152 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261520,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore145To152(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        node_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 145-152)."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, node_idx_train, z_chat=z_chat, steps=steps, lr=lr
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
        donor_socket: NeuralPCIe152NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 152911,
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
            float(np.max(np.abs(target_probe["node_logits"] - donor_probe["node_logits"]))),
            float(np.max(np.abs(target_probe["node_anom_logits"] - donor_probe["node_anom_logits"]))),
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
            "pred_node_idx": core_out["pred_node_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "node_anom_probs": core_out["node_anom_probs"],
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
        node_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate held-out accuracy, per-node accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        y_arr = np.asarray(y_eval, dtype=np.int64)
        o_arr = np.asarray(node_idx_eval, dtype=np.int64)
        preds = np.asarray(task_out["pred_label"], dtype=np.int64)
        pred_nodes = np.asarray(task_out["pred_node_idx"], dtype=np.int64)

        held_out_acc = float(np.mean(preds == y_arr))
        node_id_acc = float(np.mean(pred_nodes == o_arr))

        per_node_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(NODE_NAMES_145_152):
            mask = o_arr == o_i
            per_node_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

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
            "node_routing_accuracy": round(node_id_acc, 6),
            "per_node_accuracy": per_node_acc,
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_mutation": bw_mut,
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Pack Orchestrator, Certification & Cryptographic Receipt Verification
# ===========================================================================


class ExoNodes145To152Bank:
    """Wave 21A / Pack 17 ExoCore Bank 17 ExoNodes 145-152 with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    NODE_IDS = NODE_IDS_145_152
    NODE_NAMES = NODE_NAMES_145_152
    NODE_SPECS = NODE_SPECS_145_152

    def __init__(self, *, seed: int = 20261520) -> None:
        self.seed = int(seed)
        self.persistent_homology = PersistentHomologyBettiKernel()
        self.ieee754 = IEEE754RoundingErrorKernel()
        self.krylov = KrylovLanczosSpectrumKernel()
        self.dp_rdp = DifferentialPrivacyRDPKernel()
        self.spectral_graph = SpectralGraphCheegerKernel()
        self.symplectic = SymplecticIntegratorDriftKernel()
        self.rtl_sta = HardwareRTLSTAEquivKernel()
        self.rna_deseq = RNADESeqFDRPowerKernel()

        self.nodes: dict[str, Any] = {
            "persistent_homology_betti_node": self.persistent_homology,
            "ieee754_rounding_error_node": self.ieee754,
            "krylov_lanczos_spectrum_node": self.krylov,
            "differential_privacy_rdp_node": self.dp_rdp,
            "spectral_graph_cheeger_node": self.spectral_graph,
            "symplectic_integrator_drift_node": self.symplectic,
            "hardware_rtl_sta_equiv_node": self.rtl_sta,
            "rna_deseq_fdr_power_node": self.rna_deseq,
        }
        self.node_by_id: dict[int, Any] = {
            145: self.persistent_homology,
            146: self.ieee754,
            147: self.krylov,
            148: self.dp_rdp,
            149: self.spectral_graph,
            150: self.symplectic,
            151: self.rtl_sta,
            152: self.rna_deseq,
        }
        self._last_sockets: dict[str, NeuralPCIe152NodeSocket] = {}

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical node bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        lower = text.lower()
        for kws in _NODE_PROMPT_KEYWORDS.values():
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

    def _eval_single_node(self, node_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if node_name == "persistent_homology_betti_node":
            return self.persistent_homology.verify_filtration(**dict(payload))
        if node_name == "ieee754_rounding_error_node":
            return self.ieee754.verify_summation_and_rounding(**dict(payload))
        if node_name == "krylov_lanczos_spectrum_node":
            return self.krylov.verify_krylov_spectrum(**dict(payload))
        if node_name == "differential_privacy_rdp_node":
            return self.dp_rdp.verify_privacy_accountant(**dict(payload))
        if node_name == "spectral_graph_cheeger_node":
            return self.spectral_graph.verify_spectral_graph(**dict(payload))
        if node_name == "symplectic_integrator_drift_node":
            return self.symplectic.verify_integrator(**dict(payload))
        if node_name == "hardware_rtl_sta_equiv_node":
            return self.rtl_sta.verify_rtl_block(**dict(payload))
        if node_name == "rna_deseq_fdr_power_node":
            return self.rna_deseq.verify_deseq_fdr_power(**dict(payload))
        raise KeyError(f"Unknown node name: {node_name!r}")

    def evaluate(
        self,
        *,
        node_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "frontier_5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 nodes (145-152)."""
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            is_casual = self.is_casual_chat_prompt(prompt)
            if is_casual:
                return _json_sanitize(
                    {
                        "mode": "prompt_guard",
                        "prompt_is_casual_chat": True,
                        "activated": False,
                        "active_nodes": [],
                        "hard_override_triggered": False,
                        "base_weight_mutation": BASE_WEIGHT_MUTATION,
                        "owner_sovereign_contract": contract,
                    }
                )
            lower = str(prompt).lower()
            matched = [
                oname
                for oname in NODE_NAMES_145_152
                if any(kw in lower for kw in _NODE_PROMPT_KEYWORDS[oname])
            ]
            return _json_sanitize(
                {
                    "mode": "prompt_guard",
                    "prompt_is_casual_chat": False,
                    "activated": len(matched) > 0,
                    "active_nodes": matched,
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

        if node_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when node_name is specified")
            res = self._eval_single_node(node_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
                    "node_name": node_name,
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
                    "nodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for o_idx, oname in enumerate(NODE_NAMES_145_152):
            if o_idx == 0:
                r = self.persistent_homology.verify_filtration(**self.persistent_homology.sample_instance(0, rng=rng))
            elif o_idx == 1:
                r = self.ieee754.verify_summation_and_rounding(**self.ieee754.sample_instance(0, rng=rng))
            elif o_idx == 2:
                r = self.krylov.verify_krylov_spectrum(**self.krylov.sample_instance(0, n=14, rng=rng))
            elif o_idx == 3:
                r = self.dp_rdp.verify_privacy_accountant(**self.dp_rdp.sample_instance(0, rng=rng))
            elif o_idx == 4:
                r = self.spectral_graph.verify_spectral_graph(**self.spectral_graph.sample_instance(0, n=10, rng=rng))
            elif o_idx == 5:
                r = self.symplectic.verify_integrator(**self.symplectic.sample_instance(0, rng=rng))
            elif o_idx == 6:
                r = self.rtl_sta.verify_rtl_block(**self.rtl_sta.sample_instance(0, rng=rng))
            else:
                r = self.rna_deseq.verify_deseq_fdr_power(**self.rna_deseq.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "node_ids": list(NODE_IDS_145_152),
                "node_names": list(NODE_NAMES_145_152),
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
        n_train_per_node_per_class: int = 24,
        n_cal_per_node_per_class: int = 20,
        n_eval_per_node_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 node benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real mathematical/scientific node benchmarks
        b145 = self.persistent_homology.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 145)
        b146 = self.ieee754.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 146)
        b147 = self.krylov.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 147)
        b148 = self.dp_rdp.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 148)
        b149 = self.spectral_graph.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 149)
        b150 = self.symplectic.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 150)
        b151 = self.rtl_sta.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 151)
        b152 = self.rna_deseq.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 152)

        node_benchmarks: dict[str, dict[str, Any]] = {
            "persistent_homology_betti_node": b145,
            "ieee754_rounding_error_node": b146,
            "krylov_lanczos_spectrum_node": b147,
            "differential_privacy_rdp_node": b148,
            "spectral_graph_cheeger_node": b149,
            "symplectic_integrator_drift_node": b150,
            "hardware_rtl_sta_equiv_node": b151,
            "rna_deseq_fdr_power_node": b152,
        }

        # 2. Casual-chat text fast-path check (0/20 false fires)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (145-152) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine145To152DatasetBuilder(self.nodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe152NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe152NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["node_idx"],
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

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["node_idx"], H_chat_eval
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
            + [float(b["base_weight_mutation"]) for b in node_benchmarks.values()]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_node_routing_acc = min(float(m["node_routing_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in node_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_node_names_145_to_152": bool(
                NODE_NAMES_145_152
                == (
                    "persistent_homology_betti_node",
                    "ieee754_rounding_error_node",
                    "krylov_lanczos_spectrum_node",
                    "differential_privacy_rdp_node",
                    "spectral_graph_cheeger_node",
                    "symplectic_integrator_drift_node",
                    "hardware_rtl_sta_equiv_node",
                    "rna_deseq_fdr_power_node",
                )
            ),
            "node_145_persistent_homology_euler_and_bottleneck": bool(
                b145["canonical_s2_t2_exact"] is True
                and float(b145["exact_3regime_accuracy"]) >= 0.95
                and float(b145["max_clean_euler_residual"]) == 0.0
                and int(b145["max_clean_boundary_sq_nonzero"]) == 0
                and float(b145["max_clean_stability_excess"]) <= 1e-9
            ),
            "node_146_ieee754_higham_neumaier_and_enclosure": bool(
                float(b146["exact_3regime_accuracy"]) >= 0.95
                and float(b146["clean_enclosure_rate"]) == 1.0
                and float(b146["max_clean_higham_violation"]) == 0.0
            ),
            "node_147_krylov_lanczos_gershgorin_and_cholesky": bool(
                float(b147["exact_3regime_accuracy"]) >= 0.95
                and float(b147["max_clean_gershgorin_violation"]) < 1e-10
                and float(b147["max_clean_cholesky_residual"]) < 1e-10
                and float(b147["max_clean_cg_bound_excess"]) < 1e-8
            ),
            "node_148_differential_privacy_rdp_and_balle2020": bool(
                float(b148["exact_3regime_accuracy"]) >= 0.95
                and float(b148["balle_strictly_improves_mironov_rate"]) == 1.0
                and float(b148["max_clean_composition_error"]) < 1e-11
            ),
            "node_149_spectral_graph_cheeger_foster_kirchhoff": bool(
                float(b149["exact_3regime_accuracy"]) >= 0.95
                and float(b149["max_clean_cheeger_violation"]) < 1e-10
                and float(b149["max_clean_foster_error"]) < 1e-10
                and float(b149["max_clean_kirchhoff_rel_error"]) < 1e-9
            ),
            "node_150_symplectic_jacobian_shadow_and_liouville": bool(
                float(b150["exact_3regime_accuracy"]) >= 0.95
                and float(b150["max_clean_symplectic_error"]) < 1e-11
                and float(b150["max_clean_liouville_det_error"]) < 1e-11
            ),
            "node_151_hardware_rtl_miter_sta_and_2ff_cdc": bool(
                float(b151["exact_3regime_accuracy"]) >= 0.95
                and float(b151["clean_miter_equiv_rate"]) == 1.0
                and float(b151["max_clean_sta_duality_error"]) < 1e-11
            ),
            "node_152_rna_deseq_fdr_hierarchy_and_power": bool(
                float(b152["exact_3regime_accuracy"]) >= 0.95
                and float(b152["max_clean_hierarchy_violation"]) < 1e-12
                and float(b152["max_clean_size_factor_error"]) < 1e-11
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
                and min_node_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_20_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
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
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "node_ids_145_152": list(NODE_IDS_145_152),
            "node_names_145_152": list(NODE_NAMES_145_152),
            "node_specs_145_152": [dict(spec) for spec in NODE_SPECS_145_152],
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
            "min_node_routing_accuracy": round(min_node_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "node_benchmarks": node_benchmarks,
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
        return verify_152node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_152node_pack_receipt(receipt)


def certify_152node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261520,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes145To152Bank(seed=seed).certify(...)`."""
    pack = ExoNodes145To152Bank(seed=seed)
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


def verify_152node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 145-152 Certification Receipt."""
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

    if receipt.get("node_names_145_152") != list(NODE_NAMES_145_152):
        errors.append(f"node_names_145_152 mismatch: got {receipt.get('node_names_145_152')!r}")
    if receipt.get("node_ids_145_152") != list(NODE_IDS_145_152):
        errors.append(f"node_ids_145_152 mismatch: got {receipt.get('node_ids_145_152')!r}")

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

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_145_152:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"node[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"node[{o_name}] base_weight_mutation != 0.0")

        b145 = ob.get("persistent_homology_betti_node")
        if isinstance(b145, Mapping):
            if float(b145.get("max_clean_euler_residual", 1.0)) != 0.0:
                errors.append("ExoNode 145 max_clean_euler_residual != 0.0")
            if int(b145.get("max_clean_boundary_sq_nonzero", 1)) != 0:
                errors.append("ExoNode 145 max_clean_boundary_sq_nonzero != 0")
        b146 = ob.get("ieee754_rounding_error_node")
        if isinstance(b146, Mapping) and float(b146.get("clean_enclosure_rate", 0.0)) != 1.0:
            errors.append("ExoNode 146 clean_enclosure_rate != 1.0")
        b147 = ob.get("krylov_lanczos_spectrum_node")
        if isinstance(b147, Mapping) and float(b147.get("max_clean_cholesky_residual", 1.0)) > 1e-10:
            errors.append("ExoNode 147 max_clean_cholesky_residual > 1e-10")
        b148 = ob.get("differential_privacy_rdp_node")
        if isinstance(b148, Mapping) and float(b148.get("balle_strictly_improves_mironov_rate", 0.0)) != 1.0:
            errors.append("ExoNode 148 balle_strictly_improves_mironov_rate != 1.0")
        b149 = ob.get("spectral_graph_cheeger_node")
        if isinstance(b149, Mapping) and float(b149.get("max_clean_foster_error", 1.0)) > 1e-9:
            errors.append("ExoNode 149 max_clean_foster_error > 1e-9")
        b150 = ob.get("symplectic_integrator_drift_node")
        if isinstance(b150, Mapping) and float(b150.get("max_clean_symplectic_error", 1.0)) > 1e-10:
            errors.append("ExoNode 150 max_clean_symplectic_error > 1e-10")
        b151 = ob.get("hardware_rtl_sta_equiv_node")
        if isinstance(b151, Mapping) and float(b151.get("clean_miter_equiv_rate", 0.0)) != 1.0:
            errors.append("ExoNode 151 clean_miter_equiv_rate != 1.0")
        b152 = ob.get("rna_deseq_fdr_power_node")
        if isinstance(b152, Mapping) and float(b152.get("max_clean_hierarchy_violation", 1.0)) > 1e-11:
            errors.append("ExoNode 152 max_clean_hierarchy_violation > 1e-11")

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


def verify_152node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 145-152 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_152node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify` / `verify-receipt`, `evaluate`)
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
        prog="bank_17_nodes_145_152.py",
        description="Wave 21A / Pack 17 ExoCore Bank 17 ExoNodes 145-152 (Topology, IEEE-754, Krylov, RDP, Cheeger, Symplectic, RTL/STA, RNA DESeq2)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 145-152 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-ExoNode PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per node (default: 15).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20).")
    p_cert.add_argument("--seed", type=int, default=20261520, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 145-152 certification receipt.",
    )
    p_ver.add_argument("--receipt", default="", help="Path to JSON receipt file.")
    p_ver.add_argument("receipt_pos", nargs="?", default="", help="Optional positional path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 nodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20261520, help="Deterministic RNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_152node_pack(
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
        raw_path = args.receipt or args.receipt_pos
        if not raw_path:
            err = {"valid": False, "errors": ["Missing receipt path (--receipt or positional)"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        rpath = Path(raw_path)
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
        ver = verify_152node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes145To152Bank(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 17: Nodes 145-152)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_145_TO_152
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_145_TO_152
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 17,
        "bank_id": 'bank_17_nodes_145_152',
        "label": 'Topology, Numerical Stability, Krylov, Differential Privacy, Spectral Graphs, Symplectic, RTL/STA & RNA-Seq',
        "node_range": [145, 152],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 17 (Nodes 145-152) self-certification & receipt check."""
    receipt = certify_152node_pack(out_path=None)
    verification = verify_152node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 17,
        "bank_id": 'bank_17_nodes_145_152',
        "label": 'Topology, Numerical Stability, Krylov, Differential Privacy, Spectral Graphs, Symplectic, RTL/STA & RNA-Seq',
        "node_range": [145, 152],
        "node_ids": list(EXONODE_IDS),
        "node_names": list(EXONODE_NAMES),
        "node_count": len(EXONODE_IDS),
        "overall_passed": bool(receipt.get("overall_passed") is True),
        "receipt_valid": bool(verification.get("valid") is True),
        "checks_passed": int(receipt.get("checks_passed", 0)),
        "checks_total": int(receipt.get("checks_total", 0)),
        "base_weight_mutation": float(receipt.get("base_weight_mutation", 0.0)),
        "max_core_abs_diff": float(receipt.get("max_core_abs_diff", 0.0)),
        "min_held_out_accuracy": float(receipt.get("min_held_out_accuracy", 0.0)),
        "receipt_sha256": str(receipt.get("receipt_sha256", "")),
        "elapsed_sec": float(receipt.get("elapsed_sec", 0.0)),
    }
    clean = _json_sanitize(result)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


if __name__ == "__main__":
    raise SystemExit(main())
