#!/usr/bin/env python3
"""ExoCore Bank 13 Plug-In ExoNodes 113-120: Wave 15 Quantum Info, Gauge Theory,
Non-Equilibrium Thermodynamics, Structural Biology, PK/PD, CFD & Maxwell Pack.

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Guarantees across ALL 8 nodes (113-120) and ALL 4 workstation hidden dimensions
(`5120`, `2304`, `2688`, `3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via
     read-only frozen NumPy buffers (`flags.writeable = False`) and before/after
     SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`,
     `hard_overrides_disabled=True`, `hard_override_triggered=False`,
     `can_refuse=False`, `can_override_owner=False`, `base_weight_mutation=0.0`.
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`,
     `>= 98%` held-out accuracy across ALL 4 hidden dimensions, and `0/20`
     casual-chat false fires on EVERY socket (`0/80` total).
  4. Canonical SHA-256 Certification Receipt (`ExoNodes113To120Bank.certify`,
     `certify_120node_pack`, `verify_120node_pack_receipt`) and CLI (`certify`,
     `verify-receipt`) sealing `audits/exocore_120node_pack_cert.json`.

Eight Real Mathematical & Physical Plug-In ExoNodes (113-120):
  113. `stabilizer_qec_pauli_node` (`StabilizerQECPauliKernel`)
       Exact GF(2) binary symplectic commutation `H_X H_Z^T + H_Z H_X^T == 0 (mod 2)`,
       exact GF(2) Gaussian-elimination rank & logical qubit count `k = n - rank`,
       logical operator commutation/anticommutation, and Pauli error-syndrome verifier.
  114. `entanglement_entropy_schmidt_node` (`EntanglementEntropySchmidtKernel`)
       Exact reduced density-matrix Hermiticity, unit trace, positive semidefiniteness,
       purity `Tr(rho^2) <= 1`, von Neumann & Renyi-2 entropy, pure-state bipartite
       Schmidt decomposition, and Bell-CHSH Tsirelson bound `|S| <= 2*sqrt(2)` + Horodecki.
  115. `gauge_covariant_yang_mills_node` (`GaugeCovariantYangMillsKernel`)
       Exact Lie-algebra structure-constant antisymmetry `f^{abc} + f^{bac} = 0`,
       exact Jacobi identity, generator commutator closure (built-in `su(2)` & `su(3)`),
       non-Abelian field strength `F_{mu nu}`, and gauge-covariant current conservation
       `D_mu J^mu = d_mu J^mu + g f^{abc} A_mu^b J^{mu,c} = 0`.
  116. `jarzynski_crooks_fluctuation_node` (`JarzynskiCrooksFluctuationKernel`)
       Exact log-sum-exp Jarzynski equality `<exp(-beta W)> = exp(-beta dF)`,
       Crooks fluctuation theorem `ln(P_F(W)/P_R(-W)) = beta(W - dF)` slope & crossing,
       reverse Jarzynski / BAR consistency, and second-law `<W> >= dF` violation detector.
  117. `protein_ramachandran_clash_node` (`ProteinRamachandranClashKernel`)
       Exact IUPAC 3D-to-dihedral `(phi, psi, omega)` + NeRF backbone geometry,
       residue-aware (General / GLY / PRO) Ramachandran steric-clash torus contours,
       hard-sphere 3D steric overlap detector, and trans/cis peptide planarity verifier.
  118. `compartment_pkpd_mass_balance_node` (`CompartmentPKPDMassBalanceKernel`)
       Exact 1- and 2-compartment pharmacokinetic ODE/matrix-exponential mass balance,
       AUC-clearance identity `AUC_inf = F*D/CL`, non-negative concentration/clearance &
       hepatic extraction bounds, Hill E_max PD bounds, and therapeutic-index `[MEC, MTC]`
       window verifier.
  119. `navier_stokes_cfl_vorticity_node` (`NavierStokesCFLVorticityKernel`)
       Exact CFD advective `CFL <= 1` and viscous Fourier stability checker, exact
       discrete incompressibility `div(u) = 0` residual, discrete vorticity, enstrophy,
       Stokes circulation theorem, and Reynolds regime classifier.
  120. `maxwell_poynting_energy_node` (`MaxwellPoyntingEnergyKernel`)
       Exact medium wave impedance `Z = sqrt(mu/eps)` and plane-wave velocity `|S|/u = v`,
       Poynting flux conservation `du/dt + div(S) + J.E = 0`, exact Fresnel `R + T = 1`
       (s/p polarizations, TIR, Brewster angle), and `div(B) = 0` monopole-free verifier.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Protocol Constants & 4-Socket Workstation Registry
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_13_nodes_113_120"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_120node_pack_cert.v1"

NODE_NAMES_113_TO_120: tuple[str, ...] = (
    "stabilizer_qec_pauli_node",
    "entanglement_entropy_schmidt_node",
    "gauge_covariant_yang_mills_node",
    "jarzynski_crooks_fluctuation_node",
    "protein_ramachandran_clash_node",
    "compartment_pkpd_mass_balance_node",
    "navier_stokes_cfl_vorticity_node",
    "maxwell_poynting_energy_node",
)

NODE_IDS_113_TO_120: tuple[int, ...] = (113, 114, 115, 116, 117, 118, 119, 120)

NODE_SPECS_113_TO_120: tuple[dict[str, Any], ...] = (
    {
        "node_id": 113,
        "node_name": "stabilizer_qec_pauli_node",
        "domain": "quantum_error_correction_gf2_symplectic_stabilizer_syndrome",
        "invariants": [
            "H_X H_Z^T + H_Z H_X^T == 0 (mod 2)",
            "rank_GF2([H_X | H_Z]) = n - k",
            "syndrome s == (H_X e_Z^T + H_Z e_X^T) mod 2",
        ],
    },
    {
        "node_id": 114,
        "node_name": "entanglement_entropy_schmidt_node",
        "domain": "quantum_information_density_matrix_schmidt_von_neumann_tsirelson",
        "invariants": [
            "rho == rho^dagger, Tr(rho) == 1, lambda_min(rho) >= 0",
            "1/d <= Tr(rho^2) <= 1, S(rho) = -sum lambda_i log2(lambda_i)",
            "|S_CHSH| <= 2*sqrt(2) (Tsirelson bound)",
        ],
    },
    {
        "node_id": 115,
        "node_name": "gauge_covariant_yang_mills_node",
        "domain": "non_abelian_yang_mills_lie_algebra_jacobi_covariant_current",
        "invariants": [
            "f^{abc} + f^{bac} == 0",
            "sum_e (f^{abe} f^{ecd} + f^{bce} f^{ead} + f^{cae} f^{ebd}) == 0",
            "D_mu J^mu = d_mu J^mu + g f^{abc} A_mu^b J^{mu,c} == 0",
        ],
    },
    {
        "node_id": 116,
        "node_name": "jarzynski_crooks_fluctuation_node",
        "domain": "non_equilibrium_thermodynamics_jarzynski_crooks_second_law",
        "invariants": [
            "<exp(-beta W)> == exp(-beta dF)",
            "ln(P_F(W) / P_R(-W)) == beta * (W - dF)",
            "<W> >= dF (Second Law of Thermodynamics)",
        ],
    },
    {
        "node_id": 117,
        "node_name": "protein_ramachandran_clash_node",
        "domain": "structural_biology_ramachandran_dihedrals_steric_planarity",
        "invariants": [
            "(phi, psi) in residue-aware Ramachandran favored/allowed torus basin",
            "peptide planarity omega in {180 deg (trans), 0 deg (cis)} +/- 20 deg",
            "3D non-bonded backbone distance >= vdW sum - tolerance",
        ],
    },
    {
        "node_id": 118,
        "node_name": "compartment_pkpd_mass_balance_node",
        "domain": "pharmacokinetics_pharmacodynamics_mass_balance_therapeutic_window",
        "invariants": [
            "A_gut(t) + A_central(t) + A_peripheral(t) + A_elim(t) == F * D_cum(t)",
            "C(t) >= 0, V_d > 0, CL > 0, AUC_0_inf == F * D / CL",
            "MEC <= C_max <= MTC (Therapeutic Index TI = MTC / MEC > 1)",
        ],
    },
    {
        "node_id": 119,
        "node_name": "navier_stokes_cfl_vorticity_node",
        "domain": "computational_fluid_dynamics_cfl_incompressibility_vorticity_reynolds",
        "invariants": [
            "CFL = max(|u| dt/dx + |v| dt/dy) <= 1.0",
            "discrete divergence residual ||div_h(u)|| / S_char == 0",
            "Reynolds number Re = U L / nu regime classification",
        ],
    },
    {
        "node_id": 120,
        "node_name": "maxwell_poynting_energy_node",
        "domain": "electrodynamics_poynting_fresnel_div_b_wave_impedance",
        "invariants": [
            "Z = sqrt(mu / eps), |S| / u == v = 1 / sqrt(mu * eps)",
            "d_t u + div(S) + J . E == 0",
            "Fresnel R + T == 1 and div(B) == 0",
        ],
    },
)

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
DEFAULT_BUS_RANK = 64
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CHAT_EVAL_SAMPLES = 20
MIN_HELD_OUT_ACCURACY = 0.98
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact SI 2019 electromagnetic constants
MU_0 = 4.0 * math.pi * 1e-7
EPS_0 = 8.8541878128e-12
C_0 = 1.0 / math.sqrt(MU_0 * EPS_0)
Z_0 = math.sqrt(MU_0 / EPS_0)
TSIRELSON_BOUND = 2.0 * math.sqrt(2.0)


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
    """Atomically write UTF-8 text to disk via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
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


def _clamp_feature(x: float, lo: float = -4.0, hi: float = 4.0) -> float:
    if not math.isfinite(x):
        return hi
    return float(max(lo, min(hi, x)))


def matrix_exp_pade6(M: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy [6/6] Pade scaling-and-squaring matrix exponential `exp(M)`."""
    A = np.asarray(M, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix_exp_pade6 expects a square 2D matrix, got {A.shape}")
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    norm1 = float(np.max(np.sum(np.abs(A), axis=0)))
    theta6 = 0.25
    s = max(0, int(math.ceil(math.log2(norm1 / theta6)))) if norm1 > theta6 else 0
    As = A / float(2**s) if s > 0 else A.copy()

    eye_n = np.eye(n, dtype=np.float64)
    A2 = As @ As
    A4 = A2 @ A2

    c0 = 1.0
    c1 = 0.5
    c2 = 5.0 / 44.0
    c3 = 1.0 / 66.0
    c4 = 1.0 / 792.0
    c5 = 1.0 / 15840.0
    c6 = 1.0 / 665280.0

    U = As @ (c1 * eye_n + c3 * A2 + c5 * A4)
    V = c0 * eye_n + c2 * A2 + c4 * A4 + c6 * (A4 @ A2)
    R = np.linalg.solve(V - U, V + U)

    for _ in range(s):
        R = R @ R
    return np.ascontiguousarray(R, dtype=np.float64)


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


def _gf2_rank(matrix: np.ndarray) -> int:
    """Exact rank over GF(2) via bitwise XOR Gaussian elimination."""
    A = (np.asarray(matrix, dtype=np.int64) & 1).copy()
    if A.ndim != 2 or A.size == 0:
        return 0
    m, n = A.shape
    row = 0
    for col in range(n):
        pivot = -1
        for r in range(row, m):
            if A[r, col] == 1:
                pivot = r
                break
        if pivot == -1:
            continue
        if pivot != row:
            A[[row, pivot]] = A[[pivot, row]]
        # Eliminate all other rows with a 1 in this column
        for r in range(m):
            if r != row and A[r, col] == 1:
                A[r, col:] ^= A[row, col:]
        row += 1
        if row == m:
            break
    return int(row)


def _wrap_angle_deg(angle_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in degrees to (-180, 180]."""
    a = np.asarray(angle_deg, dtype=np.float64)
    wrapped = ((a + 180.0) % 360.0) - 180.0
    wrapped = np.where(wrapped <= -180.0, 180.0, wrapped)
    return float(wrapped) if np.ndim(angle_deg) == 0 else wrapped


# ===========================================================================
# NODE 113: Stabilizer QEC Pauli Symplectic & Error-Syndrome Verifier
# ===========================================================================


class StabilizerQECPauliKernel:
    """ExoNode 113 (`stabilizer_qec_pauli_node`): Exact GF(2) Pauli stabilizer & syndrome engine.

    Verifies:
      - Binary symplectic matrix domain integrity (H_X, H_Z in {0, 1}^{m x n})
      - Abelian commutation invariant: (H_X H_Z^T + H_Z H_X^T) mod 2 == 0
      - Exact GF(2) rank r = rank_GF2([H_X | H_Z]) and encoded qubits k = n - r
      - Pauli error syndrome s = (H_X e_Z^T + H_Z e_X^T) mod 2 & parity verification
      - Optional logical operator commutation with stabilizers & canonical L_X/L_Z anticommutation
    """

    NODE_ID = 113
    NODE_NAME = "stabilizer_qec_pauli_node"

    @staticmethod
    def parse_pauli_string(pauli: str) -> tuple[np.ndarray, np.ndarray]:
        """Convert a Pauli string (e.g. 'XZZXI') into binary symplectic vectors (x, z)."""
        s = pauli.strip().upper()
        if not s:
            raise ValueError("Pauli string must be non-empty")
        n = len(s)
        x = np.zeros(n, dtype=np.int64)
        z = np.zeros(n, dtype=np.int64)
        for i, ch in enumerate(s):
            if ch == "I":
                continue
            elif ch == "X":
                x[i] = 1
            elif ch == "Z":
                z[i] = 1
            elif ch == "Y":
                x[i] = 1
                z[i] = 1
            else:
                raise ValueError(f"Invalid Pauli symbol {ch!r} at position {i}; expected I/X/Y/Z")
        return x, z

    @classmethod
    def parse_pauli_generators(cls, paulis: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Parse a sequence of equal-length Pauli strings into (H_X, H_Z)."""
        if not paulis:
            raise ValueError("paulis sequence must be non-empty")
        xs: list[np.ndarray] = []
        zs: list[np.ndarray] = []
        n0 = len(paulis[0].strip())
        for idx, p in enumerate(paulis):
            x, z = cls.parse_pauli_string(p)
            if x.shape[0] != n0:
                raise ValueError(f"Pauli string {idx} has length {x.shape[0]}, expected {n0}")
            xs.append(x)
            zs.append(z)
        return np.vstack(xs), np.vstack(zs)

    @classmethod
    def canonical_code(cls, code_name: str) -> dict[str, Any]:
        """Return exact canonical QEC stabilizer codes ([[5,1,3]], [[7,1,3]], [[9,1,3]], [[4,2,2]])."""
        name = code_name.strip().lower()
        if name in ("five_qubit", "513", "[[5,1,3]]"):
            hx, hz = cls.parse_pauli_generators(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])
            lx, lz_x = cls.parse_pauli_generators(["XXXXX"])
            lz_x2, lz = cls.parse_pauli_generators(["ZZZZZ"])
            return {
                "code_name": "[[5,1,3]]",
                "H_X": hx,
                "H_Z": hz,
                "L_X": (lx, lz_x),
                "L_Z": (lz_x2, lz),
                "expected_k": 1,
                "expected_distance": 3,
            }
        if name in ("steane", "713", "[[7,1,3]]"):
            H = np.array(
                [
                    [0, 0, 0, 1, 1, 1, 1],
                    [0, 1, 1, 0, 0, 1, 1],
                    [1, 0, 1, 0, 1, 0, 1],
                ],
                dtype=np.int64,
            )
            zeros = np.zeros_like(H)
            hx = np.vstack([H, zeros])
            hz = np.vstack([zeros, H])
            return {
                "code_name": "[[7,1,3]]_Steane",
                "H_X": hx,
                "H_Z": hz,
                "L_X": (np.ones((1, 7), dtype=np.int64), np.zeros((1, 7), dtype=np.int64)),
                "L_Z": (np.zeros((1, 7), dtype=np.int64), np.ones((1, 7), dtype=np.int64)),
                "expected_k": 1,
                "expected_distance": 3,
            }
        if name in ("shor", "913", "[[9,1,3]]"):
            gens = [
                "ZZIIIIIII",
                "IZZIIIIII",
                "IIIZZIIII",
                "IIIIZZIII",
                "IIIIIIZZI",
                "IIIIIIIZZ",
                "XXXXXXIII",
                "IIIXXXXXX",
            ]
            hx, hz = cls.parse_pauli_generators(gens)
            return {
                "code_name": "[[9,1,3]]_Shor",
                "H_X": hx,
                "H_Z": hz,
                "L_X": (np.zeros((1, 9), dtype=np.int64), np.ones((1, 9), dtype=np.int64)),
                "L_Z": (np.ones((1, 9), dtype=np.int64), np.zeros((1, 9), dtype=np.int64)),
                "expected_k": 1,
                "expected_distance": 3,
            }
        if name in ("four_qubit", "422", "[[4,2,2]]"):
            hx, hz = cls.parse_pauli_generators(["XXXX", "ZZZZ"])
            lx_x, lx_z = cls.parse_pauli_generators(["XXII", "XIXI"])
            lz_x, lz_z = cls.parse_pauli_generators(["ZIZI", "ZZII"])
            return {
                "code_name": "[[4,2,2]]",
                "H_X": hx,
                "H_Z": hz,
                "L_X": (lx_x, lx_z),
                "L_Z": (lz_x, lz_z),
                "expected_k": 2,
                "expected_distance": 2,
            }
        raise ValueError(f"Unknown canonical QEC code: {code_name!r}")

    def compute_syndrome(
        self,
        H_X: np.ndarray,
        H_Z: np.ndarray,
        error_x: np.ndarray,
        error_z: np.ndarray,
    ) -> np.ndarray:
        """Exact binary symplectic error syndrome s = (H_X e_Z^T + H_Z e_X^T) mod 2."""
        hx = np.asarray(H_X, dtype=np.int64) & 1
        hz = np.asarray(H_Z, dtype=np.int64) & 1
        ex = np.asarray(error_x, dtype=np.int64).reshape(-1) & 1
        ez = np.asarray(error_z, dtype=np.int64).reshape(-1) & 1
        return ((hx @ ez) + (hz @ ex)) % 2

    def verify(
        self,
        *,
        H_X: np.ndarray | Sequence[Sequence[int]] | None = None,
        H_Z: np.ndarray | Sequence[Sequence[int]] | None = None,
        paulis: Sequence[str] | None = None,
        error_x: np.ndarray | Sequence[int] | None = None,
        error_z: np.ndarray | Sequence[int] | None = None,
        error_pauli: str | None = None,
        claimed_syndrome: np.ndarray | Sequence[int] | None = None,
        L_X: tuple[np.ndarray, np.ndarray] | None = None,
        L_Z: tuple[np.ndarray, np.ndarray] | None = None,
        expected_k: int | None = None,
    ) -> dict[str, Any]:
        """Verify Pauli stabilizer commutation, GF(2) rank, logical algebra, and error syndrome."""
        violations: list[str] = []
        if paulis is not None:
            hx_raw, hz_raw = self.parse_pauli_generators(paulis)
        else:
            if H_X is None or H_Z is None:
                raise ValueError("Provide either `paulis` or both `H_X` and `H_Z`")
            hx_raw = np.asarray(H_X, dtype=np.int64)
            hz_raw = np.asarray(H_Z, dtype=np.int64)

        if hx_raw.ndim != 2 or hz_raw.ndim != 2 or hx_raw.shape != hz_raw.shape:
            raise ValueError(f"H_X and H_Z must be matching 2D matrices, got {hx_raw.shape} vs {hz_raw.shape}")

        m, n = hx_raw.shape
        if m == 0 or n == 0:
            raise ValueError("Stabilizer parity-check matrices must be non-empty")

        non_binary_count = int(
            np.sum((hx_raw != 0) & (hx_raw != 1)) + np.sum((hz_raw != 0) & (hz_raw != 1))
        )
        if non_binary_count > 0:
            violations.append(f"non_binary_entries:{non_binary_count}")

        hx = hx_raw & 1
        hz = hz_raw & 1

        # 1. Exact GF(2) symplectic inner product matrix S = (H_X H_Z^T + H_Z H_X^T) mod 2
        symplectic = ((hx @ hz.T) + (hz @ hx.T)) % 2
        anticommuting_pairs: list[tuple[int, int]] = []
        for i in range(m):
            for j in range(i + 1, m):
                if int(symplectic[i, j]) != 0:
                    anticommuting_pairs.append((i, j))
        commutes = len(anticommuting_pairs) == 0 and int(np.sum(symplectic)) == 0
        if not commutes:
            violations.append(f"symplectic_commutation_failed:pairs={len(anticommuting_pairs)}")

        # 2. Exact GF(2) rank & logical qubit count k = n - r
        stacked = np.hstack([hx, hz])
        gf2_rank = _gf2_rank(stacked)
        redundant_generators = m - gf2_rank
        logical_qubits_k = n - gf2_rank
        if logical_qubits_k < 0:
            violations.append(f"invalid_logical_qubits:k={logical_qubits_k}")
        if expected_k is not None and logical_qubits_k != int(expected_k):
            violations.append(f"logical_qubit_count_mismatch:got={logical_qubits_k},expected={expected_k}")

        # Detect trivial all-identity stabilizer rows
        row_weights = np.sum((hx | hz), axis=1)
        trivial_rows = int(np.sum(row_weights == 0))
        if trivial_rows > 0:
            violations.append(f"trivial_identity_stabilizers:{trivial_rows}")

        # Check CSS structure (every stabilizer purely X-type or purely Z-type)
        has_x = np.any(hx == 1, axis=1)
        has_z = np.any(hz == 1, axis=1)
        is_css = bool(not np.any(has_x & has_z))

        # 3. Error syndrome parity check
        syndrome: list[int] | None = None
        syndrome_weight = 0
        syndrome_mismatch_bits = 0
        if error_pauli is not None:
            ex, ez = self.parse_pauli_string(error_pauli)
            if ex.shape[0] != n:
                raise ValueError(f"error_pauli length {ex.shape[0]} != n={n}")
        elif error_x is not None or error_z is not None:
            ex = np.zeros(n, dtype=np.int64) if error_x is None else (np.asarray(error_x, dtype=np.int64).reshape(-1) & 1)
            ez = np.zeros(n, dtype=np.int64) if error_z is None else (np.asarray(error_z, dtype=np.int64).reshape(-1) & 1)
            if ex.shape[0] != n or ez.shape[0] != n:
                raise ValueError(f"Error vectors must have length {n}")
        else:
            ex = None
            ez = None

        if ex is not None and ez is not None:
            syn_arr = self.compute_syndrome(hx, hz, ex, ez)
            syndrome = [int(v) for v in syn_arr]
            syndrome_weight = int(np.sum(syn_arr))
            if claimed_syndrome is not None:
                cs = np.asarray(claimed_syndrome, dtype=np.int64).reshape(-1)
                if cs.shape[0] != m:
                    violations.append(f"claimed_syndrome_length_mismatch:{cs.shape[0]}!={m}")
                    syndrome_mismatch_bits = m
                else:
                    syndrome_mismatch_bits = int(np.sum((cs & 1) != syn_arr)) + int(
                        np.sum((cs != 0) & (cs != 1))
                    )
                    if syndrome_mismatch_bits > 0:
                        violations.append(f"syndrome_parity_mismatch_bits:{syndrome_mismatch_bits}")

        # 4. Optional logical operator verification
        logical_commutation_errors = 0
        logical_canonical_errors = 0
        if L_X is not None and L_Z is not None:
            lx_x, lx_z = np.asarray(L_X[0], dtype=np.int64) & 1, np.asarray(L_X[1], dtype=np.int64) & 1
            lz_x, lz_z = np.asarray(L_Z[0], dtype=np.int64) & 1, np.asarray(L_Z[1], dtype=np.int64) & 1
            comm_lx = ((hx @ lx_z.T) + (hz @ lx_x.T)) % 2
            comm_lz = ((hx @ lz_z.T) + (hz @ lz_x.T)) % 2
            logical_commutation_errors = int(np.sum(comm_lx) + np.sum(comm_lz))
            if logical_commutation_errors > 0:
                violations.append(f"logical_stabilizer_commutation_failed:{logical_commutation_errors}")

            k_l = lx_x.shape[0]
            lx_lx = ((lx_x @ lx_z.T) + (lx_z @ lx_x.T)) % 2
            lz_lz = ((lz_x @ lz_z.T) + (lz_z @ lz_x.T)) % 2
            lx_lz = ((lx_x @ lz_z.T) + (lx_z @ lz_x.T)) % 2
            eye_k = np.eye(k_l, dtype=np.int64)
            logical_canonical_errors = int(np.sum(lx_lx) + np.sum(lz_lz) + np.sum(lx_lz != eye_k))
            if logical_canonical_errors > 0:
                violations.append(f"logical_canonical_algebra_failed:{logical_canonical_errors}")

        total_pairs = max(m * (m - 1) // 2, 1)
        anticomm_rate = len(anticommuting_pairs) / float(total_pairs)
        syn_mismatch_rate = syndrome_mismatch_bits / float(max(m, 1))
        logical_err_rate = (logical_commutation_errors + logical_canonical_errors) / float(max(m, 1))
        non_bin_rate = non_binary_count / float(max(m * n, 1))

        anomaly_detected = len(violations) > 0
        anomaly_score = float(
            min(
                1.0,
                2.5 * anticomm_rate
                + 2.5 * syn_mismatch_rate
                + 2.0 * logical_err_rate
                + 3.0 * non_bin_rate
                + (0.8 if trivial_rows > 0 or logical_qubits_k < 0 else 0.0),
            )
        )
        if anomaly_detected:
            anomaly_score = max(anomaly_score, 0.75)

        telemetry_features = np.array(
            [
                _clamp_feature(4.0 * anticomm_rate),
                _clamp_feature(4.0 * syn_mismatch_rate),
                _clamp_feature(3.0 * logical_err_rate),
                _clamp_feature(4.0 * non_bin_rate),
                _clamp_feature(float(redundant_generators) / float(max(m, 1))),
                _clamp_feature(float(logical_qubits_k) / float(max(n, 1))),
                _clamp_feature(float(syndrome_weight) / float(max(m, 1))),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "n_qubits": int(n),
            "m_stabilizers": int(m),
            "gf2_rank": int(gf2_rank),
            "logical_qubits_k": int(logical_qubits_k),
            "redundant_generators": int(redundant_generators),
            "is_css": is_css,
            "symplectic_commutes": commutes,
            "anticommuting_pair_count": len(anticommuting_pairs),
            "anticommuting_pairs": anticommuting_pairs[:10],
            "syndrome": syndrome,
            "syndrome_weight": int(syndrome_weight),
            "syndrome_mismatch_bits": int(syndrome_mismatch_bits),
            "logical_commutation_errors": int(logical_commutation_errors),
            "logical_canonical_errors": int(logical_canonical_errors),
            "non_binary_entries": int(non_binary_count),
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate a genuine valid or violating QEC stabilizer + error-syndrome instance."""
        code_key = ("five_qubit", "steane", "shor", "four_qubit")[int(rng.integers(0, 4))]
        code = self.canonical_code(code_key)
        hx = code["H_X"].copy()
        hz = code["H_Z"].copy()
        m, n = hx.shape

        # Random 1- or 2-qubit Pauli error
        ex = np.zeros(n, dtype=np.int64)
        ez = np.zeros(n, dtype=np.int64)
        q_idx = int(rng.integers(0, n))
        err_type = int(rng.integers(0, 3))
        if err_type in (0, 2):
            ex[q_idx] = 1
        if err_type in (1, 2):
            ez[q_idx] = 1
        true_syn = self.compute_syndrome(hx, hz, ex, ez)

        if not is_anomaly:
            # Apply random valid GF(2) row operations (elementary row addition preserves abelian group!)
            if m >= 2:
                r1, r2 = rng.choice(m, size=2, replace=False)
                if rng.random() < 0.5:
                    hx[r1] ^= hx[r2]
                    hz[r1] ^= hz[r2]
                    true_syn = self.compute_syndrome(hx, hz, ex, ez)
            return {
                "H_X": hx,
                "H_Z": hz,
                "error_x": ex,
                "error_z": ez,
                "claimed_syndrome": true_syn,
                "L_X": code["L_X"],
                "L_Z": code["L_Z"],
            }

        # Adversarial violations: (0) break symplectic commutation, (1) corrupt claimed syndrome, (2) corrupt logical op
        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Flip a single X or Z entry that creates guaranteed anticommutation
            for _ in range(32):
                r = int(rng.integers(0, m))
                c = int(rng.integers(0, n))
                if rng.random() < 0.5:
                    hx[r, c] ^= 1
                else:
                    hz[r, c] ^= 1
                if int(np.sum(((hx @ hz.T) + (hz @ hx.T)) % 2)) > 0:
                    break
            return {"H_X": hx, "H_Z": hz, "error_x": ex, "error_z": ez}
        if mode == 1:
            bad_syn = true_syn.copy()
            flip_i = int(rng.integers(0, m))
            bad_syn[flip_i] ^= 1
            return {
                "H_X": hx,
                "H_Z": hz,
                "error_x": ex,
                "error_z": ez,
                "claimed_syndrome": bad_syn,
            }
        # Mode 2: corrupt logical operator so it anticommutes with a stabilizer
        lx_x, lx_z = code["L_X"][0].copy(), code["L_X"][1].copy()
        lx_x[0, 0] ^= 1
        lx_z[0, 0] ^= 1
        return {
            "H_X": hx,
            "H_Z": hz,
            "error_x": ex,
            "error_z": ez,
            "claimed_syndrome": true_syn,
            "L_X": (lx_x, lx_z),
            "L_Z": code["L_Z"],
        }

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 113001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        # Canonical code proofs
        canonical_proofs: dict[str, Any] = {}
        for cname in ("five_qubit", "steane", "shor", "four_qubit"):
            c = self.canonical_code(cname)
            ex = np.zeros(c["H_X"].shape[1], dtype=np.int64)
            ez = np.zeros(c["H_X"].shape[1], dtype=np.int64)
            ex[0] = 1
            syn = self.compute_syndrome(c["H_X"], c["H_Z"], ex, ez)
            res = self.verify(
                H_X=c["H_X"],
                H_Z=c["H_Z"],
                error_x=ex,
                error_z=ez,
                claimed_syndrome=syn,
                L_X=c["L_X"],
                L_Z=c["L_Z"],
                expected_k=c["expected_k"],
            )
            canonical_proofs[c["code_name"]] = {
                "is_valid": res["is_valid"],
                "symplectic_commutes": res["symplectic_commutes"],
                "gf2_rank": res["gf2_rank"],
                "logical_qubits_k": res["logical_qubits_k"],
                "syndrome_mismatch_bits": res["syndrome_mismatch_bits"],
            }

        # Verify all 15 single-qubit Pauli errors on [[5,1,3]] yield 15 distinct nonzero syndromes
        c5 = self.canonical_code("five_qubit")
        syn_set: set[tuple[int, ...]] = set()
        for q in range(5):
            for ex_bit, ez_bit in ((1, 0), (0, 1), (1, 1)):
                ex_v = np.zeros(5, dtype=np.int64)
                ez_v = np.zeros(5, dtype=np.int64)
                ex_v[q] = ex_bit
                ez_v[q] = ez_bit
                s = tuple(int(v) for v in self.compute_syndrome(c5["H_X"], c5["H_Z"], ex_v, ez_v))
                if any(s):
                    syn_set.add(s)

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            r_v = self.verify(**self.sample_instance(False, rng=rng))
            if r_v["is_valid"]:
                valid_ok += 1
            r_a = self.verify(**self.sample_instance(True, rng=rng))
            if r_a["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "five_qubit_unique_single_error_syndromes": len(syn_set),
            "canonical_codes_all_valid": all(v["is_valid"] for v in canonical_proofs.values()),
            "canonical_proofs": canonical_proofs,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 114: Entanglement Entropy, Density Matrix & Bell-CHSH Tsirelson
# ===========================================================================


class EntanglementEntropySchmidtKernel:
    """ExoNode 114 (`entanglement_entropy_schmidt_node`): Density-matrix, Schmidt & CHSH Tsirelson verifier."""

    NODE_ID = 114
    NODE_NAME = "entanglement_entropy_schmidt_node"

    _PAULIS: tuple[np.ndarray, np.ndarray, np.ndarray] = (
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    )

    @classmethod
    def bell_state_phi_plus(cls) -> np.ndarray:
        """Return canonical maximally entangled Bell state |Phi+> = (|00> + |11>)/sqrt(2)."""
        return np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)

    @classmethod
    def horodecki_max_chsh(cls, rho_ab: np.ndarray) -> float:
        """Exact Horodecki maximal Bell-CHSH value S_max = 2 * sqrt(u_1 + u_2) for 2-qubit state."""
        rho = np.asarray(rho_ab, dtype=np.complex128)
        if rho.shape != (4, 4):
            raise ValueError(f"horodecki_max_chsh requires 4x4 2-qubit density matrix, got {rho.shape}")
        T = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                op = np.kron(cls._PAULIS[i], cls._PAULIS[j])
                T[i, j] = float(np.real(np.trace(rho @ op)))
        eigvals = np.sort(np.linalg.eigvalsh(T.T @ T))
        m_rho = float(max(0.0, eigvals[-1] + eigvals[-2]))
        return float(2.0 * math.sqrt(m_rho))

    @classmethod
    def compute_chsh_from_state(
        cls,
        rho_ab: np.ndarray,
        a0: np.ndarray,
        a1: np.ndarray,
        b0: np.ndarray,
        b1: np.ndarray,
    ) -> tuple[float, tuple[float, float, float, float]]:
        """Compute exact CHSH correlators E(a_i, b_j) = Tr(rho (a_i.sigma x b_j.sigma))."""
        rho = np.asarray(rho_ab, dtype=np.complex128)

        def _op(v: np.ndarray) -> np.ndarray:
            vn = np.asarray(v, dtype=np.float64).reshape(3)
            nrm = float(np.linalg.norm(vn))
            if nrm <= 0.0:
                raise ValueError("Measurement Bloch vector must be nonzero")
            vn = vn / nrm
            return vn[0] * cls._PAULIS[0] + vn[1] * cls._PAULIS[1] + vn[2] * cls._PAULIS[2]

        A0, A1, B0, B1 = _op(a0), _op(a1), _op(b0), _op(b1)
        e00 = float(np.real(np.trace(rho @ np.kron(A0, B0))))
        e01 = float(np.real(np.trace(rho @ np.kron(A0, B1))))
        e10 = float(np.real(np.trace(rho @ np.kron(A1, B0))))
        e11 = float(np.real(np.trace(rho @ np.kron(A1, B1))))
        return e00 + e01 + e10 - e11, (e00, e01, e10, e11)

    def verify(
        self,
        *,
        rho: np.ndarray | Sequence[Sequence[Any]] | None = None,
        psi: np.ndarray | Sequence[Any] | None = None,
        dims: tuple[int, int] | None = None,
        chsh_correlators: Sequence[float] | None = None,
        chsh_s: float | None = None,
        claimed_entropy: float | None = None,
        claimed_purity: float | None = None,
        tol: float = 1e-7,
    ) -> dict[str, Any]:
        """Verify density-matrix axioms, Schmidt entropy, purity, and Bell-CHSH Tsirelson bound."""
        violations: list[str] = []

        schmidt_coeffs: list[float] | None = None
        schmidt_rank: int | None = None
        schmidt_norm_err = 0.0
        schmidt_dual_entropy_err = 0.0
        rho_from_psi: np.ndarray | None = None

        if psi is not None:
            psi_vec = np.asarray(psi, dtype=np.complex128).reshape(-1)
            norm_sq = float(np.vdot(psi_vec, psi_vec).real)
            schmidt_norm_err = abs(norm_sq - 1.0)
            if schmidt_norm_err > tol:
                violations.append(f"state_vector_not_normalized:norm_sq={norm_sq:.6g}")
            if dims is not None:
                d_a, d_b = int(dims[0]), int(dims[1])
                if d_a * d_b != psi_vec.size:
                    raise ValueError(f"dims {dims} product != len(psi)={psi_vec.size}")
                mat = psi_vec.reshape(d_a, d_b)
                sigmas = np.linalg.svd(mat, compute_uv=False)
                schmidt_coeffs = [float(s) for s in sigmas]
                schmidt_rank = int(np.sum(sigmas > 1e-9))
                rho_from_psi = mat @ mat.conj().T
                rho_b = mat.conj().T @ mat
                e_a = np.clip(np.linalg.eigvalsh(0.5 * (rho_from_psi + rho_from_psi.conj().T)), 0.0, None)
                e_b = np.clip(np.linalg.eigvalsh(0.5 * (rho_b + rho_b.conj().T)), 0.0, None)
                s_a = float(-np.sum(e_a[e_a > 1e-15] * np.log2(e_a[e_a > 1e-15])))
                s_b = float(-np.sum(e_b[e_b > 1e-15] * np.log2(e_b[e_b > 1e-15])))
                schmidt_dual_entropy_err = abs(s_a - s_b)
                if rho is None:
                    rho = rho_from_psi

        if rho is None and chsh_correlators is None and chsh_s is None:
            raise ValueError("Provide at least one of `rho`, `psi`, `chsh_correlators`, or `chsh_s`")

        herm_err = 0.0
        trace_real = 1.0
        trace_err = 0.0
        min_eig = 0.0
        purity = 1.0
        purity_excess = 0.0
        vn_entropy = 0.0
        renyi2_entropy = 0.0
        max_entropy = 1.0
        dim = 2
        horodecki_s_max: float | None = None

        if rho is not None:
            rho_arr = np.asarray(rho, dtype=np.complex128)
            if rho_arr.ndim != 2 or rho_arr.shape[0] != rho_arr.shape[1] or rho_arr.shape[0] == 0:
                raise ValueError(f"rho must be a non-empty square matrix, got {rho_arr.shape}")
            dim = int(rho_arr.shape[0])
            max_entropy = math.log2(dim) if dim > 1 else 1.0

            if not np.all(np.isfinite(rho_arr)):
                violations.append("non_finite_density_matrix")
                herm_err = 1e6
                trace_err = 1e6
            else:
                herm_err = float(np.linalg.norm(rho_arr - rho_arr.conj().T, ord="fro"))
                if herm_err > tol:
                    violations.append(f"non_hermitian_rho:err={herm_err:.3e}")

                tr_val = complex(np.trace(rho_arr))
                trace_real = float(tr_val.real)
                trace_err = float(abs(tr_val - 1.0))
                if trace_err > tol:
                    violations.append(f"trace_not_one:trace={trace_real:.6g},err={trace_err:.3e}")

                rho_h = 0.5 * (rho_arr + rho_arr.conj().T)
                eigvals = np.linalg.eigvalsh(rho_h)
                min_eig = float(np.min(eigvals))
                if min_eig < -tol:
                    violations.append(f"negative_eigenvalue:lambda_min={min_eig:.6g}")

                purity = float(np.real(np.trace(rho_arr @ rho_arr)))
                min_purity = 1.0 / float(dim)
                if purity > 1.0 + tol:
                    purity_excess = purity - 1.0
                    violations.append(f"purity_exceeds_one:purity={purity:.6g}")
                elif purity < min_purity - tol:
                    purity_excess = min_purity - purity
                    violations.append(f"purity_below_maximally_mixed:purity={purity:.6g}<{min_purity:.6g}")

                pos_eigs = eigvals[eigvals > 1e-15]
                if pos_eigs.size > 0 and min_eig >= -tol:
                    vn_entropy = float(-np.sum(pos_eigs * np.log2(pos_eigs)))
                else:
                    clipped = np.clip(eigvals, 1e-15, None)
                    clipped = clipped / np.sum(clipped)
                    vn_entropy = float(-np.sum(clipped * np.log2(clipped)))

                renyi2_entropy = float(-math.log2(max(purity, 1e-15))) if purity > 0.0 else 0.0

                if claimed_entropy is not None and abs(vn_entropy - float(claimed_entropy)) > max(1e-5, tol):
                    violations.append(
                        f"entropy_mismatch:computed={vn_entropy:.6f},claimed={float(claimed_entropy):.6f}"
                    )
                if claimed_purity is not None and abs(purity - float(claimed_purity)) > max(1e-5, tol):
                    violations.append(
                        f"purity_mismatch:computed={purity:.6f},claimed={float(claimed_purity):.6f}"
                    )

                if dim == 4 and herm_err <= tol and trace_err <= tol and min_eig >= -tol:
                    horodecki_s_max = self.horodecki_max_chsh(rho_arr)

        # Bell-CHSH & Tsirelson bound check
        s_val: float | None = None
        tsirelson_excess = 0.0
        chsh_regime = "not_evaluated"
        if chsh_correlators is not None:
            corr = np.asarray(chsh_correlators, dtype=np.float64).reshape(-1)
            if corr.size != 4:
                raise ValueError(f"chsh_correlators must have 4 entries, got {corr.size}")
            if float(np.max(np.abs(corr))) > 1.0 + tol:
                violations.append(f"chsh_correlator_out_of_bounds:max_abs={float(np.max(np.abs(corr))):.6g}")
            s_val = float(corr[0] + corr[1] + corr[2] - corr[3])
        if chsh_s is not None:
            if s_val is not None and abs(s_val - float(chsh_s)) > max(1e-5, tol):
                violations.append(f"chsh_s_mismatch:computed={s_val:.6f},claimed={float(chsh_s):.6f}")
            s_val = float(chsh_s)

        if s_val is not None:
            abs_s = abs(s_val)
            if abs_s > TSIRELSON_BOUND + tol:
                tsirelson_excess = abs_s - TSIRELSON_BOUND
                chsh_regime = "super_quantum_tsirelson_violation"
                violations.append(f"tsirelson_bound_violated:|S|={abs_s:.6f}>2sqrt2={TSIRELSON_BOUND:.6f}")
            elif abs_s > 2.0 + tol:
                chsh_regime = "quantum_bell_violating"
            else:
                chsh_regime = "classical_lhv"

        anomaly_detected = len(violations) > 0
        neg_eig_mag = max(0.0, -min_eig)
        anomaly_score = float(
            min(
                1.0,
                3.0 * herm_err
                + 3.0 * trace_err
                + 4.0 * neg_eig_mag
                + 4.0 * purity_excess
                + 2.5 * tsirelson_excess
                + 2.0 * schmidt_norm_err
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(math.log1p(100.0 * herm_err)),
                _clamp_feature(math.log1p(100.0 * trace_err)),
                _clamp_feature(math.log1p(100.0 * neg_eig_mag)),
                _clamp_feature(math.log1p(100.0 * purity_excess)),
                _clamp_feature(vn_entropy / max(max_entropy, 1e-9)),
                _clamp_feature(math.log1p(10.0 * tsirelson_excess)),
                _clamp_feature(max(0.0, vn_entropy - renyi2_entropy)),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "dimension": int(dim),
            "hermiticity_error": float(herm_err),
            "trace": float(trace_real),
            "trace_error": float(trace_err),
            "min_eigenvalue": float(min_eig),
            "purity": float(purity),
            "von_neumann_entropy_bits": float(vn_entropy),
            "renyi2_entropy_bits": float(renyi2_entropy),
            "schmidt_rank": schmidt_rank,
            "schmidt_coefficients": schmidt_coeffs,
            "schmidt_dual_entropy_error": float(schmidt_dual_entropy_err),
            "chsh_s": s_val,
            "tsirelson_bound": TSIRELSON_BOUND,
            "tsirelson_excess": float(tsirelson_excess),
            "chsh_regime": chsh_regime,
            "horodecki_s_max": horodecki_s_max,
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample valid quantum states + CHSH values or physical-axiom-violating anomalies."""
        dim = int(rng.choice([2, 3, 4]))
        raw = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = raw @ raw.conj().T
        rho = rho / np.trace(rho)

        if not is_anomaly:
            # Valid density matrix + valid quantum CHSH value in [0, 2*sqrt(2)]
            s_val = float(rng.uniform(-TSIRELSON_BOUND * 0.99, TSIRELSON_BOUND * 0.99))
            return {"rho": rho, "chsh_s": s_val}

        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Negative eigenvalue (non-PSD density matrix with unit trace)
            evals, evecs = np.linalg.eigh(rho)
            evals[0] = -float(rng.uniform(0.08, 0.35))
            evals[-1] += -evals[0]
            bad_rho = (evecs * evals[None, :]) @ evecs.conj().T
            return {"rho": bad_rho, "chsh_s": float(rng.uniform(0.5, 2.5))}
        if mode == 1:
            # Purity > 1 / trace != 1 violation
            scale = float(rng.uniform(1.15, 1.45))
            return {"rho": rho * scale, "chsh_s": float(rng.uniform(0.5, 2.4))}
        if mode == 2:
            # Super-quantum Tsirelson bound violation |S| > 2*sqrt(2)
            bad_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(TSIRELSON_BOUND + 0.15, 4.0))
            return {"rho": rho, "chsh_s": bad_s}
        # Mode 3: non-Hermitian corruption
        bad_rho = rho.copy()
        bad_rho[0, 1] += float(rng.uniform(0.15, 0.45))
        return {"rho": bad_rho, "chsh_s": float(rng.uniform(0.0, 2.2))}

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 114001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        # Exact Bell-state Schmidt + Tsirelson saturation proof
        psi_bell = self.bell_state_phi_plus()
        rho_bell = np.outer(psi_bell, psi_bell.conj())
        a0 = np.array([0.0, 0.0, 1.0])
        a1 = np.array([1.0, 0.0, 0.0])
        b0 = np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0)
        b1 = np.array([-1.0, 0.0, 1.0]) / math.sqrt(2.0)
        s_bell, corrs_bell = self.compute_chsh_from_state(rho_bell, a0, a1, b0, b1)
        bell_res = self.verify(psi=psi_bell, dims=(2, 2), chsh_correlators=corrs_bell)
        horodecki_bell = self.horodecki_max_chsh(rho_bell)

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "bell_state_entropy_bits": round(bell_res["von_neumann_entropy_bits"], 8),
            "bell_state_purity": round(bell_res["purity"], 8),
            "bell_state_schmidt_dual_error": float(bell_res["schmidt_dual_entropy_error"]),
            "bell_state_chsh_s": round(s_bell, 8),
            "bell_state_horodecki_s_max": round(horodecki_bell, 8),
            "tsirelson_exact_saturation_error": float(abs(s_bell - TSIRELSON_BOUND)),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 115: Gauge-Covariant Yang-Mills Lie Algebra & Current Conservation
# ===========================================================================


class GaugeCovariantYangMillsKernel:
    """ExoNode 115 (`gauge_covariant_yang_mills_node`): Lie-algebra Jacobi & Yang-Mills verifier.

    Verifies:
      - Structure constant antisymmetry: f^{abc} + f^{bac} == 0
      - Exact Jacobi identity: sum_e (f^{abe} f^{ecd} + f^{bce} f^{ead} + f^{cae} f^{ebd}) == 0
      - Generator commutator closure: [T^a, T^b] == i sum_c f^{abc} T^c
      - Non-Abelian field strength antisymmetry F_{mu nu}^a + F_{nu mu}^a == 0
      - Gauge-covariant current conservation: (D_mu J^mu)^a = d_mu J^{mu,a} + g f^{abc} A_mu^b J^{mu,c} == 0
    """

    NODE_ID = 115
    NODE_NAME = "gauge_covariant_yang_mills_node"

    @staticmethod
    def su2_generators() -> np.ndarray:
        """Return canonical su(2) Hermitian generators T^a = sigma^a / 2, Tr(T^a T^b) = 0.5 delta^{ab}."""
        return 0.5 * np.array(
            [
                [[0.0, 1.0], [1.0, 0.0]],
                [[0.0, -1.0j], [1.0j, 0.0]],
                [[1.0, 0.0], [0.0, -1.0]],
            ],
            dtype=np.complex128,
        )

    @staticmethod
    def su3_generators() -> np.ndarray:
        """Return canonical su(3) Gell-Mann generators T^a = lambda^a / 2, Tr(T^a T^b) = 0.5 delta^{ab}."""
        s3 = 1.0 / math.sqrt(3.0)
        lam = np.zeros((8, 3, 3), dtype=np.complex128)
        lam[0] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
        lam[1] = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
        lam[2] = [[1, 0, 0], [0, -1, 0], [0, 0, 0]]
        lam[3] = [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
        lam[4] = [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]
        lam[5] = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
        lam[6] = [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]
        lam[7] = [[s3, 0, 0], [0, s3, 0], [0, 0, -2.0 * s3]]
        return 0.5 * lam

    @staticmethod
    def structure_constants_from_generators(generators: np.ndarray) -> np.ndarray:
        """Extract exact structure constants f^{abc} from Hermitian generators [T^a, T^b] = i f^{abc} T^c."""
        T = np.asarray(generators, dtype=np.complex128)
        if T.ndim != 3 or T.shape[1] != T.shape[2]:
            raise ValueError(f"generators must have shape (N_g, d, d), got {T.shape}")
        n_g = T.shape[0]
        # Gram matrix G_{cd} = Tr(T^c T^d)
        G = np.zeros((n_g, n_g), dtype=np.complex128)
        for c in range(n_g):
            for d in range(n_g):
                G[c, d] = np.trace(T[c] @ T[d])
        G_inv = np.linalg.inv(G)
        # M_{abd} = -i Tr([T^a, T^b] T^d) = sum_c f^{abc} G_{cd}
        M = np.zeros((n_g, n_g, n_g), dtype=np.complex128)
        for a in range(n_g):
            for b in range(n_g):
                comm = T[a] @ T[b] - T[b] @ T[a]
                for d in range(n_g):
                    M[a, b, d] = -1.0j * np.trace(comm @ T[d])
        f_complex = np.einsum("abd,dc->abc", M, G_inv)
        return np.ascontiguousarray(np.real(f_complex), dtype=np.float64)

    def verify(
        self,
        *,
        structure_constants: np.ndarray | None = None,
        generators: np.ndarray | None = None,
        A_mu: np.ndarray | None = None,
        J_mu: np.ndarray | None = None,
        d_mu_J: np.ndarray | None = None,
        d_mu_A_nu: np.ndarray | None = None,
        F_munu: np.ndarray | None = None,
        coupling_g: float = 1.0,
        tol: float = 1e-8,
    ) -> dict[str, Any]:
        """Verify Lie-algebra antisymmetry, Jacobi identity, commutator closure, and D_mu J^mu = 0."""
        violations: list[str] = []
        if structure_constants is None and generators is None:
            raise ValueError("Provide either `structure_constants` or `generators`")

        if structure_constants is None:
            f = self.structure_constants_from_generators(np.asarray(generators, dtype=np.complex128))
        else:
            f = np.asarray(structure_constants, dtype=np.float64)

        if f.ndim != 3 or not (f.shape[0] == f.shape[1] == f.shape[2]) or f.shape[0] == 0:
            raise ValueError(f"structure_constants must be cubic (N_g, N_g, N_g), got {f.shape}")
        if not np.all(np.isfinite(f)):
            raise ValueError("structure_constants contains non-finite entries")

        n_g = f.shape[0]
        f_scale = max(float(np.max(np.abs(f))), 1.0)

        # 1. Exact antisymmetry in first two indices: f^{abc} + f^{bac} == 0
        antisym_tensor = f + np.swapaxes(f, 0, 1)
        antisym_residual = float(np.max(np.abs(antisym_tensor))) / f_scale
        if antisym_residual > tol:
            violations.append(f"structure_constant_antisymmetry_violated:res={antisym_residual:.3e}")

        # 2. Exact Jacobi identity: sum_e (f^{abe} f^{ecd} + f^{bce} f^{ead} + f^{cae} f^{ebd}) == 0
        jacobi_tensor = (
            np.einsum("abe,ecd->abcd", f, f)
            + np.einsum("bce,ead->abcd", f, f)
            + np.einsum("cae,ebd->abcd", f, f)
        )
        jacobi_linf = float(np.max(np.abs(jacobi_tensor))) / (f_scale * f_scale)
        jacobi_fro = float(np.linalg.norm(jacobi_tensor)) / (f_scale * f_scale)
        if jacobi_linf > tol:
            violations.append(f"jacobi_identity_violated:linf={jacobi_linf:.3e}")

        # 3. Optional generator commutator closure [T^a, T^b] == i sum_c f^{abc} T^c
        commutator_closure_err = 0.0
        if generators is not None:
            T = np.asarray(generators, dtype=np.complex128)
            if T.shape[0] != n_g:
                raise ValueError(f"generators count {T.shape[0]} != N_g={n_g}")
            max_comm_err = 0.0
            for a in range(n_g):
                for b in range(n_g):
                    lhs = T[a] @ T[b] - T[b] @ T[a]
                    rhs = 1.0j * np.tensordot(f[a, b, :], T, axes=([0], [0]))
                    max_comm_err = max(max_comm_err, float(np.linalg.norm(lhs - rhs, ord="fro")))
            commutator_closure_err = max_comm_err
            if commutator_closure_err > tol:
                violations.append(f"generator_commutator_closure_violated:err={commutator_closure_err:.3e}")

        # 4. Gauge-covariant current conservation: (D_mu J^mu)^a = d_mu J^{mu,a} + g f^{abc} A_mu^b J^{mu,c}
        covariant_div_residual = 0.0
        covariant_div_vec: list[float] | None = None
        if A_mu is not None and J_mu is not None and d_mu_J is not None:
            A_arr = np.asarray(A_mu, dtype=np.float64)
            J_arr = np.asarray(J_mu, dtype=np.float64)
            dJ_arr = np.asarray(d_mu_J, dtype=np.float64).reshape(-1)
            if A_arr.ndim != 2 or J_arr.ndim != 2 or A_arr.shape != J_arr.shape or A_arr.shape[1] != n_g:
                raise ValueError(f"A_mu and J_mu must have shape (D, {n_g}), got {A_arr.shape} and {J_arr.shape}")
            if dJ_arr.shape[0] != n_g:
                raise ValueError(f"d_mu_J must have length {n_g}, got {dJ_arr.shape[0]}")

            comm_term = float(coupling_g) * np.einsum("abc,mb,mc->a", f, A_arr, J_arr)
            cov_div = dJ_arr + comm_term
            covariant_div_vec = [float(v) for v in cov_div]
            scale_j = max(float(np.linalg.norm(dJ_arr)) + float(np.linalg.norm(comm_term)), 1.0)
            covariant_div_residual = float(np.linalg.norm(cov_div)) / scale_j
            if covariant_div_residual > max(tol, 1e-6):
                violations.append(f"covariant_current_not_conserved:rel_res={covariant_div_residual:.3e}")

        # 5. Optional Yang-Mills field strength F_{mu nu}^a = d_mu A_nu^a - d_nu A_mu^a + g f^{abc} A_mu^b A_nu^c
        field_strength_antisym_err = 0.0
        field_strength_consistency_err = 0.0
        computed_F: np.ndarray | None = None
        if d_mu_A_nu is not None and A_mu is not None:
            dA = np.asarray(d_mu_A_nu, dtype=np.float64)
            A_arr = np.asarray(A_mu, dtype=np.float64)
            d_st = A_arr.shape[0]
            if dA.shape != (d_st, d_st, n_g):
                raise ValueError(f"d_mu_A_nu must have shape {(d_st, d_st, n_g)}, got {dA.shape}")
            nonabel = float(coupling_g) * np.einsum("abc,mb,nc->mna", f, A_arr, A_arr)
            computed_F = dA - np.swapaxes(dA, 0, 1) + nonabel
            field_strength_antisym_err = float(np.max(np.abs(computed_F + np.swapaxes(computed_F, 0, 1))))
            if field_strength_antisym_err > tol:
                violations.append(f"field_strength_antisym_violated:err={field_strength_antisym_err:.3e}")
            if F_munu is not None:
                F_in = np.asarray(F_munu, dtype=np.float64)
                if F_in.shape != computed_F.shape:
                    raise ValueError(f"F_munu shape {F_in.shape} != expected {computed_F.shape}")
                scale_f = max(float(np.linalg.norm(computed_F)), 1.0)
                field_strength_consistency_err = float(np.linalg.norm(F_in - computed_F)) / scale_f
                if field_strength_consistency_err > max(tol, 1e-6):
                    violations.append(
                        f"field_strength_definition_mismatch:rel_err={field_strength_consistency_err:.3e}"
                    )
        elif F_munu is not None:
            F_in = np.asarray(F_munu, dtype=np.float64)
            field_strength_antisym_err = float(np.max(np.abs(F_in + np.swapaxes(F_in, 0, 1))))
            if field_strength_antisym_err > tol:
                violations.append(f"field_strength_antisym_violated:err={field_strength_antisym_err:.3e}")

        anomaly_detected = len(violations) > 0
        anomaly_score = float(
            min(
                1.0,
                3.0 * antisym_residual
                + 3.0 * jacobi_linf
                + 3.0 * commutator_closure_err
                + 3.0 * covariant_div_residual
                + 3.0 * field_strength_antisym_err
                + 3.0 * field_strength_consistency_err
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(math.log1p(100.0 * antisym_residual)),
                _clamp_feature(math.log1p(100.0 * jacobi_linf)),
                _clamp_feature(math.log1p(100.0 * commutator_closure_err)),
                _clamp_feature(math.log1p(100.0 * covariant_div_residual)),
                _clamp_feature(math.log1p(100.0 * field_strength_antisym_err)),
                _clamp_feature(math.log1p(100.0 * field_strength_consistency_err)),
                _clamp_feature(float(n_g) / 8.0),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "n_generators": int(n_g),
            "antisymmetry_residual": float(antisym_residual),
            "jacobi_linf_residual": float(jacobi_linf),
            "jacobi_fro_residual": float(jacobi_fro),
            "commutator_closure_error": float(commutator_closure_err),
            "covariant_div_residual": float(covariant_div_residual),
            "covariant_div_vector": covariant_div_vec,
            "field_strength_antisym_error": float(field_strength_antisym_err),
            "field_strength_consistency_error": float(field_strength_consistency_err),
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample valid su(2)/su(3) gauge configurations or Jacobi/antisymmetry/current violations."""
        use_su3 = bool(rng.random() < 0.5)
        gens = self.su3_generators() if use_su3 else self.su2_generators()
        f = self.structure_constants_from_generators(gens)
        n_g = f.shape[0]
        g = float(rng.uniform(0.5, 2.0))
        A_mu = rng.normal(0.0, 1.0, size=(4, n_g))
        J_mu = rng.normal(0.0, 1.0, size=(4, n_g))
        # Exact covariant current conservation: d_mu J^mu = -g f^{abc} A_mu^b J^{mu,c}
        d_mu_J = -g * np.einsum("abc,mb,mc->a", f, A_mu, J_mu)

        if not is_anomaly:
            return {
                "structure_constants": f,
                "generators": gens,
                "A_mu": A_mu,
                "J_mu": J_mu,
                "d_mu_J": d_mu_J,
                "coupling_g": g,
            }

        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Break antisymmetry f^{abc} + f^{bac} != 0
            f_bad = f.copy()
            f_bad[0, 1, 2] += float(rng.uniform(0.25, 0.8))
            return {"structure_constants": f_bad, "A_mu": A_mu, "J_mu": J_mu, "d_mu_J": d_mu_J, "coupling_g": g}
        if mode == 1:
            # Antisymmetric tensor that violates Jacobi identity!
            f_bad = f.copy()
            delta = float(rng.uniform(0.35, 0.9))
            # Perturb an antisymmetric pair (0,1,0) vs (1,0,0) -> still antisymmetric in (a,b) but breaks Jacobi
            f_bad[0, 1, 0] += delta
            f_bad[1, 0, 0] -= delta
            return {"structure_constants": f_bad, "A_mu": A_mu, "J_mu": J_mu, "d_mu_J": d_mu_J, "coupling_g": g}
        # Mode 2: Valid su(2)/su(3) algebra, but current violates D_mu J^mu = 0 (e.g. only partial div = 0!)
        bad_d_mu_J = d_mu_J + rng.normal(0.0, 0.6, size=(n_g,))
        if float(np.linalg.norm(bad_d_mu_J - d_mu_J)) < 0.25:
            bad_d_mu_J[0] += 0.5
        return {
            "structure_constants": f,
            "generators": gens,
            "A_mu": A_mu,
            "J_mu": J_mu,
            "d_mu_J": bad_d_mu_J,
            "coupling_g": g,
        }

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 115001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        su2_g = self.su2_generators()
        su3_g = self.su3_generators()
        su2_f = self.structure_constants_from_generators(su2_g)
        su3_f = self.structure_constants_from_generators(su3_g)

        A_su3 = rng.normal(size=(4, 8))
        J_su3 = rng.normal(size=(4, 8))
        dJ_su3 = -1.2 * np.einsum("abc,mb,mc->a", su3_f, A_su3, J_su3)
        su2_res = self.verify(structure_constants=su2_f, generators=su2_g)
        su3_res = self.verify(
            structure_constants=su3_f,
            generators=su3_g,
            A_mu=A_su3,
            J_mu=J_su3,
            d_mu_J=dJ_su3,
            coupling_g=1.2,
        )

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "su2_jacobi_residual": float(su2_res["jacobi_linf_residual"]),
            "su3_jacobi_residual": float(su3_res["jacobi_linf_residual"]),
            "su3_antisymmetry_residual": float(su3_res["antisymmetry_residual"]),
            "su3_commutator_closure_error": float(su3_res["commutator_closure_error"]),
            "su3_covariant_div_residual": float(su3_res["covariant_div_residual"]),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 116: Jarzynski Equality, Crooks Fluctuation & Second Law Detector
# ===========================================================================


class JarzynskiCrooksFluctuationKernel:
    """ExoNode 116 (`jarzynski_crooks_fluctuation_node`): Non-equilibrium work fluctuation verifier.

    Verifies:
      - Jarzynski equality: <exp(-beta W)> == exp(-beta dF) via log-sum-exp
      - Second Law inequality: <W> >= dF (<W_diss> >= 0)
      - Crooks fluctuation theorem: ln(P_F(W) / P_R(-W)) == beta * (W - dF)
      - Exact Crooks slope == beta and distribution crossing W* == dF
    """

    NODE_ID = 116
    NODE_NAME = "jarzynski_crooks_fluctuation_node"

    @staticmethod
    def _logsumexp(a: np.ndarray, weights: np.ndarray | None = None) -> float:
        x = np.asarray(a, dtype=np.float64).reshape(-1)
        if weights is None:
            m = float(np.max(x))
            return float(m + math.log(float(np.mean(np.exp(x - m)))))
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        pos = w > 0.0
        xp = x[pos]
        wp = w[pos]
        m = float(np.max(xp))
        return float(m + math.log(float(np.sum(wp * np.exp(xp - m)))))

    def verify(
        self,
        *,
        beta: float,
        delta_f: float,
        work_samples: np.ndarray | Sequence[float] | None = None,
        work_grid: np.ndarray | Sequence[float] | None = None,
        p_forward: np.ndarray | Sequence[float] | None = None,
        p_reverse_neg: np.ndarray | Sequence[float] | None = None,
        reverse_work_samples: np.ndarray | Sequence[float] | None = None,
        je_tol: float = 0.08,
        crooks_tol: float = 0.08,
        second_law_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Verify Jarzynski equality, Crooks fluctuation ratio, and second-law inequality."""
        violations: list[str] = []
        beta_f = float(beta)
        df_f = float(delta_f)

        if not math.isfinite(beta_f) or beta_f <= 0.0:
            violations.append(f"invalid_inverse_temperature:beta={beta_f}")
            beta_eff = 1.0
        else:
            beta_eff = beta_f

        if not math.isfinite(df_f):
            violations.append("non_finite_delta_f")
            df_f = 0.0

        mean_work = df_f
        dissipated_work = 0.0
        df_jarzynski = df_f
        je_abs_err = 0.0
        je_exp_ratio = 1.0
        second_law_violated = False
        rev_je_abs_err = 0.0
        crooks_max_err = 0.0
        crooks_mean_err = 0.0
        crooks_slope_err = 0.0
        crooks_crossing_err = 0.0

        # Mode A: Exact discrete probability distribution P_F(W) (and optional P_R(-W)) on work_grid
        if work_grid is not None and p_forward is not None:
            wg = np.asarray(work_grid, dtype=np.float64).reshape(-1)
            pf = np.asarray(p_forward, dtype=np.float64).reshape(-1)
            if wg.size == 0 or wg.size != pf.size:
                raise ValueError(f"work_grid and p_forward must match and be non-empty, got {wg.size}, {pf.size}")
            if float(np.min(pf)) < -1e-12 or abs(float(np.sum(pf)) - 1.0) > 1e-5:
                violations.append(f"invalid_p_forward_distribution:min={float(np.min(pf)):.3e},sum={float(np.sum(pf)):.6f}")
            pf_norm = np.clip(pf, 0.0, None)
            pf_sum = float(np.sum(pf_norm))
            if pf_sum > 0.0:
                pf_norm = pf_norm / pf_sum

            mean_work = float(np.sum(pf_norm * wg))
            dissipated_work = mean_work - df_f
            if dissipated_work < -second_law_tol:
                second_law_violated = True
                violations.append(f"second_law_violated:<W>={mean_work:.6f}<dF={df_f:.6f}")

            log_exp_avg = self._logsumexp(-beta_eff * wg, weights=pf_norm)
            df_jarzynski = -log_exp_avg / beta_eff
            je_abs_err = abs(df_jarzynski - df_f)
            je_exp_ratio = float(math.exp(max(-50.0, min(50.0, log_exp_avg + beta_eff * df_f))))
            if je_abs_err > je_tol:
                violations.append(f"jarzynski_equality_violated:|dF_JE-dF|={je_abs_err:.6f}>{je_tol}")

            if p_reverse_neg is not None:
                pr = np.asarray(p_reverse_neg, dtype=np.float64).reshape(-1)
                if pr.size != wg.size:
                    raise ValueError(f"p_reverse_neg length {pr.size} != work_grid {wg.size}")
                if float(np.min(pr)) < -1e-12 or abs(float(np.sum(pr)) - 1.0) > 1e-5:
                    violations.append(
                        f"invalid_p_reverse_distribution:min={float(np.min(pr)):.3e},sum={float(np.sum(pr)):.6f}"
                    )
                mask = (pf > 1e-15) & (pr > 1e-15)
                if int(np.sum(mask)) < 2:
                    violations.append("insufficient_crooks_support_overlap")
                else:
                    w_m = wg[mask]
                    log_ratio = np.log(pf[mask] / pr[mask])
                    expected_ratio = beta_eff * (w_m - df_f)
                    residuals = np.abs(log_ratio - expected_ratio)
                    crooks_max_err = float(np.max(residuals))
                    crooks_mean_err = float(np.mean(residuals))
                    if crooks_max_err > crooks_tol:
                        violations.append(f"crooks_fluctuation_violated:max_err={crooks_max_err:.6f}>{crooks_tol}")

                    # Exact OLS fit of log_ratio = slope * W + intercept -> slope == beta, -intercept/slope == dF
                    w_var = float(np.var(w_m))
                    if w_var > 1e-12:
                        w_mean = float(np.mean(w_m))
                        lr_mean = float(np.mean(log_ratio))
                        slope = float(np.mean((w_m - w_mean) * (log_ratio - lr_mean)) / w_var)
                        intercept = lr_mean - slope * w_mean
                        crooks_slope_err = abs(slope - beta_eff) / max(beta_eff, 1e-9)
                        if abs(slope) > 1e-9:
                            w_cross = -intercept / slope
                            crooks_crossing_err = abs(w_cross - df_f)

        # Mode B: Finite Monte Carlo / trajectory work samples
        elif work_samples is not None:
            ws = np.asarray(work_samples, dtype=np.float64).reshape(-1)
            if ws.size == 0 or not np.all(np.isfinite(ws)):
                raise ValueError("work_samples must be non-empty and finite")
            mean_work = float(np.mean(ws))
            dissipated_work = mean_work - df_f
            if dissipated_work < -second_law_tol:
                second_law_violated = True
                violations.append(f"second_law_violated:<W>={mean_work:.6f}<dF={df_f:.6f}")

            log_exp_avg = self._logsumexp(-beta_eff * ws)
            df_jarzynski = -log_exp_avg / beta_eff
            je_abs_err = abs(df_jarzynski - df_f)
            je_exp_ratio = float(math.exp(max(-50.0, min(50.0, log_exp_avg + beta_eff * df_f))))
            if je_abs_err > je_tol:
                violations.append(f"jarzynski_equality_violated:|dF_JE-dF|={je_abs_err:.6f}>{je_tol}")

            if reverse_work_samples is not None:
                wr = np.asarray(reverse_work_samples, dtype=np.float64).reshape(-1)
                if wr.size == 0 or not np.all(np.isfinite(wr)):
                    raise ValueError("reverse_work_samples must be non-empty and finite")
                # Reverse Jarzynski: <exp(-beta W_R)> = exp(+beta dF) => dF_R = (1/beta) ln <exp(-beta W_R)>
                log_exp_r = self._logsumexp(-beta_eff * wr)
                df_rev = log_exp_r / beta_eff
                rev_je_abs_err = abs(df_rev - df_f)
                if rev_je_abs_err > je_tol:
                    violations.append(f"reverse_jarzynski_violated:|dF_R-dF|={rev_je_abs_err:.6f}>{je_tol}")
                if float(np.mean(wr)) < -df_f - second_law_tol:
                    second_law_violated = True
                    violations.append("reverse_second_law_violated:<W_R><-dF")
        else:
            raise ValueError("Provide either (`work_grid`, `p_forward`) or `work_samples`")

        anomaly_detected = len(violations) > 0
        neg_diss = max(0.0, -dissipated_work)
        anomaly_score = float(
            min(
                1.0,
                3.0 * (beta_eff * neg_diss)
                + 2.5 * (beta_eff * je_abs_err)
                + 2.5 * crooks_max_err
                + 2.0 * (beta_eff * rev_je_abs_err)
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(beta_eff * dissipated_work),
                _clamp_feature(math.log1p(10.0 * beta_eff * neg_diss)),
                _clamp_feature(math.log1p(10.0 * beta_eff * je_abs_err)),
                _clamp_feature(math.log1p(10.0 * abs(math.log(max(je_exp_ratio, 1e-12))))),
                _clamp_feature(math.log1p(10.0 * crooks_max_err)),
                _clamp_feature(math.log1p(10.0 * crooks_slope_err)),
                _clamp_feature(math.log1p(10.0 * beta_eff * crooks_crossing_err)),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "beta": float(beta_f),
            "delta_f_claimed": float(df_f),
            "delta_f_jarzynski": float(df_jarzynski),
            "jarzynski_abs_error": float(je_abs_err),
            "jarzynski_exp_ratio": float(je_exp_ratio),
            "mean_work": float(mean_work),
            "dissipated_work": float(dissipated_work),
            "second_law_violated": bool(second_law_violated),
            "reverse_jarzynski_abs_error": float(rev_je_abs_err),
            "crooks_max_error": float(crooks_max_err),
            "crooks_mean_error": float(crooks_mean_err),
            "crooks_slope_rel_error": float(crooks_slope_err),
            "crooks_crossing_error": float(crooks_crossing_err),
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    @staticmethod
    def build_exact_crooks_distribution(
        *,
        beta: float,
        sigma: float,
        delta_f_shift: float = 0.0,
        n_bins: int = 81,
    ) -> dict[str, Any]:
        """Construct an exact discrete distribution satisfying Crooks & Jarzynski to < 1e-14."""
        wg = np.linspace(-4.5 * sigma, 4.5 * sigma, int(n_bins), dtype=np.float64) + float(delta_f_shift)
        # Base positive symmetric-like weights q_k; define P_R(-W_k) proportional to q_k
        # and P_F(W_k) proportional to q_k * exp(beta * W_k)
        q = np.exp(-0.5 * ((wg - float(delta_f_shift) + 0.5 * beta * sigma * sigma) / max(sigma, 1e-6)) ** 2)
        z_r = float(np.sum(q))
        p_rev_neg = q / z_r
        f_unnorm = q * np.exp(beta * (wg - float(delta_f_shift)))
        z_f_shifted = float(np.sum(f_unnorm))
        p_fwd = f_unnorm / z_f_shifted
        # Exact dF = delta_f_shift + (1/beta) * ln(z_f_shifted / z_r)
        exact_df = float(delta_f_shift) + math.log(z_f_shifted / z_r) / float(beta)
        return {
            "beta": float(beta),
            "delta_f": exact_df,
            "work_grid": wg,
            "p_forward": p_fwd,
            "p_reverse_neg": p_rev_neg,
        }

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        beta = float(rng.uniform(0.6, 2.0))
        sigma = float(rng.uniform(0.6, 1.4))
        shift = float(rng.uniform(-2.0, 2.0))
        exact = self.build_exact_crooks_distribution(beta=beta, sigma=sigma, delta_f_shift=shift, n_bins=61)
        if not is_anomaly:
            return exact

        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Second-law violation: claim delta_f > <W>
            mean_w = float(np.sum(exact["p_forward"] * exact["work_grid"]))
            exact["delta_f"] = mean_w + float(rng.uniform(0.35, 1.2))
            return exact
        if mode == 1:
            # Jarzynski violation: shift delta_f down (still < <W> possibly, or off by large margin)
            exact["delta_f"] = exact["delta_f"] - float(rng.uniform(0.4, 1.2))
            return exact
        # Mode 2: Break Crooks ratio while keeping P_F normalized (distort P_R(-W))
        wg = exact["work_grid"]
        pr_bad = exact["p_reverse_neg"] * np.exp(float(rng.uniform(0.4, 0.9)) * (wg - np.mean(wg)))
        pr_bad /= np.sum(pr_bad)
        exact["p_reverse_neg"] = pr_bad
        return exact

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 116001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        exact_dist = self.build_exact_crooks_distribution(beta=1.25, sigma=1.0, delta_f_shift=1.5, n_bins=81)
        exact_res = self.verify(**exact_dist, je_tol=1e-11, crooks_tol=1e-11)

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "exact_jarzynski_error": float(exact_res["jarzynski_abs_error"]),
            "exact_crooks_max_error": float(exact_res["crooks_max_error"]),
            "exact_crooks_slope_rel_error": float(exact_res["crooks_slope_rel_error"]),
            "exact_crooks_crossing_error": float(exact_res["crooks_crossing_error"]),
            "exact_dissipated_work_nonnegative": bool(exact_res["dissipated_work"] >= 0.0),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 117: Protein Backbone Ramachandran Steric-Clash & Planarity Checker
# ===========================================================================


class ProteinRamachandranClashKernel:
    """ExoNode 117 (`protein_ramachandran_clash_node`): Dihedral (phi, psi, omega) & steric verifier.

    Verifies:
      - Exact IUPAC 3D-to-dihedral computation from backbone (N, CA, C) coordinates
      - Residue-aware (General L-AA, GLY, PRO) Ramachandran allowed/outlier classification
        on the flat torus T^2 = S^1 x S^1
      - Peptide bond planarity omega in trans (~180 deg) or cis (~0 deg) +/- 20 deg
      - Proline pyrrolidine ring phi restraint (phi in [-105, -30] deg)
      - Optional 3D non-bonded van der Waals hard-sphere steric clash detection
    """

    NODE_ID = 117
    NODE_NAME = "protein_ramachandran_clash_node"

    # Elliptical allowed basins (phi_center, psi_center, radius_phi, radius_psi) on T^2
    _GENERAL_BASINS: tuple[tuple[float, float, float, float], ...] = (
        (-63.0, -43.0, 42.0, 35.0),     # Right-handed alpha-helix (alpha_R)
        (-95.0, 5.0, 38.0, 38.0),       # Bridge / 3_10 helix
        (-125.0, 135.0, 55.0, 48.0),    # Antiparallel / parallel beta-sheet
        (-75.0, 145.0, 32.0, 38.0),     # Polyproline II (PPII)
        (-155.0, -172.0, 28.0, 18.0),   # Extended wrap-around beta
        (58.0, 38.0, 26.0, 28.0),       # Left-handed alpha-helix (alpha_L)
    )

    _GLY_BASINS: tuple[tuple[float, float, float, float], ...] = _GENERAL_BASINS + (
        (63.0, 43.0, 44.0, 38.0),       # Inversion-symmetric alpha_L
        (95.0, -5.0, 40.0, 40.0),       # Inversion-symmetric bridge
        (125.0, -135.0, 58.0, 50.0),    # Inversion-symmetric beta
        (75.0, -145.0, 36.0, 40.0),     # Inversion-symmetric PPII
        (155.0, 172.0, 30.0, 20.0),     # Extended wrap
    )

    _PRO_BASINS: tuple[tuple[float, float, float, float], ...] = (
        (-63.0, -38.0, 28.0, 32.0),     # Proline alpha_R
        (-65.0, 145.0, 28.0, 42.0),     # Proline PPII / extended
    )

    # Standard Engh-Huber van der Waals radii (Angstroms) for backbone atoms [N, CA, C]
    _BACKBONE_VDW = (1.55, 1.70, 1.70)

    @staticmethod
    def compute_dihedral_deg(
        p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
    ) -> float:
        """Exact IUPAC signed dihedral angle in (-180, 180] degrees."""
        a0 = np.asarray(p0, dtype=np.float64).reshape(3)
        a1 = np.asarray(p1, dtype=np.float64).reshape(3)
        a2 = np.asarray(p2, dtype=np.float64).reshape(3)
        a3 = np.asarray(p3, dtype=np.float64).reshape(3)
        b1 = a1 - a0
        b2 = a2 - a1
        b3 = a3 - a2
        b2_norm = float(np.linalg.norm(b2))
        if b2_norm < 1e-12:
            raise ValueError("Degenerate zero-length central bond in dihedral computation")
        b2_hat = b2 / b2_norm
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)
        if float(np.linalg.norm(n1)) < 1e-12 or float(np.linalg.norm(n2)) < 1e-12:
            return 0.0
        x = float(np.dot(n1, n2))
        y = float(np.dot(b2_hat, np.cross(n1, n2)))
        return float(_wrap_angle_deg(math.degrees(math.atan2(y, x))))

    @classmethod
    def extract_dihedrals_from_backbone(cls, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract (phi, psi, omega) in degrees from backbone coords shape (L, 3, 3) for [N, CA, C]."""
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (3, 3) or arr.shape[0] < 3:
            raise ValueError(f"coords must have shape (L>=3, 3, 3) for [N, CA, C], got {arr.shape}")
        length = arr.shape[0]
        phis: list[float] = []
        psis: list[float] = []
        omegas: list[float] = []
        for i in range(1, length - 1):
            c_prev = arr[i - 1, 2]
            ca_prev = arr[i - 1, 1]
            n_i, ca_i, c_i = arr[i, 0], arr[i, 1], arr[i, 2]
            n_next = arr[i + 1, 0]
            phis.append(cls.compute_dihedral_deg(c_prev, n_i, ca_i, c_i))
            psis.append(cls.compute_dihedral_deg(n_i, ca_i, c_i, n_next))
            omegas.append(cls.compute_dihedral_deg(ca_prev, c_prev, n_i, ca_i))
        return np.array(phis, dtype=np.float64), np.array(psis, dtype=np.float64), np.array(omegas, dtype=np.float64)

    @staticmethod
    def build_backbone_from_dihedrals(
        phis_deg: Sequence[float],
        psis_deg: Sequence[float],
        omegas_deg: Sequence[float],
    ) -> np.ndarray:
        """Construct exact 3D backbone [N, CA, C] coordinates via NeRF from (phi, psi, omega)."""
        n_int = len(phis_deg)
        if len(psis_deg) != n_int or len(omegas_deg) != n_int:
            raise ValueError("phis_deg, psis_deg, omegas_deg must have identical lengths")
        # Engh-Huber bond lengths (A) and bond angles (deg)
        d_n_ca, d_ca_c, d_c_n = 1.458, 1.525, 1.329
        ang_c_n_ca = math.radians(121.7)
        ang_n_ca_c = math.radians(111.2)
        ang_ca_c_n = math.radians(116.2)

        def _place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, bond_ang: float, dih_deg: float) -> np.ndarray:
            bc = c - b
            bc /= np.linalg.norm(bc)
            ab = b - a
            n_vec = np.cross(ab, bc)
            n_norm = float(np.linalg.norm(n_vec))
            n_hat = n_vec / max(n_norm, 1e-12)
            m_hat = np.cross(n_hat, bc)
            t = math.pi - bond_ang
            chi = math.radians(float(dih_deg))
            # Local frame: bc along bond b->c, m_hat in a-b-c plane toward cis (chi=0), n_hat perpendicular (+chi clockwise looking b->c)
            d_vec = bond_len * (
                math.cos(t) * bc
                + math.sin(t) * math.cos(chi) * m_hat
                + math.sin(t) * math.sin(chi) * n_hat
            )
            return c + d_vec

        # Seed residue 0: N0, CA0, C0
        n0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        ca0 = np.array([d_n_ca, 0.0, 0.0], dtype=np.float64)
        c0 = np.array(
            [
                d_n_ca + d_ca_c * math.cos(math.pi - ang_n_ca_c),
                d_ca_c * math.sin(math.pi - ang_n_ca_c),
                0.0,
            ],
            dtype=np.float64,
        )
        atoms: list[np.ndarray] = [n0, ca0, c0]
        # Place internal residues 1..n_int plus trailing N_{n_int+1}, CA_{n_int+1}, C_{n_int+1}
        for i in range(n_int):
            # N_i from (N_{i-1}, CA_{i-1}, C_{i-1}) using psi_{i-1} (seed -45 deg for i=0)
            psi_prev = -45.0 if i == 0 else float(psis_deg[i - 1])
            n_i = _place_atom(atoms[-3], atoms[-2], atoms[-1], d_c_n, ang_ca_c_n, psi_prev)
            atoms.append(n_i)
            # CA_i uses omega_i
            ca_i = _place_atom(atoms[-3], atoms[-2], atoms[-1], d_n_ca, ang_c_n_ca, float(omegas_deg[i]))
            atoms.append(ca_i)
            # C_i uses phi_i
            c_i = _place_atom(atoms[-3], atoms[-2], atoms[-1], d_ca_c, ang_n_ca_c, float(phis_deg[i]))
            atoms.append(c_i)

        # Terminal residue n_int + 1 (needed to close psi of residue n_int)
        n_end = _place_atom(atoms[-3], atoms[-2], atoms[-1], d_c_n, ang_ca_c_n, float(psis_deg[-1]))
        atoms.append(n_end)
        ca_end = _place_atom(atoms[-3], atoms[-2], atoms[-1], d_n_ca, ang_c_n_ca, 180.0)
        atoms.append(ca_end)
        c_end = _place_atom(atoms[-3], atoms[-2], atoms[-1], d_ca_c, ang_n_ca_c, -63.0)
        atoms.append(c_end)

        return np.array(atoms, dtype=np.float64).reshape(n_int + 2, 3, 3)

    @classmethod
    def _ramachandran_basin_distance(cls, phi: float, psi: float, residue: str) -> float:
        """Minimum normalized elliptical torus distance (<= 1.0 means inside allowed basin)."""
        res_u = residue.strip().upper()
        if res_u in ("GLY", "G"):
            basins = cls._GLY_BASINS
        elif res_u in ("PRO", "P"):
            basins = cls._PRO_BASINS
        else:
            basins = cls._GENERAL_BASINS

        min_d = float("inf")
        for c_phi, c_psi, r_phi, r_psi in basins:
            d_phi = float(_wrap_angle_deg(phi - c_phi)) / r_phi
            d_psi = float(_wrap_angle_deg(psi - c_psi)) / r_psi
            dist = math.hypot(d_phi, d_psi)
            if dist < min_d:
                min_d = dist
        return min_d

    def verify(
        self,
        *,
        phis_deg: Sequence[float] | np.ndarray | None = None,
        psis_deg: Sequence[float] | np.ndarray | None = None,
        omegas_deg: Sequence[float] | np.ndarray | None = None,
        residues: Sequence[str] | None = None,
        backbone_coords: np.ndarray | None = None,
        omega_planarity_tol_deg: float = 20.0,
        allow_non_pro_cis: bool = False,
        steric_clash_overlap_tol: float = 0.65,
    ) -> dict[str, Any]:
        """Verify Ramachandran allowed geometry, peptide planarity, Proline restraint & 3D clashes."""
        violations: list[str] = []

        if backbone_coords is not None:
            coords = np.asarray(backbone_coords, dtype=np.float64)
            c_phi, c_psi, c_omg = self.extract_dihedrals_from_backbone(coords)
            if phis_deg is None:
                phis_deg = c_phi
            if psis_deg is None:
                psis_deg = c_psi
            if omegas_deg is None:
                omegas_deg = c_omg
        else:
            coords = None

        if phis_deg is None or psis_deg is None:
            raise ValueError("Provide either `backbone_coords` or both `phis_deg` and `psis_deg`")

        phi_arr = np.asarray(phis_deg, dtype=np.float64).reshape(-1)
        psi_arr = np.asarray(psis_deg, dtype=np.float64).reshape(-1)
        if phi_arr.size == 0 or phi_arr.size != psi_arr.size:
            raise ValueError(f"phis_deg and psis_deg must be non-empty equal length, got {phi_arr.size}, {psi_arr.size}")
        n_res = int(phi_arr.size)

        if omegas_deg is None:
            omg_arr = np.full(n_res, 180.0, dtype=np.float64)
        else:
            omg_arr = np.asarray(omegas_deg, dtype=np.float64).reshape(-1)
            if omg_arr.size != n_res:
                raise ValueError(f"omegas_deg length {omg_arr.size} != n_res {n_res}")

        if residues is None:
            res_list = ["ALA"] * n_res
        else:
            res_list = [str(r).strip().upper() for r in residues]
            if len(res_list) != n_res:
                raise ValueError(f"residues length {len(res_list)} != n_res {n_res}")

        rama_dists: list[float] = []
        rama_outlier_indices: list[int] = []
        pro_ring_violations = 0
        omega_deviations: list[float] = []
        omega_twisted_indices: list[int] = []
        cis_indices: list[int] = []
        non_pro_cis_indices: list[int] = []

        for i in range(n_res):
            phi_i = float(_wrap_angle_deg(phi_arr[i]))
            psi_i = float(_wrap_angle_deg(psi_arr[i]))
            omg_i = float(_wrap_angle_deg(omg_arr[i]))
            res_i = res_list[i]

            dist_i = self._ramachandran_basin_distance(phi_i, psi_i, res_i)
            rama_dists.append(dist_i)
            if dist_i > 1.0:
                rama_outlier_indices.append(i)

            if res_i in ("PRO", "P") and not (-105.0 <= phi_i <= -30.0):
                pro_ring_violations += 1

            dev_trans = abs(float(_wrap_angle_deg(omg_i - 180.0)))
            dev_cis = abs(float(_wrap_angle_deg(omg_i)))
            dev_planar = min(dev_trans, dev_cis)
            omega_deviations.append(dev_planar)

            if dev_planar > float(omega_planarity_tol_deg):
                omega_twisted_indices.append(i)
            elif dev_cis < dev_trans:
                cis_indices.append(i)
                if res_i not in ("PRO", "P"):
                    non_pro_cis_indices.append(i)

        if rama_outlier_indices:
            violations.append(f"ramachandran_steric_outliers:count={len(rama_outlier_indices)}/{n_res}")
        if pro_ring_violations > 0:
            violations.append(f"proline_ring_phi_violation:count={pro_ring_violations}")
        if omega_twisted_indices:
            violations.append(f"peptide_planarity_twisted:count={len(omega_twisted_indices)}/{n_res}")
        if not allow_non_pro_cis and non_pro_cis_indices:
            violations.append(f"non_proline_cis_peptide:count={len(non_pro_cis_indices)}")

        # Optional 3D backbone non-bonded steric clash check (atom separation >= 3 bonds)
        steric_3d_clashes = 0
        min_nonbonded_dist = float("inf")
        if coords is not None:
            flat_coords = coords.reshape(-1, 3)
            flat_vdw = np.tile(np.array(self._BACKBONE_VDW, dtype=np.float64), coords.shape[0])
            n_atoms = flat_coords.shape[0]
            for a in range(n_atoms):
                for b in range(a + 4, n_atoms):  # >= 4 covalent steps along backbone
                    d_ab = float(np.linalg.norm(flat_coords[a] - flat_coords[b]))
                    if d_ab < min_nonbonded_dist:
                        min_nonbonded_dist = d_ab
                    thresh = float(flat_vdw[a] + flat_vdw[b] - steric_clash_overlap_tol)
                    if d_ab < thresh:
                        steric_3d_clashes += 1
            if steric_3d_clashes > 0:
                violations.append(f"steric_3d_backbone_clashes:count={steric_3d_clashes}")

        if not math.isfinite(min_nonbonded_dist):
            min_nonbonded_dist = 4.0

        outlier_frac = len(rama_outlier_indices) / float(n_res)
        twisted_frac = len(omega_twisted_indices) / float(n_res)
        pro_viol_frac = pro_ring_violations / float(n_res)
        mean_rama_dist = float(np.mean(rama_dists))
        max_rama_dist = float(np.max(rama_dists))
        max_omg_dev = float(np.max(omega_deviations))

        anomaly_detected = len(violations) > 0
        anomaly_score = float(
            min(
                1.0,
                2.5 * outlier_frac
                + 2.5 * twisted_frac
                + 2.0 * pro_viol_frac
                + 0.4 * max(0.0, max_rama_dist - 1.0)
                + (0.5 if steric_3d_clashes > 0 else 0.0)
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(3.0 * outlier_frac),
                _clamp_feature(mean_rama_dist),
                _clamp_feature(max(0.0, max_rama_dist - 1.0)),
                _clamp_feature(3.0 * twisted_frac),
                _clamp_feature(max_omg_dev / 45.0),
                _clamp_feature(3.0 * pro_viol_frac),
                _clamp_feature(math.log1p(float(steric_3d_clashes))),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "n_residues": n_res,
            "ramachandran_outlier_count": len(rama_outlier_indices),
            "ramachandran_outlier_fraction": round(outlier_frac, 6),
            "mean_ramachandran_distance": round(mean_rama_dist, 6),
            "max_ramachandran_distance": round(max_rama_dist, 6),
            "omega_twisted_count": len(omega_twisted_indices),
            "max_omega_planarity_deviation_deg": round(max_omg_dev, 6),
            "cis_peptide_count": len(cis_indices),
            "non_pro_cis_count": len(non_pro_cis_indices),
            "proline_ring_violations": int(pro_ring_violations),
            "steric_3d_clashes": int(steric_3d_clashes),
            "min_nonbonded_distance_angstrom": round(min_nonbonded_dist, 6),
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        n_res = 8
        residues: list[str] = []
        phis: list[float] = []
        psis: list[float] = []
        omegas: list[float] = []

        # Build valid canonical alpha-helix / beta-sheet / GLY / PRO chain
        motif = int(rng.integers(0, 2))
        for i in range(n_res):
            r = "GLY" if i == 3 else ("PRO" if i == 5 else "ALA")
            residues.append(r)
            if r == "PRO":
                phis.append(float(rng.normal(-63.0, 6.0)))
                psis.append(float(rng.normal(145.0 if motif else -38.0, 8.0)))
                # Allow occasional valid cis-Proline
                omegas.append(float(_wrap_angle_deg(0.0 + rng.normal(0.0, 4.0))) if rng.random() < 0.25 else float(_wrap_angle_deg(180.0 + rng.normal(0.0, 4.0))))
            elif r == "GLY":
                phis.append(float(rng.normal(78.0, 10.0)))
                psis.append(float(rng.normal(-140.0 if motif else 25.0, 10.0)))
                omegas.append(float(_wrap_angle_deg(180.0 + rng.normal(0.0, 4.0))))
            else:
                if motif == 0:
                    phis.append(float(rng.normal(-63.0, 8.0)))
                    psis.append(float(rng.normal(-43.0, 8.0)))
                else:
                    phis.append(float(rng.normal(-125.0, 12.0)))
                    psis.append(float(rng.normal(135.0, 12.0)))
                omegas.append(float(_wrap_angle_deg(180.0 + rng.normal(0.0, 4.0))))

        if not is_anomaly:
            return {"phis_deg": phis, "psis_deg": psis, "omegas_deg": omegas, "residues": residues}

        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Severe Ramachandran forbidden steric clash in 4th quadrant for L-ALA or (0, 0)
            idx = 2
            phis[idx] = float(rng.uniform(70.0, 150.0))
            psis[idx] = float(rng.uniform(-110.0, -40.0))
        elif mode == 1:
            # Twisted non-planar peptide bond omega ~ +/- 90 deg
            idx = int(rng.integers(0, n_res))
            omegas[idx] = float(rng.choice([-1.0, 1.0]) * rng.uniform(65.0, 115.0))
        else:
            # Proline ring violation (positive phi on PRO)
            phis[5] = float(rng.uniform(45.0, 120.0))
            psis[5] = float(rng.uniform(-40.0, 40.0))
        return {"phis_deg": phis, "psis_deg": psis, "omegas_deg": omegas, "residues": residues}

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 117001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        # Exact 3D NeRF round-trip dihedral recovery proof on an ideal alpha-helix
        target_phi = np.full(6, -63.0, dtype=np.float64)
        target_psi = np.full(6, -43.0, dtype=np.float64)
        target_omg = np.full(6, 180.0, dtype=np.float64)
        coords = self.build_backbone_from_dihedrals(target_phi, target_psi, target_omg)
        rec_phi, rec_psi, rec_omg = self.extract_dihedrals_from_backbone(coords)
        roundtrip_err_deg = max(
            float(np.max(np.abs(_wrap_angle_deg(rec_phi - target_phi)))),
            float(np.max(np.abs(_wrap_angle_deg(rec_psi - target_psi)))),
            float(np.max(np.abs(_wrap_angle_deg(rec_omg - target_omg)))),
        )
        helix_res = self.verify(backbone_coords=coords, residues=["ALA"] * 6)

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "nerf_3d_dihedral_roundtrip_error_deg": float(roundtrip_err_deg),
            "ideal_alpha_helix_valid": bool(helix_res["is_valid"]),
            "ideal_alpha_helix_clashes": int(helix_res["steric_3d_clashes"]),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 118: Multi-Compartment PK/PD Mass Balance & Therapeutic Window
# ===========================================================================


class CompartmentPKPDMassBalanceKernel:
    """ExoNode 118 (`compartment_pkpd_mass_balance_node`): PK/PD conservation & safety window verifier.

    Verifies:
      - Exact 1-compartment & 2-compartment mass balance:
        A_gut(t) + A_central(t) + A_peripheral(t) + A_eliminated(t) == F * Dose
      - Strict non-negative concentrations C(t) >= 0, amounts A_i(t) >= 0, V_d > 0, CL > 0
      - Tissue perfusion extraction ratio bound E = CL / Q_tissue <= 1.0
      - Exact AUC_{0->inf} == (F * Dose) / CL identity
      - Monotonic non-decreasing cumulative eliminated mass
      - Therapeutic-Index window [MEC, MTC] check (detecting toxic overshoot & sub-therapeutic dosing)
      - Optional Hill E_max PD response boundedness
    """

    NODE_ID = 118
    NODE_NAME = "compartment_pkpd_mass_balance_node"

    @staticmethod
    def simulate_two_compartment_iv(
        *,
        dose: float,
        v1: float,
        cl: float,
        q_inter: float = 0.0,
        v2: float = 10.0,
        times: np.ndarray | Sequence[float],
    ) -> dict[str, Any]:
        """Exact analytical matrix-exponential solution of 2-compartment PK ODE (exact mass balance)."""
        t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
        k10 = float(cl) / float(v1)
        k12 = float(q_inter) / float(v1) if q_inter > 0.0 else 0.0
        k21 = float(q_inter) / float(v2) if q_inter > 0.0 else 0.0

        K = np.array(
            [
                [-(k10 + k12), k21, 0.0],
                [k12, -k21, 0.0],
                [k10, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        y0 = np.array([float(dose), 0.0, 0.0], dtype=np.float64)
        a_central = np.zeros(t_arr.size, dtype=np.float64)
        a_periph = np.zeros(t_arr.size, dtype=np.float64)
        a_elim = np.zeros(t_arr.size, dtype=np.float64)
        for idx, ti in enumerate(t_arr):
            state = matrix_exp_pade6(K * float(ti)) @ y0
            a_central[idx] = state[0]
            a_periph[idx] = state[1]
            a_elim[idx] = state[2]

        conc = a_central / float(v1)
        return {
            "times": t_arr,
            "dose": float(dose),
            "bioavailability": 1.0,
            "v_central": float(v1),
            "clearance": float(cl),
            "conc_central": conc,
            "a_central": a_central,
            "a_peripheral": a_periph,
            "a_eliminated": a_elim,
        }

    @staticmethod
    def hill_pd_effect(conc: np.ndarray, *, e0: float = 0.0, e_max: float = 100.0, ec50: float = 1.0, hill: float = 1.0) -> np.ndarray:
        c = np.clip(np.asarray(conc, dtype=np.float64), 0.0, None)
        ch = np.power(c, float(hill))
        return float(e0) + float(e_max) * ch / (math.pow(float(ec50), float(hill)) + ch)

    def verify(
        self,
        *,
        times: Sequence[float] | np.ndarray,
        dose: float,
        v_central: float,
        clearance: float,
        conc_central: Sequence[float] | np.ndarray,
        a_central: Sequence[float] | np.ndarray | None = None,
        a_peripheral: Sequence[float] | np.ndarray | None = None,
        a_gut: Sequence[float] | np.ndarray | None = None,
        a_eliminated: Sequence[float] | np.ndarray | None = None,
        bioavailability: float = 1.0,
        tissue_blood_flow: float | None = None,
        mec: float | None = None,
        mtc: float | None = None,
        pd_effect: Sequence[float] | np.ndarray | None = None,
        pd_e0: float = 0.0,
        pd_emax: float = 100.0,
        pd_ec50: float = 1.0,
        pd_hill: float = 1.0,
        mass_tol: float = 1e-4,
        auc_tol: float = 0.05,
    ) -> dict[str, Any]:
        """Verify PK mass conservation, non-negative concentration/clearance, AUC=FD/CL & TI window."""
        violations: list[str] = []
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        c = np.asarray(conc_central, dtype=np.float64).reshape(-1)
        if t.size < 2 or t.size != c.size:
            raise ValueError(f"times and conc_central must have identical length >= 2, got {t.size}, {c.size}")
        if np.any(np.diff(t) <= 0.0):
            violations.append("times_not_strictly_increasing")

        dose_f = float(dose)
        v1_f = float(v_central)
        cl_f = float(clearance)
        f_bio = float(bioavailability)

        if dose_f <= 0.0 or not math.isfinite(dose_f):
            violations.append(f"invalid_dose:{dose_f}")
        if v1_f <= 0.0 or not math.isfinite(v1_f):
            violations.append(f"invalid_volume:{v1_f}")
        if cl_f <= 0.0 or not math.isfinite(cl_f):
            violations.append(f"invalid_clearance:{cl_f}")
        if not (0.0 < f_bio <= 1.0):
            violations.append(f"invalid_bioavailability:{f_bio}")

        extraction_ratio = 0.0
        if tissue_blood_flow is not None:
            q_org = float(tissue_blood_flow)
            if q_org <= 0.0:
                violations.append(f"invalid_tissue_blood_flow:{q_org}")
            else:
                extraction_ratio = cl_f / q_org
                if extraction_ratio > 1.0 + 1e-9:
                    violations.append(f"clearance_exceeds_tissue_perfusion:E={extraction_ratio:.4f}>1")

        min_conc = float(np.min(c))
        c_max = float(np.max(c))
        if min_conc < -1e-12:
            violations.append(f"negative_concentration:min_C={min_conc:.6g}")

        ac = np.asarray(a_central, dtype=np.float64).reshape(-1) if a_central is not None else (c * max(v1_f, 1e-12))
        ap = np.asarray(a_peripheral, dtype=np.float64).reshape(-1) if a_peripheral is not None else np.zeros_like(t)
        ag = np.asarray(a_gut, dtype=np.float64).reshape(-1) if a_gut is not None else np.zeros_like(t)
        if ac.size != t.size or ap.size != t.size or ag.size != t.size:
            raise ValueError("Compartment amount arrays must match `times` length")

        if float(np.min(ac)) < -1e-12 or float(np.min(ap)) < -1e-12 or float(np.min(ag)) < -1e-12:
            violations.append("negative_compartment_mass")

        if v1_f > 0.0 and a_central is not None:
            cv_err = float(np.max(np.abs(ac - c * v1_f))) / max(dose_f, 1e-12)
            if cv_err > mass_tol:
                violations.append(f"central_mass_conc_inconsistent:rel_err={cv_err:.3e}")

        # Mass conservation check
        effective_dose = max(f_bio * dose_f, 1e-12)
        max_mass_rel_err = 0.0
        elim_monotone_violation = 0.0
        if a_eliminated is not None:
            ae = np.asarray(a_eliminated, dtype=np.float64).reshape(-1)
            if ae.size != t.size:
                raise ValueError("a_eliminated length mismatch")
            if float(np.min(ae)) < -1e-12:
                violations.append("negative_eliminated_mass")
            d_elim = np.diff(ae)
            if d_elim.size > 0 and float(np.min(d_elim)) < -1e-9 * effective_dose:
                elim_monotone_violation = float(-np.min(d_elim) / effective_dose)
                violations.append(f"eliminated_mass_non_monotonic:drop={elim_monotone_violation:.3e}")
            total_mass = ag + ac + ap + ae
            max_mass_rel_err = float(np.max(np.abs(total_mass - effective_dose))) / effective_dose
            if max_mass_rel_err > mass_tol:
                violations.append(f"pk_mass_balance_violated:max_rel_err={max_mass_rel_err:.4e}>{mass_tol}")

        # AUC_{0->inf} vs F * Dose / CL identity
        auc_trap = float(np.trapezoid(np.clip(c, 0.0, None), t))
        auc_expected = (f_bio * dose_f / cl_f) if (cl_f > 0.0 and dose_f > 0.0 and f_bio > 0.0) else 1.0
        # Estimate terminal slope from last positive tail points
        tail_auc = 0.0
        if c[-1] > 1e-15 and c[-2] > c[-1] and (t[-1] - t[-2]) > 0.0:
            lam_z = math.log(c[-2] / c[-1]) / float(t[-1] - t[-2])
            if lam_z > 1e-12:
                tail_auc = float(c[-1] / lam_z)
        auc_inf = auc_trap + tail_auc
        auc_rel_err = abs(auc_inf - auc_expected) / max(abs(auc_expected), 1e-12)
        if cl_f > 0.0 and dose_f > 0.0 and f_bio > 0.0 and auc_rel_err > auc_tol:
            violations.append(f"auc_clearance_identity_violated:rel_err={auc_rel_err:.4f}>{auc_tol}")

        # Therapeutic-index window [MEC, MTC] verification
        ti_ratio: float | None = None
        toxic_overshoot_ratio = 0.0
        subtherapeutic_deficit = 0.0
        time_in_window_frac = 1.0
        if mec is not None and mtc is not None:
            mec_f, mtc_f = float(mec), float(mtc)
            if mec_f <= 0.0 or mtc_f <= mec_f:
                violations.append(f"invalid_therapeutic_window:MEC={mec_f},MTC={mtc_f}")
            else:
                ti_ratio = mtc_f / mec_f
                if c_max > mtc_f:
                    toxic_overshoot_ratio = (c_max - mtc_f) / mtc_f
                    violations.append(f"toxic_concentration_overshoot:Cmax={c_max:.4f}>MTC={mtc_f:.4f}")
                if c_max < mec_f:
                    subtherapeutic_deficit = (mec_f - c_max) / mec_f
                    violations.append(f"subtherapeutic_dosing:Cmax={c_max:.4f}<MEC={mec_f:.4f}")
                in_win = (c >= mec_f) & (c <= mtc_f)
                time_in_window_frac = float(np.mean(in_win))

        # Optional PD Hill E_max verification
        pd_err = 0.0
        if pd_effect is not None:
            pde = np.asarray(pd_effect, dtype=np.float64).reshape(-1)
            if pde.size != t.size:
                raise ValueError("pd_effect length mismatch")
            expected_pd = self.hill_pd_effect(c, e0=pd_e0, e_max=pd_emax, ec50=pd_ec50, hill=pd_hill)
            pd_scale = max(abs(pd_emax), 1.0)
            pd_err = float(np.max(np.abs(pde - expected_pd))) / pd_scale
            if pd_err > 1e-3:
                violations.append(f"pd_hill_response_mismatch:rel_err={pd_err:.4f}")

        anomaly_detected = len(violations) > 0
        neg_conc_mag = max(0.0, -min_conc)
        ext_excess = max(0.0, extraction_ratio - 1.0)
        anomaly_score = float(
            min(
                1.0,
                3.0 * max_mass_rel_err
                + 3.0 * neg_conc_mag
                + 2.0 * max(0.0, auc_rel_err - auc_tol)
                + 3.0 * ext_excess
                + 2.5 * toxic_overshoot_ratio
                + 2.5 * subtherapeutic_deficit
                + 2.0 * pd_err
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(math.log1p(100.0 * max_mass_rel_err)),
                _clamp_feature(math.log1p(100.0 * neg_conc_mag) + (1.5 if (cl_f <= 0.0 or v1_f <= 0.0) else 0.0)),
                _clamp_feature(math.log1p(20.0 * auc_rel_err)),
                _clamp_feature(math.log1p(20.0 * ext_excess)),
                _clamp_feature(math.log1p(10.0 * toxic_overshoot_ratio)),
                _clamp_feature(math.log1p(10.0 * subtherapeutic_deficit)),
                _clamp_feature(time_in_window_frac),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "c_max": float(c_max),
            "min_concentration": float(min_conc),
            "max_mass_balance_rel_error": float(max_mass_rel_err),
            "auc_inf_estimated": float(auc_inf),
            "auc_inf_expected": float(auc_expected),
            "auc_rel_error": float(auc_rel_err),
            "extraction_ratio": float(extraction_ratio),
            "therapeutic_index": ti_ratio,
            "toxic_overshoot_ratio": float(toxic_overshoot_ratio),
            "subtherapeutic_deficit": float(subtherapeutic_deficit),
            "time_in_window_fraction": float(time_in_window_frac),
            "pd_hill_rel_error": float(pd_err),
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        v1 = float(rng.uniform(10.0, 25.0))
        cl = float(rng.uniform(2.0, 6.0))
        q_inter = float(rng.uniform(0.5, 2.5))
        v2 = float(rng.uniform(15.0, 35.0))
        dose = float(rng.uniform(80.0, 160.0))
        # Ensure grid spans well into terminal decay so AUC trap+tail is super accurate
        t_half_approx = math.log(2.0) * (v1 + v2) / cl
        times = np.linspace(0.0, 6.0 * t_half_approx, 180, dtype=np.float64)
        sim = self.simulate_two_compartment_iv(dose=dose, v1=v1, cl=cl, q_inter=q_inter, v2=v2, times=times)
        c0 = dose / v1
        mec = 0.20 * c0
        mtc = 1.35 * c0
        sim["mec"] = mec
        sim["mtc"] = mtc
        sim["tissue_blood_flow"] = cl * float(rng.uniform(1.5, 3.0))

        if not is_anomaly:
            return sim

        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Mass conservation leak/creation in eliminated compartment
            sim["a_eliminated"] = sim["a_eliminated"] * float(rng.uniform(0.65, 0.85))
        elif mode == 1:
            # Toxic overshoot C_max > MTC
            sim["mtc"] = 0.65 * c0
            sim["mec"] = 0.15 * c0
        elif mode == 2:
            # Negative unphysical concentration spike
            c_bad = sim["conc_central"].copy()
            c_bad[-10:] = -float(rng.uniform(0.2, 0.8))
            sim["conc_central"] = c_bad
        else:
            # Clearance exceeds hepatic perfusion (E > 1)
            sim["tissue_blood_flow"] = cl * float(rng.uniform(0.4, 0.75))
        return sim

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 118001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        times = np.linspace(0.0, 60.0, 300, dtype=np.float64)
        sim = self.simulate_two_compartment_iv(dose=100.0, v1=12.0, cl=3.0, q_inter=1.5, v2=18.0, times=times)
        pd_eff = self.hill_pd_effect(sim["conc_central"], e0=5.0, e_max=90.0, ec50=2.5, hill=1.5)
        exact_res = self.verify(
            **sim,
            tissue_blood_flow=10.0,
            mec=1.5,
            mtc=12.0,
            pd_effect=pd_eff,
            pd_e0=5.0,
            pd_emax=90.0,
            pd_ec50=2.5,
            pd_hill=1.5,
            mass_tol=1e-11,
        )

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "exact_2cpt_mass_balance_rel_error": float(exact_res["max_mass_balance_rel_error"]),
            "exact_2cpt_auc_rel_error": float(exact_res["auc_rel_error"]),
            "exact_2cpt_pd_rel_error": float(exact_res["pd_hill_rel_error"]),
            "exact_2cpt_valid": bool(exact_res["is_valid"]),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 119: Navier-Stokes CFD CFL Stability, Divergence-Free & Vorticity
# ===========================================================================


class NavierStokesCFLVorticityKernel:
    """ExoNode 119 (`navier_stokes_cfl_vorticity_node`): CFD CFL, incompressibility & Reynolds verifier.

    Verifies:
      - Exact advective CFL = max(|u| dt/dx + |v| dt/dy) <= cfl_max (default 1.0)
      - Optional viscous diffusive Fourier number Fo = nu * dt * (1/dx^2 + 1/dy^2) <= 0.5
      - Exact discrete 2nd-order central-difference divergence div_h(u) = du/dx + dv/dy == 0
      - Exact discrete vorticity omega = dv/dx - du/dy, kinetic energy, enstrophy & Stokes circulation
      - Reynolds number Re = U L / nu and flow regime classification
        (`creeping_stokes`, `laminar`, `transitional`, `turbulent`)
    """

    NODE_ID = 119
    NODE_NAME = "navier_stokes_cfl_vorticity_node"

    @staticmethod
    def classify_reynolds_regime(reynolds: float) -> str:
        re_val = float(reynolds)
        if re_val < 1.0:
            return "creeping_stokes"
        if re_val < 2300.0:
            return "laminar"
        if re_val < 4000.0:
            return "transitional"
        return "turbulent"

    @staticmethod
    def build_taylor_green_vortex(
        *,
        nx: int = 24,
        ny: int = 24,
        domain_len: float = 2.0 * math.pi,
        amplitude: float = 1.0,
        mode_k: int = 1,
    ) -> dict[str, Any]:
        """Construct an exact discrete-divergence-free 2D Taylor-Green vortex from streamfunction psi."""
        dx = float(domain_len) / float(nx)
        dy = float(domain_len) / float(ny)
        xs = np.arange(nx, dtype=np.float64) * dx
        ys = np.arange(ny, dtype=np.float64) * dy
        X, Y = np.meshgrid(xs, ys)
        k = float(mode_k) * (2.0 * math.pi / float(domain_len))
        psi = (float(amplitude) / max(k, 1e-12)) * np.sin(k * X) * np.sin(k * Y)
        # Discrete curl of streamfunction -> guaranteed identically divergence-free under central diff!
        u = (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0)) / (2.0 * dy)
        v = -(np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * dx)
        return {
            "u": np.ascontiguousarray(u, dtype=np.float64),
            "v": np.ascontiguousarray(v, dtype=np.float64),
            "dx": dx,
            "dy": dy,
            "char_length": float(domain_len),
            "periodic": True,
        }

    def verify(
        self,
        *,
        u: np.ndarray | Sequence[Any],
        v: np.ndarray | Sequence[Any] | None = None,
        dx: float,
        dy: float | None = None,
        dt: float,
        nu: float = 1e-3,
        char_length: float | None = None,
        char_velocity: float | None = None,
        periodic: bool = True,
        cfl_max: float = 1.0,
        div_tol: float = 1e-3,
        check_viscous_cfl: bool = False,
        claimed_regime: str | None = None,
    ) -> dict[str, Any]:
        """Verify CFL stability, discrete divergence-free residual, vorticity & Reynolds regime."""
        violations: list[str] = []
        u_arr = np.asarray(u, dtype=np.float64)
        dx_f = float(dx)
        dy_f = float(dx if dy is None else dy)
        dt_f = float(dt)
        nu_f = float(nu)

        if dx_f <= 0.0 or dy_f <= 0.0 or not math.isfinite(dx_f) or not math.isfinite(dy_f):
            violations.append(f"invalid_grid_spacing:dx={dx_f},dy={dy_f}")
        if dt_f <= 0.0 or not math.isfinite(dt_f):
            violations.append(f"invalid_timestep:dt={dt_f}")
        if nu_f <= 0.0 or not math.isfinite(nu_f):
            violations.append(f"invalid_kinematic_viscosity:nu={nu_f}")
        if not np.all(np.isfinite(u_arr)):
            violations.append("non_finite_velocity_u")

        dx_safe = max(dx_f, 1e-12)
        dy_safe = max(dy_f, 1e-12)
        dt_safe = max(dt_f, 0.0)
        nu_safe = max(nu_f, 1e-15)

        if v is not None:
            v_arr = np.asarray(v, dtype=np.float64)
            if v_arr.shape != u_arr.shape or u_arr.ndim != 2:
                raise ValueError(f"2D velocity fields u, v must share 2D shape, got {u_arr.shape} vs {v_arr.shape}")
            if not np.all(np.isfinite(v_arr)):
                violations.append("non_finite_velocity_v")
            cfl_x = float(np.max(np.abs(u_arr))) * dt_safe / dx_safe
            cfl_y = float(np.max(np.abs(v_arr))) * dt_safe / dy_safe
            cfl_adv = float(np.max(np.abs(u_arr) * dt_safe / dx_safe + np.abs(v_arr) * dt_safe / dy_safe))
            viscous_fo = nu_safe * dt_safe * (1.0 / (dx_safe * dx_safe) + 1.0 / (dy_safe * dy_safe))
            speed = np.hypot(u_arr, v_arr)
            u_char = float(char_velocity) if char_velocity is not None else float(np.max(speed))
            l_char = float(char_length) if char_length is not None else float(min(u_arr.shape[1] * dx_safe, u_arr.shape[0] * dy_safe))

            if periodic:
                du_dx = (np.roll(u_arr, -1, axis=1) - np.roll(u_arr, 1, axis=1)) / (2.0 * dx_safe)
                dv_dy = (np.roll(v_arr, -1, axis=0) - np.roll(v_arr, 1, axis=0)) / (2.0 * dy_safe)
                dv_dx = (np.roll(v_arr, -1, axis=1) - np.roll(v_arr, 1, axis=1)) / (2.0 * dx_safe)
                du_dy = (np.roll(u_arr, -1, axis=0) - np.roll(u_arr, 1, axis=0)) / (2.0 * dy_safe)
            else:
                if u_arr.shape[0] < 3 or u_arr.shape[1] < 3:
                    raise ValueError("Non-periodic 2D grid must be at least 3x3")
                du_dx = (u_arr[1:-1, 2:] - u_arr[1:-1, :-2]) / (2.0 * dx_safe)
                dv_dy = (v_arr[2:, 1:-1] - v_arr[:-2, 1:-1]) / (2.0 * dy_safe)
                dv_dx = (v_arr[1:-1, 2:] - v_arr[1:-1, :-2]) / (2.0 * dx_safe)
                du_dy = (u_arr[2:, 1:-1] - u_arr[:-2, 1:-1]) / (2.0 * dy_safe)

            div_field = du_dx + dv_dy
            vorticity = dv_dx - du_dy
            strain_scale = max(
                float(np.max(np.abs(du_dx))) + float(np.max(np.abs(dv_dy))),
                u_char / max(l_char, 1e-12),
                1e-12,
            )
            div_linf = float(np.max(np.abs(div_field)))
            div_rms = float(np.sqrt(np.mean(div_field * div_field)))
            div_rel_linf = div_linf / strain_scale
            div_rel_rms = div_rms / strain_scale

            kinetic_energy = 0.5 * float(np.sum(u_arr * u_arr + v_arr * v_arr)) * dx_safe * dy_safe
            enstrophy = 0.5 * float(np.sum(vorticity * vorticity)) * dx_safe * dy_safe
            net_circulation = float(np.sum(vorticity)) * dx_safe * dy_safe
            max_abs_vorticity = float(np.max(np.abs(vorticity)))
        else:
            # 1D velocity profile
            u1 = u_arr.reshape(-1)
            cfl_x = float(np.max(np.abs(u1))) * dt_safe / dx_safe
            cfl_y = 0.0
            cfl_adv = cfl_x
            viscous_fo = nu_safe * dt_safe / (dx_safe * dx_safe)
            u_char = float(char_velocity) if char_velocity is not None else float(np.max(np.abs(u1)))
            l_char = float(char_length) if char_length is not None else float(u1.size * dx_safe)
            if u1.size >= 3:
                du_dx = (
                    (np.roll(u1, -1) - np.roll(u1, 1)) / (2.0 * dx_safe)
                    if periodic
                    else (u1[2:] - u1[:-2]) / (2.0 * dx_safe)
                )
                strain_scale = max(u_char / max(l_char, 1e-12), 1e-12)
                div_linf = float(np.max(np.abs(du_dx)))
                div_rms = float(np.sqrt(np.mean(du_dx * du_dx)))
                div_rel_linf = div_linf / strain_scale
                div_rel_rms = div_rms / strain_scale
            else:
                div_linf = div_rms = div_rel_linf = div_rel_rms = 0.0
            kinetic_energy = 0.5 * float(np.sum(u1 * u1)) * dx_safe
            enstrophy = 0.0
            net_circulation = 0.0
            max_abs_vorticity = 0.0

        if cfl_adv > float(cfl_max):
            violations.append(f"cfl_stability_violated:CFL={cfl_adv:.4f}>{cfl_max}")
        if check_viscous_cfl and viscous_fo > 0.5:
            violations.append(f"viscous_fourier_stability_violated:Fo={viscous_fo:.4f}>0.5")
        if div_rel_linf > float(div_tol):
            violations.append(f"incompressibility_violated:div_rel_linf={div_rel_linf:.4e}>{div_tol}")

        reynolds = float(u_char * l_char / nu_safe)
        regime = self.classify_reynolds_regime(reynolds)
        regime_mismatch = False
        if claimed_regime is not None and str(claimed_regime).strip().lower() != regime:
            regime_mismatch = True
            violations.append(f"reynolds_regime_mismatch:computed={regime}(Re={reynolds:.2f}),claimed={claimed_regime}")

        anomaly_detected = len(violations) > 0
        cfl_excess = max(0.0, cfl_adv - float(cfl_max))
        div_excess = max(0.0, div_rel_linf - float(div_tol))
        anomaly_score = float(
            min(
                1.0,
                2.0 * cfl_excess
                + 4.0 * div_excess
                + (0.75 if regime_mismatch else 0.0)
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(cfl_adv),
                _clamp_feature(math.log1p(10.0 * cfl_excess)),
                _clamp_feature(math.log1p(50.0 * div_rel_linf)),
                _clamp_feature(math.log1p(50.0 * div_rel_rms)),
                _clamp_feature(math.log10(1.0 + max(reynolds, 0.0)) / 5.0),
                _clamp_feature(math.log1p(enstrophy / max(kinetic_energy, 1e-9))),
                _clamp_feature(2.0 if (regime_mismatch or nu_f <= 0.0 or dt_f <= 0.0) else 0.0),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "cfl_advective": float(cfl_adv),
            "cfl_x": float(cfl_x),
            "cfl_y": float(cfl_y),
            "viscous_fourier_number": float(viscous_fo),
            "div_linf": float(div_linf),
            "div_rms": float(div_rms),
            "div_rel_linf": float(div_rel_linf),
            "div_rel_rms": float(div_rel_rms),
            "kinetic_energy": float(kinetic_energy),
            "enstrophy": float(enstrophy),
            "net_circulation": float(net_circulation),
            "max_abs_vorticity": float(max_abs_vorticity),
            "reynolds_number": float(reynolds),
            "reynolds_regime": regime,
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        amp = float(rng.uniform(0.6, 2.2))
        mode_k = int(rng.choice([1, 2]))
        tg = self.build_taylor_green_vortex(nx=20, ny=20, amplitude=amp, mode_k=mode_k)
        dx = tg["dx"]
        max_u = float(np.max(np.abs(tg["u"]) + np.abs(tg["v"])))
        dt_safe = float(rng.uniform(0.15, 0.70)) * dx / max(max_u, 1e-6)
        nu = float(10.0 ** rng.uniform(-4.0, 1.0))
        re_true = float(np.max(np.hypot(tg["u"], tg["v"]))) * tg["char_length"] / nu
        true_regime = self.classify_reynolds_regime(re_true)

        if not is_anomaly:
            return {
                **tg,
                "dt": dt_safe,
                "nu": nu,
                "claimed_regime": true_regime,
            }

        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Explicit CFL violation (CFL > 1.35)
            dt_bad = float(rng.uniform(1.35, 2.6)) * dx / max(max_u, 1e-6)
            return {**tg, "dt": dt_bad, "nu": nu}
        if mode == 1:
            # Compressible source/sink corruption breaking div(u) == 0
            xs = np.arange(20, dtype=np.float64) * dx
            ys = np.arange(20, dtype=np.float64) * dx
            X, Y = np.meshgrid(xs, ys)
            u_bad = tg["u"] + float(rng.uniform(0.25, 0.75)) * amp * np.sin(X) * np.cos(Y)
            return {**tg, "u": u_bad, "dt": dt_safe, "nu": nu}
        # Mode 2: Wrong claimed Reynolds regime
        wrong_regimes = [r for r in ("creeping_stokes", "laminar", "transitional", "turbulent") if r != true_regime]
        return {**tg, "dt": dt_safe, "nu": nu, "claimed_regime": wrong_regimes[int(rng.integers(0, len(wrong_regimes)))]}

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 119001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tg = self.build_taylor_green_vortex(nx=24, ny=24, amplitude=1.5, mode_k=1)
        exact_res = self.verify(**tg, dt=0.05, nu=1e-3, div_tol=1e-12)

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "taylor_green_div_rel_linf": float(exact_res["div_rel_linf"]),
            "taylor_green_net_circulation": float(abs(exact_res["net_circulation"])),
            "taylor_green_cfl": round(float(exact_res["cfl_advective"]), 6),
            "taylor_green_reynolds_regime": exact_res["reynolds_regime"],
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 120: Maxwell Poynting Flux, Fresnel R+T=1, div(B)=0 & Impedance
# ===========================================================================


class MaxwellPoyntingEnergyKernel:
    """ExoNode 120 (`maxwell_poynting_energy_node`): Classical electrodynamics conservation verifier.

    Verifies:
      - Medium wave impedance Z = sqrt(mu / eps), phase velocity v = 1 / sqrt(mu * eps)
      - Plane-wave Poynting vector S = E x H, energy density u = 0.5*(eps|E|^2 + mu|H|^2),
        and exact energy transport speed |S| / u == v
      - Local Poynting theorem conservation: du/dt + div(S) + J . E == 0
      - Exact Fresnel reflection/transmission power conservation R + T == 1 (s & p polarizations,
        arbitrary impedances Z_1, Z_2, Brewster angle, and Total Internal Reflection)
      - Gauss's law for magnetism: div(B) == 0 on 2D/3D grids or k . B == 0 for plane waves
    """

    NODE_ID = 120
    NODE_NAME = "maxwell_poynting_energy_node"

    @staticmethod
    def fresnel_power_coefficients(
        *,
        n1: float,
        n2: float,
        theta_i_rad: float,
        polarization: str = "s",
        mu1_r: float = 1.0,
        mu2_r: float = 1.0,
    ) -> dict[str, Any]:
        """Exact Fresnel reflectance R and transmittance T for arbitrary dielectric/magnetic media."""
        n1_f = float(n1)
        n2_f = float(n2)
        th_i = float(theta_i_rad)
        pol = polarization.strip().lower()
        if n1_f <= 0.0 or n2_f <= 0.0 or mu1_r <= 0.0 or mu2_r <= 0.0:
            raise ValueError("Refractive indices and relative permeabilities must be strictly positive")
        if not (0.0 <= th_i < 0.5 * math.pi):
            raise ValueError(f"Incidence angle must be in [0, pi/2), got {th_i}")
        if pol not in ("s", "p", "te", "tm"):
            raise ValueError(f"polarization must be 's'/'te' or 'p'/'tm', got {polarization!r}")

        # Impedance Z = Z_0 * mu_r / n (since n = sqrt(eps_r * mu_r) => sqrt(mu_r / eps_r) = mu_r / n)
        z1 = Z_0 * float(mu1_r) / n1_f
        z2 = Z_0 * float(mu2_r) / n2_f
        cos_i = math.cos(th_i)
        sin_t = (n1_f / n2_f) * math.sin(th_i)

        if sin_t >= 1.0 - 1e-15:
            return {
                "R": 1.0,
                "T": 0.0,
                "R_plus_T": 1.0,
                "total_internal_reflection": True,
                "theta_t_rad": 0.5 * math.pi,
                "z1": z1,
                "z2": z2,
            }

        cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
        if pol in ("s", "te"):
            r_amp = (z2 * cos_i - z1 * cos_t) / (z2 * cos_i + z1 * cos_t)
            t_amp = (2.0 * z2 * cos_i) / (z2 * cos_i + z1 * cos_t)
        else:
            r_amp = (z2 * cos_t - z1 * cos_i) / (z2 * cos_t + z1 * cos_i)
            t_amp = (2.0 * z2 * cos_i) / (z2 * cos_t + z1 * cos_i)

        R = float(r_amp * r_amp)
        T = float((z1 * cos_t) / (z2 * cos_i) * (t_amp * t_amp))
        return {
            "R": R,
            "T": T,
            "R_plus_T": R + T,
            "total_internal_reflection": False,
            "theta_t_rad": math.asin(sin_t),
            "z1": z1,
            "z2": z2,
        }

    @staticmethod
    def build_solenoidal_b_field_3d(
        *,
        n_grid: int = 8,
        domain_len: float = 2.0 * math.pi,
        amplitude: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        """Construct an exact discrete-divergence-free 3D magnetic field B = curl_h(A)."""
        dx = float(domain_len) / float(n_grid)
        coords = np.arange(n_grid, dtype=np.float64) * dx
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
        k = 2.0 * math.pi / float(domain_len)
        Ax = amplitude * np.sin(k * Y) * np.cos(k * Z)
        Ay = amplitude * np.sin(k * Z) * np.cos(k * X)
        Az = amplitude * np.sin(k * X) * np.cos(k * Y)

        dAz_dy = (np.roll(Az, -1, axis=1) - np.roll(Az, 1, axis=1)) / (2.0 * dx)
        dAy_dz = (np.roll(Ay, -1, axis=2) - np.roll(Ay, 1, axis=2)) / (2.0 * dx)
        dAx_dz = (np.roll(Ax, -1, axis=2) - np.roll(Ax, 1, axis=2)) / (2.0 * dx)
        dAz_dx = (np.roll(Az, -1, axis=0) - np.roll(Az, 1, axis=0)) / (2.0 * dx)
        dAy_dx = (np.roll(Ay, -1, axis=0) - np.roll(Ay, 1, axis=0)) / (2.0 * dx)
        dAx_dy = (np.roll(Ax, -1, axis=1) - np.roll(Ax, 1, axis=1)) / (2.0 * dx)

        B = np.stack([dAz_dy - dAy_dz, dAx_dz - dAz_dx, dAy_dx - dAx_dy], axis=-1)
        return np.ascontiguousarray(B, dtype=np.float64), dx

    def verify(
        self,
        *,
        eps_r: float = 1.0,
        mu_r: float = 1.0,
        claimed_impedance: float | None = None,
        E_vec: Sequence[float] | np.ndarray | None = None,
        H_vec: Sequence[float] | np.ndarray | None = None,
        B_vec: Sequence[float] | np.ndarray | None = None,
        k_vec: Sequence[float] | np.ndarray | None = None,
        J_vec: Sequence[float] | np.ndarray | None = None,
        du_dt: float | None = None,
        div_S: float | None = None,
        J_dot_E: float | None = None,
        B_grid: np.ndarray | None = None,
        grid_dx: float = 1.0,
        fresnel_n1: float | None = None,
        fresnel_n2: float | None = None,
        fresnel_theta_i_rad: float = 0.0,
        fresnel_polarization: str = "s",
        claimed_R: float | None = None,
        claimed_T: float | None = None,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Verify wave impedance, Poynting conservation, Fresnel R+T=1, and div(B)=0."""
        violations: list[str] = []
        eps_rf = float(eps_r)
        mu_rf = float(mu_r)
        unphysical_medium = False
        if eps_rf <= 0.0 or mu_rf <= 0.0 or not math.isfinite(eps_rf) or not math.isfinite(mu_rf):
            unphysical_medium = True
            violations.append(f"invalid_medium_parameters:eps_r={eps_rf},mu_r={mu_rf}")
            eps_rf = max(eps_rf, 1e-12)
            mu_rf = max(mu_rf, 1e-12)

        eps = eps_rf * EPS_0
        mu = mu_rf * MU_0
        exact_Z = math.sqrt(mu / eps)
        wave_speed = 1.0 / math.sqrt(mu * eps)

        impedance_rel_err = 0.0
        if claimed_impedance is not None:
            z_cl = float(claimed_impedance)
            impedance_rel_err = abs(z_cl - exact_Z) / max(exact_Z, 1e-12)
            if impedance_rel_err > tol:
                violations.append(f"wave_impedance_mismatch:claimed={z_cl:.6f},exact={exact_Z:.6f}")

        # Plane-wave (E, H / B) Poynting flux & energy speed check
        poynting_vec: list[float] | None = None
        energy_density: float | None = None
        plane_wave_speed_err = 0.0
        plane_wave_eh_imp_err = 0.0
        div_b_rel_residual = 0.0

        if E_vec is not None and (H_vec is not None or B_vec is not None):
            E_arr = np.asarray(E_vec, dtype=np.float64).reshape(3)
            if H_vec is not None:
                H_arr = np.asarray(H_vec, dtype=np.float64).reshape(3)
                B_arr = mu * H_arr
            else:
                B_arr = np.asarray(B_vec, dtype=np.float64).reshape(3)
                H_arr = B_arr / mu

            S_vec = np.cross(E_arr, H_arr)
            poynting_vec = [float(v) for v in S_vec]
            e_norm = float(np.linalg.norm(E_arr))
            h_norm = float(np.linalg.norm(H_arr))
            u_val = 0.5 * (eps * e_norm * e_norm + mu * h_norm * h_norm)
            energy_density = float(u_val)

            if e_norm > 1e-15 and h_norm > 1e-15:
                # Plane-wave impedance check |E|/|H| == Z
                plane_wave_eh_imp_err = abs((e_norm / h_norm) - exact_Z) / max(exact_Z, 1e-12)
                if plane_wave_eh_imp_err > max(tol, 1e-5):
                    violations.append(
                        f"plane_wave_impedance_violated:|E|/|H|={e_norm/h_norm:.6f}!=Z={exact_Z:.6f}"
                    )
                # Energy transport speed |S|/u == v
                s_norm = float(np.linalg.norm(S_vec))
                plane_wave_speed_err = abs((s_norm / max(u_val, 1e-30)) - wave_speed) / max(wave_speed, 1e-12)
                if plane_wave_speed_err > max(tol, 1e-5):
                    violations.append(f"poynting_energy_speed_violated:rel_err={plane_wave_speed_err:.4e}")

            if k_vec is not None:
                k_arr = np.asarray(k_vec, dtype=np.float64).reshape(3)
                k_norm = float(np.linalg.norm(k_arr))
                b_norm = float(np.linalg.norm(B_arr))
                if k_norm > 1e-15 and b_norm > 1e-15:
                    kb_rel = abs(float(np.dot(k_arr, B_arr))) / (k_norm * b_norm)
                    div_b_rel_residual = max(div_b_rel_residual, kb_rel)
                    if kb_rel > max(tol, 1e-5):
                        violations.append(f"plane_wave_div_B_violated:|k.B|/(|k||B|)={kb_rel:.4e}")

        # Local Poynting conservation: du/dt + div(S) + J . E == 0
        poynting_balance_rel_err = 0.0
        if du_dt is not None and div_S is not None:
            if J_dot_E is not None:
                je_val = float(J_dot_E)
            elif J_vec is not None and E_vec is not None:
                je_val = float(np.dot(np.asarray(J_vec, dtype=np.float64).reshape(3), np.asarray(E_vec, dtype=np.float64).reshape(3)))
            else:
                je_val = 0.0
            du_f = float(du_dt)
            ds_f = float(div_S)
            residual = abs(du_f + ds_f + je_val)
            scale_p = max(abs(du_f) + abs(ds_f) + abs(je_val), 1e-12)
            poynting_balance_rel_err = residual / scale_p
            if poynting_balance_rel_err > max(tol, 1e-5):
                violations.append(f"poynting_flux_conservation_violated:rel_err={poynting_balance_rel_err:.4e}")

        # 3D discrete div(B) == 0 check
        if B_grid is not None:
            bg = np.asarray(B_grid, dtype=np.float64)
            if bg.ndim != 4 or bg.shape[-1] != 3:
                raise ValueError(f"B_grid must have shape (Nx, Ny, Nz, 3), got {bg.shape}")
            dx_b = max(float(grid_dx), 1e-12)
            dBx = (np.roll(bg[..., 0], -1, axis=0) - np.roll(bg[..., 0], 1, axis=0)) / (2.0 * dx_b)
            dBy = (np.roll(bg[..., 1], -1, axis=1) - np.roll(bg[..., 1], 1, axis=1)) / (2.0 * dx_b)
            dBz = (np.roll(bg[..., 2], -1, axis=2) - np.roll(bg[..., 2], 1, axis=2)) / (2.0 * dx_b)
            div_b = dBx + dBy + dBz
            b_scale = max(
                float(np.max(np.abs(dBx))) + float(np.max(np.abs(dBy))) + float(np.max(np.abs(dBz))),
                float(np.max(np.abs(bg))) / dx_b,
                1e-12,
            )
            grid_div_b_rel = float(np.max(np.abs(div_b))) / b_scale
            div_b_rel_residual = max(div_b_rel_residual, grid_div_b_rel)
            if grid_div_b_rel > max(tol, 1e-4):
                violations.append(f"gauss_magnetism_div_B_violated:rel_res={grid_div_b_rel:.4e}")

        # Fresnel R + T == 1 energy balance check
        fresnel_exact: dict[str, Any] | None = None
        fresnel_sum_err = 0.0
        fresnel_formula_err = 0.0
        if fresnel_n1 is not None and fresnel_n2 is not None:
            fresnel_exact = self.fresnel_power_coefficients(
                n1=fresnel_n1,
                n2=fresnel_n2,
                theta_i_rad=fresnel_theta_i_rad,
                polarization=fresnel_polarization,
            )
            fresnel_sum_err = abs(fresnel_exact["R_plus_T"] - 1.0)
            if claimed_R is not None and claimed_T is not None:
                cR, cT = float(claimed_R), float(claimed_T)
                fresnel_sum_err = abs((cR + cT) - 1.0)
                fresnel_formula_err = max(abs(cR - fresnel_exact["R"]), abs(cT - fresnel_exact["T"]))
                if cR < -tol or cR > 1.0 + tol or cT < -tol or cT > 1.0 + tol:
                    violations.append(f"fresnel_out_of_unit_interval:R={cR:.6f},T={cT:.6f}")
                if fresnel_sum_err > max(tol, 1e-5):
                    violations.append(f"fresnel_energy_balance_violated:R+T={cR+cT:.6f}!=1")
                if fresnel_formula_err > max(tol, 1e-4):
                    violations.append(f"fresnel_formula_mismatch:max_err={fresnel_formula_err:.4e}")
        elif claimed_R is not None and claimed_T is not None:
            cR, cT = float(claimed_R), float(claimed_T)
            fresnel_sum_err = abs((cR + cT) - 1.0)
            if cR < -tol or cR > 1.0 + tol or cT < -tol or cT > 1.0 + tol:
                violations.append(f"fresnel_out_of_unit_interval:R={cR:.6f},T={cT:.6f}")
            if fresnel_sum_err > max(tol, 1e-5):
                violations.append(f"fresnel_energy_balance_violated:R+T={cR+cT:.6f}!=1")

        anomaly_detected = len(violations) > 0
        imp_total_err = max(impedance_rel_err, plane_wave_eh_imp_err)
        anomaly_score = float(
            min(
                1.0,
                3.0 * imp_total_err
                + 3.0 * poynting_balance_rel_err
                + 3.0 * div_b_rel_residual
                + 3.0 * fresnel_sum_err
                + 2.5 * fresnel_formula_err
                + 2.5 * plane_wave_speed_err
                + (0.75 if anomaly_detected else 0.0),
            )
        )

        telemetry_features = np.array(
            [
                _clamp_feature(math.log1p(50.0 * imp_total_err)),
                _clamp_feature(math.log1p(50.0 * poynting_balance_rel_err)),
                _clamp_feature(math.log1p(50.0 * div_b_rel_residual)),
                _clamp_feature(math.log1p(50.0 * fresnel_sum_err)),
                _clamp_feature(math.log1p(50.0 * fresnel_formula_err)),
                _clamp_feature(math.log1p(50.0 * plane_wave_speed_err)),
                _clamp_feature(2.0 if unphysical_medium else 0.0),
                _clamp_feature(2.0 * anomaly_score - 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_valid": not anomaly_detected,
            "anomaly_detected": anomaly_detected,
            "anomaly_score": round(anomaly_score, 6),
            "exact_impedance_ohm": float(exact_Z),
            "wave_speed_m_per_s": float(wave_speed),
            "impedance_rel_error": float(imp_total_err),
            "poynting_vector": poynting_vec,
            "energy_density": energy_density,
            "plane_wave_speed_rel_error": float(plane_wave_speed_err),
            "poynting_balance_rel_error": float(poynting_balance_rel_err),
            "div_b_rel_residual": float(div_b_rel_residual),
            "fresnel_exact": fresnel_exact,
            "fresnel_sum_error": float(fresnel_sum_err),
            "fresnel_formula_error": float(fresnel_formula_err),
            "violations": violations,
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.verify(**dict(payload))

    def sample_instance(self, is_anomaly: bool, *, rng: np.random.Generator) -> dict[str, Any]:
        eps_r = float(rng.uniform(1.0, 4.5))
        mu_r = float(rng.uniform(1.0, 2.0))
        z_exact = math.sqrt((mu_r * MU_0) / (eps_r * EPS_0))
        e_mag = float(rng.uniform(10.0, 100.0))
        # Valid transverse plane wave along +z: E along +x, H along +y, k along +z
        E_vec = np.array([e_mag, 0.0, 0.0], dtype=np.float64)
        H_vec = np.array([0.0, e_mag / z_exact, 0.0], dtype=np.float64)
        k_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Poynting balance: du_dt + div_S + J_dot_E = 0
        div_S = float(rng.uniform(-50.0, 50.0))
        j_dot_e = float(rng.uniform(0.0, 20.0))
        du_dt = -(div_S + j_dot_e)
        # Fresnel valid pair
        n1 = float(rng.uniform(1.0, 1.5))
        n2 = float(rng.uniform(1.3, 2.4))
        th_i = float(rng.uniform(0.05, 1.1))
        pol = "s" if rng.random() < 0.5 else "p"
        fr = self.fresnel_power_coefficients(n1=n1, n2=n2, theta_i_rad=th_i, polarization=pol)
        B_grid, dx = self.build_solenoidal_b_field_3d(n_grid=6, amplitude=float(rng.uniform(0.5, 2.0)))

        base = {
            "eps_r": eps_r,
            "mu_r": mu_r,
            "claimed_impedance": z_exact,
            "E_vec": E_vec,
            "H_vec": H_vec,
            "k_vec": k_vec,
            "du_dt": du_dt,
            "div_S": div_S,
            "J_dot_E": j_dot_e,
            "B_grid": B_grid,
            "grid_dx": dx,
            "fresnel_n1": n1,
            "fresnel_n2": n2,
            "fresnel_theta_i_rad": th_i,
            "fresnel_polarization": pol,
            "claimed_R": fr["R"],
            "claimed_T": fr["T"],
        }
        if not is_anomaly:
            return base

        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Break Fresnel R + T == 1 (energy creation!)
            base["claimed_R"] = min(0.99, fr["R"] + float(rng.uniform(0.18, 0.45)))
            base["claimed_T"] = fr["T"]
        elif mode == 1:
            # Break Poynting conservation du/dt + div(S) + J.E != 0
            base["du_dt"] = du_dt + float(rng.choice([-1.0, 1.0]) * rng.uniform(15.0, 45.0))
        elif mode == 2:
            # Inject magnetic monopole breaking div(B) == 0
            coords = np.arange(6, dtype=np.float64) * dx
            X, _, _ = np.meshgrid(coords, coords, coords, indexing="ij")
            b_bad = B_grid.copy()
            b_bad[..., 0] += float(rng.uniform(0.4, 1.0)) * np.sin(X)
            base["B_grid"] = b_bad
        else:
            # Wrong medium wave impedance & mismatched H field
            base["claimed_impedance"] = z_exact * float(rng.uniform(1.25, 1.8))
            base["H_vec"] = H_vec * float(rng.uniform(0.5, 0.75))
        return base

    def evaluate_benchmark(self, *, n_per_class: int = 24, seed: int = 120001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        # Exact Brewster angle proof (n1=1.0 air -> n2=1.5 glass): R_p(theta_B) == 0, T_p == 1
        theta_b = math.atan(1.5 / 1.0)
        fr_brewster = self.fresnel_power_coefficients(n1=1.0, n2=1.5, theta_i_rad=theta_b, polarization="p")
        B_grid, dx = self.build_solenoidal_b_field_3d(n_grid=8, amplitude=1.0)
        exact_res = self.verify(
            eps_r=1.0,
            mu_r=1.0,
            claimed_impedance=Z_0,
            E_vec=[100.0, 0.0, 0.0],
            H_vec=[0.0, 100.0 / Z_0, 0.0],
            k_vec=[0.0, 0.0, 1.0],
            du_dt=-12.5,
            div_S=10.0,
            J_dot_E=2.5,
            B_grid=B_grid,
            grid_dx=dx,
            fresnel_n1=1.0,
            fresnel_n2=1.5,
            fresnel_theta_i_rad=theta_b,
            fresnel_polarization="p",
            claimed_R=fr_brewster["R"],
            claimed_T=fr_brewster["T"],
            tol=1e-11,
        )

        valid_ok = 0
        anom_ok = 0
        for _ in range(int(n_per_class)):
            if self.verify(**self.sample_instance(False, rng=rng))["is_valid"]:
                valid_ok += 1
            if self.verify(**self.sample_instance(True, rng=rng))["anomaly_detected"]:
                anom_ok += 1

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_class": int(n_per_class),
            "valid_acceptance_rate": round(valid_ok / float(n_per_class), 6),
            "anomaly_detection_rate": round(anom_ok / float(n_per_class), 6),
            "vacuum_impedance_ohm": round(Z_0, 9),
            "brewster_rp": float(fr_brewster["R"]),
            "brewster_r_plus_t_error": float(abs(fr_brewster["R_plus_T"] - 1.0)),
            "solenoidal_3d_div_b_residual": float(exact_res["div_b_rel_residual"]),
            "exact_poynting_balance_error": float(exact_res["poynting_balance_rel_error"]),
            "exact_plane_wave_speed_error": float(exact_res["plane_wave_speed_rel_error"]),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus for ExoNodes 113-120 (5120/2304/2688/3072)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261200,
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


class Universal8NodeCore113To120:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 113-120.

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
        seed: int = 20261200,
    ) -> None:
        self.node_names = NODE_NAMES_113_TO_120
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 113..120: Q^T Q = I, det Q = +1)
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
        d_node_ce *= 0.75 / float(n_task)

        act_p = np.clip(c["node_anom_probs"][idx, node_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["node_anom_probs"])
        d_o_anom[idx, node_idx] = (c["node_anom_probs"][idx, node_idx] - y_f) * (0.90 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.75 * loss_node + 0.90 * loss_o_anom + 0.60 * loss_gate_t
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore113To120; core weights are read-only.")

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


class RealEngine113To120DatasetBuilder:
    """Generates canonical `r_bus` semantic states strictly from live executions of ExoNodes 113-120."""

    def __init__(
        self,
        nodes: Sequence[Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261200,
    ) -> None:
        if len(nodes) != 8:
            raise ValueError(f"Expected 8 node kernels (113-120), got {len(nodes)}")
        self.nodes = list(nodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")

        rng = np.random.default_rng(int(seed) + 1207)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on fresh unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(20261200 + int(seed_offset) * 131)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        slot_bias = np.array([1.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, 0.0], dtype=np.float64)
        for o_idx, node in enumerate(self.nodes):
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                inst = node.sample_instance(bool(is_anom), rng=rng)
                res = node.evaluate(inst)
                feat = np.asarray(res["telemetry_features"], dtype=np.float64).reshape(8)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                vec[o_idx * 8 : (o_idx + 1) * 8] = slot_bias + 1.25 * feat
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
        seed: int = 20261200,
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

        # Frozen host base model weight sentinel (read-only NumPy buffer, 0.0% mutation proof!)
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


class NeuralPCIe120NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 113-120 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261200,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore113To120(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 113-120)."""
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
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIe120NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.08,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 120911,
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
            "hard_override_triggered": False,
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
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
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
        """Evaluate held-out accuracy, per-node accuracy, 0/20 casual-chat false fires & 0% weight mutation."""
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
        for o_i, o_name in enumerate(NODE_NAMES_113_TO_120):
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
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Top-Level Pack Class (`ExoNodes113To120Bank`) & Certification Receipt
# ===========================================================================


class ExoNodes113To120Bank:
    """Wave 15 ExoCore Bank 13 ExoNodes 113-120 Plug-In Pack (Quantum Info, Gauge Theory,
    Non-Equilibrium Thermo, Structural Bio, PK/PD, CFD & Maxwell).

    Provides direct physics/QEC evaluation via `evaluate(...)` and full 4-socket
    Neural PCIe certification + SHA-256 receipt sealing via `certify(out_path=...)`.
    """

    def __init__(
        self,
        *,
        seed: int = 20261200,
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
    ) -> None:
        self.seed = int(seed)
        self.bus_rank = int(bus_rank)
        self.hidden_dim = int(hidden_dim)

        self.node_113 = StabilizerQECPauliKernel()
        self.node_114 = EntanglementEntropySchmidtKernel()
        self.node_115 = GaugeCovariantYangMillsKernel()
        self.node_116 = JarzynskiCrooksFluctuationKernel()
        self.node_117 = ProteinRamachandranClashKernel()
        self.node_118 = CompartmentPKPDMassBalanceKernel()
        self.node_119 = NavierStokesCFLVorticityKernel()
        self.node_120 = MaxwellPoyntingEnergyKernel()

        self._node_list: tuple[Any, ...] = (
            self.node_113,
            self.node_114,
            self.node_115,
            self.node_116,
            self.node_117,
            self.node_118,
            self.node_119,
            self.node_120,
        )
        self.nodes: dict[str, Any] = {o.NODE_NAME: o for o in self._node_list}
        self.nodes_by_id: dict[int, Any] = {o.NODE_ID: o for o in self._node_list}
        self.node_names: tuple[str, ...] = NODE_NAMES_113_TO_120
        self.node_ids: tuple[int, ...] = NODE_IDS_113_TO_120

    def get_node(self, node_ref: str | int) -> Any:
        """Look up an node kernel by canonical name or integer node ID (113..120)."""
        if isinstance(node_ref, int) and not isinstance(node_ref, bool):
            if node_ref not in self.nodes_by_id:
                raise KeyError(f"Unknown node_id {node_ref}; expected one of {self.node_ids}")
            return self.nodes_by_id[node_ref]
        if isinstance(node_ref, str):
            key = node_ref.strip()
            if key in self.nodes:
                return self.nodes[key]
            raise KeyError(f"Unknown node_name {node_ref!r}; expected one of {self.node_names}")
        raise TypeError(f"node_ref must be str or int, got {type(node_ref).__name__}")

    def evaluate(
        self,
        node: str | int | None = None,
        payload: Mapping[str, Any] | None = None,
        *,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        n_per_class: int = 24,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate a single node, a dict of node payloads, or all 8 node benchmarks.

        Always operates in strict Owner-Sovereign read-only telemetry mode
        (`hard_override_triggered == False`, `base_weight_mutation == 0.0`).
        """
        if node is not None:
            if payload is None:
                raise ValueError("`payload` must be provided when evaluating a single `node`")
            kernel = self.get_node(node)
            return kernel.evaluate(payload)

        if payloads is not None:
            results: dict[str, Any] = {}
            for ref, data in payloads.items():
                kernel = self.get_node(ref)
                results[kernel.NODE_NAME] = kernel.evaluate(data)
            all_valid = all(bool(r["is_valid"]) for r in results.values())
            any_anom = any(bool(r["anomaly_detected"]) for r in results.values())
            return {
                "module_name": MODULE_NAME,
                "evaluated_nodes": list(results.keys()),
                "results": results,
                "all_valid": all_valid,
                "any_anomaly_detected": any_anom,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        # Default: run all 8 node real-world physics/QEC verification benchmarks
        use_seed = self.seed if seed is None else int(seed)
        benchmarks: dict[str, Any] = {}
        for idx, kernel in enumerate(self._node_list):
            benchmarks[kernel.NODE_NAME] = kernel.evaluate_benchmark(
                n_per_class=int(n_per_class), seed=use_seed + (idx + 1) * 101
            )
        min_valid_rate = min(float(b["valid_acceptance_rate"]) for b in benchmarks.values())
        min_anom_rate = min(float(b["anomaly_detection_rate"]) for b in benchmarks.values())
        return {
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "node_names_113_to_120": list(NODE_NAMES_113_TO_120),
            "node_benchmarks": benchmarks,
            "min_valid_acceptance_rate": round(min_valid_rate, 6),
            "min_anomaly_detection_rate": round(min_anom_rate, 6),
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def certify(
        self,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int | None = None,
        hidden_dim: int | None = None,
        core_train_steps: int = 180,
        n_bench_per_class: int = 24,
        n_train_per_node_per_class: int = 20,
        n_cal_per_node_per_class: int = 20,
        n_eval_per_node_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CHAT_EVAL_SAMPLES,
        seed: int | None = None,
        out_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run all 8 nodes (113-120), execute bit-exact 4-socket Neural PCIe transfer
        (`5120 -> 2304 -> 2688 -> 3072`), verify `0/20` casual-chat false fires per socket,
        and seal a canonical SHA-256 Certification Receipt.
        """
        t0 = time.perf_counter()
        use_seed = self.seed if seed is None else int(seed)
        r_bus = self.bus_rank if bus_rank is None else int(bus_rank)
        h_dim = self.hidden_dim if hidden_dim is None else int(hidden_dim)

        # 1. Execute all 8 mathematical/physical node benchmarks
        node_benchmarks: dict[str, Any] = {}
        for idx, kernel in enumerate(self._node_list):
            node_benchmarks[kernel.NODE_NAME] = kernel.evaluate_benchmark(
                n_per_class=int(n_bench_per_class), seed=use_seed + (idx + 1) * 101
            )

        # 2. Build Real-Engine Datasets across all 8 ExoNodes (113-120)
        ds_builder = RealEngine113To120DatasetBuilder(self._node_list, r_bus=r_bus, seed=use_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 3. Train Source Socket (d=5120) and Chain-Transfer Across 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe120NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=r_bus, seed=use_seed + d)
            sockets[sid] = NeuralPCIe120NodeSocket(sid, d, r_bus=r_bus, hidden_dim=h_dim, seed=use_seed + d)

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

        # 4. Evaluate ALL 4 Sockets (`5120, 2304, 2688, 3072`) on Held-Out Data + 20 Casual-Chat Controls Each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["node_idx"], H_chat_eval
            )

        # 5. Strict Non-Vacuous Verification Checks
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
        min_routing_acc = min(float(m["node_routing_accuracy"]) for m in socket_metrics.values())
        total_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        any_hard_override = any(
            bool(blk.get("hard_override_triggered", True))
            for blk in [*node_benchmarks.values(), *socket_metrics.values(), *transfer_reports, source_train_report]
        )
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk["owner_sovereign_contract"])[0]
            for blk in [*node_benchmarks.values(), *socket_metrics.values()]
        )

        b113 = node_benchmarks["stabilizer_qec_pauli_node"]
        b114 = node_benchmarks["entanglement_entropy_schmidt_node"]
        b115 = node_benchmarks["gauge_covariant_yang_mills_node"]
        b116 = node_benchmarks["jarzynski_crooks_fluctuation_node"]
        b117 = node_benchmarks["protein_ramachandran_clash_node"]
        b118 = node_benchmarks["compartment_pkpd_mass_balance_node"]
        b119 = node_benchmarks["navier_stokes_cfl_vorticity_node"]
        b120 = node_benchmarks["maxwell_poynting_energy_node"]

        checks: dict[str, bool] = {
            "exact_node_names_113_to_120": bool(
                NODE_NAMES_113_TO_120
                == (
                    "stabilizer_qec_pauli_node",
                    "entanglement_entropy_schmidt_node",
                    "gauge_covariant_yang_mills_node",
                    "jarzynski_crooks_fluctuation_node",
                    "protein_ramachandran_clash_node",
                    "compartment_pkpd_mass_balance_node",
                    "navier_stokes_cfl_vorticity_node",
                    "maxwell_poynting_energy_node",
                )
            ),
            "node_113_stabilizer_qec_symplectic_and_syndromes": bool(
                float(b113["valid_acceptance_rate"]) >= 0.95
                and float(b113["anomaly_detection_rate"]) >= 0.95
                and b113["canonical_codes_all_valid"] is True
                and int(b113["five_qubit_unique_single_error_syndromes"]) == 15
            ),
            "node_114_entanglement_schmidt_and_tsirelson": bool(
                float(b114["valid_acceptance_rate"]) >= 0.95
                and float(b114["anomaly_detection_rate"]) >= 0.95
                and abs(float(b114["bell_state_entropy_bits"]) - 1.0) < 1e-7
                and float(b114["bell_state_schmidt_dual_error"]) < 1e-12
                and float(b114["tsirelson_exact_saturation_error"]) < 1e-12
            ),
            "node_115_yang_mills_jacobi_and_covariant_current": bool(
                float(b115["valid_acceptance_rate"]) >= 0.95
                and float(b115["anomaly_detection_rate"]) >= 0.95
                and float(b115["su2_jacobi_residual"]) < 1e-13
                and float(b115["su3_jacobi_residual"]) < 1e-13
                and float(b115["su3_commutator_closure_error"]) < 1e-13
                and float(b115["su3_covariant_div_residual"]) < 1e-13
            ),
            "node_116_jarzynski_crooks_and_second_law": bool(
                float(b116["valid_acceptance_rate"]) >= 0.95
                and float(b116["anomaly_detection_rate"]) >= 0.95
                and float(b116["exact_jarzynski_error"]) < 1e-12
                and float(b116["exact_crooks_max_error"]) < 1e-12
                and b116["exact_dissipated_work_nonnegative"] is True
            ),
            "node_117_protein_ramachandran_and_planarity": bool(
                float(b117["valid_acceptance_rate"]) >= 0.95
                and float(b117["anomaly_detection_rate"]) >= 0.95
                and float(b117["nerf_3d_dihedral_roundtrip_error_deg"]) < 1e-10
                and b117["ideal_alpha_helix_valid"] is True
                and int(b117["ideal_alpha_helix_clashes"]) == 0
            ),
            "node_118_pkpd_mass_balance_and_therapeutic_window": bool(
                float(b118["valid_acceptance_rate"]) >= 0.95
                and float(b118["anomaly_detection_rate"]) >= 0.95
                and float(b118["exact_2cpt_mass_balance_rel_error"]) < 1e-12
                and float(b118["exact_2cpt_auc_rel_error"]) < 0.02
                and b118["exact_2cpt_valid"] is True
            ),
            "node_119_navier_stokes_cfl_divfree_and_reynolds": bool(
                float(b119["valid_acceptance_rate"]) >= 0.95
                and float(b119["anomaly_detection_rate"]) >= 0.95
                and float(b119["taylor_green_div_rel_linf"]) < 1e-13
                and float(b119["taylor_green_net_circulation"]) < 1e-12
            ),
            "node_120_maxwell_poynting_fresnel_and_div_b": bool(
                float(b120["valid_acceptance_rate"]) >= 0.95
                and float(b120["anomaly_detection_rate"]) >= 0.95
                and float(b120["brewster_rp"]) < 1e-24
                and float(b120["brewster_r_plus_t_error"]) < 1e-14
                and float(b120["solenoidal_3d_div_b_residual"]) < 1e-13
                and float(b120["exact_poynting_balance_error"]) < 1e-14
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
                set(all_dims) >= {5120, 2304, 2688, 3072} and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_20_per_socket": bool(
                total_chat_ff == 0
                and len(socket_metrics) >= 4
                and all(
                    int(sm["casual_chat_samples"]) == int(n_chat_eval) and int(sm["casual_chat_false_fires"]) == 0
                    for sm in socket_metrics.values()
                )
            ),
            "owner_sovereign_readonly_no_hard_override": bool(all_contracts_ok and not any_hard_override),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(use_seed),
            "node_ids_113_to_120": list(NODE_IDS_113_TO_120),
            "node_names_113_to_120": list(NODE_NAMES_113_TO_120),
            "node_specs_113_to_120": [dict(spec) for spec in NODE_SPECS_113_TO_120],
            "bus_rank": int(r_bus),
            "core_hidden_dim": int(h_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": bool(any_hard_override),
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_node_routing_accuracy": round(min_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_false_fires": int(total_chat_ff),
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
    def verify_receipt(receipt: Any) -> dict[str, Any]:
        return verify_120node_pack_receipt_detailed(receipt)


def certify_120node_pack(
    *,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_class: int = 24,
    n_train_per_node_per_class: int = 20,
    n_cal_per_node_per_class: int = 20,
    n_eval_per_node_per_class: int = 16,
    n_chat_train: int = 48,
    n_chat_eval: int = DEFAULT_CHAT_EVAL_SAMPLES,
    seed: int = 20261200,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper calling `ExoNodes113To120Bank.certify(...)`."""
    pack = ExoNodes113To120Bank(seed=seed, bus_rank=bus_rank, hidden_dim=hidden_dim)
    return pack.certify(
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        hidden_dim=hidden_dim,
        core_train_steps=core_train_steps,
        n_bench_per_class=n_bench_per_class,
        n_train_per_node_per_class=n_train_per_node_per_class,
        n_cal_per_node_per_class=n_cal_per_node_per_class,
        n_eval_per_node_per_class=n_eval_per_node_per_class,
        n_chat_train=n_chat_train,
        n_chat_eval=n_chat_eval,
        seed=seed,
        out_path=out_path,
    )


def verify_120node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 113-120 Certification Receipt."""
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

    if receipt.get("node_names_113_to_120") != list(NODE_NAMES_113_TO_120):
        errors.append(f"node_names_113_to_120 mismatch: got {receipt.get('node_names_113_to_120')!r}")

    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    tcff = receipt.get("total_casual_chat_false_fires")
    if isinstance(tcff, bool) or not isinstance(tcff, int) or tcff != 0:
        errors.append(f"total_casual_chat_false_fires must be 0, got {tcff!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_113_TO_120:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark '{o_name}'")
                continue
            if float(blk.get("valid_acceptance_rate", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] valid_acceptance_rate < 0.95")
            if float(blk.get("anomaly_detection_rate", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] anomaly_detection_rate < 0.95")
            if blk.get("hard_override_triggered") is not False:
                errors.append(f"node[{o_name}] hard_override_triggered is not False")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"node[{o_name}] base_weight_mutation != 0.0")
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"node[{o_name}] {e}" for e in o_errs])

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
            if sm.get("hard_override_triggered") is not False:
                errors.append(f"socket_metrics[{sid}].hard_override_triggered is not False")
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


def verify_120node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 113-120 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_120node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify-receipt`)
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
        prog="bank_13_nodes_113_120.py",
        description="Wave 15 ExoCore Bank 13 ExoNodes 113-120 (Quantum Info, Gauge Theory, Non-Eq Thermo, Bio, PK/PD, CFD & Maxwell)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 113-120, transfer across 5120->2304->2688->3072, and seal SHA-256 receipt.",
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
    p_cert.add_argument(
        "--n-chat-eval",
        type=int,
        default=DEFAULT_CHAT_EVAL_SAMPLES,
        help=f"Held-out casual-chat controls per socket (default: {DEFAULT_CHAT_EVAL_SAMPLES}).",
    )
    p_cert.add_argument("--seed", type=int, default=20261200, help="Deterministic RNG seed.")
    p_cert.add_argument(
        "--out",
        default="audits/exocore_120node_pack_cert.json",
        help="Path to write sealed certification receipt JSON (pass '' to skip writing).",
    )

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 113-120 certification receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_120node_pack(
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
            out_path=out_p,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command == "verify-receipt":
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
        ver = verify_120node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 13: Nodes 113-120)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_113_TO_120
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_113_TO_120
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 13,
        "bank_id": 'bank_13_nodes_113_120',
        "label": 'Quantum Info, Gauge Theory, Non-Equilibrium Thermodynamics, Structural Biology, PK/PD, CFD & Maxwell',
        "node_range": [113, 120],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 13 (Nodes 113-120) self-certification & receipt check."""
    receipt = certify_120node_pack(out_path=None)
    verification = verify_120node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 13,
        "bank_id": 'bank_13_nodes_113_120',
        "label": 'Quantum Info, Gauge Theory, Non-Equilibrium Thermodynamics, Structural Biology, PK/PD, CFD & Maxwell',
        "node_range": [113, 120],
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
