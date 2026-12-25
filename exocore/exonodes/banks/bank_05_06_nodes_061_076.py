#!/usr/bin/env python3
"""ExoCore Cognitive Banks 5-6: Frontier Physics, Chemistry, Topology, Complexity (61-68)
and Master Physical, Strategic, Systems, Cryptographic & SE(3) Geometry (69-76).

100% Clean-Room Pure Python Stdlib + NumPy port (ZERO heavy ML framework imports):
  - Preserves ALL 16 exact mathematical & symbolic Kernel classes (Nodes 61-76).
  - Replaces legacy tensor wrappers with pure-NumPy Kronecker + Butterfly + SwiGLU
    ExoNode projection heads (`PureNumPyExoNodeHead` & `ExoNodeBank5To6Bus`).
  - Strict Owner-Sovereign read-only telemetry contract (`base_weight_mutation == 0.0`,
    `hard_override_triggered == False`, `can_refuse == False`, `can_override_owner == False`).
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from fractions import Fraction
from functools import reduce
import hashlib
import json
import math
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from exocore.exonodes.kronecker_clifford_trunk import (
    BASE_WEIGHT_MUTATION,
    ButterflyOrthogonalMixer,
    KroneckerOperator,
    TensorTrainMicroCore,
    _json_sanitize,
    array_dict_sha256,
    owner_sovereign_telemetry_contract,
    sha256_json,
)

MODULE_NAME = "bank_05_06_nodes_061_076"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.bank_05_06_nodes_061_076.v1"
DEFAULT_SEED = 20260576

EXONODE_NAMES_61_TO_68: tuple[str, ...] = (
    "riemannian_curvature",
    "noether_symmetry",
    "stoichiometric_mass_balance",
    "kirchhoff_passivity_circuit",
    "homological_persistent_topo",
    "martingale_arbitrage_free",
    "information_bottleneck_dpi",
    "algorithmic_complexity_recurrence",
)

EXONODE_NAMES_69_TO_76: tuple[str, ...] = (
    "navier_stokes_shock",
    "nash_vcg_incentive",
    "protein_chirality_ramachandran",
    "roofline_hardware_feasibility",
    "bft_quorum_intersection",
    "pqc_finite_field_ntt",
    "deontic_norm_consistency",
    "se3_manifold_watertight",
)

EXONODE_IDS: tuple[int, ...] = tuple(range(61, 77))
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_61_TO_68 + EXONODE_NAMES_69_TO_76

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 5,
        "bank_id": "bank_05_frontier_61_to_68",
        "label": "Frontier Physics, Chemistry, Topology & Complexity Bank (61-68)",
        "module": "bank_05_06_nodes_061_076.py",
        "node_range": [61, 68],
    },
    {
        "bank_index": 6,
        "bank_id": "bank_06_master_69_to_76",
        "label": "Master Physical, Strategic, PQC & SE(3) Geometry Bank (69-76)",
        "module": "bank_05_06_nodes_061_076.py",
        "node_range": [69, 76],
    },
)

# --- RiemannianCurvatureKernel ---
class RiemannianCurvatureKernel:
    """Exact metric tensor signature, Levi-Civita curvature, and Bianchi symmetry verifier."""

    @staticmethod
    def metric_signature(g: np.ndarray, *, eig_tol: float = 1e-4) -> dict[str, Any]:
        """Classify symmetric metric signature via Sylvester's Law of Inertia."""
        g64 = np.asarray(g, dtype=np.float64)
        if g64.ndim != 2 or g64.shape[0] != g64.shape[1]:
            raise ValueError(f"Expected square metric tensor, got shape {g64.shape}")
        dim = g64.shape[0]
        sym_defect = float(np.linalg.norm(g64 - g64.T, ord="fro"))
        g_sym = 0.5 * (g64 + g64.T)
        eigs = np.linalg.eigvalsh(g_sym)
        n_neg = int(np.sum(eigs < -eig_tol))
        n_zero = int(np.sum(np.abs(eigs) <= eig_tol))
        n_pos = int(np.sum(eigs > eig_tol))
        det_g = float(np.linalg.det(g_sym))
        min_abs_eig = float(np.min(np.abs(eigs)))

        minors = [float(np.linalg.det(g_sym[: k + 1, : k + 1])) for k in range(dim)]
        is_symmetric = sym_defect <= eig_tol
        is_riemannian = is_symmetric and (n_neg == 0) and (n_zero == 0) and (n_pos == dim)
        is_lorentzian_mostly_plus = is_symmetric and (n_neg == 1) and (n_zero == 0) and (n_pos == dim - 1)
        is_lorentzian_mostly_minus = is_symmetric and (n_pos == 1) and (n_zero == 0) and (n_neg == dim - 1)
        is_degenerate = (n_zero > 0) or (not is_symmetric)

        if is_riemannian:
            signature_label = "RIEMANNIAN"
        elif is_lorentzian_mostly_plus:
            signature_label = "LORENTZIAN"
        else:
            signature_label = "DEGENERATE_OR_INVALID"

        return {
            "dim": dim,
            "eigenvalues": [float(x) for x in eigs],
            "leading_principal_minors": minors,
            "signature_tuple": (n_neg, n_zero, n_pos),
            "det_g": det_g,
            "min_abs_eig": min_abs_eig,
            "symmetry_defect": sym_defect,
            "is_riemannian": is_riemannian,
            "is_lorentzian": is_lorentzian_mostly_plus,
            "is_lorentzian_mostly_minus": is_lorentzian_mostly_minus,
            "is_degenerate": is_degenerate,
            "signature_label": signature_label,
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def christoffel_symbols(g: np.ndarray, dg: np.ndarray) -> np.ndarray:
        """Exact Levi-Civita Christoffel symbols Gamma^rho_{mu nu}.

        Args:
            g: Metric tensor g_{mu nu} of shape (d, d).
            dg: Partial derivatives d_alpha g_{mu nu} of shape (d, d, d) where axis 0 is alpha.
        """
        g64 = 0.5 * (np.asarray(g, dtype=np.float64) + np.asarray(g, dtype=np.float64).T)
        dg64 = np.asarray(dg, dtype=np.float64)
        g_inv = np.linalg.inv(g64)
        # term_{sigma, mu, nu} = d_mu g_{nu sigma} + d_nu g_{mu sigma} - d_sigma g_{mu nu}
        term = (
            np.transpose(dg64, (2, 0, 1))
            + np.transpose(dg64, (2, 1, 0))
            - dg64
        )
        return 0.5 * np.einsum("rs,smn->rmn", g_inv, term)

    @staticmethod
    def riemann_from_christoffel(
        g: np.ndarray,
        gamma: np.ndarray,
        dgamma: np.ndarray,
    ) -> dict[str, Any]:
        """Exact Riemann curvature R^rho_{sigma mu nu}, covariant R_{a b c d}, Ricci, Einstein & Kretschmann.

        Args:
            g: Metric tensor (d, d).
            gamma: Christoffel symbols Gamma^rho_{mu nu} of shape (d, d, d).
            dgamma: Partial derivatives d_alpha Gamma^rho_{mu nu} of shape (d, d, d, d), axis 0 is alpha.
        """
        g64 = 0.5 * (np.asarray(g, dtype=np.float64) + np.asarray(g, dtype=np.float64).T)
        g_inv = np.linalg.inv(g64)
        gm = np.asarray(gamma, dtype=np.float64)
        dgm = np.asarray(dgamma, dtype=np.float64)

        # R^r_{s m n} = d_m Gamma^r_{n s} - d_n Gamma^r_{m s} + Gamma^r_{m l} Gamma^l_{n s} - Gamma^r_{n l} Gamma^l_{m s}
        r_up = (
            np.einsum("mrns->rsmn", dgm)
            - np.einsum("nrms->rsmn", dgm)
            + np.einsum("rml,lns->rsmn", gm, gm)
            - np.einsum("rnl,lms->rsmn", gm, gm)
        )
        r_cov = np.einsum("ar,rsmn->asmn", g64, r_up)
        # Standard MTW/Carroll/Wald Ricci contraction over 1st and 3rd indices: R_{sigma nu} = R^rho_{sigma rho nu}
        ricci = np.einsum("rsrn->sn", r_up)
        ricci_scalar = float(np.einsum("mn,mn->", g_inv, ricci))
        einstein = ricci - 0.5 * ricci_scalar * g64
        r_contra = np.einsum("ai,bj,ck,dl,ijkl->abcd", g_inv, g_inv, g_inv, g_inv, r_cov)
        kretschmann = float(np.einsum("abcd,abcd->", r_cov, r_contra))
        return {
            "riemann_mixed": r_up,
            "riemann_covariant": r_cov,
            "ricci_tensor": ricci,
            "ricci_scalar": ricci_scalar,
            "einstein_tensor": einstein,
            "kretschmann_scalar": kretschmann,
        }

    @staticmethod
    def kulkarni_nomizu(S: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Exact Kulkarni-Nomizu product (S (x) T)_{abcd} for symmetric matrices S, T.

        Always satisfies all four algebraic Riemann symmetries & First Bianchi identity identically.
        """
        S64 = 0.5 * (np.asarray(S, dtype=np.float64) + np.asarray(S, dtype=np.float64).T)
        T64 = 0.5 * (np.asarray(T, dtype=np.float64) + np.asarray(T, dtype=np.float64).T)
        return (
            np.einsum("ac,bd->abcd", S64, T64)
            + np.einsum("bd,ac->abcd", S64, T64)
            - np.einsum("ad,bc->abcd", S64, T64)
            - np.einsum("bc,ad->abcd", S64, T64)
        )

    @classmethod
    def constant_curvature_riemann(cls, g: np.ndarray, sectional_k: float) -> np.ndarray:
        """Exact constant-sectional-curvature Riemann tensor R_{abcd} = K (g_{ac} g_{bd} - g_{ad} g_{bc})."""
        return 0.5 * float(sectional_k) * cls.kulkarni_nomizu(g, g)

    @staticmethod
    def levi_civita_4d() -> np.ndarray:
        """Exact 4D totally antisymmetric Levi-Civita tensor eps_{abcd} (pure First-Bianchi violator)."""
        eps = np.zeros((4, 4, 4, 4), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                if b == a:
                    continue
                for c in range(4):
                    if c == a or c == b:
                        continue
                    d = 6 - a - b - c
                    # Count inversions in (a, b, c, d)
                    perm = (a, b, c, d)
                    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
                    eps[a, b, c, d] = -1.0 if (inv % 2) else 1.0
        return eps

    @staticmethod
    def verify_bianchi_and_symmetries(
        R_cov: np.ndarray,
        *,
        nabla_R: np.ndarray | None = None,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify all algebraic Riemann symmetries, First Bianchi identity, and optional Second Bianchi."""
        R = np.asarray(R_cov, dtype=np.float64)
        if R.ndim != 4 or len(set(R.shape)) != 1:
            raise ValueError(f"Expected 4-tensor (d,d,d,d), got {R.shape}")
        antisym_12 = float(np.linalg.norm(R + np.transpose(R, (1, 0, 2, 3))))
        antisym_34 = float(np.linalg.norm(R + np.transpose(R, (0, 1, 3, 2))))
        pair_exchange = float(np.linalg.norm(R - np.transpose(R, (2, 3, 0, 1))))
        bianchi_tensor = R + np.transpose(R, (0, 2, 3, 1)) + np.transpose(R, (0, 3, 1, 2))
        bianchi_first_defect = float(np.linalg.norm(bianchi_tensor))
        bianchi_first_max = float(np.max(np.abs(bianchi_tensor)))

        bianchi_second_defect = 0.0
        if nabla_R is not None:
            dR = np.asarray(nabla_R, dtype=np.float64)
            # nabla_l R_{ab cd} + nabla_c R_{ab dl} + nabla_d R_{ab lc} = 0
            b2 = dR + np.transpose(dR, (3, 1, 2, 4, 0)) + np.transpose(dR, (4, 1, 2, 0, 3))
            bianchi_second_defect = float(np.linalg.norm(b2))

        total_symmetry_defect = antisym_12 + antisym_34 + pair_exchange + bianchi_first_defect + bianchi_second_defect
        is_valid = total_symmetry_defect <= tol
        return {
            "antisym_12_defect": antisym_12,
            "antisym_34_defect": antisym_34,
            "pair_exchange_defect": pair_exchange,
            "bianchi_first_defect": bianchi_first_defect,
            "bianchi_first_max": bianchi_first_max,
            "bianchi_second_defect": bianchi_second_defect,
            "total_symmetry_defect": total_symmetry_defect,
            "bianchi_valid": is_valid,
            "bianchi_tensor": bianchi_tensor,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_geometry(
        cls,
        g: np.ndarray,
        R_cov: np.ndarray,
        *,
        eig_tol: float = 1e-4,
        bianchi_tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Jointly evaluate metric signature and Riemann/Bianchi curvature symmetry invariants."""
        sig = cls.metric_signature(g, eig_tol=eig_tol)
        sym = cls.verify_bianchi_and_symmetries(R_cov, tol=bianchi_tol)
        if sig["signature_label"] == "DEGENERATE_OR_INVALID":
            regime = 2  # DEGENERATE_OR_INVALID_METRIC
        elif not sym["bianchi_valid"]:
            regime = 3  # BIANCHI_SYMMETRY_VIOLATION
        elif sig["is_riemannian"]:
            regime = 0  # RIEMANNIAN_VALID_BIANCHI
        else:
            regime = 1  # LORENTZIAN_VALID_BIANCHI
        return {
            "metric": sig,
            "bianchi": {k: v for k, v in sym.items() if k != "bianchi_tensor"},
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    # 12 canonical index quadruples sampling all independent Bianchi cyclic combinations in 4D
    BIANCHI_PROBE_INDICES: tuple[tuple[int, int, int, int], ...] = (
        (0, 1, 2, 3),
        (1, 0, 2, 3),
        (2, 0, 1, 3),
        (3, 0, 1, 2),
        (0, 1, 1, 2),
        (0, 2, 2, 3),
        (1, 2, 2, 3),
        (0, 3, 1, 2),
        (1, 3, 0, 2),
        (2, 3, 0, 1),
        (0, 0, 1, 2),
        (1, 1, 2, 3),
    )

    @classmethod
    def featurize(cls, g: np.ndarray, R_cov: np.ndarray) -> np.ndarray:
        """Build 48-D geometric observable feature vector for 4D metric + Riemann curvature tensor."""
        g64 = np.asarray(g, dtype=np.float64)
        R64 = np.asarray(R_cov, dtype=np.float64)
        sig = cls.metric_signature(g64)
        sym = cls.verify_bianchi_and_symmetries(R64)
        eigs = np.array(sig["eigenvalues"], dtype=np.float64)
        minors = np.arcsinh(np.array(sig["leading_principal_minors"], dtype=np.float64))
        b_tensor = sym["bianchi_tensor"]
        b_samples = np.array([b_tensor[idx] for idx in cls.BIANCHI_PROBE_INDICES], dtype=np.float64)
        r_norm = float(np.linalg.norm(R64))

        metric_stats = np.array(
            [
                sig["symmetry_defect"],
                eigs[0],
                eigs[1],
                eigs[0] * eigs[1],
                math.copysign(math.log1p(abs(sig["det_g"])), sig["det_g"]),
                sig["min_abs_eig"],
            ],
            dtype=np.float64,
        )
        sym_stats = np.array(
            [
                sym["antisym_12_defect"],
                sym["antisym_34_defect"],
                sym["pair_exchange_defect"],
                sym["bianchi_first_defect"],
                sym["bianchi_first_max"],
                min(r_norm, 10.0) / 10.0,
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                np.clip(g64.reshape(-1), -5.0, 5.0).astype(np.float32),          # 16
                np.clip(eigs, -5.0, 5.0).astype(np.float32),                     # 4
                np.clip(minors, -5.0, 5.0).astype(np.float32),                   # 4
                np.clip(metric_stats, -5.0, 5.0).astype(np.float32),             # 6
                np.clip(sym_stats, -5.0, 5.0).astype(np.float32),                # 6
                np.clip(b_samples, -5.0, 5.0).astype(np.float32),                # 12
            ],
            axis=0,
        )  # 48

# --- NoetherSymmetryKernel ---
class NoetherSymmetryKernel:
    """Exact Noether conservation-law verifier across dynamical & charge-continuity trajectories."""

    @staticmethod
    def simulate_two_body_harmonic(
        r1_0: np.ndarray,
        r2_0: np.ndarray,
        v1_0: np.ndarray,
        v2_0: np.ndarray,
        *,
        m1: float = 1.0,
        m2: float = 1.5,
        k_spring: float = 1.2,
        n_steps: int = 8,
        dt: float = 0.25,
        k_drift_rate: float = 0.0,
        external_force: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Simulate 2D isolated two-body central-force trajectory (exact analytic or symplectic Verlet).

        - When `k_drift_rate == 0` and `external_force is None`: exact analytic solution conserves
          Energy E, Linear Momentum P, and Angular Momentum L_z to machine precision (~1e-14).
        - When `k_drift_rate != 0` and `external_force is None`: explicit time dependence V(r, t)
          breaks time-translation symmetry (Energy drifts), while spatial translation (P) and
          rotational SO(2) symmetry (L_z) remain EXACTLY conserved to machine precision!
        - When `external_force is not None`: breaks spatial translation symmetry -> P and L_z drift!
        """
        r1 = np.asarray(r1_0, dtype=np.float64).copy()
        r2 = np.asarray(r2_0, dtype=np.float64).copy()
        v1 = np.asarray(v1_0, dtype=np.float64).copy()
        v2 = np.asarray(v2_0, dtype=np.float64).copy()
        M = m1 + m2
        mu = (m1 * m2) / M

        pos = np.zeros((n_steps, 2, 2), dtype=np.float64)
        vel = np.zeros((n_steps, 2, 2), dtype=np.float64)
        pot = np.zeros((n_steps,), dtype=np.float64)

        if k_drift_rate == 0.0 and external_force is None:
            R0 = (m1 * r1 + m2 * r2) / M
            V0 = (m1 * v1 + m2 * v2) / M
            d0 = r1 - r2
            dv0 = v1 - v2
            omega = math.sqrt(k_spring / mu)
            for s in range(n_steps):
                t = s * dt
                R_t = R0 + V0 * t
                d_t = d0 * math.cos(omega * t) + (dv0 / omega) * math.sin(omega * t)
                dv_t = -omega * d0 * math.sin(omega * t) + dv0 * math.cos(omega * t)
                pos[s, 0] = R_t + (m2 / M) * d_t
                pos[s, 1] = R_t - (m1 / M) * d_t
                vel[s, 0] = V0 + (m2 / M) * dv_t
                vel[s, 1] = V0 - (m1 / M) * dv_t
                pot[s] = 0.5 * k_spring * float(np.dot(d_t, d_t))
        else:
            f_ext = np.zeros(2, dtype=np.float64) if external_force is None else np.asarray(external_force, dtype=np.float64)
            substeps = 16
            h = dt / substeps

            def accel(p1: np.ndarray, p2: np.ndarray, t_cur: float) -> tuple[np.ndarray, np.ndarray, float]:
                kt = max(0.05, k_spring * (1.0 + k_drift_rate * t_cur))
                diff = p1 - p2
                f12 = -kt * diff
                a1 = (f12 + f_ext) / m1
                a2 = (-f12) / m2
                return a1, a2, kt

            t_now = 0.0
            for s in range(n_steps):
                pos[s, 0], pos[s, 1] = r1, r2
                vel[s, 0], vel[s, 1] = v1, v2
                kt_now = max(0.05, k_spring * (1.0 + k_drift_rate * t_now))
                pot[s] = 0.5 * kt_now * float(np.dot(r1 - r2, r1 - r2))
                if s == n_steps - 1:
                    break
                for _ in range(substeps):
                    a1, a2, _ = accel(r1, r2, t_now)
                    r1 = r1 + v1 * h + 0.5 * a1 * h * h
                    r2 = r2 + v2 * h + 0.5 * a2 * h * h
                    t_now += h
                    a1_n, a2_n, _ = accel(r1, r2, t_now)
                    v1 = v1 + 0.5 * (a1 + a1_n) * h
                    v2 = v2 + 0.5 * (a2 + a2_n) * h

        return {
            "positions": pos,
            "velocities": vel,
            "masses": np.array([m1, m2], dtype=np.float64),
            "potential_energies": pot,
        }

    @staticmethod
    def verify_mechanical_invariants(
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        potential_energies: np.ndarray,
        *,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify exact conservation of Energy E, Linear Momentum P, and Angular Momentum L."""
        pos = np.asarray(positions, dtype=np.float64)     # (T, N, dim)
        vel = np.asarray(velocities, dtype=np.float64)    # (T, N, dim)
        m = np.asarray(masses, dtype=np.float64)          # (N,)
        pot = np.asarray(potential_energies, dtype=np.float64)  # (T,)

        ke = 0.5 * np.einsum("n,tnd->t", m, vel * vel)
        energies = ke + pot
        momenta = np.einsum("n,tnd->td", m, vel)  # (T, dim)

        if pos.shape[-1] == 2:
            ang_mom = np.einsum("n,tn->t", m, pos[:, :, 0] * vel[:, :, 1] - pos[:, :, 1] * vel[:, :, 0])
            ang_drift = float(np.max(np.abs(ang_mom - ang_mom[0])))
        else:
            cross = np.cross(pos, vel)
            ang_mom = np.einsum("n,tnd->td", m, cross)
            ang_drift = float(np.max(np.linalg.norm(ang_mom - ang_mom[0], axis=-1)))

        e_scale = max(abs(float(energies[0])), 1.0)
        energy_abs_drift = float(np.max(np.abs(energies - energies[0])))
        energy_rel_drift = energy_abs_drift / e_scale
        momentum_drift = float(np.max(np.linalg.norm(momenta - momenta[0], axis=-1)))

        return {
            "energies": energies,
            "momenta": momenta,
            "angular_momenta": ang_mom,
            "energy_abs_drift": energy_abs_drift,
            "energy_rel_drift": energy_rel_drift,
            "momentum_drift": momentum_drift,
            "angular_momentum_drift": ang_drift,
            "energy_conserved": energy_rel_drift <= tol,
            "momentum_conserved": momentum_drift <= tol,
            "angular_momentum_conserved": ang_drift <= tol,
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def verify_charge_continuity(
        rho_traj: np.ndarray,
        flux_traj: np.ndarray,
        *,
        dt: float = 1.0,
        dx: float = 1.0,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify discrete U(1) local continuity (rho^{t+1} - rho^t)/dt + (J_{i+1/2} - J_{i-1/2})/dx = 0."""
        rho = np.asarray(rho_traj, dtype=np.float64)    # (T, L)
        flux = np.asarray(flux_traj, dtype=np.float64)  # (T - 1, L) where flux[t, i] is J_{i+1/2}^t
        d_rho = (rho[1:] - rho[:-1]) / float(dt)
        div_j = (flux - np.roll(flux, 1, axis=1)) / float(dx)
        local_residuals = d_rho + div_j  # (T - 1, L)
        step_max_residuals = np.max(np.abs(local_residuals), axis=1)
        local_defect = float(np.max(step_max_residuals))
        total_charge = np.sum(rho, axis=1) * float(dx)
        global_charge_drift = float(np.max(np.abs(total_charge - total_charge[0])))
        return {
            "total_charge": total_charge,
            "step_max_residuals": step_max_residuals,
            "local_continuity_defect": local_defect,
            "global_charge_drift": global_charge_drift,
            "charge_conserved": (local_defect <= tol) and (global_charge_drift <= tol),
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_noether_trajectory(
        cls,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        potential_energies: np.ndarray,
        rho_traj: np.ndarray,
        flux_traj: np.ndarray,
        *,
        tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Jointly evaluate mechanical (E, P, L) and U(1) charge continuity conservation invariants."""
        mech = cls.verify_mechanical_invariants(positions, velocities, masses, potential_energies, tol=tol)
        chg = cls.verify_charge_continuity(rho_traj, flux_traj, tol=tol)
        mom_chg_defect = max(mech["momentum_drift"], mech["angular_momentum_drift"], chg["local_continuity_defect"], chg["global_charge_drift"])

        if mech["energy_conserved"] and mech["momentum_conserved"] and mech["angular_momentum_conserved"] and chg["charge_conserved"]:
            regime = 0  # NOETHER_CONSERVED
        elif (not mech["energy_conserved"]) and mech["momentum_conserved"] and mech["angular_momentum_conserved"] and chg["charge_conserved"]:
            regime = 1  # ENERGY_SYMMETRY_BROKEN
        else:
            regime = 2  # MOMENTUM_OR_CHARGE_VIOLATION

        return {
            "energy_rel_drift": mech["energy_rel_drift"],
            "momentum_drift": mech["momentum_drift"],
            "angular_momentum_drift": mech["angular_momentum_drift"],
            "local_continuity_defect": chg["local_continuity_defect"],
            "global_charge_drift": chg["global_charge_drift"],
            "momentum_charge_defect": mom_chg_defect,
            "all_conserved": regime == 0,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        potential_energies: np.ndarray,
        rho_traj: np.ndarray,
        flux_traj: np.ndarray,
    ) -> np.ndarray:
        """Build 48-D dynamical conservation-law feature vector across T=8 steps."""
        mech = cls.verify_mechanical_invariants(positions, velocities, masses, potential_energies)
        chg = cls.verify_charge_continuity(rho_traj, flux_traj)
        E = mech["energies"]
        e_scale = max(abs(float(E[0])), 1.0)
        dE = (E - E[0]) / e_scale                       # 8
        P = mech["momenta"]
        dPx = P[:, 0] - P[0, 0]                         # 8
        dPy = P[:, 1] - P[0, 1]                         # 8
        L = mech["angular_momenta"]
        dL = L - L[0]                                   # 8
        Q = chg["total_charge"]
        dQ = Q - Q[0]                                   # 8
        cont = chg["step_max_residuals"]                # 7
        e0_log = np.array([math.log1p(abs(float(E[0])))], dtype=np.float64)  # 1
        return np.concatenate(
            [
                np.clip(dE, -5.0, 5.0).astype(np.float32),
                np.clip(dPx, -5.0, 5.0).astype(np.float32),
                np.clip(dPy, -5.0, 5.0).astype(np.float32),
                np.clip(dL, -5.0, 5.0).astype(np.float32),
                np.clip(dQ, -5.0, 5.0).astype(np.float32),
                np.clip(cont, -5.0, 5.0).astype(np.float32),
                np.clip(e0_log, -5.0, 5.0).astype(np.float32),
            ],
            axis=0,
        )  # 48

# --- StoichiometricMassBalanceKernel ---
class StoichiometricMassBalanceKernel:
    """Exact elemental atom, nuclear (Z, A), and electric charge conservation verifier."""

    _TOKEN_RE = re.compile(r"([A-Z][a-z]?|\(|\)|\d+)")

    @classmethod
    def parse_formula(cls, formula: str) -> tuple[dict[str, int], int]:
        """Parse chemical formula with optional parentheses and ionic charge (e.g., 'Cr2O7^2-', 'Fe^3+', 'Ca(OH)2')."""
        s = formula.strip()
        charge = 0
        if "^" in s:
            body, chg_str = s.split("^", 1)
            chg_str = chg_str.strip()
            if chg_str in ("+", "-"):
                charge = 1 if chg_str == "+" else -1
            elif chg_str.endswith("+"):
                charge = int(chg_str[:-1])
            elif chg_str.endswith("-"):
                charge = -int(chg_str[:-1])
            elif chg_str.startswith("+") or chg_str.startswith("-"):
                charge = int(chg_str)
            else:
                raise ValueError(f"Invalid ionic charge specification in formula: {formula}")
        else:
            body = s

        # Pure electron symbol e^-
        if body == "e":
            return {}, charge if charge != 0 else -1

        tokens = cls._TOKEN_RE.findall(body)
        if "".join(tokens) != body:
            raise ValueError(f"Unparseable formula token in: {formula}")

        stack: list[dict[str, int]] = [{}]
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "(":
                stack.append({})
                idx += 1
            elif tok == ")":
                if len(stack) == 1:
                    raise ValueError(f"Unmatched ')' in formula: {formula}")
                group = stack.pop()
                mult = 1
                if idx + 1 < len(tokens) and tokens[idx + 1].isdigit():
                    mult = int(tokens[idx + 1])
                    idx += 1
                for el, cnt in group.items():
                    stack[-1][el] = stack[-1].get(el, 0) + cnt * mult
                idx += 1
            elif tok[0].isalpha():
                mult = 1
                if idx + 1 < len(tokens) and tokens[idx + 1].isdigit():
                    mult = int(tokens[idx + 1])
                    idx += 1
                stack[-1][tok] = stack[-1].get(tok, 0) + mult
                idx += 1
            else:
                raise ValueError(f"Unexpected numeric token in formula: {formula}")
        if len(stack) != 1:
            raise ValueError(f"Unclosed '(' in formula: {formula}")
        return stack[0], charge

    @staticmethod
    def verify_stoichiometry(
        elem_matrix: np.ndarray,
        charges: np.ndarray,
        stoich_vec: np.ndarray,
        *,
        tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Verify exact elemental atom conservation (A_elem @ nu == 0) and charge conservation (q @ nu == 0)."""
        A = np.asarray(elem_matrix, dtype=np.float64)
        q = np.asarray(charges, dtype=np.float64).reshape(-1)
        nu = np.asarray(stoich_vec, dtype=np.float64).reshape(-1)
        if A.ndim != 2 or A.shape[1] != nu.shape[0] or q.shape[0] != nu.shape[0]:
            raise ValueError(f"Shape mismatch: elem_matrix={A.shape}, charges={q.shape}, stoich_vec={nu.shape}")

        atom_res = A @ nu
        atom_l1 = float(np.sum(np.abs(atom_res)))
        charge_res = float(np.dot(q, nu))
        has_reactants = bool(np.any(nu < -tol))
        has_products = bool(np.any(nu > tol))
        is_nontrivial = has_reactants and has_products
        atoms_balanced = atom_l1 <= tol
        charge_balanced = abs(charge_res) <= tol

        if is_nontrivial and atoms_balanced and charge_balanced:
            regime = 0  # BALANCED_MASS_AND_CHARGE
        elif (not is_nontrivial) or (not atoms_balanced):
            regime = 1  # ATOM_IMBALANCE_VIOLATION
        else:
            regime = 2  # CHARGE_IMBALANCE_ONLY

        return {
            "atom_residual_vec": [float(x) for x in atom_res],
            "atom_l1_defect": atom_l1,
            "charge_residual": charge_res,
            "abs_charge_defect": abs(charge_res),
            "is_nontrivial": is_nontrivial,
            "atoms_balanced": atoms_balanced,
            "charge_balanced": charge_balanced,
            "is_balanced": regime == 0,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def verify_chemical_equation(
        cls,
        reactants: Sequence[tuple[float, str]],
        products: Sequence[tuple[float, str]],
        *,
        tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Verify elemental atom and net electric charge balance for a parsed chemical equation."""
        parsed: list[tuple[float, dict[str, int], int]] = []
        elements: set[str] = set()
        for coeff, formula in reactants:
            atoms, chg = cls.parse_formula(formula)
            elements.update(atoms.keys())
            parsed.append((-float(coeff), atoms, chg))
        for coeff, formula in products:
            atoms, chg = cls.parse_formula(formula)
            elements.update(atoms.keys())
            parsed.append((float(coeff), atoms, chg))

        el_list = sorted(elements)
        A = np.zeros((max(1, len(el_list)), len(parsed)), dtype=np.float64)
        q = np.zeros((len(parsed),), dtype=np.float64)
        nu = np.zeros((len(parsed),), dtype=np.float64)
        for j, (signed_c, atoms, chg) in enumerate(parsed):
            nu[j] = signed_c
            q[j] = float(chg)
            for r, el in enumerate(el_list):
                A[r, j] = float(atoms.get(el, 0))
        res = cls.verify_stoichiometry(A, q, nu, tol=tol)
        res["elements"] = el_list
        return res

    @classmethod
    def verify_nuclear_reaction(
        cls,
        reactants: Sequence[tuple[int, int, int]],
        products: Sequence[tuple[int, int, int]],
    ) -> dict[str, Any]:
        """Verify nuclear reaction conservation of nucleon number A and charge/atomic number Z.

        Each tuple is `(coeff, Z_charge, A_nucleon)`.
        """
        n_r = len(reactants)
        n_p = len(products)
        A_mat = np.zeros((1, n_r + n_p), dtype=np.float64)
        q_vec = np.zeros((n_r + n_p,), dtype=np.float64)
        nu = np.zeros((n_r + n_p,), dtype=np.float64)
        for j, (c, z, a_num) in enumerate(reactants):
            nu[j] = -float(c)
            q_vec[j] = float(z)
            A_mat[0, j] = float(a_num)
        for k, (c, z, a_num) in enumerate(products):
            idx = n_r + k
            nu[idx] = float(c)
            q_vec[idx] = float(z)
            A_mat[0, idx] = float(a_num)
        res = cls.verify_stoichiometry(A_mat, q_vec, nu, tol=1e-12)
        res["nucleon_defect"] = res["atom_l1_defect"]
        res["atomic_number_defect"] = res["abs_charge_defect"]
        return res

    @staticmethod
    def solve_exact_nullspace_integer(elem_matrix: np.ndarray, charges: np.ndarray) -> list[list[int]]:
        """Exact Gaussian elimination over Q returning minimal integer nullspace basis of [A_elem; q^T]."""
        A_full = np.vstack([np.asarray(elem_matrix, dtype=np.int64), np.asarray(charges, dtype=np.int64).reshape(1, -1)])
        m, n = A_full.shape
        M = [[Fraction(int(A_full[r, c])) for c in range(n)] for r in range(m)]

        pivot_cols: list[int] = []
        row = 0
        for col in range(n):
            if row >= m:
                break
            piv = None
            for r in range(row, m):
                if M[r][col] != 0:
                    piv = r
                    break
            if piv is None:
                continue
            M[row], M[piv] = M[piv], M[row]
            pv = M[row][col]
            M[row] = [x / pv for x in M[row]]
            for r in range(m):
                if r != row and M[r][col] != 0:
                    fac = M[r][col]
                    M[r] = [M[r][c] - fac * M[row][c] for c in range(n)]
            pivot_cols.append(col)
            row += 1

        free_cols = [c for c in range(n) if c not in pivot_cols]
        basis: list[list[int]] = []
        for fc in free_cols:
            vec = [Fraction(0)] * n
            vec[fc] = Fraction(1)
            for r, pc in enumerate(pivot_cols):
                vec[pc] = -M[r][fc]
            lcm_den = reduce(lambda a, b: a * b // math.gcd(a, b), [x.denominator for x in vec], 1)
            ints = [int(x * lcm_den) for x in vec]
            g_all = reduce(math.gcd, [abs(x) for x in ints if x != 0], 0)
            if g_all > 1:
                ints = [x // g_all for x in ints]
            # Orient first nonzero entry negative (reactant convention) if mixed signs exist
            first_nz = next((x for x in ints if x != 0), 1)
            if first_nz > 0:
                ints = [-x for x in ints]
            basis.append(ints)
        return basis

    @staticmethod
    def featurize(elem_matrix: np.ndarray, charges: np.ndarray, stoich_vec: np.ndarray) -> np.ndarray:
        """Build 48-D feature vector for 5-element + charge x 6-species reaction system."""
        A = np.asarray(elem_matrix, dtype=np.float64)   # (5, 6)
        q = np.asarray(charges, dtype=np.float64).reshape(6)
        nu = np.asarray(stoich_vec, dtype=np.float64).reshape(6)
        atom_res = A @ nu                               # (5,)
        chg_res = np.array([float(np.dot(q, nu))], dtype=np.float64)  # (1,)
        return np.concatenate(
            [
                np.clip(A.reshape(-1) / 4.0, -3.0, 3.0).astype(np.float32),     # 30
                np.clip(q / 3.0, -3.0, 3.0).astype(np.float32),                 # 6
                np.clip(nu / 4.0, -3.0, 3.0).astype(np.float32),                # 6
                np.clip(atom_res / 2.0, -5.0, 5.0).astype(np.float32),          # 5
                np.clip(chg_res / 2.0, -5.0, 5.0).astype(np.float32),           # 1
            ],
            axis=0,
        )  # 48

# --- KirchhoffPassivityKernel ---
class KirchhoffPassivityKernel:
    """Exact Kirchhoff (KCL/KVL), Tellegen power-orthogonality, and passive-network verifier."""

    # Canonical K4 complete graph (4 nodes, node 3 = ground, 6 oriented branches):
    # e0: 0->1, e1: 1->2, e2: 2->0, e3: 0->3, e4: 1->3, e5: 2->3
    K4_INCIDENCE: np.ndarray = np.array(
        [
            [1.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Fundamental loop matrix B_f for spanning tree {e3, e4, e5} and chords {e0, e1, e2}: A @ B_f^T == 0
    K4_FUNDAMENTAL_LOOPS: np.ndarray = np.array(
        [
            [1.0, 0.0, 0.0, -1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, -1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )

    @staticmethod
    def solve_dc_network(
        incidence_A: np.ndarray,
        conductances: np.ndarray,
        branch_source_currents: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Exact DC nodal solver for lumped circuit with parallel branch conductances and current sources.

        Passive sign convention: branch current `i_k = g_k * v_k - i_src_k`, where positive `i_src_k`
        pushes current from tail -> head (supplying power when `v_k > 0`).
        Satisfies KCL (`A i = 0`), KVL (`v = A^T u`), and Tellegen (`v^T i = 0`) to machine precision.
        """
        A = np.asarray(incidence_A, dtype=np.float64)
        g = np.asarray(conductances, dtype=np.float64).reshape(-1)
        i_src = np.asarray(branch_source_currents, dtype=np.float64).reshape(-1)
        Y_node = A @ np.diag(g) @ A.T
        rhs = A @ i_src
        u = np.linalg.solve(Y_node, rhs)
        v = A.T @ u
        i_branch = g * v - i_src
        return {"node_voltages": u, "branch_voltages": v, "branch_currents": i_branch}

    @staticmethod
    def verify_circuit(
        incidence_A: np.ndarray,
        branch_voltages: np.ndarray,
        branch_currents: np.ndarray,
        passive_mask: Sequence[bool] | np.ndarray,
        *,
        loop_matrix: np.ndarray | None = None,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify KCL, KVL, Tellegen's theorem (v^T i == 0), and passive-branch power dissipation."""
        A = np.asarray(incidence_A, dtype=np.float64)
        v = np.asarray(branch_voltages, dtype=np.float64).reshape(-1)
        i = np.asarray(branch_currents, dtype=np.float64).reshape(-1)
        pmask = np.asarray(passive_mask, dtype=bool).reshape(-1)

        kcl_vec = A @ i
        kcl_defect = float(np.linalg.norm(kcl_vec))

        # Exact KVL residual: orthogonal projection distance from im(A^T)
        u_ls, *_ = np.linalg.lstsq(A.T, v, rcond=None)
        kvl_proj_defect = float(np.linalg.norm(v - A.T @ u_ls))
        if loop_matrix is not None:
            B_f = np.asarray(loop_matrix, dtype=np.float64)
            kvl_loop_vec = B_f @ v
            kvl_defect = max(kvl_proj_defect, float(np.linalg.norm(kvl_loop_vec)))
        else:
            kvl_loop_vec = np.zeros(0, dtype=np.float64)
            kvl_defect = kvl_proj_defect

        branch_powers = v * i
        tellegen_sum = float(np.dot(v, i))
        passive_powers = branch_powers[pmask]
        active_powers = branch_powers[~pmask]
        passive_neg_violations = np.maximum(0.0, -passive_powers)
        passivity_defect = float(np.sum(passive_neg_violations))
        power_dissipated = float(np.sum(np.maximum(0.0, passive_powers)))
        power_supplied = float(-np.sum(active_powers))

        kcl_ok = kcl_defect <= tol
        kvl_ok = kvl_defect <= tol
        tellegen_ok = abs(tellegen_sum) <= tol
        passive_ok = passivity_defect <= tol

        if kcl_ok and kvl_ok and tellegen_ok and passive_ok:
            regime = 0  # KCL_KVL_PASSIVE_BALANCED
        elif (not kcl_ok) or (not kvl_ok) or (not tellegen_ok):
            regime = 1  # KIRCHHOFF_KCL_OR_KVL_VIOLATION
        else:
            regime = 2  # PASSIVITY_VIOLATION_ACTIVE_LEAK

        return {
            "kcl_residual_vec": [float(x) for x in kcl_vec],
            "kcl_defect": kcl_defect,
            "kvl_loop_vec": [float(x) for x in kvl_loop_vec],
            "kvl_defect": kvl_defect,
            "tellegen_power_sum": tellegen_sum,
            "passivity_defect": passivity_defect,
            "power_dissipated": power_dissipated,
            "power_supplied": power_supplied,
            "branch_powers": [float(x) for x in branch_powers],
            "kcl_ok": kcl_ok,
            "kvl_ok": kvl_ok,
            "tellegen_ok": tellegen_ok,
            "passive_ok": passive_ok,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(cls, v: np.ndarray, i: np.ndarray, *, incidence_A: np.ndarray | None = None) -> np.ndarray:
        """Build 48-D lumped-network observable vector for canonical 4-node, 6-branch K4 topology."""
        A = cls.K4_INCIDENCE if incidence_A is None else np.asarray(incidence_A, dtype=np.float64)
        B_f = cls.K4_FUNDAMENTAL_LOOPS
        v64 = np.asarray(v, dtype=np.float64).reshape(6)
        i64 = np.asarray(i, dtype=np.float64).reshape(6)
        p = v64 * i64
        kcl = A @ i64
        kvl = B_f @ v64
        neg_pass = np.maximum(0.0, -p[:5])
        tel = np.array([float(np.dot(v64, i64))], dtype=np.float64)
        return np.concatenate(
            [
                np.clip(v64 / 3.0, -4.0, 4.0).astype(np.float32),               # 6
                np.clip(i64 / 3.0, -4.0, 4.0).astype(np.float32),               # 6
                np.clip(p / 4.0, -4.0, 4.0).astype(np.float32),                 # 6
                np.clip(kcl, -4.0, 4.0).astype(np.float32),                     # 3
                np.clip(kvl, -4.0, 4.0).astype(np.float32),                     # 3
                np.clip(neg_pass, -4.0, 4.0).astype(np.float32),                # 5
                A.reshape(-1).astype(np.float32),                               # 18
                np.clip(tel / 4.0, -4.0, 4.0).astype(np.float32),               # 1
            ],
            axis=0,
        )  # 48

# --- HomologicalPersistentTopoKernel ---
class HomologicalPersistentTopoKernel:
    """Exact F_2 simplicial homology (beta_0, beta_1, beta_2), Euler characteristic & VR persistence."""

    ALL_EDGES_6: tuple[tuple[int, int], ...] = tuple(
        (u, v) for u in range(6) for v in range(u + 1, 6)
    )  # 15 edges
    ALL_TRIANGLES_6: tuple[tuple[int, int, int], ...] = tuple(
        (u, v, w) for u in range(6) for v in range(u + 1, 6) for w in range(v + 1, 6)
    )  # 20 triangles

    @staticmethod
    def _gf2_rank(mat: np.ndarray) -> int:
        """Exact matrix rank over F_2 via binary Gaussian elimination."""
        if mat.size == 0:
            return 0
        M = (np.asarray(mat, dtype=np.uint8) & 1).copy()
        rows, cols = M.shape
        rank = 0
        for c in range(cols):
            if rank >= rows:
                break
            piv = None
            for r in range(rank, rows):
                if M[r, c]:
                    piv = r
                    break
            if piv is None:
                continue
            if piv != rank:
                M[[rank, piv]] = M[[piv, rank]]
            for r in range(rank + 1, rows):
                if M[r, c]:
                    M[r] ^= M[rank]
            rank += 1
        return rank

    @classmethod
    def boundary_matrices(
        cls,
        n_vertices: int,
        edges: Sequence[tuple[int, int]],
        triangles: Sequence[tuple[int, int, int]] = (),
    ) -> dict[str, Any]:
        """Construct exact F_2 and integer-oriented boundary operators d1, d2 (checking d1 @ d2 == 0)."""
        norm_edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
        edge_to_idx = {e: idx for idx, e in enumerate(norm_edges)}
        norm_tris: list[tuple[int, int, int]] = []
        for tri in triangles:
            a, b, c = sorted(tri)
            if len({a, b, c}) == 3 and (a, b) in edge_to_idx and (b, c) in edge_to_idx and (a, c) in edge_to_idx:
                norm_tris.append((a, b, c))
        norm_tris = sorted(set(norm_tris))

        n_v, n_e, n_f = int(n_vertices), len(norm_edges), len(norm_tris)
        d1_f2 = np.zeros((n_v, n_e), dtype=np.uint8)
        d1_z = np.zeros((n_v, n_e), dtype=np.float64)
        for j, (u, v) in enumerate(norm_edges):
            d1_f2[u, j] = 1
            d1_f2[v, j] = 1
            d1_z[u, j] = -1.0
            d1_z[v, j] = 1.0

        d2_f2 = np.zeros((n_e, n_f), dtype=np.uint8)
        d2_z = np.zeros((n_e, n_f), dtype=np.float64)
        for k, (a, b, c) in enumerate(norm_tris):
            e_ab = edge_to_idx[(a, b)]
            e_bc = edge_to_idx[(b, c)]
            e_ac = edge_to_idx[(a, c)]
            d2_f2[e_ab, k] = 1
            d2_f2[e_bc, k] = 1
            d2_f2[e_ac, k] = 1
            # Oriented boundary d(a,b,c) = (b,c) - (a,c) + (a,b)
            d2_z[e_bc, k] = 1.0
            d2_z[e_ac, k] = -1.0
            d2_z[e_ab, k] = 1.0

        chain_defect_f2 = int(np.sum((d1_f2.astype(np.int64) @ d2_f2.astype(np.int64)) & 1)) if n_f > 0 else 0
        chain_defect_z = float(np.linalg.norm(d1_z @ d2_z)) if n_f > 0 else 0.0
        return {
            "n_v": n_v,
            "edges": norm_edges,
            "triangles": norm_tris,
            "d1_f2": d1_f2,
            "d2_f2": d2_f2,
            "d1_z": d1_z,
            "d2_z": d2_z,
            "chain_defect_f2": chain_defect_f2,
            "chain_defect_z": chain_defect_z,
        }

    @classmethod
    def compute_homology(
        cls,
        n_vertices: int,
        edges: Sequence[tuple[int, int]],
        triangles: Sequence[tuple[int, int, int]] = (),
    ) -> dict[str, Any]:
        """Compute exact Betti numbers (beta_0, beta_1, beta_2), Euler characteristic, and Hodge Laplacians."""
        bm = cls.boundary_matrices(n_vertices, edges, triangles)
        n_v = bm["n_v"]
        n_e = len(bm["edges"])
        n_f = len(bm["triangles"])

        rank_d1 = cls._gf2_rank(bm["d1_f2"])
        rank_d2 = cls._gf2_rank(bm["d2_f2"])
        beta_0 = n_v - rank_d1
        beta_1 = n_e - rank_d1 - rank_d2
        beta_2 = n_f - rank_d2

        euler_simplicial = n_v - n_e + n_f
        euler_betti = beta_0 - beta_1 + beta_2

        L0 = bm["d1_z"] @ bm["d1_z"].T
        L1 = (bm["d1_z"].T @ bm["d1_z"] + bm["d2_z"] @ bm["d2_z"].T) if n_e > 0 else np.zeros((0, 0), dtype=np.float64)
        eigs_L0 = np.linalg.eigvalsh(L0) if n_v > 0 else np.zeros(0, dtype=np.float64)
        eigs_L1 = np.linalg.eigvalsh(L1) if n_e > 0 else np.zeros(0, dtype=np.float64)

        if beta_0 >= 2:
            regime = 2  # DISCONNECTED_COMPLEX
        elif beta_1 >= 1:
            regime = 1  # CONNECTED_WITH_CYCLES
        else:
            regime = 0  # SIMPLY_CONNECTED_COMPLEX

        return {
            "V": n_v,
            "E": n_e,
            "F": n_f,
            "rank_d1": rank_d1,
            "rank_d2": rank_d2,
            "beta_0": int(beta_0),
            "beta_1": int(beta_1),
            "beta_2": int(beta_2),
            "euler_characteristic": int(euler_simplicial),
            "euler_poincare_match": (euler_simplicial == euler_betti),
            "chain_complex_exact": (bm["chain_defect_f2"] == 0) and (bm["chain_defect_z"] < 1e-12),
            "eigs_L0": [float(max(0.0, x)) for x in eigs_L0],
            "eigs_L1": [float(max(0.0, x)) for x in eigs_L1],
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def vietoris_rips_persistence(
        dist_matrix: np.ndarray,
        *,
        max_radius: float = math.inf,
    ) -> dict[str, Any]:
        """Exact 0D & 1D Vietoris-Rips persistent homology over F_2 via standard column reduction."""
        D = np.asarray(dist_matrix, dtype=np.float64)
        n = D.shape[0]
        simplices: list[tuple[float, int, tuple[int, ...]]] = []
        for u in range(n):
            simplices.append((0.0, 0, (u,)))
        for u in range(n):
            for v in range(u + 1, n):
                if D[u, v] <= max_radius:
                    simplices.append((float(D[u, v]), 1, (u, v)))
        for u in range(n):
            for v in range(u + 1, n):
                for w in range(v + 1, n):
                    rad = float(max(D[u, v], D[v, w], D[u, w]))
                    if rad <= max_radius:
                        simplices.append((rad, 2, (u, v, w)))

        simplices.sort(key=lambda item: (item[0], item[1], item[2]))
        simplex_to_idx = {s[2]: idx for idx, s in enumerate(simplices)}

        # Build sparse boundary column sets over F_2
        cols: list[set[int]] = []
        for _, dim, tup in simplices:
            if dim == 0:
                cols.append(set())
            elif dim == 1:
                u, v = tup
                cols.append({simplex_to_idx[(u,)], simplex_to_idx[(v,)]})
            else:
                a, b, c = tup
                cols.append({simplex_to_idx[(a, b)], simplex_to_idx[(b, c)], simplex_to_idx[(a, c)]})

        pivot_to_col: dict[int, int] = {}
        paired: set[int] = set()
        h0_pairs: list[tuple[float, float]] = []
        h1_pairs: list[tuple[float, float]] = []

        for j in range(len(simplices)):
            col = cols[j]
            while col:
                low = max(col)
                if low in pivot_to_col:
                    col ^= cols[pivot_to_col[low]]
                else:
                    pivot_to_col[low] = j
                    paired.add(low)
                    paired.add(j)
                    birth_val, birth_dim, _ = simplices[low]
                    death_val, _, _ = simplices[j]
                    if death_val > birth_val + 1e-12:
                        if birth_dim == 0:
                            h0_pairs.append((birth_val, death_val))
                        elif birth_dim == 1:
                            h1_pairs.append((birth_val, death_val))
                    break

        # Unpaired essential classes (death = +inf)
        for j, (bval, dim, _) in enumerate(simplices):
            if j not in paired and not cols[j]:
                if dim == 0:
                    h0_pairs.append((bval, math.inf))
                elif dim == 1:
                    h1_pairs.append((bval, math.inf))

        return {
            "H0_intervals": h0_pairs,
            "H1_intervals": h1_pairs,
            "num_simplices": len(simplices),
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        edges: Sequence[tuple[int, int]],
        triangles: Sequence[tuple[int, int, int]],
    ) -> np.ndarray:
        """Build 48-D simplicial & Hodge-spectral observable vector for 6-vertex 2-complex."""
        edge_set = {(min(u, v), max(u, v)) for u, v in edges if u != v}
        tri_set = {tuple(sorted(t)) for t in triangles if len(set(t)) == 3}
        edge_vec = np.array([1.0 if e in edge_set else 0.0 for e in cls.ALL_EDGES_6], dtype=np.float32)  # 15
        tri_vec = np.array([1.0 if t in tri_set else 0.0 for t in cls.ALL_TRIANGLES_6], dtype=np.float32)  # 20

        deg = np.zeros(6, dtype=np.float32)
        for u, v in edge_set:
            deg[u] += 1.0
            deg[v] += 1.0
        deg /= 5.0  # 6

        hom = cls.compute_homology(6, list(edge_set), list(tri_set))
        eigs0 = np.array(hom["eigs_L0"][:3], dtype=np.float32) / 6.0  # 3
        eigs1_raw = hom["eigs_L1"]
        eigs1_pad = [float(eigs1_raw[idx]) if idx < len(eigs1_raw) else 2.0 for idx in range(4)]
        eigs1 = np.array(eigs1_pad, dtype=np.float32) / 6.0  # 4
        return np.concatenate([edge_vec, tri_vec, deg, eigs0, eigs1], axis=0)  # 48

# --- MartingaleArbitrageKernel ---
class MartingaleArbitrageKernel:
    """Exact discrete martingale conditional expectation, FTAP, put-call parity & convexity verifier."""

    @staticmethod
    def price_two_step_tree_risk_neutral(
        S0: float,
        R: float,
        S1: Sequence[float],
        S2: Sequence[float],
        strikes: Sequence[float],
    ) -> dict[str, Any]:
        """Compute unique risk-neutral Q-measure & arbitrage-free European call/put prices on 2-step tree."""
        s1_u, s1_d = float(S1[0]), float(S1[1])
        s2_uu, s2_ud, s2_du, s2_dd = [float(x) for x in S2]
        if not (s1_d < R * S0 < s1_u and s2_ud < R * s1_u < s2_uu and s2_dd < R * s1_d < s2_du):
            raise ValueError("Tree parameters violate strict single-step no-arbitrage dominance bounds.")

        q0 = (R * S0 - s1_d) / (s1_u - s1_d)
        qu = (R * s1_u - s2_ud) / (s2_uu - s2_ud)
        qd = (R * s1_d - s2_dd) / (s2_du - s2_dd)
        pi = np.array([q0 * qu, q0 * (1.0 - qu), (1.0 - q0) * qd, (1.0 - q0) * (1.0 - qd)], dtype=np.float64)
        D = 1.0 / (R * R)
        s2_arr = np.array([s2_uu, s2_ud, s2_du, s2_dd], dtype=np.float64)
        calls = np.array([D * float(np.dot(pi, np.maximum(s2_arr - float(K), 0.0))) for K in strikes], dtype=np.float64)
        puts = np.array([D * float(np.dot(pi, np.maximum(float(K) - s2_arr, 0.0))) for K in strikes], dtype=np.float64)
        return {
            "p0": np.array([q0, 1.0 - q0], dtype=np.float64),
            "p1_cond": np.array([qu, 1.0 - qu, qd, 1.0 - qd], dtype=np.float64),
            "terminal_probs": pi,
            "discount_factor": D,
            "calls": calls,
            "puts": puts,
        }

    @staticmethod
    def check_single_period_ftap_binomial(S0: float, R: float, S_up: float, S_down: float) -> dict[str, Any]:
        """Exact Fundamental Theorem of Asset Pricing check for single-period risky + risk-free market."""
        if S_up <= S_down:
            raise ValueError("Require S_up > S_down.")
        arb_free = (S_down < R * S0) and (R * S0 < S_up)
        q_star = (R * S0 - S_down) / (S_up - S_down)
        if arb_free:
            portfolio = None
        elif R * S0 <= S_down:
            # Risky asset dominates bond: buy 1 share, borrow S0 -> non-negative profit in ALL states!
            portfolio = {
                "shares": 1.0,
                "bond_investment": -float(S0),
                "initial_cost": 0.0,
                "payoff_up": float(S_up - R * S0),
                "payoff_down": float(S_down - R * S0),
            }
        else:
            # Bond dominates risky asset: short 1 share, invest S0 in bond
            portfolio = {
                "shares": -1.0,
                "bond_investment": float(S0),
                "initial_cost": 0.0,
                "payoff_up": float(R * S0 - S_up),
                "payoff_down": float(R * S0 - S_down),
            }
        return {
            "arbitrage_free": arb_free,
            "risk_neutral_q": float(q_star),
            "arbitrage_portfolio": portfolio,
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def verify_market_and_martingale(
        S0: float,
        R: float,
        S1: Sequence[float],
        p0: Sequence[float],
        S2: Sequence[float],
        p1_cond: Sequence[float],
        strikes: Sequence[float],
        calls: Sequence[float],
        puts: Sequence[float],
        *,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify discounted martingale conditional expectations, tree no-arbitrage, put-call parity & convexity."""
        s0 = float(S0)
        r_gross = float(R)
        D = 1.0 / (r_gross * r_gross)
        s1 = np.asarray(S1, dtype=np.float64).reshape(2)
        p0_a = np.asarray(p0, dtype=np.float64).reshape(2)
        s2 = np.asarray(S2, dtype=np.float64).reshape(4)
        p1_a = np.asarray(p1_cond, dtype=np.float64).reshape(4)
        K = np.asarray(strikes, dtype=np.float64).reshape(3)
        C = np.asarray(calls, dtype=np.float64).reshape(3)
        P = np.asarray(puts, dtype=np.float64).reshape(3)

        # 1. Exact discounted martingale conditional-expectation residuals
        prob_simplex_defect = (
            abs(float(np.sum(p0_a)) - 1.0)
            + abs(float(p1_a[0] + p1_a[1]) - 1.0)
            + abs(float(p1_a[2] + p1_a[3]) - 1.0)
            + float(np.sum(np.maximum(0.0, -p0_a)))
            + float(np.sum(np.maximum(0.0, -p1_a)))
        )
        m_res0 = (float(np.dot(p0_a, s1)) / r_gross - s0) / max(s0, 1e-6)
        m_res_u = (float(p1_a[0] * s2[0] + p1_a[1] * s2[1]) / r_gross - s1[0]) / max(s0, 1e-6)
        m_res_d = (float(p1_a[2] * s2[2] + p1_a[3] * s2[3]) / r_gross - s1[1]) / max(s0, 1e-6)
        martingale_defect = float(abs(m_res0) + abs(m_res_u) + abs(m_res_d) + prob_simplex_defect)

        # 2. Tree no-arbitrage dominance margins (must have min < R*parent < max strictly)
        tree_arb_viol = (
            max(0.0, (min(s1[0], s1[1]) - r_gross * s0) / max(s0, 1e-6))
            + max(0.0, (r_gross * s0 - max(s1[0], s1[1])) / max(s0, 1e-6))
            + max(0.0, (min(s2[0], s2[1]) - r_gross * s1[0]) / max(s0, 1e-6))
            + max(0.0, (r_gross * s1[0] - max(s2[0], s2[1])) / max(s0, 1e-6))
            + max(0.0, (min(s2[2], s2[3]) - r_gross * s1[1]) / max(s0, 1e-6))
            + max(0.0, (r_gross * s1[1] - max(s2[2], s2[3])) / max(s0, 1e-6))
        )

        # 3. Put-call parity: C(K) - P(K) == S0 - K * D
        pcp_res = (C - P - (s0 - K * D)) / max(s0, 1e-6)
        pcp_defect = float(np.sum(np.abs(pcp_res)))

        # 4. Merton no-arbitrage bounds
        c_low = np.maximum(0.0, s0 - K * D)
        p_low = np.maximum(0.0, K * D - s0)
        merton_viol = float(
            np.sum(np.maximum(0.0, c_low - C) + np.maximum(0.0, C - s0))
            + np.sum(np.maximum(0.0, p_low - P) + np.maximum(0.0, P - K * D))
        ) / max(s0, 1e-6)

        # 5. Monotonicity, discounted slope bound, & butterfly spread convexity (K1 < K2 < K3)
        mono_viol = (max(0.0, C[1] - C[0]) + max(0.0, C[2] - C[1])) / max(s0, 1e-6)
        slope_12 = (C[0] - C[1]) / max(K[1] - K[0], 1e-6)
        slope_23 = (C[1] - C[2]) / max(K[2] - K[1], 1e-6)
        slope_viol = max(0.0, slope_12 - D) + max(0.0, slope_23 - D)
        butterfly_val = ((K[2] - K[1]) * C[0] - (K[2] - K[0]) * C[1] + (K[1] - K[0]) * C[2]) / max(
            s0 * (K[2] - K[0]), 1e-6
        )
        butterfly_viol = max(0.0, -butterfly_val)

        arbitrage_defect = float(tree_arb_viol + pcp_defect + merton_viol + mono_viol + slope_viol + butterfly_viol)

        # Explicit arbitrage receipt if put-call or butterfly fails
        arb_strategy: dict[str, Any] | None = None
        if pcp_defect > tol:
            j_max = int(np.argmax(np.abs(pcp_res)))
            diff_j = float(C[j_max] - P[j_max] - (s0 - K[j_max] * D))
            if diff_j > 0:
                arb_strategy = {
                    "type": "PUT_CALL_PARITY_SHORT_CALL",
                    "strike": float(K[j_max]),
                    "guaranteed_t0_profit": diff_j,
                }
            else:
                arb_strategy = {
                    "type": "PUT_CALL_PARITY_LONG_CALL",
                    "strike": float(K[j_max]),
                    "guaranteed_t0_profit": -diff_j,
                }
        elif butterfly_viol > tol:
            w1 = float((K[2] - K[1]) / (K[2] - K[0]))
            w3 = float((K[1] - K[0]) / (K[2] - K[0]))
            profit = float(C[1] - w1 * C[0] - w3 * C[2])
            arb_strategy = {
                "type": "BUTTERFLY_CONVEXITY_ARBITRAGE",
                "weights": {"long_K1": w1, "short_K2": -1.0, "long_K3": w3},
                "guaranteed_t0_profit": profit,
            }

        if arbitrage_defect > tol:
            regime = 2  # ARBITRAGE_OR_PARITY_VIOLATION
        elif martingale_defect > tol:
            regime = 1  # MARTINGALE_DRIFT_ONLY
        else:
            regime = 0  # MARTINGALE_NO_ARBITRAGE

        return {
            "martingale_residuals": (float(m_res0), float(m_res_u), float(m_res_d)),
            "martingale_defect": martingale_defect,
            "put_call_parity_residuals": [float(x) for x in pcp_res],
            "put_call_parity_defect": pcp_defect,
            "butterfly_convexity_value": float(butterfly_val),
            "butterfly_violation": float(butterfly_viol),
            "merton_violation": float(merton_viol),
            "tree_arbitrage_violation": float(tree_arb_viol),
            "arbitrage_defect": arbitrage_defect,
            "is_martingale": martingale_defect <= tol,
            "is_arbitrage_free": arbitrage_defect <= tol,
            "arbitrage_strategy": arb_strategy,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        S0: float,
        R: float,
        S1: Sequence[float],
        p0: Sequence[float],
        S2: Sequence[float],
        p1_cond: Sequence[float],
        strikes: Sequence[float],
        calls: Sequence[float],
        puts: Sequence[float],
    ) -> np.ndarray:
        """Build 48-D scale-invariant martingale & no-arbitrage observable feature vector."""
        s0 = max(float(S0), 1e-6)
        r_gross = float(R)
        D = 1.0 / (r_gross * r_gross)
        s1 = np.asarray(S1, dtype=np.float64).reshape(2)
        p0_a = np.asarray(p0, dtype=np.float64).reshape(2)
        s2 = np.asarray(S2, dtype=np.float64).reshape(4)
        p1_a = np.asarray(p1_cond, dtype=np.float64).reshape(4)
        K = np.asarray(strikes, dtype=np.float64).reshape(3)
        C = np.asarray(calls, dtype=np.float64).reshape(3)
        P = np.asarray(puts, dtype=np.float64).reshape(3)

        ev = cls.verify_market_and_martingale(s0, r_gross, s1, p0_a, s2, p1_a, K, C, P)
        m_res = np.array(ev["martingale_residuals"], dtype=np.float64) * 5.0
        tree_margins = np.array(
            [
                (r_gross * s0 - min(s1[0], s1[1])) / s0,
                (max(s1[0], s1[1]) - r_gross * s0) / s0,
                (r_gross * s1[0] - min(s2[0], s2[1])) / s0,
                (max(s2[0], s2[1]) - r_gross * s1[0]) / s0,
                (r_gross * s1[1] - min(s2[2], s2[3])) / s0,
                (max(s2[2], s2[3]) - r_gross * s1[1]) / s0,
            ],
            dtype=np.float64,
        )
        pcp = np.array(ev["put_call_parity_residuals"], dtype=np.float64) * 5.0
        slope_12 = (C[0] - C[1]) / max(K[1] - K[0], 1e-6)
        slope_23 = (C[1] - C[2]) / max(K[2] - K[1], 1e-6)
        conv_feats = np.array(
            [
                ev["butterfly_convexity_value"] * 5.0,
                (C[0] - C[1]) / s0,
                (C[1] - C[2]) / s0,
                max(0.0, slope_12 - D) * 5.0,
                max(0.0, slope_23 - D) * 5.0,
            ],
            dtype=np.float64,
        )
        c_low = np.maximum(0.0, s0 - K * D)
        p_low = np.maximum(0.0, K * D - s0)
        merton_c = np.minimum(C - c_low, s0 - C) / s0 * 5.0
        merton_p = np.minimum(P - p_low, K * D - P) / s0 * 5.0
        simplex_err = np.array([float(np.sum(p0_a)) - 1.0], dtype=np.float64)

        return np.concatenate(
            [
                np.array([s0 / 100.0, r_gross - 1.0], dtype=np.float32),               # 2
                (s1 / s0).astype(np.float32),                                          # 2
                p0_a.astype(np.float32),                                               # 2
                (s2 / s0).astype(np.float32),                                          # 4
                p1_a.astype(np.float32),                                               # 4
                np.clip(m_res, -5.0, 5.0).astype(np.float32),                          # 3
                np.clip(tree_margins, -5.0, 5.0).astype(np.float32),                   # 6
                (K / s0).astype(np.float32),                                           # 3
                (C / s0).astype(np.float32),                                           # 3
                (P / s0).astype(np.float32),                                           # 3
                np.array([D], dtype=np.float32),                                       # 1
                np.clip(pcp, -5.0, 5.0).astype(np.float32),                            # 3
                np.clip(conv_feats, -5.0, 5.0).astype(np.float32),                     # 5
                np.clip(merton_c, -5.0, 5.0).astype(np.float32),                       # 3
                np.clip(merton_p, -5.0, 5.0).astype(np.float32),                       # 3
                np.clip(simplex_err, -5.0, 5.0).astype(np.float32),                    # 1
            ],
            axis=0,
        )  # 48

# --- InformationBottleneckDPIKernel ---
class InformationBottleneckDPIKernel:
    """Exact Shannon entropy, mutual information, DPI, IB Lagrangian & Blahut-Arimoto capacity."""

    @staticmethod
    def entropy_bits(p: np.ndarray) -> float:
        """Exact Shannon entropy H(P) in bits with 0 log_2 0 = 0."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        mask = p64 > 0.0
        return float(-np.sum(p64[mask] * np.log2(p64[mask])))

    @staticmethod
    def kl_divergence_bits(p: np.ndarray, q: np.ndarray) -> float:
        """Exact KL divergence D_KL(P || Q) in bits."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        mask = p64 > 0.0
        if np.any(q64[mask] <= 0.0):
            return math.inf
        return float(np.sum(p64[mask] * np.log2(p64[mask] / q64[mask])))

    @classmethod
    def mutual_information_bits(cls, P_xy: np.ndarray) -> dict[str, float]:
        """Exact H(X), H(Y), H(X,Y), H(X|Y), H(Y|X), and I(X;Y) >= 0 in bits."""
        J = np.asarray(P_xy, dtype=np.float64)
        total = float(np.sum(J))
        if total <= 0.0:
            raise ValueError("Joint distribution must have positive total mass.")
        J = J / total
        px = np.sum(J, axis=1)
        py = np.sum(J, axis=0)
        h_x = cls.entropy_bits(px)
        h_y = cls.entropy_bits(py)
        h_xy = cls.entropy_bits(J)
        mi = max(0.0, h_x + h_y - h_xy)
        return {
            "H_X": h_x,
            "H_Y": h_y,
            "H_XY": h_xy,
            "H_X_given_Y": max(0.0, h_xy - h_y),
            "H_Y_given_X": max(0.0, h_xy - h_x),
            "I_XY": mi,
        }

    @classmethod
    def blahut_arimoto_capacity(
        cls,
        W: np.ndarray,
        *,
        max_iter: int = 300,
        tol: float = 1e-10,
    ) -> dict[str, Any]:
        """Exact Blahut-Arimoto Shannon channel capacity C(W) = max_{p(x)} I(X;Y) in bits.

        Returns exact capacity, optimal input distribution p*(x), and certified duality gap
        `upper_bound - lower_bound <= tol`.
        """
        W64 = np.asarray(W, dtype=np.float64)
        if W64.ndim != 2:
            raise ValueError(f"Expected 2D channel matrix W(y|x), got shape {W64.shape}")
        row_sums = np.sum(W64, axis=1, keepdims=True)
        if np.any(row_sums <= 0.0) or np.any(W64 < -1e-12):
            raise ValueError("Channel transition matrix rows must be valid non-negative distributions.")
        W64 = np.maximum(W64, 0.0) / row_sums
        m = W64.shape[0]
        p = np.full(m, 1.0 / m, dtype=np.float64)

        lower = 0.0
        upper = 0.0
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            q = p @ W64  # output marginal (K,)
            d = np.zeros(m, dtype=np.float64)
            for x in range(m):
                mask = W64[x] > 0.0
                if np.any(mask):
                    d[x] = float(np.sum(W64[x, mask] * np.log2(W64[x, mask] / np.maximum(q[mask], 1e-300))))
            lower = float(np.dot(p, d))
            upper = float(np.max(d))
            if (upper - lower) <= tol:
                break
            d_shift = d - upper
            weights = p * np.exp2(d_shift)
            w_sum = float(np.sum(weights))
            if w_sum <= 0.0:
                break
            p = weights / w_sum

        return {
            "capacity_bits": max(0.0, lower),
            "upper_bound_bits": max(0.0, upper),
            "duality_gap_bits": max(0.0, upper - lower),
            "optimal_input_dist": [float(x) for x in p],
            "iterations": iters,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def audit_joint_xyz_markov_dpi(cls, P_xyz: np.ndarray, *, tol: float = 1e-9) -> dict[str, Any]:
        """Verify exact chain-rule & Data Processing Inequality on an arbitrary 3D joint tensor P(x,y,z)."""
        P = np.asarray(P_xyz, dtype=np.float64)
        P = P / float(np.sum(P))
        P_xy = np.sum(P, axis=2)
        P_xz = np.sum(P, axis=1)
        P_yz = np.sum(P, axis=0)

        mi_xy = cls.mutual_information_bits(P_xy)["I_XY"]
        mi_xz = cls.mutual_information_bits(P_xz)["I_XY"]
        mi_yz = cls.mutual_information_bits(P_yz)["I_XY"]

        # Exact conditional mutual informations I(X;Z|Y) and I(X;Y|Z)
        py = np.sum(P, axis=(0, 2))
        cmi_xz_given_y = 0.0
        for y in range(P.shape[1]):
            if py[y] > 1e-15:
                cmi_xz_given_y += float(py[y]) * cls.mutual_information_bits(P[:, y, :] / py[y])["I_XY"]

        pz = np.sum(P, axis=(0, 1))
        cmi_xy_given_z = 0.0
        for z in range(P.shape[2]):
            if pz[z] > 1e-15:
                cmi_xy_given_z += float(pz[z]) * cls.mutual_information_bits(P[:, :, z] / pz[z])["I_XY"]

        chain_rule_defect = abs((mi_xy - mi_xz) - (cmi_xy_given_z - cmi_xz_given_y))
        is_markov = cmi_xz_given_y <= tol
        dpi_holds = mi_xz <= mi_xy + tol
        return {
            "I_XY": mi_xy,
            "I_XZ": mi_xz,
            "I_YZ": mi_yz,
            "I_XZ_given_Y": cmi_xz_given_y,
            "I_XY_given_Z": cmi_xy_given_z,
            "chain_rule_defect": chain_rule_defect,
            "is_markov_chain": is_markov,
            "dpi_holds": dpi_holds,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_bottleneck_and_capacity(
        cls,
        p_x: np.ndarray,
        W_yx: np.ndarray,
        W_zy: np.ndarray,
        *,
        claimed_I_XZ: float | None = None,
        target_rate_bits: float = 0.0,
        beta_ib: float = 2.0,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify MI non-negativity, DPI (I(X;Z) <= I(X;Y)), IB Lagrangian, and Shannon capacity feasibility."""
        px = np.asarray(p_x, dtype=np.float64).reshape(-1)
        px = np.maximum(px, 0.0) / float(np.sum(np.maximum(px, 0.0)))
        W1 = np.asarray(W_yx, dtype=np.float64)
        W1 = np.maximum(W1, 0.0) / np.sum(np.maximum(W1, 0.0), axis=1, keepdims=True)
        W2 = np.asarray(W_zy, dtype=np.float64)
        W2 = np.maximum(W2, 0.0) / np.sum(np.maximum(W2, 0.0), axis=1, keepdims=True)

        P_xy = px[:, None] * W1
        P_xyz = P_xy[:, :, None] * W2[None, :, :]
        P_xz = np.sum(P_xyz, axis=1)
        P_yz = np.sum(P_xyz, axis=0)

        m_xy = cls.mutual_information_bits(P_xy)
        m_xz = cls.mutual_information_bits(P_xz)
        m_yz = cls.mutual_information_bits(P_yz)
        cap = cls.blahut_arimoto_capacity(W1)

        i_xy = m_xy["I_XY"]
        i_xz_true = m_xz["I_XY"]
        i_yz = m_yz["I_XY"]
        i_xz_eval = i_xz_true if claimed_I_XZ is None else float(claimed_I_XZ)
        c_bits = cap["capacity_bits"]
        r_bits = float(target_rate_bits)

        mi_neg_viol = max(0.0, -i_xz_eval)
        dpi_excess = max(0.0, i_xz_eval - i_xy)
        bound_excess = max(0.0, i_xz_eval - min(m_xy["H_X"], m_xz["H_Y"]))
        dpi_total_viol = mi_neg_viol + dpi_excess + bound_excess
        cap_excess = max(0.0, r_bits - c_bits)
        ib_lagrangian = i_yz - float(beta_ib) * i_xz_true

        dpi_ok = dpi_total_viol <= tol
        cap_ok = cap_excess <= tol

        if dpi_ok and cap_ok:
            regime = 0  # DPI_AND_CAPACITY_FEASIBLE
        elif not dpi_ok:
            regime = 1  # DPI_OR_MI_SIGN_VIOLATION
        else:
            regime = 2  # SHANNON_CAPACITY_EXCEEDED

        return {
            "H_X": m_xy["H_X"],
            "H_Y": m_xy["H_Y"],
            "H_Z": m_xz["H_Y"],
            "H_XY": m_xy["H_XY"],
            "H_X_given_Y": m_xy["H_X_given_Y"],
            "H_Y_given_X": m_xy["H_Y_given_X"],
            "I_XY": i_xy,
            "I_XZ_true": i_xz_true,
            "I_XZ_evaluated": i_xz_eval,
            "I_YZ": i_yz,
            "channel_capacity_bits": c_bits,
            "capacity_duality_gap_bits": cap["duality_gap_bits"],
            "target_rate_bits": r_bits,
            "dpi_violation_bits": dpi_total_viol,
            "capacity_excess_bits": cap_excess,
            "ib_lagrangian": ib_lagrangian,
            "dpi_valid": dpi_ok,
            "rate_feasible": cap_ok,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        p_x: np.ndarray,
        W_yx: np.ndarray,
        W_zy: np.ndarray,
        claimed_I_XZ: float,
        target_rate_bits: float,
    ) -> np.ndarray:
        """Build 48-D information-theoretic observable vector for 3-state X -> Y -> Z Markov bottleneck."""
        px = np.asarray(p_x, dtype=np.float64).reshape(3)
        W1 = np.asarray(W_yx, dtype=np.float64).reshape(3, 3)
        W2 = np.asarray(W_zy, dtype=np.float64).reshape(3, 3)
        P_xy = px[:, None] * W1
        ev = cls.evaluate_bottleneck_and_capacity(
            px, W1, W2, claimed_I_XZ=claimed_I_XZ, target_rate_bits=target_rate_bits
        )
        ent = np.array(
            [ev["H_X"], ev["H_Y"], ev["H_Z"], ev["H_X_given_Y"], ev["H_Y_given_X"], ev["H_XY"]],
            dtype=np.float64,
        )
        mi_vec = np.array(
            [
                ev["I_XY"],
                ev["I_XZ_true"],
                claimed_I_XZ,
                (claimed_I_XZ - ev["I_XY"]) * 4.0,
                ev["I_YZ"],
                max(0.0, -claimed_I_XZ) * 4.0,
            ],
            dtype=np.float64,
        )
        cap_vec = np.array(
            [
                ev["channel_capacity_bits"],
                target_rate_bits,
                (target_rate_bits - ev["channel_capacity_bits"]) * 4.0,
                ev["channel_capacity_bits"] - ev["I_XY"],
                min(ev["H_X"], ev["H_Z"]) - claimed_I_XZ,
                ev["I_XY"] - ev["I_XZ_true"],
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                W1.reshape(-1).astype(np.float32),                   # 9
                W2.reshape(-1).astype(np.float32),                   # 9
                px.astype(np.float32),                               # 3
                P_xy.reshape(-1).astype(np.float32),                 # 9
                np.clip(ent, -5.0, 5.0).astype(np.float32),          # 6
                np.clip(mi_vec, -5.0, 5.0).astype(np.float32),       # 6
                np.clip(cap_vec, -5.0, 5.0).astype(np.float32),      # 6
            ],
            axis=0,
        )  # 48

# --- AlgorithmicComplexityKernel ---
class AlgorithmicComplexityKernel:
    """Exact Master-Theorem classifier, recursion-tree op evaluator, and TLE/MLE feasibility monitor."""

    @staticmethod
    def unroll_recurrence_exact(
        a: float,
        b: float,
        d: float,
        k: float = 0.0,
        *,
        c_work: float = 1.0,
        c0: float = 1.0,
        levels: int = 10,
    ) -> list[tuple[float, float]]:
        """Exact recurrence unrolling T(b^m) for m = 0..levels via T(n) = a T(n/b) + c n^d (log_2 n)^k."""
        vals: list[tuple[float, float]] = [(1.0, float(c0))]
        t_prev = float(c0)
        for m in range(1, levels + 1):
            n_val = float(b) ** m
            log_factor = (max(1.0, math.log2(max(n_val, 2.0)))) ** float(k)
            work = float(c_work) * (n_val ** float(d)) * log_factor
            t_cur = float(a) * t_prev + work
            vals.append((n_val, t_cur))
            t_prev = t_cur
        return vals

    @staticmethod
    def recursion_tree_ops(
        a: float,
        b: float,
        d: float,
        k: float,
        n: float,
        *,
        c_work: float = 1.0,
        c0: float = 1.0,
    ) -> float:
        """Exact recursion-tree operation count for T(n) = a T(n/b) + c_work n^d (log_2 n)^k."""
        if n <= 1.0:
            return float(c0)
        depth_exact = math.log(float(n)) / math.log(float(b))
        max_lvl = max(1, int(math.floor(depth_exact)))
        # Compute in log-space when exponents grow huge to stay completely overflow-safe
        log_terms: list[float] = [math.log(max(float(c0), 1e-12)) + depth_exact * math.log(float(a))]
        log_a = math.log(float(a))
        log_b = math.log(float(b))
        log_n = math.log(float(n))
        log_cw = math.log(max(float(c_work), 1e-12))
        for j in range(max_lvl):
            sub_log_n = max(0.0, log_n - j * log_b)
            sub_log2_n = max(1.0, sub_log_n / math.log(2.0))
            lt = log_cw + j * log_a + float(d) * sub_log_n + float(k) * math.log(sub_log2_n)
            log_terms.append(lt)
        m_max = max(log_terms)
        log_total = m_max + math.log(sum(math.exp(lt - m_max) for lt in log_terms))
        if log_total > 700.0:
            return 1e300
        return math.exp(log_total)

    @classmethod
    def analyze_recurrence(
        cls,
        a: float,
        b: float,
        d: float,
        k: float = 0.0,
        *,
        n: float = 100_000.0,
        c_work: float = 1.0,
        c0: float = 1.0,
        mem_exp: float = 1.0,
        c_mem: float = 1.0,
        elem_bytes: float = 8.0,
        ops_budget: float = 1e8,
        mem_budget_bytes: float = 256.0 * 1024.0 * 1024.0,
        master_tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Classify exact Master-Theorem Case 1/2/3 AND runtime (TLE) / memory (MLE) feasibility."""
        if a < 1.0 or b <= 1.0 or d < 0.0 or k < 0.0 or n < 1.0:
            raise ValueError(f"Invalid recurrence parameters: a={a}, b={b}, d={d}, k={k}, n={n}")

        p_star = math.log(float(a)) / math.log(float(b))
        if d < p_star - master_tol:
            master_case = 1
            eff_exp = p_star
            eff_log_pow = 0.0
            theta_str = f"Theta(n^{p_star:.4g})"
            regularity_ratio = float(a) / (float(b) ** float(d))
        elif abs(d - p_star) <= master_tol:
            master_case = 2
            eff_exp = float(d)
            eff_log_pow = float(k) + 1.0
            theta_str = (
                f"Theta(n^{d:.4g} log^{eff_log_pow:.4g} n)"
                if d > 0.0
                else f"Theta(log^{eff_log_pow:.4g} n)"
            )
            regularity_ratio = 1.0
        else:
            master_case = 3
            eff_exp = float(d)
            eff_log_pow = float(k)
            theta_str = (
                f"Theta(n^{d:.4g} log^{k:.4g} n)" if k > 0.0 else f"Theta(n^{d:.4g})"
            )
            regularity_ratio = float(a) / (float(b) ** float(d))

        est_ops = cls.recursion_tree_ops(a, b, d, k, n, c_work=c_work, c0=c0)
        log10_est_bytes = math.log10(max(float(c_mem) * float(elem_bytes), 1e-12)) + float(mem_exp) * math.log10(
            max(float(n), 1.0)
        )
        est_bytes = 10.0 ** min(log10_est_bytes, 300.0)

        log10_ops_excess = math.log10(max(est_ops, 1e-12)) - math.log10(max(float(ops_budget), 1.0))
        log10_mem_excess = log10_est_bytes - math.log10(max(float(mem_budget_bytes), 1.0))
        is_tle = log10_ops_excess > 0.0
        is_mle = log10_mem_excess > 0.0

        if is_tle:
            regime = 3  # TLE_TIME_LIMIT_TRAP
        elif is_mle:
            regime = 4  # MLE_MEMORY_LIMIT_TRAP
        elif master_case == 1:
            regime = 0  # FEASIBLE_MASTER_CASE1
        elif master_case == 2:
            regime = 1  # FEASIBLE_MASTER_CASE2
        else:
            regime = 2  # FEASIBLE_MASTER_CASE3

        return {
            "a": float(a),
            "b": float(b),
            "d": float(d),
            "k": float(k),
            "n": float(n),
            "critical_exponent_log_b_a": p_star,
            "master_case": master_case,
            "effective_exponent": eff_exp,
            "effective_log_power": eff_log_pow,
            "regularity_ratio_a_over_bd": regularity_ratio,
            "regularity_satisfied": (master_case != 3) or (regularity_ratio < 1.0),
            "complexity_theta": theta_str,
            "estimated_ops": est_ops,
            "ops_budget": float(ops_budget),
            "log10_ops_excess": log10_ops_excess,
            "estimated_bytes": est_bytes,
            "mem_budget_bytes": float(mem_budget_bytes),
            "log10_mem_excess": log10_mem_excess,
            "is_tle": is_tle,
            "is_mle": is_mle,
            "is_feasible": (not is_tle) and (not is_mle),
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        a: float,
        b: float,
        d: float,
        k: float,
        n: float,
        *,
        c_work: float = 1.0,
        c0: float = 1.0,
        mem_exp: float = 1.0,
        c_mem: float = 1.0,
        elem_bytes: float = 8.0,
        ops_budget: float = 1e8,
        mem_budget_bytes: float = 256.0 * 1024.0 * 1024.0,
    ) -> np.ndarray:
        """Build 48-D Master-Theorem, recursion-tree profile & TLE/MLE observable feature vector."""
        an = cls.analyze_recurrence(
            a, b, d, k,
            n=n, c_work=c_work, c0=c0,
            mem_exp=mem_exp, c_mem=c_mem, elem_bytes=elem_bytes,
            ops_budget=ops_budget, mem_budget_bytes=mem_budget_bytes,
        )
        p_star = an["critical_exponent_log_b_a"]
        depth = math.log(max(n, 2.0)) / math.log(b)

        params_12 = np.array(
            [
                math.log2(a),
                math.log2(b),
                p_star,
                d,
                k,
                d - p_star,
                abs(d - p_star),
                math.log10(max(c_work, 1e-6)),
                math.log10(max(c0, 1e-6)),
                math.log10(max(n, 1.0)),
                mem_exp,
                math.log10(max(c_mem * elem_bytes, 1e-6)),
            ],
            dtype=np.float64,
        )
        budgets_12 = np.array(
            [
                math.log10(max(ops_budget, 1.0)) / 10.0,
                math.log10(max(mem_budget_bytes, 1.0)) / 10.0,
                math.log10(max(an["estimated_ops"], 1.0)) / 10.0,
                math.log10(max(an["estimated_bytes"], 1.0)) / 10.0,
                an["log10_ops_excess"],
                an["log10_mem_excess"],
                max(0.0, an["log10_ops_excess"]),
                max(0.0, an["log10_mem_excess"]),
                an["effective_exponent"],
                an["effective_log_power"],
                depth / 20.0,
                math.log2(max(an["regularity_ratio_a_over_bd"], 1e-6)),
            ],
            dtype=np.float64,
        )

        # Multi-scale unrolled recurrence profile T(b^m) for m = 1..8
        unrolled = cls.unroll_recurrence_exact(a, b, d, k, c_work=c_work, c0=c0, levels=8)
        log_t = np.array([math.log10(max(val, 1e-12)) for _, val in unrolled[1:]], dtype=np.float64)  # 8
        log10_b = math.log10(b)
        slopes = np.array([(log_t[m + 1] - log_t[m]) / log10_b for m in range(7)], dtype=np.float64)  # 7
        leaf_vs_root = np.array([(p_star - d) * math.log10(max(n, 2.0)) / 10.0], dtype=np.float64)    # 1

        # Work profile across 8 scaled recursion depths j/L in [0, 1]
        level_ratios = np.zeros(8, dtype=np.float64)
        log_a = math.log(a)
        log_b = math.log(b)
        log_n = math.log(max(n, 2.0))
        root_log_w = d * log_n + k * math.log(max(1.0, log_n / math.log(2.0)))
        for idx in range(8):
            j_f = depth * (idx / 7.0)
            sub_ln = max(0.0, log_n - j_f * log_b)
            lvl_lw = j_f * log_a + d * sub_ln + k * math.log(max(1.0, sub_ln / math.log(2.0)))
            level_ratios[idx] = (lvl_lw - root_log_w) / math.log(10.0)

        return np.concatenate(
            [
                np.clip(params_12, -10.0, 10.0).astype(np.float32),               # 12
                np.clip(budgets_12, -10.0, 10.0).astype(np.float32),              # 12
                np.clip(log_t / 10.0, -10.0, 10.0).astype(np.float32),            # 8
                np.clip(slopes, -6.0, 6.0).astype(np.float32),                    # 7
                np.clip(leaf_vs_root, -6.0, 6.0).astype(np.float32),              # 1
                np.clip(level_ratios / 5.0, -6.0, 6.0).astype(np.float32),        # 8
            ],
            axis=0,
        )  # 48

# --- NavierStokesShockKernel ---
class NavierStokesShockKernel:
    """Exact 2D incompressible continuity and 1D Rankine-Hugoniot shock entropy kernel."""

    @staticmethod
    def velocity_from_streamfunction(
        psi: np.ndarray,
        *,
        dx: float = 1.0,
        dy: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct exact discretely divergence-free (u, v) = (d_y psi, -d_x psi) on periodic grid."""
        p = np.asarray(psi, dtype=np.float64)
        u = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) / (2.0 * float(dy))
        v = -(np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)) / (2.0 * float(dx))
        return u, v

    @staticmethod
    def verify_incompressible_continuity(
        u: np.ndarray,
        v: np.ndarray,
        *,
        dx: float = 1.0,
        dy: float = 1.0,
        tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Compute exact periodic central-difference divergence div u = du/dx + dv/dy & vorticity."""
        u64 = np.asarray(u, dtype=np.float64)
        v64 = np.asarray(v, dtype=np.float64)
        if u64.ndim != 2 or u64.shape != v64.shape:
            raise ValueError(f"Expected matching 2D velocity grids, got {u64.shape} and {v64.shape}")
        du_dx = (np.roll(u64, -1, axis=1) - np.roll(u64, 1, axis=1)) / (2.0 * float(dx))
        dv_dy = (np.roll(v64, -1, axis=0) - np.roll(v64, 1, axis=0)) / (2.0 * float(dy))
        dv_dx = (np.roll(v64, -1, axis=1) - np.roll(v64, 1, axis=1)) / (2.0 * float(dx))
        du_dy = (np.roll(u64, -1, axis=0) - np.roll(u64, 1, axis=0)) / (2.0 * float(dy))

        div_field = du_dx + dv_dy
        vort_field = dv_dx - du_dy
        div_max = float(np.max(np.abs(div_field)))
        div_rms = float(np.sqrt(np.mean(div_field * div_field)))
        speed_scale = max(float(np.sqrt(np.mean(u64 * u64 + v64 * v64))), 1.0)
        rel_div_defect = div_max / speed_scale
        ke_mean = 0.5 * float(np.mean(u64 * u64 + v64 * v64))
        enstrophy = 0.5 * float(np.mean(vort_field * vort_field))

        return {
            "div_field": div_field,
            "vorticity_field": vort_field,
            "div_max": div_max,
            "div_rms": div_rms,
            "rel_div_defect": rel_div_defect,
            "kinetic_energy_mean": ke_mean,
            "enstrophy": enstrophy,
            "is_divergence_free": rel_div_defect <= tol,
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def solve_normal_shock(
        rho1: float,
        p1: float,
        m1: float,
        *,
        gamma: float = 1.4,
    ) -> dict[str, float]:
        """Exact closed-form Rankine-Hugoniot normal shock relation for ideal gas.

        Note: Passing `m1 > 1` yields a physical compression shock (s_2 > s_1, M_2 < 1).
        Passing `sqrt((gamma-1)/(2*gamma)) < m1 < 1` yields an exact weak-solution expansion shock
        that satisfies mass, momentum & energy identically yet violates the Second Law (s_2 < s_1)!
        """
        g = float(gamma)
        r1 = float(rho1)
        pr1 = float(p1)
        M1 = float(m1)
        if r1 <= 0.0 or pr1 <= 0.0 or g <= 1.0 or M1 <= 0.0:
            raise ValueError("Require positive rho1, p1, m1 and gamma > 1")
        m1_sq = M1 * M1
        p_ratio = 1.0 + (2.0 * g / (g + 1.0)) * (m1_sq - 1.0)
        if p_ratio <= 0.0:
            raise ValueError(f"Non-positive post-shock pressure ratio {p_ratio} for M1={M1}, gamma={g}")
        rho_ratio = ((g + 1.0) * m1_sq) / (2.0 + (g - 1.0) * m1_sq)
        a1 = math.sqrt(g * pr1 / r1)
        u1 = M1 * a1
        r2 = r1 * rho_ratio
        pr2 = pr1 * p_ratio
        u2 = u1 / rho_ratio
        a2 = math.sqrt(g * pr2 / r2)
        M2 = u2 / a2
        delta_s_cv = math.log(p_ratio) - g * math.log(rho_ratio)
        return {
            "rho1": r1,
            "u1": u1,
            "p1": pr1,
            "M1": M1,
            "rho2": r2,
            "u2": u2,
            "p2": pr2,
            "M2": M2,
            "gamma": g,
            "delta_s_cv": delta_s_cv,
        }

    @staticmethod
    def verify_rankine_hugoniot(
        rho1: float,
        u1: float,
        p1: float,
        rho2: float,
        u2: float,
        p2: float,
        *,
        gamma: float = 1.4,
        rh_tol: float = 1e-3,
        entropy_tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify exact 1D Rankine-Hugoniot jump equations and Second-Law entropy admissibility."""
        g = float(gamma)
        r1, v1, pr1 = float(rho1), float(u1), float(p1)
        r2, v2, pr2 = float(rho2), float(u2), float(p2)
        if min(r1, r2, pr1, pr2) <= 0.0 or g <= 1.0:
            return {
                "positivity_ok": False,
                "rh_conserved": False,
                "entropy_admissible": False,
                "max_rh_defect": 10.0,
                "rel_mass_defect": 10.0,
                "rel_mom_defect": 10.0,
                "rel_energy_defect": 10.0,
                "delta_s_cv": -10.0,
                "M1": 0.0,
                "M2": 0.0,
                "rh_exact_p_diff": 10.0,
                **owner_sovereign_telemetry_contract(),
            }

        a1 = math.sqrt(g * pr1 / r1)
        a2 = math.sqrt(g * pr2 / r2)
        M1 = abs(v1) / a1
        M2 = abs(v2) / a2

        # Conservation fluxes
        j_m1 = r1 * v1
        j_m2 = r2 * v2
        j_p1 = pr1 + r1 * v1 * v1
        j_p2 = pr2 + r2 * v2 * v2
        h0_1 = (g / (g - 1.0)) * (pr1 / r1) + 0.5 * v1 * v1
        h0_2 = (g / (g - 1.0)) * (pr2 / r2) + 0.5 * v2 * v2

        rel_mass_defect = abs(j_m2 - j_m1) / max(abs(j_m1), abs(j_m2), 1e-6)
        rel_mom_defect = abs(j_p2 - j_p1) / max(abs(j_p1), abs(j_p2), 1e-6)
        rel_energy_defect = abs(h0_2 - h0_1) / max(abs(h0_1), abs(h0_2), 1e-6)
        max_rh_defect = max(rel_mass_defect, rel_mom_defect, rel_energy_defect)

        # Hugoniot adiabat exact pressure ratio consistency check
        p_ratio = pr2 / pr1
        rho_ratio = r2 / r1
        rh_p_expected = 1.0 + (2.0 * g / (g + 1.0)) * (M1 * M1 - 1.0)
        rh_exact_p_diff = abs(p_ratio - rh_p_expected) / max(abs(rh_p_expected), 1.0)

        # Dimensionless entropy jump Delta s / c_v = ln(p2/p1) - gamma * ln(rho2/rho1)
        delta_s_cv = math.log(p_ratio) - g * math.log(rho_ratio)
        is_nontrivial_jump = abs(p_ratio - 1.0) > 1e-3 or abs(rho_ratio - 1.0) > 1e-3

        rh_conserved = max_rh_defect <= rh_tol
        # Lax & Second Law admissibility: s_2 >= s_1 AND M_1 >= 1 >= M_2 (for non-trivial shocks)
        if is_nontrivial_jump:
            entropy_admissible = (
                (delta_s_cv >= -entropy_tol)
                and (M1 >= 1.0 - entropy_tol)
                and (M2 <= 1.0 + entropy_tol)
                and (pr2 >= pr1 * (1.0 - entropy_tol))
            )
        else:
            entropy_admissible = delta_s_cv >= -entropy_tol

        return {
            "positivity_ok": True,
            "M1": M1,
            "M2": M2,
            "p_ratio": p_ratio,
            "rho_ratio": rho_ratio,
            "mass_flux_1": j_m1,
            "mass_flux_2": j_m2,
            "momentum_flux_1": j_p1,
            "momentum_flux_2": j_p2,
            "total_enthalpy_1": h0_1,
            "total_enthalpy_2": h0_2,
            "rel_mass_defect": rel_mass_defect,
            "rel_mom_defect": rel_mom_defect,
            "rel_energy_defect": rel_energy_defect,
            "max_rh_defect": max_rh_defect,
            "rh_exact_p_diff": rh_exact_p_diff,
            "delta_s_cv": delta_s_cv,
            "rh_conserved": rh_conserved,
            "entropy_admissible": entropy_admissible,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_fluid_and_shock(
        cls,
        u: np.ndarray,
        v: np.ndarray,
        rho1: float,
        u1: float,
        p1: float,
        rho2: float,
        u2: float,
        p2: float,
        *,
        gamma: float = 1.4,
        div_tol: float = 1e-3,
        rh_tol: float = 1e-3,
        entropy_tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Jointly evaluate incompressible continuity and Rankine-Hugoniot shock entropy laws."""
        cont = cls.verify_incompressible_continuity(u, v, tol=div_tol)
        rh = cls.verify_rankine_hugoniot(
            rho1, u1, p1, rho2, u2, p2, gamma=gamma, rh_tol=rh_tol, entropy_tol=entropy_tol
        )
        if not rh["rh_conserved"]:
            regime = 2  # RANKINE_HUGONIOT_JUMP_VIOLATION
        elif not rh["entropy_admissible"]:
            regime = 3  # ENTROPY_EXPANSION_SHOCK_VIOLATION
        elif not cont["is_divergence_free"]:
            regime = 1  # CONTINUITY_DIVERGENCE_VIOLATION
        else:
            regime = 0  # CONSERVED_ADMISSIBLE_FLOW

        return {
            "continuity": {k: val for k, val in cont.items() if k not in ("div_field", "vorticity_field")},
            "rankine_hugoniot": rh,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        u: np.ndarray,
        v: np.ndarray,
        rho1: float,
        u1: float,
        p1: float,
        rho2: float,
        u2: float,
        p2: float,
        *,
        gamma: float = 1.4,
    ) -> np.ndarray:
        """Build 48-D continuous physical observable vector for 4x4 velocity field + 1D normal shock."""
        cont = cls.verify_incompressible_continuity(u, v)
        rh = cls.verify_rankine_hugoniot(rho1, u1, p1, rho2, u2, p2, gamma=gamma)
        div_flat = cont["div_field"].reshape(-1)[:16]
        if div_flat.size < 16:
            div_flat = np.pad(div_flat, (0, 16 - div_flat.size))
        vort_flat = cont["vorticity_field"].reshape(-1)[:8]
        if vort_flat.size < 8:
            vort_flat = np.pad(vort_flat, (0, 8 - vort_flat.size))

        cont_stats = np.array(
            [
                cont["div_max"],
                cont["div_rms"],
                cont["rel_div_defect"],
                math.log1p(cont["kinetic_energy_mean"]),
            ],
            dtype=np.float64,
        )
        p_ratio = max(float(p2) / max(float(p1), 1e-6), 1e-6)
        rho_ratio = max(float(rho2) / max(float(rho1), 1e-6), 1e-6)
        M1 = rh["M1"]
        M2 = rh["M2"]
        ds = rh["delta_s_cv"]
        shock_state = np.array(
            [
                M1,
                M2,
                M1 - 1.0,
                1.0 - M2,
                math.log(rho_ratio),
                math.log(p_ratio),
                float(u2) / max(abs(float(u1)), 1e-6),
                float(gamma),
                min(p_ratio, 10.0) / 2.0,
                min(rho_ratio, 10.0) / 2.0,
            ],
            dtype=np.float64,
        )
        shock_res = np.array(
            [
                rh["rel_mass_defect"],
                rh["rel_mom_defect"],
                rh["rel_energy_defect"],
                rh["max_rh_defect"],
                ds * 4.0,
                -ds * 4.0,
                max(0.0, -ds) * 5.0,
                max(0.0, 1.0 - M1) * 3.0,
                max(0.0, M2 - 1.0) * 3.0,
                rh["rh_exact_p_diff"],
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                np.clip(div_flat, -5.0, 5.0).astype(np.float32),      # 16
                np.clip(vort_flat, -5.0, 5.0).astype(np.float32),     # 8
                np.clip(cont_stats, -5.0, 5.0).astype(np.float32),    # 4
                np.clip(shock_state, -5.0, 5.0).astype(np.float32),   # 10
                np.clip(shock_res, -5.0, 5.0).astype(np.float32),     # 10
            ],
            axis=0,
        )  # 48

# --- NashVCGIncentiveKernel ---
class NashVCGIncentiveKernel:
    """Exact normal-form Nash best-response regret & VCG Clarke-pivot truthfulness verifier."""

    @staticmethod
    def verify_bimatrix_nash(
        U1: np.ndarray,
        U2: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        *,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify exact Nash equilibrium best-response stability for bimatrix game (U1, U2)."""
        A = np.asarray(U1, dtype=np.float64)
        B = np.asarray(U2, dtype=np.float64)
        px = np.asarray(x, dtype=np.float64).reshape(-1)
        py = np.asarray(y, dtype=np.float64).reshape(-1)
        if A.ndim != 2 or A.shape != B.shape or px.size != A.shape[0] or py.size != A.shape[1]:
            raise ValueError(f"Dimension mismatch: U1={A.shape}, U2={B.shape}, x={px.shape}, y={py.shape}")

        simplex_defect = (
            abs(float(np.sum(px)) - 1.0)
            + abs(float(np.sum(py)) - 1.0)
            + float(np.sum(np.maximum(0.0, -px)))
            + float(np.sum(np.maximum(0.0, -py)))
        )
        p1_action_payoffs = A @ py
        p2_action_payoffs = px @ B
        u1_val = float(px @ p1_action_payoffs)
        u2_val = float(p2_action_payoffs @ py)
        br1 = float(np.max(p1_action_payoffs))
        br2 = float(np.max(p2_action_payoffs))
        regret_1 = max(0.0, br1 - u1_val)
        regret_2 = max(0.0, br2 - u2_val)
        nash_regret = max(regret_1, regret_2)
        is_nash = (simplex_defect <= tol) and (nash_regret <= tol)
        return {
            "u1_expected": u1_val,
            "u2_expected": u2_val,
            "p1_advantages": p1_action_payoffs - u1_val,
            "p2_advantages": p2_action_payoffs - u2_val,
            "regret_p1": regret_1,
            "regret_p2": regret_2,
            "nash_regret": nash_regret,
            "simplex_defect": simplex_defect,
            "is_nash": is_nash,
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def find_pure_nash_equilibria(U1: np.ndarray, U2: np.ndarray, *, tol: float = 1e-9) -> list[tuple[int, int]]:
        """Enumerate all pure-strategy Nash equilibria (i, j) of a finite bimatrix game."""
        A = np.asarray(U1, dtype=np.float64)
        B = np.asarray(U2, dtype=np.float64)
        col_max_A = np.max(A, axis=0)
        row_max_B = np.max(B, axis=1)
        eqs: list[tuple[int, int]] = []
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if A[i, j] >= col_max_A[j] - tol and B[i, j] >= row_max_B[i] - tol:
                    eqs.append((i, j))
        return eqs

    @classmethod
    def solve_2x2_mixed_nash(cls, U1: np.ndarray, U2: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Exact closed-form completely mixed Nash equilibrium solver for non-degenerate 2x2 games."""
        A = np.asarray(U1, dtype=np.float64)
        B = np.asarray(U2, dtype=np.float64)
        if A.shape != (2, 2) or B.shape != (2, 2):
            raise ValueError("Expected 2x2 payoff matrices")
        denom_y = (A[0, 0] - A[1, 0]) - (A[0, 1] - A[1, 1])
        denom_x = (B[0, 0] - B[0, 1]) - (B[1, 0] - B[1, 1])
        if abs(denom_y) < 1e-12 or abs(denom_x) < 1e-12:
            return None
        q = (A[1, 1] - A[0, 1]) / denom_y
        p = (B[1, 1] - B[1, 0]) / denom_x
        if 0.0 < p < 1.0 and 0.0 < q < 1.0:
            x = np.array([p, 1.0 - p], dtype=np.float64)
            y = np.array([q, 1.0 - q], dtype=np.float64)
            if cls.verify_bimatrix_nash(A, B, x, y, tol=1e-9)["is_nash"]:
                return x, y
        return None

    @staticmethod
    def compute_vcg_auction(
        bids: Sequence[float] | np.ndarray,
        slot_weights: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Exact welfare-maximizing allocation & Clarke pivot VCG payments for K-bidder slot auction.

        Handles single-item Vickrey (`[1,0,0,0]`), k-unit (`[1,1,0,0]`), and sponsored-search
        monotone position auctions (`w_0 >= w_1 >= ... >= w_{K-1} >= 0`).
        """
        b = np.asarray(bids, dtype=np.float64).reshape(-1)
        w = np.sort(np.asarray(slot_weights, dtype=np.float64).reshape(-1))[::-1]
        k = b.size
        if w.size != k:
            raise ValueError(f"slot_weights length {w.size} must equal number of bidders {k}")
        if np.any(w < -1e-12):
            raise ValueError("slot_weights must be non-negative")
        w = np.maximum(w, 0.0)

        # Deterministic tie-break by index
        order = sorted(range(k), key=lambda idx: (-b[idx], idx))
        alloc = np.zeros(k, dtype=np.float64)
        for rank, bidder in enumerate(order):
            alloc[bidder] = w[rank]

        # Exact Clarke pivot: p_i = max_{x} sum_{j != i} b_j x_j - sum_{j != i} b_j x_j*(b)
        payments = np.zeros(k, dtype=np.float64)
        total_reported_welfare = float(np.dot(b, alloc))
        for i in range(k):
            others_with_i = total_reported_welfare - b[i] * alloc[i]
            others_bids = sorted([b[j] for j in range(k) if j != i], reverse=True)
            others_without_i = float(sum(others_bids[r] * w[r] for r in range(k - 1)))
            payments[i] = max(0.0, others_without_i - others_with_i)

        return {
            "allocation": alloc,
            "payments": payments,
            "social_welfare": total_reported_welfare,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def audit_mechanism_dsic(
        cls,
        true_values: Sequence[float] | np.ndarray,
        slot_weights: Sequence[float] | np.ndarray,
        pricing_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        """Directly test dominant-strategy truthfulness (DSIC) & IR via unilateral bid deviations."""
        v = np.asarray(true_values, dtype=np.float64).reshape(-1)
        w = np.sort(np.asarray(slot_weights, dtype=np.float64).reshape(-1))[::-1]
        k = v.size
        alloc_truth, pay_truth = pricing_fn(v.copy(), w)
        util_truth = v * alloc_truth - pay_truth
        ir_violation = float(np.max(np.maximum(0.0, -util_truth)))

        # Candidate critical deviation bids: 0, each opponent's value +/- eps, fractions of v_i, and overbids
        max_gain = 0.0
        best_dev: dict[str, Any] | None = None
        eps = 1e-4
        for i in range(k):
            candidates: set[float] = {0.0, max(0.0, v[i] * 0.5), v[i] * 1.5, float(np.max(v)) + 1.0}
            for j in range(k):
                if j == i:
                    continue
                candidates.add(max(0.0, v[j] - eps))
                candidates.add(v[j] + eps)
                candidates.add(0.5 * (v[i] + v[j]))
            for cand in candidates:
                b_dev = v.copy()
                b_dev[i] = cand
                a_dev, p_dev = pricing_fn(b_dev, w)
                u_dev = float(v[i] * a_dev[i] - p_dev[i])
                gain = u_dev - float(util_truth[i])
                if gain > max_gain + 1e-12:
                    max_gain = gain
                    best_dev = {
                        "bidder": i,
                        "true_value": float(v[i]),
                        "deviating_bid": float(cand),
                        "truthful_utility": float(util_truth[i]),
                        "deviating_utility": u_dev,
                        "misreport_gain": float(gain),
                    }

        return {
            "truthful_allocation": alloc_truth,
            "truthful_payments": pay_truth,
            "truthful_utilities": util_truth,
            "ir_violation": ir_violation,
            "max_misreport_gain": max_gain,
            "is_dsic_truthful": (max_gain <= 1e-4) and (ir_violation <= 1e-4),
            "best_deviation": best_dev,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def verify_vcg_payments(
        cls,
        true_values: Sequence[float] | np.ndarray,
        slot_weights: Sequence[float] | np.ndarray,
        claimed_payments: Sequence[float] | np.ndarray,
        *,
        tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Compare claimed payments against exact VCG Clarke pivot & compute exact shading/IR defect."""
        v = np.asarray(true_values, dtype=np.float64).reshape(-1)
        w = np.sort(np.asarray(slot_weights, dtype=np.float64).reshape(-1))[::-1]
        p = np.asarray(claimed_payments, dtype=np.float64).reshape(-1)
        vcg = cls.compute_vcg_auction(v, w)
        p_vcg = vcg["payments"]
        alloc = vcg["allocation"]

        payment_diff = p - p_vcg
        vcg_payment_defect = float(np.max(np.abs(payment_diff)))
        utilities = v * alloc - p
        ir_violation = float(np.max(np.maximum(0.0, -utilities)))
        # Any deviation from Clarke pivot creates an exact unilateral incentive defect of at least |p_i - p_i^VCG|
        # (overcharging above p_vcg incentivizes shading down; undercharging below p_vcg incentivizes overbidding).
        incentive_defect = max(vcg_payment_defect, ir_violation)
        return {
            "vcg_payments": p_vcg,
            "claimed_payments": p,
            "payment_diff": payment_diff,
            "allocation": alloc,
            "utilities": utilities,
            "vcg_payment_defect": vcg_payment_defect,
            "ir_violation": ir_violation,
            "incentive_defect": incentive_defect,
            "is_vcg_truthful": incentive_defect <= tol,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_game_and_vcg(
        cls,
        U1: np.ndarray,
        U2: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        true_values: Sequence[float] | np.ndarray,
        slot_weights: Sequence[float] | np.ndarray,
        claimed_payments: Sequence[float] | np.ndarray,
        *,
        tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Jointly audit bimatrix Nash stability & VCG dominant-strategy truthfulness."""
        nash = cls.verify_bimatrix_nash(U1, U2, x, y, tol=tol)
        vcg = cls.verify_vcg_payments(true_values, slot_weights, claimed_payments, tol=tol)
        if nash["is_nash"] and vcg["is_vcg_truthful"]:
            regime = 0  # NASH_STABLE_AND_VCG_TRUTHFUL
        elif (not nash["is_nash"]) and vcg["is_vcg_truthful"]:
            regime = 1  # NASH_UNSTABLE_DEVIATION
        elif nash["is_nash"] and (not vcg["is_vcg_truthful"]):
            regime = 2  # VCG_INCENTIVE_VIOLATION
        else:
            regime = 3  # DUAL_NASH_AND_VCG_VIOLATION

        return {
            "nash": {k: val for k, val in nash.items() if k not in ("p1_advantages", "p2_advantages")},
            "vcg": {k: val for k, val in vcg.items() if k not in ("vcg_payments", "claimed_payments", "payment_diff", "allocation", "utilities")},
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        U1: np.ndarray,
        U2: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        true_values: Sequence[float] | np.ndarray,
        slot_weights: Sequence[float] | np.ndarray,
        claimed_payments: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Build 48-D strategic & mechanism-design observable vector (3x3 bimatrix + 4-bidder VCG)."""
        A = np.asarray(U1, dtype=np.float64)
        B = np.asarray(U2, dtype=np.float64)
        px = np.asarray(x, dtype=np.float64).reshape(-1)
        py = np.asarray(y, dtype=np.float64).reshape(-1)
        v = np.asarray(true_values, dtype=np.float64).reshape(-1)
        p = np.asarray(claimed_payments, dtype=np.float64).reshape(-1)

        nash = cls.verify_bimatrix_nash(A, B, px, py)
        vcg = cls.verify_vcg_payments(v, slot_weights, p)
        v_scale = max(float(np.max(np.abs(v))), 1.0)

        nash_stats = np.array(
            [nash["regret_p1"], nash["regret_p2"], nash["nash_regret"], nash["simplex_defect"]],
            dtype=np.float64,
        )
        vcg_stats = np.array(
            [vcg["vcg_payment_defect"] / v_scale, vcg["incentive_defect"] / v_scale],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                np.clip(A.reshape(-1) / 3.0, -5.0, 5.0).astype(np.float32),          # 9
                np.clip(B.reshape(-1) / 3.0, -5.0, 5.0).astype(np.float32),          # 9
                np.clip(px, -5.0, 5.0).astype(np.float32),                           # 3
                np.clip(py, -5.0, 5.0).astype(np.float32),                           # 3
                np.clip(nash["p1_advantages"], -5.0, 5.0).astype(np.float32),        # 3
                np.clip(nash["p2_advantages"], -5.0, 5.0).astype(np.float32),        # 3
                np.clip(nash_stats, -5.0, 5.0).astype(np.float32),                   # 4
                np.clip(v / v_scale, -5.0, 5.0).astype(np.float32),                  # 4
                np.clip(p / v_scale, -5.0, 5.0).astype(np.float32),                  # 4
                np.clip(vcg["payment_diff"] / v_scale, -5.0, 5.0).astype(np.float32),  # 4
                np.clip(vcg_stats, -5.0, 5.0).astype(np.float32),                    # 2
            ],
            axis=0,
        )  # 48

# --- ProteinChiralityRamachandranKernel ---
class ProteinChiralityRamachandranKernel:
    """Exact structural biology SO(3) chirality, C_alpha tetrahedral volume & Ramachandran verifier."""

    # Canonical Ramachandran allowed basins: (name, phi_deg, psi_deg, sigma_phi_deg, sigma_psi_deg)
    RAMACHANDRAN_BASINS: tuple[tuple[str, float, float, float, float], ...] = (
        ("alpha_R", -60.0, -45.0, 35.0, 35.0),
        ("beta_sheet", -125.0, 135.0, 45.0, 40.0),
        ("ppII", -70.0, 145.0, 28.0, 30.0),
        ("alpha_L", 58.0, 42.0, 22.0, 25.0),
    )

    # Canonical L-amino-acid local C_alpha frame vectors [N-CA, C-CA, CB-CA] (Angstroms, Engh-Huber)
    # Signed chiral volume det([u_N, u_C, u_CB]) > 0 strictly for natural L-amino acids.
    CANONICAL_L_CA_FRAME: np.ndarray = np.array(
        [
            [-1.190, 0.000, 1.242],   # x-components of N-CA, C-CA, CB-CA
            [-0.687, 1.445, -0.717],  # y-components
            [-0.488, -0.488, -0.506], # z-components
        ],
        dtype=np.float64,
    )

    @staticmethod
    def wrap_angle_deg(angle_deg: float) -> float:
        """Wrap angle in degrees strictly to (-180, 180]."""
        val = ((float(angle_deg) + 180.0) % 360.0) - 180.0
        return 180.0 if val <= -180.0 else val

    @staticmethod
    def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Exact IUPAC signed dihedral angle (degrees) for 4 atomic coordinates (p0, p1, p2, p3)."""
        a0 = np.asarray(p0, dtype=np.float64)
        a1 = np.asarray(p1, dtype=np.float64)
        a2 = np.asarray(p2, dtype=np.float64)
        a3 = np.asarray(p3, dtype=np.float64)
        b0 = a0 - a1
        b1 = a2 - a1
        b2 = a3 - a2
        b1_norm = float(np.linalg.norm(b1))
        if b1_norm < 1e-12:
            raise ValueError("Degenerate central bond vector for dihedral angle")
        b1_u = b1 / b1_norm
        v = b0 - float(np.dot(b0, b1_u)) * b1_u
        w = b2 - float(np.dot(b2, b1_u)) * b1_u
        x = float(np.dot(v, w))
        y = float(np.dot(np.cross(b1_u, v), w))
        return math.degrees(math.atan2(y, x))

    @staticmethod
    def signed_chiral_volume(
        n_pos: np.ndarray,
        ca_pos: np.ndarray,
        c_pos: np.ndarray,
        cb_pos: np.ndarray,
    ) -> dict[str, Any]:
        """Exact C_alpha tetrahedral signed chiral volume V_chi = ((N-CA) x (C-CA)) . (CB-CA).

        Positive (> 0) for natural L-amino acids; negative (< 0) for mirror D-amino acids.
        """
        u_n = np.asarray(n_pos, dtype=np.float64) - np.asarray(ca_pos, dtype=np.float64)
        u_c = np.asarray(c_pos, dtype=np.float64) - np.asarray(ca_pos, dtype=np.float64)
        u_cb = np.asarray(cb_pos, dtype=np.float64) - np.asarray(ca_pos, dtype=np.float64)
        vol = float(np.dot(np.cross(u_n, u_c), u_cb))
        denom = max(float(np.linalg.norm(u_n) * np.linalg.norm(u_c) * np.linalg.norm(u_cb)), 1e-12)
        norm_vol = vol / denom
        return {
            "signed_volume": vol,
            "normalized_chiral_index": norm_vol,
            "chirality_label": "L_AMINO_ACID" if vol > 0.0 else "D_AMINO_ACID_MIRROR",
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def build_residue_backbone_atoms(
        cls,
        phi_deg: float,
        psi_deg: float,
        *,
        chiral_sign: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Construct 3D peptide coordinates (C_prev, N, CA, C, N_next, CB) realizing exact (phi, psi) & chirality."""
        # Place N at (-d_NCa, 0, 0), CA at (0, 0, 0), and C in xy-plane with angle tau(N-CA-C) = 111.2 deg
        d_nc = 1.329
        d_nca = 1.458
        d_cac = 1.525
        d_cb = 1.521
        tau = math.radians(111.2)
        ang_c_n_ca = math.radians(121.7)
        ang_ca_c_n = math.radians(116.2)

        ca = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        n_atom = np.array([-d_nca, 0.0, 0.0], dtype=np.float64)
        # Bond CA->N is along (-1, 0, 0); angle(N-CA-C) = tau => CA->C has x = -cos(tau), y = sin(tau)
        c_atom = np.array([-d_cac * math.cos(tau), d_cac * math.sin(tau), 0.0], dtype=np.float64)

        def _place_fourth(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, bond_len: float, bond_ang: float, dih_deg: float) -> np.ndarray:
            # Place p3 at distance bond_len from p2, angle(p1-p2-p3) = bond_ang, dihedral(p0,p1,p2,p3) = dih_deg
            e1 = (p2 - p1) / float(np.linalg.norm(p2 - p1))
            u0 = p0 - p1
            e2_raw = u0 - float(np.dot(u0, e1)) * e1
            e2 = e2_raw / float(np.linalg.norm(e2_raw))
            e3 = np.cross(e1, e2)
            dh = math.radians(dih_deg)
            direction = -math.cos(bond_ang) * e1 + math.sin(bond_ang) * (math.cos(dh) * e2 + math.sin(dh) * e3)
            return p2 + bond_len * direction

        # dihedral(C_prev, N, CA, C) == phi_deg  <=> dihedral(C, CA, N, C_prev) == phi_deg (dihedral is symmetric under reversal!)
        c_prev = _place_fourth(c_atom, ca, n_atom, d_nc, ang_c_n_ca, phi_deg)
        # dihedral(N, CA, C, N_next) == psi_deg
        n_next = _place_fourth(n_atom, ca, c_atom, d_nc, ang_ca_c_n, psi_deg)
        # Place CB at tetrahedral improper angle (+122.5 deg for L-amino acid, -122.5 deg for D-amino acid)
        u_n = n_atom / float(np.linalg.norm(n_atom))
        u_c = c_atom / float(np.linalg.norm(c_atom))
        bis = -(u_n + u_c)
        bis /= float(np.linalg.norm(bis))
        out_normal = np.cross(u_n, u_c)
        out_normal /= float(np.linalg.norm(out_normal))
        # ((u_n x u_c) . cb) has sign matching chiral_sign
        half_tet = math.radians(54.7356)
        cb = d_cb * (math.cos(half_tet) * bis + float(math.copysign(1.0, chiral_sign)) * math.sin(half_tet) * out_normal)

        return {
            "C_prev": c_prev,
            "N": n_atom,
            "CA": ca,
            "C": c_atom,
            "N_next": n_next,
            "CB": cb,
        }

    @classmethod
    def check_ramachandran_pair(cls, phi_deg: float, psi_deg: float) -> dict[str, Any]:
        """Evaluate periodic toroidal Mahalanobis distance to all canonical Ramachandran allowed basins."""
        phi = cls.wrap_angle_deg(phi_deg)
        psi = cls.wrap_angle_deg(psi_deg)
        basin_dists: dict[str, float] = {}
        for name, c_phi, c_psi, s_phi, s_psi in cls.RAMACHANDRAN_BASINS:
            d_phi = cls.wrap_angle_deg(phi - c_phi)
            d_psi = cls.wrap_angle_deg(psi - c_psi)
            basin_dists[name] = math.sqrt((d_phi / s_phi) ** 2 + (d_psi / s_psi) ** 2)
        best_basin = min(basin_dists, key=basin_dists.get)
        min_dist = basin_dists[best_basin]
        return {
            "phi_deg": phi,
            "psi_deg": psi,
            "nearest_basin": best_basin,
            "min_basin_dist": min_dist,
            "basin_dists": basin_dists,
            "is_allowed": min_dist <= 1.0,
        }

    @classmethod
    def verify_so3_frame(cls, R: np.ndarray, *, tol: float = 1e-3) -> dict[str, Any]:
        """Verify SO(3) proper rotation (R^T R = I, det R = +1) vs mirror reflection (det R = -1)."""
        M = np.asarray(R, dtype=np.float64)
        if M.shape != (3, 3):
            raise ValueError(f"Expected 3x3 frame matrix, got {M.shape}")
        gram_err = M.T @ M - np.eye(3, dtype=np.float64)
        ortho_defect = float(np.linalg.norm(gram_err, ord="fro"))
        det_R = float(np.linalg.det(M))
        sv = np.linalg.svd(M, compute_uv=False)
        min_sv = float(np.min(sv))
        # Transform canonical L-amino-acid C_alpha frame by R: signed volume scales by det(R)
        transformed_frame = M @ cls.CANONICAL_L_CA_FRAME
        chiral_vol = float(np.linalg.det(transformed_frame))
        is_orthogonal = ortho_defect <= tol
        is_proper_so3 = is_orthogonal and (abs(det_R - 1.0) <= tol)
        is_mirror_o3 = is_orthogonal and (abs(det_R + 1.0) <= tol)
        return {
            "gram_err": gram_err,
            "ortho_defect": ortho_defect,
            "det_R": det_R,
            "min_sv": min_sv,
            "signed_chiral_volume": chiral_vol,
            "is_orthogonal": is_orthogonal,
            "is_proper_so3": is_proper_so3,
            "is_mirror_reflection": is_mirror_o3,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_protein_geometry(
        cls,
        R: np.ndarray,
        phi_psi_pairs: Sequence[tuple[float, float]],
        *,
        ortho_tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Jointly evaluate SO(3) frame chirality & multi-residue Ramachandran allowed-basin geometry."""
        fr = cls.verify_so3_frame(R, tol=ortho_tol)
        rama_list = [cls.check_ramachandran_pair(phi, psi) for phi, psi in phi_psi_pairs]
        max_dist = max(r["min_basin_dist"] for r in rama_list)
        mean_dist = float(np.mean([r["min_basin_dist"] for r in rama_list]))
        all_allowed = all(r["is_allowed"] for r in rama_list)

        if not fr["is_orthogonal"]:
            regime = 3  # NON_ORTHOGONAL_OR_DISTORTED_FRAME
        elif fr["det_R"] < 0.0:
            regime = 1  # MIRROR_CHIRALITY_INVERSION
        elif not all_allowed:
            regime = 2  # RAMACHANDRAN_STERIC_CLASH
        else:
            regime = 0  # PROPER_SO3_RAMACHANDRAN_ALLOWED

        return {
            "frame": {k: val for k, val in fr.items() if k != "gram_err"},
            "ramachandran_residues": rama_list,
            "max_basin_dist": max_dist,
            "mean_basin_dist": mean_dist,
            "all_ramachandran_allowed": all_allowed,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(cls, R: np.ndarray, phi_psi_pairs: Sequence[tuple[float, float]]) -> np.ndarray:
        """Build 48-D geometric observable vector for 3x3 backbone frame + 4 residue (phi, psi) pairs."""
        M = np.asarray(R, dtype=np.float64)
        fr = cls.verify_so3_frame(M)
        pairs = list(phi_psi_pairs)[:4]
        while len(pairs) < 4:
            pairs.append((-60.0, -45.0))
        rama_list = [cls.check_ramachandran_pair(phi, psi) for phi, psi in pairs]

        frame_stats = np.array(
            [
                fr["det_R"],
                fr["det_R"] - 1.0,
                fr["det_R"] + 1.0,
                fr["ortho_defect"],
                fr["signed_chiral_volume"] / 3.0,
                fr["min_sv"],
            ],
            dtype=np.float64,
        )
        res_feats: list[float] = []
        for r in rama_list:
            pr = math.radians(r["phi_deg"])
            sr = math.radians(r["psi_deg"])
            res_feats.extend([math.cos(pr), math.sin(pr), math.cos(sr), math.sin(sr), min(r["min_basin_dist"], 5.0)])
        agg_stats = np.array(
            [
                min(max(r["min_basin_dist"] for r in rama_list), 5.0),
                min(float(np.mean([r["min_basin_dist"] for r in rama_list])), 5.0),
                min(min(r["basin_dists"]["alpha_R"] for r in rama_list), 5.0),
                min(min(r["basin_dists"]["beta_sheet"] for r in rama_list), 5.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                np.clip(M.reshape(-1), -5.0, 5.0).astype(np.float32),                 # 9
                np.clip(fr["gram_err"].reshape(-1), -5.0, 5.0).astype(np.float32),    # 9
                np.clip(frame_stats, -5.0, 5.0).astype(np.float32),                   # 6
                np.clip(np.array(res_feats, dtype=np.float64), -5.0, 5.0).astype(np.float32),  # 20
                np.clip(agg_stats, -5.0, 5.0).astype(np.float32),                     # 4
            ],
            axis=0,
        )  # 48

# --- RooflineHardwareFeasibilityKernel ---
class RooflineHardwareFeasibilityKernel:
    """Exact Williams-Waterman-Patterson compute/memory roofline & VRAM/PCIe feasibility sentinel."""

    # Reference accelerator hardware profiles: (peak_tflops, mem_bw_gbs, vram_gb, pcie_bw_gbs)
    HARDWARE_PROFILES: dict[str, tuple[float, float, float, float]] = {
        "rtx_4090_fp16": (165.2, 1008.0, 24.0, 32.0),
        "rtx_5090_fp16": (209.5, 1792.0, 32.0, 64.0),
        "a100_80gb_fp16": (312.0, 2039.0, 80.0, 32.0),
        "h100_sxm_fp16": (989.0, 3350.0, 80.0, 64.0),
        "b200_fp16": (2250.0, 8000.0, 192.0, 128.0),
    }

    @staticmethod
    def transformer_decode_workload(
        n_params_b: float,
        *,
        n_layers: int = 64,
        n_kv_heads: int = 8,
        head_dim: int = 128,
        seq_len: int = 4096,
        batch_size: int = 1,
        tokens_per_step: int = 1,
        bytes_per_param: float = 2.0,
        bytes_per_kv: float = 2.0,
        pcie_offload_fraction: float = 0.0,
    ) -> dict[str, float]:
        """Exact transformer decode/prefill FLOPs, HBM bytes, KV cache footprint & PCIe bytes."""
        n_params = float(n_params_b) * 1e9
        n_tok = float(batch_size * tokens_per_step)
        # Forward GEMM FLOPs ~ 2 * N_params * tokens + attention 4 * L * B * T * S * d_model_kv_equiv
        flops = 2.0 * n_params * n_tok + 4.0 * n_layers * batch_size * tokens_per_step * seq_len * (n_kv_heads * head_dim)
        weights_bytes = n_params * bytes_per_param
        kv_bytes = 2.0 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * bytes_per_kv
        act_bytes = 2.0 * batch_size * tokens_per_step * max(1024, n_kv_heads * head_dim) * 4.0 * n_layers
        bytes_moved = weights_bytes + kv_bytes + act_bytes
        pcie_bytes = float(pcie_offload_fraction) * (weights_bytes + kv_bytes)
        return {
            "flops": flops,
            "bytes_moved": bytes_moved,
            "pcie_bytes": pcie_bytes,
            "weights_gb": weights_bytes / 1e9,
            "kv_cache_gb": kv_bytes / 1e9,
            "activation_gb": act_bytes / 1e9,
        }

    @staticmethod
    def evaluate_roofline(
        flops: float,
        bytes_moved: float,
        pcie_bytes: float,
        weights_gb: float,
        kv_cache_gb: float,
        activation_gb: float,
        *,
        peak_tflops: float,
        mem_bw_gbs: float,
        vram_gb: float,
        pcie_bw_gbs: float,
    ) -> dict[str, Any]:
        """Exact compute/memory roofline, attainable TFLOP/s, VRAM OOM & PCIe stall audit."""
        fl = max(float(flops), 1.0)
        bm = max(float(bytes_moved), 1.0)
        pb = max(float(pcie_bytes), 0.0)
        pt = max(float(peak_tflops), 1e-6)
        mb = max(float(mem_bw_gbs), 1e-6)
        vr = max(float(vram_gb), 1e-6)
        pcie_b = max(float(pcie_bw_gbs), 1e-6)

        ai = fl / bm  # FLOPs / byte
        ridge_ai = (pt * 1000.0) / mb  # (TFLOP/s * 1e12) / (GB/s * 1e9) = FLOPs / byte
        attainable_tflops = min(pt, (ai * mb) / 1000.0)

        t_compute_ms = (fl / (pt * 1e12)) * 1e3
        t_mem_ms = (bm / (mb * 1e9)) * 1e3
        t_kernel_ms = max(t_compute_ms, t_mem_ms)
        t_pcie_ms = (pb / (pcie_b * 1e9)) * 1e3
        t_total_ms = t_kernel_ms + t_pcie_ms
        t_overlapped_ms = max(t_kernel_ms, t_pcie_ms)

        vram_req_gb = float(weights_gb) + float(kv_cache_gb) + float(activation_gb)
        vram_util = vram_req_gb / vr
        vram_headroom_gb = vr - vram_req_gb
        pcie_fraction = t_pcie_ms / max(t_total_ms, 1e-12)
        pcie_to_kernel = t_pcie_ms / max(t_kernel_ms, 1e-12)
        effective_tflops = (fl / 1e12) / max(t_total_ms / 1e3, 1e-12)

        is_oom = vram_req_gb > vr
        is_pcie_bound = (not is_oom) and (t_pcie_ms > t_kernel_ms)
        is_compute_bound = (not is_oom) and (not is_pcie_bound) and (ai >= ridge_ai)
        is_memory_bound = (not is_oom) and (not is_pcie_bound) and (ai < ridge_ai)

        if is_oom:
            regime = 3  # VRAM_OOM_INFEASIBLE
        elif is_pcie_bound:
            regime = 2  # PCIE_INTERCONNECT_BOUND
        elif is_compute_bound:
            regime = 0  # COMPUTE_BOUND_FEASIBLE
        else:
            regime = 1  # MEMORY_BW_BOUND_FEASIBLE

        return {
            "arithmetic_intensity": ai,
            "ridge_point_ai": ridge_ai,
            "ai_to_ridge_ratio": ai / ridge_ai,
            "attainable_tflops": attainable_tflops,
            "effective_tflops_with_pcie": effective_tflops,
            "compute_efficiency": attainable_tflops / pt,
            "t_compute_ms": t_compute_ms,
            "t_mem_ms": t_mem_ms,
            "t_kernel_ms": t_kernel_ms,
            "t_pcie_ms": t_pcie_ms,
            "t_total_ms": t_total_ms,
            "t_overlapped_ms": t_overlapped_ms,
            "vram_required_gb": vram_req_gb,
            "vram_utilization": vram_util,
            "vram_headroom_gb": vram_headroom_gb,
            "pcie_fraction": pcie_fraction,
            "pcie_to_kernel_ratio": pcie_to_kernel,
            "is_oom": is_oom,
            "is_pcie_bound": is_pcie_bound,
            "is_compute_bound": is_compute_bound,
            "is_memory_bound": is_memory_bound,
            "is_feasible": not is_oom,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        flops: float,
        bytes_moved: float,
        pcie_bytes: float,
        weights_gb: float,
        kv_cache_gb: float,
        activation_gb: float,
        *,
        peak_tflops: float,
        mem_bw_gbs: float,
        vram_gb: float,
        pcie_bw_gbs: float,
    ) -> np.ndarray:
        """Build 48-D hardware roofline & VRAM/PCIe observable feature vector."""
        ev = cls.evaluate_roofline(
            flops,
            bytes_moved,
            pcie_bytes,
            weights_gb,
            kv_cache_gb,
            activation_gb,
            peak_tflops=peak_tflops,
            mem_bw_gbs=mem_bw_gbs,
            vram_gb=vram_gb,
            pcie_bw_gbs=pcie_bw_gbs,
        )
        log_ai_ratio = math.log10(max(ev["ai_to_ridge_ratio"], 1e-6))
        log_pcie_ratio = math.log10(max(ev["pcie_to_kernel_ratio"], 1e-6))
        vram_excess = ev["vram_utilization"] - 1.0
        t_tot = max(ev["t_total_ms"], 1e-12)

        hw_vec = np.array(
            [
                math.log10(max(peak_tflops, 1e-3)),
                math.log10(max(mem_bw_gbs, 1e-3)),
                math.log10(max(vram_gb, 1e-3)),
                math.log10(max(pcie_bw_gbs, 1e-3)),
                math.log10(max(ev["ridge_point_ai"], 1e-3)),
                math.log10(max(mem_bw_gbs / max(pcie_bw_gbs, 1e-3), 1e-3)),
                vram_gb / 100.0,
                peak_tflops / 1000.0,
            ],
            dtype=np.float64,
        )  # 8
        wl_vec = np.array(
            [
                math.log10(max(flops, 1.0)) / 4.0,
                math.log10(max(bytes_moved, 1.0)) / 4.0,
                math.log10(max(ev["arithmetic_intensity"], 1e-6)),
                math.log10(max(pcie_bytes, 1.0)) / 4.0,
                weights_gb / max(vram_gb, 1e-3),
                kv_cache_gb / max(vram_gb, 1e-3),
                activation_gb / max(vram_gb, 1e-3),
                ev["vram_utilization"],
            ],
            dtype=np.float64,
        )  # 8
        roof_vec = np.array(
            [
                log_ai_ratio,
                math.tanh(log_ai_ratio * 2.0),
                min(ev["ai_to_ridge_ratio"], 5.0),
                min(1.0 / max(ev["ai_to_ridge_ratio"], 1e-3), 5.0),
                ev["compute_efficiency"],
                ev["effective_tflops_with_pcie"] / max(peak_tflops, 1e-6),
                math.log10(max(ev["t_compute_ms"], 1e-9)),
                math.log10(max(ev["t_mem_ms"], 1e-9)),
                math.log10(max(ev["t_kernel_ms"], 1e-9)),
                math.log10(max(ev["t_pcie_ms"], 1e-9)),
                log_pcie_ratio,
                math.tanh(log_pcie_ratio * 2.0),
            ],
            dtype=np.float64,
        )  # 12
        margin_vec = np.array(
            [
                ev["pcie_fraction"],
                ev["pcie_fraction"] - 0.5,
                ev["t_compute_ms"] / t_tot,
                ev["t_mem_ms"] / t_tot,
                ev["t_kernel_ms"] / t_tot,
                ev["t_pcie_ms"] / t_tot,
                vram_excess,
                math.tanh(vram_excess * 4.0),
                max(0.0, vram_excess),
                max(0.0, -vram_excess),
                ev["vram_headroom_gb"] / max(vram_gb, 1e-3),
                math.log10(max(ev["vram_utilization"], 1e-4)),
                max(0.0, log_ai_ratio),
                max(0.0, -log_ai_ratio),
                max(0.0, log_pcie_ratio),
                max(0.0, -log_pcie_ratio),
                ev["t_overlapped_ms"] / t_tot,
                (ev["t_compute_ms"] - ev["t_mem_ms"]) / max(ev["t_kernel_ms"], 1e-12),
                (ev["t_pcie_ms"] - ev["t_kernel_ms"]) / t_tot,
                min(ev["pcie_to_kernel_ratio"], 5.0),
            ],
            dtype=np.float64,
        )  # 20
        return np.concatenate(
            [
                np.clip(hw_vec, -5.0, 5.0).astype(np.float32),
                np.clip(wl_vec, -5.0, 5.0).astype(np.float32),
                np.clip(roof_vec, -5.0, 5.0).astype(np.float32),
                np.clip(margin_vec, -5.0, 5.0).astype(np.float32),
            ],
            axis=0,
        )  # 48

# --- BFTQuorumIntersectionKernel ---
class BFTQuorumIntersectionKernel:
    """Exact Byzantine Fault-Tolerant consensus n >= 3f + 1 & quorum-intersection safety verifier."""

    @staticmethod
    def verify_weighted_bft_quorums(
        stakes: Sequence[float] | np.ndarray,
        byzantine_indices: Sequence[int],
        quorum1_indices: Sequence[int],
        quorum2_indices: Sequence[int],
    ) -> dict[str, Any]:
        """Exact weighted-stake BFT (Tendermint / Casper FFG) 2/3 supermajority intersection check."""
        w = np.asarray(stakes, dtype=np.float64).reshape(-1)
        if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("Validator stakes must be non-negative with positive total")
        total_w = float(np.sum(w))
        byz = set(int(i) for i in byzantine_indices)
        q1 = set(int(i) for i in quorum1_indices)
        q2 = set(int(i) for i in quorum2_indices)
        inter = q1 & q2
        honest_inter = inter - byz

        w_byz = float(sum(w[i] for i in byz))
        w_q1 = float(sum(w[i] for i in q1))
        w_q2 = float(sum(w[i] for i in q2))
        w_inter = float(sum(w[i] for i in inter))
        w_honest_inter = float(sum(w[i] for i in honest_inter))
        pigeonhole_honest_lb = w_q1 + w_q2 - total_w - w_byz

        return {
            "total_stake": total_w,
            "byzantine_stake": w_byz,
            "byzantine_fraction": w_byz / total_w,
            "threshold_3f_safe": w_byz < (total_w / 3.0) - 1e-12,
            "quorum1_stake": w_q1,
            "quorum2_stake": w_q2,
            "intersection_stake": w_inter,
            "honest_intersection_stake": w_honest_inter,
            "pigeonhole_honest_stake_lb": pigeonhole_honest_lb,
            "honest_intersection_safe": (w_honest_inter > 1e-12) and (w_inter > w_byz + 1e-12),
            "liveness_possible": (w_q1 <= total_w - w_byz + 1e-12) and (w_q2 <= total_w - w_byz + 1e-12),
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def verify_bft_consensus(
        n: int,
        f: int,
        q: int,
        q1: Sequence[int] | set[int],
        q2: Sequence[int] | set[int],
        byzantine_set: Sequence[int] | set[int] | None = None,
    ) -> dict[str, Any]:
        """Verify exact PBFT/HotStuff consensus n >= 3f + 1, honest quorum intersection & liveness."""
        N = int(n)
        F = int(f)
        Q = int(q)
        if N <= 0 or F < 0 or F >= N or Q <= 0 or Q > N:
            raise ValueError(f"Invalid BFT parameters n={N}, f={F}, q={Q}")

        s1 = {int(v) for v in q1 if 0 <= int(v) < N}
        s2 = {int(v) for v in q2 if 0 <= int(v) < N}
        inter = s1 & s2
        byz = {int(v) for v in (byzantine_set or ()) if 0 <= int(v) < N}

        bft_threshold_ok = N >= (3 * F + 1)
        bft_margin = N - (3 * F + 1)
        min_safe_q = (N + F + 2) // 2  # ceil((N + F + 1) / 2)
        max_live_q = N - F

        pigeonhole_inter = max(0, 2 * Q - N)
        pigeonhole_honest = pigeonhole_inter - F
        explicit_inter = len(inter)
        explicit_honest_worst = explicit_inter - F
        explicit_honest_actual = len(inter - byz) if byz else explicit_honest_worst

        # Safety holds iff BOTH protocol quorum size guarantees >= 1 honest node AND explicit pair does
        effective_inter = min(pigeonhole_inter, explicit_inter)
        safety_ok = (pigeonhole_inter >= F + 1) and (explicit_inter >= F + 1) and (len(s1) >= Q) and (len(s2) >= Q)
        # If explicit sizes are smaller than Q and fail intersection, safety is broken
        if explicit_inter <= F or pigeonhole_inter <= F:
            safety_ok = False
        # Liveness holds iff quorum size does not exceed honest population (n - f)
        liveness_ok = (Q <= max_live_q) and (len(s1) <= max_live_q) and (len(s2) <= max_live_q)

        if not bft_threshold_ok:
            regime = 3  # BYZANTINE_THRESHOLD_BREACH_3F
        elif not safety_ok:
            regime = 1  # QUORUM_SAFETY_SPLIT_BRAIN
        elif not liveness_ok:
            regime = 2  # LIVENESS_STALL_OVERQUORUM
        else:
            regime = 0  # BFT_SAFE_AND_LIVE

        return {
            "n": N,
            "f": F,
            "q": Q,
            "min_safe_quorum": min_safe_q,
            "max_live_quorum": max_live_q,
            "bft_threshold_ok": bft_threshold_ok,
            "bft_margin": bft_margin,
            "pigeonhole_intersection": pigeonhole_inter,
            "pigeonhole_honest_nodes": pigeonhole_honest,
            "explicit_intersection": explicit_inter,
            "explicit_honest_worst_case": explicit_honest_worst,
            "explicit_honest_actual": explicit_honest_actual,
            "effective_intersection": effective_inter,
            "safety_ok": safety_ok,
            "liveness_ok": liveness_ok,
            "split_brain_possible": not safety_ok,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        n: int,
        f: int,
        q: int,
        q1: Sequence[int] | set[int],
        q2: Sequence[int] | set[int],
    ) -> np.ndarray:
        """Build 48-D BFT consensus feature vector (two 16-slot quorum bitmasks + 16 invariants)."""
        ev = cls.verify_bft_consensus(n, f, q, q1, q2)
        mask1 = np.zeros(16, dtype=np.float32)
        mask2 = np.zeros(16, dtype=np.float32)
        for v in q1:
            if 0 <= int(v) < 16:
                mask1[int(v)] = 1.0
        for v in q2:
            if 0 <= int(v) < 16:
                mask2[int(v)] = 1.0

        N = max(float(n), 1.0)
        F = float(f)
        Q = float(q)
        bft_margin = float(ev["bft_margin"])
        p_hon = float(ev["pigeonhole_honest_nodes"])
        e_hon = float(ev["explicit_honest_worst_case"])
        live_margin = float((n - f) - q)
        s1_len = float(len({int(v) for v in q1 if 0 <= int(v) < n}))
        s2_len = float(len({int(v) for v in q2 if 0 <= int(v) < n}))

        inv = np.array(
            [
                N / 16.0,
                F / 16.0,
                Q / 16.0,
                bft_margin / 8.0,
                bft_margin / N,
                F / N,
                Q / N,
                (p_hon - 1.0) / N,
                (e_hon - 1.0) / N,
                live_margin / N,
                min(p_hon, e_hon) / 8.0,
                live_margin / 8.0,
                max(0.0, -bft_margin) / 4.0,
                max(0.0, 1.0 - min(p_hon, e_hon)) / 4.0,
                max(0.0, -live_margin) / 4.0,
                (s1_len + s2_len) / (2.0 * N),
            ],
            dtype=np.float64,
        )  # 16
        return np.concatenate(
            [
                mask1,                                         # 16
                mask2,                                         # 16
                np.clip(inv, -5.0, 5.0).astype(np.float32),    # 16
            ],
            axis=0,
        )  # 48

# --- PQCFiniteFieldNTTKernel ---
class PQCFiniteFieldNTTKernel:
    """Exact post-quantum negacyclic ring Z_q[X]/(X^n + 1) NTT & Ring-LWE noise-margin verifier."""

    KYBER_Q: int = 3329  # NIST FIPS 203 (ML-KEM / Kyber) prime modulus (3329 - 1 = 2^8 * 13)
    DEFAULT_N: int = 8

    @staticmethod
    def _is_prime(q: int) -> bool:
        if q < 2:
            return False
        if q % 2 == 0:
            return q == 2
        d = 3
        while d * d <= q:
            if q % d == 0:
                return False
            d += 2
        return True

    @staticmethod
    def _prime_factors(m: int) -> list[int]:
        factors: list[int] = []
        d = 2
        x = int(m)
        while d * d <= x:
            if x % d == 0:
                factors.append(d)
                while x % d == 0:
                    x //= d
            d += 1
        if x > 1:
            factors.append(x)
        return factors

    @classmethod
    def find_primitive_2n_root(cls, n: int, q: int) -> int:
        """Find exact primitive 2n-th root of unity psi in Z_q* satisfying psi^n == -1 (mod q)."""
        if n <= 0 or (n & (n - 1)) != 0:
            raise ValueError(f"Ring degree n must be a power of 2, got {n}")
        if not cls._is_prime(q):
            raise ValueError(f"Modulus q must be prime, got {q}")
        if (q - 1) % (2 * n) != 0:
            raise ValueError(f"2n={2 * n} does not divide q-1={q - 1}; negacyclic NTT root does not exist")
        pf = cls._prime_factors(q - 1)
        gen = 2
        while gen < q:
            if all(pow(gen, (q - 1) // p, q) != 1 for p in pf):
                break
            gen += 1
        psi = pow(gen, (q - 1) // (2 * n), q)
        if pow(psi, n, q) != q - 1:
            raise RuntimeError(f"Internal error: psi={psi} failed psi^n == -1 mod {q}")
        return psi

    @staticmethod
    def center_mod_q(x: np.ndarray | Sequence[int], q: int) -> np.ndarray:
        """Map residues in Z_q to exact symmetric centered range [-(q//2), q//2]."""
        arr = np.asarray(x, dtype=np.int64) % int(q)
        half = int(q) // 2
        return np.where(arr > half, arr - int(q), arr)

    @staticmethod
    def poly_mul_negacyclic_exact(a: Sequence[int] | np.ndarray, b: Sequence[int] | np.ndarray, q: int) -> np.ndarray:
        """Exact schoolbook multiplication in Z_q[X]/(X^n + 1) (wrap-around terms SUBTRACTED)."""
        aa = np.asarray(a, dtype=np.int64) % int(q)
        bb = np.asarray(b, dtype=np.int64) % int(q)
        n = aa.size
        if bb.size != n:
            raise ValueError(f"Polynomial length mismatch: {n} vs {bb.size}")
        res = np.zeros(n, dtype=np.int64)
        for i in range(n):
            ai = int(aa[i])
            if ai == 0:
                continue
            for j in range(n):
                k = i + j
                prod = ai * int(bb[j])
                if k < n:
                    res[k] = (res[k] + prod) % q
                else:
                    res[k - n] = (res[k - n] - prod) % q
        return res

    @staticmethod
    def poly_mul_cyclic_exact(a: Sequence[int] | np.ndarray, b: Sequence[int] | np.ndarray, q: int) -> np.ndarray:
        """Exact cyclic multiplication in Z_q[X]/(X^n - 1) (wrap-around terms ADDED — common PQC bug!)."""
        aa = np.asarray(a, dtype=np.int64) % int(q)
        bb = np.asarray(b, dtype=np.int64) % int(q)
        n = aa.size
        res = np.zeros(n, dtype=np.int64)
        for i in range(n):
            ai = int(aa[i])
            if ai == 0:
                continue
            for j in range(n):
                res[(i + j) % n] = (res[(i + j) % n] + ai * int(bb[j])) % q
        return res

    @classmethod
    def _radix2_ntt(cls, vec: list[int], omega: int, q: int) -> list[int]:
        """Exact iterative Cooley-Tukey radix-2 NTT over Z_q."""
        n = len(vec)
        out = list(vec)
        # Bit-reversal permutation
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                out[i], out[j] = out[j], out[i]

        length = 2
        while length <= n:
            w_len = pow(omega, n // length, q)
            half = length // 2
            for start in range(0, n, length):
                w = 1
                for k in range(half):
                    u = out[start + k]
                    v = (out[start + k + half] * w) % q
                    out[start + k] = (u + v) % q
                    out[start + k + half] = (u - v) % q
                    w = (w * w_len) % q
            length <<= 1
        return out

    @classmethod
    def ntt_negacyclic(cls, a: Sequence[int] | np.ndarray, q: int) -> np.ndarray:
        """Exact negacyclic NTT of a(X) in Z_q[X]/(X^n + 1) via twist by psi^j and radix-2 NTT."""
        aa = [int(x) % q for x in a]
        n = len(aa)
        psi = cls.find_primitive_2n_root(n, q)
        omega = (psi * psi) % q
        twisted = [(aa[i] * pow(psi, i, q)) % q for i in range(n)]
        return np.array(cls._radix2_ntt(twisted, omega, q), dtype=np.int64)

    @classmethod
    def intt_negacyclic(cls, a_hat: Sequence[int] | np.ndarray, q: int) -> np.ndarray:
        """Exact inverse negacyclic NTT returning coefficients in Z_q[X]/(X^n + 1)."""
        hh = [int(x) % q for x in a_hat]
        n = len(hh)
        psi = cls.find_primitive_2n_root(n, q)
        omega_inv = pow((psi * psi) % q, q - 2, q)
        psi_inv = pow(psi, q - 2, q)
        n_inv = pow(n, q - 2, q)
        raw = cls._radix2_ntt(hh, omega_inv, q)
        return np.array([(raw[i] * n_inv % q) * pow(psi_inv, i, q) % q for i in range(n)], dtype=np.int64)

    @classmethod
    def ntt_mul_negacyclic(cls, a: Sequence[int] | np.ndarray, b: Sequence[int] | np.ndarray, q: int) -> np.ndarray:
        """Fast O(n log n) exact negacyclic polynomial multiplication in Z_q[X]/(X^n + 1) via NTT."""
        ah = cls.ntt_negacyclic(a, q)
        bh = cls.ntt_negacyclic(b, q)
        ch = (ah * bh) % q
        return cls.intt_negacyclic(ch, q)

    @classmethod
    def rlwe_encrypt_decrypt_check(
        cls,
        a: np.ndarray,
        s: np.ndarray,
        r: np.ndarray,
        e1: np.ndarray,
        e2: np.ndarray,
        e3: np.ndarray,
        msg_bits: np.ndarray,
        q: int = KYBER_Q,
    ) -> dict[str, Any]:
        """Full Ring-LWE encrypt/decrypt round-trip verifying ||e_total||_inf < q/4 => 0 bit errors."""
        m = (np.asarray(msg_bits, dtype=np.int64) & 1)
        half_q = q // 2
        b_pub = (cls.ntt_mul_negacyclic(a, s, q) + e1) % q
        u_ct = (cls.ntt_mul_negacyclic(a, r, q) + e2) % q
        v_ct = (cls.ntt_mul_negacyclic(b_pub, r, q) + e3 + half_q * m) % q
        dec_phase = (v_ct - cls.ntt_mul_negacyclic(u_ct, s, q)) % q
        # Exact total noise e_total = e1*r - e2*s + e3 in Z_q[X]/(X^n + 1)
        e_total = (cls.ntt_mul_negacyclic(e1, r, q) - cls.ntt_mul_negacyclic(e2, s, q) + e3) % q
        e_centered = cls.center_mod_q(e_total, q)
        e_inf = int(np.max(np.abs(e_centered)))
        # Threshold decoding: bit=1 iff |center_q(dec_phase)| >= q/4
        dec_centered = np.abs(cls.center_mod_q(dec_phase, q))
        recovered = (dec_centered >= (q / 4.0)).astype(np.int64)
        bit_errors = int(np.sum(recovered != m))
        return {
            "e_total_centered": e_centered,
            "e_inf": e_inf,
            "q_over_4": q / 4.0,
            "noise_margin_safe": e_inf < (q / 4.0),
            "recovered_bits": recovered,
            "bit_errors": bit_errors,
            "decryption_exact": bit_errors == 0,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_ntt_and_lwe(
        cls,
        a: Sequence[int] | np.ndarray,
        b: Sequence[int] | np.ndarray,
        claimed_c: Sequence[int] | np.ndarray,
        e_vec: Sequence[int] | np.ndarray,
        *,
        q: int = KYBER_Q,
    ) -> dict[str, Any]:
        """Jointly audit negacyclic NTT ring multiplication & LWE ||e||_inf < q/4 noise margin."""
        c_exact = cls.ntt_mul_negacyclic(a, b, q)
        c_cyclic = cls.poly_mul_cyclic_exact(a, b, q)
        c_claim = np.asarray(claimed_c, dtype=np.int64) % q

        ntt_res = cls.center_mod_q(c_claim - c_exact, q)
        ntt_inf_defect = int(np.max(np.abs(ntt_res)))
        ntt_l2_defect = float(np.linalg.norm(ntt_res.astype(np.float64)))
        cyclic_gap = float(np.max(np.abs(cls.center_mod_q(c_claim - c_cyclic, q))))

        e_centered = cls.center_mod_q(e_vec, q)
        e_inf = int(np.max(np.abs(e_centered)))
        e_rms = float(np.sqrt(np.mean(e_centered.astype(np.float64) ** 2)))
        q_over_4 = float(q) / 4.0
        noise_ratio = float(e_inf) / q_over_4

        ntt_ok = ntt_inf_defect == 0
        lwe_safe = float(e_inf) < q_over_4

        if ntt_ok and lwe_safe:
            regime = 0  # VALID_NTT_AND_LWE_SAFE
        elif ntt_ok and (not lwe_safe):
            regime = 1  # LWE_NOISE_MARGIN_EXCEEDED
        elif (not ntt_ok) and lwe_safe:
            regime = 2  # NEGACYCLIC_RING_OR_NTT_CORRUPT
        else:
            regime = 3  # DUAL_NTT_AND_LWE_FAILURE

        return {
            "q": int(q),
            "n": int(c_exact.size),
            "c_exact": c_exact,
            "ntt_residual": ntt_res,
            "ntt_inf_defect": ntt_inf_defect,
            "ntt_l2_defect": ntt_l2_defect,
            "cyclic_match_bug_detected": (not ntt_ok) and (cyclic_gap == 0.0),
            "e_centered": e_centered,
            "e_inf": e_inf,
            "e_rms": e_rms,
            "q_over_4": q_over_4,
            "noise_ratio": noise_ratio,
            "ntt_ok": ntt_ok,
            "lwe_safe": lwe_safe,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        a: Sequence[int] | np.ndarray,
        b: Sequence[int] | np.ndarray,
        claimed_c: Sequence[int] | np.ndarray,
        e_vec: Sequence[int] | np.ndarray,
        *,
        q: int = KYBER_Q,
    ) -> np.ndarray:
        """Build 48-D post-quantum negacyclic ring + LWE noise observable vector (n=8)."""
        ev = cls.evaluate_ntt_and_lwe(a, b, claimed_c, e_vec, q=q)
        half_q = max(float(q) / 2.0, 1.0)
        q4 = max(ev["q_over_4"], 1.0)

        a_c = cls.center_mod_q(a, q).astype(np.float64) / half_q
        b_c = cls.center_mod_q(b, q).astype(np.float64) / half_q
        res_c = ev["ntt_residual"].astype(np.float64) / half_q
        e_c = ev["e_centered"].astype(np.float64) / q4
        e_abs = np.abs(e_c)

        stats = np.array(
            [
                ev["ntt_inf_defect"] / q4,
                ev["ntt_l2_defect"] / half_q,
                math.log1p(ev["ntt_inf_defect"]) / 2.0,
                ev["noise_ratio"],
                ev["noise_ratio"] - 1.0,
                max(0.0, ev["noise_ratio"] - 1.0) * 3.0,
                ev["e_rms"] / q4,
                float(q) / 4096.0,
            ],
            dtype=np.float64,
        )  # 8
        return np.concatenate(
            [
                np.clip(a_c, -5.0, 5.0).astype(np.float32),      # 8
                np.clip(b_c, -5.0, 5.0).astype(np.float32),      # 8
                np.clip(res_c, -5.0, 5.0).astype(np.float32),    # 8
                np.clip(e_c, -5.0, 5.0).astype(np.float32),      # 8
                np.clip(e_abs, -5.0, 5.0).astype(np.float32),    # 8
                np.clip(stats, -5.0, 5.0).astype(np.float32),    # 8
            ],
            axis=0,
        )  # 48

# --- DeonticNormConsistencyKernel ---
class DeonticNormConsistencyKernel:
    """Exact Standard Deontic Logic (SDL/KD) non-contradiction & defeasible legal precedence kernel."""

    VALID_MODALITIES: tuple[str, ...] = ("O", "P", "F")
    N_ACTIONS: int = 6
    N_RULES: int = 6

    @staticmethod
    def rule_priority_tuple(rule: dict[str, Any]) -> tuple[int, int, int]:
        """Lex Superior (tier) > Lex Specialis (specificity) > Lex Posterior (timestamp)."""
        return (int(rule.get("tier", 1)), int(rule.get("specificity", 1)), int(rule.get("timestamp", 1)))

    @classmethod
    def rule_priority_scalar(cls, rule: dict[str, Any]) -> float:
        """Strictly order-preserving scalar priority in (0, 1] for tier in 1..4, spec in 1..3, ts in 1..5."""
        tier, spec, ts = cls.rule_priority_tuple(rule)
        rank = (tier - 1) * 15 + (spec - 1) * 5 + (ts - 1) + 1  # in [1, 60]
        return float(rank) / 60.0

    @classmethod
    def build_precedence_graph(cls, rules: Sequence[dict[str, Any]]) -> np.ndarray:
        """Build exact directed precedence adjacency matrix A[u, v] = 1 iff rule u strictly dominates v."""
        R = len(rules)
        adj = np.zeros((R, R), dtype=np.int64)
        prios = [cls.rule_priority_tuple(r) for r in rules]
        for u in range(R):
            for v in range(R):
                if u != v and int(rules[u]["action"]) == int(rules[v]["action"]):
                    if prios[u] > prios[v]:
                        adj[u, v] = 1
        return adj

    @staticmethod
    def analyze_precedence_cycles(prec_adj: np.ndarray) -> dict[str, Any]:
        """Exact Kahn topological sort + algebraic nilpotency trace(A^k) cycle detector."""
        A = (np.asarray(prec_adj, dtype=np.int64) != 0).astype(np.int64)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"Expected square precedence adjacency matrix, got {A.shape}")
        R = A.shape[0]
        in_deg = np.sum(A, axis=0).tolist()
        q = deque(i for i in range(R) if in_deg[i] == 0)
        visited = 0
        topo_order: list[int] = []
        while q:
            u = q.popleft()
            topo_order.append(u)
            visited += 1
            for v in range(R):
                if A[u, v]:
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        q.append(v)

        has_cycle = visited < R
        unsorted_count = R - visited
        Af = A.astype(np.float64)
        A2 = Af @ Af
        A3 = A2 @ Af
        A4 = A3 @ Af
        tr1 = float(np.trace(Af))
        tr2 = float(np.trace(A2))
        tr3 = float(np.trace(A3))
        tr4 = float(np.trace(A4))
        eigvals = np.linalg.eigvals(Af) if R > 0 else np.array([0.0])
        spec_rad = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 0.0

        return {
            "is_dag": not has_cycle,
            "has_cycle": has_cycle,
            "unsorted_node_count": unsorted_count,
            "topo_order": topo_order,
            "trace_A1": tr1,
            "trace_A2": tr2,
            "trace_A3": tr3,
            "trace_A4": tr4,
            "spectral_radius": spec_rad,
            "edge_count": int(np.sum(A)),
        }

    @staticmethod
    def _has_modality_conflict(modalities: set[str]) -> bool:
        """SDL (KD) direct conflict: O(a) & F(a), or F(a) & P(a)."""
        return ("F" in modalities) and (("O" in modalities) or ("P" in modalities))

    @classmethod
    def evaluate_norm_system(
        cls,
        rules: Sequence[dict[str, Any]],
        *,
        n_actions: int = N_ACTIONS,
        mutex_pairs: Sequence[tuple[int, int]] = (),
        prec_adj: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Exact SDL O(a)/P(a)/F(a) consistency, mutual-exclusion & defeasible precedence audit."""
        R = len(rules)
        A = cls.build_precedence_graph(rules) if prec_adj is None else (np.asarray(prec_adj, dtype=np.int64) != 0).astype(np.int64)
        cyc = cls.analyze_precedence_cycles(A)

        # Compute transitive closure of precedence relation for maximal (undominated) rule selection
        reach = A.astype(bool).copy()
        for k in range(R):
            reach |= reach[:, k : k + 1] & reach[k : k + 1, :]

        by_action: dict[int, list[int]] = {a: [] for a in range(n_actions)}
        for idx, r in enumerate(rules):
            mod = str(r["modality"])
            if mod not in cls.VALID_MODALITIES:
                raise ValueError(f"Unknown deontic modality '{mod}', expected one of {cls.VALID_MODALITIES}")
            act = int(r["action"])
            if not (0 <= act < n_actions):
                raise ValueError(f"Action index {act} out of range [0, {n_actions})")
            by_action[act].append(idx)

        raw_conflict_actions: list[int] = []
        resolved_conflict_actions: list[int] = []
        unresolved_conflict_actions: list[int] = []
        effective_status: dict[int, str] = {}
        effective_obligatory: set[int] = set()
        resolution_gaps: list[float] = []

        for act in range(n_actions):
            r_idxs = by_action[act]
            if not r_idxs:
                effective_status[act] = "OPTIONAL"
                continue
            raw_mods = {str(rules[idx]["modality"]) for idx in r_idxs}
            has_raw = cls._has_modality_conflict(raw_mods)
            if has_raw:
                raw_conflict_actions.append(act)

            if cyc["has_cycle"]:
                effective_status[act] = "UNDETERMINED_CYCLE"
                continue

            # Undominated (maximal) rules on this action
            maximal = [
                idx for idx in r_idxs if not any(reach[other, idx] for other in r_idxs if other != idx)
            ]
            max_mods = {str(rules[idx]["modality"]) for idx in maximal}
            if cls._has_modality_conflict(max_mods):
                unresolved_conflict_actions.append(act)
                effective_status[act] = "CONTRADICTORY"
            else:
                if has_raw:
                    resolved_conflict_actions.append(act)
                    # Compute priority gap between winning maximal rules and defeated conflicting rules
                    win_p = max(cls.rule_priority_scalar(rules[idx]) for idx in maximal)
                    defeated = [idx for idx in r_idxs if idx not in maximal]
                    if defeated:
                        def_p = max(cls.rule_priority_scalar(rules[idx]) for idx in defeated)
                        resolution_gaps.append(max(0.0, win_p - def_p))
                if "O" in max_mods:
                    effective_status[act] = "OBLIGATORY"
                    effective_obligatory.add(act)
                elif "F" in max_mods:
                    effective_status[act] = "FORBIDDEN"
                else:
                    effective_status[act] = "PERMITTED"

        # Check K+D axiom mutex joint-obligation contradiction: mutex(a_i, a_j) and O(a_i) & O(a_j) => O(bot)
        mutex_contradictions: list[tuple[int, int]] = []
        if not cyc["has_cycle"]:
            for a_i, a_j in mutex_pairs:
                if int(a_i) in effective_obligatory and int(a_j) in effective_obligatory:
                    mutex_contradictions.append((int(a_i), int(a_j)))

        total_unresolved = len(unresolved_conflict_actions) + len(mutex_contradictions)
        if cyc["has_cycle"]:
            regime = 3  # PRECEDENCE_CYCLE_INCONSISTENCY
        elif total_unresolved > 0:
            regime = 2  # UNRESOLVED_DEONTIC_CONTRADICTION
        elif len(resolved_conflict_actions) > 0:
            regime = 1  # CONSISTENT_PRECEDENCE_RESOLVED
        else:
            regime = 0  # CONSISTENT_NO_CONFLICT

        return {
            "is_consistent": regime in (0, 1),
            "is_dag": cyc["is_dag"],
            "has_cycle": cyc["has_cycle"],
            "unsorted_node_count": cyc["unsorted_node_count"],
            "raw_conflict_actions": raw_conflict_actions,
            "resolved_conflict_actions": resolved_conflict_actions,
            "unresolved_conflict_actions": unresolved_conflict_actions,
            "mutex_contradictions": mutex_contradictions,
            "total_unresolved_contradictions": total_unresolved,
            "min_resolution_gap": min(resolution_gaps) if resolution_gaps else 0.0,
            "effective_status": effective_status,
            "cycle_analysis": cyc,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(
        cls,
        rules: Sequence[dict[str, Any]],
        *,
        n_actions: int = N_ACTIONS,
        mutex_pairs: Sequence[tuple[int, int]] = (),
        prec_adj: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build 48-D formal deontic & precedence graph observable feature vector."""
        R = len(rules)
        A = cls.build_precedence_graph(rules) if prec_adj is None else (np.asarray(prec_adj, dtype=np.int64) != 0).astype(np.int64)
        ev = cls.evaluate_norm_system(rules, n_actions=n_actions, mutex_pairs=mutex_pairs, prec_adj=A)
        cyc = ev["cycle_analysis"]

        act_feats: list[float] = []
        for act in range(cls.N_ACTIONS):
            pO = max([cls.rule_priority_scalar(r) for r in rules if int(r["action"]) == act and r["modality"] == "O"], default=0.0)
            pP = max([cls.rule_priority_scalar(r) for r in rules if int(r["action"]) == act and r["modality"] == "P"], default=0.0)
            pF = max([cls.rule_priority_scalar(r) for r in rules if int(r["action"]) == act and r["modality"] == "F"], default=0.0)
            raw_c = max(min(pO, pF), min(pF, pP))
            unres = 1.0 if act in ev["unresolved_conflict_actions"] else 0.0
            act_feats.extend([pO, pP, pF, raw_c * 2.0, unres])  # 6 * 5 = 30

        denom_r = max(float(R), 1.0)
        graph_feats = np.array(
            [
                float(cyc["unsorted_node_count"]) / denom_r,
                float(cyc["unsorted_node_count"]),
                cyc["trace_A1"] / denom_r,
                cyc["trace_A2"] / denom_r,
                cyc["trace_A3"] / denom_r,
                cyc["trace_A4"] / denom_r,
                cyc["spectral_radius"],
                float(cyc["edge_count"]) / max(denom_r * denom_r, 1.0),
                float(len(ev["mutex_contradictions"])),
                float(len(mutex_pairs)) / 4.0,
                denom_r / 6.0,
                float(cyc["trace_A2"] + cyc["trace_A3"] + cyc["trace_A4"]),
            ],
            dtype=np.float64,
        )  # 12

        summary_feats = np.array(
            [
                float(len(ev["raw_conflict_actions"])),
                float(len(ev["resolved_conflict_actions"])),
                float(len(ev["unresolved_conflict_actions"])),
                float(ev["total_unresolved_contradictions"]),
                ev["min_resolution_gap"] * 4.0,
                float(len(ev["raw_conflict_actions"]) - ev["total_unresolved_contradictions"]),
            ],
            dtype=np.float64,
        )  # 6

        return np.concatenate(
            [
                np.clip(np.array(act_feats, dtype=np.float64), -5.0, 5.0).astype(np.float32),  # 30
                np.clip(graph_feats, -5.0, 5.0).astype(np.float32),                            # 12
                np.clip(summary_feats, -5.0, 5.0).astype(np.float32),                          # 6
            ],
            axis=0,
        )  # 48

# --- SE3ManifoldWatertightKernel ---
class SE3ManifoldWatertightKernel:
    """Exact 3D SE(3) rigid-body Lie-group & triangle-mesh Euler watertight manifold verifier."""

    @staticmethod
    def skew3(w: Sequence[float] | np.ndarray) -> np.ndarray:
        """Exact 3x3 skew-symmetric cross-product matrix [w]_x in so(3)."""
        wx, wy, wz = [float(x) for x in np.asarray(w, dtype=np.float64).reshape(3)]
        return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)

    @classmethod
    def se3_from_axis_angle(
        cls,
        axis: Sequence[float] | np.ndarray,
        theta_rad: float,
        translation: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Exact SE(3) matrix via Rodrigues' rotation formula."""
        u = np.asarray(axis, dtype=np.float64).reshape(3)
        nrm = float(np.linalg.norm(u))
        if nrm < 1e-12:
            R = np.eye(3, dtype=np.float64)
        else:
            u = u / nrm
            K = cls.skew3(u)
            R = np.eye(3, dtype=np.float64) + math.sin(theta_rad) * K + (1.0 - math.cos(theta_rad)) * (K @ K)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
        return T

    @classmethod
    def se3_exp(cls, twist_6d: Sequence[float] | np.ndarray) -> np.ndarray:
        """Exact Lie algebra se(3) -> SE(3) exponential map for twist [omega(3), v(3)]."""
        xi = np.asarray(twist_6d, dtype=np.float64).reshape(6)
        w = xi[:3]
        v = xi[3:]
        theta = float(np.linalg.norm(w))
        T = np.eye(4, dtype=np.float64)
        if theta < 1e-10:
            K = cls.skew3(w)
            T[:3, :3] = np.eye(3) + K + 0.5 * (K @ K)
            T[:3, 3] = (np.eye(3) + 0.5 * K) @ v
            return T
        u = w / theta
        K = cls.skew3(u)
        K2 = K @ K
        R = np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * K2
        # Left Jacobian V(w) = I + ((1 - cos th)/th^2) [w]_x + ((th - sin th)/th^3) [w]_x^2
        V = np.eye(3) + ((1.0 - math.cos(theta)) / theta) * K + ((theta - math.sin(theta)) / theta) * K2
        T[:3, :3] = R
        T[:3, 3] = V @ v
        return T

    @staticmethod
    def se3_inverse(T: np.ndarray) -> np.ndarray:
        """Exact closed-form SE(3) inverse [[R^T, -R^T t], [0, 1]]."""
        M = np.asarray(T, dtype=np.float64)
        R = M[:3, :3]
        t = M[:3, 3]
        inv = np.eye(4, dtype=np.float64)
        inv[:3, :3] = R.T
        inv[:3, 3] = -(R.T @ t)
        return inv

    @staticmethod
    def verify_se3_matrix(T: np.ndarray, *, tol: float = 1e-3) -> dict[str, Any]:
        """Verify exact 4x4 SE(3) membership: R^T R = I, det(R) = +1, bottom row = [0, 0, 0, 1]."""
        M = np.asarray(T, dtype=np.float64)
        if M.shape != (4, 4):
            raise ValueError(f"Expected 4x4 homogeneous matrix, got {M.shape}")
        R = M[:3, :3]
        gram_err = R.T @ R - np.eye(3, dtype=np.float64)
        ortho_defect = float(np.linalg.norm(gram_err, ord="fro"))
        det_R = float(np.linalg.det(R))
        det_defect = abs(det_R - 1.0)
        bottom_err = M[3, :] - np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        bottom_defect = float(np.linalg.norm(bottom_err))
        sv = np.linalg.svd(R, compute_uv=False)
        min_sv = float(np.min(sv))
        total_se3_defect = ortho_defect + det_defect + bottom_defect
        is_se3 = (ortho_defect <= tol) and (det_defect <= tol) and (bottom_defect <= tol)
        return {
            "gram_err": gram_err,
            "ortho_defect": ortho_defect,
            "det_R": det_R,
            "det_defect": det_defect,
            "bottom_row_defect": bottom_defect,
            "min_sv": min_sv,
            "total_se3_defect": total_se3_defect,
            "is_se3": is_se3,
            **owner_sovereign_telemetry_contract(),
        }

    # --- Canonical Outward-Oriented Watertight 2-Manifold Triangle Meshes ---
    @staticmethod
    def make_tetrahedron_mesh() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """Closed genus-0 tetrahedron: V=4, E=6, F=4, chi=2, positive signed volume."""
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
        return verts, faces

    @staticmethod
    def make_octahedron_mesh() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """Closed genus-0 octahedron: V=6, E=12, F=8, chi=2."""
        verts = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64
        )
        faces = [
            (0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5),
        ]
        return verts, faces

    @staticmethod
    def make_cube_mesh() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """Closed genus-0 triangulated unit cube: V=8, E=18, F=12, chi=2."""
        verts = np.array(
            [
                [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
            ],
            dtype=np.float64,
        )
        faces = [
            (0, 2, 1), (0, 3, 2),  # z=0 (-z outward)
            (4, 5, 6), (4, 6, 7),  # z=1 (+z outward)
            (0, 1, 5), (0, 5, 4),  # y=0 (-y outward)
            (2, 3, 7), (2, 7, 6),  # y=1 (+y outward)
            (0, 4, 7), (0, 7, 3),  # x=0 (-x outward)
            (1, 2, 6), (1, 6, 5),  # x=1 (+x outward)
        ]
        return verts, faces

    @staticmethod
    def make_bipyramid_mesh() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """Closed genus-0 triangular bipyramid: V=5, E=9, F=6, chi=2."""
        verts = np.array(
            [[1.0, 0.0, 0.0], [-0.5, 0.8660254, 0.0], [-0.5, -0.8660254, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )
        faces = [(0, 1, 3), (1, 2, 3), (2, 0, 3), (1, 0, 4), (2, 1, 4), (0, 2, 4)]
        return verts, faces

    @staticmethod
    def make_torus_mesh(nu: int = 3, nv: int = 3, *, major_r: float = 2.0, minor_r: float = 0.7) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """Closed genus-1 triangulated torus: V=nu*nv, E=3*nu*nv, F=2*nu*nv, chi=0, genus=1."""
        if nu < 3 or nv < 3:
            raise ValueError("Torus grid requires nu >= 3 and nv >= 3")
        verts = np.zeros((nu * nv, 3), dtype=np.float64)
        for i in range(nu):
            th = 2.0 * math.pi * i / nu
            for j in range(nv):
                ph = 2.0 * math.pi * j / nv
                r = major_r + minor_r * math.cos(ph)
                verts[i * nv + j] = [r * math.cos(th), r * math.sin(th), minor_r * math.sin(ph)]
        faces: list[tuple[int, int, int]] = []
        for i in range(nu):
            inext = (i + 1) % nu
            for j in range(nv):
                jnext = (j + 1) % nv
                v00 = i * nv + j
                v10 = inext * nv + j
                v11 = inext * nv + jnext
                v01 = i * nv + jnext
                faces.append((v00, v10, v11))
                faces.append((v00, v11, v01))
        return verts, faces

    @staticmethod
    def verify_triangle_mesh(
        faces: Sequence[tuple[int, int, int]],
        vertices: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Exact watertightness, Euler characteristic chi = V - E + F, orientation & vertex-link audit."""
        clean_faces: list[tuple[int, int, int]] = []
        degenerate_faces = 0
        used_verts: set[int] = set()
        undirected_counts: dict[tuple[int, int], int] = defaultdict(int)
        directed_counts: dict[tuple[int, int], int] = defaultdict(int)
        vert_adj: dict[int, set[int]] = defaultdict(set)
        vert_links: dict[int, list[tuple[int, int]]] = defaultdict(list)

        for f in faces:
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            if a == b or b == c or a == c:
                degenerate_faces += 1
                continue
            clean_faces.append((a, b, c))
            used_verts.update((a, b, c))
            for u, v in ((a, b), (b, c), (c, a)):
                directed_counts[(u, v)] += 1
                ue = (u, v) if u < v else (v, u)
                undirected_counts[ue] += 1
                vert_adj[u].add(v)
                vert_adj[v].add(u)
            vert_links[a].append((b, c))
            vert_links[b].append((c, a))
            vert_links[c].append((a, b))

        V = len(used_verts)
        E = len(undirected_counts)
        F = len(clean_faces)
        chi = V - E + F

        boundary_edges = sum(1 for cnt in undirected_counts.values() if cnt == 1)
        interior_edges = sum(1 for cnt in undirected_counts.values() if cnt == 2)
        non_manifold_edges = sum(1 for cnt in undirected_counts.values() if cnt > 2)

        # Consistent half-edge orientation: every interior edge (u, v) must have 1 half-edge (u->v) and 1 (v->u)
        orientation_conflict_edges = 0
        for (u, v), cnt in undirected_counts.items():
            if cnt == 2:
                if directed_counts.get((u, v), 0) != 1 or directed_counts.get((v, u), 0) != 1:
                    orientation_conflict_edges += 1

        # Connected components via BFS
        visited: set[int] = set()
        components = 0
        for v in used_verts:
            if v in visited:
                continue
            components += 1
            dq = deque([v])
            visited.add(v)
            while dq:
                cur = dq.popleft()
                for nb in vert_adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        dq.append(nb)

        # Vertex-link manifoldness: for closed orientable 2-manifold, link of every vertex is 1 single directed cycle
        non_manifold_vertices = 0
        for v in used_verts:
            links = vert_links[v]
            out_map: dict[int, list[int]] = defaultdict(list)
            in_cnt: dict[int, int] = defaultdict(int)
            link_verts: set[int] = set()
            for a, b in links:
                out_map[a].append(b)
                in_cnt[b] += 1
                link_verts.update((a, b))
            # Check if link forms a single simple cycle (closed manifold)
            if any(len(out_map[lv]) != 1 or in_cnt[lv] != 1 for lv in link_verts):
                # Could be open boundary vertex or pinch; mark non-manifold if branching (>1) or disconnected
                if any(len(out_map[lv]) > 1 or in_cnt[lv] > 1 for lv in link_verts):
                    non_manifold_vertices += 1
                else:
                    # Check connected components of undirected link graph
                    und_l: dict[int, set[int]] = defaultdict(set)
                    for a, b in links:
                        und_l[a].add(b)
                        und_l[b].add(a)
                    seen_l: set[int] = set()
                    l_comp = 0
                    for lv in link_verts:
                        if lv not in seen_l:
                            l_comp += 1
                            st = [lv]
                            seen_l.add(lv)
                            while st:
                                c0 = st.pop()
                                for nb0 in und_l[c0]:
                                    if nb0 not in seen_l:
                                        seen_l.add(nb0)
                                        st.append(nb0)
                    if l_comp > 1:
                        non_manifold_vertices += 1
            else:
                # Every link vertex has in=1, out=1 -> verify there is exactly 1 cycle!
                start = next(iter(link_verts))
                cur = start
                walked = 0
                while True:
                    cur = out_map[cur][0]
                    walked += 1
                    if cur == start or walked > len(link_verts):
                        break
                if walked != len(link_verts):
                    non_manifold_vertices += 1

        double_count_defect = abs(2 * E - 3 * F)
        euler_parity_ok = (2 * components - chi) >= 0 and ((2 * components - chi) % 2 == 0)
        genus_est = float(2 * components - chi) / 2.0

        total_mesh_defect = (
            boundary_edges
            + non_manifold_edges
            + orientation_conflict_edges
            + non_manifold_vertices
            + degenerate_faces
        )
        is_watertight_manifold = (
            (F > 0)
            and (total_mesh_defect == 0)
            and (double_count_defect == 0)
            and euler_parity_ok
        )

        signed_volume: float | None = None
        if vertices is not None and F > 0:
            V_arr = np.asarray(vertices, dtype=np.float64)
            vol6 = 0.0
            for a, b, c in clean_faces:
                vol6 += float(np.dot(V_arr[a], np.cross(V_arr[b], V_arr[c])))
            signed_volume = vol6 / 6.0

        return {
            "V": V,
            "E": E,
            "F": F,
            "euler_chi": chi,
            "components": components,
            "genus": int(round(genus_est)) if is_watertight_manifold else None,
            "genus_est": genus_est,
            "boundary_edges": boundary_edges,
            "interior_edges": interior_edges,
            "non_manifold_edges": non_manifold_edges,
            "orientation_conflict_edges": orientation_conflict_edges,
            "non_manifold_vertices": non_manifold_vertices,
            "degenerate_faces": degenerate_faces,
            "double_count_defect": double_count_defect,
            "total_mesh_defect": total_mesh_defect,
            "signed_volume": signed_volume,
            "is_watertight_manifold": is_watertight_manifold,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_se3_and_mesh(
        cls,
        T: np.ndarray,
        faces: Sequence[tuple[int, int, int]],
        *,
        vertices: np.ndarray | None = None,
        se3_tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Jointly evaluate 3D SE(3) rigid-body validity & Euler watertight 2-manifold topology."""
        se3 = cls.verify_se3_matrix(T, tol=se3_tol)
        mesh = cls.verify_triangle_mesh(faces, vertices=vertices)
        if se3["is_se3"] and mesh["is_watertight_manifold"]:
            regime = 0  # SE3_VALID_AND_WATERTIGHT_MANIFOLD
        elif (not se3["is_se3"]) and mesh["is_watertight_manifold"]:
            regime = 1  # SE3_ORTHOGONALITY_OR_DET_VIOLATION
        elif se3["is_se3"] and (not mesh["is_watertight_manifold"]):
            regime = 2  # MESH_OPEN_OR_NONMANIFOLD_DEFECT
        else:
            regime = 3  # DUAL_SE3_AND_MESH_DEFECT

        return {
            "se3": {k: val for k, val in se3.items() if k != "gram_err"},
            "mesh": mesh,
            "regime": regime,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def featurize(cls, T: np.ndarray, faces: Sequence[tuple[int, int, int]]) -> np.ndarray:
        """Build 48-D SE(3) & Euler watertight-manifold observable feature vector."""
        M = np.asarray(T, dtype=np.float64)
        se3 = cls.verify_se3_matrix(M)
        mesh = cls.verify_triangle_mesh(faces)
        E_s = max(float(mesh["E"]), 1.0)
        V_s = max(float(mesh["V"]), 1.0)

        se3_stats = np.array(
            [
                se3["ortho_defect"],
                se3["det_R"],
                se3["det_R"] - 1.0,
                se3["det_defect"],
                se3["bottom_row_defect"],
                se3["total_se3_defect"],
                se3["min_sv"],
            ],
            dtype=np.float64,
        )  # 7
        mesh_stats = np.array(
            [
                float(mesh["V"]) / 32.0,
                float(mesh["E"]) / 64.0,
                float(mesh["F"]) / 64.0,
                float(mesh["euler_chi"]) / 4.0,
                float(mesh["components"]) / 4.0,
                float(mesh["genus_est"]) / 4.0,
                float(mesh["boundary_edges"]) / E_s,
                float(mesh["non_manifold_edges"]) / E_s,
                float(mesh["orientation_conflict_edges"]) / E_s,
                float(mesh["non_manifold_vertices"]) / V_s,
                float(2 * mesh["E"] - 3 * mesh["F"]) / E_s,
                float(mesh["double_count_defect"]) / E_s,
                float(mesh["boundary_edges"]) / 4.0,
                float(mesh["non_manifold_edges"]) / 4.0,
                float(mesh["orientation_conflict_edges"]) / 4.0,
                float(mesh["total_mesh_defect"]) / 4.0,
            ],
            dtype=np.float64,
        )  # 16
        return np.concatenate(
            [
                np.clip(M.reshape(-1), -5.0, 5.0).astype(np.float32),                 # 16
                np.clip(se3["gram_err"].reshape(-1), -5.0, 5.0).astype(np.float32),   # 9
                np.clip(se3_stats, -5.0, 5.0).astype(np.float32),                     # 7
                np.clip(mesh_stats, -5.0, 5.0).astype(np.float32),                    # 16
            ],
            axis=0,
        )  # 48

# ---------------------------------------------------------------------------
# Pure-NumPy ExoNode Projection Heads & Unified Bank 5-6 Bus
# ---------------------------------------------------------------------------


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -40.0, 40.0)
    out = np.where(clipped >= 0.0, 1.0 / (1.0 + np.exp(-clipped)), np.exp(clipped) / (1.0 + np.exp(clipped)))
    return float(out) if np.ndim(x) == 0 else np.ascontiguousarray(out, dtype=np.float64)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * np.asarray(_sigmoid_np(x), dtype=np.float64)


class PureNumPyExoNodeHead:
    """Pure-NumPy ultra-compact 48-D feature -> 64-D Kronecker/Butterfly/SwiGLU ExoNode head."""

    def __init__(self, exonode_id: int, exonode_name: str, *, feat_dim: int = 48, seed: int = DEFAULT_SEED) -> None:
        self.exonode_id = int(exonode_id)
        self.exonode_name = str(exonode_name)
        self.feat_dim = int(feat_dim)
        rng = np.random.default_rng(int(seed) + self.exonode_id * 97)
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(64, self.feat_dim)), mode="reduced")
        self.W_lift = np.ascontiguousarray(Q.T, dtype=np.float64)
        self.kron = KroneckerOperator.random_init((8, 8), (8, 8), rank=2, seed=seed + self.exonode_id * 13, freeze=True)
        self.butterfly = ButterflyOrthogonalMixer(dim=64, num_cascades=1, seed=seed + self.exonode_id * 19, freeze=True)
        self.tt_valid = TensorTrainMicroCore.random_init(modes=(2, 4, 4, 2), bond_dim=3, seed=seed + self.exonode_id * 29, freeze=True)
        self.tt_gate = TensorTrainMicroCore.random_init(modes=(2, 4, 4, 2), bond_dim=3, seed=seed + self.exonode_id * 31, freeze=True)
        self.u_swiglu = np.ascontiguousarray(rng.normal(0.0, 1.0 / math.sqrt(64.0), size=(64,)), dtype=np.float64)
        self.v_swiglu = np.ascontiguousarray(rng.normal(0.0, 1.0 / math.sqrt(64.0), size=(64,)), dtype=np.float64)
        self.b_valid = 0.0
        self.b_gate = 0.0
        self.W_lift.flags.writeable = False
        self.u_swiglu.flags.writeable = False
        self.v_swiglu.flags.writeable = False

    def forward_features(self, feat_48: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(feat_48, dtype=np.float64)
        was_1d = arr.ndim == 1
        x2d = arr.reshape(1, -1) if was_1d else arr
        if x2d.shape[1] != self.feat_dim:
            raise ValueError(f"{self.exonode_name}: expected {self.feat_dim}-D features, got {x2d.shape[1]}")
        z = x2d @ self.W_lift
        h = self.butterfly.apply(self.kron.apply(z))
        sw_scalar = (h @ self.u_swiglu) * _silu_np(h @ self.v_swiglu)
        h_mod = h + 0.1 * sw_scalar[:, None] * self.u_swiglu[None, :]
        valid_logit = self.tt_valid.contract_vector(h_mod) + self.b_valid
        gate_logit = self.tt_gate.contract_vector(h_mod) + self.b_gate
        return {
            "exonode_id": self.exonode_id,
            "exonode_name": self.exonode_name,
            "valid_logit": float(valid_logit[0]) if was_1d else valid_logit.tolist(),
            "gate_score": float(_sigmoid_np(gate_logit[0])) if was_1d else _sigmoid_np(gate_logit).tolist(),
            "latent_norm": float(np.linalg.norm(h_mod[0])) if was_1d else np.linalg.norm(h_mod, axis=1).tolist(),
        }


class ExoNodeBank5To6Bus:
    """Unified pure-NumPy cognitive bus for Banks 5-6 (ExoNodes 61-76)."""

    KERNELS: dict[str, type] = {
        "riemannian_curvature": RiemannianCurvatureKernel,
        "noether_symmetry": NoetherSymmetryKernel,
        "stoichiometric_mass_balance": StoichiometricMassBalanceKernel,
        "kirchhoff_passivity_circuit": KirchhoffPassivityKernel,
        "homological_persistent_topo": HomologicalPersistentTopoKernel,
        "martingale_arbitrage_free": MartingaleArbitrageKernel,
        "information_bottleneck_dpi": InformationBottleneckDPIKernel,
        "algorithmic_complexity_recurrence": AlgorithmicComplexityKernel,
        "navier_stokes_shock": NavierStokesShockKernel,
        "nash_vcg_incentive": NashVCGIncentiveKernel,
        "protein_chirality_ramachandran": ProteinChiralityRamachandranKernel,
        "roofline_hardware_feasibility": RooflineHardwareFeasibilityKernel,
        "bft_quorum_intersection": BFTQuorumIntersectionKernel,
        "pqc_finite_field_ntt": PQCFiniteFieldNTTKernel,
        "deontic_norm_consistency": DeonticNormConsistencyKernel,
        "se3_manifold_watertight": SE3ManifoldWatertightKernel,
    }

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.heads: dict[str, PureNumPyExoNodeHead] = {
            name: PureNumPyExoNodeHead(eid, name, feat_dim=48, seed=self.seed)
            for eid, name in zip(EXONODE_IDS, EXONODE_NAMES)
        }

    def evaluate_feature_map(self, feature_map: Mapping[str, np.ndarray]) -> dict[str, Any]:
        outputs: dict[str, Any] = {}
        for name, feat in feature_map.items():
            if name not in self.heads:
                raise KeyError(f"Unknown Bank 5-6 ExoNode: {name}")
            outputs[name] = self.heads[name].forward_features(feat)
        return _json_sanitize(
            {
                "ok": True,
                "schema_version": SCHEMA_VERSION,
                "evaluated_count": len(outputs),
                "outputs": outputs,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }
        )


def verify_all_16_kernels(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real mathematical self-tests + 48-D feature extraction across ALL 16 Kernels (Nodes 61-76)."""
    rng = np.random.default_rng(int(seed))
    checks: dict[str, bool] = {}
    feats: dict[str, np.ndarray] = {}

    # 61. RiemannianCurvatureKernel: Lorentzian metric + constant-curvature Riemann Bianchi check
    g_mink = np.diag([-1.0, 1.0, 1.0, 1.0])
    R_cc = RiemannianCurvatureKernel.constant_curvature_riemann(g_mink, sectional_k=0.5)
    sig61 = RiemannianCurvatureKernel.metric_signature(g_mink)
    sym61 = RiemannianCurvatureKernel.verify_bianchi_and_symmetries(R_cc)
    f61 = RiemannianCurvatureKernel.featurize(g_mink, R_cc)
    checks["node_61_riemannian_curvature"] = bool(
        sig61["is_lorentzian"] and sym61["bianchi_valid"] and f61.shape == (48,) and np.all(np.isfinite(f61))
    )
    feats["riemannian_curvature"] = f61

    # 62. NoetherSymmetryKernel: conservative 2D 2-body harmonic oscillator + continuity
    sim62 = NoetherSymmetryKernel.simulate_two_body_harmonic(
        np.array([1.0, 0.0]),
        np.array([-1.0, 0.0]),
        np.array([0.0, 0.6]),
        np.array([0.0, -0.4]),
        n_steps=8,
        dt=0.1,
    )
    rho62 = np.ones((8, 4), dtype=np.float64) * 0.25
    flux62 = np.zeros((7, 4), dtype=np.float64)
    ev62 = NoetherSymmetryKernel.evaluate_noether_trajectory(
        sim62["positions"], sim62["velocities"], sim62["masses"], sim62["potential_energies"], rho62, flux62
    )
    f62 = NoetherSymmetryKernel.featurize(
        sim62["positions"], sim62["velocities"], sim62["masses"], sim62["potential_energies"], rho62, flux62
    )
    checks["node_62_noether_symmetry"] = bool(ev62["all_conserved"] and f62.shape == (48,) and np.all(np.isfinite(f62)))
    feats["noether_symmetry"] = f62

    # 63. StoichiometricMassBalanceKernel: 2 H2 + O2 -> 2 H2O exact balance
    ev63 = StoichiometricMassBalanceKernel.verify_chemical_equation([(2, "H2"), (1, "O2")], [(2, "H2O")])
    A63 = np.array(
        [
            [2, 0, 2, 0, 0, 0],
            [0, 2, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    q63 = np.zeros(6, dtype=np.float64)
    nu63 = np.array([-2, -1, 2, 0, 0, 0], dtype=np.float64)
    f63 = StoichiometricMassBalanceKernel.featurize(A63, q63, nu63)
    checks["node_63_stoichiometric_mass_balance"] = bool(
        ev63["is_balanced"] and f63.shape == (48,) and np.all(np.isfinite(f63))
    )
    feats["stoichiometric_mass_balance"] = f63

    # 64. KirchhoffPassivityKernel: DC solve on K4 passive resistor network + Tellegen's theorem
    A64 = KirchhoffPassivityKernel.K4_INCIDENCE
    dc64 = KirchhoffPassivityKernel.solve_dc_network(
        A64,
        conductances=np.array([1.0, 2.0, 1.5, 1.0, 2.5, 1.2]),
        branch_source_currents=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    ev64 = KirchhoffPassivityKernel.verify_circuit(
        A64, dc64["branch_voltages"], dc64["branch_currents"], [False, True, True, True, True, True]
    )
    f64 = KirchhoffPassivityKernel.featurize(dc64["branch_voltages"], dc64["branch_currents"])
    checks["node_64_kirchhoff_passivity_circuit"] = bool(
        ev64["kcl_ok"] and ev64["kvl_ok"] and ev64["tellegen_ok"] and f64.shape == (48,) and np.all(np.isfinite(f64))
    )
    feats["kirchhoff_passivity_circuit"] = f64

    # 65. HomologicalPersistentTopoKernel: empty tetrahedron shell (S^2: beta_2=1)
    edges65 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    tris65 = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    hom65 = HomologicalPersistentTopoKernel.compute_homology(6, edges65, tris65)
    f65 = HomologicalPersistentTopoKernel.featurize(edges65, tris65)
    checks["node_65_homological_persistent_topo"] = bool(
        hom65["euler_poincare_match"] and hom65["beta_2"] == 1 and f65.shape == (48,) and np.all(np.isfinite(f65))
    )
    feats["homological_persistent_topo"] = f65

    # 66. MartingaleArbitrageKernel: risk-neutral two-step binomial tree exact no-arbitrage
    S0, R_rate = 100.0, 1.05
    u_fac, d_fac = 1.2, 0.85
    q_rn = (R_rate - d_fac) / (u_fac - d_fac)
    S1 = [S0 * u_fac, S0 * d_fac]
    p0 = [q_rn, 1.0 - q_rn]
    S2 = [S0 * u_fac * u_fac, S0 * u_fac * d_fac, S0 * d_fac * u_fac, S0 * d_fac * d_fac]
    p1_cond = [q_rn, 1.0 - q_rn, q_rn, 1.0 - q_rn]
    strikes = [85.0, 100.0, 115.0]
    tree66 = MartingaleArbitrageKernel.price_two_step_tree_risk_neutral(S0, R_rate, S1, S2, strikes)
    ev66 = MartingaleArbitrageKernel.verify_market_and_martingale(
        S0, R_rate, S1, p0, S2, p1_cond, strikes, tree66["calls"], tree66["puts"]
    )
    f66 = MartingaleArbitrageKernel.featurize(
        S0, R_rate, S1, p0, S2, p1_cond, strikes, tree66["calls"], tree66["puts"]
    )
    checks["node_66_martingale_arbitrage_free"] = bool(
        ev66["is_martingale"] and ev66["is_arbitrage_free"] and f66.shape == (48,) and np.all(np.isfinite(f66))
    )
    feats["martingale_arbitrage_free"] = f66

    # 67. InformationBottleneckDPIKernel: exact Markov DPI + Blahut-Arimoto capacity
    p_x = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    W_yx = np.array([[0.85, 0.10, 0.05], [0.10, 0.80, 0.10], [0.05, 0.10, 0.85]], dtype=np.float64)
    W_zy = np.array([[0.80, 0.15, 0.05], [0.15, 0.70, 0.15], [0.05, 0.15, 0.80]], dtype=np.float64)
    ev67 = InformationBottleneckDPIKernel.evaluate_bottleneck_and_capacity(
        p_x, W_yx, W_zy, target_rate_bits=0.30
    )
    f67 = InformationBottleneckDPIKernel.featurize(
        p_x, W_yx, W_zy, claimed_I_XZ=float(ev67["I_XZ_true"]), target_rate_bits=0.30
    )
    checks["node_67_information_bottleneck_dpi"] = bool(
        ev67["dpi_valid"] and ev67["rate_feasible"] and f67.shape == (48,) and np.all(np.isfinite(f67))
    )
    feats["information_bottleneck_dpi"] = f67

    # 68. AlgorithmicComplexityKernel: MergeSort T(n) = 2 T(n/2) + n -> Case 2 feasible
    ev68 = AlgorithmicComplexityKernel.analyze_recurrence(a=2.0, b=2.0, d=1.0, k=0.0, n=100_000.0)
    f68 = AlgorithmicComplexityKernel.featurize(a=2.0, b=2.0, d=1.0, k=0.0, n=100_000.0)
    checks["node_68_algorithmic_complexity_recurrence"] = bool(
        ev68["master_case"] == 2 and ev68["is_feasible"] and f68.shape == (48,) and np.all(np.isfinite(f68))
    )
    feats["algorithmic_complexity_recurrence"] = f68

    # 69. NavierStokesShockKernel: streamfunction div-free + Rankine-Hugoniot M1=2.0 shock
    yy, xx = np.meshgrid(np.linspace(0, 2 * math.pi, 8, endpoint=False), np.linspace(0, 2 * math.pi, 8, endpoint=False), indexing="ij")
    psi69 = np.sin(xx) * np.cos(yy)
    u69, v69 = NavierStokesShockKernel.velocity_from_streamfunction(psi69, dx=2 * math.pi / 8, dy=2 * math.pi / 8)
    sh69 = NavierStokesShockKernel.solve_normal_shock(rho1=1.2, p1=101325.0, m1=2.0)
    ev69 = NavierStokesShockKernel.evaluate_fluid_and_shock(
        u69, v69, sh69["rho1"], sh69["u1"], sh69["p1"], sh69["rho2"], sh69["u2"], sh69["p2"]
    )
    f69 = NavierStokesShockKernel.featurize(
        u69, v69, sh69["rho1"], sh69["u1"], sh69["p1"], sh69["rho2"], sh69["u2"], sh69["p2"]
    )
    checks["node_69_navier_stokes_shock"] = bool(
        ev69["regime"] == 0 and f69.shape == (48,) and np.all(np.isfinite(f69))
    )
    feats["navier_stokes_shock"] = f69

    # 70. NashVCGIncentiveKernel: 3x3 Rock-Paper-Scissors mixed NE + 4-bidder VCG Clarke pivot
    U1 = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
    U2 = -U1
    x70 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    y70 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    vals70 = np.array([10.0, 7.0, 4.0, 1.0])
    slots70 = np.array([1.0, 0.5, 0.0, 0.0])
    vcg70 = NashVCGIncentiveKernel.compute_vcg_auction(vals70, slots70)
    ev70 = NashVCGIncentiveKernel.evaluate_game_and_vcg(U1, U2, x70, y70, vals70, slots70, vcg70["payments"])
    f70 = NashVCGIncentiveKernel.featurize(U1, U2, x70, y70, vals70, slots70, vcg70["payments"])
    checks["node_70_nash_vcg_incentive"] = bool(
        ev70["regime"] == 0 and f70.shape == (48,) and np.all(np.isfinite(f70))
    )
    feats["nash_vcg_incentive"] = f70

    # 71. ProteinChiralityRamachandranKernel: proper SO(3) frame + alpha-helix Ramachandran pairs
    R71 = np.eye(3, dtype=np.float64)
    pairs71 = [(-60.0, -45.0), (-63.0, -42.0), (-58.0, -47.0), (-120.0, 130.0)]
    ev71 = ProteinChiralityRamachandranKernel.evaluate_protein_geometry(R71, pairs71)
    f71 = ProteinChiralityRamachandranKernel.featurize(R71, pairs71)
    checks["node_71_protein_chirality_ramachandran"] = bool(
        ev71["all_ramachandran_allowed"] and ev71["regime"] == 0 and f71.shape == (48,) and np.all(np.isfinite(f71))
    )
    feats["protein_chirality_ramachandran"] = f71

    # 72. RooflineHardwareFeasibilityKernel: realistic feasible transformer decode step
    wl72 = RooflineHardwareFeasibilityKernel.transformer_decode_workload(
        7.0, n_layers=32, n_kv_heads=8, head_dim=128, seq_len=2048, batch_size=1, bytes_per_param=0.5
    )
    ev72 = RooflineHardwareFeasibilityKernel.evaluate_roofline(
        wl72["flops"], wl72["bytes_moved"], wl72["pcie_bytes"], wl72["weights_gb"], wl72["kv_cache_gb"], wl72["activation_gb"],
        peak_tflops=100.0, mem_bw_gbs=1000.0, vram_gb=24.0, pcie_bw_gbs=64.0,
    )
    f72 = RooflineHardwareFeasibilityKernel.featurize(
        wl72["flops"], wl72["bytes_moved"], wl72["pcie_bytes"], wl72["weights_gb"], wl72["kv_cache_gb"], wl72["activation_gb"],
        peak_tflops=100.0, mem_bw_gbs=1000.0, vram_gb=24.0, pcie_bw_gbs=64.0,
    )
    checks["node_72_roofline_hardware_feasibility"] = bool(
        ev72["is_feasible"] and (not ev72["is_oom"]) and f72.shape == (48,) and np.all(np.isfinite(f72))
    )
    feats["roofline_hardware_feasibility"] = f72

    # 73. BFTQuorumIntersectionKernel: n=7, f=2, q=5 valid intersection
    ev73 = BFTQuorumIntersectionKernel.verify_bft_consensus(7, 2, 5, [0, 1, 2, 3, 4], [2, 3, 4, 5, 6])
    f73 = BFTQuorumIntersectionKernel.featurize(7, 2, 5, [0, 1, 2, 3, 4], [2, 3, 4, 5, 6])
    checks["node_73_bft_quorum_intersection"] = bool(
        ev73["safety_ok"] and ev73["liveness_ok"] and f73.shape == (48,) and np.all(np.isfinite(f73))
    )
    feats["bft_quorum_intersection"] = f73

    # 74. PQCFiniteFieldNTTKernel: ML-KEM q=3329 negacyclic NTT multiplication (n=8) + RLWE margin
    a74 = rng.integers(0, 3329, size=(8,))
    b74 = rng.integers(0, 3329, size=(8,))
    c74 = PQCFiniteFieldNTTKernel.ntt_mul_negacyclic(a74, b74, q=3329)
    e74 = rng.integers(-4, 5, size=(8,))
    ev74 = PQCFiniteFieldNTTKernel.evaluate_ntt_and_lwe(a74, b74, c74, e74, q=3329)
    f74 = PQCFiniteFieldNTTKernel.featurize(a74, b74, c74, e74, q=3329)
    checks["node_74_pqc_finite_field_ntt"] = bool(
        ev74["ntt_ok"] and ev74["lwe_safe"] and f74.shape == (48,) and np.all(np.isfinite(f74))
    )
    feats["pqc_finite_field_ntt"] = f74

    # 75. DeonticNormConsistencyKernel: consistent SDL rule set with Lex Superior precedence
    rules75 = [
        {"action": 0, "modality": "O", "authority": 3, "specificity": 2, "recency": 1},
        {"action": 1, "modality": "P", "authority": 2, "specificity": 1, "recency": 2},
        {"action": 2, "modality": "F", "authority": 3, "specificity": 1, "recency": 3},
    ]
    ev75 = DeonticNormConsistencyKernel.evaluate_norm_system(rules75)
    f75 = DeonticNormConsistencyKernel.featurize(rules75)
    checks["node_75_deontic_norm_consistency"] = bool(
        ev75["is_consistent"] and ev75["is_dag"] and f75.shape == (48,) and np.all(np.isfinite(f75))
    )
    feats["deontic_norm_consistency"] = f75

    # 76. SE3ManifoldWatertightKernel: exact SE(3) rigid transform + watertight tetrahedron mesh
    T76 = SE3ManifoldWatertightKernel.se3_from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.85, np.array([1.0, -2.0, 0.5]))
    _, faces76 = SE3ManifoldWatertightKernel.make_tetrahedron_mesh()
    ev76 = SE3ManifoldWatertightKernel.evaluate_se3_and_mesh(T76, faces76)
    f76 = SE3ManifoldWatertightKernel.featurize(T76, faces76)
    checks["node_76_se3_manifold_watertight"] = bool(
        ev76["regime"] == 0 and f76.shape == (48,) and np.all(np.isfinite(f76))
    )
    feats["se3_manifold_watertight"] = f76

    bus = ExoNodeBank5To6Bus(seed=seed)
    bus_eval = bus.evaluate_feature_map(feats)
    passed = sum(1 for v in checks.values() if v is True)
    return _json_sanitize(
        {
            "ok": bool(passed == 16 and bus_eval["ok"] is True and bus_eval["evaluated_count"] == 16),
            "checks": checks,
            "kernels_passed": passed,
            "kernels_total": 16,
            "bus_evaluated_count": bus_eval["evaluated_count"],
        }
    )


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run real NumPy mathematical verification and bus evaluation over Banks 5-6 (ExoNodes 61-76)."""
    res = verify_all_16_kernels(seed=seed)
    payload = {
        "ok": bool(res["ok"]),
        "module": MODULE_NAME,
        "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
        "exonode_count": len(EXONODE_NAMES),
        "bank_indices": [b["bank_index"] for b in BANK_METADATA],
        "kernels_passed": res["kernels_passed"],
        "kernels_total": res["kernels_total"],
        "bus_evaluated_count": res["bus_evaluated_count"],
        "checks": res["checks"],
    }
    payload = _json_sanitize(payload)
    payload["receipt_sha256"] = sha256_json(payload)
    return payload


if __name__ == "__main__":
    print(json.dumps(smoke_verify(), indent=2, sort_keys=True, allow_nan=False))
