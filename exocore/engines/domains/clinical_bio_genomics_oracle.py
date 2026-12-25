#!/usr/bin/env python3
"""Tool #34: Deterministic Structural Biology Geometry, Genomics/Pathway Enrichment & Clinical Bayes/Epidemiology Oracle.

100% deterministic, zero-fabrication quantitative structural biology, population genomics,
pathway enrichment, Bayesian clinical diagnostics, and compartmental epidemiology verification
engine built purely on Python stdlib + NumPy (ZERO SciPy, ZERO Biopython, ZERO SymPy,
ZERO eval/exec/compile/__import__, strict resource/iteration caps, guaranteed finite
JSON-serializable responses without NaN/Inf).

Modes:
  1. `protein_structure_geometry`:
     - Exact Kabsch Optimal 3D Rigid Superposition & RMSD (`kabsch_rmsd`): centers point clouds
       P and Q, computes SVD of H = P_c^T Q_c (with optional positive weights), strictly enforces
       proper rotation det(R) = +1 by flipping the sign of the smallest singular vector when
       det(V U^T) < 0 so chiral L-amino-acid proteins NEVER mirror-reflect, and verifies
       det(R) == +1.0, R^T R == I, and spectral-vs-direct RMSD agreement.
     - Exact Backbone Ramachandran Dihedral Angles (`ramachandran_dihedrals`): computes IUPAC-IUB
       (phi, psi, omega) torsion angles from 3D (N, CA, C) residue coordinates via numerically
       exact atan2 cross-product geometry, classifies canonical alpha-helix, beta-sheet,
       left-handed helix, allowed bridge, and steric-clash zones plus trans/cis/twisted peptide
       bond omega (plus `ideal_backbone` NeRF generator for verification).
     - Exact Protein Physicochemical Properties (`protein_physicochem`): across all 20 standard
       amino acids, computes exact Henderson-Hasselbalch net charge at any pH, exact isoelectric
       point (pI) via monotonic bisection to <1e-12 residual, IUPAC average & monoisotopic
       molecular weights derived from exact atomic formulas, Pace (1995) 280 nm molar extinction
       coefficients (reduced & disulfide-oxidized), and Kyte-Doolittle (1982) GRAVY + sliding-
       window hydropathy profile.

  2. `genomics_popgen_enrichment`:
     - Exact Hardy-Weinberg Equilibrium & Linkage Disequilibrium (`hwe_and_ld`): exact allele
       frequencies, expected genotype counts, Wright's F_IS, Pearson chi-square & erfc p-value,
       exact Wigginton/Haldane-Levene conditional exact HWE p-value via pure math.lgamma
       log-sum-exp (zero overflow), and 2-locus Linkage Disequilibrium (D, D_max, D', |D'|, r^2,
       exact haplotype chi-square & Fisher test).
     - Exact Gene-Set / Pathway Over-Representation Analysis (`pathway_ora`): exact one-sided
       enrichment, depletion, and two-sided Fisher's exact / hypergeometric p-values via pure
       math.lgamma log-sum-exp (zero overflow at N = 20,000+ genome scale), fold enrichment,
       odds ratio, and exact monotonic step-up Benjamini-Hochberg FDR q-values + Bonferroni
       adjusted p-values across multi-pathway panels (plus standalone `benjamini_hochberg`).
     - Exact Phred Quality / Bayesian Diploid Genotype Caller (`diploid_genotype_caller`):
       computes exact log-likelihoods, VCF Phred-scaled likelihoods (PL), Bayes posterior
       probabilities P(AA, AB, BB | reads, Q) via log-sum-exp under biallelic or 4-base GATK/Li
       error models, called genotype, and exact log-space Genotype Quality (GQ).

  3. `clinical_bayes_epidemiology`:
     - Exact Sequential Multi-Test Bayesian Diagnostic Engine & ROC-AUC (`diagnostic_bayes`):
       updates prior disease prevalence sequentially across ordered diagnostic tests using
       exact LR+, LR-, posterior probabilities, PPV, NPV, accuracy, F1, Youden's J, confusion-
       matrix audit, and exact tie-aware ROC curve + ROC-AUC cross-checked between exact
       trapezoidal integration and O(N log N) midrank Mann-Whitney U statistic.
     - Exact SEIR / SIR / Vaccinated Compartment ODE Simulator (`seir_epidemiology`): pure-NumPy
       adaptive Dormand-Prince RK45 solver computing exact basic & effective reproduction numbers
       (R0, R_eff), herd-immunity threshold p_c = max(0, 1 - 1/R0), critical vaccine coverage
       for imperfect efficacy, Hermite-refined peak infected fraction & time, final attack size
       cross-checked against the exact Kermack-McKendrick transcendental equation
       R_inf = 1 - exp(-R0 * R_inf) (both infinitesimal-seed and exact finite-seed forms),
       and exact population conservation S + E + I + R (+ V) == N (< 1e-10).
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_KABSCH_POINTS = 50_000
_MAX_RESIDUES = 20_000
_MAX_SEQUENCE_LEN = 100_000
_MAX_PH_POINTS = 1_000
_MAX_HWE_SAMPLES = 500_000
_MAX_ORA_PATHWAYS = 10_000
_MAX_ORA_UNIVERSE = 10_000_000
_MAX_GENOTYPE_READS = 50_000
_MAX_DIAGNOSTIC_TESTS = 500
_MAX_ROC_SAMPLES = 100_000
_MAX_RK45_STEPS = 200_000
_MAX_TRAJECTORY_SAMPLES = 4_000


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
CLINICAL_BIO_GENOMICS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "clinical_bio_genomics_oracle",
        "description": (
            "100% deterministic, zero-fabrication Structural Biology Geometry, Genomics/Pathway "
            "Enrichment & Clinical Diagnostic Bayes/Epidemiology Oracle (pure Python stdlib + "
            "NumPy; zero SciPy, zero Biopython, zero eval/exec). Modes: "
            "`protein_structure_geometry` (ops: `kabsch_rmsd`, `ramachandran_dihedrals`, "
            "`ideal_backbone`, `protein_physicochem`: exact Kabsch 3D rigid superposition & RMSD "
            "enforcing proper chiral rotation det(R)=+1 with R^T R=I verification; exact IUPAC "
            "backbone Ramachandran (phi, psi, omega) dihedral angles & secondary-structure/clash "
            "classification; exact protein pI via Henderson-Hasselbalch bisection, net charge(pH), "
            "IUPAC average & monoisotopic MW, 280 nm extinction coefficient, and Kyte-Doolittle "
            "GRAVY/hydropathy across all 20 standard amino acids), "
            "`genomics_popgen_enrichment` (ops: `hwe_and_ld`, `pathway_ora`, `benjamini_hochberg`, "
            "`diploid_genotype_caller`: exact Hardy-Weinberg equilibrium expected counts, Pearson "
            "chi-square, and Wigginton/Haldane exact p-value via log-gamma + Linkage Disequilibrium "
            "D, D', r^2; exact one-sided & two-sided Fisher's exact/hypergeometric pathway ORA via "
            "log-sum-exp lgamma with zero overflow at N=20,000+ plus monotonic Benjamini-Hochberg "
            "FDR q-values; exact Phred Q-score Bayesian diploid genotype caller for AA/AB/BB "
            "posteriors, PL, and GQ), "
            "`clinical_bayes_epidemiology` (ops: `diagnostic_bayes`, `roc_auc`, `seir_epidemiology`: "
            "exact sequential multi-test Bayesian diagnostic updating with LR+, LR-, PPV, NPV, F1, "
            "and exact tie-aware ROC-AUC cross-checked against Mann-Whitney U; pure-NumPy adaptive "
            "Dormand-Prince RK45 SEIR/SIR/vaccinated ODE simulator computing exact herd-immunity "
            "threshold p_c=1-1/R0, peak infected fraction/time, Kermack-McKendrick transcendental "
            "final attack size cross-check, and population conservation S+E+I+R==N < 1e-10)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "protein_structure_geometry",
                        "genomics_popgen_enrichment",
                        "clinical_bayes_epidemiology",
                    ],
                    "description": (
                        "Structural biology geometry, genomics/population genetics & pathway "
                        "enrichment, or clinical Bayesian diagnostics & SEIR epidemiology mode."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters including optional `op` selector.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Validation, Parsing & JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_nonneg_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {x}")
    return x


def _as_positive_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {x}")
    return x


def _as_prob_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x < 0.0 or x > 1.0:
        raise ValueError(f"Parameter '{name}' must be in [0, 1], got {x}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        return int(s, 10)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isfinite(f) and f.is_integer():
            return int(f)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _as_nonneg_int(val: Any, name: str) -> int:
    n = _as_strict_int(val, name)
    if n < 0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {n}")
    return n


def _parse_point_cloud_3d(raw: Any, name: str, max_points: int = _MAX_KABSCH_POINTS) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise ValueError(f"Point cloud '{name}' must have shape (N, 3), got {raw.shape}")
        if raw.shape[0] == 0 or raw.shape[0] > max_points:
            raise ValueError(f"Point cloud '{name}' length {raw.shape[0]} out of range [1, {max_points}]")
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Point cloud '{name}' contains non-finite coordinates")
        return arr

    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Point cloud '{name}' must be a list of [x, y, z] points, got {type(raw).__name__}")
    n = len(raw)
    if n == 0 or n > max_points:
        raise ValueError(f"Point cloud '{name}' length {n} out of range [1, {max_points}]")
    rows: list[list[float]] = []
    for i, pt in enumerate(raw):
        if not isinstance(pt, (list, tuple, np.ndarray)) or len(pt) != 3:
            raise ValueError(f"Point '{name}[{i}]' must have length 3")
        rows.append([
            _as_finite_float(pt[0], f"{name}[{i}][0]"),
            _as_finite_float(pt[1], f"{name}[{i}][1]"),
            _as_finite_float(pt[2], f"{name}[{i}][2]"),
        ])
    return np.asarray(rows, dtype=np.float64)


def _parse_vec3(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.shape != (3,):
            raise ValueError(f"Vector '{name}' must have shape (3,), got {raw.shape}")
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Vector '{name}' contains non-finite values")
        return arr
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Vector '{name}' must be a 3-element list")
    return np.asarray(
        [
            _as_finite_float(raw[0], f"{name}[0]"),
            _as_finite_float(raw[1], f"{name}[1]"),
            _as_finite_float(raw[2], f"{name}[2]"),
        ],
        dtype=np.float64,
    )


def _clean_float(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Non-finite floating-point value encountered: {xf!r}")
    return 0.0 if xf == 0.0 else xf


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


def _logsumexp(log_vals: list[float] | np.ndarray) -> float:
    if isinstance(log_vals, np.ndarray):
        if log_vals.size == 0:
            return float("-inf")
        m = float(np.max(log_vals))
        if not math.isfinite(m):
            return m
        return m + math.log(float(np.sum(np.exp(log_vals - m))))
    if not log_vals:
        return float("-inf")
    m = max(log_vals)
    if not math.isfinite(m):
        return m
    return m + math.log(math.fsum(math.exp(v - m) for v in log_vals))


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _safe_exp_prob(log_p: float) -> float:
    if log_p >= 0.0:
        return 1.0
    if log_p < -745.0:
        return 0.0
    p = math.exp(log_p)
    return min(1.0, max(0.0, p))


# ===========================================================================
# MODE 1: PROTEIN STRUCTURE GEOMETRY
# ===========================================================================

# Standard Engh & Huber (1991) protein backbone geometry constants
_BOND_N_CA = 1.458    # Angstrom
_BOND_CA_C = 1.525    # Angstrom
_BOND_C_N = 1.329     # Angstrom
_ANGLE_C_N_CA = math.radians(121.7)
_ANGLE_N_CA_C = math.radians(111.2)
_ANGLE_CA_C_N = math.radians(116.2)

# Exact IUPAC atomic weights (matching ExPASy ProtParam average & exact monoisotopic masses)
_ATOMIC_AVG: dict[str, float] = {
    "C": 12.0107,
    "H": 1.00794,
    "N": 14.0067,
    "O": 15.9994,
    "S": 32.065,
}
_ATOMIC_MONO: dict[str, float] = {
    "C": 12.0000000,
    "H": 1.00782503223,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "S": 31.9720711744,
}
_WATER_AVG_MASS = 2.0 * _ATOMIC_AVG["H"] + _ATOMIC_AVG["O"]       # 18.01528 Da
_WATER_MONO_MASS = 2.0 * _ATOMIC_MONO["H"] + _ATOMIC_MONO["O"]    # 18.01056468403 Da

# Exact neutral free amino acid elemental compositions (C, H, N, O, S) for all 20 standard AAs
_AA_FORMULAS: dict[str, tuple[int, int, int, int, int]] = {
    "A": (3, 7, 1, 2, 0),
    "R": (6, 14, 4, 2, 0),
    "N": (4, 8, 2, 3, 0),
    "D": (4, 7, 1, 4, 0),
    "C": (3, 7, 1, 2, 1),
    "E": (5, 9, 1, 4, 0),
    "Q": (5, 10, 2, 3, 0),
    "G": (2, 5, 1, 2, 0),
    "H": (6, 9, 3, 2, 0),
    "I": (6, 13, 1, 2, 0),
    "L": (6, 13, 1, 2, 0),
    "K": (6, 14, 2, 2, 0),
    "M": (5, 11, 1, 2, 1),
    "F": (9, 11, 1, 2, 0),
    "P": (5, 9, 1, 2, 0),
    "S": (3, 7, 1, 3, 0),
    "T": (4, 9, 1, 3, 0),
    "W": (11, 12, 2, 2, 0),
    "Y": (9, 11, 1, 3, 0),
    "V": (5, 11, 1, 2, 0),
}

_AA_RESIDUE_AVG_MASS: dict[str, float] = {
    aa: (
        c * _ATOMIC_AVG["C"]
        + h * _ATOMIC_AVG["H"]
        + n * _ATOMIC_AVG["N"]
        + o * _ATOMIC_AVG["O"]
        + s * _ATOMIC_AVG["S"]
        - _WATER_AVG_MASS
    )
    for aa, (c, h, n, o, s) in _AA_FORMULAS.items()
}
_AA_RESIDUE_MONO_MASS: dict[str, float] = {
    aa: (
        c * _ATOMIC_MONO["C"]
        + h * _ATOMIC_MONO["H"]
        + n * _ATOMIC_MONO["N"]
        + o * _ATOMIC_MONO["O"]
        + s * _ATOMIC_MONO["S"]
        - _WATER_MONO_MASS
    )
    for aa, (c, h, n, o, s) in _AA_FORMULAS.items()
}

# Exact Kyte & Doolittle (1982) Hydropathy Index across all 20 standard amino acids
KYTE_DOOLITTLE: dict[str, float] = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}

# Standard biochemical pKa tables (ExPASy/Bjellqvist default, EMBOSS, Lehninger)
PKA_SCALES: dict[str, dict[str, float]] = {
    "expasy": {
        "N_term": 7.50,
        "C_term": 3.55,
        "D": 4.05,
        "E": 4.45,
        "C": 9.00,
        "Y": 10.00,
        "H": 5.98,
        "K": 10.00,
        "R": 12.00,
    },
    "emboss": {
        "N_term": 8.60,
        "C_term": 3.60,
        "D": 3.90,
        "E": 4.10,
        "C": 8.50,
        "Y": 10.10,
        "H": 6.50,
        "K": 10.80,
        "R": 12.50,
    },
    "lehninger": {
        "N_term": 9.69,
        "C_term": 2.34,
        "D": 3.86,
        "E": 4.25,
        "C": 8.33,
        "Y": 10.07,
        "H": 6.00,
        "K": 10.53,
        "R": 12.48,
    },
}

# Pace et al. (1995) molar extinction coefficients at 280 nm (M^-1 cm^-1)
_EXTINCTION_280 = {
    "W": 5500.0,
    "Y": 1490.0,
    "SS": 125.0,  # per cystine disulfide bond
}


def kabsch_superpose(
    P: np.ndarray,
    Q: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact Kabsch optimal proper-rotation 3D superposition mapping P onto Q: P' = P R^T + t.

    Strictly enforces det(R) == +1.0 (SO(3)) so chiral L-amino-acid structures NEVER mirror-reflect.
    """
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"P and Q must have identical shape (N, 3), got {P.shape} and {Q.shape}")
    n = P.shape[0]
    if n < 1:
        raise ValueError("Point clouds must contain at least 1 point")

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"weights must have length {n}, got shape {w.shape}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be finite, non-negative, with positive sum")

    w_sum = float(np.sum(w))
    w_norm = w / w_sum

    # Pre-alignment RMSD
    diff_pre = P - Q
    pre_rmsd = math.sqrt(float(np.sum(w_norm * np.sum(diff_pre * diff_pre, axis=1))))

    # Centroids & centered coordinates
    centroid_P = np.sum(P * w_norm[:, None], axis=0)
    centroid_Q = np.sum(Q * w_norm[:, None], axis=0)
    Pc = P - centroid_P
    Qc = Q - centroid_Q

    # Cross-covariance H = P_c^T W Q_c (equals P_c^T Q_c for uniform weights)
    H = (Pc * w[:, None]).T @ Qc
    U, S, Vt = np.linalg.svd(H)
    V = Vt.T

    # Enforce proper rotation det(R) == +1 by flipping sign of smallest singular vector if needed
    raw_det = float(np.linalg.det(V @ U.T))
    sign_d = 1.0 if raw_det >= 0.0 else -1.0
    reflection_prevented = raw_det < 0.0

    D_mat = np.diag([1.0, 1.0, sign_d])
    R = V @ D_mat @ U.T
    t = centroid_Q - R @ centroid_P

    # Aligned points: for column vector p_i, p'_i = R p_i + t -> row form P R^T + t
    P_aligned = Pc @ R.T + centroid_Q
    residuals = P_aligned - Q
    sq_dists = np.sum(residuals * residuals, axis=1)
    rmsd = math.sqrt(max(0.0, float(np.sum(w_norm * sq_dists))))

    # Independent spectral Kabsch RMSD check: E = sum w_i (||pc_i||^2 + ||qc_i||^2) - 2*(s1 + s2 + sign_d*s3)
    E0 = float(np.sum(w * (np.sum(Pc * Pc, axis=1) + np.sum(Qc * Qc, axis=1))))
    E_proper = max(0.0, E0 - 2.0 * (float(S[0]) + float(S[1]) + sign_d * float(S[2])))
    spectral_rmsd = math.sqrt(E_proper / w_sum)

    # Direct coordinate-space improper RMSD (avoids sqrt(eps_mach) cancellation near 0)
    R_improper = V @ U.T
    res_improper = (Pc @ R_improper.T + centroid_Q) - Q
    improper_rmsd = math.sqrt(max(0.0, float(np.sum(w_norm * np.sum(res_improper * res_improper, axis=1)))))

    # Exact SO(3) verification
    det_R = float(np.linalg.det(R))
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    is_proper = abs(det_R - 1.0) < 1e-12 and orth_err < 1e-12

    res: dict[str, Any] = {
        "ok": True,
        "mode": "protein_structure_geometry",
        "op": "kabsch_rmsd",
        "n_points": n,
        "weighted": weights is not None,
        "R": R.tolist(),
        "t": t.tolist(),
        "rmsd": rmsd,
        "spectral_rmsd": spectral_rmsd,
        "rmsd_spectral_diff": abs(rmsd - spectral_rmsd),
        "pre_alignment_rmsd": pre_rmsd,
        "centroid_P": centroid_P.tolist(),
        "centroid_Q": centroid_Q.tolist(),
        "singular_values": S.tolist(),
        "raw_svd_det": raw_det,
        "reflection_prevented": reflection_prevented,
        "improper_rmsd_if_reflection_allowed": improper_rmsd,
        "det_R": det_R,
        "orthogonality_error": orth_err,
        "is_proper_rotation": is_proper,
        "verification": {
            "det_R_is_plus_one": abs(det_R - 1.0) < 1e-12,
            "R_transpose_R_is_I": orth_err < 1e-12,
            "chiral_handedness_preserved": is_proper,
        },
    }
    if n <= 500:
        res["P_aligned"] = P_aligned.tolist()
        res["per_point_distances"] = np.sqrt(np.maximum(0.0, sq_dists)).tolist()
    return res


def compute_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Exact IUPAC-IUB signed dihedral/torsion angle in (-180, +180] degrees via atan2."""
    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2

    b2_norm = float(np.linalg.norm(b2))
    if b2_norm < 1e-12:
        raise ValueError("Central bond vector p2 - p1 has zero length; dihedral undefined")
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1_norm = float(np.linalg.norm(n1))
    n2_norm = float(np.linalg.norm(n2))
    if n1_norm < 1e-12 or n2_norm < 1e-12:
        raise ValueError("Collinear atoms encountered; dihedral angle undefined")

    # Exact vector identity: (n1 x n2) . b2_hat = ||b2|| * (b1 . (b2 x b3))
    y = b2_norm * float(np.dot(b1, n2))
    x = float(np.dot(n1, n2))
    deg = math.degrees(math.atan2(y, x))
    if deg <= -180.0:
        deg = 180.0
    return deg


def _nerf_place_atom(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond_length: float,
    bond_angle_rad: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Exact Natural Extension Reference Frame (NeRF) 3D placement of atom D from (A, B, C)."""
    bc = c - b
    bc_hat = bc / float(np.linalg.norm(bc))
    n = np.cross(b - a, bc_hat)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-12:
        raise ValueError("Collinear reference frame in NeRF placement")
    n_hat = n / n_norm
    m_hat = np.cross(n_hat, bc_hat)

    tau = math.radians(dihedral_deg)
    sin_th = math.sin(bond_angle_rad)
    cos_th = math.cos(bond_angle_rad)
    offset = bond_length * (
        -cos_th * bc_hat
        + sin_th * math.cos(tau) * m_hat
        + sin_th * math.sin(tau) * n_hat
    )
    return c + offset


def build_ideal_backbone_coords(
    phi_deg: float | list[float],
    psi_deg: float | list[float],
    n_residues: int = 5,
    omega_deg: float | list[float] = 180.0,
) -> list[dict[str, Any]]:
    """Build exact 3D (N, CA, C) coordinates for an n-residue peptide with specified (phi, psi, omega)."""
    if n_residues < 2 or n_residues > _MAX_RESIDUES:
        raise ValueError(f"n_residues must be in [2, {_MAX_RESIDUES}], got {n_residues}")

    def _expand(val: float | list[float], name: str) -> list[float]:
        if isinstance(val, (list, tuple)):
            if len(val) != n_residues:
                raise ValueError(f"'{name}' list length {len(val)} must equal n_residues={n_residues}")
            return [_as_finite_float(v, f"{name}[{i}]") for i, v in enumerate(val)]
        x = _as_finite_float(val, name)
        return [x] * n_residues

    phis = _expand(phi_deg, "phi_deg")
    psis = _expand(psi_deg, "psi_deg")
    omegas = _expand(omega_deg, "omega_deg")

    # Seed residue 0 in exact standard bond lengths and N-CA-C angle
    n0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ca0 = np.array([_BOND_N_CA, 0.0, 0.0], dtype=np.float64)
    c0 = ca0 + _BOND_CA_C * np.array(
        [-math.cos(_ANGLE_N_CA_C), math.sin(_ANGLE_N_CA_C), 0.0],
        dtype=np.float64,
    )
    residues: list[dict[str, Any]] = [
        {"resseq": 1, "N": n0.tolist(), "CA": ca0.tolist(), "C": c0.tolist()}
    ]

    prev_n, prev_ca, prev_c = n0, ca0, c0
    for i in range(1, n_residues):
        # psi_{i-1} = dihedral(N_{i-1}, CA_{i-1}, C_{i-1}, N_i)
        cur_n = _nerf_place_atom(prev_n, prev_ca, prev_c, _BOND_C_N, _ANGLE_CA_C_N, psis[i - 1])
        # omega_i = dihedral(CA_{i-1}, C_{i-1}, N_i, CA_i)
        cur_ca = _nerf_place_atom(prev_ca, prev_c, cur_n, _BOND_N_CA, _ANGLE_C_N_CA, omegas[i])
        # phi_i = dihedral(C_{i-1}, N_i, CA_i, C_i)
        cur_c = _nerf_place_atom(prev_c, cur_n, cur_ca, _BOND_CA_C, _ANGLE_N_CA_C, phis[i])
        residues.append(
            {
                "resseq": i + 1,
                "N": cur_n.tolist(),
                "CA": cur_ca.tolist(),
                "C": cur_c.tolist(),
            }
        )
        prev_n, prev_ca, prev_c = cur_n, cur_ca, cur_c

    return residues


def classify_ramachandran_region(phi_deg: float | None, psi_deg: float | None) -> str:
    """Classify canonical Ramachandran (phi, psi) basin."""
    if phi_deg is None or psi_deg is None:
        return "terminal"

    # Right-handed alpha-helix (canonical center -57, -47; includes 3_10 helix)
    if -100.0 <= phi_deg <= -30.0 and -75.0 <= psi_deg <= -10.0:
        return "alpha_helix"

    # Beta-sheet / extended strand (canonical center -120, +120; wraps across +/-180 in psi)
    if -180.0 <= phi_deg <= -60.0 and (90.0 <= psi_deg <= 180.0 or -180.0 <= psi_deg <= -160.0):
        return "beta_sheet"

    # Left-handed alpha-helix (canonical center +57, +47)
    if 30.0 <= phi_deg <= 100.0 and 0.0 <= psi_deg <= 90.0:
        return "left_handed_helix"

    # Allowed bridge / gamma-turn / extended helical shoulder
    if -180.0 <= phi_deg <= -40.0 and -10.0 < psi_deg < 90.0:
        return "allowed_bridge"
    if -180.0 <= phi_deg < -100.0 and -75.0 <= psi_deg <= -10.0:
        return "allowed_bridge"

    return "steric_clash"


def classify_peptide_omega(omega_deg: float | None) -> str | None:
    if omega_deg is None:
        return None
    a = abs(omega_deg)
    if a >= 150.0:
        return "trans"
    if a <= 30.0:
        return "cis"
    return "twisted"


def _solve_ramachandran_dihedrals(params: dict[str, Any]) -> dict[str, Any]:
    # Support single 4-atom dihedral query
    if "atoms" in params and "residues" not in params and "N" not in params:
        raw_atoms = params["atoms"]
        if not isinstance(raw_atoms, (list, tuple)) or len(raw_atoms) != 4:
            raise ValueError("'atoms' must be a list of 4 3D coordinates [p0, p1, p2, p3]")
        pts = [_parse_vec3(raw_atoms[i], f"atoms[{i}]") for i in range(4)]
        ang = compute_dihedral_deg(pts[0], pts[1], pts[2], pts[3])
        return {
            "ok": True,
            "mode": "protein_structure_geometry",
            "op": "ramachandran_dihedrals",
            "dihedral_deg": ang,
            "dihedral_rad": math.radians(ang),
        }

    # Parse backbone residues from either `residues` list of dicts or parallel `N`, `CA`, `C`
    n_coords: list[np.ndarray] = []
    ca_coords: list[np.ndarray] = []
    c_coords: list[np.ndarray] = []
    names: list[str | None] = []
    resseqs: list[int] = []

    if "residues" in params and params["residues"] is not None:
        raw_res = params["residues"]
        if not isinstance(raw_res, (list, tuple)) or len(raw_res) == 0:
            raise ValueError("'residues' must be a non-empty list of residue coordinate dicts")
        if len(raw_res) > _MAX_RESIDUES:
            raise ValueError(f"'residues' count {len(raw_res)} exceeds cap {_MAX_RESIDUES}")
        for idx, item in enumerate(raw_res):
            if not isinstance(item, dict):
                raise ValueError(f"residues[{idx}] must be a dict with N, CA, C coordinates")
            n_pt = item.get("N", item.get("n"))
            ca_pt = item.get("CA", item.get("ca"))
            c_pt = item.get("C", item.get("c"))
            n_coords.append(_parse_vec3(n_pt, f"residues[{idx}].N"))
            ca_coords.append(_parse_vec3(ca_pt, f"residues[{idx}].CA"))
            c_coords.append(_parse_vec3(c_pt, f"residues[{idx}].C"))
            rname = item.get("name", item.get("resname"))
            names.append(str(rname).upper().strip() if rname is not None else None)
            rseq = item.get("resseq", idx + 1)
            resseqs.append(_as_strict_int(rseq, f"residues[{idx}].resseq"))
    else:
        arr_n = _parse_point_cloud_3d(params.get("N"), "N", _MAX_RESIDUES)
        arr_ca = _parse_point_cloud_3d(params.get("CA"), "CA", _MAX_RESIDUES)
        arr_c = _parse_point_cloud_3d(params.get("C"), "C", _MAX_RESIDUES)
        if not (arr_n.shape == arr_ca.shape == arr_c.shape):
            raise ValueError(f"N, CA, C must have identical shape (L, 3), got {arr_n.shape}, {arr_ca.shape}, {arr_c.shape}")
        for i in range(arr_n.shape[0]):
            n_coords.append(arr_n[i])
            ca_coords.append(arr_ca[i])
            c_coords.append(arr_c[i])
            names.append(None)
            resseqs.append(i + 1)

    L = len(n_coords)
    results: list[dict[str, Any]] = []
    region_counts: dict[str, int] = {
        "alpha_helix": 0,
        "beta_sheet": 0,
        "left_handed_helix": 0,
        "allowed_bridge": 0,
        "steric_clash": 0,
        "terminal": 0,
    }
    omega_counts: dict[str, int] = {"trans": 0, "cis": 0, "twisted": 0}

    for i in range(L):
        phi = compute_dihedral_deg(c_coords[i - 1], n_coords[i], ca_coords[i], c_coords[i]) if i > 0 else None
        psi = compute_dihedral_deg(n_coords[i], ca_coords[i], c_coords[i], n_coords[i + 1]) if i < L - 1 else None
        omega = compute_dihedral_deg(ca_coords[i - 1], c_coords[i - 1], n_coords[i], ca_coords[i]) if i > 0 else None

        region = classify_ramachandran_region(phi, psi)
        region_counts[region] = region_counts.get(region, 0) + 1
        omega_cls = classify_peptide_omega(omega)
        if omega_cls is not None:
            omega_counts[omega_cls] += 1

        entry: dict[str, Any] = {
            "index": i,
            "resseq": resseqs[i],
            "phi_deg": phi,
            "psi_deg": psi,
            "omega_deg": omega,
            "region": region,
            "peptide_bond": omega_cls,
            "is_steric_clash": region == "steric_clash",
        }
        if names[i] is not None:
            entry["resname"] = names[i]
            if names[i] in ("G", "GLY") and region == "steric_clash":
                entry["glycine_note"] = "Glycine lacks a beta-carbon and tolerates broader Ramachandran conformations."
        results.append(entry)

    internal_count = max(0, L - 2)
    return {
        "ok": True,
        "mode": "protein_structure_geometry",
        "op": "ramachandran_dihedrals",
        "n_residues": L,
        "n_internal_residues": internal_count,
        "residues": results,
        "region_counts": region_counts,
        "omega_counts": omega_counts,
        "steric_clash_count": region_counts["steric_clash"],
    }


def _net_charge_at_ph(counts: dict[str, int], ph: float, pka: dict[str, float]) -> float:
    """Exact Henderson-Hasselbalch net charge for a polypeptide at given pH."""
    # Positive (basic) groups: N-terminus + K, R, H
    q_pos = 1.0 / (1.0 + math.pow(10.0, ph - pka["N_term"]))
    for aa in ("K", "R", "H"):
        cnt = counts.get(aa, 0)
        if cnt:
            q_pos += cnt / (1.0 + math.pow(10.0, ph - pka[aa]))

    # Negative (acidic) groups: C-terminus + D, E, C, Y
    q_neg = 1.0 / (1.0 + math.pow(10.0, pka["C_term"] - ph))
    for aa in ("D", "E", "C", "Y"):
        cnt = counts.get(aa, 0)
        if cnt:
            q_neg += cnt / (1.0 + math.pow(10.0, pka[aa] - ph))

    return q_pos - q_neg


def _solve_isoelectric_point(counts: dict[str, int], pka: dict[str, float]) -> tuple[float, float]:
    """Exact isoelectric point pI via guaranteed-convergent monotonic bisection."""
    lo = 0.0
    hi = 14.0
    while _net_charge_at_ph(counts, lo, pka) <= 0.0 and lo > -10.0:
        lo -= 2.0
    while _net_charge_at_ph(counts, hi, pka) >= 0.0 and hi < 24.0:
        hi += 2.0

    q_lo = _net_charge_at_ph(counts, lo, pka)
    q_hi = _net_charge_at_ph(counts, hi, pka)
    if q_lo < 0.0 or q_hi > 0.0:
        raise ValueError("Failed to bracket isoelectric point root")

    mid = 0.5 * (lo + hi)
    q_mid = _net_charge_at_ph(counts, mid, pka)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        q_mid = _net_charge_at_ph(counts, mid, pka)
        if abs(q_mid) < 1e-14 or (hi - lo) < 1e-14:
            break
        if q_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return mid, q_mid


def _solve_protein_physicochem(params: dict[str, Any]) -> dict[str, Any]:
    raw_seq = params.get("sequence", params.get("seq"))
    if not isinstance(raw_seq, str):
        raise ValueError("'sequence' must be a non-empty string of standard 1-letter amino acid codes")

    # Strip FASTA header lines if provided, plus whitespace
    lines = [ln.strip() for ln in raw_seq.splitlines() if ln.strip() and not ln.strip().startswith(">")]
    seq = "".join(lines).replace(" ", "").replace("\t", "").upper()
    if not seq:
        raise ValueError("'sequence' is empty after removing whitespace")
    if len(seq) > _MAX_SEQUENCE_LEN:
        raise ValueError(f"Sequence length {len(seq)} exceeds cap {_MAX_SEQUENCE_LEN}")

    invalid = sorted({ch for ch in seq if ch not in _AA_FORMULAS})
    if invalid:
        raise ValueError(
            f"Sequence contains non-standard amino acid code(s): {invalid}. "
            f"Allowed 20 standard codes: {sorted(_AA_FORMULAS.keys())}"
        )

    scale_name = str(params.get("pka_scale", "expasy")).lower().strip()
    if scale_name not in PKA_SCALES:
        raise ValueError(f"Unknown pka_scale '{scale_name}'; choose from {sorted(PKA_SCALES.keys())}")
    pka = dict(PKA_SCALES[scale_name])
    if "custom_pka" in params and params["custom_pka"] is not None:
        if not isinstance(params["custom_pka"], dict):
            raise ValueError("'custom_pka' must be a dict mapping group names to pKa floats")
        for k, v in params["custom_pka"].items():
            if k not in pka:
                raise ValueError(f"Unknown pKa group '{k}'; valid keys: {sorted(pka.keys())}")
            pka[k] = _as_finite_float(v, f"custom_pka[{k}]")

    counts: dict[str, int] = {aa: 0 for aa in _AA_FORMULAS}
    for ch in seq:
        counts[ch] += 1
    L = len(seq)

    # Exact pI via Henderson-Hasselbalch bisection
    pI, pI_residual = _solve_isoelectric_point(counts, pka)

    # Net charge at requested pH (default 7.4 physiological)
    ph = _as_finite_float(params.get("pH", params.get("ph", 7.4)), "pH")
    net_charge = _net_charge_at_ph(counts, ph, pka)

    ph_curve: list[dict[str, float]] | None = None
    if "ph_grid" in params and params["ph_grid"] is not None:
        raw_grid = params["ph_grid"]
        if not isinstance(raw_grid, (list, tuple)) or len(raw_grid) == 0 or len(raw_grid) > _MAX_PH_POINTS:
            raise ValueError(f"'ph_grid' must be a non-empty list of <= {_MAX_PH_POINTS} pH values")
        ph_curve = []
        for idx, p_val in enumerate(raw_grid):
            pv = _as_finite_float(p_val, f"ph_grid[{idx}]")
            ph_curve.append({"pH": pv, "net_charge": _net_charge_at_ph(counts, pv, pka)})

    # Exact Molecular Weights & Atomic Formula
    mw_avg = _WATER_AVG_MASS + sum(cnt * _AA_RESIDUE_AVG_MASS[aa] for aa, cnt in counts.items())
    mw_mono = _WATER_MONO_MASS + sum(cnt * _AA_RESIDUE_MONO_MASS[aa] for aa, cnt in counts.items())

    total_C = sum(cnt * _AA_FORMULAS[aa][0] for aa, cnt in counts.items())
    total_H = sum(cnt * _AA_FORMULAS[aa][1] for aa, cnt in counts.items()) - 2 * (L - 1)
    total_N = sum(cnt * _AA_FORMULAS[aa][2] for aa, cnt in counts.items())
    total_O = sum(cnt * _AA_FORMULAS[aa][3] for aa, cnt in counts.items()) - (L - 1)
    total_S = sum(cnt * _AA_FORMULAS[aa][4] for aa, cnt in counts.items())

    # Molar Extinction Coefficient at 280 nm (Pace et al. 1995)
    max_ss = counts["C"] // 2
    if "n_disulfides" in params and params["n_disulfides"] is not None:
        n_ss = _as_nonneg_int(params["n_disulfides"], "n_disulfides")
        if n_ss > max_ss:
            raise ValueError(f"n_disulfides={n_ss} exceeds maximum possible pairs {max_ss} from {counts['C']} Cys")
    else:
        n_ss = max_ss

    ext_reduced = _EXTINCTION_280["W"] * counts["W"] + _EXTINCTION_280["Y"] * counts["Y"]
    ext_oxidized = ext_reduced + _EXTINCTION_280["SS"] * n_ss
    mw_oxidized = mw_avg - 2.0 * n_ss * _ATOMIC_AVG["H"]

    # Kyte-Doolittle Hydropathy & GRAVY
    kd_vals = [KYTE_DOOLITTLE[ch] for ch in seq]
    gravy = math.fsum(kd_vals) / L

    window_size_raw = params.get("window_size")
    window_profile: list[dict[str, Any]] | None = None
    if window_size_raw is not None:
        w = _as_strict_int(window_size_raw, "window_size")
        if w < 1 or w > L:
            raise ValueError(f"window_size={w} must be in [1, {L}]")
        csum = np.concatenate(([0.0], np.cumsum(np.asarray(kd_vals, dtype=np.float64))))
        win_means = (csum[w:] - csum[:-w]) / float(w)
        if len(win_means) <= 2000:
            window_profile = [
                {
                    "start_index": i + 1,
                    "center_index": i + 1 + 0.5 * (w - 1),
                    "mean_hydropathy": float(win_means[i]),
                }
                for i in range(len(win_means))
            ]
        max_win_kd = float(np.max(win_means))
        min_win_kd = float(np.min(win_means))
    else:
        max_win_kd = max(kd_vals)
        min_win_kd = min(kd_vals)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "protein_structure_geometry",
        "op": "protein_physicochem",
        "length": L,
        "pka_scale": scale_name,
        "isoelectric_point_pI": pI,
        "pI_charge_residual": pI_residual,
        "pI_verified": abs(pI_residual) < 1e-11,
        "pH": ph,
        "net_charge_at_pH": net_charge,
        "molecular_weight_Da": mw_avg,
        "molecular_weight_monoisotopic_Da": mw_mono,
        "molecular_weight_oxidized_Da": mw_oxidized,
        "atomic_composition": {"C": total_C, "H": total_H, "N": total_N, "O": total_O, "S": total_S},
        "extinction_280nm_reduced_M_inv_cm_inv": ext_reduced,
        "extinction_280nm_oxidized_M_inv_cm_inv": ext_oxidized,
        "n_disulfides_assumed_oxidized": n_ss,
        "abs_0_1pct_reduced": ext_reduced / mw_avg,
        "abs_0_1pct_oxidized": ext_oxidized / mw_oxidized,
        "kyte_doolittle_gravy": gravy,
        "kyte_doolittle_min": min_win_kd,
        "kyte_doolittle_max": max_win_kd,
        "amino_acid_counts": {aa: cnt for aa, cnt in counts.items() if cnt > 0},
        "amino_acid_fractions": {aa: cnt / L for aa, cnt in counts.items() if cnt > 0},
        "charged_residues": {
            "acidic_DE": counts["D"] + counts["E"],
            "basic_KR": counts["K"] + counts["R"],
            "histidine_H": counts["H"],
            "aromatic_FWY": counts["F"] + counts["W"] + counts["Y"],
        },
    }
    if ph_curve is not None:
        out["ph_charge_curve"] = ph_curve
    if window_profile is not None:
        out["hydropathy_window_profile"] = window_profile
    return out


def solve_protein_structure_geometry(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if "P" in params and "Q" in params:
            op = "kabsch_rmsd"
        elif any(k in params for k in ("residues", "atoms", "CA")):
            op = "ramachandran_dihedrals"
        elif any(k in params for k in ("phi_deg", "psi_deg")):
            op = "ideal_backbone"
        elif any(k in params for k in ("sequence", "seq")):
            op = "protein_physicochem"
        else:
            return {
                "ok": False,
                "error": (
                    "Could not infer protein_structure_geometry op; specify op in "
                    "{kabsch_rmsd, ramachandran_dihedrals, ideal_backbone, protein_physicochem}"
                ),
            }

    if op in ("kabsch_rmsd", "kabsch", "superposition", "rmsd"):
        P = _parse_point_cloud_3d(params.get("P"), "P")
        Q = _parse_point_cloud_3d(params.get("Q"), "Q")
        weights = None
        if "weights" in params and params["weights"] is not None:
            raw_w = params["weights"]
            if not isinstance(raw_w, (list, tuple, np.ndarray)):
                raise ValueError("'weights' must be a list of numbers")
            weights = np.asarray([_as_nonneg_float(v, f"weights[{i}]") for i, v in enumerate(raw_w)], dtype=np.float64)
        return kabsch_superpose(P, Q, weights=weights)

    if op in ("ramachandran_dihedrals", "ramachandran", "dihedrals", "backbone_angles"):
        return _solve_ramachandran_dihedrals(params)

    if op in ("ideal_backbone", "build_ideal_backbone"):
        phi_deg = params.get("phi_deg", -57.0)
        psi_deg = params.get("psi_deg", -47.0)
        omega_deg = params.get("omega_deg", 180.0)
        n_res = _as_strict_int(params.get("n_residues", 5), "n_residues")
        residues = build_ideal_backbone_coords(phi_deg=phi_deg, psi_deg=psi_deg, n_residues=n_res, omega_deg=omega_deg)
        rama = _solve_ramachandran_dihedrals({"residues": residues})
        return {
            "ok": True,
            "mode": "protein_structure_geometry",
            "op": "ideal_backbone",
            "n_residues": n_res,
            "target_phi_deg": phi_deg,
            "target_psi_deg": psi_deg,
            "target_omega_deg": omega_deg,
            "coordinates": residues,
            "ramachandran_verification": rama,
        }

    if op in ("protein_physicochem", "isoelectric_point", "protein_properties", "sequence_properties", "physicochem"):
        return _solve_protein_physicochem(params)

    return {
        "ok": False,
        "error": (
            f"Unknown protein_structure_geometry op '{op}'; use kabsch_rmsd, "
            "ramachandran_dihedrals, ideal_backbone, or protein_physicochem"
        ),
    }


# ===========================================================================
# MODE 2: GENOMICS, POPULATION GENETICS & PATHWAY ENRICHMENT
# ===========================================================================
def _hwe_log_prob(n_total: int, n_r: int, n_c: int, h: int, log_const: float) -> float:
    """Exact log P(N_AB = h | N, n_R) under Levene/Haldane/Wigginton HWE distribution."""
    n_rr = (n_r - h) // 2
    n_cc = (n_c - h) // 2
    return (
        log_const
        - math.lgamma(n_rr + 1)
        - math.lgamma(h + 1)
        - math.lgamma(n_cc + 1)
        + h * math.log(2.0)
    )


def compute_hwe_exact(n_aa: int, n_ab: int, n_bb: int) -> dict[str, Any]:
    """Exact Hardy-Weinberg Equilibrium analysis + Wigginton/Haldane exact test."""
    n_total = n_aa + n_ab + n_bb
    if n_total < 1:
        raise ValueError("Total diploid genotype count N = n_AA + n_AB + n_BB must be >= 1")
    if n_total > _MAX_HWE_SAMPLES:
        raise ValueError(f"Total diploid sample size N={n_total} exceeds cap {_MAX_HWE_SAMPLES}")

    n_a = 2 * n_aa + n_ab
    n_b = 2 * n_bb + n_ab
    two_n = 2 * n_total
    p = n_a / two_n
    q = n_b / two_n

    exp_aa = n_total * p * p
    exp_ab = 2.0 * n_total * p * q
    exp_bb = n_total * q * q

    if n_a == 0 or n_b == 0:
        return {
            "N": n_total,
            "observed": {"AA": n_aa, "AB": n_ab, "BB": n_bb},
            "expected": {"AA": exp_aa, "AB": exp_ab, "BB": exp_bb},
            "allele_counts": {"A": n_a, "B": n_b},
            "allele_frequencies": {"p_A": p, "q_B": q},
            "minor_allele_frequency": 0.0,
            "monomorphic": True,
            "inbreeding_F_IS": 0.0,
            "chi2_statistic": 0.0,
            "chi2_df": 1,
            "chi2_p_value": 1.0,
            "exact_p_value": 1.0,
            "exact_log10_p_value": 0.0,
            "exact_state_prob": 1.0,
        }

    chi2 = (
        ((n_aa - exp_aa) ** 2) / exp_aa
        + ((n_ab - exp_ab) ** 2) / exp_ab
        + ((n_bb - exp_bb) ** 2) / exp_bb
    )
    chi2_p = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    f_is = 1.0 - (n_ab / exp_ab)

    # Exact Wigginton/Haldane conditional exact p-value via math.lgamma + log-sum-exp
    n_r = min(n_a, n_b)
    n_c = two_n - n_r
    log_const = (
        math.lgamma(n_total + 1)
        + math.lgamma(n_r + 1)
        + math.lgamma(n_c + 1)
        - math.lgamma(two_n + 1)
    )
    log_p_obs = _hwe_log_prob(n_total, n_r, n_c, n_ab, log_const)

    # Tolerance 1e-11 in log-space matches exact probability ties without including larger states
    tie_thresh = log_p_obs + 1e-11
    tail_log_probs: list[float] = []
    start_h = n_r & 1
    for h in range(start_h, n_r + 1, 2):
        lp = _hwe_log_prob(n_total, n_r, n_c, h, log_const)
        if lp <= tie_thresh:
            tail_log_probs.append(lp)

    log_p_exact = _logsumexp(tail_log_probs)
    if log_p_exact > 0.0:
        log_p_exact = 0.0
    p_exact = _safe_exp_prob(log_p_exact)
    log10_p_exact = log_p_exact / math.log(10.0)

    return {
        "N": n_total,
        "observed": {"AA": n_aa, "AB": n_ab, "BB": n_bb},
        "expected": {"AA": exp_aa, "AB": exp_ab, "BB": exp_bb},
        "allele_counts": {"A": n_a, "B": n_b},
        "allele_frequencies": {"p_A": p, "q_B": q},
        "minor_allele_frequency": min(p, q),
        "monomorphic": False,
        "inbreeding_F_IS": f_is,
        "chi2_statistic": chi2,
        "chi2_df": 1,
        "chi2_p_value": chi2_p,
        "exact_p_value": p_exact,
        "exact_log10_p_value": log10_p_exact,
        "exact_state_prob": _safe_exp_prob(log_p_obs),
    }


def _fisher_hypergeom_exact(k: int, K: int, n: int, N: int) -> dict[str, Any]:
    """Exact Hypergeometric / Fisher's Exact test via pure math.lgamma + log-sum-exp."""
    if N < 1 or N > _MAX_ORA_UNIVERSE:
        raise ValueError(f"Background size N={N} out of valid range [1, {_MAX_ORA_UNIVERSE}]")
    if K < 0 or K > N:
        raise ValueError(f"Pathway size K={K} must satisfy 0 <= K <= N={N}")
    if n < 0 or n > N:
        raise ValueError(f"Query size n={n} must satisfy 0 <= n <= N={N}")
    i_min = max(0, n + K - N)
    i_max = min(n, K)
    if k < i_min or k > i_max:
        raise ValueError(f"Overlap k={k} out of valid hypergeometric support [{i_min}, {i_max}]")

    log_denom = _log_comb(N, n)
    log_pmf: list[float] = []
    for i in range(i_min, i_max + 1):
        lp = _log_comb(K, i) + _log_comb(N - K, n - i) - log_denom
        log_pmf.append(lp)

    idx_k = k - i_min
    log_p_k = log_pmf[idx_k]

    # One-sided enrichment P(X >= k)
    log_p_enrich = min(0.0, _logsumexp(log_pmf[idx_k:]))
    p_enrich = _safe_exp_prob(log_p_enrich)

    # One-sided depletion P(X <= k)
    log_p_deplete = min(0.0, _logsumexp(log_pmf[: idx_k + 1]))
    p_deplete = _safe_exp_prob(log_p_deplete)

    # Exact two-sided Fisher's exact test: sum of all states with P(X=i) <= P(X=k)
    tie_thresh = log_p_k + 1e-11
    log_p_two = min(0.0, _logsumexp([lp for lp in log_pmf if lp <= tie_thresh]))
    p_two = _safe_exp_prob(log_p_two)

    # 2x2 table: a=k (in pathway & in query), b=n-k, c=K-k, d=N-n-K+k
    a = k
    b = n - k
    c = K - k
    d = N - n - K + k
    expected = (n * K) / float(N)
    fold_enrichment = (k / expected) if expected > 0.0 else None
    odds_ratio = ((a * d) / float(b * c)) if (b > 0 and c > 0) else None
    haldane_or = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))

    return {
        "k": k,
        "K": K,
        "n": n,
        "N": N,
        "contingency_2x2": [[a, b], [c, d]],
        "expected_overlap": expected,
        "fold_enrichment": fold_enrichment,
        "odds_ratio": odds_ratio,
        "haldane_anscombe_odds_ratio": haldane_or,
        "p_value": p_enrich,
        "log10_p_value": log_p_enrich / math.log(10.0),
        "p_value_enrichment": p_enrich,
        "p_value_depletion": p_deplete,
        "p_value_two_sided": p_two,
        "pmf_at_k": _safe_exp_prob(log_p_k),
    }


def compute_linkage_disequilibrium(
    n_AB: float,
    n_Ab: float,
    n_aB: float,
    n_ab: float,
    is_counts: bool = True,
) -> dict[str, Any]:
    """Exact 2-locus Linkage Disequilibrium (D, D_max, D', |D'|, r^2)."""
    total = n_AB + n_Ab + n_aB + n_ab
    if total <= 0.0:
        raise ValueError("Haplotype counts/frequencies must sum to a positive number")

    p_AB = n_AB / total
    p_Ab = n_Ab / total
    p_aB = n_aB / total
    p_ab = n_ab / total

    p_A = p_AB + p_Ab
    p_a = p_aB + p_ab
    p_B = p_AB + p_aB
    p_b = p_Ab + p_ab

    D = p_AB - p_A * p_B
    if D > 0.0:
        D_max = min(p_A * p_b, p_a * p_B)
    elif D < 0.0:
        D_max = min(p_A * p_B, p_a * p_b)
    else:
        D_max = min(p_A * p_b, p_a * p_B, p_A * p_B, p_a * p_b)

    d_prime_signed = (D / D_max) if D_max > 0.0 else 0.0
    abs_d_prime = abs(d_prime_signed)
    denom_r2 = p_A * p_a * p_B * p_b
    r2 = (D * D / denom_r2) if denom_r2 > 0.0 else 0.0
    r_signed = (D / math.sqrt(denom_r2)) if denom_r2 > 0.0 else 0.0

    out: dict[str, Any] = {
        "haplotype_frequencies": {"AB": p_AB, "Ab": p_Ab, "aB": p_aB, "ab": p_ab},
        "allele_frequencies": {"p_A": p_A, "p_a": p_a, "p_B": p_B, "p_b": p_b},
        "D": D,
        "D_max": D_max,
        "D_prime": d_prime_signed,
        "abs_D_prime": abs_d_prime,
        "r_squared": r2,
        "r": r_signed,
    }
    if is_counts and all(float(x).is_integer() for x in (n_AB, n_Ab, n_aB, n_ab)):
        i_AB, i_Ab, i_aB, i_ab = int(n_AB), int(n_Ab), int(n_aB), int(n_ab)
        n_hap = i_AB + i_Ab + i_aB + i_ab
        chi2_ld = n_hap * r2
        out["n_haplotypes"] = n_hap
        out["chi2_statistic"] = chi2_ld
        out["chi2_p_value"] = math.erfc(math.sqrt(max(0.0, chi2_ld) / 2.0))
        if n_hap <= _MAX_ORA_UNIVERSE:
            ft = _fisher_hypergeom_exact(i_AB, i_AB + i_aB, i_AB + i_Ab, n_hap)
            out["fisher_two_sided_p_value"] = ft["p_value_two_sided"]
    return out


def _solve_hwe_and_ld(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": True,
        "mode": "genomics_popgen_enrichment",
        "op": "hwe_and_ld",
    }
    has_work = False

    # Parse HWE inputs if provided
    if any(k in params for k in ("genotype_counts", "genotypes", "n_AA", "obs_hom1")):
        has_work = True
        if "genotype_counts" in params or "genotypes" in params:
            raw = params.get("genotype_counts", params.get("genotypes"))
            if isinstance(raw, (list, tuple)):
                if len(raw) != 3:
                    raise ValueError("'genotype_counts' list must have length 3: [n_AA, n_AB, n_BB]")
                n_aa = _as_nonneg_int(raw[0], "genotype_counts[0]")
                n_ab = _as_nonneg_int(raw[1], "genotype_counts[1]")
                n_bb = _as_nonneg_int(raw[2], "genotype_counts[2]")
            elif isinstance(raw, dict):
                n_aa = _as_nonneg_int(raw.get("AA", raw.get("hom_ref", raw.get("n_AA"))), "genotype_counts.AA")
                n_ab = _as_nonneg_int(raw.get("AB", raw.get("het", raw.get("n_AB"))), "genotype_counts.AB")
                n_bb = _as_nonneg_int(raw.get("BB", raw.get("hom_alt", raw.get("n_BB"))), "genotype_counts.BB")
            else:
                raise ValueError("'genotype_counts' must be a 3-element list or {AA, AB, BB} dict")
        else:
            n_aa = _as_nonneg_int(params.get("n_AA", params.get("obs_hom1")), "n_AA")
            n_ab = _as_nonneg_int(params.get("n_AB", params.get("obs_het")), "n_AB")
            n_bb = _as_nonneg_int(params.get("n_BB", params.get("obs_hom2")), "n_BB")
        hwe_res = compute_hwe_exact(n_aa, n_ab, n_bb)
        out["hwe"] = hwe_res
        # Also lift top-level HWE keys if LD wasn't requested alongside
        if not any(k in params for k in ("haplotype_counts", "haplotype_freqs", "haplotypes")):
            out.update(hwe_res)

    # Parse LD inputs if provided
    if any(k in params for k in ("haplotype_counts", "haplotype_freqs", "haplotypes")):
        has_work = True
        is_counts = "haplotype_freqs" not in params
        raw_ld = params.get("haplotype_counts", params.get("haplotype_freqs", params.get("haplotypes")))
        if isinstance(raw_ld, dict):
            n_AB = _as_nonneg_float(raw_ld.get("AB"), "haplotypes.AB")
            n_Ab = _as_nonneg_float(raw_ld.get("Ab"), "haplotypes.Ab")
            n_aB = _as_nonneg_float(raw_ld.get("aB"), "haplotypes.aB")
            n_ab = _as_nonneg_float(raw_ld.get("ab"), "haplotypes.ab")
        elif isinstance(raw_ld, (list, tuple)):
            if len(raw_ld) == 4 and not isinstance(raw_ld[0], (list, tuple)):
                n_AB = _as_nonneg_float(raw_ld[0], "haplotypes[0]")
                n_Ab = _as_nonneg_float(raw_ld[1], "haplotypes[1]")
                n_aB = _as_nonneg_float(raw_ld[2], "haplotypes[2]")
                n_ab = _as_nonneg_float(raw_ld[3], "haplotypes[3]")
            elif len(raw_ld) == 2 and all(isinstance(r, (list, tuple)) and len(r) == 2 for r in raw_ld):
                n_AB = _as_nonneg_float(raw_ld[0][0], "haplotypes[0][0]")
                n_Ab = _as_nonneg_float(raw_ld[0][1], "haplotypes[0][1]")
                n_aB = _as_nonneg_float(raw_ld[1][0], "haplotypes[1][0]")
                n_ab = _as_nonneg_float(raw_ld[1][1], "haplotypes[1][1]")
            else:
                raise ValueError("Haplotype input must be dict {AB,Ab,aB,ab}, 4-list, or 2x2 matrix")
        else:
            raise ValueError("Haplotype input must be a dict or list")
        ld_res = compute_linkage_disequilibrium(n_AB, n_Ab, n_aB, n_ab, is_counts=is_counts)
        out["ld"] = ld_res
        if "hwe" not in out:
            out.update(ld_res)

    if not has_work:
        raise ValueError("Provide genotype_counts (for HWE) and/or haplotype_counts/haplotype_freqs (for LD)")
    return out


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
    """Exact Benjamini-Hochberg (1995) step-up FDR q-values with strict monotonicity."""
    m = len(p_values)
    if m == 0:
        return []
    validated = [_as_prob_float(p, f"p_values[{i}]") for i, p in enumerate(p_values)]
    order = sorted(range(m), key=lambda idx: validated[idx])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        raw_q = (m / float(rank)) * validated[order[rank_idx]]
        running_min = min(running_min, raw_q)
        q_sorted[rank_idx] = min(1.0, max(0.0, running_min))
    q_out = [0.0] * m
    for rank_idx, orig_idx in enumerate(order):
        q_out[orig_idx] = q_sorted[rank_idx]
    return q_out


def _solve_pathway_ora(params: dict[str, Any]) -> dict[str, Any]:
    alpha = _as_prob_float(params.get("alpha", 0.05), "alpha")
    tail = str(params.get("alternative", "greater")).lower().strip()
    if tail not in ("greater", "less", "two-sided", "two_sided"):
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")

    # Optional global gene-list context
    query_set: set[str] | None = None
    bg_set: set[str] | None = None
    if "query_genes" in params and params["query_genes"] is not None:
        if not isinstance(params["query_genes"], (list, tuple)):
            raise ValueError("'query_genes' must be a list of gene identifiers")
        query_set = {str(g).strip() for g in params["query_genes"] if str(g).strip()}
    if "background_genes" in params and params["background_genes"] is not None:
        if not isinstance(params["background_genes"], (list, tuple)):
            raise ValueError("'background_genes' must be a list of gene identifiers")
        bg_set = {str(g).strip() for g in params["background_genes"] if str(g).strip()}
        if query_set is not None:
            query_set = query_set & bg_set

    global_N = params.get("N", params.get("background_size"))
    global_n = params.get("n", params.get("query_size"))

    def _eval_one(item: dict[str, Any], idx: int) -> dict[str, Any]:
        name = str(item.get("name", item.get("pathway", f"pathway_{idx + 1}")))
        if "table" in item and item["table"] is not None:
            tbl = item["table"]
            if not (isinstance(tbl, (list, tuple)) and len(tbl) == 2 and len(tbl[0]) == 2 and len(tbl[1]) == 2):
                raise ValueError(f"pathway[{idx}].table must be a 2x2 matrix [[a, b], [c, d]]")
            a = _as_nonneg_int(tbl[0][0], f"pathway[{idx}].table[0][0]")
            b = _as_nonneg_int(tbl[0][1], f"pathway[{idx}].table[0][1]")
            c = _as_nonneg_int(tbl[1][0], f"pathway[{idx}].table[1][0]")
            d = _as_nonneg_int(tbl[1][1], f"pathway[{idx}].table[1][1]")
            k_val, K_val, n_val, N_val = a, a + c, a + b, a + b + c + d
            overlap_genes = None
        elif "genes" in item and item["genes"] is not None:
            if query_set is None:
                raise ValueError("Gene-list pathway ORA requires 'query_genes'")
            p_genes = {str(g).strip() for g in item["genes"] if str(g).strip()}
            if bg_set is not None:
                p_genes = p_genes & bg_set
                N_val = len(bg_set)
            elif global_N is not None:
                N_val = _as_strict_int(global_N, "background_size")
            else:
                raise ValueError("Provide 'background_genes' or 'background_size'/'N' for gene-list ORA")
            ov = sorted(query_set & p_genes)
            k_val = len(ov)
            K_val = len(p_genes)
            n_val = len(query_set)
            overlap_genes = ov if len(ov) <= 200 else ov[:200]
        else:
            k_val = _as_nonneg_int(item.get("k", item.get("overlap")), f"pathway[{idx}].k")
            K_val = _as_nonneg_int(
                item.get("K", item.get("M", item.get("pathway_size"))),
                f"pathway[{idx}].K",
            )
            raw_n = item.get("n", item.get("query_size", global_n))
            raw_N = item.get("N", item.get("background_size", global_N))
            n_val = _as_nonneg_int(raw_n, f"pathway[{idx}].n")
            N_val = _as_nonneg_int(raw_N, f"pathway[{idx}].N")
            overlap_genes = None

        res = _fisher_hypergeom_exact(k_val, K_val, n_val, N_val)
        if tail == "greater":
            primary_p = res["p_value_enrichment"]
        elif tail == "less":
            primary_p = res["p_value_depletion"]
        else:
            primary_p = res["p_value_two_sided"]
        res["name"] = name
        res["p_value"] = primary_p
        if overlap_genes is not None:
            res["overlap_genes"] = overlap_genes
        return res

    # Multi-pathway panel vs single-pathway mode
    if "pathways" in params and params["pathways"] is not None:
        raw_panel = params["pathways"]
        if not isinstance(raw_panel, (list, tuple)) or len(raw_panel) == 0:
            raise ValueError("'pathways' must be a non-empty list")
        if len(raw_panel) > _MAX_ORA_PATHWAYS:
            raise ValueError(f"'pathways' count {len(raw_panel)} exceeds cap {_MAX_ORA_PATHWAYS}")
        evaluated = [_eval_one(p, i) for i, p in enumerate(raw_panel)]
        raw_ps = [r["p_value"] for r in evaluated]
        q_vals = benjamini_hochberg_fdr(raw_ps)
        m = len(evaluated)
        for r, q in zip(evaluated, q_vals):
            r["fdr_q_value"] = q
            r["bonferroni_p_value"] = min(1.0, m * r["p_value"])
            r["significant_fdr"] = q <= alpha

        # Check BH monotonicity invariant across sorted p-values
        order = sorted(range(m), key=lambda idx: raw_ps[idx])
        bh_monotone = all(q_vals[order[i]] <= q_vals[order[i + 1]] + 1e-15 for i in range(m - 1))
        bh_bounds = all(raw_ps[i] - 1e-15 <= q_vals[i] <= 1.0 + 1e-15 for i in range(m))

        return {
            "ok": True,
            "mode": "genomics_popgen_enrichment",
            "op": "pathway_ora",
            "alternative": tail,
            "alpha": alpha,
            "n_pathways": m,
            "n_significant_fdr": sum(1 for r in evaluated if r["significant_fdr"]),
            "pathways": evaluated,
            "bh_invariants_verified": bh_monotone and bh_bounds,
        }

    # Single-pathway ORA
    single = _eval_one(params, 0)
    single["fdr_q_value"] = single["p_value"]
    single["bonferroni_p_value"] = single["p_value"]
    single["significant_fdr"] = single["p_value"] <= alpha
    return {
        "ok": True,
        "mode": "genomics_popgen_enrichment",
        "op": "pathway_ora",
        "alternative": tail,
        "alpha": alpha,
        **single,
    }


def _solve_benjamini_hochberg(params: dict[str, Any]) -> dict[str, Any]:
    raw_ps = params.get("p_values")
    if not isinstance(raw_ps, (list, tuple)) or len(raw_ps) == 0:
        raise ValueError("'p_values' must be a non-empty list of probabilities in [0, 1]")
    if len(raw_ps) > _MAX_ORA_PATHWAYS:
        raise ValueError(f"'p_values' count {len(raw_ps)} exceeds cap {_MAX_ORA_PATHWAYS}")
    alpha = _as_prob_float(params.get("alpha", 0.05), "alpha")
    ps = [_as_prob_float(p, f"p_values[{i}]") for i, p in enumerate(raw_ps)]
    qs = benjamini_hochberg_fdr(ps)
    m = len(ps)
    bonf = [min(1.0, m * p) for p in ps]
    rejected = [q <= alpha for q in qs]
    order = sorted(range(m), key=lambda idx: ps[idx])
    monotone = all(qs[order[i]] <= qs[order[i + 1]] + 1e-15 for i in range(m - 1))
    return {
        "ok": True,
        "mode": "genomics_popgen_enrichment",
        "op": "benjamini_hochberg",
        "m": m,
        "alpha": alpha,
        "p_values": ps,
        "q_values": qs,
        "bonferroni_p_values": bonf,
        "rejected": rejected,
        "n_rejected": sum(1 for r in rejected if r),
        "monotonicity_verified": monotone,
    }


def _solve_diploid_genotype_caller(params: dict[str, Any]) -> dict[str, Any]:
    ref = str(params.get("ref_allele", params.get("ref", "A"))).upper().strip()
    alt = str(params.get("alt_allele", params.get("alt", "B"))).upper().strip()
    if not ref or not alt or ref == alt:
        raise ValueError(f"ref_allele ('{ref}') and alt_allele ('{alt}') must be distinct non-empty strings")

    # Parse reads: either `reads` list of {base, q}, or `bases` + `qualities` / `quality_ascii`
    bases: list[str] = []
    quals: list[float] = []
    if "reads" in params and params["reads"] is not None:
        raw_reads = params["reads"]
        if not isinstance(raw_reads, (list, tuple)) or len(raw_reads) == 0:
            raise ValueError("'reads' must be a non-empty list of {base, q} dicts")
        if len(raw_reads) > _MAX_GENOTYPE_READS:
            raise ValueError(f"'reads' count {len(raw_reads)} exceeds cap {_MAX_GENOTYPE_READS}")
        for i, rd in enumerate(raw_reads):
            if not isinstance(rd, dict):
                raise ValueError(f"reads[{i}] must be a dict with 'base' and 'q'/'phred'")
            b = str(rd.get("base", rd.get("allele", ""))).upper().strip()
            if not b:
                raise ValueError(f"reads[{i}].base is empty")
            q = _as_nonneg_float(rd.get("q", rd.get("phred", rd.get("quality"))), f"reads[{i}].q")
            bases.append(b)
            quals.append(q)
    else:
        raw_bases = params.get("bases")
        if isinstance(raw_bases, str):
            bases = [ch.upper() for ch in raw_bases.strip() if not ch.isspace()]
        elif isinstance(raw_bases, (list, tuple)):
            bases = [str(b).upper().strip() for b in raw_bases]
        else:
            raise ValueError("Provide either 'reads' or 'bases' + 'qualities'/'quality_ascii'")
        if len(bases) == 0 or len(bases) > _MAX_GENOTYPE_READS:
            raise ValueError(f"Read count {len(bases)} out of range [1, {_MAX_GENOTYPE_READS}]")

        if "quality_ascii" in params and params["quality_ascii"] is not None:
            q_str = str(params["quality_ascii"])
            if len(q_str) != len(bases):
                raise ValueError("quality_ascii length must match bases length")
            quals = [float(ord(ch) - 33) for ch in q_str]
            if any(q < 0.0 for q in quals):
                raise ValueError("quality_ascii contains character below Phred+33 ('!')")
        else:
            raw_q = params.get("qualities", params.get("q_scores"))
            if not isinstance(raw_q, (list, tuple)) or len(raw_q) != len(bases):
                raise ValueError("'qualities' must be a list matching 'bases' length")
            quals = [_as_nonneg_float(q, f"qualities[{i}]") for i, q in enumerate(raw_q)]

    # Priors: explicit dict, or HWE from alt_allele_freq, or uniform [1/3, 1/3, 1/3]
    if "priors" in params and params["priors"] is not None:
        pr = params["priors"]
        if not isinstance(pr, dict):
            raise ValueError("'priors' must be a dict with keys AA, AB, BB")
        p_aa = _as_nonneg_float(pr.get("AA"), "priors.AA")
        p_ab = _as_nonneg_float(pr.get("AB"), "priors.AB")
        p_bb = _as_nonneg_float(pr.get("BB"), "priors.BB")
        s_pr = p_aa + p_ab + p_bb
        if s_pr <= 0.0:
            raise ValueError("Priors must sum to a positive value")
        priors = {"AA": p_aa / s_pr, "AB": p_ab / s_pr, "BB": p_bb / s_pr}
    elif "alt_allele_freq" in params and params["alt_allele_freq"] is not None:
        f_alt = _as_prob_float(params["alt_allele_freq"], "alt_allele_freq")
        f_ref = 1.0 - f_alt
        priors = {"AA": f_ref * f_ref, "AB": 2.0 * f_ref * f_alt, "BB": f_alt * f_alt}
    else:
        priors = {"AA": 1.0 / 3.0, "AB": 1.0 / 3.0, "BB": 1.0 / 3.0}

    # Error model: biallelic (classic) vs four_base (GATK/Li 2011)
    has_other_base = any(b not in (ref, alt) for b in bases)
    default_model = "four_base" if has_other_base else "biallelic"
    error_model = str(params.get("error_model", default_model)).lower().strip()
    if error_model not in ("biallelic", "four_base"):
        raise ValueError("error_model must be 'biallelic' or 'four_base'")
    if error_model == "biallelic" and has_other_base:
        raise ValueError(
            f"Read contains base outside {{{ref}, {alt}}}; use error_model='four_base' for multi-allelic reads"
        )

    ll = {"AA": 0.0, "AB": 0.0, "BB": 0.0}
    ref_count = 0
    alt_count = 0
    other_count = 0

    for b, q in zip(bases, quals):
        eps = math.pow(10.0, -q / 10.0)
        # Guard extreme Q=0 (eps=1) so log(1-eps) stays valid if needed
        if eps >= 1.0:
            eps = 1.0 - 1e-15
        if b == ref:
            ref_count += 1
        elif b == alt:
            alt_count += 1
        else:
            other_count += 1

        if error_model == "biallelic":
            if b == ref:
                ll["AA"] += math.log1p(-eps)
                ll["AB"] += math.log(0.5)
                ll["BB"] += math.log(eps)
            else:  # b == alt
                ll["AA"] += math.log(eps)
                ll["AB"] += math.log(0.5)
                ll["BB"] += math.log1p(-eps)
        else:
            # 4-base model: P(match) = 1 - eps, P(specific mismatch) = eps / 3
            p_match = 1.0 - eps
            p_err = eps / 3.0
            p_het_in = 0.5 * p_match + 0.5 * p_err
            if b == ref:
                ll["AA"] += math.log(p_match)
                ll["AB"] += math.log(p_het_in)
                ll["BB"] += math.log(p_err)
            elif b == alt:
                ll["AA"] += math.log(p_err)
                ll["AB"] += math.log(p_het_in)
                ll["BB"] += math.log(p_match)
            else:
                ll["AA"] += math.log(p_err)
                ll["AB"] += math.log(p_err)
                ll["BB"] += math.log(p_err)

    genos = ("AA", "AB", "BB")
    log_unnorm = {
        g: (math.log(priors[g]) + ll[g]) if priors[g] > 0.0 else float("-inf")
        for g in genos
    }
    log_evidence = _logsumexp([log_unnorm[g] for g in genos])
    if not math.isfinite(log_evidence):
        raise ValueError("All genotypes have zero posterior support under given priors")

    log_post = {g: log_unnorm[g] - log_evidence for g in genos}
    posteriors = {g: _safe_exp_prob(log_post[g]) for g in genos}

    called = max(genos, key=lambda g: log_post[g])
    # Exact log-space GQ = -10 * log10(sum_{g != called} P(g | D))
    other_log_posts = [log_post[g] for g in genos if g != called and math.isfinite(log_post[g])]
    if not other_log_posts:
        gq = 999.0
    else:
        log_err_prob = _logsumexp(other_log_posts)
        gq = max(0.0, -10.0 * log_err_prob / math.log(10.0))

    max_ll = max(ll.values())
    pl = {g: -10.0 * (ll[g] - max_ll) / math.log(10.0) for g in genos}
    allele_label = {"AA": f"{ref}/{ref}", "AB": f"{ref}/{alt}", "BB": f"{alt}/{alt}"}[called]

    return {
        "ok": True,
        "mode": "genomics_popgen_enrichment",
        "op": "diploid_genotype_caller",
        "ref_allele": ref,
        "alt_allele": alt,
        "error_model": error_model,
        "depth": len(bases),
        "allele_counts": {"ref": ref_count, "alt": alt_count, "other": other_count},
        "mean_phred_Q": math.fsum(quals) / len(quals),
        "priors": priors,
        "log_likelihoods": ll,
        "phred_likelihoods_PL": pl,
        "posteriors": posteriors,
        "posterior_sum": sum(posteriors.values()),
        "posterior_sum_error": abs(sum(posteriors.values()) - 1.0),
        "called_genotype": called,
        "called_alleles": allele_label,
        "called_posterior": posteriors[called],
        "genotype_quality_GQ": gq,
    }


def solve_genomics_popgen_enrichment(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("genotype_counts", "genotypes", "n_AA", "haplotype_counts", "haplotype_freqs", "haplotypes")):
            op = "hwe_and_ld"
        elif any(k in params for k in ("pathways", "query_genes", "table", "k", "overlap")):
            op = "pathway_ora"
        elif "p_values" in params:
            op = "benjamini_hochberg"
        elif any(k in params for k in ("reads", "bases")):
            op = "diploid_genotype_caller"
        else:
            return {
                "ok": False,
                "error": (
                    "Could not infer genomics_popgen_enrichment op; specify op in "
                    "{hwe_and_ld, pathway_ora, benjamini_hochberg, diploid_genotype_caller}"
                ),
            }

    if op in ("hwe_and_ld", "hwe", "hardy_weinberg", "ld", "linkage_disequilibrium", "popgen"):
        return _solve_hwe_and_ld(params)
    if op in ("pathway_ora", "ora", "enrichment", "fisher_exact", "hypergeometric", "gsea_ora"):
        return _solve_pathway_ora(params)
    if op in ("benjamini_hochberg", "bh_fdr", "fdr"):
        return _solve_benjamini_hochberg(params)
    if op in ("diploid_genotype_caller", "genotype_caller", "phred_genotype", "bayes_genotype"):
        return _solve_diploid_genotype_caller(params)

    return {
        "ok": False,
        "error": (
            f"Unknown genomics_popgen_enrichment op '{op}'; use hwe_and_ld, pathway_ora, "
            "benjamini_hochberg, or diploid_genotype_caller"
        ),
    }


# ===========================================================================
# MODE 3: CLINICAL BAYESIAN DIAGNOSTICS & COMPARTMENTAL EPIDEMIOLOGY
# ===========================================================================
def compute_roc_auc_exact(y_true: list[int], y_score: list[float]) -> dict[str, Any]:
    """Exact tie-aware ROC curve + exact trapezoid AUC cross-checked with O(N log N) Mann-Whitney U."""
    n = len(y_true)
    if n == 0 or n != len(y_score):
        raise ValueError("y_true and y_score must be non-empty lists of identical length")
    if n > _MAX_ROC_SAMPLES:
        raise ValueError(f"ROC sample count {n} exceeds cap {_MAX_ROC_SAMPLES}")

    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if not np.all((yt == 0) | (yt == 1)):
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if not np.all(np.isfinite(ys)):
        raise ValueError("y_score contains non-finite values")

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires at least one positive (1) and one negative (0) sample")

    # 1. Exact tie-grouped ROC curve sorted by descending score
    order_desc = np.argsort(-ys, kind="mergesort")
    ys_desc = ys[order_desc]
    yt_desc = yt[order_desc]

    # Find indices where score changes (group all exact ties together!)
    distinct_mask = np.concatenate(([True], ys_desc[1:] != ys_desc[:-1]))
    group_starts = np.nonzero(distinct_mask)[0]
    group_ends = np.concatenate((group_starts[1:] - 1, [n - 1]))

    tps_cum = np.cumsum(yt_desc == 1)
    fps_cum = np.cumsum(yt_desc == 0)

    tpr_arr = np.concatenate(([0.0], tps_cum[group_ends] / float(n_pos)))
    fpr_arr = np.concatenate(([0.0], fps_cum[group_ends] / float(n_neg)))
    thresholds = [None] + [float(ys_desc[idx]) for idx in group_ends]

    # Exact trapezoidal integration
    auc_trapezoid = float(np.sum(0.5 * (tpr_arr[1:] + tpr_arr[:-1]) * (fpr_arr[1:] - fpr_arr[:-1])))

    # 2. Independent O(N log N) midrank Mann-Whitney U cross-check
    order_asc = np.argsort(ys, kind="mergesort")
    ys_asc = ys[order_asc]
    yt_asc = yt[order_asc]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_asc[j] == ys_asc[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based midrank over [i+1, j]
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[yt_asc == 1]))
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    auc_mann_whitney = u_stat / float(n_pos * n_neg)

    # Optimal Youden's J = TPR - FPR
    j_vals = tpr_arr - fpr_arr
    best_idx = int(np.argmax(j_vals))

    out: dict[str, Any] = {
        "n_samples": n,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "roc_auc": auc_trapezoid,
        "roc_auc_trapezoid": auc_trapezoid,
        "roc_auc_mann_whitney": auc_mann_whitney,
        "mann_whitney_U": u_stat,
        "trapezoid_mw_abs_diff": abs(auc_trapezoid - auc_mann_whitney),
        "cross_check_verified": abs(auc_trapezoid - auc_mann_whitney) < 1e-12,
        "optimal_youden_J": float(j_vals[best_idx]),
        "optimal_threshold": thresholds[best_idx],
        "optimal_tpr": float(tpr_arr[best_idx]),
        "optimal_fpr": float(fpr_arr[best_idx]),
        "n_roc_points": int(len(tpr_arr)),
    }
    if len(tpr_arr) <= 1000:
        out["roc_curve"] = [
            {"threshold": thresholds[k], "fpr": float(fpr_arr[k]), "tpr": float(tpr_arr[k])}
            for k in range(len(tpr_arr))
        ]
    return out


def _single_test_metrics(prior: float, se: float, sp: float) -> dict[str, Any]:
    tp = prior * se
    fn = prior * (1.0 - se)
    fp = (1.0 - prior) * (1.0 - sp)
    tn = (1.0 - prior) * sp

    p_pos = tp + fp
    p_neg = tn + fn
    ppv = (tp / p_pos) if p_pos > 0.0 else None
    npv = (tn / p_neg) if p_neg > 0.0 else None
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else 0.0
    accuracy = tp + tn
    lr_plus = (se / (1.0 - sp)) if sp < 1.0 else None
    lr_minus = ((1.0 - se) / sp) if sp > 0.0 else None

    return {
        "prior": prior,
        "sensitivity": se,
        "specificity": sp,
        "LR_plus": lr_plus,
        "LR_minus": lr_minus,
        "PPV": ppv,
        "NPV": npv,
        "F1": f1,
        "accuracy": accuracy,
        "youden_J": se + sp - 1.0,
        "false_positive_rate": 1.0 - sp,
        "false_negative_rate": 1.0 - se,
        "expected_proportions": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def _solve_diagnostic_bayes(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": True,
        "mode": "clinical_bayes_epidemiology",
        "op": "diagnostic_bayes",
    }
    has_work = False

    # Optional confusion-matrix direct summary
    if all(k in params for k in ("tp", "fp", "tn", "fn")):
        has_work = True
        tp = _as_nonneg_float(params["tp"], "tp")
        fp = _as_nonneg_float(params["fp"], "fp")
        tn = _as_nonneg_float(params["tn"], "tn")
        fn = _as_nonneg_float(params["fn"], "fn")
        tot = tp + fp + tn + fn
        if tot <= 0.0:
            raise ValueError("Confusion matrix counts must sum to > 0")
        se = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        sp = tn / (tn + fp) if (tn + fp) > 0.0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0.0 else None
        npv = tn / (tn + fn) if (tn + fn) > 0.0 else None
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else 0.0
        mcc_denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = ((tp * tn - fp * fn) / mcc_denom) if mcc_denom > 0.0 else 0.0
        out["confusion_matrix"] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "total": tot,
            "prevalence": (tp + fn) / tot,
            "sensitivity": se,
            "specificity": sp,
            "PPV": ppv,
            "NPV": npv,
            "F1": f1,
            "accuracy": (tp + tn) / tot,
            "MCC": mcc,
            "LR_plus": (se / (1.0 - sp)) if sp < 1.0 else None,
            "LR_minus": ((1.0 - se) / sp) if sp > 0.0 else None,
            "youden_J": se + sp - 1.0,
        }

    # Sequential multi-test (or single-test) Bayesian updating
    if "prevalence" in params or "prior" in params:
        has_work = True
        prior = _as_prob_float(params.get("prevalence", params.get("prior")), "prevalence")
        raw_tests = params.get("tests")
        if raw_tests is None:
            if "sensitivity" not in params or "specificity" not in params:
                raise ValueError("Provide 'tests' list or single-test 'sensitivity' & 'specificity'")
            raw_tests = [
                {
                    "name": params.get("test_name", "test_1"),
                    "sensitivity": params["sensitivity"],
                    "specificity": params["specificity"],
                    "result": params.get("result", "positive"),
                }
            ]
        if not isinstance(raw_tests, (list, tuple)) or len(raw_tests) == 0:
            raise ValueError("'tests' must be a non-empty list of diagnostic tests")
        if len(raw_tests) > _MAX_DIAGNOSTIC_TESTS:
            raise ValueError(f"'tests' count {len(raw_tests)} exceeds cap {_MAX_DIAGNOSTIC_TESTS}")

        cur_p = prior
        steps: list[dict[str, Any]] = []
        cum_lr: float | None = 1.0

        for idx, t in enumerate(raw_tests):
            if not isinstance(t, dict):
                raise ValueError(f"tests[{idx}] must be a dict")
            tname = str(t.get("name", f"test_{idx + 1}"))
            se = _as_prob_float(t.get("sensitivity"), f"tests[{idx}].sensitivity")
            sp = _as_prob_float(t.get("specificity"), f"tests[{idx}].specificity")
            res_str = str(t.get("result", "positive")).lower().strip()
            if res_str in ("pos", "positive", "+", "1", "true"):
                res_norm = "positive"
            elif res_str in ("neg", "negative", "-", "0", "false"):
                res_norm = "negative"
            else:
                raise ValueError(f"tests[{idx}].result must be 'positive' or 'negative', got {t.get('result')!r}")

            m = _single_test_metrics(cur_p, se, sp)
            if res_norm == "positive":
                denom = cur_p * se + (1.0 - cur_p) * (1.0 - sp)
                if denom <= 0.0:
                    raise ValueError(
                        f"Impossible positive result on tests[{idx}] ('{tname}'): P(T+) = 0"
                    )
                post = (cur_p * se) / denom
                applied_lr = m["LR_plus"]
            else:
                denom = cur_p * (1.0 - se) + (1.0 - cur_p) * sp
                if denom <= 0.0:
                    raise ValueError(
                        f"Impossible negative result on tests[{idx}] ('{tname}'): P(T-) = 0"
                    )
                post = (cur_p * (1.0 - se)) / denom
                applied_lr = m["LR_minus"]

            if cum_lr is not None and applied_lr is not None:
                cum_lr *= applied_lr
            else:
                cum_lr = None

            step_rec = {
                "step": idx + 1,
                "name": tname,
                "result": res_norm,
                "prior_before": cur_p,
                "posterior_after": post,
                "applied_LR": applied_lr,
                **{k: v for k, v in m.items() if k != "prior"},
            }
            steps.append(step_rec)
            cur_p = post

        first = steps[0]
        out.update(
            {
                "initial_prevalence": prior,
                "final_posterior": cur_p,
                "final_posterior_odds": (cur_p / (1.0 - cur_p)) if cur_p < 1.0 else None,
                "cumulative_LR": cum_lr,
                "n_tests": len(steps),
                "steps": steps,
                # Convenience top-level fields for first/single test
                "LR_plus": first["LR_plus"],
                "LR_minus": first["LR_minus"],
                "PPV": first["PPV"],
                "NPV": first["NPV"],
                "F1": first["F1"],
                "accuracy": first["accuracy"],
            }
        )

    # Optional ROC-AUC block
    if "y_true" in params and "y_score" in params:
        has_work = True
        raw_yt = params["y_true"]
        raw_ys = params["y_score"]
        if not isinstance(raw_yt, (list, tuple, np.ndarray)) or not isinstance(raw_ys, (list, tuple, np.ndarray)):
            raise ValueError("'y_true' and 'y_score' must be lists")
        yt_list = [_as_strict_int(v, f"y_true[{i}]") for i, v in enumerate(raw_yt)]
        ys_list = [_as_finite_float(v, f"y_score[{i}]") for i, v in enumerate(raw_ys)]
        roc_res = compute_roc_auc_exact(yt_list, ys_list)
        out["roc"] = roc_res
        if "steps" not in out and "confusion_matrix" not in out:
            out.update(roc_res)

    if not has_work:
        raise ValueError(
            "Provide 'prevalence' + 'tests' (or sensitivity/specificity), 'tp/fp/tn/fn', and/or 'y_true'+'y_score'"
        )
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Adaptive Dormand-Prince RK45 for SEIR / SIR / Vaccinated ODEs
# ---------------------------------------------------------------------------
_DP_C = (0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0)
_DP_A21 = 1.0 / 5.0
_DP_A3 = (3.0 / 40.0, 9.0 / 40.0)
_DP_A4 = (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0)
_DP_A5 = (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0)
_DP_A6 = (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0)
_DP_B = (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0)
_DP_E = (
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
)


def _solve_kermack_mckendrick_root(
    R0: float,
    s0: float = 1.0,
    r0: float = 0.0,
    v0: float = 0.0,
) -> float:
    """Exact solution r_inf of Kermack-McKendrick final size equation:

        1 - v0 - r_inf = s0 * exp(-R0 * (r_inf - r0))

    Valid for both SIR and SEIR without vital dynamics or ongoing vaccination.
    In the infinitesimal-seed unvaccinated limit (s0=1, r0=0, v0=0):
        R_inf = 1 - exp(-R0 * R_inf), which equals 0 if R0 <= 1 and unique root in (0, 1) if R0 > 1.
    """
    upper = max(r0, 1.0 - v0)
    if s0 <= 0.0:
        return upper
    if R0 == 0.0:
        return upper - s0

    # Pure infinitesimal-seed limit: s0 == 1, r0 == 0, v0 == 0
    if abs(s0 - 1.0) == 0.0 and r0 == 0.0 and v0 == 0.0:
        if R0 <= 1.0:
            return 0.0
        # f(x) = x - (1 - exp(-R0 * x)); f'(0) = 1 - R0 < 0, f(1) = exp(-R0) > 0
        # Strict interior lower bracket: find small eps > 0 where f(eps) < 0
        lo = 1e-12
        while lo > 1e-300 and (lo - (1.0 - math.exp(-R0 * lo))) >= 0.0:
            lo *= 0.1
        hi = 1.0
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            val = mid - (1.0 - math.exp(-R0 * mid))
            if abs(val) < 1e-15 or (hi - lo) < 1e-15:
                return mid
            if val < 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # General finite-seed case (s0 + r0 + v0 < 1, i.e., e0 + i0 > 0)
    # Define g(r) = (1 - v0 - r) - s0 * exp(-R0 * (r - r0))
    # At r = r0: g(r0) = 1 - v0 - r0 - s0 = e0 + i0 >= 0
    # At r = 1 - v0: g(1 - v0) = -s0 * exp(-R0 * (1 - v0 - r0)) < 0
    # g''(r) = -s0 * R0^2 * exp(...) < 0 (strictly concave), so unique root in [r0, 1 - v0]!
    lo = r0
    hi = upper
    g_lo = (upper - lo) - s0 * math.exp(-R0 * (lo - r0))
    if abs(g_lo) == 0.0:
        # e0 + i0 == 0: check whether R0 * s0 > 1 for non-trivial branch
        if R0 * s0 <= 1.0:
            return r0
        lo = r0 + 1e-12
        while lo > r0 and ((upper - lo) - s0 * math.exp(-R0 * (lo - r0))) <= 0.0:
            lo = r0 + 0.1 * (lo - r0)

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        val = (upper - mid) - s0 * math.exp(-R0 * (mid - r0))
        if abs(val) < 1e-15 or (hi - lo) < 1e-15:
            return mid
        if val > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _cubic_hermite_eval(
    t: float,
    t0: float,
    t1: float,
    y0: np.ndarray,
    f0: np.ndarray,
    y1: np.ndarray,
    f1: np.ndarray,
) -> np.ndarray:
    h = t1 - t0
    if h == 0.0:
        return y0.copy()
    s = (t - t0) / h
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return h00 * y0 + h10 * (h * f0) + h01 * y1 + h11 * (h * f1)


def _cubic_hermite_peak_scalar(
    t0: float,
    t1: float,
    y0: float,
    f0: float,
    y1: float,
    f1: float,
) -> tuple[float, float]:
    """Find exact maximum of cubic Hermite interpolant on [t0, t1]."""
    h = t1 - t0
    best_t, best_y = (t0, y0) if y0 >= y1 else (t1, y1)
    if h <= 0.0:
        return best_t, best_y

    # p(s) = a s^3 + b s^2 + c s + d on s in [0, 1]
    a = 2.0 * y0 - 2.0 * y1 + h * f0 + h * f1
    b = -3.0 * y0 + 3.0 * y1 - 2.0 * h * f0 - h * f1
    c = h * f0
    d = y0

    # Derivative p'(s) = 3 a s^2 + 2 b s + c = 0
    cand_s: list[float] = []
    if abs(a) < 1e-15:
        if abs(b) > 1e-15:
            cand_s.append(-c / (2.0 * b))
    else:
        disc = b * b - 3.0 * a * c
        if disc >= 0.0:
            rt = math.sqrt(disc)
            cand_s.append((-b + rt) / (3.0 * a))
            cand_s.append((-b - rt) / (3.0 * a))

    for s in cand_s:
        if 0.0 < s < 1.0:
            val = ((a * s + b) * s + c) * s + d
            if val > best_y:
                best_y = val
                best_t = t0 + s * h
    return best_t, best_y


def _integrate_compartment_rk45(
    y0: np.ndarray,
    t0: float,
    t1: float,
    N: float,
    beta: float,
    gamma: float,
    sigma: float | None,
    vacc_rate: float,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    n_samples: int = 201,
    max_steps: int = _MAX_RK45_STEPS,
) -> dict[str, Any]:
    """Pure-NumPy adaptive Dormand-Prince RK45 for unified [S, E, I, R, V] compartment ODE."""
    is_seir = sigma is not None
    sig = float(sigma) if sigma is not None else 0.0
    inv_N = 1.0 / N

    def rhs(y: np.ndarray) -> np.ndarray:
        S, E, I, R, V = float(y[0]), float(y[1]), float(y[2]), float(y[3]), float(y[4])
        inf_flux = beta * S * I * inv_N
        vacc_flux = vacc_rate * S
        rec_flux = gamma * I
        if is_seir:
            prog_flux = sig * E
            return np.array(
                [
                    -inf_flux - vacc_flux,
                    inf_flux - prog_flux,
                    prog_flux - rec_flux,
                    rec_flux,
                    vacc_flux,
                ],
                dtype=np.float64,
            )
        return np.array(
            [
                -inf_flux - vacc_flux,
                0.0,
                inf_flux - rec_flux,
                rec_flux,
                vacc_flux,
            ],
            dtype=np.float64,
        )

    sample_times = np.linspace(t0, t1, n_samples, dtype=np.float64)
    traj = np.empty((n_samples, 5), dtype=np.float64)
    traj[0] = y0.copy()
    next_sample = 1

    t = t0
    y = y0.copy()
    k1 = rhs(y)

    # Track exact Hermite peak of I(t) and max conservation drift across ALL accepted steps
    peak_I = float(y[2])
    peak_t = t0
    max_abs_cons_err = abs(float(np.sum(y)) - N)

    # Initial step size heuristic
    span = t1 - t0
    scale0 = atol + rtol * np.abs(y)
    d0 = float(np.sqrt(np.mean((y / scale0) ** 2)))
    d1 = float(np.sqrt(np.mean((k1 / scale0) ** 2)))
    h = 0.01 * d0 / d1 if (d0 > 1e-5 and d1 > 1e-5) else min(1e-3 * span, 0.1)
    h = min(max(h, 1e-9), span * 0.05)

    steps_accepted = 0
    steps_rejected = 0

    while t < t1:
        if steps_accepted + steps_rejected >= max_steps:
            raise RuntimeError(f"RK45 exceeded maximum step cap ({max_steps})")
        if t + h > t1:
            h = t1 - t
        if h <= 0.0:
            break

        k2 = rhs(y + h * (_DP_A21 * k1))
        k3 = rhs(y + h * (_DP_A3[0] * k1 + _DP_A3[1] * k2))
        k4 = rhs(y + h * (_DP_A4[0] * k1 + _DP_A4[1] * k2 + _DP_A4[2] * k3))
        k5 = rhs(y + h * (_DP_A5[0] * k1 + _DP_A5[1] * k2 + _DP_A5[2] * k3 + _DP_A5[3] * k4))
        k6 = rhs(
            y
            + h
            * (
                _DP_A6[0] * k1
                + _DP_A6[1] * k2
                + _DP_A6[2] * k3
                + _DP_A6[3] * k4
                + _DP_A6[4] * k5
            )
        )

        y_new = y + h * (
            _DP_B[0] * k1 + _DP_B[2] * k3 + _DP_B[3] * k4 + _DP_B[4] * k5 + _DP_B[5] * k6
        )
        k7 = rhs(y_new)

        err_vec = h * (
            _DP_E[0] * k1
            + _DP_E[2] * k3
            + _DP_E[3] * k4
            + _DP_E[4] * k5
            + _DP_E[5] * k6
            + _DP_E[6] * k7
        )
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))

        if err_norm <= 1.0 or h <= 1e-14 * max(1.0, abs(t)):
            t_new = t + h
            # Dense Hermite interpolation for requested sample points in (t, t_new]
            while next_sample < n_samples and sample_times[next_sample] <= t_new + 1e-13 * max(1.0, abs(t_new)):
                ts = float(min(sample_times[next_sample], t_new))
                traj[next_sample] = _cubic_hermite_eval(ts, t, t_new, y, k1, y_new, k7)
                next_sample += 1

            # Exact cubic Hermite peak refinement on [t, t_new]
            cand_t, cand_I = _cubic_hermite_peak_scalar(
                t, t_new, float(y[2]), float(k1[2]), float(y_new[2]), float(k7[2])
            )
            if cand_I > peak_I:
                peak_I = cand_I
                peak_t = cand_t

            cons_err = abs(float(np.sum(y_new)) - N)
            if cons_err > max_abs_cons_err:
                max_abs_cons_err = cons_err

            t = t_new
            y = y_new
            k1 = k7
            steps_accepted += 1

            factor = 5.0 if err_norm == 0.0 else min(5.0, max(0.2, 0.9 * (err_norm ** -0.2)))
            h = min(h * factor, span * 0.25)
        else:
            steps_rejected += 1
            factor = max(0.1, min(0.5, 0.9 * (err_norm ** -0.2)))
            h = max(h * factor, 1e-14 * max(1.0, abs(t)))

    while next_sample < n_samples:
        traj[next_sample] = y.copy()
        next_sample += 1

    # Also check conservation across sampled trajectory
    traj_cons_err = float(np.max(np.abs(np.sum(traj, axis=1) - N)))
    max_abs_cons_err = max(max_abs_cons_err, traj_cons_err)

    return {
        "times": sample_times,
        "traj": traj,
        "y_final": y,
        "peak_I": peak_I,
        "peak_t": peak_t,
        "max_abs_conservation_error": max_abs_cons_err,
        "max_rel_conservation_error": max_abs_cons_err / N,
        "steps_accepted": steps_accepted,
        "steps_rejected": steps_rejected,
    }


def _solve_seir_epidemiology(params: dict[str, Any]) -> dict[str, Any]:
    model = str(params.get("model", "")).lower().strip()
    has_sigma = "sigma" in params and params["sigma"] is not None
    if not model:
        model = "seir" if has_sigma else "sir"
    if model not in ("sir", "seir"):
        raise ValueError(f"Unknown epidemiology model '{model}'; use 'sir' or 'seir'")

    N = _as_positive_float(params.get("N", params.get("population", 1.0)), "N")
    gamma = _as_positive_float(params.get("gamma", 0.1), "gamma")

    if "beta" in params and params["beta"] is not None:
        beta = _as_nonneg_float(params["beta"], "beta")
        R0 = beta / gamma
    elif "R0" in params and params["R0"] is not None:
        R0 = _as_nonneg_float(params["R0"], "R0")
        beta = R0 * gamma
    else:
        raise ValueError("Provide either 'beta' or 'R0' (along with 'gamma')")

    sigma: float | None = None
    if model == "seir":
        sigma = _as_positive_float(params.get("sigma", 0.2), "sigma")

    # Vaccination parameters
    vacc_coverage = _as_prob_float(params.get("vaccinated_fraction", params.get("v0", 0.0)), "vaccinated_fraction")
    vacc_efficacy = _as_prob_float(params.get("vaccine_efficacy", 1.0), "vaccine_efficacy")
    vacc_rate = _as_nonneg_float(params.get("vaccination_rate", 0.0), "vaccination_rate")

    # Initial compartments
    E0 = _as_nonneg_float(params.get("E0", 0.0), "E0")
    if model == "sir" and E0 > 0.0:
        raise ValueError("E0 must be 0 for SIR model (use model='seir' with sigma > 0 for non-zero E0)")

    default_I0 = min(1e-5 * N, 0.01 * N)
    I0 = _as_nonneg_float(params.get("I0", default_I0), "I0")
    R0_init = _as_nonneg_float(params.get("R0_init", params.get("R_init", 0.0)), "R0_init")

    if "V0" in params and params["V0"] is not None:
        V0 = _as_nonneg_float(params["V0"], "V0")
    else:
        V0 = vacc_coverage * vacc_efficacy * N

    if "S0" in params and params["S0"] is not None:
        S0 = _as_nonneg_float(params["S0"], "S0")
        tot_init = S0 + E0 + I0 + R0_init + V0
        if abs(tot_init - N) > 1e-6 * N:
            raise ValueError(
                f"Initial compartments S0+E0+I0+R0_init+V0 = {tot_init} do not equal N = {N}"
            )
    else:
        S0 = N - E0 - I0 - R0_init - V0
        if S0 < -1e-12 * N:
            raise ValueError(
                f"Initial non-susceptible sum E0+I0+R0_init+V0 = {E0 + I0 + R0_init + V0} exceeds N={N}"
            )
        S0 = max(0.0, S0)

    t0 = _as_finite_float(params.get("t0", 0.0), "t0")
    if "t_end" in params and params["t_end"] is not None:
        t1 = _as_finite_float(params["t_end"], "t_end")
    else:
        # Generous horizon scaled by effective growth/decay timescale so epidemic reaches equilibrium
        r_eff_est = R0 * (S0 / N)
        rate_scale = max(0.05, abs(r_eff_est - 1.0))
        base_span = max(400.0 / gamma, 60.0 / (gamma * rate_scale))
        t1 = t0 + min(50_000.0 / gamma, base_span + ((200.0 / sigma) if sigma is not None else 0.0))
    if t1 <= t0:
        raise ValueError(f"t_end ({t1}) must be > t0 ({t0})")

    n_samples = _as_strict_int(params.get("n_samples", 201), "n_samples")
    if n_samples < 2 or n_samples > _MAX_TRAJECTORY_SAMPLES:
        raise ValueError(f"n_samples must be in [2, {_MAX_TRAJECTORY_SAMPLES}], got {n_samples}")
    rtol = _as_positive_float(params.get("rtol", 1e-10), "rtol")
    atol = _as_positive_float(params.get("atol", 1e-12), "atol")
    include_traj = bool(params.get("include_trajectory", False))

    y0 = np.array([S0, E0, I0, R0_init, V0], dtype=np.float64)
    sim = _integrate_compartment_rk45(
        y0=y0,
        t0=t0,
        t1=t1,
        N=N,
        beta=beta,
        gamma=gamma,
        sigma=sigma,
        vacc_rate=vacc_rate,
        rtol=rtol,
        atol=atol,
        n_samples=n_samples,
    )

    y_end = sim["y_final"]
    S_end, E_end, I_end, R_end, V_end = [float(v) for v in y_end]
    s0_frac = S0 / N
    r0_frac = R0_init / N
    v0_frac = V0 / N

    R_eff_0 = R0 * s0_frac
    p_c = max(0.0, 1.0 - (1.0 / R0)) if R0 > 0.0 else 0.0
    crit_vacc_cov = (p_c / vacc_efficacy) if vacc_efficacy > 0.0 else None

    # Exact Kermack-McKendrick final size cross-check
    km_limit = _solve_kermack_mckendrick_root(R0, s0=1.0, r0=0.0, v0=0.0)
    km_exact_seed = _solve_kermack_mckendrick_root(R0, s0=s0_frac, r0=r0_frac, v0=v0_frac)
    final_recovered_frac = R_end / N
    final_attack_frac = (R_end - R0_init) / N
    epidemic_settled = (E_end + I_end) / N < 1e-7

    # Exact analytical peak for SIR with no ongoing vaccination
    sir_peak_exact: float | None = None
    if model == "sir" and vacc_rate == 0.0:
        if R0 * s0_frac > 1.0:
            sir_peak_exact = (I0 / N) + s0_frac - (1.0 / R0) * (1.0 + math.log(R0 * s0_frac))
        else:
            sir_peak_exact = I0 / N

    # Effective combined immune compartment R_total = R + V (so S+E+I+R_total == N always)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "clinical_bayes_epidemiology",
        "op": "seir_epidemiology",
        "model": model,
        "parameters": {
            "N": N,
            "beta": beta,
            "gamma": gamma,
            "sigma": sigma,
            "R0": R0,
            "R_eff_initial": R_eff_0,
            "vaccinated_fraction": vacc_coverage,
            "vaccine_efficacy": vacc_efficacy,
            "vaccination_rate": vacc_rate,
            "t0": t0,
            "t_end": t1,
        },
        "herd_immunity_threshold_pc": p_c,
        "critical_vaccine_coverage": crit_vacc_cov,
        "herd_immunity_achieved_initially": R_eff_0 <= 1.0,
        "peak_infected": sim["peak_I"],
        "peak_infected_fraction": sim["peak_I"] / N,
        "peak_time": sim["peak_t"],
        "sir_analytical_peak_infected_fraction": sir_peak_exact,
        "final_state": {
            "S": S_end,
            "E": E_end,
            "I": I_end,
            "R": R_end,
            "V": V_end,
            "R_plus_V": R_end + V_end,
            "total": S_end + E_end + I_end + R_end + V_end,
        },
        "final_fractions": {
            "S": S_end / N,
            "E": E_end / N,
            "I": I_end / N,
            "R": final_recovered_frac,
            "V": V_end / N,
        },
        "final_attack_size_fraction": final_attack_frac,
        "final_recovered_fraction": final_recovered_frac,
        "epidemic_settled": epidemic_settled,
        "kermack_mckendrick": {
            "limit_final_size_R_inf": km_limit,
            "exact_seed_final_recovered": km_exact_seed,
            "exact_seed_attack_size": km_exact_seed - r0_frac,
            "limit_abs_diff": abs(final_recovered_frac - km_limit),
            "exact_seed_abs_diff": abs(final_recovered_frac - km_exact_seed),
            "transcendental_residual_limit": abs(km_limit - (1.0 - math.exp(-R0 * km_limit))),
            "applicable": vacc_rate == 0.0,
        },
        "conservation": {
            "max_abs_error": sim["max_abs_conservation_error"],
            "max_rel_error": sim["max_rel_conservation_error"],
            "conservation_verified": sim["max_rel_conservation_error"] < 1e-10,
        },
        "integrator": {
            "method": "dormand_prince_rk45",
            "steps_accepted": sim["steps_accepted"],
            "steps_rejected": sim["steps_rejected"],
        },
    }
    if include_traj:
        traj = sim["traj"]
        out["trajectory"] = {
            "t": sim["times"].tolist(),
            "S": traj[:, 0].tolist(),
            "E": traj[:, 1].tolist(),
            "I": traj[:, 2].tolist(),
            "R": traj[:, 3].tolist(),
            "V": traj[:, 4].tolist(),
        }
    return out


def solve_clinical_bayes_epidemiology(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("beta", "R0", "gamma", "sigma", "model")):
            op = "seir_epidemiology"
        elif "y_true" in params and "y_score" in params and "prevalence" not in params and "prior" not in params:
            op = "roc_auc"
        elif any(k in params for k in ("prevalence", "prior", "tests", "sensitivity", "tp")):
            op = "diagnostic_bayes"
        else:
            return {
                "ok": False,
                "error": (
                    "Could not infer clinical_bayes_epidemiology op; specify op in "
                    "{diagnostic_bayes, roc_auc, seir_epidemiology}"
                ),
            }

    if op in ("diagnostic_bayes", "bayes_diagnostic", "sequential_bayes", "clinical_bayes", "screening"):
        return _solve_diagnostic_bayes(params)
    if op in ("roc_auc", "roc"):
        raw_yt = params.get("y_true")
        raw_ys = params.get("y_score")
        if not isinstance(raw_yt, (list, tuple, np.ndarray)) or not isinstance(raw_ys, (list, tuple, np.ndarray)):
            raise ValueError("'y_true' and 'y_score' must be lists")
        yt_list = [_as_strict_int(v, f"y_true[{i}]") for i, v in enumerate(raw_yt)]
        ys_list = [_as_finite_float(v, f"y_score[{i}]") for i, v in enumerate(raw_ys)]
        return {
            "ok": True,
            "mode": "clinical_bayes_epidemiology",
            "op": "roc_auc",
            **compute_roc_auc_exact(yt_list, ys_list),
        }
    if op in ("seir_epidemiology", "seir", "sir", "epidemiology", "compartment_ode"):
        return _solve_seir_epidemiology(params)

    return {
        "ok": False,
        "error": (
            f"Unknown clinical_bayes_epidemiology op '{op}'; use diagnostic_bayes, "
            "roc_auc, or seir_epidemiology"
        ),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------
def tool_clinical_bio_genomics_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-clean dictionaries."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "protein_structure_geometry":
            return _to_json_safe(solve_protein_structure_geometry(params))
        if m == "genomics_popgen_enrichment":
            return _to_json_safe(solve_genomics_popgen_enrichment(params))
        if m == "clinical_bayes_epidemiology":
            return _to_json_safe(solve_clinical_bayes_epidemiology(params))
        return {
            "ok": False,
            "error": (
                f"Unknown clinical_bio_genomics_oracle mode '{mode}'; expected one of: "
                "protein_structure_geometry, genomics_popgen_enrichment, clinical_bayes_epidemiology"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_clinical_bio_genomics_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_clinical_bio_genomics_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
